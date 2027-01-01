//! The units' shadows (master's `shadow.rs` and the units' shadow passes):
//! virtual shadow pages in an unsigned depth pool over four clipmap
//! cascades centred on the camera's focus. `shadow pages` resets the page
//! table, marks the pages the casters touch, allocates and clears them
//! (and culls the model casters per cascade); `shadows` rasterises the
//! casters into the pool with image atomics (no attachments: the render
//! area is the pool's); with a sun disc (`sun.angle` > 0) `shadow tiles`
//! then sums up each drawn page's 16x16-texel tiles for the receivers'
//! soft lookup (`unit_shadows.glsl`'s `shadowSoft`: percentage-closer soft
//! shadows, the tiles skipping the search where nothing or everything is
//! in reach).
//!
//! Each receiver picks its levels from its own pixel ([`ShadowLod`]): the
//! level whose texel matches the pixel's footprint at its view depth, two
//! levels' lit fractions blended, a level that does not cover the filter's
//! footprint passing its share to the next. The page requests
//! (`shadow_reset.comp`) bound each page column's view depths and request
//! a level only where a receiver can pick it; a page holding casters but
//! not requested has no backing, so a lookup there falls back (counted in
//! the history's stats, [`HISTORY_STATS_BYTES`]) rather than reading lit.

use crate::frame::{CascadeUniforms, sun_direction};
use crate::units::Units;
use ae_render_sdk::abi::commands::Barrier;
use ae_render_sdk::abi::module::FrameData;
use ae_render_sdk::abi::table::vk as tvk;
use ae_render_sdk::scene::*;
use ae_render_sdk::{spirv, vk};
use glam::{Mat4, Vec3, Vec4};

pub const CASCADES: usize = ae_render_sdk::abi::module::SHADOW_CASCADES as usize;
/// `shadow_allocate.comp` keeps a thread's pages in the bits of a word, 128 threads.
const _: () = assert!(CASCADES as u32 * LEVEL_PAGES * LEVEL_PAGES <= 128 * 32);
pub const PAGE_TEXELS: u32 = 64;
pub const LEVEL_PAGES: u32 = 32;
pub const LEVEL_TEXELS: u32 = LEVEL_PAGES * PAGE_TEXELS;
pub const POOL_COLUMNS: u32 = 64;
pub const POOL_PAGES: u32 = POOL_COLUMNS * LEVEL_PAGES;
pub const MAP_WIDTH: u32 = POOL_COLUMNS * PAGE_TEXELS;
/// The pool's rows, the page table's, the clear row, then the tiles'
/// summary (`shadow_pages.glsl`: 16-texel tiles, 4x4 to a page).
pub const MAP_HEIGHT: u32 = LEVEL_TEXELS + CASCADES as u32 * LEVEL_PAGES + 1 + LEVEL_PAGES * PAGE_TEXELS / 16;
pub const CASCADE_TEXELS: u32 = LEVEL_TEXELS;
pub const CASTER_REACH: f32 = 400.0;
pub const COLOR_HEIGHT: u32 = 384;
pub const COLOR_WIDTH: u32 = CASCADES as u32 * COLOR_HEIGHT;
const COMMAND_BYTES: u64 = 20;
/// `shadows.history` (`shadow_cache.glsl`): its header (the stats, the
/// pages' counts, the sun mask's read and covered pages' bits, the
/// derived pages to build), then a caster per row.
const HISTORY_HEADER_BYTES: u64 = 4 * (68 + 2 * CASCADES as u64 * LEVEL_PAGES as u64)
    + 4 * (CASCADES as u64 - 1) * (LEVEL_PAGES * LEVEL_PAGES) as u64;
/// The stats' place in the history (`shadow_pages.glsl`'s
/// `SHADOW_STATS_WORD`): bytes from its start, two `uvec4`s.
pub const HISTORY_STATS_BYTES: u64 = 144;
const HISTORY_CASTER_BYTES: u64 = 64;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cascades {
    pub texel: [f32; CASCADES],
    pub axes: [Vec3; 3],
    pub origin: [Vec3; CASCADES],
    pub scale: [Vec3; CASCADES],
    pub tinted: bool,
    /// The finest level's share as the focus distance nears where the
    /// cascades double: 1 to 0 over [`ShadowLod::fade`] of an octave
    /// ([`cascades`]); 1 - the receivers' lowest level of detail
    /// ([`ShadowLod::floor`]) in the frame's ([`frame_cascades`]).
    pub finest_weight: f32,
    /// How far the receivers' level of detail reaches into the coarsest
    /// level (`shadowLodAt`'s ceiling): 0 to 1, linear over the first half
    /// of each octave after the cascades double (a receiver at the ceiling
    /// then reads a finer level than its pixel needs: more pages, no less
    /// detail).
    pub coarsest_weight: f32,
    /// tan(half the sun's angular diameter): 0 for a point sun (hard
    /// shadows).
    pub tan_half: f32,
    /// The receivers' level of detail ([`ShadowLod::uniform`]).
    pub lod: [f32; 4],
}

impl Cascades {
    pub fn uniforms(&self) -> CascadeUniforms {
        CascadeUniforms {
            axes: [
                self.axes[0].extend(if self.tinted { 1.0 } else { 0.0 }).to_array(),
                self.axes[1].extend(self.finest_weight).to_array(),
                self.axes[2].extend(self.tan_half).to_array(),
            ],
            origin: core::array::from_fn(|k| self.origin[k].extend(self.texel[k]).to_array()),
            scale: core::array::from_fn(|k| self.scale[k].extend(1.0).to_array()),
            lod: self.lod,
        }
    }
}

/// How the receivers pick their shadow levels (`shadow_pages.glsl`'s
/// `shadowLodAt` and `shadowPick`, `unit_shadows.glsl`'s `unitShadowAt`:
/// a continuous level from each receiver's pixel footprint, two levels'
/// lit fractions blended), from the module's settings:
/// - `shadows.blend`: the part of each level's step over which the coarse
///   level's share rises, around its middle (`shadowBlendShare`; 0.01 to 1,
///   1 the whole step; default 0.125). Narrower, more receivers read one
///   level alone: one lookup, and one level's pages (at 720p battle2-mech
///   drew 3.20M casters' vertices at 0.125 against 4.83M at 0.5, before
///   the coarse pages were derived); wider, the detail changes over more
///   of the zoom;
/// - `shadows.fade`: the part of an octave of the focus distance, before the
///   cascades double, over which the finest level hands over to the next
///   (0.01 to 1). What is only a few texels tall (a bush, a stone, a twig)
///   shades less at each level, as the lookup's offset is in texels, so this
///   is how much zoom its shadow takes to fade; over a tenth of an octave it
///   was seen to pop;
/// - `shadows.stats`: 1 has the sun mask count its fallbacks, misses and
///   pages read into the history's stats and write each pixel's level
///   shares (`sun mask.levels`; the tests'; its debug build).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShadowLod {
    pub band: f32,
    pub fade: f32,
    pub stats: bool,
}

/// `shadow_pages.glsl`'s `SHADOW_LOD_STATS` mode bit.
const LOD_STATS: u32 = 1;
/// The narrowest blend band: the uniform keeps 1 - band in the mode's
/// fraction, below 1.
const MIN_BAND: f32 = 0.01;
/// `shadows.blend`'s default.
const DEFAULT_BAND: f32 = 0.125;
/// `shadows.fade`'s default.
const DEFAULT_FADE: f32 = 1.0;

impl Default for ShadowLod {
    fn default() -> Self {
        Self {
            band: DEFAULT_BAND,
            fade: DEFAULT_FADE,
            stats: false,
        }
    }
}

impl ShadowLod {
    pub fn new(env: &Env) -> Self {
        Self {
            band: env.setting_or("shadows.blend", DEFAULT_BAND).clamp(MIN_BAND, 1.0),
            fade: env.setting_or("shadows.fade", DEFAULT_FADE).clamp(0.01, 1.0),
            stats: env.setting_or("shadows.stats", 0u8) != 0,
        }
    }

    /// The lowest level of detail at which the next level's share
    /// ([`blend_share`]) is at least `share`: the share rises over `band`
    /// alone, and the finest level's fade is to show it all the way.
    pub fn floor(&self, share: f32) -> f32 {
        if share <= 0.0 {
            return 0.0;
        }
        let band = self.band.clamp(MIN_BAND, 1.0);
        0.5 - 0.5 * band + BLEND_SLACK + share * (band - BLEND_SLACK)
    }

    /// `CascadeUniforms::lod` for a camera of projection `proj` (Vulkan
    /// clip space, column-major) drawn `height` pixels high: metres a
    /// pixel spans per metre of view depth (perspective; its clip w is the
    /// view depth) or, negated, at any depth (orthographic); the cascades'
    /// `coarsest_weight`; 0; the mode, 1 - the band in its fraction.
    pub fn uniform(&self, proj: &[f32; 16], height: u32, coarsest_weight: f32) -> [f32; 4] {
        let h = height.max(1) as f32;
        // |P[1][1]| = 1 / tan(fovY / 2) in perspective, 2 / the view's
        // height in orthographic; P[3][3] tells them apart (0, 1).
        let pixel = 2.0 / (proj[5].abs() * h);
        let pixel = if proj[15] == 0.0 { pixel } else { -pixel };
        let mode = if self.stats { LOD_STATS } else { 0 };
        [
            pixel,
            coarsest_weight,
            0.0,
            mode as f32 + (1.0 - self.band.clamp(MIN_BAND, 1.0)),
        ]
    }
}

/// `shadow_pages.glsl`'s `shadowLodAt` (the host tests' copy): the
/// continuous level of a receiver `z` metres deep in the view.
pub fn lod_at(lod: [f32; 4], z: f32, finest_texel: f32, finest_weight: f32) -> f32 {
    let pixel = if lod[0] >= 0.0 { lod[0] * z.max(0.0) } else { -lod[0] };
    let level = (pixel / finest_texel).max(1.0e-8).log2();
    level.clamp(1.0 - finest_weight, (CASCADES - 2) as f32 + lod[1])
}

/// `shadow_pages.glsl`'s `shadowBlendShare` (the host tests' copy): the
/// coarse level's share at `frac` of a level's step, rising over `band`
/// (`MIN_BAND` or more: wider than the slack).
pub fn blend_share(frac: f32, band: f32) -> f32 {
    ((frac - (0.5 - 0.5 * band) - BLEND_SLACK) / (band - BLEND_SLACK)).clamp(0.0, 1.0)
}

/// Twice `shadow_pages.glsl`'s `SHADOW_LEVEL_SLACK`.
const BLEND_SLACK: f32 = 2.0e-3;

fn light_basis(sun: Vec3) -> (Vec3, Vec3) {
    let helper = if sun.y.abs() < 0.99 { Vec3::Y } else { Vec3::Z };
    let right = helper.cross(sun).normalize();
    (right, sun.cross(right))
}

/// The cascades for a camera (master's `shadow::cascades`).
/// `fade`: [`ShadowLod::fade`].
pub fn cascades(eye: Vec3, forward: Vec3, tan_half: (f32, f32), focus: f32, sun: Vec3, fade: f32) -> Cascades {
    let sun = sun.normalize();
    let (right, up) = light_basis(sun);
    let diagonal = tan_half.0.hypot(tan_half.1);
    let focus_point = eye + forward * focus;
    let coverage = focus * (1.8f32.hypot(2.8 * diagonal));
    let size_log = (coverage * 1.05).log2();
    let octave = size_log.ceil();
    let outer_radius = octave.exp2();
    let finest_weight = ((octave - size_log) / fade).clamp(0.0, 1.0);
    let coarsest_weight = (2.0 * (size_log - (octave - 1.0))).clamp(0.0, 1.0);
    let cz = focus_point.dot(sun);
    let depth_snap = outer_radius * 2.0 / LEVEL_PAGES as f32;
    let zmin = (cz / depth_snap).round() * depth_snap - outer_radius;
    let depth = 2.0 * outer_radius + CASTER_REACH;
    let mut out = Cascades {
        texel: [0.0; CASCADES],
        axes: [right, up, sun],
        origin: [Vec3::ZERO; CASCADES],
        scale: [Vec3::ZERO; CASCADES],
        tinted: false,
        finest_weight,
        coarsest_weight,
        tan_half: 0.0,
        lod: [0.0; 4],
    };
    for k in 0..CASCADES {
        let radius = outer_radius / (1u32 << (CASCADES - 1 - k)) as f32;
        let texel = 2.0 * radius / CASCADE_TEXELS as f32;
        let page = texel * PAGE_TEXELS as f32;
        let snap = |v: f32| (v / page).round() * page;
        let (cx, cy) = (snap(focus_point.dot(right)), snap(focus_point.dot(up)));
        // (Master also kept the matrices; nothing reads them on the GPU.)
        let _ = Mat4::from_cols(
            (right / radius).extend(-cx / radius),
            (up / radius).extend(-cy / radius),
            (sun / depth).extend(-zmin / depth),
            Vec4::W,
        );
        out.texel[k] = texel;
        out.origin[k] = Vec3::new(cx, cy, zmin);
        out.scale[k] = Vec3::new(1.0 / radius, 1.0 / radius, 1.0 / depth);
    }
    out
}

/// The frame's cascades from its camera, for a sun `sun_angle` degrees
/// across, the receivers picking levels by `lod` for a view `height`
/// pixels high.
pub fn frame_cascades(f: &FrameData, tinted: bool, sun_angle: f32, lod: &ShadowLod, height: u32) -> Cascades {
    let eye = Vec3::new(f.eye[0], f.eye[1], f.eye[2]);
    let target = Vec3::new(f.focus[0], f.focus[1], f.focus[2]);
    let tan = (f.eye[3] * 0.5).tan();
    let c = cascades(
        eye,
        (target - eye).normalize(),
        (tan * f.clip[2], tan),
        f.focus[3],
        sun_direction(),
        lod.fade,
    );
    Cascades {
        tinted,
        tan_half: (0.5 * sun_angle.max(0.0).to_radians()).tan(),
        finest_weight: 1.0 - lod.floor(1.0 - c.finest_weight),
        lod: lod.uniform(&f.proj, height, c.coarsest_weight),
        ..c
    }
}

/// The pool and the particles' coloured shadows.
#[derive(Clone, Copy)]
pub struct Maps {
    pub map: ImageId,
    pub color: ImageId,
}

impl Maps {
    pub fn declare<M>(g: &mut Graph<M>, particles: bool) -> Self {
        let map = g.image(
            "shadows.map",
            ImageSpec::color_2d(
                vk::FORMAT_R32_UINT,
                MAP_WIDTH,
                MAP_HEIGHT,
                vk::USAGE_SAMPLED | vk::USAGE_STORAGE,
            ),
            Class::State,
        );
        let color = if particles {
            g.image(
                "shadows.color",
                ImageSpec::color_2d(
                    vk::FORMAT_R16G16B16A16_SFLOAT,
                    COLOR_WIDTH,
                    COLOR_HEIGHT,
                    vk::USAGE_SAMPLED | vk::USAGE_COLOR_ATTACHMENT,
                ),
                Class::Transient,
            )
        } else {
            g.image(
                "shadows.color",
                ImageSpec::color_2d(vk::FORMAT_R16G16B16A16_SFLOAT, 1, 1, vk::USAGE_SAMPLED),
                Class::State,
            )
        };
        Self { map, color }
    }
}

/// The unit shadow casters of one variant.
type Casters = crate::units::ModelPipelines;

pub struct Shadows {
    maps: Maps,
    cache: BufferId,
    reset: PipelineId,
    mark: PipelineId,
    allocate: PipelineId,
    clear: PipelineId,
    tiles: PipelineId,
    derive: PipelineId,
    derives: BufferId,
    cull: PipelineId,
    /// The casters, `[plain, SUB]`.
    casters: [Casters; 2],
    /// The casters riding the waves, `[plain, SUB]`.
    riding: Option<[Casters; 2]>,
    casting: bool,
    /// The sun is a disc: the receivers read the tiles' summary.
    soft: bool,
}

impl Shadows {
    /// The pages and the casters' cull (after the units' cull, before
    /// their pose); [`Self::declare_casters`] draws them.
    pub fn declare<M: 'static>(
        g: &mut Graph<M>,
        units: &Units,
        maps: Maps,
        get: impl Fn(&mut M) -> (&mut Shadows, &Units) + Copy + 'static,
    ) -> Self {
        let rows = units.row_ranges().1 as u64;
        let cache = g.buffer(
            "shadows.history",
            HISTORY_HEADER_BYTES + HISTORY_CASTER_BYTES * rows,
            // Tests probe its stats.
            vk::BUFFER_STORAGE | vk::BUFFER_TRANSFER_DST | vk::BUFFER_TRANSFER_SRC,
            Class::State,
        );
        // `shadow_derive.comp`'s dispatches, levels 1 and up
        // (`shadow_allocate.comp` writes them).
        let derives = g.buffer(
            "shadows.derived",
            16 * (CASCADES as u64 - 1),
            vk::BUFFER_STORAGE | vk::BUFFER_INDIRECT,
            Class::State,
        );
        let compute = |g: &mut Graph<M>, name: &'static str, code: &'static [u8]| {
            g.pipeline(&Pipeline::Compute {
                name,
                code,
                flags: 0,
                spec: Vec::new(),
            })
        };
        let reset = compute(g, "shadow reset", spirv!("shadow_reset.comp"));
        let mark = compute(g, "shadow mark", spirv!("shadow_mark.comp"));
        let allocate = compute(g, "shadow allocate", spirv!("shadow_allocate.comp"));
        let clear = compute(g, "shadow clear", spirv!("shadow_clear.comp"));
        let tiles = compute(g, "shadow tiles", spirv!("shadow_tiles.comp"));
        let derive = compute(g, "shadow derive", spirv!("shadow_derive.comp"));
        let cull = compute(g, "shadow cull", spirv!("shadow_cull.comp"));
        // The models' open pieces cast both sides (the two-sided command
        // groups, as in the camera's draw, units.rs); the rest one. The light's view is mirrored (its up axis
        // runs down the map), so the faces toward the sun wind clockwise
        // there: culling the front ones drops the far sides, which never win
        // the depth, and leaves the map as it was.
        let caster =
            |g: &mut Graph<M>, name: &'static str, vertex: &'static [u8], fragment: &'static [u8], cull: u32| {
                g.pipeline(&Pipeline::Graphics {
                    name,
                    vertex,
                    fragment,
                    topology: tvk::TOPOLOGY_TRIANGLE_LIST,
                    polygon: tvk::POLYGON_FILL,
                    cull,
                    depth: None,
                    colors: Vec::new(),
                    flags: 0,
                    extra: Extra::default(),
                })
            };
        // Each set: [plain, SUB] (submerged rows cast from their depth while
        // the water refracts), and riding the waves when the hulls do.
        // Names: the models' four (opaque, two-sided, masked, masked
        // two-sided: `units::ModelPipelines`).
        let set = |g: &mut Graph<M>, names: [&'static str; 4], code: [(&'static [u8], &'static [u8]); 2]| -> Casters {
            [
                caster(g, names[0], code[0].0, code[0].1, tvk::CULL_FRONT),
                caster(g, names[1], code[0].0, code[0].1, tvk::CULL_NONE),
                caster(g, names[2], code[1].0, code[1].1, tvk::CULL_FRONT),
                caster(g, names[3], code[1].0, code[1].1, tvk::CULL_NONE),
            ]
        };
        let plain = set(
            g,
            [
                "shadow models",
                "shadow models two-sided",
                "shadow models masked",
                "shadow models masked two-sided",
            ],
            [
                (spirv!("units_models_shadow.vert"), spirv!("units_shadow.frag")),
                (
                    spirv!("units_models_shadow_masked.vert"),
                    spirv!("units_models_shadow_masked.frag"),
                ),
            ],
        );
        let sub = units.refract.then(|| {
            set(
                g,
                [
                    "shadow models sub",
                    "shadow models sub two-sided",
                    "shadow models masked sub",
                    "shadow models masked sub two-sided",
                ],
                [
                    (spirv!("units_models_shadow_sub.vert"), spirv!("units_shadow.frag")),
                    (
                        spirv!("units_models_shadow_masked_sub.vert"),
                        spirv!("units_models_shadow_masked.frag"),
                    ),
                ],
            )
        });
        let riding = units.waves.map(|_| {
            let plain = set(
                g,
                [
                    "shadow models riding",
                    "shadow models riding two-sided",
                    "shadow models masked riding",
                    "shadow models masked riding two-sided",
                ],
                [
                    (spirv!("units_models_shadow_wave.vert"), spirv!("units_shadow.frag")),
                    (
                        spirv!("units_models_shadow_masked_wave.vert"),
                        spirv!("units_models_shadow_masked.frag"),
                    ),
                ],
            );
            let sub = units.refract.then(|| {
                set(
                    g,
                    [
                        "shadow models riding sub",
                        "shadow models riding sub two-sided",
                        "shadow models masked riding sub",
                        "shadow models masked riding sub two-sided",
                    ],
                    [
                        (spirv!("units_models_shadow_wave_sub.vert"), spirv!("units_shadow.frag")),
                        (
                            spirv!("units_models_shadow_masked_wave_sub.vert"),
                            spirv!("units_models_shadow_masked.frag"),
                        ),
                    ],
                )
            });
            [plain, sub.unwrap_or(plain)]
        });
        let casters = [plain, sub.unwrap_or(plain)];
        let cs = ShaderStage::Compute;
        let mut pages = Pass::compute("shadow pages")
            .read(units.instances, cs)
            .read_write(units.visible, cs)
            .read_write(units.indirect, cs)
            .image_read_write(maps.map, cs)
            .read_write(cache, cs)
            .write(derives, cs)
            .uniform(units.frame, cs)
            .uniform(units.table, cs);
        pages = units.model_reads(pages, cs);
        g.add_pass(pages.executes(move |m: &mut M, r| {
            let (s, u) = get(m);
            s.record_pages(r, u)
        }));
        Self {
            maps,
            cache,
            reset,
            mark,
            allocate,
            clear,
            tiles,
            derive,
            derives,
            cull,
            casters,
            riding,
            casting: false,
            soft: false,
        }
    }

    /// The casters (after the units' pose and the lights).
    pub fn declare_casters<M: 'static>(
        &self,
        g: &mut Graph<M>,
        units: &Units,
        get: impl Fn(&mut M) -> (&mut Shadows, &Units) + Copy + 'static,
    ) {
        let maps = self.maps;
        let vs = ShaderStage::Vertex;
        let gs = ShaderStage::Graphics;
        let mut draw = Pass::raster("shadows")
            .read(units.instances, vs)
            .read(units.visible, vs)
            .indirect(units.indirect)
            .read(units.palette, vs)
            .uniform(units.frame, gs)
            .uniform(units.table, gs);
        draw = units.model_draw_reads(draw);
        if let Some(waves) = units.waves {
            draw = draw.sampled(waves, vs);
        }
        draw = draw.image_read_write(maps.map, ShaderStage::Fragment);
        g.add_pass(draw.executes(move |m: &mut M, r| {
            let (s, u) = get(m);
            s.record_casters(r, u)
        }));
        // The derived pages, then the tiles' summary (one pass: a pass of
        // its own cost about 5 µs with nothing to derive).
        let tiles = Pass::compute("shadow tiles")
            .image_read_write(maps.map, ShaderStage::Compute)
            .read(self.cache, ShaderStage::Compute)
            .indirect(self.derives);
        g.add_pass(tiles.executes(move |m: &mut M, r| {
            let (s, u) = get(m);
            s.record_tiles(r, u)
        }));
    }

    /// `soft`: the sun is a disc this frame (`Cascades::tan_half` > 0).
    pub fn update(&mut self, casting: bool, soft: bool) {
        self.casting = casting;
        self.soft = soft;
    }

    /// `shadows.history`: the casters' cache and the frame's stats
    /// ([`HISTORY_STATS_BYTES`]), which the sun mask counts into.
    pub fn history(&self) -> BufferId {
        self.cache
    }

    /// The casters are drawn this frame.
    pub fn casting(&self) -> bool {
        self.casting
    }

    /// The sun is a disc this frame.
    pub fn soft(&self) -> bool {
        self.soft
    }

    fn record_pages(&self, r: &mut Recorder<'_>, u: &Units) {
        let map = r.storage_image(self.maps.map);
        let cache = r.storage_buffer(self.cache);
        let mut push = u.push_block();
        push.words = [0, cache, map, 0];
        let step = Barrier::compute();
        r.barrier(step);
        r.push(&push);
        r.bind(self.reset);
        r.dispatch(LEVEL_PAGES / 8, LEVEL_PAGES * CASCADES as u32 / 8, 1);
        r.barrier(step);
        let casting = self.casting && !u.is_empty();
        if casting {
            // Every row a unit may have had: one that went leaves its pages.
            r.bind(self.mark);
            u.dispatch_rows(r, &push, u.shape.capacity);
            r.barrier(step);
        }
        // The allocation's own words: the derived pages' dispatches.
        let mut words = push;
        words.words = [r.storage_buffer(self.derives), cache, map, 0];
        r.push(&words);
        r.bind(self.allocate);
        r.dispatch(1, 1, 1);
        r.barrier(step);
        r.push(&push);
        r.bind(self.clear);
        r.dispatch(POOL_PAGES, 1, 1);
        if casting {
            r.barrier(step);
            r.bind(self.cull);
            u.dispatch_rows(r, &push, u.rows());
        }
    }

    /// The derived pages, from level 1 up (`shadow_derive.comp`); then
    /// each page drawn or derived this frame sums up its tiles
    /// (`shadow_tiles.comp`).
    fn record_tiles(&self, r: &mut Recorder<'_>, u: &Units) {
        if !self.casting || u.is_empty() {
            return;
        }
        let map = r.storage_image(self.maps.map);
        let cache = r.storage_buffer(self.cache);
        r.bind(self.derive);
        for level in 1..CASCADES as u32 {
            if level > 1 {
                r.barrier(Barrier::compute());
            }
            let mut push = u.push_block();
            push.words = [level, cache, map, 0];
            r.push(&push);
            r.dispatch_indirect(self.derives, 16 * (level as u64 - 1));
        }
        if !self.soft {
            return;
        }
        r.barrier(Barrier::compute());
        let mut push = u.push_block();
        push.words = [0, 0, map, 0];
        r.push(&push);
        r.bind(self.tiles);
        r.dispatch(LEVEL_PAGES, LEVEL_PAGES * CASCADES as u32, 1);
    }

    fn record_casters(&self, r: &mut Recorder<'_>, u: &Units) {
        if !self.casting || u.is_empty() {
            return;
        }
        let map = r.storage_image(self.maps.map);
        let shape = u.shape.models;
        if shape.commands == 0 {
            return;
        }
        r.index_buffer(u.model_indices(), 0, true);
        let side = CASCADE_TEXELS;
        let sub = usize::from(u.refracting());
        let ride = self.riding.zip(u.ride);
        let casters = ride.map_or(self.casters[sub], |(c, _)| c[sub]);
        for k in 0..CASCADES as u32 {
            r.viewport(0.0, 0.0, side as f32, side as f32);
            r.scissor(0, 0, side, side);
            let mut push = u.push_block();
            if let Some((_, (patch, image))) = ride {
                patch.push(&mut push);
                push.image(14, image);
            }
            let cascade = (k + 1) as u64 * shape.commands as u64 * COMMAND_BYTES;
            for (pipeline, first, count) in shape.draws(casters) {
                r.bind(pipeline);
                push.words = [k, first, map, 0];
                r.push(&push);
                r.draw_indexed_indirect(
                    u.indirect,
                    cascade + first as u64 * COMMAND_BYTES,
                    count,
                    COMMAND_BYTES as u32,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A perspective projection's `CascadeUniforms::lod` for a vertical
    /// field of view `fov` drawn `height` pixels high (only P[1][1] and
    /// P[3][3] matter).
    fn lod_uniform(lod: &ShadowLod, fov: f32, height: u32) -> [f32; 4] {
        let mut proj = [0.0; 16];
        proj[5] = -1.0 / (0.5 * fov).tan();
        proj[11] = -1.0;
        lod.uniform(&proj, height, 1.0)
    }

    /// The world texel a receiver `ratio` times the focus distance deep
    /// picks: the finest level's texel doubled by its continuous level.
    fn picked_texel(focus: f32, ratio: f32, fov: f32, aspect: f32, height: u32) -> (f32, f32) {
        let tan = (0.5 * fov).tan();
        let eye = Vec3::new(0.0, focus * 0.96, focus * 0.27);
        let forward = -eye.normalize();
        let c = cascades(eye, forward, (tan * aspect, tan), focus, sun_direction(), DEFAULT_FADE);
        let mut u = lod_uniform(&ShadowLod::default(), fov, height);
        u[1] = c.coarsest_weight;
        let lod = lod_at(u, ratio * focus, c.texel[0], c.finest_weight);
        (c.texel[0] * lod.exp2(), lod)
    }

    /// Zooming moves the picked texel smoothly, also as the cascades
    /// double at each octave of the focus distance: the floor
    /// 1 - finest_weight hands the finest level's share to the next before
    /// the jump (over the octave before it),
    /// and the ceiling 1 + coarsest_weight lets the new coarsest level in
    /// after it (over half an octave). At every resolution and depth, the
    /// clamps included.
    #[test]
    fn the_picked_texel_is_continuous_across_the_octaves() {
        let (fov, aspect) = (0.8f32, 4.0 / 3.0);
        for height in [240, 720, 1080, 2160] {
            for ratio in [0.25f32, 0.5, 1.0, 2.0, 4.0, 8.0] {
                let mut focus = 40.0f32;
                let (mut last, _) = picked_texel(focus, ratio, fov, aspect, height);
                let mut worst = 0.0f32;
                while focus < 4000.0 {
                    focus *= 1.001;
                    let (texel, _) = picked_texel(focus, ratio, fov, aspect, height);
                    worst = worst.max((texel / last).log2().abs());
                    last = texel;
                }
                // 0.1% of zoom moves a texel by 0.0014 octaves, at the
                // ceiling by twice that.
                assert!(
                    worst < 0.005,
                    "{height} px, ratio {ratio}: the picked texel jumps {worst} octaves"
                );
            }
        }
    }

    /// The floor alone (the ceiling held at 2) pops: the check above
    /// sees the coarsest level's jump.
    #[test]
    fn a_fixed_ceiling_pops_at_the_octave() {
        let (fov, aspect, height, ratio) = (0.8f32, 4.0 / 3.0, 240, 1.0);
        let texel = |focus: f32| {
            let tan = (0.5 * fov).tan();
            let eye = Vec3::new(0.0, focus * 0.96, focus * 0.27);
            let c = cascades(
                eye,
                -eye.normalize(),
                (tan * aspect, tan),
                focus,
                sun_direction(),
                DEFAULT_FADE,
            );
            let u = lod_uniform(&ShadowLod::default(), fov, height);
            c.texel[0] * lod_at(u, ratio * focus, c.texel[0], c.finest_weight).exp2()
        };
        let mut focus = 40.0f32;
        let mut worst = 0.0f32;
        while focus < 4000.0 {
            worst = worst.max((texel(focus * 1.001) / texel(focus)).log2().abs());
            focus *= 1.001;
        }
        assert!(worst > 0.2, "{worst}");
    }

    /// Where the receivers' levels land for the GPU tests' camera (320x240,
    /// 0.8 rad, 160 m): not all at the clamps, or zooming shows nothing.
    #[test]
    fn the_test_camera_spans_fractional_levels() {
        let lods: Vec<f32> = [0.5f32, 1.0, 1.5, 2.0, 3.0]
            .iter()
            .map(|&r| picked_texel(160.0, r, 0.8, 4.0 / 3.0, 240).1)
            .collect();
        eprintln!("levels at 0.5, 1, 1.5, 2, 3 x the focus distance: {lods:?}");
        assert!(lods.windows(2).all(|w| w[0] <= w[1]));
        assert!(lods.iter().any(|&l| l > 0.0 && l < (CASCADES - 1) as f32));
    }

    /// The blended level (the fine level plus the coarse one's share)
    /// rises continuously and never falls as the LOD rises, at any band;
    /// the whole step's band is the LOD itself.
    #[test]
    fn the_blend_band_keeps_the_level_continuous() {
        for band in [1.0, 0.5, 0.25, 0.01] {
            let blended = |lod: f32| lod.floor() + blend_share(lod.fract(), band);
            let mut last = blended(0.0);
            let step = 1.0e-4;
            for i in 1..30_000 {
                let lod = i as f32 * step;
                let b = blended(lod);
                assert!(b >= last - 1e-6, "band {band}: falls at {lod}");
                // The steepest rise: 1 / (band - the slack) a unit of LOD.
                assert!(
                    b - last <= step / (band - 2.0e-3) * 1.01 + 1e-5,
                    "band {band}: jumps at {lod} ({last} to {b})"
                );
                last = b;
            }
        }
        // The whole step's band: the LOD, but for the slack's start.
        for lod in [0.1f32, 0.5, 0.9, 1.3] {
            assert!((lod.floor() + blend_share(lod.fract(), 1.0) - lod).abs() < 2.1e-3);
        }
        assert_eq!(blend_share(0.3, 0.25), 0.0);
        assert_eq!(blend_share(0.7, 0.25), 1.0);
    }

    /// The finest level's fade shows all the way, at any band: the lowest
    /// level of detail gives the coarse level the share it asks for.
    #[test]
    fn the_floor_gives_the_coarse_level_its_share() {
        for band in [0.01, 0.125, 0.5, 1.0] {
            let lod = ShadowLod {
                band,
                ..ShadowLod::default()
            };
            assert_eq!(lod.floor(0.0), 0.0);
            for share in [0.01, 0.3, 0.7, 1.0] {
                let got = blend_share(lod.floor(share), band);
                assert!((got - share).abs() < 1e-3, "band {band}: {got}, not {share}");
            }
        }
    }

    #[test]
    fn modes_reach_the_uniform() {
        let lod = ShadowLod {
            band: 0.25,
            stats: true,
            ..ShadowLod::default()
        };
        let u = lod_uniform(&lod, 0.8, 240);
        assert_eq!(u[3] as u32, LOD_STATS);
        assert!((1.0 - u[3].fract() - 0.25).abs() < 1e-5);
        assert!((u[0] - 2.0 * 0.4f32.tan() / 240.0).abs() < 1e-7);
    }
}
