//! The units' shadows (master's `shadow.rs` and the units' shadow passes):
//! virtual shadow pages in an unsigned depth pool over three clipmap
//! cascades centred on the camera's focus. `shadow pages` resets the page
//! table, marks the pages the casters touch, allocates and clears them
//! (and culls the model casters per cascade); `shadows` rasterises the
//! casters into the pool with image atomics (no attachments: the render
//! area is the pool's); with a sun disc (`sun.angle` > 0) `shadow tiles`
//! then sums up each drawn page's 16x16-texel tiles for the receivers'
//! soft lookup (`unit_shadows.glsl`'s `shadowSoft`: percentage-closer soft
//! shadows, the tiles skipping the search where nothing or everything is
//! in reach).

use crate::frame::{CascadeUniforms, sun_direction};
use crate::units::Units;
use ae_render_sdk::abi::commands::Barrier;
use ae_render_sdk::abi::module::FrameData;
use ae_render_sdk::abi::table::vk as tvk;
use ae_render_sdk::scene::*;
use ae_render_sdk::{spirv, vk};
use glam::{Mat4, Vec3, Vec4};

pub const CASCADES: usize = 3;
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
const DART_COMMAND_BYTES: u64 = 16;
/// `shadows.history` (`shadow_cache.glsl`): its header, then a caster per
/// row.
const HISTORY_HEADER_BYTES: u64 = 160;
const HISTORY_CASTER_BYTES: u64 = 64;
/// The header's dart draws, one a cascade (`ShadowCache::darts`).
const HISTORY_DARTS: u64 = 112;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cascades {
    pub texel: [f32; CASCADES],
    pub axes: [Vec3; 3],
    pub origin: [Vec3; CASCADES],
    pub scale: [Vec3; CASCADES],
    pub tinted: bool,
    pub finest_weight: f32,
    /// tan(half the sun's angular diameter): 0 for a point sun (hard
    /// shadows).
    pub tan_half: f32,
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
        }
    }
}

fn light_basis(sun: Vec3) -> (Vec3, Vec3) {
    let helper = if sun.y.abs() < 0.99 { Vec3::Y } else { Vec3::Z };
    let right = helper.cross(sun).normalize();
    (right, sun.cross(right))
}

/// The cascades for a camera (master's `shadow::cascades`).
pub fn cascades(eye: Vec3, forward: Vec3, tan_half: (f32, f32), focus: f32, sun: Vec3) -> Cascades {
    let sun = sun.normalize();
    let (right, up) = light_basis(sun);
    let diagonal = tan_half.0.hypot(tan_half.1);
    let focus_point = eye + forward * focus;
    let coverage = focus * (1.8f32.hypot(2.8 * diagonal));
    let size_log = (coverage * 1.05).log2();
    let octave = size_log.ceil();
    let outer_radius = octave.exp2();
    let t = ((octave - size_log) / 0.1).clamp(0.0, 1.0);
    let finest_weight = t * t * (3.0 - 2.0 * t);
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
        tan_half: 0.0,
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
/// across.
pub fn frame_cascades(f: &FrameData, tinted: bool, sun_angle: f32) -> Cascades {
    let eye = Vec3::new(f.eye[0], f.eye[1], f.eye[2]);
    let target = Vec3::new(f.focus[0], f.focus[1], f.focus[2]);
    let tan = (f.eye[3] * 0.5).tan();
    Cascades {
        tinted,
        tan_half: (0.5 * sun_angle.max(0.0).to_radians()).tan(),
        ..cascades(
            eye,
            (target - eye).normalize(),
            (tan * f.clip[2], tan),
            f.focus[3],
            sun_direction(),
        )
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
#[derive(Clone, Copy)]
struct Casters {
    dart: PipelineId,
    model: Option<crate::units::ModelPipelines>,
}

pub struct Shadows {
    maps: Maps,
    cache: BufferId,
    reset: PipelineId,
    mark: PipelineId,
    allocate: PipelineId,
    clear: PipelineId,
    tiles: PipelineId,
    cull: Option<PipelineId>,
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
        let capacity = units.shape.capacity as u64;
        let cache = g.buffer(
            "shadows.history",
            HISTORY_HEADER_BYTES + HISTORY_CASTER_BYTES * capacity,
            vk::BUFFER_STORAGE | vk::BUFFER_TRANSFER_DST | vk::BUFFER_INDIRECT,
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
        let models = units.shape.models.is_some();
        let reset = compute(g, "shadow reset", spirv!("shadow_reset.comp"));
        let mark = compute(
            g,
            "shadow mark",
            if models {
                spirv!("shadow_mark_models.comp")
            } else {
                spirv!("shadow_mark.comp")
            },
        );
        let allocate = compute(g, "shadow allocate", spirv!("shadow_allocate.comp"));
        let clear = compute(g, "shadow clear", spirv!("shadow_clear.comp"));
        let tiles = compute(g, "shadow tiles", spirv!("shadow_tiles.comp"));
        let cull = models.then(|| compute(g, "shadow cull", spirv!("shadow_cull.comp")));
        // The darts cast both sides, and so do the models' open pieces (the
        // two-sided command groups, as in the camera's draw, units.rs); the
        // rest of the models one. The light's view is mirrored (its up axis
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
        // Names: the darts', then the models' four (opaque, two-sided,
        // masked, masked two-sided: `units::ModelPipelines`).
        let set = |g: &mut Graph<M>, names: [&'static str; 5], code: [(&'static [u8], &'static [u8]); 3]| {
            let dart = caster(g, names[0], code[0].0, code[0].1, tvk::CULL_NONE);
            let model = models.then(|| {
                [
                    caster(g, names[1], code[1].0, code[1].1, tvk::CULL_FRONT),
                    caster(g, names[2], code[1].0, code[1].1, tvk::CULL_NONE),
                    caster(g, names[3], code[2].0, code[2].1, tvk::CULL_FRONT),
                    caster(g, names[4], code[2].0, code[2].1, tvk::CULL_NONE),
                ]
            });
            Casters { dart, model }
        };
        let plain = set(
            g,
            [
                "shadow darts",
                "shadow models",
                "shadow models two-sided",
                "shadow models masked",
                "shadow models masked two-sided",
            ],
            [
                (spirv!("units_shadow.vert"), spirv!("units_shadow.frag")),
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
                    "shadow darts sub",
                    "shadow models sub",
                    "shadow models sub two-sided",
                    "shadow models masked sub",
                    "shadow models masked sub two-sided",
                ],
                [
                    (spirv!("units_shadow_sub.vert"), spirv!("units_shadow.frag")),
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
                    "shadow darts riding",
                    "shadow models riding",
                    "shadow models riding two-sided",
                    "shadow models masked riding",
                    "shadow models masked riding two-sided",
                ],
                [
                    (spirv!("units_shadow_wave.vert"), spirv!("units_shadow.frag")),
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
                        "shadow darts riding sub",
                        "shadow models riding sub",
                        "shadow models riding sub two-sided",
                        "shadow models masked riding sub",
                        "shadow models masked riding sub two-sided",
                    ],
                    [
                        (spirv!("units_shadow_wave_sub.vert"), spirv!("units_shadow.frag")),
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
            .indirect(self.cache)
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
        let tiles = Pass::compute("shadow tiles").image_read_write(maps.map, ShaderStage::Compute);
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
        let rows = u.rows();
        if self.casting && rows != 0 {
            r.bind(self.mark);
            r.dispatch(u.shape.capacity.div_ceil(64), 1, 1);
            r.barrier(step);
        }
        r.bind(self.allocate);
        r.dispatch(1, 1, 1);
        r.barrier(step);
        r.bind(self.clear);
        r.dispatch(POOL_PAGES, 1, 1);
        if let Some(cull) = self.cull.filter(|_| self.casting && rows != 0) {
            r.barrier(step);
            r.bind(cull);
            r.dispatch(rows.div_ceil(64), 1, 1);
        }
    }

    /// Each page drawn this frame sums up its tiles (`shadow_tiles.comp`).
    fn record_tiles(&self, r: &mut Recorder<'_>, u: &Units) {
        if !self.casting || !self.soft || u.rows() == 0 {
            return;
        }
        let map = r.storage_image(self.maps.map);
        let mut push = u.push_block();
        push.words = [0, 0, map, 0];
        r.push(&push);
        r.bind(self.tiles);
        r.dispatch(LEVEL_PAGES, LEVEL_PAGES * CASCADES as u32, 1);
    }

    fn record_casters(&self, r: &mut Recorder<'_>, u: &Units) {
        let rows = u.rows();
        if !self.casting || rows == 0 {
            return;
        }
        let map = r.storage_image(self.maps.map);
        let models = u.shape.models.filter(|m| m.commands > 0);
        if let (Some(_), Some(indices)) = (models, u.model_indices()) {
            r.index_buffer(indices, 0, true);
        }
        let side = CASCADE_TEXELS;
        let sub = usize::from(u.refracting());
        let ride = self.riding.zip(u.ride);
        let casters = ride.map_or(self.casters[sub], |(c, _)| c[sub]);
        for k in 0..CASCADES as u32 {
            r.viewport(0.0, 0.0, side as f32, side as f32);
            r.scissor(0, 0, side, side);
            r.bind(casters.dart);
            let mut push = u.push_block();
            if let Some((_, (patch, image))) = ride {
                patch.push(&mut push);
                push.image(14, image);
            }
            push.words = [k, 0, map, 0];
            r.push(&push);
            // No instances where the cascade has no page to draw.
            r.draw_indirect(self.cache, HISTORY_DARTS + k as u64 * DART_COMMAND_BYTES, 1, 0);
            if let (Some(shape), Some(pipelines)) = (models, casters.model) {
                let total = shape.commands;
                let cascade = DART_COMMAND_BYTES + (k + 1) as u64 * total as u64 * COMMAND_BYTES;
                for (pipeline, first, count) in shape.draws(pipelines) {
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
}
