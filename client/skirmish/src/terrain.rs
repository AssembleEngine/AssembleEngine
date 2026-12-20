//! The terrain (master's `terrain/renderer.rs`): a CBT level of detail over
//! the engine's heights and the module's error pyramid (`pyramid.rs`), and the draw of its leaves (one
//! 16-triangle sub-mesh instance per leaf, one indexed indirect draw).
//!
//! The tree, bits, snapshot, leaves, indirect arguments and the sub-mesh
//! are `State` (one copy, built up frame to frame); their first contents
//! are uploaded once ([`Terrain::update`] on a fresh frame). The frame
//! block and the handle table are `Upload`.

use crate::frame::{FrameUbo, MAX_DRAW_LEAVES, on};
use crate::leb::{self, Cbt};
use crate::lights::LightBuffers;
use crate::program::slice_bytes;
use crate::settings::Config;
use crate::vision::Look;
use ae_render_sdk::abi::commands::Barrier;
use ae_render_sdk::abi::module::{FRAME_STATE_FRESH, FrameData, debug};
use ae_render_sdk::abi::table::vk as tvk;
use ae_render_sdk::scene::*;
use ae_render_sdk::{spirv, vk};

pub const SCENE_FORMAT: u32 = vk::FORMAT_R16G16B16A16_SFLOAT;
pub const GLOW_FORMAT: u32 = vk::FORMAT_B10G11R11_UFLOAT_PACK32;
pub const DEPTH_FORMAT: u32 = vk::FORMAT_D32_SFLOAT;
/// The depth prepass's visibility buffer (`visibility.glsl`).
pub const VISIBILITY_FORMAT: u32 = vk::FORMAT_R32G32_UINT;
const LEAF_BYTES: u64 = 32;
const IND_WORDS: usize = 16;
const MODE_SPLIT: u32 = 0;
const MODE_MERGE: u32 = 1;
const MODE_NONE: u32 = 2;

/// The scene's targets every opaque draw writes.
#[derive(Clone, Copy)]
pub struct Targets {
    pub scene: ImageId,
    pub glow: ImageId,
    pub depth: ImageId,
    /// The depth prepass's visibility buffer.
    pub visibility: ImageId,
    /// What the depth prepass draws into and the shading reads: `depth`
    /// and `visibility`, or with MSAA their multisampled twins, which
    /// `visibility::Multisampled` copies sample 0 of into those.
    pub prepass_depth: ImageId,
    pub prepass_visibility: ImageId,
}

/// The depth prepass's colour target: the visibility buffer.
pub fn prepass_targets() -> Vec<ColorTarget> {
    vec![ColorTarget::new(VISIBILITY_FORMAT, Blend::Off)]
}

/// Images the terrain samples that other features own: the units' shadow
/// pool and the particles' coloured shadows, the decals' arrays, the
/// vision planes, the decal list. Stand-ins until those features exist.
#[derive(Clone, Copy)]
pub struct Received {
    pub shadow_map: ImageId,
    pub shadow_color: ImageId,
    pub decal_atlas: ImageId,
    pub decal_surface: ImageId,
    pub decal_normals: ImageId,
    pub decal_cones: ImageId,
    pub vision: BufferId,
    pub decals: BufferId,
    pub decal_materials: BufferId,
}

impl Received {
    pub fn stand_ins<M>(g: &mut Graph<M>, vision: bool, maps: Option<crate::shadows::Maps>) -> Self {
        let one = |g: &mut Graph<M>, name: &str, format: u32, layers: u32| {
            g.image(
                name,
                ImageSpec {
                    layers,
                    ..ImageSpec::color_2d(format, 1, 1, vk::USAGE_SAMPLED)
                },
                Class::State,
            )
        };
        // Two layers make an array view (the shaders read arrays).
        Self {
            shadow_map: match maps {
                Some(m) => m.map,
                None => one(g, "shadows.map", vk::FORMAT_R32_UINT, 1),
            },
            shadow_color: match maps {
                Some(m) => m.color,
                None => one(g, "shadows.color", vk::FORMAT_R16G16B16A16_SFLOAT, 1),
            },
            decal_atlas: one(g, "decals.atlas", vk::FORMAT_R8G8B8A8_SRGB, 2),
            decal_surface: one(g, "decals.surface", vk::FORMAT_R8G8B8A8_UNORM, 2),
            decal_normals: one(g, "decals.normals", 78, 2), // R16G16_SNORM
            decal_cones: one(g, "decals.cones", vk::FORMAT_R32G32B32A32_SFLOAT, 2),
            vision: if vision {
                g.engine_buffer("engine.vision")
            } else {
                g.buffer("vision.none", 16, vk::BUFFER_STORAGE, Class::State)
            },
            decals: g.buffer("decals.none", 16, vk::BUFFER_STORAGE, Class::State),
            decal_materials: g.buffer("decals.materials.none", 16, vk::BUFFER_STORAGE, Class::State),
        }
    }

    /// The decals' atlas from the engine and the module's list.
    pub fn with_decals<M>(self, g: &mut Graph<M>, list: BufferId) -> Self {
        Self {
            decal_atlas: g.engine_image("engine.decals.atlas"),
            decal_surface: g.engine_image("engine.decals.surface"),
            decal_normals: g.engine_image("engine.decals.normals"),
            decal_cones: g.engine_image("engine.decals.cones"),
            decals: list,
            decal_materials: g.engine_buffer("engine.decals.materials"),
            ..self
        }
    }

    /// A unit pass's shadow reads.
    pub fn sampled_shadows<M>(&self, pass: Pass<M>) -> Pass<M> {
        self.sampled_shadows_at(pass, ShaderStage::Fragment)
    }

    /// The same, in `stage` (the visibility buffer's compute shading).
    pub fn sampled_shadows_at<M>(&self, pass: Pass<M>, stage: ShaderStage) -> Pass<M> {
        pass.sampled(self.shadow_map, stage).sampled(self.shadow_color, stage)
    }

    /// Every image and buffer the terrain's shading reads (the water's
    /// surface reads the same).
    pub fn sampled_all<M>(&self, pass: Pass<M>) -> Pass<M> {
        self.sampled(pass)
    }

    fn sampled<M>(&self, pass: Pass<M>) -> Pass<M> {
        self.sampled_at(pass, ShaderStage::Fragment)
    }

    fn sampled_at<M>(&self, pass: Pass<M>, f: ShaderStage) -> Pass<M> {
        pass.sampled(self.shadow_map, f)
            .sampled(self.shadow_color, f)
            .sampled(self.decal_atlas, f)
            .sampled(self.decal_surface, f)
            .sampled(self.decal_normals, f)
            .sampled(self.decal_cones, f)
            .read(self.vision, f)
            .read(self.decals, f)
            .read(self.decal_materials, f)
    }
}

/// The ground's images: the engine's inputs, and the module's own from
/// its heights.
#[derive(Clone, Copy)]
pub struct GroundInputs {
    pub heights: ImageId,
    /// The LOD's error pyramid and errors (`pyramid.rs`).
    pub pyramid: ImageId,
    pub errors: ImageId,
    pub materials: ImageId,
    pub shadows: ImageId,
    /// The clouds' noise (`clouds.rs`; none without clouds), read wherever
    /// the hills' shadows are.
    pub clouds: Option<ImageId>,
    /// The sky that lights surfaces and that they reflect (`sky.rs`).
    pub sky: crate::sky::SkyInputs,
    /// The ground's slopes (`slopes.rs`; its normal).
    pub slopes: ImageId,
    /// The fog of war's field and its cloud bank (`vision.rs`; none without
    /// an observer).
    pub fog: Option<[ImageId; 2]>,
    pub albedo: ImageId,
    pub normals: ImageId,
    pub noise: ImageId,
    pub table: BufferId,
}

impl GroundInputs {
    /// A unit pass's ground reads: the heights, the hill shadows, the
    /// slopes, the pyramid.
    pub fn sampled_heights<M>(&self, pass: Pass<M>, stage: ShaderStage) -> Pass<M> {
        self.sampled_clouds(pass, stage)
            .sampled(self.heights, stage)
            .sampled(self.shadows, stage)
            .sampled(self.slopes, stage)
            .sampled(self.pyramid, stage)
    }

    /// The clouds' noise, when there are clouds.
    pub fn sampled_clouds<M>(&self, pass: Pass<M>, stage: ShaderStage) -> Pass<M> {
        match self.clouds {
            Some(clouds) => pass.sampled(clouds, stage),
            None => pass,
        }
    }

    /// The engine's ground images, with `heights` declared already and the
    /// hills' shadows, the slopes and the error pyramid the module's
    /// (`hills.rs`, `slopes.rs`, `pyramid.rs`).
    #[allow(clippy::too_many_arguments)]
    pub fn declare<M>(
        g: &mut Graph<M>,
        heights: ImageId,
        shadows: ImageId,
        slopes: ImageId,
        clouds: Option<ImageId>,
        sky: crate::sky::SkyInputs,
        pyramid: &crate::pyramid::Pyramid,
        fog: Option<[ImageId; 2]>,
    ) -> Self {
        Self {
            heights,
            pyramid: pyramid.pyramid,
            errors: pyramid.errors,
            materials: g.engine_image("engine.ground.materials"),
            shadows,
            clouds,
            sky,
            slopes,
            fog,
            albedo: g.engine_image("engine.tileset.albedo"),
            normals: g.engine_image("engine.tileset.normals"),
            noise: g.engine_image("engine.tileset.noise"),
            table: g.engine_buffer("engine.tileset.table"),
        }
    }

    fn sampled<M>(&self, pass: Pass<M>, stage: ShaderStage) -> Pass<M> {
        let pass = match self.fog {
            Some([field, bank]) => pass.sampled(field, stage).sampled(bank, stage),
            None => pass,
        };
        self.sampled_clouds(self.sky.reads(pass, stage), stage)
            .sampled(self.heights, stage)
            .sampled(self.pyramid, stage)
            .sampled(self.errors, stage)
            .sampled(self.materials, stage)
            .sampled(self.shadows, stage)
            .sampled(self.slopes, stage)
            .sampled(self.albedo, stage)
            .sampled(self.normals, stage)
            .sampled(self.noise, stage)
            .uniform(self.table, stage)
    }
}

/// The terrain's samplers: nearest and linear clamped, linear repeating
/// with mips, the shadows' colour and depth, the decals', the tilesets', the
/// sky map's.
#[derive(Clone, Copy)]
pub struct Samplers([SamplerId; 8]);

impl Samplers {
    /// The sky map's: clamped, linear between mips too (`sky_map.glsl`).
    pub const SKY: usize = 7;

    pub fn declare<M>(g: &mut Graph<M>) -> Self {
        let clamp = |filter, mipmap| Sampler {
            mag: filter,
            min: filter,
            mipmap,
            address: [tvk::ADDRESS_CLAMP_TO_EDGE; 3],
            compare: None,
            anisotropy: 0.0,
            min_lod: 0.0,
            max_lod: 1000.0,
            border: tvk::BORDER_FLOAT_TRANSPARENT_BLACK,
        };
        let nearest = clamp(tvk::FILTER_NEAREST, tvk::MIPMAP_NEAREST);
        let linear = clamp(tvk::FILTER_LINEAR, tvk::MIPMAP_NEAREST);
        let repeat = Sampler {
            anisotropy: 8.0,
            mipmap: tvk::MIPMAP_LINEAR,
            address: [tvk::ADDRESS_REPEAT, tvk::ADDRESS_REPEAT, tvk::ADDRESS_CLAMP_TO_EDGE],
            ..linear
        };
        let shadow_color = Sampler { max_lod: 0.0, ..linear };
        let shadow = Sampler {
            max_lod: 0.0,
            ..nearest
        };
        Self([
            g.sampler(&nearest),
            g.sampler(&linear),
            g.sampler(&repeat),
            g.sampler(&shadow_color),
            g.sampler(&shadow),
            // The decals': anisotropic (master's, at most 8).
            g.sampler(&Sampler {
                anisotropy: 8.0,
                ..linear
            }),
            // The tilesets': the repeating one at 4x. On cliffs 8x cost the
            // terrain pass 4 to 6% more at 3840x2160 (docs/tilesets.md), for
            // distant ripples a little sharper from a low camera.
            g.sampler(&Sampler {
                anisotropy: 4.0,
                ..repeat
            }),
            g.sampler(&Sampler {
                mipmap: tvk::MIPMAP_LINEAR,
                ..linear
            }),
        ])
    }

    pub fn index(&self, ix: &Indices<'_>, at: usize) -> u32 {
        ix.sampler(self.0[at])
    }
}

pub struct Terrain {
    pub max_depth: u32,
    pub frame: BufferId,
    pub table: BufferId,
    tree: BufferId,
    bits: BufferId,
    snap: BufferId,
    pub leaves: BufferId,
    pub indirect: BufferId,
    vertices: BufferId,
    indices: BufferId,
    prepare: PipelineId,
    update: PipelineId,
    reduce: PipelineId,
    draw: PipelineId,
    /// The draw with decals, one per relief mode (with decals).
    decal_draws: Option<[PipelineId; crate::decals::RELIEF_MODES]>,
    /// The refraction pass handles the water column when these pipelines draw.
    owner: Option<(PipelineId, Option<[PipelineId; crate::decals::RELIEF_MODES]>)>,
    /// This frame's relief mode when decals may be on screen.
    pub decals_live: Option<u32>,
    wire: PipelineId,
    /// The fog of war's looks over the shaded terrain (with an observer).
    fog: Option<FogLooks>,
    /// The depth prepass's draw.
    prepass: PipelineId,
    ground: GroundInputs,
    received: Received,
    samplers: Samplers,
    lights: LightBuffers,
    /// This frame's push block (images, samplers, table).
    push: Push,
    update_lod: bool,
    wireframe: bool,
    water: bool,
    init: Option<(Cbt, Vec<[i32; 4]>, Vec<u16>)>,
    index_count: u32,
}

/// The CBT's depth for a map whose root square is `root` cells.
pub fn max_depth(root: u32) -> u32 {
    let k = root.trailing_zeros();
    (2 * k - 1).clamp(13, 30)
}

impl Terrain {
    /// Declare the LOD and the draw (master's `terrain lod` and `terrain`).
    #[allow(clippy::too_many_arguments)]
    pub fn declare<M: 'static>(
        g: &mut Graph<M>,
        c: &Config,
        ground: GroundInputs,
        received: Received,
        lights: LightBuffers,
        samplers: Samplers,
        extra_frame_bytes: usize,
        refract: bool,
        get: impl Fn(&mut M) -> &mut Terrain + Copy + 'static,
    ) -> Self {
        let max_depth = max_depth(c.ground.root_cells);
        let cbt = Cbt::new(max_depth);
        let (weights, idx) = leb::build_submesh();
        let vertices: Vec<[i32; 4]> = weights.iter().map(|w| [w[0], w[1], w[2], 0]).collect();
        let storage = vk::BUFFER_STORAGE | vk::BUFFER_TRANSFER_DST;
        let bytes = |v: usize| (v as u64).max(16);
        let tree = g.buffer("terrain.tree", bytes(4 * cbt.tree.len()), storage, Class::State);
        let bits = g.buffer(
            "terrain.bits",
            bytes(4 * cbt.bits.len()),
            storage | vk::BUFFER_TRANSFER_SRC,
            Class::State,
        );
        let snap = g.buffer("terrain.snapshot", bytes(4 * cbt.bits.len()), storage, Class::State);
        let capacity = MAX_DRAW_LEAVES.min(1 << max_depth);
        let leaves = g.buffer("terrain.leaves", capacity as u64 * LEAF_BYTES, storage, Class::State);
        let indirect = g.buffer(
            "terrain.indirect",
            4 * IND_WORDS as u64,
            storage | vk::BUFFER_INDIRECT | vk::BUFFER_TRANSFER_SRC,
            Class::State,
        );
        let vb = g.buffer(
            "terrain.submesh.vertices",
            16 * vertices.len() as u64,
            vk::BUFFER_VERTEX | vk::BUFFER_TRANSFER_DST,
            Class::State,
        );
        let ib = g.buffer(
            "terrain.submesh.indices",
            (2 * idx.len() as u64).next_multiple_of(4),
            vk::BUFFER_INDEX | vk::BUFFER_TRANSFER_DST,
            Class::State,
        );
        let frame = g.buffer(
            "terrain.frame",
            (size_of::<FrameUbo>() + extra_frame_bytes) as u64,
            vk::BUFFER_UNIFORM,
            Class::Upload,
        );
        let table = g.buffer(
            "terrain.handles",
            4 * crate::program::TABLE_WORDS as u64,
            vk::BUFFER_UNIFORM,
            Class::Upload,
        );
        let compute = |g: &mut Graph<M>, name: &'static str, code: &'static [u8]| {
            g.pipeline(&Pipeline::Compute {
                name,
                code,
                flags: 0,
                spec: Vec::new(),
            })
        };
        let prepare = compute(g, "cbt prepare", spirv!("cbt_prepare.comp"));
        let update = compute(g, "cbt update", spirv!("cbt_update.comp"));
        let reduce = compute(g, "cbt reduce", spirv!("cbt_reduce.comp"));
        // The shading is a compute dispatch over the visibility buffer's
        // terrain pixels (`terrain.frag`'s RESOLVE, `visibility.rs`).
        let shading = |g: &mut Graph<M>, name: &'static str, code: &'static [u8], decals: Option<u32>| {
            g.pipeline(&Pipeline::Compute {
                name,
                code,
                flags: 0,
                // Unit shadows, decals, the decals' relief mode.
                spec: vec![u32::from(c.shadows), u32::from(decals.is_some()), decals.unwrap_or(0)],
            })
        };
        // The shading and, with decals, one per relief mode.
        let set = |g: &mut Graph<M>, names: [&'static str; 4], code: &'static [u8]| {
            let draw = shading(g, names[0], code, None);
            let decals = c
                .decals
                .then(|| [0, 1, 2].map(|mode| shading(g, names[1 + mode as usize], code, Some(mode))));
            (draw, decals)
        };
        let (draw, decal_draws) = set(
            g,
            [
                "terrain",
                "terrain decals",
                "terrain decals normal",
                "terrain decals rcsm",
            ],
            if c.msaa > 1 {
                spirv!("terrain_resolve_ms.comp")
            } else {
                spirv!("terrain_resolve.comp")
            },
        );
        // Defer the water tint to the refraction pass only when it runs.
        let owner = refract.then(|| {
            set(
                g,
                [
                    "terrain refract",
                    "terrain refract decals",
                    "terrain refract decals normal",
                    "terrain refract decals rcsm",
                ],
                if c.msaa > 1 {
                    spirv!("terrain_refract_owner_resolve_ms.comp")
                } else {
                    spirv!("terrain_refract_owner_resolve.comp")
                },
            )
        });
        let fog = ground.fog.map(|[field, bank]| {
            // The shaders' LOOK is constant 3, after the shading's own.
            let mut look = |name: &'static str, code: &'static [u8], look: Look| {
                g.pipeline(&Pipeline::Compute {
                    name,
                    code,
                    flags: 0,
                    spec: vec![u32::from(c.shadows), 0, 0, look as u32],
                })
            };
            let code: &'static [u8] = if c.msaa > 1 {
                spirv!("fog_look_ms.comp")
            } else {
                spirv!("fog_look.comp")
            };
            FogLooks {
                field,
                bank,
                looks: Look::ALL.map(|l| look("terrain fog of war", code, l)),
                clouds: [Look::Clouds, Look::LivingClouds]
                    .map(|l| look("terrain fog clouds", spirv!("fog_clouds.comp"), l)),
                live: None,
            }
        });
        // Cull the hidden side: faces turned away from the eye, where rays
        // leave the ground through far slopes before they meet it again.
        // `terrain.vert` winds every leaf as the LEB's roots wind, and with
        // the engine's view and projection the ground facing the eye then
        // winds clockwise in framebuffer space. The front face is
        // counter-clockwise (`ae_render::scene::pipelines`), so the visible
        // ground is the back face: the pipelines cull FRONT
        // (`terrain_culls_its_hidden_side` checks it).
        let cull = if c.terrain_cull {
            tvk::CULL_FRONT
        } else {
            tvk::CULL_NONE
        };
        let samples = c.msaa;
        let vertex_input = || Extra {
            vertex_bindings: vec![VertexBinding {
                stride: 16,
                per_instance: false,
            }],
            vertex_attributes: vec![VertexAttribute {
                location: 0,
                binding: 0,
                format: 108, // R32G32B32A32_SINT
                offset: 0,
            }],
            ..Extra::default()
        };
        // The depth prepass: the draw's vertex shader with only its
        // position and surface (`invariant gl_Position`), its cull and
        // vertex input.
        let prepass = g.pipeline(&Pipeline::Graphics {
            name: "terrain prepass",
            vertex: spirv!("terrain_prepass.vert"),
            fragment: spirv!("prepass_terrain.frag"),
            topology: tvk::TOPOLOGY_TRIANGLE_LIST,
            polygon: tvk::POLYGON_FILL,
            cull,
            // Strictly nearer: the units come first in the prepass, and
            // where the ground ties a unit's depth (a block's base) the
            // unit keeps the pixel.
            depth: Some(DepthTarget {
                compare: tvk::COMPARE_GREATER,
                ..crate::settings::depth_target()
            }),
            colors: prepass_targets(),
            flags: 0,
            extra: Extra {
                samples,
                ..vertex_input()
            },
        });
        // The wireframe (debug), drawn by the prepass over the surfaces into
        // the visibility buffer only (`prepass_wire.frag`; the terrain's
        // shading draws its lines); it tests the depth and writes none.
        let wire = g.pipeline(&Pipeline::Graphics {
            name: "terrain wire",
            vertex: spirv!("terrain_prepass.vert"),
            fragment: spirv!("prepass_wire.frag"),
            topology: tvk::TOPOLOGY_TRIANGLE_LIST,
            polygon: tvk::POLYGON_LINE,
            cull,
            depth: Some(DepthTarget {
                write: false,
                ..crate::settings::depth_target()
            }),
            colors: prepass_targets(),
            flags: 0,
            extra: Extra {
                depth_bias: [4.0, 1.0],
                samples,
                ..vertex_input()
            },
        });
        let rw = Role::StorageBufferReadWrite(ShaderStage::Compute);
        let lod = Pass::compute("terrain lod")
            .access(tree, rw)
            .access(bits, rw)
            .access(snap, rw)
            .access(leaves, rw)
            .access(indirect, rw)
            .uniform(frame, ShaderStage::Compute)
            .uniform(table, ShaderStage::Compute);
        g.add_pass(
            ground
                .sampled(lod, ShaderStage::Compute)
                .executes(move |m: &mut M, r| get(m).record_lod(r)),
        );
        Self {
            max_depth,
            frame,
            table,
            tree,
            bits,
            snap,
            leaves,
            indirect,
            vertices: vb,
            indices: ib,
            prepare,
            update,
            reduce,
            draw,
            decal_draws,
            owner,
            decals_live: None,
            wire,
            fog,
            prepass,
            ground,
            received,
            samplers,
            lights,
            push: Push::default(),
            update_lod: true,
            wireframe: false,
            water: false,
            index_count: idx.len() as u32,
            init: Some((cbt, vertices, idx)),
        }
    }

    /// The shading (master's `terrain`), after everything that writes what
    /// it samples (the shadow pool): a compute dispatch over the visibility
    /// buffer's terrain pixels (`visibility.rs`), reading the prepass's
    /// depth and the buffer.
    pub fn declare_draw<M: 'static>(
        &self,
        g: &mut Graph<M>,
        targets: Targets,
        lights: LightBuffers,
        shading: crate::visibility::Shading,
        sun: Option<crate::sun_mask::SunMask>,
        get: impl Fn(&mut M) -> &mut Terrain + Copy + 'static,
    ) {
        let (frame, table, leaves) = (self.frame, self.table, self.leaves);
        let (ground, received) = (self.ground, self.received);
        let (depth, v) = (targets.prepass_depth, targets.prepass_visibility);
        let cs = ShaderStage::Compute;
        let pass = Pass::compute("terrain")
            .uniform(frame, cs)
            .uniform(table, cs)
            .read(leaves, cs)
            .sampled(depth, cs)
            .sampled(v, cs);
        let pass = shading.reads(pass);
        let pass = lights.reads(received.sampled_at(ground.sampled(pass, cs), cs), cs);
        let pass = match sun {
            Some(sun) => sun.reads(pass, cs),
            None => pass,
        };
        g.add_pass(pass.executes(move |m: &mut M, r| {
            let images = (r.sampled(depth), r.sampled(v));
            get(m).record_resolve(r, images, &shading, sun)
        }));
    }

    /// The fog of war's look over what [`Self::declare_draw`] shaded, before
    /// anything draws over it: the bank of cloud at half the view's size
    /// `(w, h)` (looks C and D, `fog_clouds.comp`), then the look in place
    /// (`fog_look.comp`).
    pub fn declare_fog<M: 'static>(
        &self,
        g: &mut Graph<M>,
        targets: Targets,
        shading: crate::visibility::Shading,
        (w, h): (u32, u32),
        get: impl Fn(&mut M) -> &mut Terrain + Copy + 'static,
    ) {
        let Some(fog) = self.fog else {
            return;
        };
        let (depth, v) = (targets.prepass_depth, targets.prepass_visibility);
        let size = (w.div_ceil(2), h.div_ceil(2));
        let clouds = g.image(
            "terrain fog clouds",
            ImageSpec::color_2d(
                vk::FORMAT_R16G16B16A16_SFLOAT,
                size.0,
                size.1,
                vk::USAGE_STORAGE | vk::USAGE_SAMPLED,
            ),
            Class::Transient,
        );
        let cs = ShaderStage::Compute;
        g.add_pass(
            Pass::compute("terrain fog clouds")
                .uniform(self.frame, cs)
                .uniform(self.table, cs)
                .sampled(fog.field, cs)
                .sampled(fog.bank, cs)
                .sampled(targets.depth, cs)
                .discard(clouds, Role::StorageImageWrite(cs))
                .executes(move |m: &mut M, r| {
                    let t = get(m);
                    let Some(pipeline) = t.fog.and_then(|f| f.live_clouds()) else {
                        return;
                    };
                    let mut push = t.push;
                    push.words = [r.sampled(targets.depth), r.storage_image(clouds), 0, 0];
                    r.bind(pipeline);
                    r.push(&push);
                    r.dispatch(size.0.div_ceil(8), size.1.div_ceil(8), 1);
                }),
        );
        let pass = Pass::compute("terrain fog of war")
            .uniform(self.frame, cs)
            .uniform(self.table, cs)
            .read(self.received.vision, cs)
            .sampled(fog.field, cs)
            .sampled(clouds, cs)
            .sampled(depth, cs)
            .sampled(v, cs);
        g.add_pass(shading.reads(pass).executes(move |m: &mut M, r| {
            let t = get(m);
            let Some(pipeline) = t.fog.and_then(|f| f.live_look()) else {
                return;
            };
            let mut push = t.push;
            push.image(12, r.sampled(clouds));
            let images = (r.sampled(depth), r.sampled(v));
            record_pixels(r, pipeline, push, images, &shading);
        }));
    }

    /// A compute pass's reads of the terrain's frame block and handle
    /// table, with the heights (the sun mask's, `sun_mask.rs`, which pushes
    /// the terrain's block).
    pub fn frame_reads<M>(&self, pass: Pass<M>, stage: ShaderStage) -> Pass<M> {
        let pass = pass.uniform(self.frame, stage).uniform(self.table, stage);
        self.ground.sampled_heights(pass, stage)
    }

    /// The depth prepass's reads (its draw's vertex stage); `ground`: the
    /// heights too (the units' reads declare them when units are drawn).
    pub fn prepass_reads<M>(&self, pass: Pass<M>, ground: bool) -> Pass<M> {
        let vs = ShaderStage::Vertex;
        let pass = pass
            .read(self.leaves, vs)
            .indirect(self.indirect)
            .vertex(self.vertices)
            .index(self.indices)
            .uniform(self.frame, ShaderStage::Graphics)
            .uniform(self.table, ShaderStage::Graphics);
        match ground {
            true => self.ground.sampled_heights(pass, ShaderStage::Graphics),
            false => pass,
        }
    }

    /// The leaves' depth and surfaces in the depth prepass, then the
    /// wireframe's lines over them (debug, when it is on).
    pub fn record_prepass(&self, r: &mut Recorder<'_>) {
        r.bind(self.prepass);
        r.push(&self.push);
        r.vertex_buffer(0, self.vertices, 0);
        r.index_buffer(self.indices, 0, false);
        r.draw_indexed_indirect(self.indirect, 3 * 4, 1, 0);
        if self.wireframe {
            r.bind(self.wire);
            r.push(&self.push);
            r.draw_indexed_indirect(self.indirect, 3 * 4, 1, 0);
        }
    }

    /// The leaves' buffer size (the mirror's cull writes as many).
    pub fn leaves_bytes(&self) -> u64 {
        MAX_DRAW_LEAVES.min(1 << self.max_depth) as u64 * LEAF_BYTES
    }

    pub fn index_count(&self) -> u32 {
        self.index_count
    }

    /// A compute pass's reads of the LOD's tree and list (the mirror's
    /// cull).
    pub fn cbt_reads<M>(&self, pass: Pass<M>, stage: ShaderStage) -> Pass<M> {
        pass.read(self.tree, stage)
            .read(self.bits, stage)
            .read(self.leaves, stage)
            .read(self.indirect, stage)
            .uniform(self.frame, stage)
            .uniform(self.table, stage)
    }

    /// The mirrored draw's reads (its vertex shader decodes from the bits).
    pub fn mirror_reads<M>(&self, pass: Pass<M>, stage: ShaderStage) -> Pass<M> {
        pass.read(self.bits, stage)
            .vertex(self.vertices)
            .index(self.indices)
            .uniform(self.frame, stage)
            .uniform(self.table, stage)
    }

    /// Bind the sub-mesh's vertices and indices.
    pub fn bind_submesh(&self, r: &mut Recorder<'_>) {
        r.vertex_buffer(0, self.vertices, 0);
        r.index_buffer(self.indices, 0, false);
    }

    /// The frame block, the handle table and the push block; the first
    /// contents of the State buffers on a fresh frame. `tail` follows the
    /// block (the mirror, the underwater constants).
    pub fn update(&mut self, f: &FrameData, ix: &Indices<'_>, ubo: &FrameUbo, tail: &[u8], up: &mut Uploads) {
        if f.flags & FRAME_STATE_FRESH != 0
            && let Some((cbt, vertices, idx)) = &self.init
        {
            up.write(self.tree, 0, slice_bytes(&cbt.tree));
            up.write(self.bits, 0, slice_bytes(&cbt.bits));
            let mut words = [0u32; IND_WORDS];
            words[3] = self.index_count;
            up.write_pod(self.indirect, 0, &words);
            up.write(self.vertices, 0, slice_bytes(vertices));
            let mut idx = idx.clone();
            if idx.len() % 2 == 1 {
                idx.push(0);
            }
            up.write(self.indices, 0, slice_bytes(&idx));
        }
        up.write(self.frame, 0, crate::program::bytes_of(ubo));
        if !tail.is_empty() {
            up.write(self.frame, size_of::<FrameUbo>() as u64, tail);
        }
        let r = &self.received;
        let mut handles = vec![
            ix.uniform(self.frame),
            ix.storage_buffer(self.tree),
            ix.storage_buffer(self.bits),
            ix.storage_buffer(self.snap),
            ix.storage_buffer(self.leaves),
            ix.storage_buffer(self.indirect),
            ix.uniform(self.ground.table),
            ix.storage_buffer(r.vision),
            ix.storage_buffer(r.decals),
            ix.storage_buffer(r.decal_materials),
        ];
        handles.extend(self.lights.handles(ix));
        // The ground's slopes, a sampled image (the push block's image
        // slots are taken; `terrain_common.glsl`'s slopeTex).
        debug_assert_eq!(handles.len(), 13);
        handles.push(ix.sampled(self.ground.slopes));
        // The fog of war's field and cloud bank, two more.
        handles.extend(self.ground.fog.map_or([0; 2], |fog| fog.map(|i| ix.sampled(i))));
        up.write_pod(self.table, 0, &handles);
        let gi = &self.ground;
        let mut push = Push::default();
        for (at, image) in [
            gi.pyramid,
            gi.heights,
            gi.errors,
            gi.materials,
            gi.albedo,
            gi.normals,
            gi.shadows,
            r.shadow_map,
            r.shadow_color,
            r.decal_atlas,
            r.decal_surface,
            gi.noise,
        ]
        .into_iter()
        .enumerate()
        {
            push.image(at, ix.sampled(image));
        }
        push.image(14, ix.sampled(r.decal_normals));
        push.image(15, ix.sampled(r.decal_cones));
        for s in 0..7 {
            push.sampler(s, self.samplers.index(ix, s));
        }
        push.table(ix.uniform(self.table));
        self.push = push;
        self.update_lod = !on(f, debug::LOD_FROZEN);
        self.water = ubo.cfg[2] & crate::frame::FLAG_WATER != 0;
        self.wireframe = on(f, debug::WIREFRAME);
        if let Some(fog) = &mut self.fog {
            let vision = ubo.cfg[2] & crate::frame::FLAG_VISION != 0;
            fog.live = vision.then_some(crate::vision::choice());
        }
    }

    /// The push block of the terrain's passes (the water's surface uses it).
    pub fn push_block(&self) -> Push {
        self.push
    }

    /// The surface is drawn this frame.
    pub fn water_drawn(&self) -> bool {
        self.water
    }

    /// The ground's and the tileset's reads (the water's surface reads
    /// them too).
    pub fn ground_reads<M>(&self, pass: Pass<M>, stage: ShaderStage) -> Pass<M> {
        self.ground.sampled(pass, stage)
    }

    fn record_lod(&self, r: &mut Recorder<'_>) {
        let full = Barrier {
            src_stages: 0x10000,
            src_access: 0x10000,
            dst_stages: 0x10000,
            dst_access: 0x8000 | 0x10000,
        };
        let push = |r: &mut Recorder<'_>, mode: u32, write_draw: u32, level: u32| {
            let mut block = self.push;
            block.words = [mode, write_draw, level, 0];
            r.push(&block);
        };
        let t = self.max_depth - 5;
        r.barrier(full);
        let pass = |r: &mut Recorder<'_>, mode: u32, write_draw: bool| {
            // Decode against a snapshot so in-flight splits and merges
            // cannot disturb it.
            r.copy(self.bits, 0, self.snap, 0, WHOLE_SIZE);
            r.barrier(full);
            r.bind(self.prepare);
            push(r, 0, write_draw as u32, 0);
            r.dispatch(1, 1, 1);
            r.barrier(full);
            r.bind(self.update);
            push(r, mode, write_draw as u32, 0);
            r.dispatch_indirect(self.indirect, 0);
            r.barrier(full);
            if mode != MODE_NONE {
                r.bind(self.reduce);
                push(r, 0, 0, 0);
                r.dispatch(((1u32 << t) / 256).max(1), 1, 1);
                r.barrier(full);
                for level in (8..t).rev() {
                    push(r, 1, 0, level);
                    r.dispatch(((1u32 << level) / 256).max(1), 1, 1);
                    r.barrier(full);
                }
                push(r, 2, 0, 0);
                r.dispatch(1, 1, 1);
                r.barrier(full);
            }
        };
        if self.update_lod {
            pass(r, MODE_SPLIT, false);
            pass(r, MODE_MERGE, true);
        } else {
            pass(r, MODE_NONE, true);
        }
        r.bind(self.prepare);
        push(r, 1, 0, 0);
        r.dispatch(1, 1, 1);
        r.barrier(full);
    }

    /// The shading's pipeline this frame (the sea floor's owner while the
    /// water is drawn, the decals' relief mode) and its push block.
    fn shading(&self) -> (PipelineId, Push) {
        let owner = self.owner.filter(|_| self.water);
        let (draw, decal_draws) = owner.unwrap_or((self.draw, self.decal_draws));
        let draw = decal_draws
            .zip(self.decals_live)
            .map_or(draw, |(p, mode)| p[mode as usize]);
        (draw, self.push)
    }

    /// The shading from the visibility buffer (`terrain.frag`'s RESOLVE):
    /// `images`, the depth's and the buffer's indices; the sun mask in
    /// place of the shadow map and the coloured shadows (images 7, 8).
    fn record_resolve(
        &self,
        r: &mut Recorder<'_>,
        (depth, visibility): (u32, u32),
        shading: &crate::visibility::Shading,
        sun: Option<crate::sun_mask::SunMask>,
    ) {
        let (pipeline, mut push) = self.shading();
        if let Some(sun) = sun {
            push.image(7, r.sampled(sun.mask)).image(8, r.sampled(sun.tint));
        }
        record_pixels(r, pipeline, push, (depth, visibility), shading);
    }
}

/// `pipeline` over the visibility buffer's terrain pixels.
fn record_pixels(
    r: &mut Recorder<'_>,
    pipeline: PipelineId,
    mut push: Push,
    (depth, visibility): (u32, u32),
    shading: &crate::visibility::Shading,
) {
    let [pixels, spans, scene, glow] = shading.indices(r);
    push.words[0] = pixels;
    push.words[1] = spans;
    push.words[2] = shading.samples_index(r);
    push.words2[0] = depth;
    push.words2[1] = visibility;
    push.words2[2] = scene;
    push.image(13, glow);
    r.bind(pipeline);
    r.push(&push);
    shading.dispatch(r, crate::visibility::KIND_TERRAIN);
}

/// The fog of war's looks over the main view's terrain, a pipeline each.
#[derive(Clone, Copy)]
struct FogLooks {
    /// `vision.rs`'s distances and billows.
    field: ImageId,
    bank: ImageId,
    looks: [PipelineId; Look::ALL.len()],
    /// The bank of cloud's, [`Look::Clouds`]' and [`Look::LivingClouds`]'.
    clouds: [PipelineId; 2],
    /// This frame's look (none: no fog of war).
    live: Option<Look>,
}

impl FogLooks {
    fn live_look(&self) -> Option<PipelineId> {
        Some(self.looks[self.live? as usize])
    }

    fn live_clouds(&self) -> Option<PipelineId> {
        match self.live? {
            Look::Clouds => Some(self.clouds[0]),
            Look::LivingClouds => Some(self.clouds[1]),
            _ => None,
        }
    }
}
