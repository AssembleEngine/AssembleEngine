//! The water's planar reflection (master's `water/reflect.rs`, the terrain's
//! and the units' mirror passes): the scene drawn mirrored in the water's
//! plane into half-resolution targets with several samples a pixel, whose mean
//! and its blurred levels the surface samples. The
//! terrain culls its leaves for the mirrored camera from the LOD's list; the
//! units' cull fills the mirror's lists beside the camera's.

use crate::frame::{frustum_planes, mat};
use crate::lights::LightBuffers;
use crate::terrain::{DEPTH_FORMAT, Received, SCENE_FORMAT, Terrain};
use crate::units::Units;
use ae_render_sdk::abi::commands::Barrier;
use ae_render_sdk::abi::module::{DECLARE_SAMPLES_8, FrameData};
use ae_render_sdk::abi::table::vk as tvk;
use ae_render_sdk::scene::*;
use ae_render_sdk::{spirv, vk};
use glam::{Mat4, Quat, Vec3};

/// The mirrored camera (`terrain_common.glsl` under `MIRROR`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MirrorFrame {
    view_proj: [f32; 16],
    eye: [f32; 4],
    planes: [[f32; 4]; 6],
}

impl MirrorFrame {
    pub fn new(view_proj: Mat4, eye: Vec3, level: f32) -> Self {
        let reflect =
            Mat4::from_scale_rotation_translation(Vec3::new(1.0, -1.0, 1.0), Quat::IDENTITY, Vec3::Y * (2.0 * level));
        let view_proj = view_proj * reflect;
        Self {
            view_proj: view_proj.to_cols_array(),
            eye: reflect.transform_point3(eye).extend(1.0).to_array(),
            planes: frustum_planes(view_proj),
        }
    }

    pub fn of(f: &FrameData, level: f32) -> Self {
        Self::new(mat(&f.view_proj), Vec3::new(f.eye[0], f.eye[1], f.eye[2]), level)
    }
}

/// Bytes the units' frame block grows by: the mirror and the inverse
/// view-projection (the mirror cull unprojects the water's screen boxes).
pub const UNIT_MIRROR_BYTES: usize = size_of::<MirrorFrame>() + 64;

/// The reflection targets' extent for `divisor` (2: half resolution).
pub fn scaled_extent(width: u32, height: u32, divisor: u32) -> (u32, u32) {
    let d = divisor.max(1);
    (width.div_ceil(d), height.div_ceil(d))
}

/// The mirror's lists for the units (declared before their cull).
#[derive(Clone, Copy)]
pub struct UnitMirror {
    pub visible: BufferId,
    pub indirect: BufferId,
    /// The water tiles the units' cull reads (units_mirror_cull.glsl): one
    /// word per tile, then their summed-area table.
    pub water: BufferId,
}

/// The water tiles' grid over the camera's screen (units_mirror_cull.glsl
/// WATER_TILES_X, WATER_TILES_Y).
pub const WATER_TILES_X: u32 = 128;
pub const WATER_TILES_Y: u32 = 72;
pub const WATER_TILES: u32 = WATER_TILES_X * WATER_TILES_Y;
const WATER_TILE_WORDS: u64 = (WATER_TILES + (WATER_TILES_X + 1) * (WATER_TILES_Y + 1)) as u64;

impl UnitMirror {
    pub fn declare_sizes<M>(g: &mut Graph<M>, visible_bytes: u64, indirect_bytes: u64) -> Self {
        let storage = vk::BUFFER_STORAGE;
        Self {
            visible: g.buffer("units.visible_reflect", visible_bytes, storage, Class::Transient),
            indirect: g.buffer(
                "units.indirect_reflect",
                indirect_bytes,
                storage | vk::BUFFER_INDIRECT | vk::BUFFER_TRANSFER_DST,
                Class::Transient,
            ),
            water: g.buffer("units.water_tiles", WATER_TILE_WORDS * 4, storage, Class::Transient),
        }
    }
}

/// The mirror image's levels, each half the size of the one before. The last
/// is as wide as the water's waves move its look-up at most
/// (`water_reflect.glsl` REFLECT_SHIFT, 0.08 of the screen's width: 123 texels
/// of 1,536).
const MIPS: u32 = 8;
/// The mirrored scene's samples a pixel, the most of these the device has. A
/// lamp seen from afar is a pixel or two of the half-size image, and each
/// sample hit or missed changes its light by as much: from 900 m, zooming, by
/// 5% a frame at 4 and by 2% at 8 (and 7% with one, the waves' look-up aside).
/// A triangle's pixel is shaded once whatever the samples.
pub fn samples(env: &Env) -> u32 {
    let most = if env.has(DECLARE_SAMPLES_8) { 8 } else { 4 };
    let n = env.setting_or("water.reflection_samples", most);
    assert!(
        matches!(n, 2 | 4 | 8),
        "water.reflection_samples={n}: expected 2, 4 or 8"
    );
    n
}
/// `mirror_mips.comp`'s group, texels a side.
const MIPS_GROUP: u32 = 8;

pub struct Reflection {
    /// What the water samples: the mirrored scene and its blurred levels.
    pub mirror: ImageId,
    color: ImageId,
    mips: PipelineId,
    extent: (u32, u32),
    levels: u32,
    depth: ImageId,
    leaves: BufferId,
    indirect: BufferId,
    prepare: PipelineId,
    cull: PipelineId,
    draw: PipelineId,
    units: Option<(UnitMirror, crate::units::ModelPipelines)>,
}

impl Reflection {
    /// The mirror's targets, the terrain's cull and draw, the units' draw.
    #[allow(clippy::too_many_arguments)]
    pub fn declare<M: 'static>(
        g: &mut Graph<M>,
        width: u32,
        height: u32,
        divisor: u32,
        samples: u32,
        needed: Option<BufferId>,
        terrain: &Terrain,
        shadows: bool,
        received: Received,
        lights: LightBuffers,
        units: Option<&Units>,
        get: impl Fn(&mut M) -> (&Reflection, &Terrain, Option<&Units>) + Copy + 'static,
    ) -> Self {
        let (w, h) = scaled_extent(width, height, divisor);
        let color = g.image(
            "water.reflection",
            ImageSpec {
                samples,
                ..ImageSpec::color_2d(SCENE_FORMAT, w, h, vk::USAGE_COLOR_ATTACHMENT | vk::USAGE_SAMPLED)
            },
            Class::Transient,
        );
        let levels = MIPS.min(w.max(h).max(1).ilog2() + 1);
        let mirror = g.image(
            "water.reflection.mips",
            ImageSpec {
                mip_levels: levels,
                ..ImageSpec::color_2d(
                    SCENE_FORMAT,
                    w,
                    h,
                    vk::USAGE_STORAGE | vk::USAGE_SAMPLED | vk::USAGE_TRANSFER_SRC,
                )
            },
            // (A transient image gets no handle per level.)
            Class::State,
        );
        let depth = g.image(
            "water.reflection.depth",
            ImageSpec {
                samples,
                ..ImageSpec::depth_2d(DEPTH_FORMAT, w, h, vk::USAGE_DEPTH_STENCIL_ATTACHMENT)
            },
            Class::Transient,
        );
        let storage = vk::BUFFER_STORAGE;
        let leaves = g.buffer(
            "terrain.leaves_reflect",
            terrain.leaves_bytes(),
            storage,
            Class::Transient,
        );
        let indirect = g.buffer(
            "terrain.indirect_reflect",
            64,
            storage | vk::BUFFER_INDIRECT,
            Class::Transient,
        );
        let compute = |g: &mut Graph<M>, name: &'static str, code: &'static [u8], spec: Vec<u32>| {
            g.pipeline(&Pipeline::Compute {
                name,
                code,
                flags: 0,
                spec,
            })
        };
        let prepare = compute(g, "cbt prepare mirror", spirv!("cbt_prepare_mirror.comp"), Vec::new());
        let cull = compute(g, "cbt update mirror", spirv!("cbt_update_mirror.comp"), Vec::new());
        let mips = compute(g, "mirror mips", spirv!("mirror_mips.comp"), vec![samples]);
        // Drawn with the winding flipped (`front_face(true)`): the unit
        // models cull back faces as the camera's draw does (units.rs).
        let mirrored = |g: &mut Graph<M>,
                        name: &'static str,
                        vertex: &'static [u8],
                        fragment: &'static [u8],
                        extra: Extra,
                        cull: u32| {
            g.pipeline(&Pipeline::Graphics {
                name,
                vertex,
                fragment,
                topology: tvk::TOPOLOGY_TRIANGLE_LIST,
                polygon: tvk::POLYGON_FILL,
                cull,
                depth: Some(DepthTarget {
                    format: DEPTH_FORMAT,
                    test: true,
                    write: true,
                    compare: tvk::COMPARE_GREATER_OR_EQUAL,
                }),
                colors: vec![ColorTarget::new(SCENE_FORMAT, Blend::Off)],
                flags: PIPELINE_DYNAMIC_FRONT_FACE,
                extra,
            })
        };
        let draw = mirrored(
            g,
            "terrain mirror",
            spirv!("terrain_mirror.vert"),
            spirv!("terrain_mirror.frag"),
            Extra {
                // (The decals' three and the layers' own shadows: none here.)
                spec: vec![u32::from(shadows), 0, 1, 0, 0, u32::from(terrain.tinted())],
                depth_bias: [0.0, 0.0],
                vertex_bindings: vec![VertexBinding {
                    stride: 16,
                    per_instance: false,
                }],
                vertex_attributes: vec![VertexAttribute {
                    location: 0,
                    binding: 0,
                    format: 108,
                    offset: 0,
                }],
                samples,
            },
            tvk::CULL_NONE,
        );
        let unit_pipelines = units
            .and_then(|u| u.mirror.map(|mirror| (u, mirror)))
            .map(|(_, mirror)| {
                let models = {
                    let model = |g: &mut Graph<M>, name: &'static str, fragment: &'static [u8], cull: u32| {
                        mirrored(
                            g,
                            name,
                            spirv!("units_models_mirror.vert"),
                            fragment,
                            Extra {
                                samples,
                                ..Extra::default()
                            },
                            cull,
                        )
                    };
                    let (opaque, masked) = (
                        spirv!("units_models_opaque_mirror.frag"),
                        spirv!("units_models_masked_mirror.frag"),
                    );
                    [
                        model(g, "units models mirror", opaque, tvk::CULL_BACK),
                        model(g, "units models mirror two-sided", opaque, tvk::CULL_NONE),
                        model(g, "units models masked mirror", masked, tvk::CULL_BACK),
                        model(g, "units models masked mirror two-sided", masked, tvk::CULL_NONE),
                    ]
                };
                (mirror, models)
            });
        let cs = ShaderStage::Compute;
        let pass = terrain.cbt_reads(Pass::compute("terrain cull reflect"), cs);
        let pass = match needed {
            Some(flag) => pass.read(flag, cs),
            None => pass,
        };
        let wr = Role::StorageBufferWrite(cs);
        g.add_pass(
            pass.discard(leaves, wr)
                .discard(indirect, wr)
                .executes(move |m: &mut M, r| {
                    let (x, t, _) = get(m);
                    x.record_cull(r, t, needed)
                }),
        );
        let (vs, gs, fs) = (ShaderStage::Vertex, ShaderStage::Graphics, ShaderStage::Fragment);
        let pass = terrain
            .mirror_reads(Pass::raster("terrain reflect"), gs)
            .read(leaves, vs)
            .indirect(indirect)
            .color_clear(color, [0.0; 4])
            .depth_clear(depth, 0.0);
        let pass = lights.reads(received.sampled_shadows(terrain.ground_reads(pass, gs)), fs);
        g.add_pass(pass.executes(move |m: &mut M, r| {
            let (x, t, _) = get(m);
            x.record_terrain(r, t)
        }));
        if let Some((u, mirror)) = units.and_then(|u| u.mirror.map(|m| (u, m))) {
            let pass = Pass::raster("units reflect")
                .read(u.instances, vs)
                .read(mirror.visible, vs)
                .indirect(mirror.indirect)
                .read(u.palette, vs)
                .uniform(u.frame, gs)
                .uniform(u.table, gs)
                .color(color, LoadOp::Load)
                .depth(depth, LoadOp::Load);
            let mut pass = u.model_draw_reads(pass);
            if let Some(waves) = u.waves {
                pass = pass.sampled(waves, vs);
            }
            let pass = lights.reads(received.sampled_shadows(terrain.ground_reads(pass, gs)), fs);
            g.add_pass(pass.executes(move |m: &mut M, r| {
                let (x, t, u) = get(m);
                if let (Some(u), true) = (u, t.water_drawn()) {
                    x.record_units(r, u)
                }
            }));
        }
        g.add_pass(
            Pass::compute("mirror mips")
                .sampled(color, cs)
                .discard(mirror, Role::StorageImageReadWrite(cs))
                .executes(move |m: &mut M, r| {
                    let (x, t, _) = get(m);
                    x.record_mips(r, t)
                }),
        );
        Self {
            mirror,
            color,
            mips,
            extent: (w, h),
            levels,
            depth,
            leaves,
            indirect,
            prepare,
            cull,
            draw,
            units: unit_pipelines,
        }
    }

    fn record_cull(&self, r: &mut Recorder<'_>, t: &Terrain, needed: Option<BufferId>) {
        if !t.water_drawn() {
            return;
        }
        let order = Barrier {
            src_stages: Barrier::COMPUTE | Barrier::DRAW_INDIRECT,
            src_access: Barrier::SHADER_WRITE | Barrier::INDIRECT_READ,
            dst_stages: Barrier::COMPUTE | Barrier::DRAW_INDIRECT,
            dst_access: Barrier::SHADER_READ | Barrier::SHADER_WRITE | Barrier::INDIRECT_READ,
        };
        let mut push = t.push_block();
        if let Some(flag) = needed {
            push.words2[0] = r.storage_buffer(flag);
        }
        push.words2[1] = u32::from(needed.is_some());
        push.words[1] = t.index_count();
        push.words[2] = r.storage_buffer(self.leaves);
        push.words[3] = r.storage_buffer(self.indirect);
        r.push(&push);
        r.bind(self.prepare);
        r.dispatch(1, 1, 1);
        r.barrier(order);
        r.bind(self.cull);
        r.dispatch_indirect(self.indirect, 0);
        r.barrier(order);
        push.words[0] = 1;
        r.push(&push);
        r.bind(self.prepare);
        r.dispatch(1, 1, 1);
    }

    fn record_terrain(&self, r: &mut Recorder<'_>, t: &Terrain) {
        if !t.water_drawn() {
            return;
        }
        let mut push = t.push_block();
        push.words[2] = r.storage_buffer(self.leaves);
        push.words[3] = r.storage_buffer(self.indirect);
        r.bind(self.draw);
        r.push(&push);
        t.bind_submesh(r);
        r.front_face(true);
        r.draw_indexed_indirect(self.indirect, 3 * 4, 1, 0);
    }

    /// The mirrored scene's samples averaged into level 0, and each level from the one
    /// before it.
    fn record_mips(&self, r: &mut Recorder<'_>, t: &Terrain) {
        if !t.water_drawn() {
            return;
        }
        let mut push = t.push_block();
        push.words2[0] = r.sampled(self.color);
        r.bind(self.mips);
        for level in 0..self.levels {
            let from = match level {
                0 => NO_INDEX,
                _ => {
                    r.barrier(Barrier::compute());
                    r.storage_image_mip(self.mirror, level - 1)
                }
            };
            let (w, h) = ((self.extent.0 >> level).max(1), (self.extent.1 >> level).max(1));
            push.words = [r.storage_image_mip(self.mirror, level), from, w, h];
            r.push(&push);
            r.dispatch(w.div_ceil(MIPS_GROUP), h.div_ceil(MIPS_GROUP), 1);
        }
    }

    fn record_units(&self, r: &mut Recorder<'_>, u: &Units) {
        let Some((mirror, models)) = &self.units else {
            return;
        };
        let mut push = u.push_block();
        if let Some((patch, image)) = u.ride {
            patch.push(&mut push);
            push.image(14, image);
        }
        push.words[2] = r.storage_buffer(mirror.visible);
        push.words[3] = r.storage_buffer(mirror.indirect);
        u.record_mirror(r, push, mirror.indirect, *models);
    }
}
