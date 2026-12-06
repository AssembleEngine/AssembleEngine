//! The units (master's `units.rs`, the draw side): the instance rows the
//! feed makes from the render world (`feed.rs`), each class drawn as a
//! dart or as its model. Each frame uploads the rows, the animation
//! table's writes, the rows' palette ranges and their model lights'
//! offsets; here are the GPU's passes: the indirect commands' reset, the
//! cull into the visible lists (every view's append queues the rows it
//! draws for the pose, as the shadows' cull does), the animation table's
//! writes and the poses of the queued rows (`pose.rs`), the model lights'
//! append (inside the `lights` pass), and the draws.

use crate::frame::{CascadeUniforms, frustum_planes, mat, sun_direction};
use crate::lights::LightBuffers;
use crate::program::{bytes_of, slice_bytes};
use crate::settings::{Config, Prepass};
use crate::terrain::{GLOW_FORMAT, GroundInputs, Received, SCENE_FORMAT, Samplers, Targets};
use ae_render_sdk::abi::commands::Barrier;
use ae_render_sdk::abi::module::{FRAME_STATE_FRESH, FrameData};
use ae_render_sdk::abi::table::vk as tvk;
use ae_render_sdk::scene::*;
use ae_render_sdk::{spirv, vk};

pub const MAX_CLASSES: usize = 32;
pub const ATTRIBUTE_COUNT: u64 = crate::feed::ATTRIBUTE_COUNT as u64;
const UNIT_VERTICES: u32 = 12;
const PLACEMENT_WORDS: u64 = 8;
/// After the placement records: each row's level of detail
/// (`units_common.glsl` `levelAt`).
const LEVEL_WORDS: u64 = 1;
const COMMAND_BYTES: u64 = 20;
const DART_COMMAND_BYTES: u64 = 16;
const CELL_BYTES: u64 = 16;

/// A model draw's pipelines, one per command group, in order: opaque with
/// back faces culled, opaque two-sided, alpha-masked culled, alpha-masked
/// two-sided (`ae_render::models::ModelSet::groups`).
pub type ModelPipelines = [PipelineId; 4];

/// The model set's shape (the engine's `models=` settings).
#[derive(Clone, Copy, Debug)]
pub struct ModelShape {
    pub commands: u32,
    /// Commands per pipeline group, in order (`ae_render::models::ModelSet::groups`).
    pub groups: [u32; 4],
    pub lights: u32,
    pub visible: u64,
    pub palette: u64,
    pub rest: u64,
    pub template: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub capacity: u32,
    pub min_pixels: f32,
    /// The most pixels a level of detail's error may cover on the screen
    /// (`units.lod_pixels`; 0: every unit at its full level).
    pub lod_pixels: f32,
    /// A coarser level while the finer one has more than this many
    /// triangles a pixel of the unit's box on the screen
    /// (`units.lod_budget`; 0: none).
    pub lod_budget: f32,
    /// The mirror cull reads the water tiles (`units.mirror_tiles`, default
    /// 1; 0: each unit's widened box is tested whole, as before the tiles).
    pub mirror_tiles: bool,
    pub classes: [[f32; 4]; MAX_CLASSES],
    pub models: Option<ModelShape>,
}

impl ModelShape {
    /// Each group's pipeline, first command and command count (empty
    /// groups left out).
    pub fn draws(&self, pipelines: ModelPipelines) -> impl Iterator<Item = (PipelineId, u32, u32)> {
        let mut first = 0;
        (0..4)
            .map(move |k| {
                let at = first;
                first += self.groups[k];
                (pipelines[k], at, self.groups[k])
            })
            .filter(|&(_, _, count)| count != 0)
    }
}

impl Shape {
    pub fn new(env: &Env) -> Self {
        let mut classes = [[0.8, 0.8, 0.8, 0.0]; MAX_CLASSES];
        for (i, c) in classes.iter_mut().enumerate() {
            if let Some(v) = env.setting(&format!("units.class.{i}")) {
                let w: Vec<f32> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
                if w.len() == 4 {
                    *c = [w[0], w[1], w[2], w[3]];
                }
            }
        }
        let models = (env.setting_or("models", 0u8) != 0).then(|| ModelShape {
            commands: env.setting_or("models.commands", 0),
            groups: {
                let mut g = [0u32; 4];
                if let Some(v) = env.setting("models.groups") {
                    for (slot, x) in g.iter_mut().zip(v.split(',')) {
                        *slot = x.trim().parse().unwrap_or(0);
                    }
                }
                g
            },
            lights: env.setting_or("models.lights", 0),
            visible: env.setting_or("models.visible", 0),
            palette: env.setting_or("models.palette", 64),
            rest: env.setting_or("models.rest", 0),
            template: env.setting_or("models.template", 32),
        });
        Self {
            capacity: env.setting_or("units.capacity", 1),
            min_pixels: env.setting_or("units.min_pixels", 0.0),
            lod_pixels: env.setting_or("units.lod_pixels", 2.0f32).max(0.0),
            lod_budget: env.setting_or("units.lod_budget", 0.0f32).max(0.0),
            mirror_tiles: env.setting_or("units.mirror_tiles", 1u8) != 0,
            classes,
            models,
        }
    }
}

/// The feed's shapes from the engine's settings: the capacity, the looks,
/// each class's model (`models.class.N=palette,bones,joints,posed`) and
/// model lights, the palette's layout and the animation table's size.
pub fn feed_shape(env: &Env) -> crate::feed::Shape {
    let class = |i: usize| -> Option<crate::feed::ClassModel> {
        let v = env.setting(&format!("models.class.{i}"))?;
        let w: Vec<u64> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        (w.len() == 4).then(|| crate::feed::ClassModel {
            palette_offset: w[0] as u32,
            bones: w[1] as u32,
            joints: w[2] as u32,
            posed: w[3],
        })
    };
    crate::feed::Shape {
        capacity: env.setting_or("units.capacity", 1),
        looks: env.setting_or("units.looks", 0),
        models: (0..MAX_CLASSES).map(class).collect(),
        class_lights: (0..MAX_CLASSES)
            .map(|i| env.setting_or(&format!("models.class_lights.{i}"), 0))
            .collect(),
        ranges: env.setting_or("models.ranges", 0),
        scratch: env.setting_or("models.scratch", 0),
        tick_hz: env.setting_or("units.tick_hz", 30),
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FrameUbo {
    view_proj: [f32; 16],
    cam_pos: [f32; 4],
    frustum: [[f32; 4]; 6],
    map: [f32; 4],
    height: [f32; 4],
    sun: [f32; 4],
    fog: [f32; 4],
    counts: [u32; 4],
    classes: [[f32; 4]; MAX_CLASSES],
    unit_shadow: CascadeUniforms,
    anim: [u32; 4],
    photometry: [f32; 4],
    lists: [u32; 4],
    /// The pose's: the custom records' first cell, the frame's seconds
    /// (bits), the palette's first scratch entry, the most bones.
    pose: [u32; 4],
    /// The levels of detail: the most pixels an error may cover, 1 = tint
    /// by level; 0, 0.
    lod: [f32; 4],
}

/// The engine's model and stream inputs.
#[derive(Clone, Copy)]
struct ModelInputs {
    vertices: BufferId,
    indices: BufferId,
    materials: BufferId,
    classes: BufferId,
    draws: BufferId,
    commands: BufferId,
    anim: BufferId,
    class_lights: BufferId,
    lights: BufferId,
    template: BufferId,
    rest: BufferId,
    rows: BufferId,
    cells: BufferId,
    at: BufferId,
    light_offsets: BufferId,
    /// The module's animation table.
    table: BufferId,
    /// The clip table (`pose.rs`) and its staging copy.
    clips: BufferId,
    clips_upload: BufferId,
    /// The rows to pose this frame: the indirect dispatch's groups, 1, 1,
    /// their count; a bit per row (queued); the rows.
    posing: BufferId,
    pose: PipelineId,
    scatter: PipelineId,
    append: PipelineId,
}

/// The compute pipelines of the units while the water refracts.
#[derive(Clone, Copy)]
struct Sub {
    cull: PipelineId,
    append: Option<PipelineId>,
}

/// One vertex variant's camera draw: the darts' pipeline and the models'
/// four (with models).
#[derive(Clone, Copy)]
struct Set {
    darts: PipelineId,
    models: Option<ModelPipelines>,
    /// With the visibility buffer, the models' shading from it (the darts'
    /// is `darts` then).
    resolve_models: Option<PipelineId>,
}

/// What a [`Set`] is for: the shading, the depth prepass, or the water
/// overlay (which draws after the water, outside the prepass).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Shade,
    Prepass,
    Overlay,
}

/// A model draw's fragments: opaque, masked.
type Frags = [&'static [u8]; 2];

/// One vertex variant's shaders: the darts' (vertex, fragment), the models'
/// vertex shader and fragments, and the depth prepass's vertex shaders (the
/// darts', the models' opaque, masked with and without the surface).
struct Variant {
    name: &'static str,
    darts: [&'static [u8]; 2],
    models: &'static [u8],
    frags: Frags,
    /// The prepass's vertex shaders: the darts', then the models' depth
    /// only (opaque, masked) and the visibility buffer's (PULL: opaque,
    /// masked).
    prepass: [&'static [u8]; 5],
    /// The darts' and the models' shading from the visibility buffer
    /// (`units.frag`'s and `units_models.frag.glsl`'s RESOLVE, full-screen).
    resolve: [&'static [u8]; 2],
}

/// The vertex variants, indexed by bits: riding the waves, then SUB.
const VARIANT_RIDING: usize = 1;
const VARIANT_SUB: usize = 2;

pub struct Units {
    pub shape: Shape,
    /// The depth prepass's visibility buffer: the darts are shaded from it.
    visibility: Option<ImageId>,
    /// The water refracts: the SUB variants, and the overlay after it.
    pub refract: bool,
    /// This frame refracts (the water is drawn).
    refracting: bool,
    /// The water is drawn this frame: the reflection's lists are filled only
    /// then (its draw runs only then).
    water_drawn: bool,
    /// Rows neither own nor seen ([`crate::feed::Feed::overlay_rows`]):
    /// without any, a refraction frame's water overlay has nothing to draw.
    overlay_rows: u32,
    /// Rows the SUB variants treat apart (blips, ghosts and submerged
    /// rows): without any, a refraction frame binds the plain variants,
    /// which draw the same (the SUB fragment's alpha is 1 for a dry row).
    sub_rows: u32,
    sub: Option<Sub>,
    /// The waves the hulls ride, their riding pipelines, and this frame's
    /// patch (push words) with the wave image's index.
    pub waves: Option<ImageId>,
    pub ride: Option<(crate::waves::Patch, u32)>,
    /// The water's reflection's lists, filled by the same cull.
    pub mirror: Option<crate::reflect::UnitMirror>,
    /// Marks the water tiles and sums them (units_mirror_water.comp), before
    /// the cull fills the reflection's lists.
    water_tiles: Option<PipelineId>,
    pub frame: BufferId,
    pub table: BufferId,
    pub instances: BufferId,
    pub visible: BufferId,
    pub indirect: BufferId,
    pub palette: BufferId,
    /// The HUD's selection, a bit per instance row (`Upload`).
    selected: BufferId,
    placement: u64,
    cull: PipelineId,
    /// The camera's draws by vertex variant (`VARIANT_*`): the shading's,
    /// the depth prepass's (with `prepass` on), and the water overlay's
    /// (with the prepass; without it the overlay draws the SUB shading).
    shade: [Option<Set>; 4],
    prepass: [Option<Set>; 4],
    overlay: Option<Set>,
    models: Option<ModelInputs>,
    ground: GroundInputs,
    received: Received,
    samplers: Samplers,
    lights: LightBuffers,
    push: Push,
    /// The feed's shape (the animation table's layout).
    feed: crate::feed::Shape,
    /// The clip table's words (written when the state is fresh).
    clip_words: Vec<u32>,
    rows: u32,
    jobs: u32,
    writes: u32,
    light_total: u32,
    fresh: bool,
    /// The feed's revision the uploads hold, and the frames left to write
    /// it (one per `Upload` copy).
    revision: u64,
    pending: u32,
}

impl Units {
    /// The stream's and the models' inputs, the module's buffers, the
    /// passes before the lights (pose, reset, cull).
    #[allow(clippy::too_many_arguments)]
    pub fn declare<M: 'static>(
        g: &mut Graph<M>,
        env: &Env,
        ground: GroundInputs,
        received: Received,
        samplers: Samplers,
        lights: LightBuffers,
        reflect: bool,
        refract: bool,
        waves: Option<ImageId>,
        prepass: Prepass,
        visibility_image: Option<ImageId>,
        get: impl Fn(&mut M) -> &mut Units + Copy + 'static,
    ) -> Self {
        let shape = Shape::new(env);
        let feed = feed_shape(env);
        let capacity = shape.capacity as u64;
        // The clip table, packed from the engine's models (none without a
        // render world: nothing is posed).
        let classes: Vec<u64> = feed.models.iter().map(|m| m.map_or(0, |m| m.posed)).collect();
        let clip_words = match feed.max_bones() {
            0 => Vec::new(),
            _ => crate::pose::pack_clips(&classes, &mut |op, model, args, cap| {
                ae_render_sdk::model::query(op, model, args, cap)
            }),
        };
        let table_cells = feed.table_cells() as u64;
        let storage = vk::BUFFER_STORAGE;
        let upload =
            |g: &mut Graph<M>, name: &'static str, bytes: u64| g.buffer(name, bytes.max(16), storage, Class::Upload);
        // TRANSFER_SRC on the buffers the engine's pose test probes.
        let probed = storage | vk::BUFFER_TRANSFER_SRC;
        let instances = g.buffer(
            "units.instances",
            (capacity * ATTRIBUTE_COUNT * 4).max(16),
            probed,
            Class::Upload,
        );
        let visible_len = shape.models.map_or(capacity, |m| m.visible);
        let placement = visible_len.next_multiple_of(4);
        let list_bytes = (placement + (PLACEMENT_WORDS + LEVEL_WORDS) * capacity) * 4;
        let visible = g.buffer("units.visible", list_bytes, probed, Class::State);
        let indirect = g.buffer(
            "units.indirect",
            shape.models.map_or(32, |m| m.template),
            storage | vk::BUFFER_INDIRECT | vk::BUFFER_TRANSFER_DST | vk::BUFFER_TRANSFER_SRC,
            Class::State,
        );
        let palette = g.buffer(
            "units.palette",
            shape.models.map_or(64, |m| m.palette),
            storage | vk::BUFFER_TRANSFER_DST | vk::BUFFER_TRANSFER_SRC,
            Class::State,
        );
        let frame = g.buffer(
            "units.frame",
            (size_of::<FrameUbo>() + crate::reflect::UNIT_MIRROR_BYTES) as u64,
            vk::BUFFER_UNIFORM,
            Class::Upload,
        );
        let selected = g.buffer(
            "units.selected",
            4 * (capacity.div_ceil(32) + 1),
            storage,
            Class::Upload,
        );
        let table = g.buffer(
            "units.handles",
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
        let shaded = || {
            vec![
                ColorTarget::new(SCENE_FORMAT, Blend::Off),
                ColorTarget::new(GLOW_FORMAT, Blend::Off),
            ]
        };
        let pipeline =
            |g: &mut Graph<M>, name: &str, vertex: &'static [u8], fragment: &'static [u8], cull: u32, kind: Kind| {
                let (depth, colors) = match kind {
                    Kind::Shade => (prepass.depth(false), shaded()),
                    Kind::Overlay => (Prepass::Off.depth(false), shaded()),
                    Kind::Prepass => (prepass.depth(true), crate::terrain::prepass_targets(prepass)),
                };
                g.pipeline(&Pipeline::Graphics {
                    name,
                    vertex,
                    fragment,
                    topology: tvk::TOPOLOGY_TRIANGLE_LIST,
                    polygon: tvk::POLYGON_FILL,
                    cull,
                    depth: Some(depth),
                    colors,
                    flags: 0,
                    extra: Extra::default(),
                })
            };
        let models = shape.models.map(|_| ModelInputs {
            vertices: g.engine_buffer("engine.models.vertices"),
            indices: g.engine_buffer("engine.models.indices"),
            materials: g.engine_buffer("engine.models.materials"),
            classes: g.engine_buffer("engine.models.classes"),
            draws: g.engine_buffer("engine.models.draws"),
            commands: g.engine_buffer("engine.models.commands"),
            anim: g.engine_buffer("engine.models.anim"),
            class_lights: g.engine_buffer("engine.models.class_lights"),
            lights: g.engine_buffer("engine.models.lights"),
            template: g.engine_buffer("engine.models.template"),
            rest: g.engine_buffer("engine.models.rest"),
            rows: g.buffer("units.rows", (capacity * 4).max(16), probed, Class::Upload),
            cells: upload(g, "units.anim.cells", table_cells * CELL_BYTES),
            at: upload(g, "units.anim.at", table_cells * 4),
            light_offsets: upload(g, "units.light_offsets", capacity * 4),
            table: g.buffer("units.anim", (table_cells * CELL_BYTES).max(16), probed, Class::State),
            clips: g.buffer(
                "units.clips",
                (clip_words.len() as u64 * 4).max(16),
                probed | vk::BUFFER_TRANSFER_DST,
                Class::State,
            ),
            clips_upload: g.buffer(
                "units.clips.upload",
                (clip_words.len() as u64 * 4).max(16),
                vk::BUFFER_TRANSFER_SRC,
                Class::Upload,
            ),
            posing: g.buffer(
                "units.posing",
                16 + 4 * (capacity.div_ceil(32) + capacity),
                probed | vk::BUFFER_INDIRECT | vk::BUFFER_TRANSFER_DST,
                Class::State,
            ),
            pose: compute(g, "units pose", spirv!("units_pose.comp")),
            scatter: compute(g, "units anim writes", spirv!("units_anim_writes.comp")),
            append: compute(g, "units lights", spirv!("units_lights.comp")),
        });
        // One vertex variant's pipelines (`Set`) for one use: the darts
        // draw both sides; the models cull back faces but for their
        // double-sided materials' open pieces, which have commands of their
        // own (`ae_model::Model::sided_indices`), four per variant, one per
        // command group (`ModelGroups`): opaque and masked, each culled and
        // two-sided. The prepass draws the vertex shaders' PREPASS variants
        // (`invariant`: its depth matches the shading's bit for bit) and
        // fragments of its own. The shading after it keeps the mask: a
        // face the prepass discarded can tie the depth of the surface
        // behind it (a block's base on the ground), and EQUAL alone would
        // shade it there. With no depth write the discard keeps early depth.
        let visibility = prepass == Prepass::Visibility;
        let has_models = models.is_some();
        let set = |g: &mut Graph<M>, v: &Variant, kind: Kind| -> Set {
            let suffix = match kind {
                Kind::Shade => "",
                Kind::Prepass => " prepass",
                Kind::Overlay => " overlay",
            };
            let surface: &'static [u8] = if visibility {
                spirv!("prepass_visibility.frag")
            } else {
                &[]
            };
            // The vertex shaders (the darts', the models' opaque and
            // masked groups') and the fragments (the darts', opaque, masked).
            let ((dart_vertex, dart_fragment), (vertex, masked_vertex), (opaque, masked)) = match kind {
                Kind::Prepass => (
                    (v.prepass[0], surface),
                    match visibility {
                        true => (v.prepass[3], v.prepass[4]),
                        false => (v.prepass[1], v.prepass[2]),
                    },
                    match visibility {
                        true => (surface, spirv!("units_models_prepass_visibility.frag") as &[u8]),
                        false => (surface, spirv!("units_models_prepass.frag") as &[u8]),
                    },
                ),
                _ => ((v.darts[0], v.darts[1]), (v.models, v.models), (v.frags[0], v.frags[1])),
            };
            let none = tvk::CULL_NONE;
            let variant = v.name;
            // With the visibility buffer the shading is a compute dispatch
            // over its darts' pixels and one over its models'
            // (`visibility.rs`).
            let resolve = |g: &mut Graph<M>, name: &str, code: &'static [u8]| {
                g.pipeline(&Pipeline::Compute {
                    name,
                    code,
                    flags: 0,
                    spec: Vec::new(),
                })
            };
            if let (Kind::Shade, true) = (kind, visibility) {
                return Set {
                    darts: resolve(g, &format!("units darts{variant} resolve"), v.resolve[0]),
                    models: None,
                    resolve_models: has_models
                        .then(|| resolve(g, &format!("units models{variant} resolve"), v.resolve[1])),
                };
            }
            let darts = pipeline(
                g,
                &format!("units darts{variant}{suffix}"),
                dart_vertex,
                dart_fragment,
                none,
                kind,
            );
            Set {
                resolve_models: None,
                darts,
                models: has_models.then(|| {
                    let name = |group: &str| format!("units models{group}{variant}{suffix}");
                    let two = |group: &str| format!("units models{group}{variant} two-sided{suffix}");
                    [
                        pipeline(g, &name(""), vertex, opaque, tvk::CULL_BACK, kind),
                        pipeline(g, &two(""), vertex, opaque, none, kind),
                        pipeline(g, &name(" masked"), masked_vertex, masked, tvk::CULL_BACK, kind),
                        pipeline(g, &two(" masked"), masked_vertex, masked, none, kind),
                    ]
                }),
            }
        };
        // The vertex variants (`variant`): plain; floating hulls riding the
        // waves in the camera's draw (the overlay keeps the SUB draw); and
        // with refraction, while the water is drawn, the SUB variants (the
        // SUB cull splits blips and ghosts off to the overlay, and
        // submerged rows sit at their depth: master's `UnitRefraction`).
        let opaque_frags: Frags = [spirv!("units_models_opaque.frag"), spirv!("units_models_masked.frag")];
        let sub_frags: Frags = [
            spirv!("units_models_opaque_sub.frag"),
            spirv!("units_models_masked_sub.frag"),
        ];
        let variants: [Option<Variant>; 4] = [
            Some(Variant {
                name: "",
                darts: [spirv!("units.vert"), spirv!("units.frag")],
                models: spirv!("units_models.vert"),
                frags: opaque_frags,
                resolve: [spirv!("units_resolve.comp"), spirv!("units_models_resolve.comp")],
                prepass: [
                    spirv!("units_prepass.vert"),
                    spirv!("units_models_prepass_depth.vert"),
                    spirv!("units_models_prepass_masked_depth.vert"),
                    spirv!("units_models_prepass_pull.vert"),
                    spirv!("units_models_prepass_masked_pull.vert"),
                ],
            }),
            waves.map(|_| Variant {
                name: " riding",
                darts: [spirv!("units_wave.vert"), spirv!("units.frag")],
                models: spirv!("units_models_wave.vert"),
                frags: opaque_frags,
                resolve: [
                    spirv!("units_wave_resolve.comp"),
                    spirv!("units_models_wave_resolve.comp"),
                ],
                prepass: [
                    spirv!("units_wave_prepass.vert"),
                    spirv!("units_models_wave_prepass_depth.vert"),
                    spirv!("units_models_wave_prepass_masked_depth.vert"),
                    spirv!("units_models_wave_prepass_pull.vert"),
                    spirv!("units_models_wave_prepass_masked_pull.vert"),
                ],
            }),
            refract.then_some(Variant {
                name: " sub",
                darts: [spirv!("units_sub.vert"), spirv!("units_sub.frag")],
                models: spirv!("units_models_sub.vert"),
                frags: sub_frags,
                resolve: [
                    spirv!("units_sub_resolve.comp"),
                    spirv!("units_models_sub_resolve.comp"),
                ],
                prepass: [
                    spirv!("units_sub_prepass.vert"),
                    spirv!("units_models_sub_prepass_depth.vert"),
                    spirv!("units_models_sub_prepass_masked_depth.vert"),
                    spirv!("units_models_sub_prepass_pull.vert"),
                    spirv!("units_models_sub_prepass_masked_pull.vert"),
                ],
            }),
            (refract && waves.is_some()).then_some(Variant {
                name: " riding sub",
                darts: [spirv!("units_wave_sub.vert"), spirv!("units_sub.frag")],
                models: spirv!("units_models_wave_sub.vert"),
                frags: sub_frags,
                resolve: [
                    spirv!("units_wave_sub_resolve.comp"),
                    spirv!("units_models_wave_sub_resolve.comp"),
                ],
                prepass: [
                    spirv!("units_wave_sub_prepass.vert"),
                    spirv!("units_models_wave_sub_prepass_depth.vert"),
                    spirv!("units_models_wave_sub_prepass_masked_depth.vert"),
                    spirv!("units_models_wave_sub_prepass_pull.vert"),
                    spirv!("units_models_wave_sub_prepass_masked_pull.vert"),
                ],
            }),
        ];
        let shade = variants.each_ref().map(|v| v.as_ref().map(|v| set(g, v, Kind::Shade)));
        let prepass_sets = variants
            .each_ref()
            .map(|v| v.as_ref().filter(|_| prepass.on()).map(|v| set(g, v, Kind::Prepass)));
        // The water overlay draws after the water, over the depth the
        // prepass did not write: with a prepass, SUB pipelines of its own
        // that test and write depth as the shading did without one.
        let overlay = variants[VARIANT_SUB]
            .as_ref()
            .filter(|_| prepass.on())
            .map(|v| set(g, v, Kind::Overlay));
        let cull = compute(
            g,
            "units cull",
            match models.is_some() {
                true => spirv!("units_models_cull.comp"),
                false => spirv!("units_cull.comp"),
            },
        );
        let sub = refract.then(|| Sub {
            cull: compute(
                g,
                "units cull sub",
                match models.is_some() {
                    true => spirv!("units_models_cull_sub.comp"),
                    false => spirv!("units_cull_sub.comp"),
                },
            ),
            append: models.map(|_| compute(g, "units lights sub", spirv!("units_lights_sub.comp"))),
        });
        let cs = ShaderStage::Compute;
        let mirror = reflect.then(|| {
            let indirect_bytes = shape.models.map_or(32, |m| m.template);
            crate::reflect::UnitMirror::declare_sizes(g, list_bytes, indirect_bytes)
        });
        if let Some(mi) = models {
            // The rest palettes at the palette's head, and the clip table,
            // once.
            g.add_pass(
                Pass::transfer("units rest")
                    .transfer_src(mi.rest)
                    .transfer_src(mi.clips_upload)
                    .transfer_dst(palette)
                    .transfer_dst(mi.clips)
                    .executes(move |m: &mut M, r| {
                        let u = get(m);
                        if u.fresh {
                            r.copy(mi.rest, 0, u.palette, 0, WHOLE_SIZE);
                            if !u.clip_words.is_empty() {
                                r.copy(mi.clips_upload, 0, mi.clips, 0, WHOLE_SIZE);
                            }
                        }
                    }),
            );
        }
        g.add_pass(
            match models {
                Some(mi) => Pass::transfer("units reset")
                    .transfer_src(mi.template)
                    .discard(mi.posing, Role::TransferDst),
                None => Pass::transfer("units reset"),
            }
            .transfer_dst(indirect)
            .executes(move |m: &mut M, r| {
                let u = get(m);
                match &u.models {
                    Some(mi) => {
                        r.copy(mi.template, 0, u.indirect, 0, WHOLE_SIZE);
                        // No rows queued: 0 groups (of 1 x 1), none
                        // counted, no bits.
                        let marks = u.shape.capacity.div_ceil(32) as u64;
                        r.fill(mi.posing, 0, 4, 0);
                        r.fill(mi.posing, 4, 8, 1);
                        r.fill(mi.posing, 12, 4 + 4 * marks, 0);
                    }
                    None => {
                        for count in [4, DART_COMMAND_BYTES + 4] {
                            r.fill(u.indirect, count, 4, 0);
                        }
                    }
                }
            }),
        );
        if let Some(mirror) = mirror {
            g.add_pass(
                match models {
                    Some(mi) => Pass::transfer("units reset reflect").transfer_src(mi.template),
                    None => Pass::transfer("units reset reflect"),
                }
                .discard(mirror.indirect, Role::TransferDst)
                .executes(move |m: &mut M, r| {
                    let u = get(m);
                    match &u.models {
                        Some(mi) => r.copy(mi.template, 0, mirror.indirect, 0, WHOLE_SIZE),
                        None => r.fill(mirror.indirect, 0, 16, 0),
                    }
                }),
            );
        }
        let mut cull_pass = Pass::compute("units cull")
            .read(instances, cs)
            .write(visible, cs)
            .write(indirect, cs)
            .uniform(frame, cs)
            .uniform(table, cs);
        if let Some(mirror) = mirror {
            cull_pass = cull_pass
                .discard(mirror.visible, Role::StorageBufferWrite(cs))
                .discard(mirror.water, Role::StorageBufferWrite(cs))
                .write(mirror.indirect, cs);
        }
        let water_tiles = mirror
            .filter(|_| shape.mirror_tiles)
            .map(|_| compute(g, "units water tiles", spirv!("units_mirror_water.comp")));
        if let Some(mi) = models {
            cull_pass = cull_pass
                .read(mi.classes, cs)
                .read(mi.draws, cs)
                .read(mi.commands, cs)
                .read(mi.rows, cs)
                .read_write(mi.posing, cs);
        }
        g.add_pass(
            ground
                .sampled_heights(cull_pass, cs)
                .executes(move |m: &mut M, r| get(m).record_cull(r)),
        );
        Self {
            visibility: visibility_image.filter(|_| visibility),
            shape,
            refract,
            refracting: false,
            water_drawn: false,
            overlay_rows: 0,
            sub_rows: 0,
            sub,
            waves,
            ride: None,
            mirror,
            water_tiles,
            frame,
            table,
            instances,
            visible,
            indirect,
            palette,
            selected,
            placement,
            cull,
            shade,
            prepass: prepass_sets,
            overlay,
            models,
            ground,
            received,
            samplers,
            lights,
            push: Push::default(),
            feed,
            clip_words,
            rows: 0,
            jobs: 0,
            writes: 0,
            light_total: 0,
            fresh: false,
            revision: 0,
            pending: 0,
        }
    }

    /// The frame's rows.
    pub fn rows(&self) -> u32 {
        self.rows
    }

    /// The push block of the units' passes (images, samplers, table).
    pub fn push_block(&self) -> Push {
        self.push
    }

    /// The models' index buffer, when the classes have models.
    pub fn model_indices(&self) -> Option<BufferId> {
        self.models.map(|m| m.indices)
    }

    /// A compute pass's reads of the model tables, and the pose's queue
    /// it appends to (the shadows' cull).
    pub fn model_reads<M>(&self, pass: Pass<M>, stage: ShaderStage) -> Pass<M> {
        match &self.models {
            Some(mi) => pass
                .read(mi.classes, stage)
                .read(mi.draws, stage)
                .read(mi.commands, stage)
                .read(mi.rows, stage)
                .read_write(mi.posing, stage),
            None => pass,
        }
    }

    /// The pose of the rows every view's cull queued (after the culls,
    /// the shadows' included; before the lights and the draws): the
    /// animation table's writes, then each queued row's bones.
    pub fn declare_pose<M: 'static>(&self, g: &mut Graph<M>, get: impl Fn(&mut M) -> &mut Units + Copy + 'static) {
        let Some(mi) = self.models else { return };
        let cs = ShaderStage::Compute;
        let pose = Pass::compute("units pose")
            .read(self.instances, cs)
            .access(self.palette, Role::StorageBufferReadWrite(cs))
            .read(mi.rows, cs)
            .read(mi.anim, cs)
            .read(mi.classes, cs)
            .read_write(mi.table, cs)
            .read(mi.cells, cs)
            .read(mi.at, cs)
            .read(mi.clips, cs)
            .read(mi.posing, cs)
            .uniform(self.frame, cs)
            .uniform(self.table, cs);
        g.add_pass(pose.executes(move |m: &mut M, r| get(m).record_pose(r)));
    }

    /// A raster pass's reads of the models (the shadow casters).
    pub fn model_draw_reads<M>(&self, pass: Pass<M>) -> Pass<M> {
        self.camera_model_reads(pass, false, ShaderStage::Vertex, ShaderStage::Graphics)
    }

    /// `pulled`: the indices are read as storage (the visibility buffer's
    /// prepass and resolve), not bound.
    fn camera_model_reads<M>(&self, pass: Pass<M>, pulled: bool, vs: ShaderStage, gs: ShaderStage) -> Pass<M> {
        let pass = match (&self.models, pulled) {
            (Some(mi), true) => pass.read(mi.indices, gs),
            (Some(mi), false) => pass.index(mi.indices),
            (None, _) => pass,
        };
        match &self.models {
            Some(mi) => pass
                .read(mi.vertices, vs)
                .read(mi.materials, gs)
                .read(mi.classes, vs)
                .read(mi.draws, vs)
                .read(mi.rows, vs),
            None => pass,
        }
    }

    /// The `lights` pass's reads for the model lights' append.
    pub fn light_reads<M>(&self, pass: Pass<M>) -> Pass<M> {
        let cs = ShaderStage::Compute;
        let pass = pass
            .read(self.instances, cs)
            .uniform(self.frame, cs)
            .uniform(self.table, cs);
        match &self.models {
            Some(mi) if self.shape.models.is_some_and(|m| m.lights > 0) => pass
                .read(self.palette, cs)
                .read(mi.class_lights, cs)
                .read(mi.lights, cs)
                .read(mi.light_offsets, cs)
                .read(mi.classes, cs),
            _ => pass,
        }
    }

    /// The draw, after the terrain (master's `units`).
    pub fn declare_draw<M: 'static>(
        &self,
        g: &mut Graph<M>,
        targets: Targets,
        shading: Option<crate::visibility::Shading>,
        get: impl Fn(&mut M) -> &mut Units + Copy + 'static,
    ) {
        // With the visibility buffer: compute dispatches over its darts'
        // and its models' pixels (`visibility.rs`).
        if let (Some(shading), Some(v)) = (shading, self.visibility) {
            let cs = ShaderStage::Compute;
            let pass = self.camera_reads(Pass::compute("units"), true, Some(cs)).sampled(v, cs);
            let pass = self
                .lights
                .reads(self.received.sampled_shadows_at(shading.reads(pass), cs), cs);
            g.add_pass(pass.executes(move |m: &mut M, r| get(m).record_resolve(r, &shading)));
            return;
        }
        self.declare_units_pass(g, "units", targets, false, get);
    }

    /// The water overlay: the blips and ghosts the SUB cull split off,
    /// drawn over the water (master's `units water overlay`).
    pub fn declare_overlay<M: 'static>(
        &self,
        g: &mut Graph<M>,
        targets: Targets,
        get: impl Fn(&mut M) -> &mut Units + Copy + 'static,
    ) {
        self.declare_units_pass(g, "units water overlay", targets, true, get);
    }

    fn declare_units_pass<M: 'static>(
        &self,
        g: &mut Graph<M>,
        name: &str,
        targets: Targets,
        overlay: bool,
        get: impl Fn(&mut M) -> &mut Units + Copy + 'static,
    ) {
        let pass = Pass::raster(name)
            .color(targets.scene, LoadOp::Load)
            .color(targets.glow, LoadOp::Load)
            .depth(targets.depth, LoadOp::Load);
        let pass = self.draw_reads(pass, !overlay);
        let pass = self.received.sampled_shadows(pass);
        let pass = self.lights.reads(pass, ShaderStage::Fragment);
        g.add_pass(pass.executes(move |m: &mut M, r| get(m).record_draw(r, overlay, false)));
    }

    /// The camera's draw's reads, the shading's and the prepass's: the rows,
    /// lists and commands, the models, the ground (and with `riding` the
    /// waves the hulls ride).
    pub fn draw_reads<M>(&self, pass: Pass<M>, riding: bool) -> Pass<M> {
        self.camera_reads(pass, riding, None)
    }

    /// `stage`: the compute shading's (none: the draws').
    fn camera_reads<M>(&self, pass: Pass<M>, riding: bool, stage: Option<ShaderStage>) -> Pass<M> {
        // With the visibility buffer the camera's draws (`riding`: the
        // prepass and the shading, not the overlay) read the indices (the
        // prepass's masked fragments read the rows and the models too).
        let pulled = self.visibility.is_some() && riding;
        let gs = ShaderStage::Graphics;
        let (vs, gs) = match stage {
            Some(s) => (s, s),
            None if pulled => (gs, gs),
            None => (ShaderStage::Vertex, gs),
        };
        let mut pass = pass.read(self.instances, vs).read(self.visible, vs);
        if stage.is_none() {
            pass = pass.indirect(self.indirect);
        }
        pass = pass
            .read(self.palette, vs)
            .read(self.selected, vs)
            .uniform(self.frame, gs)
            .uniform(self.table, gs);
        pass = self.camera_model_reads(pass, pulled, vs, gs);
        if let (Some(waves), true) = (self.waves, riding) {
            pass = pass.sampled(waves, vs);
        }
        self.ground.sampled_heights(pass, gs)
    }

    /// This frame refracts the units (the water is drawn and refracts):
    /// the feed's light offsets depend on it.
    pub fn refracts(&self, c: &Config, f: &FrameData) -> bool {
        // Master refracted only while the water was drawn.
        self.sub.is_some() && Self::water_drawn(c, f)
    }

    fn water_drawn(c: &Config, f: &FrameData) -> bool {
        c.ground.water_level.is_some() && f.flags & ae_render_sdk::abi::module::debug::WATER != 0
    }

    pub fn update(
        &mut self,
        c: &Config,
        f: &FrameData,
        feed: &crate::feed::Feed,
        ix: &Indices<'_>,
        unit_shadow: CascadeUniforms,
        up: &mut Uploads,
    ) {
        self.rows = (feed.len() as u32).min(self.shape.capacity);
        (self.jobs, self.writes, self.light_total) = (feed.jobs, feed.at.len() as u32, feed.lights);
        self.fresh = f.flags & FRAME_STATE_FRESH != 0;
        self.refracting = self.refracts(c, f);
        self.water_drawn = Self::water_drawn(c, f);
        self.overlay_rows = feed.overlay_rows;
        self.sub_rows = feed.overlay_rows + feed.submerged_rows;
        if self.fresh && self.models.is_none() {
            let words = [UNIT_VERTICES, 0, 0, 0, UNIT_VERTICES, 0, 0, 0];
            up.write_pod(self.indirect, 0, &words);
        }
        // The rows, their palette ranges and jobs and their lights'
        // offsets change only with the feed: written into each `Upload`
        // copy once after a change (every frame from a host that does not
        // say how many copies there are).
        if feed.revision != self.revision || self.fresh {
            (self.revision, self.pending) = (feed.revision, f.upload_copies);
        }
        let write_rows = f.upload_copies == 0 || self.pending > 0;
        self.pending = self.pending.saturating_sub(1);
        // The rows, column by column (`capacity` words each).
        let capacity = self.shape.capacity as u64;
        let rows = self.rows as usize;
        for (a, column) in feed.columns.iter().enumerate() {
            if rows > 0 && write_rows {
                up.write_pod(self.instances, a as u64 * capacity * 4, &column[..rows]);
            }
        }
        if let Some(mi) = &self.models {
            if write_rows {
                up.write_pod(mi.rows, 0, &feed.row_words);
                up.write_pod(mi.light_offsets, 0, &feed.light_offsets);
            }
            if self.fresh && !self.clip_words.is_empty() {
                up.write_pod(mi.clips_upload, 0, &self.clip_words);
            }
            if !feed.at.is_empty() {
                up.write_pod(mi.at, 0, &feed.at);
                up.write_pod(mi.cells, 0, &feed.cells);
            }
        }
        // The HUD's selection: a bit per row of its own units it picked.
        let selected = crate::selected_bits(&feed.entities[..rows], &feed.shown[..rows]);
        let words = selected.len();
        if words > 0 {
            up.write_pod(self.selected, 0, &selected);
        }
        let g = &c.ground;
        let view_proj = mat(&f.view_proj);
        let proj_scale = f.height as f32 / (2.0 * (f.eye[3] * 0.5).tan());
        let fog = crate::lighting::sky_radiance(c.working);
        let fog_on = f.flags & ae_render_sdk::abi::module::debug::FOG != 0;
        let ubo = FrameUbo {
            view_proj: f.view_proj,
            cam_pos: [f.eye[0], f.eye[1], f.eye[2], proj_scale],
            frustum: frustum_planes(view_proj),
            map: [
                g.cell_size,
                1.0 / (g.cells.0 + 1) as f32,
                1.0 / (g.cells.1 + 1) as f32,
                f.alpha,
            ],
            height: [
                g.height_scale,
                g.height_offset,
                g.water_level.unwrap_or(0.0),
                g.water_level.is_some() as u32 as f32,
            ],
            sun: sun_direction().extend(self.shape.min_pixels).to_array(),
            fog: [
                fog[0],
                fog[1],
                fog[2],
                if fog_on {
                    1.0 / (g.cells.0.max(g.cells.1) as f32 * g.cell_size * 1.2)
                } else {
                    0.0
                },
            ],
            counts: [
                self.rows,
                self.shape.capacity,
                (f.flags & ae_render_sdk::abi::module::debug::SHADOWS != 0 && g.shadows) as u32,
                self.shape.models.map_or(0, |m| m.commands),
            ],
            classes: self.shape.classes,
            unit_shadow,
            anim: [(feed.tick as u32).wrapping_sub(1), f.alpha.to_bits(), self.writes, 0],
            photometry: c.photometry(),
            lists: [self.placement as u32, ix.storage_buffer(self.selected), words as u32, 0],
            pose: [
                self.feed.pool() as u32,
                self.feed.frame_seconds().to_bits(),
                self.feed.scratch,
                self.feed.max_bones(),
            ],
            lod: [
                self.shape.lod_pixels,
                (f.flags & ae_render_sdk::abi::module::debug::LOD_COLORS != 0) as u32 as f32,
                self.shape.lod_budget,
                0.0,
            ],
        };
        up.write(self.frame, 0, bytes_of(&ubo));
        if self.mirror.is_some()
            && let Some(level) = g.water_level
        {
            let at = size_of::<FrameUbo>() as u64;
            up.write(self.frame, at, bytes_of(&crate::reflect::MirrorFrame::of(f, level)));
            let inverse = view_proj.inverse().to_cols_array();
            up.write_pod(
                self.frame,
                at + size_of::<crate::reflect::MirrorFrame>() as u64,
                &inverse,
            );
        }
        let mut handles = vec![
            ix.uniform(self.frame),
            ix.storage_buffer(self.instances),
            ix.storage_buffer(self.visible),
            ix.storage_buffer(self.indirect),
        ];
        handles.extend(self.lights.handles(ix));
        if let Some(mi) = &self.models {
            handles.extend([
                ix.storage_buffer(mi.vertices),
                ix.storage_buffer(mi.materials),
                ix.storage_buffer(self.palette),
                ix.storage_buffer(mi.classes),
                ix.storage_buffer(mi.draws),
                ix.storage_buffer(mi.commands),
                ix.storage_buffer(mi.rows),
                ix.storage_buffer(mi.anim),
                ix.storage_buffer(mi.table),
                ix.storage_buffer(mi.cells),
                ix.storage_buffer(mi.at),
                ix.storage_buffer(mi.class_lights),
                ix.storage_buffer(mi.lights),
                ix.storage_buffer(mi.light_offsets),
                ix.storage_buffer(mi.clips),
                ix.storage_buffer(mi.posing),
                ix.storage_buffer(mi.indices),
            ]);
        }
        up.write(self.table, 0, slice_bytes(&handles));
        let (gi, rc) = (&self.ground, &self.received);
        let mut push = Push::default();
        push.image(0, ix.sampled(gi.heights))
            .image(1, ix.sampled(gi.shadows))
            .image(2, ix.sampled(rc.shadow_map))
            .image(3, ix.sampled(rc.shadow_color))
            .image(5, ix.sampled(gi.pyramid))
            .sampler(1, self.samplers.index(ix, 1))
            .sampler(3, self.samplers.index(ix, 3))
            .sampler(4, self.samplers.index(ix, 4))
            .table(ix.uniform(self.table));
        self.push = push;
    }

    fn with_words(&self, words: [u32; 4]) -> Push {
        let mut p = self.push;
        p.words = words;
        p
    }

    fn record_pose(&self, r: &mut Recorder<'_>) {
        let Some(mi) = &self.models else { return };
        if self.writes > 0 {
            r.barrier(Barrier::compute());
            r.bind(mi.scatter);
            r.push(&self.with_words([0; 4]));
            r.dispatch(self.writes.div_ceil(64), 1, 1);
        }
        if self.rows == 0 || self.jobs == 0 || self.clip_words.is_empty() {
            return;
        }
        // The culls queued the rows and counted the groups.
        r.barrier(Barrier::compute());
        r.barrier(Barrier::compute_to_indirect());
        r.bind(mi.pose);
        r.push(&self.with_words([0; 4]));
        r.dispatch_indirect(mi.posing, 0);
    }

    /// The model lights' append, inside the `lights` pass; whether it ran.
    pub fn record_lights(&self, r: &mut Recorder<'_>) -> bool {
        let Some(mi) = &self.models else { return false };
        if self.rows == 0 || self.shape.models.is_none_or(|m| m.lights == 0) || self.light_total == 0 {
            return false;
        }
        r.barrier(Barrier::compute());
        r.bind(self.active().and_then(|s| s.append).unwrap_or(mi.append));
        r.push(&self.with_words([0; 4]));
        r.dispatch(self.rows.div_ceil(64), 1, 1);
        true
    }

    /// The units' model lights this frame (the lights' frame block counts
    /// them).
    pub fn light_rows(&self) -> (u32, u32) {
        (self.rows, self.light_total)
    }

    fn record_cull(&self, r: &mut Recorder<'_>) {
        if self.rows == 0 {
            return;
        }
        let mirror = self.mirror.filter(|_| self.water_drawn);
        let words = match mirror {
            Some(m) => [0, 1, r.storage_buffer(m.visible), r.storage_buffer(m.indirect)],
            None => [0; 4],
        };
        let mut push = self.with_words(words);
        // The water tiles the mirror test reads: marked, then summed.
        if let (Some(m), Some(tiles)) = (mirror, self.water_tiles) {
            push.words2[..2].copy_from_slice(&[r.storage_buffer(m.water), 1]);
            let mut p = push;
            r.bind(tiles);
            for (mode, groups) in [(0, crate::reflect::WATER_TILES.div_ceil(256)), (1, 1)] {
                p.words = [mode, 0, 0, 0];
                r.push(&p);
                r.dispatch(groups, 1, 1);
                r.barrier(Barrier::compute());
            }
        }
        r.bind(self.active().map_or(self.cull, |s| s.cull));
        r.push(&push);
        r.dispatch(self.rows.div_ceil(64), 1, 1);
    }

    /// The mirrored draw into the reflection (clockwise: the mirror flips
    /// the winding).
    pub fn record_mirror(
        &self,
        r: &mut Recorder<'_>,
        push: Push,
        indirect: BufferId,
        darts: PipelineId,
        models: Option<ModelPipelines>,
    ) {
        r.bind(darts);
        r.front_face(true);
        r.push(&push);
        r.draw_indirect(indirect, 0, 1, 0);
        let (Some(mi), Some(shape), Some(pipelines)) = (&self.models, self.shape.models, models) else {
            return;
        };
        r.index_buffer(mi.indices, 0, true);
        for (pipeline, first, count) in shape.draws(pipelines) {
            r.bind(pipeline);
            r.front_face(true);
            let mut p = push;
            p.words[1] = first;
            r.push(&p);
            r.draw_indexed_indirect(
                indirect,
                DART_COMMAND_BYTES + first as u64 * COMMAND_BYTES,
                count,
                COMMAND_BYTES as u32,
            );
        }
    }

    /// The SUB pipelines, while this frame refracts and some row needs
    /// them.
    fn active(&self) -> Option<&Sub> {
        self.sub.as_ref().filter(|_| self.refracting && self.sub_rows > 0)
    }

    /// This frame draws the SUB variants: the SUB cull split the lists and
    /// submerged rows sit at their depth (the shadow casters follow).
    pub fn refracting(&self) -> bool {
        self.active().is_some()
    }

    /// The camera's draw: the shading's (`overlay`: the water overlay's
    /// rows instead) or, with `prepass`, the depth prepass's. Both pick
    /// the same vertex variant, so their depths match.
    fn record_draw(&self, r: &mut Recorder<'_>, overlay: bool, prepass: bool) {
        let sub = self.active().is_some();
        // Without refraction this frame there is no overlay list, and it
        // holds only blips and ghosts: with none, nothing is recorded (the
        // pass is skipped, its barriers too).
        if overlay && (!sub || self.overlay_rows == 0) {
            return;
        }
        // The overlay's commands follow the camera's and the cascades'.
        let base = if overlay {
            DART_COMMAND_BYTES + COMMAND_BYTES * self.shape.models.map_or(0, |m| m.commands as u64) * 4
        } else {
            0
        };
        let mut push = self.push;
        push.words[0] = u32::from(overlay);
        // Floating hulls ride the waves, but in the overlay.
        let riding = self.waves.is_some() && !overlay;
        if let (true, Some((patch, image))) = (riding, self.ride) {
            patch.push(&mut push);
            push.image(14, image);
        }
        let variant = if riding { VARIANT_RIDING } else { 0 } | if sub { VARIANT_SUB } else { 0 };
        let set = match (prepass, overlay) {
            (true, _) => self.prepass[variant],
            (false, true) => self.overlay.or(self.shade[variant]),
            (false, false) => self.shade[variant],
        };
        let Some(set) = set else { return };
        r.bind(set.darts);
        r.push(&push);
        r.draw_indirect(self.indirect, base, 1, 0);
        let (Some(mi), Some(shape), Some(pipelines)) = (&self.models, self.shape.models, set.models) else {
            return;
        };
        // The visibility buffer's prepass draws the models non-indexed over
        // the same commands (`[index count, instances, first index, 0, 0]`
        // read as `[vertices, instances, first vertex, first instance]`):
        // each vertex reads its index (`units_models.vert`'s PULL).
        let pulled = prepass && self.visibility.is_some();
        if !pulled {
            r.index_buffer(mi.indices, 0, true);
        }
        for (pipeline, first, count) in shape.draws(pipelines) {
            r.bind(pipeline);
            let mut push = push;
            push.words[1] = first;
            r.push(&push);
            let offset = base + DART_COMMAND_BYTES + first as u64 * COMMAND_BYTES;
            match pulled {
                true => r.draw_indirect(self.indirect, offset, count, COMMAND_BYTES as u32),
                false => r.draw_indexed_indirect(self.indirect, offset, count, COMMAND_BYTES as u32),
            }
        }
    }

    /// The shading from the visibility buffer: the darts' pixels, then the
    /// models' (`units.frag`'s and `units_models.frag.glsl`'s RESOLVE).
    fn record_resolve(&self, r: &mut Recorder<'_>, shading: &crate::visibility::Shading) {
        let (Some(visibility), sub) = (self.visibility, self.active().is_some()) else {
            return;
        };
        let mut push = self.push;
        let riding = self.waves.is_some();
        if let (true, Some((patch, image))) = (riding, self.ride) {
            patch.push(&mut push);
            push.image(14, image);
        }
        let variant = if riding { VARIANT_RIDING } else { 0 } | if sub { VARIANT_SUB } else { 0 };
        let Some(set) = self.shade[variant] else { return };
        let [pixels, spans, scene, glow] = shading.indices(r);
        push.image(13, r.sampled(visibility))
            .image(6, pixels)
            .image(7, spans)
            .image(8, scene)
            .image(9, glow);
        r.bind(set.darts);
        r.push(&push);
        shading.dispatch(r, crate::visibility::KIND_DART);
        if let Some(models) = set.resolve_models {
            r.bind(models);
            r.push(&push);
            shading.dispatch(r, crate::visibility::KIND_MODEL);
        }
    }

    /// The units' depth (and surfaces) in the depth prepass.
    pub fn record_prepass(&self, r: &mut Recorder<'_>) {
        self.record_draw(r, false, true);
    }
}
