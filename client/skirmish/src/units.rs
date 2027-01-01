//! The units (master's `units.rs`, the draw side): the instance rows the
//! feed makes from the render world (`feed.rs`), each class drawn as its
//! model (the engine's placeholder for a class without one). Each frame uploads the rows, the animation
//! table's writes, the rows' palette ranges and their model lights'
//! offsets; here are the GPU's passes: the indirect commands' reset, the
//! cull into the visible lists (every view's append queues the rows it
//! draws for the pose, as the shadows' cull does), the animation table's
//! writes and the poses of the queued rows (`pose.rs`), the model lights'
//! append (inside the `lights` pass), and the draws.

use crate::frame::{CascadeUniforms, frustum_planes, mat, sun_direction};
use crate::lights::LightBuffers;
use crate::program::{bytes_of, slice_bytes};
use crate::settings::Config;
use crate::terrain::{GLOW_FORMAT, GroundInputs, Received, SCENE_FORMAT, Samplers, Targets};
use ae_render_sdk::abi::commands::Barrier;
use ae_render_sdk::abi::module::{FRAME_STATE_FRESH, FrameData};
use ae_render_sdk::abi::table::vk as tvk;
use ae_render_sdk::scene::*;
use ae_render_sdk::{spirv, vk};
use std::collections::BTreeMap;

pub const MAX_CLASSES: usize = 128;
pub const ATTRIBUTE_COUNT: u64 = crate::feed::ATTRIBUTE_COUNT as u64;
/// Bytes of a palette entry (a 3x4 matrix).
const PALETTE_ENTRY_BYTES: u64 = 48;
/// Shared memory every device has for a compute workgroup (Vulkan's least
/// `maxComputeSharedMemorySize`).
const SHARED_BYTES: u64 = 16384;
/// The pose's most workgroups: enough to fill a GPU; each strides over the
/// rows past them.
const POSE_GROUPS: u32 = 4096;
/// The palette's scratch for bones too many for shared memory: at most
/// this many bytes, so the larger the model, the fewer workgroups.
const POSE_SCRATCH_BYTES: u64 = 32 << 20;

/// Where the pose (`units_pose.comp`) keeps a row's bone matrices: in
/// shared memory when the most bones of a posed model fit (48 bytes a
/// bone: 341 bones in [`SHARED_BYTES`]), else in a palette scratch range a
/// workgroup, after the engine's entries. A model has at most 65,535 bones.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoseBones {
    /// The most bones of a posed model (at least 1): its specialization.
    pub bones: u32,
    pub shared: bool,
    /// The dispatch's most workgroups.
    pub groups: u32,
    /// The scratch's first palette entry, and its entries (0: shared).
    pub scratch: u32,
    pub scratch_entries: u32,
}

impl PoseBones {
    /// For posed models of at most `max_bones` bones, after `entries`
    /// palette entries.
    pub fn new(max_bones: u32, entries: u32) -> Self {
        let bones = max_bones.max(1);
        let matrices = bones as u64 * PALETTE_ENTRY_BYTES;
        // sBone, then sDeepest.
        let shared = matrices + 4 <= SHARED_BYTES;
        let groups = if shared {
            POSE_GROUPS
        } else {
            (POSE_SCRATCH_BYTES / matrices).clamp(1, POSE_GROUPS as u64) as u32
        };
        Self {
            bones,
            shared,
            groups,
            scratch: entries,
            scratch_entries: if shared { 0 } else { groups * bones },
        }
    }
}
const PLACEMENT_WORDS: u64 = 8;
/// After the placement records: each row's level of detail
/// (`units_common.glsl` `levelAt`).
const LEVEL_WORDS: u64 = 1;
const COMMAND_BYTES: u64 = 20;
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
    /// The zoomed-out icons' (the units' drop: [`crate::icons::drop_pixels`]).
    pub icons: crate::icons::Settings,
    /// The most pixels a level of detail's error may cover on the screen
    /// (`units.lod_pixels`; 0: every unit at its full level; a prop's half as
    /// many).
    pub lod_pixels: f32,
    /// A coarser level while the finer one has more than this many
    /// triangles a pixel of the unit's box on the screen
    /// (`units.lod_budget`; 0: none).
    pub lod_budget: f32,
    /// The mirror cull reads the water tiles (`units.mirror_tiles`, default
    /// 1; 0: each unit's widened box is tested whole, as before the tiles).
    pub mirror_tiles: bool,
    /// The mirror cull tests each unit's reflection against the water
    /// (`units.mirror_cull`, default 1; 0: every unit in the mirror's
    /// frustum is drawn, the reference the cull must match).
    pub mirror_cull: bool,
    /// Shots in flight with a model cast shadows (`shots.shadows`, default 0:
    /// each draws the shadow pages it passes over anew every frame).
    pub shot_shadows: bool,
    pub classes: [[f32; 4]; MAX_CLASSES],
    /// The model set (before the engine has made it, as when a graph is
    /// declared with no device: no commands).
    pub models: ModelShape,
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
        let models = ModelShape {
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
        };
        Self {
            capacity: env.setting_or("units.capacity", 1),
            min_pixels: env.setting_or("units.min_pixels", 0.0),
            icons: crate::icons::Settings::new(env),
            lod_pixels: env.setting_or("units.lod_pixels", 2.0f32).max(0.0),
            lod_budget: env.setting_or("units.lod_budget", 0.0f32).max(0.0),
            mirror_tiles: env.setting_or("units.mirror_tiles", 1u8) != 0,
            mirror_cull: env.setting_or("units.mirror_cull", 1u8) != 0,
            shot_shadows: env.get(&crate::options::SHOT_SHADOWS),
            classes,
            models,
        }
    }
}

/// How a class's body meets the water: whether it floats, and how far its
/// model reaches ahead of and behind its place, in the unit's radii. (A
/// ship is much longer than the circle it steers by.)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hull {
    pub floats: bool,
    pub bow: f32,
    pub stern: f32,
}

impl Default for Hull {
    fn default() -> Self {
        Self {
            floats: false,
            bow: 0.8,
            stern: 0.75,
        }
    }
}

impl Hull {
    /// From the answer to a model's `INFO` query (`ae_model::api`): bones,
    /// clips, footprint, the least and the greatest corner; +x is ahead.
    /// Never shorter than one of no model.
    fn of(floats: bool, info: Option<&[u32]>) -> Self {
        let round = Self {
            floats,
            ..Self::default()
        };
        let Some(&[_, _, footprint, back, _, _, front, ..]) = info else {
            return round;
        };
        let reach = |x: u32| f32::from_bits(x) / f32::from_bits(footprint);
        Self {
            // One that wades pushes the water with its body, not with the
            // gun that reaches out ahead of it.
            bow: if floats { reach(front).max(round.bow) } else { round.bow },
            stern: (-reach(back)).max(round.stern),
            floats,
        }
    }
}

/// Each class's [`Hull`]: `units.class.N`'s fourth word says if it floats,
/// its model (one the engine poses) how long it is.
pub fn hulls(env: &Env, models: &[Option<crate::feed::ClassModel>]) -> Vec<Hull> {
    let shape = Shape::new(env);
    (shape.classes.iter().enumerate())
        .map(|(i, c)| {
            let posed = models.get(i).copied().flatten().map_or(0, |m| m.posed);
            let info = (posed != 0)
                .then(|| ae_render_sdk::model::query(ae_render_sdk::model::INFO, posed, &[], 9))
                .flatten();
            Hull::of(c[3] as u32 & 1 != 0, info.as_deref())
        })
        .collect()
}

#[cfg(test)]
mod hull_tests {
    use super::Hull;

    #[test]
    fn a_hull_is_as_long_as_its_model() {
        let info = |footprint: f32, back: f32, front: f32| {
            [1, 0, footprint.to_bits(), back.to_bits(), 0, 0, front.to_bits(), 0, 0]
        };
        let ship = Hull::of(true, Some(&info(1.2, -1.8, 2.4)));
        assert!(
            (ship.bow - 2.0).abs() < 1e-5 && (ship.stern - 1.5).abs() < 1e-5,
            "{ship:?}"
        );
        // A tank's gun is no bow, and a short body is no shorter than a round one.
        let tank = Hull::of(false, Some(&info(1.0, -0.5, 1.6)));
        assert_eq!(tank, Hull::default());
        assert_eq!(Hull::of(false, None), Hull::default());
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
    /// (bits), the palette's first scratch entry ([`PoseBones`]), the
    /// dispatch's most workgroups.
    pose: [u32; 4],
    /// The levels of detail: the most pixels an error may cover, 1 = tint
    /// by level; 0, 0.
    lod: [f32; 4],
    clouds: crate::clouds::CloudUniforms,
    sky: [u32; 4],
    vision: [f32; 4],
    decor: [u32; 4],
    /// The wrecks of units' rows (the first, how many) and their palette
    /// ranges (the first entry, the joints a range; 0: none is fitted).
    wrecks: [u32; 4],
    /// The shots' rows: the first, how many this frame, 1 = they cast shadows.
    shots: [u32; 4],
    /// Per class, the pixels wide under which only its icon is drawn
    /// ([`crate::icons::drop_pixels`]). After `shots`, as in
    /// `units_common.glsl`'s `Frame`: the two orders must match.
    icon_drop: [[f32; 4]; MAX_CLASSES / 4],
}

/// The engine's model and stream inputs.
#[derive(Clone, Copy)]
struct ModelInputs {
    vertices: BufferId,
    indices: BufferId,
    /// Per triangle its slot in its class's commands (`units_models.glsl`).
    triangles: BufferId,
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
    /// The wrecks' pieces on the ground (`units_wrecks_fit.comp`).
    fit: PipelineId,
    append: PipelineId,
}

/// The compute pipelines of the units while the water refracts.
#[derive(Clone, Copy)]
struct Sub {
    cull: PipelineId,
    append: PipelineId,
}

/// One vertex variant's raster draw (the depth prepass's or the water
/// overlay's): the models' four pipelines.
type Set = ModelPipelines;

/// What a [`Set`] is for: the depth prepass, or the water overlay (which
/// draws after the water, outside the prepass).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Prepass,
    Overlay,
}

/// One raster draw's shaders: the models' vertex shaders (opaque, masked)
/// and fragments (opaque, masked).
struct Shaders {
    models: [&'static [u8]; 2],
    frags: [&'static [u8]; 2],
}

/// One vertex variant's shaders: the depth prepass's and the shading's
/// from the visibility buffer (`units_models.frag.glsl`'s RESOLVE,
/// compute).
struct Variant {
    name: &'static str,
    /// The prepass's vertex shaders (PULL: non-indexed; opaque, masked).
    prepass: [&'static [u8]; 2],
    resolve: &'static [u8],
    /// The shading of a multisampled visibility buffer (MSAA).
    resolve_ms: &'static [u8],
}

/// The palette ranges of the wrecks of units whose pieces are fitted to the
/// ground: from entry `first`, `joints` a row kept for them (0: none).
#[derive(Clone, Copy, Debug)]
struct WreckFit {
    first: u32,
    joints: u32,
    /// Each wreck row's tick to break at (`Wrecks::breaks`), written each
    /// frame.
    breaks: BufferId,
}

/// The vertex variants, indexed by bits: riding the waves, then SUB.
const VARIANT_RIDING: usize = 1;
const VARIANT_SUB: usize = 2;

pub struct Units {
    pub shape: Shape,
    /// The depth prepass's visibility buffer: the units are shaded from it.
    visibility: ImageId,
    /// The water refracts: the SUB variants, and the overlay after it.
    pub refract: bool,
    /// This frame refracts (the water is drawn).
    refracting: bool,
    /// The water is drawn this frame: the reflection's lists are filled only
    /// then (its draw runs only then).
    water_drawn: bool,
    /// The ghosts ([`crate::feed::Feed::overlay_rows`]):
    /// without any, a refraction frame's water overlay has nothing to draw.
    overlay_rows: u32,
    /// Rows the SUB variants treat apart (ghosts and submerged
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
    /// The camera's draws by vertex variant (`VARIANT_*`): the shading's
    /// and the depth prepass's; and the water overlay's (with refraction).
    shade: [Option<PipelineId>; 4],
    prepass: [Option<Set>; 4],
    overlay: Option<Set>,
    models: ModelInputs,
    ground: GroundInputs,
    received: Received,
    samplers: Samplers,
    lights: LightBuffers,
    push: Push,
    /// The map's props, the units' wrecks and the decor, the rows from the
    /// capacity on.
    pub props: crate::props::Props,
    /// Rows that are others now than `props` has them (`change_props`), each
    /// with the upload copies that still lack it.
    props_changed: BTreeMap<u32, ([f32; 8], u32)>,
    /// The frames left to write them (one per `Upload` copy).
    props_pending: u32,
    /// The feed's shape (the animation table's layout).
    feed: crate::feed::Shape,
    /// The clip table's words (written when the state is fresh).
    clip_words: Vec<u32>,
    pose_bones: PoseBones,
    wreck_fit: WreckFit,
    /// Each wreck row's tick to break at, as the frame found them.
    pub wreck_breaks: Vec<u32>,
    /// How many wrecks lie under water: those keep their paint, as units do.
    pub wrecks_under: u32,
    /// The frame's shots that have a model, a row each ([`Self::set_shots`]).
    shots: Vec<[f32; 8]>,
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
        visibility_image: ImageId,
        get: impl Fn(&mut M) -> &mut Units + Copy + 'static,
    ) -> Self {
        let shape = Shape::new(env);
        let feed = feed_shape(env);
        let mut props = crate::props::Props::of(env);
        // The units' rows, then what stands still.
        let rows = shape.capacity as u64 + props.rows.len() as u64;
        assert!(rows <= 1 << 20, "{rows} rows: the visibility buffer names 1048576");
        // The depth prepass's samples a pixel (`visibility.rs`).
        let msaa = crate::settings::msaa(env);
        let capacity = shape.capacity as u64;
        // The clip table, packed from the engine's models (none without a
        // render world: nothing is posed): the units' classes', and the
        // wrecks' of units whose models have a clip (their `Break`).
        let mut classes: Vec<u64> = match feed.max_bones() {
            0 => Vec::new(),
            _ => feed.models.iter().map(|m| m.map_or(0, |m| m.posed)).collect(),
        };
        if props.piece_joints() > 0 {
            for (&name, &class) in &props.wrecks {
                let c = class as usize;
                classes.resize(classes.len().max(c + 1), 0);
                classes[c] = ae_render_sdk::abi::module::model::still(name);
            }
        }
        let pose_bones = PoseBones::new(feed.max_bones(), (shape.models.palette / PALETTE_ENTRY_BYTES) as u32);
        let clip_words = match classes.iter().any(|&m| m != 0) {
            false => Vec::new(),
            true => crate::pose::pack_clips(&classes, &mut |op, model, args, cap| {
                ae_render_sdk::model::query(op, model, args, cap)
            }),
        };
        // `wrecks.break=0`: each lies broken from the start.
        let breaks = env.get(&crate::options::WRECKS_BREAK);
        props.breaks = (props.wrecks.values())
            .filter(|_| breaks)
            .copied()
            .filter(|&c| crate::pose::first_clip_seconds(&clip_words, c).is_some_and(|s| s > 0.0))
            .collect();
        let table_cells = feed.table_cells() as u64;
        let storage = vk::BUFFER_STORAGE;
        let upload =
            |g: &mut Graph<M>, name: &'static str, bytes: u64| g.buffer(name, bytes.max(16), storage, Class::Upload);
        // TRANSFER_SRC on the buffers the engine's pose test probes.
        let probed = storage | vk::BUFFER_TRANSFER_SRC;
        let instances = g.buffer(
            "units.instances",
            (capacity * ATTRIBUTE_COUNT * 4 + props.rows.len() as u64 * crate::props::ROW_BYTES).max(16),
            probed,
            Class::Upload,
        );
        let visible_len = shape.models.visible;
        let placement = visible_len.next_multiple_of(4);
        let list_bytes = (placement + (PLACEMENT_WORDS + LEVEL_WORDS) * rows) * 4;
        let visible = g.buffer("units.visible", list_bytes, probed, Class::State);
        let indirect = g.buffer(
            "units.indirect",
            shape.models.template,
            storage | vk::BUFFER_INDIRECT | vk::BUFFER_TRANSFER_DST | vk::BUFFER_TRANSFER_SRC,
            Class::State,
        );
        // After the scratch, a range for each wreck row whose pieces are
        // fitted to the ground (`units_wrecks_fit.comp`).
        let wreck_fit = WreckFit {
            first: pose_bones.scratch + pose_bones.scratch_entries,
            joints: props.piece_joints(),
            breaks: g.buffer(
                "units.wrecks.breaks",
                (props.wreck_rows().1 as u64 * 4).max(16),
                storage,
                Class::Upload,
            ),
        };
        let wreck_entries = wreck_fit.joints as u64 * props.wreck_rows().1 as u64;
        let palette = g.buffer(
            "units.palette",
            shape.models.palette + (pose_bones.scratch_entries as u64 + wreck_entries) * PALETTE_ENTRY_BYTES,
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
                let (colors, samples) = match kind {
                    Kind::Overlay => (shaded(), 0),
                    Kind::Prepass => (crate::terrain::prepass_targets(), msaa),
                };
                g.pipeline(&Pipeline::Graphics {
                    name,
                    vertex,
                    fragment,
                    topology: tvk::TOPOLOGY_TRIANGLE_LIST,
                    polygon: tvk::POLYGON_FILL,
                    cull,
                    depth: Some(crate::settings::depth_target()),
                    colors,
                    flags: 0,
                    extra: Extra {
                        samples,
                        ..Extra::default()
                    },
                })
            };
        let models = ModelInputs {
            vertices: g.engine_buffer("engine.models.vertices"),
            indices: g.engine_buffer("engine.models.indices"),
            triangles: g.engine_buffer("engine.models.triangles"),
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
            pose: g.pipeline(&Pipeline::Compute {
                name: "units pose",
                code: spirv!("units_pose.comp"),
                flags: 0,
                // Constant 0 is unit_shadows.glsl's (on); 1, 2 the pose's.
                spec: vec![1, pose_bones.bones, u32::from(pose_bones.shared)],
            }),
            scatter: compute(g, "units anim writes", spirv!("units_anim_writes.comp")),
            fit: compute(g, "units wrecks fit", spirv!("units_wrecks_fit.comp")),
            append: compute(g, "units lights", spirv!("units_lights.comp")),
        };
        // One raster draw's pipelines (`Set`): the models cull back faces
        // but for their double-sided materials' open pieces, which have commands of their own
        // (`ae_model::Model::sided_indices`), four per variant, one per
        // command group (`ModelGroups`): opaque and masked, each culled and
        // two-sided. The prepass draws the vertex shaders' PREPASS variants
        // and the surface's fragments (the masked ones test the mask).
        let set = |g: &mut Graph<M>, variant: &str, shaders: &Shaders, kind: Kind| -> Set {
            let suffix = match kind {
                Kind::Prepass => " prepass",
                Kind::Overlay => " overlay",
            };
            let none = tvk::CULL_NONE;
            let [vertex, masked_vertex] = shaders.models;
            let [opaque, masked] = shaders.frags;
            let name = |group: &str| format!("units models{group}{variant}{suffix}");
            let two = |group: &str| format!("units models{group}{variant} two-sided{suffix}");
            [
                pipeline(g, &name(""), vertex, opaque, tvk::CULL_BACK, kind),
                pipeline(g, &two(""), vertex, opaque, none, kind),
                pipeline(g, &name(" masked"), masked_vertex, masked, tvk::CULL_BACK, kind),
                pipeline(g, &two(" masked"), masked_vertex, masked, none, kind),
            ]
        };
        // The shading: a compute dispatch over the visibility buffer's
        // models' pixels (`visibility.rs`).
        let resolve = |g: &mut Graph<M>, v: &Variant| {
            g.pipeline(&Pipeline::Compute {
                name: &format!("units models{} resolve", v.name),
                code: if msaa > 1 { v.resolve_ms } else { v.resolve },
                flags: 0,
                spec: Vec::new(),
            })
        };
        let prepass_set = |g: &mut Graph<M>, v: &Variant| {
            let surface = spirv!("prepass_visibility.frag");
            let shaders = Shaders {
                models: v.prepass,
                frags: [surface, spirv!("units_models_prepass.frag")],
            };
            set(g, v.name, &shaders, Kind::Prepass)
        };
        // The vertex variants (`variant`): plain; floating hulls riding the
        // waves in the camera's draw (the overlay keeps the SUB draw); and
        // with refraction, while the water is drawn, the SUB variants (the
        // SUB cull splits blips and ghosts off to the overlay, and
        // submerged rows sit at their depth: master's `UnitRefraction`).
        let variants: [Option<Variant>; 4] = [
            Some(Variant {
                name: "",
                resolve: spirv!("units_models_resolve.comp"),
                resolve_ms: spirv!("units_models_resolve_ms.comp"),
                prepass: [
                    spirv!("units_models_prepass_pull.vert"),
                    spirv!("units_models_prepass_masked_pull.vert"),
                ],
            }),
            waves.map(|_| Variant {
                name: " riding",
                resolve: spirv!("units_models_wave_resolve.comp"),
                resolve_ms: spirv!("units_models_wave_resolve_ms.comp"),
                prepass: [
                    spirv!("units_models_wave_prepass_pull.vert"),
                    spirv!("units_models_wave_prepass_masked_pull.vert"),
                ],
            }),
            refract.then_some(Variant {
                name: " sub",
                resolve: spirv!("units_models_sub_resolve.comp"),
                resolve_ms: spirv!("units_models_sub_resolve_ms.comp"),
                prepass: [
                    spirv!("units_models_sub_prepass_pull.vert"),
                    spirv!("units_models_sub_prepass_masked_pull.vert"),
                ],
            }),
            (refract && waves.is_some()).then_some(Variant {
                name: " riding sub",
                resolve: spirv!("units_models_wave_sub_resolve.comp"),
                resolve_ms: spirv!("units_models_wave_sub_resolve_ms.comp"),
                prepass: [
                    spirv!("units_models_wave_sub_prepass_pull.vert"),
                    spirv!("units_models_wave_sub_prepass_masked_pull.vert"),
                ],
            }),
        ];
        let shade = variants.each_ref().map(|v| v.as_ref().map(|v| resolve(g, v)));
        let prepass_sets = variants.each_ref().map(|v| v.as_ref().map(|v| prepass_set(g, v)));
        // The water overlay draws after the water, over the depth the
        // prepass did not write: the SUB shading, which tests and writes
        // depth.
        let overlay = refract.then(|| {
            let shaders = Shaders {
                models: [spirv!("units_models_sub.vert"); 2],
                frags: [
                    spirv!("units_models_opaque_sub.frag"),
                    spirv!("units_models_masked_sub.frag"),
                ],
            };
            set(g, " sub", &shaders, Kind::Overlay)
        });
        let cull = compute(g, "units cull", spirv!("units_models_cull.comp"));
        let sub = refract.then(|| Sub {
            cull: compute(g, "units cull sub", spirv!("units_models_cull_sub.comp")),
            append: compute(g, "units lights sub", spirv!("units_lights_sub.comp")),
        });
        let cs = ShaderStage::Compute;
        let mirror = reflect.then(|| crate::reflect::UnitMirror::declare_sizes(g, list_bytes, shape.models.template));
        {
            let mi = models;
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
            Pass::transfer("units reset")
                .transfer_src(models.template)
                .discard(models.posing, Role::TransferDst)
                .transfer_dst(indirect)
                .executes(move |m: &mut M, r| {
                    let u = get(m);
                    let mi = &u.models;
                    r.copy(mi.template, 0, u.indirect, 0, WHOLE_SIZE);
                    // No rows queued: 0 groups (of 1 x 1), none counted, no
                    // bits.
                    let marks = u.shape.capacity.div_ceil(32) as u64;
                    r.fill(mi.posing, 0, 4, 0);
                    r.fill(mi.posing, 4, 8, 1);
                    r.fill(mi.posing, 12, 4 + 4 * marks, 0);
                }),
        );
        if let Some(mirror) = mirror {
            g.add_pass(
                Pass::transfer("units reset reflect")
                    .transfer_src(models.template)
                    .discard(mirror.indirect, Role::TransferDst)
                    .executes(move |m: &mut M, r| {
                        let u = get(m);
                        r.copy(u.models.template, 0, mirror.indirect, 0, WHOLE_SIZE);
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
        cull_pass = cull_pass
            .read(models.classes, cs)
            .read(models.draws, cs)
            .read(models.commands, cs)
            .read(models.rows, cs)
            .read_write(models.posing, cs);
        g.add_pass(
            ground
                .sampled_heights(cull_pass, cs)
                .executes(move |m: &mut M, r| get(m).record_cull(r)),
        );
        Self {
            visibility: visibility_image,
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
            props,
            props_changed: BTreeMap::new(),
            props_pending: 0,
            feed,
            clip_words,
            pose_bones,
            wreck_fit,
            wreck_breaks: Vec::new(),
            wrecks_under: 0,
            shots: Vec::new(),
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

    /// Props that are others from this frame on (`props::Fallen`): the row's
    /// place and itself. Before [`Self::update`], which writes them.
    pub fn change_props(&mut self, rows: &[(u32, [f32; 8])], copies: u32) {
        let rows = rows.iter().map(|&(at, row)| (at, (row, copies)));
        self.props_changed.extend(rows);
    }

    /// This frame's shots that have a model, a row each ([`crate::shells`]):
    /// as many as there are rows for, those nearest to the `eye`. Before
    /// [`Self::update`], which writes them.
    /// The player chose other settings.
    pub fn configure(&mut self, env: &Env) {
        let Shape {
            icons, shot_shadows, ..
        } = Shape::new(env);
        (self.shape.icons, self.shape.shot_shadows) = (icons, shot_shadows);
    }

    pub fn set_shots(&mut self, mut shots: Vec<[f32; 8]>, eye: glam::Vec3) {
        let most = self.props.shot_rows().1 as usize;
        if shots.len() > most {
            let apart = |s: &[f32; 8]| glam::Vec3::from_slice(&s[..3]).distance_squared(eye);
            shots.sort_by(|a, b| apart(a).total_cmp(&apart(b)));
            shots.truncate(most);
        }
        self.shots = shots;
    }

    /// The rows of the shots in flight: the first, and the one past the last.
    pub fn shot_rows(&self) -> [u32; 2] {
        let (first, rows) = self.props.shot_rows();
        [first, first + rows].map(|row| self.shape.capacity + row)
    }

    /// The units' capacity, past which the rows that stand still are (the
    /// props', the decor's), and the rows with them.
    pub fn row_ranges(&self) -> (u32, u32) {
        (self.shape.capacity, self.shape.capacity + self.props.rows.len() as u32)
    }

    /// Nothing to draw: no unit and nothing that stands still.
    pub fn is_empty(&self) -> bool {
        let (units, rows) = self.row_ranges();
        self.rows == 0 && rows == units
    }

    /// Dispatches the bound pass (64 rows a group, words.x the first) over
    /// the first `rows` units, then over what stands still; `push` is left bound.
    pub fn dispatch_rows(&self, r: &mut Recorder<'_>, push: &Push, rows: u32) {
        let mut push = *push;
        let (still, end) = self.row_ranges();
        for (first, count) in [(0, rows), (still, end - still)] {
            if count > 0 {
                push.words[0] = first;
                r.push(&push);
                r.dispatch(count.div_ceil(64), 1, 1);
            }
        }
    }

    /// The push block of the units' passes (images, samplers, table).
    pub fn push_block(&self) -> Push {
        self.push
    }

    /// The models' index buffer.
    pub fn model_indices(&self) -> BufferId {
        self.models.indices
    }

    /// A compute pass's reads of the model tables, and the pose's queue
    /// it appends to (the shadows' cull).
    pub fn model_reads<M>(&self, pass: Pass<M>, stage: ShaderStage) -> Pass<M> {
        let mi = &self.models;
        pass.read(mi.classes, stage)
            .read(mi.draws, stage)
            .read(mi.commands, stage)
            .read(mi.rows, stage)
            .read_write(mi.posing, stage)
    }

    /// The pose of the rows every view's cull queued (after the culls,
    /// the shadows' included; before the lights and the draws): the
    /// animation table's writes, then each queued row's bones.
    pub fn declare_pose<M: 'static>(&self, g: &mut Graph<M>, get: impl Fn(&mut M) -> &mut Units + Copy + 'static) {
        let mi = self.models;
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
        // The wrecks' pieces lie on the ground.
        let pose = match self.wreck_fit.joints {
            0 => pose,
            _ => self.ground.sampled_heights(pose.read(self.wreck_fit.breaks, cs), cs),
        };
        g.add_pass(pose.executes(move |m: &mut M, r| get(m).record_pose(r)));
    }

    /// Put the fires (`count` of them, `beams.rs`) on their joints, after the
    /// pose.
    pub fn declare_fires<M: 'static>(
        &self,
        g: &mut Graph<M>,
        fires: crate::beams::Fires,
        get: impl Fn(&mut M) -> (&Units, u32) + Copy + 'static,
    ) {
        let (mi, cs) = (self.models, ShaderStage::Compute);
        let place = g.pipeline(&Pipeline::Compute {
            name: "fires place",
            code: spirv!("fires_place.comp"),
            flags: 0,
            spec: Vec::new(),
        });
        let pass = Pass::compute("fires place")
            .read(fires.asked, cs)
            .discard(fires.placed, Role::StorageBufferWrite(cs))
            .read_write(fires.kept, cs)
            .read(self.instances, cs)
            .read(self.palette, cs)
            .read(mi.rows, cs)
            .read(mi.anim, cs)
            .read(mi.classes, cs)
            .uniform(self.frame, cs)
            .uniform(self.table, cs);
        let pass = self.ground.sampled_heights(pass, cs);
        g.add_pass(pass.executes(move |m: &mut M, r| {
            let (units, count) = get(m);
            if count == 0 || units.rows == 0 {
                return;
            }
            let [asked, placed, kept] = [fires.asked, fires.placed, fires.kept].map(|b| r.storage_buffer(b));
            let words = [asked, count, placed, kept];
            r.bind(place);
            r.push(&units.with_words(words));
            r.dispatch(count.div_ceil(64), 1, 1);
        }));
    }

    /// A raster pass's reads of the models (the shadow casters).
    pub fn model_draw_reads<M>(&self, pass: Pass<M>) -> Pass<M> {
        self.camera_model_reads(pass, false, ShaderStage::Vertex, ShaderStage::Graphics)
    }

    /// `pulled`: the indices are read as storage (the visibility buffer's
    /// prepass and resolve), not bound; with the triangles' slots and the
    /// classes' commands, which give the resolve its draw records.
    fn camera_model_reads<M>(&self, pass: Pass<M>, pulled: bool, vs: ShaderStage, gs: ShaderStage) -> Pass<M> {
        let mi = &self.models;
        let pass = match pulled {
            true => pass.read(mi.indices, gs).read(mi.triangles, gs).read(mi.commands, gs),
            false => pass.index(mi.indices),
        };
        pass.read(mi.vertices, vs)
            .read(mi.materials, gs)
            .read(mi.classes, vs)
            .read(mi.draws, vs)
            .read(mi.rows, vs)
    }

    /// The `lights` pass's reads for the model lights' append.
    pub fn light_reads<M>(&self, pass: Pass<M>) -> Pass<M> {
        let cs = ShaderStage::Compute;
        let pass = pass
            .read(self.instances, cs)
            .uniform(self.frame, cs)
            .uniform(self.table, cs);
        let mi = &self.models;
        match self.shape.models.lights > 0 {
            true => pass
                .read(self.palette, cs)
                .read(mi.class_lights, cs)
                .read(mi.lights, cs)
                .read(mi.light_offsets, cs)
                .read(mi.classes, cs),
            false => pass,
        }
    }

    /// The shading, after the terrain (master's `units`): compute
    /// dispatches over the visibility buffer's models' pixels
    /// (`visibility.rs`). `fog`: the fog of war's field and its bank of cloud
    /// ([`crate::terrain::Terrain::fog_images`]), which lie on the props.
    pub fn declare_draw<M: 'static>(
        &self,
        g: &mut Graph<M>,
        shading: crate::visibility::Shading,
        sun: Option<crate::sun_mask::SunMask>,
        fog: [Option<ImageId>; 2],
        get: impl Fn(&mut M) -> &mut Units + Copy + 'static,
    ) {
        let cs = ShaderStage::Compute;
        let pass = self
            .camera_reads(Pass::compute("units"), true, Some(cs))
            .sampled(self.visibility, cs)
            .read(self.received.vision, cs);
        let pass = self.ground.sky.reads(pass, cs);
        let pass = self.lights.reads(
            self.received
                .sampled_shadows_at(shading.reads(pass, crate::visibility::KIND_MODEL), cs),
            cs,
        );
        let pass = fog
            .into_iter()
            .flatten()
            .fold(pass, |pass, image| pass.sampled(image, cs));
        let pass = match sun {
            Some(sun) => sun.reads(pass, cs),
            None => pass,
        };
        g.add_pass(pass.executes(move |m: &mut M, r| get(m).record_resolve(r, &shading, sun, fog)));
    }

    /// The water overlay: the blips and ghosts the SUB cull split off,
    /// drawn over the water (master's `units water overlay`).
    pub fn declare_overlay<M: 'static>(
        &self,
        g: &mut Graph<M>,
        targets: Targets,
        get: impl Fn(&mut M) -> &mut Units + Copy + 'static,
    ) {
        let pass = Pass::raster("units water overlay")
            .color(targets.scene, LoadOp::Load)
            .color(targets.glow, LoadOp::Load)
            .depth(targets.depth, LoadOp::Load);
        let pass = self.camera_reads(pass, false, None);
        let pass = self.ground.sky.reads(pass, ShaderStage::Fragment);
        let pass = self.received.sampled_shadows(pass);
        let pass = self.lights.reads(pass, ShaderStage::Fragment);
        g.add_pass(pass.executes(move |m: &mut M, r| get(m).record_draw(r, true)));
    }

    /// The depth prepass's reads: the rows, lists and commands, the models
    /// (their indices read as storage), the ground and the waves the hulls
    /// ride.
    pub fn prepass_reads<M>(&self, pass: Pass<M>) -> Pass<M> {
        self.camera_reads(pass, true, None)
    }

    /// The camera's reads: the rows, lists and commands, the models, the
    /// ground; `camera`: the prepass's and the shading's (their models'
    /// indices read as storage, the waves the hulls ride), else the
    /// overlay's (indices bound). `stage`: the compute shading's (none: the
    /// draws').
    fn camera_reads<M>(&self, pass: Pass<M>, camera: bool, stage: Option<ShaderStage>) -> Pass<M> {
        let gs = ShaderStage::Graphics;
        let (vs, gs) = match stage {
            Some(s) => (s, s),
            // The prepass's masked fragments read the rows and the models.
            None if camera => (gs, gs),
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
        pass = self.camera_model_reads(pass, camera, vs, gs);
        if let (Some(waves), true) = (self.waves, camera) {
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

    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        c: &Config,
        f: &FrameData,
        feed: &crate::feed::Feed,
        ix: &Indices<'_>,
        unit_shadow: CascadeUniforms,
        clouds: crate::clouds::CloudUniforms,
        sky: [u32; 4],
        up: &mut Uploads,
    ) {
        self.rows = (feed.len() as u32).min(self.shape.capacity);
        (self.jobs, self.writes, self.light_total) = (feed.jobs, feed.at.len() as u32, feed.lights);
        self.fresh = f.flags & FRAME_STATE_FRESH != 0;
        self.refracting = self.refracts(c, f);
        self.water_drawn = Self::water_drawn(c, f);
        self.overlay_rows = feed.overlay_rows;
        self.sub_rows = feed.overlay_rows + feed.submerged_rows + self.wrecks_under;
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
        if self.fresh {
            self.props_pending = f.upload_copies;
        }
        if !self.props.rows.is_empty() && (f.upload_copies == 0 || self.props_pending > 0) {
            self.props_pending = self.props_pending.saturating_sub(1);
            up.write_pod(self.instances, capacity * ATTRIBUTE_COUNT * 4, &self.props.rows);
        }
        let first = capacity * ATTRIBUTE_COUNT * 4;
        for (at, (row, left)) in &mut self.props_changed {
            up.write_pod(self.instances, first + *at as u64 * crate::props::ROW_BYTES, row);
            *left = left.saturating_sub(1);
        }
        // (A host that does not say how many copies there are gets all of
        // them every frame.)
        if f.upload_copies > 0 {
            self.props_changed.retain(|_, c| c.1 > 0);
        }
        // The shots in flight, which move each frame: past them their rows
        // are of no size (`loadShot`).
        let of_shots = self.props.shot_rows().0;
        if !self.shots.is_empty() {
            up.write_pod(
                self.instances,
                first + of_shots as u64 * crate::props::ROW_BYTES,
                &self.shots,
            );
        }
        // The wrecks' ticks to break at, all of them each frame (a word a
        // row kept for them).
        if self.wreck_fit.joints > 0 {
            let mut breaks = vec![0u32; self.props.wreck_rows().1 as usize];
            for (b, &t) in breaks.iter_mut().zip(&self.wreck_breaks) {
                *b = t;
            }
            up.write_pod(self.wreck_fit.breaks, 0, &breaks);
        }
        let mi = &self.models;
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
        // The HUD's selection: a bit per row of its own units it picked.
        let selected = crate::selected_bits(&feed.entities[..rows], &feed.shown[..rows]);
        let words = selected.len();
        if words > 0 {
            up.write_pod(self.selected, 0, &selected);
        }
        let g = &c.ground;
        let view_proj = mat(&f.view_proj);
        let proj_scale = f.height as f32 / (2.0 * (f.eye[3] * 0.5).tan());
        let fog = crate::lighting::sky_radiance(c.working, c.sky_lux);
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
                if fog_on { crate::lighting::FOG_DENSITY } else { 0.0 },
            ],
            counts: [
                self.rows,
                self.shape.capacity,
                (f.flags & ae_render_sdk::abi::module::debug::SHADOWS != 0 && g.shadows) as u32,
                self.shape.models.commands,
            ],
            classes: self.shape.classes,
            unit_shadow,
            anim: [(feed.tick as u32).wrapping_sub(1), f.alpha.to_bits(), self.writes, 0],
            photometry: c.photometry(),
            lists: [
                self.placement as u32,
                ix.storage_buffer(self.selected),
                words as u32,
                self.row_ranges().1,
            ],
            pose: [
                self.feed.pool() as u32,
                self.feed.frame_seconds().to_bits(),
                self.pose_bones.scratch,
                self.pose_bones.groups,
            ],
            lod: [
                self.shape.lod_pixels,
                (f.flags & ae_render_sdk::abi::module::debug::LOD_COLORS != 0) as u32 as f32,
                self.shape.lod_budget,
                0.0,
            ],
            clouds,
            sky,
            vision: c
                .vision
                .filter(|_| f.flags & ae_render_sdk::abi::module::debug::VISION != 0)
                .unwrap_or([0.0; 4]),
            decor: [
                self.shape.capacity + self.props.decor,
                self.props.flat as u32,
                (self.props.flat >> 32) as u32,
                crate::vision::choice() as u32,
            ],
            wrecks: {
                let (first, rows) = self.props.wreck_rows();
                [
                    self.shape.capacity + first,
                    rows,
                    self.wreck_fit.first,
                    self.wreck_fit.joints,
                ]
            },
            shots: [
                self.shape.capacity + self.props.shot_rows().0,
                self.shots.len() as u32,
                self.shape.shot_shadows as u32,
                self.props.decor_class,
            ],
            icon_drop: {
                let px = self.icon_drop(feed, f.height);
                std::array::from_fn(|k| [px[4 * k], px[4 * k + 1], px[4 * k + 2], px[4 * k + 3]])
            },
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
        {
            let mi = &self.models;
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
                ix.storage_buffer(mi.triangles),
                ix.storage_buffer(self.received.vision),
                ix.storage_buffer(self.wreck_fit.breaks),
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
        let mi = &self.models;
        let lanes = self.wreck_fit.joints * self.props.wreck_rows().1;
        if lanes > 0 {
            r.barrier(Barrier::compute());
            r.bind(mi.fit);
            r.push(&self.with_words([0; 4]));
            r.dispatch(lanes.div_ceil(64), 1, 1);
        }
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
        if self.rows == 0 || self.shape.models.lights == 0 || self.light_total == 0 {
            return false;
        }
        r.barrier(Barrier::compute());
        r.bind(self.active().map_or(self.models.append, |s| s.append));
        r.push(&self.with_words([0; 4]));
        r.dispatch(self.rows.div_ceil(64), 1, 1);
        true
    }

    /// Per class, the pixels across under which a unit of `feed` is only its icon on
    /// a screen `height` pixels high ([`crate::icons::drop_pixels`]).
    pub fn icon_drop(&self, feed: &crate::feed::Feed, height: u32) -> [f32; MAX_CLASSES] {
        crate::icons::drop_pixels(&self.shape.icons, feed.shape.looks, height as f32)
    }

    /// The units' model lights this frame (the lights' frame block counts
    /// them).
    pub fn light_rows(&self) -> (u32, u32) {
        (self.rows, self.light_total)
    }

    fn record_cull(&self, r: &mut Recorder<'_>) {
        if self.is_empty() {
            return;
        }
        let mirror = self.mirror.filter(|_| self.water_drawn);
        let words = match mirror {
            Some(m) => [0, 1, r.storage_buffer(m.visible), r.storage_buffer(m.indirect)],
            None => [0; 4],
        };
        let mut push = self.with_words(words);
        push.words2[2] = u32::from(!self.shape.mirror_cull);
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
        self.dispatch_rows(r, &push, self.rows);
    }

    /// The mirrored draw into the reflection (clockwise: the mirror flips
    /// the winding).
    pub fn record_mirror(&self, r: &mut Recorder<'_>, push: Push, indirect: BufferId, pipelines: ModelPipelines) {
        let shape = self.shape.models;
        if shape.commands == 0 {
            return;
        }
        r.index_buffer(self.models.indices, 0, true);
        for (pipeline, first, count) in shape.draws(pipelines) {
            r.bind(pipeline);
            r.front_face(true);
            let mut p = push;
            p.words[1] = first;
            r.push(&p);
            r.draw_indexed_indirect(indirect, first as u64 * COMMAND_BYTES, count, COMMAND_BYTES as u32);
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

    /// The camera's raster draw: the depth prepass's (`overlay` false) or
    /// the water overlay's rows.
    fn record_draw(&self, r: &mut Recorder<'_>, overlay: bool) {
        let sub = self.active().is_some();
        // Without refraction this frame there is no overlay list, and it
        // holds only blips and ghosts: with none, nothing is recorded (the
        // pass is skipped, its barriers too).
        if overlay && (!sub || self.overlay_rows == 0) {
            return;
        }
        // The overlay's commands follow the camera's and the cascades'.
        let shape = self.shape.models;
        let base = if overlay {
            COMMAND_BYTES * shape.commands as u64 * (1 + crate::shadows::CASCADES as u64)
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
        let set = match overlay {
            true => self.overlay,
            false => self.prepass[variant],
        };
        let Some(pipelines) = set.filter(|_| shape.commands > 0) else {
            return;
        };
        // The prepass draws the models non-indexed over the same commands
        // (`[index count, instances, first index, 0, 0]` read as
        // `[vertices, instances, first vertex, first instance]`): each
        // vertex reads its index (`units_models.vert`'s PULL), and the
        // visibility buffer names its triangle.
        if overlay {
            r.index_buffer(self.models.indices, 0, true);
        }
        for (pipeline, first, count) in shape.draws(pipelines) {
            r.bind(pipeline);
            let mut push = push;
            push.words[1] = first;
            r.push(&push);
            let offset = base + first as u64 * COMMAND_BYTES;
            match overlay {
                false => r.draw_indirect(self.indirect, offset, count, COMMAND_BYTES as u32),
                true => r.draw_indexed_indirect(self.indirect, offset, count, COMMAND_BYTES as u32),
            }
        }
    }

    /// The shading from the visibility buffer (`units_models.frag.glsl`'s
    /// RESOLVE); the sun mask in place of the shadow map and the coloured
    /// shadows (images 2, 3).
    fn record_resolve(
        &self,
        r: &mut Recorder<'_>,
        shading: &crate::visibility::Shading,
        sun: Option<crate::sun_mask::SunMask>,
        fog: [Option<ImageId>; 2],
    ) {
        let (visibility, sub) = (self.visibility, self.active().is_some());
        let mut push = self.push;
        let riding = self.waves.is_some();
        if let (true, Some((patch, image))) = (riding, self.ride) {
            patch.push(&mut push);
            push.image(14, image);
        }
        let variant = if riding { VARIANT_RIDING } else { 0 } | if sub { VARIANT_SUB } else { 0 };
        let Some(resolve) = self.shade[variant] else { return };
        let [pixels, spans, scene, glow] = shading.indices(r);
        push.image(13, r.sampled(visibility))
            .image(6, pixels)
            .image(7, spans)
            .image(8, scene)
            .image(9, glow);
        let [field, bank] = fog.map(|image| image.map_or(0, |image| r.sampled(image)));
        push.image(10, field).image(12, bank);
        push.words[2] = shading.samples_index(r);
        if let Some(sun) = sun {
            push.image(2, r.sampled(sun.mask)).image(3, r.sampled(sun.tint));
        }
        r.bind(resolve);
        r.push(&push);
        shading.dispatch(r, crate::visibility::KIND_MODEL);
    }

    /// The units' depth (and surfaces) in the depth prepass.
    pub fn record_prepass(&self, r: &mut Recorder<'_>) {
        self.record_draw(r, false);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pose_bones_fit_shared_memory_or_a_bounded_scratch() {
        // The creatures' 63 bones, and the most shared memory holds.
        for bones in [63, 341] {
            let p = PoseBones::new(bones, 1000);
            assert!(p.shared, "{bones} bones");
            assert_eq!((p.groups, p.scratch_entries), (POSE_GROUPS, 0));
        }
        // Nothing posed: one bone's specialization.
        assert_eq!(PoseBones::new(0, 1000).bones, 1);
        // Past it, and the most a model may have: the scratch within its
        // bytes, a workgroup's range each.
        for bones in [342, 65_535] {
            let p = PoseBones::new(bones, 1000);
            assert!(!p.shared, "{bones} bones");
            assert_eq!(p.scratch, 1000);
            assert_eq!(p.scratch_entries, p.groups * bones);
            assert!(p.groups >= 1 && p.groups <= POSE_GROUPS);
            assert!(p.scratch_entries as u64 * PALETTE_ENTRY_BYTES <= POSE_SCRATCH_BYTES);
        }
    }
}
