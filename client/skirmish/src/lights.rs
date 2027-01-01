//! Clustered lights (master's `lights.rs`): the frame's light list and,
//! per view cluster, the lights that reach it. The list is the module's: a
//! scatter of test lights (`lights.scatter=N`, placed around the first
//! frame's focus), the particles' burst lights, and the units' model
//! lights appended on the GPU.
//!
//! Lasting lights ([`Lights::add`], [`Lights::remove`], [`Lights::set`])
//! live in a `State` store on the GPU, a slot each: a frame uploads only
//! the slots that changed (`lights store`), and the `lights` pass copies
//! the store and this frame's lights (the bursts, which fade every frame)
//! into the list. A removed light's slot is zeroed (no colour: no bounds)
//! until an added one reuses it. Lights off screen stay in the list; the
//! bounds step tests each against the view's planes on the GPU.
//!
//! The module has no CPU heights: a light it puts on the ground is flagged
//! ([`GROUND`], [`GROUND_WATER`]) with its lift as its y, and the `lights`
//! pass adds the ground's height on the GPU (`lights_ground.comp`).
//!
//! The view is cut into [`TILES_X`] × [`TILES_Y`] tiles and [`SLICES`]
//! slices. The `lights` pass copies the staged list into the frame's list,
//! lifts the ground lights, fits the slices, bounds each light, lists each
//! tile's lights, then each cluster's.
//!
//! The slices are spread over the view depths where the lights in view
//! begin and end (`lights_fit.comp`: the module has no CPU heights and the
//! units' lights are made on the GPU, so the GPU takes the depths), inside
//! the depths the map can occupy ([`depth_range`]) and from where the
//! ground starts ([`plane_near`]); `lights.fit=0` spreads them over the
//! map's. Either way a point gets every light whose reach holds it: thinner
//! slices only shorten the lists.

use crate::frame::{frustum_planes, mat};
use crate::program::{bytes_of, slice_bytes};
use crate::settings::Config;
use ae_render_sdk::abi::commands::Barrier;
use ae_render_sdk::abi::module::FrameData;
use ae_render_sdk::scene::*;
use ae_render_sdk::{spirv, vk};
use glam::{Mat4, Vec2, Vec3};

pub const TILES_X: u32 = 40;
pub const TILES_Y: u32 = 24;
pub const TILES: u32 = TILES_X * TILES_Y;
/// Thin depth slices keep long beam lights out of unrelated surfaces.
/// Matches LIGHT_SLICES in lights.glsl.
pub const SLICES: u32 = 48;
pub const CLUSTERS: u32 = TILES * SLICES;
pub const PER_TILE: u32 = 1024;
pub const INDEX_CAPACITY: u32 = CLUSTERS * 32;
pub const MAX_LIGHTS: usize = 8192;
pub const LAST_SLICE: f32 = 8000.0;
/// The clusters buffer's head (lights.glsl `lightSlicing`).
const SLICING_BYTES: u64 = 16;
const HEADER_BYTES: u64 = 16;

pub const POINT: u32 = 1;
pub const CONE: u32 = 2;
pub const BEAM: u32 = 4;
/// [`Light::along_line`].
const LINE_EQUAL: f32 = 5.0;
/// Kind flags: the ground's height is added to y on the GPU (and, with
/// [`GROUND_WATER`], the water's level when that is higher).
pub const GROUND: u32 = 0x100;
pub const GROUND_WATER: u32 = 0x200;

/// A lasting light ([`Lights::add`]): its slot and the slot's generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LightId {
    slot: u32,
    generation: u32,
}

/// The lasting lights as authored (BT.709 tints), a slot each, and the
/// slots changed since the store was last written.
#[derive(Debug, Default)]
struct LightSet {
    slots: Vec<Light>,
    generations: Vec<u32>,
    free: Vec<u32>,
    dirty: Vec<u32>,
    /// Every slot is written again (a new store, a new working space).
    all: bool,
    /// Live lights on the ground (the lift runs while any is).
    ground: u32,
}

impl LightSet {
    fn add(&mut self, light: Light) -> LightId {
        let slot = match self.free.pop() {
            Some(slot) => slot,
            None if self.slots.len() < MAX_LIGHTS => {
                self.slots.push(Light::NONE);
                self.generations.push(0);
                self.slots.len() as u32 - 1
            }
            // Full: the light is not kept (its id stays stale).
            None => {
                return LightId {
                    slot: u32::MAX,
                    generation: 0,
                };
            }
        };
        self.put(slot, light);
        LightId {
            slot,
            generation: self.generations[slot as usize],
        }
    }

    /// A removal moves the slot's generation on, so an old id never
    /// matches a free or reused slot.
    fn live(&self, id: LightId) -> bool {
        self.generations.get(id.slot as usize) == Some(&id.generation)
    }

    fn set(&mut self, id: LightId, light: Light) -> bool {
        self.live(id) && {
            self.put(id.slot, light);
            true
        }
    }

    fn remove(&mut self, id: LightId) -> bool {
        self.live(id) && {
            self.put(id.slot, Light::NONE);
            self.generations[id.slot as usize] = self.generations[id.slot as usize].wrapping_add(1);
            self.free.push(id.slot);
            true
        }
    }

    fn put(&mut self, slot: u32, light: Light) {
        let at = &mut self.slots[slot as usize];
        self.ground -= u32::from(at.on_ground_flagged());
        self.ground += u32::from(light.on_ground_flagged());
        *at = light;
        self.dirty.push(slot);
    }

    /// The slots to write, in runs of consecutive slots (all of them after
    /// [`Self::all`]); clears the record.
    fn take_runs(&mut self) -> Vec<(u32, u32)> {
        let mut slots = std::mem::take(&mut self.dirty);
        if std::mem::take(&mut self.all) {
            return if self.slots.is_empty() {
                Vec::new()
            } else {
                vec![(0, self.slots.len() as u32)]
            };
        }
        slots.sort_unstable();
        slots.dedup();
        let mut runs: Vec<(u32, u32)> = Vec::new();
        for slot in slots {
            match runs.last_mut() {
                Some((start, n)) if *start + *n == slot => *n += 1,
                _ => runs.push((slot, 1)),
            }
        }
        runs
    }
}

/// One light, as `lights.glsl` reads it (64 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Light {
    pub position: [f32; 3],
    pub range: f32,
    pub color: [f32; 3],
    pub kind: u32,
    pub direction: [f32; 3],
    pub half_length: f32,
    pub profile: [f32; 4],
}

impl Light {
    /// An empty slot: no colour, so no bounds; not on the ground.
    pub const NONE: Light = Light {
        position: [0.0; 3],
        range: 0.0,
        color: [0.0; 3],
        kind: 0,
        direction: [0.0; 3],
        half_length: 0.0,
        profile: [0.0; 4],
    };

    pub fn on_ground_flagged(&self) -> bool {
        self.kind & (GROUND | GROUND_WATER) != 0
    }

    pub fn point(position: Vec3, color: Vec3, intensity: f32, range: f32, radius: f32) -> Self {
        Self {
            position: position.to_array(),
            range,
            color: crate::lighting::unit_tint(color.to_array()),
            kind: POINT,
            direction: [0.0, -1.0, 0.0],
            half_length: 0.0,
            profile: [0.0, 0.0, radius.max(1e-3), intensity.max(0.0)],
        }
    }

    /// A point light whose colour is already a working-space unit tint
    /// (master's `Light::point_raw`).
    pub fn point_raw(position: Vec3, color: [f32; 3], intensity: f32, range: f32, radius: f32) -> Self {
        Self {
            position: position.to_array(),
            range,
            color,
            kind: POINT,
            direction: [0.0, -1.0, 0.0],
            half_length: 0.0,
            profile: [0.0, 0.0, radius.max(1e-3), intensity.max(0.0)],
        }
    }

    /// A light along the segment of `half` metres either way of `position`
    /// along `direction` (unit), its colour already a working-space unit tint.
    pub fn beam_raw(
        position: Vec3,
        direction: Vec3,
        half: f32,
        color: [f32; 3],
        intensity: f32,
        range: f32,
        radius: f32,
    ) -> Self {
        Self {
            kind: BEAM,
            direction: direction.to_array(),
            half_length: half,
            ..Self::point_raw(position, color, intensity, range, radius)
        }
    }

    /// A beam's, summed along its line (`lights.glsl`): as bright as its
    /// nearest point's at [`LINE_EQUAL`] metres, brighter farther off.
    pub fn along_line(mut self) -> Self {
        self.profile[0] = 1.0 / (std::f32::consts::PI * LINE_EQUAL);
        self
    }

    /// Lifted by the ground's height on the GPU.
    pub fn on_ground(mut self, water: bool) -> Self {
        self.kind |= if water { GROUND_WATER } else { GROUND };
        self
    }

    pub fn intensity(&self) -> f32 {
        self.profile[3]
    }

    /// The bounding sphere inside which it gives at least `cutoff` lux.
    pub fn bounds(&self, cutoff: f32) -> (Vec3, f32) {
        let i = self.intensity();
        if i <= 0.0 {
            return (Vec3::from(self.position), 0.0);
        }
        let brightest = self.color[0].max(self.color[1]).max(self.color[2]).max(0.0);
        let reach = (i * brightest / cutoff.max(1e-9)).sqrt();
        let radius = if self.range > 0.0 { self.range.min(reach) } else { reach };
        (
            Vec3::from(self.position),
            radius + if self.kind == BEAM { self.half_length } else { 0.0 },
        )
    }
}

/// `n` test lights over a disc (master's `lights::scatter`).
pub fn scatter(n: u32, centre: Vec2, radius: f32, lift: f32, seed: u32, ground: &dyn Fn(Vec2) -> f32) -> Vec<Light> {
    let mut state = seed.wrapping_mul(0x9e37_79b9) ^ 0x85eb_ca6b;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state as f32 / u32::MAX as f32
    };
    (0..n)
        .map(|_| {
            let (a, r) = (next() * core::f32::consts::TAU, radius * next().sqrt());
            let p = centre + Vec2::new(a.cos(), a.sin()) * r;
            let hue = next();
            let color = Vec3::new(1.0, 0.55, 0.2).lerp(Vec3::new(0.35, 0.6, 1.0), hue);
            let intensity = 2.0e6 * (1.0 + 2.0 * next());
            let range = 15.0 + 30.0 * next();
            Light::point(
                Vec3::new(p.x, ground(p) + lift, p.y),
                color,
                intensity,
                range,
                range * 0.25,
            )
        })
        .collect()
}

/// Fixed point lights from the settings: `lights.points=x,y,z,r,g,b,
/// intensity,range,radius;...` (BT.709 colours, candela, metres).
fn points(env: &Env) -> Vec<Light> {
    env.setting("lights.points")
        .unwrap_or_default()
        .split(';')
        .filter_map(|l| {
            let v: Vec<f32> = l.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            (v.len() == 9).then(|| {
                Light::point(
                    Vec3::new(v[0], v[1], v[2]),
                    Vec3::new(v[3], v[4], v[5]),
                    v[6],
                    v[7],
                    v[8],
                )
            })
        })
        .collect()
}

/// The view's four corner rays from the eye (unit).
fn corner_rays(view_proj: Mat4, cam_pos: Vec3, near: f32) -> [Vec3; 4] {
    let inv = view_proj.inverse();
    [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)].map(|(x, y)| {
        let p = inv * glam::Vec4::new(x, y, near / 100.0, 1.0);
        (p.truncate() / p.w - cam_pos).normalize_or_zero()
    })
}

/// The nearest view depth at which the view's corners meet the level plane
/// at `height` from above (0: none does). The slices' fit starts from it
/// (`lights_fit.comp`): with the camera's focus on the ground, little that
/// lights can show is much nearer.
pub fn plane_near(view_proj: Mat4, cam_pos: Vec3, forward: Vec3, near: f32, height: f32) -> f32 {
    let hits = corner_rays(view_proj, cam_pos, near).into_iter().filter_map(|d| {
        let t = (height - cam_pos.y) / d.y;
        (d.y < -1e-6 && t > 0.0).then(|| t * d.dot(forward))
    });
    let nearest = hits.fold(f32::INFINITY, f32::min);
    if nearest.is_finite() { nearest } else { 0.0 }
}

/// The view depths the map can occupy (master's `lights::depth_range`).
pub fn depth_range(view_proj: Mat4, cam_pos: Vec3, forward: Vec3, near: f32, y_lo: f32, y_hi: f32) -> (f32, f32) {
    let (mut lo, mut hi) = (f32::INFINITY, 0.0f32);
    let inside = cam_pos.y >= y_lo && cam_pos.y <= y_hi;
    for d in corner_rays(view_proj, cam_pos, near) {
        let depth_at = |plane: f32| {
            let t = (plane - cam_pos.y) / d.y;
            (d.y.abs() > 1e-6 && t > 0.0).then(|| t * d.dot(forward))
        };
        let far = if cam_pos.y > y_lo {
            depth_at(y_lo)
        } else {
            depth_at(y_hi)
        };
        hi = hi.max(far.unwrap_or(LAST_SLICE));
        let close = if cam_pos.y > y_hi {
            depth_at(y_hi)
        } else if cam_pos.y < y_lo {
            depth_at(y_lo)
        } else {
            None
        };
        if let Some(z) = close {
            lo = lo.min(z);
        }
    }
    let lo = if inside || !lo.is_finite() { near } else { lo };
    let lo = lo.max(near * 2.0).min(LAST_SLICE * 0.5);
    (lo, hi.clamp(lo * 1.5, LAST_SLICE))
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FrameUbo {
    view_proj: [f32; 16],
    inv_view_proj: [f32; 16],
    cam_pos: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    forward: [f32; 4],
    grid: [u32; 4],
    slicing: [f32; 4],
    model: [u32; 4],
    photometry: [f32; 4],
    /// The view's planes (`frame::frustum_planes`): the bounds step drops
    /// a light whose sphere is outside one.
    planes: [[f32; 4]; 6],
}

/// The lights' resources, which every lit pass reads.
#[derive(Clone, Copy)]
pub struct LightBuffers {
    pub frame: BufferId,
    pub list: BufferId,
    pub clusters: BufferId,
}

impl LightBuffers {
    /// A lit pass's reads (`stage`: where it shades).
    pub fn reads<M>(&self, pass: Pass<M>, stage: ShaderStage) -> Pass<M> {
        pass.uniform(self.frame, stage)
            .read(self.list, stage)
            .read(self.clusters, stage)
    }

    /// The three handles a lit pass's table holds at `AE_LIGHT_BASE`.
    pub fn handles(&self, ix: &Indices<'_>) -> [u32; 3] {
        [
            ix.uniform(self.frame),
            ix.storage_buffer(self.list),
            ix.storage_buffer(self.clusters),
        ]
    }
}

pub struct Lights {
    pub buffers: LightBuffers,
    /// This frame's header and lights (the bursts).
    staging: BufferId,
    /// The lasting lights, a slot each (`State`), and this frame's changed
    /// slots (`Upload`).
    store: BufferId,
    patches: BufferId,
    table: BufferId,
    fit: PipelineId,
    /// `lights.fit`.
    fitted: bool,
    bounds: PipelineId,
    tiles: PipelineId,
    cull: PipelineId,
    lift: PipelineId,
    heights: ImageId,
    samplers: crate::terrain::Samplers,
    /// The scatter's size, and whether it has been placed (on the first
    /// frame, around the focus).
    scatter: u32,
    scattered: bool,
    /// The `lights.points` setting the set was made with.
    points: String,
    set: LightSet,
    /// This frame's copies from `patches` into `store` (offset in each,
    /// bytes).
    copies: Vec<(u64, u64, u64)>,
    /// This frame's slots copied from the store, and lights from staging.
    stored: u32,
    framed: u32,
    on: bool,
    /// This frame's lights besides the fixed ones (the particles' bursts,
    /// in the working space), set before [`Self::update`].
    pub dynamic: Vec<Light>,
    /// The push of `lights_ground.comp` when a staged light is on the
    /// ground.
    lift_push: Option<Push>,
    /// The units' model lights appended on the GPU this frame (rows).
    pub unit_rows: u32,
    pub unit_lights: u32,
}

impl Lights {
    /// Keep the previous declaration's lasting lights (the settings', its
    /// scatter, any added since) when the settings' lights are the same;
    /// the new store is written whole on its first frame.
    pub fn carry(&mut self, old: Lights) {
        if old.scatter == self.scatter && old.points == self.points {
            self.set = old.set;
            self.scattered = old.scattered;
        }
        self.set.all = true;
    }

    /// Add a lasting light (its colour a BT.709 tint; [`GROUND`] or
    /// [`GROUND_WATER`] lift it onto the ground on the GPU). At
    /// [`MAX_LIGHTS`] it is not kept, and the id it returns is never live.
    pub fn add(&mut self, light: Light) -> LightId {
        self.set.add(light)
    }

    /// Change a lasting light; false if it was removed.
    pub fn set(&mut self, id: LightId, light: Light) -> bool {
        self.set.set(id, light)
    }

    /// Remove a lasting light; false if it already was.
    pub fn remove(&mut self, id: LightId) -> bool {
        self.set.remove(id)
    }

    /// The lights' buffers and pipelines; the pass is [`Self::pass`].
    pub fn declare<M: 'static>(
        g: &mut Graph<M>,
        env: &Env,
        heights: ImageId,
        samplers: crate::terrain::Samplers,
    ) -> Self {
        let storage = vk::BUFFER_STORAGE;
        let size = HEADER_BYTES + (MAX_LIGHTS * size_of::<Light>()) as u64;
        let words = 2 * MAX_LIGHTS as u64 + TILES as u64 * (1 + PER_TILE as u64) + INDEX_CAPACITY as u64;
        let frame = g.buffer(
            "lights.frame",
            size_of::<FrameUbo>() as u64,
            vk::BUFFER_UNIFORM,
            Class::Upload,
        );
        let staging = g.buffer(
            "lights.staging",
            size,
            vk::BUFFER_STORAGE | vk::BUFFER_TRANSFER_SRC,
            Class::Upload,
        );
        let slots = (MAX_LIGHTS * size_of::<Light>()) as u64;
        let store = g.buffer(
            "lights.store",
            slots,
            vk::BUFFER_TRANSFER_DST | vk::BUFFER_TRANSFER_SRC,
            Class::State,
        );
        let patches = g.buffer("lights.patches", slots, vk::BUFFER_TRANSFER_SRC, Class::Upload);
        let list = g.buffer(
            "lights.list",
            size,
            storage | vk::BUFFER_TRANSFER_DST | vk::BUFFER_TRANSFER_SRC,
            Class::Transient,
        );
        let clusters = g.buffer(
            "lights.clusters",
            SLICING_BYTES + CLUSTERS as u64 * 8 + words * 4,
            storage | vk::BUFFER_TRANSFER_DST,
            Class::Transient,
        );
        let table = g.buffer(
            "lights.handles",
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
        let fit = compute(g, "lights fit", spirv!("lights_fit.comp"));
        let bounds = compute(g, "lights bounds", spirv!("lights_bounds.comp"));
        let tiles = compute(g, "lights tiles", spirv!("lights_tiles.comp"));
        let shader: &[u8] = if env.setting_or("lights.stats", 0u8) != 0 {
            spirv!("lights_cluster_stats.comp")
        } else {
            spirv!("lights_cluster.comp")
        };
        let cull = compute(g, "lights cluster", shader);
        let lift = compute(g, "lights ground", spirv!("lights_ground.comp"));
        let mut set = LightSet::default();
        for light in points(env) {
            set.add(light);
        }
        Self {
            buffers: LightBuffers { frame, list, clusters },
            staging,
            store,
            patches,
            table,
            fit,
            fitted: env.get(&crate::options::LIGHT_FIT),
            bounds,
            tiles,
            cull,
            lift,
            heights,
            samplers,
            scatter: env.setting_or("lights.scatter", 0),
            scattered: false,
            points: env.setting("lights.points").unwrap_or_default().to_string(),
            set,
            copies: Vec::new(),
            stored: 0,
            framed: 0,
            on: false,
            dynamic: Vec::new(),
            lift_push: None,
            unit_rows: 0,
            unit_lights: 0,
        }
    }

    /// The `lights store` pass: this frame's changed slots copied into the
    /// store (no commands, so skipped, when none changed).
    pub fn store_pass<M>(&self) -> Pass<M> {
        Pass::transfer("lights store")
            .transfer_src(self.patches)
            .transfer_dst(self.store)
    }

    pub fn record_store(&self, r: &mut Recorder<'_>) {
        for &(from, to, size) in &self.copies {
            r.copy(self.patches, from, self.store, to, size);
        }
    }

    /// The `lights list` pass: the header, the store's slots and this
    /// frame's lights copied into the list.
    pub fn list_pass<M>(&self) -> Pass<M> {
        Pass::transfer("lights list")
            .transfer_src(self.staging)
            .transfer_src(self.store)
            .discard(self.buffers.list, Role::TransferDst)
    }

    pub fn record_list(&self, r: &mut Recorder<'_>) {
        if !self.on {
            return;
        }
        let list = self.buffers.list;
        let size = size_of::<Light>() as u64;
        let (stored, framed) = (self.stored as u64 * size, self.framed as u64 * size);
        r.copy(self.staging, 0, list, 0, HEADER_BYTES);
        if stored > 0 {
            r.copy(self.store, 0, list, HEADER_BYTES, stored);
        }
        if framed > 0 {
            r.copy(self.staging, HEADER_BYTES, list, HEADER_BYTES + stored, framed);
        }
    }

    /// The `lights` pass: the ground lights lifted, the units' model
    /// lights appended (their reads added by the caller), the slices
    /// fitted, the bounds, the tiles, the clusters.
    pub fn pass<M>(&self) -> Pass<M> {
        let b = self.buffers;
        Pass::compute("lights")
            .sampled(self.heights, ShaderStage::Compute)
            .uniform(b.frame, ShaderStage::Compute)
            .uniform(self.table, ShaderStage::Compute)
            .access(b.list, Role::StorageBufferReadWrite(ShaderStage::Compute))
            .discard(b.clusters, Role::StorageBufferWrite(ShaderStage::Compute))
    }

    /// Stage the list and write the frame block (master's `write_frame`).
    pub fn update(&mut self, c: &Config, f: &FrameData, ix: &Indices<'_>, up: &mut Uploads) {
        let view_proj = mat(&f.view_proj);
        let eye = Vec3::new(f.eye[0], f.eye[1], f.eye[2]);
        let view = mat(&f.view);
        let axes = [view.row(0).truncate(), view.row(1).truncate(), -view.row(2).truncate()];
        let near = f.clip[0];
        // The map's heights, with room above for the units, the particles
        // and the lights over them (master's band).
        let (lo, hi) = (
            c.ground.height_offset,
            c.ground.height_offset + c.ground.height_scale + 80.0,
        );
        let depths = depth_range(view_proj, eye, axes[2], near, lo, hi);
        let ground_near = plane_near(view_proj, eye, axes[2], near, f.focus[1]);
        let ev100 = if c.auto_exposure {
            crate::lighting::MIN_EV100
        } else {
            c.ev100
        };
        let cutoff = crate::lighting::cull_cutoff(crate::lighting::exposure(ev100));
        // The scatter, around the first frame's focus (master placed it
        // around the camera's target before the first frame).
        if self.scatter > 0 && !self.scattered {
            self.scattered = true;
            let centre = Vec2::new(f.focus[0], f.focus[2]);
            for light in scatter(self.scatter, centre, 400.0, 4.0, 7, &|_| 0.0) {
                self.set.add(light.on_ground(false));
            }
        }
        // The lasting lights that changed (all of them in a new store), in
        // the working space, into this frame's patches.
        if f.flags & FRAME_STATE_FRESH != 0 {
            self.set.all = true;
        }
        self.copies.clear();
        let runs = self.set.take_runs();
        if !runs.is_empty() {
            let size = size_of::<Light>() as u64;
            let mut patch = Vec::with_capacity(runs.iter().map(|r| r.1 as usize).sum());
            for (start, n) in runs {
                self.copies
                    .push((patch.len() as u64 * size, start as u64 * size, n as u64 * size));
                patch.extend(
                    self.set.slots[start as usize..(start + n) as usize]
                        .iter()
                        .map(|l| Light {
                            color: c.working.from_709(l.color),
                            ..*l
                        }),
                );
            }
            up.write(self.patches, 0, slice_bytes(&patch));
        }
        // The list: the store's slots, then this frame's lights (in the
        // working space already), under the cap.
        let stored = self.set.slots.len();
        let framed = self.dynamic.len().min(MAX_LIGHTS - stored);
        let count = stored + framed;
        self.on = count > 0 || self.unit_lights > 0;
        let (stored, framed, count) = if self.on { (stored, framed, count) } else { (0, 0, 0) };
        let appended = if self.on {
            (self.unit_lights as usize).min(MAX_LIGHTS - count)
        } else {
            0
        };
        let header = [(count + appended) as u32, 0, 0, 0];
        up.write_pod(self.staging, 0, &header);
        if framed > 0 {
            up.write(self.staging, HEADER_BYTES, slice_bytes(&self.dynamic[..framed]));
        }
        (self.stored, self.framed) = (stored as u32, framed as u32);
        let ground = self.set.ground > 0 || self.dynamic[..framed].iter().any(Light::on_ground_flagged);
        self.lift_push = (count > 0 && ground).then(|| {
            let g = &c.ground;
            let mut push = Push {
                words: [count as u32, g.water_level.unwrap_or(f32::NAN).to_bits(), 0, 0],
                ..Push::default()
            };
            push.words2[..3].copy_from_slice(&[g.height_scale, g.height_offset, g.cell_size].map(f32::to_bits));
            push.image(0, ix.sampled(self.heights));
            push.sampler(0, self.samplers.index(ix, 1));
            push
        });
        let ubo = FrameUbo {
            view_proj: f.view_proj,
            inv_view_proj: view_proj.inverse().to_cols_array(),
            cam_pos: eye.extend(near).to_array(),
            right: axes[0].extend(0.0).to_array(),
            up: axes[1].extend(0.0).to_array(),
            forward: axes[2].extend(0.0).to_array(),
            grid: [TILES_X, TILES_Y, SLICES, u32::from(self.on)],
            slicing: [
                depths.0,
                (SLICES.max(2) - 1) as f32 / (depths.1 / depths.0).ln(),
                f.width.max(1) as f32,
                f.height.max(1) as f32,
            ],
            model: [
                count as u32,
                if self.on { self.unit_rows } else { 0 },
                0,
                u32::from(self.fitted),
            ],
            photometry: [cutoff, ground_near, 0.0, 0.0],
            planes: frustum_planes(view_proj),
        };
        up.write(self.buffers.frame, 0, bytes_of(&ubo));
        up.write_pod(self.table, 0, &self.buffers.handles(ix));
    }

    /// The player chose other settings.
    pub fn configure(&mut self, env: &Env) {
        self.fitted = env.get(&crate::options::LIGHT_FIT);
    }

    pub fn record(&self, r: &mut Recorder<'_>, append: impl FnOnce(&mut Recorder<'_>) -> bool) {
        if !self.on {
            return;
        }
        if let Some(mut push) = self.lift_push {
            push.table(r.uniform(self.table));
            r.bind(self.lift);
            r.push(&push);
            r.dispatch(push.words[0].div_ceil(64), 1, 1);
            r.barrier(Barrier::compute());
        }
        append(r);
        r.barrier(Barrier::compute());
        let mut push = Push::default();
        push.table(r.uniform(self.table));
        r.bind(self.fit);
        r.push(&push);
        r.dispatch(1, 1, 1);
        r.barrier(Barrier::compute());
        r.bind(self.bounds);
        let listed = self.stored + self.framed;
        let groups = if self.unit_lights > 0 {
            (MAX_LIGHTS as u32).div_ceil(64)
        } else {
            listed.div_ceil(64)
        };
        r.dispatch(groups.max(1), 1, 1);
        r.barrier(Barrier::compute());
        r.bind(self.tiles);
        r.dispatch(TILES, 1, 1);
        r.barrier(Barrier::compute());
        r.bind(self.cull);
        r.dispatch(TILES * SLICES, 1, 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn light(x: f32) -> Light {
        Light::point(Vec3::new(x, 0.0, 0.0), Vec3::ONE, 1.0e6, 10.0, 1.0)
    }

    #[test]
    fn a_set_reuses_removed_slots_and_refuses_old_ids() {
        let mut set = LightSet::default();
        let a = set.add(light(1.0));
        let b = set.add(light(2.0).on_ground(false));
        assert_eq!(set.ground, 1);
        assert!(set.remove(a));
        assert!(!set.remove(a), "removed twice");
        assert_eq!(set.slots[0], Light::NONE, "a removed slot is empty");
        let c = set.add(light(3.0));
        assert_eq!(c.slot, a.slot, "the free slot is reused");
        assert!(!set.set(a, light(9.0)), "the old id does not reach the new light");
        assert!(set.set(c, light(4.0)));
        assert!(set.remove(b));
        assert_eq!(set.ground, 0);
        assert_eq!(set.slots.len(), 2);
    }

    #[test]
    fn changed_slots_go_up_in_runs_and_all_after_a_new_store() {
        let mut set = LightSet::default();
        let ids: Vec<LightId> = (0..6).map(|i| set.add(light(i as f32))).collect();
        assert_eq!(set.take_runs(), vec![(0, 6)]);
        assert!(set.take_runs().is_empty(), "nothing changed since");
        set.set(ids[4], light(40.0));
        set.remove(ids[1]);
        set.set(ids[2], light(20.0));
        set.set(ids[4], light(41.0));
        assert_eq!(set.take_runs(), vec![(1, 2), (4, 1)]);
        set.all = true;
        assert_eq!(set.take_runs(), vec![(0, 6)]);
    }

    #[test]
    fn the_ground_plane_starts_where_the_views_lower_edge_meets_it() {
        // 100 m up, looking 45 degrees down along -z, 90 degrees of view
        // top to bottom: the lower edge looks straight down.
        let eye = Vec3::new(0.0, 100.0, 0.0);
        let forward = Vec3::new(0.0, -1.0, -1.0).normalize();
        let view = Mat4::look_to_rh(eye, forward, Vec3::Y);
        let proj = Mat4::perspective_infinite_reverse_rh(std::f32::consts::FRAC_PI_2, 1.0, 0.25);
        let near = plane_near(proj * view, eye, forward, 0.25, 0.0);
        // Straight down 100 m is 100 cos 45 along the view; the corners are
        // off to the sides, at the same depth.
        assert!((near - 100.0 * std::f32::consts::FRAC_1_SQRT_2).abs() < 0.01, "{near}");
        // A plane 50 m up is half as far; one above the eye is not met from above.
        let half = plane_near(proj * view, eye, forward, 0.25, 50.0);
        assert!((half - 50.0 * std::f32::consts::FRAC_1_SQRT_2).abs() < 0.01, "{half}");
        assert_eq!(plane_near(proj * view, eye, forward, 0.25, 150.0), 0.0);
        // Looking up, no corner meets the ground.
        let up = Vec3::new(0.0, 1.0, -0.1).normalize();
        let view = Mat4::look_to_rh(eye, up, Vec3::Z);
        assert_eq!(plane_near(proj * view, eye, up, 0.25, 0.0), 0.0);
    }

    #[test]
    fn a_full_set_keeps_nothing_more() {
        let mut set = LightSet::default();
        for i in 0..MAX_LIGHTS {
            set.add(light(i as f32));
        }
        let extra = set.add(light(-1.0));
        assert!(!set.live(extra));
        assert!(!set.remove(extra));
        assert_eq!(set.slots.len(), MAX_LIGHTS);
    }
}
