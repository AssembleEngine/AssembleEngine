//! Clustered lights (master's `lights.rs`): the frame's light list and,
//! per view cluster, the lights that reach it. The list is the module's: a
//! scatter of test lights (`lights.scatter=N`, placed around the first
//! frame's focus), the particles' burst lights, and the units' model
//! lights appended on the GPU.
//!
//! The module has no CPU heights: a light it puts on the ground is flagged
//! ([`GROUND`], [`GROUND_WATER`]) with its lift as its y, and the `lights`
//! pass adds the ground's height on the GPU (`lights_ground.comp`).
//!
//! The view is cut into [`TILES_X`] × [`TILES_Y`] tiles and [`SLICES`]
//! slices. The `lights` pass copies the staged list into the frame's list,
//! lifts the ground lights, bounds each light, lists each tile's lights,
//! then each cluster's.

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
pub const SLICES: u32 = 16;
pub const CLUSTERS: u32 = TILES * SLICES;
pub const PER_TILE: u32 = 1024;
pub const INDEX_CAPACITY: u32 = CLUSTERS * 32;
pub const MAX_LIGHTS: usize = 8192;
pub const LAST_SLICE: f32 = 8000.0;
const HEADER_BYTES: u64 = 16;

pub const POINT: u32 = 1;
pub const CONE: u32 = 2;
pub const BEAM: u32 = 4;
/// Kind flags: the ground's height is added to y on the GPU (and, with
/// [`GROUND_WATER`], the water's level when that is higher).
pub const GROUND: u32 = 0x100;
pub const GROUND_WATER: u32 = 0x200;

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

/// The view depths the map can occupy (master's `lights::depth_range`).
pub fn depth_range(view_proj: Mat4, cam_pos: Vec3, forward: Vec3, near: f32, y_lo: f32, y_hi: f32) -> (f32, f32) {
    let inv = view_proj.inverse();
    let (mut lo, mut hi) = (f32::INFINITY, 0.0f32);
    let inside = cam_pos.y >= y_lo && cam_pos.y <= y_hi;
    for (x, y) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
        let p = inv * glam::Vec4::new(x, y, near / 100.0, 1.0);
        let d = (p.truncate() / p.w - cam_pos).normalize_or_zero();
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
    staging: BufferId,
    table: BufferId,
    bounds: PipelineId,
    tiles: PipelineId,
    cull: PipelineId,
    lift: PipelineId,
    heights: ImageId,
    samplers: crate::terrain::Samplers,
    /// The scatter's size (placed on the first frame), the scatter, and the
    /// bytes staged this frame.
    scatter: u32,
    scattered: Option<Vec<Light>>,
    fixed: Vec<Light>,
    staged: u64,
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
    /// Keep the previous declaration's scatter (placed on its first frame).
    pub fn carry(&mut self, old: Lights) {
        if old.scatter == self.scatter {
            self.scattered = old.scattered;
        }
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
        let list = g.buffer(
            "lights.list",
            size,
            storage | vk::BUFFER_TRANSFER_DST | vk::BUFFER_TRANSFER_SRC,
            Class::Transient,
        );
        let clusters = g.buffer(
            "lights.clusters",
            CLUSTERS as u64 * 8 + words * 4,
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
        let bounds = compute(g, "lights bounds", spirv!("lights_bounds.comp"));
        let tiles = compute(g, "lights tiles", spirv!("lights_tiles.comp"));
        let cull = compute(g, "lights cluster", spirv!("lights_cluster.comp"));
        let lift = compute(g, "lights ground", spirv!("lights_ground.comp"));
        Self {
            buffers: LightBuffers { frame, list, clusters },
            staging,
            table,
            bounds,
            tiles,
            cull,
            lift,
            heights,
            samplers,
            scatter: env.setting_or("lights.scatter", 0),
            scattered: None,
            fixed: points(env),
            staged: HEADER_BYTES,
            on: false,
            dynamic: Vec::new(),
            lift_push: None,
            unit_rows: 0,
            unit_lights: 0,
        }
    }

    /// The `lights` pass: the staged list copied in, the units' model
    /// lights appended (their reads added by the caller), the bounds, the
    /// tiles, the clusters.
    pub fn pass<M>(&self) -> Pass<M> {
        let write = Role::StorageBufferWrite(ShaderStage::Compute);
        let b = self.buffers;
        Pass::compute("lights")
            .read(self.staging, ShaderStage::Compute)
            .sampled(self.heights, ShaderStage::Compute)
            .uniform(b.frame, ShaderStage::Compute)
            .uniform(self.table, ShaderStage::Compute)
            .discard(b.list, write)
            .discard(b.clusters, write)
    }

    /// Stage the list and write the frame block (master's `write_frame`).
    pub fn update(&mut self, c: &Config, f: &FrameData, ix: &Indices<'_>, up: &mut Uploads) {
        let view_proj = mat(&f.view_proj);
        let eye = Vec3::new(f.eye[0], f.eye[1], f.eye[2]);
        let view = mat(&f.view);
        let axes = [view.row(0).truncate(), view.row(1).truncate(), -view.row(2).truncate()];
        let near = f.clip[0];
        // The map's height band bounds the slices.
        let (lo, hi) = (
            c.ground
                .height_offset
                .min(c.ground.water_level.unwrap_or(f32::INFINITY))
                - 1.0,
            c.ground.height_offset + c.ground.height_scale + 1.0,
        );
        let depths = depth_range(view_proj, eye, axes[2], near, lo, hi);
        let ev100 = if c.auto_exposure {
            crate::lighting::MIN_EV100
        } else {
            c.ev100
        };
        let cutoff = crate::lighting::cull_cutoff(crate::lighting::exposure(ev100));
        // The scatter, around the first frame's focus (master placed it
        // around the camera's target before the first frame).
        if self.scatter > 0 && self.scattered.is_none() {
            let centre = Vec2::new(f.focus[0], f.focus[2]);
            self.scattered = Some(
                scatter(self.scatter, centre, 400.0, 4.0, 7, &|_| 0.0)
                    .into_iter()
                    .map(|l| l.on_ground(false))
                    .collect(),
            );
        }
        let planes = frustum_planes(view_proj);
        // A ground light's y is its lift until the GPU adds the height: its
        // sphere is tested over the map's height band.
        let band = (
            c.ground.height_offset + 0.5 * c.ground.height_scale,
            0.5 * c.ground.height_scale.abs()
                + c.ground.water_level.map_or(0.0, |w| (w - c.ground.height_offset).abs()),
        );
        let list: Vec<Light> = self
            .fixed
            .iter()
            .chain(self.scattered.iter().flatten())
            .map(|l| Light {
                color: c.working.from_709(l.color),
                ..*l
            })
            .chain(self.dynamic.iter().copied())
            .filter(|l| {
                let (mut p, mut r) = l.bounds(cutoff);
                if l.kind & (GROUND | GROUND_WATER) != 0 {
                    p.y += band.0;
                    r += band.1;
                }
                planes.iter().all(|q| q[0] * p.x + q[1] * p.y + q[2] * p.z + q[3] >= -r)
            })
            .take(MAX_LIGHTS)
            .collect();
        self.on = !list.is_empty() || self.unit_lights > 0;
        let count = if self.on { list.len() } else { 0 };
        let appended = if self.on {
            (self.unit_lights as usize).min(MAX_LIGHTS - count)
        } else {
            0
        };
        let header = [(count + appended) as u32, 0, 0, 0];
        up.write_pod(self.staging, 0, &header);
        if count > 0 {
            up.write(self.staging, HEADER_BYTES, slice_bytes(&list[..count]));
        }
        self.staged = HEADER_BYTES + (count * size_of::<Light>()) as u64;
        self.lift_push = list[..count]
            .iter()
            .any(|l| l.kind & (GROUND | GROUND_WATER) != 0)
            .then(|| {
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
            model: [count as u32, if self.on { self.unit_rows } else { 0 }, 0, 0],
            photometry: [cutoff, 0.0, 0.0, 0.0],
        };
        up.write(self.buffers.frame, 0, bytes_of(&ubo));
        up.write_pod(self.table, 0, &self.buffers.handles(ix));
    }

    pub fn record(&self, r: &mut Recorder<'_>, append: impl FnOnce(&mut Recorder<'_>) -> bool) {
        if !self.on {
            return;
        }
        let b = self.buffers;
        r.copy(self.staging, 0, b.list, 0, self.staged);
        r.barrier(Barrier::transfer_to_compute());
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
        r.bind(self.bounds);
        r.push(&push);
        let listed = ((self.staged - HEADER_BYTES) / size_of::<Light>() as u64) as u32;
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
