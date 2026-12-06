//! Particles (master's `particles.rs`): bursts of an effect spawned into a
//! pool kept from frame to frame, simulated, sorted back to front and drawn
//! over the scene, with every blend master had.
//!
//! The bursts are the module's own. Master's came from the engine's effect
//! gatherers (deaths, shells, the X key), which are gone with the move: the
//! missing-data list in `docs/GAME_RENDERING.md`. Until a decision on
//! those, the module makes them from its settings: `particles.explode=N`
//! sets off N explosions around the first frame's focus, seeded as
//! master's `--explode` was (on land; master's shells over water threw a
//! column and spray instead, which needs the CPU heights the module lacks).
//!
//! * `particles sim`: the spawn of this frame's bursts into the ring, the
//!   simulation, the sort (four 8-bit radix passes) and, with the water
//!   split, the partition into the particles above and below the surface.
//! * `particle shadows`: the coloured shadows, each cascade's tile of the
//!   units' shadow cascades (with units' shadows).
//! * `particles underwater`: the split's particles below the surface, into
//!   the refraction.
//! * `particles ...`: the draw at half resolution (`particles.full=1`: at
//!   full) by `particles.blend`, then the composite over the scene. The
//!   packets at full resolution shade a checkerboard and rebuild or trace
//!   the other half (`particles.checkerboard=0`: every pixel).
//!
//! A burst's light (its effect's `light`) is a point light in the frame's
//! list while it lasts; on the ground it is lifted on the GPU.

use crate::effects::EffectDef;
use crate::frame::{CascadeUniforms, frustum_planes, mat, sun_direction};
use crate::lights::{Light, LightBuffers};
use crate::program::{bytes_of, slice_bytes};
use crate::settings::Config;
use crate::terrain::{GLOW_FORMAT, GroundInputs, SCENE_FORMAT, Samplers, Targets};
use crate::waves::Patch;
use ae_render_sdk::abi::commands::Barrier;
use ae_render_sdk::abi::module::{FRAME_STATE_FRESH, FrameData, debug};
use ae_render_sdk::abi::table::vk as tvk;
use ae_render_sdk::scene::*;
use ae_render_sdk::{spirv, vk};
use glam::{Vec2, Vec3};

pub const MAX_CAPACITY: u32 = 1 << 16;
pub const MAX_EFFECTS: usize = 16;
pub const MAX_BURSTS: usize = 1024;
const STATE_BYTES: u64 = 48;
const SORT_BLOCKS: u32 = 4;
const SORT_WORKGROUP: u32 = 256;
const SORT_BINS: u64 = 256;
/// The indirect block: the draw, the depth range, the casters' draw, the
/// split's below-water draw (`particles_common.glsl`).
const INDIRECT_BYTES: u64 = 64;
const CASTER_DRAW: u64 = 32;
const UNDERWATER_DRAW: u64 = 48;
const PUFF: usize = 128;
const R8_UNORM: u32 = 9;
pub const FROXEL: u32 = 4;
pub const FROXEL_SLICES: u32 = 32;
const PACKET_MASK_BUDGET: u64 = 8 << 20;
pub const SLICES: usize = 4;
pub const REFERENCE_LAYERS: u64 = 64;
const HALF_COLOR: u32 = vk::FORMAT_R16G16B16A16_SFLOAT;
const HALF_DEPTH: u32 = vk::FORMAT_R32_SFLOAT;
const SLICE_FORMATS: [u32; 1 + SLICES] = [
    vk::FORMAT_R16G16_SFLOAT,
    vk::FORMAT_R16G16B16A16_SFLOAT,
    vk::FORMAT_R16G16B16A16_SFLOAT,
    vk::FORMAT_R16G16B16A16_SFLOAT,
    vk::FORMAT_R16G16B16A16_SFLOAT,
];
const MOMENT_FORMATS: [u32; 4] = [
    vk::FORMAT_R32_SFLOAT,
    vk::FORMAT_R32G32B32A32_SFLOAT,
    vk::FORMAT_R16G16B16A16_SFLOAT,
    vk::FORMAT_R16G16B16A16_SFLOAT,
];
/// The handle table's words (`particles_common.glsl`, `AE_LIGHT_BASE`).
const TABLE_LIGHTS: usize = 14;

/// How the particles are blended (master's `ParticleBlend`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Blend {
    /// Sorted back to front, premultiplied over.
    Sorted,
    /// Moment-based order-independent transparency.
    Moments,
    /// Per-pixel fragment lists, sorted in the resolve.
    Reference,
    /// The lists as a volume, integrated in the resolve.
    Volume,
    /// Four depth slices, accumulated and composited.
    Slices,
    /// A froxel grid, injected and integrated by compute.
    Froxels,
    /// Sorted, blended per tile by compute (32-lane subgroups).
    Packets,
}

impl Blend {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "sorted" => Self::Sorted,
            "moments" => Self::Moments,
            "reference" => Self::Reference,
            "volume" => Self::Volume,
            "slices" => Self::Slices,
            "froxels" => Self::Froxels,
            "packets" => Self::Packets,
            _ => return None,
        })
    }

    pub fn lists(self) -> bool {
        matches!(self, Self::Reference | Self::Volume)
    }

    pub fn needs_sort(self) -> bool {
        matches!(self, Self::Sorted | Self::Packets)
    }
}

/// `count` particles of `effect` (a particle kind) at `pos` (on the
/// ground: `pos.y` above it), `age` seconds old as they spawn (an effect
/// started late: they start where they would be by then).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Burst {
    pub pos: [f32; 3],
    pub ground: bool,
    pub effect: u32,
    pub count: u32,
    pub scale: f32,
    pub seed: u32,
    pub age: f32,
}

/// `count` explosion sites scattered around `target` (x, z, scale, seed),
/// seeded as master's `explode_around`, over a square of side `spread`
/// (`None`: 120 m, or none for one).
pub fn explosion_sites(target: Vec2, count: u32, seed: u32, spread: Option<f32>) -> Vec<([f32; 2], f32, u32)> {
    (0..count)
        .map(|k| {
            let h = (seed ^ k.wrapping_mul(0x9e37_79b9)).wrapping_mul(0x85eb_ca6b);
            let spread = spread.unwrap_or(if count > 1 { 120.0 } else { 0.0 });
            let (dx, dz) = (
                ((h & 0xffff) as f32 / 65535.0 - 0.5) * spread,
                ((h >> 16) as f32 / 65535.0 - 0.5) * spread,
            );
            let scale = 0.8 + (h % 7) as f32 * 0.2;
            ([target.x + dx, target.y + dz], scale, h)
        })
        .collect()
}

/// A shader's SPIR-V as a slice (the arms of a choice agree on its type).
fn code(spirv: &'static [u8]) -> &'static [u8] {
    spirv
}

/// Bursts from the settings (`particles.bursts=x,y,z,ground,effect,count,
/// scale,seed;...`), set off on the first frame.
fn parse_bursts(text: &str) -> Vec<Burst> {
    text.split(';')
        .filter_map(|b| {
            let v: Vec<&str> = b.split(',').map(str::trim).collect();
            let f = |i: usize| v.get(i)?.parse::<f32>().ok();
            let u = |i: usize| v.get(i)?.parse::<u32>().ok();
            (v.len() == 8).then_some(())?;
            Some(Burst {
                pos: [f(0)?, f(1)?, f(2)?],
                ground: u(3)? != 0,
                effect: u(4)?,
                count: u(5)?,
                scale: f(6)?,
                seed: u(7)?,
                age: 0.0,
            })
        })
        .collect()
}

/// A catalogue from the settings (`particles.effects=...;...`), each effect
/// its gamut (0 BT.709, 1 P3, 2 BT.2020), colours at start and end (4
/// each), size, life, speed (2 each), up, spread, gravity, drag, emissive
/// (0, 1), emission (2), cover, fade-in, and optionally its light: colour
/// (3), intensity, range, size, height, life, flicker.
fn parse_effects(text: &str) -> Vec<EffectDef> {
    use crate::colorspace::Gamut;
    use crate::effects::EffectLight;
    text.split(';')
        .filter_map(|e| {
            let v: Vec<f32> = e.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            if v.len() != 24 && v.len() != 33 {
                return None;
            }
            let four = |i: usize| [v[i], v[i + 1], v[i + 2], v[i + 3]];
            Some(EffectDef {
                gamut: match v[0] as u32 {
                    1 => Gamut::P3,
                    2 => Gamut::Bt2020,
                    _ => Gamut::Bt709,
                },
                color_start: four(1),
                color_end: four(5),
                size: [v[9], v[10]],
                life: [v[11], v[12]],
                speed: [v[13], v[14]],
                up: v[15],
                spread: v[16],
                gravity: v[17],
                drag: v[18],
                emissive: v[19] != 0.0,
                emission: [v[20], v[21]],
                cover: v[22],
                fade_in: v[23],
                light: (v.len() == 33).then(|| EffectLight {
                    color: [v[24], v[25], v[26]],
                    intensity: v[27],
                    range: v[28],
                    size: v[29],
                    height: v[30],
                    life: v[31],
                    flicker: v[32],
                }),
            })
        })
        .collect()
}

/// The `n`th site of a stream of explosions over a square of side
/// `spread` around `target`, seeded as master's GPU bench (`emit`).
pub fn stream_site(target: Vec2, n: u32, spread: f32) -> ([f32; 2], f32, u32) {
    let h = n
        .wrapping_mul(0x9e37_79b9)
        .wrapping_add(0x7f4a_7c15)
        .wrapping_mul(0x85eb_ca6b);
    let (dx, dz) = (
        ((h & 0xffff) as f32 / 65535.0 - 0.5) * spread,
        ((h >> 16) as f32 / 65535.0 - 0.5) * spread,
    );
    ([target.x + dx, target.y + dz], 0.8 + (h % 7) as f32 * 0.2, h)
}

fn froxel_grid(extent: (u32, u32)) -> (u32, u32) {
    (extent.0.div_ceil(FROXEL), extent.1.div_ceil(FROXEL))
}

fn sort_groups(capacity: u32) -> u32 {
    capacity.div_ceil(SORT_BLOCKS * SORT_WORKGROUP)
}

/// The packets' tile size, tiles per row, and summary and mask words per
/// tile (master's `packet_bin_layout`).
fn packet_bin_layout(extent: (u32, u32), capacity: u32) -> (u32, u32, u32, u32) {
    let mask_words = capacity.div_ceil(32).max(1);
    let summary_words = mask_words.div_ceil(32);
    let mut bin_size = 16;
    loop {
        let bins = extent.0.div_ceil(bin_size) as u64 * extent.1.div_ceil(bin_size) as u64;
        if bins * (summary_words + mask_words) as u64 * 4 <= PACKET_MASK_BUDGET {
            break;
        }
        bin_size *= 2;
    }
    (bin_size, extent.0.div_ceil(bin_size), summary_words, mask_words)
}

/// The puff every particle is drawn with: a soft ball of value noise
/// (master's `puff_texels`).
fn puff_texels() -> Vec<u8> {
    fn hash(x: i32, y: i32, octave: i32) -> f32 {
        let mut h = (x as u32).wrapping_mul(0x8da6_b343)
            ^ (y as u32).wrapping_mul(0xd816_3841)
            ^ (octave as u32).wrapping_mul(0xcb1a_b31f);
        h ^= h >> 13;
        h = h.wrapping_mul(0x5bd1_e995);
        h ^= h >> 15;
        (h & 0xffff) as f32 / 65535.0
    }
    fn value_noise(x: f32, y: f32, octave: i32) -> f32 {
        let (ix, iy) = (x.floor() as i32, y.floor() as i32);
        let (fx, fy) = (x - x.floor(), y - y.floor());
        let (sx, sy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
        let top = hash(ix, iy, octave) + (hash(ix + 1, iy, octave) - hash(ix, iy, octave)) * sx;
        let bottom = hash(ix, iy + 1, octave) + (hash(ix + 1, iy + 1, octave) - hash(ix, iy + 1, octave)) * sx;
        top + (bottom - top) * sy
    }
    (0..PUFF * PUFF)
        .map(|i| {
            let (u, v) = ((i % PUFF) as f32 + 0.5, (i / PUFF) as f32 + 0.5);
            let (x, y) = (u / PUFF as f32 * 2.0 - 1.0, v / PUFF as f32 * 2.0 - 1.0);
            let r2 = x * x + y * y;
            if r2 >= 1.0 {
                return 0;
            }
            let ball = (1.0 - r2) * (1.0 - r2);
            let mut noise = 0.0;
            let mut amplitude = 0.5;
            for octave in 0..4 {
                let f = 4.0 * (1 << octave) as f32;
                noise += amplitude * value_noise(u / PUFF as f32 * f, v / PUFF as f32 * f, octave);
                amplitude *= 0.5;
            }
            ((ball * (0.35 + 1.3 * noise) - 0.04).clamp(0.0, 1.0) * 255.0).round() as u8
        })
        .collect()
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FrameUbo {
    view_proj: [f32; 16],
    cam_pos: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    forward: [f32; 4],
    frustum: [[f32; 4]; 6],
    step: [f32; 4],
    pool: [u32; 4],
    flags: [u32; 4],
    map: [f32; 4],
    height: [f32; 4],
    sun: [f32; 4],
    fog: [f32; 4],
    shadow: CascadeUniforms,
    effects: [[[f32; 4]; 6]; MAX_EFFECTS],
    photometry: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SpawnRecord {
    pos: [f32; 4],
    info: [u32; 4],
    /// The burst's age (seconds), then padding.
    age: [f32; 4],
}

/// The pool's buffers and the frame's uploads.
#[derive(Clone, Copy)]
struct Buffers {
    state: BufferId,
    keys: BufferId,
    keys_tmp: BufferId,
    histograms: BufferId,
    indirect: BufferId,
    spawns: BufferId,
    frame: BufferId,
    table: BufferId,
}

impl Buffers {
    /// The vertex stage's reads of a draw of the particles.
    fn draw_reads<M>(&self, pass: Pass<M>) -> Pass<M> {
        pass.read(self.state, ShaderStage::Vertex)
            .read(self.keys, ShaderStage::Vertex)
            .indirect(self.indirect)
            .uniform(self.frame, ShaderStage::Graphics)
            .uniform(self.table, ShaderStage::Graphics)
    }
}

/// The half-resolution targets: colour, glow, the scene's depth halved,
/// the blend's own images and buffers.
#[derive(Clone)]
struct Half {
    extent: (u32, u32),
    color: ImageId,
    glow: ImageId,
    depth: ImageId,
    /// The moments' four images, or the slices' range and four slices.
    images: Vec<ImageId>,
    /// The lists' counts and fragments, or the froxels' dispatch, grid and
    /// puffs.
    buffers: Vec<BufferId>,
}

/// The packets' targets (half or full resolution).
#[derive(Clone, Copy)]
struct PacketTargets {
    extent: (u32, u32),
    color: ImageId,
    glow: ImageId,
    masks: BufferId,
    puffs: BufferId,
    words: [u32; 6],
    /// Shades half the pixels and rebuilds or traces the rest
    /// (`particles_packets.comp` CHECKERBOARD; full resolution only).
    checkerboard: bool,
}

#[derive(Clone, Copy)]
struct Pipelines {
    spawn: PipelineId,
    clear: PipelineId,
    sim: PipelineId,
    histogram: PipelineId,
    scatter: PipelineId,
    caster: PipelineId,
    /// The split's spawn, sim, partition and below-water draw.
    split: Option<[PipelineId; 4]>,
}

pub struct Particles {
    blend: Blend,
    downscale: u32,
    capacity: u32,
    effects: Vec<EffectDef>,
    b: Buffers,
    p: Pipelines,
    puff: AssetId,
    depth_sampler: SamplerId,
    puff_sampler: SamplerId,
    samplers: Samplers,
    ground: GroundInputs,
    lights: LightBuffers,
    targets: Targets,
    half: Option<Half>,
    packets: Option<PacketTargets>,
    /// Bursts waiting to spawn.
    pending: Vec<Burst>,
    head: u32,
    last_time: Option<f32>,
    sim_time: f32,
    alive_until: f32,
    burst_lights: Vec<(Burst, f32)>,
    frames: u64,
    /// This frame's: whether anything is alive, whether the pool is
    /// cleared first, whether the casters draw, the spawn records and
    /// particles, the push base.
    active: bool,
    clear: bool,
    /// Clear the pool at the next update ([`Particles::wipe`]).
    wipe: bool,
    casting: bool,
    spawned: (u32, u32),
    push: Push,
    /// The waves' patch and image (the split), and whether the water is
    /// drawn.
    pub ride: Option<(Patch, u32)>,
    pub water_drawn: bool,
}

impl Particles {
    /// The pool, the uploads, the pipelines and the targets; the passes are
    /// declared where master's graph had them.
    #[allow(clippy::too_many_arguments)]
    pub fn declare<M>(
        g: &mut Graph<M>,
        c: &Config,
        env: &Env,
        ground: GroundInputs,
        samplers: Samplers,
        lights: LightBuffers,
        targets: Targets,
        split: bool,
    ) -> Self {
        let blend = env
            .setting("particles.blend")
            .and_then(Blend::parse)
            .unwrap_or(Blend::Sorted);
        // Every blend but the sorted ones draws at half resolution.
        let downscale = if env.setting_or("particles.full", 0u8) != 0 && blend.needs_sort() {
            1
        } else {
            2
        };
        let capacity = env
            .setting_or("particles.capacity", MAX_CAPACITY)
            .clamp(1, MAX_CAPACITY);
        // The game's particle kinds, or the settings' own
        // (`particles.effects`, tests).
        let catalogue = env
            .setting("particles.effects")
            .map_or_else(|| crate::fx::catalogue().kinds.clone(), parse_effects);
        let effects: Vec<EffectDef> = catalogue
            .iter()
            .take(MAX_EFFECTS)
            .map(|def| {
                let colour = |c4: [f32; 4]| {
                    let w = c.working.from_gamut(def.gamut, [c4[0], c4[1], c4[2]]);
                    [w[0], w[1], w[2], c4[3]]
                };
                let mut def = *def;
                def.color_start = colour(def.color_start);
                def.color_end = colour(def.color_end);
                if let Some(light) = &mut def.light {
                    light.color = c.working.unit_tint_from(def.gamut, light.color);
                }
                def
            })
            .collect();
        let storage = vk::BUFFER_STORAGE;
        let groups = sort_groups(capacity);
        let b = Buffers {
            state: g.buffer("particles.state", capacity as u64 * STATE_BYTES, storage, Class::State),
            keys: g.buffer("particles.keys", capacity as u64 * 12, storage, Class::Transient),
            keys_tmp: g.buffer("particles.keys.sort", capacity as u64 * 4, storage, Class::Transient),
            histograms: g.buffer(
                "particles.sort.histograms",
                groups as u64 * SORT_BINS * 4,
                storage,
                Class::Transient,
            ),
            indirect: g.buffer(
                "particles.indirect",
                INDIRECT_BYTES,
                storage | vk::BUFFER_INDIRECT | vk::BUFFER_TRANSFER_DST | vk::BUFFER_TRANSFER_SRC,
                Class::Transient,
            ),
            spawns: g.buffer(
                "particles.spawns",
                (MAX_BURSTS * size_of::<SpawnRecord>()) as u64,
                storage,
                Class::Upload,
            ),
            frame: g.buffer(
                "particles.frame",
                size_of::<FrameUbo>() as u64,
                vk::BUFFER_UNIFORM,
                Class::Upload,
            ),
            table: g.buffer(
                "particles.handles",
                4 * crate::program::TABLE_WORDS as u64,
                vk::BUFFER_UNIFORM,
                Class::Upload,
            ),
        };
        let puff = g.texels("particles.puff", R8_UNORM, PUFF as u32, PUFF as u32, 0, &puff_texels());
        let depth_sampler = g.sampler(&Sampler {
            mag: tvk::FILTER_NEAREST,
            min: tvk::FILTER_NEAREST,
            mipmap: tvk::MIPMAP_NEAREST,
            address: [tvk::ADDRESS_CLAMP_TO_EDGE; 3],
            compare: None,
            anisotropy: 0.0,
            min_lod: 0.0,
            max_lod: 0.0,
            border: tvk::BORDER_FLOAT_TRANSPARENT_BLACK,
        });
        let puff_sampler = g.sampler(&Sampler {
            mag: tvk::FILTER_LINEAR,
            min: tvk::FILTER_LINEAR,
            mipmap: tvk::MIPMAP_LINEAR,
            address: [tvk::ADDRESS_CLAMP_TO_EDGE; 3],
            compare: None,
            anisotropy: 0.0,
            min_lod: 0.0,
            max_lod: 1000.0,
            border: tvk::BORDER_FLOAT_TRANSPARENT_BLACK,
        });
        let compute = |g: &mut Graph<M>, name: &'static str, code: &'static [u8]| {
            g.pipeline(&Pipeline::Compute {
                name,
                code,
                flags: 0,
                spec: Vec::new(),
            })
        };
        let caster = g.pipeline(&Pipeline::Graphics {
            name: "particle shadows",
            vertex: spirv!("particles_shadow.vert"),
            fragment: spirv!("particles_shadow.frag"),
            topology: tvk::TOPOLOGY_TRIANGLE_STRIP,
            polygon: tvk::POLYGON_FILL,
            cull: tvk::CULL_NONE,
            depth: None,
            colors: vec![ColorTarget::new(
                vk::FORMAT_R16G16B16A16_SFLOAT,
                ae_render_sdk::scene::Blend::AdditiveMaxAlpha,
            )],
            flags: 0,
            extra: Extra::default(),
        });
        // The water split: the sorted blends only (master's
        // `prepare_water_split`).
        let split = (split && blend.needs_sort()).then(|| {
            [
                compute(g, "particles spawn water", spirv!("particles_spawn_water.comp")),
                compute(g, "particles sim water", spirv!("particles_sim_water.comp")),
                compute(g, "particles water partition", spirv!("particles_water_partition.comp")),
                g.pipeline(&Pipeline::Graphics {
                    name: "particles underwater",
                    vertex: spirv!("particles_underwater.vert"),
                    fragment: spirv!("particles_underwater.frag"),
                    topology: tvk::TOPOLOGY_TRIANGLE_LIST,
                    polygon: tvk::POLYGON_FILL,
                    cull: tvk::CULL_NONE,
                    depth: None,
                    colors: vec![ColorTarget::new(
                        SCENE_FORMAT,
                        ae_render_sdk::scene::Blend::PremultipliedRgb,
                    )],
                    flags: 0,
                    extra: Extra::default(),
                }),
            ]
        });
        let p = Pipelines {
            spawn: compute(g, "particles spawn", spirv!("particles_spawn.comp")),
            clear: compute(g, "particles clear", spirv!("particles_clear.comp")),
            sim: compute(g, "particles sim", spirv!("particles_sim.comp")),
            histogram: compute(g, "particles sort histogram", spirv!("particles_sort_histogram.comp")),
            scatter: compute(g, "particles sort scatter", spirv!("particles_sort_scatter.comp")),
            caster,
            split,
        };
        let (w, h) = (env.width, env.height);
        let half_extent = (w.div_ceil(2).max(1), h.div_ceil(2).max(1));
        let half = (downscale > 1).then(|| {
            let attach = vk::USAGE_COLOR_ATTACHMENT | vk::USAGE_SAMPLED;
            let image = |g: &mut Graph<M>, name: &str, format: u32, usage: u32| {
                g.image(
                    name,
                    ImageSpec::color_2d(format, half_extent.0, half_extent.1, usage),
                    Class::Transient,
                )
            };
            let color = image(g, "particles.half.color", HALF_COLOR, attach);
            let glow = image(g, "particles.half.glow", GLOW_FORMAT, attach | vk::USAGE_TRANSFER_DST);
            let depth = image(g, "particles.half.depth", HALF_DEPTH, attach);
            let images = match blend {
                Blend::Moments => MOMENT_FORMATS
                    .iter()
                    .zip([
                        "particles.moments.b0",
                        "particles.moments",
                        "particles.media",
                        "particles.emissive",
                    ])
                    .map(|(&f, n)| image(g, n, f, attach))
                    .collect(),
                Blend::Slices => SLICE_FORMATS
                    .iter()
                    .zip([
                        "particles.slices.range",
                        "particles.slice.0",
                        "particles.slice.1",
                        "particles.slice.2",
                        "particles.slice.3",
                    ])
                    .map(|(&f, n)| image(g, n, f, attach))
                    .collect(),
                _ => Vec::new(),
            };
            let scratch = storage | vk::BUFFER_TRANSFER_DST;
            let pixels = half_extent.0 as u64 * half_extent.1 as u64;
            let buffers = match blend {
                Blend::Reference | Blend::Volume => vec![
                    g.buffer("particles.lists.counts", pixels * 4, scratch, Class::Transient),
                    g.buffer(
                        "particles.lists.fragments",
                        pixels * REFERENCE_LAYERS * 16,
                        scratch,
                        Class::Transient,
                    ),
                ],
                Blend::Froxels => {
                    let columns = froxel_grid(half_extent);
                    let froxels = columns.0 as u64 * columns.1 as u64 * (FROXEL_SLICES as u64 + 1);
                    vec![
                        g.buffer(
                            "particles.froxels.dispatch",
                            16,
                            scratch | vk::BUFFER_INDIRECT,
                            Class::Transient,
                        ),
                        g.buffer("particles.froxels", froxels * 16, scratch, Class::Transient),
                        g.buffer(
                            "particles.froxels.puffs",
                            capacity as u64 * 48,
                            scratch,
                            Class::Transient,
                        ),
                    ]
                }
                _ => Vec::new(),
            };
            Half {
                extent: half_extent,
                color,
                glow,
                depth,
                images,
                buffers,
            }
        });
        let packets = (blend == Blend::Packets).then(|| {
            let extent = if downscale > 1 { half_extent } else { (w, h) };
            let usage = vk::USAGE_STORAGE | vk::USAGE_SAMPLED;
            let image = |g: &mut Graph<M>, name: &str| {
                g.image(
                    name,
                    ImageSpec::color_2d(HALF_COLOR, extent.0, extent.1, usage),
                    Class::Transient,
                )
            };
            let (bin_size, bins_x, summary_words, mask_words) = packet_bin_layout(extent, capacity);
            let bins = bins_x as u64 * extent.1.div_ceil(bin_size) as u64;
            let scratch = storage | vk::BUFFER_TRANSFER_DST;
            PacketTargets {
                extent,
                color: image(g, "particles.packets.color"),
                glow: image(g, "particles.packets.glow"),
                masks: g.buffer(
                    "particles.packets.masks",
                    bins * (summary_words + mask_words) as u64 * 4,
                    scratch,
                    Class::Transient,
                ),
                puffs: g.buffer(
                    "particles.packets.puffs",
                    capacity as u64 * 48,
                    scratch,
                    Class::Transient,
                ),
                words: [extent.0, extent.1, bin_size, bins_x, summary_words, mask_words],
                checkerboard: downscale == 1 && env.setting_or("particles.checkerboard", 1u8) != 0,
            }
        });
        Self {
            blend,
            downscale,
            capacity,
            effects,
            b,
            p,
            puff,
            depth_sampler,
            puff_sampler,
            samplers,
            ground,
            lights,
            targets,
            half,
            packets,
            pending: parse_bursts(env.setting("particles.bursts").unwrap_or_default()),
            head: 0,
            last_time: None,
            sim_time: 0.0,
            alive_until: f32::NEG_INFINITY,
            burst_lights: Vec::new(),
            frames: 0,
            active: false,
            clear: false,
            wipe: false,
            casting: false,
            spawned: (0, 0),
            push: Push::default(),
            ride: None,
            water_drawn: false,
        }
    }

    /// Keep the CPU side of the previous declaration's particles (a
    /// redeclare keeps the pool on the GPU, by name and size): the queue,
    /// the clocks, the ring's head, the bursts' lights. A pool of another
    /// size is made anew, and starts over.
    pub fn carry(&mut self, old: Particles) {
        if old.capacity != self.capacity {
            return;
        }
        self.pending = old.pending;
        self.head = old.head;
        self.last_time = old.last_time;
        self.sim_time = old.sim_time;
        self.alive_until = old.alive_until;
        self.burst_lights = old.burst_lights;
        self.frames = old.frames;
    }

    /// Drop every live particle and burst light, and the bursts not spawned
    /// yet, at the next update (a new observer: what it sees starts again).
    pub fn wipe(&mut self) {
        self.wipe = true;
        self.pending.clear();
    }

    /// Queue bursts for the next frame.
    pub fn emit(&mut self, bursts: &[Burst]) {
        self.pending.extend_from_slice(bursts);
    }

    /// `particles sim` (`waves`: the split samples the waves).
    pub fn declare_sim<M: 'static>(
        &self,
        g: &mut Graph<M>,
        waves: Option<ImageId>,
        get: impl Fn(&mut M) -> &Particles + Copy + 'static,
    ) {
        let cs = ShaderStage::Compute;
        let rw = Role::StorageBufferReadWrite(cs);
        let b = self.b;
        let mut pass = Pass::compute("particles sim")
            .access(b.state, rw)
            .discard(b.keys, Role::StorageBufferWrite(cs))
            .discard(b.indirect, Role::StorageBufferWrite(cs))
            .discard(b.keys_tmp, Role::StorageBufferWrite(cs))
            .discard(b.histograms, Role::StorageBufferWrite(cs))
            .read(b.spawns, cs)
            .uniform(b.frame, cs)
            .uniform(b.table, cs)
            .sampled(self.ground.heights, cs)
            .sampled(self.ground.shadows, cs);
        if let Some(waves) = waves {
            pass = pass.sampled(waves, cs);
        }
        g.add_pass(
            self.lights
                .reads(pass, cs)
                .executes(move |m: &mut M, r| get(m).record_sim(r)),
        );
    }

    /// `particle shadows`: the coloured shadows into `color` (cleared every
    /// frame).
    pub fn declare_shadows<M: 'static>(
        &self,
        g: &mut Graph<M>,
        color: ImageId,
        get: impl Fn(&mut M) -> &Particles + Copy + 'static,
    ) {
        let pass = self
            .b
            .draw_reads(Pass::raster("particle shadows").color_clear(color, [0.0; 4]));
        g.add_pass(pass.executes(move |m: &mut M, r| get(m).record_shadows(r)));
    }

    /// `particles underwater`: the split's particles below the surface,
    /// into the refraction (`refraction`), over the scene's `depth`.
    pub fn declare_underwater<M: 'static>(
        &self,
        g: &mut Graph<M>,
        refraction: ImageId,
        waves: ImageId,
        get: impl Fn(&mut M) -> &Particles + Copy + 'static,
    ) {
        if self.p.split.is_none() {
            return;
        }
        let fs = ShaderStage::Fragment;
        let pass = Pass::raster("particles underwater")
            .color(refraction, LoadOp::Load)
            .sampled(self.targets.depth, fs)
            .sampled(waves, ShaderStage::Graphics)
            .sampled(self.ground.heights, ShaderStage::Vertex);
        g.add_pass(
            self.b
                .draw_reads(pass)
                .executes(move |m: &mut M, r| get(m).record_underwater(r)),
        );
    }

    /// The draw by the blend, then the composite over the scene.
    pub fn declare_draw<M: 'static>(&self, g: &mut Graph<M>, get: impl Fn(&mut M) -> &Particles + Copy + 'static) {
        let (fs, cs) = (ShaderStage::Fragment, ShaderStage::Compute);
        let t = self.targets;
        let b = self.b;
        let shadows = self.ground.shadows;
        // Full resolution, sorted: straight into the scene.
        let Some(half) = self.half.clone() else {
            match self.packets {
                Some(pk) => {
                    self.declare_packets(g, pk, t.depth, get);
                    self.declare_composite(g, [pk.color, t.depth, t.depth, pk.glow], get);
                }
                None => {
                    let pipeline = self.particle_pipeline(
                        g,
                        "particles",
                        spirv!("particles_scene.frag"),
                        &[
                            (SCENE_FORMAT, ae_render_sdk::scene::Blend::Premultiplied),
                            (GLOW_FORMAT, ae_render_sdk::scene::Blend::Premultiplied),
                        ],
                    );
                    let pass = Pass::raster("particles")
                        .color(t.scene, LoadOp::Load)
                        .color(t.glow, LoadOp::Load)
                        .sampled(t.depth, fs)
                        .sampled(shadows, ShaderStage::Vertex);
                    g.add_pass(b.draw_reads(pass).executes(move |m: &mut M, r| {
                        let s = get(m);
                        if s.active {
                            let images = [r.sampled(t.depth), s.puff_index(r)];
                            s.draw_particles(r, pipeline, &images);
                        }
                    }));
                }
            }
            return;
        };
        // The clears the blend needs first: the lists' counts, the froxels,
        // the glow a blend without one leaves black.
        let sorted = self.blend.needs_sort();
        let mut clear = Pass::transfer("particles clear");
        let mut cleared: Vec<BufferId> = Vec::new();
        if self.blend.lists() || self.blend == Blend::Froxels {
            let at = if self.blend.lists() { 0 } else { 1 };
            cleared.push(half.buffers[at]);
            clear = clear.discard(half.buffers[at], Role::TransferDst);
        }
        if !sorted {
            clear = clear.discard(half.glow, Role::TransferDst);
        }
        if !cleared.is_empty() || !sorted {
            let glow = half.glow;
            g.add_pass(clear.executes(move |m: &mut M, r| {
                if !get(m).active {
                    return;
                }
                for &buffer in &cleared {
                    r.fill(buffer, 0, WHOLE_SIZE, 0);
                }
                if !sorted {
                    r.clear_image(glow, [0.0; 4]);
                }
            }));
        }
        // The scene's depth at half resolution.
        let depth_down = self.fullscreen_pipeline(
            g,
            "particles depth",
            spirv!("particles_depth_down.frag"),
            HALF_DEPTH,
            ae_render_sdk::scene::Blend::Off,
        );
        g.add_pass(
            Pass::raster("particles depth")
                .color(half.depth, LoadOp::DontCare)
                .sampled(t.depth, fs)
                .uniform(b.frame, ShaderStage::Graphics)
                .executes(move |m: &mut M, r| {
                    let s = get(m);
                    if s.active {
                        let images = [r.sampled(t.depth), s.puff_index(r)];
                        s.fullscreen(r, depth_down, &images);
                    }
                }),
        );
        let hd = half.depth;
        let premul = ae_render_sdk::scene::Blend::Premultiplied;
        let additive = ae_render_sdk::scene::Blend::Additive;
        let table = half_table_images(&half);
        match self.blend {
            Blend::Sorted => {
                let pipeline = self.particle_pipeline(
                    g,
                    "particles",
                    spirv!("particles_half.frag"),
                    &[(HALF_COLOR, premul), (GLOW_FORMAT, premul)],
                );
                let pass = Pass::raster("particles")
                    .color_clear(half.color, [0.0; 4])
                    .color_clear(half.glow, [0.0; 4])
                    .sampled(hd, fs)
                    .sampled(shadows, ShaderStage::Vertex);
                g.add_pass(b.draw_reads(pass).executes(move |m: &mut M, r| {
                    let s = get(m);
                    if s.active {
                        let images = table.resolve(r, s);
                        s.draw_particles(r, pipeline, &images);
                    }
                }));
            }
            Blend::Moments | Blend::Slices => {
                let i = &half.images;
                let (first, second, names, resolve) = if self.blend == Blend::Moments {
                    (
                        (
                            code(spirv!("particles_moments.frag")),
                            vec![(MOMENT_FORMATS[0], additive), (MOMENT_FORMATS[1], additive)],
                        ),
                        (
                            code(spirv!("particles_moments_shade.frag")),
                            vec![(MOMENT_FORMATS[2], additive), (MOMENT_FORMATS[3], additive)],
                        ),
                        [
                            "particles moments",
                            "particles moments shade",
                            "particles moments resolve",
                        ],
                        code(spirv!("particles_moments_resolve.frag")),
                    )
                } else {
                    (
                        (
                            code(spirv!("particles_slices_range.frag")),
                            vec![(SLICE_FORMATS[0], ae_render_sdk::scene::Blend::Max)],
                        ),
                        (
                            code(spirv!("particles_slices.frag")),
                            SLICE_FORMATS[1..].iter().map(|&f| (f, additive)).collect(),
                        ),
                        ["particles slices range", "particles slices", "particles slices resolve"],
                        code(spirv!("particles_slices_resolve.frag")),
                    )
                };
                let split = first.1.len();
                let (a, z) = i.split_at(split);
                let p0 = self.particle_pipeline(g, names[0], first.0, &first.1);
                let p1 = self.particle_pipeline(g, names[1], second.0, &second.1);
                let p2 = self.fullscreen_pipeline(g, names[2], resolve, HALF_COLOR, ae_render_sdk::scene::Blend::Off);
                // The indirect block is the draw's and the depth range's
                // (the fragment stage reads it): the sim's last barrier
                // makes its writes visible to both.
                let mut pass = Pass::raster(names[0]);
                for &image in a {
                    pass = pass.color_clear(image, [0.0; 4]);
                }
                let pass = b.draw_reads(pass.sampled(hd, fs).sampled(shadows, ShaderStage::Vertex));
                g.add_pass(pass.executes(move |m: &mut M, r| {
                    let s = get(m);
                    if s.active {
                        let images = table.resolve(r, s);
                        s.draw_particles(r, p0, &images);
                    }
                }));
                let mut pass = Pass::raster(names[1]);
                for &image in z {
                    pass = pass.color_clear(image, [0.0; 4]);
                }
                for &image in a {
                    pass = pass.sampled(image, fs);
                }
                let pass = b.draw_reads(pass.sampled(hd, fs).sampled(shadows, ShaderStage::Vertex));
                g.add_pass(pass.executes(move |m: &mut M, r| {
                    let s = get(m);
                    if s.active {
                        let images = table.resolve(r, s);
                        s.draw_particles(r, p1, &images);
                    }
                }));
                let mut pass = Pass::raster(names[2])
                    .color(half.color, LoadOp::DontCare)
                    .sampled(hd, fs);
                for &image in i {
                    pass = pass.sampled(image, fs);
                }
                let pass = pass
                    .uniform(b.frame, ShaderStage::Graphics)
                    .uniform(b.table, ShaderStage::Graphics);
                g.add_pass(pass.executes(move |m: &mut M, r| {
                    let s = get(m);
                    if s.active {
                        let images = table.resolve(r, s);
                        s.fullscreen(r, p2, &images);
                    }
                }));
            }
            Blend::Froxels => {
                let [bin, inject, integrate] = [
                    ("particles froxels bin", code(spirv!("particles_froxels_bin.comp"))),
                    (
                        "particles froxels inject",
                        code(spirv!("particles_froxels_inject.comp")),
                    ),
                    (
                        "particles froxels integrate",
                        code(spirv!("particles_froxels_integrate.comp")),
                    ),
                ]
                .map(|(name, code)| {
                    g.pipeline(&Pipeline::Compute {
                        name,
                        code,
                        flags: 0,
                        spec: Vec::new(),
                    })
                });
                let resolve = self.fullscreen_pipeline(
                    g,
                    "particles froxels resolve",
                    code(spirv!("particles_froxels_resolve.frag")),
                    HALF_COLOR,
                    ae_render_sdk::scene::Blend::Off,
                );
                let [dispatch, froxels, puffs] = [half.buffers[0], half.buffers[1], half.buffers[2]];
                let rw = Role::StorageBufferReadWrite(cs);
                let columns = froxel_grid(half.extent);
                let pass = Pass::compute("particles froxels")
                    .read(b.state, cs)
                    .read(b.keys, cs)
                    .read(b.indirect, cs)
                    .uniform(b.frame, cs)
                    .uniform(b.table, cs)
                    .discard(dispatch, rw)
                    .access(froxels, rw)
                    .discard(puffs, rw)
                    .sampled(hd, cs)
                    .sampled(shadows, cs);
                g.add_pass(pass.executes(move |m: &mut M, r| {
                    let s = get(m);
                    if !s.active {
                        return;
                    }
                    let images = table.resolve(r, s);
                    let mut push = s.push;
                    for (at, &index) in images.iter().enumerate() {
                        push.image(at, index);
                    }
                    r.bind(bin);
                    r.push(&push);
                    r.dispatch(s.capacity.div_ceil(64), 1, 1);
                    r.barrier(Barrier::compute_to_indirect());
                    r.bind(inject);
                    r.push(&push);
                    r.dispatch_indirect(dispatch, 0);
                    r.barrier(Barrier::compute());
                    r.bind(integrate);
                    r.push(&push);
                    r.dispatch(columns.0.div_ceil(8), columns.1.div_ceil(8), 1);
                }));
                let pass = Pass::raster("particles froxels resolve")
                    .color(half.color, LoadOp::DontCare)
                    .sampled(hd, fs)
                    .read(froxels, fs)
                    .read(b.indirect, fs)
                    .uniform(b.frame, ShaderStage::Graphics)
                    .uniform(b.table, ShaderStage::Graphics);
                g.add_pass(pass.executes(move |m: &mut M, r| {
                    let s = get(m);
                    if s.active {
                        let images = table.resolve(r, s);
                        s.fullscreen(r, resolve, &images);
                    }
                }));
            }
            Blend::Reference | Blend::Volume => {
                let (list, resolve, names) = if self.blend == Blend::Reference {
                    (
                        code(spirv!("particles_reference.frag")),
                        code(spirv!("particles_reference_resolve.frag")),
                        ["particles lists", "particles lists resolve"],
                    )
                } else {
                    (
                        code(spirv!("particles_volume.frag")),
                        code(spirv!("particles_volume_resolve.frag")),
                        ["particles volume", "particles volume resolve"],
                    )
                };
                let p0 = self.particle_pipeline(g, names[0], list, &[]);
                let p1 = self.fullscreen_pipeline(g, names[1], resolve, HALF_COLOR, ae_render_sdk::scene::Blend::Off);
                let [counts, fragments] = [half.buffers[0], half.buffers[1]];
                // No attachments: the pass takes its area from the half
                // depth it samples (declared first).
                let pass = Pass::raster(names[0])
                    .sampled(hd, fs)
                    .sampled(shadows, ShaderStage::Vertex)
                    .read_write(counts, fs)
                    .discard(fragments, Role::StorageBufferWrite(fs));
                g.add_pass(b.draw_reads(pass).executes(move |m: &mut M, r| {
                    let s = get(m);
                    if s.active {
                        let images = table.resolve(r, s);
                        s.draw_particles(r, p0, &images);
                    }
                }));
                let pass = Pass::raster(names[1])
                    .color(half.color, LoadOp::DontCare)
                    .sampled(hd, fs)
                    .read(counts, fs)
                    .read(fragments, fs)
                    .uniform(b.frame, ShaderStage::Graphics)
                    .uniform(b.table, ShaderStage::Graphics);
                g.add_pass(pass.executes(move |m: &mut M, r| {
                    let s = get(m);
                    if s.active {
                        let images = table.resolve(r, s);
                        s.fullscreen(r, p1, &images);
                    }
                }));
            }
            Blend::Packets => {
                let pk = self.packets.expect("packet targets");
                self.declare_packets(g, pk, hd, get);
                self.declare_composite(g, [pk.color, hd, t.depth, pk.glow], get);
                return;
            }
        }
        self.declare_composite(g, [half.color, hd, t.depth, half.glow], get);
    }

    /// The packets' bins and blend, by compute, into their targets
    /// (`depth`: the depth they test against, at their resolution).
    fn declare_packets<M: 'static>(
        &self,
        g: &mut Graph<M>,
        pk: PacketTargets,
        depth: ImageId,
        get: impl Fn(&mut M) -> &Particles + Copy + 'static,
    ) {
        let cs = ShaderStage::Compute;
        let bin = g.pipeline(&Pipeline::Compute {
            name: "particles bins",
            code: code(spirv!("particles_bins.comp")),
            flags: 0,
            spec: Vec::new(),
        });
        let blend = g.pipeline(&Pipeline::Compute {
            name: "particles packets",
            code: if pk.checkerboard {
                code(spirv!("particles_packets_checker.comp"))
            } else {
                code(spirv!("particles_packets.comp"))
            },
            flags: PIPELINE_SUBGROUP_32,
            spec: Vec::new(),
        });
        let b = self.b;
        let rw = Role::StorageBufferReadWrite(cs);
        let pass = Pass::compute("particles packets")
            .read(b.state, cs)
            .read(b.keys, cs)
            .read(b.indirect, cs)
            .uniform(b.frame, cs)
            .uniform(b.table, cs)
            .discard(pk.masks, rw)
            .discard(pk.puffs, rw)
            .discard(pk.color, Role::StorageImageWrite(cs))
            .discard(pk.glow, Role::StorageImageWrite(cs))
            .sampled(depth, cs)
            .sampled(self.ground.shadows, cs);
        g.add_pass(pass.executes(move |m: &mut M, r| {
            let s = get(m);
            if !s.active {
                return;
            }
            r.fill(pk.masks, 0, WHOLE_SIZE, 0);
            r.barrier(Barrier::transfer_to_compute());
            let mut push = s.push;
            push.image(0, r.sampled(depth)).image(1, s.puff_index(r));
            push.words = [pk.words[0], pk.words[1], pk.words[2], pk.words[3]];
            push.words2[0] = pk.words[4];
            push.words2[1] = pk.words[5];
            r.bind(bin);
            r.push(&push);
            r.dispatch(s.capacity.div_ceil(64), 1, 1);
            r.barrier(Barrier::compute());
            r.bind(blend);
            r.push(&push);
            r.dispatch(pk.extent.0.div_ceil(16), pk.extent.1.div_ceil(16), 1);
        }));
    }

    /// The composite over the scene and its glow: `images` are the
    /// colour, its depth, the scene's depth and the glow.
    fn declare_composite<M: 'static>(
        &self,
        g: &mut Graph<M>,
        images: [ImageId; 4],
        get: impl Fn(&mut M) -> &Particles + Copy + 'static,
    ) {
        let premul = ae_render_sdk::scene::Blend::Premultiplied;
        let fragment = match (self.blend, self.downscale) {
            (Blend::Packets, 1) => code(spirv!("particles_packets_scene.frag")),
            (Blend::Packets, _) => code(spirv!("particles_packets_composite.frag")),
            _ => code(spirv!("particles_composite.frag")),
        };
        let pipeline = g.pipeline(&Pipeline::Graphics {
            name: "particles composite",
            vertex: code(spirv!("fullscreen.vert")),
            fragment,
            topology: tvk::TOPOLOGY_TRIANGLE_LIST,
            polygon: tvk::POLYGON_FILL,
            cull: tvk::CULL_NONE,
            depth: None,
            colors: vec![
                ColorTarget::new(SCENE_FORMAT, premul),
                ColorTarget::new(GLOW_FORMAT, premul),
            ],
            flags: 0,
            extra: Extra::default(),
        });
        let t = self.targets;
        let fs = ShaderStage::Fragment;
        let mut pass = Pass::raster("particles composite")
            .color(t.scene, LoadOp::Load)
            .color(t.glow, LoadOp::Load)
            .uniform(self.b.frame, ShaderStage::Graphics)
            .uniform(self.b.table, ShaderStage::Graphics);
        let mut seen: Vec<ImageId> = Vec::new();
        for image in images {
            if !seen.contains(&image) {
                pass = pass.sampled(image, fs);
                seen.push(image);
            }
        }
        g.add_pass(pass.executes(move |m: &mut M, r| {
            let s = get(m);
            if s.active {
                let indices = images.map(|i| r.sampled(i));
                s.fullscreen(r, pipeline, &indices);
            }
        }));
    }

    fn particle_pipeline<M>(
        &self,
        g: &mut Graph<M>,
        name: &'static str,
        fragment: &'static [u8],
        colors: &[(u32, ae_render_sdk::scene::Blend)],
    ) -> PipelineId {
        g.pipeline(&Pipeline::Graphics {
            name,
            vertex: spirv!("particles.vert"),
            fragment,
            topology: tvk::TOPOLOGY_TRIANGLE_LIST,
            polygon: tvk::POLYGON_FILL,
            cull: tvk::CULL_NONE,
            depth: None,
            colors: colors.iter().map(|&(f, b)| ColorTarget::new(f, b)).collect(),
            flags: 0,
            extra: Extra::default(),
        })
    }

    fn fullscreen_pipeline<M>(
        &self,
        g: &mut Graph<M>,
        name: &'static str,
        fragment: &'static [u8],
        format: u32,
        blend: ae_render_sdk::scene::Blend,
    ) -> PipelineId {
        g.pipeline(&Pipeline::Graphics {
            name,
            vertex: spirv!("fullscreen.vert"),
            fragment,
            topology: tvk::TOPOLOGY_TRIANGLE_LIST,
            polygon: tvk::POLYGON_FILL,
            cull: tvk::CULL_NONE,
            depth: None,
            colors: vec![ColorTarget::new(format, blend)],
            flags: 0,
            extra: Extra::default(),
        })
    }

    fn puff_index(&self, ix: &Indices<'_>) -> u32 {
        ix.asset(self.puff)[0]
    }

    fn with_images(&self, images: &[u32]) -> Push {
        let mut push = self.push;
        for (at, &index) in images.iter().enumerate() {
            push.image(at, index);
        }
        push
    }

    fn draw_particles(&self, r: &mut Recorder<'_>, pipeline: PipelineId, images: &[u32]) {
        r.bind(pipeline);
        r.push(&self.with_images(images));
        r.draw_indirect(self.b.indirect, 0, 1, 16);
    }

    fn fullscreen(&self, r: &mut Recorder<'_>, pipeline: PipelineId, images: &[u32]) {
        r.bind(pipeline);
        r.push(&self.with_images(images));
        r.draw(3, 1);
    }

    /// Master's `write_frame`: this frame's spawns, its frame block, the
    /// bursts' lights (into `lights`).
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        c: &Config,
        f: &FrameData,
        ix: &Indices<'_>,
        tinted: Option<CascadeUniforms>,
        lights: &mut Vec<Light>,
        up: &mut Uploads,
    ) {
        let time = f.lod[1];
        let dt = self.last_time.map_or(0.0, |last| (time - last).clamp(0.0, 0.1));
        self.last_time = Some(time);
        self.sim_time += dt;
        // A pool made again (its state zeroed) after the first frame: start
        // over (master cleared it when its feed was cleared).
        self.clear = (f.flags & FRAME_STATE_FRESH != 0 && self.frames > 0) || std::mem::take(&mut self.wipe);
        self.frames += 1;
        if self.clear {
            self.burst_lights.clear();
            self.alive_until = f32::NEG_INFINITY;
            self.head = 0;
        }
        let n = self.pending.len().min(MAX_BURSTS);
        let bursts: Vec<Burst> = self.pending.drain(..n).collect();
        let mut records = Vec::with_capacity(bursts.len());
        let mut total = 0u32;
        for b in &bursts {
            let Some(def) = self.effects.get(b.effect as usize) else {
                continue;
            };
            let count = b.count.min(self.capacity - total);
            if count == 0 {
                continue;
            }
            if def.light.is_some() {
                self.burst_lights.push((*b, self.sim_time - b.age));
            }
            records.push(SpawnRecord {
                pos: [b.pos[0], b.pos[1], b.pos[2], b.scale],
                info: [b.effect | (b.ground as u32) << 16, count, total, b.seed],
                age: [b.age, 0.0, 0.0, 0.0],
            });
            total += count;
            self.alive_until = self.alive_until.max(self.sim_time + def.max_life() - b.age);
        }
        let head = self.head;
        self.head = (self.head + total) % self.capacity;
        if !records.is_empty() {
            up.write(self.b.spawns, 0, slice_bytes(&records));
        }
        self.spawned = (records.len() as u32, total);
        self.active = self.clear || total > 0 || self.sim_time <= self.alive_until + 0.2;
        let g = &c.ground;
        let mut effects = [[[0.0; 4]; 6]; MAX_EFFECTS];
        for (slot, def) in effects.iter_mut().zip(&self.effects) {
            *slot = def.words();
        }
        let view = mat(&f.view);
        let axes = [view.row(0).truncate(), view.row(1).truncate(), -view.row(2).truncate()];
        let sky = crate::lighting::sky_radiance(c.working);
        let fog = if f.flags & debug::FOG != 0 {
            1.0 / (g.cells.0.max(g.cells.1) as f32 * g.cell_size * 1.2)
        } else {
            0.0
        };
        let ubo = FrameUbo {
            view_proj: f.view_proj,
            cam_pos: [f.eye[0], f.eye[1], f.eye[2], f.clip[0]],
            right: axes[0].extend(0.0).to_array(),
            up: axes[1].extend(0.0).to_array(),
            forward: axes[2].extend(0.0).to_array(),
            frustum: frustum_planes(mat(&f.view_proj)),
            step: [
                dt,
                self.sim_time,
                1.0 / f.width.max(1) as f32,
                1.0 / f.height.max(1) as f32,
            ],
            pool: [self.capacity, records.len() as u32, total, head],
            flags: [
                (f.flags & debug::SHADOWS != 0 && g.shadows) as u32,
                matches!(self.blend, Blend::Moments | Blend::Froxels) as u32,
                tinted.is_some() as u32,
                (self.downscale == 1) as u32,
            ],
            map: [
                g.cell_size,
                1.0 / (g.cells.0 + 1) as f32,
                1.0 / (g.cells.1 + 1) as f32,
                0.0,
            ],
            height: [
                g.height_scale,
                g.height_offset,
                g.water_level.unwrap_or(0.0),
                g.water_level.is_some() as u32 as f32,
            ],
            sun: sun_direction().extend(0.0).to_array(),
            fog: [sky[0], sky[1], sky[2], fog],
            shadow: tinted.unwrap_or_default(),
            effects,
            photometry: c.photometry(),
        };
        self.casting = tinted.is_some();
        up.write(self.b.frame, 0, bytes_of(&ubo));
        // The table: the frame, the pool, the scratch of the blend, the
        // packets' targets, the lights.
        let none = ae_render_sdk::abi::table::NO_INDEX;
        let mut table = [none; crate::program::TABLE_WORDS];
        let b = self.b;
        table[..7].copy_from_slice(&[
            ix.uniform(b.frame),
            ix.storage_buffer(b.state),
            ix.storage_buffer(b.keys),
            ix.storage_buffer(b.indirect),
            ix.storage_buffer(b.spawns),
            ix.storage_buffer(b.keys_tmp),
            ix.storage_buffer(b.histograms),
        ]);
        if let Some(h) = &self.half {
            for (k, &buffer) in h.buffers.iter().enumerate() {
                table[7 + k] = ix.storage_buffer(buffer);
            }
        }
        if let Some(pk) = &self.packets {
            table[10] = ix.storage_buffer(pk.masks);
            table[11] = ix.storage_buffer(pk.puffs);
            table[12] = ix.storage_image(pk.color);
            table[13] = ix.storage_image(pk.glow);
        }
        table[TABLE_LIGHTS..TABLE_LIGHTS + 3].copy_from_slice(&self.lights.handles(ix));
        up.write_pod(b.table, 0, &table);
        let mut push = Push::default();
        push.image(7, ix.sampled(self.ground.shadows))
            .image(8, ix.sampled(self.ground.heights))
            .image(9, self.puff_index(ix));
        push.sampler(0, ix.sampler(self.depth_sampler))
            .sampler(1, ix.sampler(self.puff_sampler))
            .sampler(2, self.samplers.index(ix, 1));
        push.table(ix.uniform(b.table));
        self.push = push;
        self.burst_lights_into(c, lights);
    }

    /// The bursts' lights that still last (master's `lights`).
    fn burst_lights_into(&mut self, c: &Config, out: &mut Vec<Light>) {
        let now = self.sim_time;
        let effects = &self.effects;
        self.burst_lights.retain(|(b, born)| {
            effects
                .get(b.effect as usize)
                .and_then(|d| d.light)
                .is_some_and(|l| now - born < l.life * b.scale.max(0.25).sqrt())
        });
        let _ = c;
        for (b, born) in &self.burst_lights {
            let Some(l) = self.effects[b.effect as usize].light else {
                continue;
            };
            let scale = b.scale.max(1e-3);
            let life = l.life * scale.max(0.25).sqrt();
            let t = ((now - born) / life).clamp(0.0, 1.0);
            let mut fade = (1.0 - t) * (1.0 - t);
            if l.flicker > 0.0 {
                let phase = (b.seed % 1024) as f32 * 0.0061;
                let wave = 0.5 + 0.25 * ((now * 23.0 + phase * 7.0).sin() + (now * 37.0 + phase * 13.0).sin());
                fade *= 1.0 - l.flicker * wave;
            }
            let mut pos = Vec3::from(b.pos);
            pos.y += l.height * scale;
            let light = Light::point_raw(pos, l.color, l.intensity * fade, l.range * scale, l.size * scale);
            // On the ground: the height, or the water's level when higher,
            // added on the GPU.
            out.push(if b.ground { light.on_ground(true) } else { light });
        }
    }

    fn record_sim(&self, r: &mut Recorder<'_>) {
        if !self.active {
            return;
        }
        let split = self.p.split.filter(|_| self.water_drawn).zip(self.ride);
        let mut sim_push = self.push;
        if let Some((_, (patch, waves))) = split {
            patch.push(&mut sim_push);
            sim_push.image(14, waves);
        }
        let (_, total) = self.spawned;
        let run = |r: &mut Recorder<'_>, pipeline: PipelineId, push: &Push, groups: u32| {
            r.bind(pipeline);
            r.push(push);
            r.dispatch(groups, 1, 1);
            r.barrier(Barrier::compute());
        };
        if self.clear {
            run(r, self.p.clear, &sim_push, self.capacity.div_ceil(64));
        }
        let (spawn, sim) = match split {
            Some((s, _)) => (s[0], s[1]),
            None => (self.p.spawn, self.p.sim),
        };
        run(r, spawn, &sim_push, total.div_ceil(64).max(1));
        run(r, sim, &sim_push, self.capacity.div_ceil(64));
        if self.blend.needs_sort() {
            let groups = sort_groups(self.capacity);
            for pass in 0..4u32 {
                let mut push = self.push;
                push.words[0] = pass * 8;
                push.words[1] = pass & 1;
                run(r, self.p.histogram, &push, groups);
                run(r, self.p.scatter, &push, groups);
            }
            if let Some((s, _)) = split {
                for phase in 0..3u32 {
                    let mut push = self.push;
                    push.words[0] = phase;
                    run(r, s[2], &push, if phase == 2 { 1 } else { self.capacity.div_ceil(64) });
                }
            }
        }
        // The indirect block is the draws' arguments and, in the fragment
        // stage, the depth range the moments and froxels read.
        r.barrier(Barrier {
            src_stages: Barrier::COMPUTE,
            src_access: Barrier::SHADER_WRITE,
            dst_stages: Barrier::COMPUTE | Barrier::DRAW_INDIRECT | Barrier::VERTEX | Barrier::FRAGMENT,
            dst_access: Barrier::SHADER_READ | Barrier::INDIRECT_READ,
        });
    }

    fn record_shadows(&self, r: &mut Recorder<'_>) {
        if !self.active || !self.casting || self.clear {
            return;
        }
        let side = crate::shadows::COLOR_HEIGHT;
        r.bind(self.p.caster);
        for k in 0..crate::shadows::CASCADES as u32 {
            r.viewport((k * side) as f32, 0.0, side as f32, side as f32);
            r.scissor((k * side) as i32, 0, side, side);
            let mut push = self.push;
            push.words[0] = k;
            r.push(&push);
            r.draw_indirect(self.b.indirect, CASTER_DRAW, 1, 16);
        }
    }

    fn record_underwater(&self, r: &mut Recorder<'_>) {
        let (Some(split), Some((patch, waves))) = (self.p.split, self.ride) else {
            return;
        };
        if !self.active || !self.water_drawn {
            return;
        }
        let mut push = self.push;
        patch.push(&mut push);
        push.image(0, r.sampled(self.targets.depth))
            .image(1, self.puff_index(r))
            .image(14, waves);
        r.bind(split[3]);
        r.push(&push);
        r.draw_indirect(self.b.indirect, UNDERWATER_DRAW, 1, 16);
    }
}

/// Master's `half_table`: the half depth, the puff, the blend's images
/// (resolved to indices each frame).
#[derive(Clone, Copy)]
struct HalfTable {
    depth: ImageId,
    images: [Option<ImageId>; 5],
}

fn half_table_images(half: &Half) -> HalfTable {
    let mut images = [None; 5];
    for (slot, &image) in images.iter_mut().zip(&half.images) {
        *slot = Some(image);
    }
    HalfTable {
        depth: half.depth,
        images,
    }
}

impl HalfTable {
    fn resolve(&self, ix: &Indices<'_>, s: &Particles) -> [u32; 7] {
        let none = ae_render_sdk::abi::table::NO_INDEX;
        let mut out = [none; 7];
        out[0] = ix.sampled(self.depth);
        out[1] = s.puff_index(ix);
        for (k, image) in self.images.iter().enumerate() {
            if let Some(image) = image {
                out[2 + k] = ix.sampled(*image);
            }
        }
        out
    }
}
