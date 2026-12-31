//! Particles (master's `particles.rs`): bursts of an effect spawned into a
//! pool kept from frame to frame, simulated, sorted back to front and drawn
//! over the scene, sorted or tile-binned (the packets).
//!
//! The bursts are the module's own. Master's came from the engine's effect
//! gatherers (deaths, shells, the X key), which are gone with the move: the
//! missing-data list in `docs/GAME_RENDERING_NOTES.md`. Until a decision on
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
//! * `particles ...`: the draw by `particles.blend` (`packets` by default,
//!   or `sorted`; sorted where the device cannot pin 32-lane subgroups) at
//!   full resolution (`particles.full=0`: half), then the composite over
//!   the scene. At full resolution, merged effects use adaptive 2x2
//!   sampling. Without capture the default is a checkerboard. Override
//!   with `particles.quad=0|1` or trace all (`particles.checkerboard=0`).
//!
//! A burst's light (its effect's `light`) is a point light in the frame's
//! list while it lasts; on the ground it is lifted on the GPU.

use crate::effects::{EffectDef, KIND_VEC4S, MOST_KINDS};
use crate::frame::{CascadeUniforms, frustum_planes, mat, sun_direction};
use crate::lights::{Light, LightBuffers};
use crate::program::{bytes_of, slice_bytes};
use crate::seen::{MOST_LIGHTS, Seen, add_up};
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
/// The bytes of a kind in the GPU's table ([`EffectDef::words`]).
const KIND_BYTES: usize = size_of::<[[f32; 4]; KIND_VEC4S]>();
pub const MAX_BURSTS: usize = 1024;
const STATE_BYTES: u64 = 48;
const SORT_BLOCKS: u32 = 4;
const SORT_WORKGROUP: u32 = 256;
const SORT_BINS: u64 = 256;
/// The indirect block: the draw, four unused words, the casters' draw, the
/// split's below-water draw (`particles_common.glsl`).
const INDIRECT_BYTES: u64 = 64;
const CASTER_DRAW: u64 = 32;
const UNDERWATER_DRAW: u64 = 48;
const PUFF: usize = 128;
const R8_UNORM: u32 = 9;
/// The most bytes of the packets' bins (8 KiB each), for bins under 64 pixels
/// and from 64 on: 64 up to 3840x2160. Smaller ones cost more to clear and
/// fill than they save where the smoke is thick.
const PACKET_MASK_BUDGET: [u64; 2] = [8 << 20, 20 << 20];
const HALF_COLOR: u32 = vk::FORMAT_R16G16B16A16_SFLOAT;
const HALF_DEPTH: u32 = vk::FORMAT_R32_SFLOAT;
/// The handle table's words (`particles_common.glsl`, `AE_LIGHT_BASE`).
const TABLE_LIGHTS: usize = 14;

/// How the particles are blended (master's `ParticleBlend`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Blend {
    /// Sorted back to front, premultiplied over.
    Sorted,
    /// Sorted, blended per tile by compute (32-lane subgroups).
    Packets,
}

impl Blend {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "sorted" => Self::Sorted,
            "packets" => Self::Packets,
            _ => return None,
        })
    }
}

/// `count` particles of `effect` (a particle kind) at `pos` (on the
/// ground: `pos.y` above it), `age` seconds old as they spawn (an effect
/// started late: they start where they would be by then).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Burst {
    pub pos: [f32; 3],
    pub ground: bool,
    /// On the ground: where (x, z) the ground `pos.y` is above is taken
    /// (an effect on a unit: the unit's ground point); `None`: under
    /// `pos`.
    pub ground_at: Option<[f32; 2]>,
    pub effect: u32,
    pub count: u32,
    pub scale: f32,
    pub seed: u32,
    pub age: f32,
    pub toward: Toward,
    /// What all of them have on top of their own velocity, metres a second:
    /// that of the aircraft they come off.
    pub vel: [f32; 3],
}

/// What a burst's particles fly toward: a unit vector, and within which cone
/// about it (degrees off it, the least and the most). `None`: every way, drawn
/// there by their kind's `up`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Toward {
    pub way: [f32; 3],
    pub cone: Option<[f32; 2]>,
}

impl Default for Toward {
    /// Up, loosely.
    fn default() -> Self {
        Self {
            way: [0.0, 1.0, 0.0],
            cone: None,
        }
    }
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
                ground_at: None,
                effect: u(4)?,
                count: u(5)?,
                scale: f(6)?,
                seed: u(7)?,
                age: 0.0,
                toward: Toward::default(),
                vel: [0.0; 3],
            })
        })
        .collect()
}

/// A catalogue from the settings (`particles.effects=...;...`), each effect
/// its gamut (0 BT.709, 1 P3, 2 BT.2020), colours at start and end (4
/// each), size, life, speed (2 each), up, spread, gravity, drag, emissive
/// (0, 1), emission (2), cover, fade-in, and optionally its light: colour
/// (3), intensity, range, size, height, life, flicker; or, of what a burst throws
/// (`flames_thrown`), its `flames`, `flame_size` and `flame_fine`.
fn parse_effects(text: &str) -> Vec<EffectDef> {
    use crate::colorspace::Gamut;
    use crate::effects::EffectLight;
    text.split(';')
        .filter_map(|e| {
            let v: Vec<f32> = e.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            if ![24, 27, 33].contains(&v.len()) {
                return None;
            }
            let thrown = v.len() == 27;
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
                shape: Default::default(),
                picture: 0,
                versions: 1,
                facing: Default::default(),
                spin: [0.0; 2],
                size_vary: None,
                bright_vary: None,
                heat: 0.0,
                wear: 0.0,
                relief: 0.0,
                flames: if thrown { v[24] } else { 0.0 },
                flame_size: if thrown { v[25] } else { 0.4 },
                flame_rise: 0.0,
                flame_fine: if thrown { v[26] } else { 0.0 },
                flames_stay: false,
                flames_thrown: thrown,
                curves: Default::default(),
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
        if bins * (summary_words + mask_words) as u64 * 4 <= PACKET_MASK_BUDGET[usize::from(bin_size >= 64)] {
            break;
        }
        bin_size *= 2;
    }
    (bin_size, extent.0.div_ceil(bin_size), summary_words, mask_words)
}

/// The kinds as the GPU's table has them: their colours in the scene's
/// working space.
fn working_kinds(kinds: &[EffectDef], working: crate::colorspace::WorkingSpace) -> Vec<EffectDef> {
    kinds
        .iter()
        .take(MOST_KINDS)
        .map(|def| {
            let colour = |c4: [f32; 4]| {
                let w = working.from_gamut(def.gamut, [c4[0], c4[1], c4[2]]);
                [w[0], w[1], w[2], c4[3]]
            };
            let mut def = *def;
            def.color_start = colour(def.color_start);
            def.color_end = colour(def.color_end);
            if let Some(light) = &mut def.light {
                light.color = working.unit_tint_from(def.gamut, light.color);
            }
            def
        })
        .collect()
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
    photometry: [f32; 4],
    clouds: crate::clouds::CloudUniforms,
    /// What a metre of water absorbs, and its own colour, shallow and deep.
    water: [[f32; 4]; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SpawnRecord {
    pos: [f32; 4],
    info: [u32; 4],
    /// The burst's age (seconds), then where its ground is taken (x, z;
    /// with info bit 17), then the cosine of its cone's outer edge.
    age: [f32; 4],
    /// [`Toward::way`], and the cosine of its cone's inner edge (2: no cone).
    way: [f32; 4],
    /// [`Burst::vel`].
    vel: [f32; 4],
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
    kinds: BufferId,
    frame: BufferId,
    table: BufferId,
}

impl Buffers {
    /// The vertex stage's reads of a draw of the particles.
    fn draw_reads<M>(&self, pass: Pass<M>) -> Pass<M> {
        pass.read(self.state, ShaderStage::Vertex)
            .read(self.keys, ShaderStage::Vertex)
            .read(self.kinds, ShaderStage::Vertex)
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
}

/// The packets' targets (half or full resolution).
#[derive(Clone, Copy)]
struct PacketTargets {
    capture: Option<crate::beams::Capture>,
    extent: (u32, u32),
    color: ImageId,
    glow: ImageId,
    masks: BufferId,
    puffs: BufferId,
    words: [u32; 6],
    /// Where the smoke's words begin in `masks`: one a 16x16 tile, whether a
    /// puff may touch it. Asked for with the effects captured.
    smoke: u32,
    /// Reconstruction is only available at full resolution.
    reconstruct: bool,
    /// Default to 2x2 reconstruction when sorting captured fragments.
    quad: Option<bool>,
}

impl PacketTargets {
    /// The target's size and the bins, as both passes read them.
    fn push(&self, push: &mut Push) {
        push.words = [self.words[0], self.words[1], self.words[2], self.words[3]];
        push.words2[0] = self.words[4];
        push.words2[1] = self.words[5];
        push.words2[2] = if self.capture.is_some() { self.smoke } else { 0 };
    }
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
    /// The content's pictures ([`crate::effects::pictures`]), a layer each.
    pictures: AssetId,
    depth_sampler: SamplerId,
    puff_sampler: SamplerId,
    /// The flames' (`flamesIn`).
    noise: crate::beams::Noise,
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
    /// Resolve captured effects even when the particle pool is asleep.
    pub effects_drawn: bool,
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
        noise: crate::beams::Noise,
        split: bool,
    ) -> Self {
        // The packets at full resolution by default; sorted where the
        // device cannot pin the packets' 32-lane subgroups, whatever was
        // asked.
        let packets = env.has(ae_render_sdk::abi::module::DECLARE_SUBGROUP_32);
        let blend = match env.setting("particles.blend").and_then(Blend::parse) {
            Some(Blend::Packets) | None if packets => Blend::Packets,
            _ => Blend::Sorted,
        };
        let downscale = if env.setting_or("particles.full", 1u8) != 0 {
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
        let effects = working_kinds(&catalogue, c.working);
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
            kinds: g.buffer(
                "particles.kinds",
                (MOST_KINDS * KIND_BYTES) as u64,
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
        let pictures = g.asset(&Asset {
            kind: AssetKind::TextureArray,
            path: crate::effects::PICTURES,
            flags: ASSET_OPTIONAL,
            data: &[],
        });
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
        // The water split (master's `prepare_water_split`).
        let split = split.then(|| {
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
            Half {
                extent: half_extent,
                color,
                glow,
                depth,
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
            let smoke = bins * (summary_words + mask_words) as u64;
            // After the bin masks, one smoke word per tile. For split
            // dispatches reserve three (x, y, z, count) headers followed
            // by three lists, each large enough for the entire screen.
            let tiles = u64::from(extent.0.div_ceil(16)) * u64::from(extent.1.div_ceil(16));
            let queues = if downscale == 1 && env.has(ae_render_sdk::abi::module::DECLARE_FRAGMENT_STORES) {
                12 + 3 * tiles
            } else {
                0
            };
            let scratch = storage | vk::BUFFER_TRANSFER_DST;
            PacketTargets {
                capture: None,
                extent,
                color: image(g, "particles.packets.color"),
                glow: image(g, "particles.packets.glow"),
                masks: g.buffer(
                    "particles.packets.masks",
                    (smoke + tiles + queues) * 4,
                    scratch | vk::BUFFER_INDIRECT,
                    Class::Transient,
                ),
                puffs: g.buffer(
                    "particles.packets.puffs",
                    capacity as u64 * 48,
                    scratch,
                    Class::Transient,
                ),
                words: [extent.0, extent.1, bin_size, bins_x, summary_words, mask_words],
                smoke: smoke as u32,
                quad: env
                    .setting("particles.quad")
                    .and_then(|v| v.parse::<u8>().ok())
                    .map(|v| v != 0),
                reconstruct: downscale == 1 && env.setting_or("particles.checkerboard", 1u8) != 0,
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
            pictures,
            depth_sampler,
            puff_sampler,
            noise,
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
            effects_drawn: false,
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

    /// Draw these kinds from now on (the effect editor's: another file). The
    /// live particles are of the old ones: [`Self::wipe`] them.
    pub fn set_kinds(&mut self, kinds: &[EffectDef], working: crate::colorspace::WorkingSpace) {
        self.effects = working_kinds(kinds, working);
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
            .read(b.kinds, cs)
            .uniform(b.frame, cs)
            .uniform(b.table, cs)
            .sampled(self.ground.heights, cs)
            .sampled(self.ground.shadows, cs);
        pass = self.ground.sampled_clouds(pass, cs);
        if let Some(waves) = waves {
            pass = pass.sampled(waves, cs);
        }
        g.add_pass(
            self.lights
                .reads(pass, cs)
                .executes(move |m: &mut M, r| get(m).record_sim(r)),
        );
    }

    /// `particle shadows`: the coloured shadows into `color`, cleared every
    /// frame to no optical depth and, in alpha, a depth below every caster
    /// (`shadow_pages.glsl`'s `SHADOW_COLOR_DEPTH_MID`).
    pub fn declare_shadows<M: 'static>(
        &self,
        g: &mut Graph<M>,
        color: ImageId,
        get: impl Fn(&mut M) -> &Particles + Copy + 'static,
    ) {
        let pass = self
            .b
            .draw_reads(Pass::raster("particle shadows").color_clear(color, [0.0, 0.0, 0.0, -1.0]));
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

    pub fn capture_effects<M>(&mut self, g: &mut Graph<M>, most: u64) -> Option<crate::beams::Capture> {
        let pk = self.packets.as_mut().filter(|_| self.downscale == 1)?;
        pk.capture = crate::beams::Capture::new(g, pk.extent, most);
        pk.capture
    }

    /// The packets' first pass: the puffs packed, and in which tiles they
    /// are.
    fn declare_bins<M: 'static>(&self, g: &mut Graph<M>, get: impl Fn(&mut M) -> &Particles + Copy + 'static) {
        let Some(pk) = self.packets else { return };
        let cs = ShaderStage::Compute;
        let bin = g.pipeline(&Pipeline::Compute {
            name: "particles bins",
            code: code(spirv!("particles_bins.comp")),
            flags: 0,
            spec: Vec::new(),
        });
        let b = self.b;
        let rw = Role::StorageBufferReadWrite(cs);
        g.add_pass(
            Pass::compute("particles bins")
                .read(b.state, cs)
                .read(b.keys, cs)
                .read(b.indirect, cs)
                .read(b.kinds, cs)
                .uniform(b.frame, cs)
                .uniform(b.table, cs)
                .discard(pk.masks, rw)
                .discard(pk.puffs, rw)
                .executes(move |m: &mut M, r| {
                    let s = get(m);
                    if !s.active && !s.effects_drawn {
                        return;
                    }
                    r.fill(pk.masks, 0, WHOLE_SIZE, 0);
                    r.barrier(Barrier::transfer_to_compute());
                    if s.active {
                        let mut push = s.push;
                        pk.push(&mut push);
                        r.bind(bin);
                        r.push(&push);
                        r.dispatch(s.capacity.div_ceil(64), 1, 1);
                    }
                }),
        );
    }

    /// The draw by the blend, then the composite over the scene.
    pub fn declare_draw<M: 'static>(&self, g: &mut Graph<M>, get: impl Fn(&mut M) -> &Particles + Copy + 'static) {
        let fs = ShaderStage::Fragment;
        let t = self.targets;
        let b = self.b;
        let ground = self.ground;
        let shadows = ground.shadows;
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
                    let pass = ground.sampled_clouds(pass, ShaderStage::Vertex);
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
        let table = HalfTable { depth: half.depth };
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
                let pass = ground.sampled_clouds(pass, ShaderStage::Vertex);
                g.add_pass(b.draw_reads(pass).executes(move |m: &mut M, r| {
                    let s = get(m);
                    if s.active {
                        let images = table.resolve(r, s);
                        s.draw_particles(r, pipeline, &images);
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
        self.declare_bins(g, get);
        let cs = ShaderStage::Compute;
        let capture = pk.capture.is_some();
        let quad = pk.reconstruct && pk.quad.unwrap_or(capture);
        let blend = g.pipeline(&Pipeline::Compute {
            name: "particles packets",
            code: match (capture, pk.reconstruct) {
                (true, true) if quad => code(spirv!("particles_packets_dense.comp")),
                (false, true) if quad => code(spirv!("particles_packets_quad.comp")),
                (true, true) => code(spirv!("particles_packets_checker_oit.comp")),
                (true, false) => code(spirv!("particles_packets_oit.comp")),
                (false, true) => code(spirv!("particles_packets_checker.comp")),
                (false, false) => code(spirv!("particles_packets.comp")),
            },
            flags: PIPELINE_SUBGROUP_32,
            spec: Vec::new(),
        });
        // Only tiles containing captured fragments run the sort. Keep
        // its private arrays out of the lower-density smoke shader.
        let coarse = (capture && quad).then(|| {
            g.pipeline(&Pipeline::Compute {
                name: "particles quads",
                code: code(spirv!("particles_packets_quad_oit.comp")),
                flags: PIPELINE_SUBGROUP_32,
                spec: Vec::new(),
            })
        });
        let classify = coarse.map(|_| {
            g.pipeline(&Pipeline::Compute {
                name: "particles tiles",
                code: code(spirv!("particles_tiles.comp")),
                flags: 0,
                spec: Vec::new(),
            })
        });
        // Keep the short-list sorter in a separate shader. Compiling
        // both sorts together costs as much as always sorting 16 slots.
        let light = coarse.map(|_| {
            g.pipeline(&Pipeline::Compute {
                name: "particles short lists",
                code: code(spirv!("particles_packets_light.comp")),
                flags: PIPELINE_SUBGROUP_32,
                spec: Vec::new(),
            })
        });
        let b = self.b;
        let mut pass = Pass::compute("particles packets")
            .uniform(b.frame, cs)
            .uniform(b.table, cs)
            .access(
                pk.masks,
                if classify.is_some() {
                    Role::StorageBufferReadWrite(cs)
                } else {
                    Role::StorageBufferRead(cs)
                },
            )
            .read(pk.puffs, cs)
            .discard(pk.color, Role::StorageImageWrite(cs))
            .discard(pk.glow, Role::StorageImageWrite(cs))
            .sampled(depth, cs)
            .sampled(self.ground.shadows, cs);
        pass = self.ground.sampled_clouds(pass, cs);
        if let Some(c) = pk.capture {
            // Written too: a pixel's list is linked anew by its bins.
            pass = pass.read_write(c.buffer, cs);
        }
        g.add_pass(pass.executes(move |m: &mut M, r| {
            let s = get(m);
            if !s.active && !s.effects_drawn {
                return;
            }
            let mut push = s.push;
            push.image(0, r.sampled(depth)).image(1, s.puff_index(r));
            pk.push(&mut push);
            r.push(&push);
            let x = pk.extent.0.div_ceil(16);
            let y = pk.extent.1.div_ceil(16);
            if let (Some(classify), Some(light), Some(coarse)) = (classify, light, coarse) {
                r.bind(classify);
                r.dispatch(x.div_ceil(8), y.div_ceil(8), 1);
                // Empty lists still read the zero dispatch dimensions
                // written by the bins pass's transfer fill.
                r.barrier(Barrier {
                    src_stages: Barrier::COMPUTE | Barrier::TRANSFER,
                    src_access: Barrier::SHADER_WRITE | Barrier::TRANSFER_WRITE,
                    ..Barrier::compute_to_indirect()
                });
                for (i, pipeline) in [blend, light, coarse].into_iter().enumerate() {
                    r.bind(pipeline);
                    r.dispatch_indirect(pk.masks, 4 * u64::from(pk.smoke + x * y) + 16 * i as u64);
                }
            } else {
                r.bind(blend);
                r.dispatch(x, y, 1);
            }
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
            (Blend::Packets, 1) if self.packets.is_some_and(|pk| pk.capture.is_some()) => {
                code(spirv!("particles_packets_scene_oit.frag"))
            }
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
            if s.active || s.effects_drawn {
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
        clouds: crate::clouds::CloudUniforms,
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
        let seen = Seen::new(f);
        let bursts = seen.first(&mut self.pending, &self.effects, MAX_BURSTS);
        let mut records = Vec::with_capacity(bursts.len());
        let mut total = 0u32;
        for b in &bursts {
            let Some(def) = self.effects.get(b.effect as usize) else {
                continue;
            };
            let share = seen.share(b, def);
            let count = ((b.count as f32 * share).ceil() as u32).min(self.capacity - total);
            if count == 0 {
                continue;
            }
            if def.light.is_some() {
                self.burst_lights.push((*b, self.sim_time - b.age));
            }
            let [inner, outer] = (b.toward.cone).map_or([2.0, 0.0], |c| c.map(|d| d.to_radians().cos()));
            let [x, y, z] = b.toward.way;
            records.push(SpawnRecord {
                pos: [b.pos[0], b.pos[1], b.pos[2], b.scale],
                info: [
                    b.effect
                        | (b.ground as u32) << 16
                        | (b.ground_at.is_some() as u32) << 17
                        | ((share * 255.0).ceil() as u32) << 24,
                    count,
                    total,
                    b.seed,
                ],
                age: match b.ground_at {
                    Some([x, z]) => [b.age, x, z, outer],
                    None => [b.age, 0.0, 0.0, outer],
                },
                way: [x, y, z, inner],
                vel: [b.vel[0], b.vel[1], b.vel[2], 0.0],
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
        let [pictures, .., layers] = ix.asset(self.pictures);
        let has = if pictures == ae_render_sdk::abi::table::NO_INDEX {
            0
        } else {
            layers
        };
        let words = |def: &EffectDef| {
            // (A picture that is not there: the puff.)
            let picture = if def.picture + def.versions.max(1) - 1 <= has {
                def.picture
            } else {
                0
            };
            EffectDef { picture, ..*def }.words()
        };
        let kinds: Vec<_> = self.effects.iter().map(words).collect();
        if !kinds.is_empty() {
            up.write(self.b.kinds, 0, slice_bytes(&kinds));
        }
        let view = mat(&f.view);
        let axes = [view.row(0).truncate(), view.row(1).truncate(), -view.row(2).truncate()];
        let sky = crate::lighting::sky_radiance(c.working, c.sky_lux);
        let fog = if f.flags & debug::FOG != 0 {
            crate::lighting::FOG_DENSITY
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
                0,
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
            photometry: c.photometry(),
            clouds,
            water: [c.water_params.absorption, c.water_params.shallow, c.water_params.deep]
                .map(|[r, g, b]| [r, g, b, 0.0]),
        };
        self.casting = tinted.is_some();
        up.write(self.b.frame, 0, bytes_of(&ubo));
        // The table: the frame, the pool, the packets' targets, the lights.
        let none = ae_render_sdk::abi::table::NO_INDEX;
        let mut table = [none; crate::program::TABLE_WORDS];
        let b = self.b;
        table[..8].copy_from_slice(&[
            ix.uniform(b.frame),
            ix.storage_buffer(b.state),
            ix.storage_buffer(b.keys),
            ix.storage_buffer(b.indirect),
            ix.storage_buffer(b.spawns),
            ix.storage_buffer(b.keys_tmp),
            ix.storage_buffer(b.histograms),
            ix.storage_buffer(b.kinds),
        ]);
        if let Some(pk) = &self.packets {
            table[10] = ix.storage_buffer(pk.masks);
            table[11] = ix.storage_buffer(pk.puffs);
            table[12] = ix.storage_image(pk.color);
            table[13] = ix.storage_image(pk.glow);
            if let Some(c) = pk.capture {
                table[17] = ix.storage_buffer(c.buffer);
            }
        }
        table[TABLE_LIGHTS..TABLE_LIGHTS + 3].copy_from_slice(&self.lights.handles(ix));
        up.write_pod(b.table, 0, &table);
        let mut push = Push::default();
        push.image(7, ix.sampled(self.ground.shadows))
            .image(8, ix.sampled(self.ground.heights))
            .image(9, self.puff_index(ix))
            .image(10, pictures)
            .image(11, ix.asset(self.noise.tile)[0]);
        push.sampler(0, ix.sampler(self.depth_sampler))
            .sampler(1, ix.sampler(self.puff_sampler))
            .sampler(2, self.samplers.index(ix, 1))
            .sampler(3, ix.sampler(self.noise.sampler));
        push.table(ix.uniform(b.table));
        self.push = push;
        let from = lights.len();
        self.burst_lights_into(c, lights);
        add_up(lights, from);
        seen.lights(lights, from, MOST_LIGHTS);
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
            let mut pos = Vec3::from(b.pos) + Vec3::from(b.vel) * (now - born);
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
        // The indirect block is the draws' arguments; the keys and the pool
        // are read by the draws and the packets.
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

/// The half depth and the puff (resolved to indices each frame).
#[derive(Clone, Copy)]
struct HalfTable {
    depth: ImageId,
}

impl HalfTable {
    fn resolve(&self, ix: &Indices<'_>, s: &Particles) -> [u32; 2] {
        [ix.sampled(self.depth), s.puff_index(ix)]
    }
}
