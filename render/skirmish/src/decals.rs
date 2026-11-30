//! Decals on the ground (master's `decals.rs`): marks the terrain's shading
//! paints from the engine's atlas (`engine.decals.*`), each a rotated
//! rectangle that fades in, lives, glows and fades out, with relief by
//! normal mapping or robust cone step mapping.
//!
//! The module keeps the live decals ([`DecalSet`]): a spatial hash of
//! [`GRID_CELL`] cells, written into the `decals.list` upload when it
//! changes. The terrain draws with the decal pipeline (of the relief mode)
//! while a decal may be on screen or a debug view is on.
//!
//! Master's decals came from the engine's gatherer (scorch marks under
//! explosions); the module places its own: a scar under each of its
//! explosions (`particles.explode`), as master's `--explode` did.

use crate::frame::frustum_planes;
use crate::settings::Config;
use ae_render_sdk::abi::module::FrameData;
use ae_render_sdk::scene::*;
use ae_render_sdk::vk;
use std::collections::VecDeque;

/// Side of a binning cell (metres).
pub const GRID_CELL: f32 = 32.0;
/// Largest bounding radius of a decal (metres); bigger ones are scaled down.
pub const MAX_RADIUS: f32 = GRID_CELL;
/// Seconds a scorch mark lives.
pub const SCORCH_LIFE: f32 = 60.0;
/// Seconds a scorch mark fades in over (about the fire's longest life).
pub const SCORCH_FADE_IN: f32 = 1.0;
/// Seconds a scar glows (Recoil's default glow TTL, 60 frames).
pub const SCAR_GLOW_LIFE: f32 = 2.0;
/// Most decals one binning cell lists (the newest are kept).
pub const MAX_PER_CELL: usize = 255;
/// Default full height range as a fraction of the decal's width.
pub const DEFAULT_HEIGHT_RATIO: f32 = 24.0 / 512.0;
/// Additional height multiplier for RCSM displacement and normal strength.
pub const RCSM_HEIGHT_SCALE: f32 = 2.5;
/// Full height range for explosion scars, as a fraction of their width.
pub const SCAR_HEIGHT_RATIO: f32 = 4.0 * DEFAULT_HEIGHT_RATIO;
/// The damage a scar's explosion stands for, per unit of its scale (the
/// client's `DAMAGE_PER_SCALE` on master).
pub const DAMAGE_PER_SCALE: f32 = 250.0;
const HEADER_WORDS: usize = 4;
const DECAL_WORDS: usize = 17;
const CELLS_PER_DECAL: usize = 9;

/// The generated atlas's layers.
pub mod layer {
    pub const SCORCH: u32 = 0;
    pub const CRATER: u32 = 1;
}

/// One decal to place (master's `Decal`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Decal {
    pub pos: [f32; 2],
    pub half: [f32; 2],
    pub angle: f32,
    pub layer: u32,
    pub opacity: f32,
    pub fade_in: f32,
    pub life: f32,
    pub fade_out: f32,
    pub glow: f32,
    pub glow_life: f32,
    pub blend: Blend,
    pub relief: Relief,
}

/// How a decal's authored micro-height scales with its footprint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Relief {
    /// A fraction of the decal's full width.
    Proportional(f32),
    /// World metres.
    World(f32),
}

/// How a decal's colour meets the ground's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Blend {
    /// Its colour over the ground's, by its alpha.
    #[default]
    Replace,
    /// The ground's colour times the decal's (Recoil's explosion scars).
    Modulate,
}

impl Decal {
    /// A scorch mark of `radius` metres at `pos`, rotated by `seed`.
    pub fn scorch(pos: [f32; 2], radius: f32, seed: u32) -> Self {
        let angle = (seed.wrapping_mul(0x9e37_79b9) >> 8) as f32 / (1u32 << 24) as f32 * core::f32::consts::TAU;
        Self {
            pos,
            half: [radius, radius],
            angle,
            layer: layer::SCORCH,
            opacity: 0.9,
            fade_in: SCORCH_FADE_IN,
            life: SCORCH_LIFE,
            fade_out: SCORCH_LIFE / 3.0,
            glow: 0.0,
            glow_life: 0.0,
            blend: Blend::Replace,
            relief: Relief::Proportional(DEFAULT_HEIGHT_RATIO),
        }
    }

    /// An explosion's scar on `layer`, as Recoil sets one from the
    /// explosion's `damage`.
    pub fn scar(pos: [f32; 2], radius: f32, seed: u32, damage: f32, layer: u32, blend: Blend) -> Self {
        let k = 2.0 * damage / 255.0;
        Self {
            layer,
            blend,
            opacity: k.clamp(0.8, 1.0),
            glow: k.clamp(0.0, 1.0),
            glow_life: SCAR_GLOW_LIFE,
            relief: Relief::Proportional(SCAR_HEIGHT_RATIO),
            ..Self::scorch(pos, radius, seed)
        }
    }

    fn radius(&self) -> f32 {
        self.half[0].hypot(self.half[1])
    }
}

/// Buckets of the spatial hash for `capacity` decals.
pub fn buckets(capacity: u32) -> u32 {
    (capacity * 4).next_power_of_two().max(64)
}

/// Words of the list for `capacity` decals: header, decals, buckets,
/// indices.
pub fn buffer_words(capacity: u32) -> usize {
    HEADER_WORDS + capacity as usize * (DECAL_WORDS + CELLS_PER_DECAL) + buckets(capacity) as usize
}

/// The bucket of world cell `(x, z)` (the shader hashes the same way).
pub fn bucket(x: i32, z: i32, mask: u32) -> usize {
    ((x as u32).wrapping_mul(73_856_093) ^ (z as u32).wrapping_mul(19_349_663)) as usize & mask as usize
}

#[derive(Clone, Copy, Debug)]
struct Placed {
    words: [u32; DECAL_WORDS],
    buckets: [u32; CELLS_PER_DECAL],
    n_buckets: u8,
    bounds: [f32; 3],
    end: f32,
}

/// The live decals, oldest first, and a version bumped by every change
/// (master's `DecalSet`).
#[derive(Debug)]
pub struct DecalSet {
    capacity: usize,
    live: VecDeque<Placed>,
    pub version: u64,
    words: Vec<u32>,
    count: Vec<u32>,
    cursor: Vec<u32>,
    clearance: Vec<f32>,
    clearance_version: Option<u64>,
}

impl DecalSet {
    pub fn new(capacity: u32) -> Self {
        Self {
            capacity: capacity as usize,
            live: VecDeque::new(),
            version: 0,
            words: Vec::new(),
            count: Vec::new(),
            cursor: Vec::new(),
            clearance: Vec::new(),
            clearance_version: None,
        }
    }

    /// Place `decal` at `time` (the frame's effect time).
    pub fn insert(&mut self, decal: Decal, time: f32) {
        if self.capacity == 0 {
            return;
        }
        let mut decal = decal;
        let r = decal.radius();
        if r > MAX_RADIUS {
            let k = MAX_RADIUS / r;
            decal.half = decal.half.map(|h| h * k);
        }
        if self.live.len() == self.capacity {
            self.live.pop_front();
        }
        let d = &decal;
        let (s, c) = d.angle.sin_cos();
        let fade = if d.fade_in > 0.0 { 1.0 / d.fade_in } else { 0.0 };
        let end = if d.life > 0.0 { time + d.life } else { 0.0 };
        let fade_out = if d.life > 0.0 { 1.0 / d.fade_out.max(1e-6) } else { 0.0 };
        let glow_inv = if d.glow > 0.0 && d.glow_life > 0.0 {
            1.0 / d.glow_life
        } else {
            0.0
        };
        let blend = match d.blend {
            Blend::Replace => 0.0,
            Blend::Modulate => 1.0,
        };
        let width = 2.0 * d.half[0].max(1e-3);
        let height_range = match d.relief {
            Relief::Proportional(ratio) => width * ratio,
            Relief::World(metres) => metres,
        };
        let height_range = if height_range.is_finite() {
            height_range.max(0.0)
        } else {
            0.0
        };
        let words = [
            d.pos[0],
            d.pos[1],
            d.half[0].max(1e-3),
            d.half[1].max(1e-3),
            c,
            s,
            d.layer as f32,
            d.opacity,
            time,
            fade,
            end,
            fade_out,
            d.glow.clamp(0.0, 1.0),
            height_range,
            glow_inv,
            blend,
            0.0, // the clearance, when the safe overlap policy needs it
        ]
        .map(f32::to_bits);
        let mask = buckets(self.capacity as u32) - 1;
        let r = f32::from_bits(words[2]).hypot(f32::from_bits(words[3]));
        let lo = |v: f32| ((v - r) / GRID_CELL).floor() as i32;
        let hi = |v: f32| ((v + r) / GRID_CELL).floor() as i32;
        let mut list = [0u32; CELLS_PER_DECAL];
        let mut n = 0;
        for z in lo(d.pos[1])..=hi(d.pos[1]) {
            for x in lo(d.pos[0])..=hi(d.pos[0]) {
                let b = bucket(x, z, mask) as u32;
                if !list[..n].contains(&b) {
                    list[n] = b;
                    n += 1;
                }
            }
        }
        self.live.push_back(Placed {
            words,
            buckets: list,
            n_buckets: n as u8,
            bounds: [d.pos[0], d.pos[1], r],
            end,
        });
        self.version += 1;
    }

    /// Remove the decals whose life has ended by `time`.
    pub fn expire(&mut self, time: f32) {
        let before = self.live.len();
        self.live.retain(|p| p.end <= 0.0 || p.end > time);
        if self.live.len() != before {
            self.version += 1;
        }
    }

    /// Whether any decal's box is inside every plane of a view.
    pub fn any_in_view(&self, planes: &[[f32; 4]; 6], heights: (f32, f32)) -> bool {
        self.live.iter().any(|p| {
            let [x, z, r] = p.bounds;
            planes.iter().all(|pl| {
                let px = x + r * pl[0].signum();
                let py = if pl[1] >= 0.0 { heights.1 } else { heights.0 };
                let pz = z + r * pl[2].signum();
                pl[0] * px + pl[1] * py + pl[2] * pz + pl[3] >= 0.0
            })
        })
    }

    fn update_clearance(&mut self) {
        let mut by_x: Vec<_> = self
            .live
            .iter()
            .enumerate()
            .filter(|(_, p)| f32::from_bits(p.words[13]) > 0.0)
            .map(|(i, p)| (i, p.bounds))
            .collect();
        by_x.sort_unstable_by(|a, b| a.1[0].total_cmp(&b.1[0]));
        self.clearance.clear();
        self.clearance.resize(self.live.len(), GRID_CELL);
        for (at, &(i, [x, z, r])) in by_x.iter().enumerate() {
            for &(j, [other_x, other_z, other_r]) in &by_x[at + 1..] {
                let dx = other_x - x;
                if dx >= r + MAX_RADIUS + GRID_CELL {
                    break;
                }
                let limit = r + other_r + self.clearance[i].max(self.clearance[j]);
                let dz = other_z - z;
                if dx.abs() >= limit || dz.abs() >= limit {
                    continue;
                }
                let distance = (dx.hypot(dz) - r - other_r - 1e-3).max(0.0);
                self.clearance[i] = self.clearance[i].min(distance);
                self.clearance[j] = self.clearance[j].min(distance);
            }
        }
        self.clearance_version = Some(self.version);
    }

    /// The list's words ([`buffer_words`], the unused tail left out).
    pub fn encode(&mut self, debug: u32, check_overlap: bool) -> &[u32] {
        if check_overlap && self.clearance_version != Some(self.version) {
            self.update_clearance();
        }
        let cap = self.capacity;
        let mask = buckets(cap as u32) - 1;
        let n_buckets = mask as usize + 1;
        let buckets_at = HEADER_WORDS + cap * DECAL_WORDS;
        let index_at = buckets_at + n_buckets;
        self.words.resize(buffer_words(cap as u32), 0);
        self.count.clear();
        self.count.resize(n_buckets, 0);
        let words = &mut self.words;
        words[..HEADER_WORDS].copy_from_slice(&[mask, debug, GRID_CELL.to_bits(), cap as u32]);
        for (i, p) in self.live.iter().enumerate() {
            let at = HEADER_WORDS + i * DECAL_WORDS;
            words[at..at + DECAL_WORDS].copy_from_slice(&p.words);
            if check_overlap {
                words[at + 16] = self.clearance[i].to_bits();
            }
            for &b in &p.buckets[..p.n_buckets as usize] {
                self.count[b as usize] += 1;
            }
        }
        self.cursor.clear();
        let mut next = 0u32;
        for (b, n) in self.count.iter_mut().enumerate() {
            let kept = (*n).min(MAX_PER_CELL as u32);
            words[buckets_at + b] = next << 8 | kept;
            self.cursor.push(next);
            next += kept;
            *n -= kept;
        }
        for (i, p) in self.live.iter().enumerate() {
            for &b in &p.buckets[..p.n_buckets as usize] {
                let b = b as usize;
                if self.count[b] > 0 {
                    self.count[b] -= 1;
                } else {
                    words[index_at + self.cursor[b] as usize] = i as u32;
                    self.cursor[b] += 1;
                }
            }
        }
        &self.words[..index_at + next as usize]
    }
}

/// Decals from the settings, placed on the first frame (tests):
/// `decals.place=x,z,half x,half z,angle,layer,opacity,fade in,life,fade
/// out,glow,glow life,blend (0 replace, 1 modulate),relief (0
/// proportional, 1 world),its value;...`.
fn parse_decals(text: &str) -> Vec<Decal> {
    text.split(';')
        .filter_map(|d| {
            let v: Vec<f32> = d.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            (v.len() == 15).then(|| Decal {
                pos: [v[0], v[1]],
                half: [v[2], v[3]],
                angle: v[4],
                layer: v[5] as u32,
                opacity: v[6],
                fade_in: v[7],
                life: v[8],
                fade_out: v[9],
                glow: v[10],
                glow_life: v[11],
                blend: if v[12] != 0.0 { Blend::Modulate } else { Blend::Replace },
                relief: if v[13] != 0.0 {
                    Relief::World(v[14])
                } else {
                    Relief::Proportional(v[14])
                },
            })
        })
        .collect()
}

/// The relief modes, in the order of the terrain's decal pipelines.
pub const RELIEF_MODES: usize = 3;
pub const RELIEF_OFF: u32 = 0;
pub const RELIEF_NORMAL: u32 = 1;
pub const RELIEF_RCSM: u32 = 2;
/// The overlap policy that needs each decal's clearance.
const OVERLAP_NORMAL_FALLBACK: u32 = 0;

/// How the decals' relief is drawn (master's `DecalReliefSettings`, from
/// the `decals.*` settings).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReliefSettings {
    pub mode: u32,
    pub overlap: u32,
    pub strength: f32,
    pub max_cone_steps: u32,
    pub max_refine_steps: u32,
    pub min_parallax_pixels: f32,
    pub full_parallax_pixels: f32,
    pub min_view_normal_dot: f32,
    pub adaptive: bool,
}

impl ReliefSettings {
    pub fn new(env: &Env) -> Self {
        Self {
            mode: env.setting_or("decals.relief", RELIEF_NORMAL).min(RELIEF_RCSM),
            overlap: env.setting_or("decals.overlap", OVERLAP_NORMAL_FALLBACK).min(2),
            strength: env.setting_or("decals.strength", 1.0),
            max_cone_steps: env.setting_or("decals.steps", 48),
            max_refine_steps: env.setting_or("decals.refine", 6),
            min_parallax_pixels: env.setting_or("decals.min_pixels", 0.75),
            full_parallax_pixels: env.setting_or("decals.full_pixels", 2.0),
            min_view_normal_dot: env.setting_or("decals.min_dot", 0.18),
            adaptive: env.setting_or("decals.adaptive", 1u8) != 0,
        }
    }

    /// The frame block's `effects` y, z, w: the relief's strength and the
    /// parallax's pixel thresholds.
    pub fn effects(&self) -> [f32; 3] {
        let scale = if self.mode == RELIEF_RCSM {
            RCSM_HEIGHT_SCALE
        } else {
            1.0
        };
        [
            if self.strength.is_finite() {
                self.strength.max(0.0) * scale
            } else {
                0.0
            },
            self.min_parallax_pixels.max(0.0),
            self.full_parallax_pixels.max(self.min_parallax_pixels.max(0.0) + 1e-3),
        ]
    }

    /// The frame block's `decal_relief` words.
    pub fn words(&self) -> [u32; 4] {
        [
            self.overlap | (u32::from(self.adaptive) << 2),
            self.min_view_normal_dot.clamp(0.03, 0.97).to_bits(),
            self.max_cone_steps.min(256),
            self.max_refine_steps.min(24),
        ]
    }
}

/// The module's decals: the set, the list upload, the scars' layers.
pub struct Decals {
    set: DecalSet,
    pub list: BufferId,
    debug: u32,
    scars: Vec<(u32, Blend)>,
    pending: Vec<Decal>,
    /// The list's version written, and the frames still to write it (one
    /// upload buffer per frame in flight).
    written: Option<(u64, bool)>,
    rewrites: u32,
    frames: u32,
    /// This frame's: the relief mode the terrain draws decals with, or
    /// none on screen.
    pub live: Option<u32>,
}

impl Decals {
    /// With decals: the list upload; `None` without (`decals=0`).
    pub fn declare<M>(g: &mut Graph<M>, env: &Env) -> Option<Self> {
        let capacity: u32 = env.setting_or("decals", 0);
        if capacity == 0 {
            return None;
        }
        let list = g.buffer(
            "decals.list",
            buffer_words(capacity) as u64 * 4,
            vk::BUFFER_STORAGE,
            Class::Upload,
        );
        let scars = env
            .setting("decals.scars")
            .unwrap_or_default()
            .split(',')
            .filter_map(|s| {
                let (layer, blend) = s.split_once(':')?;
                let blend = if blend.trim() == "1" {
                    Blend::Modulate
                } else {
                    Blend::Replace
                };
                Some((layer.trim().parse().ok()?, blend))
            })
            .collect();
        Some(Self {
            set: DecalSet::new(capacity),
            list,
            debug: env.setting_or("decals.debug", 0),
            scars,
            pending: parse_decals(env.setting("decals.place").unwrap_or_default()),
            written: None,
            rewrites: 0,
            frames: env.frames,
            live: None,
        })
    }

    /// Keep the previous declaration's live and pending decals (master
    /// kept its set across the renderer's re-creation); the list is
    /// written again.
    pub fn carry(&mut self, old: Decals) {
        if old.set.capacity == self.set.capacity {
            self.set = old.set;
        }
        self.pending = old.pending;
    }

    /// A scar under an explosion of `scale` at `pos` (master's
    /// `explode_at_depth` on land): a scars' layer by the seed, or the
    /// generated scorch mark.
    pub fn scar(&mut self, pos: [f32; 2], scale: f32, seed: u32) {
        let (layer, blend) = match self.scars.len() {
            0 => (layer::SCORCH, Blend::Replace),
            n => self.scars[(seed >> 7) as usize % n],
        };
        self.pending.push(Decal::scar(
            pos,
            3.5 * scale,
            seed,
            DAMAGE_PER_SCALE * scale,
            layer,
            blend,
        ));
    }

    /// Place the pending decals, expire the ended ones, write the list
    /// when it changed, and pick the terrain's pipeline.
    pub fn update(&mut self, c: &Config, f: &FrameData, up: &mut Uploads) {
        let time = f.lod[1];
        for decal in self.pending.drain(..) {
            self.set.insert(decal, time);
        }
        self.set.expire(time);
        let relief = &c.relief;
        let check_overlap = relief.mode == RELIEF_RCSM && relief.overlap == OVERLAP_NORMAL_FALLBACK;
        let key = (self.set.version, check_overlap);
        if self.written != Some(key) {
            self.written = Some(key);
            self.rewrites = self.frames;
        }
        if self.rewrites > 0 {
            self.rewrites -= 1;
            let words = self.set.encode(self.debug, check_overlap);
            up.write_pod(self.list, 0, words);
        }
        let g = &c.ground;
        let heights = (g.height_offset, g.height_offset + g.height_scale);
        let on_screen = self
            .set
            .any_in_view(&frustum_planes(crate::frame::mat(&f.view_proj)), heights);
        self.live = (self.debug != 0 || on_screen).then_some(relief.mode);
    }
}
