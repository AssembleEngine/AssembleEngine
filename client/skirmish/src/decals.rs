//! Decals on the ground (master's `decals.rs`): marks the terrain's shading
//! paints from the engine's atlas (`engine.decals.*`), each a rotated
//! rectangle that fades in, lives, glows and fades out, with relief by
//! normal mapping or robust cone step mapping.
//!
//! The module keeps the live decals ([`DecalSet`]): a spatial hash of
//! [`GRID_CELL`] cells, and the words of the `decals.list` store kept in
//! step with it. A frame uploads only the words that changed (a placed or
//! ended decal's record and its buckets), which the `decals store` pass
//! copies in; a new store is written whole. The terrain draws with the decal pipeline (of the relief mode)
//! while a decal may be on screen or a debug view is on.
//!
//! In 32-bit words, `decals.list` holds four header words, 17 words per
//! slot, one packed offset/count per hash bucket, then the index arena.
//! Offsets count indices. Every 32 indices reserve 64 more words, one
//! bit mask per square of an 8×8 subdivision of the cell. Bit i includes
//! index i in that square's candidates. Lists of 16 or fewer read just
//! the indices. The exact circle and unfolded footprint tests still
//! decide coverage, including when unrelated cells hash together.
//!
//! Master's decals came from the engine's gatherer (scorch marks under
//! explosions); the module places its own: a scar under each of its
//! explosions (`particles.explode`), as master's `--explode` did.

use crate::frame::frustum_planes;
use crate::settings::Config;
use ae_render_sdk::abi::module::FrameData;
use ae_render_sdk::scene::*;
use ae_render_sdk::vk;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};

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
/// The most marks of the lasers' at once.
pub const MOST_BURNS: usize = 512;
/// The most stains at once.
pub const MOST_STAINS: usize = 384;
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
    /// As `Replace`, and it glows along its length (a laser's burn).
    Burn,
    /// Something wet that spreads and dries: its shape is drawn from its
    /// `glow` (a seed, 0 to 1), its `layer` is its colour (0xRRGGBB).
    Stain,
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

// Every 32 indices have room for 64 masks, one per 4 m
// square of a cell. Keep offsets and block sizes in indices so the
// bucket entry still addresses the full arena. Blocks of up to 16
// indices skip the masks, larger blocks always have a whole last group.
const GROUP: usize = 32;
const UNMASKED: usize = GROUP / 2;
const SUBCELLS: usize = 64;

fn arena_words(indices: usize) -> usize {
    indices * 3
}

// Conservative projection of the bounding circle onto a repeating 8x8
// grid. Wrap at cell edges: this works for every bucket the decal touches,
// even if several cells hash to the same bucket. The 1 mm covers the
// distance test's rounding at the maximum radius (32 m). The separate
// next_down/next_up expand each rounded endpoint by one local ulp, more
// than the half-ulp error of p ± radius even at the 65,536 m map edge.
// Division by the 4 m subcell width is an exact power-of-two scaling.
fn subcells([x, z, r]: [f32; 3]) -> u64 {
    let axis = |p: f32| {
        let radius = r + 0.001;
        let lo = ((p - radius).next_down() / (GRID_CELL / 8.0)).floor() as i32;
        let hi = ((p + radius).next_up() / (GRID_CELL / 8.0)).floor() as i32;
        if hi.saturating_sub(lo) >= 7 {
            return 255;
        }
        (lo..=hi).fold(0u64, |mask, i| mask | (1 << (i & 7)))
    };
    let cols = axis(x);
    let rows = axis(z);
    (0..8)
        .filter(|i| rows & (1 << i) != 0)
        .fold(0, |mask, i| mask | (cols << (8 * i)))
}

/// Words of the list for `capacity` decals: header, decals, buckets, the
/// index arena.
pub fn buffer_words(capacity: u32) -> usize {
    HEADER_WORDS
        + capacity as usize * (DECAL_WORDS + arena_words(ARENA_FACTOR * CELLS_PER_DECAL))
        + buckets(capacity) as usize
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
    subcells: u64,
    end: f32,
    /// Its place in the order of insertion (also its id's generation).
    seq: u64,
}

impl Placed {
    /// Whether it takes part in the overlap clearance (it has relief).
    fn has_relief(&self) -> bool {
        f32::from_bits(self.words[13]) > 0.0
    }
}

/// The gap between two bounding circles (x, z, radius), less a
/// millimetre, from the one further west (master's order).
fn gap(a: [f32; 3], b: [f32; 3]) -> f32 {
    let ([x, z, r], [ox, oz, or]) = if a[0] <= b[0] { (a, b) } else { (b, a) };
    ((ox - x).hypot(oz - z) - r - or - 1e-3).max(0.0)
}

/// A placed decal ([`DecalSet::insert`]): its slot and its sequence number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecalId {
    slot: u32,
    seq: u64,
}

/// One bucket of the spatial hash: its decals' slots, oldest first (all
/// of them; the shader sees the newest [`MAX_PER_CELL`]), and its block
/// of the index arena (offset from the arena's start, size class).
#[derive(Clone, Debug, Default)]
struct Bucket {
    slots: Vec<u32>,
    block: Option<(u32, u8)>,
    /// Unchanged prefix of the displayed list, if queued for upload.
    keep: Option<usize>,
}

/// Index arena block sizes: 1, 2, 4 … 256 (a bucket shows at most 255).
const CLASSES: usize = 9;
/// The index arena, in multiples of the most indices the decals can hold
/// (each in up to [`CELLS_PER_DECAL`] buckets): blocks round a bucket up
/// to a power of two, and freed blocks wait for one of their size. When
/// none fits, the arena is packed again.
const ARENA_FACTOR: usize = 4;
/// Dirty ranges this close together go up as one copy.
const MERGE_GAP: usize = 16;

fn class_of(n: usize) -> u8 {
    n.max(1).next_power_of_two().trailing_zeros() as u8
}

/// The live decals and the GPU list's words, kept in step (master's
/// `DecalSet`, rebuilt there on every change). Each decal has a slot
/// (its record in the list) for its life; each bucket of the spatial hash
/// a block of the index arena, written again only when its decals change.
/// The words the shader reads are the same as master's full rebuild: per
/// bucket the newest [`MAX_PER_CELL`] decals, oldest first.
///
/// The list: a header (bucket mask, debug view, cell size, capacity), the
/// records ([`DECAL_WORDS`] each, by slot), a word per bucket (first index
/// << 8 | count, the first from the arena's start), the arena.
#[derive(Debug)]
pub struct DecalSet {
    capacity: usize,
    slots: Vec<Option<Placed>>,
    free: Vec<u32>,
    seq: u64,
    /// Live decals, oldest first (stale entries skipped).
    order: VecDeque<(u64, u32)>,
    /// Decals with an end, soonest first (stale entries skipped).
    ends: BinaryHeap<Reverse<(u32, u64, u32)>>,
    live: usize,
    buckets: Vec<Bucket>,
    changed_buckets: Vec<usize>,
    arena: (usize, usize),
    bump: u32,
    free_blocks: [Vec<u32>; CLASSES],
    /// Times the arena was packed again.
    packs: u32,
    /// Each slot's clearance, kept while the overlap check is on.
    clearance: Vec<f32>,
    check_overlap: bool,
    words: Vec<u32>,
    /// Word ranges changed since the last [`Self::take_changes`].
    dirty: Vec<(usize, usize)>,
    all: bool,
}

impl DecalSet {
    pub fn new(capacity: u32) -> Self {
        let cap = capacity as usize;
        let n_buckets = buckets(capacity) as usize;
        let mut words = vec![0; buffer_words(capacity)];
        words[..HEADER_WORDS].copy_from_slice(&[n_buckets as u32 - 1, 0, GRID_CELL.to_bits(), capacity]);
        Self {
            capacity: cap,
            slots: vec![None; cap],
            free: (0..capacity).rev().collect(),
            seq: 0,
            order: VecDeque::new(),
            ends: BinaryHeap::new(),
            live: 0,
            buckets: vec![Bucket::default(); n_buckets],
            changed_buckets: Vec::new(),
            arena: (
                HEADER_WORDS + cap * DECAL_WORDS + n_buckets,
                ARENA_FACTOR * cap * CELLS_PER_DECAL,
            ),
            bump: 0,
            free_blocks: Default::default(),
            packs: 0,
            clearance: vec![GRID_CELL; cap],
            check_overlap: false,
            words,
            dirty: Vec::new(),
            all: true,
        }
    }

    pub fn len(&self) -> usize {
        self.live
    }

    /// The header's debug view.
    pub fn set_debug(&mut self, debug: u32) {
        if self.words[1] != debug {
            self.words[1] = debug;
            self.dirty.push((1, 1));
        }
    }

    /// Keep each decal's clearance (the RCSM normal-fallback policy reads
    /// it); off, the word is 0.
    pub fn set_check_overlap(&mut self, on: bool) {
        if self.check_overlap == on {
            return;
        }
        self.check_overlap = on;
        let slots: Vec<u32> = self.live_slots().collect();
        if on {
            self.clearance.fill(GRID_CELL);
            for &slot in &slots {
                self.clearance[slot as usize] = self.clearance_of(slot);
            }
        }
        for slot in slots {
            self.write_clearance(slot);
        }
    }

    fn live_slots(&self) -> impl Iterator<Item = u32> + '_ {
        self.slots
            .iter()
            .enumerate()
            .filter(|(_, p)| p.is_some())
            .map(|(i, _)| i as u32)
    }

    /// Place `decal` at `time` (the frame's effect time); at capacity the
    /// oldest decal makes room.
    pub fn insert(&mut self, decal: Decal, time: f32) -> Option<DecalId> {
        if self.capacity == 0 {
            return None;
        }
        let mut decal = decal;
        let r = decal.radius();
        if r > MAX_RADIUS {
            let k = MAX_RADIUS / r;
            decal.half = decal.half.map(|h| h * k);
        }
        if self.live == self.capacity {
            while let Some((seq, slot)) = self.order.pop_front() {
                if self.slots[slot as usize].is_some_and(|p| p.seq == seq) {
                    self.take(slot);
                    break;
                }
            }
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
            Blend::Burn => 2.0,
            Blend::Stain => 3.0,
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
        let mask = self.buckets.len() as u32 - 1;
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
        let slot = self.free.pop().expect("a free slot under capacity");
        self.seq += 1;
        self.trim();
        let placed = Placed {
            words,
            buckets: list,
            n_buckets: n as u8,
            bounds: [d.pos[0], d.pos[1], r],
            subcells: subcells([d.pos[0], d.pos[1], r]),
            end,
            seq: self.seq,
        };
        self.slots[slot as usize] = Some(placed);
        self.live += 1;
        self.order.push_back((placed.seq, slot));
        if end > 0.0 {
            self.ends.push(Reverse((end.to_bits(), placed.seq, slot)));
        }
        let at = HEADER_WORDS + slot as usize * DECAL_WORDS;
        self.words[at..at + DECAL_WORDS].copy_from_slice(&words);
        self.dirty.push((at, DECAL_WORDS));
        if self.check_overlap {
            self.clearance[slot as usize] = GRID_CELL;
            if placed.has_relief() {
                for other in self.neighbours(slot) {
                    let d = self.distance(slot, other);
                    self.clearance[slot as usize] = self.clearance[slot as usize].min(d);
                    if d < self.clearance[other as usize] {
                        self.clearance[other as usize] = d;
                        self.write_clearance(other);
                    }
                }
            }
            self.write_clearance(slot);
        }
        for &b in &list[..n] {
            let bucket = &mut self.buckets[b as usize];
            bucket.slots.push(slot);
            let n = bucket.slots.len();
            // Once the newest 255 slide, every displayed index can change.
            self.queue_bucket(b as usize, if n <= MAX_PER_CELL { n - 1 } else { 0 });
        }
        Some(DecalId { slot, seq: placed.seq })
    }

    /// Drop the order's and the ends' entries for decals already gone,
    /// once they outnumber the live ones well.
    fn trim(&mut self) {
        let most = 2 * self.capacity + 64;
        let slots = &self.slots;
        let live = |seq: u64, slot: u32| slots[slot as usize].is_some_and(|p| p.seq == seq);
        if self.order.len() > most {
            self.order.retain(|&(seq, slot)| live(seq, slot));
        }
        if self.ends.len() > most {
            self.ends.retain(|Reverse((_, seq, slot))| live(*seq, *slot));
        }
    }

    /// Remove a placed decal; false if it is gone already.
    pub fn remove(&mut self, id: DecalId) -> bool {
        let live = self
            .slots
            .get(id.slot as usize)
            .is_some_and(|p| p.is_some_and(|p| p.seq == id.seq));
        if live {
            self.take(id.slot);
        }
        live
    }

    /// Remove the decals whose life has ended by `time`.
    pub fn expire(&mut self, time: f32) {
        while let Some(&Reverse((end, seq, slot))) = self.ends.peek() {
            if f32::from_bits(end) > time {
                break;
            }
            self.ends.pop();
            if self.slots[slot as usize].is_some_and(|p| p.seq == seq) {
                self.take(slot);
            }
        }
    }

    /// Take the decal in `slot` out of its buckets and free the slot; with
    /// the overlap check, its neighbours' clearances are found again.
    fn take(&mut self, slot: u32) {
        let placed = self.slots[slot as usize].expect("a live slot");
        self.live -= 1;
        self.free.push(slot);
        for &b in &placed.buckets[..placed.n_buckets as usize] {
            let bucket = &mut self.buckets[b as usize];
            let at = bucket
                .slots
                .iter()
                .position(|&s| s == slot)
                .expect("listed in its bucket");
            bucket.slots.remove(at);
            self.queue_bucket(b as usize, 0);
        }
        self.slots[slot as usize] = None;
        if self.check_overlap && placed.has_relief() {
            // Only a neighbour whose clearance was the gap to this decal can
            // grow; the others keep theirs exactly.
            let near: Vec<u32> = self
                .neighbours_of(placed.bounds, slot)
                .filter(|&other| {
                    let o = self.slots[other as usize].expect("live").bounds;
                    gap(placed.bounds, o) == self.clearance[other as usize]
                })
                .collect();
            for other in near {
                let c = self.clearance_of(other);
                if c != self.clearance[other as usize] {
                    self.clearance[other as usize] = c;
                    self.write_clearance(other);
                }
            }
        }
    }

    /// The live decals with relief whose boxes come within a cell of
    /// `slot`'s (every decal that can bring its clearance under
    /// [`GRID_CELL`]), once each.
    fn neighbours(&self, slot: u32) -> Vec<u32> {
        let bounds = self.slots[slot as usize].expect("a live slot").bounds;
        self.neighbours_of(bounds, slot).collect()
    }

    fn neighbours_of(&self, [x, z, r]: [f32; 3], except: u32) -> impl Iterator<Item = u32> + '_ {
        let mask = self.buckets.len() as u32 - 1;
        let reach = r + GRID_CELL + 1.0;
        let lo = |v: f32| ((v - reach) / GRID_CELL).floor() as i32;
        let hi = |v: f32| ((v + reach) / GRID_CELL).floor() as i32;
        let mut seen: Vec<u32> = Vec::new();
        for cz in lo(z)..=hi(z) {
            for cx in lo(x)..=hi(x) {
                seen.extend_from_slice(&self.buckets[bucket(cx, cz, mask)].slots);
            }
        }
        seen.sort_unstable();
        seen.dedup();
        seen.into_iter()
            .filter(move |&s| s != except && self.slots[s as usize].is_some_and(|p| p.has_relief()))
    }

    /// The gap between two decals' bounding circles, less a millimetre,
    /// from the one further west (master's order).
    fn distance(&self, a: u32, b: u32) -> f32 {
        gap(
            self.slots[a as usize].expect("live").bounds,
            self.slots[b as usize].expect("live").bounds,
        )
    }

    /// A decal's clearance from all its neighbours.
    fn clearance_of(&self, slot: u32) -> f32 {
        if !self.slots[slot as usize].is_some_and(|p| p.has_relief()) {
            return GRID_CELL;
        }
        self.neighbours(slot)
            .into_iter()
            .fold(GRID_CELL, |c, other| c.min(self.distance(slot, other)))
    }

    fn write_clearance(&mut self, slot: u32) {
        let at = HEADER_WORDS + slot as usize * DECAL_WORDS + 16;
        self.words[at] = if self.check_overlap {
            self.clearance[slot as usize].to_bits()
        } else {
            0
        };
        self.dirty.push((at, 1));
    }

    /// Keep the CPU lists current for overlap queries, but build each
    /// changed GPU list just once, after all placements and expirations.
    fn queue_bucket(&mut self, b: usize, keep: usize) {
        match &mut self.buckets[b].keep {
            Some(prefix) => *prefix = (*prefix).min(keep),
            pending => {
                *pending = Some(keep);
                self.changed_buckets.push(b);
            }
        }
    }

    fn show_bucket(&mut self, b: usize) {
        let keep = self.buckets[b].keep.take().expect("queued bucket");
        let n = self.buckets[b].slots.len();
        let shown = n.min(MAX_PER_CELL);
        let entry_at = self.arena.0 - self.buckets.len() + b;
        if shown == 0 {
            if let Some((offset, class)) = self.buckets[b].block.take() {
                self.free_blocks[class as usize].push(offset);
            }
            self.words[entry_at] = 0;
            self.dirty.push((entry_at, 1));
            return;
        }
        let class = class_of(shown);
        let block = match self.buckets[b].block {
            Some((offset, have)) if have >= class => Some(offset),
            _ => None,
        };
        let offset = match block {
            Some(offset) => {
                self.write_block(b, offset, keep);
                offset
            }
            None => {
                if let Some((offset, have)) = self.buckets[b].block.take() {
                    self.free_blocks[have as usize].push(offset);
                }
                let Some(offset) = self.alloc(class) else {
                    self.pack();
                    return;
                };
                self.buckets[b].block = Some((offset, class));
                self.write_block(b, offset, 0);
                offset
            }
        };
        self.words[entry_at] = offset << 8 | shown as u32;
        self.dirty.push((entry_at, 1));
    }

    fn write_block(&mut self, b: usize, offset: u32, keep: usize) {
        let slots = &self.buckets[b].slots;
        let shown = &slots[slots.len().saturating_sub(MAX_PER_CELL)..];
        let base = self.arena.0 + arena_words(offset as usize);
        for start in (keep / GROUP * GROUP..shown.len()).step_by(GROUP) {
            let group = &shown[start..shown.len().min(start + GROUP)];
            let at = base + arena_words(start);
            let from = keep.saturating_sub(start);
            self.words[at + from..at + group.len()].copy_from_slice(&group[from..]);
            self.dirty.push((at + from, group.len() - from));
            if shown.len() <= UNMASKED {
                continue;
            }
            // Rebuild the masks even for an append. A retained large
            // block can cross from 16 to 17 again with stale masks.
            let masks = &mut self.words[at + GROUP..at + GROUP + SUBCELLS];
            masks.fill(0);
            for (bit, &slot) in group.iter().enumerate() {
                let mut cells = self.slots[slot as usize].expect("a live slot").subcells;
                while cells != 0 {
                    masks[cells.trailing_zeros() as usize] |= 1 << bit;
                    cells &= cells - 1;
                }
            }
            self.dirty.push((at + GROUP, SUBCELLS));
        }
    }

    fn alloc(&mut self, class: u8) -> Option<u32> {
        if let Some(offset) = self.free_blocks[class as usize].pop() {
            return Some(offset);
        }
        let size = 1u32 << class;
        (self.bump as usize + size as usize <= self.arena.1).then(|| {
            self.bump += size;
            self.bump - size
        })
    }

    /// Give every bucket a block again, tightly (no free block fitted a
    /// growing bucket and the arena's end was reached).
    fn pack(&mut self) {
        self.packs += 1;
        // The repack includes even the buckets still waiting their turn.
        for b in self.changed_buckets.drain(..) {
            self.buckets[b].keep = None;
        }
        self.bump = 0;
        self.free_blocks = Default::default();
        let first_entry = self.arena.0 - self.buckets.len();
        for b in 0..self.buckets.len() {
            let shown = self.buckets[b].slots.len().min(MAX_PER_CELL);
            if shown == 0 {
                self.buckets[b].block = None;
                self.words[first_entry + b] = 0;
                continue;
            }
            let class = class_of(shown);
            let offset = self.alloc(class).expect("a packed arena holds every bucket");
            self.buckets[b].block = Some((offset, class));
            self.write_block(b, offset, 0);
            self.words[first_entry + b] = offset << 8 | shown as u32;
        }
        self.dirty
            .push((first_entry, self.buckets.len() + arena_words(self.bump as usize)));
    }

    /// Whether any decal's box is inside every plane of a view.
    pub fn any_in_view(&self, planes: &[[f32; 4]; 6], heights: (f32, f32)) -> bool {
        self.slots.iter().flatten().any(|p| {
            let [x, z, r] = p.bounds;
            planes.iter().all(|pl| {
                let px = x + r * pl[0].signum();
                let py = if pl[1] >= 0.0 { heights.1 } else { heights.0 };
                let pz = z + r * pl[2].signum();
                pl[0] * px + pl[1] * py + pl[2] * pz + pl[3] >= 0.0
            })
        })
    }

    /// The list's words changed since the last call, as (first word,
    /// words) runs, near ones merged; all of them after a new store
    /// ([`Self::rewrite`]).
    pub fn take_changes(&mut self) -> Vec<(usize, usize)> {
        while let Some(b) = self.changed_buckets.pop() {
            self.show_bucket(b);
        }
        let mut dirty = std::mem::take(&mut self.dirty);
        if std::mem::take(&mut self.all) {
            return vec![(0, self.arena.0 + arena_words(self.bump as usize))];
        }
        dirty.sort_unstable();
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for (at, n) in dirty {
            match runs.last_mut() {
                Some((start, len)) if at <= *start + *len + MERGE_GAP => *len = (*len).max(at + n - *start),
                _ => runs.push((at, n)),
            }
        }
        runs
    }

    /// Write the whole list on the next [`Self::take_changes`] (a new store
    /// holds zeros).
    pub fn rewrite(&mut self) {
        self.all = true;
    }

    /// The GPU list, current after `take_changes`.
    pub fn words(&self) -> &[u32] {
        &self.words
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

/// The module's decals: the set, the list (a `State` buffer the `decals
/// store` pass patches from this frame's changes), the scars' layers.
pub struct Decals {
    set: DecalSet,
    pub list: BufferId,
    patches: BufferId,
    /// This frame's copies from `patches` into `list` (bytes: from, to,
    /// size).
    copies: Vec<(u64, u64, u64)>,
    debug: u32,
    scars: Vec<(u32, Blend)>,
    pending: Vec<Decal>,
    /// This frame's: the relief mode the terrain draws decals with, or
    /// none on screen.
    pub live: Option<u32>,
    /// What the lasers burnt, the oldest first ([`Self::burn`]).
    burns: VecDeque<(u64, DecalId)>,
    /// The stains, the oldest first ([`Self::stain`]): where, and until when.
    stains: VecDeque<([f32; 2], f32, DecalId)>,
}

impl Decals {
    /// With decals: the list upload; `None` without (`decals=0`).
    pub fn declare<M>(g: &mut Graph<M>, env: &Env) -> Option<Self> {
        let capacity: u32 = env.setting_or("decals", 0);
        if capacity == 0 {
            return None;
        }
        let bytes = buffer_words(capacity) as u64 * 4;
        let list = g.buffer(
            "decals.list",
            bytes,
            vk::BUFFER_STORAGE | vk::BUFFER_TRANSFER_DST,
            Class::State,
        );
        let patches = g.buffer("decals.patches", bytes, vk::BUFFER_TRANSFER_SRC, Class::Upload);
        let debug = env.setting_or("decals.debug", 0);
        let mut set = DecalSet::new(capacity);
        set.set_debug(debug);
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
            set,
            list,
            patches,
            copies: Vec::new(),
            debug,
            scars,
            pending: parse_decals(env.setting("decals.place").unwrap_or_default()),
            live: None,
            burns: VecDeque::new(),
            stains: VecDeque::new(),
        })
    }

    /// Keep the previous declaration's live and pending decals (master
    /// kept its set across the renderer's re-creation); the list is
    /// written again.
    pub fn carry(&mut self, old: Decals) {
        if old.set.capacity == self.set.capacity {
            self.set = old.set;
            self.set.set_debug(self.debug);
            self.set.rewrite();
            self.burns = old.burns;
            self.stains = old.stains;
        }
        self.pending = old.pending;
    }

    /// Every decal goes, those not placed yet too.
    pub fn clear(&mut self) {
        self.set = DecalSet::new(self.set.capacity as u32);
        self.set.set_debug(self.debug);
        self.pending.clear();
        self.burns.clear();
        self.stains.clear();
    }

    /// Place a decal at effect time `time` (the frame's `lod[1]`); its id
    /// removes it early. `None` without capacity.
    pub fn add(&mut self, decal: Decal, time: f32) -> Option<DecalId> {
        self.set.insert(decal, time)
    }

    /// Remove a placed decal ([`DecalSet::insert`]'s id); false if it is
    /// gone already.
    pub fn remove(&mut self, id: DecalId) -> bool {
        self.set.remove(id)
    }

    /// The `decals store` pass: this frame's changes copied into the list
    /// (no commands, so skipped, when nothing changed).
    pub fn store_pass<M>(&self) -> Pass<M> {
        Pass::transfer("decals store")
            .transfer_src(self.patches)
            .transfer_dst(self.list)
    }

    pub fn record_store(&self, r: &mut Recorder<'_>) {
        for &(from, to, size) in &self.copies {
            r.copy(self.patches, from, self.list, to, size);
        }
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

    /// What a laser burnt, from one place to another: a dark mark that glows
    /// as it cools, in the place of the one it names. The oldest of them make
    /// room ([`MOST_BURNS`]).
    pub fn burn(&mut self, m: &crate::flares::Mark, time: f32) {
        if let Some(key) = m.instead
            && let Some(k) = self.burns.iter().rposition(|b| b.0 == key)
            && let Some((_, id)) = self.burns.remove(k)
        {
            self.set.remove(id);
        }
        if self.burns.len() == MOST_BURNS
            && let Some((_, id)) = self.burns.pop_front()
        {
            self.set.remove(id);
        }
        let (middle, way) = ((m.from + m.to) * 0.5, m.to - m.from);
        let long = way.length();
        // Along its way; one that went nowhere, any way round.
        let angle = match long > 0.2 * m.radius {
            true => way.y.atan2(way.x),
            false => (m.seed & 0xffff) as f32 / 65535.0 * core::f32::consts::TAU,
        };
        let decal = Decal {
            half: [m.radius + 0.5 * long, m.radius],
            angle,
            opacity: 0.65,
            fade_in: 0.0,
            life: m.stays.max(0.1),
            fade_out: 0.5 * m.stays.max(0.1),
            glow: m.glow,
            glow_life: m.cools,
            blend: Blend::Burn,
            relief: Relief::World(0.0),
            ..Decal::scorch(middle.to_array(), m.radius, m.seed)
        };
        if let Some(id) = self.set.insert(decal, time) {
            self.burns.push_back((m.key, id));
        }
    }

    /// Something wet fell at `pos`. Where two lie already it adds nothing, and
    /// the oldest of them make room ([`MOST_STAINS`]).
    pub fn stain(&mut self, pos: [f32; 2], s: crate::effects::Stain, seed: u32, time: f32) {
        while self.stains.front().is_some_and(|s| s.1 <= time) {
            self.stains.pop_front();
        }
        let near = |p: &[f32; 2]| (p[0] - pos[0]).hypot(p[1] - pos[1]) < 0.5 * s.radius;
        if self.stains.iter().filter(|s| near(&s.0)).count() >= 2 {
            return;
        }
        if self.stains.len() == MOST_STAINS
            && let Some((_, _, id)) = self.stains.pop_front()
        {
            self.set.remove(id);
        }
        let color = s
            .color
            .iter()
            .fold(0, |c, v| c << 8 | (v.clamp(0.0, 1.0).sqrt() * 255.0) as u32);
        let decal = Decal {
            layer: color,
            opacity: 1.0,
            fade_in: 0.5,
            life: s.life,
            fade_out: 0.4 * s.life,
            glow: (seed >> 8 & 0xffff) as f32 / 65535.0,
            blend: Blend::Stain,
            relief: Relief::World(0.0),
            ..Decal::scorch(pos, s.radius, seed)
        };
        if let Some(id) = self.set.insert(decal, time) {
            self.stains.push_back((pos, time + s.life, id));
        }
    }

    /// Place the pending decals, expire the ended ones, write the list
    /// when it changed, and pick the terrain's pipeline.
    pub fn update(&mut self, c: &Config, f: &FrameData, up: &mut Uploads) {
        let time = f.lod[1];
        if f.flags & FRAME_STATE_FRESH != 0 {
            self.set.rewrite();
        }
        let relief = &c.relief;
        self.set
            .set_check_overlap(relief.mode == RELIEF_RCSM && relief.overlap == OVERLAP_NORMAL_FALLBACK);
        for decal in self.pending.drain(..) {
            self.set.insert(decal, time);
        }
        self.set.expire(time);
        // The words that changed, into this frame's patches.
        self.copies.clear();
        let runs = self.set.take_changes();
        if !runs.is_empty() {
            let words = self.set.words();
            let mut patch = Vec::with_capacity(runs.iter().map(|r| r.1).sum());
            for (at, n) in runs {
                self.copies.push((patch.len() as u64 * 4, at as u64 * 4, n as u64 * 4));
                patch.extend_from_slice(&words[at..at + n]);
            }
            up.write_pod(self.patches, 0, &patch);
        }
        let g = &c.ground;
        let heights = (g.height_offset, g.height_offset + g.height_scale);
        let on_screen = self
            .set
            .any_in_view(&frustum_planes(crate::frame::mat(&f.view_proj)), heights);
        self.live = (self.debug != 0 || on_screen).then_some(relief.mode);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small deterministic generator.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 40) as f32 / (1u64 << 24) as f32
        }
    }

    fn decal(rng: &mut Rng, spread: f32, lasting: bool) -> Decal {
        let mut d = Decal::scar(
            [rng.next() * spread, rng.next() * spread],
            1.0 + 9.0 * rng.next(),
            (rng.next() * 1e6) as u32,
            200.0,
            0,
            Blend::Modulate,
        );
        // Lives from none to a few frames, so ends fall between others.
        d.life = if lasting {
            0.0
        } else {
            [0.0, 0.05, 0.2, 1.0][(rng.next() * 4.0) as usize % 4]
        };
        d.fade_out = 0.01;
        if rng.next() < 0.2 {
            d.relief = Relief::World(0.0);
        }
        d
    }

    /// What the shader reads, bucket by bucket: the records of the decals
    /// it lists, in order.
    fn shown(words: &[u32]) -> Vec<Vec<Vec<u32>>> {
        let mask = words[0] as usize;
        let cap = words[3] as usize;
        let buckets_at = HEADER_WORDS + DECAL_WORDS * cap;
        let index_at = buckets_at + mask + 1;
        (0..=mask)
            .map(|b| {
                let entry = words[buckets_at + b];
                let (first, count) = ((entry >> 8) as usize, (entry & 255) as usize);
                let list = index_at + arena_words(first);
                if count > UNMASKED {
                    // Check the masks in the patched copy, including unused
                    // bits in the last group after removals or evictions.
                    for start in (0..count).step_by(GROUP) {
                        let group = list + arena_words(start);
                        let mut masks = [0u32; SUBCELLS];
                        for bit in 0..GROUP.min(count - start) {
                            let at = HEADER_WORDS + DECAL_WORDS * words[group + bit] as usize;
                            let f = |i: usize| f32::from_bits(words[at + i]);
                            let cells = subcells([f(0), f(1), f(2).hypot(f(3))]);
                            for (cell, mask) in masks.iter_mut().enumerate() {
                                if cells & (1 << cell) != 0 {
                                    *mask |= 1 << bit;
                                }
                            }
                        }
                        assert_eq!(words[group + GROUP..group + GROUP + SUBCELLS], masks);
                    }
                }
                (0..count)
                    .map(|i| {
                        let group = list + arena_words(i / GROUP * GROUP);
                        let at = HEADER_WORDS + DECAL_WORDS * words[group + i % GROUP] as usize;
                        words[at..at + DECAL_WORDS].to_vec()
                    })
                    .collect()
            })
            .collect()
    }

    /// Master's full rebuild, as the shader would read it: per bucket the
    /// newest [`MAX_PER_CELL`] live decals, oldest first; each record's
    /// clearance the least gap to any other decal with relief.
    fn expected(set: &DecalSet) -> Vec<Vec<Vec<u32>>> {
        let mut live: Vec<(u32, Placed)> = set
            .slots
            .iter()
            .enumerate()
            .filter_map(|(i, p)| p.map(|p| (i as u32, p)))
            .collect();
        live.sort_by_key(|(_, p)| p.seq);
        let record = |slot: u32, p: &Placed| {
            let mut words = p.words.to_vec();
            if set.check_overlap {
                let c = if p.has_relief() {
                    live.iter()
                        .filter(|(o, q)| *o != slot && q.has_relief())
                        .fold(GRID_CELL, |c, (o, _)| c.min(set.distance(slot, *o)))
                } else {
                    GRID_CELL
                };
                words[16] = c.to_bits();
            }
            words
        };
        (0..set.buckets.len())
            .map(|b| {
                let listed: Vec<Vec<u32>> = live
                    .iter()
                    .filter(|(_, p)| p.buckets[..p.n_buckets as usize].contains(&(b as u32)))
                    .map(|(slot, p)| record(*slot, p))
                    .collect();
                listed[listed.len() - listed.len().min(MAX_PER_CELL)..].to_vec()
            })
            .collect()
    }

    /// Run `frames` frames of inserts, expiries and removals; after each,
    /// a copy patched only from [`DecalSet::take_changes`] must equal the
    /// set's words, and read as master's rebuild. Returns the set and the
    /// most decals one bucket held.
    fn run(
        mut set: DecalSet,
        rng: &mut Rng,
        frames: usize,
        per_frame: usize,
        spread: f32,
        lasting: bool,
        overlap: impl Fn(usize) -> bool,
    ) -> (DecalSet, usize) {
        let mut crowd = 0;
        let mut gpu = vec![0u32; set.words().len()];
        let mut ids = Vec::new();
        for frame in 0..frames {
            let time = frame as f32 * 0.02;
            set.set_check_overlap(overlap(frame));
            for _ in 0..per_frame {
                ids.extend(set.insert(decal(rng, spread, lasting), time));
            }
            if rng.next() < 0.3 && !ids.is_empty() {
                let id = ids.swap_remove((rng.next() * ids.len() as f32) as usize % ids.len());
                set.remove(id);
            }
            set.expire(time);
            for (at, n) in set.take_changes() {
                gpu[at..at + n].copy_from_slice(&set.words()[at..at + n]);
            }
            assert_eq!(gpu, set.words(), "frame {frame}: the patched copy");
            assert_eq!(
                shown(&gpu),
                expected(&set),
                "frame {frame}: the list as the shader reads it"
            );
            crowd = crowd.max(set.buckets.iter().map(|b| b.slots.len()).max().unwrap_or(0));
        }
        (set, crowd)
    }

    #[test]
    fn subcells_wrap_and_cover_the_bounding_circle() {
        assert_eq!(subcells([2.0, 6.0, 1.0]), 1 << 8);
        assert_eq!(subcells([0.0, 0.0, 1.0]), 0x8100_0000_0000_0081);
        assert_eq!(subcells([-2.0, -2.0, 1.0]), 1 << 63);
        assert_eq!(subcells([4.0, 4.0, MAX_RADIUS]), u64::MAX);
        // The map limit is 8192 cells of 8 m. Exercise adjacent floats
        // on both sides of the last interior subcell boundary too.
        let edge = 65_536.0_f32;
        let last = edge - 4.0;
        for x in [
            -32.0,
            -8.25,
            0.0,
            7.9999,
            31.5,
            8192.0,
            last.next_down(),
            last,
            last.next_up(),
            edge.next_down(),
            edge,
        ] {
            for r in [0.001, 1.0, 4.0, 8.0, 12.0, MAX_RADIUS] {
                let mask = subcells([x, -x, r]);
                for i in 0..360 {
                    let (s, c) = (i as f32).to_radians().sin_cos();
                    let cell = |v: f32| (v / 4.0).floor() as i32 & 7;
                    let bit = cell(x + c * r) + 8 * cell(-x + s * r);
                    assert_ne!(mask & (1 << bit), 0);
                }
            }
        }
    }

    #[test]
    fn appends_reuse_the_prefix_and_refresh_stale_masks() {
        let mut set = DecalSet::new(64);
        let add = |s: &mut DecalSet, x| s.insert(Decal::scorch([x, 4.0], 1.0, 0), 0.0).unwrap();
        let mut gpu = vec![0; set.words().len()];
        let mut flush = |s: &mut DecalSet| {
            let runs = s.take_changes();
            for &(at, n) in &runs {
                gpu[at..at + n].copy_from_slice(&s.words()[at..at + n]);
            }
            assert_eq!(shown(&gpu), expected(s));
            runs
        };
        for _ in 0..16 {
            add(&mut set, 4.0);
        }
        let last = add(&mut set, 12.0);
        flush(&mut set);
        assert!(set.remove(last));
        flush(&mut set);
        add(&mut set, 20.0);
        flush(&mut set);
        for _ in 17..35 {
            add(&mut set, 28.0);
        }
        flush(&mut set);
        let at = set.arena.0 + arena_words(set.buckets[0].block.unwrap().0 as usize) + arena_words(GROUP);
        add(&mut set, 4.0);
        add(&mut set, 12.0);
        let runs = flush(&mut set);
        assert!(runs.contains(&(at + 3, 2)));
        assert!(runs.contains(&(at + GROUP, SUBCELLS)));
    }

    #[test]
    fn patches_keep_the_list_as_masters_rebuild() {
        run(DecalSet::new(64), &mut Rng(1), 120, 3, 300.0, false, |_| false);
    }

    #[test]
    fn the_oldest_make_room_and_crowded_cells_show_the_newest() {
        // Lasting decals in one cell: past the 255 a bucket shows; the
        // capacity evicts the oldest.
        let (set, crowd) = run(DecalSet::new(300), &mut Rng(2), 60, 8, 20.0, true, |_| false);
        assert!(crowd > MAX_PER_CELL, "a bucket held {crowd}");
        // Full (the oldest evicted), less a removal after the last insert.
        assert!(set.len() >= 299, "{} live", set.len());
    }

    #[test]
    fn clearances_follow_inserts_removals_and_the_policy() {
        run(DecalSet::new(96), &mut Rng(3), 150, 2, 120.0, false, |frame| {
            frame % 50 < 35
        });
    }

    #[test]
    fn a_full_arena_is_packed_again() {
        let mut set = DecalSet::new(128);
        // An arena too small for the growth's free blocks.
        set.arena.1 = 128 * CELLS_PER_DECAL / 2;
        let (set, _) = run(set, &mut Rng(4), 200, 4, 200.0, true, |_| false);
        assert!(set.packs > 0, "the arena was packed");
    }

    #[test]
    fn eviction_takes_the_oldest_live_decal_after_trims() {
        let mut set = DecalSet::new(8);
        let mut rng = Rng(6);
        let mut add = |set: &mut DecalSet| set.insert(decal(&mut rng, 50.0, true), 0.0).unwrap();
        let kept: Vec<DecalId> = (0..4).map(|_| add(&mut set)).collect();
        // Removed decals leave stale entries until a trim drops them.
        for _ in 0..200 {
            let id = add(&mut set);
            set.remove(id);
        }
        assert!(set.order.len() <= 2 * 8 + 64 + 1, "trimmed: {}", set.order.len());
        for _ in 0..4 {
            add(&mut set);
        }
        add(&mut set);
        assert!(!set.remove(kept[0]), "the oldest made room");
        assert!(set.remove(kept[1]), "the next oldest stayed");
    }

    #[test]
    fn a_removed_decal_stays_removed() {
        let mut set = DecalSet::new(8);
        let mut rng = Rng(5);
        let a = set.insert(decal(&mut rng, 10.0, false), 0.0).unwrap();
        assert!(set.remove(a));
        assert!(!set.remove(a));
        let b = set.insert(decal(&mut rng, 10.0, false), 0.0).unwrap();
        assert_eq!(b.slot, a.slot, "the slot is reused");
        assert!(!set.remove(a), "the old id does not reach the new decal");
        assert_eq!(set.len(), 1);
    }
}
