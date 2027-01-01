//! What stirs the water: explosions and units under way, as records in world
//! metres and seconds of the water clock.
//!
//! * [`Point`]: a bump of churn, whitewater or silt that drifts and spreads,
//!   and a blast's splash stamp.
//! * [`Ring`]: the waves a blast sends out, all of them in one record.
//! * [`Segment`]: a stretch of a unit's wake, between two places it passed.
//!
//! What a record is at any time is a closed form of it and the time
//! (`water_splat.vert`, `water_ring.vert`, `water_wake.vert`), so the GPU keeps
//! them and a frame uploads only what is new ([`Slots`]).

use crate::feed::{
    ATTR_CLASS, ATTR_PREV_ROT_X, ATTR_PREV_X, ATTR_PREV_Y, ATTR_RADIUS, ATTR_ROT_X, ATTR_VIEW, ATTR_WATER, ATTR_X,
    ATTR_Y, Feed, VIEW_SEEN,
};
use crate::units::Hull;
use glam::{Quat, Vec2, Vec3};
use std::array;
use std::f32::consts::TAU;

/// The most of each kind at once, and of units under way.
pub const MAX_POINTS: usize = 32_768;
pub const MAX_RINGS: usize = 4_096;
pub const MAX_SEGMENTS: usize = 131_072;
pub const MAX_HEADS: usize = 16_384;
pub const POINT_WORDS: usize = 20;
pub const RING_WORDS: usize = 8;
pub const SEGMENT_WORDS: usize = 20;

pub type Point = [f32; POINT_WORDS];
pub type Ring = [f32; RING_WORDS];
pub type Segment = [f32; SEGMENT_WORDS];

/// Metres per raw unit of a splash stamp (`water_blur.comp` HEIGHT_SCALE).
const HEIGHT_SCALE: f32 = 2.0;
const G: f32 = 9.81;
/// Seconds a blast's ring waves and its churned water last, at a radius of
/// [`BLAST_RADIUS`].
const RING_LIFE: f32 = 11.0;
const BOIL_LIFE: f32 = 16.0;
const BLAST_RADIUS: f32 = 5.0;
/// Bumps of churned water a blast leaves; one under [`SMALL_BLAST`] metres.
const BOIL: u32 = 9;
const SMALL_BLAST: f32 = 0.7;
/// A blast's silt lies this long.
const BLAST_SILT_LIFE: f32 = 18.0;

/// A wake reaches this many of its unit's radii behind it, and a stretch of it
/// is this many long at most.
pub const WAKE_RADII: f32 = 22.0;
pub const STRETCH_RADII: f32 = 2.0;
/// The same of a unit that only the far patch reaches, whose texels are coarser: with
/// the short ones a battle of 2,000 a side ran out of slots.
pub const FAR_STRETCH_RADII: f32 = 4.0 * STRETCH_RADII;
/// Silt stays up this many seconds.
const SILT_LIFE: f32 = 11.0;
/// Slower than this (m/s), a unit lays no wake.
const LEAST_SPEED: f32 = 0.6;
/// A wake goes on over ticks that no frame saw (the sim runs faster than the frames
/// come), up to this many seconds of them.
const LONGEST_GAP: f32 = 2.0;
/// A turn this far (its cosine) ends a stretch early.
const TURN: f32 = 0.94;
/// The same for the long ones: the cosine of 40 degrees. (Units in a crowd sway.)
const FAR_TURN: f32 = 0.766;
/// How high a unit's waves are, a share of its radius (`water_silt.frag`).
const WAVE_HEIGHT: f32 = 0.32;

fn hash(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

fn hash01(i: u32, salt: u32) -> f32 {
    (hash(i.wrapping_mul(2_654_435_761) ^ salt.wrapping_mul(2_246_822_519).wrapping_add(1)) & 0xffff) as f32 / 65535.0
}

/// Records in a ring of slots, as the GPU's buffer has them: a new one takes the
/// next slot, and those from `tail` to `head` are drawn (the dead among them
/// draw nothing).
pub struct Slots<const W: usize> {
    words: Vec<[f32; W]>,
    ends: Vec<f32>,
    head: u64,
    tail: u64,
    /// Those from here on are not on the GPU yet.
    fresh: u64,
    /// Live ones that had to make room, since the start.
    pub evicted: u64,
}

impl<const W: usize> Slots<W> {
    fn new(capacity: usize) -> Self {
        Self {
            words: vec![[0.0; W]; capacity],
            ends: vec![0.0; capacity],
            head: 0,
            tail: 0,
            fresh: 0,
            evicted: 0,
        }
    }

    fn capacity(&self) -> u64 {
        self.words.len() as u64
    }

    pub fn len(&self) -> usize {
        (self.head - self.tail) as usize
    }

    /// How much of a new record's life it gets: less when the slots run out, so
    /// that a great battle's waves are shorter and none is cut off.
    fn share(&self) -> f32 {
        let used = self.len() as f32 / self.capacity() as f32;
        (1.0 - (used - 0.5) / 0.45).clamp(0.12, 1.0)
    }

    fn push(&mut self, words: [f32; W], end: f32) {
        if self.head - self.tail == self.capacity() {
            self.tail += 1;
            self.evicted += 1;
        }
        let at = (self.head % self.capacity()) as usize;
        (self.words[at], self.ends[at]) = (words, end);
        self.head += 1;
    }

    /// The dead at the tail go.
    fn expire(&mut self, time: f32) {
        while self.tail < self.head && self.ends[(self.tail % self.capacity()) as usize] <= time {
            self.tail += 1;
        }
    }

    fn clear(&mut self) {
        self.tail = self.head;
    }

    /// Where the drawn ones start, and how many they are (they wrap round).
    pub fn drawn(&self) -> [u32; 2] {
        [(self.tail % self.capacity()) as u32, self.len() as u32]
    }

    /// Hand what the GPU lacks to `write` (the slot, the records from it on);
    /// `whole`: it has lost them all.
    pub fn upload(&mut self, whole: bool, mut write: impl FnMut(usize, &[[f32; W]])) {
        let from = if whole { self.tail } else { self.fresh.max(self.tail) };
        self.fresh = self.head;
        let (at, n) = ((from % self.capacity()) as usize, (self.head - from) as usize);
        let first = n.min(self.words.len() - at);
        if first > 0 {
            write(at, &self.words[at..at + first]);
        }
        if n > first {
            write(0, &self.words[..n - first]);
        }
    }
}

/// A unit under way in the water: the stretch of its wake it is laying.
#[derive(Clone, Copy, Debug)]
struct Track {
    entity: u64,
    from: Mark,
    end: Mark,
    radius: f32,
    /// How far ahead of its place its bow is, metres.
    bow: f32,
}

/// A place on a wake.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Mark {
    at: Vec2,
    way: Vec2,
    time: f32,
    speed: f32,
    /// How high its waves are, metres, and how much silt it stirs up, 0 to 1.
    wave: f32,
    silt: f32,
}

/// The stretch between two marks.
fn segment(a: &Mark, b: &Mark, radius: f32, bow: f32, seed: f32, share: f32) -> Segment {
    [
        a.at.x, a.at.y, b.at.x, b.at.y, a.way.x, a.way.y, b.way.x, b.way.y, a.time, b.time, a.speed, b.speed, a.wave,
        b.wave, a.silt, b.silt, radius, seed, share, bow,
    ]
}

/// How long the stretch from `a` on shows.
fn segment_life(a: &Mark, radius: f32, share: f32) -> f32 {
    let wave = WAKE_RADII * radius / a.speed.max(LEAST_SPEED);
    let silt = if a.silt > 0.0 { SILT_LIFE } else { 0.0 };
    // (The wave runs ahead of the mark by the unit's bow: a second more.)
    wave.max(silt) * share + 1.0
}

/// The way a unit turned by `rot` points, on the ground (of length 1).
fn facing(rot: [f32; 4]) -> Vec2 {
    let ahead = Quat::from_array(rot) * Vec3::X;
    Vec2::new(ahead.x, ahead.z).try_normalize().unwrap_or(Vec2::X)
}

/// How much of its bow wave a hull of `radius` has that goes `on` metres ahead
/// while it turns by `turned` radians, 0 to 1: on the spot it parts no water.
/// (And where its turning circle is no wider than its wake, the stretches of that
/// would lie across each other.)
fn parted(on: f32, turned: f32, radius: f32) -> f32 {
    let circle = on.max(0.0) / turned.abs().max(1e-5);
    ((circle / radius - 0.5) / 1.5).clamp(0.0, 1.0)
}

/// What a unit of `radius` at `speed` does to water `depth` deep: how high its
/// waves are and how much silt it stirs. `floats`: it is on the surface.
pub fn stirs(radius: f32, speed: f32, depth: f32, floats: bool) -> (f32, f32) {
    // (What one afloat stands on is the water's surface: no depth.)
    if !floats && depth <= 0.05 || speed < LEAST_SPEED {
        return (0.0, 0.0);
    }
    let fast = (speed / 10.0).clamp(0.2, 1.3);
    // It is some two radii tall: over its head the surface hardly moves.
    // (A hull is far narrower than the circle it steers by: with waves of a
    // walker's height its own wake washed over its deck.)
    let draft = if floats { 0.1 } else { (depth / radius).min(1.0) };
    let over = if floats { 0.0 } else { (depth / radius - 2.0).max(0.0) };
    let wave = WAVE_HEIGHT * radius * fast * draft.sqrt() * (-1.6 * over).exp();
    let silt = if floats {
        0.0
    } else {
        (0.45 + 0.4 * fast).min(1.0) * (depth / 0.4).min(1.0)
    };
    (wave, silt)
}

/// The live sources and what made them.
pub struct Sources {
    pub points: Slots<POINT_WORDS>,
    pub rings: Slots<RING_WORDS>,
    pub segments: Slots<SEGMENT_WORDS>,
    /// The stretches still being laid, one a unit, made anew every tick.
    pub heads: Vec<Segment>,
    pub heads_new: bool,
    tracks: Vec<Track>,
    next: Vec<Track>,
    /// The feed's observer and tick the last wakes were laid for.
    last: Option<(u32, u64)>,
}

impl Default for Sources {
    fn default() -> Self {
        Self {
            points: Slots::new(MAX_POINTS),
            rings: Slots::new(MAX_RINGS),
            segments: Slots::new(MAX_SEGMENTS),
            heads: Vec::new(),
            heads_new: false,
            tracks: Vec::new(),
            next: Vec::new(),
            last: None,
        }
    }
}

impl Sources {
    /// Whether anything churns the water or has stirred up its bed.
    pub fn stirred(&self) -> bool {
        self.points.len() + self.segments.len() + self.heads.len() > 0
    }

    /// A detonation of crater radius `radius` at `at` on the water, at water
    /// clock `time`, scaled by Froude (lengths as R, times as sqrt(R / g)): the
    /// splash stamp (cavity, collapse, jet), its ring waves, and the churned
    /// water, white as what was thrown up falls back. The spray in the air is
    /// particles.
    pub fn blast(&mut self, at: [f32; 2], radius: f32, time: f32, seed: u32) {
        let at = Vec2::from_array(at);
        let r = radius.clamp(0.1, 12.0);
        let t = (r / G).sqrt();
        let k = r / BLAST_RADIUS;
        // Position, velocity | way, birth, life | amplitude, radius, churn, foam
        // | grow, arc, half, spread | kind, T, silt.
        let mut splash = [0.0; POINT_WORDS];
        (splash[0], splash[1], splash[4]) = (at.x, at.y, 1.0);
        (splash[6], splash[7]) = (time, 6.0 * t);
        (splash[8], splash[9]) = (0.5 * r / HEIGHT_SCALE, 2.0 * r);
        (splash[14], splash[16], splash[17]) = (1.0, 1.0, t);
        self.points.push(splash, time + 6.0 * t);

        let share = self.points.share();
        let small = r < SMALL_BLAST;
        let count = if small { 1 } else { BOIL };
        let phase = TAU * hash01(seed, 7);
        for i in 0..count {
            let (h1, h2) = (hash01(seed ^ i, 17), hash01(seed ^ i, 29));
            // The first in the middle, the rest round it.
            let out = if i == 0 { 0.0 } else { r * (0.7 + 0.7 * h2) };
            let a = phase + TAU * (i as f32 + 0.6 * h1) / count as f32;
            let way = Vec2::new(a.cos(), a.sin());
            let drift = (way * (0.35 + 0.3 * h1) + way.perp() * (0.5 * h2 - 0.2)) * k.sqrt();
            let p = at + way * out;
            let life = BOIL_LIFE * k.sqrt().clamp(0.2, 1.3) * share;
            let birth = time + t * (0.8 + 1.8 * if i == 0 { 1.0 } else { 0.5 * h1 });
            let mut b = [0.0; POINT_WORDS];
            (b[0], b[1], b[2], b[3]) = (p.x, p.y, drift.x, drift.y);
            (b[4], b[5], b[6], b[7]) = (way.x, way.y, birth, life.max(BLAST_SILT_LIFE * share));
            (b[9], b[10], b[11]) = ((0.75 + 0.5 * h2) * r, 0.5, 0.42);
            (b[14], b[15]) = (life.min(6.0), k.min(1.0));
            b[18] = if small { 0.15 } else { 0.4 };
            self.points.push(b, birth + b[7]);
        }
        if r < 0.25 {
            return;
        }
        let life = RING_LIFE * k.sqrt().clamp(0.35, 1.3) * self.rings.share();
        self.rings.push(
            [at.x, at.y, time + 0.35 * t, r, 0.2 * r, life, phase, 0.0],
            time + 0.35 * t + life,
        );
    }

    /// The wakes of the units in `feed` the observer owns or sees, once a tick,
    /// where they show (`stretch`: how long the stretches there are, in radii, 0: none
    /// are laid): `hulls` says which classes are on the
    /// surface, the rest walk the bed, and where their bows are; `level` is the water's. The frame draws
    /// `alpha` of a tick of `dt` seconds after the tick's start at `time`. Then
    /// the dead go. A new observer starts with still water.
    pub fn update(
        &mut self,
        feed: &Feed,
        hulls: &[Hull],
        level: f32,
        stretch: impl Fn(Vec2) -> f32,
        (time, alpha, dt): (f32, f32, f32),
    ) {
        self.heads_new = false;
        if feed.tick != 0 && self.last.map(|l| l.1) != Some(feed.tick) {
            let known = self.last.filter(|l| l.0 == feed.observer);
            if known.is_none() {
                self.points.clear();
                self.rings.clear();
                self.segments.clear();
            }
            // Several ticks since the last frame: the units went on for that long.
            let gap = known.and_then(|l| feed.tick.checked_sub(l.1)).map(|n| n as f32 * dt);
            match gap {
                Some(gap) if gap <= LONGEST_GAP => {}
                // What they had laid stays.
                Some(_) => {
                    let share = self.segments.share();
                    for t in std::mem::take(&mut self.tracks) {
                        self.close(t, share);
                    }
                }
                None => self.tracks.clear(),
            }
            self.last = Some((feed.observer, feed.tick));
            self.lay(feed, hulls, level, stretch, (time - alpha * dt, dt, gap.unwrap_or(dt)));
        }
        self.points.expire(time);
        self.rings.expire(time);
        self.segments.expire(time);
    }

    /// The tick that starts at `start` and lasts `dt`, `gap` seconds after the last one laid.
    fn lay(
        &mut self,
        feed: &Feed,
        hulls: &[Hull],
        level: f32,
        stretch: impl Fn(Vec2) -> f32,
        (start, dt, gap): (f32, f32, f32),
    ) {
        self.heads.clear();
        self.heads_new = true;
        self.next.clear();
        let c = &feed.columns;
        let f = |attr: usize, row: usize| f32::from_bits(c[attr][row]);
        // Both ascend by entity.
        let mut old = 0;
        let share = self.segments.share();
        // (`c` is indexed by column, then by row.)
        #[allow(clippy::needless_range_loop)]
        for row in 0..feed.len() {
            let ground = feed.ground[row];
            if c[ATTR_VIEW][row] > VIEW_SEEN || feed.dying[row] || f(ATTR_WATER, row) > 0.0 {
                continue;
            }
            let Hull { floats, bow, .. } = hulls.get(c[ATTR_CLASS][row] as usize).copied().unwrap_or_default();
            // (One afloat stands at the water's level.)
            if floats && ground > level + 0.05 || !floats && (ground.is_nan() || ground >= level) {
                continue;
            }
            let now = Vec2::new(f(ATTR_X, row), f(ATTR_Y, row));
            let was = Vec2::new(f(ATTR_PREV_X, row), f(ATTR_PREV_Y, row));
            let path = now - was;
            let moved = path.length() / dt;
            // A walker goes where its wake says. A hull turns more slowly than it
            // changes its way, and parts the water only with its bow: it is the
            // way it points that counts, and how fast it goes that way.
            let radius = f(ATTR_RADIUS, row).clamp(0.8, 35.0);
            let (way, speed, parts) = match floats {
                true => {
                    let points = |attr: usize| facing(array::from_fn(|k| f(attr + k, row)));
                    let (ahead, before) = (points(ATTR_ROT_X), points(ATTR_PREV_ROT_X));
                    let on = path.dot(ahead);
                    (ahead, on / dt, parted(on, before.angle_to(ahead), radius))
                }
                false => (path.normalize_or_zero(), moved, 1.0),
            };
            let longest = stretch(now);
            if speed < LEAST_SPEED || longest <= 0.0 {
                continue;
            }
            let entity = feed.entities[row];
            let (wave, silt) = stirs(radius, speed, level - ground, floats);
            let wave = wave * parts;
            let mark = |at: Vec2, time: f32| Mark {
                at,
                way,
                time,
                speed,
                wave,
                silt,
            };
            let end = mark(now, start + dt);
            while old < self.tracks.len() && self.tracks[old].entity < entity {
                self.close(self.tracks[old], share);
                old += 1;
            }
            let known = self.tracks.get(old).copied().filter(|t| t.entity == entity);
            old += usize::from(known.is_some());
            // (Further than it can have gone: it was carried, and its wake ends where it was.)
            let went_on = |t: &Track| now.distance(t.end.at) <= 2.0 * moved.max(t.end.speed) * gap;
            let mut from = match known {
                Some(t) if went_on(&t) => t.from,
                // (It comes into the water, or into sight: from nothing.)
                _ => Mark {
                    wave: 0.0,
                    silt: 0.0,
                    ..mark(was, start)
                },
            };
            if let Some(t) = known.filter(|t| !went_on(t)) {
                self.close(t, share);
            }
            let seed = hash01(entity as u32, 5);
            let long = from.at.distance(end.at) >= longest * radius;
            let track = Track {
                entity,
                from,
                end,
                radius,
                bow: bow * radius,
            };
            let turn = if longest > STRETCH_RADII { FAR_TURN } else { TURN };
            if long || from.way.dot(end.way) < turn {
                self.close(track, share);
                from = end;
            } else if self.heads.len() < MAX_HEADS {
                self.heads.push(segment(&from, &end, radius, track.bow, seed, share));
            }
            self.next.push(Track { from, ..track });
        }
        while old < self.tracks.len() {
            self.close(self.tracks[old], share);
            old += 1;
        }
        std::mem::swap(&mut self.tracks, &mut self.next);
    }

    /// The stretch `t` was laying is done: its unit is a stretch further, or it
    /// stopped, left the water or went out of sight.
    fn close(&mut self, t: Track, share: f32) {
        if t.end.time <= t.from.time {
            return;
        }
        let life = segment_life(&t.from, t.radius, share);
        let words = segment(&t.from, &t.end, t.radius, t.bow, hash01(t.entity as u32, 5), share);
        self.segments.push(words, t.end.time + life);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::feed::ATTRIBUTE_COUNT;

    const DT: f32 = 1.0 / 30.0;

    /// Unit 7, of radius 2 m, that went from `was` to `now` in tick `tick`, on
    /// ground at `ground`.
    fn walks(tick: u64, was: [f32; 2], now: [f32; 2], ground: f32) -> Feed {
        let mut feed = Feed::default();
        (feed.tick, feed.observer) = (tick, 1);
        let mut words = [0u32; ATTRIBUTE_COUNT];
        for (k, v) in [
            (ATTR_PREV_X, was[0]),
            (ATTR_PREV_Y, was[1]),
            (ATTR_X, now[0]),
            (ATTR_Y, now[1]),
            (ATTR_RADIUS, 2.0),
        ] {
            words[k] = v.to_bits();
        }
        for (c, w) in feed.columns.iter_mut().zip(words) {
            c.push(w);
        }
        feed.entities.push(7);
        feed.shown.push(crate::feed::Shown::Own);
        feed.dying.push(false);
        feed.ground.push(ground);
        feed
    }

    /// `ticks` ticks of it at `speed` m/s along x, in water that stands at 10 m.
    fn walk(s: &mut Sources, from: u64, ticks: u64, speed: f32, ground: f32) {
        for k in from..from + ticks {
            let x = |k: u64| k as f32 * speed * DT;
            let feed = walks(k, [x(k - 1), 0.0], [x(k), 0.0], ground);
            s.update(
                &feed,
                &[Hull::default()],
                10.0,
                |_| STRETCH_RADII,
                (k as f32 * DT, 0.0, DT),
            );
        }
    }

    #[test]
    fn a_wader_lays_one_wake_in_stretches_that_meet() {
        let mut s = Sources::default();
        walk(&mut s, 1, 55, 6.0, 9.0);
        // 11 m of path, in stretches of two radii, and the one being laid.
        assert_eq!((s.segments.len(), s.heads.len()), (2, 1));
        let (a, b, head) = (s.segments.words[0], s.segments.words[1], s.heads[0]);
        assert_eq!((a[2], a[9]), (b[0], b[8]), "one ends where and when the next starts");
        assert_eq!((b[2], b[9]), (head[0], head[8]));
        assert_eq!(a[12], 0.0, "it comes up from nothing");
        assert!(b[12] > 0.1 && b[14] > 0.5, "waves and silt: {b:?}");
        // It stops: what it was laying is closed, and in time all of it goes.
        walk(&mut s, 56, 1, 0.0, 9.0);
        assert_eq!((s.segments.len(), s.heads.len()), (3, 0));
        s.update(
            &Feed::default(),
            &[Hull::default()],
            10.0,
            |_| STRETCH_RADII,
            (60.0, 0.0, DT),
        );
        assert_eq!(s.segments.len(), 0);
    }

    #[test]
    fn a_far_unit_lays_long_stretches_and_small_turns_do_not_end_them() {
        // It sways by 25 degrees every fifth of a second.
        let lays = |longest: f32| {
            let mut s = Sources::default();
            let mut was = [0.0, 0.0];
            for k in 1..=300 {
                let side = if k / 6 % 2 == 0 { 0.22 } else { -0.22 };
                let now = [was[0] + 6.0 * DT, was[1] + side * 6.0 * DT];
                s.update(
                    &walks(k, was, now, 9.0),
                    &[Hull::default()],
                    10.0,
                    |_| longest,
                    (k as f32 * DT, 0.0, DT),
                );
                was = now;
            }
            s.segments.len()
        };
        // 61 m of path, in stretches of 16 m.
        assert_eq!(lays(FAR_STRETCH_RADII), 3);
        assert!(lays(STRETCH_RADII) > 40);
    }

    #[test]
    fn only_units_in_the_water_near_a_patch_and_in_sight_lay_wakes() {
        let lays = |change: &dyn Fn(&mut Feed), near: bool| {
            let mut s = Sources::default();
            let mut feed = walks(1, [0.0, 0.0], [0.3, 0.0], 9.0);
            change(&mut feed);
            s.update(
                &feed,
                &[
                    Hull::default(),
                    Hull {
                        floats: true,
                        ..Hull::default()
                    },
                ],
                10.0,
                |_| if near { STRETCH_RADII } else { 0.0 },
                (DT, 0.0, DT),
            );
            !s.heads.is_empty()
        };
        assert!(lays(&|_| (), true));
        assert!(!lays(&|_| (), false), "far from the patch");
        assert!(!lays(&|f| f.ground[0] = 10.5, true), "on land");
        assert!(!lays(&|f| f.ground[0] = f32::NAN, true), "its ground is not known");
        assert!(!lays(&|f| f.dying[0] = true, true), "dying");
        assert!(
            !lays(&|f| f.columns[ATTR_VIEW][0] = VIEW_SEEN + 1, true),
            "out of sight"
        );
        assert!(
            lays(&|f| (f.columns[ATTR_CLASS][0], f.ground[0]) = (1, 10.0), true),
            "afloat"
        );
    }

    #[test]
    fn the_wake_of_a_long_ship_starts_at_its_bow() {
        let mut s = Sources::default();
        let ship = Hull {
            floats: true,
            bow: 1.6,
            stern: 1.6,
        };
        for k in 1..=45 {
            let x = |k: u64| k as f32 * 6.0 * DT;
            let feed = walks(k, [x(k - 1), 0.0], [x(k), 0.0], 10.0);
            s.update(&feed, &[ship], 10.0, |_| STRETCH_RADII, (k as f32 * DT, 0.0, DT));
        }
        assert!(s.heads[0][13] > 0.1, "it makes waves: {:?}", s.heads[0]);
        // 1.6 radii of 2 m, in the stretch laid and in the one being laid.
        assert_eq!((s.segments.words[0][19], s.heads[0][19]), (3.2, 3.2));
    }

    /// The feed of a ship that went from `was` to `now` in `tick`, and turned
    /// from `a` to `b` radians.
    fn sails(tick: u64, was: [f32; 2], now: [f32; 2], (a, b): (f32, f32)) -> Feed {
        let mut feed = walks(tick, was, now, 10.0);
        for (attr, turn) in [(ATTR_PREV_ROT_X, a), (ATTR_ROT_X, b)] {
            // (Towards +y on the map, +z in the world, as the angle grows.)
            for (k, v) in Quat::from_rotation_y(-turn).to_array().into_iter().enumerate() {
                feed.columns[attr + k][0] = v.to_bits();
            }
        }
        feed
    }

    #[test]
    fn a_ships_wake_starts_at_its_bow_whichever_way_it_slides() {
        let ship = Hull {
            floats: true,
            bow: 1.6,
            stern: 1.6,
        };
        // Points by `turn` off +x, turning by `by` a tick, and goes along +x at 14 m/s.
        let lays = |turn: f32, by: f32| {
            let mut s = Sources::default();
            for k in 1..=10 {
                let x = |k: u64| k as f32 * 14.0 * DT;
                let feed = sails(k, [x(k - 1), 0.0], [x(k), 0.0], (turn - by, turn));
                s.update(&feed, &[ship], 10.0, |_| STRETCH_RADII, (k as f32 * DT, 0.0, DT));
            }
            s.heads.first().copied()
        };
        let straight = lays(0.0, 0.0).unwrap();
        let slides = lays(1.0, 0.0).unwrap();
        assert!(
            (slides[6] - 1f32.cos()).abs() < 1e-4 && (slides[7] - 1f32.sin()).abs() < 1e-4,
            "{slides:?}"
        );
        assert!(
            (slides[11] - 14.0 * 1f32.cos()).abs() < 0.01,
            "as fast as it goes ahead"
        );
        assert!(slides[13] < straight[13]);
        assert!(lays(1.6, 0.0).is_none(), "abeam it parts nothing");
        assert!(lays(3.0, 0.0).is_none(), "nor astern");
        // 0.5 rad/s is a circle of 28 m, 14 of its radii; on the spot there is no wave.
        assert_eq!(lays(0.0, 0.5 * DT).unwrap()[13], straight[13]);
        assert!(lays(1.4, 2.0 * DT).unwrap()[13] < 0.3 * straight[13]);
    }

    #[test]
    fn a_sim_faster_than_the_frames_lays_the_same_wake() {
        // One frame in every `every` ticks, for 20 s.
        let lays = |every: u64| {
            let mut s = Sources::default();
            for k in (every..=600).step_by(every as usize) {
                walk(&mut s, k, 1, 6.0, 9.0);
            }
            s
        };
        let slow = lays(1);
        for every in [2, 4, 8, 30] {
            let fast = lays(every);
            // Stretches that meet, from where it was first seen to where it is.
            let live = &fast.segments.words[..fast.segments.head as usize];
            assert!(live.len() >= 10, "{every}: {} stretches", live.len());
            for w in live.windows(2) {
                assert_eq!((w[0][2], w[0][9]), (w[1][0], w[1][8]), "every {every}");
            }
            let last = |s: &Sources| {
                s.heads
                    .first()
                    .copied()
                    .unwrap_or(s.segments.words[s.segments.head as usize - 1])
            };
            assert_eq!((last(&fast)[2], last(&fast)[9]), (last(&slow)[2], last(&slow)[9]));
        }
    }

    #[test]
    fn a_long_gap_a_carried_unit_or_another_observer_joins_no_wakes() {
        let mut s = Sources::default();
        walk(&mut s, 1, 10, 6.0, 9.0);
        // Ticks 11 to 99 never came: no stretch from there to here, and the one
        // it was laying stays.
        walk(&mut s, 100, 1, 6.0, 9.0);
        assert!((s.heads[0][2] - s.heads[0][0]).abs() < 0.3, "{:?}", s.heads[0]);
        assert_eq!(s.segments.len(), 1);
        // Two ticks later it is 50 m away.
        let carried = walks(102, [70.0, 0.0], [70.2, 0.0], 9.0);
        s.update(
            &carried,
            &[Hull::default()],
            10.0,
            |_| STRETCH_RADII,
            (102.0 * DT, 0.0, DT),
        );
        assert!((s.heads[0][2] - s.heads[0][0]).abs() < 0.3, "{:?}", s.heads[0]);
        s = Sources::default();
        walk(&mut s, 31, 60, 6.0, 9.0);
        assert!(s.segments.len() > 1);
        let mut other = walks(91, [0.0, 0.0], [0.2, 0.0], 9.0);
        other.observer = 2;
        s.update(
            &other,
            &[Hull::default()],
            10.0,
            |_| STRETCH_RADII,
            (91.0 * DT, 0.0, DT),
        );
        assert_eq!(s.segments.len(), 0, "still water for a new observer");
    }

    #[test]
    fn deep_water_hides_a_walker_and_a_hull_stirs_no_silt() {
        let (shallow, silt) = stirs(2.0, 6.0, 1.5, false);
        assert!(shallow > 0.2 && silt > 0.5);
        let (deep, silt) = stirs(2.0, 6.0, 12.0, false);
        assert!(
            deep < 0.01 * shallow && silt > 0.5,
            "the bed is still stirred: {deep}, {silt}"
        );
        assert_eq!(stirs(2.0, 6.0, 12.0, true).1, 0.0);
        assert_eq!(stirs(2.0, 0.3, 1.5, false), (0.0, 0.0), "too slow");
        assert_eq!(stirs(2.0, 6.0, 0.0, false), (0.0, 0.0), "dry");
    }

    #[test]
    fn a_blast_is_a_splash_churn_and_one_record_of_rings() {
        let mut s = Sources::default();
        s.blast([10.0, 20.0], 5.0, 2.0, 1);
        assert_eq!((s.points.len(), s.rings.len()), (1 + BOIL as usize, 1));
        assert_eq!(s.points.words[..10].iter().filter(|p| p[16] == 1.0).count(), 1);
        assert!(s.rings.words[0][2] > 2.0, "the rings start as the cavity opens");
        assert!(s.stirred());
        // A bullet's is a fleck of churn and its splash, with no rings.
        s.blast([0.0, 0.0], 0.2, 2.0, 1);
        assert_eq!((s.points.len(), s.rings.len()), (1 + BOIL as usize + 2, 1));
        // All of it goes.
        s.update(&Feed::default(), &[], 0.0, |_| STRETCH_RADII, (60.0, 0.0, DT));
        assert_eq!((s.points.len(), s.rings.len()), (0, 0));
        assert!(!s.stirred());
    }

    #[test]
    fn slots_wrap_shorten_lives_as_they_fill_and_upload_only_what_is_new() {
        let mut s = Slots::<1>::new(8);
        let mut got = Vec::new();
        for k in 0..6 {
            s.push([k as f32], if k < 4 { 1.0 } else { 9.0 });
        }
        assert!(s.share() < 1.0);
        s.upload(false, |at, w| got.push((at, w.len())));
        assert_eq!(got, [(0, 6)]);
        s.expire(1.0);
        assert_eq!((s.len(), s.share(), s.drawn()), (2, 1.0, [4, 2]));
        for k in 6..11 {
            s.push([k as f32], 9.0);
        }
        got.clear();
        s.upload(false, |at, w| got.push((at, w.len())));
        assert_eq!(got, [(6, 2), (0, 3)], "round the end, in two");
        got.clear();
        s.upload(false, |at, w| got.push((at, w.len())));
        assert!(got.is_empty());
        s.upload(true, |at, w| got.push((at, w.len())));
        assert_eq!(got, [(4, 4), (0, 3)], "all that is live, to a GPU that lost it");
        for k in 11..15 {
            s.push([k as f32], 9.0);
        }
        assert_eq!((s.len(), s.evicted), (8, 3), "full: the oldest make room");
    }
}
