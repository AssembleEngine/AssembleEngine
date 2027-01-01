//! What happens at the two ends of a laser: plasma that gushes from the gun,
//! and where it burns a hot spot, plasma off the surface, sparks, vapour and
//! heat left on the ground (the catalogue's `bursts`). A shot's goes off once
//! (`fx.rs` starts it), a beam's stays for as long as it is on (`rays.rs`
//! holds it), with the same parts.
//!
//! * A flare is a volume the fragment shader marches (`flares.frag`).
//! * Sparks have no state: a spray is when, where and which way a few left,
//!   and the vertex shader finds each from its age (`sparks.vert`). So they
//!   stay where they were born while the beam goes on.
//! * Vapour is the particles', the heat the decals'.

use crate::beams::{Ribbon, WIDTH};
use crate::effects::{self, Catalogue, Flare, SparkPart, met};
use crate::fx::Spot;
use crate::lights::Light;
use crate::particles;
use crate::rays::{Shown, Tuning};
use glam::{Vec2, Vec3};
use std::collections::VecDeque;

/// What can be turned off, each a bit of [`Tuning::parts`].
pub const PARTS: [&str; 15] = [
    "muzzle core",
    "muzzle plasma",
    "muzzle corona",
    "fragments",
    "muzzle light",
    "hot spot",
    "plasma",
    "fine sparks",
    "molten",
    "streaks",
    "vapour",
    "arcs",
    "heat",
    "scorch",
    "light",
];
mod part {
    pub const MUZZLE_CORE: u32 = 1;
    pub const MUZZLE_PLASMA: u32 = 1 << 1;
    pub const MUZZLE_CORONA: u32 = 1 << 2;
    pub const FRAGMENTS: u32 = 1 << 3;
    pub const MUZZLE_LIGHT: u32 = 1 << 4;
    pub const HOTSPOT: u32 = 1 << 5;
    pub const PLASMA: u32 = 1 << 6;
    pub const FINE: u32 = 1 << 7;
    pub const MOLTEN: u32 = 1 << 8;
    pub const STREAKS: u32 = 1 << 9;
    pub const VAPOR: u32 = 1 << 10;
    pub const ARCS: u32 = 1 << 11;
    pub const HEAT: u32 = 1 << 12;
    pub const SCORCH: u32 = 1 << 13;
    pub const LIGHT: u32 = 1 << 14;
}

/// The most flares and sprays a frame draws, and flares that light.
pub const MOST_FLARES: usize = 2048;
pub const MOST_SPRAYS: usize = 8192;
pub const MOST_LIGHTS: usize = 512;
/// The most sparks of a spray (`sparks.vert` draws as many quads).
pub const SPARKS: u32 = 12;
/// A beam sends off sparks so many times a second, each time for all of that
/// time.
const SLICES: f32 = 30.0;
/// An end that went farther than this in one slice jumped, metres.
const JUMP: f32 = 12.0;
/// The sim says ten times a second that a beam burns the ground, and that
/// holds a little longer; what stands at its end is looked up every tick.
const GROUND_HOLDS: f32 = 0.13;
const BODY_HOLDS: f32 = 0.07;
/// Heat is laid again where a beam stays, seconds.
const REHEAT: f32 = 0.2;
/// A mark is one straight line: as long as this, and as far off the way the
/// beam went, metres.
const LONGEST_MARK: f32 = 24.0;
const MARK_OFF: f32 = 0.3;
/// Lights closer together than this share one's brightness.
const LIGHTS_APART: f32 = 3.0;
/// A shot's flare is seen from its first moment, however late the frame.
const FIRST_SEEN: f32 = 0.012;

/// Where a burst is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Site {
    pub at: Vec3,
    /// The way it gushes: along the shot at the gun, off the surface where it
    /// burns. On the ground the shaders take the ground's own normal.
    pub axis: Vec3,
    /// The way the shot goes.
    pub dir: Vec3,
    /// What it met, a [`met`] bit; 0: at the gun.
    pub met: u8,
    /// Of the beam or the bolt, [`Line::width`](effects::Line).
    pub width: f32,
}

impl Site {
    pub fn muzzle(at: Vec3, dir: Vec3, width: f32) -> Self {
        Self {
            at,
            axis: dir,
            dir,
            met: 0,
            width,
        }
    }

    pub fn ground(at: Vec3, dir: Vec3, width: f32) -> Self {
        Self {
            at,
            axis: Vec3::Y,
            dir,
            met: met::GROUND,
            width,
        }
    }

    /// On a unit at `centre` (x, z): the client has no normal of its armour,
    /// so it is between away from its middle and back along the shot.
    pub fn unit(at: Vec3, dir: Vec3, centre: Option<Vec2>, width: f32) -> Self {
        let out = centre.map_or(Vec3::ZERO, |c| {
            Vec3::new(at.x - c.x, 0.0, at.z - c.y).normalize_or_zero()
        });
        Self {
            at,
            axis: (0.6 * out - 0.8 * dir + 0.25 * Vec3::Y).normalize_or(Vec3::Y),
            dir,
            met: met::UNIT,
            width,
        }
    }

    /// On the water's level it is the water's.
    fn wet(mut self, water: Option<f32>) -> Self {
        if self.met == met::GROUND && water.is_some_and(|w| (self.at.y - w).abs() < 0.5) {
            self.met = met::WATER;
        }
        self
    }
}

/// A shot's end to set off ([`Flares::shot`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shot {
    /// The unit, and where it was when the flare was last drawn.
    pub anchor: Option<(u64, Spot)>,
    pub burst: u8,
    pub site: Site,
    pub seed: u32,
    pub color: [f32; 3],
    /// Seconds ago.
    pub age: f32,
}

/// Heat to lay on the ground, from one place to another.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mark {
    pub key: u64,
    /// The mark this one takes the place of.
    pub instead: Option<u64>,
    pub from: Vec2,
    pub to: Vec2,
    pub radius: f32,
    pub glow: f32,
    pub cools: f32,
    pub stays: f32,
    pub seed: u32,
}

/// What a frame gives the particles and the decals.
#[derive(Debug, Default)]
pub struct Left {
    pub vapor: Vec<particles::Burst>,
    pub marks: Vec<Mark>,
}

/// The sprays that fly, where the shader finds them: each is written once, at
/// the next place of a ring, and stays as it is (its sparks follow from its age).
/// A ring goes on past what is over only once all before it is, so those that
/// last long have one of their own.
struct Ring {
    /// Its places and where they begin among the sprays' (constant).
    most: usize,
    first: usize,
    slots: Vec<Ribbon>,
    /// When the last spark of each that flies dies, the oldest first.
    ends: VecDeque<f32>,
    /// All there ever were; the newest is at `(made - 1) % most`.
    made: u64,
    /// `made` at the last writes, the newest last: one copy of the buffer each.
    written: VecDeque<u64>,
}

impl Ring {
    fn new(first: usize, most: usize) -> Self {
        Self {
            most,
            first,
            slots: Vec::new(),
            ends: VecDeque::new(),
            made: 0,
            written: VecDeque::new(),
        }
    }

    fn push(&mut self, r: Ribbon, ends: f32) {
        if self.ends.len() == self.most {
            self.ends.pop_front();
        }
        let at = (self.made % self.most as u64) as usize;
        match self.slots.get_mut(at) {
            Some(slot) => *slot = r,
            None => self.slots.push(r),
        }
        self.ends.push_back(ends);
        self.made += 1;
    }

    fn pass(&mut self, now: f32) {
        while self.ends.front().is_some_and(|e| *e <= now) {
            self.ends.pop_front();
        }
    }

    /// The places of those from the `from`th made on that fly: two runs when
    /// they go round its end.
    fn runs(&self, from: u64) -> impl Iterator<Item = std::ops::Range<usize>> {
        let n = self.made - from.clamp(self.made - self.ends.len() as u64, self.made);
        let (n, most) = (n as usize, self.most);
        let at = ((self.made - n as u64) % most as u64) as usize;
        [at..(at + n).min(most), 0..(at + n).saturating_sub(most)]
            .into_iter()
            .filter(|r| !r.is_empty())
    }
}

/// The places of the rings, for sparks that last less than this (seconds) and
/// the others.
const SHORT: f32 = 0.6;
const RINGS: [usize; 2] = [MOST_SPRAYS * 3 / 4, MOST_SPRAYS / 4];

pub struct Sprays([Ring; 2]);

impl Default for Sprays {
    fn default() -> Self {
        Self([Ring::new(0, RINGS[0]), Ring::new(RINGS[0], RINGS[1])])
    }
}

impl Sprays {
    fn push(&mut self, r: Ribbon, ends: f32, lasts: f32) {
        self.0[usize::from(lasts >= SHORT)].push(r, ends);
    }

    fn clear(&mut self) {
        for r in &mut self.0 {
            r.ends.clear();
        }
    }

    /// Write what this frame's copy of the buffer lacks, of `copies` that take
    /// turns (0: not known; or `fresh`: it holds nothing): each run and its
    /// place among the sprays.
    pub fn write(&mut self, copies: usize, fresh: bool, mut to: impl FnMut(usize, &[Ribbon])) {
        for r in &mut self.0 {
            if fresh || copies == 0 {
                r.written.clear();
            }
            // Written by the frame this many ago.
            let had = match copies {
                0 => 0,
                n => r.written.len().checked_sub(n).map_or(0, |k| r.written[k]),
            };
            for run in r.runs(had) {
                to(r.first + run.start, &r.slots[run]);
            }
            r.written.push_back(r.made);
            while r.written.len() > copies {
                r.written.pop_front();
            }
        }
    }

    /// Where those that fly are: first and how many.
    pub fn runs(&self) -> impl Iterator<Item = (u32, u32)> {
        self.0
            .iter()
            .flat_map(|r| r.runs(0).map(|run| ((r.first + run.start) as u32, run.len() as u32)))
    }

    #[cfg(test)]
    fn all(&self) -> Vec<Ribbon> {
        self.0
            .iter()
            .flat_map(|r| r.runs(0).flat_map(|run| r.slots[run].to_vec()))
            .collect()
    }
}

#[derive(Clone, Copy, Debug)]
struct Going {
    shot: Shot,
    born: f32,
    seen: bool,
}

/// The last mark of a beam: where it ends, how hot, when; `spot`: it is only
/// that place, so that a hotter one takes its place.
#[derive(Clone, Copy, Debug)]
struct Laid {
    key: u64,
    at: Vec2,
    glow: f32,
    when: f32,
    spot: bool,
}

/// What one end of a beam that is on keeps from frame to frame.
#[derive(Clone, Debug, Default)]
pub struct End {
    /// The slices it has sent off, and where it was at the last.
    slice: Option<i64>,
    was: Vec3,
    /// When the sim last said that it burns the ground.
    ground: Option<f32>,
    /// What stands where it is, its middle, and when that was so.
    body: Option<(Vec2, f32)>,
    /// Where it went since the sim last said so.
    way: Vec<Vec2>,
    /// The sim said so since the last frame.
    told: bool,
    mark: Option<Laid>,
}

impl End {
    /// What it burns: the ground when the sim says so, else what stands there,
    /// else nothing (it ends in the air).
    pub fn met(&self, now: f32) -> u8 {
        if self.ground.is_some_and(|t| now - t < GROUND_HOLDS) {
            met::GROUND
        } else if self.body.is_some_and(|(_, t)| now - t < BODY_HOLDS) {
            met::UNIT
        } else {
            0
        }
    }

    /// The middle of what stands where it is.
    pub fn centre(&self) -> Option<Vec2> {
        self.body.map(|b| b.0)
    }

    /// The sim says that it burns the ground.
    pub fn burns(&mut self, now: f32) {
        // What it did since it last said so is known to be on the ground too.
        if self.ground.is_none_or(|t| now - t >= GROUND_HOLDS) {
            self.way.clear();
            self.mark = None;
        }
        (self.ground, self.told) = (Some(now), true);
    }

    /// Something stands there, its middle at `centre`.
    pub fn stands(&mut self, now: f32, centre: Vec2) {
        self.body = Some((centre, now));
    }
}

/// The straight lines, no farther than [`MARK_OFF`] from it, that `way` is.
fn straight(way: &[Vec2]) -> Vec<(Vec2, Vec2)> {
    let mut out = Vec::new();
    let mut from = 0;
    while from + 1 < way.len() {
        let a = way[from];
        let fits = |to: usize| {
            let line = way[to] - a;
            let long = line.length();
            let off = |p: Vec2| line.perp_dot(p - a).abs() / long.max(1e-6);
            long <= LONGEST_MARK && way[from + 1..to].iter().all(|&p| off(p) <= MARK_OFF)
        };
        // At least the next, however far.
        let mut to = from + 1;
        while to + 1 < way.len() && fits(to + 1) {
            to += 1;
        }
        out.push((a, way[to]));
        from = to;
    }
    out
}

/// A beam's end as it is now ([`Flares::hold`]).
pub struct Held<'a> {
    pub end: &'a mut End,
    pub burst: u8,
    pub site: Site,
    pub color: [f32; 3],
    pub seed: u32,
    /// Seconds on by the stream's clock.
    pub time: f32,
    pub side: Vec3,
    pub shown: &'a Shown,
    /// It is off: what is left of it makes nothing new.
    pub off: bool,
    /// The swell that gets there now, -1 to 1.
    pub swell: f32,
}

/// The flares and sparks there are.
#[derive(Default)]
pub struct Flares {
    shots: Vec<Going>,
    pub sprays: Sprays,
    /// The beams' flares this frame, with their lights' share.
    held: Vec<(Ribbon, u8, Site, f32)>,
    keys: u64,
    now: f32,
    eye: Vec3,
    /// Pixels a metre covers a metre away.
    pixels: f32,
    water: Option<f32>,
    pub left: Left,
}

fn hash(h: u32) -> u32 {
    let h = (h ^ (h >> 16)).wrapping_mul(0x7feb_352d);
    let h = (h ^ (h >> 15)).wrapping_mul(0x846c_a68b);
    h ^ (h >> 16)
}

fn unit(h: u32) -> f32 {
    (hash(h) & 0xffff) as f32 / 65535.0
}

/// Smooth noise along a line, 0 to 1.
fn noise(x: f32, seed: u32) -> f32 {
    let cell = x.floor();
    let f = x - cell;
    let at = |c: f32| unit((c as i32 as u32).wrapping_mul(0x9e37_79b9) ^ seed);
    at(cell) + (at(cell + 1.0) - at(cell)) * f * f * (3.0 - 2.0 * f)
}

/// How hard a beam works at `t`, about 1: slow changes, and now and then a
/// short gush.
fn effort(t: f32, seed: u32, swell: f32) -> f32 {
    let gush = ((noise(t * 5.0, seed ^ 0x51) - 0.7) / 0.3).max(0.0);
    (0.55 + 0.7 * noise(t * 2.3, seed) + 1.6 * gush * gush) * (1.0 + 0.25 * swell)
}

/// `x` on average, a whole number.
fn whole(x: f32, seed: u32) -> u32 {
    (x.max(0.0) + unit(seed)).floor() as u32
}

impl Flares {
    /// A new frame, at `now`, seen from `eye` (`pixels` a metre covers a metre
    /// away).
    pub fn begin(&mut self, now: f32, eye: Vec3, pixels: f32, water: Option<f32>) {
        (self.now, self.eye, self.pixels, self.water) = (now, eye, pixels, water);
        self.held.clear();
        self.left.vapor.clear();
        self.left.marks.clear();
        self.sprays.0.iter_mut().for_each(|r| r.pass(now));
    }

    /// All that was for another observer goes.
    pub fn clear(&mut self) {
        self.shots.clear();
        self.sprays.clear();
    }

    /// Which share of its sparks a burst at `at` sends off: the smaller on the
    /// screen the fewer.
    fn share(&self, at: Vec3) -> f32 {
        let metre = self.pixels / self.eye.distance(at).max(1.0);
        (metre / 10.0).clamp(0.2, 1.0)
    }

    #[allow(clippy::too_many_arguments)]
    fn send(&mut self, cat: &Catalogue, t: &Tuning, burst: u8, s: &Emission, drift: Vec3, seed: u32) {
        let b = &cat.bursts[burst as usize];
        let on = if s.site.met == 0 { met::ALL } else { s.site.met };
        let share = self.share(s.site.at);
        for (k, y) in b.sprays.iter().enumerate().filter(|(_, y)| y.on & on != 0) {
            let spark = &cat.sparks[y.spark as usize];
            let bit = match spark.part {
                SparkPart::Fragments => part::FRAGMENTS,
                SparkPart::Fine => part::FINE,
                SparkPart::Molten => part::MOLTEN,
                SparkPart::Streaks => part::STREAKS,
            };
            if t.parts & bit == 0 || (share < 0.25 && bit == part::FINE) {
                continue;
            }
            let seed = hash(seed ^ (k as u32 + 1).wrapping_mul(0x9e37_79b9));
            let mut n = whole(s.amount(y.count, y.rate) * share, seed).min(8 * SPARKS);
            while n > 0 {
                let count = n.min(SPARKS);
                n -= count;
                let r = Ribbon {
                    from: s.site.at.extend(1.0).to_array(),
                    to: s.site.axis.extend(count as f32).to_array(),
                    glow: drift.extend(0.0).to_array(),
                    // When its first spark left, and over how long the others did.
                    flight: [s.born, s.span, 0.0, 0.0],
                    look: [
                        y.spark as u32 + 1,
                        hash(seed ^ n),
                        crate::beams::SPARK,
                        s.site.met as u32,
                    ],
                    side: s.site.dir.extend(s.site.width).to_array(),
                    life: s.was.extend(0.0).to_array(),
                };
                let lasts = s.span + spark.life[1];
                self.sprays.push(r, s.born + lasts, lasts);
            }
        }
        if t.parts & part::VAPOR == 0 {
            return;
        }
        for (k, v) in b.vapors.iter().enumerate().filter(|(_, v)| v.on & on != 0) {
            let seed = hash(seed ^ (k as u32 + 31).wrapping_mul(0x85eb_ca6b));
            let n = whole(s.amount(v.count, v.rate) * share, seed);
            if n > 0 {
                self.left.vapor.push(particles::Burst {
                    pos: (s.site.at + s.site.axis * 0.8).to_array(),
                    ground: false,
                    ground_at: None,
                    effect: v.kind,
                    count: n,
                    scale: v.scale * s.site.width,
                    seed,
                    age: (self.now - s.born).max(0.0),
                    toward: Default::default(),
                    vel: [0.0; 3],
                });
            }
        }
    }

    /// Move the hot contact and its light with the unit. Sparks and vapor
    /// already emitted keep their world-space trajectories.
    pub fn follow(&mut self, locate: impl Fn(u64) -> Option<Spot>) {
        for g in &mut self.shots {
            if let Some((id, last)) = &mut g.shot.anchor
                && let Some(p) = locate(*id)
            {
                g.shot.site.at += p.since(*last);
                *last = p;
            }
        }
    }

    /// Set off a shot's end.
    pub fn shot(&mut self, cat: &Catalogue, t: &Tuning, mut shot: Shot) {
        let Some(b) = cat.bursts.get(shot.burst as usize) else {
            return;
        };
        shot.site = shot.site.wet(self.water);
        let born = self.now - shot.age;
        self.shots.push(Going {
            shot,
            born,
            seen: false,
        });
        let s = Emission {
            site: shot.site,
            was: shot.site.at,
            born,
            span: 0.02,
            every: None,
        };
        self.send(cat, t, shot.burst, &s, Vec3::ZERO, shot.seed);
        if let (Some(h), met::GROUND) = (b.heat, shot.site.met) {
            let at = Vec2::new(shot.site.at.x, shot.site.at.z);
            self.mark(t, &h, None, at, at, h.shot, shot.seed);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn mark(
        &mut self,
        t: &Tuning,
        h: &effects::Heat,
        instead: Option<u64>,
        from: Vec2,
        to: Vec2,
        glow: f32,
        seed: u32,
    ) -> u64 {
        self.keys += 1;
        let (heat, scorch) = (t.parts & part::HEAT != 0, t.parts & part::SCORCH != 0);
        if heat || scorch {
            self.left.marks.push(Mark {
                key: self.keys,
                instead,
                from,
                to,
                radius: h.radius,
                glow: if heat { glow } else { 0.0 },
                cools: h.cools,
                stays: if scorch { h.stays } else { h.cools * glow },
                seed,
            });
        }
        self.keys
    }

    /// One end of a beam, every frame that something of it is there.
    pub fn hold(&mut self, cat: &Catalogue, t: &Tuning, h: Held<'_>) {
        let Some(b) = cat.bursts.get(h.burst as usize) else {
            return;
        };
        let site = h.site.wet(self.water);
        let effort = effort(self.now, h.seed, h.swell);
        let f = &b.flare;
        let s = h.shown;
        let look = Look {
            radius: f.radius[1] * f.steady[0] * (0.9 + 0.1 * effort) * (1.0 + 0.5 * s.flash),
            bright: f.steady[1] * (0.8 + 0.2 * effort) * (1.0 + 0.9 * s.flash),
            core: s.on[0],
            plasma: s.on[1],
            corona: s.on[2],
            fade: s.on[1].max(s.on[2]),
        };
        let light = look.bright * (0.7 * s.on[0] + 0.3 * s.on[1]);
        self.held.push((
            ribbon(f, h.burst, &site, h.color, h.seed, h.time, h.side, &look),
            h.burst,
            site,
            light,
        ));
        if h.off {
            h.end.slice = None;
            return;
        }
        // Sparks, at fixed moments, from all the way it went since the last.
        let slice = (self.now * SLICES).floor() as i64;
        let first = h.end.slice.is_none();
        let last = h.end.slice.replace(slice).unwrap_or(slice - 1).max(slice - 3);
        let mut was = if first { site.at } else { h.end.was };
        let steps = (slice - last).max(0);
        if steps > 0 {
            if was.distance(site.at) > JUMP * steps as f32 {
                was = site.at;
            }
            for k in 0..steps {
                let at = |k: i64| was.lerp(site.at, k as f32 / steps as f32);
                let s = Emission {
                    site: Site { at: at(k + 1), ..site },
                    was: at(k),
                    // They leave from now on.
                    born: (last + 1 + k) as f32 / SLICES,
                    span: 1.0 / SLICES,
                    every: Some(effort / SLICES),
                };
                let drift = match site.met {
                    0 => (site.at - was) * (SLICES / steps as f32),
                    _ => Vec3::ZERO,
                };
                let seed = hash(h.seed ^ (last + 1 + k) as u32);
                self.send(cat, t, h.burst, &s, drift.clamp_length_max(40.0), seed);
            }
            if first && s.flash > 0.0 {
                let s = Emission {
                    site,
                    was: site.at,
                    born: self.now,
                    span: 0.02,
                    every: None,
                };
                self.send(cat, t, h.burst, &s, Vec3::ZERO, h.seed ^ 0x77);
            }
            h.end.was = site.at;
        }
        // Heat, along the way it burned: what the sim said is on the ground at
        // both its ends, so none under one that went through the air.
        let Some(heat) = b.heat.filter(|_| site.met == met::GROUND) else {
            h.end.way.clear();
            h.end.mark = None;
            return;
        };
        let at = Vec2::new(site.at.x, site.at.z);
        match h.end.way.last() {
            Some(last) if last.distance(at) > JUMP => {
                h.end.way = vec![at];
                h.end.mark = None;
            }
            Some(last) if last.distance(at) < 0.05 => {}
            _ => h.end.way.push(at),
        }
        if !std::mem::take(&mut h.end.told) {
            return;
        }
        let seed = |key: u64| hash(h.seed ^ key as u32);
        let way = std::mem::take(&mut h.end.way);
        let from = way.first().copied().unwrap_or(at);
        let near = |m: &Laid| m.at.distance(at) < 0.5 * heat.radius;
        match h.end.mark.filter(near) {
            Some(m) => {
                let since = self.now - m.when;
                if since >= REHEAT {
                    let glow = (m.glow + heat.rate * since).min(1.0);
                    let instead = m.spot.then_some(m.key);
                    let key = self.mark(t, &heat, instead, m.at, m.at, glow, seed(m.key));
                    h.end.mark = Some(Laid {
                        key,
                        glow,
                        when: self.now,
                        spot: true,
                        ..m
                    });
                }
            }
            None => {
                let mut lines = straight(&way);
                if lines.is_empty() {
                    lines.push((from, at));
                }
                for (a, b) in lines {
                    let key = self.mark(t, &heat, None, a, b, heat.shot, seed(self.keys));
                    h.end.mark = Some(Laid {
                        key,
                        at: b,
                        glow: heat.shot,
                        when: self.now,
                        spot: a == b,
                    });
                }
            }
        }
        h.end.way.push(at);
    }

    /// The flares there are to draw, the farthest first, and the lights of the
    /// ones closest to the camera target. `tint` takes a colour to the working space.
    pub fn draw(
        &mut self,
        cat: &Catalogue,
        t: &Tuning,
        focus: Vec3,
        tint: impl Fn([f32; 3]) -> [f32; 3],
        lit: &mut Vec<Light>,
    ) -> Vec<Ribbon> {
        if cat.bursts.is_empty() {
            return Vec::new();
        }
        let now = self.now;
        let mut all = std::mem::take(&mut self.held);
        self.shots.retain_mut(|g| {
            let f = &cat.bursts[g.shot.burst as usize].flare;
            if !std::mem::replace(&mut g.seen, true) && now - g.born < 0.1 {
                g.born = g.born.max(now - FIRST_SEEN);
            }
            let age = now - g.born;
            let k = age / f.life;
            if k >= 1.0 {
                return false;
            }
            let grown = k.max(0.0).powf(0.55);
            let energy = (-k * f.cooling).exp();
            let fade = 1.0 - smooth(0.55, 1.0, k);
            let core = 1.0 - smooth(0.5 * f.core_life, 1.5 * f.core_life, age);
            let look = Look {
                radius: f.radius[0] + (f.radius[1] - f.radius[0]) * grown,
                bright: energy,
                core,
                plasma: 1.0,
                corona: 1.0,
                fade,
            };
            let side = crate::rays::side_of(g.shot.site.axis);
            let r = ribbon(
                f,
                g.shot.burst,
                &g.shot.site,
                g.shot.color,
                g.shot.seed,
                age,
                side,
                &look,
            );
            all.push((r, g.shot.burst, g.shot.site, energy * fade * (0.3 + 0.7 * core)));
            true
        });
        let eye = self.eye;
        // Their places, the nearest first.
        let far = |r: &Ribbon| Vec3::from_slice(&r.from).distance_squared(eye);
        let mut order: Vec<(f32, u32)> = (0..).zip(&all).map(|(k, a)| (far(&a.0), k)).collect();
        order.sort_by(|a, b| a.0.total_cmp(&b.0));
        order.truncate(MOST_FLARES);
        let mut shone: Vec<Vec3> = Vec::new();
        // Keep the eye order for drawing. Choose lights independently, including
        // the order in which overlapping impacts share their brightness.
        let mut candidates: Vec<_> = order
            .iter()
            .map(|o| {
                let i = o.1 as usize;
                (all[i].2.at.distance_squared(focus), i)
            })
            .collect();
        candidates.sort_unstable_by(|(a, i), (b, j)| a.total_cmp(b).then(i.cmp(j)));
        for (_, i) in candidates {
            if shone.len() == t.flare_lights {
                break;
            }
            let (r, burst, site, bright) = &all[i];
            let f = &cat.bursts[*burst as usize].flare;
            let bit = if site.met == 0 { part::MUZZLE_LIGHT } else { part::LIGHT };
            if t.parts & bit == 0 || f.light * bright <= 0.0 {
                continue;
            }
            // Many beams on one spot do not light it as many times over.
            let beside = shone
                .iter()
                .filter(|p| p.distance_squared(site.at) < LIGHTS_APART * LIGHTS_APART)
                .count();
            shone.push(site.at);
            let bright = bright / (1 + beside) as f32;
            // The weapon's light and the burning target's.
            let (own, ember) = (tint([r.glow[0], r.glow[1], r.glow[2]]), tint(f.ember));
            let k = if site.met == 0 { 0.0 } else { f.light_ember };
            let color = [0, 1, 2].map(|c| own[c] + (ember[c] - own[c]) * k);
            // Off the surface, or it would light a point of it alone.
            let radius = WIDTH * site.width * f.radius[1];
            lit.push(Light::point_raw(
                site.at + site.axis * (0.6 * radius + 0.3),
                color,
                f.light * bright,
                f.light_range,
                radius.max(1.0),
            ));
        }
        let drawn = order.iter().rev().map(|o| all[o.1 as usize].0).collect();
        self.held = all;
        drawn
    }
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// What sends sparks off: a shot at once, a beam for a part of a second.
struct Emission {
    site: Site,
    was: Vec3,
    born: f32,
    span: f32,
    /// Of a second's, for a beam.
    every: Option<f32>,
}

impl Emission {
    fn amount(&self, count: f32, rate: f32) -> f32 {
        self.every.map_or(count, |k| rate * k)
    }
}

/// A flare as it is at a moment: its radius in half widths, how bright, and
/// how much of its parts there is.
struct Look {
    radius: f32,
    bright: f32,
    core: f32,
    plasma: f32,
    corona: f32,
    fade: f32,
}

#[allow(clippy::too_many_arguments)]
fn ribbon(f: &Flare, which: u8, s: &Site, color: [f32; 3], seed: u32, time: f32, side: Vec3, l: &Look) -> Ribbon {
    let radius = WIDTH * s.width * l.radius;
    // Its axis and the way across are the surface's, which does not turn with
    // the beam.
    let side = if s.met == 0 { side } else { crate::rays::side_of(s.axis) };
    Ribbon {
        from: s.at.extend(l.fade).to_array(),
        to: s.axis.extend(radius).to_array(),
        glow: [color[0], color[1], color[2], 0.0],
        flight: [time, l.bright, f.stretch, l.core],
        look: [which as u32 + 1, seed, crate::beams::FLARE, s.met as u32],
        side: side.extend(l.plasma).to_array(),
        life: s.dir.extend(l.corona).to_array(),
    }
}

/// A [`Flare`] as `beams.glsl` reads it, of a burst at the gun or not.
pub type FlareUbo = [[f32; 4]; 10];

/// `exposed`: a BT.709 colour at so many cd/m² as the scene has it, with its w;
/// `own`: the nits the weapon's own colour is exposed at.
pub fn flare_ubo(f: &Flare, own: f32, exposed: &impl Fn([f32; 3], f32, f32) -> [f32; 4]) -> FlareUbo {
    let falloff = |radius: f32| 0.5 / (radius * radius);
    let mid = match f.color {
        Some(c) => exposed(c, f.nits, 0.0),
        None => [0.0, 0.0, 0.0, f.nits / own],
    };
    [
        exposed(f.core.color, f.core.nits, falloff(f.core.radius)),
        exposed(f.cold, f.nits, f.cover),
        mid,
        exposed(f.hot, f.nits, f.bloom),
        exposed(f.ember, f.nits, f.ember_share),
        exposed(f.corona.color, f.corona.nits, falloff(f.corona.radius)),
        [f.waves, f.amount, f.warp, f.flow],
        [f.lobes, f.lobes_speed, 0.0, 0.0],
        exposed(f.hot, f.arcs.nits, f.arcs.count as f32),
        [f.arcs.reach, f.arcs.life, 0.0, 0.0],
    ]
}

/// The parts that are on, as the shader has them: the gun's core, plasma and
/// corona, the target's (its corona with its plasma), and the arcs.
pub fn shown_parts(parts: u32) -> [[f32; 4]; 2] {
    let is = |bit: u32| if parts & bit != 0 { 1.0 } else { 0.0 };
    [
        [
            is(part::MUZZLE_CORE),
            is(part::MUZZLE_PLASMA),
            is(part::MUZZLE_CORONA),
            is(part::ARCS),
        ],
        [is(part::HOTSPOT), is(part::PLASMA), is(part::PLASMA), is(part::ARCS)],
    ]
}

/// A [`Spark`](effects::Spark) as `beams.glsl` reads it.
pub type SparkUbo = [[f32; 4]; 6];

pub fn spark_ubo(s: &effects::Spark, exposed: &impl Fn([f32; 3], f32, f32) -> [f32; 4]) -> SparkUbo {
    let all: f32 = s.ways.iter().sum();
    [
        exposed(s.colors[0], s.nits[0], s.size[0]),
        exposed(s.colors[1], s.nits[1], s.size[1]),
        exposed(s.colors[2], s.nits[2], s.lands as u32 as f32),
        [s.speed[0], s.speed[1], s.life[0], s.life[1]],
        [s.gravity, s.drag, s.exposure, s.ragged],
        s.ways.map(|w| w / all),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rays::shown;

    fn at(x: f32) -> Site {
        Site::ground(Vec3::new(x, 1.0, 0.0), Vec3::new(0.8, -0.6, 0.0), 1.0)
    }

    fn beam(f: &mut Flares, end: &mut End, now: f32, x: f32, told: bool) {
        let cat = crate::fx::tests::cat();
        f.begin(now, Vec3::new(0.0, 20.0, 0.0), 900.0, None);
        if told {
            end.burns(now);
        }
        let s = shown(&cat.looks[0].life, now, None);
        let h = Held {
            burst: cat.burst_names.iter().position(|b| b == "beam_impact").unwrap() as u8,
            site: Site {
                met: end.met(now),
                ..at(x)
            },
            end,
            color: [0.0, 0.3, 1.0],
            seed: 5,
            time: now,
            side: Vec3::Y,
            shown: &s,
            off: false,
            swell: 0.0,
        };
        if h.site.met != 0 {
            f.hold(cat, &Tuning::default(), h);
        }
    }

    #[test]
    fn sparks_stay_where_a_sweeping_beam_left_them_and_heat_lies_along_it() {
        let (mut f, mut end) = (Flares::default(), End::default());
        let mut marks = Vec::new();
        // 30 m a second, and the sim says it burns every sixth frame.
        for k in 0..61 {
            beam(&mut f, &mut end, k as f32 / 60.0, 0.5 * k as f32, k % 6 == 0);
            marks.extend(f.left.marks.iter().copied());
        }
        // They left all along the way, none but where it was then.
        let sprays = f.sprays.all();
        assert!(sprays.len() > 20);
        for s in &sprays {
            assert!((s.from[0] - 30.0 * s.flight[0]).abs() < 1.6, "{s:?}");
            assert!(Vec3::from_slice(&s.life).distance(Vec3::from_slice(&s.from)) < 1.6);
        }
        // A mark each time it said so, not each frame, from where the last ended.
        assert!((10..=12).contains(&marks.len()), "{marks:?}");
        for m in marks.windows(2) {
            assert_eq!(m[0].to, m[1].from);
            assert!(m[1].instead.is_none());
        }
        // It leaves the ground: no heat under where it went, none on its way
        // back.
        for k in 1..60 {
            beam(&mut f, &mut end, 1.0 + k as f32 / 60.0, 30.0 + 0.5 * k as f32, false);
            assert!(f.left.marks.is_empty());
        }
        beam(&mut f, &mut end, 2.0, 61.0, true);
        let back = f.left.marks[0];
        assert_eq!((f.left.marks.len(), back.from), (1, back.to));
        // Where it stays it grows hotter, in one mark.
        let mut last = back;
        for k in 1..60 {
            beam(&mut f, &mut end, 2.0 + k as f32 / 60.0, 61.0, k % 6 == 0);
            for m in &f.left.marks {
                assert_eq!(m.instead, Some(last.key));
                assert!(m.glow >= last.glow);
                last = *m;
            }
        }
        assert!(last.glow > back.glow);
    }

    #[test]
    fn each_copy_of_the_buffer_gets_every_spray_once() {
        let r = |k: u32| Ribbon {
            look: [1, k, crate::beams::SPARK, 0],
            ..Ribbon::new([0.0; 3], [0.0; 3], 1.0, 1.0, [0.0; 3])
        };
        let mut s = Sprays::default();
        // Three copies that take turns, what was never written 0.
        let mut copies = vec![vec![0u32; MOST_SPRAYS]; 3];
        let (mut made, mut sent) = (0u32, 0);
        for frame in 0..400usize {
            let now = frame as f32 / 60.0;
            s.0.iter_mut().for_each(|r| r.pass(now));
            // Enough to go round both rings, and more than they hold at times.
            for _ in 0..if frame % 100 == 99 { 9000 } else { 60 } {
                made += 1;
                let lasts = if made % 5 == 0 { 1.0 } else { 0.3 };
                s.push(r(made), now + lasts, lasts);
            }
            let fresh = frame == 250;
            if fresh {
                copies.iter_mut().for_each(|c| c.fill(0));
            }
            let copy = &mut copies[frame % 3];
            s.write(3, fresh, |at, run| {
                sent += run.len();
                for (to, r) in copy[at..].iter_mut().zip(run) {
                    *to = r.look[1];
                }
            });
            let there: Vec<u32> = s
                .runs()
                .flat_map(|(at, n)| copy[at as usize..][..n as usize].to_vec())
                .collect();
            let want: Vec<u32> = s.all().iter().map(|r| r.look[1]).collect();
            assert_eq!(there, want, "frame {frame}");
            assert!(s.runs().count() <= 4 && want.contains(&made));
        }
        // Not all that fly every frame.
        assert!(sent < 4 * made as usize, "{sent} of {made}");
        s.clear();
        assert_eq!(s.runs().count(), 0);
    }

    #[test]
    fn a_way_is_a_few_straight_lines_near_it() {
        // A quarter of a circle of 20 m.
        let way: Vec<Vec2> = (0..=60)
            .map(|k| 20.0 * Vec2::from_angle(k as f32 / 60.0 * std::f32::consts::FRAC_PI_2))
            .collect();
        let lines = straight(&way);
        assert!((3..=6).contains(&lines.len()), "{}", lines.len());
        assert_eq!((lines[0].0, lines.last().unwrap().1), (way[0], way[60]));
        for l in lines.windows(2) {
            assert_eq!(l[0].1, l[1].0);
        }
        assert!(straight(&way[..1]).is_empty());
    }

    #[test]
    fn impact_lighting_stays_on_the_target_when_the_eye_moves() {
        let cat = crate::fx::tests::cat();
        let t = Tuning::default();
        for x in [-500.0, 500.0] {
            let mut f = Flares::default();
            f.begin(5.0, Vec3::new(x, 20.0, 0.0), 900.0, None);
            for i in 0..=MOST_LIGHTS {
                f.shot(
                    cat,
                    &t,
                    Shot {
                        anchor: None,
                        burst: cat.burst("blaster_impact").unwrap(),
                        site: at(i as f32 * 5.0),
                        seed: i as u32,
                        color: [1.0, 0.0, 0.0],
                        age: 0.0,
                    },
                );
            }
            let mut lit = Vec::new();
            let drawn = f.draw(cat, &t, Vec3::ZERO, |c| c, &mut lit);
            assert_eq!(drawn.len(), MOST_LIGHTS + 1);
            assert_eq!(lit.len(), MOST_LIGHTS);
            assert!(lit[0].position[0].abs() < 5.0);
        }
    }

    #[test]
    fn a_moving_contact_leaves_its_sparks_behind() {
        let on = |x: f32, z: f32, up: Option<f32>| Spot {
            at: Vec2::new(x, z),
            up,
        };
        let cat = crate::fx::tests::cat();
        let t = Tuning::default();
        let mut f = Flares::default();
        f.begin(5.0, Vec3::Y * 20.0, 900.0, None);
        let shot = Shot {
            anchor: Some((7, on(0.0, 0.0, None))),
            burst: cat.burst("beam_impact").unwrap(),
            site: Site::unit(Vec3::Y, Vec3::X, None, 0.5),
            seed: 9,
            color: [0.0, 0.0, 1.0],
            age: 0.0,
        };
        f.shot(cat, &t, shot);
        let sparks = f.sprays.all();
        assert!(!sparks.is_empty());
        f.follow(|_| Some(on(2.0, 1.0, None)));
        f.follow(|_| Some(on(4.0, 3.0, None)));
        f.follow(|_| None);
        let drawn = f.draw(cat, &t, Vec3::ZERO, |c| c, &mut Vec::new());
        assert_eq!(&drawn[0].from[..3], &[4.0, 1.0, 3.0]);
        assert_eq!(f.sprays.all()[0].from, sparks[0].from);
        // On an aircraft it climbs with it.
        f.begin(5.0, Vec3::Y * 20.0, 900.0, None);
        f.follow(|_| Some(on(4.0, 3.0, Some(50.0))));
        f.follow(|_| Some(on(5.0, 3.0, Some(52.0))));
        let drawn = f.draw(cat, &t, Vec3::ZERO, |c| c, &mut Vec::new());
        assert_eq!(&drawn[0].from[..3], &[5.0, 3.0, 3.0]);
    }

    #[test]
    fn a_shot_goes_off_once_and_is_gone() {
        let cat = crate::fx::tests::cat();
        let t = Tuning::default();
        let mut f = Flares::default();
        let shot = Shot {
            anchor: None,
            burst: cat.burst("blaster_impact").unwrap(),
            site: at(0.0),
            seed: 9,
            color: [1.0, 0.0, 0.0],
            age: 0.0,
        };
        f.begin(5.0, Vec3::new(0.0, 20.0, 0.0), 900.0, None);
        f.shot(cat, &t, shot);
        let mut lit = Vec::new();
        let flares = f.draw(cat, &t, Vec3::ZERO, |c| c, &mut lit);
        assert_eq!((flares.len(), lit.len()), (1, 1));
        assert!(!f.sprays.all().is_empty());
        // Its core goes before it does, and its sparks last longer.
        let life = cat.bursts[shot.burst as usize].flare.life;
        f.begin(5.0 + 0.8 * life, Vec3::ZERO, 900.0, None);
        let late = f.draw(cat, &t, Vec3::ZERO, |c| c, &mut lit);
        assert!(late[0].flight[3] < 0.1 && late[0].to[3] > flares[0].to[3]);
        f.begin(5.0 + 1.1 * life, Vec3::ZERO, 900.0, None);
        let none = f.draw(cat, &t, Vec3::ZERO, |c| c, &mut lit);
        assert!(none.is_empty() && !f.sprays.all().is_empty());
        f.begin(20.0, Vec3::ZERO, 900.0, None);
        assert!(f.draw(cat, &t, Vec3::ZERO, |c| c, &mut lit).is_empty() && f.sprays.all().is_empty());
        // The water gives no sparks, the plasma its shreds.
        f.begin(21.0, Vec3::ZERO, 900.0, Some(1.0));
        f.shot(cat, &t, shot);
        let shreds = |s: &Ribbon| cat.sparks[s.look[0] as usize - 1].part == SparkPart::Fragments;
        assert!(f.sprays.all().iter().all(shreds) && f.left.marks.is_empty() && !f.left.vapor.is_empty());
    }

    #[test]
    fn what_a_beam_burns_is_known_or_nothing() {
        let mut end = End::default();
        assert_eq!(end.met(1.0), 0, "in the air until something says otherwise");
        end.stands(1.0, Vec2::ZERO);
        assert_eq!((end.met(1.0), end.centre()), (met::UNIT, Some(Vec2::ZERO)));
        assert_eq!(end.met(1.1), 0, "it went past it");
        end.burns(1.2);
        end.stands(1.2, Vec2::ZERO);
        assert_eq!(end.met(1.2), met::GROUND, "the sim's word goes first");
        assert_eq!(end.met(1.4), 0);
    }
}
