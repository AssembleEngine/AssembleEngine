//! The beams that stay on, over their lives: each comes on with a flash,
//! settles, and leaves a glow for a moment when it goes off; its noise keeps
//! its phase and its place round the line as the beam turns. The sim sends
//! only each beam's two ends a tick (`BeamLine`); the rest is kept here by
//! entity, and is only a picture. A beam that is off hurts nothing: what is
//! left of it has no core.
//!
//! [`Tuning`] is what the settings (`beams.*`, `bursts.parts`) change.

use crate::beams::Ribbon;
use crate::effects::{BeamLook, Catalogue, Life, Steady, met};
use crate::feed::{ATTR_ALOFT, ATTR_RADIUS, ATTR_X, ATTR_Y, Feed};
use crate::flares::{self, End, Flares, Held, Site};
use glam::{Quat, Vec2, Vec3};
use std::cell::RefCell;
use std::collections::{BTreeMap, VecDeque};

/// What can be turned off, each a bit of [`Tuning::layers`].
pub const LAYERS: [&str; 13] = [
    "core",
    "sheath",
    "waves",
    "packets",
    "corona",
    "halo",
    "filaments",
    "arcs",
    "ends",
    "ignition",
    "sweep blur",
    "trail",
    "light",
];
pub mod layer {
    pub const CORE: u32 = 1;
    pub const SHEATH: u32 = 1 << 1;
    pub const WAVES: u32 = 1 << 2;
    pub const PACKETS: u32 = 1 << 3;
    pub const CORONA: u32 = 1 << 4;
    pub const HALO: u32 = 1 << 5;
    pub const FILAMENTS: u32 = 1 << 6;
    pub const ARCS: u32 = 1 << 7;
    pub const ENDS: u32 = 1 << 8;
    pub const LIFE: u32 = 1 << 9;
    pub const BLUR: u32 = 1 << 10;
    pub const TRAIL: u32 = 1 << 11;
    pub const LIGHT: u32 = 1 << 12;
}

/// Which look the beams have.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Pick {
    /// Their weapon's.
    #[default]
    Own,
    All(u8),
    /// The next one for each (to see them side by side).
    Each,
}

/// What the beams are drawn with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tuning {
    pub pick: Pick,
    pub layers: u32,
    /// How fast they stream (0: frozen).
    pub speed: f32,
    /// Their light is summed along the line, not taken from its nearest
    /// point.
    pub line_light: bool,
    /// How many light what is round them.
    pub lights: usize,
    pub flare_lights: usize,
    /// Which parts of the plasma at the ends of the lasers are drawn
    /// ([`flares::PARTS`]).
    pub parts: u32,
}

impl Default for Tuning {
    fn default() -> Self {
        Self {
            pick: Pick::Own,
            layers: (1 << LAYERS.len()) - 1,
            speed: 1.0,
            line_light: false,
            lights: crate::beams::MOST_LIGHTS,
            flare_lights: flares::MOST_LIGHTS,
            parts: (1 << flares::PARTS.len()) - 1,
        }
    }
}

thread_local! {
    static TUNING: RefCell<Option<Tuning>> = const { RefCell::new(None) };
}

pub fn tuning() -> Tuning {
    TUNING.with_borrow(|t| t.unwrap_or_default())
}

/// Take the settings' tuning.
pub fn start(env: &ae_render_sdk::scene::Env, cat: &Catalogue) {
    let d = Tuning::default();
    let look = env.setting("beams.look").unwrap_or("own");
    let t = Tuning {
        pick: match look {
            "own" => Pick::Own,
            "each" => Pick::Each,
            name => cat.look(name).map_or(Pick::Own, Pick::All),
        },
        layers: env.setting_or("beams.layers", d.layers),
        speed: env.setting_or("beams.speed", d.speed),
        line_light: env.setting_or("beams.line_light", 0u8) != 0,
        lights: env.setting_or("beams.lights", d.lights).min(crate::lights::MAX_LIGHTS),
        flare_lights: env.setting_or("bursts.lights", d.flare_lights).min(flares::MOST_FLARES),
        parts: env.setting_or("bursts.parts", d.parts),
    };
    TUNING.set(Some(t));
}

/// How much is on of a beam: its core, sheath, corona and filaments; how
/// spread its sheath is; its ignition's flash.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shown {
    pub on: [f32; 4],
    pub spread: f32,
    pub flash: f32,
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// A beam `age` seconds on, `off` seconds after it went off.
pub fn shown(l: &Life, age: f32, off: Option<f32>) -> Shown {
    // All of it is there at once: a thin core that flares, and the sheath
    // opening round it.
    let lit = smooth(0.0, l.ignite, age);
    let settled = smooth(l.ignite, l.ignite + l.settle, age);
    let mut s = Shown {
        on: [
            1.0,
            0.55 + 0.45 * lit,
            lit,
            smooth(0.5 * l.ignite, l.ignite + l.settle, age),
        ],
        spread: 0.45 + 0.75 * lit - 0.2 * settled,
        flash: l.flash * (0.6 + 0.4 * lit) * (1.0 - settled),
    };
    if let Some(off) = off {
        let gone = (off / l.shutdown).clamp(0.0, 1.0);
        let left = 1.0 - gone;
        s.on[0] *= 1.0 - smooth(0.0, 0.4, gone);
        s.on[1] *= left * left;
        s.on[2] *= 1.0 - smooth(0.0, l.residual, off);
        s.on[3] *= 1.0 - smooth(0.0, 0.7, gone);
        s.spread *= 1.0 + 0.6 * gone;
        s.flash = 0.0;
    }
    s
}

/// How long after it went off something of it is still there.
fn lingers(l: &Life) -> f32 {
    l.shutdown.max(l.residual)
}

/// The life of a flash: it shuts down within its `life` seconds. One too
/// short for its phases has them all quicker.
pub fn flash_shown(l: &Life, age: f32, life: f32) -> Shown {
    let all = l.ignite + l.settle + lingers(l);
    let k = (all / (0.85 * life)).max(1.0);
    let l = Life {
        ignite: l.ignite / k,
        settle: l.settle / k,
        shutdown: l.shutdown / k,
        residual: l.residual / k,
        ..*l
    };
    let end = life - lingers(&l);
    shown(&l, age, (age > end).then_some(age - end))
}

/// A direction across `dir` for a beam that has none yet.
pub fn side_of(dir: Vec3) -> Vec3 {
    let axis = if dir.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    dir.cross(axis).normalize()
}

/// `side`, across `was`, turned with it to `dir` by the shortest way: the
/// plasma does not spin round a beam that turns.
pub fn turned(side: Vec3, was: Vec3, dir: Vec3) -> Vec3 {
    // Turned right about, any axis across it will do: its own side is one.
    let side = if was.dot(dir) < -0.9999 {
        side
    } else {
        Quat::from_rotation_arc(was, dir) * side
    };
    (side - dir * side.dot(dir))
        .try_normalize()
        .unwrap_or_else(|| side_of(dir))
}

struct Ray {
    seed: u32,
    /// The stream's clock when it came on, and how long it has been on and off
    /// by the game's.
    born: f64,
    age: f32,
    off: Option<f32>,
    from: Vec3,
    to: Vec3,
    dir: Vec3,
    side: Vec3,
    /// Where it was, the newest last: how long ago, its ends.
    was: VecDeque<(f32, Vec3, Vec3)>,
    seen: bool,
    /// How long it has been stopped at its gun ([`stopped`]), seconds.
    held: f32,
    /// Its two ends: at the gun and where it burns.
    muzzle: End,
    impact: End,
}

/// Sorted cells, (row, column), and where they lie close enough together
/// ([`Cells::TABLE_PER_CELL`] a cell at most) a table of where each one's run
/// starts: a lookup is two reads. Else a row's run is found by binary search,
/// so time and memory follow the number of cells and not how far apart they
/// lie.
struct Cells {
    keys: Vec<(i32, i32)>,
    first: (i32, i32),
    last: (i32, i32),
    /// The table's first column and its columns (0: no table).
    column: i32,
    columns: usize,
    start: Vec<u32>,
}

impl Cells {
    const TABLE_PER_CELL: i64 = 8;
    const TABLE_MIN: i64 = 1 << 12;

    /// `keys` ascending, at least one.
    fn new(keys: Vec<(i32, i32)>) -> Self {
        let (first, last) = (keys[0], keys[keys.len() - 1]);
        let (lo, hi) = (keys.iter()).fold((i32::MAX, i32::MIN), |(lo, hi), k| (lo.min(k.1), hi.max(k.1)));
        let (rows, columns) = (last.0 as i64 - first.0 as i64 + 1, hi as i64 - lo as i64 + 1);
        let most = (keys.len() as i64 * Self::TABLE_PER_CELL).max(Self::TABLE_MIN);
        let mut cells = Self {
            first,
            last,
            column: lo,
            columns: 0,
            start: Vec::new(),
            keys,
        };
        if rows.saturating_mul(columns) <= most {
            cells.columns = columns as usize;
            cells.start = vec![0; rows as usize * cells.columns + 1];
            for i in 0..cells.keys.len() {
                let at = cells.of(cells.keys[i]);
                cells.start[at + 1] += 1;
            }
            for i in 1..cells.start.len() {
                cells.start[i] += cells.start[i - 1];
            }
        }
        cells
    }

    fn of(&self, (z, x): (i32, i32)) -> usize {
        (z - self.first.0) as usize * self.columns + (x - self.column) as usize
    }

    /// The places of the keys in row `z` (within the keys' rows), columns
    /// `x0..=x1`.
    fn row(&self, z: i32, x0: i32, x1: i32) -> std::ops::Range<usize> {
        if self.columns == 0 {
            let lo = self.keys.partition_point(|&k| k < (z, x0));
            let hi = self.keys.partition_point(|&k| k <= (z, x1));
            return lo..hi.max(lo);
        }
        let (x0, x1) = (x0.max(self.column), x1.min(self.column + self.columns as i32 - 1));
        if x0 > x1 {
            return 0..0;
        }
        self.start[self.of((z, x0))] as usize..self.start[self.of((z, x1)) + 1] as usize
    }
}

/// The beams that are on, and those that went off a moment ago.
#[derive(Default)]
pub struct Rays {
    /// How far back the looks draw where a beam was, seconds.
    keeps: f32,
    rays: BTreeMap<u64, Ray>,
    /// The game's clock a frame ago, and the stream's.
    now: Option<f32>,
    dt: f32,
    /// What the sim said of late: where the ground burns, when it said so, and
    /// the beams found there.
    burns: Vec<(Vec2, f32, Vec<u64>)>,
    stream: f64,
    observer: Option<u32>,
}

/// How long before a beam as drawn gets there the sim says that it burns a
/// place, seconds: two ticks and a frame.
const SAID_BEFORE: f32 = 0.09;
/// How far apart the places where a beam was are kept, seconds, however fast
/// the frames come (the last frame's is always kept).
const WAS_APART: f32 = 0.004;
/// How long a beam that is stopped at its gun is drawn as it was, seconds. In
/// a crowd others brush past the muzzle for some ticks at a time: the sim's
/// beam is on and ends where it starts, and drawn so it would go off, and
/// flash as it came on again.
const HOLDS: f32 = 0.3;

/// Whether a beam of this length and way ends at its gun.
pub fn stopped(way: Vec3) -> bool {
    way.length_squared() < 1e-4
}

impl Rays {
    /// None were on.
    pub fn clear(&mut self) {
        self.rays.clear();
        self.burns.clear();
    }

    /// The beams `lines` (by entity) at `now`, as `observer` sees them. Those
    /// that were on when it began to look have no ignition. True for a new
    /// observer.
    pub fn follow(
        &mut self,
        now: f32,
        observer: u32,
        lines: impl IntoIterator<Item = (u64, [f32; 3], [f32; 3])>,
    ) -> bool {
        let dt = self.now.map_or(0.0, |was| (now - was).clamp(0.0, 0.25));
        let begins = self.observer != Some(observer);
        if begins {
            self.rays.clear();
            self.burns.clear();
        }
        (self.now, self.observer, self.dt) = (Some(now), Some(observer), dt);
        self.stream += (dt * tuning().speed) as f64;
        for r in self.rays.values_mut() {
            r.seen = false;
        }
        for (entity, from, to) in lines {
            let (from, mut to) = (Vec3::from(from), Vec3::from(to));
            let mut held = 0.0;
            if stopped(to - from) {
                let Some(r) = self.rays.get(&entity).filter(|r| r.off.is_none() && r.held < HOLDS) else {
                    continue;
                };
                held = r.held + dt;
                to = from + (r.to - r.from);
            }
            let Some(dir) = (to - from).try_normalize() else {
                continue;
            };
            let r = self.rays.entry(entity).or_insert_with(|| Ray {
                seed: (entity as u32 ^ (entity >> 32) as u32).wrapping_mul(0x9e37_79b9) ^ 0x5bd1_e995,
                born: self.stream,
                age: if begins { 10.0 } else { 0.0 },
                off: None,
                from,
                to,
                dir,
                side: side_of(dir),
                was: VecDeque::new(),
                seen: true,
                held: 0.0,
                muzzle: End::default(),
                impact: End::default(),
            });
            if r.off.take().is_some() {
                // On again under its old name: a new beam, with its old seed.
                (r.age, r.born) = (0.0, self.stream);
                r.was.clear();
                (r.muzzle, r.impact) = (End::default(), End::default());
            }
            r.side = turned(r.side, r.dir, dir);
            if dt > 0.0 {
                r.age += dt;
                for w in &mut r.was {
                    w.0 += dt;
                }
                let n = r.was.len();
                if n > 1 && r.was[n - 2].0 - r.was[n - 1].0 < WAS_APART {
                    r.was.pop_back();
                }
                r.was.push_back((dt, r.from, r.to));
                // One from before what is drawn, to find where it was then.
                while r.was.get(1).is_some_and(|w| w.0 >= self.keeps) {
                    r.was.pop_front();
                }
            }
            (r.from, r.to, r.dir, r.seen, r.held) = (from, to, dir, true, held);
        }
        for r in self.rays.values_mut().filter(|r| !r.seen) {
            r.off = Some(r.off.map_or(0.0, |off| off + dt));
        }
        begins
    }

    /// What stands at their ends, in a new frame of the sim's: the rows of
    /// `feed` (buildings and wrecks with them). The sim does not say it.
    pub fn stand(&mut self, feed: &Feed) {
        let Some(now) = self.now else { return };
        const CELL: f32 = 32.0;
        let cell = |p: Vec2| ((p.x / CELL).floor() as i32, (p.y / CELL).floor() as i32);
        // The ends by cell, (row, column): a row's cells are one run.
        let mut ends: Vec<((i32, i32), Vec2, &mut End)> = (self.rays.values_mut())
            .filter(|r| r.off.is_none())
            .map(|r| {
                let at = Vec2::new(r.to.x, r.to.z);
                let (x, z) = cell(at);
                ((z, x), at, &mut r.impact)
            })
            .collect();
        if ends.is_empty() {
            return;
        }
        ends.sort_unstable_by_key(|e| e.0);
        let cells = Cells::new(ends.iter().map(|e| e.0).collect());
        let f = |attr: usize, row: usize| f32::from_bits(feed.columns[attr][row]);
        // Row by row: where several stand at an end, the last is what it met.
        // (No steady beam shoots at what flies.)
        for row in (0..feed.len()).filter(|&r| f(ATTR_ALOFT, r) == 0.0) {
            let middle = Vec2::new(f(ATTR_X, row), f(ATTR_Y, row));
            let reach = 1.15 * f(ATTR_RADIUS, row) + 0.7;
            let (lo, hi) = (cell(middle - reach), cell(middle + reach));
            for z in lo.1.max(cells.first.0)..=hi.1.min(cells.last.0) {
                for (_, at, end) in &mut ends[cells.row(z, lo.0, hi.0)] {
                    if at.distance_squared(middle) < reach * reach {
                        end.stands(now, middle);
                    }
                }
            }
        }
    }

    /// What goes on at the ends of them, into `flares`: at the gun, and where
    /// one burns the ground (`burns`, the sim's word) or what stands there.
    pub fn ends(&mut self, cat: &Catalogue, t: &Tuning, burns: &[Vec2], flares: &mut Flares) {
        let (Some(last), Some(now)) = (cat.looks.len().checked_sub(1), self.now) else {
            return;
        };
        // The sim names no beam for what it says: it is those whose ends are
        // there (several may burn one place). It says it at the tick's start,
        // and a beam as drawn gets there by its end.
        self.burns.extend(burns.iter().map(|&at| (at, now, Vec::new())));
        for (at, _, told) in &mut self.burns {
            for (&entity, r) in self.rays.iter_mut().filter(|(_, r)| r.off.is_none()) {
                if !told.contains(&entity) && passed(r, *at) < 1.0 {
                    r.impact.burns(now);
                    told.push(entity);
                }
            }
        }
        self.burns.retain(|b| now - b.1 < SAID_BEFORE);
        let steady = cat.steady;
        for (k, (&entity, r)) in self.rays.iter_mut().enumerate() {
            let l = &cat.looks[picked(t.pick, steady.look, k, cat).min(last as u8) as usize];
            if r.off.is_some_and(|off| off >= lingers(&l.life)) {
                continue; // Only the wake remains.
            }
            let s = shown(&l.life, r.age, r.off);
            let time = (self.stream - r.born) as f32;
            let w = std::f32::consts::TAU / l.waves.length;
            let swell = ((r.from.distance(r.to) - l.waves.speed * time) * w).sin();
            let mut hold = |end: &mut End, burst: Option<u8>, site: Site| {
                if let Some(burst) = burst {
                    let h = Held {
                        end,
                        burst,
                        site,
                        color: steady.color,
                        seed: r.seed ^ site.met as u32,
                        time,
                        side: r.side,
                        shown: &s,
                        off: r.off.is_some(),
                        swell,
                    };
                    flares.hold(cat, t, h);
                }
            };
            hold(
                &mut r.muzzle,
                steady.bursts.muzzle,
                Site::muzzle(r.from, r.dir, steady.width),
            );
            // The settings' beams have no sim to say it.
            match shown_on(entity) {
                Some(met::GROUND) if (now * 10.0).floor() != ((now - self.dt) * 10.0).floor() => {
                    r.impact.burns(now);
                }
                Some(met::UNIT) => r.impact.stands(now, Vec2::new(r.to.x, r.to.z)),
                _ => {}
            }
            let centre = r.impact.centre();
            let site = match r.impact.met(now) {
                0 => continue,
                met::UNIT => Site::unit(r.to, r.dir, centre, steady.width),
                _ => Site::ground(r.to, r.dir, steady.width),
            };
            hold(&mut r.impact, steady.bursts.impact, site);
        }
    }

    /// What there is to draw of them.
    pub fn draw(&mut self, cat: &Catalogue, out: &mut Vec<Ribbon>) {
        let (t, steady) = (tuning(), cat.steady);
        let Some(last) = cat.looks.len().checked_sub(1) else {
            return;
        };
        self.keeps = cat
            .looks
            .iter()
            .map(|l| l.sweep.trail.max(l.sweep.exposure))
            .fold(0.0, f32::max);
        let keep = cat
            .looks
            .iter()
            .map(|l| lingers(&l.life).max(l.sweep.trail))
            .fold(0.0, f32::max);
        self.rays.retain(|_, r| r.off.is_none_or(|off| off < keep));
        for (k, r) in self.rays.values().enumerate() {
            let which = picked(t.pick, steady.look, k, cat).min(last as u8);
            let l = &cat.looks[which as usize];
            let s = if t.layers & layer::LIFE != 0 {
                shown(&l.life, r.age, r.off)
            } else if r.off.is_none() {
                shown(&l.life, 10.0, None)
            } else {
                continue;
            };
            if r.off.is_none_or(|off| off < lingers(&l.life)) {
                let ribbon = Ribbon::new(r.from.into(), r.to.into(), 1.0, steady.width, steady.color);
                out.push(ribbon.ray(which, r.seed, (self.stream - r.born) as f32, r.side, &s));
            }
            swept(l, r, &t, &steady, out);
        }
    }
}

/// How near to `p` the end of `r` came since the last frame, metres.
fn passed(r: &Ray, p: Vec2) -> f32 {
    let mut to = Vec2::new(r.to.x, r.to.z);
    let mut near = to.distance(p);
    for w in r.was.iter().rev().take(1) {
        let from = Vec2::new(w.2.x, w.2.z);
        let d = to - from;
        let k = ((p - from).dot(d) / d.length_squared().max(1e-6)).clamp(0.0, 1.0);
        near = near.min((from + d * k).distance(p));
        to = from;
    }
    near
}

/// The look the `k`th beam has, whose weapon's is `own`.
pub fn picked(pick: Pick, own: u8, k: usize, cat: &Catalogue) -> u8 {
    match pick {
        Pick::Own => own,
        Pick::All(look) => look,
        Pick::Each => (k % cat.looks.len().max(1)) as u8,
    }
}

/// The surfaces a beam that turns has swept: over its exposure, and its
/// trail's. Both stay within what it burned: they go only between places it
/// was at, and no farther out than the shorter of two.
fn swept(l: &BeamLook, r: &Ray, t: &Tuning, steady: &Steady, out: &mut Vec<Ribbon>) {
    let radius = crate::beams::WIDTH * steady.width;
    let mut sheet = |new: (Vec3, Vec3), old: (Vec3, Vec3), bright: [f32; 2], ages: Option<[f32; 2]>| {
        let (a, b) = (new.1 - new.0, old.1 - old.0);
        let long = a.length().min(b.length());
        let (a, b) = (
            new.0 + a.normalize_or_zero() * long,
            old.0 + b.normalize_or_zero() * long,
        );
        let apart = a.distance(b);
        if apart > 0.02 * radius {
            // A beam's light `shared` by all it swept: the fainter the wider.
            let k = if ages.is_none() {
                (2.0 * radius / apart).min(1.0)
            } else {
                1.0
            };
            out.push(
                Ribbon::new(
                    new.0.into(),
                    a.into(),
                    bright[0] * k,
                    bright[1] * k,
                    l.sheath.color.unwrap_or(steady.color),
                )
                .sheet(r.seed, old.0.into(), b.into(), ages),
            );
        }
    };
    if r.off.is_none() && t.layers & layer::BLUR != 0 && l.sweep.blur > 0.0 {
        // Where it was an exposure ago, between the two it was at about then.
        let mut after = (0.0, r.from, r.to);
        for &w in r.was.iter().rev() {
            if w.0 >= l.sweep.exposure {
                let k = (l.sweep.exposure - after.0) / (w.0 - after.0).max(1e-6);
                after = (w.0, after.1.lerp(w.1, k), after.2.lerp(w.2, k));
                break;
            }
            after = w;
        }
        let far = after.2.distance(r.to);
        let k = (l.sweep.extent / far.max(1e-6)).min(1.0);
        let old = (r.from.lerp(after.1, k), r.to.lerp(after.2, k));
        sheet((r.from, r.to), old, [l.sweep.blur, 0.0], None);
    }
    if t.layers & layer::TRAIL != 0 && l.sweep.trail > 0.0 {
        // Sample at equal time intervals independent of the display rate.
        // After switch-off the history stays put while both edges cool.
        let off = r.off.unwrap_or_default();
        let span = l.sweep.trail - off;
        if span <= 0.0 {
            return;
        }
        let mut recent = (0.0, r.from, r.to);
        let mut new = recent;
        let mut history = r.was.iter().rev().copied().peekable();
        for i in 1..=8 {
            let ago = (i as f32 * l.sweep.trail / 8.0).min(span);
            while history.peek().is_some_and(|w| w.0 < ago) {
                recent = history.next().unwrap();
            }
            let old = if let Some(w) = history.peek() {
                let k = (ago - recent.0) / (w.0 - recent.0).max(1e-6);
                (ago, recent.1.lerp(w.1, k), recent.2.lerp(w.2, k))
            } else {
                recent
            };
            let ages = [new.0, old.0].map(|age| (age + off) / l.sweep.trail);
            sheet((new.1, new.2), (old.1, old.2), [l.sweep.trail_bright; 2], Some(ages));
            if ago >= span || history.peek().is_none() {
                break;
            }
            new = old;
        }
    }
}

/// What one of [`show`]'s burns; none of the sim's is one.
fn shown_on(entity: u64) -> Option<u8> {
    let k = u64::MAX - entity;
    (k < 1 << 20).then_some(if k % 4 < 2 { met::GROUND } else { met::UNIT })
}

/// `n` beams about `focus` that go through it all (the `beams.show` setting),
/// as the sim would send them: they stand, turn, change their length and go
/// off and on.
pub fn show(n: u32, focus: Vec3, now: f32, converge: bool) -> Vec<(u64, [f32; 3], [f32; 3])> {
    // Stress overlapping light volumes with a ring firing at one spot.
    if converge {
        return (0..n)
            .map(|k| {
                let a = k as f32 * std::f32::consts::TAU / n as f32;
                let from = focus + Vec3::new(60.0 * a.cos(), 8.0, 60.0 * a.sin());
                (u64::MAX - k as u64, from.into(), focus.into())
            })
            .collect();
    }
    let wide = (n as f32).sqrt().ceil().max(1.0) as u32;
    (0..n)
        .filter(|k| k % 4 != 3 || (now + 0.3 * *k as f32) % 2.0 < 1.6)
        .map(|k| {
            let place = |i: u32, n: u32| i as f32 - 0.5 * (n - 1) as f32;
            let from = focus
                + Vec3::new(
                    place(k % wide, wide) * 45.0 - 20.0,
                    5.0,
                    place(k / wide, n.div_ceil(wide)) * 14.0,
                );
            let (turn, long) = match k % 4 {
                // It sweeps, over ground of any shape.
                1 => (
                    0.5 * (1.5 * now).sin(),
                    50.0 + 12.0 * (4.1 * now).sin() + if now % 1.0 < 0.5 { 8.0 } else { 0.0 },
                ),
                2 => (0.0, 20.0),
                _ => (0.0, 60.0),
            };
            // Two of four burn the ground, as high as the focus.
            let down = if k % 4 < 2 { -5.0 / long } else { -0.04 };
            let dir = Vec3::new(turn.cos(), down, turn.sin());
            (u64::MAX - k as u64, from.into(), (from + dir * long).into())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cells_find_the_keys_of_a_row_by_table_or_by_search() {
        let mut seed = 7u32;
        let mut next = |n: i32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as i32 % n - n / 2
        };
        // Close together (a table) and far apart (a search).
        for spread in [40, 1 << 20] {
            let mut keys: Vec<(i32, i32)> = (0..300).map(|_| (next(spread), next(spread))).collect();
            keys.sort_unstable();
            let cells = Cells::new(keys.clone());
            assert_eq!(cells.columns > 0, spread == 40);
            for _ in 0..2000 {
                let (z, x0) = (next(spread).clamp(cells.first.0, cells.last.0), next(spread));
                let x1 = x0 + next(8).abs();
                let found: Vec<_> = keys[cells.row(z, x0, x1)].to_vec();
                let all: Vec<_> = keys
                    .iter()
                    .copied()
                    .filter(|&(kz, kx)| kz == z && (x0..=x1).contains(&kx))
                    .collect();
                assert_eq!(found, all, "row {z}, columns {x0}..={x1}");
            }
        }
    }

    const LIFE: Life = Life {
        ignite: 0.04,
        flash: 1.0,
        settle: 0.07,
        shutdown: 0.06,
        residual: 0.09,
    };

    fn at(turn: f32) -> Vec<(u64, [f32; 3], [f32; 3])> {
        vec![(7, [0.0; 3], [90.0 * turn.cos(), 0.0, 90.0 * turn.sin()])]
    }

    /// The game's, whose steady beams have the look that leaves a blur and a
    /// trail (`gamma`, the game's own, leaves neither).
    fn sweeping() -> Catalogue {
        let mut cat = crate::fx::tests::cat().clone();
        cat.steady.look = cat.look("heavy_sweep").unwrap();
        cat
    }

    #[test]
    fn a_beam_is_all_there_at_once_and_its_core_goes_first() {
        let first = shown(&LIFE, 0.0, None);
        assert_eq!(first.on[0], 1.0, "its core");
        assert!(first.flash > 0.5 && first.spread < 0.5);
        let steady = shown(&LIFE, 5.0, None);
        assert_eq!((steady.on, steady.spread, steady.flash), ([1.0; 4], 1.0, 0.0));
        let going = shown(&LIFE, 5.0, Some(0.03));
        assert_eq!(going.on[0], 0.0, "what is left is no beam");
        assert!(going.on[1] > 0.0 && going.spread > 1.0);
        assert_eq!(shown(&LIFE, 5.0, Some(0.09)).on, [0.0; 4]);
        // A flash is gone within its life, a short one too.
        for life in [0.2, 0.05] {
            assert!(flash_shown(&LIFE, 0.5 * life, life).on[0] > 0.9, "{life}");
            assert!(
                flash_shown(&LIFE, 0.999 * life, life).on.iter().all(|&v| v < 0.05),
                "{life}"
            );
        }
    }

    #[test]
    fn its_side_turns_with_it_and_never_flips() {
        let mut dir = Vec3::X;
        let mut side = side_of(dir);
        // All round, over the poles too.
        for k in 1..=2000 {
            let a = k as f32 * 0.02;
            let next = Vec3::new(a.cos() * (0.7 * a).cos(), (0.7 * a).sin(), a.sin() * (0.7 * a).cos()).normalize();
            let to = turned(side, dir, next);
            assert!(to.dot(next).abs() < 1e-4 && (to.length() - 1.0).abs() < 1e-4);
            assert!(to.dot(side) > 0.99, "a jump at {k}");
            (dir, side) = (next, to);
        }
        // Right about, and not at all.
        let back = turned(side, dir, -dir);
        assert!(back.is_finite() && back.dot(dir).abs() < 1e-4);
        assert!(turned(side, dir, dir).dot(side) > 0.9999);
    }

    #[test]
    fn a_beam_stopped_at_its_gun_for_a_moment_stays_on() {
        let mut rays = Rays::default();
        let dt = 1.0 / 60.0;
        let stopped = vec![(7, [1.0, 0.0, 0.0], [1.0, 0.0, 0.0])];
        let mut now = 0.0;
        let mut go = |rays: &mut Rays, line: &[(u64, [f32; 3], [f32; 3])], frames: u32| {
            for _ in 0..frames {
                now += dt;
                rays.follow(now, 0, line.to_vec());
            }
        };
        go(&mut rays, &at(0.0), 60);
        let age = rays.rays[&7].age;
        go(&mut rays, &stopped, 8);
        let r = &rays.rays[&7];
        assert_eq!((r.off, r.from, r.to), (None, Vec3::X, Vec3::new(91.0, 0.0, 0.0)));
        go(&mut rays, &at(0.0), 1);
        assert!(rays.rays[&7].age > age, "it did not come on again");
        go(&mut rays, &stopped, 30);
        assert!(rays.rays[&7].off.is_some(), "stopped for good it goes off");
    }

    #[test]
    fn a_sweep_cools_at_the_same_rate_across_frame_rates() {
        let cat = &sweeping();
        for hz in [30, 60, 144, 240, 1000] {
            let mut rays = Rays::default();
            let mut out = Vec::new();
            for frame in 0..=hz {
                let now = frame as f32 / hz as f32;
                rays.follow(now, 0, at(now.min(0.5)));
                out.clear();
                rays.draw(cat, &mut out);
                assert!(rays.rays[&7].was.len() < 64, "{hz} Hz: {}", rays.rays[&7].was.len());
                if frame == hz / 2 {
                    let wake: Vec<_> = out
                        .iter()
                        .filter(|r| r.flight[1] > 0.0 && r.look[2] == crate::beams::SHEET)
                        .collect();
                    assert_eq!(wake.len(), 8);
                    for (i, strip) in wake.iter().enumerate() {
                        assert!((strip.flight[0] - i as f32 / 8.0).abs() < 1e-5);
                        assert!((strip.flight[1] - (i + 1) as f32 / 8.0).abs() < 1e-5);
                    }
                }
            }
            assert_eq!(out.len(), 1, "stationary beam has no wake");
        }
    }

    #[test]
    fn the_games_steady_beam_leaves_nothing_where_it_was() {
        let cat = crate::fx::tests::cat();
        let (mut rays, mut out) = (Rays::default(), Vec::new());
        for k in 0..60 {
            rays.follow(k as f32 / 60.0, 0, at(0.02 * k as f32));
            out.clear();
            rays.draw(cat, &mut out);
            assert!(out.iter().all(|r| r.look[2] != crate::beams::SHEET), "frame {k}");
        }
        assert_eq!(out.len(), 1);
    }

    #[test]
    fn a_beam_keeps_its_phase_while_it_turns_and_lingers_when_it_is_off() {
        let cat = &sweeping();
        let draw = |r: &mut Rays| {
            let mut out = Vec::new();
            r.draw(cat, &mut out);
            out
        };
        let mut rays = Rays::default();
        // Nothing yet, so that it comes on before the observer's eyes.
        rays.follow(0.0, 0, []);
        rays.follow(0.02, 0, at(0.0));
        let first = draw(&mut rays)[0];
        assert!(first.flight[1] > 0.0, "it flashes");
        for k in 0..30 {
            rays.follow(0.04 + 0.02 * k as f32, 0, at(0.02 * k as f32));
        }
        let all = draw(&mut rays);
        let later = all[0];
        assert_eq!(later.look[1], first.look[1], "the same seed");
        assert!((later.flight[0] - 0.6).abs() < 1e-3 && later.flight[1] == 0.0);
        // It turned: a blur behind it, fainter than it.
        let blur = all.iter().find(|r| r.look[2] == crate::beams::SHEET).expect("a blur");
        assert!(blur.from[3] < 0.5 && blur.to[3] == 0.0);
        let apart = Vec3::from_slice(&blur.life).distance(Vec3::from_slice(&blur.to));
        assert!((0.5..9.0).contains(&apart), "{apart}");
        // Off: a glow with no core, then nothing.
        rays.follow(0.64, 0, []);
        rays.follow(0.68, 0, []);
        let off = draw(&mut rays);
        assert_eq!(off[0].life[0], 0.0);
        assert!(off.len() > 1);
        assert!(
            off[1..]
                .iter()
                .all(|r| r.look[2] == crate::beams::SHEET && r.flight[1] > r.flight[0] && r.flight[0] > 0.0)
        );
        rays.follow(0.79, 0, []);
        let wake = draw(&mut rays);
        assert!(!wake.is_empty() && wake.iter().all(|r| r.look[2] == crate::beams::SHEET));
        rays.follow(0.9, 0, []);
        assert!(draw(&mut rays).is_empty());
        // A new observer sees what is on as it is, not coming on.
        rays.follow(1.0, 1, at(0.0));
        assert_eq!(draw(&mut rays)[0].flight[1], 0.0);
    }

    #[test]
    fn a_burn_is_of_the_beams_that_get_there() {
        let cat = crate::fx::tests::cat();
        let (mut rays, mut flares) = (Rays::default(), Flares::default());
        // Two beams sweep over one place, a third ends elsewhere.
        let lines =
            |x: f32| [(1, 0.0, x), (2, 5.0, x), (3, 0.0, x + 30.0)].map(|(e, z, x)| (e, [0.0, 9.0, z], [x, 0.0, 0.0]));
        let t = Tuning::default();
        let mut met = Vec::new();
        for k in 0..12 {
            let now = k as f32 / 60.0;
            rays.follow(now, 0, lines(40.0 + k as f32));
            flares.begin(now, Vec3::Y * 50.0, 900.0, None);
            // Said as the tick begins; they are there three frames later.
            let said = [Vec2::new(43.5, 0.0)];
            rays.ends(cat, &t, if k == 1 { &said } else { &[] }, &mut flares);
            met.push(rays.rays.values().map(|r| r.impact.met(now)).collect::<Vec<_>>());
        }
        assert_eq!(met[2], [0, 0, 0]);
        assert_eq!(met[4], [met::GROUND, met::GROUND, 0]);
        assert_eq!(met[11], [0; 3], "not said again");
        // What stands at an end is found by its row.
        let mut feed = Feed::default();
        let mut words = [0u32; crate::feed::ATTRIBUTE_COUNT];
        (words[ATTR_X], words[ATTR_Y]) = (90f32.to_bits(), 12f32.to_bits());
        words[ATTR_RADIUS] = 20f32.to_bits();
        for (c, w) in feed.columns.iter_mut().zip(words) {
            c.push(w);
        }
        feed.entities.push(7);
        rays.stand(&feed);
        assert_eq!(rays.rays[&3].impact.met(11.0 / 60.0), met::UNIT);
    }
}
