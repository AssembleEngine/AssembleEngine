//! The zoomed-out icons' groups: a side's units of one role that stand
//! where their icons would overlap share an icon (`icons.rs` draws them).
//!
//! The groups are kept from tick to tick, so they hold as units move: a unit
//! leaves its group only once it is [`APART`] times the distance it joined
//! at away. The camera's distance sets how far apart they are ([`Zoom`]):
//! a zoom out only merges groups and a zoom in only splits them, by default
//! once, when it has ended. Distances are on the ground, in metres, so
//! panning and turning the camera change no group.
//!
//! What is drawn follows the groups smoothly: each has an offset from its
//! place that decays ([`Clusters::advance`]), set as it changes so that
//! nothing jumps, and a group taken into another slides towards it as it
//! fades. No icon crosses the screen: past [`SLIDE`] it fades in or out.
//!
//! Plain data in and out, so the host's tests run it.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// The camera's distance between two levels.
#[cfg(test)]
const STEP: f32 = std::f32::consts::SQRT_2;
/// A unit leaves its group at this times the distance it joins at.
pub const APART: f32 = 1.8;
/// Two groups merge while the camera rests at this part of the distance
/// their icons would touch at.
const TOUCH: f32 = 0.7;
/// The spring that takes an icon to its place, per second: nine tenths of
/// the way in 0.35 s.
const PULL: f32 = 11.0;
/// How long a group's icon takes to appear, or to fade into another's.
const FADE: f32 = 0.3;
/// The most a group's icon moves as it appears or goes, in single icons'
/// widths: from or to a place further off it fades instead.
const SLIDE: f32 = 1.5;
/// An icon keeps its place beside the others until a better one is this
/// many icon widths away.
const HOLD: f32 = 0.7;
const NONE: u32 = u32::MAX;

/// What a unit is to the player (its icon's shape). In the order they are
/// drawn, the last on top.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum Role {
    Light = 0,
    Gunner = 1,
    Amphibious = 2,
    Heavy = 3,
    Building = 4,
}

impl Role {
    /// Its icon's size, of a light unit's.
    pub fn scale(self) -> f32 {
        match self {
            Role::Light | Role::Gunner => 1.0,
            Role::Amphibious => 1.1,
            Role::Heavy => 1.3,
            Role::Building => 1.5,
        }
    }
}

/// A unit this tick; the slice is ascending by entity.
#[derive(Clone, Copy, Debug)]
pub struct Unit {
    pub entity: u64,
    pub side: u32,
    pub role: Role,
    pub pos: [f32; 2],
    /// Where it was a tick ago.
    pub prev: [f32; 2],
    pub radius: f32,
}

#[derive(Clone, Debug)]
pub struct Cluster {
    pub side: u32,
    pub role: Role,
    pub count: u32,
    /// Its units' mean place, now and a tick ago, nudged.
    pub pos: [f32; 2],
    pub prev: [f32; 2],
    pub radius: f32,
    /// Its place beside other icons, from its units' mean.
    nudge: [f32; 2],
    /// Where it would be nudged to now: `nudge` follows once they are
    /// [`HOLD`] apart.
    want: [f32; 2],
    offset: [f32; 2],
    /// The offset's change a second.
    speed: [f32; 2],
    /// Its size of a single icon's ([`grown`]), as drawn.
    pub size: f32,
    pub alpha: f32,
    /// The first unit's id: ties in the draw order.
    pub id: u64,
}

impl Cluster {
    /// Where it is drawn, `alpha` between the last two ticks.
    pub fn at(&self, alpha: f32) -> [f32; 2] {
        [0, 1].map(|k| self.prev[k] + (self.pos[k] - self.prev[k]) * alpha + self.offset[k])
    }
}

/// An icon on its way into the group `into`, then gone.
#[derive(Clone, Debug)]
pub struct Leaving {
    pub cluster: Cluster,
    into: u32,
    /// Where it stops, from the group's place ([`SLIDE`]).
    stop: [f32; 2],
}

/// The camera on the ground, for the nudges: the screen's right and up in
/// world (x, y), each as long as a metre there looks.
#[derive(Clone, Copy, Debug)]
pub struct Axes {
    pub right: [f32; 2],
    pub up: [f32; 2],
}

/// The size of a group of `count`, of a single unit's: twice at 256.
pub fn grown(count: u32) -> f32 {
    1.0 + ((count.max(1) as f32).log2() / 8.0).min(1.0)
}

/// The level of a camera `distance` metres away, coming from `last`: it
/// changes a tenth of a level late, so a camera at rest keeps its own.
pub fn level(distance: f32, last: Option<i32>) -> i32 {
    let at = distance.max(1.0).log2() * 2.0;
    match last {
        Some(l) if at > l as f32 - 0.1 && at < l as f32 + 1.1 => l,
        _ => at.floor() as i32,
    }
}

/// The camera distance the groups are made for.
#[derive(Clone, Copy, Debug)]
pub struct Zoom {
    made: Option<f32>,
    level: Option<i32>,
    last: f32,
    /// How long the camera's distance has been still, seconds.
    still: f32,
    /// How long it is still before a zoom has ended.
    rest: f32,
}

impl Default for Zoom {
    fn default() -> Self {
        Self::new(Self::REST)
    }
}

impl Zoom {
    /// By default, how long the distance is still before a zoom has ended.
    pub const REST: f32 = 0.12;

    /// A zoom ends once the distance is still `rest` seconds.
    pub fn new(rest: f32) -> Self {
        Self {
            made: None,
            level: None,
            last: 0.0,
            still: 0.0,
            rest,
        }
    }
    /// Doublings from the groups' distance: under the first a zoom changes
    /// no group, past the second the groups change before it ends.
    const NEAR: f32 = 0.3;
    const FAR: f32 = 2.0;

    /// The distance to make groups for with the camera `distance` metres
    /// away, `dt` seconds on. `steps`: at each [`level`], as it is reached;
    /// else once a zoom has ended.
    pub fn update(&mut self, distance: f32, dt: f32, steps: bool) -> f32 {
        let distance = distance.max(1.0);
        let moved = (distance / self.last.max(1.0)).log2().abs();
        self.still = if moved > 0.1 * dt { 0.0 } else { self.still + dt };
        self.last = distance;
        if steps {
            let l = level(distance, self.level);
            self.level = Some(l);
            self.made = Some(distance_of(l));
            return distance_of(l);
        }
        self.level = None;
        let off = self.made.map_or(f32::MAX, |m| (distance / m).log2().abs());
        if off > Self::FAR || off > Self::NEAR && self.still >= self.rest {
            self.made = Some(distance);
        }
        self.made.unwrap_or(distance)
    }
}

/// The camera distance `level` stands for (its middle).
pub fn distance_of(level: i32) -> f32 {
    ((level as f32 + 0.5) * 0.5).exp2()
}

/// A fixed hash of a cell: a module has no random source for the default
/// one's keys.
#[derive(Default)]
struct CellHash(u64);

impl Hasher for CellHash {
    fn finish(&self) -> u64 {
        self.0 ^ self.0 >> 29
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_i32(b as i32);
        }
    }

    fn write_i32(&mut self, v: i32) {
        self.0 = (self.0.rotate_left(32) ^ v as u32 as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
}

/// Points by square cells.
struct Grid {
    cell: f32,
    cells: HashMap<(i32, i32), Vec<u32>, BuildHasherDefault<CellHash>>,
}

impl Grid {
    fn new(cell: f32) -> Self {
        Self {
            cell,
            cells: HashMap::default(),
        }
    }

    fn key(&self, p: [f32; 2]) -> (i32, i32) {
        ((p[0] / self.cell).floor() as i32, (p[1] / self.cell).floor() as i32)
    }

    fn add(&mut self, p: [f32; 2], i: u32) {
        self.cells.entry(self.key(p)).or_default().push(i);
    }

    /// Everything within a cell's side of `p`, and more.
    fn near(&self, p: [f32; 2]) -> impl Iterator<Item = u32> + '_ {
        let (x, y) = self.key(p);
        (-1..=1)
            .flat_map(move |dy| (-1..=1).map(move |dx| (x + dx, y + dy)))
            .filter_map(|k| self.cells.get(&k))
            .flatten()
            .copied()
    }
}

/// `v`, no longer than `most`.
fn at_most(v: [f32; 2], most: f32) -> [f32; 2] {
    let l = v[0].hypot(v[1]);
    if l > most { v.map(|x| x * most / l) } else { v }
}

fn apart(a: [f32; 2], b: [f32; 2]) -> f32 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

#[derive(Default)]
pub struct Clusters {
    pub list: Vec<Cluster>,
    pub leaving: Vec<Leaving>,
    /// Each unit's group (a place in [`Self::list`]), in the units' order.
    pub of: Vec<u32>,
    entities: Vec<u64>,
    /// Units that changed groups, and groups merged, in the last step.
    pub changes: u32,
}

/// Which way the camera's level went.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Move {
    Stay,
    Out,
    In,
}

impl Clusters {
    pub fn clear(&mut self) {
        *self = Self::default();
    }

    /// The groups of `units`, a single light icon `icon` metres wide on the
    /// ground at this level. `spacing`: units group within this many of its
    /// widths (1: where icons would overlap; 0: every unit has its own).
    /// `zoom`: the level's change since the last step. `shown`: how far
    /// between the ticks the icons are drawn when `units` are the last
    /// step's; `None`: a new tick's.
    pub fn step(&mut self, units: &[Unit], icon: f32, spacing: f32, zoom: Move, shown: Option<f32>, axes: Axes) {
        let (group, wide) = (spacing > 0.0, icon * spacing.max(1.0));
        debug_assert!(units.is_sorted_by_key(|u| u.entity));
        self.changes = 0;
        let old = std::mem::take(&mut self.list);
        // Each unit's group so far: both lists ascend by entity.
        let mut of = vec![NONE; units.len()];
        let mut k = 0;
        for (u, of) in units.iter().zip(&mut of) {
            while k < self.entities.len() && self.entities[k] < u.entity {
                k += 1;
            }
            if self.entities.get(k) == Some(&u.entity) {
                *of = self.of[k];
            }
        }
        let was = of.clone();
        let mut sums = Sums::of(units, &of, old.len());
        // The most a unit is from the middle of the group it joins.
        let join = |role: Role, count: u32| wide * role.scale() * (1.0 + grown(count)) * 0.5;
        // Units out of reach leave; so does everyone with no groups.
        for (u, of) in units.iter().zip(&mut of) {
            if *of == NONE {
                continue;
            }
            let c = *of as usize;
            let alone = u.role == Role::Building || !group;
            let far = apart(u.pos, sums.mean(c)) > APART * join(u.role, sums.count[c]);
            if sums.count[c] > 1 && (far || alone) {
                *of = NONE;
            }
        }
        sums = Sums::of(units, &of, old.len());
        // Each group's origin: on the way in, units join only groups that
        // came out of their own.
        let mut origin: Vec<u32> = (0..old.len() as u32).collect();
        let mut kind: Vec<(u32, Role)> = old.iter().map(|c| (c.side, c.role)).collect();
        let mut grid = Grid::new(wide * 2.0 * Role::Building.scale());
        for c in 0..old.len() {
            if sums.count[c] > 0 {
                grid.add(sums.mean(c), c as u32);
            }
        }
        for (i, u) in units.iter().enumerate() {
            if of[i] != NONE {
                continue;
            }
            let alone = u.role == Role::Building || !group;
            let near = if alone { None } else { Some(grid.near(u.pos)) };
            let best = near
                .into_iter()
                .flatten()
                .filter(|&c| kind[c as usize] == (u.side, u.role))
                .filter(|&c| zoom != Move::In || origin[c as usize] == was[i])
                .map(|c| (apart(u.pos, sums.mean(c as usize)), c))
                .filter(|&(d, c)| d < join(u.role, sums.count[c as usize]))
                .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            let c = match best {
                Some((_, c)) => c,
                None => {
                    let c = sums.push();
                    origin.push(was[i]);
                    kind.push((u.side, u.role));
                    grid.add(u.pos, c);
                    c
                }
            };
            of[i] = c;
            sums.add(c as usize, u);
            self.changes += u32::from(was[i] != NONE);
        }
        // Groups whose icons overlap merge, the larger taking the smaller.
        let mut into: Vec<u32> = (0..sums.count.len() as u32).collect();
        if group && zoom != Move::In {
            let mut order: Vec<u32> = (0..sums.count.len() as u32)
                .filter(|&c| sums.count[c as usize] > 0 && kind[c as usize].1 != Role::Building)
                .collect();
            order.sort_by_key(|&c| (std::cmp::Reverse(sums.count[c as usize]), c));
            let mut grid = Grid::new(wide * 2.0 * Role::Heavy.scale());
            for &c in &order {
                grid.add(sums.mean(c as usize), c);
            }
            for &a in &order {
                if into[a as usize] != a {
                    continue;
                }
                let (a, at) = (a as usize, sums.mean(a as usize));
                for b in grid.near(at) {
                    let b = b as usize;
                    if b == a || into[b] != b as u32 || kind[a] != kind[b] || sums.count[b] > sums.count[a] {
                        continue;
                    }
                    let touch = wide * kind[a].1.scale() * (grown(sums.count[a]) + grown(sums.count[b])) * 0.5;
                    let reach = if zoom == Move::Stay { TOUCH * touch } else { touch };
                    if apart(sums.mean(a), sums.mean(b)) < reach {
                        into[b] = a as u32;
                        sums.merge(b, a);
                        self.changes += 1;
                    }
                }
            }
        }
        // One merged into a group that merged in turn.
        for c in 0..into.len() {
            while into[into[c] as usize] != into[c] {
                into[c] = into[into[c] as usize];
            }
        }
        // Of those that came out of one group the nearest to where it was
        // drawn goes on as it; the others appear.
        let drawn = |o: &Cluster| o.at(shown.unwrap_or(1.0));
        let mut heir = vec![(f32::MAX, NONE); old.len()];
        for c in 0..into.len() {
            if into[c] == c as u32
                && sums.count[c] > 0
                && let Some(o) = old.get(origin[c] as usize)
            {
                let nearest = &mut heir[origin[c] as usize];
                let d = apart(sums.mean(c), drawn(o));
                if d < nearest.0 {
                    *nearest = (d, c as u32);
                }
            }
        }
        // The groups left, in a list of their own.
        let mut place = vec![NONE; into.len()];
        for c in 0..into.len() {
            if into[c] != c as u32 || sums.count[c] == 0 {
                continue;
            }
            place[c] = self.list.len() as u32;
            let (pos, prev) = (sums.mean(c), sums.mean_prev(c));
            // It is drawn on from where it (or what it came out of) was.
            let from = old.get(origin[c] as usize);
            let (nudge, want, mut speed) = from.map_or(Default::default(), |o| (o.nudge, o.want, o.speed));
            let mut offset = [0.0; 2];
            let mut alpha = 0.0;
            if let Some(o) = from {
                // A new tick starts where the last one ended.
                let was = drawn(o);
                let part = shown.unwrap_or(0.0);
                offset = [0, 1].map(|k| was[k] - (prev[k] + (pos[k] - prev[k]) * part + nudge[k]));
                if heir[origin[c] as usize].1 == c as u32 {
                    alpha = o.alpha;
                } else {
                    offset = at_most(offset, SLIDE * icon);
                    speed = [0.0; 2];
                }
                // A jump, not a slide (another map's place).
                if offset[0].hypot(offset[1]) > 8.0 * wide {
                    (offset, speed, alpha) = ([0.0; 2], [0.0; 2], 0.0);
                }
            }
            self.list.push(Cluster {
                side: kind[c].0,
                role: kind[c].1,
                count: sums.count[c],
                pos,
                prev,
                radius: sums.radius[c],
                nudge,
                want,
                offset,
                speed,
                size: from.map_or(grown(sums.count[c]), |o| o.size),
                alpha,
                id: 0,
            });
        }
        for of in &mut of {
            *of = place[into[*of as usize] as usize];
        }
        for (u, &c) in units.iter().zip(&of).rev() {
            self.list[c as usize].id = u.entity;
        }
        // Those taken in slide to where they went.
        self.leaving.retain_mut(|l| {
            l.into = place
                .get(l.into as usize)
                .map_or(NONE, |_| place[into[l.into as usize] as usize]);
            l.into != NONE
        });
        for (c, o) in old.iter().enumerate() {
            let to = place[into[c] as usize];
            if into[c] != c as u32 && to != NONE {
                let (at, end) = (drawn(o), self.list[to as usize].at(shown.unwrap_or(0.0)));
                let way = [0, 1].map(|k| at[k] - end[k]);
                let go = at_most(way, SLIDE * icon);
                self.leaving.push(Leaving {
                    cluster: Cluster {
                        speed: [0.0; 2],
                        ..o.clone()
                    },
                    into: to,
                    stop: [0, 1].map(|k| way[k] - go[k]),
                });
            }
        }
        self.entities.clear();
        self.entities.extend(units.iter().map(|u| u.entity));
        self.of = of;
        self.nudge(icon, group, axes);
    }

    /// Moves icons of one side's different roles off one another, on the
    /// screen, each at most one icon's width: from the last step's nudges,
    /// so they hold.
    fn nudge(&mut self, icon: f32, group: bool, axes: Axes) {
        /// Past this many, the icons are single units: a carpet no nudge
        /// opens.
        const MOST: usize = 4000;
        let n = self.list.len();
        let before: Vec<[f32; 2]> = self.list.iter().map(|c| c.nudge).collect();
        let mut nudge = before.clone();
        if !group {
            nudge.fill([0.0; 2]);
        } else if n <= MOST {
            // Work on the screen's plane, metres.
            let up = axes.up[0].hypot(axes.up[1]).max(0.3);
            let right = axes.right[0].hypot(axes.right[1]).max(1e-3);
            let (r, u) = (axes.right.map(|v| v / right), axes.up.map(|v| v / up));
            let flat = |p: [f32; 2]| [p[0] * r[0] + p[1] * r[1], (p[0] * u[0] + p[1] * u[1]) * up];
            let world = |s: [f32; 2]| [0, 1].map(|k| s[0] * r[k] + s[1] / up * u[k]);
            let base: Vec<[f32; 2]> = self.list.iter().map(|c| flat(c.pos)).collect();
            let mut push: Vec<[f32; 2]> = self.list.iter().map(|c| flat(c.want).map(|v| v * 0.95)).collect();
            let width = |c: &Cluster| icon * c.role.scale() * grown(c.count);
            let mut grid = Grid::new(icon * 4.0 * Role::Building.scale());
            for (i, &p) in base.iter().enumerate() {
                grid.add(p, i as u32);
            }
            let mut pairs = Vec::new();
            for (i, a) in self.list.iter().enumerate() {
                for j in grid.near(base[i]).filter(|&j| j as usize > i) {
                    let b = &self.list[j as usize];
                    if a.side == b.side && a.role != b.role {
                        let want = 0.5 * (width(a) + width(b));
                        if apart(base[i], base[j as usize]) < want + 2.0 * icon {
                            pairs.push((i, j as usize, want));
                        }
                    }
                }
            }
            for _ in 0..4 {
                for &(i, j, want) in &pairs {
                    let at = |k: usize| [base[k][0] + push[k][0], base[k][1] + push[k][1]];
                    let (a, b) = (at(i), at(j));
                    let d = apart(a, b);
                    if d >= want {
                        continue;
                    }
                    let way = match d > 1e-3 * icon {
                        true => [(b[0] - a[0]) / d, (b[1] - a[1]) / d],
                        // On one spot: side by side, by role.
                        false => [
                            if self.list[i].role < self.list[j].role {
                                1.0
                            } else {
                                -1.0
                            },
                            0.0,
                        ],
                    };
                    // A building stands still.
                    let share = |k: usize| f32::from(self.list[k].role != Role::Building);
                    let (si, sj) = (share(i), share(j));
                    let by = 0.6 * (want - d) / (si + sj).max(1.0);
                    for k in 0..2 {
                        push[i][k] -= way[k] * by * si;
                        push[j][k] += way[k] * by * sj;
                    }
                }
                for (p, c) in push.iter_mut().zip(&self.list) {
                    let most = icon * c.role.scale() * grown(c.count);
                    let l = p[0].hypot(p[1]);
                    if l > most {
                        *p = p.map(|v| v * most / l);
                    }
                }
            }
            for ((n, p), c) in nudge.iter_mut().zip(&push).zip(&mut self.list) {
                c.want = world(*p);
                if apart(flat(*n), *p) > HOLD * icon {
                    *n = c.want;
                }
            }
        }
        for ((c, was), now) in self.list.iter_mut().zip(before).zip(nudge) {
            c.nudge = now;
            for k in 0..2 {
                c.offset[k] += was[k] - now[k];
                c.pos[k] += now[k];
                c.prev[k] += now[k];
            }
        }
    }

    /// The drawn places and sizes `dt` seconds on.
    pub fn advance(&mut self, dt: f32) {
        let keep = (-dt * PULL).exp();
        // A critically damped spring to 0, exact at any frame rate.
        let spring = |at: &mut [f32; 2], speed: &mut [f32; 2]| {
            for (at, speed) in at.iter_mut().zip(speed) {
                let pull = *speed + PULL * *at;
                *at = (*at + pull * dt) * keep;
                *speed = (*speed - PULL * pull * dt) * keep;
            }
        };
        for c in &mut self.list {
            spring(&mut c.offset, &mut c.speed);
            let size = grown(c.count);
            c.size = size + (c.size - size) * keep;
            c.alpha = (c.alpha + dt / FADE).min(1.0);
        }
        self.leaving.retain_mut(|l| {
            let to = self.list[l.into as usize].at(1.0);
            let c = &mut l.cluster;
            let from = c.at(1.0);
            c.offset = [0.0; 2];
            let end = [0, 1].map(|k| to[k] + l.stop[k]);
            let mut left = [0, 1].map(|k| from[k] - end[k]);
            spring(&mut left, &mut c.speed);
            c.pos = [0, 1].map(|k| end[k] + left[k]);
            c.prev = c.pos;
            c.alpha -= dt / FADE;
            c.alpha > 0.0
        });
    }
}

/// The groups' totals.
struct Sums {
    count: Vec<u32>,
    pos: Vec<[f64; 2]>,
    prev: Vec<[f64; 2]>,
    radius: Vec<f32>,
}

impl Sums {
    fn of(units: &[Unit], of: &[u32], groups: usize) -> Self {
        let mut s = Self {
            count: vec![0; groups],
            pos: vec![[0.0; 2]; groups],
            prev: vec![[0.0; 2]; groups],
            radius: vec![0.0; groups],
        };
        for (u, &c) in units.iter().zip(of).filter(|(_, c)| **c != NONE) {
            s.add(c as usize, u);
        }
        s
    }

    fn push(&mut self) -> u32 {
        self.count.push(0);
        self.pos.push([0.0; 2]);
        self.prev.push([0.0; 2]);
        self.radius.push(0.0);
        self.count.len() as u32 - 1
    }

    fn add(&mut self, c: usize, u: &Unit) {
        self.count[c] += 1;
        for k in 0..2 {
            self.pos[c][k] += u.pos[k] as f64;
            self.prev[c][k] += u.prev[k] as f64;
        }
        self.radius[c] = self.radius[c].max(u.radius);
    }

    fn merge(&mut self, from: usize, to: usize) {
        self.count[to] += std::mem::take(&mut self.count[from]);
        for k in 0..2 {
            self.pos[to][k] += self.pos[from][k];
            self.prev[to][k] += self.prev[from][k];
        }
        self.radius[to] = self.radius[to].max(self.radius[from]);
    }

    fn mean(&self, c: usize) -> [f32; 2] {
        self.pos[c].map(|v| (v / self.count[c].max(1) as f64) as f32)
    }

    fn mean_prev(&self, c: usize) -> [f32; 2] {
        self.prev[c].map(|v| (v / self.count[c].max(1) as f64) as f32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FLAT: Axes = Axes {
        right: [1.0, 0.0],
        up: [0.0, 1.0],
    };

    fn unit(entity: u64, side: u32, role: Role, x: f32, y: f32) -> Unit {
        Unit {
            entity,
            side,
            role,
            pos: [x, y],
            prev: [x, y],
            radius: 2.5,
        }
    }

    /// `n` by `n` units, 8 m apart with some disorder.
    fn carpet(n: u64) -> Vec<Unit> {
        (0..n * n)
            .map(|i| {
                let j = |k: u64| ((i * 2654435761 + k * 40503) % 1000) as f32 / 1000.0 * 3.0;
                unit(
                    i + 1,
                    0,
                    Role::Light,
                    (i % n) as f32 * 8.0 + j(0),
                    (i / n) as f32 * 8.0 + j(1),
                )
            })
            .collect()
    }

    fn counts(c: &Clusters) -> u32 {
        c.list.iter().map(|c| c.count).sum()
    }

    #[test]
    fn a_standing_crowd_settles_and_keeps_its_groups() {
        let units = carpet(60);
        for (icon, spacing) in [(10.0, 1.0), (30.0, 1.0), (90.0, 1.0), (10.0, 2.5), (30.0, 2.5)] {
            let mut c = Clusters::default();
            for _ in 0..60 {
                c.step(&units, icon, spacing, Move::Stay, None, FLAT);
            }
            let of = c.of.clone();
            for _ in 0..30 {
                c.step(&units, icon, spacing, Move::Stay, None, FLAT);
                assert_eq!(c.changes, 0, "icon {icon}");
                assert_eq!(c.of, of);
            }
            assert_eq!(counts(&c), 3600);
            // No two icons overlap by much.
            for (i, a) in c.list.iter().enumerate() {
                for b in &c.list[i + 1..] {
                    let reach = icon * (grown(a.count) + grown(b.count)) * 0.5;
                    assert!(apart(a.pos, b.pos) >= TOUCH * reach * 0.999, "icon {icon}");
                }
            }
        }
    }

    #[test]
    fn a_marching_crowd_keeps_its_groups() {
        let mut units = carpet(60);
        let mut c = Clusters::default();
        for _ in 0..60 {
            c.step(&units, 30.0, 1.0, Move::Stay, None, FLAT);
        }
        let of = c.of.clone();
        for _ in 0..300 {
            for u in &mut units {
                u.prev = u.pos;
                u.pos[0] += 0.5;
            }
            c.step(&units, 30.0, 1.0, Move::Stay, None, FLAT);
            assert_eq!(c.changes, 0);
        }
        assert_eq!(c.of, of);
    }

    #[test]
    fn out_only_merges_and_in_only_splits() {
        let units = carpet(40);
        let mut c = Clusters::default();
        let mut icon = 8.0;
        for _ in 0..40 {
            c.step(&units, icon, 1.0, Move::Stay, None, FLAT);
        }
        let mut last = c.list.len();
        for _ in 0..8 {
            icon *= STEP;
            c.step(&units, icon, 1.0, Move::Out, None, FLAT);
            assert!(c.list.len() <= last, "{} after {last}", c.list.len());
            last = c.list.len();
        }
        assert!(last < 30, "{last}");
        for _ in 0..8 {
            icon /= STEP;
            let of = c.of.clone();
            c.step(&units, icon, 1.0, Move::In, None, FLAT);
            assert!(c.list.len() >= last);
            last = c.list.len();
            // Two units together now were together before.
            let mut parent = HashMap::new();
            for (now, was) in c.of.iter().zip(&of) {
                assert_eq!(parent.entry(*now).or_insert(*was), was);
            }
        }
        assert!(last > 300, "{last}");
    }

    #[test]
    fn sides_roles_and_buildings_stay_apart() {
        let mut units = Vec::new();
        for (k, (side, role)) in [
            (0, Role::Light),
            (0, Role::Light),
            (0, Role::Heavy),
            (1, Role::Light),
            (0, Role::Building),
            (0, Role::Building),
        ]
        .into_iter()
        .enumerate()
        {
            units.push(unit(k as u64 + 1, side, role, k as f32, 0.0));
        }
        let mut c = Clusters::default();
        c.step(&units, 50.0, 1.0, Move::Stay, None, FLAT);
        assert_eq!(c.list.len(), 5);
        assert_eq!(c.of[0], c.of[1]);
        c.step(&units, 50.0, 0.0, Move::Stay, None, FLAT);
        assert_eq!(c.list.len(), 6);
    }

    #[test]
    fn roles_on_one_spot_are_nudged_apart_and_hold() {
        let units: Vec<Unit> = (0..40)
            .map(|i| {
                let role = [Role::Light, Role::Gunner, Role::Heavy][i as usize % 3];
                unit(i + 1, 0, role, (i / 3) as f32, 0.0)
            })
            .collect();
        let mut c = Clusters::default();
        for _ in 0..60 {
            c.step(&units, 50.0, 1.0, Move::Stay, None, FLAT);
        }
        assert_eq!(c.list.len(), 3);
        let before: Vec<_> = c.list.iter().map(|c| c.pos).collect();
        for (i, a) in c.list.iter().enumerate() {
            for b in &c.list[i + 1..] {
                assert!(apart(a.pos, b.pos) > 40.0);
            }
        }
        c.step(&units, 50.0, 1.0, Move::Stay, None, FLAT);
        for (a, b) in c.list.iter().zip(before) {
            assert!(apart(a.pos, b) < 1.0, "{:?} {b:?}", a.pos);
        }
    }

    #[test]
    fn nothing_drawn_jumps() {
        let units = carpet(20);
        let mut c = Clusters::default();
        for _ in 0..40 {
            c.step(&units, 12.0, 1.0, Move::Stay, None, FLAT);
            c.advance(1.0 / 30.0);
        }
        let before = c.clone_places();
        c.step(&units, 12.0 * STEP, 1.0, Move::Out, None, FLAT);
        // Every group's icon starts where one was.
        for g in c.list.iter().filter(|g| g.alpha > 0.0) {
            let at = g.at(0.0);
            assert!(before.iter().any(|b| apart(*b, at) < 1e-2), "{at:?}");
        }
        for l in &c.leaving {
            let at = l.cluster.at(1.0);
            assert!(before.iter().any(|b| apart(*b, at) < 1e-2));
        }
        for _ in 0..60 {
            c.advance(1.0 / 60.0);
        }
        assert!(c.leaving.is_empty());
        for g in &c.list {
            assert!(apart(g.at(1.0), g.pos) < 2e-2);
        }
    }

    /// Two sides of two roles march through each other while the camera
    /// zooms out and back in: an icon drawn is where one was a tick before.
    #[test]
    fn nothing_jumps_in_a_fight_as_the_camera_zooms() {
        let mut units: Vec<Unit> = (0..800u64)
            .map(|i| {
                let side = (i % 2) as u32;
                let role = [Role::Light, Role::Heavy][(i / 2 % 2) as usize];
                let x = (i / 40) as f32 * 7.0 + side as f32 * 160.0;
                unit(i + 1, side, role, x, (i % 40) as f32 * 7.0)
            })
            .collect();
        let mut c = Clusters::default();
        let mut icon = 10.0;
        for _ in 0..60 {
            c.step(&units, icon, 2.0, Move::Stay, None, FLAT);
            c.advance(1.0 / 30.0);
        }
        let mut changes = 0;
        for tick in 0..300u64 {
            for u in &mut units {
                u.prev = u.pos;
                u.pos[0] += if u.side == 0 { 0.6 } else { -0.6 };
                u.pos[1] += ((u.entity * 7919 + tick / 20) % 5) as f32 * 0.1 - 0.2;
            }
            let before = c.clone_places();
            if tick % 25 == 24 {
                let out = tick < 150;
                icon *= if out { STEP } else { 1.0 / STEP };
                c.step(&units, icon, 2.0, if out { Move::Out } else { Move::In }, None, FLAT);
                changes += c.changes;
                c.step(&units, icon, 2.0, Move::Stay, Some(0.0), FLAT);
            } else {
                c.step(&units, icon, 2.0, Move::Stay, None, FLAT);
            }
            changes += c.changes;
            for g in c.list.iter().filter(|g| g.alpha > 0.0) {
                let near = before.iter().map(|b| apart(*b, g.at(0.0))).fold(f32::MAX, f32::min);
                assert!(near < 0.05 * icon, "tick {tick}: {near} m, an icon is {icon}");
            }
            c.advance(1.0 / 30.0);
        }
        assert!(changes > 0);
        assert_eq!(counts(&c), 800);
    }

    impl Clusters {
        fn clone_places(&self) -> Vec<[f32; 2]> {
            self.list.iter().map(|c| c.at(1.0)).collect()
        }
    }

    #[test]
    fn a_zoom_changes_the_groups_once_it_has_ended() {
        let dt = 1.0 / 60.0;
        let mut z = Zoom::default();
        let mut made = vec![z.update(1000.0, dt, false)];
        let mut at = |d: f32| {
            let m = z.update(d, dt, false);
            if made.last() != Some(&m) {
                made.push(m);
            }
        };
        // A doubling and a half in half a second, then rest.
        for k in 1..=30 {
            at(1000.0 * (1.5 * k as f32 / 30.0).exp2());
        }
        let end = 1000.0 * 1.5f32.exp2();
        for _ in 0..60 {
            at(end);
        }
        // A notch or so more changes nothing.
        for _ in 0..60 {
            at(end * 1.15);
        }
        assert_eq!(made, [1000.0, end]);
    }

    #[test]
    fn a_camera_at_rest_keeps_its_level() {
        let l = level(1000.0, None);
        assert_eq!(level(distance_of(l), None), l);
        let edge = (l as f32 * 0.5).exp2();
        assert_eq!(level(edge * 1.01, Some(l - 1)), l - 1);
        assert_eq!(level(edge * 0.99, Some(l)), l);
        assert_eq!(level(edge * 1.2, Some(l - 1)), l);
    }
}
