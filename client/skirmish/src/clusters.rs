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
use std::sync::OnceLock;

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
/// A crowded icon ([`Clusters::crowd`]) is one again of those moved once no
/// more than this part of the others that made it crowded are around it;
/// and no icon is crowded once this part of [`Clusters::few`] are left.
const THIN: f32 = 0.75;
/// In a [`Grid`]'s word of an icon: its role, and whether it is crowded.
const ROLE: u32 = 0xff;
const CROWDED: u32 = 0x100;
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
    Jet = 5,
    Gunship = 6,
    /// An unarmed aircraft.
    Scout = 7,
    Ship = 8,
    Submarine = 9,
}

impl Role {
    /// Its icon's size, of a light unit's.
    pub fn scale(self) -> f32 {
        match self {
            Role::Light | Role::Gunner | Role::Scout => 1.0,
            Role::Amphibious | Role::Jet | Role::Gunship => 1.1,
            Role::Heavy => 1.3,
            Role::Submarine => 1.3,
            Role::Ship => 1.5,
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
    /// How high it flies, metres (0: it does not).
    pub lift: f32,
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
    /// How high the highest of them flies, metres.
    pub lift: f32,
    /// Its place beside other icons, from its units' mean.
    nudge: [f32; 2],
    /// Where it would be nudged to now: `nudge` follows once they are
    /// [`HOLD`] apart.
    want: [f32; 2],
    /// Among too many others to be moved off them ([`Clusters::crowd`]).
    crowded: bool,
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
    sizes()[count.min(256) as usize]
}

/// [`grown`] of each count to 256, where it stops growing: the steps ask
/// for it of every unit and pair of groups.
fn sizes() -> &'static [f32; 257] {
    static SIZES: OnceLock<[f32; 257]> = OnceLock::new();
    SIZES.get_or_init(|| std::array::from_fn(|count| 1.0 + ((count.max(1) as f32).log2() / 8.0).min(1.0)))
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
    pub rest: f32,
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

/// Something of each cell that holds any.
type ByCell<T> = HashMap<(i32, i32), T, BuildHasherDefault<CellHash>>;

/// A point of a [`Grid`]: what it is, a word about it and where.
#[derive(Clone, Copy, Default)]
struct Entry {
    item: u32,
    word: u32,
    pos: [f32; 2],
}

/// How a [`Grid`] numbers its cells.
enum Cells {
    /// Row by row from `first`, `cols` to a row.
    Table { first: (i32, i32), cols: i64, rows: i64 },
    /// As they came: over a place too wide for a table.
    Sparse(ByCell<u32>),
}

/// Points by square cells: those of a cell in the order they were added.
struct Grid {
    cell: f32,
    /// By cell after [`Self::sort`], and their cells before it.
    entries: Vec<Entry>,
    keys: Vec<(i32, i32)>,
    cells: Cells,
    /// Where each cell's points start in `entries`, by the cell's number,
    /// and the last one's end.
    starts: Vec<u32>,
    /// Those added after the sort.
    late: ByCell<Vec<(u32, [f32; 2])>>,
}

impl Grid {
    fn new(cell: f32) -> Self {
        Self {
            cell,
            entries: Vec::new(),
            keys: Vec::new(),
            cells: Cells::Sparse(HashMap::default()),
            starts: vec![0],
            late: HashMap::default(),
        }
    }

    fn key(&self, p: [f32; 2]) -> (i32, i32) {
        ((p[0] / self.cell).floor() as i32, (p[1] / self.cell).floor() as i32)
    }

    /// One more point, before the sort.
    fn add(&mut self, p: [f32; 2], item: u32, word: u32) {
        self.keys.push(self.key(p));
        self.entries.push(Entry { item, word, pos: p });
    }

    /// The points added are all, but for [`Self::add_late`]'s.
    fn sort(&mut self) {
        let Some(&(x, y)) = self.keys.first() else {
            return;
        };
        let (mut x, mut y) = ([x; 2], [y; 2]);
        for k in &self.keys {
            x = [x[0].min(k.0), x[1].max(k.0)];
            y = [y[0].min(k.1), y[1].max(k.1)];
        }
        let (cols, rows) = (x[1] as i64 - x[0] as i64 + 1, y[1] as i64 - y[0] as i64 + 1);
        // A table no more than a few cells a point.
        let table = cols * rows <= (8 * self.keys.len() as i64).max(1 << 12);
        let (ids, cells): (Vec<u32>, usize) = if table {
            self.cells = Cells::Table {
                first: (x[0], y[0]),
                cols,
                rows,
            };
            let id = |k: &(i32, i32)| ((k.1 as i64 - y[0] as i64) * cols + (k.0 as i64 - x[0] as i64)) as u32;
            (self.keys.iter().map(id).collect(), (cols * rows) as usize)
        } else {
            let mut seen = ByCell::default();
            let ids = self
                .keys
                .iter()
                .map(|k| {
                    let next = seen.len() as u32;
                    *seen.entry(*k).or_insert(next)
                })
                .collect();
            let cells = seen.len();
            self.cells = Cells::Sparse(seen);
            (ids, cells)
        };
        // Counted into their cells, in the order they came.
        let mut next = vec![0u32; cells + 1];
        for &id in &ids {
            next[id as usize + 1] += 1;
        }
        for k in 1..next.len() {
            next[k] += next[k - 1];
        }
        self.starts.clone_from(&next);
        let mut sorted = vec![Entry::default(); self.entries.len()];
        for (e, &id) in self.entries.iter().zip(&ids) {
            sorted[next[id as usize] as usize] = *e;
            next[id as usize] += 1;
        }
        self.entries = sorted;
    }

    /// One more point after the sort: after its cell's others.
    fn add_late(&mut self, p: [f32; 2], item: u32) {
        self.late.entry(self.key(p)).or_default().push((item, p));
    }

    /// The number of the cell (`x`, `y`), if any point is sorted into it
    /// or it is of the table.
    #[inline]
    fn id(&self, x: i64, y: i64) -> Option<usize> {
        match &self.cells {
            Cells::Table { first, cols, rows } => {
                let (c, r) = (x - first.0 as i64, y - first.1 as i64);
                (c >= 0 && c < *cols && r >= 0 && r < *rows).then(|| (r * cols + c) as usize)
            }
            Cells::Sparse(ids) => {
                let key = (i32::try_from(x).ok()?, i32::try_from(y).ok()?);
                ids.get(&key).map(|&id| id as usize)
            }
        }
    }

    /// The numbers of the cells around `p` that may hold a point within
    /// `reach` of it, no more than a cell's side: rows first.
    #[inline]
    fn reached(&self, p: [f32; 2], reach: f32, mut each: impl FnMut(usize)) {
        let (x, y) = self.key(p);
        // How far `p` is from a neighbouring cell on one axis, less what
        // the cells' edges may be off by.
        let gap = |at: f32, cell: i32, d: i64| {
            let slack = self.cell * 1e-3 + at.abs() * 1e-5;
            match d {
                -1 => at - cell as f32 * self.cell - slack,
                1 => (cell as f32 + 1.0) * self.cell - at - slack,
                _ => 0.0,
            }
            .max(0.0)
        };
        let most = reach * reach * 1.001;
        for dy in -1..=1 {
            let gy = gap(p[1], y, dy);
            for dx in -1..=1 {
                let gx = gap(p[0], x, dx);
                if gx * gx + gy * gy <= most
                    && let Some(id) = self.id(x as i64 + dx, y as i64 + dy)
                {
                    each(id);
                }
            }
        }
    }

    /// The points sorted into cell `id`.
    #[inline]
    fn cell(&self, id: usize) -> &[Entry] {
        &self.entries[self.starts[id] as usize..self.starts[id + 1] as usize]
    }

    /// Those of `run` to `keep` within `reach` of `p`, and some a little
    /// further (the rest is measured by who asks), after the first `n` of
    /// `found`: how many it holds then.
    #[inline]
    fn sift(
        run: &[Entry],
        p: [f32; 2],
        reach: f32,
        keep: impl Fn(&Entry) -> bool,
        found: &mut Vec<Entry>,
        mut n: usize,
    ) -> usize {
        let most = reach * reach * 1.001;
        if found.len() < n + run.len() {
            found.resize(n + run.len(), Entry::default());
        }
        // Each is written and kept or not, with no branch: which are near
        // is not to be guessed.
        for e in run {
            found[n] = *e;
            let (dx, dy) = (e.pos[0] - p[0], e.pos[1] - p[1]);
            n = std::hint::select_unpredictable((dx * dx + dy * dy <= most) & keep(e), n + 1, n);
        }
        n
    }

    /// Those within `reach` of `p`, no more than a cell's side, and some a
    /// little further: how many, at the start of `found`, by cell, rows
    /// first. With nothing added late.
    fn within(&self, p: [f32; 2], reach: f32, found: &mut Vec<Entry>) -> usize {
        debug_assert!(self.late.is_empty() && reach <= self.cell * 1.0001);
        let mut n = 0;
        self.reached(p, reach, |id| {
            n = Self::sift(self.cell(id), p, reach, |_| true, found, n)
        });
        n
    }

    /// Everything within a cell's side of `p`, and more, each with its
    /// place: by cell, rows first.
    fn near(&self, p: [f32; 2], mut each: impl FnMut(u32, [f32; 2])) {
        let (x, y) = (self.key(p).0 as i64, self.key(p).1 as i64);
        for dy in -1..=1 {
            for dx in -1..=1 {
                if let Some(id) = self.id(x + dx, y + dy) {
                    for e in self.cell(id) {
                        each(e.item, e.pos);
                    }
                }
                if !self.late.is_empty()
                    && let (Ok(x), Ok(y)) = (i32::try_from(x + dx), i32::try_from(y + dy))
                    && let Some(late) = self.late.get(&(x, y))
                {
                    for &(item, pos) in late {
                        each(item, pos);
                    }
                }
            }
        }
    }
}

/// The length of (`x`, `y`): `f32::hypot`'s in the module, bit for bit, for
/// lengths a map has (1e-18 to 1e18 m), with no call.
fn length(x: f32, y: f32) -> f32 {
    ((x as f64 * x as f64 + y as f64 * y as f64) as f32).sqrt()
}

/// A [`Grid`] for each kind of group (a side's, or a side's of one role):
/// what a group looks for is of one kind.
struct Grids<K> {
    cell: f32,
    kinds: Vec<K>,
    grids: Vec<Grid>,
}

impl<K: Copy + PartialEq> Grids<K> {
    fn new(cell: f32) -> Self {
        Self {
            cell,
            kinds: Vec::new(),
            grids: Vec::new(),
        }
    }

    /// The grid of `kind`, made if it has none.
    fn of(&mut self, kind: K) -> &mut Grid {
        let k = self.kinds.iter().position(|k| *k == kind).unwrap_or_else(|| {
            self.kinds.push(kind);
            self.grids.push(Grid::new(self.cell));
            self.kinds.len() - 1
        });
        &mut self.grids[k]
    }

    fn get(&self, kind: K) -> Option<&Grid> {
        self.kinds.iter().position(|k| *k == kind).map(|k| &self.grids[k])
    }

    fn sort(&mut self) {
        for g in &mut self.grids {
            g.sort();
        }
    }
}

/// Whether `a` and `b` are surely `reach` apart or more, by a test with no
/// root: those it lets through are measured ([`apart`]).
fn beyond(a: [f32; 2], b: [f32; 2], reach: f32) -> bool {
    let (x, y) = (a[0] - b[0], a[1] - b[1]);
    x * x + y * y > reach * reach * 1.001
}

/// `v`, no longer than `most`.
fn at_most(v: [f32; 2], most: f32) -> [f32; 2] {
    let l = length(v[0], v[1]);
    if l > most { v.map(|x| x * most / l) } else { v }
}

fn apart(a: [f32; 2], b: [f32; 2]) -> f32 {
    length(a[0] - b[0], a[1] - b[1])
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
    /// The pairs of icons the last step nudged apart: about as many again.
    pairs: usize,
    /// An icon with more than this many icons of its side's other roles
    /// around it (within two and a half single icons of its edge) is
    /// crowded: it stays at its units' middle, and those that are not move
    /// off it. 0: none is.
    pub crowd: u32,
    /// With no more icons than this none is crowded: so few are all moved
    /// off one another.
    pub few: u32,
    /// There were more than [`Self::few`] icons, and are not yet few again
    /// ([`THIN`]): some may be crowded.
    many: bool,
    /// Every group is gone through for those it takes, with no shortcut.
    #[cfg(test)]
    plain: bool,
}

/// Which way the camera's level went.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Move {
    Stay,
    Out,
    In,
}

impl Clusters {
    /// No groups yet, with [`Self::crowd`] and [`Self::few`].
    pub fn new(crowd: u32, few: u32) -> Self {
        Self {
            crowd,
            few,
            ..Self::default()
        }
    }

    pub fn clear(&mut self) {
        *self = Self::new(self.crowd, self.few);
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
        let sizes = sizes();
        let grown = |count: u32| sizes[count.min(256) as usize];
        // The most a unit is from the middle of the group it joins.
        let join = |role: Role, count: u32| wide * role.scale() * (1.0 + grown(count)) * 0.5;
        // Units out of reach leave; so does everyone with no groups.
        let mut left = false;
        for (u, of) in units.iter().zip(&mut of) {
            if *of == NONE {
                continue;
            }
            let c = *of as usize;
            if sums.count[c] < 2 {
                continue;
            }
            let alone = u.role == Role::Building || !group;
            if alone || apart(u.pos, sums.mean[c]) > APART * join(u.role, sums.count[c]) {
                *of = NONE;
                left = true;
            }
        }
        if left {
            sums = Sums::of(units, &of, old.len());
        }
        // Each group's origin: on the way in, units join only groups that
        // came out of their own.
        let mut origin: Vec<u32> = (0..old.len() as u32).collect();
        let mut kind: Vec<(u32, Role)> = old.iter().map(|c| (c.side, c.role)).collect();
        // The grids of the groups are made for the first unit that looks.
        let mut grids: Option<Grids<(u32, Role)>> = None;
        for (i, u) in units.iter().enumerate() {
            if of[i] != NONE {
                continue;
            }
            let grids = grids.get_or_insert_with(|| {
                let mut grids = Grids::new(wide * 2.0 * Role::Building.scale());
                for (c, &kind) in kind.iter().enumerate() {
                    if sums.count[c] > 0 {
                        grids.of(kind).add(sums.mean[c], c as u32, 0);
                    }
                }
                grids.sort();
                grids
            });
            let alone = u.role == Role::Building || !group;
            let mut best: Option<(f32, u32)> = None;
            if !alone && let Some(grid) = grids.get((u.side, u.role)) {
                grid.near(u.pos, |c, _| {
                    if zoom == Move::In && origin[c as usize] != was[i] {
                        return;
                    }
                    let d = apart(u.pos, sums.mean[c as usize]);
                    let nearer = |b: (f32, u32)| d.total_cmp(&b.0).then(c.cmp(&b.1)).is_lt();
                    if d < join(u.role, sums.count[c as usize]) && best.is_none_or(nearer) {
                        best = Some((d, c));
                    }
                });
            }
            let c = match best {
                Some((_, c)) => c,
                None => {
                    let c = sums.push();
                    origin.push(was[i]);
                    kind.push((u.side, u.role));
                    grids.of((u.side, u.role)).add_late(u.pos, c);
                    c
                }
            };
            of[i] = c;
            sums.join(c as usize, u);
            self.changes += u32::from(was[i] != NONE);
        }
        // Groups whose icons overlap merge, the larger taking the smaller.
        let mut into: Vec<u32> = (0..sums.count.len() as u32).collect();
        if group && zoom != Move::In {
            let mut order: Vec<u32> = (0..sums.count.len() as u32)
                .filter(|&c| sums.count[c as usize] > 0 && kind[c as usize].1 != Role::Building)
                .collect();
            order.sort_by_key(|&c| (std::cmp::Reverse(sums.count[c as usize]), c));
            let mut grids: Grids<(u32, Role)> = Grids::new(wide * 2.0 * Role::Heavy.scale());
            for &c in &order {
                grids.of(kind[c as usize]).add(sums.mean[c as usize], c, 0);
            }
            grids.sort();
            // How far `a` takes a group of `b` units.
            let reach = |sums: &Sums, a: usize, b: u32| {
                let touch = wide * kind[a].1.scale() * (grown(sums.count[a]) + grown(b)) * 0.5;
                if zoom == Move::Stay { TOUCH * touch } else { touch }
            };
            // Whether `a` takes `b` as they are.
            let takes = |sums: &Sums, into: &[u32], a: usize, b: usize| {
                b != a
                    && into[b] == b as u32
                    && kind[a] == kind[b]
                    && sums.count[b] <= sums.count[a]
                    && apart(sums.mean[a], sums.mean[b]) < reach(sums, a, sums.count[b])
            };
            // The groups that took another in: no longer where the grid
            // has them.
            let mut grew: Vec<u32> = Vec::new();
            let mut found = Vec::new();
            #[cfg(test)]
            let plain = self.plain;
            #[cfg(not(test))]
            let plain = false;
            for &a in &order {
                if into[a as usize] != a {
                    continue;
                }
                let (a, at) = (a as usize, sums.mean[a as usize]);
                let Some(grid) = grids.get(kind[a]) else {
                    continue;
                };
                // Most take none. It takes none larger than itself, so none
                // further than one its own size is: the rest are not
                // measured, but for the few that grew (past a few, as in a
                // zoom out, every group is gone through).
                let n = grid.within(at, reach(&sums, a, sums.count[a]), &mut found);
                let any = plain
                    || grew.len() > 16
                    || found[..n].iter().any(|e| takes(&sums, &into, a, e.item as usize))
                    || grew.iter().any(|&b| takes(&sums, &into, a, b as usize));
                if !any {
                    continue;
                }
                // The others it reaches as it grows, in the cells' order.
                let before = self.changes;
                grid.near(at, |b, _| {
                    let b = b as usize;
                    if takes(&sums, &into, a, b) {
                        into[b] = a as u32;
                        sums.merge(b, a);
                        self.changes += 1;
                    }
                });
                if self.changes != before {
                    grew.push(a as u32);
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
                let d = apart(sums.mean[c], drawn(o));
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
            let (pos, prev) = (sums.mean[c], sums.mean_prev(c));
            // It is drawn on from where it (or what it came out of) was.
            let from = old.get(origin[c] as usize);
            let (nudge, want, mut speed) = from.map_or(Default::default(), |o| (o.nudge, o.want, o.speed));
            let crowded = from.is_some_and(|o| o.crowded);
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
                if length(offset[0], offset[1]) > 8.0 * wide {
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
                lift: sums.lift[c],
                nudge,
                want,
                crowded,
                offset,
                speed,
                size: from.map_or_else(|| grown(sums.count[c]), |o| o.size),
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
            let width: Vec<f32> = self
                .list
                .iter()
                .map(|c| icon * c.role.scale() * grown(c.count))
                .collect();
            let mut grids = sides(&self.list, &base, icon);
            let few = if self.many {
                self.few as f32 * THIN
            } else {
                self.few as f32
            };
            self.many = self.crowd > 0 && n as f32 > few;
            if !self.many {
                self.list.iter_mut().for_each(|c| c.crowded = false);
            }
            let crowded = self.many && crowd(&mut self.list, &mut grids, &base, &width, icon, self.crowd);
            for (p, c) in push.iter_mut().zip(&self.list) {
                if c.crowded {
                    *p = [0.0; 2];
                }
            }
            let pairs = pairs(&self.list, &grids, &base, &width, icon, crowded, self.pairs);
            self.pairs = pairs.len();
            spread(&self.list, &base, &mut push, &width, &pairs, icon);
            for ((n, p), c) in nudge.iter_mut().zip(&push).zip(&mut self.list) {
                if c.crowded {
                    (c.want, *n) = ([0.0; 2], [0.0; 2]);
                    continue;
                }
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

/// Each side's icons at `base`, by the cells of four buildings' icons, each
/// with its role.
fn sides(list: &[Cluster], base: &[[f32; 2]], icon: f32) -> Grids<u32> {
    let mut grids: Grids<u32> = Grids::new(icon * 4.0 * Role::Building.scale());
    for (i, (&p, c)) in base.iter().zip(list).enumerate() {
        grids.of(c.side).add(p, i as u32, c.role as u32);
    }
    grids.sort();
    grids
}

/// Marks the icons with more than `most` others around them as crowded, in
/// `list` and in the grids' words: whether any is. The others are the icons
/// of the side's other roles within two and a half single icons of its
/// edge; one crowded stays so until [`THIN`] of `most` are left. A building
/// is never crowded: it stands still as it is.
fn crowd(list: &mut [Cluster], grids: &mut Grids<u32>, base: &[[f32; 2]], width: &[f32], icon: f32, most: u32) -> bool {
    let thin = (most as f32 * THIN) as u32;
    // In each cell, the first of the icons not yet gone through: the icon's
    // own entry.
    let mut rest: Vec<Vec<u32>> = grids.grids.iter().map(|g| g.starts.clone()).collect();
    let mut marks: Vec<(usize, u32)> = Vec::new();
    for (i, c) in list.iter_mut().enumerate() {
        let Some(k) = grids.kinds.iter().position(|side| *side == c.side) else {
            continue;
        };
        let (grid, rest) = (&grids.grids[k], &mut rest[k]);
        let (x, y) = grid.key(base[i]);
        let Some(own) = grid.id(x as i64, y as i64) else {
            continue;
        };
        let entry = rest[own];
        rest[own] += 1;
        debug_assert_eq!(grid.entries[entry as usize].item, i as u32);
        if c.role == Role::Building {
            c.crowded = false;
            continue;
        }
        let reach = 0.5 * width[i] + 2.5 * icon;
        let (within, role, p) = (reach * reach, c.role as u32, base[i]);
        let mut n = 0;
        grid.reached(p, reach, |id| {
            // Past `most` the count says no more.
            if n > most {
                return;
            }
            for e in grid.cell(id) {
                let (dx, dy) = (e.pos[0] - p[0], e.pos[1] - p[1]);
                n += u32::from((dx * dx + dy * dy <= within) & (e.word != role));
            }
        });
        c.crowded = n > most || c.crowded && n > thin;
        if c.crowded {
            marks.push((k, entry));
        }
    }
    for &(k, entry) in &marks {
        grids.grids[k].entries[entry as usize].word |= CROWDED;
    }
    !marks.is_empty()
}

/// The icons of one side's different roles that may overlap: two within
/// their widths' mean (the third of a pair) and two single icons. In the
/// icons' order, each one's by the cells of `grids` around it. A pair has
/// one that moves: a crowded icon's are those with the ones that are not
/// (`crowded`: whether any is), found from those, and it has none with a
/// building. `about`: how many to expect.
fn pairs(
    list: &[Cluster],
    grids: &Grids<u32>,
    base: &[[f32; 2]],
    width: &[f32],
    icon: f32,
    crowded: bool,
    about: usize,
) -> Vec<(u32, u32, f32)> {
    let widest = width.iter().copied().fold(0.0, f32::max);
    // In each cell, the first of the icons not yet gone through: an icon's
    // pairs are with later ones, so each pair is met once.
    let mut rest: Vec<Vec<u32>> = grids.grids.iter().map(|g| g.starts.clone()).collect();
    let mut pairs = Vec::with_capacity(about + about / 8);
    for (i, a) in list.iter().enumerate() {
        let Some(k) = grids.kinds.iter().position(|side| *side == a.side) else {
            continue;
        };
        let (grid, rest) = (&grids.grids[k], &mut rest[k]);
        let (x, y) = grid.key(base[i]);
        if let Some(own) = grid.id(x as i64, y as i64) {
            rest[own] += 1;
        }
        if a.crowded {
            continue;
        }
        let fixed = a.role == Role::Building;
        // None is a pair from further than this: most are passed by
        // unmeasured.
        let reach = 0.5 * (width[i] + widest) + 2.0 * icon;
        let (most, role, p) = (reach * reach * 1.001, a.role as u32, base[i]);
        grid.reached(p, reach, |id| {
            let (first, next, end) = (
                grid.starts[id] as usize,
                rest[id] as usize,
                grid.starts[id + 1] as usize,
            );
            for e in &grid.entries[next..end] {
                let (dx, dy) = (e.pos[0] - p[0], e.pos[1] - p[1]);
                if (dx * dx + dy * dy <= most) & (e.word & ROLE != role) {
                    let want = 0.5 * (width[i] + width[e.item as usize]);
                    if apart(p, e.pos) < want + 2.0 * icon && !(fixed && e.word >= CROWDED) {
                        pairs.push((i as u32, e.item, want));
                    }
                }
            }
            // The crowded ones before it looked for none.
            if crowded && !fixed {
                for e in &grid.entries[first..next] {
                    let (dx, dy) = (e.pos[0] - p[0], e.pos[1] - p[1]);
                    if (dx * dx + dy * dy <= most) & (e.word >= CROWDED) & (e.word & ROLE != role) {
                        let want = 0.5 * (width[i] + width[e.item as usize]);
                        if apart(p, e.pos) < want + 2.0 * icon {
                            pairs.push((i as u32, e.item, want));
                        }
                    }
                }
            }
        });
    }
    pairs
}

/// Pushes the icons of `pairs` apart, each from `base` by its `push`, at
/// most its width: four rounds.
fn spread(
    list: &[Cluster],
    base: &[[f32; 2]],
    push: &mut [[f32; 2]],
    width: &[f32],
    pairs: &[(u32, u32, f32)],
    icon: f32,
) {
    // A building stands still, and so does a crowded icon.
    let share: Vec<f32> = list
        .iter()
        .map(|c| f32::from(c.role != Role::Building && !c.crowded))
        .collect();
    for _ in 0..4 {
        for &(i, j, want) in pairs {
            let (i, j) = (i as usize, j as usize);
            let at = |k: usize| [base[k][0] + push[k][0], base[k][1] + push[k][1]];
            let (a, b) = (at(i), at(j));
            if beyond(a, b, want) {
                continue;
            }
            let d = apart(a, b);
            if d >= want {
                continue;
            }
            let way = match d > 1e-3 * icon {
                true => [(b[0] - a[0]) / d, (b[1] - a[1]) / d],
                // On one spot: side by side, by role.
                false => [if list[i].role < list[j].role { 1.0 } else { -1.0 }, 0.0],
            };
            let (si, sj) = (share[i], share[j]);
            let by = 0.6 * (want - d) / (si + sj).max(1.0);
            for k in 0..2 {
                push[i][k] -= way[k] * by * si;
                push[j][k] += way[k] * by * sj;
            }
        }
        for (p, &most) in push.iter_mut().zip(width) {
            let l = length(p[0], p[1]);
            if l > most {
                *p = p.map(|v| v * most / l);
            }
        }
    }
}

/// The groups' totals.
struct Sums {
    count: Vec<u32>,
    pos: Vec<[f64; 2]>,
    prev: Vec<[f64; 2]>,
    radius: Vec<f32>,
    lift: Vec<f32>,
    /// Each group's middle, kept as its totals change.
    mean: Vec<[f32; 2]>,
}

impl Sums {
    fn of(units: &[Unit], of: &[u32], groups: usize) -> Self {
        let mut s = Self {
            count: vec![0; groups],
            pos: vec![[0.0; 2]; groups],
            prev: vec![[0.0; 2]; groups],
            radius: vec![0.0; groups],
            lift: vec![0.0; groups],
            mean: vec![[0.0; 2]; groups],
        };
        for (u, &c) in units.iter().zip(of).filter(|(_, c)| **c != NONE) {
            s.add(c as usize, u);
        }
        for c in 0..groups {
            s.middle(c);
        }
        s
    }

    fn push(&mut self) -> u32 {
        self.count.push(0);
        self.pos.push([0.0; 2]);
        self.prev.push([0.0; 2]);
        self.radius.push(0.0);
        self.lift.push(0.0);
        self.mean.push([0.0; 2]);
        self.count.len() as u32 - 1
    }

    /// One more unit in a group whose middle is asked for.
    fn join(&mut self, c: usize, u: &Unit) {
        self.add(c, u);
        self.middle(c);
    }

    fn middle(&mut self, c: usize) {
        self.mean[c] = self.pos[c].map(|v| (v / self.count[c].max(1) as f64) as f32);
    }

    fn add(&mut self, c: usize, u: &Unit) {
        self.count[c] += 1;
        for k in 0..2 {
            self.pos[c][k] += u.pos[k] as f64;
            self.prev[c][k] += u.prev[k] as f64;
        }
        self.radius[c] = self.radius[c].max(u.radius);
        self.lift[c] = self.lift[c].max(u.lift);
    }

    fn merge(&mut self, from: usize, to: usize) {
        self.count[to] += std::mem::take(&mut self.count[from]);
        for k in 0..2 {
            self.pos[to][k] += self.pos[from][k];
            self.prev[to][k] += self.prev[from][k];
        }
        self.radius[to] = self.radius[to].max(self.radius[from]);
        self.lift[to] = self.lift[to].max(self.lift[from]);
        self.middle(from);
        self.middle(to);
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
            lift: 0.0,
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

    /// A random number source of the tests' own.
    fn random(seed: u64) -> impl FnMut() -> u64 {
        let mut r = seed;
        move || {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            r
        }
    }

    #[test]
    fn grown_is_its_table() {
        for count in (0..2000).chain([4096, 100_000, u32::MAX]) {
            let plain = 1.0 + ((count.max(1) as f32).log2() / 8.0).min(1.0);
            assert_eq!(grown(count).to_bits(), plain.to_bits(), "{count}");
        }
        assert_eq!((grown(0), grown(1), grown(256), grown(257)), (1.0, 1.0, 2.0, 2.0));
    }

    #[test]
    fn a_length_is_the_hypotenuse() {
        let mut next = random(0x9e37_79b9_7f4a_7c15);
        for k in 0..200_000 {
            let (a, b) = (next(), next());
            let (x, y) = match k % 3 {
                0 => (
                    (a % 16_000_000) as f32 / 1000.0 - 8000.0,
                    (b % 16_000_000) as f32 / 1000.0 - 8000.0,
                ),
                1 => ((a % 2_000_000) as f32 / 1e6 - 1.0, (b % 2_000_000) as f32 / 1e4 - 100.0),
                _ => (
                    (a % 1000) as f32 * 0.5,
                    if b % 3 == 0 { 0.0 } else { (b % 1000) as f32 * 1e-12 },
                ),
            };
            // The host's `hypot` and the module's round differently: one
            // step of the last digit at most.
            let (l, h) = (length(x, y), x.hypot(y));
            assert!((l.to_bits() as i64 - h.to_bits() as i64).abs() <= 1, "{x} {y}: {l} {h}");
        }
    }

    /// `n` points over a square `wide` metres a side, some on one spot.
    fn scattered(n: usize, wide: f32, seed: u64) -> Vec<[f32; 2]> {
        let mut next = random(seed);
        let mut at = |_| (next() % 1_000_000) as f32 / 1e6 * wide - wide * 0.3;
        let mut points: Vec<[f32; 2]> = (0..n).map(|_| [at(0), at(1)]).collect();
        for k in (0..n).step_by(17) {
            points[k] = points[k / 2];
        }
        points
    }

    /// A grid gives what its cells hold, in the cells' order and each
    /// cell's in the order added, as a table and over a place too wide for
    /// one, with points added late.
    #[test]
    fn a_grid_finds_what_its_cells_hold() {
        for (wide, table) in [(900.0, true), (4.0e6, false)] {
            let points = scattered(3000, wide, 7);
            let (sorted, late) = points.split_at(2600);
            let mut grid = Grid::new(37.0);
            let mut plain: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
            for (i, &p) in sorted.iter().enumerate() {
                grid.add(p, i as u32, i as u32 % 5);
            }
            grid.sort();
            assert_eq!(matches!(grid.cells, Cells::Table { .. }), table);
            // Before any is added late: what is within a reach.
            for (i, &p) in points.iter().enumerate().step_by(7) {
                let reach = 37.0 * (i % 10 + 1) as f32 / 10.0;
                let mut found = Vec::new();
                let n = grid.within(p, reach, &mut found);
                let found: Vec<u32> = found[..n].iter().map(|e| e.item).collect();
                let near: Vec<u32> = {
                    let mut all = Vec::new();
                    grid.near(p, |item, _| all.push(item));
                    all
                };
                // Those found are of the cells around, in their order.
                let mut rest = near.iter();
                assert!(found.iter().all(|f| rest.any(|n| n == f)), "{i}");
                for &j in &near {
                    let d = apart(p, sorted[j as usize]);
                    assert!(d > reach || found.contains(&j), "{i} misses {j} at {d} of {reach}");
                }
                assert!(found.iter().all(|&j| apart(p, sorted[j as usize]) <= reach * 1.01));
            }
            for (i, &p) in points.iter().enumerate() {
                if i >= sorted.len() {
                    grid.add_late(p, i as u32);
                }
                plain.entry(grid.key(p)).or_default().push(i as u32);
            }
            assert_eq!(late.len(), 400);
            for &p in points.iter().step_by(5) {
                let (x, y) = grid.key(p);
                let want: Vec<u32> = (-1..=1)
                    .flat_map(|dy| (-1..=1).map(move |dx| (x + dx, y + dy)))
                    .filter_map(|k| plain.get(&k))
                    .flatten()
                    .copied()
                    .collect();
                let mut got = Vec::new();
                grid.near(p, |item, at| {
                    assert_eq!(at, points[item as usize]);
                    got.push(item);
                });
                assert_eq!(got, want);
            }
        }
    }

    /// Looking first for whether a group takes any other changes nothing:
    /// two armies of four roles that close in, seen from further and
    /// nearer, group as they do when every group is gone through.
    #[test]
    fn the_merge_s_shortcut_changes_nothing() {
        let roles = [Role::Light, Role::Gunner, Role::Amphibious, Role::Heavy];
        let army = |step: u32| -> Vec<Unit> {
            carpet(36)
                .into_iter()
                .filter(|u| (u.entity * 7 + 3) % 97 >= step as u64 / 2)
                .map(|mut u| {
                    let (i, side) = (u.entity, (u.entity % 2) as u32);
                    // Each side walks towards the other, its rows at their own pace.
                    let way = if side == 0 { 1.0 } else { -1.0 };
                    let pace = 0.4 + (i % 5) as f32 * 0.15;
                    u.prev = [u.pos[0] + way * pace * step.saturating_sub(1) as f32, u.pos[1]];
                    u.pos = [
                        u.pos[0] + way * pace * step as f32,
                        u.pos[1] + ((i * 31 + step as u64) % 3) as f32 * 0.1,
                    ];
                    Unit {
                        side,
                        role: roles[(i / 7 % 4) as usize],
                        ..u
                    }
                })
                .collect()
        };
        let (mut fast, mut full) = (Clusters::default(), Clusters::default());
        full.plain = true;
        let mut icon = 14.0;
        let mut merges = 0;
        for step in 0..90 {
            let units = army(step);
            let zoom = match step {
                20 | 35 => Some((Move::Out, 1.8)),
                50 | 70 => Some((Move::In, 1.0 / 1.8)),
                _ => None,
            };
            for c in [&mut fast, &mut full] {
                let mut shown = None;
                if let Some((way, by)) = zoom {
                    c.step(&units, icon * by, 1.0, way, shown, FLAT);
                    shown = Some(0.0);
                }
                c.step(&units, icon * zoom.map_or(1.0, |z| z.1), 1.0, Move::Stay, shown, FLAT);
                c.advance(1.0 / 30.0);
            }
            icon *= zoom.map_or(1.0, |z| z.1);
            merges += fast.changes;
            assert_eq!(fast.of, full.of, "step {step}");
            assert_eq!(fast.changes, full.changes, "step {step}");
            let places = |c: &Clusters| -> Vec<[u32; 6]> {
                let bits = |v: [f32; 2]| v.map(f32::to_bits);
                c.list
                    .iter()
                    .map(|g| {
                        [bits(g.pos), bits(g.at(1.0)), [g.count, g.size.to_bits()]]
                            .concat()
                            .try_into()
                            .unwrap()
                    })
                    .collect()
            };
            assert_eq!(places(&fast), places(&full), "step {step}");
            assert_eq!(fast.leaving.len(), full.leaving.len(), "step {step}");
        }
        assert!(
            merges > 200 && fast.list.len() > 20,
            "{merges} changes, {} groups",
            fast.list.len()
        );
    }

    /// An icon as a step leaves it, not nudged.
    fn icon_of(side: u32, role: Role, count: u32) -> Cluster {
        Cluster {
            side,
            role,
            count,
            pos: [0.0; 2],
            prev: [0.0; 2],
            radius: 1.0,
            lift: 0.0,
            nudge: [0.0; 2],
            want: [0.0; 2],
            crowded: false,
            offset: [0.0; 2],
            speed: [0.0; 2],
            size: 1.0,
            alpha: 1.0,
            id: 0,
        }
    }

    /// The pairs to nudge apart are those a plain search of every icon
    /// around finds, in its order: the nudges depend on it. With crowded
    /// icons they are those of which one moves, in another order.
    #[test]
    fn the_pairs_are_a_plain_search_s() {
        let icon = 9.0;
        let roles = [Role::Light, Role::Gunner, Role::Amphibious, Role::Heavy, Role::Building];
        for (n, wide) in [(1500, 700.0), (400, 3.0e6), (60, 40.0)] {
            let mut next = random(n as u64);
            // In clumps: over the widest place few would be pairs.
            let clumps = scattered(n / 20, wide, 3);
            let base: Vec<[f32; 2]> = scattered(n, 60.0, 5)
                .iter()
                .enumerate()
                .map(|(i, p)| [p[0] + clumps[i % clumps.len()][0], p[1] + clumps[i % clumps.len()][1]])
                .collect();
            let mut list: Vec<Cluster> = (0..n)
                .map(|_| {
                    icon_of(
                        (next() % 3) as u32,
                        roles[(next() % 5) as usize],
                        1 + (next() % 40) as u32,
                    )
                })
                .collect();
            let width: Vec<f32> = list.iter().map(|c| icon * c.role.scale() * grown(c.count)).collect();
            let cell = icon * 4.0 * Role::Building.scale();
            let key = |p: [f32; 2]| ((p[0] / cell).floor() as i32, (p[1] / cell).floor() as i32);
            let mut cells: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
            for (i, &p) in base.iter().enumerate() {
                cells.entry(key(p)).or_default().push(i);
            }
            let plain = |list: &[Cluster]| {
                let moves = |c: &Cluster| c.role != Role::Building && !c.crowded;
                let mut want = Vec::new();
                for (i, a) in list.iter().enumerate() {
                    let (x, y) = key(base[i]);
                    for k in (-1..=1).flat_map(|dy| (-1..=1).map(move |dx| (x + dx, y + dy))) {
                        for &j in cells.get(&k).into_iter().flatten().filter(|&&j| j > i) {
                            let b = &list[j];
                            let apart_at = 0.5 * (width[i] + width[j]);
                            let near = apart(base[i], base[j]) < apart_at + 2.0 * icon;
                            if a.side == b.side && a.role != b.role && near && (moves(a) || moves(b)) {
                                want.push((i as u32, j as u32, apart_at));
                            }
                        }
                    }
                }
                want
            };
            let want = plain(&list);
            assert!(want.len() > n, "{n}: {} pairs", want.len());
            assert_eq!(
                pairs(&list, &sides(&list, &base, icon), &base, &width, icon, false, 0),
                want,
                "{n}"
            );
            // A third of the icons crowded.
            for c in list.iter_mut().filter(|c| c.role != Role::Building) {
                c.crowded = next().is_multiple_of(3);
            }
            let mut grids = sides(&list, &base, icon);
            for e in grids.grids.iter_mut().flat_map(|g| &mut g.entries) {
                e.word |= if list[e.item as usize].crowded { CROWDED } else { 0 };
            }
            let ordered = |mut pairs: Vec<(u32, u32, f32)>| {
                for p in &mut pairs {
                    (p.0, p.1) = (p.0.min(p.1), p.0.max(p.1));
                }
                pairs.sort_by_key(|p| (p.0, p.1));
                pairs
            };
            let fewer = plain(&list);
            assert!(
                fewer.len() > n / 2 && fewer.len() < want.len(),
                "{n}: {} pairs",
                fewer.len()
            );
            let found = pairs(&list, &grids, &base, &width, icon, true, 0);
            assert_eq!(ordered(found), ordered(fewer), "{n}");
        }
    }

    /// An icon is crowded with more others of its side's other roles around
    /// it than the most, and stays so until three quarters of them are
    /// left; one's own role, another side and a building's own count do not
    /// make one.
    #[test]
    fn an_icon_is_crowded_by_its_side_s_other_roles() {
        let icon = 10.0;
        // A light icon with `others` gunners in a ring two icons from it,
        // some of its own role and the other side's, and a building.
        let scene = |others: usize, crowded: bool| {
            let mut list = vec![icon_of(0, Role::Light, 1)];
            let mut base = vec![[500.0, -300.0]];
            list[0].crowded = crowded;
            let mut ring = |list: &mut Vec<Cluster>, n: usize, side: u32, role: Role, far: f32| {
                for k in 0..n {
                    let a = k as f32 / n as f32 * std::f32::consts::TAU + far;
                    base.push([500.0 + far * a.cos(), -300.0 + far * a.sin()]);
                    list.push(icon_of(side, role, 1));
                }
            };
            ring(&mut list, others, 0, Role::Gunner, 20.0);
            ring(&mut list, 12, 0, Role::Light, 17.0);
            ring(&mut list, 12, 1, Role::Heavy, 14.0);
            ring(&mut list, 1, 0, Role::Building, 9.0);
            // Past two and a half icons of its edge.
            ring(&mut list, 12, 0, Role::Gunner, 31.0);
            let width: Vec<f32> = list.iter().map(|c| icon * c.role.scale() * grown(c.count)).collect();
            let mut grids = sides(&list, &base, icon);
            let any = crowd(&mut list, &mut grids, &base, &width, icon, 8);
            // The grids say what the list does.
            for e in grids.grids.iter().flat_map(|g| &g.entries) {
                assert_eq!(e.word >= CROWDED, list[e.item as usize].crowded);
                assert_eq!(e.word & ROLE, list[e.item as usize].role as u32);
            }
            assert_eq!(any, list.iter().any(|c| c.crowded));
            assert!(
                !list
                    .iter()
                    .any(|c| c.crowded && (c.side == 1 || c.role == Role::Building))
            );
            list[0].crowded
        };
        // The building is one of the others.
        assert!(!scene(7, false));
        assert!(scene(8, false));
        assert!(scene(6, true), "it holds");
        assert!(!scene(5, true));
    }

    fn lattice() -> Vec<Unit> {
        // Four roles a metre apart at each place of a lattice 14 m wide, and
        // three on one spot far from it.
        let roles = [Role::Light, Role::Gunner, Role::Amphibious, Role::Heavy];
        let mut units: Vec<Unit> = (0..12 * 12 * 4)
            .map(|i| {
                let (at, role) = (i / 4, roles[i as usize % 4]);
                unit(
                    i + 1,
                    0,
                    role,
                    (at % 12) as f32 * 14.0 + (i % 4) as f32,
                    (at / 12) as f32 * 14.0,
                )
            })
            .collect();
        for (k, role) in roles[..3].iter().enumerate() {
            units.push(unit(1000 + k as u64, 0, *role, 900.0 + k as f32, 900.0));
        }
        units
    }

    /// With a most set, the icons in the thick of a crowd stay at their
    /// units' middle and the few on one spot are still moved apart; with
    /// none, as before, every icon may move.
    #[test]
    fn a_crowd_s_icons_stay_and_a_few_are_still_nudged() {
        let units = lattice();
        let run = |crowd: u32, few: u32| {
            let mut c = Clusters::new(crowd, few);
            for _ in 0..40 {
                c.step(&units, 10.0, 1.0, Move::Stay, None, FLAT);
            }
            assert_eq!(c.list.len(), 12 * 12 * 4 + 3);
            c
        };
        let middle = |c: &Clusters, g: usize| {
            let (mut sum, mut n) = ([0.0f32; 2], 0.0);
            for (u, _) in units.iter().zip(&c.of).filter(|(_, of)| **of as usize == g) {
                (sum, n) = ([sum[0] + u.pos[0], sum[1] + u.pos[1]], n + 1.0);
            }
            [sum[0] / n, sum[1] / n]
        };
        let moved = |c: &Clusters, far: bool| -> Vec<f32> {
            let of = |g: &usize| (c.list[*g].pos[0] > 500.0) == far;
            (0..c.list.len())
                .filter(of)
                .map(|g| apart(c.list[g].pos, middle(c, g)))
                .collect()
        };
        // The least between two of the three on one spot.
        let apart_far = |c: &Clusters| {
            let far: Vec<[f32; 2]> = c.list.iter().filter(|g| g.pos[0] > 500.0).map(|g| g.pos).collect();
            let pairs = (0..3).flat_map(|a| (a + 1..3).map(move |b| (a, b)));
            pairs.map(|(a, b)| apart(far[a], far[b])).fold(f32::MAX, f32::min)
        };
        let (free, held) = (run(0, 0), run(8, 0));
        // An icon moves once its place is most of an icon off ([`HOLD`]).
        let free_moved = moved(&free, false).iter().filter(|d| **d > 3.0).count();
        assert!(free_moved > 150, "{free_moved}");
        assert!(apart_far(&free) > 7.0, "{}", apart_far(&free));
        // All of the lattice but its rim.
        let still = moved(&held, false).iter().filter(|d| **d == 0.0).count();
        assert!(still >= 10 * 10 * 4, "{still}");
        assert!(apart_far(&held) > 7.0, "{}", apart_far(&held));
        assert_eq!(held.list.iter().filter(|c| c.crowded).count(), still);
        // With no more icons than the few, none is crowded: as with no most.
        let places = |c: &Clusters| c.list.iter().map(|g| (g.pos, g.nudge, g.crowded)).collect::<Vec<_>>();
        assert_eq!(places(&run(8, 579)), places(&free));
        assert_ne!(places(&run(8, 578)), places(&free));
        // Once many, they are until three quarters of the few are left.
        let mut c = held;
        for (few, many) in [(700, true), (771, true), (772, false), (700, false), (578, true)] {
            c.few = few;
            c.step(&units, 10.0, 1.0, Move::Stay, None, FLAT);
            assert_eq!(c.list.iter().any(|g| g.crowded), many, "{few}");
            assert!(c.list.iter().all(|g| !g.crowded || g.nudge == [0.0; 2]));
        }
        c.clear();
        assert_eq!((c.crowd, c.few, c.many), (8, 578, false));
    }
}
