//! Things that stand on the ground in units' way: rocks, trees, wrecks.
//!
//! An obstacle is a capsule: every point within `radius` of a segment
//! (`half` to either side of its centre along `dir`; 0: a disc). It has a
//! strength, and a movement class a crush. The rule, everywhere: the
//! obstacle **gives way** to a class whose crush is higher than its
//! strength, and is **solid** to any other.
//!
//! Three layers of navigation hold to it:
//! 1. collision pushes a body out of what is solid to it
//!    ([`crate::collision`]);
//! 2. avoidance steers around it ([`crate::avoidance`]);
//! 3. routes keep out of the cells where a unit could not pass
//!    ([`Obstacles::close_cells`], read by `nav::ProfileGrid`).
//!
//! The first two read the obstacles as they are now, the third as they were
//! when the last repair of the routes started (`Terrain::obstacles`).
//!
//! One that **lets out** ([`Shape::lets_out`]: a building units are made in)
//! is solid as any other, but a unit added inside it has a pass
//! ([`crate::collision::Pass`]): the first two layers leave that one obstacle
//! out for it, and its routes start outside, until the unit is clear of it.
use crate::math::WorldPos;
use crate::nav::MovementProfile;
use crate::terrain::Terrain;
use std::ops::{Add, Sub};
use std::sync::{Arc, OnceLock};

/// Side of the index's buckets, world units.
const BUCKET: f32 = 16.0;
/// An obstacle that reaches this far from its centre closes the cells it
/// stands on by itself: half a cell. A smaller one is walked around within
/// its cell.
const BIG: f32 = 4.0;
/// The strength of one that is gone.
const GONE: u32 = u32::MAX;

/// Where an obstacle is and how far it reaches.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Shape {
    /// Its caller's id (an entity); unique.
    pub id: u64,
    pub pos: WorldPos,
    /// The axis' direction, a unit vector; not read with a `half` of 0.
    pub dir: WorldPos,
    pub half: f32,
    pub radius: f32,
    /// A unit added inside it may walk out (the module doc).
    pub lets_out: bool,
}

#[inline]
fn dot(a: WorldPos, b: WorldPos) -> f32 {
    a.x * b.x + a.y * b.y
}

impl Shape {
    /// How far the axis reaches from the centre along x and y.
    fn axis(&self) -> WorldPos {
        self.dir.scaled(self.half)
    }

    /// The point of the axis nearest to `p`.
    #[inline]
    pub fn nearest(&self, p: WorldPos) -> WorldPos {
        if self.half == 0.0 {
            return self.pos;
        }
        let t = dot(p.sub(self.pos), self.dir).clamp(-self.half, self.half);
        self.pos.add(self.dir.scaled(t))
    }

    fn ends(&self) -> (WorldPos, WorldPos) {
        let a = self.axis();
        (self.pos.sub(a), self.pos.add(a))
    }

    /// `x0, y0, x1, y1` of the box around it, `by` wider on every side.
    fn bounds(&self, by: f32) -> [f32; 4] {
        let (a, r) = (self.axis(), self.radius + by);
        let (hx, hy) = (a.x.abs() + r, a.y.abs() + r);
        [self.pos.x - hx, self.pos.y - hy, self.pos.x + hx, self.pos.y + hy]
    }
}

/// The nearest points of the segments `a` and `b` to each other.
fn nearest_points(a: (WorldPos, WorldPos), b: (WorldPos, WorldPos)) -> (WorldPos, WorldPos) {
    let onto = |p: WorldPos, s: (WorldPos, WorldPos)| {
        let d = s.1.sub(s.0);
        let len = dot(d, d);
        let t = if len > 0.0 {
            (dot(p.sub(s.0), d) / len).clamp(0.0, 1.0)
        } else {
            0.0
        };
        s.0.add(d.scaled(t))
    };
    // Crossing segments meet; of others, one end is nearest.
    let (da, db, ab) = (a.1.sub(a.0), b.1.sub(b.0), b.0.sub(a.0));
    let cross = da.x * db.y - da.y * db.x;
    if cross != 0.0 {
        let t = (ab.x * db.y - ab.y * db.x) / cross;
        let s = (ab.x * da.y - ab.y * da.x) / cross;
        if (0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&s) {
            let p = a.0.add(da.scaled(t));
            return (p, p);
        }
    }
    let pairs = [
        (a.0, onto(a.0, b)),
        (a.1, onto(a.1, b)),
        (onto(b.0, a), b.0),
        (onto(b.1, a), b.1),
    ];
    let mut best = pairs[0];
    for p in &pairs[1..] {
        if p.0.dist(p.1) < best.0.dist(best.1) {
            best = *p;
        }
    }
    best
}

/// The shapes with a grid over them: each is listed in every bucket its box
/// touches.
#[derive(Debug, Default)]
struct Index {
    /// Ascending by id.
    shapes: Vec<Shape>,
    min: (i32, i32),
    cols: i32,
    rows: i32,
    start: Vec<u32>,
    listed: Vec<u32>,
}

fn bucket(v: f32) -> i32 {
    ae_math::floor(v / BUCKET) as i32
}

fn buckets([x0, y0, x1, y1]: [f32; 4]) -> [i32; 4] {
    [bucket(x0), bucket(y0), bucket(x1), bucket(y1)]
}

impl Index {
    fn new(mut shapes: Vec<Shape>) -> Self {
        shapes.sort_unstable_by_key(|s| s.id);
        assert!(shapes.windows(2).all(|w| w[0].id != w[1].id), "an obstacle's id twice");
        if shapes.is_empty() {
            return Self::default();
        }
        let boxes: Vec<[i32; 4]> = shapes.iter().map(|s| buckets(s.bounds(0.0))).collect();
        let all = boxes.iter().fold([i32::MAX, i32::MAX, i32::MIN, i32::MIN], |a, b| {
            [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])]
        });
        let (cols, rows) = (all[2] - all[0] + 1, all[3] - all[1] + 1);
        let of = |b: &[i32; 4]| {
            let (x0, x1, y0) = (b[0] - all[0], b[2] - all[0], all[1]);
            (b[1] - y0..=b[3] - y0).flat_map(move |y| (x0..=x1).map(move |x| (y * cols + x) as usize))
        };
        let mut start = vec![0u32; (cols * rows) as usize + 1];
        for b in &boxes {
            of(b).for_each(|k| start[k + 1] += 1);
        }
        for k in 1..start.len() {
            start[k] += start[k - 1];
        }
        let mut at = start.clone();
        let mut listed = vec![0; start[start.len() - 1] as usize];
        for (i, b) in boxes.iter().enumerate() {
            for k in of(b) {
                listed[at[k] as usize] = i as u32;
                at[k] += 1;
            }
        }
        Self {
            shapes,
            min: (all[0], all[1]),
            cols,
            rows,
            start,
            listed,
        }
    }

    /// The buckets of the box `b` ([`buckets`]), which is in the grid.
    fn places(&self, b: [i32; 4]) -> impl Iterator<Item = usize> + use<> {
        let ((x0, y0), cols) = (self.min, self.cols);
        (b[1] - y0..=b[3] - y0).flat_map(move |y| (b[0] - x0..=b[2] - x0).map(move |x| (y * cols + x) as usize))
    }

    /// This without the shapes that `stays` is false for and with `new`
    /// (ascending by id): what [`Self::new`] makes of them, for much less where
    /// few differ, but that the grid may reach further. `None`: one of `new`
    /// is outside the grid.
    fn changed(&self, stays: impl Fn(usize) -> bool, new: &[Shape]) -> Option<Self> {
        let boxes: Vec<[i32; 4]> = new.iter().map(|s| buckets(s.bounds(0.0))).collect();
        let (x1, y1) = (self.min.0 + self.cols, self.min.1 + self.rows);
        if !(boxes.iter()).all(|b| b[0] >= self.min.0 && b[1] >= self.min.1 && b[2] < x1 && b[3] < y1) {
            return None;
        }
        const OUT: u32 = u32::MAX;
        let mut shapes = Vec::with_capacity(self.shapes.len() + new.len());
        // Where each shape is now; it ascends, so a bucket stays in order.
        let mut to = Vec::with_capacity(self.shapes.len());
        // The buckets that differ, with what comes into them (`OUT`: nothing).
        let mut edits: Vec<(usize, u32)> = Vec::new();
        let mut coming = new.iter().zip(&boxes).peekable();
        let mut add = |shapes: &mut Vec<Shape>, edits: &mut Vec<(usize, u32)>, below: Option<u64>| {
            while let Some((s, b)) = coming.next_if(|(s, _)| below.is_none_or(|id| s.id < id)) {
                edits.extend(self.places(*b).map(|k| (k, shapes.len() as u32)));
                shapes.push(*s);
            }
        };
        for (i, s) in self.shapes.iter().enumerate() {
            add(&mut shapes, &mut edits, Some(s.id));
            if stays(i) {
                to.push(shapes.len() as u32);
                shapes.push(*s);
            } else {
                to.push(OUT);
                edits.extend(self.places(buckets(s.bounds(0.0))).map(|k| (k, OUT)));
            }
        }
        add(&mut shapes, &mut edits, None);
        edits.sort_unstable();
        let mut start = Vec::with_capacity(self.start.len());
        let mut listed: Vec<u32> = Vec::with_capacity(self.listed.len() + edits.len());
        // The buckets from `a` to before `b`, which hold what they did.
        let same = |start: &mut Vec<u32>, listed: &mut Vec<u32>, a: usize, b: usize| {
            let by = (listed.len() as u32).wrapping_sub(self.start[a]);
            start.extend(self.start[a..b].iter().map(|s| s.wrapping_add(by)));
            let held = self.start[a] as usize..self.start[b] as usize;
            listed.extend(self.listed[held].iter().map(|&i| to[i as usize]));
        };
        let mut from = 0;
        for edit in edits.chunk_by(|a, b| a.0 == b.0) {
            let k = edit[0].0;
            same(&mut start, &mut listed, from, k);
            let first = listed.len();
            start.push(first as u32);
            let held = self.start[k] as usize..self.start[k + 1] as usize;
            listed.extend(self.listed[held].iter().map(|&i| to[i as usize]).filter(|&i| i != OUT));
            listed.extend(edit.iter().map(|e| e.1).filter(|&i| i != OUT));
            listed[first..].sort_unstable();
            from = k + 1;
        }
        same(&mut start, &mut listed, from, self.start.len() - 1);
        start.push(listed.len() as u32);
        Some(Self {
            shapes,
            start,
            listed,
            ..*self
        })
    }

    /// Every shape whose box meets the box `at`, each once, in the grid's
    /// order.
    #[inline]
    fn each(&self, at: [f32; 4], mut f: impl FnMut(usize, &Shape)) {
        let [x0, y0, x1, y1] = buckets(at);
        let (x0, y0) = (x0.max(self.min.0), y0.max(self.min.1));
        let (x1, y1) = (x1.min(self.min.0 + self.cols - 1), y1.min(self.min.1 + self.rows - 1));
        for y in y0..=y1 {
            for x in x0..=x1 {
                let k = ((y - self.min.1) * self.cols + x - self.min.0) as usize;
                for &i in &self.listed[self.start[k] as usize..self.start[k + 1] as usize] {
                    let s = &self.shapes[i as usize];
                    let b = s.bounds(0.0);
                    if b[0] > at[2] || b[2] < at[0] || b[1] > at[3] || b[3] < at[1] {
                        continue;
                    }
                    // In the first of the buckets they share.
                    if bucket(b[0]).max(x0) == x && bucket(b[1]).max(y0) == y {
                        f(i as usize, s);
                    }
                }
            }
        }
    }
}

/// The obstacles at one time. Made anew when one comes, goes or changes its
/// strength; the index is shared as long as none comes.
#[derive(Clone, Debug, Default)]
pub struct Obstacles {
    index: Arc<Index>,
    /// By place in the index; [`GONE`]: not there any more.
    strength: Vec<u32>,
    /// Made when it is first asked for: a strength may change every tick.
    digest: OnceLock<u64>,
}

// A save has the shapes and strengths, those gone too, and a load makes the
// index anew.
impl serde::Serialize for Obstacles {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        (&self.index.shapes, &self.strength).serialize(s)
    }
}

impl<'de> serde::Deserialize<'de> for Obstacles {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let (shapes, strength): (Vec<Shape>, Vec<u32>) = serde::Deserialize::deserialize(d)?;
        if shapes.len() != strength.len() || !shapes.windows(2).all(|w| w[0].id < w[1].id) {
            return Err(serde::de::Error::custom("invalid obstacles"));
        }
        Ok(Self::of(Arc::new(Index::new(shapes)), strength))
    }
}

impl Obstacles {
    /// Of shapes with their strengths, in any order.
    pub fn new(mut all: Vec<(Shape, u32)>) -> Self {
        all.sort_unstable_by_key(|(s, _)| s.id);
        let strength = all.iter().map(|a| a.1.min(GONE - 1)).collect();
        let index = Index::new(all.into_iter().map(|a| a.0).collect());
        Self::of(Arc::new(index), strength)
    }

    fn of(index: Arc<Index>, strength: Vec<u32>) -> Self {
        Self {
            index,
            strength,
            digest: OnceLock::new(),
        }
    }

    fn hash(&self) -> u64 {
        let mut h = crate::rng::StateHasher::new();
        for (s, &hp) in self.shapes().iter().zip(&self.strength).filter(|(_, hp)| **hp != GONE) {
            h.u64(s.id);
            for v in [s.pos.x, s.pos.y, s.dir.x, s.dir.y, s.half, s.radius] {
                h.f32_bits(v);
            }
            h.u32(hp);
            // (Only then: the digests of obstacles that do not stay as they were.)
            if s.lets_out {
                h.u32(1);
            }
        }
        h.finish()
    }

    /// These with other strengths, in the order of [`Self::shapes`];
    /// `None`: it is gone.
    pub fn with_strengths(&self, strength: impl Iterator<Item = Option<u32>>) -> Self {
        let strength: Vec<u32> = strength.map(|s| s.map_or(GONE, |s| s.min(GONE - 1))).collect();
        assert_eq!(strength.len(), self.index.shapes.len(), "a strength for every obstacle");
        Self::of(Arc::clone(&self.index), strength)
    }

    /// What [`Self::new`] makes of these and `new`: each of [`Self::shapes`]
    /// has its strength in `strength`, but those with `None`, which are gone.
    pub fn changed(&self, strength: &[Option<u32>], mut new: Vec<(Shape, u32)>) -> Self {
        assert_eq!(strength.len(), self.index.shapes.len(), "a strength for every obstacle");
        new.sort_unstable_by_key(|(s, _)| s.id);
        let shapes: Vec<Shape> = new.iter().map(|n| n.0).collect();
        let stay = || (self.shapes().iter().zip(strength)).filter_map(|(s, hp)| Some((*s, (*hp)?)));
        let index = (!self.is_empty()).then(|| self.index.changed(|k| strength[k].is_some(), &shapes));
        let Some(index) = index.flatten() else {
            return Self::new(stay().chain(new).collect());
        };
        let mut all = Vec::with_capacity(index.shapes.len());
        let mut new = new.into_iter().peekable();
        for (s, hp) in stay() {
            while let Some((_, hp)) = new.next_if(|n| n.0.id < s.id) {
                all.push(hp.min(GONE - 1));
            }
            all.push(hp.min(GONE - 1));
        }
        all.extend(new.map(|n| n.1.min(GONE - 1)));
        Self::of(Arc::new(index), all)
    }

    /// Every shape of the index, ascending by id, those gone too.
    pub fn shapes(&self) -> &[Shape] {
        &self.index.shapes
    }

    /// The strength of the shape at `k`; `None`: it is gone.
    pub fn strength(&self, k: usize) -> Option<u32> {
        Some(self.strength[k]).filter(|&s| s != GONE)
    }

    pub fn is_empty(&self) -> bool {
        self.index.shapes.is_empty()
    }

    /// Of the shapes and strengths of those not gone.
    pub fn digest(&self) -> u64 {
        *self.digest.get_or_init(|| self.hash())
    }

    /// Whether the one at `k` stops a class with this crush.
    #[inline]
    fn solid(&self, k: usize, crush: u32) -> bool {
        self.strength[k] != GONE && self.strength[k] >= crush
    }

    /// Every obstacle solid to `crush` whose box is within `range` of `p`'s,
    /// but the one with the id `pass` (a unit's [`crate::collision::Pass`]).
    #[inline]
    pub(crate) fn solid_near(
        &self,
        p: WorldPos,
        range: f32,
        crush: u32,
        pass: Option<u64>,
        mut f: impl FnMut(usize, &Shape),
    ) {
        let at = [p.x - range, p.y - range, p.x + range, p.y + range];
        self.index.each(at, |k, s| {
            if self.solid(k, crush) && pass != Some(s.id) {
                f(k, s);
            }
        });
    }

    /// The place of the one with this id, if it is there.
    pub fn find(&self, id: u64) -> Option<usize> {
        let k = self.shapes().binary_search_by_key(&id, |s| s.id).ok()?;
        self.strength(k).map(|_| k)
    }

    /// Of those that let out and are solid to `crush`, the one a body of
    /// `radius` at `p` is deepest in (the lowest id of equals), if any.
    pub(crate) fn letting_out(&self, p: WorldPos, radius: f32, crush: u32) -> Option<&Shape> {
        let mut best: Option<(f32, usize)> = None;
        self.solid_near(p, radius, crush, None, |k, s| {
            let depth = s.radius + radius - s.nearest(p).dist(p);
            if s.lets_out && depth > 0.0 && best.is_none_or(|(d, _)| depth > d) {
                best = Some((depth, k));
            }
        });
        best.map(|b| &self.shapes()[b.1])
    }

    /// Whether a body of `radius` at `p` is clear of everything solid to it.
    pub fn clear(&self, p: WorldPos, radius: f32, crush: u32) -> bool {
        let mut clear = true;
        self.solid_near(p, radius, crush, None, |_, s| {
            clear &= s.nearest(p).dist(p) >= s.radius + radius;
        });
        clear
    }

    /// The obstacles that give way to `crush` and that a body of `radius`
    /// touches on its way from `from` to `to`, but the one with the id `pass`.
    pub(crate) fn crushed(
        &self,
        from: WorldPos,
        to: WorldPos,
        radius: f32,
        (crush, pass): (u32, Option<u64>),
        mut f: impl FnMut(usize),
    ) {
        let at = [
            from.x.min(to.x) - radius,
            from.y.min(to.y) - radius,
            from.x.max(to.x) + radius,
            from.y.max(to.y) + radius,
        ];
        self.index.each(at, |k, s| {
            if self.strength[k] == GONE || self.strength[k] >= crush || pass == Some(s.id) {
                return;
            }
            let (a, b) = nearest_points((from, to), s.ends());
            if a.dist(b) < s.radius + radius {
                f(k);
            }
        });
    }

    /// The cells (`x0, y0, x1, y1`, inclusive) whose passability may differ
    /// between `self` and `next` for units of `classes`, a rect for each
    /// obstacle that came, went, or is solid to others now. A class that needs
    /// water widens only the rects with water deep enough for it: a wreck on
    /// land costs no more for the ships there are.
    pub fn changed_cells(
        &self,
        next: &Self,
        classes: &[MovementProfile],
        terrain: &Terrain,
    ) -> Vec<(i32, i32, i32, i32)> {
        let geom = &terrain.geom;
        // The cells whose way between `s` and another a unit of `radius` may
        // not fit through.
        let about = |s: &Shape, radius: f32| {
            let b = s.bounds(2.0 * radius + geom.cell_size);
            let cell = |v: f32| ae_math::floor(v / geom.cell_size) as i32;
            let (x0, y0) = (cell(b[0]).max(0), cell(b[1]).max(0));
            let (x1, y1) = (cell(b[2]).min(geom.cells_x - 1), cell(b[3]).min(geom.cells_y - 1));
            (x0 <= x1 && y0 <= y1).then_some((x0, y0, x1, y1))
        };
        let afloat = |c: &&MovementProfile| c.medium.min_depth > 0;
        let ashore = classes.iter().filter(|c| !afloat(c));
        let ashore = ashore.fold(0.0f32, |m, c| m.max(c.unit_radius));
        let widest = |s: &Shape| {
            classes.iter().filter(afloat).fold(ashore, |m, c| {
                let deep = |(x0, y0, x1, y1): (i32, i32, i32, i32)| {
                    (y0..=y1).any(|y| (x0..=x1).any(|x| terrain.depth(x, y) >= c.medium.min_depth))
                };
                let wider = c.unit_radius > m && terrain.has_water() && about(s, c.unit_radius).is_some_and(deep);
                if wider {
                    c.unit_radius
                } else {
                    m
                }
            })
        };
        let mut out = Vec::new();
        let mut note = |s: &Shape, in_: &Self, was: Option<u32>, is: Option<u32>| {
            let stops = |hp: Option<u32>, crush: u32| hp.is_some_and(|hp| hp >= crush);
            if classes.iter().any(|c| stops(was, c.crush) != stops(is, c.crush)) {
                let widest = widest(s);
                if in_.closes(s, widest) {
                    out.extend(about(s, widest));
                }
            }
        };
        // Both ascend by id.
        let (a, b) = (self.shapes(), next.shapes());
        let (mut i, mut j) = (0, 0);
        while i < a.len() || j < b.len() {
            let (x, y) = (a.get(i), b.get(j));
            match (x, y) {
                (Some(x), Some(y)) if x == y => {
                    if self.strength[i] != next.strength[j] {
                        note(x, self, self.strength(i), next.strength(j));
                    }
                    (i, j) = (i + 1, j + 1);
                }
                (Some(x), y) if y.is_none_or(|y| x.id <= y.id) => {
                    note(x, self, self.strength(i), None);
                    i += 1;
                }
                (_, Some(y)) => {
                    note(y, next, None, next.strength(j));
                    j += 1;
                }
                (Some(_), None) | (None, None) => unreachable!("the arm above takes it"),
            }
        }
        out
    }

    /// Whether `s`, one of these, can close a cell to a class up to `widest`:
    /// by itself, or with a neighbour too near to pass between.
    fn closes(&self, s: &Shape, widest: f32) -> bool {
        let mut near = s.half + s.radius >= BIG;
        if !near {
            self.index.each(s.bounds(2.0 * widest), |_, o| near |= o.id != s.id);
        }
        near
    }

    /// Calls `close` for each cell of the rect `x0..=x1` by `y0..=y1` that a
    /// unit of `radius` and `crush` cannot cross, some of them more than once:
    /// * one whose centre is nearer to a big obstacle than both radii, or that
    ///   its axis goes through;
    /// * one that the line between two obstacles goes through whose gap is
    ///   narrower than the unit.
    ///
    /// Every obstacle solid to the class counts; the rest of its cell is the
    /// steering's to find a way through. The unit's width is counted here,
    /// so a class's clearance is not to be added.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn close_cells(
        &self,
        cell_size: f32,
        radius: f32,
        crush: u32,
        (x0, y0, x1, y1): (i32, i32, i32, i32),
        mut close: impl FnMut(i32, i32),
    ) {
        let side = cell_size;
        let cell = |v: f32| ae_math::floor(v / side) as i32;
        let reach = 2.0 * radius + side;
        let at = [
            x0 as f32 * side - reach,
            y0 as f32 * side - reach,
            (x1 + 1) as f32 * side + reach,
            (y1 + 1) as f32 * side + reach,
        ];
        let mut keep = |x: i32, y: i32| {
            if (x0..=x1).contains(&x) && (y0..=y1).contains(&y) {
                close(x, y);
            }
        };
        self.index.each(at, |k, s| {
            if !self.solid(k, crush) {
                return;
            }
            if s.half + s.radius >= BIG {
                let (a, b) = s.ends();
                line_cells(a, b, side, &mut keep);
                let b = s.bounds(radius);
                let r = s.radius + radius;
                for y in cell(b[1]).max(y0)..=cell(b[3]).min(y1) {
                    for x in cell(b[0]).max(x0)..=cell(b[2]).min(x1) {
                        let c = WorldPos::new((x as f32 + 0.5) * side, (y as f32 + 0.5) * side);
                        if s.nearest(c).dist(c) < r {
                            keep(x, y);
                        }
                    }
                }
            }
            self.index.each(s.bounds(2.0 * radius), |j, o| {
                if j == k || !self.solid(j, crush) {
                    return;
                }
                let (a, b) = nearest_points(s.ends(), o.ends());
                if a.dist(b) < s.radius + o.radius + 2.0 * radius {
                    line_cells(a, b, side, &mut keep);
                }
            });
        });
    }
}

/// Every cell of side `side` that the line from `a` to `b` goes through, so
/// that two in a row share an edge.
fn line_cells(a: WorldPos, b: WorldPos, side: f32, f: &mut impl FnMut(i32, i32)) {
    let cell = |v: f32| ae_math::floor(v / side) as i32;
    let (mut x, mut y) = (cell(a.x), cell(a.y));
    let (ex, ey) = (cell(b.x), cell(b.y));
    let (dx, dy) = (b.x - a.x, b.y - a.y);
    let (sx, sy) = ((ex - x).signum(), (ey - y).signum());
    // Where along the line (0 to 1) it next crosses an edge of either axis.
    let next = |from: f32, d: f32, c: i32, s: i32| {
        if s == 0 {
            f32::MAX
        } else {
            ((c + i32::from(s > 0)) as f32 * side - from) / d
        }
    };
    f(x, y);
    while (x, y) != (ex, ey) {
        // An axis that is there already is done, whatever the rounding.
        let tx = if x == ex { f32::MAX } else { next(a.x, dx, x, sx) };
        let ty = if y == ey { f32::MAX } else { next(a.y, dy, y, sy) };
        if x != ex && (y == ey || tx <= ty) {
            x += sx;
        } else {
            y += sy;
        }
        f(x, y);
    }
}

/// The obstacles and the crush of each body of a step: body `i` is of class
/// `class_of[i]`.
#[derive(Clone, Copy)]
pub struct Solids<'a> {
    pub obstacles: &'a Obstacles,
    /// By class.
    pub crush: &'a [u32],
    pub class_of: &'a [u8],
}

impl Solids<'_> {
    /// Body `i`'s crush.
    #[inline]
    pub(crate) fn crush(&self, i: usize) -> u32 {
        self.crush[self.class_of[i] as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nav::{default_profiles, ProfileGrid};
    use crate::rng::Rng;
    use crate::terrain::{Medium, TestTerrain};
    use std::collections::BTreeSet;

    fn disc(id: u64, x: f32, y: f32, radius: f32) -> Shape {
        Shape {
            id,
            pos: WorldPos::new(x, y),
            dir: WorldPos::ZERO,
            half: 0.0,
            radius,
            lets_out: false,
        }
    }

    /// Capsules and discs of all sizes over a `side` square.
    fn scattered(n: u64, side: f32, seed: u64) -> Vec<(Shape, u32)> {
        let mut rng = Rng::new(seed);
        (0..n)
            .map(|id| {
                let a = rng.range(0.0, std::f32::consts::TAU);
                let long = rng.chance(0.5);
                let s = Shape {
                    id: id * 3,
                    pos: WorldPos::new(rng.range(0.0, side), rng.range(0.0, side)),
                    dir: WorldPos::new(ae_math::cos(a), ae_math::sin(a)),
                    half: if long { rng.range(0.5, 14.0) } else { 0.0 },
                    radius: rng.range(0.3, 7.0),
                    lets_out: false,
                };
                (s, rng.range_i32(0, 500) as u32)
            })
            .collect()
    }

    #[test]
    fn a_changed_index_is_the_one_made_anew() {
        let mut rng = Rng::new(11);
        let mut now = Obstacles::new(scattered(400, 600.0, 5));
        let mut spare = scattered(4000, 600.0, 6).into_iter().skip(1);
        for round in 0..60 {
            let mut left: Vec<Option<u32>> = (0..now.shapes().len()).map(|k| now.strength(k)).collect();
            for hp in &mut left {
                if rng.chance(0.02) {
                    *hp = None;
                } else if rng.chance(0.05) {
                    *hp = Some(rng.range_i32(0, 500) as u32);
                }
            }
            // Between the ids there are, before them all and after them, and
            // now and then one again in another place.
            let mut new: Vec<(Shape, u32)> = Vec::new();
            for (mut s, hp) in spare.by_ref().take(rng.range_i32(1, 9) as usize) {
                s.id = u64::from(rng.range_i32(0, 6000) as u32);
                new.push((s, hp));
            }
            if round % 20 == 7 {
                // Outside the grid.
                new[0].0.pos = WorldPos::new(900.0 + round as f32, 40.0);
            }
            new.sort_by_key(|n| n.0.id);
            new.dedup_by_key(|n| n.0.id);
            let stay = |s: &Shape| new.iter().all(|n| n.0.id != s.id);
            for (s, hp) in now.shapes().iter().zip(&mut left) {
                if !stay(s) {
                    *hp = None;
                }
            }
            let mut all: Vec<(Shape, u32)> = (now.shapes().iter().zip(&left))
                .filter_map(|(s, hp)| Some((*s, (*hp)?)))
                .collect();
            all.extend(&new);
            let anew = Obstacles::new(all);
            new.reverse();
            now = now.changed(&left, new);
            assert_eq!(now.shapes(), anew.shapes());
            assert_eq!(now.strength, anew.strength);
            assert_eq!(now.digest(), anew.digest());
            // The same ones in the same order, all over and beyond.
            for _ in 0..200 {
                let (x, y) = (rng.range(-50.0, 1100.0), rng.range(-50.0, 700.0));
                let at = [x, y, x + rng.range(0.0, 90.0), y + rng.range(0.0, 90.0)];
                let seen = |o: &Obstacles| {
                    let mut seen = Vec::new();
                    o.index.each(at, |k, _| seen.push(k));
                    seen
                };
                assert_eq!(seen(&now), seen(&anew));
            }
        }
    }

    /// The nearest two points of two segments, by looking along both.
    fn gap(a: (WorldPos, WorldPos), b: (WorldPos, WorldPos)) -> f32 {
        let mut best = f32::MAX;
        for i in 0..=200 {
            for j in 0..=200 {
                let (p, q) = (a.0.lerp(a.1, i as f32 / 200.0), b.0.lerp(b.1, j as f32 / 200.0));
                best = best.min(p.dist(q));
            }
        }
        best
    }

    #[test]
    fn nearest_points_are_the_nearest() {
        let mut rng = Rng::new(3);
        let mut p = || WorldPos::new(rng.range(0.0, 10.0), rng.range(0.0, 10.0));
        for _ in 0..60 {
            let (a, b) = ((p(), p()), (p(), p()));
            let (x, y) = nearest_points(a, b);
            assert!((x.dist(y) - gap(a, b)).abs() < 0.1, "{a:?} {b:?}");
        }
        let o = WorldPos::new(1.0, 2.0);
        let (x, y) = nearest_points((o, o), (o, o));
        assert_eq!((x, y), (o, o));
    }

    #[test]
    fn the_grid_finds_what_a_search_of_all_finds() {
        let all = scattered(400, 300.0, 5);
        let o = Obstacles::new(all.clone());
        let mut rng = Rng::new(9);
        for _ in 0..300 {
            let p = WorldPos::new(rng.range(-30.0, 330.0), rng.range(-30.0, 330.0));
            let (r, crush) = (rng.range(0.5, 6.0), rng.range_i32(0, 500) as u32);
            let want = all
                .iter()
                .all(|(s, hp)| *hp < crush || s.nearest(p).dist(p) >= s.radius + r);
            assert_eq!(o.clear(p, r, crush), want);
            let to = p.add(WorldPos::new(rng.range(-9.0, 9.0), rng.range(-9.0, 9.0)));
            let mut got = Vec::new();
            o.crushed(p, to, r, (crush, None), |k| got.push(o.shapes()[k].id));
            got.sort_unstable();
            let want: Vec<u64> = all
                .iter()
                .filter(|(s, hp)| {
                    let (a, b) = nearest_points((p, to), s.ends());
                    *hp < crush && a.dist(b) < s.radius + r
                })
                .map(|a| a.0.id)
                .collect();
            assert_eq!(got, want);
        }
    }

    fn class(radius: f32, crush: u32) -> MovementProfile {
        MovementProfile {
            unit_radius: radius,
            crush,
            clearance_cells: 1,
            ..default_profiles(8.0).remove(0)
        }
    }

    /// 60 by 60 cells of land, those that `wet` picks a lake 5 m deep.
    fn by_a_lake(wet: impl Fn(usize, usize) -> bool) -> Terrain {
        let mut cells = TestTerrain::new(60, 60);
        for (i, h) in cells.height.iter_mut().enumerate() {
            *h = if wet(i % 60, i / 60) { 40 } else { 100 };
        }
        let mut cells = cells.into_cells(1);
        cells.flood(90);
        let mut t = cells.finish();
        t.geom.cell_size = 8.0;
        t
    }

    /// The widest class there is, for water 3 m deep.
    fn ship() -> MovementProfile {
        MovementProfile {
            medium: Medium::ship(30),
            ..class(10.0, 0)
        }
    }

    fn closed(o: &Obstacles, radius: f32, crush: u32) -> BTreeSet<(i32, i32)> {
        let mut out = BTreeSet::new();
        o.close_cells(8.0, radius, crush, (0, 0, 19, 19), |x, y| {
            out.insert((x, y));
        });
        out
    }

    #[test]
    fn a_lone_tree_closes_nothing_and_a_row_of_them_is_a_wall() {
        let lone = Obstacles::new(vec![(disc(1, 60.0, 60.0, 0.5), 100)]);
        assert!(closed(&lone, 3.0, 60).is_empty());
        // Trees 5 m apart, across the map: no way through for 3 m of radius,
        // one for 2 m, and one for whoever crushes them.
        let row = |apart: f32| {
            let n = (160.0 / apart) as u64 + 1;
            Obstacles::new((0..n).map(|k| (disc(k, k as f32 * apart, 83.0, 0.5), 100)).collect())
        };
        let wall: BTreeSet<(i32, i32)> = (0..20).map(|x| (x, 10)).collect();
        assert_eq!(closed(&row(5.0), 3.0, 60), wall);
        assert_eq!(closed(&row(5.0), 3.0, 100), wall, "equal is solid");
        assert!(closed(&row(5.0), 2.0, 60).is_empty());
        assert!(closed(&row(5.0), 3.0, 101).is_empty());
    }

    /// A long one lies across cells whose centres it does not reach.
    #[test]
    fn a_long_obstacle_lets_nobody_through_itself() {
        for a in 0..24 {
            let a = a as f32 * 0.26;
            let s = Shape {
                half: 40.0,
                dir: WorldPos::new(ae_math::cos(a), ae_math::sin(a)),
                ..disc(1, 81.0, 79.0, 0.3)
            };
            let cells = closed(&Obstacles::new(vec![(s, 1)]), 0.2, 0);
            let mut at = cells.clone();
            // All of them hang together by their edges.
            let mut todo = vec![at.pop_first().unwrap()];
            while let Some((x, y)) = todo.pop() {
                for n in [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)] {
                    if at.remove(&n) {
                        todo.push(n);
                    }
                }
            }
            assert!(at.is_empty() && cells.len() >= 10, "{a}: {cells:?}");
        }
    }

    /// The cells named as changed are all that a repair has to look at.
    #[test]
    fn a_local_repair_gives_what_a_full_build_does() {
        let mut rng = Rng::new(21);
        let mut all = scattered(160, 480.0, 8);
        // A ship too, the widest: a quarter of the map is water deep enough for it.
        let classes = [class(3.0, 60), class(5.0, 400), class(3.8, 150), ship()];
        let mut now = Obstacles::new(all.clone());
        let mut t = by_a_lake(|x, y| x < 30 && y < 30);
        t.obstacles = Some(Arc::new(now.clone()));
        let mut grids: Vec<ProfileGrid> = classes.iter().map(|c| ProfileGrid::build(&t, c)).collect();
        assert!(grids[3].passable_count > 200, "{}", grids[3].passable_count);
        let mut changed = 0;
        for round in 0..30 {
            let next = if round % 5 == 4 {
                // One more, and the gone ones out of the index.
                all.push((
                    disc(10_000 + round, rng.range(0.0, 480.0), rng.range(0.0, 480.0), 5.0),
                    300,
                ));
                Obstacles::new(all.clone())
            } else {
                for _ in 0..3 {
                    let k = rng.range_i32(0, all.len() as i32) as usize;
                    all[k].1 /= 3;
                }
                let gone = all.remove(rng.range_i32(0, all.len() as i32) as usize).0.id;
                let hp = |s: &Shape| all.iter().find(|a| a.0.id == s.id).map(|a| a.1);
                let next = now.with_strengths(now.shapes().iter().map(hp));
                assert!(next.shapes().iter().any(|s| s.id == gone));
                next
            };
            // The digest knows the gone from the rest, not how they went.
            assert_eq!(next.digest(), Obstacles::new(all.clone()).digest());
            let rects = now.changed_cells(&next, &classes, &t);
            changed += rects.len();
            t.obstacles = Some(Arc::new(next.clone()));
            for (g, c) in grids.iter_mut().zip(&classes) {
                let m = g.influence_margin();
                for &(x0, y0, x1, y1) in &rects {
                    g.recompute_rect(&t, x0 - m, y0 - m, x1 + m, y1 + m);
                }
                let full = ProfileGrid::build(&t, c);
                assert!(g.passable == full.passable, "round {round}, {}", c.crush);
                assert_eq!(g.passable_count, full.passable_count);
            }
            now = next;
        }
        assert!(changed > 40, "{changed}");
    }

    /// A wreck on land is no more to repair for the ships there are.
    #[test]
    fn a_ship_widens_only_the_rects_by_water() {
        let t = by_a_lake(|x, _| x < 30);
        let (walkers, all) = ([class(5.0, 60)], [class(5.0, 60), ship()]);
        let (none, wrecks) = (Obstacles::new(vec![]), |x: f32| {
            Obstacles::new(vec![(disc(1, x, 240.0, 5.0), 100)])
        });
        let rects = |x: f32, classes: &[MovementProfile]| none.changed_cells(&wrecks(x), classes, &t);
        assert_eq!(rects(400.0, &walkers).len(), 1);
        assert_eq!(rects(400.0, &walkers), rects(400.0, &all));
        assert_ne!(rects(120.0, &walkers), rects(120.0, &all));
        // On the shore, within a ship's reach of the lake.
        assert_ne!(rects(255.0, &walkers), rects(255.0, &all));
    }
}
