//! Solids: units' volumes placed in the world, exact segment tests against
//! them, and [`Solids`], a grid of them answering 3D segment queries.
//!
//! World points are `[x, height, y]`: the nav plane's x, the height and the
//! nav plane's y (the renderer's x, y, z). A [`Solid`] is a [`Shape`] in its
//! unit's frame (x forward, y up, z right), centred at `centre` from the
//! unit's ground point and turned by the unit's orientation (a unit
//! quaternion `[x, y, z, w]` from its frame to the world's, tilt allowed).
//!
//! A segment `from → to` is the points `from + (to - from) t`, `t` in
//! `0..=1`. [`Solid::enter`] gives the least `t` at which the segment is in
//! or on the solid (closed: a tangent hits; a segment starting inside hits
//! at 0; a segment of zero length hits at 0 when its point is inside).
//!
//! The arithmetic follows the sim's float rules: plain `+ - * /`, `sqrt`
//! through `ae_math`, no fused multiply-add, in a fixed order, and no NaN
//! from finite input (degenerate directions are tested as such, not divided
//! by).
//!
//! [`Solids`] finds candidates on the 2D [`Grid`] along the segment's
//! horizontal projection (each solid indexed by a horizontal radius that
//! bounds it however it is turned, [`Solid::bound`]), then tests each
//! exactly. Hits come in `(toi, id, item)` order, never in an order a
//! structure's shape decides; with `first`, only the least. Batches run in
//! fixed chunks ([`CHUNK`](crate::CHUNK)), so the answer is the same for any
//! thread count.

use crate::{Bounds, Grid, Hits, Segment};

/// A volume's shape in its unit's frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shape {
    /// A ball of this radius.
    Sphere(f32),
    /// A box of these half extents.
    Box([f32; 3]),
    /// A cylinder about the frame's up (y): its radius and half height.
    Cylinder { radius: f32, half_height: f32 },
    /// An ellipsoid of these semi-axes. Any semi-axis below
    /// [`MIN_SEMI_AXIS`] makes it empty (never hit).
    Ellipsoid([f32; 3]),
}

/// The least semi-axis of a non-empty [`Shape::Ellipsoid`].
/// (A centimetre: dividing by it keeps every product of coordinates within
/// `spatial:rays`' limits inside f32's range.)
pub const MIN_SEMI_AXIS: f32 = 1e-2;

/// A volume placed in the world.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Solid {
    /// The unit's ground point (world).
    pub ground: [f32; 3],
    /// The unit's orientation, a unit quaternion `[x, y, z, w]` (see
    /// [`unit_quat`]).
    pub rot: [f32; 4],
    /// The shape's centre in the unit's frame, from the ground point.
    pub centre: [f32; 3],
    pub shape: Shape,
}

/// `q` made unit length; identity when it is (nearly) zero, or not finite
/// (a NaN or an infinity in it, or so large its squared length is).
pub fn unit_quat(q: [f32; 4]) -> [f32; 4] {
    let n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if !n2.is_finite() || n2 <= 1e-12 {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let n = ae_math::sqrt(n2);
    [q[0] / n, q[1] / n, q[2] / n, q[3] / n]
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// `v` turned by the unit quaternion `q`: `v + w t + u × t`, `t = 2 u × v`.
pub fn rotate(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let u = [q[0], q[1], q[2]];
    let c = cross(u, v);
    let t = [c[0] * 2.0, c[1] * 2.0, c[2] * 2.0];
    let ut = cross(u, t);
    [
        v[0] + q[3] * t[0] + ut[0],
        v[1] + q[3] * t[1] + ut[1],
        v[2] + q[3] * t[2] + ut[2],
    ]
}

/// `v` turned back by the unit quaternion `q` (its conjugate).
pub fn rotate_back(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    rotate([-q[0], -q[1], -q[2], q[3]], v)
}

impl Shape {
    /// The radius of a ball about the shape's centre that holds it.
    pub fn reach(&self) -> f32 {
        match *self {
            Shape::Sphere(r) => r.abs(),
            Shape::Box(h) => ae_math::sqrt(dot(h, h)),
            Shape::Cylinder { radius, half_height } => ae_math::sqrt(radius * radius + half_height * half_height),
            Shape::Ellipsoid(h) => h[0].abs().max(h[1].abs()).max(h[2].abs()),
        }
    }

    /// Where the line `o + t d` (the shape's frame, about its centre) is in
    /// the shape: `(enter, exit)`, possibly infinite, or `None`.
    pub fn span(&self, o: [f32; 3], d: [f32; 3]) -> Option<(f32, f32)> {
        match *self {
            Shape::Sphere(r) => {
                let a = dot(d, d);
                let c = dot(o, o) - r * r;
                let od = cross(o, d);
                quadric(a, dot(o, d), c, || a * (r * r) - dot(od, od))
            }
            Shape::Ellipsoid(h) => {
                if !(h[0] >= MIN_SEMI_AXIS && h[1] >= MIN_SEMI_AXIS && h[2] >= MIN_SEMI_AXIS) {
                    return None;
                }
                let o = [o[0] / h[0], o[1] / h[1], o[2] / h[2]];
                let d = [d[0] / h[0], d[1] / h[1], d[2] / h[2]];
                let a = dot(d, d);
                let od = cross(o, d);
                quadric(a, dot(o, d), dot(o, o) - 1.0, || a - dot(od, od))
            }
            Shape::Box(h) => slabs(o, d, h, [true; 3]),
            Shape::Cylinder { radius, half_height } => {
                let a = d[0] * d[0] + d[2] * d[2];
                let od = o[2] * d[0] - o[0] * d[2];
                let side = quadric(
                    a,
                    o[0] * d[0] + o[2] * d[2],
                    o[0] * o[0] + o[2] * o[2] - radius * radius,
                    || a * (radius * radius) - od * od,
                )?;
                let caps = slabs(o, d, [0.0, half_height, 0.0], [false, true, false])?;
                let (enter, exit) = (side.0.max(caps.0), side.1.min(caps.1));
                (enter <= exit).then_some((enter, exit))
            }
        }
    }
}

/// The roots of `a t² + 2 b t + c` where it is `<= 0` (`a >= 0`): the
/// whole line when `a` is 0 and `c <= 0` (a line along a cylinder's axis
/// inside it, or a point inside), nothing when `a` is 0 otherwise.
///
/// For the line `o + t d` against a ball of radius `r` about the origin,
/// `a = |d|²`, `b = o·d`, `c = |o|² - r²`, and `far` gives the
/// discriminant `b² - a c` as `a r² - |o × d|²` (the same value). From
/// outside (`c > 0`) that form is used: `b²` and `a c` are both about
/// `|o|² |d|²` and cancel when `o` is long, so `b² - a c` would lose
/// about 1e-7 `|o|²` of `r²` (a ray from 3 km could miss a 1 m ball through
/// its middle); `|o × d|` is `|d|` times the line's distance from the
/// centre, good to about 1e-7 `|o|`. From inside (`c <= 0`), `b² - a c` is
/// a sum of non-negative terms: no cancellation, and never below 0 (the
/// start always hits). The near root takes the form that does not cancel.
fn quadric(a: f32, b: f32, c: f32, far: impl FnOnce() -> f32) -> Option<(f32, f32)> {
    if a == 0.0 {
        return (c <= 0.0).then_some((f32::NEG_INFINITY, f32::INFINITY));
    }
    let disc = if c > 0.0 { far() } else { b * b - a * c };
    // (A NaN, from products past f32's range or from a NaN `c`, is a miss
    // too: never into `sqrt`.)
    if disc.is_nan() || disc < 0.0 {
        return None;
    }
    let s = ae_math::sqrt(disc);
    // q = -(b + sign(b) s): never 0 unless b and the discriminant both
    // are, and then c is too (both roots 0).
    let q = if b > 0.0 { -b - s } else { -b + s };
    if q == 0.0 {
        return Some((0.0, 0.0));
    }
    let (r1, r2) = (q / a, c / q);
    Some((r1.min(r2), r1.max(r2)))
}

/// The line `o + t d` against `|p[k]| <= half[k]` on the axes `on`.
fn slabs(o: [f32; 3], d: [f32; 3], half: [f32; 3], on: [bool; 3]) -> Option<(f32, f32)> {
    let (mut enter, mut exit) = (f32::NEG_INFINITY, f32::INFINITY);
    for k in (0..3).filter(|&k| on[k]) {
        if d[k] == 0.0 {
            if o[k].is_nan() || o[k].abs() > half[k] {
                return None;
            }
            continue;
        }
        let (a, b) = ((-half[k] - o[k]) / d[k], (half[k] - o[k]) / d[k]);
        enter = enter.max(a.min(b));
        exit = exit.min(a.max(b));
    }
    (enter <= exit).then_some((enter, exit))
}

impl Solid {
    /// The solid with its shape `by` metres larger all round (a box's and a
    /// cylinder's corners stay corners).
    pub fn grown(&self, by: f32) -> Solid {
        let shape = match self.shape {
            Shape::Sphere(r) => Shape::Sphere(r.abs() + by),
            Shape::Box(h) => Shape::Box(h.map(|c| c + by)),
            Shape::Cylinder { radius, half_height } => Shape::Cylinder {
                radius: radius + by,
                half_height: half_height + by,
            },
            Shape::Ellipsoid(h) => Shape::Ellipsoid(h.map(|c| c + by)),
        };
        Solid { shape, ..*self }
    }

    /// The least `t` in `0..=1` at which the segment `from → to` is in or
    /// on the solid, if any.
    pub fn enter(&self, from: [f32; 3], to: [f32; 3]) -> Option<f32> {
        let o = sub(rotate_back(self.rot, sub(from, self.ground)), self.centre);
        let d = rotate_back(self.rot, sub(to, from));
        let (enter, exit) = self.shape.span(o, d)?;
        if exit < 0.0 || enter > 1.0 {
            return None;
        }
        // +0 for a start inside (never a -0 a min or max may leave).
        Some(if enter > 0.0 { enter } else { 0.0 })
    }

    /// The `t` at which the segment `from → to`, as long as it takes, leaves
    /// the solid for good (`None`: it misses it).
    pub fn leave(&self, from: [f32; 3], to: [f32; 3]) -> Option<f32> {
        let o = sub(rotate_back(self.rot, sub(from, self.ground)), self.centre);
        let d = rotate_back(self.rot, sub(to, from));
        self.shape.span(o, d).map(|s| s.1)
    }

    /// A horizontal radius about the ground point that holds the solid
    /// however it is turned: the centre's distance plus the shape's reach,
    /// padded a little (1e-4 of it and a millimetre) for the rounding of
    /// this sum. (Rounding that grows with a segment's length and
    /// coordinates is padded per query: [`Solids::segment_one`].)
    pub fn bound(&self) -> f32 {
        let r = ae_math::sqrt(dot(self.centre, self.centre)) + self.shape.reach();
        r + r * 1e-4 + 1e-3
    }
}

/// A 3D segment query: `from → to` (world points), never hitting the solid
/// whose id is `skip`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Segment3 {
    pub from: [f32; 3],
    pub to: [f32; 3],
    pub skip: Option<u64>,
}

/// Solids on a uniform grid, rebuilt each tick; item `i` is the `i`-th
/// solid given to [`Solids::rebuild`], with its id (the caller's tie
/// breaker and skip key: an entity).
#[derive(Clone, Debug)]
pub struct Solids {
    grid: Grid,
    solids: Vec<Solid>,
    ids: Vec<u64>,
    x: Vec<f32>,
    y: Vec<f32>,
    bound: Vec<f32>,
}

impl Solids {
    /// No solids, on a grid covering `bounds` (the nav plane) with cells of
    /// `cell` units.
    pub fn new(bounds: Bounds, cell: f32) -> Self {
        Self {
            grid: Grid::new(bounds, cell),
            solids: Vec::new(),
            ids: Vec::new(),
            x: Vec::new(),
            y: Vec::new(),
            bound: Vec::new(),
        }
    }

    /// Replace the solids, with an id each. Reuses allocations.
    pub fn rebuild(&mut self, solids: &[Solid], ids: &[u64]) {
        assert_eq!(solids.len(), ids.len());
        self.solids.clear();
        self.solids.extend_from_slice(solids);
        self.ids.clear();
        self.ids.extend_from_slice(ids);
        self.x.clear();
        self.y.clear();
        self.bound.clear();
        for s in solids {
            self.x.push(s.ground[0]);
            self.y.push(s.ground[2]);
            self.bound.push(s.bound());
        }
        self.grid.rebuild(&self.x, &self.y, &self.bound);
    }

    pub fn len(&self) -> usize {
        self.solids.len()
    }
    pub fn is_empty(&self) -> bool {
        self.solids.is_empty()
    }
    pub fn solid(&self, item: u32) -> &Solid {
        &self.solids[item as usize]
    }
    pub fn id(&self, item: u32) -> u64 {
        self.ids[item as usize]
    }

    /// One segment on the calling thread (no thread pool): replaces `hits`
    /// with `(toi, item)` of every solid it meets, ascending by (toi, id,
    /// item); with `first`, only the least. The same hits as
    /// [`Self::segments`], and the same as [`Solid::enter`] on every solid
    /// (the candidates and the early stop drop none it would hit).
    pub fn segment_one(&self, q: &Segment3, first: bool, hits: &mut Vec<(f32, u32)>) {
        self.segment_one_where(q, first, |_| true, hits);
    }

    /// [`Self::segment_one`] over the solids `keep` takes (by item) only:
    /// the others are passed through as `skip` is, so the first hit is the
    /// first kept solid's (the same as [`Solid::enter`] on every kept one).
    pub fn segment_one_where(&self, q: &Segment3, first: bool, keep: impl Fn(u32) -> bool, hits: &mut Vec<(f32, u32)>) {
        self.walk(
            q,
            0.0,
            first,
            keep,
            |i| self.solids[i as usize].enter(q.from, q.to),
            hits,
        );
    }

    /// [`Self::segment_one_where`] for a point that takes a while from `from`
    /// to `to` among solids that move meanwhile, each in a straight line to
    /// where it is now: `moved(item)` is how far it has come (world axes, at
    /// most `most` across the nav plane). The toi is the share of that while,
    /// so the point met is `from + (to - from) toi`. (In a solid's own frame
    /// the point sets out from `from + moved`.) Each solid counts as `grown`
    /// metres larger all round.
    #[allow(clippy::too_many_arguments)]
    pub fn segment_moving_where(
        &self,
        q: &Segment3,
        moved: impl Fn(u32) -> [f32; 3],
        most: f32,
        grown: f32,
        first: bool,
        keep: impl Fn(u32) -> bool,
        hits: &mut Vec<(f32, u32)>,
    ) {
        let enter = |i: u32| {
            let m = moved(i);
            let from = [q.from[0] + m[0], q.from[1] + m[1], q.from[2] + m[2]];
            let solid = &self.solids[i as usize];
            match grown > 0.0 {
                true => solid.grown(grown).enter(from, q.to),
                false => solid.enter(from, q.to),
            }
        };
        // A corner comes out by the diagonal of three axes.
        self.walk(q, most + grown * 1.7321, first, keep, enter, hits);
    }

    /// The solids near `q` (their discs `more` wider) that `keep` takes, met
    /// as `enter` says.
    fn walk(
        &self,
        q: &Segment3,
        more: f32,
        first: bool,
        keep: impl Fn(u32) -> bool,
        enter: impl Fn(u32) -> Option<f32>,
        hits: &mut Vec<(f32, u32)>,
    ) {
        hits.clear();
        let flat = Segment {
            x0: q.from[0],
            y0: q.from[2],
            x1: q.to[0],
            y1: q.to[2],
            // A point `more` off the segment's is in a disc `more` wider.
            pad: range_pad(q, self.grid.max_radius) + more * 1.0001,
        };
        let mut candidates = Vec::new();
        self.grid.sweep_candidates(&flat, &mut candidates);
        // By entry into the (padded) bounding discs: a solid lies inside
        // its disc's upright cylinder, at least the pad in from its rim, so
        // the segment cannot meet it before the disc, even as rounded.
        candidates.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut best: Option<(f32, u64, u32)> = None;
        for (flat_t, i) in candidates {
            if let Some((t, _, _)) = best
                && first
                && flat_t > t
            {
                break;
            }
            if q.skip == Some(self.ids[i as usize]) || !keep(i) {
                continue;
            }
            let Some(t) = enter(i) else {
                continue;
            };
            let key = (t, self.ids[i as usize], i);
            if first {
                if best.is_none_or(|b| order(key, b).is_lt()) {
                    best = Some(key);
                }
            } else {
                hits.push((t, i));
            }
        }
        match best {
            Some((t, _, i)) => hits.push((t, i)),
            None => hits
                .sort_unstable_by(|a, b| order((a.0, self.ids[a.1 as usize], a.1), (b.0, self.ids[b.1 as usize], b.1))),
        }
    }

    /// Every segment's hits, in query order: `values` holds the tois,
    /// `items` the solids, ascending by (toi, id, item) per segment; with
    /// `first`, at most one each.
    pub fn segments(&self, queries: &[Segment3], first: bool, out: &mut Hits) {
        self.segments_where(queries, first, |_, _| true, out);
    }

    /// [`Self::segments`] with a filter per query: query `q` meets only the
    /// solids `keep(q, item)` takes ([`Self::segment_one_where`]).
    pub fn segments_where(
        &self,
        queries: &[Segment3],
        first: bool,
        keep: impl Fn(usize, u32) -> bool + Sync,
        out: &mut Hits,
    ) {
        self.grid
            .batch("spatial.segments", queries.len(), out, true, |q, items, values| {
                let mut hits = Vec::new();
                self.segment_one_where(&queries[q], first, |i| keep(q, i), &mut hits);
                for (t, i) in hits {
                    items.push(i);
                    values.push(t);
                }
            });
    }
}

/// The pad [`Solids::segment_one`] adds to every bounding disc: `2^-18`
/// (about 3.8e-6) of the segment's largest coordinate, its length (an
/// upper bound, `|dx| + |dy| + |dz|`) and the largest bound, together.
///
/// Rounding moves [`Solid::enter`]'s answer by about 1e-7 of the distance
/// from the segment's start to the solid (plus its length), and the 2D
/// disc test's by about as much: neither cancels (see `quadric` and the
/// grid's entry time), so each is within about 1e-6 of those lengths with
/// room to spare. A solid's horizontal extent is at least this pad inside
/// its padded disc, so a solid the segment meets (as `enter` rounds it) is
/// a candidate, and the disc's computed entry is never after the solid's:
/// the first-hit walk may stop at the first disc entered after the best
/// hit so far. (At 20 km, 2^-18 of the sum is about 0.2 m: a few more
/// candidates, never fewer hits.)
fn range_pad(q: &Segment3, max_bound: f32) -> f32 {
    let (mut big, mut len) = (0.0f32, 0.0f32);
    for k in 0..3 {
        big = big.max(q.from[k].abs()).max(q.to[k].abs());
        len += (q.to[k] - q.from[k]).abs();
    }
    (big + len + max_bound) * (1.0 / 262_144.0)
}

/// `(toi, id, item)` ascending.
fn order(a: (f32, u64, u32), b: (f32, u64, u32)) -> std::cmp::Ordering {
    a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2))
}
