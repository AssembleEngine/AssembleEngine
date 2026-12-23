//! Line moves: where a group's units stand along a drawn line, and which
//! unit takes which place. The sim lays out every line order with these
//! (the game's `issue`), and the client module draws the same places while
//! the line is drawn. Plain arithmetic through `ae_sdk::math`, so the sim's
//! float rules hold; ties break by index, so the result follows from the
//! inputs alone.
//!
//! * [`slots`]: `n` places evenly by arc length along the line, ends
//!   included, when it is long enough for them at [`spacing`]; otherwise rows
//!   as long as the line allows, each further row a spacing behind the one
//!   before, on the side the group comes from.
//! * [`assign`]: the unit for each place. Up to [`OPTIMAL`] units, the
//!   assignment with the least sum of distances (the Hungarian method),
//!   whose straight ways never cross (two that crossed would be longer
//!   than the two swapped). More: places in order along the line, units in
//!   the order their rays from the group's focal point meet it (where the
//!   lines from the group's ends to the line's ends meet: the ways of a
//!   group spread or narrow as from it), then any two near in that order
//!   swapped while that shortens their sum ([`SWAP_WINDOW`],
//!   [`SWAP_PASSES`]), and up to [`UNCROSS`] units any two whose ways
//!   still cross.
//! * [`route`]: a single unit's line as waypoints.

use crate::alloc::vec::Vec;
use ae_sdk::math::sqrt;

/// The most points of a line an order carries.
pub const MAX_POINTS: usize = 64;
/// Up to this many units, the assignment is the best one (O(n³)).
pub const OPTIMAL: usize = 48;
/// Up to this many units, every two whose ways cross are swapped at the end
/// (O(n²) the first pass), in at most [`UNCROSS_PASSES`] passes.
pub const UNCROSS: usize = 1024;
pub const UNCROSS_PASSES: usize = 8;
/// Neighbours in order along the line each unit is compared with, and the
/// most passes over all of them, when there are more than [`OPTIMAL`].
pub const SWAP_WINDOW: usize = 8;
pub const SWAP_PASSES: usize = 4;

type P = [f32; 2];

fn sub(a: P, b: P) -> P {
    [a[0] - b[0], a[1] - b[1]]
}

fn dot(a: P, b: P) -> f32 {
    a[0] * b[0] + a[1] * b[1]
}

fn far2(a: P, b: P) -> f32 {
    let d = sub(a, b);
    dot(d, d)
}

/// The distance between places for bodies up to `radius` metres (nav's
/// formation spacing), at least 2 m.
pub fn spacing(radius: f32) -> f32 {
    (2.35 * radius).max(2.0)
}

/// A polyline by arc length.
struct Line<'a> {
    points: &'a [P],
    /// Arc length at each point.
    arc: Vec<f32>,
}

impl<'a> Line<'a> {
    fn new(points: &'a [P]) -> Self {
        let mut arc = Vec::with_capacity(points.len());
        let mut total = 0.0;
        for k in 0..points.len() {
            if k > 0 {
                total += sqrt(far2(points[k], points[k - 1]));
            }
            arc.push(total);
        }
        Self { points, arc }
    }

    fn length(&self) -> f32 {
        self.arc.last().copied().unwrap_or(0.0)
    }

    /// The point at arc length `t` and the unit tangent there.
    fn at(&self, t: f32) -> (P, P) {
        let n = self.points.len();
        if n < 2 {
            return (self.points.first().copied().unwrap_or([0.0; 2]), [1.0, 0.0]);
        }
        let k = self.arc.partition_point(|&a| a <= t).clamp(1, n - 1);
        let (a, b) = (self.points[k - 1], self.points[k]);
        let seg = self.arc[k] - self.arc[k - 1];
        let f = if seg > 0.0 { ((t - self.arc[k - 1]) / seg).clamp(0.0, 1.0) } else { 0.0 };
        let d = sub(b, a);
        let len = sqrt(dot(d, d));
        let tangent = if len > 0.0 { [d[0] / len, d[1] / len] } else { [1.0, 0.0] };
        ([a[0] + d[0] * f, a[1] + d[1] * f], tangent)
    }
}

/// The line's length, metres.
pub fn length(path: &[P]) -> f32 {
    Line::new(path).length()
}

/// The direction of `path` from its first point to its last, of length 1
/// (x when they meet).
pub fn chord(path: &[P]) -> P {
    let (Some(&a), Some(&b)) = (path.first(), path.last()) else {
        return [1.0, 0.0];
    };
    let d = sub(b, a);
    let len = sqrt(dot(d, d));
    if len > 0.0 { [d[0] / len, d[1] / len] } else { [1.0, 0.0] }
}

/// `n` places along `path`, `spacing` apart at the least; rows that do not
/// fit on the line stand behind it, toward `toward` (where the group is).
/// In rows, each in order along the line.
pub fn slots(path: &[P], n: usize, spacing: f32, toward: P) -> Vec<P> {
    let line = Line::new(path);
    let length = line.length();
    let mut out = Vec::with_capacity(n);
    if n == 0 || path.is_empty() {
        return out;
    }
    let per = ((length / spacing) as usize + 1).clamp(1, n);
    let rows = n.div_ceil(per);
    // Behind is the side of the chord's normal the group is on.
    let c = chord(path);
    let normal = [-c[1], c[0]];
    let (middle, _) = line.at(length * 0.5);
    let side = if dot(normal, sub(toward, middle)) < 0.0 { -1.0 } else { 1.0 };
    for row in 0..rows {
        let m = if row + 1 < rows { per } else { n - per * (rows - 1) };
        for k in 0..m {
            let t = match (per, m == per) {
                (1, _) => length * 0.5,
                (_, true) => length * k as f32 / (per - 1) as f32,
                // A short last row spreads along the whole line.
                (_, false) => length * (k as f32 + 0.5) / m as f32,
            };
            let (p, tangent) = line.at(t);
            let mut back = [-tangent[1], tangent[0]];
            if dot(back, normal) * side < 0.0 {
                back = [-back[0], -back[1]];
            }
            let r = row as f32 * spacing;
            out.push([p[0] + back[0] * r, p[1] + back[1] * r]);
        }
    }
    out
}

/// Fixed point of the search below: whole steps of 1/512 m for places (1e6 m
/// fits an `i32`), of 1/4096 m for the distances of [`hungarian`]. The sim's
/// guest checks every float operation for a NaN, so the inner loops are in
/// integers; and exact ones, so a swap that shortens a sum always does.
const STEP: f32 = 512.0;
const FINE: f32 = 4096.0;

type F = [i32; 2];

fn fixed(p: P) -> F {
    [(p[0] * STEP) as i32, (p[1] * STEP) as i32]
}

/// The distance between `a` and `b` in steps.
fn steps(a: F, b: F) -> i64 {
    let (dx, dy) = ((a[0] as i64) - (b[0] as i64), (a[1] as i64) - (b[1] as i64));
    sqrt((dx * dx + dy * dy) as f32) as i64
}

/// `0..keys.len()` in ascending order of `keys` (as `total_cmp` has them),
/// then of the index.
fn ascending(keys: impl Iterator<Item = f32>) -> Vec<usize> {
    let mut v: Vec<u64> = keys
        .enumerate()
        .map(|(i, k)| {
            let b = k.to_bits();
            // Negative ones (greater bits, smaller values) below the others.
            let b = if b >> 31 == 1 { !b } else { b | 1 << 31 };
            (b as u64) << 32 | i as u64
        })
        .collect();
    v.sort_unstable();
    v.into_iter().map(|k| k as u32 as usize).collect()
}

/// The place of each unit: `starts[i]` takes `slots[assign(..)[i]]`.
/// `along`: the line's direction ([`chord`]), by which units and places
/// are ordered when there are more than [`OPTIMAL`]. As many starts as
/// slots.
pub fn assign(starts: &[P], slots: &[P], along: P) -> Vec<usize> {
    let n = starts.len().min(slots.len());
    let cost = |u: usize, s: usize| (sqrt(far2(starts[u], slots[s])) * FINE) as i64;
    if n <= OPTIMAL {
        return hungarian(n, cost);
    }
    let across = [-along[1], along[0]];
    // `order[k]` is the place of `units[k]`.
    let mut order = ascending(slots[..n].iter().map(|&p| dot(p, along)));
    let units = ascending(fan(&starts[..n], &slots[..n], along, across).into_iter());
    // From here `from[k]` → `to[k]` is the way of `units[k]`.
    let from: Vec<F> = units.iter().map(|&u| fixed(starts[u])).collect();
    let mut to: Vec<F> = order.iter().map(|&s| fixed(slots[s])).collect();
    let mut far: Vec<i64> = from.iter().zip(&to).map(|(&a, &b)| steps(a, b)).collect();
    // A pass goes again only through the pairs with a way the last one
    // changed.
    let mut changed = alloc::vec![true; n];
    for _ in 0..SWAP_PASSES {
        let mut next = alloc::vec![false; n];
        let mut swapped = false;
        for a in 0..n {
            for b in a + 1..n.min(a + 1 + SWAP_WINDOW) {
                if !(changed[a] || changed[b] || next[a] || next[b]) {
                    continue;
                }
                let sum = far[a] + far[b];
                let ab = steps(from[a], to[b]);
                if ab >= sum {
                    continue;
                }
                let ba = steps(from[b], to[a]);
                if ab + ba < sum {
                    order.swap(a, b);
                    to.swap(a, b);
                    (far[a], far[b]) = (ab, ba);
                    (next[a], next[b], swapped) = (true, true, true);
                }
            }
        }
        changed = next;
        if !swapped {
            break;
        }
    }
    if n <= UNCROSS {
        uncross(&from, &mut to, &mut order);
    }
    let mut out = alloc::vec![0; n];
    for k in 0..n {
        out[units[k]] = order[k];
    }
    out
}

/// Any two ways `from[k]` → `to[k]` that cross swap ends (`order` with
/// them); each swap shortens the sum, so it ends. Every pair once, then
/// those with a way the last pass changed.
fn uncross(from: &[F], to: &mut [F], order: &mut [usize]) {
    let n = from.len();
    // Each way's extent across the group's: a narrow band when they go much
    // the same way, and two apart there do not cross.
    let sum = |ps: &[F]| {
        let f = |m: [i64; 2], p: &F| [m[0] + p[0] as i64, m[1] + p[1] as i64];
        ps.iter().fold([0i64; 2], f)
    };
    let (a, b) = (sum(from), sum(to));
    let way = [(b[0] - a[0]) as f32, (b[1] - a[1]) as f32];
    let len = sqrt(dot(way, way));
    // In 1/1024: sums of two `i32`s by it stay in an `i64`.
    let across = match len > 0.0 {
        true => [(-way[1] / len * 1024.0) as i64, (way[0] / len * 1024.0) as i64],
        false => [1024, 0],
    };
    let side = |p: F| ((p[0] as i64 * across[0] + p[1] as i64 * across[1]) >> 10) as i32;
    let starts: Vec<i32> = from.iter().map(|&p| side(p)).collect();
    let mut ends: Vec<i32> = to.iter().map(|&p| side(p)).collect();
    // (A step more either way for the rounding.)
    let extent = |a: i32, b: i32| (a.min(b) - 1, a.max(b) + 1);
    let mut span: Vec<(i32, i32)> = starts.iter().zip(&ends).map(|(&a, &b)| extent(a, b)).collect();
    let mut again: Vec<usize> = (0..n).collect();
    let mut found = Vec::new();
    for pass in 0..UNCROSS_PASSES {
        let mut changed = alloc::vec![false; n];
        for &a in &again {
            let first = if pass == 0 { a + 1 } else { 0 };
            // Those beside `a` as it is now (what a swap brings beside it is
            // the next pass's).
            let (lo, hi) = span[a];
            found.clear();
            let near = span[first..].iter().enumerate().filter(|(_, s)| s.1 >= lo && s.0 <= hi);
            found.extend(near.map(|(k, _)| first + k));
            for &b in &found {
                if a == b || !cross(from[a], to[a], from[b], to[b]) {
                    continue;
                }
                to.swap(a, b);
                order.swap(a, b);
                ends.swap(a, b);
                (span[a], span[b]) = (extent(starts[a], ends[a]), extent(starts[b], ends[b]));
                (changed[a], changed[b]) = (true, true);
            }
        }
        again = (0..n).filter(|&k| changed[k]).collect();
        if again.is_empty() {
            break;
        }
    }
}

/// Whether the straight ways `a`→`b` and `c`→`d` cross (not merely touch).
fn cross(a: F, b: F, c: F, d: F) -> bool {
    let side = |p: F, q: F, r: F| {
        let v = |i: usize, s: F| s[i] as i64 - p[i] as i64;
        (v(0, q) * v(1, r) - v(1, q) * v(0, r)).signum()
    };
    side(c, d, a) * side(c, d, b) < 0 && side(a, b, c) * side(a, b, d) < 0
}

/// Where along the line (in `along`) each start's way meets it, as seen
/// from the group's focal point: the point the lines from the group's two
/// ends (along the line) to the line's two ends meet at. Starts are taken at
/// their own depth (`across`), so a unit further back fans out less. With
/// the group as wide as the line, or the line through the group, it is
/// where each start is along the line.
fn fan(starts: &[P], slots: &[P], along: P, across: P) -> Vec<f32> {
    let n = starts.len() as f32;
    let a = |p: P| dot(p, along);
    let b = |p: P| dot(p, across);
    let fold = |ps: &[P], f: &dyn Fn(P) -> f32| {
        ps.iter().fold((f32::MAX, f32::MIN, 0.0f32), |(lo, hi, sum), &p| {
            let v = f(p);
            (lo.min(v), hi.max(v), sum + v / n)
        })
    };
    let (g_lo, g_hi, _) = fold(starts, &a);
    let (_, _, g_b) = fold(starts, &b);
    let (l_lo, l_hi, _) = fold(slots, &a);
    let (_, _, l_b) = fold(slots, &b);
    let (w, l, depth) = (g_hi - g_lo, l_hi - l_lo, l_b - g_b);
    let flat = || starts.iter().map(|&p| a(p)).collect();
    // The focal point at `k` of the way from the group's line to the
    // place's (0 at the group, 1 at the line).
    if (w - l).abs() < 1e-3 || depth.abs() < 1e-3 {
        return flat();
    }
    let k = w / (w - l);
    let (fa, fb) = (g_lo + (l_lo - g_lo) * k, g_b + depth * k);
    let mut out = Vec::with_capacity(starts.len());
    for &p in starts {
        let (pa, pb) = (a(p), b(p));
        // A start level with the focal point (a deep group): by its place.
        if (pb - fb).abs() < 1e-3 || (pb - fb) * (l_b - fb) <= 0.0 {
            return flat();
        }
        out.push(fa + (pa - fa) * (l_b - fb) / (pb - fb));
    }
    out
}

/// The assignment of `n` rows to `n` columns of least total `cost` (the
/// Hungarian method with potentials, O(n³)): column of each row. Rows that can have their nearest column (after each
/// column's least is taken off) start with it; each other one takes the
/// shortest augmenting path.
fn hungarian(n: usize, cost: impl Fn(usize, usize) -> i64) -> Vec<usize> {
    const NONE: usize = usize::MAX;
    let table: Vec<i64> = (0..n * n).map(|k| cost(k / n, k % n)).collect();
    let row = |i: usize| &table[i * n..(i + 1) * n];
    // The potentials: `u[i] + v[j]` is at most the cost of (i, j), and equal
    // to it for a matched pair.
    let mut v = alloc::vec![i64::MAX; n];
    for i in 0..n {
        for (v, &c) in v.iter_mut().zip(row(i)) {
            *v = c.min(*v);
        }
    }
    let mut u = alloc::vec![0i64; n];
    let (mut of_row, mut of_col) = (alloc::vec![NONE; n], alloc::vec![NONE; n]);
    for i in 0..n {
        let (mut least, mut at) = (i64::MAX, 0);
        for (j, (&c, &v)) in row(i).iter().zip(&v).enumerate() {
            if c - v < least {
                (least, at) = (c - v, j);
            }
        }
        u[i] = least;
        if of_col[at] == NONE {
            (of_col[at], of_row[i]) = (i, at);
        }
    }
    let mut dist = alloc::vec![0i64; n];
    let mut way = alloc::vec![0usize; n];
    for start in 0..n {
        if of_row[start] != NONE {
            continue;
        }
        dist.fill(i64::MAX);
        // Columns not reached yet, and those reached, in order.
        let mut open: Vec<usize> = (0..n).collect();
        let mut done: Vec<usize> = Vec::with_capacity(n);
        let (mut i, mut so_far) = (start, 0i64);
        let end = loop {
            let (costs, base) = (row(i), so_far - u[i]);
            let (mut least, mut at) = (i64::MAX, 0);
            for (k, &j) in open.iter().enumerate() {
                let d = base + costs[j] - v[j];
                if d < dist[j] {
                    (dist[j], way[j]) = (d, i);
                }
                if dist[j] < least {
                    (least, at) = (dist[j], k);
                }
            }
            so_far = least;
            let j = open.swap_remove(at);
            if of_col[j] == NONE {
                break j;
            }
            done.push(j);
            i = of_col[j];
        };
        u[start] += so_far;
        for &j in &done {
            u[of_col[j]] += so_far - dist[j];
            v[j] -= so_far - dist[j];
        }
        // Along the path back, each row takes the column it reached.
        let mut j = end;
        loop {
            let i = way[j];
            of_col[j] = i;
            j = core::mem::replace(&mut of_row[i], j);
            if i == start {
                break;
            }
        }
    }
    of_row
}

/// A single unit's line as waypoints: points along it at least `step`
/// apart by arc length, the last its end, at most `max` (the last kept).
pub fn route(path: &[P], step: f32, max: usize) -> Vec<P> {
    let line = Line::new(path);
    let mut out: Vec<P> = Vec::new();
    let mut last = f32::NEG_INFINITY;
    for k in 1..path.len() {
        if line.arc[k] - last >= step || k + 1 == path.len() {
            out.push(path[k]);
            last = line.arc[k];
        }
    }
    if out.is_empty() {
        out.extend(path.first());
    }
    // Too many: every other one, the end kept, until they fit.
    while out.len() > max.max(1) {
        let end = *out.last().unwrap();
        let mut thinned: Vec<P> = out.iter().copied().skip(1).step_by(2).collect();
        if thinned.last() != Some(&end) {
            thinned.push(end);
        }
        out = thinned;
    }
    out
}
