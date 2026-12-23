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
//!   group spread or narrow as from it), the best assignment within each
//!   run of [`CHUNK`] in those orders, then any two near in that order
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
/// More units than [`OPTIMAL`] are matched in runs of this many in order
/// along the line, each the best for itself.
pub const CHUNK: usize = 32;
/// Up to this many units, every two whose ways cross are swapped at the end
/// (O(n²) a pass).
pub const UNCROSS: usize = 1024;
/// Neighbours in order along the line each unit is compared with, and the
/// most passes over all of them, when there are more than [`OPTIMAL`].
pub const SWAP_WINDOW: usize = 16;
pub const SWAP_PASSES: usize = 8;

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

/// The place of each unit: `starts[i]` takes `slots[assign(..)[i]]`.
/// `along`: the line's direction ([`chord`]), by which units and places
/// are ordered when there are more than [`OPTIMAL`]. As many starts as
/// slots.
pub fn assign(starts: &[P], slots: &[P], along: P) -> Vec<usize> {
    let n = starts.len().min(slots.len());
    let cost = |u: usize, s: usize| sqrt(far2(starts[u], slots[s]));
    if n <= OPTIMAL {
        return hungarian(n, cost);
    }
    let across = [-along[1], along[0]];
    let key = |p: P| dot(p, along);
    let mut places: Vec<usize> = (0..n).collect();
    places.sort_by(|&a, &b| key(slots[a]).total_cmp(&key(slots[b])).then(a.cmp(&b)));
    let order = fan(&starts[..n], &slots[..n], along, across);
    let mut units: Vec<usize> = (0..n).collect();
    units.sort_by(|&a, &b| order[a].total_cmp(&order[b]).then(a.cmp(&b)));
    // `places[k]` is the place of `units[k]`: the best within each run of
    // [`CHUNK`] (rows of the line interleave in this order), then swaps
    // across the runs' borders.
    for start in (0..n).step_by(CHUNK) {
        let end = (start + CHUNK).min(n);
        let best = hungarian(end - start, |i, j| cost(units[start + i], places[start + j]));
        let run: Vec<usize> = best.iter().map(|&j| places[start + j]).collect();
        places[start..end].copy_from_slice(&run);
    }
    for _ in 0..SWAP_PASSES {
        let mut swapped = false;
        for a in 0..n {
            for b in a + 1..n.min(a + 1 + SWAP_WINDOW) {
                let (ua, ub, sa, sb) = (units[a], units[b], places[a], places[b]);
                if cost(ua, sb) + cost(ub, sa) < cost(ua, sa) + cost(ub, sb) {
                    places.swap(a, b);
                    swapped = true;
                }
            }
        }
        if !swapped {
            break;
        }
    }
    // Up to [`UNCROSS`] units, any two whose ways still cross swap places
    // (each swap shortens the sum, so it ends).
    if n <= UNCROSS {
        for _ in 0..SWAP_PASSES {
            let mut swapped = false;
            for a in 0..n {
                for b in a + 1..n {
                    let (ua, ub) = (units[a], units[b]);
                    if cross(starts[ua], slots[places[a]], starts[ub], slots[places[b]]) {
                        places.swap(a, b);
                        swapped = true;
                    }
                }
            }
            if !swapped {
                break;
            }
        }
    }
    let mut out = alloc::vec![0; n];
    for k in 0..n {
        out[units[k]] = places[k];
    }
    out
}

/// Whether the straight ways `a`→`b` and `c`→`d` cross (not merely touch).
fn cross(a: P, b: P, c: P, d: P) -> bool {
    let side = |p: P, q: P, r: P| (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
    let (d1, d2) = (side(c, d, a), side(c, d, b));
    let (d3, d4) = (side(a, b, c), side(a, b, d));
    d1 * d2 < 0.0 && d3 * d4 < 0.0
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
/// Hungarian method with potentials, O(n³)): column of each row.
fn hungarian(n: usize, cost: impl Fn(usize, usize) -> f32) -> Vec<usize> {
    const INF: f32 = f32::INFINITY;
    let (mut u, mut v) = (alloc::vec![0.0f32; n + 1], alloc::vec![0.0f32; n + 1]);
    // `row[j]`: the row (from 1) column `j` (from 1) has; 0 none.
    let (mut row, mut way) = (alloc::vec![0usize; n + 1], alloc::vec![0usize; n + 1]);
    for i in 1..=n {
        row[0] = i;
        let mut j0 = 0;
        let mut least = alloc::vec![INF; n + 1];
        let mut used = alloc::vec![false; n + 1];
        loop {
            used[j0] = true;
            let i0 = row[j0];
            let (mut delta, mut j1) = (INF, 0);
            for j in 1..=n {
                if used[j] {
                    continue;
                }
                let cur = cost(i0 - 1, j - 1) - u[i0] - v[j];
                if cur < least[j] {
                    least[j] = cur;
                    way[j] = j0;
                }
                if least[j] < delta {
                    delta = least[j];
                    j1 = j;
                }
            }
            for j in 0..=n {
                if used[j] {
                    u[row[j]] += delta;
                    v[j] -= delta;
                } else {
                    least[j] -= delta;
                }
            }
            j0 = j1;
            if row[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            row[j0] = row[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }
    let mut out = alloc::vec![0; n];
    for j in 1..=n {
        if row[j] > 0 {
            out[row[j] - 1] = j - 1;
        }
    }
    out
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
