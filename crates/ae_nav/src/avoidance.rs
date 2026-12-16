//! Reciprocal velocity-obstacle avoidance (ORCA, van den Berg et al. 2011),
//! ported from the RVO2 reference algorithm for agent-agent constraints.
//!
//! Each tick, every avoiding agent turns its preferred velocity (from
//! navigation) into the closest velocity that keeps it collision-free with
//! its nearest neighbours for `time_horizon` seconds, assuming they do the
//! same. Static obstacles are not modelled here: navigation keeps routes
//! clear of rock and the collision pass resolves the rest.
//!
//! Determinism: an agent's result depends only on the tick's input arrays,
//! and neighbours are chosen and ordered by (distance², index). Agents can
//! therefore be solved in any order or on any number of threads with
//! bit-identical results.
use crate::math::WorldPos;
use crate::par::Par;
use std::ops::{Add, Range, Sub};

#[derive(Clone, Copy, Debug)]
pub struct AvoidanceConfig {
    /// Seconds ahead that avoidance guarantees freedom from collisions.
    pub time_horizon: f32,
    /// Neighbours considered per agent (nearest first).
    pub max_neighbors: usize,
}

impl Default for AvoidanceConfig {
    fn default() -> Self {
        Self {
            time_horizon: 1.0,
            max_neighbors: 10,
        }
    }
}

/// One agent's state for this tick.
#[derive(Clone, Copy, Debug, Default)]
pub struct Agent {
    pub pos: WorldPos,
    pub vel: WorldPos,
    pub radius: f32,
    pub max_speed: f32,
    /// Preferred velocity (navigation output).
    pub pref: WorldPos,
    /// Solves avoidance this tick. Non-avoiding agents are obstacles that
    /// keep their current velocity; avoiders take full responsibility for
    /// them.
    pub avoids: bool,
    /// Driven by navigation this tick. A stationary agent (not moving)
    /// steps sideways out of the corridor a nearby mover wants to use (see
    /// `make_way`). Plain ORCA deadlocks there: a mover facing a gap
    /// narrower than itself slows to a crawl, so the units forming the gap
    /// never see a threat within the horizon.
    pub moving: bool,
    /// Look-ahead override in seconds (0 = `AvoidanceConfig::time_horizon`).
    /// A unit settling into its slot uses a short one, or the neighbours
    /// already standing in their slots would keep it from closing in.
    pub horizon: f32,
}

#[derive(Clone, Copy)]
struct Line {
    point: WorldPos,
    dir: WorldPos,
}

const EPS: f32 = 1e-5;

#[inline]
fn det(a: WorldPos, b: WorldPos) -> f32 {
    a.x * b.y - a.y * b.x
}
#[inline]
fn dot(a: WorldPos, b: WorldPos) -> f32 {
    a.x * b.x + a.y * b.y
}
#[inline]
fn len_sq(a: WorldPos) -> f32 {
    dot(a, a)
}

/// Buckets a grid has a table for: as many per point, and at least so many.
const TABLE_BUCKETS_PER_POINT: i64 = 8;
const TABLE_BUCKETS_MIN: i64 = 1 << 12;

/// Points by (bucket row, bucket column, index).
///
/// Where the points stand close enough together (`TABLE_BUCKETS_PER_POINT`),
/// a table says where each bucket starts: the points are counted into it, not
/// sorted, and a lookup is two reads. A few points far apart are sorted, and a
/// row's buckets are found by binary search, so that memory and time follow
/// the number of points and not the size of the map.
struct Grid {
    cell: f32,
    min_x: i32,
    min_y: i32,
    /// Bucket columns of the table; 0 without one.
    cols: usize,
    rows: usize,
    /// Where each bucket starts, row by row, or without a table each row.
    start: Vec<u32>,
    /// The points' bucket columns, without a table only.
    columns: Vec<i32>,
    /// The points' positions and indices, in the grid's order.
    at: Vec<WorldPos>,
    ids: Vec<u32>,
}

impl Grid {
    fn build(n: usize, cell: f32, par: &Par, pos: impl Fn(usize) -> WorldPos + Sync) -> Self {
        let mut buckets = vec![(0i32, 0i32); n];
        par.chunks_mut_at(&mut buckets, |first, chunk| {
            for (k, b) in chunk.iter_mut().enumerate() {
                let p = pos(first + k);
                *b = (ae_math::floor(p.y / cell) as i32, ae_math::floor(p.x / cell) as i32);
            }
        });
        let (mut min, mut max) = ((i32::MAX, i32::MAX), (i32::MIN, i32::MIN));
        for b in &buckets {
            min = (min.0.min(b.0), min.1.min(b.1));
            max = (max.0.max(b.0), max.1.max(b.1));
        }
        if n == 0 {
            (min, max) = ((0, 0), (0, 0));
        }
        let rows = (max.0 as i64 - min.0 as i64 + 1) as usize;
        let cols = max.1 as i64 - min.1 as i64 + 1;
        let most = (n as i64 * TABLE_BUCKETS_PER_POINT).max(TABLE_BUCKETS_MIN);
        let cols = if (rows as i64).saturating_mul(cols) <= most {
            cols as usize
        } else {
            0
        };
        let mut grid = Self {
            cell,
            min_x: min.1,
            min_y: min.0,
            cols,
            rows,
            start: vec![0u32; rows * cols.max(1) + 1],
            columns: Vec::new(),
            at: Vec::new(),
            ids: Vec::new(),
        };
        if cols > 0 {
            let of = |b: &(i32, i32)| (b.0 - min.0) as usize * cols + (b.1 - min.1) as usize;
            for b in &buckets {
                grid.start[of(b)] += 1;
            }
            // Each bucket's end, then filled from the back: the points come
            // out in index order and the ends have become the starts.
            let mut sum = 0;
            for s in &mut grid.start {
                sum += *s;
                *s = sum;
            }
            grid.ids = vec![0; n];
            for (i, b) in buckets.iter().enumerate().rev() {
                let s = &mut grid.start[of(b)];
                *s -= 1;
                grid.ids[*s as usize] = i as u32;
            }
        } else {
            let mut keys: Vec<(i32, i32, u32)> =
                buckets.iter().enumerate().map(|(i, b)| (b.0, b.1, i as u32)).collect();
            par.sort_unstable(&mut keys);
            for k in &keys {
                grid.start[(k.0 - min.0) as usize + 1] += 1;
            }
            for r in 1..grid.start.len() {
                grid.start[r] += grid.start[r - 1];
            }
            grid.columns = keys.iter().map(|k| k.1).collect();
            grid.ids = keys.iter().map(|k| k.2).collect();
        }
        grid.at = vec![WorldPos::ZERO; n];
        let ids = &grid.ids;
        par.chunks_mut_at(&mut grid.at, |first, chunk| {
            for (q, &i) in chunk.iter_mut().zip(&ids[first..]) {
                *q = pos(i as usize);
            }
        });
        grid
    }

    /// Whether any point lies within `range` of `p`.
    fn any_within(&self, p: WorldPos, range: f32) -> bool {
        let r = ae_math::ceil(range / self.cell) as i32;
        let bx = ae_math::floor(p.x / self.cell) as i32;
        let by = ae_math::floor(p.y / self.cell) as i32;
        let range_sq = range * range;
        (by - r..=by + r).any(|y| {
            self.at[self.row(y, bx - r, bx + r)]
                .iter()
                .any(|q| len_sq(q.sub(p)) <= range_sq)
        })
    }

    /// Places of the points in bucket row `y`, columns `x0..=x1`.
    #[inline]
    fn row(&self, y: i32, x0: i32, x1: i32) -> Range<usize> {
        let r = y - self.min_y;
        if r < 0 || r as usize >= self.rows {
            return 0..0;
        }
        let r = r as usize;
        if self.cols > 0 {
            let x0 = (x0 - self.min_x).max(0);
            let x1 = (x1 - self.min_x).min(self.cols as i32 - 1);
            if x0 > x1 {
                return 0..0;
            }
            let row = r * self.cols;
            return self.start[row + x0 as usize] as usize..self.start[row + x1 as usize + 1] as usize;
        }
        let first = self.start[r] as usize;
        let row = &self.columns[first..self.start[r + 1] as usize];
        let lo = row.partition_point(|&x| x < x0);
        let hi = row.partition_point(|&x| x <= x1);
        first + lo..first + hi.max(lo)
    }

    /// The `k` nearest other points to point `i` at `p` within `range`, the
    /// nearest first and the lowest index among equals ([`Near`]). Rings of
    /// buckets are scanned outwards; the scan stops once the next ring is
    /// farther than the current k-th neighbour.
    fn nearest(&self, i: u32, p: WorldPos, k: usize, range: f32, out: &mut Vec<Near>) {
        out.clear();
        if k == 0 {
            return;
        }
        let bx = ae_math::floor(p.x / self.cell) as i32;
        let by = ae_math::floor(p.y / self.cell) as i32;
        // Distance from p to the inner edge of ring 1 (the nearest side of
        // its own bucket); ring r starts (r - 1) buckets beyond that.
        let fx = p.x / self.cell - bx as f32;
        let fy = p.y / self.cell - by as f32;
        let edge = fx.min(1.0 - fx).min(fy).min(1.0 - fy) * self.cell;
        let max_ring = (range / self.cell) as i32 + 1;
        // Places not taken yet hold the farthest a neighbour may be, with an
        // index past every point's.
        let none = Near::new(range * range, u32::MAX);
        out.resize(k, none);
        let near = &mut out[..];
        let take = |places: Range<usize>, near: &mut [Near]| {
            for (q, &j) in self.at[places.clone()].iter().zip(&self.ids[places]) {
                let c = Near::new(len_sq(q.sub(p)), j);
                if c >= near[k - 1] || j == i {
                    continue;
                }
                let mut at = k - 1;
                while at > 0 && near[at - 1] > c {
                    near[at] = near[at - 1];
                    at -= 1;
                }
                near[at] = c;
            }
        };
        for ring in 0..=max_ring {
            if ring >= 1 && near[k - 1] != none {
                let from = edge + (ring - 1) as f32 * self.cell;
                if from * from > near[k - 1].dist_sq() {
                    break;
                }
            }
            if ring == 0 {
                take(self.row(by, bx, bx), near);
            } else {
                take(self.row(by - ring, bx - ring, bx + ring), near);
                take(self.row(by + ring, bx - ring, bx + ring), near);
                for y in by - ring + 1..by + ring {
                    take(self.row(y, bx - ring, bx - ring), near);
                    take(self.row(y, bx + ring, bx + ring), near);
                }
            }
        }
        let found = out.partition_point(|&c| c < none);
        out.truncate(found);
    }
}

/// A neighbour: its distance² above its index in one integer, which orders
/// neighbours by the pair (a distance² is not negative, and the bits of such
/// floats are in the floats' order).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Near(u64);

impl Near {
    #[inline]
    fn new(dist_sq: f32, index: u32) -> Self {
        Self((dist_sq.to_bits() as u64) << 32 | index as u64)
    }
    #[inline]
    fn dist_sq(self) -> f32 {
        f32::from_bits((self.0 >> 32) as u32)
    }
    #[inline]
    fn index(self) -> usize {
        self.0 as u32 as usize
    }
}

/// New velocities for all agents (non-avoiders keep their velocity).
/// The agents are solved in pieces on `par`; the result is identical for any
/// number of threads.
pub fn compute_velocities(agents: &[Agent], cfg: &AvoidanceConfig, dt: f32, par: &Par) -> Vec<WorldPos> {
    if agents.is_empty() {
        return Vec::new();
    }
    let still = |a: &Agent| !a.moving && len_sq(a.vel) < EPS && len_sq(a.pref) < EPS;
    // Whether anyone has to be solved, whether anyone may keep standing, and
    // the largest radius and speed.
    let parts = par.ranges(agents.len(), |lo, hi| {
        let (mut any, mut rest, mut max_r, mut max_v) = (false, false, 0.0f32, 0.0f32);
        for a in &agents[lo..hi] {
            let s = still(a);
            any |= a.avoids && !s;
            rest |= a.avoids && s;
            max_r = max_r.max(a.radius);
            max_v = max_v.max(a.max_speed);
        }
        (any, rest, max_r, max_v)
    });
    let (any, rest, max_r, max_v) = parts.into_iter().fold((false, false, 0.0f32, 0.0f32), |t, p| {
        (t.0 | p.0, t.1 | p.1, t.2.max(p.2), t.3.max(p.3))
    });
    // A crowd entirely at rest: every agent gets what the per-agent idle
    // shortcut below would give it, without building the grids.
    if !any {
        return agents
            .iter()
            .map(|a| if a.avoids { WorldPos::ZERO } else { a.vel })
            .collect();
    }
    let (grid, movers) = par.join(
        || Grid::build(agents.len(), (max_r * 4.0).max(1.0), par, |i| agents[i].pos),
        // Movers only, for the idle shortcut below.
        || {
            rest.then(|| {
                let at: Vec<WorldPos> = agents.iter().filter(|a| a.moving).map(|a| a.pos).collect();
                let cell = (max_v * cfg.time_horizon).max(max_r * 4.0).max(1.0);
                Grid::build(at.len(), cell, par, |i| at[i])
            })
        },
    );
    // In the grid's order: agents solved one after the other share most of
    // their neighbours.
    let solved = par.ranges(agents.len(), |lo, hi| {
        let mut nbrs = Vec::with_capacity(cfg.max_neighbors);
        let mut lines = Vec::with_capacity(cfg.max_neighbors);
        let mut proj = Vec::with_capacity(cfg.max_neighbors);
        let mut solve = |i: u32| {
            let a = &agents[i as usize];
            if !a.avoids {
                return a.vel;
            }
            let range = a.max_speed.max(max_v) * cfg.time_horizon + a.radius + max_r;
            // A still agent that wants to stay put keeps standing unless a
            // mover is within reach (overlaps between still agents are left
            // to the collision pass).
            if still(a) && !movers.as_ref().is_some_and(|m| m.any_within(a.pos, range)) {
                return WorldPos::ZERO;
            }
            grid.nearest(i, a.pos, cfg.max_neighbors, range, &mut nbrs);
            agent_velocity(agents, i as usize, &nbrs, cfg, dt, &mut lines, &mut proj)
        };
        grid.ids[lo..hi].iter().map(|&i| solve(i)).collect::<Vec<_>>()
    });
    let mut out = vec![WorldPos::ZERO; agents.len()];
    for (&i, v) in grid.ids.iter().zip(solved.into_iter().flatten()) {
        out[i as usize] = v;
    }
    out
}

fn agent_velocity(
    agents: &[Agent],
    i: usize,
    nbrs: &[Near],
    cfg: &AvoidanceConfig,
    dt: f32,
    lines: &mut Vec<Line>,
    proj: &mut Vec<Line>,
) -> WorldPos {
    let a = &agents[i];
    let inv_tau = 1.0 / if a.horizon > 0.0 { a.horizon } else { cfg.time_horizon };
    lines.clear();
    for &near in nbrs {
        let (b, dist_sq) = (&agents[near.index()], near.dist_sq());
        let rel_pos = b.pos.sub(a.pos);
        let rel_vel = a.vel.sub(b.vel);
        let r = a.radius + b.radius;
        let r_sq = r * r;
        let (dir, u);
        if dist_sq > r_sq {
            // No collision yet: project onto the truncated velocity obstacle.
            let w = rel_vel.sub(rel_pos.scaled(inv_tau));
            let w_len_sq = len_sq(w);
            let dot1 = dot(w, rel_pos);
            if dot1 < 0.0 && dot1 * dot1 > r_sq * w_len_sq {
                // Cut-off circle.
                let w_len = ae_math::sqrt(w_len_sq);
                let unit_w = w.scaled(1.0 / w_len);
                dir = WorldPos::new(unit_w.y, -unit_w.x);
                u = unit_w.scaled(r * inv_tau - w_len);
            } else {
                // Legs.
                let leg = ae_math::sqrt(dist_sq - r_sq);
                dir = if det(rel_pos, w) > 0.0 {
                    WorldPos::new(rel_pos.x * leg - rel_pos.y * r, rel_pos.x * r + rel_pos.y * leg)
                        .scaled(1.0 / dist_sq)
                } else {
                    WorldPos::new(rel_pos.x * leg + rel_pos.y * r, -rel_pos.x * r + rel_pos.y * leg)
                        .scaled(-1.0 / dist_sq)
                };
                u = dir.scaled(dot(rel_vel, dir)).sub(rel_vel);
            }
        } else {
            // Already overlapping: separate within one step.
            let inv_dt = 1.0 / dt;
            let w = rel_vel.sub(rel_pos.scaled(inv_dt));
            let w_len = ae_math::sqrt(len_sq(w)).max(EPS);
            let unit_w = w.scaled(1.0 / w_len);
            dir = WorldPos::new(unit_w.y, -unit_w.x);
            u = unit_w.scaled(r * inv_dt - w_len);
        }
        // Reciprocal: half the correction when the other agent also avoids.
        let share = if b.avoids { 0.5 } else { 1.0 };
        lines.push(Line {
            point: a.vel.add(u.scaled(share)),
            dir,
        });
    }
    let pref = if a.moving {
        a.pref
    } else {
        a.pref.add(make_way(agents, i, nbrs))
    };
    let mut result = WorldPos::ZERO;
    let fail = linear_program2(lines, a.max_speed, pref, false, &mut result);
    if fail < lines.len() {
        linear_program3(lines, fail, a.max_speed, proj, &mut result);
    }
    result
}

/// Sideways velocity for a stationary agent standing in the swept corridor
/// of nearby movers: perpendicular to each mover's preferred direction, away
/// from its path, never along it (pushing a stationary unit ahead of a crowd
/// would bulldoze it into the next chokepoint). Capped at 60% of max speed.
fn make_way(agents: &[Agent], i: usize, nbrs: &[Near]) -> WorldPos {
    let a = &agents[i];
    let mut push = WorldPos::ZERO;
    for near in nbrs {
        let b = &agents[near.index()];
        if !b.moving {
            continue;
        }
        let speed = b.pref.length();
        if speed <= EPS {
            continue;
        }
        let fwd = b.pref.scaled(1.0 / speed);
        let off = a.pos.sub(b.pos);
        let ahead = dot(off, fwd);
        let clear = (a.radius + b.radius) * 1.1;
        // A mover already touching us (beside or ahead) can be wedged between
        // standing units, which ORCA alone cannot resolve: step aside fully.
        let touching = len_sq(off) < clear * clear;
        // Otherwise only movers about to reach us: ahead within half a
        // second of travel.
        if !touching && (ahead <= 0.0 || ahead > clear + speed * 0.5) {
            continue;
        }
        let lateral = det(fwd, off);
        if !touching && lateral.abs() >= clear {
            continue;
        }
        let side = if lateral >= 0.0 { 1.0 } else { -1.0 };
        let urgency = if touching { 1.0 } else { 1.0 - lateral.abs() / clear };
        push = push.add(WorldPos::new(-fwd.y, fwd.x).scaled(side * urgency));
    }
    let len = push.length();
    if len <= EPS {
        return WorldPos::ZERO;
    }
    push.scaled(a.max_speed * 0.6 * len.min(1.0) / len)
}

fn linear_program1(
    lines: &[Line],
    line_no: usize,
    radius: f32,
    opt: WorldPos,
    direction_opt: bool,
    result: &mut WorldPos,
) -> bool {
    let l = lines[line_no];
    let dot_p = dot(l.point, l.dir);
    let disc = dot_p * dot_p + radius * radius - len_sq(l.point);
    if disc < 0.0 {
        return false;
    }
    let sqrt_disc = ae_math::sqrt(disc);
    let mut t_left = -dot_p - sqrt_disc;
    let mut t_right = -dot_p + sqrt_disc;
    for other in &lines[..line_no] {
        let denom = det(l.dir, other.dir);
        let numer = det(other.dir, l.point.sub(other.point));
        if denom.abs() <= EPS {
            if numer < 0.0 {
                return false;
            }
            continue;
        }
        let t = numer / denom;
        if denom >= 0.0 {
            t_right = t_right.min(t);
        } else {
            t_left = t_left.max(t);
        }
        if t_left > t_right {
            return false;
        }
    }
    *result = if direction_opt {
        if dot(opt, l.dir) > 0.0 {
            l.point.add(l.dir.scaled(t_right))
        } else {
            l.point.add(l.dir.scaled(t_left))
        }
    } else {
        let t = dot(l.dir, opt.sub(l.point));
        l.point.add(l.dir.scaled(t.clamp(t_left, t_right)))
    };
    true
}

fn linear_program2(lines: &[Line], radius: f32, opt: WorldPos, direction_opt: bool, result: &mut WorldPos) -> usize {
    *result = if direction_opt {
        opt.scaled(radius)
    } else if len_sq(opt) > radius * radius {
        opt.normalized_or(WorldPos::ZERO).scaled(radius)
    } else {
        opt
    };
    for i in 0..lines.len() {
        if det(lines[i].dir, lines[i].point.sub(*result)) > 0.0 {
            let saved = *result;
            if !linear_program1(lines, i, radius, opt, direction_opt, result) {
                *result = saved;
                return i;
            }
        }
    }
    lines.len()
}

/// Infeasible: minimise the largest constraint violation.
/// `proj` is scratch space.
fn linear_program3(lines: &[Line], begin: usize, radius: f32, proj: &mut Vec<Line>, result: &mut WorldPos) {
    let mut distance = 0.0f32;
    for i in begin..lines.len() {
        if det(lines[i].dir, lines[i].point.sub(*result)) > distance {
            proj.clear();
            for j in 0..i {
                let d = det(lines[i].dir, lines[j].dir);
                let point = if d.abs() <= EPS {
                    if dot(lines[i].dir, lines[j].dir) > 0.0 {
                        continue;
                    }
                    lines[i].point.add(lines[j].point).scaled(0.5)
                } else {
                    lines[i].point.add(
                        lines[i]
                            .dir
                            .scaled(det(lines[j].dir, lines[i].point.sub(lines[j].point)) / d),
                    )
                };
                let dir = lines[j].dir.sub(lines[i].dir).normalized_or(WorldPos::ZERO);
                proj.push(Line { point, dir });
            }
            let saved = *result;
            if linear_program2(
                proj,
                radius,
                WorldPos::new(-lines[i].dir.y, lines[i].dir.x),
                true,
                result,
            ) < proj.len()
            {
                *result = saved;
            }
            distance = det(lines[i].dir, lines[i].point.sub(*result));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn agent(x: f32, y: f32, vx: f32, vy: f32) -> Agent {
        Agent {
            pos: WorldPos::new(x, y),
            vel: WorldPos::new(vx, vy),
            radius: 1.0,
            max_speed: 2.0,
            pref: WorldPos::new(vx, vy),
            avoids: true,
            moving: true,
            horizon: 0.0,
        }
    }

    #[test]
    fn head_on_agents_sidestep_and_never_overlap() {
        let mut a = vec![agent(0.0, 0.0, 1.0, 0.0), agent(10.0, 0.05, -1.0, 0.0)];
        let cfg = AvoidanceConfig {
            time_horizon: 2.0,
            max_neighbors: 10,
        };
        let dt = 0.1;
        let mut min_gap = f32::MAX;
        for _ in 0..200 {
            let v = compute_velocities(&a, &cfg, dt, &Par::new(1));
            for (ag, nv) in a.iter_mut().zip(v) {
                ag.vel = nv;
                ag.pos = ag.pos.add(nv.scaled(dt));
            }
            min_gap = min_gap.min(a[0].pos.dist(a[1].pos) - 2.0);
        }
        assert!(min_gap > -0.05, "agents overlapped by {}", -min_gap);
        assert!(a[0].pos.x > 10.0 && a[1].pos.x < 0.0, "agents should pass each other");
    }

    /// Both ways to build a grid find what looking at every point finds.
    #[test]
    fn the_grid_finds_the_nearest_with_and_without_its_table() {
        let mut rng = crate::rng::Rng::new(9);
        for (n, side, table) in [(900, 400, true), (60, 400, true), (300, 40_000, false), (1, 10, true)] {
            // On half units: many pairs stand equally far apart.
            let at: Vec<WorldPos> = (0..n)
                .map(|_| {
                    let mut c = || rng.range_i32(-side, side) as f32 * 0.5;
                    WorldPos::new(c(), c())
                })
                .collect();
            let grid = Grid::build(n, 20.0, &Par::new(3), |i| at[i]);
            assert_eq!(grid.cols > 0, table, "{n} points over {side}");
            let mut near = Vec::new();
            for (i, &p) in at.iter().enumerate() {
                for (k, range) in [(10, 36.0), (3, 15.0), (10, 300.0), (0, 36.0)] {
                    let mut all: Vec<Near> = (0..n)
                        .filter(|&j| j != i)
                        .map(|j| Near::new(len_sq(at[j].sub(p)), j as u32))
                        .filter(|c| c.dist_sq() <= range * range)
                        .collect();
                    all.sort_unstable();
                    all.truncate(k);
                    grid.nearest(i as u32, p, k, range, &mut near);
                    assert_eq!(near, all, "point {i}, {k} within {range}");
                    let q = p.add(WorldPos::new(range, 0.5));
                    let any = at.iter().any(|o| len_sq(o.sub(q)) <= range * range);
                    assert_eq!(grid.any_within(q, range), any);
                }
            }
        }
    }

    #[test]
    fn result_is_independent_of_thread_count() {
        let mut agents = Vec::new();
        for k in 0..3000 {
            let (x, y) = ((k % 60) as f32 * 2.3, (k / 60) as f32 * 2.1);
            let mut a = agent(x, y, ((k * 7) % 5) as f32 * 0.3 - 0.6, ((k * 3) % 7) as f32 * 0.2 - 0.6);
            a.avoids = k % 9 != 0;
            a.moving = k % 4 != 0;
            agents.push(a);
        }
        let cfg = AvoidanceConfig::default();
        let one = compute_velocities(&agents, &cfg, 1.0 / 30.0, &Par::new(1));
        for t in [2, 3, 8] {
            let many = compute_velocities(&agents, &cfg, 1.0 / 30.0, &Par::new(t));
            assert!(
                one.iter()
                    .zip(&many)
                    .all(|(a, b)| a.x.to_bits() == b.x.to_bits() && a.y.to_bits() == b.y.to_bits()),
                "threads={t}"
            );
        }
    }
}

#[cfg(test)]
mod timing {
    use super::*;
    #[test]
    #[ignore]
    fn time_dense_crowd() {
        let mut agents = Vec::new();
        for k in 0..10000u32 {
            let (x, y) = ((k % 100) as f32 * 11.0 + 100.0, (k / 100) as f32 * 11.0 + 100.0);
            agents.push(Agent {
                pos: WorldPos::new(x, y),
                vel: WorldPos::new(80.0, 10.0),
                radius: 5.0,
                max_speed: 112.0,
                pref: WorldPos::new(100.0, 20.0),
                avoids: true,
                moving: k % 5 != 0,
                horizon: 0.0,
            });
        }
        let cfg = AvoidanceConfig::default();
        let max_r = 5.0;
        let max_v = 112.0;
        let t = std::time::Instant::now();
        let grid = Grid::build(agents.len(), max_r * 4.0, &Par::new(1), |i| agents[i].pos);
        let build = t.elapsed();
        let mut nb = Vec::new();
        let t = std::time::Instant::now();
        let mut total = 0usize;
        for (i, a) in agents.iter().enumerate() {
            let range = max_v * cfg.time_horizon + 2.0 * max_r;
            grid.nearest(i as u32, a.pos, 10, range, &mut nb);
            total += nb.len();
        }
        let search = t.elapsed();
        let t = std::time::Instant::now();
        let v = compute_velocities(&agents, &cfg, 1.0 / 30.0, &Par::new(1));
        let all = t.elapsed();
        eprintln!(
            "build {:?} search {:?} ({} nbrs) full serial {:?} ({})",
            build,
            search,
            total,
            all,
            v.len()
        );
    }
}
