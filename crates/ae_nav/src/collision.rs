//! Basic circle collision response with a deterministic sorted-grid broadphase.
//! This is deliberately separate from navigation: it resolves local overlaps
//! and bounce, but makes no claim to solve congestion or deadlock globally.
use crate::grid::Grid;
use crate::math::WorldPos;
use crate::obstacles::{Obstacles, Solids};
use crate::par::Par;
use crate::terrain::{Medium, Terrain, NO_WATER};
use ae_ground::page::{in_page, PAGE_SHIFT};
use ae_ground::version::Tile;
use serde::{Deserialize, Serialize};
use std::ops::{Add, Sub};

#[derive(Clone, Copy, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct Body {
    pub pos: WorldPos,
    pub vel: WorldPos,
    pub radius: f32,
    /// The obstacle it may walk out of, while it is in it.
    pub pass: Option<Pass>,
}

/// A body's leave to walk out of an obstacle that lets out
/// ([`crate::obstacles::Shape::lets_out`]), given when it is added inside one:
/// that obstacle is not solid to it until it is clear of it.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Pass {
    /// The obstacle's id.
    pub obstacle: u64,
    /// Where its routes start: outside, straight out from the obstacle's
    /// axis through where the body was added.
    pub exit: WorldPos,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ContactView {
    pub a: u32,
    pub b: u32,
    pub x: f32,
    pub y: f32,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CollisionStats {
    pub broadphase_candidates: u32,
    pub contacts: u32,
    pub solver_iterations: u32,
    pub substeps: u32,
    /// Wall time of the whole collision step (integration, wall push-outs,
    /// broadphase and pair solve, all substeps).
    pub solver_ms: f64,
    pub obstacle_contacts: u32,
    /// Parts of `solver_ms`: integration and wall push-outs, the pair
    /// search, and the pair solve.
    #[serde(default)]
    pub integrate_ms: f64,
    #[serde(default)]
    pub broadphase_ms: f64,
    #[serde(default)]
    pub pair_solve_ms: f64,
    /// Time spent in velocity-obstacle avoidance this tick (steering).
    #[serde(default)]
    pub avoidance_ms: f64,
}

pub struct CollisionConfig {
    pub solver_iterations: u32,
    pub restitution: f32,
    pub correction: f32,
}

impl Default for CollisionConfig {
    fn default() -> Self {
        Self {
            solver_iterations: 3,
            restitution: 0.08,
            correction: 0.82,
        }
    }
}

/// Grid broadphase. Buckets are as wide as the largest pair distance, and
/// the bodies are read in the grid's order, so the search reads memory
/// sequentially. Each body scans only forward: the rest of its own and the
/// next bucket in its row, and the three buckets below it, so every pair is
/// visited once. Buffers persist between calls.
#[derive(Default)]
struct Broadphase {
    /// The bodies' radii, in the grid's order.
    radii: Vec<f32>,
    /// Start of each body's pairs, for the counting sort of pairs.
    pair_start: Vec<u32>,
    /// The result. Reused: a fresh buffer of this size is mapped anew by
    /// the allocator each time, and its page faults cost more than the
    /// ordering itself.
    pairs: Vec<(u32, u32)>,
}

impl Broadphase {
    /// Overlapping pairs `(a, b)` with `ids[a] < ids[b]`, sorted by IDs, and
    /// the candidate count. `max_radius` is the largest of the bodies' radii.
    /// The pair set does not depend on bucket order or on how the search is
    /// split over threads.
    fn pairs(&mut self, ids: &[u32], bodies: &[Body], max_radius: f32, par: &Par) -> (&[(u32, u32)], u32) {
        if bodies.is_empty() {
            return (&[], 0);
        }
        let cell = (max_radius * 2.0 + 0.001).max(0.5);
        let grid = Grid::build(bodies.len(), cell, par, |i| bodies[i].pos);
        self.radii.resize(bodies.len(), 0.0);
        par.chunks_mut_at(&mut self.radii, |first, chunk| {
            for (r, &i) in chunk.iter_mut().zip(&grid.ids[first..]) {
                *r = bodies[i as usize].radius;
            }
        });
        let (grid, radii) = (&grid, &self.radii);
        let search = |lo: usize, hi: usize| -> (Vec<(u32, u32)>, u32) {
            let mut pairs = Vec::new();
            let mut candidates = 0u32;
            for k in lo..hi {
                let (a, radius, i) = (grid.at[k], radii[k], grid.ids[k]);
                let (x, y) = (ae_math::floor(a.x / cell) as i32, ae_math::floor(a.y / cell) as i32);
                // Own row: the rest of this bucket and the next one. Next
                // row: the bucket below and its neighbours.
                for places in [k + 1..grid.row(y, x, x + 1).end, grid.row(y + 1, x - 1, x + 1)] {
                    candidates += places.len() as u32;
                    let others = grid.at[places.clone()].iter().zip(&radii[places.clone()]);
                    for ((b, r), &j) in others.zip(&grid.ids[places]) {
                        let rr = radius + r;
                        let dx = a.x - b.x;
                        let dy = a.y - b.y;
                        if dx * dx + dy * dy <= rr * rr {
                            // Sort by stable IDs, not storage order.
                            pairs.push(if ids[i as usize] < ids[j as usize] {
                                (i, j)
                            } else {
                                (j, i)
                            });
                        }
                    }
                }
            }
            (pairs, candidates)
        };
        let parts = par.ranges(bodies.len(), search);
        let candidates = parts.iter().map(|p| p.1).sum();
        let found = || parts.iter().flat_map(|p| &p.0);
        self.pairs.clear();
        if ids.windows(2).all(|w| w[0] < w[1]) {
            // IDs ascend with storage index: a counting sort by first body,
            // then by second within each.
            self.pairs.resize(found().count(), (0, 0));
            let start = &mut self.pair_start;
            start.clear();
            start.resize(bodies.len(), 0);
            for p in found() {
                start[p.0 as usize] += 1;
            }
            let mut sum = 0;
            for c in start.iter_mut() {
                let n = *c;
                *c = sum;
                sum += n;
            }
            for &(i, j) in found() {
                self.pairs[start[i as usize] as usize] = (i, j);
                start[i as usize] += 1;
            }
            // Each `start[i]` is now the end of body i's pairs.
            let mut from = 0;
            for &end in start.iter() {
                if end - from > 1 {
                    self.pairs[from as usize..end as usize].sort_unstable_by_key(|p| p.1);
                }
                from = end;
            }
        } else {
            // By both IDs, in one integer.
            let mut keyed: Vec<(u64, u32, u32)> = found()
                .map(|&(i, j)| ((ids[i as usize] as u64) << 32 | ids[j as usize] as u64, i, j))
                .collect();
            par.sort_unstable(&mut keyed);
            self.pairs.extend(keyed.into_iter().map(|k| (k.1, k.2)));
        }
        (&self.pairs, candidates)
    }
}

/// Per-body movement media: which cells are walls for which body. Body `i`
/// collides with every cell not open to `media[class_of[i]]`.
#[derive(Clone, Copy)]
pub struct BodyMedia<'a> {
    pub media: &'a [Medium],
    pub class_of: &'a [u8],
}

impl BodyMedia<'_> {
    fn of(&self, i: usize) -> &Medium {
        &self.media[self.class_of[i] as usize]
    }
}

/// `Terrain::open_for` on the on-map cell (x, y) of tile `t`. A dry map's
/// cells all have depth 0, so there it reads only the blocked flag.
#[inline(always)]
fn open_in_tile(t: &Tile<'_>, x: i32, y: i32, medium: &Medium) -> bool {
    let k = in_page(x, y);
    if t.blocked[k] != 0 {
        return false;
    }
    if t.water_level == NO_WATER {
        return medium.allows(0);
    }
    medium.allows((t.water_level as i32 - t.bed[k] as i32).max(0) as i16)
}

/// Push `b` out of the map's bounds, which are solid, and the cells closed to
/// it, one after the other. Returns the cells it was in.
#[inline]
fn push_out(b: &mut Body, terrain: &Terrain, medium: &Medium, restitution: f32) -> u32 {
    let mut contacts = 0;
    let g = &terrain.geom;
    let cs = g.cell_size;
    if b.pos.x < b.radius {
        b.pos.x = b.radius;
        if b.vel.x < 0.0 {
            b.vel.x = -b.vel.x * restitution;
        }
    }
    if b.pos.y < b.radius {
        b.pos.y = b.radius;
        if b.vel.y < 0.0 {
            b.vel.y = -b.vel.y * restitution;
        }
    }
    if b.pos.x > g.world_width() - b.radius {
        b.pos.x = g.world_width() - b.radius;
        if b.vel.x > 0.0 {
            b.vel.x = -b.vel.x * restitution;
        }
    }
    if b.pos.y > g.world_height() - b.radius {
        b.pos.y = g.world_height() - b.radius;
        if b.vel.y > 0.0 {
            b.vel.y = -b.vel.y * restitution;
        }
    }
    let min_x = ae_math::floor((b.pos.x - b.radius) / cs) as i32;
    let max_x = ae_math::floor((b.pos.x + b.radius) / cs) as i32;
    let min_y = ae_math::floor((b.pos.y - b.radius) / cs) as i32;
    let max_y = ae_math::floor((b.pos.y + b.radius) / cs) as i32;
    // A box on one page reads that page's cells (`Terrain::open_for`
    // on a tile); a box across a seam or the map's edge reads cell
    // by cell.
    let tile = (min_x >> PAGE_SHIFT == max_x >> PAGE_SHIFT
        && min_y >> PAGE_SHIFT == max_y >> PAGE_SHIFT
        && min_x >= 0
        && min_y >= 0
        && min_x < g.cells_x
        && min_y < g.cells_y)
        .then(|| terrain.ground.tile(min_x >> PAGE_SHIFT, min_y >> PAGE_SHIFT));
    for cy in min_y..=max_y {
        for cx in min_x..=max_x {
            if !g.in_bounds(crate::math::CellPos::new(cx, cy)) {
                continue;
            }
            let open = match &tile {
                Some(t) => open_in_tile(t, cx, cy, medium),
                None => terrain.open_for(cx, cy, medium),
            };
            if open {
                continue;
            }
            let rect_min_x = cx as f32 * cs;
            let rect_min_y = cy as f32 * cs;
            let rect_max_x = rect_min_x + cs;
            let rect_max_y = rect_min_y + cs;
            let nearest_x = b.pos.x.clamp(rect_min_x, rect_max_x);
            let nearest_y = b.pos.y.clamp(rect_min_y, rect_max_y);
            let mut dx = b.pos.x - nearest_x;
            let mut dy = b.pos.y - nearest_y;
            let mut d2 = dx * dx + dy * dy;
            if d2 >= b.radius * b.radius {
                continue;
            }
            contacts += 1;
            if d2 <= 1e-12 {
                // Center is inside the cell. Push out along the shortest
                // axis deterministically.
                let left = b.pos.x - rect_min_x;
                let right = rect_max_x - b.pos.x;
                let top = b.pos.y - rect_min_y;
                let bottom = rect_max_y - b.pos.y;
                let m = left.min(right).min(top).min(bottom);
                if m == left {
                    dx = -1.0;
                    dy = 0.0;
                } else if m == right {
                    dx = 1.0;
                    dy = 0.0;
                } else if m == top {
                    dx = 0.0;
                    dy = -1.0;
                } else {
                    dx = 0.0;
                    dy = 1.0;
                }
                d2 = 1.0;
            } else {
                let d = ae_math::sqrt(d2);
                dx /= d;
                dy /= d;
            }
            let d = ae_math::sqrt(d2);
            let push = b.radius - d + 0.01;
            b.pos.x += dx * push;
            b.pos.y += dy * push;
            let vn = b.vel.x * dx + b.vel.y * dy;
            if vn < 0.0 {
                b.vel.x -= (1.0 + restitution) * vn * dx;
                b.vel.y -= (1.0 + restitution) * vn * dy;
            }
        }
    }
    contacts
}

/// Push `b` out of the obstacles solid to its `crush`, one after the other,
/// as [`push_out`] does of the closed cells. Returns those it was in.
fn push_aside(b: &mut Body, obstacles: &Obstacles, crush: u32, restitution: f32) -> u32 {
    let mut contacts = 0;
    obstacles.solid_near(b.pos, b.radius, crush, b.pass.map(|p| p.obstacle), |_, s| {
        let nearest = s.nearest(b.pos);
        let (d, r) = (b.pos.dist(nearest), b.radius + s.radius);
        if d >= r {
            return;
        }
        contacts += 1;
        let n = if d > 1e-6 {
            b.pos.sub(nearest).scaled(1.0 / d)
        } else if s.half > 0.0 {
            // On the axis: to one side of it.
            WorldPos::new(-s.dir.y, s.dir.x)
        } else {
            WorldPos::new(1.0, 0.0)
        };
        b.pos = b.pos.add(n.scaled(r - d + 0.01));
        let vn = b.vel.x * n.x + b.vel.y * n.y;
        if vn < 0.0 {
            b.vel = b.vel.sub(n.scaled((1.0 + restitution) * vn));
        }
    });
    contacts
}

/// [`push_aside`] and [`push_out`] twice (the cells last, so that no obstacle
/// leaves a body in a wall): the contacts, and whether `b` ended clear. A pass that
/// changes nothing would change nothing again, so it is the last, and a body
/// that ended clear needs no other call until something moves it.
fn resolve_obstacles(
    b: &mut Body,
    terrain: &Terrain,
    medium: &Medium,
    solid: Option<(&Obstacles, u32)>,
    restitution: f32,
) -> (u32, bool) {
    let mut contacts = 0;
    for _ in 0..2 {
        let from = b.pos;
        let aside = solid.map_or(0, |(o, crush)| push_aside(b, o, crush, restitution));
        let n = aside + push_out(b, terrain, medium, restitution);
        contacts += n;
        // (A bound that turns the velocity moves the body too.)
        if n == 0 && b.pos == from {
            return (contacts, true);
        }
    }
    (contacts, false)
}

/// Collision response for one fixed tick, split into `substeps`. Keeps its
/// broadphase buffers between calls. Per substep:
/// 1. integrate positions;
/// 2. push bodies out of obstacles;
/// 3. find overlapping pairs and solve them in stable ID order;
/// 4. push bodies out of obstacles again, so separation never leaves a body
///    inside a wall (only those a wall or a pair moved since they were
///    clear).
///
/// Steps 1, 2 and 4 touch one body at a time and the pair search only
/// reads, so they run on the thread pool; the pair solve is sequential.
/// The result is the same for any thread count.
#[derive(Default)]
pub struct Collider {
    broadphase: Broadphase,
    /// Bodies that may be in a wall: not clear after the last pass over the
    /// obstacles, or moved by a pair since.
    unclear: Vec<bool>,
}

impl Collider {
    pub fn new() -> Self {
        Self::default()
    }

    /// Every body collides with obstacle cells only (pathsim's behaviour).
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        ids: &[u32],
        bodies: &mut [Body],
        terrain: &Terrain,
        cfg: &CollisionConfig,
        dt: f32,
        substeps: u32,
        par: &Par,
        contacts_out: &mut Vec<ContactView>,
        contact_limit: usize,
    ) -> CollisionStats {
        self.step_in_media(
            ids,
            bodies,
            terrain,
            None,
            None,
            cfg,
            dt,
            substeps,
            par,
            contacts_out,
            contact_limit,
        )
    }

    /// As [`Self::step`]; with `media`, each body also collides with the
    /// cells its medium may not enter (a ship with the shore, a tank with
    /// deep water); with `solids`, with the obstacles solid to its class.
    #[allow(clippy::too_many_arguments)]
    pub fn step_in_media(
        &mut self,
        ids: &[u32],
        bodies: &mut [Body],
        terrain: &Terrain,
        media: Option<BodyMedia<'_>>,
        solids: Option<Solids<'_>>,
        cfg: &CollisionConfig,
        dt: f32,
        substeps: u32,
        par: &Par,
        contacts_out: &mut Vec<ContactView>,
        contact_limit: usize,
    ) -> CollisionStats {
        if let Some(m) = &media {
            assert_eq!(m.class_of.len(), bodies.len());
        }
        let medium = |i: usize| media.as_ref().map_or(&Medium::ANY, |m| m.of(i));
        let solid = |i: usize| solids.map(|s| (s.obstacles, s.crush(i)));
        let start = std::time::Instant::now();
        let mut stats = CollisionStats {
            substeps,
            ..CollisionStats::default()
        };
        let r = cfg.restitution;
        let (n, piece) = (bodies.len(), par.piece(bodies.len()));
        // The first substep has no closing pass to make.
        self.unclear.clear();
        self.unclear.resize(n, false);
        for _ in 0..substeps {
            // The previous substep's closing obstacle pass, this substep's
            // integration and opening obstacle pass, in one sweep per body.
            let t = std::time::Instant::now();
            let work: Vec<_> = bodies
                .chunks_mut(piece)
                .zip(self.unclear.chunks_mut(piece))
                .enumerate()
                .collect();
            let parts = par.each(n, work, |(c, (bodies, unclear))| {
                let (mut contacts, mut max_radius) = (0, 0.0f32);
                for (k, (b, unclear)) in bodies.iter_mut().zip(unclear).enumerate() {
                    let (m, o) = (medium(c * piece + k), solid(c * piece + k));
                    if *unclear {
                        contacts += resolve_obstacles(b, terrain, m, o, r).0;
                    }
                    b.pos = b.pos.add(b.vel.scaled(dt));
                    let (n, clear) = resolve_obstacles(b, terrain, m, o, r);
                    contacts += n;
                    *unclear = !clear;
                    max_radius = max_radius.max(b.radius);
                }
                (contacts, max_radius)
            });
            stats.obstacle_contacts += parts.iter().map(|p| p.0).sum::<u32>();
            let max_radius = parts.iter().fold(0.0f32, |m, p| m.max(p.1));
            let t = lap(&mut stats.integrate_ms, t);
            let (pairs, candidates) = self.broadphase.pairs(ids, bodies, max_radius, par);
            stats.broadphase_candidates += candidates;
            let t = lap(&mut stats.broadphase_ms, t);
            for _iter in 0..cfg.solver_iterations.max(1) {
                stats.solver_iterations += 1;
                stats.contacts += solve_pairs(ids, bodies, &mut self.unclear, pairs, cfg, contacts_out, contact_limit);
            }
            lap(&mut stats.pair_solve_ms, t);
        }
        if substeps > 0 {
            let t = std::time::Instant::now();
            let work: Vec<_> = bodies
                .chunks_mut(piece)
                .zip(self.unclear.chunks(piece))
                .enumerate()
                .collect();
            let parts = par.each(n, work, |(c, (bodies, unclear))| {
                let moved = bodies.iter_mut().zip(unclear).enumerate().filter(|(_, (_, &u))| u);
                moved
                    .map(|(k, (b, _))| {
                        let i = c * piece + k;
                        resolve_obstacles(b, terrain, medium(i), solid(i), r).0
                    })
                    .sum::<u32>()
            });
            stats.obstacle_contacts += parts.iter().sum::<u32>();
            lap(&mut stats.integrate_ms, t);
        }
        stats.solver_ms = start.elapsed().as_secs_f64() * 1000.0;
        stats
    }
}

/// Adds the time since `since` to `acc` (ms) and returns now.
fn lap(acc: &mut f64, since: std::time::Instant) -> std::time::Instant {
    let now = std::time::Instant::now();
    *acc += (now - since).as_secs_f64() * 1000.0;
    now
}

/// Overlap, as a fraction of the radii sum, that counts as touching. Large
/// enough that the correction of any overlap above it (a fraction of the
/// overlap) is several float steps even 20,000 world units from the origin;
/// below that, rounding would leave pairs creeping by one step a tick.
const OVERLAP_SLOP: f32 = 0.01;

/// One sequential pass over the pairs (Gauss-Seidel, in stable ID order).
/// Returns the number of overlapping pairs corrected, whose bodies it marks
/// in `moved`.
fn solve_pairs(
    ids: &[u32],
    bodies: &mut [Body],
    moved: &mut [bool],
    pairs: &[(u32, u32)],
    cfg: &CollisionConfig,
    contacts_out: &mut Vec<ContactView>,
    contact_limit: usize,
) -> u32 {
    let mut contacts = 0;
    for &(ia, ib) in pairs {
        let (ia, ib) = (ia as usize, ib as usize);
        let (a, b) = {
            if ia < ib {
                let (left, right) = bodies.split_at_mut(ib);
                (&mut left[ia], &mut right[0])
            } else {
                let (left, right) = bodies.split_at_mut(ia);
                (&mut left[ib], &mut right[0])
            }
        };
        let mut dx = b.pos.x - a.pos.x;
        let mut dy = b.pos.y - a.pos.y;
        let rsum = a.radius + b.radius;
        let d2 = dx * dx + dy * dy;
        if d2 >= rsum * rsum {
            continue;
        }
        let mut d = ae_math::sqrt(d2);
        if d <= 1e-6 {
            // Deterministic fallback normal based on stable IDs.
            let sign = if ids[ia] < ids[ib] { 1.0 } else { -1.0 };
            dx = sign;
            dy = 0.0;
            d = 1.0;
        } else {
            dx /= d;
            dy /= d;
        }
        // Each pass removes only part of an overlap, so without a floor a
        // pair at rest would shrink its overlap forever, nudging positions
        // by float rounding every tick.
        let overlap = rsum - d;
        if overlap <= rsum * OVERLAP_SLOP {
            continue;
        }
        contacts += 1;
        (moved[ia], moved[ib]) = (true, true);
        let correction = overlap * cfg.correction * 0.5;
        a.pos.x -= dx * correction;
        a.pos.y -= dy * correction;
        b.pos.x += dx * correction;
        b.pos.y += dy * correction;
        let rvx = b.vel.x - a.vel.x;
        let rvy = b.vel.y - a.vel.y;
        let vn = rvx * dx + rvy * dy;
        if vn < 0.0 {
            let impulse = -(1.0 + cfg.restitution) * vn * 0.5;
            a.vel.x -= impulse * dx;
            a.vel.y -= impulse * dy;
            b.vel.x += impulse * dx;
            b.vel.y += impulse * dy;
        }
        if contacts_out.len() < contact_limit {
            let px = (a.pos.x + b.pos.x) * 0.5;
            let py = (a.pos.y + b.pos.y) * 0.5;
            contacts_out.push(ContactView {
                a: ids[ia],
                b: ids[ib],
                x: px,
                y: py,
            });
        }
    }
    contacts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tile_reads_what_the_cells_read() {
        for level in [None, Some(80)] {
            let t = crate::nav::base::tests::rough(8, level);
            let g = &t.geom;
            for m in [Medium::ANY, Medium::land(30), Medium::ship(20), Medium::HOVER] {
                for y in 0..g.cells_y {
                    for x in 0..g.cells_x {
                        let tile = t.ground.tile(x >> PAGE_SHIFT, y >> PAGE_SHIFT);
                        assert_eq!(
                            open_in_tile(&tile, x, y, &m),
                            t.open_for(x, y, &m),
                            "{level:?} {m:?} ({x}, {y})"
                        );
                    }
                }
            }
        }
    }
    use crate::rng::Rng;

    /// The step as it is described: every body twice through both passes over
    /// the obstacles, and each pair of bodies tested.
    fn plain_step(
        ids: &[u32],
        bodies: &mut [Body],
        terrain: &Terrain,
        media: BodyMedia<'_>,
        dt: f32,
        substeps: u32,
        contacts_out: &mut Vec<ContactView>,
    ) -> (u32, u32) {
        let cfg = CollisionConfig::default();
        let (mut walls, mut contacts) = (0, 0);
        let pass = |bodies: &mut [Body]| -> u32 {
            let each = bodies.iter_mut().enumerate();
            each.map(|(i, b)| {
                push_out(b, terrain, media.of(i), cfg.restitution) + push_out(b, terrain, media.of(i), cfg.restitution)
            })
            .sum()
        };
        for _ in 0..substeps {
            for b in bodies.iter_mut() {
                b.pos = b.pos.add(b.vel.scaled(dt));
            }
            walls += pass(bodies);
            let mut pairs = Vec::new();
            for i in 0..bodies.len() {
                for j in 0..bodies.len() {
                    let (a, b) = (&bodies[i], &bodies[j]);
                    let (rr, dx, dy) = (a.radius + b.radius, a.pos.x - b.pos.x, a.pos.y - b.pos.y);
                    if ids[i] < ids[j] && dx * dx + dy * dy <= rr * rr {
                        pairs.push((i as u32, j as u32));
                    }
                }
            }
            pairs.sort_unstable_by_key(|p| (ids[p.0 as usize], ids[p.1 as usize]));
            for _ in 0..cfg.solver_iterations {
                let moved = &mut vec![false; bodies.len()];
                contacts += solve_pairs(ids, bodies, moved, &pairs, &cfg, contacts_out, 1000);
            }
            walls += pass(bodies);
        }
        (walls, contacts)
    }

    /// The collider leaves out passes that change nothing: its result is the
    /// plain step's to the bit, over ticks in which bodies run into walls, the
    /// map's edges and each other.
    #[test]
    fn a_step_is_what_the_plain_one_gives() {
        let mut rng = Rng::new(11);
        let media = [Medium::ANY, Medium::land(30), Medium::ship(20), Medium::HOVER];
        for level in [None, Some(80)] {
            let terrain = crate::nav::base::tests::rough(8, level);
            let (w, h) = (terrain.geom.world_width(), terrain.geom.world_height());
            // Crowded about one place, and over the edges.
            let start: Vec<Body> = (0..1300)
                .map(|i| {
                    let (x, y) = match i % 3 {
                        0 => (rng.range(0.3 * w, 0.4 * w), rng.range(0.3 * h, 0.4 * h)),
                        1 => (rng.range(0.0, w), rng.range(0.0, 20.0)),
                        _ => (rng.range(-5.0, w + 5.0), rng.range(-5.0, h + 5.0)),
                    };
                    Body {
                        pos: WorldPos::new(x, y),
                        vel: WorldPos::new(rng.range(-90.0, 90.0), rng.range(-90.0, 90.0)),
                        radius: rng.range(1.0, 6.0),
                        pass: None,
                    }
                })
                .collect();
            let class_of: Vec<u8> = start.iter().map(|_| (rng.next_u32() % 4) as u8).collect();
            let media = BodyMedia {
                media: &media,
                class_of: &class_of,
            };
            let ascending: Vec<u32> = (1..=start.len() as u32).collect();
            let shuffled: Vec<u32> = ascending.iter().map(|i| i * 7919 % 10007).collect();
            for (ids, threads, substeps) in [
                (&ascending, 1, 1),
                (&shuffled, 4, 1),
                (&ascending, 4, 3),
                (&shuffled, 1, 2),
            ] {
                let par = Par::new(threads);
                let mut collider = Collider::new();
                let (mut bodies, mut plain) = (start.clone(), start.clone());
                let (mut walls, mut contacts) = (0, 0);
                for tick in 0..6 {
                    let (mut seen, mut plain_seen) = (Vec::new(), Vec::new());
                    let dt = 1.0 / 30.0 / substeps as f32;
                    let cfg = CollisionConfig::default();
                    let stats = collider.step_in_media(
                        ids,
                        &mut bodies,
                        &terrain,
                        Some(media),
                        None,
                        &cfg,
                        dt,
                        substeps,
                        &par,
                        &mut seen,
                        1000,
                    );
                    let want = plain_step(ids, &mut plain, &terrain, media, dt, substeps, &mut plain_seen);
                    let bits = |b: &Body| [b.pos.x, b.pos.y, b.vel.x, b.vel.y].map(f32::to_bits);
                    let case = format!("{level:?}, {threads} threads, {substeps} substeps, tick {tick}");
                    assert!(bodies.iter().map(bits).eq(plain.iter().map(bits)), "{case}");
                    assert_eq!((stats.obstacle_contacts, stats.contacts), want, "{case}");
                    let views = |c: &ContactView| (c.a, c.b, c.x.to_bits(), c.y.to_bits());
                    assert!(seen.iter().map(views).eq(plain_seen.iter().map(views)), "{case}");
                    (walls, contacts) = (walls + want.0, contacts + want.1);
                }
                assert!(walls > 1000 && contacts > 1000, "{walls} {contacts}");
            }
        }
    }

    /// The grid search finds exactly the overlapping pairs, in ID
    /// order, for ascending and shuffled IDs and any thread count, across
    /// repeated calls (which reuse the buffers).
    #[test]
    fn broadphase_matches_brute_force() {
        let mut rng = Rng::new(7);
        let mut bodies: Vec<Body> = (0..3000)
            .map(|_| Body {
                pos: WorldPos::new(rng.range(0.0, 400.0), rng.range(0.0, 300.0)),
                vel: WorldPos::ZERO,
                radius: rng.range(1.5, 4.5),
                pass: None,
            })
            .collect();
        let max_radius = bodies.iter().fold(0.0, |m: f32, b| m.max(b.radius));
        let ascending: Vec<u32> = (1..=bodies.len() as u32).collect();
        let mut shuffled = ascending.clone();
        for i in (1..shuffled.len()).rev() {
            shuffled.swap(i, rng.next_u32() as usize % (i + 1));
        }
        for ids in [&ascending, &shuffled] {
            for threads in [1, 4] {
                let par = Par::new(threads);
                let mut bp = Broadphase::default();
                for round in 0..3 {
                    if round > 0 {
                        for b in &mut bodies {
                            b.pos = WorldPos::new(
                                (b.pos.x + rng.range(-3.0, 3.0)).clamp(0.0, 400.0),
                                (b.pos.y + rng.range(-3.0, 3.0)).clamp(0.0, 300.0),
                            );
                        }
                    }
                    let mut expected = Vec::new();
                    for a in 0..bodies.len() {
                        for b in a + 1..bodies.len() {
                            let rr = bodies[a].radius + bodies[b].radius;
                            let (dx, dy) = (bodies[a].pos.x - bodies[b].pos.x, bodies[a].pos.y - bodies[b].pos.y);
                            if dx * dx + dy * dy <= rr * rr {
                                expected.push(if ids[a] < ids[b] {
                                    (ids[a], ids[b])
                                } else {
                                    (ids[b], ids[a])
                                });
                            }
                        }
                    }
                    expected.sort_unstable();
                    let (pairs, _) = bp.pairs(ids, &bodies, max_radius, &par);
                    let got: Vec<(u32, u32)> = pairs.iter().map(|&(a, b)| (ids[a as usize], ids[b as usize])).collect();
                    assert!(!expected.is_empty());
                    assert_eq!(got, expected, "threads {threads}, round {round}");
                }
            }
        }
    }
}
