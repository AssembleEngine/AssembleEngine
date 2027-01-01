//! Movement profiles, clearance-aware traversal, edge costs, and the
//! deterministic single-level A*/Dijkstra reference solver.
use crate::math::{CellPos, NEIGHBORS8};
use crate::terrain::{Medium, Terrain};
use ae_ground::page::{in_page, Page, PAGE, PAGE_SHIFT};
use ae_ground::version::{CellSlope, CellSteep, GroundVersion, Tile, CM_PER_DM};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

pub const INF_COST: u64 = u64::MAX;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct MovementProfile {
    pub id: u8,
    pub name: String,
    /// Conservative clearance radius in navigation cells. A path is valid only
    /// where this entire square is empty and slope-passable.
    pub clearance_cells: i32,
    /// Steepest ground it climbs: the most (decimetres) two corners of one
    /// cell may differ.
    pub max_slope: i16,
    pub unit_radius: f32,
    pub base_speed: f32,
    /// Water depths the unit may enter (default: anything not an obstacle).
    #[serde(default)]
    pub medium: Medium,
    /// It goes through an obstacle whose strength is lower than this, and
    /// around any other (`crate::obstacles`).
    #[serde(default)]
    pub crush: u32,
}

impl MovementProfile {
    /// Whether a unit may stand in cell `c` and be routed from it: the square
    /// of its clearance around `c` is on the map, open to its medium and no
    /// steeper than it climbs. As [`ProfileGrid`] has the cell, obstacles apart.
    pub fn fits(&self, terrain: &Terrain, c: CellPos) -> bool {
        let (g, r) = (&terrain.geom, self.clearance_cells.max(0));
        let inside = c.x >= r && c.y >= r && c.x < g.cells_x - r && c.y < g.cells_y - r;
        inside
            && (c.y - r..=c.y + r).all(|y| {
                let mut cells = RowCursor::new(&terrain.ground, y);
                (c.x - r..=c.x + r).all(|x| self.open(terrain, &mut cells, x))
            })
    }

    /// [`ProfileGrid::base_ok`].
    #[inline]
    fn open(&self, terrain: &Terrain, cells: &mut RowCursor<'_>, x: i32) -> bool {
        let cell = cells.at(x);
        let m = &self.medium;
        // A dry map's cells have depth 0: nothing to read.
        let depth = match terrain.has_water() {
            true => (terrain.water_level() as i32 - cell.bed() as i32).max(0) as i16,
            false => 0,
        };
        let steep = cell.steep();
        let steep = if m.on_surface() { steep.surface } else { steep.bed };
        !cell.blocked() && m.allows(depth) && steep as i32 <= self.max_slope as i32 * CM_PER_DM
    }
}

/// Largest random radius factor applied to a profile's nominal radius at
/// spawn (radii vary by ±8%).
pub const RADIUS_JITTER_MAX: f32 = 1.08;

/// Smallest clearance (cells) that keeps a circle of `radius` world units,
/// centred anywhere in its cell's centre region, clear of blocked cells.
pub fn min_clearance_cells(radius: f32, cell_size: f32) -> i32 {
    ae_math::ceil((radius / cell_size) - 0.5).max(0.0) as i32
}

pub fn default_profiles(cell_size: f32) -> Vec<MovementProfile> {
    profiles_for(cell_size, 1.0)
}

/// Movement profiles for a cell size and radius scale. Clearance is the
/// larger of the profile's design value (heavies need wider gaps) and the
/// physical minimum for its largest body, so a cell path is always wide
/// enough for the unit that follows it.
pub fn profiles_for(cell_size: f32, radius_scale: f32) -> Vec<MovementProfile> {
    let light_radius = (cell_size * 0.34).max(1.6) * radius_scale;
    let heavy_radius = (cell_size * 0.52).max(2.6) * radius_scale;
    let clearance = |design: i32, r: f32| design.max(min_clearance_cells(r * RADIUS_JITTER_MAX, cell_size));
    vec![
        MovementProfile {
            id: 0,
            name: "Scout".into(),
            clearance_cells: clearance(1, light_radius),
            max_slope: 135,
            unit_radius: light_radius,
            base_speed: cell_size * 14.0,
            medium: Medium::ANY,
            crush: 0,
        },
        MovementProfile {
            id: 1,
            name: "Heavy".into(),
            clearance_cells: clearance(2, heavy_radius),
            max_slope: 95,
            unit_radius: heavy_radius,
            base_speed: cell_size * 10.0,
            medium: Medium::ANY,
            crush: 0,
        },
    ]
}

/// Deepest water (decimetres) the land profiles of [`water_profiles`] ford.
pub const FORD_DEPTH: i16 = 20;
/// Shallowest water (decimetres) the ship profile of [`water_profiles`] sails.
pub const SHIP_DRAFT: i16 = 30;

/// pathsim's two land profiles (now fording up to `FORD_DEPTH`) plus a ship,
/// a hovercraft and an amphibious profile, ids 0..=4 in that order. For maps
/// with water (`WaterMode::Surface`).
pub fn water_profiles(cell_size: f32) -> Vec<MovementProfile> {
    let mut out = profiles_for(cell_size, 1.0);
    for p in &mut out {
        p.medium = Medium::land(FORD_DEPTH);
    }
    let clearance = |design: i32, r: f32| design.max(min_clearance_cells(r * RADIUS_JITTER_MAX, cell_size));
    let ship_radius = (cell_size * 0.62).max(3.2);
    let hover_radius = (cell_size * 0.40).max(2.0);
    let amphibious_radius = (cell_size * 0.48).max(2.4);
    out.push(MovementProfile {
        id: 2,
        name: "Ship".into(),
        clearance_cells: clearance(2, ship_radius),
        max_slope: 60,
        unit_radius: ship_radius,
        base_speed: cell_size * 9.0,
        medium: Medium::ship(SHIP_DRAFT),
        crush: 0,
    });
    out.push(MovementProfile {
        id: 3,
        name: "Hover".into(),
        clearance_cells: clearance(1, hover_radius),
        max_slope: 110,
        unit_radius: hover_radius,
        base_speed: cell_size * 13.0,
        medium: Medium::HOVER,
        crush: 0,
    });
    out.push(MovementProfile {
        id: 4,
        name: "Amphibious".into(),
        clearance_cells: clearance(1, amphibious_radius),
        max_slope: 110,
        unit_radius: amphibious_radius,
        base_speed: cell_size * 9.0,
        medium: Medium::AMPHIBIOUS,
        crush: 0,
    });
    out
}

/// Clearance/slope-filtered passability for one movement profile.
///
/// Connectivity is not stored per cell here: components are derived from the
/// sector-region graph in `hierarchy`, which can be repaired locally.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ProfileGrid {
    pub profile: MovementProfile,
    pub passable: Vec<u8>,
    /// Number of passable cells, kept up to date by `recompute_rect`.
    pub passable_count: usize,
    /// Lower bound of `move_cost` over open cells, used by the heuristic. A
    /// local repair only ever lowers it, so it stays admissible.
    pub min_cost: u8,
}

impl ProfileGrid {
    pub fn build(terrain: &Terrain, profile: &MovementProfile) -> Self {
        let g = &terrain.geom;
        let mut grid = Self {
            profile: profile.clone(),
            passable: vec![0u8; terrain.len()],
            passable_count: 0,
            min_cost: u8::MAX,
        };
        grid.recompute_rect(terrain, 0, 0, g.cells_x - 1, g.cells_y - 1);
        if grid.min_cost == u8::MAX {
            grid.min_cost = 1;
        }
        grid
    }

    /// How far from a changed cell passability can change: a blocked cell
    /// takes its corners out of the steepness of the eight around it
    /// ([`CellSteep`]), then clearance widens the
    /// influence by `clearance_cells`.
    pub fn influence_margin(&self) -> i32 {
        self.profile.clearance_cells.max(0) + 1
    }

    /// Recompute passability for every cell in the inclusive rect. A cell is
    /// passable only when the whole (2r+1)^2 square around it is open,
    /// slope-passable and inside the map: deliberately conservative for
    /// circular bodies. The obstacles then close cells of their own
    /// ([`crate::obstacles::Obstacles::close_cells`]), after the squares: they count the
    /// unit's width themselves.
    pub fn recompute_rect(&mut self, terrain: &Terrain, x0: i32, y0: i32, x1: i32, y1: i32) {
        let g = &terrain.geom;
        let r = self.profile.clearance_cells.max(0);
        let x0 = x0.max(0);
        let y0 = y0.max(0);
        let x1 = x1.min(g.cells_x - 1);
        let y1 = y1.min(g.cells_y - 1);
        if x0 > x1 || y0 > y1 {
            return;
        }
        // base_ok over the rect expanded by r (clamped), then a summed-area
        // table over that window.
        let wx0 = (x0 - r).max(0);
        let wy0 = (y0 - r).max(0);
        let wx1 = (x1 + r).min(g.cells_x - 1);
        let wy1 = (y1 + r).min(g.cells_y - 1);
        let ww = (wx1 - wx0 + 1) as usize;
        let wh = (wy1 - wy0 + 1) as usize;
        let mut integral = vec![0u32; (ww + 1) * (wh + 1)];
        for yy in 0..wh {
            let y = wy0 + yy as i32;
            let mut cells = RowCursor::new(&terrain.ground, y);
            let mut row = 0u32;
            for xx in 0..ww {
                let x = wx0 + xx as i32;
                let ok = self.base_ok(terrain, &mut cells, x);
                if ok {
                    self.min_cost = self
                        .min_cost
                        .min(terrain.move_cost[(y * g.cells_x + x) as usize].max(1));
                }
                row += (!ok) as u32;
                integral[(yy + 1) * (ww + 1) + xx + 1] = integral[yy * (ww + 1) + xx + 1] + row;
            }
        }
        for y in y0..=y1 {
            for x in x0..=x1 {
                let i = (y * g.cells_x + x) as usize;
                let inside = x - r >= 0 && y - r >= 0 && x + r < g.cells_x && y + r < g.cells_y;
                let before = self.passable[i] as usize;
                if !inside {
                    self.passable[i] = 0;
                    self.passable_count -= before;
                    continue;
                }
                let ax = (x - r - wx0) as usize;
                let ay = (y - r - wy0) as usize;
                let bx = (x + r - wx0) as usize + 1;
                let by = (y + r - wy0) as usize + 1;
                let bad = integral[by * (ww + 1) + bx] + integral[ay * (ww + 1) + ax]
                    - integral[ay * (ww + 1) + bx]
                    - integral[by * (ww + 1) + ax];
                self.passable[i] = (bad == 0) as u8;
                self.passable_count = self.passable_count - before + self.passable[i] as usize;
            }
        }
        if let Some(o) = &terrain.obstacles {
            let (radius, crush) = (self.profile.unit_radius, self.profile.crush);
            let (passable, count) = (&mut self.passable, &mut self.passable_count);
            o.close_cells(g.cell_size, radius, crush, (x0, y0, x1, y1), |x, y| {
                *count -= std::mem::take(&mut passable[(y * g.cells_x + x) as usize]) as usize;
            });
        }
    }

    /// Whether cell `x` of `cells`' row is open to the profile's medium and
    /// its steepest way within the profile's slope limit. Surface movers
    /// measure it on the water surface; ground movers on the ground.
    #[inline]
    fn base_ok(&self, terrain: &Terrain, cells: &mut RowCursor<'_>, x: i32) -> bool {
        self.profile.open(terrain, cells, x)
    }

    #[inline]
    pub fn is_passable(&self, terrain: &Terrain, c: CellPos) -> bool {
        if !terrain.geom.in_bounds(c) {
            return false;
        }
        self.passable[terrain.geom.cell_index(c)] != 0
    }
}

#[inline]
pub fn step_base(dx: i32, dy: i32) -> u64 {
    if dx != 0 && dy != 0 {
        14
    } else {
        10
    }
}

/// One row of a ground version, read a page at a time: the cursor keeps
/// the page it last read and moves to the next only when a read crosses a
/// page seam.
pub(crate) struct RowCursor<'a> {
    ground: &'a GroundVersion,
    y: i32,
    px: i32,
    page: Option<Tile<'a>>,
}

/// A cell of a [`RowCursor`]'s row: each part is read when asked for.
pub(crate) struct CellAt<'c, 'a> {
    page: &'c Tile<'a>,
    k: usize,
}

impl CellAt<'_, '_> {
    #[inline(always)]
    fn bed(&self) -> i16 {
        self.page.bed[self.k]
    }
    #[inline(always)]
    fn blocked(&self) -> bool {
        self.page.blocked[self.k] != 0
    }
    #[inline(always)]
    fn steep(&self) -> CellSteep {
        self.page.steep[self.k]
    }
}

impl<'a> RowCursor<'a> {
    pub(crate) fn new(ground: &'a GroundVersion, y: i32) -> Self {
        Self {
            ground,
            y,
            px: i32::MIN,
            page: None,
        }
    }

    /// The on-map cell (x, y).
    #[inline(always)]
    pub(crate) fn at(&mut self, x: i32) -> CellAt<'_, 'a> {
        let px = x >> PAGE_SHIFT;
        if px != self.px {
            self.px = px;
            self.page = None;
        }
        let (ground, py) = (self.ground, self.y >> PAGE_SHIFT);
        CellAt {
            page: self.page.get_or_insert_with(|| ground.tile(px, py)),
            k: in_page(x, self.y),
        }
    }
}

/// What an edge's climb is measured on: the slopes of an on-map cell.
pub trait Slopes {
    fn slope(&self, x: i32, y: i32) -> CellSlope;
}

impl Slopes for Terrain {
    #[inline(always)]
    fn slope(&self, x: i32, y: i32) -> CellSlope {
        self.ground.cell_slope(x, y)
    }
}

/// The slopes inside one sector that is exactly one page of the ground
/// (`sector_cells == PAGE`): one page resolved once, so an edge with both
/// ends in the sector reads its cells without finding their page.
#[derive(Clone, Copy)]
pub struct SectorView<'a> {
    slopes: &'a Page<CellSlope>,
    x0: i32,
    y0: i32,
}

impl<'a> SectorView<'a> {
    /// The view of the sector whose cells are `x0..x1` by `y0..y1`, when
    /// the map's sectors are pages and the sector is on the map; `None`
    /// otherwise (the caller reads through the terrain).
    pub fn of(terrain: &'a Terrain, x0: i32, y0: i32, x1: i32, y1: i32) -> Option<Self> {
        let g = &terrain.geom;
        if g.sector_cells != PAGE || x0 >= x1 || y0 >= y1 || x0 < 0 || y0 < 0 || x0 >= g.cells_x || y0 >= g.cells_y {
            return None;
        }
        debug_assert!(x0 % PAGE == 0 && y0 % PAGE == 0 && x1 - x0 <= PAGE && y1 - y0 <= PAGE);
        let t = terrain.ground.tile(x0 >> PAGE_SHIFT, y0 >> PAGE_SHIFT);
        Some(Self {
            slopes: t.slopes,
            x0,
            y0,
        })
    }
}

impl Slopes for SectorView<'_> {
    #[inline(always)]
    fn slope(&self, x: i32, y: i32) -> CellSlope {
        debug_assert!(x >= self.x0 && y >= self.y0 && x < self.x0 + PAGE && y < self.y0 + PAGE);
        self.slopes[in_page(x, y)]
    }
}

#[inline]
pub fn traversal_cost_units(terrain: &Terrain, from: CellPos, dx: i32, dy: i32) -> u64 {
    traversal_cost_in(terrain, terrain, from, dx, dy)
}

/// Added to a step's cost per decimetre it climbs.
pub(crate) const CLIMB_COST: u32 = 3;

/// [`traversal_cost_units`] with the climb read from `slopes`, which must
/// hold both ends of the edge.
#[inline]
pub fn traversal_cost_in<S: Slopes + ?Sized>(terrain: &Terrain, slopes: &S, from: CellPos, dx: i32, dy: i32) -> u64 {
    let (a, b) = (from, CellPos::new(from.x + dx, from.y + dy));
    step_cost(
        StepCell::at(terrain, slopes, a),
        StepCell::at(terrain, slopes, b),
        dx,
        dy,
    )
}

/// What a step reads of a cell: its terrain cost and its slopes.
#[derive(Clone, Copy)]
pub struct StepCell {
    cost: u8,
    slope: CellSlope,
}

impl StepCell {
    #[inline(always)]
    pub fn at<S: Slopes + ?Sized>(terrain: &Terrain, slopes: &S, c: CellPos) -> Self {
        Self {
            cost: terrain.move_cost[terrain.geom.cell_index(c)],
            slope: slopes.slope(c.x, c.y),
        }
    }
}

/// The cost of the step `(dx, dy)` from cell `a` to its neighbour `b`.
///
/// A step costs the mean of its two cells' terrain costs over its length,
/// and what it climbs: the two cells' slopes in its direction, half a step
/// over each. They are the slopes of what a unit stands on there, the water
/// surface over water, the same for every profile.
#[inline(always)]
pub fn step_cost(a: StepCell, b: StepCell, dx: i32, dy: i32) -> u64 {
    let base = ((a.cost as u64 + b.cost as u64) / 2).max(1);
    let (a, b) = (a.slope, b.slope);
    // Twice the climb, centimetres.
    let climb = (a.x as i32 + b.x as i32) * dx + (a.y as i32 + b.y as i32) * dy;
    // Downhill is not made cheaper, so that the octile heuristic remains
    // admissible for all directed edges.
    base * step_base(dx, dy) + (climb.max(0) as u32 * CLIMB_COST / (2 * CM_PER_DM as u32)) as u64
}

pub fn diagonal_corner_ok(passable: impl Fn(i32, i32) -> bool, x: i32, y: i32, dx: i32, dy: i32) -> bool {
    if dx == 0 || dy == 0 {
        return true;
    }
    passable(x + dx, y) && passable(x, y + dy)
}

pub fn octile_heuristic(dx: i32, dy: i32, min_cost: u8) -> u64 {
    let dx = dx.unsigned_abs();
    let dy = dy.unsigned_abs();
    let (lo, hi) = if dx < dy { (dx, dy) } else { (dy, dx) };
    (hi as u64 * 10 + lo as u64 * 4) * min_cost.max(1) as u64
}

#[derive(Clone, Copy, Debug)]
struct OpenNode {
    f: u64,
    h: u64,
    g: u64,
    cell: u32,
}
impl PartialEq for OpenNode {
    fn eq(&self, o: &Self) -> bool {
        self.f == o.f && self.h == o.h && self.g == o.g && self.cell == o.cell
    }
}
impl Eq for OpenNode {}
impl PartialOrd for OpenNode {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for OpenNode {
    fn cmp(&self, o: &Self) -> Ordering {
        // BinaryHeap is a max heap: reverse all comparisons.
        o.f.cmp(&self.f)
            .then_with(|| o.h.cmp(&self.h))
            .then_with(|| o.g.cmp(&self.g))
            .then_with(|| o.cell.cmp(&self.cell))
    }
}

#[derive(Clone, Debug)]
pub struct CellPath {
    pub cells: Vec<CellPos>,
    pub cost: u64,
    pub expansions: u32,
}

/// Deterministic reference A*. `zero_heuristic` turns it into Dijkstra.
/// Directed edge costs, diagonal corner rules and profile clearance are all
/// shared with the scalable navigator.
pub fn astar(
    terrain: &Terrain,
    grid: &ProfileGrid,
    start: CellPos,
    goal: CellPos,
    zero_heuristic: bool,
) -> Option<CellPath> {
    astar_impl(terrain, grid, start, goal, zero_heuristic, u32::MAX)
}

fn astar_impl(
    terrain: &Terrain,
    grid: &ProfileGrid,
    start: CellPos,
    goal: CellPos,
    zero_heuristic: bool,
    max_expansions: u32,
) -> Option<CellPath> {
    let g = &terrain.geom;
    if !g.in_bounds(start) || !g.in_bounds(goal) {
        return None;
    }
    if !grid.is_passable(terrain, start) || !grid.is_passable(terrain, goal) {
        return None;
    }
    let n = terrain.len();
    let mut dist = vec![u64::MAX; n];
    let mut parent = vec![u32::MAX; n];
    let si = g.cell_index(start);
    let gi = g.cell_index(goal);
    dist[si] = 0;
    let h0 = if zero_heuristic {
        0
    } else {
        octile_heuristic(start.x - goal.x, start.y - goal.y, grid.min_cost)
    };
    let mut open = BinaryHeap::new();
    open.push(OpenNode {
        f: h0,
        h: h0,
        g: 0,
        cell: si as u32,
    });
    let mut expansions = 0u32;
    let passable = |x: i32, y: i32| -> bool {
        if !g.in_bounds(CellPos::new(x, y)) {
            return false;
        }
        grid.passable[(y * g.cells_x + x) as usize] != 0
    };
    while let Some(node) = open.pop() {
        let ci = node.cell as usize;
        if node.g != dist[ci] {
            continue;
        }
        if expansions >= max_expansions {
            return None;
        }
        expansions += 1;
        if ci == gi {
            let mut cells = Vec::new();
            let mut c = gi as u32;
            while c != u32::MAX {
                let cc = c as usize;
                cells.push(CellPos::new((cc as i32) % g.cells_x, (cc as i32) / g.cells_x));
                if c == si as u32 {
                    break;
                }
                c = parent[cc];
            }
            cells.reverse();
            return Some(CellPath {
                cells,
                cost: node.g,
                expansions,
            });
        }
        let cx = (ci as i32) % g.cells_x;
        let cy = (ci as i32) / g.cells_x;
        let from = CellPos::new(cx, cy);
        for &(dx, dy) in &NEIGHBORS8 {
            let nx = cx + dx;
            let ny = cy + dy;
            if !passable(nx, ny) {
                continue;
            }
            if !diagonal_corner_ok(passable, cx, cy, dx, dy) {
                continue;
            }
            let ni = (ny * g.cells_x + nx) as usize;
            let step = traversal_cost_units(terrain, from, dx, dy);
            let ng = node.g.saturating_add(step);
            if ng < dist[ni] {
                dist[ni] = ng;
                parent[ni] = ci as u32;
                let h = if zero_heuristic {
                    0
                } else {
                    octile_heuristic(nx - goal.x, ny - goal.y, grid.min_cost)
                };
                open.push(OpenNode {
                    f: ng.saturating_add(h),
                    h,
                    g: ng,
                    cell: ni as u32,
                });
            }
        }
    }
    None
}

/// Bounded A*: gives up (returns `None`) once `max_expansions` nodes have
/// been expanded. Used for individual fallback searches with a deterministic
/// work quota.
pub fn astar_bounded(
    terrain: &Terrain,
    grid: &ProfileGrid,
    start: CellPos,
    goal: CellPos,
    max_expansions: u32,
) -> Option<CellPath> {
    astar_impl(terrain, grid, start, goal, false, max_expansions)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::terrain::TestTerrain;

    fn profile() -> MovementProfile {
        MovementProfile {
            id: 0,
            name: "t".into(),
            clearance_cells: 0,
            max_slope: 1000,
            unit_radius: 0.4,
            base_speed: 10.0,
            medium: crate::terrain::Medium::ANY,
            crush: 0,
        }
    }

    #[test]
    fn diagonal_requires_both_ordinals() {
        let mut tt = TestTerrain::new(8, 8);
        tt.wall(3, 2, 3, 2);
        let t = tt.into_terrain(1);
        let grid = ProfileGrid::build(&t, &profile());
        let p = astar(&t, &grid, CellPos::new(2, 2), CellPos::new(4, 4), false).unwrap();
        // The solver must go around the blocked cell, never cut the corner.
        for w in p.cells.windows(2) {
            let (a, b) = (&w[0], &w[1]);
            if a.x != b.x && a.y != b.y {
                assert!(grid.passable[t.geom.cell_index(CellPos::new(b.x, a.y))] != 0);
                assert!(grid.passable[t.geom.cell_index(CellPos::new(a.x, b.y))] != 0);
            }
        }
    }

    #[test]
    fn heuristic_matches_dijkstra_on_small_random_costs() {
        use crate::rng::Rng;
        let mut tt = TestTerrain::new(24, 24);
        let mut rng = Rng::new(7);
        for y in 0..24 {
            for x in 0..24 {
                let i = (y * 24 + x) as usize;
                tt.cost[i] = rng.range_i32(6, 25) as u8;
                tt.height[i] = (rng.range_i32(0, 250)) as i16;
            }
        }
        let t = tt.into_terrain(3);
        let grid = ProfileGrid::build(&t, &profile());
        let a = astar(&t, &grid, CellPos::new(1, 1), CellPos::new(22, 21), false).unwrap();
        let d = astar(&t, &grid, CellPos::new(1, 1), CellPos::new(22, 21), true).unwrap();
        assert_eq!(a.cost, d.cost);
        assert!(a.expansions <= d.expansions);
    }

    #[test]
    fn uphill_is_more_expensive_than_downhill() {
        let mut tt = TestTerrain::new(10, 3);
        for y in 0..3 {
            for x in 0..10 {
                tt.height[x as usize + y * 10] = (x * 10) as i16;
            }
        }
        let t = tt.into_terrain(1);
        let grid = ProfileGrid::build(&t, &profile());
        let up = astar(&t, &grid, CellPos::new(1, 1), CellPos::new(8, 1), false).unwrap();
        let down = astar(&t, &grid, CellPos::new(8, 1), CellPos::new(1, 1), false).unwrap();
        assert!(up.cost > down.cost, "{} vs {}", up.cost, down.cost);
        assert_eq!(up.cells.len(), down.cells.len());
    }

    /// A 130 by 70 map (pages cut at both edges, seams at 64 and 128) of
    /// rough heights, scattered rocks and costs; flooded at `level` when
    /// given.
    pub(crate) fn rough(sector: i32, level: Option<i16>) -> Terrain {
        use crate::rng::Rng;
        let (w, h) = (130, 70);
        let mut tt = TestTerrain::new(w, h);
        tt.geom = crate::math::WorldGeometry::new(w, h, 1.0, sector);
        let mut rng = Rng::new(0x5EED);
        for i in 0..(w * h) as usize {
            tt.height[i] = rng.range_i32(0, 160) as i16;
            tt.cost[i] = rng.range_i32(6, 25) as u8;
            tt.blocked[i] = (rng.range_i32(0, 9) == 0) as u8;
        }
        let mut cells = tt.into_cells(5);
        if let Some(level) = level {
            cells.flood(level);
        }
        cells.finish()
    }

    fn profiles() -> Vec<MovementProfile> {
        let media = [
            Medium::ANY,
            Medium::land(30),
            Medium::ship(20),
            Medium::HOVER,
            Medium::AMPHIBIOUS,
        ];
        let mut out = Vec::new();
        for (k, m) in media.into_iter().enumerate() {
            for (clearance, slope) in [(0, 40), (2, 90)] {
                out.push(MovementProfile {
                    id: k as u8,
                    medium: m,
                    clearance_cells: clearance,
                    max_slope: slope,
                    ..profile()
                });
            }
        }
        out
    }

    /// A cell is passable where its medium may be and no two of its corners
    /// that touch no rock differ by more than the limit, on the water for
    /// surface movers.
    #[test]
    fn cells_are_open_where_their_corners_are_level_enough() {
        for level in [None, Some(80)] {
            let t = rough(8, level);
            let (g, v) = (&t.geom, &t.ground);
            for p in profiles() {
                let grid = ProfileGrid::build(&t, &p);
                let mut open = 0;
                for y in 0..g.cells_y {
                    let mut cells = RowCursor::new(v, y);
                    for x in 0..g.cells_x {
                        let corners: Vec<i32> = [(x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)]
                            .into_iter()
                            .filter(|&(cx, cy)| v.corner_open(cx, cy))
                            .map(|(cx, cy)| ae_ground::version::centimetres(v.corner(cx, cy)))
                            .map(|h| {
                                if p.medium.on_surface() {
                                    h.max(v.water_level as i32 * 10)
                                } else {
                                    h
                                }
                            })
                            .collect();
                        let level_enough = corners
                            .iter()
                            .all(|a| corners.iter().all(|b| a - b <= p.max_slope as i32 * 10));
                        let want = t.open_for(x, y, &p.medium) && level_enough;
                        open += want as usize;
                        assert_eq!(
                            grid.base_ok(&t, &mut cells, x),
                            want,
                            "{level:?} {:?} ({x}, {y})",
                            p.medium
                        );
                    }
                }
                // Ships have nowhere to go on a dry map.
                let sails = level.is_some() || p.medium.min_depth == 0;
                assert_eq!(open > 100, sails, "{level:?} {:?}: {open} open cells", p.medium);
            }
        }
    }

    #[test]
    fn a_repaired_rect_matches_a_full_build() {
        for level in [None, Some(80)] {
            let t = rough(8, level);
            for p in profiles() {
                let full = ProfileGrid::build(&t, &p);
                for y in -1..=t.geom.cells_y {
                    for x in -1..=t.geom.cells_x {
                        let c = CellPos::new(x, y);
                        assert_eq!(
                            p.fits(&t, c),
                            full.is_passable(&t, c),
                            "{level:?} {:?} {x},{y}",
                            p.medium
                        );
                    }
                }
                // Rects across the page seams, at the map's edges and inside
                // one page, recomputed over a grid that starts all closed.
                for (x0, y0, x1, y1) in [
                    (60, 60, 70, 69),
                    (120, 0, 129, 5),
                    (0, 0, 0, 0),
                    (10, 10, 20, 20),
                    (63, 0, 64, 69),
                ] {
                    let mut part = full.clone();
                    for y in y0..=y1 {
                        for x in x0..=x1 {
                            let i = (y * t.geom.cells_x + x) as usize;
                            part.passable_count -= part.passable[i] as usize;
                            part.passable[i] = 0;
                        }
                    }
                    part.recompute_rect(&t, x0, y0, x1, y1);
                    assert_eq!(part.passable, full.passable, "{level:?} {:?} {x0},{y0}", p.medium);
                    assert_eq!(part.passable_count, full.passable_count);
                    assert_eq!(part.min_cost, full.min_cost);
                }
            }
        }
    }

    #[test]
    fn a_sector_view_reads_the_terrain_slopes() {
        for level in [None, Some(80)] {
            let t = rough(PAGE, level);
            let g = &t.geom;
            assert!(SectorView::of(&rough(32, level), 0, 0, 32, 32).is_none());
            for sy in 0..g.sectors_y() {
                for sx in 0..g.sectors_x() {
                    let (x0, y0, x1, y1) = g.sector_bounds(crate::math::SectorPos::new(sx, sy));
                    let v = SectorView::of(&t, x0, y0, x1, y1).expect("a sector is a page");
                    for y in y0..y1 {
                        for x in x0..x1 {
                            assert_eq!(v.slope(x, y), t.slope(x, y));
                            for &(dx, dy) in &NEIGHBORS8 {
                                let (nx, ny) = (x + dx, y + dy);
                                if nx < x0 || ny < y0 || nx >= x1 || ny >= y1 {
                                    continue;
                                }
                                let c = CellPos::new(x, y);
                                assert_eq!(
                                    traversal_cost_in(&t, &v, c, dx, dy),
                                    traversal_cost_units(&t, c, dx, dy)
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
