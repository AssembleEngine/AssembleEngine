//! How the ground a unit stands on changes how fast it goes: its terrain
//! type, and its slope in the direction of travel.
//!
//! A unit's `max_speed` is its top speed on ordinary level ground (a
//! terrain cost of 10). Elsewhere its top speed is that times its [`pace`](Footing::pace), the
//! inverse of what a step that way costs a path ([`traversal_cost_in`]), so
//! a path's cost is the time it takes: the cheapest path is the fastest.
//! Downhill is no faster, as it is no cheaper. Going up a slope a unit also
//! gathers speed more slowly, and going down it needs longer to lose it
//! ([`Footing::accel`]).
//!
//! Cost overlays (a danger to keep out of) steer paths only. Blocked cells,
//! which a unit may be pushed into, count as ordinary ground.
//!
//! [`traversal_cost_in`]: super::base::traversal_cost_in

use crate::math::WorldPos;
use crate::nav::base::CLIMB_COST;
use crate::terrain::Terrain;
use ae_ground::version::{CellSlope, CM_PER_DM};

/// The terrain cost of ordinary ground, tenths.
const ORDINARY: f32 = 10.0;
/// The least terrain cost that still makes a unit faster: a road's. A
/// cheaper cell only draws paths.
const FASTEST: f32 = 8.0;
/// The least share of its acceleration a slope leaves a unit.
const LEAST_GRIP: f32 = 0.25;
/// What a centimetre a cell of climb adds to the terrain cost: a level step
/// costs ten times its terrain cost, and a decimetre up [`CLIMB_COST`].
const CLIMB: f32 = CLIMB_COST as f32 / (10 * CM_PER_DM) as f32;

/// What a unit's cell does to its speed: its terrain type and its slopes.
/// Read once a tick for each unit.
#[derive(Clone, Copy, Debug, Default)]
pub struct Footing {
    cost: f32,
    slope: CellSlope,
}

impl Footing {
    /// The footing at `at`.
    #[inline]
    pub fn at(terrain: &Terrain, at: WorldPos) -> Self {
        let c = terrain.geom.world_to_cell(at);
        Self {
            cost: match terrain.type_cost(c) {
                255 => ORDINARY,
                c => (c as f32).max(FASTEST),
            },
            slope: terrain.ground.cell_slope(c.x, c.y),
        }
    }

    /// How much the ground rises along the unit vector `dir`, centimetres a
    /// cell.
    #[inline]
    fn rise(&self, dir: WorldPos) -> f32 {
        self.slope.x as f32 * dir.x + self.slope.y as f32 * dir.y
    }

    /// The share of its `max_speed` a unit can go at along the unit vector
    /// `dir`: up to 1.25 on a road, less on rough ground and uphill.
    #[inline]
    pub fn pace(&self, dir: WorldPos) -> f32 {
        ORDINARY / (self.cost + CLIMB * self.rise(dir).max(0.0))
    }

    /// A unit steers to go at `desired`, its `max_speed` or less: the same
    /// on this ground, at its [`pace`](Self::pace), and its top speed that
    /// way.
    #[inline]
    pub fn steer(&self, desired: WorldPos, max_speed: f32) -> (WorldPos, f32) {
        let speed = desired.length();
        if speed <= 1e-3 {
            return (desired, max_speed);
        }
        let top = max_speed * self.pace(desired.scaled(1.0 / speed));
        // At full speed (within rounding) it goes as fast as the ground
        // allows; one slowing down to stop only no faster.
        let full = speed >= max_speed * 0.999;
        let v = if full || speed > top { top } else { speed };
        (desired.scaled(v / speed), top)
    }

    /// The share of its acceleration a unit moving at `vel` has to change
    /// its velocity by `delta`: less to gather speed uphill and to lose it
    /// downhill, all of it otherwise.
    #[inline]
    pub fn accel(&self, vel: WorldPos, delta: WorldPos) -> f32 {
        if self.slope == CellSlope::default() {
            return 1.0;
        }
        // From rest it goes where it starts for.
        let (way, gathers) = match vel.length() > 1e-3 {
            true => (vel, vel.x * delta.x + vel.y * delta.y > 0.0),
            false => (delta, true),
        };
        let len = way.length();
        if len <= 1e-3 {
            return 1.0;
        }
        let up = self.rise(way.scaled(1.0 / len));
        let against = if gathers { up } else { -up };
        (ORDINARY / (ORDINARY + CLIMB * against.max(0.0))).max(LEAST_GRIP)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::CellPos;
    use crate::nav::base::traversal_cost_units;
    use crate::terrain::{TerrainPatch, TestTerrain};

    const E: WorldPos = WorldPos { x: 1.0, y: 0.0 };
    const W: WorldPos = WorldPos { x: -1.0, y: 0.0 };
    const S: WorldPos = WorldPos { x: 0.0, y: 1.0 };

    /// 40 by 20 cells of 1 unit rising 20 dm a cell along x; a terrain cost
    /// of 8, 10, 15 and 4 in bands of five rows.
    fn hill() -> Terrain {
        let mut t = TestTerrain::new(40, 20);
        for i in 0..20 * 40 {
            t.height[i] = 20 * (i % 40) as i16;
            t.cost[i] = [8, 10, 15, 4][i / 40 / 5];
        }
        t.into_terrain(1)
    }

    fn at(x: i32, y: i32) -> WorldPos {
        WorldPos::new(x as f32 + 0.5, y as f32 + 0.5)
    }

    /// Along, across and up the slope, a step's cost is its time at the
    /// unit's pace, down to a road's terrain cost.
    #[test]
    fn a_paths_cost_is_the_time_it_takes() {
        let t = hill();
        for (y, floor) in [(2, 8.0), (7, 10.0), (12, 15.0)] {
            for (dir, climb) in [(E, 6.0), (W, 0.0), (S, 0.0)] {
                let p = Footing::at(&t, at(20, y)).pace(dir);
                let step = traversal_cost_units(&t, CellPos::new(20, y), dir.x as i32, dir.y as i32);
                let time = 100.0 / p;
                assert!((time - step as f32).abs() <= 1.0, "row {y} {dir:?}: {time} for {step}");
                assert!((10.0 / p - (floor + climb)).abs() < 1e-4, "row {y} {dir:?}: {p}");
            }
        }
        assert_eq!(Footing::at(&t, at(20, 17)).pace(W), 1.25, "no faster than on a road");
    }

    /// A slope holds a unit back from gathering speed up it and losing it
    /// down it, and from nothing else.
    #[test]
    fn slopes_weaken_acceleration_up_and_braking_down() {
        let t = hill();
        let ground = Footing::at(&t, at(20, 7));
        let weak = 10.0 / 16.0;
        let (fwd, back) = (|d: WorldPos| d.scaled(5.0), |d: WorldPos| d.scaled(-5.0));
        assert_eq!(ground.accel(fwd(E), E), weak, "faster uphill");
        assert_eq!(ground.accel(fwd(E), W), 1.0, "braking uphill");
        assert_eq!(ground.accel(fwd(W), E), weak, "braking downhill");
        assert_eq!(ground.accel(fwd(W), W), 1.0, "faster downhill");
        assert_eq!(ground.accel(fwd(S), back(S)), 1.0, "along the slope");
        assert_eq!(ground.accel(WorldPos::ZERO, E), weak, "from rest, uphill");
        assert_eq!(ground.accel(WorldPos::ZERO, WorldPos::ZERO), 1.0);
    }

    /// An overlay changes what a path costs, not how fast a unit goes; a
    /// blocked cell counts as ordinary ground.
    #[test]
    fn overlays_and_rock_do_not_slow_a_unit() {
        let mut t = hill();
        let (p, rock) = (at(20, 12), at(30, 12));
        let before = Footing::at(&t, p).pace(W);
        let mut patch = TerrainPatch::new();
        patch.overlay.push((20, 12, 90));
        patch.push(crate::terrain::CellEdit {
            x: 30,
            y: 12,
            blocked: Some(true),
            height: None,
            lower: None,
            cost: None,
            material: None,
        });
        t.apply_patch(patch);
        assert_eq!(t.cost_at(CellPos::new(20, 12)), 105);
        assert_eq!(Footing::at(&t, p).pace(W), before);
        assert_eq!(Footing::at(&t, rock).pace(W), 1.0);
    }
}
