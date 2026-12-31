//! Units among obstacles: they keep out of the solid ones, find their way
//! round them, and go through those that give way; and pushed units
//! (`NavService::push`), which slide till friction or a wall stops them.

use ae_nav::math::{CellPos, WorldPos};
use ae_nav::nav::{default_profiles, MovementProfile};
use ae_nav::obstacles::{Obstacles, Shape};
use ae_nav::rng::Rng;
use ae_nav::service::{BodyColumns, CommandKind, CommandPayload, NavConfig, NavService, UnitSpec};
use ae_nav::terrain::TestTerrain;
use std::collections::BTreeSet;
use std::sync::Arc;

const CELL: f32 = 8.0;

/// A light class that goes through up to 59 and a heavy one through up to 399.
fn classes() -> Vec<MovementProfile> {
    let mut p = default_profiles(CELL);
    (p[0].unit_radius, p[0].crush) = (3.0, 60);
    (p[1].unit_radius, p[1].crush) = (5.0, 400);
    p
}

struct World {
    nav: NavService,
    obstacles: Obstacles,
    /// Ids of those gone, in the order they went.
    gone: Vec<u64>,
    pos: [Vec<f32>; 2],
    vel: [Vec<f32>; 2],
    radius: Vec<f32>,
}

impl World {
    fn new(cells: i32, threads: usize, obstacles: Vec<(Shape, u32)>, units: &[(f32, f32, u8)]) -> Self {
        let mut t = TestTerrain::new(cells, cells).into_terrain(1);
        t.geom.cell_size = CELL;
        let cfg = NavConfig {
            map_cells: cells,
            cell_size: CELL,
            worker_count: threads,
            nav_worker_count: 2,
            ..NavConfig::default()
        };
        let mut nav = NavService::with_terrain(cfg, t, classes());
        nav.cfg.repair_every_ms = 2000;
        let obstacles = Obstacles::new(obstacles);
        nav.set_obstacles(Arc::new(obstacles.clone()));
        let mut w = Self {
            nav,
            obstacles,
            gone: Vec::new(),
            pos: Default::default(),
            vel: Default::default(),
            radius: Vec::new(),
        };
        for (k, &(x, y, class)) in units.iter().enumerate() {
            let (radius, max_speed) = [(2.5, 26.0), (5.0, 16.0)][class as usize];
            w.nav.add_unit(
                k as u64 + 1,
                UnitSpec {
                    pos: WorldPos::new(x, y),
                    radius,
                    max_speed,
                    profile_id: class,
                },
            );
            for (v, at) in w.pos.iter_mut().zip([x, y]) {
                v.push(at);
            }
            w.vel.iter_mut().for_each(|v| v.push(0.0));
            w.radius.push(radius);
        }
        w
    }

    fn go(&mut self, id: u64, x: f32, y: f32) {
        self.nav.queue_command_at(CommandPayload {
            id,
            unit_ids: self.nav.units.iter().map(|u| u.id).collect(),
            kind: CommandKind::MoveTo,
            requested_point: WorldPos::new(x, y),
            corridor_tolerance_world: 48.0,
        });
    }

    /// A step, and the obstacles the units went through are gone after it.
    fn step(&mut self) {
        let ([px, py], [vx, vy]) = (&mut self.pos, &mut self.vel);
        self.nav.step(&mut BodyColumns {
            pos_x: px,
            pos_y: py,
            vel_x: vx,
            vel_y: vy,
            radius: &self.radius,
        });
        let crushed: Vec<u64> = self.nav.crushed().iter().map(|c| c.0).collect();
        if crushed.is_empty() {
            return;
        }
        let o = &self.obstacles;
        let hp = |(k, s): (usize, &Shape)| o.strength(k).filter(|_| !crushed.contains(&s.id));
        let next = o.with_strengths(o.shapes().iter().enumerate().map(hp));
        self.nav.set_obstacles(Arc::new(next.clone()));
        self.obstacles = next;
        self.gone.extend(crushed);
    }

    fn at(&self, i: usize) -> WorldPos {
        WorldPos::new(self.pos[0][i], self.pos[1][i])
    }

    /// How deep unit `i` is in an obstacle solid to it.
    fn depth(&self, i: usize) -> f32 {
        let crush = self.nav.profiles[self.nav.units[i].profile_id as usize].crush;
        let p = self.at(i);
        (self.obstacles.shapes().iter().enumerate())
            .filter(|&(k, _)| self.obstacles.strength(k).is_some_and(|hp| hp >= crush))
            .map(|(_, s)| s.radius + self.radius[i] - s.nearest(p).dist(p))
            .fold(0.0, f32::max)
    }
}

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

#[test]
fn a_unit_in_a_rock_is_put_beside_it() {
    let long = Shape {
        dir: WorldPos::new(0.6, 0.8),
        half: 9.0,
        ..disc(2, 400.0, 400.0, 2.0)
    };
    let mut w = World::new(
        96,
        1,
        vec![(disc(1, 100.0, 100.0, 4.0), 500), (long, 500)],
        &[(100.0, 100.0, 0), (405.0, 405.0, 1), (400.0, 400.0, 0)],
    );
    for _ in 0..3 {
        w.step();
    }
    for i in 0..3 {
        assert_eq!(w.depth(i), 0.0, "unit {i}");
    }
    assert!(w.at(0).dist(WorldPos::new(100.0, 100.0)) < 7.0 && w.gone.is_empty());
}

/// What gives way to the heavy unit is solid to the light one, and neither
/// slows nor turns the heavy one.
#[test]
fn a_crusher_goes_straight_through_and_the_light_one_around() {
    let tree = disc(7, 300.0, 204.0, 0.6);
    for (class, hp) in [(0, 120), (1, 120), (0, 59), (1, 400), (0, 60)] {
        let mut w = World::new(80, 1, vec![(tree, hp)], &[(204.0, 204.0, class)]);
        let mut free = World::new(80, 1, vec![], &[(204.0, 204.0, class)]);
        w.go(1, 396.0, 204.0);
        free.go(1, 396.0, 204.0);
        let mut aside = 0.0f32;
        for _ in 0..500 {
            w.step();
            free.step();
            aside = aside.max((w.pos[1][0] - 204.0).abs());
            assert!(w.depth(0) < 0.05, "class {class}, {hp}: {}", w.depth(0));
        }
        assert!(w.nav.units[0].arrived, "class {class}, {hp}");
        let crushes = hp < [60, 400][class as usize];
        assert_eq!(w.gone, if crushes { vec![7] } else { vec![] }, "class {class}, {hp}");
        if crushes {
            assert_eq!((w.pos.clone(), w.vel.clone()), (free.pos, free.vel));
        } else {
            assert!((1.0..9.0).contains(&aside), "class {class}, {hp}: {aside} m aside");
        }
    }
}

/// A row of trees with one wide gap: the routes lead through it.
#[test]
fn routes_go_round_a_row_of_trees() {
    let row: Vec<(Shape, u32)> = (0..107)
        .map(|k| (disc(k, k as f32 * 6.0 + 2.0, 320.0, 0.5), 120))
        .filter(|(s, _)| !(500.0..540.0).contains(&s.pos.x))
        .collect();
    // The row ends at the map's edges.
    let mut w = World::new(80, 2, row, &[(100.0, 200.0, 0), (116.0, 200.0, 0), (132.0, 200.0, 0)]);
    w.go(1, 100.0, 450.0);
    let mut crossed = BTreeSet::new();
    for _ in 0..2400 {
        let before: Vec<f32> = w.pos[1].clone();
        w.step();
        for (i, y) in before.iter().enumerate() {
            if *y < 320.0 && w.pos[1][i] >= 320.0 {
                assert!((494.0..542.0).contains(&w.pos[0][i]), "unit {i} at {:?}", w.at(i));
                crossed.insert(i);
            }
        }
    }
    assert_eq!(crossed.len(), 3);
    assert!(w.nav.units.iter().all(|u| u.arrived) && w.gone.is_empty());
}

/// A crowd of both classes through a field of rocks and trees of all sizes
/// and strengths: nobody gets stuck or ends in a rock, and the state is the
/// same on any number of threads.
#[test]
fn a_crowd_crosses_a_field_of_rocks_and_trees() {
    let mut rng = Rng::new(77);
    let mut field: Vec<(Shape, u32)> = Vec::new();
    for id in 0..420 {
        let a = rng.range(0.0, std::f32::consts::TAU);
        let (kind, x, y) = (id % 4, rng.range(340.0, 900.0), rng.range(60.0, 1140.0));
        let (radius, half, hp) = match kind {
            0 => (0.5, 0.0, 120),
            1 => (0.4, 0.0, 50),
            2 => (rng.range(1.0, 2.5), rng.range(0.0, 2.0), 300),
            _ => (rng.range(2.0, 6.0), rng.range(0.0, 6.0), 2000),
        };
        let s = Shape {
            dir: WorldPos::new(ae_math::cos(a), ae_math::sin(a)),
            half,
            ..disc(id, x, y, radius)
        };
        field.push((s, hp));
    }
    let units: Vec<(f32, f32, u8)> = (0..150)
        .map(|k| {
            (
                (k % 10) as f32 * 14.0 + 60.0,
                (k / 10) as f32 * 14.0 + 480.0,
                (k % 5 == 0) as u8,
            )
        })
        .collect();
    let run = |threads: usize| {
        let mut w = World::new(150, threads, field.clone(), &units);
        w.go(1, 1060.0, 600.0);
        let mut hashes = Vec::new();
        let mut deepest = 0.0f32;
        for t in 1..=3000 {
            w.step();
            if t % 250 == 0 {
                hashes.push(w.nav.state_hash());
                let deep = (0..units.len()).map(|i| w.depth(i)).fold(0.0, f32::max);
                deepest = deepest.max(deep);
            }
        }
        (w, hashes, deepest)
    };
    let (w, hashes, deepest) = run(1);
    let late = w.nav.units.iter().filter(|u| !u.arrived).count();
    let unique: BTreeSet<u64> = w.gone.iter().copied().collect();
    eprintln!("{} gone, {late} late, {deepest} m deep at most", w.gone.len());
    assert_eq!(unique.len(), w.gone.len(), "each goes once");
    assert!(w.gone.len() > 20, "{}", w.gone.len());
    assert_eq!(late, 0);
    assert!(deepest < 0.3, "{deepest}");
    // Where the heavy ones made a way, the routes know it.
    assert!(w.nav.terrain.version > 1);
    for threads in [2, 5] {
        let other = run(threads);
        assert_eq!(other.1, hashes, "{threads} threads");
        assert_eq!(other.0.gone, w.gone);
    }
}

/// No slot lies in a tree that closes no cell.
#[test]
fn nobody_is_sent_to_stand_in_a_tree() {
    let trees: Vec<(Shape, u32)> = (0..64)
        .map(|k| {
            let c = CellPos::new(40 + (k % 8) * 2, 40 + (k / 8) * 2);
            (
                disc(k as u64, (c.x as f32 + 0.5) * CELL, (c.y as f32 + 0.5) * CELL, 0.5),
                120,
            )
        })
        .collect();
    let units: Vec<(f32, f32, u8)> = (0..40)
        .map(|k| ((k % 8) as f32 * 8.0 + 100.0, (k / 8) as f32 * 8.0 + 100.0, 0))
        .collect();
    let mut w = World::new(96, 1, trees, &units);
    w.go(1, 47.0 * CELL, 47.0 * CELL);
    for _ in 0..1500 {
        w.step();
    }
    for (i, u) in w.nav.units.iter().enumerate() {
        let slot = u.slot.expect("a slot");
        assert!(w.obstacles.clear(slot, 2.5, 60), "unit {i}'s slot {slot:?}");
        assert!(u.arrived, "unit {i}");
    }
}

/// Wrecks come up among a crowd of light units that is sent to and fro
/// between them: the routes learn of them, so everyone gets out, and the state
/// is the same on any number of threads.
#[test]
fn a_crowd_gets_out_from_among_new_wrecks() {
    const WRECKS: usize = 60;
    let units: Vec<(f32, f32, u8)> = (0..60)
        .map(|k| ((k % 10) as f32 * 16.0 + 560.0, (k / 10) as f32 * 26.0 + 320.0, 0))
        .collect();
    let run = |threads: usize, seed: u64| {
        let mut rng = Rng::new(seed);
        let mut w = World::new(160, threads, vec![], &units);
        let mut wrecks: Vec<(Shape, u32)> = Vec::new();
        for t in 0..600 {
            if t % 120 == 0 {
                w.go(1 + t as u64, 640.0, if t % 240 == 0 { 480.0 } else { 320.0 });
            }
            while wrecks.len() < WRECKS * (t + 1) / 600 {
                // In nobody's place, as the unit that left it was not.
                let free = |p: WorldPos| {
                    wrecks.iter().all(|(s, _)| s.pos.dist(p) >= 10.0)
                        && (0..units.len()).all(|i| w.at(i).dist(p) >= 7.5)
                };
                let p = (0..10_000)
                    .map(|_| WorldPos::new(rng.range(540.0, 740.0), rng.range(300.0, 500.0)))
                    .find(|&p| free(p))
                    .expect("a free place");
                wrecks.push((disc(1000 + wrecks.len() as u64, p.x, p.y, 5.0), 130));
                w.obstacles = Obstacles::new(wrecks.clone());
                w.nav.set_obstacles(Arc::new(w.obstacles.clone()));
            }
            w.step();
        }
        w.go(9000, 640.0, 800.0);
        for _ in 0..900 {
            w.step();
        }
        w
    };
    for seed in [5, 6, 7] {
        let w = run(1, seed);
        let within: Vec<_> = (0..units.len()).map(|i| w.at(i)).filter(|p| p.y < 520.0).collect();
        assert!(within.is_empty(), "seed {seed}: still among them {within:?}");
        assert!(w.gone.is_empty(), "nobody goes over them");
        assert_eq!(run(5, seed).nav.state_hash(), w.nav.state_hash(), "seed {seed}");
    }
}

/// A building units are made in: they may walk out of it, and nobody into it.
fn hall(id: u64, x: f32, y: f32, radius: f32) -> (Shape, u32) {
    let shape = Shape {
        lets_out: true,
        ..disc(id, x, y, radius)
    };
    (shape, 1_000_000)
}

/// Units of both classes made inside a building (one at its middle, one with
/// its way out on the far side) walk out and on to where they are sent; once
/// out, they stay out, and the pass goes. Saved halfway out, the world goes on
/// the same.
#[test]
fn units_made_in_a_building_walk_out_and_stay_out() {
    let units = [(300.0, 300.0, 0), (310.0, 296.0, 1), (284.0, 306.0, 0)];
    let mut w = World::new(80, 1, vec![hall(1, 300.0, 300.0, 20.0)], &units);
    assert!(w.nav.units.iter().all(|u| u.body.pass.is_some()), "each has a pass");
    w.go(1, 520.0, 300.0);
    let mut out = [false; 3];
    let mut left = [0; 3];
    for t in 0..1500 {
        let was: Vec<WorldPos> = (0..3).map(|i| w.at(i)).collect();
        w.step();
        for (i, out) in out.iter_mut().enumerate() {
            // Walked, not put out: no faster than the light class runs.
            let moved = w.at(i).dist(was[i]);
            assert!(moved < 26.0 / 30.0 * 1.5, "unit {i} moved {moved} m at step {t}");
            let d = w.depth(i);
            if *out {
                assert!(d < 0.05, "unit {i} back in at step {t}: {d}");
            } else if d == 0.0 {
                *out = true;
                left[i] = t;
                assert!(w.nav.units[i].body.pass.is_none(), "unit {i} out with its pass");
            } else {
                assert!(w.nav.units[i].body.pass.is_some(), "unit {i} in without a pass");
            }
        }
        if t == 8 {
            assert!(out.contains(&false), "someone still inside to save");
            let image = w.nav.save_state().unwrap();
            let mut restored = NavService::with_terrain(w.nav.cfg.clone(), (*w.nav.terrain).clone(), classes());
            restored.load_state(&image).unwrap();
            assert_eq!(restored.state_hash(), w.nav.state_hash());
            assert_eq!(restored.save_state().unwrap(), image);
        }
    }
    assert_eq!(out, [true; 3]);
    eprintln!("out at steps {left:?}");
    assert!(
        w.nav.units.iter().all(|u| u.arrived),
        "{:?}",
        (0..3).map(|i| w.at(i)).collect::<Vec<_>>()
    );
}

/// A crowd of both classes sent to a building's middle, and another sent
/// through it, press against it from all sides: none gets in.
#[test]
fn nobody_gets_into_a_building() {
    let mut units: Vec<(f32, f32, u8)> = (0..36)
        .map(|k| {
            let a = k as f32 / 36.0 * std::f32::consts::TAU;
            (
                320.0 + 90.0 * ae_math::cos(a),
                320.0 + 90.0 * ae_math::sin(a),
                (k % 4 == 0) as u8,
            )
        })
        .collect();
    units.extend((0..8).map(|k| (120.0, 290.0 + k as f32 * 8.0, (k % 3 == 0) as u8)));
    let mut w = World::new(80, 2, vec![hall(1, 320.0, 320.0, 20.0)], &units);
    assert!(
        w.nav.units.iter().all(|u| u.body.pass.is_none()),
        "nobody starts inside"
    );
    let ring: Vec<u32> = w.nav.units[..36].iter().map(|u| u.id).collect();
    let through: Vec<u32> = w.nav.units[36..].iter().map(|u| u.id).collect();
    for (id, ids, (x, y)) in [(1, ring, (320.0, 320.0)), (2, through, (540.0, 320.0))] {
        w.nav.queue_command_at(CommandPayload {
            id,
            unit_ids: ids,
            kind: CommandKind::MoveTo,
            requested_point: WorldPos::new(x, y),
            corridor_tolerance_world: 48.0,
        });
    }
    let mut deepest = 0.0f32;
    for _ in 0..1500 {
        w.step();
        deepest = (0..units.len()).map(|i| w.depth(i)).fold(deepest, f32::max);
    }
    assert!(deepest < 0.05, "{deepest} m in");
    assert!(
        w.nav.units[36..].iter().all(|u| u.arrived),
        "those sent through went round"
    );
}

/// A pushed unit slides, then walks back to where it stood, however often it
/// is pushed; the ones beside it stay where they are.
#[test]
fn a_pushed_unit_slides_and_comes_back() {
    let mut w = World::new(64, 1, Vec::new(), &[(200.0, 200.0, 0), (200.0, 260.0, 0)]);
    (0..5).for_each(|_| w.step());
    let (from, beside, rest) = (w.at(0), w.at(1), w.nav.state_hash_parts().unit_nav);
    assert!(
        !w.nav.push(u64::MAX, WorldPos::new(10.0, 0.0)),
        "no unit of that entity"
    );
    for _ in 0..20 {
        assert!(w.nav.push(w.nav.units[0].entity, WorldPos::new(6.0, 0.0)));
        assert!(w.nav.push(w.nav.units[0].entity, WorldPos::new(4.0, 0.0)));
        assert_ne!(w.nav.state_hash_parts().unit_nav, rest, "a push is in the digest");
        let mut most = 0.0f32;
        for _ in 0..90 {
            w.step();
            most = most.max(w.at(0).dist(from));
        }
        // Up to 2.5 m by friction alone, less what it walks against it.
        assert!((1.0..3.5).contains(&most), "{most} m");
        assert!(w.at(0).dist(from) <= 2.5 * 0.25 + 0.01, "{:?} from {from:?}", w.at(0));
        assert_eq!((w.vel[0][0], w.vel[1][0]), (0.0, 0.0), "it stands");
        assert_eq!(w.nav.state_hash_parts().unit_nav, rest, "nothing is left of it");
    }
    assert_eq!(w.at(1), beside);
}

/// Pushed at a wall, or while it walks into one, a unit stays out of it, and
/// the push ends; one on its way goes on to where it was going. The same on
/// any number of threads.
#[test]
fn a_pushed_unit_keeps_out_of_walls() {
    let run = |threads: usize| {
        let wall = vec![(disc(9, 230.0, 200.0, 10.0), u32::MAX)];
        let mut w = World::new(64, threads, wall, &[(200.0, 200.0, 0), (200.0, 100.0, 0)]);
        w.go(1, 400.0, 200.0);
        let entities: Vec<u64> = w.nav.units.iter().map(|u| u.entity).collect();
        let mut hashes = Vec::new();
        for k in 0..900 {
            if k % 20 == 0 && k < 200 {
                for &e in &entities {
                    w.nav.push(e, WorldPos::new(1000.0, 0.0));
                }
            }
            let was = [w.at(0), w.at(1)];
            w.step();
            for (i, was) in was.into_iter().enumerate() {
                assert!(w.depth(i) < 0.3, "{} m in the wall", w.depth(i));
                let most = (60.0 + 26.0) / 30.0 + 0.5;
                assert!(w.at(i).dist(was) < most, "{} m in a tick", w.at(i).dist(was));
            }
            hashes.push(w.nav.state_hash());
        }
        for i in 0..2 {
            assert!(w.at(i).dist(WorldPos::new(400.0, 200.0)) < 30.0, "{:?}", w.at(i));
        }
        hashes
    };
    assert_eq!(run(1), run(4));
}
