//! The columnar navigation service against the frozen pathsim reference.
//!
//! `same_hashes_as_reference` drives `NavService` through caller-owned body
//! columns with the scenario of `reference_sim.rs` and must reproduce the
//! reference's pinned state hashes exactly. The other tests cover what the
//! reference cannot do: units added and removed while others move, and
//! bodies changed by the caller between ticks.

use ae_nav::math::{CellPos, WorldPos};
use ae_nav::reference::sim::brush_patch;
use ae_nav::service::{BodyColumns, CommandKind, CommandPayload, NavConfig, NavService, UnitMode, UnitSpec};

/// Same values as `reference_sim.rs` (pathsim's own output).
const REFERENCE: &[(u64, u64)] = &[
    (60, 0x3f6cb446c7800fe9),
    (120, 0x6358d8701137daa9),
    (180, 0xef07809764f1bf56),
    (240, 0xd1d30baf014e0c33),
    (300, 0x8c488805c5659242),
    (360, 0x11f3d7b2c255ce81),
    (420, 0x298b2b04d2acd085),
];

const ENTITY_BASE: u64 = 0x0000_0001_0000_0000;

/// Bodies held the way the ECS would: SoA columns, rows in service order.
#[derive(Default)]
struct Columns {
    entity: Vec<u64>,
    pos_x: Vec<f32>,
    pos_y: Vec<f32>,
    vel_x: Vec<f32>,
    vel_y: Vec<f32>,
    radius: Vec<f32>,
}

impl Columns {
    fn push(&mut self, entity: u64, spec: &UnitSpec) {
        self.entity.push(entity);
        self.pos_x.push(spec.pos.x);
        self.pos_y.push(spec.pos.y);
        self.vel_x.push(0.0);
        self.vel_y.push(0.0);
        self.radius.push(spec.radius);
    }
    /// As `NavService::remove_units`: each row leaves its place to the
    /// last, the highest place first.
    fn remove(&mut self, gone: &[u64]) {
        let mut places: Vec<usize> = (0..self.entity.len())
            .filter(|&i| gone.contains(&self.entity[i]))
            .collect();
        places.reverse();
        for at in places {
            for v in [
                &mut self.pos_x,
                &mut self.pos_y,
                &mut self.vel_x,
                &mut self.vel_y,
                &mut self.radius,
            ] {
                v.swap_remove(at);
            }
            self.entity.swap_remove(at);
        }
    }
    fn step(&mut self, nav: &mut NavService) {
        assert!(
            nav.entities().eq(self.entity.iter().copied()),
            "rows must follow service order"
        );
        nav.step(&mut BodyColumns {
            pos_x: &mut self.pos_x,
            pos_y: &mut self.pos_y,
            vel_x: &mut self.vel_x,
            vel_y: &mut self.vel_y,
            radius: &self.radius,
        });
    }
}

fn config(threads: usize) -> NavConfig {
    NavConfig {
        map_cells: 768,
        unit_count: 600,
        worker_count: threads,
        nav_worker_count: 2,
        spawn_center_cell: (78, 687),
        spawn_radius_cells: 40,
        ..NavConfig::default()
    }
}

fn at(cell: f32, x: f32, y: f32) -> WorldPos {
    WorldPos::new((x + 0.5) * cell, (y + 0.5) * cell)
}

fn setup(threads: usize) -> (NavService, Columns) {
    let mut nav = NavService::new(config(threads));
    let mut cols = Columns::default();
    for (k, spec) in nav.spawn_plan().into_iter().enumerate() {
        let entity = ENTITY_BASE + k as u64 * 7;
        nav.add_unit(entity, spec);
        cols.push(entity, &spec);
    }
    (nav, cols)
}

fn reference_scenario(threads: usize) -> Vec<(u64, u64)> {
    let (mut nav, mut cols) = setup(threads);
    let cell = nav.cfg.cell_size;
    let ids: Vec<u32> = cols.entity.iter().map(|e| nav.local_id(*e).unwrap()).collect();
    let half: Vec<u32> = ids.iter().copied().filter(|id| id % 2 == 0).collect();
    let mut out = Vec::new();
    nav.in_pool(|nav| {
        for t in 1..=420u64 {
            if t == 1 {
                nav.queue_command_at(CommandPayload {
                    id: 1,
                    unit_ids: ids.clone(),
                    kind: CommandKind::MoveTo,
                    requested_point: at(cell, 420.0, 468.0),
                    corridor_tolerance_world: 48.0,
                });
            }
            if t == 90 {
                nav.queue_terrain_patch(brush_patch(CellPos::new(250, 560), 6, Some(true), None, None));
            }
            if t == 200 {
                nav.queue_command_at(CommandPayload {
                    id: 2,
                    unit_ids: half.clone(),
                    kind: CommandKind::CurveFormation {
                        guide_points: vec![at(cell, 300.0, 600.0), at(cell, 360.0, 560.0), at(cell, 420.0, 600.0)],
                    },
                    requested_point: at(cell, 420.0, 600.0),
                    corridor_tolerance_world: 48.0,
                });
            }
            cols.step(nav);
            if t % 60 == 0 {
                out.push((t, nav.state_hash()));
            }
        }
    });
    // The service's one behaviour change from pathsim never fires here.
    assert_eq!(nav.stats().nav.fallback_slots, 0);
    out
}

#[test]
fn same_hashes_as_reference() {
    for threads in [1, 4] {
        let got = reference_scenario(threads);
        for (&(tick, g), &(_, want)) in got.iter().zip(REFERENCE) {
            assert_eq!(
                g, want,
                "tick {tick} at {threads} thread(s): service {g:#018x}, reference {want:#018x}"
            );
        }
        assert_eq!(got.len(), REFERENCE.len());
    }
}

/// Units are removed and added while a command runs; the result must not
/// depend on the thread count, and nothing may panic on stale ids.
fn churn_scenario(threads: usize) -> (u64, usize, Vec<u8>) {
    let (mut nav, mut cols) = setup(threads);
    let cell = nav.cfg.cell_size;
    let mut next_entity = ENTITY_BASE + 1_000_000;
    nav.in_pool(|nav| {
        for t in 1..=300u64 {
            if t == 1 || t == 150 {
                let ids: Vec<u32> = cols.entity.iter().map(|e| nav.local_id(*e).unwrap()).collect();
                let target = if t == 1 {
                    at(cell, 420.0, 468.0)
                } else {
                    at(cell, 200.0, 600.0)
                };
                nav.queue_command_at(CommandPayload {
                    id: t,
                    unit_ids: ids,
                    kind: CommandKind::MoveTo,
                    requested_point: target,
                    corridor_tolerance_world: 48.0,
                });
            }
            if t % 25 == 0 {
                // Remove every 9th unit (by row), add a few fresh ones at the spawn.
                let gone: Vec<u64> = cols
                    .entity
                    .iter()
                    .copied()
                    .enumerate()
                    .filter(|(i, _)| (i + t as usize).is_multiple_of(9))
                    .map(|(_, e)| e)
                    .collect();
                assert_eq!(nav.remove_units(&gone), gone.len());
                cols.remove(&gone);
                for k in 0..5 {
                    let spec = UnitSpec {
                        pos: at(cell, 70.0 + k as f32 * 3.0, 690.0),
                        radius: 2.7,
                        max_speed: 100.0,
                        profile_id: (k % 2) as u8,
                    };
                    nav.add_unit(next_entity, spec);
                    cols.push(next_entity, &spec);
                    next_entity += 1;
                }
            }
            cols.step(nav);
        }
    });
    let mut modes = vec![0u8; nav.len()];
    nav.write_modes(&mut modes);
    (nav.state_hash(), nav.len(), modes)
}

#[test]
fn units_come_and_go_deterministically() {
    let one = churn_scenario(1);
    let four = churn_scenario(4);
    assert_eq!(one, four);
    let moving = one
        .2
        .iter()
        .filter(|&&m| m == UnitMode::Moving as u8 || m == UnitMode::Arrived as u8)
        .count();
    assert!(
        moving > one.1 / 2,
        "most units should be moving or arrived, got {moving} of {}",
        one.1
    );
}

#[test]
fn caller_owns_bodies_between_ticks() {
    let (mut nav, mut cols) = setup(1);
    let cell = nav.cfg.cell_size;
    nav.in_pool(|nav| {
        for _ in 0..5 {
            cols.step(nav);
        }
        // Teleport row 0 far away and stop it; the service must start from there.
        let target = at(cell, 300.0, 300.0);
        cols.pos_x[0] = target.x;
        cols.pos_y[0] = target.y;
        cols.vel_x[0] = 0.0;
        cols.vel_y[0] = 0.0;
        for _ in 0..60 {
            cols.step(nav);
        }
        let moved = WorldPos::new(cols.pos_x[0], cols.pos_y[0]).dist(target);
        assert!(
            moved < cell * 0.25,
            "an idle unit should stand where the caller put it, moved {moved}"
        );
        assert_eq!(nav.units[0].body.pos, WorldPos::new(cols.pos_x[0], cols.pos_y[0]));
    });
}

#[test]
fn terrain_edits_are_reported_when_they_land() {
    let (mut nav, mut cols) = setup(1);
    let mut changes = Vec::new();
    nav.in_pool(|nav| {
        for t in 1..=12u64 {
            if t == 2 {
                nav.queue_terrain_patch(brush_patch(CellPos::new(250, 560), 6, Some(true), None, None));
            }
            if t == 3 {
                nav.queue_terrain_patch(brush_patch(CellPos::new(100, 100), 2, None, Some(900), None));
            }
            cols.step(nav);
            changes.extend(nav.take_repairs().into_iter().map(|c| (t, c)));
        }
    });
    // Each edit lands with its repair, a fixed delay after it is queued; the
    // second waits for the first repair to finish, so both are reported in
    // order with growing versions and their own cell rectangles.
    assert_eq!(changes.len(), 2, "{changes:?}");
    let ((t1, a), (t2, b)) = (changes[0], changes[1]);
    assert_eq!((a.tick, b.tick), (t1, t2));
    assert!(t1 > 2 && t2 > t1);
    assert!(b.version > a.version);
    assert_eq!(a.cells, (244, 554, 256, 566));
    assert_eq!(b.cells, (98, 98, 102, 102));
    assert_eq!(nav.terrain.version, b.version);
    assert!(nav.take_repairs().is_empty());
}

/// With `repair_every_ms`, an edit after a quiet spell starts its repair at
/// once and the edits after it wait for the next, which starts when the
/// time is up and lands them all together. The patches handed out the tick
/// they are committed, applied in order to a copy of the start terrain,
/// make each landed terrain bit for bit (a crater too). Held edits are not pending:
/// nav holds back commands and contexts only while a repair is in flight.
#[test]
fn held_edits_land_together_and_their_patches_make_the_landed_terrain() {
    let (mut nav, mut cols) = setup(1);
    // 15 ticks at 30 Hz.
    nav.cfg.repair_every_ms = 500;
    nav.keep_new_patches();
    let mut copy = (*nav.terrain).clone();
    let mut changes = Vec::new();
    let mut handed = Vec::new();
    let mut awaiting = Vec::new();
    nav.in_pool(|nav| {
        for t in 1..=40u64 {
            if [2, 5, 9].contains(&t) {
                let x = 100 + t as i32 * 60;
                let mut patch = brush_patch(CellPos::new(x, 100), 2, None, Some(900 + t as i16), None);
                if t == 5 {
                    // A crater, worked out on each copy from its own ground.
                    let (cx, cy) = (x as f32 + 0.3, 100.6);
                    patch.craters.push(ae_nav::crater::Crater {
                        cx,
                        cy,
                        radius: 1.5,
                        depth: 30.0,
                        rim: 8.0,
                        ejecta: 1.6,
                        retention: 0.6,
                        exact: false,
                        max_step: 60,
                        window: ae_nav::crater::Crater::window_of(cx, cy, 1.5, 1.6, 768, 768).unwrap(),
                    });
                }
                nav.queue_terrain_patch(patch);
            }
            cols.step(nav);
            for p in nav.take_new_patches() {
                handed.push(t);
                copy.apply_patch(p);
            }
            for c in nav.take_repairs() {
                assert_eq!(
                    (copy.version, copy.digest()),
                    (nav.terrain.version, nav.terrain.digest())
                );
                changes.push(c);
            }
            if nav.stats().awaiting_hierarchy {
                awaiting.push(t);
            }
        }
    });
    assert_eq!(handed, [2, 5, 9], "each patch is handed out the tick it is committed");
    assert_eq!(awaiting, [2, 3, 17, 18], "pending only while a repair is in flight");
    assert_eq!(changes.len(), 2, "{changes:?}");
    let (a, b) = (changes[0], changes[1]);
    // The first starts at once and lands two ticks later; the other two
    // start 15 ticks after it and land together.
    assert_eq!((a.tick, b.tick), (4, 19));
    assert_eq!(a.cells, (218, 98, 222, 102));
    // The crater's window: its ejecta and the margin it may even out.
    assert_eq!(b.cells, (394, 95, 642, 106));
}

/// A battle's craters through held repairs (one rectangle per touched
/// sector, several patches a repair, lowerings that add up in the same
/// cells): after every landing, nav's hierarchy is what a full build of the
/// landed terrain makes.
#[test]
fn held_crater_repairs_match_full_builds() {
    use ae_nav::nav::NavHierarchy;
    use ae_nav::terrain::{CellEdit, TerrainPatch};
    let (mut nav, mut cols) = setup(2);
    nav.cfg.repair_every_ms = 2000;
    let mut landed = 0;
    nav.in_pool(|nav| {
        let mut seed = 7u32;
        let mut next = move |n: i32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((seed >> 8) % n as u32) as i32
        };
        for _t in 1..=400u64 {
            let mut patch = TerrainPatch::new();
            for _ in 0..12 {
                // A 100-cell battlefield across sector borders, deaths
                // clustered on fewer cells.
                let (x, y) = (300 + next(100), 300 + next(100) / 4 * 4);
                patch.push(CellEdit {
                    x,
                    y,
                    blocked: None,
                    height: None,
                    lower: Some(5 + next(20)),
                    cost: None,
                    material: None,
                });
            }
            patch.finish();
            nav.queue_terrain_patch(patch);
            cols.step(nav);
            if nav.take_repairs().is_empty() {
                continue;
            }
            landed += 1;
            let profiles: Vec<_> = nav.hierarchy.grids.iter().map(|g| g.profile.clone()).collect();
            let full = NavHierarchy::build(nav.terrain.clone(), &profiles);
            for (a, b) in nav.hierarchy.grids.iter().zip(&full.grids) {
                assert!(a.passable == b.passable, "repair {landed}: passability differs");
            }
            for (a, b) in nav.hierarchy.hierarchies.iter().zip(&full.hierarchies) {
                assert!(a.region_of == b.region_of, "repair {landed}: regions differ");
                assert!(a.out_edges == b.out_edges, "repair {landed}: edges differ");
                assert!(a.region_comp == b.region_comp, "repair {landed}: components differ");
            }
        }
    });
    assert!(landed >= 5, "only {landed} repairs landed");
}

/// Without published snapshots (the sim's nav plugin publishes none), the
/// hierarchies terrain repairs replace are still freed: a battle's craters
/// land a repair every few ticks, each a whole hierarchy and terrain.
#[test]
fn replaced_hierarchies_are_freed_without_snapshots() {
    let (mut nav, mut cols) = setup(1);
    let mut landed = 0;
    let mut most = 0;
    nav.in_pool(|nav| {
        for t in 1..=120u64 {
            if t % 2 == 0 {
                let at = CellPos::new(100 + (t as i32 % 40) * 5, 100);
                nav.queue_terrain_patch(brush_patch(at, 2, None, Some(900 + t as i16), None));
            }
            cols.step(nav);
            landed += nav.take_repairs().len();
            most = most.max(nav.retired_hierarchies());
        }
    });
    assert!(landed > 10, "only {landed} repairs landed");
    assert!(
        most <= 2,
        "{most} replaced hierarchies held at once over {landed} repairs"
    );
}

/// The command history stays bounded while its oldest command is still
/// followed: the finished commands behind it go (a battle's first
/// attack-move stays live while its chasers' commands come and go).
#[test]
fn command_history_stays_bounded_behind_a_live_command() {
    use ae_nav::service::HISTORY_LIMIT;
    let (mut nav, mut cols) = setup(1);
    let cell = nav.cfg.cell_size;
    let ids: Vec<u32> = cols.entity.iter().map(|e| nav.local_id(*e).unwrap()).collect();
    let (last, rest) = ids.split_last().unwrap();
    let mut most = 0;
    nav.in_pool(|nav| {
        for t in 1..=200u64 {
            let payload = if t == 1 {
                CommandPayload {
                    id: 1,
                    unit_ids: rest.to_vec(),
                    kind: CommandKind::MoveTo,
                    requested_point: at(cell, 420.0, 468.0),
                    corridor_tolerance_world: 48.0,
                }
            } else {
                // The last unit, re-commanded every tick.
                CommandPayload {
                    id: t,
                    unit_ids: vec![*last],
                    kind: CommandKind::MoveTo,
                    requested_point: at(cell, 100.0 + (t % 7) as f32, 100.0),
                    corridor_tolerance_world: 48.0,
                }
            };
            nav.queue_command_at(payload);
            cols.step(nav);
            most = most.max(nav.command_history_len());
        }
    });
    assert!(
        nav.units.iter().any(|u| u.command_id == Some(1)),
        "the first command is still followed"
    );
    assert!(
        most <= HISTORY_LIMIT + 1,
        "{most} commands in the history (limit {HISTORY_LIMIT})"
    );
}
