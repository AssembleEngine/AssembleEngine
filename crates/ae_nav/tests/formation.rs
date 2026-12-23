//! Curve formations with a facing: rows stack behind the line, on the side
//! away from the point the formation faces, instead of alternating on both
//! sides (pathsim's layout, kept without a facing).

use ae_nav::scenario::{land_crossing_plan, Scenario};

const UNITS: u32 = 300;
const MAP_CELLS: i32 = 384;

/// Slots of a curve formation of every unit along a straight line south of
/// the plaza, with or without a facing: `(slots ahead of the line, slots
/// behind it)` (more than a cell off it), ahead meaning toward `toward`.
fn formation_sides(facing: bool) -> (usize, usize) {
    use ae_nav::math::WorldPos;
    use ae_nav::service::{CommandKind, CommandPayload};
    let (nav, mut plan) = land_crossing_plan(UNITS, MAP_CELLS, 1);
    plan.orders.clear();
    let mut s = Scenario::from_plan(nav, &plan);
    let y = 2300.0;
    let line = vec![WorldPos::new(300.0, y), WorldPos::new(700.0, y)];
    let toward = WorldPos::new(500.0, 2000.0);
    let unit_ids: Vec<u32> = (1..=plan.units.len() as u64)
        .map(|e| s.nav.local_id(e).unwrap())
        .collect();
    let payload = CommandPayload {
        id: 1,
        unit_ids,
        kind: CommandKind::CurveFormation { guide_points: line },
        requested_point: WorldPos::new(700.0, y),
        corridor_tolerance_world: 48.0,
    };
    if facing {
        s.nav.queue_formation_facing(payload, toward)
    } else {
        s.nav.queue_command_at(payload)
    }
    s.step();
    s.nav.publish_snapshot();
    let cmd = &s.nav.snapshot().unwrap().commands[0];
    assert!(cmd.slots.len() > UNITS as usize * 9 / 10, "{} slots", cmd.slots.len());
    let cell = s.nav.terrain.geom.cell_size;
    let ahead = cmd.slots.iter().filter(|p| p.y < y - cell).count();
    let behind = cmd.slots.iter().filter(|p| p.y > y + cell).count();
    (ahead, behind)
}

#[test]
fn a_facing_formation_stacks_rows_behind_its_line() {
    let (ahead, behind) = formation_sides(false);
    eprintln!("without a facing: {ahead} slots ahead of the line, {behind} behind");
    assert!(ahead > 20 && behind > 20, "pathsim's rows alternate on both sides");
    let (ahead, behind) = formation_sides(true);
    eprintln!("facing north: {ahead} slots ahead of the line, {behind} behind");
    assert!(ahead == 0 && behind > 100, "rows stack behind the line");
}

/// A command of given places: every unit gets its own place, one told to
/// stand where it cannot the nearest free cell, they share their routes by
/// square of the map, and are on their way at once.
#[test]
fn given_places_share_their_routes() {
    use ae_nav::math::WorldPos;
    use ae_nav::service::{brush_patch, CommandKind, CommandPayload};
    use std::collections::{BTreeMap, BTreeSet};
    let run = |workers: usize| {
        let (nav, mut plan) = land_crossing_plan(UNITS, MAP_CELLS, workers);
        plan.orders.clear();
        let mut s = Scenario::from_plan(nav, &plan);
        let geom = s.nav.terrain.geom.clone();
        let cell = geom.cell_size;
        // Rows of 60, 0.75 and 2 cells apart, south of the plaza; two told the
        // same.
        let ids: Vec<u32> = (1..=plan.units.len() as u64)
            .map(|e| s.nav.local_id(e).unwrap())
            .collect();
        let mut places: BTreeMap<u32, WorldPos> = (ids.iter().enumerate())
            .map(|(k, &id)| {
                let (i, j) = ((k % 60) as f32, (k / 60) as f32);
                (id, WorldPos::new(200.0 + 0.75 * i * cell, 2300.0 + 2.0 * j * cell))
            })
            .collect();
        places.insert(ids[1], places[&ids[0]]);
        let payload = CommandPayload {
            id: 1,
            unit_ids: ids.clone(),
            kind: CommandKind::CurveFormation {
                guide_points: Vec::new(),
            },
            requested_point: places[&ids[0]],
            corridor_tolerance_world: 48.0,
        };
        s.nav.queue_places(payload, places.clone());
        s.step();
        s.step();
        s.nav.publish_snapshot();
        let snap = s.nav.snapshot().unwrap();
        let slots = &snap.commands[0].slots;
        assert_eq!(slots.len(), ids.len(), "every unit has a slot");
        let cells: BTreeSet<_> = slots.iter().map(|p| (p.x.to_bits(), p.y.to_bits())).collect();
        assert_eq!(cells.len(), slots.len(), "each its own");
        let on_it = (slots.iter())
            .filter(|p| (places[&p.unit_id].x, places[&p.unit_id].y) == (p.x, p.y))
            .count();
        // (The rest: one of the two told the same, and those told to stand on
        // or beside the map's rocks.)
        let blocked = (places.values())
            .filter(|&&p| {
                let near = |r: i32| (-r..=r).flat_map(move |y| (-r..=r).map(move |x| (x, y)));
                let c = geom.world_to_cell(p);
                near(2).any(|(x, y)| s.nav.terrain.blocked_xy(c.x + x, c.y + y))
            })
            .count();
        assert!(
            on_it < ids.len() && on_it + blocked + 1 >= ids.len(),
            "{on_it} on their own place, {blocked} by a rock"
        );
        let cohorts: BTreeSet<u32> = snap.units.iter().filter_map(|u| u.cohort_id).collect();
        assert!(
            cohorts.len() <= ids.len() / 10,
            "{} routes for {} units",
            cohorts.len(),
            ids.len()
        );
        let moving = snap.units.iter().filter(|u| u.vx != 0.0 || u.vy != 0.0).count();
        assert!(moving >= ids.len() * 9 / 10, "{moving} on their way after two ticks");
        eprintln!("{on_it} on their own place, {} routes, {moving} moving", cohorts.len());
        // Rocks fall on some of the places: those units go beside them, the
        // others keep theirs, and none is given up on.
        let before: BTreeMap<u32, (f32, f32)> = slots.iter().map(|p| (p.unit_id, (p.x, p.y))).collect();
        let hit = geom.world_to_cell(places[&ids[130]]);
        s.nav.queue_terrain_patch(brush_patch(hit, 3, Some(true), None, None));
        for _ in 0..12 {
            s.step();
        }
        s.nav.publish_snapshot();
        let snap = s.nav.snapshot().unwrap();
        assert_eq!(snap.commands[0].unreachable_units, 0);
        let after = &snap.commands[0].slots;
        assert_eq!(after.len(), ids.len());
        let (mut moved, mut far) = (0, 0);
        for p in after {
            let c = geom.world_to_cell(WorldPos::new(p.x, p.y));
            assert!(!s.nav.terrain.blocked_xy(c.x, c.y), "a slot in a rock");
            if before[&p.unit_id] != (p.x, p.y) {
                moved += 1;
                let (x, y) = before[&p.unit_id];
                let was = geom.world_to_cell(WorldPos::new(x, y));
                far += ((was.x - hit.x).abs().max((was.y - hit.y).abs()) > 6) as u32;
            }
        }
        assert!(moved > 0 && far == 0, "{moved} moved, {far} of them far from the rocks");
        // A save holds it all.
        let image = s.nav.save_state().unwrap();
        let mut loaded = land_crossing_plan(UNITS, MAP_CELLS, workers).0;
        loaded.load_state(&image).unwrap();
        assert_eq!(loaded.state_hash(), s.nav.state_hash());
        assert_eq!(loaded.save_state().unwrap(), image);
        s.nav.state_hash()
    };
    assert_eq!(run(1), run(4), "the same at any worker count");
}
