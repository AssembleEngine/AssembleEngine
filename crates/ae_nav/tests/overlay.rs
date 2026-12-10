//! Cost overlays: extra traversal cost on a rectangle, removable.
//!
//! * Adding and then removing an overlay returns every cell's cost exactly
//!   to what it was (and the overlay layer to zeros), each change landing
//!   as one terrain version reported as a cost-only change.
//! * Units route around an expensive overlay: on the land map, an overlay
//!   across the middle of the straight line from the spawn plaza to the
//!   goal is entered far less than the same rectangle without it.
//! * An overlay queued after a ground edit in the same tick lands on that
//!   edit's ground: each repair takes the ground pinned for its patches,
//!   so the brush still stands once the overlay has landed. Two ground
//!   edits in one tick land as two repairs, the first on its own ground,
//!   not the second's.

use ae_nav::math::CellPos;
use ae_nav::reference::sim::brush_patch;
use ae_nav::scenario::{land_crossing_plan, Scenario};
use ae_nav::terrain::TerrainPatch;

const UNITS: u32 = 300;
const MAP_CELLS: i32 = 384;

/// Step until a terrain change lands (at most 30 ticks); its version.
fn land(s: &mut Scenario) -> u32 {
    for _ in 0..30 {
        s.step();
        if let Some(c) = s.nav.take_repairs().pop() {
            assert!(!c.ground, "an overlay changes costs only");
            return c.version;
        }
    }
    panic!("no terrain change landed");
}

#[test]
fn removing_an_overlay_restores_costs() {
    let (nav, plan) = land_crossing_plan(UNITS, MAP_CELLS, 1);
    let mut s = Scenario::from_plan(nav, &plan);
    let before = s.nav.terrain.move_cost.clone();
    assert!(
        s.nav.terrain.overlay.is_empty(),
        "no overlay layer until the first overlay"
    );
    let rect = (100, 100, 140, 120);
    assert!(s.nav.add_cost_overlay(7, rect, 50));
    assert!(!s.nav.add_cost_overlay(7, rect, 50), "ids are unique");
    assert!(s.nav.add_cost_overlay(8, (130, 110, 150, 130), 220));
    // One repair at a time: the second overlay lands with the next one.
    land(&mut s);
    let v1 = land(&mut s);
    let t = &s.nav.terrain;
    let w = t.geom.cells_x;
    for y in 95..135 {
        for x in 95..155 {
            let i = (y * w + x) as usize;
            let extra = [((100, 100, 140, 120), 50u16), ((130, 110, 150, 130), 220)]
                .iter()
                .filter(|((x0, y0, x1, y1), _)| (*x0..=*x1).contains(&x) && (*y0..=*y1).contains(&y))
                .map(|(_, c)| c)
                .sum::<u16>();
            let want = if before[i] == 255 {
                255
            } else {
                (before[i] as u16 + extra).min(254) as u8
            };
            assert_eq!(t.move_cost[i], want, "cell ({x}, {y})");
        }
    }
    assert!(s.nav.remove_cost_overlay(7));
    assert!(s.nav.remove_cost_overlay(8));
    assert!(!s.nav.remove_cost_overlay(8));
    land(&mut s);
    let v2 = land(&mut s);
    assert!(v2 > v1);
    let t = &s.nav.terrain;
    assert_eq!(t.move_cost, before, "costs back to the original");
    assert_eq!(t.base_cost, before);
    assert!(t.overlay.iter().all(|&o| o == 0));
}

/// Unit-ticks spent inside `rect` over `ticks` ticks, with or without an
/// overlay of `cost` on it.
fn time_inside(rect: (i32, i32, i32, i32), cost: Option<u8>, ticks: u64) -> u64 {
    let (nav, plan) = land_crossing_plan(UNITS, MAP_CELLS, 4);
    let mut s = Scenario::from_plan(nav, &plan);
    if let Some(cost) = cost {
        assert!(s.nav.add_cost_overlay(1, rect, cost));
    }
    let cell = s.nav.terrain.geom.cell_size;
    let mut inside = 0;
    for _ in 0..ticks {
        s.step();
        let b = &s.bodies;
        inside += b
            .pos_x
            .iter()
            .zip(&b.pos_y)
            .filter(|&(&x, &y)| {
                let (cx, cy) = ((x / cell) as i32, (y / cell) as i32);
                (rect.0..=rect.2).contains(&cx) && (rect.1..=rect.3).contains(&cy)
            })
            .count() as u64;
    }
    inside
}

#[test]
fn units_route_around_an_expensive_overlay() {
    let (nav, plan) = land_crossing_plan(UNITS, MAP_CELLS, 1);
    let cell = nav.terrain.geom.cell_size;
    let n = plan.units.len() as f32;
    let (px, py) = plan
        .units
        .iter()
        .fold((0.0, 0.0), |(x, y), u| (x + u.pos.x / n, y + u.pos.y / n));
    let goal = plan.orders[0].2;
    let (mx, my) = (((px + goal.x) / 2.0 / cell) as i32, ((py + goal.y) / 2.0 / cell) as i32);
    let rect = (mx - 12, my - 12, mx + 12, my + 12);
    let ticks = 400;
    let control = time_inside(rect, None, ticks);
    let overlaid = time_inside(rect, Some(200), ticks);
    eprintln!("plaza ({px:.0}, {py:.0}), goal ({:.0}, {:.0}), overlay cells {rect:?}: unit-ticks inside {control} without, {overlaid} with", goal.x, goal.y);
    assert!(control > 1000, "the control run should cross the rectangle: {control}");
    assert!(
        overlaid * 4 < control,
        "units should avoid the overlay: {overlaid} vs {control}"
    );
}

#[test]
fn an_overlay_after_a_ground_edit_lands_on_its_ground() {
    let (nav, plan) = land_crossing_plan(UNITS, MAP_CELLS, 1);
    let mut s = Scenario::from_plan(nav, &plan);
    let start = (*s.nav.terrain).clone();
    let brush = brush_patch(CellPos::new(250, 300), 4, Some(true), Some(900), None);
    let brushed: Vec<(i32, i32)> = brush.cells.iter().map(|e| (e.x, e.y)).collect();
    assert!(
        brushed.iter().any(|&(x, y)| !start.blocked_xy(x, y)),
        "the brush blocks open cells"
    );
    // Both before one tick: the overlay is queued with the brush's ground.
    s.nav.queue_terrain_patch(brush.clone());
    let rect = (100, 100, 140, 120);
    assert!(s.nav.add_cost_overlay(3, rect, 40));
    let mut landed = 0;
    for _ in 0..60 {
        s.step();
        let repairs = s.nav.take_repairs();
        if repairs.is_empty() {
            continue;
        }
        landed += repairs.len();
        if landed == 1 {
            // Only before the overlay: the first overlay changes every
            // band's hash, and the cache rehashes only the repair's rows.
            assert_eq!(
                s.nav.state_hash_parts().terrain,
                s.nav.terrain.digest(),
                "the cached terrain digest equals a full one"
            );
        }
        if landed == 2 {
            break;
        }
    }
    assert_eq!(landed, 2, "the brush and the overlay land as two repairs");
    let mut overlay = TerrainPatch::new();
    for y in rect.1..=rect.3 {
        for x in rect.0..=rect.2 {
            overlay.overlay.push((x, y, 40));
        }
    }
    let mut want = start;
    want.apply_patch(brush);
    want.apply_patch(overlay);
    let t = &s.nav.terrain;
    assert_eq!(t.version, want.version);
    assert_eq!(t.digest(), want.digest(), "the patches applied in order");
    assert!(
        brushed.iter().all(|&(x, y)| t.blocked_xy(x, y)),
        "the brush still stands"
    );
}

#[test]
fn a_repair_lands_its_own_patches_ground() {
    let (nav, plan) = land_crossing_plan(UNITS, MAP_CELLS, 1);
    let mut s = Scenario::from_plan(nav, &plan);
    let start = (*s.nav.terrain).clone();
    let a = brush_patch(CellPos::new(250, 300), 4, Some(true), Some(900), None);
    let b = brush_patch(CellPos::new(120, 60), 4, Some(true), Some(700), None);
    let b_cells: Vec<(i32, i32)> = b.cells.iter().map(|e| (e.x, e.y)).collect();
    assert!(b_cells.iter().any(|&(x, y)| !start.blocked_xy(x, y)));
    // Both before one tick: one repair at a time, so A lands first.
    s.nav.queue_terrain_patch(a.clone());
    s.nav.queue_terrain_patch(b.clone());
    let mut want = start;
    want.apply_patch(a);
    let mut landed = 0;
    for _ in 0..60 {
        s.step();
        let repairs = s.nav.take_repairs();
        if repairs.is_empty() {
            continue;
        }
        landed += repairs.len();
        let t = &s.nav.terrain;
        if landed == 1 {
            assert!(
                b_cells.iter().any(|&(x, y)| !t.blocked_xy(x, y)),
                "the first repair lands A's ground, not B's"
            );
            assert_eq!(t.digest(), want.digest(), "start plus A");
            want.apply_patch(b.clone());
        }
        assert_eq!(
            s.nav.state_hash_parts().terrain,
            t.digest(),
            "the cached terrain digest equals a full one"
        );
        if landed == 2 {
            break;
        }
    }
    assert_eq!(landed, 2, "A and B land as two repairs");
    assert_eq!(s.nav.terrain.digest(), want.digest(), "start plus A plus B");
}
