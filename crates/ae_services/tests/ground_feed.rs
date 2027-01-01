//! Ground versions (`NavPlugin::ground`, a `GroundOut`) on the skirmish
//! game.
//!
//! * Publishing them (the killed units' craters) leaves the world exactly
//!   as without it: the same final digest through a fight (the armies
//!   start in range), deaths, removals and the factories' first units,
//!   which take removed units' indices with a later generation.
//! * `ground` publishes a version the tick it commits it, more often than
//!   nav's repairs land. After every tick the version taken is the world's
//!   committed ground: rehashed as a ground store, it gives the world's
//!   `(host ground)` digest part. The cells each version changed lie in
//!   the rects taken with it, and against the start map the last differs
//!   only there: craters dug down, rims and ejecta raised.
//! * Every unit's and building's `Ground` at the end is the last version
//!   sampled at its `Position`, and every live unit stands on it by its
//!   `Upright`: its `Orientation` carries up to `lerp(up, normal, 1 - u)`,
//!   normalised.
//! * The second game parameter's crater scale (500%) digs deeper craters.

use ae_ground::out::GroundOut;
use ae_ground::version::{GroundStore, GroundVersion};
use ae_services::catalog::CatalogPlugin;
use ae_services::model::ModelPlugin;
use ae_services::nav::{Map, NavPlugin};
use ae_services::spatial::SpatialPlugin;
use ae_sim::digest::StateHash;
use ae_sim::runtime::{Runtime, RuntimeConfig};
use anyhow::{Result, ensure};
use std::sync::Arc;

/// Units a side.
const UNITS: u64 = 200;
const MAP_CELLS: i32 = 256;
/// Past the factories' first units (they start a minute in). The run goes on from here to the first tick
/// with a unit that has the index of a removed one, and in which nothing came (a wreck has the
/// ground of the body it replaces until the next tick): a fight that goes another way moves that tick.
const TICKS: u64 = 3000;
/// The most it goes on for.
const MOST_TICKS: u64 = 6000;
/// The bases on a 500 m square inside the map: the two discs start within
/// weapon range of each other.
const PARAM: u64 = 500 << 24 | UNITS << 40;
/// Craters five times as deep (`skirmish::crater_percent`).
const DEEP: u64 = 500;

#[test]
fn publishing_the_ground_leaves_the_world_unchanged() -> Result<()> {
    let wasm = ae_sim::build::game("skirmish")?;
    let schema = ae_sim::schema::Schema::from_module(&wasm)?;
    let mut vfs = ae_vfs::Vfs::new();
    vfs.mount_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../games/skirmish/content"))?;
    let catalog = Arc::new(ae_catalog::Catalog::load(&vfs, "defs", &schema)?);
    let models = ModelPlugin::from_content(&vfs)?;
    assert!(!models.is_empty(), "the content's models");
    let nav = NavPlugin::new(Map::LandCrossing, MAP_CELLS);
    let spatial = SpatialPlugin::square(nav.extent(), 64.0);
    let hosts = |nav: NavPlugin| -> Vec<Arc<dyn ae_sim::host::HostPlugin>> {
        vec![
            Arc::new(ae_services::sensors::SensorsPlugin::new(nav.extent())),
            Arc::new(nav),
            Arc::new(spatial),
            Arc::new(CatalogPlugin::new(catalog.clone())),
            Arc::new(models.clone()),
        ]
    };
    let cfg = RuntimeConfig {
        max_workers: 2,
        range_rows: 128,
        parallel_min_rows: 256,
        ..RuntimeConfig::default()
    };
    let out = Arc::new(GroundOut::default());
    let publishing = NavPlugin {
        ground: Some(out.clone()),
        ..nav.clone()
    };
    let mut rt = Runtime::with_hosts(&wasm, cfg, hosts(publishing.clone()))?;

    let mut world = rt.world_for(PARAM, 2)?;
    let mut first: Option<Vec<u64>> = None;
    let map = ae_nav::scenario::land_crossing_terrain(MAP_CELLS);
    let deepest = |v: &GroundVersion| {
        (0..MAP_CELLS)
            .flat_map(|y| (0..MAP_CELLS).map(move |x| (x, y)))
            .map(|(x, y)| map.surface(x, y) - v.surface(x, y))
            .max()
            .unwrap_or(0)
    };
    // The `(host ground)` part of a world whose ground is `v`.
    let ground_part = |v: &Arc<GroundVersion>| {
        let mut part = StateHash::new();
        part.add_row(
            u64::MAX - 1,
            ae_abi::name_id("ground"),
            &GroundStore::new(Arc::clone(v)).digest().to_le_bytes(),
        );
        part.finish()
    };
    // The ground version shown: the start map's until one is taken.
    let mut shown: Arc<GroundVersion> = Arc::clone(&map.ground);
    let mut shown_part = ground_part(&shown);
    let (mut versions_taken, mut rects_taken) = (0u64, 0usize);
    // Every cell a taken version changed.
    let mut changed = std::collections::BTreeSet::new();
    // The deepest crater the first version dug.
    let mut default = None;
    // The entities with a `Ground` a tick ago, kept from `TICKS` on.
    let mut before: Option<std::collections::BTreeSet<u64>> = None;
    let recycled = loop {
        ensure!(
            world.tick < MOST_TICKS,
            "no factory unit took a removed unit's index by tick {MOST_TICKS}"
        );
        rt.tick(&mut world, 2)?;
        if let Some((version, rects)) = out.take() {
            ensure!(
                version.seq > shown.seq,
                "version {} taken after {}",
                version.seq,
                shown.seq
            );
            ensure!(!rects.is_empty(), "version {} taken with no rects", version.seq);
            ensure!(
                (version.cells_x, version.cells_y, version.water_level, version.wet)
                    == (shown.cells_x, shown.cells_y, shown.water_level, shown.wet),
                "version {} changed the map's shape or water",
                version.seq
            );
            // Every cell that changed lies in a rect taken with it.
            for y in 0..MAP_CELLS {
                for x in 0..MAP_CELLS {
                    let cell = |v: &GroundVersion| (v.bed(x, y), v.blocked(x, y), v.material(x, y));
                    if cell(&version) == cell(&shown) {
                        continue;
                    }
                    ensure!(
                        rects
                            .iter()
                            .any(|&(x0, y0, x1, y1)| (x0..=x1).contains(&x) && (y0..=y1).contains(&y)),
                        "cell ({x}, {y}) changed outside the rects of version {}",
                        version.seq
                    );
                    changed.insert((x, y));
                }
            }
            versions_taken += 1;
            rects_taken += rects.len();
            shown = version;
            shown_part = ground_part(&shown);
            if default.is_none() {
                default = Some(deepest(&shown));
            }
        }
        // The version shown is the world's committed ground: the same
        // digest part, page by page.
        let digest = rt.digest(&world)?;
        let part = digest.parts.iter().find(|p| p.0 == "(host ground)").map(|p| p.1);
        ensure!(
            part == Some(shown_part),
            "version {} is not the world's ground at tick {}",
            shown.seq,
            world.tick
        );
        // The units (a factory has no `NavAgent`) after the first tick.
        if first.is_none() {
            first = Some(rt.rows(&world, "NavAgent")?.into_iter().map(|(e, _)| e).collect());
        }
        if world.tick >= TICKS {
            let now: std::collections::BTreeSet<u64> = rt.rows(&world, "Ground")?.into_iter().map(|(e, _)| e).collect();
            let came = before.as_ref().is_none_or(|b| !now.is_subset(b));
            before = Some(now);
            // New units on the indices of removed ones (a later generation).
            let first = first.as_deref().unwrap_or_default();
            let recycled = rt
                .rows(&world, "NavAgent")?
                .into_iter()
                .filter(|(e, _)| (*e >> 32) != 0 && first.iter().any(|s| *s as u32 == *e as u32))
                .count();
            if recycled > 0 && !came {
                break recycled;
            }
        }
    };
    let ticks = world.tick;
    println!("{recycled} units on recycled indices at tick {ticks}");
    // The plain run, as long: no ground versions.
    let plain_digest = {
        let mut rt = Runtime::with_hosts(&wasm, cfg, hosts(nav.clone()))?;
        let mut plain = rt.world_for(PARAM, 2)?;
        for _ in 0..ticks {
            rt.tick(&mut plain, 2)?;
        }
        rt.digest(&plain)?
    };

    let digest = rt.digest(&world)?;
    ensure!(
        digest == plain_digest,
        "publishing the ground changed the world: {:032x} vs {:032x}",
        digest.total,
        plain_digest.total
    );
    // Every unit and building stands on the ground committed last: its
    // `Ground` is that version sampled at its `Position`, bit for bit (the
    // map is dry, so the bed), some of it tilted, some on a crater.
    let f32s = |b: &[u8]| -> Vec<f32> { b.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() };
    let positions: std::collections::BTreeMap<u64, Vec<f32>> = rt
        .rows(&world, "Position")?
        .into_iter()
        .map(|(e, b)| (e, f32s(&b)))
        .collect();
    let grounds = rt.rows(&world, "Ground")?;
    ensure!(
        grounds.len() == positions.len(),
        "{} grounds for {} positions",
        grounds.len(),
        positions.len()
    );
    let (mut tilted, mut on_craters) = (0, 0);
    // (An aircraft's is where it flies.)
    let aloft: std::collections::BTreeSet<u64> = rt.rows(&world, "Aloft")?.into_iter().map(|(e, _)| e).collect();
    for (e, bytes) in grounds.iter().filter(|(e, _)| !aloft.contains(e)) {
        let (g, p) = (f32s(bytes), &positions[e]);
        let want = ae_ground::sample::bed(&shown, 8.0, p[0], p[1]);
        ensure!(
            g.iter()
                .map(|v| v.to_bits())
                .eq([want.y, want.nx, want.nz].iter().map(|v| v.to_bits())),
            "entity {e:#x} at ({}, {}): ground {g:?}, the committed ground gives {want:?}",
            p[0],
            p[1]
        );
        tilted += (want.nx != 0.0 || want.nz != 0.0) as usize;
        on_craters += changed.contains(&((p[0] / 8.0) as i32, (p[1] / 8.0) as i32)) as usize;
    }
    ensure!(
        tilted > 0 && on_craters > 0,
        "{tilted} tilted, {on_craters} on craters of {}",
        grounds.len()
    );
    println!("{} grounds: {tilted} tilted, {on_craters} on craters", grounds.len());

    // Every live unit stands on its ground by its uprightness: its
    // orientation carries up to the normal blended toward up by `u`.
    let grounds: std::collections::BTreeMap<u64, Vec<f32>> = grounds.into_iter().map(|(e, b)| (e, f32s(&b))).collect();
    let dying: std::collections::BTreeSet<u64> = rt.rows(&world, "Dying")?.into_iter().map(|(e, _)| e).collect();
    let orientations: std::collections::BTreeMap<u64, Vec<f32>> = rt
        .rows(&world, "Orientation")?
        .into_iter()
        .map(|(e, b)| (e, f32s(&b)))
        .collect();
    let (mut stood, mut leaning) = (0, 0);
    for (e, bytes) in rt.rows(&world, "Upright")? {
        if dying.contains(&e) {
            continue;
        }
        let (u, g, q) = (f32s(&bytes)[0], &grounds[&e], &orientations[&e]);
        let t = 1.0 - u;
        let ny = ae_math::sqrt((1.0 - g[1] * g[1] - g[2] * g[2]).max(0.0));
        let n = [g[1] * t, 1.0 + (ny - 1.0) * t, g[2] * t];
        let len = ae_math::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        let want = n.map(|v| v / len);
        // Up turned by the quaternion (x, y, z, w).
        let (x, y, z, w) = (q[0], q[1], q[2], q[3]);
        let up = [
            2.0 * (x * y - w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z + w * x),
        ];
        let off = (0..3).map(|k| (up[k] - want[k]).abs()).fold(0.0f32, f32::max);
        ensure!(
            off < 1e-5,
            "entity {e:#x}: upright {u}, ground {g:?}: up {up:?}, want {want:?}"
        );
        stood += 1;
        leaning += (want[1] < 1.0 - 1e-6) as usize;
    }
    ensure!(leaning > 0, "{stood} units stood, none leaning");
    println!("{stood} units stood on their ground, {leaning} leaning");

    // Every volume is fitted: a box around a unit's model (as wide as its
    // body at least once scaled), an upright cylinder of a building's
    // radius.
    let words = |b: &[u8]| -> (u32, Vec<f32>) { (u32::from_le_bytes(b[..4].try_into().unwrap()), f32s(&b[4..])) };
    let models: std::collections::BTreeSet<u64> = rt.rows(&world, "Layers")?.into_iter().map(|(e, _)| e).collect();
    let bodies: std::collections::BTreeMap<u64, f32> = rt
        .rows(&world, "Body")?
        .into_iter()
        .map(|(e, b)| (e, f32s(&b)[2]))
        .collect();
    let (mut boxes, mut cylinders) = (0, 0);
    for (e, bytes) in rt.rows(&world, "Volume")? {
        let (shape, v) = words(&bytes);
        // (Shots meet an aircraft that falls.)
        let shape = shape & !ae_abi::volume::WHILE_DYING;
        let (half, r) = (&v[3..6], bodies[&e]);
        if models.contains(&e) {
            ensure!(
                shape == 2 && half.iter().all(|&h| h > 0.0),
                "entity {e:#x}: volume {shape} {v:?}"
            );
            boxes += 1;
        } else {
            ensure!(
                shape == 3 && v[..6] == [0.0, r, 0.0, r, r, r],
                "entity {e:#x}: volume {shape} {v:?}, radius {r}"
            );
            cylinders += 1;
        }
    }
    ensure!(boxes > 0 && cylinders > 0, "{boxes} boxes, {cylinders} cylinders");
    println!("volumes: {boxes} boxes, {cylinders} cylinders");

    let repairs_at_most = ticks * 1000 / 30 / ae_services::nav::REPAIR_EVERY_MS + 1;

    // Versions came in the tick `ground` committed them, far more often than
    // repairs land; the last differs from the start map only in the cells
    // the versions changed, some lower, some higher.
    ensure!(
        versions_taken > repairs_at_most,
        "versions came in {versions_taken} ticks, at most as often as repairs land ({repairs_at_most})"
    );
    let start = &map.ground;
    let (mut differ, mut rose, mut sank) = (0, 0, 0);
    for y in 0..MAP_CELLS {
        for x in 0..MAP_CELLS {
            let cell = |v: &GroundVersion| (v.surface(x, y), v.depth(x, y), v.blocked(x, y), v.material(x, y));
            let differs = cell(&shown) != cell(start);
            rose += (shown.surface(x, y) > start.surface(x, y)) as usize;
            sank += (shown.surface(x, y) < start.surface(x, y)) as usize;
            ensure!(
                !differs || changed.contains(&(x, y)),
                "cell ({x}, {y}) changed unreported"
            );
            differ += differs as usize;
        }
    }
    ensure!(sank > 0, "no crater was dug");
    ensure!(rose > 0, "no rim or ejecta was raised");
    println!(
        "ground out: {versions_taken} versions taken (seq {}), {rects_taken} rects, {differ} cells changed ({sank} lower, {rose} higher)",
        shown.seq
    );
    println!("digest {:016x} with and without", digest.short());

    // The deepest crater in the first version at the default scale, and
    // with the scale at 500%.
    let default = default.unwrap_or(0);
    let mut rt = Runtime::with_hosts(&wasm, cfg, hosts(publishing))?;
    let mut world = rt.world_with([PARAM, DEEP], 2)?;
    let deep = loop {
        ensure!(world.tick < TICKS, "no crater dug at 500%");
        rt.tick(&mut world, 2)?;
        if let Some((version, _)) = out.take() {
            break deepest(&version);
        }
    };
    ensure!(
        deep > default,
        "the deepest crater at 500% ({deep} dm) is not deeper than at 100% ({default} dm)"
    );
    println!("deepest crater: {default} dm at 100%, {deep} dm at 500%");
    Ok(())
}
