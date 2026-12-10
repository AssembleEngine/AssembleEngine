//! The ground feed (`NavPlugin::ground`) on the skirmish game.
//!
//! * Publishing landed ground changes (the killed foxes' craters) leaves
//!   the world exactly as without it: the same final digest through a
//!   fight (the armies start in range), deaths, removals and the
//!   factories' first units, which take removed units' indices with a
//!   later generation.
//! * Nav hands its patches over the tick it commits them, more often than
//!   its repairs land; applied to the start map they differ from it only
//!   in the cells they report: craters dug down, rims and ejecta raised.
//! * Ground versions (`NavPlugin::ground_out`) leave the world as
//!   unchanged as the feed: that run publishes both. After every tick, the
//!   version taken equals nav's committed ground (the feed's patches
//!   applied to the start map), cell for cell, so after a repair it is the
//!   ground that repair landed; the cells it changed lie in the rects taken
//!   with it.
//! * The second game parameter's crater scale (500%) digs deeper craters.
//!
//! The column arena is process-wide, so this file holds one test.

use ae_ground::out::GroundOut;
use ae_ground::version::GroundVersion;
use ae_services::catalog::CatalogPlugin;
use ae_services::model::ModelPlugin;
use ae_services::nav::{GroundFeed, Map, NavPlugin};
use ae_services::spatial::SpatialPlugin;
use ae_sim::runtime::{Runtime, RuntimeConfig};
use anyhow::{Result, ensure};
use std::sync::Arc;

/// Foxes a side.
const UNITS: u64 = 200;
const MAP_CELLS: i32 = 256;
/// Past the factories' first units (they start a minute in).
const TICKS: u64 = 2000;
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
    assert!(!models.is_empty(), "the content's fox");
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
    // The plain run: no ground feed, no ground versions.
    let plain_digest = {
        let mut rt = Runtime::with_hosts(&wasm, cfg, hosts(nav.clone()))?;
        let mut plain = rt.world_for(PARAM, 2)?;
        for _ in 0..TICKS {
            rt.tick(&mut plain, 2)?;
        }
        rt.digest(&plain)?
    };

    let feed = Arc::new(GroundFeed::default());
    let out = Arc::new(GroundOut::default());
    let nav = NavPlugin {
        ground: Some(feed.clone()),
        ground_out: Some(out.clone()),
        ..nav
    };
    let mut rt = Runtime::with_hosts(&wasm, cfg, hosts(nav.clone()))?;

    let mut world = rt.world_for(PARAM, 2)?;
    let mut first: Option<Vec<u64>> = None;
    let mut ground = ae_services::nav::Ground::new(ae_nav::scenario::land_crossing_terrain(MAP_CELLS));
    let (mut changed, mut ticks_with_patches) = (std::collections::BTreeSet::new(), 0);
    let map = ae_nav::scenario::land_crossing_terrain(MAP_CELLS);
    let deepest = |t: &ae_nav::terrain::Terrain| {
        (0..t.geom.cells_y)
            .flat_map(|y| (0..t.geom.cells_x).map(move |x| (x, y)))
            .map(|(x, y)| map.surface(x, y) - t.surface(x, y))
            .max()
            .unwrap_or(0)
    };
    // The ground version shown: the start map's until one is taken.
    let mut shown: Arc<GroundVersion> = Arc::clone(&map.ground);
    let (mut versions_taken, mut rects_taken) = (0u64, 0usize);
    // The deepest crater the first patches dug.
    let mut default = None;
    for _ in 0..TICKS {
        rt.tick(&mut world, 2)?;
        let patches = feed.take();
        ticks_with_patches += !patches.is_empty() as u64;
        if let Some((version, rects)) = out.take() {
            ensure!(
                version.seq > shown.seq,
                "version {} taken after {}",
                version.seq,
                shown.seq
            );
            ensure!(!rects.is_empty(), "version {} taken with no rects", version.seq);
            // Every cell that changed lies in a rect taken with it.
            for y in 0..MAP_CELLS {
                for x in 0..MAP_CELLS {
                    let cell = |v: &GroundVersion| (v.bed(x, y), v.blocked(x, y), v.material(x, y));
                    ensure!(
                        cell(&version) == cell(&shown)
                            || rects
                                .iter()
                                .any(|&(x0, y0, x1, y1)| (x0..=x1).contains(&x) && (y0..=y1).contains(&y)),
                        "cell ({x}, {y}) changed outside the rects of version {}",
                        version.seq
                    );
                }
            }
            versions_taken += 1;
            rects_taken += rects.len();
            shown = version;
        }
        changed.extend(ground.apply(patches));
        // The version shown is nav's committed ground: the feed's patches
        // applied to the start map.
        let committed = &ground.terrain.ground;
        ensure!(
            (shown.cells_x, shown.cells_y, shown.water_level, shown.wet)
                == (
                    committed.cells_x,
                    committed.cells_y,
                    committed.water_level,
                    committed.wet
                ),
            "the version shown differs from nav's ground in shape or water at tick {}",
            world.tick
        );
        for y in 0..MAP_CELLS {
            for x in 0..MAP_CELLS {
                let cell = |v: &GroundVersion| (v.bed(x, y), v.blocked(x, y), v.material(x, y));
                ensure!(
                    cell(&shown) == cell(committed),
                    "cell ({x}, {y}) of version {} differs from nav's ground at tick {}",
                    shown.seq,
                    world.tick
                );
            }
        }
        if ticks_with_patches == 1 && default.is_none() {
            default = Some(deepest(&ground.terrain));
        }
        // The units (a factory has no `NavAgent`) after the first tick.
        if first.is_none() {
            first = Some(rt.rows(&world, "NavAgent")?.into_iter().map(|(e, _)| e).collect());
        }
    }
    let digest = rt.digest(&world)?;
    ensure!(
        digest == plain_digest,
        "the ground feed changed the world: {:032x} vs {:032x}",
        digest.total,
        plain_digest.total
    );
    // New units on the indices of removed ones (a later generation).
    let first = first.unwrap_or_default();
    let recycled = rt
        .rows(&world, "NavAgent")?
        .into_iter()
        .filter(|(e, _)| (*e >> 32) != 0 && first.iter().any(|s| *s as u32 == *e as u32))
        .count();
    ensure!(recycled > 0, "no factory unit took a removed unit's index");
    println!("{recycled} units on recycled indices at tick {TICKS}");
    let repairs_at_most = TICKS * 1000 / 30 / ae_services::nav::REPAIR_EVERY_MS + 1;

    // The ground feed: patches came in the tick nav committed them, far
    // more often than repairs land; the ground they make differs from the
    // start map only in the cells they reported, some lower, some higher.
    ensure!(
        ticks_with_patches > repairs_at_most,
        "patches came in {ticks_with_patches} ticks, at most as often as repairs land ({repairs_at_most})"
    );
    let (t, start) = (&ground.terrain, &map);
    let (mut differ, mut rose, mut sank) = (0, 0, 0);
    for y in 0..MAP_CELLS {
        for x in 0..MAP_CELLS {
            let cell =
                |t: &ae_nav::terrain::Terrain| (t.surface(x, y), t.depth(x, y), t.blocked_xy(x, y), t.material(x, y));
            let differs = cell(t) != cell(start);
            rose += (t.surface(x, y) > start.surface(x, y)) as usize;
            sank += (t.surface(x, y) < start.surface(x, y)) as usize;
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
        "ground feed: version {}, {differ} cells changed ({sank} lower, {rose} higher), patches in {ticks_with_patches} ticks",
        t.version
    );
    ensure!(
        versions_taken > repairs_at_most,
        "versions came in {versions_taken} ticks"
    );
    println!(
        "ground out: {versions_taken} versions taken (seq {}), {rects_taken} rects",
        shown.seq
    );
    println!("digest {:016x} with and without", digest.short());

    // The deepest crater in the first patches at the default scale, and
    // with the scale at 500%.
    let default = default.unwrap_or(0);
    let mut rt = Runtime::with_hosts(&wasm, cfg, hosts(nav))?;
    let mut world = rt.world_with([PARAM, DEEP], 2)?;
    let mut deep = ae_services::nav::Ground::new(map.clone());
    let deep = loop {
        ensure!(world.tick < TICKS, "no crater dug at 500%");
        rt.tick(&mut world, 2)?;
        if !deep.apply(feed.take()).is_empty() {
            break deepest(&deep.terrain);
        }
    };
    ensure!(
        deep > default,
        "the deepest crater at 500% ({deep} dm) is not deeper than at 100% ({default} dm)"
    );
    println!("deepest crater: {default} dm at 100%, {deep} dm at 500%");
    Ok(())
}
