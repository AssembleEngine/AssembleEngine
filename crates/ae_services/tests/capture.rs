//! End-of-tick captures (`Runtime::capture`) on the skirmish game.
//!
//! * Capturing `Body` and `NavAgent` fields after every tick leaves the
//!   world exactly as without it: the same final digest through a fight
//!   (the armies start in range), deaths, removals and the factories' first
//!   units (entity indices recycled). A cached flecs query would have
//!   created an entity per capture and shifted the ids the factories get.
//! * Every unit is captured every tick, and the captured words equal the
//!   components' bytes, matched by entity.
//! * Publishing landed ground changes (`NavPlugin::ground`: the killed
//!   foxes' craters) leaves the world unchanged too, and the published
//!   terrain differs from the map it started as only inside the published
//!   rectangle.
//!
//! The column arena is process-wide, so this file holds one test.

use ae_sdk::nav::{Body, NavAgent};
use ae_services::anim::AnimPlugin;
use ae_services::catalog::CatalogPlugin;
use ae_services::fx::FxPlugin;
use ae_services::nav::{GroundFeed, Map, NavPlugin};
use ae_services::spatial::SpatialPlugin;
use ae_sim::capture::{Capture, CaptureSpec};
use ae_sim::runtime::{Runtime, RuntimeConfig};
use anyhow::{Result, ensure};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Foxes a side.
const UNITS: u64 = 200;
const MAP_CELLS: i32 = 256;
/// Past the factories' first units (they start a minute in).
const TICKS: u64 = 2000;
/// The bases on a 500 m square inside the map: the two discs start within
/// weapon range of each other.
const PARAM: u64 = 500 << 24 | UNITS << 40;

const FIELDS: [(&str, &str); 7] = [
    ("Body", "x"),
    ("Body", "y"),
    ("Body", "vx"),
    ("Body", "vy"),
    ("Body", "radius"),
    ("NavAgent", "profile"),
    ("NavAgent", "mode"),
];

fn decode<T: Copy>(bytes: &[u8]) -> T {
    assert_eq!(bytes.len(), size_of::<T>());
    unsafe { bytes.as_ptr().cast::<T>().read_unaligned() }
}

#[test]
fn capturing_every_tick_leaves_the_world_unchanged() -> Result<()> {
    let wasm = ae_sim::build::game("skirmish")?;
    let schema = ae_sim::schema::Schema::from_module(&wasm)?;
    let mut vfs = ae_vfs::Vfs::new();
    vfs.mount_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../games/skirmish/content"))?;
    let catalog = Arc::new(ae_catalog::Catalog::load(&vfs, "defs", &schema)?);
    let anim = AnimPlugin::from_content(&vfs, 1.0 / 30.0)?.expect("the content's fox");
    let nav = NavPlugin::new(Map::LandCrossing, MAP_CELLS);
    let spatial = SpatialPlugin::square(nav.extent(), 64.0);
    let hosts = |nav: NavPlugin| -> Vec<Arc<dyn ae_sim::host::HostPlugin>> {
        vec![
            Arc::new(nav),
            Arc::new(spatial),
            Arc::new(CatalogPlugin::new(catalog.clone())),
            Arc::new(anim.clone()),
            Arc::new(FxPlugin::new(None)),
        ]
    };
    let cfg = RuntimeConfig {
        max_workers: 2,
        range_rows: 128,
        parallel_min_rows: 256,
        ..RuntimeConfig::default()
    };
    // The plain run: no capture, no ground feed.
    let plain_digest = {
        let mut rt = Runtime::with_hosts(&wasm, cfg, hosts(nav.clone()))?;
        let mut plain = rt.world_for(PARAM, 2)?;
        for _ in 0..TICKS {
            rt.tick(&mut plain, 2)?;
        }
        rt.digest(&plain)?
    };

    let feed = Arc::new(GroundFeed::default());
    let nav = NavPlugin {
        ground: Some(feed.clone()),
        ..nav
    };
    let mut rt = Runtime::with_hosts(&wasm, cfg, hosts(nav))?;
    let spec = CaptureSpec::new(&rt.schema, &FIELDS)?;
    ensure!(
        CaptureSpec::new(&rt.schema, &[("Body", "nope")]).is_err(),
        "unknown fields are rejected"
    );

    let mut world = rt.world_for(PARAM, 2)?;
    let mut capture = Capture::default();
    let mut first: Option<Vec<u64>> = None;
    let mut recycled = 0;
    for _ in 0..TICKS {
        rt.tick(&mut world, 2)?;
        rt.capture(&world, &spec, &mut capture)?;
        ensure!(capture.tick == world.tick);
        // The units (`Body` and `NavAgent`; a factory has no agent).
        let units = rt.rows(&world, "NavAgent")?.len();
        ensure!(
            capture.len() == units,
            "tick {}: {} rows captured of {units} units",
            world.tick,
            capture.len()
        );
        // New units on the indices of removed ones (a later generation).
        let start = first.get_or_insert_with(|| capture.entities.clone());
        recycled = capture
            .entities
            .iter()
            .filter(|e| (*e >> 32) != 0 && start.iter().any(|s| *s as u32 == **e as u32))
            .count();
    }
    let captured_digest = rt.digest(&world)?;
    ensure!(
        captured_digest == plain_digest,
        "capturing (and the ground feed) changed the world: {:032x} vs {:032x}",
        captured_digest.total,
        plain_digest.total
    );
    ensure!(recycled > 0, "no factory unit took a removed unit's index");

    // The last capture equals the components, by entity.
    let bodies: BTreeMap<u64, Body> = rt
        .rows(&world, "Body")?
        .into_iter()
        .map(|(e, b)| (e, decode(&b)))
        .collect();
    let agents: BTreeMap<u64, NavAgent> = rt
        .rows(&world, "NavAgent")?
        .into_iter()
        .map(|(e, a)| (e, decode(&a)))
        .collect();
    ensure!(capture.len() == agents.len());
    let mut moving = 0;
    for (r, e) in capture.entities.iter().enumerate() {
        let (b, a) = (&bodies[e], &agents[e]);
        let want = [
            b.x.to_bits(),
            b.y.to_bits(),
            b.vx.to_bits(),
            b.vy.to_bits(),
            b.radius.to_bits(),
            a.profile,
            a.mode,
        ];
        let got: Vec<u32> = capture.columns.iter().map(|c| c[r]).collect();
        ensure!(got == want, "entity {e:#x}: captured {got:?}, components {want:?}");
        moving += (b.vx != 0.0 || b.vy != 0.0) as usize;
    }
    ensure!(moving > 0, "units are moving at the end");
    println!("{recycled} units on recycled indices at tick {TICKS}");

    // The ground feed: the craters landed; the published terrain differs
    // from the start map only inside the rectangle, and only lower.
    let update = feed
        .take()
        .ok_or_else(|| anyhow::anyhow!("no crater's ground change was published"))?;
    ensure!(feed.take().is_none(), "taking empties the feed");
    let start = ae_nav::scenario::land_crossing_terrain(MAP_CELLS);
    let (t, (x0, y0, x1, y1)) = (&update.terrain, update.cells);
    ensure!(
        update.version == t.version && t.version >= 2,
        "version {} of terrain {}",
        update.version,
        t.version
    );
    let (mut inside, mut outside) = (0, 0);
    for y in 0..MAP_CELLS {
        for x in 0..MAP_CELLS {
            let i = (y * MAP_CELLS + x) as usize;
            let differs = (t.height[i], t.depth(i), t.blocked[i], t.material[i])
                != (start.height[i], start.depth(i), start.blocked[i], start.material[i]);
            ensure!(t.height[i] <= start.height[i], "cell ({x}, {y}) rose");
            if (x0..=x1).contains(&x) && (y0..=y1).contains(&y) {
                inside += differs as usize;
            } else {
                outside += differs as usize;
            }
        }
    }
    ensure!(
        inside > 0 && outside == 0,
        "{inside} changed cells inside ({x0}, {y0})..=({x1}, {y1}), {outside} outside"
    );
    println!(
        "ground feed: version {}, {inside} cells changed in ({x0}, {y0})..=({x1}, {y1})",
        update.version
    );
    println!(
        "{} rows captured per tick, {moving} moving at tick {TICKS}; digest {:016x} with and without",
        capture.len(),
        captured_digest.short()
    );
    Ok(())
}
