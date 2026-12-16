//! Player commands (`Runtime::tick_with`) on the skirmish game, whose
//! starting foxes hold their places until ordered (no bots here):
//! * `UnitCommand` moves for the 40 foxes at the front of a disc, sent at
//!   tick 10, away from it: only those travel
//!   far (others are at most pushed aside), nearly all of them;
//! * the same bundles in a fresh run give the same digest;
//! * invalid commands (unknown stream, a stream players may not send on,
//!   a wrong size) are dropped and counted, and the world is as without
//!   them;
//! * a command for an entity that does not exist is ignored, the same way
//!   every run;
//! * commands reach the game in bundle order, whoever sent them.
//!
//! One runtime at a time: the column arena is process-wide.

use ae_abi::engine::TERRAIN_EDIT;
use ae_sdk::nav::Position;
use ae_services::catalog::CatalogPlugin;
use ae_services::model::ModelPlugin;
use ae_services::nav::{Map, NavPlugin};
use ae_services::spatial::SpatialPlugin;
use ae_sim::input::{Command, TickBundle};
use ae_sim::runtime::{Runtime, RuntimeConfig};
use anyhow::{Result, ensure};
use std::sync::Arc;

/// Foxes a side, on the land map's opposite corners (far out of range).
const UNITS: u64 = 300;
const TICKS: u64 = 100;
const PARAM: u64 = 2048 << 24 | UNITS << 40;

fn decode<T: Copy>(bytes: &[u8]) -> T {
    unsafe { bytes.as_ptr().cast::<T>().read_unaligned() }
}

/// Final digest, the units that travelled far, commands accepted and dropped.
type Outcome = (u128, Vec<u64>, u64, u64);

/// Each tick's bundle from the tick, the `UnitCommand` stream and the
/// units' bodies.
type Script<'a> = &'a dyn Fn(u64, u64, &[(u64, Position)]) -> TickBundle;

fn run(script: Script<'_>) -> Result<Outcome> {
    let wasm = ae_sim::build::game("skirmish")?;
    let schema = ae_sim::schema::Schema::from_module(&wasm)?;
    let mut vfs = ae_vfs::Vfs::new();
    vfs.mount_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../games/skirmish/content"))?;
    let catalog = Arc::new(ae_catalog::Catalog::load(&vfs, "defs", &schema)?);
    let models = ModelPlugin::from_content(&vfs)?;
    assert!(!models.is_empty(), "the content's fox");
    let nav = NavPlugin::new(Map::LandCrossing, 256);
    let spatial = SpatialPlugin::square(nav.extent(), 64.0);
    let sensors = ae_services::sensors::SensorsPlugin::new(nav.extent());
    let cfg = RuntimeConfig {
        max_workers: 2,
        ..RuntimeConfig::default()
    };
    let mut rt = Runtime::with_hosts(
        &wasm,
        cfg,
        vec![
            Arc::new(nav),
            Arc::new(spatial),
            Arc::new(sensors),
            Arc::new(CatalogPlugin::new(catalog)),
            Arc::new(models),
        ],
    )?;
    let stream = rt
        .schema
        .components
        .iter()
        .find(|c| c.name == "UnitCommand")
        .unwrap()
        .id;
    let mut world = rt.world_for(PARAM, 2)?;
    let (mut accepted, mut dropped) = (0, 0);
    let mut start: Vec<(u64, Position)> = Vec::new();
    // Units: rows with a nav agent (not the factories).
    let units = |rt: &Runtime, world: &ae_sim::runtime::World| -> Result<Vec<(u64, Position)>> {
        let agents: std::collections::BTreeSet<u64> = rt.rows(world, "NavAgent")?.into_iter().map(|r| r.0).collect();
        Ok(rt
            .rows(world, "Position")?
            .into_iter()
            .filter(|(e, _)| agents.contains(e))
            .map(|(e, b)| (e, decode(&b)))
            .collect())
    };
    for _ in 0..TICKS {
        let now = units(&rt, &world)?;
        if world.tick == 1 {
            start = now.clone();
        }
        let bundle = script(world.tick, stream, &now);
        let s = rt.tick_with(&mut world, 2, &bundle)?;
        accepted += s.commands_in;
        dropped += s.commands_dropped;
    }
    let end = units(&rt, &world)?;
    // Units that travelled over 40 m (ordered ones run 90 ticks; units
    // they push aside move a few metres).
    let moved = end
        .iter()
        .zip(&start)
        .filter(|((_, a), (_, b))| ae_math::hypot(a.x - b.x, a.y - b.y) > 40.0)
        .map(|((e, _), _)| *e)
        .collect();
    Ok((rt.digest(&world)?.total, moved, accepted, dropped))
}

/// The 40 foxes at the front of the disc toward where they are sent
/// (largest x + y), so none has to push through the others.
fn chosen(units: &[(u64, Position)]) -> Vec<(u64, Position)> {
    let mut v = units.to_vec();
    v.sort_by(|a, b| (b.1.x + b.1.y).total_cmp(&(a.1.x + a.1.y)).then(a.0.cmp(&b.0)));
    v.truncate(40);
    v
}

fn orders(tick: u64, stream: u64, units: &[(u64, Position)]) -> TickBundle {
    let mut b = TickBundle::new(tick);
    if tick == 10 {
        for (e, body) in &chosen(units) {
            b.commands.push(ae_bot::unit_command(
                0,
                stream,
                *e,
                ae_bot::MOVE,
                false,
                body.x + 300.0,
                body.y + 200.0,
            ));
        }
    }
    b
}

#[test]
fn commands_reach_the_sim_identically() -> Result<()> {
    // No commands: nothing moves.
    let (idle, moved, ..) = run(&|t, _, _| TickBundle::new(t))?;
    ensure!(moved.is_empty(), "{} units moved without orders", moved.len());

    // Orders for 40 units: those move.
    let sent = std::cell::RefCell::new(Vec::new());
    let (ordered, moved, accepted, dropped) = run(&|t, s, units| {
        if t == 10 {
            sent.borrow_mut().extend(chosen(units).iter().map(|(e, _)| *e));
        }
        orders(t, s, units)
    })?;
    ensure!(accepted == 40 && dropped == 0, "accepted {accepted}, dropped {dropped}");
    ensure!(ordered != idle, "the orders changed the world");
    let mut sent = sent.into_inner();
    sent.sort_unstable();
    let mut far = moved.clone();
    far.sort_unstable();
    // Only ordered units travel far, and nearly all of them do (one may be
    // blocked or its goal unreachable for its class).
    ensure!(
        far.iter().all(|e| sent.binary_search(e).is_ok()),
        "a unit nobody ordered travelled far"
    );
    ensure!(far.len() >= 36, "{} of the 40 ordered units travelled far", far.len());

    // The same bundles again: the same world.
    let (again, ..) = run(&orders)?;
    ensure!(again == ordered, "replaying the bundles gave another digest");

    // Invalid commands next to the valid ones: dropped, world unchanged.
    let with_junk = |t: u64, s: u64, units: &[(u64, Position)]| {
        let mut b = orders(t, s, units);
        if t == 10 {
            b.commands.insert(
                0,
                Command {
                    player: 0,
                    stream: 0xDEAD_BEEF,
                    bytes: vec![0; 32],
                },
            );
            b.commands.push(Command {
                player: 1,
                stream: TERRAIN_EDIT,
                bytes: vec![0; 32],
            });
            b.commands.push(Command {
                player: 1,
                stream: s,
                bytes: vec![0; 5],
            });
        }
        b
    };
    let (junk, _, accepted, dropped) = run(&with_junk)?;
    ensure!(accepted == 40 && dropped == 3, "accepted {accepted}, dropped {dropped}");
    ensure!(junk == ordered, "dropped commands changed the world");

    // A command for an entity that does not exist: no error, same each run.
    let ghost = |t: u64, s: u64, units: &[(u64, Position)]| {
        let mut b = orders(t, s, units);
        if t == 10 {
            b.commands.push(ae_bot::unit_command(
                0,
                s,
                0x7777_0000_0123_4567,
                ae_bot::MOVE,
                false,
                100.0,
                100.0,
            ));
        }
        b
    };
    let (g1, moved, ..) = run(&ghost)?;
    let (g2, ..) = run(&ghost)?;
    ensure!(
        g1 == g2 && moved.len() >= 36,
        "an order for a missing entity: digests {g1:x} / {g2:x}, {} moved",
        moved.len()
    );

    // Another player's orders to stay, before the 40: the last order counts.
    let stay_first = |t: u64, s: u64, units: &[(u64, Position)]| {
        let mut b = TickBundle::new(t);
        if t == 10 {
            for (e, at) in &chosen(units) {
                b.commands
                    .push(ae_bot::unit_command(1, s, *e, ae_bot::MOVE, false, at.x, at.y));
            }
        }
        b.commands.extend(orders(t, s, units).commands);
        b
    };
    let (_, moved, accepted, _) = run(&stay_first)?;
    ensure!(
        accepted == 80 && moved.len() >= 36,
        "accepted {accepted}; {} of 40 followed their last order",
        moved.len()
    );
    println!(
        "idle {:016x}, ordered {:016x}, with a missing entity {:016x}",
        idle as u64, ordered as u64, g1 as u64
    );
    Ok(())
}
