//! Player commands (`Runtime::tick_with`) on the skirmish game, whose
//! starting units hold their places until ordered (no bots here):
//! * `Order` moves for the 40 units at the front of a disc, sent at
//!   tick 10, away from it: only those travel
//!   far (others are at most pushed aside), nearly all of them;
//! * the same bundles in a fresh run give the same digest;
//! * invalid commands (unknown stream, a stream players may not send on,
//!   a wrong size) are dropped and counted, and the world is as without
//!   them;
//! * a command for an entity that does not exist is ignored, the same way
//!   every run;
//! * commands reach the game in bundle order, whoever sent them.
//! * commands for units that are not the sender's, whoever their bytes say
//!   they are from, and commands to go nowhere on a map are refused;
//! * `MoveOrder` and `OrderPoint` are the game's to send, not a player's.

use ae_abi::engine::{MOVE_ORDER, ORDER_POINT, TERRAIN_EDIT};
use ae_sdk::nav::{MoveOrder, OrderPoint, Position, Team};
use ae_services::catalog::CatalogPlugin;
use ae_services::model::ModelPlugin;
use ae_services::nav::{Map, NavPlugin};
use ae_services::spatial::SpatialPlugin;
use ae_sim::input::{Command, TickBundle};
use ae_sim::runtime::{Digest, Runtime, RuntimeConfig};
use anyhow::{Result, ensure};
use std::sync::Arc;

/// Units a side, on the land map's opposite corners (far out of range).
const UNITS: u64 = 300;
const TICKS: u64 = 100;
const PARAM: u64 = 2048 << 24 | UNITS << 40;

fn decode<T: Copy>(bytes: &[u8]) -> T {
    unsafe { bytes.as_ptr().cast::<T>().read_unaligned() }
}

/// Final digest, the units that travelled far, commands accepted and dropped.
type Outcome = (Digest, Vec<u64>, u64, u64);

/// The digest of the world but for the count of events sent so far, which a
/// refused command is in.
fn state(d: &Digest) -> Vec<&(String, u128, u64)> {
    d.parts.iter().filter(|p| p.0 != "(events)").collect()
}

/// A unit, where it stands, and its allyteam.
type Unit = (u64, Position, u32);

/// Each tick's bundle from the tick, the `Order` stream and the
/// units.
type Script<'a> = &'a dyn Fn(u64, u64, &[Unit]) -> TickBundle;

fn run(script: Script<'_>) -> Result<Outcome> {
    let wasm = ae_sim::build::game("skirmish")?;
    let schema = ae_sim::schema::Schema::from_module(&wasm)?;
    let mut vfs = ae_vfs::Vfs::new();
    vfs.mount_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../games/skirmish/content"))?;
    let catalog = Arc::new(ae_catalog::Catalog::load(&vfs, "defs", &schema)?);
    let models = ModelPlugin::from_content(&vfs)?;
    assert!(!models.is_empty(), "the content's models");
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
    let stream = rt.schema.components.iter().find(|c| c.name == "Order").unwrap().id;
    // Whatever else a module takes from players has no check of whose units
    // it is for.
    let mut taken: Vec<&str> = (rt.schema.components.iter())
        .filter(|c| rt.is_command_stream(c.id))
        .map(|c| c.name.as_str())
        .collect();
    taken.sort_unstable();
    ensure!(
        taken == ["Order", "OrderPath", "OrderUnits"],
        "players may send {taken:?}"
    );
    let mut world = rt.world_for(PARAM, 2)?;
    let (mut accepted, mut dropped) = (0, 0);
    let mut start: Vec<Unit> = Vec::new();
    // Units: rows with a nav agent (not the factories).
    let units = |rt: &Runtime, world: &ae_sim::runtime::World| -> Result<Vec<Unit>> {
        let agents: std::collections::BTreeSet<u64> = rt.rows(world, "NavAgent")?.into_iter().map(|r| r.0).collect();
        let teams: std::collections::BTreeMap<u64, Vec<u8>> = rt.rows(world, "Team")?.into_iter().collect();
        Ok(rt
            .rows(world, "Position")?
            .into_iter()
            .filter(|(e, _)| agents.contains(e))
            .map(|(e, b)| (e, decode(&b), decode::<Team>(&teams[&e]).ally))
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
        .filter(|((_, a, _), (_, b, _))| ae_math::hypot(a.x - b.x, a.y - b.y) > 40.0)
        .map(|((e, ..), _)| *e)
        .collect();
    Ok((rt.digest(&world)?, moved, accepted, dropped))
}

/// The 40 units at the front of the disc toward where they are sent
/// (largest x + y), so none has to push through the others.
fn chosen(units: &[Unit]) -> Vec<Unit> {
    let mut v = units.to_vec();
    v.sort_by(|a, b| (b.1.x + b.1.y).total_cmp(&(a.1.x + a.1.y)).then(a.0.cmp(&b.0)));
    v.truncate(40);
    v
}

fn orders(tick: u64, stream: u64, units: &[Unit]) -> TickBundle {
    let mut b = TickBundle::new(tick);
    if tick == 10 {
        for (e, body, ally) in &chosen(units) {
            b.commands.push(ae_bot::unit_command(
                *ally,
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
            sent.borrow_mut().extend(chosen(units).iter().map(|(e, ..)| *e));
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
    let with_junk = |t: u64, s: u64, units: &[Unit]| {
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
    let ghost = |t: u64, s: u64, units: &[Unit]| {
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
        "an order for a missing entity: digests {:x} / {:x}, {} moved",
        g1.total,
        g2.total,
        moved.len()
    );

    // Orders to stay, the units' own player's among another's (who has no say),
    // before the 40: the last order counts.
    let stay_first = |t: u64, s: u64, units: &[Unit]| {
        let mut b = TickBundle::new(t);
        if t == 10 {
            for (e, at, ally) in &chosen(units) {
                for player in [1 - ally, *ally, 1 - ally] {
                    b.commands
                        .push(ae_bot::unit_command(player, s, *e, ae_bot::MOVE, false, at.x, at.y));
                }
            }
        }
        b.commands.extend(orders(t, s, units).commands);
        b
    };
    let (_, moved, accepted, _) = run(&stay_first)?;
    ensure!(
        accepted == 160 && moved.len() >= 36,
        "accepted {accepted}; {} of 40 followed their last order",
        moved.len()
    );

    // Orders for another allyteam's units, of every kind and whoever they say
    // they are from: as if never sent. So are those for nowhere on a map,
    // for units of the sender's own.
    let foreign = |t: u64, s: u64, units: &[Unit]| {
        let mut b = TickBundle::new(t);
        if t == 10 {
            let enemy = units.iter().find(|u| u.2 != chosen(units)[0].2).unwrap().0;
            for (e, at, ally) in chosen(units) {
                let (other, x, y) = (1 - ally, at.x + 300.0, at.y + 200.0);
                for kind in [ae_bot::MOVE, ae_bot::FIGHT, ae_bot::STOP] {
                    b.commands.push(ae_bot::unit_command(other, s, e, kind, false, x, y));
                }
                b.commands.push(ae_bot::attack_command(other, s, e, enemy, false));
                b.commands.push(ae_bot::stance_command(other, s, e, 2, 4));
                let mut forged = ae_bot::unit_command(other, s, e, ae_bot::MOVE, false, x, y);
                // Its sender field (`Order::player`).
                forged.bytes[72..76].copy_from_slice(&ally.to_le_bytes());
                b.commands.push(forged);
            }
        }
        b
    };
    let (untouched, _, accepted, dropped) = run(&foreign)?;
    ensure!(
        accepted == 240 && dropped == 0,
        "accepted {accepted}, dropped {dropped}"
    );
    ensure!(
        state(&untouched) == state(&idle),
        "a player's orders changed the world of another's units"
    );
    let nowhere = |t: u64, s: u64, units: &[Unit]| {
        let mut b = TickBundle::new(t);
        if t == 10 {
            for ((e, at, ally), far) in chosen(units)
                .into_iter()
                .zip([f32::NAN, f32::INFINITY, -f32::MAX, 1e30])
            {
                b.commands
                    .push(ae_bot::unit_command(ally, s, e, ae_bot::MOVE, false, far, at.y));
                b.commands
                    .push(ae_bot::unit_command(ally, s, e, ae_bot::FIGHT, false, at.x, far));
            }
        }
        b
    };
    let (untouched, ..) = run(&nowhere)?;
    ensure!(
        state(&untouched) == state(&idle),
        "an order for nowhere changed the world"
    );

    // Nonsense for units of the sender's own: whatever it does to them, the
    // sim goes on.
    let nonsense = |t: u64, s: u64, units: &[Unit]| {
        let mut b = TickBundle::new(t);
        if (10..40).contains(&t) {
            let own = chosen(units);
            for (k, (e, at, ally)) in own.iter().enumerate() {
                let targets = [*e, own[0].0, 0, u64::MAX, 0x7777_0000_0123_4567];
                b.commands
                    .push(ae_bot::attack_command(*ally, s, *e, targets[k % 5], k % 2 == 0));
                let kind = [0, ae_bot::MOVE, ae_bot::STANCE, 6, u32::MAX][(k + t as usize) % 5];
                let mut c = ae_bot::unit_command(*ally, s, *e, kind, true, at.x, at.y);
                // Every option (`Order::options`).
                c.bytes[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
                b.commands.push(c);
            }
        }
        b
    };
    run(&nonsense)?;

    // Off the map, but somewhere: the unit goes as far as it can.
    let off_map = |t: u64, s: u64, units: &[Unit]| {
        let mut b = TickBundle::new(t);
        if t == 10 {
            let go = |(e, at, ally): &Unit| ae_bot::unit_command(*ally, s, *e, ae_bot::MOVE, false, 1e6, at.y);
            b.commands.extend(chosen(units).iter().map(go));
        }
        b
    };
    run(&off_map)?;

    // What the game orders nav with is not a player's to send: it would pass
    // the game's check by, and a bad one stops the sim.
    let direct = |t: u64, _: u64, units: &[Unit]| {
        let mut b = TickBundle::new(t);
        if t == 10 {
            let sizes = [
                (MOVE_ORDER, size_of::<MoveOrder>()),
                (ORDER_POINT, size_of::<OrderPoint>()),
            ];
            b.commands.extend(sizes.map(|(stream, size)| Command {
                player: units[0].2,
                stream,
                bytes: vec![0; size],
            }));
        }
        b
    };
    let (untouched, _, accepted, dropped) = run(&direct)?;
    ensure!(accepted == 0 && dropped == 2, "accepted {accepted}, dropped {dropped}");
    ensure!(state(&untouched) == state(&idle), "dropped orders changed the world");
    println!(
        "idle {:016x}, ordered {:016x}, with a missing entity {:016x}",
        idle.short(),
        ordered.short(),
        g1.short()
    );
    Ok(())
}
