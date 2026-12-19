//! Lockstep client (`--connect ADDR --invite INVITE`): runs the world the
//! command line names, tick `t` only with the relay's bundle `t`. The invite
//! is one of those the relay prints: it names the relay's certificate and
//! the player this client is, or the spectator: that one runs the world and
//! sends nothing.
//!
//! With `--script orders` it plays its player P: at the script's order ticks
//! it sends up to 32 of the orders the replay script would give player P,
//! for the first tick they can reach the relay in time for
//! (`ae_net::playout`). Digests go to the relay at every
//! checkpoint tick and at the end. `--latency/--jitter/--loss` emulate a bad
//! network on what this client sends, and `--outage` cuts it off both ways for
//! a while. A lost connection is made again, and a client started again with
//! the same invite catches up from tick 0 (`ae_net::client`), or with
//! `--trust-images` from a player's image of the world while its own replay
//! of the bundles checks it. `--save FILE` writes the world as the game
//! ended. `--inject TICK:Component.field:ROW`
//! makes this client diverge (the relay must notice). With `--script bot`
//! (the skirmish game) player P is allyteam P's bot of
//! `ae_bot::SkirmishBot::pair` instead, sending what it decides the same way.
//!
//! `--rematch TICK` asks for a rematch at that tick of every game: it begins
//! when the other players have asked too, with a new world here.

use super::replay::orders;
use super::setup::Setup;
use super::{Opts, Script};
use ae_net::client::Session;
use ae_net::{DESYNC, Emulator, IN_SYNC, Invite, REMATCH, Seat, State};
use ae_sim::input::Command;
use anyhow::{Context, Result, bail};
use std::net::SocketAddr;
use std::time::Duration;

/// Orders a player sends per order tick, at most.
const MAX_ORDERS: usize = 32;

pub fn run(o: &Opts, relay: &str, invite: &str) -> Result<bool> {
    let relay: SocketAddr = relay.parse().with_context(|| format!("relay address {relay}"))?;
    let invite: Invite = invite.parse()?;
    let setup = Setup::new(o, None)?;
    let params = o.params();
    let h = setup.header(params, o.checkpoint_every.max(1))?;
    let mut outage = o.outage;
    loop {
        if let Some(in_sync) = play(o, &setup, relay, invite, h.clone(), outage.take())? {
            return Ok(in_sync);
        }
    }
}

/// One game, with a world of its own: whether it ended in sync, or `None` if
/// the players began another.
fn play(
    o: &Opts,
    setup: &Setup,
    relay: SocketAddr,
    invite: Invite,
    h: ae_replay::Header,
    outage: Option<(Duration, Duration)>,
) -> Result<Option<bool>> {
    let params = o.params();
    let workers = o.workers[0];
    let mut rt = setup.runtime(workers, o.range_rows)?;
    let mut world = rt.world_with(params, workers)?;

    let net = Emulator::new(o.latency, o.jitter, o.loss, o.seed ^ 0x9E37);
    let mut session = Session::connect(relay, invite, h, net)?;
    if o.trust_images {
        session.trust_images();
    }
    if let Some(hz) = o.join_replay_hz {
        session.limit_replay(hz);
    }
    if let Some((after, length)) = outage {
        session.cut(after, length);
    }
    let mut bot = None;
    let mut sent_orders = 0usize;
    // Most bundles waiting at once (how far ahead the relay ran), and the
    // tick that waited.
    let mut most_queued = (0usize, 0u64);
    let mut rtt_ms = 0.0f64;
    let mut states: Vec<State> = Vec::new();
    let closed = loop {
        session.poll()?;
        session.accept_snapshot(&mut rt, &mut world)?;
        if let Some(closed) = session.closed() {
            break closed.clone();
        }
        if let Some(all) = session.statuses() {
            for (i, s) in all.iter().enumerate() {
                if states.get(i) != Some(&s.state) {
                    eprintln!(
                        "{} is {}: ping {} ms, load {}%, {:.1} s behind",
                        s.seat,
                        s.state,
                        s.rtt.as_millis(),
                        s.load,
                        s.behind.as_secs_f32()
                    );
                }
            }
            states = all.iter().map(|s| s.state).collect();
        }
        if session.queued() > most_queued.0 {
            most_queued = (session.queued(), world.tick);
        }
        // Run the next tick if its bundle is here; one a pass, so that a long
        // queue of them does not keep the connection waiting.
        let ran = session.ready();
        if let Some(seat) = session.seat().filter(|_| ran) {
            rtt_ms = session.rtt().as_secs_f64() * 1000.0;
            let player = match seat {
                Seat::Player(n) => Some(n),
                Seat::Spectator(_) => None,
            };
            let mine: Vec<Command> = match o.script {
                _ if player.is_none() => Vec::new(),
                // Catching up: these ticks' orders were given long ago.
                _ if !session.live() => Vec::new(),
                Script::None => Vec::new(),
                Script::Bot => {
                    let player = player.unwrap_or_default();
                    if bot.is_none() {
                        let mut pair = ae_bot::SkirmishBot::pair(&rt)?.into_iter();
                        bot = Some(pair.nth(player as usize).context("--script bot plays player 0 or 1")?);
                    }
                    let mut c = Vec::new();
                    bot.as_ref().unwrap().commands(&rt, &world, &mut c)?;
                    c.into_iter().take(MAX_ORDERS).collect()
                }
                _ => orders(&rt, &world)?
                    .commands
                    .into_iter()
                    .filter(|c| Some(c.player) == player)
                    .take(MAX_ORDERS)
                    .collect(),
            };
            sent_orders += mine.len();
            session.order(mine)?;
            if let Some(fault) = &o.inject
                && let Some(e) = fault.apply(&rt, &mut world)?
            {
                eprintln!(
                    "{seat}: injected a fault in {}.{} of entity {e:#x} after tick {}",
                    fault.component, fault.field, fault.tick
                );
            }
            let (bundle, _) = session.take().expect("it is here");
            rt.tick_with(&mut world, workers, &bundle)?;
        }
        if o.rematch.is_some_and(|at| world.tick >= at) {
            session.rematch()?;
        }
        if session.wants_digest() {
            session.report(&rt.digest(&world)?)?;
            session.publish_snapshot(&rt, &world)?;
        }
        session.flush()?;
        if !ran {
            std::thread::sleep(Duration::from_micros(500));
        }
    };
    if closed.code == Some(REMATCH) {
        println!("rematch: the game ended at tick {}", world.tick);
        return Ok(None);
    }
    let (Some(seat), Some(IN_SYNC | DESYNC)) = (session.seat(), closed.code) else {
        bail!("no game with the relay at {relay}: {}", closed.reason);
    };
    match &o.save {
        // As the client's autosave: only a world this client computed.
        Some(path) if session.unchecked() => {
            eprintln!("{path} not written: the world is a player's image that this client's replay never replaced")
        }
        Some(path) => ae_sim::runtime::snapshot::write_file(path, &rt.snapshot(&world)?)?,
        None => {}
    }
    let digest = rt.digest(&world)?;
    println!(
        "{seat}: {} ticks, {sent_orders} orders sent, at most {} bundles queued (at tick {}), rtt {rtt_ms:.0} ms, sent {} datagrams (dropped {}); digest {:016x}{}",
        world.tick,
        most_queued.0,
        most_queued.1,
        session.net().sent,
        session.net().dropped,
        digest.short(),
        match (closed.code, session.rejoined()) {
            (Some(DESYNC), _) => format!("; the relay saw a difference: {}", closed.reason),
            (_, 0) => String::new(),
            (_, n) => format!("; reconnected {n} times"),
        }
    );
    Ok(Some(closed.code == Some(IN_SYNC)))
}
