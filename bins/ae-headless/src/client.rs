//! Lockstep client (`--connect ADDR --invite INVITE`): runs the world the
//! command line names, tick `t` only with the relay's bundle `t`. The invite
//! is one of those the relay prints: it names the relay's certificate and
//! the player this client is.
//!
//! With `--script orders` it plays its player P: at the script's order ticks
//! it sends up to 32 of the orders the replay script would give player P,
//! for a tick `delay` ahead, where `delay` follows the measured round trip
//! (half of it in ticks, plus 2). Digests go to the relay at every
//! checkpoint tick and at the end. `--latency/--jitter/--loss` emulate a bad
//! network on what this client sends; `--inject TICK:Component.field:ROW`
//! makes this client diverge (the relay must notice). With `--script bot`
//! (the skirmish game) player P is allyteam P's bot of
//! `ae_bot::SkirmishBot::pair` instead, sending what it decides the same way.

use super::replay::orders;
use super::setup::Setup;
use super::{Opts, Script};
use ae_net::quic::{Event, Link};
use ae_net::repeat::{Inbox, Outbox, REPEAT_EVERY, encoded};
use ae_net::{DESYNC, Emulator, IN_SYNC, Input, Invite, Packet};
use ae_sim::input::{Command, TickBundle};
use anyhow::{Context, Result, bail};
use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::time::{Duration, Instant};

/// Orders a player sends per order tick, at most.
const MAX_ORDERS: usize = 32;

/// The intended tick of a new batch of inputs: `delay` ticks ahead, but
/// after every batch already sent: they stay in the order given.
fn schedule(tick: u64, delay: u64, last: Option<u64>) -> u64 {
    let at = tick + delay;
    match last {
        Some(l) if at <= l => l + 1,
        _ => at,
    }
}

pub fn run(o: &Opts, relay: &str, invite: &str) -> Result<bool> {
    let relay: SocketAddr = relay.parse().with_context(|| format!("relay address {relay}"))?;
    let invite: Invite = invite.parse()?;
    let setup = Setup::new(o, None)?;
    let params = o.params();
    let h = setup.header(params, o.checkpoint_every.max(1))?;
    let workers = o.workers[0];
    let mut rt = setup.runtime(workers, o.range_rows)?;
    let mut world = rt.world_with(params, workers)?;

    let net = Emulator::new(o.latency, o.jitter, o.loss, o.seed ^ 0x9E37);
    let (mut link, id) = Link::client(relay, invite.relay, net)?;
    // Which player this is, once the relay says.
    let mut player: Option<u32> = None;
    let mut bot = None;
    let mut bundles: BTreeMap<u64, TickBundle> = BTreeMap::new();
    let (mut inbox, mut outbox) = (Inbox::default(), Outbox::default());
    let mut next_input = 0u64;
    let mut reported = 0u64;
    let mut end: Option<u64> = None;
    let mut sent_orders = 0usize;
    let mut last_intended: Option<u64> = None;
    // Most bundles waiting at once (how far ahead the relay ran), and the
    // tick that waited.
    let mut most_queued = (0usize, 0u64);
    let mut last_repeat = Instant::now();
    let mut rtt_ms = 0.0f64;
    let period_ms = 1000.0 / 30.0;
    let (code, reason) = 'game: loop {
        for (_, event) in link.poll() {
            match event {
                Event::Connected => link.send(
                    id,
                    &Packet::Hello {
                        token: invite.token,
                        header: h.clone(),
                    },
                )?,
                Event::Packet(Packet::Joined { player: p }) => {
                    if o.script == Script::Bot {
                        let mut pair = ae_bot::SkirmishBot::pair(&rt)?.into_iter();
                        bot = Some(pair.nth(p as usize).context("--script bot plays player 0 or 1")?);
                    }
                    player = Some(p);
                }
                Event::Packet(Packet::Bundle(b)) => keep(&mut bundles, b, world.tick),
                Event::Packet(Packet::Repeats { want, pieces }) => {
                    for piece in pieces {
                        if let Some((_, b)) = inbox.take(piece, world.tick)? {
                            keep(&mut bundles, b, world.tick);
                        }
                    }
                    outbox.reported(want);
                }
                Event::Packet(Packet::End { tick }) => end = Some(tick),
                Event::Packet(other) => bail!("the relay sent a client's packet: {other:?}"),
                Event::Closed { code, reason } => break 'game (code, reason),
            }
        }
        if bundles.len() > most_queued.0 {
            most_queued = (bundles.len(), world.tick);
        }
        // Run the next tick if its bundle is here; one a pass, so that a long
        // queue of them does not keep the connection waiting.
        let bundle = player.and_then(|_| bundles.remove(&world.tick));
        let ran = bundle.is_some();
        if let (Some(bundle), Some(player)) = (bundle, player) {
            rtt_ms = link.rtt(id).as_secs_f64() * 1000.0;
            let mine: Vec<Command> = match (&bot, o.script) {
                (_, Script::None) => Vec::new(),
                (Some(bot), _) => {
                    let mut c = Vec::new();
                    bot.commands(&rt, &world, &mut c)?;
                    c.into_iter().take(MAX_ORDERS).collect()
                }
                _ => orders(&rt, &world, 16)?
                    .commands
                    .into_iter()
                    .filter(|c| c.player == player)
                    .take(MAX_ORDERS)
                    .collect(),
            };
            if !mine.is_empty() {
                let delay = (rtt_ms / 2.0 / period_ms).ceil() as u64 + 2;
                let at = schedule(world.tick, delay, last_intended);
                last_intended = Some(at);
                sent_orders += mine.len();
                let input = Input {
                    seq: next_input,
                    bundle: TickBundle {
                        tick: at,
                        commands: mine,
                    },
                };
                next_input += 1;
                outbox.sent(input.seq, encoded(&input.bundle), Instant::now());
                link.send(id, &Packet::Input(input))?;
            }
            if let Some(fault) = &o.inject
                && let Some(e) = fault.apply(&rt, &mut world)?
            {
                eprintln!(
                    "player {player}: injected a fault in {}.{} of entity {e:#x} after tick {}",
                    fault.component, fault.field, fault.tick
                );
            }
            rt.tick_with(&mut world, workers, &bundle)?;
        }
        // Every checkpoint's digest and the last tick's, once each (the end
        // may be known only after its tick).
        if world.tick > reported && (world.tick % h.checkpoint_every == 0 || end == Some(world.tick)) {
            reported = world.tick;
            let digest = rt.digest(&world)?.total;
            link.send(
                id,
                &Packet::Digest {
                    tick: world.tick,
                    digest,
                },
            )?;
        }
        if player.is_some() && last_repeat.elapsed() >= REPEAT_EVERY {
            last_repeat = Instant::now();
            let want = (world.tick..).find(|t| !bundles.contains_key(t)).unwrap();
            link.repeat(id, |room| outbox.packets(want, room, true));
        }
        link.flush();
        if !ran {
            std::thread::sleep(Duration::from_micros(500));
        }
    };
    let (Some(player), Some(IN_SYNC | DESYNC)) = (player, code) else {
        bail!("no game with the relay at {relay}: {reason}");
    };
    let digest = rt.digest(&world)?;
    println!(
        "player {player}: {} ticks, {sent_orders} orders sent, at most {} bundles queued (at tick {}), rtt {rtt_ms:.0} ms, sent {} datagrams (dropped {}); digest {:016x}{}",
        world.tick,
        most_queued.0,
        most_queued.1,
        link.net.sent,
        link.net.dropped,
        digest.short(),
        if code == Some(DESYNC) {
            format!("; the relay saw a {reason}")
        } else {
            String::new()
        }
    );
    Ok(code == Some(IN_SYNC))
}

/// Keep a bundle for a tick not run yet (a repeat may come after it).
fn keep(bundles: &mut BTreeMap<u64, TickBundle>, b: TickBundle, tick: u64) {
    if b.tick >= tick {
        bundles.entry(b.tick).or_insert(b);
    }
}

#[cfg(test)]
mod tests {
    use super::schedule;

    /// Two batches that would land on one tick (the delay shrank as the
    /// round trip improved) get distinct ticks, in order.
    #[test]
    fn batches_never_share_an_intended_tick() {
        let first = schedule(100, 6, None);
        let second = schedule(102, 3, Some(first));
        assert_eq!((first, second), (106, 107));
        let third = schedule(110, 2, Some(second));
        assert_eq!(third, 112, "a later tick is used as is");
        let mut last = None;
        let mut seen = std::collections::BTreeSet::new();
        for (tick, delay) in [(5, 9), (6, 8), (7, 7), (8, 2), (9, 1), (10, 0), (30, 4)] {
            let at = schedule(tick, delay, last);
            assert!(seen.insert(at) && last.is_none_or(|l| at > l) && at >= tick + delay);
            last = Some(at);
        }
    }
}
