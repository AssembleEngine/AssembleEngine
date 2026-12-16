//! Lockstep relay (no sim).
//!
//! ```text
//! ae-relay --players N [--ticks T] [--bind ADDR] [--hz 30] [--record FILE.aerep]
//!          [--latency MS] [--jitter MS] [--loss PCT] [--seed S]
//! ```
//! Prints an invite for each of N players (`ae-client` or `ae-headless` with
//! `--connect ADDR --invite INVITE`) and waits for them. An invite names this run's
//! certificate and holds the player's secret: a connection without one is
//! closed, and one whose world differs from the first player's (the replay
//! header they send) is told so; the lobby goes on.
//!
//! Then it closes one bundle per tick at `--hz`: every input a player sent
//! for this tick or earlier and not yet taken, by player, then intended
//! tick, then the player's order. Clients run bundle `t` as tick `t`; they
//! report digests, which must agree. A bundle goes out on each client's
//! stream the moment it closes, and the bundles a client says it lacks
//! (every 10 ms) are repeated, up to three times each, so a loss is made up
//! without a round trip (see `ae_net::repeat`). A player whose connection is lost
//! does not come back; the others play on, and the game counts as
//! incomplete.
//!
//! After tick T it tells everyone the game ended, waits for every final
//! digest, and exits 0 if no digest ever disagreed. Without `--ticks` the
//! game goes on until every player has left, or until digests disagree. `--record` writes the
//! game as a replay (bundles, and the clients' digests as checkpoints) that
//! `ae-headless --replay --verify` can check alone.
//! `--latency/--jitter/--loss` emulate a bad network on what the relay
//! sends (clients have the same options for theirs). The default address
//! takes players on this machine only; `--bind 0.0.0.0:7600` takes them from
//! the network.

use ae_net::quic::{Event, Id, Link, secret};
use ae_net::repeat::{Inbox, Outbox, encoded};
use ae_net::{DESYNC, Emulator, IN_SYNC, Invite, Packet, REFUSED};
use ae_replay::{Checkpoint, Header, Recorder};
use ae_sim::input::{Command, TickBundle};
use anyhow::{Context, Result, bail, ensure};
use std::collections::BTreeMap;
use std::process::ExitCode;
use std::time::{Duration, Instant};

struct Opts {
    players: u32,
    /// None: until the players leave.
    ticks: Option<u64>,
    bind: String,
    hz: f64,
    record: Option<String>,
    latency: u64,
    jitter: u64,
    loss: f64,
    seed: u64,
}

fn parse() -> Result<Opts> {
    let mut o = Opts {
        players: 2,
        ticks: None,
        bind: "127.0.0.1:7600".into(),
        hz: 30.0,
        record: None,
        latency: 0,
        jitter: 0,
        loss: 0.0,
        seed: 1,
    };
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = || args.next().with_context(|| format!("{a} needs a value"));
        match a.as_str() {
            "--players" => o.players = value()?.parse()?,
            "--ticks" => o.ticks = Some(value()?.parse()?),
            "--bind" => o.bind = value()?,
            "--hz" => o.hz = value()?.parse()?,
            "--record" => o.record = Some(value()?),
            "--latency" => o.latency = value()?.parse()?,
            "--jitter" => o.jitter = value()?.parse()?,
            "--loss" => o.loss = value()?.parse::<f64>()? / 100.0,
            "--seed" => o.seed = value()?.parse()?,
            _ => bail!("unknown argument {a}"),
        }
    }
    ensure!(o.players > 0 && o.hz > 0.0, "--players and --hz must be positive");
    Ok(o)
}

/// A connection that has not joined after this long is closed.
const JOIN_LIMIT: Duration = Duration::from_secs(10);

/// Connections beyond the players', for ones that may never join.
const SPARE_CONNECTIONS: usize = 16;

#[derive(Default)]
struct Peer {
    /// None: not joined yet, or lost.
    conn: Option<Id>,
    /// It knows that it joined: its repeats begin then.
    ready: bool,
    /// Inputs taken, not yet in a bundle: intended tick -> commands.
    pending: BTreeMap<u64, Vec<Command>>,
    /// The next input needed, and later ones that came before it.
    next_input: u64,
    early: BTreeMap<u64, TickBundle>,
    inbox: Inbox,
    /// Bundles sent to it.
    outbox: Outbox,
    final_digest: Option<u128>,
}

impl Peer {
    /// Inputs come on the stream and as repeats, in any order: each is taken
    /// once and in the player's order.
    fn take(&mut self, seq: u64, input: TickBundle) {
        if seq >= self.next_input {
            self.early.entry(seq).or_insert(input);
        }
        while let Some(b) = self.early.remove(&self.next_input) {
            self.next_input += 1;
            self.pending.entry(b.tick).or_default().extend(b.commands);
        }
    }
}

/// The players and what they need to join.
struct Lobby {
    tokens: Vec<[u8; 16]>,
    /// The first player's world, which the others must build too.
    header: Option<Header>,
    started: bool,
}

impl Lobby {
    /// The player a hello is from, or why it may not join.
    fn join(&mut self, token: [u8; 16], header: Header, peers: &[Peer]) -> Result<usize> {
        // Every token is compared whole: the time says nothing about one.
        let same = |t: &[u8; 16]| t.iter().zip(&token).fold(0, |d, (a, b)| d | (a ^ b)) == 0;
        let player = self
            .tokens
            .iter()
            .enumerate()
            .fold(None, |p, (i, t)| if same(t) { Some(i) } else { p })
            .context("no such invite")?;
        ensure!(!self.started, "the game has started");
        ensure!(peers[player].conn.is_none(), "player {player} has joined already");
        match &self.header {
            None => self.header = Some(header),
            Some(first) => first.check(&header).context("another world than the first player's")?,
        }
        Ok(player)
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<bool> {
    let o = parse()?;
    let bind = o.bind.parse().with_context(|| format!("address {}", o.bind))?;
    let net = Emulator::new(o.latency, o.jitter, o.loss, o.seed);
    let players = o.players as usize;
    let (mut link, relay) = Link::relay(bind, players + SPARE_CONNECTIONS, net)?;
    let period = Duration::from_secs_f64(1.0 / o.hz);
    let last = o.ticks.unwrap_or(u64::MAX);
    let mut lobby = Lobby {
        tokens: (0..players).map(|_| secret()).collect::<Result<_>>()?,
        header: None,
        started: false,
    };
    eprintln!("relay on {}: waiting for {players} players", link.local_addr()?);
    for (player, &token) in lobby.tokens.iter().enumerate() {
        eprintln!("player {player}: --invite {}", Invite { relay, token });
    }
    let mut peers: Vec<Peer> = (0..players).map(|_| Peer::default()).collect();
    // Connections that have not joined, and since when.
    let mut strangers: BTreeMap<Id, Instant> = BTreeMap::new();
    let mut recorder = None;

    let mut closed = 0u64;
    let mut digests: BTreeMap<u64, BTreeMap<usize, u128>> = BTreeMap::new();
    let (mut desync, mut checked, mut commands, mut late) = (0u64, 0u64, 0u64, 0u64);
    let mut next_close = Instant::now();
    let mut started = Instant::now();
    let mut ended_at: Option<Instant> = None;
    loop {
        for (id, event) in link.poll() {
            let player = peers.iter().position(|p| p.conn == Some(id));
            match (event, player) {
                (Event::Connected, _) => {
                    strangers.insert(id, Instant::now());
                }
                (Event::Packet(Packet::Hello { token, header }), None) if strangers.remove(&id).is_some() => {
                    match lobby.join(token, header, &peers) {
                        Ok(player) => {
                            peers[player].conn = Some(id);
                            link.send(
                                id,
                                &Packet::Joined {
                                    player: player as u32,
                                    period,
                                },
                            )?;
                            eprintln!("player {player} joined");
                        }
                        Err(e) => {
                            eprintln!("refused a connection: {e:#}");
                            link.close(id, REFUSED, &format!("{e:#}"));
                        }
                    }
                }
                (Event::Packet(Packet::Input(input)), Some(p)) => peers[p].take(input.seq, input.bundle),
                (Event::Packet(Packet::Digest { tick, digest }), Some(p)) => {
                    if tick == last {
                        peers[p].final_digest = Some(digest);
                    }
                    digests.entry(tick).or_default().insert(p, digest);
                }
                (Event::Packet(Packet::Repeats { want, pieces }), Some(p)) => {
                    let peer = &mut peers[p];
                    peer.ready = true;
                    // Answer when there is something to say: bundles it
                    // lacks, or that its inputs arrived.
                    let answer = !pieces.is_empty();
                    for piece in pieces {
                        match peer.inbox.take(piece, peer.next_input) {
                            Ok(Some((seq, input))) => peer.take(seq, input),
                            Ok(None) => {}
                            // The stream brings it all the same.
                            Err(e) => eprintln!("player {p} sent a bad piece: {e:#}"),
                        }
                    }
                    peer.outbox.reported(want);
                    link.repeat(id, |room| peer.outbox.packets(peer.next_input, room, answer));
                }
                (Event::Packet(_), _) => {
                    strangers.remove(&id);
                    link.close(id, REFUSED, "a packet out of place");
                    if let Some(p) = player {
                        eprintln!("player {p} sent a packet out of place");
                        peers[p].conn = None;
                    }
                }
                (Event::Closed { reason, .. }, _) => {
                    strangers.remove(&id);
                    if let Some(p) = player {
                        eprintln!("player {p} left: {reason}");
                        peers[p].conn = None;
                    }
                }
            }
        }
        strangers.retain(|id, since| {
            let wait = since.elapsed() < JOIN_LIMIT;
            if !wait {
                link.close(*id, REFUSED, "no hello");
            }
            wait
        });
        if !lobby.started {
            if peers.iter().all(|p| p.conn.is_none()) {
                lobby.header = None;
            }
            // A player lost here joins again, so `ready` is asked of this
            // connection.
            peers
                .iter_mut()
                .filter(|p| p.conn.is_none())
                .for_each(|p| p.ready = false);
            // Were one still waiting for a lost answer, it would start behind.
            if peers.iter().any(|p| !p.ready) {
                link.flush();
                std::thread::sleep(Duration::from_micros(500));
                continue;
            }
            lobby.started = true;
            eprintln!(
                "relay: {players} players joined; game {} at {} Hz",
                o.ticks.map_or("until they leave".into(), |t| format!("of {t} ticks")),
                o.hz
            );
            if let Some(path) = &o.record {
                let file = std::io::BufWriter::new(std::fs::File::create(path)?);
                recorder = Some(Recorder::new(file, lobby.header.as_ref().unwrap())?);
            }
            started = Instant::now();
            next_close = started;
        }
        // Compare digests once every player still here has reported.
        while let Some((&tick, by_player)) = digests.first_key_value() {
            let missing = |(p, peer): (usize, &Peer)| peer.conn.is_some() && !by_player.contains_key(&p);
            if peers.iter().enumerate().any(missing) {
                break;
            }
            let first = *by_player.values().next().unwrap();
            if by_player.values().any(|d| *d != first) {
                if desync == 0 {
                    eprintln!(
                        "DESYNC at tick {tick}: {:?}",
                        by_player
                            .iter()
                            .map(|(p, d)| format!("player {p}: {:016x}", *d as u64))
                            .collect::<Vec<_>>()
                    );
                }
                desync = if desync == 0 { tick } else { desync };
            } else if let Some(r) = recorder.as_mut() {
                r.checkpoint(&Checkpoint {
                    tick,
                    total: first,
                    parts: Vec::new(),
                })?;
            }
            checked += (by_player.len() == players) as u64;
            digests.pop_first();
        }
        // Nothing to wait for once the worlds differ.
        if desync > 0 && o.ticks.is_none() {
            break;
        }
        // Close the next tick's bundle on time.
        let now = Instant::now();
        if closed < last && now >= next_close {
            let tick = closed;
            let mut bundle = TickBundle::new(tick);
            for (player, peer) in peers.iter_mut().enumerate() {
                let due: Vec<u64> = peer.pending.range(..=tick).map(|(t, _)| *t).collect();
                for t in due {
                    let cmds = peer.pending.remove(&t).unwrap();
                    late += (t < tick) as u64;
                    bundle.commands.extend(cmds.into_iter().map(|c| Command {
                        player: player as u32,
                        ..c
                    }));
                }
            }
            commands += bundle.commands.len() as u64;
            if let Some(r) = recorder.as_mut() {
                r.bundle(&bundle)?;
            }
            let bytes = encoded(&bundle);
            let packet = Packet::Bundle(bundle);
            for peer in &mut peers {
                if let Some(id) = peer.conn {
                    link.send(id, &packet)?;
                    peer.outbox.sent(tick, bytes.clone(), now);
                }
            }
            closed += 1;
            next_close += period;
            if now > next_close + period * 4 {
                next_close = now;
            }
            if closed == last {
                ended_at = Some(Instant::now());
                for id in peers.iter().filter_map(|p| p.conn) {
                    link.send(id, &Packet::End { tick: last })?;
                }
            }
        }
        link.flush();
        // 60 s after the last tick, not 20: a client on a loaded runner can run
        // the game at a fraction of 30 Hz (measured 6.9 Hz on a Windows runner
        // with three clients and the relay on four cores) and still arrive, and
        // waiting is free when they report promptly.
        let waits = peers.iter().any(|p| p.conn.is_some() && p.final_digest.is_none());
        if !waits || ended_at.is_some_and(|t| t.elapsed() > Duration::from_secs(60)) {
            break;
        }
        std::thread::sleep(Duration::from_micros(500));
    }
    let finals: Vec<Option<u128>> = peers.iter().map(|p| p.final_digest).collect();
    // Say how it ended, and stay until everyone had the time to hear it.
    let (code, reason) = match desync {
        0 => (IN_SYNC, "the game ended".to_string()),
        tick => (DESYNC, format!("DESYNC at tick {tick}")),
    };
    for id in peers.iter().filter_map(|p| p.conn) {
        link.close(id, code, &reason);
    }
    let wall = started.elapsed().as_secs_f64();
    link.finish();
    // Every input came before its player's final digest: these were for a
    // tick after the last, or arrived after it.
    let unused: usize = peers.iter().flat_map(|p| p.pending.values()).map(Vec::len).sum();
    // A game without a last tick has no final digests: its players leave at
    // ticks of their own.
    let agree = o.ticks.is_none() || finals.iter().all(|d| d.is_some() && *d == finals[0]);
    if let Some(r) = recorder {
        r.finish(closed)?;
    }
    // Every checkpoint round must have been compared, or "in sync" means
    // nothing (a round only completes once every player reported it).
    let every = lobby.header.map_or(1, |h| h.checkpoint_every.max(1));
    let expected = o.ticks.map(|t| t.div_ceil(every));
    let complete = expected.is_none_or(|e| checked == e);
    println!(
        "relay: {} ticks in {wall:.1} s ({:.1} Hz), {} players, {commands} commands ({late} batches taken late), {unused} after the end, {checked}{} digest rounds compared{}, {}; sent {} datagrams ({} KB), dropped {}{}",
        closed,
        closed as f64 / wall,
        players,
        expected.map_or(String::new(), |e| format!(" of {e}")),
        if complete { "" } else { " (INCOMPLETE)" },
        if desync == 0 {
            "in sync".to_string()
        } else {
            format!("DESYNC first at tick {desync}")
        },
        link.net.sent,
        link.net.sent_bytes / 1000,
        link.net.dropped,
        match finals[0] {
            _ if o.ticks.is_none() => String::new(),
            Some(d) if agree => format!("; final digests agree ({:016x})", d as u64),
            _ => format!("; final digests DIFFER {finals:x?}"),
        },
    );
    Ok(desync == 0 && agree && complete)
}
