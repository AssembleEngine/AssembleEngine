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
//! without a round trip (see `ae_net::repeat`).
//!
//! The game goes on without a player whose connection is lost or who left,
//! who may join again with the same invite at any time: the relay keeps
//! every bundle, and sends those from the tick the player's world is at
//! (0 if the client was started again). Its digests are compared with the
//! ones agreed on before: a world that differs is sent away, and the game
//! goes on. While nobody is connected no tick is closed, and the game ends
//! if nobody comes back.
//!
//! Every second, and when someone comes or goes, it tells everyone how each
//! player does: connected, catching up, not responding, lost or gone, the
//! round trip it measures, and the load the player's client reports.
//!
//! After tick T it tells everyone the game ended, waits for every final
//! digest, and exits 0 if no digest ever disagreed and every player reported
//! every one. Without `--ticks` the
//! game goes on until every player has left, or until digests disagree. `--record` writes the
//! game as a replay (bundles, and the clients' digests as checkpoints) that
//! `ae-headless --replay --verify` can check alone.
//! `--latency/--jitter/--loss` emulate a bad network on what the relay
//! sends (clients have the same options for theirs). The default address
//! takes players on this machine only; `--bind 0.0.0.0:7600` takes them from
//! the network.

use ae_net::quic::{Event, Id, Link, secret};
use ae_net::repeat::{Inbox, Outbox, encoded};
use ae_net::{DESYNC, Emulator, IN_SYNC, Invite, LEFT, Packet, REFUSED, REPLACED, Seat, State, Status};
use ae_replay::{Checkpoint, Header, Recorder};
use ae_sim::input::{Command, TickBundle};
use anyhow::{Context, Result, bail, ensure};
use std::collections::{BTreeMap, BTreeSet};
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

/// A lost player is expected back for this long: more than a client tries.
const BACK: Duration = Duration::from_secs(75);

/// Bytes of old bundles on their way to a player at once, about.
const HISTORY_AHEAD: usize = 256 * 1024;

/// Time between two rounds of everyone's [`Status`].
const TELL_EVERY: Duration = Duration::from_secs(1);

/// A client says which bundle it needs every 10 ms: after this long without
/// a packet it does not respond.
const SILENT: Duration = Duration::from_secs(1);

/// What a client last said of itself.
#[derive(Default)]
struct Report {
    live: bool,
    load: u8,
    /// Ticks from its world to the newest one, when it said so.
    behind: u64,
}

#[derive(Default)]
struct Peer {
    /// When something last came from it; none if it never joined.
    heard: Option<Instant>,
    report: Report,
    /// None: not joined yet, or lost.
    conn: Option<Id>,
    /// It knows that it joined: its repeats begin then.
    ready: bool,
    /// When its connection was lost, unless it left or is back.
    lost: Option<Instant>,
    /// The next bundle to send it.
    next_bundle: u64,
    /// The game's end is on its stream.
    told_end: bool,
    /// It came back and its world has not caught up: nothing waits for it.
    behind: bool,
    /// It came back when this tick was the next to close, and no digest
    /// from there on has agreed yet: if one differs, it is the one wrong.
    unproven: Option<u64>,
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
    /// A connection for this player, with a world at `tick`. What it has
    /// not brought it brings again: inputs from `next_input`, and digests.
    fn connect(&mut self, id: Id, tick: u64, back: Option<u64>) {
        self.conn = Some(id);
        self.heard = Some(Instant::now());
        self.report = Report {
            live: back.is_none_or(|closed| tick >= closed),
            load: 0,
            behind: back.map_or(0, |closed| closed - tick),
        };
        self.lost = None;
        self.ready = false;
        self.next_bundle = tick;
        self.told_end = false;
        self.behind = back.is_some();
        self.unproven = back;
        // Of a client started again, the old one's are not.
        self.early.clear();
        self.inbox = Inbox::default();
        self.outbox = Outbox::default();
    }

    /// Its world agreed with the others' at `tick`.
    fn agreed(&mut self, tick: u64) {
        self.unproven = self.unproven.filter(|&back| tick < back);
    }

    fn status(&self, seat: Seat, rtt: Duration, period: Duration) -> Status {
        let quiet = self.heard.map_or(Duration::ZERO, |t| t.elapsed());
        Status {
            seat,
            state: match (self.conn, self.lost, self.heard) {
                (Some(_), ..) if quiet > SILENT => State::Silent,
                (Some(_), ..) if self.report.live => State::Connected,
                (Some(_), ..) => State::CatchingUp,
                (None, Some(_), _) => State::Lost,
                (None, None, Some(_)) => State::Left,
                (None, None, None) => State::Waiting,
            },
            quiet,
            rtt,
            load: self.report.load,
            behind: period * self.report.behind.min(u32::MAX as u64) as u32,
        }
    }

    fn expected_back(&self) -> bool {
        self.lost.is_some_and(|t| t.elapsed() < BACK)
    }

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
    fn join(&mut self, token: [u8; 16], header: Header) -> Result<usize> {
        // Every token is compared whole: the time says nothing about one.
        let same = |t: &[u8; 16]| t.iter().zip(&token).fold(0, |d, (a, b)| d | (a ^ b)) == 0;
        let player = self
            .tokens
            .iter()
            .enumerate()
            .fold(None, |p, (i, t)| if same(t) { Some(i) } else { p })
            .context("no such invite")?;
        match &self.header {
            None => self.header = Some(header),
            Some(first) => first.check(&header).context("another world than the first player's")?,
        }
        Ok(player)
    }
}

/// What comparing a round found.
enum Round {
    /// The digest, and the players who came back with another world.
    Agreed {
        tick: u64,
        digest: u128,
        wrong: Vec<usize>,
    },
    Differs(u64, BTreeMap<usize, u128>),
}

/// The digests reported, by tick.
#[derive(Default)]
struct Digests {
    /// Not compared yet.
    open: BTreeMap<u64, BTreeMap<usize, u128>>,
    /// What everyone who reported agreed on, and who did.
    agreed: BTreeMap<u64, (u128, BTreeSet<usize>)>,
}

impl Digests {
    /// Take a report. False if it differs from what was agreed on.
    fn report(&mut self, player: usize, tick: u64, digest: u128) -> bool {
        match self.agreed.get_mut(&tick) {
            Some((agreed, by)) => {
                let same = *agreed == digest;
                if same {
                    by.insert(player);
                }
                same
            }
            None => {
                self.open.entry(tick).or_default().insert(player, digest);
                true
            }
        }
    }

    /// Compare the first round that waits for none of `peers`. Players who
    /// came back and are not proven yet have no say if others reported.
    fn compare(&mut self, peers: &[Peer]) -> Option<Round> {
        let round = self.open.first_entry()?;
        let waits = |(p, peer): (usize, &Peer)| peer.conn.is_some() && !peer.behind && !round.get().contains_key(&p);
        if peers.iter().enumerate().any(waits) {
            return None;
        }
        let (tick, by) = round.remove_entry();
        let proven = |p: &usize| peers[*p].unproven.is_none();
        let some_proven = by.keys().any(proven);
        let mut say = by.iter().filter(|(p, _)| !some_proven || proven(p)).map(|(_, d)| *d);
        let first = say.next()?;
        if say.any(|d| d != first) {
            return Some(Round::Differs(tick, by));
        }
        let (same, wrong): (Vec<_>, _) = by.keys().partition(|p| by[p] == first);
        self.agreed.insert(tick, (first, same.into_iter().collect()));
        Some(Round::Agreed {
            tick,
            digest: first,
            wrong,
        })
    }

    /// Rounds that each of `players` took part in.
    fn complete(&self, players: usize) -> u64 {
        self.agreed.values().filter(|(_, by)| by.len() == players).count() as u64
    }
}

/// Close the connection of a player who came back with another world. It may
/// come again with the right one.
fn send_away(link: &mut Link, player: usize, peer: &mut Peer, tick: u64) {
    eprintln!("player {player} came back with a world that differs at tick {tick}");
    if let Some(id) = peer.conn.take() {
        link.close(id, DESYNC, &format!("this world differs at tick {tick}"));
        peer.lost = Some(Instant::now());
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
    let mut recorded = 0;

    let mut closed = 0u64;
    // The bundles closed that have commands; the others are empty.
    let mut history: BTreeMap<u64, TickBundle> = BTreeMap::new();
    let mut digests = Digests::default();
    let (mut desync, mut commands, mut late, mut rejoined) = (0u64, 0u64, 0u64, 0u64);
    let mut next_close = Instant::now();
    let mut started = Instant::now();
    let mut ended_at: Option<Instant> = None;
    // What everyone was told last, and when.
    let mut told: (Vec<State>, Instant) = (Vec::new(), started);
    loop {
        for (id, event) in link.poll() {
            let player = peers.iter().position(|p| p.conn == Some(id));
            if let (Event::Packet(_), Some(p)) = (&event, player) {
                peers[p].heard = Some(Instant::now());
            }
            match (event, player) {
                (Event::Connected, _) => {
                    strangers.insert(id, Instant::now());
                }
                (Event::Packet(Packet::Hello { token, header, tick }), None) if strangers.remove(&id).is_some() => {
                    let joined = lobby.join(token, header).and_then(|player| {
                        ensure!(tick <= closed, "a world at tick {tick} of a game at {closed}");
                        Ok(player)
                    });
                    match joined {
                        Ok(player) => {
                            let peer = &mut peers[player];
                            if let Some(old) = peer.conn {
                                link.close(old, REPLACED, "the player joined again");
                            }
                            peer.connect(id, tick, lobby.started.then_some(closed));
                            link.send(
                                id,
                                &Packet::Joined {
                                    seat: Seat::Player(player as u32),
                                    period,
                                    next: closed,
                                    input: peer.next_input,
                                },
                            )?;
                            if lobby.started {
                                rejoined += 1;
                                eprintln!("player {player} is back at tick {tick} of {closed}");
                            } else {
                                eprintln!("player {player} joined");
                            }
                        }
                        Err(e) => {
                            eprintln!("refused a connection: {e:#}");
                            link.close(id, REFUSED, &format!("{e:#}"));
                        }
                    }
                }
                (Event::Packet(Packet::Input(input)), Some(p)) => peers[p].take(input.seq, input.bundle),
                (Event::Packet(Packet::Digest { tick, digest }), Some(p)) => {
                    let peer = &mut peers[p];
                    if !digests.report(p, tick, digest) {
                        send_away(&mut link, p, peer, tick);
                        continue;
                    }
                    if digests.agreed.contains_key(&tick) {
                        peer.agreed(tick);
                    }
                    if tick == last {
                        peer.final_digest = Some(digest);
                    }
                    let every = lobby.header.as_ref().map_or(1, |h| h.checkpoint_every);
                    peer.behind &= tick + 2 * every < closed;
                }
                (Event::Packet(Packet::Report { tick, live, load }), Some(p)) => {
                    peers[p].report = Report {
                        live,
                        load,
                        behind: closed.saturating_sub(tick),
                    };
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
                (Event::Closed { code, reason }, _) => {
                    strangers.remove(&id);
                    if let Some(p) = player {
                        peers[p].conn = None;
                        if code == Some(LEFT) {
                            eprintln!("player {p} left the game");
                        } else {
                            eprintln!("player {p} is lost: {reason}");
                            peers[p].lost = Some(Instant::now());
                        }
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
        // How everyone does, for everyone to see.
        let statuses: Vec<Status> = (peers.iter().enumerate())
            .map(|(p, peer)| {
                let rtt = peer.conn.map_or(Duration::ZERO, |id| link.rtt(id));
                peer.status(Seat::Player(p as u32), rtt, period)
            })
            .collect();
        if told.1.elapsed() >= TELL_EVERY || !told.0.iter().eq(statuses.iter().map(|s| &s.state)) {
            told = (statuses.iter().map(|s| s.state).collect(), Instant::now());
            for id in peers.iter().filter_map(|p| p.conn) {
                link.send(id, &Packet::Players(statuses.clone()))?;
            }
        }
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
        while let Some(round) = digests.compare(&peers) {
            match round {
                Round::Agreed { tick, digest, wrong } => {
                    for (p, peer) in peers.iter_mut().enumerate() {
                        if wrong.contains(&p) {
                            send_away(&mut link, p, peer, tick);
                        } else if digests.agreed[&tick].1.contains(&p) {
                            peer.agreed(tick);
                        }
                    }
                    // In order: a player who came back may bring an older one.
                    let newer = tick > recorded;
                    if let Some(r) = recorder.as_mut().filter(|_| newer) {
                        recorded = tick;
                        r.checkpoint(&Checkpoint {
                            tick,
                            total: digest,
                            parts: Vec::new(),
                        })?;
                    }
                }
                Round::Differs(tick, by_player) if desync == 0 => {
                    eprintln!(
                        "DESYNC at tick {tick}: {:?}",
                        by_player
                            .iter()
                            .map(|(p, d)| format!("player {p}: {:016x}", *d as u64))
                            .collect::<Vec<_>>()
                    );
                    desync = tick;
                }
                Round::Differs(..) => {}
            }
        }
        // Nothing to wait for once the worlds differ.
        if desync > 0 && o.ticks.is_none() {
            break;
        }
        // Close the next tick's bundle on time.
        let now = Instant::now();
        if peers.iter().all(|p| p.conn.is_none()) {
            next_close = now + period;
        }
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
            if !bundle.commands.is_empty() {
                history.insert(tick, bundle);
            }
            closed += 1;
            next_close += period;
            if now > next_close + period * 4 {
                next_close = now;
            }
            if closed == last {
                ended_at = Some(now);
            }
        }
        // Each player gets the bundles after the last it got: the one that
        // just closed, or what it missed.
        for peer in &mut peers {
            let Some(id) = peer.conn else { continue };
            while peer.next_bundle < closed && link.backlog(id) < HISTORY_AHEAD {
                let tick = peer.next_bundle;
                let bundle = history.get(&tick).cloned().unwrap_or_else(|| TickBundle::new(tick));
                // Old ones come on the stream alone: nobody waits for one.
                if tick + 1 == closed {
                    peer.outbox.sent(tick, encoded(&bundle), now);
                }
                link.send(id, &Packet::Bundle(bundle))?;
                peer.next_bundle += 1;
            }
            if closed == last && peer.next_bundle == last && !peer.told_end {
                peer.told_end = true;
                link.send(id, &Packet::End { tick: last })?;
            }
        }
        link.flush();
        // 60 s after the last tick, not 20: a client on a loaded runner can run
        // the game at a fraction of 30 Hz (measured 6.9 Hz on a Windows runner
        // with three clients and the relay on four cores) and still arrive, and
        // waiting is free when they report promptly.
        let waits = peers
            .iter()
            .any(|p| (p.conn.is_some() || p.expected_back()) && p.final_digest.is_none());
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
    let checked = digests.complete(players);
    // Every checkpoint round must have been compared, or "in sync" means
    // nothing (a round only completes once every player reported it).
    let every = lobby.header.map_or(1, |h| h.checkpoint_every.max(1));
    let expected = o.ticks.map(|t| t.div_ceil(every));
    let complete = expected.is_none_or(|e| checked == e);
    println!(
        "relay: {} ticks in {wall:.1} s ({:.1} Hz), {} players, {commands} commands ({late} batches taken late), {unused} after the end, {checked}{} digest rounds compared{}, {}{}; sent {} datagrams ({} KB), dropped {}{}",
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
        if rejoined > 0 {
            format!(", {rejoined} rejoined")
        } else {
            String::new()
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

#[cfg(test)]
mod tests {
    use super::*;

    /// What everyone is told of a player, from before it joins until it left.
    #[test]
    fn a_player_s_state_is_told() {
        let mut peer = Peer::default();
        let ms = Duration::from_millis;
        let state = |p: &Peer| p.status(Seat::Player(0), ms(40), ms(50)).state;
        assert_eq!(state(&peer), State::Waiting);
        let id = Id { 0: 1 };
        peer.connect(id, 0, None);
        assert_eq!(state(&peer), State::Connected);
        peer.heard = Some(Instant::now() - SILENT * 3);
        assert_eq!(state(&peer), State::Silent);
        (peer.conn, peer.lost) = (None, Some(Instant::now()));
        assert_eq!(state(&peer), State::Lost);
        peer.connect(id, 100, Some(160));
        let s = peer.status(Seat::Player(0), ms(40), ms(50));
        assert_eq!((s.state, s.behind, s.rtt), (State::CatchingUp, ms(3000), ms(40)));
        peer.report.live = true;
        assert_eq!(state(&peer), State::Connected);
        peer.conn = None;
        assert_eq!(state(&peer), State::Left);
    }

    /// A player who came back with another world is the one wrong, whichever
    /// digest comes first; a proven one is as good as any.
    #[test]
    fn a_world_brought_back_is_the_one_wrong() {
        let players = |unproven| {
            let peer = |u| Peer {
                unproven: u,
                ..Peer::default()
            };
            [peer(None), peer(None), peer(unproven)]
        };
        for order in [[0, 1, 2], [2, 1, 0]] {
            let mut d = Digests::default();
            for p in order {
                assert!(d.report(p, 60, if p == 2 { 9 } else { 5 }));
            }
            match d.compare(&players(Some(40))) {
                Some(Round::Agreed { digest: 5, wrong, .. }) => assert_eq!(wrong, [2]),
                _ => panic!("no round"),
            }
            assert_eq!(d.complete(3), 0);
            // It comes again, with the right world.
            assert!(!d.report(2, 60, 9) && d.report(2, 60, 5));
            assert_eq!(d.complete(3), 1);
            for p in order {
                assert!(d.report(p, 90, if p == 2 { 9 } else { 5 }));
            }
            assert!(matches!(d.compare(&players(None)), Some(Round::Differs(90, _))));
        }
        let mut back = Peer {
            unproven: Some(40),
            ..Peer::default()
        };
        back.agreed(30);
        assert_eq!(back.unproven, Some(40), "it may have brought that one from before");
        back.agreed(60);
        assert_eq!(back.unproven, None);
    }
}
