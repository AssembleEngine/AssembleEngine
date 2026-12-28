//! Lockstep relay (no sim).
//!
//! ```text
//! ae-relay --players N [--spectators M] [--ticks T] [--bind ADDR] [--hz 30] [--record FILE.aerep]
//!          [--resume FILE.aesnap] [--rejoins N] [--image-tries N] [--image-age SECONDS]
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
//! report digests, which the relay compares. A bundle goes out on each client's
//! stream the moment it closes, and the bundles a client says it lacks
//! (every 10 ms) are repeated, up to three times each, so a loss is made up
//! without a round trip (see `ae_net::repeat`).
//!
//! The game goes on without a player whose connection is lost or who left,
//! who may join again with the same invite at any time: the relay keeps
//! every bundle, and sends those from the tick the player's world is at
//! (0 if the client was started again). Its digests are compared with the
//! ones agreed on before: a world that differs is sent away, and the game
//! goes on. Whenever worlds differ it says in which parts of them
//! (components, host services) and whose are alike. While nobody is connected no tick is closed, and the game ends
//! if nobody comes back.
//!
//! Every second, and when someone comes or goes, it tells everyone how each
//! player does: connected, catching up, not responding, lost or gone, the
//! round trip it measures, and the load the player's client reports.
//!
//! `--spectators M` prints M more invites. A spectator runs the world like a
//! player and may join at any time, the game's start included; the game
//! never waits for one, takes no orders from it, and does not go on for
//! spectators alone. A spectator's world that differs is sent away: it has
//! no say in what the right one is.
//!
//! **Rematch.** The relay runs no sim and does not know who won: when every
//! player is here and has asked for another game, it ends this one, closes
//! the connections and waits for the players again, as at the start and with
//! the same invites. Nothing of the old game can reach the new one, as that
//! has connections of its own. A client still in the old game that comes
//! later is told to begin again. If no player comes, the relay ends.
//!
//! After tick T it tells everyone the game ended, waits for every final
//! digest, and exits 0 if the game was never a desync (a world sent away
//! is not one) and every player reported every digest (but those before
//! the tick of an image it was handed to join with). Without `--ticks` the
//! game goes on until every player has left, or until a desync. `--record` writes the
//! game as a replay (bundles, and the clients' digests as checkpoints, with
//! their parts) that `ae-headless --replay --verify` can check alone, on any
//! machine; a rematch goes beside it, as `FILE-2.aerep` and so on.
//! `--latency/--jitter/--loss` emulate a bad network on what the relay
//! sends (clients have the same options for theirs). The default address
//! takes players on this machine only; `--bind 0.0.0.0:7600` takes them from
//! the network.
//!
//! **World images.** A client that opted in (`--trust-images`) and comes
//! with a new world to a game under way gets a player's image of the world
//! besides the bundles: the relay asks the first player who opted in and is
//! at the game's present, checks the image's tick and digest against the
//! checkpoint agreed on, and hands it on (`ae_net::snapshot`). The relay
//! keeps the last image it was given, for the game: one who joins later
//! gets it at once, with the bundles since, unless it is more than
//! `--image-age` seconds of the game old (default 30); then a player is
//! asked for another ([`supply`]). The image kept is dropped when a world
//! is sent away. A world that began from an image has no say against one
//! that ran every bundle.
//!
//! **A world that differs.** Whatever made it differ, a client whose world
//! is not the game's is sent away ([`ae_net::DIFFERS`]) and the game goes
//! on; its client tells its player and comes again with a new world. Which
//! world is the game's ([`Digests::compare`]): of the players who reported
//! a round, those with the best claim say (a world that ran every bundle,
//! then one begun from an image, then one a player came back with), and
//! among them the world that more than half have. Where no such world is
//! (two players, one world each), nobody can say who is wrong: that is a
//! `DESYNC`, the game's end. How a seat sent away enters again is the
//! relay's choice ([`entry`]): by a player's image, unless its world from
//! an image differed `--image-tries` times before (default 1), then by the
//! bundles from tick 0; and not at all once it was sent away more than
//! `--rejoins` times (default 3).
//!
//! `--resume FILE.aesnap` begins the game at the save's tick instead of 0:
//! everyone gets the save from the relay and must have opted in, the game
//! starts once every player has loaded it, and `--ticks` still names the
//! game's last tick. There are no bundles before the save's tick, so such a
//! game is not recorded. A rematch begins at tick 0.

use ae_net::quic::{Event, Id, Link, secret};
use ae_net::repeat::{Inbox, Outbox, encoded};
use ae_net::{
    DESYNC, DIFFERS, Emulator, IN_SYNC, Invite, LEFT, Packet, REFUSED, REMATCH, REPLACED, Seat, State, Status,
};
use ae_replay::{Checkpoint, Header, Recorder};
use ae_sim_types::input::{Command, TickBundle};
use anyhow::{Context, Result, bail, ensure};
use std::collections::{BTreeMap, BTreeSet};
use std::process::ExitCode;
use std::time::{Duration, Instant};

struct Opts {
    players: u32,
    spectators: u32,
    /// None: until the players leave.
    ticks: Option<u64>,
    bind: String,
    hz: f64,
    record: Option<String>,
    /// A save the first game begins from.
    resume: Option<String>,
    policy: Policy,
    /// `--image-age`: the seconds of the game an image kept may be behind
    /// the present and still be the one a joiner gets.
    image_age: u64,
    latency: u64,
    jitter: u64,
    loss: f64,
    seed: u64,
}

fn parse() -> Result<Opts> {
    let mut o = Opts {
        players: 2,
        spectators: 0,
        ticks: None,
        bind: "127.0.0.1:7600".into(),
        hz: 30.0,
        record: None,
        resume: None,
        policy: Policy {
            rejoins: 3,
            image_tries: 1,
        },
        image_age: 30,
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
            "--spectators" => o.spectators = value()?.parse()?,
            "--ticks" => o.ticks = Some(value()?.parse()?),
            "--bind" => o.bind = value()?,
            "--hz" => o.hz = value()?.parse()?,
            "--record" => o.record = Some(value()?),
            "--resume" => o.resume = Some(value()?),
            "--rejoins" => o.policy.rejoins = value()?.parse()?,
            "--image-tries" => o.policy.image_tries = value()?.parse()?,
            "--image-age" => o.image_age = value()?.parse()?,
            "--latency" => o.latency = value()?.parse()?,
            "--jitter" => o.jitter = value()?.parse()?,
            "--loss" => o.loss = value()?.parse::<f64>()? / 100.0,
            "--seed" => o.seed = value()?.parse()?,
            _ => bail!("unknown argument {a}"),
        }
    }
    ensure!(o.players > 0 && o.hz > 0.0, "--players and --hz must be positive");
    ensure!(
        o.resume.is_none() || o.record.is_none(),
        "--record with --resume: a game that begins from a save has no bundles before it to record"
    );
    Ok(o)
}

/// What a seat whose world differed may do, in one game.
#[derive(Clone, Copy, Debug)]
struct Policy {
    /// `--rejoins`: how often it may come again after being sent away.
    rejoins: u32,
    /// `--image-tries`: how often its world from a player's image may
    /// differ before it gets the bundles alone.
    image_tries: u32,
}

/// How a seat with a new world enters a game under way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Entry {
    /// A player's image of the world, then the bundles since.
    Image,
    /// Every bundle from tick 0.
    Bundles,
    Refused,
}

/// The relay's choice for a seat that was sent away `away` times in this
/// game, `image_faults` of them with a world that began from an image.
/// `trusts`: its client takes images. Whether a player can give one now is
/// asked later; without one the bundles come.
fn entry(away: u32, image_faults: u32, trusts: bool, policy: Policy) -> Entry {
    if away > policy.rejoins {
        Entry::Refused
    } else if trusts && image_faults < policy.image_tries {
        Entry::Image
    } else {
        Entry::Bundles
    }
}

/// What the relay does for those who wait for a player's image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Supply {
    /// Hand out the image it keeps.
    Kept,
    /// Ask a player for a new one.
    Ask,
    /// One was asked for: wait for it.
    Wait,
    /// There is none to give: the bundles from tick 0.
    None,
}

/// The relay's choice for those who wait for an image.
/// - `age`: how many ticks the image kept is behind the game's present, if
///   one is kept; `max` (`--image-age`) is how many it may be.
/// - `asked`: a player was asked for one, and whether that still goes well.
/// - `giver`: a player can be asked now.
/// - `retry`: the last request that brought nothing is long enough ago.
///
/// An image too old is still handed out when no new one can be had: it is
/// one the players agreed on, and its joiner runs fewer bundles than from
/// tick 0.
fn supply(age: Option<u64>, max: u64, asked: Option<bool>, giver: bool, retry: bool) -> Supply {
    match (age, asked) {
        (Some(age), _) if age <= max => Supply::Kept,
        (_, Some(true)) => Supply::Wait,
        (_, None) if giver && retry => Supply::Ask,
        (Some(_), _) => Supply::Kept,
        (None, _) => Supply::None,
    }
}

/// How long after a request that brought no image a player is asked again.
const ASK_AGAIN: Duration = Duration::from_secs(30);
/// How long a request may go without a chunk of its image.
const IMAGE_QUIET: Duration = Duration::from_secs(30);

/// A connection that has not joined after this long is closed.
const JOIN_LIMIT: Duration = Duration::from_secs(10);

/// The longest the relay stays at its end for everyone to hear why.
const LAST_WORD: Duration = Duration::from_secs(5);

/// Connections beyond the seats', for ones that may never join.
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

struct Peer {
    /// It came with a new world and waits for a player's image.
    waiting: bool,
    /// The image on its way to it.
    transfer: Option<ae_net::snapshot::Outgoing>,
    /// A player who gives its world's image to those who join.
    donates: bool,
    /// It was handed an image of this tick: the rounds before it are not
    /// its to report (a world that took the bundles instead reports them).
    excused: u64,
    /// Its world began from a player's image, and did not run every
    /// bundle itself: where it differs from one that did, it is the one
    /// wrong ([`Digests::compare`]).
    imaged: bool,
    seat: Seat,
    /// The world it joined with.
    header: Option<Header>,
    /// When something last came from it; none if it never joined.
    heard: Option<Instant>,
    report: Report,
    /// None: not joined yet, or lost.
    conn: Option<Id>,
    /// It knows that it joined: its repeats begin then.
    ready: bool,
    /// When its connection was lost, unless it left or is back.
    lost: Option<Instant>,
    /// It was sent away for its world, and is not back.
    differs: bool,
    /// How often it was sent away in this game, and how often of those its
    /// world had begun from a player's image ([`entry`]).
    away: u32,
    image_faults: u32,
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
    /// It asked for a rematch.
    rematch: bool,
}

impl Peer {
    fn new(seat: Seat) -> Self {
        Self {
            seat,
            header: None,
            heard: None,
            report: Report::default(),
            conn: None,
            ready: false,
            lost: None,
            differs: false,
            away: 0,
            image_faults: 0,
            waiting: false,
            transfer: None,
            donates: false,
            excused: 0,
            imaged: false,
            next_bundle: 0,
            told_end: false,
            behind: false,
            unproven: None,
            pending: BTreeMap::new(),
            next_input: 0,
            early: BTreeMap::new(),
            inbox: Inbox::default(),
            outbox: Outbox::default(),
            final_digest: None,
            rematch: false,
        }
    }

    fn plays(&self) -> bool {
        matches!(self.seat, Seat::Player(_))
    }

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
        self.differs = false;
        self.ready = false;
        // It asks again if it did.
        self.rematch = false;
        self.waiting = false;
        self.transfer = None;
        // A world at tick 0 is a new one; a later one is the one it had.
        self.imaged &= tick > 0;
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

    fn status(&self, rtt: Duration, period: Duration) -> Status {
        let quiet = self.heard.map_or(Duration::ZERO, |t| t.elapsed());
        Status {
            seat: self.seat,
            state: match (self.conn, self.lost, self.heard) {
                (Some(_), ..) if quiet > SILENT => State::Silent,
                (Some(_), ..) if self.report.live => State::Connected,
                (Some(_), ..) => State::CatchingUp,
                (None, ..) if self.differs => State::Differs,
                (None, Some(_), _) => State::Lost,
                (None, None, Some(_)) => State::Left,
                (None, None, None) => State::Waiting,
            },
            quiet,
            rtt,
            load: self.report.load,
            behind: period * self.report.behind.min(u32::MAX as u64) as u32,
            rematch: self.rematch,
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

/// The seats and what they need to join.
struct Lobby {
    /// Each peer's.
    tokens: Vec<[u8; 16]>,
    /// The first player's world, which the others must build too.
    header: Option<Header>,
    started: bool,
}

impl Lobby {
    /// The peer a hello is from, or why it may not join.
    fn join(&self, token: [u8; 16], header: &Header) -> Result<usize> {
        // Every token is compared whole: the time says nothing about one.
        let same = |t: &[u8; 16]| t.iter().zip(&token).fold(0, |d, (a, b)| d | (a ^ b)) == 0;
        let peer = self
            .tokens
            .iter()
            .enumerate()
            .fold(None, |p, (i, t)| if same(t) { Some(i) } else { p })
            .context("no such invite")?;
        if let Some(first) = &self.header {
            first.check(header).context(ANOTHER_WORLD)?;
        }
        Ok(peer)
    }
}

const ANOTHER_WORLD: &str = "another world than the first player's";

/// What comparing a round found.
enum Round {
    /// The digest, and the peers who came back or watch with another world.
    Agreed {
        digest: Checkpoint,
        wrong: Vec<(usize, Checkpoint)>,
    },
    Differs(u64, BTreeMap<usize, Checkpoint>),
}

/// The digests reported, by tick and peer.
#[derive(Default)]
struct Digests {
    /// Not compared yet.
    open: BTreeMap<u64, BTreeMap<usize, Checkpoint>>,
    /// What everyone who reported agreed on, and who did.
    agreed: BTreeMap<u64, (Checkpoint, BTreeSet<usize>)>,
}

impl Digests {
    /// Take a report. False if it differs from what was agreed on.
    fn report(&mut self, peer: usize, digest: &Checkpoint) -> bool {
        match self.agreed.get_mut(&digest.tick) {
            Some((agreed, by)) => {
                let same = agreed.total == digest.total;
                if same {
                    by.insert(peer);
                }
                same
            }
            None => {
                self.open.entry(digest.tick).or_default().insert(peer, digest.clone());
                true
            }
        }
    }

    /// The rest that a peer sent away reported, its last digest too, is of
    /// the world that differs: it has yet to bring the right one's.
    fn forget(&mut self, p: usize, peer: &mut Peer) {
        self.open.values_mut().for_each(|by| drop(by.remove(&p)));
        self.open.retain(|_, by| !by.is_empty());
        peer.final_digest = None;
    }

    /// Compare the first round that a player reported and that waits for
    /// none. Of the players who reported, those say what is right whose
    /// worlds have the best claim: first the ones that ran every bundle
    /// themselves, then those begun from a player's image, and last a
    /// player who came back and is not proven yet. Spectators never have a
    /// say. Among those who say, the world that more than half of them
    /// have is the game's, and everyone with another is wrong: sent away,
    /// to come again, while the game goes on. With no such world (two
    /// players who differ, or two against two) nobody can say who is
    /// wrong, and the round differs: the game's end.
    fn compare(&mut self, peers: &[Peer]) -> Option<Round> {
        let round = self.open.first_entry()?;
        let waits = |(p, peer): (usize, &Peer)| {
            peer.plays() && peer.conn.is_some() && !peer.behind && !round.get().contains_key(&p)
        };
        if peers.iter().enumerate().any(waits) || !round.get().keys().any(|p| peers[*p].plays()) {
            return None;
        }
        let (tick, by) = round.remove_entry();
        let claim = |p: &usize| {
            let peer = &peers[*p];
            peer.plays().then_some((peer.unproven.is_some(), peer.imaged))
        };
        let best = by.keys().filter_map(claim).min()?;
        let say: Vec<_> = (by.iter())
            .filter(|(p, _)| claim(p) == Some(best))
            .map(|(_, d)| d)
            .collect();
        let most = |d: &&&Checkpoint| say.iter().filter(|o| o.total == d.total).count() * 2 > say.len();
        let Some(first) = say.iter().find(most).map(|d| (*d).clone()) else {
            return Some(Round::Differs(tick, by));
        };
        let (same, wrong): (BTreeMap<_, _>, _) = by.into_iter().partition(|(_, d)| d.total == first.total);
        self.agreed.insert(tick, (first.clone(), same.into_keys().collect()));
        Some(Round::Agreed {
            digest: first,
            wrong: wrong.into_iter().collect(),
        })
    }

    /// Rounds that each of `players`, the first peers, took part in, or
    /// joined after with an image of the world.
    fn complete(&self, players: &[Peer]) -> u64 {
        let all = |tick: u64, by: &BTreeSet<usize>| {
            (players.iter().enumerate()).all(|(p, peer)| by.contains(&p) || tick < peer.excused)
        };
        (self.agreed.iter()).filter(|(tick, (_, by))| all(**tick, by)).count() as u64
    }
}

/// The player to ask for an image of the world: one who gives them and is
/// at the game's present. First one whose world ran every tick itself; one
/// that began from a player's image only if there is no other.
fn giver(players: &[Peer]) -> Option<Id> {
    let gives =
        |p: &&Peer| p.conn.is_some() && p.donates && p.report.live && !p.behind && !p.waiting && p.transfer.is_none();
    let own = players.iter().filter(gives).find(|p| !p.imaged);
    own.or_else(|| players.iter().find(gives)).and_then(|p| p.conn)
}

/// Where the worlds of one tick are not alike: the parts that differ, and a
/// line for each, with who has which.
fn differences(worlds: &[(String, &Checkpoint)]) -> (Vec<String>, String) {
    let Some(((_, first), others)) = worlds.split_first() else {
        return Default::default();
    };
    let mut parts: Vec<String> = Vec::new();
    for part in others.iter().flat_map(|(_, other)| first.differing(other)) {
        if !parts.contains(&part) {
            parts.push(part);
        }
    }
    let mut lines = String::new();
    for part in &parts {
        // What each holds there, hash and rows, and who, in the order of the
        // worlds.
        let mut contents: Vec<(Option<_>, Vec<&str>)> = Vec::new();
        for (who, world) in worlds {
            let here = (world.parts.iter().find(|p| p.0 == *part)).map(|p| (p.1, p.2));
            match contents.iter_mut().find(|c| c.0 == here) {
                Some((_, all)) => all.push(who),
                None => contents.push((here, vec![who])),
            }
        }
        let said: Vec<String> = (contents.iter())
            .map(|(content, who)| match content {
                Some((hash, rows)) => format!("{} {:016x} ({rows})", who.join(", "), *hash as u64),
                None => format!("{} none", who.join(", ")),
            })
            .collect();
        lines += &format!("  {part}: {}\n", said.join("; "));
    }
    (parts, lines)
}

/// The first few of the parts that differ, for a player to read.
fn named(parts: &[String]) -> String {
    const SHOWN: usize = 4;
    match parts.len() {
        0 => String::new(),
        n if n <= SHOWN => format!(" in {}", parts.join(", ")),
        n => format!(" in {} and {} more", parts[..SHOWN].join(", "), n - SHOWN),
    }
}

/// Close the connection of a peer whose world is not the one `agreed` on,
/// whatever made it differ. It may come again with a new one ([`entry`]):
/// the game goes on ([`DIFFERS`], not the [`DESYNC`] the game ends with
/// when nobody can say whose world is wrong).
fn send_away(link: &mut Link, peer: &mut Peer, theirs: &Checkpoint, agreed: &Checkpoint) {
    let tick = theirs.tick;
    let (parts, lines) = differences(&[(peer.seat.to_string(), theirs), ("the game".into(), agreed)]);
    eprint!("{} came with a world that differs at tick {tick}:\n{lines}", peer.seat);
    if let Some(id) = peer.conn.take() {
        peer.away += 1;
        peer.image_faults += u32::from(peer.imaged);
        link.close(
            id,
            DIFFERS,
            &format!("this world differs at tick {tick}{}", named(&parts)),
        );
        peer.lost = Some(Instant::now());
        peer.differs = true;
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

/// How a game ended.
enum End {
    /// For good, and whether all went well.
    Over(bool),
    /// Every player wants another.
    Rematch,
}

/// Whether the players begin another game: each is here and asked for one.
fn all_want_rematch(players: &[Peer]) -> bool {
    players.iter().all(|p| p.conn.is_some() && p.rematch)
}

/// Where game `game` is recorded: the first one at `path`, a rematch beside
/// it with its number.
fn recording(path: &str, game: u32) -> std::path::PathBuf {
    let path = std::path::Path::new(path);
    if game == 0 {
        return path.into();
    }
    let part = |p: Option<&std::ffi::OsStr>| p.map_or(String::new(), |p| p.to_string_lossy().into_owned());
    let name = format!("{}-{}", part(path.file_stem()), game + 1);
    match path.extension() {
        Some(e) => path.with_file_name(format!("{name}.{}", part(Some(e)))),
        None => path.with_file_name(name),
    }
}

fn run() -> Result<bool> {
    let o = parse()?;
    let bind = o.bind.parse().with_context(|| format!("address {}", o.bind))?;
    let net = Emulator::new(o.latency, o.jitter, o.loss, o.seed);
    let players = o.players as usize;
    let (mut link, relay) = Link::relay(bind, players + o.spectators as usize + SPARE_CONNECTIONS, net)?;
    let seats = seats(&o);
    let tokens: Vec<[u8; 16]> = seats.iter().map(|_| secret()).collect::<Result<_>>()?;
    eprintln!("relay on {}: waiting for {players} players", link.local_addr()?);
    for (seat, &token) in seats.iter().zip(&tokens) {
        eprintln!("{seat}: --invite {}", Invite { relay, token });
    }
    // Connections that have not joined, and since when.
    let mut strangers: BTreeMap<Id, Instant> = BTreeMap::new();
    let mut game = 0;
    loop {
        match play(&o, &mut link, &tokens, game, &mut strangers)? {
            End::Over(well) => return Ok(well),
            End::Rematch => game += 1,
        }
    }
}

/// Every seat, players first.
fn seats(o: &Opts) -> Vec<Seat> {
    let spectators = (0..o.spectators).map(Seat::Spectator);
    (0..o.players).map(Seat::Player).chain(spectators).collect()
}

/// One game, from its lobby to its end: `game` is 0 for the first, and one
/// more each rematch.
fn play(
    o: &Opts,
    link: &mut Link,
    tokens: &[[u8; 16]],
    game: u32,
    strangers: &mut BTreeMap<Id, Instant>,
) -> Result<End> {
    let players = o.players as usize;
    let period = Duration::from_secs_f64(1.0 / o.hz);
    let last = o.ticks.unwrap_or(u64::MAX);
    // The save the first game begins from, and what it says of its world.
    let resume = match o.resume.as_ref().filter(|_| game == 0) {
        Some(path) => {
            let bytes = ae_sim_types::snapshot::read_file(path).with_context(|| format!("the save {path}"))?;
            let saved = ae_sim_types::snapshot::Header::read(&bytes).with_context(|| format!("the save {path}"))?;
            ensure!(
                saved.tick > 0 && saved.tick < last && bytes.len() <= ae_net::snapshot::LIMIT,
                "the save {path} is of tick {} and {} bytes: the game needs a tick from 1 to before its last, and at most {} bytes",
                saved.tick,
                bytes.len(),
                ae_net::snapshot::LIMIT
            );
            eprintln!("relay: the game resumes at tick {} from {path}", saved.tick);
            let image = ae_net::snapshot::Image {
                tick: saved.tick,
                digest: saved.digest,
                bytes: bytes.into(),
            };
            Some((image, saved))
        }
        None => None,
    };
    let first = resume.as_ref().map_or(0, |(image, _)| image.tick);
    let mut peers: Vec<Peer> = seats(o).into_iter().map(Peer::new).collect();
    let mut lobby = Lobby {
        tokens: tokens.to_vec(),
        header: None,
        started: false,
    };
    // Since when no player is in the lobby.
    let mut nobody = Instant::now();
    let mut rematch = false;
    let mut recorder = None;
    let mut recorded = 0;

    let mut closed = first;
    // The bundles closed that have commands; the others are empty.
    let mut history: BTreeMap<u64, TickBundle> = BTreeMap::new();
    let mut digests = Digests::default();
    let mut incoming = ae_net::snapshot::Incoming::default();
    let mut latest: Option<ae_net::snapshot::Image> = None;
    // The connection asked for the image in flight.
    let mut donor: Option<Id> = None;
    let mut requested: Option<Instant> = None;
    let mut generation = 0u64;
    // When the player was asked, and when a request last brought nothing.
    let mut asked_at: Option<Instant> = None;
    let mut missed: Option<Instant> = None;
    // The last image a player gave, with its request: for those who join
    // while it is not too old.
    let mut kept: Option<(u64, ae_net::snapshot::Image)> = None;
    let max_age = (o.image_age as f64 * o.hz) as u64;
    let mut failed = false;
    let (mut desync, mut commands, mut late, mut rejoined) = (0u64, 0u64, 0u64, 0u64);
    // The parts that differ at the tick of the desync.
    let mut desync_in = String::new();
    let mut next_close = Instant::now();
    let mut started = Instant::now();
    let mut ended_at: Option<Instant> = None;
    // What everyone was told last, and when.
    let mut told: (Vec<(State, bool)>, Instant) = (Vec::new(), started);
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
                (Event::Packet(Packet::Hello { game: of, .. }), None)
                    if of.is_some_and(|of| of != game) && strangers.remove(&id).is_some() =>
                {
                    link.close(id, REMATCH, "the players began another game");
                }
                (
                    Event::Packet(Packet::Hello {
                        token,
                        header,
                        tick,
                        snapshot,
                        ..
                    }),
                    None,
                ) if strangers.remove(&id).is_some() => {
                    let joined = lobby.join(token, &header).and_then(|p| {
                        ensure!(tick <= closed, "a world at tick {tick} of a game at {closed}");
                        let (away, faults) = (peers[p].away, peers[p].image_faults);
                        ensure!(
                            entry(away, faults, snapshot, o.policy) != Entry::Refused,
                            "this seat's world differed from the game's {away} times"
                        );
                        if let Some((image, saved)) = resume.as_ref().filter(|_| tick < first) {
                            ensure!(
                                snapshot,
                                "the game resumes from a save at tick {}: join it with --trust-images",
                                image.tick
                            );
                            saved
                                .check(
                                    header.module_hash,
                                    header.schema_hash,
                                    [header.param, header.param2],
                                    &header.origin(),
                                )
                                .context("the save the game resumes from is of another world")?;
                        }
                        Ok(p)
                    });
                    match joined {
                        Ok(p) => {
                            if lobby.header.is_none() && peers[p].plays() {
                                // The first player's world is the game's: not
                                // every spectator who waits may have it.
                                for other in peers.iter_mut().filter(|o| !o.plays()) {
                                    let same = other.header.as_ref().is_none_or(|h| header.check(h).is_ok());
                                    if let Some(id) = other.conn.take_if(|_| !same) {
                                        link.close(id, REFUSED, ANOTHER_WORLD);
                                    }
                                }
                                lobby.header = Some(header.clone());
                            }
                            let peer = &mut peers[p];
                            let (seat, before) = (peer.seat, peer.heard.is_some());
                            peer.header = Some(header);
                            if let Some(old) = peer.conn {
                                link.close(old, REPLACED, "the player joined again");
                                // What it was sending is of a connection gone.
                                if donor.take_if(|d| *d == old).is_some() {
                                    latest = None;
                                    requested = None;
                                    incoming = Default::default();
                                }
                            }
                            peer.connect(id, tick, lobby.started.then_some(closed));
                            peer.donates = snapshot && peer.plays();
                            // A world from before the save has it to load:
                            // no bundle before it exists.
                            let load = resume.as_ref().filter(|_| tick < first).map(|(image, _)| image);
                            if let Some(image) = load {
                                peer.next_bundle = first;
                                peer.report.live = false;
                                peer.report.behind = closed - tick;
                                peer.transfer = Some(ae_net::snapshot::Outgoing::new(0, image.clone()));
                            }
                            let by_image = entry(peer.away, peer.image_faults, snapshot, o.policy) == Entry::Image;
                            peer.waiting = load.is_none() && by_image && tick == 0 && closed > first && closed < last;
                            if peer.away > 0 {
                                eprintln!(
                                    "{seat} comes again after its world differed ({} times): {}",
                                    peer.away,
                                    if peer.waiting {
                                        "by a player's image"
                                    } else {
                                        "by the bundles"
                                    }
                                );
                            }
                            link.send(
                                id,
                                &Packet::Joined {
                                    seat,
                                    game,
                                    period,
                                    next: closed,
                                    input: peer.next_input,
                                },
                            )?;
                            if peer.waiting {
                                link.send(id, &Packet::SnapshotPending)?;
                            }
                            if load.is_some() {
                                link.send(id, &Packet::Resumed(first))?;
                            }
                            match (lobby.started, before) {
                                (true, true) => {
                                    rejoined += 1;
                                    eprintln!("{seat} is back at tick {tick} of {closed}");
                                }
                                (true, false) => eprintln!("{seat} joined at tick {tick} of {closed}"),
                                (false, _) => eprintln!("{seat} joined"),
                            }
                        }
                        Err(e) => {
                            eprintln!("refused a connection: {e:#}");
                            link.close(id, REFUSED, &format!("{e:#}"));
                        }
                    }
                }
                // Request zero is the recipient's: it gave up an image that
                // did not come, and runs the bundles.
                (Event::Packet(Packet::SnapshotCancel(0)), Some(p)) => {
                    peers[p].waiting = false;
                    peers[p].transfer = None;
                }
                (Event::Packet(Packet::SnapshotUnavailable(request)), Some(p)) if p < players => {
                    failed |= requested.is_some() && donor == Some(id) && request == generation;
                }
                (Event::Packet(Packet::Snapshot(chunk)), Some(p)) if p < players => {
                    if requested.is_some() && donor == Some(id) && chunk.request == generation && latest.is_none() {
                        if chunk.tick > closed {
                            failed = true;
                            continue;
                        }
                        // A slow link can keep making progress. Old requests
                        // cannot reset this one's timer or poison its chunks.
                        requested = Some(Instant::now());
                        match incoming.push(chunk) {
                            Ok(Some(image)) => {
                                eprintln!(
                                    "received join snapshot at tick {} ({} bytes) from {}, {:.0} ms after asking",
                                    image.tick,
                                    image.bytes.len(),
                                    peers[p].seat,
                                    asked_at.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3)
                                );
                                latest = Some(image);
                            }
                            Err(_) => failed = true,
                            Ok(None) => (),
                        }
                    }
                }
                (Event::Packet(Packet::Input(input)), Some(p)) if p < players => peers[p].take(input.seq, input.bundle),
                (Event::Packet(Packet::Digest(digest)), Some(p)) => {
                    let peer = &mut peers[p];
                    let tick = digest.tick;
                    if !digests.report(p, &digest) {
                        // An image of this game may carry what made a world
                        // differ: the one kept goes, and this one's own.
                        if donor.is_some() && donor == peer.conn {
                            (latest, failed) = (None, true);
                        }
                        if kept.take().is_some() {
                            eprintln!("drops the image kept: a world differed");
                        }
                        send_away(link, peer, &digest, &digests.agreed[&tick].0);
                        digests.forget(p, peer);
                        continue;
                    }
                    if digests.agreed.contains_key(&tick) {
                        peer.agreed(tick);
                    }
                    if tick == last {
                        peer.final_digest = Some(digest.total);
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
                (Event::Packet(Packet::Rematch), Some(p)) if p < players => {
                    if !std::mem::replace(&mut peers[p].rematch, true) {
                        eprintln!("{} wants a rematch", peers[p].seat);
                    }
                }
                // A spectator has no inputs to repeat.
                (Event::Packet(Packet::Repeats { want, pieces }), Some(p)) if p < players || pieces.is_empty() => {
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
                            Err(e) => eprintln!("{} sent a bad piece: {e:#}", peer.seat),
                        }
                    }
                    peer.outbox.reported(want);
                    link.repeat(id, |room| peer.outbox.packets(peer.next_input, room, answer));
                }
                (Event::Packet(_), _) => {
                    strangers.remove(&id);
                    link.close(id, REFUSED, "a packet out of place");
                    if let Some(p) = player {
                        eprintln!("{} sent a packet out of place", peers[p].seat);
                        peers[p].conn = None;
                        peers[p].transfer = None;
                    }
                }
                (Event::Closed { code, reason }, _) => {
                    strangers.remove(&id);
                    if let Some(p) = player {
                        peers[p].conn = None;
                        peers[p].transfer = None;
                        if code == Some(LEFT) {
                            eprintln!("{} left the game", peers[p].seat);
                        } else {
                            eprintln!("{} is lost: {reason}", peers[p].seat);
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
        // Worlds that differ end the relay, not the game alone.
        if lobby.started && desync == 0 && all_want_rematch(&peers[..players]) {
            rematch = true;
            break;
        }
        // How everyone does, for everyone to see.
        let statuses: Vec<Status> = (peers.iter())
            .map(|peer| peer.status(peer.conn.map_or(Duration::ZERO, |id| link.rtt(id)), period))
            .collect();
        let said = |s: &Status| (s.state, s.rematch);
        if told.1.elapsed() >= TELL_EVERY || !told.0.iter().copied().eq(statuses.iter().map(said)) {
            told = (statuses.iter().map(said).collect(), Instant::now());
            for id in peers.iter().filter_map(|p| p.conn) {
                link.send(id, &Packet::Players(statuses.clone()))?;
            }
        }
        if !lobby.started {
            if peers[..players].iter().all(|p| p.conn.is_none()) {
                lobby.header = None;
            } else {
                nobody = Instant::now();
            }
            // The save goes out before the game: it starts with every
            // player's world at the save's tick.
            for peer in &mut peers {
                let (Some(id), Some(tx)) = (peer.conn, &mut peer.transfer) else {
                    continue;
                };
                while link.backlog(id) < HISTORY_AHEAD {
                    let Some(packet) = tx.next_chunk() else { break };
                    link.send(id, &packet)?;
                }
                if tx.done() {
                    peer.excused = peer.excused.max(tx.image.tick);
                    peer.transfer = None;
                }
            }
            if game > 0 && nobody.elapsed() > BACK {
                println!("relay: nobody came for the rematch");
                for id in peers.iter().filter_map(|p| p.conn) {
                    link.close(id, IN_SYNC, "the game ended");
                }
                link.finish(LAST_WORD);
                return Ok(End::Over(true));
            }
            // A player lost here joins again, so `ready` is asked of this
            // connection.
            peers
                .iter_mut()
                .filter(|p| p.conn.is_none())
                .for_each(|p| p.ready = false);
            // Were one still waiting for a lost answer, it would start behind.
            let loading = |p: &Peer| p.transfer.is_some() || p.report.behind > 0;
            if peers[..players].iter().any(|p| !p.ready || loading(p)) {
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
                let file = std::io::BufWriter::new(std::fs::File::create(recording(path, game))?);
                recorder = Some(Recorder::new(file, lobby.header.as_ref().unwrap())?);
            }
            started = Instant::now();
            next_close = started;
        }
        while let Some(round) = digests.compare(&peers) {
            match round {
                Round::Agreed { digest, wrong } => {
                    let tick = digest.tick;
                    for (p, peer) in peers.iter_mut().enumerate() {
                        if let Some((_, theirs)) = wrong.iter().find(|w| w.0 == p) {
                            if donor.is_some() && donor == peer.conn {
                                (latest, failed) = (None, true);
                            }
                            if kept.take().is_some() {
                                eprintln!("drops the image kept: a world differed");
                            }
                            send_away(link, peer, theirs, &digest);
                            digests.forget(p, peer);
                        } else if digests.agreed[&tick].1.contains(&p) {
                            peer.agreed(tick);
                        }
                    }
                    // In order: a player who came back may bring an older one.
                    let newer = tick > recorded;
                    if let Some(r) = recorder.as_mut().filter(|_| newer) {
                        recorded = tick;
                        r.checkpoint(&digest)?;
                    }
                }
                Round::Differs(tick, by) if desync == 0 => {
                    let worlds: Vec<_> = (by.iter()).map(|(p, d)| (peers[*p].seat.to_string(), d)).collect();
                    let (parts, lines) = differences(&worlds);
                    eprint!("DESYNC at tick {tick}, who has what:\n{lines}");
                    (desync, desync_in) = (tick, named(&parts));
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
        if peers[..players].iter().all(|p| p.conn.is_none()) {
            next_close = now + period;
        }
        if closed < last && now >= next_close {
            let tick = closed;
            let mut bundle = TickBundle::new(tick);
            for (player, peer) in peers[..players].iter_mut().enumerate() {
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
        // Those who join together wait for one image, and the relay keeps
        // it for those who join later: a player is asked for another only
        // when it is too old ([`supply`]), and not again for a while after
        // a request that brought nothing, whoever cancelled it.
        let mut arrived = false;
        if let Some(image) = &latest
            && let Some((checkpoint, _)) = digests.agreed.get(&image.tick)
        {
            if checkpoint.total == image.digest {
                eprintln!("keeps the image of tick {}", image.tick);
                kept = latest.take().map(|image| (generation, image));
                (requested, donor, arrived) = (None, None, true);
            } else {
                failed = true;
            }
        }
        let waiting = peers.iter().any(|p| p.waiting && p.conn.is_some());
        let age = kept.as_ref().map(|(_, image)| closed.saturating_sub(image.tick));
        // The player asked, while its connection is there.
        let source = donor.filter(|id| peers[..players].iter().any(|p| p.conn == Some(*id)));
        let asked = requested.map(|since| !failed && source.is_some() && since.elapsed() < IMAGE_QUIET);
        let from = giver(&peers[..players]);
        let step = if arrived || closed == last {
            // The image that just came is its waiters', whatever its age.
            kept.as_ref().map_or(Supply::None, |_| Supply::Kept)
        } else if !waiting {
            // Nobody to give one to. An image that has come whole and
            // waits for its tick's digests is still worth keeping.
            if latest.is_some() && asked == Some(true) {
                Supply::Wait
            } else {
                Supply::None
            }
        } else {
            let retry = missed.is_none_or(|t| t.elapsed() >= ASK_AGAIN);
            supply(age, max_age, asked, from.is_some(), retry)
        };
        match step {
            Supply::Wait => (),
            Supply::Ask => {
                if let Some(id) = from
                    && let Some(giver) = peers.iter().find(|p| p.conn == Some(id))
                {
                    generation += 1;
                    link.send(id, &Packet::SnapshotRequest(generation))?;
                    eprintln!(
                        "asks {} for an image of the world: {}",
                        giver.seat,
                        match age {
                            Some(age) => format!("the one kept is {:.0} s of the game old", age as f64 / o.hz),
                            None => "none is kept".into(),
                        }
                    );
                    donor = Some(id);
                    requested = Some(Instant::now());
                    asked_at = requested;
                }
            }
            Supply::Kept | Supply::None => {
                // A request still open ends here, with no image.
                if requested.take().is_some() {
                    missed = Some(Instant::now());
                    if let Some(id) = source {
                        link.send(id, &Packet::SnapshotCancel(generation))?;
                    }
                }
                donor = None;
                for peer in peers.iter_mut().filter(|p| p.waiting) {
                    peer.waiting = false;
                    let Some(id) = peer.conn else { continue };
                    match kept.as_ref().filter(|_| step == Supply::Kept) {
                        Some((request, image)) => {
                            let age = closed.saturating_sub(image.tick);
                            eprintln!(
                                "{} gets the image kept, of tick {} ({:.1} s of the game old{})",
                                peer.seat,
                                image.tick,
                                age as f64 / o.hz,
                                if age > max_age && !arrived {
                                    ", more than --image-age: no new one came"
                                } else {
                                    ""
                                }
                            );
                            peer.transfer = Some(ae_net::snapshot::Outgoing::new(*request, image.clone()));
                        }
                        None => link.send(id, &Packet::SnapshotUnavailable(generation))?,
                    }
                }
                incoming = Default::default();
                latest = None;
                failed = false;
            }
        }
        // Everyone gets the bundles after the last it got: the one that
        // just closed, or what it missed.
        for peer in &mut peers {
            let Some(id) = peer.conn else { continue };
            // The log goes first, while the donor works: a joiner whose
            // image does not come or is refused runs it from tick 0.
            if let Some(tx) = &mut peer.transfer
                && peer.next_bundle >= tx.image.tick
            {
                while link.backlog(id) < HISTORY_AHEAD {
                    let Some(packet) = tx.next_chunk() else { break };
                    link.send(id, &packet)?;
                }
                if tx.done() {
                    eprintln!(
                        "handed the image of tick {} to {}'s connection in {:.0} ms",
                        tx.image.tick,
                        peer.seat,
                        tx.started.elapsed().as_secs_f64() * 1e3
                    );
                    peer.excused = peer.excused.max(tx.image.tick);
                    // Request 0 is the save a game resumes from: everyone's.
                    peer.imaged = tx.request != 0;
                    peer.transfer = None;
                }
                continue;
            }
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
        // Spectators who are there see the last tick too.
        let waits = peers.iter().any(|p| {
            let here = p.conn.is_some() && (p.plays() || closed == last);
            (here || p.plays() && p.expected_back()) && p.final_digest.is_none()
        });
        if !waits || ended_at.is_some_and(|t| t.elapsed() > Duration::from_secs(60)) {
            break;
        }
        std::thread::sleep(Duration::from_micros(500));
    }
    let finals: Vec<Option<u128>> = peers[..players].iter().map(|p| p.final_digest).collect();
    // Say how it ended, and stay until everyone had the time to hear it.
    let (code, reason) = match desync {
        0 if rematch => (REMATCH, "the players began another game".to_string()),
        0 => (IN_SYNC, "the game ended".to_string()),
        tick => (DESYNC, format!("DESYNC at tick {tick}{desync_in}")),
    };
    for id in peers.iter().filter_map(|p| p.conn) {
        link.close(id, code, &reason);
    }
    let wall = started.elapsed().as_secs_f64();
    // The new game's players come on the same link, which hears them.
    if !rematch {
        link.finish(LAST_WORD);
    }
    // Every input came before its player's final digest: these were for a
    // tick after the last, or arrived after it.
    let unused: usize = peers.iter().flat_map(|p| p.pending.values()).map(Vec::len).sum();
    // A game without a last tick has no final digests: its players leave at
    // ticks of their own.
    let agree = o.ticks.is_none() || rematch || finals.iter().all(|d| d.is_some() && *d == finals[0]);
    if let Some(r) = recorder {
        r.finish(closed)?;
    }
    let checked = digests.complete(&peers[..players]);
    // Every checkpoint round must have been compared, or "in sync" means
    // nothing (a round only completes once every player reported it).
    let every = lobby.header.map_or(1, |h| h.checkpoint_every.max(1));
    // A game from a save has the rounds from the save's tick on.
    let expected = (o.ticks.filter(|_| !rematch)).map(|t| t.div_ceil(every) - first.saturating_sub(1) / every);
    let complete = expected.is_none_or(|e| checked == e);
    println!(
        "relay: {} ticks in {wall:.1} s ({:.1} Hz), {} players, {commands} commands ({late} batches taken late), {unused} after the end, {checked}{} digest rounds compared{}, {}{}; sent {} datagrams ({} KB), dropped {}{}",
        closed,
        // A game from a save ran none of the ticks before it.
        (closed - first.min(closed)) as f64 / wall,
        players,
        expected.map_or(String::new(), |e| format!(" of {e}")),
        if complete { "" } else { " (INCOMPLETE)" },
        if desync == 0 {
            "in sync".to_string()
        } else {
            format!("DESYNC first at tick {desync}{desync_in}")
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
            _ if rematch => "; the players want a rematch".to_string(),
            _ if o.ticks.is_none() => String::new(),
            Some(d) if agree => format!("; final digests agree ({:016x})", d as u64),
            _ if finals
                .iter()
                .flatten()
                .all(|d| Some(d) == finals.iter().flatten().next()) =>
            {
                let silent: Vec<usize> = (0..players).filter(|&p| finals[p].is_none()).collect();
                format!("; no final digest from players {silent:?}")
            }
            _ => format!("; final digests DIFFER {finals:x?}"),
        },
    );
    Ok(match rematch {
        true => End::Rematch,
        false => End::Over(desync == 0 && agree && complete),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What everyone is told of a player, from before it joins until it left.
    #[test]
    fn a_player_s_state_is_told() {
        let mut peer = Peer::new(Seat::Player(0));
        let ms = Duration::from_millis;
        let state = |p: &Peer| p.status(ms(40), ms(50)).state;
        assert_eq!(state(&peer), State::Waiting);
        let id = Id { 0: 1 };
        peer.connect(id, 0, None);
        assert_eq!(state(&peer), State::Connected);
        peer.heard = Some(Instant::now() - SILENT * 3);
        assert_eq!(state(&peer), State::Silent);
        (peer.conn, peer.lost) = (None, Some(Instant::now()));
        assert_eq!(state(&peer), State::Lost);
        peer.differs = true;
        assert_eq!(state(&peer), State::Differs);
        peer.connect(id, 100, Some(160));
        let s = peer.status(ms(40), ms(50));
        assert_eq!((s.state, s.behind, s.rtt), (State::CatchingUp, ms(3000), ms(40)));
        peer.report.live = true;
        assert_eq!(state(&peer), State::Connected);
        peer.conn = None;
        assert_eq!(state(&peer), State::Left);
    }

    /// Every player has to be here and ask: not one who asked and was lost,
    /// nor the others alone.
    #[test]
    fn a_rematch_takes_every_player() {
        let mut peers = [0, 1].map(|n| Peer::new(Seat::Player(n)));
        for (n, peer) in peers.iter_mut().enumerate() {
            peer.connect(Id { 0: n }, 0, None);
        }
        assert!(!all_want_rematch(&peers));
        peers[0].rematch = true;
        assert!(!all_want_rematch(&peers));
        peers[1].rematch = true;
        assert!(all_want_rematch(&peers));
        peers[1].conn = None;
        assert!(!all_want_rematch(&peers));
        peers[1].connect(Id { 0: 7 }, 60, Some(90));
        assert!(!all_want_rematch(&peers), "a client started again did not ask");
        // Compared as paths: Windows joins them with a `\`.
        let path = std::path::Path::new;
        assert_eq!(recording("a/game.aerep", 0), path("a/game.aerep"));
        assert_eq!(recording("a/game.aerep", 2), path("a/game-3.aerep"));
        assert_eq!(recording("a/game", 1), path("a/game-2"));
    }

    /// A world of two parts; `total` makes the second.
    fn world(tick: u64, total: u128) -> Checkpoint {
        Checkpoint {
            tick,
            total,
            parts: vec![("Health".into(), 1, 40), ("Position".into(), total, 40)],
        }
    }

    /// Whose worlds are alike is said of each part that differs, and of no
    /// other.
    #[test]
    fn what_differs_is_named() {
        let (a, mut b) = (world(60, 5), world(60, 9));
        b.parts.push(("(host nav)".into(), 7, 3));
        let who = |n| format!("player {n}");
        let (parts, lines) = differences(&[(who(0), &a), (who(1), &b), (who(2), &a)]);
        assert_eq!(parts, ["Position", "(host nav)"]);
        assert_eq!(
            lines,
            "  Position: player 0, player 2 0000000000000005 (40); player 1 0000000000000009 (40)\n  \
             (host nav): player 0, player 2 none; player 1 0000000000000007 (3)\n"
        );
        assert_eq!(named(&parts), " in Position, (host nav)");
        let many: Vec<String> = (0..6).map(|n| format!("C{n}")).collect();
        assert_eq!(named(&many), " in C0, C1, C2, C3 and 2 more");
    }

    /// A spectator's digest is held against the players', never the other
    /// way around, whichever comes first.
    #[test]
    fn a_spectator_has_no_say() {
        let peers = [0, 1].map(|n| Peer::new(Seat::Player(n)));
        let peers: Vec<Peer> = peers.into_iter().chain([Peer::new(Seat::Spectator(0))]).collect();
        let mut d = Digests::default();
        assert!(d.report(2, &world(60, 9)));
        assert!(d.compare(&peers).is_none(), "no player's digest to go by");
        assert!(d.report(0, &world(60, 5)) && d.report(1, &world(60, 5)));
        match d.compare(&peers) {
            Some(Round::Agreed { digest, wrong }) => assert_eq!((digest.total, wrong), (5, vec![(2, world(60, 9))])),
            _ => panic!("no round"),
        }
        assert_eq!(d.complete(&peers[..2]), 1, "a round is the players'");
        assert!(d.report(0, &world(90, 5)) && d.report(1, &world(90, 5)));
        assert!(matches!(d.compare(&peers), Some(Round::Agreed { digest, .. }) if digest.tick == 90));
        assert!(!d.report(2, &world(90, 9)) && d.report(2, &world(90, 5)));
        // Players who differ do so whatever a spectator has.
        assert!(d.report(2, &world(120, 5)) && d.report(0, &world(120, 5)) && d.report(1, &world(120, 6)));
        assert!(matches!(d.compare(&peers), Some(Round::Differs(120, _))));
    }

    /// A player handed an image of the world has no round before its tick
    /// to report; from there on it has, like everyone.
    #[test]
    fn rounds_before_an_image_are_not_the_joiner_s() {
        let mut peers = [0, 1].map(|n| Peer::new(Seat::Player(n)));
        let mut d = Digests::default();
        for tick in [30, 60, 90] {
            assert!(d.report(0, &world(tick, 5)));
            assert!(matches!(d.compare(&peers), Some(Round::Agreed { .. })));
        }
        assert_eq!(d.complete(&peers), 0);
        peers[1].excused = 60;
        assert_eq!(d.complete(&peers), 1, "the round at 30 only");
        assert!(d.report(1, &world(60, 5)) && d.report(1, &world(90, 5)));
        assert_eq!(d.complete(&peers), 3);
    }

    /// The image a joiner waits for comes from a player at the game's
    /// present who gives them, and from one whose world began from an image
    /// itself only when nobody else has one.
    #[test]
    fn who_gives_the_image() {
        let mut peers = [0, 1, 2].map(|n| Peer::new(Seat::Player(n)));
        for (n, peer) in peers.iter_mut().enumerate() {
            peer.connect(Id { 0: n }, 0, None);
        }
        assert_eq!(giver(&peers), None, "nobody offered");
        peers[1].donates = true;
        peers[2].donates = true;
        assert_eq!(giver(&peers), Some(Id { 0: 1 }));
        // One that waits for an image, is behind, or is being sent one has none to give.
        peers[1].waiting = true;
        assert_eq!(giver(&peers), Some(Id { 0: 2 }));
        peers[1].waiting = false;
        peers[1].behind = true;
        assert_eq!(giver(&peers), Some(Id { 0: 2 }));
        peers[1].behind = false;
        peers[1].report.live = false;
        assert_eq!(giver(&peers), Some(Id { 0: 2 }));
        peers[1].report.live = true;
        // A world from an image comes after one that ran every tick.
        peers[1].imaged = true;
        assert_eq!(giver(&peers), Some(Id { 0: 2 }));
        peers[2].conn = None;
        assert_eq!(giver(&peers), Some(Id { 0: 1 }), "the only one left");
        // The same world on a new connection is still an image's; a new
        // world is its own again.
        peers[1].connect(Id { 0: 7 }, 60, Some(90));
        assert!(peers[1].imaged);
        peers[1].connect(Id { 0: 8 }, 0, Some(90));
        assert!(!peers[1].imaged);
    }

    /// A player who came back with another world is the one wrong, whichever
    /// digest comes first; a proven one is as good as any.
    #[test]
    fn a_world_brought_back_is_the_one_wrong() {
        let players = |unproven| {
            let peer = |u| Peer {
                unproven: u,
                ..Peer::new(Seat::Player(0))
            };
            [peer(None), peer(None), peer(unproven)]
        };
        for order in [[0, 1, 2], [2, 1, 0]] {
            let mut d = Digests::default();
            for p in order {
                assert!(d.report(p, &world(60, if p == 2 { 9 } else { 5 })));
            }
            match d.compare(&players(Some(40))) {
                Some(Round::Agreed { digest, wrong }) => {
                    assert_eq!((digest.total, wrong), (5, vec![(2, world(60, 9))]))
                }
                _ => panic!("no round"),
            }
            assert_eq!(d.complete(&players(None)), 0);
            // It comes again, with the right world.
            assert!(!d.report(2, &world(60, 9)) && d.report(2, &world(60, 5)));
            assert_eq!(d.complete(&players(None)), 1);
            for p in order {
                assert!(d.report(p, &world(90, if p == 2 { 9 } else { 5 })));
            }
            // Proven, it is one of three: the two others say what is right.
            assert!(matches!(d.compare(&players(None)), Some(Round::Agreed { wrong, .. }) if wrong[0].0 == 2));
        }
        // It may have reported the rest of its game before the first round
        // was compared: nothing of that counts.
        let mut d = Digests::default();
        let mut peers = players(Some(40));
        for tick in [60, 90, 120] {
            assert!(d.report(2, &world(tick, 9)));
        }
        peers[2].final_digest = Some(9);
        assert!(d.report(0, &world(60, 5)) && d.report(1, &world(60, 5)));
        assert!(matches!(d.compare(&peers), Some(Round::Agreed { wrong, .. }) if wrong.len() == 1));
        d.forget(2, &mut peers[2]);
        assert_eq!(peers[2].final_digest, None, "the game waits for its last digest");
        assert!(d.open.is_empty() && d.agreed.contains_key(&60));
        let mut back = Peer {
            unproven: Some(40),
            ..Peer::new(Seat::Player(0))
        };
        back.agreed(30);
        assert_eq!(back.unproven, Some(40), "it may have brought that one from before");
        back.agreed(60);
        assert_eq!(back.unproven, None);
    }

    /// A world that began from a player's image has no say against one that
    /// ran every bundle: it is sent away, however long it agreed before.
    /// Worlds from images alone say what is right like any others.
    #[test]
    fn a_world_from_an_image_is_the_one_wrong() {
        let players = |imaged: [bool; 3]| {
            imaged.map(|imaged| Peer {
                imaged,
                ..Peer::new(Seat::Player(0))
            })
        };
        let report = |d: &mut Digests, tick| {
            for p in [2, 0, 1] {
                assert!(d.report(p, &world(tick, if p == 2 { 9 } else { 5 })));
            }
        };
        let mut d = Digests::default();
        report(&mut d, 60);
        match d.compare(&players([false, false, true])) {
            Some(Round::Agreed { digest, wrong }) => assert_eq!((digest.total, wrong), (5, vec![(2, world(60, 9))])),
            _ => panic!("no round"),
        }
        // One world that ran the game is enough to say so.
        report(&mut d, 90);
        match d.compare(&players([true, false, true])) {
            Some(Round::Differs(90, _)) => panic!("the image's worlds had a say"),
            Some(Round::Agreed { digest, wrong }) => assert_eq!((digest.total, wrong.len()), (5, 1)),
            _ => panic!("no round"),
        }
        report(&mut d, 120);
        assert!(matches!(
            d.compare(&players([true, true, true])),
            Some(Round::Agreed { digest, wrong }) if digest.total == 5 && wrong.len() == 1
        ));
        // Two of them against the one that ran the game: it is right.
        report(&mut d, 150);
        match d.compare(&players([true, true, false])) {
            Some(Round::Agreed { digest, wrong }) => assert_eq!((digest.total, wrong.len()), (9, 2)),
            _ => panic!("the image's worlds had a say"),
        }
    }

    /// Whatever made a world differ, the one that most players do not have
    /// is wrong, and with no such world the game is a desync.
    #[test]
    fn the_odd_world_out_is_the_one_wrong() {
        let players = |n: u32| -> Vec<Peer> { (0..n).map(|p| Peer::new(Seat::Player(p))).collect() };
        let round = |tick, worlds: &[u128]| {
            let mut d = Digests::default();
            for (p, total) in worlds.iter().enumerate() {
                assert!(d.report(p, &world(tick, *total)));
            }
            d.compare(&players(worlds.len() as u32))
        };
        match round(60, &[5, 9, 5]) {
            Some(Round::Agreed { digest, wrong }) => assert_eq!((digest.total, wrong), (5, vec![(1, world(60, 9))])),
            _ => panic!("two of three did not say"),
        }
        match round(60, &[9, 5, 5, 5, 7]) {
            Some(Round::Agreed { digest, wrong }) => assert_eq!((digest.total, wrong.len()), (5, 2)),
            _ => panic!("three of five did not say"),
        }
        assert!(matches!(round(60, &[5, 9]), Some(Round::Differs(60, _))));
        assert!(matches!(round(60, &[5, 9, 5, 9]), Some(Round::Differs(60, _))));
        assert!(matches!(round(60, &[5, 9, 7]), Some(Round::Differs(60, _))));
        assert!(
            matches!(round(60, &[5, 5, 9, 7]), Some(Round::Differs(60, _))),
            "half is not most"
        );
    }

    /// How a seat that was sent away comes again is the relay's choice.
    #[test]
    fn how_a_seat_enters_again() {
        let policy = Policy {
            rejoins: 3,
            image_tries: 1,
        };
        // A new client, or one whose own run of the game differed.
        assert_eq!(entry(0, 0, true, policy), Entry::Image);
        assert_eq!(entry(1, 0, true, policy), Entry::Image);
        assert_eq!(entry(1, 0, false, policy), Entry::Bundles, "its client takes no image");
        // Its world from an image differed: the bundles.
        assert_eq!(entry(1, 1, true, policy), Entry::Bundles);
        assert_eq!(entry(3, 1, true, policy), Entry::Bundles);
        assert_eq!(entry(4, 1, true, policy), Entry::Refused);
        let lenient = Policy {
            rejoins: 0,
            image_tries: 2,
        };
        assert_eq!(entry(0, 0, true, lenient), Entry::Image);
        assert_eq!(entry(1, 1, true, lenient), Entry::Refused);
        assert_eq!(entry(0, 1, true, lenient), Entry::Image, "one more image");
    }

    /// The relay keeps the image a player gave and hands it to those who
    /// join while it is young enough; past that a player is asked for
    /// another, and the old one is still better than none.
    #[test]
    fn which_image_a_joiner_gets() {
        let max = 900;
        // None kept: ask, wait for it, and without it the bundles.
        assert_eq!(supply(None, max, None, true, true), Supply::Ask);
        assert_eq!(supply(None, max, Some(true), true, true), Supply::Wait);
        assert_eq!(
            supply(None, max, Some(false), true, true),
            Supply::None,
            "the request failed"
        );
        assert_eq!(supply(None, max, None, false, true), Supply::None, "nobody gives one");
        assert_eq!(
            supply(None, max, None, true, false),
            Supply::None,
            "one failed just now"
        );
        // One kept, young enough: it, and no player is asked.
        assert_eq!(supply(Some(0), max, None, true, true), Supply::Kept);
        assert_eq!(supply(Some(900), max, None, true, true), Supply::Kept);
        // Too old: another, and the old one where none comes.
        assert_eq!(supply(Some(901), max, None, true, true), Supply::Ask);
        assert_eq!(supply(Some(950), max, Some(true), true, true), Supply::Wait);
        assert_eq!(supply(Some(950), max, Some(false), true, true), Supply::Kept);
        assert_eq!(supply(Some(901), max, None, false, true), Supply::Kept);
        assert_eq!(supply(Some(901), max, None, true, false), Supply::Kept);
        // `--image-age 0`: every joiner's image is a new one.
        assert_eq!(supply(Some(1), 0, None, true, true), Supply::Ask);
    }
}
