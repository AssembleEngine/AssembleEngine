//! Relay-paced lockstep (M5), over QUIC.
//!
//! The relay owns time: every tick it closes one [`TickBundle`] from the
//! player inputs it has, and every client runs tick `t` only with bundle
//! `t`. A client never waits for another client, only for the relay; an
//! input that reaches the relay late goes into a later bundle. Everyone
//! runs the same bundles in the same order, so the worlds stay equal; the
//! clients report digests and the relay compares them. A digest comes with
//! those of its parts, one for each component and host service: no world
//! goes back to a tick once the relay knows that it differed there, and one
//! that is catching up brings digests the others took long ago.
//!
//! Each client has one connection ([`quic`]) with one stream, which carries
//! every [`Packet`] of the game once, reliably and in order: the game is
//! right on the stream alone. A packet lost there takes a round trip to
//! make up, so bundles and inputs are also repeated in datagrams
//! ([`repeat`]): every 10 ms a client says which bundle it needs next and
//! repeats the inputs the relay has not reported ([`Packet::Repeats`]), and
//! the relay answers with the bundles from there, and which input it needs.
//!
//! * [`Packet::Hello`]: a client joins with its invite's token, its world's
//!   header (every client must build the same world) and the tick its world
//!   is at.
//! * [`Packet::Joined`]: the relay's answer, the player the token is for,
//!   the time between two ticks, and where the game and the player's inputs
//!   are. A join it refuses closes the connection with the reason.
//! * [`Packet::Input`]: a batch of commands, numbered from 0 for the relay
//!   to take them in order.
//! * [`Packet::Bundle`], [`Packet::Digest`], and [`Packet::End`]: the tick
//!   the game ends at, after its last bundle.
//! * [`Packet::Report`]: how a client does, every second, and
//!   [`Packet::Players`]: how everyone does ([`Status`]), from the relay to
//!   every client every second and whenever someone comes or goes. For the
//!   players to see: the sim never learns of it, no bundle or recording has
//!   it, and nothing waits for it.
//!
//! The relay closes the connections once it has every final digest, with
//! [`IN_SYNC`] or [`DESYNC`]. Whoever closes a connection says why, and stays
//! until the other has heard it ([`quic`]).
//!
//! **Coming back.** The relay keeps every bundle, and a player may join again
//! at any time with the same invite: it gets the bundles from its world's
//! tick on, and runs them as fast as it can. A client whose connection is
//! lost does so by itself with the world it has; one that was started again
//! begins at tick 0. The newest connection is the player's
//! ([`REPLACED`] closes the older one).
//!
//! **Rematch.** A player asks for another game with [`Packet::Rematch`]. The
//! relay knows nothing of who won: once every player is there and has asked,
//! it closes the connections with [`REMATCH`], and each client builds its
//! world again and joins anew with the same invite. Games are numbered
//! ([`Packet::Joined`]), and a client that comes back says which its world is
//! of: one that missed the change is sent away with [`REMATCH`] too.
//!
//! **Who is who.** An [`Invite`] names the relay's certificate by its hash,
//! so a client talks to that relay or to none, and holds one player's
//! secret token. The player is the connection's from then on: no packet
//! names one.
//!
//! `ae_net_client`'s `Session` is a client's side of all this, for a caller
//! with a world; it is a crate of its own, so that the relay builds without
//! the sim. [`playout`] says when a client that shows the game runs a tick.
//!
//! [`Emulator`] delays, jitters and drops outgoing UDP datagrams (seeded),
//! below QUIC, to test lockstep under bad networks on loopback.

pub mod playout;
pub mod quic;
pub mod repeat;
pub mod snapshot;
mod wire;

use ae_replay::{Checkpoint, Header};
use ae_sim_types::input::TickBundle;
use anyhow::{Context, Result, bail, ensure};
use repeat::Piece;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};
use std::io::ErrorKind;
use std::net::{SocketAddr, UdpSocket};
use std::time::{Duration, Instant};

/// Why the relay closes a connection: the game ended and every digest agreed,
pub const IN_SYNC: u32 = 0;
/// the game ended and digests disagreed,
pub const DESYNC: u32 = 1;
/// the peer may not join, or broke the protocol,
pub const REFUSED: u32 = 2;
/// or the player joined again on another connection.
pub const REPLACED: u32 = 3;
/// Why a client closes it: its player leaves the game.
pub const LEFT: u32 = 4;
/// Why the relay closes one: the players began another game, to join with a
/// new world.
pub const REMATCH: u32 = 5;
/// Why the relay closes one: this client's world differs from the game's,
/// which goes on, whatever made it differ. The client tells its player and
/// comes again with a new world; how it enters (a player's image, the
/// bundles from tick 0, or not at all) is the relay's choice.
pub const DIFFERS: u32 = 6;

/// One player's way into a game: printed by the relay, given to the client.
/// Whoever has it plays as that player.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Invite {
    /// SHA-256 of the relay's certificate.
    pub relay: [u8; 32],
    pub token: [u8; 16],
}

impl std::fmt::Display for Invite {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        self.relay
            .iter()
            .chain(&self.token)
            .try_for_each(|b| write!(f, "{b:02x}"))
    }
}

impl std::str::FromStr for Invite {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        ensure!(
            s.len() == 96 && s.bytes().all(|b| b.is_ascii_hexdigit()),
            "an invite is 96 hex digits"
        );
        let byte = |i: usize| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap();
        Ok(Self {
            relay: std::array::from_fn(byte),
            token: std::array::from_fn(|i| byte(32 + i)),
        })
    }
}

/// Commands a player gives for tick `bundle.tick`, the player's `seq`th batch.
#[derive(Clone, Debug, PartialEq)]
pub struct Input {
    pub seq: u64,
    pub bundle: TickBundle,
}

/// Who a connection is in the game.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Seat {
    Player(u32),
    /// Runs the world and sees all of it; gives no orders.
    Spectator(u32),
}

impl std::fmt::Display for Seat {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            Seat::Player(n) => write!(f, "player {n}"),
            Seat::Spectator(n) => write!(f, "spectator {n}"),
        }
    }
}

/// How a seat is connected, as the relay sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    /// Nobody has joined with its invite yet.
    Waiting,
    Connected,
    /// Connected, its world on the way to the game's present.
    CatchingUp,
    /// Connected, and nothing has come from it for over a second.
    Silent,
    /// The connection is gone; it may come back.
    Lost,
    Left,
    /// Sent away: its world differs from the players'. It may come back with
    /// the right one.
    Differs,
}

impl State {
    const ALL: [State; 7] = [
        State::Waiting,
        State::Connected,
        State::CatchingUp,
        State::Silent,
        State::Lost,
        State::Left,
        State::Differs,
    ];
}

impl std::fmt::Display for State {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(match self {
            State::Waiting => "not here yet",
            State::Connected => "connected",
            State::CatchingUp => "catching up",
            State::Silent => "not responding",
            State::Lost => "lost",
            State::Left => "gone",
            State::Differs => "sent away, its world differs",
        })
    }
}

/// How one seat does. The relay measures the state, `quiet` and `rtt`; the
/// rest is what its client last said of itself. Times are whole
/// milliseconds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Status {
    pub seat: Seat,
    pub state: State,
    /// Since the relay last heard from it.
    pub quiet: Duration,
    /// Its round trip to the relay.
    pub rtt: Duration,
    /// The part of the last second its sim thread was busy with ticks, in
    /// percent: at 100 it cannot keep the game's pace.
    pub load: u8,
    /// How far its world was behind the game's newest tick.
    pub behind: Duration,
    /// Its player asked for a rematch.
    pub rematch: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Packet {
    // On the stream, from a client:
    Hello {
        token: [u8; 16],
        header: Header,
        tick: u64,
        /// The game the world is of, once the relay said.
        game: Option<u32>,
        /// The client takes a world image from the relay (a player's, or
        /// the save the game resumes from), and a player gives its own.
        snapshot: bool,
    },
    SnapshotRequest(u64),
    SnapshotUnavailable(u64),
    SnapshotCancel(u64),
    SnapshotPending,
    /// The game began at this tick, from a save: its image follows, and no
    /// bundle before the tick exists.
    Resumed(u64),
    Snapshot(snapshot::Chunk),
    Input(Input),
    /// The player wants another game.
    Rematch,
    /// The client's world at a checkpoint.
    Digest(Checkpoint),
    /// The client's world is at `tick`, at the game's present or not, and
    /// [`Status::load`].
    Report {
        tick: u64,
        live: bool,
        load: u8,
    },
    // and from the relay:
    /// `next` is the tick of the next bundle to close, `input` the number of
    /// the next input needed from this player; `game` counts the rematches.
    Joined {
        seat: Seat,
        game: u32,
        period: Duration,
        next: u64,
        input: u64,
    },
    Bundle(TickBundle),
    End {
        tick: u64,
    },
    /// Every seat of the game, players first.
    Players(Vec<Status>),
    // In datagrams, from both: the next of the peer's items needed (a
    // bundle's tick, an input's number), and pieces of its own.
    Repeats {
        want: u64,
        pieces: Vec<Piece>,
    },
}

struct W(Vec<u8>);
impl W {
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u128(&mut self, v: u128) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn ms(&mut self, d: Duration) {
        self.u32(d.as_millis().min(u32::MAX as u128) as u32);
    }
    fn seat(&mut self, s: Seat) {
        let (kind, n) = match s {
            Seat::Player(n) => (0, n),
            Seat::Spectator(n) => (1, n),
        };
        self.u8(kind);
        self.u32(n);
    }
    fn str(&mut self, s: &str) {
        self.u32(s.len() as u32);
        self.0.extend_from_slice(s.as_bytes());
    }
}

struct R<'a>(&'a [u8], usize);
impl R<'_> {
    fn bundle(&mut self) -> Result<TickBundle> {
        let (b, used) = TickBundle::decode(&self.0[self.1..])?;
        self.1 += used;
        Ok(b)
    }
    fn take(&mut self, n: usize) -> Result<&[u8]> {
        let s = self.0.get(self.1..self.1 + n).context("packet truncated")?;
        self.1 += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn u128(&mut self) -> Result<u128> {
        Ok(u128::from_le_bytes(self.take(16)?.try_into().unwrap()))
    }
    fn ms(&mut self) -> Result<Duration> {
        Ok(Duration::from_millis(self.u32()? as u64))
    }
    fn seat(&mut self) -> Result<Seat> {
        Ok(match (self.u8()?, self.u32()?) {
            (0, n) => Seat::Player(n),
            (1, n) => Seat::Spectator(n),
            (k, _) => bail!("unknown seat kind {k}"),
        })
    }
    fn str(&mut self) -> Result<String> {
        let n = self.u32()? as usize;
        ensure!(n <= 4096, "a string of {n} bytes");
        Ok(String::from_utf8(self.take(n)?.to_vec())?)
    }
    /// A name the relay shows to others: short, and nothing but print.
    fn name(&mut self) -> Result<String> {
        let s = self.str()?;
        let print = |b: u8| b == b' ' || b.is_ascii_graphic();
        ensure!(s.len() <= 128 && s.bytes().all(print), "a name of {} bytes", s.len());
        Ok(s)
    }
    fn count(&mut self, max: usize) -> Result<usize> {
        let n = self.u32()? as usize;
        ensure!(n <= max, "{n} items (at most {max})");
        Ok(n)
    }
}

/// Parts a digest may have: a game's components and host services.
const MAX_PARTS: usize = 4096;

const HELLO: u8 = 1;
const INPUT: u8 = 2;
const DIGEST: u8 = 3;
const JOINED: u8 = 4;
const BUNDLE: u8 = 5;
const END: u8 = 6;
const REPEATS: u8 = 7;
const REPORT: u8 = 8;
const PLAYERS: u8 = 9;
const REMATCH_WANTED: u8 = 10;
const SNAPSHOT: u8 = 11;
const SNAPSHOT_PENDING: u8 = 12;
const SNAPSHOT_HELLO: u8 = 13;
const SNAPSHOT_REQUEST: u8 = 14;
const SNAPSHOT_UNAVAILABLE: u8 = 15;
const SNAPSHOT_CANCEL: u8 = 16;
const RESUMED: u8 = 17;

impl Packet {
    pub fn encode(&self) -> Vec<u8> {
        let mut w = W(Vec::new());
        match self {
            Packet::Hello {
                token,
                header,
                tick,
                game,
                snapshot,
            } => {
                w.u8(if *snapshot { SNAPSHOT_HELLO } else { HELLO });
                w.0.extend_from_slice(token);
                w.str(&header.engine);
                w.u128(header.module_hash);
                w.u128(header.schema_hash);
                w.u64(header.param);
                w.u32(header.config.len() as u32);
                for (k, v) in &header.config {
                    w.str(k);
                    w.str(v);
                }
                w.u64(header.checkpoint_every);
                w.u64(header.param2);
                w.u64(*tick);
                w.u8(game.is_some() as u8);
                w.u32(game.unwrap_or(0));
            }
            Packet::SnapshotRequest(id) => {
                w.u8(SNAPSHOT_REQUEST);
                w.u64(*id);
            }
            Packet::SnapshotUnavailable(id) => {
                w.u8(SNAPSHOT_UNAVAILABLE);
                w.u64(*id);
            }
            Packet::SnapshotCancel(id) => {
                w.u8(SNAPSHOT_CANCEL);
                w.u64(*id);
            }
            Packet::SnapshotPending => w.u8(SNAPSHOT_PENDING),
            Packet::Resumed(tick) => {
                w.u8(RESUMED);
                w.u64(*tick);
            }
            Packet::Snapshot(part) => {
                w.u8(SNAPSHOT);
                w.u64(part.request);
                w.u64(part.tick);
                w.u32(part.offset);
                w.u32(part.total);
                w.u32(part.bytes.len() as u32);
                w.0.extend_from_slice(&part.bytes);
            }
            Packet::Rematch => w.u8(REMATCH_WANTED),
            Packet::Input(i) => {
                w.u8(INPUT);
                w.u64(i.seq);
                i.bundle.encode(&mut w.0);
            }
            Packet::Digest(c) => {
                w.u8(DIGEST);
                w.u64(c.tick);
                w.u128(c.total);
                w.u32(c.parts.len() as u32);
                for (name, hash, rows) in &c.parts {
                    w.str(name);
                    w.u128(*hash);
                    w.u64(*rows);
                }
            }
            Packet::Report { tick, live, load } => {
                w.u8(REPORT);
                w.u64(*tick);
                w.u8(*live as u8);
                w.u8(*load);
            }
            Packet::Players(all) => {
                w.u8(PLAYERS);
                w.u32(all.len() as u32);
                for s in all {
                    w.seat(s.seat);
                    w.u8(s.state as u8);
                    w.ms(s.quiet);
                    w.ms(s.rtt);
                    w.u8(s.load);
                    w.ms(s.behind);
                    w.u8(s.rematch as u8);
                }
            }
            Packet::Joined {
                seat,
                game,
                period,
                next,
                input,
            } => {
                w.u8(JOINED);
                w.seat(*seat);
                w.u32(*game);
                w.u64(period.as_nanos() as u64);
                w.u64(*next);
                w.u64(*input);
            }
            Packet::Bundle(b) => {
                w.u8(BUNDLE);
                b.encode(&mut w.0);
            }
            Packet::End { tick } => {
                w.u8(END);
                w.u64(*tick);
            }
            Packet::Repeats { want, pieces } => {
                w.u8(REPEATS);
                w.u64(*want);
                w.u32(pieces.len() as u32);
                for p in pieces {
                    w.u64(p.item);
                    w.u32(p.part);
                    w.u32(p.parts);
                    w.u32(p.bytes.len() as u32);
                    w.0.extend_from_slice(&p.bytes);
                }
            }
        }
        w.0
    }

    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let mut r = R(bytes, 0);
        let p = match r.u8()? {
            kind @ (HELLO | SNAPSHOT_HELLO) => {
                let token = r.take(16)?.try_into().unwrap();
                let engine = r.str()?;
                let (module_hash, schema_hash, param) = (r.u128()?, r.u128()?, r.u64()?);
                let n = r.count(64)?;
                let mut config = BTreeMap::new();
                for _ in 0..n {
                    config.insert(r.str()?, r.str()?);
                }
                let checkpoint_every = r.u64()?;
                let param2 = r.u64()?;
                Packet::Hello {
                    token,
                    header: Header {
                        engine,
                        module_hash,
                        schema_hash,
                        param,
                        param2,
                        config,
                        checkpoint_every,
                    },
                    tick: r.u64()?,
                    game: match (r.u8()?, r.u32()?) {
                        (0, _) => None,
                        (_, game) => Some(game),
                    },
                    snapshot: kind == SNAPSHOT_HELLO,
                }
            }
            SNAPSHOT_REQUEST => Packet::SnapshotRequest(r.u64()?),
            SNAPSHOT_UNAVAILABLE => Packet::SnapshotUnavailable(r.u64()?),
            SNAPSHOT_CANCEL => Packet::SnapshotCancel(r.u64()?),
            SNAPSHOT_PENDING => Packet::SnapshotPending,
            RESUMED => Packet::Resumed(r.u64()?),
            SNAPSHOT => {
                let request = r.u64()?;
                let (tick, offset, total) = (r.u64()?, r.u32()?, r.u32()?);
                let len = r.u32()? as usize;
                ensure!(
                    len <= snapshot::CHUNK
                        && len > 0
                        && total as usize <= snapshot::LIMIT
                        && offset as usize + len <= total as usize,
                    "bad snapshot part"
                );
                Packet::Snapshot(snapshot::Chunk {
                    request,
                    tick,
                    offset,
                    total,
                    bytes: r.take(len)?.to_vec(),
                })
            }
            REMATCH_WANTED => Packet::Rematch,
            INPUT => Packet::Input(Input {
                seq: r.u64()?,
                bundle: r.bundle()?,
            }),
            DIGEST => Packet::Digest(Checkpoint {
                tick: r.u64()?,
                total: r.u128()?,
                parts: (0..r.count(MAX_PARTS)?)
                    .map(|_| Ok((r.name()?, r.u128()?, r.u64()?)))
                    .collect::<Result<_>>()?,
            }),
            REPORT => Packet::Report {
                tick: r.u64()?,
                live: r.u8()? != 0,
                load: r.u8()?.min(100),
            },
            PLAYERS => Packet::Players(
                (0..r.count(4096)?)
                    .map(|_| {
                        Ok(Status {
                            seat: r.seat()?,
                            state: *State::ALL.get(r.u8()? as usize).context("unknown state")?,
                            quiet: r.ms()?,
                            rtt: r.ms()?,
                            load: r.u8()?.min(100),
                            behind: r.ms()?,
                            rematch: r.u8()? != 0,
                        })
                    })
                    .collect::<Result<_>>()?,
            ),
            JOINED => Packet::Joined {
                seat: r.seat()?,
                game: r.u32()?,
                period: Duration::from_nanos(r.u64()?),
                next: r.u64()?,
                input: r.u64()?,
            },
            BUNDLE => Packet::Bundle(r.bundle()?),
            END => Packet::End { tick: r.u64()? },
            REPEATS => {
                let want = r.u64()?;
                let pieces = (0..r.count(4096)?)
                    .map(|_| {
                        let (item, part, parts) = (r.u64()?, r.u32()?, r.u32()?);
                        let n = r.count(65536)?;
                        Ok(Piece {
                            item,
                            part,
                            parts,
                            bytes: r.take(n)?.to_vec(),
                        })
                    })
                    .collect::<Result<_>>()?;
                Packet::Repeats { want, pieces }
            }
            k => bail!("unknown packet kind {k}"),
        };
        ensure!(r.1 == bytes.len(), "{} spare bytes after a packet", bytes.len() - r.1);
        Ok(p)
    }
}

/// splitmix64's mix. Without it a small seed's first number is close to 0,
/// and every link loses its first datagram.
fn scramble(seed: u64) -> u64 {
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A datagram on its way: when it leaves, the order sent, where to, its bytes.
type Delayed = (Instant, u64, SocketAddr, Vec<u8>);

/// A seeded bad network on the sending side: every datagram is delayed by
/// `latency` plus up to `jitter` (so they may arrive out of order), and
/// dropped with probability `loss`. With no jitter they leave in order. An
/// outage (`ae_net_client::Session::cut`) cuts both ways.
pub struct Emulator {
    pub latency: Duration,
    pub jitter: Duration,
    pub loss: f64,
    rng: u64,
    queue: BinaryHeap<Reverse<Delayed>>,
    outage: Option<(Instant, Instant)>,
    pub sent: u64,
    pub sent_bytes: u64,
    pub dropped: u64,
}

impl Emulator {
    pub fn new(latency_ms: u64, jitter_ms: u64, loss: f64, seed: u64) -> Self {
        Self {
            latency: Duration::from_millis(latency_ms),
            jitter: Duration::from_millis(jitter_ms),
            loss,
            rng: scramble(seed) | 1,
            queue: BinaryHeap::new(),
            outage: None,
            sent: 0,
            sent_bytes: 0,
            dropped: 0,
        }
    }

    /// Nothing passes, sent or received, from `after` now for `length`.
    pub fn cut_off(&mut self, after: Duration, length: Duration) {
        let from = wire::now() + after;
        self.outage = Some((from, from + length));
    }

    /// Whether the network is cut now.
    pub(crate) fn cut(&self) -> bool {
        self.outage.is_some_and(|(from, to)| (from..to).contains(&wire::now()))
    }

    /// Forget what is still on its way: it was a lost connection's.
    pub fn clear(&mut self) {
        self.queue.clear();
    }

    fn next(&mut self) -> f64 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        (self.rng >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Whether nothing waits to be sent.
    pub(crate) fn idle(&self) -> bool {
        self.queue.is_empty()
    }

    /// Queue a datagram (or drop it).
    pub fn send(&mut self, to: SocketAddr, bytes: Vec<u8>) {
        self.sent += 1;
        self.sent_bytes += bytes.len() as u64;
        if self.next() < self.loss || self.cut() {
            self.dropped += 1;
            return;
        }
        let delay = self.latency + self.jitter.mul_f64(self.next());
        self.queue.push(Reverse((wire::now() + delay, self.sent, to, bytes)));
    }

    /// Send what is due.
    pub fn flush(&mut self, socket: &UdpSocket) {
        let now = wire::now();
        while self.queue.peek().is_some_and(|Reverse((due, ..))| *due <= now) {
            let Reverse((_, _, to, bytes)) = self.queue.pop().unwrap();
            // A full buffer drops the datagram, like a real network.
            let _ = wire::send(socket, &bytes, to);
        }
    }
}

/// The longest one [`receive`] takes before its caller runs, sends and
/// comes back for the rest.
pub const RECEIVE_LIMIT: Duration = Duration::from_millis(5);

/// Hand `f` every datagram waiting on `socket` (non-blocking, or with a short
/// read timeout), until none is or [`RECEIVE_LIMIT`] has passed: steady
/// traffic may leave no gap.
///
/// On Windows a datagram sent to a closed port makes a later receive on the
/// same socket fail with `ConnectionReset`. It says nothing about the other
/// peers' datagrams behind it, so it is skipped.
pub fn receive(socket: &UdpSocket, buf: &mut [u8], mut f: impl FnMut(&[u8], SocketAddr)) {
    let started = wire::now();
    loop {
        match wire::receive(socket, buf) {
            Ok((n, from)) => f(&buf[..n], from),
            Err(e) if e.kind() == ErrorKind::ConnectionReset => {}
            Err(_) => return,
        }
        if wire::now() - started >= RECEIVE_LIMIT {
            return;
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use ae_sim_types::input::Command;

    fn bundle(tick: u64, bytes: usize) -> TickBundle {
        TickBundle {
            tick,
            commands: vec![Command {
                player: 2,
                stream: 4,
                bytes: vec![7; bytes],
            }],
        }
    }

    pub(crate) fn header() -> Header {
        Header {
            engine: "0.0.1".into(),
            module_hash: 5,
            schema_hash: 6,
            param: 7,
            param2: 8,
            config: [("map".to_string(), "water".to_string())].into(),
            checkpoint_every: 30,
        }
    }

    pub(crate) fn checkpoint(tick: u64) -> Checkpoint {
        Checkpoint {
            tick,
            total: 0xABC,
            parts: vec![("Position".into(), 1, 400), ("(host nav)".into(), 2, 0)],
        }
    }

    /// A part's name is shown on the relay's terminal and to other players.
    #[test]
    fn a_part_s_name_is_print() {
        for name in ["\x1b[2J", "a\nb", &"a".repeat(200)] {
            let mut c = checkpoint(30);
            c.parts[0].0 = name.into();
            assert!(Packet::decode(&Packet::Digest(c).encode()).is_err(), "{name:?}");
        }
    }

    #[test]
    fn packets_round_trip() {
        for p in [
            Packet::Hello {
                token: [9; 16],
                header: header(),
                tick: 4,
                game: None,
                snapshot: false,
            },
            Packet::Hello {
                token: [9; 16],
                header: header(),
                tick: 4,
                game: Some(2),
                snapshot: true,
            },
            Packet::Rematch,
            Packet::SnapshotRequest(11),
            Packet::SnapshotUnavailable(11),
            Packet::SnapshotCancel(11),
            Packet::SnapshotPending,
            Packet::Resumed(90),
            Packet::Snapshot(snapshot::Chunk {
                request: 11,
                tick: 30,
                offset: 0,
                total: 2,
                bytes: vec![1, 2],
            }),
            Packet::Input(Input {
                seq: 3,
                bundle: bundle(9, 3),
            }),
            Packet::Digest(checkpoint(30)),
            Packet::Report {
                tick: 31,
                live: true,
                load: 40,
            },
            Packet::Players(
                State::ALL
                    .iter()
                    .enumerate()
                    .map(|(i, &state)| Status {
                        seat: match i % 2 {
                            0 => Seat::Player(i as u32),
                            _ => Seat::Spectator(i as u32),
                        },
                        state,
                        quiet: Duration::from_millis(5),
                        rtt: Duration::from_millis(60),
                        load: 100,
                        behind: Duration::from_millis(1200),
                        rematch: i % 3 == 0,
                    })
                    .collect(),
            ),
            Packet::Joined {
                seat: Seat::Spectator(1),
                game: 3,
                period: Duration::from_nanos(33_333_333),
                next: 5,
                input: 6,
            },
            Packet::Bundle(bundle(8, 3)),
            Packet::End { tick: 300 },
            Packet::Repeats {
                want: 4,
                pieces: vec![Piece {
                    item: 9,
                    part: 1,
                    parts: 2,
                    bytes: vec![1, 2, 3],
                }],
            },
        ] {
            let bytes = p.encode();
            assert_eq!(Packet::decode(&bytes).unwrap(), p);
            assert!(Packet::decode(&bytes[..bytes.len() - 1]).is_err());
        }
    }

    #[test]
    fn invites_round_trip() {
        let invite = Invite {
            relay: std::array::from_fn(|i| i as u8),
            token: [0xAB; 16],
        };
        assert_eq!(invite.to_string().parse::<Invite>().unwrap(), invite);
        assert!("12".parse::<Invite>().is_err());
    }

    fn socket() -> UdpSocket {
        let s = UdpSocket::bind("127.0.0.1:0").unwrap();
        s.set_read_timeout(Some(Duration::from_millis(1))).unwrap();
        s
    }

    /// Every pass sends to two peers that are gone, as the relay did; on
    /// Windows each send leaves a reset ahead of the live peer's datagram.
    #[test]
    fn closed_peers_do_not_hide_a_live_one() {
        let (relay, live) = (socket(), socket());
        let gone = [socket(), socket()].map(|s| s.local_addr().unwrap());
        let mut buf = [0u8; 64];
        let mut got = 0;
        for _ in 0..50 {
            for to in gone {
                let _ = relay.send_to(&[0], to);
            }
            live.send_to(&[7], relay.local_addr().unwrap()).unwrap();
            receive(&relay, &mut buf, |b, _| got += (b == [7]) as u32);
        }
        for _ in 0..50 {
            receive(&relay, &mut buf, |b, _| got += (b == [7]) as u32);
        }
        assert_eq!(got, 50);
    }

    /// Datagrams always waiting do not keep the caller receiving.
    #[test]
    fn steady_traffic_does_not_hold_a_receiver() {
        let (a, b) = (socket(), socket());
        let to = a.local_addr().unwrap();
        b.send_to(&[1], to).unwrap();
        let mut buf = [0u8; 64];
        let mut got = 0u64;
        let started = Instant::now();
        receive(&a, &mut buf, |_, _| {
            got += 1;
            // Give up after 10 s, so a failure is not a hang.
            if started.elapsed() < Duration::from_secs(10) {
                b.send_to(&[1], to).unwrap();
            }
        });
        assert!(got > 0 && started.elapsed() < Duration::from_secs(5), "{got} received");
    }

    #[test]
    fn the_emulator_drops_about_its_loss_rate() {
        let mut e = Emulator::new(0, 0, 0.1, 42);
        let to: SocketAddr = "127.0.0.1:9".parse().unwrap();
        for _ in 0..10_000 {
            e.send(to, vec![0]);
        }
        assert!((800..1200).contains(&e.dropped), "{} dropped", e.dropped);
    }

    /// The first datagram too, whatever the seed.
    #[test]
    fn the_emulator_drops_first_datagrams_at_its_loss_rate() {
        let to: SocketAddr = "127.0.0.1:9".parse().unwrap();
        let first = |seed| {
            let mut e = Emulator::new(0, 0, 0.1, seed);
            e.send(to, vec![0]);
            e.dropped
        };
        let dropped: u64 = (0..10_000).map(first).sum();
        assert!((800..1200).contains(&dropped), "{dropped} dropped");
    }
}
