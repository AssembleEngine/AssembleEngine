//! A client's side of a game: the connection, the bundles that wait for
//! their tick, the orders and the digests. The world is the caller's: it
//! runs [`Session::take`]'s bundles, and nothing else, as its ticks.
//!
//! A pass of the caller's loop is [`Session::poll`], then any ticks, orders
//! and digests, then [`Session::flush`]. Connect once the world is built:
//! the relay starts the game when every player is connected.

use crate::playout::Playout;
use crate::quic::{Event, Id, Link};
use crate::repeat::{Inbox, Outbox, REPEAT_EVERY, encoded};
use crate::{Emulator, IN_SYNC, Input, Invite, Packet};
use ae_replay::Header;
use ae_sim::input::{Command, TickBundle};
use anyhow::{Result, bail};
use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::time::{Duration, Instant};

/// Ticks between two digests, unless a game says otherwise: the players of
/// one must agree on it.
pub const CHECKPOINT_EVERY: u64 = 30;

/// How a game ended for this client: the code it was closed with
/// ([`IN_SYNC`], [`crate::DESYNC`], [`crate::REFUSED`]; none if the
/// connection was lost), and why.
#[derive(Clone, Debug)]
pub struct Closed {
    pub code: Option<u32>,
    pub reason: String,
}

pub struct Session {
    link: Link,
    id: Id,
    token: [u8; 16],
    header: Header,
    player: Option<u32>,
    playout: Option<Playout>,
    /// The next tick to run, and the bundles from there.
    tick: u64,
    bundles: BTreeMap<u64, TickBundle>,
    inbox: Inbox,
    outbox: Outbox,
    next_input: u64,
    last_intended: u64,
    last_repeat: Instant,
    /// The tick the game ends at, and the last one a digest went out for.
    end: Option<u64>,
    reported: u64,
    closed: Option<Closed>,
}

impl Session {
    /// Join the relay's game as the invite's player, with a world that
    /// `header` describes.
    pub fn connect(relay: SocketAddr, invite: Invite, header: Header, net: Emulator) -> Result<Self> {
        let (link, id) = Link::client(relay, invite.relay, net)?;
        Ok(Self {
            link,
            id,
            token: invite.token,
            header,
            player: None,
            playout: None,
            tick: 0,
            bundles: BTreeMap::new(),
            inbox: Inbox::default(),
            outbox: Outbox::default(),
            next_input: 0,
            last_intended: 0,
            last_repeat: Instant::now(),
            end: None,
            reported: 0,
            closed: None,
        })
    }

    /// Take what arrived.
    pub fn poll(&mut self) -> Result<()> {
        for (_, event) in self.link.poll() {
            match event {
                Event::Connected => {
                    let hello = Packet::Hello {
                        token: self.token,
                        header: self.header.clone(),
                    };
                    self.link.send(self.id, &hello)?;
                }
                Event::Packet(Packet::Joined { player, period }) => {
                    self.player = Some(player);
                    self.playout = Some(Playout::new(period));
                }
                Event::Packet(Packet::Bundle(b)) => self.keep(b),
                Event::Packet(Packet::Repeats { want, pieces }) => {
                    for piece in pieces {
                        if let Some((_, b)) = self.inbox.take(piece, self.tick)? {
                            self.keep(b);
                        }
                    }
                    self.outbox.reported(want);
                }
                Event::Packet(Packet::End { tick }) => self.end = Some(tick),
                Event::Packet(other) => bail!("the relay sent a client's packet: {other:?}"),
                Event::Closed { code, reason } => self.closed = Some(Closed { code, reason }),
            }
        }
        Ok(())
    }

    /// Keep a bundle for a tick not run yet (a repeat may come after it).
    fn keep(&mut self, b: TickBundle) {
        if b.tick >= self.tick && !self.bundles.contains_key(&b.tick) {
            if let Some(p) = &mut self.playout {
                p.arrived(b.tick, Instant::now());
            }
            self.bundles.insert(b.tick, b);
        }
    }

    /// Who this client plays, once the relay says.
    pub fn player(&self) -> Option<u32> {
        self.player
    }

    /// How it ended, once it has: no more ticks come.
    pub fn closed(&self) -> Option<&Closed> {
        self.closed.as_ref()
    }

    /// Whether the next tick's bundle is here.
    pub fn ready(&self) -> bool {
        self.player.is_some() && self.bundles.contains_key(&self.tick)
    }

    /// Whether it is here and its time to be shown has come (a client that
    /// shows nothing runs it as soon as it is [`Session::ready`]).
    pub fn due(&self) -> bool {
        self.ready()
            && self
                .playout
                .as_ref()
                .and_then(|p| p.due(self.tick))
                .is_none_or(|due| due <= Instant::now())
    }

    /// The next tick's bundle, to run now, and the time until the tick after
    /// it is due.
    pub fn take(&mut self) -> Option<(TickBundle, Duration)> {
        self.player?;
        let bundle = self.bundles.remove(&self.tick)?;
        self.tick += 1;
        let period = self.playout.as_mut().map_or(Duration::ZERO, Playout::ran);
        Some((bundle, period))
    }

    /// Send the player's orders, for the first tick they can reach the relay
    /// in time for (a tick it has closed by then counts as its next). They
    /// take effect when they come back in a bundle, after the orders sent
    /// before them.
    pub fn order(&mut self, commands: Vec<Command>) -> Result<()> {
        if commands.is_empty() {
            return Ok(());
        }
        let now = Instant::now();
        let rtt = self.rtt();
        let reaches = self.playout.as_ref().map_or(0, |p| p.reaches(now, rtt));
        self.last_intended = self.last_intended.max(reaches).max(self.tick);
        let input = Input {
            seq: self.next_input,
            bundle: TickBundle {
                tick: self.last_intended,
                commands,
            },
        };
        self.next_input += 1;
        self.outbox.sent(input.seq, encoded(&input.bundle), now);
        self.link.send(self.id, &Packet::Input(input))
    }

    /// Whether the world, every tick taken so far run, is at a checkpoint
    /// not reported yet. The last tick is one; the end may be known only
    /// after it.
    pub fn wants_digest(&self) -> bool {
        self.tick > self.reported
            && (self.tick.is_multiple_of(self.header.checkpoint_every.max(1)) || self.end == Some(self.tick))
    }

    pub fn report(&mut self, digest: u128) -> Result<()> {
        self.reported = self.tick;
        self.link.send(
            self.id,
            &Packet::Digest {
                tick: self.tick,
                digest,
            },
        )
    }

    /// Send what is due.
    pub fn flush(&mut self) {
        if self.player.is_some() && self.last_repeat.elapsed() >= REPEAT_EVERY {
            self.last_repeat = Instant::now();
            let want = (self.tick..).find(|t| !self.bundles.contains_key(t)).unwrap();
            let outbox = &mut self.outbox;
            self.link.repeat(self.id, |room| outbox.packets(want, room, true));
        }
        self.link.flush();
    }

    /// Tell the relay this player goes, and give it the time to hear it.
    pub fn leave(&mut self) {
        self.link.close(self.id, IN_SYNC, "left the game");
        let started = Instant::now();
        while started.elapsed() < Duration::from_millis(150) {
            self.link.flush();
            std::thread::sleep(Duration::from_millis(2));
            self.link.poll();
        }
    }

    /// Bundles waiting.
    pub fn queued(&self) -> usize {
        self.bundles.len()
    }

    pub fn rtt(&self) -> Duration {
        self.link.rtt(self.id)
    }

    /// How long bundles are held to come evenly ([`Playout::held`]).
    pub fn held(&self) -> Duration {
        self.playout.as_ref().map_or(Duration::ZERO, Playout::held)
    }

    /// What was sent.
    pub fn net(&self) -> &Emulator {
        &self.link.net
    }
}
