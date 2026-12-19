//! A client's side of a game: the connection, the bundles that wait for
//! their tick, the orders and the digests. The world is the caller's: it
//! runs [`Session::take`]'s bundles, and nothing else, as its ticks.
//!
//! A pass of the caller's loop is [`Session::poll`], then any ticks, orders
//! and digests, then [`Session::flush`]. Connect once the world is built:
//! the relay starts the game when every player is connected.
//!
//! A lost connection is made again here, with the world as it is: the
//! relay sends the bundles missed, and the inputs and digests it lacks go
//! out again. Until the world has caught up ([`Session::live`]) the caller
//! gives no orders: they would be for a game long past.

use crate::playout::Playout;
use crate::quic::{Event, Id, Link};
use crate::repeat::{Inbox, Outbox, REPEAT_EVERY, encoded};
use crate::snapshot::{Audit, Donor, Image, Incoming};
use crate::{Emulator, Input, Invite, LEFT, Packet, Seat, State, Status};
use ae_replay::{Checkpoint, Header};
use ae_sim::input::{Command, TickBundle};
use ae_sim::runtime::Digest;
use anyhow::{Context, Result, bail};
use std::collections::{BTreeMap, VecDeque};
use std::net::SocketAddr;
use std::time::{Duration, Instant};

/// Ticks between two digests, unless a game says otherwise: the players of
/// one must agree on it.
pub const CHECKPOINT_EVERY: u64 = 30;

/// A game's bundles come 30 times a second: this long without one and the
/// connection is made anew, as is one that takes this long to make.
const SILENCE: Duration = Duration::from_secs(3);

/// A lost relay is tried for this long.
pub const GIVE_UP: Duration = Duration::from_secs(60);

/// A world this many ticks behind the newest bundle has caught up.
const CAUGHT_UP: u64 = 5;

/// Digests this many ticks old have reached the relay, or the connection
/// was found lost.
const DIGESTS_KEPT: u64 = 1800;

/// Time between two reports of how this client does.
const REPORT_EVERY: Duration = Duration::from_secs(1);

/// A world whose next bundle has been due for this long runs late: a join's
/// replay waits until it does not.
const LATE: Duration = Duration::from_millis(50);

/// An image's chunks come many a second: this long after the last one the
/// transfer has stalled, and the command log runs again.
const CHUNK_STALL: Duration = Duration::from_secs(1);

/// After the game's last tick a join's replay gets this long to catch up:
/// one a few ticks short still replaces the image's world. Past it the game
/// ends on the image's world, as every checkpoint since the join was
/// reported; everyone's end waits for this client's last digest, so the
/// time is short.
const REPLAY_GRACE: Duration = Duration::from_secs(1);

/// How a game ended for this client: the code it was closed with
/// ([`crate::IN_SYNC`], [`crate::DESYNC`], [`crate::REFUSED`],
/// [`crate::REPLACED`], [`crate::REMATCH`]; none if the connection was lost), and why.
#[derive(Clone, Debug)]
pub struct Closed {
    pub code: Option<u32>,
    pub reason: String,
}

pub struct Session {
    snapshots: bool,
    donor: Donor,
    pending: Option<Instant>,
    /// The game begins at this tick, from the relay's image: no bundle
    /// before it exists.
    resumed: Option<u64>,
    audit: Option<Audit>,
    /// Ticks a second the join's replay runs at most (tests).
    replay_hz: Option<f64>,
    /// Since when the game is over and the replay still runs.
    over: Option<Instant>,
    /// The game ended on a player's image: the replay was dropped.
    unreplaced: bool,
    /// When this client connected, when the image's first chunk came, and
    /// how long the whole image took: from being promised, and from its
    /// first chunk.
    began: Instant,
    first_chunk: Option<Instant>,
    /// When the image's last chunk so far came.
    last_chunk: Option<Instant>,
    arrival: Option<(Duration, Duration)>,
    incoming: Incoming,
    offered: Option<Image>,
    link: Link,
    id: Id,
    relay: SocketAddr,
    invite: Invite,
    header: Header,
    seat: Option<Seat>,
    /// The game the world is of, once the relay said.
    game: Option<u32>,
    /// The player asked for a rematch.
    rematch: bool,
    /// The relay has answered on this connection.
    joined: bool,
    /// When something last came, and since when no connection does.
    heard: Instant,
    lost: Option<Instant>,
    rejoined: u32,
    /// Ticks before this one were closed before this connection: they run
    /// at once, and only later ones tell the time.
    live_from: u64,
    caught_up: bool,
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
    /// See [`Session::cut`].
    cut: Option<(Duration, Duration)>,
    end: Option<u64>,
    reported: u64,
    digests: VecDeque<Checkpoint>,
    /// Everyone as the relay last said, and whether the caller has it.
    statuses: Vec<Status>,
    told: bool,
    /// Since when a tick taken is running, the time ticks ran since the last
    /// report, when that was, and whether the world was live in it.
    running: Option<Instant>,
    busy: Duration,
    last_report: Option<(Instant, bool)>,
    closed: Option<Closed>,
}

impl Session {
    /// Join the relay's game as the invite's player, with a world that
    /// `header` describes.
    pub fn connect(relay: SocketAddr, invite: Invite, header: Header, net: Emulator) -> Result<Self> {
        let (link, id) = Link::client(relay, invite.relay, net)?;
        Ok(Self {
            snapshots: false,
            donor: Donor::default(),
            pending: None,
            resumed: None,
            audit: None,
            replay_hz: None,
            over: None,
            unreplaced: false,
            began: Instant::now(),
            first_chunk: None,
            last_chunk: None,
            arrival: None,
            incoming: Incoming::default(),
            offered: None,
            link,
            id,
            relay,
            invite,
            header,
            seat: None,
            game: None,
            rematch: false,
            joined: false,
            heard: Instant::now(),
            lost: None,
            rejoined: 0,
            live_from: 0,
            caught_up: true,
            playout: None,
            tick: 0,
            bundles: BTreeMap::new(),
            inbox: Inbox::default(),
            outbox: Outbox::default(),
            next_input: 0,
            last_intended: 0,
            last_repeat: Instant::now(),
            cut: None,
            end: None,
            reported: 0,
            digests: VecDeque::new(),
            statuses: Vec::new(),
            told: true,
            running: None,
            busy: Duration::ZERO,
            last_report: None,
            closed: None,
        })
    }

    /// Cut the network both ways, `after` the game's first bundle and for
    /// `length` (tests).
    pub fn cut(&mut self, after: Duration, length: Duration) {
        self.cut = Some((after, length));
    }

    /// Take what arrived, and see to the connection.
    pub fn poll(&mut self) -> Result<()> {
        for (_, event) in self.link.poll() {
            if let Event::Packet(_) = event {
                self.heard = Instant::now();
            }
            match event {
                Event::Connected => {
                    let hello = Packet::Hello {
                        token: self.invite.token,
                        header: self.header.clone(),
                        tick: self.tick,
                        game: self.game,
                        snapshot: self.snapshots,
                    };
                    self.link.send(self.id, &hello)?;
                }
                Event::Packet(Packet::Joined {
                    seat,
                    game,
                    period,
                    next,
                    input,
                }) => {
                    self.seat = Some(seat);
                    self.game = Some(game);
                    self.playout = Some(Playout::new(period));
                    self.live_from = next;
                    self.caught_up = next <= self.tick;
                    self.join(input)?;
                }
                Event::Packet(Packet::SnapshotRequest(request))
                    if self.snapshots && matches!(self.seat, Some(Seat::Player(_))) =>
                {
                    // A world that is itself a player's image, not yet
                    // replaced by this client's replay, is not handed on.
                    let reply = match self.audit {
                        Some(_) => Some(Packet::SnapshotUnavailable(request)),
                        None => self.donor.request(request),
                    };
                    if let Some(reply) = reply {
                        self.link.send(self.id, &reply)?;
                    }
                }
                Event::Packet(Packet::SnapshotCancel(request)) => {
                    self.donor.cancel(request);
                }
                Event::Packet(Packet::SnapshotPending) if self.snapshots && self.tick == 0 => {
                    self.pending = Some(Instant::now())
                }
                Event::Packet(Packet::Resumed(tick)) => {
                    if !self.snapshots {
                        bail!("the game resumes from a save at tick {tick}: join it with --trust-images");
                    }
                    if self.tick < tick {
                        self.resumed = Some(tick);
                        self.pending = Some(Instant::now());
                        self.incoming = Incoming::default();
                    }
                }
                Event::Packet(Packet::SnapshotUnavailable(_)) => self.pending = None,
                Event::Packet(Packet::Snapshot(chunk)) if self.pending.is_some() => {
                    if chunk.offset == 0 {
                        self.first_chunk = Some(Instant::now());
                    }
                    self.last_chunk = Some(Instant::now());
                    match self.incoming.push(chunk) {
                        Ok(Some(image)) => {
                            let since = |t: Option<Instant>| t.map_or(Duration::ZERO, |t| t.elapsed());
                            self.arrival = Some((since(self.pending), since(self.first_chunk)));
                            self.offered = Some(image)
                        }
                        Ok(None) => (),
                        Err(e) if self.resumed.is_some() => bail!("the save the game resumes from: {e:#}"),
                        Err(_) => {
                            self.incoming = Incoming::default();
                            self.pending = None;
                        }
                    }
                }
                Event::Packet(Packet::Snapshot(_)) if self.snapshots => (),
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
                Event::Packet(Packet::Players(all)) => {
                    self.statuses = all;
                    self.told = false;
                }
                Event::Packet(other) => bail!("the relay sent a client's packet: {other:?}"),
                // The relay ended it, or the game cannot go on.
                Event::Closed { code, reason } if code.is_some() || self.seat.is_none() => {
                    self.closed = Some(Closed { code, reason });
                }
                Event::Closed { .. } => self.lost = self.lost.or(Some(self.heard)),
            }
        }
        if self.closed.is_some() {
            return Ok(());
        }
        // Before the first bundle and after the last the relay has nothing
        // to say.
        let begun = self.tick > 0 || self.live_from > 0 || !self.bundles.is_empty();
        let over = self.end.is_some_and(|end| self.tick >= end);
        // A world far behind has bundles to run long after the last came.
        let silent = self.heard.elapsed() > SILENCE && !self.ready();
        let lost = match self.joined {
            true => self.lost.is_some() || begun && !over && silent,
            false => self.lost.is_some() && silent,
        };
        if lost {
            self.reconnect()?;
        }
        Ok(())
    }

    /// Give up the connection and make another, from a new port: the old
    /// address may be gone too.
    fn reconnect(&mut self) -> Result<()> {
        let since = *self.lost.get_or_insert(self.heard);
        if since.elapsed() > GIVE_UP {
            self.closed = Some(Closed {
                code: None,
                reason: format!("no connection for {} s", since.elapsed().as_secs()),
            });
            return Ok(());
        }
        let mut net = std::mem::replace(&mut self.link.net, Emulator::new(0, 0, 0.0, 0));
        net.clear();
        (self.link, self.id) = Link::client(self.relay, self.invite.relay, net)?;
        self.donor = Donor::default();
        self.pending = None;
        self.resumed = None;
        self.last_chunk = None;
        self.incoming = Incoming::default();
        self.offered = None;
        self.joined = false;
        self.told = false;
        self.last_report = None;
        self.busy = Duration::ZERO;
        self.heard = Instant::now();
        self.inbox = Inbox::default();
        Ok(())
    }

    /// The relay took this connection, and needs the inputs from `input` on.
    fn join(&mut self, input: u64) -> Result<()> {
        self.joined = true;
        self.rejoined += self.lost.take().is_some() as u32;
        // A client started again goes on from where its player was.
        self.next_input = self.next_input.max(input);
        self.outbox.reported(input);
        for (seq, bytes) in self.outbox.unreported(input) {
            let (bundle, _) = TickBundle::decode(&bytes)?;
            self.link.send(self.id, &Packet::Input(Input { seq, bundle }))?;
        }
        // The last ones may not have arrived; the relay has seen the others.
        for digest in &self.digests {
            self.link.send(self.id, &Packet::Digest(digest.clone()))?;
        }
        // It forgets that with the connection.
        if self.rematch {
            self.link.send(self.id, &Packet::Rematch)?;
        }
        Ok(())
    }

    /// Ask for another game. It begins once every player has: this session
    /// is then closed with [`crate::REMATCH`], and a new one joins it with a
    /// new world and the same invite. A spectator has no say.
    pub fn rematch(&mut self) -> Result<()> {
        if self.rematch || !matches!(self.seat, Some(Seat::Player(_))) {
            return Ok(());
        }
        self.rematch = true;
        if self.joined {
            self.link.send(self.id, &Packet::Rematch)?;
        }
        Ok(())
    }

    /// Keep a bundle for a tick not run yet (a repeat may come after it).
    fn keep(&mut self, b: TickBundle) {
        if b.tick >= self.tick && !self.bundles.contains_key(&b.tick) {
            if let Some(p) = self
                .playout
                .as_mut()
                .filter(|_| self.joined && b.tick >= self.live_from)
            {
                p.arrived(b.tick, Instant::now());
            }
            if let Some((after, length)) = self.cut.take() {
                self.link.net.cut_off(after, length);
            }
            self.bundles.insert(b.tick, b);
        }
    }

    /// Who this client plays, once the relay says.
    pub fn seat(&self) -> Option<Seat> {
        self.seat
    }

    /// How everyone in the game does, this client included, if there is
    /// news: about every second, and when someone comes or goes. While this
    /// client has no connection it is [`State::Lost`] in it, and the others
    /// are as they were last known.
    pub fn statuses(&mut self) -> Option<Vec<Status>> {
        if std::mem::replace(&mut self.told, true) {
            return None;
        }
        let mut all = self.statuses.clone();
        if let (false, Some(since)) = (self.joined, self.lost)
            && let Some(me) = all.iter_mut().find(|s| Some(s.seat) == self.seat)
        {
            me.state = State::Lost;
            me.quiet = since.elapsed();
        }
        Some(all)
    }

    /// Whether the connection is there.
    pub fn connected(&self) -> bool {
        self.joined
    }

    /// Whether the world is at the game's present: only then are orders
    /// given, and ticks shown at their own pace.
    pub fn live(&self) -> bool {
        self.joined && self.caught_up
    }

    /// Ticks between the world and the newest bundle.
    pub fn behind(&self) -> u64 {
        let newest = self.bundles.last_key_value().map_or(0, |(t, _)| t + 1);
        newest.max(self.live_from).saturating_sub(self.tick)
    }

    /// How often a lost connection was made again.
    pub fn rejoined(&self) -> u32 {
        self.rejoined
    }

    /// How it ended, once it has: no more ticks come.
    pub fn closed(&self) -> Option<&Closed> {
        self.closed.as_ref()
    }

    /// Whether the next tick's bundle is here.
    pub fn ready(&self) -> bool {
        // A slow donor must not block catch-up. After a short head start
        // race the local command log against the outstanding transfer, but
        // not while the image arrives: a tick of a large world keeps the
        // caller from the connection for long enough to stall the stream
        // (30 s for 16 MB, measured, against 1.5 s with the ticks held).
        let racing = |since: Instant| {
            since.elapsed() >= Duration::from_secs(2) && self.last_chunk.is_none_or(|t| t.elapsed() >= CHUNK_STALL)
        };
        self.pending.is_none_or(racing) && self.seat.is_some() && self.bundles.contains_key(&self.tick)
    }

    /// Whether it is here and its time to be shown has come (a client that
    /// shows nothing runs it as soon as it is [`Session::ready`]).
    pub fn due(&self) -> bool {
        self.ready()
            && (!self.caught_up
                || self
                    .playout
                    .as_ref()
                    .and_then(|p| p.due(self.tick))
                    .is_none_or(|due| due <= Instant::now()))
    }

    /// The next tick's bundle, to run now, and the time until the tick after
    /// it is due. What the caller does from here to its [`Session::flush`]
    /// is this client's load.
    pub fn take(&mut self) -> Option<(TickBundle, Duration)> {
        if !self.ready() {
            return None;
        }
        let bundle = self.bundles.remove(&self.tick)?;
        if let Some(audit) = &self.audit {
            audit.push(bundle.clone());
        }
        self.running = Some(Instant::now());
        self.tick += 1;
        let playout = self.playout.as_mut().filter(|_| bundle.tick >= self.live_from);
        let period = playout.map_or(Duration::ZERO, Playout::ran);
        if !self.caught_up && self.joined && self.tick >= self.live_from && self.behind() <= CAUGHT_UP {
            self.caught_up = true;
            if self.audit.is_some() {
                eprintln!(
                    "snapshot reached live play at tick {} during command replay, {:.1} s after connecting",
                    self.tick,
                    self.began.elapsed().as_secs_f64()
                );
            }
        }
        Some((bundle, period))
    }

    /// Send the player's orders, for the first tick they can reach the relay
    /// in time for (a tick it has closed by then counts as its next). They
    /// take effect when they come back in a bundle, after the orders sent
    /// before them. One the relay has not got when the connection is lost
    /// goes to it on the next. A spectator has none to give.
    pub fn order(&mut self, commands: Vec<Command>) -> Result<()> {
        if commands.is_empty() || matches!(self.seat, Some(Seat::Spectator(_))) {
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
        if self.joined {
            self.link.send(self.id, &Packet::Input(input))?;
        }
        Ok(())
    }

    /// Whether the world, every tick taken so far run, is at a checkpoint
    /// not reported yet. The last tick is one; the end may be known only
    /// after it.
    pub fn wants_digest(&self) -> bool {
        !(self.end == Some(self.tick) && self.audit.is_some())
            && self.tick > self.reported
            && (self.tick.is_multiple_of(self.header.checkpoint_every.max(1)) || self.end == Some(self.tick))
    }

    pub fn report(&mut self, digest: &Digest) -> Result<()> {
        let tick = self.tick;
        self.reported = tick;
        let digest = Checkpoint::of(tick, digest);
        self.digests.push_back(digest.clone());
        while self.digests.front().is_some_and(|d| d.tick + DIGESTS_KEPT < tick) {
            self.digests.pop_front();
        }
        if self.joined {
            self.link.send(self.id, &Packet::Digest(digest))?;
        }
        Ok(())
    }

    /// Tell the relay how this client does.
    fn tell(&mut self) -> Result<()> {
        self.busy += self.running.take().map_or(Duration::ZERO, |t| t.elapsed());
        let live = self.live();
        let passed = match self.last_report {
            Some((at, was)) if at.elapsed() < REPORT_EVERY && was == live => return Ok(()),
            Some((at, _)) => at.elapsed(),
            None => REPORT_EVERY,
        };
        if !self.joined {
            return Ok(());
        }
        let part = self.busy.as_secs_f64() / passed.as_secs_f64().max(1e-3);
        self.busy = Duration::ZERO;
        self.last_report = Some((Instant::now(), live));
        let report = Packet::Report {
            tick: self.tick,
            live,
            load: (part * 100.0).round().min(100.0) as u8,
        };
        self.link.send(self.id, &report)
    }

    /// Send what is due.
    pub fn flush(&mut self) -> Result<()> {
        self.tell()?;
        if self.joined
            && self.link.backlog(self.id) < crate::snapshot::CHUNK
            && let Some(packet) = self.donor.poll()
        {
            self.link.send(self.id, &packet)?;
        }
        if self.joined && self.last_repeat.elapsed() >= REPEAT_EVERY {
            self.last_repeat = Instant::now();
            let want = (self.tick..).find(|t| !self.bundles.contains_key(t)).unwrap();
            let outbox = &mut self.outbox;
            self.link.repeat(self.id, |room| outbox.packets(want, room, true));
        }
        self.link.flush();
        Ok(())
    }

    /// Tell the relay this player goes, and give it the time to hear it.
    pub fn leave(&mut self) {
        self.link.close(self.id, LEFT, "left the game");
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

impl Session {
    /// Opt in before polling: run a world image the relay hands over (a
    /// player's, or the save the game resumes from), and give this player's
    /// to those who join. Only in a lobby whose players and relay are
    /// trusted.
    pub fn trust_images(&mut self) {
        self.snapshots = true;
    }

    /// Whether the world is a player's image that this client's own replay
    /// of the bundles has not replaced: the replay still runs, or the game
    /// ended before it caught up.
    pub fn unchecked(&self) -> bool {
        self.audit.is_some() || self.unreplaced
    }

    /// Hold a join's replay to `hz` ticks a second (tests: a replay that
    /// cannot catch up before the game ends).
    pub fn limit_replay(&mut self, hz: f64) {
        self.replay_hz = Some(hz);
    }

    /// Called after polling, before taking a bundle. Return true when the
    /// client must discard its old render view and stream the new one.
    pub fn accept_snapshot(
        &mut self,
        rt: &mut ae_sim::runtime::Runtime,
        w: &mut ae_sim::runtime::World,
    ) -> Result<bool> {
        if let Some(audit) = self.audit.take_if(|a| a.ready(self.tick)) {
            let (t0, held) = (Instant::now(), audit.held());
            rt.adopt_replay(w, audit.finish()?)?;
            eprintln!(
                "adopted local command replay at tick {} (the swap took {:.1} ms on the sim thread, {:.1} s after connecting; the replay waited {held:.1} s for the game's world)",
                w.tick,
                t0.elapsed().as_secs_f64() * 1e3,
                self.began.elapsed().as_secs_f64()
            );
            return Ok(true);
        }
        // The game's world comes first: the replay runs on what it leaves.
        if let Some(audit) = &self.audit {
            let late = (self.bundles.contains_key(&self.tick))
                .then(|| self.playout.as_ref().and_then(|p| p.due(self.tick)))
                .flatten()
                .is_some_and(|due| due.elapsed() > LATE);
            audit.hold(!self.caught_up || late);
        }
        // The game is over and the replay is not: it has a while, then the
        // game ends as it was played, on the image's world.
        if self.end == Some(self.tick)
            && self.over.get_or_insert_with(Instant::now).elapsed() >= REPLAY_GRACE
            && let Some(audit) = self.audit.take()
        {
            eprintln!(
                "the game ended at tick {} on the snapshot's world: the local command replay was at tick {} and had waited {:.1} s for the game's world",
                self.tick,
                audit.progress(),
                audit.held()
            );
            audit.cancel();
            self.unreplaced = true;
        }
        if self.pending.is_some() && self.live() {
            self.pending = None;
            self.offered = None;
            self.incoming = Incoming::default();
            self.link.send(self.id, &Packet::SnapshotCancel(0))?;
        }
        let Some(image) = self.offered.take() else {
            return Ok(false);
        };
        self.pending = None;
        self.last_chunk = None;
        let (waited, transfer) = self.arrival.take().unwrap_or_default();
        let times = |restore: Duration| {
            format!(
                "{} bytes, {:.0} ms after it was promised, {:.0} ms from its first chunk, restored in {:.0} ms, {:.1} s after connecting",
                image.bytes.len(),
                waited.as_secs_f64() * 1e3,
                transfer.as_secs_f64() * 1e3,
                restore.as_secs_f64() * 1e3,
                self.began.elapsed().as_secs_f64()
            )
        };
        let t0 = Instant::now();
        if let Some(at) = self.resumed.take() {
            // The game's first world: there is no log to fall back to, and
            // none to check the image with.
            if image.tick != at || self.tick >= at {
                bail!("the relay's save is of tick {}, not {at}", image.tick);
            }
            rt.join_snapshot(w, &image.bytes)
                .context("the save the game resumes from")?;
            self.bundles = self.bundles.split_off(&at);
            self.tick = w.tick;
            self.live_from = self.live_from.max(w.tick);
            self.inbox = Inbox::default();
            eprintln!(
                "resumed from the relay's save at tick {}: {}",
                w.tick,
                times(t0.elapsed())
            );
            self.vouch(rt, w)?;
            return Ok(true);
        }
        // History precedes the image on the reliable stream. Refuse any
        // gap, even if the snapshot itself passes all structural checks.
        if image.tick <= self.tick || self.bundles.range(..image.tick).count() as u64 != image.tick - self.tick {
            return Ok(false);
        }
        match rt.stage_join(w, &image.bytes) {
            Ok(original) => {
                let audit = Audit::start(original, image.tick, image.digest, self.replay_hz)?;
                let future = self.bundles.split_off(&image.tick);
                for (_, bundle) in std::mem::replace(&mut self.bundles, future) {
                    audit.push(bundle);
                }
                self.audit = Some(audit);
                self.tick = w.tick;
                self.live_from = self.live_from.max(w.tick);
                self.inbox = Inbox::default();
                eprintln!("joined from snapshot at tick {}: {}", w.tick, times(t0.elapsed()));
                self.vouch(rt, w)?;
                Ok(true)
            }
            Err(e) => {
                eprintln!("snapshot rejected ({e:#}), continuing from local history");
                Ok(false)
            }
        }
    }

    /// The world an image gave is at a checkpoint as it is: its digest goes
    /// out now, since the caller may run the next tick before it asks.
    fn vouch(&mut self, rt: &ae_sim::runtime::Runtime, w: &ae_sim::runtime::World) -> Result<()> {
        if self.wants_digest() {
            self.report(&rt.digest(w)?)?;
        }
        Ok(())
    }

    /// Capture only on demand, at the first reported checkpoint after a request.
    pub fn publish_snapshot(&mut self, rt: &ae_sim::runtime::Runtime, w: &ae_sim::runtime::World) -> Result<()> {
        let checkpoint = self
            .digests
            .back()
            .filter(|d| self.live() && self.tick == w.tick && d.tick == w.tick);
        if let Some(packet) = self.donor.capture(rt, w, checkpoint.map(|d| d.total)) {
            self.link.send(self.id, &packet)?;
        }
        Ok(())
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        if let Some(audit) = self.audit.take() {
            audit.cancel();
        }
    }
}
