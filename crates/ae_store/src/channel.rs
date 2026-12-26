//! Channels: content-blind connections from the sim to render.
//!
//! A channel is named (a `name_id`) and holds bytes the engine never reads:
//!
//! * the **outbox**: the records the sim's systems sent in the ticks since
//!   the sim side last committed, each framed as a `u32` length and its
//!   bytes, in the runtime's key order;
//! * the **shared buffer**: what the two sides keep between them (game
//!   records, acks), edited in turns.
//!
//! A side takes its turn with [`Channel::begin`], which waits while the
//! other side holds the buffer, and gives it back with [`Channel::commit`]
//! (the new buffer) or [`Channel::release`] (unchanged). Appending to the
//! outbox ([`Channel::send`]) never waits for a turn.
//!
//! The host that owns both sides (`ae-client`) makes a [`Channels`] hub and
//! hands it to the sim runtime and to the client module; a channel is made
//! at its first use, by either side. A process with no hub (headless runs,
//! replays, the relay) drops what is sent. A hub made with
//! [`Channels::measured`] also counts each side's turns, waits and holds
//! ([`Stats`]; `ae-client` with `AE_CHANNEL_STATS=S`).

use std::collections::BTreeMap;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Instant;

/// Which side holds a channel's buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Sim,
    Render,
}

/// The channels of a process by name id, each made at its first use. The
/// default has no hub: it has no channel, and a send is dropped.
#[derive(Clone, Debug, Default)]
pub struct Channels(Option<Arc<Hub>>);

#[derive(Debug, Default)]
struct Hub {
    channels: Mutex<BTreeMap<u64, Arc<Channel>>>,
    /// Its channels count their turns ([`Channels::measured`]).
    measure: bool,
}

impl Channels {
    /// A hub: [`Channels::get`] makes the channels it is asked for.
    pub fn new() -> Self {
        Self(Some(Arc::default()))
    }

    /// A hub whose channels count their turns ([`Channels::stats`]); with
    /// [`Channels::new`] they count nothing and `stats` is all zeros.
    pub fn measured() -> Self {
        Self(Some(Arc::new(Hub {
            measure: true,
            ..Default::default()
        })))
    }

    /// Channel `name` (made now if it is new); `None` without a hub.
    pub fn get(&self, name: u64) -> Option<Arc<Channel>> {
        let hub = self.0.as_ref()?;
        let mut channels = hub.channels.lock().unwrap_or_else(|p| p.into_inner());
        let made = || {
            Arc::new(Channel {
                measure: hub.measure,
                ..Default::default()
            })
        };
        Some(channels.entry(name).or_insert_with(made).clone())
    }

    /// Empty every channel, in a turn of the sim's: between two matches,
    /// with no sim running.
    pub fn clear(&self) {
        let Some(hub) = &self.0 else { return };
        let channels: Vec<_> = {
            let channels = hub.channels.lock().unwrap_or_else(|p| p.into_inner());
            channels.values().cloned().collect()
        };
        for channel in channels {
            channel.begin(Side::Sim);
            channel.commit(Side::Sim, Vec::new());
        }
    }

    /// Each channel's [`Stats`] by name id; with `reset`, they start over.
    pub fn stats(&self, reset: bool) -> Vec<(u64, Stats)> {
        let Some(hub) = &self.0 else { return Vec::new() };
        let channels = hub.channels.lock().unwrap_or_else(|p| p.into_inner());
        channels.iter().map(|(&name, c)| (name, c.stats(reset))).collect()
    }
}

/// Times in nanoseconds: their sum, maximum and a histogram by powers of
/// two (bucket `i` counts `[2^i, 2^(i+1))`; 0 ns joins bucket 0).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Spread {
    pub count: u64,
    pub sum: u64,
    pub max: u64,
    pub log2: [u64; 32],
}

impl Spread {
    fn add(&mut self, ns: u64) {
        self.count += 1;
        self.sum += ns;
        self.max = self.max.max(ns);
        self.log2[(63 - ns.max(1).leading_zeros() as usize).min(31)] += 1;
    }

    pub fn mean(&self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            self.sum as f64 / self.count as f64
        }
    }

    /// The upper end of the bucket holding quantile `q` (0..=1), capped at
    /// the maximum: within a factor of two above the true quantile.
    pub fn quantile(&self, q: f64) -> u64 {
        let rank = (q * self.count as f64).ceil().max(1.0) as u64;
        let mut seen = 0;
        for (i, &n) in self.log2.iter().enumerate() {
            seen += n;
            if seen >= rank {
                return (1u64 << (i + 1)).min(self.max);
            }
        }
        self.max
    }
}

/// One side's turns on a channel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SideStats {
    pub turns: u64,
    /// Turns that found the buffer held, by the holder (`[sim, render]`).
    pub waited: [u64; 2],
    /// From [`Channel::begin`]'s call to holding the buffer.
    pub wait: Spread,
    /// From holding the buffer to [`Channel::commit`] or
    /// [`Channel::release`].
    pub hold: Spread,
    /// Bytes of the shared buffer and (the sim side) the outbox at begin:
    /// sums and maxima.
    pub shared_bytes: (u64, usize),
    pub sent_bytes: (u64, usize),
}

/// A channel's turns by side (measured on the host; the content is never
/// read).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub sim: SideStats,
    pub render: SideStats,
}

/// A content file's bytes by path (`None`: no such file), in place where the
/// content is a mapped archive.
pub type ReadContent = Arc<dyn Fn(&str) -> Option<bytes::Bytes> + Send + Sync>;
/// The paths of the files under a content directory, at any depth, sorted.
pub type ListContent = Arc<dyn Fn(&str) -> Vec<String> + Send + Sync>;

/// The content, for game code that reads its own data.
#[derive(Clone)]
pub struct Content {
    pub read: ReadContent,
    pub list: ListContent,
}

/// What a side got at [`Channel::begin`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Turn {
    /// The outbox (the sim side's turn only; empty on the render side).
    pub sent: Vec<u8>,
    pub shared: Vec<u8>,
}

#[derive(Debug, Default)]
struct State {
    outbox: Vec<u8>,
    /// Outbox bytes the sim side's current turn took (dropped at commit).
    taken: usize,
    shared: Vec<u8>,
    held: Option<Side>,
    /// When the holder took its turn.
    since: Option<Instant>,
    stats: Stats,
}

impl State {
    fn side(&mut self, side: Side) -> &mut SideStats {
        match side {
            Side::Sim => &mut self.stats.sim,
            Side::Render => &mut self.stats.render,
        }
    }

    /// End the holder's turn (its hold time counted).
    fn end(&mut self, side: Side) {
        self.held = None;
        if let Some(since) = self.since.take() {
            let ns = since.elapsed().as_nanos() as u64;
            self.side(side).hold.add(ns);
        }
    }
}

#[derive(Debug, Default)]
pub struct Channel {
    state: Mutex<State>,
    free: Condvar,
    /// Count the turns ([`Channel::stats`]).
    measure: bool,
}

impl Channel {
    pub fn new() -> Arc<Self> {
        Arc::default()
    }

    /// A channel that counts its turns.
    pub fn measured() -> Arc<Self> {
        Arc::new(Self {
            measure: true,
            ..Default::default()
        })
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Append `records` to the outbox, each framed.
    pub fn send<'a>(&self, records: impl IntoIterator<Item = &'a [u8]>) {
        let mut s = self.lock();
        for r in records {
            s.outbox.extend_from_slice(&(r.len() as u32).to_le_bytes());
            s.outbox.extend_from_slice(r);
        }
    }

    /// Take `side`'s turn: wait while the other side holds the buffer,
    /// then copy it (and, for the sim, the outbox).
    pub fn begin(&self, side: Side) -> Turn {
        let called = self.measure.then(Instant::now);
        let mut s = self.lock();
        if let (Some(holder), Some(_)) = (s.held, called) {
            s.side(side).waited[holder as usize] += 1;
        }
        while s.held.is_some() {
            s = self.free.wait(s).unwrap_or_else(|p| p.into_inner());
        }
        s.held = Some(side);
        if let Some(called) = called {
            let now = Instant::now();
            s.since = Some(now);
            let (shared, sent) = (s.shared.len(), if side == Side::Sim { s.outbox.len() } else { 0 });
            let st = s.side(side);
            st.turns += 1;
            st.wait.add((now - called).as_nanos() as u64);
            st.shared_bytes = (st.shared_bytes.0 + shared as u64, st.shared_bytes.1.max(shared));
            st.sent_bytes = (st.sent_bytes.0 + sent as u64, st.sent_bytes.1.max(sent));
        }
        let sent = match side {
            Side::Sim => {
                s.taken = s.outbox.len();
                s.outbox.clone()
            }
            Side::Render => Vec::new(),
        };
        Turn {
            sent,
            shared: s.shared.clone(),
        }
    }

    /// End `side`'s turn with `shared` as the new buffer; the sim side's
    /// turn also drops the outbox records it took. False (and nothing
    /// changes) when `side` does not hold the buffer.
    pub fn commit(&self, side: Side, shared: Vec<u8>) -> bool {
        let mut s = self.lock();
        if s.held != Some(side) {
            return false;
        }
        s.shared = shared;
        if side == Side::Sim {
            let taken = std::mem::take(&mut s.taken);
            s.outbox.drain(..taken);
        }
        s.end(side);
        drop(s);
        self.free.notify_all();
        true
    }

    /// End `side`'s turn, if it holds the buffer, leaving it unchanged (a
    /// call that trapped or returned without committing).
    pub fn release(&self, side: Side) {
        let mut s = self.lock();
        if s.held == Some(side) {
            s.end(side);
            s.taken = 0;
            drop(s);
            self.free.notify_all();
        }
    }

    /// The turns so far; with `reset`, they start over.
    pub fn stats(&self, reset: bool) -> Stats {
        let mut s = self.lock();
        let stats = s.stats;
        if reset {
            s.stats = Stats::default();
        }
        stats
    }

    /// The shared buffer as it is now (tests, tools).
    pub fn shared(&self) -> Vec<u8> {
        self.lock().shared.clone()
    }

    /// Bytes waiting in the outbox (tests, tools).
    pub fn outbox_len(&self) -> usize {
        self.lock().outbox.len()
    }

    /// Take the outbox's records (trusted engine code and tests that read
    /// what the sim sent without a stream pass). Not during a sim turn.
    pub fn take_sent(&self) -> Vec<Vec<u8>> {
        let mut s = self.lock();
        let sent = std::mem::take(&mut s.outbox);
        s.taken = 0;
        records(&sent).map(<[u8]>::to_vec).collect()
    }
}

/// The records of an outbox as [`Channel::send`] framed them.
pub fn records(sent: &[u8]) -> impl Iterator<Item = &[u8]> {
    let mut at = 0;
    std::iter::from_fn(move || {
        let len = u32::from_le_bytes(sent.get(at..at + 4)?.try_into().ok()?) as usize;
        let r = sent.get(at + 4..at + 4 + len)?;
        at += 4 + len;
        Some(r)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn the_sim_takes_the_outbox_and_the_render_side_sees_the_commit() {
        let c = Channel::new();
        c.send([&b"ab"[..], &b"c"[..]]);
        let t = c.begin(Side::Sim);
        assert_eq!(records(&t.sent).collect::<Vec<_>>(), [&b"ab"[..], &b"c"[..]]);
        assert!(t.shared.is_empty());
        // A send during the turn stays for the next one.
        c.send([&b"d"[..]]);
        assert!(c.commit(Side::Sim, b"kept".to_vec()));
        let r = c.begin(Side::Render);
        assert!(r.sent.is_empty());
        assert_eq!(r.shared, b"kept");
        assert!(c.commit(Side::Render, b"acked".to_vec()));
        let t = c.begin(Side::Sim);
        assert_eq!(records(&t.sent).collect::<Vec<_>>(), [&b"d"[..]]);
        assert_eq!(t.shared, b"acked");
        c.release(Side::Sim);
        assert_eq!(c.outbox_len(), 5, "a release keeps the outbox");
    }

    #[test]
    fn a_hub_makes_each_channel_once_and_no_hub_has_none() {
        let hub = Channels::new();
        let a = hub.get(7).unwrap();
        assert!(Arc::ptr_eq(&a, &hub.clone().get(7).unwrap()));
        assert!(!Arc::ptr_eq(&a, &hub.get(8).unwrap()));
        assert!(Channels::default().get(7).is_none());
        let measured = Channels::measured();
        measured.get(7).unwrap().begin(Side::Render);
        assert_eq!(measured.stats(false)[0].1.render.turns, 1);
        a.begin(Side::Render);
        assert_eq!(hub.stats(false)[0].1, Stats::default(), "counted only when measured");
    }

    #[test]
    fn a_side_waits_for_the_other_and_only_the_holder_commits() {
        let c = Channel::measured();
        c.begin(Side::Render);
        assert!(!c.commit(Side::Sim, b"x".to_vec()));
        let other = c.clone();
        let sim = std::thread::spawn(move || {
            let t = other.begin(Side::Sim);
            other.commit(Side::Sim, [t.shared, b"+sim".to_vec()].concat());
        });
        std::thread::sleep(Duration::from_millis(20));
        assert!(!sim.is_finished(), "the sim waits for the render side's turn");
        assert!(c.commit(Side::Render, b"render".to_vec()));
        sim.join().unwrap();
        assert_eq!(c.shared(), b"render+sim");
        // A release by a side that does not hold it changes nothing.
        c.begin(Side::Sim);
        c.release(Side::Render);
        assert!(c.commit(Side::Sim, Vec::new()));
        let stats = c.stats(true);
        assert_eq!((stats.sim.turns, stats.render.turns), (2, 1));
        assert_eq!(stats.sim.waited, [0, 1], "the sim waited once, on the render side");
        // Half the 20 ms the render side held its turn: the sim thread
        // starts waiting only once it runs after the spawn (19.95 ms on CI's
        // arm64 runner).
        assert!(stats.sim.wait.max >= 10_000_000, "{:?}", stats.sim.wait);
        assert_eq!((stats.sim.hold.count, stats.render.hold.count), (2, 1));
        assert!(stats.render.hold.max >= 20_000_000, "{:?}", stats.render.hold);
        assert_eq!(stats.sim.shared_bytes, (16, 10), "\"render\", then \"render+sim\"");
        assert_eq!(c.stats(false), Stats::default(), "reset");
    }

    #[test]
    fn a_spread_places_quantiles_within_a_power_of_two() {
        let mut s = Spread::default();
        for ns in [0, 1, 3, 100, 1000, 1000, 1000, 1_000_000] {
            s.add(ns);
        }
        assert_eq!((s.count, s.max), (8, 1_000_000));
        assert_eq!(s.quantile(0.5), 128);
        assert_eq!(s.quantile(0.75), 1024);
        assert_eq!(s.quantile(1.0), 1_000_000);
    }
}
