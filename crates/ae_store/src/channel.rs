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
//! replays, the relay) drops what is sent.

use std::collections::BTreeMap;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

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

type Hub = Mutex<BTreeMap<u64, Arc<Channel>>>;

impl Channels {
    /// A hub: [`Channels::get`] makes the channels it is asked for.
    pub fn new() -> Self {
        Self(Some(Arc::default()))
    }

    /// Channel `name` (made now if it is new); `None` without a hub.
    pub fn get(&self, name: u64) -> Option<Arc<Channel>> {
        let hub = self.0.as_ref()?;
        let mut hub = hub.lock().unwrap_or_else(|p| p.into_inner());
        Some(hub.entry(name).or_default().clone())
    }
}

/// A content file's bytes by path (`None`: no such file), for game code
/// that reads its own data.
pub type Content = Arc<dyn Fn(&str) -> Option<Vec<u8>> + Send + Sync>;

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
}

#[derive(Debug, Default)]
pub struct Channel {
    state: Mutex<State>,
    free: Condvar,
}

impl Channel {
    pub fn new() -> Arc<Self> {
        Arc::default()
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
        let mut s = self.lock();
        while s.held.is_some() {
            s = self.free.wait(s).unwrap_or_else(|p| p.into_inner());
        }
        s.held = Some(side);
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
        s.held = None;
        drop(s);
        self.free.notify_all();
        true
    }

    /// End `side`'s turn, if it holds the buffer, leaving it unchanged (a
    /// call that trapped or returned without committing).
    pub fn release(&self, side: Side) {
        let mut s = self.lock();
        if s.held == Some(side) {
            s.held = None;
            s.taken = 0;
            drop(s);
            self.free.notify_all();
        }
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
    }

    #[test]
    fn a_side_waits_for_the_other_and_only_the_holder_commits() {
        let c = Channel::new();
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
    }
}
