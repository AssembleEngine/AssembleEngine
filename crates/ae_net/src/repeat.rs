//! Repeats in datagrams of what a stream carries, so that a loss costs
//! about 10 ms and not a round trip.
//!
//! Each side numbers its items (the relay its bundles by tick, a client its
//! inputs), sends each on the stream, and puts it in an [`Outbox`]. Both
//! say which of the other's they need next ([`Packet::Repeats`]); until an
//! item is behind that, its sender repeats it, [`REPEATS`] times at most
//! and [`REPEAT_EVERY`] apart: past that the stream brings it. Items larger
//! than a datagram go in pieces, which an [`Inbox`] puts together; ones
//! larger than [`LARGEST`] are the stream's alone.

use crate::Packet;
use ae_sim_types::input::TickBundle;
use anyhow::{Result, ensure};
use std::collections::{BTreeMap, VecDeque};
use std::rc::Rc;
use std::time::{Duration, Instant};

/// Times an item is repeated, at most: with the stream's, four chances.
pub const REPEATS: u8 = 3;

/// The time between two sends of an item.
pub const REPEAT_EVERY: Duration = Duration::from_millis(10);

/// Bytes of an item in one piece: one fits any datagram with its headers.
const PIECE: usize = 1000;

/// The largest item repeated. A thousand units ordered at once are 60 kB:
/// three more of those would hold up the stream that carries them.
const LARGEST: usize = 16 * PIECE;

/// Bytes of a [`Packet::Repeats`] with no piece, and of a piece with no bytes.
const HEADER: usize = 1 + 8 + 4;
const PIECE_HEADER: usize = 8 + 4 + 4 + 4;

/// How far past the next item needed a piece may be (a peer cannot fill the
/// memory with pieces of items that never come whole).
const AHEAD: u64 = 1024;

/// Part `part` of the `parts` of an item.
#[derive(Clone, Debug, PartialEq)]
pub struct Piece {
    pub item: u64,
    pub part: u32,
    pub parts: u32,
    pub bytes: Vec<u8>,
}

struct Sent {
    item: u64,
    bytes: Rc<[u8]>,
    last: Instant,
    repeats: u8,
}

/// Items sent that the peer has not reported, oldest first.
#[derive(Default)]
pub struct Outbox(VecDeque<Sent>);

impl Outbox {
    /// `bytes` (a [`TickBundle`], encoded) went on the stream as `item`.
    pub fn sent(&mut self, item: u64, bytes: Rc<[u8]>, now: Instant) {
        let repeats = if bytes.len() > LARGEST { REPEATS } else { 0 };
        self.0.push_back(Sent {
            item,
            bytes,
            last: now,
            repeats,
        });
    }

    /// The peer needs `want` next: it has what is before.
    pub fn reported(&mut self, want: u64) {
        while self.0.front().is_some_and(|s| s.item < want) {
            self.0.pop_front();
        }
    }

    /// The items from `want` on, for a new connection's stream.
    pub fn unreported(&self, want: u64) -> Vec<(u64, Rc<[u8]>)> {
        let items = self.0.iter().filter(|s| s.item >= want);
        items.map(|s| (s.item, s.bytes.clone())).collect()
    }

    /// The pieces to repeat now, in datagrams of at most `room` bytes.
    pub fn repeat(&mut self, now: Instant, room: usize) -> Vec<Vec<Piece>> {
        let mut out: Vec<Vec<Piece>> = Vec::new();
        let mut left = 0;
        for s in &mut self.0 {
            if s.repeats == REPEATS || now < s.last + REPEAT_EVERY {
                continue;
            }
            s.repeats += 1;
            s.last = now;
            let chunks = s.bytes.chunks(PIECE);
            let parts = chunks.len() as u32;
            for (part, bytes) in chunks.enumerate() {
                let size = PIECE_HEADER + bytes.len();
                if size > left {
                    out.push(Vec::new());
                    left = room.saturating_sub(HEADER);
                }
                left = left.saturating_sub(size);
                out.last_mut().unwrap().push(Piece {
                    item: s.item,
                    part: part as u32,
                    parts,
                    bytes: bytes.to_vec(),
                });
            }
        }
        out
    }
}

/// Pieces of items not whole yet.
#[derive(Default)]
pub struct Inbox(BTreeMap<u64, Vec<Option<Vec<u8>>>>);

impl Inbox {
    /// Take a piece; its item, once whole. `want` is the next item needed:
    /// pieces of earlier ones are late, and are dropped.
    pub fn take(&mut self, piece: Piece, want: u64) -> Result<Option<(u64, TickBundle)>> {
        self.0 = self.0.split_off(&want);
        let Piece {
            item,
            part,
            parts,
            bytes,
        } = piece;
        if !(want..want.saturating_add(AHEAD)).contains(&item) {
            return Ok(None);
        }
        ensure!(
            part < parts && parts as usize <= crate::quic::MAX_PACKET / PIECE + 1 && bytes.len() <= PIECE,
            "piece {part} of {parts}, {} bytes",
            bytes.len()
        );
        let have = self.0.entry(item).or_insert_with(|| vec![None; parts as usize]);
        ensure!(
            have.len() == parts as usize,
            "item {item} in {parts} pieces, then {}",
            have.len()
        );
        have[part as usize] = Some(bytes);
        if have.iter().any(|p| p.is_none()) {
            return Ok(None);
        }
        let bytes: Vec<u8> = self.0.remove(&item).unwrap().into_iter().flatten().flatten().collect();
        let (bundle, used) = TickBundle::decode(&bytes)?;
        ensure!(
            used == bytes.len(),
            "{} spare bytes after item {item}",
            bytes.len() - used
        );
        Ok(Some((item, bundle)))
    }
}

/// An item's bytes for [`Outbox::sent`].
pub fn encoded(bundle: &TickBundle) -> Rc<[u8]> {
    let mut bytes = Vec::new();
    bundle.encode(&mut bytes);
    bytes.into()
}

impl Outbox {
    /// What to send a peer in datagrams of `room` bytes: `want` is the next
    /// of its items needed here. One with no pieces if there is nothing to
    /// repeat and `always`.
    pub fn packets(&mut self, want: u64, room: usize, always: bool) -> Vec<Packet> {
        let mut pieces = self.repeat(Instant::now(), room);
        if pieces.is_empty() && always {
            pieces.push(Vec::new());
        }
        pieces
            .into_iter()
            .map(|pieces| Packet::Repeats { want, pieces })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ae_sim_types::input::Command;

    const ROOM: usize = 1150;

    fn bundle(tick: u64, commands: usize) -> TickBundle {
        TickBundle {
            tick,
            commands: (0..commands)
                .map(|i| Command {
                    player: i as u32,
                    stream: 4,
                    bytes: vec![i as u8; 30],
                })
                .collect(),
        }
    }

    /// Items of no command to 200 (9 KB), each repeat losing every third
    /// datagram: every item comes whole, no datagram is over its size, and
    /// an item is sent three times at most, 10 ms apart.
    #[test]
    fn items_of_any_size_come_whole() {
        let sizes = [0, 1, 200, 0, 25, 23, 96];
        let items: Vec<_> = (0..).zip(sizes).map(|(tick, n)| bundle(tick, n)).collect();
        let (mut outbox, mut inbox) = (Outbox::default(), Inbox::default());
        let start = Instant::now();
        for b in &items {
            outbox.sent(b.tick, encoded(b), start);
        }
        assert!(outbox.repeat(start, ROOM).is_empty(), "just sent");
        let mut got = BTreeMap::new();
        for round in 1..=3usize {
            let now = start + REPEAT_EVERY * round as u32;
            let datagrams = outbox.repeat(now, ROOM);
            assert!(outbox.repeat(now, ROOM).is_empty());
            for (i, pieces) in datagrams.into_iter().enumerate() {
                let packet = Packet::Repeats { want: 0, pieces };
                let bytes = packet.encode();
                assert!(bytes.len() <= ROOM, "{} bytes", bytes.len());
                let Packet::Repeats { pieces, .. } = Packet::decode(&bytes).unwrap() else {
                    panic!()
                };
                if (i + round).is_multiple_of(3) {
                    continue;
                }
                for p in pieces {
                    if let Some((item, b)) = inbox.take(p, 0).unwrap() {
                        got.insert(item, b);
                    }
                }
            }
        }
        assert_eq!(got.into_values().collect::<Vec<_>>(), items);
        assert!(outbox.repeat(start + REPEAT_EVERY * 9, ROOM).is_empty());
    }

    #[test]
    fn a_huge_item_is_left_to_the_stream() {
        let mut outbox = Outbox::default();
        let start = Instant::now();
        outbox.sent(0, encoded(&bundle(0, 1000)), start);
        outbox.sent(1, encoded(&bundle(1, 1)), start);
        let repeated = outbox.repeat(start + REPEAT_EVERY, ROOM);
        assert!(repeated.iter().flatten().all(|p| p.item == 1) && repeated.len() == 1);
    }

    #[test]
    fn what_the_peer_has_is_not_repeated() {
        let mut outbox = Outbox::default();
        let start = Instant::now();
        (0..4).for_each(|t| outbox.sent(t, encoded(&bundle(t, 0)), start));
        outbox.reported(3);
        let sent = outbox.repeat(start + REPEAT_EVERY, ROOM);
        assert_eq!(sent.iter().flatten().map(|p| p.item).collect::<Vec<_>>(), [3]);
        // Nor is a late piece of it taken, nor one of an item far ahead.
        let mut inbox = Inbox::default();
        let piece = |item| Piece {
            item,
            part: 0,
            parts: 2,
            bytes: vec![0; PIECE],
        };
        for item in [2, 3 + AHEAD] {
            assert!(inbox.take(piece(item), 3).unwrap().is_none());
            assert!(inbox.0.is_empty());
        }
        assert!(inbox.take(Piece { part: 2, ..piece(3) }, 3).is_err());
    }
}
