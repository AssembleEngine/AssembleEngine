//! Event streams: typed, fixed-size rows emitted by systems.
//!
//! Emitted events are recorded under the emitting range's command key and
//! merged in key order when the layer ends, like structural commands, so a
//! stream's contents never depend on the worker count. A worker keeps a
//! layer's events in one [`EventLog`]: their bytes back to back, and a list
//! of runs, so the merge sorts runs, not events.
//!
//! Each reader of a stream has a cursor. When a reader runs it gets every
//! event appended since it last ran, then its cursor moves to the end. With
//! the scheduler's ordering (an emitter and a reader of one stream never
//! share a layer) a reader placed after the emitter sees the same tick's
//! events; one placed before it sees them on its next run. Either way every
//! reader sees every event exactly once, also when it runs less often than
//! every tick. Events all live readers have seen are dropped at tick end.

use crate::command::CommandKey;
use anyhow::{Result, ensure};
use std::collections::BTreeMap;

/// Events of one stream that one work range emitted one after another.
struct Run {
    /// The first event's key; the others' `seq` count on from it.
    key: CommandKey,
    stream: u64,
    count: u32,
    /// Where their bytes are in [`EventLog::bytes`].
    start: usize,
    len: usize,
}

/// The events one worker (or host system) emitted in a layer.
#[derive(Default)]
pub struct EventLog {
    runs: Vec<Run>,
    bytes: Vec<u8>,
}

impl EventLog {
    /// Record `count` events, packed in `bytes`, the first under `key`.
    pub fn push(&mut self, key: CommandKey, stream: u64, count: u32, bytes: &[u8]) {
        if count == 0 {
            return;
        }
        let start = self.bytes.len();
        self.bytes.extend_from_slice(bytes);
        // A range that ran twice starts again at `seq` 0, so it never
        // continues a run and the merge sees it.
        if let Some(last) = self.runs.last_mut()
            && last.stream == stream
            && (last.key.system, last.key.range) == (key.system, key.range)
            && last.key.seq + last.count == key.seq
        {
            last.count += count;
            last.len += bytes.len();
            return;
        }
        self.runs.push(Run {
            key,
            stream,
            count,
            start,
            len: bytes.len(),
        });
    }

    pub fn is_empty(&self) -> bool {
        self.runs.is_empty()
    }
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct Stream {
    size: usize,
    /// Sequence number of the first event still held.
    first: u64,
    /// Packed event bytes from `first` on.
    bytes: Vec<u8>,
    /// Reader (system index) -> sequence number of its next unseen event.
    cursors: BTreeMap<usize, u64>,
}

impl Stream {
    fn end(&self) -> u64 {
        self.first + (self.bytes.len() / self.size) as u64
    }
}

#[derive(Default, Clone, serde::Serialize, serde::Deserialize)]
pub struct EventStore {
    streams: BTreeMap<u64, Stream>,
    /// Readers that will never run again (cadence `Once` after tick 0).
    retired: Vec<usize>,
}

impl EventStore {
    pub(crate) fn validate(&self, initial: &Self) -> Result<()> {
        ensure!(
            self.streams.keys().eq(initial.streams.keys()) && self.retired == initial.retired,
            "invalid event streams"
        );
        for (id, s) in &self.streams {
            let base = &initial.streams[id];
            ensure!(
                s.size == base.size
                    && s.size > 0
                    && s.bytes.len().is_multiple_of(s.size)
                    && s.cursors.keys().eq(base.cursors.keys()),
                "invalid stream layout"
            );
            let end = s
                .first
                .checked_add((s.bytes.len() / s.size) as u64)
                .ok_or_else(|| anyhow::anyhow!("event overflow"))?;
            for (r, &cursor) in &s.cursors {
                ensure!(
                    cursor <= end && (cursor >= s.first || self.retired.contains(r)),
                    "invalid event cursor"
                );
            }
        }
        Ok(())
    }

    pub fn declare(&mut self, stream: u64, size: usize) {
        self.streams.entry(stream).or_insert(Stream {
            size,
            first: 0,
            bytes: Vec::new(),
            cursors: BTreeMap::new(),
        });
    }

    pub fn add_reader(&mut self, stream: u64, reader: usize) -> Result<()> {
        let s = self
            .streams
            .get_mut(&stream)
            .ok_or_else(|| anyhow::anyhow!("unknown event stream {stream:#x}"))?;
        s.cursors.insert(reader, 0);
        Ok(())
    }

    pub fn retire(&mut self, reader: usize) {
        if !self.retired.contains(&reader) {
            self.retired.push(reader);
        }
    }

    /// Append a layer's events in key order, whatever the order of `logs`,
    /// and return their count. A key used twice is an error.
    pub fn append(&mut self, logs: &[EventLog]) -> Result<u64> {
        let mut runs: Vec<(&Run, &[u8])> = logs
            .iter()
            .flat_map(|log| log.runs.iter().map(|r| (r, &log.bytes[r.start..r.start + r.len])))
            .collect();
        runs.sort_unstable_by_key(|(r, _)| r.key);
        ensure!(
            runs.windows(2).all(|w| {
                let (a, b) = (w[0].0, w[1].0);
                (a.key.system, a.key.range) != (b.key.system, b.key.range) || a.key.seq + a.count <= b.key.seq
            }),
            "duplicate event key: a work range ran twice"
        );
        let mut count = 0;
        for (run, bytes) in runs {
            let s = self
                .streams
                .get_mut(&run.stream)
                .ok_or_else(|| anyhow::anyhow!("unknown event stream {:#x}", run.stream))?;
            ensure!(
                bytes.len() == s.size * run.count as usize,
                "{} event(s) of {} bytes in a stream of {}",
                run.count,
                bytes.len(),
                s.size
            );
            if !s.cursors.is_empty() {
                s.bytes.extend_from_slice(bytes);
            }
            count += run.count as u64;
        }
        Ok(count)
    }

    /// Events `reader` has not seen yet, packed, and their count.
    pub fn unseen(&self, stream: u64, reader: usize) -> (&[u8], u32) {
        let s = &self.streams[&stream];
        let from = s.cursors[&reader];
        let skip = ((from - s.first) as usize) * s.size;
        let bytes = &s.bytes[skip..];
        (bytes, (bytes.len() / s.size) as u32)
    }

    pub fn mark_seen(&mut self, stream: u64, reader: usize) {
        let s = self.streams.get_mut(&stream).unwrap();
        let end = s.end();
        s.cursors.insert(reader, end);
    }

    /// Drop events every reader that may still run has seen.
    pub fn prune(&mut self) {
        for s in self.streams.values_mut() {
            let live = s
                .cursors
                .iter()
                .filter(|(r, _)| !self.retired.contains(r))
                .map(|(_, &c)| c);
            let keep_from = live.min().unwrap_or(s.end());
            let drop = ((keep_from - s.first) as usize) * s.size;
            s.bytes.drain(..drop);
            s.first = keep_from;
        }
    }

    /// Hash of everything held: per stream, the reader cursors and the
    /// unpruned events. Part of the world digest (events cross ticks). A
    /// stream with no readers that never held an event is no state and is
    /// left out, so declaring an unused stream (an SDK type the linker
    /// keeps) does not change a digest.
    pub fn digest(&self) -> crate::digest::StateHash {
        let mut h = crate::digest::StateHash::new();
        for (&id, s) in &self.streams {
            if s.cursors.is_empty() && s.first == 0 && s.bytes.is_empty() {
                continue;
            }
            let mut row = Vec::with_capacity(16 + s.cursors.len() * 16 + s.bytes.len());
            row.extend_from_slice(&s.first.to_le_bytes());
            for (&reader, &cursor) in &s.cursors {
                row.extend_from_slice(&(reader as u64).to_le_bytes());
                row.extend_from_slice(&cursor.to_le_bytes());
            }
            row.extend_from_slice(&s.bytes);
            h.add_row(u64::MAX, id, &row);
        }
        h
    }

    /// Events held, all streams.
    pub fn held(&self) -> usize {
        self.streams.values().map(|s| s.bytes.len() / s.size).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(system: u32, range: u32, seq: u32) -> CommandKey {
        CommandKey { system, range, seq }
    }

    /// A log of one event of stream 7 in range `v`.
    fn ev(v: u8) -> EventLog {
        let mut log = EventLog::default();
        log.push(key(0, v as u32, 0), 7, 1, &[v, 0]);
        log
    }

    #[test]
    fn snapshot_held_events_and_retired_reader() -> Result<()> {
        let mut s = EventStore::default();
        s.declare(7, 2);
        for reader in 0..3 {
            s.add_reader(7, reader)?;
        }
        s.retire(0);
        let initial = s.clone();
        s.append(&[ev(1)])?;
        s.mark_seen(7, 1);
        s.mark_seen(7, 2);
        s.prune();
        s.append(&[ev(2)])?;
        s.mark_seen(7, 1);
        s.append(&[ev(3)])?;
        let mut restored: EventStore = postcard::from_bytes(&postcard::to_allocvec(&s)?)?;
        restored.validate(&initial)?;
        assert_eq!(restored.unseen(7, 1), (&[3, 0][..], 1));
        assert_eq!(restored.unseen(7, 2), (&[2, 0, 3, 0][..], 2));
        restored.mark_seen(7, 1);
        restored.mark_seen(7, 2);
        restored.prune();
        assert_eq!(restored.held(), 0);
        Ok(())
    }

    #[test]
    fn every_reader_sees_each_event_once() {
        let mut store = EventStore::default();
        store.declare(7, 2);
        store.add_reader(7, 1).unwrap();
        store.add_reader(7, 2).unwrap();
        store.append(&[ev(1), ev(2)]).unwrap();
        assert_eq!(store.unseen(7, 1), (&[1, 0, 2, 0][..], 2));
        store.mark_seen(7, 1);
        store.prune();
        assert_eq!(store.held(), 2, "reader 2 has not seen them yet");
        store.append(&[ev(3)]).unwrap();
        assert_eq!(store.unseen(7, 1), (&[3, 0][..], 1));
        assert_eq!(store.unseen(7, 2).1, 3);
        store.mark_seen(7, 2);
        store.prune();
        assert_eq!(store.held(), 1);
        store.retire(1);
        store.prune();
        assert_eq!(store.held(), 0, "a retired reader does not hold events");
    }

    #[test]
    fn unread_streams_hold_nothing() {
        let mut store = EventStore::default();
        store.declare(7, 2);
        assert_eq!(store.append(&[ev(1)]).unwrap(), 1);
        assert_eq!(store.held(), 0);
        let mut short = EventLog::default();
        short.push(key(0, 0, 0), 7, 1, &[1]);
        assert!(store.append(&[short]).is_err(), "wrong size");
    }

    /// Two streams' events, singly and several at once, by two workers that
    /// took the ranges in any order: each stream is in key order.
    #[test]
    fn logs_merge_in_key_order() {
        let (mut a, mut b) = (EventLog::default(), EventLog::default());
        a.push(key(1, 1, 0), 7, 2, &[10, 11]);
        a.push(key(1, 1, 2), 7, 1, &[12]);
        assert_eq!(a.runs.len(), 1, "a run goes on while range and stream do");
        a.push(key(0, 2, 0), 7, 1, &[3]);
        b.push(key(1, 0, 0), 7, 1, &[7]);
        b.push(key(1, 0, 1), 8, 1, &[70]);
        b.push(key(1, 0, 2), 7, 1, &[8]);
        b.push(key(0, 0, 0), 8, 0, &[]);
        assert_eq!(b.runs.len(), 3);
        let mut logs = [a, b];
        for _ in 0..2 {
            let mut store = EventStore::default();
            for stream in [7, 8] {
                store.declare(stream, 1);
                store.add_reader(stream, 0).unwrap();
            }
            assert_eq!(store.append(&logs).unwrap(), 7);
            assert_eq!(store.unseen(7, 0), (&[3, 7, 8, 10, 11, 12][..], 6));
            assert_eq!(store.unseen(8, 0), (&[70][..], 1));
            logs.reverse();
        }
    }

    /// Also when one worker runs the range twice in a row.
    #[test]
    fn a_range_that_ran_twice_is_an_error() {
        let mut store = EventStore::default();
        store.declare(7, 2);
        assert!(store.append(&[ev(1), ev(1)]).is_err());
        let mut twice = ev(1);
        twice.push(key(0, 1, 0), 7, 1, &[1, 0]);
        assert!(store.append(&[twice]).is_err());
        let mut inside = EventLog::default();
        inside.push(key(0, 1, 0), 7, 3, &[0; 6]);
        let mut again = EventLog::default();
        again.push(key(0, 1, 2), 7, 1, &[0; 2]);
        assert!(store.append(&[inside, again]).is_err());
    }
}
