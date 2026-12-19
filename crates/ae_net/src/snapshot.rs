//! Optional trusted-player snapshots on the reliable stream. Each transfer
//! starts at offset zero. Only the latest complete image is retained.
use crate::Packet;
use anyhow::{Result, ensure};
use std::sync::Arc;

pub const CHUNK: usize = 64 << 10;
pub const LIMIT: usize = 128 << 20;

#[derive(Clone, Debug, PartialEq)]
pub struct Chunk {
    pub request: u64,
    pub tick: u64,
    pub offset: u32,
    pub total: u32,
    pub bytes: Vec<u8>,
}

#[derive(Default)]
pub struct Incoming {
    request: u64,
    tick: u64,
    total: usize,
    bytes: Vec<u8>,
}

impl Incoming {
    pub fn push(&mut self, c: Chunk) -> Result<Option<Image>> {
        let n = c.total as usize;
        ensure!(
            c.tick > 0 && n <= LIMIT && !c.bytes.is_empty() && c.bytes.len() <= CHUNK,
            "bad snapshot chunk"
        );
        if c.offset == 0 {
            ensure!(self.bytes.is_empty(), "duplicate snapshot start");
            self.request = c.request;
            self.tick = c.tick;
            self.total = n;
        }
        ensure!(
            c.request == self.request
                && c.tick == self.tick
                && self.total == n
                && c.offset as usize == self.bytes.len()
                && self.bytes.len() + c.bytes.len() <= n,
            "snapshot sequence mismatch"
        );
        self.bytes.extend(c.bytes);
        if self.bytes.len() != n {
            return Ok(None);
        }
        let bytes = std::mem::take(&mut self.bytes);
        let header = ae_sim::runtime::snapshot::Header::read(&bytes)?;
        ensure!(header.tick == self.tick, "snapshot tick mismatch");
        Ok(Some(Image {
            tick: self.tick,
            digest: header.digest,
            bytes: bytes.into(),
        }))
    }
}

#[derive(Clone)]
pub struct Image {
    pub tick: u64,
    pub digest: u128,
    pub bytes: Arc<[u8]>,
}

pub struct Outgoing {
    pub request: u64,
    pub image: Image,
    offset: usize,
}
impl Outgoing {
    pub fn new(request: u64, image: Image) -> Self {
        Self {
            request,
            image,
            offset: 0,
        }
    }
    pub fn done(&self) -> bool {
        self.offset == self.image.bytes.len()
    }
    pub fn next_chunk(&mut self) -> Option<Packet> {
        if self.done() {
            return None;
        }
        let total = self.image.bytes.len();
        let start = self.offset;
        self.offset = (start + CHUNK).min(total);
        Some(Packet::Snapshot(Chunk {
            request: self.request,
            tick: self.image.tick,
            offset: start as u32,
            total: total as u32,
            bytes: self.image.bytes[start..self.offset].to_vec(),
        }))
    }
}

#[test]
fn snapshot_chunks_are_ordered_and_bounded() {
    let mut input = Incoming::default();
    let mut part = Chunk {
        request: 1,
        tick: 1,
        offset: 0,
        total: 9,
        bytes: vec![0; 4],
    };
    assert!(input.push(part.clone()).unwrap().is_none());
    assert!(input.push(part.clone()).is_err());
    part.offset = 4;
    part.request += 1;
    assert!(input.push(part.clone()).is_err());
    part.request -= 1;
    part.offset = 5;
    assert!(input.push(part.clone()).is_err());
    part.offset = 0;
    part.total = LIMIT as u32 + 1;
    assert!(input.push(part).is_err());
}

use ae_sim::runtime::snapshot::LocalReplay;

use ae_sim::input::TickBundle;
use std::sync::{
    atomic::{AtomicU64, Ordering},
    mpsc,
};

/// The original local runtime independently replays the relay log. On catching
/// up, replace the speculative world even if its digest matches. Guest statics
/// and allocation order cannot be authenticated by comparing world digests.
pub(crate) struct Audit {
    tx: mpsc::Sender<TickBundle>,
    progress: Arc<AtomicU64>,
    worker: std::thread::JoinHandle<Result<LocalReplay>>,
    cancelled: Arc<std::sync::atomic::AtomicBool>,
}

impl Audit {
    pub fn start(mut replay: LocalReplay, at: u64, digest: u128) -> Result<Self> {
        let (tx, rx) = mpsc::channel::<TickBundle>();
        let progress = Arc::new(AtomicU64::new(0));
        let done = progress.clone();
        let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop = cancelled.clone();
        let worker = std::thread::Builder::new().name("join-replay".into()).spawn(move || {
            for bundle in rx {
                ensure!(!stop.load(Ordering::Relaxed), "join replay cancelled");
                let tick = replay.advance(&bundle)?;
                if tick == at {
                    ensure!(
                        replay.digest()?.total == digest,
                        "snapshot checkpoint differs from local replay at tick {at}"
                    );
                }
                done.store(tick, Ordering::Release);
            }
            Ok(replay)
        })?;
        Ok(Self {
            tx,
            progress,
            worker,
            cancelled,
        })
    }

    pub fn push(&self, bundle: TickBundle) {
        // A failed worker's error is returned by finish on the next poll.
        let _ = self.tx.send(bundle);
    }

    pub fn ready(&self, tick: u64) -> bool {
        self.worker.is_finished() || self.progress.load(Ordering::Acquire) == tick
    }

    pub fn finish(self) -> Result<LocalReplay> {
        drop(self.tx);
        self.worker
            .join()
            .map_err(|_| anyhow::anyhow!("join replay panicked"))?
    }

    pub fn cancel(self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }
}

/// At most one active upload. A cancelled encoder may finish in the
/// background, but dropping its handle prevents any more packets.
#[derive(Default)]
pub(crate) enum Donor {
    #[default]
    Idle,
    Requested(u64),
    Encoding {
        request: u64,
        tick: u64,
        digest: u128,
        job: ae_sim::runtime::snapshot::Pending,
    },
    Sending(Outgoing),
}

impl Donor {
    pub fn request(&mut self, request: u64) -> Option<Packet> {
        if !matches!(self, Self::Idle) {
            return Some(Packet::SnapshotUnavailable(request));
        }
        *self = Self::Requested(request);
        None
    }

    pub fn cancel(&mut self, id: u64) {
        let current = match self {
            Self::Idle => return,
            Self::Requested(request) | Self::Encoding { request, .. } => *request,
            Self::Sending(tx) => tx.request,
        };
        if current == id {
            *self = Self::Idle;
        }
    }

    pub fn capture(
        &mut self,
        rt: &ae_sim::runtime::Runtime,
        w: &ae_sim::runtime::World,
        digest: Option<u128>,
    ) -> Option<Packet> {
        let Self::Requested(request) = *self else { return None };
        if let Some(digest) = digest {
            match rt.capture_at(w, digest).and_then(|capture| capture.background()) {
                Ok(job) => {
                    *self = Self::Encoding {
                        request,
                        tick: w.tick,
                        digest,
                        job,
                    };
                    return None;
                }
                Err(e) => eprintln!("join snapshot failed ({e:#})"),
            }
        }
        *self = Self::Idle;
        Some(Packet::SnapshotUnavailable(request))
    }

    pub fn poll(&mut self) -> Option<Packet> {
        if let Self::Encoding { job, .. } = self
            && job.ready()
        {
            let Self::Encoding {
                request,
                tick,
                digest,
                job,
            } = std::mem::take(self)
            else {
                unreachable!()
            };
            match job.finish() {
                Ok(bytes) if bytes.len() <= LIMIT => {
                    *self = Self::Sending(Outgoing::new(
                        request,
                        Image {
                            tick,
                            digest,
                            bytes: bytes.into(),
                        },
                    ));
                }
                _ => return Some(Packet::SnapshotUnavailable(request)),
            }
        }
        let Self::Sending(tx) = self else { return None };
        let packet = tx.next_chunk();
        if tx.done() {
            *self = Self::Idle;
        }
        packet
    }
}

#[test]
fn snapshot_busy_and_cancel_are_request_scoped() {
    let mut donor = Donor::default();
    assert_eq!(donor.request(10), None);
    assert_eq!(donor.request(11), Some(Packet::SnapshotUnavailable(11)));
    donor.cancel(10);
    assert_eq!(donor.request(12), None);
    donor.cancel(10);
    assert!(matches!(donor, Donor::Requested(12)));
    donor = Donor::Sending(Outgoing::new(
        12,
        Image {
            tick: 30,
            digest: 0,
            bytes: vec![0; CHUNK + 1].into(),
        },
    ));
    assert!(matches!(
        donor.poll(),
        Some(Packet::Snapshot(Chunk {
            request: 12,
            offset: 0,
            ..
        }))
    ));
    assert_eq!(donor.request(13), Some(Packet::SnapshotUnavailable(13)));
    donor.cancel(12);
    assert_eq!(donor.poll(), None);
    assert_eq!(donor.request(14), None);
}
