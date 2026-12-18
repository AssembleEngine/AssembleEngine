//! Optional trusted-player snapshots on the reliable stream. Each transfer
//! starts at offset zero. Only the latest complete image is retained.
use crate::Packet;
use anyhow::{Result, ensure};
use std::sync::Arc;

pub const CHUNK: usize = 64 << 10;
pub const LIMIT: usize = 128 << 20;

#[derive(Clone, Debug, PartialEq)]
pub struct Chunk {
    pub tick: u64,
    pub offset: u32,
    pub total: u32,
    pub bytes: Vec<u8>,
}

#[derive(Default)]
pub struct Incoming {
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
            self.bytes.clear();
            self.tick = c.tick;
            self.total = n;
        }
        ensure!(
            c.tick == self.tick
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
    pub image: Image,
    offset: usize,
}
impl Outgoing {
    pub fn new(image: Image) -> Self {
        Self { image, offset: 0 }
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
        tick: 1,
        offset: 0,
        total: 9,
        bytes: vec![0; 4],
    };
    assert!(input.push(part.clone()).unwrap().is_none());
    part.offset = 5;
    assert!(input.push(part.clone()).is_err());
    part.offset = 0;
    part.total = LIMIT as u32 + 1;
    assert!(input.push(part).is_err());
}
