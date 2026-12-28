//! The upload of this client's world to a player who joins late.

use ae_net::Packet;
use ae_net::snapshot::{Image, LIMIT, Outgoing};

/// At most one active upload. A cancelled encoder may finish in the
/// background, but dropping its handle prevents any more packets.
#[derive(Default)]
pub enum Donor {
    #[default]
    Idle,
    Requested(u64),
    Encoding {
        request: u64,
        tick: u64,
        digest: u128,
        job: ae_sim::runtime::snapshot::Pending,
        /// Since when it is encoded, off the sim thread.
        since: std::time::Instant,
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
            // What the game waits for: the copy of the world on its thread.
            let t0 = std::time::Instant::now();
            let captured = rt.capture_at(w, digest).and_then(|capture| {
                let cost = capture.cost.clone();
                Ok((capture.background()?, cost))
            });
            match captured {
                Ok((job, cost)) => {
                    eprintln!(
                        "join snapshot: captured tick {} in {:.1} ms on the sim thread ({cost})",
                        w.tick,
                        t0.elapsed().as_secs_f64() * 1e3
                    );
                    *self = Self::Encoding {
                        request,
                        tick: w.tick,
                        digest,
                        job,
                        since: std::time::Instant::now(),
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
                since,
            } = std::mem::take(self)
            else {
                unreachable!()
            };
            match job.finish_timed() {
                Ok((bytes, work)) if bytes.len() <= LIMIT => {
                    eprintln!(
                        "join snapshot: encoded tick {tick} to {} bytes in {:.1} ms off the sim thread ({work})",
                        bytes.len(),
                        since.elapsed().as_secs_f64() * 1e3
                    );
                    *self = Self::Sending(Outgoing::new(
                        request,
                        Image {
                            tick,
                            digest,
                            bytes: bytes.into(),
                        },
                    ));
                }
                Ok((bytes, _)) => {
                    eprintln!(
                        "join snapshot of {} bytes is over the {LIMIT} a join may send",
                        bytes.len()
                    );
                    return Some(Packet::SnapshotUnavailable(request));
                }
                Err(e) => {
                    eprintln!("join snapshot failed ({e:#})");
                    return Some(Packet::SnapshotUnavailable(request));
                }
            }
        }
        let Self::Sending(tx) = self else { return None };
        let packet = tx.next_chunk();
        if tx.done() {
            eprintln!(
                "join snapshot: tick {} handed to the connection in {:.1} ms",
                tx.image.tick,
                tx.started.elapsed().as_secs_f64() * 1e3
            );
            *self = Self::Idle;
        }
        packet
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ae_net::snapshot::{CHUNK, Chunk};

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
}
