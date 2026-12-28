//! Ranges of the guest memory copied into one buffer, one after another: a
//! capture's copy ([`crate::runtime::snapshot`]), in pieces the crew shares.

use anyhow::Result;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Bytes of a piece: a huge page's. On x86 one thread, too, copied pieces
/// faster than whole ranges (docs/SNAPSHOT_PROBE.md § What the capture costs).
pub const PIECE_BYTES: usize = 2 << 20;

struct Piece {
    /// Offsets in the guest memory and in the buffer.
    from: usize,
    to: usize,
    len: usize,
}

/// The copy as the crew runs it: a piece per job.
pub struct Gather {
    from: *const u8,
    to: *mut u8,
    pieces: Vec<Piece>,
    next: AtomicUsize,
}

// SAFETY: `from` is only read and nothing writes there ([`gather`]'s
// contract), each piece's part of `to` is written by the one thread that
// claimed it, and `gather` keeps the buffer until all are done.
unsafe impl Send for Gather {}
unsafe impl Sync for Gather {}

impl Gather {
    pub fn jobs(&self) -> usize {
        self.pieces.len()
    }

    /// Copy pieces until none is left.
    pub fn run(&self) {
        while let Some(p) = self.pieces.get(self.next.fetch_add(1, Ordering::Relaxed)) {
            // SAFETY: the source is inside a range `gather` was given, the
            // destination inside the buffer's capacity. The buffer is a new
            // allocation, so they do not overlap; it is not initialised, and
            // is only written, through a pointer.
            unsafe { std::ptr::copy_nonoverlapping(self.from.add(p.from), self.to.add(p.to), p.len) };
        }
    }
}

/// The bytes of `ranges` (offset from `from`, length), in their order.
/// `together` runs the pieces, of at most `piece` bytes, and returns when all
/// threads that joined are done. No memory for the buffer is an error.
///
/// # Safety
///
/// Each range is readable, initialised memory, which nothing writes before
/// this returns.
pub unsafe fn gather(
    from: *const u8,
    ranges: &[(usize, usize)],
    piece: usize,
    together: impl FnOnce(Arc<Gather>),
) -> Result<Vec<u8>> {
    let len = ranges.iter().map(|r| r.1).sum();
    let mut out: Vec<u8> = Vec::new();
    out.try_reserve_exact(len)?;
    let (mut pieces, mut to) = (Vec::new(), 0);
    for &(at, len) in ranges {
        pieces.extend((0..len).step_by(piece).map(|k| Piece {
            from: at + k,
            to: to + k,
            len: piece.min(len - k),
        }));
        to += len;
    }
    let job = Arc::new(Gather {
        from,
        to: out.as_mut_ptr(),
        pieces,
        next: AtomicUsize::new(0),
    });
    together(job.clone());
    // What `together` left, normally nothing.
    job.run();
    // SAFETY: the pieces cover `0..len` once. All were claimed, and each
    // thread that claimed one has finished it: this one, and those
    // `together` waited for.
    unsafe { out.set_len(len) };
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_memory_is_an_error() {
        // SAFETY: nothing is read: the buffer cannot be had.
        let copy = unsafe { gather(std::ptr::null(), &[(0, 1 << 46)], PIECE_BYTES, |_| unreachable!()) };
        assert!(copy.is_err());
    }
}
