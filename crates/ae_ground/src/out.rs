//! [`GroundOut`]: the ground's versions as they are committed, for readers
//! outside the sim (the client, tools).

use crate::version::{Commit, GroundVersion};
use std::fmt;
use std::sync::{Arc, Mutex};

/// A cell rect, inclusive `(x0, y0, x1, y1)`.
pub type Rect = (i32, i32, i32, i32);

/// The latest committed ground version and the cell rects changed since a
/// reader last took it. One-way: the committer holds the lock for one `Arc`
/// swap and a `Vec` extend and never waits on a reader, and nothing a
/// reader does reaches the sim.
#[derive(Default)]
pub struct GroundOut {
    slot: Mutex<Option<(Arc<GroundVersion>, Vec<Rect>)>>,
}

impl GroundOut {
    /// Make `c`'s version the latest and add its rects to those not yet
    /// taken. The version is shared, not copied.
    pub fn publish(&self, c: Commit) {
        let mut slot = self.slot.lock().unwrap_or_else(|p| p.into_inner());
        match &mut *slot {
            Some((version, rects)) => {
                *version = c.version;
                rects.extend(c.rects);
            }
            None => *slot = Some((c.version, c.rects)),
        }
    }

    /// Go back to `start`, the map's own ground: a new match. Every cell may
    /// differ.
    pub fn restart(&self, start: Arc<GroundVersion>) {
        let all = (0, 0, start.cells_x - 1, start.cells_y - 1);
        self.publish(Commit {
            version: start,
            rects: vec![all],
        });
    }

    /// The latest version and every rect published since the last call,
    /// in commit order; `None` if nothing was published since.
    pub fn take(&self) -> Option<(Arc<GroundVersion>, Vec<Rect>)> {
        self.slot.lock().unwrap_or_else(|p| p.into_inner()).take()
    }
}

impl fmt::Debug for GroundOut {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Read under the lock, format after it (a slow writer must not hold
        // up a publish).
        let (seq, rects) = match &*self.slot.lock().unwrap_or_else(|p| p.into_inner()) {
            Some((v, r)) => (Some(v.seq), r.len()),
            None => (None, 0),
        };
        f.debug_struct("GroundOut")
            .field("seq", &seq)
            .field("rects", &rects)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edit::CellEdit;
    use crate::version::GroundStore;

    fn edit(x: i32, y: i32, height: i16) -> CellEdit {
        CellEdit {
            x,
            y,
            blocked: None,
            height: Some(height),
            lower: None,
            cost: None,
            material: None,
        }
    }

    #[test]
    fn take_returns_the_latest_version_and_every_rect_since() {
        let n = 70 * 70;
        let start = GroundVersion::from_cells(70, 70, &vec![100; n], &vec![0; n], &vec![0; n], i16::MIN, false);
        let mut store = GroundStore::new(Arc::new(start));
        let out = GroundOut::default();
        assert!(out.take().is_none());
        out.publish(store.commit(&[edit(3, 4, 120), edit(4, 4, 120)], &[]));
        out.publish(store.commit(&[edit(66, 2, 90)], &[]));
        let (v, rects) = out.take().expect("published");
        assert!(Arc::ptr_eq(&v, store.current()), "the store's version, shared");
        assert_eq!(v.seq, 2);
        assert_eq!(rects, vec![(2, 3, 5, 5), (65, 1, 67, 3)]);
        assert!(out.take().is_none(), "taken once");
        out.publish(store.commit(&[edit(0, 0, 80)], &[]));
        let (v, rects) = out.take().expect("published");
        assert_eq!((v.seq, v.bed(0, 0), v.bed(3, 4)), (3, 80, 120));
        assert_eq!(rects, vec![(0, 0, 1, 1)]);
    }
}
