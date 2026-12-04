//! Entities that end at a frame (feature `expire`): [`Expires`] and
//! [`despawn_expired`], which a game system calls each tick. Definitions
//! give lifetimes in seconds; the frame is the sim's internal count, which
//! game code sets when it makes the entity.

use crate::{Component, Run, despawn};

/// The entity is despawned on the first tick at or after `at`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Component)]
pub struct Expires {
    pub at: u64,
}

/// Despawn this range's rows whose [`Expires`] is due. The calling system
/// declares `read(Expires)`.
pub fn despawn_expired(run: &Run) {
    let (expires, ids) = (run.read::<Expires>(), run.entities());
    let tick = run.tick();
    for i in run.rows() {
        if expires[i].at <= tick {
            despawn(ids[i]);
        }
    }
}
