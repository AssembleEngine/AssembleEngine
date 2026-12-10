//! `ground`: the world's ground as a digest part.
//!
//! [`NavPlugin`](crate::nav::NavPlugin) provides it beside `nav`; both hold
//! the one [`GroundStore`] its `instantiate` builds for a world. `nav`
//! commits each step's ground edits there; `ground` reads nothing, does
//! nothing when it runs, and carries the store's digest
//! ([`GroundStore::digest`]) as its `(host ground)` part. A module that
//! schedules it must also schedule `nav`: alone it would hold a store
//! nothing commits to.
//!
//! Skirmish schedules it last, so no other system's index moves and no
//! event reader is added: the world digest gains exactly this one part.

use ae_ground::version::GroundStore;
use ae_sim::host::{HostCtx, HostDecl, HostSystem};
use anyhow::Result;
use std::sync::{Arc, Mutex};

/// The system's name in `schedule!` (`host(ground)`).
pub const NAME: &str = "ground";

/// `ground`'s declaration: no query, no events, every tick.
pub fn decl() -> HostDecl {
    HostDecl::new(NAME)
}

/// `ground`: the digest of the store `nav` commits to.
pub struct Ground {
    store: Arc<Mutex<GroundStore>>,
}

impl Ground {
    pub fn new(store: Arc<Mutex<GroundStore>>) -> Self {
        Self { store }
    }
}

impl HostSystem for Ground {
    fn run(&mut self, _ctx: &mut HostCtx<'_>) -> Result<()> {
        Ok(())
    }

    fn digest(&self) -> Option<u128> {
        // `nav` panicking mid-commit poisons the lock; the store is then
        // whatever that commit left, as the world's other state is.
        Some(self.store.lock().unwrap_or_else(|p| p.into_inner()).digest())
    }
}
