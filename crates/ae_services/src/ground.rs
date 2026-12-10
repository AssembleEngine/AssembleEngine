//! `ground`: the world's ground, committed and carried as a digest part.
//!
//! [`NavPlugin`](crate::nav::NavPlugin) provides it beside `nav`; both hold
//! the one [`GroundStore`] its `instantiate` builds for a world. Each run:
//!
//! 1. turns the `TerrainEdit` and `TerrainCrater` events since its last run
//!    into one terrain patch (event order; a later edit of a cell wins; the
//!    craters after the edits), see [`terrain_patch`] and [`crater`];
//! 2. commits the patch's ground part (heights, blocking, materials,
//!    craters) to the store, and hands `nav` the patch with the version
//!    that made, which nav's service queues for its repair (costs and
//!    overlays, onto that version);
//! 3. with a [`GroundOut`] ([`NavPlugin::ground`](crate::nav::NavPlugin)),
//!    publishes each commit that changed the ground: its version (shared,
//!    not copied) and rects.
//!
//! Its digest part is the store's ([`GroundStore::digest`]). `nav` runs
//! after it (an `after` edge), so the hand-off is within one tick, and a
//! module that schedules either must schedule both: `nav` takes its
//! terrain edits only from here.

use crate::nav::{crater, terrain_patch};
use ae_abi::engine::{TERRAIN_CRATER, TERRAIN_EDIT};
use ae_ground::out::GroundOut;
use ae_ground::version::{GroundStore, GroundVersion};
use ae_nav::terrain::TerrainPatch;
use ae_sdk::nav::{TerrainCrater, TerrainEdit};
use ae_sim::host::{HostCtx, HostDecl, HostSystem};
use anyhow::Result;
use std::sync::{Arc, Mutex};

/// The system's name in `schedule!` (`host(ground)`).
pub const NAME: &str = "ground";

/// A patch `ground` committed this tick and the version that made, for
/// `nav` to queue. `ground` fills it, `nav` empties it, in that order.
pub type Handoff = Arc<Mutex<Option<(TerrainPatch, Arc<GroundVersion>)>>>;

/// `ground`'s declaration: no query; reads the terrain edit streams.
pub fn decl() -> HostDecl {
    let mut d = HostDecl::new(NAME);
    d.reads_events = vec![TERRAIN_EDIT, TERRAIN_CRATER];
    d
}

/// `ground`: commits the tick's terrain edits to the world's store.
pub struct Ground {
    store: Arc<Mutex<GroundStore>>,
    /// The map's cell size (world units) and side in cells.
    cell_size: f32,
    cells: (i32, i32),
    out: Option<Arc<GroundOut>>,
    handoff: Handoff,
}

impl Ground {
    pub fn new(
        store: Arc<Mutex<GroundStore>>,
        cell_size: f32,
        cells: (i32, i32),
        out: Option<Arc<GroundOut>>,
        handoff: Handoff,
    ) -> Self {
        Self {
            store,
            cell_size,
            cells,
            out,
            handoff,
        }
    }
}

impl HostSystem for Ground {
    fn run(&mut self, ctx: &mut HostCtx<'_>) -> Result<()> {
        let _section = ae_profile::par::section("ground.commit", 0, 1, true);
        let edits: Vec<TerrainEdit> = ctx.events(TERRAIN_EDIT)?;
        let craters: Vec<TerrainCrater> = ctx.events(TERRAIN_CRATER)?;
        if edits.is_empty() && craters.is_empty() {
            return Ok(());
        }
        let (cells_x, cells_y) = self.cells;
        let mut patch = terrain_patch(&edits, cells_x, cells_y)?;
        for c in &craters {
            patch.craters.extend(crater(c, self.cell_size, cells_x, cells_y)?);
        }
        if patch.is_empty() {
            return Ok(());
        }
        let (commit, changed) = {
            let mut store = self
                .store
                .lock()
                .map_err(|_| anyhow::anyhow!("the ground store's lock is poisoned"))?;
            let before = store.current().seq;
            let commit = store.commit(&patch.cells, &patch.craters);
            let changed = commit.version.seq != before;
            (commit, changed)
        };
        let mut handoff = self
            .handoff
            .lock()
            .map_err(|_| anyhow::anyhow!("the ground hand-off's lock is poisoned"))?;
        anyhow::ensure!(handoff.is_none(), "nav did not take the ground's last patch");
        *handoff = Some((patch, Arc::clone(&commit.version)));
        // A cost-only patch leaves the ground's version as it was: nothing
        // to publish.
        if let Some(out) = self.out.as_ref().filter(|_| changed) {
            out.publish(commit);
        }
        Ok(())
    }

    fn digest(&self) -> Option<u128> {
        // A panic mid-commit poisons the lock; the store is then whatever
        // that commit left, as the world's other state is.
        Some(self.store.lock().unwrap_or_else(|p| p.into_inner()).digest())
    }
}
