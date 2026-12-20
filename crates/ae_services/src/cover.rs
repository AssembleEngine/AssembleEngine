//! `cover`: the world's [`Cover`] rows, the solids that stand still and stop
//! shots, as an index for the rays and the shots ([`crate::spatial`], which runs
//! after it and offers it).
//!
//! The rows are what there is: each tick it reads them all and makes the index
//! anew when they differ from the last. As nothing in it moves, that is when
//! one comes or goes.

use ae_abi::engine::{COVER, DYING, POSITION};
use ae_abi::volume::{BOX, CYLINDER, ELLIPSOID, SPHERE};
use ae_sdk::nav::Position;
use ae_sdk::spatial::{Cover, Volume};
use ae_sim::host::{HostCtx, HostDecl, HostSystem};
use ae_spatial::Bounds;
use ae_spatial::solid::{Solid, Solids, unit_quat};
use ae_store::Access;
use anyhow::{Context, Result, ensure};
use std::sync::Arc;

/// The system's name in `schedule!` (`host(cover)`).
pub const NAME: &str = "cover";

pub(crate) fn decl() -> HostDecl {
    let mut d = HostDecl::new(NAME);
    d.query = vec![
        (POSITION, Access::Read),
        (COVER, Access::Read),
        (DYING, Access::Without),
    ];
    d
}

/// The index, as `cover` shares it with the world's other host systems.
pub(crate) struct Standing(pub Solids);

pub(crate) struct Gather {
    bounds: Bounds,
    cell: f32,
    now: Option<Arc<Standing>>,
    solids: Vec<Solid>,
    ids: Vec<u64>,
    /// The last tick's; kept for their allocations.
    was: (Vec<Solid>, Vec<u64>),
}

impl Gather {
    pub fn new(bounds: Bounds, cell: f32) -> Self {
        Self {
            bounds,
            cell,
            now: None,
            solids: Vec::new(),
            ids: Vec::new(),
            was: Default::default(),
        }
    }
}

fn solid(id: u64, p: Position, c: &Cover) -> Result<Solid> {
    ensure!(
        matches!(c.shape, SPHERE | BOX | CYLINDER | ELLIPSOID),
        "cover {id:#x}: its shape is {}",
        c.shape
    );
    let volume = Volume {
        shape: c.shape,
        centre: c.centre,
        half: c.half,
    };
    crate::spatial::solid(p, 0.0, c.foot, unit_quat(c.rot), volume)
        .with_context(|| format!("cover {id:#x} at {p:?}, {}: not a place", c.foot))
}

impl HostSystem for Gather {
    /// Nothing: it reads every row each tick.
    fn save(&self) -> Result<Vec<u8>> {
        Ok(Vec::new())
    }
    fn load(&mut self, bytes: &[u8], _: &mut ae_sim::host::Shared) -> Result<()> {
        ensure!(bytes.is_empty(), "unexpected host state");
        Ok(())
    }

    fn run(&mut self, ctx: &mut HostCtx<'_>) -> Result<()> {
        std::mem::swap(&mut self.was.0, &mut self.solids);
        std::mem::swap(&mut self.was.1, &mut self.ids);
        self.solids.clear();
        self.ids.clear();
        for chunk in ctx.chunks() {
            // SAFETY: the query's columns, only read.
            let (positions, covers) = unsafe { (&*chunk.column::<Position>(0), &*chunk.column::<Cover>(1)) };
            for ((p, c), &id) in positions.iter().zip(covers).zip(chunk.entities) {
                self.solids.push(solid(id, *p, c)?);
                self.ids.push(id);
            }
        }
        let now = match &self.now {
            Some(now) if self.ids == self.was.1 && self.solids == self.was.0 => Arc::clone(now),
            _ => {
                let mut solids = Solids::new(self.bounds, self.cell);
                solids.rebuild(&self.solids, &self.ids);
                Arc::new(Standing(solids))
            }
        };
        self.now = Some(Arc::clone(&now));
        ctx.share(now);
        Ok(())
    }
}
