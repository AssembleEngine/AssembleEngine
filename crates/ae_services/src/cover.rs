//! `cover`: the world's [`Cover`] rows, the solids that stand still and stop
//! shots, as an index for the rays and the shots ([`crate::spatial`], which runs
//! after it and offers it).
//!
//! The rows are what there is: each tick it reads them all and makes the index
//! anew when they differ from those it was made of: one came, went, or sank
//! with its ground.

use ae_abi::engine::{COVER, DYING, POSITION};
use ae_abi::volume::{BOX, CYLINDER, ELLIPSOID, SPHERE};
use ae_sdk::nav::Position;
use ae_sdk::spatial::{Cover, Volume};
use ae_sim::host::{Chunk, HostCtx, HostDecl, HostSystem};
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

/// A row as it is: its entity and its columns.
type Row = (u64, Position, Cover);

pub(crate) struct Gather {
    bounds: Bounds,
    cell: f32,
    now: Option<Arc<Standing>>,
    /// The rows `now` is made of, in the query's order.
    rows: Vec<Row>,
}

impl Gather {
    pub fn new(bounds: Bounds, cell: f32) -> Self {
        Self {
            bounds,
            cell,
            now: None,
            rows: Vec::new(),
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
        let chunks: Vec<Chunk<'_>> = ctx.chunks().collect();
        let rows = || {
            chunks.iter().flat_map(|c| {
                // SAFETY: the query's columns, only read.
                let (p, s) = unsafe { (&*c.column::<Position>(0), &*c.column::<Cover>(1)) };
                c.entities.iter().zip(p).zip(s).map(|((&id, p), s)| (id, p, s))
            })
        };
        let same = |(a, b): ((u64, &Position, &Cover), &Row)| a.0 == b.0 && *a.1 == b.1 && *a.2 == b.2;
        let count: usize = chunks.iter().map(Chunk::len).sum();
        let now = match &self.now {
            // The rows themselves: to turn each into its solid costs far more.
            Some(now) if count == self.rows.len() && rows().zip(&self.rows).all(same) => Arc::clone(now),
            _ => {
                self.rows.clear();
                self.rows.extend(rows().map(|(id, p, c)| (id, *p, *c)));
                let given = self.rows.iter().map(|(id, p, c)| solid(*id, *p, c));
                let given = given.collect::<Result<Vec<Solid>>>()?;
                let ids: Vec<u64> = self.rows.iter().map(|r| r.0).collect();
                let mut solids = Solids::new(self.bounds, self.cell);
                solids.rebuild(&given, &ids);
                Arc::new(Standing(solids))
            }
        };
        drop(chunks);
        self.now = Some(Arc::clone(&now));
        ctx.share(now);
        Ok(())
    }
}
