//! `ground`: the world's ground, committed and carried as a digest part.
//!
//! [`NavPlugin`](crate::nav::NavPlugin) provides it beside `nav`; both hold
//! the one [`GroundStore`] its `instantiate` builds for a world. Each run:
//!
//! 1. turns the `TerrainEdit` and `TerrainCrater` events since its last run
//!    into one terrain patch (event order; a later edit of a cell wins; the
//!    craters after the edits), see [`terrain_patch`] and [`crater`];
//!    the corners under an `Obstacle` that holds its ground keep their
//!    height ([`held`]);
//! 2. commits the patch's ground part (heights, blocking, materials,
//!    craters) to the store, and hands `nav` the patch with the version
//!    that made, which nav's service queues for its repair (costs and
//!    overlays, onto that version);
//! 3. with a [`GroundOut`] ([`NavPlugin::ground`](crate::nav::NavPlugin)),
//!    publishes each commit that changed the ground: its version (shared,
//!    not copied) and rects.
//!
//! Each run also shares the store with the world's other host systems
//! ([`WorldGround`], `HostCtx::share`): `host(spatial)` takes the current
//! version from it for its segment queries.
//!
//! Its digest part is the store's ([`GroundStore::digest`]). `nav` runs
//! after it (an `after` edge), so the hand-off is within one tick, and a
//! module that schedules either must schedule both: `nav` takes its
//! terrain edits only from here.
//!
//! `ground_units` and `ground_fixed` (every tick, after `nav`) write each
//! row's [`Ground`](ae_sdk::nav::Ground): the ground under its `Position`
//! on the store's current version ([`ae_ground::sample`]). `ground_units`
//! takes the rows with a `NavAgent` (dying ones too) and samples what the
//! agent's movement class stands on: the water for a surface mover
//! ([`ae_ground::sample::surface`]), else the bed; `ground_fixed` the rows
//! without one (buildings), on the bed. A host query has no optional
//! terms, hence two systems. Each cuts its rows into slices of 512 and
//! samples them on the sim's pool (`Par::shared`); a row's sample
//! depends on its own position alone, so the split changes no bit.

use crate::nav::{crater, terrain_patch};
use ae_abi::engine::{DYING, GROUND, NAV_AGENT, OBSTACLE, POSITION, TERRAIN_CRATER, TERRAIN_EDIT};
use ae_ground::edit::Held;
use ae_ground::out::GroundOut;
use ae_ground::version::{GroundStore, GroundVersion};
use ae_nav::par::Par;
use ae_nav::terrain::TerrainPatch;
use ae_sdk::nav::{Ground as GroundRow, NavAgent, Obstacle, Position, TerrainCrater, TerrainEdit};
use ae_sim::host::{HostCtx, HostDecl, HostSystem};
use ae_store::Access;
use anyhow::Result;
use std::sync::{Arc, Mutex};

/// The system's name in `schedule!` (`host(ground)`).
pub const NAME: &str = "ground";
/// The sampler of rows with a `NavAgent` (`host(ground_units)`).
pub const UNITS: &str = "ground_units";
/// The sampler of rows without one (`host(ground_fixed)`).
pub const FIXED: &str = "ground_fixed";

/// A patch `ground` committed this tick and the version that made, for
/// `nav` to queue. `ground` fills it, `nav` empties it, in that order.
pub type Handoff = Arc<Mutex<Option<(TerrainPatch, Arc<GroundVersion>)>>>;

/// `ground`'s declaration: reads the terrain edit streams, and the rows that
/// hold the ground (in a module that has `Obstacle`s).
pub fn decl() -> HostDecl {
    let mut d = HostDecl::new(NAME);
    d.query = vec![(POSITION, Access::Read), (DYING, Access::Without)];
    d.optional = vec![OBSTACLE];
    d.reads_events = vec![TERRAIN_EDIT, TERRAIN_CRATER];
    d
}

/// `ground_units`' declaration: every row with a `Position`, a `NavAgent`
/// and a `Ground`, after `nav` (which moves them).
pub fn units_decl() -> HostDecl {
    let mut d = HostDecl::new(UNITS);
    d.query = vec![
        (POSITION, Access::Read),
        (NAV_AGENT, Access::Read),
        (GROUND, Access::Write),
    ];
    d.after = vec!["nav".into()];
    d
}

/// `ground_fixed`'s declaration: every row with a `Position` and a
/// `Ground` but no `NavAgent`, after `ground` (which commits the ground it
/// reads; nothing else orders the two).
pub fn fixed_decl() -> HostDecl {
    let mut d = HostDecl::new(FIXED);
    d.query = vec![
        (POSITION, Access::Read),
        (GROUND, Access::Write),
        (NAV_AGENT, Access::Without),
    ];
    d.after = vec![NAME.into()];
    d
}

/// Rows a slice of the samplers' work takes.
const SLICE: usize = 512;

/// One table's positions, movement classes (`ground_units` only) and ground.
type Table<'a> = (&'a [Position], Option<&'a [NavAgent]>, &'a mut [GroundRow]);

/// `ground_units` (`surface` per movement class: whether its units stand
/// on the water) or `ground_fixed` (`None`: every row on the bed).
pub struct Sampler {
    store: Arc<Mutex<GroundStore>>,
    cell_size: f32,
    surface: Option<Vec<bool>>,
    /// The sim's pool (`Par::shared`), which samples the rows in
    /// slices.
    par: Par,
}

impl Sampler {
    pub fn new(store: Arc<Mutex<GroundStore>>, cell_size: f32, surface: Option<Vec<bool>>, workers: usize) -> Self {
        Self {
            store,
            cell_size,
            surface,
            par: Par::shared(workers),
        }
    }
}

impl HostSystem for Sampler {
    fn save(&self) -> Result<Vec<u8>> {
        Ok(Vec::new())
    }
    fn load(&mut self, bytes: &[u8], _: &mut ae_sim::host::Shared) -> Result<()> {
        anyhow::ensure!(bytes.is_empty(), "unexpected host state");
        Ok(())
    }

    fn run(&mut self, ctx: &mut HostCtx<'_>) -> Result<()> {
        let _section = ae_profile::par::section("ground.sample", ctx.rows(), 1, true);
        let version = Arc::clone(
            self.store
                .lock()
                .map_err(|_| anyhow::anyhow!("the ground store's lock is poisoned"))?
                .current(),
        );
        let cell_size = self.cell_size;
        let to_row = |s: ae_ground::sample::Sample| GroundRow {
            y: s.y,
            nx: s.nx,
            nz: s.nz,
        };
        let surface = self.surface.as_deref();
        let chunks: Vec<_> = ctx.chunks().collect();
        let mut tables: Vec<Table> = chunks
            .iter()
            .map(|chunk| unsafe {
                match surface {
                    Some(_) => (
                        &*chunk.column::<Position>(0),
                        Some(&*chunk.column::<NavAgent>(1)),
                        chunk.column::<GroundRow>(2),
                    ),
                    None => (&*chunk.column::<Position>(0), None, chunk.column::<GroundRow>(1)),
                }
            })
            .collect();
        // Every table cut into slices of at most `SLICE` rows, sampled on the
        // pool in one go (the rows come in many small tables). Each row's
        // sample depends on its position and class alone, so the split cannot
        // change a bit.
        let slices: Vec<(&[Position], Option<&[NavAgent]>)> = tables
            .iter()
            .flat_map(|(positions, agents, _)| {
                positions
                    .chunks(SLICE)
                    .enumerate()
                    .map(move |(k, p)| (p, agents.map(|a| &a[k * SLICE..k * SLICE + p.len()])))
            })
            .collect();
        let sampled = self.par.install(|| {
            self.par.map(&slices, |&(positions, agents)| {
                positions
                    .iter()
                    .enumerate()
                    .map(|(k, p)| {
                        let on_water = match (surface, agents) {
                            (Some(surface), Some(agents)) => {
                                surface.get(agents[k].profile as usize).copied().unwrap_or(false)
                            }
                            _ => false,
                        };
                        to_row(match on_water {
                            true => ae_ground::sample::surface(&version, cell_size, p.x, p.y),
                            false => ae_ground::sample::bed(&version, cell_size, p.x, p.y),
                        })
                    })
                    .collect::<Vec<_>>()
            })
        });
        let columns = tables.iter_mut().flat_map(|(_, _, ground)| ground.chunks_mut(SLICE));
        for (column, rows) in columns.zip(sampled) {
            column.copy_from_slice(&rows);
        }
        Ok(())
    }
}

/// The world's ground store and its cell size, as `ground` shares it with
/// the world's other host systems (`HostCtx::shared`). Lock it only to take
/// the current version.
pub struct WorldGround {
    pub store: Arc<Mutex<GroundStore>>,
    pub cell_size: f32,
}

impl WorldGround {
    /// The store's current version.
    pub fn current(&self) -> Result<Arc<GroundVersion>> {
        Ok(Arc::clone(
            self.store
                .lock()
                .map_err(|_| anyhow::anyhow!("the ground store's lock is poisoned"))?
                .current(),
        ))
    }
}

/// `ground`: commits the tick's terrain edits to the world's store.
pub struct Ground {
    shared: Arc<WorldGround>,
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
            shared: Arc::new(WorldGround {
                store: Arc::clone(&store),
                cell_size,
            }),
            store,
            cell_size,
            cells,
            out,
            handoff,
        }
    }
}

/// The corners that `patch` may move and that stay as they are: those of
/// every cell that an obstacle which holds the ground touches. Found anew for
/// each commit, so what is gone holds nothing.
fn held(ctx: &HostCtx<'_>, patch: &TerrainPatch, cell_size: f32) -> Held {
    /// Cells a side of the blocks that sort the rows near the patch out.
    const BLOCK: i32 = 8;
    let blocks = |[x0, y0, x1, y1]: [i32; 4]| {
        let of = |c: i32| c.div_euclid(BLOCK);
        (of(y0)..=of(y1)).flat_map(move |y| (of(x0)..=of(x1)).map(move |x| (x, y)))
    };
    let mut held = Held::new();
    // The blocks with a corner that the patch may move: a cell has the
    // corners after it too.
    let moved = (patch.cells.iter().filter(|e| e.moves_corners()).map(|e| e.cells()))
        .chain(patch.craters.iter().map(|c| c.window));
    let mut near: Vec<(i32, i32)> = moved
        .flat_map(|(x0, y0, x1, y1)| blocks([x0 - 1, y0 - 1, x1, y1]))
        .collect();
    near.sort_unstable();
    near.dedup();
    if near.is_empty() {
        return held;
    }
    for chunk in ctx.chunks() {
        let Some(obstacles) = chunk.optional::<Obstacle>(OBSTACLE) else {
            continue;
        };
        // SAFETY: the query's first term, only read.
        let positions = unsafe { &*chunk.column::<Position>(0) };
        for ((p, o), &id) in positions.iter().zip(obstacles).zip(chunk.entities) {
            if o.holds == 0 {
                continue;
            }
            let shape = crate::obstacles::shape(id, p, o);
            let cell = |v: f32| ae_math::floor(v / cell_size) as i32;
            let at @ [x0, y0, x1, y1] = shape.bounds(0.0).map(cell);
            if !blocks(at).any(|b| near.binary_search(&b).is_ok()) {
                continue;
            }
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let side = |c: i32| c as f32 * cell_size;
                    if shape.touches([side(x), side(y), side(x + 1), side(y + 1)]) {
                        held.extend([(x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)]);
                    }
                }
            }
        }
    }
    held
}

impl HostSystem for Ground {
    fn save(&self) -> Result<Vec<u8>> {
        anyhow::ensure!(
            self.handoff.lock().unwrap().is_none(),
            "ground edit handoff in progress"
        );
        Ok(postcard::to_allocvec(&self.shared.current()?)?)
    }
    fn load(&mut self, bytes: &[u8], shared: &mut ae_sim::host::Shared) -> Result<()> {
        let version: GroundVersion = postcard::from_bytes(bytes)?;
        anyhow::ensure!(
            (version.cells_x, version.cells_y) == self.cells,
            "wrong ground dimensions"
        );
        *self.store.lock().unwrap() = GroundStore::new(Arc::new(version));
        shared.insert(std::any::TypeId::of::<WorldGround>(), self.shared.clone());
        Ok(())
    }
    fn restored(&self) {
        if let Some(out) = &self.out {
            out.restart(self.store.lock().unwrap().current().clone());
        }
    }

    fn run(&mut self, ctx: &mut HostCtx<'_>) -> Result<()> {
        let _section = ae_profile::par::section("ground.commit", 0, 1, true);
        ctx.share(Arc::clone(&self.shared));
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
        let held = held(ctx, &patch, self.cell_size);
        let (commit, changed) = {
            let mut store = self
                .store
                .lock()
                .map_err(|_| anyhow::anyhow!("the ground store's lock is poisoned"))?;
            let before = store.current().seq;
            let commit = store.commit_holding(&patch.cells, &patch.craters, &held);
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
