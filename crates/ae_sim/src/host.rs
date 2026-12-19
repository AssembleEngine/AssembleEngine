//! Host systems: native code that runs in the sim schedule beside the
//! module's systems.
//!
//! A module places them with `schedule!(.., host(nav), ..)`; a
//! [`HostPlugin`] given to the runtime provides them. Each declares what it
//! reads and writes exactly as a module system does, so the scheduler orders
//! it by the same conflict rules, and its commands and events are keyed by
//! its schedule position and merged with everyone else's. A host system runs
//! on the coordinating thread with the whole query at once, while the crew's
//! helpers start on the layer's module systems (which cannot conflict with
//! it); the thread then joins them. It may use its own threads inside.
//! `RuntimeConfig::overlap_hosts = false` runs it after them instead; results
//! are the same either way.
//!
//! Host state that is not in components (the nav service's bookkeeping)
//! enters the world digest through [`HostSystem::digest`].

use crate::command::{Command, CommandBuffer};
use crate::events::EventStore;
use crate::imports::{SchemaTables, WorldPtr};
use crate::schedule::Cadence;
use crate::schema::{ComponentDecl, Schema, component_record};
use crate::work::WorkRange;
use ae_store::{Access, ComponentId, EntityId, MAX_QUERY_TERMS};
use ae_wasm::GuestMemory;
use anyhow::{Context, Result, ensure};
use std::sync::Arc;

/// What a host system reads, writes and when it runs.
#[derive(Clone, Debug)]
pub struct HostDecl {
    pub name: String,
    /// Query terms (stable component ids). The system sees every matching
    /// row, in table order, each time it runs.
    pub query: Vec<(u64, Access)>,
    /// Components the system only creates (spawn or add commands), for
    /// ordering: they count as writes.
    pub creates: Vec<u64>,
    /// Singletons it writes in place ([`HostCtx::single_mut`]) or sets
    /// ([`HostCtx::set_single`]).
    pub singles: Vec<u64>,
    /// Components read on the query's rows where their table has them
    /// ([`Chunk::optional`]): reads for ordering, not query terms (a row
    /// without one still matches). One the module does not declare is
    /// simply absent.
    pub optional: Vec<u64>,
    pub emits: Vec<u64>,
    pub reads_events: Vec<u64>,
    /// Systems (module or host) that must run before this one.
    pub after: Vec<String>,
    /// Systems that must run before this one when the module schedules
    /// them: an `after` edge to each one it schedules, nothing for one it
    /// leaves out ([`HostDecl::after_edges`]). For an order a host system
    /// needs only beside another that a module may not have.
    pub after_scheduled: Vec<String>,
    /// Run after every system the module lists before this one, in a later
    /// layer: it sees the world as those left it, their spawns and despawns
    /// done.
    pub after_listed: bool,
    /// `EveryTick`, `Every` or `Once` (a host system sees whole tables, so
    /// `Staggered` is rejected).
    pub cadence: Cadence,
}

impl HostDecl {
    /// The system's `after` edges in a module whose scheduled systems
    /// `scheduled` names: [`Self::after`], then each of
    /// [`Self::after_scheduled`] it schedules (once).
    pub fn after_edges(&self, scheduled: impl Fn(&str) -> bool) -> Vec<String> {
        let mut after = self.after.clone();
        for name in &self.after_scheduled {
            if scheduled(name) && !after.contains(name) {
                after.push(name.clone());
            }
        }
        after
    }

    pub fn new(name: &str) -> Self {
        Self {
            name: name.into(),
            query: Vec::new(),
            creates: Vec::new(),
            singles: Vec::new(),
            optional: Vec::new(),
            emits: Vec::new(),
            reads_events: Vec::new(),
            after: Vec::new(),
            after_scheduled: Vec::new(),
            after_listed: false,
            cadence: Cadence::EveryTick,
        }
    }
}

/// Answers to `ae_query` ops that depend on the tick. A [`SpatialIndex`]
/// carries a host system's for every system that sees that index
/// (`spatial:rays`); the runtime has its own for stream systems
/// (`stream:spare`: any other system gets `ae_abi::query::MISSING`). Must
/// not panic on bad input: return an error (the module traps).
pub trait StreamAnswers: Send + Sync {
    /// The ops answered.
    fn ops(&self) -> Vec<u64>;
    /// Answer op `op` on `input` into `out`; returns the bytes written.
    fn answer(&self, op: u64, input: &[u8], out: &mut [u8]) -> Result<usize>;
}

/// Per-world inputs to [`HostPlugin::instantiate`].
#[derive(Clone, Copy, Debug)]
pub struct HostInit {
    /// The world's game parameter.
    pub param: u64,
    /// The world's second game parameter.
    pub param2: u64,
    /// Threads the world's ticks will use; host systems with their own
    /// thread pools size them by this. Results must not depend on it.
    pub workers: usize,
    /// The sim's ticks a second (`RuntimeConfig::tick_hz`).
    pub tick_hz: u32,
}

/// Provides host systems.
pub trait HostPlugin: Send + Sync {
    /// Every system this plugin can provide. Only those the module
    /// schedules run.
    fn systems(&self) -> Vec<HostDecl>;
    /// Check a scheduled system against the module's schema (layouts of the
    /// components it touches; see [`expect_component`]).
    fn check(&self, name: &str, schema: &Schema) -> Result<()>;
    /// Fresh state for one world: one system per name, in `names` order
    /// (the subset of [`Self::systems`] the module schedules). `schema` is
    /// the module's, with the data it declares for services
    /// ([`Schema::data`]).
    fn instantiate(&self, init: &HostInit, schema: &Schema, names: &[&str]) -> Result<Vec<Box<dyn HostSystem>>>;
    /// Names module systems can look up with `ae_lookup(scope, name)`:
    /// `(scope, name, value)` (see `ae_abi::lookup`). Content, so the same
    /// on every peer. Every plugin's names are published, whether the
    /// module schedules its systems or not.
    fn names(&self) -> Vec<(u64, u64, u32)> {
        Vec::new()
    }
    /// Ops module systems can call with `ae_query` (`ae_abi::query`): ids
    /// this plugin answers in [`Self::query`].
    fn queries(&self) -> Vec<u64> {
        Vec::new()
    }
    /// Answer op `op` on `input` into `out`; returns the bytes written. Must
    /// be a pure function of the content and the input (it runs on any
    /// worker, mid-system), and must not panic on bad input: return an
    /// error (the module traps).
    fn query(&self, op: u64, _input: &[u8], _out: &mut [u8]) -> Result<usize> {
        anyhow::bail!("query {op:#x} is not answered here")
    }
}

/// The second step of a host system's save ([`HostSystem::freeze`]): it
/// returns the state's bytes, on any thread.
pub type Frozen = Box<dyn FnOnce() -> Result<Vec<u8>> + Send>;

pub trait HostSystem: Send {
    /// A host must explicitly opt in, including systems with no persistent state.
    fn save(&self) -> Result<Vec<u8>> {
        anyhow::bail!("host snapshot unsupported")
    }
    /// A save in two steps, which is how a snapshot takes it. This call
    /// runs on the sim thread, between two ticks, and the game waits for
    /// it; what it returns runs later on another thread while the sim
    /// ticks on, and must give the bytes [`Self::save`] would have given
    /// here. A system with a large state keeps this step short: it encodes
    /// what the next tick may change and only takes hold of what nothing
    /// writes again (`host(nav)`). The default encodes everything now.
    fn freeze(&self) -> Result<Frozen> {
        let bytes = self.save()?;
        Ok(Box::new(move || Ok(bytes)))
    }
    /// Decode into a newly instantiated group of systems, recreating shared values.
    fn load(&mut self, _bytes: &[u8], _shared: &mut Shared) -> Result<()> {
        anyhow::bail!("host restore unsupported")
    }
    /// Publish external view changes only after the restore has succeeded.
    fn restored(&self) {}

    fn run(&mut self, ctx: &mut HostCtx<'_>) -> Result<()>;
    /// Hash of state kept outside components, if any; part of the world
    /// digest.
    fn digest(&self) -> Option<u128> {
        None
    }
}

/// Positions of bodies, rebuilt by a host system, queried by module systems
/// through `ae_spatial_radius`. Item `i` of the grid is `entities[i]`.
///
/// It may carry answers to `ae_query` ops computed from the same build
/// (`spatial:rays`): every system that sees this index may ask them, and
/// gets them from this build, as it gets the grid's.
pub struct SpatialIndex {
    pub grid: ae_spatial::Grid,
    pub entities: Vec<u64>,
    /// The ops [`Self::answers`] answers.
    pub ops: Vec<u64>,
    pub answers: Option<Arc<dyn StreamAnswers>>,
}

/// Values host systems hand each other within one world, by type
/// ([`HostCtx::share`]): state a plugin's systems keep outside components
/// that another plugin's systems read (the world's ground store). Not part
/// of the digest: what is in them is digested by its owner.
pub type Shared = std::collections::BTreeMap<std::any::TypeId, Arc<dyn std::any::Any + Send + Sync>>;

/// One table's rows of a host system's query.
pub struct Chunk<'a> {
    pub entities: &'a [u64],
    columns: [*mut u8; MAX_QUERY_TERMS],
    sizes: &'a [usize],
    world: WorldPtr,
    optional: &'a [u64],
}

impl Chunk<'_> {
    pub fn len(&self) -> usize {
        self.entities.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entities.is_empty()
    }

    /// Column of query term `term` as `T` (a `#[repr(C)]` mirror of the
    /// component, e.g. an `ae_sdk` type compiled natively).
    ///
    /// # Safety
    /// `T` must have the component's layout, and the caller must not hold
    /// two mutable views of one column at once. Writing a term declared
    /// `Read` breaks the schedule's guarantees.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn column<T: Copy>(&self, term: usize) -> &mut [T] {
        assert_eq!(
            size_of::<T>(),
            self.sizes[term],
            "column type does not match the component size"
        );
        assert!(
            (self.columns[term] as usize).is_multiple_of(align_of::<T>()),
            "misaligned column"
        );
        unsafe { std::slice::from_raw_parts_mut(self.columns[term].cast::<T>(), self.entities.len()) }
    }

    /// Optional component `component` (declared in
    /// [`HostDecl::optional`]) of these rows as `T`, if their table has
    /// it (and the module declares it).
    pub fn optional<T: Copy>(&self, component: u64) -> Option<&[T]> {
        assert!(
            self.optional.contains(&component),
            "component {component:#x} is not among the system's optional components"
        );
        let (&first, &last) = (self.entities.first()?, self.entities.last()?);
        // SAFETY: the pointer is the world the job was made from, which
        // nothing changes structurally while host systems run.
        let world = unsafe { self.world.get() };
        let id = ComponentId(component);
        // None: the module does not declare it.
        let size = world.component_size(id).ok()?;
        assert_eq!(size, size_of::<T>(), "optional type does not match the component size");
        let base = world.get_component(EntityId(first), id)?;
        // A chunk is one table's rows on one page: its columns are
        // contiguous, so the first row's place gives the rest.
        let end = world.get_component(EntityId(last), id);
        assert!(
            end == Some(base.wrapping_add((self.entities.len() - 1) * size)),
            "a chunk's optional column is not contiguous"
        );
        assert!((base as usize).is_multiple_of(align_of::<T>()), "misaligned column");
        // SAFETY: `len` rows of `size` bytes from `base`, in the world's
        // column; read only (the system declared the read, so no system of
        // its layer writes it).
        Some(unsafe { std::slice::from_raw_parts(base.cast::<T>(), self.entities.len()) })
    }
}

/// What a host system can see and do during one run.
pub struct HostCtx<'a> {
    pub tick: u64,
    pub param: u64,
    pub(crate) ranges: &'a [WorkRange],
    pub(crate) sizes: &'a [usize],
    pub(crate) memory: GuestMemory,
    pub(crate) events: &'a mut EventStore,
    pub(crate) reader: usize,
    pub(crate) reads: &'a [u64],
    pub(crate) emits: &'a [u64],
    pub(crate) commands: &'a mut CommandBuffer,
    pub(crate) ids: &'a SchemaTables,
    pub(crate) spatial: &'a mut Option<Arc<SpatialIndex>>,
    pub(crate) singles: &'a [u64],
    pub(crate) world: WorldPtr,
    pub(crate) optional: &'a [u64],
    pub(crate) shared: &'a mut Shared,
}

impl HostCtx<'_> {
    /// The query's rows, table by table.
    pub fn chunks(&self) -> impl Iterator<Item = Chunk<'_>> + '_ {
        self.ranges.iter().map(|r| {
            let mut columns = [std::ptr::null_mut(); MAX_QUERY_TERMS];
            for (t, c) in columns.iter_mut().enumerate().take(self.sizes.len()) {
                *c = self.memory.ptr(r.columns[t]);
            }
            let entities = if r.count == 0 {
                &[][..]
            } else {
                unsafe { std::slice::from_raw_parts(r.entities, r.count as usize) }
            };
            Chunk {
                entities,
                columns,
                sizes: self.sizes,
                world: self.world,
                optional: self.optional,
            }
        })
    }

    /// Rows the query matches.
    pub fn rows(&self) -> usize {
        self.ranges.iter().map(|r| r.count as usize).sum()
    }

    /// Every event of `stream` emitted since this system last ran, in key
    /// order. The stream must be in the system's `reads_events`.
    pub fn events<E: Copy>(&mut self, stream: u64) -> Result<Vec<E>> {
        ensure!(
            self.reads.contains(&stream),
            "host system reads stream {stream:#x} without declaring it"
        );
        let size = self.ids.streams.get(&stream).copied().context("unknown event stream")?;
        ensure!(
            size == size_of::<E>(),
            "event type of {} bytes for a stream of {size}",
            size_of::<E>()
        );
        let (bytes, count) = self.events.unseen(stream, self.reader);
        let out = (0..count as usize)
            .map(|k| unsafe { bytes.as_ptr().add(k * size).cast::<E>().read_unaligned() })
            .collect();
        self.events.mark_seen(stream, self.reader);
        Ok(out)
    }

    /// The bytes of singleton `id`, to write in place; `None` until it is
    /// set ([`Self::set_single`]). It must be in the system's `singles`.
    pub fn single_mut(&mut self, id: u64) -> Result<Option<&mut [u8]>> {
        let size = self.own_single(id)?;
        // SAFETY: the world the job was made from, which nothing changes
        // structurally while host systems run.
        let at = unsafe { self.world.get() }.single(ComponentId(id));
        // SAFETY: the singleton's `size` bytes; the system declared the
        // write, so no system of its layer reads or writes them, and the
        // borrow of `self` keeps this view the only one.
        Ok(at.map(|p| unsafe { std::slice::from_raw_parts_mut(p.cast_mut(), size) }))
    }

    /// Set singleton `id` (in the system's `singles`) to `value` when the
    /// system's layer is done.
    pub fn set_single(&mut self, id: u64, value: Vec<u8>) -> Result<()> {
        let size = self.own_single(id)?;
        ensure!(
            value.len() == size,
            "singleton {id:#x} is {size} bytes, got {}",
            value.len()
        );
        self.commands.push(Command::SetSingle(ComponentId(id), value))
    }

    /// The size of singleton `id`, which the system must declare.
    fn own_single(&self, id: u64) -> Result<usize> {
        ensure!(
            self.singles.contains(&id),
            "host system writes singleton {id:#x} without declaring it"
        );
        self.ids
            .singles
            .get(&id)
            .copied()
            .with_context(|| format!("no singleton {id:#x}"))
    }

    /// Spawn an entity with these components (stable id, value bytes).
    pub fn spawn(&mut self, components: &[(u64, &[u8])]) -> Result<()> {
        let mut c: Vec<(ComponentId, Vec<u8>)> = components
            .iter()
            .map(|&(id, bytes)| Ok((self.ids.component(id, Some(bytes.len()))?, bytes.to_vec())))
            .collect::<Result<_>>()?;
        c.sort_by_key(|(id, _)| *id);
        ensure!(c.windows(2).all(|w| w[0].0 != w[1].0), "spawn lists a component twice");
        self.commands.push(Command::Spawn(c))
    }

    /// Emit an event (the stream must be in the system's `emits`).
    pub fn emit(&mut self, stream: u64, bytes: &[u8]) -> Result<()> {
        ensure!(
            self.emits.contains(&stream),
            "host system emits stream {stream:#x} without declaring it"
        );
        ensure!(
            self.ids.streams.get(&stream) == Some(&bytes.len()),
            "event of {} bytes for stream {stream:#x}",
            bytes.len()
        );
        self.commands.push_events(stream, 1, bytes)
    }

    /// Replace the spatial index module systems query from now on.
    pub fn publish_spatial(&mut self, index: Arc<SpatialIndex>) {
        *self.spatial = Some(index);
    }

    /// The current spatial index; take it back to reuse its allocations
    /// (`Arc::try_unwrap` succeeds when no batch holds it).
    pub fn take_spatial(&mut self) -> Option<Arc<SpatialIndex>> {
        self.spatial.take()
    }

    /// Hand `value` to the world's other host systems ([`Self::shared`]),
    /// replacing the last value of its type. Who reads it when follows the
    /// schedule: a system that runs later in the tick sees it.
    pub fn share<T: std::any::Any + Send + Sync>(&mut self, value: Arc<T>) {
        self.shared.insert(std::any::TypeId::of::<T>(), value);
    }

    /// The value of type `T` a host system of this world shared last, if
    /// any.
    pub fn shared<T: std::any::Any + Send + Sync>(&self) -> Option<Arc<T>> {
        let value = Arc::clone(self.shared.get(&std::any::TypeId::of::<T>())?);
        value.downcast::<T>().ok()
    }
}

/// The bytes of a plain value (for [`HostCtx::spawn`] and [`HostCtx::emit`]).
pub fn bytes_of<T: Copy>(value: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts((value as *const T).cast::<u8>(), size_of::<T>()) }
}

/// Check that the module declares component (or event) `id` exactly as the
/// engine's own record says (`ae_sdk::Component::SCHEMA` compiled natively):
/// same name, size, alignment and fields.
pub fn expect_component(schema: &Schema, record: &[u8]) -> Result<ComponentDecl> {
    let ours = component_record(record)?;
    let theirs = schema
        .component(ours.id)
        .with_context(|| format!("the module does not declare `{}` (id {:#x})", ours.name, ours.id))?;
    ensure!(
        *theirs == ours,
        "the module's `{}` differs from the engine's: {theirs:?} vs {ours:?}",
        ours.name
    );
    Ok(ours)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schedule::{SystemDecl, compute};

    #[test]
    fn after_scheduled_is_an_edge_only_where_the_other_end_is_scheduled() {
        let mut d = HostDecl::new("spatial");
        d.after_scheduled = vec!["ground".into()];
        assert!(d.after_edges(|_| false).is_empty());
        assert_eq!(d.after_edges(|n| n == "ground"), ["ground"]);
        d.after = vec!["ground".into()];
        assert_eq!(d.after_edges(|_| true), ["ground"], "once");
        d.after.clear();
        // Listed before `ground`, `spatial` still runs after it, a layer
        // later; without `ground`, no edge (and no unknown system).
        let decl = |name: &str, after: Vec<String>| SystemDecl {
            name: name.into(),
            after,
            ..Default::default()
        };
        let systems = [
            decl("spatial", d.after_edges(|n| n == "spatial" || n == "ground")),
            decl("ground", Vec::new()),
        ];
        let s = compute(&systems).unwrap();
        assert_eq!(s.order, [1, 0]);
        assert!(s.layer_of[1] < s.layer_of[0]);
        assert!(compute(&[decl("spatial", d.after_edges(|n| n == "spatial"))]).is_ok());
    }
}
