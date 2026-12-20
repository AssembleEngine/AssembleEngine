//! A sim module running a world: schema -> components, queries and
//! schedule; each tick runs the schedule layer by layer on the worker crew,
//! merging and applying commands and events at every layer end. Host
//! systems ([`crate::host`]) the module schedules run in their layer after
//! the module's systems, on the calling thread.
//!
//! A runtime can run several worlds one after another (e.g. the same game at
//! 1, 2, 4, 8 and 16 workers): each [`World`] takes its component columns'
//! pages from the runtime's page pool, gives them back when dropped, and
//! starts from the same empty state. Column addresses depend on what took
//! pages before; no result depends on an address.

use crate::command::{Applier, ApplyStats, Command, CommandKey, Sent, merge};
use crate::crew::{Batch, BatchSystem, Crew, Job, Lead, Worker, WorkerOut};
use crate::digest::StateHash;
use crate::events::{EventLog, EventStore};
use crate::host::{HostCtx, HostDecl, HostInit, HostPlugin, HostSystem, SpatialIndex, StreamAnswers};
use crate::imports::{self, GuestPages, SchemaTables, StreamQueries, StreamRequest, WorkerCtx, WorldPtr};
use crate::schedule::{self, Cadence, Mode, Schedule, SystemDecl};
use crate::schema::{ComponentDecl, FieldDecl, Schema, Slot};
use crate::work::{WorkRange, ranges};
use ae_abi::{EventSpan, MAX_EVENT_READS, MAX_TERMS, RUN_DESC_BYTES};
use ae_store::backend::{self, Query};
use ae_store::pages::PagePool;
use ae_store::{Access, ComponentId, Term};
use ae_wasm::guest::{self, GuestSpace};
use ae_wasm::{GuestMemory, InstanceSetBuilder, Metering, PAGE_BYTES, SimModule};

/// Pages of the guest memory's page pool: 4 KiB.
const POOL_PAGE_BYTES: usize = 4096;
use anyhow::{Context, Result, ensure};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

/// Where a module's coroutine slots are (`ae_abi::script`).
#[derive(Clone, Copy, Debug)]
struct ScriptArena {
    offset: u32,
    slot_bytes: u32,
    slots: u32,
    /// The component whose rows hold slots, and where in it the slot is.
    component: ComponentId,
    field: u32,
}

impl ScriptArena {
    fn len(&self) -> usize {
        self.slot_bytes as usize * self.slots as usize
    }
}

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
pub struct RuntimeConfig {
    /// Instances (and so the most workers a tick may use).
    pub max_workers: usize,
    /// Rows per work range; it divides a column page
    /// (`ae_store::backend::PAGE_ROWS`), so no range crosses a page.
    pub range_rows: usize,
    /// A parallel system with fewer rows than this in total runs as one
    /// job. Row counts are world state, so the choice is deterministic; it
    /// never changes results, only cost.
    pub parallel_min_rows: usize,
    /// The guest memory's size when created, in 64 KiB pages (at least
    /// [`RuntimeConfig::module_pages`]). On Windows it is committed at once; elsewhere untouched pages
    /// take no physical memory.
    pub memory_pages: u64,
    /// The size the guest memory may grow to, in pages; only the page pool
    /// grows it, as it hands out more. The module's maximum must allow it
    /// (sim guests link with `--max-memory=4294967296`).
    pub max_memory_pages: u64,
    /// The module's part of the memory, in pages from offset 0: its static
    /// data and stack, then a small region for wasi-libc's own malloc (its
    /// `sbrk`, which never passes this end). The page pool follows, up to
    /// one page below [`RuntimeConfig::max_memory_pages`]: the guest heap
    /// (`ae-sdk`'s allocator), the host's ranges (event staging, script
    /// slots, worker stacks) and every world's component columns.
    pub module_pages: u64,
    /// The most the guest heap may hold of the pool at once, in bytes
    /// (`None`: no limit beyond the pool's). With none, the heap and the
    /// columns share the pool first come, first served; a limit keeps a
    /// leaking system from starving the columns (its allocation fails
    /// instead).
    pub guest_heap_limit: Option<usize>,
    /// Per-layer event staging area in guest memory, in pages.
    pub event_pages: u64,
    pub stack_bytes: u32,
    /// Pages the pool sets aside before anything else, so every address in
    /// it is that much higher. Tests use it to check that no result depends
    /// on an address.
    #[doc(hidden)]
    pub pool_skew_pages: u64,
    pub metering: Metering,
    /// Run a layer's host systems on the coordinating thread while the
    /// crew's helpers start on its module systems, then join them
    /// (otherwise: module systems first, then host systems). Never changes
    /// results: commands and events are keyed by schedule position.
    pub overlap_hosts: bool,
    /// Ticks a second. Published to modules (`ae_abi::sim::TICK_HZ`) and
    /// host plugins ([`HostInit::tick_hz`]); a world's results depend on it.
    pub tick_hz: u32,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            max_workers: 1,
            range_rows: 1024,
            parallel_min_rows: 2048,
            memory_pages: 16384,
            max_memory_pages: 65536,
            module_pages: 256,
            guest_heap_limit: None,
            event_pages: 64,
            stack_bytes: ae_wasm::DEFAULT_STACK_BYTES,
            pool_skew_pages: 0,
            metering: Metering::None,
            overlap_hosts: true,
            tick_hz: 30,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// `schema.systems[i]`.
    Module(usize),
    /// `hosts[i]`.
    Host(usize),
}

struct SystemRt {
    name: Arc<str>,
    decl: SystemDecl,
    /// Leading `decl.terms` that are real query terms (a host system's
    /// `creates` follow them, for ordering only).
    query_len: usize,
    /// The singletons it names, in `decl.terms` right after the query's.
    singles: Vec<(u64, Access)>,
    /// Stable component ids of the readable query terms (no `Without`),
    /// and which are written.
    term_ids: Vec<u64>,
    write_mask: u32,
    kind: Kind,
}

/// A host system the module schedules, and the plugin that provides it.
struct HostSlot {
    plugin: usize,
    decl: HostDecl,
}

pub struct Runtime {
    identity: Arc<()>,
    module_bytes: Arc<[u8]>,
    module_hash: u128,
    schema_hash: u128,
    snapshot_check: std::sync::OnceLock<Result<(), String>>,
    owner_globals: Option<(u32, u32)>,
    at_boundary: bool,
    pub schema: Schema,
    /// Over all systems, module and host, in `schedule!` order (see
    /// [`Self::system_name`]).
    pub schedule: Schedule,
    systems: Vec<SystemRt>,
    hosts: Vec<HostSlot>,
    plugins: Vec<Arc<dyn HostPlugin>>,
    cfg: RuntimeConfig,
    memory: GuestMemory,
    shared: wasmtime::SharedMemory,
    /// Shared with the tick that runs on it.
    crew: Arc<Crew>,
    events_at: u32,
    /// The module's coroutine slot arena (`ae_abi::script`), if it declares one.
    scripts: Option<ScriptArena>,
    /// Per layer: a system of it writes the arena's component, so the rows
    /// that wait for a slot get one before it ([`Runtime::give_slots`]).
    gives_slots: Vec<bool>,
    events_len: usize,
    /// Profiler zone and `ae_profile::par` section name per layer.
    layer_labels: Vec<Arc<str>>,
    /// The guest memory past the module's part, in pages: the guest heap's,
    /// every world's component columns and the host's ranges.
    pool: Arc<PagePool>,
    /// The pool pages the guest heap holds (`ae-sdk`'s allocator).
    pages: Arc<GuestPages>,
    heap: Arc<guest::GuestHeap>,
    /// The process's channels to render (none: sends are dropped).
    channels: ae_store::channel::Channels,
    origin: snapshot::Origin,
}

/// What a [`Runtime::stream`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StreamStats {
    /// Rows copied into the frame.
    pub rows: usize,
    /// Requests the stream systems made.
    pub requests: usize,
    /// Stream system calls (one per work range).
    pub calls: u64,
}

/// Timing and counters of one tick.
#[derive(Clone, Debug, Default)]
pub struct TickStats {
    /// Running systems (guest calls), summed over layers.
    pub systems_ns: u64,
    /// Merging and applying commands and events.
    pub apply_ns: u64,
    /// Building work ranges and staging events.
    pub prepare_ns: u64,
    pub calls: u64,
    pub commands: u64,
    pub events: u64,
    pub apply: ApplyStats,
    /// Running host systems, summed.
    pub host_ns: u64,
    /// Guest fuel per system (runtime order), with fuel metering.
    pub fuel: Vec<u64>,
    /// Wall time per host system (runtime order; zero for module systems).
    pub host_system_ns: Vec<u64>,
    /// Commands of the tick's bundle appended to their streams, and dropped
    /// (unknown or non-command stream, wrong size).
    pub commands_in: u64,
    pub commands_dropped: u64,
}

pub struct World {
    identity: Arc<()>,
    /// Boxed: workers reach it through a pointer ([`WorldPtr`]) while the
    /// `World` may move between ticks.
    world: Box<backend::World>,
    tables: Arc<SchemaTables>,
    /// Query and terms per system (`None`: no query).
    queries: Vec<Option<(Query, Vec<Term>)>>,
    /// State of each host system (by host slot).
    hosts: Vec<Box<dyn HostSystem>>,
    spatial: Option<Arc<SpatialIndex>>,
    /// What the host systems hand each other (`HostCtx::share`).
    shared: crate::host::Shared,
    /// The tick whose stream host systems last ran, and their answers.
    streamed: Option<u64>,
    answers: Arc<StreamQueries>,
    /// View class the module declared for every component and shadow (a
    /// shadow has its component's) by id, for stream systems' archetype
    /// tables.
    view_classes: HashMap<u64, u32>,
    /// One single-term query per hashed component.
    hash_queries: Vec<(usize, Query, [Term; 1])>,
    /// The rows that hold script slots ([`ScriptArena`]).
    scripts: Option<(Query, [Term; 1])>,
    applier: Applier,
    events: EventStore,
    /// Workers its host systems sized their pools for.
    workers: usize,
    pub tick: u64,
    pub param: u64,
    pub param2: u64,
}

impl World {
    /// The workers its host systems sized their thread pools for: ticks
    /// asked for as many run on that pool, and for another count on a second
    /// one, with both sets of threads awake. A snapshot restored into the
    /// world keeps it.
    pub fn workers(&self) -> usize {
        self.workers
    }

    /// The spatial index a host system published last (`host(spatial)`),
    /// as a module system that runs after it sees it.
    pub fn spatial(&self) -> Option<Arc<SpatialIndex>> {
        self.spatial.clone()
    }
}

/// Digest of a world: total and per component (by name), plus held events.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Digest {
    pub total: u128,
    pub parts: Vec<(String, u128, u64)>,
}

impl Digest {
    /// Low 64 bits, for printing and pinning.
    pub fn short(&self) -> u64 {
        self.total as u64
    }
}

impl Runtime {
    pub fn new(wasm: &[u8], cfg: RuntimeConfig) -> Result<Self> {
        Self::with_hosts(wasm, cfg, Vec::new())
    }

    /// A runtime whose module may schedule host systems from `plugins`
    /// (the first plugin providing a name wins).
    pub fn with_hosts(wasm: &[u8], cfg: RuntimeConfig, plugins: Vec<Arc<dyn HostPlugin>>) -> Result<Self> {
        let schema = Schema::from_module(wasm)?;
        ensure!(
            cfg.max_workers >= 1 && cfg.range_rows >= 1 && cfg.tick_hz >= 1,
            "bad runtime config"
        );
        ensure!(
            backend::PAGE_ROWS.is_multiple_of(cfg.range_rows),
            "range_rows ({}) must divide the {} rows of a column page",
            cfg.range_rows,
            backend::PAGE_ROWS
        );
        let offered: Vec<Vec<HostDecl>> = plugins.iter().map(|p| p.systems()).collect();
        // The schedule only needs resource identity, so it is computed on
        // stable ids, once.
        let mut systems = Vec::new();
        let mut hosts = Vec::new();
        // Every system the module schedules, for host systems' `after`s
        // that hold only where their other end is scheduled.
        let scheduled: std::collections::BTreeSet<&str> = schema
            .order
            .iter()
            .map(|slot| match slot {
                Slot::Module(i) => schema.systems[*i].name.as_str(),
                Slot::Host(name) => name.as_str(),
            })
            .collect();
        for slot in &schema.order {
            match slot {
                Slot::Module(i) => {
                    let s = &schema.systems[*i];
                    // Singletons order like components, after the query's.
                    let terms: Vec<Term> = (s.terms.iter().chain(&s.singles))
                        .map(|&(id, access)| Term {
                            component: ComponentId(id),
                            access,
                        })
                        .collect();
                    let decl = SystemDecl {
                        name: s.name.clone(),
                        terms,
                        emits: s.emits.clone(),
                        reads_events: s.reads_events.clone(),
                        gets: s.gets.clone(),
                        after: s.after.clone(),
                        mode: s.mode,
                        cadence: s.cadence,
                    };
                    let readable: Vec<(u64, Access)> =
                        s.terms.iter().copied().filter(|t| t.1 != Access::Without).collect();
                    systems.push(SystemRt {
                        name: s.name.as_str().into(),
                        decl,
                        query_len: s.terms.len(),
                        term_ids: readable.iter().map(|t| t.0).collect(),
                        write_mask: write_mask(&readable),
                        singles: s.singles.clone(),
                        kind: Kind::Module(*i),
                    });
                }
                Slot::Host(name) => {
                    let (plugin, decl) = offered
                        .iter()
                        .enumerate()
                        .find_map(|(p, decls)| decls.iter().find(|d| d.name == *name).map(|d| (p, d.clone())))
                        .with_context(|| {
                            format!("the module schedules host system `{name}`, which no host plugin provides")
                        })?;
                    plugins[plugin]
                        .check(name, &schema)
                        .with_context(|| format!("host system `{name}`"))?;
                    decl.cadence.validate()?;
                    ensure!(
                        !decl.stream
                            || (decl.creates.is_empty()
                                && decl.emits.is_empty()
                                && decl.reads_events.is_empty()
                                && matches!(decl.cadence, Cadence::EveryTick)),
                        "stream host system `{name}` creates, emits, reads events or has a cadence; it only reads"
                    );
                    // The row filter is the SDK's (`run.rows()`); a host system sees whole tables.
                    ensure!(
                        !matches!(decl.cadence, Cadence::Staggered { .. }),
                        "host system `{name}`: staggered cadence is for module systems"
                    );
                    ensure!(
                        decl.query.len() <= MAX_TERMS && decl.reads_events.len() <= MAX_EVENT_READS,
                        "host system `{name}`: too many terms or streams"
                    );
                    // A `Without` term whose component the module does not
                    // declare is dropped: a NOT of a component nothing can
                    // have is always true.
                    let query: Vec<(u64, Access)> = decl
                        .query
                        .iter()
                        .copied()
                        .filter(|&(id, access)| access != Access::Without || schema.component(id).is_some())
                        .collect();
                    for &(id, _) in &query {
                        ensure!(
                            schema.component(id).is_some_and(|c| !c.event && !c.singleton),
                            "host system `{name}` queries component {id:#x}, which the module does not declare"
                        );
                    }
                    for &id in &decl.optional {
                        ensure!(
                            !decl.query.iter().any(|q| q.0 == id),
                            "host system `{name}` lists component {id:#x} as a query term and as optional"
                        );
                    }
                    // An optional component the module does not declare is
                    // never there: no read to order (`Chunk::optional` finds
                    // no column for it).
                    let optional_reads: Vec<u64> = decl
                        .optional
                        .iter()
                        .copied()
                        .filter(|&id| schema.component(id).is_some_and(|c| !c.event))
                        .collect();
                    for &id in decl.emits.iter().chain(&decl.reads_events) {
                        ensure!(
                            schema.component(id).is_some_and(|c| c.event),
                            "host system `{name}` uses event stream {id:#x}, which the module does not declare"
                        );
                    }
                    let mut terms: Vec<Term> = query
                        .iter()
                        .map(|&(id, access)| Term {
                            component: ComponentId(id),
                            access,
                        })
                        .collect();
                    // Created components order like writes (no query term).
                    terms.extend(
                        decl.creates
                            .iter()
                            .filter(|id| !query.iter().any(|q| q.0 == **id))
                            .map(|&id| Term {
                                component: ComponentId(id),
                                access: Access::Write,
                            }),
                    );
                    let sd = SystemDecl {
                        name: name.clone(),
                        terms,
                        emits: decl.emits.clone(),
                        reads_events: decl.reads_events.clone(),
                        // Optional components are read like `get`s: reads
                        // for ordering, not terms.
                        gets: optional_reads,
                        after: decl.after_edges(|n| scheduled.contains(n)),
                        mode: if decl.stream { Mode::Stream } else { Mode::Serial },
                        cadence: decl.cadence,
                    };
                    let readable: Vec<(u64, Access)> =
                        query.iter().copied().filter(|t| t.1 != Access::Without).collect();
                    systems.push(SystemRt {
                        name: name.as_str().into(),
                        decl: sd,
                        query_len: query.len(),
                        term_ids: readable.iter().map(|t| t.0).collect(),
                        write_mask: write_mask(&readable),
                        singles: Vec::new(),
                        kind: Kind::Host(hosts.len()),
                    });
                    hosts.push(HostSlot { plugin, decl });
                }
            }
        }
        let decls: Vec<SystemDecl> = systems.iter().map(|s| s.decl.clone()).collect();
        let schedule = schedule::compute(&decls)?;

        let module = SimModule::new(wasm, cfg.metering)?;
        ensure!(
            module.imports_func("env", "ae_pages_alloc"),
            "the sim module does not import env.ae_pages_alloc: its heap needs ae-sdk's allocator (build it against ae-sdk)"
        );
        let script_decl = match schema.data.get(ae_abi::script::DATA) {
            Some(d) => {
                ensure!(
                    d.len() >= ae_abi::script::DATA_BYTES,
                    "`{}` record is {} bytes (build the module against this engine's ae-sdk)",
                    ae_abi::script::DATA,
                    d.len()
                );
                let u32_at = |at: usize| ae_abi::get_u32(d, at);
                let (slot_bytes, slots, field) = (u32_at(0), u32_at(4), u32_at(16));
                let component = u32_at(8) as u64 | (u32_at(12) as u64) << 32;
                ensure!(
                    schema
                        .component(component)
                        .is_some_and(|c| !c.event && field.is_multiple_of(4) && c.align >= 4 && field + 4 <= c.size),
                    "the script slots' component {component:#x} has no slot field at {field}"
                );
                ensure!(
                    slot_bytes > 0 && slot_bytes.is_multiple_of(ae_abi::script::SLOT_ALIGN) && slots > 0,
                    "bad script slot arena: {slots} slots of {slot_bytes} bytes"
                );
                Some((slot_bytes, slots, ComponentId(component), field))
            }
            None => None,
        };
        // The layout: the module's part (static data, stack, libc's sbrk
        // region) up to `module_pages`, then one page pool for everything
        // else: the guest heap, the host's ranges (event staging, script
        // slots, worker stacks and scratch) and every world's component
        // columns. The pool grows the memory as its top passes the end;
        // nothing else does (no sim module contains `memory.grow`: its heap
        // takes pool pages, and libc's malloc `ae_sbrk`'s region).
        let (initial_pages, _) = module.memory_limits()?;
        ensure!(
            cfg.max_memory_pages.saturating_sub(cfg.module_pages + 1) > cfg.event_pages,
            "a memory of at most {} pages leaves no room after the module's {} pages",
            cfg.max_memory_pages,
            cfg.module_pages
        );
        let memory = module.new_memory_pages(cfg.memory_pages.max(cfg.module_pages), cfg.max_memory_pages)?;
        let space = GuestSpace::new(
            memory.clone(),
            guest::Layout {
                initial_pages,
                module_pages: cfg.module_pages,
                max_memory_pages: cfg.max_memory_pages,
                pool_page_bytes: POOL_PAGE_BYTES,
                heap_limit: cfg.guest_heap_limit,
            },
        )?;
        let ctx_memory = memory.clone();
        let shared = memory.clone();
        let (pool, heap, pages) = (space.pool.clone(), space.heap.clone(), space.pages.clone());
        let take = |bytes: u64, what: &str| space.take(bytes, what);
        if cfg.pool_skew_pages > 0 {
            // Held for the runtime's life: everything after starts higher.
            take(cfg.pool_skew_pages * POOL_PAGE_BYTES as u64, "the skew")?;
        }
        let events_at = take(cfg.event_pages * PAGE_BYTES, "event staging")?;
        let scripts = match script_decl {
            Some((slot_bytes, slots, component, field)) => Some(ScriptArena {
                offset: take(slot_bytes as u64 * slots as u64, "script slots")?,
                slot_bytes,
                slots,
                component,
                field,
            }),
            None => None,
        };
        let gives_slots = schedule
            .layers
            .iter()
            .map(|layer| {
                scripts.as_ref().is_some_and(|a| {
                    let writes = |t: &Term| t.component == a.component && t.access == Access::Write;
                    layer.iter().any(|&i| systems[i].decl.terms.iter().any(writes))
                })
            })
            .collect();
        let stacks = |bytes: u32| take(bytes as u64, "a worker's stack or TLS");
        let mut set = InstanceSetBuilder {
            module: &module,
            count: cfg.max_workers,
            stack_bytes: cfg.stack_bytes,
            link: &imports::link,
            alloc: Some(&stacks),
            data: &|_| {
                let mut ctx = WorkerCtx::new(ctx_memory.clone());
                ctx.heap = Some(heap.clone());
                ctx.pages = Some(pages.clone());
                ctx
            },
        }
        .build(memory, |_, _| Ok(()))?;
        let guest = set.guest_memory();
        let ids_cap = cfg.range_rows as u32;
        let mut scratch = Vec::new();
        for _ in 0..cfg.max_workers {
            let desc = take(RUN_DESC_BYTES as u64, "a worker's run descriptor")?;
            let ids_buf = take(ids_cap as u64 * 8, "a worker's entity ids")?;
            let table_buf = take(ae_abi::stream::TABLE_BYTES as u64, "a worker's stream table")?;
            scratch.push((desc, ids_buf, table_buf));
        }
        let mut workers = Vec::new();
        for (mut instance, (desc, ids_buf, table_buf)) in std::mem::take(&mut set.instances).into_iter().zip(scratch) {
            let funcs = schema
                .systems
                .iter()
                .map(|s| instance.func::<u32, ()>(&s.export()))
                .collect::<Result<_>>()?;
            workers.push(Worker {
                instance,
                funcs,
                desc,
                ids_buf,
                ids_cap,
                table_buf,
                metered: cfg.metering == Metering::Fuel,
            });
        }
        let owner = &mut workers[0].instance;
        let owner_globals = owner
            .global_i32("__tls_base")
            .ok()
            .zip(owner.global_i32("__stack_pointer").ok())
            .map(|(tls, stack)| (stack as u32, tls as u32));
        let crew = Arc::new(Crew::new(workers)?);
        let layer_labels = schedule
            .layers
            .iter()
            .enumerate()
            .map(|(k, l)| {
                Arc::from(format!(
                    "layer {k}: {}",
                    l.iter().map(|&i| &*systems[i].name).collect::<Vec<_>>().join(" ")
                ))
            })
            .collect();
        Ok(Self {
            identity: Arc::new(()),
            at_boundary: true,
            module_bytes: wasm.into(),
            module_hash: xxhash_rust::xxh3::xxh3_128(wasm),
            schema_hash: xxhash_rust::xxh3::xxh3_128(&crate::schema::custom_sections(wasm, ae_abi::SCHEMA_SECTION)?),
            snapshot_check: Default::default(),
            owner_globals,
            schema,
            schedule,
            systems,
            hosts,
            plugins,
            cfg,
            memory: guest,
            shared,
            crew,
            events_at,
            scripts,
            gives_slots,
            events_len: (cfg.event_pages * PAGE_BYTES) as usize,
            layer_labels,
            pool,
            pages,
            heap,
            channels: Default::default(),
            origin: Default::default(),
        })
    }

    /// What the worlds are made of besides the module and its parameters
    /// ([`snapshot::Origin`]): a snapshot carries it, and one that carries
    /// another is refused. Empty unless set.
    pub fn set_origin(&mut self, origin: snapshot::Origin) {
        self.origin = origin;
    }

    /// The channels the module's systems send on and its stream systems
    /// take turns on (`ae_abi::channel`). Sends on a channel not here are
    /// dropped; nothing of the sim depends on them.
    pub fn set_channels(&mut self, channels: ae_store::channel::Channels) {
        self.channels = channels;
    }

    /// Switch [`RuntimeConfig::overlap_hosts`] (results never change).
    pub fn set_overlap_hosts(&mut self, on: bool) {
        self.cfg.overlap_hosts = on;
    }

    /// Size of the shared guest memory, in bytes: [`RuntimeConfig::memory_pages`]
    /// at creation, more once worlds' columns needed it. Pages nothing
    /// touched take no physical memory (except on Windows).
    pub fn memory_bytes(&self) -> usize {
        self.shared.data_size()
    }

    /// Bytes of pool pages the guest heap holds (`ae-sdk`'s allocator; the
    /// blocks in use and those it keeps for reuse). wasi-libc's own malloc
    /// is apart, in the module's part.
    pub fn heap_bytes(&self) -> usize {
        self.pages.held()
    }

    /// The coroutine slot arena's bytes (`ae_abi::script`; empty when the
    /// module declares none). It belongs to the newest world: each new
    /// world zeroes it. Between ticks only: workers write it during one.
    pub fn script_slots(&self) -> &[u8] {
        match &self.scripts {
            Some(a) => unsafe { std::slice::from_raw_parts(self.memory.ptr(a.offset), a.len()) },
            None => &[],
        }
    }

    pub fn max_workers(&self) -> usize {
        self.crew.size()
    }

    /// Systems, module and host, in `schedule!` order: the indices of
    /// [`Self::schedule`] and of [`TickStats::fuel`].
    pub fn system_count(&self) -> usize {
        self.systems.len()
    }

    pub fn system_name(&self, i: usize) -> &str {
        &self.systems[i].name
    }

    pub fn is_host_system(&self, i: usize) -> bool {
        matches!(self.systems[i].kind, Kind::Host(_))
    }

    /// A fresh world at tick 0. `param` reaches every system call. Host
    /// systems size their own thread pools for the most workers.
    pub fn world(&self, param: u64) -> Result<World> {
        self.world_for(param, self.max_workers())
    }

    /// A fresh world whose host systems size their thread pools for
    /// `workers` (results never depend on it); no second parameter.
    pub fn world_for(&self, param: u64, workers: usize) -> Result<World> {
        self.world_with([param, 0], workers)
    }

    /// [`Self::world_for`] with both game parameters: `param2` reaches
    /// every system call too (`RunDesc::param2`), and the host plugins.
    pub fn world_with(&self, [param, param2]: [u64; 2], workers: usize) -> Result<World> {
        self.empty_world([param, param2], workers, true)
    }

    fn empty_world(&self, [param, param2]: [u64; 2], workers: usize, clear_slots: bool) -> Result<World> {
        let mut world = Box::new(backend::World::new(Box::new(self.pool.clone())));
        let mut ids = SchemaTables::default();
        // Components register under their stable ids, which are their ECS
        // ids too.
        for c in &self.schema.components {
            if c.event {
                ids.streams.insert(c.id, c.size as usize);
            } else {
                let id = world.register_component(&c.name, c.id, c.size, c.align)?;
                if c.interpolated {
                    world.register_shadow(id)?;
                }
                let sizes = match c.singleton {
                    true => &mut ids.singles,
                    false => &mut ids.components,
                };
                sizes.insert(c.id, c.size as usize);
            }
        }
        let mut emits = vec![Vec::new(); self.systems.len()];
        for (i, s) in self.systems.iter().enumerate() {
            emits[self.schedule.position[i] as usize] = s.decl.emits.clone();
        }
        ids.emits = emits;
        ids.names
            .insert((ae_abi::sim::SCOPE, ae_abi::sim::TICK_HZ), self.cfg.tick_hz);
        if let Some(a) = &self.scripts {
            // Every world starts with empty slots.
            if clear_slots {
                unsafe { std::ptr::write_bytes(self.memory.ptr(a.offset), 0, a.len()) };
            }
            use ae_abi::script::{BASE, SCOPE, SLOT_BYTES, SLOTS};
            ids.names.extend([
                ((SCOPE, BASE), a.offset),
                ((SCOPE, SLOT_BYTES), a.slot_bytes),
                ((SCOPE, SLOTS), a.slots),
            ]);
        }
        for plugin in &self.plugins {
            for (scope, name, value) in plugin.names() {
                ids.names.insert((scope, name), value);
            }
            for op in plugin.queries() {
                ids.queries.0.insert(op, plugin.clone());
            }
        }
        let mut queries = Vec::new();
        for s in &self.systems {
            // Query terms come first; a host system's `creates` follow them
            // for scheduling only.
            let query = &s.decl.terms[..s.query_len];
            if query.is_empty() {
                queries.push(None);
                continue;
            }
            let mut terms: Vec<Term> = query
                .iter()
                .map(|t| Term {
                    component: t.component,
                    access: t.access,
                })
                .collect();
            if s.decl.mode.is_stream() {
                // A stream system's interpolated terms bring their shadows
                // (read terms past the ones the guest sees), so a copy of
                // the component carries its `.prev` column too.
                let shadows: Vec<Term> = query
                    .iter()
                    .filter(|t| t.access == Access::Read)
                    .filter_map(|t| world.shadow_of(t.component))
                    .map(|component| Term {
                        component,
                        access: Access::Read,
                    })
                    .collect();
                terms.extend(shadows);
                let used = terms.len() + s.singles.len();
                ensure!(
                    used <= MAX_TERMS,
                    "stream system `{}`: {used} terms with its shadows and singletons (at most {MAX_TERMS})",
                    s.name
                );
            }
            queries.push(Some((world.create_query(&terms)?, terms)));
        }
        let mut hash_queries = Vec::new();
        for (i, c) in self.schema.components.iter().enumerate() {
            if !c.event && !c.singleton && c.fields.iter().any(|f| f.hashed()) {
                let terms = [Term {
                    component: ComponentId(c.id),
                    access: Access::Read,
                }];
                hash_queries.push((i, world.create_query(&terms)?, terms));
            }
        }
        let scripts = match &self.scripts {
            Some(a) => {
                let terms = [Term {
                    component: a.component,
                    access: Access::Write,
                }];
                Some((world.create_query(&terms)?, terms))
            }
            None => None,
        };
        let mut events = EventStore::default();
        for c in self.schema.components.iter().filter(|c| c.event) {
            events.declare(c.id, c.size as usize);
        }
        for (i, s) in self.systems.iter().enumerate() {
            for &stream in &s.decl.reads_events {
                events.add_reader(stream, i)?;
            }
        }
        let init = HostInit {
            param,
            param2,
            workers,
            tick_hz: self.cfg.tick_hz,
        };
        let mut hosts: Vec<Option<Box<dyn HostSystem>>> = (0..self.hosts.len()).map(|_| None).collect();
        for (p, plugin) in self.plugins.iter().enumerate() {
            let mine: Vec<usize> = (0..self.hosts.len()).filter(|&h| self.hosts[h].plugin == p).collect();
            if mine.is_empty() {
                continue;
            }
            let names: Vec<&str> = mine.iter().map(|&h| self.hosts[h].decl.name.as_str()).collect();
            let made = plugin.instantiate(&init, &self.schema, &names)?;
            ensure!(
                made.len() == mine.len(),
                "host plugin made {} systems for {} names",
                made.len(),
                mine.len()
            );
            for (h, system) in mine.into_iter().zip(made) {
                hosts[h] = Some(system);
            }
        }
        let hosts = hosts
            .into_iter()
            .map(|h| h.expect("every host slot has a plugin"))
            .collect();
        let mut view_classes = HashMap::new();
        for c in self.schema.components.iter().filter(|c| !c.event) {
            view_classes.insert(c.id, c.view);
            if let Some(shadow) = world.shadow_of(ComponentId(c.id)) {
                view_classes.insert(shadow.0, c.view);
            }
        }
        Ok(World {
            identity: self.identity.clone(),
            world,
            tables: Arc::new(ids),
            queries,
            hash_queries,
            scripts,
            hosts,
            spatial: None,
            shared: Default::default(),
            streamed: None,
            answers: Arc::default(),
            view_classes,
            applier: Applier,
            events,
            workers,
            tick: 0,
            param,
            param2,
        })
    }

    /// Run one tick on `workers` workers.
    pub fn tick(&mut self, w: &mut World, workers: usize) -> Result<TickStats> {
        let tick = w.tick;
        self.tick_with(w, workers, &crate::input::TickBundle::new(tick))
    }

    /// Whether players may send commands on `stream`.
    pub fn is_command_stream(&self, stream: u64) -> bool {
        self.schema.component(stream).is_some_and(|c| c.sender.is_some())
    }

    /// One tick with the players' commands for it (`bundle.tick` must be the
    /// world's tick): valid commands are appended to their event streams
    /// before the first layer, in bundle order; invalid ones are dropped and
    /// counted, identically on every peer. Each one's sender field says which
    /// player sent it, whatever its bytes said.
    ///
    /// It runs on a thread of the sim's pool while the caller waits.
    pub fn tick_with(&mut self, w: &mut World, workers: usize, bundle: &crate::input::TickBundle) -> Result<TickStats> {
        let crew = self.crew.clone();
        self.at_boundary = false;
        let result = crew.lead(workers, |crew| self.tick_on(crew, w, bundle));
        self.at_boundary = result.is_ok();
        result
    }

    fn tick_on(&mut self, crew: &Lead, w: &mut World, bundle: &crate::input::TickBundle) -> Result<TickStats> {
        ae_profile::zone!("sim_tick");
        let tick = w.tick;
        ensure!(bundle.tick == tick, "a bundle for tick {} at tick {tick}", bundle.tick);
        let mut stats = TickStats {
            fuel: vec![0; self.systems.len()],
            host_system_ns: vec![0; self.systems.len()],
            ..Default::default()
        };
        // Interpolated components' shadows take the values the last tick
        // ended with, before anything moves.
        w.world.snapshot_shadows();
        if !bundle.commands.is_empty() {
            let mut accepted = EventLog::default();
            for (seq, c) in bundle.commands.iter().enumerate() {
                let sender = (self.schema.component(c.stream))
                    .filter(|d| d.size as usize == c.bytes.len())
                    .and_then(|d| d.sender);
                if let Some(at) = sender {
                    let mut bytes = c.bytes.clone();
                    bytes[at as usize..][..4].copy_from_slice(&c.player.to_le_bytes());
                    // In bundle order, whoever sent it.
                    let key = CommandKey {
                        system: u32::MAX,
                        range: 0,
                        seq: seq as u32,
                    };
                    accepted.push(key, c.stream, 1, &bytes);
                } else {
                    stats.commands_dropped += 1;
                }
            }
            stats.commands_in = w.events.append(&[accepted])?;
        }
        if tick == 1 {
            for (i, s) in self.systems.iter().enumerate() {
                if s.decl.cadence == Cadence::Once {
                    w.events.retire(i);
                }
            }
        }
        for layer in 0..self.schedule.layers.len() {
            let _layer = ae_profile::zone_dyn(&self.layer_labels[layer]);
            let started = Instant::now();
            if self.gives_slots[layer] {
                self.give_slots(w)
                    .with_context(|| format!("tick {tick}, layer {layer}"))?;
            }
            let batch = {
                ae_profile::zone!("prepare");
                self.prepare(w, layer, tick)?
            };
            stats.prepare_ns += started.elapsed().as_nanos() as u64;
            let hosts: Vec<usize> = self.schedule.layers[layer]
                .iter()
                .copied()
                .filter(|&i| {
                    matches!(self.systems[i].kind, Kind::Host(_)) && self.systems[i].decl.cadence.runs_on(tick)
                })
                .collect();
            if batch.is_none() && hosts.is_empty() {
                continue;
            }
            let mut commands = Vec::new();
            let mut events: Vec<EventLog> = Vec::new();
            let mut sends: Vec<Sent> = Vec::new();
            // Host systems' queries are read here, on the coordinating
            // thread; their runs then touch only their own rows, which no
            // module system of the layer writes.
            let jobs: Vec<HostJob> = hosts.iter().map(|&i| self.host_job(w, i)).collect::<Result<_>>()?;
            let (crew_outs, host_outs) = {
                let World {
                    world,
                    hosts: states,
                    events: store,
                    tables: ids,
                    spatial,
                    shared,
                    param,
                    ..
                } = &mut *w;
                let (memory, param) = (self.memory, *param);
                let world = WorldPtr(&**world);
                let run = move || run_hosts(jobs, memory, tick, param, states, store, ids, spatial, world, shared);
                match batch {
                    None => (None, run()),
                    Some(batch) => {
                        let index_of: Vec<usize> = batch.systems.iter().map(|s| s.index).collect();
                        let started = Instant::now();
                        let (outs, host_outs) = if self.cfg.overlap_hosts {
                            // The helpers start the batch while this thread
                            // runs the host systems, then joins them.
                            let (outs, host_outs) =
                                crew.run_beside(Arc::new(batch), Some(self.layer_labels[layer].clone()), run);
                            // Module-system time beyond the host systems'.
                            let host: u64 = host_outs.as_ref().map(|h| h.iter().map(|o| o.2).sum()).unwrap_or(0);
                            stats.systems_ns += (started.elapsed().as_nanos() as u64).saturating_sub(host);
                            (outs, host_outs)
                        } else {
                            let outs = crew.run(Arc::new(batch), Some(self.layer_labels[layer].clone()));
                            stats.systems_ns += started.elapsed().as_nanos() as u64;
                            (outs, run())
                        };
                        (Some((index_of, outs)), host_outs)
                    }
                }
            };
            if let Some((index_of, outs)) = crew_outs {
                for out in outs {
                    let WorkerOut {
                        commands: c,
                        events: e,
                        sends: m,
                        fuel,
                        calls,
                        error,
                        stream: _,
                        parts: _,
                        busy_ns: _,
                        running: _,
                    } = out;
                    if let Some(error) = error {
                        return Err(error.context(format!("tick {tick}, layer {layer}")));
                    }
                    commands.push(c);
                    events.push(e);
                    sends.extend(m);
                    stats.calls += calls;
                    for (k, f) in fuel.into_iter().enumerate() {
                        stats.fuel[index_of[k]] += f;
                    }
                }
            }
            for (i, (c, e), ns) in host_outs.with_context(|| format!("tick {tick}, layer {layer}"))? {
                stats.host_ns += ns;
                stats.host_system_ns[i] += ns;
                stats.calls += 1;
                commands.push(c);
                events.push(e);
            }

            ae_profile::zone!("merge_apply");
            let started = Instant::now();
            let commands: Vec<(CommandKey, Command)> = merge(commands)?;
            stats.commands += commands.len() as u64;
            let applied = w.applier.apply(&mut w.world, &commands)?;
            add_stats(&mut stats.apply, &applied);
            stats.events += w.events.append(&events)?;
            if !sends.is_empty() {
                sends.sort_unstable_by_key(|(key, channel, _)| (*key, *channel));
                ensure!(
                    sends.windows(2).all(|p| p[0].0 != p[1].0),
                    "duplicate channel send key: a work range ran twice"
                );
                for (_, channel, bytes) in &sends {
                    if let Some(c) = self.channels.get(*channel) {
                        c.send([bytes.as_slice()]);
                    }
                }
            }
            stats.apply_ns += started.elapsed().as_nanos() as u64;
        }
        w.events.prune();
        w.tick += 1;
        ae_profile::plot!("sim commands", stats.commands);
        ae_profile::plot!("sim events", stats.events);
        ae_profile::frame_mark!("sim");
        Ok(stats)
    }

    /// Give every script row that waits for a slot one (`ae_abi::script`):
    /// the lowest free ones, in the order of the rows' entities. The slots in
    /// use are read from the rows each time, so there is no other state, and
    /// a slot is free once its row is gone, whatever removed it.
    fn give_slots(&self, w: &mut World) -> Result<()> {
        use ae_abi::script::{RELEASED, UNASSIGNED};
        let (Some(arena), Some((query, terms))) = (&self.scripts, &w.scripts) else {
            return Ok(());
        };
        let mut used = vec![0u64; (arena.slots as usize).div_ceil(64)];
        let mut waiting: Vec<(u64, *mut u32)> = Vec::new();
        let size = w.world.component_size(arena.component)?;
        // SAFETY: between layers nothing else reads or writes the columns;
        // the field lies inside the component, aligned (checked at load).
        unsafe {
            w.world.for_each_chunk(*query, terms, |chunk| {
                let ids = std::slice::from_raw_parts(chunk.entities, chunk.count);
                for (r, &id) in ids.iter().enumerate() {
                    let field = chunk.fields[0].add(r * size + arena.field as usize).cast::<u32>();
                    match *field {
                        UNASSIGNED => waiting.push((id, field)),
                        RELEASED => {}
                        n => {
                            let k = n as usize - 1;
                            ensure!(
                                k < arena.slots as usize,
                                "entity {id:#x} has script slot {k} of {}",
                                arena.slots
                            );
                            let bit = 1u64 << (k % 64);
                            ensure!(
                                used[k / 64] & bit == 0,
                                "entity {id:#x} has script slot {k}, which another has too (a copied component?)"
                            );
                            used[k / 64] |= bit;
                        }
                    }
                }
                Ok(())
            })?;
        }
        waiting.sort_unstable_by_key(|w| w.0);
        let mut word = 0;
        for &(id, field) in &waiting {
            while word < used.len() && used[word] == u64::MAX {
                word += 1;
            }
            let k = word * 64 + used.get(word).map_or(0, |u| u.trailing_ones() as usize);
            ensure!(
                k < arena.slots as usize,
                "no script slot for entity {id:#x}: all {} are in use (raise the module's `script_slots!`)",
                arena.slots
            );
            used[word] |= 1 << (k % 64);
            // SAFETY: as above; the pointers are from this call's walk.
            unsafe { *field = k as u32 + 1 };
        }
        Ok(())
    }

    /// Tell a system where the singletons it names are: their ids and
    /// addresses (0: the world has none) go in the slots from `first`, in
    /// each of its ranges. The written ones' bits.
    fn place_singles(
        &self,
        w: &World,
        s: &SystemRt,
        first: usize,
        term_ids: &mut [u64; MAX_TERMS],
        ranges: &mut [WorkRange],
    ) -> Result<u32> {
        let mut written = 0;
        for (slot, &(id, access)) in (first..).zip(&s.singles) {
            let at = match w.world.single(ComponentId(id)) {
                Some(p) => {
                    ensure!(self.pool.contains(p), "a singleton is outside the page pool");
                    self.memory.offset(p)
                }
                None => 0,
            };
            term_ids[slot] = id;
            ranges.iter_mut().for_each(|r| r.columns[slot] = at);
            written |= ((access == Access::Write) as u32) << slot;
        }
        Ok(written)
    }

    /// Work ranges, staged events and jobs of one layer; `None` if no
    /// system of the layer runs this tick.
    fn prepare(&self, w: &mut World, layer: usize, tick: u64) -> Result<Option<Batch>> {
        let mut systems = Vec::new();
        let mut jobs = Vec::new();
        let mut staged = 0usize;
        for &i in &self.schedule.layers[layer] {
            let s = &self.systems[i];
            let Kind::Module(module) = s.kind else { continue };
            if !s.decl.cadence.runs_on(tick) {
                continue;
            }
            let mut ranges: Vec<WorkRange> = match &w.queries[i] {
                Some((q, terms)) => ranges(&w.world, *q, terms, self.cfg.range_rows, self.memory, &self.pool)?,
                None => vec![WorkRange {
                    index: 0,
                    entities: std::ptr::null(),
                    count: 0,
                    columns: [0; MAX_TERMS],
                }],
            };
            let mut events = [EventSpan::default(); MAX_EVENT_READS];
            for (k, &stream) in s.decl.reads_events.iter().enumerate() {
                let (bytes, count) = w.events.unseen(stream, i);
                ensure!(
                    staged + bytes.len() <= self.events_len,
                    "events of one layer exceed the {}-byte staging area",
                    self.events_len
                );
                let at = self.events_at + staged as u32;
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.memory.ptr(at), bytes.len()) };
                staged = (staged + bytes.len()).next_multiple_of(16);
                events[k] = EventSpan { stream, ptr: at, count };
                w.events.mark_seen(stream, i);
            }
            let rows: usize = ranges.iter().map(|r| r.count as usize).sum();
            let index = systems.len();
            if s.decl.mode == Mode::Serial || rows < self.cfg.parallel_min_rows {
                if !ranges.is_empty() {
                    jobs.push(Job {
                        system: index,
                        first: 0,
                        end: ranges.len(),
                    });
                }
            } else {
                jobs.extend((0..ranges.len()).map(|r| Job {
                    system: index,
                    first: r,
                    end: r + 1,
                }));
            }
            let mut term_ids = [0u64; MAX_TERMS];
            term_ids[..s.term_ids.len()].copy_from_slice(&s.term_ids);
            let singles = self.place_singles(w, s, s.term_ids.len(), &mut term_ids, &mut ranges)?;
            systems.push(BatchSystem {
                name: s.name.clone(),
                index: i,
                module,
                position: self.schedule.position[i],
                term_count: s.term_ids.len() as u32,
                term_ids,
                write_mask: s.write_mask | singles,
                stagger: s.decl.cadence.stagger(tick),
                events,
                event_count: s.decl.reads_events.len() as u32,
                gets: {
                    let mut gets = [0; ae_abi::MAX_GETS];
                    gets[..s.decl.gets.len()].copy_from_slice(&s.decl.gets);
                    gets
                },
                get_count: s.decl.gets.len() as u32,
                ranges,
                serial_stream: false,
                stream_tables: Vec::new(),
            });
        }
        if systems.is_empty() {
            return Ok(None);
        }
        Ok(Some(Batch::new(
            systems,
            jobs,
            tick,
            [w.param, w.param2],
            w.tables.clone(),
            self.memory,
            w.spatial.clone(),
            WorldPtr(&*w.world),
        )))
    }

    /// The components a render world for this module registers
    /// ([`Schema::render_components`]).
    pub fn render_components(&self) -> Vec<ae_store::render::RenderComponent> {
        self.schema.render_components()
    }

    /// Run the module's stream systems (`Mode::is_stream`) for `observer`
    /// against `w` as it is (between ticks), on up to `workers` workers,
    /// and copy the rows they ask for into `frame`: the parallel ones
    /// together, then each serial one. The frame takes the rows by system
    /// and range ([`crate::stream`]), so it does not depend on the worker
    /// count. Nothing of the sim changes: a stream system that issues
    /// commands or events is an error.
    ///
    /// The stream host systems run first, once a tick (on the tick's first
    /// stream, whatever the observer), and their answers serve every
    /// observer's stream systems until the next tick.
    pub fn stream(
        &mut self,
        w: &mut World,
        observer: u32,
        workers: usize,
        frame: &mut ae_store::render::Frame<'_>,
    ) -> Result<StreamStats> {
        let crew = self.crew.clone();
        crew.lead(workers, |crew| self.stream_on(crew, w, observer, frame))
    }

    fn stream_on(
        &mut self,
        crew: &Lead,
        w: &mut World,
        observer: u32,
        frame: &mut ae_store::render::Frame<'_>,
    ) -> Result<StreamStats> {
        ae_profile::zone!("sim_stream");
        if w.streamed != Some(w.tick) {
            self.stream_hosts(w)?;
        }
        let w = &*w;
        let mut stats = StreamStats::default();
        let of = |mode: Mode| -> Vec<usize> {
            let is = |s: &SystemRt| matches!(s.kind, Kind::Module(_)) && s.decl.mode == mode;
            (0..self.systems.len()).filter(|&i| is(&self.systems[i])).collect()
        };
        let (parallel, serial) = (of(Mode::Stream), of(Mode::StreamSerial));
        for group in std::iter::once(parallel.as_slice()).chain(serial.chunks(1)) {
            if !group.is_empty() {
                self.stream_group(crew, w, group, observer, frame, &mut stats)?;
            }
        }
        Ok(stats)
    }

    /// [`Self::stream`] for the stream systems `group`, which run at once.
    fn stream_group(
        &self,
        crew: &Lead,
        w: &World,
        group: &[usize],
        observer: u32,
        frame: &mut ae_store::render::Frame<'_>,
        stats: &mut StreamStats,
    ) -> Result<()> {
        let (mut systems, mut jobs) = (Vec::new(), Vec::new());
        for &i in group {
            let system = self.stream_system(w, i)?;
            let (index, ranges) = (systems.len(), system.ranges.len());
            let rows: usize = system.ranges.iter().map(|r| r.count as usize).sum();
            // Ranges a job, as in a tick's layer.
            let step = if system.serial_stream || rows < self.cfg.parallel_min_rows {
                ranges.max(1)
            } else {
                1
            };
            jobs.extend((0..ranges).step_by(step).map(|first| Job {
                system: index,
                first,
                end: (first + step).min(ranges),
            }));
            systems.push(system);
        }
        let names = systems.iter().map(|s| &*s.name).collect::<Vec<_>>().join(" ");
        let label = ae_profile::par::enabled().then(|| Arc::from(format!("stream: {names}")));
        let mut batch = Batch::new(
            systems,
            jobs,
            w.tick,
            [w.param, w.param2],
            w.tables.clone(),
            self.memory,
            w.spatial.clone(),
            WorldPtr(&*w.world),
        );
        batch.stream = Some((observer, w.answers.clone(), self.channels.clone()));
        let (mut parts, mut requests) = (Vec::new(), Vec::new());
        let mut failed = None;
        for out in crew.run(Arc::new(batch), label) {
            if out.error.is_some() {
                failed = failed.or(out.error);
                continue;
            }
            ensure!(
                out.commands.is_empty() && out.events.is_empty(),
                "a stream system of `{names}` issued commands or events; a stream system only reads"
            );
            stats.calls += out.calls;
            parts.extend(out.parts);
            requests.extend(out.stream);
        }
        if let Some(error) = failed {
            return Err(error.context(format!("stream systems `{names}`")));
        }
        // One call's keep their order: the sorts are stable, and one worker
        // made them.
        parts.sort_by_key(|p| p.0);
        requests.sort_by_key(|r| r.0);
        let parts = parts.into_iter().map(|(_, part)| part).collect();
        let mut together = |fill| crew.fill(fill);
        // SAFETY: the sim's memory, whose columns nothing has written since
        // the systems ran.
        stats.rows += unsafe { crate::stream::place(frame, &mut together, self.memory.ptr(0), parts) }
            .with_context(|| format!("stream systems `{names}`"))?;
        for (_, request) in requests {
            stats.requests += 1;
            match request {
                StreamRequest::Row { entity, values } => {
                    let values: Vec<(ComponentId, &[u8])> =
                        values.iter().map(|(c, bytes)| (*c, bytes.as_slice())).collect();
                    stats.rows += 1;
                    frame.push(entity, &values)
                }
                StreamRequest::Single { component, value } => frame.set_single(component, &value),
            }
            .with_context(|| format!("stream systems `{names}`"))?;
        }
        Ok(())
    }

    /// Stream system `i` as the crew runs it: its ranges and their
    /// archetypes' tables.
    fn stream_system(&self, w: &World, i: usize) -> Result<BatchSystem> {
        let s = &self.systems[i];
        let Kind::Module(module) = s.kind else {
            anyhow::bail!("`{}` is a host system", s.name)
        };
        let mut ranges: Vec<WorkRange> = match &w.queries[i] {
            Some((q, terms)) => ranges(&w.world, *q, terms, self.cfg.range_rows, self.memory, &self.pool)?,
            None => vec![WorkRange {
                index: 0,
                entities: std::ptr::null(),
                count: 0,
                columns: [0; MAX_TERMS],
            }],
        };
        let mut term_ids = [0u64; MAX_TERMS];
        term_ids[..s.term_ids.len()].copy_from_slice(&s.term_ids);
        // The shadows' ids follow the guest's terms (past `term_count`),
        // so it can read them (`Run::read_prev`).
        if let Some((_, terms)) = &w.queries[i] {
            for (slot, t) in terms.iter().enumerate().skip(s.term_ids.len()) {
                term_ids[slot] = t.component.0;
            }
        }
        let columns = (w.queries[i].as_ref()).map_or(0, |(_, terms)| {
            terms.iter().filter(|t| t.access != Access::Without).count()
        });
        self.place_singles(w, s, columns, &mut term_ids, &mut ranges)?;
        let mut gets = [0; ae_abi::MAX_GETS];
        gets[..s.decl.gets.len()].copy_from_slice(&s.decl.gets);
        Ok(BatchSystem {
            name: s.name.clone(),
            index: i,
            module,
            position: self.schedule.position[i],
            term_count: s.term_ids.len() as u32,
            term_ids,
            write_mask: 0,
            stagger: None,
            events: [EventSpan::default(); MAX_EVENT_READS],
            event_count: 0,
            gets,
            get_count: s.decl.gets.len() as u32,
            serial_stream: s.decl.mode == Mode::StreamSerial,
            stream_tables: self.stream_tables(w, &s.name, i, &ranges)?,
            ranges,
        })
    }

    /// Each of a stream system's ranges' archetype table
    /// (`ae_abi::stream`): every column of the range's archetype with its
    /// guest offset at the range's first row, its size and the view class
    /// the module declared. Data only; the system decides what to copy.
    fn stream_tables(&self, w: &World, name: &str, i: usize, ranges: &[WorkRange]) -> Result<Vec<Vec<u8>>> {
        use ae_abi::stream::MAX_COLUMNS;
        let Some((q, _)) = &w.queries[i] else {
            return Ok(vec![self.singles_table(w)?]);
        };
        let full = full_ranges(&w.world, *q, self.cfg.range_rows)?;
        ensure!(
            full.len() == ranges.len(),
            "stream system `{name}`: {} ranges, {} with columns",
            ranges.len(),
            full.len()
        );
        let mut tables = Vec::with_capacity(full.len());
        for (f, r) in full.iter().zip(ranges) {
            ensure!(
                f.entities == r.entities && f.count == r.count as usize,
                "stream system `{name}`: ranges differ"
            );
            ensure!(
                f.columns.len() <= MAX_COLUMNS,
                "stream system `{name}`: an archetype of {} columns (at most {MAX_COLUMNS})",
                f.columns.len()
            );
            tables.push(self.table(w, f.archetype, &f.columns)?);
        }
        Ok(tables)
    }

    /// The table of a stream system with no query: the singletons the world
    /// has, as an archetype's columns.
    fn singles_table(&self, w: &World) -> Result<Vec<u8>> {
        let singles: Vec<(ComponentId, *const u8)> = (self.schema.components.iter())
            .filter(|c| c.singleton)
            .filter_map(|c| Some((ComponentId(c.id), w.world.single(ComponentId(c.id))?)))
            .collect();
        ensure!(
            singles.len() <= ae_abi::stream::MAX_COLUMNS,
            "{} singletons (at most {})",
            singles.len(),
            ae_abi::stream::MAX_COLUMNS
        );
        self.table(w, u32::MAX, &singles)
    }

    /// `TableHeader`, then a `Column` per column, little-endian.
    fn table(&self, w: &World, archetype: u32, columns: &[(ComponentId, *const u8)]) -> Result<Vec<u8>> {
        let mut table = Vec::with_capacity(ae_abi::stream::TABLE_BYTES);
        table.extend_from_slice(&(columns.len() as u32).to_le_bytes());
        table.extend_from_slice(&archetype.to_le_bytes());
        for &(id, column) in columns {
            let view = w.view_classes.get(&id.0).copied().unwrap_or(ae_abi::VIEW_NEVER);
            table.extend_from_slice(&id.0.to_le_bytes());
            table.extend_from_slice(&self.memory.offset(column).to_le_bytes());
            table.extend_from_slice(&(w.world.component_size(id)? as u32).to_le_bytes());
            table.extend_from_slice(&view.to_le_bytes());
            table.extend_from_slice(&0u32.to_le_bytes());
        }
        Ok(table)
    }

    /// Run the stream host systems on the world as the tick left it; their
    /// answers replace the last tick's.
    fn stream_hosts(&mut self, w: &mut World) -> Result<()> {
        let mut answers = Vec::new();
        for i in 0..self.systems.len() {
            if !(matches!(self.systems[i].kind, Kind::Host(_)) && self.systems[i].decl.mode.is_stream()) {
                continue;
            }
            let job = self.host_job(w, i)?;
            let _zone = ae_profile::zone_dyn(&job.name);
            let mut buffer = crate::command::CommandBuffer::default();
            buffer.begin(job.position, 0);
            let mut ctx = HostCtx {
                tick: w.tick,
                param: w.param,
                ranges: &job.ranges,
                sizes: &job.sizes,
                memory: self.memory,
                events: &mut w.events,
                reader: job.index,
                reads: &[],
                emits: &[],
                commands: &mut buffer,
                ids: &w.tables,
                spatial: &mut w.spatial,
                answers: Some(&mut answers),
                world: WorldPtr(&*w.world),
                optional: &job.optional,
                shared: &mut w.shared,
            };
            w.hosts[job.slot]
                .run(&mut ctx)
                .with_context(|| format!("stream host system `{}`", job.name))?;
            ensure!(
                buffer.take().is_empty() && buffer.take_events().is_empty(),
                "stream host system `{}` issued commands or events; it only reads",
                job.name
            );
        }
        let mut by_op = std::collections::BTreeMap::new();
        for a in answers {
            for op in a.ops() {
                ensure!(
                    by_op.insert(op, a.clone()).is_none(),
                    "two stream host systems answer op {op:#x}"
                );
            }
        }
        // The runtime's own: where made-up rows' indices start.
        let spare: Arc<dyn StreamAnswers> = Arc::new(Spare(w.world.spare_index()));
        ensure!(
            by_op
                .insert(ae_abi::name_id(ae_abi::query::STREAM_SPARE), spare)
                .is_none(),
            "a stream host system answers `{}`, the runtime's",
            ae_abi::query::STREAM_SPARE
        );
        w.answers = Arc::new(StreamQueries(by_op));
        w.streamed = Some(w.tick);
        Ok(())
    }

    /// Host system `i`'s (runtime order) inputs for this run.
    fn host_job(&self, w: &World, i: usize) -> Result<HostJob> {
        let s = &self.systems[i];
        let Kind::Host(h) = s.kind else { unreachable!() };
        let decl = &self.hosts[h].decl;
        let (ranges, sizes) = match &w.queries[i] {
            Some((q, terms)) => {
                let sizes = terms
                    .iter()
                    .filter(|t| t.access != Access::Without)
                    .map(|t| w.world.component_size(t.component))
                    .collect::<Result<Vec<_>>>()?;
                (ranges(&w.world, *q, terms, usize::MAX, self.memory, &self.pool)?, sizes)
            }
            None => (Vec::new(), Vec::new()),
        };
        Ok(HostJob {
            index: i,
            slot: h,
            name: s.name.clone(),
            position: self.schedule.position[i],
            ranges,
            sizes,
            reads: decl.reads_events.clone(),
            emits: decl.emits.clone(),
            optional: decl.optional.clone(),
        })
    }

    /// Order-independent digest of every hashed field of every live row,
    /// per component, plus the events still held.
    pub fn digest(&self, w: &World) -> Result<Digest> {
        let mut total = StateHash::new();
        let mut parts = Vec::new();
        let mut row = Vec::new();
        // By the hash of each name, so the digest does not depend on the
        // fields' declaration order.
        let hashed = |c: &ComponentDecl| {
            let mut fields: Vec<FieldDecl> = c.fields.iter().filter(|f| f.hashed()).cloned().collect();
            fields.sort_by_key(|f| ae_abi::name_id(&f.name));
            fields
        };
        for (ci, q, terms) in &w.hash_queries {
            let c: &ComponentDecl = &self.schema.components[*ci];
            let fields = hashed(c);
            let mut part = StateHash::new();
            unsafe {
                w.world.for_each_chunk(*q, terms, |chunk| {
                    let ids = std::slice::from_raw_parts(chunk.entities, chunk.count);
                    let data = std::slice::from_raw_parts(chunk.fields[0], chunk.count * c.size as usize);
                    for (r, id) in ids.iter().enumerate() {
                        let value = &data[r * c.size as usize..(r + 1) * c.size as usize];
                        row.clear();
                        for f in &fields {
                            row.extend_from_slice(&value[f.offset as usize..(f.offset + f.size) as usize]);
                        }
                        part.add_row(*id, c.id, &row);
                    }
                    Ok(())
                })?;
            }
            total.merge(&part);
            parts.push((c.name.clone(), part.finish(), part.rows()));
        }
        // Singletons: a part each, of one row of no entity, or none.
        for c in self.schema.components.iter().filter(|c| c.singleton) {
            let fields = hashed(c);
            if fields.is_empty() {
                continue;
            }
            let mut part = StateHash::new();
            if let Some(value) = self.single(w, c) {
                row.clear();
                for f in &fields {
                    row.extend_from_slice(&value[f.offset as usize..(f.offset + f.size) as usize]);
                }
                part.add_row(0, c.id, &row);
            }
            total.merge(&part);
            parts.push((c.name.clone(), part.finish(), part.rows()));
        }
        // Parent links: one row per child, its parent's id as the value.
        let mut links = StateHash::new();
        w.world.each_parent_link(|child, parent| {
            links.add_row(child.0, ae_abi::name_id("(parent)"), &parent.0.to_le_bytes())
        });
        if links.rows() > 0 {
            total.merge(&links);
            parts.push(("(hierarchy)".into(), links.finish(), links.rows()));
        }
        let events = w.events.digest();
        total.merge(&events);
        parts.push(("(events)".into(), events.finish(), w.events.held() as u64));
        for (i, s) in self.systems.iter().enumerate() {
            let Kind::Host(h) = s.kind else { continue };
            // A stream host system's state is the observers', not the sim's.
            if s.decl.mode.is_stream() {
                continue;
            }
            if let Some(hash) = w.hosts[h].digest() {
                let mut part = StateHash::new();
                part.add_row(u64::MAX - 1, ae_abi::name_id(&s.name), &hash.to_le_bytes());
                total.merge(&part);
                parts.push((format!("(host {})", s.name), part.finish(), i as u64));
            }
        }
        Ok(Digest {
            total: total.finish(),
            parts,
        })
    }

    /// The world's value of singleton `c`, if it has one.
    fn single<'w>(&self, w: &'w World, c: &ComponentDecl) -> Option<&'w [u8]> {
        let at = w.world.single(ComponentId(c.id)).filter(|_| c.singleton)?;
        // SAFETY: `size` bytes, which nothing writes without `&mut World`.
        Some(unsafe { std::slice::from_raw_parts(at, c.size as usize) })
    }

    /// Live rows of a component, by name; a singleton has one or none.
    pub fn count(&self, w: &World, component: &str) -> Result<usize> {
        let i = self
            .schema
            .components
            .iter()
            .position(|c| c.name == component)
            .with_context(|| format!("no component `{component}`"))?;
        if self.schema.components[i].singleton {
            return Ok(self.single(w, &self.schema.components[i]).is_some() as usize);
        }
        let id = self.component_id(i)?;
        let terms = [Term {
            component: id,
            access: Access::Read,
        }];
        let mut n = 0;
        let q = w.world.create_query(&terms)?;
        let r = w.world.for_each_chunk(q, &terms, |chunk| {
            n += chunk.count;
            Ok(())
        });
        w.world.delete_query(q);
        r?;
        Ok(n)
    }

    /// `entity`'s parent (a host's inspection, as [`Self::rows`]); `None`
    /// for a root or a dead entity.
    pub fn parent(&self, w: &World, entity: u64) -> Option<u64> {
        w.world.parent(ae_store::EntityId(entity)).map(|p| p.0)
    }

    /// Every live row of a component, by name: `(entity, value bytes)`,
    /// sorted by entity. A singleton is a row of entity 0, as in every
    /// inspection by name.
    pub fn rows(&self, w: &World, component: &str) -> Result<Vec<(u64, Vec<u8>)>> {
        let mut out = Vec::new();
        self.each_row(w, component, |e, bytes| out.push((e, bytes.to_vec())))?;
        out.sort_by_key(|(e, _)| *e);
        Ok(out)
    }

    /// `f(entity, value bytes)` for every live row of a component, by name,
    /// in table order (no copies).
    pub fn each_row(&self, w: &World, component: &str, mut f: impl FnMut(u64, &[u8])) -> Result<()> {
        self.each_chunk(w, component, |ids, data| {
            let size = data.len() / ids.len().max(1);
            for (r, id) in ids.iter().enumerate() {
                f(*id, &data[r * size..(r + 1) * size]);
            }
        })
    }

    /// Every chunk of entities with `component`, borrowed from the world:
    /// their ids and the column's bytes (as [`Self::each_chunk`]). The
    /// slices stay valid while `w` is borrowed: nothing changes a world's
    /// tables without `&mut World`.
    pub fn chunks<'w>(&self, w: &'w World, component: &str) -> Result<Vec<(&'w [u64], &'w [u8])>> {
        let mut out = Vec::new();
        self.each_chunk(w, component, |ids, data| {
            // SAFETY: the tables' memory outlives the query, until the
            // world is next changed (which needs `&mut World`).
            out.push(unsafe {
                (
                    std::slice::from_raw_parts(ids.as_ptr(), ids.len()),
                    std::slice::from_raw_parts(data.as_ptr(), data.len()),
                )
            });
        })?;
        Ok(out)
    }

    /// Every chunk of entities with `component` (between ticks): their ids
    /// and the column's bytes, a row of the component's size per entity.
    pub fn each_chunk(&self, w: &World, component: &str, f: impl FnMut(&[u64], &[u8])) -> Result<()> {
        self.each_chunk_of(w, component, false, f)
    }

    /// The shadow of an interpolated component (its value at the end of the
    /// previous tick) for every entity with it, by entity.
    pub fn shadow_rows(&self, w: &World, component: &str) -> Result<Vec<(u64, Vec<u8>)>> {
        let mut out = Vec::new();
        self.each_chunk_of(w, component, true, |ids, data| {
            let size = data.len() / ids.len().max(1);
            for (r, id) in ids.iter().enumerate() {
                out.push((*id, data[r * size..(r + 1) * size].to_vec()));
            }
        })?;
        out.sort_by_key(|(e, _)| *e);
        Ok(out)
    }

    fn each_chunk_of(&self, w: &World, component: &str, shadow: bool, mut f: impl FnMut(&[u64], &[u8])) -> Result<()> {
        let i = self
            .schema
            .components
            .iter()
            .position(|c| c.name == component)
            .with_context(|| format!("no component `{component}`"))?;
        if self.schema.components[i].singleton {
            if let Some(value) = self.single(w, &self.schema.components[i]) {
                f(&[0], value);
            }
            return Ok(());
        }
        let mut id = self.component_id(i)?;
        if shadow {
            id = w
                .world
                .shadow_of(id)
                .with_context(|| format!("`{component}` is not interpolated"))?;
        }
        let size = self.schema.components[i].size as usize;
        let terms = [Term {
            component: id,
            access: Access::Read,
        }];
        unsafe {
            let q = w.world.create_query(&terms)?;
            let r = w.world.for_each_chunk(q, &terms, |chunk| {
                let ids = std::slice::from_raw_parts(chunk.entities, chunk.count);
                let data = std::slice::from_raw_parts(chunk.fields[0], chunk.count * size);
                f(ids, data);
                Ok(())
            });
            w.world.delete_query(q);
            r
        }
    }

    /// Overwrite 4-byte field `component.field` of `entity` with `bits`
    /// (between ticks). For fault injection (desync tests and tools): the
    /// world no longer follows from its commands. Whether the entity had
    /// the component.
    pub fn poke(&self, w: &mut World, entity: u64, component: &str, field: &str, bits: u32) -> Result<bool> {
        let i = self
            .schema
            .components
            .iter()
            .position(|c| c.name == component)
            .with_context(|| format!("no component `{component}`"))?;
        let c = &self.schema.components[i];
        let f = c
            .fields
            .iter()
            .find(|f| f.name == field)
            .with_context(|| format!("`{component}` has no field `{field}`"))?;
        ensure!(f.size == 4, "`{component}.{field}` is {} bytes; poke writes 4", f.size);
        let id = self.component_id(i)?;
        let (size, offset) = (c.size as usize, f.offset as usize);
        if c.singleton {
            let at = w.world.single(id).filter(|_| entity == 0);
            if let Some(at) = at {
                // SAFETY: a field of the world's value, which `w` lends.
                unsafe { at.cast_mut().add(offset).cast::<u32>().write_unaligned(bits) };
            }
            return Ok(at.is_some());
        }
        let terms = [Term {
            component: id,
            access: Access::Write,
        }];
        let mut found = false;
        unsafe {
            let q = w.world.create_query(&terms)?;
            let r = w.world.for_each_chunk(q, &terms, |chunk| {
                let ids = std::slice::from_raw_parts(chunk.entities, chunk.count);
                if let Some(r) = ids.iter().position(|&e| e == entity) {
                    chunk.fields[0]
                        .add(r * size + offset)
                        .cast::<u32>()
                        .write_unaligned(bits);
                    found = true;
                }
                Ok(())
            });
            w.world.delete_query(q);
            r?;
        }
        Ok(found)
    }

    /// The ECS id of schema component `i` (its stable id), or an error for
    /// an event stream.
    fn component_id(&self, i: usize) -> Result<ComponentId> {
        let c = &self.schema.components[i];
        ensure!(!c.event, "`{}` is an event stream", c.name);
        Ok(ComponentId(c.id))
    }

    /// [`HostSystem::digest`] of the host system named `name`.
    pub fn host_digest(&self, w: &World, name: &str) -> Option<u128> {
        self.systems.iter().find_map(|s| match s.kind {
            Kind::Host(h) if &*s.name == name => w.hosts[h].digest(),
            _ => None,
        })
    }

    pub fn events_held(&self, w: &World) -> usize {
        w.events.held()
    }
}

/// A host system run's commands and events.
type HostOut = (Vec<(CommandKey, Command)>, EventLog);

/// One host system's run, prepared on the coordinating thread.
struct HostJob {
    /// Runtime order, host slot.
    index: usize,
    slot: usize,
    name: Arc<str>,
    position: u32,
    ranges: Vec<WorkRange>,
    sizes: Vec<usize>,
    reads: Vec<u64>,
    emits: Vec<u64>,
    optional: Vec<u64>,
}

/// Run a layer's host systems in schedule order: per system, its runtime
/// index, commands and events, and run time (ns).
#[allow(clippy::too_many_arguments)]
fn run_hosts(
    jobs: Vec<HostJob>,
    memory: GuestMemory,
    tick: u64,
    param: u64,
    states: &mut [Box<dyn HostSystem>],
    events: &mut EventStore,
    ids: &SchemaTables,
    spatial: &mut Option<Arc<SpatialIndex>>,
    world: WorldPtr,
    shared: &mut crate::host::Shared,
) -> Result<Vec<(usize, HostOut, u64)>> {
    let mut out = Vec::with_capacity(jobs.len());
    for job in jobs {
        let _zone = ae_profile::zone_dyn(&job.name);
        let started = Instant::now();
        let mut buffer = crate::command::CommandBuffer::default();
        buffer.begin(job.position, 0);
        let mut ctx = HostCtx {
            tick,
            param,
            ranges: &job.ranges,
            sizes: &job.sizes,
            memory,
            events,
            reader: job.index,
            reads: &job.reads,
            emits: &job.emits,
            commands: &mut buffer,
            ids,
            spatial,
            answers: None,
            world,
            optional: &job.optional,
            shared,
        };
        states[job.slot]
            .run(&mut ctx)
            .with_context(|| format!("host system `{}`", job.name))?;
        let e = buffer.take_events();
        let ns = started.elapsed().as_nanos() as u64;
        if ae_profile::par::enabled() {
            let name: Arc<str> = format!("host: {}", job.name).into();
            ae_profile::par::record_span(name, std::panic::Location::caller(), ns);
        }
        out.push((job.index, (buffer.take(), e), ns));
    }
    Ok(out)
}

fn write_mask(terms: &[(u64, Access)]) -> u32 {
    terms
        .iter()
        .enumerate()
        .filter(|(_, (_, a))| *a == Access::Write)
        .fold(0u32, |m, (i, _)| m | 1 << i)
}

fn add_stats(t: &mut ApplyStats, s: &ApplyStats) {
    t.spawned += s.spawned;
    t.despawned += s.despawned;
    t.added += s.added;
    t.overwritten += s.overwritten;
    t.removed += s.removed;
    t.parented += s.parented;
    t.ignored += s.ignored;
}

/// A stream system's work range with its archetype and every column of it
/// at the range's first row ([`backend::World::for_each_full_chunk`]).
struct FullRange {
    archetype: u32,
    entities: *const u64,
    count: usize,
    columns: Vec<(ComponentId, *const u8)>,
}

/// [`ranges`]' split of `query`'s chunks, with every column.
fn full_ranges(world: &backend::World, query: Query, range_rows: usize) -> Result<Vec<FullRange>> {
    let mut out = Vec::new();
    world.for_each_full_chunk(query, |chunk| {
        let sizes = chunk
            .columns
            .iter()
            .map(|(id, _)| world.component_size(*id))
            .collect::<Result<Vec<_>>>()?;
        let mut first = 0;
        while first < chunk.count {
            let count = range_rows.min(chunk.count - first);
            out.push(FullRange {
                archetype: chunk.archetype,
                // SAFETY: `first < count` rows of the chunk's columns.
                entities: unsafe { chunk.entities.add(first) },
                count,
                columns: chunk
                    .columns
                    .iter()
                    .zip(&sizes)
                    .map(|(&(id, column), size)| (id, unsafe { column.add(first * size) }))
                    .collect(),
            });
            first += count;
        }
        Ok(())
    })?;
    Ok(out)
}

/// The runtime's answer to `stream:spare` for one tick.
struct Spare(u32);

impl StreamAnswers for Spare {
    fn ops(&self) -> Vec<u64> {
        vec![ae_abi::name_id(ae_abi::query::STREAM_SPARE)]
    }

    fn answer(&self, _op: u64, input: &[u8], out: &mut [u8]) -> Result<usize> {
        ensure!(
            input.is_empty() && out.len() >= 4,
            "{}: {} bytes in, {} out",
            ae_abi::query::STREAM_SPARE,
            input.len(),
            out.len()
        );
        out[..4].copy_from_slice(&self.0.to_le_bytes());
        Ok(4)
    }
}

pub mod snapshot;
