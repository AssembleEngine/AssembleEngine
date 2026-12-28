//! The sim's workers: the threads of its pool ([`ae_threads::shared`]), each
//! with a guest instance of its own for the life of the runtime.
//!
//! A batch is one schedule layer: a list of jobs (one work range, or all of
//! a serial system's ranges) that workers claim from a shared counter. Which
//! worker runs which job does not matter for the result: every command and
//! event is keyed by `{system position, range, seq}` and merged by key.
//! Between ticks the same workers run the stream systems and their copies
//! into the render world ([`crate::stream`]), and a capture's copy
//! ([`crate::gather`]).
//!
//! **One pool for everything a tick runs.** [`Crew::lead`] moves a tick to a
//! thread of the pool, which leads the others ([`ae_threads::SimPool`]): they
//! take the batches it posts and, between them, the pool's rayon work (the
//! host systems' parallel sections, a guest call's rays). So at most the
//! pool's threads are busy, and they stay awake from one layer to the next.
//!
//! **A batch is the team's work, not rayon's.** A thread that waits inside a
//! guest call (for its rays) takes other rayon work meanwhile. If that could
//! be a batch, the thread would enter its instance a second time.

use crate::command::{Command, CommandKey, Sent};
use crate::events::EventLog;
use crate::gather::Gather;
use crate::host::SpatialIndex;
use crate::imports::{SchemaTables, StreamKey, StreamRequest, WorkerCtx, WorldPtr};
use crate::stream::{Fill, Part};
use crate::watch::Watch;
use crate::work::WorkRange;
use ae_abi::{EventSpan, MAX_EVENT_READS, MAX_TERMS, RunDesc};
use ae_threads::SimPool;
use ae_wasm::{GuestMemory, Instance};
use anyhow::{Result, anyhow};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use wasmtime::TypedFunc;

/// A system as one layer runs it.
pub struct BatchSystem {
    /// Profiler zone name.
    pub name: Arc<str>,
    /// Index into the runtime's systems (module and host).
    pub index: usize,
    /// Index into the module's systems (and each worker's export table).
    pub module: usize,
    pub position: u32,
    pub term_count: u32,
    pub term_ids: [u64; MAX_TERMS],
    pub write_mask: u32,
    pub stagger: Option<(u32, u32)>,
    pub events: [EventSpan; MAX_EVENT_READS],
    pub event_count: u32,
    /// Stable component ids the system may read with `ae_get`.
    pub gets: [u64; ae_abi::MAX_GETS],
    pub get_count: u32,
    pub ranges: Vec<WorkRange>,
    /// A serial stream system (it may take a channel's turn).
    pub serial_stream: bool,
    /// Stream systems: each range's archetype table
    /// (`ae_abi::stream::TableHeader` and columns), by range position.
    pub stream_tables: Vec<Vec<u8>>,
}

/// Ranges `first..end` of one system.
pub struct Job {
    pub system: usize,
    pub first: usize,
    pub end: usize,
}

pub struct Batch {
    pub systems: Vec<BatchSystem>,
    pub jobs: Vec<Job>,
    pub tick: u64,
    pub param: u64,
    pub param2: u64,
    pub ids: Arc<SchemaTables>,
    pub memory: GuestMemory,
    pub spatial: Option<Arc<SpatialIndex>>,
    /// The world the layer reads (`ae_get`); structural changes wait for the
    /// layer's sync point, so it is valid for the whole batch.
    pub world: WorldPtr,
    /// A stream run's observer and the tick's stream answers (`None`: a
    /// tick layer).
    pub stream: Option<(u32, Arc<crate::imports::StreamQueries>, ae_store::channel::Channels)>,
    next: AtomicUsize,
    failed: AtomicBool,
}

impl Batch {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        systems: Vec<BatchSystem>,
        jobs: Vec<Job>,
        tick: u64,
        [param, param2]: [u64; 2],
        ids: Arc<SchemaTables>,
        memory: GuestMemory,
        spatial: Option<Arc<SpatialIndex>>,
        world: WorldPtr,
    ) -> Self {
        Self {
            systems,
            jobs,
            tick,
            param,
            param2,
            ids,
            memory,
            spatial,
            world,
            stream: None,
            next: AtomicUsize::new(0),
            failed: AtomicBool::new(false),
        }
    }
}

/// What one worker produced in a batch.
#[derive(Default)]
pub struct WorkerOut {
    pub commands: Vec<(CommandKey, Command)>,
    pub events: EventLog,
    /// Channel sends (channel name id, bytes).
    pub sends: Vec<Sent>,
    /// Fuel per batch system (zero without metering).
    pub fuel: Vec<u64>,
    pub calls: u64,
    pub error: Option<anyhow::Error>,
    /// A stream run's made-up rows and copies, by call.
    pub stream: Vec<(StreamKey, StreamRequest)>,
    pub parts: Vec<(StreamKey, Part)>,
    /// Wall time of [`Worker::run`] while `ae_profile::par` records (zero
    /// otherwise), and the pieces running (every pool) when it started.
    /// Measurement only.
    pub busy_ns: u64,
    pub running: usize,
}

pub struct Worker {
    pub instance: Instance<WorkerCtx>,
    /// System exports, by schema index.
    pub funcs: Vec<TypedFunc<u32, ()>>,
    /// Guest offsets of this worker's run descriptor and entity-id buffer.
    pub desc: u32,
    pub ids_buf: u32,
    pub ids_cap: u32,
    /// Guest offset of the stream archetype table buffer
    /// (`ae_abi::stream::TABLE_BYTES`).
    pub table_buf: u32,
    pub metered: bool,
    /// Where it notes the call it is in, and its place there.
    pub watch: Arc<Watch>,
    pub index: usize,
}

impl Worker {
    fn work(&mut self, work: &Work) -> WorkerOut {
        match work {
            Work::Batch(batch) => self.run(batch),
            Work::Fill(fill) => {
                let running = ae_profile::par::running();
                let started = ae_profile::par::enabled().then(std::time::Instant::now);
                let _zone = ae_profile::zone_dyn("stream: copies");
                WorkerOut {
                    error: fill.run().err(),
                    busy_ns: started.map_or(0, |t| t.elapsed().as_nanos() as u64),
                    running: running.at_start(),
                    ..Default::default()
                }
            }
            Work::Gather(gather) => {
                let running = ae_profile::par::running();
                let started = ae_profile::par::enabled().then(std::time::Instant::now);
                let _zone = ae_profile::zone_dyn("snapshot: copy");
                gather.run();
                WorkerOut {
                    busy_ns: started.map_or(0, |t| t.elapsed().as_nanos() as u64),
                    running: running.at_start(),
                    ..Default::default()
                }
            }
        }
    }

    pub fn run(&mut self, batch: &Batch) -> WorkerOut {
        let running = ae_profile::par::running();
        let started = ae_profile::par::enabled().then(std::time::Instant::now);
        let mut out = WorkerOut {
            fuel: vec![0; batch.systems.len()],
            ..Default::default()
        };
        let ctx = self.instance.store.data_mut();
        ctx.ids = Some(batch.ids.clone());
        ctx.spatial = batch.spatial.clone();
        // SAFETY: the world the batch was made for; let go of below.
        ctx.world = Some(unsafe { batch.world.hold() });
        ctx.stream = batch
            .stream
            .as_ref()
            .map(|(observer, answers, channels)| crate::imports::StreamCtx {
                observer: *observer,
                key: (0, 0),
                serial: false,
                columns: Vec::new(),
                requests: Vec::new(),
                parts: Vec::new(),
                answers: answers.clone(),
                channels: channels.clone(),
                turn: None,
            });
        if let Err(e) = self.run_jobs(batch, &mut out) {
            batch.failed.store(true, Ordering::Relaxed);
            out.error = Some(e);
        }
        let ctx = self.instance.store.data_mut();
        ctx.spatial = None;
        ctx.world = None;
        if let Some(s) = ctx.stream.take() {
            out.stream = s.requests;
            out.parts = s.parts;
        }
        out.commands = ctx.commands.take();
        out.events = ctx.commands.take_events();
        out.sends = ctx.commands.take_sends();
        out.busy_ns = started.map_or(0, |t| t.elapsed().as_nanos() as u64);
        out.running = running.at_start();
        out
    }

    fn run_jobs(&mut self, batch: &Batch, out: &mut WorkerOut) -> Result<()> {
        loop {
            if batch.failed.load(Ordering::Relaxed) {
                return Ok(());
            }
            let Some(job) = batch.jobs.get(batch.next.fetch_add(1, Ordering::Relaxed)) else {
                return Ok(());
            };
            let sys = &batch.systems[job.system];
            let _zone = ae_profile::zone_dyn(&sys.name);
            for range in &sys.ranges[job.first..job.end] {
                if range.count > self.ids_cap {
                    return Err(anyhow!("work range of {} rows exceeds the worker buffer", range.count));
                }
                let mut desc = RunDesc::zeroed();
                desc.tick = batch.tick;
                desc.param = batch.param;
                desc.param2 = batch.param2;
                desc.system = sys.position;
                desc.range = range.index;
                desc.count = range.count;
                desc.entities = self.ids_buf;
                if let Some((n, phase)) = sys.stagger {
                    desc.stagger_n = n;
                    desc.stagger_phase = phase;
                }
                desc.term_count = sys.term_count;
                desc.event_count = sys.event_count;
                desc.write_mask = sys.write_mask;
                desc.columns = range.columns;
                if let Some(table) = sys.stream_tables.get(range.index as usize) {
                    // SAFETY: the table fits the worker's buffer (checked
                    // when it was made).
                    unsafe {
                        std::ptr::copy_nonoverlapping(table.as_ptr(), batch.memory.ptr(self.table_buf), table.len())
                    };
                    desc.stream_table = self.table_buf;
                }
                desc.term_ids = sys.term_ids;
                desc.events = sys.events;
                {
                    let ctx = self.instance.store.data_mut();
                    ctx.gets = sys.gets;
                    ctx.get_count = sys.get_count;
                    ctx.output.clear();
                    if let Some(stream) = &mut ctx.stream {
                        stream.key = (sys.position, range.index);
                        stream.serial = sys.serial_stream;
                        stream.columns.clear();
                        if let Some(table) = sys.stream_tables.get(range.index as usize) {
                            stream.columns.extend(table_columns(table, range.count as usize));
                            stream.columns.sort_unstable_by_key(|c| c.start);
                        }
                    }
                }
                unsafe {
                    if range.count > 0 {
                        // Entity columns stay on the host heap; the guest gets a copy.
                        std::ptr::copy_nonoverlapping(
                            range.entities,
                            batch.memory.ptr(self.ids_buf).cast::<u64>(),
                            range.count as usize,
                        );
                    }
                    batch.memory.ptr(self.desc).cast::<RunDesc>().write(desc);
                }
                self.instance.store.data_mut().commands.begin(sys.position, range.index);
                let before = if self.metered {
                    self.instance.store.get_fuel()?
                } else {
                    0
                };
                let inside = self.watch.enter(self.index, sys.module, range.index, batch.tick);
                let called = self.funcs[sys.module].call(&mut self.instance.store, self.desc);
                drop(inside);
                // A channel turn is a call's: one left open (the system
                // returned without ending it, or trapped) ends unchanged.
                if let Some(turn) = self
                    .instance
                    .store
                    .data_mut()
                    .stream
                    .as_mut()
                    .and_then(|s| s.turn.take())
                {
                    turn.channel.release(ae_store::channel::Side::Sim);
                }
                called.map_err(|e| {
                    let output = &self.instance.store.data().output;
                    let said = String::from_utf8_lossy(output);
                    let said = said.trim_end();
                    if said.is_empty() {
                        anyhow!("system `{}` trapped: {e:?}", sys.name)
                    } else {
                        anyhow!("system `{}` trapped: {said}\n{e:?}", sys.name)
                    }
                })?;
                if self.metered {
                    out.fuel[job.system] += before - self.instance.store.get_fuel()?;
                }
                out.calls += 1;
            }
        }
    }
}

/// Where the columns of a range of `rows` rows lie in the sim's memory, from
/// its archetype table (`ae_abi::stream`).
fn table_columns(table: &[u8], rows: usize) -> impl Iterator<Item = std::ops::Range<usize>> + '_ {
    use ae_abi::stream::{Column, TableHeader};
    let word = |c: &[u8], at: usize| u32::from_le_bytes(c[at..at + 4].try_into().unwrap()) as usize;
    table[size_of::<TableHeader>()..]
        .as_chunks::<{ size_of::<Column>() }>()
        .0
        .iter()
        .map(move |c| {
            let (offset, size) = (
                word(c, std::mem::offset_of!(Column, offset)),
                word(c, std::mem::offset_of!(Column, size)),
            );
            offset..offset + size * rows
        })
}

/// What the crew runs: guest calls, a stream run's copies, or a capture's.
#[derive(Clone)]
enum Work {
    Batch(Arc<Batch>),
    Fill(Arc<Fill>),
    Gather(Arc<Gather>),
}

impl Work {
    fn jobs(&self) -> usize {
        match self {
            Work::Batch(b) => b.jobs.len(),
            Work::Fill(f) => f.jobs(),
            Work::Gather(g) => g.jobs(),
        }
    }
}

type Workers = Arc<[Mutex<Worker>]>;

/// A worker's turn at `work`, with the instance of pool thread `index`.
fn work_as(workers: &Workers, index: usize, work: &Work) -> WorkerOut {
    let mut worker = workers[index].try_lock().expect("a worker entered twice");
    worker.work(work)
}

pub struct Crew {
    /// By pool thread.
    workers: Workers,
    /// The pools ticks ran on, one per count of workers asked for: the one
    /// the world's host systems share, when they were sized for that count.
    pools: Mutex<Vec<Arc<SimPool>>>,
}

/// The crew while a tick runs on it ([`Crew::lead`]).
pub struct Lead<'a> {
    workers: Workers,
    /// `None`: the calling thread works alone.
    team: Option<&'a ae_threads::Lead<'a>>,
}

impl Crew {
    pub fn new(workers: Vec<Worker>) -> Result<Self> {
        anyhow::ensure!(!workers.is_empty(), "a crew needs at least one worker");
        Ok(Self {
            workers: workers.into_iter().map(Mutex::new).collect(),
            pools: Mutex::default(),
        })
    }

    /// Most workers a batch can use.
    pub fn size(&self) -> usize {
        self.workers.len()
    }

    fn pool(&self, threads: usize) -> Arc<SimPool> {
        let mut pools = self.pools.lock().unwrap();
        if let Some(pool) = pools.iter().find(|p| p.threads() == threads) {
            return pool.clone();
        }
        pools.push(ae_threads::shared(threads));
        pools[pools.len() - 1].clone()
    }

    /// Run `f` (a tick or a stream) on a thread of the pool of `active`
    /// threads, with the others joining the batches it runs. The caller
    /// sleeps meanwhile; with one worker it runs `f` itself.
    pub fn lead<R: Send>(&self, active: usize, f: impl FnOnce(&Lead) -> R + Send) -> R {
        let workers = self.workers.clone();
        let active = active.min(self.size());
        if active <= 1 {
            return f(&Lead { workers, team: None });
        }
        self.pool(active).lead(|team| {
            f(&Lead {
                workers,
                team: Some(team),
            })
        })
    }
}

impl Lead<'_> {
    /// Run a batch on the crew (the caller is one worker; no more helpers
    /// are asked for than there are jobs). The order of the outputs does not
    /// matter to the merge. `label` names its `ae_profile::par` section
    /// (default "sim.crew").
    #[track_caller]
    pub fn run(&self, batch: Arc<Batch>, label: Option<Arc<str>>) -> Vec<WorkerOut> {
        let name = label.map_or("sim.crew".into(), Into::into);
        self.run_named(name, Work::Batch(batch), || ()).0
    }

    /// Run a stream run's copies on the crew.
    #[track_caller]
    pub fn fill(&self, fill: Arc<Fill>) -> Result<()> {
        let (outs, ()) = self.run_named("stream: copies".into(), Work::Fill(fill), || ());
        outs.into_iter().find_map(|o| o.error).map_or(Ok(()), Err)
    }

    /// Run a capture's copy on the crew.
    #[track_caller]
    pub fn gather(&self, gather: Arc<Gather>) {
        self.run_named("snapshot: copy".into(), Work::Gather(gather), || ());
    }

    /// [`Self::run`], but the caller first runs `first` while the helpers
    /// start on the batch, then joins them on the jobs left.
    ///
    /// Its `ae_profile::par` section (`label`, default "sim.crew+hosts")
    /// counts `first` as part of the caller's piece: the caller is busy
    /// either way.
    #[track_caller]
    pub fn run_beside<R>(
        &self,
        batch: Arc<Batch>,
        label: Option<Arc<str>>,
        first: impl FnOnce() -> R,
    ) -> (Vec<WorkerOut>, R) {
        let name = label.map_or("sim.crew+hosts".into(), Into::into);
        self.run_named(name, Work::Batch(batch), first)
    }

    #[track_caller]
    fn run_named<R>(&self, name: ae_profile::par::Name, work: Work, first: impl FnOnce() -> R) -> (Vec<WorkerOut>, R) {
        let (index, most) = self.team.map_or((0, 0), |t| (t.index, t.threads() - 1));
        let jobs = work.jobs();
        let section = ae_profile::par::section_at(name, std::panic::Location::caller(), jobs, most + 1, true);
        let others: Arc<Mutex<Vec<WorkerOut>>> = Arc::default();
        let own = || {
            let started = ae_profile::par::enabled().then(std::time::Instant::now);
            let r = first();
            let first_ns = started.map_or(0, |t| t.elapsed().as_nanos() as u64);
            (work_as(&self.workers, index, &work), first_ns, r)
        };
        let (out, first_ns, r) = match self.team {
            None => own(),
            Some(team) => {
                let (workers, work, others) = (self.workers.clone(), work.clone(), others.clone());
                let join = Arc::new(move |index| {
                    let out = work_as(&workers, index, &work);
                    others.lock().unwrap().push(out);
                });
                team.beside(most.min(jobs.max(1) - 1), join, own)
            }
        };
        let mut outs = vec![out];
        outs.append(&mut others.lock().unwrap());
        for (i, out) in outs.iter().enumerate() {
            let before = if i == 0 { first_ns } else { 0 };
            section.add_chunk(before + out.busy_ns, i, out.running);
        }
        (outs, r)
    }
}

impl Crew {
    pub(crate) fn visit_workers(&self, mut visit: impl FnMut(usize, &mut Worker) -> Result<()>) -> Result<()> {
        for (index, worker) in self.workers.iter().enumerate() {
            visit(index, &mut worker.lock().unwrap())?;
        }
        Ok(())
    }
}
