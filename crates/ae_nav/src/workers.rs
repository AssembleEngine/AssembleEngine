//! Simple deterministic compute pool. Jobs have stable IDs; results are
//! collected by ID and applied by the simulation at fixed tick boundaries.
//! Urgent jobs (hierarchy repairs) are taken before queued field builds;
//! that changes only when a result is ready, never what it is.
use crate::nav::fields::{build_flow_field, FieldKey, FlowField};
use crate::nav::hierarchy::NavHierarchy;
use crate::terrain::{Terrain, TerrainPatch};
use ae_ground::version::GroundVersion;
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

/// Independent navigation jobs. Each is a pure function of immutable inputs,
/// so the result does not depend on which worker runs it or when.
#[derive(Clone)]
pub enum WorkerJob {
    /// Terrain edits and the local hierarchy repair they need (the frozen
    /// reference's; the service uses `RepairOnto`): `patches`
    /// are applied in order to a copy of `previous`'s terrain (copying a
    /// large map costs a few ms of memory bandwidth, so it happens here, not
    /// on the simulation thread); `rects` (inclusive) cover their cells.
    RepairHierarchy {
        previous: Arc<NavHierarchy>,
        patches: Vec<TerrainPatch>,
        rects: Vec<(i32, i32, i32, i32)>,
        threads: usize,
    },
    /// The same repair onto a ground already committed: `ground` is the
    /// ground right after the last of `patches` (pinned when that patch was
    /// handled), so the worker takes it whole and applies only the patches'
    /// costs and overlays to a copy of `previous`'s terrain.
    RepairOnto {
        previous: Arc<NavHierarchy>,
        ground: Arc<GroundVersion>,
        patches: Vec<TerrainPatch>,
        rects: Vec<(i32, i32, i32, i32)>,
        threads: usize,
    },
    BuildField {
        hierarchy: Arc<NavHierarchy>,
        key: FieldKey,
    },
}

impl WorkerJob {
    /// A repair holds back every terrain edit queued after it, so it skips
    /// ahead of field builds.
    fn urgent(&self) -> bool {
        matches!(self, WorkerJob::RepairHierarchy { .. } | WorkerJob::RepairOnto { .. })
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
pub enum WorkerResult {
    Hierarchy {
        hierarchy: Arc<NavHierarchy>,
    },
    Field {
        key: FieldKey,
        field: Option<Box<FlowField>>,
    },
}

struct Sink {
    results: Mutex<BTreeMap<u64, WorkerResult>>,
    /// Obsolete job IDs whose results are dropped on arrival.
    discarded: Mutex<std::collections::BTreeSet<u64>>,
    cv: Condvar,
    busy_ns: AtomicU64,
}

#[derive(Default)]
struct Queues {
    urgent: VecDeque<(u64, WorkerJob)>,
    normal: VecDeque<(u64, WorkerJob)>,
}

impl Queues {
    fn pop(&mut self) -> Option<(u64, WorkerJob)> {
        self.urgent.pop_front().or_else(|| self.normal.pop_front())
    }
}

/// Nav's jobs on a pool of their own (`nav-worker-N`), so that a job longer
/// than a tick's parallel sections never holds one of the sim's threads. A
/// repair's parallel steps run on it too.
pub struct ComputePool {
    queues: Arc<Mutex<Queues>>,
    sink: Arc<Sink>,
    pool: rayon::ThreadPool,
    pub worker_count: usize,
    next_id: u64,
}

/// Run `job`. One job, one section: how many there are and how long each
/// takes (the wait for them is `TickPhases::jobs_ms`).
fn run(job: WorkerJob, worker_count: usize) -> WorkerResult {
    let _busy = crate::thread_load::busy();
    let name = match job {
        WorkerJob::RepairHierarchy { .. } | WorkerJob::RepairOnto { .. } => "nav.jobs.repair",
        WorkerJob::BuildField { .. } => "nav.jobs.field",
    };
    let section = ae_profile::par::section(name, 1, worker_count, true);
    let _piece = section.chunk();
    match job {
        WorkerJob::RepairHierarchy {
            previous,
            patches,
            rects,
            threads,
        } => {
            let mut terrain: Terrain = (*previous.terrain).clone();
            for p in patches {
                terrain.apply_patch(p);
            }
            WorkerResult::Hierarchy {
                hierarchy: Arc::new(previous.rebuild_local(Arc::new(terrain), &rects, threads)),
            }
        }
        WorkerJob::RepairOnto {
            previous,
            ground,
            patches,
            rects,
            threads,
        } => {
            let mut terrain: Terrain = (*previous.terrain).clone();
            terrain.ground = ground;
            for p in patches {
                terrain.apply_costs(p);
            }
            WorkerResult::Hierarchy {
                hierarchy: Arc::new(previous.rebuild_local(Arc::new(terrain), &rects, threads)),
            }
        }
        WorkerJob::BuildField { hierarchy, key } => {
            let grid = hierarchy.grid(key.profile_id);
            let field = build_flow_field(&hierarchy.terrain, grid, key.clone());
            WorkerResult::Field {
                key,
                field: field.map(Box::new),
            }
        }
    }
}

/// Take the most urgent job queued and publish its result. Each submitted
/// job spawns one call, so a call finds a job unless the pool is going away.
fn run_next(queues: &Mutex<Queues>, sink: &Sink, worker_count: usize) {
    let next = queues.lock().unwrap_or_else(|e| e.into_inner()).pop();
    let Some((id, job)) = next else { return };
    let started = std::time::Instant::now();
    let result = run(job, worker_count);
    sink.busy_ns
        .fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    // Hold `discarded` while publishing so a concurrent `discard(id)` either
    // sees the result or marks it.
    let mut discarded = sink.discarded.lock().unwrap_or_else(|e| e.into_inner());
    if discarded.remove(&id) {
        return;
    }
    sink.results
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(id, result);
    sink.cv.notify_all();
}

impl ComputePool {
    pub fn new(worker_count: usize) -> Self {
        let n = worker_count.max(1);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .thread_name(|i| format!("nav-worker-{i}"))
            .start_handler(|i| {
                ae_threads::place(ae_threads::Role::Jobs);
                crate::thread_load::register(&format!("nav-worker-{i}"));
            })
            .build()
            .expect("build nav's job pool");
        Self {
            queues: Default::default(),
            sink: Arc::new(Sink {
                results: Mutex::new(BTreeMap::new()),
                discarded: Mutex::new(Default::default()),
                cv: Condvar::new(),
                busy_ns: AtomicU64::new(0),
            }),
            pool,
            worker_count: n,
            next_id: 1,
        }
    }

    pub fn busy_ns(&self) -> u64 {
        self.sink.busy_ns.load(Ordering::Relaxed)
    }

    pub fn submit(&mut self, job: WorkerJob) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        {
            let mut q = self.queues.lock().unwrap_or_else(|e| e.into_inner());
            if job.urgent() {
                q.urgent.push_back((id, job))
            } else {
                q.normal.push_back((id, job))
            }
        }
        let (queues, sink, n) = (Arc::clone(&self.queues), Arc::clone(&self.sink), self.worker_count);
        self.pool.spawn(move || run_next(&queues, &sink, n));
        id
    }

    /// Drop `value` on one of the pool's threads: freeing a hierarchy with
    /// its terrain (tens of MB) takes too long for a tick.
    pub fn free<T: Send + 'static>(&self, value: T) {
        self.pool.spawn(move || drop(value));
    }

    pub fn wait_for(&self, ids: &[u64]) {
        if ids.is_empty() {
            return;
        }
        crate::thread_load::idle(|| self.wait_for_inner(ids));
    }

    fn wait_for_inner(&self, ids: &[u64]) {
        let mut guard = match self.sink.results.lock() {
            Ok(g) => g,
            Err(e) => e.into_inner(),
        };
        loop {
            if ids.iter().all(|id| guard.contains_key(id)) {
                break;
            }
            guard = match self.sink.cv.wait(guard) {
                Ok(g) => g,
                Err(e) => e.into_inner(),
            };
        }
    }

    pub fn take(&self, id: u64) -> Option<WorkerResult> {
        self.sink.results.lock().ok()?.remove(&id)
    }

    /// Drop a result without blocking (obsolete job); late results are
    /// discarded when they arrive.
    pub fn discard(&self, id: u64) {
        // Lock order (discarded, then results) matches the worker side.
        let mut d = match self.sink.discarded.lock() {
            Ok(d) => d,
            Err(e) => e.into_inner(),
        };
        let removed = self
            .sink
            .results
            .lock()
            .map(|mut g| g.remove(&id).is_some())
            .unwrap_or(false);
        if !removed {
            d.insert(id);
        }
    }

    pub fn completed_count(&self) -> usize {
        self.sink.results.lock().map(|g| g.len()).unwrap_or(0)
    }
}

/// The jobs not begun are dropped; one that runs ends on its own.
impl Drop for ComputePool {
    fn drop(&mut self) {
        *self.queues.lock().unwrap_or_else(|e| e.into_inner()) = Queues::default();
    }
}

impl ComputePool {
    // Finish outstanding work without publishing it ahead of its due tick.
    pub(crate) fn save_pending(&self, ids: &[u64]) -> anyhow::Result<Vec<u8>> {
        self.wait_for(ids);
        let results = self
            .sink
            .results
            .lock()
            .map_err(|_| anyhow::anyhow!("nav results poisoned"))?;
        Ok(postcard::to_allocvec(&(self.next_id, &*results))?)
    }

    pub(crate) fn load_pending(
        &mut self,
        bytes: &[u8],
        expected: &[u64],
        matches: impl Fn(u64, &WorkerResult) -> bool,
    ) -> anyhow::Result<()> {
        let (next, saved): (u64, BTreeMap<u64, WorkerResult>) = postcard::from_bytes(bytes)?;
        anyhow::ensure!(
            saved.keys().copied().eq(expected.iter().copied()),
            "missing nav job result"
        );
        anyhow::ensure!(
            next > 0 && next < u64::MAX && saved.keys().all(|&id| id > 0 && id < next),
            "invalid nav job sequence"
        );
        anyhow::ensure!(
            saved.iter().all(|(&id, result)| matches(id, result)),
            "invalid nav job result"
        );
        self.next_id = next;
        *self
            .sink
            .results
            .lock()
            .map_err(|_| anyhow::anyhow!("nav results poisoned"))? = saved;
        Ok(())
    }
}
