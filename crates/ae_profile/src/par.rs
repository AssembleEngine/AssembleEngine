//! Parallel-section statistics, per call site: how much work each section
//! had, how long it took on the wall clock, how much thread time its pieces
//! took, and how many threads ran them. Meant for deciding where a section
//! should stay serial, how wide it should go, and whether pools crowd each
//! other.
//!
//! Off by default; [`enable`] turns it on. Off, a section costs one relaxed
//! load. Unlike the Tracy zones it is always compiled, so a release build
//! can report it.
//!
//! Measurement only: nothing here may feed back into the simulation.
//!
//! A call site opens a [`Section`] (named, keyed by its source location)
//! and wraps each piece of work in a [`Section::chunk`] guard, on whatever
//! thread runs it. When the section ends its wall time, the pieces' summed
//! busy time and the threads they ran on are added to the site's totals,
//! bucketed by log2 of the item count. A section with no chunks ran on the
//! caller alone: its busy time is its wall time.
//!
//! [`threads`] samples the process's threads from `/proc` (Linux): CPU time,
//! time spent runnable but waiting for a CPU, and involuntary context
//! switches. The waiting time is the direct sign of more busy threads than
//! cores, which a count of running chunks cannot see (pools spin before they
//! sleep).

use std::collections::HashMap;
use std::panic::Location;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

static ENABLED: AtomicBool = AtomicBool::new(false);
/// Chunks running now, over every section.
static RUNNING: AtomicUsize = AtomicUsize::new(0);
static SITES: Mutex<Option<HashMap<Key, Totals>>> = Mutex::new(None);

/// Turn recording on or off. Sections open when it changes are recorded or
/// dropped as they were opened.
pub fn enable(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Forget every site's totals and every gauge.
pub fn reset() {
    *SITES.lock().unwrap_or_else(|e| e.into_inner()) = None;
    *GAUGES.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

static GAUGES: Mutex<Option<std::collections::BTreeMap<&'static str, Gauge>>> = Mutex::new(None);

/// A count sampled over time (units, live commands, cache sizes): what a
/// section's cost may follow. See [`gauge`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Gauge {
    pub samples: u64,
    pub sum: f64,
    pub min: f64,
    pub max: f64,
    pub last: f64,
}

impl Gauge {
    pub fn mean(&self) -> f64 {
        self.sum / self.samples.max(1) as f64
    }
}

/// Record one sample of the count `name`, when recording is on.
pub fn gauge(name: &'static str, value: f64) {
    if !enabled() {
        return;
    }
    let mut gauges = GAUGES.lock().unwrap_or_else(|e| e.into_inner());
    let g = gauges.get_or_insert_with(Default::default).entry(name).or_default();
    if g.samples == 0 {
        g.min = value;
        g.max = value;
    }
    g.samples += 1;
    g.sum += value;
    g.min = g.min.min(value);
    g.max = g.max.max(value);
    g.last = value;
}

/// Every gauge, by name.
pub fn gauges() -> Vec<(&'static str, Gauge)> {
    let gauges = GAUGES.lock().unwrap_or_else(|e| e.into_inner());
    gauges.iter().flatten().map(|(k, g)| (*k, *g)).collect()
}

/// A text table of [`gauges`]; empty when there are none.
pub fn format_gauges(gauges: &[(&'static str, Gauge)]) -> String {
    use std::fmt::Write;
    let mut s = String::new();
    if gauges.is_empty() {
        return s;
    }
    let _ = writeln!(
        s,
        "  {:>8} {:>11} {:>11} {:>11} {:>11}  gauge",
        "samples", "mean", "min", "max", "last"
    );
    for (name, g) in gauges {
        let _ = writeln!(
            s,
            "  {:>8} {:>11.1} {:>11.1} {:>11.1} {:>11.1}  {}",
            g.samples,
            g.mean(),
            g.min,
            g.max,
            g.last,
            name
        );
    }
    s
}

/// Buckets by item count: bucket `b > 0` holds sections of `2^(b-1)` to
/// `2^b - 1` items; bucket 0 holds empty ones.
pub const BUCKETS: usize = 41;

fn bucket(items: u64) -> usize {
    (u64::BITS - items.leading_zeros()).min(BUCKETS as u32 - 1) as usize
}

/// Smallest item count of bucket `b`.
pub fn bucket_floor(b: usize) -> u64 {
    if b == 0 { 0 } else { 1 << (b - 1) }
}

/// A section's name: fixed, or made at run time (a schedule layer's).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Name {
    Static(&'static str),
    Shared(Arc<str>),
}

impl Name {
    pub fn as_str(&self) -> &str {
        match self {
            Name::Static(s) => s,
            Name::Shared(s) => s,
        }
    }
}

impl From<&'static str> for Name {
    fn from(s: &'static str) -> Self {
        Name::Static(s)
    }
}

impl From<Arc<str>> for Name {
    fn from(s: Arc<str>) -> Self {
        Name::Shared(s)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Key {
    name: Name,
    file: &'static str,
    line: u32,
    pool: u32,
    in_pool: bool,
}

/// Totals over a set of sections.
#[derive(Clone, Copy, Debug, Default)]
pub struct Bucket {
    pub calls: u64,
    /// Sections whose chunks ran on more than one thread.
    pub parallel_calls: u64,
    pub items: u64,
    pub wall_ns: u64,
    /// Summed busy time of the chunks; for a section without chunks, its
    /// wall time. Excludes opaque sections.
    pub busy_ns: u64,
    /// Wall time of the sections `busy_ns` covers.
    pub timed_wall_ns: u64,
    pub chunks: u64,
    /// Distinct threads that ran chunks, summed over sections.
    pub threads: u64,
    /// Sections whose pieces could not be timed (a library's parallel sort).
    pub opaque_calls: u64,
}

impl Bucket {
    fn add(&mut self, o: &Bucket) {
        self.calls += o.calls;
        self.parallel_calls += o.parallel_calls;
        self.items += o.items;
        self.wall_ns += o.wall_ns;
        self.busy_ns += o.busy_ns;
        self.timed_wall_ns += o.timed_wall_ns;
        self.chunks += o.chunks;
        self.threads += o.threads;
        self.opaque_calls += o.opaque_calls;
    }

    /// Threads kept busy on average: busy time over wall time.
    pub fn parallelism(&self) -> Option<f64> {
        (self.timed_wall_ns > 0).then(|| self.busy_ns as f64 / self.timed_wall_ns as f64)
    }
}

#[derive(Clone, Debug)]
struct Totals {
    buckets: [Bucket; BUCKETS],
    /// Most chunks seen running at once (over all sections) when one of
    /// this site's started.
    peak_running: u64,
}

/// One site's totals, from [`report`].
#[derive(Clone, Debug)]
pub struct Site {
    pub name: String,
    pub file: &'static str,
    pub line: u32,
    /// Threads of the pool the section ran on (the caller included when it
    /// takes chunks).
    pub pool: u32,
    /// The caller was already one of the pool's threads.
    pub in_pool: bool,
    pub total: Bucket,
    /// Non-empty buckets: (bucket index, totals).
    pub buckets: Vec<(usize, Bucket)>,
    pub peak_running: u64,
}

/// Every site's totals, the busiest (wall time) first.
pub fn report() -> Vec<Site> {
    let sites = SITES.lock().unwrap_or_else(|e| e.into_inner());
    let mut out: Vec<Site> = sites
        .iter()
        .flatten()
        .map(|(k, t)| {
            let mut total = Bucket::default();
            let mut buckets = Vec::new();
            for (b, v) in t.buckets.iter().enumerate() {
                if v.calls > 0 {
                    total.add(v);
                    buckets.push((b, *v));
                }
            }
            Site {
                name: k.name.as_str().to_string(),
                file: k.file,
                line: k.line,
                pool: k.pool,
                in_pool: k.in_pool,
                total,
                buckets,
                peak_running: t.peak_running,
            }
        })
        .collect();
    out.sort_by(|a, b| b.total.wall_ns.cmp(&a.total.wall_ns).then(a.name.cmp(&b.name)));
    out
}

/// A text table of [`report`]'s sites: totals per site, then per bucket for
/// sites with more than one.
pub fn format_report(sites: &[Site]) -> String {
    use std::fmt::Write;
    let mut s = String::new();
    let _ = writeln!(
        s,
        "  {:>4} {:>8} {:>6} {:>9} {:>9} {:>9} {:>5} {:>5} {:>4}  section (site)",
        "pool", "calls", "par%", "items/c", "µs/call", "total ms", "par", "thr", "peak"
    );
    let row = |s: &mut String, label: &str, pool: u32, b: &Bucket, peak: Option<u64>, site: &str| {
        let calls = b.calls.max(1) as f64;
        let par = b.parallelism().map_or("-".into(), |p| format!("{p:.2}"));
        let thr = if b.calls > b.opaque_calls {
            format!("{:.1}", b.threads as f64 / (b.calls - b.opaque_calls) as f64)
        } else {
            "-".into()
        };
        let _ = writeln!(
            s,
            "  {:>4} {:>8} {:>6.1} {:>9.0} {:>9.1} {:>9.2} {:>5} {:>5} {:>4}  {}{}",
            pool,
            b.calls,
            100.0 * b.parallel_calls as f64 / calls,
            b.items as f64 / calls,
            b.wall_ns as f64 / calls / 1e3,
            b.wall_ns as f64 / 1e6,
            par,
            thr,
            peak.map_or(String::new(), |p| p.to_string()),
            label,
            site
        );
    };
    for site in sites {
        let label = format!("{}{}", site.name, if site.in_pool { "" } else { " (ext)" });
        let at = format!(" ({}:{})", site.file, site.line);
        row(&mut s, &label, site.pool, &site.total, Some(site.peak_running), &at);
        if site.buckets.len() > 1 {
            for (b, v) in &site.buckets {
                row(
                    &mut s,
                    &format!("  {}+ items", bucket_floor(*b)),
                    site.pool,
                    v,
                    None,
                    "",
                );
            }
        }
    }
    s
}

/// A parallel section being timed; see the module docs. Records when
/// dropped.
#[must_use = "the section is recorded when it is dropped"]
pub struct Section {
    live: Option<Live>,
}

struct Live {
    key: Key,
    items: u64,
    start: Instant,
    busy_ns: AtomicU64,
    chunks: AtomicU64,
    /// Bits by [`thread_bit`].
    threads: AtomicU64,
    peak: AtomicUsize,
    opaque: bool,
}

/// Open a section named `name` at the caller's location, over `items`
/// items, on a pool of `pool` threads; `in_pool` when the caller is one of
/// them.
#[inline]
#[track_caller]
pub fn section(name: &'static str, items: usize, pool: usize, in_pool: bool) -> Section {
    if !enabled() {
        return Section { live: None };
    }
    section_at(name, Location::caller(), items, pool, in_pool)
}

/// [`section`] at a given location, for a helper that takes its caller's
/// (`#[track_caller]`), and with a name made at run time if need be.
pub fn section_at(
    name: impl Into<Name>,
    at: &'static Location<'static>,
    items: usize,
    pool: usize,
    in_pool: bool,
) -> Section {
    if !enabled() {
        return Section { live: None };
    }
    Section {
        live: Some(Live {
            key: Key {
                name: name.into(),
                file: at.file(),
                line: at.line(),
                pool: pool as u32,
                in_pool,
            },
            items: items as u64,
            start: Instant::now(),
            busy_ns: AtomicU64::new(0),
            chunks: AtomicU64::new(0),
            threads: AtomicU64::new(0),
            peak: AtomicUsize::new(0),
            opaque: false,
        }),
    }
}

/// Record a span timed elsewhere (a pipeline phase, a host system): its
/// wall time only, since it may hold sections of its own. Shown with no
/// parallelism or threads.
pub fn record_span(name: impl Into<Name>, at: &'static Location<'static>, wall_ns: u64) {
    if !enabled() {
        return;
    }
    let key = Key {
        name: name.into(),
        file: at.file(),
        line: at.line(),
        pool: 1,
        in_pool: true,
    };
    let b = Bucket {
        calls: 1,
        wall_ns,
        opaque_calls: 1,
        ..Bucket::default()
    };
    let mut sites = SITES.lock().unwrap_or_else(|e| e.into_inner());
    let t = sites
        .get_or_insert_with(HashMap::new)
        .entry(key)
        .or_insert_with(|| Totals {
            buckets: [Bucket::default(); BUCKETS],
            peak_running: 0,
        });
    t.buckets[0].add(&b);
}

/// Distinct threads get distinct bits, modulo 64.
fn thread_bit() -> u64 {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    thread_local! {
        static BIT: u64 = 1 << (NEXT.fetch_add(1, Ordering::Relaxed) % 64);
    }
    BIT.with(|b| *b)
}

impl Section {
    /// The section's pieces run inside a library (a parallel sort) and
    /// cannot be timed: only its wall time is recorded.
    pub fn opaque(mut self) -> Self {
        if let Some(l) = &mut self.live {
            l.opaque = true;
        }
        self
    }

    /// Time one piece of the section on the calling thread.
    #[inline]
    pub fn chunk(&self) -> Chunk<'_> {
        Chunk {
            live: self.live.as_ref().map(|l| {
                let running = RUNNING.fetch_add(1, Ordering::Relaxed) + 1;
                l.peak.fetch_max(running, Ordering::Relaxed);
                (l, Instant::now())
            }),
        }
    }

    /// Add a piece timed elsewhere (a worker that reports its own busy
    /// time, under a [`running`] guard whose [`Running::at_start`] is
    /// `running`); `thread` tells pieces from distinct threads apart.
    pub fn add_chunk(&self, busy_ns: u64, thread: usize, running: usize) {
        if let Some(l) = &self.live {
            l.peak.fetch_max(running, Ordering::Relaxed);
            l.busy_ns.fetch_add(busy_ns, Ordering::Relaxed);
            l.chunks.fetch_add(1, Ordering::Relaxed);
            l.threads.fetch_or(1 << (thread % 64), Ordering::Relaxed);
        }
    }
}

impl Drop for Section {
    fn drop(&mut self) {
        let Some(l) = self.live.take() else {
            return;
        };
        let wall_ns = l.start.elapsed().as_nanos() as u64;
        let chunks = l.chunks.load(Ordering::Relaxed);
        let threads = l.threads.load(Ordering::Relaxed).count_ones() as u64;
        let mut b = Bucket {
            calls: 1,
            items: l.items,
            wall_ns,
            ..Bucket::default()
        };
        if l.opaque {
            b.opaque_calls = 1;
            b.parallel_calls = 1;
        } else {
            b.chunks = chunks;
            b.threads = threads.max(1);
            b.parallel_calls = (threads > 1) as u64;
            b.busy_ns = if chunks == 0 {
                wall_ns
            } else {
                l.busy_ns.load(Ordering::Relaxed)
            };
            b.timed_wall_ns = wall_ns;
        }
        let peak = l.peak.load(Ordering::Relaxed) as u64;
        let mut sites = SITES.lock().unwrap_or_else(|e| e.into_inner());
        let t = sites
            .get_or_insert_with(HashMap::new)
            .entry(l.key)
            .or_insert_with(|| Totals {
                buckets: [Bucket::default(); BUCKETS],
                peak_running: 0,
            });
        t.buckets[bucket(l.items)].add(&b);
        t.peak_running = t.peak_running.max(peak);
    }
}

/// Count work outside any section's chunks (a worker that times itself for
/// [`Section::add_chunk`], a background job) among the pieces running now,
/// so other sites' peaks see it.
#[inline]
pub fn running() -> Running {
    Running {
        at_start: enabled().then(|| RUNNING.fetch_add(1, Ordering::Relaxed) + 1),
    }
}

/// Guard of [`running`].
pub struct Running {
    at_start: Option<usize>,
}

impl Running {
    /// Pieces running when the guard was taken, itself included; 0 when not
    /// recording.
    pub fn at_start(&self) -> usize {
        self.at_start.unwrap_or(0)
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        if self.at_start.is_some() {
            RUNNING.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

/// Guard of [`Section::chunk`].
pub struct Chunk<'a> {
    live: Option<(&'a Live, Instant)>,
}

impl Drop for Chunk<'_> {
    fn drop(&mut self) {
        if let Some((l, start)) = self.live.take() {
            l.busy_ns
                .fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
            l.chunks.fetch_add(1, Ordering::Relaxed);
            l.threads.fetch_or(thread_bit(), Ordering::Relaxed);
            RUNNING.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

/// One thread of the process, from `/proc/self/task`.
#[derive(Clone, Debug)]
pub struct ThreadSample {
    pub tid: u32,
    pub name: String,
    /// Time on a CPU.
    pub cpu_ns: u64,
    /// Time runnable but waiting for a CPU.
    pub wait_ns: u64,
    pub involuntary_switches: u64,
}

/// Every live thread of the process. Empty where `/proc` has no
/// `schedstat` (not Linux, or a kernel without schedstats).
pub fn threads() -> Vec<ThreadSample> {
    let Ok(dir) = std::fs::read_dir("/proc/self/task") else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in dir.flatten() {
        let Some(tid) = entry.file_name().to_str().and_then(|s| s.parse().ok()) else {
            continue;
        };
        let path = entry.path();
        let Ok(sched) = std::fs::read_to_string(path.join("schedstat")) else {
            continue;
        };
        let mut f = sched.split_whitespace().map(|v| v.parse::<u64>().unwrap_or(0));
        let (cpu_ns, wait_ns) = (f.next().unwrap_or(0), f.next().unwrap_or(0));
        let name = std::fs::read_to_string(path.join("comm"))
            .unwrap_or_default()
            .trim()
            .to_string();
        let involuntary_switches = std::fs::read_to_string(path.join("status"))
            .ok()
            .and_then(|s| {
                s.lines()
                    .find_map(|l| l.strip_prefix("nonvoluntary_ctxt_switches:"))
                    .and_then(|v| v.trim().parse().ok())
            })
            .unwrap_or(0);
        out.push(ThreadSample {
            tid,
            name,
            cpu_ns,
            wait_ns,
            involuntary_switches,
        });
    }
    out.sort_by_key(|t| t.tid);
    out
}

/// A group of threads' use between two [`threads`] samples.
#[derive(Clone, Debug, Default)]
pub struct ThreadGroup {
    /// The threads' name without its trailing number (`sim-worker-3` →
    /// `sim-worker-`).
    pub name: String,
    pub threads: u32,
    pub cpu_ns: u64,
    pub wait_ns: u64,
    pub involuntary_switches: u64,
}

/// Use between `before` and `after`, grouped by thread name; threads that
/// started in between count from zero, threads that ended are missing.
pub fn thread_groups(before: &[ThreadSample], after: &[ThreadSample]) -> Vec<ThreadGroup> {
    let mut groups: Vec<ThreadGroup> = Vec::new();
    for t in after {
        let base = before.iter().find(|b| b.tid == t.tid);
        let name = t.name.trim_end_matches(|c: char| c.is_ascii_digit()).to_string();
        let i = match groups.iter().position(|g| g.name == name) {
            Some(i) => i,
            None => {
                groups.push(ThreadGroup {
                    name,
                    ..ThreadGroup::default()
                });
                groups.len() - 1
            }
        };
        let g = &mut groups[i];
        g.threads += 1;
        g.cpu_ns += t.cpu_ns - base.map_or(0, |b| b.cpu_ns.min(t.cpu_ns));
        g.wait_ns += t.wait_ns - base.map_or(0, |b| b.wait_ns.min(t.wait_ns));
        g.involuntary_switches +=
            t.involuntary_switches - base.map_or(0, |b| b.involuntary_switches.min(t.involuntary_switches));
    }
    groups.sort_by_key(|g| std::cmp::Reverse(g.cpu_ns));
    groups
}

/// A text table of [`thread_groups`] over `wall_ns` of wall time.
pub fn format_thread_groups(groups: &[ThreadGroup], wall_ns: u64) -> String {
    use std::fmt::Write;
    let mut s = String::new();
    let wall = wall_ns.max(1) as f64;
    let _ = writeln!(
        s,
        "  {:<24} {:>7} {:>10} {:>8} {:>10} {:>8} {:>10}",
        "threads", "count", "cpu ms", "cores", "wait ms", "wait %", "invol sw"
    );
    let mut total = ThreadGroup::default();
    for g in groups {
        total.threads += g.threads;
        total.cpu_ns += g.cpu_ns;
        total.wait_ns += g.wait_ns;
        total.involuntary_switches += g.involuntary_switches;
    }
    total.name = "(all)".into();
    for g in groups.iter().chain([&total]) {
        let _ = writeln!(
            s,
            "  {:<24} {:>7} {:>10.1} {:>8.2} {:>10.1} {:>8.1} {:>10}",
            g.name,
            g.threads,
            g.cpu_ns as f64 / 1e6,
            g.cpu_ns as f64 / wall,
            g.wait_ns as f64 / 1e6,
            100.0 * g.wait_ns as f64 / (g.cpu_ns + g.wait_ns).max(1) as f64,
            g.involuntary_switches
        );
    }
    s
}
