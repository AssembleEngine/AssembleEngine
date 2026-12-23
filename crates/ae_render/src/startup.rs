//! The window's startup, phase by phase: one `[startup]` line on stderr per
//! phase, with when it ended (seconds since [`begin`]) and how long it took.
//!
//! Silent until [`begin`] is called (the client does, at the start of its
//! run), so tests and tools that share these paths print nothing.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

static START: OnceLock<Instant> = OnceLock::new();
/// Pipelines created so far, and their time in ns.
static PIPELINES: AtomicU64 = AtomicU64::new(0);
static PIPELINE_NS: AtomicU64 = AtomicU64::new(0);

/// Start the clock: phases from now on are printed.
pub fn begin() {
    START.get_or_init(Instant::now);
}

/// Whether phases are printed.
pub fn on() -> bool {
    START.get().is_some()
}

/// The phase `what`, begun at `since`, ended now.
pub fn log(what: &str, since: Instant) {
    if let Some(start) = START.get() {
        let thread = std::thread::current();
        eprintln!(
            "[startup] {:6.2} s  {:<10} {what}: {:.0} ms",
            start.elapsed().as_secs_f32(),
            thread.name().unwrap_or("?"),
            since.elapsed().as_secs_f64() * 1e3
        );
    }
}

/// A pipeline made since `since` (counted whether or not phases print).
pub fn pipeline(since: Instant) {
    PIPELINES.fetch_add(1, Ordering::Relaxed);
    PIPELINE_NS.fetch_add(since.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

/// The pipelines made so far: how many, and their time in ms.
pub fn pipelines() -> (u64, f64) {
    (
        PIPELINES.load(Ordering::Relaxed),
        PIPELINE_NS.load(Ordering::Relaxed) as f64 * 1e-6,
    )
}

/// Run `f` as the phase `what`.
pub fn phase<T>(what: &str, f: impl FnOnce() -> T) -> T {
    let since = Instant::now();
    let result = f();
    log(what, since);
    result
}
