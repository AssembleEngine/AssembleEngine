//! The hang watch: a guest call that never returns ends the process with a
//! message that names it, in place of a tick that never ends.
//!
//! The sim's WASM runs without fuel or epoch interruption (each costs about
//! 10% a row), so nothing can stop a call from outside. Each worker notes the
//! call it is in ([`Watch::enter`]: four atomic stores a work range), and one
//! thread for the process looks at the notes once a second. A call it finds
//! [`limit`] times in a row is reported on stderr, and the process aborts: a
//! fatal local error, never an outcome the sim sees.
//!
//! The thread counts its own looks, not wall time, so a process stopped in a
//! debugger or a machine that slept is not taken for a hang.
//!
//! A unit script that loops without waiting is mostly caught before this, by
//! a trap that names its unit (`ae_sdk::script::MOST_CALLS`).

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};
use std::time::Duration;

/// Seconds a guest call may take: `AE_HANG_SECONDS`, by default 10; 0 turns
/// the watch off.
pub fn limit() -> u32 {
    static LIMIT: OnceLock<u32> = OnceLock::new();
    *LIMIT.get_or_init(|| match std::env::var("AE_HANG_SECONDS") {
        Ok(s) => s.trim().parse().unwrap_or_else(|_| {
            eprintln!("AE_HANG_SECONDS={s} is not a whole number of seconds: 10 is used");
            10
        }),
        Err(_) => 10,
    })
}

/// The call one worker is in. A cache line of its own: only its worker
/// writes it.
#[derive(Default)]
#[repr(align(64))]
struct Slot {
    /// Calls entered and left: odd inside one.
    calls: AtomicU64,
    tick: AtomicU64,
    /// Index into the module's systems.
    system: AtomicU32,
    range: AtomicU32,
}

/// The calls of one runtime's workers.
pub struct Watch {
    /// The module's systems, by index.
    names: Vec<String>,
    slots: Box<[Slot]>,
}

/// A call in progress; dropped, it is over (also when it trapped).
pub struct Inside<'a>(&'a Slot);

impl Drop for Inside<'_> {
    fn drop(&mut self) {
        self.0.calls.fetch_add(1, Ordering::Release);
    }
}

impl Watch {
    /// A watch over `workers` workers, looked at for as long as it lives.
    pub fn new(names: Vec<String>, workers: usize) -> Arc<Self> {
        let watch = Arc::new(Self {
            names,
            slots: (0..workers).map(|_| Slot::default()).collect(),
        });
        if limit() > 0 {
            look_after(&watch);
        }
        watch
    }

    /// `worker` calls `system` (an index into the module's) on `range`.
    #[inline]
    pub fn enter(&self, worker: usize, system: usize, range: u32, tick: u64) -> Inside<'_> {
        let slot = &self.slots[worker];
        slot.tick.store(tick, Ordering::Relaxed);
        slot.system.store(system as u32, Ordering::Relaxed);
        slot.range.store(range, Ordering::Relaxed);
        slot.calls.fetch_add(1, Ordering::Release);
        Inside(slot)
    }
}

/// A watch the thread looks at, and by worker the call count it last saw and
/// how many looks in a row it was the same call.
struct Seen {
    watch: Weak<Watch>,
    slots: Vec<(u64, u32)>,
}

impl Seen {
    /// One look: the worker whose call was found `limit` times in a row.
    fn look(&mut self, watch: &Watch, limit: u32) -> Option<usize> {
        let mut hung = None;
        for (i, (slot, (last, looks))) in watch.slots.iter().zip(&mut self.slots).enumerate() {
            let calls = slot.calls.load(Ordering::Acquire);
            *looks = if calls % 2 == 1 && calls == *last {
                *looks + 1
            } else {
                0
            };
            *last = calls;
            if *looks >= limit {
                hung = hung.or(Some(i));
            }
        }
        hung
    }
}

/// Add `watch` to those the process's one watching thread looks at.
fn look_after(watch: &Arc<Watch>) {
    static WATCHED: Mutex<Vec<Seen>> = Mutex::new(Vec::new());
    static THREAD: OnceLock<()> = OnceLock::new();
    let watched = || WATCHED.lock().unwrap_or_else(PoisonError::into_inner);
    watched().push(Seen {
        watch: Arc::downgrade(watch),
        slots: vec![(0, 0); watch.slots.len()],
    });
    THREAD.get_or_init(|| {
        let started = std::thread::Builder::new().name("sim-watch".into()).spawn(move || {
            ae_threads::place(ae_threads::Role::Background);
            loop {
                std::thread::sleep(Duration::from_secs(1));
                watched().retain_mut(|seen| {
                    let Some(watch) = seen.watch.upgrade() else {
                        return false;
                    };
                    if let Some(worker) = seen.look(&watch, limit()) {
                        report(&watch, worker);
                        std::process::abort();
                    }
                    true
                });
            }
        });
        if let Err(e) = started {
            eprintln!("no thread to watch the sim for hangs: {e}");
        }
    });
}

fn report(watch: &Watch, worker: usize) {
    let slot = &watch.slots[worker];
    let system = slot.system.load(Ordering::Relaxed) as usize;
    eprintln!(
        "the sim hangs: system `{}` (tick {}, work range {}) has not returned for {} s. It has a loop that never \
         ends; in a unit script, one with a way round without an `.await`. The process ends here. \
         (AE_HANG_SECONDS sets the limit, 0 turns it off.)",
        watch.names.get(system).map_or("?", |n| n),
        slot.tick.load(Ordering::Relaxed),
        slot.range.load(Ordering::Relaxed),
        limit(),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only one call seen `limit` times in a row is a hang: not a worker
    /// that is idle, nor one in another call at each look.
    #[test]
    fn only_a_call_that_stays_is_a_hang() {
        let watch = Watch {
            names: vec!["a".into()],
            slots: (0..2).map(|_| Slot::default()).collect(),
        };
        let mut seen = Seen {
            watch: Weak::new(),
            slots: vec![(0, 0); 2],
        };
        for tick in 0..5 {
            let _busy = watch.enter(0, 0, 0, tick);
            assert_eq!(seen.look(&watch, 2), None);
        }
        let stuck = watch.enter(1, 0, 3, 5);
        assert_eq!(seen.look(&watch, 2), None);
        assert_eq!(seen.look(&watch, 2), None);
        assert_eq!(seen.look(&watch, 2), Some(1));
        drop(stuck);
        assert_eq!(seen.look(&watch, 2), None);
    }
}
