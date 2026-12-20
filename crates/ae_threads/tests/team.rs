//! The sim pool's team (`src/team.rs`, the file itself) under `loom`, which
//! runs each scenario in every order its threads can interleave, with the
//! stale reads the atomics' orderings allow. Rayon is not modelled: a waiting
//! thread finds no rayon work here.

/// The team's `env` on `loom`.
mod env {
    pub use loom::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    pub use loom::sync::{Condvar, Mutex, MutexGuard};

    /// A thread without work or user sleeps at once.
    pub const SPIN: u32 = 1;

    pub fn wait_turn(idle: &mut u32) {
        *idle = idle.saturating_add(1);
        // `loom` runs another thread after a yield, so one before the first
        // sleep would hide every order in which that sleep comes first.
        if *idle > SPIN {
            loom::thread::yield_now();
        }
    }
}
#[allow(dead_code)] // `arrived`: the pool's start, on rayon's threads
#[path = "../src/team.rs"]
mod team;

use loom::cell::UnsafeCell;
use loom::sync::Notify;
use loom::thread::JoinHandle;
use std::sync::Arc;
use team::{Team, reside};

/// A value the work shares with the caller without a lock: `loom` fails on two
/// accesses that the team does not order.
struct Shared(UnsafeCell<usize>);
// SAFETY: `loom` checks every access.
unsafe impl Sync for Shared {}

impl Shared {
    fn new() -> loom::sync::Arc<Self> {
        loom::sync::Arc::new(Self(UnsafeCell::new(0)))
    }
    fn get(&self) -> usize {
        self.0.with(|v| unsafe { *v })
    }
    fn add_one(&self) {
        self.0.with_mut(|v| unsafe { *v += 1 })
    }
}

/// A team of `n` threads; end it with [`finish`].
fn start(n: usize) -> (loom::sync::Arc<Team>, Vec<JoinHandle<()>>) {
    let team = loom::sync::Arc::new(Team::default());
    let threads = (0..n)
        .map(|i| {
            let team = team.clone();
            loom::thread::spawn(move || reside(&team, i))
        })
        .collect();
    (team, threads)
}

/// Every thread leaves, asleep or not.
fn finish(team: &Team, threads: Vec<JoinHandle<()>>) {
    team.end();
    threads.into_iter().for_each(|t| t.join().unwrap());
}

/// Every order with at most `preemptions` switches away from a thread that
/// could go on (`None`: every order).
fn check(preemptions: Option<usize>, f: impl Fn() + Send + Sync + 'static) {
    let mut model = loom::model::Builder::new();
    model.preemption_bound = preemptions;
    model.check(f);
}

/// A user wakes a thread that sleeps or is about to: the caller blocks until
/// the thread has run the work, so a lost wake-up is a deadlock.
#[test]
fn no_wake_up_is_lost() {
    check(None, || {
        let (team, threads) = start(1);
        let ran = loom::sync::Arc::new(Notify::new());
        {
            let _user = team.enter();
            let told = ran.clone();
            team.beside(1, Arc::new(move |_| told.notify()), || ran.wait());
        }
        finish(&team, threads);
    });
}

/// `beside` returns after its helpers: the caller may then change what they
/// read. Twice, so that a thread late for the first work meets the second.
#[test]
fn helpers_are_done_when_beside_returns() {
    check(Some(3), || {
        let (team, threads) = start(1);
        let borrowed = Shared::new();
        {
            let _user = team.enter();
            for round in 0..2 {
                let read = borrowed.clone();
                let work = Arc::new(move |_| assert_eq!(read.get(), round));
                team.beside(1, work, || ());
                borrowed.add_one();
            }
        }
        finish(&team, threads);
    });
}

/// Two threads, one place: never both at the work. No user keeps them awake:
/// `loom` may let two threads that spin take turns for ever, so here one
/// without work soon sleeps.
#[test]
fn no_more_join_than_were_asked() {
    check(Some(3), || {
        let (team, threads) = start(2);
        let alone = Shared::new();
        let counted = alone.clone();
        team.beside(1, Arc::new(move |_| counted.add_one()), || ());
        assert!(alone.get() <= 1);
        finish(&team, threads);
    });
}
