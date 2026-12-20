//! The sim's pool: rayon's threads, which also work as a team.
//!
//! A tick's work comes in two kinds. The host systems' parallel sections are
//! rayon work: pieces any thread may take, also while it waits for others.
//! The guests' systems are not: each thread has an instance of its own, and
//! one that waits inside a guest call must not enter it again. They are the
//! team's: a thread joins the posted work only from the bottom of its stack.
//!
//! So the threads never sit in rayon's own idle loop. Each lives in
//! [`reside`], which takes team work first, else a piece of rayon work, and
//! stays awake while anyone uses the pool. (Rayon's idle threads sleep after
//! a few microseconds, and it has no setting for that.) The loop must be at
//! the bottom of the stack: rayon runs a job it finds inside any wait, and a
//! loop started there would keep that wait from ending. So the pool is not
//! handed out before every thread is in its loop.

use crate::place::{Role, place};
use crate::team::{Team, Work, lock, reside};
use rayon::{ThreadPool, ThreadPoolBuilder};
use std::sync::{Arc, Mutex};

/// A pool thread runs guests (wasmtime's stack limit is part of it) and may
/// take another piece of work while it waits inside one.
const STACK_BYTES: usize = 8 << 20;

/// A pool for the sim's parallel work.
pub struct SimPool {
    pool: ThreadPool,
    team: Arc<Team>,
    /// Held by the one who leads the team.
    turn: Mutex<()>,
}

impl SimPool {
    pub fn new(threads: usize) -> Self {
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("sim-pool-{i}"))
            .stack_size(STACK_BYTES)
            .start_handler(move |index| {
                place(Role::SimPool { index, size: threads });
                crate::load::register(&format!("sim-pool-{index}"));
            })
            .build()
            .expect("build the sim's thread pool");
        let team = Arc::new(Team::default());
        let living = team.clone();
        pool.spawn_broadcast(move |ctx| reside(&living, ctx.index()));
        while team.arrived() < threads {
            std::thread::yield_now();
        }
        Self {
            pool,
            team,
            turn: Mutex::new(()),
        }
    }

    pub fn threads(&self) -> usize {
        self.pool.current_num_threads()
    }

    /// Run `f` on a thread of the pool, so that its rayon work runs here;
    /// the caller sleeps meanwhile. Inline on a thread of the pool.
    pub fn install<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        if self.pool.current_thread_index().is_some() {
            return f();
        }
        let _user = self.team.enter();
        self.pool.install(f)
    }

    /// [`Self::install`] for the one who posts work to the team. Others who
    /// want to lead wait their turn: not from a thread of the pool.
    pub fn lead<R: Send>(&self, f: impl FnOnce(&Lead<'_>) -> R + Send) -> R {
        assert!(
            self.pool.current_thread_index().is_none(),
            "a thread of the pool cannot wait to lead it"
        );
        let _turn = lock(&self.turn);
        self.install(|| {
            let index = self.pool.current_thread_index().expect("a thread of the pool");
            f(&Lead { pool: self, index })
        })
    }
}

/// The threads leave on their own.
impl Drop for SimPool {
    fn drop(&mut self) {
        self.team.end();
    }
}

/// The pool's team, led by the calling thread.
pub struct Lead<'a> {
    pool: &'a SimPool,
    /// The calling thread's index.
    pub index: usize,
}

impl Lead<'_> {
    /// Threads that may work at once, the lead with them.
    pub fn threads(&self) -> usize {
        self.pool.threads()
    }

    /// Let up to `helpers` threads call `work` with their index, each at
    /// most a few times, while this one runs `own`. Returns when all that
    /// joined are done.
    pub fn beside<R>(&self, helpers: usize, work: Work, own: impl FnOnce() -> R) -> R {
        self.pool.team.beside(helpers, work, own)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rayon::prelude::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Leads from several threads, with rayon work inside the team's, beside
    /// installs: every wait ends and no thread joins twice at a time.
    #[test]
    fn team_and_rayon_work_mix() {
        let pool = SimPool::new(4);
        let sum = |n: u32| (0..n).into_par_iter().with_max_len(8).sum::<u32>();
        std::thread::scope(|s| {
            for _ in 0..3 {
                s.spawn(|| {
                    for _ in 0..300 {
                        pool.lead(|lead| {
                            let inside: Arc<Vec<AtomicUsize>> = Arc::new((0..4).map(|_| AtomicUsize::new(0)).collect());
                            let counts = inside.clone();
                            let work = move |index: usize| {
                                assert_eq!(counts[index].fetch_add(1, Ordering::SeqCst), 0);
                                assert_eq!((0..500u32).into_par_iter().with_max_len(8).sum::<u32>(), 124_750);
                                counts[index].fetch_sub(1, Ordering::SeqCst);
                            };
                            let work = Arc::new(work);
                            let own = work.clone();
                            assert_eq!(lead.beside(3, work, || (own(lead.index), sum(1000)).1), 499_500);
                            assert!(inside.iter().all(|c| c.load(Ordering::SeqCst) == 0));
                        });
                    }
                });
            }
            s.spawn(|| (0..300).for_each(|_| assert_eq!(pool.install(|| sum(2000)), 1_999_000)));
        });
    }

    #[test]
    fn a_sleeping_pool_wakes() {
        let pool = SimPool::new(2);
        for _ in 0..3 {
            std::thread::sleep(std::time::Duration::from_millis(30));
            assert_eq!(pool.install(rayon::current_num_threads), 2);
        }
    }
}
