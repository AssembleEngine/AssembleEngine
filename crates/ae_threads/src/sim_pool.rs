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
use rayon::{ThreadPool, ThreadPoolBuilder, Yield};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

/// A pool thread runs guests (wasmtime's stack limit is part of it) and may
/// take another piece of work while it waits inside one.
const STACK_BYTES: usize = 8 << 20;

/// Turns without work before a waiting thread offers its CPU to others, and
/// before it sleeps once no one uses the pool. Layers and the stream after a
/// tick follow each other faster than a wake-up.
const SPIN: u32 = 20_000;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// One turn of a wait for something another thread will do: run a piece of
/// the pool's rayon work if there is one, else spin.
fn wait_turn(idle: &mut u32) {
    if rayon::yield_now() == Some(Yield::Executed) {
        *idle = 0;
        return;
    }
    *idle = idle.saturating_add(1);
    if *idle < SPIN {
        std::hint::spin_loop();
    } else {
        std::thread::yield_now();
    }
}

/// Team work, called with the index of each thread that joins.
type Work = Arc<dyn Fn(usize) + Send + Sync>;

#[derive(Default)]
struct Board {
    work: Option<Work>,
    /// How many more threads may join.
    places: usize,
}

#[derive(Default)]
struct Team {
    board: Mutex<Board>,
    /// Work posted so far, so that a thread sees new work without the lock.
    posted: AtomicU64,
    /// Threads at the posted work.
    working: AtomicUsize,
    /// Calls that use the pool now.
    users: AtomicUsize,
    /// Threads in their loop.
    arrived: AtomicUsize,
    /// The pool is going away; `wake` is told of this and of a first user.
    over: Mutex<bool>,
    wake: Condvar,
}

impl Team {
    fn join(&self) -> Option<Work> {
        let mut board = lock(&self.board);
        board.places = board.places.checked_sub(1)?;
        self.working.fetch_add(1, Ordering::Relaxed);
        board.work.clone()
    }

    fn post(&self, work: Work, places: usize) {
        *lock(&self.board) = Board {
            work: Some(work),
            places,
        };
        self.posted.fetch_add(1, Ordering::Release);
    }

    /// Let no one else join, and wait for those who did. A thread busy with
    /// rayon work since the post is not waited for.
    fn close(&self) {
        *lock(&self.board) = Board::default();
        let mut idle = 0;
        while self.working.load(Ordering::Acquire) > 0 {
            wait_turn(&mut idle);
        }
    }

    /// Sleep until someone uses the pool; whether it is still there.
    fn sleep(&self) -> bool {
        let mut over = lock(&self.over);
        while !*over && self.users.load(Ordering::Acquire) == 0 {
            over = self.wake.wait(over).unwrap_or_else(PoisonError::into_inner);
        }
        !*over
    }
}

/// Pool thread `index`'s life.
fn reside(team: &Team, index: usize) {
    team.arrived.fetch_add(1, Ordering::Release);
    let (mut seen, mut idle) = (0, 0);
    loop {
        let posted = team.posted.load(Ordering::Acquire);
        if posted != seen {
            seen = posted;
            if let Some(work) = team.join() {
                work(index);
                drop(work);
                team.working.fetch_sub(1, Ordering::Release);
                idle = 0;
                continue;
            }
        }
        wait_turn(&mut idle);
        if idle >= SPIN && team.users.load(Ordering::Acquire) == 0 {
            if !team.sleep() {
                return;
            }
            idle = 0;
        }
    }
}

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
        while team.arrived.load(Ordering::Acquire) < threads {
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
        /// The pool's use by one call, also when it panics.
        struct User<'a>(&'a Team);
        impl Drop for User<'_> {
            fn drop(&mut self) {
                self.0.users.fetch_sub(1, Ordering::Release);
            }
        }
        if self.pool.current_thread_index().is_some() {
            return f();
        }
        {
            // Under the lock, so that a thread about to sleep sees it.
            let _over = lock(&self.team.over);
            self.team.users.fetch_add(1, Ordering::Release);
            self.team.wake.notify_all();
        }
        let _user = User(&self.team);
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
        *lock(&self.team.over) = true;
        self.team.wake.notify_all();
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
        /// Waits for the helpers on a panic too: they use what `own` borrows.
        struct Close<'a>(&'a Team);
        impl Drop for Close<'_> {
            fn drop(&mut self) {
                self.0.close();
            }
        }
        if helpers == 0 {
            return own();
        }
        self.pool.team.post(work, helpers);
        let _close = Close(&self.pool.team);
        own()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rayon::prelude::*;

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
