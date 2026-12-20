//! The sim pool's threads as a team: how they take posted work, stay awake
//! while the pool is used, and sleep ([`crate::sim_pool`] says why).
//!
//! Everything shared comes from `env`, so that `tests/team.rs` can run this
//! file under `loom`.

use super::env::{AtomicU64, AtomicUsize, Condvar, Mutex, MutexGuard, Ordering, SPIN, wait_turn};
use std::sync::{Arc, PoisonError};

pub fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Team work, called with the index of each thread that joins.
pub type Work = Arc<dyn Fn(usize) + Send + Sync>;

#[derive(Default)]
struct Board {
    work: Option<Work>,
    /// How many more threads may join.
    places: usize,
}

#[derive(Default)]
pub struct Team {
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

/// The pool's use by one call, also when it panics.
pub struct User<'a>(&'a Team);

impl Drop for User<'_> {
    fn drop(&mut self) {
        self.0.users.fetch_sub(1, Ordering::Release);
    }
}

impl Team {
    /// Threads in their loop.
    pub fn arrived(&self) -> usize {
        self.arrived.load(Ordering::Acquire)
    }

    /// Keep the threads awake until the result is dropped.
    pub fn enter(&self) -> User<'_> {
        // Under the lock, so that a thread about to sleep sees it.
        let _over = lock(&self.over);
        self.users.fetch_add(1, Ordering::Release);
        self.wake.notify_all();
        User(self)
    }

    /// Send the threads home.
    pub fn end(&self) {
        *lock(&self.over) = true;
        self.wake.notify_all();
    }

    /// Let up to `helpers` threads join `work` while the caller runs `own`.
    /// Returns when all that joined are done.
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
        self.post(work, helpers);
        let _close = Close(self);
        own()
    }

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
pub fn reside(team: &Team, index: usize) {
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
