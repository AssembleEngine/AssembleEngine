//! What [`crate::team`] is built on. `tests/team.rs` compiles the same team
//! on `loom`'s versions of these.

use rayon::Yield;
pub use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
pub use std::sync::{Condvar, Mutex, MutexGuard};

/// Turns without work before a waiting thread offers its CPU to others, and
/// before it sleeps once no one uses the pool. Layers and the stream after a
/// tick follow each other faster than a wake-up.
pub const SPIN: u32 = 20_000;

/// One turn of a wait for something another thread will do: run a piece of
/// the pool's rayon work if there is one, else spin.
pub fn wait_turn(idle: &mut u32) {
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
