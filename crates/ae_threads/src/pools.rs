//! The thread pools the crates share.

use crate::place::{Role, place, sized_by_cores};
use crate::sim_pool::SimPool;
use crate::topology::{Class, topology};
use rayon::ThreadPoolBuilder;
use std::sync::{Arc, Mutex, Weak};

/// The process's pool of `threads` threads, shared by everyone asking for
/// that many (the sim's crew, nav, the other host systems): one set of
/// threads per size, kept while any holder lives.
pub fn shared(threads: usize) -> Arc<SimPool> {
    static POOLS: Mutex<Vec<(usize, Weak<SimPool>)>> = Mutex::new(Vec::new());
    let mut pools = POOLS.lock().unwrap_or_else(|e| e.into_inner());
    pools.retain(|(_, pool)| pool.strong_count() > 0);
    let held = pools.iter().find(|(t, _)| *t == threads);
    if let Some(pool) = held.and_then(|(_, pool)| pool.upgrade()) {
        return pool;
    }
    let pool = Arc::new(SimPool::new(threads));
    pools.push((threads, Arc::downgrade(&pool)));
    pool
}

/// Run `f`, whose rayon work (wasmtime's compiler, generated textures) takes
/// the whole machine, on threads that end with it. On rayon's global pool
/// they would stay for the life of the process.
pub fn loading<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    if rayon::current_thread_index().is_some() {
        return f();
    }
    ThreadPoolBuilder::new()
        .num_threads(topology().cpus.len())
        .thread_name(|i| format!("load-{i}"))
        .start_handler(|_| place(Role::Anywhere))
        .build()
        .expect("build the loading threads")
        .install(f)
}

/// The sim pool's threads where nothing else says: a fast core each, with
/// one left for the render thread; 1 to 8. Where the cores do not count
/// (`sized_by_cores`), half the CPUs.
pub fn sim_threads() -> usize {
    let t = topology();
    let n = match sized_by_cores() {
        true => t.cores(Class::Fast).len().saturating_sub(1),
        false => t.cpus.len() / 2,
    };
    n.clamp(1, 8)
}

/// Threads for nav's jobs beside a sim pool of `sim_threads`: the efficient
/// cores when there are any, else the cores the sim and the render thread
/// leave (the CPUs, where the cores do not count). `AE_JOB_THREADS` sets
/// another count, for comparing them.
pub fn job_threads(sim_threads: usize) -> usize {
    if let Some(n) = std::env::var("AE_JOB_THREADS").ok().and_then(|n| n.parse().ok()) {
        return n;
    }
    let t = topology();
    let (fast, efficient) = match sized_by_cores() {
        true => (t.cores(Class::Fast).len(), t.cores(Class::Efficient).len()),
        false => (t.cpus.len(), 0),
    };
    match efficient {
        0 => fast.saturating_sub(sim_threads + 1).clamp(2, 4),
        n => n.clamp(2, 8),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_pools_are_one_per_size_while_held() {
        // Sizes no other test asks for, so no one else holds these pools.
        let (a, b, c) = (shared(11), shared(11), shared(13));
        assert!(Arc::ptr_eq(&a, &b) && !Arc::ptr_eq(&a, &c));
        let weak = Arc::downgrade(&a);
        drop((a, b));
        assert_eq!(weak.strong_count(), 0, "dropped with its last holder");
        assert_eq!(c.install(rayon::current_num_threads), 13);
    }
}
