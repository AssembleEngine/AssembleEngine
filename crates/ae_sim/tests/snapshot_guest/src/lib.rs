//! A nested allocation reachable only from a guest static.
use ae_sdk::{Component, Run, Spawn, schedule, system};
#[repr(C)]
#[derive(Clone, Copy, Component)]
struct Revealed {
    pub checksum: u64,
}
#[system(serial)]
fn reveal(run: &Run) {
    static HIDDEN: std::sync::Mutex<Option<Vec<Vec<u64>>>> = std::sync::Mutex::new(None);
    match run.tick() {
        0 => *HIDDEN.lock().unwrap() = Some(vec![vec![run.param2() ^ 0xfeed]]),
        12 => {
            let value = HIDDEN.lock().unwrap().take().expect("lost guest static");
            Spawn::new().with(&Revealed { checksum: value[0][0] }).submit();
        }
        _ => (),
    }
}
/// What a word of a freed allocation read as, two ticks after the free.
#[repr(C)]
#[derive(Clone, Copy, Component)]
struct Stale {
    pub word: u64,
}
/// Breaks the rule that a guest reads only memory it owns, on purpose: it
/// frees an allocation of many pages and reads it afterwards. The pages are
/// back with the engine's pool by then, which hands zeros to every reader,
/// a world restored from an image included.
#[system(serial)]
fn stale(run: &Run) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static FREED: AtomicUsize = AtomicUsize::new(0);
    match run.tick() {
        t if t % 8 == 2 => {
            let block = vec![0xa5a5_a5a5_a5a5_a5a5u64 ^ t; 1 << 19];
            // Near its end: the allocator keeps the start of what it frees.
            FREED.store(&block[block.len() - 512] as *const u64 as usize, Ordering::Relaxed);
        }
        t if t % 8 == 4 => {
            // SAFETY: none in Rust's terms; in WASM it is a load of memory
            // the guest no longer owns.
            let word = unsafe { core::ptr::read_volatile(FREED.load(Ordering::Relaxed) as *const u64) };
            Spawn::new().with(&Stale { word }).submit();
        }
        _ => (),
    }
}
schedule!(reveal, stale);

#[unsafe(no_mangle)]
pub extern "C" fn probe_tls(expected: usize) -> u64 {
    let arena = ae_sdk::script::snapshot_test_arena(expected);
    (arena as u64) << 32 | ae_sdk::anim::snapshot_test_cache() as u64
}
