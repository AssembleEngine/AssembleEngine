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
schedule!(reveal);

#[unsafe(no_mangle)]
pub extern "C" fn probe_tls(expected: usize) -> u64 {
    let arena = ae_sdk::script::snapshot_test_arena(expected);
    (arena as u64) << 32 | ae_sdk::anim::snapshot_test_cache() as u64
}
