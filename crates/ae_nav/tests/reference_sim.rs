//! Golden state hashes for the lifted pathsim simulation (`ae_nav::reference`).
//!
//! The expected values were pathsim's until the ground became a height per
//! corner and units' speed followed it; they are this code's since. They
//! cover the whole tick: commands, cohorts, flow-field jobs, a terrain repair, ORCA
//! avoidance and collision. The columnar navigation service is checked
//! against this reference.

mod p {
    pub use ae_nav::math;
    pub use ae_nav::reference::{commands, sim};
}
include!("common/sim_golden_body.rs");

const EXPECTED: &[(u64, u64)] = &[
    (60, 0x4b6bbbb5ee000d2f),
    (120, 0x427b87df2554c948),
    (180, 0x7c8af2174f1bcc4e),
    (240, 0xb81bda456f1b8305),
    (300, 0x01e657cc11439fb9),
    (360, 0xd871cb65e19b0da6),
    (420, 0x45e5fb9593ef4bcf),
];

fn check(threads: usize) {
    let actual = sim_golden(threads);
    assert_eq!(actual.len(), EXPECTED.len());
    for (&(tick, got), &(_, want)) in actual.iter().zip(EXPECTED) {
        assert_eq!(
            got, want,
            "tick {tick} at {threads} thread(s): got {got:#018x}, want {want:#018x}"
        );
    }
}

#[test]
fn reference_sim_single_thread() {
    check(1);
}

#[test]
fn reference_sim_four_threads() {
    check(4);
}
