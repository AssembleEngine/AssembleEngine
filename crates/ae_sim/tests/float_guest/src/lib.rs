//! The float fingerprint's kernel as WASM exports, for
//! `crates/ae_sim/tests/float_fingerprint.rs`.

mod kernel;

/// How many ops the kernel covers.
#[unsafe(no_mangle)]
pub extern "C" fn ops() -> u32 {
    kernel::OPS.len() as u32
}

/// Op `k`'s digest (`canonical`: NaNs as the canonical NaN).
#[unsafe(no_mangle)]
pub extern "C" fn digest(k: u32, canonical: u32) -> u64 {
    kernel::digest(k as usize, canonical != 0)
}

static mut CASES: Option<kernel::Cases> = None;

/// Start op `k`'s inputs, one per [`next`].
#[unsafe(no_mangle)]
pub extern "C" fn begin(k: u32) {
    unsafe { CASES = Some(kernel::Cases::new(k as usize)) }
}

/// The next input of the op [`begin`] chose: `kernel::NAN_IN` and
/// `kernel::NAN_OUT` bits, unless the NaN trap fires.
#[unsafe(no_mangle)]
#[allow(static_mut_refs)]
pub extern "C" fn next() -> u32 {
    unsafe { CASES.as_mut().expect("begin first").next() }
}
