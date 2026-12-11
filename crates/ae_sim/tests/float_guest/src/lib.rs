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
