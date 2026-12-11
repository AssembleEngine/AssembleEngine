//! The sim's float functions (docs/PLAN.md § Floats across platforms). Sim
//! code, native and WASM, calls these instead of std's float methods or
//! `libm`, which the sim crates' `clippy.toml` disallow and do not depend on.
//!
//! - Exact operations (`sqrt`, `floor`, `ceil`, `round`, `trunc`, `fract`)
//!   are core's: IEEE 754 defines their result, so a CPU instruction (or
//!   WASM's) gives the same bits everywhere, and in the sim's WASM a NaN they
//!   make traps.
//! - Transcendentals come from `libm` at one pinned version: the same code,
//!   so the same bits, natively and in WASM on every platform. std's would
//!   call the platform's libm natively.
//!
//! A NaN is a bug. The sim's WASM traps on every NaN a float operation makes
//! (`ae_wasm::sim_config`). Native builds have no trap, so each function
//! here checks its result and aborts the process with the function, its
//! arguments and a backtrace ([`nan`]): a crash on any thread (a panic in a
//! worker thread could leave the tick waiting for it). Plain `+ - * /` is not
//! checked natively.
//!
//! `f32` functions are at the top level, `f64` ones in [`f64`]. The
//! fingerprint (`ae_sim --test float_fingerprint`) covers each one's
//! underlying operation.

// This crate is where the disallowed methods are implemented.
#![allow(clippy::disallowed_methods)]

/// Abort: `name` made a NaN from `args`.
#[cold]
#[inline(never)]
pub fn nan(name: &str, args: &[f64]) -> ! {
    use std::io::Write;
    // Straight to stderr: `eprintln!` goes through the test harness's
    // capture, which the abort would discard.
    let _ = writeln!(
        std::io::stderr().lock(),
        "ae_math::{name}{args:?} produced a NaN (a NaN is a bug in sim code)\n{}",
        std::backtrace::Backtrace::force_capture()
    );
    std::process::abort()
}

macro_rules! checked {
    ($name:expr, $r:expr, $($a:expr),+) => {{
        let r = $r;
        #[cfg(not(target_arch = "wasm32"))]
        if r.is_nan() {
            $crate::nan($name, &[$($a as f64),+]);
        }
        r
    }};
}

macro_rules! unary {
    ($t:ty, $($(#[$doc:meta])* $name:ident = $f:expr;)*) => {$(
        $(#[$doc])*
        #[inline]
        pub fn $name(x: $t) -> $t {
            checked!(stringify!($name), ($f)(x), x)
        }
    )*};
}

macro_rules! binary {
    ($t:ty, $($(#[$doc:meta])* $name:ident = $f:expr;)*) => {$(
        $(#[$doc])*
        #[inline]
        pub fn $name(x: $t, y: $t) -> $t {
            checked!(stringify!($name), ($f)(x, y), x, y)
        }
    )*};
}

unary!(f32,
    /// Square root (correctly rounded: WASM's `sqrt` instruction, a CPU's).
    sqrt = f32::sqrt;
    /// Round down.
    floor = f32::floor;
    /// Round up.
    ceil = f32::ceil;
    /// Round half away from zero.
    round = f32::round;
    /// Round toward zero.
    trunc = f32::trunc;
    /// `x - trunc(x)`.
    fract = f32::fract;
    sin = libm::sinf;
    cos = libm::cosf;
    tan = libm::tanf;
    asin = libm::asinf;
    acos = libm::acosf;
    atan = libm::atanf;
    tanh = libm::tanhf;
    /// e^x.
    exp = libm::expf;
    /// 2^x.
    exp2 = libm::exp2f;
    /// Natural logarithm.
    ln = libm::logf;
    log2 = libm::log2f;
    cbrt = libm::cbrtf;
);

binary!(f32,
    /// The angle of the point `(x, y)`, as `atan2(y, x)`: `y` first.
    atan2 = libm::atan2f;
    /// `x^y`.
    pow = libm::powf;
    /// `sqrt(x² + y²)` without overflow.
    hypot = libm::hypotf;
);

/// `f64` versions.
pub mod f64 {
    unary!(f64,
        /// Square root (correctly rounded).
        sqrt = f64::sqrt;
        /// Round down.
        floor = f64::floor;
        /// Round up.
        ceil = f64::ceil;
        /// Round half away from zero.
        round = f64::round;
        /// Round toward zero.
        trunc = f64::trunc;
        sin = libm::sin;
        cos = libm::cos;
        tan = libm::tan;
        acos = libm::acos;
        /// e^x.
        exp = libm::exp;
        /// Natural logarithm.
        ln = libm::log;
        log2 = libm::log2;
        cbrt = libm::cbrt;
    );

    binary!(f64,
        /// As `atan2(y, x)`: `y` first.
        atan2 = libm::atan2;
        /// `x^y`.
        pow = libm::pow;
        /// `sqrt(x² + y²)` without overflow.
        hypot = libm::hypot;
    );
}

#[cfg(test)]
mod tests {
    /// Each function gives its underlying operation's bits.
    #[test]
    fn functions_are_their_operations() {
        for x in [0.0f32, -0.0, 0.25, 1.0, 2.5, -2.5, 1e30, 3.7, -7.2] {
            assert_eq!(super::floor(x).to_bits(), x.floor().to_bits());
            assert_eq!(super::ceil(x).to_bits(), x.ceil().to_bits());
            assert_eq!(super::round(x).to_bits(), x.round().to_bits());
            assert_eq!(super::trunc(x).to_bits(), x.trunc().to_bits());
            assert_eq!(super::sin(x).to_bits(), libm::sinf(x).to_bits());
            assert_eq!(super::atan2(x, 1.5).to_bits(), libm::atan2f(x, 1.5).to_bits());
            assert_eq!(super::f64::floor(x as f64).to_bits(), (x as f64).floor().to_bits());
            assert_eq!(
                super::f64::pow(x as f64, 3.0).to_bits(),
                libm::pow(x as f64, 3.0).to_bits()
            );
        }
        assert_eq!(super::sqrt(2.0).to_bits(), 2.0f32.sqrt().to_bits());
    }

    /// Every sim crate, `sdk/ae-sdk` and `games/` lint the same rules: one
    /// `clippy.toml`, copied (clippy reads the nearest one up from a crate).
    #[test]
    fn sim_crates_lint_the_same_rules() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let dirs = [
            "crates/ae_sim",
            "crates/ae_services",
            "crates/ae_nav",
            "crates/ae_spatial",
            "crates/ae_ground",
            "crates/ae_sensors",
            "crates/ae_catalog",
            "sdk/ae-sdk",
            "games",
        ];
        let read = |d: &str| std::fs::read_to_string(root.join(d).join("clippy.toml")).unwrap_or_default();
        let first = read(dirs[0]);
        assert!(
            first.contains("\"f32::sqrt\"") && first.contains("\"f64::sin\""),
            "{first}"
        );
        for d in &dirs[1..] {
            assert_eq!(read(d), first, "{d}/clippy.toml differs from crates/ae_sim's");
        }
    }

    /// A NaN result aborts the process, naming the function and its arguments.
    #[test]
    fn a_nan_aborts() {
        if std::env::var_os("AE_MATH_NAN_CHILD").is_some() {
            std::hint::black_box(super::sqrt(std::hint::black_box(-1.0)));
            return;
        }
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "tests::a_nan_aborts", "--test-threads=1"])
            .env("AE_MATH_NAN_CHILD", "1")
            .env("RUST_BACKTRACE", "0")
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "the child did not abort: {stderr}");
        assert!(stderr.contains("ae_math::sqrt[-1.0] produced a NaN"), "{stderr}");
    }
}
