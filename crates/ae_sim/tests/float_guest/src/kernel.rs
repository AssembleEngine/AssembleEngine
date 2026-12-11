// The float fingerprint's kernel, compiled into the native test
// (`tests/float_fingerprint.rs`) and into the WASM guest
// (`tests/float_guest`). Each function below is run over the same inputs
// (edge values, then seeded random bit patterns and seeded values in the
// ranges game code uses) and its results' bits are hashed. Every platform the
// engine runs on, natively and in the sim's wasmtime, must give the pinned
// digests: a difference is a desync between peers.

// The kernel tests the operations themselves, not `ae_math`'s wrappers (which
// abort natively on a NaN, and the kernel makes NaNs on purpose).
#![allow(clippy::disallowed_methods)]

/// The inputs each function sees.
pub const INPUTS: u32 = 1 << 18;

/// Values where implementations disagree first.
const EDGES: [u32; 32] = [
    0x0000_0000, // +0
    0x8000_0000, // -0
    0x3f80_0000, // 1
    0xbf80_0000, // -1
    0x0000_0001, // smallest subnormal
    0x8000_0001,
    0x007f_ffff, // largest subnormal
    0x0080_0000, // smallest normal
    0x7f7f_ffff, // MAX
    0xff7f_ffff, // MIN
    0x7f80_0000, // inf
    0xff80_0000, // -inf
    0x7fc0_0000, // quiet NaN
    0xffc0_0000, // negative quiet NaN
    0x7f80_0001, // signalling NaN
    0x7fc1_2345, // NaN with a payload
    0x4049_0fdb, // pi
    0x3fc9_0fdb, // pi / 2
    0x40c9_0fdb, // 2 pi
    0xc049_0fdb, // -pi
    0x3f00_0000, // 0.5
    0xbf00_0000, // -0.5
    0x4b00_0000, // 2^23: rounding boundary
    0x4b00_0001,
    0x3f7f_ffff, // just under 1
    0x3f80_0001, // just over 1
    0x4f00_0000, // 2^31: i32 cast boundary
    0xcf00_0000, // -2^31
    0x5f00_0000, // 2^63
    0x501502f9,  // 1e10: a large trig argument
    0x7149f2ca,  // 1e30
    0x3e4c_cccd, // 0.2
];

struct Rng(u64);

impl Rng {
    // splitmix64
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 * (1.0 / (1u64 << 24) as f32)
    }
}

/// Input `i` of stream `seed`: an edge value, then in turn any bit pattern,
/// a value in [-1, 1], in [-8, 8] and in [-1e4, 1e4].
fn input(rng: &mut Rng, i: u32) -> f32 {
    if (i as usize) < EDGES.len() {
        return f32::from_bits(EDGES[i as usize]);
    }
    let u = rng.unit() * 2.0 - 1.0;
    match i % 4 {
        0 => f32::from_bits(rng.next() as u32),
        1 => u,
        2 => u * 8.0,
        _ => u * 1e4,
    }
}

fn input64(rng: &mut Rng, i: u32) -> f64 {
    if (i as usize) < EDGES.len() {
        return f32::from_bits(EDGES[i as usize]) as f64;
    }
    let u = (rng.next() >> 11) as f64 * (1.0 / (1u64 << 53) as f64) * 2.0 - 1.0;
    match i % 4 {
        0 => f64::from_bits(rng.next()),
        1 => u,
        2 => u * 64.0,
        _ => u * 1e6,
    }
}

struct Hash(u64);

impl Hash {
    // FNV-1a over 64-bit words
    fn word(&mut self, w: u64) {
        self.0 = (self.0 ^ w).wrapping_mul(0x0000_0100_0000_01b3);
    }
}

type Unary = fn(f32) -> f32;
type Binary = fn(f32, f32) -> f32;
type Unary64 = fn(f64) -> f64;
type Binary64 = fn(f64, f64) -> f64;
type Bits = fn(f32, f32) -> u64;
type ToF32 = fn(f32, f32) -> f32;
type ToF64 = fn(f32, f32) -> f64;

pub enum Op {
    U(Unary),
    B(Binary),
    U64(Unary64),
    B64(Binary64),
    /// Casts and comparisons to integers, as bits.
    X(Bits),
    /// Casts to floats.
    F(ToF32),
    D(ToF64),
}

/// Every function the fingerprint covers, by name. The sim's guests use the
/// libm ones (`ae-sdk`, `games/skirmish`); native host systems and the
/// converter use the core ones and libm's f64 ones.
pub const OPS: &[(&str, Op)] = &[
    ("add", Op::B(|a, b| a + b)),
    ("sub", Op::B(|a, b| a - b)),
    ("mul", Op::B(|a, b| a * b)),
    ("div", Op::B(|a, b| a / b)),
    ("rem", Op::B(|a, b| a % b)),
    ("neg", Op::U(|a| -a)),
    ("sqrt", Op::U(f32::sqrt)),
    ("abs", Op::U(f32::abs)),
    ("floor", Op::U(f32::floor)),
    ("ceil", Op::U(f32::ceil)),
    ("round", Op::U(f32::round)),
    ("round_ties_even", Op::U(f32::round_ties_even)),
    ("trunc", Op::U(f32::trunc)),
    ("fract", Op::U(f32::fract)),
    ("signum", Op::U(f32::signum)),
    ("recip", Op::U(f32::recip)),
    ("copysign", Op::B(f32::copysign)),
    ("min", Op::B(f32::min)),
    ("max", Op::B(f32::max)),
    ("clamp", Op::U(|a| a.clamp(-1.0, 1.0))),
    ("rem_euclid", Op::B(f32::rem_euclid)),
    ("div_euclid", Op::B(f32::div_euclid)),
    ("total_cmp", Op::X(|a, b| a.total_cmp(&b) as i8 as u64)),
    ("lt", Op::X(|a, b| (a < b) as u64)),
    ("eq", Op::X(|a, b| (a == b) as u64)),
    ("as_i32", Op::X(|a, _| a as i32 as u32 as u64)),
    ("as_u32", Op::X(|a, _| a as u32 as u64)),
    ("as_i64", Op::X(|a, _| a as i64 as u64)),
    ("as_u8", Op::X(|a, _| a as u8 as u64)),
    ("as_f64", Op::D(|a, _| a as f64)),
    (
        "i32_as_f32",
        Op::F(|a, b| (a.to_bits() ^ b.to_bits().rotate_left(7)) as i32 as f32),
    ),
    (
        "u64_as_f32",
        Op::F(|a, b| (((a.to_bits() as u64) << 32) | b.to_bits() as u64) as f32),
    ),
    ("libm::sqrtf", Op::U(libm::sqrtf)),
    ("libm::floorf", Op::U(libm::floorf)),
    ("libm::ceilf", Op::U(libm::ceilf)),
    ("libm::roundf", Op::U(libm::roundf)),
    ("libm::sinf", Op::U(libm::sinf)),
    ("libm::cosf", Op::U(libm::cosf)),
    ("libm::tanf", Op::U(libm::tanf)),
    ("libm::asinf", Op::U(libm::asinf)),
    ("libm::acosf", Op::U(libm::acosf)),
    ("libm::atanf", Op::U(libm::atanf)),
    ("libm::atan2f", Op::B(libm::atan2f)),
    ("libm::expf", Op::U(libm::expf)),
    ("libm::exp2f", Op::U(libm::exp2f)),
    ("libm::logf", Op::U(libm::logf)),
    ("libm::log2f", Op::U(libm::log2f)),
    ("libm::powf", Op::B(libm::powf)),
    ("libm::hypotf", Op::B(libm::hypotf)),
    ("libm::cbrtf", Op::U(libm::cbrtf)),
    ("libm::tanhf", Op::U(libm::tanhf)),
    ("libm::fmodf", Op::B(libm::fmodf)),
    ("f64::add", Op::B64(|a, b| a + b)),
    ("f64::mul", Op::B64(|a, b| a * b)),
    ("f64::div", Op::B64(|a, b| a / b)),
    ("f64::sqrt", Op::U64(f64::sqrt)),
    ("f64::as_f32", Op::F(|a, b| (a as f64 * b as f64) as f32)),
    ("libm::pow", Op::B64(libm::pow)),
    ("libm::log2", Op::U64(libm::log2)),
    ("libm::ceil", Op::U64(libm::ceil)),
    ("libm::round", Op::U64(libm::round)),
    ("libm::sin", Op::U64(libm::sin)),
    ("libm::cos", Op::U64(libm::cos)),
    ("libm::tan", Op::U64(libm::tan)),
    ("libm::acos", Op::U64(libm::acos)),
    ("libm::exp", Op::U64(libm::exp)),
    ("libm::log", Op::U64(libm::log)),
    ("libm::sqrt", Op::U64(libm::sqrt)),
    ("libm::cbrt", Op::U64(libm::cbrt)),
    ("libm::hypot", Op::B64(libm::hypot)),
    ("libm::atan2", Op::B64(libm::atan2)),
    // Appended (each op's inputs are seeded by its index): core's f64
    // roundings, which `ae_math::f64` uses.
    ("f64::floor", Op::U64(f64::floor)),
    ("f64::ceil", Op::U64(f64::ceil)),
    ("f64::round", Op::U64(f64::round)),
    ("f64::trunc", Op::U64(f64::trunc)),
];

fn bits32(x: f32, canonical: bool) -> u64 {
    if canonical && x.is_nan() {
        0x7fc0_0000
    } else {
        x.to_bits() as u64
    }
}

fn bits64(x: f64, canonical: bool) -> u64 {
    if canonical && x.is_nan() {
        0x7ff8_0000_0000_0000
    } else {
        x.to_bits()
    }
}

/// The digest of op `k` over [`INPUTS`] inputs (two independent streams for
/// its two arguments), of its results' bits, or with every NaN result as the
/// canonical NaN when `canonical` (the sim's WASM canonicalises every NaN it
/// makes). `black_box` keeps the compiler from folding any of it.
pub fn digest(k: usize, canonical: bool) -> u64 {
    use core::hint::black_box;
    let mut a = Rng(0xae5e_ed00 ^ k as u64);
    let mut b = Rng(0x0b5e_ed00 ^ (k as u64).rotate_left(17));
    let mut h = Hash(0xcbf2_9ce4_8422_2325);
    let op = &OPS[k].1;
    let c = canonical;
    for i in 0..INPUTS {
        // The second argument walks the edges at a different phase.
        let j = (i + 7) % INPUTS;
        let bits = match op {
            Op::U(f) => bits32(black_box(*f)(black_box(input(&mut a, i))), c),
            Op::B(f) => bits32(
                black_box(*f)(black_box(input(&mut a, i)), black_box(input(&mut b, j))),
                c,
            ),
            Op::U64(f) => bits64(black_box(*f)(black_box(input64(&mut a, i))), c),
            Op::B64(f) => bits64(
                black_box(*f)(black_box(input64(&mut a, i)), black_box(input64(&mut b, j))),
                c,
            ),
            Op::X(f) => black_box(*f)(black_box(input(&mut a, i)), black_box(input(&mut b, j))),
            Op::F(f) => bits32(
                black_box(*f)(black_box(input(&mut a, i)), black_box(input(&mut b, j))),
                c,
            ),
            Op::D(f) => bits64(
                black_box(*f)(black_box(input(&mut a, i)), black_box(input(&mut b, j))),
                c,
            ),
        };
        h.word(bits);
    }
    h.0
}

/// Op `k` one input at a time, for the NaN trap test (the sim's WASM traps
/// on the first NaN a float operation makes, so one call covers one input).
/// The same inputs as [`digest`].
pub struct Cases {
    k: usize,
    a: Rng,
    b: Rng,
    i: u32,
}

/// [`Cases::next`]'s result: an argument was a NaN.
pub const NAN_IN: u32 = 1;
/// [`Cases::next`]'s result: the op returns a float, and it was a NaN.
pub const NAN_OUT: u32 = 2;

impl Cases {
    pub fn new(k: usize) -> Self {
        Self {
            k,
            a: Rng(0xae5e_ed00 ^ k as u64),
            b: Rng(0x0b5e_ed00 ^ (k as u64).rotate_left(17)),
            i: 0,
        }
    }

    /// Run the next input: [`NAN_IN`] and [`NAN_OUT`] bits.
    #[inline(never)]
    pub fn next(&mut self) -> u32 {
        use core::hint::black_box as bb;
        let i = self.i;
        self.i += 1;
        let j = (i + 7) % INPUTS;
        let (a, b) = (&mut self.a, &mut self.b);
        let code = |x: bool, r: bool| (x as u32 * NAN_IN) | (r as u32 * NAN_OUT);
        match &OPS[self.k].1 {
            Op::U(f) => {
                let x = input(a, i);
                code(x.is_nan(), bb(*f)(bb(x)).is_nan())
            }
            Op::B(f) => {
                let (x, y) = (input(a, i), input(b, j));
                code(x.is_nan() || y.is_nan(), bb(*f)(bb(x), bb(y)).is_nan())
            }
            Op::U64(f) => {
                let x = input64(a, i);
                code(x.is_nan(), bb(*f)(bb(x)).is_nan())
            }
            Op::B64(f) => {
                let (x, y) = (input64(a, i), input64(b, j));
                code(x.is_nan() || y.is_nan(), bb(*f)(bb(x), bb(y)).is_nan())
            }
            Op::X(f) => {
                let (x, y) = (input(a, i), input(b, j));
                bb(bb(*f)(bb(x), bb(y)));
                code(x.is_nan() || y.is_nan(), false)
            }
            Op::F(f) => {
                let (x, y) = (input(a, i), input(b, j));
                code(x.is_nan() || y.is_nan(), bb(*f)(bb(x), bb(y)).is_nan())
            }
            Op::D(f) => {
                let (x, y) = (input(a, i), input(b, j));
                code(x.is_nan() || y.is_nan(), bb(*f)(bb(x), bb(y)).is_nan())
            }
        }
    }
}
