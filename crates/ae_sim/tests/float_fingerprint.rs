//! Floats give the same bits on every platform the engine runs on (Linux,
//! Windows and macOS; x86-64 and arm64), natively and in the sim's wasmtime.
//! Peers in a lockstep match on different CPUs would otherwise desync.
//!
//! The kernel (`float_guest/src/kernel.rs`) runs every float function the sim
//! and the model converter use over edge values and seeded random inputs and
//! hashes the results' bits, one digest per function. The digests are pinned
//! below, and CI runs this test on each platform. The same kernel built as a
//! sim guest must give the same digests under `ae_wasm::sim_config`.
//!
//! The sim's WASM traps on every NaN a float operation makes
//! (`cranelift_nan_trap`). The digests run with NaN canonicalization in its
//! place, the trap's only alternative: the trap pass adds checks and changes
//! no other result. `nan_traps_where_it_is_made` runs the real config.

#[path = "float_guest/src/kernel.rs"]
mod kernel;

use anyhow::{Result, ensure};
use std::path::Path;
use wasmtime::{Config, ExternType, Instance, Linker, Module, SharedMemory, Store, Trap};

/// Each op's digests, the same on every platform: its values (every NaN as
/// the canonical NaN), natively and in WASM, and WASM's raw bits.
///
/// Native raw bits are not pinned: the NaN an operation makes is the CPU's
/// (x86's default NaN has the sign bit set, ARM's does not), so they differ
/// between x86-64 and arm64 wherever a NaN is made. The
/// sim's WASM canonicalises every NaN it makes, so its raw bits are pinned.
const PINNED: &[(&str, u64, u64)] = &[
    ("add", 0x12ebbc7d10bc0552, 0x12ebbc7d10bc0552),
    ("sub", 0x56799eeea488b834, 0x56799eeea488b834),
    ("mul", 0x34262a8bad874ab0, 0x34262a8bad874ab0),
    ("div", 0x322df97ead605944, 0x322df97ead605944),
    ("rem", 0xe0ba0476af98308d, 0xe0ba0476af98308d),
    ("neg", 0x8209e2d9d0831b45, 0x58e65936ddb573ed),
    ("sqrt", 0x309d95da9ec0a2a7, 0x309d95da9ec0a2a7),
    ("abs", 0xe5366723a46f1fd4, 0xcf7ab46fff912751),
    ("floor", 0xf4eb7fc8b57e17e4, 0xf4eb7fc8b57e17e4),
    ("ceil", 0x0a9b6f595a9b1c02, 0x0a9b6f595a9b1c02),
    ("round", 0x33eff3780bf8e98e, 0x0ee199fc7ff15c30),
    ("round_ties_even", 0xc630cce7fe7440bf, 0xc630cce7fe7440bf),
    ("trunc", 0xec879a70f538771f, 0xec879a70f538771f),
    ("fract", 0x13f8b7b3ff824bb7, 0x13f8b7b3ff824bb7),
    ("signum", 0x3e0a4c248b322325, 0x3e0a4c248b322325),
    ("recip", 0xe403b62ce01966f2, 0xe403b62ce01966f2),
    ("copysign", 0x0e670d73fc06ba13, 0x4cb9c937e416c5be),
    ("min", 0x639d0c2d1c51263f, 0x639d0c2d1c51263f),
    ("max", 0x1adb4f243102b9fe, 0x1adb4f243102b9fe),
    ("clamp", 0x433fe14c8bbc640d, 0xc7de5ac02c4e9d3f),
    ("rem_euclid", 0xbe11bee79a577321, 0xbe11bee79a577321),
    ("div_euclid", 0xbdb671e2a127a791, 0xbdb671e2a127a791),
    ("total_cmp", 0x610e49280ba73373, 0x610e49280ba73373),
    ("lt", 0x1f7a7dc4e3113264, 0x1f7a7dc4e3113264),
    ("eq", 0x9c735bed0a722325, 0x9c735bed0a722325),
    ("as_i32", 0x9a76a6a2babd1119, 0x9a76a6a2babd1119),
    ("as_u32", 0xafc6fefea1650b42, 0xafc6fefea1650b42),
    ("as_i64", 0x7ee8909bbbc0d56c, 0x7ee8909bbbc0d56c),
    ("as_u8", 0xf85f0733e931a744, 0xf85f0733e931a744),
    ("as_f64", 0x0858a3e02a722325, 0x0858a3e02a722325),
    ("i32_as_f32", 0xffd59d85d4b26908, 0xffd59d85d4b26908),
    ("u64_as_f32", 0xbbadf477617fd436, 0xbbadf477617fd436),
    ("libm::sqrtf", 0x07dddfa679ea9453, 0x07dddfa679ea9453),
    ("libm::floorf", 0xa9e9aaad0d384bbe, 0xb60b6d325e33aa82),
    ("libm::ceilf", 0xf3dd75959b0bb4a5, 0x32e97bdf38c647c0),
    ("libm::roundf", 0x59bb4f2d5409a7fd, 0x59bb4f2d5409a7fd),
    ("libm::sinf", 0xcfe7b72c0deb5416, 0xcfe7b72c0deb5416),
    ("libm::cosf", 0xc3e7d935bc89b7dc, 0xc3e7d935bc89b7dc),
    ("libm::tanf", 0x632ab55cfc822371, 0x632ab55cfc822371),
    ("libm::asinf", 0xe1257d8f5ba493e1, 0xe1257d8f5ba493e1),
    ("libm::acosf", 0xfa82b36919758b0f, 0xfa82b36919758b0f),
    ("libm::atanf", 0xe70bba0334ad46a4, 0x214e8f13f89395ec),
    ("libm::atan2f", 0x336b69bf6ed1995e, 0x336b69bf6ed1995e),
    ("libm::expf", 0x0d886c156c5def91, 0x73794a41f6136938),
    ("libm::exp2f", 0x18fda85b63aab83e, 0x97d056f957e59dfc),
    ("libm::logf", 0x9168f85593b9b9db, 0xb3dec671e09e9801),
    ("libm::log2f", 0xb485010dcb07cf73, 0xf36df6961483aa89),
    ("libm::powf", 0xc9a2d332e3cf1d2f, 0xc9a2d332e3cf1d2f),
    ("libm::hypotf", 0x02a87a1943da06fd, 0x02a87a1943da06fd),
    ("libm::cbrtf", 0xc0b943cf8c53cd3e, 0xc0b943cf8c53cd3e),
    ("libm::tanhf", 0xdc6f8c1572bb2b32, 0x532bcedc72bb2b32),
    ("libm::fmodf", 0x9573374d0cf458a4, 0x9573374d0cf458a4),
    ("f64::add", 0x44b83bb91de76457, 0x44b83bb91de76457),
    ("f64::mul", 0xe46f575e0a3695b6, 0xe46f575e0a3695b6),
    ("f64::div", 0xf945fef8187170c7, 0xf945fef8187170c7),
    ("f64::sqrt", 0xaa489178651830ed, 0xaa489178651830ed),
    ("f64::as_f32", 0x505d87fbb1610913, 0x505d87fbb1610913),
    ("libm::pow", 0x54e8276573840b08, 0x54e8276573840b08),
    ("libm::log2", 0xe37f0e476f0f3b21, 0x3ff7360de2d672a5),
    ("libm::ceil", 0x1dcaaba6edd02cbd, 0x299a5acb73fcaf9c),
    ("libm::round", 0xb35b3f5a57c0e894, 0xb35b3f5a57c0e894),
    ("libm::sin", 0x308b34c2d29a790e, 0x308b34c2d29a790e),
    ("libm::cos", 0xc895b67e1b23367f, 0xc895b67e1b23367f),
    ("libm::tan", 0x1041d5e3c5701913, 0x1041d5e3c5701913),
    ("libm::acos", 0x6953788bcb5d5f34, 0x6953788bcb5d5f34),
    ("libm::exp", 0xab4c59fb2ea18f32, 0x7c234b3b68bedbbe),
    ("libm::log", 0x5779327cb7d3301b, 0x88efd3fccffd19be),
    ("libm::sqrt", 0x25d5204e529e5ccd, 0x25d5204e529e5ccd),
    ("libm::cbrt", 0xb86ecd91640f6e17, 0xb86ecd91640f6e17),
    ("libm::hypot", 0x3b83917f216ad5d2, 0xbac518b3740ea4a7),
    ("libm::atan2", 0x63819c0327a28b50, 0x63819c0327a28b50),
    ("f64::floor", 0xa63ab713e6ed5248, 0xa63ab713e6ed5248),
    ("f64::ceil", 0x75835b65a589fd58, 0x75835b65a589fd58),
    ("f64::round", 0x4ddb439cffe011a5, 0x06c217c482942ac2),
    ("f64::trunc", 0x6886a5524732db9f, 0x6886a5524732db9f),
];

/// Each op's digests: NaNs canonical, raw.
type Digests = Vec<(u64, u64)>;

fn native() -> Digests {
    (0..kernel::OPS.len())
        .map(|k| (kernel::digest(k, true), kernel::digest(k, false)))
        .collect()
}

/// The kernel's guest, instantiated under `config`.
fn guest(config: &Config) -> Result<(Store<()>, Instance)> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/float_guest/Cargo.toml");
    let bytes = ae_sim::build::build_guest(&manifest, "ae_sim_tests_float_guest")?;
    let engine = wasmtime::Engine::new(config)?;
    let module = Module::new(&engine, &bytes)?;
    let mut store = Store::new(&engine, ());
    let mut linker = Linker::new(&engine);
    for import in module.imports() {
        if let ExternType::Memory(ty) = import.ty() {
            let memory = SharedMemory::new(&engine, ty)?;
            linker.define(&mut store, import.module(), import.name(), memory)?;
        }
    }
    linker.define_unknown_imports_as_traps(&module)?;
    let instance = linker.instantiate(&mut store, &module)?;
    Ok((store, instance))
}

fn wasm() -> Result<Digests> {
    // The sim's config with canonicalization for the trap (see the top).
    let mut config = ae_wasm::sim_config(ae_wasm::Metering::None);
    config.cranelift_nan_trap(false);
    config.cranelift_nan_canonicalization(true);
    let (mut store, instance) = guest(&config)?;
    let ops = instance
        .get_typed_func::<(), u32>(&mut store, "ops")?
        .call(&mut store, ())?;
    ensure!(ops as usize == kernel::OPS.len(), "the guest has {ops} ops");
    let digest = instance.get_typed_func::<(u32, u32), u64>(&mut store, "digest")?;
    (0..ops)
        .map(|k| Ok((digest.call(&mut store, (k, 1))?, digest.call(&mut store, (k, 0))?)))
        .collect()
}

#[test]
fn floats_are_the_same_on_every_platform() -> Result<()> {
    let native = native();
    let wasm = wasm()?;
    let platform = format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH);
    let mut off = Vec::new();
    for (k, (name, _)) in kernel::OPS.iter().enumerate() {
        let pin = PINNED.iter().find(|p| p.0 == *name).map(|p| (p.1, p.2));
        let (n, w) = (native[k], wasm[k]);
        let mut why = Vec::new();
        if pin.map(|p| p.0) != Some(n.0) {
            why.push("native values off the pin");
        }
        if pin.map(|p| p.0) != Some(w.0) {
            why.push("wasm values off the pin");
        }
        if pin.map(|p| p.1) != Some(w.1) {
            why.push("wasm bits off the pin");
        }
        if !why.is_empty() {
            off.push(format!("{name}: {}", why.join(", ")));
        }
    }
    if !off.is_empty() {
        eprintln!("{platform}: the pins as computed here");
        for (k, (name, _)) in kernel::OPS.iter().enumerate() {
            let (n, w) = (native[k], wasm[k]);
            eprintln!(
                "    (\"{name}\", {:#018x}, {:#018x}), // native raw {:#018x}, wasm {:#018x}",
                n.0, w.1, n.1, w.0
            );
        }
    }
    ensure!(off.is_empty(), "{platform}: {off:#?}");
    Ok(())
}

/// Inputs per op for the NaN trap test (one call each).
const TRAP_INPUTS: u32 = 1 << 12;

/// Ops whose NaN no float operation makes, so it does not trap where it is
/// made: libm's software `sqrt` (what WASM gets) returns a NaN constant for a
/// negative argument. Sim code uses `f32::sqrt` (WASM's `sqrt` instruction,
/// correctly rounded like libm's: the same bits for every non-NaN input) and
/// such a NaN traps at its first use in arithmetic.
const UNTRAPPED: &[&str] = &["libm::sqrtf", "libm::sqrt"];

/// Digest of which inputs trap and which make or take a NaN, over every op:
/// the same on every platform.
const TRAP_PIN: u64 = 0x64d80cc3edf4d786;

#[test]
fn nan_traps_where_it_is_made() -> Result<()> {
    let mut config = ae_wasm::sim_config(ae_wasm::Metering::None);
    config.wasm_backtrace_max_frames(None);
    let (mut store, instance) = guest(&config)?;
    let begin = instance.get_typed_func::<u32, ()>(&mut store, "begin")?;
    let next = instance.get_typed_func::<(), u32>(&mut store, "next")?;
    let platform = format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH);
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut untrapped = Vec::new();
    let mut table = Vec::new();
    for (k, (name, _)) in kernel::OPS.iter().enumerate() {
        let mut cases = kernel::Cases::new(k);
        begin.call(&mut store, k as u32)?;
        // made and trapped, made and not trapped, traps without a NaN in or out
        let (mut made, mut missed, mut inner) = (0, 0, 0);
        for _ in 0..TRAP_INPUTS {
            // Native: whether the input or the result is a NaN.
            let code = cases.next();
            let trapped = match next.call(&mut store, ()) {
                Ok(_) => false,
                Err(e) if e.downcast_ref::<Trap>() == Some(&Trap::FloatNaN) => true,
                Err(e) => return Err(anyhow::Error::from(e).context(format!("{name}: not the NaN trap"))),
            };
            let (nan_in, nan_out) = (code & kernel::NAN_IN != 0, code & kernel::NAN_OUT != 0);
            match (nan_in, nan_out, trapped) {
                (false, true, true) => made += 1,
                (false, true, false) => missed += 1,
                (false, false, true) => inner += 1,
                _ => {}
            }
            hash = (hash ^ (code as u64 | (trapped as u64) << 8)).wrapping_mul(0x0000_0100_0000_01b3);
        }
        if missed > 0 {
            untrapped.push(*name);
        }
        table.push(format!(
            "{name:<18} made {made:>5} trapped, {missed:>5} not; {inner} traps on an inner NaN"
        ));
    }
    if untrapped != UNTRAPPED || hash != TRAP_PIN {
        eprintln!("{platform}: NaNs made and trapped per op, over {TRAP_INPUTS} inputs:");
        for line in &table {
            eprintln!("    {line}");
        }
        eprintln!("    pin as computed here: {hash:#018x}");
    }
    ensure!(
        untrapped == UNTRAPPED,
        "{platform}: ops whose NaNs do not trap: {untrapped:?}, expected {UNTRAPPED:?}"
    );
    ensure!(hash == TRAP_PIN, "{platform}: traps off the pin: {hash:#018x}");
    Ok(())
}
