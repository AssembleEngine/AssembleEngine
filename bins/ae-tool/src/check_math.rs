//! `ae-tool check-math`: native sim code calls no platform libm
//! transcendental (docs/PLAN.md § Floats across platforms). The platform's
//! `sinf`, `exp`, `pow`, … differ between glibc, macOS and Windows, and
//! `fma` is an FMA; sim code takes them from `ae_math` (one pinned `libm`,
//! compiled in). The clippy bans see only our source; this reads the
//! compiled code, so it also sees generic code expanded from dependencies.
//!
//! It builds `ae-headless` (the sim without the renderer, dev profile) and
//! checks two things:
//!
//! 1. Each sim crate's own object code references no transcendental, reached
//!    or not.
//! 2. The `ae-headless` binary imports none. For each it does import, the
//!    crates whose object code references it are listed; it passes only if
//!    each of them has the symbol in [`ALLOWED`] (code that never computes
//!    sim state).
//!
//! The exact operations (`floor`, `ceil`, `trunc`, `round`, `fmod`, `sqrt`,
//! …) are allowed: IEEE 754 defines their results, and a CPU without an
//! instruction for one calls the platform's function.

use anyhow::{Context, Result, bail};
use object::read::archive::ArchiveFile;
use object::{BinaryFormat, Object, ObjectSymbol};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::process::{Command, ExitCode, Stdio};

/// The sim's crates (their rlib names): native code that computes sim state.
const SIM_CRATES: &[&str] = &[
    "ae_sim",
    "ae_services",
    "ae_nav",
    "ae_spatial",
    "ae_ground",
    "ae_sensors",
    "ae_catalog",
    "ae_math",
    "ae_sdk",
];

/// C math functions whose results the platform's libm decides (each also
/// with an `f` and an `l` suffix).
const TRANSCENDENTALS: &[&str] = &[
    "sin", "cos", "tan", "sincos", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
    "exp", "exp2", "exp10", "expm1", "log", "log2", "log10", "log1p", "pow", "hypot", "cbrt", "fma", "erf", "erfc",
    "lgamma", "tgamma",
];

/// `(crate, symbol, why)`: a crate outside the sim that references a
/// transcendental the `ae-headless` binary imports, in code that never
/// computes sim state.
///
/// Windows imports `fma`/`fmaf` from the C runtime (Linux and macOS do not
/// import them); IEEE 754 defines a fused multiply-add's result, and neither
/// caller runs for the sim. macOS imports `cbrt` (Linux does not).
const ALLOWED: &[(&str, &str, &str)] = &[
    ("wasmtime", "fma", RELAXED_MADD),
    ("wasmtime", "fmaf", RELAXED_MADD),
    ("pulley_interpreter", "fma", PULLEY),
    ("pulley_interpreter", "fmaf", PULLEY),
    ("quinn_proto", "cbrt", CUBIC),
];

/// wasmtime's `fma_f32x4`/`fma_f64x2` libcalls compute relaxed SIMD's
/// `relaxed_madd` on a CPU without FMA; `ae_wasm::sim_config` turns relaxed
/// SIMD off, so a sim module with those instructions does not validate.
const RELAXED_MADD: &str = "relaxed SIMD's madd libcall; the sim runs with relaxed SIMD off";

/// Pulley, wasmtime's portable interpreter; the sim compiles to native code
/// with Cranelift and never runs on it.
const PULLEY: &str = "Pulley's fma instruction; the sim runs natively compiled, never on Pulley";

/// QUIC's Cubic congestion control: how fast a connection sends. A tick's
/// commands are the ones the relay put in its bundle, whenever it arrives.
const CUBIC: &str = "Cubic congestion control's window; it decides when packets leave, never sim state";

/// The transcendental `name` names, if any (`sinf` → `sin`). macOS also
/// lowers a paired `sin` and `cos` to `__sincosf_stret` / `__sincos_stret`.
fn transcendental(name: &str, format: BinaryFormat) -> Option<String> {
    let name = name.split('@').next().unwrap_or(name);
    let name = match format {
        BinaryFormat::MachO => name.strip_prefix('_').unwrap_or(name),
        _ => name,
    };
    let bare = name.trim_start_matches('_');
    let bare = bare.strip_suffix("_stret").unwrap_or(bare);
    [
        bare,
        bare.strip_suffix('f').unwrap_or(""),
        bare.strip_suffix('l').unwrap_or(""),
    ]
    .into_iter()
    .find(|base| TRANSCENDENTALS.contains(base))
    .map(|_| name.to_string())
}

/// The transcendentals an object file references (undefined symbols).
fn object_refs(data: &[u8], out: &mut BTreeSet<String>) {
    let Ok(file) = object::File::parse(data) else {
        return; // rmeta, bitcode
    };
    for symbol in file.symbols().filter(|s| s.is_undefined()) {
        if let Some(name) = symbol.name().ok().and_then(|n| transcendental(n, file.format())) {
            out.insert(name);
        }
    }
}

/// The transcendentals an rlib's object files reference.
fn rlib_refs(path: &PathBuf) -> Result<BTreeSet<String>> {
    let data = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let archive = ArchiveFile::parse(&*data).with_context(|| format!("parse {}", path.display()))?;
    let mut out = BTreeSet::new();
    for member in archive.members() {
        let member = member?;
        object_refs(member.data(&*data)?, &mut out);
    }
    Ok(out)
}

/// The transcendentals an executable imports.
fn exe_imports(path: &PathBuf) -> Result<BTreeSet<String>> {
    let data = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let file = object::File::parse(&*data).with_context(|| format!("parse {}", path.display()))?;
    let mut out = BTreeSet::new();
    for import in file.imports()? {
        if let Some(name) = std::str::from_utf8(import.name())
            .ok()
            .and_then(|n| transcendental(n, file.format()))
        {
            out.insert(name);
        }
    }
    // Also undefined symbols the import table does not list (static
    // archives linked in keep their own references resolved).
    for symbol in file.symbols().filter(|s| s.is_undefined()) {
        if let Some(name) = symbol.name().ok().and_then(|n| transcendental(n, file.format())) {
            out.insert(name);
        }
    }
    Ok(out)
}

pub fn check_math(args: &[String]) -> Result<ExitCode> {
    if !args.is_empty() {
        bail!("usage: ae-tool check-math");
    }
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".into());
    let output = Command::new(cargo)
        .args([
            "build",
            "--locked",
            "-p",
            "ae-headless",
            "--message-format=json-render-diagnostics",
        ])
        .stderr(Stdio::inherit())
        .output()
        .context("run cargo build -p ae-headless")?;
    if !output.status.success() {
        bail!("cargo build -p ae-headless failed");
    }
    let mut rlibs: BTreeMap<String, PathBuf> = BTreeMap::new();
    let mut exe = None;
    for line in output.stdout.split(|&b| b == b'\n') {
        let Ok(message) = serde_json::from_slice::<serde_json::Value>(line) else {
            continue;
        };
        if message["reason"] != "compiler-artifact" {
            continue;
        }
        let name = message["target"]["name"].as_str().unwrap_or("").replace('-', "_");
        if let Some(path) = message["executable"].as_str()
            && name == "ae_headless"
        {
            exe = Some(PathBuf::from(path));
        }
        for file in message["filenames"].as_array().into_iter().flatten() {
            if let Some(file) = file.as_str().filter(|f| f.ends_with(".rlib")) {
                rlibs.insert(name.clone(), PathBuf::from(file));
            }
        }
    }
    let exe = exe.context("cargo reported no ae-headless executable")?;

    let mut refs: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (name, path) in &rlibs {
        refs.insert(name.clone(), rlib_refs(path)?);
    }
    let mut failures = Vec::new();

    for name in SIM_CRATES {
        match refs.get(*name) {
            None => failures.push(format!(
                "sim crate `{name}` was not built (not in ae-headless's closure?)"
            )),
            Some(symbols) => {
                for symbol in symbols {
                    failures.push(format!(
                        "sim crate `{name}` calls the platform's `{symbol}`: use ae_math"
                    ));
                }
            }
        }
    }

    let imports = exe_imports(&exe)?;
    for symbol in &imports {
        let from: Vec<&String> = refs
            .iter()
            .filter(|(_, s)| s.contains(symbol))
            .map(|(n, _)| n)
            .collect();
        let unexplained: Vec<&&String> = from
            .iter()
            .filter(|crate_name| {
                !ALLOWED
                    .iter()
                    .any(|(c, s, _)| *c == crate_name.as_str() && *s == symbol.as_str())
            })
            .collect();
        if from.is_empty() {
            failures.push(format!(
                "ae-headless imports `{symbol}`, and no crate's rlib references it: the binary's own code, std, or a C library"
            ));
        } else if !unexplained.is_empty() {
            failures.push(format!(
                "ae-headless imports `{symbol}`, referenced by {unexplained:?} (not in check_math's ALLOWED)"
            ));
        } else {
            println!("ae-headless imports `{symbol}` from {from:?}: allowed");
        }
    }

    println!(
        "check-math: {} rlibs, {} sim crates, ae-headless imports {} transcendental(s)",
        rlibs.len(),
        SIM_CRATES.len(),
        imports.len()
    );
    if failures.is_empty() {
        println!("check-math: ok");
        Ok(ExitCode::SUCCESS)
    } else {
        for f in &failures {
            eprintln!("check-math: {f}");
        }
        Ok(ExitCode::from(1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_the_platforms_spell() {
        let elf = BinaryFormat::Elf;
        assert_eq!(transcendental("sinf", elf).as_deref(), Some("sinf"));
        assert_eq!(transcendental("pow@GLIBC_2.29", elf).as_deref(), Some("pow"));
        assert_eq!(transcendental("fma", elf).as_deref(), Some("fma"));
        assert_eq!(transcendental("_sinf", BinaryFormat::MachO).as_deref(), Some("sinf"));
        assert_eq!(
            transcendental("___sincosf_stret", BinaryFormat::MachO).as_deref(),
            Some("__sincosf_stret")
        );
        for exact in ["floorf", "ceil", "roundf", "sqrt", "fmodf", "truncf", "memcpy", "logic"] {
            assert_eq!(transcendental(exact, elf), None, "{exact}");
        }
    }
}
