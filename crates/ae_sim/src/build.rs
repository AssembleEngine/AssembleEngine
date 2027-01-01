//! In-repo sim modules (`games/*`): reading the ones already built
//! (`ae_modules`), for the programs that run them, and building them, for
//! tools and tests.

use ae_modules::{Kind, Module};
pub use ae_modules::{engine_packages, not_built, source_root as repo_root};
use anyhow::{Context, Result, ensure};
use std::path::{Path, PathBuf};

/// Where `games/<name>`'s module goes when it is built, or `name` itself when
/// it ends in `.wasm`.
pub fn game_wasm(name: &str) -> PathBuf {
    match name.ends_with(".wasm") {
        true => name.into(),
        false => Module::sim(name).wasm,
    }
}

/// `games/<name>`'s module as it was last built, or the file `name` when it
/// ends in `.wasm`. It is not built here: a missing one is an error that says
/// how to.
pub fn built_game(name: &str) -> Result<Vec<u8>> {
    let wasm = game_wasm(name);
    if name.ends_with(".wasm") {
        return std::fs::read(&wasm).with_context(|| format!("read {name}"));
    }
    game_manifest(name)?;
    snapshot_checked(ae_modules::read_built(&format!("games/{name}"), name, &wasm)?)
}

fn snapshot_checked(bytes: Vec<u8>) -> Result<Vec<u8>> {
    ae_wasm::snapshot::check(&bytes).context("linked game violates snapshot requirements")?;
    Ok(bytes)
}

fn game_manifest(name: &str) -> Result<PathBuf> {
    let manifest = repo_root().join("games").join(name).join("Cargo.toml");
    ensure!(
        manifest.exists(),
        "no game `{name}` (looked for {}; run from the checkout or the unpacked SDK, or name a --package)",
        manifest.display()
    );
    Ok(manifest)
}

/// Build the guest crate `crate_name` of `manifest` ([`Kind::command`]) and
/// return its wasm bytes.
pub fn build_guest(manifest: &Path, crate_name: &str) -> Result<Vec<u8>> {
    let dir = manifest.parent().context("a manifest's directory")?;
    let status = (Kind::Sim.command(dir))
        .arg("--quiet")
        .status()
        .context("run cargo for the guest")?;
    ensure!(status.success(), "guest build failed: {}", manifest.display());
    let wasm = Kind::Sim.wasm(crate_name);
    std::fs::read(&wasm).with_context(|| format!("read {}", wasm.display()))
}

/// Build `games/<name>` (crate `ae_game_<name>`), or read `name` as a path
/// when it ends in `.wasm`.
pub fn game(name: &str) -> Result<Vec<u8>> {
    if name.ends_with(".wasm") {
        return std::fs::read(name).with_context(|| format!("read {name}"));
    }
    snapshot_checked(build_guest(&game_manifest(name)?, &format!("ae_game_{name}"))?)
}
