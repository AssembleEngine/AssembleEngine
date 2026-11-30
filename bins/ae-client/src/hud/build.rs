//! UI module builds for games selected from the local source checkout. A
//! game's `client-ui.json` names the Cargo crate that builds its module.

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::io::ErrorKind;
use std::path::PathBuf;
use std::process::Command;

const TARGET: &str = "wasm32-unknown-unknown";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    module: String,
    #[serde(rename = "crate")]
    package: String,
}

pub(super) struct Build {
    /// The module's package path, such as `ui/module.wasm`.
    pub module: String,
    /// The game's package directory, which holds its documents under `ui/`.
    pub content: PathBuf,
    root: PathBuf,
    package: String,
}

impl Build {
    pub fn for_game(name: &str) -> Result<Option<Self>> {
        // A game selected by path is already compiled. Only names in the
        // checkout can choose local Cargo packages.
        if name.is_empty()
            || !name
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || b"-_".contains(&byte))
        {
            return Ok(None);
        }
        let root = ae_sim::build::repo_root();
        let path = root.join("games").join(name).join("client-ui.json");
        let bytes = match std::fs::read(&path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error).with_context(|| format!("read {}", path.display())),
        };
        let manifest: Manifest = serde_json::from_slice(&bytes).with_context(|| format!("parse {}", path.display()))?;
        ae_vfs::check_ui_module_path(&manifest.module).with_context(|| format!("UI module in {}", path.display()))?;
        let package = &manifest.package;
        ensure!(
            !package.is_empty()
                && package
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || b"-_".contains(&byte)),
            "{}: invalid Cargo package {package:?}",
            path.display()
        );
        Ok(Some(Self {
            module: manifest.module,
            content: root.join("games").join(name).join("content"),
            root,
            package: manifest.package,
        }))
    }

    /// Where Cargo writes the module.
    pub fn output(&self) -> PathBuf {
        self.target_dir()
            .join(TARGET)
            .join("release")
            .join(format!("{}.wasm", self.package.replace('-', "_")))
    }

    pub fn run(&self) -> Result<()> {
        let status = Command::new(std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into()))
            .current_dir(&self.root)
            .args(["build", "--locked", "--release", "--target", TARGET, "--target-dir"])
            .arg(self.target_dir())
            .args(["-p", &self.package])
            .env("CARGO_PROFILE_RELEASE_STRIP", "symbols")
            // A UI module takes every optimisation a render module does
            // (its floats need not be exact): WASM SIMD and LTO.
            .env("CARGO_PROFILE_RELEASE_LTO", "true")
            .env("CARGO_PROFILE_RELEASE_CODEGEN_UNITS", "1")
            .env_remove("RUSTFLAGS")
            .env("CARGO_ENCODED_RUSTFLAGS", ae_render::module::MODULE_RUSTFLAGS)
            .status()
            .context("build the game's UI module")?;
        ensure!(status.success(), "game UI module build failed");
        Ok(())
    }

    fn target_dir(&self) -> PathBuf {
        self.root.join("target/ui-modules")
    }
}
