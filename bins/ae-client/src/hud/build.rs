//! UI builds for games selected from the local source checkout.

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::io::ErrorKind;
use std::path::PathBuf;
use std::process::Command;

const TARGET: &str = "wasm32-unknown-unknown";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    controller: String,
    modules: BTreeMap<String, String>,
}

pub(super) struct Build {
    pub controller: String,
    root: PathBuf,
    modules: BTreeMap<String, String>,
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
        ensure!(
            manifest.modules.contains_key(&manifest.controller),
            "{}: controller has no module in the build manifest",
            path.display()
        );
        for (entry, package) in &manifest.modules {
            ae_vfs::check_ui_module_path(entry).with_context(|| format!("UI module in {}", path.display()))?;
            ensure!(
                !package.is_empty()
                    && package
                        .bytes()
                        .all(|byte| byte.is_ascii_alphanumeric() || b"-_".contains(&byte)),
                "{}: invalid Cargo package {package:?}",
                path.display()
            );
        }
        Ok(Some(Self {
            controller: manifest.controller,
            root,
            modules: manifest.modules,
        }))
    }

    pub fn module(&self, entry: &str) -> Option<PathBuf> {
        let package = self.modules.get(entry)?;
        Some(
            self.target_dir()
                .join(TARGET)
                .join("release")
                .join(format!("{}.wasm", package.replace('-', "_"))),
        )
    }

    pub fn run(&self) -> Result<()> {
        let packages: BTreeSet<&str> = self.modules.values().map(String::as_str).collect();
        let status = Command::new(std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into()))
            .current_dir(&self.root)
            .args(["build", "--locked", "--release", "--target", TARGET, "--target-dir"])
            .arg(self.target_dir())
            .args(packages.into_iter().flat_map(|package| ["-p", package]))
            .env("CARGO_PROFILE_RELEASE_STRIP", "symbols")
            .env_remove("RUSTFLAGS")
            .env_remove("CARGO_ENCODED_RUSTFLAGS")
            .status()
            .context("build the game's UI modules")?;
        ensure!(status.success(), "game UI module build failed");
        Ok(())
    }

    fn target_dir(&self) -> PathBuf {
        self.root.join("target/ui-widgets")
    }
}
