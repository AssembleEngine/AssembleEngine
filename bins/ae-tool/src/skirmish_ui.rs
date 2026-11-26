//! Build and stage the example Skirmish HUD as a loose game package.

use anyhow::{Context, Result, ensure};
use std::path::Path;
use std::process::{Command, ExitCode};

const WIDGET_TARGET: &str = "wasm32-unknown-unknown";

pub fn run(args: &[String]) -> Result<ExitCode> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .context("locate the AssembleEngine workspace")?;
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let target = root.join("target/ui-widgets");
    let status = Command::new(&cargo)
        .current_dir(&root)
        .args([
            "build",
            "--locked",
            "--release",
            "--target",
            WIDGET_TARGET,
            "--target-dir",
        ])
        .arg(&target)
        .args([
            "-p",
            "ae-hud-widget",
            "-p",
            "ae-ui-controller-demo",
            "-p",
            "ae-ui-details-widget",
        ])
        .env("CARGO_PROFILE_RELEASE_STRIP", "symbols")
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .status()
        .context("build Skirmish UI modules")?;
    ensure!(status.success(), "Skirmish UI module build failed");

    let stage = tempfile::Builder::new().prefix("assemble-skirmish-ui.").tempdir()?;
    let content = root.join("games/skirmish/content");
    let mut files = ae_vfs::dir_files(&content)?;
    let mut manifest = ae_vfs::Package::open(content)?.manifest;
    manifest.ui_widget = None;
    manifest.ui_controller = Some("ui/controller.wasm".into());
    files.insert(ae_vfs::MANIFEST.into(), serde_json::to_vec_pretty(&manifest)?);
    let built = target.join(WIDGET_TARGET).join("release");
    for (file, entry) in [
        ("ae_hud_widget.wasm", "ui/hud.wasm"),
        ("ae_ui_details_widget.wasm", "ui/details.wasm"),
        ("ae_ui_controller_demo.wasm", "ui/controller.wasm"),
    ] {
        files.insert(
            entry.into(),
            std::fs::read(built.join(file)).with_context(|| format!("read {file}"))?,
        );
    }
    for (entry, bytes) in files {
        let output = stage.path().join(entry);
        std::fs::create_dir_all(output.parent().unwrap())?;
        std::fs::write(&output, bytes).with_context(|| format!("stage {}", output.display()))?;
    }

    println!("Skirmish UI development package at {}", stage.path().display());
    let status = Command::new(&cargo)
        .current_dir(&root)
        .args(["run", "--locked", "-p", "ae-client", "--", "--package"])
        .arg(stage.path())
        .arg("--package")
        .arg(root.join("games/skirmish/maps/crossing"))
        .args(args)
        .status()
        .context("launch the Skirmish client")?;
    Ok(ExitCode::from(status.code().unwrap_or(1).clamp(0, 255) as u8))
}
