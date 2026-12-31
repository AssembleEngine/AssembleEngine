//! The file the player's settings are kept in from one run to the next: a JSON
//! object with a value for each setting the player gave one, by the setting's
//! name (`{"icons.size": "22", "volume": "0.5"}`), and none for the others.
//!
//! It is `--settings FILE`, else `assemble-engine/<game>/settings.json` in the
//! user's configuration directory (`$XDG_CONFIG_HOME`, else `~/.config`;
//! `%LOCALAPPDATA%` on Windows). What a value means, and whether it still is
//! one, [`crate::settings`] says: here they are text.

use crate::Options;
use anyhow::{Context, Result, ensure};
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

/// `--settings`' word for no file.
const NONE: &str = "none";

/// A directory of the user's: `$xdg`, else `home` in the home directory, else
/// `%LOCALAPPDATA%`.
pub fn user_dir(xdg: &str, home: &str) -> Option<PathBuf> {
    let var = |name| std::env::var_os(name).filter(|v| !v.is_empty()).map(PathBuf::from);
    var(xdg)
        .or_else(|| var("HOME").map(|dir| dir.join(home)))
        .or_else(|| var("LOCALAPPDATA"))
}

/// The file of this run (`None`: it neither reads nor writes one). A run
/// nobody sits at has none unless it names one: what it shows and measures
/// follows from its command line alone. `tool`: it is a capture, a benchmark
/// or a probe.
pub fn file(o: &Options, tool: bool) -> Result<Option<PathBuf>> {
    let alone = tool || o.exercise || o.seconds.is_some() || std::env::var_os("AE_INPUT").is_some();
    match o.settings.as_deref() {
        Some(NONE) => Ok(None),
        Some(file) => {
            ensure!(
                !tool,
                "--settings FILE goes with a window, not with a capture, a benchmark or a probe"
            );
            Ok(Some(file.into()))
        }
        None if alone => Ok(None),
        None => {
            let Some(dir) = user_dir("XDG_CONFIG_HOME", ".config") else {
                return Ok(None);
            };
            let game = crate::game_name(o)?;
            Ok(Some(dir.join("assemble-engine").join(game).join("settings.json")))
        }
    }
}

fn parse(path: &Path) -> Result<Map<String, Value>> {
    match std::fs::read(path) {
        Ok(bytes) => serde_json::from_slice(&bytes).context("it is no JSON object"),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(Map::new()),
        Err(error) => Err(error.into()),
    }
}

/// The values in the file; none, with a warning, when it cannot be read.
pub fn read(path: &Path) -> BTreeMap<String, String> {
    let all = parse(path).unwrap_or_else(|error| {
        eprintln!("[settings] {} is not read: {error:#}", path.display());
        Map::new()
    });
    // (By hand one writes a number or a switch without quotes.)
    let text = |value| match value {
        Value::String(text) => text,
        other => other.to_string(),
    };
    all.into_iter().map(|(name, value)| (name, text(value))).collect()
}

/// Write the changed values (`None`: no more value) into the file as it is
/// now: another client may have written it since, and what this build does not
/// know may be another build's. One that cannot be read is put aside.
pub fn write(path: &Path, changes: &BTreeMap<String, Option<String>>) -> Result<()> {
    let mut all = match parse(path) {
        Ok(all) => all,
        Err(_) => {
            std::fs::rename(path, path.with_extension("json.unread"))?;
            Map::new()
        }
    };
    for (name, value) in changes {
        match value {
            Some(value) => drop(all.insert(name.clone(), Value::String(value.clone()))),
            None => drop(all.remove(name)),
        }
    }
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let mut text = serde_json::to_string_pretty(&all)?;
    text.push('\n');
    // (A reader never sees half a file.)
    let new = path.with_extension(format!("tmp{}", std::process::id()));
    std::fs::write(&new, text)?;
    std::fs::rename(&new, path).inspect_err(|_| drop(std::fs::remove_file(&new)))?;
    Ok(())
}
