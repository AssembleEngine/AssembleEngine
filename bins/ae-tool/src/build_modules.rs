//! `ae-tool build [NAME]... [--watch]`: build a game's modules from the source
//! tree, for the programs that run them. `ae-client` and `ae-headless` read
//! what this wrote under `target/` and build nothing themselves.

use ae_modules::{GAME, Kind, Module, build, modified, modules_of};
use anyhow::{Context, Result, bail, ensure};
use std::path::PathBuf;
use std::time::{Duration, SystemTime};

/// How often `--watch` looks at the sources.
const LOOK: Duration = Duration::from_millis(300);

/// Every source file of `module` with when it was changed.
fn stamp(module: &Module) -> Vec<(PathBuf, Option<SystemTime>)> {
    fn walk(path: PathBuf, out: &mut Vec<(PathBuf, Option<SystemTime>)>) {
        match std::fs::read_dir(&path) {
            Ok(entries) => entries.flatten().for_each(|e| walk(e.path(), out)),
            Err(_) => {
                let at = modified(&path);
                out.push((path, at));
            }
        }
    }
    let mut out = Vec::new();
    for path in module.sources() {
        walk(path, &mut out);
    }
    out.sort();
    out.dedup();
    out
}

/// What the sim asks of a module so that it can be saved, checked here for
/// the game's author (a program checks it again when it reads the module).
fn check(module: &Module) -> Result<()> {
    if module.kind == Kind::Sim {
        let bytes = std::fs::read(&module.wasm).with_context(|| format!("read {}", module.wasm.display()))?;
        ae_wasm::snapshot::check(&bytes)
            .with_context(|| format!("{} violates snapshot requirements", module.source))?;
    }
    Ok(())
}

pub fn run(args: &[String]) -> Result<()> {
    let (mut names, mut watch) = (Vec::new(), false);
    for arg in args {
        match arg.as_str() {
            "--watch" => watch = true,
            flag if flag.starts_with('-') => bail!("unknown option {flag} (usage: ae-tool build [NAME]... [--watch])"),
            name => names.push(name),
        }
    }
    if names.is_empty() {
        names.push(GAME);
    }
    let mut modules: Vec<Module> = Vec::new();
    for name in names {
        for module in modules_of(name)? {
            if modules.iter().all(|m| m.source != module.source) {
                modules.push(module);
            }
        }
    }
    let stamps = |modules: &[Module]| modules.iter().map(stamp).collect::<Vec<_>>();
    let mut built = stamps(&modules);
    let good = build(&modules.iter().collect::<Vec<_>>());
    if !watch {
        ensure!(good, "not every module was built");
        return modules.iter().try_for_each(check);
    }
    // (The list of a first build's sources is there only after it.)
    if built.iter().map(Vec::len).ne(stamps(&modules).iter().map(Vec::len)) {
        built = stamps(&modules);
    }
    println!("watching the sources; Ctrl+C ends it");
    loop {
        std::thread::sleep(LOOK);
        let now = stamps(&modules);
        let changed: Vec<&Module> = (modules.iter().zip(built.iter().zip(&now)))
            .filter(|(_, (before, now))| before != now)
            .map(|(m, _)| m)
            .collect();
        if !changed.is_empty() {
            // (From before the build: an edit during it is built next.)
            built = now;
            if build(&changed)
                && let Err(error) = changed.into_iter().try_for_each(check)
            {
                eprintln!("error: {error:#}");
            }
        }
    }
}
