//! Stamps the source into `AE_ENGINE` (see `src/lib.rs`).

use std::path::Path;
use std::process::Command;
use xxhash_rust::xxh3::Xxh3;

/// What the programs are built from, besides `ae_ecs`. Games and client
/// modules are not in it: a world is described with its module's own hash.
const SOURCES: [&str; 7] = [
    ".cargo",
    "Cargo.lock",
    "Cargo.toml",
    "rust-toolchain.toml",
    "bins",
    "crates",
    "sdk",
];
const ECS_SOURCES: [&str; 3] = ["Cargo.toml", "macros", "src"];
const NOT_TESTS: [&str; 2] = [":(exclude,glob)bins/*/tests/**", ":(exclude,glob)crates/*/tests/**"];

fn git(dir: &Path, args: &[&str]) -> Option<Vec<u8>> {
    let mut git = Command::new("git");
    // A hook's variables name the repository it runs for, not `dir`'s.
    for name in ["GIT_DIR", "GIT_INDEX_FILE", "GIT_WORK_TREE", "GIT_PREFIX"] {
        git.env_remove(name);
    }
    let out = git
        .env("GIT_OPTIONAL_LOCKS", "0")
        .arg("-C")
        .arg(dir)
        .args(args)
        .output()
        .ok()?;
    out.status.success().then_some(out.stdout)
}

fn line(dir: &Path, args: &[&str]) -> Option<String> {
    Some(String::from_utf8(git(dir, args)?).ok()?.trim().to_string())
}

/// Build again when `path` changes (a directory: anything in it). Cargo
/// would run this every time for a path that does not exist.
fn watch(path: &Path) {
    if path.exists() {
        println!("cargo:rerun-if-changed={}", path.display());
    }
}

/// The commit of the repository at `dir`, which must be its root: a copy
/// without a repository may lie inside another.
fn commit(dir: &Path) -> Option<String> {
    if !line(dir, &["rev-parse", "--show-prefix"])?.is_empty() {
        return None;
    }
    // A commit, a checkout and a reset each write the log of HEAD; without
    // a log, the branch's own file says it.
    let branch = line(dir, &["rev-parse", "--symbolic-full-name", "HEAD"])?;
    for name in ["HEAD", "logs/HEAD", "packed-refs", &branch] {
        watch(&dir.join(line(dir, &["rev-parse", "--git-path", name])?));
    }
    line(dir, &["rev-parse", "HEAD"])
}

/// Adds the files of `paths` that are not as committed, with their bytes;
/// whether there are any.
fn changes(dir: &Path, paths: &[&str], into: &mut Xxh3) -> Option<bool> {
    let status = [
        "status",
        "--porcelain=v1",
        "-z",
        "--untracked-files=all",
        "--no-renames",
        "--",
    ];
    let out = git(dir, &[&status, paths].concat())?;
    let mut any = false;
    // `XY path`, each ended by a 0.
    for entry in out.split(|&b| b == 0).filter(|e| e.len() > 3) {
        let path = std::str::from_utf8(&entry[3..]).ok()?;
        // A file removed has no bytes, which an empty one has not either.
        let bytes = std::fs::read(dir.join(path)).ok();
        into.update(&(path.len() as u64).to_le_bytes());
        into.update(path.as_bytes());
        into.update(&bytes.as_ref().map_or(u64::MAX, |b| b.len() as u64).to_le_bytes());
        into.update(&bytes.unwrap_or_default());
        any = true;
    }
    Some(any)
}

fn source(root: &Path) -> Option<String> {
    let ecs = root.join("ae_ecs");
    let at = commit(root)?;
    let ecs_at = commit(&ecs)?;
    let mut hash = Xxh3::new();
    let mut dirty = changes(root, &[&SOURCES[..], &NOT_TESTS[..]].concat(), &mut hash)?;
    dirty |= changes(&ecs, &ECS_SOURCES, &mut hash)?;
    if line(root, &["rev-parse", "HEAD:ae_ecs"])? != ecs_at {
        hash.update(ecs_at.as_bytes());
        dirty = true;
    }
    let at = &at[..12];
    Some(match dirty {
        true => format!("{at}.dirty.{:016x}", hash.digest()),
        false => at.to_string(),
    })
}

fn main() {
    println!("cargo:rerun-if-env-changed=AE_ENGINE_COMMIT");
    println!("cargo:rerun-if-changed=build.rs");
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let source = match std::env::var("AE_ENGINE_COMMIT") {
        Ok(name) => {
            let ok = (1..=64).contains(&name.len()) && name.bytes().all(|b| b.is_ascii_graphic());
            assert!(ok, "AE_ENGINE_COMMIT={name:?}: 1 to 64 printable characters");
            name
        }
        Err(_) => {
            for path in SOURCES {
                watch(&root.join(path));
            }
            for path in ECS_SOURCES {
                watch(&root.join("ae_ecs").join(path));
            }
            source(&root).unwrap_or_else(|| {
                println!(
                    "cargo:warning=no git repository: the engine's build is `unknown`; name its source with AE_ENGINE_COMMIT"
                );
                "unknown".into()
            })
        }
    };
    println!("cargo:rustc-env=AE_ENGINE={}+{source}", env!("CARGO_PKG_VERSION"));
}
