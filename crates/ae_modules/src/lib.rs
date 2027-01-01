//! The WASM modules made from a source tree: a game's sim (`games/NAME`),
//! its client module (`client/NAME`) and its menu's (`client/NAME_menu`).
//! Where each goes when it is built, the cargo command that builds it, and
//! reading the one last built.
//!
//! Two things build a game: `ae-tool build` (`cargo game`), and the build
//! scripts of the programs that run one ([`build_with_program`]), so that
//! `cargo build` and `cargo run` make the game along with the program. The
//! programs themselves only read modules ([`read_built`]).
//!
//! The crate is small because it is a build dependency: a script starts as
//! soon as it is compiled, beside the rest of the engine.

use anyhow::{Context, Result, ensure};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Instant, SystemTime};

/// The game built when none is named.
pub const GAME: &str = "skirmish";

/// What every module is built for.
pub const TARGET: &str = "wasm32-wasip1-threads";

/// The flags every client module (scene and UI) is built with
/// (`CARGO_ENCODED_RUSTFLAGS`, `\x1f`-separated; the caller's own flags are
/// not passed on): 128-bit WASM SIMD, the constructors exported for the
/// host to run, what a second instance needs to have a stack and thread
/// locals of its own (`ae_render::module::Worker`), and a 4 GiB maximum
/// memory (the target's own is 1 GiB).
pub const CLIENT_RUSTFLAGS: &str = "-Ctarget-feature=+simd128\x1f-Clink-arg=--export=__wasm_call_ctors\x1f-Clink-arg=--export=__wasi_init_tp\x1f-Clink-arg=--export-if-defined=__stack_pointer\x1f-Clink-arg=--export-if-defined=__tls_base\x1f-Clink-arg=--export-if-defined=__tls_size\x1f-Clink-arg=--export-if-defined=__tls_align\x1f-Clink-arg=--export-if-defined=__wasm_init_tls\x1f-Clink-arg=--max-memory=4294967296";

/// The source tree games and client modules are built from: the current
/// directory or the nearest one above it that is a checkout or the SDK
/// archive unpacked (it holds `sdk/ae-sdk` and `games`), else the checkout
/// this program was built in. A released program was built on another
/// machine, so there only the first applies.
pub fn source_root() -> PathBuf {
    std::env::current_dir()
        .ok()
        .and_then(|dir| root_above(&dir))
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))
}

/// Where the engine's own packages are (`packages/`), which any game or map may
/// depend on: beside this program, as in a release, else in the source tree.
/// None: there is no such directory.
pub fn engine_packages() -> Vec<PathBuf> {
    let beside = std::env::current_exe()
        .ok()
        .and_then(|exe| Some(exe.parent()?.to_path_buf()));
    (beside.into_iter().chain([source_root()]))
        .map(|dir| dir.join("packages"))
        .find(|dir| dir.is_dir())
        .into_iter()
        .collect()
}

fn root_above(dir: &Path) -> Option<PathBuf> {
    dir.ancestors()
        .find(|d| d.join("sdk/ae-sdk/Cargo.toml").is_file() && d.join("games").is_dir())
        .map(Path::to_path_buf)
}

/// The two kinds of module, each with its flags and its target directory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Sim,
    /// A HUD and scene, or a menu.
    Client,
}

impl Kind {
    fn target_dir(self) -> PathBuf {
        source_root().join(match self {
            Kind::Sim => "target/game-guests",
            Kind::Client => "target/client-modules",
        })
    }

    /// Where the module of the crate `crate_name` goes when it is built.
    pub fn wasm(self, crate_name: &str) -> PathBuf {
        let release = self.target_dir().join(TARGET).join("release");
        release.join(format!("{crate_name}.wasm"))
    }

    /// `cargo build --release` of the module crate in `dir`, which is a
    /// workspace of its own.
    ///
    /// Client modules are built with WASM SIMD ([`CLIENT_RUSTFLAGS`]): their
    /// floats need not be exact (only the sim's must be), so they take every
    /// optimisation the target offers.
    pub fn command(self, dir: &Path) -> Command {
        let mut cargo = Command::new(std::env::var("CARGO").unwrap_or_else(|_| "cargo".into()));
        cargo
            .args(["build", "--release", "--target", TARGET, "--manifest-path"])
            .arg(dir.join("Cargo.toml"))
            .arg("--target-dir")
            .arg(self.target_dir())
            .env_remove("RUSTFLAGS")
            .env_remove("CARGO_ENCODED_RUSTFLAGS");
        if self == Kind::Client {
            cargo.env("CARGO_ENCODED_RUSTFLAGS", CLIENT_RUSTFLAGS);
        }
        cargo
    }
}

/// A module of the source tree.
pub struct Module {
    pub kind: Kind,
    /// Its directory in the tree (`games/skirmish`), its name in messages.
    pub source: String,
    pub dir: PathBuf,
    pub wasm: PathBuf,
}

impl Module {
    /// `games/NAME`.
    pub fn sim(name: &str) -> Self {
        Self::new(Kind::Sim, "games", "ae_game", name)
    }

    /// `client/NAME`.
    pub fn client(name: &str) -> Self {
        Self::new(Kind::Client, "client", "ae_client", name)
    }

    fn new(kind: Kind, parent: &str, prefix: &str, name: &str) -> Self {
        let source = format!("{parent}/{name}");
        Self {
            kind,
            dir: source_root().join(&source),
            wasm: kind.wasm(&format!("{prefix}_{name}")),
            source,
        }
    }

    pub fn exists(&self) -> bool {
        self.dir.join("Cargo.toml").is_file()
    }

    fn build(&self) -> Result<()> {
        let (since, before) = (Instant::now(), modified(&self.wasm));
        // Several run at once, so no progress bars: a line for each crate.
        let status = (self.kind.command(&self.dir))
            .env("CARGO_TERM_PROGRESS_WHEN", "never")
            .status()
            .context("run cargo")?;
        ensure!(status.success(), "{} did not build", self.source);
        match modified(&self.wasm) == before {
            true => println!("{}: up to date", self.source),
            false => println!("{}: built in {:.1} s", self.source, since.elapsed().as_secs_f32()),
        }
        Ok(())
    }

    /// The files and directories the module is made of: its own directory's,
    /// and those cargo listed when it last built it (the crates it uses,
    /// included files).
    pub fn sources(&self) -> Vec<PathBuf> {
        let mut out: Vec<PathBuf> = ["src", "shaders", "build.rs", "Cargo.toml", "Cargo.lock"]
            .iter()
            .map(|p| self.dir.join(p))
            .collect();
        let listed = std::fs::read_to_string(self.wasm.with_extension("d")).unwrap_or_default();
        let made = source_root().join("target");
        out.extend(listed_sources(&listed, &made.canonicalize().unwrap_or(made)));
        out.retain(|p| p.exists());
        out.sort();
        out.dedup();
        out
    }
}

/// When `path` was last changed.
pub fn modified(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

/// The paths of cargo's `OUTPUT: SOURCE SOURCE...` (a space in a path is
/// `\ `), without what the build itself wrote (under `made`).
fn listed_sources(text: &str, made: &Path) -> Vec<PathBuf> {
    let Some((_, sources)) = text.lines().next().and_then(|l| l.split_once(": ")) else {
        return Vec::new();
    };
    sources
        .replace("\\ ", "\0")
        .split(' ')
        .filter(|s| !s.is_empty())
        .map(|s| PathBuf::from(s.replace('\0', " ")))
        .filter(|p| !p.starts_with(made))
        .collect()
}

/// What goes by `name`: the game's sim (`games/NAME`), its client module
/// (`client/NAME`) and its menu's (`client/NAME_menu`), those there are.
pub fn modules_of(name: &str) -> Result<Vec<Module>> {
    let mut found = vec![
        Module::sim(name),
        Module::client(name),
        Module::client(&format!("{name}_menu")),
    ];
    found.retain(Module::exists);
    ensure!(
        !found.is_empty(),
        "no game or client module `{name}` (looked for games/{name}, client/{name} and client/{name}_menu in {})",
        source_root().display()
    );
    Ok(found)
}

/// Build `modules`, the sims and the client modules at the same time (each
/// kind has one target directory, which one cargo at a time may use). Whether
/// all of them did; each that did not is reported.
pub fn build(modules: &[&Module]) -> bool {
    let all = |kind: Kind| {
        let mut good = true;
        for module in modules.iter().filter(|m| m.kind == kind) {
            if let Err(error) = module.build() {
                eprintln!("error: {error:#}");
                good = false;
            }
        }
        good
    };
    std::thread::scope(|s| {
        let sims = s.spawn(|| all(Kind::Sim));
        let clients = all(Kind::Client);
        sims.join().unwrap_or(false) && clients
    })
}

/// `AE_BUILD_GAME=0`: `cargo build` and `cargo run` leave the game alone.
const SWITCH: &str = "AE_BUILD_GAME";
/// What clippy and rust-analyzer set for the build scripts they run.
const WRAPPER: &str = "RUSTC_WORKSPACE_WRAPPER";
const ANALYZER: &str = "RA_RUSTC_WRAPPER";

/// For the build script of a program that runs a game: build the modules of
/// [`GAME`] it reads (`kinds`), and again when a source of theirs changes. One
/// that does not compile fails the program's build, with the compiler's
/// errors.
///
/// Not under clippy or rust-analyzer, which run no program, nor with
/// [`SWITCH`] at 0.
pub fn build_with_program(kinds: &[Kind]) {
    let is = |name: &str, what: fn(&str) -> bool| std::env::var(name).is_ok_and(|v| what(&v));
    if is(SWITCH, |v| v == "0") || is(WRAPPER, |v| v.contains("clippy-driver")) || is(ANALYZER, |_| true) {
        // The next build without them runs the script again. (Only here: a
        // game that is built needs nothing from a clippy run after it.)
        for name in [SWITCH, WRAPPER, ANALYZER] {
            println!("cargo:rerun-if-env-changed={name}");
        }
        return;
    }
    let mut modules = modules_of(GAME).expect("the game's source");
    modules.retain(|m| kinds.contains(&m.kind));
    if !build(&modules.iter().collect::<Vec<_>>()) {
        println!("cargo::error=the game `{GAME}` did not build ({SWITCH}=0 builds the program without it)");
        std::process::exit(1);
    }
    for path in modules.iter().flat_map(Module::sources) {
        println!("cargo:rerun-if-changed={}", path.display());
    }
}

/// The module `wasm` as it was last built from `source` (a directory of the
/// source tree), which goes by `name`. When that was goes to stderr, since an
/// edit of the source is not in it until the next build.
pub fn read_built(source: &str, name: &str, wasm: &Path) -> Result<Vec<u8>> {
    let bytes = std::fs::read(wasm).map_err(|error| match error.kind() {
        std::io::ErrorKind::NotFound => not_built(&[source], name),
        _ => anyhow::Error::new(error).context(format!("read {}", wasm.display())),
    })?;
    if let Some(age) = modified(wasm).and_then(|at| at.elapsed().ok()) {
        eprintln!("{source}: the module built {} ago", span(age.as_secs()));
    }
    Ok(bytes)
}

/// Why the modules of `sources` cannot be read, and what makes them: a build
/// of `names`.
pub fn not_built(sources: &[impl AsRef<str>], names: &str) -> anyhow::Error {
    let sources: Vec<&str> = sources.iter().map(AsRef::as_ref).collect();
    anyhow::anyhow!(
        "not built in {}: {}. Run `cargo game {names}` there (with the SDK: `ae-tool build {names}`)",
        source_root().display(),
        sources.join(", ")
    )
}

fn span(seconds: u64) -> String {
    match seconds {
        0..120 => format!("{seconds} s"),
        120..7200 => format!("{} min", seconds / 60),
        7200..172_800 => format!("{} h", seconds / 3600),
        _ => format!("{} days", seconds / 86_400),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_source_root_is_the_nearest_tree_above() {
        let base = std::env::temp_dir().join(format!("ae-source-root-{}", std::process::id()));
        let deep = base.join("games/skirmish/src");
        std::fs::create_dir_all(&deep).unwrap();
        assert_ne!(root_above(&deep).as_deref(), Some(&*base), "no SDK there yet");
        std::fs::create_dir_all(base.join("sdk/ae-sdk")).unwrap();
        std::fs::write(base.join("sdk/ae-sdk/Cargo.toml"), "").unwrap();
        assert_eq!(root_above(&deep).as_deref(), Some(&*base));
        assert_eq!(root_above(&base).as_deref(), Some(&*base));
        std::fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn the_sources_of_a_dep_info_file() {
        let text =
            "/w/target/m.wasm: /w/client/a/src/lib.rs /w/my\\ sdk/lib.rs /w/target/out/a.spv /w/client/a/shaders\n";
        let paths = ["/w/client/a/src/lib.rs", "/w/my sdk/lib.rs", "/w/client/a/shaders"];
        assert_eq!(listed_sources(text, Path::new("/w/target")), paths.map(PathBuf::from));
        assert!(listed_sources("", Path::new("/w/target")).is_empty());
    }

    #[test]
    fn a_name_is_a_game_and_its_client_modules() {
        let sources = |name| -> Vec<String> {
            let found = modules_of(name).unwrap();
            found.into_iter().map(|m| m.source).collect()
        };
        assert_eq!(
            sources("skirmish"),
            ["games/skirmish", "client/skirmish", "client/skirmish_menu"]
        );
        assert_eq!(sources("sandbox"), ["games/sandbox"]);
        assert_eq!(sources("skirmish_menu"), ["client/skirmish_menu"]);
        assert!(modules_of("nothing").is_err());
    }
}
