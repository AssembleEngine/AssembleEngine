//! Render modules on the host: loading one with wasmtime, calling its
//! `declare` and `frame` exports (contract in [`ae_render_abi::module`]),
//! and building the in-repo modules (`render/<name>`).
//!
//! A game's client module has two halves in one instance: the scene (the
//! render contract) and, when it exports `ae_ui_*`, the UI
//! ([`ae_ui::module`]), which share the module's memory and state. It is
//! trusted (like the sim module) but gets its own store and memory, and no
//! imports beyond the UI's `ae_ui` ones and the guest heap's and std's few
//! (`ae_wasm::guest`; other WASI calls trap): everything it hands back is copied
//! out of its memory with bounds checks, and the graph and program table
//! are validated before use (`ae_framegraph::descriptor::decode`,
//! `scene::replay`). A trap is an error the caller can survive: the scene
//! keeps its last good graph, and the instance's sounds fade out
//! ([`AudioSink::end_all`]). A call that runs [`HANG_SECONDS`] is stopped
//! as a hang (wasmtime's epoch interruption, which costs the frame path
//! far less than fuel).
//!
//! **Memory.** A module is built for `wasm32-wasip1-threads` and imports a
//! shared `env.memory` the host makes, laid out as the sim's is
//! (`ae_wasm::guest::GuestSpace`): the module's part, then one page pool
//! that its heap (`ae-render-sdk` installs `ae-heap`'s) and the render
//! world's columns share, and that alone grows the memory, up to
//! [`MAX_MEMORY_PAGES`]. A shared memory never moves, so host structures
//! hold addresses into it, and another thread may write the render world's
//! pages while the module runs.

use crate::colorspace::{Gamut, WorkingSpace};
use crate::encode::{DisplayLevels, OutputEncoding};
use ae_render_abi::module::{self as abi, DeclareInput};
use ae_store::ComponentId;
use ae_store::channel::{Channel, Channels, Content, Side};
use ae_store::render::{Ahead, Query, Reader, RenderComponent, RenderWorld, View, Writer};
use ae_ui::module::{HasUi, Projector, UiExports, UiHost};
use ae_wasm::LastCompiled;
use ae_wasm::guest::{self, GuestHeap, GuestIo, GuestPages, GuestSpace};
use ae_wasm::source_root as repo_root;
use anyhow::{Context as _, Result, bail, ensure};
use ash::vk;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;
use std::time::Instant;
use wasmtime::{
    Cache, CacheConfig, Caller, Config, Engine, ExternType, Linker, MemoryType, SharedMemory, Store, StoreLimits,
    StoreLimitsBuilder, TypedFunc,
};

/// What a module is asked to declare for: the target, the scene's flags and
/// the output's display spec.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeclareTarget {
    pub width: u32,
    pub height: u32,
    pub color_format: vk::Format,
    /// `DECLARE_*` flags: units, readback, water and its tiers, shadows, particles.
    pub flags: u32,
    /// How the output encodes the display's light: HDR keeps the display
    /// intermediate and ends in `post.encode`, SDR has neither.
    pub encoding: OutputEncoding,
    /// The display's paper white and peak, in signal nits.
    pub levels: DisplayLevels,
    /// The space the scene is lit in and the display intermediate stores.
    pub working: WorkingSpace,
    /// The gamut `post.encode` maps the display to.
    pub gamut: Gamut,
}

impl DeclareTarget {
    /// The [`DeclareInput`] the host writes into the module's memory.
    pub fn to_abi(self) -> DeclareInput {
        DeclareInput {
            width: self.width,
            height: self.height,
            color_format: self.color_format.as_raw() as u32,
            flags: self.flags,
            encoding: self.encoding.to_wire(),
            working_space: self.working.to_wire(),
            output_gamut: self.gamut.to_wire(),
            paper_white: self.levels.paper_white,
            peak: self.levels.peak,
            reserved: [0; 6],
        }
    }
}

/// A call into a module that runs this long is a hang and is stopped.
pub const HANG_SECONDS: u64 = 2;
/// How often the hang guard's clock ticks.
const EPOCH: Duration = Duration::from_millis(100);
/// The most memory a module's memory grows to, in 64 KiB pages (4 GiB, the
/// wasm32 limit).
pub const MAX_MEMORY_PAGES: u64 = 65536;
/// The region past the module's own initial memory that wasi-libc's malloc
/// (for libc's internal needs) takes, in 64 KiB pages (4 MiB).
const LIBC_PAGES: u64 = 64;
/// The page pool's page size.
const POOL_PAGE_BYTES: usize = 4096;

/// The compiled modules' total size on disk: past it, wasmtime drops the
/// ones least recently used (it looks once an hour at most).
pub const COMPILED_CAP: u64 = 128 << 20;

/// The compiled modules' cache, once [`keep_compiled_on_disk`] made it.
static COMPILED: OnceLock<Cache> = OnceLock::new();

/// Keep client modules' compiled code on disk between runs, in
/// `assemble-engine/wasm/` of the user's cache directory (wasmtime's own
/// cache, zstd files). An entry's key is the module's bytes, every compiler
/// setting, wasmtime's revision and this executable's modification time: the
/// first start of a new build compiles the module, later ones read it.
///
/// Call it before the first [`engine`]. The client's window and `--capture`
/// call it; tests, `--bench` and tools do not, so they neither read nor
/// write the files. Sim modules are always compiled.
pub fn keep_compiled_on_disk() {
    let Some(dir) = crate::device::cache_dir("wasm") else {
        return;
    };
    match compiled_cache(&dir) {
        Ok(cache) => drop(COMPILED.set(cache)),
        Err(e) => eprintln!("warning: compiled modules' cache {}: {e:#}", dir.display()),
    }
}

fn compiled_cache(dir: &Path) -> Result<Cache> {
    let mut config = CacheConfig::new();
    config
        .with_directory(dir)
        .with_files_total_size_soft_limit(COMPILED_CAP)
        // No second, slow compression of an often used file while a game runs.
        .with_optimized_compression_usage_counter_threshold(u64::MAX);
    Ok(Cache::new(config)?)
}

/// The settings client modules are compiled with.
fn config(cache: Option<Cache>) -> Config {
    let mut config = Config::new();
    config.epoch_interruption(true);
    config.wasm_threads(true);
    config.shared_memory(true);
    config.cache(cache);
    config
}

/// The wasmtime engine for client modules (Cranelift, shared memories,
/// epoch interruption). One per process, with one thread that advances
/// its epoch every [`EPOCH`].
pub fn engine() -> Engine {
    static ENGINE: OnceLock<Engine> = OnceLock::new();
    ENGINE
        .get_or_init(|| {
            let engine = Engine::new(&config(COMPILED.get().cloned())).expect("the client modules' wasmtime engine");
            let ticking = engine.weak();
            std::thread::Builder::new()
                .name("wasm-epoch".into())
                .spawn(move || {
                    ae_threads::place(ae_threads::Role::Background);
                    while let Some(engine) = ticking.upgrade() {
                        engine.increment_epoch();
                        drop(engine);
                        std::thread::sleep(EPOCH);
                    }
                })
                .expect("the wasm epoch thread");
            engine
        })
        .clone()
}

/// The render world the module reads (`ae_world` imports): its reader and
/// the queries the module made, by their sorted components.
struct WorldLink {
    seat: Seat,
    queries: Vec<(Vec<u64>, Query)>,
    /// The models the `ae_model` imports answer about, by id.
    models: Arc<BTreeMap<u64, Arc<ae_model::Model>>>,
    /// See [`SceneWasm::ticks_made`].
    made: [u64; 2],
}

/// Whose instance it is: the frame its `ae_world` imports read.
enum Seat {
    /// The render thread's: R.
    Render(Reader),
    /// The worker's ([`Worker`]): the frame it works on, ahead of R.
    Ahead(Ahead),
}

impl WorldLink {
    fn world(&self) -> &Arc<RenderWorld> {
        match &self.seat {
            Seat::Render(r) => r.world(),
            Seat::Ahead(a) => a.world(),
        }
    }

    fn current(&self) -> Option<View<'_>> {
        match &self.seat {
            Seat::Render(r) => r.current(),
            Seat::Ahead(a) => a.current(),
        }
    }

    /// The render thread's reader (the worker's instance has none).
    fn reader(&self) -> Option<&Reader> {
        match &self.seat {
            Seat::Render(r) => Some(r),
            Seat::Ahead(_) => None,
        }
    }
}

/// The sound a module instance plays through (`ae_audio` imports): the
/// client's output hands each instance its own [`AudioSink`], so a reload's
/// new instance and the old one, alive at once, keep their voices apart.
/// The client implements both over `ae_audio`; the renderer does not
/// depend on it.
pub trait AudioOut: Send + Sync {
    /// A new instance's sink (a new generation of voice handles).
    fn instance(&self) -> Box<dyn AudioSink>;
}

/// One module instance's sound (`ae_render_abi::module::audio`). Dropping
/// it fades out every voice the instance started.
pub trait AudioSink: Send {
    /// The id of sound file `path`, or `MISSING`.
    fn sound(&self, path: &str) -> u32;
    /// 1 decoded, 0 loading, `MISSING`.
    fn ready(&self, id: u32) -> u32;
    /// Seconds (0 until ready).
    fn length(&self, id: u32) -> f32;
    /// The id of a playlist for the `Music` command, or `MISSING`; a sink
    /// without music has none.
    fn playlist(&self, _list: &abi::audio::Playlist) -> u32 {
        abi::audio::MISSING
    }
    /// Which track of the instance's playlist is heard, or `MISSING`.
    fn track(&self) -> u32 {
        abi::audio::MISSING
    }
    /// The title and the artist in the tags of the track heard, empty where
    /// it has none; `None` once `track` is not the one heard.
    fn tags(&self, _track: u32) -> Option<[String; 2]> {
        None
    }
    /// The user's volume of a bus or of `MASTER`, from 0 to 1.
    fn volume(&self, _bus: u32) -> f32 {
        1.0
    }
    fn set_volume(&self, _bus: u32, _volume: f32) {}
    /// One batch of commands, in order (already checked to decode).
    fn submit(&mut self, batch: &[abi::audio::Command]);
    /// Append the handles that ended since the last call.
    fn ended(&mut self, out: &mut Vec<u32>);
    /// Fade out every voice of the instance (its module trapped, or its
    /// frames stopped); its music stands still until its next batch.
    fn end_all(&mut self, fade: f32);
}

/// A trapped or hung module's voices fade out over this long.
pub const TRAP_FADE: f32 = 0.05;
/// The frames stopped (the window minimized): the module's voices fade out
/// over this long.
pub const IDLE_FADE: f32 = 0.1;
/// The most ended handles a module host keeps for a module that does not
/// take them (the oldest are dropped).
const MAX_ENDED: usize = 1 << 16;

/// The store's data: the UI's import state, the guest heap's, the render
/// world's, the sound's and the limits.
struct ModuleHost {
    world: Option<WorldLink>,
    ui: UiHost,
    memory: SharedMemory,
    heap: Arc<GuestHeap>,
    pages: Arc<GuestPages>,
    /// What the module wrote to stdout and stderr since the last call (a
    /// panic message), for the error a trap becomes.
    output: Vec<u8>,
    limits: StoreLimits,
    /// The process's channels (`ae_channel` imports) and the turn the
    /// module holds, with the bytes `read` hands over.
    channels: Channels,
    turn: Option<(Arc<Channel>, Vec<u8>)>,
    /// The content's files (`ae_content`); `None`: none.
    content: Option<Content>,
    /// The instance's sound (`ae_audio`); `None`: none, and every `Play`
    /// ends at once.
    audio: Option<Box<dyn AudioSink>>,
    /// Ended handles not yet taken by the module.
    ended: Vec<u32>,
}

impl ModuleHost {
    /// Fade out the instance's voices over `fade` (a trap or a hang, or
    /// the frames stopped).
    fn end_sounds(&mut self, fade: f32) {
        if let Some(a) = self.audio.as_mut() {
            a.end_all(fade);
        }
    }
}

impl HasUi for ModuleHost {
    fn ui(&self) -> &UiHost {
        &self.ui
    }
    fn ui_mut(&mut self) -> &mut UiHost {
        &mut self.ui
    }
    fn shared_memory(&self) -> Option<&SharedMemory> {
        Some(&self.memory)
    }
}

impl GuestIo for ModuleHost {
    fn memory(&self) -> &SharedMemory {
        &self.memory
    }
    fn heap(&self) -> Option<&GuestHeap> {
        Some(&self.heap)
    }
    fn pages(&self) -> Option<&GuestPages> {
        Some(&self.pages)
    }
    fn output(&mut self) -> &mut Vec<u8> {
        &mut self.output
    }
}

pub const MODULE_TARGET: &str = "wasm32-wasip1-threads";

/// The flags every client module (scene and UI) is built with
/// (`CARGO_ENCODED_RUSTFLAGS`, `\x1f`-separated; the caller's own flags are
/// not passed on): 128-bit WASM SIMD, the constructors exported for the
/// host to run, what a second instance needs to have a stack and thread
/// locals of its own ([`Worker`]), and a 4 GiB maximum memory (the target's
/// own is 1 GiB).
pub const MODULE_RUSTFLAGS: &str = "-Ctarget-feature=+simd128\x1f-Clink-arg=--export=__wasm_call_ctors\x1f-Clink-arg=--export=__wasi_init_tp\x1f-Clink-arg=--export-if-defined=__stack_pointer\x1f-Clink-arg=--export-if-defined=__tls_base\x1f-Clink-arg=--export-if-defined=__tls_size\x1f-Clink-arg=--export-if-defined=__tls_align\x1f-Clink-arg=--export-if-defined=__wasm_init_tls\x1f-Clink-arg=--max-memory=4294967296";

/// The source directory of an in-repo client module (`client/<name>`).
pub fn module_dir(name: &str) -> PathBuf {
    repo_root().join("client").join(name)
}

/// `cargo build --release` the in-repo client module `client/<name>` (crate
/// `ae_client_<name>`) for [`MODULE_TARGET`] and return its bytes, or read
/// `name` as a file when it ends in `.wasm`. Build output goes to
/// `target/client-modules`.
pub fn build(name: &str) -> Result<Vec<u8>> {
    if name.ends_with(".wasm") {
        return std::fs::read(name).with_context(|| format!("read {name}"));
    }
    build_crate(&module_dir(name), &format!("ae_client_{name}"))
}

/// `cargo build --release` the render module crate in `dir` (crate
/// `crate_name`) for [`MODULE_TARGET`] and return its bytes.
///
/// Render modules are built with WASM SIMD ([`MODULE_RUSTFLAGS`]): their
/// floats need not be exact (only the sim's must be), so they take every
/// optimisation the target offers.
pub fn build_crate(dir: &Path, crate_name: &str) -> Result<Vec<u8>> {
    let name = crate_name;
    let manifest = dir.join("Cargo.toml");
    ensure!(
        manifest.exists(),
        "no render module `{name}` (looked for {})",
        manifest.display()
    );
    let target_dir = repo_root().join("target/client-modules");
    let output = Command::new(std::env::var("CARGO").unwrap_or_else(|_| "cargo".into()))
        .args([
            "build",
            "--release",
            "--quiet",
            "--target",
            MODULE_TARGET,
            "--manifest-path",
        ])
        .arg(&manifest)
        .arg("--target-dir")
        .arg(&target_dir)
        .env_remove("RUSTFLAGS")
        .env("CARGO_ENCODED_RUSTFLAGS", MODULE_RUSTFLAGS)
        .output()
        .map_err(anyhow::Error::from)
        .context("run cargo for the render module")?;
    ensure!(
        output.status.success(),
        "render module build failed ({}):\n{}",
        manifest.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    let wasm = target_dir
        .join(MODULE_TARGET)
        .join("release")
        .join(format!("{name}.wasm"));
    std::fs::read(&wasm).with_context(|| format!("read {}", wasm.display()))
}

/// What a version-6 module's `declare` returned.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SceneDeclared {
    pub graph: Vec<u8>,
    pub table: Vec<u8>,
    /// The index table's length in words (the host writes it after a bake).
    pub index_words: u32,
}

/// What a version-6 module's `frame` returned.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SceneFrame {
    pub commands: Vec<u32>,
    /// Each upload and its bytes, copied out of the module's memory.
    pub uploads: Vec<(ae_render_abi::commands::Upload, Vec<u8>)>,
}

/// What a scene is asked of a module that is a UI alone.
const NO_SCENE: &str = "the module has no scene";

/// The scene half of a module ([`ae_render_abi::module::CONTRACT_VERSION`]).
struct SceneExports {
    declare: TypedFunc<(), u32>,
    frame: TypedFunc<(), u32>,
    declare_input: u32,
    input: u32,
}

/// A loaded client module: a game's scene renderer with its UI
/// ([`Self::load`]), or a UI alone, such as its menu ([`Self::load_ui`]).
pub struct SceneWasm {
    store: Store<ModuleHost>,
    ui: Option<UiExports>,
    memory: SharedMemory,
    /// The module's memory laid out: the pool its heap and the render
    /// world's columns share.
    space: Arc<GuestSpace>,
    scene: Option<SceneExports>,
    indices: Option<(u32, u32)>,
    /// The compiled module, for [`Self::start_worker`]'s instance.
    module: wasmtime::Module,
    worker: Option<Worker>,
    pub loaded: Instant,
}

/// The module's export that works on a frame of the render world before the
/// render thread takes it: `(tick, period_us, observer)`.
pub const EXPORT_AHEAD: &str = "ae_render_ahead";
type AheadFn = TypedFunc<(u64, u64, u32), ()>;

/// The worker's stack, bytes.
const WORKER_STACK: u32 = 1 << 20;

/// A thread with a second instance of the module, over the same memory,
/// that runs the module's [`EXPORT_AHEAD`] on each frame of the render
/// world before the render thread gets it. The two share the module's
/// statics and heap; its thread locals and stack are each one's own.
struct Worker {
    stop: Arc<AtomicBool>,
    /// Why it ended, if it trapped.
    failed: Arc<Mutex<Option<String>>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Worker {
    fn start(mut store: Store<ModuleHost>, run: AheadFn) -> Result<Self> {
        let (stop, failed) = (Arc::new(AtomicBool::new(false)), Arc::new(Mutex::new(None)));
        let (stopped, says) = (stop.clone(), failed.clone());
        let thread = std::thread::Builder::new()
            .name("render-ahead".into())
            .spawn(move || {
                ae_threads::place(ae_threads::Role::Render);
                while !stopped.load(Ordering::Relaxed) {
                    let Some(Seat::Ahead(ahead)) = store.data_mut().world.as_mut().map(|w| &mut w.seat) else {
                        return;
                    };
                    // (Now and then it looks whether it is to stop.)
                    let Some(stamp) = ahead.next(Duration::from_millis(50)) else {
                        continue;
                    };
                    guard(&mut store);
                    let args = (stamp.tick, stamp.period.as_micros() as u64, stamp.observer);
                    if let Err(e) = run.call(&mut store, args) {
                        let e = with_output(&mut store, e.into());
                        *says.lock().unwrap() = Some(format!("{e:#}"));
                        return;
                    }
                    if let Some(Seat::Ahead(ahead)) = store.data_mut().world.as_mut().map(|w| &mut w.seat) {
                        ahead.done();
                    }
                }
            })
            .context("the render module's worker thread")?;
        Ok(Self {
            stop,
            failed,
            thread: Some(thread),
        })
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// A call may run [`HANG_SECONDS`] from now; what the module writes from
/// now on is the call's. What it wrote in the last call, which returned
/// (a trap takes it into its error, [`with_output`]), goes to the
/// process's stderr first, each line after `module: `: its warnings and
/// `--audio-debug`'s lines.
fn guard(store: &mut Store<ModuleHost>) {
    store.set_epoch_deadline(HANG_SECONDS * 1000 / EPOCH.as_millis() as u64);
    let output = &mut store.data_mut().output;
    if !output.is_empty() {
        for line in String::from_utf8_lossy(output).lines() {
            eprintln!("module: {line}");
        }
        output.clear();
    }
}

/// Words a chunk record takes: rows, entities, then a column per component.
const CHUNK_HEAD_WORDS: usize = 2;

/// The render world imports (`ae_world`):
///
/// | Import | What it does |
/// |---|---|
/// | `acquire(out) -> u32` | make the newest published frame R; 1 and `{tick: u64, age_us: u64}` at `out`, or 0 before the first |
/// | `store() -> u32` | which of the render world's stores (0..4) the frame read is in: the same place for the worker and, once it acquired the frame, for the render thread, and nobody else's meanwhile |
/// | `go_on(ahead)` | the module took a tick, the worker's work on it (`ahead` 1) or its own (0); the worker may take its next frame ([`SceneWasm::start_worker`]): the render thread has what it made of the one acquired. Said for the module when its `frame` returns |
/// | `query(ids, n) -> u32` | a query for rows holding all `n` component ids (`u64`s at `ids`); a handle |
/// | `chunks(query, ids, n, out, cap) -> u32` | R's chunks the query matches: up to `cap` records at `out`, each `u32 rows, u32 entities` (offset of `rows` `u64` ids), then per component `u32` (offset of its column); returns the total |
/// | `parents(ids, n, out)` | the parent in R of each of the `n` `u64` ids at `ids`, as `n` `u64`s at `out` (0: none, or not in R) |
/// | `children(entity, out, cap) -> u32` | `entity`'s children in R in link order: up to `cap` `u64` ids at `out`; returns the count |
///
/// Offsets are into the module's memory: R's columns live there. A module
/// without a render world gets 0 from each; a bad handle or range traps.
/// `ae_world::acquire`'s header: tick, age (µs), period (µs), observer
/// (`u64`s).
pub const FRAME_HEADER_WORDS: usize = 4;

fn link_world(linker: &mut Linker<ModuleHost>) -> Result<()> {
    fn trap(e: anyhow::Error) -> wasmtime::Error {
        wasmtime::Error::msg(format!("{e:#}"))
    }
    fn ids(memory: &SharedMemory, at: u32, n: u32) -> Result<Vec<ComponentId>> {
        ensure!(
            n as usize <= ae_store::MAX_QUERY_TERMS,
            "{n} components (at most {})",
            ae_store::MAX_QUERY_TERMS
        );
        let bytes = guest::read_guest(memory, at, n as usize * 8)?;
        Ok(bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| ComponentId(u64::from_le_bytes(*b)))
            .collect())
    }
    linker.func_wrap(
        "ae_world",
        "acquire",
        |mut caller: Caller<'_, ModuleHost>, out: u32| -> wasmtime::Result<u32> {
            let host = caller.data_mut();
            // (The worker's frame is given to it: it takes none.)
            let Some(Seat::Render(reader)) = host.world.as_mut().map(|w| &mut w.seat) else {
                return Ok(0);
            };
            let Some(stamp) = reader.refresh() else {
                return Ok(0);
            };
            let age = stamp.published.elapsed().as_micros() as u64;
            let period = stamp.period.as_micros() as u64;
            let mut header = [0u8; 8 * FRAME_HEADER_WORDS];
            for (k, word) in [stamp.tick, age, period, stamp.observer as u64].into_iter().enumerate() {
                header[8 * k..8 * k + 8].copy_from_slice(&word.to_le_bytes());
            }
            guest::write_guest(&host.memory, out, &header).map_err(trap)?;
            Ok(1)
        },
    )?;
    linker.func_wrap("ae_world", "store", |caller: Caller<'_, ModuleHost>| -> u32 {
        let view = caller.data().world.as_ref().and_then(|l| l.current());
        view.map_or(0, |v| v.store_index() as u32)
    })?;
    linker.func_wrap("ae_world", "go_on", |mut caller: Caller<'_, ModuleHost>, ahead: u32| {
        if let Some(link) = caller.data_mut().world.as_mut()
            && let Seat::Render(r) = &link.seat
        {
            r.go_on();
            link.made[(ahead == 0) as usize] += 1;
        }
    })?;
    linker.func_wrap(
        "ae_world",
        "query",
        |mut caller: Caller<'_, ModuleHost>, at: u32, n: u32| -> wasmtime::Result<u32> {
            let host = caller.data_mut();
            let wanted = ids(&host.memory, at, n).map_err(trap)?;
            let Some(link) = host.world.as_mut() else { return Ok(0) };
            // A component this world has none of matches no rows (a game's
            // optional one its sim does not declare).
            if wanted.iter().any(|&c| link.world().component_size(c).is_none()) {
                return Ok(0);
            }
            let mut key: Vec<u64> = wanted.iter().map(|c| c.0).collect();
            key.sort_unstable();
            if let Some(k) = link.queries.iter().position(|(q, _)| *q == key) {
                return Ok(k as u32 + 1);
            }
            let query = link.world().query(&wanted).map_err(trap)?;
            link.queries.push((key, query));
            Ok(link.queries.len() as u32)
        },
    )?;
    linker.func_wrap(
        "ae_world",
        "chunks",
        |caller: Caller<'_, ModuleHost>, query: u32, at: u32, n: u32, out: u32, cap: u32| -> wasmtime::Result<u32> {
            let host = caller.data();
            let run = || -> Result<u32> {
                let wanted = ids(&host.memory, at, n)?;
                let Some(link) = host.world.as_ref() else { return Ok(0) };
                let (_, query) = link
                    .queries
                    .get((query as usize).wrapping_sub(1))
                    .context("no such render world query")?;
                let Some(view) = link.current() else {
                    return Ok(0);
                };
                let chunks = view.chunks(*query, &wanted)?;
                let base = host.memory.data().as_ptr() as usize;
                let offset = |p: *const u8| (p as usize - base) as u32;
                let words = CHUNK_HEAD_WORDS + wanted.len();
                let mut records = Vec::with_capacity(chunks.len().min(cap as usize) * words * 4);
                for chunk in chunks.iter().take(cap as usize) {
                    records.extend_from_slice(&(chunk.rows as u32).to_le_bytes());
                    records.extend_from_slice(&offset(chunk.entities.cast()).to_le_bytes());
                    for &c in &chunk.columns {
                        records.extend_from_slice(&offset(c).to_le_bytes());
                    }
                }
                guest::write_guest(&host.memory, out, &records)?;
                Ok(chunks.len() as u32)
            };
            run().map_err(trap)
        },
    )?;
    linker.func_wrap(
        "ae_world",
        "single",
        |caller: Caller<'_, ModuleHost>, component: u64| -> u32 {
            let host = caller.data();
            let view = host.world.as_ref().and_then(|l| l.current());
            let base = host.memory.data().as_ptr() as usize;
            view.and_then(|v| v.single(ComponentId(component)))
                .map_or(0, |p| (p as usize - base) as u32)
        },
    )?;
    linker.func_wrap(
        "ae_world",
        "parents",
        |caller: Caller<'_, ModuleHost>, at: u32, n: u32, out: u32| -> wasmtime::Result<()> {
            let host = caller.data();
            let run = || -> Result<()> {
                let bytes = guest::read_guest(&host.memory, at, n as usize * 8)?;
                let ids: Vec<u64> = bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|b| u64::from_le_bytes(*b))
                    .collect();
                let mut parents = vec![0u64; ids.len()];
                if let Some(view) = host.world.as_ref().and_then(|l| l.current()) {
                    view.parents(&ids, &mut parents);
                }
                let bytes: Vec<u8> = parents.iter().flat_map(|p| p.to_le_bytes()).collect();
                guest::write_guest(&host.memory, out, &bytes)
            };
            run().map_err(trap)
        },
    )?;
    linker.func_wrap(
        "ae_world",
        "children",
        |caller: Caller<'_, ModuleHost>, entity: u64, out: u32, cap: u32| -> wasmtime::Result<u32> {
            let host = caller.data();
            let run = || -> Result<u32> {
                let mut kids = Vec::new();
                if let Some(view) = host.world.as_ref().and_then(|l| l.current()) {
                    view.children(entity, &mut kids);
                }
                let bytes: Vec<u8> = kids.iter().take(cap as usize).flat_map(|c| c.to_le_bytes()).collect();
                guest::write_guest(&host.memory, out, &bytes)?;
                Ok(kids.len() as u32)
            };
            run().map_err(trap)
        },
    )?;
    Ok(())
}

/// The model imports (`ae_model`; `ae_render_abi::module::model`).
fn link_model(linker: &mut Linker<ModuleHost>) -> Result<()> {
    fn trap(e: anyhow::Error) -> wasmtime::Error {
        wasmtime::Error::msg(format!("{e:#}"))
    }
    use abi::model;
    use ae_model::api::{self, Op};
    linker.func_wrap(
        model::IMPORT_MODULE,
        "query",
        |caller: Caller<'_, ModuleHost>, op: u32, at: u32, len: u32, out: u32, cap: u32| -> wasmtime::Result<u32> {
            let host = caller.data();
            let run = || -> Result<u32> {
                let op = match op {
                    model::INFO => Op::Info,
                    model::CLIP => Op::Clip,
                    model::CHAIN => Op::Chain,
                    model::BONE => Op::Bone,
                    model::TRACK => Op::Track,
                    _ => bail!("no model query {op}"),
                };
                let input = guest::read_guest(&host.memory, at, len as usize)?;
                let Some(m) = host
                    .world
                    .as_ref()
                    .and_then(|l| l.models.get(&api::model_id(&input).ok()?))
                else {
                    return Ok(model::MISSING);
                };
                let mut bytes = vec![0u8; cap as usize];
                let n = api::query(m, op, &input, &mut bytes)?;
                guest::write_guest(&host.memory, out, &bytes[..n])?;
                Ok(n as u32)
            };
            run().map_err(trap)
        },
    )?;
    Ok(())
}

/// The channel and content imports (`ae_render_abi::module::channel`):
///
/// | Import | What it does |
/// |---|---|
/// | `ae_channel::begin(channel: u64) -> u32` | take the render side's turn on the channel (waits for the sim's); the shared buffer's length, or `MISSING` |
/// | `ae_channel::read(out)` | the shared buffer, at `out` |
/// | `ae_channel::commit(ptr, len)` | the new shared buffer; ends the turn |
/// | `ae_channel::release()` | ends the turn, the buffer unchanged |
/// | `ae_content::read(path, len, out, cap) -> u32` | the content file's size, or `MISSING`; its bytes at `out` when they fit in `cap` |
/// | `ae_content::list(dir, len, out, cap) -> u32` | the paths of the files under a content directory, a line each, as `read` gives a file |
///
/// A turn not committed when the call returns (or traps) ends with the
/// buffer unchanged.
fn link_channels(linker: &mut Linker<ModuleHost>) -> Result<()> {
    use abi::channel::{CHANNEL_MODULE, CONTENT_MODULE, MISSING};
    fn trap(e: anyhow::Error) -> wasmtime::Error {
        wasmtime::Error::msg(format!("{e:#}"))
    }
    linker.func_wrap(
        CHANNEL_MODULE,
        "begin",
        |mut caller: Caller<'_, ModuleHost>, channel: u64| -> wasmtime::Result<u32> {
            let host = caller.data_mut();
            if host.turn.is_some() {
                return Err(trap(anyhow::anyhow!("a channel turn is already open")));
            }
            let Some(c) = host.channels.get(channel) else {
                return Ok(MISSING);
            };
            let turn = c.begin(Side::Render);
            let n = turn.shared.len() as u32;
            host.turn = Some((c, turn.shared));
            Ok(n)
        },
    )?;
    linker.func_wrap(
        CHANNEL_MODULE,
        "read",
        |caller: Caller<'_, ModuleHost>, out: u32| -> wasmtime::Result<()> {
            let host = caller.data();
            let run = || -> Result<()> {
                let (_, bytes) = host.turn.as_ref().context("no channel turn to read")?;
                guest::write_guest(&host.memory, out, bytes)
            };
            run().map_err(trap)
        },
    )?;
    linker.func_wrap(
        CHANNEL_MODULE,
        "commit",
        |mut caller: Caller<'_, ModuleHost>, ptr: u32, len: u32| -> wasmtime::Result<()> {
            let host = caller.data_mut();
            let mut run = || -> Result<()> {
                let shared = guest::read_guest(&host.memory, ptr, len as usize)?;
                let (c, _) = host.turn.take().context("no channel turn to commit")?;
                ensure!(c.commit(Side::Render, shared), "the channel turn was lost");
                Ok(())
            };
            run().map_err(trap)
        },
    )?;
    linker.func_wrap(
        CHANNEL_MODULE,
        "release",
        |mut caller: Caller<'_, ModuleHost>| -> wasmtime::Result<()> {
            end_turn_of(caller.data_mut());
            Ok(())
        },
    )?;
    linker.func_wrap(
        CONTENT_MODULE,
        "read",
        |caller: Caller<'_, ModuleHost>, path: u32, len: u32, out: u32, cap: u32| -> wasmtime::Result<u32> {
            let host = caller.data();
            let run = || -> Result<u32> {
                let path = guest::read_guest(&host.memory, path, len as usize)?;
                let path = std::str::from_utf8(&path)?;
                let Some(bytes) = host.content.as_ref().and_then(|c| (c.read)(path)) else {
                    return Ok(MISSING);
                };
                if bytes.len() <= cap as usize {
                    guest::write_guest(&host.memory, out, &bytes)?;
                }
                Ok(bytes.len() as u32)
            };
            run().map_err(trap)
        },
    )?;
    linker.func_wrap(
        CONTENT_MODULE,
        "list",
        |caller: Caller<'_, ModuleHost>, dir: u32, len: u32, out: u32, cap: u32| -> wasmtime::Result<u32> {
            let host = caller.data();
            let run = || -> Result<u32> {
                let dir = guest::read_guest(&host.memory, dir, len as usize)?;
                let dir = std::str::from_utf8(&dir)?;
                let Some(content) = &host.content else {
                    return Ok(MISSING);
                };
                let mut files = (content.list)(dir);
                // A line each: a path with a line break in it has none.
                files.retain(|f| !f.contains('\n'));
                let files = files.join("\n");
                if files.len() <= cap as usize {
                    guest::write_guest(&host.memory, out, files.as_bytes())?;
                }
                Ok(files.len() as u32)
            };
            run().map_err(trap)
        },
    )?;
    Ok(())
}

/// The sound imports (`ae_audio`; [`abi::audio`]).
fn link_audio(linker: &mut Linker<ModuleHost>) -> Result<()> {
    use abi::audio::{self as wire, AUDIO_MODULE, MAX_BATCH_BYTES, MISSING};
    fn trap(e: anyhow::Error) -> wasmtime::Error {
        wasmtime::Error::msg(format!("{e:#}"))
    }
    linker.func_wrap(
        AUDIO_MODULE,
        "sound",
        |caller: Caller<'_, ModuleHost>, path: u32, len: u32| -> wasmtime::Result<u32> {
            let host = caller.data();
            let run = || -> Result<u32> {
                let path = guest::read_guest(&host.memory, path, len as usize)?;
                let path = std::str::from_utf8(&path)?;
                Ok(host.audio.as_ref().map_or(MISSING, |a| a.sound(path)))
            };
            run().map_err(trap)
        },
    )?;
    linker.func_wrap(
        AUDIO_MODULE,
        "ready",
        |caller: Caller<'_, ModuleHost>, id: u32| -> u32 {
            caller.data().audio.as_ref().map_or(MISSING, |a| a.ready(id))
        },
    )?;
    linker.func_wrap(
        AUDIO_MODULE,
        "length",
        |caller: Caller<'_, ModuleHost>, id: u32| -> f32 { caller.data().audio.as_ref().map_or(0.0, |a| a.length(id)) },
    )?;
    linker.func_wrap(
        AUDIO_MODULE,
        "playlist",
        |caller: Caller<'_, ModuleHost>, ptr: u32, len: u32| -> wasmtime::Result<u32> {
            let host = caller.data();
            let run = || -> Result<u32> {
                ensure!(
                    len as usize <= MAX_BATCH_BYTES,
                    "a playlist of {len} bytes (at most {MAX_BATCH_BYTES})"
                );
                let bytes = guest::read_guest(&host.memory, ptr, len as usize)?;
                let list = wire::Playlist::decode(&bytes).map_err(anyhow::Error::msg)?;
                Ok(host.audio.as_ref().map_or(MISSING, |a| a.playlist(&list)))
            };
            run().map_err(trap)
        },
    )?;
    linker.func_wrap(AUDIO_MODULE, "track", |caller: Caller<'_, ModuleHost>| -> u32 {
        caller.data().audio.as_ref().map_or(MISSING, |a| a.track())
    })?;
    linker.func_wrap(
        AUDIO_MODULE,
        "tags",
        |caller: Caller<'_, ModuleHost>, track: u32, out: u32, cap: u32| -> wasmtime::Result<u32> {
            let host = caller.data();
            let Some(tags) = host.audio.as_ref().and_then(|a| a.tags(track)) else {
                return Ok(MISSING);
            };
            let text = tags.join("\n");
            if text.len() <= cap as usize {
                guest::write_guest(&host.memory, out, text.as_bytes()).map_err(trap)?;
            }
            Ok(text.len() as u32)
        },
    )?;
    linker.func_wrap(
        AUDIO_MODULE,
        "volume",
        |caller: Caller<'_, ModuleHost>, bus: u32| -> f32 {
            caller.data().audio.as_ref().map_or(1.0, |a| a.volume(bus))
        },
    )?;
    linker.func_wrap(
        AUDIO_MODULE,
        "set_volume",
        |caller: Caller<'_, ModuleHost>, bus: u32, volume: f32| {
            if let Some(a) = &caller.data().audio {
                a.set_volume(bus, volume);
            }
        },
    )?;
    linker.func_wrap(
        AUDIO_MODULE,
        "submit",
        |mut caller: Caller<'_, ModuleHost>, ptr: u32, len: u32| -> wasmtime::Result<()> {
            let host = caller.data_mut();
            let mut run = || -> Result<()> {
                ensure!(
                    len as usize <= MAX_BATCH_BYTES,
                    "{len} bytes of audio commands (at most {MAX_BATCH_BYTES})"
                );
                let bytes = guest::read_guest(&host.memory, ptr, len as usize)?;
                let batch = wire::decode(&bytes).map_err(anyhow::Error::msg)?;
                match host.audio.as_mut() {
                    Some(a) => a.submit(&batch),
                    // No sound: every Play ends at once.
                    None => {
                        for c in &batch {
                            if let wire::Command::Play(p) = c
                                && p.voice != 0
                            {
                                if host.ended.len() == MAX_ENDED {
                                    host.ended.remove(0);
                                }
                                host.ended.push(p.voice);
                            }
                        }
                    }
                }
                Ok(())
            };
            run().map_err(trap)
        },
    )?;
    linker.func_wrap(
        AUDIO_MODULE,
        "ended",
        |mut caller: Caller<'_, ModuleHost>, out: u32, cap: u32| -> wasmtime::Result<u32> {
            let host = caller.data_mut();
            let mut run = || -> Result<u32> {
                if let Some(a) = host.audio.as_mut() {
                    a.ended(&mut host.ended);
                }
                let n = host.ended.len();
                if n > 0 && n <= cap as usize {
                    let bytes: Vec<u8> = host.ended.iter().flat_map(|h| h.to_le_bytes()).collect();
                    guest::write_guest(&host.memory, out, &bytes)?;
                    host.ended.clear();
                }
                Ok(n as u32)
            };
            run().map_err(trap)
        },
    )?;
    Ok(())
}

/// End a channel turn the module left open (it trapped, or returned
/// without committing): the buffer stays as it was.
fn end_turn(store: &mut Store<ModuleHost>) {
    end_turn_of(store.data_mut());
}

fn end_turn_of(host: &mut ModuleHost) {
    if let Some((c, _)) = host.turn.take() {
        c.release(Side::Render);
    }
}

/// `error` with what the module wrote during the call (a panic's message).
fn with_output(store: &mut Store<ModuleHost>, error: anyhow::Error) -> anyhow::Error {
    let output = std::mem::take(&mut store.data_mut().output);
    let text = String::from_utf8_lossy(&output);
    match text.trim() {
        "" => error,
        said => error.context(format!("the module wrote: {said}")),
    }
}

/// The most upload bytes one frame may hand over.
pub const MAX_UPLOAD_BYTES: usize = 256 << 20;

/// A new instance of `module` over `space`'s memory, in a store of its own.
fn instantiate(
    engine: &Engine,
    module: &wasmtime::Module,
    space: &GuestSpace,
) -> Result<(Store<ModuleHost>, wasmtime::Instance)> {
    let mut linker = Linker::new(engine);
    ae_ui::module::link(&mut linker)?;
    guest::link_io(&mut linker)?;
    link_world(&mut linker)?;
    link_model(&mut linker)?;
    link_channels(&mut linker)?;
    link_audio(&mut linker)?;
    let mut store = Store::new(
        engine,
        ModuleHost {
            world: None,
            ui: UiHost::default(),
            memory: space.memory.clone(),
            heap: space.heap.clone(),
            pages: space.pages.clone(),
            output: Vec::new(),
            limits: StoreLimitsBuilder::new().instances(1).memories(1).tables(1).build(),
            channels: Channels::default(),
            turn: None,
            content: None,
            audio: None,
            ended: Vec::new(),
        },
    );
    linker.define(&store, "env", "memory", space.memory.clone())?;
    // Clocks, files and the rest of WASI trap if called.
    linker.define_unknown_imports_as_traps(module)?;
    store.limiter(|host| &mut host.limits);
    guard(&mut store);
    let instance = linker
        .instantiate(&mut store, module)
        .map_err(anyhow::Error::from)
        .context("instantiating the render module")?;
    Ok((store, instance))
}

impl SceneExports {
    fn find(instance: &wasmtime::Instance, store: &mut Store<ModuleHost>) -> Result<Self> {
        let mut get = |name: &str| {
            instance
                .get_typed_func::<(), u32>(&mut *store, name)
                .map_err(anyhow::Error::from)
                .with_context(|| format!("export `{name}`"))
        };
        let version = get(abi::EXPORT_VERSION)?;
        let declare_input = get(abi::EXPORT_DECLARE_INPUT)?;
        let declare = get(abi::EXPORT_DECLARE)?;
        let input = get(abi::EXPORT_INPUT)?;
        let frame = get(abi::EXPORT_FRAME)?;
        let mut call = |export: TypedFunc<(), u32>, what: &'static str| {
            export.call(&mut *store, ()).map_err(anyhow::Error::from).context(what)
        };
        let v = call(version, "render module version")?;
        ensure!(
            v == abi::CONTRACT_VERSION,
            "render module contract version {v}; a scene module runs version {} (rebuild the module)",
            abi::CONTRACT_VERSION
        );
        Ok(Self {
            declare_input: call(declare_input, "render module declaration input")?,
            input: call(input, "render module frame input")?,
            declare,
            frame,
        })
    }
}

impl SceneWasm {
    /// A game's client module: its scene and, if it has one, its UI.
    pub fn load(engine: &Engine, bytes: &[u8]) -> Result<Self> {
        static LAST: LastCompiled = LastCompiled::new();
        let module = crate::startup::phase("client module compiled or read from disk", || LAST.get(engine, bytes))
            .context("compiling the render module")?;
        Self::start(engine, module, true)
    }

    /// A module that is a UI and no scene, a game's menu: the same contract
    /// without the scene's exports, in a memory of its own.
    pub fn load_ui(engine: &Engine, bytes: &[u8]) -> Result<Self> {
        static LAST: LastCompiled = LastCompiled::new();
        let module = crate::startup::phase("menu module compiled or read from disk", || LAST.get(engine, bytes))
            .context("compiling the menu module")?;
        let module = Self::start(engine, module, false)?;
        ensure!(module.has_ui(), "a menu module has a UI (`ae_ui_sdk::export!`)");
        Ok(module)
    }

    fn start(engine: &Engine, module: wasmtime::Module, with_scene: bool) -> Result<Self> {
        let mut memory_type = None;
        for import in module.imports() {
            match (import.module(), import.name(), import.ty()) {
                ("env", "memory", ExternType::Memory(ty)) => memory_type = Some(ty),
                (
                    "ae_ui"
                    | "ae_world"
                    | "ae_model"
                    | "ae_channel"
                    | "ae_content"
                    | "ae_audio"
                    | "wasi_snapshot_preview1",
                    ..,
                ) => {}
                ("env", "ae_pages_alloc" | "ae_pages_free" | "ae_sbrk", ExternType::Func(_)) => {}
                (module, name, _) => bail!(
                    "client modules import only `ae_ui`, `ae_world`, `ae_model`, `ae_channel`, `ae_content`, `ae_audio`, the guest heap's and WASI's; this one imports `{module}::{name}`"
                ),
            }
        }
        let memory_type = memory_type
            .filter(MemoryType::is_shared)
            .context("the module imports no shared `env.memory` (build it for wasm32-wasip1-threads)")?;
        ensure!(
            module
                .imports()
                .any(|i| i.module() == "env" && i.name() == "ae_pages_alloc"),
            "the module does not import env.ae_pages_alloc: its heap needs ae-heap's allocator (build it against ae-render-sdk, or ae-ui-sdk with its feature `heap`)"
        );
        let initial_pages = memory_type.minimum();
        let max_pages = memory_type.maximum().unwrap_or(initial_pages).min(MAX_MEMORY_PAGES);
        let module_pages = initial_pages + LIBC_PAGES;
        ensure!(
            module_pages < max_pages,
            "the module's memory may grow to {max_pages} pages, no room past its own {module_pages} \
             (client modules link with --max-memory=4294967296: MODULE_RUSTFLAGS)"
        );
        let memory = SharedMemory::new(
            engine,
            MemoryType::shared(
                u32::try_from(module_pages).context("memory size")?,
                u32::try_from(max_pages).context("memory size")?,
            )?,
        )?;
        let space = Arc::new(GuestSpace::new(
            memory.clone(),
            guest::Layout {
                initial_pages,
                module_pages,
                max_memory_pages: max_pages,
                pool_page_bytes: POOL_PAGE_BYTES,
                heap_limit: None,
            },
        )?);
        let (mut store, instance) = instantiate(engine, &module, &space)?;
        // What a reactor's `_initialize` does (a cdylib has none): wasi-libc's
        // main-thread record first (its thread list; pthread keys walk it),
        // then the constructors.
        if let Ok(init_tp) = instance.get_typed_func::<(), ()>(&mut store, "__wasi_init_tp") {
            init_tp
                .call(&mut store, ())
                .map_err(anyhow::Error::from)
                .context("the render module's thread pointer")?;
        }
        if let Ok(ctors) = instance.get_typed_func::<(), ()>(&mut store, "__wasm_call_ctors") {
            ctors
                .call(&mut store, ())
                .map_err(anyhow::Error::from)
                .context("the render module's constructors")?;
        }
        let ui = UiExports::find(&instance, &mut store)?;
        let scene = if with_scene {
            Some(SceneExports::find(&instance, &mut store)?)
        } else {
            None
        };
        let mut m = Self {
            store,
            ui,
            memory,
            space,
            scene,
            indices: None,
            module,
            worker: None,
            loaded: Instant::now(),
        };
        if let Some((declare_input, input)) = m.scene.as_ref().map(|s| (s.declare_input, s.input)) {
            m.bytes(input, abi::FRAME_DATA_BYTES as u32)
                .context("the frame input is outside the module's memory")?;
            m.bytes(declare_input, abi::DECLARE_AREA_BYTES as u32)
                .context("the declaration input is outside the module's memory")?;
        }
        Ok(m)
    }

    /// The channels the module takes turns on (`ae_channel`), shared with
    /// the sim that sends on them.
    pub fn set_channels(&mut self, channels: Channels) {
        self.store.data_mut().channels = channels;
    }

    /// The content files the module reads (`ae_content`).
    pub fn set_content(&mut self, content: Option<Content>) {
        self.store.data_mut().content = content;
    }

    /// The sound the module plays through (`ae_audio`); `None`: none. A
    /// new sink drops the last, fading out its voices.
    pub fn set_audio(&mut self, audio: Option<Box<dyn AudioSink>>) {
        self.store.data_mut().audio = audio;
    }

    /// Fade out every voice the module started, over [`IDLE_FADE`]: its
    /// frames stopped (the window minimized), so nothing would move or end
    /// them (a loop would play on). Its music stands still and goes on
    /// with the module's next batch. The engine reports them ended, as any
    /// voice that ends, at the module's next frame.
    pub fn end_sounds(&mut self) {
        self.store.data_mut().end_sounds(IDLE_FADE);
    }

    /// The ticks the module took since its render world came (`ae_world`'s
    /// `go_on`): with the worker's work, and with its own.
    pub fn ticks_made(&self) -> [u64; 2] {
        self.store.data().world.as_ref().map_or([0; 2], |l| l.made)
    }

    /// Whether the render world holds a frame the module has not taken (a
    /// new sim tick): its next `frame` does a tick's work.
    pub fn world_pending(&self) -> bool {
        self.store
            .data()
            .world
            .as_ref()
            .and_then(|l| l.reader())
            .is_some_and(|r| r.pending())
    }

    /// The module trapped or hung: its voices fade out.
    fn failed(&mut self, error: anyhow::Error) -> anyhow::Error {
        self.store.data_mut().end_sounds(TRAP_FADE);
        with_output(&mut self.store, error)
    }

    /// The module has a UI half.
    pub fn has_ui(&self) -> bool {
        self.ui.is_some()
    }

    /// The UI's declaration (`None`: the module has no UI).
    pub fn ui_init(&mut self) -> Result<Option<ae_ui::Declaration>> {
        let Some(ui) = &self.ui else { return Ok(None) };
        guard(&mut self.store);
        let result = ui.init(&mut self.store);
        result.map(Some).map_err(|e| self.failed(e))
    }

    /// Deliver UI events; the module's commands in order (none without a
    /// UI).
    pub fn ui_update(&mut self, projector: Option<Projector>, events: &[ae_ui::Event]) -> Result<Vec<ae_ui::Command>> {
        let Some(ui) = &self.ui else { return Ok(Vec::new()) };
        guard(&mut self.store);
        let result = ui.update(&mut self.store, projector, events);
        result.map_err(|e| self.failed(e))
    }

    /// The projector `project` answers with between UI updates.
    pub fn set_projector(&mut self, projector: Option<Projector>) {
        self.store.data_mut().ui.set_projector(projector);
    }

    /// The camera `camera` answers with between UI updates.
    pub fn set_camera(&mut self, camera: Option<ae_ui::module::ViewCamera>) {
        self.store.data_mut().ui.set_camera(camera);
    }

    /// The grounder `ground` answers with between UI updates.
    pub fn set_grounder(&mut self, grounder: Option<ae_ui::module::Grounder>) {
        self.store.data_mut().ui.set_grounder(grounder);
    }

    /// The command records the module sent (`send`) since the last call.
    pub fn take_sent(&mut self) -> Vec<(u64, Vec<u8>)> {
        self.store.data_mut().ui.take_sent()
    }

    fn bytes(&mut self, ptr: u32, len: u32) -> Result<Vec<u8>> {
        guest::read_guest(&self.memory, ptr, len as usize).with_context(|| {
            format!(
                "{len} bytes at {ptr:#x} are outside the module's memory ({} bytes)",
                self.memory.data_size()
            )
        })
    }

    /// The module's memory laid out: its page pool, which the render
    /// world's columns take pages from.
    pub fn space(&self) -> &Arc<GuestSpace> {
        &self.space
    }

    /// Make a render world in the module's memory (its columns take pages
    /// from the module's pool) with `components`, which the module reads
    /// through the `ae_world` imports, and return its writer. A new world
    /// replaces the last one.
    pub fn attach_render_world(
        &mut self,
        components: &[RenderComponent],
        models: Arc<BTreeMap<u64, Arc<ae_model::Model>>>,
    ) -> Result<Writer> {
        // The last world's worker goes with it.
        self.worker = None;
        let world = Arc::new(RenderWorld::new(Box::new(self.space.pool.clone()), components)?);
        let writer = world.writer().context("a new world's writer")?;
        let reader = world.reader().context("a new world's reader")?;
        self.store.data_mut().world = Some(WorldLink {
            seat: Seat::Render(reader),
            queries: Vec::new(),
            made: [0; 2],
            models,
        });
        Ok(writer)
    }

    /// Run the module's [`EXPORT_AHEAD`] on each frame of the render world
    /// before the render thread gets it, on a thread of its own, until the
    /// next world or the module's end. False (and nothing changes) for a
    /// module without the export, or with no render world.
    pub fn start_worker(&mut self) -> Result<bool> {
        let module = self.module.clone();
        let Some(link) = self.store.data().world.as_ref() else {
            return Ok(false);
        };
        if self.worker.is_some() || module.get_export(EXPORT_AHEAD).is_none() {
            return Ok(self.worker.is_some());
        }
        let (world, models) = (link.world().clone(), link.models.clone());
        let (store, instance) = instantiate(module.engine(), &module, &self.space)?;
        let mut second = ae_wasm::Instance { store, instance };
        // A stack and thread locals of its own, from the pool the memory's
        // other users share (they go with the memory). The constructors ran
        // in the first instance: what they made is in the memory.
        let space = self.space.clone();
        second.init_worker(WORKER_STACK, |bytes| {
            space.take(bytes as u64, "the render worker's stack or TLS")
        })?;
        if module.get_export("__wasi_init_tp").is_some() {
            second.func::<(), ()>("__wasi_init_tp")?.call(&mut second.store, ())?;
        }
        let run = second.func(EXPORT_AHEAD)?;
        let ahead = world.ahead().context("the render world has a worker")?;
        second.store.data_mut().world = Some(WorldLink {
            seat: Seat::Ahead(ahead),
            queries: Vec::new(),
            made: [0; 2],
            models,
        });
        self.worker = Some(Worker::start(second.store, run)?);
        Ok(true)
    }

    /// The worker's error, if it trapped: the frames it would have worked
    /// on do not come.
    fn worker_failed(&self) -> Result<()> {
        let failed = self.worker.as_ref().and_then(|w| w.failed.lock().unwrap().clone());
        failed.map_or(Ok(()), |e| bail!("render module `{EXPORT_AHEAD}`: {e}"))
    }

    /// Bytes of pool pages the module's heap holds.
    pub fn heap_bytes(&self) -> usize {
        self.space.pages.held()
    }

    fn words(&mut self, ptr: u32, count: u32) -> Result<Vec<u32>> {
        let bytes = self.bytes(ptr, count.checked_mul(4).context("word count overflows")?)?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w))
            .collect())
    }

    fn write(&mut self, at: u32, bytes: &[u8]) -> Result<()> {
        guest::write_guest(&self.memory, at, bytes).context("a host write is outside the module's memory")
    }

    /// Declare for a target with the client's settings (`key=value` lines)
    /// and the frames in flight (each has its own `Upload` buffers); `None`
    /// if the module declines.
    pub fn declare(&mut self, target: &DeclareTarget, settings: &str, frames: u32) -> Result<Option<SceneDeclared>> {
        ensure!(
            settings.len() <= abi::MAX_SETTINGS_BYTES,
            "{} bytes of render settings (at most {})",
            settings.len(),
            abi::MAX_SETTINGS_BYTES
        );
        let mut area = vec![0u8; abi::SETTINGS_OFFSET + 4 + settings.len()];
        let mut input = target.to_abi();
        input.reserved[0] = frames;
        area[..abi::DECLARE_INPUT_BYTES].copy_from_slice(&input.to_bytes());
        area[abi::SETTINGS_OFFSET..abi::SETTINGS_OFFSET + 4].copy_from_slice(&(settings.len() as u32).to_le_bytes());
        area[abi::SETTINGS_OFFSET + 4..].copy_from_slice(settings.as_bytes());
        let scene = self.scene.as_ref().context(NO_SCENE)?;
        let (declare, at) = (scene.declare.clone(), scene.declare_input);
        self.write(at, &area)?;
        self.indices = None;
        guard(&mut self.store);
        let ptr = declare
            .call(&mut self.store, ())
            .map_err(|e| self.failed(e.into()))
            .context("render module `declare`")?;
        if ptr == 0 {
            return Ok(None);
        }
        let out = self.words(ptr, 8)?;
        let (graph, table) = (
            self.bytes(out[0], out[1]).context("graph declaration")?,
            self.bytes(out[2], out[3]).context("module table")?,
        );
        self.bytes(out[4], out[5].checked_mul(4).context("index table size")?)
            .context("index table")?;
        self.indices = Some((out[4], out[5]));
        Ok(Some(SceneDeclared {
            graph,
            table,
            index_words: out[5],
        }))
    }

    /// Write the index table of the last declaration.
    pub fn write_indices(&mut self, words: &[u32]) -> Result<()> {
        let (at, len) = self.indices.context("indices before a declaration")?;
        ensure!(
            words.len() == len as usize,
            "{} index words for a table of {len}",
            words.len()
        );
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        self.write(at, &bytes)
    }

    pub fn frame(&mut self, data: &abi::FrameData) -> Result<SceneFrame> {
        self.worker_failed()?;
        let scene = self.scene.as_ref().context(NO_SCENE)?;
        let (frame, at) = (scene.frame.clone(), scene.input);
        self.write(at, &data.to_bytes())?;
        guard(&mut self.store);
        let called = frame.call(&mut self.store, ());
        end_turn(&mut self.store);
        if let Some(r) = self.store.data().world.as_ref().and_then(|l| l.reader()) {
            r.go_on();
        }
        let ptr = called
            .map_err(|e| self.failed(e.into()))
            .context("render module `frame`")?;
        let out = self.words(ptr, 4)?;
        ensure!(
            out[1] as usize <= ae_render_abi::commands::MAX_COMMAND_WORDS,
            "{} command words",
            out[1]
        );
        ensure!(
            out[3] as usize <= ae_render_abi::commands::MAX_UPLOADS,
            "{} uploads",
            out[3]
        );
        let commands = self.words(out[0], out[1])?;
        let records = self.words(out[2], out[3] * ae_render_abi::commands::UPLOAD_WORDS as u32)?;
        let mut uploads = Vec::new();
        let mut total = 0usize;
        for u in ae_render_abi::commands::decode_uploads(&records).map_err(anyhow::Error::msg)? {
            total += u.len as usize;
            ensure!(
                total <= MAX_UPLOAD_BYTES,
                "more than {MAX_UPLOAD_BYTES} upload bytes in a frame"
            );
            let bytes = self.bytes(u.src, u.len).context("upload bytes")?;
            uploads.push((u, bytes));
        }
        Ok(SceneFrame { commands, uploads })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A module with the scene's exports over a shared memory and the guest
    /// heap's import; `declare` runs `body`.
    fn scene(imports: &str, body: &str) -> Vec<u8> {
        wat::parse_str(format!(
            r#"(module {imports}
                 (import "env" "memory" (memory 1 65536 shared))
                 (import "env" "ae_pages_alloc" (func $pages (param i32) (result i32)))
                 (global $heap (export "heap") (mut i32) (i32.const 0))
                 (func (export "ae_render_version") (result i32) i32.const {version})
                 (func (export "ae_render_declare_input") (result i32) i32.const 0)
                 (func (export "ae_render_input") (result i32) i32.const 8192)
                 (func (export "ae_render_declare") (result i32) {body} i32.const 0)
                 (func (export "ae_render_frame") (result i32) i32.const 0))"#,
            version = abi::CONTRACT_VERSION
        ))
        .unwrap()
    }

    fn target() -> DeclareTarget {
        DeclareTarget {
            width: 64,
            height: 64,
            color_format: vk::Format::R8G8B8A8_SRGB,
            flags: 0,
            encoding: OutputEncoding::Sdr,
            levels: DisplayLevels::FLAT,
            working: WorkingSpace::Bt709,
            gamut: Gamut::Bt709,
        }
    }

    /// A module compiled once is read back by the next start (another
    /// engine and cache on the same directory), and works.
    #[test]
    fn compiled_code_is_kept_on_disk() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("ae-compiled-{}", std::process::id()));
        let bytes = scene("", "");
        let start = || -> Result<(usize, usize)> {
            let cache = compiled_cache(&dir)?;
            let engine = Engine::new(&config(Some(cache.clone())))?;
            // Not `SceneWasm::load`: it keeps the last module of the process.
            let module = wasmtime::Module::new(&engine, &bytes)?;
            assert!(module.get_export("ae_render_frame").is_some());
            Ok((cache.cache_hits(), cache.cache_misses()))
        };
        let (first, second) = (start(), start());
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!((first?, second?), ((0, 1), (1, 0)), "(hits, misses) of each start");
        Ok(())
    }

    #[test]
    fn a_hung_call_is_stopped_and_the_module_has_no_ui() -> Result<()> {
        let mut m = SceneWasm::load(&engine(), &scene("", "(loop br 0)"))?;
        let log = Arc::new(std::sync::Mutex::new(SinkLog::default()));
        m.set_audio(Some(Box::new(FakeSink(log.clone()))));
        assert!(!m.has_ui());
        assert!(m.ui_init()?.is_none());
        let started = Instant::now();
        let error = m.declare(&target(), "", 2).unwrap_err();
        let waited = started.elapsed().as_secs_f32();
        assert!(
            (HANG_SECONDS as f32 - 0.5..HANG_SECONDS as f32 + 2.0).contains(&waited),
            "stopped after {waited} s: {error:#}"
        );
        assert_eq!(log.lock().unwrap().end_all, [TRAP_FADE], "its voices fade out");
        Ok(())
    }

    #[test]
    fn the_heap_takes_pool_pages_and_the_pool_grows_the_memory() -> Result<()> {
        // `declare` takes 64 MiB of pool pages and writes to their last byte.
        let take = "(global.set $heap (call $pages (i32.const 0x4000000))) \
                    (i32.store8 (i32.add (global.get $heap) (i32.const 0x3ffffff)) (i32.const 7))";
        let mut m = SceneWasm::load(&engine(), &scene("", take))?;
        let (base, size) = (m.memory.data().as_ptr(), m.memory.data_size());
        assert_eq!(m.heap_bytes(), 0);
        m.declare(&target(), "", 2)?;
        assert_eq!(m.heap_bytes(), 64 << 20, "the heap holds the pages");
        assert!(m.memory.data_size() >= size + (64 << 20), "the pool grew the memory");
        assert_eq!(m.memory.data().as_ptr(), base, "a shared memory never moves");
        Ok(())
    }

    #[test]
    fn the_module_reads_the_render_world_in_its_memory() -> Result<()> {
        // `declare` acquires R (header at 0xc000, result at 0xc100), makes
        // a query for the component at 0xc200 and lists its chunks at
        // 0xc300 (count at 0xc104).
        let imports = r#"(import "ae_world" "acquire" (func $acquire (param i32) (result i32)))
            (import "ae_world" "query" (func $query (param i32 i32) (result i32)))
            (import "ae_world" "chunks" (func $chunks (param i32 i32 i32 i32 i32) (result i32)))"#;
        let body = "(i32.store (i32.const 0xc100) (call $acquire (i32.const 0xc000))) \
                    (i64.store (i32.const 0xc200) (i64.const 0x20)) \
                    (i32.store (i32.const 0xc104) (call $chunks (call $query (i32.const 0xc200) (i32.const 1)) \
                        (i32.const 0xc200) (i32.const 1) (i32.const 0xc300) (i32.const 4)))";
        let mut m = SceneWasm::load(&engine(), &scene(imports, body))?;
        // Without a world the imports answer 0.
        m.declare(&target(), "", 2)?;
        assert_eq!(m.bytes(0xc100, 8)?, [0; 8]);

        let hp = RenderComponent {
            name: "Hp".into(),
            id: 0x20,
            size: 4,
            align: 4,
        };
        let mut writer = m.attach_render_world(&[hp], Default::default())?;
        m.declare(&target(), "", 2)?;
        assert_eq!(m.bytes(0xc100, 4)?, [0; 4], "nothing published yet");
        let mut frame = writer.begin();
        for (e, v) in [(5u64, 50u32), (6, 60)] {
            frame.push(e, &[(ComponentId(0x20), &v.to_le_bytes())])?;
        }
        frame.publish(9);
        m.declare(&target(), "", 2)?;
        let word =
            |m: &mut SceneWasm, at: u32| -> Result<u32> { Ok(u32::from_le_bytes(m.bytes(at, 4)?.try_into().unwrap())) };
        assert_eq!(word(&mut m, 0xc100)?, 1, "a frame");
        assert_eq!(
            u64::from_le_bytes(m.bytes(0xc000, 8)?.try_into().unwrap()),
            9,
            "its tick"
        );
        assert_eq!(word(&mut m, 0xc104)?, 1, "one chunk");
        let (rows, entities, column) = (word(&mut m, 0xc300)?, word(&mut m, 0xc304)?, word(&mut m, 0xc308)?);
        assert_eq!(rows, 2);
        assert!(
            entities >= m.space().pool_at && column >= m.space().pool_at,
            "in the module's pool"
        );
        assert_eq!(
            m.bytes(entities, 16)?,
            [5u64.to_le_bytes(), 6u64.to_le_bytes()].concat()
        );
        assert_eq!(m.bytes(column, 8)?, [50u32.to_le_bytes(), 60u32.to_le_bytes()].concat());
        Ok(())
    }

    /// What a fake sink was asked.
    #[derive(Default)]
    struct SinkLog {
        paths: Vec<String>,
        batches: Vec<Vec<abi::audio::Command>>,
        ended: Vec<u32>,
        end_all: Vec<f32>,
        dropped: bool,
    }

    struct FakeSink(Arc<std::sync::Mutex<SinkLog>>);

    impl AudioSink for FakeSink {
        fn sound(&self, path: &str) -> u32 {
            self.0.lock().unwrap().paths.push(path.into());
            5
        }
        fn ready(&self, _: u32) -> u32 {
            1
        }
        fn length(&self, _: u32) -> f32 {
            0.5
        }
        fn submit(&mut self, batch: &[abi::audio::Command]) {
            self.0.lock().unwrap().batches.push(batch.to_vec());
        }
        fn ended(&mut self, out: &mut Vec<u32>) {
            out.append(&mut self.0.lock().unwrap().ended);
        }
        fn end_all(&mut self, fade: f32) {
            self.0.lock().unwrap().end_all.push(fade);
        }
    }

    impl Drop for FakeSink {
        fn drop(&mut self) {
            self.0.lock().unwrap().dropped = true;
        }
    }

    /// `declare` asks for `audio/click.wav` (its id at 0xd200), submits a
    /// Play of handle 7 (flat, UI bus), probes `ended` (count at 0xd204),
    /// takes it into 0xd100 (count at 0xd208), then runs `tail`.
    fn sounding(tail: &str) -> Vec<u8> {
        let imports = r#"(import "ae_audio" "sound" (func $sound (param i32 i32) (result i32)))
            (import "ae_audio" "submit" (func $submit (param i32 i32)))
            (import "ae_audio" "ended" (func $ended (param i32 i32) (result i32)))
            (data (i32.const 0xd300) "audio/click.wav")"#;
        let play: Vec<u8> = abi::audio::encode(&[abi::audio::Command::Play(abi::audio::Play {
            voice: 7,
            sound: 5,
            bus: abi::audio::BUS_UI,
            flags: abi::audio::FLAT,
            gain: 1.0,
            pitch: 1.0,
            ..Default::default()
        })]);
        let stores: String = play
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
            .map(|(k, w)| {
                format!(
                    "(i32.store (i32.const {}) (i32.const {})) ",
                    0xd000 + 4 * k,
                    i32::from_le_bytes(*w)
                )
            })
            .collect();
        let body = format!(
            "(i32.store (i32.const 0xd200) (call $sound (i32.const 0xd300) (i32.const 15))) {stores} \
             (call $submit (i32.const 0xd000) (i32.const {len})) \
             (i32.store (i32.const 0xd204) (call $ended (i32.const 0xd100) (i32.const 0))) \
             (i32.store (i32.const 0xd208) (call $ended (i32.const 0xd100) (i32.const 4))) {tail}",
            len = play.len()
        );
        scene(imports, &body)
    }

    #[test]
    fn without_a_sink_every_play_ends_at_once() -> Result<()> {
        let mut m = SceneWasm::load(&engine(), &sounding(""))?;
        m.declare(&target(), "", 2)?;
        let word =
            |m: &mut SceneWasm, at: u32| -> Result<u32> { Ok(u32::from_le_bytes(m.bytes(at, 4)?.try_into().unwrap())) };
        assert_eq!(word(&mut m, 0xd200)?, abi::audio::MISSING, "no sound without a sink");
        assert_eq!(word(&mut m, 0xd204)?, 1, "the probe counts the Play's handle");
        assert_eq!(word(&mut m, 0xd208)?, 1);
        assert_eq!(word(&mut m, 0xd100)?, 7, "the handle ended");
        // Taken once: the next declare's probe sees only its own Play.
        m.declare(&target(), "", 2)?;
        assert_eq!(word(&mut m, 0xd204)?, 1);
        Ok(())
    }

    #[test]
    fn a_sink_gets_the_batches_and_hears_of_traps_stopped_frames_and_drops() -> Result<()> {
        let log = Arc::new(std::sync::Mutex::new(SinkLog::default()));
        log.lock().unwrap().ended.push(9);
        let mut m = SceneWasm::load(&engine(), &sounding(""))?;
        m.set_audio(Some(Box::new(FakeSink(log.clone()))));
        m.declare(&target(), "", 2)?;
        let word =
            |m: &mut SceneWasm, at: u32| -> Result<u32> { Ok(u32::from_le_bytes(m.bytes(at, 4)?.try_into().unwrap())) };
        assert_eq!(word(&mut m, 0xd200)?, 5);
        assert_eq!(
            (word(&mut m, 0xd208)?, word(&mut m, 0xd100)?),
            (1, 9),
            "the sink's ended handle"
        );
        {
            let l = log.lock().unwrap();
            assert_eq!(l.paths, ["audio/click.wav"]);
            assert!(
                matches!(l.batches[..], [ref b] if matches!(b[..], [abi::audio::Command::Play(p)] if p.voice == 7))
            );
            assert!(l.end_all.is_empty());
        }
        // The frames stopped: its voices fade out, a little slower.
        m.end_sounds();
        assert_eq!(log.lock().unwrap().end_all, [IDLE_FADE]);
        drop(m);
        assert!(log.lock().unwrap().dropped, "dropping the instance drops its sink");

        // A trap fades the instance's voices out.
        let log = Arc::new(std::sync::Mutex::new(SinkLog::default()));
        let mut m = SceneWasm::load(&engine(), &sounding("unreachable"))?;
        m.set_audio(Some(Box::new(FakeSink(log.clone()))));
        assert!(m.declare(&target(), "", 2).is_err());
        assert_eq!(log.lock().unwrap().end_all, [TRAP_FADE]);
        Ok(())
    }

    #[test]
    fn a_bad_or_oversized_batch_traps_and_reaches_no_sink() -> Result<()> {
        let imports = r#"(import "ae_audio" "submit" (func $submit (param i32 i32)))"#;
        // An unknown tag at 0xd000; a batch one byte over the limit.
        let unknown = "(i32.store (i32.const 0xd000) (i32.const 9)) (call $submit (i32.const 0xd000) (i32.const 4))";
        let over = format!(
            "(call $submit (i32.const 0xd000) (i32.const {}))",
            abi::audio::MAX_BATCH_BYTES + 1
        );
        for (body, says) in [(unknown.to_string(), "unknown audio command"), (over, "at most")] {
            let log = Arc::new(std::sync::Mutex::new(SinkLog::default()));
            let mut m = SceneWasm::load(&engine(), &scene(imports, &body))?;
            m.set_audio(Some(Box::new(FakeSink(log.clone()))));
            let error = m.declare(&target(), "", 2).unwrap_err();
            assert!(format!("{error:#}").contains(says), "{error:#}");
            let l = log.lock().unwrap();
            assert!(l.batches.is_empty(), "no batch reached the sink");
            assert_eq!(l.end_all, [TRAP_FADE]);
        }
        Ok(())
    }

    #[test]
    fn imports_outside_the_ui_are_refused() -> Result<()> {
        let foreign = scene(r#"(import "game" "cheat" (func))"#, "");
        let error = SceneWasm::load(&engine(), &foreign).err().expect("refused");
        assert!(format!("{error:#}").contains("import only `ae_ui`"), "{error:#}");
        // WASI beyond the few std calls traps when called, not at load.
        let clock = scene(
            r#"(import "wasi_snapshot_preview1" "clock_time_get" (func $clock (param i32 i64 i32) (result i32)))"#,
            "(drop (call $clock (i32.const 0) (i64.const 0) (i32.const 0)))",
        );
        let mut m = SceneWasm::load(&engine(), &clock)?;
        assert!(m.declare(&target(), "", 2).is_err(), "an unknown WASI call traps");
        let ui = scene(r#"(import "ae_ui" "view_rows" (func (result i32)))"#, "");
        assert!(SceneWasm::load(&engine(), &ui).is_ok());
        Ok(())
    }
}
