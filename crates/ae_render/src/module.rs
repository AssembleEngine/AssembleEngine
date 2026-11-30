//! Render modules on the host: loading one with wasmtime, calling its
//! `declare` and `frame` exports (contract in [`ae_render_abi::module`]),
//! and building the in-repo modules (`render/<name>`).
//!
//! A render module is trusted (like the sim module) but gets its own store
//! and memory and no imports: everything it hands back is copied out of its
//! memory with bounds checks, and the graph and program table are
//! validated before use (`ae_framegraph::descriptor::decode`,
//! `scene::replay`). A trap is an error the caller can survive: the scene
//! keeps its last good graph.

use crate::colorspace::{Gamut, WorkingSpace};
use crate::encode::{DisplayLevels, OutputEncoding};
use ae_render_abi::module::{self as abi, DeclareInput};
use anyhow::{Context as _, Result, bail, ensure};
use ash::vk;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;
use wasmtime::{Engine, Instance, Memory, Module, Store, TypedFunc};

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

/// The wasmtime engine for render modules (default config: Cranelift,
/// private memories).
pub fn engine() -> Engine {
    Engine::default()
}

pub const MODULE_TARGET: &str = "wasm32-unknown-unknown";

/// The flags every render module, and the client's UI modules, are built
/// with (`CARGO_ENCODED_RUSTFLAGS`; the caller's own flags are not passed
/// on): 128-bit WASM SIMD.
pub const MODULE_RUSTFLAGS: &str = "-Ctarget-feature=+simd128";

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The source directory of an in-repo module (`render/<name>`).
pub fn module_dir(name: &str) -> PathBuf {
    repo_root().join("render").join(name)
}

/// `cargo build --release` the in-repo module `render/<name>` (crate
/// `ae_render_<name>`) for [`MODULE_TARGET`] and return its bytes, or read
/// `name` as a file when it ends in `.wasm`. Build output goes to
/// `target/render-modules`.
pub fn build(name: &str) -> Result<Vec<u8>> {
    if name.ends_with(".wasm") {
        return std::fs::read(name).with_context(|| format!("read {name}"));
    }
    build_crate(&module_dir(name), &format!("ae_render_{name}"))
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
    let target_dir = repo_root().join("target/render-modules");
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

/// What a version-5 module's `declare` returned.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SceneDeclared {
    pub graph: Vec<u8>,
    pub table: Vec<u8>,
    /// The index table's length in words (the host writes it after a bake).
    pub index_words: u32,
}

/// What a version-5 module's `frame` returned.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SceneFrame {
    pub commands: Vec<u32>,
    /// Each upload and its bytes, copied out of the module's memory.
    pub uploads: Vec<(ae_render_abi::commands::Upload, Vec<u8>)>,
}

/// A loaded version-5 render module: a game's scene renderer
/// ([`ae_render_abi::module::CONTRACT_VERSION`]).
pub struct SceneWasm {
    store: Store<()>,
    memory: Memory,
    declare: TypedFunc<(), u32>,
    frame: TypedFunc<(), u32>,
    declare_input: u32,
    input: u32,
    indices: Option<(u32, u32)>,
    pub loaded: Instant,
}

/// The most upload bytes one frame may hand over.
pub const MAX_UPLOAD_BYTES: usize = 256 << 20;

impl SceneWasm {
    pub fn load(engine: &Engine, bytes: &[u8]) -> Result<Self> {
        let module = Module::new(engine, bytes)
            .map_err(anyhow::Error::from)
            .context("compiling the render module")?;
        if let Some(import) = module.imports().next() {
            bail!(
                "render modules import nothing; this one imports `{}::{}`",
                import.module(),
                import.name()
            );
        }
        let mut store = Store::new(engine, ());
        let instance = Instance::new(&mut store, &module, &[])
            .map_err(anyhow::Error::from)
            .context("instantiating the render module")?;
        let memory = instance
            .get_memory(&mut store, "memory")
            .context("the render module exports no `memory`")?;
        let mut get = |name: &str| {
            instance
                .get_typed_func::<(), u32>(&mut store, name)
                .map_err(anyhow::Error::from)
                .with_context(|| format!("export `{name}`"))
        };
        let version = get(abi::EXPORT_VERSION)?;
        let declare_input = get(abi::EXPORT_DECLARE_INPUT)?;
        let declare = get(abi::EXPORT_DECLARE)?;
        let input = get(abi::EXPORT_INPUT)?;
        let frame = get(abi::EXPORT_FRAME)?;
        let v = version
            .call(&mut store, ())
            .map_err(anyhow::Error::from)
            .context("render module version")?;
        ensure!(
            v == abi::CONTRACT_VERSION,
            "render module contract version {v}; a scene module runs version {} (rebuild the module)",
            abi::CONTRACT_VERSION
        );
        let declare_input = declare_input
            .call(&mut store, ())
            .map_err(anyhow::Error::from)
            .context("render module declaration input")?;
        let input = input
            .call(&mut store, ())
            .map_err(anyhow::Error::from)
            .context("render module frame input")?;
        let mut m = Self {
            store,
            memory,
            declare,
            frame,
            declare_input,
            input,
            indices: None,
            loaded: Instant::now(),
        };
        m.bytes(input, abi::FRAME_DATA_BYTES as u32)
            .context("the frame input is outside the module's memory")?;
        m.bytes(declare_input, abi::DECLARE_AREA_BYTES as u32)
            .context("the declaration input is outside the module's memory")?;
        Ok(m)
    }

    fn bytes(&mut self, ptr: u32, len: u32) -> Result<Vec<u8>> {
        let data = self.memory.data(&self.store);
        data.get(ptr as usize..ptr as usize + len as usize)
            .map(<[u8]>::to_vec)
            .with_context(|| {
                format!(
                    "{len} bytes at {ptr:#x} are outside the module's memory ({} bytes)",
                    data.len()
                )
            })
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
        let at = at as usize;
        self.memory
            .data_mut(&mut self.store)
            .get_mut(at..at + bytes.len())
            .context("a host write is outside the module's memory")?
            .copy_from_slice(bytes);
        Ok(())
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
        self.write(self.declare_input, &area)?;
        self.indices = None;
        let ptr = self
            .declare
            .call(&mut self.store, ())
            .map_err(anyhow::Error::from)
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
        self.write(self.input, &data.to_bytes())?;
        let ptr = self
            .frame
            .call(&mut self.store, ())
            .map_err(anyhow::Error::from)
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
