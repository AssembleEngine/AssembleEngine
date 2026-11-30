//! Shader compilation for a scene module's build script (host only).
//!
//! ```ignore
//! // build.rs
//! fn main() {
//!     ae_render_sdk::build::Shaders::new("shaders")
//!         .variant("units.vert", "units_mirror.vert", "MIRROR")
//!         .compile();
//! }
//! ```
//!
//! Every `*.vert`, `*.frag` and `*.comp` under the directory compiles to
//! `$OUT_DIR/<file name>.spv` with `glslc` (`GLSLC` overrides; Vulkan 1.3,
//! `-O`, `-Werror`), and so does each variant (the source with defines,
//! under another name). The include path has the directory and the SDK's
//! `shaders` (`bindless.glsl`). Embed one with [`crate::spirv!`].

use std::path::{Path, PathBuf};
use std::process::Command;

/// The SDK's shader headers (`bindless.glsl`).
pub fn sdk_shaders() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders")
}

pub struct Shaders {
    dir: PathBuf,
    includes: Vec<PathBuf>,
    variants: Vec<(String, String, String)>,
}

impl Shaders {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self {
            dir: dir.into(),
            includes: vec![sdk_shaders()],
            variants: Vec::new(),
        }
    }

    pub fn include(mut self, dir: impl Into<PathBuf>) -> Self {
        self.includes.push(dir.into());
        self
    }

    /// Compile `source` again as `name` with `defines` (comma-separated).
    pub fn variant(mut self, source: &str, name: &str, defines: &str) -> Self {
        self.variants.push((source.into(), name.into(), defines.into()));
        self
    }

    pub fn compile(self) {
        let out = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
        let glslc = std::env::var("GLSLC").unwrap_or_else(|_| "glslc".into());
        println!("cargo:rerun-if-env-changed=GLSLC");
        println!("cargo:rerun-if-changed={}", self.dir.display());
        for dir in &self.includes {
            println!("cargo:rerun-if-changed={}", dir.display());
        }
        let mut jobs: Vec<(String, PathBuf, String)> = std::fs::read_dir(&self.dir)
            .unwrap_or_else(|e| panic!("{}: {e}", self.dir.display()))
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| matches!(p.extension().and_then(|e| e.to_str()), Some("vert" | "frag" | "comp")))
            .map(|p| (p.file_name().unwrap().to_string_lossy().into_owned(), p, String::new()))
            .collect();
        for (source, name, defines) in &self.variants {
            jobs.push((name.clone(), self.dir.join(source), defines.clone()));
        }
        jobs.sort();
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        let jobs = std::sync::Mutex::new(jobs);
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| {
                    loop {
                        let Some((name, path, defines)) = jobs.lock().unwrap().pop() else {
                            return;
                        };
                        let mut c = Command::new(&glslc);
                        c.args(["--target-env=vulkan1.3", "-O", "-Werror"]);
                        c.arg("-I").arg(&self.dir);
                        for dir in &self.includes {
                            c.arg("-I").arg(dir);
                        }
                        c.args(defines.split(',').filter(|d| !d.is_empty()).map(|d| format!("-D{d}")));
                        let target = out.join(format!("{name}.spv"));
                        let output = c
                            .arg(&path)
                            .arg("-o")
                            .arg(&target)
                            .output()
                            .unwrap_or_else(|e| panic!("running {glslc} (install glslc or set GLSLC): {e}"));
                        assert!(
                            output.status.success(),
                            "glslc failed for {name}:\n{}",
                            String::from_utf8_lossy(&output.stderr)
                        );
                    }
                });
            }
        });
    }
}
