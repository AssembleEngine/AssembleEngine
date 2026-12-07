//! Compiles `shaders/*.{vert,frag,comp}` (and the tests' `tests/shaders`) to SPIR-V with `glslc` (Vulkan 1.3
//! target; `GLSLC` overrides the program). Lifted from ecs_sim, where it ran
//! only with the `gpu` feature; here the whole crate is the GPU side.
//!
//! The binaries' hashes and the compiling toolchain's identity are written
//! to `$OUT_DIR/spirv_hashes.txt` for the M16.1 SPIR-V gate
//! (`tests/spirv.rs`): an edit to a shader that changes its binary shows up
//! as a pinned-hash change on the pinned compiler, while a different
//! supported compiler makes the hashes advisory unless the gate is strict.

use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=shaders");
    // The global set's shader side is the SDK's (`bindless.glsl`), shared
    // with every scene module.
    println!("cargo:rerun-if-changed=../../sdk/ae-render-sdk/shaders");
    // The compiler is an input too: a different `GLSLC` must recompile and
    // restamp the list, not reuse a warm build's.
    println!("cargo:rerun-if-env-changed=GLSLC");
    let out = std::env::var("OUT_DIR").expect("OUT_DIR");
    placeholder(&out);
    let glslc = std::env::var("GLSLC").unwrap_or_else(|_| "glslc".into());
    // The tests' own shaders (the frame graph demo, the bindless probes)
    // are compiled beside the engine's.
    println!("cargo:rerun-if-changed=tests/shaders");
    let mut entries: Vec<_> = ["shaders", "tests/shaders"]
        .into_iter()
        .flat_map(|dir| std::fs::read_dir(dir).unwrap_or_else(|e| panic!("{dir}/: {e}")))
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| {
            matches!(
                path.extension().and_then(|ext| ext.to_str()),
                Some("vert" | "frag" | "comp")
            )
        })
        .collect();
    entries.sort();
    // The pinned list's header: the gate's rules, the compiler that made
    // these binaries, and its identity (all of `glslc --version`, trimmed,
    // so a shaderc/glslang/SPIRV-Tools change is a different identity).
    let mut hashes = String::new();
    hashes.push_str(
        "# M16.1's shader-binary gate (tests/spirv.rs). On the pinned\n\
         # toolchain a hash difference is shader drift and fails. On a\n\
         # different compiler it is advisory unless AE_STRICT_SPIRV=1, which\n\
         # requires the pinned toolchain. AE_UPDATE_SPIRV=1 regenerates this\n\
         # file with the compiler that ran.\n",
    );
    let version = Command::new(&glslc).arg("--version").output();
    let text = version
        .as_ref()
        .ok()
        .filter(|out| out.status.success())
        .and_then(|out| String::from_utf8(out.stdout.clone()).ok())
        .map(|text| {
            text.lines()
                .map(str::trim)
                .filter(|line| !line.is_empty())
                .collect::<Vec<_>>()
                .join("\n")
        })
        .filter(|text| !text.is_empty());
    let compiler = text
        .as_deref()
        .and_then(|text| text.lines().next())
        .unwrap_or(&glslc)
        .to_string();
    let identity = text.as_deref().unwrap_or(&glslc);
    let shown = identity.replace('\n', " | ");
    writeln!(hashes, "# compiler: {compiler}").unwrap();
    writeln!(hashes, "# compiler-id: {:016x}", fnv(identity.as_bytes())).unwrap();
    writeln!(hashes, "# compiler-version: {shown}").unwrap();
    let mut shaders: Vec<_> = entries
        .into_iter()
        .map(|path| (path.file_name().unwrap().to_string_lossy().into_owned(), path))
        .collect();
    shaders.sort_by(|a, b| a.0.cmp(&b.0));
    for (name, path) in shaders {
        println!("cargo:rerun-if-changed={}", path.display());
        let target = Path::new(&out).join(format!("{name}.spv"));
        let mut command = Command::new(&glslc);
        command.args([
            "--target-env=vulkan1.3",
            "-O",
            "-Werror",
            "-I",
            "shaders",
            "-I",
            "../../sdk/ae-render-sdk/shaders",
        ]);
        let status = command
            .arg(&path)
            .arg("-o")
            .arg(&target)
            .status()
            .unwrap_or_else(|err| panic!("running {glslc} (install glslc or set GLSLC): {err}"));
        assert!(status.success(), "glslc failed for {}", path.display());
        let bytes = std::fs::read(&target).expect("the compiled SPIR-V");
        writeln!(hashes, "{name} {:016x}", fnv(&bytes)).unwrap();
    }
    std::fs::write(Path::new(&out).join("spirv_hashes.txt"), hashes).expect("writing the SPIR-V hash list");
}

/// The units' placeholder model (`crate::models::placeholder`): the glTF
/// converted to an engine model, its footprint radius 1 (a unit's radius
/// reaches the tails' width, as the dart's did).
fn placeholder(out: &str) {
    let source = "../../assets/models/placeholder/dart.glb";
    println!("cargo:rerun-if-changed={source}");
    let mut converted = ae_gltf::convert_file(Path::new(source)).expect("converting the placeholder model");
    assert!(
        converted.warnings.is_empty(),
        "the placeholder model: {:?}",
        converted.warnings
    );
    converted.model.footprint = Some(1.0);
    std::fs::write(Path::new(out).join("placeholder.aemodel"), converted.model.to_bytes())
        .expect("writing the placeholder model");
}

/// FNV-1a, as the tests' frame hash uses it.
fn fnv(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in bytes {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    hash
}
