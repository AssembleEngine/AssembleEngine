//! Generates the probe's SPIR-V and MSL from each source language, and MSL for
//! the engine's real shaders through SPIRV-Cross.
//!
//!   shader-xplat-gen <repo root> <out dir>
//!
//! Needs `glslc` and `slangc` on PATH (or `GLSLC` / `SLANGC`). Writes:
//!   <out>/glsl/probe.{spv,metal}    glslc, then SPIRV-Cross
//!   <out>/slang/probe.{spv,metal}   slangc, both targets
//!   <out>/wgsl/probe.{spv,metal}    naga, both targets
//!   <out>/repo/*.metal              the engine's shaders: glslc, then SPIRV-Cross
//! Failures are reported and counted; the exit code is the number of failures.

use std::path::{Path, PathBuf};
use std::process::Command;

use spirv_cross2::compile::CompilableTarget;
use spirv_cross2::compile::msl::{ArgumentBuffersTier, BindTarget, MslVersion, ResourceBinding};
use spirv_cross2::spirv::ExecutionModel;
use spirv_cross2::targets::Msl;
use spirv_cross2::{Compiler, Module};

/// Array capacity per binding (the Vulkan descriptor count, the Metal slot range).
const N: u32 = 1024;
/// Bindings in the probe's set 0.
const BINDINGS: u32 = 8;
/// The value the host gives the specialization constant (naga bakes it in).
const K: f64 = 3.0;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let root = PathBuf::from(&args[1]);
    let out = PathBuf::from(&args[2]);
    let shaders = root.join("tools/shader-xplat/shaders");
    let mut failures = 0;
    let mut report = |what: &str, r: Result<(), String>| match r {
        Ok(()) => println!("ok    {what}"),
        Err(e) => {
            failures += 1;
            println!("FAIL  {what}: {e}");
        }
    };

    for dir in ["glsl", "slang", "wgsl", "repo"] {
        std::fs::create_dir_all(out.join(dir)).unwrap();
    }

    // GLSL: glslc, then SPIRV-Cross.
    let spv = out.join("glsl/probe.spv");
    report("glsl -> spirv (glslc)", glslc(&shaders.join("probe.comp"), &[], &spv));
    report(
        "glsl -> metal (spirv-cross)",
        read_words(&spv)
            .and_then(|w| spirv_cross_msl(&w, true))
            .and_then(|s| write(&out.join("glsl/probe.metal"), &s)),
    );

    // Slang: slangc for both targets.
    let src = shaders.join("probe.slang");
    report(
        "slang -> spirv (slangc)",
        slangc(&src, "spirv", &out.join("slang/probe.spv")),
    );
    report(
        "slang -> metal (slangc)",
        slangc(&src, "metal", &out.join("slang/probe.metal")),
    );

    // WGSL: naga for both targets.
    let (spv, msl) = naga(&shaders.join("probe.wgsl"));
    report(
        "wgsl -> spirv (naga)",
        spv.and_then(|w| write_words(&out.join("wgsl/probe.spv"), &w)),
    );
    report(
        "wgsl -> metal (naga)",
        msl.and_then(|s| write(&out.join("wgsl/probe.metal"), &s)),
    );

    // The engine's shaders: glslc, then SPIRV-Cross with the bindless slot map
    // (or without it, for the few that declare an ordinary set 0).
    let sdk = root.join("sdk/ae-render-sdk/shaders");
    for (tag, dir) in [
        ("en", "crates/ae_render/shaders"),
        ("sk", "client/skirmish/shaders"),
        ("sk", "render/skirmish/shaders"),
    ] {
        let dir = root.join(dir);
        if !dir.is_dir() {
            continue;
        }
        let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| matches!(p.extension().and_then(|e| e.to_str()), Some("vert" | "frag" | "comp")))
            .collect();
        files.sort();
        for f in files {
            let name = format!("{tag}_{}", f.file_name().unwrap().to_str().unwrap());
            let spv = out.join(format!("repo/{name}.spv"));
            let r = glslc(&f, &[&dir, &sdk], &spv)
                .and_then(|()| read_words(&spv))
                .and_then(|w| spirv_cross_msl(&w, true).or_else(|_| spirv_cross_msl(&w, false)));
            report(
                &format!("repo {name} -> metal"),
                r.and_then(|s| write(&out.join(format!("repo/{name}.metal")), &s)),
            );
        }
    }

    println!("{failures} failure(s)");
    std::process::exit(failures);
}

fn tool(var: &str, default: &str) -> String {
    std::env::var(var).unwrap_or_else(|_| default.into())
}

fn run(mut c: Command) -> Result<(), String> {
    let out = c.output().map_err(|e| format!("{:?}: {e}", c.get_program()))?;
    if out.status.success() {
        Ok(())
    } else {
        Err(format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        ))
    }
}

fn glslc(src: &Path, includes: &[&Path], out: &Path) -> Result<(), String> {
    let mut c = Command::new(tool("GLSLC", "glslc"));
    c.args(["--target-env=vulkan1.3", "-O", "-Werror"]);
    for i in includes {
        c.arg("-I").arg(i);
    }
    c.arg(src).arg("-o").arg(out);
    run(c)
}

fn slangc(src: &Path, target: &str, out: &Path) -> Result<(), String> {
    let mut c = Command::new(tool("SLANGC", "slangc"));
    c.arg(src)
        .args(["-target", target, "-entry", "main", "-stage", "compute"]);
    if target == "spirv" {
        c.args(["-profile", "spirv_1_6"]);
    }
    c.arg("-o").arg(out);
    run(c)
}

fn read_words(p: &Path) -> Result<Vec<u32>, String> {
    let bytes = std::fs::read(p).map_err(|e| e.to_string())?;
    Ok(bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

fn write(p: &Path, s: &str) -> Result<(), String> {
    std::fs::write(p, s).map_err(|e| e.to_string())
}

fn write_words(p: &Path, w: &[u32]) -> Result<(), String> {
    std::fs::write(p, w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).map_err(|e| e.to_string())
}

/// SPIR-V to MSL 3.1 for macOS. With `bindless`, set 0 is a Tier 2 argument
/// buffer in device memory at `buffer(0)`, binding `b` at slots `b * N ..`,
/// and the push constants at `buffer(1)`: the layout MoltenVK uses.
fn spirv_cross_msl(words: &[u32], bindless: bool) -> Result<String, String> {
    let e = |e: spirv_cross2::SpirvCrossError| e.to_string();
    let mut c = Compiler::<Msl>::new(Module::from_words(words)).map_err(e)?;
    let mut o = Msl::options();
    o.version = MslVersion {
        major: 3,
        minor: 1,
        patch: 0,
    };
    if bindless {
        o.argument_buffers = true;
        o.argument_buffers_tier = ArgumentBuffersTier::Tier2;
        c.set_argument_buffer_device_address_space(0, true).map_err(e)?;
        for stage in [
            ExecutionModel::Vertex,
            ExecutionModel::Fragment,
            ExecutionModel::GLCompute,
        ] {
            for b in 0..BINDINGS {
                let slot = b * N;
                let target = BindTarget {
                    buffer: slot,
                    texture: slot,
                    sampler: slot,
                    count: std::num::NonZeroU32::new(N),
                };
                c.add_resource_binding(stage, ResourceBinding::Qualified { set: 0, binding: b }, &target)
                    .map_err(e)?;
            }
            let push = BindTarget {
                buffer: 1,
                texture: 0,
                sampler: 0,
                count: None,
            };
            c.add_resource_binding(stage, ResourceBinding::PushConstantBuffer, &push)
                .map_err(e)?;
        }
    }
    let artifact = c.compile(&o).map_err(e)?;
    Ok(artifact.to_string())
}

/// WGSL through naga. Binding `b` of group 0 is an array of `N` on Vulkan and
/// `buffer(b)` on Metal; the immediates are at `buffer(BINDINGS)` and the
/// buffer sizes at `buffer(BINDINGS + 1)`. `K` is
/// resolved here, as wgpu does at pipeline creation.
fn naga(src: &Path) -> (Result<Vec<u32>, String>, Result<String, String>) {
    use naga::valid::{Capabilities, ValidationFlags, Validator};
    let prepare = || -> Result<(naga::Module, naga::valid::ModuleInfo), String> {
        let text = std::fs::read_to_string(src).map_err(|e| e.to_string())?;
        let module = naga::front::wgsl::parse_str(&text).map_err(|e| e.emit_to_string(&text))?;
        let info = Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&module)
            .map_err(|e| format!("{:?}", e.into_inner()))?;
        let mut constants = naga::back::PipelineConstants::default();
        constants.insert("K".into(), K);
        let (module, info) = naga::back::pipeline_constants::process_overrides(&module, &info, None, &constants)
            .map_err(|e| format!("{e:?}"))?;
        Ok((module.into_owned(), info.into_owned()))
    };
    let (module, info) = match prepare() {
        Ok(v) => v,
        Err(e) => return (Err(e.clone()), Err(e)),
    };

    let mut so = naga::back::spv::Options::default();
    so.lang_version = (1, 6);
    for b in 0..BINDINGS {
        so.binding_map.insert(
            naga::ResourceBinding { group: 0, binding: b },
            naga::back::spv::BindingInfo {
                descriptor_set: 0,
                binding: b,
                binding_array_size: Some(N),
            },
        );
    }
    let spv = naga::back::spv::write_vec(&module, &info, &so, None).map_err(|e| format!("{e:?}"));

    let mut mo = naga::back::msl::Options::default();
    mo.lang_version = (3, 1);
    let mut resources = naga::back::msl::EntryPointResources::default();
    for b in 0..BINDINGS {
        resources.resources.insert(
            naga::ResourceBinding { group: 0, binding: b },
            naga::back::msl::BindTarget {
                buffer: Some(b as u8),
                mutable: true,
                ..Default::default()
            },
        );
    }
    resources.immediates_buffer = Some(BINDINGS as u8);
    resources.sizes_buffer = Some(BINDINGS as u8 + 1);
    // Unchecked, as glslc's and slangc's output are: the probe stays in bounds.
    let unchecked = naga::proc::BoundsCheckPolicy::Unchecked;
    mo.bounds_check_policies = naga::proc::BoundsCheckPolicies {
        index: unchecked,
        buffer: unchecked,
        image_load: unchecked,
        binding_array: unchecked,
    };
    mo.per_entry_point_map.insert("main".into(), resources);
    let msl = naga::back::msl::write_string(&module, &info, &mo, &Default::default())
        .map(|(s, _)| s)
        .map_err(|e| format!("{e:?}"));
    (spv, msl)
}
