use std::{env, fs, path::PathBuf, process::Command};

fn main() {
    let archive = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap()).join("../../vendor/rmlui-6.3.tar.gz");
    println!("cargo:rerun-if-changed={}", archive.display());
    println!("cargo:rerun-if-changed=native");

    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let source = out.join("rmlui-6.3");
    fs::create_dir_all(&source).unwrap();
    let cmake = env::var_os("CMAKE").unwrap_or_else(|| "cmake".into());
    let status = Command::new(cmake)
        .args(["-E", "tar", "xf"])
        .arg(&archive)
        .current_dir(&source)
        .status()
        .expect("run CMake to extract vendored RmlUi");
    assert!(status.success(), "extract vendored RmlUi");

    cmake::Config::new("native")
        .define("RMLUI_SOURCE", source)
        .define("BUILD_SHARED_LIBS", "OFF")
        .define("RMLUI_FONT_ENGINE", "none")
        .build_target("rmlui_core")
        .build();
    println!("cargo:rustc-link-search=native={}/build/lib", out.display());
    println!("cargo:rustc-link-lib=static=rmlui");
    let target = env::var("CARGO_CFG_TARGET_OS").unwrap();
    let abi = env::var("CARGO_CFG_TARGET_ENV").unwrap();
    if target == "macos" {
        println!("cargo:rustc-link-lib=c++");
    } else if abi != "msvc" {
        println!("cargo:rustc-link-lib=stdc++");
    }
    if target == "windows" {
        // RmlUi's LogDefault calls MessageBoxA. user32 used to arrive through
        // winapi's build script (a wasmtime 45 dependency); name it here.
        println!("cargo:rustc-link-lib=user32");
    }
}
