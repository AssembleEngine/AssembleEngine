# Building, checks, CI and releases

What a build needs, the checks a change has to pass, and how a release is made.

## Requirements

- The `ae_ecs` submodule (`AssembleEngine/ae_ecs`): clone with `--recursive`, or run
  `git submodule update --init` in an existing clone.
- Rust 1.98.1, pinned by `rust-toolchain.toml` (rustup installs the channel, `rustfmt`, `clippy` and
  the wasm target on first use: `wasm32-wasip1-threads`, for sim guests and client modules).
- Renderer builds need CMake 3.16+ and a C++17 compiler for RmlUi.
- `glslc` (shaderc) to build `ae_render`; SDL3 and a Vulkan 1.3 driver to run `ae-client` and the GPU
  tests, which also need `VK_LAYER_KHRONOS_validation`. The SPIR-V gate pins the compiler it was
  recorded with (2026.4 here); another supported glslc builds, but its binary hashes are compared
  advisorily unless `AE_STRICT_SPIRV=1`. `cargo build` and
  `cargo run` build Skirmish's modules into `target/` along with `ae-client` and `ae-headless`
  (their build scripts do, `ae_modules::build_with_program`, with the wasm target above), and again
  when a source of the game changed. The programs only read them, and a missing one is an error that
  says how to build it. Cargo hides what a build script prints: a build that waits for the game shows
  `ae-client(build)` in its progress line. Clippy and rust-analyzer's build scripts leave the game
  alone; so does `AE_BUILD_GAME=0`, which suits an editor that runs `cargo check` on every save
  (`"rust-analyzer.cargo.extraEnv": {"AE_BUILD_GAME": "0"}`). `cargo game` (`ae-tool build`) builds the
  modules and no program. `ae-client --units 0` runs without the sim.
  After a `cargo build` of the whole workspace, name a program with `--bin ae-client` and not
  `-p ae-client`: with `-p` cargo picks the dependencies' features for that package alone and compiles
  most of them a second time, once.
  It prints each startup phase as a `[startup]` line on stderr. It keeps its Vulkan pipelines in
  `~/.cache/assemble-engine/pipelines/` (`$XDG_CACHE_HOME` if set; at most 64 MB, the least
  recently used files go first): the first start compiles them (about 10 s for Skirmish on an
  RTX 3060 Ti), later ones read them. The client module's compiled code is kept the same way in
  `~/.cache/assemble-engine/wasm/` (at most about 128 MB): the first start after a rebuild of the
  client or a change to the module compiles it. Deleting either directory is always safe.
- Optional: `wasmtime` CLI to run the nav golden test as WASM; the Tracy profiler GUI for `--features tracy`.

## Formatting, lints and the commit hook

One format, `rustfmt` at `max_width = 120` (`rustfmt.toml`), on the toolchain `rust-toolchain.toml`
pins, so the output does not drift between releases. `tools/fmt.sh` formats the whole tree —
the workspace and the guest crates, which have their own manifests and are not workspace members —
and `tools/fmt.sh --check` is its read-only form. `cargo fmt --all` alone is not the command here:
it follows the `ae_ecs` path dependency into `ae_ecs/`, which is formatted in its own repository.

Lints are `cargo clippy --workspace --all-targets -- -D warnings`, clippy's defaults only. A fix
must not change bits: where a suggestion would move float results (`approx_constant`,
`suboptimal_flops` and friends), the code keeps its value and carries a scoped `#[allow(...)]` with
the reason. Sim code also lints the float rules: a `clippy.toml` in each sim crate, `sdk/ae-sdk`
and `games/` bans std's float functions (use `ae_math`). The guests, the client
modules and the spikes' guests are not workspace members: `tools/clippy-guests.sh` lints each for the
wasm target with clippy's defaults, and any warning fails, one in `ae-sdk` as built with that
guest's features too. The defaults include the float rules and `let_underscore_future` (`let _ =
u.sleep(500);` in a unit script waits for nothing). A client
module is linted for the host too, with its tests. `ae-tool
check-math` reads the compiled native sim (`ae-headless` and the sim crates' object code) for calls
to the platform's libm transcendentals. CI runs both; the pre-commit hook does not.

The hook is tracked (`.githooks/pre-commit`) and installed once per clone:

```sh
./target/release/ae-tool hooks install   # or: git config core.hooksPath .githooks
tools/fmt.sh                             # format, then commit
```

It refuses a commit whose staged `.rs` files the formatter rejects, and one where
`cargo clippy --workspace --all-targets -- -D warnings` fails once any `.rs`, `Cargo.toml`,
`Cargo.lock`, `build.rs` or `.cargo/` file is staged; a docs-only commit returns at once. Measured
warm on one machine: 5 ms for a docs-only commit, 1.6 s for the formatter check, and clippy's own
run for a code commit, about 2 s when nothing changed since the last clippy run and 15 s after code
changes (`docs/PLAN.md` § M17 progress). It is a local guard, not a security boundary:
`git commit --no-verify` skips it, and such a commit must be re-run through the hook before it is
shared. It reads the working tree, not the index, so with a partially staged file, stage everything
first.

## CI

`.github/workflows/ci.yml` runs on pushes to `master`, on pull requests and on manual dispatch, with
stale runs cancelled:

- `Format`: `tools/fmt.sh --check`, the check the hook runs.
- `Clippy`: `cargo clippy --locked --workspace --all-targets -- -D warnings`.
- `Test`: `cargo test --locked --workspace` on `ubuntu-26.04` (x86-64), `ubuntu-26.04-arm` and
  `windows-latest` (x86-64), with `fail-fast: false`, so the pinned digests and the nav goldens are
  compared across platforms. The `#[ignore]`d GPU tests are skipped: no hosted runner has a Vulkan
  device. The `#[ignore]`d model conversion tests run as a step of their own
  (`cargo test --locked -p ae_gltf --test content -- --ignored`).

`.github/workflows/ci-macos.yml` runs the same test job on `macos-latest` (aarch64), on the same
events. It is a workflow of its own because a release needs CI to pass, and GitHub often has no macOS
machine free: the job is then cancelled after 15 minutes. Its result blocks nothing, and no release
archive is for macOS.

The Linux jobs install `glslc`, `libfontconfig1-dev` and `libsdl3-dev` from apt (26.04 is the first
Ubuntu that packages SDL3); macOS uses `brew install sdl3 shaderc`; Windows takes `glslc` from the
Vulkan SDK and SDL3 from the official MSVC zip, wired in through `LIB` and `PATH`. Each test job also
builds `client/*` once before the tests, so a module that no longer compiles fails as its own step
rather than inside a test.

With a warm cache the jobs take about 5 minutes on Linux (5m14s x86-64, 4m43s aarch64), 8m49s on
Windows and 5m25s on macOS; the installs are about 15 s of the Linux jobs, the rest is the build.
`cargo test` then compiles 32 crates and reaches its first test binary in 136 s. Caches are per job
and platform, ~560-590 MB each; a *hit* that restores under ~100 MB is a dead entry, left by a job
that failed before it built anything — delete that key (`docs/PLAN.md` § TODO).
The SPIR-V hash gate stays advisory there, because the runners' `glslc` is not the pinned 2026.4.

Not built yet: a GPU runner (`ae_render --test gpu`, `--test skirmish` and `--test scene`, each
`-- --ignored --test-threads=1`), clippy on the wasm guest crates, `ae-headless` digest and
`--replay --verify` jobs of their own, and a nightly wall-time bench on one machine
(`docs/PLAN.md` § TODO).

## Releases

`.github/workflows/release.yml` builds an archive for Linux x86-64, Linux arm64 and Windows x86-64
(`ae-client`, `ae-headless`, `ae-relay`, `ae-tool`, `skirmish.aegame`, `mesas.aemap`, `straits.aemap`, `packages/`, start
scripts, the licence and the third-party notices), and one SDK archive (the `sdk/` crates with Skirmish's source).

- **To release:** set `version` in `Cargo.toml` (then refresh the guests' `Cargo.lock` files), wait
  for CI on `master`, and push the tag `vVERSION`. The workflow refuses a tag that is not the
  version or a commit CI has not passed, and publishes a GitHub prerelease with
  `tools/release/NOTES.md` as its text.
- **To try one:** run the workflow by hand, or open a pull request that changes it or
  `tools/release/`. It does everything but publish; the archives are the run's `release` artifact.

The game file is packed once and shared by every platform. `ae-tool pack` writes the engine's version
into it, and the client and `ae-headless` refuse a file made for another version. The programs link
SDL3 in (`--features ae-client/bundled-sdl`; other builds use the system's). Before it publishes, the
workflow checks that the programs need nothing a player's system lacks, that the packed game plays to
one checksum on every platform, and that the SDK archive builds Skirmish outside the checkout. No
runner has a Vulkan device, so it does not open the window.

`tools/release/release.py` writes and checks the archives, and runs locally too. `ae-tool` and
`ae-client` build games from the source tree around the current directory (this checkout, or the
unpacked SDK), else from the checkout they were built in.
