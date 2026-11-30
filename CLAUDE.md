# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Reading rules

- Never read `~/ecs_sim/src/engine/engine.rs` whole.
  Search it (grep), or read only the lines you need
  with an offset and limit. This applies to subagents
  too: pass this rule along in their prompts.
- `docs/PLAN.md` is about 3,500 lines (roadmap, per-milestone "Mx progress" sections, TODO).
  Grep for headings and read the slice you need.

## What this is

AssembleEngine is an RTS-first engine. It has three parts:

- a deterministic lockstep sim on an ECS (flecs, vendored),
- game logic in WASM modules that run on many workers over one shared memory,
- a Vulkan 1.3 frame-graph renderer; the game's WASM client module (`client/skirmish`: its HUD
  and its scene, one instance on the render thread) draws the scene and fills the HUD, and the
  engine keeps the tail (RmlUi, encode, present), the loaders and the map's CPU work
  (`docs/GAME_RENDERING.md`).

Where to look:

- `README.md` has the status of each milestone, the crate table and the full command list.
- `docs/architecture.md` draws the structure level by level. Its "Reading the code" table maps a
  kind of change to the files where it starts.
- `docs/PLAN.md` holds the design and the progress notes.
- `~/ecs_sim`, pathsim and map-rendering are the prototypes much of the code was lifted from
  (`PLAN.md` § Workspace has the lift map).

## Build and test

Requirements:

- Rust 1.98.1, pinned by `rust-toolchain.toml` with `rustfmt`, `clippy` and both wasm targets
  (`wasm32-wasip1-threads` for sim guests, `wasm32-unknown-unknown` for client modules).
- A C compiler, for flecs.
- `glslc`, to build `ae_render`. Its `build.rs` compiles the shaders.
- To run the client or the GPU tests: SDL3, a Vulkan 1.3 driver and `VK_LAYER_KHRONOS_validation`.

```sh
cargo test --workspace                                   # everything; builds test guests on the fly
tools/fmt.sh                                             # format the workspace and the guests
tools/fmt.sh --check                                     # the same, read-only (the hook runs this)
cargo clippy --workspace --all-targets -- -D warnings    # the lint gate
ae-tool hooks install                                    # once per clone: git config core.hooksPath .githooks
cargo test -p ae_sim --test sandbox                      # one integration test file
cargo test -p ae_sim --test sandbox -- some_test_name    # one test
cargo test -p ae_render --test gpu -- --ignored --test-threads=1   # engine GPU tests (see below)
cargo test -p ae_render --test skirmish -- --ignored --test-threads=1   # scene GPU tests on the module
AE_UPDATE_GOLDEN=1 cargo test -p ae_render --test golden # regenerate the module's .dot goldens
cargo test --release --manifest-path client/skirmish/Cargo.toml --target-dir target/client-modules-host   # the module's host tests (decal list vs a full rebuild, light store)
cargo run --release -p ae-client                         # window: Skirmish
cargo build --release -p ae-headless && ./target/release/ae-headless --game skirmish --content games/skirmish/content --nav land --map-cells 256 --units 0 --param-hi 1280008 --ticks 600 --workers 1,4 --digest   # 5,000 foxes a side
```

- **Test runs are slow; run them sparingly.** While working, run only the affected tests, filtered
  by name. Run the full suites (workspace, GPU, client, captures) at most once per change, after
  review fixes are in. After a failure or a small later fix, rerun only the failed or affected
  tests, and say which results predate the edit. This applies to subagents too.
- The dev profile is `opt-level = 1`. Determinism and nav tests that the README runs with `--release`
  are much slower without it.
- **GPU tests** are `#[ignore]`d. Without `--ignored` they are skipped. Without
  `--test-threads=1` many of them fail spuriously. Set `AE_TEST_CAPTURE_DIR=<dir>` to save their
  frames as PPM. The validation layer must report zero messages.
- **One game.** `games/skirmish` is the game. The others are in `archive/`, which is not built or
  formatted. `games/sandbox`, `alloc` and `coro` are the sim's test guests.
- **Guests are not workspace members.** `games/*`, `client/skirmish`, `crates/ae_render/tests/scene_module`,
  the spike guests and `crates/ae_sim/tests/guest` each have their own manifest. Tools and tests
  build sim guests through `ae_sim::build::game(name)` / `build_guest` (output in
  `target/game-guests`, `RUSTFLAGS` cleared for that build) and client modules (a game's HUD and
  scene, one WASM) through `ae_render::module::build` (output in `target/client-modules`). `--game X` means `games/X`
  (crate `ae_game_X`), or a path ending in `.wasm`.
- **Benchmarks:**
  - **Every performance measurement or benchmark MUST have the user's explicit consent first.** The
    user may be running something else in parallel, which makes timings inconclusive. Ask them to
    stop other work and commit the machine to the benchmark. Without that, postpone all
    measurements to the last stage of the task. This applies to subagents too: pass it along in
    their prompts.
  - `ae-tool bench …` writes records under `bench/results/<label>/`. The client's GPU scenes
    (`ae-client --bench`) take their units from Skirmish (`live-fox` is a battle).
  - Only `bench/results/baseline/` is committed.
  - A bench run never compares runs. Judge regressions with
    `ae-tool bench-diff <base> <head>`, which exits 1 on a regression.
  - Set `AE_BENCH_MACHINE` so wall times are compared only within one machine.
- The pinned toolchain (`rust-toolchain.toml`, channel 1.98.1) formats and lints: `tools/fmt.sh`
  (`--check` is the read-only form; `cargo fmt --all` would follow the flecs path dependency into
  `vendor/`, which stays unformatted) and `cargo clippy --workspace --all-targets -- -D warnings`.
  A clippy fix must not change bits; a float suggestion that would gets a scoped `#[allow]` with the
  reason. The pre-commit hook (`.githooks/pre-commit`, installed with `ae-tool hooks install` or
  `git config core.hooksPath .githooks`) gates both: 5 ms for a docs-only commit, and clippy on a
  code commit (about 15 s after edits, 2 s when nothing changed). `git commit --no-verify` skips
  it; such a commit must be re-run through the hook before it is shared.

## Architecture rules that constrain changes

- **The only reasons to put something in the engine** (`docs/PLAN.md` § What belongs in the
  engine):
  - it is heavy CPU work, such as CPU-side terrain manipulation, collision queries or pathfinding
    (native Rust is about 2x faster than WASM);
  - it is omnipresent and universally useful, such as the glTF and texture loaders, fonts and the UI
    renderer.

  Everything else is game code. Lights and particles are game code although universally useful: they
  have no heavy CPU work, and a game needs its own pipeline and full control over them. The whole
  scene's rendering is the game's (`client/skirmish`); do not add scene passes, pipelines or
  shaders to `crates/ae_render` (`docs/GAME_RENDERING.md` § The boundary).
- **Only the sim's columns are authoritative.** Views, render state, UI and bots are derived from
  them and may be stale or filtered. Nothing on the render or client side may feed back into the sim
  except through `TickBundle` commands. Player state such as the selection is the client module's
  and never reaches the sim (with lockstep, each player's differs): orders carry their unit ids.
- **Determinism is the core invariant.**
  - A digest must be identical at any worker count and in dev and release builds.
  - Row ranges are fixed and do not depend on the worker count.
  - Commands and events merge in key order `{system, range, seq}`. A duplicate key is a hard error.
  - Systems get no clock, random or thread-count input.
  - f32 follows strict rules: no FMA, transcendentals via `libm`, NaN canonicalised. These rules
    are the sim's only: client modules (HUD and scene) may use any optimisation (SIMD, LTO; see
    `ae_render::module::MODULE_RUSTFLAGS`).
  - flecs is built with `force_build_release` in every profile, because a debug flecs shifts entity
    ids and therefore digests.
  - Tests pin digests, such as `ae_sim --test sandbox`, and the `ae_nav` golden and reference tests
    are bit-equal to pathsim. Treat a changed digest as a bug unless the change is meant to alter
    sim behaviour.
- **The schema drives everything.** A guest declares its components, events, systems and
  `schedule!` with `ae-sdk` macros into a schema section of the module. From that section the engine
  derives:
  - the schedule layers, from each system's declared reads and writes (emitting a stream counts as
    a write),
  - the digest layout and saves,
  - catalogue validation,
  - view classes (`#[field(view = ...)]`).

  The engine hard-codes no component names.
- **Native services are host systems.** `host(nav)`, `host(spatial)`, `host(nav_spawn)` and
  `catalog_spawn` live in `ae_services`. They sit in the same schedule and follow the same
  read/write rules as WASM systems, and they plug in through `ae_sim::host::HostPlugin`.
- **Dependency rules.**
  - `ae_sim` must not depend on `ae_services`.
  - `ae_render` must not depend on `ae_sim` or `ae_view`. `ae-client` wires them together, so the
    renderer runs with no sim (`--units 0`, GPU tests).
- **Guests never see flecs.** They talk to the engine over `ae_abi` (sim), `ae_render_abi` (a
  client module's scene half) and `ae-ui-sdk` (its HUD half). They build for WASM.
- **flecs edits go through patches.** Never edit `vendor/flecs-upstream/`. Changes to flecs are
  unified diffs in `vendor/patches/`, applied into `vendor/flecs_ecs_sys/src/` (see
  `vendor/README.md`). The column-allocator patch is why component columns live in guest memory.
- **Threads.** The sim runs at a fixed 30 Hz on its own thread. The render thread runs free and
  interpolates between the last two end-of-tick captures. Nothing in the render path may stall a
  tick. Terrain edits reach the renderer through the ground feed.

## Conventions

- **Commit subjects** take the form `area: lowercase summary`, for example `render:`, `client:`,
  `docs:` or `client, tool:`. A code commit is usually followed by its own `docs:` commit, which
  updates `docs/PLAN.md` (progress, TODO) and the README or architecture doc where they describe
  the change.
- **Docs prose** describes what exists and states measured numbers with their conditions. Lists
  under "Not built yet" or TODO keep future work apart from the description of what exists.
