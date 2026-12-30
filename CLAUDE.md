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

- a deterministic lockstep sim on an ECS (`ae_ecs`, a separate repository checked out at `ae_ecs/`;
  see `docs/AE_ECS.md`),
- game logic in WASM modules that run on many workers over one shared memory,
- a Vulkan 1.3 frame-graph renderer; the game's WASM client module (`client/skirmish`: its HUD
  and its scene, one instance on the render thread, and a second one that works on each tick ahead
  of it) draws the scene and fills the HUD, and the
  engine keeps the tail (RmlUi, encode, present), the loaders and the map's CPU work
  (`docs/GAME_RENDERING.md`).

Where to look:

- `README.md` is the front page: what the engine does, how to run it, examples, benchmarks.
- `docs/status.md` has the status of each milestone and what each part does, `docs/crates.md` the
  crate table, `docs/command-line.md` the full command list, `docs/building.md` the requirements,
  CI and releases, `docs/multiplayer.md` and `docs/game-ui.md` their subjects.
- `docs/architecture.md` draws the structure level by level. Its "Reading the code" table maps a
  kind of change to the files where it starts.
- `docs/PLAN.md` holds the design and the progress notes.
- `~/ecs_sim`, pathsim and map-rendering are the prototypes much of the code was lifted from
  (`PLAN.md` § Workspace has the lift map).

## Build and test

Requirements:

- Rust 1.98.1, pinned by `rust-toolchain.toml` with `rustfmt`, `clippy` and both wasm targets
  (`wasm32-wasip1-threads`, for sim guests and client modules alike).
- The `ae_ecs` submodule at `ae_ecs/` (`git submodule update --init`, or clone with `--recursive`).
- `glslc`, to build `ae_render`. Its `build.rs` compiles the shaders.
- To run the client or the GPU tests: SDL3, a Vulkan 1.3 driver and `VK_LAYER_KHRONOS_validation`.

```sh
cargo test --workspace                                   # everything; builds test guests on the fly
tools/fmt.sh                                             # format the workspace and the guests
tools/fmt.sh --check                                     # the same, read-only (the hook runs this)
cargo clippy --workspace --all-targets -- -D warnings    # the lint gate
tools/clippy-guests.sh                                   # the same for the guests, client modules and spikes (not workspace members), with the sim's float rules
cargo run --bin ae-tool -- check-math                    # no platform libm in the sim's compiled code
ae-tool hooks install                                    # once per clone: git config core.hooksPath .githooks
cargo test -p ae_sim --test sandbox                      # one integration test file
cargo test -p ae_sim --test sandbox -- some_test_name    # one test
cargo test -p ae_render --test gpu -- --ignored --test-threads=1   # engine GPU tests (see below)
cargo test -p ae_render --test skirmish -- --ignored --test-threads=1   # scene GPU tests on the module
tools/gpu-tests.sh                                       # the same scene tests in 3 processes: half the time
AE_UPDATE_GOLDEN=1 cargo test -p ae_render --test golden # regenerate the module's .dot goldens
cargo test --profile host-test --manifest-path client/skirmish/Cargo.toml --target-dir target/client-modules-host   # the module's host tests (decal list vs a full rebuild, light store, the pose's CPU reference)
cargo game                                               # Skirmish's modules alone (ae-tool build; --watch: at every edit, for a running client); cargo build and cargo run build them too
cargo run --release --bin ae-client                      # window: Skirmish
cargo build --release --bin ae-headless && ./target/release/ae-headless --game skirmish --content games/skirmish/content --nav land --map-cells 256 --units 0 --param-hi 1280008 --ticks 600 --workers 1,4 --digest # 5,000 units a side
```

- **Test runs are slow; run them sparingly.** While working, run only the affected tests, filtered
  by name. Run the full suites (workspace, GPU, client, captures) at most once per change, after
  review fixes are in. After a failure or a small later fix, rerun only the failed or affected
  tests, and say which results predate the edit. This applies to subagents too.
- The dev profile is `opt-level = 1`. Determinism and nav tests that `docs/command-line.md` runs with `--release`
  are much slower without it.
- **GPU tests** are `#[ignore]`d. Without `--ignored` they are skipped. Without
  `--test-threads=1` many of them fail spuriously. Set `AE_TEST_CAPTURE_DIR=<dir>` to save their
  frames as PPM. The validation layer must report zero messages.
- **Model conversion tests** are `#[ignore]`d too: after a change to the converter (`ae_gltf`), the
  model format (`ae_model`) or a model, run `cargo test -p ae_gltf --test content -- --ignored`.
- **One game.** `games/skirmish` is the game (the retired ones were removed; git history has
  them). `games/sandbox`, `alloc` and `coro` are the sim's test guests.
- **Guests are not workspace members.** `games/*`, `client/skirmish`, `crates/ae_render/tests/scene_module`,
  the spike guests and `crates/ae_sim/tests/guest` each have their own manifest. `cargo build` and `cargo run` build
  Skirmish along with the programs that run it: the build scripts of `ae-client` (all three modules)
  and `ae-headless` (the sim) do (`ae_modules::build_with_program`), but not under clippy, nor with
  `AE_BUILD_GAME=0`. **The programs themselves never build a game** (no cargo in them): they read
  what is in `target/` (`ae_sim::build::built_game`, `ae_render::module::built`), so a program started
  by its path after an edit of the game runs the old one, and another game needs `cargo game NAME`
  (`ae-tool build`). Tools and tests build
  sim guests through `ae_sim::build::game(name)` / `build_guest` (output in `target/game-guests`,
  `RUSTFLAGS` cleared for that build) and client modules (a game's HUD and scene, one WASM) through
  `ae_render::module::build` (output in `target/client-modules`). `--game X` means `games/X`
  (crate `ae_game_X`), or a path ending in `.wasm`.
- **Benchmarks:**
  - **Every performance measurement or benchmark MUST have the user's explicit consent first.** The
    user may be running something else in parallel, which makes timings inconclusive. Ask them to
    stop other work and commit the machine to the benchmark. Without that, postpone all
    measurements to the last stage of the task. This applies to subagents too: pass it along in
    their prompts.
  - `ae-tool bench …` writes records under `bench/results/<label>/`. The client's GPU scenes
    (`ae-client --bench`) take their units from Skirmish (`live-mech` is a battle).
  - Only `bench/results/baseline/` is committed.
  - A bench run never compares runs. Judge regressions with
    `ae-tool bench-diff <base> <head>`, which exits 1 on a regression.
  - Set `AE_BENCH_MACHINE` so wall times are compared only within one machine.
- **Releases:** a tag `vX.Y.Z` (the version in `Cargo.toml`) publishes the archives through
  `.github/workflows/release.yml`; `tools/release/release.py` writes and checks them
  (`docs/building.md` § Releases). A version bump must also refresh the guests' `Cargo.lock` files: CI builds with
  `--locked`.
- The pinned toolchain (`rust-toolchain.toml`, channel 1.98.1) formats and lints: `tools/fmt.sh`
  (`--check` is the read-only form; `cargo fmt --all` would follow the `ae_ecs` path dependency into
  `ae_ecs/`, which is formatted in its own repository) and `cargo clippy --workspace --all-targets -- -D warnings`.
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
  - f32 follows strict rules: no FMA, and every float function (`sqrt`, `floor`, `sin`, …) through
    `ae_math` (`ae_sdk::math` in guests; sim crates do not depend on `libm`, and their `clippy.toml`
    bans std's). A NaN is a bug: the sim's WASM traps on every NaN a float operation makes, and
    `ae_math` aborts natively on a NaN result. These rules
    are the sim's only: client modules (HUD and scene) may use any optimisation (SIMD, LTO; see
    `ae_modules::CLIENT_RUSTFLAGS`).
  - The sim's ECS is `ae_ecs` (pure Rust): entity ids follow only from the commands applied, the
    same in dev and release. **No result may depend on an address**: columns and the guest heap
    share one page pool, so addresses depend on what took pages before (`pool_skew_pages` tests
    it).
  - Tests pin digests, such as `ae_sim --test sandbox` and `ae_nav`'s golden values, and nav's service
    must equal the reference simulation bit for bit. Treat a changed digest as a bug unless the change is meant to alter
    sim behaviour.
- **The schema drives everything.** A guest declares its components, events, systems and
  `schedule!` with `ae-sdk` macros into a schema section of the module. From that section the engine
  derives:
  - the schedule layers, from each system's declared reads and writes (emitting a stream counts as
    a write),
  - the digest layout and saves,
  - catalogue validation,
  - view classes (`#[component(view = ...)]`, one per component),
  - interpolated components' shadows (`#[component(interpolated)]`: a `<Name>.prev` column the
    runtime fills at each tick's start; outside the digest),
  - singletons (`#[component(singleton)]`: one value of the world, of no entity; a system names it
    with `single(T)` or `single_mut(T)`, and only a serial or row-less one may write it).

  The engine hard-codes no component names.
- **Native services are host systems.** `host(nav)`, `host(spatial)`, `host(nav_spawn)`,
  `host(ground)` (commits the terrain edits to the ground store, carries its digest and hands
  `host(nav)` the patch; the two are scheduled together, `ground` first),
  `host(ground_units)` and `host(ground_fixed)` (each row's `Ground`, after `host(nav)`),
  `host(nav_obstacles)` (the `Obstacle` rows as what stands in units' way, before `host(nav)`),
  `host(cover)` (the `Cover` rows as what stops shots, before `host(spatial)`),
  `host(map_starts)` and `host(map_props)` (the map's start points and props as events at tick 0),
  `catalog_spawn` and `host(sensors)` (what each side sees and has seen, in the module's
  `Visibility` singleton, in the tick's last layer) live in `ae_services`. They sit in the same schedule and follow the same
  read/write rules as WASM systems, and they plug in through `ae_sim::host::HostPlugin`.
- **Dependency rules.**
  - `ae_sim` must not depend on `ae_services`.
  - `ae_render` must not depend on `ae_sim`. `ae-client` wires them together, so the
    renderer runs with no sim (`--units 0`, GPU tests).
- **Guests never see the ECS.** They talk to the engine over `ae_abi` (sim), `ae_render_abi` (a
  client module's scene half) and `ae-ui-sdk` (its HUD half). They build for WASM. A client
  module reads the render world's R only as chunks of rows, and its singletons (`ae_world` imports,
  `ae-render-sdk`'s `world`; Skirmish's module turns them into its instance rows and poses in
  `client/skirmish/src/feed.rs`), and only a sim stream system (`#[system(stream, ..)]`) decides
  what reaches it (Skirmish's: `games/skirmish/src/view.rs`): it gives each row a level, and
  `ae-sdk`'s `stream` module (game-side code) picks the components whose view class shows at that
  level (a component with no `view = ..` is `never` and never reaches the client). The engine
  only reserves rows in the render world and runs the system's batch of copies
  (`ae_stream_submit`, `ae_abi::stream`): no visibility rule lives in the engine.
- **`ae_ecs` is its own repository** (`AssembleEngine/ae_ecs` on GitHub, a submodule at `ae_ecs/`,
  not formatted or linted by this repository's tools). Commit and push changes to it there, then
  commit the new submodule pointer here. The
  sim's component columns live in guest memory because each world takes its pages from the
  runtime's one page pool, which the guest heap (`ae-sdk`'s dlmalloc) shares.
- **Nothing in the sim may hang.** A unit script that calls its unit 100,000 times in one poll traps
  (`ae_sdk::script::MOST_CALLS`), and `ae_sim::watch` aborts the process when a guest call does not
  return for 10 s (`AE_HANG_SECONDS`, 0: off). A guest with scripts denies `unused_must_use` in its
  `Cargo.toml`, so a forgotten `.await` does not compile.
- **Threads.** The sim runs at a fixed 30 Hz on its own thread. The render thread runs free and
  interpolates between the last two end-of-tick captures. The client module's work on a new tick
  runs before a frame takes it, on the `render-ahead` thread, in a second instance over the same
  memory (`client/skirmish/src/ahead.rs`): code there shares `static`s with the render thread, not
  thread locals, and uses none that has a destructor. Nothing in the render path may stall a
  tick. Terrain edits reach the renderer as ground versions: `host(ground)` publishes each
  commit to a `GroundOut` (`ae_ground::out`), and the client's ground thread takes the latest one
  and turns it into texture regions off the render and sim threads (`bins/ae-client/src/ground.rs`).
  Both sides hold the `GroundOut`'s lock only to swap the slot.
  - **Temporary exception: the `fx` channel experiment** (`docs/PLAN.md` § Events and effects
    redesign). The sim's stream pass may wait for the client module's channel turn: the module
    copies the shared buffer in and out under the channel's lock (`ae_store::channel`). The
    exception covers that copy only. Measured on 2026-12-05 (PLAN.md, same section): in a
    10,000-a-side battle at most 0.5% of the sim's turns waited, 34 µs at worst. It holds until
    the user decides between keeping it, as a bounded wait, and replacing the lock.

## Conventions

- **Commit subjects** take the form `area: lowercase summary`, for example `render:`, `client:`,
  `docs:` or `client, tool:`. A code commit is usually followed by its own `docs:` commit, which
  updates `docs/PLAN.md` (progress, TODO) and the README, `docs/status.md` or architecture doc where they
  describe the change.
- **Docs prose** describes what exists and states measured numbers with their conditions. Lists
  under "Not built yet" or TODO keep future work apart from the description of what exists.
