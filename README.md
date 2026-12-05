# AssembleEngine

An RTS-first game engine: a deterministic lockstep simulation on an ECS, with game logic in WASM modules
that run on many cores at once, native services (navigation, spatial queries, sensors) behind batch
APIs, and a frame-graph renderer whose scene a game's WASM render module draws.

The architecture and roadmap are in [docs/PLAN.md](docs/PLAN.md); [docs/architecture.md](docs/architecture.md)
draws the same structure level by level. Spike results and measured numbers
are in [spikes/README.md](spikes/README.md).

## Status

M0 (workspace, lifted prototypes, benchmarks, risk spikes) is done, including the nav golden test on
aarch64 that the f32 body-math decision rests on: the CI test matrix runs it on a native aarch64
runner. Locally it needs `sudo pacman -S qemu-user aarch64-linux-gnu-gcc`.

M1 (parallel deterministic sim core) runs end to end: a game is a WASM module built with `ae-sdk`
(components, events and systems declared with macros into a schema section); the runtime derives the
schedule layers from the declared reads and writes, runs each layer's systems on persistent workers,
merges commands and events by key, and digests the world. The sandbox game at 50k units gives the same
digest at 1, 2, 4, 8 and 16 workers and in dev and release builds, and runs about 5× faster on 8
workers than on 1 (mean tick, 4.97-5.18× over four runs). Guest heap allocation (`Vec`, `BTreeMap`,
`String`, boxes freed by another worker) from parallel systems is correct, but wasi-libc's one heap
lock serialises it: an allocation-heavy probe runs slower at 8 workers than at 4. Its digests are
checked on Linux x86-64 and aarch64, Windows x86-64 and macOS in CI. Not done yet: per-worker bump
arenas, enable-bit columns, batched structural apply, editor hints in the schema. Details:
[docs/PLAN.md](docs/PLAN.md) "M1 progress".

M2 (native services) runs inside the sim: the columnar navigation service carved from pathsim
(bit-equal to it), movement classes with water (ships, hovercraft, amphibious, fording land units) and
the spatial index are host systems in the game's schedule (`schedule!(host(nav_spawn), orders, quake,
reorder, zones, host(nav), host(spatial), crowding, churn, landed)`), ordered by the same read/write rules as WASM systems.
The game decides when units move by emitting `MoveOrder` events (move, stop, route or formation, with
`OrderPoint` guide points) and edits the terrain with `TerrainEdit`
events and removable `CostOverlay`s (the nav service repairs its paths, moves buried units out and
reports `TerrainChanged`); it declares its movement classes with `movement_classes!`; its systems query
the spatial index. Engine systems run beside the game systems of their layer. 10k units cross the 2560² water map with the same digest at 1, 2, 4 and
8 workers and the same nav state as the standalone service, also when units are despawned and replaced
under it and when the terrain changes under them; a tick takes 4.6-4.75 ms
(median) on 8 workers, of which the nav system is 4.2-4.3 ms against 3.9-4.0 ms standalone. Details: [docs/PLAN.md](docs/PLAN.md) "M2 progress".

M3 (rendering) has started: the frame graph has depth attachments and ordered writers (several passes
drawing into one target), `ae_render` holds the lifted Vulkan executor and render thread, GPU tests run
offscreen with zero validation messages, and `ae-client` shows the crossing map's terrain (GPU-refined
CBT/LEB from map-rendering, coloured by the nav materials, water as a depth tint) with RTS camera
controls, and 10k units of the crossing game on it (Skirmish's foxes now; the crossing game is in
`archive/`): the sim runs at 30 Hz on its own thread, an
after each tick Skirmish's stream system decides what the player sees and the engine copies it into the render world in the
client module's memory, and the GPU culls and draws it (interpolated between ticks, ships on the
water) while the render thread runs at ~2,500 fps without waiting for the sim. The scene and the HUD
are the game's client module (one WASM, `client/skirmish`, render contract version 7 and UI ABI 6), run on the render thread: its scene half declares the frame
graph, its pipelines and a callback per pass that records the pass's commands; its UI half fills the
HUD; both share the module's state (the HUD's selection is drawn by the scene half). It is swapped
while running when its sources change (`--client-module`). The
engine keeps the tail (the UI, the HDR or SDR encode, present or readback), the loaders and the CPU
work on the map ([docs/GAME_RENDERING.md](docs/GAME_RENDERING.md)).
Terrain edits the sim makes reach the render heightfield (`ae-client --quake 60`): the nav service
publishes landed ground changes, and the renderer patches its textures and error pyramid in place.
Terrain is dressed by material tilesets (reusable surface layers, projected by orientation and
height-blended; procedural `temperate` and `desert` sets for now, [docs/tilesets.md](docs/tilesets.md)).
`ae-client --bench all` measures fixed scenes on the GPU for `bench-diff`; `--record-threads N` records
render passes on several threads (one command buffer per pass). M3 is complete.

M4 (copy layer and fog): `ae_sensors` stamps per-allyteam line-of-sight and radar grids, and
`ae-client --teams 2 --observer 0` draws the world as that allyteam sees it, with fog of war on the
terrain. M4's copy layer (`ae_view`) has since been replaced: the game's stream systems decide what
reaches each player's render world (`games/skirmish/src/view.rs`, coverage from `host(sensors)`). Details: [docs/PLAN.md](docs/PLAN.md) "M4 progress".

Water on wet maps defaults to `full`, with planar reflection, refraction, a displaced surface,
riding hulls, wakes, impact rings, spray, bubbles and an underwater view. `full` is built from the
RedAlert-graphics prototype's ocean, adapted to RTS camera heights and hull speeds: its three-train swell and scrolling static displacement, wave
particles shaped by RA3's blur into Kelvin wakes and blast rings, churned trails drawn with normals,
breakers timed by the baked shore field, and a shell landing in the water throws up a column of spray
instead of a fireball. Use
`--water-quality off|m7|reflect|refract|full` to select a tier and
`--water-reflection half|full` for the reflection's resolution. `reflect` adds planar reflection to
M7's analytic surface and `refract` adds the shaded seabed and submerged hulls. A device that
lacks a required rich image format or usage falls back to `m7`. O toggles water in the client,
and `--no-water` starts without it. Skirmish's client module draws every tier, with the floating
hulls' wakes, bow spray and bubbles from the rows it reads and the impact rings and shell splashes
of explosions on the water. On the coast, Crossing's submarines (now in
`archive/`) dived and surfaced as they sailed. With an observer, Y cycles it.
A map package's optional `water` object sets
absorption, the shallow and deep colours, wind, swell, foam, caustics and the submerged-unit aids,
with defaults that reproduce today's frame. The M16 port of the prototype's
water stack — survey, settings, the passes, what each delivery ported and paired captures — is
[docs/water.md](docs/water.md); `--map coast` is its fixture map (a coastline, a shelf, deep water,
a river mouth and a shipping lane), which takes a sea adapted from the prototype's unless a map
package sets its own. `--capture-seconds S` keeps the sim running for S seconds before a capture is read, so it shows
live wakes and rings. The hills cast the
sun's shadows over the ground, the units and the water (a heightfield, exact at any distance; H
toggles, `--no-shadows`), and the units cast theirs through a cascaded shadow map (to become a virtual
shadow map later). Units that die where the player sees explode (a death is a weapon whose
hit is a lasting explosion; weapons and effects are the game's data, `content/data/*.json`; the game's
stream systems put the effects the player sees on the `fx` channel, and the client module
acknowledges each and starts it, part way when it was seen late), as do muzzle flashes, impacts and
death smoke: GPU particles (flash, fire, sparks,
smoke) sorted back to front and faded softly into the ground (X sets one off under the mouse cursor, `--no-particles`; drawn at half resolution and composited with a depth-aware upsample, `--particles-full`; comparison blends with `--particle-blend moments|slices|froxels|packets`); smoke and
dust cast coloured shadows on the ground, the units and the water (with the units' shadows). Each
explosion leaves a scar (Recoil's, in `assets/decals/scars`), a decal the terrain's shader paints
and wraps over cliff edges, relit by its normal map, its centre glowing like hot metal for up to two
seconds (`--no-decals`; `--scars generated` for the engine's own scorch mark). Details: [docs/PLAN.md](docs/PLAN.md) "M7 progress".

M13 (HDR output) is done. `--hdr auto|hdr10|scrgb|off` picks the swapchain pair the surface offers
(auto: HDR10, then scRGB, then SDR; an explicit mode the surface lacks is an error naming what it
offers), recreating on SDL's HDR state and the `U` key, with `vkSetHdrMetadataEXT` after every
recreate; `--probe-display` prints the display's state and the surface's pairs and exits. The levels
are signal nits, measured from what the WSI's own image description carries: 203 nit paper white and
203 × SDL's headroom as the peak (361 here, shown at the panel's 441), overridable by
`--paper-white`/`--peak`. The scene is lit in BT.709 or BT.2020 (`--working-space`), exposed with no
tone curve (SDR saturates at white, HDR clips at the display's peak), and encoded by `post.encode` into HDR10's
10-bit PQ in BT.2020 or scRGB's 16F, mapped to the output gamut (`--display-gamut bt709|p3|bt2020`;
P3 by default for HDR10). Render modules declare the same tail (the render ABI's display spec).
SDR at the defaults is unchanged. Details: [docs/PLAN.md](docs/PLAN.md) "M13 progress";
[docs/lighting.md](docs/lighting.md) for the colour and exposure numbers.

M14 (unit scripts) is done. A unit's model is driven by a script: a plain Rust `async fn` per
unit, its future in a deterministic slot of the shared memory and resumed on any worker (callins,
`race`/`join`, waits on turns and clips), so a walk, an aim in steps, a shot with a muzzle flash at
a joint and a death fall are all synced and replay bit-identically. The pose is a pure function of
synced state: up to four clip layers per unit (a clip, a start time, a speed, a fade) and custom
bones, child entities (`BoneId` + `BoneAnim`) whose turns, moves and spins are solved curves. Scripts
send commands as events, which the game's `animate` system applies to that state (`bones`
despawns released bones once their fade ends); nothing samples clips on the CPU: the client's
`units pose` pass does it on the GPU, for the units the cull keeps only ([docs/animation.md](docs/animation.md)). Units have a synced
`Orientation` (a quaternion, drawn with tilt), systems can read other units' components (`get`),
effects at a bone go to the client's particles on a channel (`ae_sdk::channel`, content-blind), and a
killed unit (`Dying`, excluded by `without(Dying)` from spatial queries and nav) runs its death
script under a time cap. `games/duel` was the test game (walk, stop, run, a two-step aim while
running, three shots that hit and kill the target, its death); it is in `archive/` now, and
Skirmish's units (Quaternius' CC0 mechs since 2026-12-05, the Fox before) carry the aim, fire and death. Details: [docs/PLAN.md](docs/PLAN.md) "M14" and "M14 step 6".

M15 (bindless resources) is done. Every pass reads its images,
samplers, buffers and storage images from one global descriptor set per frame slot
(`crates/ae_render/src/bindless.rs`, `shaders/bindless.glsl`):
- Images and samplers come from a 128-byte push table.
- Buffers come from a per-pass handle table.
- Per-slot resources use slotted handles, so no index changes between frames.
- Models of every type draw in two multi-draws without rebinding textures.
- Samplers are deduplicated by their settings and shared; a module's handles are retired when
  it is destroyed, so a renderer rebuild does not use up the registry's indices.
- `std140` blocks and the handle tables are uniform buffers at binding 4, not storage buffers:
  measuring found a storage buffer costs 20–30% more per access (step G).

Frames are byte-identical to before (all 61 GPU-test captures). Every engine pipeline and every
fullscreen program (the engine's tonemap, bloom and encode, and a render module's own shaders)
reads the global set at 0: a program's std140 block, its sampled images and its sampler are
handles in a small per-program table, reached through a 16-byte push block. Contract version 4
dropped the old per-pass form; a version-3 module that still declares it is refused at program
build, and a version-2 module at load. `bench-diff` against the pre-M15 baseline
(`335e770`): `gpu_total` is within +0.8% to +5.7%, and 2 of 749 metrics regress (a noisy water
pass and the lights list at +10% on one scene), accepted as the cost of the global set. Details: [docs/PLAN.md](docs/PLAN.md)
"M15 — design".

M16 (the RedAlert-graphics water port) is done. `full` water is the wet-map default:
planar reflection at half resolution, refraction with a shaded seabed and submerged
hulls, a displaced CBT surface, Kelvin wakes and impact rings from the view stream,
spray and bubbles, and an underwater view with Snell's window. The four coast benchmark
scenes (`water-overview`, `water-fleet`, `water-close`, `water-under`) cost 0.91-1.27 ms
per frame at 1280x720 (0.56-0.63 ms of it water) on the reference RTX 3060 Ti, with two
runs agreeing within 0.3% on the frame total. The reflection stays half resolution (full
costs up to 6.5% for a 0.14% channel change) and the surface's 1 px CBT target is confirmed
against a 4x finer mesh; the surface pass is bound by its per-pixel shading, not its
triangles. The shoreline terrain refinement raises terrain leaves 2.0-4.5x and the terrain
draw 10-14% (about +44 µs) at the two overview cameras; its effect on the frame total is
within `bench-diff`'s 10% tolerance and not yet measured on its own.
`--bench-water-quality` and `--bench-reflection` select the comparisons. Full write-up,
captures and measurements: [docs/water.md](docs/water.md).

| Crate | What it is | Origin |
|---|---|---|
| `crates/ae_store` | Storage and query layer over `ae_ecs` (its own repository, checked out at `ae_ecs/`); its worlds take column pages from the runtime's page pool in guest memory | ecs_sim (`flecs.rs`) |
| `crates/ae_wasm` | wasmtime runtime: deterministic config, shared memory, N instances with private stacks and TLS | new, from the M0 spikes |
| `crates/ae_abi` | Sim module ABI: run descriptor, schema section records, import names (no deps, builds for WASM) | new |
| `crates/ae_sim` | Runtime: schema, layered schedule, worker crew, host systems, deferred commands and events keyed `{system, range, seq}`, digest, end-of-tick field captures | new; schedule and digest from ecs_sim |
| `crates/ae_services` | Engine services as host systems: `nav_spawn` + `nav` (the nav service over `Body`/`NavAgent` rows, `MoveOrder`/`OrderPoint` events as group commands, `TerrainEdit` events as terrain patches), `spatial` (index for guest queries) | new |
| `sdk/ae-sdk`, `sdk/ae-sdk-macros` | Guest SDK: `#[derive(Component)]`, `#[system(...)]`, `schedule!` (with `host(..)` entries), typed columns, commands, events, spatial queries; engine components and `movement_classes!` in `ae_sdk::nav` (feature `nav`) | new |
| `games/sandbox`, `games/alloc`, `games/coro` | The sim's test guests: the M1 exit workload, the guest heap, unit coroutines (built for wasm32 by the tools; not workspace members) | new |
| `archive/` | The retired games (`crossing`, `scripted`, `puppet`, `duel`) and the tests that only they ran; not built or formatted | new |
| `crates/ae_vfs` | Content file system: layered directory and zip mounts, package manifests and dependency resolution (`Library`), the content hash | new |
| `crates/ae_map` | Map packages (`.aemap`): `map.json` (size, seed, water, terrain-type table, starts) plus `height.png` (16-bit) and `types.png`, to and from nav terrain | new |
| `crates/ae_catalog` | Defs as data: JSON catalogue files resolved against the game's schema to component bytes (`extends`, `abstract`, canonical writer) | new |
| `games/skirmish` | The M6 workload: two allyteams with factories, weapons, armour and command queues (move, attack-move, stop), units and buildings defined by `content/defs/*.json`; the units are four kinds of scripted mech (Quaternius' CC0 Animated Mech Pack: sizes and movement classes) that aim their gun arm or head before they fire, play their Shoot clip over their run, and die by their Death clip; a match can start with 10,000 of them a side (the client's default) | new |
| `crates/ae_bot` | Host-side bots that play an allyteam through tick commands, like a player (`SkirmishBot`; `ae-headless --script bot`, the client's opponent) | new |
| `games/alloc` | Guest heap allocation probe for `tests/guest_alloc.rs` | new |
| `bins/ae-headless` | Runs a game module at several worker counts; prints digests, timings, speedups | new |
| `crates/ae_nav` | Flow-field navigation, ORCA avoidance, collision; `NavService` over body columns; movement classes and water; `reference` = pathsim's own sim | pathsim (`reference` unchanged; service carved from it) |
| `crates/ae_spatial` | Per-tick grid with batch radius / box / nearest-k / sweep queries as hit streams | new |
| `crates/ae_framegraph` | Frame graph declare/bake/barriers (colour, depth, several writers per resource), plus the declaration decoder | ecs_sim `frame_graph` |
| `crates/ae_ui` | RmlUi documents and data models over a C ABI, the imports and calls of a client module's UI half, and the engine text backend | new |
| `sdk/ae-ui-sdk`, `client/` | The client module's UI API, and Skirmish's client module (`client/skirmish`: HUD, intelligence panel and scene renderer) | new |
| `crates/ae_text` | Rust text layout and font fallback with Parley and Fontique, plus Glyphux MSDF atlas preparation | new |
| `crates/ae_render` | Vulkan side: device with validation counters, memory, uploads, swapchain, pipelines, frame graph executor, render thread, SDL3 window and the display/colour-space probe (`display`); the scene host (`scene`: the render module's graph, commands and engine inputs, and the tail: UI, encode, present or readback); the map's CPU side (`terrain`: heights, error pyramid, hill shadows, edits, tilesets); loaders (models, decal atlas); shaders compiled by `build.rs` with `glslc` | ecs_sim `render/`; terrain from map-rendering |
| `bins/ae-client` | Window plus render thread and sim thread: a map's terrain and the skirmish game's units with camera controls, or offscreen captures | new |
| `crates/ae_render_abi` | Frame graph declaration wire format and builder; the render contract (version 7: exports, frame data, commands, the module table; no deps, builds for WASM) | new |
| `sdk/ae-render-sdk` | Guest SDK for render modules: `scene` (`Graph`, passes with callbacks, `Recorder`, `scene_module!`), the build script's shader compiler | new |
| `client/skirmish` | Skirmish's render module: terrain, units, shadows, water, particles, decals, lights, post (built for `wasm32-wasip1-threads` over a host-made shared memory; not a workspace member) | new |
| `crates/ae_profile` | Tracy zones, plots and frame marks; nothing without the `tracy` feature | new |
| `crates/ae_bench` | Benchmark records, regression diff, standalone subsystem suites | new |
| `bins/ae-tool` | `bench`, `bench-diff`, `navbench` (runs `ae_nav`'s binary), `catalog-fmt`, `pack [--module GAME] [--client-module NAME|FILE.wasm]`, `unpack-list`, `map-export`, `capture-diff`, `render-graph` (a render module's baked plan as `.dot`, no GPU), `hooks install` | new |
| `spikes/parallel_guest` | M0 risk spikes (three binaries) | new |
| `vendor/` | Flecs and its build crate, RmlUi source archive | ecs_sim `vendor/` |

## Requirements

- The `ae_ecs` submodule (`AssembleEngine/ae_ecs`): clone with `--recursive`, or run
  `git submodule update --init` in an existing clone.
- Rust 1.98.1, pinned by `rust-toolchain.toml` (rustup installs the channel, `rustfmt`, `clippy` and
  the wasm target on first use: `wasm32-wasip1-threads`, for sim guests and client modules).
- Renderer builds need CMake 3.16+ and a C++17 compiler for RmlUi.
- `glslc` (shaderc) to build `ae_render`; SDL3 and a Vulkan 1.3 driver to run `ae-client` and the GPU
  tests, which also need `VK_LAYER_KHRONOS_validation`. The SPIR-V gate pins the compiler it was
  recorded with (2026.4 here); another supported glslc builds, but its binary hashes are compared
  advisorily unless `AE_STRICT_SPIRV=1`. `ae-client` builds the skirmish game on first
  use, like `ae-headless` (the wasm target above); `--units 0` runs it without the sim.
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
the reason.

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
- `Test`: `cargo test --locked --workspace` on `ubuntu-26.04` (x86-64), `ubuntu-26.04-arm`,
  `windows-latest` (x86-64) and `macos-latest` (aarch64), with `fail-fast: false`, so the pinned
  digests and the nav goldens are compared across platforms. The `#[ignore]`d GPU tests are skipped:
  no hosted runner has a Vulkan device.

The Linux jobs install `glslc`, `libfontconfig1-dev` and `libsdl3-dev` from apt (26.04 is the first
Ubuntu that packages SDL3); macOS uses `brew install sdl3 shaderc`; Windows takes `glslc` from the
Vulkan SDK and SDL3 from the official MSVC zip, wired in through `LIB` and `PATH`. Each test job also
builds `render/*` once before the tests, so a module that no longer compiles fails as its own step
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

## Commands

```sh
cargo test --workspace                     # everything; builds test guests on the fly
AE_TEST_CAPTURE_DIR=/tmp/a cargo test -p ae_render --test gpu -- --ignored --test-threads=1
./target/release/ae-tool capture-diff /tmp/a /tmp/b   # compare two capture runs byte for byte

# Benchmarks (no window, GPU or network needed)
cargo build --release -p ae-tool
./target/release/ae-tool bench list
./target/release/ae-tool bench all --label mychange            # writes bench/results/mychange/
./target/release/ae-tool bench-diff bench/results/baseline bench/results/mychange   # exit 1 on regression
cargo bench -p ae_framegraph -p ae_nav     # criterion micro benches
./target/release/ae-client --bench all --label mychange          # GPU scenes (needs a GPU), one process each, ~1.5 min: bench/results/mychange/gpu-*.json
./target/release/ae-client --bench battle --bench-output hdr10 --bench-size 2560x1440 --label hdr-check   # the readback in HDR10 at 1440p (sdr|hdr10|scrgb)

# Profiling
cargo run --release -p ae-tool --features tracy -- bench nav --quick --no-save   # attach Tracy

# Spikes
cargo run --release -p spike_parallel_guest                      # N instances over one shared memory
cargo run --release -p spike_parallel_guest --bin multi_module   # two separately linked modules

# Sim (M1)
cargo build --release -p ae-headless
./target/release/ae-headless --game sandbox --units 10000 --ticks 300 --workers 1 --fuel            # guest fuel per system
# Skirmish with 5,000 foxes a side (--param-hi: map side 2,048 m >> 8 | foxes a side << 8)
./target/release/ae-headless --game skirmish --content games/skirmish/content --nav land --map-cells 256 --units 0 --param-hi 1280008 --ticks 600 --workers 1,4 --digest
./target/release/ae-tool bench sim-dispatch --threads 16 --no-save

# Determinism
cargo test --release -p ae_sim --test parallel_commands -- --nocapture   # 1..8 workers, same world
cargo test -p ae_sim --test sandbox                                      # whole runtime, pinned digest
cargo test --release -p ae_sim --test guest_alloc -- --nocapture         # guest heap from parallel systems
cargo test --release -p ae_services --test skirmish -- --nocapture       # the bot match golden, 10,000 foxes aiming
cargo test -p ae_nav --test golden                                       # bit-equal to the pathsim prototype
cargo test -p ae_nav --test reference_sim --test service_vs_reference    # whole sim and service equal pathsim
cargo test --release -p ae_nav --test water                              # movement classes on water maps
cargo test -p ae_nav --test coast                                       # the M16 coast fixture's digests

# Navigation at scale
./target/release/ae-tool bench nav-sim --threads 8 --no-save            # 10k units, land + water, 1..8 workers
cargo run --release -p ae_nav --bin navbench -- --quick                  # pathsim's navbench on the lifted reference
./target/release/ae-tool navbench --scaling                              # same binary, worker scaling (build navbench first)

# Rendering (needs a Vulkan 1.3 GPU)
cargo test -p ae_render --test gpu -- --ignored --test-threads=1         # the engine: executor, bindless, encode, text; validation must stay silent
cargo test -p ae_render --test skirmish -- --ignored --test-threads=1    # the scene on Skirmish's render module
cargo test -p ae_render --test golden                                    # the module's baked plans (.dot); AE_UPDATE_GOLDEN=1 re-pins
./target/release/ae-tool render-graph --map water --out water.dot        # the plan as .dot without a GPU (AE_RENDER_TRACE=1 in the client: with GPU times)
cargo run --release -p ae-client                                         # Skirmish on the water crossing map, 10,000 foxes a side (WASD, wheel, right-drag)
cargo run --release -p ae-client -- --map land --capture land.ppm        # 300 sim ticks, then an offscreen frame + GPU ms per pass
cargo run --release -p ae-client -- --map coast --map-cells 768 --units 120 # coastal water, foxes at the coast's start points
cargo run --release -p ae-client -- --map coast --map-cells 768 --units 0 --camera 4816,2800,22,0.1,-1,57.5 # look up from underwater
cargo run --release -p ae-client -- --units 0                            # terrain only
cargo run --release -p ae-client -- --client-module skirmish             # the client module (HUD and scene), rebuilt and swapped in while running when its sources change
cargo run --release -p ae-client -- --tileset desert                     # another surface library on the same map (M: palette, B: blend weights)
cargo run --release -p ae-client -- --units 0 --camera 10700,12800,350,2.5,0.45   # the lake by the causeway: waves, glints, foam (O: water)
cargo run --release -p ae-client -- --map generated --units 0          # mountains and mesas casting the sun's shadows (H: shadows)
cargo run --release -p ae-client -- --battle                             # 10,000 a side on a 3,600 m square, both bots, both armies in view: they meet about 30 s in
cargo run --release -p ae-client -- --battle --unit-lod-pixels 0         # every unit at its full model (default 2: a coarser level where its error covers at most 2 px; L tints the levels)
cargo run --release -p ae-client -- --battle --unit-min-pixels 0         # units at their own size at any distance (default 7: a unit smaller on screen is drawn 7 px across)
cargo run --release -p ae-client -- --map land --map-cells 256 --units 500 --camera 505,615,45,0.6,0.35 --capture-seconds 80 --capture mechs.ppm   # the mechs running, aiming their arms and firing, close up
AE_CHANNEL_STATS=10 cargo run --release -p ae-client -- --battle --seconds 120   # also each channel's turns every 10 s: waits, holds, buffer bytes (PLAN.md § Events and effects redesign)
cargo run --release -p ae-client -- --map land --map-cells 256 --units 5000   # 5,000 a side close up (the 2 km map holds the two discs apart up to about 7,000); factories from a minute in; they aim, fire, fall, leave craters and are removed
cargo run --release -p ae-client -- --map land --units 0 --camera 6000,6000,350,0.6,0.45 --explode 12 --capture boom.ppm   # explosions, a second in
cargo run --release -p ae-client -- --probe-display                      # the display's HDR state and the surface's colour spaces, then exit
cargo run --release -p ae-client -- --working-space bt2020               # light the scene in BT.2020 (SDR maps it back to BT.709; --display-gamut bt709|p3|bt2020 for HDR output)
cargo run --release -p ae-client -- --hdr auto                           # HDR10 when the surface offers it, else scRGB, else SDR (U toggles HDR/SDR)
cargo run --release -p ae-client -- --hdr hdr10 --paper-white 203 --peak 361   # force HDR10 with explicit levels (signal nits; KWin shows 203 at its 248)
cargo test --release -p ae_services --test ground_feed                   # the craters' ground feed leaves the digest unchanged
AE_VK_VALIDATION=1 cargo run --release -p ae-client -- --seconds 8 --exercise   # resize/minimize cycle
```

Set `AE_BENCH_MACHINE` on a dedicated benchmark machine so wall times are only ever compared against
results from the same machine; deterministic counters are compared everywhere.

Text uses installed fonts. On Linux, the default font discovery build uses Fontconfig.
Application code can register bundled fonts through `ae_text::TextSystem::fonts`, retain a Parley
layout for measurement or rewrapping, and append it to a glyph atlas for drawing. The optional
`ae_text/complex-scripts` feature enables dictionary-based line breaking. The Vulkan renderer
uploads an immutable atlas and accepts either a screen transform or a world-plane projection
(`parley_text_renders_in_screen_and_world_space` in `ae_render`'s GPU tests draws both, in MSDF).

```sh
cargo run --release -p ae-client -- --map text --hdr off
```

A game defines its HUD in RML documents and RCSS styles under its package's `ui/` directory,
and its logic in the UI half of its client module, the one WASM that also renders its scene,
declared with `"client_module": "client/module.wasm"` in its `manifest.json`. RmlUi reads
documents, style sheets and templates through the package and refuses any path outside `ui/`. The
UI half, built with [`ae-ui-sdk`](sdk/ae-ui-sdk/src/lib.rs), exports `init()` and
`update(view, events)`:

- `init()` declares data models: typed fields (bool, int, float, string, structs and lists)
  and the names of event callbacks. Documents bind them with RmlUi data bindings such as
  `{{clock}}`, `data-if`, `data-for` and `data-class-*`.
- `update(view, events)` receives `Started`, `Observer { ally }` when the observer changes (the
  rows' ids are new; the module is not restarted), `View { tick }` for each published observer view,
  `Ui { name, args }` when markup calls a callback (`data-event-click="page(1)"`), `Changed`
  when a two-way binding (`data-value`, `data-checked`) writes a field, and `Failed` for a
  refused command. It returns `Open`, `Close`, `Show`, `Hide` and `Set` commands, applied in
  order. A `Set` that does not match the declared type is refused. `Claim` takes mouse buttons
  (and the wheel) from the world, and `Select` sets the player's selection by view row id.

The module reads only the selected observer's filtered view. The client step runs it on the render
thread at the top of each frame, before the scene half's `frame`: the main thread only pumps SDL
and sends the input there over a channel. A click, drag or wheel turn that starts on an element with `pointer-events: auto`, a panel
background included, never reaches the world. A focused text field takes the keyboard until
Escape or a click on the map. RmlUi's default is `auto`, so a document's `body`
sets `pointer-events: none` unless it means to cover the whole screen. The `ui/` namespace is excluded from the synced
content hash.

Try the Skirmish HUD from the repository root.

```sh
cargo run --release -p ae-client -- --game skirmish
```

The left panel shows match time and friendly and visible contact counts. In **Intelligence**,
**Sensors** charts the confirmed and radar-only shares of the observer's tracked contacts.
**Roster** lists them eight to a page with **Previous** and **Next**, and **Filter** cycles
between all, friendly, and opposition contacts. **Close** and **Hide intelligence** hide the
panel; **Show intelligence** shows it again. `I` does the same as the button. The left button
belongs to the module: a click selects the nearest own unit, a drag selects own units in the box
it draws, and Shift adds to the selection; the panel counts the selected units. The right button
still orders the selection to the ground point (Ctrl attack-moves, Shift queues), and the right or
middle drag still turns the camera. Launch with `--observer 1` to see the other team's view.

Skirmish's documents are [`games/skirmish/content/ui/`](games/skirmish/content/ui/) and its UI
half is [`client/skirmish/src/ui.rs`](client/skirmish/src/ui.rs). The client builds the module
when it launches the game from source. Capture the HUD offscreen with the same command.

```sh
cargo run --release -p ae-client -- --game skirmish --map land --map-cells 256 \
  --ticks 120 --capture-frames 4 --capture /tmp/skirmish-ui.ppm
```

While the client is open, edit a document, style sheet, image or font under `ui/`. The windowed
client notices the change within half a second and reloads the open documents in place: each keeps
its stacking and its shown or hidden state, and the data models keep their values. An edit of the
module's sources rebuilds it and swaps the new instance in: the UI starts again from its
declaration, which resets the models. A module that fails to compile or load keeps the running
one; one whose UI declaration RmlUi refuses runs its scene with the UI stopped.

For a distributable game, pack the documents with the built module:
`ae-tool pack games/skirmish/content OUT --module skirmish --client-module skirmish` adds it as
`client/module.wasm` and declares `client_module`.

The client module is trusted game code. Wasmtime caps its linear memory at 1 GiB and stops a call
that runs 2 seconds (an epoch deadline, which unlike fuel costs the frame path almost nothing), so a
runaway loop stops the module rather than freezing the client. The UI half also gets the input no panel took (pointer, buttons, wheel, keys while
no text field has focus, focus loss and the viewport size), in drawable pixels and in order with
the markup events. A module can claim buttons and the wheel, which the world then never sees, and
reads where each view row stands on the screen to pick units. The selection stays in the client:
the scene half draws it (selected darts white, models lightened), and a right-click order carries
its ids to the sim, which moves only the observer's own units among them. Not built yet: a
selection outline and other overlays, and font effects, gradients and filters
(see the
[game UI design](docs/PLAN.md#game-ui-design) and the
[game client interaction design](docs/PLAN.md#game-client-interaction-design)).
The host imports supply observer views and bounded client-local message inboxes. The Vulkan pass
composites solid geometry, package images (PNG or JPEG under `ui/`, up to 4096 pixels a side) and
the existing Parley, Fontique and Glyphux MSDF text after scene post-processing and before HDR
encoding. It draws through the global bindless set, and a stencil clip mask clips rounded and
transformed `overflow: hidden` boxes. Fonts in `ui/fonts/` (`.ttf`, `.otf`, `.ttc`) are
registered when the UI starts, so documents can name their families.

To measure the MSDF renderer or check Vulkan readback, pass a regular outline font.

```sh
cargo run --release -p ae_render --example text_renderers -- /path/to/DejaVuSans.ttf --verify
cargo run --release -p ae_render --example text_renderers -- /path/to/DejaVuSans.ttf
```

Add `--mixed SANS_BOLD.ttf SERIF_REGULAR.ttf SERIF_ITALIC.ttf` after the regular sans font
to measure two 4K mixed-style scenes. The renderer shares each MSDF tile across sizes of
a face and variation instance. It draws OpenType outlines. The retired renderer designs and three-way results are
recorded in [Text rendering comparison](docs/text-rendering-comparison.txt).

## Client controls

WASD / arrows pan, the wheel zooms, right- or middle-drag orbits and tilts, Q/E orbit, R/F tilt,
Page Up/Page Down raise and lower the orbit point (Home returns it to the ground), shift moves faster; `+`/`-` sim speed, Pause pauses the sim and the animation clocks, `[`/`]` terrain detail,
T wireframe, L colour by LOD depth, G fog, C freeze the LOD, P print the camera, V v-sync, N render
module flag 0, M tileset, B blend weights, O water, H shadows, Z bloom, X explosion under the mouse, **U HDR/SDR**,
Esc quits (or, while a UI text field has focus, leaves it).

`--capture` always writes the SDR readback (the offscreen path), so a capture shows neither the HDR
encoding nor the display's levels.
