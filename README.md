# AssembleEngine

AssembleEngine is a game engine for real-time strategy games, written in Rust. **It is at an early
stage.** The core systems run and are tested, but there is no editor and no stable SDK, and the
interfaces still change from week to week. It is free software under the Apache License 2.0
([Licence](#licence)).

The simulation is deterministic lockstep, built on a custom ECS (`ae_ecs`). Game logic is compiled
to WebAssembly and runs as WASM modules on many CPU cores at once, over one shared memory. The engine
builds the schedule from the reads and writes each system declares, so a game does not write
threading code. The world produces the same checksum on 1 or 16 threads, in debug and release builds,
and on x86-64 and ARM. That is what lockstep multiplayer and replays rest on. Heavy work runs as
native engine services in the same schedule: flow-field pathfinding with crowd avoidance, spatial
queries, line of sight and radar for fog of war, and editable terrain. Units are animated by scripts,
plain Rust `async fn`s whose results replay bit for bit. The demo game, Skirmish, can start a battle
with 10,000 units a side.

Rendering uses Vulkan 1.3 and a frame graph. The game draws its own scene from a WASM client module,
which is rebuilt and swapped in while the game runs. The engine does the loading, the UI (RmlUi),
HDR10 and scRGB output, and presenting the frame. Built so far: GPU-refined terrain with material
tilesets, terrain and cascaded shadows, water with reflection, refraction, wakes and an underwater
view, GPU particles that cast coloured shadows, explosion scorch decals, and GPU-skinned animated
units with generated levels of detail. Fog of war is per team: each player only receives what their
side can see.

The design and the roadmap are in [docs/PLAN.md](docs/PLAN.md), and
[docs/architecture.md](docs/architecture.md) draws the structure level by level. The details below
summarise what exists. The numbers come from PLAN.md, which states how each was measured.

## Details

### Status at a glance

| Milestone | State |
|---|---|
| M0 Workspace, prototypes, risk spikes | Done |
| M1 Parallel deterministic sim core | Runs end to end; some optimisations left (see below) |
| M2 Native services (navigation, spatial index, terrain edits) | Runs inside the sim |
| M3 Frame-graph renderer, terrain, units | Done |
| M4 Sensors and fog of war | Runs; the copy layer was later replaced by the game's stream systems |
| M5 Lockstep and replays | Runs over QUIC, encrypted, with an invite per player, in the window too; a player who is cut off or restarts comes back |
| M6 Content and the Skirmish game | Runs: bases, factories, weapons, bots |
| M7 Water, shadows, particles, decals | Runs |
| M8 Game UI (RmlUi) | Runs: Skirmish's HUD and intelligence panel |
| M11 glTF models and skinning, M12 lights and the HDR scene target | Done |
| M13 HDR output | Done |
| M14 Unit scripts | Done |
| M15 Bindless resources | Done |
| M16 Water port from the RedAlert-graphics prototype | Done |
| M17 Formatting, lints, commit hook | Done |
| Sound (own mixer over SDL3, HRTF) | Built: WAV and Ogg Vorbis, resampled to 48 kHz at load; positioned sounds heard from the module's listener, the nearest 64 through `hrtf` and SADIE II's D1 set (headphones) or panned (speakers), the rest through a first-order ambisonic field (8 virtual speakers through `hrtf`, or two cardioids), with a crossfade between the two, distance gain and air absorption; 256 voices, a `Play` past them stealing the lowest priority times audibility, a voice limit lowered under load; pitch and gain fades; per-instance buses with gain fades and pause; a look-ahead limiter at −1 dBFS, then the user's volumes (three levers in Skirmish's HUD); Skirmish's sound table (`audio/sounds.json`): every effect where it happens, each with a level, a `near` and a `far` on one distance law (`docs/sound-for-designers.md`), and the HUD's click, selection and order sounds; music streamed from playlists beside the voices, which no sound takes the place of, with crossfades: Skirmish has calm, battle, victory and defeat pools in an electronic and a metal preset and picks by the fighting and the match's end (`audio/music.json`); effects culled by cell, threshold and a budget a second per effect, stopped on an observer switch, paused with the game, muffled under the water; an effect on radar and out of sight heard and not drawn (`FX_RADAR` records); the 12 loudest moving units hum, a looping voice each that follows the unit and ends when it stops or leaves the feed; a battle makes a din heard across the map (the 4 loudest 500 m zones, a low loop each, as loud as the zone is busy); the sounds are synthesised placeholders; in a 10,000-a-side battle the mixer takes 1.0 ms of each 10.7 ms frame, 2.6 ms at the longest (Ryzen 9 5900X) |
| M9 AI hosting, saves, late join | [Saves and late joins](docs/SNAPSHOT_PROBE.md) are prototyped. AI hosting is pending. |
| M10 Tooling | Not started |

### Simulation

Headless games support `--save FILE` and `--load FILE`.
For multiplayer, the command log is the default. In a trusted lobby the clients can pass
`--trust-images`: one that joins late, or again after a crash, then loads a player's image of the
world in place of running the commands from tick 0. A client whose world differs from the
game's is sent away alone and joins again with a new one, while the game goes on; only where
nobody can say whose world is wrong (two players who differ) is the game a desync. A network
client saves too (`--save FILE`,
`AE_AUTOSAVE`), and `ae-relay --resume FILE` begins a game from a save. Images expose private
guest memory. See the
[snapshot guide](docs/SNAPSHOT_PROBE.md) for compatibility, verification and tests.

A game is a WASM module built with `ae-sdk`. It declares its components, events and systems with
Rust macros, and those declarations go into a schema section inside the module. From the schema the
engine works out everything else: which systems can run side by side (from what each one reads and
writes), the checksum layout, save data and content validation. The engine hard-codes no component
names.

Each tick, the systems of one schedule layer run on persistent worker threads, each over fixed row
ranges. What they want to change (spawns, despawns, events) is collected and merged in a fixed key
order, so the result does not depend on which thread ran first. Floating point follows strict rules
(no fused multiply-add, every float function through `ae_math`, a NaN stops the sim), and no result may depend on a
memory address. The sim runs at a fixed 30 Hz on its own thread.

What has been measured:

- A 50,000-unit test game gives the same checksum at 1, 2, 4, 8 and 16 workers and in dev and
  release builds, and runs about 5× faster on 8 workers than on 1.
- CI compares the pinned checksums on Linux x86-64 and aarch64, Windows and macOS.

Not done yet: per-worker bump arenas, so heap allocation from parallel systems is correct but
serialised by one lock; enable-bit columns; batched structural changes.

### Navigation and other native services

Work that is heavy on the CPU runs in native Rust (about twice as fast as WASM) as *host systems*.
They sit in the game's schedule beside its WASM systems and follow the same read and write rules.

- **Navigation** (`ae_nav`): flow fields, ORCA crowd avoidance and collision, taken from the pathsim
  prototype. A path costs the time it takes: terrain types and slopes slow units as they cost paths. Movement classes cover land, ships, hovercraft, amphibious and
  fording units. The game moves units by emitting order events (move, stop, route, formation).
- **Terrain edits**: the game can edit cells, blow craters (a bowl, a rim and ejecta from the dug
  material, the ground evened out so no step blocks a unit) and change costs while units move. Navigation repairs
  its paths at most every 2 s, for all the edits since, and moves buried units out. The renderer
  patches its heightfield in place the tick an edit is made.
- **Spatial index** (`ae_spatial`): batched radius, box, nearest-k and sweep queries, and rays
  against units' exact volumes and the ground (`spatial:rays`).
- **Sensors** (`ae_sensors`): line-of-sight and radar grids for each team, the basis of fog of war.

10,000 units cross a 2,560-cell water map in 4.6–4.75 ms per tick on 8 workers, with the same
checksum at any worker count.

### Unit scripts and animation

Each unit can run a script, a plain Rust `async fn`. Its state lives in shared memory and it resumes
on any worker, so a walk, an aim in steps, a shot with a muzzle flash at a joint and a death fall are
all part of the synced simulation and replay identically. The pose is a pure function of synced
state (up to four animation clip layers and extra script-driven bones), so the CPU never samples
animation clips. The GPU poses only the units that survive culling. See
[docs/animation.md](docs/animation.md).

### Lockstep and replays

Player input reaches the sim only as per-tick command bundles. A relay (`ae-relay`) paces the game:
it closes one bundle per tick and compares the checksums the clients report. In a test of 4 clients
with 40 ms latency, jitter and 5% packet loss, the clients stayed in sync at 29.4 Hz. Replays record
the bundles with checksums, and `ae-headless --replay --verify` checks them. `--bisect` finds the first tick
where the checksums differ, and the entity and field that differ. A replay recorded by another build of
the engine plays with `--other-engine`.

The connections are QUIC: encrypted, and each player joins with an invite the relay prints, which
names the relay's certificate and holds the player's secret:

```sh
ae-tool pack games/skirmish/content skirmish.aegame --module skirmish --client-module skirmish
ae-tool pack games/skirmish/maps/mesas mesas.aemap
ae-relay --players 2 --bind 0.0.0.0:7600        # prints an invite for each player; runs until they leave
ae-client --package skirmish.aegame --package mesas.aemap --units 500 --connect RELAY:7600 --invite INVITE     # each player
```

Every player needs the same game file, map and parameters, and an engine built from the same commit, or
the relay refuses the join. A module built on another machine differs in bytes, so share the package.
`ae-headless --connect` joins too (`bins/ae-headless/src/client.rs`). Each client delays what it shows
by what its own connection needs to look even, and times its orders by its own round trip.

A player whose connection is lost comes back by itself; after a crash, start the client again with the
same invite, and it plays the game through to the present at full speed. The others play on meanwhile.

`ae-relay --spectators M` prints invites for spectators too. One may join at any time, sees the whole
map and gives no orders; the game never waits for it.

The relay tells every client how everyone does, about once a second: connected, catching up, not
responding, lost or gone, the ping, how busy the sim thread is, and how far the world is behind.
Skirmish shows it as a panel with a light per player: green keeps up, yellow is behind, red is not
there or has an error. Pointing at one opens the details.

When the match ends, Skirmish shows who won, with buttons to leave and for a rematch. Leaving closes the
client: there is no menu to go back to. A rematch begins when every player has asked for one; the relay
then starts a new game with the same invites, and spectators come along. `ae-headless --rematch TICK` asks
for one at that tick of each game, and `--record FILE.aerep` writes the second game to `FILE-2.aerep`.

A player orders only their own units: every order carries the player the relay knows its connection by,
and the game refuses one for someone else's unit. If two worlds ever differ, the relay says at which
tick, in which components, and whose differs.

Not done yet: new players (not spectators) in a running game. Every client holds the whole world, so a
modified one can show its player what they should not see.

### The game: Skirmish

`games/skirmish` is the one game, and it is defined by data: units, buildings and weapons are JSON
files checked against the game's schema. Two teams have bases, factories, weapons, armour and command
queues of 32 orders (move, fight, attack a unit, area attack, patrol, guard, stop, stance; lines drawn
on the ground for groups; [`docs/COMMANDS.md`](docs/COMMANDS.md)). Host-side bots play either side through the same
commands a player sends. Allyteam 0 fields four mechs from Quaternius' Animated Mech Pack (CC0); allyteam 1 fields
four of Quaternius' monsters (CC0), each with the stats of the mech it stands in for. They aim
their gun arm or head before they fire, shoot while running, and play a death animation. The mechs
are built at an assembly station and the monsters at an altar (both models CC0, from OpenGameArt).

`ae-client --battle` starts 10,000 a side on one bank of the Mesas' river, 3.1 km apart;
`ae-client --battle2` starts them on either side of its causeway (80 m wide; two fords are 2 km to
either side). Their tick times have not been measured on this map. On the generated land before it, at 4 workers a
tick took about 19 ms while the armies marched and 30–33 ms while they fought; the tick budget at
30 Hz is 33 ms.

### Rendering

The renderer is Vulkan 1.3 with a frame graph (`ae_framegraph`), which works out barriers and pass
order from what each pass declares. Every pass reads its images, samplers and buffers through one
global bindless descriptor set. GPU tests render offscreen and must produce no validation messages.

**The game draws its own scene.** The game's client module (`client/skirmish`, one WASM) declares the
frame graph, its pipelines and shaders, and a callback per pass that records commands. When its
sources change, it is rebuilt and swapped in while the client runs. The engine keeps what every game
needs: the Vulkan device, the loaders (models, textures, fonts), the CPU side of the map, the UI, the
final encode and present. The boundary is described in [docs/GAME_RENDERING.md](docs/GAME_RENDERING.md).

The sim never waits for the renderer. After each tick, the game's stream system decides what each
player may see, and the engine copies those rows into the client module's memory. The render thread
runs freely and interpolates between the last two ticks.

What Skirmish's module draws today:

- **Terrain**: a GPU-refined adaptive mesh (CBT/LEB) dressed by reusable material tilesets
  ([docs/tilesets.md](docs/tilesets.md)). The hills cast exact shadows on everything at any distance.
  The sun is a disc 5° across by default (an art size; `--sun-angle`), so the hills' and the units'
  shadows are sharp at their casters and widen into a penumbra away from them.
  A drifting layer of clouds (`--clouds X`: the share of the sky it covers, 0.45 by default, 0 for
  none) is drawn in the sky and shades the ground, the water, the units and the smoke under it
  ([docs/lighting.md](docs/lighting.md#sky-sun-and-clouds)).
- **Units**: glTF models converted offline, skinned on the GPU, culled on the GPU, with generated
  levels of detail. They cast shadows through a cascaded shadow map.
- **Icons**: as a unit gets small on the screen (half as wide as its icon, about 9 px for a scout on a
  screen 1,200 high), the icon (a shape per role, in the side's colour) fades in and then stands for
  it; the unit is no longer drawn. Units of one side and
  role whose icons would overlap share one, and a click on it selects the group. `--set icons=0`
  turns them off; the other settings are `icons.*` (`client/skirmish/src/icons.rs`).
- **Water**: tiers from off to `full`. `full` has planar reflection, refraction with a lit seabed and
  submerged hulls, a displaced surface, Kelvin wakes behind ships, impact rings, spray, bubbles and an
  underwater view. On a coastal map the benchmark scenes cost 0.91–1.27 ms per frame at 1280×720 on an
  RTX 3060 Ti (the scenes have since moved to the Mesas' river). Details in [docs/water.md](docs/water.md).
- **Effects**: GPU particles for muzzle flashes, explosions, sparks and smoke, sorted and softly faded
  into the ground. Smoke casts coloured shadows. Explosions leave scorch decals that wrap over cliff
  edges and glow while hot.
- **Lights and colour**: clustered lights, an HDR scene target and bloom. The output is SDR, HDR10
  (PQ, BT.2020) or scRGB, picked from what the display offers ([docs/lighting.md](docs/lighting.md)).
- **Fog of war**: with an observer, the world is drawn as that team sees it.

- **Render scale and sharpening**: the scene renders at 0.5 to 2 times the output's size per axis.
  NVIDIA Image Scaling upscales or a box filter averages down in the engine's tail, and contrast
  adaptive sharpening (after AMD's CAS) runs on request, before the UI and the encode, in SDR and HDR
  (`ae_render::scaling`).

Not built yet: a virtual shadow map, meshlets, async compute and temporal upscaling (PLAN.md
§ Render graph and rendering research).

### Game UI

The game writes its HUD as RmlUi documents (RML and RCSS) and handles them in the same client module
that draws the scene. Documents reload in place while the client runs. Text is laid out with Parley
and drawn as MSDF glyphs. Player state such as the selection stays in the client module and never
enters the sim; orders carry the unit ids. See [Writing a game's UI](#writing-a-games-ui) below.

### Tooling

- `ae-headless` runs a game with no window at several worker counts and prints checksums and timings.
- `ae-tool bench` records benchmarks and `ae-tool bench-diff` compares two runs and exits 1 on a
  regression. `ae-client --bench` does the same for GPU scenes. Its `pass/<name>` times run from
  after the pass's barriers to its end since 2026-12-06 (before, they also took in the barriers
  and the wait for the previous pass); `bench/results/baseline/`'s GPU records were taken
  on 2026-12-18, when the scenes moved to the Mesas, and compare with nothing older. Beside each median it records `p10/<name>`, the pass's 10th-percentile
  frame: on a desktop that draws during the run, the median of a long pass takes in the other
  program's work.
- Tracy profiling is behind the `tracy` feature.
- CI runs the formatter, clippy and the tests on four platforms (see [CI](#ci)).

## Crates

| Crate | What it is | Origin |
|---|---|---|
| `crates/ae_store` | Storage and query layer over `ae_ecs` (its own repository, checked out at `ae_ecs/`); its worlds take column pages from the runtime's page pool in guest memory | ecs_sim (`flecs.rs`) |
| `crates/ae_wasm` | wasmtime runtime: deterministic config, shared memory, N instances with private stacks and TLS | new, from the M0 spikes |
| `crates/ae_math` | The sim's float functions: core's exact ops and one pinned `libm`'s transcendentals; aborts natively on a NaN result (builds for WASM) | new |
| `crates/ae_abi` | Sim module ABI: run descriptor, schema section records, import names (no deps, builds for WASM) | new |
| `crates/ae_sim` | Runtime: schema, layered schedule, worker crew, host systems, deferred commands and events keyed `{system, range, seq}`, digest, end-of-tick field captures | new; schedule and digest from ecs_sim |
| `crates/ae_services` | Engine services as host systems: `nav_spawn` + `nav` (the nav service over `Body`/`NavAgent` rows, `MoveOrder`/`OrderPoint` events as group commands, `TerrainEdit` events as terrain patches), `ground` (no query; its digest part is the world's ground store, which `nav` commits to), `spatial` (index for guest queries) | new |
| `sdk/ae-sdk`, `sdk/ae-sdk-macros` | Guest SDK: `#[derive(Component)]`, `#[system(...)]`, `schedule!` (with `host(..)` entries), typed columns, commands, events, spatial queries; engine components and `movement_classes!` in `ae_sdk::nav` (feature `nav`) | new |
| `games/sandbox`, `games/alloc`, `games/coro` | The sim's test guests: the M1 exit workload, the guest heap, unit coroutines (built for wasm32 by the tools; not workspace members) | new |
| `crates/ae_vfs` | Content file system: layered directory and zip mounts (an archive is mapped and its files read in place), package manifests and dependency resolution (`Library`), the content hash (without the client's `ui/`, `client/`, `audio/`, `decals/` and `particles/`), the check that a packed game was made for this engine version | new |
| `crates/ae_version` | Which build of the engine this is: the version and the source's commit, stamped by its build script; compared by network joins, replays and saves | new |
| `crates/ae_map` | Map packages (`.aemap`): `map.json` (size, seed, water, terrain-type table, starts) plus `height.png` (16-bit, a pixel per corner) and `types.png`, to and from nav terrain | new |
| `crates/ae_catalog` | Defs as data: JSON catalogue files resolved against the game's schema to component bytes (`extends`, `abstract`, canonical writer) | new |
| `games/skirmish` | The M6 workload: two allyteams with factories, weapons, armour and command queues (move, fight, attack, area attack, patrol, guard, stop, drawn lines), units and buildings defined by `content/defs/*.json`; the units are four kinds of scripted mech (Quaternius' CC0 Animated Mech Pack: sizes and movement classes) on allyteam 0 and four monsters with the same stats (Quaternius, CC0) on allyteam 1, that aim their gun arm or head before they fire, play their Shoot clip over their run, and die by their Death clip; a match can start with 10,000 of them a side (the client's default) | new |
| `crates/ae_bot` | Host-side bots that play an allyteam through tick commands, like a player (`SkirmishBot`; `ae-headless --script bot`, the client's opponent) | new |
| `games/alloc` | Guest heap allocation probe for `tests/guest_alloc.rs` | new |
| `bins/ae-headless` | Runs a game module at several worker counts; prints digests, timings, speedups | new |
| `crates/ae_ground` | The map's ground and its edits: fields on copy-on-write 64 × 64 pages (`page::Paged`), ground versions (a height per corner of the cell grid, with the slopes derived from them) and the store that commits edits and digests them by pages (`version::{GroundVersion, GroundStore}`; nav's terrain holds a version; the `ground` host system, before `nav`, commits each tick's terrain edits into its world's store and, given an `out::GroundOut`, publishes the versions for readers outside the sim), the cell edits (`edit::{CellEdit, Material, apply_ground}`), the ground under a point as the renderer draws it, under the sim's float rules (`sample::{bed, surface}`, each unit's `Ground`), the ray march over it (`ray::march`) and the crater code (`crater::Crater`, over any grid of corners through `GroundCorners`); `ae_nav` re-exports the edits and craters | new (carved from `ae_nav`) |
| `crates/ae_nav` | Flow-field navigation, ORCA avoidance, collision; `NavService` over body columns; movement classes and water; `reference` = pathsim's own sim, on the engine's terrain and speeds | pathsim (`reference` and the service carved from it) |
| `crates/ae_spatial` | Per-tick grid with batch radius / box / nearest-k / sweep queries as hit streams; exact segment tests against volumes and the 3D segment query (`solid`) | new |
| `crates/ae_framegraph` | Frame graph declare/bake/barriers (colour, depth, several writers per resource), plus the declaration decoder | ecs_sim `frame_graph` |
| `crates/ae_ui` | RmlUi documents and data models over a C ABI, the imports and calls of a client module's UI half, and the engine text backend | new |
| `sdk/ae-ui-sdk`, `client/` | The client module's UI API, and Skirmish's client module (`client/skirmish`: HUD, intelligence panel and scene renderer) | new |
| `crates/ae_text` | Rust text layout and font fallback with Parley and Fontique, plus Glyphux MSDF atlas preparation | new |
| `crates/ae_render` | Vulkan side: device with validation counters, memory, uploads, swapchain, pipelines, frame graph executor, render thread, SDL3 window and the display/colour-space probe (`display`); the scene host (`scene`: the render module's graph, commands and engine inputs, and the tail: UI, encode, present or readback); the map's CPU side (`terrain`: heights, height range, edits, tilesets); loaders (models, decal atlas); shaders compiled by `build.rs` with `glslc` | ecs_sim `render/`; terrain from map-rendering |
| `bins/ae-client` | Window plus render thread and sim thread: a map's terrain and the skirmish game's units with camera controls, or offscreen captures | new |
| `bins/ae-effects` | The effect editor: an effect of the game's `effects.json`, a piece or a weapon's hit played over and over on a stage, with the client's renderer and no match; a timeline of its layers, and a panel that makes and edits them and saves the files (`bins/ae-client/src/effects.rs`, `client/skirmish/src/{stage,stage_ui,knobs,edit}.rs`) | new |
| `crates/ae_render_abi` | Frame graph declaration wire format and builder; the render contract (version 12: exports, frame data, commands, the module table, the sound commands and playlists; no deps, builds for WASM) | new |
| `crates/ae_audio` | Sound: SDL3's default playback device, a loader thread decoding WAV and Ogg Vorbis (symphonia) and resampling to 48 kHz (rubato), the mixer the device's callback runs (voices with pitch and gain fades, the voice limit and stealing, per-instance buses with pause, the user's volumes, a look-ahead limiter; a `Play`'s own low-pass; the nearest positioned voices through `hrtf` with the embedded SADIE II set, or panned, the rest through a first-order ambisonic field; a listener per instance), music: playlists decoded as they play on a thread of their own, faded into each other; one sink per client module instance | new |
| `sdk/ae-render-sdk` | Guest SDK for render modules: `scene` (`Graph`, passes with callbacks, `Recorder`, `scene_module!`), the build script's shader compiler | new |
| `client/skirmish` | Skirmish's render module: terrain, units, shadows, water, particles, decals, lights, post (built for `wasm32-wasip1-threads` over a host-made shared memory; not a workspace member) | new |
| `crates/ae_threads` | Which cores each kind of thread runs on (fast and efficient cores, SMT siblings, cache groups; Linux), and the pools the crates share: the sim's, and the loading threads | new |
| `crates/ae_profile` | Tracy zones, plots and frame marks (nothing without the `tracy` feature); `par`: parallel-section statistics per call site and per-thread CPU, off until enabled | new |
| `crates/ae_bench` | Benchmark records, regression diff, standalone subsystem suites | new |
| `crates/ae_wreck` | Offline: a model's wreck or corpse made from the model (`ae-tool model wreck`, [docs/wrecks.md](docs/wrecks.md)): the death pose baked, parts cut, torn, twisted, dented, broken off and laid on the ground, wounds and burns painted, then simplified to a triangle budget; by degree from worn to a heap, also a wreck wrecked again (`tools/wrecks/make.sh`: the game's); twelve workflows (machines; creatures torn apart, shot or cut by a beam; buildings damaged or blown apart; rocks; trees) over one recipe of shares and sizes | new |
| `bins/ae-tool` | `bench`, `bench-diff`, `navbench` (runs `ae_nav`'s binary), `catalog-fmt`, `pack [--module GAME] [--client-module NAME|FILE.wasm]`, `unpack-list`, `map-export`, `capture-diff`, `render-graph` (a render module's baked plan as `.dot`, no GPU), `hrir` (SADIE II's SOFA file to the HRIR set `ae_audio` embeds), `sounds` (each sound's level at a range of camera distances), `music` (the music table checked, its pools listed), `pictures` (the particles' pictures of `games/skirmish/pictures` to the game's textures), `hooks install` | new |
| `spikes/parallel_guest` | M0 risk spikes (three binaries) | new |
| `vendor/` | RmlUi source archive | ecs_sim `vendor/` |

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
  It prints each startup phase as a `[startup]` line on stderr. It keeps its Vulkan pipelines in
  `~/.cache/assemble-engine/pipelines/` (`$XDG_CACHE_HOME` if set; at most 64 MB, the least
  recently used files go first): the first start compiles them (about 10 s for Skirmish on an
  RTX 3060 Ti), later ones read them. Deleting the directory is always safe.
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
and `games/` bans std's float functions (use `ae_math`). The guests are not workspace members:
`tools/clippy-guests.sh` lints them for the wasm target with only that lint denied. `ae-tool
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

## Releases

`.github/workflows/release.yml` builds an archive for Linux x86-64, Linux arm64 and Windows x86-64
(`ae-client`, `ae-headless`, `ae-relay`, `ae-tool`, `skirmish.aegame`, `mesas.aemap`, start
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
./target/release/ae-client --bench battle-mech,battle2-mech --bench-shadow-pages   # diagnostic: shadow pages backed and read per level (no record, times not comparable)
./target/release/ae-client --bench army,live-mech --bench-vision --label fog   # with the observer's fog of war, which the scenes and the baselines are without

# Profiling
cargo run --release -p ae-tool --features tracy -- bench nav --quick --no-save   # attach Tracy

# Spikes
cargo run --release -p spike_parallel_guest                      # N instances over one shared memory
cargo run --release -p spike_parallel_guest --bin multi_module   # two separately linked modules

# Sim (M1)
cargo build --release -p ae-headless
./target/release/ae-headless --game sandbox --units 10000 --ticks 300 --workers 1 --fuel            # guest fuel per system
# Skirmish with 5,000 units a side (--param-hi: map side 2,048 m >> 8 | units a side << 8)
./target/release/ae-headless --game skirmish --content games/skirmish/content --nav land --map-cells 256 --units 0 --param-hi 1280008 --ticks 600 --workers 1,4 --digest
./target/release/ae-headless --game skirmish --content games/skirmish/content --nav land --map-cells 256 --units 0 --param-hi 1280008 --ticks 600 --workers 4,8 --teams 2 --observers 1 --par-stats   # the same, with parallel sections and thread CPU per worker count
./target/release/ae-tool bench sim-dispatch --threads 16 --no-save

# Determinism
cargo test --release -p ae_sim --test parallel_commands -- --nocapture   # 1..8 workers, same world
cargo test -p ae_sim --test sandbox                                      # whole runtime, pinned digest
cargo test --release -p ae_sim --test guest_alloc -- --nocapture         # guest heap from parallel systems
cargo test --release -p ae_services --test skirmish -- --nocapture       # the bot match golden, 10,000 units aiming
cargo test -p ae_nav --test golden                                       # pinned nav values (terrain, paths, crowd)
cargo test -p ae_nav --test reference_sim --test service_vs_reference    # the service equals the reference sim, pinned
cargo test --release -p ae_nav --test water                              # movement classes on water maps; the lakes' banks passable at 2560 cells
cargo test -p ae_nav --test coast                                       # the M16 coast fixture's digests

# Navigation at scale
./target/release/ae-tool bench nav-sim --threads 8 --no-save            # 10k units, land + water, 1..8 workers
cargo run --release -p ae_nav --bin navbench -- --quick                  # pathsim's navbench on the lifted reference
./target/release/ae-tool navbench --scaling                              # same binary, worker scaling (build navbench first)
cargo test --release -p ae-client -- --ignored --nocapture battle2_census   # --battle2's agents by nav mode, 10,000 a side (AE_CENSUS_TICKS, default 6,000)

# Rendering (needs a Vulkan 1.3 GPU)
cargo test -p ae_render --test gpu -- --ignored --test-threads=1         # the engine: executor, bindless, encode, text; validation must stay silent
cargo test -p ae_render --test skirmish -- --ignored --test-threads=1    # the scene on Skirmish's render module
cargo test -p ae_render --test golden                                    # the module's baked plans (.dot); AE_UPDATE_GOLDEN=1 re-pins
./target/release/ae-tool render-graph --out mesas.dot                    # the plan as .dot without a GPU (--map DIR: another map package; AE_RENDER_TRACE=1 in the client: with GPU times)
./target/release/ae-tool hrir D1_48K_24bit_256tap_FIR_SOFA.sofa 'assets/hrtf/SADIE_II_D1_48k_15+cube.bin'   # the HRIR set (input from SADIE II's Zenodo record; md5s in assets/hrtf/NOTICE)
./target/release/ae-tool model wreck robot_shred_to_pieces --deform 30 --shred 60 --preview wreck.ppm games/skirmish/content/models/stan.aemodel stan_wreck.aemodel   # a model's wreck: deform 30% of its surface, break off 60% of the rest (`model wreck list`: the workflows; docs/wrecks.md)
cargo run --release -p ae-client                                         # Skirmish on the mesas (games/skirmish/maps/mesas), 10,000 units a side (arrows, wheel, middle-drag)
cargo run --release -p ae-effects -- explosion                           # the effect editor: plays and edits an effect of games/skirmish/content/data/effects.json; the file can be edited by hand beside it
cargo run --release -p ae-effects -- piece:cannon_hit                    # the same with a piece: layers of pictures, to put on a weapon (weapon:heavy_gun)
cargo run --release -p ae-effects -- scout_laser --range 100               # a shot over 100 m (the panel has 14, 50, 100 and 160)
cargo run --release -p ae-effects -- steady_beam --hits water            # at a shore, into the water (--hits unit: at a second unit)
cargo run --release -p ae-tool -- pictures                               # after a change in games/skirmish/pictures (256x256 PNGs: grey, or alpha for how much is there and grey for how hot)
cargo run --release -p ae-client -- --package path/to/map                # Skirmish on another map package (a directory or an .aemap)
./target/release/ae-tool map-export coast 768 target/coast                # one of the sim tests' generated maps as a package (land, water or coast; they name no tileset: plain colours)
cargo run --release -p ae-client -- --capture mesas.ppm                  # 300 sim ticks, then an offscreen frame + GPU ms per pass
cargo run --release -p ae-client -- --units 0 --camera 7036,1196,22,0.1,-1,28.5 # look up from underwater
cargo run --release -p ae-client -- --units 0                            # terrain only
cargo run --release -p ae-client -- --client-module skirmish             # the client module (HUD and scene), rebuilt and swapped in while running when its sources change
cargo run --release -p ae-client -- --tileset NAME                       # the map drawn with another set of the content's tilesets/ (none: plain colours; M: the same, B: blend weights)
cargo run --release -p ae-client -- --units 0 --camera 4096,4096,450,0.6,0.45   # the river and its causeway: waves, glints, foam (O: water)
cargo run --release -p ae-client -- --units 0 --camera 3100,2684,900,0.6,0.45   # mesas casting the sun's shadows (H: shadows)
cargo run --release -p ae-client -- --msaa 4                            # 4x MSAA on the terrain's and the units' edges (1, 2, 4 or 8; default 1: none)
cargo run --release -p ae-client -- --battle --sun-lux 500 --sky-lux 500 --ev100 12.5 --bloom 0.8   # night: dim sun and sky (lux; defaults 100,000 and 10,000), manual exposure, stronger bloom (default 0.3)
cargo run --release -p ae-client -- --battle --sun-angle 0               # hard shadows: a point sun (default 5 degrees across; up to 30)
cargo run --release -p ae-client -- --battle --shadow-blend 0.5          # the units' shadows blend two levels over half of each level's step (0.01 to 1; default 0.125)
cargo run --release -p ae-client -- --battle                             # 10,000 a side on one bank of the river, 3.1 km apart, both bots, both armies in view
cargo run --release -p ae-client -- --battle --msaa 4 --set tone.compensation=0.5  # half a stop brighter with automatic exposure
cargo run --release -p ae-client -- --battle2                            # as --battle, the bases on either side of the causeway over the river
cargo run --release -p ae-client -- --battle2 --crater-scale 10          # killed units' craters 10 times as deep (the second game parameter's crater bits; 0.01 to 655.35, default 1)
cargo run --release -p ae-client -- --battle --unit-lod-pixels 0         # every unit at its full model (default 2: a coarser level where its error covers at most 2 px; L tints the levels)
cargo run --release -p ae-client -- --battle --unit-lod-budget 1         # also a coarser level while the finer one has more than 1 triangle a pixel of the unit's box (default 0: none)
cargo run --release -p ae-client -- --battle --unit-min-pixels 0         # units at their own size at any distance (default 1: a unit smaller on screen is drawn 1 px across)
cargo run --release -p ae-client -- --battle --set icons.size=22 --set icons.counts=1   # larger icons, each group's count under it (default 16 px at 1080 high)
cargo run --release -p ae-client -- --battle --set icons.fade_start=1 --set icons.fade_end=0.6   # icons fade in from a unit as wide as its icon; the unit gives way at 0.6 (defaults 0.5, 0.3)
cargo run --release -p ae-client -- --battle --set icons.spacing=2 --set icons.delay=0.3   # groups twice as far apart, changed 0.3 s after a zoom (icons.group=0: an icon a unit; icons.steps=1: at each step)
cargo run --release -p ae-client -- --battle --units 10000 --set icons.crowd=0   # every icon is moved off those of its side's other roles it overlaps (default 8: one with more than 8 of them around it stays in place; icons.few=1000: none stays with no more icons than that)
cargo run --release -p ae-client -- --battle --units 10000 --prepare-early never   # every frame waits for its slot before it prepares, and the swapchain has an image fewer (default tick: a frame that takes a new sim tick prepares first; always: every frame)
cargo run --release -p ae-client -- --battle --set icons=0               # no icons: every unit drawn at every distance
cargo run --release -p ae-client -- --battle --ticks 0 --capture-seconds 8 --capture-zoom 3000,zoom --capture zoom.ppm   # every frame of a zoom out to 3 km and back, into zoom/ (3000,zoom,90: and a turn of 90 degrees)
cargo run --release -p ae-client -- --battle --units 300 --ticks 2300 --camera 3140,2084,120,0.6,0.35 --capture-seconds 2 --capture mechs.ppm   # the mechs running, aiming their arms and firing, close up
AE_CHANNEL_STATS=10 cargo run --release -p ae-client -- --battle --seconds 120   # also each channel's turns every 10 s: waits, holds, buffer bytes (PLAN.md § Events and effects redesign)
AE_PAR_STATS=1650-2050 cargo run --release -p ae-client -- --battle --seconds 100   # parallel sections per call site and each thread group's CPU and CPU wait over ticks 1,650-2,050 (PLAN.md § Parallel sections and thread pools measured)
AE_PAR_STATS=0-9000,1500 cargo run --release -p ae-client -- --battle2 --sim-speed max --seconds 420   # the same every 1,500 ticks, the sim as fast as it runs (--sim-speed X|max: the starting speed; +/- change it)
./target/release/ae-headless --game skirmish --content games/skirmish/content --nav water --map-cells 2560 --teams 2 --units 268435456 --param-hi 2560014 --ticks 2400 --workers 8 --script bot --record battle.aerp   # a 10,000-a-side bot battle as a replay, on the generated water map
./target/release/ae-headless --game skirmish --content games/skirmish/content --workers 8 --replay battle.aerp --verify --par-stats   # replayed: every checkpoint checked, with the parallel sections and nav's counts (a fixed load to compare changes on)
cargo run --release -p ae-client -- --units 0 --camera 1500,1500,350,0.6,0.45 --explode 12 --capture boom.ppm   # explosions, a second in
cargo run --release -p ae-client -- --water-quality refract                # a water tier: off|m7|reflect|refract|full (default full); --water-reflection half|full
cargo run --release -p ae-client -- --particles-half --no-decals         # particles at half resolution, no scorch marks (--scars generated: the engine's own mark)
cargo run --release -p ae-client -- --particle-blend sorted              # particles sorted back to front instead of the tile-binned packets (the default; --no-particle-checkerboard: the packets shade every pixel)
cargo run --release -p ae-client -- --record-threads 4                   # record render passes on several threads
cargo run --release -p ae-client -- --probe-display                      # the display's HDR state and the surface's colour spaces, then exit
cargo run --release -p ae-client -- --no-audio                           # no sound device (without one, the client warns once and runs silent)
cargo run --release -p ae-client -- --audio speakers --listener 0.3      # panned rather than binaural; the listener 30% of the way from the eye to the focus
AE_AUDIO_STATS=10 cargo run --release -p ae-client -- --battle --volume 0   # also what the mixer's frames cost every 10 s: times, hrtf calls, voices, steals, underruns (PLAN.md § Step 9 progress)
cargo run -p ae-tool -- sounds                                           # each sound's level at a range of camera distances (docs/sound-for-designers.md)
cargo run -p ae-tool -- music                                            # check the sets of music and list each one's calm, battle, victory and defeat tracks
cargo run --release -p ae-client -- --music metal/alexander_nakarada               # the music's set at the start, a directory in the content's audio/music (electronic by default), or off (the HUD's Music dropdown changes it)
cargo run --release -p ae_audio --example mix_cost   # the mixer's cost by voice count, with no device (a benchmark: an idle machine)
cargo run --release -p ae-client -- --volume 0.5 --volume-ui 0.3         # master and bus volumes at the start, 0 to 1 (also --volume-world, --volume-music); the HUD's General, Battle and Music levers change them
cargo run --release -p ae-client -- --working-space bt2020               # light the scene in BT.2020 (SDR maps it back to BT.709; --display-gamut bt709|p3|bt2020 for HDR output)
cargo run --release -p ae-client -- --hdr auto                           # HDR10 when the surface offers it, else scRGB, else SDR (Ctrl+U toggles HDR/SDR)
cargo run --release -p ae-client -- --hdr hdr10 --paper-white 203 --peak 361   # force HDR10 with explicit levels (signal nits; KWin shows 203 at its 248)
cargo run --release -p ae-client -- --render-scale 0.67 --sharpen 0.5   # render at 2/3 size per axis, NIS upscale, then CAS sharpening 0.5 (above 1, up to 2: supersample)
cargo run --release -p ae-client -- --sharpen 0.4                         # native resolution, CAS sharpening
cargo test --release -p ae_services --test ground_feed                   # publishing the craters' ground versions leaves the digest unchanged; each version taken is the world's ground
AE_VK_VALIDATION=1 cargo run --release -p ae-client -- --seconds 8 --exercise   # resize/minimize cycle
```

Set `AE_BENCH_MACHINE` on a dedicated benchmark machine so wall times are only ever compared against
results from the same machine; deterministic counters are compared everywhere.

## Text

Text uses installed fonts. On Linux, the default font discovery build uses Fontconfig.
Application code can register bundled fonts through `ae_text::TextSystem::fonts`, retain a Parley
layout for measurement or rewrapping, and append it to a glyph atlas for drawing. The optional
`ae_text/complex-scripts` feature enables dictionary-based line breaking. The Vulkan renderer
uploads an immutable atlas and accepts either a screen transform or a world-plane projection
(`parley_text_renders_in_screen_and_world_space` in `ae_render`'s GPU tests draws both, in MSDF).

## Writing a game's UI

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
  rows' ids are new; the module is not restarted), `Players { players }` in a network game (each
  player's and spectator's connection, ping, load and lag), `View { tick }` for each published observer view,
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
belongs to the module: a click selects the own unit whose volume (a box around its model, tilted
with it) the click's ray meets first, else the nearest within 24 px; a drag selects own units
whose volume's centre is in the box it draws, and Shift adds to the selection; the panel counts the selected units. The right button
is the module's too: a click orders the selection onto the enemy under the cursor, to guard the own
unit there, or to the ground point (Ctrl: a fight), and a drag draws a line the selection stands
along. A, F, M, P and G arm attack, fight, move, patrol and guard for the left button (a drag with
attack armed takes the enemies in its circle), S stops, H holds position; Shift queues, Space puts
the order first. The command card at the bottom does the same and sets the fire state. The
selection's queues are drawn over the scene (every own unit's while Shift is held), with the places
a drawn line will give and a ring where an order was given. The middle drag turns the camera. Launch with `--observer 1` to see the other team's view.

Skirmish's documents are [`games/skirmish/content/ui/`](games/skirmish/content/ui/) and its UI
half is [`client/skirmish/src/ui.rs`](client/skirmish/src/ui.rs). The client builds the module
when it launches the game from source. Capture the HUD offscreen with the same command.

```sh
cargo run --release -p ae-client -- \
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
the scene half draws it (selected units lightened halfway to white), and a right-click order carries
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

The arrows and the screen's edge (the pointer within 3 px of it) pan, the wheel zooms (the distance
glides to each notch's, closing by a factor e every 0.1 s, and notches add up; at the closest
distance, looking down, further notches in lower a raised orbit point to the ground), middle-drag
orbits and tilts, Ctrl+Left/Right orbit, Ctrl+Up/Down tilt, Page Up/Page Down raise and lower the
orbit point (Home returns it to the ground), shift moves faster;
the camera stays 4 m over the ground and rises for a hill before a zoom reaches it, tilting by at
most 20 degrees per doubling of the distance, and before a held pan or orbit does; the orbit point
glides to the height of the ground it pans over in about 0.8 s;
`+`/`-` sim speed, Pause pauses the sim and the animation clocks, `[`/`]` terrain detail. The
engine's letter keys take Ctrl (plain letters are the game's orders): Ctrl+T wireframe, Ctrl+L
colour by LOD depth, Ctrl+G fog, Ctrl+C freeze the LOD, Ctrl+P print the camera (as `--camera`, at
the distance the zoom glides to), Ctrl+V v-sync, Ctrl+N render module flag 0, Ctrl+M tileset,
Ctrl+B blend weights, Ctrl+O water, Ctrl+H shadows, Ctrl+Z bloom, Ctrl+X explosion under the mouse,
**Ctrl+U HDR/SDR**; K the fog of war's look (the module's: today's, A, B, C, D, the default;
`--set fog.look=b`), **F8 GPU profiling**, Esc quits (or, while a UI text field has focus, leaves
it).

F8 (or `--gpu-profile` at start; off by default, and off costs nothing: no query pools, no
queries) times every pass and every draw and dispatch, each with a pipeline-statistics query. The
title shows the GPU total and the three costliest passes. Ctrl+P prints the camera line and then the
last 2 s of frames (at most 240; it starts over at a rebake and at each F8) as a table: each pass
(`pass/<name>`, as the bench names it), costliest first, with its median and max GPU time, its
share of the total and its counters (input-assembly vertices and primitives, vertex, clipped,
fragment and compute invocations), and under it each shader (pipeline) it ran, summed per frame
over its draws, with the time per invocation of its busiest stage. The header gives the extent,
encoding, present mode, unit count, frames and queries a frame; with v-sync on, a line says FIFO
lowers the GPU's clocks and inflates the times (V turns it off). The timestamps around each draw
may make the GPU finish it before the next starts, so these times may run higher than the
bench's (not measured).
`--capture FILE --gpu-profile` prints the same table for the captured frames. With
`AE_GPU_FRAMES=CSV` it also writes each captured frame's pass times (a row a frame, a column a
pass), and `AE_CAPTURE_MOTION=pan|fast|zoom` moves the camera from the 160th frame on: east by
0.9 or 2.5 times its distance every 60 frames, or in to a third of its distance over 40 frames and
back out.

`--capture` always writes the SDR readback (the offscreen path), so a capture shows neither the HDR
encoding nor the display's levels.

## Licence

Copyright 2026 the AssembleEngine authors. AssembleEngine and Skirmish are licensed under the Apache
License, Version 2.0 ([LICENSE](LICENSE)), and so is `ae_ecs`, in its own repository. A contribution
submitted to either is under the same licence, as its section 5 says, unless the contributor states
otherwise.

Third-party code and data keep their own licences: [THIRD_PARTY.md](THIRD_PARTY.md) lists what the
binaries carry, and models, tilesets, music and sounds have a `LICENSE.md` or `SOURCES.md` with them.
