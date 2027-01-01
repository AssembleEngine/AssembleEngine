# AssembleEngine — architecture, drawn

Five readings, each a level deeper. Start at the top, stop where the question is answered.

| Level | Answers | Section |
|---|---|---|
| L0 | What are the moving parts, and which of them own truth? | [The engine as five layers](#l0--the-engine-as-five-layers) |
| L1 | What runs on what thread, and when? | [Units of execution](#l1--units-of-execution) |
| L2 | What happens inside one tick / one frame? | [The tick](#l2--one-tick), [one frame](#l2--one-frame) |
| L2 | How does each system work? | [Per-system](#l2--per-system) |
| L3 | Which crate sits on which? | [Crate map](#l3--crate-map) |

The prose plan is in [PLAN.md](PLAN.md); measured numbers are in
[../spikes/README.md](../spikes/README.md) and the progress sections of PLAN.md. This file only
describes structure.

---

## L0 — the engine as five layers

```
┌──────────────────────────────────────────────────────────────────────────┐
│ CONTENT        .aemap · defs/*.json · game.wasm · render.wasm            │
│ (hashed)       material tilesets · shaders · decals · replays            │
└───────────────────────────────────┬──────────────────────────────────────┘
                                    │ ae_vfs: mounts, dependency order, hash
┌───────────────────────────────────▾──────────────────────────────────────┐
│ SESSION        ae-client · ae-headless · ae-relay                        │
│                one world per game, N observers, N players                │
└───────────────────────────────────┬──────────────────────────────────────┘
                                    │ TickBundle { tick, commands }
┌───────────────────────────────────▾──────────────────────────────────────┐
│ SIM            ae_sim::Runtime — the only authoritative state            │
│ (30 Hz)        layered schedule · WASM systems ∥ native host services    │
│                deferred commands · typed events · xxh3 digest            │
│                module and host systems read/write the same columns       │
└───────────────────────────────────┼──────────────────────────────────────┘
                                    │ after each tick, outside it:
                                    │ the game's stream systems
┌───────────────────────────────────▾──────────────────────────────────────┐
│ STREAM         Runtime::stream — per observer, the game decides          │
│ (per tick)     the sim's Visibility → rows into the render world (W)     │
└───────────────────────────────────┬──────────────────────────────────────┘
                                    │ R in the client module's memory, camera
┌───────────────────────────────────▾──────────────────────────────────────┐
│ RENDER         ae_framegraph + ae_render — Vulkan 1.3, own thread        │
│ (~free-run)    the game's render module draws; the host bakes, executes  │
└──────────────────────────────────────────────────────────────────────────┘
```

Three rules explain most of the code:

1. **One world is authoritative.** Only the sim's columns are hashed, saved and replayed. Views,
   render state, UI and AI are derived and may be stale, filtered or absent.
2. **Guest code never sees the ECS.** Game logic is WASM over `ae_abi`; the ECS (`ae_ecs`) lives
   behind `ae_store`. Native services are host systems in the same schedule, ordered by the same read/write
   declarations.
3. **Everything observable is derived from the schema.** The schema section in the module bytes
   drives the digest layout, saves, net codecs, catalogue validation, view classes and editor hints.
   There are no hard-coded component names in the engine.

---

## L1 — units of execution

| Thread | Owns | Never does |
|---|---|---|
| main (SDL3) | window, pumping SDL's events (sent on to the render thread over a channel), the window's HDR state, vsync, the title | touch world state, run game code |
| sim pool (`sim-pool-N`, rayon, one thread per sim worker) | all a tick runs: one thread leads it (prepare, dispatch, merge, apply, digest), the others stay awake meanwhile and take the layers' WASM jobs, each with a wasmtime instance of its own over one shared memory, and the host systems' parallel sections (nav's steering, avoidance and collision, ground sampling, sensor stamping, shot rays) | wait for the renderer; touch rows outside a job's range; change results by thread count |
| nav job pool (`nav-worker-N`, rayon) | flow-field builds, hierarchy repairs with their parallel steps, freeing the hierarchies nav has replaced | change results by thread count |
| loading threads (`load-N`, one per CPU) | compiling WASM modules (wasmtime), the water's detail maps; they end with the work | run a tick's work |
| render thread | the client step (input routing, the camera, the game's client module: its HUD half, then its scene half), RmlUi, frame graph bake, recording, submit | wait for a tick |
| `render-ahead` (client) | the client module's work on each new tick before the render thread takes it (`ae_render_ahead`: Skirmish's unit feed, poses, HUD view, movement hum), in a second instance of the module over the same memory; asleep between ticks | draw, touch the HUD or the module's thread locals, run in a capture, a bench or the effect editor |
| sim thread (client) | `Runtime::tick_with` at game rate, asleep while the pool runs the tick; in a network game also the connection (`ae_net_client::Session`), each bundle run when this client's clock says it is due (`ae_net::playout`) | block the window |
| ground thread (client) | the ground version shown: takes nav's latest version and its rects (`GroundOut`), each tick one comes → texture regions, and makes it the source's ground (camera, picks) | affect the digest, wait on the sim |
| audio loader (client) | reading and decoding sounds, building the `hrtf` processor, freeing what the mixer retired | run the mixer |
| `audio-music` (client) | decoding the playlists that play, up to 2 s ahead of the mixer, and freeing the rings it let go of; asleep while nothing plays | run the mixer |
| audio callback (client, SDL's) | the mixer (`ae_audio::mix`) | lock or wait |
| `wasm-epoch` (client) | advancing the client modules' wasmtime epoch every 100 ms, by which a hung call is stopped | run module code |
| `sim-watch` | once a second, the guest call each sim worker is in; one that does not return for 10 s is named on stderr and the process aborts (`ae_sim::watch`) | stop a call, change a result |
| module watch (client) | reading a client module's `.wasm` file again when it changes (`ae-tool build --watch` writes it) | build it, swap a broken one in |
| `ae-record-N` (rayon, only with `--record-threads` above 1) | recording render passes in parallel | submit |

```
 sim thread     [ tick t ]   [ tick t+1 ]   [ tick t+2 ]   ──────▸ 30 Hz, fixed step
                     │            │              │
                     └────────────┴──────────────┴──▸ capture ─▸ view build ──┐
                                                                              │
 render-ahead   ◂─────────────────────────────────────────────────────────────┤  the tick's work on the units
                                                                              │
 render thread  ◂─────────────────────────────────────────────────────────────┘  free-running frame loop
                     each frame: interpolate the previous → latest transform
```

**Cores.** Each thread says what it does (`ae_threads::place`), and on Linux that decides which
cores it may use. On a machine with fast and efficient cores (told apart by the kernel's
`cpu_capacity`) the sim's threads and the render threads keep to the fast ones; nav's jobs, the
ground thread, the audio loader, `wasm-epoch` and `sim-watch` to the efficient ones. The main
thread and SDL's audio callback are not placed. Where all cores are alike, each sim pool thread
gets a core of its own, and the render threads and nav's jobs share the rest, if the pool leaves
three cores or more; with fewer left nothing is placed. `AE_PLACE` (`class`, `cores`, `off`)
overrides this. Two processes get the same cores, so sims run side by side need `AE_PLACE=off`.

**Startup.** No program that runs a game builds it. The sim, client and menu modules are under
`target/`, where the programs' build scripts (`ae_modules::build_with_program`, so `cargo build` and
`cargo run`) or `ae-tool build` (`cargo game`) wrote them, and a package has its own. The client looks for all three
before it opens a window, and its main thread reads them (`ae_sim::build::built_game`,
`ae_render::module::built`; how old each is goes to stderr) before it starts the sim thread. The sim thread
builds its world, then waits until the render thread has presented its first frame, so the battle
does not run ahead unseen; a rematch does not wait. Every phase prints a `[startup]` line on
stderr with its end and its length (`ae_render::startup`; not with `--capture`). Most of a cold
start is the first frame's pipelines; the device makes each pipeline through a cache file of its
own in `~/.cache/assemble-engine/pipelines/` (`GpuDevice::with_pipeline_cache`), and the files
used least recently go past 64 MB (`evict_pipeline_files`, after the first frame). The client
module's compiled code is kept in `~/.cache/assemble-engine/wasm/` by wasmtime's cache
(`ae_render::module::keep_compiled_on_disk`); the sim's module is compiled at every start. Tests
use no files.

**From match to match.** The window, its Vulkan instance and one Vulkan device last for the whole
run (`ae_render::thread::WindowGpu`). The start menu and each match have a render thread of their
own, which makes its swapchain, pipelines and scene anew: it takes the device, and puts it back
when it ended well. After an error, a lost device or a hang the next one makes a new device. One
device is kept because destroying a second one was slow: with NVIDIA 620.85.02 on an RTX 3060 Ti,
`vkDestroyDevice` of the second device that presented to a fullscreen window took 12 to 16 s, and
leaving, loading and quitting a match each waited for it. With one device (fullscreen, 6 units,
one run), leaving took 0.6 to 0.8 s until the start menu showed, loading 2.7 s until the save was
restored, and quitting 0.6 s. The ends of a match print `[startup]` lines too (`end: …`).

Nothing in the render path can stall a tick: the renderer reads the last published capture and
interpolates unit positions and rotations between the two ticks. Position uses linear
interpolation. Whole-unit rotation and bone rotations between tick poses use shortest-arc
spherical linear interpolation (SLERP), with normalized linear interpolation for nearby rotations.

---

## L2 — one tick

```
tick_with(bundle)
  │
  ├─ 1  bundle check: every command must be a declared command event with the
  │     exact size; key = { system: u32::MAX, range: player, seq }
  │     bad ones are dropped and counted — identically on every peer
  │
  ├─ 2  for each schedule layer ◂───────────────────────────────────────────┐
  │      │                                                                  │
  │      ├─ prepare()                                                       │
  │      │    ├─ query → WorkRange[]  (row chunks of `range_rows`)          │
  │      │    ├─ copy unseen events for this layer into guest staging       │
  │      │    └─ jobs: Parallel → one job per range                         │
  │      │            Serial   → one job for all ranges                     │
  │      │            rows < parallel_min_rows → one job anyway             │
  │      │                                                                  │
  │      ├─ run:   crew.run(batch)  ∥  run_hosts(jobs)                      │
  │      │         N instances, private stacks + TLS, one shared memory     │
  │      │         hosts touch only rows no module system of the layer      │
  │      │         writes — so the overlap is sound, not lucky              │
  │      │                                                                  │
  │      ├─ merge: commands sorted by { system, range, seq }                │
  │      │         events by runs, in the same key order; a duplicate key   │
  │      │         is a hard error (it would mean a range ran twice)        │
  │      │                                                                  │
  │      ├─ apply: structural commands, serially, in merged order           │
  │      │                                                                  │
  │      └─ events: append to the store; readers mark their seen offset ────┘
  │
  ├─ 3  events.prune(); tick += 1
  │
  └─ 4  stats: fuel per system, host ns, prepare/apply ns, command and event
        counts — the deterministic counters benches compare
```

**Why layers exist.** `ae_sim::schedule::compute` turns each system's declared reads and writes
into conflict edges, then greedily packs systems into layers. Consecutive systems in one layer
never conflict, so they can run at once. Order *inside* a layer is still fixed (`position`), because
that is what keys the commands and events; the parallel speedup never changes the bytes.

A real schedule, from `games/skirmish`:

```
schedule!(host(map_starts), host(map_props), start, place_props, produce, host(catalog_spawn), host(ground),
          host(nav_obstacles), host(nav), crush, trodden, crushed_wrecks, host(ground_units), host(ground_fixed),
          fly, host(cover), host(spatial), settle, settle_wrecks, scan, incoming, sort_seen, guide, host(shots),
          mount, engage, issue, orders, pilots, patrol, face, acquire, air_acquire, scripts, buildings, burning_props,
          thin_wrecks, wreck_scripts, held, animate, bones, impacts, fire, drop_bombs, beam_aims, beams, shoot_down,
          on_hit, on_hit_props, on_hit_wrecks, craters, blasts, census, judge, expire, fit_volumes, host(sensors), view_rows, view_props, view_wrecks,
          view_bones, view_shots, view_beams, view_fx, view_fx_lasting, view_singles)
```

`ae-headless` prints the 32 layers it packs into:

```
map_starts map_props ground bones expire | start place_props | produce | catalog_spawn
  | nav_obstacles mount census | nav engage | crush trodden crushed_wrecks ground_units | ground_fixed
  | fly | cover settle_wrecks scan issue | spatial incoming | settle sort_seen | guide orders
  | shots pilots | patrol judge | face | acquire | air_acquire | scripts | buildings
  | burning_props impacts | thin_wrecks | wreck_scripts | held animate | fire fit_volumes | drop_bombs
  | beam_aims | beams | shoot_down on_hit craters | on_hit_props blasts | on_hit_wrecks | sensors
```

`start` reads the `MapStart` events `map_starts` emits, so it waits a layer; `bones` (it reads only `BoneAnim`, and despawns the released
custom bones whose fade has ended) shares the first, as does `expire` (it reads only `Expires`, and despawns the lasting
effects whose time is up). `host(ground)` reads the terrain edit and crater events, so it
runs in the first layer (it commits the edits to the world's ground store and carries the store's digest as its part;
a map's hard ground is dug less); `nav` runs after it by an explicit `after` edge, since it queues the patch `ground` hands it.
`place_props` spawns the map's props from the `MapProp` events of `map_props`. `nav_obstacles` reads the `Obstacle`
rows, after the systems that spawn rows with a `Position`, and hands them to `nav` the same way; `crush` fells those `nav`
says a unit went through. `host(cover)` gathers the `Cover` rows (the rocks) for `host(spatial)`, which runs after it by an
edge like `ground`'s. `settle` runs after `host(spatial)` by an edge too, as it casts rays at the ground the tick's events made: the props
there sink and lean with it.
`ground_units` writes each unit's `Ground` (the height and normal under it) after `nav` moves the
units (an `after` edge; it reads the positions nav writes), and `ground_fixed` the buildings'
(rows without a `NavAgent`), after `ground_units` since both write `Ground`. `face` reads
`Ground` (it stands each unit on it), so it follows both. `host(spatial)` reads `Ground`,
`Orientation` and `Volume` (each row's solid for the `spatial:rays` query), so it follows
`ground_fixed` and comes before `face` and `fit_volumes`, which write the other two; it also runs
after `host(ground)` by an `after` edge declared only where the module schedules `ground`. `issue` (it reads the order streams and the rows' `Team`, `Position`, `Body` and `Queue`, and emits a `UnitOrder` per unit) lands as soon as nav has moved the units; `orders`, which reads those, follows it. `orders` and `acquire` read what `scan`
and `sort_seen` make (`acquire` also asks `spatial:rays`, for a slot that gave up on a target or one that shoots at shots), and `acquire` writes `Weapons` and `Callins` as `face` does, so it comes
after `face`. `fit_volumes` (each unfitted `Volume` fitted to its model) reads `Layers`, which
`animate` writes, so it lands beside `fire`. `animate` folds the
`AnimCmd` events that `face` and the scripts emit into `Layers` and the bone entities
(docs/animation.md), so it follows `scripts`. `mount` fills a new unit's weapon slots (`Arms`)
from its `Loadout` after `catalog_spawn` creates it, and `engage` writes each unit's `Engage`
from its hooks before `orders` reads it. `fire` asks `host(spatial)`'s build of the tick for each
shot's line of fire and first hit (`spatial:rays`); for a unit whose line is blocked it finds a place
to shoot from and leaves it in `Seek`, which `orders` sends the unit to the next tick. The aircraft go beside
the units of the ground: `fly` moves them (it follows `ground_fixed`, whose height of the ground under them it
replaces in `Ground` with the height they fly at, so everything after it finds them in the air), `pilots` takes
their orders as `orders` does the others' and asks for the next tick's flight, `air_acquire` aims their guns
within each one's cone and `drop_bombs` lets go of bombs after `fire`. The match is a singleton, a value of the world and of no
entity: `start` sets it, `orders` reads the bases in it, and `judge`, which writes the winner into it, comes after. A weapon whose shots fly
(`ae_sdk::shots`) spawns a `Shot` row instead: from the next tick on `host(shots)` steps it and sweeps the step through `host(spatial)`'s build,
and `impacts` (over the shots' rows) puts those whose flight ended (`ShotImpact`) into their next
phase, or turns them into explosions and despawns their rows. Before that, `incoming` reads the
shots in flight for what they will do to their targets and for those that can be shot down,
`sort_seen` adds both to what `acquire` searches, and `guide` turns the shots that steer.
A beam is a `Beam` row: after `fire`, `beam_aims` (over the units) sends each one that is on its muzzle and
target point, and `beams` (over the beams) turns it, casts its ray and emits its `Explosion`s and craters.
`shoot_down` (it reads the `Explosion`s and writes `Shot`) takes away those shot at. An instant weapon with an
`intercept` (the Heavy's machine gun) spawns a `Shot` row for its shots at shots only, with no `ShotLook`, so no client gets it:
the player sees the weapon's `trace`. `on_hit` and
`blasts` read the `Explosion` stream that `scripts` and `buildings` (a death's blast), `impacts`, `fire` and `beams` emit, as `on_hit_props` does for the props, so they come after it, and their input is still ordered by the merge key; `blasts` (row-less,
once a tick) shows each blast's effect and emits its crater, which `host(ground)` takes the next
tick, as it takes `craters`'. `on_hit` also emits a `Push` for each unit a blast shoves, which `host(nav)` takes the next tick. `host(nav)` and `host(spatial)` sit in the list like any
other system; only their body is Rust instead of WASM. `host(sensors)` asks to run
after everything listed before it, so it has the last layer and sees the world as the tick leaves it. The stream systems (`view_rows`, `view_bones`, `view_shots`, `view_beams`, `view_fx`, `view_fx_lasting`, `view_singles`) run outside the tick, so they are in no
layer.

**What makes it deterministic.** Fixed row ranges independent of worker count; no clock, random or
thread-count input to a system; merged command order by key; events in key order; native jobs
installed at a deterministic due tick in job-id order; f32 under strict rules (no FMA,
every float function through `ae_math`); a float operation that makes a NaN traps in WASM, and
`ae_math` aborts on a NaN result natively.

### Lower: the state a tick touches

```
ae_sim::World
  ├ world      ae_ecs world, one store; component columns in the guest's shared linear memory
  ├ queries    per system: ae_ecs query + stable term ids
  ├ applier    structural commands (spawn/despawn/add/remove), serial
  ├ events     EventStore: typed streams, per-reader seen marks, pruned per tick
  ├ tables     SchemaTables: component sizes, streams, emits, names, query ops
  ├ spatial    SpatialIndex, replaced only in the spatial system's own layer
  ├ hosts      Box<dyn HostSystem> per scheduled host system
  └ tick, param
```

```
guest linear memory: 1 GiB at creation, up to 4 GiB
  ├─ module's part, up to module_pages (16 MiB)
  │    static data, instance 0's stack, a small region for wasi-libc's own malloc
  │    (ae-sdk's sbrk, served by the host: env.ae_sbrk, GuestHeap)
  ├─ page pool (ae_ecs::PagePool, 4 KiB pages; first fit, or the top, which grows the memory)
  │    the guest heap: ae-sdk's dlmalloc over env.ae_pages_alloc / ae_pages_free (GuestPages,
  │      no cap unless guest_heap_limit)
  │    event staging, script slots, instances 1..N's shadow stacks and TLS, worker scratch
  │    every live world's component columns (pages of 1024 rows; small pages split buddy-style)
  └─ last page, unused
```

The pool is why guest systems can write columns in place: `ae_ecs` keeps its entity index,
archetypes, queries and entity columns on the host heap, but its component columns land in memory
the guest can address. One pool per runtime, shared by its worlds and the guest heap; addresses
depend on what took pages before, and no result may depend on one. Untouched pages of the memory
take no physical memory on Linux and macOS.

---

## L2 — one frame

```
 client module (WASM, client/skirmish)      host (ae_render::scene)
 ─────────────────────────────────────      ───────────────────────
 declare(target, settings) ──▸ ae_render_abi ──▸ ModuleScene::describe
   graph: resources (Transient, State,          decode the graph, check every
   Upload, Engine inputs), passes with          resource's class, refuse tail names
   roles; the module table: pipelines,          append the tail (UI, encode,
   samplers, assets, clears                     present or readback)
                                                build pipelines, samplers, State and
                                                Upload resources, load assets
                                            │
                                            ▼  on load, reload, resize, display change
                                            ae_framegraph
                                             bake → barriers; rebake only when signature() changes
                                            │
                                            ▼  every frame: the client step (play.rs)
 ae_ui_update(events) ◂──────────────────── queued input routed (the HUD first,
   HUD state, selection ──▸ commands ──▸    then the world: orders, camera);
                                            RmlUi applies them, lays the HUD out
                                            │
                                            ▼
 frame(FrameData) ◂──────────────────────── camera, time, tick, extent, flags
   update(): uploads, what runs             engine inputs refreshed (unit stream,
   each pass's callback records             vision, ground edits)
   its commands (Recorder)  ──▸ commands ──▸ replay.rs checks each command against the
                                             pass's declared accesses, then records it;
                                             a pass that recorded nothing is skipped
                                            │
                                            ▼
                                            frames in flight → submit → present
                                            │
                                            ▼
                                              Vulkan 1.3 GPU
```

The split is the point: **topology is declared once** (or when it changes), **commands are per
frame**. The module has two halves in one instance on the render thread, its HUD (`ae_ui_*`, through `ae-ui-sdk`) and
its scene (the render contract), which share its memory: the scene draws the HUD's selection from
the same state, with no trip through the sim or the unit stream. A second instance over the same memory does
the module's work on each new tick ahead of the frame that takes it (`crates/ae_render/src/module.rs`,
`SceneWasm::start_worker`; `docs/GAME_RENDERING.md` § Work on a tick before the frame). The game's module draws the whole scene; the engine keeps the device, the graph's bake and
execution, the tail, the loaders and the CPU work on the map (`docs/GAME_RENDERING.md` § The
boundary). The client loads `client/skirmish`, or the module `--client-module` names, and swaps it
while running when its sources change; a module that fails to declare or traps keeps the last good
graph.

What the module gets from the engine are the render world (the units the sim streamed for its
player, read as chunks of rows: `ae-render-sdk`'s `world`) and `Engine` inputs (`engine.ground.*`,
`engine.models.*`, `engine.decals.*`, `engine.water.*`, `engine.vision`, `engine.tileset.*`),
described and bound by the host. Its own data comes as `key=value` settings at declare time (the
client's render options: water tiers, particle blend, decal relief, tone) and as uploads each
frame.

[GAME_RENDERING.md](GAME_RENDERING.md#the-graph-of-a-real-game) has the picture of Skirmish's frame with
every water tier, in the baked order (made from `tests/golden/`; `ae-tool render-graph` writes the same).

### The output chain

The module's graph ends by writing `display` (RGBA16F, linear light in units of paper white, in the
working space, up to peak / paper white): Skirmish's tonemap writes it. The tail does the rest:

```
display ─▸ [ui composites into display, HDR] ─▸ encode ─▸ target ─▸ [ui, SDR] ─▸ present | readback
```

Only `encode` maps the display to the target: SDR goes to BT.709 (compressed when the working space
is wider) into the sRGB attachment; HDR compresses out-of-gamut colour toward the achromatic axis
when the output gamut is narrower, re-expresses it in the container's primaries, and stops values
at the display's peak before writing PQ (A2B10G10R10, BT.2020) or scRGB (RGBA16F). The levels
(`DisplayLevels {paper_white, peak}`) are signal nits, relative to the reference the swapchain's
image description carries (203 on Wayland), and the client applies them to the
`vkSetHdrMetadataEXT` call after every recreate. A change of format or colour space re-creates only
the tail; the module redeclares for the new display spec.

### The render contract (version 12)

`ae_render_abi::module` documents the exports. `declare` reads `DeclareInput` (the target, the
`DECLARE_*` flags, the display spec) and the settings, and returns the graph, the module table
(`ae_render_abi::table`) and the index table's size; the host fills the index table with the
global bindless indices of the graph's resources after each bake. A `State` or `Upload` image with storage
usage and more than one mip also gets a storage index per mip, a view of that mip alone
(`ae_render_abi::table::storage_mips`, the SDK's `Indices::storage_image_mip`), so a pass can
write each mip. `frame` reads `FrameData` and
returns the command words and the uploads (`ae_render_abi::commands`). Resource classes:
`Transient` (the graph's, may alias), `State` (kept from frame to frame, zeroed when made),
`Upload` (written by the module from its CPU side, one copy per frame in flight) and `Engine`.
Shaders use the bindless form (`sdk/ae-render-sdk/shaders/bindless.glsl`): the global set and a
128-byte push block. Version 7 adds the imports `ae_world` `parents` and `children` (the render
world's hierarchy) and `ae_model` `query` (a loaded model's bones, clips and tracks, which the
module packs into its clip table). Version 8 adds to `FrameData` the corners the terrain edits
since the last frame changed (`ground_edits`, at most 8 rectangles, more sent as the one around
them all) and the map's height range (`ground_range`), for the module's bakes over the ground.
Version 9 adds the sound imports, `ae_audio`: `sound`, `ready`, `length`, `submit` and `ended`
(`ae_render_abi::module::audio`). The module names its sound files and sends batches of commands
(`Play`, `Stop`, …) on voice handles it picks; the client hands each module instance its own sink
(`ae_render::module::AudioOut`, `AudioSink`), implemented over `ae_audio`, so `ae_render` does not
depend on it. Version 10 adds `ae_world` `single`: the frame's value of a singleton. Version 12 adds
`ae_audio` `playlist` and the command `Music`: a module defines its playlists and says which one plays; the
engine streams and fades them, outside the voices. Without a sink every `Play`'s handle ends at once. When the render thread stops
making frames (the window minimized; `RenderApp::frames_stopped`), the scene fades every voice of
its module out (`AudioSink::end_all`), as it does when the module traps. Its music stands still
until the module's next batch. A module may also export `ae_render_ahead` (the SDK's `scene_ahead!`), its work
on a tick ahead of the frame; `ae_world` `store` says which store the frame read is in, where the two
instances meet, and `go_on` lets the next tick's work begin. Both are additions that a module without them
does not see, so the version is still 12.

### Draw sources are data

```
 sim columns ──stream system──▸ W ──publish──▸ A (worked on ahead) ──▸ R (the module's memory)
                                                │
                         the module's feed: rows → instance attributes, poses
                                                │
                                     units.instances (an Upload buffer)
                                                │
                                    the module's units cull on the GPU
                                                │
                                    indirect draw, LOD by distance
```

A stream system gives each row a level (own, in sight, radar-only, hidden); the SDK's
`Run::stream_view` (game-side) picks the components whose view class shows at that level and sends
one batch of reservations and copies, which the engine checks and runs; the module reads R in
place and builds its
instance rows on a new tick only, then culls and draws on the GPU. Transforms arrive as previous
(the components' `.prev` shadows) + latest and are interpolated in the shader.

### Render-side subsystems

```
engine (ae_render)
  terrain: heights and materials (patched in place by terrain updates), the height range,
           material tilesets (loaded and mipped), edits from the client's ground thread
  units:   the render world's link (RenderLink), the model sets
  decals:  the atlas (Recoil's scars or the generated scorch mark), its relief cones
  water:   the caustic web, detail textures, the map's water look as settings

Skirmish's module (client/skirmish)
  terrain:   CBT/LEB subdivision ─▸ leaf buffer ─▸ draw, tileset blending, fog of war; the
             LOD's error pyramid (a compute build over the heights, again on the blocks an edit
             changes)
  units:     GPU cull, posing, the models (a placeholder for a class without one), the water's reflection and overlay
  shadows:   the hills' heightfield shadow at any distance (a compute bake over the heights,
             again where a terrain edit's shadow reaches); units into a virtual shadow map with
             cached pages in nested clipmaps, each receiver blending the two levels its pixel
             calls for; particles as coloured optical depth
  water:     M7, reflect, refract, waves (wave particles, shore bake), underwater volume
  particles: GPU simulation, sort, seven blends; decals over the terrain; lights and clusters
  post:      exposure, bloom, tonemap to display
```

---

## L2 — per-system

### Sim core (`ae_sim`)

| Module | Role |
|---|---|
| `runtime` | loads the module, builds the world, runs the tick loop |
| `schema` | parses the schema section; component and field records |
| `schedule` | conflict edges → layers; cadences; host declarations |
| `crew`, `work` | worker instances, work ranges, job batches |
| `command` | deferred structural commands, keyed and merged |
| `events` | a worker's log of a layer's events; typed streams, a cursor per reader, seen events dropped at tick end |
| `host` | `HostPlugin` / `HostSystem` traits, `HostCtx` |
| `imports` | the guest's import surface (queries, columns, emit, spawn, spatial) |
| `digest` | xxh3-128 per row, merged order-independently |
| `input` | `TickBundle`, the same type the net and replays carry |

Cadences: `EveryTick`, `Every { n, phase }`, `Staggered { n }` (row filter by
`entity_index % n`), `Once`. Cadence never changes results, only which ticks a system sees.

### ECS seam (`ae_store`)

```
declarations the engine uses          implementation
────────────────────────────          ──────────────
register_component ────────────────▸  backend: an ae_ecs World with one store (ae_ecs/,
create_query                            its own git repository)
for_each_chunk                        · component columns in pages of the runtime's page pool
spawn / set / remove / delete         · entity columns on the host heap (guests get a copy)
EntityId(u64) · ComponentId(u64)      · ae_ecs types never leave the crate; guests never see them
```

Component ids are the schema's stable ids.

### WASM boundary (`ae_wasm`, `ae_abi`, `sdk/`)

```
 module.wasm
 ├─ code         wasm32-wasip1-threads
 ├─ memory       imported env.memory  ← one SharedMemory for all instances
 └─ custom section "ae_schema"
      KIND_COMPONENT  id, size, align, flags, fields{id, offset, type, flags}
      KIND_SYSTEM     mode, cadence, terms{id, access}, emits, reads, after
      KIND_ORDER      system order (the linker's order is not trusted)
      KIND_DATA       named data for services, e.g. nav.classes
```

Host side: one `Store`/instance per worker, deterministic wasmtime config (a trap on every NaN made, from a patched wasmtime,
relaxed SIMD off, no clock/random imports), per-instance stack and TLS, trusted modules unmetered in
release (`ae_sim::watch` ends the process when a call does not return for 10 s), untrusted modules always fuelled and capped.

Guest side (`ae-sdk`): `#[derive(Component)]`, `#[system(read(..), write(..), emits(..))]`,
`schedule!(.., host(..), ..)`, typed column access, `Spawn`/`despawn`/`add`/`remove`, `emit`/`emit_all`,
`spatial_radius`, and engine components in `ae_sdk::nav` (feature `nav`).

### Native services

They are host systems: declared like a module system, ordered by the same conflict rules, merged
into the same command and event streams, and hashed as their own digest part.

**Navigation (`ae_nav` / `ae_services::nav`)**

```
 MoveOrder · OrderPoint · TerrainEdit · TerrainCrater · CostOverlay events
                     │
                     ▼
 ┌────────────────────────────────────────────────────────────────────┐
 │ ae_nav::NavService                                                 │
 │  commands ─▸ cohorts ─▸ stages   (abstract route: sectors/portals) │
 │      │                                                             │
 │      ├─ jobs      flow fields per (sector, region); prefetch ahead │
 │      ├─          terrain edits queued, repaired on the due tick    │
 │      ├─ contexts  destination contexts for stages                  │
 │      ├─ steer     field lookup + look-ahead walk + slot assignment │
 │      ├─ avoidance ORCA against k nearest                           │
 │      ├─ physics   integrate + collision response                   │
 │      ├─ progress  arrive / settle / give up → NavMode.mode         │
 │      └─ statuses  CommandStatus updates                            │
 └──────┬─────────────────────────────────────────────────────────────┘
        │ Position / Body / NavAgent / NavMode rows, read and written in place
        ▼
   Position.x/y · Body.vx/vy · NavMode.mode · NavRepaired · service digest part
```

Movement classes (declared by the game with `movement_classes!`) decide passability, speed and
depth handling: land, ship, hovercraft, amphibious, fording. Nav's terrain holds its ground (bed,
blocked, material, the water level) as an `ae_ground` version on copy-on-write 64 × 64 pages and
its traversal costs as flat arrays, so a copy of the terrain shares every page no edit wrote.
Terrain edits bump a version. The service commits a patch's ground when it is queued
(`queue_update` with the ground after it: in the sim, the nav plugin's `ground` host system, which
runs before `nav`, turns the tick's `TerrainEdit` and `TerrainCrater` events into the patch,
commits it to the world's `GroundStore`, which the plugin builds from the start ground and whose
digest is the world's `(host ground)` part, and hands `nav` the patch with that version;
standalone, the service commits into its own), and the repair
takes the ground pinned for its last patch, applying only the costs on the worker. With a
`GroundOut` (`NavPlugin::ground`) the `ground` host system publishes each commit that changed the
ground the tick it commits it: the version, shared, and its dirty rects; the client's ground
thread takes the latest. The client makes the map's start terrain once and gives the same
`Arc` to the sim (`NavPlugin::terrain`, any map kind) and to its render source. The service
repairs paths for the edits of up to 2 s at once (`REPAIR_EVERY_MS`), moves buried units out, and emits
`NavRepaired` when the repair lands.

What stands in units' way is rows too: `host(nav_obstacles)` gives the service every `Position` with an
`Obstacle` (a capsule on the ground and a strength), when one came, went or changed (`ae_nav::obstacles`). One whose strength
is under the unit's class's `crush` gives way, and nav emits `Crushed` for it; any other is solid: collision pushes
bodies out of it, avoidance takes the nearest five as constraints the other units' give way to, and routes keep out of the cells where the class does
not fit (the passability grid, with the repair that also lands terrain edits). One that **lets out** (`lets_out`, Skirmish's factories) is solid as
any other, but a unit added inside it gets a pass (`ae_nav::collision::Pass`): the push, avoidance and crushing leave that obstacle out for it and its
routes start outside, until it is clear of it.

After `nav`, the plugin's `ground_units` and `ground_fixed` give every body its `Ground`: the
height and normal of what it stands on, sampled on the store's current version as the client
module draws the terrain (`ae_ground::sample`: the stored heights of the cell's four corners, filtered
bilinearly; their stored slopes filtered the same way), in the sim's float
rules, in slices of 512 rows on the nav service's pool (a row's sample is its own, so the split
changes no bit). A surface mover's (by its movement class) is the water level, flat, where the water covers
the bed. Skirmish's `face` tilts each unit on it by the unit's `Upright` (0 to 1: up becomes
`normalize(lerp(up, normal, 1 − u))`), and `bone_world` measures bone heights from its `y`, so
aims cross real height differences. Units tilt and aim on this committed ground while nav moves
them on its repaired one.

**Spatial index (`ae_spatial` / `ae_services::spatial`)**

```
 every Body ──▸ uniform grid, rebuilt each run
                   │
                   ├─ radius(circle, n)    ─┐
                   ├─ boxes(rect, n)        ├─▸ hit streams to guest systems
                   ├─ nearest(x, y, k)      │   (table order, row order)
                   └─ sweep(segment)       ─┘

 every Body with Ground + Volume ──▸ solids grid (Orientation turns each); a dying one only with
                   │                             `volume::WHILE_DYING` (an aircraft that falls)
                   └─ spatial:rays (ae_query) ─▸ first hit per ray: unit, cover, ground
                                                 (ae_ground::ray::march) or water
 every Cover (host(cover)) ──▸ a solids grid of its own, made anew when one comes or goes
```

Items are in query order, so hits are a function of world state only. A system that wants this
tick's positions declares `after(spatial)`. The rays test each unit's exact volume
(`ae_spatial::solid`: sphere, box, cylinder, ellipsoid, turned and tilted) and march the ground
version `host(ground)` committed this tick; ties go by `(toi, kind, entity)`.

**Sensors and what each player sees (`ae_sensors`, `host(sensors)`, stream systems)**

Each side's visibility is the sim's: the game's singleton `Visibility` (`ae_sdk::vision`) has, for
every allyteam, one bitmap of the map's 32 m cells per flag, in the digest like any other value.
`IN_LOS`, `IN_RADAR` and `IN_SONAR` are the tick's; `PREV_LOS`, `PREV_RADAR` and `PREV_SONAR` are
every cell that ever had the flag (explored ground is `PREV_LOS`). Sonar is not stamped yet, so its
two stay empty. A system of the tick reads the last tick's with `single(Visibility)` and
`Visibility::at(ally, x, y)`. The type is of a fixed size, 640 × 640 cells (20,480 m) a side of
the match, about 600 KB for two; a smaller map uses the front of each bitmap, a bigger one is
refused when the world is made.

```
 tick, last layer
 ┌──────────────────┐  Position · Team.ally · Sensor.los/radar
 │ host(sensors)    │──────────────────▸ ae_sensors::Coverage (this tick's, a scratch)
 │ (host system)    │                         │ now: copied over; ever: or-ed in
 └──────────────────┘                         ▼
                        Visibility { grid, sides: [bitmaps per flag; ALLIES] }
        ┌─────────────────────────────────────┤
        │ after the tick:                     └─▸ ae-client's sim thread copies the observer's
        │ Runtime::stream(world, observer, ..)     bitmaps to the renderer (VisionFrame: the fog
        ▼                                          of war and radar's ground)
 ┌──────────────────────────────────────────────────────────────────┐
 │ the game's stream systems (Skirmish: games/skirmish/src/view.rs) │
 │   their ranges on the crew's workers; `serial` ones after them   │
 │   a level per row: OWN · SIGHT · RADAR · HIDDEN                  │
 │   RADAR rows' radar-class values, degraded (Position wobbled)    │
 │ ae-sdk Run::stream_view (game side)                              │
 │   reads the range's archetype table (RunDesc::stream_table:      │
 │     id, sim offset, size, declared view class per column)        │
 │   per level: the columns whose class shows (ae_sdk::shows),      │
 │     a reservation, one copy per run of rows per column           │
 │   one batch: ae_stream_submit                                    │
 └──────┬───────────────────────────────────────────────────────────┘
        ▼
 ┌──────────────────────────────────────────────────────────────────┐
 │ engine (ae_sim::stream)                                          │
 │ take, on the worker, in the call:                                │
 │   check: every row of every column once, sources in sim memory   │
 │   keep what the next range reuses (ids, the system's own values) │
 │ place, once every range ran, by (system, range, submit):         │
 │   reserve the rows of each component set in W's archetype        │
 │   memcpy(sim + src, W row, rows × size) on the crew's workers    │
 │   commit (ids non-zero, unique, index below 2^20)                │
 └──────┬───────────────────────────────────────────────────────────┘
        ▼
   W of the player's render world (R/A/M/W, ae_store::render)
```

**Catalogue spawning (`ae_services::catalog`)**

```
 SpawnRequest events ──▸ catalog_spawn (host, every tick)
                             │ ae_catalog::Catalog
                             │   def → components + field values
                             ▼
                        one entity per request, in event order
                        Position = request position, Team, Def
```

A missing def is skipped and counted, identically on every peer: the catalogue is part of the content
hash, so "missing" cannot differ between machines.

### Content (`ae_vfs`, `ae_catalog`, `ae_map`, `ae_model`)

```
 archive.zip / directory
        │
        ▼
 ae_vfs::Vfs — stack of mounts, later overrides earlier, file by file
        │      (an archive is mapped once; its stored files are read in place)
        │
        ├─ manifest.json ─▸ Library: name, version, kind, depends
        │                   resolves a mount order, dependencies first; the engine's
        │                   own packages (packages/: ae-standard, trees) need no naming
        ├─ content hash ──▸ session handshake, replay header, desync checks
        │
        ├─ defs/*.json ───▸ ae_catalog: extends / abstract, field by field
        │                   → component bytes, validated against the schema
        ├─ maps/*.aemap ──▸ ae_map: map.json (size, seed, water, types, starts)
        │                   height.png (16-bit, over a range) + types.png → nav terrain
        │                   (tint.ktx2, if any: the ground's colours, for the client)
        └─ models/*.aemodel ▸ ae_model: bones, joints, primitives, KTX2, clips
```

### Net, replay, bots (`ae_net`, `ae_net_client`, `ae_replay`, `ae_bot`)

```
 player input ──▸ client ───Packet::Input───▸ relay ──Packet::Bundle─▸ every client
                    │                        │
                    │                        ├─ closes one TickBundle{tick, commands}
                    │                        └─ compares reported digests, and names the parts that differ
                    ▼
              tick_with(bundle)        one QUIC stream each, repeats in datagrams
                                       a late input lands in a later bundle

 each client ──Packet::Report (its load, its tick), 1 s──▸ relay
 relay ──Packet::Players (everyone's connection, ping, load, lag)──▸ every client
       ──▸ Event::Players ──▸ the client module's HUD; never the sim, a bundle or a recording

 rematch: HUD ──Command::Rematch──▸ client ──Packet::Rematch──▸ relay (no sim: it counts who asked)
          every player asked ──▸ each connection closed with REMATCH ──▸ a lobby, the same invites
          client: a new world ──▸ a new Session from tick 0; the module is loaded again
```

```
 .aerep replay
 ├─ Header      engine build · module hash · schema hash · param · host config
 ├─ bundles     only ticks that had commands (the same type the net carries)
 ├─ checkpoints digest every N ticks, with per-component and per-service parts
 └─ end tick
```

Bots live outside the sim and emit normal tick commands, so replays record them and peers do not run
them to stay in sync.

### Benchmarks and profiling (`ae_bench`, `ae_profile`)

```
 micro       cargo bench -p <crate>        one kernel
 subsystem   ae-tool bench <name>          one crate, synthetic world, no GPU
 scenario    ae-headless --bench           whole tick, recorded replays, worker curve
 GPU         ae-client --bench             per-pass GPU timestamps
 window      ae-client F8, then P          per pass and per shader: times and counters
                    │
                    ▼
 bench/results/<label>/*.json  ──▸ ae-tool bench-diff ──▸ exit 1 over threshold
 deterministic counters (fuel, fields built, bytes copied) gate every PR;
 wall time only on one pinned machine
```

In the window, F8 turns `Executor::set_profile(ProfileLevel::Draws)` on and off (off: no query
pools), and Ctrl+P prints the last 2 s of frames per pass and per shader (`ae_render::profile`). A
pass's time starts after its barriers.

`ae_profile` is thin macros over Tracy, compiled to nothing without the `tracy` feature: tick
phases, layers, systems, row-range jobs, service stages, capture, bake, per-pass record, submit.
Its `par` module is always compiled and off until enabled: per call site, a parallel section's
wall time, its pieces' busy time and threads, by item count (nav's `Par`, the crew's batches,
nav jobs, sensors, spatial), counts sampled per tick (`par::gauge`: nav's live commands,
cohorts, cached contexts and fields), and each thread group's CPU and CPU wait from `/proc`
(`ae-headless --par-stats`, also with `--replay`; `ae-client` with `AE_PAR_STATS=FROM-TO`).
`ae_threads::shared` hands one `sim-pool` per size to the crew, and through nav's `Par::shared` to
the nav service, the ground samplers, the flying shots, `spatial:rays` calls of 64 rays or more and
the sensors' stamping.

---

## L3 — crate map

Each group is a stack: an entry depends on the entries after it in the same group, and on the
rows below.

```
 BINARIES
   ae-client            window + sim thread + render thread + ground thread + sound device
   ae-headless          sim only: digests, timings, replay verify, bots
   ae-relay             lockstep pacing and digest comparison, no world
   ae-tool              bench, bench-diff, navbench, pack, catalog-fmt, map-export, map-import, hrir, sounds, music

 BENCH
   ae_bench             drives each subsystem standalone; writes diffable records

 SESSION / SERVICES
   ae_services          nav_spawn · nav · spatial · catalog_spawn · sensors
   ae_bot               SkirmishBot, commands through the normal input path
   ae_net_client        a client's session: bundles for its world, digests, world images
   ae_net  ae_replay    relay-paced lockstep; the command log and checkpoints (no sim below them)
   ae_version           the engine's build: version and source commit

 CONTENT
   ae_vfs               layered mounts, manifests, dependency order, content hash
   ae_catalog  ae_map    defs as data → component bytes; .aemap ↔ nav terrain
   ae_model  ae_gltf    the one skinned model format; the offline glTF converter
   ae_wreck             offline: a model's wreck or corpse from the model (docs/wrecks.md)

 WORLDS
   ae_sim               runtime, schedule, crew, commands, events, digest, stream, hang watch
   ae_sensors           per-allyteam coverage grids

 NATIVE SERVICES
   ae_ground            the ground on CoW pages: versions, store, digest, GroundOut; edits, craters
   ae_nav               terrain, sectors/portals, flow fields, ORCA, collision
   ae_spatial           per-tick uniform grid, batch queries as hit streams; exact volume rays

 SOUND
   ae_audio             SDL3 playback device, WAV/Ogg loader thread, mixer (hrtf or panned, an ambisonic field past the nearest; voice limit, buses, limiter), playlists streamed on a music thread; a sink per module

 RENDER
   ae_render            Vulkan executor, render thread, terrain, units, effects
   ae_framegraph        declare / bake / barriers / dot
   ae_render_abi        wire format, module contract, program table

 FOUNDATION
   ae_store             ECS seam + page pool          (ae_ecs)
   ae_wasm              wasmtime instances, shared memory, determinism
   ae_sim_types         command bundles, digests, runtime settings, save headers (no WASM runtime)
   ae_abi               schema section, imports       (no deps, builds for WASM)
   ae_profile           Tracy zones and plots (nothing without the feature); par stats

 GUESTS (not workspace members; built for wasm by the tools)
   sdk/ae-sdk + ae-sdk-macros      sim modules
   sdk/ae-render-sdk               render modules
   games/skirmish  games/sandbox  games/alloc  games/coro
   client/skirmish  client/skirmish_menu
```

Four rules keep this from tangling:

- `ae_sim` does not depend on `ae_services`. Services depend on `ae_sim` and plug in through
  `ae_sim::host::HostPlugin`.
- `ae_net`, `ae_replay` and `ae-relay` do not depend on `ae_sim`, only on `ae_sim_types`: the relay
  builds without wasmtime.
- `ae_render` does not depend on `ae_sim`. The client wires them together, so the
  renderer can run with no sim at all (`--units 0`, GPU tests).
- `ae_render` and `ae_audio` do not depend on each other. The client implements the module
  host's sound sinks (`ae_render::module::AudioSink`) over `ae_audio`.

---

## Traces — follow three features down

**A move order, input to pixels**

```
 client module (HUD half)  ─▸ guest::send: Order, OrderUnits, OrderPath records
   (or a bot, or the net)      (docs/COMMANDS.md); the client checks each stream
                               and record size, then TickBundle{tick, [commands]}
   ae_sim::runtime::tick_with   validate against the schema → event stream
                                with who sent it (`#[field(sender)]`)
   game system `issue`          pairs an order with its parts, keeps the sender's
                                own units, lays a drawn line's places out, emits a
                                UnitOrder per unit (guest, WASM)
   game system `orders`         into each unit's Queue; its head into a MoveOrder
   layer merge                  key {system, range, seq}
   host(nav)                    ae_nav::NavService consumes MoveOrder as a group command
                                cohorts → stage → flow field → steer → ORCA → physics
   Position, Body.vx/vy, NavMode   written in place, in the guest's columns
   host(sensors)                each side's Visibility, from where the units ended
   after the tick               Skirmish's view_rows gives each row, by the Visibility, a
                                level, ae-sdk picks what the view classes show (and .prev),
                                the engine copies it into W; blips' positions wobbled
   client module                reads R: instance rows, poses
   units.cull (GPU)             frustum cull, indirect args
   units.draw                   interpolate, draw
```

**A terrain edit, sim to shadows**

```
 game `quake` emits TerrainEdit (guest); Skirmish's `craters` emits TerrainCrater
   host(nav)          commit the patch's ground to the world's GroundStore (a crater is worked
                      out there) and publish the version and its rects to the GroundOut
   ground thread      take the latest version and the rects since; the cells whose bed or
                      material differ from the version shown (shared pages skipped), by tile;
                      patch the height and material textures from the new version (no
                      heightmap copy); the version becomes the source's ground (camera, picks)
   host(nav)          repair the sectors touched, at most every 2 s; move buried units out
   NavRepaired        emitted when the repair lands, consumed by game `landed` next layer
   render             the module rebuilds the error pyramid's blocks, the hills' shadows and the
                      slopes where the heights changed; terrain leaves, water depth, decals
                      re-sample
```

**A new unit from a definition**

```
 content/defs/units.json ──extends──▸ ae_catalog ──▸ component bytes
   game emits SpawnRequest{def, x, y, ally}
   host(catalog_spawn)  one entity, in event order, Team + Def + def's components
   host(nav)            NavAgent gets a profile, steering, slots
   host(spatial)        appears in the index next build
   digest               new row hashed; replay and peers agree
```

---

## Reading the code

| You want to change… | Start at |
|---|---|
| the tick order or scheduler | `crates/ae_sim/src/schedule.rs`, `runtime.rs` |
| what a guest can call | `crates/ae_sim/src/imports.rs`, `crates/ae_abi/src/lib.rs` |
| what the SDK exposes | `sdk/ae-sdk/src/lib.rs`, `sdk/ae-sdk-macros/src/lib.rs` |
| a native service | `crates/ae_services/src/*.rs` + its crate |
| what is hashed / saved | `crates/ae_sim/src/digest.rs`, `schema.rs` |
| what an observer may see | `games/skirmish/src/view.rs` (its stream system), `crates/ae_services/src/sensors.rs` |
| a game's UI documents, its client module's UI half, or the RmlUi backend | `games/skirmish/content/ui/`, `sdk/ae-ui-sdk/src/lib.rs`, `client/skirmish/src/ui.rs`, `bins/ae-client/src/{hud,input,play}.rs`, `crates/ae_ui/src/{lib,model,module}.rs`, `crates/ae_ui/native/bridge.cpp`, `crates/ae_render/src/ui.rs` and `shaders/ui*` (the UI pass) |
| a game's menu (the start menu, a match's, what stands still under it), its maps and saves, and the settings | the game's side in `client/skirmish_menu/` (what is behind the start menu: `art.rs`), `games/skirmish/content/ui/menu.rml` and the HUD's Escape (`client/skirmish/src/ui.rs`); the client's in `bins/ae-client/src/{menu,settings,maps,saves,play}.rs`, and `lib.rs` (`Screen`, `play_match`) |
| a setting of the game's, in its menu | `client/skirmish/src/options.rs` (`ae_render_sdk::settings!`); one of the client's: `TABLE` in `bins/ae-client/src/settings.rs` |
| a scene pass (terrain, units, shadows, water, particles, decals, lights, post) | `client/skirmish/src/*.rs` and `shaders/`; the engine side of the contract in `crates/ae_render/src/scene/` (`mod.rs`, `replay.rs`, `pipelines.rs`), `executor.rs` |
| an engine input the module reads (`engine.*`) | `crates/ae_render/src/scene/{ground,units,decals,game}.rs` |
| the engine's tail (UI, encode, present, readback) | `crates/ae_render/src/scene/tail.rs`, `encode.rs`, `ui.rs` |
| the render scale and sharpening (NIS upscale, supersample downscale, CAS sharpen) | `crates/ae_render/src/scaling/mod.rs`, `shaders/nis.comp`, `shaders/downscale.comp`, `shaders/cas.comp` |
| the water (surface, settings, the baked shore field and caustics, and the M16 stack's design and survey) | `client/skirmish/src/{water,waves,reflect,params}.rs`, `client/skirmish/shaders/water*`, `crates/ae_render/src/water/` (the CPU textures), `docs/water.md` |
| a resource's descriptor or handle | `crates/ae_render/src/bindless.rs`, `shaders/bindless.glsl` (the push table), `executor.rs` (`Binding`) |
| how the output reaches the display (colour space, HDR) | `crates/ae_render/src/swapchain.rs`, `display.rs`, `scene/app.rs` |
| the working space, the gamut map and its compression | `crates/ae_render/src/colorspace.rs`, `encode.rs` |
| the exposure and bloom (`tonemap`, no curve), the display intermediate and the encode | `client/skirmish/src/post.rs`, `crates/ae_render/src/encode.rs` |
| HDR levels, the swapchain's colour space and its metadata | `crates/ae_render/src/swapchain.rs`, `display.rs`, `bins/ae-client/src/lib.rs` |
| a particle effect's look, or the gamut an authored colour is in | `client/skirmish/src/effects.rs`, `client/skirmish/src/colorspace.rs` |
| graph validation | `crates/ae_framegraph/src/{descriptor,bake,barriers}.rs` |
| the render module contract (version 12) | `crates/ae_render_abi/src/{module,table,commands}.rs`, `sdk/ae-render-sdk/src/scene.rs`, `crates/ae_render/src/{module.rs,scene/}`; the plan as `.dot`: `ae-tool render-graph` |
| content packaging | `crates/ae_vfs/src/lib.rs`, `ae_catalog/src/lib.rs` |
| the release archives | `.github/workflows/release.yml`, `tools/release/` (`release.py`, the start scripts, the READMEs inside) |
| sound: the device, decoding, the mixer, 3D, a module's sounds | `crates/ae_audio/src/{device,decode,load,music,mix,space,binaural,field,limit,timing,lib}.rs`, `assets/hrtf/` (the HRIR set, `ae-tool hrir`), `crates/ae_render_abi/src/module.rs` (`audio`), `crates/ae_render/src/module.rs` (`link_audio`), `sdk/ae-render-sdk/src/audio.rs`, `bins/ae-client/src/audio.rs`, `client/skirmish/src/sound_table.rs` (the table), `client/skirmish/src/sound.rs` (the culling, the movement hum and the din; `docs/sound-for-designers.md`), `games/skirmish/content/audio/` (`sounds.json`; the sounds, made by `games/skirmish/sounds/make.py`); music: `client/skirmish/src/music_table.rs` (its table), `client/skirmish/src/music.rs` (which mood it is), `games/skirmish/content/audio/music.json`, `tools/music/` (the tracks' sources and encoding) |
| what a unit's script does, or what a script can wait for | `sdk/ae-sdk/src/script.rs`, `games/skirmish` (`unit`, `death`), `games/coro` |
| what stops a script or a system that never returns | `sdk/ae-sdk/src/script.rs` (`MOST_CALLS`), `crates/ae_sim/src/watch.rs` |
| reading another entity's component (`get`, `ae_get`) | `sdk/ae-sdk-macros/src/lib.rs`, `crates/ae_sim/src/{schema,imports,runtime}.rs` |
| a killed unit, its exclusion (`Dying`, `without`) and the death script | `sdk/ae-sdk/src/life.rs`, `crates/ae_store/src/backend.rs`, `crates/ae_services/src/{spatial,nav}.rs` |
| effects (the game's `data/weapons.json` and `data/effects.json`; a record on the `fx` channel or a lasting entity; `view_fx` and `view_fx_lasting` put what the player sees on the channel, and what it has only on radar as radar records (`FX_RADAR`), which the module hears and does not draw; the module acknowledges and starts each once) | `crates/ae_store/src/channel.rs`, `sdk/ae-sdk/src/{channel,content,expire,fx}.rs`, `games/skirmish/src/{data,effect,view}.rs`, `games/skirmish/components/src/lib.rs` (`FxRecord`, `FxHeld`), `client/skirmish/src/{effects,fx,particles,wave_sources}.rs` |
| the effect editor (`ae-effects`: an effect played with no match, its panels, what they change of a layer, undo and saving) | `bins/ae-client/src/effects.rs`, `client/skirmish/src/{stage,stage_ui,knobs,edit}.rs`, `games/skirmish/content/ui/effects.{rml,rcss}` |
| animation: clip layers, custom bones, waits, the GPU pose | `sdk/ae-sdk/src/anim/`, `sdk/ae-sdk/src/{aim,script}.rs`, `games/skirmish/src/lib.rs` (`animate`, `bones`), `client/skirmish/src/{pose,feed}.rs`, `client/skirmish/shaders/units_pose.comp` (docs/animation.md) |
| the model API (sim and client) | `crates/ae_model/src/api.rs`, `crates/ae_services/src/model.rs`, `crates/ae_render/src/module.rs` (`ae_model` imports) |

## Not built yet

Remaining work includes `ae-editor` with the inspector/archetype/schedule views, the second navigation hierarchy level,
async compute and runtime multi-module sims, querying the
compositor's colour-management target primaries (an own `wp_color_management` client on SDL's
`wl_display`, or the EDID from sysfs; the display gamut is a setting for now), and the per-worker
heap arenas that would remove the guest heap's one lock from allocation-heavy guest systems.
