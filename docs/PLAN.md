# AssembleEngine — architecture and roadmap

## Context

AssembleEngine is a new RTS-focused (but flexible) engine, a spiritual successor to Recoil: same extensibility
(a whole game defined by scripts + content), none of the old constraints (serial sim, per-call Lua marshalling,
GL-era renderer, 16-bit ids, hard-coded economy). `/home/ak/AssembleEngine` is empty; this plan sets the
architecture and the milestone order. Four prototypes supply most of the hard parts:

- `~/ecs_sim` (Rust): native flecs with column storage in guest linear memory, wasmtime guest ABI, per-tick
  copy/filter stages, and the tested frame graph. Sim is serial and was only run at ~100–350 entities.
- `~/pathfinding` (Rust): deterministic sector/portal + flow-field navigation, ORCA, collision; 10k units ≈ 4.8 ms tick.
- `~/map-rendering` (Rust) and `~/RedAlert-graphics` (C++): CBT/LEB adaptive terrain; RA3-style water stack.
- `~/vkflecs-baseline`: older frame graph, reference only (async compute, depth roles, shader reflection, bindless).

**Decisions fixed with the user**

| Topic | Decision |
|---|---|
| Netcode | Deterministic lockstep. A copy layer feeds each local context a filtered/degraded subset (fog, radar wobble); filtering runs on every client. |
| ECS | Patched flecs behind a narrow seam; guests and ABI never see flecs. Custom ECS stays a later swap. |
| Host language | Rust. Guests: any WASM language, Rust SDK first. |
| Trust | Game sim, render and UI modules trusted (speed first). AIs untrusted (strict sandbox, filtered data only). Revised 2026-11-26: the game's UI module moved from untrusted to trusted. |
| Frame graph | The render WASM module declares topology (overturns `ecs_sim/docs/TASK-frame-graph.md` §4.5). Topology at init/on change, data per frame. |
| Sim modules | One linked sim module per game in v1; M0 spike tests several modules over one memory. |
| UI | RmlUi over FFI. Games author RML/RCSS documents and handle their events in one UI module per game; the engine owns the RmlUi core, input and rendering. See [Game UI design](#game-ui-design). |
| Body math | f32 under strict rules; cross-platform golden-hash check in M0, fixed-point only if it fails. |

Assumed defaults (change if wrong): tick rate is per-game data, default 30 Hz; aarch64 as a determinism
CI target.

Decided (2026-11-14): Vulkan 1.3 is the rendering baseline on Linux (and Windows, if targeted); macOS is
left for later.

Decided from the M0 spike: the trusted sim runs with **no fuel and no epoch interruption** in release
(both cost about 10% per row). A host watchdog thread catches a tick overrun, logs the system and row
range that was running, and aborts: a fatal local error, never a sim-visible outcome. Fuel is on only in
dev and bench builds, as the deterministic per-system cost counter. Untrusted modules always run with
fuel and memory caps.

NaN canonicalization (cost up to about 45% on pure float kernels) is replaced by a trap on every NaN a
float operation makes (§ Floats across platforms): a NaN is a bug, so none reaches sim state. The
trap's cost against canonicalization's is not measured yet.

## Architecture

### Worlds and modules

| World | Storage | Written by | Purpose |
|---|---|---|---|
| Sim (authoritative) | flecs; columns in the sim guest's shared linear memory | sim module, native services | The only hashed, saved, replayed state |
| View (per local observer) | native SoA tables, previous + latest generation | copy layer only | Filtered replica for render, UI, AI |
| Render state | render module's private memory + host GPU objects | render module | Graph topology, materials, per-frame params |

| Module kind | Trust | Sees | Synced |
|---|---|---|---|
| Sim game module | trusted, N instances over one shared memory | sim columns in place + native services | yes |
| View-rule module (optional) | trusted | captured rows | no (deterministic) |
| Render module | trusted, private memory | view streams, camera | no |
| Game UI module | trusted, private memory, one per game | view tables only | no |
| AI | untrusted, capped, allowlisted imports | view tables only | no |

Untrusted modules affect the game only by emitting player commands through the normal input path, so they
cannot desync it.

Threads: main (SDL3 window/input), sim coordinator, one fork-join job pool shared by sim / copy layer / render
recording, render thread (never waits on sim), net IO, asset IO, unsynced-script thread.
Binaries: `ae-client`, `ae-headless` (sim only: CI, replay verify, AI host), `ae-relay` (no sim), `ae-tool`.

### Sim core

- **Seam (`ae_ecs`)**: `declare_component`, `declare_query`, `chunks`, `apply_commands`, `snapshot/restore`;
  engine `EntityId(u64)` / `ComponentId(u32)`. Flecs stays inside `ae_ecs::flecs_backend`.
- **Column arena**: keep the `ecs_column_allocator_set` hook, but point it at a host-owned deterministic arena
  in a reserved range of the shared memory instead of guest `malloc` (today's design ties fuel and heap
  layout to flecs growth). Second small flecs patch routes entity-id arrays there too, removing the per-chunk id copy.
- **Parallel sim callins (core requirement)**: several worker threads run guest system callbacks at the same
  time. One wasmtime Store/Instance per worker over the same `SharedMemory`, host-assigned stack + TLS per
  instance. Two levels of parallelism: (a) systems in the same schedule layer (no read/write conflict) run
  concurrently; (b) one system's tables are split into fixed-size row ranges, independent of worker count,
  and fanned out. `schedule.rs` layers become authoritative (conflict edges from declared read/write sets).
  "Where it makes sense": a system declares `Parallel` or `Serial`; the host also runs a system serially
  when its row count is below a threshold (fixed constant, so the choice never depends on machine or
  timing). Results are identical either way, so this is purely a cost decision. Parallel systems use
  per-worker bump arenas, no global heap.
- **Commands**: spawn/despawn/add/remove deferred into per-worker buffers keyed
  `{system, table, chunk, row_seq}`, merged by key and applied serially at layer sync points (extends `preentity.rs`).
- **Structure**: add/remove supported (deferred); enable-bit columns for high-frequency toggles; no flecs pairs
  in ABI v1 — relations are `EntityId` fields + a native reverse-index service. Query terms: AND, NOT, OPTIONAL, tags, singletons.
- **Schema**: one descriptor in a wasm custom section, generated by `#[derive(Component)]`. Per field: stable id,
  type, offset, default, flags (`synced`, `hashed`, `saved`, view class). Host derives digest layout,
  save/net codecs, catalogue validation. No hard-coded component names. Saves map by field id.
- **Cadences**: `EveryTick`, `Every{n,phase}`, `Staggered{n}` (row filter by `entity_index % n`).
- **Events and hooks**: typed columnar streams, double-buffered per tick, concatenated in command-key order.
  Recoil's veto/override/claim callins become ordered reductions over request streams
  (e.g. `DamageRequest` rows → modifier systems in priority order → one apply system).
- **Guest state rule**: no persistent sim state outside components/singletons; CI checks save→load→continue digests.

### Determinism

- Guests: WASM float + a trap on every NaN a float operation makes (`cranelift_nan_trap`, in place of
  NaN canonicalization; § Floats across platforms), relaxed SIMD off, no clock/random imports.
- Native services: integers where possible; f32 limited to `+ - * /` and `sqrt` in fixed order, no FMA,
  transcendentals via pure-Rust `libm`; no hash-map iteration; parallel results merged in index order.
- Async native jobs install at a deterministic due tick in job-id order (pathsim rule, engine-wide).
- Digest: order-independent xxh3-128 row hash (`hash.rs`), schema-driven, plus per-service part hashes.
- Desync: per-component/per-service digests dumped; `ae-headless --bisect` reports first divergent tick/component/entity.
- Replay = header (engine, schema, content hashes, start script) + per-tick commands + periodic digests.
  Save = schema-driven columnar dump + service blobs (not a raw memory image).

### Floats across platforms

Peers on different CPUs and OSes (x86-64 and arm64; Linux, Windows, macOS) must compute the same
bits, or a lockstep match desyncs. Content the engine produces (`ae-tool model convert`) must too, so
that a model converted on any machine is the same file.

- **The fingerprint** (`ae_sim --test float_fingerprint`, dev and release): one kernel (`tests/float_guest/src/kernel.rs`)
  runs 71 float functions (arithmetic, rounding, `min`/`max`, casts, comparisons, `libm`'s f32 and
  f64 functions: `sqrt`, `sin`, `cos`, `tan`, `acos`, `atan2`, `exp`, `log`, `pow`, `cbrt`, `hypot`, …)
  over 262,144 inputs each: 32 edge values (±0,
  subnormals, infinities, NaNs with payloads, cast boundaries, 1e10 and 1e30 as trig arguments), then
  seeded random bit patterns and values in [-1, 1], [-8, 8] and [-1e4, 1e4]. Each function's results
  hash to a digest. The test runs the kernel natively and as a guest under `ae_wasm::sim_config`, and
  checks both against pinned digests. CI's test job runs it on each platform.
- **What it showed** (2026-12-11, x86-64 natively and aarch64 under `qemu-aarch64`, 1.6 s native and
  20 s emulated): with every NaN as the canonical NaN, all 71 digests match on both, natively and in
  WASM, including `min`/`max` on ±0. WASM's raw bits match too: Cranelift canonicalises every NaN it
  makes. Native raw bits differ wherever an operation makes a NaN (21 of the first 63 functions): the
  NaN is the CPU's (x86's default NaN has the sign bit set, ARM's does not). Native raw bits are not
  pinned.
- **`ae_math`, the sim's only float functions.** Sim code, native and WASM, calls `ae_math`
  (`ae_sdk::math` in guests): core's exact operations (`sqrt`, `floor`, `ceil`, `round`, `trunc`,
  `fract`; IEEE 754 defines their results, and in the sim's WASM they are instructions the NaN trap
  covers) and the transcendentals of one `libm` pinned with `=0.2.16`, so every lockfile, the
  workspace's and each guest's, gets the same implementation. Natively, each function checks its
  result and aborts the process on a NaN with the function, its arguments and a backtrace (an abort,
  not a panic: a panic in a nav worker thread would leave the tick waiting for its result); plain
  `+ - * /` is not checked. No sim crate depends on `libm` (the fingerprint's kernel keeps it, to
  test libm itself). The call sites (about 95, most in `ae_nav`) were rewritten from clippy's
  findings to the same operations: Skirmish's and sandbox's digests and the nav golden and
  reference tests did not move. `ae_sensors` took a NaN position or radius as 0 or as no sensor; a
  NaN there now aborts.
- **The lint:** one `clippy.toml`, in each sim crate (`ae_sim`, `ae_services`, `ae_nav`,
  `ae_spatial`, `ae_ground`, `ae_sensors`, `ae_catalog`), `sdk/ae-sdk` and `games/` (clippy reads
  the nearest one up from a crate, so the test guests under `crates/ae_sim/tests/` take `ae_sim`'s),
  disallows std's float functions (the transcendentals, which call the OS's libm; the exact ones,
  to keep every call in `ae_math`; `powi`, precision unspecified; `mul_add`, an FMA). `ae_math`'s
  `sim_crates_lint_the_same_rules` keeps the copies equal. The converter (`ae_gltf`) keeps its own
  `clippy.toml` and `libm`. The guests are not workspace members: `tools/clippy-guests.sh` lints
  each one that depends on `ae-sdk` (12) for wasm32-wasip1-threads with only
  `clippy::disallowed_methods` denied; CI's Clippy job runs it.
- **`ae-tool check-math`** reads the compiled native sim (dev profile): no sim crate's object code
  may reference a platform libm transcendental (`sinf`, `pow`, `fma`, …, reached or not), and the
  `ae-headless` binary may import none unless every crate referencing it is listed in the tool's
  `ALLOWED` (code that never computes sim state; empty today). Exact libcalls (`floorf`, `ceil`, …)
  are allowed. The clippy bans see only our source; this also sees generic code expanded from
  dependencies. A planted std `sin` in `ae_spatial` (unreached) and `cos` in `ae-headless`'s `main`
  were both reported. CI runs it after each platform's tests. It cannot see reordered SIMD sums (a
  glam dot product is plain adds): sim crates must not compute with SIMD math crates; `ae_services`
  takes default glam through `ae_model`, for stored model data only.
- **The converter:** `ae_gltf` takes glam with `scalar-math` (glam's SSE2 and NEON paths sum a 4-lane
  dot product in different orders, `(x+z)+(y+w)` against `(x+y)+(z+w)`) and `libm`. Before, the clip
  cook's resampled rotations (`Quat::slerp`, `Vec4::normalize`) differed by an ulp or two on arm64 in
  1,757 of the fox's 2,520 keys. The features unify into every crate built with the converter
  (`ae-tool`, `ae_render`'s build script and tests); the client's own build and the client module keep
  SIMD glam. Its transcendentals are `libm`'s (`acosf`, `log2`, `pow`, `cbrtf`). Converting with it
  moved some stance bounds of Stan, Mike, the Alien, the Demon and the Frog by an ulp against the files
  converted before on Linux x86-64, which held that platform's answer (built with SSE2 glam and
  glibc's `sinf`; which of the two moved each value was not measured). The content now holds the
  portable answer; the pinned sim digests did not change. `ae_gltf`'s
  `the_converters_math_is_the_same_on_every_platform` hashes 65,536 seeded inputs through each of six
  groups (the cook's rotation and translation blends and angle, `Mat4::from_scale_rotation_translation`,
  matrix chains and skinning with `transform_point3`, `Quat::slerp` and `Vec3::lerp`) against pinned
  digests: the same on x86-64 and under `qemu-aarch64`, dev and release. `ae_gltf --test content` checks that each of Skirmish's
  nine models (one test each) is its source converted now, and names the part that differs.
- **C and C++ dependencies** compile with strict IEEE flags, the set RecoilEngine syncs with
  (`.cargo/config.toml`, per target, read by the `cc` crate; Linux, macOS and windows-gnu, x86-64 and
  arm64): `-ffp-contract=off` (GCC and Clang fuse `a * b + c` into an FMA on targets that have one),
  `-fno-fast-math`, `-frounding-math`, and on x86-64 `-mfpmath=sse -mno-fma -mno-fma4`. The build
  output shows meshopt compiled with them on x86-64 and aarch64. MSVC is not
  a target. Recoil's `-fsingle-precision-constant` and `-mieee-fp` are left out: the first changes the
  dependencies' own semantics, the second is about x87, which x86-64 does not use. The meshopt
  code the converter calls (the simplifier, the cache and fetch optimisers) uses `+ - * /`, `sqrtf`
  and `fabsf` only, exact in IEEE 754, and no SIMD; without fast-math flags the compilers do not
  reorder float operations.
- **Native sources of differences fixed:** `ae_nav`'s terrain generator (river wobble, coast shore)
  used std `sin`; the `powi(2)` calls in nav are `x * x` (same bits). Skirmish's test orders and
  measures use `libm`.
- **NaNs in WASM trap.** A NaN is a bug, and its bits differ by platform. The sim's wasmtime is
  patched with `Config::cranelift_nan_trap` (one commit on the release tag, branch `ae/v51.0.1` of
  the fork `github.com/AssembleEngine/wasmtime`; `[patch.crates-io]` in the workspace manifest points cargo at
  it, and the whole wasmtime family comes from the fork; a first fetch with an empty cargo cache
  took 48 s and 380 MB, the repository's history and its test-suite submodules, on 2026-12-12 with
  branch `ae/v45.0.3`):
  after every float arithmetic instruction NaN canonicalization would patch (`fadd` … `fdiv`, `sqrt`, `floor`, `fmin`, `fpromote`, `fdemote`, the
  vector forms), a check traps with `Trap::FloatNaN` if the result is a NaN. `ae_wasm::sim_config`
  turns it on and canonicalization off (wasmtime refuses both). The tick fails with "system `X`
  trapped: float operation produced a NaN" and the WASM backtrace (`ae_sim --test traps`). Whether a
  result is a NaN is fully defined by WASM, so the trap fires at the same instruction on every
  platform: `ae_sim`'s `nan_traps_where_it_is_made` runs the fingerprint's ops one input at a time
  (4,096 each) under `sim_config` and pins a digest of which inputs trap, the same on x86-64 and under
  `qemu-aarch64`. Every NaN an op makes from non-NaN arguments traps, except libm's `sqrtf` and
  `sqrt`: on wasm32 libm's software square root returns a NaN constant for a negative argument, which
  no instruction makes. `ae_math::sqrt` is therefore core's (WASM's `sqrt` instruction), which gives
  libm's bits for every non-NaN input (all f32 patterns from +0 to +inf and 2^26 seeded f64 patterns
  compared in WASM, 2026-12-11) and traps. A NaN no arithmetic makes (a constant, a load, bits
  reinterpreted) traps at its first use in arithmetic, not where it appears; sign operations (`neg`,
  `abs`, `copysign`), comparisons, casts and Rust's `min`/`max` (not WASM's) pass a NaN on without
  trapping. The CPU's sticky invalid flag was probed as an alternative and rejected: in native release
  builds it fires on correct code (LLVM computes a `sqrt` the code then discards, in `libm::acosf`),
  out-of-range casts set it differently natively and in WASM, and constant NaNs never set it.
  The fingerprint's digests run with canonicalization in the trap's place: the trap pass only adds
  checks.
- **Moving to a new wasmtime release** means rebasing the fork's commit onto the new tag as a new
  branch, in a clone of the fork with upstream's tags fetched:

  ```sh
  git switch -c ae/v52.0.0 ae/v51.0.1
  git rebase --onto v52.0.0 v51.0.1     # stops on a conflict: fix the commit, `git rebase --continue`
  git push fork ae/v52.0.0
  ```

  then the branch in `[patch.crates-io]` and the `wasmtime` version in the workspace manifest, and
  `cargo update -p wasmtime`. Bumping the version without the branch leaves the patch unused (cargo
  warns) and stock wasmtime fails to build `ae_wasm`, which calls `cranelift_nan_trap`. Branches are
  never rewritten: older commits here keep building from theirs. The usual conflict is the end of
  wasmtime's `Trap` enum, listed in `crates/environ/src/trap_encoding.rs`, `crates/c-api/src/trap.rs`
  and `crates/c-api/include/wasmtime/trap.h`: `FloatNaN` goes after upstream's last variant, with the
  next number (56 on 51.0.1).
- **wasmtime 51.0.1** replaced 45.0.3 on 2026-12-12: 45 was out of support (wasmtime supports a
  release for 2 months, every 12th for 24), and the critical advisory GHSA-mghf-wjfp-p5xm
  (aarch64 `br_table` with about 256k targets) was fixed in 36, 48 and 49, not in 45. The move changed the fork commit's two uses of the compiler settings map (51 stores each
  value with whether the user set it), `MemoryType::shared`, which now returns a `Result`, and
  `sim_config`, which turns off GC and exceptions (on by default since 47). Fuel counts differ from
  45's; nothing pins them.

Not built yet:

- NaNs outside WASM arithmetic. Native host systems: a NaN one makes has the CPU's bits, so written
  to a column it would digest differently on x86-64 and arm64. `ae_math` aborts on a NaN its
  functions return; one made by plain `+ - * /` is not caught. Planned is a check of the float fields
  (`FIELD_F32`, `FIELD_F64`) of the components host systems write, erroring with the system,
  component, field and entity. Also to check: float fields of command and event payloads (a network
  command carrying a NaN is dropped and counted, like a malformed one) and catalogue floats at load.
  Fields declared `#[field(bytes)]` (`Layers`, `BoneAnim`'s segments) hide their floats from the
  schema; a `#[derive(Field)]` that flattens nested `#[repr(C)]` structs would expose them.
- NaN tolerated in sim code: `ae_sdk::anim::frame_after` takes NaN seconds as 0 (`!(seconds >
  0.0)`); Skirmish's stop orders hash `f32::NAN` as "no position" (`groups.of`, only its bits, the
  same everywhere).
- The wasmtime patch lives in a fork until upstream takes it (wasmtime has `enforce_determinism` and
  canonicalization, and a trap mode fits beside them).
  The canonicalization's cost (up to about 45% on a pure float kernel, `spikes/README.md`) against
  the trap's is not measured.
- Images the sim reads (a ground map, softness, resistance) must decode exactly: PNG decodes with
  integers; the JPEG decoder (zune-jpeg) has separate AVX2, NEON and scalar paths. Textures only drawn
  may differ.
- The C/C++ check is indirect (the content test on CI's arm64 jobs); the fingerprint covers Rust and
  WASM only.

### Native services (batch: columns in, columns out)

| Crate | From | Notes |
|---|---|---|
| `ae_nav` | pathsim `nav/*`, `avoidance.rs`, `collision.rs` | `MoveGoal` stream + `Body` in → `PreferredVel`, `NavStatus` out. Add data-driven movement classes (depth range, land/water mask, hover → ships, subs, amphibious), cost overlays, formation facing; second hierarchy level later. Steering carved out of `sim.rs`. |
| `ae_spatial` | new | per-tick grid; batch radius/box/nearest-k; segment sweeps as hit streams |
| `ae_sensors` | new | per-allyteam LOS/air/radar/sonar/seismic/jammer grids → `VisibilityMask` |
| `ae_terrain` | pathsim `terrain.rs`, map-rendering `heightmap.rs` | authoritative heightfield + water level; patch stream → nav repair + render dirty rect |

Engine-native: the above plus command-queue container, relation index, RNG. Game WASM: economy, weapons and
damage, unit AI/state machines, build/factory logic, animation drivers, command semantics, victory rules.

### Copy / filter layer (`ae_view`, replaced 2026-12-02)

Replaced by the render world: a game's stream systems decide what reaches each player
(`games/skirmish/src/view.rs`, coverage from `host(sensors)`; `docs/AE_ECS.md`). The original
design, kept as a record:

Generalises ecs_sim's capture → filter → validate → publish (`presentation.rs`, `publish.rs`, `stage.rs`):
end-of-tick memcpy of flagged columns → native rule executor with a view class per field
(`Always`, `OwnerOnly`, `Los`, `RadarDegraded`, `Ghost`, `Never`) evaluated against sensor masks →
optional trusted WASM kernels for game-specific degradation. Radar wobble is a hash of (tick, entity, observer).
View rows use stable `ViewId`s that hide sim ids. `ViewSlot` latest/previous publish; the tick never waits.
Interpolation: previous + latest transforms uploaded per instance, lerped in the shader.

### Renderer

- Lift `ecs_sim/src/render/frame_graph/*` unchanged with its tests, then add in order: depth-stencil, MRT,
  multi-writer versions, indirect/compute buffers, fully bindless resources (M15), async compute
  (vkflecs-baseline as reference).
- Render ABI: `rg_declare(descriptor)` lists resources, passes (roles, attachments, pipeline, draw source), roots;
  host validates and rebakes only when `signature()` changes. One per-frame call returns pass enables,
  uniform blocks, draw-stream params. Shaders are content SPIR-V, reflected with rspirv
  (`vkflecs-baseline/src/shader_reflection.rs`) and checked against declared access.
- Bindless resources (M15): shaders reach a resource by a renderer-issued 32-bit handle into a
  few global descriptor arrays (sampled images, samplers, storage images, storage buffers,
  uniform buffers) instead of a binding slot. The frame graph still owns resources, transitions
  and lifetimes, and handles stay valid across rebakes; the per-binding layouts above remain
  until every library pass and module has moved.
- Draw sources are data: `InstanceStream{view table, field→attribute map, mesh/material set}`; compute pass
  does culling + LOD → indirect draws. Multi-threaded recording per pass group.
- Engine pass libraries the module instantiates, wires, or replaces: `terrain_cbt` (map-rendering `leb.rs` +
  RedAlert `cbt.glsl`; surface appearance from the material tilesets below), `water_ra` (RedAlert
  `src/draw.cpp:189-610` pass order + shaders; M16), cascaded shadows, fog of war (sensor grid → texture),
  decals, GPU particles, post, UI.
- Models: glTF converted offline to one bone-based format (M11: bones and joints; pieces are joints at weight 1), drawn in two GPU layouts (rigid: one joint per vertex; skinned: four), GPU-driven; piece animation = sim WASM writing `PieceTransform` columns. Superseded in part (2026-11-16): glTF loaded directly, no `.aemodel` (Later improvements, "glTF loaded at run time"); animation by unit scripts and a CPU pose fast path (M14), not `PieceTransform` columns.
- UI: RmlUi behind a C FFI crate, rendered in a frame graph pass. The game ships RML documents, RCSS
  styles, images and fonts under `ui/` and one UI module that declares data models, reacts to events
  from the markup and reads only view tables. Its `ui/` files are client content. See the
  [game UI design](#game-ui-design) and the
  [game client interaction design](#game-client-interaction-design) for input, overlays and commands.

#### Terrain appearance — reusable material tilesets (MrBob's proposal)

Terrain layout and terrain appearance are separate inputs. A map supplies only its heightmap and
gameplay data (resource locations, features, …); artists do not author a unique colour and normal
texture set for every map.

- **Material tilesets** are reusable per environment — a desert set might contain sand, rock and other
  surface layers. Each layer has a tileable albedo texture and a matching normal map. Maps reuse the
  same collection; a custom look replaces the textures, not the shader.
- **Projection follows surface orientation**: planar tiling on upward-facing ground, duoplanar
  projection on steep slopes and cliffs, and duoplanar or triplanar where the material setup calls
  for it.
- **Two-level blending**: geometry normals give the broad transitions between flatter ground and
  cliffs; the tileset normal maps' pixel normals break those transitions up with fine detail. This is
  the central point: boundaries between materials become irregular and detailed instead of a smooth
  line determined only by terrain slope.
- **The shader assembles the appearance**: material masks are generated procedurally from surface
  orientation and normal-map detail, then used to blend the tileable layers. The same setup therefore
  works across different heightmaps without repainting terrain appearance per map.
- **Map data**: `.aemap` keeps gameplay type/material masks (passability, terrain type, resource
  placement); per-map colour and normal textures are not required.
- **M3 validation**: demonstrate the shader on an existing heightmap and document the shader source or
  the blending logic, the tileset structure with texture counts/sizes/formats, the engine inputs and
  controls, and how tilesets are shared and replaced. The intended result is less duplicated artwork
  and texture data, more consistent environments, and a split workflow: map creators own layout,
  material artists own reusable surface libraries.

### Content, session, networking

- `ae_vfs`: layered directories + archives, manifest (`name`, `version`, `depends`, `kind`), per-file hashes →
  synced content root (the client-only `ui/` namespace and skins excluded).
- `ae_catalog`: data files → schema-validated prefabs (`DefId`); explicit `extends`; economy/armour are just game components.
- `.aemap`: one archive (height, gameplay type/material masks, water field, start positions, metadata).
  Terrain colour and normal detail come from shared material tilesets, not per-map textures. `ae_map`
  bakes nav grids, render error pyramid, shore travel-time field from it.
- Hot reload: render module, shaders, UI documents, styles and the UI module always; catalogue at tick boundary (dev/single-player);
  sim module when schema-compatible (not built: TODO, "Sim module hot reload").
- `ae_net`: relay-paced lockstep (`TickBundle{tick, commands}`), adaptive input delay, QUIC (`quinn`),
  schema-versioned commands with 64-bit ids; handshake checks engine, module, schema, content hashes.
  Late join v1 = fast-forward from command log. Teams/allyteams/neutral are engine-level.

## Benchmarking and profiling (in place from M0)

Goal: catch regressions and find bottlenecks per subsystem, without launching the whole engine.

**Benchmark layers**

| Layer | What it measures | How |
|---|---|---|
| Micro (`cargo bench -p <crate>`) | One function or kernel: chunk dispatch call cost, command merge, digest, flow-field build, ORCA step, grid queries, frame graph bake, barrier planning | `criterion` benches in each crate |
| Subsystem (`ae-tool bench <name>`) | One crate driven by a synthetic world, no window, no GPU, no network: `sim-dispatch`, `nav`, `spatial`, `sensors`, `framegraph-bake`, `net-loopback` | `ae_bench` crate with seeded world generators (N entities, archetype mix, map size) so every service runs standalone. Ports `pathfinding/src/bin/navbench.rs` and `ecs_sim/examples/presentation_bench.rs`. |
| Scenario (`ae-headless --bench <scenario>`) | Whole sim tick on recorded replays and scripted scenarios at 1k/10k/50k units, per worker count | Per-system and per-service time, tick median / p99 / max, scaling curve, memory |
| GPU (`ae-client --bench <scene> --frames N`) | Per-pass GPU time on fixed camera paths | Vulkan timestamp queries per frame graph pass; runs only where a GPU runner exists |

**Regression detection**
- Every bench writes one JSON record (commit, machine id, metric, value, spread) into `bench/results/`;
  `ae-tool bench-diff <base> <head>` prints a table and fails above a per-metric threshold.
- Deterministic counters alongside wall time, because they are noise-free and gate CI reliably: guest fuel
  per system (wasmtime fuel in dev builds), flow-field expansions, node counts, command counts, bytes
  copied, allocations. A fuel increase on an unchanged scenario is a real regression, on any machine.
- Wall-time benches run on one pinned machine (nightly); counter benches run on every PR.
- Each milestone's exit numbers (10k/50k digests and timings) become permanent scenario benches.

**Consent before measuring**
- No performance measurement or benchmark runs without the user's explicit consent, given for that
  run. The user may have other work running on the machine, and wall times taken alongside it are
  inconclusive.
- Before measuring, ask the user to stop whatever else runs and to commit the machine to the
  benchmark. If they do not, postpone every measurement to the last stage of the task.
- Deterministic counters (fuel, expansions, command counts) and digests are not timings. Tests that
  check them run without asking.

**Tracy (optional, cargo feature `tracy`; zero cost when off)**
- `ae_profile` crate: thin macros over `tracy-client`, compiled to nothing without the feature.
- Zones: tick phases, each schedule layer, each system, each row-range job per worker, command merge, each
  native service stage, copy-layer stages, frame graph bake, per-pass recording, submit/present.
- Guest zones: `host_profile_begin/end` imports, linked as no-ops when profiling is off, so game modules can
  mark their own hot spots; module function names resolved for the sim module.
- GPU zones: per-pass timestamp queries reported as Tracy GPU zones.
- Plots: entity and archetype counts, fuel per tick, queue depths, view lag, memory per arena.
  Frame marks for sim tick and render frame separately. Lock contention on the job pool.
- Also enable wasmtime's `perfmap`/`jitdump` profiling option so `perf` can see into guest code.
- The same per-system timings feed the editor's schedule graph and a built-in overlay, so basic numbers are
  available even without Tracy attached.

## Editor and visual tooling (exploratory, optional)

What Godot and Unreal do, and what fits this architecture. Sourced from my knowledge of both engines, not from
a fresh review of their code.

| Idea | Where it comes from | Fit for AssembleEngine |
|---|---|---|
| Inspector generated from reflected properties + hints (range, enum, asset type) | Godot `@export`, Unreal `UPROPERTY` meta → Details panel | **Take, nearly free.** The component schema already exists; add editor hints per field (label, range, unit, enum, reference kind, tooltip). |
| Editor attaches to a running game in another process; live tree, live property edits | Godot remote scene tree / debugger | **Take.** `ae_inspect` protocol over a local socket to `ae-client`/`ae-headless`. Edits travel as synced dev commands, so they stay deterministic and land in replays. |
| ECS debugger: archetypes, processors, fragment access, timings | Unreal Mass Entity debugger | **Take.** Archetype/table browser plus the schedule graph (layers, read/write conflicts, per-system cost from dev-mode fuel). |
| Render graph visualiser | Unreal RDG Insights | **Take.** Already have `.dot`; make it live with pass timings and resource lifetimes. |
| Spreadsheet editing of definition rows | Unreal Data Tables / Data Assets, Godot Resources | **Take.** RTS balance is table work: grid view over catalogue defs, with `extends` shown as inherited/overridden cells (Unreal "data-only Blueprint", Godot inherited scenes). |
| Hierarchical tags | Unreal Gameplay Tags | **Take.** Replaces Recoil's 32 category bits. |
| Import pipeline with per-asset settings and a hash-keyed derived cache | Godot `.import` sidecars, Unreal Derived Data Cache | **Take.** Same mechanism as the map bake cache. |
| Play-in-editor with several clients and network emulation | Unreal multiplayer PIE | **Take.** Editor launches N clients + relay with injected latency/loss; determinism adds replay scrubbing and step-by-tick for free. |
| Terrain sculpt/paint, splines, foliage painting | Unreal Landscape, Godot terrain plugins | **Take, later.** Map editor on top of the terrain patch stream, with live nav and sensor overlays. Recoil games already do this in-engine (SpringBoard). |
| Material node graph → shader; instances override parameters only | Unreal Material Editor / instances, Godot VisualShader | **Take, later.** Graph compiles to SPIR-V; fits "pipelines are validated content"; instance = parameter block. |
| Particle systems as data-oriented module stacks compiled to CPU VM or compute | Unreal Niagara | **Take, later.** Effect graph → compute shader; the modern replacement for Recoil's CEG. |
| Behaviour as data-oriented state machines | Unreal StateTree (built for Mass), Behavior Trees, Godot AnimationTree | **Take, later.** Graph compiles to tables run by one batch WASM system; also covers unit piece animation. |
| Frame graph as an editable node graph | (follows from our design) | **Possible.** Topology is already a descriptor, so it can be authored as data instead of code. |
| Data-driven modifiers with duration and stacking | Unreal Gameplay Ability System effects | **Possible.** Natural front end for the damage/economy reduction streams. |
| Editor extended in the game's own script language | Godot `@tool` / EditorPlugin, Unreal Editor Utility Widgets | **Take.** Game archives ship editor panels as WASM modules. |
| General-purpose visual scripting | Unreal Blueprints, Godot VisualScript | **Skip.** Godot removed VisualScript in 4.0 for lack of use; Blueprint's per-node VM is the per-call cost this engine exists to avoid. Domain graphs above cover the designer use cases. |
| Scene tree / actor object model; editor and game in one process | Godot nodes, Unreal actors | **Skip.** Conflicts with ECS-as-truth; a separate editor process also survives game crashes. |

**Proposed shape:** `ae-editor` is a separate executable that attaches to a running client or headless sim.
Shell and dev panels in `egui` (fast to build, suits inspectors); in-game UI stays RmlUi. Everything the
editor shows is derived from the schema, the catalogue, the schedule and the frame graph descriptor.

**What this costs the core plan now** (cheap early, expensive to retrofit):
- M1: editor-hint metadata in the schema descriptor; hierarchical tags; dev commands as a synced command class.
- M3: frame graph descriptor loadable from a data file as well as built in code.
- M6: catalogue and map files in a stable, round-trippable text form; import settings + hash-keyed cache.

Editor milestones (after the core they depend on):
E1 (after M1) inspector, archetype browser, schedule graph, tick step/pause ·
E2 (after M3) live frame graph view, profiler via Tracy ·
E3 (after M6) catalogue grid editor, multi-client play-in-editor, replay scrub ·
E4 (after M7) map editor · E5 material, effect and state-machine graphs.

## Workspace (`/home/ak/AssembleEngine`)

`crates/`: `ae_abi`, `ae_ecs`, `ae_wasm`, `ae_sim`, `ae_jobs`, `ae_nav`, `ae_terrain`, `ae_map`, `ae_spatial`,
`ae_sensors`, `ae_framegraph`, `ae_render`, `ae_render_abi`, `ae_vfs`, `ae_catalog`, `ae_net`,
`ae_replay`, `ae_save`, `ae_ui` (RmlUi FFI), `ae_inspect`, `ae_profile`, `ae_bench` · `sdk/`: `ae-sdk`, `ae-sdk-macros`, `ae-render-sdk` ·
`bins/`: `ae-client`, `ae-headless`, `ae-relay`, `ae-tool`, `ae-editor` (optional) · `games/sandbox` · `spikes/`.

Lift map (key sources): `ecs_sim/src/engine/{abi,flecs,schema,schedule,preentity,hash,publish,presentation,stage}.rs`,
`ecs_sim/vendor/*`, `ecs_sim/guest/src/lib.rs`, `ecs_sim/src/render/{frame_graph/*,executor,thread,device,swapchain,memory,pipeline}.rs`,
`pathfinding/src/{nav/*,avoidance,collision,terrain,par,workers,math}.rs`, `map-rendering/src/{leb,heightmap}.rs` + shaders,
`RedAlert-graphics/shaders/*`. `guest.rs` is rewritten (thread-local bound). Not lifted: pathsim `sim.rs`/`app.rs`
wholesale, `vkflecs-baseline/src/render_graph.rs`, RedAlert C++ host code.

## Roadmap

| M | Scope | Exit criteria / verification |
|---|---|---|
| **M0** Workspace + spikes | `git init`, workspace skeleton, flecs vendor + patch building, frame graph crate, `ae_nav` without macroquad, `ae_profile` (Tracy feature) + `ae_bench` + `bench-diff`, risk spikes (below) | `cargo test --workspace` green incl. lifted 22 frame-graph tests; spike reports with numbers; first benches (frame graph bake, nav) recorded and diffable |
| **M1** Parallel sim core | seam, column arena, worker instances, layered scheduler, command merge, events, cadences, schema section, SDK derive, digest, `ae-headless` | sandbox game at 10k/50k entities: identical digests at 1/2/4/8/16 workers and debug vs release; ≥5× on 8 cores. `ae-headless --game sandbox --units 50000 --ticks 3000 --workers N --digest` |
| **M2** Native services | `ae_nav` via columns, movement classes incl. water/hover/amphibious, `ae_spatial`, terrain patches | 10k units cross a map with water near pathsim's tick budget; golden-hash tests; `ae-tool navbench --scaling` |
| **M3** Render module + terrain | depth/MRT, declaration ABI, reflection, instance streams + GPU culling, `terrain_cbt` with reusable material tilesets (orientation + pixel-normal blending), threaded recording | `ae-client` shows terrain + 10k units from M2; terrain tileset demonstrated on an existing heightmap and documented; topology hot-reload without restart; validation layers clean |
| **M4** Copy layer + fog | `ae_sensors`, rule executor, ghosts, radar degradation, interpolation, fog pass | two observers see different worlds; property test: no hidden field reaches a view; view build < 2 ms at 10k |
| **M5** Lockstep + replay | `ae_net`, `ae-relay`, replay verify, desync bisect, cross-platform CI | 4 clients with injected latency/loss in sync 30 min; replay digests equal on Linux + Windows; injected desync localised |
| **M6** Content + mini-game | VFS, catalogue, `.aemap`, command queues, factories, economy as components, damage reductions | playable 2-faction skirmish defined only by an archive; bot-vs-bot headless golden digest |
| **M17** Formatting + lints (done) | rustfmt with `max_width = 120`, a pinned toolchain, one mechanical reformat, clippy warnings fixed, a tracked pre-commit hook that gates both | `tools/fmt.sh --check` and `cargo clippy --workspace --all-targets -- -D warnings` clean; a commit that breaks either is refused; pinned digests unchanged |
| **M8** RmlUi + game UI | First cut built: a widget sandbox with guest-declared panels, read-only observer views, widget hot reload and MSDF composition. Revised (2026-11-26) to game-authored RML/RCSS, declared data models and markup events in one UI module per game; see [Game UI design](#game-ui-design) | The Skirmish HUD and intelligence panel run from the package's RML in the client and in captures. Panels block world input. Paths outside `ui/` and invalid model changes are refused. Document and style edits reload while the client runs. |
| Later | **M11** glTF models + skinning · **M12** lights + HDR scene target (medium) · **M13** HDR output (lower) · **M14** unit scripts (done) · **M15** fully bindless resources (done) · **M16** RedAlert-graphics survey and port (water first, done) — see "Planned milestones M11–M16" · M7 water + shadows + particles + decals · M9 AI hosting + save/load + snapshot late-join · M10 tooling, second nav level, async compute, runtime multi-module sim | |

### Game UI design

Decided with the user (2026-11-26): games define their UI as they like. A game writes its documents
in RML and RCSS and decides how the UI reacts to events. The engine owns the RmlUi core, input
routing, text and all rendering. The game's UI code is trusted like its sim and render modules. The
boundaries that remain stop outside exploits and enforce the view filter. They do not limit what the
game author can build.
This replaces the M8 first cut, whose fixed widget kit was built for untrusted widgets.

#### Ownership

| Owner | Responsibility |
| --- | --- |
| Engine | RmlUi runtime and the C++ shim (`ae_ui`), the file interface, fonts and MSDF text, textures, the frame-graph UI pass, the input router, hot reload, the filtered observer view |
| Game package | `.rml` documents, `.rcss` styles, templates, images and fonts under `ui/`, the data models those documents bind, and one UI module that handles their events |

What still holds:

- RmlUi reads files only through the VFS, inside the game's `ui/` namespace. Paths are checked as
  `check_ui_module_path` does today: no absolute paths, no `..`, no reads outside the package.
- The UI module never receives RmlUi pointers or element handles, as guests never see flecs. It
  talks to the engine over a versioned ABI of declarations, events and commands.
- The UI module reads only the observer's filtered view tables, so it cannot show what the
  observer must not see.
- Fuel and memory limits stay on the UI module, sized as guards against bugs. A runaway loop or a
  leak must not freeze or exhaust the client. They are not a security boundary.

#### Package layout

```
games/skirmish/
  manifest.json        "ui_module": "ui/module.wasm"
  ui/module.wasm       the game's one UI module
  ui/hud.rml           documents
  ui/intel.rml
  ui/style.rcss        styles and templates, linked from the documents
  ui/templates/window.rml
  ui/images/*.png
  ui/fonts/*.ttf
```

`ui_module` replaces both `ui_controller` and `ui_widget` in the manifest. A game has at most one.
The `ui/` namespace stays out of the synced content hash.

#### Documents and files

The stub `FileInterface` becomes one backed by the VFS, rooted at the package's `ui/` directory
and bounded in file size. Documents can then `<link>` stylesheets, use `<template>`, `@import`
styles and load `<img>` sources from the package. The UI module opens documents by path and shows,
hides or closes them. Several documents can be open at once; RmlUi keeps their order and
`z-index`. The engine opens no document on its own: the module's first update opens what the game
starts with.

#### Data models

The UI module declares its data models once, at start: each model's name, its fields and their
types (bool, integer, float, string, structs, and arrays of either), and the names of its event
callbacks. The engine builds them with RmlUi's `DataModelConstructor` and keeps the values on the
host side. Markup binds them with RmlUi's data bindings: `{{ }}`, `data-if`, `data-for`,
`data-class-*`, `data-style-*`, `data-attr-*`, `data-value` and `data-checked`. The two-way bindings
write the host-held value and queue a change event for the module. The module changes values by
field path or replaces whole arrays. The engine applies a change only when the value differs and dirties
only the variables it touched.

The first encoding is JSON, as the M8 ABI uses today. A binary encoding comes only if a measurement
shows the cost.

#### Events from markup

Markup says which events it emits, with RmlUi data events:

```html
<button data-event-click="build('barracks')">Barracks</button>
<input type="range" data-event-change="volume(ev.value)"/>
```

Each declared callback name is bound with `BindEventCallback`. When RmlUi calls it, the engine
queues `Event::Ui { document, model, name, args }` for the module, with the arguments converted
from RmlUi variants. The game names its events and their arguments, so the M8 scheme of host-made
action IDs, `Click { id, button }` and numbered message topics goes away. Event parameters such as
the mouse button, modifiers and an input's value reach the markup through `ev.*`.

#### The UI module

One instance per game, with private memory and the observer view imports of the M8 sandbox.

| Export | Role |
| --- | --- |
| `ae_ui_version` | ABI version; a mismatch is refused |
| `ae_ui_init` | Returns the declaration: data models, their fields and event callbacks |
| `ae_ui_update` | Reads a batch of events from the inbox and returns ordered commands |

Events in the batch: UI events from markup, view publication and observer reset, document load and
failure results, and later the input, query and gameplay events of the
[interaction design](#game-client-interaction-design). Commands: open, show, hide and close a
document, and model changes. Overlays and command intents join them in later slices. The host calls
`ae_ui_update` when a view is published and when events are pending. It validates the commands
against the declaration and reports a failed command back to the module as an event.

A changed observer drops the module instance, its data models and its open documents, then starts
them again for the new observer, as the M8 session does today.

#### Input

SDL events reach RmlUi as they happen: pointer move, button down and up, wheel, keys and text
input, with modifiers and in drawable pixels. RmlUi's `Process*` calls report whether the UI used
an event, so any element with `pointer-events: auto`, a panel background included, blocks clicks,
wheel and drags from reaching the world. Hover and `:active` styles follow the real pointer. A
focused text field takes the keyboard. Unclaimed events go on to the module and the camera. The
interaction design's first slice, the shared input router, delivers this.

#### Rendering

The UI pass, MSDF text and premultiplied composition stay. Added:

- `LoadTexture` decodes package images through the VFS and uploads them. `GenerateTexture` serves
  RmlUi's own generated images.
- Clip masks, so rounded and transformed elements clip correctly.
- Package fonts, registered with `ae_text` so parley can shape them.
- Later, when a game needs them: font effects (shadow, outline), gradients and filters.

The atlas resets itself when it fills, instead of failing every redraw until the next reload.

#### Hot reload

A changed `.rml`, `.rcss`, template or image clears RmlUi's style sheet and template caches and
reopens the open documents. The data models live on the host, so the UI keeps its values. A changed
UI module starts a new instance from `ae_ui_init` and resets the models. A rejected reload keeps the
previous documents or module.

#### Progress

The M8 first cut on `game-client-ui` built `ae_ui` with vendored RmlUi 6.3, the C++ shim, a parley
font engine on the MSDF atlas, and a frame-graph UI pass before present, readback or HDR encode. On
top of it sat a widget sandbox: several Wasm widgets per game that declared panels from six item
kinds at four corner anchors, composed by the host with its own `widget.rcss`, and a controller
module that loaded and messaged them.

Slices 1 and 2 replace the widget sandbox (2026-11-26):

- **Package files.** `ui_module` in the manifest names the module. RmlUi's file interface reads
  through the package (directory, archive, or for a game in this checkout its `content/` directory
  with the module from Cargo's output). Every path, including ones RmlUi joins from `<link href>`,
  must pass `ae_vfs::check_ui_path`, and a directory read refuses links that resolve outside `ui/`.
  Files are capped at 16 MiB. `ae-tool pack --ui-module` adds the module; `ui/` stays out of the
  synced content hash, so a pack with and without the UI hash the same.
- **Data models.** `ae_ui_init` returns the declaration. Values live in a Rust tree (`model.rs`)
  that one custom `Rml::VariableDefinition` per shape (scalar, list, struct) reads through C
  callbacks; RmlUi resolves every access from the bound top-level variable, so replacing a value
  never leaves RmlUi holding a stale pointer. `Set` checks the value against the declared type and
  dirties only a changed top-level variable. Names RmlUi reserves (`ev`, `it`, `size`, ...) are
  refused.
- **Events.** `data-event-*` callbacks queue `Event::Ui` with the document and arguments; RmlUi
  parses every number literal as a double, so integral values reach the module as JSON integers.
  Two-way bindings queue one `Changed` per top-level variable. A refused command logs why and
  queues `Failed`. The host runs up to four module rounds per frame.
- **Skirmish.** `ui/hud.rml`, `ui/intel.rml` and `ui/skirmish.rcss` in its content directory, and
  the `ae-skirmish-ui` crate. The intelligence panel is shown and hidden instead of reloaded; the
  roster is a `data-for` list, eight contacts a page.
- **Redraw.** The UI renders again only when a command changed a value or a document, on hover
  changes, on a click an element took, and on resize.
- **Input, slice 3 (2026-11-26).** The window pump (`ae_render::window`) reports SDL input in
  order as `Input` events: motion, button down and up, wheel, key down and up with RmlUi key
  numbers and modifier bits, text, pointer leave and focus loss, at window fractions so they map
  onto drawable pixels at any pixel density. The client's router (`bins/ae-client/src/input.rs`)
  hands each one to RmlUi first and builds the world's clicks, drag, wheel and toggle keys from
  what is left:
  - A button belongs to whoever took its press until release. A press RmlUi takes (an element
    other than the root under the pointer, so a panel background counts and a
    `pointer-events: none` body does not) gives the world no click and no drag, even if it ends
    over the map. A drag that starts on the map stays the camera's over a panel. Every release
    reaches RmlUi, so its active state resets.
  - A wheel turn over an element is the UI's. RmlUi scrolls instantly, because the UI does not
    redraw every frame.
  - A click is a press whose pointer never got 6 window units from where it went down, so a
    shaky press is still a click and a drag that returns to its start is not.
  - A focused text field or text area takes keys and text: toggles, Escape-to-quit and the held
    movement keys are off, and SDL text input (and an IME) is on only then. Escape leaves the
    field; a press on the world, or hiding or closing its document, takes focus from it.
  - Focus loss releases every held button in RmlUi and forgets the world's presses.
- **Reload, slice 5 (2026-11-26).** The windowed client checks the module and every file under
  `ui/` (or the archive) every 400 ms. On a change it hashes the module bytes:
  - The same bytes as the module last started or tried, with that module running: the open
    documents reload in place (`Context::reload`, the bridge's `ae_ui_reload`). RmlUi's style
    sheet and template caches are cleared, every open document loads again, each is stacked as it
    is now (a click pulls a document to the front, so this is not the opening order) and shown or
    hidden as before, and the old ones close. The data models are untouched, so the new documents
    bind the current values. Focus and scroll positions are lost. If a document cannot be read,
    the new copies close and the open documents stay; RmlUi loads malformed markup and styles as
    far as it can, with warnings, so only a missing or unreadable document fails. File textures
    are released, so an edited image is read again.
  - Other bytes, or a stopped module: the module starts again from `ae_ui_init` and the models
    reset. A module that fails to compile, start or pass declaration validation keeps the running
    UI (all three happen before the context is reset), and the documents then reload as above.
    Its hash counts as tried, so later style edits reload without trying it again.
  - Fonts: the set of `ui/fonts/` files is hashed by path and bytes. When it changes, the text
    system starts from the system fonts alone (`Context::clear_fonts`) with a fresh glyph atlas,
    and the current files register, so a removed or replaced face is gone.
  - A failed image load gets a texture handle with no image, whose draws are skipped. RmlUi keeps
    a load that returned 0 failed until shutdown, but forgets a handle when textures are
    released, so an image that was missing is read on the next reload.
  - A two-way binding that writes back an unchanged value, as a checkbox does when its document
    binds, raises no `Changed` event.
- **Atlas.** A full glyph atlas starts over once and lays out again, instead of failing every
  redraw until a document reload.
- **Images, clip masks and fonts, slice 4 (2026-11-26).**
  - The UI pass (`crates/ae_render/src/ui.rs`, `shaders/ui_common.glsl`) is on the global set:
    each slot's vertices are one slotted storage buffer, and the MSDF atlas and every image are
    sampled handles with one shared linear sampler, chosen per draw by an 80-byte push block. It
    owns no descriptor set or pipeline layout, so `tests/bindless_only` passes again; it had
    failed since the first RmlUi commit.
  - `LoadTexture` reads a package image through the UI file interface (so the `ui/` path rule
    and the 16 MiB cap apply) and the `image` crate decodes PNG or JPEG, at most 4096 pixels a
    side, which every Vulkan 1.3 device supports. `GenerateTexture` takes RmlUi's own pixels.
    Images keep straight alpha, upload as sRGB, and are premultiplied in linear light in the
    shader. A frame lists the images its draws use; an image keeps its `Arc` while RmlUi holds the
    texture, so it is uploaded once. When no frame slot draws one any more, its handle is retired
    and the image destroyed once every slot has waited for its frames. A package reload releases
    RmlUi's file textures, which it otherwise caches by path, so an edited image is read again.
  - Clip masks are a stencil counter, as in RmlUi's GL3 backend: the bridge sends each triangle
    list as paint (with the counter value to test, or none) or as a mask write (set, set inverse,
    intersect). The UI pass has its own transient attachment, `ui.mask` (D24S8, else D32S8, else
    D16S8, as the device supports), cleared each frame and sized to the target; a graph that
    declares a resource of that name is refused. Rounded `overflow: hidden` boxes and transformed
    clipping use it; plain rectangles still use the scissor.
  - Package fonts: every `ui/fonts/*.ttf`, `.otf` and `.ttc` (32 MiB each at most) is registered
    with `ae_text` when the UI module starts, so documents name its families. The same bytes
    register once per client. A file that is not a font is reported and skipped.
  - Skirmish shows an emblem from `ui/images/emblem.png` in its HUD title.
  - RmlUi learns a document's path for image sources when its `<head>` closes: in a document
    without a head, `src="images/x.png"` resolves from the package root and is refused.

Verified: `ae_ui` tests (module runtime limits, model validation, refused paths, rendered bindings,
markup events, a two-way checkbox, a text field typed into through `data-value` with a backspace,
wheel over a panel and over the bare body, a press released off its button, and a hidden
document's field losing focus); router unit tests for capture in both directions, a shaky click, a press judged at its own position after earlier motion,
the wheel, keyboard focus and Escape, and focus loss; a table test of SDL keys and modifiers
against RmlUi's numbers; the client test that drives the Skirmish module through
clicks on its documents, including a click where its hidden panel was, which reaches the world;
a right-drag and a wheel turn that start on a Skirmish panel background and never reach the
world, while the same over the map do; and a reload test on a package directory, where an edited document reloads and a module declaring
a reserved name leaves the UI running. A 1280×720 offscreen capture from source and from a packed
archive shows both panels, each with zero validation messages.

Slice 4 verified (2026-11-26): an `ae_ui` test that a rounded `overflow: hidden` box sets a clip
mask that its child tests, that a package image reaches the frame with straight alpha and keeps
its `Arc` across renders and is read again after a reset, and that an image over 4096 pixels and
a path outside `ui/` are refused;
an `ae_ui` test that a package font is used by its family name, with DejaVu Sans Mono renamed in
memory to a family no system has (eight `i` measure 96 px against the proportional fallback);
the GPU test `ui_clips_rounded_boxes_and_draws_images_and_text`, where a pixel inside the box's
scissor but outside its 40 px corner stays the white body (it is red with the stencil test
turned off), a half-alpha sRGB image over white reads 205 (196 if premultiplied twice, 224 if
blended as sRGB codes), MSDF text draws, an image replaced by another and then an empty feed give
their sampled handles back, and validation reports nothing; the client's reload test with a font
in `ui/fonts/`; and 1280×720 Skirmish captures from source and from a packed archive with the
emblem and both rounded panels, each with zero validation messages.

Slice 5 verified (2026-11-26): an `ae_ui` test that reloads three documents after a style edit
and an added image, where a value set before and a value a checkbox wrote survive, the edited
width applies, the image that was missing is read, a hidden document stays hidden, the stacking
after a click is kept (a reload in opening order fails it), binding raises no event, and a
reload with a document gone keeps every open document; the font test, where clearing the package
fonts falls back and registering again restores the monospace width; the client's reload test
with the Skirmish module, where `intel_open` stays false (only a click sets it) across a markup,
a style and a font edit, the hidden panel stays hidden, a removed font is unregistered, a style
edit applies while a rejected module is on disk, and a changed module resets the value; and the
windowed client with validation on, where an edit to `skirmish.rcss` and its revert while it ran
logged two document reloads, with 2,139 frames in 16 s and zero validation messages.

- **Unclaimed input to the module, UI ABI version 3 (2026-11-26).** The router hands the hud
  (`Panels::unclaimed`) every pointer move and each press, release, wheel turn and key no panel
  took; the hud queues them as module events in drawable pixels:
  - `viewport` (after `started` and on every resize), `pointer` with `over_ui` (an element other
    than the root is under it, RmlUi's `IsMouseInteracting`), `pointer_left`, `button` (a press
    no element took and its release wherever it lands, with `click` by the router's 6-unit rule),
    `wheel` (only when no element took it), `key` (while no text field has focus, in RmlUi's
    `KeyIdentifier` numbering, with `ae_ui_sdk::key` constants; a release only after a press the
    module saw, so a key held while a field takes focus still releases) and `focus_lost`.
  - Order: before each input event the hud moves the markup events raised so far into the batch,
    so a button's `ui` event comes before the key pressed after it. Consecutive pointer moves
    coalesce into the last. At most 512 input events go in one batch; more are dropped and
    reported.
  - The module observes this input; the world still gets the same clicks, drags, wheel and keys
    (Escape still quits). Letting the module capture the pointer or claim input is the
    interaction design's later slices.
  - `VERSION` is 3 and a module of another version is refused, because a version 2 module drops
    every batch with an event it does not know.
  - Skirmish toggles its intelligence panel with `I` (no Ctrl, Alt or Meta), as its button does.

Unclaimed input verified (2026-11-26): a router test of what the module gets, in order (a press
taken by a panel sends nothing, a world press released over a panel sends both halves, a wheel
over a panel nothing, a key held while a field takes focus its release, a key pressed in the
field nothing, then pointer leave and focus loss); a module test that a version 2 module is
refused and one that pins the JSON of every input event; a client test with the Skirmish module
at 1600×900 drawable pixels, where positions come in pixels, two moves coalesce, `over_ui`
follows the panel, the button's `toggle_intel` comes before the `I` press after it, and `I`
toggles the panel through the module; and the windowed client, 698 frames in 6 s with zero
validation messages.

- **Claims, screen positions and module selection, UI ABI version 4 (2026-11-26).**
  - `claim { buttons, wheel }` takes those buttons' presses no element takes, and the wheel
    steps, from the world. The router (`Panels::claims`) tracks a claimed press like a world
    press, but it adds no world click or drag. The module still gets both halves, with `click`.
    The claim applies from the next batch. A press stays with whoever had it until release,
    even if the claim changes meanwhile. A module restart (`Claims::generation`, bumped in
    `Hud::stop`, so also on an observer change or a module edit) ends a claimed press without
    its release, and so does focus loss.
  - `View::screen(row)` (import `view_screen`): where the row stands in drawable pixels. The
    hud projects the table's `Body.x`/`y` at the ground height through the frame's camera
    (`hud::Camera`, the matrix `ground_at` inverts), at the view's tick. Units draw
    interpolated, so a moving one can be up to a tick ahead of its position. The camera is the
    previous frame's: the hud runs before this frame's pan, zoom and orbit apply. It is computed
    when the module runs and kept while the table, camera and extent are unchanged.
  - `select { ids }` becomes `UiInput::Choose`, stamped with `UiView::epoch` (observer changes
    so far, since view ids restart with a new observer). The sim drops a choice from another
    epoch and keeps only ids that are `Own` in its current table. The selection drives the
    existing highlight class and the right-click move path. `UiInput` is no longer `Copy`.
  - Skirmish claims the left button:
    - a click selects the nearest own unit within 24 px;
    - a drag of 6 px or more selects own units in the box, which `ui/select.rml` draws (opened
      first, so below the panels) through `data-style-*` bindings;
    - Shift adds, and a click on empty ground clears.

    The selection drops units no longer own in the view, and the HUD shows the count. The
    client's 120-unit ground-radius left click remains for games without a module or claim.

Claims and selection verified (2026-11-26):
- a router test: a claimed click and right drag give no world click, drag or zoom, and the
  module gets both halves; a press a panel takes is not claimed; a claim dropped mid-press
  keeps the press the module's; a restart and a focus loss each end a claimed press, and the
  next press is the world's;
- a module test of the `view_screen` import and one that pins the JSON of `claim` and `select`;
- a client test that ground points on a coast map, projected through `hud_camera` (yaw 0.7,
  pitch 0.6, 1600×900), come back within a cell through `ground_at`, the click path (with the
  screen's y flipped it fails);
- a sim test (crossing, observer 0): a choice keeps the two own ids and drops an unknown and a
  foreign one, the two units stream with the highlight class, an observer switch clears the
  selection, and a choice from the old epoch is dropped;
- a client test with the Skirmish module, a camera mapping world to pixels at 800×450 and four
  rows. A drag shows the box at its exact rect and picks the two own units under it, not the
  enemy between them, with no world click or drag. Clicks pick 11, Shift adds 7, empty ground
  clears. A right click is still a world click. An observer change mid-press ends the press,
  and the new module claims again and stamps epoch 1. Without the claim reaching the router,
  the test fails;
- the windowed client, 694 frames in 6 s, and a 1280×720 capture showing "0 selected", each
  with zero validation messages. Neither run had mouse input.

Not built yet:
- a selection outline from the renderer's per-frame unit placement, ground rings, and other
  overlays through validated draw lists (the selection is still the highlight class, and the
  drag box is the game's markup);
- screen-to-ground and placement queries;
- the module's command intents (right-click orders are still the client's);
- claims on keys;
- focus and scroll positions across a reload; font effects, gradients, filters and render-to-texture
(`SaveLayerAsTexture`, `CompileShader`), which RmlUi's default interface leaves empty. The UI redraws on a change, a tick, hover, a press or typing, not every
frame, so RmlUi transitions and animations do not run between them. A `data-class-*` or other
attribute binding on a `data-for` element itself can run before the loop drops rows that no longer
exist and logs a warning; bindings on a child do not.

#### Implementation slices

1. **Documents from the package** (done). The VFS file interface, `ui_module`, one module with open, show,
   hide and close. Port the Skirmish HUD to `ui/hud.rml` and a stylesheet. Verify that paths
   outside `ui/` and oversized files are refused, and that a capture shows the same HUD.
2. **Data models and data events** (done). The declaration in `ae_ui_init`, model changes, event
   callbacks. Port the intelligence panel, with its roster as a `data-for` list. Verify that
   unknown fields, wrong types and undeclared callbacks are rejected, and that a click in the
   document reaches the module with its arguments.
3. **Input router** (done). Real button, wheel, key and text events into RmlUi, and consumption by panels.
   This is slice 1 of the interaction design. Verify that a click or wheel turn over a panel
   background never reaches the world.
4. **Images, clip masks and package fonts** (done). Verify an icon and a clipped rounded panel in a GPU
   capture with zero validation messages.
5. **Hot reload of documents and styles** (done), keeping model values. Verify a style edit while the
   client runs.

### Game client interaction design

The game's UI module is the entry point for client interaction. It owns selection policy,
pointer modes, command bindings, build previews, document lifetimes, and presentation of game events.
The engine supplies a filtered observer snapshot, an ordered event stream, queries against that
snapshot, and draw and command submission backends. The simulation still owns the rules and the
resulting world state. The package's `ui_module` entry point is the bootstrap.

The [game UI design](#game-ui-design) is the starting point: one module per game that opens
documents, declares data models and handles events from the markup. The design below extends that
module's event batch and command list. The M8 widget ABI is replaced, not kept beside it.

#### Data and scheduling

Run the UI module on the client input thread with bounded callbacks. A callback receives one
immutable observer snapshot and a batch of events. It returns ordered requests and local presentation
changes. The host validates them before handing work to the renderer or the input queue. Render
workers read published snapshots independently of UI module execution.

```mermaid
flowchart LR
    SDL[SDL events] --> Router[Input router]
    Router --> RmlUi
    Router --> Module[Game UI module]
    RmlUi -->|Markup events| Module
    View[Filtered observer snapshot] --> Module
    Module -->|Documents and model changes| RmlUi
    Module -->|Overlay lists| Renderer
    Module -->|Player intents| Admission[Command admission]
    Admission -->|TickBundle| Sim[Authoritative simulation]
    Sim --> View
```

| Surface | Proposed contract |
| --- | --- |
| Observer snapshot | Epoch, tick, visible row IDs and presence masks, and schema field descriptors for opted-in data. Include a camera and viewport stamp for screen-dependent queries. |
| Events | Pointer move, enter and leave, button down and up, wheel, key actions and focus loss. Add viewport changes, view publication and reset, document results and markup events, query results, and client-visible gameplay events. |
| Document requests | Open, show, hide and close documents and change data models, as in the game UI design. The module decides which documents take part in an interaction. |
| Queries | Screen-to-ground, point and rectangle picks from the visible view, and bounded placement preview queries. Results carry the request ID and the module generation and the view and camera stamps used to answer. |
| Draw requests | Replace or clear a module-owned overlay layer using typed primitives. Retained layers let the renderer update projection and interpolation between module updates. |
| Command intents | Submit a declared player command with observer references and typed arguments. Return a local request ID and an admission result. Expose actual gameplay outcomes separately through filtered sim events. |

SDL and RmlUi share one ordered input stream. Provide positions in drawable pixels with the
viewport extent and include button state and modifiers. Coalesce pointer motion within a batch while
preserving its order relative to presses, releases and focus changes. RmlUi claims interactive HUD
input first. The module receives the markup's events and can observe whether a pointer event was
consumed. Gameplay input uses the unclaimed events. The module can capture a pointer for a
drag-select or placement gesture. Capture ends on release, focus loss, reload or observer change.
A game can bind Escape to cancel a mode. OS close requests retain system handling.

Use an observer epoch plus a `ViewId` for references crossing the interface. World coordinates and
placement queries name the source view and camera. A new observer epoch clears pending requests,
module state and data models, pointer capture and overlay layers. Reload retires the previous
module generation and its pending callbacks. Queries use public map data and
the observer's filtered entities. A placement preview can say that terrain or visible occupancy
blocks a footprint, or that placement is uncertain in unexplored or obscured space. Keep gameplay
events opt-in and filter them at observation time by audience and field visibility, using the same
rules as view rows. Deliver them on the local event stream with tick and sequence metadata.

#### Rendering and authority

Start with a bounded draw list for screen rectangles and labels, ground lines and rings, footprints,
unit highlights and preview meshes. A highlight carries view references and style. A preview mesh
carries a package asset reference and transform. The engine resolves these references and validates
counts, dimensions, coordinates and styles. The game chooses what to draw, and the renderer owns
pipelines, depth, clipping and resource lifetime.

Resolve a highlight against the visible instance stream for the same observer epoch. Reuse the
renderer’s per-frame unit placement for the selection mask so the outline follows the interpolated,
posed model. Composite the mask edge with explicit scene occlusion after tonemapping and before
HDR encoding. Ground overlays and previews use the scene depth and an explicit water policy.
Screen-space drag boxes can sit above the world overlays and below the HUD. Radar contacts and
ghosts can use their permitted position markers. Their rendering follows the filtered row's
visibility and geometry, including when the source unit disappears from sight.

Keep selection, command hover and placement mode in module memory. To issue an order, submit an
intent against a game-declared command schema. The schema identifies actor and target references
and plain arguments such as a position, facing or definition ID. The host validates the local
player, allowed command type, payload shape, observer epoch and actor control. Trusted code resolves
the admitted `ViewId` fields into simulation entity IDs and sends the ordinary `TickBundle` command
through the current input path. The sim checks game rules deterministically when it applies that
bundle, including ownership, resources, technology and final occupancy. Lockstep and replay
continue to use the existing command format. Admission means the command was queued. Placement
success or rejection comes from the game's filtered result.

For example, Skirmish can enter a build mode from a markup event, raycast the pointer onto the
map, and choose grid snapping and rotation. It draws a footprint and a translucent model from the
preview result. A click submits the game-defined build intent. Its sim handles resources, spatial
conflicts, and construction, and a visibility-scoped result updates the module. The same
interface lets another game use movement arrows, attack targets or a different construction model.

#### Implementation slices

1. Add the versioned event batch and a shared input router. Verify pointer capture, UI click
   consumption, high-DPI coordinates, focus loss, and ordering of motion and button events.
   The router is built (game UI slice 3, `bins/ae-client/src/input.rs`), and the input the panels
   leave reaches the module as UI ABI version 3 events. Pointer capture is a claim the module
   makes ahead of the press (version 4), since the module runs after the batch is routed.
2. Publish epoch-stamped view references for picks and overlays. Move Skirmish selection policy
   into the UI module, then draw a selection outline and a drag rectangle through validated lists.
   Use the existing selection and camera paths as fallback for games without the new module
   exports. Verify that occlusion, interpolation, and observer switches keep overlays consistent.
   Part 1 is built (version 4): epoch-stamped selections, screen positions for picks, and Skirmish's
   selection policy and drag box in its module and markup. The outline and validated draw
   lists are not built.
3. Add typed command intents over existing command streams. Convert Skirmish move and attack-move
   first, with a local route preview. Verify stale and foreign references are rejected and an
   equivalent command log yields the same replay digest.
4. Add footprint and preview-mesh primitives, the bounded placement query, and filtered sim result
   events. Exercise a build from pointer motion through commit, including a conflict after preview.
   Check that a hidden blocker stays undisclosed and that cancelling the preview changes no sim state.

### M17 — Formatting, lints and the commit gate (done)

The workspace has neither a formatter config nor a linter config, and no CI. This stage adds both
gates locally, before more code lands: one canonical format, clippy clean, and a pre-commit hook
that refuses a commit which breaks either. It is the next stage, ahead of M8–M10 and the remaining
M11–M16 work.

**Format: rustfmt, one config, no alternatives.** Decided:
- `cargo fmt` / rustfmt only (no dprint, no custom formatter, no nightly-only options), so the
  command is the one a Rust developer already runs and its output is defined by the toolchain.
- A workspace `rustfmt.toml` with `max_width = 120`; every other option stays at its default.
  Rationale: the existing hand-wrapped code is written mostly at 120 columns or less (69,481 lines
  of Rust; 4,542 lines over 100 columns, 2,348 over 120), so 120 makes the one-time diff the
  smallest and matches the style already in the tree. Defaults elsewhere mean no configuration
  drift and no bikeshedding. rustfmt at its default width proposes 3,765 hunks in the current
  tree; re-measure with 120 before the mechanical commit.
- `edition = "2024"` comes from the workspace, not a duplicated setting.
- A pinned toolchain, `rust-toolchain.toml` (channel 1.98.1, components `rustfmt`, `clippy`,
  targets `wasm32-wasip1-threads` and `wasm32-unknown-unknown`), because rustfmt's output changes
  between releases. The hook, a developer's shell and CI then use the same binary.
- Not formatted: `vendor/` (the patched flecs copy; formatting would fight the patch files),
  `target/`, and generated `.dot`/SPIR-V. Formatting does include the guest crates that are not
  workspace members (`games/*`, `render/*`, `spikes/*/guest*`, `crates/ae_sim/tests/guest`),
  through their own manifests.

**Lints: clippy clean, with determinism as the veto.** The target is
`cargo clippy --workspace --all-targets -- -D warnings`. Measured starting point (this machine,
2026-11-21): the run fails on clippy's deny-by-default correctness lints, `approx_constant` in
`ae_render/src/terrain/heightmap.rs` (eight occurrences) and `ae_spatial/tests/brute_force.rs`
(one); because it stops there, the warning count is not yet known for the whole workspace (the
crates that built report 17 warnings in `ae_ecs` and 23 in `ae_nav`, with their test targets).
Warnings are fixed in reviewable batches, grouped by lint rather than by file, and every batch is
checked by `cargo test --workspace` and the pinned digests.

- **A clippy fix must not change bits.** `approx_constant` is the clear example: replacing
  `0.7071` with `FRAC_1_SQRT_2` changes the generated heightmap and therefore captures and goldens.
  Where the suggested fix would change a digest, a golden or deterministic content, keep the value
  and put a scoped `#[allow(clippy::…)]` with the reason next to it. `suboptimal_flops` (it
  suggests `mul_add`, which is FMA) and similar float suggestions are reviewed by hand in the
  sim and nav code, where the determinism rules already forbid FMA and transcendentals outside
  `libm`. An `allow` is always scoped to the item and carries a comment; crate-level allows need a
  written reason in the commit.
- No lint is enabled beyond clippy's defaults in this stage, except `-D warnings`; pedantic and
  nursery lints are a later decision, after the tree is clean.
- Guest crates are formatted but not clippy-checked here (they build for wasm and some have their
  own manifests); their clippy check joins the guest build step when CI exists. That gap is
  accepted for now.

**The hook: a tracked `.githooks/pre-commit`, installed once.** Git does not clone hooks, so the
repo carries them in `.githooks/` and the setup is one idempotent command,
`git config core.hooksPath .githooks`, documented in the README's build section and in CLAUDE.md.
`ae-tool hooks install` prints and sets it (and is safe to run twice). The hook:
1. Collects the staged paths. A commit touching no Rust, manifest or build input returns at once,
   so a docs-only commit stays instant.
2. With any staged `.rs` file, runs the formatter check over the workspace and the guest crates.
   It fails with the file names and `tools/fmt.sh` as the fix: `cargo fmt --all` is not the
   command here, because `--all` follows the `flecs_ecs_sys` path dependency into `vendor/`.
3. With any staged `.rs`, `Cargo.toml`, `Cargo.lock`, `build.rs` or `.cargo/` file, runs
   `cargo clippy --workspace --all-targets -- -D warnings` and prints the first diagnostics.
   Warm, incremental runs reuse `target/`; the first cold run after a dependency change is the
   expensive one, and the hook's time is measured in step 3, not guessed. If a warm run is too
   slow to live with, the hook narrows to the touched packages (`cargo clippy -p …`) and CI, when
   it exists, runs the full one.
4. Never edits the index or the working tree, and has no skip environment variable: `git commit
   --no-verify` is git's own escape hatch for a work-in-progress commit, and the stage documents
   that such a commit must be re-run through the hook before it is shared. The hook is a local
   guard, not a security boundary.

Partial staging is the known rough edge: the formatter and clippy read the working tree, not the
index, so an unstaged edit elsewhere can fail the check. The message says which command to run
(`tools/fmt.sh`, or stage all with `git add -A`); no attempt is made to format a temporary
index copy, because the simple check is the one people can reason about.

**Steps** (each its own commit):
1. `rust-toolchain.toml`, `rustfmt.toml` (`max_width = 120`) and the guest-format wrapper; record
   the hunk count at 120.
2. The mechanical reformat only, no behavior change; add the commit to `.git-blame-ignore-revs`
   and say so in the commit body.
3. Fix clippy: first the two `approx_constant` sites (with scoped allows where the bits are
   pinned), then the remaining warnings; record the counts per crate before and after and measure
   a warm clippy run.
4. `.githooks/pre-commit`, `ae-tool hooks install`, README and CLAUDE.md, plus `docs/PLAN.md`
   progress.
5. Verify: a deliberately misformatted staged change is refused; a warning-producing staged change
   is refused; a clean commit passes; a fresh clone with the hook installed passes on docs-only and
   on code commits.

**Exit criteria:**
- `tools/fmt.sh --check` exits 0, guests included, from a fresh checkout. (`cargo fmt --all --
  --check` cannot be the gate: `--all` formats local path dependencies, so it follows
  `flecs_ecs_sys` into `vendor/`, which stays unformatted. The wrapper names the workspace
  packages with `cargo fmt -p …` instead, which does not follow them, and then formats each guest
  manifest.)
- `cargo clippy --workspace --all-targets -- -D warnings` exits 0.
- The hook refuses both a misformatted and a warning-producing commit, and does not fire on a
  docs-only one.
- `cargo test --workspace` is green, and the pinned digests (`ae_sim --test sandbox`, the crossing
  and skirmish goldens, the replay tests) are unchanged: formatting cannot move bits, and any
  clippy fix that would is not taken.
- README and CLAUDE.md state the toolchain pin, the format, the two commands (`tools/fmt.sh
  --check`, `cargo clippy --workspace --all-targets -- -D warnings`) and the hook setup.

**Not in M17:** CI (still none; the hook is local), pedantic/nursery lints, formatting of
`vendor/`, and clippy on the wasm guest crates. These are revisited when CI exists.

### M17 progress

Done (2026-11-22), in the steps above; each commit is separate and `cargo test --workspace` was
green at every one of them (271 tests).

- **Toolchain and format.** `rust-toolchain.toml` pins 1.98.1 with `rustfmt`, `clippy` and both
  wasm targets; `rustfmt.toml` holds `max_width = 120` and nothing else. The reformat is 3,470
  hunks over 192 files. At rustfmt's default 100 the same workspace takes 3,970 hunks, so 120 is
  the smaller one-time diff, as planned; the reformat commit is in `.git-blame-ignore-revs`.
- **`vendor/` is not formatted, and that forced the wrapper.** `cargo fmt --all` formats local
  path dependencies, and `ae_ecs` depends on `vendor/flecs_ecs_sys`, so `--all` rewrites three
  files (four hunks) in the patched flecs copy: no good. `tools/fmt.sh` therefore names the 30
  workspace packages (`cargo fmt -p …`, which does not follow path dependencies) and then formats
  the twelve guest manifests, each its own workspace root; a manifest is a guest if it declares
  `[workspace]`, so a new guest needs no edit here. `tools/fmt.sh --check` is the read-only form
  and runs in 1.6 s warm. A guest `cargo fmt --manifest-path` per manifest adds about a second;
  formatting all 30 packages by manifest instead of `-p` would add six.
- **Clippy.** Before: the run stopped at `approx_constant` — eight corner gradients in
  `ae_render/src/terrain/heightmap.rs` and one full turn in `ae_spatial/tests/brute_force.rs`. With
  that lint allowed, 99 more warning locations, none of them wrong bits. After: 0, and
  `cargo clippy --workspace --all-targets -- -D warnings` takes 15 s on this machine when crates
  changed, 2 s when nothing did. The counts per lint: 17 `manual_is_multiple_of`, 17
  `missing_safety_doc`, 12 `excessive_precision`, 10 `type_complexity`, 7
  `doc_lazy_continuation`, 5 `needless_range_loop`, 3 `map_entry`, and 21 more across 17 other
  lints. Batches by lint, in four commits: float literals, mechanical rewrites, documentation and
  API shape, then the leftovers.
- **Four scoped `#[allow]`s, each with its reason** (crate-level: none): `approx_constant` on the
  Perlin corner gradients — 0.7071 is baked into every generated heightmap, so `FRAC_1_SQRT_2`
  would move the crossing map, the nav terrain and the captures, and the digests and goldens
  pinned to them — and on `ae_spatial`'s sweep test, whose 6.283 angle ceiling belongs to a fixed
  random stream that `TAU` (6.2831853) would change; `too_many_arguments` on `Light::cone` and on
  the render module test's `target_for`. Everything else is a real change. The 12
  `excessive_precision` literals were checked to parse to the same `f32` (`0.1593017578125` →
  `0.159_301_76`, the colour matrices); `is_multiple_of` replaced `% n == 0` on unsigned values
  only; `WorldPos::add`/`sub` were deleted in favour of the `Add`/`Sub` impls that already
  existed, so the expressions are unchanged.

No fused or platform-specific float operation enters the tree: the fixes add no `mul_add`, no std
or `libm` transcendental, and no SIMD or target-feature path, and the sim is untouched by them.
Two `let`-bound `Arc`s and a boxed `FlowField` change allocation, not arithmetic.
- **The hook.** `.githooks/pre-commit`, installed once per clone with `ae-tool hooks install` (or
  `git config core.hooksPath .githooks`; both are idempotent). Measured warm on this machine: 5 ms
  for a docs-only commit (it returns before running anything), 1.6 s for the formatter check,
  2.5 s to refuse a warning-producing commit (clippy stops at the first failing crate) and 2 s for
  a clean code commit with nothing to re-check; the expensive case is the first code commit after
  a change, 15 s, because clippy re-checks what was edited. Tested: a staged `.rs` that rustfmt
  would change is refused with the file name and `tools/fmt.sh` as the fix, a staged `.rs` that
  clippy rejects is refused with its first diagnostics, and the docs-only and clean code commits
  pass. The hook reads the working tree, never the index, and has no skip variable.

### M0 findings that shape M1 (details and numbers: `spikes/README.md`)

- Proven: N guest instances over one shared memory, each with a host-assigned shadow stack and TLS
  block, running in place over real flecs columns allocated from a host arena inside that memory;
  bit-identical to native at 1–16 workers, 6.4× at 8 workers.
- The serial structural phase is the next bottleneck. On 1M entities a real table change (despawn,
  or adding a component to a random entity) costs about 0.46 µs; spawning straight into the final table
  costs about 0.1 µs. About 7,000 changes per tick take 2.6 ms. M1 adds enable-bit columns for
  high-frequency toggles (no table change at all), spawns into final tables, and applies structural
  commands batched by source and destination table.
- Every sim module instance must get its stack pointer set before its first call; a module that is not
  the heap owner must route `malloc` and friends to the host. Both become SDK and loader rules.
- Nav lift is bit-faithful to pathsim (golden digests), also when compiled to WASM.
- Release watchdog is a host thread, not fuel or epochs (see Assumed defaults).

### M1 progress

Done and tested (`cargo test -p ae_sim`, `cargo test --release -p ae_sim --test parallel_commands`):
- `ae_ecs::arena`: deterministic column allocator over a host-claimed range of the shared memory.
- `ae_wasm`: deterministic wasmtime config, shared memory, page claims, N instances with private
  stacks and TLS (instance 0 owns the heap).
- `ae_sim::command`: work ranges cut in table order, per-worker command buffers keyed `{system, range,
  seq}`, merge by key, serial apply with direct-to-table spawns. 100k entities, 30 ticks of a system
  that despawns, spawns, adds and removes components from parallel ranges: identical digest at 1, 2, 4
  and 8 workers, equal to a native reference; merging by worker instead of key gives a different digest
  on every run (negative control).
- `ae_abi` + `sdk/ae-sdk` + `sdk/ae-sdk-macros`: `#[derive(Component)]` (also `#[component(event)]`),
  `#[system(write(..), read(..), emits(..), reads_events(..), after(..), serial, every(n, phase) |
  staggered(n) | once)]` and `schedule!(..)` write self-delimiting records into the `ae.schema` custom
  section. Stable ids are explicit or FNV-1a of the name; field records carry offset, size, kind and
  `hashed`/`synced`/`saved` flags. The host never relies on record order (the linker's choice): it keys
  components by id, systems by name, and takes system order from the one `schedule!` record. Each
  system is the export `ae_sys_<name>(desc)` with one uniform signature; the host writes a `RunDesc`
  (columns, entity ids, tick, stagger filter, event spans, write mask) into per-worker scratch.
  Guest imports use stable ids; the host maps them, checks value sizes, and rejects events emitted
  into streams the system did not declare.
- `ae_sim::schedule`: registration order refined by `after`, then an edge for every write/write,
  write/read and read/write overlap on a component or event stream, pointing along that order; layer =
  longest path. Layers are a function of the declarations only, so which layer's commands a system sees
  is game semantics, not timing.
- `ae_sim::events`: events are recorded under the emitting range's key and merged by key at the layer
  end. Each reader has a cursor: when it runs it gets every event appended since its last run, so every
  reader sees every event exactly once, also at `every(n)` cadence. Held events and cursors are in the
  digest. Deviation from "double-buffered per tick" above: events live until every reader has seen
  them, so a reader scheduled before its emitter gets them on its next run, and a slow-cadence reader
  misses nothing.
- Cadences: `every(n, phase)`, `staggered(n)` (rows whose entity index `% n == tick % n`, filtered by
  the SDK's `run.rows()`), `once` (tick 0, setup).
- `ae_sim::crew`: persistent workers, each owning one instance; the caller is worker 0. A layer is one
  batch of jobs (a range, or all ranges of a serial or small system) claimed from a shared counter;
  workers spin briefly before sleeping, and no more are woken than there are jobs.
- `ae_sim::digest`: order-independent xxh3-128 row sum (from `hash.rs`) over hashed fields only, field
  by field, so padding never reaches it; per-component parts for desync reports.
- `ae-headless`: `--game sandbox --units N --ticks N --workers 1,2,4,8,16 [--digest] [--fuel]
  [--param-hi N]`; fails on digest mismatch. `ae-tool bench sim-dispatch`; baseline recorded.
- Tracy zones per tick, layer, job (system name) and merge/apply; plots of commands and events.

Exit runs, sandbox game (5 systems in 4 layers; per row a small potential-field steering step on a
quarter of the units, integration, wear with death events, despawn and respawn; a serial census reads
the death events into a singleton). Ryzen 9 5900X, 3000 ticks, release:

| Units | Churn | Digest equal 1/2/4/8/16 w, dev = release | 1 w mean tick | 8 w mean tick (speedup) | 8 w median | 8 w system phase | 16 w mean |
|---|---|---|---|---|---|---|---|
| 50k | default (units live ~30 s) | yes | 1.35-1.40 ms | 0.27 ms (4.97-5.18×) | 5.6-5.9× | 5.7-5.9× | 6.1-6.3× |
| 50k | stress (~6 s, ~240 deaths/tick) | yes | 1.54 ms | 0.40 ms (3.8×) | 3.5× | 5.5× | 3.5× |
| 10k | default | yes | 0.28 ms | 0.08 ms (3.6×) | 4.1× | 4.0× | 4.4× |
| 10k | stress | yes | 0.31 ms | 0.11 ms (2.8×) | 4.1× | 3.8× | 3.1× |

The 50k default row spans four runs in both worker orders (the first world in a process pays first-touch
page faults, so 1 worker run first is slightly slower). Fuel metering (`--fuel`) gives the same digest
as unmetered runs, and so do range sizes of 100, 256 and 1024 rows. Tick 0 (spawning every unit,
serial) takes 25-37 ms at 50k and is excluded from the mean.

The churn setting was chosen after the first measurement: the sandbox originally turned every unit over
in about 6 s and reached 3.8× at 8 workers. That rate is now the `stress` row; the default (about 30 s)
is what an RTS with heavy fighting looks like, and is the row that meets the target.

What the numbers say: the ≥5× target is met, just, at 50k with realistic churn (mean tick after setup;
whole run including setup 4.8-5.1×), and only there. At 10k the
whole tick is under 0.3 ms on one worker, so per-layer dispatch (four wake-ups and merges per tick)
dominates. Under stress churn the serial structural apply (about 0.25 ms on a wear tick, ~1100
commands) is the limit, as the M0 spike predicted; system-phase scaling stays at 5.5×.

Guest heap from parallel systems (`cargo test --release -p ae_sim --test guest_alloc -- --nocapture`,
`games/alloc`): two parallel systems in one layer allocate on every row (vectors grown by push,
sorts, B-tree maps, strings, and blocks held until the row's next run, so most are freed by another
instance; one block in 128 is 64-256 KiB, so the heap grows from several instances at once). Every
result is checked against a stack computation in the guest and every held block's contents before its
free. 4000 rows, 90 ticks, 128-row ranges: no failed check, identical digests at 8, 1, 2 and 4 workers,
and the heap grew under 8-way load (263 -> 280 MiB) and then stopped.
- Found on the first run: under contention wasi-libc's malloc lock calls
  `wasi_snapshot_preview1::sched_yield`, which the host did not define, so the guest trapped. The host
  now provides it (a thread yield; counted, `ae_sim::imports::sched_yields`).
- Correct, but not fast: the one heap lock serialises allocation. 23 million lock waits at 8 workers;
  wall time 5.75 s at 1 worker, 3.25 s at 2, 2.01 s at 4 and 3.78 s at 8 (8 is slower than 4). The
  probe is far more allocation-heavy than typical system code, but per-worker bump arenas (planned
  above) are now a measured need, not a precaution, for any game that allocates per row.
- The guest heap is not reset between worlds of one runtime (worlds share the module instance);
  blocks a world leaves allocated stay allocated.

Not done: per-worker bump arenas for parallel systems; enable-bit columns; structural apply batched by
source/destination table (needs a design that keeps the key order's result); singletons and
NOT/OPTIONAL terms in the SDK; editor hints in the schema; save→load→continue; cross-platform digest
CI; per-system wall time inside a parallel layer.

### M2 progress

Started before M1 finished, on request: the services were built and tested standalone, with columnar
APIs, then wired into the sim schedule as host systems (see "In the sim" below).

Done and tested (`cargo test -p ae_nav -p ae_spatial`; benches `ae-tool bench nav-sim`, `bench spatial`):
- `ae_nav::reference`: pathsim's whole simulation (`sim.rs`, `commands.rs`, `replay.rs`) lifted
  unchanged, plus navbench as `ae_nav`'s `navbench` binary. State hashes pinned against the original
  crate at 1 and 4 threads; navbench at 10k units gives the original's hashes and counters exactly.
- `ae_nav::service::NavService`: the columnar service carved from the reference. Units are added and
  removed by entity id; `step(BodyColumns)` reads position, velocity and radius from caller columns and
  writes position and velocity back, so the ECS owns bodies between ticks and the service keeps only
  navigation bookkeeping (cohorts, slots, fields, jobs). A body moved by the caller is taken as placed
  there. Driven with the reference's scenario it gives the reference's state hashes; with units added
  and removed while moving it is equal at 1 and 4 threads. `take_terrain_changes()` reports each terrain
  version when it becomes authoritative, with its dirty cell rectangle (for render and the copy layer).
- Movement classes and water: a water level per map, `Terrain::height` as the standing surface (the
  water surface over water) plus a `water_depth` layer that exists only on wet maps, and a
  `Medium {min_depth, max_depth, hover}` per movement profile, used by passability, slope (surface
  movers on the surface, ground movers on the bed), climb cost and collision walls (`Collider::step_in_media`: a ship collides with the shore, a tank with deep
  water). `WaterMode::Surface` generates lakes with banks and a river with two fords and a causeway
  between the spawn plaza and the goals. `water_profiles()`: scout, heavy (ford 2 m), ship (draft 3 m),
  hovercraft, amphibious. Dry maps and default profiles are bit-identical to pathsim (all goldens pass
  unchanged).
- `ae_nav::scenario`: the land and water scenarios as library code, shared by tests and benches.
- `ae_spatial`: uniform grid by counting sort; batch radius, box, nearest-k and swept-circle queries
  answered as CSR hit streams in query order; hits in a fixed order, equal at any thread count; checked
  against brute force including items outside the bounds and on cell edges.

Measured (this machine, 24 threads, release; `bench/results/baseline/{nav-sim,spatial}.json`, recorded
on the uncommitted M2 tree on top of `349fe80`):
- 10k units, 8 workers, 600 ticks: land 4.0 ms median tick (pathsim's navbench on the same machine:
  4.4 ms, of which 0.66 ms is its render snapshot, which the service does not make); water map with
  all five classes 3.9–4.1 ms median, 4.8–5.8 ms p95 over two runs (tick spread ±25–35%). Equal
  hashes at 1/2/4/8 workers. 1 worker: 16.7 ms. State hashes of a lake crossing and of the 768²
  generated water map are pinned in `tests/water.rs` (identical in dev and release).
- Dry-map cost of the water support: none measurable (hierarchy build 3.76 s vs 3.73 s, flow field
  244 µs vs 244 µs, against the pre-M2 commit on the same machine). A first version that computed
  surface heights on the fly in the edge cost made hierarchy and field builds 10–16% slower, hence the
  surface-plus-depth layout.
- 10k water crossing run to 4,500 ticks (150 s): 7,823 arrived (all 500 ships, 6,059 of 6,241 scouts,
  659 of 773 hovercraft; heavies still queuing at the causeway), no unit outside its medium on any tick,
  1,384 hover/amphibious units through deep water. Median tick 3.4–4.0 ms throughout, p95 up to 6.6 ms
  as crowds pack at the goal.
- Spatial, 50k units in squads, 10k queries: rebuild 0.45 ms; radius-160 queries (83 hits each)
  12.5 ms at 1 thread, 2.0 ms at 8; nearest-8 9.7 / 1.55 ms; 360-unit sweeps 6.0 / 0.96 ms.

Deviations from the plan, deliberate:
- The service integrates and collides bodies itself ("Body in → Body out") instead of returning only
  `PreferredVel`: pathsim's steering, ORCA and collision substeps are one coupled loop, and splitting
  them would lose the bit-equality with the reference that makes the carve trustworthy. The ECS is
  still authoritative between ticks. Splitting out `PreferredVel` stays possible later.
- `NavService::state_hash` still hashes bodies (as the reference does, for the equality check); in the
  engine digest the body part is redundant with the ECS digest and the nav part is the service's part.
- One behaviour change from pathsim, in the service only: when arrival slots run out, a last pass drops
  the line-of-sight rule (same component still required), so ships in a winding river get slots
  instead of giving up. Counted in `NavRuntimeStats::fallback_slots`: 0 in the two scenarios checked
  against pathsim (asserted in `service_vs_reference`; 0 in `nav-sim` land), 55 in the 10k water run.
  pathsim's crowd and chokepoint navbench scenarios have not been driven through the service yet.
- Terrain stays in `ae_nav::terrain`; the planned `ae_terrain` crate split waits for map files (M6) and
  the render heightfield (M3; done, see "Terrain edits on screen").

In the sim (`cargo test --release -p ae_services --test crossing -- --nocapture`; `ae-headless --game
crossing --nav water --compare`):
- Host systems (`ae_sim::host`): native code in the sim schedule. A module places them with
  `schedule!(.., host(nav), ..)`; a `HostPlugin` given to `Runtime::with_hosts` provides them, checks the
  module's layout of every engine component they touch against the engine's own record, and creates
  fresh per-world state. A host system declares query terms, created components, emitted and read
  streams, `after` and a cadence, and is ordered by the same conflict rules as module systems; its
  commands and events carry its schedule position and merge with everyone else's. It runs on the
  coordinating thread while the crew's helpers start on its layer's module systems (which cannot
  conflict with it; its query is read before they start), then that thread joins the jobs left
  (`Crew::run_beside`; `RuntimeConfig::overlap_hosts = false` runs it after them, same results). It sees
  its whole query at once and may use its own threads. State it keeps outside components is a digest
  part. `HostPlugin::instantiate` gets the module's schema, including its data records.
- Engine components (`ae_sdk::nav`, opt-in cargo feature `nav`, fixed ids in `ae_abi::engine`): `Body
  {x, y, vx, vy, radius}`, `NavAgent {max_speed, profile, mode}`, `Goal {x, y, group}` and the events
  `MoveOrder {entity, x, y, group, kind}` (`order::MOVE`, `STOP`, `ROUTE`, `FORMATION`; constructors
  `MoveOrder::move_to`, `stop`, `route`, `formation`), `OrderPoint {group, index, x, y}` (a route's or
  formation's guide points, at most 64; a point may be sent more than once, by every unit of the group
  say, if the copies agree), `TerrainEdit {x0, y0, x1, y1, set, blocked, height, cost}` (a cell
  rectangle; `set` flags pick the fields) and `TerrainChanged {version, x0, y0, x1, y1}`. Opt-in because the derive writes a schema record for every type it
  compiles: unconditionally linked, they were registered in the sandbox too and shifted its entity ids
  (and its pinned digest).
- `ae_services::nav`: `nav_spawn` (tick 0) spawns a map plan's units; `nav` (every tick) gathers the
  `Body`+`NavAgent` rows, sorts them by entity, reconciles the service with them (a merge against the
  units' sorted entities, skipped when nothing joined or left: removals in one batch, new units in
  entity order), turns the `MoveOrder` and `OrderPoint` events since its last run into group
  commands (`group_orders`: one per `group`, id = group, in order of first event, kind and point of the
  first order, unit ids ascending; mixed kinds in a group, points without orders in the same tick, gaps
  and disagreeing copies are errors), steps the service on its own pool and writes
  positions, velocities and modes back. The `TerrainEdit` events since its last run become one terrain
  patch (event order, a later edit of a cell wins; rectangles clipped to the map; out-of-range values are
  errors and stop the tick), queued before the step: it lands with its nav repair a fixed sim-time delay
  later (2 ticks at 30 Hz), buried units are moved to the nearest open cell, and `nav` emits one
  `TerrainChanged` per landed repair (what render and the copy layer will refresh). One repair runs at a
  time; patches queued meanwhile land together with the next, under one event whose rectangle covers
  them all and whose version is the terrain's after them (versions count patches, so they can skip). The game decides when units move (`games/crossing`: orders at
  the tick in its parameter). `ae_nav::scenario` plans are now data (`Plan`), so a map's units and
  orders can be spawned by the sim or added to a standalone service.
- `ae_services::spatial`: rebuilds the grid from every `Body` in its layer and publishes it to module
  systems, which call `ae_sdk::spatial_radius` (import `ae_spatial_radius`, answered on the calling
  worker by `Grid::radius_one`, no thread pool). The index is only replaced in its own layer, so a
  query's answer is deterministic wherever the querying system sits; `after(spatial)` gets this tick's.
- Checks: 1,000 units on the 768² water map for 300 ticks reach the same nav state hash and
  bit-identical bodies as the same plan driven through the standalone service, and the same pinned world
  digest (nav state included) in dev and release and at 1/2/4/8 workers; 250 guest spatial queries equal
  brute force. A second world exercises units changing under the service: orders at tick 20 (when every
  row also moves to another table, as the game adds a component), and at tick 150 a game system
  despawns a seventh of the units and spawns replacements in the same tick (143 removals and 143 joins
  with recycled entity ids). The same world edits the terrain on two ticks (`quake`): at tick 100 rock
  5×5 cells inside 17×17 cells of slow ground around every unit whose entity index is a multiple of 97
  (2,431 cells), at tick 101, while that repair runs, ground raised to 90 m in 9×9 cells around others
  (718 cells; land in lakes, hills on land). They land as versions 2 and 3 at ticks 102 and 104, 109
  units are moved out, and `landed` records two `TerrainChanged` whose rectangles are the two patches'.
  At tick 60 `reorder` gives every unit a new order by its group: a stop (157 units), a route
  through two guide points (793) and a formation on a line (50), each unit sending its group's points.
  Its bodies and nav state equal a standalone service driven through the same commands, removals,
  additions and patches at the same steps, at 1 and 8 workers. (347 units end unreachable: the terrain
  edits cut them off from their goals; without the reorder the count is the same.) Not covered yet: un-blocking cells.
- Host systems run whole tables, so a `Staggered` host cadence is rejected.

Exit run, 10k units on the 2560² water map, 600 ticks (`--compare`: the same plan through the
standalone service at the same thread count; nav state equal at every count; digests equal). Medians,
ranges over two runs:

| Workers | Sim tick | Nav host system | Standalone service | Spatial | Module systems (orders, crowding, churn) |
|---|---|---|---|---|---|
| 1 | 17.3-17.7 ms | 16.6-16.9 ms | 16.4-16.6 ms | 0.19-0.20 ms | 0.51-0.53 ms |
| 2 | 10.1-10.5 ms | 9.6-9.9 ms | 9.2-9.4 ms | 0.20-0.23 ms | 0.33-0.37 ms |
| 4 | 6.4-6.5 ms | 6.0 ms | 5.4-5.7 ms | 0.20-0.22 ms | 0.23-0.25 ms |
| 8 | 4.62-4.75 ms | 4.20-4.28 ms | 3.89-3.96 ms | 0.21-0.22 ms | 0.23-0.25 ms |

Run to 3,000 ticks (100 s) at 1 and 8 workers: same digest, nav state equal to the standalone service;
8 workers 4.64 ms median (nav system 4.19 ms vs 3.86 ms standalone), p99 13.0 ms.

The nav step itself costs what it does standalone (median 4.0-4.1 ms at 8 workers vs 3.84-3.96 ms over
two runs); gather, reconcile, orders, columns and scatter add 0.13 ms. A first version looked units up
in the service's entity map and binary-searched rows per unit: 0.6 ms more. A 32-unit spatial cell
made the rebuild 0.4 ms (it clears and prefix-sums one counter per cell, 410k cells on this map); 64
gives 0.2 ms and identical hits. Building a world (terrain, hierarchy) takes 2.5 s at 8 threads.

Re-measured after these changes (host systems touch the tick loop, the crew and the scenarios): M1's
sandbox at 50k units, 3000 ticks, 8 workers: 5.35-5.45× mean tick after setup in both run orders (was
4.97-5.18×), same digest. `bench-diff` against the baselines: `spatial` 10/10 unchanged, `nav-sim` 37
unchanged and 3 improved, `sim-dispatch` 43 unchanged, 2 improved, 1 flagged (`setup_tick_8t` under
stress churn 22.6 -> 25.0 ms: a single-sample metric, the tick that spawns 50k units, which varies
25-37 ms between headless runs) and the 16-thread rows absent (the baseline was recorded with
`--threads 16`).

Terrain edits added the `quake` and `landed` systems and the `Landed` component to the crossing game,
which shifted its entity ids: the pinned digest was re-pinned (bodies and nav state still equal the
standalone service). With no edit they cost nothing measurable: 10k units, 600 ticks, 8 workers, 4.70 ms
median (nav system 4.22 ms vs 3.91 ms standalone), 1 worker 17.46 ms; digests and nav state equal. The
unit count in the game parameter is now its low 24 bits (`NavPlugin::units`); crossing uses bits 24..32
for the edit tick. Order kinds changed `MoveOrder`'s layout (32 bytes) and added `OrderPoint`, so
the digest was re-pinned again; crossing's order tick is now bits 32..40 and the reorder tick bits
40..48. The exit run after both: 8 workers 4.62 ms median (nav system 4.16 ms vs 3.89 ms standalone),
1 worker 17.65 ms, digests and nav state equal.

Movement classes from game data: a module declares named data for engine services in `KIND_DATA`
schema records (`u32 name_len, u32 0`, name, payload; `Schema::data`). `ae_sdk::movement_classes![..]`
writes `nav.classes`: per class (64 bytes, built at compile time) a name, clearance in cells, max slope,
nominal radius and speed (what map spawners use), a water depth range (`ANY_DEPTH`: no limit) and hover.
`NavPlugin` builds the service's profiles from it (`ae_services::nav::classes`, checked: unique names,
clearance at least the nominal radius needs and at most 16 cells, depths in range and ordered, slope
1..32766), or from the map's when a module declares none; the map's plan needs at least as many classes
as it uses (the scenario plans now take profiles: `water_crossing_plan_with`, `land_crossing_plan_with`).
`games/crossing` declares the water map's five classes; the test checks they parse to exactly
`water_profiles()` and that patching one (scout slope 1) changes the world's nav state within 30 ticks.
The record changes no digest.

Host systems beside module systems: a first version ran them on a scoped thread during the crew batch;
on the exit run it cost 0.1-0.3 ms a tick (a thread spawn per layer, and `spatial` slower on a cold
thread: 0.29 vs 0.22 ms), with nothing in crossing's layers to overlap. Running them on the coordinating
thread while the helpers start, then joining, costs nothing measurable there (8 workers, three runs each:
4.77-4.84 ms with, 4.72-4.85 ms without) and, with `crowding` moved into `spatial`'s layer (an experiment,
not kept: the game keeps `after(spatial)`), saves 0.24-0.34 ms a tick (4.37-4.38 vs 4.61-4.72 ms), same
digest. The crossing test checks equal digests with overlap off. M1's sandbox after the change: 50k
units, 8 workers, 5.70x mean tick after setup, digests equal. On 8 cores (`taskset -c 0-7`, 8 workers),
where nav's own pool and the crew's helpers compete, with a busy module system placed in nav's layer (an
experiment, not kept): overlap still wins, 8.73-8.93 vs 9.17-9.73 ms with a heavy one (nav itself
slows from 4.6 to 7.3 ms) and 6.37-6.44 vs 6.73-6.98 ms with a light one. So it stays on by default.
A unit joining the service must fit its class: `min_clearance_cells(Body::radius) <= clearance`.

Cost overlays (`NavService::add_cost_overlay(id, cells, cost)`, `remove_cost_overlay(id)`; in the sim
the `CostOverlay` event, `op` `ADD` or `REMOVE`): extra traversal cost on a cell rectangle, summed where
overlays meet, an open cell at most 254; blocked cells stay blocked. Unlike a cost `TerrainEdit` an
overlay is removed without knowing what was under it: the terrain keeps `base_cost` and `overlay` layers
(empty until the first overlay, like `water_depth`) and `move_cost` stays the effective cost, so the
edge-cost hot path is unchanged and maps without overlays keep every golden and pinned hash (`nav` and
`nav-sim` bench-diff: 51 unchanged, 0 regressed). An overlay change is a terrain patch (an overlay layer
on `TerrainPatch`) and lands with its nav repair; `TerrainChange::ground` and
`TerrainChanged::flags` (`changed::GROUND`) say whether the ground changed or only costs, so render can
skip cost-only changes. Overlays apply to every movement class: flow fields are shared between classes,
so a per-class overlay would need per-class costs (not done). Checked (`ae_nav/tests/overlay.rs`): add
then remove restores every cost exactly; 300 units on the 384-cell land map spend 2,169 unit-ticks in a
cost-200 overlay across their way against 19,203 in the same rectangle without it. In the sim, `zones`
adds a slow zone at tick 100 and removes it at 130; the churned world's terrain changes equal the
standalone service's one for one: (version 2, tick 102, ground), (4, 104, ground: the overlay and the
raised ground in one repair), (5, 132, costs only).

Formation facing: pathsim's curve formations put extra rows on both sides of the line, alternating, with
no front ("no notion of a front or a facing", pathsim's LIMITATIONS). `NavService::queue_formation_facing
(payload, toward)` gives one a front: along each part of the curve the first row stands on it and
further rows stack on the side away from `toward`. Bodies have no heading, so facing is about where
slots are, not which way units point. Without a facing pathsim's layout stays (the reference equality
and goldens are unchanged). In the sim: an `OrderPoint` with index `order::FACING`. Checked
(`ae_nav/tests/formation.rs`): 300 units on a 400-unit line, 140 slots ahead and 134 behind without a
facing, 0 and 274 with one; `reorder`'s formation faces north-east, and the churned world fails against a
reference that drops the facing.

These changes (`CostOverlay`, `TerrainChanged::flags`, `Landed::flags`, the `zones` system) re-pinned the
crossing digest again (nav state unchanged). The exit run after them: 8 workers 4.69 ms median (nav
system 4.22 ms vs 4.03 ms standalone), 1 worker 17.59 ms, digests and nav state equal.

M2's listed work is done. Left for later: per-class cost overlays, units turning to a facing (needs a
heading in `Body`), and the second hierarchy level (M10).

### M3 progress

Frame graph (`cargo test -p ae_framegraph`):
- Depth: `Role::DepthAttachment(LoadOp)` (tested and written, `DEPTH_STENCIL_ATTACHMENT_OPTIMAL`) and
  `Role::DepthRead` (tested only, `DEPTH_STENCIL_READ_ONLY_OPTIMAL`); a sampled depth image uses
  `Sampled`. At most one depth role per graphics pass (`BakeError::DepthShape`); a depth-only graphics
  pass (a shadow map) is valid. Attachment roles now also check the image aspect (a colour image is not
  a depth attachment and the reverse).
- Several colour attachments per pass already worked (bound in declaration order); now tested on the GPU.
- Several writers per resource ("versions"), replacing the lifted single-writer rule
  (`MultipleWriters` is gone): in pass declaration order each write starts a version; a read depends on
  the latest write declared before it (or, with none before it, on the first write, so single-writer
  graphs bake exactly as before: all 22 lifted tests pass unchanged except the one that asserted the
  old error, which now asserts the order); a write depends on the previous write and on every read of
  the previous version. Reads declared before the first write join the first version's readers, so a
  second write waits for them too (`early_reads_precede_the_second_write`, which fails without that
  rule). A write declared after the last read of a resource is pruned like any unreachable pass. This is what lets terrain clear depth, units load and extend it, and decals test
  against it read-only.
- Wire format: `RoleKind::DepthAttachment = 15`, `DepthRead = 16`, appended, so older descriptors still
  decode and `VERSION` stays 1; `ImageSpec::depth_2d`, `PassBuilder::depth`, `depth_read`. A module's
  depth + continued-attachment graph decodes to the native one (`tests/descriptor.rs`).
- `ae-tool bench framegraph-bake` against `bench/results/baseline`: 36 metrics, 34 unchanged, 0
  regressed (bake +2 to +8%, under the threshold; barrier counts, physical resources and descriptor
  bytes identical).

`ae_render` (new; `cargo test -p ae_render --test gpu -- --ignored --test-threads=1`, needs a Vulkan
1.3 GPU and `VK_LAYER_KHRONOS_validation`): ecs_sim's `device`, `memory`, `swapchain`, `pipeline`,
`executor`, `thread`, `window` (SDL3 through `sdl3-sys`, as the plan says) and the demo graph as a test
fixture, lifted with module paths changed only. Not lifted: `view_renderer`, `packet`, `view` (they
draw ecs_sim's presentation views; M4's copy layer replaces them). Shaders in `crates/ae_render/shaders`
are compiled by `build.rs` with `glslc` (`GLSLC` overrides; a missing `glslc` fails the build with
that message). Additions: the executor binds a pass's depth attachment (and stencil when the image has a
stencil aspect), clears it from `Recorder::clear_depth` (default 1.0) and turns a first-use depth load
into a clear like colour; `GraphicsDesc` takes `color_formats` (one per attachment) and an optional
`DepthState {format, write, compare}`. GPU tests (RTX 3060 Ti, validation including synchronization
validation, any message fails the test): the four lifted ones, plus `depth_and_multiple_targets`: three
passes share one transient depth buffer over two colour targets (clear, load-and-extend, read-only
decal), and every expected pixel is checked in both targets over three frames, once with `D32_SFLOAT`
and once with `D32_SFLOAT_S8_UINT` (`ImageDesc::depth_2d` gives combined formats both aspects, the
pipeline declares the stencil format, the executor binds the stencil attachment). Zero validation
messages.

Open: `ae_render` and `ae-client` are workspace members with no feature gate, so `cargo test
--workspace` needs `glslc` and SDL3 installed. The CI test jobs install both; a `default-members`
split without them for headless runners, or checked-in SPIR-V, is still open.

`ae-client` (new): SDL3 window plus `ae_render`'s render thread, for now showing the demo graph (triangle,
compute blur/invert, composite to the swapchain). `--seconds S` exits after S seconds; `--exercise`
resizes, minimizes and restores on a schedule; the exit status is 1 if validation reported anything.
`AE_VK_VALIDATION=1 ae-client --seconds 6 --exercise` (debug): 14,937 frames, 6 swapchain recreates,
0 validation errors or warnings. Environment variables renamed from `ECS_SIM_*` to `AE_*`
(`AE_VK_VALIDATION`, `AE_VK_SYNC_VALIDATION`, `AE_RENDER_TRACE`, `AE_RENDER_TRACE_EVENTS`).

Terrain (`ae_render::terrain`, lifted from `~/map-rendering`): the CBT/LEB subdivision refined on the GPU
against a screen-space error target (Dupuy's concurrent binary tree, conforming longest-edge bisection,
an error pyramid for the metric; see map-rendering's README for the method). `leb`, `heightmap` (PGM,
test-terrain generator, error pyramid) and `camera` are lifted unchanged with their CPU tests (the
camera gained `Copy`); the shaders are lifted with an include renamed. The renderer is rewritten around
the frame graph:
- Two passes: `terrain lod` (compute) runs the prototype's split/merge/reduce sequence with its own
  internal full barriers and declares the draw list and indirect arguments as storage writes;
  `terrain` (graphics) reads the draw list in the vertex stage and the arguments as an indirect buffer,
  with a colour target and a transient reverse-Z depth buffer (`D32_SFLOAT`, cleared to 0 through
  `Recorder::clear_depth`). The CBT buffers are owned by the renderer and shared by every frame slot
  (the subdivision evolves frame to frame); uniforms are per slot.
- Static data goes up through `ae_render::upload` (staging buffer, one-shot command buffer, waited).
- The device now requires `shaderClipDistance` (the LEB square is a power of two, clipped to the map)
  and enables `fillModeNonSolid` where present (wireframe).
- Additions to the prototype's shaders: a water level in the uniforms tints ground below it by depth
  (no water surface until M7), and an optional per-cell material texture colours the ground
  (bilinear between cell centres, slopes still turn to rock), a placeholder for the tilesets.
- The heightfield is the M2 crossing map's nav terrain (`ae_nav::scenario::water_crossing_terrain`,
  `land_crossing_terrain`: the terrain without hierarchy or units, equal to the service's, tested in
  `tests/water.rs`): ground = surface − water depth, corners averaged from the cells around them
  (unit test in `ae-client`); materials from `Terrain::material`. Heights: nav stores decimetres and
  never relates them to world units (its slope limits are raw decimetres per 8-unit cell: scout 135,
  heavy 95, ship 60), so render assumes 1 world unit = 1 m (factor 0.1; the `--relief` factor that went on top was
  removed on 2026-12-10). Under that
  assumption a scout's limit is a 59° step, a heavy's 50°. To settle when units get real scale.
- `ae-client` shows it: `--map water|land|generated|demo`, `--map-cells`, `--camera`,
  RTS controls (WASD/arrows, wheel, right-drag, Q/E, R/F, `+`/`-` sim speed, doubling with no
  upper limit (compute-bound), Pause pauses the sim and every animation clock, `[`/`]` detail,
  T wireframe, L LOD colours, G fog, C freeze LOD, P print camera, V v-sync, N render module
  flag, Z bloom); `--capture FILE.ppm` renders
  1280x720 offscreen without a
  window and prints GPU time per pass. The SDL window now reports wheel, drag, toggle keys and held
  movement keys (ecs_sim's F "full frame" key is gone).
- Pause (2026-11-20): the Pause key stops the sim thread and freezes the renderer's animation
  clocks: water time, decals and particles (`effect_time`), unit interpolation and the render
  module's time. The paused interval is skipped on resume (and readback holds its frame index),
  so nothing jumps or replays. GPU `pause_holds_the_water_clock`: 30 frames while paused are
  byte-identical to the pause frame, while an unpaused run of the same length has moved.
- Captures are `R8G8B8A8_SRGB` like the swapchain, so they show what the window shows; the
  prototype's fog and lighting make the 20 km overview look pale (G toggles fog), left as is until the
  tilesets redo the look. `ae-client` prints "validation off" instead of zero counts when the layer is
  not loaded (`GpuRenderStats::validation`).
- Checked: GPU test `terrain_renders_offscreen` (generated 513² map, 24 frames: refined beyond 64
  leaves, sky above terrain, zero validation messages). The water map (2560² cells, heights 1..150 m,
  water at 17 m): terrain 1.0 s and error pyramid 0.19 s to build; with validation, 0 messages in
  `--capture` and in an 8 s windowed `--exercise` run (7 swapchain recreates). GPU per frame at
  1280x720 (RTX 3060 Ti, release, profiling on): LOD pass 0.25–0.33 ms, draw 0.05–0.07 ms, at 700 to
  3,500 leaves for overview, close-up and grazing views; about 2,450 fps windowed over the whole map.
  These were printed only; the GPU bench below (`ae-client --bench`) now records them.

Units (the 10k-unit instance stream):
- End-of-tick capture in the sim core: `ae_sim::capture::CaptureSpec` names 4-byte fields by
  component and field (resolved through the schema, so `ae_sim` names no components);
  `Runtime::capture` copies them, from every entity with all those components, into reused
  field-major columns plus entity ids. It runs between ticks through an uncached flecs query:
  flecs gives every cached query an entity, so a cached capture query (and the old `count`/`rows`,
  now uncached too) created mid-run shifted the ids later spawns get. `ae_services/tests/capture.rs`
  runs the crossing game through orders, a reorder, a quake and churn, capturing after every tick,
  and gets the same final digest as without capturing (with a cached query it differs: checked);
  the captured words equal the components' bytes by entity.
- Render side (`ae_render::units`): an `InstanceStream` is a fixed set of 4-byte attributes per row
  (`x, y, prev_x, prev_y, heading_x, heading_y, radius, class`; M11 adds `clip, clip_time`), column by column; whoever feeds it
  maps its own fields onto them, so the renderer never sees the sim, and M4's view tables replace
  the feeder, not the renderer. `UnitFeed` holds the latest stream behind a mutex held only to swap an
  `Arc`: the producer publishes after each tick, the render thread takes the latest at `prepare`;
  neither waits for the other. Positions interpolate from `prev` to latest over the tick after
  publication.
- Five passes after the terrain LOD: `units reset` (transfer: instance count 0), `units cull`
  (compute: frustum test per unit, appends visible indices and counts them atomically), `units`
  (graphics, declared after the terrain draw: one indirect instanced draw of a 12-vertex dart built from `gl_VertexIndex`, sized by
  radius, turned by heading, coloured by class, lit and fogged like the terrain). The draw loads the
  terrain's colour target and depth buffer: the ordered-writer case the frame graph change was for.
  `units count` copies the indirect arguments to a host buffer per slot and `units count read`
  (a host-read root) makes it visible, so `prepare` reads the previous frame's visible count (status
  line, `--capture`).
  Instance data is one host-visible buffer per frame slot (fixed capacity, so the graph never
  rebakes on unit count), rewritten only when a newer tick arrives. Heights come from the terrain's
  height texture; classes whose medium is on the surface (ships, hovercraft) sit at
  max(ground, water level), the rest on the ground (amphibious on the bed). Units smaller than 7 px
  are drawn 7 px across, so armies stay visible from the overview.
- `ae-client` runs the crossing game (`--units`, default 10000; `--workers`, default half the
  cores up to 8) on a sim thread at the nav rate (30 Hz) on the same map and map size the terrain
  shows; after each tick it captures `Body.{x,y,vx,vy,radius}` and `NavAgent.profile` and builds the
  stream, matching rows to the previous capture by entity (sorted merge; new units start where they
  are; a standing unit keeps its last heading; unit-tested). `--capture` first runs `--ticks` ticks
  (default 300) synchronously and prints where each class is.
- Executor stats now carry the baked pass names beside the GPU times (the times were printed
  against a guessed order before; the bake puts the unit reset and cull before the terrain LOD).
- Checked: GPU test `units_render_over_terrain` (four units, one behind the camera: the visible
  count read back is 3, and 4 when the shader's frustum test is disabled, checked; each visible
  unit shows its class colour at its projected position, a floating one at the water level,
  nothing at a moved unit's previous position; zero validation messages). Water map, 10k units,
  release, RTX 3060 Ti: world built in 2.5–2.6 s; capture + stream 0.14–0.30 ms per tick; sim tick
  4.6–5.0 ms (capture runs) to 5.2–6.0 ms (beside a 2,500 fps render thread, 8 workers), so 30 Hz
  holds with one late tick (the first); windowed about 2,500–2,600 fps with or without units.
  With validation (synchronization validation included, the default): 0 messages in `--capture`
  on both maps and in 12 s windowed `--exercise` runs (11 swapchain recreates) with the sim
  running, so the per-slot instance rewrite every tick is covered.
- GPU per pass, 1280x720, profiling on, 60-frame offscreen captures over the 6k-unit army
  (`--camera 2900,17900,1400,0.4,0.85`, 8,606 of 10,000 units visible): unit cull 0.005–0.017 ms,
  unit draw 0.03–0.14 ms. These captures are noisy: terrain LOD measured 0.27–0.34 ms without units
  (last turn's 0.25–0.33 ms holds; the old labels happened to be right, as that graph bakes in
  declaration order) but 0.27–0.56 ms with them. The spread is not the units' drawing: with
  `--ticks 1` (5,168 visible) LOD is 0.27 ms, and the unrelated readback copy swings with it
  (0.17–0.94 ms); it follows the 1.5 s, 8-worker sim run right before rendering (GPU clocks, at a
  guess). The GPU bench (warm-up, more frames, recorded spread) has to settle such numbers.
- Found on the way: a struct holding both a `Runtime` and its `World` must declare the world first
  (fields drop in order, and the world's columns live in the runtime's memory); `World::drop` after
  the runtime crashed in flecs.
- Not done: the cull only tests the frustum (no occlusion, no LOD meshes); one draw for all
  classes. (Terrain edits now reach the render heightfield: see "Terrain edits on screen" below.)
  `ae-client` now builds `games/crossing` on first use
  (cargo and the `wasm32-wasip1-threads` target, as `ae-headless`); a sim failure is printed when
  it happens and shown in the title, and `--units 0` runs without the sim.

Unit culling tests (`cargo test -p ae_render --test gpu -- --ignored`): `ae_render::units::cull_margins`
is the cull shader's test on the CPU (same sphere, minimum-size enlargement and planes).
`units_cull_matches_the_cpu_reference` scatters 3,000 units (some 6 km away and under a unit across)
around an oblique camera, leaving out those within half a world unit of a plane, and the GPU keeps
exactly the units the CPU keeps (416). The set includes units culled by each of the four side planes
(620+ each), 65 kept with their centre outside the view, and 23 kept only because they are drawn at the
minimum pixel size. A stream longer than the capacity uploads and culls `capacity` rows. Checked by
breaking the shader: testing the centre only (351 kept) or ignoring the minimum size (387) both fail it.

Render modules (the M3 exit item "topology hot-reload without restart"):
- Pass library (`ae_render::library`): the terrain and unit passes, readback copy, host read and
  present are library passes by name (`terrain.lod`, `units.draw`, ...), each with the library
  resources it needs and the roles it uses them in (`LibraryPass::requires`), and for the draws one
  colour and one depth attachment in the formats the library's pipelines target. Library resources
  (`terrain.leaves`, `units.instances`, `readback.buffer`, ...) belong to the host, which alone knows
  their sizes: a graph declares them `External` with size 0 and the host fills in size and usage
  before baking (`resolve`). `check` rejects a library pass of the wrong kind, missing a resource or
  role, using anything else, or drawing into the wrong formats, and a library resource of the wrong
  class or kind; errors name the pass and the resource (unit tests break the native graph in each of
  these ways). The native scene (`TerrainApp`) now declares its graph through the library
  (`native_graph`); all GPU tests passed unchanged across the refactor.
- Module contract (`ae_render_abi::module`, wire format documented there): a module is a WASM module
  with its own memory and no imports, exporting `ae_render_version`, `ae_render_declare(width,
  height, color_format, flags)` (the graph declaration plus a program table: per payload, a library
  pass by name or a fullscreen program with its SPIR-V and uniform size), `ae_render_input` (where
  the host writes `FrameInput`: extent, frame, time, view-projection, camera, unit count, host
  flags) and `ae_render_frame` (a bitset of disabled programs, whose conditional passes are skipped,
  and every fullscreen program's uniform block). `declare` runs at load, on reload and when the
  target changes, `frame` every frame. Topology changes rebake (the signature); a skipped pass does
  not. The program table is its own record, so the graph descriptor and its fuzz test are
  unchanged. Rust modules use `sdk/ae-render-sdk` (`RenderModule` trait, `render_module!` writes the
  exports); they build for `wasm32-unknown-unknown` (`ae_render::module::build`, output in
  `target/client-modules`).
- Host (`ae_render::module`, `TerrainApp::with_module`): the workspace's wasmtime, default
  config; what the module returns is copied out with bounds checks, decoded, validated, and wired
  through the library. `tests/module.rs`: the in-repo `render/default` module declares the native
  graph (same signature, same bake, same library pass at every position, for both outputs with and
  without units); modules that import something, have the wrong version, lack exports, return
  pointers outside their memory or trap are rejected with messages saying so.
- Fullscreen programs (`ae_render::fullscreen`): a module's own fragment shader over the engine's
  fullscreen triangle into the pass's colour attachments (straight-alpha blending, so overlays
  blend). The SPIR-V is reflected with `rspirv` and checked against the pass before a pipeline is
  made: set 0 binding 0 the uniform block (declared size between the block's end and its std140
  16-byte rounding), bindings 1.. a combined image sampler per `Sampled` intent in order, nothing
  else (a storage buffer fails with "the pass declares no storage access"), no push constants, one
  output per colour attachment. Unit test on fixture shaders checks every rule.
- Reload: the client (or a test) puts new module bytes in `TerrainApp::module_reload`; at the next
  frame the scene loads, declares and wires it and swaps it in (old fullscreen pipelines destroyed
  after a device idle), or keeps the running module and records the error (`module_status`). A trap in
  `frame` stops calling the module; its last graph keeps rendering. `render/post` is a second
  module: the scene into an intermediate image, a colour grade (fullscreen program) into the target,
  and a vignette (conditional fullscreen program) enabled by host flag bit 0.
- Checked on the GPU (validation on, 0 messages): `the_default_module_renders_like_the_native_graph`
  (terrain and 400 units, 16 frames: byte-identical pixels and unit counts);
  `render_modules_reload_while_running`, one executor: default, then post (bakes 1 → 2, the grade
  changes most of the picture), the vignette flag (no rebake; corners 201.6 → 97.6, centre 186.2 →
  186.2), garbage bytes (rejected, post keeps rendering the same picture), then a module serving
  the default graph that traps in `frame` (installed, bakes → 3, stopped, its graph renders like the
  default module's). Between the last two, a graph running one fullscreen program in two passes is
  rejected naming both passes (a program's descriptor sets are per frame slot and rewritten when its
  pass records, so a second pass in the same frame would update a set already bound).
- `ae-client --render-module NAME|FILE.wasm` watches the module's sources (or file), rebuilds on
  change and reloads; N toggles flag bit 0. Topology swap through the present path, windowed, with
  validation: a `.wasm` file replaced (by `mv`) with the post module and back while `--exercise`
  resized and minimized (24 s, 21 swapchain recreates, 3,000 units): 3 loads, 0 errors, 0
  validation messages. Live run with validation (`--render-module post
  --exercise`, 26 s, 23 swapchain recreates, 2,000 units): an edit to the grade reloaded, a syntax
  error printed the compiler error while the running module stayed, the revert reloaded; 0
  validation messages. GPU over the army view: grade 0.14 ms at 1280x720 (profiling with
  validation; noisy as noted above).
- `cargo test --workspace` now also needs the `wasm32-unknown-unknown` target (the tests build
  `render/default` and `render/post`); CI adds both wasm targets the toolchain file lists.
- Fullscreen pipelines always blend (straight alpha). A first write with `DontCare` into a float
  target could blend with undefined contents (NaN × 0); today's targets are 8-bit sRGB. Give programs
  a blend switch before float targets.
- `FrameInput`'s padding became `flags` with the contract still at version 1 (no modules outside the
  repository exist yet).
- Not done: shader reflection covers fullscreen programs only (library passes are engine code);
  multi-threaded recording; module draw sources (`InstanceStream` bindings for module shaders); a
  module cannot yet declare compute programs; no epoch/fuel watchdog on the module (an infinite loop
  in `frame` hangs the render thread; trusted, like the sim module).

Terrain edits on screen (`TerrainChanged` reaching the render heightfield):
- Sim side (`ae_services::nav`): `NavPlugin::ground` (new field, so `NavPlugin` is `Clone` instead
  of `Copy`; `NavPlugin::new(map, cells)` leaves it `None`) is an optional `GroundFeed`. When a
  repair that changed the ground lands, the `nav` system publishes the service's terrain (the
  immutable `Arc<Terrain>` it already holds, nothing copied) with the change's cell rectangle;
  the feed keeps the newest terrain and the union of rectangles not yet taken, so a reader that
  falls behind still refreshes everything. Cost-only changes are not published.
  `tests/capture.rs` now runs the plain world without the feed and the captured one with it: same
  digest; the published terrain (version 4) differs from the start map in 551 cells, all inside the
  published rectangle.
- That rectangle is one box around every patch in a repair: the crossing game's quake scatters ~100
  small squares, so the box is ~1,040 x 1,890 cells, which uploaded whole is 15 MB and a 25–32 ms
  render-thread stall. So `ae-client` compares the new terrain with the one on screen inside the box,
  in 32-cell tiles (ground height and material; `ground::changed_rects`, unit-tested), and edits
  only the changed cells of each tile: 44–50 tiles, 0.2–0.3 MB.
- Render side: `Pyramid::update` recomputes every pyramid block that reads a changed corner
  (several rectangles share their blocks), bit-identical to `build_pyramid` (unit test over edge,
  corner, boundary-straddling and out-of-range edits, single and batched; it fails if the boundary
  block or the uncached E_0 is left out). From level 3 on, a block's min and max come from its four
  sub-blocks, and its error from the changed samples alone when its corners did not move: the
  editor passes the samples from before the edit, and with the old error `E` and the largest
  deviation in the changed samples before (`a`) and after (`b`), the new error is `max(E, b)` if
  `a < E` and `b` if `b >= E`. Only a block whose worst sample the edit lowered (`a == E > b`), or
  whose corner it moved, is scanned whole (`PyramidChange::rescans` counts the former; unit test:
  raising a spike and editing elsewhere rescan nothing, flattening it rescans the five blocks it
  was the worst of). Before this, the blocks over an edit were all scanned, so the top levels
  read about 4/3 of the map per edit: battle2's edits of 2–3 tiles took 56–59 ms on the ground
  thread. Full scans of one level with at least 2^18 samples run on threads, each on contiguous
  heightmap rows: runs of neighbouring blocks, or bands of rows of one block when there are fewer
  blocks than threads (unit test on a 512-cell map: bit-identical to the rebuild). The update's
  height range is the top block's min and max, not a scan of the heightmap. `terrain::edit::TerrainEditor` keeps CPU copies of heights, pyramid
  and materials and turns changed cells into `TerrainUpdate` regions (corners average the cells
  around them as at load, `Heightmap::from_cells`, normalised with the load-time scale, so an edit
  may leave [0, 1]; the textures are float). Unit test: after edits the copy equals a map built from
  scratch from the edited cells. `TerrainApp::terrain_edits` takes updates; the render thread
  applies them at the start of the next frame: device wait-idle (every frame in flight samples the
  textures), then `upload::update_images` (`SHADER_READ_ONLY` → `TRANSFER_DST` → back, so texels
  outside the regions are kept; each region at a 16-byte staging offset). Heights, pyramid, errors
  and materials change in the same frame.
- `ae-client --quake TICK` sets the crossing game's quake tick; a thread runs the editor (the
  pyramid update was ~67 ms on the 2560² map before the incremental errors, and a rescan of a top
  block still reads most of the map, so neither the sim nor the render thread does it).
  `--capture` applies the landed edits before rendering. The title shows the terrain version.
- Checked: GPU test `terrain_edits_reach_the_heightfield` (flat map, a 13-cell square raised by
  40 m and turned to rock while rendering through one executor: the unit standing in it moves
  15 px up the screen to the new ground and nothing red stays at the old height, the square's
  colour changes, and 0 of 71,872 pixels outside the square's screen box (one cell of margin for
  normals) change; then three small rectangles of unaligned sizes in one update; 0 validation
  messages; that second update is pushed while frames are in flight, so the wait-idle path runs
  under synchronization validation). The unaligned case was found by validation in `--capture` (a copy's buffer offset must
  be a multiple of the texel size) and the test fails with the alignment removed; a region offset
  off by one fails it too. Not caught: uploading from `UNDEFINED` instead of `SHADER_READ_ONLY`
  passes on this driver (NVIDIA keeps the old texels; validation does not flag it), so that path
  rests on review. Water map, 10k units, `--quake 10 --ticks 120 --capture`: 50 tiles, 309 KB,
  edit 67 ms on the CPU, applied in 1.1–2.3 ms (9 ms with validation); with validation 0 messages.
  Windowed, `--quake 60 --exercise`, 14 s with validation: both landings (rock at version 2,
  raised ground at version 4) applied, 13 swapchain recreates, 0 validation messages. Late sim
  ticks over 12 s windowed runs: 1 without the quake, 4 with it (two runs each), and still 4 with
  the editor switched off (a temporary switch, removed): the 3 extra are the sim's own quake work
  (nav repairs, moving buried units), not the edit thread.
- Not done: the camera's ground height (`TerrainSource::height_at`) still reads the load-time
  heightmap, so the orbit target does not follow edited ground. Applying an edit idles the device
  (fine for edits a few times a second; per-frame terrain deformation would need the copies inside
  the graph). The CBT re-refines over the following frames; nothing forces the edited area to split
  at once.

Material tilesets (the proposal above; full write-up with captures, texture formats, settings and
numbers in [docs/tilesets.md](tilesets.md)):
- `ae_render::terrain::tileset`: a tileset is up to 8 tileable layers (albedo + height in an
  `R8G8B8A8_SRGB` array, normals in an `R8G8_UNORM` array, full mips made on the GPU from mip 0), a
  table from the 8 gameplay material ids to a ground and a cliff layer, and per-layer (tile size,
  normal strength, projection, directional) and per-set (anti-tiling degree, cliff slope range,
  blend depth, detail tilt, boundary warp, macro variation) settings. Two procedural placeholder
  sets, `temperate` and `desert`, 7 layers each, from periodic gradient and cellular noise (14 MB at
  512², generated in 0.06 s on 24 threads).
- Shader (`terrain.frag`, `tileset()`): ground layers planar, cliff layers duoplanar, `Triplanar`
  layers triplanar, with sign-matched uv/tangent flips and whiteout normal blending; every sample
  uses `textureGrad`. Two-level blending: broad masks (bilinear material cells looked up through a
  noise warp, so boundaries cross the 8 m grid; a cliff mask from the slope tilted by the ground's
  detail normals), then a height blend over the five candidates. A weights debug view shows the
  blend as flat layer colours.
- The tileset is not part of the map: `TerrainApp::with_tileset(Arc<Tileset>)`, optional; without
  it the shader's palette path is unchanged, and `--tileset none` captures are byte-identical to
  before (water and generated maps). `ae-client --tileset temperate|desert|none` (default
  temperate), `--tileset-size`, `--weights`; M toggles tileset/palette, B the weights view.
- Plumbing: `OwnedImage::with_view` (2D-array views), `upload::image_layers` (layers × mips, 16-byte
  staging offsets; the tileset now goes through `upload::image_mipped`, mips on the GPU), a trilinear REPEAT sampler, bindings 10–12 (pool sizes raised).
- Checked: tiling, unit normals, determinism and table validation (unit tests; the tiling measure
  fails on a broken edge); GPU test `tileset_boundaries_are_irregular_and_bounded` (a material
  boundary meanders 15 px and frays in 66 of 232 rows inside its allowed band, the palette's is
  straight; a steepening ramp shows rock where steep, grass on the flats, irregular edge; removing
  the warp or the height blend fails it); 0 validation messages in the tests and in windowed runs
  (with 10k units and a quake, the weights view on the generated map, and under the `post` render
  module). The M/B keys were not pressed in a run (no key injection), and no check has looked at a
  terrain edit under a tileset (it reads the same textures the edits update).
- Cost (terrain draw, 1280x720, without anti-tiling): 0.17–0.19 ms with a tileset vs 0.05–0.08 ms
  with the palette on the water map, 0.34–0.38 ms over cliffs. With the default anti-tiling degree 1
  (every layer, rock included): 0.23 ms close, 0.30 ms overview, 0.73 ms over cliffs. Sampling a
  corner's layer once when corners share it, and the cliff layer only where the mask is non-zero,
  halved it; doing the reuse by runtime index into the tap array had made it slower (0.43 ms
  overview), constant indices fixed that.
- Not done: detail-normal signs on cliffs checked by eye from opposite yaws only; procedural
  textures only (no import, no anisotropic filtering); maps without materials use slot 0 everywhere
  (the palette's snow and dry bands are gone with a tileset); no runtime tileset swap; one tile per
  layer (macro variation only, no stochastic tiling).

GPU bench (`ae-client --bench <scene>[,<scene>...]|all|list [--frames N] [--warmup N] [--label NAME]
[--out DIR] [--no-save]`):
- Six fixed scenes, offscreen at 1280x720 with per-pass timestamps: `overview` (water map middle
  from 3 km), `army` (8,606 of 10k units visible), `orbit` (one turn of yaw at a low angle, so LOD
  and culling change every frame), `close`, `palette` (as `close` without the tileset) and `cliffs`
  (generated map). Units come from the crossing game run headless to tick 300, once per map. Each
  scene warms up for 60 frames and at least a second (GPU clocks: without it the first scene read
  15–25 % slow), then renders 300.
- One report per scene, `bench/results/<label>/gpu-<scene>.json`, read by `ae-tool bench-diff`:
  median GPU time per pass and in total, render-thread CPU time per frame (`cpu_frame`, fence waits
  excluded) and its recording part (`cpu_record`); counters `leaves` and `drawn` (summed over the
  frames: deterministic, so more is a regression); info `units_visible` (last frame, read after the
  GPU finished), frames and size. The readback copy only offscreen rendering has is left out of
  `gpu_total`: it follows the host bus (±25 % between runs). Since M13 stage 7 it is reported on
  its own (`pass/copy`, `pass/host read`, 50 % tolerance), and a `--bench-output hdr10|scrgb`
  run writes `gpu-<scene>-hdr10.json` or `gpu-<scene>-scrgb.json`.
- **Stable as a gate since 2026-11-22.** Three changes, each against a measured cause:
  - Several scenes run one process each (`--bench all` starts itself per scene with the same
    arguments). In one process the scenes after the fox and model scenes measured up to 3x
    slow in some runs and not in others (`lights-200` 0.75–2.3 ms, its terrain 0.30–0.62 ms),
    at full clocks (1830–1950 MHz, 6801 MHz memory, the 200 W power cap reached from `scorched`
    on) and with VRAM to spare (5.5 of 8 GB); the same scene in a fresh process right after the
    heavy ones measured 0.76 ms. The cause inside the process is not known (TODO).
  - The warm-up spends its time-based second (GPU clocks) with no explosions or ticks, then runs
    exactly `--warmup` frames with them, so `battle`'s state when measuring starts no longer
    depends on the frame rate (its light count moved 212–215 and its total 1.24–1.41 ms).
  - `gpu_total` is the sum of the passes' medians, with the per-frame sums' spread. The median
    of the per-frame sums moved 10–13% between runs (`lights-1000`, `lights-low`) while every
    pass agreed within 2%: single passes spike in some frames (`terrain lod` ±79%).

  Not the cause: the clocks between scenes (the GPU drops to P5 for the ~3 s a scene sets up,
  and is back at full clocks within the warm-up), timestamp attribution (a full barrier before
  each end timestamp left `near-fox`'s terrain at 265/440/545 µs), and the CBT (309 leaves in
  every frame). Before, two whole runs of one binary flagged 11–13 metrics against each other;
  with one process per scene and the fixed warm-up, two pairs flagged 1 and 4 (only `gpu_total`
  in light scenes, and `cliffs`' exposure meter); with the summed total as well, the final pair
  flagged 2: `cliffs`' `pass/exposure meter`, which is 19 or 195 µs for a process's lifetime, and
  its `gpu_total`. A whole run takes 93 s (43 s in
  one process). The baseline's GPU records were re-recorded this way at 335e770.
- `ae_bench` gained a per-record `tolerance` that widens `--time-tolerance` for that metric:
  CPU times get 50 % (tens of microseconds; medians move by up to 30 % between runs, once 60 %),
  passes under ~20 µs get 2 µs absolute (the timer ticks in about 1 µs). `Executor::take_gpu_frames`
  gives the per-frame pass times (capped at 16,384 frames; reset by a rebake).
- Repeatability: three back-to-back `--bench all` runs, 81 metrics, 0 flagged between any two;
  GPU totals agree within 1 %. 0 validation messages (`AE_VK_VALIDATION=1`, 30 frames each). All six
  scenes take about 8 s, most of it building the map and the sim.
- Baseline (RTX 3060 Ti, `bench/results/baseline/gpu-*.json`), GPU ms per frame:

  | Scene | Total | `terrain lod` | `terrain` | Leaves drawn per frame |
  |---|---|---|---|---|
  | overview | 0.40 | 0.22 | 0.17 | 423 |
  | army | 0.41 | 0.21 | 0.15 | 46 (units 0.04) |
  | orbit | 0.48 | 0.23 | 0.23 | 2,619 |
  | close | 0.36 | 0.21 | 0.15 | 42 |
  | palette | 0.26 | 0.21 | 0.04 | 42 |
  | cliffs | 0.59 | 0.23 | 0.36 | 14,043 |

  The CBT update (`terrain lod`, a compute pass) is a fixed ~0.21 ms in every scene, half or more of
  the frame: the first thing to look at for GPU time.
- Not done: no GPU runner in CI, so nothing runs it automatically; scenes are built into the
  client (not data); one resolution; the CPU times are too noisy to gate small changes.

Threaded recording (`ExecutorConfig::record_threads`, `ae-client --record-threads N`, default 1):
- `Executor::execute` first works out every pass serially in baked order: skip, barriers (the access
  state machine is order-dependent), first-use load-to-clear, clear values and attachments. Then,
  with `record_threads > 1`, a recorder that offers `Recorder::shared` (a `SharedRecorder: Sync`
  view for one frame) and at least two passes to record, each pass is recorded into its own primary
  command buffer (one pool per slot and pass, made at bake time) on a rayon pool of that many
  threads. A head buffer holds the timestamp-query reset; one `vkQueueSubmit2` runs them in baked
  order. Otherwise everything goes into one buffer on the calling thread, as before. Each pass
  records the same commands either way (timestamps, label, barriers, rendering scope, viewport and
  scissor, payload); primaries instead of secondaries avoid rendering inheritance. The rule is
  fixed, never timing-based.
- `TerrainApp` records through a borrowed `SceneRecorder` (terrain and unit renderers, fullscreen
  programs, sampler), without the module's WASM instance. `RenderApp::Pass` must be `Sync`.
  `DemoRenderer` caches descriptor sets while recording, so it stays serial.
- Checked: `--capture` with 10k units and under the `post` module, 1 vs 4 threads: byte-identical,
  0 validation messages, 60 of 60 frames parallel. `depth_and_multiple_targets` (D32 and D32S8)
  run serial and on 3 threads. New GPU test `parallel_recording_matches_serial`: 24 graphics passes
  × 3,000 draws, later passes over earlier ones, identical pixels under synchronization validation.
  Windowed `--exercise --record-threads 4` under validation, 8–10 s (one run with the `post`
  module): 7 and 9 swapchain recreates (rebakes recreate the per-pass pools), every frame parallel,
  0 validation messages.
- Numbers (no validation): the stress graph records in 2.14 ms on 1 thread, 1.62 on 2, 0.78 on 4,
  0.58 on 8 (3.7×). The real scenes are too light to gain: their passes record in 40–60 µs (the
  terrain and units are GPU-driven, a few draws per pass), and 4 threads add 15–25 µs of fork-join
  and submit cost per frame (`--bench all --record-threads 4` vs 1: `cpu_frame` +20–40 %, GPU times
  unchanged). So the default stays at 1; threads pay off once passes issue thousands of draws.
- Not done: the parallel unit is a whole pass; one heavy pass cannot be split, and passes are not
  grouped (a pass per command buffer). The recording pool is the executor's own, not the engine-wide
  job pool the plan describes.

Golden `.dot` (Verification, "golden frame graph `.dot` output"): `crates/ae_render/tests/golden.rs`
bakes the native scene graph (with units presenting and reading back, without units) and the demo
graph (present, readback) and compares `dot::to_dot` with `tests/golden/*.dot`; it also checks the
export is the same when built twice. `AE_UPDATE_GOLDEN=1` rewrites the files after an intended change.
An edited golden line fails the test, naming the line.

Frame graphs from data files (the editor's M3 cost, "descriptor loadable from a data file"):
- `ae_render::graph_file`: a JSON file declares resources (`library` buffers, `image`s sized from the
  target with an optional `scale`, one `output`), fullscreen programs (`fragment`: a `.spv`, or a
  `.frag` compiled with `glslc`; constant `uniforms`) and passes (`library` or `program` payload,
  access strings such as `"depth depth:clear"` or `"units.counts transfer_dst discard"`, `flag` n for
  a conditional pass bit n of the app flags enables, `when` units / no_units / readback / present).
  The host appends present or readback copy + host read for the output, as the modules write them.
  It produces the same `Declared` (graph descriptor + program table) a module's `declare` returns.
- `RenderModule` is now WASM or a graph file (JSON when the bytes start with `{`), so a file goes
  through the same checks, library wiring and hot reload. `module::build("x.json")` inlines the
  shaders (`fragment_hex`) so the bytes stand alone; a raw file with paths is refused by name.
  `ae-client --render-module render/post.graph.json`; the watcher follows the file and its
  directory.
- `render/default.graph.json` and `render/post.graph.json` restate the two in-repo modules. Test
  `tests/graph_file.rs` (no GPU): same descriptors (decoded and re-encoded, since the builder's name
  blob follows call order) and byte-identical program tables, SPIR-V included, at 3 targets × 4 scene
  kinds, and the same uniforms and enabled passes for app flags 0–3. A changed uniform or flag in
  the file fails it. Unit tests cover role parsing and errors that name the pass and resource.
- `--capture` with `post` and with `render/post.graph.json` (2,000 units): byte-identical, 0 validation
  messages. Windowed, under validation: editing a uniform in the file reloaded it (2 loads); a
  misspelt program name was rejected ("pass `vignette`: no program `vignet`") and the running graph
  stayed. Removing the `vignette` pass from the file mid-run (a topology change): 2 loads, 2 graph
  bakes (1 in the same run without the edit), 0 validation messages. The client's exit line now
  prints the bake count.
- Not done: uniforms are constants (no time or camera inputs; that still needs a WASM module); no
  text form for compute programs (only library compute passes); no `ae-tool` command to convert a
  module's declaration into a file.

M3 is complete: every scope item has landed (depth/MRT, declaration ABI, reflection, instance streams
and GPU culling, `terrain_cbt` with material tilesets, threaded recording, the GPU bench, golden
`.dot`, graph files). The exit run (`ae-client` with 10k units, topology hot reload, validation
clean) is covered by the runs above (topology: the graph-file pass removal). What each part leaves open is in its "Not done" line. Next is
M4 (copy layer and fog).

### M4 progress

Built as libraries first, with synthetic-world tests and benches, before the schema, the game or the
client change.

`ae_sensors` (coverage):
- Per allyteam, one bit per cell for line of sight and for radar. A position becomes the cell
  `floor(x / cell)` (clamped to the grid), a radius `floor(r / cell)` cells, and a unit covers the
  cells with `dx² + dy² <= r²`, stamped per row as a span of half width `isqrt(r² - dy²)`. Integer
  math after the cell step and no hash maps, so it can move into the sim as a native service
  unchanged. Allyteams stamp in parallel, with the same bits as serial.
- Tests: three random worlds against a brute-force oracle of the same predicate (units off the map,
  zero and NaN radii, rows of unknown allyteams); parallel equals serial at 10k units; spans across
  word boundaries; `isqrt` exact up to 2⁶⁴.
- `ae-tool bench sensors` (baseline recorded): 10k units, 2 allyteams, 640² cells: 1.24 ms serial,
  0.76 ms parallel; 8 allyteams 0.36 ms parallel; 50k units 6.2 ms serial, 1.4 ms parallel.

`ae_view` (rule executor):
- Input: one tick's capture (entity ids, one column per field, allyteam per row) and the coverage;
  a `ViewSpec` gives each field a class (`Never`, `Always`, `OwnerOnly`, `Los`, `RadarDegraded`,
  `Ghost`) and names the position fields. An `Observer` (an allyteam and a local seed) builds its
  view table: rows `Own`, `Seen` (line of sight), `Blip` (radar only) or `Ghost`, a column per
  non-`Never` field, a per-row mask of the fields it may know (hidden values are 0), in view-id
  order.
- View ids hide sim ids: given on coming into view, in an order shuffled by the observer's seed;
  kept while the entity stays in view; new after a recycled id (new generation) or a return after
  absence. A ghosting table (one with a `Ghost` field) keeps a row last seen in line of sight as a
  `Ghost` with its last-seen `Ghost`, `RadarDegraded` (the exact position) and `Always` values, until
  the observer has line of sight to
  that cell again; a returning entity takes its ghost's id back. Blip positions drift by up to
  `wobble` world units, hashed from (seed, view id, tick bucket) and blended across `wobble_ticks`.
- Property test (`crates/ae_view/tests/property.rs`): 4 seeds × plain and ghosting tables × 60
  ticks, 300 entities, three allyteams, movement, churn with recycled ids, two observers, against an
  oracle written from the documented class table: layout without `Never` columns; row states equal
  the coverage; every entity in view has exactly one row; each field shown exactly where its class
  allows, hidden values 0, shown values exact (blips within the wobble, ghosts equal to the last
  sighting, never on a cell in line of sight); no word equals either half of a sim id; ids unique,
  ascending, kept in view, reused only by a returning entity taking its ghost's id; a ghost's own
  position equals the last sighting. It saw 105 ghost rows, 61,820 blip positions, and the two
  observers differed on 170 ticks. Five mutants of the executor fail it (`Los` shown in blips, an
  entity id in hidden values, ghosts kept in line of sight, ids reset each tick, ghosts without
  their position; the last was the executor's first version, found in review: ghosts over `Body`
  would have had x and y hidden). A unit test checks the wobble is bounded, smooth and differs by
  observer and id.
- `ae-tool bench view` (baseline recorded): 10k units, 2 allyteams, 7 fields shown, ~7,100 rows per
  observer of which 1,630 blips: one observer 0.52 ms, a tick for two observers (preparation and both
  builds) 1.08 ms; with a ghosting table 1.13 ms; the `_contact` case (allyteams mixed inside every
  squad, 10,000 rows per observer, as on the crossing map) 1.38 ms. 50k units and 8 allyteams: 3.3 ms
  for two observers.

View classes in the schema, teams and sensors in the sim (superseded 2026-11-30: the class is the
component's, `#[component(view = ...)]`, and the mixed components were split; see "ae_ecs: replacing
flecs"):
- Field flags bits 8..12 carry the view class (`ae_abi::FIELD_VIEW_*`; 0 is never, so a field nobody
  classified stays hidden; the host decoder already accepted unknown flag bits).
  `#[field(view = "los")]` (`never`, `always`, `owner`, `los`, `radar`, `ghost`) sets it;
  `FieldDecl::view()` reads it. The SDK's engine components are classified: `Body.x/y` radar,
  `vx/vy/radius` line of sight; `NavAgent.max_speed/profile` line of sight, `mode` owner;
  `Goal.x/y` owner, `group` never.
- New engine components `ae_sdk::nav::Team { ally }` (always) and `Sensor { los, radar }` (line of
  sight), ids `0xAE00…09` and `…0A`. They reach a game's schema without the game naming them (as
  `ae-sim`'s new `schema_dump` example shows for the crossing game).
- `NavPlugin::teams` (default 0: unchanged worlds): `nav_spawn` adds a `Team` and a `Sensor` to every
  map unit. Allyteams are equal shares of the units ranked by spawn x (the crossing plan spawns one
  dense block; a split by map stripes gave 150 vs 2,850), line of sight by class (`CLASS_LOS`, 300
  to 650 m), a 2,200 m radar on every 25th unit.
- The pinned crossing digest moved (`0x59aa…f2de` to `0x2869…d4be`; dev and release agree, all worker
  counts agree): declaring two more components shifts flecs entity ids. With the two components
  removed, the view-class bits alone left it unchanged. Every SDK component added later will move
  game digests the same way; giving game entities a fixed id range would end that.
- `ae_services::view::ViewPipeline`: captures every 4-byte field of `Body`, `Team`, `Sensor` (and
  named extra components) that has a view class, plus the sensor inputs, stamps coverage at 32 m
  cells and builds observers' tables.
- Test `ae_services/tests/view.rs`: crossing, 3,000 units on 512 cells, 2 teams, two observers
  every 15 ticks. Own rows are exactly the allyteam's units (all fields, `mode` included); `Seen`
  rows are enemy units in line of sight with no owner fields; blips show no line-of-sight or owner
  fields; no view word lies in the entity index range; the observers' worlds differ (observer 0:
  1,500 own, 1,350 seen, ~105 blips; observer 1 sees all 1,500 enemies). Viewing leaves the digest
  unchanged, and with teams 1 and 2 workers agree. Two views build in 0.4–0.9 ms here (3,000 rows).

The client draws an observer's view (`ae-client --teams N [--observer K|all]`):
- With `--teams`, the sim thread runs a `ViewPipeline` and one `Observer` (default allyteam 0;
  `all` draws everything as before). Units are streamed from its view table: own units in their
  class colours, enemies in line of sight in the same classes tinted red, blips grey (their class
  and radius are line-of-sight fields, so a blip gets a fixed 5 m radius). The streamer now matches
  rows by key (entity, or view id) and snaps a row whose state changed (a blip seen, a unit lost)
  instead of interpolating across it. `MAX_CLASSES` went from 8 to 16 (11 classes in use).
- Fog of war on the terrain: `TerrainApp::with_vision(VisionFeed)`. The sim publishes the
  observer's line-of-sight plane and the cells it has ever seen (OR of every tick's line of sight);
  the renderer copies the newest frame into the slot's host-visible storage buffer (binding 13,
  two bit planes) in `prepare`, only when it changed, and `FrameUbo` gained a `vision` vec4. Flag 64:
  the shader blends the four nearest cells (1 in sight, 0.5 explored, 0.2 never; lookups clamped
  to the grid) and desaturates what is out of sight. A host write before submit needs no graph pass.
- GPU test `vision_shades_the_terrain`: full line of sight is byte-identical to no vision; with sight
  on the left half the left matches no vision (luma 167.0 vs 167.0), explored ground reads 132.6 and
  never-seen ground 96.2 (sRGB bytes); a feed with no frame yet reads as never seen. All 15 GPU tests
  pass with validation.
- Captures (`--teams 2 --capture`, 10k units at tick 300): observer 0 has 5,000 own, 4,409 seen,
  91 blips; observer 1 5,000 own, 4,815 seen, 185 blips. The ships in the river, out of observer 0's
  sensors, are not drawn for it. The view path on the sim thread, first build (every id fresh):
  capture + coverage 0.87–0.90 ms, view 1.48–1.54 ms, rows + stream 0.19–0.20 ms.
- Windowed `--teams 2 --seconds 10 --exercise` under validation: 9 swapchain recreates, 0 messages,
  5.4 ms/tick sim, capture + view + stream 2.5 ms per tick on the sim thread, 1 late tick.
- `ae-client --bench all` against the baseline: all 81 GPU metrics unchanged (vision off costs
  nothing measurable).

Real workload: `ae-headless --game crossing --nav water --units 10000 --ticks 300 --workers 8 --teams 2
--observers 2` (new options: after every tick, capture, coverage and the observers' builds, medians
over the second half): 10,000 own + 9,224 seen + 276 blip rows across the two views; building both
1.55 ms (0.77 ms per observer); capture + coverage 0.84 ms more, so the whole view step is 2.4 ms.

M4 exit criteria: two observers see different worlds (the live test and the captures); the
property test holds against an independent oracle; building the views of two observers takes
1.55 ms at 10k units on the crossing map (under the 2 ms the exit asks), but capture and coverage
add 0.84 ms, so the full copy-layer step for two observers is 2.4 ms.
- Not done: the game's churn replacements get no `Team`/`Sensor` and leave every view (the live
  test checks it, and that flecs gives recycled indices a new generation, so their 64-bit and view
  ids are fresh); ghosts are only exercised on synthetic worlds (the crossing game has no static
  units); the optional trusted WASM view-rule kernels and the `ViewSlot` latest/previous publish of
  the architecture do not exist (the client's sim thread publishes a stream and a vision frame);
  explored cells are remembered by the client's sim thread, not by the copy layer; there is no key
  to switch observers while running; radar shows no coverage on the terrain; jammers, sonar and
  seismic sensors are not modelled; the sensors run on the view side, not as a sim service (the
  plan lists them under native services); decals do not exist yet. (The units' own shadows, M7,
  follow fog for free: casters are the observer's stream, so a hidden unit casts none.)

M4 is complete with the caveats above. Next is M5 (lockstep and replay).

### M5 progress

One sim per process: a second `Runtime` in the same process fails ("column arena already installed",
flecs' column allocator is process-wide), checked with two identical configs at once. So
multi-client lockstep runs one process per client from the start (loopback UDP); in-process tests
can cover the relay and protocol logic only.

Player commands (`ae_sim::input`):
- `TickBundle { tick, commands }`, a command being `{ player, stream, bytes }`: one event of a
  stream the game marks as a command stream (`#[component(event, command)]`, schema flag
  `COMPONENT_COMMAND`; the SDK marks `MoveOrder` and `OrderPoint`). The one input type: replays and
  the relay will carry the same bundles. Binary encoding with a round-trip test.
- `Runtime::tick_with(world, workers, &bundle)` appends the valid commands to their streams before
  the first layer, in bundle order (whoever builds the bundle fixes the order; peers never sort), so
  readers see them that tick; it drops commands on unknown or non-command streams or of the wrong
  size, identically everywhere, and counts both (`TickStats::commands_in/dropped`). `tick` is
  `tick_with` an empty bundle. Commands name 64-bit sim ids, never view ids.
- Test `ae_services/tests/input.rs` (crossing with the game's own orders held back): `MoveOrder`
  commands for 40 units at tick 10 make only ordered units travel far (39 of 40 did; others are
  pushed aside); the same bundles in a fresh run give the same digest; three invalid commands are
  dropped and the world is as without them; an order for a nonexistent entity is ignored the same
  way every run. Crossing's pinned digest is unchanged (the command flag is not hashed).
- Not done: ownership (a player ordering another's unit) is not checked; that belongs to the relay
  or to game systems reading `Team`.

Replays (`ae_replay`, `ae-headless --record / --replay --verify`):
- A replay is a header (engine version, xxh3-128 of the game module and of its schema section, the
  game parameter, the host configuration `map`, `map_cells`, `teams`, the checkpoint interval), the
  tick bundles that have commands, checkpoints (digest total and its parts per component and host
  service), and an end record. `Header::check` names the first difference; a file without its end
  record is refused.
- `--record FILE` runs one worker count, with `--script orders` (two players; every 40 ticks each
  orders about 1 unit in 16, chosen by a hash of entity and tick, to a point up to 800 m away; built
  from the world alone) and a checkpoint every `--checkpoint-every` ticks (default 30; a digest costs
  0.9 ms at 10k units against a 4.2 ms tick, `AE_DIGEST_COST=1` measures it). `--replay FILE
  --verify` builds the world the header names, feeds it the file's bundles only and compares every
  checkpoint; a mismatch prints the tick and the differing parts and exits 1.
- 4,000 units on 1,024 cells, 600 ticks, 7,424 commands: 364 KB; replayed at 1 and 8 workers, all 20
  checkpoints match; another module is refused ("the game module differs").
- Sequential runtimes in one process: the column arena was keyed by the address of the runtime's
  memory, so a second runtime only worked when its memory landed at the same address (tests had
  been lucky). A runtime now releases its arena when it drops (`ae_ecs::arena::release`), and the
  next one installs a fresh arena. Still one live sim per process.

Desync localisation (`--replay FILE --bisect --inject TICK:Component.field:ROW`):
- `Runtime::poke` overwrites a 4-byte field of one entity (fault injection only). The bisect runs
  three times from tick 0, since there are no snapshots: the faulty run recording every tick's
  digest; the clean run up to the first tick whose digest differs, dumping every component row
  there; the faulty run again to that tick, dumping and diffing rows by entity and field (values
  shown by field kind). A divergence that shows only in a host service's part is reported as inside
  that service.
- Water map, 4,000 units, a bit of `Body.x` flipped on one unit after tick 200: "first divergence
  after tick 201 ... parts that differ: (host nav), Body", one row, that entity's `Body.x`, in 4.6 s.
  Digests compare states after ticks, so the fault shows after the next tick, by when the nav service
  may have moved the unit and its neighbours by it.
- Test `bins/ae-headless/tests/replay.rs` drives the binary: record (600 units, 120 ticks, scripted
  orders), verify at 1 and 2 workers, refuse the sandbox module, and bisect a flipped `Body.y`
  (divergence after tick 61, at the injected entity, at most 3 entities).
- Not done: bisect compares two runs on one machine; between machines it would need each side's
  per-tick digests and rows (the relay's job); no Windows or aarch64 runs (no such machines here),
  so "replay digests equal on Linux and Windows" is not checked.

Lockstep over UDP (`ae_net`, `ae-relay`, `ae-headless --connect`):
- Relay-paced: `ae-relay --players N --ticks T [--hz 30]` waits for N clients whose world headers
  agree (the replay header), then closes one bundle per tick on its own clock from every input a
  player sent for that tick or earlier, by player, then intended tick, then the player's order; a
  late input goes into a later bundle, so no client waits for another, only for the relay. Clients
  run tick t only with bundle t.
- Loss needs no handshakes: every 10 ms a client resends all inputs the relay has not reported taken,
  the next bundle it needs and its recent digests; the relay sends each client the bundles from the
  one it needs (up to 48 KB per datagram). Inputs are scheduled `rtt/2` in ticks plus 2 ahead
  (adaptive input delay from the echoed timestamps).
- The relay compares the digests every client reports at each checkpoint and at the end (a desync
  is reported with each player's digest and makes it exit 1), and `--record` writes the game as a
  replay (bundles, plus the agreed digests as checkpoints) that `ae-headless --replay --verify` checks
  alone. `ae_net::Emulator` delays (latency + jitter, so reordering) and drops (seeded) outgoing
  datagrams on either side.
- Clients with `--script orders` send their own player's orders (at most 32 per order tick);
  `--inject` makes one client diverge.
- Run: relay + 4 clients (2,000 units, 512 cells, 2 workers each), 40 ms latency + 0..30 ms jitter
  + 5% loss on every sender, 300 ticks: 29.4 Hz, 1,024 commands (1 taken late), 10 digest rounds, in
  sync, the relay dropped 922 of 17,280 datagrams; the recorded replay verifies (10 checkpoints).
- Test `bins/ae-headless/tests/lockstep.rs` (builds `ae-relay`): 3 clients, 30 ms + 0..20 ms jitter +
  5% loss, 240 ticks: in sync, 8 digest rounds, every client at the agreed digest, the recording
  verifies; then a bit flipped in one client after tick 100 is reported as a desync at tick 120 (the
  next checkpoint) and the relay exits 1.
- Not done: QUIC (`quinn`) as planned; plain UDP with idempotent packets instead, no encryption or
  authentication; players cannot join late or reconnect; the relay does not validate ownership;
  checkpoints only carry totals over the network (parts stay local), so a network desync is
  localised by replaying the recording with `--bisect` on one machine.

### M6 progress

Content files and the catalogue:
- `ae_vfs`: a stack of directory mounts (a later mount overrides files of earlier ones); content
  paths are relative and `/`-separated (absolute, `..`, empty parts and backslashes refused);
  `content_hash` is xxh3-128 over every visible file's path and bytes, for replay and lockstep
  headers. Archives will be another kind of mount.
- `ae_catalog`: defs as JSON (the graph files' format family): components and field values,
  `extends` (field by field) and `abstract` defs. Resolved against the game's schema to component
  bytes (unset fields zero); a def id is FNV-1a of its name, like component ids, so adding a def
  renumbers nothing. Twelve errors are tested to name the def and the problem (unknown component or
  field, wrong kind, integer out of range, entity/byte fields, events, unknown parent, `extends`
  cycle, version, unknown keys, a def in two files). `CatalogFile::write` is canonical (sorted keys,
  two-space indent): parse, write, parse gives the same bytes, and messy input writes canonically.

Spawning defs (`ae_sdk` feature `catalog`, `ae_services::catalog`):
- `SpawnRequest { def, ally, x, y }` (event) and `Def { id }` (line of sight); the host system
  `catalog_spawn` spawns each request in event order: the def's components, `Body.x/y` at the
  request, a `Team`, a `Def`; an unknown def is skipped and counted in its digest part.
- Schema records in the game crate: a type's record lived in its defining crate's object, which the
  linker drops when nothing references it (the skirmish game only emitted `SpawnRequest`, and named
  no nav type at all). `#[system]` now also writes copies of the records of every type it names,
  and `ae_sdk::declare!(T, ...)`, `use_nav!()` and `use_catalog!()` declare types a game uses
  without naming them in a system. The parser already accepted identical duplicates; crossing's
  pinned digest is unchanged.
- `games/skirmish` (new): parameter = map side in metres << 24 | tanks << 40; `start` spawns a
  `factory` at each allyteam's base (15% in from opposite corners) and its tanks in a ring;
  `content/defs/units.json` holds `unit`/`structure` (abstract), `tank`, `factory`, and a game
  component `Health`. Test `ae_services/tests/skirmish.rs`: the catalogue loads through the VFS;
  each allyteam gets one factory at its base (radius 20) and 6 tanks within 130 m (radius 4); the
  view of each allyteam has exactly its 7 units as `Own` rows (the M4 gap for game-spawned units is
  closed); 1 and 2 workers agree.

Skirmish rules (all in the game crate; content in `games/skirmish/content/defs/units.json`):
- Components `Health`, `Armor`, `Weapon`, `Factory` (its own economy: income, cost, build time, the def
  it `builds`), `Orders`, `Match`; event streams `Presence`, `DamageRequest`, `Damage`, `FactoryCount`.
- Systems: `produce` (metal, then a unit of `builds` beside the factory), `rally` (new units ordered
  to the enemy base), `scan` → `fire` (nearest enemy in range off cooldown) → `armor` (each request
  less armor, at least 1) → `apply` (health; despawn at 0), `census` → `judge` (no factories left:
  the other allyteam wins; both in one tick: a draw). Damage is a chain of streams, each read in
  event order, so the outcome never depends on how many workers emitted.
- The catalogue takes a def name for a 64-bit field (`"builds": "tank"` is the tank's id);
  `ae-tool catalog-fmt FILE...` rewrites catalogue files canonically, and the test checks the
  game's content file is canonical.
- An even match stalls: the armies meet in a corridor of the land map 1.1–1.4 km from the enemy
  factories, only the fronts fight (first at 144 m, just outside the 140 m range I started with;
  200 m now), and both factories keep feeding them. With a handicap (parameter bits 48..56: 30 more
  starting tanks for allyteam 0) allyteam 0 breaks through and wins at tick 2,497, with the same
  tick and digest at 1 and 2 workers (test `skirmish.rs`).
- `ae-headless --content DIR` mounts a game's content, loads its catalogue against the module, adds
  the catalogue service, and puts `content = <hash>` in the replay and lockstep header: a replay of
  the skirmish refuses to play without `--content` ("content = … in the replay, unset here") or with
  one tank's hp changed (two hashes named). Recorded handicap match: 2,600 ticks, 87 checkpoints,
  48 KB, verifies at 1 worker (end-to-end test in `tests/replay.rs`). `Header::check` was being
  called from the wrong side, which reversed its messages; fixed.
- Since then: units take commands, the client plays allyteam 0 and bots play the rest (below).

Command queues, attack-move and bots:
- `UnitCommand { entity, kind, append, x, y }` is the game's own command stream (move, attack-move,
  stop; `append` 0 replaces the queue, 1 queues behind it); `Queue` holds up to 4 commands and what
  the unit is doing about the head. The `orders` system (after `scan`, so it reads this tick's
  `Presence`; nav takes its orders next tick) replaces `rally`/`Orders`: a new unit queues a move
  to its allyteam's rally point (220 m in front of its base); a move's head pops when nav reports the
  unit `ARRIVED` or `UNREACHABLE`; an attack-move looks for the nearest enemy within 1.5× weapon
  range every 8 ticks (staggered by entity): out of range it chases (re-ordered when the enemy moved
  32 m), in range it stops and holds, with none left it goes on. Orders to the same point in one tick
  share a nav group (one flow field). Nothing attacks on its own any more.
- `ae_bot::SkirmishBot` (new crate): a host-side command generator for one allyteam. Every 30 ticks
  (its own phase) it counts its idle units (empty queue, past the rally) and, with `wave` or more,
  attack-moves all of them at the enemy base. It reads only its own `Team`/`Queue` rows and the base
  positions every player knows; its commands go into the tick bundle like a player's, so replays
  record them and lockstep peers do not run each other's bots. `SkirmishBot::pair`: waves of 8 for
  allyteam 0, 16 for allyteam 1.
- Golden (`ae_services/tests/skirmish.rs`): the pair plays a 2 km land map from 6 tanks each;
  allyteam 1 wins at tick 6,363, digest `40c9e1b9faa89d3b33ab7d8aee5eb74e`, the same at 1 and 2
  workers and in dev and release builds. It replaces the handicap match (bits 48..56 still work).
  The test also checks that attack-moves engage (24,411 unit-ticks chasing, 2,070 holding, 106
  returns to heading on), since weapons fire regardless of orders and a wave that only walked would
  win too. A second test checks the queue: replace, append, pop on arrival, stop.
- `ae-headless --script bot` (record, and `--connect` where player P is bot P): a recorded bot match,
  6,400 ticks with 184 commands and 214 checkpoints, 133 KB, verifies at another worker count; the
  replay end-to-end test records 1,200 ticks of it. Over the relay (2 bot clients, 30 ms + 0..20 ms
  jitter + 5% loss, 1,500 ticks): 29.9 Hz, 40 commands, 50 of 50 digest rounds in sync, and the
  relay's recording verifies at 2 workers (run by hand, not a test). A lockstep client sends at most
  32 commands per order tick, so a larger idle pool goes over several bot decisions.
- `ae_bot::unit_command` encodes a `UnitCommand` for the bot, the client and the tests.
- `ae-client --game skirmish`: right click moves, ctrl+right click attack-moves, shift queues;
  allyteam 1 is the bot (with `--observer all` both are). Clicks carry shift/ctrl state.
- Not done: no ownership check on commands (the game cannot see who sent an event, and the relay does
  not check either; runtime-supplied sender metadata is the fix); idle units do not guard (they
  only shoot what comes in range); the bot does not scout, defend or build; archives and manifests
  in `ae_vfs`, and `.aemap`, are still to do for the exit criterion "defined only by an archive".

Archives and packages (`ae_vfs`):
- Zip archives mount like directories (`Vfs::mount` takes either). The reader takes stored and
  deflated entries (`miniz_oxide`), checks every entry's CRC-32 and size, and refuses encryption,
  zip64, multi-disk, duplicate paths and non-content paths. The writer is deterministic (sorted
  entries, a fixed 1980 timestamp, deflate level 6 unless stored is smaller), so a package's bytes
  follow from its files alone. Python's `zipfile` reads our archives and we read its own; an
  archive of a directory has the directory's content hash.
- A package is a directory or archive with `manifest.json` (`name`, `version`, `kind` = game, map,
  mod or library, `depends` = names or `name@version`; unknown keys refused). The manifest is
  metadata: not a content file, not in the content hash (so the skirmish content's hash, and its
  replays, are unchanged by its new manifest). `Library::scan` finds packages in directories (zip
  files by signature, any extension); `resolve` orders a package after its dependencies (each once,
  depth first), naming cycles, missing packages and who needed them, and two versions of one name.
- `ae-tool pack DIR OUT` writes a package directory as an archive and prints its content hash;
  `ae-tool unpack-list FILE` reads and checks every entry.

Map packages (`ae_map`) and games from archives:
- A map package (kind `map`) is `map.json` (version, side in cells, terrain seed, water level in
  dm or none, a terrain-type table of name / cost / solid / material, start points, description) and
  two PNGs an image editor opens: `height.png` (16-bit greyscale, ground height in dm, 0..=2400,
  before water) and `types.png` (8-bit, indices into the type table). Colour and normal detail stay
  in the shared tilesets. Loading checks sizes, bit depths, height range, type indices, materials and
  unknown keys, naming the file and cell. `GameMap::to_terrain` floods water last, as the generators
  do; `from_terrain` makes one type per distinct cost / solid / material. Both crossing maps go
  through export, a zip and loading bit-identical (terrain digests equal), and the files are
  deterministic.
- `Map::Loaded` + `NavPlugin::loaded(terrain)`: the nav service on a loaded terrain (land movement
  classes; `scenario::terrain_plan_with`, no units of the map's own unless asked for).
- `ae-tool map-export land|water CELLS DIR [NAME]` writes a generated map as a map package;
  `games/skirmish/maps/crossing` (package `skirmish-crossing`, 256 cells, 6 types, 20 KB) is the
  land map so exported. `ae-tool pack DIR OUT --module GAME` adds the built sim module as
  `module.wasm`.
- `ae-headless` builds every run in one place (`setup.rs`): a mount stack from `--package SPEC|PATH`
  (repeatable, each with its dependencies from `--packages DIR` libraries) and `--content DIR`; its
  `module.wasm` is the sim module (else `--game`), its `defs/` the catalogue, its `map.json` the map
  (else `--nav`). Headers add `packages = name@version,...`; a replay of a package run finds them
  in `--packages` by name (without one it says so). Headers of runs without packages are unchanged.
- Test `ae-headless/tests/packages.rs`: the skirmish's game package (content + `module.wasm`) and
  the map package, zipped into a library, play a 1,500-tick bot match with no `--game` and no
  `--nav` and end at the same digest as the source path (game crate, content directory, generated
  map); the recording replays from the library by name. It also checks the committed map package
  still equals the generated map. (By hand: the 6,400-tick match from archives ends at the same
  `ffc0d8ea4ea2f386` as from source.)
- Start points reach the game: `ae_sdk::nav::MapStart { index, count, x, y, extent }` (engine id
  `0xAE00_0000_0000_000D`), emitted once at tick 0 by the nav plugin's new `map_starts` host system
  from `NavPlugin::starts` (a loaded map's `starts`; generated maps have none). The skirmish
  schedules `host(map_starts)` first: its bases are the first two start points (else, on a generated
  map, the parameter's corners), kept in `Match.base_x/base_y` (view `always`) and published every
  tick as `Base` events for `orders` (rally points). Starting tanks default to 6 when the parameter
  does not say, so a map package with starts needs no parameter. The bot reads the bases from
  `Match` (`ae_bot::bases`) instead of recomputing them.
- The event store's digest leaves out streams with no readers that never held an event: adding
  `MapStart` to the SDK put its record into the crossing game's schema too (the linker keeps the
  object's records) and moved crossing's pinned digest; with the rule it is back to `286918c1…`.
- Golden re-pinned on purpose (larger `Match`; the rally now waits for the `Base` events): allyteam
  1 wins at tick 6,457, digest `b7159ef63b6848f4612f49b4dd2522b7`, 1 and 2 workers, dev and release.
- The archive test now runs the packages with no game parameter at all. Its state equals the
  source run's in every digest part but the event store's: the store hashes stream positions, and
  the archive run has a `MapStart` stream the generated map does not.
- `ae-client --package SPEC|PATH ... [--packages DIR]`: game, content and map from packages
  (`ae_vfs::resolve_specs`, shared with `ae-headless`); the map package is drawn and simulated
  (`--map` is ignored). Checked by hand: windowed with two bots, and `--capture` (12 of 12 units
  visible).
- Not done: no match file (teams, players, handicaps as data); no resource placement in maps; no
  import settings or hash-keyed cache; packages are not synced between lockstep peers (each needs
  the same files; the header's content hash refuses others).

One archive is the whole game: `ae-tool pack games/skirmish/content OUT --module skirmish --with
games/skirmish/maps/crossing` (59 KB: content, `module.wasm`, the map's files; the map's manifest left
out), run as `ae-headless --package OUT --units 0 --script bot` with no library, `--game`, `--nav` or
parameter. `packages.rs` plays it for 6,500 ticks (the match is decided at 6,457). Its state equals the
source run's in every part but the event store's, and its total digest `5bdc31cf5379b7760c4b88f1e82fe5e4`
is pinned, the same in dev and release: the bot-vs-bot golden of the archive-defined game. With
packages, `ae-client` passes parameter 0 unless `--param` is given, so the archive's defaults rule (6
tanks, the map's starts), as in headless.

Benches at the end of M6 (`ae-tool bench all --label m6`, CPU suites; `bench-diff` against
`bench/results/baseline`): 287 metrics, 0 regressed, none of them affected by M6's changes for the
worse (the event-digest rule, the new sim systems). The GPU suites were not rerun; nothing in render
changed. Not done: no benches of their own for `ae_vfs`, `ae_map`, `ae_catalog` or `ae_bot`, or a
skirmish scenario bench.

M6 is complete with the caveats above (no ownership check on commands; no match file; the bot only
attacks in waves; the client's mouse orders (right click, ctrl, shift) have only been smoke-run, not
played by hand). Next is M7 (water, shadows, particles, decals).

M2's exit command also runs as `ae-tool navbench --scaling` (forwards to `ae_nav`'s `navbench` binary in
the same target directory).

### M7 progress

Water (`cargo test -p ae_render --test gpu water -- --ignored`):
- Scope against the plan's `water_ra`: RA3's pass order (wave-particle simulation, planar reflection,
  refraction copy, underwater pass, the surface, spray) is not ported. What is ported is its
  surface's composition, cut to what reads at RTS distances: the ground under the water, tinted by
  its depth (as since M3) and now lit by caustics, is the refraction and underwater part, and the
  surface blends over it. A deliberate deviation, not `water_ra` done: no planar reflection (the
  surface reflects an analytic sky), no refraction distortion, no displaced geometry, no wakes, no
  bubbles or spray. Those would need a reflection pass of the terrain (its LOD is the main
  camera's) and copies of the scene, and are worth it close up, not at 1–3 km.
- Library pass `water.draw` (graphics; one colour attachment loaded, the depth buffer as
  `DepthRead`; no library resources). `Attachments::depth` is now `DepthUse::{Write, Read}`, so
  `library::check` takes `DepthRead` for the water pass only (and refuses it for the terrain and
  units, a depth write for the water, and the pass in a scene without water; unit tests).
  `LibraryEnv::water`; the native graph declares the pass after the units (the target's third
  writer, the depth buffer's reader). New goldens `scene_units_water_present` and
  `scene_water_readback`; the existing ones are unchanged.
- Opt-in like the tileset and vision: `TerrainApp::with_water()` (on a map with a water level),
  `TerrainView::water` switches it per frame (the pass records nothing; the terrain drops its
  caustics). `TerrainView::time` (new): animation time, by default the wall clock when presenting
  and the frame index / 60 when reading back, so captures and tests are deterministic.
- Render modules: `DECLARE_WATER` (flag bit 2; a module that ignores it draws no water, so the
  contract stays at version 1), `DeclareEnv::water` in the SDK, `when: water | no_water` in graph
  files (every file is checked for all eight flag combinations). `render/default` and `render/post`
  (code and `.graph.json`) declare the water pass; the default module still declares the native
  graph pass for pass in all eight scenes.
- The surface (`water.vert`, `water.frag`): one quad at the water level over the map, so the depth
  test against the terrain and units decides where water shows (keeping early-Z; no shoreline
  geometry). Eight analytic wave trains from 48 m to 0.75 m (deep-water speeds) shade it; each fades
  out as it nears three pixels and its slope becomes roughness that widens the sun's highlight
  (RA3's `rough`), so the glitter neither aliases nor disappears with distance; waves calm in the
  shallows. Fresnel (Schlick with F0 0.06, raised from water's 0.02 so the ripples read from straight
  above) weights an analytic sky; the sun's glints
  are added light, hence a new premultiplied blend (`pipeline::Blend::{Off, Straight,
  Premultiplied}` replaces the bool). Shore foam: crests running in through the last 1.5 m and a
  line along the waterline, laid on by drifting noise (RA3's `shoreWaves`, by depth instead of a
  baked travel time). The waterline fades over the first 0.5 m (the mesh and the plane meet there).
  Fog of war and distance fog apply to the surface's share, so the blend gives the fogged mix of
  surface and ground. Vision lookup, fog and noise moved to `terrain_shading.glsl`, shared with the
  terrain.
- GPU test `water_covers_the_low_ground_only` (flat map, land half 20 m above the water, water half
  20 m under it, an island 35 m high in it, a land unit and a ship; validation on): water added but
  switched off is byte-identical to no water; with water, 0 of the land and island points change
  and 1,661 of 1,678 water points do; the ship keeps its colour; never-seen water gets half of what
  the surface adds in sight (7.2 vs 14.3); half a second later only water points change. Turning the
  pipeline's depth test off fails it (the island's far edge: over land the waterline fade alone
  shows nothing, which the first version of the test, without the island, did not catch). All 16
  GPU tests pass with validation.
- `ae-client`: water on by default on wet maps, `--no-water`, O toggles it. With validation: a
  capture with two teams (fog of war on the lake) and an 8 s windowed `--exercise` (7 swapchain
  recreates) with 2,000 units, 0 messages. Through the render modules (`--render-module default`
  and `post`, the lake view of the README): the water pass runs in both graphs (in `post` into its
  intermediate image, then graded), 0 messages.
- Cost (`ae-client --bench all --label m7-water` against the baseline; the five water-map scenes now
  draw water): `water` 2–3 µs in the close and army views, 9 µs over the overview, 23 µs in the
  orbit; 0 of 81 earlier metrics regressed (terrain draw +2–5 %, inside the tolerance).
- Found on the way: `.gitignore`'s `*.dot` kept the golden plans out of git, so the golden test
  failed on a fresh checkout; they are now tracked.
- Not done: everything listed under scope above; no underwater view (the surface is not drawn
  with the camera below it); one water level per map (the nav terrain has one); foam is thin on the
  crossing map's steep banks; the colours are tuned by eye on a few captures.

The hills' shadows (`cargo test -p ae_render --lib sun`, `cargo test -p ae_render --test gpu hills -- --ignored`):
- The plan's "cascaded shadows" split in two. The terrain's shadows are not a shadow map: the sun
  is fixed and the terrain is a heightfield, so `terrain::sun` computes per heightmap corner the
  *shadow height*, the highest point above it that terrain toward the sun shades (`S(p) = max over
  t of H(p + t d) - t tan(e)`), and every receiver compares its height with it. Exact at every
  distance, no depth bias or acne, no cascades, and view-independent: hills off screen or behind
  the camera cast into the view (a shadow map drawn from `terrain.leaves` would not, the draw list
  being culled and refined for the main camera). The units' own shadows (casters that move) are
  the next step, a shadow map of the units only.
- On the CPU, exactly: each corner marches toward the sun one cell at a time over the bilinear
  heights and stops when even the map's highest point could not rise above what it found, rows
  split over threads; 51 ms for the crossing map's 2561² corners, on the render thread when the
  renderer is made. A first version swept the map once against the light
  (`S(p) = max(H(p), S(p + s d) - s tan(e))`, interpolating between rows): O(n), but the
  interpolation diffuses thin ridges' shadows away (a 3-corner tower's lost half its height over
  10 steps; the unit test caught it). Terrain edits keep it current: `TerrainEditor` holds the
  shadow heights and `sun::update` recomputes the edited rectangles and as far away from the sun
  as any shadow can reach (5 ms for a 10x10 edit on the crossing map, mostly scanning for the
  height range); `TerrainUpdate::shadows` carries the regions (unit test: equal to a recompute
  from scratch; the editor's test: equal to a map built from the edited cells).
- Receivers: an R32F texture (binding 14 of the terrain set, binding 5 of the units'), flag 256
  (`FLAG_SHADOWS`) and `counts.z` bit 0 for the units. The terrain compares against the bilinear
  height at the pixel, not the mesh's height (the LOD error would read as shadow on convex
  slopes); units and the water surface against their own height. Light fades over 0.8 cell of
  depth into the shadow (the edge follows the corners, so a sharp edge shows their staircase).
  Shadows dim the sun's term only (sky light stays); on the water they take the glints, and the
  caustics under it go with the ground's sun term. One sun for every pass: `sun::direction()`
  (the terrain and units had each their own copy of it).
- Opt-in like water: `TerrainApp::with_shadows()`, `TerrainView::shadows` per frame; `ae-client`
  on by default, `--no-shadows`, H toggles. No graph change (no new pass or resource; the goldens
  are unchanged).
- GPU test `hills_shade_away_from_the_sun` (flat map, two 90 m towers, one in view and one whose
  every corner is off screen, a unit in a shadow and one in the sun, validation on): shadows made
  but switched off are byte-identical to none; 0 of 7,132 sunlit ground points change; 23 of 24
  points in the in-view tower's shadow and 32 of 32 in the off-screen tower's lose a quarter of
  their brightness or more; the shaded unit darkens (184 to 97; its colour kept off white so the sunlit one is not clipped), the sunlit one is unchanged;
  after a terrain edit levels the first tower its shadow is gone (0 points differ from no shadows)
  and the other's remains. Making the shader's lookup return 1 fails it, as does dropping the
  edit's shadow regions in `TerrainRenderer::apply`. All 17 GPU tests pass with validation;
  `--quake 60` with shadows (an edit at run time) and the generated map's mountains, 0 messages.
- Cost (`--bench all --label m7-hill-shadows` against `m7-water`): the terrain draw +3–5 % in five
  scenes (5–13 µs: two more texture reads per pixel) and +20 % in `palette` (45 to 54 µs, the
  cheapest terrain shader, flagged by `bench-diff`); 85 of 86 metrics unchanged.
- Not done: the shadow edge is a cell soft whatever the distance
  to the caster (no contact hardening); the sun is fixed (a moving sun would recompute, 51 ms);
  `TerrainApp::create` builds the textures from the load-time map, so a renderer made again after
  edits loses them (as the heights did already).

The units' shadows (`cargo test -p ae_render --lib shadow`, `cargo test -p ae_render --test gpu units_cast -- --ignored`):
- A shadow map of the units only (the hills keep their shadow heights): library image
  `shadows.map` (D32, three 1536² cascades side by side, `shadow_map_spec()`), written by library
  pass `shadows.draw` (depth only, every row of the unit stream: casters off screen or behind the
  camera still cast into the view). Depth grows toward the sun, cleared to 0, GREATER_OR_EQUAL; the
  receivers read it with a comparison sampler (linear: 2x2 PCF), pushed off their surface by
  `(1.5 n + sun)` texels, and take `min(hills, units)`.
- Cascades (`src/shadow.rs`): slices at 0.95, 1.55 and 2.8 times the camera distance, each a
  sphere computed from the camera's intrinsics (not its corners: the radius moved with float noise
  as the camera panned, and the map shimmered), its centre snapped to whole texels in light space;
  casters reach 400 m toward the sun. Receivers take the first cascade that holds them; the last
  fades out at its edge. Unit tests: the view lands in the cascades; panning moves by whole texels
  and turning keeps the size.
- Graph contract: a graph that declares `shadows.map` must have every receiver (`terrain.draw`,
  `units.draw`, `water.draw`) sample it in the fragment stage and some `shadows.draw` write it
  (`library::check`, `check_shadows`); `DECLARE_SHADOWS` (set with units and shadows on) tells a
  module to declare them; graph files take `when: shadows`. A module that declares nothing keeps
  working, without unit shadows. The default and post modules and both `.graph.json` files do;
  two new goldens, the old ones unchanged. The renderer always binds an image (a 1x1 stand-in when
  off: terrain binding 15, units binding 6).
- Toggles with the hills' shadows (`--no-shadows`, H). Fog of war needs nothing: the casters are
  the observer's stream.
- GPU test `units_cast_shadows` (flat map, a unit pointing at the sun in view, one whose every
  corner is just off screen, one in the sun; a CPU ray cast over the darts splits the ground into
  deep shadow and lit; validation on): 75 of 75 and 110 of 110 deep-shadow points darken; the lit
  ground and the sunlit unit's lit faces are byte-identical; shadows made but switched off are
  byte-identical to none. Making the lookup return 1 fails it, as does drawing no casters. All 18
  GPU tests pass with validation (one at a time: in parallel they run out of memory on this 8 GB
  card with a desktop running, at HEAD too); the client with 2,000 units, 0 messages.
- Cost (`--bench all --label m7-unit-shadows-3` against the previous commit): in the three unit
  scenes the `shadows` pass is 36–43 µs and the terrain draw +17–28 µs (+9–11 %), totals
  +12–14 %; the scenes without units unchanged. The lookup's mere presence in the terrain shader
  cost 18 % even where it returned at once (`cliffs`, 377 to 448 µs: registers, not work), so it is
  a specialization constant (`UNIT_SHADOWS`) and the terrain pipeline is built without it when
  there is no map. Sampling once after choosing the cascade, or `textureLod`, changed nothing.
- Not done: the cascades are a stand-in. The intended shadow map is a virtual one
  (https://graphics-programming.org/blog/virtual-shadow-maps: one huge virtual map, pages
  allocated where the view needs them, cached while nothing moves); it will replace the cascades
  behind the same `shadows.map` / `shadows.draw` contract. No contact hardening; the water and
  units shaders keep the lookup compiled in (they exist only with units or water).

The rest of M7, in order: particles, then particles' coloured shadows, then decals (then the
stretch goal, volumetric smoke). Stop for a context compaction after each. All three are done
(below), and so is the goal of decals that look like Recoil's scars. Next is the stretch goal.

Particles (plan):
- Goal: a strong system, not a demo. It must handle tens of thousands of live particles and
  overlapping explosions over a battle, blend without visible popping, and cost nothing when
  nothing burns.
- Measured starting point. `~/particles`: 100k particles in one fire-and-smoke column, 1280x720,
  this machine.
  - Mode 1 (GPU radix sort by centre depth, instanced quads, premultiplied "over"): 24.5 ms.
  - Mode 3 (3DGS-style tile-binned compute blend, front to back with early-out): 67.9 ms.
  - Mode 2 (LBVH, exact front-to-back per pixel): 101.3 ms.
  - `~/wavelet_tr` (Haar-wavelet OIT, 16 coefficients): poor with many overlapping layers, and
    slow.
  - Under heavy overlap, exact per-pixel ordering costs 3–4x. Approximations with a fixed number
    of terms per pixel (wavelets, moments, weighted blended) break down exactly there. The cost
    is fill rate, not sorting.
- Two blend classes, separated by the effect's definition:
  - *Emissive* (fire, sparks, flashes, glows) is additive. It is order independent by
    construction, so it needs no sort.
  - *Media* (smoke, dust, steam) is premultiplied "over" and needs an order. That is where order
    independence matters.
- Media start as mode 1:
  - **Sort.** The GPU radix sort (`~/particles` `radix_*.comp`) orders particles by centre depth.
    The key breaks ties by particle index, so equal depths never swap between frames.
  - **Soft edges.** Each quad fades over a per-particle thickness against the scene depth. This
    hides the cut where a quad meets the ground or a unit.
  - **Fill rate.** Draw into a reduced-resolution target (half, then measured) and upsample it
    over the scene, with a depth-aware filter on a min/max-downsampled scene depth.
- Candidates for media, each measured against an exact per-pixel reference (mode 2 style, tests
  only) for error and cost before the design is fixed:
  - moment-based OIT (4 power moments);
  - mode 3 at reduced resolution;
  - a froxel volume for large smoke (Hillaire, Frostbite 2015). It is order independent,
    integrates with the distance fog, and can give the sun's transmittance through smoke.
  - Keep whichever wins on both.
- **Simulation.** On the GPU: a compute pass, a ring buffer, and emitters uploaded each frame.
  - Emitters come from the observer's view stream (shots, hits, deaths, burning units), so fog
    of war hides them.
  - Visual only: not deterministic, not in the digest.
  - Lighting: the sun times the hill and unit shadows, looked up once per particle at its centre;
    sky light; fog of war dims particles as it dims units.
- **Library contract**, like the units':
  - passes `particles.sim` (compute) and `particles.draw` (graphics, depth read);
  - library buffers `particles.*`;
  - `DECLARE_PARTICLES`, and `when: particles` in graph files;
  - new goldens, both modules, and both graph files.
- **Bench.** A new `--bench` scene with a battle's worth of explosions. The existing scenes must be
  unchanged: no particles means no pass.
- **GPU tests** (validation on):
  - Shuffling the emissive particles' submission order gives a byte-identical image.
  - A blue smoke particle in front of a red one shows blue, whatever the order they were emitted
    in.
  - The soft fade leaves no hard line on the ground.
  - Particles in hidden cells are not drawn.

Particles, first step (`cargo test -p ae_render --test gpu particles -- --ignored`, `cargo test -p ae-client vanish`):
- `ae_render::particles`: a GPU pool, a ring of up to 65,536 slots (the sort key's slot bits).
  - Bursts (`Burst`: position, effect, count, scale, seed; `ground` puts it above the terrain or
    the water) come through a `ParticleFeed`. Effects are data (`EffectDef`: colour and size over
    the life, speeds, `up`, spread, gravity, drag, emissive, fade-in); `default_effects` has flash,
    fire, sparks, smoke and dust, and `explosion` combines four of them.
- Passes:
  - **`particles.sim`** (compute) records its own barriers between five steps: spawn (it also
    resets the count), simulate, cull and key, then a 4-pass 8-bit LSD radix sort.
    - The radix sort is ported from `~/particles`: keys only, and the count is read from the
      indirect buffer.
  - **`particles.draw`** (graphics) is one indirect instanced draw of camera-facing quads.
- **One sorted list, one blend.**
  - All particles are sorted back to front by centre and drawn premultiplied. Emissive particles
    add light and cover what is behind them by their effect's `cover` (0: alpha 0, light only;
    fire 0.5 and flash 0.3 since 2026-11-22), and fire behind smoke is dimmed by it.
  - The key is `(far-to-near log depth, 16 bits) << 16 | slot`. Unique keys make the order
    independent of the order the simulation's invocations appended them in: the same bursts give
    the same frame. Particles in one depth bucket fall back to slot order, which follows the order
    of emission.
  - This is the plan's "media sorted by centre" applied to everything; the separate emissive
    class was dropped as unnecessary.
- **Soft edges, and no depth attachment.**
  - The draw samples the depth buffer (`sampled:fragment`, a new `DepthUse::Sampled`).
  - It treats each particle as a sphere of its size, fading where the sphere's front passes behind
    the scene; this is also its depth test.
  - The depth buffer is now declared with sampled usage in every graph (native, both modules,
    both graph files). The existing goldens and bench scenes are unchanged.
- **Look.** A 128² puff texture generated at start (mip 0; the GPU makes the mips): a radial
  falloff broken up by four octaves of value noise.
  - Each particle gets a random rotation and brightness.
  - Smoke and dust are lit by the sun (past the hills) and the sky, and fogged. Emissive
    particles fade in the fog.
- **Contract.**
  - Library resources `particles.state`, `particles.keys`, `particles.indirect`.
  - `DECLARE_PARTICLES` (`DeclareEnv::particles`); graph files take `when: particles` /
    `no_particles` (`SCENE_FLAGS` doubled to 24).
  - One new golden. The module test now also runs with particles.
- **Client.**
  - Particles are on by default (`--no-particles`).
  - On the sim thread, a unit whose entity is gone from the capture explodes where it stood, if
    the observer's line of sight of the tick before covered that cell. A unit dying in the fog
    leaves nothing, and its own sight dying with it does not hide it.
  - X sets off an explosion at the camera target; `--explode N` sets off N before a capture.
  - The skirmish game shows them. No other events reach the client yet: no shots, no impacts.
- **GPU test `particles_sort_blend_and_soften`** (validation on):
  - A blue puff in front of a red one shows blue, and red when swapped. The frame is
    byte-identical whichever was emitted first (their depths differ).
  - A puff under the ground draws nothing, and nor do dead particles or an empty pool (both
    byte-identical to no particle renderer).
  - A puff cut by the ground changes by at most 6.1 between neighbouring pixels, against a
    strongest contribution of 70.7.
  - An explosion of the default effects changes the frame, and is byte-identical when rendered
    again: about 90 particles at clustered depths, where the slot bits decide.
  - Skipping the sort fails it, and so does a hard depth test instead of the fade.
  - Unit test: deaths only where seen.
- **Cost.** New bench scene `battle`: the army view, closer, with 2 explosions a frame, about 40k
  live particles.
  - `particles sim` 58 µs, `particles` (draw) 173 µs. The other six scenes are unchanged against
    `m7-unit-shadows-3` (89 of 109 metrics compared, 0 regressed).
  - An idle renderer (the default client before anything dies) costs the empty draw pass,
    2.4–3 µs: the depth buffer's move to sampled and the target's load and store. The sim pass
    records nothing (`m7-particles-idle`: army, overview, orbit, cliffs; totals within noise).
  - The sort first cost 130 µs: the port's 32 blocks per workgroup suit millions of keys and gave
    a 64k pool only 8 workgroups. With 4 blocks it takes about 42 µs; 1 and 2 blocks were slower,
    because the scatter's prefix walks every workgroup.
- **Not done yet:**
  - Order independence: measured below ("order independence measured"); volumetric smoke and
    dust is the stretch goal at the end of M7.
  - Particles are not shaded by the units' shadow map (they cast coloured shadows since; see
    "Particles' coloured shadows").
  - Fog of war does not dim them (their emitters are only where the observer sees).
  - Effects are not in the content catalogue.
  - No continuous emitters (burning wrecks, dust behind moving units).

Particles, second step: half resolution (same tests, plus `bench battle`, `--particles-full`):
- **The `particles` pass draws at half resolution by default** (`ParticlesSetup::downscale` 2; 1
  keeps the full-resolution draw straight into the scene).
- **Inside the pass, outside the graph.** The graph opens the pass's rendering scope on the scene
  colour before the renderer records. The renderer:
  - ends that scope;
  - reduces the scene depth to the farthest of each 2x2 block (R32F; a fragment pass, so the
    graph's barrier for fragment-stage sampling covers it);
  - draws the particles into its own RGBA16F target, cleared, softened against that depth (the
    same shaders: they read the half-resolution depth);
  - begins a scope on the scene colour again (load, store) and composites over it, which the
    graph then ends.
  - Each frame slot has its own two targets, made when it first draws and remade on resize, with
    its own barriers. The pass's contract, the modules, the graph files and the goldens are
    unchanged.
- **Depth-aware composite.** Per pixel, the four nearest half-resolution texels:
  - bilinear when all four were softened against depths within 3 % of the pixel's view depth;
  - otherwise the texel whose depth is nearest, so smoke behind a silhouette stays off it.
  - Pixels with no particle are discarded, so untouched pixels stay byte-identical.
- **Tests.** The particle GPU test runs all its checks at both resolutions; the thresholds hold
  unchanged (half: blue/red still dominant, ground cut 5.6 of 70.7). New: a puff behind a
  plateau's rim. The plateau is untouched at full resolution, and at half resolution 0 of its
  pixels change; a plain bilinear upsample changes 55 of them, by up to 65 in luma.
  - The other direction: none of the 837 pixels the puff shows on above the rim loses more than
    half of it at half resolution. This only guards against a gross halo. No variant broke it:
    the nearest instead of the farthest depth per block gives the same image here, because the
    nearest-depth texel covers both.
- **Cost** (`bench battle`, about 40k live particles, 1280x720): the `particles` pass 85 µs at
  half resolution against 171 µs at full (`m7-particles-half`, `m7-particles-full`); the sim pass
  is unchanged at 58 µs. Idle should be unchanged (not re-measured): by the code, an inactive slot
  neither makes targets nor records anything inside either pass.
- Validation clean: the GPU tests, the bench, and captures with explosions natively, with the
  post module and with both graph files. Resizes: `--exercise` now also sets off explosions every
  second; 12 s windowed, 11 swapchain recreations with particles alive, 0 messages.

Particles, order independence measured (`cargo test -p ae_render --test gpu particles_order -- --ignored --nocapture`):
- **Three blends**, all at half resolution (`ParticleBlend`, `--particle-blend sorted|moments`):
  - *Sorted*: the centre sort, as before.
  - *Moments*: moment-based OIT (four power moments, Peters' reconstruction). Three passes: the
    moments (R32F + RGBA32F, additive), the colour weighted by the reconstructed transmittance
    (media and emissive summed apart), and a resolve. No sort. The depth warp is the log over the
    frame's range of visible particles, which the simulation finds (a subgroup min/max, only in
    this mode).
  - *Reference* (tests only, needs `fragmentStoresAndAtomics`, now enabled when present): every
    fragment stored per pixel (64 at most; magenta past that), sorted by its sphere's front
    depth, blended. Its depth is the same front depth the soft fade uses: sorting by the quads'
    own depth would equal the centre sort, since the quads face the camera.
- **A dense cluster** (48 smoke puffs of four colours, 8–30 m, and 10 fire puffs in a 40 m ball;
  11,673 pixels): error against the reference, per channel, sorted mean 1.57 (max 51), moments
  mean 1.43 (max 32). The centre sort is already close to exact order.
- **Two puffs crossing in depth** (red 16 m, blue 26 m, opacity 0.85, a metre a frame): the
  largest change between consecutive frames, per channel:
  - sorted 116 (208 pixel-frames over 40), reference 116 (179), moments 115 (372).
  - With the warp range pinned to constants, moments give 112 (178): their extra popping is the
    per-frame range moving, not the method. Their error against the reference is then lower
    (mean 0.41, max 34; sorted 1.14, max 116).
  - Luma first hid the swap: red and blue have similar luma, so the jump measured 14.
- **Conclusion.** The popping comes from blending particles as flat layers, not from the order:
  the exact per-pixel order pops as much as the sort. No layer method (moments, tile-binned,
  k-buffers) removes it.
  - What does is treating smoke as a volume: overlapping particles mixed by how much of their
    thickness overlaps, which changes continuously as they pass through each other.
- **Cost** (`bench battle`): moments 17 µs sim (no sort), 552 µs draw, against sorted 59 + 86 µs
  (`m7-oit-moments`, `m7-oit-sorted`). The sorted path is unchanged.
- **Kept:** the sort for everything. Moments and the reference stay as comparison modes.
- **Next:** volumetric smoke and dust, moved to a stretch goal at the end of M7 ("M7 stretch
  goal", after decals).

Particles' coloured shadows (plan):
- **Recoil's method.** It is WickedEngine's "easy transparent shadow maps";
  `ProjectileDrawer::DrawShadowTransparent` and `ProjFXFragShadowProg.glsl` implement it.
  - The shadow map gets a colour target, cleared to white.
  - After the opaque casters, the particles flagged `castShadow` are drawn depth-tested against the
    opaque depth, without writing it.
  - They blend multiplicatively: `dst *= 1 - a + rgb*a`.
  - Receivers multiply the sun by the depth test times that colour.
- **Here:**
  - library image `shadows.color` (RGBA16F, laid out like `shadows.map`);
  - written by a library pass `shadows.particles` after `shadows.draw`;
  - only for effects flagged to cast (smoke, dust; not sparks).
- **Recoil's colour has no depth.** Receivers above the smoke, nearer the sun, are tinted too, for
  example a unit flying over a smoke column.
  - Here alpha keeps the depth of the particle nearest the sun, with blend op MAX for alpha and
    multiply for colour.
  - A receiver is tinted only if it lies farther from the sun than that particle.
  - A receiver between two smoke layers is tinted fully. That is accepted.
- **Cost.** The colour read goes inside the lookup that `UNIT_SHADOWS` already gates. Check it
  with `bench-diff` on the terrain pass: the lookup's mere presence once cost that pass 18 %.
- **When the map exists.** Today `DECLARE_SHADOWS` comes only with units. With particles, the map
  and the colour target exist when shadows are on and there are units *or* particles.
  `shadows.draw` still needs units. `receives()` and `check_shadows` cover `shadows.color` too.
- **Test:**
  - A smoke column between the sun and the ground tints the ground in its shadow by the smoke's
    colour.
  - A unit above the smoke is not tinted.
  - Sparks cast nothing.
  - Shadows switched off are byte-identical to none.

Particles' coloured shadows (`cargo test -p ae_render --test gpu particles_cast -- --ignored --nocapture`):
- **Stored as optical depth, not a multiplied colour.** Recoil multiplies a target cleared to
  white by `1 - a + rgb a`. Here each caster adds `-ln(1 - a (1 - rgb))` per channel (blend
  ONE/ONE) into a target cleared to 0, and receivers take `exp(-sum)`: the same product, order
  independent, and the graph clears to 0 (`clear_color` is per pass; this one returns 0).
  - Alpha keeps, by blend op MAX (new `Blend::AdditiveMaxAlpha`), the depth toward the sun of the
    caster's sphere surface facing the sun **over that texel** (centre + `sqrt(1 - r²)` radii), not
    one value per particle. A receiver is tinted only beyond it, over a 2 m fade.
  - The plan's single "depth of the particle nearest the sun" failed the test: ground just up-sun
    of a low puff lies within its disc as the sun sees it and below its top, though no sun ray from
    it crosses the puff, and was tinted.
  - No depth test against `shadows.map`: receivers already multiply by the opaque test, and the
    alpha depth handles the order.
- **Contract.**
  - Library image `shadows.color` (`particle_shadow_spec`: RGBA16F, the cascades side by side at a
    quarter of `shadows.map`'s resolution, 1152x384).
  - Library pass `shadows.particles`: `color:clear`; it reads `particles.state` and `particles.keys`
    in the vertex stage and takes `particles.indirect` as an indirect buffer.
  - A graph that declares `shadows.color` also declares `shadows.map` (its cascades), has a
    `shadows.particles` pass write it, and every receiver samples it (`check_shadows`, `check`).
  - No new declare flag: modules declare it with `shadows` and `particles`; graph files take
    `when: particle_shadows`. Both modules, both graph files, the SDK and the ABI do.
  - The particles golden changes: the sim now runs before the shadow pass (it is the only writer
    of the state the pass reads, so the bake orders it first). The other goldens are unchanged.
- **Casters.** Every live particle that is not emissive, in view or not (off-screen smoke shades
  the view). `EffectDef::emissive` decides it; there is no separate cast flag.
  - The simulation lists their slots after the visible keys (the keys buffer is now twice the
    capacity). The second draw command in `particles.indirect` (32 bytes in, a 4-vertex strip per
    instance) draws them into each cascade.
  - Drawing every pool slot instead cost 148 µs in `battle`, nearly all vertex work.
  - The cascades reach the particles' uniforms through `ParticleFrame::unit_shadows`.
- **Receivers.**
  - `unitShadowAt` also returns the tint (terrain binding 16, units binding 7, water through the
    terrain's set). It reads inside the `UNIT_SHADOWS`-gated cascade loop, only while
    `axes[0].w` is set (`Cascades::tinted`: the graph draws the colour this frame).
  - The colour is clamped half a texel inside its cascade, since the depth map's 1.5-texel margin
    is under one colour texel.
  - Since 2026-12-06 (`shadowTint` in `unit_shadows.glsl`; the blocks of TODO's "Seen in
    `ae-client --battle2`"): rgb is filtered bilinearly as before, but alpha is gathered over the
    same four texels (the footprint kept inside the level's tile), each depth compared with the
    receiver's plane (`lean`) carried to that texel's centre, and the receiver is tinted when a
    caster lies above the plane at any of them. Alpha is stored less 0.5
    (`SHADOW_COLOR_DEPTH_MID`, `shadow_pages.glsl`) in a target cleared to -1: at the focus
    half floats step by about 0.13 m there, against 2.1 m (683 m view) to 8.1 m (4000 m) for the
    raw depth near 0.5.
- **Casters under a texel** (since 2026-12-06, `particles_shadow.vert`): a puff narrower than a
  colour texel is splatted, its mean optical depth (the puff texture's profile at 8 rings) times
  its area spread over a tent one texel wide each way on the texel grid, which the receivers'
  bilinear filter turns back into the same tent. The tent's weights at the texels' centres sum to
  one wherever the puff lies, so it leaves the same total darkening at any position against the
  grid; from half a texel's radius to a whole one the puff's own shape takes over. Its sunward
  surface keeps its true radius. The quad is laid along the grid (the puff's random turn moved
  into the texture lookup), at least a texel each way.
  - The target (3.5 MB) exists whenever the units' map does, with or without particles; a 1x1
    stand-in otherwise.
- **Test** `particles_cast_coloured_shadows` (flat map, one unit, still effects, validation on):
  - Orange smoke 25 m up tints the 301 ground points deep in its shadow: red 1.00, green 0.86, blue
    0.77 of the unlit-by-smoke frame (sRGB bytes; the sky's light is not tinted).
  - The ground clear of the shadow is byte-identical (91,040 points).
  - The same puff off screen (no point within 1.6 radii in view) tints its 302 points in view.
  - The same puff emissive casts nothing.
  - A puff buried just under the unit (829 ground points within its disc as the sun sees it)
    leaves the frame byte-identical to no particles.
  - Shadows switched off are byte-identical to no shadows.
  - Each check fails when broken: no tint; no depth test; one depth per particle (the plan's);
    emissive particles casting; casters taken from the camera's list (0 of 302).
  - All 21 GPU tests pass with validation. So do the client captures with explosions (native,
    the post module, both graph files), the bench, and 12 s of `--exercise` (11 swapchain
    recreations): 0 messages.
- **Cost** (`--bench all --label m7-particle-shadows` against `m7-particles`; `bench-diff`: 0
  regressed):
  - `battle` (about 40k live particles): the new pass is 40 µs.
    - It was 80 µs at half resolution: the pass is bound by rasterising big smoke quads (56 µs
      with every fragment discarded). Strips instead of 6-vertex lists saved about 10 µs at
      quarter resolution and nothing at half.
  - Idle (particles on, nothing burning): 3 µs, the clear.
  - The terrain pass, within `bench-diff`'s tolerance but consistently, +0.7 to +3.5 % (2–6 µs) in
    the four scenes with unit shadows (army, orbit, overview; battle, where it samples). Scenes
    without unit shadows are unchanged.
- **Not done:**
  - Without units there is no shadow map, so smoke casts nothing (the plan wanted the map with
    units *or* particles). The client always has units.
  - Particles do not receive shadows (neither the units' nor each other's).
  - The cascades snap to whole texels of the depth map, a quarter of a colour texel, so as the
    camera pans the smoke's shadow is rasterised at another sub-texel offset (a slight shimmer;
    the smoke moves anyway).
  - A unit under smoke is tinted by the same lookup but not tested; the water's glints are tinted
    too, also untested.

Decals (plan):
- **Recoil projects decals through boxes** (`rts/Rendering/Env/Decals/GroundDecalHandler.cpp`,
  `GroundDecalsFragProg.glsl`). A volume per decal reads the scene depth and reconstructs the
  position. Its vertical extent has to be guessed:
  - too small, and the decal is cut on slopes;
  - too large, and it paints whatever else is in the box: units, or the far side of a cliff.
- **Here the receivers are known.** The terrain applies decals in its own shader (forward decals),
  so there is no volume.
  - The heightfield has one surface per xz, so a decal is a footprint: centre, half-size,
    rotation, a layer in a decal atlas, a fade, and a start time.
  - Units never apply decals, so they are never painted.
- **Binning.** A world-space 2D grid (cells of tens of metres) lists the decals touching each cell.
  It is updated when decals change; the terrain fragment loops over its cell's list.
  - A specialization constant compiles all of it out when there are no decals.
  - Check it with `bench-diff` on the terrain pass.
- **Corners and cliffs.** A top-down projection stretches a decal down a cliff face. Instead:
  - Project the decal three ways around its centre, as triplanar texturing does, weighted by
    the surface normal with constant-overlap weights (see `docs/antitiling.md`).
  - The side projections take v from the height relative to the decal's centre, so a decal across
    a cliff's edge or into its foot wraps onto both faces.
  - The footprint's mask fades with 3D distance.
- **Spawn.** Sim events (explosions leave scorch marks; deaths; building footprints) come through
  the observer's stream.
  - A fixed capacity: the oldest is evicted first.
  - A decal seen once stays as last seen under fog, like the explored terrain.
- **GPU test** (a step heightmap: a plateau with a cliff; one decal across the top edge, the convex
  corner, and one at the foot, the concave corner):
  - both faces of each corner are painted;
  - the texel stretch on the cliff face stays within 1.5x of the flat ground's;
  - the ground outside the footprints is byte-identical;
  - a unit standing in a footprint is not painted;
  - no decals is byte-identical to before.

Decals (`cargo test -p ae_render --test gpu decals -- --ignored --nocapture`, `cargo test -p ae_render --lib decal`):
- **Inside the terrain's draw** (`ae_render::decals`, `terrain_decals.glsl`): no pass, no library
  resource, no graph change; the goldens, the modules and the graph files are unchanged. Units and
  the water are never painted.
  - A decal (`Decal`: centre x, z, half-sizes, rotation, atlas layer, opacity, fade-in, life,
    fade-out) is placed through a `DecalFeed`; the app stamps its start time. `TerrainApp::with_decals` keeps a ring of
    `DecalsSetup::capacity` (the oldest goes first) across renderer re-creation.
  - The centre's height is read from the height texture on the GPU, so a decal follows terrain edits.
  - Atlas: two texture arrays (`DecalAtlas`: mip 0 of each layer as the GPU takes it, sRGB colour
    with straight alpha and the packed surface; the GPU makes the mips, the colour's weighted by
    alpha); `default_atlas(size)` generates a scorch mark and a crater. Each layer also carries its
    `LayerMaterial` (metallic; roughness comes from the layer's surface texture; M12 step 3),
    blended into the ground by the decal's coverage.
  - Specialization constant 1 (`DECALS`): the terrain pipeline with decals is built only with
    `with_decals`. Each frame it is used only while some decal's box (its square in plan, the map's
    height range) meets the view frustum. Decals never expire, so without this gate the first death
    would turn it on for good, at about 5 % of the terrain pass. With none in view, the frame is the
    one without decals (byte-identical, the same pipeline).
- **Binning: a spatial hash, not a grid over the map.** The world's 32 m cells hash into
  `buckets(capacity)` (four per decal, a power of two); each bucket lists its decals oldest first,
  so newer decals cover older ones. Another cell's decal in the same bucket fails the footprint
  test before anything else is read. A decal's bounding radius is clamped to 32 m (at most 3x3
  cells), so the buffers have a fixed size. The encode is a counting sort into buffers kept
  between frames.
  - The planned grid over the map was 320x320 cells on the 10 km map: in `battle`, which places
    two decals a frame, rebuilding it cost the CPU frame 1.7 ms (one `Vec` per cell), 73 µs as a
    counting sort with the hash. With each decal's words and buckets computed at placement, it is
    12 µs for 1024 decals.
- **Projection: unfolded over the ground** (replaced the first version's three projections, below).
  A point's offset from the centre is the plan ray from the centre to it, read every `stride`
  (one heightmap cell, or an eighth of the larger half-size if that is longer, so at most 12
  steps). Each segment is flattened along the ground's slope, isometrically: `d' = d + dh G /
  (1 + sqrt(1 + |G|^2))`, with `dh` the segment's own rise and `G` the slope at its start, middle
  and end averaged by steepness, so that across a fold the face's slope is used. The sum, turned
  into the decal's frame, is the uv. Each point's height and slope come from one gather of its
  heightmap cell.
  - Continuous in the point (a new step starts where the last segment has become that step), exact
    over a planar slope and over a fold at any angle (a cliff's edge or foot), and the plan offset
    on flat ground. There is one image, nothing to blend, so no seams.
  - Over a ridge or a valley within one segment, the rise and the steepest slope can disagree
    along the ray. The gain along the ray is held at 0 or more, so no point unfolds nearer the
    centre than it is in plan.
  - Not exact across a crease between two sloped facets. On the scripted map with seed 8, eight-pixel
    differences of the unfolded coordinate against the levelled tangent plane put the rate down
    the facet below a crease at roughly 0.85 to 0.9 of the ideal, about 1 on the plateau above it.
    Measured through lighting and the tonemap, so approximate.
  - The extent is the square in unfolded metres, faded over its last 15 %. Unfolding never
    shortens the distance from the centre, but on a slope across the decal's axes it can bring a
    point past the plan square's corner back inside. So the early-out is the bounding circle in
    plan, which is also what the binning lists.
  - Gradients and the normal map's frame come from the tangent plane at the point, levelled by the
    smallest rotation that takes the heightmap's normal to up.
  - Every atlas sample uses explicit gradients (the loop is non-uniform control flow).
- **Why not three projections.** The first version projected three ways around the centre (from
  above, and along the decal's x and z with `-sign(n) dy` in place of the hidden coordinate),
  blended by the heightmap's normal. The side projections agree with the top one only where the
  edge passes through the centre, and every decal in the first test was centred on an edge. On
  real ground a scar on a slope's edge was cut along a line (sharp blend) or smeared down the
  slope (soft blend). Two other attempts failed:
  - Unfolding u along the decal's rows and v along its columns: a fold diagonal to the axes adds
    its drop to both, so the map folds over itself (fingers down the slope), and T and B collapse
    on a shared drop (NaN normals).
  - A radial scale (uv = plan offset times arc length over plan length): it stretches a face
    beside the centre along the edge instead of unfolding across it.
- **GPU test** `decals_wrap_over_cliffs`. A step map with 2 m cells along x: a 30 m plateau ends
  in a 20 m cliff facing +x down to ground at 10 m, with a 6 m step up to 36 m behind it. The atlas
  has eight black and white stripes across the decal's x. Four decals of half-size 12 m: E on the
  cliff's top edge, F at its foot, L on the low step's edge (all three centred on corner samples),
  and G 4.5 m back from the top edge. That is a stripe and a half, so projections around the
  centre would put G's face stripes in opposite phase. A separate frame has only R, like G but
  turned by 0.6 rad, so the cliff crosses its axes diagonally.
  - R's expected coordinate: the ground unfolded in world (x by its length along the ground from
    R's centre), then turned into R's frame.
  - Sampled along x and then onto the face, by the unfolded coordinate, the stripes match the
    atlas everywhere at full opacity. Samples within 0.5 m of a stripe boundary, near the unit and
    in the plateau's last 2.5 m (where the heightmap normal already leans) are left out. Counts:
    - E: plateau 153 of 153, face 189 of 189.
    - F: ground 150 of 150, face 192 of 192.
    - G: plateau 180 of 180, face 150 of 150.
    - R: plateau 793 of 793, face 440 of 440.
  - The test checks phase, not only stripe count, so it also catches stretching: a face at 1.5x
    the flat ground's texel size would put its third stripe 3 m off.
  - Ground beyond every decal's unfolded square is byte-identical (33,087 points).
  - L no longer prints again at the foot of its step. The ground there is within the first
    version's 3D extent but past the unfolded footprint (6 m down the face, then along the
    ground), and is unchanged at all 78 points; the first version painted all 78.
  - A unit standing in F's footprint is unchanged, and the ground beside it is painted.
  - Decals made but none placed are byte-identical to no decals.
  - Mutations, each caught:
    - the first version's three projections (G face 78 of 150);
    - unfolding u along rows and v along columns (R plateau 753 of 793, just under the 95 % bar;
      the test stops at the first failing segment, so R's face was not reached);
    - a segment's slope across the ray taken at its middle only (G face 130 of 150);
    - the specialization forced off (no stripes).
  - All 38 GPU tests pass, run with `--test-threads=1`.
  - Cost: `battle`'s terrain pass 420 µs before, 423 µs after (`bench-diff`: 27 of 28 metrics
    unchanged, none regressed). From 900 m the scorch marks are a few pixels each, so this hides
    the cost.
  - The close measure is the bench scene `scorched` (no units, 120 m away, 2 explosions a frame
    over 100 m, so overlapping marks fill most of the view). Its terrain pass is about 2.55 ms and
    varies ±33 % within a run as marks pile up, so the unfold's own cost was measured by running it
    8 times per decal and dividing the extra time by 7:
    - slopes by forward differences (three bilinear taps a point, 9 + 6n a fragment): ~150 µs;
    - each point's height and slope from one `textureGather` of its cell (`groundAt`, 3 + 2n):
      ~93 µs. Kept.
    - Skipping the middle sample where the ends' slopes already predict a segment's rise: no faster
      (~100 µs); this map is rarely that planar, and the branch costs. Not kept.
  - `groundAt`'s slope is the bilinear surface's exact gradient, which steps at cell edges where the
    forward differences ramped over a quarter cell. On seeds 6 and 8 of the scripted map, 0.01 to
    0.02 % of pixels changed by more than 2 %, all in the cracks below the crease, with no seam.
- **Where it departs from the plan:**
  - The plan projected each decal three ways around its centre. It is unfolded over the ground
    instead (Projection, above), and its extent is the unfolded square, not a 3D distance.
  - The plan had a decal seen once stay as last seen under the fog. Decals now have a time to live
    (below), and they end under the fog too.
- **Client:** every explosion (deaths the observer sees, X, `--explode`) leaves a scorch mark of
  3.5 x scale metres through `sim::Effects`, which carries both feeds. Capacity is 1024;
  `--no-decals` turns them off.
- **Time to live** (added after the first commit):
  - `Decal::life` (0: until evicted) and `Decal::fade_out`; the shader fades the opacity over the
    last `fade_out` seconds, and the app drops a decal once its life ends (`DecalSet::expire`,
    each frame). A fade-out longer than the life starts the decal partly faded.
  - Scorch marks live 60 s (`SCORCH_LIFE`) and fade over their last 20 s. Recoil's scars live
    0.5 to 60 s, scaled by the explosion's damage and the decal level setting, with alpha
    decaying over the whole life.
  - Fixed on the way: the shader's time came from `u.water.w`, which was 0 on a map without
    water, so neither the fade-in nor the fade-out ran there. It is now the time on every map;
    the water code reads it only when the map has water.
  - Tests:
    - Decals placed at time 0 to live 0.05 s draw exactly as none by the last frame (7/60 s).
    - Decals halfway through a 1 s fade-out land a median 0.55 of the way from none to full
      (1092 samples, sRGB bytes; all between 0.33 and 0.70).
    - Before the time fix they were at 1.00.
    - A unit test covers the expiry and the encoded end times.
- **Cost** (`--bench all --label m7-decals` against `m7-particle-shadows`; `bench-diff`: 109 of
  110 metrics unchanged):
  - `battle` (two explosions a frame, so about 700 scorch marks live around the view): the terrain
    pass rises from 181 to 218 µs (+20 %).
    - Compiled in with an empty loop it is 190 µs, so the loop's presence costs 5 %.
    - Reading the centre's height from the CPU instead would save 6 µs; it would no longer follow
      terrain edits, so the GPU read stays.
    - The CPU frame is 114 µs against 117.
  - The other six scenes have no decals and are unchanged. In a game, the cost applies only while
    a scorch mark is in view.
- **Validation clean** (0 messages):
  - client captures with 8 explosions: natively, with the post module, and with both graph files;
  - a close capture without particles, which shows the twelve scorch marks;
  - 12 s of `--exercise` (11 swapchain recreations).
- **Not done:**
  - Deaths are the only events; there are no decals for impacts or building footprints.
  - Decals change the albedo only, not the normals.
  - A decal's height and normal come from the heightmap, not the LOD mesh. Where a coarse mesh
    sits off the heightmap, the decal follows the drawn surface (its world position) but blends
    its projections by the heightmap's normal.

M7 goal (after decals, before the stretch goal): decals that look like Recoil's scars.
- **Textures.** Recoil's scars, `~/RecoilEngine/cont/base/bitmaps/bitmaps/scars/`:
  - `scarN.tga`, each with a `scarN_normal.tga` (the bundled set is now ten 512² scars);
  - RGBA, 8-bit alpha. In the normal maps, rg is the tangent normal x/y (z rebuilt),
    b is roughness (linear, taken as the layer's roughness), and alpha is the glow
    (heat) mask (`normVal.w`).
  - Load them into the decal atlas, replacing or joining the generated scorch and crater. The
    licence must allow it, or use them only as a reference for our own; check before shipping.
  - The atlas gains a second array, the normals with the glow mask, sampled with the same
    gradients.
- **Shading**, from Recoil's fragment shader
  (`cont/base/springcontent/shaders/GLSL/GroundDecalsFragProg.glsl`):
  - **Relit by its normal map.** A TBN built from the ground's normal and the decal's rotation
    axis (Gram–Schmidt), the decal normal `TBN * (n * 2 - 1)`, and `NdotL` with the sun times
    the ground's shadow, plus ambient.
    - Here: blend the decal's normal into the terrain's shading normal by its alpha, so the hills'
      and units' shadows, fog and vision still apply in one place.
    - In our triplanar projection each axis needs its own tangent frame, as the tileset's
      `project()` already builds.
  - **Colour mixed with the ground.** For explosions Recoil uses `2 * decal * ground` (its
    minimap diffuse), so a scar darkens whatever is under it instead of painting one colour.
    Compare that with the current replace.
  - **Glow.** Each scar has a glow and a glow life (default 2 s, decaying linearly), with an
    "overglow" flicker near full (`+0.2 * |sin(0.02 frame)|`).
    - It is weighted toward the centre (`smoothstep(0.9, 0.1, d / r)^7`), killed under shallow
      water, and coloured by black-body temperature (`BlackBody(mask * mix(1, 3700, glow))`)
      added to the lit colour.
    - Here it is emissive: add it after lighting, untouched by the sun and shadows. It should
      also not be dimmed as much by fog of war, or shown at all in cells not in sight.
    - Optionally, a glow colour map instead of the black body (Recoil's `scarGlowColorMap`).
  - **Shaping.** Explosion scars are cut by an ellipsoid (`EllipsoidRedunction`) and by
    `dot(decal up, N)^exp` (`vDotElimExp`), which removes them from steep faces. Ours wrap over
    cliffs on purpose; keep that, but compare.
- **Life.** Recoil sets life, alpha and glow from the explosion's damage and radius:
  - alpha `clamp(2 * damage / 255, 0.8, 1)`;
  - life `clamp(3 * damage, 15, 1800)` frames at 30 fps, times the decal level setting;
  - glow `clamp(2 * damage / 255, 0, 1)`.
  Scale ours from the explosion's scale the same way.
- **Cost.** A second atlas sample and a TBN per projection, on top of the 37 µs `battle` already
  pays. Check `bench-diff` on the terrain pass; the glow could be its own specialization or skipped
  once every glow has ended.
- **Test:**
  - a glowing decal brightens its centre in shadow;
  - the glow is gone after its life, and the frame then equals the same decal without glow;
  - a normal-mapped decal lit from opposite sun directions differs where its normal map tilts;
  - the existing decal test is unchanged.

Recoil's scars (results):
- **Licence.** Recoil is GPL; the scars' rights holder (this repository's owner) allowed their
  use, so they are in `assets/decals/scars` (ten scars: the old `scar2` plus nine more 512²
  scars, `scar2`–`scar10`; the client discovers every `NAME.tga` with a matching
  `NAME_normal.tga`) and the client uses them by default (`--scars DIR` for another set,
  `--scars generated` for the engine's). The generated scorch and crater gained their own
  normal maps (from generated heights) and, for the scorch, a glow mask.
- **Textures.**
  - `read_tga` reads 32-bit TGA, raw or run-length, either row order.
  - `DecalAtlas::add_layer` stores a source of the atlas's size byte for byte; any other square
    is resampled (box when shrinking by a whole factor, bilinear otherwise; colour in linear
    light). Only the atlas needs power-of-two mips. The client's atlas with scars is 512²
    (`default_atlas(512)` generates its layers at that size, the relief scaled to keep its
    slopes).
  - The normal map is already the atlas's surface layout (rg the normal's x/y, b roughness, a
    glow): `add_layer` only flips green (`255 - g`) for a green-up map. Nothing rebuilds z on
    the CPU; the shader does. The surface is a second array (binding 19, UNORM; its mips
    renormalize the normal and average roughness and the mask).
  - Handedness differs per file: the old scar1's normal map had green down the image, the old
    scar2's up (its own curl, measured where alpha > 0.3: +0.80 and -0.41, -0.81 on a 4x
    downsample). `normal_green_up` measures it and `add_layer` flips to the atlas's convention
    (green toward the decal's +z, down the rows). A unit test loads every bundled scar pair:
    after loading, its curl is positive (0.02 to 0.73 across the bundled set; a baked map can
    carry little tangential signal), as the generated layers'.
- **Mips on the GPU** (2026-11-21): every texture the engine mips is uploaded as mip 0 and its
  chain made by one compute shader (`upload::image_mipped`, `shaders/mipgen.comp`). Each level
  is a 2x2 box of the one above, clamped at an odd edge, with every layer in one dispatch. sRGB
  images are read through their sRGB view (linear) and written through a UNORM storage view
  (`MUTABLE_FORMAT | EXTENDED_USAGE`), encoding sRGB in the shader. Filters: `Average`,
  `Coverage` (rgb weighted by alpha) and `Normal` (rg a tangent normal's x/y, z rebuilt, summed
  and renormalized; b, a averaged).
  - Users: the decal atlas (Coverage) and surface (Normal), the tileset albedo (Average) and
    normals (Normal, RG8), the anti-tiling noise and the particle puff (R8), and model textures
    that arrive with level 0 alone. `ae_gltf` now stores PNG/JPEG as level 0 only. BC and Basis
    textures keep the levels they bring (a compute shader cannot write them). The terrain
    pyramid and error levels are data reductions, not filtered mips, and stay as they are.
  - The device now requires `shaderStorageImageExtendedFormats` and
    `shaderStorageImageWriteWithoutFormat`: one formatless shader writes R8, RG8 and RGBA8.
  - The tileset's per-layer mean, which the anti-tiling blend needs, is now averaged over mip 0
    on the CPU instead of read from the last mip.
  - GPU `mips_are_made_on_the_gpu` (with `upload::read_image`): coverage leaves no colour from
    a transparent texel, black and white average to sRGB 188, a normal mip is the renormalized
    sum (185, not the plain 179), and RG8 and R8 work. All 40 GPU tests pass.
- **Do the scars' normal maps show?** GPU `scar_normal_maps_relight_the_ground`: `scar1`, loaded
  as the client loads it, with Modulate blend on flat sunlit ground, against the same atlas with
  that layer's normals made flat (roughness and glow kept). Over the scar's footprint:
  - close (50 m): mean |Δluma| 4.6, and 36 % of pixels change by more than 2;
  - at gameplay distance (250 m): mean 2.4, and 32 %.

  They relight the ground, but subtly. The scars are mostly gentle (median tilt 0.15, p90 0.63),
  dark under Modulate, and rough (blue about 0.93). The same numbers before and after the GPU
  mips.
- **Record**: 16 words, adding glow, glow end, 1 / glow life and the blend.
- **Shading** (`terrain_decals.glsl`; `applyDecals` returns albedo, normal and glow):
  - **Relit by its normal map.** Each projection's tangents are the world gradients of its u
    and v (top: the decal's x and z; the side projections: up, signed as the unfolding, and the
    other axis), Gram–Schmidt against the heightmap normal. The decal's normal replaces the
    shading normal by its alpha (a flat map leaves the heightmap's normal: the scar covers the
    tileset's detail). It changes N·L and the sky term only; the units' shadow lookup keeps the
    ground's normal.
  - **Blend::Modulate** (the client's Recoil scars): `ground * 2^2.2 * decal`, Recoil's
    `2 * decal * ground` in gamma space with our linear albedo. The generated scorch keeps
    `Replace`, as it was drawn for it.
  - **Glow**, as Recoil's: the glow mask as a black body at `mask * mix(1, 3700, heat)`, heat
    the glow less the time since placement over the glow life (a weaker glow ends sooner), the
    overglow flicker (`0.2 |sin(0.6 t)|` near full), `smoothstep(0.9, 0.1, d)^7` of the 3D
    distance from the centre over the half-diagonal (round). The fade-in does not dim it. Its gamma-space
    colour is made linear (`^2.2`) and added after lighting: untouched by the sun and shadows,
    put out by water within a metre, and dimmed by the fog of war as the scar under it is.
  - An explosion is seen whole or not at all. Deaths explode only where the observer saw them;
    X and `--explode` now follow the same rule (`Effects::explode_if_seen`, the sight the sim
    sets each tick). Before, X went off in the fog: a scar showed with no glow, since the glow
    was hidden out of sight.
    Brightness goes as temperature^4, so a glow is near its end by half its life, as Recoil's.
  - **Not done:** the ellipsoid and `dot(up, N)^exp` shaping (ours wrap over cliffs on purpose),
    the glow colour map, the water absorption of the scar's colour.
- **Life from size.** `Decal::scar` applies Recoil's damage rules: opacity
  `clamp(2 damage / 255, 0.8, 1)`, glow `clamp(2 damage / 255, 0, 1)` falling by 1 over 2 s
  (`SCAR_GLOW_LIFE`). The client takes damage as 250 x the explosion's scale (deaths: scale
  `radius / 6`, 0.6 to 3), so every death glows fully. Life stays `SCORCH_LIFE` (60 s; Recoil's `clamp(3 damage, 15, 1800)`
  frames would be 15 s at scale 1 without its decal level setting).
- **Tests:**
  - GPU `decals_relit_modulated_and_glowing`, on a plateau whose west cliff faces the sun:
    - normals leaning +u on the cliff's top edge: the plateau 167 → 131 (leaning away from
      the sun) and the face 167 → 183 (unfolded downward, leaning up), reversed when turned by
      pi (183 and 128);
    - normals leaning +v turned by pi / 2 light as +u turned by pi (184 and 129), which checks
      the green channel's sign and the other side projection;
    - modulate: sRGB 0.5 leaves 1.000 of the ground, 0.25 leaves 0.513;
    - a glow in the hill's shadow: the centre 80 → 172 luma, orange (255, 144, 92), held to
      the centre; 170 while the decal fades in (0.4 s, read at 0.12 s); past its life,
      byte-identical to the same decal without glow.
  - `decals_wrap_over_cliffs` unchanged; unit tests for the TGA reader, resampling, the
    conventions, and the client's scar.
- **Cost** (`--bench all --label m7-scars` against `m7-decals`; 109 of 110 metrics unchanged):
  `battle`'s terrain pass 216 → 225 µs (+4 %, within its tolerance) for the second sample per
  projection, the tangent frames and the glow. The one flagged metric is `battle`'s particle
  shadows (39 → 43 µs), a pass decals do not touch. With Recoil's scars as the default
  (512² atlas, modulate) and the glow fix, `m7-scars-2`: 110 of 110 unchanged, terrain 224 µs.
- **Fixed after the first commit:** no glow showed in a game. Deaths (scale 0.6 to 0.8) made
  damage 60 to 80, so glow 0.5 to 0.65, and brightness goes as about heat^5 (3 % at the start);
  the 0.4 s fade-in dimmed it further, and by the capture (1 s) it was gone. Now deaths glow
  fully, the fade-in leaves the glow alone, the decay and spread are Recoil's. The glow is at
  its brightest for the first half second; by 1 s it is about 3 %, as in Recoil.

M7 stretch goal (after decals): volumetric smoke and dust.
- Why: the order-independence measurement showed that particles blended as flat layers pop when
  they cross (116 per channel), whatever the order; treating smoke as a volume, overlapping puffs
  mixed by how much of their thickness overlaps, changes smoothly as they pass through each other.
- First a volume version of the reference: each fragment's front and back (the back capped at the
  scene depth), split into intervals, extinction `-ln(1 - a) / length` and emission per metre
  summed. Check that it pops well below 116, so the measure is proven.
- Then measure against it: a 3D volume grid in camera space (froxels, Hillaire, Frostbite 2015)
  and a per-pixel blend that accounts for thickness.
- Sparks, fire and flashes stay sorted, since they are small and additive.
- The reference for this family of volumes (and for any global fog or light shafts) is the
  Weather Package's single-scatter march; see the TODO entry "Participating media and volumetric
  fog" for the source, the findings and where Hi-Z helps. A local smoke volume and the global
  fog should share one march and one Hi-Z chain rather than grow two mechanisms.

Volumetric smoke, first two steps (`cargo test -p ae_render --test gpu particles_order -- --ignored
--nocapture`; the order test now runs five blends):
- **Volume reference** (`ParticleBlend::Volume`, tests only, the reference's lists):
  - Each fragment stores its sphere's chord along the pixel's view depth.
  - The resolve caps every back at the scene and cuts the depth at every span's ends. In each
    interval, the spans covering it sum extinction `-ln(1 - a) / L` and light per metre
    (scattered `rgb / a` times extinction; emissive `rgb / L`), integrated exactly front to back.
  - A lone puff comes out as blended.
- **It is right, and it does not pop:**
  - Crossing: the largest change between frames is 7 (0 pixel-frames over 40), against 116 for
    the sort and for the exact layers.
  - Apart (25 m in front and behind, chords disjoint): within 0.02–0.08 of the layers (max 3), and
    the two frames differ by 116. It keeps the depth order; it is not smooth by ignoring it.
  - Cluster: 1.75 (max 31) from the layers. Emitted in reverse: identical.
  - Scored against it now: the sort 1.66 (max 22) in the cluster, 1.62 (max 70) in the crossing.
- **Slices** (`ParticleBlend::Slices`, `--particle-blend slices`), the per-pixel blend that accounts
  for thickness. Three passes at half resolution, no sort:
  - Range: each pixel's nearest front (as a reciprocal) and farthest back, max-blended (RG16F; RG32F at first).
  - Slices: four equal slices of that range (RGBA16F each, additive). Each fragment adds its
    light and optical depth to each slice, by the length of its chord inside.
  - Resolve: each slice is a homogeneous medium, front to back.
  - A lone puff is exact whatever the slicing. Overlapping puffs mix within a slice, continuously.
  - Bug found on the way: corners outside a puff's circle had chord length 0, so the light per
    metre was infinite and multiplying by an overlap of 0 gave NaN in the sums. The chord helper now
    returns a length of 1 when empty.
- **Slices, measured against the volume:**
  - Cluster: 0.57 (max 10); 0.59 with the RG16F range.
  - Crossing: pops 6 (0 over 40), 0.19 (max 7); 0.27 with the RG16F range.
  - Emitted in reverse: identical.
- **Cost** (`bench battle`, about 40k particles; `m7-vol-sorted`, `m7-vol-slices`): slices 16 µs sim
  (no sort) + 494 µs draw, against sorted 58 + 82 µs.
  - That is about the moments' cost (552 µs). Against the volume the slices are much closer than
    the moments: in the crossing 0.19 (max 7) against 1.79 (max 70), popping 6 against 115; in the
    cluster 0.57 (max 10) against 1.16 (max 29).
  - Split (each pass skipped in turn): 32 µs fixed (depth, resolve, composite), the range pass
    about 210 µs, the slices pass about 250 µs. The slices pass falls to 75 µs when its outputs are
    all zero (framebuffer compression), so it is bound by the bandwidth of four RGBA16F blends.
  - The range as RG16F halves the range pass (about 96 µs): 378 µs in all (`m7-vol-slices-rg16`).
    The global range the simulation already has would save the rest of it, but one far puff
    would stretch every pixel's slices.
- **Froxels** (`ParticleBlend::Froxels`, `--particle-blend froxels`), the grid in camera space
  (Hillaire). Columns of 4x4 half-resolution pixels, 32 slices each, spaced exponentially over the
  visible particles' depth range (the simulation's, as for the moments). Four passes, no sort:
  - Puffs: each visible particle shaded as the draw shades it (the vertex shader's shading moved
    to `particles_puff.glsl`, shared), with the columns its quad covers; this also writes the
    scatter's indirect dispatch.
  - Scatter: one workgroup per puff, over its columns. Along each column's centre ray, the puff's
    chord as a medium (the volume's model, `medium()`) adds its light and optical depth to the
    slices it crosses. Fixed-point `uint` atomics (core; no float atomics).
  - Integrate: one invocation per column, front to back, each slice a homogeneous medium.
  - Resolve: the light and transmittance at the scene's depth, trilinear (four columns, two
    boundaries).
- **Froxels, measured against the volume:**
  - Cluster: 6.4 (max 55); over 8x8 blocks (the columns' size here), 4.5. Averaging does not take
    all of it out. Part is aliasing: a puff smaller than a column is caught or missed by its
    centre ray (the fire loses its small bright puffs). Part is the resolve's bilinear spreading
    each column over its neighbours' blocks: the crossing, whose puffs are 16 and 26 m, still
    shows 3.8 over blocks.
  - Crossing: pops 10 (0 over 40), 5.6 (max 42); over blocks 3.8.
  - Apart (25 m in front and behind): the swap is 66, against the volume's 116. The order holds;
    the blur lowers the peak.
  - Stretched (a dim near puff at a third of the distance, a range of about 3 to 1, slices about
    5.5 m thick at the pair): pops 10, 3.0 from the volume; apart still 66.
  - A puff half in the ground (the volume caps it exactly): 1.4 (max 16).
  - Emitted in reverse: identical.
  - Columns of 2 pixels: cluster 2.3, crossing 2.0, but 447 µs; worse than the slices on both.
- **Froxels, cost** (`bench battle`; `m7-vol-froxels`): 17 µs sim + 181 µs draw, against sorted
  58 + 82 µs and slices 16 + 378 µs.
  - First version, gathered (each column of a bin of 8x8 columns testing every puff binned
    there): about 610 µs. The tests alone took about 290 µs; scattering by puff does only the
    columns each puff covers.
  - Columns stored per column first: the integration's accesses did not coalesce (about 210 µs
    for empty bins); slice-major, about 130.
  - 64 slices: 266 µs. Clearing and integrating the grid is most of the fixed cost, so halving the
    slices took 85 µs off. The test's numbers did not change, stretched or not: at its scale the
    screen-plane blur dominates. Not measured: the battle's range (camera 900 m away) makes
    slices of tens of metres, where nearby puffs blend as one medium, out of order.
  - Of the 181 µs: about 32 the passes every half-resolution blend has (depth, composite), 65 the
    scatter, the rest clearing (7.5 MB), the puffs and the integration.
- **Choice:** the sort stays the default.
  - Both volume methods stop the popping (slices 6, froxels 10, against 116).
  - The slices are near the volume (0.6) but cost 2.8 times the sort (394 µs against 140, sim and
    draw).
  - The froxels cost 1.4 times the sort (198 µs) but are blurred and alias small puffs (6.4 from
    the volume in the cluster, the sort 1.7).
  - Neither is worth it while the popping is a short flicker as puffs cross. If it shows in play,
    froxels for smoke and dust (sparks, fire and flashes sorted, over them) is the cheaper
    route, with work first:
    - a few rays per column, or a filter over the columns, against the aliasing;
    - the slices' thickness at the battle's range checked (a test at that scale);
    - dust on the ground checked in play: the scene's depth falls inside a slice, so a buried
      puff fades by where the ground lies in it, and that shifts as the frame's range moves.

Packets, blend mode 8, and the half/full decision (`ParticleBlend::Packets`,
`--particle-blend packets`; the M12 TODO):
- **The port.** The radix sort's front-to-back ranks are marked in a bitset per tile (a
  word-of-words summary, under an 8 MiB budget; the 65,536-slot pool fits 16-pixel tiles at
  half resolution and 32-pixel tiles at 1280x720 full). A compute pass packs each rank's puff
  (centre in the camera's axes, depth,
  1/radius, premultiplied colour, angle, mip) and marks the tiles its screen bounds cover.
  A second compute pass walks a tile in packets of 8x4 pixels (one 32-lane subgroup per
  packet): for each 32-rank word one lane classifies one candidate against the packet's ray
  rectangle, the ballot collects the hits, and all lanes shade the same hits for their own
  pixels, front to back. Every lane classifies its candidate while any pixel of the packet
  is live (one whose own pixel is saturated or off the screen still does). The blend's
  pipeline pins 32-lane, full subgroups (`subgroupSizeControl`, `computeFullSubgroups`;
  `GpuDevice::compute_subgroups_32`), with a 256-wide workgroup per tile. It writes the colour and the per-particle glow into its own RGBA16F
  targets, then composites them over the scene: the depth-aware upsample at half resolution,
  one to one at full. A puff is the draw's sphere and soft edge (`particles_frag.glsl`), with
  an explicit mip from its screen diameter (the projection's vertical scale taken from a
  projected point, not `viewProj[1][1]`, which the camera's pitch scales). The scene depth
  (full) or the half depth is made visible to the compute stage before the blend samples it.
- **Correctness.** The order test runs seven blends with Packets: in the cluster it is 0.75
  (max 26) from the exact per-pixel reference (sorted 0.74, max 26), and 0.86 from the volume
  (sorted 0.86); crossing it pops 63 with 81 pixel-frames over 40 (sorted 64 and 80,
  reference 64 and 58) and is 0.94 from the volume (sorted 0.93); emitted in reverse the
  frame changes by 1 (float rounding, as the sort). The test asserts the packets' cluster
  error within 0.05 of the sorted draw's: before the lane fix above, a saturated lane stopped
  classifying its rank for the whole packet, which measured 0.84 and popped 57. The new GPU
  test `particles_packets_both_resolutions` checks blue in front, a buried puff, an
  explosion and the per-particle glow at both resolutions (a fire in front of smoke blooms
  9.2 luma at full and 7.3 at half).
- **Cost** (`bench battle`, about 40k live particles, 1280x720; three runs each, medians;
  the machine was shared with other workflows, so the packet draw's per-run spread was
  ±100-170% while its median stayed within 1%):
  - sorted: 69 µs sim + 152 µs draw at half, 69 + 383 at full.
  - packets: 69 µs sim (the same sort) + 274 µs draw at half, 69 + 681 at full. Rerun
    after the lane, mip and subgroup fixes (three runs each, same scene, the machine again
    shared): 70 + 274 at half and 70 + 689 at full, sorted 70 + 152 and 70 + 382; the
    ratios below are unchanged.
  - Packets cost 1.8 times the sorted draw at either resolution; full resolution costs
    2.5 times half for both. The 8 MiB tile masks and the bin/pack pass are fixed; the
    blend's per-pixel depth and texture work and the four times the tiles dominate full.
  - The earlier unloaded numbers for the sorted path were 58 + 85 µs (half) and 58 + 171
    (full); the 1.8 ratio is the comparable part.
- **Decision:** half resolution. The packet blend is 2.5 times cheaper there and carries the
  per-particle glow and the depth-aware composite. The sorted draw stays the default,
  though: the packets are 1.8 times its cost at either resolution for the same order, so
  `Packets` remains a comparison blend (like the moments, slices and froxels).
  `bench-diff` of the sorted half path before and after (`m12-packets-sorted` against
  `m12-pkt-sorted-half-r1`): 0 regressions; against `m12-pkt-packets-half`:
  `pass/particles` +81% (expected, the comparison mode).
- Validation clean (synchronization validation on): 41 GPU tests; client captures of the crossing map with explosions at
  both resolutions report 0 errors and 0 warnings.

Packets, second step (2026-12-06, `4b34b06`): the Dec 5 Mode 8 work of `~/particles` (the port
above was its Nov 19 bitset walk).
- **Measured in `~/particles` first** (`--capture`, 100,000 particles in one fire-and-smoke
  column, 1280x720, RTX 3060 Ti; frame ms, medians of three runs of 600 frames, the last 60
  timed; the close-up is the default camera at 3 m instead of 7.5; a second session's first run
  was noisy and is left out):

  | | default | close-up |
  |---|---|---|
  | Mode 1, the sorted raster | 39.5 | 91.8 |
  | bitsets (the engine's walk until now) | 20.2–22.5 | 33.5–35.9 |
  | bitsets, square coverage | 17.2–17.9 | 29.7–30.3 |
  | bitsets, square coverage, adaptive checkerboard | 16.6–17.1 | 21.0 |
  | streamed lists (`--mode8`) | 17.3 | 23.4 |
  | streamed, tight and alpha bins, alpha and square coverage | 9.7 | 13.9 |
  | the same, adaptive checkerboard | 9.0 | 10.8 |
  | the same, plain checkerboard | 7.7 | 10.4 |

  In this dense column every tile-binned walk beats the raster (2 to 4 times): the raster pays
  every layer of overdraw, the walk stops each pixel once it is opaque. The engine's 1.8 times
  (above) is the opposite case, scattered particles in `bench battle`, where the bins' fixed
  cost dominates. The alpha options trim the KTX sprites' transparent margins, which the
  engine's round puff hardly has; tight bins matter once quads rotate.
- **Ported:**
  - Streamed tile lists: each tile counts the ranks under its share of the bin's summary
    words, places them with a prefix sum over the workgroup (`subgroupInclusiveAdd`; the
    32-lane device check now requires subgroup arithmetic) and streams them front to back
    through shared memory, 2,048 at a time; every packet walks the dense list in batches of
    32, and the tile stops once none of its pixels is live.
  - One coverage vote: a candidate's disc against the packet's ray rectangle, then each lane's
    pixel against the disc (no second ballot). The disc bounds a round puff at any rotation of
    its quad.
  - The adaptive checkerboard (`particles_packets_checker.comp`, full resolution only, on by
    default; `particles.checkerboard=0`, `ae-client --no-particle-checkerboard`): 8x8 packets,
    each lane shades one pixel of a horizontal pair and rebuilds the other from its four
    shaded neighbours, weighted by how much each axis's pair differs. The skipped pixel is
    traced where the neighbours differ by more than 0.1 (exposed radiance mapped by
    `x / (1 + x)`, or cover), where the scene depth steps by more than 3% under particles, or
    where a puff at most about 4 pixels across covers it: such a puff can lie between the
    shaded pixels, so its neighbours never see it.
- **Tests:** the order test's packets numbers and `particles_packets_both_resolutions` are
  unchanged. The new `particles_packets_checkerboard`: an explosion within mean 0.002 (max 16)
  of every pixel shaded; a 1.5-pixel spark centred on a shaded and on a skipped pixel identical
  to every pixel shaded; 2,101 ranks in one bin, past the first chunk (the test fails when the
  walk stops after it), within mean 0.001 (max 11).
- Not yet measured in the engine (TODO).

The comparison blends removed (2026-12-06, `3e9d510`): the moments, slices, froxels, reference
and volume blends, with their 16 shaders, the sim's visible depth range they read, the half
targets' extra images and buffers, and the GPU test `particles_order_independence`, whose ground
truths were the reference and the volume. The particles blend sorted (the default) or as
packets. The M7 notes above keep their measurements; the code is in `3e9d510`'s parent.

Packets, the default (2026-12-06, `542be3d`). `ae-client --bench battle,scorched` at 1280x720,
RTX 3060 Ti, each configuration three times interleaved; medians, µs (the runs agreed within
about 2%, except sorted half in `scorched`: 3.8 and twice 5.0 ms of draw). `live-fox` has no
particle passes and is left out.

| | battle draw | battle GPU total | scorched draw | scorched GPU total |
|---|---|---|---|---|
| sorted, half | 129 | 1,933 | 4,743 | 8,583 |
| sorted, full | 391 | 2,158 | 16,926 | 20,879 |
| packets, half | 168 | 1,972 | 659 | 4,684 |
| packets, full, checkerboard | 461 | 2,254 | 1,335 | 5,317 |
| packets, full, every pixel | 324 | 2,122 | 1,681 | 5,613 |

(Draw: `particles` for sorted, `particles packets` for the packets; the sim's 81 µs in `battle`
and 189 in `scorched` is the same in all five.)
- Close and dense (`scorched`, 120 m), the sorted draw pays every layer of overdraw: 4.7 ms at
  half resolution, 16.9 at full. The packets stop each pixel once it is opaque: 0.66 and 1.3.
- Far and scattered (`battle`, 900 m), the sorted half draw stays the cheapest; the packets at
  full resolution cost 0.19 ms more GPU time without the checkerboard, 0.32 with it (TODO).
- **Decision:** the packets at full resolution are the default (crisp particles, the worst
  case from 8.6 to 5.3 ms). `particles.blend` defaults to `packets` and `particles.full` to 1;
  `ae-client --particles-half` and `--particle-blend sorted` choose otherwise. The engine sets
  `DECLARE_SUBGROUP_32` when the device pins 32-lane subgroups; without it the module draws
  sorted whatever was asked.

### M0 risk spikes

| Risk | Experiment | Fallback |
|---|---|---|
| N wasmtime instances over one `SharedMemory` (stack/TLS, data segments) | 8 stores, one memory, disjoint column ranges; correctness + ns/call | one instance with wasi-threads inside the guest |
| Per-chunk call overhead | same spike at 64/256/1024/4096 rows | several chunks per call via descriptor array |
| Flecs determinism + cost of large deferred merges; id-array patch | 50k entities, 5k sorted structural commands/tick, digest + merge time | enable-bits by default; earlier custom ECS behind the seam |
| f32 host-service determinism across platforms | pathsim golden-hash tests on Windows + aarch64 | fixed-point bodies |
| Several sim modules over one memory | two independently built modules with separate heap/data regions sharing columns | copy-in/copy-out column windows for secondary modules |
| Render ABI expressiveness | re-express `ecs_sim/src/render/demo.rs` graph through the descriptor | larger engine pass libraries, smaller module surface |

## Verification (end to end)

- Every milestone: new subsystems ship with micro + subsystem benches; `ae-tool bench-diff` against the previous milestone shows no unexplained regression.
- Every milestone: `cargo test --workspace`; determinism suite (digest equality across worker counts, debug/release, save→load→continue).
- From M1: `ae-headless` digest runs in CI on Linux x86-64, Windows x86-64, Linux aarch64.
- From M3: GPU tests with Vulkan validation + sync validation, zero messages; golden frame graph `.dot` output.
- From M5: `ae-headless --replay x.aerep --verify` on all CI platforms.

## Planned milestones M11–M16 (M11, M12, M13, M14, M15, M16 done)

Numbers are labels, not an order (M8–M10 keep theirs). Order by priority: M11 first (M12 needs
it), M12 medium, M13 lower and after M12. Whether they come before or after M8–M10 is open.
M14 (unit scripts) needs M11; its order against M12/M13 is open. M15 (bindless resources) is
independent of the others and can come after M3. M16 (the RedAlert-graphics port) is a survey
with water as its fixed scope; its parts can land one at a time after M7.

The plan so far had only one line on models (Renderer: "glTF converted offline; piece animation =
sim WASM writing `PieceTransform` columns"). No loader, format or skinning was planned. M11 fills
that in.

### M11 — glTF models and skinning

- Scope: an offline converter (glTF 2.0 `.gltf`/`.glb` to an engine model in the archive) and the
  runtime that draws it.
- One bone-based format: a basic model (meshes attached to nodes, the "pieces") is converted to
  bones and joints with one weight: each mesh's vertices get the one joint of the node it hangs
  on, weight 1. So piece animation (`PieceTransform` columns from the sim) drives bones the same
  way for pieces and skins. On the GPU two layouts (rigid, skinned; decided below, 2026-11-16).
- Supported:
  - meshes attached to pieces (node hierarchy); skinned models with one or several skins, their
    joints and inverse bind matrices;
  - the glTF 2.0 PBR material: base colour, metallic-roughness, normal, occlusion and emissive
    textures and factors; alpha modes (opaque, mask, blend); double-sided; texture samplers;
  - the standard attributes: POSITION, NORMAL, TANGENT (generated when absent, as glTF
    prescribes), TEXCOORD_0 and TEXCOORD_1 (UV1/UV2), COLOR_0 (vertex colours), JOINTS_n and
    WEIGHTS_n; `KHR_texture_transform` and `KHR_materials_emissive_strength` to consider.
- Skipped: morph targets (vertex morphs); the converter warns, and does not fail, when it meets
  them.
- Animation clips: out of scope here (the sim writes `PieceTransform`); decide whether glTF
  animations are imported at all (see questions).
- Ask the user about any attribute, extension or case the plan does not decide (for example
  TEXCOORD_2 and above, COLOR_1, more than four influences per vertex, sparse accessors, cameras,
  non-uniform node scale, extensions such as `KHR_materials_*`, `KHR_draco_mesh_compression`,
  `EXT_meshopt_compression`, KTX2/Basis textures). Do not choose silently.
- Verification: loader tests on the Khronos sample models (a basic piece model, a skinned one),
  goldens for the drawn result, validation layers clean; the model's size and load time measured.
- Decided with the user (2026-11-16), M11 next, before M8–M10:
  - more than four influences per vertex: keep the four strongest, renormalise, warn;
    TEXCOORD_2 and above, COLOR_1: dropped with a warning; non-uniform node scale: supported
    (bones are full matrices);
  - extensions accepted: `KHR_texture_transform`, `KHR_materials_emissive_strength`,
    `KHR_texture_basisu` (KTX2/Basis, transcoded by the converter); not accepted (the converter
    fails, naming it): `KHR_draco_mesh_compression`, `EXT_meshopt_compression`; sparse accessors
    are core glTF and read;
  - animation clips: imported as data (sampled tracks in the model), no runtime player yet; a sim
    system can play them into `PieceTransform` later.
  - textures stay in the format the glTF brings, in the KTX2 suite: each is stored in the model as
    a KTX2 in a GPU format. PNG/JPEG become RGBA8 with mips (zstd supercompression, lossless);
    KTX2 already in a GPU format is kept; Basis-compressed KTX2 is transcoded by the converter to
    BC7, so the runtime needs no transcoder.
  - Superseded (2026-11-16) by "glTF loaded at run time" under Later improvements: no `.aemodel`,
    KTX2 only as an optional cache; and clips evaluated on the CPU (M14).
- Not in the sim yet: no `PieceTransform` column exists. In M11 the renderer takes a pose per
  unit (the rest pose, or a clip at a time: the stream's `clip` and `clip_time`); the sim
  columns come later (their per-bone interpolation goes in the same pose pass).
- Decided with the user (2026-11-16, after reading RecoilEngine's GL4 model path: one global
  vertex and index buffer, per-unit transform ranges in one buffer, multi-draw per bin; its
  per-vertex quaternion interpolation and transform chains are the part not to copy):
  - two vertex layouts, chosen per primitive and read by vertex pulling: rigid (one joint per
    vertex, 68 bytes; pieces sharing a material merged into one primitive, so a model draws once
    per material) and skinned (four joints and weights, 80 bytes). Replaces "one uniform format";
  - per-unit poses: each unit's palette range in one big buffer, its offset per instance; a
    compute pass resolves bone transforms to matrices once per bone per frame (interpolating
    sim ticks there, not per vertex); vertices only blend matrices (3x4 rows, 48 bytes);
  - all models' vertices and indices in one GPU buffer.
- Progress (details: `docs/models.md`):
  - Step 1, format and converter — done (2026-11-16). `ae_model` is the format (JSON header +
    aligned blob, versioned), KTX2 textures, poses and clips. `ae_gltf` is the converter (the C++
    Basis transcoder stays out of the runtime). `ae-tool model convert|info`. Tests on glTFs built
    in the tests and on three vendored Khronos samples (SimpleSkin CC0, BoxAnimated CC-BY, Fox
    CC0/CC-BY; `assets/models/khronos`). Sizes and load times measured (Fox: 295 KB, 0.08 ms to
    load).
    Since 2026-11-30 the converter runs meshoptimizer's vertex cache and fetch order on every
    primitive (RG8's first part; `docs/models.md` § The converter).
  - Step 2, drawing at the rest pose — done (2026-11-16). Format version 2 (rigid and skinned
    layouts per primitive, primitives merged by material and layout). `ae_render::models`: one
    geometry buffer, a material table, a partially bound texture array, per-(class, primitive)
    commands with draw records by `gl_DrawID`; the cull fills them, two multi-draws (opaque,
    masked) draw them, the units' shadow caster draws them too. Opt-in per class
    (`UnitsSetup::models`): with none, the darts' renderer unchanged (24 GPU tests pass as
    before). New GPU test `units_draw_models`, validation clean.
  - Step 3, poses — done (2026-11-16). Clips baked at load (`ae_model::pose::bake`, 60 fps or a
    little more; the GPU blends two frames, no key search). Stream attributes `clip`,
    `clip_time` (10 attributes now). Library pass `units.pose` and resource `units.palette` in
    the native graph, both render modules and both graph files (`check_graph` rejects a graph
    that draws units without posing them); the palette is one device-local buffer of 3x4
    matrices: rest palettes, per-unit ranges for units playing a clip, scratch. Cull spheres
    of animated models cover every baked frame (+5%). New GPU test `units_pose_models` (palettes
    read back against the CPU, drawn poses, the lag, the padded cull); 26 GPU tests pass,
    validation clean.
  - Step 4, client and benches — done (2026-11-16). `ae-client --model [CLASS=]FILE`
    (glTF converted by `ae-tool` on first use) and `--clip MOVING[,STILL]`; bench scenes
    `army-fox`, `near-fox`. Validation clean. Measured: pose pass 0.31 ms for 10 000 Foxes; model
    shadows 5 ms whatever the view (every unit drawn into every cascade). The cull now also
    culls model units per shadow cascade (sides only) into per-cascade lists and commands
    (GPU test `units_model_shadows_culled`, 27 GPU tests pass): 4.4 ms in `army-fox`, since
    nearly every Fox is in all three nested cascades. Baselines `gpu-army-fox`, `gpu-near-fox`.
  - After M11: model shadows are still the largest cost with many models (vertex-bound). Not
    worked on further (decided 2026-11-16): the cascades are to be replaced by virtual shadow
    maps (Later improvements). Blending and choosing clips belongs to unit scripts (M14).
  - Fixed after step 4 (2026-11-16): clips jumped at every tick at any sim speed but 1x (drawn a
    wall-clock tick behind, while clip time gains a sim tick); the stream now carries the sim
    time of a tick. Play modes loop, ping-pong, once (`--clip 2,1:pingpong`); a unit's clip starts
    when it switches to it, and the standing clip waits 6 still ticks.

### M12 — Lights and the HDR scene target (priority: medium)

- Depends on M11 for glTF lights.
- Lights: glTF lights (`KHR_lights_punctual`: point, spot, directional) are part of a model and
  follow their piece's transform. The engine has its own kinds for effects (projectiles, lasers,
  bullets): point, cone, beam. Effect lights come from the sim as view-table rows, culled and
  uploaded like instance streams. Beams are capsules or lines; cones have an angular falloff.
- Many lights through clustered forward or Forward+ (a compute pass bins the lights into
  view-space tiles or clusters; lit passes read the per-cluster lists). Choose by measuring at the
  RTS's light counts; terrain, units and water share the same light lists.
- HDR rendering target: the scene is lit and blended in a floating-point target (RGBA16F or
  R11G11B10F, to be measured) and tone-mapped by a post pass. Particles, water and fog keep their
  blends and are checked against it. SDR output stays as it is.
- Open: shadows for lights (none at first; the sun's cascades stay the only shadows), and how the
  sun and sky light share units with the cluster lights.

Decided with the user (2026-11-19): M12 now (after M14 step 5; the rest of M14 is in TODO).
Scope: lights, lights with speculars, a bloom buffer that holds only light sources (it can be
smaller than the screen), and the HDR scene target. References: `~/particles` (its clustered
lights, `src/lighting.rs` and `shaders/particle_light*`; and its blend mode 8, the fastest it
has) and `~/RedAlert-graphics` (speculars, the glow target and `bloom.comp`, the ACES tonemap
in `post.frag`).

My defaults, not yet confirmed:
- The first light sources are the client's: the particles' emissive effects (flash, fire,
  sparks) give lights from their bursts, and glTF `KHR_lights_punctual` (today dropped by
  `ae_gltf` with a warning). Effect lights from the sim come with effects at joints (M14 TODO).
- Light kinds as in `~/particles`: point, cone, beam (a capsule along a segment), its falloffs
  (`(1 − d²/r²)² / (1 + d²)`, a cone's smoothstep between two cosines).
- Not its grid: a 24×28×24 world grid with a 32-bit mask per cell caps a scene at 32 lights.
  Lists per cluster (an index list per view cluster or tile), measured clustered against
  Forward+ at hundreds and thousands of lights, as above.
- Particles are lit once per particle in compute (as `~/particles` does), not per pixel.
- The glow target is a second colour attachment of the scene's passes at full size (one render
  area per pass): every pipeline that draws into the scene writes it (light sources their light,
  everything else black, or covering it by its alpha). The bloom reads it at a quarter of the
  size: the brightest of four 2×2 means, then an 11-tap Gaussian along x and along y
  (RA3-graphics' three passes), added before the tonemap.

Steps (commit and stop for compaction after each):
1. HDR scene target and a tonemap pass: the scene drawn into a float target (RGBA16F against
   B10G11R11F, measured), the tonemap and grade writing the output. In the native graph and the
   default and post modules (the scene format apart from the output's, through the render ABI).
   First with a curve that leaves today's frames as they are (the GPU goldens), then exposure
   and the curve.
2. Lights: the light list, the clusters, diffuse light on the terrain, units and water, the
   particles lit per particle; the first sources (particle bursts, glTF lights).
3. Speculars: the sun's and the lights' on units, terrain and water.
4. The glow target and the bloom.
5. Automatic exposure (eye adaptation): meter the scene in a histogram, ease the EV, and hand
   the tonemap and the bloom the adapted exposure.
6. The particles' blend mode 8 from `~/particles` (tile bins walked in packets of pixels),
   measured against the sorted default. With Mode 8, decide whether the particles stay at half
   resolution or go to full resolution (see "Packets, blend mode 8, and the half/full
   decision").

- Step 1, the HDR scene target and the tonemap — done (2026-11-19).
  - The terrain, units, water and particles draw into `scene`
    (`ae_render_abi::module::SCENE_FORMAT`, RGBA16F; `scene_spec`, `SCENE_NAME`; format name
    `scene` in graph files), and the new library pass `post.tonemap` (graphics: the scene
    `sampled:fragment`, one colour attachment of the output's format;
    `ae_render::tonemap`, `shaders/tonemap.frag`) writes the target. `LibraryEnv` has the
    scene's format apart from the output's; the library checks the draws against the one and
    the tonemap against the other. The native graph, the default and post modules and both
    JSON graphs do it; the post module tonemaps into `ldr` (the target's format) and grades
    that.
  - The curve: clamped at 1 by default (the frames as before: the 27 GPU tests pass
    unchanged) or ACES (`ToneParams`, `TerrainApp::with_tone`; `ae-client --tonemap
    clamp|aces`). ACES at an exposure that matched the clamp's mean luma in the near-army
    view (129 against 129 of 255) and is more saturated (68 against 56). The default
    stayed the clamp until lights and the bloom gave the scene light above 1; the
    photometric step below moves exposure before the scene's storage and makes it EV100
    (`--ev100`), and the ACES switch is its own commit.
  - Cost (bench scenes, 1280×720, against 4c389da): the draws into RGBA16F within ±2% of the
    8-bit target; `pass/tonemap` 15–20 µs. B10G11R11F measured too: the tonemap 11–15 µs and
    the draws 1–2% faster, about 8 µs of `gpu_total` in all. RGBA16F kept: 10-bit mantissas
    against B10G11R11F's 5–6 (banding and hue shifts in dark gradients), and alpha. The glow
    target can be B10G11R11F (as RA3-graphics').
- Step 2, first part: the light list, the clusters, diffuse light, the particles lit, the
  bursts' lights — done (2026-11-19).
  - `ae_render::lights`, `shaders/lights*.{glsl,comp}`. A `Light` (64 bytes) is a point, a
    cone or a beam, with `~/particles`' falloff, distance measured in units of the light's
    source size (`profile.z`). This way one formula suits a muzzle flash and a burning tank.
  - The library pass `lights.cluster` (compute) writes `lights.list` and `lights.clusters`:
    - It copies the host's list into device memory. The list lives in host-visible memory
      otherwise: every workgroup and pixel read it over the bus, and the cull took 0.3 ms at
      200 lights.
    - It bounds each light by the tiles and slices its sphere reaches.
    - It lists each screen tile's lights, by those bounds and then the tile's four frustum
      planes.
    - It lists each cluster's lights from its tile's list, by slice and then the cluster's
      view-space box.
    - Every list is in light order, compacted by a workgroup prefix sum, so sums are the same
      every run. Cuts are counted (`LightStats`): at most 1024 lights a tile, 256 a cluster,
      8192 a frame.
  - The grid: 40×24 tiles (about 32 px at 1280×720) × 16 slices. The slices are spaced
    exponentially over the depths the map's height range (plus 80 m) can occupy in view
    (`lights::depth_range`, from the frustum's corner rays), not over a fixed near and far.
    `AE_LIGHT_SLICES` overrides the slice count, to measure.
  - Optional in a graph, like the shadow maps. A graph that declares the two buffers has every
    lit pass read them (`LibraryPass::lit`): the terrain, units and water draws in the fragment
    stage, `particles.sim` in compute. The native graph, both modules and both JSON graphs
    declare them; the reload test's hand-built graph doesn't.
  - Lit passes use the lights' own descriptor set: set 1 for the terrain and water, set 2 for
    the units (an empty set 1 without models) and the particles.
  - Diffuse light is added to each existing lighting term: terrain, darts, models, and the
    water's foam (the water's glints from the lights come with step 3).
  - Media particles in view are lit once per particle in `particles_sim.comp`, the light packed
    into `Particle.info.w` and added in `puffOf`. Every blend mode gets it.
  - No light and no lights pass leaves the frames unchanged: the 27 GPU tests passed unchanged
    before any light source existed.
  - Sources: `EffectDef::light` (`EffectLight`) gives a burst one point light over it. FLASH
    has range 70 m, source size 16 m and lasts 0.3 s; FIRE has range 40 m, source size 10 m,
    lasts 1.2 s and flickers. Lengths are × the burst's scale, life × √scale, and the light
    falls off as (1 − t)². So `explosion()` gives two lights. They follow sim time, sit over
    the ground or water for ground bursts, and are culled against the frustum on the CPU.
  - `TerrainApp::with_lights` takes fixed lights. `lights::scatter` gives seeded test lights;
    `ae-client --lights N` uses it, as do the bench scenes `lights-200`, `lights-1000`,
    `lights-4000` (the battle camera) and `lights-low` (1000 lights, camera pitch 0.3).
  - The reference: `with_unculled_lights` makes every pixel and particle sum every light.
    `lights_clusters_match_the_unculled_reference` (GPU) checks clustered frames are
    byte-identical to it, from above and low, with 600 points plus 40 cones and 40 beams over
    a generated map with water, units and smoke. It also checks nothing is cut. New flags:
    `ae-client --capture-frames N` and `--lights N`.
  - Measured (1280×720, `gpu_total` in µs), against Forward+ without its depth bounds. This
    engine had no depth prepass, so 1 slice means 2D tiles; a true Forward+ would need a depth
    prepass first.

    | Scene | 1 slice | 24 fixed slices | 16 fitted slices (chosen) |
    |---|---|---|---|
    | battle | 893 | 926 | 902 |
    | lights-200 | 623 | 664 | 644 |
    | lights-4000 | 1458 | 1490 | 1393 |
    | lights-low | 987 | 919 | 918 |

    - From the RTS's usual height depth slices hardly matter; low over the ground they save
      about 70 µs. Fitting the slices to the map's depths lowers the lit passes' cost; at
      4000 lights the terrain goes from 715 µs (1 slice) to 657.
    - The cull: 22 µs (1 slice) to 48 µs (16) at 200 lights, 151 µs at 4000. Most of the
      cost is the clusters' workgroups, one per cluster even when the cluster is empty
      (possible later: one workgroup per tile walking its slices).
    - Earlier designs, measured: 16×9 tiles × 24 slices testing every light per cluster cost
      970 µs for the cull and 1559 µs for the terrain at 4000 lights. Bounds alone (no plane
      or box test) made the cull cheap but the lists loose (terrain 1051 µs at 4000).
  - Against 5b282ed (`bench-diff`, army, battle, close, army-fox, overview): scenes without
    lights are unchanged (the pass records nothing, `pass/lights` 0). `battle` (210 burst
    lights) costs +180 µs: lights 57, terrain +77, units +32, particle sim +12. `army-fox`
    `pass/water` 4 → 174 µs is the water's two modes (TODO), not this change.
  - Fixed after the commit: unculled, the pass skipped the host list's copy too, and the
    reference test passed only because the reference ran after the clustered frame and got
    its freed memory. The pass now always copies. The test renders the reference first and
    checks that it, too, is lit.
- Step 2, second part: glTF `KHR_lights_punctual` lights, appended on the GPU from the posed
  units — done (2026-11-20).
  - **The model carries them.** `ae_model` version 4: `ModelLight { name, joint, kind
    (Point | Spot), color, intensity, range, inner_angle, outer_angle, size }`. The joint is
    the light node's (an identity inverse bind), so the palette matrix gives its position,
    and its direction is that node's local -Z through the pose (glTF's convention), with the
    node's scale ignored. The converter reads `KHR_lights_punctual` (`ae_gltf`), passes the
    intensity through as candela, clamps spot angles to [0, π/2] and inner ≤ outer, and takes
    an absent `range` as no authored cutoff (`range = 0`; the renderer derives a cull radius
    from the intensity and exposure). Its source radius is `range / 8`, or
    `DEFAULT_SOURCE_RADIUS` (0.25 m) without a range. A **directional** light is ignored with
    a warning naming it and its node: the engine has one fixed sun, and a per-unit
    directional light would swing the scene with the unit's facing. Beams remain engine-only.
  - **Appended where the rows are.** `UnitRenderer::write_rows` (which already walks a new
    stream's rows) also writes each row's light offset, in row order, and the slot's total;
    the append is one dispatch, `units_lights.comp`, in the `lights.cluster` pass between the
    copy and the bounds (a host-side prefix first cost 500 µs a frame walked serially by one
    workgroup; the rows are already being walked on the host). The dispatch walks every unit
    row, reads the light's palette joint (the `units.pose` pass, an earlier graph pass, writes
    it: the append's barrier makes it visible) and the class's light range, and places the
    light as the unit's model is drawn (fitted, turned, at the unit's height and drawn size).
    The list's count and dropped count are written by the host: host lights first, then model
    lights in row order, capped at `MAX_LIGHTS` (`LIGHT_MAX`); the bounds then walk the whole
    table (`MAX_LIGHTS / 64` groups) because the append made it longer than the host's list.
    The light's `range` is not scaled by the unit's model fit (metres stay metres). A graph
    that clusters the lights before `units.pose` is rejected: the append reads the palettes
    it writes.
  - **Tests.** `ae_gltf` converts a point light, a turned spot and a directional one: the
    palette gives the node's world position and the spot's direction, the point's colour and
    range are the candela mapping, the directional warns, and the model round-trips.
    GPU `model_lights_light_the_ground` (validation on): two units (one point, one spot) with
    no host light; the point raises the red channel of the ground beside it, the spot raises
    blue in front of its node (world -z) and leaves the ground behind it byte-identical, the
    clustered frame equals the unculled reference, a second render is byte-identical, a model
    without lights leaves the frame as before, and the stats count exactly two appended
    lights. All 29 GPU tests pass.
  - **Cost.** New bench scene `army-model-lights` (army camera, 10 000 Foxes each with a
    point light of range 15 m): `pass/lights` 557 µs (copy, append of 8 192 lights,
    bounds/tiles/cull; 8 192 listed, 1 808 dropped by the cap), against 0 in `army-fox`;
    the units' draw +493 µs from summing the lights that reach the view. Same-session pair:
    `gpu_total` 8 612 → 9 630 µs (the terrain and water differences are the known run-to-run
    spread). The append is skipped with no model lights: `army-fox` and every earlier scene
    are unchanged. Validation clean (`AE_VK_VALIDATION=1`, 0 errors/warnings).
  - Not done: a light's direction is only tested through a horizontal, wide cone; a model's
    light does not scale its range with the model's fit (deliberate); a glTF directional
    light cannot become the sun (each model would carry one); assets with gaps in the model
    light table (only per class), and no light shadows.
- Step 2.5: photometric lighting — done (2026-11-20). Full write-up with units, formulas,
  calibration, the emitters/water/fog migration and verification: [lighting.md](lighting.md).
  - **Units and constants** (`ae_render::lighting`): world units are metres; point/spot
    intensity is candela, the sun is lux, emission is cd/m²; Lambertian radiance is
    `albedo/pi * E`. Sun 100 000 lx and sky 20 000 lx on an upward surface, with unit-luminance
    tints (mirrored in `shaders/photometry.glsl`). Exposure is EV100
    (`1 / (1.2 * 2^EV100)`, default 14, which keeps the old `1.6` terrain look); the scene
    passes apply it before storing into the RGBA16F scene, and `post.tonemap` only curves.
    `ToneParams { ev100, curve, sun_illuminance }`; the client takes `--ev100` and `--sun-lux`
    (replacing `--exposure`).
  - **One direct-light contract** (`lights.glsl`): `lightIlluminance` returns the linear RGB
    illuminance before the receiver cosine, with the true distance, the source-radius
    denominator clamp, the glTF quartic range window (`range = 0`: none), a squared cosine
    ramp for spots, and the beam's segment distance. Payload unchanged at 64 bytes: `profile`
    is (inner cos, outer cos, source radius, intensity cd); `range` is the authored cutoff
    only. The terrain, darts and models, water's foam and the particle simulation all consume
    it; receivers apply `albedo/pi` and the cosine once. `lights_bounds`/`lights_tiles`/
    `lights_cluster` bound a light at
    `sqrt(max channel(tint * intensity) / (0.002 / exposure))` when it has no authored range
    (about 5 m for 1 000 cd at EV14, 797 m for a 25 000 000 cd flash), capping at the authored
    range; the shading window never sees the cull radius.
  - **Emitters, water and fog re-authored** (same step, 2026-11-20): particles carry a tint
    and emission in cd/m² (FLASH ≈87 000, FIRE ≈20 000, SPARKS ≈74 000 at birth; media carry
    albedo and are lit by physical sun/sky over π and the clustered lights over π); burst
    lights store tint and candela (FLASH 32.5M, FIRE 3.17M); glTF emissive is read as cd/m²
    at 19 660.8 per unit; decal glow at 19 660.8; water's sky reflection is physical sky
    radiance, its glint scales with the sun, its foam is lit over π, its deep/shallow body
    radiances are 786/3 146 etc. cd/m²; fog and the scene clear colour are the sky's radiance
    (exposed when stored). No reference-exposure factor remains in the shaders. The media's
    clustered light is packed as illuminance × exposure (10-bit `x/(1+x)` per channel), so a
    bright light is not clipped at the old 1 022 lx ceiling; a spot's direction takes the
    node's scale-free columns (glTF's ignore-scale rule), correct for non-uniform scale.
  - **Verification**: `lighting` and `lights::bounds` unit tests; `ae_gltf` candela
    passthrough/omitted range/direction/warning; GPU
    `photometric_sun_exposure_and_inverse_square` (sun scales with illuminance; one EV doubles
    the *stored* scene, so exposure is before storage; 100 000 cd adds 4:1 at 2 m vs 4 m; a
    source radius larger than the range does not extinguish the light) and
    `particles_light_by_illuminance` (1e6 and 4e6 cd at 10 m add 4:1 to a smoke puff, above
    the old packing's ceiling). All 31 GPU tests pass
    with validation; the image tests needed no re-baselining — a generated-map capture with 8
    explosions differs from the old build by a mean 1.8/255 (0.4% of pixels above 8, the
    burst lights' retuning). `ae-client --bench battle` is unchanged within the run spread.
  - **ACES default** (its own commit, 2026-11-20): `ToneParams::default` is now
    `Curve::Aces`; `Clamp` stays for migration captures. The scene clear colour is the sky's
    radiance times exposure. Five GPU tests with absolute thresholds were re-baselined for
    the curve (the generated-map capture with eight explosions shifts by a mean 24/255; blur
    and pop measures that read display bytes now see roughly 70% of the clamp values).
  - Not done: authored sources have no glTF radius (the
    range-derived size is a convention); the ACES/sky/fog calibration is a look decision
    (capture numbers in lighting.md).
- Step 3, speculars — done (2026-11-20). Full write-up in [lighting.md](lighting.md)
  ("Speculars" and "Colour"), the per-layer setting in [tilesets.md](tilesets.md).
  - **One BRDF** (`shaders/lights.glsl`): GGX D, height-correlated Smith visibility,
    Schlick F; `kD = (1 - F) * (1 - metallic)`; the receiver cosine applied once. The sun and
    the clustered list use the same functions (`brdfLight`, `lightsSurface`,
    `lightsSpecular`); the sun carries the hills'/units' shadows and the particles' tint, the
    lights none.
  - **Materials**: glTF's metallic and roughness factors and the metallic-roughness texture
    (linear, its own UV set and `KHR_texture_transform`) in the model material table (288
    bytes, the std430 offsets pinned by a unit test); `F0 = mix(0.04, base, metallic)`. The
    terrain is a dielectric (`F0` 0.04) with a per-tileset-layer roughness in the UBO (grass
    and scrub 0.92-0.95, sand 0.75-0.78, rock 0.50-0.52, wet beds and mud 0.45-0.48; the
    palette path 0.85). Darts 0.04/0.7.
  - **Ambient**: the sky is a uniform hemisphere, so its specular has a closed form,
    `F(N.V) * skyRadiance * (0.5 + 0.5 R.y) * ao`. There is no IBL, split-sum LUT,
    multi-scatter compensation, area light or per-light shadow; a metal's diffuse is 0, so
    this term keeps it visible away from a highlight. That boundary is documented, not a
    placeholder that silently differs.
  - **Water**: the sun's glint is the shared GGX lobe (F0 0.06, roughness 0.22..0.43 from the
    unresolved wave slope, the old Phong exponents 900..60) and the clustered lights get the
    same lobe. The water's first code was the one caller that skipped the receiver cosine; it
    now applies it, and `WATER_SPECULAR_GAIN` went from 0.062 to 0.0926 (= 0.062 / sin 42°, the
    reference sun's cosine at the mirror) so the reference-angle brightness is unchanged and
    the glint follows the sun's elevation (a lake capture before/after differs by a mean
    0.14/255). A first version of the shared BRDF itself multiplied the specular by the
    cosine twice (the terrain test found it).
  - **Decals paint a material, not only a colour**: the channel allocation is albedo RGBA (RGB
    colour, A coverage) and surface RGBA (R/G the tangent normal x and y, B roughness, A glow);
    the normal's z is reconstructed in the shader and metallic stays a per-layer factor, but
    roughness comes strictly from the texture, with no layer factor. Each `DecalAtlas` layer
    carries a `LayerMaterial` (metallic; one `vec4` per layer, binding 21), blended into the
    ground by the decal's coverage. The default atlas generates per-texel roughness maps: the
    scorch 0.855 to 0.95 (char and cinders rougher than the burnt ring), the crater 0.81 to
    0.9 (the pit rougher than its rim). A scar takes its roughness from the normal map's blue;
    a layer added without a normal map writes 1. Layers default to metallic 0 until
    `DecalAtlas::set_layer_material` says otherwise. The terrain's `F0` becomes
    `mix(0.04, albedo, metallic)`, so a painted metal decal works. GPU
    `decals_carry_their_roughness_and_metallic`: three identical grey layers under a light at
    the view's mirror read 180.1 (roughness texture 0.15), 114.1 (0.95) and 255 (metallic 1.0,
    clipped); the albedo and normals are the same, so only the layers' roughness textures and
    metallic factor explain the difference. CPU tests cover the surface packing, the defaults and
    the range checks.
  - **Tests**: GPU `speculars_follow_material_and_lights` (a smooth metal's white sun
    highlight is wider than a dielectric's and a rough metal has none; with the sun off a
    clustered light at the mirror lights the metal and the same light at the opposite azimuth
    does not), `lights_glint_on_water` (181 to 254 luma) and `lights_specular_on_the_ground`
    (163 sky to 232 diffuse, 250 at the mirror). 35 GPU tests pass with validation;
    `cargo test --workspace` green. The decals' modulate threshold was re-baselined (a
    quarter-grey decal leaves 0.63 of the ground instead of 0.51: the specular's ambient does
    not scale with the albedo).
  - **Cost** (`--bench`, `m12-speculars-before` against `m12-speculars-2`): battle's total
    988 to 1 059 µs (+7.2%; terrain +14%, units +34%), cliffs +9.3%, lights-1000 +13.1%,
    army-fox +2.0%. The first version used `pow` for Schlick's fifth power and cost
    lights-200's terrain +125% (265 to 594 µs); five multiplies give +4.3% (289 µs). The
    terrain pays the sun and ambient BRDF on every pixel and one lobe per clustered light.
  - Not done: no environment map/IBL; no multi-scatter energy compensation; the water's gain
    is an art calibration, not a measurement; blended glTF materials are still a mask at 0.5.
- Step 4, the glow target and the bloom — done (2026-11-20). Write-up in
  [lighting.md](lighting.md) ("Glow and bloom").
  - **The glow** (`GLOW_NAME`, `B10G11R11`, the scene's second colour attachment): every
    `terrain.draw`, `units.draw`, `water.draw` and `particles.draw` writes it. The terrain writes
    a decal's black-body glow after vision and fog; a model material writes its emissive; the
    water writes only its crisp glints; an emissive particle writes its emission (masking by its cover) and smoke
    writes black with its coverage, so it hides the light behind it. Darts, the sky and every
    lit surface write 0. The buffer is exposed radiance, like the scene.
  - **The bloom** (`bloom.downsample`, `bloom.blur_x`, `bloom.blur_y`; `ae_render::bloom`,
    `shaders/bloom_*.frag`): quarter-size `RGBA16F` buffers; the brightest of four 2×2 means per
    4×4 block, then an 11-tap Gaussian along x and y (RA3-graphics' three passes, sigma 2).
    `post.tonemap` samples the scene and the result and adds it by `ToneParams::bloom` (0.3,
    RA3's `kBloomStrength`) before the curve. The glow is clamped at 4.0 exposed radiance
    (`BLOOM_CLAMP`). A graph without a glow binds the scene to the second sampler and switches
    the bloom off, so old module graphs still run.
  - **Water's excessive glow, as RA3 avoids it**: only the crisp glints are bloom light,
    `glint * (1 - rough)` (RA3's `glint * (1 - soft)` in `ocean.frag`). A rough or distant water
    pixel is many glints averaged into a sheen; blooming it lit the whole sun path as one white
    blob. Foam, the waterline fade and fog also remove the glints from the glow. The on-screen
    gain is unchanged; the gate only decides whether the light is a point source.
  - **Graphs**: the native graph, both modules and both `.graph.json` files declare `glow`,
    `bloom.0` and `bloom.1` and the three passes; the tonemap samples the scene and `bloom.0`.
    The goldens were regenerated for the added passes and resources. The sorted half-res
    particle draw writes a separate half-resolution `B10G11R11` glow target, per particle in
    sorted order; the composite upsamples it with the same depth-aware weights as the colour,
    and only the accumulated coverage masks the scene's glow. This is the fix for the first
    version of the composite, which classified the accumulated colour by its alpha and lost a
    fire's glow wherever smoke shared the half texel (a fire in front of smoke is the normal
    explosion: `explosion()` emits both). The test-only OIT blends leave the per-particle glow
    black.
  - **Other changes**: `GraphicsDesc` blends the second attachment separately (the water
    replaces the glow while blending its colour), which needs `independentBlend` (now a device
    requirement); `ToneParams::bloom` turns the bloom off for comparisons without changing the
    graph.
  - **Verification**: GPU `bloom_spreads_a_glow_but_not_lit_ground` (a glowing decal lifts a
    ring 12–28 px out by 7.5 luma with the bloom on; sunlit ground 80 px away changes by 0.0),
    and GPU `half_resolution_fire_in_front_of_smoke_blooms` (a fire in front of smoke lifts a
    ring by 10.7 luma at half resolution and 12.5 at full; smoke in front takes its share, 4.1;
    the first composite gives 0.0 at half). 38 GPU tests pass with validation; `cargo test
    --workspace` green.
  - **Cost** (`m12-before-bloom` against `m12-bloom-2`): battle 1 057 → 1 078 µs (+2.0%; bloom
    13.3 µs, tonemap unchanged), cliffs 862 → 851 µs and army-fox 8 168 → 8 265 µs (+1.2%, within
    the run spread), lights-1000 917 → 947 µs (+3.3%; its terrain spread exceeds the bloom). The
    scene draws pay a second colour attachment. The half-res particle glow adds a second
    half-resolution attachment: battle's `pass/particles` 85.0 → 151.6 µs and the frame
    1 078 → 1 143 µs (+6.0%); the other scenes have no particles there and stay within their
    spread.
  - Not done: the sky has no sun disc, so the sun itself does not bloom; bloom is a two-pass
    separable Gaussian, not a multi-scale pyramid; water replaces the glow under its whole
    surface, so a glowing decal under shallow, nearly transparent water loses its bloom (RA3 does
    the same; TODO); the test-only OIT particle blends do not feed the bloom.
- Step 5, automatic exposure — done (2026-11-21). Full write-up in
  [lighting.md](lighting.md) ("Automatic exposure").
  - **GPU-resident loop** (`ae_render::exposure`): `exposure.clear` (transfer) zeroes a 128-bin
    histogram; `exposure.meter` (compute) samples the scene at a quarter resolution (four taps
    per 4×4 block), averages the block and adds its log2 luminance to the bin (shared-memory
    bins per workgroup, then one global add per non-zero bin); `exposure.adapt` (compute, one
    invocation) trims the darkest and brightest 2%, computes the target
    `scene_ev100 + (mean_log2 - log2(key))`, eases toward it exponentially in EV space (1.5/s
    toward a brighter scene, 0.5/s toward a darker one, wall-clock time with pauses included;
    readback steps 1/60 s a frame) and clamps it to 10..18 EV. It writes a
    1×1 `RGBA32F` exposure image (eased EV, metered mean, target, metered flag). No CPU
    readback.
  - **Fog of war is not metered**: the meter samples the depth too and, where the frame shades by
    vision, divides each tap by the vision at its world position (rebuilt from the depth), so an
    unexplored frame meters as if in sight and the fog keeps its manual-EV darkness.
  - **Roles**: the meter declares the histogram `StorageBufferReadWrite` (a new frame-graph role,
    ABI code 17, `storage_buffer_read_write` in graph files: atomics read and write) and the
    adapt pass the image `StorageImageReadWrite` (it reads the previous EV).
  - **Where a new EV takes effect**: the scene draws still store at the camera EV
    (`ToneParams::ev100`, the reference); `bloom.downsample` and `post.tonemap` sample the
    exposure image and scale by `2^(scene_ev - eased_ev)`, so the frame's tonemap and bloom use
    the EV adapted from that same frame's metering. With auto off, adaptation writes the camera
    EV and the factor is exactly 1, leaving today's frames unchanged (`--ev100` alone selects
    this; the client's default is auto, and `--auto-exposure` in either order with `--ev100`
    keeps auto with that EV as the reference).
  - **The bloom's clamp is exposure-relative**: the downsample applies the display scale before
    clamping each tap at 4.0, so the clamp stays 4.0 of display-referred light whatever the
    adaptation does; the tonemap adds the already-scaled bloom.
  - **The key** is `KEY_LUMINANCE` 0.5, pre-curve display-linear: what the reference scene
    (untextured terrain, 100 000 lx) meters at EV14, so adaptation settles on the calibrated
    look (1.0 settled 0.9 EV brighter: display mean 0.773 against 0.596; M13 stage 1's
    curve: 0.353 against 0.366). Culling uses
    `MIN_EV100` (the widest exposure adaptation may reach) when auto is on and the graph has the
    exposure image, so a light is never cut that the brighter image would show; a bench run
    with auto against `--ev100 14` shows no consistent change.
  - **Graphs**: the native graph, the default module and `render/default.graph.json` declare the
    `exposure` image (as a library image), the `exposure.histogram` buffer and the three passes
    between the particles and the bloom; the tonemap and the bloom downsample sample the exposure
    image. The library checks the image, the histogram and the three passes as all-or-none, their
    order, and the two reads. The graph goldens were regenerated.
  - **Verification**: CPU `lighting::target_ev100`, `lighting::adapt_ev100` and the `library`
    wiring tests; GPU `auto_exposure_holds_the_key_across_sunlight`: a flat ground at 100 000
    and 25 000 lx converges over 5 s to display means 0.575 and 0.567 (ratio 1.015), while the
    same change at a manual EV14 gives 1.88; auto at 100 000 lx is within 4% of manual EV14
    (0.575 vs 0.596); an all-unexplored frame keeps 0.212 of the clear frame under auto and
    0.220 at manual (1.022 under auto with the vision correction switched off); the run is 10 s
    for the slower rates. GPU `auto_exposure_meters_the_glow_and_the_centre`: a 5×5 patch of
    glowing scars darkens the ground away from it to 192.0 luma with the bloom on and 192.3
    off (equal with the glow unmetered), and to 192.3 at the centre against 200.2 near the edge
    (198.2 and 199.7 with the centre weight at 1). All 43 GPU tests pass with validation, and
    the auto-exposure tests with sync validation. M13 stage 1's curve moved them: 0.353 and
    0.353 (ratio 1.000), manual 1.73, 0.353 against 0.366, and the glow 154.6/154.8, the
    centre 154.8 against 161.4 (159.7 and 160.8 with the weight at 1).
  - **The glow and the centre**: the meter adds the glow at the bloom's strength (clamped at 4.0
    at the reference exposure), and weights each block 4× at the centre falling over 0.25
    screen heights (`METER_CENTER_WEIGHT`/`METER_CENTER_SIGMA`). The glow is unblurred: metering
    the blurred bloom would put the meter after the bloom, whose downsample reads this frame's
    exposure, and the frame graph ties a read before a resource's first write to that write
    (a cycle). The bloom's blur spreads about 20 px at 1280×720, so the difference is small.
  - Open: no spot metering on a selection or the cursor; the meter includes the sky; one
    adaptation curve (two rates), no per-scene look or min/max override beyond the constants.

### M13 — HDR output on a supporting display (priority: lower; done)

- After M12 (needs the HDR scene target). Split into stages; each ends at a review that
  commits its code and docs before the next starts.
- **Range and gamut are separate axes.** Range: SDR, HDR10 (PQ) or scRGB (HLG is not
  used). Gamut: the working space the scene is lit in (BT.709, the default, or BT.2020)
  and the output gamut it is mapped to (BT.709, P3 or BT.2020).
- **Output chain in HDR graphs**: scene → `post.tonemap` → display → (module grade,
  vignette, later UI) → `post.encode` → swapchain. `display` is RGBA16F linear in units
  of paper white, in the working space, up to peak / paper white. `post.encode` maps the
  gamut to the output gamut by compression toward the achromatic axis (not clipping),
  then encodes PQ in BT.2020 at `v × paper white` nits (HDR10) or `v × paper white / 80`
  BT.709-relative (scRGB, negatives allowed).
- **SDR at the defaults stays byte-identical.** The tone curve (stage 1) is the one
  deliberate change to the SDR captures.
- Output gamut is a setting (`--display-gamut p3|bt2020|bt709`, P3 by default for HDR10).
  On Wayland the compositor does report the panel's target primaries
  (`wp_color_management`: here R 0.688477/0.308594, G 0.257813/0.669922,
  B 0.147461/0.061523, about 96% of P3); SDL does not expose them, so they stay a setting
  until the client queries the compositor itself. Levels default from SDL (paper white =
  SDR white level × 80, peak = paper white × headroom) with `--paper-white`/`--peak`
  overrides, corrected in stage 5 by the reference the WSI actually sends (below).
- **Stage 0, the probe, exists** (`ae-client --probe-display`, `ae_render::display`): it
  opens a window, enables `VK_EXT_swapchain_colorspace`, and prints SDL's HDR state and
  every (format, colour space) pair the surface offers, then exits. It renders nothing.
  On the reference machine (LG ULTRAWIDE 3840×1600 over DP-3, KWin Wayland, RTX 3060 Ti,
  Vulkan 1.4.357) it reports: HDR enabled; SDL white level 3.1 scRGB (248 nits), headroom
  1.778 (peak 441 nits); `VK_EXT_hdr_metadata` present; 30 pairs, among them
  `A2B10G10R10_UNORM_PACK32` and `A2R10G10B10_UNORM_PACK32` with `HDR10_ST2084_EXT` and
  `HDR10_HLG_EXT`, and `R16G16B16A16_SFLOAT` with `EXTENDED_SRGB_LINEAR_EXT`. Under
  `WAYLAND_DEBUG=1` KWin sends the same luminances (0, 441, 248), target_max_cll 441,
  target_max_fall 402, `tf gamma22`, and target primaries that match the EDID. KDE's HDR
  page shows SDR brightness 320 nits and peak 570 (an override); the protocol advertises
  248 and 441.
- The output description's white point is 0.359478/0.362865, against the EDID's D65
  0.3134/0.3291 — most likely Night Light or another white-point adjustment in KWin.
  Stage 3 takes only the R/G/B primaries (or P3) and keeps D65 white: KWin adapts the
  white point itself.
- **Decided from the probe (2026-11-21): both encodings.** HDR10 (PQ) at
  `A2B10G10R10_UNORM_PACK32` first, scRGB at `R16G16B16A16_SFLOAT` as the alternative;
  no HLG.
- **Measured (2026-11-22, stage 5): what the WSI itself sends.** Under `WAYLAND_DEBUG=1`
  the NVIDIA Wayland WSI's `wp_image_description_creator_params_v1` sends, for HDR10,
  `set_primaries_named(6)` (BT.2020) and `set_tf_named(11)` (`st2084_pq`) with **no
  `set_luminances`**, so PQ's protocol default reference white, 203 nits, applies. For
  scRGB it sends `set_primaries_named(1)` (sRGB), `set_tf_named(5)` (`ext_linear`) and
  `set_luminances(0, 80, 203)`: 1.0 in the signal is 80 nits, and the reference white is
  203 nits (the protocol's own default would be 80). KWin's output description (SDL's
  `get_output`) says `luminances(0, 441, 248)`, `target_max_cll 441` and
  `target_max_fall 402`: the display peaks at 441 and its SDR white is 248. KWin 6.8.3
  maps a surface's reference white onto its output's (`ColorDescription::toOther` in
  `src/core/colorspace.cpp` scales by `other.referenceLuminance() / referenceLuminance()`,
  or affinely black-to-black and reference-to-reference for the perceptual intent the WSI
  requests with `set_image_description(..., 0)`), and a PQ description without
  `set_luminances` gets `defaultReferenceLuminanceFor(PQ) = 203`
  (`src/wayland/colormanagement_v1.cpp`). So signal 203 shows at the desktop's 248, and
  the signal's levels are relative to 203: paper white is 203 in both encodings and the
  peak is 203 × SDL's headroom 1.778 = 361 nits of signal, which shows at the panel's 441.
  Sending the panel's absolute 441 would land at 441 × 248/203 = 539, and KWin adds its
  own perceptual tonemapper when the mapped peak exceeds the output's maximum
  (`colorpipeline.cpp`), compressing the highlights a second time after the curve's
  shoulder. Nothing is encoded at 248. (Review fix: the first stage-5 version sent 441.)
- Stages:
  - **1. A parametric, hue-preserving tone curve** (replaces Narkowicz's fit, and with it
    the ACES TODO above). Lottes 2016: `x^a / ((x^a)^d · b + c)`, with `pow` for the
    contrast and the shoulder and peak / paper white as a parameter; the hue handling is
    the max-channel tonemap plus the ratio, then a crosstalk/saturation step. SDR is the
    same curve at ratio 1. (The no-FMA and `libm` rules bind the sim, not render shaders,
    so `pow` is fine.) `KEY_LUMINANCE` and the EV14 reference move with the curve, as one
    change. Gate: sunlit untextured ground at the default exposure displays at a mean of
    0.35–0.45 linear (from 0.596), and a fireball keeps an orange-to-yellow gradient with
    no clipped disc; before re-baselining, before/after captures (near army, explosion)
    are posted for a look review; every moved threshold is listed old → new, including
    the auto-exposure GPU tests, with bench-diff.
  - **2. The display intermediate and `post.encode`, headless** (native graph, no
    swapchain or ABI change). `OutputEncoding {Sdr, Hdr10Pq, ScRgb}` and `DisplayLevels`
    in `LibraryEnv`; readback into A2B10G10R10_UNORM and RGBA16F. Gate: SDR goldens
    unchanged; PQ of 100/203/1000 nits within 1 LSB of ST.2084; HDR readback at peak =
    paper white matches the SDR frame; an emitter decodes above paper white and nothing
    above peak; zero validation messages.
  - **3. Working space and gamut mapping.** `--working-space bt709|bt2020`, conversions at
    every sample site and on the host (light, particle, team, fog, sky colours), the
    meter's luminance row, and compression to the output gamut in `post.encode`
    (`--display-gamut p3` by default; from the primaries only, D65 white). Gate: BT.709
    keeps the SDR captures byte-identical; unlit BT.2020 content reaches SDR within 1 LSB
    of BT.709 and the lit difference is reported as numbers; synthetic patches decode
    inside P3 and outside BT.709, are compressed with hue kept, and in-gamut patches are
    untouched.
  - **4. Authoring wide-gamut colours.** A gamut tag (`srgb` default, `p3`, `bt2020`) on
    the types effects and lights are authored with, converted at upload; one effect
    re-authored in P3; catalogue validation rejects an unknown tag.
  - **5. The HDR swapchain in the client.** Choose the pair from the probe's data, gate
    HDR on the setting and the offered pair and SDL's window state, recreate on
    `SDL_EVENT_WINDOW_HDR_STATE_CHANGED` and monitor changes, key the swapchain rebuild
    and the graph redeclare on (format, colour space), call `vkSetHdrMetadataEXT` after
    every recreate. Defaults come from SDL, corrected by the measured WSI reference.
    Flags `--hdr off|auto|hdr10|scrgb`, `--paper-white`, `--peak`, `--display-gamut`, and
    a toggle key. Gate: a windowed HDR run under `WAYLAND_DEBUG=1`, grepping the client's
    own `wp_image_description_creator_params_v1` requests (`set_tf_named`,
    `set_luminances`, `set_mastering_*`) and including what `vkSetHdrMetadataEXT` sends,
    to derive the encode reference from what is actually sent; a toggle through KDE's HDR
    switch recreating the swapchain both ways; `--hdr off` identical to stage 4; zero
    validation messages.
  - **6. Render ABI and modules.** Bump the ABI; `declare` carries the encoding, levels,
    working space and output gamut; SDK `display_spec`/`DISPLAY_NAME`; both guest modules
    and both JSON graphs; the post module's grade works above 1 (contrast pivots at
    mid-grey, no clamp to 1); new HDR `.dot` goldens.
  - **7. Measure and document.** Bench at 1440p and 3840×1600: tonemap and encode passes
    and the bandwidth of a 10-bit against a 16F swapchain, compared with `bench-diff`.
- **The tone curve was removed on 2026-11-22** (the user's decision). In SDR Lottes fitted 16
  scene units into white by lifting the darks (slope 1.29 at zero: scene 0.02 showed at
  0.025) and flattening the midtones (1.0 at 0.58, 2.0 at 0.75): the default map's luma
  spread at EV14 fell from 11.5 to 7.3 (5th-95th percentile 123-153 against 124-142), so
  the frame looked washed out; at the reference panel's 1.78 headroom the HDR curve was
  nearly linear to 1 and changed little. `Clamp` (its alternative) capped HDR at paper white,
  so `U` showed no difference with it. `post.tonemap` keeps its name and now applies the
  auto exposure, adds the bloom and maps the gamut (uniform 80 bytes, from 128); the output
  is the only clip (SDR saturates at 1, `post.encode` clips at the peak). `--tonemap`,
  `Curve`, `Lottes` and the crosstalk are gone. Auto-exposure's key is 0.32: at 0.5 with no
  curve the default map adapted brighter until its road and the lights on it clipped (mean
  sRGB luma 150 at 0.5 s, 186 at 10 s, `--capture`, 1280×720, 10,000 units); at 0.32 it
  settles at its start's look (143.5, then 152.8), byte-identical before and after the
  removal. GPU tests: `the_curve_places_the_sunlit_ground` is gone; five are retuned with
  their measured reasons (the auto-exposure key test settles at the key, 0.297 against
  0.32; the ground specular's light is 4 EV dimmer; particle emission order allows 3 codes;
  decals allow 1 code of float noise outside their extent; the waves move 1 in 60 water
  pixels, 34 of 1678, every change one code). 57 pass with validation. The GPU bench's
  baseline was recorded with Lottes, so its `pass/tonemap` differs from it; not re-recorded.
- **Stage 1 is done** (2026-11-21). Lottes 2016 (`x^a / ((x^a)^d * b + c)`) was then the
  default curve (`Clamp` stayed for exact linear reads). `a` and `d` are 1 (with these
  anchors a larger shoulder exponent makes the curve fall again past the peak, so values
  above it would display darker than white), and `b`, `c` are solved on the CPU from two
  anchors: the automatic exposure's key (0.5 pre-curve) displays at 0.40 linear, and 16.0
  displays as white. The curve maps the max channel and scales the others with it (hue
  kept); from 2.0 to 16.0 scene units a `smoothstep`-weighted share (up to 0.7) of the
  luminance-mapped grey joins in, so a fireball's core whitens while its edge stays
  orange. At EV14 the sunlit untextured ground displays at a mean of 0.366 linear (0.596
  with the fit) while the stored scene is unchanged (0.492), and automatic exposure
  settles at 0.353 against 0.366 manual. `KEY_LUMINANCE` and EV14 did not move: the
  curve's mid anchor *is* the key, so the calibration and the curve are one definition.
  Before/after captures (the army at 1400 m; 12 explosions at 350 m) turn the fireball's
  flat white discs (253,253,252; mean chroma 26 above 200 luma) into a warm gradient with
  an orange rim (core 243,242,232; mean chroma 67 above 200 luma), and the ground reads
  darker with more colour. Three GPU thresholds were re-baselined, each one measuring a
  code delta the curve compresses: `decals_relit_modulated_and_glowing`'s glow rise 60 →
  25 codes (33 measured, 95 → 129), `scar_normal_maps_relight_the_ground`'s close-up mean
  |dluma| 3.0 → 2.5 (2.93 measured), and `water_covers_the_low_ground_only`'s wave motion
  a fifteenth → a twentieth (105 of 1678 pixels). All the others pass unchanged, including
  `auto_exposure_holds_the_key_across_sunlight`, whose manual ratio fell from 1.88 to 1.73
  against its 1.6 floor. New `the_curve_places_the_sunlit_ground` pins the gate.
  Cost: `pass/tonemap` 16.4 → 17.4 µs in `--bench army` at 1280×720 (three interleaved
  rounds against the ACES commit on the same machine; one 1.024 µs timestamp step),
  `gpu_total` +0.2%. `bench-diff` against `bench/results/baseline` is not usable here: that
  baseline is from 785e1d3 (2026-11-14), has no exposure passes, and flags M4–M12's own
  growth (26 regressions unrelated to the curve); re-record it (TODO).
- **Stage 2 is done** (2026-11-21). `post.encode` and the display intermediate exist in the
  native graph, headless: `OutputEncoding {Sdr, Hdr10Pq, ScRgb}` and `DisplayLevels
  {paper_white, peak}` (nits) in `LibraryEnv`, `ae_render::encode` holding the pass and a
  CPU mirror of the shader's mapping. A `TerrainApp::with_display` renders to
  `A2B10G10R10_UNORM_PACK32` or `RGBA16F` and reads back the packed 10-bit or half-float
  pixels. `post.encode` samples the display 1:1 (`texelFetch`), clamps at `peak /
  paper_white`, and writes ST.2084 in BT.2020 (a pure re-expression of the working space's
  BT.709: the gamut *compression* is stage 3) or scRGB at `v * paper_white / 80` with
  negatives kept. The curve's peak anchor is `Lottes::peak_out`: 1 in SDR, `peak /
  paper_white` in HDR, solved with the mid anchor; the key still displays at 0.40 of paper
  white either way, but only the key: below it the HDR toe is flatter (slope at zero 0.95
  at 441/203 nits against SDR's 1.29), so darks display about 20% darker than in SDR
  (scene 0.1: 0.092 against 0.115), and from the key to paper white brighter (scene 1.0:
  0.691 against 0.579). The scene's peak stays at 16 units — the content's range, chosen in
  stage 1 — and only what it displays at rises to the display's peak, so the content's
  whole range uses the display's; moving the scene's peak to 16 × headroom would reserve
  the top of the display's range for scene light the content does not have, and scaling
  both anchors with the headroom would brighten every midtone. At peak = paper white the
  curve is the SDR one (the identity the readback test measures). SDR is untouched:
  `post.tonemap` writes the sRGB target directly, the native graph has no display and no
  encode, and the `.dot` goldens did not move.
  Measured: `post.encode` writes ST.2084's 10-bit codes at 100, 203 and 1000 nits exactly
  (0 LSB off, 520/594/769) and a value past the peak stops at its code; at peak = paper
  white the HDR10 frame's decoded luminance matches the SDR frame's to a mean of 0.0019 and
  a max of 0.0032 linear (one quantization step), the 80-nit scRGB readback matches it to
  0.0011/0.0028 per channel and the 203-nit one over 2.5375 the same, and an explosion
  (203-nit paper white, 441-nit peak) reaches 437.7 nits with no channel above 439.8. All
  49 GPU tests pass with validation (5 new), the lib tests 58, and the module and golden
  tests are unchanged. SDR is byte-identical: the same skirmish capture from the stage-1
  commit and this stage compares equal byte for byte (the solver's peak equation is the old
  expression when `peak_out` is 1). Cost and HDR speed are measured in stage 7 (benchmarks
  are deferred there). Not built: HDR swapchains (stage 5), the module ABI (stage 6), so an
  HDR app reads back and a module graph cannot be HDR yet.
- **Stage 3 is done** (2026-11-21). Range and gamut are separate:
  `ae_render::colorspace` holds `WorkingSpace {Bt709, Bt2020}` and
  `Gamut {Bt709, P3, Bt2020}` with matrices from the primaries only (D65 white; the
  panel's white-point adjustment stays the compositor's), luminance rows and a
  compression toward the achromatic axis. The app takes `with_working_space` and
  `with_display_gamut`; `LibraryEnv` carries both, and the client has
  `--working-space bt709|bt2020` and `--display-gamut bt709|p3|bt2020`. BT.709 is the
  default and SDR stays bit-identical: the release skirmish capture from stage 2 still
  compares equal with `cmp`, and the `.dot` goldens did not move.
  Every authored colour enters the lighting in the working space. On the host: the
  sun/sky tints (and the sky's radiance, clear colour, fog and water reflection), light
  colours, particle effect colours, team colours and model lights; in the shaders: the
  terrain's composed albedo, the models' base colour and emission, the water's foam and
  body colours. `photometry.y` stops being unused and is the shaders' wide flag. The
  exposure meter and the curve's crosstalk take the working space's luminance row.
  `post.encode` maps the display to the output gamut (P3 by default for HDR10), then
  compresses when the output gamut is narrower than the working space (luminance and
  hue kept, in-gamut colours untouched, only negative channels count), then re-expresses
  in the container (BT.2020 for HDR10; BT.709 for scRGB, whose default output gamut is
  BT.2020 so its extended negatives pass). SDR has no encode: `post.tonemap` maps the
  curve's result to BT.709 itself, with the identity matrix at the default. In HDR the
  tonemap's matrix is the identity and the display stays in the working space, so the
  gamut map runs once (review fix: the first version mapped to BT.709 in HDR too, and
  post.encode then read the display as BT.2020, 8.74% off on the sky; the SDR
  compression also took the working space's luminance row for a BT.709 colour).
  Measured: an unlit sky in BT.2020 reaches SDR within 1 code of BT.709 (worst 1, 2522
  of 57 600 channels differ); the same sunlit ground lit in the two spaces differs by a
  channel mean of 1.54 codes, p99 2 and max 2 (46.3% within 1 code), the expected residue of
  multiplying colours in different bases and curving the max channel. With a BT.2020
  working space and P3 output, P3 green decodes inside P3 (0.000, 1.003, -0.000) and
  outside BT.709 (-0.226 red), an in-P3 patch is untouched (0.301, 0.502, 0.201 against
  0.300, 0.500, 0.200), and BT.2020 green is compressed into P3 (0.001, 0.955, 0.186),
  still outside BT.709, luminance and hue kept. Automatic exposure meters the BT.2020
  scene with its own luminance row: the sunlit ground settles at 0.3607 against BT.709's
  0.3529 (ratio 1.022, the lit basis difference above, not an exposure change). The
  unlit sky through the whole HDR10 chain decodes to the same light in either working
  space, worst channel 1.04% apart. 54 GPU tests pass with validation (5 new), 64 lib tests (6 new), module 1, golden 2,
  graph_file 2; a `--working-space bt2020` client capture renders with 0 validation
  errors and warnings. Re-checked after the review fixes: the release explosion capture (`--map land
  --units 0 --camera 6000,6000,350,0.6,0.45 --explode 12`) is byte-identical between
  75d276d and stage 3, and repeats byte for byte.
  The levels stay at PQ's reference 203 nits in the tests and defaults: SDL reports 248
  nits of SDR white on the reference machine, but that is the compositor's reference,
  not necessarily the one the WSI attaches to the swapchain; stage 5 measures what is
  actually sent, and nothing here builds a gamut decision on 248. Not built then: a gamut
  tag on authored colours (stage 4, below), the HDR swapchain (stage 5), the module ABI
  (stage 6).
- **Stage 4 is done** (2026-11-22). Authored colours carry a gamut tag:
  `Gamut` serialises as `srgb` (the default), `p3` or `bt2020` (`bt709`,
  `display-p3` and `rec2020` are aliases), and an unknown tag is a parse error. Effects
  moved from a Rust table to `assets/effects.json` (version 1), a strict catalogue:
  unknown names, fields, versions and tags are rejected, and
  `particles::parse_effects` validates it and orders the table by `effect` index
  (`EFFECT_NAMES`: flash, fire, sparks, smoke, dust). Each definition's particle colours
  and burst light tint are in its gamut; `ParticleRenderer::new` converts them into the
  working space at upload and normalises the light tint there (`unit_tint_from`).
  `UnitClass` carries a gamut too (converted in `UnitRenderer::new`). The engine's fixed
  and scattered lights stay BT.709 (`Light` is the 64-byte GPU record) and glTF's model
  lights are linear sRGB by the spec. The fire is re-authored in P3 as unit-luminance
  tints like every emissive colour (the `emission` scalar carries the brightness; a
  catalogue test checks it): its death tint `[3.784, 0.189, 0.032]` uploads into the
  default BT.709 working space as `[4.593, 0.038, -0.054]`, and an HDR10 P3 output
  decodes it back to `[3.789, 0.187, 0.032]` (still outside BT.709). The emission adds
  linearly, so in BT.709 the negative blue takes blue from the light behind the fire
  (exact in a linear basis); only a pixel that ends negative is clipped, by the SDR
  target. Review fix: the first P3 fire had luminance 0.965 and 0.951, dimming it by
  3.5-4.9% along with the hue change. The display intermediate still
  stays in the working space: only SDR's tonemap or `post.encode` maps it to the output.
  55 GPU tests pass with validation (1 new), 67 lib tests (3 new), module 1, golden 2,
  graph_file 2 (after the review: 68 lib tests, 4 new). The default SDR frame without
  explosions is still byte-identical to stage 3 (release, `--map land --units 0 --camera
  6000,6000,350,0.6,0.45`, built from 0ae663c and from stage 4); the explosion capture
  (the same plus `--explode 12 --capture-frames 10`) changes as intended: 48 136 of
  921 600 pixels differ (5.22%), mean channel 0.249, max 63, and the brightest 200
  pixels' mean goes from (239.5, 233.8, 158.9) to (239.6, 228.2, 102.4), the fire's
  deeper red. Not built then: a light catalogue beyond
  effects (fixed lights are generated, not content), a gamut tag in glTF (`extras`), the
  HDR swapchain (stage 5), the module ABI (stage 6).
- **Stage 5 is done** (2026-11-22). The client's swapchain carries an HDR encoding:
  `--hdr off|auto|hdr10|scrgb` (auto by default) resolves against the surface's pairs
  (`ae_render::swapchain::{HdrRequest, TargetFormat, resolve_target}`). Auto takes HDR10
  (`A2B10G10R10_UNORM_PACK32` + `HDR10_ST2084_EXT`) when the surface offers it, else scRGB (`R16G16B16A16_SFLOAT` +
  `EXTENDED_SRGB_LINEAR_EXT`), else SDR. An explicit mode the surface does not offer is
  an error naming what it does; nothing falls back silently. `VK_EXT_swapchain_colorspace`
  is enabled on the instance (with a surface) and `VK_EXT_hdr_metadata` on the device, and
  `vkSetHdrMetadataEXT` runs after every recreate. The swapchain is recreated on
  `SDL_EVENT_WINDOW_HDR_STATE_CHANGED`, display/monitor events and the `U` toggle key;
  on a change of the (format, colour space) pair the app is retargeted and the graph
  redeclared. `RenderApp::retarget` destroys and creates the app by default; the terrain
  app rebuilds only the tonemap, `post.encode` and the render module's programs, and
  keeps the terrain renderer, units, particles, lights and exposure (fixed 2026-11-22:
  the full rebuild restarted the terrain's tree at 4 leaves, which took ~18 frames to
  refine back to ~700 on the default map, so the ground and water visibly settled on
  every `U` press, and the sim's ground edits went back to the loaded map; with the
  retarget the per-frame leaf count stays at 700 through the toggles, and a 11 s
  validated window toggling every 2 s reports 6 recreates and 0 errors/warnings). The
  window title shows the output and its levels beside the display's, e.g. `HDR10 (PQ),
  white 203, peak 361 nits -> display white 248, peak 441 nits`. The app takes its encoding from the swapchain's colour space and its levels from
  `HdrSettings` (paper white 203 from the WSI's description, peak 203 × SDL's headroom
  = 361 in the signal's nits, shown at the panel's 441);
  `--paper-white`/`--peak` override, `--display-gamut` keeps its stage-3 meaning (P3 by
  default for HDR10). `--capture` still writes the SDR readback and does not show the HDR
  swapchain. A render module has no HDR support until stage 6, so `--render-module` with
  HDR requested logs one line and falls back to SDR.
  Measured under `WAYLAND_DEBUG=1`, the client's own `wp_image_description_creator_params_v1`
  requests are:

  ```
  # --hdr hdr10
  -> wp_color_manager_v1#64.get_surface(new id wp_color_management_surface_v1#86, wl_surface#5)
  -> wp_color_manager_v1#64.create_parametric_creator(new id wp_image_description_creator_params_v1#87)
  -> wp_image_description_creator_params_v1#87.set_primaries_named(6)        # BT.2020
  -> wp_image_description_creator_params_v1#87.set_tf_named(11)              # st2084_pq
  -> wp_image_description_creator_params_v1#87.set_max_cll(361)
  -> wp_image_description_creator_params_v1#87.set_max_fall(361)
  -> wp_image_description_creator_params_v1#87.set_mastering_display_primaries(680000, 320000, 265000, 690000, 150000, 60000, 312700, 329000)
  -> wp_image_description_creator_params_v1#87.set_mastering_luminance(0, 361)
  -> wp_image_description_creator_params_v1#87.create(new id wp_image_description_v1#88)
  -> wp_color_management_surface_v1#86.set_image_description(wp_image_description_v1#88, 0)
  # no set_luminances: PQ's protocol default reference white is 203 nits

  # --hdr scrgb
  -> wp_image_description_creator_params_v1#87.set_primaries_named(1)        # sRGB
  -> wp_image_description_creator_params_v1#87.set_tf_named(5)               # ext_linear
  -> wp_image_description_creator_params_v1#87.set_max_cll(361)
  -> wp_image_description_creator_params_v1#87.set_max_fall(361)
  -> wp_image_description_creator_params_v1#87.set_mastering_display_primaries(708000, 292000, 170000, 797000, 131000, 46000, 312700, 329000)
  -> wp_image_description_creator_params_v1#87.set_mastering_luminance(0, 361)
  -> wp_image_description_creator_params_v1#87.set_luminances(0, 80, 203)     # 1.0 = 80 nits, reference white 203
  -> wp_image_description_creator_params_v1#87.create(new id wp_image_description_v1#88)
  ```

  The values `vkSetHdrMetadataEXT` sends (logged by the client) are the output gamut's
  primaries with D65 white, `max_luminance = peak` (361), `min_luminance = 0`,
  `max_content_light_level = 361` and `max_frame_average_light_level = 361` (a stated
  conservative bound: no frame average can exceed the peak). The WSI forwards them into
  the description (`set_max_cll`, `set_max_fall`, `set_mastering_*` above), so they are
  in the signal's nits, relative to its 203 reference, like the levels. KWin's output
  description is `luminances(0, 441, 248)`, `target_max_cll 441`. The excerpts above
  were re-recorded after the review fix (3 s windowed runs, 0 validation messages); the
  WSI sent a description in every run observed (HDR10 and scRGB).
  `--hdr off` is byte-identical to stage 4 (07e928a): release captures at `--map land
  --units 0 --camera 6000,6000,350,0.6,0.45`, with and without `--explode 12
  --capture-frames 10`, compare equal with `cmp`. Under `AE_VK_VALIDATION=1`: a 10 s
  windowed HDR10 run with `--exercise` (resize/minimize) and the same with scRGB each
  report 9 swapchain recreates and 0 validation errors/warnings; a 24 s run through
  KDE's HDR switch (off/on twice, `kscreen-doctor output.DP-3.hdr.disable|enable`)
  recreates 5 times and reports 0/0 (these runs used the first version's absolute
  peak: 441 in HDR mode, and 203 in SDR mode, floored at the paper white because KWin
  advertises 200 there; with the fix the peak is 203 × headroom, 361 and 262, and no
  floor is reached); a run
  with the runtime toggle (the `U` path, `AE_HDR_TOGGLE_SECONDS=3` for the test hook)
  recreates 5 times, rebakes 5 graphs and reports 0/0. SDL keeps reporting the window
  HDR-capable while KWin's HDR switch is off (SDR white 155, peak 200), so `auto` stays
  on HDR10 and the metadata follows the lower headroom; the compositor maps the
  signal's 203 onto its 155.
  Since 2026-11-22 `auto` does not consult SDL at all: it takes HDR10, then scRGB, whenever
  the surface offers them (HDR10 first: 4 B/px against scRGB's 8, and the signal HDR
  displays take natively), and SDL's state only supplies the headroom (1.0, peak = paper
  white, when SDL reports no HDR). That settles the KDE-switch-off question by keeping HDR.
  55 GPU tests pass with validation, 73 lib tests (5 new, one of them the default
  levels), module 1, golden 2, graph_file 2; `cargo test --workspace` is clean. Two bugs
  the recreate exposed are fixed: the instance now enables `VK_EXT_swapchain_colorspace`
  (and the device `VK_EXT_hdr_metadata`) only with a surface, and after an app rebuild the
  render thread has the executor forget every external access state
  (`Executor::forget_external_states`), so a new image under a reused identity (the
  exposure image first showed it) does not inherit the old one's layout. Re-run after the
  review fixes, under `AE_VK_VALIDATION=1`: 8 s `--exercise` with HDR10 and with scRGB
  (7 recreates each) and 9 s of `AE_HDR_TOGGLE_SECONDS=2` (5 recreates, 5 rebakes,
  metadata resent at 361 on each HDR entry), all 0 errors and 0 warnings; the `--hdr off`
  captures still compare equal with 07e928a's. Not built then: HDR
  captures, the module ABI and HDR render modules (stage 6, below), benchmarks
  (stage 7).
  With peak 361/203 the curve's HDR anchor is the headroom 1.778: `b` 0.500, `c` 1.000,
  toe slope 1.00 (0.95 with the first version's 441), so scene 0.1 displays at 0.095
  against SDR's 0.115, scene 1.0 at 0.667 against 0.579, paper white is reached at scene
  2.0 and a fireball core (scene 4.2) at 1.355 of paper white, 275 signal nits (about 336
  on the panel). Look checks for the display (not measured in a capture): HDR darks
  against SDR, the far ground's toe (stage 1's TODO), and whether the P3 fire reads
  redder in HDR than in SDR.
- **Stage 6 is done** (2026-11-22). The render ABI's contract version is 2
  (`ae_render_abi::module::MODULE_VERSION`; the graph descriptor's wire format stays 1:
  no codes changed and nothing moved, and the program table stays 1). Before `declare`,
  the host writes a [`DeclareInput`] (`ae_render_abi::module::DeclareInput`, 60 bytes)
  into the module's memory at the address its `ae_render_declare_input` export returns:
  the target's width, height, colour format and scene flags, and the output's display
  spec — the encoding (`Sdr`/`Hdr10Pq`/`ScRgb`), the levels in signal nits
  (`paper_white`, `peak`), the working space (BT.709 or BT.2020) and the output gamut
  (BT.709, P3, BT.2020). A module built for the old contract is refused before anything
  else is read: `render module ABI version 1; this host runs 2 (rebuild the module)`
  (checked with the real v1 `render/post` built from bb69261, and pinned by a WAT test
  with that exact text). The SDK exposes the spec as `DeclareEnv` (`encoding`,
  `paper_white`, `peak`, `working_space`, `output_gamut`, `uses_display()`,
  `headroom()`) and adds `display_spec()`, `DISPLAY_NAME` and `DISPLAY_FORMAT`; the
  display rule is written into both the ABI and SDK docs.
  Both guest modules and both JSON graphs now declare the HDR tail: `post.tonemap`
  writes the display intermediate (`RGBA16F`, paper-white units, working space), the
  module's colour passes run on it, and `post.encode` is the only pass that writes the
  target; SDR keeps `post.tonemap` writing the target with no display and no encode.
  `graph_file` gained `when: hdr|sdr` and the `display` format name, and a program's
  uniform block can switch with a flag bit (`uniforms_flag`/`uniforms_off`, for a pass
  that always runs but must be a no-op when off). `check_graph`'s rule (post.encode
  exactly when the output is HDR) now applies to module graphs, with messages naming
  the missing or extra pass and the encoding:
  `the output is HDR10 (PQ) but the graph has no post.encode pass: the tonemap writes
  the display, not the target`.
  The post module's grade runs on the display, before the encode: contrast pivots at
  0.18 of paper white, saturation mixes around Rec. 709's luma axis (luminance kept in the BT.709 working space),
  and nothing is clamped at 1 — only `post.encode` maps the display, and above-peak
  values stop at the peak there. Its vignette multiplies the display
  (`1 - strength * smoothstep(radius, 1, d)`), which is range-safe: paper white and the
  peak scale together. In SDR the grade writes the target and the vignette still blends
  black over it (there is no display image to multiply); the SDR frame is unchanged.
  The client's `--render-module` + HDR fallback and the toggle refusal are gone: a pair
  change destroys and creates the app as before, and the running module stays loaded
  (its format-dependent programs are rebuilt) and redeclares for the new display spec;
  `declared_for` includes the encoding and the levels, so a levels change redeclares too.
  Six HDR `.dot` goldens are new (native HDR10 and scRGB with the full scene, and
  `default`/`post` for each); the ten SDR goldens are unchanged.
  Measured: `--hdr off` release captures are byte-identical to bb69261 for the native
  graph, `--render-module default`, `--render-module post` and both JSON graphs
  (`--map land --units 0 --camera 6000,6000,350,0.6,0.45`, baseline built in a worktree
  with its own `CARGO_TARGET_DIR`; all five compare equal with `cmp`). The default
  module's HDR10 readback equals the native graph's exactly — worst channel 0 PQ codes,
  0 of 64,000 pixels differ. The post grade, extracted from the built module and run
  before a real `post.encode` (paper white 203, peak 1000 so the encode does not clip):
  at display 1.5 the native encode decodes to 1.503 and the grade to
  `[1.720, 1.660, 1.562]` (the maths says `[1.725, 1.658, 1.559]`); at 2.0, 1.996 to
  `[2.303, 2.222, 2.093]` (`[2.307, 2.218, 2.085]`); a coloured `[1.8, 1.2, 0.9]`
  goes to `[2.160, 1.304, 0.858]` and `[2.4, 1.6, 1.2]` to `[2.887, 1.750, 1.158]`
  (in paper-white units; every channel within 0.008 of the maths, and the luminance is
  the input's through contrast and the tint). With the client's 361-nit peak, display
  values above 1.778 are above the display's peak and `post.encode` stops them there,
  as for the native graph. Under `AE_VK_VALIDATION=1`, all 0 errors and 0 warnings:
  `--render-module post --hdr hdr10 --exercise` for 10 s (480 frames, 9 recreates,
  9 bakes), the same with scRGB (490 frames, 9 recreates, 9 bakes), the `U` toggle path
  with the module for 13 s (5 recreates, 5 bakes — the module redeclares for each
  encoding), a 30 s HDR10 run with two real hot reloads of the post module (two source
  edits that changed its bytes: 4273 frames, 3 loads, 0 module errors), and the post
  JSON graph in HDR10 for 5 s (675 frames). 58 GPU tests pass with validation (3 new:
  the module's HDR10 frame against native, the HDR reload/vignette, the grade above
  paper white), 73 lib tests, 3 ABI tests (1 new), module 3 (1 new), golden 1 (16
  cases), graph_file 2; `cargo test --workspace` is clean. Not built: HDR captures
  (stage 5's line stands), benchmarks (stage 7).
- **Stage 7 is done** (2026-11-22); M13 is complete. `ae-client --bench` gained
  `--bench-output sdr|hdr10|scrgb` (the readback rendered in that encoding through
  `TerrainApp::with_display`, at fixed 203/361 signal nits so a run does not depend on the
  display) and `--bench-size WxH`. A non-SDR run's records are `gpu-<scene>-hdr10` or
  `gpu-<scene>-scrgb` (HDR10 has SDR's 4 B/px, so the workload info alone would not keep
  `bench-diff` from pairing it with an SDR record). The readback's `copy` and `host read` passes are reported
  (`pass/copy`, `pass/host read`, with the host bus's 50% `bench-diff` tolerance) but stay
  out of `gpu_total`, which therefore remains comparable with older records.
  Measured on the reference machine (RTX 3060 Ti, KWin Wayland; release; 300 frames after
  60 warm-up frames and at least 1 s; two runs per configuration; scenes `overview`, `army`,
  `battle` (2 explosions a frame) and `close`; medians over the scenes, with the largest
  between-run change in brackets):

  | 2560×1440 | SDR | HDR10 | scRGB |
  |---|---|---|---|
  | `pass/tonemap` | 62 µs (2%) | 77 µs (1%) | 78 µs (0%) |
  | `pass/encode` | — | 68 µs (3%) | 84 µs (0%) |
  | `pass/copy` | 661 µs (0.2–7%) | 662 µs (2%) | 1 325 µs (6%) |
  | `gpu_total` (`army`) | 1.41 ms | 1.50 ms (+6%) | 1.52 ms (+7%) |

  | 3840×1600 | SDR | HDR10 | scRGB |
  |---|---|---|---|
  | `pass/tonemap` | 108 µs (1%) | 128 µs (1%) | 128 µs (1%) |
  | `pass/encode` | — | 112 µs (0%) | 136 µs (1%) |
  | `pass/copy` | 1 101 µs (2%) | 1 088 µs (0.3%) | 2 342 µs (1–2%) |
  | `gpu_total` (`army`) | 2.13 ms | 2.27 ms (+7%) | 2.27 ms (+6%) |

  The HDR tail adds 1.6–8% of `gpu_total` across these scenes (1.6–4.3% in `battle`, whose
  particles dominate); HDR10 and scRGB totals are within run noise of each other. Bytes per
  frame: 1440p is 3,686,400 px, 14.75 MB at 4 B/px (SDR and HDR10) against 29.49 MB at
  8 B/px (scRGB); 1600p is 6,144,000 px, 24.58 against 49.15 MB. The copy moves twice that
  (the image is read and the buffer written): 44.6 GB/s at 1440p for all three encodings and
  42.0–45.2 GB/s at 1600p, so doubling the target's bytes doubles the copy time
  (661 → 1 325 µs at 1440p, 1 101 → 2 342 µs at 1600p). The encode is fill-bound on the
  target and scales with pixels (68 → 112 µs for HDR10 and 84 → 136 µs for scRGB at 1.67×
  the pixels).
  `bench/results/baseline` was re-recorded at 06fa4c4 with `AE_BENCH_MACHINE=rtx3060ti` and
  the default settings (SDR, 1280×720; both `ae-tool bench all` and `ae-client --bench all`),
  closing stage 1's TODO. `ae-tool bench-diff` against 2804be3 (the last pre-M13 commit,
  built in a worktree with its own `CARGO_TARGET_DIR`) flags 5 of 504 metrics: `pass/tonemap`
  +13.3% (`lights-low`, `orbit`) and +23.1% (`palette`) from the Lottes curve, verified in
  isolation (e.g. `army` 16.4 → 17.4 µs, `army-model-lights` 17.4 → 19.5 µs at 1280×720);
  `pass/water` 5.1 → 178.2 µs, the known bimodality in the M14 TODO (it flips on either
  binary); and `pass/units` in `army-model-lights` +37% in that one run, while three isolated
  repeats give 3.18–3.21 ms on the parent and 3.18–3.23 ms here. A full-suite timing is not
  stable enough for the light scenes: two full runs of the *same* binary, diffed against
  each other, flag 11 metrics, all `pass/terrain`/`gpu_total` in them (up to +215% on
  `lights-200`'s terrain, a GPU power-state effect), which is why the stage tables above come
  from repeated fixed-subset runs. `--hdr off` remains byte-identical to ba9600f: the two
  standard land captures (`--map land --units 0 --camera 6000,6000,350,0.6,0.45`, with and
  without `--explode 12 --capture-frames 10`) compare equal with `cmp`. 58 GPU tests pass
  with validation (unchanged), 73 lib tests, 3 ABI, module 3, golden 1 (16 cases),
  graph_file 2; `cargo test --workspace` is clean.
- **Fire covers the ground** (2026-11-22). In HDR10 a fireball looked transparent: the scorch
  mark and a fox behind it showed through. Fire and flash were purely additive (alpha 0), so
  nothing behind them was ever hidden; SDR's clip at 1.0 turned the sum into a flat white disc,
  HDR's clip at the peak (361 / 203 = 1.78× paper white on the reference panel) kept the
  ground's variation, and the scorch mark had faded in fully after 0.4 s while the fire burns
  0.35–0.9 s. Two changes:
  - `EffectDef::cover` (0..1 of the opacity, `#[serde(default)]` 0, emissive effects only):
    an emissive particle's alpha. Fire 0.5, flash 0.3 (`assets/effects.json`). The glow
    classifier no longer reads alpha 0 as emissive: the flag is the third component of the
    particle's depth varying (a separate flat varying draws a performance warning from the
    layer in every pass that does not read it) and `PackedPuff.ext.w` for the packets; the
    moments blend counts an emissive particle's cover as black media.
  - `Decal::scorch` (and so every scar) fades in over `SCORCH_FADE_IN`, 1 s (was 0.4 s).

  Measured by `explosion_fire_covers_the_ground` (flat ground at 320×240, camera 80 m at pitch
  0.9, one scale-1 explosion's flash and 24 fire puffs, their emission and lights off so only
  what they cover shows, half-resolution sorted blend, bloom off): the share of the ground
  left in a 6 px disc at the burst is 0.030 at 0.10 s, 0.102 at 0.30 s and 0.731 at 0.60 s
  (the fire has risen and faded; the decal's fade-in takes over), within 20 px 0.619, 0.603
  and 0.860. With cover 0 it is 1.000. Fire 0.8 would give 0.004 / 0.026 / 0.603; 0.5 keeps
  the fireball's rim translucent. 58 GPU tests pass with validation (one new), 68 lib tests,
  golden 1; a 3 s HDR10 window with `--explode 6` reports 0 errors, 0 warnings. Not yet
  looked at on the panel.
- Not in M13: HDR screenshots and captures (they stay 8-bit sRGB); UI composition (M8,
  which should draw into `display` at paper white); HDR on X11; per-display ICC profiles;
  dynamic HDR metadata.

### M14 — Unit scripts (done)

What a unit does with its model in a given situation: choose, blend and hold clips; turn joints;
aim (possibly a sequence: take the rifle off the back, turn the body, then aim); fire with a
muzzle flash, recoil, particles, sound; deploy; die. An FSM per unit with coroutines and a
scheduler, after Recoil's unit scripts (`RecoilEngine/rts/Sim/Units/Scripts`: callins
`Create`, `StartMoving`, `StopMoving`, `AimWeapon`, `FireWeapon`, `Killed`, …; threads with
`Sleep`, `WaitForTurn`, signal masks; engine-side `Move`/`Turn`/`Spin` of pieces at a speed).
Replaces the client's `--clip`.

Decided with the user (2026-11-16):
- **Scripts are sim (synced)**, as in Recoil. A sequence like the rifle one is gameplay (the
  shot waits for it), and a pose that only the client knows cannot be blended with script-driven
  joints, nor checked against bounding and collision volumes. Running scripts outside the sim
  (on the view) stays a maybe for later; the script API should not depend on where it runs.
- Scripts are written in Rust (or anything that compiles to WASM), in the game's sim module. **No
  custom bytecode.**
- **One global scheduler**, not one per script, so woken coroutines run in parallel.
- `Sleep` takes milliseconds, so scripts do not depend on the tick rate (chosen once per engine
  start): `ceil(ms × rate / 1000)` ticks.
- Clip play modes: loop, ping-pong, once (in the M11 path now, `ae_model::pose::PlayMode`;
  carried over).
- A death sequence is a must: a killed unit stays in the sim, not targetable and not colliding,
  until its `Killed` script ends (with a cap), then it is removed (or leaves a corpse).

Design:
- **Animation channels are synced columns; the engine animates.** `Turn(joint, axis, angle,
  speed)` and friends only set targets. Per unit: clip layers and joint tweens (turn, move, spin
  to a target at a speed), in fixed-size columns (a small, per-game maximum of layers and
  tweens). A native ticker advances them every tick without calling the script (the **fast
  path**: a unit that only plays clips or tweens never runs script code) and wakes coroutines
  waiting on them. A clip's speed can follow the unit's ground speed (no foot sliding).
- **Blending and partial override** (decided with the user, 2026-11-16): a unit runs and aims
  at the same time, the legs from a clip, the upper body from another clip plus procedural
  turns. The pose is built per joint, in local space (translation and scale lerp, rotation
  nlerp on one hemisphere), from an ordered stack:
  - **layers**, each a clip with a play mode, speed, start tick and a **weight**. A layer is
    one of:
    - *blend*: mixed with the layers below by its weight (cross-fades: walk to run, idle to
      walk; or two clips mixed by a parameter such as ground speed);
    - *override*: replaces the layers below on its **joint mask** (by its weight);
    - *additive*: adds its clip's change from the clip's reference pose (recoil kick,
      breathing, a flinch on a hit).
  - **joint masks**, named per model: a joint and its descendants (e.g. "upper body" from the
    spine up), optionally with a weight per joint (a spine twist spread over three spine joints).
    Built from the model's joint names at load; a layer or tween without a mask covers the whole
    model.
  - **weights fade**: `blend_in` / `blend_out` times move a layer's weight to its target in the
    ticker (no script call), and a layer at weight 0 after `blend_out` is removed.
  - **manual joint channels: a bone is either manual or clipped** (decided with the user,
    2026-11-16; replaces "tweens on top, overriding or additive"). Turn, spin, move and scale
    on a bone knock the clips out of that bone, and the other way round. Exclusion is per
    bone: its children still take their clips (a turret turn under a clipped hull; a spine turn
    with clipped arms). No additive turns and no turns spread over a mask; aim-while-running is
    a locomotion layer on a lower-body mask plus manual turns above it.
    - Entries are found by bone, not by slot: the next turn or spin on a bone replaces its
      rotation entry (Recoil did it per axis), a move its translation entry, a scale its
      scale entry. Channels a manual bone has no entry for hold the rest pose.
    - A turn is axis/angle with a speed, acceleration and deceleration (a trapezoid speed
      profile). Inside, the entry holds the current and target rotations as quaternions,
      never sign-normalised: the target is `(cos θ/2, sin θ/2 · axis)` and the sign of
      `dot(current, target)` picks the arc (positive the short way, negative the long way),
      so a turn by 270° goes the long way. One turn covers less than a full revolution; more
      is a spin (axis, rate, acceleration; `stop_spin` decelerates to rest). Move and scale go
      along a straight line at a speed with the same profile.
    - Axes are given in the unit's frame (`Axis::UP`, `FORWARD`, `RIGHT`) and converted to the
      bone's frame through its rest rotation at load (glTF bone frames are arbitrary, unlike
      Recoil's S3O pieces): the bone turns about that axis as seen in the rest pose. Escape
      hatches `Axis::model(v)`, `Axis::bone(v)`. Helpers: `deg`, `turn_by` (relative), `spin`,
      `stop_spin`, `turned` / `spun_up` (WaitForTurn). No heading/pitch helpers (decided with
      the user: on a per-bone basis, and for a tilted unit, they are hard to define sanely; it
      was a big mess in Recoil). A client debug view draws each bone's unit-frame axes.
    - My defaults, not yet confirmed: a turn on a bone a clip was driving starts from that
      bone's current clip value (no pop, as Recoil's Turn starts from the current angle);
      a layer's clip takes back the bones it animates within its mask when it is played, its
      fade-in starting from the manual pose being dropped is not attempted (a pop, for now);
      an additive layer (a recoil kick, breathing) does not evict manual bones and is not
      applied to them.
  - Sketch of the script side (names to settle):

    ```rust
    let anim = unit.anim();
    anim.play(RUN, Layer::BASE).looping().speed_from_ground().mask(LOWER_BODY);
    anim.play(AIM_RIFLE, Layer(1)).mask(UPPER_BODY).blend_in(ms(200));
    anim.turn(SPINE, Axis::UP, a, deg_per_s(180)).accel(deg_per_s2(720));  // SPINE leaves the clips
    anim.turn(GUN_ARM, Axis::RIGHT, b, deg_per_s(120));
    anim.turned(SPINE).await;                 // WaitForTurn
    anim.play(RECOIL, Layer(2)).additive().once();
    ```

  - The order is fixed (clip layers by index, then manual bones), so the result is the same on
    every machine and in the sim's on-demand queries.
- **The pose is a pure function of the channels and the tick**, in strict f32 (the determinism
  rules: nlerp, no FMA, `libm` for the trig of angle targets), evaluated on the CPU:
  - by the sim, **on demand**: a script asking where a joint is (a muzzle, a foot on the ground).
    Clips are kept on the CPU (no GPU baking),
    and the headless sim loads models without textures;
  - by the client, for every unit in view, from the channel columns in the view (same code, same
    result); the GPU gets each joint's local keys and builds the palette (see "Joint keys"
    below). The cull sphere comes from the pose (or the model's reach over its clips and tween
    limits).
- **Coroutines without bytecode: plain Rust `async` scripts** (decided with the user,
  2026-11-16). A suspended coroutine must survive save→load and be the same at any worker count:
  - each unit's future lives in a fixed slot of a host-owned deterministic arena in the shared
    memory (stable address, so `Pin` holds; the slot size is the script's `size_of` future);
  - no heap across an `await`: per-worker arenas are reset each tick and poisoned in dev builds,
    so a violation shows up at once;
  - a save stores the slot arena as a blob next to the columns; it loads only into the same
    module build (the save header already names the module hash). Late join stays a
    fast-forward from the command log.
  - Not chosen: a proc macro compiling scripts into plain-data state enums saved by the schema
    (saves would survive a rebuild, but only a subset of Rust and much more work).
- **Scheduler and parallelism.** A global wake queue keyed by (due tick, entity): timers,
  awaited tweens and clips, callins (events from the sim systems: started or stopped moving,
  aim request, fired, hit, killed). Each tick, woken coroutines run in fixed row ranges on the
  workers (the sim's usual rule, so the result never depends on worker count). A coroutine
  writes only its own unit (its components and channels); everything else goes through commands
  and events, applied in key order at the layer's sync point.
- **Queries.** Recoil let a script read any sim data. Here: its own unit's components directly;
  other entities through a read-only view of the state at the start of the script phase (by
  entity id), the spatial service, and joint positions through the pose function. Random access
  is slower than column scans, so this is for scripts' occasional questions, not per-tick loops
  over many units.
- **Effects** (particles, lights, sound) are events emitted at a joint, carried to the view and
  started at the drawn joint.
- Numbers to hold to (`army-fox`: 10 000 Foxes, 24 joints): 240 000 joint poses per tick on
  the client to evaluate, at worst 240 000 keys of 48 bytes to upload (11.5 MB a tick, about
  350 MB/s at 30 Hz; Fox clips are keyed at 24/s, so a running Fox breaks its lines often and
  saves little), against the M11 GPU pose pass (0.31 ms). To re-measure with step 3. If
  missed: no posing off screen and out of the shadows, distant units every n ticks.
- Aiming is by joint turns and clips only (decided with the user, 2026-11-16); look-at / IK on
  a joint chain is a pie-in-the-sky TODO under Later improvements.
- **Aiming, the script side** (requested by the user, 2026-11-16; the weapons system is designed
  later, so its side here is only what aiming needs). Recoil had `AimFromWeapon` and
  `QueryWeapon` (queries: the bone aim is measured from, and the bone projectiles leave from)
  and the callin `AimWeapon(heading, pitch)`. Heading and pitch go (they are ill-defined per
  bone and on a tilted unit); the rest maps as follows:
  - **Aim-from and fire-from bones are fields the script writes** (per weapon, in a weapon
    component), not callins: the engine reads them with no module call, and a script
    alternates barrels by writing the fire-from field after each shot. The engine finds their
    world positions on demand by the pose function (the unit's transform times the bone's
    model-space matrix at that tick): where the aim direction is measured from, and where
    projectiles and muzzle effects start.
  - **The aim callin gets a world-space unit vector**, from the aim-from bone towards the
    target (the way the gun must point), not angles. It comes again while the target moves
    (Recoil re-called `AimWeapon` every few frames). The script turns bones, awaits them, and
    says the weapon is aimed (Recoil's `AimWeapon` returning true): a weapon fires only then.
  - **Helpers** to get from that vector to a turn:
    - `unit.to_unit(dir)`: world to the unit's frame, by its full orientation (tilt
      included).
    - `anim.dir_in(bone, d)`: a unit-frame direction in `bone`'s own (rest) frame, with the
      bone's parents **where they are going**: a manual parent at its turn's target, a clipped
      one at the clips' value this tick. So after turning a turret, the barrel's direction is
      already against the turned turret, and both joints turn at once. This evaluates the
      pose function on the unit's channels: a host import (pure, so the same on every peer
      and worker).
    - `aim_angle(axis, pointing, d)`: the angle about one bone axis that brings `pointing`
      closest to `d` (both projected onto the plane across the axis; one `atan2`). For a
      turret about its up and a barrel about its right. `turn_toward(bone, pointing, d)`:
      the shortest rotation, for a single free joint (a head looking).
    - `pointing` is the bone's rest forward (the unit's `FORWARD` at rest) unless the model
      names another (the per-model content file, next to the masks).
    - Turns from aiming take the short way from where the bone is (a `short()` option on
      `turn`: the target's sign set by the current rotation), so tracking a target round the
      back does not swing the long way.
  - Sketch:

    ```rust
    async fn aim(unit: &mut Unit, weapon: usize, dir: Vec3) -> bool {
        let d = unit.to_unit(dir);
        let anim = unit.anim();
        let yaw = aim_angle(Axis::UP, Axis::FORWARD, anim.dir_in(TURRET, d));
        anim.turn(TURRET, Axis::UP, yaw, deg_per_s(90)).short().ramp(deg_per_s2(360));
        let up = aim_angle(Axis::RIGHT, Axis::FORWARD, anim.dir_in(BARREL, d));
        anim.turn(BARREL, Axis::RIGHT, up, deg_per_s(60)).short();
        anim.turned(TURRET).await;
        anim.turned(BARREL).await;
        true
    }
    ```

  - Parents that clips move (a spine while running) shift the aim after it is solved; the
    next aim call corrects it. Exact aim keeps the aim chain manual (a turret on a hull).
- No per-joint collision volumes in the sim (decided with the user, 2026-11-16): a skinned mesh
  does not split well into per-joint volumes. Units keep their one volume; the pose's reach
  stays within it (the cull sphere already covers every clip frame), and joint positions are
  for scripts' aiming and effects only.
- Verification: a scripted test unit (walk, stop, a multi-step aim while running: an upper-body
  override plus manual turns on bones the clips leave alone; fire with a flash at the muzzle; die holding the last frame) in a GPU test; save→load→continue with coroutines
  suspended; digests equal at 1/2/4/8 workers; `army-fox` with scripts against the M11 numbers.
  Save/load does not exist yet (M9): the save→load check waits for it.
- Steps: (1) the pose evaluator; (2) channel components and the native ticker, driven by a
  plain game system; (3) the client poses on the CPU from the view, `--clip` goes; (4) a
  coroutine spike (a future per unit, resumed on another worker, digests at 1/2/4/8 workers; done);
  (5) the script API and callins; (6) the death sequence and the test unit.
- **Joint keys** (step 3, decided with the user, 2026-11-16; replaces the per-unit palette
  slots of cf2acf2):
  - The GPU gets **local** joint poses, not matrices: per joint two keys of 48 bytes,
    `(pos.xyz, tick) (rotation quaternion) (scale.xyz, spare)`, each tagged with its tick. Local
    translation, rotation and scale move along lines between keys (nlerp on the rotation);
    globals do not, so the GPU builds the hierarchy and the palette (a compute pass in place of
    the M11 pose pass).
  - **Extrapolation along the line.** The GPU draws a joint at the drawn time on the line
    through its two keys, going past the newer key when needed. Each tick the CPU poses the
    joint and checks it against that line (a render tolerance); only a joint that leaves its
    line is uploaded. Units are drawn one tick behind (between N-1 and N), so the CPU knows N
    before it is drawn: no misprediction pop. On a break at N the keys become (N-1, N), two
    writes, unless the newer key is already N-1 (one write, over the older key): the drawn
    span must lie on the new line.
  - **Spins carry their rate** (axis and angular speed in the key's spare lanes, or a flag):
    two keys a tick apart cannot show more than half a turn a tick, and a constant spin then
    costs no uploads at all.
  - **Clips keep their original keys**: no resampling at 60 fps, so a linear clip between
    keys is on the line (hand-keyed and sparse clips gain most; Fox clips, at 24 keys/s,
    little).
  - **Unchanged units are not posed at all**: the pose is a pure function of the channels, so
    a unit whose `Anim` bytes are the same as at its last pose keeps its keys. Extrapolation
    saves uploads; this saves the CPU posing.
  - Measure first: the CPU cost of 240 000 joints a tick and the writes into host-visible
    memory are likelier limits than PCIe.
  - Step 3 poses every unit the view shows (line of sight). A coarse CPU frustum test comes only
    if the numbers ask for it.
- Progress:
  - Step 1, the pose evaluator — done (2026-11-16). `ae_model::anim`: `Channels` (4 layers of
    28 bytes, 8 tweens of 20; 272 bytes a unit), `Rig` (a model's bones, joints, clips resampled
    at 60 fps in its own arithmetic, named masks), `Rig::advance` (the ticker: fades, phases,
    play modes, ground speed, tweens the short way round) and `Rig::pose`/`globals`/`palette`
    (3x4 rows). Scalar f32 and `libm`, no glam. Blend and override are one kind (a blend on a
    mask is the override); additive adds the change from the clip's first frame. Tween over the
    rest pose or additive, on a bone or a mask by its weights. Tests: the glam path's palettes
    on the test model and on every Fox clip (1e-4 relative), masks, weights, additive, the
    ticker, tweens, repeatable bits. Clips are numbered from 1 (0: an empty layer), so all
    zeros is nothing playing.
  - Step 2, channel columns and the ticker — done (2026-11-16). Engine component `Anim`
    (`ae_abi::engine::ANIM`; `ae_sdk::anim`, feature `anim`): the model's id and the channels
    by field (280 bytes), viewed in line of sight, with a builder (`play(..).per_metre(..)
    .blend_in(ms)`, `stop(layer, ms)`, `turn(..).additive()`, `spin`, `move_to`,
    `tween_done`, `ended`). Name lookups: host plugins publish `(scope, name, value)`
    (`HostPlugin::names`), modules ask with the new import `ae_lookup`; `ae_sdk::anim::{clip,
    bone, mask}` by the model's name. Host system `anim` (`ae_services::anim::AnimPlugin`,
    from `models/*.aemodel` in the content, wired into ae-headless) advances every unit by
    `Rig::advance` with its ground speed. Test game `games/scripted`: Foxes walk and stand,
    a plain system picks the clips and turns the head; test `ae_services/tests/anim.rs`
    (layers, fades, clearing, tweens; digests equal at 1/2/4/8 workers). The ticker runs on
    the coordinating thread (rows are independent: a parallel split is easy if it shows).
    Not yet: masks from content (a mask file per model).
  - Manual joints — done (2026-11-16). Tweens replaced by `ae_model::anim::Manual` (52 bytes:
    bone, kind, flags, value and target as quaternion or xyz, top speed, accel, decel, rate);
    `Channels` 528 bytes, `Anim` 536. Kinds turn, spin, move, scale; one rotation, one move
    and one scale entry per bone. The SDK writes the command (`PENDING`; `FRESH` for a new
    entry); `Rig::advance` turns it into the bone's terms (model-frame axes through the
    bone's rest rotation; a fresh entry starts from the clips' value, on the rest pose's
    side), then steps it (great arc as signed, the trapezoid by accel/decel; a spin stays on
    the rest side). `play` sets `layer_flags::NEW`; the ticker then clears entries (given
    before that tick) on the bones the clip animates within its mask, additive clips
    excepted. SDK: `turn`, `turn_by`, `spin`, `stop_spin`, `move_to`,
    `scale_to`, `release`, `turned` / `moved` / `scaled`, `is_manual`; `.accel`, `.decel`,
    `.ramp`; `Axis::{UP, FORWARD, RIGHT, model, bone}`, `deg`. Test game: the head turned
    while standing, turned back and released when walking. Not yet: the client debug view
    of bone axes; keeping clips' original keys (with step 3).
  - Aiming helpers — done (2026-11-16). `Rig::dir_in` (the direction as a bone sees it, in
    its turns' frame, with the parents where they are going: a pending or moving turn at its
    target, a clipped parent at its clips' value); `manual_flags::SHORT` (`.short()`: the
    target's sign set by the current rotation). Generic pure host queries: `HostPlugin::
    queries`/`query` and the import `ae_query(op, in, in_len, out, out_len)` (`ae_abi::query`);
    the anim plugin answers `anim:dir_in`. SDK: `Anim::dir_in`, `turn_toward` (shortest, for
    one free joint; short), `aim_angle(axis, pointing, dir)`; `libm` under feature `anim`.
    Test game: a standing Fox looks once to its front left through the import. Not yet
    (with step 5 and the weapons): the aim callin with the world direction, `to_unit` (the
    unit's orientation), the aim-from / fire-from fields and their world positions, the
    pointing axis from the per-model content file.
  - Step 3, first cut — done (2026-11-16): correct first, fast next. The client runs the
    animation service with the `--model` models (named by the file's lower-case stem) and the
    content's; after every tick it reads the `Anim` column (`Runtime::each_row`) and poses each
    unit drawn with the model its `Anim` names (`bins/ae-client/src/poser.rs`, `Rig::pose`). The
    stream carries joint keys (`ae_model::anim::Key`: tick as a `u32`; `on_line`,
    `same_side`), two per bone, the unit's pose at the last tick and this one; attribute `pose`
    replaces `clip`/`clip_time`. `units.pose` evaluates the line at the drawn tick (integer
    tick difference), walks the hierarchy, applies the inverse binds; the GPU-baked clips are
    gone, `--clip` is gone. Pass and resource names unchanged (graphs untouched). Bench scenes
    `army-fox`/`near-fox` now run the `scripted` game (decided by me, not yet confirmed: the
    crossing game has no `Anim`, and giving it one would touch every crossing test and
    digest): 10 000 Foxes on a 12 m grid under the army camera (game parameter: grid step and
    corner). Tests: `units_pose_models` against `on_line` + `Rig::palette` (on the newer key
    and past it), `streams_carry_poses`; 27 GPU tests pass, validation clean, no golden
    changed. Measured: `units pose` 0.39 ms (27 bones; 0.31 ms baked), CPU posing 18.8 ms a
    tick on one thread, 540 000 keys (26 MB) a stream; the upload cost is not measured (the
    bench publishes one stream; live, every tick's keys are copied into each frame slot that
    draws it, about 1.5 GB/s of host-visible writes at 30 Hz: commit B's bench needs a fresh
    tick every frame or two). Next: posing in parallel, uploading
    only bones that leave their line (stable key slots per unit, writes carried over skipped
    streams), skipping unchanged units, spins by rate; then clips' original keys. Not yet:
    observer views (no `Anim` in view tables), cull spheres for manual joints.
  - Step 3, joint key lines — done (2026-11-17). Posing in parallel (rayon, by slot). A posed
    unit keeps a slot in a key table (two keys per bone of the largest model) while it stays
    posed; each bone is checked against its line (`ae_model::anim::within`, `Tolerance`: 1e-3
    rad, 1e-3 scale, 1e-3 of the model's reach); off it: keys at its last pose and this one, or
    one write over the older key when the newer is the last tick's; a new unit gets both keys
    at its pose; an unchanged `Anim` is not posed again (still checked). Streams carry writes
    (`units::KeyWrites`); `UnitFeed` keeps the batches until the renderer takes them, each key
    once at its newest value (`take`); a reader that missed writes gets the feed to ask for the
    whole table (`wants_whole`, the poser writes its mirror); `publish_reusing` hands taken
    batches' memory back to the poser. The renderer keeps one
    device-local table, stages each frame's writes per slot and scatters them at the head of
    `units.pose` (`units_keys.comp`, barriers against earlier frames' reads); a frame dropped
    after staging makes the next take ask for the whole table. Bench `live-fox` (a tick every
    second frame, in the warm-up and measured frames only). Tests: `feed_hands_out_key_writes`,
    `streams_carry_poses` (one and two writes, on the line, skipped tick, unchanged, the whole
    table on request, slot reuse), `units_pose_models` (a stale whole table, then writes).
    Measured (`live-fox`): CPU posing 18.8 → 6.5 ms, 154 000 keys a tick (28%, 7.4 MB), the feed
    keeping them 4 µs (sim thread), upload 1.1 ms (render thread), `units pose` 0.43 ms with the
    scatter. Validation (sync included) clean on `live-fox`. Posing is memory bound
    from about four threads (the 26 MB key mirror and last poses read each tick). Next: spins by
    their rate (with a GPU test of keys stored newer first, as one-write breaks leave them);
    clips' original keys (Fox clips resampled at 60 fps break most lines every tick); then
    regenerate the `gpu-*-fox` baselines (and a first `gpu-live-fox`). Not run yet: the
    windowed client with the delta keys (the offscreen `live-fox` only).
  - Hybrid animation, phase 3 (clips on the GPU) — done (2026-11-17;
    `docs/hybrid-animation.md`). It supersedes the joint keys: spins by rate and clips' original
    keys are dropped (the GPU samples the sim's uniform 60/s bake). The client packs each posed
    unit's `Anim` into an animation record (`units::RECORD_CELLS`, 15 16-byte cells: layers'
    clip, mask, mode, kind, weight, phase; shown manual entries' bone, kind, value), two per slot,
    each stamped with its tick; a tick writes one record over the older (its changed cells), or
    none when it matches the newer (stamping the newer the last tick first when it is older).
    `KeyWrites` became `AnimWrites` (16-byte cells), the feed and the scatter
    (`units_anim_writes.comp`) unchanged in kind. The models' animation table carries each rig's
    bake (`Rig::clip_table`), masks and rest transforms (`UnitsSetup::rigs`: the sim's rig per
    class; none: `Rig::new` of the model, which the sim's are while masks are not from content);
    `units_pose.comp` evaluates both records as `Rig::pose` does and lerps them at the drawn tick
    (held at either end). Tests: `units_pose_models` against `Rig::pose` (play modes, a wrap,
    blended, weighted, masked and additive layers, manual turns/moves/scales, a fresh entry,
    newer-first records, opposite hemispheres; checked to fail on two shader mutations),
    `streams_carry_poses`, `feed_hands_out_table_writes`. Measured (`live-fox`): CPU 6.5 →
    1.3–1.8 ms a tick (reading the `Anim` rows and packing; no bone evaluated), 154 000 keys
    (7.4 MB) → 28 500 cells (0.57 MB) a tick, upload 1.1 → 0.12 ms, `units pose` 0.43 → 0.37 ms;
    validation clean. Not done from the proposal (each needs a decision): phase 0's separate
    ticker bench (done 2026-11-18, below), phase 1 (instance columns once a tick), phase 2 (the
    ticker's copies, wrap, parallel rows: done 2026-11-18 but integer phases, which re-pin
    digests), phase 4 (a synced facing for aim and fire,
    a schema change), phase 5 (`Bounds` and the callout, a schema change; pose after the cull),
    phase 6 (analytic phases). Not run yet: the windowed client.
    Then (2026-11-17): the joint key helpers removed from `ae_model::anim`; the renderer poses
    with the sim's rigs (`SimOptions::rigs` makes them for both, so content masks reach the
    GPU); a unit with a manual joint shown is culled with a sphere covering any turn
    (`ae_model::pose::turned_reach`, `models::turned_sphere`; manual moves and scales not
    bounded). Phase 1 measured and not done: each tick's instance columns are copied once per
    frame slot that draws it (twice at 60 fps, 30 Hz), 0.055 ms a copy on the render thread
    (`live-fox`); copying once would save about 0.05 ms a tick, against a device-local table,
    a GPU copy and barrier, and changed graph declarations.
  - Bounds — done (2026-11-17). `Rig::bounds(ch)`: the box of the mesh posed by the channels
    (`Rig::pose`, `globals`, `palette`, then every distinct skinned vertex: its joints'
    matrices blended by weight in joint order, the position through the blend; strict scalar
    f32), in model space. The anim plugin answers `anim:bounds` (input the `Anim`; out min, max;
    zeros for a model it does not have). SDK: component `Bounds { min, max }` (engine id
    `…000F`), `Anim::bounds()`, `Anim::update_bounds(&mut Bounds)`: on demand, synced, no
    per-tick cost; pending commands are not applied (measure after `host(anim)` to see them).
    Test game: units spawn with their first pose's bounds and are measured once a cycle after
    the service. Fox: 2.8 µs a call (1728 vertices). Tests: the arm model's exact boxes (rest,
    a clip, a manual turn, a pending one ignored), the Fox's box against the glam skinning path
    (every clip at three times, a head turn; tight on every face), the query's bytes, the game's
    `Bounds` rows (this tick's pose, the first pose, the 1/2/4/8-worker digests). Not done: the
    catalogue spawner does not fill `Bounds` (no def has an `Anim` yet); the renderer does not
    use `Bounds`.
  - Ticker, pack and cull — done (2026-11-18).
    - Bench `anim` (`ae-tool bench anim`): the ticker's rows (`ae_services::anim::Advance`) on
      seeded channels of a 27-bone model, 10k and 50k units, 1 and N threads; a digest of the
      channels after 90 ticks, equal at both thread counts.
    - Ticker (phase 2 less integer phases): `start_manual` copies only with a command pending,
      `wrap` skips `floorf` in range, idle units skipped, `channels()` built in place, rows over
      the world's workers. Digests unchanged (bit-identical). 10k: 0.885 → 0.653 ms (1 thread),
      0.150 ms (8); 50k: 4.39 → 3.27 ms, 0.65 ms.
    - Pack (`live-fox` `cpu_anim_pack` 1.44 → 0.9–1.1 ms; the 0.3 ms target not met): the stream
      borrows the `Anim` column (`Runtime::chunks`: 0.38 → 0.013 ms); the poser packs blocks of
      512 slots in parallel and keeps its scratch (about 0.6 ms, bound by memory); the rest is
      the stream's other rows. New metrics `cpu_anim_pack_read`, `cpu_anim_pack_poser`. Next
      lever: a smaller `Anim` for the renderer to read (a schema change, not decided).
    - Cull: a unit's manual joints shown are its pose attribute's `POSE_MANUAL` bit (set by the
      poser from the slot's two records, masked off by the pose pass), so the cull no longer
      reads the animation table (it depended on `record_pose`'s barrier). `units cull` 9.7 →
      7.3 µs. `units_pose_models` fails without the bit.
    - The fox baselines re-taken at cdd4196 (`bench-diff` of two later runs: 82 metrics
      unchanged). eaa0fa7's `gpu_total` rise (0.3–0.4 ms) was not the cull's (about 3 µs):
      about half of `live-fox`'s and `near-fox`'s was `pass/water` going from 3–4 to about 180
      µs (the baseline before had `army-fox` at 174 µs already: two modes, about 180 µs in
      every run since); the rest, and all of `army-fox`'s, is not explained. The fox scenes
      include the game's bounds calls (about 67 a tick, 0.19 ms of sim time).
  - Step 4, coroutine spike — done (2026-11-19). The design holds: plain `async fn` scripts,
    resumed on any worker, give the same result at any worker count.
    - SDK `ae_sdk::script` (feature `script`): the module declares a slot arena
      (`script_slots!(slot_bytes, slots)`, data record `script.slots`); the runtime claims it in
      the shared memory, zeroes it for each world and publishes it (`ae_lookup` scope
      `script`). A unit's slot is its entity index (no allocation, the same at any worker
      count). Component `Script { state, polls, due, size, … }` (engine id `…0010`).
    - `script::resume(run, script)` runs in an ordinary parallel system over the `Script` rows
      (the fixed work ranges): a new row's future is written into its slot, a due row is polled
      once (noop waker), a finished one is dropped and its slot zeroed. `Unit` reads and writes
      the polled row (`get`, `set`, `update` with a closure, so no borrow lasts across an
      `await`) through a per-instance poll context; `sleep_ticks`, `next_tick` set the wake
      tick; a `Pending` poll that set none traps (it awaited something not the engine's).
    - No heap across an `await`: `ScriptAlloc`, the module's global allocator, gives a poll
      memory from its instance's bump arena (1 MiB, taken from the guest heap once per
      instance, not host-claimed), reset after every poll (stricter than per tick); freeing or
      growing a block from an earlier poll traps (`heap_survived_an_await`, named in the trap's
      backtrace); feature `script-checks` also poisons the arena on reset (guests always build
      release, so not `debug_assertions`). Outside polls it is the system allocator.
    - Test `ae_sim/tests/coroutines.rs` on `games/coro`: 3750 units (a quarter joining at tick
      40), 200 ticks, `range_rows` 128; each script sleeps 1–9 ticks per round, awaits a nested
      `async fn` tick by tick, uses the heap inside a poll, spawns from a resumed poll, keeps
      locals across awaits. Digests equal at 8/1/2/4 workers, and so is the whole slot arena's
      hash at two ticks mid-run (the suspended futures' bytes, what a save would store: no
      stray padding seen); of the polls, about 40% at 2 workers, 60% at 4 and 70% at 8 ran on
      another instance than the poll before; a future is 152 bytes. A `Vec` kept across an `await` reads back as poison, and
      dropping it traps.
    - Not done, for step 5: the global wake queue (every `Script` row is visited for its wake
      tick; visiting only woken units needs runs over rows across tables, an ABI change, or
      `Awake` tags by commands); callins; waits on the channels (`turned`, clips); `sleep` in
      milliseconds (the tick rate is only the anim service's `tick_seconds` today); one script
      per module (`resume` must get the same function every time; a type check is not done);
      the slot size checked at run time, not from the future's type; a unit despawned
      mid-script leaves its future in the slot (overwritten, never dropped, when the index is
      reused: harmless while futures own no heap); save→load of the arena waits for M9.
    - Slot = entity index makes the arena as large as the highest index times the slot size,
      counting entities with no script (sparks here, projectiles later): 100k entities at 512
      bytes are about 51 MB. A slot allocator (serial, or at the command apply) fixes it.
    - The slot arena's equal hashes are observed, not guaranteed: a new future is copied into
      its slot with whatever its padding held on the making instance's stack. If they ever
      differ, look there first, not at the sim's determinism.
  - Step 5, part 1: callins, races, waits — done (2026-11-19).
    - Several things at once in one unit without more futures: `script::join` (both) and
      `race` (the first; the other is dropped where it waits: Recoil's `Signal` killing a
      thread), no heap. `race(look_around(u), u.callin(STARTED_MOVING))`.
    - Callins: engine component `Callins { pending }` (`…0011`), bits of `script::callin`
      (`STARTED_MOVING`, `STOPPED_MOVING`, `AIM`, `FIRED`, `HIT`, `KILLED`; `GAME` and up the
      game's), posted by whatever system writes the unit's row (the one moving it; events
      such as a hit applied to their target's row by a system, as skirmish's damage is).
      `u.callin(kinds).await` returns the kinds that came and takes them; `Script::waits` (in
      place of `reserved`) holds what the script waits for. A row is polled if its wake tick
      has come or a pending callin is one it waits for; `resume` clears the pending bits it
      sees, so callins nobody waits for are dropped (decided by me, not yet confirmed: state
      to check later belongs in components). A unit waiting only for callins has `due`
      `u64::MAX` and is not polled. Not the global wake queue: rows are still visited.
    - Waits: `u.sleep(ms)` (`ceil(ms × rate / 1000)` ticks); the rate is the new
      `RuntimeConfig::tick_hz` (default 30), published as `ae_abi::sim::TICK_HZ` and in
      `HostInit::tick_hz`; the anim plugin checks its tick length against it. `u.until(f)`
      (checked each tick), and with `anim`: `u.turned(bone)`, `u.moved(bone)`,
      `u.ended(layer)` (a turn or play set in the poll is not done in it). `u.param()`.
    - Step 4 leftovers: a slot starts with a 16-byte header (owner, the future type's tag,
      its drop function), so a new script on a slot drops what a unit despawned mid-script
      left there, and resuming a unit with another future type traps (several script types
      per module are fine, one per unit). The slot size comes from the futures' types:
      `script_slots!(slots, unit, ...)` lists the script functions.
    - Test `ae_services/tests/scripts.rs` on the new game `games/puppet` (Foxes walk and
      stand as in `scripted`, but a script plays the clips and turns the head, posted
      start/stop callins): every posted callin handled; looks finished and cut by walking;
      `sleep(ms)` exact; no turn over in its poll; about 27% of unit-ticks polled; digests
      equal at 8/1/2/4 workers; units despawned mid-script and new ones on their indices
      (254 reused), equal at 8 and 1. Coro's digest changed (the `Script` and slot layouts).
    - Not done then: aiming (below); queries of other units; effects at joints; nothing
      engine-side posts callins yet (nav could post the moves).
  - Step 5, part 2: orientation and aiming — done (2026-11-19).
    - **A synced orientation** (an engine component, synced and saved; hybrid phase 4;
      called `Facing` until step 6's A0): `Orientation { rot }` (`…0012`, `ae_sdk::aim`), a
      unit quaternion from the unit's frame (forward +x, up +y, right +z) to the world's
      (nav x, up, nav y: the renderer's frame, so the identity faces +x as the renderer's
      heading (1, 0) does). A quaternion, not heading and pitch (tilt allowed).
      `Orientation::along(dx, dy)`, `then` (a further turn in the unit's frame), `to_unit`,
      `to_world`; `anim::rotation(axis, angle)`. Whoever places the unit writes it (the
      game; nav does not yet). The renderer still draws the heading from the velocity, not
      from `Orientation`: the client's capture is one query over all its components, so
      `Orientation` must be read apart and merged by entity (as the `Anim` rows are), not
      added to it. **A prerequisite of step 6** (the muzzle flash at the sim's fire-from
      position is off on a unit whose drawn heading is its velocity's when the two differ).
    - `Anim::bone_world(bone, &Body, &Orientation)` (query `anim:bone_world`;
      `Rig::bone_frame`): the bone's origin in the world, the model fitted to the unit's
      radius as the renderer draws it (`ae_model::footprint`, now shared with the renderer's
      fit), and the rotation from the unit's frame at rest to the world as the bone carries
      it (`BoneWorld::dir(Axis::FORWARD)`: where it points). Heights are above the unit's
      ground point: the sim has no terrain height (my default, not yet confirmed; the aim
      between units at different heights is off by their height difference until it has).
      Feature `aim` (`["anim", "nav"]`, module `ae_sdk::aim`): opt-in as `nav` is, since
      every component compiled takes an entity id in the module (with them under `anim`,
      `scripted` declared both, shifting its entities and the fox scenes).
    - `Weapons` (`…0013`): per weapon (4), the aim-from and fire-from bones (the script
      writes them), the asked direction and request count (`ask`, with the `AIM` callin) and
      the request the script answered (`set_aimed`; `is_aimed`: it may fire). The weapons
      system stays the game's. `Unit::to_unit(dir)`. GPU tests (27) pass with the shared fit.
    - Test (`scripts.rs`, puppet's `AIM` mode): 1500 standing Foxes, each facing its own
      way, a third tilted, asked every 6 ticks to point the head at a target circling the
      grid (from the head's `bone_world`); the script aims (`to_unit`, `dir_in`,
      `turn_toward`, a newer request cutting the turn short) and answers; 72 929 answers,
      each within 0.00004° of the head's world forward (in game); independently (glam on
      `Rig::globals`, the facing, the fit), units that answered the last request look at the
      target from their head to 1e-5°; digests equal at 8 and 1 workers. Ignoring the facing
      in `bone_world` fails it (180° off).
    - Not done: queries of other units; effects at joints; the renderer drawing `Orientation`;
      nav writing `Orientation` and posting the move callins.
  - Step 6, A0: `Facing` renamed `Orientation` — done (2026-11-22). `ae_sdk::aim::Orientation`
    (same id `…0012`; field `rot` and the methods `along`, `then`, `to_unit`, `to_world` keep
    their names), `ae_abi::engine::ORIENTATION`, puppet, the scripts test and
    `Anim::bone_world`'s parameter. The component's schema name changes, so tests read rows
    by `"Orientation"`; the digest hashes components by id, and puppet's is unchanged
    (6ecb62f3277556b7 at 1, 2, 4 and 8 workers; churn c234b208cee2bb02 and aim
    467159c74018fe98 too).
  - Step 6, A: the renderer draws `Orientation` — done (2026-11-22).
    - Attributes `heading_x` and `heading_y` became `rot_x`, `rot_y`, `rot_z` and `rot_w`: the
      unit's rotation from its frame (forward +x, up +y, right +z) to the world's, a plain
      four-f32 quaternion (zero reads as the identity); `ATTRIBUTE_COUNT` 9 → 11, and
      `ATTR_CLASS` and `ATTR_POSE` are 9 and 10. The stream grows by 80 KB a tick at 10 000
      units (360 → 440 KB).
    - Shaders: `unit.rot`, normalised in `loadUnit`; `place` and `orient` turn the model, the
      dart, the model lights and the model cull's sphere by the full rotation (tilt
      included). The model matrix is the ground point, then the rotation, then the fit, as
      `Anim::bone_world` places a bone.
    - Client: `Orientation` is read apart from the capture (`rt.chunks`, merged by entity),
      as the `Anim` rows are. A unit with it is drawn by it; any other by its velocity's turn
      or its last one (`Orientation::along`), as before. The observer path keeps the
      velocity's turn (`Orientation` is not a viewed field).
    - Tests: `streams_match_rows_by_entity` and a new `streams_draw_facing` (walking backwards
      is drawn backwards; a tilted rotation reaches the stream bit-exact);
      `units_pose_models` draws a tilted model unit's arm where `Rig::bone_frame` and the fit
      put it. 58 GPU tests pass with zero validation messages and the golden `.dot` files are
      unchanged.
    - The instance-column copy into a frame slot, 10 000 rows: median 0.0161 ms for 9
      attributes and 0.0192 ms for 11 (+0.0031 ms; RTX 3060 Ti, a `CpuToGpu` buffer, median
      of 100).
  - Step 6, B: effects at joints — done (2026-11-22).
    - Engine event `Effect` (`ae_abi::engine::EFFECT`, `…0014`); SDK `ae_sdk::fx` (feature
      `fx`, which pulls `aim`): `entity`, `tick`, `pos` (nav x, the height above the unit's
      ground point, nav y), `dir` (the bone's world forward), `effect` (the `name_id` of the
      name), `count`, `scale`, `seed`, `bone`, `flags`.
      `Anim::effect_at(entity, tick, bone, offset, &Body, &Orientation, effect, count, scale)`
      places the effect at `bone_world` plus `offset` (in the unit-frame axes as the bone
      carries them) and emits it; the emitting system declares `emits(Effect)`. The entity
      and tick are parameters, unlike the design's sketch: an `Anim` carries neither, and
      duel's `firer` is an ordinary system. The seed hashes entity, tick, effect and bone
      (`fx::seed`), so two effects of one kind from different bones in one tick differ.
      `Unit::effect_at(bone, offset, effect, count, scale)` fills entity, tick, `Body` and
      `Orientation` in from a script's poll.
    - Sink `ae_services::fx::FxPlugin`: host system `fx` with `reads_events(EFFECT)`, in key
      order into an optional `Arc<FxFeed>`; with no feed the events are still consumed, so
      its digest cursor matches. ae-headless registers it with no feed and the client with
      one. `host(fx)` goes last in a schedule.
    - Client: after each tick `Sim::stream` takes the feed. An effect the observer sees
      (`Effects::sees`, at its nav `(x, y)`) becomes `ParticleFeed::emit(Burst { pos,
      ground: true, effect, count, scale, seed })`, `effect` being its name's index in
      `EFFECT_NAMES`; an unknown name is warned about once and skipped. `dir` is unused
      (the effects are spherical for now). An effect emitted at run tick N starts when the
      stream of tick N+1 is published (the sim's `run.tick()` is 0-based), so the burst
      leads the drawn bone by up to one tick of the unit's motion.
    - Tests: `ae_services/tests/fx.rs` on the new `fx_guest`: 200 Foxes, a `"flash"` at the
      head and a `"smoke"` at the spine every tick, 24 000 effects; each `pos` equals the
      bone's world position plus its offset from `Rig::bone_frame` and `place`, with `dir`
      and the seed exact; the digests and the whole feed are equal at 8, 1, 2 and 4
      workers. An ae-client unit test (`effects_become_bursts_only_where_seen`). No
      existing game's digest changes (none schedules `host(fx)`).
  - Step 6, C: queries of other units — done (2026-11-22).
    - `get(T, ..)` in `#[system]`: components read of other entities during
      the run, a separate list in the system record (version 2) beside
      `emits`, not a query term (it does not restrict the rows). The
      scheduler counts each as a read of `T`, so writers of `T` go to another
      layer. Rejected at load: a `T` the system writes, an event type, or the
      same `T` twice.
    - Import `ae_get(entity, component, out, len) -> u32`: 1 when the bytes
      were copied, 0 when the entity is not alive or lacks the component; a
      trap when the component is not in the calling system's `get` list or
      `len` is wrong. Host side: the batch carries the world pointer and
      `ecs_get_id` reads the column (guest memory) during the layer.
      Structural changes wait for the layer's sync point, `overlap_hosts`
      included, so the pointer is read-only for the batch's whole run.
    - SDK: `Run::get_of::<T>(entity)` and `Unit::get_of::<T>(entity)`, both
      returning a copy (`Option<T>`).
    - Test `ae_sim/tests/gets.rs` on `gets_guest`: 64 units; `advance`
      writes `Position`, `read` gets its target's `Position` in a later
      layer and records it, and targets despawned mid-run read as `None` (28
      reads); the digests and every row are equal at 8, 1, 2 and 4 workers.
      `gets_bad_guest`, whose system gets the component it writes, is
      rejected when it loads. No existing game's digest changes.
  - Step 6, D: death — done (2026-11-22).
    - Component `Dying { killed_at, cause, flags }` (`…0015`,
      `ae_sdk::life`, feature `life` = `aim` + `script`, opt-in: every
      component a module compiles takes an id). `life::kill(entity,
      callins, tick, cause)` posts `KILLED` and adds `Dying` by command, so
      the unit is excluded from the next sync point on. It does nothing when
      it is already `Dying`, checked through `ae_get`: the calling system
      declares `get(Dying)` and `write(Callins)`.
    - Exclusion: `without(T)`, a query term with no column
      (`ae_ecs::Access::Without`, flecs `EcsNot`, `ACCESS_WITHOUT`), neither
      a read nor a write for the scheduler (membership changes only at a
      sync point). `spatial` queries `(Body, Read), (Dying, Without)` and
      `nav` adds `(Dying, Without)`: a dying unit is not targetable and
      leaves nav's rows like a despawn. The runtime drops a host `Without`
      term whose component the module does not declare (a NOT of a component
      nothing can have is always true), so a game without `Dying` keeps its
      digest; the workspace's pinned digests pass unchanged.
    - The death script, in the SDK: `script::resume_with_death(run, life,
      death, cap_ms)` runs one `with_death` future per unit: wait for
      `KILLED` (a `life` that ends on its own still waits for the kill),
      then `death`, cut by the cap (the cap running out is `Fate::Remove`),
      then despawn unless the fate is `Fate::Corpse` (the entity stays,
      `Dying` kept, its last frame held by `Anim`). The cap is per call; the
      engine has no backstop (decision 4).
      `script_slots!(SLOTS, with_death(life, death))` sizes the composite's
      slot.
    - Client: `Dying` is read apart from the capture (as `Orientation`);
      `emit_deaths` skips a unit that had `Dying` in the last capture: its
      explosion is its death script's effects, not the vanish explosion.
    - Covered in step 6, F: the duel death sequence, the nav case, and the
      client's checks.
  - Step 6, E0: masks from content — done (2026-11-22).
    - A rig file beside the model: `Fox.rig.json` for the Khronos Fox, or
      `models/<name>.rig.json` in content. `Rig::apply_rig_file` builds named
      masks from joint subtrees (`roots`), taking out masks named in `minus`
      (so `lower` and `upper` do not overlap). `SimOptions::rigs`,
      `AnimPlugin::from_content`, ae-headless's content rigs and the
      `ae_services` tests apply it, so the sim and the renderer get the same
      masks.
    - `Fox.rig.json`: `upper` is `b_Spine01_02`'s subtree (spine 2, neck,
      head and arms); `lower` is `b_Hip_01`'s minus `upper` (the hip, tail and
      legs). A test checks the hierarchy, that no bone is in both, and that
      the root is in neither. No existing game's digest changes (none uses a
      mask yet).
  - Step 6, E: the duel game — done (2026-11-22).
    - `games/duel`: pairs of an actor A (the Fox, radius 1, `Script`,
      `Weapons`, `Pair`) and a target B (the Fox, with `B`, `Script` and
      `Health`, idling on Survey); B stands
      12 m ahead and 6 m to A's left; a 10-wide grid of 24 m pairs. A `Pair`
      carries the chest to aim at and the target entity, found at tick 1
      through the spatial index (spawns have no ids yet).
    - Timeline (per pair, staggered 2 ticks per pair; pair 0 immediate): A
      walks at 1.5 m/s to tick 45 (Walk, `per_metre`), stands, runs at 3 m/s
      from 75 (Run) and posts `STARTED_MOVING`/`STOPPED_MOVING`; a script
      plays Survey at rest, Walk then Run. From 90, every 3 ticks `asker`
      asks weapon 0 to point from A's aim-from bone at B's chest (B's `Body`
      through `get`). The script takes the aim in steps: the upper Survey on
      layer 1 (the rifle off the back, 250 ms), `b_Spine02_03` about up at
      180°/s, the neck and then the head (`turn_toward`); a newer request
      retargets a turn in place rather than restarting the sequence. Aimed
      from `b_Spine02_03` (a stable origin, so the head follows the
      spine-to-target line) and fired from the head.
    - Once aimed, `firer` (after `host(anim)`) fires 3 shots 10 ticks apart,
      each a `"flash"` 0.3 m `FORWARD` from the head, a `Hit` event on the
      target and a `FIRED` callin (the script kicks the head and re-aims).
    - The shots kill B (changed with the user, 2026-11-22: at first a `fate`
      system killed A at tick 180, which read as A dying for no reason). B
      has 3 hit points; `damage` (serial, `reads_events(Hit)`) takes one a
      hit, posts `HIT` (B's script flinches its head up 15° and back) and
      on the third calls `life::kill`. Pair 0's B is killed at tick 141.
      Each hit also sets off a small impact at B's chest (`fire` at scale
      0.1 and `sparks` at 0.15, from B's own `b_Spine02_03`). The effects
      are scaled for a Fox (the catalogue's are a small vehicle's explosion
      at scale 1: a flash 14 to 26 m across, smoke up to 30 m): the muzzle
      flash 0.05 (about 1 m), the death smoke 0.15.
      `steer` stops A for good (posting `STOPPED_MOVING`) once its target is
      `Dying`, and `asker` stops asking; A lives on. A and B each have a
      script (`scripts`, `targets`), so `script_slots!` lists both
      composites as closures.
    - B's death script stops the upper layer, plays Survey once, falls 90°
      about `FORWARD` (720°/s²), emits `"smoke"` at the spine when the fall
      ends (tick 160 for pair 0), waits for Survey's end and 1.5 s more and
      returns: B despawned at tick 289 (+ stagger), about 4.9 s after the
      kill. `damage` runs after B's script in the tick, so the death and its
      cap start the tick after the kill. The game's cap is 8 s (`CAP_MS`;
      5 s at first, which a normal death cleared by only 3 ticks). `STUCK`
      makes it wait for the cap.
    - Parameter bits: bit 16 `STUCK`, bit 17 `BACKWARDS` (A faces +x and walks
      -x, its `Orientation` against its velocity), bit 18 `STANDING` (A at
      rest: no clips, the exact aim).
    - Client: `NavAgent.profile` is read only when the game schedules nav
      (crossing, skirmish); `scripted` and `duel` have no nav rows, so `duel`
      runs without a per-game name (the schema declares `NavAgent` in both,
      so the schema alone cannot say).
  - Step 6, F: tests and numbers — done (2026-11-22).
    - `ae_services/tests/duel.rs`: 200 staggered pairs, 760 ticks. The
      digests, logs, every flash and every answered aim's error are equal at
      8, 1, 2 and 4 workers; 600 flashes, 800 answered aims (1400 while A
      was the one killed: it now stops aiming when B goes down), the worst
      running aim 4.2212° (the measured bound is 8°); `STANDING` answers to
      0.0000° (its bound 1e-3°), `BACKWARDS` 7.7682° with every flash behind
      the start and A's forward still +x. Each A kills its B with the third
      shot, and moving actors see two stops (the walk's end, B down). `STUCK`
      despawns B exactly at `killed_at` + 1 + 240 ticks (the 8 s cap), the
      others before it. From the tick after the kill (the index can be
      built in the kill's layer), `check` queries spatial at B's place: A is
      found every time and the dying B never (`found_b`, asserted 0);
      without `without(Dying)` on spatial the test fails with B found. The same
      test covers the death edge cases on `death_guest`: a kill before the
      first poll, a kill twice (one death, the first `killed_at` kept) and a
      kill after `life` returned.
    - `ae_services/tests/nav_dying.rs` on `nav_dying_guest`: with the middle
      unit despawned or made `Dying`, the two neighbours' positions and modes
      are identical tick for tick, the dying unit is not moved by its
      `MoveOrder` and stays (its `Dying` kept).
    - The ae-client GPU test (ignored, `--ignored --test-threads=1`): one
      pair on a land map, 1280×720, a fixed camera. At each of the three
      flashes the centroid of the flash's bright pixels is within 12 px of
      the simulated effect's projection (forwards and `BACKWARDS`). With
      particles off, in a 48 px box centred on B's last ground point (A,
      idling 51 px away, is asserted to stand clear of it): two frames in
      the still time before the despawn (10 and 11 ticks before it, after
      Survey's end) are identical; at the despawn the box changes (24 of
      2304 px); no burst reaches the particle feed at the despawn (the
      vanish explosion; the test fails with 4 bursts when the client's
      `Dying` skip is removed). With `AE_TEST_CAPTURE_DIR` set it saves the
      frames it keeps as PPM (`duel-<scene>-<tick>.ppm`).
      Validation reports nothing.
    - `live-puppet` (new scene, `army-fox`/`live-fox` re-recorded in the
      same run, `bench/results/m14-step6`): `pass/units pose` 0.3148 ms
      against M11's 0.31 ms and this run's live-fox 0.3157 ms (baseline
      0.3175); `cpu_anim_pack` 1.122 ms (live-fox 1.108, baseline 0.911);
      `gpu_total` 8.573 ms (live-fox 8.859 against the baseline's 8.610,
      army-fox 8.960 against 8.594). `bench-diff` reports only
      `pass/terrain` and `pass/water` in army-fox and live-fox (+38 to +86%),
      passes the change does not touch, and on a second run the same; they
      fit the known two-mode `pass/water` (3–4 µs against about 180–340 µs)
      and the unexplained fox-scene rise in the M14 TODO. The baseline was
      not re-taken.
    - `ae-headless --game puppet --units 10000 --ticks 600 --workers
      1,2,4,8 --digest` (content: the Fox model): digests equal; mean tick
      1.116 ms at 1 worker and 0.370 ms at 8 (3.02×), `host anim` 0.222 ms a
      tick, the systems phase 0.152 ms at 8. The `scripts` system's own share
      is not reported without a profiler build (`ae-tool --features tracy`).
    - Still waiting for M9: save → load → continue with scripts suspended,
      a death sequence among them.

#### M14 step 6 — design (2026-11-22; built, see "Step 6, A0" to "Step 6, F" above)

Kept as the design the steps were built from; where they differ, the progress notes above say
what was built.

The death sequence and the test unit, with the three pieces they need first: the renderer
drawing `Orientation` (renamed from `Facing` in A0), scripts reading other units, and effects
at joints. Written for the agent that implements it. Steps A0 and A–F, in this order, each
committed with its own `docs:` commit.
Nav writing `Orientation` and posting the move callins stays optional and is not part of step 6.

Decisions for the user. Each is my default, not yet confirmed, and is marked where it is used:

1. `Orientation` is drawn as a plain f32 quaternion in four attributes, snapped per tick and not
   interpolated (A; decided with the user, 2026-11-22: a quaternion, no angles and no packing).
   Snapping is still my default.
2. Effects reach the client through a sink host system `host(fx)`. A burst may start up to one
   tick before the drawn unit reaches its spot (B).
3. A system term `get(T)` and the import `ae_get` read other entities, but only components the
   calling system does not write (C).
4. Death is SDK code (`script::resume_with_death`), and the time cap lives in the SDK. The
   engine has no backstop for a game that does not use it (D).
5. A dying unit is excluded by a new `without(T)` query term, not by removing its components
   (D).
6. A corpse is the entity kept with `Dying`, its script done. There is no corpse model (D).
7. The test unit is the Fox with stand-ins: no new clips, and masks come from a new rig file
   (E).
8. A new game, `games/duel`, and a new bench scene, `live-puppet` (E, F).
9. The client does not set off the vanish explosion for a unit that died by script (D).

**What exists that this builds on** (checked 2026-11-22):

- The renderer's heading is 2D: attributes `heading_x` and `heading_y` (`ae_render::units::
  ATTRIBUTES`). It is used in `units_common.glsl`, `units_dart.glsl`, `units_models.glsl` and
  `units_lights.comp`. The client sets it from the velocity, or the last heading while a unit
  stands (`bins/ae-client/src/sim.rs`, `Streamer::stream_rows`).
- The client reads `Anim` apart from the capture, with `Runtime::chunks`, merged by entity. That
  is the pattern for `Orientation` and `Dying`. The observer path passes no `Anim` (`&[]`).
- Events nobody reads are dropped at append (`ae_sim::events::EventStore::append`), and the
  client has no API to read a stream. Reader cursors are part of the digest.
- `WorkerCtx` (`ae_sim/src/imports.rs`) has no world handle. Imports reach the memory, the
  command buffer, the id map and the batch's spatial index. `Runtime::poke` resolves an entity
  to its row on the host side.
- Query terms are AND only. `ae_ecs::Access` is `Read` or `Write`. Spatial queries `BODY`; nav
  queries `BODY` and `NAV_AGENT`, and drops a unit that leaves its rows.
- `resume` drops callins that a script is not waiting for. `race(a, b)` polls `a` first.
- The Fox has three clips (Survey, Walk, Run), with no aim or death clip. Masks exist only
  through `Rig::add_mask` in code; `SimOptions::rigs` builds `Rig::new` with no masks for the
  sim and the renderer alike.
- No GPU test runs a sim. `ae_render` may not depend on `ae_sim`, so such a test belongs in
  ae-client, which has no GPU tests yet. ae-client's `capture()` (`main.rs`) has the offscreen
  pieces: `run_headless` and `TerrainOutput::Readback`.
- `emit_deaths` in the client explodes every unit that vanishes where the observer saw it.

**A0. Rename `Facing` to `Orientation`** (decided with the user, 2026-11-22; no digest
change expected).

- Why: the component is a full rotation, tilt included, not a heading. The rename also frees
  "facing" for nav's `order::FACING`, a formation's facing point, which is unrelated.
- `ae_sdk::aim::Facing` becomes `Orientation`; the field `rot` and the methods (`along`,
  `then`, `to_unit`, `to_world`) keep their names. `ae_abi::engine::FACING` becomes
  `ORIENTATION`, with the same id (`…0012`).
- Callers: `sdk/ae-sdk/src/script.rs`, `games/puppet`, `crates/ae_services/tests/scripts.rs`,
  `Anim::bone_world`'s signature, and the doc comments that name it.
- The digest hashes components by id, not by name, so puppet's digests should not change.
  Check that they don't.
- Update the docs that describe what exists: "Step 5, part 2" above and
  `docs/hybrid-animation.md`'s phase 4. Historical notes may keep the old name.

**A. The renderer draws `Orientation`** (no digest change).

- Attributes `heading_x` and `heading_y` become `rot_x`, `rot_y`, `rot_z` and `rot_w`: the
  unit's rotation from its frame to the world's, the `Orientation` quaternion as four f32s
  (decided with the user, 2026-11-22). The renderer gets no angles and no 2D heading, and
  nothing is packed.
  - `ATTRIBUTE_COUNT` goes from 9 to 11. The stream grows by 2 words a unit, 80 KB a tick at
    10 000 units. The instance-column copy per frame slot (0.055 ms in `live-fox`) should grow
    by about 0.01 ms; measure it.
  - The frames match `Orientation`: forward +x, up +y, right +z. The identity faces +x, as heading
    (1, 0) does today.
  - One way to stage it: add the four rotation attributes first, move every consumer onto
    them, then remove `heading_x` and `heading_y`. Keep `ATTR_POSE` and `ATTR_CLASS` in step
    with the new column order.
- Shaders: `unit.heading` becomes `unit.rot`, a vec4 read from the four attributes and
  normalised (a zero quaternion reads as the identity). Forward, up and right come from
  rotating the axes. The dart and the model matrix take all three (tilt included). So do the lights
  and the cull, wherever a model's sphere centre is off its origin.
- Order of transforms. The model matrix is the ground point, then the rotation, then
  `ae_model::footprint`'s fit. That is the order `Anim::bone_world` uses (`Rig::bone_frame`).
  Check both against each other in a test: a tilted unit's bone, CPU against GPU.
- Snapped to the newer tick, as the heading is now; no interpolation. Interpolating would need
  four more words (the previous rotation). Add them only if turning units show steps: at
  180°/s a turn moves 6° a tick.
- Client:
  - `Streamer::stream` takes `facings: &[(u64, &Orientation)]`, read with
    `rt.chunks(&world, "Orientation")` and merged by entity like `anims`.
  - Add feature `aim` to ae-client's `ae-sdk`.
  - A unit with a `Orientation` is drawn by it. Any other unit gets the yaw quaternion of its
    velocity heading or its last one (`Orientation::along(hx, hy)`), as now.
  - The observer path keeps the velocity yaw, because `Orientation` is not viewed. Record that
    under "Not done".
- Tests:
  - `streams_match_rows_by_entity`, updated.
  - New `streams_draw_facing`: a unit walking backwards is drawn by its `Orientation`, not its
    velocity; a tilted `Orientation` reaches the stream bit-exact.
  - GPU tests that build streams by hand are updated (`units_pose_models` and the dart and
    model tests). A new GPU check compares a tilted model unit's bone, drawn, against
    `Rig::bone_frame` with the fit.
  - Run the goldens. If any change, only the attribute list and the stream size may differ. As of 2026-11-22 no
    render module (`render/`, `ae_render_abi`, `ae-render-sdk`) and no golden names the
    heading attributes, so the rename is not a render-module ABI break. The ids `…0014` and
    `…0015` are free in `ae_abi`.

**B. Effects at joints** (no digest change for games that do not schedule it).

- Engine stream `ae_abi::engine::EFFECT` (`…0014`). SDK `ae_sdk::fx::Effect` (feature `fx`,
  which pulls in `aim`) has these fields:
  - `entity: u64`, `tick: u64`;
  - `pos: [f32; 3]`: world nav x, the height above the unit's ground point, nav y. This is what
    `bone_world` gives;
  - `dir: [f32; 3]`: the bone's world forward; zero for none;
  - `effect: u64`: `name_id` of the effect's name (`"flash"`, `"fire"`, …). The sim knows no
    renderer indices;
  - `count: u32`, `scale: f32`, `seed: u32`, `bone: u16`, `flags: u16`.
- The helper `Anim::effect_at(bone, offset, &Body, &Orientation, effect, count, scale)`:
  - `offset` is in the unit-frame axes as the bone carries them (`BoneWorld::dir`), so
    0.3 m along `FORWARD` puts the flash at a muzzle ahead of the bone's origin;
  - it emits the event, with the seed hashed from entity, tick and effect;
  - the emitting system declares `emits(Effect)`, and from a script that is the scripts
    system.
- Sink: `ae_services::fx::FxPlugin`, host system `fx`, with `reads_events(EFFECT)`. It pushes
  each tick's events into an optional `Arc<FxFeed>`; in ae-headless the feed is `None` and
  the events are dropped. This is my default (decision 2).
  - Its reader cursor is in the digest, but it is the same with or without a feed. So the
    client and ae-headless agree as long as both register the plugin. ae-headless must
    register it.
  - It is a one-way sink like the ground feed: nothing reaches the sim through it.
  - Schedule it last.
- Client:
  - After each tick, `Sim::stream` takes the feed's effects.
  - Each effect whose `(x, y)` the observer sees (`Effects::sees`) becomes
    `ParticleFeed::emit(Burst { pos: [x, h, y], ground: true, effect, count, scale, seed })`.
  - `effect` is the index of the name in the loaded effects (`EFFECT_NAMES` or the
    catalogue's order). An unknown name is warned about once and skipped.
  - `dir` is unused for now (a flash is spherical); it is kept for directional effects.
  - The flash's `EffectLight` lights the ground around the muzzle.
- Timing (my default, decision 2): an effect of tick N starts when the stream of tick N is
  published. The unit is then drawn between N-1 and N, so the burst leads the drawn bone by
  up to one tick of the unit's motion. The GPU test's tolerance covers that. The better fix,
  a start time on `Burst` held until the drawn tick reaches N, goes under "Not built yet".
- Tests:
  - `ae_services/tests/fx.rs`. A test game emits effects at a bone. The feed gets them in key
    order, the same at 1 and 8 workers. Each `pos` equals `bone_world` plus the offset at
    that tick.
  - An ae-client unit test: an effect becomes a `Burst` only where it is seen.

**C. Queries of other units** (an ABI change; layering, and so digests, unchanged).

- Term `get(T, ..)` in `#[system]` (`sdk/ae-sdk-macros`). It lets the system read `T` of any
  entity during its run. It is a separate list in the system record, like `emits`, not a
  query term, so it does not restrict the rows. The module ABI's system record changes;
  bump its version.
  - The scheduler counts it as a read of `T`, so writers of `T` go to other layers.
  - Rejected at load: `T` among the system's own `write` terms or `creates`. Another range of
    the same system could be writing `T` on another row in the same layer, so that read would
    depend on the worker count.
  - Example: puppet's `scripts` system writes `Anim`, so it cannot `get` another unit's
    `Anim`. Reading another unit's `Body` and `Orientation` is fine.
- Import `ae_get(entity: u64, component: u64, out: u32, len: u32) -> u32`:
  - 1 when the component was copied; 0 when the entity is not alive or does not have it;
  - a trap when the component is not in the calling system's `get` list, or the length is
    wrong.
- SDK: `run.get_of::<T>(e) -> Option<T>` and `Unit::get_of::<T>(e)`, which return copies, so
  no borrow crosses an `await`.
- Host side, my default (decision 3):
  - Put a `*const ecs_world_t` in `WorkerCtx` and use flecs `ecs_get_id`. That is read-only
    during a layer, since structural changes wait for the sync point.
  - The pointer it returns is into guest memory (the column allocator); copy `len` bytes.
  - Check that `set_overlap_hosts` never overlaps a guest layer with structural changes.
  - Start from `Runtime::poke`.
  - Fallback: a per-layer directory of entity to row, built on the coordinating thread for
    the `get` components.
- A dying target is still an entity, and `get` works on it. A caller that cares also lists
  `Dying` in `get` and checks it.
- Test `ae_sim/tests/gets.rs` with a test guest:
  - A system reads other entities' component that an earlier layer wrote, and gets those
    writes.
  - A despawned id gives `None`.
  - `get` of a written component is rejected at load.
  - Digests are equal at 1, 2, 4 and 8 workers.

**D. Death** (a new component under an opt-in feature; existing games' digests unchanged).

- Engine component `Dying { killed_at: u64, cause: u32, flags: u32 }` (`…0015`,
  `ae_sdk::life`, feature `life`). It is opt-in like `aim`, because every component compiled
  in takes an entity id in the module.
- Killing:
  - `life::kill(entity, &mut Callins, tick, cause)` posts `KILLED` and adds `Dying` by command
    (`ae_add`). The unit is excluded from the next sync point on.
  - Killing is the game's: its damage system, as skirmish's hp reaching 0.
  - `kill` does nothing if `Dying` is already there. A unit with no `Script` the game
    despawns as it does now.
- Exclusion (my default, decision 5):
  - A new query term `without(T)`: `ae_ecs::Access::Without`, a flecs `EcsNot` term, and the
    ABI access value `ACCESS_WITHOUT`. It is neither a read nor a write, so the scheduler
    ignores it; table membership changes only at sync points.
  - `spatial` queries `(BODY, Read), (DYING, Without)`, so spatial queries do not find a
    dying unit (not targetable).
  - `nav` adds `(DYING, Without)`, so nav drops the unit as if it were gone. It is not moved
    and does not collide; check that nav's reconcile frees what a despawn frees.
  - Crossing, sandbox, skirmish, scripted and puppet must keep their digests.
    `HostPlugin::systems()` sees no schema, and the runtime rejects a host query term the
    module does not declare (`Runtime::with_hosts`: "queries component …, which the module
    does not declare"). So the runtime drops a `Without` term whose component the schema
    lacks: a NOT of a component nothing can have is always true.
  - A `Without` term has no column. Keep it out of `term_ids` and the host system's column
    indices (`chunk.column::<T>(k)`).
  - Game systems that target or damage units add `without(Dying)` themselves.
  - Not chosen: removing `NavAgent` and similar on kill. Spatial would still find the unit.
- The death script, in the SDK (my default, decision 4).
  `script::resume_with_death(run, life, death, cap_ms)` runs one composite future per unit:

  ```rust
  async move {
      loop {
          // KILLED first: race polls its left arm first.
          match race(u.callin(callin::KILLED), life(u)).await {
              Either::Left(_) => break,
              // Life ended on its own: wait for a kill all the same.
              Either::Right(()) => { u.callin(callin::KILLED).await; break; }
          }
      }
      // death(u) returns its fate; the cap running out means Remove.
      let fate = match race(death(u), u.sleep(cap_ms)).await {
          Either::Left(fate) => fate,
          Either::Right(()) => Fate::Remove,
      };
      if fate == Fate::Remove {
          despawn(u.entity());
      }
  }
  ```
  - `KILLED` is never dropped. `resume` drops callins the script does not wait for, but the
    `KILLED` arm is pending at every await of `life`, so `Script::waits` always holds it.
  - The `KILLED` arm comes first, so a `life` that waits for `callin::ALL` does not take it.
  - `life` is dropped where it waits, as with any `race` (Recoil's `Signal`).
  - A kill before the first poll works: the new future is polled at once and sees the
    pending bit.
  - `script_slots!` takes the composite. Add a form such as
    `script_slots!(SLOTS, with_death(unit, killed))`, so the slot size is the composite's.
  - The cap is per call; the duel game uses 8 s. Not built: an engine backstop that despawns a
    `Dying` unit N ticks after `killed_at` whatever its script does. That backstop is
    decision 4.
  - Corpse (decision 6): with `Fate::Corpse` the entity stays, its script `DONE` and `Dying`
    kept, so it stays excluded, its last frame held by `Anim`. The game despawns it later.
- Client (decision 9):
  - `emit_deaths` skips units that had `Dying` in the last capture. Read `Dying` by
    `rt.chunks` into a sorted id set.
  - Their death effects are their script's `Effect`s.
  - A dying unit is otherwise drawn as any other, by its `Anim`, until it is despawned.

**E. The test game `games/duel`** (new; `scripted` and `puppet` untouched).

- E0, masks from content (the hidden prerequisite):
  - A rig file next to the model: `models/<name>.rig.json` in content, or for `--model FILE`
    the file of the same stem beside it.
  - Format: `{"masks": [{"name": "upper", "roots": ["b_Spine01_02"]}, {"name": "lower",
    "roots": ["b_Hip_01"], "minus": ["upper"]}]}`. Per-joint weights and the pointing axis
    are optional fields for later.
  - One function in `ae_model::anim` applies it to a `Rig` through `add_mask` and
    `subtree`.
  - `SimOptions::rigs` calls it, so the sim's `AnimPlugin` and the renderer
    (`UnitsSetup::rigs`) get the same masks. ae-headless's rigs and the `ae_services` tests
    call it too.
  - Add `Fox.rig.json` beside `assets/models/khronos/Fox/Fox.glb`. Verify the hierarchy with
    `Rig::subtree`. The spine subtree should hold the neck, head and front legs. The hip's
    other children should be the tail and the hind legs.
- Client: `FIELDS` drops `NavAgent.profile` for `scripted` by name. Make it "the schema has no
  `NavAgent`", so `duel` works too.
- Units: pairs of an actor A (the Fox, radius 1, `Script`, `Weapons`) and a target B (the Fox
  standing at rest, no script). B stands 12 m ahead and 6 m to the left of A. Game parameter
  bits 0..16 are the pair count, in a grid; timelines are staggered by pair for the
  determinism runs, and pair 0 is unstaggered for the GPU test. Bit 16 `STUCK`: the death
  script never ends, to test the cap. Bit 17 `BACKWARDS`: A walks backwards, so its `Orientation`
  is against its velocity (A's regression). Bit 18 `STANDING`: A aims while standing at rest,
  for the exact aim bound (F).
- Timeline at 30 Hz (scripts use milliseconds):
  - 0: spawn. A faces +x.
  - 0–45: `steer` moves A at walking speed and posts `STARTED_MOVING`. The script plays Walk
    on layer 0, `per_metre`.
  - 45: A stops (`STOPPED_MOVING`). Layer 0 blends to Survey.
  - 75: A runs (`STARTED_MOVING`). Run on layer 0.
  - From 90, every 3 ticks: the game's `asker`, scheduled before `scripts`
    (`read(Body, Anim, Orientation)`, `write(Weapons, Callins)`, `get(Body, Orientation)`), asks weapon
    0 to aim. The direction runs from A's aim-from bone (`bone_world`) to B's chest: B's
    `Body` through `get_of` (C), plus a height. It posts `AIM`.
  - Aiming in several steps, while the legs keep running:
    1. `play(1, SURVEY).mask(UPPER).blend_in(250)` and `sleep(250)`. This stands for taking
       the rifle off the back.
    2. Turn `b_Spine02_03` about `UP` by `aim_angle(UP, FORWARD, dir_in(SPINE2, d))` at
       180°/s with a ramp, and await `turned`.
    3. Turn the head with `turn_toward(HEAD, FORWARD, dir_in(HEAD, d))`, short, await it,
       then `set_aimed`. A newer request cuts a turn short, as in puppet.
  - Once `is_aimed(0)`, the game's `firer` fires 3 shots 10 ticks apart. Each emits `Effect`
    `"flash"` at fire-from = head, offset 0.3 m along `FORWARD`, and posts `FIRED`. The script
    kicks the head (`turn_by(HEAD, RIGHT, -6°)`, fast) and re-aims.
    - `firer` is scheduled after `host(anim)`, as puppet's `check` is. Its `bone_world` then
      sees this tick's channels, the ones the renderer draws for tick N. Before `scripts` it
      would place the flash at the pose of tick N-1.
  - 180: the game's `fate` system kills A (`life::kill`). `steer` has `without(Dying)`, so A
    stops.
  - The death script:
    - stop layer 1 (`blend_out` 200);
    - play Survey `.once()` on layer 0, which ends and holds its last frame;
    - turn `b_Root_00` about `FORWARD` by 90°, accelerating (720°/s²), so A falls on its side;
    - emit `"smoke"` at `b_Spine01_02` when the fall ends;
    - await `turned(root)` and `ended(0)`, then `sleep(1500)`, then return, and A is
      despawned (about tick 240).
  - A `check` system: from tick 181, a spatial query at A's position does not find A but does
    find B.

**F. Tests and numbers.**

- `ae_services/tests/duel.rs` (sim only, 200 pairs, staggered):
  - every callin handled;
  - aim accuracy, checked independently in glam, as in puppet. The bound depends on the
    variant:
    - With bit 18 `STANDING`, A aims from the rest pose, and each answered aim is within
      1e-3° of the direction to B.
    - While A runs, clips move the aim chain's parents between the solve (`dir_in`) and the
      answer: Run drives `b_Hip_01`, and Survey on the upper mask drives `b_Spine01_02` and
      `b_Neck_04`. The design says so above: exact aim keeps the aim chain manual. Measure
      that error first and set a loose bound from it. Making `b_Neck_04` manual too shortens
      the clipped part of the chain.
  - 3 flashes per actor, each at the head's `bone_world` plus the offset at its tick;
  - A not in spatial results from the tick after the kill;
  - despawned at the death's end, and with `STUCK` exactly at `killed_at` + the cap;
  - a kill before the first poll, a kill twice, and a kill after `life` returned;
  - digests equal at 1, 2, 4 and 8 workers.

  A nav case goes in `ae_services` nav tests: a `Dying` agent leaves nav's rows, is not moved
  by a `MoveOrder`, and a neighbour's path goes through its cell.
- ae-client GPU test, `#[ignore]`d (run with `--ignored --test-threads=1`). It lives in a test
  module of ae-client: one pair, the Fox with its rig file, offscreen 1280×720 through the
  `capture()` pieces, on a land map (water animates inside A's box), a fixed camera on A,
  frames at chosen ticks saved under `AE_TEST_CAPTURE_DIR`. `capture()` renders
  `capture_frames` (60 by default) before reading back, and particle time advances every
  frame. So each readback counts the frames rendered since the burst was emitted. Asserted:
  - (a) at each shot, read back within the flash's life: the centroid of the flash's
    brightest pixels lies within one tick of A's motion, projected to pixels, of the projected
    effect position (ground height added). The same holds with `BACKWARDS`, which fails
    without A;
  - (b) two frames between the death clip's end and the despawn are identical in A's screen
    box. Run with particles off, so the smoke does not count;
  - (c) after the despawn A's box shows no unit and no explosion (decision 9);
  - zero validation messages.

  The walking, aiming and running frames are saved to look at, not asserted. The pose itself
  is `units_pose_models`' job.
- Numbers: "army-fox with scripts" is a new scene `live-puppet` (decision 8): as `live-fox`,
  but the puppet game's 10 000 scripted Foxes. Record:
  - `units pose`, against M11's 0.31 ms and `live-fox`'s 0.37 ms;
  - `cpu_anim_pack`;
  - the sim's tick and the `scripts` system's share: `ae-headless --game puppet --units 10000
    --ticks 600 --workers 1,2,4,8 --digest`.

  Compare runs with `ae-tool bench-diff`. Ask before re-taking `bench/results/baseline`.
- Docs: PLAN progress per step, and the "Not built yet" items (interpolated facing, bursts
  held to the drawn tick, the engine death backstop, the observer path's `Orientation`, and
  corpse models). README's milestone status. The architecture doc's "Reading the code" rows
  for `get`, `without`, `fx` and `life`.
- Still waiting for M9: save → load → continue with scripts suspended, a death sequence
  among them.

### M15 — Fully bindless resources (done)

**Done (2026-11-23).** Steps A–G are built: every engine pass and every fullscreen program reads
one global descriptor set per frame slot, and `std140` blocks and the handle tables are uniform
buffers in a uniform array sized from the device. The remaining GPU cost against the pre-M15
baseline `335e770` (`gpu_total` +0.8% to +5.7%, the lights list +10% on `lights-200`; step G
has the numbers and conditions) was accepted as the price of the global set. The two follow-ups
left by step B are done in the leftovers below. The text below is the design as written before
step A, with each step's record.

Where the renderer is today: every pass's descriptor set layout is its shader's set/binding
contract (`pipeline::set_layout`), image views are written into per-pass sets per frame slot,
and the only array is the models' 1024-descriptor partially bound combined image sampler
array (`models::MAX_TEXTURES`, `descriptorBindingPartiallyBound`). Fullscreen programs declare
one uniform block and one combined image sampler per sampled intent. Until now, "bindless"
appeared only in the lift list above.

Target: a resource is addressed by a handle, not a binding slot.
- **Handles.** A renderer-owned slab (`ImageHandle`, `BufferHandle`, generational) issues an
  index into a global array per resource class; the frame graph assigns a handle when it
  creates the resource and keeps it across rebakes. Roles still select transitions and
  barriers; a handle never changes a resource's lifetime.
- **Descriptor layout.** A small fixed set of global sets with variable-count arrays: sampled
  images (2D, 2D array, cube, depth/comparison), samplers, storage images, storage buffers,
  uniform buffers. Requires `runtimeDescriptorArray`,
  `descriptorBindingVariableDescriptorCount`, `descriptorBindingPartiallyBound`, the
  `descriptorBinding*UpdateAfterBind` flags and the `shader*Array(Non)UniformIndexing` flags,
  with `nonuniformEXT` at non-uniform index sites.
- **Shaders.** `layout(set = 0, binding = 0) uniform sampler2D textures[];` with handles from
  push constants, uniforms, draw records and instance attributes. The library passes move
  first; fullscreen programs follow through the render ABI (a bindless program declares which
  arrays and how many entries it indexes), with the module contract version bumped and the
  old per-binding form kept for one version.
- **Descriptor strategy.** Descriptor sets with update-after-bind first;
  `VK_EXT_descriptor_buffer` (not in Vulkan 1.3) is measured as a follow-up only if descriptor
  writes still show on the CPU frame.
- **Limits and fallbacks.** A fixed capacity per class, counted and reported like the light
  cuts; a white/black fallback for retired handles; out-of-range indices are a shader bug,
  checked in tests with GPU-assisted validation.
- **Reflection.** rspirv gains the array declarations and dynamic-index flags; a module that
  indexes an array it did not declare, or with a count it was not given, fails at load.
- **Samplers.** Decide combined image samplers versus separate image and sampler arrays (the
  tileset needs a trilinear REPEAT sampler, shadows a comparison sampler, the models a large
  texture array).

Steps (commit and stop for compaction after each):
1. Device features and the handle table: enable the descriptor-indexing feature set and the
   dynamic-index flags for every stage; report a device that lacks them (today's baseline
   stays). No renderer change yet.
2. Sampled images: the global array and the terrain's textures (palette, tileset, decals,
   shadows, vision, noise) plus the post chain; byte-identical frames; cost measured.
3. Buffers and storage images: lights, particles, units, palettes and the model tables go
   bindless; model draw records carry texture handles; uniform blocks follow.
4. Module contract: bindless arrays in `ae_render_abi`, reflection, the SDK, both modules and
   both graph files; the contract version bumps and the compatibility path is tested.
5. Descriptor buffer evaluation; retire per-pass descriptor writes where it wins.

Verification:
- GPU tests: for every existing scene, the bindless path and the fixed-slot path render
  byte-identical frames (terrain, water, units, particles, decals, models, the post module);
  validation and synchronization validation clean, and GPU-assisted validation clean in a
  test-only run that deliberately indexes past the count.
- A module with more sampled images than any old per-pass layout held (for example 64)
  renders; a retired handle draws the fallback and logs once.
- Resize and topology hot reload keep handles valid (the graph bakes again, the arrays do not
  move); the frame-graph goldens gain handles but not passes or resources.
- `bench-diff`: GPU time within the scene tolerances; the CPU frame records descriptor writes
  before and after, and the shader indexing cost is measured (register pressure and
  non-uniform indexing can cost more than the writes saved).
- Handles are assigned in creation order, never by address or hash iteration, so the bench
  scenes and captures stay seeded.

Not decided: one set or one per resource class; combined versus separate samplers; whether to
require `VK_EXT_descriptor_buffer`; whether modules move to handles immediately or keep
per-sampler bindings for a version; how the editor and the frame-graph visualiser name
handles. The design below proposes an answer to each.

#### M15 — design (2026-11-22; done 2026-11-23, B without library-owned externals)

This design is for the agent that implements M15. It turns the outline above into steps A–G. Do
them in order and commit each step with its own `docs:` commit. Where this section differs from
the outline, this section wins. It settles every point under "Not decided". The overrides:

- No update-after-bind.
- The global set is not variable-count.
- Samplers are a separate array.
- The proof of identical frames compares captures, not two live paths.
- Uniform blocks move into the storage-buffer array as `std140` buffer blocks.
- The two "measured" items move to the last step, G.

Rules that bind the implementer, and any subagent it starts (pass them on in its prompt):

- **Every performance measurement or benchmark needs the user's explicit consent first.** The
  user may be running something else at the same time, and that makes timings inconclusive. Ask
  them to stop other work and give the machine to the benchmark. Without that consent, leave all
  measurements to step G. This covers "cost measured", `bench-diff`, `ae-client --bench` and GPU
  timestamps that are read as timings.
- Never read `~/ecs_sim/src/engine/engine.rs` whole, and grep `docs/PLAN.md` instead of reading
  it whole (CLAUDE.md).
- GPU tests run with `cargo test -p ae_render --test gpu -- --ignored --test-threads=1`. The
  validation layer must report zero messages.

##### Where the descriptors are today (the map for steps C–E)

Every `update_descriptor_sets` call in `crates/ae_render/src`, as of `afe4e62`:

| Site | When | What it writes |
|---|---|---|
| `terrain/renderer.rs:910` (`new`) | creation, per slot | bindings 0–21: UBOs 0, 12; SSBOs 1–5, 13, 17, 21; images 6–11, 14–16, 18–20 |
| `units.rs:868` (`new`) | creation, per slot | the units' set |
| `units.rs:1113` (`models`) | model set load | models set 1: SSBOs 0–6, 8–14; `textures[1024]` at 7 (partially bound) |
| `lights.rs:480` (`new`) | creation | lights set, shared as set 1 by terrain, water, units, particles |
| `exposure.rs:302` (`new`) | creation | histogram, exposure image |
| `exposure.rs:443` (record) | **every frame** | scene, depth, glow images; vision buffer |
| `fullscreen.rs:388` (`new`) | creation | the program's UBO |
| `fullscreen.rs:469` (`record`) | **every frame** | one combined sampler per sampled intent |
| `particles.rs:1030`, `:1041`, `:1108` (`new`) | creation | particle sets |
| `particles.rs:1594` (`ensure_half`), `:1723`, `:1748` (`ensure_packets`) | resize | own half-size and packet images |
| `particles.rs:2141`, `:2332`, `:2679` (`record_draw`) | **every frame** | depth, scene and packet images |
| `demo.rs:457` (`set_for`) | demo graph | test-only demo passes |
| `upload.rs:718` (mip generator) | upload time | per-mip storage views (not a frame pass) |

Samplers: terrain (nearest clamp, linear clamp, trilinear repeat), `shadow.rs:133-134`
(comparison, and the same without comparison), `models.rs:372` (one per distinct glTF sampler,
deduplicated by `Sampler`), `particles.rs:850,862`, `exposure.rs:254`, `terrain/app.rs:955`.

The shaders use sets 0 and 1 only. They sample `sampler2D`, `sampler2DArray` (tileset, decals),
`usampler2D` (terrain material ids) and `sampler2DShadow` (the unit shadow map). Push-constant
blocks are small. The terrain's is 16 bytes.

The device (`device.rs:330-410`) enables only `descriptorBindingPartiallyBound`, gated on
`gpu_driven`. The development machine (RTX 3060 Ti, Vulkan 1.4.357, `vulkaninfo`) supports every
descriptor-indexing feature, update-after-bind for every class, `descriptorBuffer` and
`bufferDeviceAddress`. Its ordinary per-stage and per-set descriptor limits are 1,048,576 per class.
These are the limits that apply, because the design uses no update-after-bind pool. Its
`maxPushConstantsSize` is 256.

Other vendors' limits without update-after-bind can be far smaller. Step A therefore checks each
capacity against `maxPerStageDescriptor*` and `maxDescriptorSet*`, and refuses a device whose
limits are below them with an error that names the class. The core `shader*ArrayDynamicIndexing`
features are not enabled today, although the models index `textures[m.tex.x]`.

##### Decisions for the user

Each one was my default. All eight are confirmed for implementation (2026-11-22); the one
correction the spec check produced is recorded under step A (the storage-image dynamic-indexing
features are not Vulkan 1.3 requirements, and step A requires them anyway). Each is marked where it
is used.

1. **No fallback path.** The fixed-slot path is only a migration aid, and step E deletes it. A
   device without the required subset is skipped at device selection, the same way as one without
   dynamic rendering:
   - `runtimeDescriptorArray`,
   - `descriptorBindingPartiallyBound`,
   - `shaderSampledImageArrayNonUniformIndexing`,
   - `shaderStorageBufferArrayNonUniformIndexing`,
   - `shaderStorageImageArrayNonUniformIndexing`,
   - the core `shaderSampledImageArrayDynamicIndexing`, `shaderStorageBufferArrayDynamicIndexing`
     and `shaderStorageImageArrayDynamicIndexing`. These cover the push-constant and uniform
     indices. The NonUniform flags do not cover them, and the validation layer may not report
     their absence.
   - the core `shaderUniformBufferArrayDynamicIndexing`, for the uniform array step G added
     (decision 5). Its indices are push words and handle-table words, so no NonUniform flag is
     needed for it. Whether Vulkan 1.3 makes it mandatory was not checked.

   Not verified: which of these Vulkan 1.3 makes mandatory. A fetch of the spec's "Feature
   Requirements" section failed. Step A reads it from the spec sources (`features.adoc`,
   `features-requirements`) and records the answer here. If the subset is not mandatory, the user
   decides whether to keep a fixed-slot fallback for such devices.
2. **One global set per frame slot, with fixed capacities and no update-after-bind (A).** Only
   the highest-numbered binding of a set may be `VARIABLE_DESCRIPTOR_COUNT` (VUID
   `VkDescriptorSetLayoutBindingFlagsCreateInfo-pBindingFlags-03004`). That rules out "one set
   with a variable-count array per class". Every binding is therefore `PARTIALLY_BOUND` with a
   fixed capacity, and there is one set per class binding.

   There is one copy of the set per frame in flight. A slot's copy is written only in
   `Executor::begin_frame`, after that slot's fence has signalled. The set is then idle, so the
   writes are legal without `UPDATE_AFTER_BIND`.

   The consequence: a handle registered after `begin_frame(k)`, such as a model loaded mid-frame,
   is not usable in frame k. `Bindless::index(h)` returns the fallback until the current slot has
   flushed it.

   Amended in step C (2026-11-23): `Executor::execute` flushes the open slot's writes queued since
   its `begin_frame` once more, before anything records. Between `begin_frame(k)` and the first
   record, set k is still idle, so a handle registered in `prepare(k)`, or a slotted update for
   slot k, is usable in frame k. A handle registered while frame k records is not.

   If a target vendor's limits without update-after-bind are below the capacities, the
   alternative is an `UPDATE_AFTER_BIND_POOL` layout with per-binding update-after-bind flags. It
   keeps the same write discipline and only raises the limits.
3. **Sampled images and samplers are separate arrays (C).** Images go in `texture*[]` and
   samplers in `sampler[]`, and the shader combines them, for example
   `sampler2DShadow(ae_images[h], ae_samplers[s])`.
   - Combined samplers would multiply handles: the models alone have 1024 textures times their
     glTF samplers.
   - The sampler array is not immutable, because the glTF sampler states are open-ended. The
     registry deduplicates samplers by create info, as `models.rs` does today.
4. **One sampled-image binding with aliased declarations (C).** `texture2D`, `texture2DArray` and
   `utexture2D` are all declared at binding 0, and the handle type records the view type.
   - The CPU handles are typed (`Sampled2D`, `Sampled2DArray`, `SampledU2D`), so a handle cannot
     reach a declaration of the wrong dimension.
   - If `glslc -Werror` or the validation layer rejects the aliasing, the fallback is one binding
     per view type. That costs no design change.
5. **Uniform blocks stay uniform buffers, at their own binding 4 (D, amended in G).** The
   original decision put every `std140` block into the storage-buffer array as a
   `layout(std140) buffer` block: one class is simpler, and it stays clear of the small
   `maxPerStageDescriptorUniformBuffers` some drivers report. Step G measured what that costs
   per access on this machine. With the blocks as storage buffers, the tonemap (one block per
   pixel) read 22.5 µs against 16.4 µs before M15, the terrain (its frame block and the tileset
   table) 393 against 302 µs, and the damage showed on every pass whose block was a former
   uniform buffer, including the buffer-only compute passes. Moving the blocks back recovered
   nearly all of it: the tonemap 17.4 µs, the terrain 320 µs, the frame's `gpu_total` from
   +19–30% to +4.5–9%. Conditions: RTX 3060 Ti, 1280×720, the `ae-client --bench` scenes,
   `335e770` as the base (re-measured, it reproduces within 0.5%).
   - Binding 4 is the uniform-block array (`UNIFORM_BUFFER`, sized from the device). The frame blocks, the
     tileset table, the exposure settings, the lights' frame block and the engine programs'
     blocks live there. `Bindless::uniform_buffer` and its whole/slotted/per-slot forms own them
     through the same groups and retirement as every other class, and the class appears in
     `ExecutorStats::bindless_live`.
   - The array's size is `bindless::uniform_buffer_capacity`: the smaller of
     `maxPerStageDescriptorUniformBuffers`, `maxDescriptorSetUniformBuffers` and what
     `maxPerStageResources` leaves after the fixed classes, capped at 1024
     (`UNIFORM_BUFFER_MAX`). A device below 64 (`UNIFORM_BUFFER_MIN`) is refused at selection,
     with an error naming the limit. The RTX 3060 Ti reports 1048576 for both limits and gets
     1024. A fixed 64 was too few once the handle tables moved in: each fullscreen program holds
     two entries, 22 are live with `render/post` loaded, and a rebuild keeps the old set until
     the retired indices flush. `rebuilding_the_renderer_does_not_leak_handles` fills the array
     to the device's size under a running scene.
   - Storage blocks (the leaf, pose and particle buffers, and the graph buffers the demo binds)
     stay at binding 3. A `std140` block written as `readonly buffer` is a storage buffer to the
     driver, and that is what cost the time. The handle tables are a `uvec4` block in the
     uniform array too, so `AE_BUF(k)` reads a constant offset of a uniform block.
   - The `std140` qualifier keeps the byte offsets, so the CPU structs did not change.
6. **Identical frames are proven by comparing captures (B).** No second live path is kept. Step B
   adds `ae-tool capture-diff <dir-a> <dir-b>`, which compares the PPMs of two
   `AE_TEST_CAPTURE_DIR` runs byte for byte. Each step from C on captures at its base commit and
   after its change, and the step passes only if every capture is identical.

   The outline's in-process comparison would mean keeping two recorders per library pass. Today's
   GPU tests hash readbacks (`fnv` in `tests/gpu.rs`) but pin no frames, so captures are the
   reference.
7. **Modules never see handle values (F).** The host writes each program's sampled-intent handles
   into a per-program handle table, and the program reads `handles[i]` for intent `i`.
   - The program declares its uniform block as a std140 entry of the uniform-block array
     (binding 4; decision 5), indexed by a host push constant.
   - The shader's form is read by reflection, so the program table's wire format is unchanged.
8. **`VK_EXT_descriptor_buffer` is not required (G).** It is evaluated only if the measured CPU
   frame still shows descriptor work. With the per-frame writes gone (rule 2 and steps C–D), I
   expect it not to.

##### The shape

**Global set (step A, `crates/ae_render/src/bindless.rs`).**

- One `vk::DescriptorSetLayout`, numbered by `AE_BINDLESS_SET` in a new
  `shaders/bindless.glsl`. It is set 2 while old layouts still use sets 0 and 1, and becomes set 0
  in step E.
- Bindings and capacities (counted and reported like the light cuts):

| Binding | Class | Capacity |
|---|---|---|
| 0 | `SAMPLED_IMAGE` | 4096 |
| 1 | `SAMPLER` | 64 |
| 2 | `STORAGE_IMAGE` | 256 |
| 3 | `STORAGE_BUFFER` | 1024 (storage buffers and the uniform blocks) |

- All stages, all bindings `PARTIALLY_BOUND`.
- Index 0 of each binding is the fallback:
  - binding 0: a 1×1 white RGBA8 image, with a 2D-array and a uint twin at indices 1 and 2;
  - binding 1: linear clamp;
  - binding 2: a 1×1 RGBA32F image;
  - binding 3: a zeroed 256-byte buffer.
- The pool holds `frames_in_flight` sets.
- `bindless.glsl` declares the aliased arrays (decision 4), with
  `#extension GL_EXT_nonuniform_qualifier : require`. It also has `AE_BUFFER(name, type)` (std430) and
  `AE_UNIFORM(name, block)` (std140) macros. Both declare a block array at binding 3.
  - Storage images read with a format: declare one aliased array per format at binding 2.
  - Write-only storage images: use the format-less declaration. `shaderStorageImageWriteWithoutFormat`
    is already enabled.
  - Put `nonuniformEXT` at every index that is not dynamically uniform, for example a per-instance
    texture. Per-draw and per-push indices need none.

**Registry.**

- `Bindless { sets: Vec<vk::DescriptorSet>, slabs: [Slab; 5], pending: Vec<Vec<Write>>, … }`,
  owned by the executor and reached by library code through `&mut Bindless` at creation and load.
- `register_*` returns a typed handle, `ImageHandle { index: u32, generation: u32 }` and its
  siblings.
  - Only `index` ever reaches the GPU.
  - The generation is checked on the CPU wherever a handle is turned into an index
    (`Bindless::index(h)`). A stale handle yields the fallback index and logs once.
- Indices are issued in creation order from a FIFO free list, never by address or hash order, so
  bench scenes and captures stay seeded.
- `retire(h)` queues a fallback write for every slot. The index returns to the free list only
  after every slot has flushed it.
- `begin_frame(slot)` flushes `pending[slot]` and counts the writes in `ExecutorStats`
  (`bindless_writes`, `bindless_live[5]`).
- Writes come only from the render thread. `Recorder::record` and `SharedRecorder::record` read
  handles and never write.
- A resource that differs per slot, such as `vision_bufs[slot]` or a per-slot UBO, takes one index
  whose content differs per slot set (`register_slotted`).

**Graph resources (step B).**

- `ImageBinding` gains `sampled: Option<u32>` and `storage: Option<u32>`, and `BufferBinding`
  gains `storage: Option<u32>`. They are filled in the bindings loop in `Executor::execute`
  (`executor.rs:505-545`).
- The executor keeps `name → index` across bakes:
  - a resource that keeps its name keeps its index;
  - a new name takes the next index in declaration order;
  - a vanished name is retired.
- `set_graph` already calls `wait_idle`, so after a bake it writes the new physical views into
  every slot's set directly. This is safe only because the render thread calls `set_graph` before
  `begin_frame` and before any recording (`thread.rs:417-423` and `:570-573`). Keep that order:
  if `set_graph` ever moves after recording starts, it would invalidate a command buffer that has
  already bound the set. A debug assertion in `set_graph` checks that no frame is open. Aliased resources (`physical.members`) get separate indices that point
  at one view.
- A resource gets a sampled index only if its usage has `SAMPLED`, and a storage index only if it
  has `STORAGE`.
- The descriptor's image layout is the one the role transitions to:
  - `SHADER_READ_ONLY_OPTIMAL` for `Sampled`,
  - `GENERAL` for storage.

  A sampled depth image is in `SHADER_READ_ONLY_OPTIMAL` too: `Sampled` always transitions to it.
  `DepthRead` is an attachment role and reads through no descriptor. Its
  `DEPTH_STENCIL_READ_ONLY_OPTIMAL` would be wrong for a depth image that another pass samples.

  A frame-graph unit test pins this against `barriers.rs`.
- Externals:
  - The library-owned ones (`shadows.map`, `shadows.color`, `exposure`, the library buffers) are
    registered by their owner. The `externals` closure returns their handles in the binding.
  - Swapchain images and `readback.target` are never sampled and get none.
- The `.dot` goldens gain each resource's indices and nothing else
  (`AE_UPDATE_GOLDEN=1 cargo test -p ae_render --test golden`).

**Pipeline layout.** One shared layout from step E on: the global set plus one 128-byte push range
for all stages. 128 bytes is the guaranteed minimum. Until then, migrated passes put the global
set at index 2 next to their old sets. How handles reach a shader:

- Handles that change per draw or per frame go in push constants. These are the particles' depth,
  scene and packet images and exposure's inputs, which today are the per-frame writes.
- Fixed handles go in the pass's existing uniform or table data, such as the terrain's frame UBO
  or the models' material records.
- Model material records (`m.tex[k]`, `units_models.frag.glsl:28,37`) hold global sampled indices
  and a sampler index in place of `models::MAX_TEXTURES` slots.

##### Steps

**A. Device features and the registry.** No shader changes.

- Require the subset in decision 1 in `device.rs` candidate selection, including the core dynamic
  indexing flags. Check the capacities against the limits that apply without update-after-bind.
  Give a clear error, and enable the features.
- Add `bindless.rs` (layout, pool, per-slot sets, slabs, fallbacks, flush in `begin_frame`,
  stats).
- CPU unit tests:
  - creation-order indices;
  - a retired index is reused only after every slot has flushed;
  - a stale generation resolves to the fallback;
  - the capacity error names the class.
- GPU test: the executor creates the set, a frame runs, validation is clean.
  (`bindless_set_runs_a_frame`, with `graph_handles_survive_resize_and_rebake` covering B.)
- Record here what the 1.3 spec makes mandatory.

  **Recorded (2026-11-22).** Vulkan 1.3's required features (spec "Feature Requirements")
  include `descriptorIndexing`, `runtimeDescriptorArray`, `descriptorBindingPartiallyBound`,
  `shaderSampledImageArrayDynamicIndexing`, `shaderStorageBufferArrayDynamicIndexing`,
  `shaderSampledImageArrayNonUniformIndexing` and
  `shaderStorageBufferArrayNonUniformIndexing`. They do **not** include
  `shaderStorageImageArrayDynamicIndexing` or `shaderStorageImageArrayNonUniformIndexing`; both
  become mandatory only in Vulkan 1.4. Step A requires them anyway (decision 1's list), so a 1.3
  device lacking either is refused at selection. If that exclusion ever matters, the alternative
  is to keep the storage-image array's indices dynamically uniform and drop those two flags.

  Built: `crates/ae_render/src/bindless.rs` (layout, pool, per-slot sets, four slabs, fallbacks,
  generation checks, flush in `Executor::begin_frame`, limits check) and the feature/limit gate in
  `device.rs`. `ExecutorStats` gained `bindless_writes` and `bindless_live`.

**B. Graph handles and the capture diff.**

- Add the binding fields, name-keyed indices across bakes, the externals, and the goldens.
- Add `ae-tool capture-diff`.
- Test: a resize and a topology hot reload keep every surviving name's index. The arrays do not
  move and the bake count goes up.
- Take a full capture set at this commit (every GPU test with `AE_TEST_CAPTURE_DIR`). It is the
  reference for step C.

  Built: `ImageBinding`/`BufferBinding` carry the indices, `Executor` keeps `name → handles`
  across bakes and rewrites the new physical views directly after `set_graph`'s `wait_idle`, the
  `.dot` goldens carry the indices, and `ae-tool capture-diff` compares two capture directories.
  `graph_handles_survive_resize_and_rebake` checks that a resize and a topology rebake keep a
  surviving name's index. Library-owned externals still return bindings with no handles: they
  register when step C moves their descriptors. C–G are not built.

  Review fixes (2026-11-22, after `bc14e45`):
  - `set_graph` runs every frame. The same-signature path no longer calls `wait_idle` each frame.
    It re-keys, waiting for idle first, only when the graph's resource names differ from the
    registry's.
  - The descriptor layout comes from `Sampled` accesses only, not from `DepthRead`.
  - A retiring index stops resolving at once and cannot be retired, or freed, twice.
  - A graph image whose view kind changes (its layer count) under the same name gets a new entry.

  Still not built from this step's design: the unit test that pins the descriptor layouts against
  `barriers.rs`, and the debug assertion that `set_graph` runs with no frame open.

  Measured cost of A–B (2026-11-23, RTX 3060 Ti, `AE_BENCH_MACHINE=rtx3060ti`, machine idle,
  release). `ae-client --bench all` (17 scenes), alternating `afe4e62` (before M15) and `decc608`,
  two runs each. Every pass still binds its own sets, so this is the registry's overhead (the global
  set, the flush in `begin_frame`, the per-frame name check), not bindless against binds; that is
  step G.
  - `bench-diff`: base against base, 0 changes. HEAD against base: 0 regressions in the second
    pair. The first pair flagged `live-fox pass/water` (the known 4 µs or 177 µs per-process mode;
    HEAD's second run was 4 µs) and `live-puppet cpu_anim_upload` +52% (one run only).
  - GPU total per frame: −1.5% to +2% per scene, mostly +0.1% to +0.7%.
  - `cpu_frame`: about +3% (3–9 µs on 70–200 µs) in 14 of 17 scenes, within tolerance but
    consistent. The likely source is the per-frame name check (a `BTreeSet` of names and a string
    lookup per resource in `execute`). `cpu_record`: −3% to +6%; `palette` +13% from one slow run.
  - `near-fox pass/terrain`: 300 µs in both HEAD runs against 435–444 µs in both base runs, with
    no terrain change. Not explained yet; possibly another per-process two-mode pass.

**C. Sampled images and samplers.**

- Terrain bindings 6–11, 14–16 and 18–20, and water's samples.
- The post chain: tonemap, bloom, encode, composite.
- Exposure's inputs, which removes the per-frame write at `exposure.rs:443`.
- The particles' sampled images, which removes `particles.rs:2141/2332/2679`. Their own images
  register in `ensure_half`/`ensure_packets`.
- The units' shadow-map receivers.
- The models' 1024-array, which moves into binding 0, so `models::MAX_TEXTURES` goes.
- All samplers move into the sampler array.
- Acceptance: `capture-diff` identical, validation and sync validation clean.

  Built (2026-11-23, `29aeafc`). The terrain, water, CBT compute, units, models, post chain
  (tonemap, bloom, encode), exposure and every particle pass read their sampled images and samplers
  from the global set. Verified against `5635522`: all 61 GPU-test captures byte-identical
  (`ae-tool capture-diff`), 59 of 59 GPU tests pass with the validation and sync validation layers
  reporting nothing, and the workspace tests, `fmt --check` and clippy are clean.
  - `bindless.glsl` declares the aliased `texture2D`/`texture2DArray`/`utexture2D` arrays at
    binding 0 and `sampler` at binding 1. The push block is 128 bytes: eight pass words
    (`words`, `words2`; a pass can name them with `AE_PUSH_WORDS`), 16 image slots and 8 sampler
    slots. `AE_IMAGE(slot)`/`AE_SAMPLER(slot)` read a slot, which is dynamically uniform, so they
    carry no `nonuniformEXT`. The `_AT` forms take an index already resolved, such as a material
    record's, and mark it non-uniform.
  - Shadow maps: `samplerShadow ae_samplers_shadow[]` aliases binding 1, and
    `sampler2DShadow(texture2D, samplerShadow)` combines a depth image from binding 0 with the
    comparison sampler (GL_KHR_vulkan_glsl: the comparison comes from the sampler). `glslc -Werror`
    and `spirv-val` accept it. A first attempt added a combined `sampler2DShadow` binding, because
    dynamic indexing of it seemed to return "lit". The cause was `unitShadowAt` passing a global
    index where `AE_IMAGE` expected a slot, which looked the push table up twice and also broke
    the particle tint. That binding was removed. Decision 3 holds: no combined bindings.
  - The units' shadow map is a sampled index plus the comparison sampler, in sampler slot 4 of the
    terrain's and the units' tables.
  - Models: the 1024-entry `textures[]` is gone, and so is `models::MAX_TEXTURES`. `GpuMaterial`
    (320 bytes) carries global image indices and one global sampler per texture.
  - Particles: their layouts put the global set at 3, after set 0, set 1 and the lights at set 2,
    with empty layouts where a pass has none. Every particle layout has the same 128-byte push range
    in every stage, so the block stays valid across layouts. Each bind site binds the global set
    again. Table slots follow the old bindings: 0–6 for set 1's images, 7 the hills' shadows,
    8 the heights, 9 the puff.
  - Per-slot targets (half colour/depth/glow, OIT targets, packet colour/glow) use the new
    slotted handles (`Bindless::slotted_2d`, `update_slotted_2d`, also for storage images and
    buffers). Each slotted handle is one index whose descriptor differs per slot. A slot's set
    never points at another slot's image, which that slot may destroy on a resize while this one is
    in flight.
  - The per-frame image writes in `record_draw` and `record_meter` are gone. Still written while
    recording: exposure's vision buffer (step D) and the module `FullscreenProgram` (step F).
  - Differences from the design: the set-0 and set-1 sampled bindings of the particles stay in
    their layouts, unwritten and unused by the shaders, until step D removes those sets (done in
    D). Samplers are not deduplicated by create info: each module registers its own (TODO).
  - The step B unit test pinning descriptor layouts against `barriers.rs` is still not built.

**D. Buffers, storage images, uniform blocks.**

- Terrain SSBOs 1–5, 13, 17 and 21, and UBOs 0 and 12 (as std140 buffer blocks).
- The units' sets.
- The lights set, which ends the shared set 1.
- The particle pools, keys and indirects.
- The exposure histogram and image.
- The fullscreen UBOs, engine side.
- Storage images through binding 2.
- Acceptance: `capture-diff` identical. No `update_descriptor_sets` call is left in any `record*`
  function; a grep in the step's checks shows it.

  Built (2026-11-23, `e2086b7`). The terrain, water, CBT compute, the lights' culls, the units and
  models, every particle pass and exposure keep no descriptor sets of their own. Verified against
  `5635522`:
  - All 61 GPU-test captures are byte-identical.
  - 59 of 59 GPU tests pass, with the validation and sync validation layers reporting nothing.
  - The workspace tests, `fmt --check` and clippy are clean.
  - Handle tables (`bindless::HandleTable`): each pass has one storage buffer of global indices,
    written once at creation. Its own index is push word 8 (`AE_TABLE`), and
    `AE_BUF(k)` is the k-th index in it. Every per-pass buffer is either fixed or a slotted
    handle (`Bindless::per_slot_buffer`, one index whose slot-k descriptor is the slot's
    buffer), so no index changes from frame to frame and no table is rewritten. This departs
    from the design's "fixed handles in the pass's existing uniform data": a separate table
    leaves every CPU uniform struct untouched and gives every pass, including the passes without
    a uniform block, the same mechanism. The cost is one extra dynamically uniform load per
    buffer access, not yet measured (step G).
  - The table slots are listed in each shader family's include: `terrain_common.glsl`,
    `units_common.glsl` (the models' at 7–20), `particles_common.glsl` and
    `exposure_meter.comp`.
  - Former uniform blocks are `std140` buffer blocks aliasing binding 3, so their offsets are
    unchanged (checked with `spirv-dis`). Their buffers have `STORAGE_BUFFER` usage instead of
    `UNIFORM_BUFFER`.
  - Shaders keep their identifiers. Each block is an array (`ae_<Block>[]`), and a macro maps
    each old member or instance name to `ae_<Block>[AE_BUF(k)].member`. Three names collided
    with other members, so their buffer side is renamed: the terrain's vision planes are
    `visionPlanes` (the frame block has `vision`), the models' animation table is `animTable`
    (`u.anim`), and a local `u` in `blackBody` is `cu`.
  - Lights: `lights.glsl` takes its three handles (the frame block, the list, the clusters)
    from the including pass's table at `AE_LIGHT_BASE`: terrain 10, units 4, particles 14, and
    the culls themselves 0. The shared set 1 is gone from every layout.
  - Exposure: the meter takes terrain's vision planes as a slotted index in push word 2, so its
    last per-frame write is gone. The exposure image is a storage image at binding 2.
  - Particles: the four pipeline layouts are now one. The half targets' reference and froxel
    buffers, and the packets' masks, puffs and targets, are slotted and updated in
    `ensure_half`/`ensure_packets`.
  - Pipeline layouts are `Bindless::layouts(at)`: empty set layouts below the global one, at 2
    for terrain, exposure and the lights, at 3 for units and particles. Step E renumbers them.
  - `tests/bindless_only.rs` (no GPU) fails if a source outside `bindless.rs`, `pipeline.rs`,
    `fullscreen.rs`, `demo.rs` and `upload.rs` creates, allocates or writes a descriptor set, or
    if a shader outside its list declares a numbered set.
  - Still on their own sets: the module `FullscreenProgram` and the engine `BindlessProgram`'s
    set-0 uniform block (tonemap, bloom, encode). Both are the module contract's shape and move
    in step F, so the design's "fullscreen UBOs, engine side" item moved there. Also
    `demo.rs` (step E) and `upload.rs`'s mip generator (stays). The only descriptor write left
    in a `record*` function is `FullscreenProgram::record`'s (step F).

**E. Retire the per-pass layouts.**

- Delete the per-pass set layouts, pools and sets, and the `gpu_driven`-gated partially-bound
  flag.
- Every pipeline uses the shared layout. Renumber `AE_BINDLESS_SET` to 0.
- `demo.rs` moves too. `upload.rs`'s mip generator stays as it is: it runs once at upload, is not
  a frame pass, and needs per-mip views. The doc comment says so.
- `pipeline::set_layout` goes if nothing uses it.
- Acceptance: `capture-diff` identical.

  Built (2026-11-23, `ccba887`). The per-pass set layouts, pools and sets are gone.
  `Bindless::layouts()` returns the one global set layout, every pipeline binds it at 0, and
  `AE_BINDLESS_SET` defaults to 0. `bindless.rs` no longer creates the empty set layout that
  padded the old indices. Verified against `f4ca7b3`:
  - All 61 GPU-test captures are byte-identical.
  - 59 of 59 GPU tests pass, with the validation and sync validation layers reporting nothing.
  - The workspace tests, `fmt --check` and clippy are clean.
  - `demo.rs` moved: the filter's two storage images and its parameter block and the
    composite's two sampled images are push-constant indices, the demo's sampler is a global
    sampler, and the parameter buffer is a `std140` buffer block with `STORAGE_BUFFER` usage
    (its golden line now shows storage buffer 1). The demo's descriptor pool and per-(slot,
    pass) set cache are deleted.
  - `tests/bindless_only.rs` fails if a shader outside the post chain pins `AE_BINDLESS_SET`
    off 0 as well as if a source outside its exceptions creates a set; its source exceptions
    are now only `fullscreen.rs` and `upload.rs`.
  - `gpu_driven` no longer includes `descriptorBindingPartiallyBound` (the global set requires
    it), and `models`' error names only multiDrawIndirect and shaderDrawParameters.
  - Still on their own sets, for step F: `fullscreen.rs`'s module `FullscreenProgram` and the
    engine `BindlessProgram` (tonemap, bloom, encode), whose five shaders pin
    `AE_BINDLESS_SET` to 2 so their set-0 uniform block stays. `upload.rs`'s mip generator
    stays as designed, and `pipeline::set_layout` stays because it uses it.

  Review fix (2026-11-23, `14755ab`): the passes still made their own pipeline layouts (lights
  and exposure with a compute-only push range), against the design's one shared layout.
  `Bindless::pipeline_layout()` now owns it (the global set at 0, `Push` in
  `bindless::PUSH_STAGES`: vertex, fragment and compute), every engine pass uses it and pushes
  with the full stage mask, and only `Bindless::destroy` destroys it. The guard test also
  rejects a pipeline layout created outside its exceptions. 61/61 captures identical to
  `c872490`, 59/59 GPU tests, validation and sync validation silent. Each pass still binds
  set 0 itself; binding it once per command buffer is possible now but not built.

  Handles are retired, and samplers deduplicated (2026-11-23, before step F). A module
  registers the handles it makes inside a group (`Bindless::group`) and gives them back in its
  teardown (`retire_group`), so a full rebuild no longer leaks indices: `TerrainApp::create`
  retires the previous build's groups before it destroys their objects, and `retarget` does
  the same on its full path. `Bindless::sampler` now takes a `SamplerCreateInfo` instead of a
  created object: it creates one sampler per distinct create info, reference-counts the
  handles, owns the object, and destroys it when the last holder gives it back (after every
  slot has flushed the fallback). A sampler retired and asked for again while its object is
  still alive (some slot has not flushed the fallback) is revived in place, and its object is
  written to every slot again. The app's and
  the exposure's linear clamp sampler is the fallback's own create info, so both take index 0.
  `tests/bindless_only.rs` now also rejects `create_sampler`/`destroy_sampler` outside the
  registry (and `upload.rs`'s mip generator). New GPU test
  `rebuilding_the_renderer_does_not_leak_handles`: ten full rebuilds of the scene leave the
  registry's live counts at the baseline, `[21, 6, 2, 24]` (sampled images, samplers, storage
  images, storage buffers), where one rebuild used to add 13, 1 and 23; the scene registers
  seven samplers per build, and deduplication serves them with six indices. 61/61 captures
  identical to `c872490`, 60/60 GPU tests, validation and sync validation silent.

  Review fix (2026-11-23, `984e620`). `retarget`'s full path called `destroy`, which tore down
  tonemap, encode, bloom and the module's programs without a retire, so each full retarget
  leaked their slotted buffers (8 storage buffers in the test scene). `retire_handles` now
  retires the post chain, and `create` and the full path take the module's programs (retired,
  destroyed, declared again on the next frame), so an app created over a running one keeps no
  program whose buffers it gave back. A revived sampler used to keep whatever its slots held, which was wrong
  when `flush_open_slot` had already applied the fallback (it does not mark the retirement) or
  when no frame had applied the sampler's own first write; the revive now rewrites the object
  in every slot. The rebuild test runs with no module and with `render/post`, ten rebuilds and
  ten full retargets each, and checks each frame matches the first build's; with no module the
  live counts stay at `[21, 6, 2, 32]` after step F, where the first retarget used to reach 40
  storage buffers. New GPU test `a_revived_sampler_keeps_its_settings`: a NEAREST sampler
  revived before its first write, and again after both slots flushed the fallback, still
  samples NEAREST (the earlier registry gave LINEAR's `[191, 0, 64]`). Commits `984e620`,
  `2732e1d`. 61/61 captures identical to the step E captures, 66/66 GPU tests, validation and
  sync validation silent apart from the GPU-AV test's intended messages.

**F. Module contract.**

- `MODULE_VERSION` goes from 2 to 3. `PROGRAM_VERSION` (1) and the graph files' `"version": 1`
  stay, because the wire format is unchanged (decision 7).
- `fullscreen::reflect` learns:
  - `OpTypeRuntimeArray`;
  - separate `OpTypeImage` and `OpTypeSampler`;
  - push-constant blocks and their size;
  - the global set's bindings.
- `check` accepts exactly one of two forms and rejects a mix:
  - the old one (set 0: binding 0 the UBO, bindings 1.. the samplers);
  - the bindless one: only the global set, binding 0 as `texture2D`, binding 1, binding 3 for its
    std140 block and its handle table, and a push block of at most 16 bytes
    (`uniforms, sampler, handles, pad`).
- A version-2 module must use the old form. A version-3 module may use either, for this version
  only. The next bump drops the old form, and a TODO says so.
- The host writes each program's handle table once per bake. Indices are identical across slots.
- Move `render/post`'s three shaders and `render/default` to the bindless form, as well as
  `render/default.graph.json` and `render/post.graph.json` (their shaders change; the JSON does
  not). Update the docs in `ae-render-sdk` and in the `ae_render_abi::module` header ("Program
  table").
- Tests:
  - a version-2 module with the old form still loads and renders;
  - a version-3 module mixing the two forms fails at load and names the binding;
  - a program with 64 sampled intents renders, which no old layout allowed;
  - a retired handle draws the fallback and logs once;
  - a GPU-assisted validation run (new `AE_VK_GPU_AV=1`, test-only, apart from the sync-validation
    run) of a program that deliberately indexes past the count reports the error, and the normal
    scenes report none.

  Built (2026-11-23). Every fullscreen program now reads the global set; no shader pins
  `AE_BINDLESS_SET` off 0 and the per-pass form survives only for contract-2 modules (both the
  form and version 2 were removed at contract 4; see the leftovers below).
  - `MODULE_VERSION` is 3 and the host accepts 2 and 3. `RenderModule::version()` gates the
    form: a version-2 module's programs must use the per-pass form, a version-3 module may use
    either. `tests/module.rs` checks that a version-2 module still loads. (Contract 4 keeps
    only version 3 and the bindless form; the leftovers below record the change.)
  - `reflect` reads runtime arrays (`OpTypeRuntimeArray`), separate `OpTypeImage` and
    `OpTypeSampler`, and a push block's size (`push_bytes`, replacing the `push_constants`
    flag); aliasing declarations at one binding are deduplicated. `check` returns the
    `Form` and refuses a mix with the binding named
    (`test_mixed.frag`: "set 0 binding 0 ... mixes the bindless arrays with the per-pass
    form").
  - The bindless form: binding 0 `texture2D[]`, binding 1 `sampler[]`, binding 3 the handle
    table (the `std140` block moved to binding 4 in G) and a push block of at most 16 bytes
    (`uniforms, samplerIndex, handles, pad`; `sampler` is a GLSL keyword).
    `shaders/program.glsl` gives `AE_UNIFORMS`, `AE_PROGRAM_IMAGE(k)` and `AE_TABLE`; a
    program includes `bindless.glsl` with `AE_DECLARE_PUSH 0` and then it. The engine's
    tonemap, bloom and encode shaders and `render/post`'s three use it.
  - The table is per frame slot and written when its contents change, which is once per bake
    after the first frame. It is not one table written at bake time as this design asked: the
    engine's programs take their sampled images as `ImageBinding`s at record time (a module
    picks which image feeds `post.encode`), and a per-slot table never writes a buffer another
    slot may still read. The entries are the same in every slot.
  - Programs are built at `declare` (the trait now takes the registry) and register their
    handles in a group: `FullscreenProgram` and the engine `BindlessProgram` (tonemap, bloom,
    encode) own their uniforms' and table's slotted handles and retire them when a
    declaration is replaced. `render/legacy` is a contract-2 fixture module (deleted with the
    form at contract 4); its shaders compile with the engine's include path
    (`render/post/build.rs` and `graph_file::inline` add it).
  - Tests: `a_contract_2_module_renders_its_per_pass_programs` (deleted with the form; tint
    0.5/0.25/0.75 through a gain of 1/0.5/1 reads back as expected), `a_mixed_program_form_fails_at_load`,
    `a_program_samples_64_images` (one pass, 64 sampled intents),
    `a_retired_handle_draws_the_fallback_and_logs_once` (white, one log line) and
    `gpu_assisted_validation_reports_an_unbound_handle` (`AE_VK_GPU_AV=1` reports "Descriptor
    index 63 is uninitialized"; the bound frames before it are clean).
  - 61/61 GPU-test captures are identical to `c872490`; 65/65 GPU tests pass (the GPU-AV test
    reports its deliberate errors, nothing else does); the workspace tests, `fmt --check` and
    clippy are clean.

**G. Measurements and the descriptor-buffer question.** This step needs the user's consent first.

- `bench-diff` against `bench/results/baseline/` (`AE_BENCH_MACHINE` set): GPU time within each
  scene's tolerance.
- CPU frame: descriptor writes per frame before (from the step B commit) and after, from
  `ExecutorStats`.
- The cost of shader indexing: per-pass GPU time on terrain, models and particles.
- `VK_EXT_descriptor_buffer` is prototyped only if descriptor work still shows on the CPU frame.
- Record the numbers with their conditions.

  Measured (2026-11-23; RTX 3060 Ti, driver 620.73.04, 1280×720, `AE_BENCH_MACHINE=rtx3060ti`,
  `bench/results/baseline` from `335e770`, which reproduces within 0.5% when rebuilt and
  re-measured, so the differences are M15's, not stale-baseline drift). Before the fix below,
  `gpu_total` regressed 17–23% in every scene and 91 of 749 metrics failed `bench-diff`:
  - `pass/terrain` +20–31% (overview 302.1 → 396.3 µs), `pass/tonemap` +21–38% (16.4 → 22.5),
    `pass/shadows` +34% in the Fox scenes (4.55 → 6.09 ms), `pass/units cull` +46%,
    `pass/units pose` +21%.
  - The CPU frame was unchanged within noise (+3–12%, `cpu_frame` 100.1 → 103.5 µs in overview),
    so `VK_EXT_descriptor_buffer` is not indicated and was not prototyped.
  - The cause was the blocks: every former `uniform` block had become a `std140` storage buffer
    (decision 5 as originally written). Three A/B runs in a scratch worktree isolated it: the
    program blocks (tonemap 22.5 → 17.4 µs), the terrain frame block and tileset table (terrain
    396 → 322 µs), the units' frame block (shadows 6.09 → 5.52 ms). `nonuniformEXT` on the
    `_AT` macros and a smaller sampled-image capacity (4096 → 256) changed nothing. Decision 5
    carries the amendment; `Bindless` gained the uniform-buffer class at binding 4.

  After the fix (`crates/ae_render/src/bindless.rs`, the module contract still version 3):
  - 61/61 captures identical to the step E set; 66/66 GPU tests with validation and
    synchronization validation silent (the GPU-AV test's deliberate errors aside); the workspace
    tests, `fmt --check` and clippy clean.
  - `bench-diff` against `335e770`: 46 regressed metrics, down from 91, and 648 unchanged.
    `gpu_total`: overview 650.7 → 700.4 µs (+7.7%), close 508.4 → 547.5 (+7.7%), army 634.6 →
    679.8 (+7.1%), cliffs 1047.6 → 1094.8 (+4.5%), orbit 810.5 → 870.0 (+7.3%), palette 347.2 →
    378.5 (+9.0%), lights-200 753.8 → 818.1 (+8.5%), lights-4000 2023.1 → 2229.1 (+10.2%),
    near-fox 7257.6 → 8281.3 (+14.1%), army-fox 8593.8 → 9709.8 (+13.0%).
  - What was left after that was the handle tables themselves, still `uint` arrays in a storage
    buffer. Moving them into the uniform array as a `uvec4` block (`AE_BUF(k)` reads component
    `k & 3` of word `k >> 2`, a constant offset) recovered the rest: `pass/shadows` −13%,
    `pass/units pose` −14%, `pass/particles sim` −13%, `pass/units cull` −5–8%,
    `pass/terrain` −3–5% and the Fox scenes' `gpu_total` −10%. The tables hold 64 slots and
    every table buffer is the full 256-byte block.
  - Reading the handles into locals once at the top of `units cull` and `units pose` (the second
    candidate) measured flat: within ±1% on every scene, `gpu-army-fox` +2.4% against its 12%
    spread, `pass/units pose` and `pass/units cull` within their own spreads. It was reverted;
    with the table a uniform block the compiler already hoists the lookup.
  - Final `bench-diff` against `335e770`: **2 regressed metrics of 749**, 489 unchanged (the
    rest are added or removed scenes and workloads). `gpu_total` is +0.8% to +5.7%:
    cliffs +0.8%, army-fox +1.2%, live-fox +1.6%, near-fox +1.8%, scorched −2.2%, battle +2.7%,
    orbit +2.8%, army +3.5%, overview +3.5%, army-model-lights +3.5%, lights-200 +4.2%,
    close +4.3%, lights-1000 +4.6%, lights-low +4.6%, palette +4.9%, lights-4000 +5.7%.
    The two regressions:
    - `gpu-army-model-lights/pass/water` 189.4 → 261.1 µs: that pass reports a 161% spread and
      moves by ±100 µs between runs of the same build, so the ratio is noise.
    - `gpu-lights-200/pass/lights` 48.4 → 53.3 µs (+10.1%, spread 3%): 5 µs of a 785 µs frame
      (0.7%), the light cull and list still on the storage-buffer path. `lights-1000` is +8.6%
      and `lights-4000` +5.7% on the same pass.
  - Nothing was re-baselined over a regression; `bench/results/baseline` stays at `335e770`.
    The runs are under `bench/results/m15-g` (before the fix), `m15-g-fix` (blocks as uniform
    buffers), `m15-g-tables` (the handle tables too) and `m15-g-locals` (the reverted locals
    variant).

##### Leftovers (done 2026-11-25)

- **Contract 4 drops the per-pass fullscreen form.** `MODULE_VERSION` is 4; the host accepts 3
  and 4 and refuses 2 at load. `fullscreen.rs` has only the bindless `Form`; `check` refuses a
  per-pass binding (the uniform block or a combined image sampler) by binding and names contract
  version 4. `test_post.frag`, `test_post_storage.frag`, `test_post_push.frag` and
  `render/legacy` are deleted; M16.5's shore reader moved to the bindless form, and
  `tests/bindless_only` no longer exempts `fullscreen.rs`, `test_sample_shore.frag` or the
  `test_post*` fixtures. `tests/module.rs` checks that version 2 is refused and version 3 still
  loads.
- **The graph-name hash is cached.** `Executor` keeps an FNV-1a hash of the reachable resources'
  ids and names and the handles by resource id. `set_graph` compares one hash instead of
  building a `BTreeSet` from the names, and `execute` indexes the handles instead of hashing each
  resource's name into the map. A rename with an unchanged topology still re-keys the handles
  (the hash differs); a rebake rebuilds both. Step B measured the old check at ~3% of
  `cpu_frame`; no benchmark was run for this change.
- `tests/bindless_only` also lists `text.rs` and its two MSDF shaders, which own a small fixed
  set by design. The game UI pass (`ui.rs`) is on the global set since game UI slice 4.
- Tests: `cargo test --workspace`, `tools/fmt.sh --check` and clippy are clean. The four affected
  GPU tests pass: `graph_handles_survive_resize_and_rebake` (now with a rename),
  `a_per_pass_program_fails_at_load`, `a_program_samples_64_images` and
  `a_unique_water_shore_consumer_keeps_its_bake_live`.

##### Not part of M15

- Buffer device addresses for buffers.
- Bindless vertex or index buffers. Nothing uses vertex input.
- Texture streaming.
- The editor's and the frame-graph visualiser's names for handles. The visualiser shows indices
  from the `.dot` goldens. Naming waits for the editor.

### M16 — RedAlert-graphics survey and port (water first, priority: medium; done)

`~/RedAlert-graphics` is the C++/Vulkan reconstruction of RA3's look: `src/draw.cpp` holds the
frame's pass order, and `README.md` documents each shader it rebuilds, its parameters and its
cost. The plan already lifted its CBT/LEB terrain and its decal look; M7 ported the water's
surface composition only (no reflection, refraction, underwater pass or displaced surface).
This milestone surveys the prototype and ports the pieces that read well at RTS distances.
**Only water is fixed scope now**; everything else is decided when it is implemented, against
the prototype and the frame budget.

**Committed: the water stack.**
- Pass order, from `src/draw.cpp` (~240-490): wave-particle simulation into a displacement
  texture → churn target → separable blur → adaptive ocean LOD (CBT/LEB, `src/water_lod.cpp`,
  `cbt_*`) → shadow map → planar reflection (geometry only, mirrored across the water plane,
  sky excluded) → opaque scene → refraction copy → underwater pass into the copy (depth tint,
  caustics, submerged-unit treatment) → bubbles into the copy → water surface
  (`ocean.frag`: `refraction + reflection × .5 + environment × fresnel × 2 × shadow`) →
  submarine overlay → spray over the water.
- In our renderer that becomes library passes over new resources: `water.displace` (compute),
  `water.churn`, `water.reflect` (a mirrored terrain + units pass), `water.refract` (a
  scene-colour + depth copy), `water.underwater` (full screen), `water.draw` (replacing
  today's flat quad with a displaced surface), `water.spray` and `water.bubbles`. The frame
  graph's ordered writers and depth roles already have the shape; the pass library, goldens,
  modules and graph files grow with them.
- The surface mesh: today water is one quad at the water level and the depth test decides
  coverage, so there is nothing to displace. Port the demo's adaptive ocean mesh, or start
  with a fixed grid over the map; the demo's error metric (analytic swell + measured
  displacement curvature, `cbt_error.comp`) is the reference. Measure at our cameras and map
  sizes (the demo's ocean square is 2.6 km; our maps are 10 km).
- Displacement: wakes and blast rings as wave particles (`particle.*`, `wave_particle.glsl`,
  `particle_churn.*`, `gpu_particle.*`, `blur.comp`), which produce the height/normal field
  the surface reads. Emitters come from the observer's view stream (hull positions and
  speeds, impact events), so fog of war hides them and nothing enters the sim digest.
- Data: absorption, wind, swell, foam, caustics and the RTS visibility aids become map or game
  settings rather than constants.
- Budget: the demo's own costs are in its README (blur 0.27-0.36 ms, ocean draw, reflection,
  refraction, underwater pass at 1280x720 on an RTX 3060 Ti). Today our whole frame is about
  0.4-0.6 ms for terrain + units at 720p; the port agrees a water budget when the first scene
  runs. `--bench` gains water scenes (overview, army, close, underwater) recorded like the
  others.

**Candidates, decided at implementation time** (the user's list; each entry says what the
prototype does and what our side needs):
- **Reflection, refraction and underwater passes.** Reflection is a real mirrored pass: flip
  the camera across the water plane, draw only terrain/units above it (sky and water excluded),
  break it up with the detail normals, weight it by Fresnel. Refraction is a scene copy
  distorted by the surface normal, with the depth growing the bend and a small blur; 0 A.D.'s
  colour-delta guard rejects samples that would pull above-water geometry down. The underwater
  pass runs after the opaque scene and before the water: it reconstructs world position from
  depth, tints by absorption (RA3's 1D depth LUT), adds baked caustics projected along the sun
  and scaled by the shadow map, and writes the refraction copy. Ours needs a scene copy, a
  depth-sampling full-screen pass and a policy for what the copies may contain (see
  visibility).
- **How to paint terrain and underwater units.** The sea floor gets weed/rock patches, sand
  ripples and fine grain so the refraction does not read as a blur; material tilesets already
  give us the layers, so add underwater layers and caustic lighting to them. Submerged units
  are lit by the sunlight that reaches their depth and tinted by the water above them
  (`SUB_TINT`, with `SUB_KEEP` so paint stays readable and a `SUB_TINT_MAX` cap); RA3 also
  offers a soft outline, a darkened surface silhouette and an after-water overlay
  (`submerged.frag`) as player aids. Decide which aids fit an RTS camera.
- **Underwater particle effects, including bubbles.** The demo's bubbles are spray records
  with negative gravity: clusters of eight few-centimetre bubbles, wobbling as they rise,
  clear in the middle, mirror-rimmed, sun highlight on top, a flat dot under two pixels, lit by
  the light that reaches their depth, drawn into the refraction copy after the underwater pass
  and so bent and softened by the water. Propellers emit them; ships' wakes do not. Blast
  splash and bow spray are separate ballistic clumps with soft-particle fades, a flip-book
  stamped into the displacement/churn targets and whitewater fading over seconds. Our particle
  pool would need a second, depth-aware class (in the copy, not over the water), emitters from
  the view stream, and a decision on how much of the flip-book simulation to port.
- **Water effects like wakes and sprays.** The prototype's wakes: wave particles at stern and
  bow drifting outward at the Kelvin half-angle, amplitude fading with age, churn in a second
  target (normals, not foam colour), a blur that shapes both, displacement limits that ease
  rather than clamp, and blast rings scaled by the crater radius (cavity, jet, rings, spray,
  whitewater) with shallow-water breaking. At RTS distances wakes are a few pixels: decide a
  distance at which they are drawn (near camera only) and a cheaper far path.
- **Units visibility questions for RTS.** Reflection, refraction and the underwater pass can
  each leak a unit the observer cannot see, and a reflection of a ghost would be a lie. Draw
  only the observer's view stream into every copy, and define what a blip, a ghost or an
  explored-only cell reflects (probably nothing). A submerged unit is invisible without
  sonar/line of sight; the visibility aids above are presentation, not simulation. The
  renderer receives submerged/visibility state from the view tables, never from the sim.
- **Underwater view.** The demo clamps its camera above the water, so this is new design: when
  the camera dips, a full-screen water fog/tint, the surface seen from below (Snell's window,
  underside shading, no sky), bubbles and particles in the volume, and a blend at the crossing.
  Decide whether the RTS camera is ever allowed below the surface, and what the game does when
  it is.

**Also in the prototype, not committed** (decide by what the first water scene needs): cloud
shadows, the sky, the decal merge/cloud clusters, its bloom technique (we have our own), the
flip-book particle systems, and the shore travel-time field and caustic bake (we would compute
these in `ae_map` or a bake step, not per frame).

Steps:
1. Survey: run the demo, capture reference frames at RTS-like cameras, and write
   `docs/water.md` with its passes, resources, parameters and costs; decide the candidate
   pieces above.
2. Data and bake: absorption/wind/swell/foam settings, a shore travel-time field and a caustic
   texture (map bake or runtime), so the shaders have the demo's inputs.
3. Reflection and refraction copies: the passes and graph resources, the water sampling them,
   and the RTS benchmark scene definitions.
4. Underwater pass and unit painting: depth-reconstructed tint and caustics, submerged-unit
   absorption and the chosen visibility aids.
5. Displacement, wakes, spray and bubbles: emitters from the view stream, the surface mesh,
   and the near/far LOD decision.
6. Underwater view and the visibility policy across every water pass, then tuning.

The remaining work has three deliveries. Each has one approval and one full verification run
on the integrated change. Run focused tests during implementation.

- **M16.9–M16.14** delivers refraction, sonar, submerged unit painting and client visibility
  checks for both water copies.
- **M16.15–M16.18** delivers CBT displacement, riding hulls, wakes, impact rings, spray and
  bubbles, with shared visibility checks.
- **M16.19–M16.21** delivers the underwater camera, quality fallback, resize checks and final
  captures. Benchmark execution and budget tuning require explicit consent.

Verification:
- Captures against the demo at the same view (same map, sea floor and camera) for colour,
  reflection, refraction, foam, wakes, spray and bubbles, with the numbers in `docs/water.md`.
- GPU tests: reflection shows only above-water geometry; refraction bends the floor but never
  paints a unit above the water; the underwater tint matches the depth LUT; bubbles land in
  the refraction copy and not in the scene; a submerged unit is absent from an observer's
  reflection, refraction, underwater pass and overlay without line of sight; water switched
  off is byte-identical to today.
- Validation and synchronization validation clean; `bench-diff` with the new water scenes and
  no regressions in the existing ones; no sim digest changes.

Not decided: adaptive ocean mesh (CBT) versus a fixed grid at our map sizes; a real mirrored
reflection versus a cheaper screen-space approximation; which wakes/blasts are view-side
(visual only) and which need a synced water field (submarines, amphibious gameplay); the
visibility policy's details; whether the underwater pass runs always or only near/below the
surface; how the copy layer exposes submerged state to the renderer (a view field or a mask).

### M16 progress

**M16 is complete (2026-11-25).** Stage 1 (survey and baseline) was built first; the tiers,
deliveries and the benchmark sign-off followed. The milestones and stage gates are in the M16
plan; this section records what exists, what is open and what was measured.

- **M16.1 baseline gates.** `crates/ae_render/tests/data/m16_baseline.txt` pins one FNV hash
  per pre-M16 fixture on the crossing maps: dry (the land crossing), wet M7, wet with the
  observer's looks and a fixed vision feed (line of sight to grid column 17, explored to 19,
  so the lake straddles the sight boundary and the river is unseen), and wet with the surface
  switched off (the water crossing), at 320x180, eight frames (fixed time 8/60 s), shadows
  on, keyed by GPU name and `driverVersion`. `tests/gpu.rs` `m16_baseline_*` renders them;
  on an unknown device the test prints the four hashes and skips. A water shader that
  ignored vision failed the observer fixture when the pass was bypassed. The advisory
  SPIR-V gate is `tests/spirv.rs`: every shader `build.rs` compiles is pinned by its binary
  hash in `tests/data/m16_spirv.txt` together with the compiler's identity (all of `glslc
  --version`: shaderc, glslang and SPIRV-Tools). On the pinned toolchain a hash difference
  is shader drift and fails. On a different compiler the hashes are advisory (the differing
  files are printed) because a supported compiler may emit different but valid SPIR-V;
  `AE_STRICT_SPIRV=1` requires the pinned toolchain. `GLSLC` is a registered build input,
  so a changed compiler recompiles and restamps, and `AE_UPDATE_SPIRV=1` moves the pin.
  With real glslc 2026.3 and 2026.1 (six and 27 differing binaries, all `spirv-val` clean)
  the default run passes and the strict run refuses the toolchain; a one-constant edit to
  `water.frag` still fails on the pinned compiler.
- **M16.2 coast fixture.** `ae_nav::scenario::coast_terrain(cells)` and
  `coast_starts`: a coastline, a beach, a 0-4 m shelf with sand/rock/weed beds, a drop to a
  30-34 m basin and a river with a mouth and one ford, water at 42 m. `Map::Coast`,
  `ae-client --map coast`, `ae_map` export/load round trip and the GPU test
  `coast_fixture_renders` all use it; `NavPlugin::new(Map::Coast, cells)` carries the
  generated starts, so `map_starts` emits them and the archive test keeps them on dry land.
  `crates/ae_nav/tests/coast.rs` pins the terrain digest
  and the five-class plan's 300-tick state hash at 0x7c54f08fc077ebad and 0xa751bf4a0d039c3a
  (768 cells; identical at 1, 2, 4 and 8 workers, and the classes keep their media on every
  tick).
- **M16.4 water settings.** `ae_map::WaterLook` is `map.json`'s optional `water` object
  (absorption per channel, shallow/deep radiance, wind direction and speed, swell
  amplitude and length, foam, caustic scale, the submerged-unit limits and the outline
  aid); every field defaults to the M7 values and the serde defaults leave an archive
  without the object byte-identical. `ae_render::water::{WaterParams, params}` mirror it
  without depending on `ae_map`, their defaults tied to the shader sources by a table test;
  `TerrainApp::with_water_params` carries the look for the rich tiers (M7 ignores it) and
  the client converts field by field. `--water-quality off|m7|reflect|refract|full`
  selects the tier. M16.20 switches the wet default to `full`.
- **M16.5 shore field and caustics.** `crates/ae_render/src/water/shore.rs` bakes the shore
  travel-time field from the ground height texture with a GPU jump flood (seed, halving
  steps, JFA+1, resolve; R16F, one texel per height sample, zero at the waterline and rising
  seaward). The seeds are integer texel coordinates (RG16UI), exact at the 2560-cell default
  and the 8192-cell archive limit. `water.shore` is a conditional compute library pass and
  `water.shore` a library image; the app marks it dirty from a terrain update's cells (its
  edit hook) and the pass records only then, rebuilding in full: a new waterline can be the
  nearest shore for a wedge of the sea, so values change only where it is. No offline bake.
  `water.caustics` is a deterministic tileable 256² RGBA8 web whose base pattern is computed
  on the CPU and uploaded once; `upload::image_mipped` makes its mip chain on the GPU, and
  the graph executor starts the image in the upload's layout so a first read keeps it.
  The engine's own graph bakes both only when asked (`TerrainApp::with_water_data`, off for
  M7); a graph file or module may name either as a `library` resource and the host fills in
  the image descriptor, so a graph that declares them allocates the data before wiring and
  M7, water-off and dry scenes allocate nothing. A module's explicit descriptor for either
  image is checked against the allocation before the reload commits: its usage must be a
  subset of the bound image's, and its samples, layers, mip levels and aspect must match, so
  a graph cannot claim an attachment usage the image lacks. A library resource is declared
  once by name: a second `water.shore` (or any other library resource) would bind the same
  host object under another resource id, so a writer for the first is not a dependency of a
  reader of the second and the unrooted bake is pruned; the module path refuses duplicates
  by name, as the JSON loader does. GPU tests probe the coast field
  (zero at the waterline, monotone seaward, tens of seconds in deep water, a raised river
  island changes only its neighbourhood, and exact seeds on a 2561-wide map), the app's
  first bake, clean skip and re-bake through a real terrain edit, that M7/off/dry allocate
  none, that a first graph read keeps the uploaded caustics, and that an exhausted registry
  leaks nothing; library tests check both descriptors, the library-image placeholders, the
  unsupported usage/sample/layer/mip/aspect refusals, duplicate declarations, and that a dry
  scene cannot declare them; module-level GPU tests declare the water images from a real
  render module (an attachment usage is rejected by name and the live graph keeps drawing, a
  duplicate `water.shore` is refused on load and on reload while a unique producer bakes and
  reads nonzero travel time, and a canonical sampled caustics descriptor loads). A candidate
  graph is baked with the executor's own
  validation before the water data is committed or the module is counted as loaded, so a
  graph the executor would refuse leaves the running module, its resources and its clean
  bake in place and the frame keeps drawing. A full offscreen retarget retires the water
  images' bindless handles with the other recreated objects, and the registry drops queued
  writes for an index when it retires it, so no slot applies a destroyed view. The M16.1
  frame gate is green.
- **M16.6 tier framework.** Render-module ABI v3 carries wet-scene requests for reflection,
  refraction, waves and underwater volume. The render SDK exposes the four bits in
  `DeclareEnv`, and graph files use `water_reflect`, `water_refract`, `water_waves`
  and `water_volume` on resources and passes. The graph contract checks complete tiers,
  their producers and consumers, and the volume dependency on refraction. The app tracks
  ownership through `WaterTiers` from the live passes in the baked graph. Modules whose
  graphs have no rich water passes use the M7 surface.
- **M16.7 instance columns and shadows.** Unit streams now carry water depth in metres and observer
  state. `ae-client` fills depth with zero until games expose dive depth, passes through
  the observer's state, and uses Own for unfiltered streams. The shared shader eligibility
  rule (`eligible` in `units_common.glsl`) accepts Own and Seen. Darts and opaque and masked
  models apply it in their shadow casters (`units_shadow.vert`, `units_models_shadow.vert`
  and its masked variant), whose `m16_spirv.txt` hashes were re-pinned for the check. Blips
  and ghosts still draw in the scene. The M16.1 observer frame was re-pinned for the removed
  blip shadows.
  `units.rs` tests tie the shader's column and view-state defines to the Rust constants,
  and the client's stream test ties `RowState` to them.
- **M16.8 planar reflection.** `--water-quality reflect` uses a mirrored reverse-Z camera
  and clips terrain and units at the water plane into half-resolution HDR colour and depth.
  The reflection redraws terrain from the current CBT and culls observer-eligible units into
  its own indirect lists. Reflected geometry uses sunlight, sky and the hills' shadows. Units cast no shadows in the reflection.
  The water surface samples the colour with its Fresnel weight and wave normals. Clear pixels
  use the analytic sky. Native, WASM and JSON default graphs agree, and the coast GPU test
  checks the reflected tower, clear sky and filtering of blips, ghosts and submerged units.
  As with the other unit draws, a graph with `units.reflect` needs a `units.pose` pass.
- **M16 delivery 1 (M16.9–M16.14).** `refract` and `full` use the HDR refraction
  copy, reverse-Z depth, absorption and sun-projected caustics with scene shadows.
  Submerged darts and models carry a paint marker and can use the optional outline.
  In these tiers the units' cull, draws and shadow casters (`*_sub` variants) all place a
  submerged row at its depth, so a diving hull casts from where it is drawn.
  `units.water_overlay`, like the other unit draws, needs a `units.pose` pass.
  Sand ripples, grain, weed and rock layers dress the seabed. The three default
  graph entry points agree.
- Crossing includes a ship-profile submarine and sonar-equipped vessels. Enemy
  submerged units require sonar. The two water copies exclude hidden units, blips,
  ghosts and explored-only rows. Observer switching clears the impact and particle
  feeds and resets view history. The Crossing opt-in re-pins its world digest.
- **M16 delivery 2 (M16.15–M16.18).** `full` now adds a camera-centred
  displacement patch with Kelvin wakes, expanding impact rings and foam.
  A separate conforming water CBT refines the surface against the filtered
  waves and floating hulls sample their height and slope. Sorted and
  packets partition at the displaced surface and draw the underwater list
  into refraction with its wet mask intact. The client emits eligible bow
  spray, splash and bubbles for any game's floating and submerged rows. Visibility tests check that hidden rows and
  contacts do not start effects, that live effects decay after loss of
  sight, and that an observer switch clears them. Native, WASM and JSON
  plans agree. The M16.1 frame pins and earlier shader binaries still match.
- **M16 delivery 3 (M16.19–M16.21).** The water volume grades submersion per pixel from the
  displaced waterline and the camera near plane. Water-to-air Fresnel shapes Snell's window.
  Exposure and tonemap read the volume output. `full` is the wet-map default in the client.
  The host falls back to M7 when the target lacks a required rich format or usage. The quality
  ladder has native, WASM and JSON graph goldens and GPU coverage for resizes and the water
  switch. The underwater GPU probe checks the Snell window and fog from 3 m below, the 16-step
  surface crossing and byte identity above the water. Final coast captures and the underwater
  camera command are in [water.md](water.md). Page Up/Page Down move the camera's orbit point
  off the ground (Home returns it), so the interactive camera can look up from below the surface.
  Over water the wheel zooms to 5 m instead of 20 m, so zooming in reaches the seabed. The
  eye keeps out of a 2 m band around the water level (the swell would carry it in and out),
  and the underwater light falls from above and with depth, so up and down stay legible.
- **M16 delivery 4 (prototype parity).** `full` ports the prototype's pieces instead of
  cut-down versions: its three-train swell and static displacement, wave particles in closed
  form (Kelvin wakes laid per metre of path, 24 s churned trails, blasts with a crater stamp,
  three ring waves and a boil), RA3's 21-tap blur with derivative taps, `ocean.frag`'s normal
  stack (wind-ripple loop, untiled churn facets), its teal environment composition, breakers
  timed by the shore field (now baked and sampled by the default waves graph), and impact
  whitewater. A shell landing in the water throws a spray column instead of a fireball. The
  coast takes the prototype's sea and runs a shipping lane. Riding hulls now cast and reflect
  from the waves, and the culls widen floating rows by `WAVE_BOUND`. `--capture-seconds`
  captures live wakes and rings. RTS-scale departures and captures are in
  [water.md](water.md) "The prototype's pieces in `full`". The GPU costs are in
  "M16.21 measurements" below.
- **M16 delivery 5 (RTS-scale water fixes).** After delivery 4 the coast still read as clear
  water over a sharp seabed, with stripes, a weave, lane-like wakes and a sea that turned
  saturated from afar. Causes and fixes, in [water.md](water.md) "The prototype's pieces in
  `full`": the seabed kept the beach sand's ripple normals (now the floor's own normal); the
  caustics were a lattice of sines (now a jittered cellular web, faded out before its
  threads reach a few pixels, where its two copies wove); the coast look now absorbs about three times as fast over its 0.8-4 m shelf, and
  the floor is broad soft weed beds blurred with depth; the water's in-scatter is fogged; and
  wakes are lengths in hull radii, not times (the coast convoy's peak live records fall from
  42,699 to 8,809), with a frayed, wandering trail, emission just outside the patch (a hull
  outside it emitted nothing, the likely cause of trails cut after a pan), and bubble
  lightening only on young churn. The `refract` tier's frames
  change with the shared seabed and underwater pass; M7 and `reflect` are unchanged.
  Afterwards: the terrain LOD refines where a node crosses the water level, where its
  from-above discount had drawn the coast's river bed as sand triangles above the water
  and, from afar, lost it between its vertices (all tiers' wet frames change; the wet M16
  baselines are re-pinned, the dry one holds). The extra waterline leaves are measured in
  "M16.21 measurements" below.
- M16.10 defines the four coast benchmark scenes. `water-under` uses the new underside and
  volume passes. Measurement and budget sign-off are in "M16.21 measurements" below.
- **M16.3 survey.** `docs/water.md` records the prototype's pass order, resources,
  parameters and published costs, and maps every prototype pass to its `library.rs` pass
  and tier flag. It has three paired prototype/engine captures (overview, fleet, close), a
  standalone prototype blast capture, and an engine-only
  below-surface capture, each at a documented camera. The prototype has no camera command
  line and clamps its eye above the plane; its captures used a temporary checkout copy
  with a `--camera` option, and there is no prototype below-surface capture (as the
  research brief found).
- The displaced surface uses CBT and the reflection is half resolution.
  M16.21 groups per-pass costs,
  scale and mesh tuning, and the budget check when the user consents to measurements.
- Crossing uses dart meshes by default. The floating-unit draw supports both
  darts and supplied hull models.

#### M16.21 measurements (2026-11-25; M16 complete)

Measured with the user's consent on an idle machine (RTX 3060 Ti, driver 620.73.04,
`AE_BENCH_MACHINE=rtx3060ti`), release, offscreen at 1280x720, 60 warm-up frames plus one
second, 300 measured frames, one process per scene. Two complete `full` runs agree within
`bench-diff`'s 10% tolerance on all 192 metrics: `gpu_total` within 0.3%, GPU passes over
20 µs within 1.9%, the CPU frame within 5%. The full write-up and the commands are in [water.md](water.md) "Benchmarks (M16.10,
M16.21)".

- `ae-client --bench water-overview,water-fleet,water-close,water-under` gained
  `--bench-water-quality off|m7|reflect|refract|full` and `--bench-reflection half|full`; the
  records also carry `water_triangles` (the surface's drawn triangles in the last frame),
  `water_tier` and `reflection_scale`. `WaterMesh` copies its indirect draw count out once a
  frame, which is read after the GPU finishes.
- `full` totals: overview 1,272.5 µs, fleet 1,162.0, close 1,133.5, under 907.8. The water
  stack (blur, CBT LOD, surface, underwater, volume, emit/splat/churn, reflection) is
  563–632 µs of those frames. `m7` is 740.6, 678.2, 614.8 and 283.3 µs; `reflect` adds
  4–12% and `refract` 7–13% over `m7`, while `full` adds 71–221%. The prototype's blur is
  96–106 µs here (214 under the surface) against its published 0.36 ms.
- The surface's drawn triangles: 21,440 (overview, 1,340 leaves), 6,048 (fleet), 3,824
  (close) and 96 (under). At a 0.25 px split target the overview draws 73,920 triangles and
  changes 1.23% of channels by a mean of 0.019 codes (max 29, p99 1) for +43 µs in the
  surface pass and +2.7% in the frame; the close camera changes 0.67% (mean 0.009, max 9,
  p99 0). Half resolution stays for the reflection: a full-resolution comparison costs
  +82 µs on overview (+6.5%) and +27 µs on close (+2.4%) and changes 0.13–0.14% of channels
  (mean 0.002–0.004 codes).
- Waterline terrain refinement, against the pre-M16 tree on the same M7 scenes: leaves rise
  2.0–4.5× (overview 266,700 → 1,207,200 over 300 frames, orbit 1,021,999 → 2,076,211) and
  the terrain draw rises 10.0–14.3% in those two views and 0.3–2.5% elsewhere; `gpu_total`
  stays under the 10% time tolerance, which hides a rise of about 6% (+44 µs of terrain at
  overview), and the 8c5cbb9 records were not kept to read the change back. `bench-diff` (pre-M16 against this tree) reports 867 metrics, 520
  unchanged, 21 regressed, all of them these leaf/drawn counters and the overview/orbit
  terrain draw. The CPU benches report 707 metrics, 0 regressed against the previous
  baseline. `bench/results/baseline` is re-recorded at this closing commit with all 24 GPU
  scenes (the four water scenes and the three scar scenes included) and the CPU suites, so
  the next milestone diffs against M16. The budget is signed off at 0.91–1.27 ms per frame
  with 0.56–0.63 ms of water.
- Deliberate test-data change: the four M16 frame-gate hashes were re-pinned. They had
  already changed at `0bc8f83` (the decal relief commit's roughness-aware sky specular and
  heightfield scars); the M16 water frames themselves are unchanged by this work.
- Found on the way, in the decal relief's overlap clearance: it filtered candidate
  occluders by word 7, which is opacity, instead of word 13, the relief height range, so a
  flat neighbour decal made a relief decal fall back from cone tracing. The filter is
  fixed, and `decal_normals_follow_the_footprint_and_compose` passes again. The GPU-suite
  guard also now names `decals_relief.rs` and its two one-shot cone shaders as exceptions,
  since that upload-time pass still owns its set; it is not a frame pass.

## Unit rotation interpolation

The client matches unit rows across ticks by key and writes the previous rotation as four
quaternion columns. A new row or a row whose observer state changes starts at its current
rotation. The renderer uses shortest-arc SLERP with the same alpha as position interpolation.
Darts, models, culling, and shadow casting read the same blended transform. The GPU pose pass
also uses SLERP for bone rotations between evaluated tick poses. Both paths use normalized
linear interpolation for nearby rotations. The GPU terrain fixture checks a dart's silhouette
a quarter of the way through a turn.

Games can call `RotationSnap::snap()` on the tick they change a unit's facing. The client then
uses the new rotation for both endpoints, so position and bone animation still interpolate.
The scripted Foxes use it when they resume walking in the opposite direction.
`Anim::turn_now`, `move_now`, and `scale_now` snap a bone's rotation, translation, or scale,
respectively. Each command is equivalent to a zero-speed target and applies independently
when several commands affect the same bone.

## Reflection unit cull (2026-11-25)

The M16 `full` tier, the client's default since M16, drew every observer-eligible
unit a second time into the planar reflection. The mirror cull tested the mirrored
frustum only. With the 10k-Fox camera from the regression report (`--game scripted
--units 10000 --model …/Fox.glb --camera 2900,17900,600,0.4,0.7`), no water is on
screen, yet `units reflect` took 1.75 ms of a 1280×720 offscreen frame. The fox
bench scenes did not show this because they default to `m7` (`bench.rs`
`options_for`).

The mirror cull now keeps a unit only when its sphere reaches above the water level
and its mirrored screen box can land on water. The box is widened by the water's
clamped sample shift (`REFLECT_SHIFT`, 0.08 UV per axis) and tested against the
terrain's min pyramid through the wave slab. [water.md](water.md) "Which units the
reflection draws" has the test and its limits.

On the report's camera, `units reflect` falls to 0.003 ms and the frame is
bit-identical. Three coast captures with 2,000 Foxes across beach and shallows are
bit-identical to the tree without the cull. The clamp alone moves one pixel by one
code in two coast views.

The pinned SPIR-V list was re-recorded for the mirror shaders (their UBO gained the
camera's inverse view-projection), the culls and the `REFLECT` water variants. The
GPU test `mirror_cull_drops_units_whose_reflection_misses_the_water` reads the
mirror's indirect counts through the new `PassWork::BufferReadback`. Wall-clock fps
was not re-measured.

### One cull for every view

`units.cull` now also fills the reflection's lists in the same dispatch. Each
unit is loaded and placed once, then tested against the camera, the shadow
cascades and the mirror. The mirror test uses its own placement and size: the
submerged depth, and the minimum pixel size seen from the mirrored camera.
Push word `y` turns the mirror test on, `z` and `w` select the reflection's
lists, and there is no fourth shader variant.

The three default graphs agree, and their goldens were re-recorded:
- `units.reset_reflect` moved ahead of `units.cull`;
- `units.cull` gained `units.visible_reflect` and `units.indirect_reflect`;
- `units cull reflect` is gone.

A module may still declare `units.cull_reflect`, whose `MIRROR` variants
compile to the same SPIR-V as before. `library/water.rs` rejects a graph whose
reflection lists come from both passes or from neither, and
`the_reflections_unit_lists_come_from_one_cull` covers the four cases.

Checked against the previous commit with offscreen captures (1280×720, release,
single frames): the fox regression camera, three coast fox scenes and the
overview, fleet and close coast views are all bit-identical. Merging saves one
dispatch and the second load of each unit's attributes and height, tens of
microseconds at most. No fps change is claimed, and none was measured.

Only the four main culls (`units_cull`, `units_models_cull` and their `_sub`
variants) were re-pinned in `m16_spirv.txt`. An occlusion bit from the previous
frame's depth, and per-view counts in the client's report, would build on this
pass.

The committed baseline (`bench/results/baseline/gpu-water-*.json`) still has the
split passes:
- `pass/units cull reflect` shows as `removed` in `bench-diff`;
- `pass/units cull` now includes the mirror test on the water scenes and will read
  as `REGRESSED`, because no floor exempts a pass of a few microseconds from the
  10% tolerance;
- `pass/units reflect` falls where units stand far from water.

Re-record those four records, with the user's consent, before the next milestone
diffs against them.

## Units placed once per frame (2026-11-25)

The 10k-Fox camera ran at about 126 fps at `afe4e62` and 92 fps at the M16 end
(`full` tier) or 104 fps (`m7`). Bisected on `near-fox` at `--bench-water-quality
m7` (offscreen, 1280×720, 120 frames, one run per commit; the end points twice,
within 0.5%):

| Commit | `gpu_total` | `pass/shadows` | `units pose` |
|---|---|---|---|
| `afe4e62` (before M15) | 6.63 ms | 4.33 ms | 306 µs |
| `9bc550f` (M15 end, bindless) | 7.02 ms | 4.60 ms | 326 µs |
| `4cc4fed` (M16 water; `full`) | — | 4.90 ms | 325 µs |
| `a1f5cea` (rotation interpolation) | 7.67 ms | 5.19 ms | 373 µs |
| `5fb47ed` | 7.65 ms | 5.18 ms | 373 µs |

Each step added work to `loadUnit` or around it in the model shadow caster,
which ran it per vertex (about 1,700 per Fox, per cascade): bindless handle
lookups (M15), the `eligible` check (M16), and four more attribute reads and
the rotation slerp (`a1f5cea`). Removing the slerp and then the check at
`5fb47ed` gave 4.88 and 4.63 ms, but that run was noisy (two plain reruns:
5.31 and 5.67 ms, ±12%).

The cull now places each unit once. After loadUnit it writes the row's
placement record (position and body radius, rotation; two vec4) after the
visible list's regions (`u.lists.x`, a multiple of 4), and the reflection's
placement into the reflection's list. The draws, shadow casters and mirror
draws read it (`placedUnit`); wave riding and the view's minimum-size scale
stay per draw. The model cull leaves radar blips and ghosts out of the
cascades' lists, and the model shadow caster no longer checks them. The
lights' compute pass still calls `loadUnit`.

Checked against `5fb47ed` with offscreen captures (1280×720, release): the
m16 frame-identity gate is unchanged. The fleet and close coast views
(ships, submarines) are bit-identical at all four tiers. The 10k-Fox camera
differs by at most 2 levels on about 3% of pixels, at every tier: the
walking units' position lerp moved from the vertex stage to compute. The
units' SPIR-V hashes were re-pinned. Not measured yet.

The pose pass's bone slerp (+50 µs at `a1f5cea`) is unchanged.

### The water overlay's own list

In refraction frames (`refract` and `full`), `units.draw` drew the scene's units
before the water copy and `units.water_overlay` drew blips and ghosts over it. Both
read the camera's list and dropped the other half per vertex, so with 10k Foxes the
overlay ran every Fox vertex to draw nothing: 0.73 ms of the `full` frame on
`near-fox`.

The `SUB` cull, used exactly in refraction frames, now sorts each row by
`eligible()`, the same test that already keeps blips and ghosts out of the shadow
cascades and the reflection:
- Own and Seen rows go to the front of their camera region, under the camera's
  commands;
- blips and ghosts go to the back, under a copy of the commands after the
  cascades' (`models::overlay_offset`, `overlayWord`).

The overlay draws from that offset and reads its rows from the back (`drawnRow`).
Darts-only renderers get a second dart command. The count report adds the
overlay's, and the host count buffers start zeroed.

Captures are bit-identical to the placement commit. The new GPU test
`refraction_frames_draw_blips_and_ghosts_over_the_water_only` checks own, blip and
ghost darts and models: on the surface, in the count, and kept out of the
refraction copy. With the overlay's indirect offset or the model overlay count
broken, it fails.

Windowed, on the user's machine (the 10k-Fox camera, `full` tier, 200 lights):
92 fps at `5fb47ed`, about 115 fps after the placement change and 124 fps after the
overlay split. `afe4e62`, before M15 and the water, ran about 126 fps.

## Skirmish foxes (2026-11-29)

> Since 2026-12-05 the units wear mechs and there is a fourth kind: "Skirmish mechs (2026-12-05)".
> What follows describes the Fox, which tests and the bench's fox scenes still use.

Skirmish's units are three kinds of scripted Fox (`games/skirmish/content/defs/units.json`), each
on its own movement class and drawn at its own size, since the renderer fits the model to
`Body.radius`:

| def | movement class | radius | hp | armor | weapon (damage, range, reload) |
|---|---|---|---|---|---|
| `fox` | Scout | 2.5 m | 160 | 2 | 24, 160 m, 12 ticks |
| `big_fox` | Heavy | 5.0 m | 520 | 8 | 60, 220 m, 30 ticks |
| `marsh_fox` | Amphibious | 3.5 m | 260 | 4 | 34, 180 m, 18 ticks |

- The factory builds its three defs in turn (`Factory.builds`, `builds_2`, `builds_3`; the
  catalogue cannot set arrays), from its `start_tick` (content: 1,800, a minute in). Each allyteam
  starts with the parameter's units (bits 40..56, default six; bits 56..64 give allyteam 1 its
  own count) of the roster `fox, fox, big_fox, fox, marsh_fox, big_fox`, in a sunflower disc
  around the factory (`place`: about 144 m² a unit, 40 m clear around the factory). On a map
  without start points the bases move in from 15% until the discs fit. Starting units hold their
  places until ordered; only the factory's units go to the rally point.
- The model is content: `content/models/fox.aemodel` and `fox.rig.json`, the Khronos Fox converted
  by `ae-tool model convert`. `ae_gltf --test content` fails when a format or converter change
  makes it (or any of Skirmish's models) stale. `ae-client --game skirmish` draws it for looks 1 to 3 (own and
  enemy) when no `--model` is given. The factory keeps its box.
- The defs give every unit `Anim` (model `fox`), `Orientation`, `Weapons`, `Script`, `Callins` and
  `Aim`. A def's `Orientation` is all zeros, and `face` makes it the identity on the first tick.
- New systems:
  - `face` turns a unit toward its velocity, or, while it stands, toward its target, at up to π
    rad/s (libm `atan2f`/`cosf`/`sinf`). It plays `Run` by the metre (0.6 s per metre of radius)
    above 1 m/s and `Survey` below 0.4 m/s. A new clip takes back the bones the script turned, and
    a body turn of more than 1° in a tick carries the chain off its solve, so then a unit with a
    target is asked to aim again.
  - `acquire` takes the nearest enemy in weapon range as the target. It and `orders` search a
    grid of the tick's `Presence`s (64 m cells by allyteam, rebuilt per call) and give the same
    answer as the old scan of every one (the nearest; of equals, the first seen). On a new target, and every
    10 ticks, it asks weapon 0 to point from `b_Spine02_03` at the target's chest: the target's own
    `b_Spine02_03` through `bone_world`, or half the radius up for a building. It posts `LOST`
    (`callin::GAME`) when the target goes.
  - `scripts` (`resume_with_death`, 32,768 slots of 176 bytes) runs each unit's script: Duel's aim
    chain (spine about up, neck, head), answered only once the head points within 2° of the
    request by `bone_world` (else the chain goes round again), a recoil on `FIRED`, a head flinch on `HIT` while not
    aiming, and the bones handed back to the clips on `LOST`. Every wait races the unit's callins,
    so none is dropped mid-turn.
  - The death plays `Survey` once, turns the root 90° about forward, smokes at the spine, lies for
    3 s and returns `Fate::Remove` (capped at 8 s).
  - `fire` shoots only once the script has answered the newest aim request, with a muzzle flash at
    the head. `react` shows an impact (fire and sparks) at a hit unit's chest, posts `HIT`, and
    kills a unit at 0 health with `life::kill`. `apply` still despawns a unit without a script (a
    factory) at 0. `scan`, `orders`, `face`, `acquire` and `fire` skip `Dying` rows. The schedule
    ends with `host(fx)`.
  - Effect scales are Duel's per metre of radius.
- Two bugs showed once the rows spanned several row ranges (factories and foxes are different
  tables). A system runs once per range, serial or not.
  - `armor` emitted a `Damage` for every request in every range, and ranges without the target
    used armor 0, so most shots hit twice. It now emits only for its own rows.
  - `judge` now sums `census`'s per-range counts.
  - `orders` numbered nav groups per call, so two ranges could hand out one group id for different
    points, which nav refuses. The id is now a 62-bit hash of the tick and the point's bits.
- Goldens, re-pinned on purpose:
  - The bot match runs over 16-row ranges, `parallel_min_rows` 1, at 4, 1 and 2 workers. Allyteam 0
    wins at tick 11,111, digest `df9660dbe85732a6558064e605fe7a42`, the same in dev and release.
    On the way, 1,628 shots and 1,460 impacts; 233 foxes are killed into their death and 230
    removed by the end; none fires while dying.
  - The archive game's 6,500-tick digest is `b61eea7123f67a29bb530677854cff76`. `ae-headless`
    runs no bots outside `--record` and `--connect`, so that run has no commands.
  - `replay.rs` records 1,500 ticks of Skirmish with 16 foxes a side, so both bots' first waves
    go before the factories start.
- Ten thousand foxes (`ten_thousand_foxes_aim_at_circling_enemies`): allyteam 0 starts with 10,000
  foxes in a disc of 678 m radius, allyteam 1 with 120 that the test moves round the
  disc 100 m out, a new `UnitCommand` every 45 ticks. In 600 ticks (release, 4 and 1 workers
  equal):
  - 2,094 aims answered, measured in the test from the rig, channels and orientation: the head
    points 0.4° off the asked direction on average, 4.1° at worst (bound 5°). Before the 2° answer
    check and the turn re-ask, the worst was 30.7°: the idle clip and the turning body carried the
    chain while it turned.
  - 689 shots; 110 foxes killed, 100 removed, each exactly 90 ticks after its smoke (`sleep(3000)`
    at 30 Hz).
  - The highest entity index is 10,625, inside the 32,768 script slots.
  - A 4,500-tick headless bot match at 5,000 a side (`--param-hi` `8 | 5000 << 8`) recorded at 2
    workers verifies at 4 (150 checkpoints).
- `coroutines.rs` took over the slot-reuse check from `puppet`: with `CHURN`, `games/coro`
  despawns every unit on an index divisible by 4 at tick 20, mid-script; 468 of the wave's units
  land on those indices, and every script still finishes, the same at 8 and 1 workers. Skirmish
  cannot cover it: it removes a fox only after its death script has finished.
- `ae-client --game skirmish` started half of `--units` (default 10,000) a side (later `--units` a side).
- Not done:
  - A selected fox is drawn as the selection class's dart.
  - Foxes swim through water as on land.

## One game: Skirmish (2026-11-29)

`games/skirmish` is the only game. `crossing`, `scripted`, `puppet` and `duel` moved to
`archive/games/`, with the tests that only they could run under `archive/tests/`. `archive/` is
excluded from the workspace and from `tools/fmt.sh`. `sandbox`, `alloc` and `coro` stay as the sim's
test guests.

- Craters. A killed fox sets its cell to the map's starting ground less 2 dm a metre of its radius
  (`TerrainEdit` with `HEIGHT`), so repeated deaths on one cell never dig deeper. The starting
  ground comes from a new query, `nav:ground` (`ae_abi::query::NAV_GROUND`, SDK
  `ae_sdk::nav::start_ground`): `NavPlugin` answers it from its map, so it stays a pure function of
  content. The map is the nav service's terrain as the world is built (shared, as edits replace
  the service's terrain rather than change it). Generated on the first query instead, as at
  first, a 2,560-cell map took 0.93 s of the `--battle` tick that landed the first craters (tick
  960, RTX 3060 Ti machine, 8 workers): a stall about 0.5 s before the armies met. In the bot match 155 cells end up below the map's
  ground after 210 kills. The golden moved again on purpose: allyteam 0 wins at tick 10,622, digest
  `92508e19025de9f143ffee765f20fa60`, the same in dev and release and at 4, 1 and 2 workers.
- Tests moved onto Skirmish:
  - `capture.rs`: 200 foxes a side with the bases on a 500 m square, so the armies start in range.
    Capturing every tick for 2,000 ticks leaves the digest unchanged through deaths, removals and
    the factories' first units, 4 of them on recycled indices. The craters reach the ground feed
    only inside its rectangle, and only lower.
  - `input.rs`: `UnitCommand` moves for the 40 foxes at the front of a disc. Junk commands (an
    unknown stream, `TerrainEdit` from a player, a short `UnitCommand`) are dropped.
  - `view.rs`: the discs start at the edge of sight (a 700 m square), so `Seen` rows appear. Only the
    factories carry radar and they have no `NavAgent`, so the blips are checked in a second view
    over `Health`: about 265 blips a side, none showing health. The removal half (500 m square,
    2,000 ticks) has 78 units removed, 4 new ones on recycled indices with a new generation, and
    only live units captured.
  - `lockstep.rs` and `replay.rs`: 200 and 300 foxes a side. `ae-headless --script orders` now sends
    `UnitCommand` moves to units with a `Queue` instead of raw `MoveOrder`s to every body.
  - `anim.rs` keeps the two tests that need no game.
  - The client's selection and vision hand-off tests run Skirmish on the land map.
  - `death_gpu.rs` is now a skirmish death: two foxes against one, the camera from the map's corner.
    29 flashes are drawn where the sim puts them (the centroid now takes the flash's white core,
    95% of the brightest, so a pale factory beside it does not pull it off). The fallen fox lies
    still from its smoke at tick 155 to its removal at 245; 51 px change at the removal, and no
    vanish burst goes out.
- The client. Skirmish is the default game. Its setup (content, two teams, the content fox for
  looks 1–3 and 5–7) is `skirmish_defaults`, shared with the bench. A bug showed up here and is
  fixed: the renderer's unit capacity was `--units`, so the factories and every produced unit past
  it were never drawn (the death test drew 3 of 5). `SimOptions::unit_capacity` is now both sides'
  starting foxes from the parameter, the 2 factories and `PRODUCTION_ROOM` (8,192).
- The GPU bench scenes take their units from Skirmish: `--units 10000` (5,000 a side), observer 0,
  so allyteam 1's bot attacks while allyteam 0's disc stands around its base at (3072, 3072). The
  army, battle, lights and `-fox` cameras moved there. A capture of the army-fox framing shows all
  5,001 units in view, with no validation messages. `live-puppet` (the puppet game) and
  `water-fleet` (ships and submarines) are gone. Twenty baselines no longer describe their scenes
  and were removed; `cliffs` and the three `scar-*` scenes keep theirs.
- Archived, with nothing in their place: the nav-vs-pathsim parity test (`crossing.rs`); the
  coast submarines diving in the client stream; the scripted foxes' one-tick heading snap; the
  `scripted` game's walk-and-stand and `Bounds` test; `duel.rs` and `scripts.rs` (their aim,
  sleep and slot checks live on in `skirmish.rs` and `coroutines.rs`).
- Found after the move: with an observer (the client's default for Skirmish) the stream passed no
  `Anim` or `Orientation` rows, so the client drew every fox at its rest pose, facing its velocity:
  no idle, run, aim or fall on screen. The observer path now poses and faces the units the
  observer sees (its own and enemies in sight), matched to their view ids through the observer's
  entities (`Observer::known`); blips keep the velocity's turn. With that drawn, the GPU death test
  caught a fallen fox still playing its idle clip on its side: the death now holds the pose once
  down (`speed(0)`). The bot match golden moved for it: allyteam 0 at tick 10,622, digest
  `a97fe53b7be51a3b1cf1fcd38eee41a8` (dev and release).
- `ae-client --units N` is the foxes a side (default 10,000, so 20,000 in the match); it was the
  match total, which left 5,000 of the player's own in view.
- GPU baselines re-measured (RTX 3060 Ti, `AE_BENCH_MACHINE=rtx3060ti`, 2026-11-29, the machine
  otherwise idle), 10,000 foxes a side, the army camera at 1,700 m so the whole disc is in view.
  `live-fox` is a battle: the bases on a 2,400 m square for the game, so the discs start 35 m apart
  and by tick 300 fight along their edges; about 22,500 animation cells are written and uploaded
  a tick (a standing or marching disc writes none, only the first poses). Median GPU total and
  render-thread CPU per frame:

  | scene | GPU ms | CPU ms | units visible |
  |---|---|---|---|
  | army | 0.71 | 0.13 | 10,001 |
  | army-fox | 4.89 | 0.19 | 10,001 |
  | army-model-lights | 7.22 | 0.20 | 10,001 |
  | near-fox | 3.67 | 0.18 | 5,934 |
  | live-fox | 6.31 | 0.50 | 16,391 |
  | battle | 1.39 | 0.20 | 8,137 |
  | lights-200 / 1000 / 4000 | 0.86 / 1.16 / 2.41 | 0.14 / 0.16 / 0.26 | 8,137 |
  | lights-low | 1.44 | 0.16 | 6,263 |
  | orbit | 0.91 | 0.13 | 8,568 |
  | overview | 0.75 | 0.13 | 0 |
  | close / palette / scorched | 0.54 / 0.37 / 6.68 | 0.10 / 0.09 / 0.21 | 0 |
  | water-overview / close / under | 1.28 / 1.16 / 0.92 | 0.24 / 0.24 / 0.23 | 0 |
- Found, not fixed: `MoveOrder` is a command stream for every game (`ae_sdk::nav`), so a Skirmish
  player can send one past the game's queue, and nav treats a malformed one (group 0) as an error
  that stops the tick on every peer.

## The 10,000-a-side battle (2026-11-30)

The battle parameter of the previous section (`live-fox`'s 2,400 m square, run in the window) showed
two discs jammed into each other, little fighting, and a sim falling behind. Headless runs of
the same battle on a 3,600 m square found four causes, fixed in this order. Each run was 2,400
ticks (80 s), both bots, 4 workers, in a 6 GB cgroup, on the 24-core development machine with
nothing else running. Times are per tick, averaged over 150 ticks.

- **A nav leak** (`49dfe26`). `install_hierarchy` parks the hierarchy a repair replaces, and
  only `publish_snapshot` freed them, which the sim's nav plugin never runs. Every crater repair
  kept a whole hierarchy and terrain of the 20 km map. A 10,000-a-side battle ran the 31 GB
  machine out of memory within a minute and took the editor down. They are now freed every
  tick (`free_retired_hierarchies`); the run holds 0.4 to 1.0 GB.
  `replaced_hierarchies_are_freed_without_snapshots` checks it.
- **Per-range sorts in the game** (`395acee`). A system runs once per row range, serial or
  not, so `orders` and `acquire` each sorted all 20,000 `Presence` events once per range,
  about 40 sorts a tick. `sort_seen` (no rows, so once a tick) now emits `Seen`, the
  presences sorted by allyteam and cell with their emission index. `Near` searches that slice
  directly. The lookups were checked equal to the old ones over the whole golden match. Game
  systems went from 17 to 7 ms a tick on the march.
- **Crater repairs** (`395acee`). Each crater was its own nav repair, every few ticks in a
  battle (578 in 80 s), and each repair drops nav's destination contexts. Chasers waited on
  rebuilt fields: nav's jobs phase reached 7 ms and few foxes engaged. `craters` now lands the
  kills of the last `CRATER_EVERY` (60) ticks as one batch: 23 repairs, jobs under 1 ms. In the
  same 80 s about 2,500 to 3,000 a side fall, where before about 750 did.
- **The nav command history** (`7210fb3`). The trim after each new command stopped at the
  oldest command while a unit still followed it. In a battle that is the first attack-move, so
  every chaser's command stayed, and the status loop walked all of them every tick: 0.1 to
  10 ms over the 80 s. `update_command_statuses` now drops the oldest commands no unit follows,
  past live ones, and prunes reclaimed cohort ids. Statuses stays at about 1 ms.
  `command_history_stays_bounded_behind_a_live_command` checks it. Also bounded: the first-move
  latency samples (the latest 1,024, `021cd64`).

The battle tick at 4 workers, after all four: about 19 ms marching (game 7, nav 10, of it
avoidance 5.5) and 30 to 33 ms in the fight (game about 12.5, nav about 16.5), flat over the
run. Before: 28 ms marching and 37 ms in the fight, rising to 42 ms. In the client
(`--battle`, 12 workers) the capture reports 18.6 ms a tick at tick 1,500.

The skirmish golden was re-pinned on purpose. The new stream moves the digest with the schema,
the crater batches move it with when craters land, and the history trim moves the hashed
command records. Allyteam 0 still wins at tick 10,622, with 212 killed, 156 crater cells and
the same chase and hold counts. The digest is `4850c066288ed56c3b4a4298fec05e00`. The archive
game's packages digest is `c98030431a82d1d98bdf26fc68f7f6c2`.

- `ae-client --battle`: the skirmish bases on a 3,600 m square (`BATTLE_SIDE`) with `--units`
  foxes a side. The discs start about 1.7 km apart and meet about 30 s in, along a long front.
  It watches as `--observer all` with both bots playing, the camera over the middle. With
  `--observer K` it keeps that player's view (fog included) and a bot plays that side too
  (`SimOptions::own_bot`).
- `--observer all` with Skirmish failed at start: there are no enemy-tinted classes without an
  observer, and the fox was asked for looks 5 to 7. It now loads the own looks only.

## Game-side rendering (2026-11-30)

Skirmish's client module (`client/skirmish`: render contract version 5 and the HUD, UI ABI 5, in
one WASM run on the render thread) draws the whole scene and fills the HUD; the engine keeps the
tail, the loaders and the map's CPU work. The plan, its progress, the missing-data list, the open
decisions and the merge of the UI and render modules (§ One client module):
[docs/GAME_RENDERING.md](GAME_RENDERING.md).

## ae_ecs: replacing flecs (2026-11-30)

`ae_ecs`, our own archetype ECS, is a separate git repository, checked out at `ae_ecs/` and ignored
by this one; the sim runs on it since 2026-11-30. `docs/AE_ECS.md` has what is in place, the design
for its columns in the guest's linear memory, what is left and the open decisions.

Groundwork done on flecs, before the switch:
- **Skirmish's definitions in their own crate.** Its components and events (and the constants their
  layouts use) are `games/skirmish/components` (`ae_skirmish_components`), a path dependency of the
  game, which re-exports them; the systems stay in `games/skirmish/src`. A client module can depend
  on the crate later. `declare!(Look)` stays in the game: only the module's own crate puts records
  in its schema reliably. The schema dump was identical before and after the move. `tools/fmt.sh`
  formats a crate under a guest's directory with that guest.
- **View classes per component.** `#[component(view = "...")]` sets the class of every field
  (component flags bits 8..12, `ae_abi::COMPONENT_VIEW_*`, `ComponentDecl::view`);
  `#[field(view = ...)]` is a compile error that says so. Components whose fields had different
  classes were split, so nothing became visible to an observer that was hidden before:
  - `Position { x, y }` (radar, new) and `Body { vx, vy, radius }` (line of sight);
  - `NavAgent { max_speed, profile }` (line of sight) and `NavMode { mode }` (owner, new): nav reads
    `NavAgent` and writes `NavMode`; `nav_spawn` gives both, `catalog_spawn` adds a `NavMode` to a
    def with a `NavAgent` (and, as before, a zero `Body` to a def without one);
  - Skirmish's `Weapon { range, damage, reload }` (line of sight) and `WeaponCooldown { ticks }`
    (owner; content gives every unit one): `fire` now reads `Weapon`.
  - Classified whole, since their other fields were unclassified and never shown: `Goal` and
    `Queue` owner (their unclassified fields are wider than 4 bytes, or the owner's own data),
    `Factory` owner (its `builds` were line of sight but 8 bytes wide, which no view table takes),
    `Match` always (`reserved` is padding).
  - `Position` and `NavMode` take `name_id` ids (`ae_abi::engine::POSITION`, `NAV_MODE`).
- **Digests.** Both Skirmish goldens moved (the bot match ends at tick 10,898 instead of 10,622,
  winner 0; the packaged run's digest): three more components mean three more cached digest queries,
  each a flecs entity, so unit ids shift and Skirmish's id-staggered systems run on other ticks. The
  match is the same at 1, 2 and 4 workers.

The switch:
- The flecs wrapper crate is `crates/ae_store`; its `backend` is one `ae_ecs` World with one store
  per engine world, under the same engine types. Component ids are the schema's stable ids. The
  engine depends on `ae_ecs` by path (`ae_ecs/`, excluded from the workspace).
- Each world takes the runtime's claimed column range as its memory block (`ae_store::columns`),
  one world at a time; entity columns stay on the host heap (`ae_ecs::EntityColumns::Heap`, new
  in `ae_ecs`). The process-wide flecs arena, and with it the limit of one runtime per process,
  are gone. The guest memory still grows as before; the no-grow design is the next memory step.
- Digests re-pinned (entity ids start at 1): sandbox, parallel_commands, the Skirmish bot match
  (winner 0 at tick 10,656) and the packaged run. All still agree across worker counts, and
  sandbox and parallel_commands across dev and release. The view test's id-leak check skips
  indices below 16, which now exist.
- flecs stays in the tree for the structural bench's baseline only (`ae_store::flecs_backend`,
  `vendor/`), until that is measured with the user's consent.
- **A full column block is an error** (2026-12-01), no longer a panic: `ae_ecs`'s
  `try_spawn_bytes`, `try_set_bytes` and `try_remove_by_id` return `OutOfMemory` before anything
  changes, and the backend's `spawn`, `set_component` and `remove_component` pass it on, so the
  tick's command apply fails with it. Alignments above 4 KiB are refused at registration. Digests
  unchanged.
- **A fixed memory layout that only the columns grow** (2026-12-01). The runtime creates the
  guest memory at `RuntimeConfig::memory_pages` (1 GiB; Windows commits that much), growable to
  `max_memory_pages` (4 GiB), with a fixed layout: the module's part up to `heap_pages` (768 MiB),
  event staging, script slots, then the columns, for which the host grows the memory as worlds
  need (`ColumnRange::growing`), up to one page below the maximum. `ae-sdk`'s `sbrk` calls
  the host (`env.ae_sbrk`), which hands out the heap region and refuses past it; sim guests link
  with `--max-memory=4294967296` (their `build.rs`), the target's own maximum being 1 GiB.
  `arena_pages` is gone; `Runtime::heap_bytes` is the heap's break. Digests unchanged.
- **Trap errors say why.** A trapping system's error names the system and carries what the guest
  wrote to stdout or stderr (`fd_write`, up to 4 KiB per call), so panics and failed allocations
  explain themselves (`ae_sim --test traps`, new `trap_guest`). Guests see an empty environment.
- **One page pool per guest memory, interpolated shadows, the guest heap on dlmalloc**
  (2026-12-01; this replaces the fixed layout above). `ae_ecs` columns are lists of pages only
  (1,024 rows by default) and take them from a `PageSource`; the runtime's one `PagePool` (4 KiB
  pages, past the module's part: `module_pages`, 16 MiB) serves every world's columns, event
  staging, script slots, stacks, TLS, scratch and the guest heap, and grows the memory (1 GiB at
  creation, 4 GiB at most) as its top rises. `ae-sdk`'s global allocator is `dlmalloc` over
  `env.ae_pages_alloc` / `env.ae_pages_free` (host side `GuestPages`: a bit per page, a free of
  pages the heap does not hold traps), so freed blocks give pages back (1 GiB freed leaves under
  16 MiB held, `ae_sim --test traps`); one lock, 24 million waits at 8 workers in `guest_alloc`
  against 23 million with wasi-libc's. No heap cap by default; `RuntimeConfig::guest_heap_limit`
  is optional. `ScriptAlloc` is gone (the script bump arena sits inside the global allocator).
  Addresses are no longer deterministic: no result may depend on one (`pool_skew_pages` shifts
  every pool address; sandbox digest unchanged). `#[component(interpolated)]` adds a `<Name>.prev`
  shadow column the runtime fills at each tick's start, outside the digest (sandbox's `Position`).
  Digests unchanged; workspace 325 passed.
- **flecs removed** (2026-12-01): the vendored copy (RmlUi stays in `vendor/`),
  `ae_store::flecs_backend`, its `column_arena` test and the `flecs_columns` spike. The
  `ecs-structural` bench runs on `ae_store::backend`; its committed baseline record is flecs's,
  not yet compared (needs the user's consent).
- **A client module's memory never moves** (2026-12-01): the client engine reserves 4 GiB per
  memory with `memory_may_move(false)`, so the render world (R/M/W stores replacing
  UnitStreamer) gets a fixed base. The memory stays private: a shared one does not link on
  `wasm32-unknown-unknown` (its std has no atomics). Not enough on its own: the module's own
  allocator grows the memory too, only the render thread's store can grow it, and the host's
  slices over it would alias W's pages (`docs/AE_ECS.md` § The render world).
- **Client modules on a shared memory** (2026-12-01; replaces the private memory above): they
  build for `wasm32-wasip1-threads` and import a shared `env.memory` the host makes, laid out as
  the sim's (`ae_wasm::guest::GuestSpace`, moved out of `ae_sim` with the guest heap's imports
  and std's few WASI calls): the module's part, then one page pool for the module's heap
  (`sdk/ae-heap`, dlmalloc over pool pages, split out of `ae-sdk`; `ae-render-sdk` installs it)
  and the render world's columns, growing the memory to 4 GiB (was capped at 1 GiB). The host
  runs `__wasi_init_tp` and the constructors at load. `wasm32-unknown-unknown` left the
  toolchain. Workspace 325 passed; Skirmish's GPU tests (56), the golden plans and the scene
  module's GPU test pass on the new modules.
- **The render world, end to end in tests** (2026-12-01): `ae_store::render` (a triple-buffered
  three-store world with one writer and one reader), sim stream systems (`#[system(stream)]`,
  `Runtime::stream`; the sandbox's `view` for two observers, digest unchanged), and the client
  module reading R in its own memory (`ae_world` imports, `ae-render-sdk::world`). `ae_ecs`
  gained `try_reserve` / `try_commit` (`20367ba`). Not yet used by Skirmish or `ae-client`
  (`docs/AE_ECS.md` § Not built yet).
- **Skirmish decides what each allyteam sees** (2026-12-01): `games/skirmish/src/view.rs`'s
  stream systems (`view_units`, `view_buildings`) put own units and units in line of sight with
  their values, and radar-only enemies as wobbled blips (position and team only), into an
  allyteam's render world, every row under its sim entity id. Coverage is the engine's:
  `host(sensors)` (`ae_services::sensors`), the first stream host system (`HostDecl::stream`:
  outside the tick, run once a tick when the frame is first streamed, outside the digest),
  stamps it and answers stream systems' `sensors:cover` queries (`ae_sdk::nav::cover`;
  `StreamAnswers`, which no tick system can ask). `Position`, `Orientation` and `Anim` are
  interpolated, so their `.prev` shadows travel with them; a stream system reads them with
  `Run::read_prev`. The render world refuses entity indices of 2^20 and up (its entity table is
  dense by index). `ae_services --test skirmish_stream`: both allyteams' frames match the old
  copy layer's tables tick by tick over 120 ticks (300 a side, 170 MB peak), and the digest holds
  with streaming off, on for one and two observers, at 1 and 2 workers; the golden bot match is
  unchanged. Not yet: `Sonar` coverage, ghosts (no Skirmish component is `ghost`).
- **The client module reads the render world** (2026-12-02, `b9fc124`): the sim thread streams
  each tick into the render world in the client module's memory (`ae_render::units::RenderLink`,
  a new world on every module load); `UnitFeed`, the engine's per-frame unit buffers and
  `ae-client`'s `Streamer` and `Poser` are gone. `client/skirmish/src/feed.rs` turns R's rows
  into the instance attributes (state and class from the observer's allyteam, `Look`, `Ghost`;
  `Dive`'s depth), the palette ranges, pose jobs and light offsets, and the poses: a slot's two
  records from `Anim.prev` at `tick - 1` and `Anim` at `tick`, only the cells that change written.
  The HUD reads R too (selection by sim entity; screen positions through the engine's `project`;
  UI ABI 6); orders keep the observer's own entities. Render contract 6: `acquire`'s header has
  the tick's wall length and the observer. A spectator (`u32::MAX`) sees every row as its own.
  Tests: the feed's host tests; the 56 Skirmish GPU tests write their rows into R (55 unchanged;
  the observer frame re-pinned, its blips now drawn at the blip radius unturned, the old hash
  reproduced bit for bit with the old radius and turn); the golden plans unchanged; the HUD tests
  (5, ignored by default) pass, one fixed for the shared memory that 8f23dff had left it without.
  End to end: `ae-client --map land --units 40 --ticks 120 --capture` (spectator, foxes posed)
  is byte-identical to the same capture from `d5a8f86`, validation clean; the golden bot match
  and the other Skirmish digests hold with `Ghost` declared.
  Not measured: the module's per-frame uploads of every row and the serial WASM poser, which
  replaced a native parallel one (both inside `cpu_frame` now). Not yet run: the whole workspace
  suite, `ae-headless`'s tests, the 10,000-fox test.
- **The old copy layer is gone** (2026-12-02): `ae_view`, `ae_services::view::ViewPipeline`,
  `ae_sim::capture` (`Runtime::capture`), `ae_view`'s property test, `ae_services --test view`
  and the `view` bench suite (and its baseline record). `ae_services --test skirmish_stream` now
  stamps its own coverage from the sim's `Position`, `Team` and `Sensor` rows and requires
  `host(sensors)`' to equal it, then checks each allyteam's frame against the sim's rows and
  that coverage: own, in-sight and blip rows as exact entity sets, tick by tick over 120 ticks.
  A third test streams both allyteams through `ground_feed`'s 2,000-tick fight: every row of R
  is a live entity, units on recycled indices reach R (79 removed, 4 recycled), digest
  unchanged. `--test skirmish`'s spawn check reads each allyteam's own rows from a
  render world. `--test capture` is `--test ground_feed`, without its capture half (the ground
  feed, recycled indices and the digest with and without it stay). `ae-headless --observers K`
  streams K render worlds after every tick and prints the median stream time with coverage
  (`land`, 7 a side, 90 ticks: digest unchanged with and without observers). View classes
  (`#[component(view = ..)]`) stay in the schema with no engine reader; Skirmish's stream
  systems follow them by convention. `ae-headless`'s lockstep, replay and packages tests pass.
- **View classes decide what a stream copies** (2026-12-02): a stream system gives each row of
  its range a level (`Run::stream_view`: `ae_abi::level` `OWN`, `SIGHT`, `RADAR`, `HIDDEN`) and
  the degraded values of `radar` components for the radar-only rows (`ae_sdk::Degraded`); the
  host copies every component of the row's archetype whose class shows at the level
  (`ae_abi::shows`), shadows with their components, into the render archetype of exactly that
  set: per range and level one reservation and one copy per run and column
  (`Frame::copy_runs`). The columns per (sim archetype, level) are cached in the sim `World`.
  `Run::stream_rows` and `ae_stream_rows` are gone; Skirmish's two stream systems are one,
  `view_rows` (every entity with `Position` and `Team`: levels and the wobble). Classes
  reviewed: `NavAgent`, `NavMode`, `Sensor`, `Def`, `Weapon`, `Armor`, `WeaponCooldown` and
  `RotationSnap` are `never`; `Goal`, `Factory` and `Queue` stay `owner`. Digests unchanged
  (the sandbox's and the golden bot match; a class is not hashed). Tests: `ae_sim --test
  stream` (no `never` component in a frame, blips' shadows degraded too),
  `ae_services --test skirmish_stream` (`owner` components only on own rows, no `never` one
  anywhere; the same row counts as before), `ae_store --test render` (runs and a packed column
  across page boundaries), the `ae-client` tests and HUD tests, `ae-headless`'s tests (the
  `--observers 2` digest unchanged), and `ae-client --map land --units 40 --ticks 120
  --capture`, spectator and `--observer 0`, byte-identical to `0732ac1` (both stream 41 rows,
  so they don't show radar-only rows drawn; `skirmish_stream` covers those as data). A bad
  `ae_stream_view` copies nothing: every level's columns and degraded values are checked
  first. `StreamRow` stays for made-up rows (ghosts); it is not class-checked (the sandbox
  test makes one).
- **The engine only copies** (2026-12-02): the class-and-level logic moved out of the engine into
  `ae-sdk`'s `stream` module. The engine now gives a stream system its range's archetype table
  (`RunDesc::stream_table`, which took the descriptor's spare word: id, sim offset, size and
  declared view class per column) and runs one batch per call (`ae_stream_submit`): it reserves
  rows in the render world per reservation, checks that the copies cover every row of every
  column and of the ids once and read only the sim's memory, copies and commits. `ae_abi::level`,
  `ae_abi::shows`, the host's per-archetype plans, `ae_stream_view` and `ae_stream_degraded` are
  gone; `ae_sdk::level`, `ae_sdk::stream::shows`, `ae_sdk::stream::Batch` and
  `Run::stream_columns` replace them, and `Run::stream_view` keeps its signature (Skirmish and the
  sandbox unchanged). `ae_store::render::Frame::reserve` gives the rows to fill
  (`Reserved::write`, `commit`). Tests: `ae_sim`'s `a_batch_copies_exactly_or_not_at_all` (a
  gap, an overlap, a missing column, a source past memory, a column the reservation lacks, a
  zero id: each an error that shows nothing), and the same stream, Skirmish, client, HUD and
  headless tests as before, with the same row counts and digests; `ae-client --map land --units
  40 --ticks 120 --capture`, spectator and `--observer 0`, byte-identical to `50bf431`.
  At `42ff67b`: the whole workspace suite (327 passed, 90 ignored, the 10,000-fox test
  included), the 56 Skirmish GPU tests and the 18 engine GPU tests pass, validation clean; this
  closes the full runs stages 2 to 4 left open.
- **Measured, 2026-12-02** (release, `rtx3060ti`, `AE_BENCH_MACHINE` set):
  - *Stage 2's cost, A/B against `d5a8f86` run back to back* (`ae-client --bench
    live-fox,army-fox,near-fox,army-model-lights,army,battle`): `cpu_frame` in `live-fox`
    (16,655 posed foxes) 0.53 ms → 9.43 ms; before, the client also spent `cpu_anim_pack`
    3.48 ms (0.94 ms posing) off the render thread, so about 4.0 → 9.4 ms in all, and all of it
    now on the render thread. The posed-army scenes' `cpu_frame` +65–74% (`army-fox` 191 →
    334 µs, `near-fox` 186 → 307 µs, `army-model-lights` 202 → 349 µs). GPU passes unchanged
    but `pass/water` (its known 3 µs / 180 µs modes) and `live-fox`'s shadows +12%.
  - *Against the committed baseline* (`ae-tool bench all`, `ae-client --bench all`): the CPU
    baseline is `ce6f6b1`, flecs-era, so this is the first measurement of the `ae_ecs` switch:
    `sim-dispatch` `setup_tick` +13–34%, `tick_8t` +18–28%, `apply_*` +13–28%;
    `ecs-structural` `populate` −54%, `apply_tick_commands` −16%, `chunks` 8 → 52 (paged
    columns); `framegraph-bake` `descriptor_decode` +14%, `spatial` `sweep360_8t` +13%. The GPU
    baseline (`d02aafe`) shows `pass/tonemap` +3–5 µs in every scene and terrain +10–38% in the
    scar and scorched scenes; the A/B above shows none of that from stage 2 (see "The GPU
    drift against `d02aafe` located" below).
    The baselines were not re-recorded.
  - *Rerun, the same day*: both suites repeat (GPU 699 of 701 metrics unchanged run to run,
    the two others `pass/water`'s modes; the A/B alternated old, new, old, new with the same
    numbers each round). Run to run, `framegraph-bake` `descriptor_decode` moves 20% and
    `sim-dispatch` `tick_8t` 12%. The A/B also shows the scenes without posed foxes slower:
    `army` 130 → 185–205 µs, `battle` 200 → 274 µs. The desktop held the GPU at 25–54% busy
    throughout, so only the A/B (both sides under it) is clean; the drift against the GPU
    baseline is not.
- **The module's unit feed fixed** (2026-12-02, `ac8e508`; found with `perf` and wasmtime's
  perf map, only the samples under `ae_render_frame`):
  - The poser compared animation records as slices: `memcmp`, which in a WASM module is
    wasi-libc's byte loop, a third of the frame. Cells are compared word by word.
  - A slot whose newer record is the previous tick's keeps it without making `prev`'s record
    again: that record came from the `Anim` this tick's `.prev` is (the sim snapshots shadows
    before anything moves; checked with a hard assert over 300 live ticks of `live-fox`).
  - `feed::read` finds each optional component's rows by chunk (a chunk's entity ids are one
    column whichever query finds it), not by a binary search per row, and sorts the keys
    (stable: the rows come in sorted runs); the HUD's view takes the rows the scene read.
    `build` sizes its columns once.
  - The rows, palette ranges, pose jobs and light offsets go into each `Upload` copy once after
    the feed changes, not every frame (about 1 MB a frame at 10,001 rows, copied twice):
    `FrameData::upload_copies`, and `FRAME_STATE_FRESH` covers `Upload` resources being made.
  - A/B against `d5a8f86` (`cpu_frame`, before / after): `live-fox` 0.53 ms (plus 3.46 ms
    packing off the render thread) / 3.28 ms on it; `army` 130 / 130 µs, `army-fox` 193 / 198,
    `near-fox` 190 / 191, `battle` 214 / 206, `army-model-lights` 201 / 209. `live-fox`'s GPU
    passes no longer read 12% slower (the GPU idled between 9 ms CPU frames). Captures (40
    units; a 10,001-unit battle at tick 300 against `d5a8f86`) byte-identical; the 56 Skirmish
    and 18 engine GPU tests pass.
- **The sim's tick cost against flecs found** (2026-12-02; `sim-dispatch` bisected over
  `b1ed03c` flecs, `95e90e5` the switch, `7698895` the page pool and the commits after, each
  run twice in alternation, release, `rtx3060ti`; perf profiles diffed with wasmtime's perf map
  on the sim engine):
  - The switch itself: `apply` −10–15%, `tick_1t` −12% against flecs, but the setup tick at 8
    workers +25% (23 → 28–30 ms; gone at head, see below).
  - The sandbox's interpolated `Position` (`7698895`): `get_or_create_archetype` added the
    shadows to every spawn's signature (a `Vec` grown and a longer key hashed);
    `ae_ecs` `7307a1b` also keeps an archetype under the signature asked for. `apply` 29.7 →
    23 µs a tick (104 → 80 µs under stress), as with no shadow at all.
  - Two SDK functions lost their inlining when code moved out of generics (no LTO for guests):
    `Run::term_slot` (`ebe7035`; the sandbox's `integrate` +35%, `systems_1t` +4%) and
    `Spawn::with_bytes` (`915759c`; a `memory.copy` call per component of each spawn, the setup
    tick +4 ms). `89ec7f0` inlines them.
  - Now, against `b1ed03c`: `setup_tick_8t` 23.3–23.7 / 23.0–23.2 ms, `systems_1t` 1,323–1,332
    / 1,318 µs, `apply_1t` 23 / 24 µs (80 / 75 µs under stress). `tick_8t` stays 5–8% above
    (249 / 230 µs): the per-tick snapshot of the `.prev` column (400 KB, serial while the crew
    waits), the price of interpolating it.
- **The GPU drift against `d02aafe` located** (2026-12-02; `ae-client --bench` at `d02aafe`
  and head alternated twice, each side repeating exactly; then bisected): `army` and `orbit`
  are not comparable (5,001 units then, 10,001 since `2fde95b`). The rest:
  - The switch of the bench scenes to Skirmish's module (`799fdca`, against `d0e29d7` just
    before): `pass/tonemap` 15.4 → 19.5 µs, `scar-close` terrain 136 → 165 µs, `scorched`
    particles 3.51 → 4.49 ms. The shaders are byte-identical to the native ones (same `glslc
    -O`), so the cost is in what the passes are given: formats, barriers, or the `Upload`
    buffers (`CpuToGpu`) the module's passes read.
  - `e810a09` (the lights' slices back on master's band, its frame bit-identical to master's):
    `scorched` terrain 1.99 → 2.82 ms, particles sim 130 → 182 µs; master's terrain was
    2.37 ms with the same band.
  - After that, `scorched` terrain moves 2.72–2.98 ms between runs at one commit (the desktop
    held the GPU 25–54% busy), so no later step stands out.
- **Closing run at `23b1a45`** (2026-12-02, both full suites, release, `rtx3060ti`): the GPU
  suite matches the morning's rerun in 700 of 701 metrics, `live-fox` `cpu_frame` 9.33 →
  3.22 ms the exception. Against the CPU baseline (`ce6f6b1`) `bench-diff` still flags
  `ecs-structural` `chunks` 8 → 52 (paged columns) and `digest_scan` +11%, `nav-sim`
  `phase_jobs_wait_8t` +12%, `sim-dispatch` `apply_2t` +23% (its 1- and 8-worker figures
  −20% and −12%), the stress `tick_8t` +12% (the serial shadow snapshot) and the sandbox's
  command and event counts (its workload changed); `digest_scan`, `phase_jobs_wait_8t` and
  `apply_2t` are not looked into. The baselines were not re-recorded.
- **Field ids and `IdMap` gone** (2026-12-01): field records carry no id; the digest sorts hashed
  fields by `name_id(name)`, the order it had (digests unchanged). `IdMap` is `SchemaTables`
  (sizes, streams, emits, names, query ops); stable ids are the ECS ids with no table.

## Animation redesign (2026-12-04)

Built as designed in [docs/animation.md](animation.md) (its § 17 "As built" has the code table and
the deviations); it replaces the hybrid design (`docs/hybrid-animation.md`, superseded):
- One track form (T/R/S) for every clip; `ae_model`'s model API (`ae_model::api::query`) answers
  the sim's `MODEL_*` queries and the client module's `ae_model` `query` import (render contract
  7, which also adds the world's `parents` and `children` imports).
- `host(anim)` and `ae_model::anim` are gone, and so are rig files and masks. A unit's synced
  state is `Layers` (up to four clip layers: clip, start, speed, fade) and custom bones as child
  entities (`BoneId` + `BoneAnim`, whose turns, moves and spins are solved curves). Commands are
  events, waits return a bool, and time is `sleep(ms)` only.
- The client module packs the clip table once at declare (`client/skirmish/src/pose.rs`) and
  the animation table per tick (`feed.rs`: slots of four layers and a bone map, custom records
  in a pool of 2 per unit of capacity). A unit that keeps its slot and its `Layers` writes no
  layer cells, a bone that keeps its record and its `BoneAnim` solves no profile again, and a
  bone map is written only while it names a record or just stopped naming one. The culls queue
  the rows they keep, in any view, into `units.posing` a subgroup at a time (`flushPose`: one
  atomic OR per mark word, one atomic add for the slots); `units pose` runs after the shadow
  pages, by `dispatch_indirect`, for those rows only (and always for classes with model lights).
- Checked: `pose.rs`'s CPU reference against fox.aemodel (4 host tests) and the GPU pose against
  it (`ae_render --test skirmish` `units_pose_matches_the_cpu_reference`: 200 foxes, layers mid
  fade, head turns faded in and part way; each row queued once, the groups ceil(count / 64)).
- Measured (2026-12-04, RTX 3060 Ti, `ae-client --bench`, the commit before the redesign
  `53ba988` and the result alternated, two rounds each, medians; the desktop idle):

  | scene | `units pose` | `units cull` | `cpu_frame` | `gpu_total` |
  |---|---|---|---|---|
  | `live-fox` | 398 → 291–293 µs | 16.3–16.4 → 17.6–18.2 µs | 3.20–3.23 → 2.82 ms | 5.49 → 5.40–5.56 ms |
  | `army-fox` | 338–340 → 244 µs | 14.7 → 15.8–16.3 µs | 186 → 179–187 µs | 4.90 → 4.84–4.86 ms |
  | `near-fox` | 338–339 → 179–180 µs | 12.2–12.4 → 13.2–13.6 µs | 174 → 180–184 µs | 3.70 → 3.55–3.57 ms |
  | `army-model-lights` | 335–338 → 246 µs | 14.3–14.5 → 16.1–16.3 µs | 199 → 202–208 µs | 7.32 → 7.25–7.27 ms |

  `live-fox` streams 19,218 rows against 16,655: its custom bones are rows of R. Before the
  feed skipped unchanged slots and records and the culls queued by subgroup, `live-fox`'s
  `cpu_frame` was 4.91 ms and its `units cull` 20.5–20.8 µs. The committed baselines
  (`bench/results/baseline/gpu-*-fox.json`, from `2fde95b`) are not re-recorded.
- The sim's side in a fight (2026-12-04). `--battle` (10,000 foxes a side, 8 workers, RTX 3060 Ti
  machine idle, two alternating 75 s rounds, ticks 1,650 to 2,050, about 17,700 alive and 7,000
  bones), in ms a tick:

  | | `54b431f` (before the redesign) | the redesign | + calls, bones, aim | + parallel, no allocations |
  |---|---|---|---|---|
  | game systems | 12.5 | 21.2 | 18.0 | 6.7 |
  | of them `orders` + `acquire` (a layer) | 8.6 | 10.0 | 10.6 | 2.3 |
  | of them `scripts` | 0.7 | 4.4 | 2.1 | 1.0 |
  | of them `animate` | none | 2.9 | 2.5 | 0.8 |
  | nav | 13.2 | 12.8 | 12.8 | 13.0 |
  | stream | 4.7 | 3.6 | 3.7 | 3.7 |
  | tick plus stream | 34.5 | 40.7 | 37.7 | 26.7 |

  The fight now keeps 1x: 127 to 144 of 2,164 ticks ran late in the 75 s, against 828 to 1,134
  at `54b431f`. Before the armies meet, a tick plus stream is 15.3 ms (22.7 at `54b431f`). Nav is
  the largest part of the fight's tick. What made the last two columns:
  - Host calls check guest ranges against a size each worker caches (`ae_wasm::guest::GuestView`),
    and ask the shared memory, whose size is behind a lock every worker takes, only past it. That
    lock was about 7% of the sim threads in the fight.
  - `Bones::of` reads once per call into buffers each worker refills in place, and `rest` and the
    chains are fetched once per worker ([animation.md](animation.md) § 17). Allocating a unit's
    bones per call had made `animate` contend on the guest heap's lock.
  - `apply` reuses one entry buffer from unit to unit.
  - `orders` and `acquire` are no longer `serial`: each ran all ranges on one worker, `acquire`'s
    nearest-enemy search for every unit every tick. A system's commands and events are keyed by
    range, not worker, so the results are the same.
  - A fox's script answers an aim request its head already points along (within `AIM_COS`, 2°)
    without turning the chain (`head_on`). This moves the golden bot match on purpose: allyteam 1
    wins at tick 21,918 (it was allyteam 0 at 11,140), digest
    `0444d5b1157183970a1f4e33541544fe`, the same in dev and release and at 4, 1 and 2 workers.
    Kills and shots stay within 2% of before through tick 10,000; no wave reaches a factory until
    later. The test runs up to 30,000 ticks (20,000 before). Every other change leaves the
    digests as they were.
- Effects rewired (2026-12-04; [GAME_RENDERING.md](GAME_RENDERING.md) § Effects). The sim's
  effects reach the client module as render-world rows Skirmish's stream system `view_fx` writes
  (the last 3 ticks' effects in the observer's line of sight), from what `host(fx)` keeps and
  `host(fx_view)` answers (`fx:recent`); the module starts each once, by its tick. Made-up rows
  take their indices from the runtime's `stream:spare` (`Run::spare_index`): the render world holds
  one row an index. Skirmish's death script and a destroyed building emit an `explosion` (the
  module's fireball, light and scar; over water, by `nav:water`, a splash and a blast in the waves).
  The X key and `--exercise` reach the module as `FrameData::shells` (over water by the host's
  heights: a water hit). The module lays master's wakes, blasts, bow spray and bubbles
  (`wave_sources.rs`, `fx.rs`). This moves the golden bot match on purpose (the new events and
  `EffectRow` in the schema): the same winner at the same tick, 21,918, digest
  `00d430a8d54d4a51366cfbf7aad4fc5e`, the same at 4, 1 and 2 workers; 569 explosions, one per
  killed fox (568) and the loser's factory. Not measured yet: what `view_fx` adds to the stream
  in the fight, and what the bursts add to the frame.

## Events and effects redesign (2026-12-04, built)

Agreed with the user in a design review (Q1–Q62). It replaces `host(fx)`, `host(fx_view)`,
`fx:recent`, the 30-tick ring, `view_fx`'s 3-tick resend and `EffectRow` (§ above, "Effects
rewired").

- **`channel`: a content-blind connection from the sim to render.** A channel is named
  (`name_id`) and moves bytes the engine never reads (`ae_store::channel`).
  - In the tick, any module system may `channel::send(name, bytes)`. The runtime merges the
    workers' sends in key order `{system, range, seq}` into the channel's outbox. Sends return
    nothing and change nothing of the sim, so a digest is the same with or without a consumer.
  - A process that wants channels makes a hub (`ae-client` does); a channel is made at its first
    use, one per name a process. Without a hub (headless, replays, the relay) a send is dropped.
  - The shared buffer is a `Vec<u8>` behind a lock that both sides wait on. `begin` takes the
    lock and copies the outbox (the sim side only) and the buffer into the guest. `commit`
    writes the buffer back, clears the outbox (the sim side) and releases the lock. Both sides
    are guests, so the copy is unavoidable. A call that traps or returns without `commit` has
    its lock released by the host.
  - The sim side is a stream system (`begin`, `read`, `commit`). The render side is the client
    module once a frame (`ae_channel` imports).
- **Content files are read by game code.** The engine hands over bytes (the sim through the
  catalogue service's `content:read` query, the client module through `ae_content::read`) and
  never parses them. The files are in the content hash. Skirmish's `content/data/weapons.json`
  and `content/data/effects.json` sit outside `defs/`, which the catalogue parses.
- **Registry.** `weapons.json`: a weapon's range, damage, reload (seconds) and the effects it
  fires (`fire`, `hit`). Units name one weapon, and a death is a weapon. `effects.json`: an
  ordered list of effects. Each has `life` (seconds, 0 = transient) and visual layers (a
  particle kind, a scar or a blast in the waves; a count, a delay, an emission rate and
  duration, a surface `on: ground | water | underwater | air`). It also lists the particle
  kinds, the GPU table. Game code asks an effect's index by name once and caches it; an
  unknown name fails at load.
- **Spawning.** Game code decides per effect (Skirmish: `fx::spawn`):
  - `life == 0`: a record sent on the channel in the tick;
  - `life > 0`: an ECS entity spawned by game code with only its own components (the effect
    record and `Expires { at }`), no `Position`, `Body` or `Team`, so nothing targets,
    senses or streams it as a unit. `ae-sdk`'s `expire` despawns it at its frame. Definitions
    are in seconds; frames are only internal.
- **Delivery.** The records are game-defined. Skirmish's stream systems keep the buffer:
  - they append the visible transient records of the outbox, and each lasting entity on the
    first tick it is visible (it starts part way, by `start`);
  - they drop expired records;
  - on an observer switch they reset every ack and keep only what the new observer sees.

  Each frame, the module stamps `ack` on the records with none, by the tick it draws, and
  starts them. Nothing is sent twice; a record leaves only when it expires.
- **Visuals.** An effect starts `elapsed` seconds in: the spawn shader ages each particle in
  closed form (gravity, then exponential drag), and an emitter skips what it would already have
  emitted. A layer may follow the record's `from` entity, or spawn along `from` → `to` (a beam).

As built (one step):

| Piece | Where |
|---|---|
| The channel and its hub (`Channels`: a channel is made at its first use; the default has none), `Content` | `crates/ae_store/src/channel.rs` |
| Sends merged in key order, the stream side's turn (`ae_channel_send`, `_begin`, `_read`, `_commit`), a turn left open released by the worker | `crates/ae_sim/src/{command,crew,imports,runtime}.rs`, `ae_abi::channel` |
| The module's side (`ae_channel::begin`, `read`, `commit`; `ae_content::read`), released after each `frame`; every module load gets the content and the channels (`SceneApp::with_content`) | `crates/ae_render/src/module.rs`, `scene/app.rs`, `ae_render_abi::module::channel`, `sdk/ae-render-sdk/src/{channel,content}.rs` |
| `content:read`: the catalogue keeps the files under `data/` | `crates/ae_catalog`, `crates/ae_services/src/catalog.rs` |
| `channel`, `content`, `expire` (feature), `fx` (bone points and seeds only: the `Effect` event is gone) | `sdk/ae-sdk/src/` |
| Weapons and effects tables, `effect::spawn`, `Death`, damage carrying the shooter's weapon, `expire`, `view_fx`, `view_fx_lasting` | `games/skirmish/src/{data,effect,lib,view}.rs`, `components` (`FxRecord`, `FxHeader`, `Fx`) |
| The catalogue from `effects.json`, the runner (acks, late starts, surfaces, delays, emitters, `follow`, `along`), aged bursts, the spawn shader's closed form | `client/skirmish/src/{effects,fx,particles}.rs`, `shaders/particles_spawn.comp` |

Deviations from the design:
- The data files are `content/data/*.json`: the catalogue parses every file under `defs/`.
- Channels are made on first use by name, so no engine binary names a game's channel.
- On an observer switch the module wipes its particles (`Particles::wipe`) before what the new
  observer sees starts again, so nothing draws twice; a lasting effect it already started lays no
  second scar or blast.
- CLAUDE.md's rule that nothing in the render path stalls a tick has a temporary exception for this
  experiment: the stream pass may wait for the module's turn on the channel. The turn is measured
  (below); the exception holds until the user decides.
- A weapon's `hit` is shown at the hit unit's chest by the first enemy hit of the tick (the damage
  events carry the weapon), not once per hit.
- The module's ack is stamped by the module itself (the engine never reads a record).

Checked:
- The golden bot match moves on purpose: winner 1 at tick 21,000 (was 21,918), digest
  `bcfe5748f14cf338772fcccbc0e1b3f2`, the same at 4, 1 and 2 workers. The explosions' entities take
  entity ids, which reorders later spawns. With the explosion made transient (`life` 0), the match
  ends at 21,918 as before: the weapon table, the damage events and the channel leave the game as
  it was.
- `ae_services --test fx` (sends in key order at every worker count; the digest the same with no
  channel), `--test skirmish_stream` (per observer and tick, the buffer is exactly what the observer
  sees; acks persist; 1,888 effects of no lifetime and 79 explosions in 2,000 ticks; a new observer
  on the same channel gets an emptied buffer with only what it sees, unacknowledged), the module's
  host tests (late starts, surfaces, delays, emitters), the Skirmish GPU suite (57), and one
  `ae-client` capture of a fight (200 a side, 600 ticks, then 4 s streamed): 11 records on the
  channel, all acknowledged by the module, 10 of them lasting explosions. The README's `--units 0
  --explode 12` capture draws its explosions from the content, with 0 validation messages.
  Not checked: the spawn shader's aged particles against a simulated burst (the path ran in the
  capture, unchecked), `follow` and `along`.

Measured (2026-12-05; RTX 3060 Ti, 24 threads, release; the desktop and a browser running, the GPU
15–20% busy before the runs):
- **The channel's turns.** `AE_CHANNEL_STATS=10 ae-client --battle --units 10000`, 120 s each:
  observer 0 with mailbox, observer 0 with FIFO, and everything seen with mailbox. A hub made with
  `Channels::measured` counts each side's turns, which waited and on whom, the wait (`begin`'s
  call to holding the lock) and the hold (to `commit` or `release`), as means, p99 (within a factor
  of two) and maxima, and the buffer's bytes. The three runs agree. Once the armies meet, about
  40 s in:

  | | sim side | render side |
  |---|---|---|
  | Turns | 60 a second (`view_fx`, one `view_fx_lasting` range a tick) | 120 to 190 a second (one a frame) |
  | Turns that waited | 0 to 3 of 600 in 10 s (at most 0.5%), always on the render side | 0 to 6 of about 1,300 (at most 0.5%), always on the sim side |
  | Wait when it waited | 6 to 34 µs | 2 to 53 µs |
  | Hold: mean, p99, max | 20, 45 to 65, 88 µs | 10, 33 to 65, mostly under 260 µs |
  | Shared buffer at `begin` | about 33 KB, 39 KB at most (about 400 records of 96 bytes) | the same |

  - The longest sim wait, 34 µs, is 0.1% of a 33 ms tick. The sim never waited on itself: the
    ranges of `view_fx_lasting` do not collide.
  - Three render holds in the mailbox run took 1.1, 2.8 and 3.5 ms, most likely the render thread
    descheduled while holding the lock. No sim turn met one; one that did would wait as long.
  - `view_fx` holds the lock through its `seen()` query and two copies of about 38 KB through the
    guest, which make most of its 20 µs.
  - Before the armies meet, the buffer is its 8-byte header, and both sides hold it for 1 to 2 µs.
  - The battle's ticks take 17 to 22 ms and up to 247 of them ran late a run: the fight's own
    cost (`capture + stream` 2.6 to 5.4 ms a tick), not the channel's.
- **Before and after.** `ebb4fcb` (before the redesign) against the redesign, built from the same
  `ae_ecs` and run alternately in one session; the before suite started while a build was still
  winding down (load average about 10):
  - `ae-client --bench all`: `bench-diff` shows 745 of 747 metrics unchanged.
  - `live-fox`, three pairs: `gpu_total` the same (5,579 to 5,631 µs before, 5,593 to 5,611 µs
    after). `cpu_frame` 2% higher (means 2,703 and 2,761 µs; a spread of ±100% a run, a tolerance
    of 50%). The battle differs slightly: explosions take entity ids, 19,088 units streamed
    against 19,185.
  - `ae-tool bench sim-dispatch`: `bench-diff` flags `tick_1t` of the stress case (+11%, a
    median whose spread is ±45%). Its mean is the same (1.461 and 1.470 ms), so this is noise.

Not built: colour and size curves baked into a lookup texture (layers keep the start and end
values), particle budgets and LOD (dropped spawns are not counted yet), projectiles. Nothing uses
`follow` or `along` yet: there is no beam weapon. Not measured: what aged bursts cost on the GPU on
their own. The lock stays until the user decides between keeping it as a bounded wait (CLAUDE.md's
temporary exception) and replacing it. Shortening the sim's hold is possible: `view_fx` could run
`seen()` on the outbox before it takes the turn.

## Unit levels of detail (2026-12-05, prototype)

The ladder, the candidates, the shared vertices, the 8-level limit and the off-screen level changed
since: "Unit levels of detail: a ladder to 40 triangles" below.

Model units draw at a level of detail the camera picks. The levels are generated, and every view
draws a unit at the level the camera gave it.

- **Format** (`ae_model`, version 7): `Model::lods` holds levels 1 and up. Each level has, per
  primitive, a vertex range and an index range of its own (`LodPrimitive`), in the primitive's
  material and layout, plus `error`: how far it strays from the full mesh at the rest pose, in
  model units. A level shares the skinning, materials and poses. `merge_primitives` drops the
  levels.
- **Generation** (`ae_gltf::lod`, run by `convert` after the merge): meshoptimizer's `simplify`
  on rest-pose positions, aiming at 1/2, 1/4 and 1/8 of the triangles. It runs with
  `ErrorAbsolute`, `LockBorder` and `Permissive`. Without `Permissive` the Khronos Fox does not
  simplify at all: it is flat-shaded, 1,728 vertices for 576 triangles, so every edge is an
  attribute seam. A level is kept only if it has at most 3/4 of the triangles of the one before.
  The content Fox (reconverted) has 576, 288, 144 and 72 triangles. `ae-tool model info` prints
  the levels.
- **The error is measured** (`ae_gltf::lod::deviation`): the farthest a point lies from the other
  surface, with 28 points sampled on every triangle of either surface, using a uniform grid of
  triangles. meshopt's own estimate was used at first, and it is too small where thin parts
  collapse. At 2 px a Fox then dropped from the full model to the 72-triangle level while about
  85 px long on screen: a visible jump that the user saw between `--camera
  2331,2248,60,3.540,0.950` and `…,68,…`. Fox errors in model units (its footprint radius is 88):

  | Level | Triangles | meshopt's estimate | Measured |
  |---|---|---|---|
  | 1 | 288 | 1.24 | 1.90 |
  | 2 | 144 | 2.47 | 5.29 |
  | 3 | 72 | 3.70 | 19.68 |

  With the measured errors, the Fox's length on screen at which each level becomes allowed,
  per pixel of `units.lod_pixels`: level 1 below about 81 px, level 2 below about 29 px, level 3
  below about 8 px. Generation takes about 0.2 s for the Fox.
- **A level's vertices** (`ae_gltf::lod::transfer`): each corner keeps the kept vertex's
  position and skin. It takes its UVs, normal, tangent and colour from the full mesh, at the
  nearest point among the faces turned within 60° of its triangle. That point is sampled 2% of
  the way toward the triangle's centre, so a corner on a seam takes its own side. Normals and
  tangents are interpolated in model space at the rest pose, then turned back into the kept
  vertex's space. Equal vertices are merged. Before this, a level drew the attributes of the
  vertices the simplifier kept, which belonged to other faces: the user saw a coarse Fox
  flecked and shaded differently at 2 px. Measured against the full mesh, at points spread
  over each triangle (UV shift in texels of the 1,024² texture; normal against the full face):

  | Level | UV p50 / p90, kept → transferred | Normal p50 / p90, kept → transferred |
  |---|---|---|
  | 1 | 0 / 35 → 1 / 3 | 3° / 25° → 1° / 9° |
  | 2 | 8 / 190 → 3 / 134 | 12° / 50° → 6° / 31° |
  | 3 | 52 / 290 → 35 / 218 | 15° / 60° → 7° / 27° |

  The Fox's levels have 864, 432 and 216 vertices (1,512 more than its 1,728; 121 KB of GPU
  vertex words). `fox_levels_take_the_full_meshs_texture_and_normals` (`ae_gltf --test
  khronos`) checks level 1 (90th percentile under 10 texels and 15°). Checked to fail with the
  kept vertices' attributes (41 texels).
- Tried and not kept: meshopt's `simplifyWithAttributes`, weighing normals (0.25) and UVs (1)
  by the mesh's extent. Its levels stray further: 5.57, 7.89 and 15.24. Taking the attributes
  per triangle (the full face under the centroid, its UV map extended over the triangle) left
  level 1's normals at 26° (p90).
- **Engine** (`ae_render::models`): one indirect command per (class, level, primitive), and one
  visible-list region per (class, level), each with the camera's and the cascades' parts.
  `GpuClass` gained the level count and levels 1–4's errors in fitted units (at most 5 levels).
  `GpuDraw` carries its level. A model without levels builds as before: one level.
- **Selection** (the module, `units_models_lists.glsl` `pickLevel`): the camera's cull gives a
  unit it sees the coarsest level whose error covers at most `units.lod_pixels` pixels (default 2,
  chosen from the re-measure below; `ae-client --unit-lod-pixels P`). The error is projected at the unit's drawn size (after
  `units.min_pixels`), at the nearest point of its sphere. A unit the camera does not see gets the
  coarsest level. With 0, every unit draws at the full level, seen or not.
- **The other views** take the camera's level. The cull writes each row's level after the
  placement records of the camera's list (`levelAt`). The reflection's and the water overlay's
  appends in the same dispatch use it. `shadow_mark` copies it into the caster's `state.z` and
  counts a change as a change of the caster, so its cached pages are redrawn. `shadow_cull` draws
  the caster at that level. The unused `MIRROR` cull variant reads the stored level.
- **Debug:** L (`LOD_COLORS`) also tints model units by level: green full, then yellow, orange,
  red, magenta.

Tests: `ae_model` round-trips and validates the levels, and `ae_gltf::lod` checks that the levels
halve, that their errors grow, and that generation is deterministic.
`units_pick_levels_by_screen_error` (GPU) reads back each row's level and the camera commands'
counts. A big Fox at the target draws at level 0, a small one beside it at 3, and a big one off
screen at 3. With `units.lod_pixels=0` all three draw at level 0. The four frame-identity hashes
(`m16_baseline_*`, darts only) are unchanged, and the model GPU tests (draw, shadows culled,
pose, model lights, speculars, coast reflection) pass with zero validation messages.

At 1280×720 over the land map's start (10,000 a side, `--ticks 120`), the then-default 1 px against
`--unit-lod-pixels 0` changes the distant Foxes: the coarsest level loses the white tail tips,
and the crowd reads a little dimmer.

Offscreen captures at 1280×720 have zero validation messages at both settings: the land map's
start, the coast (120 units) and the water crossing at the full water tier (Foxes at the lake;
this runs the SUB cull, the reflection's lists and the overlay). Only levels 0 and 3 were seen
picked. No test asserts the shadows at a coarse level. `ae-client --bench` takes
`--unit-lod-pixels` too.

Measured on 2026-12-05 (`ae-client --bench army-fox,army-model-lights,live-fox,near-fox`,
`cb4e3b8`, release, RTX 3060 Ti, 1280×720, 300 frames after 60, one process per scene, the
machine otherwise idle; two rounds with the settings interleaved). Medians in µs, round 1 /
round 2, `--unit-lod-pixels 0` against 1:

| Scene | `gpu_total` | `units` | `shadows` |
|---|---|---|---|
| `army-fox` | 5,401 / 5,454 → 1,307 / 1,311 | 2,354 / 2,364 → 227 / 228 | 1,738 / 1,975 → 178 / 179 |
| `army-model-lights` | 8,291 / 8,369 → 4,073 / 4,080 | 4,088 / 3,892 → 2,066 / 2,068 | 2,044 / 1,660 → 177 / 178 |
| `live-fox` | 6,179 / 6,258 → 1,738 / 1,699 | 2,736 / 2,763 → 372 / 360 | 2,074 / 2,083 → 286 / 278 |
| `near-fox` | 3,873 / 3,579 → 1,186 / 1,185 | 1,430 / 1,433 → 178 / 178 | 1,373 / 1,244 → 136 / 136 |

- These runs predate the measured errors: the levels carried meshopt's estimates. Settings
  0.5, 2 and 1000 measured the same as 1: in all four scenes every Fox was at the coarsest
  level even at 0.5 px. With the measured errors the coarsest level waits for a smaller Fox, so
  1 px now draws finer levels in these scenes. Not re-measured yet.
- `units cull` does not grow with the level choice (`army-fox` 15 → 14 µs).
- `bench-diff` flags regressions of 10–30% in `live-fox` in both rounds, in `units pose`,
  `units cull`, `shadow pages`, and in `terrain`, `terrain lod` and `tonemap`, which the change
  does not touch. `live-fox` is CPU-bound (`cpu_frame` 2.8 ms), and with the GPU less busy it
  clocks down: sampled with `nvidia-smi` every 200 ms during one run each, the median graphics
  clock was 1,665 MHz at 0 and 1,485 MHz at 1, at a median utilisation of 52% and 31%.

Re-measured on 2026-12-05 with the measured errors and the levels' own vertices (`c0513b4`,
the same scenes and conditions as above, two rounds with the settings interleaved). Medians in
µs, round 1 / round 2:

| Scene | Pass | 0 px | 1 px | 2 px | 4 px |
|---|---|---|---|---|---|
| `army-fox` | `gpu_total` | 5,272 / 5,381 | 1,422 / 1,429 | 1,424 / 1,418 | 1,424 / 1,427 |
| | `units` | 2,353 / 2,363 | 305 / 306 | 306 / 304 | 305 / 306 |
| | `shadows` | 1,660 / 1,710 | 212 / 212 | 212 / 212 | 212 / 212 |
| `army-model-lights` | `gpu_total` | 8,450 / 8,489 | 4,481 / 4,480 | 4,555 / 4,650 | 4,598 / 4,495 |
| `live-fox` | `gpu_total` | 6,094 / 6,275 | 1,804 / 1,791 | 1,815 / 1,822 | 1,820 / 1,777 |
| | `units` | 2,739 / 2,755 | 462 / 462 | 467 / 473 | 470 / 461 |
| `near-fox` | `gpu_total` | 3,857 / 3,566 | 1,336 / 1,339 | 1,265 / 1,270 | 1,264 / 1,262 |
| | `units` | 1,419 / 1,425 | 260 / 259 | 220 / 222 | 218 / 217 |
| | `shadows` | 1,369 / 1,240 | 202 / 202 | 174 / 175 | 173 / 173 |

- Past 1 px only `near-fox` gains: 5% at 2 px. 4 px measures the same as 2 in all four scenes.
  The user found 1, 2 and 4 px all good to look at, and chose 2 as the default.
- At 1 px `army-fox` costs more than with the first levels (`units` 227 → 305 µs, `shadows`
  178 → 212 µs), and the same at 4 px, so finer levels are not the cause. The levels' own
  vertices are: the Fox is flat-shaded, so each corner of a level is a vertex of its own. Level
  3 references 216 vertices for its 72 triangles, against 114 shared ones before (level 1: 864
  against 670; level 2: 432 against 248), and every vertex is skinned in the vertex shader.

## Skirmish mechs (2026-12-05)

Skirmish's units wear the four mechs of Quaternius' "Animated Mech Pack" (CC0, March 2021,
`games/skirmish/content/models/mechs.LICENSE.md`) in place of the Fox, and a fourth unit kind,
`gunner`, joins the three. The defs keep their names; each names its model in `Layers.model`, and
`ae-client` draws each look with its def's model (`LOOK_MODELS`: looks 1 to 4, enemies 6 to 9 with
an observer; `SKIRMISH_LOOKS` gained a fifth colour).

| def | model | movement class | radius | hp | armor | weapon (damage, range, reload) | height / radius |
|---|---|---|---|---|---|---|---|
| `fox` | Leela (no arms) | Scout | 2.5 m | 160 | 2 | 24, 160 m, 0.4 s | 3.1 |
| `big_fox` | Mike | Heavy | 5.0 m | 520 | 8 | 60, 220 m, 1.0 s | 1.9 |
| `marsh_fox` | George | Amphibious | 3.5 m | 260 | 4 | 34, 180 m, 0.6 s | 3.1 |
| `gunner` | Stan | Scout | 3.0 m | 220 | 3 | 30, 200 m, 0.5 s | 2.3 |

- **Content.** Each mech was exported from the pack's `.blend` with its `Idle`, `Run`, `Shoot` and
  `Death` actions by `tools/blender/export_glb.py` (it gives a material whose surface is not a
  Principled BSDF one fed by its image texture: Blender's glTF exporter drops a Diffuse BSDF's
  texture, as it did for George, Leela and Mike), then converted with `ae-tool model convert
  --stance Idle`. The files: George 3.9 MB (7,864 triangles, 47 joints), Leela 2.1 MB (2,368, 17),
  Mike 3.4 MB (6,062, 43), Stan 3.2 MB (6,110, 43), each with a 2048² texture and three generated
  levels of detail.
- **Stance.** The mechs rest in a T-pose, so their rest box's footprint is their arm span (4.3
  for Mike against a body about 2 wide; Leela, armless, 1.6): fitted to the radius, they would
  have been drawn at heights from 1.3 to 3.2 times it. The model format's optional `stance` box
  (`--stance CLIP`: the vertices in that clip's first frame) sets the footprint instead
  (`Model::footprint`, for the renderer's fit, the model API's `Info` and so the sim's
  `bone_world`): Idle gives footprints 1.67 to 2.78 and the heights in the table. A model without
  a stance is unchanged, byte for byte (the content Fox still matches its conversion).
- **The script's rig** (`games/skirmish/src/lib.rs`, `names`): the Fox's clip and bone names, or a
  mech's (`Idle`, `Run`, `Shoot`, `Death`; `Body`, `Torso`, `Chest`, `Neck`, `Head`, and the right
  arm `UpperArm.R`, `LowerArm.R`, `PalmR.R` when it has one). `NameCache` keeps every model a
  system's rows wear, no longer the last one.
  - **Aim.** The chest turns about up toward the target, as the Fox's spine does. Then an armed mech
    (George, Mike, Stan) turns its upper arm to point along the aim (`Axis::RIGHT`, where the arm
    points at rest) with the lower arm held straight, both fading in from their clips over 150 ms
    (the rest pose they turn from is the T-pose); Leela turns her neck and head as the Fox does. The
    aim is answered when that bone points within 2° of the request, and the shot leaves from the
    palm (the arm is custom, so the sim knows where the palm is) or the head. The muzzle flash sits
    `FLASH_OFFSET` ahead of it along where the muzzle points (`Names::muzzle`: along the arm, or
    forward for a head), and points that way: the offset is in the unit's axes as the bone carries
    them, so the arm's turn would have carried a forward offset across the unit.
  - **Fire.** On `FIRED` a mech plays its `Shoot` clip once, additive, on layer 2 over the gait (an
    arm the aim holds keeps its aim; the rest takes the recoil). The Fox still kicks its head.
  - **Target lost.** The Fox turns its chain back to rest, then gives it to the clips. A mech's arm
    rests in a T-pose, so its chain is released at once to fade back to the clips, and its answer
    is withdrawn with it (`asked` and `aimed` zeroed): the 10,000-unit test caught answers given
    in the same tick as the release, which then pointed 90° off. The script sleeps through the
    fade before it answers again.
  - **Gait.** `Run`'s pace per rig (`MECH_GAITS`, clip seconds a metre times the radius): the
    clip's length times the footprint over the ground a cycle covers in model units, measured in
    Blender from how far a foot slides back while it bears weight (Leela and George 12.5, Mike 8.8,
    Stan 9.5): 0.139, 0.140, 0.327 and 0.305. The Fox keeps 0.6.
  - **Death.** A mech plays its `Death` clip once (it falls by itself, so no root turn), waits for
    its end (`Unit::ended`), and smokes on the ground under its root: the sim sees a clip-posed
    bone at rest, standing, so the spine would put the smoke in the air. In the bot match every
    smoke came 55 ticks after the kill (the 1.79 s clips) or 44 (George's 1.43 s).
- **Roster and factory.** The roster is `fox, gunner, big_fox, fox, marsh_fox, gunner`; the factory
  builds four defs in turn (`Factory.builds_4`).
- **Bench.** The `-fox` scenes still draw the Fox, registered under each look's model name
  (`fox_looks`), so the sim poses it by the Fox's own names and gait. Not run yet (a bench needs
  the machine to itself). The units' mix changed with the roster, so `live-fox` is no longer
  comparable with the committed baseline.
- **Tests** (2026-12-05, dev build, each binary alone under a 6 GB cap):
  - `ae_services --test skirmish` follows each unit's model (its idle and run clips, its muzzle
    bone and axis). The aim test answered 2,638 aims of 10,000 standing units at 120 circling
    ones, worst 1.996°, mean 0.45° (bound 2°).
  - The golden bot match moved on purpose (new roster, rigs and weapon): winner 0 at tick 10,981,
    `0x86dd_ff11_b60b_c73a_d5c3_fcd2_6333_70e4` (it was winner 1 at 21,000). The archives run's
    golden in `ae-headless --test packages` moved too (`ac2b8a6d…`). Both are the same in a
    release build.
  - Captured in the client: 500 a side on the 256-cell land map, 80 s in, the mechs running,
    aiming their arms and firing; validation silent. The 10,000-a-side client (the default,
    `--battle`) has not run with the mechs yet.
- **Minimum size on screen.** Zoomed out, a crowd of mechs reads as a solid carpet: a unit whose
  body (2 × its radius) covers fewer than `units.min_pixels` pixels is drawn that many pixels
  across (`sizeUnit`, `units_common.glsl`), so the units stop shrinking while the ground keeps on.
  `ae-client --unit-min-pixels N` sets it (default 1; 0: units at their own size at any
  distance; the bench takes it too). Captured 1,100 m out over 500 a side: at 7 the crowd is a
  dark disc, at 0 the units have gaps between them. The default was 7 until 2026-12-06; in
  `--battle2` zoomed out, 7 px swelled the crowds into one another, so the user chose a 1 px floor.
- **Not built yet / TODO:**
  - `HitRecieve_1`/`_2` clips are left out; a hit mech jerks its head as the Fox does.
  - The death smoke sits on the ground at the unit's position, not where the clip lays the body.
  - The gait constants are measured once in Blender; the client has no foot-slide check.
  - The defs still carry the foxes' names (`fox`, `big_fox`, `marsh_fox`).

## Mechs in the battle: the full water tier and the reflection's units (2026-12-05)

`ae-client --bench battle-mech` is `ae-client --battle` with the mechs: 10,000 a side on the
3,600 m square, every unit in its own look, the sim still at tick 300, from `--battle`'s camera.
The fox scenes draw the Fox and the other unit scenes draw darts, so no scene measured the mechs
before. The bench now also takes `--camera` (in place of the scene's) and `--no-shadows`.

Where the time went (2026-12-05, `1e8fabe`, release, RTX 3060 Ti, 1280×720, 300 frames after
60, one process per run, the machine otherwise idle; `--unit-lod-pixels 4 --unit-min-pixels
2`; medians in ms):

- At the M7 tier from 3,600 m: `gpu_total` 10.35, `units` 3.77, `shadows` 3.55, `units pose`
  1.36. Every mech is at its coarsest level (296–978 triangles, about 3 vertices a
  triangle). `--unit-lod-pixels 0` gives `units` 18.2 and `shadows` 22.5.
- The units pass is vertex-bound: 3.83 at half resolution; 3.50 with every vertex placed off
  screen (nothing rasterised); 3.42 skinned by one bone in place of four.
- The water tiers, two interleaved rounds each (graphics clock 1,890–1,920 MHz in all):

| Pass | M7 | Reflect | Refract | Full |
|---|---|---|---|---|
| `gpu_total` | 10.13 / 10.41 | 10.44 / 11.02 | 11.14 / 10.90 | 13.85 / 13.90 |
| `units` | 3.74 / 3.78 | 3.75 / 3.78 | 3.96 / 3.99 | 4.98 / 5.00 |
| `shadows` | 3.49 / 3.58 | 3.48 / 3.72 | 3.61 / 3.57 | 4.72 / 4.77 |
| first pass after `units` to read depth | `water` 1.06 / 1.04 | 1.07 / 1.07 | `water underwater` 1.07 / 1.11 | 1.14 / 1.14 |

- From farther at the full tier, `units reflect` grew: 0.003 ms at 3,600 m, 0.76 at 5,400, 1.43
  at 7,200 and 2.25 at 9,600, with both armies on dry ground 1.5–3 km from the river.

Changes (client module):

- **Riding pipelines only for floating classes** (`lib.rs` passes the waves to the units only
  when some `units.class.N` floats). Every vertex of the camera's and the casters' draws had
  sampled the ground and tested the class for nothing. Full tier from 3,600 m, two rounds:
  `units` 4.98 → 3.97 / 3.98, `shadows` 4.74 → 3.57 / 3.54, `gpu_total` 13.87 → 10.99 / 11.34.
- **The `SUB` variants only while a row needs them** (`Feed::overlay_rows`, `submerged_rows`:
  blips, ghosts, rows under the water), and the overlay records nothing without blips or
  ghosts. Full tier: `units` 3.97 → 3.74–3.77.
- **The reflection's lists only while the water is drawn.**
- **`water underwater`** skips the wave sample on ground above the slab.
- **Water tiles for the mirror cull** (`units_mirror_water.comp`; [water.md](water.md) "Which
  units the reflection draws"): a unit stays in the reflection only when a screen tile under
  its widened box can show water and its whole box passes the old test. Full tier, `units
  reflect` from 3,600 / 5,400 / 7,200 / 9,600 m: 0.003 / 0.003 / 0.003 / 0.010 ms; `gpu_total`
  11.2–12.3 ms at every distance, against 14.1–17.7 before. `units cull` 28 → 46–49 µs. `units.mirror_tiles=0` turns the tiles off; the GPU
  test `mirror_tiles_keep_the_reflections_the_water_shows` compares the two.

Checked: offscreen captures against `1e8fabe` are bit-identical (`--battle` from 3,600 and
9,600 m; the water-crossing match from 3 km, from the fleet camera and from 600 m; a coast
view with `--observer all`, and before the tiles two coast views with and without an observer). The water-crossing match's default camera differs by one pixel by one code, as it does
between two runs of one build. Validation is silent. The four water goldens were re-recorded
(the new `units.water_tiles`; the units and shadows passes no longer read `water.waves`).

Still open here:

- The 1.0–1.1 ms of the first pass after `units` that reads depth, in every tier (`water` at
  M7 and Reflect, `water underwater` with refraction). It is not that pass's shading (52–60 µs
  in the M16 records). It fell to 0.02 ms with the 40-triangle levels: the units' own tail,
  booked to the next pass (the begin timestamp comes before the barriers).
- `units pose`, 1.2–2.0 ms (one invocation a unit, bones in turn), in every tier.
- The shadow cache redraws every posed caster every frame (`shadow_mark.comp`: a posed row is
  dynamic), in every cascade with a dirty page.
- The water volume pass copied the screen every frame with the eye far above the water (about
  0.02 ms here). Since 2026-12-06 it is skipped there ("The close view's hidden work" below).
- The mirrored draw does not ride the waves: its `MIRROR,RIDE_WAVES` variants are built but
  unused, so a floating hull's reflection would sit on the flat level.
- `REFLECT_SHIFT` is a screen fraction, so from far enough (about 12 km over this map) water
  within 0.17 NDC of an army keeps it in the reflection again. Bounding the shift by distance
  changes far water's look, so it is not done.

## Unit levels of detail: a ladder to 40 triangles (2026-12-05)

The mechs' coarsest levels were 296–978 triangles at about 3 vertices a triangle (1/8 of the full
mesh, every corner a vertex of its own), so 20,002 mechs a few pixels across cost 3.8 ms of
`units` and 3.5 ms of `shadows` in `battle-mech`. The ladder now ends near 40 triangles for every
model, and the levels share vertices.

- **Ladder** (`ae_gltf::lod::ladder`): `n` rungs, `target_k = T0^(1-k/n) * 40^(k/n)`, as many
  roughly-halving steps as fit and none above 3/4 (at most 7 past the full level:
  `ae_model::MAX_LEVELS` 8). Mechs: 7 levels (Leela 6); the Fox: 296, 152, 78, 40 (it had 288,
  144, 72).
- **Candidates**, in order: meshopt's simplifier (`ErrorAbsolute | Permissive`, `LockBorder`
  only with several primitives), the same with `Prune`, `simplify_sloppy`. The first within
  80–125% of the target and at most 3/4 of the level before is kept. A prototype kept the one
  with the smallest measured deviation: it picked pruned and sloppy levels that drop whole parts
  and whose corners mostly found no wedge (38–70%), and the user saw a pale, thinned Mike at
  `--unit-lod-pixels 4`. The plain simplifier now gives every level of every content model.
- **Shared vertices** (`transfer`): each corner takes one of the full mesh's own wedges at its
  position (the face around it nearest a point 2% inside the level triangle, among faces within
  60° of it); corners with the same wedge and skin share a vertex. Vertices a triangle: 0.8–2.5
  (3.0 before); George's level 1 has 3,004 vertices, not 11,794.
- **Errors** (`deviation`, now sampled by triangle size: one sample a 1/128 of the rest box's
  diagonal along the longest edge, 6–64 an edge). `ae-tool model convert` also prints the RMS
  distance to the full mesh and to the level before, and the corners with no wedge.

| Model | Triangles a level | Error / footprint | Corners with no wedge |
|---|---|---|---|
| Leela | 2368, 1198, 599, 308, 152, 79, 39 | 0.036, 0.136, 0.196, 0.849, 0.976, 1.02 | 2–21% |
| Mike | 6062, 2958, 1444, 704, 341, 167, 81, 40 | 0.013, 0.031, 0.079, 0.590, 0.590, 0.795, 1.13 | 0.2–21% |
| George | 7864, 3697, 1739, 809, 377, 180, 85, 39 | 0.014, 0.035, 0.108, 0.559, 0.604, 0.772, 1.56 | 0.5–21% |
| Stan | 6110, 2978, 1452, 708, 344, 168, 82, 40 | 0.012, 0.034, 0.074, 0.492, 0.854, 0.870, 1.16 | 0.2–23% |
| Fox | 576, 296, 152, 78, 40 | 0.022, 0.061, 0.223, 0.223 | 1–13% |

- **The metric.** Which error should pick the level, measured over the four mechs and the Fox:
  - The max (Hausdorff) error is safe by construction (at most `lod_pixels` on the screen) but
    jumps where a thin part collapses: from 0.07–0.11 to 0.49–0.59 of the footprint near 340
    triangles (Leela 0.85 at 152), while the RMS stays at 0.03–0.09. So at 5 px and 2 px of
    error Leela drew 308 triangles and Mike 46 (7.5×).
  - An RMS rule is consistent across models but not safe: at 1 px of RMS the max error reaches
    13–15 px.
  - A triangle budget (`T_{k-1} > B · s²`, `s` the unit's diameter in pixels) keeps the four
    mechs within 1.2–2.5× of each other's triangles at every size, but forces coarse levels up to
    about √(T/B) pixels whatever their error.
  - Kept: the max error (`units.lod_pixels`, default 2) or, optionally, the budget
    (`units.lod_budget`, `--unit-lod-budget`, default 0). The user found the 2 px default good to
    look at; 4 px showed the coarse levels' loss on mechs about 7 px across.
- **Selection** (`pickLevel`): the coarsest level whose error covers at most `lod_pixels`, or
  coarser while the level before has more than the budget. `GpuClass` holds levels 1–7's errors and
  levels 0–6's triangles (144 bytes). A unit the camera does not see takes its own distance's
  level, no longer the coarsest: with a 40-triangle floor its shadow beside the screen would show.
  The L key's tints run green, yellow, orange, red, magenta, blue, cyan, white.

Measured on 2026-12-05 (`battle-mech`, release, RTX 3060 Ti, 1280×720, full water tier,
`--unit-min-pixels 2`, the default 2 px; one run each; ms):

| | 3,600 m | 1,800 m | 700 m (`2892,2892,700,3.54,0.8`) |
|---|---|---|---|
| `gpu_total` before | 9.68 | 5.57 | 4.04 |
| `gpu_total` | 2.55 | 1.90 | 2.81 |
| `units` before → now | 3.87 → 0.19 | 1.51 → 0.09 | 1.34 → 0.60 |
| `shadows` before → now | 3.35 → 0.23 | 2.18 → 0.19 | 1.23 → 0.78 |
| with `--unit-lod-budget 1` | 2.53 | | 1.70 (`units` 0.15, `shadows` 0.14) |

- `water underwater` fell from 0.3–1.1 ms to 0.02 ms with the units' geometry: the 1 ms "first
  pass after `units` to read depth" (above) was the units' own tail, booked to the next pass.
- `units pose` stays at 1.0–2.0 ms and varies run to run.

Checked: `ae_gltf` (the Fox's level 1 within 10 texels and 15°, the ladder, shared vertices on a
smooth mesh, determinism), `ae_model`, the content Fox against a fresh conversion, the packages
digest (unchanged), and both GPU suites. `units_pick_levels_by_screen_error` now expects the
off-screen Fox at its distance's level and covers the budget. Offscreen captures from 700 and
220 m have zero validation messages. The mechs were reconverted from their `.glb` sources (which
reproduced the previous content byte for byte with the previous tool).

## Unit vertices: one stream per attribute, packed (2026-12-05)

The units' vertices reach the GPU as one stream per attribute per primitive and level
(`ae_model::gpu`; `docs/models.md` has the table), not interleaved: f16 positions with 16 bits of
flags (the bitangent's sign), the normal and tangent as two f16 each on the octahedral map, uv0 and
uv1 as unorm16 over a range in the draw record, linear RGBA8 colours, u16 joints (rigid: one) and
unorm8 weights summing to 255. A uv or colour stream that holds one value is left out. The draw
record (`GpuDraw`, 80 bytes, all scalars) points at the streams. The `.aemodel` file keeps the
80-byte f32 vertex: the converter, the levels of detail and the bounds work on it, and the packing
can change without reconverting the content.

- Vertex pulling was already the path (`units_models.glsl` reads the geometry buffer by
  `gl_VertexIndex`); only the packing and the decode changed.
- The streams share the one geometry buffer (one SSBO; the record holds each stream's word
  offset). Each starts on 16 bytes, so positions, the frame and skinned joints are one `uvec2`
  load a vertex (a second view of the buffer; the padding adds 224 bytes to Mike's 420,576).
  Captures are byte-identical to the unaligned build's.
- The shadow casters read the position and skin streams (`skinPosition`); the masked caster adds
  the uv of its base colour set and the colour's alpha, and passes one uv, not both.
- Bytes a vertex: skinned 40 with every stream (80 before), rigid 30 (68). The game's models (no
  vertex colours, one uv set) take 32 skinned and 22 rigid (Leela); Mike's vertices at every level
  are 0.42 MB, 1.05 MB as f32.
- Precision on the game's models (`crates/ae_model/tests/content.rs`): positions within 1e-3 of the
  footprint at rest, 3 to 8% of level 1's error (a mech's mesh reaches about 2.5 times its footprint
  in its T-pose, and f16 keeps 11 bits), and within 1.2e-3 in the frames of every clip (the Fox's
  rises from 3.7e-4 to 7.2e-4 with its 8-bit weights); normals within 0.04°; uvs within 0.016
  texels; weights within 1/255.
- `units_draw_models` gives two blocks a colour and a uv1 stream, so the GPU decodes both (a colour
  read from the wrong stream fails it). No test or content has a negative bitangent on the GPU:
  that flag is checked on the CPU only.
- A model with a coordinate beyond f16 (65504) now fails the model set's build.
- Captures of `--battle` from 700 and 220 m (deterministic: one build twice is byte-identical)
  differ from the previous layout's in scattered single pixels at unit edges (24,000 and 38,000 of
  921,600; 1,000 by more than 8 levels), with zero validation messages. Both GPU suites pass.
- Frame time (2026-12-05, `e0787a1` against `d6cf44f`, release, RTX 3060 Ti, 1280×720,
  `battle-mech` at the full water tier with shadows, `--unit-min-pixels 2`; two rounds a layout,
  alternated, each layout with its own module; medians in ms, the rounds' mean):

  | view | levels | `gpu_total` old → new | `units` | `shadows` |
  |---|---|---|---|---|
  | 3,600 m | on (2 px) | 2.53 → 2.53 | 0.189 → 0.192 | 0.232 → 0.230 |
  | 1,800 m | on | 1.89 → 1.89 | 0.089 → 0.090 | 0.188 → 0.189 |
  | 700 m | on | 2.81 → 2.78 | 0.599 → 0.586 | 0.778 → 0.772 |
  | 3,600 m | off (every mech full) | 43.3 → 43.3 | 18.62 → 18.64 | 22.24 → 22.20 |
  | 700 m | off | 16.43 → 16.19 | 6.18 → 6.06 | 8.81 → 8.70 |

  Rounds agree within about 1%. `bench-diff` finds no regression and no improvement in any of
  the five. Halving the vertex bytes and splitting the streams changed frame time by 2% at most,
  even with every mech at full detail: the attribute fetch is not what limits the units' and the
  shadows' passes.
- One-bone skinning (an experiment, not kept: the first joint's palette row at the weights' sum),
  the same views and rounds against `d6cf44f`: `units` 0.587 → 0.578 ms at 700 m with levels,
  18.55 → 18.61 and 6.06 → 6.04 with every mech full; `shadows` within 0.5%. The blend is not the
  cost either, though it was cheap to drop: 89–100% of the mechs' vertices have one bone with
  weight (Leela 100%, George 98%, Stan 93%, Mike 89%; the Fox 43%), and their unused slots read
  joint 0's row, which stays in cache. With the attribute fetch, the blend and (earlier, at the
  old levels) rasterisation each worth under 10% of `units`, what is left is per vertex
  invocation: the instance's reads and placing (`placedUnit`, `drawnRow`, the rotation) and the
  invocations themselves. Not measured yet.

## Unit vertex work: meshlets estimated, the passes counted (2026-12-05)

Whether meshlets with cone and bounds tests (no mesh shaders: a compute cull per visible unit and
meshlet, then indexed draws of the survivors) would pay for the mechs, estimated before building
them, then the passes counted on the GPU.

**Skinning is no obstacle.** 89–100% of the mechs' vertices hang on one bone (Leela 100%, George
98%, Stan 93%, Mike 89%; the Fox 43%). Meshlets built per bone stay rigid with it, so their
bind-space sphere and cone stay exact under its palette matrix; a blended meshlet's sphere would
be the union of its bones' and it would take no cone.

**Cones would cull almost nothing.** Estimate (an uncommitted test over `ae_gltf`'s meshopt:
per-bone meshlets of 64 vertices and 124 triangles, cone weight 0.25, posed at 8 frames of each
model's Run clip, 12 headings, the battle camera's rays over its frustum and the sun's): the cone
test culls 0–2% of the vertex work at every level of every mech, from the camera and from the sun.
The mechs are low-poly parts; a meshlet holds a whole closed part, whose normals point every way
(on Mike's full level 34 of 107 meshlets have a cone at all, on level 3 one of 24). Smaller
meshlets cone better but duplicate more vertices: 8-triangle ones cull 20–23% at the full level
for 32–54% more meshlet vertices, and 3–4% at level 3, which the 220–700 m views draw. A smooth
control sphere culls 33–40%, so the test works. Per-meshlet frustum tests add little over the
per-unit cull, and nothing occludes much from an RTS camera.

**The passes are bound by primitives.** The profiler now counts each pass (pipeline statistics,
`stats/<pass>/...` in the bench records). `battle-mech`, full water tier, shadows, 2 px:

| view | pass | ms | primitives | vertex shader runs | fragments | Gprim/s | G runs/s |
|---|---|---|---|---|---|---|---|
| 3,600 m | `units` | 0.199 | 0.67 M | 1.57 M | 0.03 M | 3.4 | 7.9 |
| 3,600 m | `shadows` | 0.236 | 1.03 M | 2.58 M | 0.07 M | 4.4 | 11.0 |
| 700 m | `units` | 0.590 | 2.24 M | 3.92 M | 0.24 M | 3.8 | 6.7 |
| 700 m | `shadows` | 0.777 | 3.58 M | 6.54 M | 0.46 M | 4.6 | 8.4 |
| 3,600 m, every mech full | `units` | 18.5 | 86.2 M | 97.4 M | 0.07 M | 4.7 | 5.3 |
| 3,600 m, every mech full | `shadows` | 22.1 | 102.9 M | 116.7 M | 0.22 M | 4.7 | 5.3 |

The primitive rate holds at 3.4–4.7 billion a second while the vertex shader's rate varies
twofold: the time follows the triangles drawn, not the vertices or the pixels. Hardly any of them
make a pixel: at 700 m, 2.24 M triangles give 0.24 M fragments. That is why the attribute fetch
(the packed streams), the skin's blend (one-bone experiment) and rasterisation (the earlier
no-raster experiment) each moved the passes by under 10%, and why moving the per-unit placement
out of the vertex shader would not either (the cull already computes it once per unit; the vertex
shader reads two vec4s). The passes draw with `CULL_NONE`; back-face culling and the vertex
outputs' size were measured next (below).

Not building meshlets. What cuts the time is fewer triangles: the triangle budget
(`--unit-lod-budget 1`: 700 m 2.81 → 1.70 ms, measured above), or a level metric that counts
triangles a pixel. (Coarser levels for the shadow casters: not wanted.)

## Unit triangles: back faces, vertex outputs, the shadow casters measured (2026-12-05)

Three experiments on the finding above, as uncommitted variants of the scene module:
`battle-mech`, full water tier, 2 px, two interleaved repeats each (they agreed within 0.01 ms).

| variant | view | `units` ms | `shadows` ms | GPU total ms | `units` fragments | `shadows` fragments |
|---|---|---|---|---|---|---|
| as committed | 700 m | 0.592 | 0.778 | 2.969 | 0.237 M | 0.465 M |
| `CULL_BACK`, both passes | 700 m | 0.489 | 0.597 | 2.683 | 0.170 M | 0.232 M |
| outputs but the position folded | 700 m | 0.471 | 0.775 | 2.841 | 0.237 M | 0.465 M |
| as committed | 3,600 m | 0.198 | 0.236 | 2.700 | 0.026 M | 0.066 M |
| `CULL_BACK`, both passes | 3,600 m | 0.197 | 0.212 | 2.673 | 0.017 M | 0.033 M |
| outputs but the position folded | 3,600 m | 0.191 | 0.236 | 2.699 | 0.026 M | 0.066 M |

**Back faces.** The primitives counted stay the same, but culling them raises the rate: at 700 m
the camera's pass goes from 3.8 to 4.6 billion a second (−17%) and the shadows' from 4.6 to 6.0
(−23%); the frame 0.29 ms (−10%). At 3,600 m only the shadows gain (−10%). The winding is right
as drawn (counter-clockwise front; `CULL_FRONT` turns the mechs inside out). The image changes:
in a 45 m close-up (`ae-client --battle --camera 2892,2892,45,3.54,0.5`, deterministic, 0 pixels
between two baseline captures) culling the camera's pass changes 356 pixels, where a few open
sheets lose their back (a claw's plate; the mechs' one material is `doubleSided`), and culling the
shadows' 4,219, thin self-shadow lines along the parts' edges.

**Vertex outputs.** The camera's vertex shader hands the rasteriser 23 scalars a vertex (position,
world position, normal, tangent, both uvs, colour, material word); the shadows' 3 to 4. The variant
kept every value computed but folded it into the world position (×1e-30) and gave the fragment
shader constants: the camera's pass at 700 m 0.592 → 0.471 ms (−20%), its rate 3.8 → 4.75 billion
a second, the shadows' rate. At 3,600 m −4%. The fragment shader got cheaper too (constant uv and
normal), but at 0.24 M fragments that bounds its share small. The size of the outputs, not the
shader's work, is the camera pass's extra cost over the shadows'.

**The shadow casters.** At 700 m every model caster lands in cascade 0 alone: drawing only cascade
0 gives the full 3.58 M primitives, cascades 1 or 2 alone 0.24 M (the darts' caster draw, 4
triangles for every row in each cascade, degenerate for model rows). So there are no duplicate
draws to remove there (coarse pages under a finer cascade's interior are never backed,
`shadow_reset.comp`). Of the 3.34 M model triangles, the 2.24 M of the rows the camera sees match
its pass; 1.10 M (33%, 0.24 ms) are rows outside its frustum whose sphere touches a dirty page the
view needs. Whether their shadows reach a receiver is tested only at page grain (64 texels).

**Built: back-face culling of the models** (`ae_model::faces`, docs/models.md § Back faces). The
camera's and the reflection's model pipelines cull back faces, the shadow casters front faces (the
light's view is mirrored: the faces toward the sun stay; a capture with `CULL_FRONT` on the casters
alone matched the unculled one pixel for pixel, `CULL_BACK` drew the far sides and moved the
self-shadow lines). Each double-sided primitive's open pieces are drawn again with the winding
reversed, which brings back the claw's plate: 11–21% more triangles on the mechs' full levels, up
to 40% on a coarse one. The 45 m close-up now differs from the unculled frame in 227 pixels (max
over channels > 2), the 150 m view in 801, all in distant crowds and invisible side by side; with
every unit at its full level (`--unit-lod-pixels 0`) the close-up matches the unculled build pixel
for pixel, so the rest is the coarse levels' simplified geometry. The reflection's winding
(`front_face(true)`) is right: `coast_planar_reflection_is_clipped_and_observer_safe` draws a
model box in it and fails with `CULL_FRONT` there. The Fox (one-sided, its levels 2 and 3 open
pieces) matches the unculled build pixel for pixel at level 2 (`--model fox.aemodel`, 45 m; level
3 shares level 4's error and is never picked). Validation clean, the GPU suites pass. The
triangle budget (`--unit-lod-budget`) counted the doubled triangles in each level's total (no
longer: the build below draws each triangle once).

Timed against the unculled build (`battle-mech`, full water tier, 2 px; three interleaved repeats,
medians, spread under 0.02 ms):

| view | build | `units` ms | `shadows` ms | GPU total ms | `units` primitives | `shadows` primitives |
|---|---|---|---|---|---|---|
| 700 m | unculled | 0.591 | 0.777 | 2.967 | 2.24 M | 3.58 M |
| 700 m | culled, open pieces doubled | 0.565 | 0.689 | 2.851 | 2.66 M | 4.22 M |
| 3,600 m | unculled | 0.199 | 0.236 | 2.721 | 0.67 M | 1.03 M |
| 3,600 m | culled, open pieces doubled | 0.232 | 0.242 | 2.766 | 0.83 M | 1.22 M |

The doubled triangles (+19% at 700 m, +24% at 3,600 m) eat most of the culling's gain: at 700 m
the frame gains 0.12 ms (the experiment without them: 0.29 ms), at 3,600 m it loses 0.05 ms
(`bench-diff`: `units` +17.5%, regressed).

**The open pieces drawn once, two-sided, instead** (`f34d1ad`): each (class, level, primitive)
has two commands, its closed pieces culled and its open ones two-sided, in four pipeline groups
(opaque and masked, each culled and two-sided). The primitives are the unculled build's. Same
bench, three interleaved repeats against the unculled build:

| view | build | `units` ms | `shadows` ms | GPU total ms |
|---|---|---|---|---|
| 700 m | unculled | 0.588 | 0.774 | 2.960 |
| 700 m | open pieces two-sided | 0.505 | 0.615 | 2.724 |
| 3,600 m | unculled | 0.197 | 0.234 | 2.709 |
| 3,600 m | open pieces two-sided | 0.204 | 0.224 | 2.715 |

At 700 m the frame gains 0.24 ms (−8%; `bench-diff`: `units` −13.8%, `shadows` −20.2%), most of
the experiment's 0.29 ms; at 3,600 m it is unchanged (`bench-diff`: no regression). Against the
unculled frames: 10 pixels differ in the 45 m close-up, 309 at 150 m, none at full detail
(`--unit-lod-pixels 0`). Validation clean, the GPU suites pass.

## Unit levels of detail: one texture island a triangle (2026-12-05)

The Fox at level 2 drew white and dark bars across its flank, haunch and tail (the L key's tint
showed them through its 30%). Its texture is an atlas: the body, legs, ears and tail are separate
islands, with olive filler between them and white strips at their edges. meshoptimizer collapses
across seams (`Permissive`; the flat-shaded Fox has a seam at every edge), so a coarse triangle
can cover parts of the surface that lie in different islands; `transfer` gave each corner the
wedge nearest it, its three corners could pick three islands, and the interpolated UVs swept
across the atlas. Most such corners had found a wedge: the Fox's corners with no wedge are 0.8%
at level 1 and 2.2% at level 2, but 33 of level 1's 296 triangles and 70 of level 2's 152 spanned
more than 0.15 of the texture (up to 0.86; the full mesh's widest is 0.13).

- **Built** (`ae_gltf::lod::transfer`): the full mesh's faces are joined into texture islands by
  their vertices of equal rest position and `uv0`. Each level triangle takes the island of its
  primitive's face nearest its centre (turned within 60° of it if one is). Its corners prefer a
  wedge in that island and share it as before; a corner with none keeps the nearest wedge's other
  attributes and takes the UVs of the island's nearest point (unshared), and so does a corner
  with no wedge at all. Triangles and errors are unchanged: only UVs, and the sharing, are.
- **Measured** (`ae-tool model convert`, corners off their triangle's island): the Fox 1.9, 9.0,
  19.2, 27.5% at levels 1–4; the mechs 1.1–2.0% at level 1, up to 35–49% at their coarsest.
  Vertices over all levels: the Fox +2%, the mechs +5–7% (Mike 13,143 → 14,085). The Fox's
  level 2: 37 triangles span more than 0.15, every one inside one island, at most 0.40.
- **Seen** (45 m close-up, `--unit-lod-pixels` 30, 100 and 400, against the old models): the
  Fox's bars are gone at levels 2 and 4. On the near mech, whose level 3 drew dark plates with
  orange chevrons where the full mesh has a white, rusted front panel with a lens, the level now
  draws the panel. A few coarse triangles still stretch one island's texture (a dark sliver under
  the Fox's belly at level 2). Validation clean.
- **Tests**: `a_level_triangle_takes_its_uvs_from_one_texture_island` (a field in two islands, u
  offset by 2): with the wedge choice of before, a level-1 triangle's u ran from 0.44 to 2.56.
  The workspace tests and the GPU suites (59 and 18) pass on the reconverted models.
- The content's five models are reconverted (`fox.aemodel` and, with `--stance Idle`, the mechs).

## Unit levels of detail: mirrored UV folds (2026-12-08)

The user saw Mike's body panel, seen from above, drawn with dark streaks at a coarse level. The mechs'
textures are mirrored: a panel's two halves share their UVs and meet at a fold, vertices of equal
position and UV where the faces' UV areas change sign. The simplifier works on positions alone
and collapsed the fold's vertices, so a level triangle ran from one edge of the panel to the other
with the same u at both ends: one column of texels smeared across it (George's panel: u 0.3769 at
z = ±0.262, 0.3407 at the fold, all three corners of the level triangle at 0.3769). The texture
islands could not catch it: the two halves join at the fold and are one island.

- **Built** (`ae_gltf::lod::Folds`): at a position and UV where faces of both orientations meet,
  a vertex both sides use gets a copy for the negative faces, and every vertex there is tagged
  `SimplifyVertex::Protect`. meshoptimizer then sees the fold as a seam that `Permissive` may
  collapse along but not across. `Protect` only acts on seams: a fold vertex of one index is
  manifold to meshopt, so it must be split.
- **Candidates**, in order: the simplifier with the folds protected (`Simplify`), without
  (`AcrossFolds`), the protected one with `Prune`, `simplify_sloppy`. Once a candidate fits,
  `AcrossFolds` is still measured, and it is taken if the fitting one strays more than
  `FOLD_COST` (1.25) times as far. Protecting the folds leaves fewer cheap collapses: George's
  818-triangle rung lost its antenna (1.17 against 0.23 across the folds), and the coarse rungs
  stray up to 1.8 times as far. Trying `AcrossFolds` before `Prune` gave Stan's level 7 back its 40
  plain triangles (the pruned 32 had 52% of their corners without a wedge).
- **Kept levels** (error over the footprint; `AF`: across the folds, as before):

| Model | Triangles a level | Error / footprint |
|---|---|---|
| George | 3697, 1739, 809 AF, 375, 180, 85, 47 | 0.014, 0.034, 0.108, 0.557, 0.747, 0.813, 1.67 |
| Mike | 2958, 1444, 704, 343, 167, 81 AF, 40 | 0.013, 0.031, 0.079, 0.591, 0.715, 0.795, 1.34 |
| Stan | 2978, 1452, 708, 344, 168, 82 AF, 40 AF | 0.012, 0.034, 0.074, 0.495, 0.631, 0.870, 1.16 |
| Leela | 1198, 607, 307, 155, 79 AF, 39 AF | 0.041, 0.136, 0.196, 0.930, 0.976, 1.02 |

- **Measured** with a CPU render (rest pose, orthographic from six sides, the base colour texture's
  nearest texel): pixels whose colour differs from the full model's by more than 90 (sum over RGB),
  at levels 1 and 2. George 11.0, 23.1% → 3.6, 14.7%; Mike 11.3, 18.8% → 4.2, 12.2%; Stan 7.6,
  12.7% → 3.4, 9.2%; Leela 7.2, 18.0% → 5.8, 15.8%. Close-ups from above: Mike's panel (a black
  slab at level 1, streaks at level 2) and Stan's black wedge at level 1 are gone; Leela's visor
  is kept at level 3. Not yet seen in the client.
- George's level 7 (47 triangles) has 78% of its corners without a wedge and Mike's (40) 46%.
- The Fox and the monsters have no folds: they reconvert byte for byte the same. The mechs are
  reconverted (`--stance Idle`).
- **Tests**: `no_level_triangle_crosses_a_uv_fold` (a field mirrored about its middle; fails
  without the protection: a level-1 triangle from x − 8 = −1 to 1). `ae_gltf`,
  `ae_model --test content` and the content Fox pass; the workspace and GPU suites were not run.

## Skirmish monsters: a second faction (2026-12-05)

Allyteam 1 fields four of Quaternius' monsters (Poly Pizza, CC0; by their date the "Ultimate
Monsters" pack) instead of the mechs; allyteam 0 keeps the mechs.

- **Defs.** Each monster def extends the mech def it stands in for and changes only its model and
  look: `alien` (`fox`, look 5), `demon` (`gunner`, 8), `orc` (`big_fox`, 6), `frog`
  (`marsh_fox`, 7), and the `den` (`factory`) builds them. `FACTIONS` (`games/skirmish`) gives each
  allyteam its factory and starting roster (`alien, demon, orc, alien, frog, demon`).
- **Models.** `tools/glb_clips.py` keeps the four clips the game plays (`Idle`, `Run`, `Death`, and
  `Punch` as `Shoot`) and repacks the buffer. The four share one 43-joint rig; the Demon's trident
  and the Orc's axe are a second skin over the same joints with their own inverse bind matrices,
  so those two have 86 joints.
- **Size.** Fitted by their boxes, the A-pose arms and the weapons made the monsters 0.50 to 0.95
  times their mechs' heights (the Demon 4.3 m against Stan's 6.9). `ae-tool model convert
  --footprint R` stores the footprint radius in the model (`Model::footprint`, an optional header
  field; models without it are unchanged byte for byte), and the monsters take 1.08, 1.26, 1.57
  and 0.811, which draws each as tall as its mech (7.8, 6.9, 9.6, 10.8 m). Across the ground they
  then reach past their radius: the Alien 1.5 times, the Demon 1.6, the Orc 1.05, the Frog 2.0.
- **Rig.** A monster aims its left arm (`UpperArm.L`, `LowerArm.L`, the hand's `Middle1.L`), the
  hand that holds the weapon, and fires from that hand along the arm's direction at rest, taken
  from the rest chain (`rest_dir`); its `Shoot` is the right hand's punch, added over the run.
  `MONSTER_GAITS` are estimates: the footprint over 6.75 model units a second, how fast a planted
  foot slides back in the shared `Run` (5.3 and 8.2 measured on the two feet).
- **Client.** Four more looks (9) make 19 classes with an observer (own, seen, the blip), so
  `MAX_CLASSES` is 32 (the engine's units, the module's feed, units, pose and shader).
- **Tests** (2026-12-05, each binary alone under a memory cap):
  - The golden bot match moved on purpose: winner 1 at tick 20,402,
    `0x8b32_8722_c9f3_4039_4a68_a952_6157_5003` (it was winner 0 at 10,981), the same at 1, 2
    and 4 workers and in a release build. The archives run's golden moved too (`10bb7c2c…`).
  - The aim test passes in a dev build: 10,000 standing mechs at 120 circling monsters, every
    answered aim of either side scored against its own model's rig. How many of the monsters'
    aims it scored was not printed. The archives run is the same in a release build too;
    `ae-headless --test lockstep` and the `ae-client` tests pass on the resized models.
  - `the_games_models_pack_within_their_bounds`: the monsters' error in the clips' frames is
    1.86e-3 to 3.62e-3 of the footprint (8-bit weights; at most 1.2 cm drawn), the mechs' up to
    1.17e-3; the bound is now 4e-3.
  - The mechs reconvert byte for byte (Stan and George checked).
  - Captured in the client (`--param` 170 m map, 12 a side): both factions fight at matching
    heights, the monsters drawn as enemy classes too; validation silent.

## Soft shadows: a sun disc for the hills and the units (2026-12-05)

The sun is a disc `sun.angle` degrees across, 10 by default (an art size: the real sun is 0.53,
whose penumbrae are under a shadow texel at play distance). `ae-client --sun-angle DEG` sets it
(0 to 30; 0 is a point sun); `TerrainInfo::sun_angle` carries it and `Ground::settings`
publishes it to the module as `sun.angle`. Branch `soft-shadows`.

- **The hills** (the module's `hills.rs` and `hill_shadows.comp`; on the CPU, in
  `terrain/sun.rs`, until 2026-12-06). The `hill shadows` image is RG32F, per corner:
  - `lit`, the shadow height for the disc's lower edge: above it the whole disc shows;
  - `umbra`: below it none does. Where the ground is in the umbra it is the upper edge's shadow
    height. Where the ground sees part of the disc it lies under the ground, placed so that the
    fade from `lit` gives the ground its exact share: the march also keeps the steepest rise
    toward the sun, `R = max (H(p + t d) - H(p)) / t`, and the disc hides
    `(R - tan lower) / (tan upper - tan lower)` of itself, however many hills overlap. With one
    blocker `lit - umbra` is its distance times `tan upper - tan lower`.

  One march toward the sun keeps every maximum, exact where `lit` is over the ground (past the
  blocker that sets `lit` nothing rises steeper). `sunAt` (terrain, units, particles) fades from
  `lit` down to `umbra`; with a point sun `umbra` is `lit` and the fade is the old one (bit for
  bit with the CPU bake; the GPU bake is not compared at 0 degrees). A shadow's end softens with the distance from its caster; its sides stay as sharp as the
  heightmap's corners. 8 bytes a corner (52 MB at 2561², against 26 MB of the point sun's R32F).
  - The bake is a compute pass in the module, run on demand over the engine's heights: the whole
    map on the first frame, when the module's state is fresh and when the sun moves or changes
    size (the sun is fixed today; a redeclare with a new `sun.angle` rebakes), then after a
    terrain edit only
    the rectangles its shadow can reach, the edited corners moved away from the sun as far as the
    map's relief over the lower edge's rise. An edit that moves the map's highest point bakes the
    whole map (how far each march goes, and `umbra` where the whole disc shows, follow it; a
    point sun's march does not). The engine sends the edited corners and the height range in the
    frame block (render contract version 8: `FrameData::ground_edits`, at most 8 rectangles,
    `ground_range`); `TerrainUpdate` carries the range from the editor. One thread per corner
    marches as the CPU did, reading four texels for each bilinear sample, from absolute corner
    coordinates, so a rectangle's bake equals the whole map's.
  - Against the CPU bake it replaced (the branch's previous commit, built from the same tree), the
    mesa close-up (`--map generated --units 0 --camera 10750,9800,700,3.14,0.6`) differs in 15
    pixels at 30 degrees and 3 at 3 degrees, each by 1 of 255.
  - Two earlier versions were wrong: one held `umbra` to the ground (the corner counted as its
    own blocker), the next to one cell's rise under it (the next corner). Both left the ground's
    penumbra nearly as dark as the umbra with a fixed-width fade at its end; seen in
    `ae-client --map generated --units 0 --sun-angle 30`.
  - The sides softened too for a while: the ground's share of the disc blurred across the sun's
    direction, as wide as the disc at the blocker's distance (RGBA32F with the ground's height,
    16 bytes a corner, and a gather on load and edits). Against the lit and umbra heights alone it
    changed little: the largest difference 25 of 255 in a mesa close-up (203 pixels of 922k over
    8) and 30 in a wide view at 30 degrees (1.3% over 8). Removed (2026-12-06).
    `a_cliffs_penumbra_does_not_band` and `a_round_mesas_penumbra_does_not_band`, written for a
    banding in that blur, then held the fade at the ground never to fall along a shadow, until
    they went with the CPU bake.
- **The units** (`unit_shadows.glsl`'s `shadowSoft`): percentage-closer soft shadows on the
  virtual pages.
  - `shadow tiles` (`shadow_tiles.comp`), after the casters, sums up each page drawn this frame:
    per 16×16-texel tile, the caster nearest the sun and the farthest texel, 16 bits each rounded
    outward, in 128 more rows of `shadows.map` keyed by physical slot (a cached page keeps its
    summary).
  - A receiver reads the tiles in reach: no caster nearer the sun, lit; every texel nearer, umbra.
    Else gathers find the blockers' mean depth over the nearest caster's penumbra (4 when that
    disc is under 3 texels across, else 8), and bilinear taps filter over theirs (4 up to a
    2-texel radius, 8 up to 4, else 16). When the whole reach lies in one page its table entry is
    read once. Each tap compares at the receiver's plane under it (no slope bias).
    The taps' disc turns by an integer hash of the quarter texel's place in the world (the
    level's origin, whole pages, plus its place in the level), so the grain holds as the
    cascades' origins snap; no temporal filter here.
  - Reach: `SHADOW_SOFT_REACH` (40 m toward the sun) times tan(half the angle), at most
    `SHADOW_SOFT_RADIUS` (8 texels) of a level. The receivers' page pad and the coarse levels'
    pruning pad grow by it. With a point sun the receivers take the bilinear lookup as before and
    `shadow tiles` records nothing.
- **Tests** (RTX 3060 Ti, validation on, 0 messages in the Skirmish suite):
  - `hills_shade_away_from_the_sun`, sorted by rays toward the disc against the towers (the
    towers grown by a cell for lit ground, the plateau a cell in for the umbra): sunlit ground and
    the sunlit unit unchanged byte for byte; 9 of 9 deep points under each tower a quarter darker
    or more; 10 of 10 penumbra points (a quarter to three quarters of the disc hidden at all four
    corners of a cell) between the umbrae (median 0.51 of the sun) and the sun; levelling a tower
    by an edit (under the highest point) takes its shadow away.
  - `hill_shadow_edits_match_a_fresh_bake`: an off-screen tower raised over the highest point, a
    new one on the map's edge, the first lowered again, the second taken away and the first raised
    under the highest point draw the frame of the final map loaded fresh, byte for byte (1,660
    bytes differ from the map before the edits). With the reach cut to one cell it fails (1,641
    bytes differ).
  - `hills.rs`'s host tests: the disc's two rises, an edit's reach (away from the sun, clipped to
    the map), and which frames bake what.
  - The CPU bake's unit tests went with it, among them `a_wall_casts_a_penumbra_that_widens` and
    the two that held the fade never to fall along a shadow (`a_cliffs_penumbra_does_not_band`,
    `a_round_mesas_penumbra_does_not_band`).
  - `units_cast_shadows`: against a point sun, A's shadow edge has 116 points between shade and
    sun against 61 (A is a low dart; the 10 degree disc widens its edge by some 13 cm).
  - The four M16 baseline frames, with the default angle set to 0, match the hashes pinned
    before the branch bit for bit (checked with the GPU bake and the smaller search at the
    merge); at 10 degrees they are re-pinned. With the CPU bake, `ae-client --map generated
    --units 0 --sun-angle 0 --capture` was byte for byte the frame before the branch (not
    rerun with the GPU bake). The Skirmish graph goldens gain `shadow tiles`.
  - `units_cast_shadows` (its point-sun map through the GPU bake) passes unchanged: 116 edge
    points between shade and sun against 61.
  - At the merge (`2e52638` plus the re-pin): `tools/fmt.sh --check` and clippy clean; every
    workspace package's tests, one package at a time; the 18 engine GPU tests; all 60 Skirmish
    GPU tests (the four M16 ones after the re-pin); the module's 38 host tests. Validation
    reported no messages but the one `gpu_assisted_validation_reports_an_unbound_handle`
    provokes.
- **Cost** (`ae-client --bench`, 1280×720, RTX 3060 Ti, machine otherwise idle, 2026-12-06;
  `gpu_total`, the sum of the passes' medians, against the fork point `87d7feb`; base against
  base showed no change):
  - With a point sun (the default angle set to 0 for the run: bench scenes ignore `--sun-angle`)
    all 23 scenes are 0.3–2.7% (6–33 µs) above the base: mostly the idle `hill shadows` and
    `shadow tiles` passes at the timer's floor (about 5 µs each), and `water underwater` +9 µs
    in water-close and water-overview.
  - With the 10-degree disc, before the smaller search (16 texels, 8 + 16 taps): +10% to +46% in
    the scenes with units, all in the receivers' lookup (near-fox 1.20 → 1.76 ms: `terrain` 287 →
    563 µs, `units` 108 → 315 µs; army 0.83 → 1.07 ms; battle 1.61 → 1.99 ms).
  - With the smaller search (8 texels, taps by radius, one table read per page): near-fox 1.65
    ms, army 1.01, army-fox 1.53, battle 1.87, lights-200 1.22, lights-1000 1.50; 20–35% of the
    disc's cost recovered. At 600 m and 150 m the frame is unchanged to the eye; at 60 m the
    widest penumbrae are narrower (the cap binds when a texel is under about 0.44 m).
  - The idle `hill shadows` pass reads about 5 µs a frame. One capture's whole-map bake on the
    2560-cell water map (heights over a small range) took 0.059 ms; not a benchmark.

## GPU profiling in the window (2026-12-06)

Branch `fix/pass-timings`. The window had no per-pass GPU times (the `--battle2` notes in TODO):
`GpuRenderConfig::profile` was `false` and nothing read the executor's frames.

- **F8** turns profiling on and off at run time (`--gpu-profile` starts with it on). Off is the
  default and costs nothing: `Executor::set_profile(ProfileLevel::Off)` waits for the device and
  destroys every query pool, and a frame records a query only where a pool exists. On is
  `ProfileLevel::Draws`; the bench and `--capture` keep `ProfileLevel::Passes` (what
  `ExecutorConfig::profile` gives).
- **Per draw.** `PassContext::span(label, record)` puts two timestamps and a pipeline-statistics
  query around one draw or dispatch, booked to `label` in its pass. The scene module's replay
  (`scene/replay.rs`) wraps each draw and dispatch with its pipeline's name; the engine's tail
  wraps its own (`rmlui paint`, `rmlui mask`, the fullscreen programs by their labels, `text`).
  Copies, fills and barriers are not spans: they count in their pass's time only. Two
  statistics queries cannot be active at once, so at `Draws` a pass opens none of its own and
  its counters are its spans' sum. Each slot has draw pools (room for 256 spans at first); a
  frame's spans take query indices from an atomic counter (recording threads), those past the
  pool's room go unmeasured, and the slot's pools grow to the next power of two once its fence
  is waited. A readback (`Executor::take_gpu_detail`, `profile::GpuFrame`) sums the spans per
  pass and pipeline.
- **The window** (`profile::ProfileWindow`, on the render thread): the last 2 s of frames, at
  most 240, started over at a rebake and at each toggle. Every 250 ms its summary goes to the
  main thread: per pass and per shader the median (the bench's: the sorted samples' element at
  `round((n-1)/2)`) and the max; a shader absent from a frame counts 0 in it. The title shows
  the sum of the passes' medians and the three costliest passes.
- **P** prints the camera line, then the table: a header (extent, encoding, present mode, units,
  frames and seconds, queries a frame, draws left unmeasured), a v-sync note when the present mode
  is FIFO (lower clocks inflate the times; V), `gpu_total` as the sum of the medians and as the
  median of the frames' sums, then each pass (`pass/<name>`) costliest first with its shaders
  indented under it: median and max ms, share of the total, draws a frame, input-assembly
  vertices and primitives, vertex invocations, primitives out of clipping, fragment and compute
  invocations, and ns per invocation of the busiest stage (= ms per million). Passes at
  0.000 ms fold into one line. The columns are a list (`profile::COLUMNS`); a new one is an
  entry there.
- **Pass times start after the pass's barriers.** The begin timestamp used to be written before
  the barriers, so a pass's time took in its layout transitions and the wait for the previous
  pass's tail. Now it is written after them, at every level. This changes what `pass/*` means in
  every bench record: `bench/results/baseline/`'s GPU records predate it (TODO).
- **Per-draw timestamps may change what they measure.** A timestamp at `ALL_COMMANDS` is written
  once every earlier command has finished, and on some GPUs that drains the pipeline, so with F8
  on each draw may finish before the next starts and the times may be higher than with F8 off
  and than the bench's; the header says so. Not measured (TODO). Use them to rank passes and
  shaders, not as the frame's cost.
- `--capture FILE --gpu-profile` prints the same table for the captured frames (headless, with
  the HDR fields replaced by `SDR readback, offscreen`).
- Queries: `ae-client --battle2 --capture F --gpu-profile` (release, 1280x720, tick 300, before
  the armies meet, so no particles; `AE_VK_VALIDATION=1`, 0 messages) wrote 423 queries a frame:
  45 passes' 90 timestamps and 111 spans of three (two timestamps and a statistics query), in
  the first 256-span pools; 13 passes had a median of 0.000 ms. A second capture with
  `--explode 30 --capture-seconds 2` (particles and lights drawing; 0 validation messages)
  wrote 483, after its pools grew from a temporary 4 spans (no span unmeasured at the end).
  Neither capture's times are measurements (a capture, the GPU shared with other work).
- Tests: `ae_render`'s `profile` unit tests (the window's cap and span, medians and maxima,
  per-shader sums with absent frames, the table's order, indent, derived columns and fold),
  the GPU test `profile_levels_switch_between_frames_validation_clean` (off → draws → passes →
  off between frames of a baked graph, validation clean, the same image as never profiling),
  `depth_and_multiple_targets` (with three recording threads, per draw: each pass's spans
  booked to its pipeline across the threads) and `ae-client`'s play test (F8 and P become
  requests).
- Saving a P printout as a bench record was considered and declined.

## The close view's hidden work: the terrain's back faces, the volume's copy (2026-12-06)

Branch `fix/terrain-cull`. At the user's 28 m view in `--battle2` (TODO, "Low fps zoomed right
in") the terrain shaded 1.81 fragments a pixel, and the water volume pass shaded every pixel
with the eye above the water.

- **The terrain culls its hidden side.** Each LEB bisection reverses a triangle's winding (both
  children of `(v0, v1, v2)`, `(v0, m, v1)` and `(v1, m, v2)`, turn the other way), so the leaves'
  winding alternated with their depth: either cull mode removed every other depth's leaves (a
  checkerboard of holes over mixed LOD). `terrain.vert` now swaps `v0` and `v2` at even depths,
  so every leaf winds as the roots (depth 1) do. The 16-triangle sub-mesh is symmetric under the
  swap: the same triangles and lattice points, only their vertex order flips, so neighbouring
  leaves still share bit-identical vertices. The visible ground is then the back face of the
  engine's counter-clockwise front face, so the main view's terrain pipelines (the draw, the
  decal and refraction-owner variants, the wire overlay) cull `FRONT`. The mirror's terrain
  pipeline (`reflect.rs`) still draws both sides. The module setting `terrain.cull=0` draws both
  sides (the tests' reference).
  - Counts: `ae-client --battle2 --camera 10537,13092,28,0.648,0.874 --ticks 1541
    --capture-seconds 6 --gpu-profile`, a 3089x1546 capture (4,775,594 pixels; the capture size
    set by a local patch, not committed), release: `pass/terrain` 8.64M fragment invocations
    with both sides drawn, 7.09M culled (1.81 → 1.48 a pixel). Its 1,264 triangles were
    unchanged; the two captures differ only where particles and units moved between the runs.
    The GPU shared with other work, so no times.
  - From outside the map, a hill the map's edge cuts now shows the ground behind it through the
    cut, where both sides showed its inside faces.
  - Frames: the module's `m16_baseline_*` frames hash the same before and after on this machine
    (the pinned section is for another driver, so the test itself skips here).
- **The water volume pass is skipped above the water.** Its shader writes the scene to
  `water.volume.out` before it returns where the near plane is above the surface, and the post
  chain read that image, so every frame copied the screen (4.78M fragments at 3089x1546, also
  with the water switched off). `Water::volume_shows` now decides per frame on the CPU: the
  volume can shade a pixel only when the near plane's lowest corner is below the water level
  plus the waves' bound (`WAVE_BOUND`, 4 m, with the waves tier) plus 0.25 m, and the water is
  drawn. Otherwise the pass records nothing (the executor skips it) and the exposure meter and
  the tonemap read `scene`. Both declare `scene` and `water.volume.out`, so the scene lives to
  the tonemap and `display` no longer aliases its memory: one more full-screen transient in the
  volume tier (the `skirmish_water_full_volume_present` golden re-recorded). At the 28 m view
  the pass is listed as skipped.
- Tests: `terrain_culls_its_hidden_side` (low over hills from two places and the whole map from
  inside it: the image is the both-sides one, bit for bit here, with fewer terrain fragments:
  54,715 → 48,633, 66,563 → 60,119 and 57,773 → 56,741 at 320x200) and
  `water_volume_skips_its_pass_above_the_water` (0 fragments 10 m above the water, the frame
  equal to the tier without the volume; one fragment a pixel 3 m under it). The rest of
  `ae_render --test skirmish` passes, validation clean.

## The lake's banks ramp from the smooth shoreline (2026-12-06)

Branch `fix/lake-bank` (diagnosed on `fix/stuck-units`). The two groups stranded on the shores in
`ae-client --battle2` (TODO, "Seen in `ae-client --battle2`") stood on lake banks no profile
could cross.

- **Cause.** `stamp_lake` (`ae_nav::terrain`) jitters each shoreline cell's edge
  (`1 + jitter`, ±0.08 of the ellipse) and measured the bank's ramp (`BANK_RAMP`, 50 dm a
  cell) from that jittered edge. The jitter differs from cell to cell, so every bank cell
  carried its own height noise of ±0.04 `r_min` cells × 50 dm: at 2560 cells (the big lake's
  `r_min` is 56) ±112 dm, steps between neighbours up to about 224 dm against the slope limits
  of 135 (scout), 95 (heavy) and 110 dm (hovercraft, amphibious). Where the ramp lies below
  the natural ground the bank was a belt 10–25 cells wide of dry sand impassable for every
  land profile. Crowds pushed units onto it, `nav_cell_of` found no passable cell within its
  3 rings, every order then failed (`mark_unreachable`) and the units never moved. At 768
  cells (`r_min` 16) the noise stays within the limits, so the water tests had not seen it.
- **Fix.** The ramp's distance beyond the shore is measured from the smooth ellipse,
  `(sqrt(d) - 1).max(0) * r_min`; the jitter still picks which cells are water, and a dry
  cell inside the ellipse sits at the ramp's foot.
- **Test.** `ae_nav` `tests/water.rs` `lake_banks_are_passable_at_full_size`: on the water
  map at 2560 cells, every dry cell within 12 cells of the water around both lakes passes the
  nav grid's own slope test (`ProfileGrid` at clearance 0) for every profile but the ship.
  Before the fix 6,415 of 15,859 such cells failed for the scout, 10,528 for the heavy and
  8,534 of 13,782 for the hovercraft and the amphibious unit; after it none. About 1.5 s in
  release, 1.9 s in dev.
- **Not fixed (accepted).** The test leaves out two residues:
  - The jagged rim. The jitter puts water up to about two cells past the ramp's foot, so a
    bank cell beside such water stands up to about 150 dm above its bed, against the 110 dm
    limit of amphibious units (on the bed) and hovercraft (on the surface, 4 m higher). They
    fail the slope test on such cells beside the water: away from the road (two cells or
    more), 351 and 109 cells beside the water around the big lake and the river there, 290
    and 51 of 910 around the eastern lake. Scouts and heavies never enter that water, so it
    does not stop them. Beside the water on the road and next to it, 635 more cells fail
    for both: the causeway's sides stand above the water.
  - The causeway's ends. The road keeps the natural ground's height, above the lowered bank,
    so the road and the cells beside it form wedges at both ends of the causeway: about 170
    impassable cells for scouts and heavies, every one on the road or beside it.
- **Full scale.** `ae-client`'s ignored `battle2_census` (`--battle2`'s match, both bots,
  10,000 a side, 4 workers, release; prints each allyteam's nav agents by mode every 1,500
  ticks). Unreachable agents, allyteam 0 / 1:

  | tick | before | after |
  |---|---|---|
  | 1,500 | 137 / 1,217 | 4 / 8 |
  | 3,000 | 1,046 / 1,743 | 2 / 8 |
  | 6,000 | 1,023 / 1,786 | 3 / 11 |
  | 9,000 | 1,063 / 1,805 | 6 / 9 |

  Agents that moved less than a metre in the 1,500 ticks before tick 6,000 (fighting and
  holding included): 1,036 / 824 before, 5 / 29 after. The diagnosis's prototype of the same
  change, to tick 17,100, gave 1,046 / 1,702 unreachable before and 5 / 11 after; the units
  still stuck were in the causeway-end wedges (about 15). Both runs on a machine shared with
  other work; the counts, not the times, are the result.
- **Re-pin.** `GENERATED_CROSSING_HASH` (`tests/water.rs`, the water map at 768 cells,
  1,000 units): `0x3a31_1bd7_f1a1_2fc9` → `0xcf1a_43c7_b6eb_b6ae`, the same in dev and
  release; 925 units arrive in 1,500 ticks (895 before). Unchanged: `LAKE_CROSSING_HASH` (a
  hand-built lake), the coast's hashes, `ae_nav`'s golden, `reference_sim` and
  `service_vs_reference` tests (pathsim-equal), and the skirmish bot-match golden (the land
  map).
- **The M16 frame gate moves.** `m16_baseline.txt`'s `wet`, `observer` and `off` draw the
  water crossing at 512 cells, whose banks changed. On the branch alone (driver `0x9b154080`,
  620.85.2.0, before the noise re-key): `wet` `9a305789cca21a02` → `74d93627e42874fc`,
  `observer` `8992c5349bbe35dd` → `28976083c8534a2f`, `off` `92b8e30cb2e00363` →
  `26906f477288cc39`, `dry` unchanged. Re-pinned on the merged tree (with the world-anchored
  shadow noise and the terrain's culling): `wet` `afc38ac545aea21b`, `observer`
  `39cde4b10e52c1f9`, `off` `55f7ed15960c2b76`; `dry` stays `2e4d9f59189e7ecf`.
- **Bench baselines that move**: `nav-sim`'s `water` scenario (the water map at 2560 cells) and
  the `ae-client --bench` scenes on the water map. Re-recorded with the rest ("The `--battle2`
  fixes measured" below).

## The `--battle2` fixes measured; baselines re-recorded (2026-12-06)

Master before the fixes (`28a32ff`, with F8) against master with all of them (`a14e464`: the
terrain's culling, the water volume's skip, the world-anchored shadow noise and eased zoom, the
lake banks' ramp, the coloured smoke shadows, the shadow trims). This machine (RTX 3060 Ti,
driver 620.85.2), release, `AE_BENCH_MACHINE=rtx3060ti`, the machine otherwise idle (load under
2, GPU under 10% before each set), before and after run back to back.

- **`ae-client --bench all`**, `gpu_total`, two sets each (21 minutes apart):

  | scene | before | after | change |
  |---|---|---|---|
  | cliffs | 1.131 / 1.140 ms | 0.994 / 0.998 ms | −12.1 / −12.5% (`pass/terrain` −18%) |
  | water-overview | 1.592 / 1.595 ms | 1.497 / 1.503 ms | −6.0 / −5.8% (`water volume` 22.5 → 5.1 µs, `water underwater` 114 → 59 µs) |
  | water-close | 1.462 / 1.467 ms | 1.402 / 1.412 ms | −4.1 / −3.7% |
  | battle | 2.210 / 2.202 ms | 2.147 / 2.146 ms | −2.8 / −2.5% (`shadows` 38 → 5 µs; `particle shadows` 39 → 61 µs, fragments +8%) |
  | live-fox | 2.659 / 2.699 ms | 2.862 / 2.876 ms | +7.6 / +6.5% |

  The other scenes moved −0.2 to −3.7% (`shadows` 37–47 µs → 5 µs wherever the darts drew an
  empty cascade), or stayed within ±2% (close, palette, scar-*, water-under). Two more
  `live-fox` pairs, alternating, gave +5.6% and +3.4%: every pass but `shadows` (−17%) slowed by
  4–12% with the same fragment counts, `terrain lod` (a compute pass no fix touched) included.
  The scene is bound by the CPU (`cpu_frame` 2.7 ms ≈ `gpu_total`) and the GPU ran at 800–900
  MHz during those runs, so the likeliest cause is the clocks falling further with less GPU work;
  not proven (locking the clocks needs root).
- **What F8 costs**: master before F8 (`8e659c1`) against `28a32ff`, `--bench all`: `gpu_total`
  within −2.8% to +1.1% a scene, the build without F8 not the faster. The ~5 µs a pass that empty
  passes show (`lights`, `hill shadows`) is there without F8 too: the timer's floor on this driver.
- **`ae-tool bench nav-sim`**, the water scenario (2560 cells, 10,000 units, 600 ticks): fallback
  slots 55 → 0, flow fields built 214 → 205, field expansions −4.6%, abstract expansions +3.5%
  (the banks' new shape; the state hash changes with them). The land scenario is unchanged.
- **The F8 table** (`--gpu-profile`, captures at the user's window sizes, 240 frames; times per
  draw run higher than the bench's) at the user's two views, `gpu_total` (median of the frames'
  sums):
  - 683 m (`--camera 10507,12901,683,0.793,0.802`, 3809×1539, tick 16,945): 13.23 → 10.33 ms.
    `terrain` 4.15 → 3.59 ms (fragments 6.11M → 5.95M, 0.659 → 0.586 ns each: the underwater
    caustic's skipped lookups), `water underwater` 0.62 → 0.27, `water volume` 0.22 → 0,
    `shadows` 0.79 → 0.40, `units` 2.30 → 1.18 and `units reflect` 0.83 → 0.43. The units'
    share is mostly the battle's: the lake fix changes the sim, and at this tick the after run
    draws 3.38M unit vertices against 9.26M (the groups that stood on the banks fight). After,
    with one switch each: no shadows 7.85 ms, no water 7.86, `--sun-angle 0` 8.98,
    `--unit-lod-pixels 8` 9.56.
  - 28 m (`--camera 10537,13092,28,0.648,0.874`, 3089×1546, tick 1,541, 6 s streamed): 18.56 →
    15.30 ms. `terrain` 7.60 → 4.97 ms (the culling), `units` 2.87 → 2.38, `particles packets`
    1.18 → 0.72, `water volume` 0.12 → 0. After, with one switch each: no shadows 10.37 ms
    (`terrain` 2.54, `units` 1.06: the shadow lookups are about 3.7 ms of the 15), no particles
    9.96, half-resolution particles 14.21, the sorted blend 16.91, no water 14.03.
- **Baselines re-recorded**: `bench/results/baseline/gpu-*.json` (all 23 scenes, `battle-mech`
  new) from the second after set, `nav-sim.json` from the after run. Their `commit` reads
  `a14e464-dirty`: the tree carried an uncommitted override of `--capture`'s size, which
  `--bench` does not use. The GPU records' `pass/*` now run from after the barriers.

### Depth prepass and visibility buffer (branch `feat/depth-prepass`)

- **The one path.** One raster pass, `depth prepass`, draws the terrain and the units (darts and
  models, riding and submerged variants alike) into the depth and the visibility buffer; the
  terrain and the units are not drawn again: compute passes shade each pixel from the buffer
  (below). The water overlay's units (blips and ghosts over the water) are still drawn by a raster
  pass of their own, which tests and writes depth. The branch first kept two other modes
  (`--prepass off`: shading as the surfaces draw, as master; `--prepass depth`: the prepass's
  depth, then the shading drawn again at depth EQUAL); both are removed, with the setting and the
  flag. `prepass.draws=0` (a test's switch) keeps the pass and its clears and leaves out its
  draws.
- **Bit-identical positions.** The terrain's and the units' vertex shaders declare `invariant
  gl_Position`, so every variant places a vertex as the prepass's `PREPASS` variant does (which
  keeps only the position and what the alpha mask and the visibility buffer need). `invariant`
  alone moved 16 to 31 pixels of each m16 frame by at most 4 codes (re-pinned).
- **Alpha-masked models.** The prepass tests the mask (`units_models_prepass.frag`) and discards.
- **Ties.** The prepass draws the units first and the terrain after them with a strict GREATER,
  so where the ground ties a unit's depth (a block's base) the unit keeps the pixel, as when the
  ground is drawn first and the unit over it.
- **Visibility buffer** (`R32G32_UINT`, a transient image; `visibility.glsl`), written from the
  provoking vertex through a flat varying (no geometry shader, so no `gl_PrimitiveID`). 64 bits
  (branch `feat/vis-layout`): x holds the kind (bit 31: 0 terrain, 1 model), a spare bit, the
  normal's first octahedral coordinate (10 bits) and the object (20 bits); y three spare bits,
  the wireframe bit, the normal's second coordinate (10 bits) and the triangle (18 bits). The
  prepass clears it to all ones, the sky; a surface's spare bit in x is 0, so none reads as the
  sky.
  - terrain: the object and the triangle hold the CBT leaf (20 bits, and the rest of its up to
    21 above them); the normal is the ground's (`groundNormalAt`: the ground's slopes, below,
    filtered at the world xz the vertex stage passes, `prepass_terrain.frag`).
  - model: the object is the unit's row in this frame's instance arrays (`feed.rs`;
    `Feed::entities` maps it to the entity); the triangle: the prepass draws the models
    non-indexed over the same indirect commands (`[index count, instances, first index, 0, 0]`
    read as `[vertices, instances, first vertex, first instance]`), each vertex reading its own
    index (`units_models.vert`'s PULL), so the provoking vertex's index / 3 names the triangle
    in `engine.models.indices`. The engine registers that range as storage too and tells the
    module its size (`models.indices`). The draw record is not stored: the engine's
    `engine.models.triangles` gives each triangle its slot in its class's commands (level,
    primitive, side; the same for every class drawn with its model, two u16 a word), and the
    class's commands (`engine.models.commands`, the class from the unit's row) the record. The
    normal is the skinned vertex normal (the PULL vertex stage orients it; no normal map),
    interpolated, and reversed on a back face (a two-sided command's, by its winding). The module
    refuses more than 262,144 model triangles (the game's models hold 94,528 at all levels) and
    more than 2^20 unit rows.
  - the wireframe (the debug key): the prepass draws the terrain's lines last (polygon mode
    line, depth tested with a bias, not written) into the buffer alone, as terrain with the
    wireframe bit (`prepass_wire.frag`); the terrain's shading gives those pixels the line's
    colour.
  - The normal, 10 bits a coordinate, is about 0.2 degrees. On battle2 (tick 1541, 60 m, pitch
    0.9), against the normal the models' shading uses: 98,137 model pixels lie within 0.5
    degrees and 244 between 0.5 and 90 (186 within 2 and 13 where the shading's barycentrics
    fall outside the triangle, in an earlier run), none reversed. The sun mask reads it for
    every receiver (below); nothing else does yet.
  - Back faces: the shading reversed a double-sided material's normal wherever it faced away
    from the camera, its closed pieces' silhouettes included; it now reverses it on a back face,
    by the winding of the triangle's projected corners (the sign of the clip positions'
    determinant), on the two-sided commands only (the slot's low bit), as the prepass does by
    `gl_FrontFacing` and glTF asks. Before, 1,162 model pixels (1.2%) of that view had the
    stored normal reversed against the shading's. The frame moved in 9,986 pixels (636 by more
    than 32 codes, patches the size of a triangle on the mechs' arms and shoulders); the layout
    alone left it bit-identical.
- **The ground's slopes** (`slopes.rs`, `ground_slopes.comp`): per heightmap corner the
  ground's slope along world x and z (metres a metre), a 3x3 Sobel over the corners' heights
  (the edge's corners repeated), in an RG16F image the module keeps. The whole map is baked on
  the first frame and on a fresh state; after a terrain edit the edited corners and one more
  around them. `groundNormalAt` (`terrain_common.glsl`) filters them between corners and
  normalises (-x, 1, -z): the terrain's shading normal before its maps, the visibility
  buffer's, the sun mask's. The image's index rides in the terrain's handle table (slot 13),
  its push block's image slots being taken.
  - It replaces four filtered height samples a cell each way (central differences), which
    filtered corner slopes of that kernel reproduce: a temporary bake with central differences
    left battle2 (60 m, pitch 0.9) within 10 codes of the frame before (5,394 pixels, f16
    storage). Sobel's [1 2 1] weights across soften cliff lips and diagonal edges: the same view
    moved 596,334 pixels, mean 0.96 codes, 6,184 by more than 32 (the lit strip along a cliff's
    top darker); the cliffs at 150 m, pitch 0.12, mean 2.3 codes, 4,341 by more than 32.
  - `ground_slope_edits_match_a_fresh_bake`: towers in view raised, added touching, lowered and
    removed draw the frame of the final map loaded fresh, byte for byte; baking the edited
    corners without the border fails it (9,555 bytes). The camera's target stays off the
    edits: its height is the loaded map's under it.
- **The sun mask's receiver normal** (`sun_mask.comp`): the one the prepass stored, for the
  ground and the units alike; the units' normal from their depth's neighbours is gone. On
  battle2 with a point sun (60 m, pitch 0.9) 26,965 pixels moved, 281 by more than 32 codes,
  thin lines along the units' creases and silhouettes where the depth's neighbours mixed two
  surfaces.
- **Measured against master** (`aa190ed`; 2026-12-07, the machine idle, the benchmark lock held:
  `ae-client --battle2 --ticks 1541 --camera 10537,13092,DIST,0.648,PITCH --gpu-profile
  --capture F`, release, 1280x720, 20,441 rows, the default sun (a 10 degree disc); per view
  master, branch, branch, master back to back, medians in ms, the mean of each side's two
  runs). The branch is the sun mask's work in progress, the darts as models, this layout, the
  winding, the slopes and the sun mask's stored normals together. Mid's first branch run
  drifted (`terrain lod` +17%, `units pose` +20%, passes the branch does not touch): mid's
  branch column is its second run.

  | View | depth prepass | terrain | units | shadows | sun mask (+ blur x, y) | gpu_total |
  |---|---|---|---|---|---|---|
  | near (28 m, pitch 0.874) | 0.089 → 0.089 | 0.569 → 0.309 | 0.292 → 0.109 | 0.252 → 0.164 | 0.239 + 0.270 + 0.228 | 4.28 → 4.48 (+4.8%) |
  | mid (400 m, 0.8) | 0.228 → 0.240 | 0.579 → 0.413 | 0.104 → 0.052 | 0.366 → 0.303 | 0.195 + 0.223 + 0.166 | 4.64 → 4.98 (+7.3%) |
  | far (2,000 m, 0.9) | 1.011 → 1.026 | 0.437 → 0.338 | 0.103 → 0.063 | 0.686 → 0.707 | 0.130 + 0.071 + 0.067 | 6.70 → 6.75 (+0.9%) |

  - The prepass's normals (the skinned vertex normal, the slopes' read) cost 0.012 ms mid and
    0.015 ms far (1.5%, inside master's own spread there, 0.974–1.048).
  - The terrain's and the units' shading drop 0.10–0.44 ms together: they read the sun mask
    instead of the soft lookup. The mask and its blur cost 0.74 ms near, 0.58 mid and 0.27 far,
    the blur two thirds of it near.
  - `ground slopes` records nothing in these frames (it bakes on the first frame and on edits).
  - The blur's cost, by variant (the same runs' conditions; per view each variant twice,
    in mirrored order around the others; ms of `sun mask blur x` + `y`; runs where an
    untouched pass, `terrain lod`, moved more than 2% left out):

    | Variant | near | mid | pixels > 8 codes off, near / mid |
    |---|---|---|---|
    | as built | 0.497 | 0.386 | |
    | A: no hidden-ground lookup (a tap off the plane is left out) | 0.266 | 0.170 | 2,146 / 2,188 |
    | B: 4 taps a side, not 8 | 0.400 | 0.350 | 250 near |
    | A and B | 0.237 | 0.167 | |
    | D: one hidden-ground lookup a side, its nearest, standing for the side's others | 0.427 | 0.334 | 837 / 2 |

    The hidden ground's full shadow lookups (`hardAt`) are about half the blur: one a side
    (D) still pays most of it, so the first lookup in a group of lanes, not their number,
    sets the cost. A's changes lie in slivers of ground along the units' silhouettes.
  - A is the blur now (`sun_mask_blur.comp`). Against master again (the same conditions and
    order; a branch run whose untouched `terrain lod` moved 8–11% left out: near's first, mid's
    second): gpu_total near 4.27 → 4.24 (−0.6%, was +4.8%), mid 4.64 → 4.76 (+2.5%, was
    +7.3%); the blur 0.266 ms near, 0.171 mid, 0.116 far. Far stays within the runs' noise:
    master's own two runs there differ by 0.20 ms (6.87, 7.07), the branch's 6.56 and 7.10.
    `units_cast_shadows`' penumbra under the disc: 89 points against a point sun's 61 (92 before
    A, 114 with master's per-pixel lookup); the test asks for 4/3 of the point sun's and 20 more.
  - Where the rest goes (the same conditions; each variant twice, in mirrored order; ms near /
    mid): the mask pass 0.239 / 0.191, of which the blocker search 0.10 / 0.07 (without it
    0.138 / 0.125: the tiles, the hard lookup, the particles' tint, the reads and writes) and
    the blend into the next cascade 0.005 / 0.00; the blur 0.265 / 0.168, of which 0.064 / 0.063
    is its floor (every pixel read, none filtered), the rest the penumbra pixels' taps. Skipping
    the tiles without a penumbra would save at most part of the floor.
- **The shading from it** (`visibility.rs`, all compute):
  - `visibility clear`: the scene and the glow (the sky keeps the clear colour).
  - `visibility count`, `visibility spans`, `visibility scatter`: the pixels grouped by kind, one
    pass of a counting sort over the kind (the radix sorter's histogram and scatter with three
    bins: the sky, the terrain, the models). A workgroup takes a 32x32 block in Morton order and counts its kinds in shared
    memory; the totals give each kind's run and its indirect dispatch, and in the scatter a
    block takes its run in each kind with one atomic add on the kind's cursor. A kind's pixels
    lie block by block (the blocks in no fixed order; every pixel is shaded once wherever it
    lies), Morton order within. The radix sorter's own scatter could not be reused: each of its
    lanes sums every workgroup's histogram, about 5.6 billion reads a frame at 3089x1546.
  - `terrain`: one invocation per terrain pixel (`terrain.frag`'s RESOLVE, compiled as compute
    through `#pragma shader_stage(compute)`). The position comes from the prepass's depth, the
    leaf's depth from the buffer, and the texture gradients from the neighbouring pixels' rays
    met with the ground's plane (no dFdx in compute).
  - `units`: the models' pixels (the darts are gone: a class without a model draws the
    engine's placeholder, `docs/models.md`): the triangle's three corners skinned and placed as
    the vertex shader does, the position from the pixel's perspective-correct barycentrics
    (`visibility_resolve.glsl`), every attribute interpolated by them, the textures sampled with
    their gradients.
  - The light clusters' slice takes the surface's depth (a compute invocation has no
    gl_FragCoord).
- **Verified.**
  - Before the other modes were removed, `units_draw_models` found off and depth giving the same
    pixels and the visibility mode within 2 codes of off, and `terrain_culls_its_hidden_side`
    found 275 to 497 scattered terrain pixels a few codes off (3 at most) over three hill views,
    where the position's rounding differs. The m16 frames are pinned for the visibility path;
    off and depth matched the hashes before it bit for bit, and removing them changed no frame.
  - `units_draw_models` reads the buffer back: the ground, the two blocks' rows and records, the masked
    block's hole, the Fox, the dart. With `prepass.draws=0` (a test's switch: the pass and its
    clears stay, its draws are left out) over 90% of the pixels change, so the shading reads the
    prepass.
  - `terrain_culls_its_hidden_side`: culled against both sides, the same image, fewer fragments
    in the prepass.
  - `terrain_wireframe_draws_over_the_shading`: the lines change 28,281 of 64,000 pixels.
- **Measured** (at `a94bfe8`, 2026-12-07, one capture per cell, the same runs as below:
  `ae-client --battle2 --ticks 1541 --capture F --gpu-profile --prepass M`, the flag the branch
  had then, release, 1280x720,
  20,441 rows, the camera at `10537,13092,DIST,0.648,PITCH`; the machine otherwise idle). Medians
  in ms of `depth prepass + terrain + units`, and for `visibility` also its four classification
  passes (`visibility clear`, `count`, `spans`, `scatter`); `gpu_total` is the sum of every
  pass's median:

  | View | off | depth | visibility | gpu_total off / depth / visibility |
  |---|---|---|---|---|
  | near (28 m) | 1.60 | 1.21 | 0.96 | 4.75 / 4.39 / 3.92 |
  | mid (400 m) | 1.59 | 1.52 | 0.93 | 5.19 / 5.10 / 4.33 |
  | far (2,000 m) | 1.67 | 2.36 | 1.74 | 6.73 / 7.44 / 6.98 |

  - The classification costs 0.11 ms in all three views (clear 0.033, count 0.03, spans 0.01,
    scatter 0.034); the clear also clears the scene and the glow, which the raster modes do in
    their passes' load.
  - The terrain's shading in compute takes 0.46–0.52 ms where the depth mode's EQUAL raster
    took 0.76–0.94 ms for the same 708k–876k pixels.
  - The units' shading drops most where they are small: far 0.11 ms against 0.88 ms in the
    depth mode, which skins the 10.6M vertices a second time to shade 46k pixels.
  - Far, the prepass costs 1.07 ms against the depth mode's 0.71 ms: its models are drawn
    non-indexed (the pulled corners name the triangle, `units_models.vert`'s `PULL`), so the
    vertex shader runs per corner, 10.66M invocations against the indexed draw's 5.88M.
    That leaves the visibility mode 0.07 ms above `off` far, and 0.64–0.66 ms below it near and
    mid.
  - Against master (`7f37449`), each view's two runs back to back, the passes the branch does not
  touch (shadows, particles, lights, water blur, terrain and water lod, units pose) within 4% of
  each other between the two runs; the table's runs were not paired and drifted: master's near
  frame ran 11% faster than the branch's `off` in every pass alike, so the GPU's clock moved, not
  the work.

    | View | master | branch (visibility) | gpu_total master → branch |
    |---|---|---|---|
    | near (28 m) | 1.554 | 1.059 (−32%) | 4.66 → 4.25 (−9%) |
    | mid (400 m) | 1.510 | 1.022 (−32%) | 5.01 → 4.60 (−8%) |
    | far (2,000 m) | 1.699 | 1.708 (+0.5%) | 6.98 → 6.85 (−2%, within the drift) |
- **Measured before the visibility mode shaded from the buffer** (at `cd6109d`, when
  `visibility` was the depth mode plus the buffer's writes; 2026-12-06, one capture per cell: `ae-client --battle2 --ticks 1541 --capture F
  --gpu-profile --prepass M`, release, 1280x720, 20,441 rows, the camera at
  `10537,13092,DIST,0.648,PITCH`; the desktop's apps on the GPU, so gpu_total moves by a few
  tenths of a ms between runs). Medians in ms of `depth prepass + terrain + units`:

  | View | off | depth | visibility | terrain fragments off → on |
  |---|---|---|---|---|
  | near (28 m) | 1.61 | 1.18 | 1.14 | 922k → 708k (units 317k → 213k) |
  | mid (400 m) | 1.52 | 1.46 | 1.34 | 925k → 856k (units 97k → 66k) |
  | far (2,000 m) | 1.72 | 2.22 | 2.22 | 923k → 876k (units 58k → 46k) |

  Near, the prepass saves 0.4–0.5 ms (27–29%); far, it costs 0.5 ms: the prepass skins the
  units' 10.8M vertices (3.6M triangles) a second time for 58k fragments. The visibility
  buffer's writes cost about 6 µs at this size.

## Client module hot reload keeps the scene (2026-12-07)

A hot reload of the client module (`ae-client`'s watcher: "client module `skirmish`: N bytes,
reloading") left the scene black while the HUD kept running. `SceneApp::declare` loads a new
instance of the module and destroys the old one, and two things went wrong:

- **Resource identities.** The executor keeps each external's last layout by identity, and every
  `ModuleScene` numbered its host resources (state images, uploads) from the same base
  (`0xAE5 << 40`). The new instance's images took the old ones' layouts and skipped their first
  transition from `UNDEFINED` (the validation layer: `exposure` and `ground slopes` expected in
  `SHADER_READ_ONLY_OPTIMAL`, found in `GENERAL`). The identities now come from one counter for
  every module load (`scene/mod.rs`, `NEXT_IDENTITY`).
- **Graph indices.** The executor gives the graph's indices to the scene (`on_rebake`) only when it
  rebakes, and the same graph does not rebake: the new instance read every graph resource through
  `NO_INDEX`. With the identities fixed this lost the device. The new instance now takes the old
  one's indices (`ModuleScene::take_graph_indices`); a changed graph rebakes and replaces them.

`a_module_reload_draws_the_same_scene` (`ae_render --test skirmish`, GPU) renders 8 frames, reloads
the module and renders 8 more: before the fix all 64,000 pixels of the second frame were black,
after it the two frames are byte-identical, with no validation messages. The units need nothing:
each stream clears the render world's frame and writes every row (`Writer::begin`), so the new
instance's world fills at the next tick. Checked offscreen only, with the same bytes and no units;
not yet checked in a live client.

## Device loss names the passes in flight (2026-12-07)

A windowed release `ae-client` built from `fb9f0ff` (the sun mask and the visibility layout) lost
the device about two minutes in: "waiting for a frame fence: Vulkan device lost". The kernel log
gave the cause, an MMU fault rather than a hang: `NVRM: Xid 31 … MMU Fault: ENGINE GRAPHICS GPC0
GPCCLIENT_GCC … FAULT_PDE ACCESS_TYPE_VIRT_READ`. GCC fetches descriptors and constants, so a
shader most likely indexed a bindless array with a wild value (a garbage material or texture
slot). Six scene GPU tests of the new passes (unit and soft shadows, models, culled model
shadows, the submerged dart, ground slopes) under `AE_VK_GPU_AV=1 AE_VK_SYNC_VALIDATION=0`
reported no out-of-range access: the fault needs more than test scale, and it has not been
reproduced.

- **Checkpoints.** `VK_NV_device_diagnostic_checkpoints` is enabled whenever the device lists it
  and its queue family reports stages to watch (`device.rs`). The executor sets one at each
  recorded pass's start, after its label (`record_pass`); the marker packs the frame (above bit
  16) and the pass's place in baked order plus one. On a device loss the render thread prints,
  before the device goes, what the queue's checkpoints name (`Executor::checkpoint_report`):
  `[render] device lost; checkpoints: TOP_OF_PIPE: frame N, pass i "name"; BOTTOM_OF_PIPE: …`.
  Top of pipe is the last pass that started, bottom of pipe the first whose predecessors all
  finished; the passes from the second to the first were in flight.
- **Any error path.** `device::fatal` keeps the `vk::Result` in the error chain, so
  `device::is_device_lost` finds a loss reported by the fence wait, the submit, acquire,
  present, or any `?` on a Vulkan call.
- **Checked:** two unit tests (the marker's round trip; loss found through `fatal` and `?`), three
  engine GPU tests (`parallel_recording_matches_serial` among them: checkpoints in pass command
  buffers recorded on worker threads) and two scene GPU tests, zero validation messages. A
  capture run (`--units 0`) recorded 1,624 `vkCmdSetCheckpointNV` calls (API dump layer).
  The report itself has not run: nothing here loses the device on purpose.
- **Cost.** `ae-client --bench all`, master (`15e5cfd`) against master with checkpoints, this
  machine (RTX 3060 Ti, driver 620.85.02), release, `AE_BENCH_MACHINE=rtx3060ti`, the machine
  otherwise idle; four runs alternating (before, after, before, after), each binary's two runs
  averaged. Median change over the 23 scenes:

  | metric | change | run-to-run noise (median per scene) |
  |---|---|---|
  | `gpu_total` | +0.17% | 0.25–0.29% |
  | `cpu_record` | +1.2% (about 1 µs on 60–160 µs) | 1.1–1.5% |
  | `cpu_frame` | +1.0% | 1.0–1.6% |

  `cpu_record` rose in 17 of 23 scenes: about 40 checkpoints a frame for about 1 µs, some 25 ns
  each. `live-fox` (the scene that runs the sim) recorded in 162.7 / 164.0 µs before and
  174.5 / 181.2 µs after, about +14 µs (+9%); its `cpu_frame` (2.75 ms) moved +0.8%, within
  noise. Why it costs more there is not known. `bench-diff` flagged 9 `scar-*` passes in the
  first pair; the two "before" runs flag the same 9 by the same amounts (the first run of the
  session is faster), and the second pair flags none.

## Parallel sections and thread pools measured (2026-12-07)

The question: `ae_ecs` picks a loop's split and width by timing (`Schedule::Bandit`, discounted
UCB per call site), so should the engine's other parallel work, nav's in particular, do the
same? The engine does not use that bandit: the sim crew runs module systems on fixed row ranges,
and nav, sensors and the loaders split work by fixed rules.

**The pools.** Five sets of threads run the engine's parallel work, none sharing a budget:

| threads | size | what runs on them |
|---|---|---|
| the sim crew (`sim-worker-N`, `ae_sim::crew`) | `--workers` - 1 helpers, spinning 20,000 times before they sleep | module systems' row-range jobs; stream systems on one worker |
| nav's rayon pool (`sim-par-N`, `ae_nav::par::Par`) | `worker_count` (the sim's workers) | avoidance, collision, steering passes, sorts |
| rayon's global pool | one per core (24 here) | sensor stamping (one piece per allyteam), `ae_spatial`'s batches (no runtime caller), the water's detail maps at load |
| nav's job pool (`nav-worker-N`, `ComputePool`) | 2 | flow-field builds and hierarchy repairs |
| scoped threads per call | as asked, or one per core | hierarchy builds and repairs (`par_map`), the terrain's heightmap and tileset at load |

The frame graph's recording pool (`--record-threads`, default 1) is a sixth when set.

**Spatial queries.** `host(spatial)` rebuilds a uniform grid over every `Position` and `Body`
each tick (0.13-0.14 ms a tick at 10,000 units) for `ae_sdk::spatial_radius`, one query at a
time on the calling crew worker (`Grid::radius_one`). Skirmish schedules it but no system
queries it: its enemy search (`nearest_enemy`) keeps its own grid in the module. Nav's avoidance
has its own grid too.

**The instrumentation** (`28103f2`). `ae_profile::par` records parallel sections per call site
(source location): calls, items, wall time, the busy time of their pieces (so threads busy on
average), the threads that ran pieces, by log2 of the items, and the most pieces running at once
in every pool when one of the site's started. Off until enabled (one relaxed load a section),
always compiled. It also samples every thread of the process from `/proc/self/task` (Linux): CPU
time, time runnable but waiting for a CPU (`schedstat`), involuntary switches, grouped by thread
name. Sites: nav's `Par` methods, `par_map`, each nav job, `sensors.stamp`, `ae_spatial`'s
batches, and the crew's batches (each worker times its own run; with `overlap_hosts` the row is
`sim.crew+hosts` and the host systems count as the caller's piece; named per layer and stream
system since `799f8a5`, below). `ae-headless --par-stats`
prints the tables per worker count over the ticks after the world's build; `AE_PAR_STATS=FROM-TO`
makes `ae-client` print them at sim tick TO. Sections nest (a repair job holds `par_map`,
`sim.crew+hosts` holds nav), so their totals do not add up. Unnamed threads take their
spawner's name (the global pool's show under the process's), and threads that exit (the scoped
ones) lose their CPU time.

**Idle armies.** `ae-headless`, Skirmish 5,000 foxes a side on the 2 km map (the README's
command), no orders, 600 ticks, `--teams 2 --observers 1`, release, this machine (24 threads)
otherwise idle, one run: 4 workers 3.00 ms median tick, 8 workers 2.92 ms. The process used 2.58
cores at 4 and 3.99 at 8, mostly the crew spinning (`sim-worker` 1.03 → 2.03 cores). 9 of the
tick's 13 crew batches had one job.

**The fight.** `AE_PAR_STATS=1650-2050 ae-client --battle --seconds 100` (10,000 foxes a side,
about 18,000 alive, window open on the RTX 3060 Ti, release, the machine otherwise idle), one
run at 8 workers then one at 4 (the first run of a session tends to be faster):

| | 4 workers | 8 workers |
|---|---|---|
| tick mean / median | 27.4 / 26.0 ms | 22.0 / 20.8 ms |
| ticks late (of 400) | 128 | 48 |
| stream mean | 2.9 ms | 3.0 ms |
| cores used (process) | 2.95 | 3.63 |
| time waiting for a CPU | 0.7% | 0.8% |

Per tick at 8 workers (4 in brackets):

- Avoidance's ranges (`avoidance.rs:251`) 2.69 ms (4.73), 7.2 threads busy of 8 (3.7 of 4);
  `service.rs:3162` 1.50 ms (2.58), 7.1; the collision passes 0.13-0.18 ms each at about 6. Nav's
  sections together 7.2 ms (11.4).
- `service.rs:3051` (`map`) has about 6 items a call at about 1.2 ms each; half its calls have
  one. The `join` at `avoidance.rs:226` has two pieces (0.44 ms).
- The crew's batches 19.5 ms in all; those with one job 14.3 ms, 8 a tick, and they hold the nav
  host system (nav was about 13 ms of the fight's tick on 2026-12-04). Batches of 16 or more jobs
  keep 6.0-6.6 threads busy of 8 (3.7 of 4).
- `sensors.stamp` 0.81 ms at 1.8 threads busy, on the 24-thread global pool. Stream systems
  (one worker, by design) 1.77 ms of the 2.9 ms stream.
- 19 flow-field builds a tick at 0.40 ms each on the 2 job workers; 7 hierarchy repairs in the
  window at about 16 ms each, each starting scoped threads about 15 times.
- Up to 33 pieces ran at once over every pool; no thread group waited more than 1% of its time
  for a CPU.

**Per layer** (`799f8a5`: the crew's rows named by layer and stream system). The same fight and
window, one run at 8 workers then one at 4: tick mean 21.7 ms (27.5), 45 (133) of 400 ticks late.
Per tick:

| layer or stream system | jobs | 8 workers | threads busy | 4 workers | threads busy |
|---|---|---|---|---|---|
| layer 4: `nav` (host) and `census` | 1 | 12.11 ms | 1 + nav's pool | 15.82 ms | 1 + nav's pool |
| of which nav's parallel sections | | 7.18 ms | | 11.40 ms | |
| of which on one thread (nav between its sections, `census`) | | 4.93 ms | | 4.42 ms | |
| layer 7: `orders acquire` | 36 | 2.46 ms | 6.6 | 3.89 ms | 3.7 |
| layer 6: `sort_seen` | 1 | 1.37 ms | 1 | 1.32 ms | 1 |
| layer 5: `spatial scan face craters judge` | 21 | 0.88 ms | 6.1 | 1.28 ms | 3.8 |
| layer 8: `scripts` | 19 | 0.87 ms | 6.3 | 1.15 ms | 3.7 |
| layer 9: `animate` | 19 | 0.71 ms | 6.4 | 0.91 ms | 3.7 |
| layers 10-13: `fire`, `armor`, `apply`, `react` | 1 each | 0.81 ms | 1 | 0.81 ms | 1 |
| stream: `view_rows`, `view_bones` | 1 each | 0.89 + 0.85 ms | 1 | 0.91 + 0.87 ms | 1 |

Read: nav's large sections scale close to linearly to 8, so a width tuner would choose all the
threads on this machine; where a section keeps few busy, its pieces are few, not its threads too
many. What does not scale is the work on one thread: about 4.9 ms of layer 4 (nav between its
sections, and `census`), `sort_seen`'s 1.4 ms and layers 10-13's 0.8 ms, about 7 ms of the 21.7 ms
tick, plus 1.7 ms of the stream. The layers with many jobs keep 6.1-6.6 threads busy of 8. The
pools do not crowd each other on 24 threads; on fewer cores, 8 crew and 8 nav threads would.

**Nav's phases, and 12 workers** (`8c64399`: each host system's run and each nav
`advance_tick` phase recorded as a span, wall time only). The same fight and window, four runs
alternating 8, 12, 8, 12 workers; the two runs of a count agree within 0.1 ms on every figure
below, which are their means. `census` takes 0.006 ms: layer 4 is nav. Per tick, a phase's
time split into its parallel sections (`Par`; the two avoidance sorts run inside the `join`) and
the rest, on one thread:

| nav, per tick | 8 workers | of it in sections | 12 workers | of it in sections |
|---|---|---|---|---|
| `jobs` (apply results, the job barrier) | 0.57 ms | 0 | 0.56 ms | 0 |
| `commands` | 0.44 | 0.06 | 0.44 | 0.07 |
| `contexts` | 1.58 | 0.80 | 1.56 | 0.75 |
| `steer` | 2.17 | 1.55 | 1.87 | 1.22 |
| `avoidance` | 3.49 | 3.15 | 2.72 | 2.37 |
| `physics` | 1.06 | 0.73 | 1.03 | 0.66 |
| `progress` | 0.48 | 0.10 | 0.50 | 0.10 |
| `statuses` | 0.83 | 0.06 | 0.90 | 0.06 |
| `submit` | 0.08 | 0 | 0.08 | 0 |
| the plugin outside the step (gather, reconcile, columns, scatter) | 1.31 | 0 | 1.35 | 0 |
| `host: nav` | 12.03 | 6.46 | 11.02 | 5.22 |

Nav runs 5.6 ms of the fight's tick on one thread at 8 workers and 5.8 at 12. The largest parts:
the plugin outside the step (1.3 ms; it was 0.13 ms on the crossing map's 10,000 units, § M2
progress), `statuses` and `contexts` outside their sections (0.8 ms each), `steer`'s
(0.6 ms) and `jobs` (0.6 ms). `contexts`' section (`service.rs:3051`, `map` over about 6 items)
keeps 3.7 threads busy at 8 and 4.2 at 12.

| | 8 workers | 12 workers |
|---|---|---|
| tick mean / median | 21.7 / 20.6 ms | 20.4 / 19.3 ms |
| ticks late (of 400) | 43, 44 | 32, 36 |
| nav | 12.03 ms | 11.02 ms |
| layer 7 (`orders acquire`) | 2.47 ms, 6.6 threads busy | 1.95 ms, 9.0 |
| avoidance's ranges | 2.71 ms, 7.2 threads busy | 1.96 ms, 10.4 |
| cores used (process) | 3.57 | 4.12 |
| time waiting for a CPU | 0.7% | 0.8-1.4% |

12 workers save 1.3 ms of the tick (6%) for 15% more CPU; the gain is avoidance, `steer`'s
section and layer 7. The work on one thread (nav's 5.6-5.8 ms, `sort_seen`'s 1.4, layers 10-13's
0.8) does not shrink and is now about 40% of the tick. The client's default is half the cores up
to 8 (`default_workers`).

**The nav plugin outside the step** (`7aba71b`: the plugin's steps timed as sections). The fight
at 1x, 8 workers, ticks 1,650 to 2,050 (tick mean 22.0 ms, 17,644 units in nav), one run. Per
tick: `host: nav` 12.07 ms, of which the step (`NavService::step`) 10.89 ms, its phases 10.73
ms. The 1.17 ms outside the step:

| step | per tick | what it does |
|---|---|---|
| gather | 0.48 ms | a `Row` (entity and four column pointers, 40 bytes) per unit from every chunk, then sorted by entity |
| reconcile | 0.34 ms | the merge, `remove_units` (0.24 ms for about 5 units a tick), the unit list rebuilt and sorted (0.08 ms) |
| columns in | 0.13 ms | positions, velocities and radii copied in service order through the rows |
| scatter | 0.12 ms | the step's results and modes written back through the rows |
| orders | 0.10 ms | `MoveOrder` and `OrderPoint` events into group commands |

On the crossing map (§ M2 progress) the same work was 0.13 ms: one table and no deaths or
spawns, so the rows came already in entity order and the reconcile was skipped. In the fight
units die and factories add them every tick, across several tables. `remove_units` keeps the
service's order: a `BTreeSet` of the gone ids, `units.retain` over every `Unit` (about 40 fields),
then `index_of` rewritten for every unit, whatever the number removed.

**`--battle2` at full speed** (`ae-client --battle2 --sim-speed max`, 10,000 a side, both bots,
8 workers, window open, release, the machine otherwise idle; `AE_PAR_STATS=0-9000,1500`), one
run. Per window of 1,500 ticks:

| ticks | units streamed | ticks/s (x real time) | tick mean | nav | nav's `contexts` / `statuses` / `jobs` | nav outside the step | field builds (job workers) |
|---|---|---|---|---|---|---|---|
| 0-1,500 | 20,432 | 59.9 (2.00x) | 14.7 ms | 9.15 ms | 0.24 / 0.16 / 0.05 | 0.50 | 0.39 ms |
| 1,500-3,000 | 19,785 | 48.9 (1.63x) | 18.1 | 11.52 | 0.75 / 0.39 / 0.23 | 0.97 | 1.16 |
| 3,000-4,500 | 18,583 | 50.6 (1.69x) | 17.4 | 10.96 | 0.90 / 0.49 / 0.26 | 0.97 | 1.31 |
| 4,500-6,000 | 18,170 | 50.8 (1.69x) | 17.4 | 10.84 | 1.08 / 0.65 / 0.35 | 0.98 | 1.80 |
| 6,000-7,500 | 15,766 | 51.4 (1.71x) | 17.2 | 10.80 | 1.33 / 0.93 / 0.49 | 0.94 | 2.24 |
| 7,500-9,000 | 13,153 | 54.0 (1.80x) | 16.5 | 10.34 | 1.51 / 1.16 / 0.59 | 0.81 | 2.30 |

The run went on to tick 38,705 in its 420 s, ending with 4,803 units at 5.5 ms a tick. Nav is
60-65% of the tick throughout; `sort_seen` holds 1.2-1.5 ms (one job). Avoidance and `steer`
fall with the units (3.96 → 2.53, 2.30 → 1.74 ms), but `contexts`, `statuses` and `jobs` grow
6x, 7x and 12x while the units fall by a third, and the field builds 6x. `statuses` walks every
kept command each tick (`update_command_statuses`: the units' tallies, then each command in
`command_order`), so it follows the live commands, not the units; the commands were not
counted. The process used 4.6-4.8 cores, nav's pool 2.1-3.0 of them; no thread group waited
more than 1.2% for a CPU.

**What grows: many small commands** (2026-12-08; `6bbe1ca`: counts as `ae_profile::par::gauge`,
the growing phases split into steps). The same `--battle2` run again, counts per tick (mean over
the window):

| | ticks 0-1,500 | ticks 7,500-9,000 |
|---|---|---|
| units in nav | 19,989 | 12,148 |
| live commands (= kept: the history holds only commands a unit still carries) | 17 | 915 |
| cohorts (all with a unit on its way) | 22 | 1,097 |
| cohort slots | 109 | 3,500 |
| cached contexts / cached fields | 36 / 561 | 118 / 1,556 (2,048 at most: the cap) |
| contexts missing a tick | 0.3 | 5.0 |

Nothing leaks: the fight splits into about 1,000 live orders of about 12 units each, and several
serial steps cost per command or per cohort, some per cohort for each field or context that
arrives. In a recorded 10,000-a-side bot battle (`--script bot --record`, the `--battle`
parameter, 2,400 ticks; README) 2.4 of the 3.2 contexts missing a tick were for a new hierarchy
version: a terrain repair (a crater) drops every cached context, and the stages rebuild them,
24 a tick.

**Fixes** (`346a166`, `94d31bf`, `a22c153`; digests unchanged: the recorded battle replays with
all 80 checkpoints equal at 1, 4 and 8 workers, and recorded again with the new game module its
bundles and checkpoints are byte-equal). On the recorded battle at 8 workers, one run each:

| step | before | after | change |
|---|---|---|---|
| hierarchy install (24 in the run) | 15.6 ms | 4.2 ms | the slot check walked every unit once per cohort; now one pass, the cohorts' goals computed once; crowd extras on the pool, without cloning the old ones |
| crowd update (every 50 ticks) | 2.3 ms | 1.5 ms | the crowd map's edge extras on nav's pool |
| `progress` | 0.32 ms/tick | 0.23 | the cohort goal looked up only for units arriving |
| route lines | 0.25 ms/call | 0.13 | the first-unit pass only for the commands being redrawn |
| fields handed to slots | 0.07 ms/tick | 0.03 | one pass over the slots per batch of arrivals, not one per field |
| `sort_seen` (Skirmish) | 1.30 ms | 1.03 | an LSD radix sort, the same order; the rest is 18,000 `emit` calls |
| nav plugin gather | 0.27 ms | 0.25 | a stable sort (merges the tables' runs); a radix sort gained 0.02 more and was dropped |

The statuses' and contexts' tallies became sorted vectors instead of merged BTree maps; it saved
little (0.15 → 0.14 ms): each of those steps is now mostly one parallel pass over the 18,800
`Unit`s (60-90 µs). Sensor stamping (`ae_sensors::Coverage::stamp`) stamps each allyteam's
distinct discs once (units in one sensor cell with one radius share one), on nav's pool
(`Par::shared`; the run's thread table shows one `sim-par` group of 8): 0.90 → 0.22 ms a stream
in `--battle2`'s first 1,500 ticks. Its `stamped` count (the bench's `stamped_cells` counter) now
counts distinct discs' cells, so it falls; `bench-diff` flags only a counter that rises. Splitting it into
bands of grid rows was tried first and dropped: the armies sit in one or two bands.

`--battle2` at full speed after the fixes (same conditions as above, one run each, the same
units per window, so the same match):

| ticks | ticks/s before → after | tick mean | stream mean |
|---|---|---|---|
| 0-1,500 | 59.7 → 63.3 (2.11x) | 14.7 → 14.3 ms | 2.05 → 1.52 ms |
| 1,500-3,000 | 48.6 → 51.7 (1.72x) | 18.2 → 17.5 | 2.36 → 1.81 |
| 3,000-4,500 | 50.4 → 53.4 (1.78x) | 17.4 → 16.8 | 2.40 → 1.89 |
| 4,500-6,000 | 50.7 → 53.8 (1.79x) | 17.4 → 16.7 | 2.36 → 1.92 |
| 6,000-7,500 | 51.2 → 54.6 (1.82x) | 17.2 → 16.4 | 2.30 → 1.93 |
| 7,500-9,000 | 53.3 → 57.8 (1.93x) | 16.6 → 15.5 | 2.11 → 1.79 |

In the last window, per tick: `contexts` 1.53 → 1.28 ms, `statuses` 1.18 → 1.01, `jobs` 0.62 →
0.30, `progress` 0.51 → 0.31, `commands` 0.41 → 0.32, `sort_seen` 1.17 → 0.99, sensors 0.62 →
0.17.

**Swap-remove** (`1c8977e`, a change of results on purpose). `NavService::remove_units` gives
each removed unit's place to the last unit, highest place first (a fixed order), instead of
`retain` moving every later `Unit`; the nav plugin updates its entity-to-place list in place
instead of rebuilding and sorting it. The service's order changes when units leave, so every
match with deaths gets new digests: the golden bot match keeps its winner and end (allyteam 1
at tick 20,402), its digest re-pinned to `0x8c24_a6e7_38e2_4437_346a_bf82_2505_c6df`, the
same at 1 and 2 workers; a new recording of the 10,000-a-side bot battle replays equal at 1, 4
and 8 workers; the churn test (`service_vs_reference.rs`) mirrors the swap in its columns. In
that battle at 8 workers, ticks with arrivals or deaths: `remove_units` 0.20 → 0.03 ms, the
whole reconcile 0.31 → 0.05 ms.

## MSAA on the visibility buffer (2026-12-08)

`ae-client --msaa N` (1, 2, 4 or 8; default 1, no MSAA) reaches the module as the option
`msaa=N` (`settings::msaa`). With N above 1:

- **Prepass at N samples.** The depth prepass draws into `depth.ms` and `visibility.ms`
  (transient, N samples). The module table's pipeline record carries the sample count in word
  61 (`PIPELINE_SAMPLES_WORD`; 0 or 1 is one sample, so older tables still load); the prepass's
  pipelines and the wireframe take N, the others 1.
- **Copy.** A fullscreen raster pass, `visibility msaa copy`, writes sample 0 of each into the
  single-sampled depth and visibility buffer, so the passes after it (water, overlay, particles,
  shadows) are unchanged.
- **Shading per distinct surface.** The classify passes (`_ms` variants) read the multisampled
  buffer and add one entry for each distinct texel among a pixel's samples (the first sample
  holding it); an entry packs x, y (14 bits each) and the sample (4 bits), so width and height
  stay at most 16,384. The terrain's and the units' resolves (`_ms` variants) shade at that
  sample's position; sample 0 goes to the scene and the glow as before, the others to
  `visibility.samples` (half floats, `(N - 1) * width * height * 16` bytes).
- **Resolve.** `visibility msaa resolve` (compute) gives each sample the shade of the first
  sample with the same texel (sample 0: the scene and glow as shaded; sky: the clear colour)
  and writes the average.

Checked on the water map, `--units 200 --ticks 60 --capture` with `AE_VK_VALIDATION=1`: at 1x
and 4x the layer reports nothing; the 4x frame smooths the terrain's edge against the sky; the
12 earlier goldens are unchanged, and `skirmish_water_full_volume_msaa4_present` pins the 4x
plan. In that capture's GPU profile (not a benchmark) at 4x: the copy 0.114 ms, the resolve
0.136 ms, the terrain's shading 0.624 ms. Not yet timed against 1x.

## A second game parameter; crater scale (2026-12-08)

- `RunDesc::param2` (`ae_abi`; the descriptor grew from 56 to 64 bytes before the column table) is
  a second game parameter next to `param`, the game's own. Guests read it with `Run::param2()`
  (and `Unit::param2()` in scripts); host plugins get it in `HostInit::param2`.
  `Runtime::world_with([param, param2], workers)` builds a world with both; `world_for(param,
  workers)` is it with 0.
- The replay and lockstep header (`ae_replay::Header::param2`) carries it after the checkpoint
  interval; a replay header recorded before has none and reads as 0, and `Header::check` names a
  difference (`second game parameter 0x2a in the replay, 0x3 here`). Unit tests: round trip, an
  old header, the mismatch message; the net `Hello` round trip.
- `ae-headless --param2 N` sets it (records, replays, lockstep clients and plain runs);
  `ae-client --param2 N` too.
- Skirmish: bits 0..16 are the crater scale in percent (`crater_percent`, 0: 100). A killed
  unit's crater is `radius × CRATER_DM_PER_M × percent / 100` decimetres. `ae-client
  --crater-scale X` sets those bits to `round(100 X)` (0.01 to 655.35). Checked:
  `ae_services --test ground_feed` runs the same fight at 500% to the first landed batch: the
  deepest crater is 50 dm, against 10 dm at 100%.
- Craters dig. A crater used to set its cell's ground to `start_ground − depth`, an absolute
  height, and nav lets the later edit of a cell win. Seen with `--battle2 --crater-scale 10`:
  - the ground stopped going down once a cell had one crater (by design: "the same depth however
    often it is made");
  - a smaller unit's crater after a bigger one's raised the cell (radii 2.5 to 5 m: up to 5 m at
    scale 10);
  - under water it raised the river bed, at any scale: `start_ground` (`nav:ground`) is the
    stored height, the water's surface there, while an edit's height is the ground.

  `TerrainEdit` gained `terrain::LOWER` (`height` is then decimetres to lower the ground by,
  0..=32767; not with `HEIGHT`), nav's `CellEdit` a `lower`: from the ground as the patch lands,
  several in one patch adding up (a height set in the same patch drops the earlier ones and is
  lowered by the later ones), the ground stopping at 0, the water surface staying. Craters use
  it, with no depth cap. `start_ground`'s doc now says it is the surface under water. Unit tests:
  `ae_nav` `lowerings_dig_from_the_ground_and_add_up` (in one patch, across patches, set then
  lowered, the floor, the bed under water), `ae_services` `lower_edits_become_lowerings`. Nav's
  golden and reference tests are unchanged (existing edits never lower).
- The golden bot match (`ae_services --test skirmish`) moved, re-pinned on purpose: allyteam 0
  now wins at tick 11,047 (digest `672ba172…`), where allyteam 1 won at 20,402; the same at 1, 2
  and 4 workers and in dev and release. The archive's golden (`ae-headless --test packages`) did
  not move.
- Why the scale: at 100% a Scout's crater is 0.5 m in one 8 m cell, and the heightmap's corners
  average the cells around them, so one crater moves the ground 12.5 cm over 16 m, which cannot
  be seen. The scale lets the depth be tried without rebuilding the game.
- Craters landed every `CRATER_EVERY` (60) ticks then, because each landing was a nav repair
  that drops nav's destination contexts. The next section separates the ground a player sees
  from the repair.

## The ground a player sees, apart from nav's repairs (2026-12-08)

Before, a terrain edit reached the screen only when its nav repair landed: the nav system
published its terrain to the `GroundFeed` then. Each repair drops nav's destination contexts,
so Skirmish dug its craters in batches every `CRATER_EVERY` (60) ticks, and the ground changed
on screen every 2 s.

- **The feed carries patches** (`ae_services::nav`). `NavService::keep_new_patches` turns on an
  outbox, and `take_new_patches` returns every patch the service committed since the last call,
  in its order, the tick it committed it. Cost edits and overlays are included, so a copy stays
  bit-equal. The nav system pushes them to the `GroundFeed` after each step. A reader applies
  them to its own `Ground`, a copy of the start terrain, with the same `Terrain::apply_patch`;
  `Ground::apply` returns the cells whose ground height or material changed. After the patches
  of a repair, the copy equals the terrain that repair lands, bit for bit:
  `held_edits_land_together_and_their_patches_make_the_landed_terrain` (`ae_nav --test
  service_vs_reference`) compares version and digest at each landing.
- **ae-client's ground thread** keeps the `Ground`. Each turn it takes every patch waiting,
  groups the changed cells by 32-cell tile (`tile_rects`) and makes one `TerrainEditor` update.
  It prints only updates that took over 10 ms.
- **Repairs at most every 2 s** (`NavConfig::repair_every_ms`; the nav plugin sets
  `REPAIR_EVERY_MS` = 2000; the default 0 keeps pathsim's behaviour, so the nav golden and
  reference tests are unchanged). It is a leading edge: an edit after a quiet spell starts a
  repair at once, and the edits after it wait until 2 s of sim time have passed since that
  start, then go in one repair. Edits held this way are not pending: nav holds back new commands
  and context requests only while a repair is in flight, as before (two ticks), not for the 2 s
  (the same test checks the ticks it is pending).
  The event nav emits when a repair lands, `TerrainChanged` until now, is renamed `NavRepaired`
  (`engine::NAV_REPAIRED`, flags in `nav::repaired`; on the service, `NavRepair` and
  `take_repairs`): the ground changes on screen the tick of the edit, and the event marks when
  navigation and collision take it in, up to 2 s later. Earlier sections keep the old name.
- **A rectangle per touched sector.** With `repair_every_ms` above 0, a repair covers one
  rectangle per sector its edits touch (`sector_rects`), and `NavHierarchy::rebuild_local` takes
  several rectangles. Before, it covered the rectangle around all its edits: for craters along a
  front, most of the map. Sectors marked dirty, field cache purges and the pending sectors
  steering avoids follow the smaller set. `local_repairs_over_several_rects_match_full_builds`
  checks the result against a full build.
- **Skirmish** digs each crater the tick after its kill (`CRATER_EVERY` is gone).
- Checks: `ae_services --test ground_feed` now applies the patches to a `Ground`. Over 2,000 ticks
  of the 200-fox fight, patches came in 73 ticks, against at most 34 repairs. The world's digest
  is the same with and without the feed; the changed cells are all reported and only lower; the
  500% scale digs deeper. The golden bot match was re-pinned on purpose (craters move by up to
  59 ticks, and repairs gather differently): allyteam 0 now wins at tick 10,717 (digest
  `20e5301c…`, was 11,047), the same at 1, 2 and 4 workers and in release. The nav suites,
  `ae_services` and `ae-headless`'s replay, lockstep and packages tests pass unchanged.
- Not measured: what nav and the renderer cost in a 10,000-fox battle now (TODO, craters and the
  renderer).
- Not done:
  - The install still drops every destination context, at any repair. Keeping those whose
    labels the dirty sectors cannot change would need incremental label repair.
  - The repair job still copies the whole terrain and every profile's passability grid. At one
    repair per 2 s that is a copy of a few tens of MB on a 2560² map (an estimate from the
    field sizes, not measured).

## The archive removed (2026-12-08)

`archive/` (the retired games `crossing`, `scripted`, `puppet` and `duel`, and the tests only they
ran) was not built or formatted, and the `NavRepaired` rename left its `crossing` game behind. It
is removed; git history keeps it (last at `2cd2b9f`). Earlier sections still name its files.

## Impact craters (2026-12-08)

Before, a killed fox lowered its one 8 m cell by 2 dm a metre of its radius, and lowerings added
up: a cell with a few dozen more deaths than its neighbour became a step no class climbs. A
screenshot of a battle showed a crowd held at a straight-edged patch; whether that
was this is not established (see below).

- **`TerrainCrater`** (`ae_sdk::nav`, `engine::TERRAIN_CRATER`): an event with a world position,
  a bowl's radius and depth, a rim's height, how far the ejecta reach (in radii), the share of
  the dug material the rim and ejecta take (`retention`; at most that and at most `rim` high,
  or exactly that with `crater::EXACT`), and `max_step`. The nav plugin checks the ranges and
  turns it into an `ae_nav::crater::Crater` in cell units, with its window: the ejecta's reach
  plus a 3-cell margin, clipped to the map. It goes in the tick's patch after the cell edits.
- **The shape** (`Crater::shape`) depends only on the crater: the bowl `depth · (1 − u²)` inside
  the radius, the rim's weight `u²` inside and `u⁻³` outside, tapered over the blanket's last
  fifth, in whole decimetres a cell (cell centres). The rim's height is the budget
  (`retention` · dug / Σ weights), capped at `rim` unless `EXACT`; a rounding excess is taken back
  from the thickest deposits. Adapted from a design for fine heightmaps: slope inheritance and the
  edge blend need the current ground and mean little at 8 m cells, so they were left out.
- **The evening out** (`Crater::apply`, in `Terrain::apply_patch`): the window's outermost ring
  stays fixed, and each other cell is kept between the ring's heights less and plus `max_step`
  a step of 8-neighbour distance (`bounds`, two chamfer passes). Then the window is swept
  row-major (at most 64 sweeps, until one moves nothing); a step between open 8-neighbours
  steeper than `max_step` and than before the crater loses half its excess from the higher cell
  to the lower (against a ring cell the other cell moves alone). If a step is still too steep
  (`steepened`), the crater is tried at half and a quarter of its shape, and otherwise left
  out, so no crater leaves one. Without the fixed ring, 5,000 craters on one spot left 217
  steps too steep at the window's edge (the outer ring sank, and its step outward became the
  next crater's "before"); with it the basin stops at about 46 m and none is. Blocked cells
  take no part. It reads the
  ground, so it runs where each copy applies the patch: nav's repair job and the client's
  `Ground` get the same result from the same patches (`held_edits_land_together…` now has a
  crater in a patch and still compares version and digest at each landing).
- `TerrainPatch::craters`; `ground_cells` and `touched_cells` include the windows, so
  `dirty_cells`, `sector_rects` and `Ground::apply` cover them. `Terrain::set_ground` keeps the
  water surface.
- **Skirmish** emits one per kill: radius 4 × the body's (a fox: 10 m), depth 0.025 of the radius
  times the crater scale, rim at most 0.006 of it (a tenth of an impact crater's 0.25 and
  0.06, which ploughed the ground too much), ejecta to 3 radii, retention 0.6, `max_step`
  80 dm (below the heavy's 95). `CRATER_DM_PER_M` is gone; `--crater-scale` still scales depth
  and rim.
- Checks:
  - `ae_nav` `crater` tests: a bowl `depth` deep and a rim from what it dug; `EXACT` within a
    decimetre a cell; no step over the limit after 5,000 craters on one spot, 1,000 ten times
    as deep, or 3,000 scattered over 24 × 24 cells; a 20 m cliff beside them stays at most as
    steep, and a blocked cell keeps its height.
  - `ae_services --test ground_feed`: 271 cells changed in the 200-fox fight (237 lower, 34
    higher), all reported; the digest is the same with and without the feed; the deepest first
    crater is 2 dm at 100% and 11 dm at 500%.
  - `ae_services --test skirmish`: after the bot match no step between open neighbours is
    steeper than 80 dm and than at the start. The golden bot match was re-pinned on purpose:
    allyteam 0 wins at tick 11,657 (digest `dce9cc2a…`, was 10,717), the same at 1, 2 and 4
    workers and in release. `ae-headless --test packages` re-pinned (`932ec1d4…`; archive and
    source runs agree). The workspace tests, fmt and clippy pass.
- **The screenshot's patch is not explained.** A fox (radius 2.5, the scout's 135 dm limit) dug
  0.5 m a kill, so slope alone needed some 27 more kills in a cell than beside it. A new test,
  `held_crater_repairs_match_full_builds` (`ae_nav --test service_vs_reference`): 400 ticks of
  stacked lowerings over a 100-cell field across sector borders, held repairs at 2 s; after every
  landing passability, regions, edges and components equal a full build of the landed terrain.
  So the held, per-sector repair is not it on that test. Open: reproduce it in the client.
- Not measured: a crater touches about 9 × 9 cells, against one, so patches and repairs cover
  more sectors (TODO, craters and the renderer).

## Ground service, uprightness and unit volumes (2026-12-09, branch `ground-uprightness`)

The design agreed on 2026-12-09, built in the order below, and its progress.

- **Uprightness**: a unit def's 0..1 (1 stays upright, 0 lies on the ground; the abstract `unit`
  def 0.5, was 0.7). The tilt takes `normalize(lerp(up, n, 1 − u))` of the ground normal `n` at the unit's
  centre, the CPU form of the slope bake (Sobel over corner heights, bilinear between corners), as
  a shortest arc applied before the heading each tick in `face`; it also scales the wave tilt. The
  sim's `Orientation` carries it, so aiming (unit space) needs no change.
- **Volumes**: sphere, box (unit frame), cylinder, ellipsoid, in the def; by default a box from the
  model's rest bounds scaled by `radius / footprint`, an upright cylinder from `Body.radius` for a
  structure with no model. Picking: a camera ray against own units' oriented volumes, nearest hit,
  the 24 px point test as the fallback; box select by the volume's projected centre.
- **Ground**: a native `ae_ground` service as a host system in the tick owns height, water,
  blocked and material on copy-on-write 64 × 64 pages, with the edits (craters); nav keeps costs,
  overlays, classes and paths and takes versions with dirty rectangles (`queue_update`); the
  client's ground feed reads the same versions; the service hashes its state
  (`HostSystem::digest`). A per-unit `Ground { y, nx, nz }` (interpolated, view `los`), written
  after nav and before `face`, feeds the tilt, `bone_world`, effects and picking. `--relief` goes.
- **Effects**: an `FxRecord` may be attached to its unit with an offset in the unit's frame,
  placed on the GPU from the unit's tilted placement (the burst's height no longer comes from the
  terrain under the burst, and `follow` keeps the offset).

Progress:

1. **The crater code moved to `ae_ground`** (`ae_ground::crater`, re-exported as
   `ae_nav::crater`). `Crater::apply` works on any `GroundCells`; `ae_nav`'s `Terrain` implements
   it with its own `ground_height` and `set_ground`. The crater unit tests run on a small dry grid
   in `ae_ground`. No behaviour change: `held_crater_repairs_match_full_builds` and `ground_feed`
   pass.
2. **Step 2 started: `GroundCells` addresses cells by `(x, y)`** (`is_open`, `ground_height`,
   `set_ground`; no `cells_x` and no row-major index), so a paged store needs no division.
   `Crater::apply` walks its window by `(x, y)`; `Terrain` indexes its flat arrays as before. No
   value changes: the `ae_ground` crater tests, `held_crater_repairs_match_full_builds` and
   `ground_feed` pass.
3. **Unblocking turns rock into grass by the cell's blocked state** (decision D1(a)), so the ground
   can decide the material without nav's costs. `Terrain::apply_patch` turns rock into grass when
   an edit unblocks a cell that was blocked before it, whatever its cost; before, it did so when
   the cost after the edit was 255. Nav's cost rule is unchanged (blocking sets 255, unblocking
   sets a cost of 255 to 10). Material is not hashed, so no digest moves:
   `material_tests::unblocking_regrasses_by_the_cells_blocked_state` pins the rule, and `ae_nav`'s
   `golden`, `reference_sim` and `service_vs_reference` pass.
4. **Paged fields, versions and the store** (`ae_ground::{page, version, edit}`), not yet used by
   any caller:
   - `Paged<T>` holds a field on 64 × 64 pages behind `Arc`s (edge pages padded, writes
     bounds-checked); cloning copies the page table, and a write copies a page only while another
     field still holds it.
   - `GroundVersion` is the ground at one commit: bed, blocked and material on pages, the water
     level and the wet flag, and its own commit count `seq`. The surface is `bed.max(level)` and
     the depth `max(level - bed, 0)`. `tile` and `row` read a page or a row's page spans.
   - `GroundStore::commit(cells, craters)` applies a patch's ground part with `apply_ground`
     (today's per-cell order and D1(a)'s material rule, then the craters), bumps `seq` unless the
     patch only sets costs, rehashes only the pages it wrote, and returns the version and the dirty
     rects (a run of edits along a row, each crater's window whole). Its digest is xxh3-128 over
     `seq`, the level, the wet flag and the page hashes (each over the in-map cells' values only).
   - `CellEdit` and `Material` moved into `ae_ground::edit`; `ae_nav::terrain` re-exports them,
     with the same serde shape.

   The `ae_ground` unit tests prove it: a write copies a page while shared and writes in place
   when not; `from_flat` round-trips at sizes 1, 64, 65 and non-square ones; pad cells written
   behind the bounds check leave the digest as it was; the digest is the same whether pages were
   shared, copied or rebuilt from flat cells, and the per-page hashes equal a full rehash after
   craters across page seams; `apply_ground` keeps the cell-edit rules, and its page-recording path
   lands a crater as a plain `Crater::apply` on a version does, noting every page it changed.
5. **Nav reads terrain cells through accessors; maps build `TerrainCells`.** `Terrain`'s cell
   arrays (blocked, height, material, the water level and depths) are private, still flat.
   - Every reader goes through `(x, y)` accessors: `surface` (what a unit stands on),
     `ground_height` (the bed), `depth`, `blocked_xy`, `material`, `open_for` and
     `standing_height` with a `Medium`, `water_level()`, `has_water`, and `materials()` (a
     row-major copy for the render source). `is_blocked`, `height_at`, `material_at` and
     `cost_at` keep their `CellPos` forms. `move_cost` and the overlay arrays stay nav's public
     flat arrays.
   - Maps are written as a flat `TerrainCells` (the same arrays, public): `TerrainCells::generate`
     and its stamps, `flood`, `coast_terrain`, `TestTerrain::into_cells` and `GameMap::to_terrain`.
     `finish()` makes the `Terrain` at version 1 and asserts that a water level comes only with
     depths and that every cell's surface is `bed.max(level)` and its depth `max(level - bed, 0)`.
   - Switched callers: nav's `base_ok`, `traversal_cost_units`, collision and the buried check;
     `ae_map`'s `from_terrain`; `ae_services`' `Ground::apply` and the `nav:ground`/`nav:water`
     queries; ae-client's ground thread, terrain source and play rig; ae-tool's `render-graph`;
     and the tests that read cells (`ae_nav`'s `water` and `coast`, `ae_services`' `skirmish`,
     `coast` and `ground_feed`, `ae_render`'s `skirmish`). Two tests that wrote cells now set them
     with patches.

   No value changes and the frozen reference's text is unchanged: all of `ae_nav` (`golden`,
   `reference_sim`, `service_vs_reference`, `water`, `coast`, `overlay`, `formation`, the unit
   tests) and `ae_map` pass, as do `ae_services`' `skirmish` golden, `coast` and `ground_feed`, and
   ae-client's `changed_cells_are_grouped_tile_by_tile` and `nav_terrain_becomes_a_corner_heightmap`.
6. **`Terrain` holds a ground version on pages; costs stay flat.** `Terrain` is now `geom`, `seed`,
   nav's `version`, `ground: Arc<GroundVersion>`, and nav's flat `move_cost`, `overlay` and
   `base_cost`.
   - `TerrainCells::finish` builds the version from `bed = height - depth` (the height itself on a
     dry map), the blocked and material bytes, the level and `wet` (the map was flooded), after
     its hard asserts that a level comes only with depths and that every cell's surface and depth
     follow from its bed. `flood` is the only place depths are made, and every builder floods
     before `finish`.
   - The accessors read the version per cell (`surface` is `bed.max(level)`, `depth`
     `max(level - bed, 0)`); `materials()` copies the material cell by cell.
   - `apply_patch` applies the ground part with `apply_ground` on `Arc::make_mut(&mut ground)`
     (a page is copied only while another version holds it; `seq` is untouched), then
     `apply_costs`: `version += 1`, the cost edits under any overlays, blocking → 255, unblocking
     a cost of 255 → 10, then the lazy overlay setup and the overlays. With D1(a) neither part
     reads the other's state, so the order equals the old interleaving cell for cell.
   - `band_digest` walks the band's rows by page spans beside the cost row and hashes per cell the
     same words in the same order: `blocked << 40 | cost << 16 | surface`, the depth when `wet`,
     the overlay word once overlays exist.
   - The serde derive on `Terrain` went (nothing serialised one), as did `Terrain`'s
     `GroundCells` impl (the craters now land through `apply_ground`).

   Every digest is unchanged and the frozen reference's text is unchanged: all of `ae_nav`
   (`golden`, `reference_sim`, `service_vs_reference`, `water`, `coast`, `overlay`, `formation`,
   the unit tests), `ae_map` and `ae_ground` pass, as do `ae_services`' `skirmish` golden, `coast`
   and `ground_feed`, and ae-client's `changed_cells_are_grouped_tile_by_tile` and
   `nav_terrain_becomes_a_corner_heightmap`.
7. **Field, repair and collision loops read a page at a time** (`ae_nav::nav::base`, `fields`,
   `collision`):
   - `traversal_cost_in` takes the climb from a `Heights` (`surface(x, y)`), which `Terrain`
     implements cell by cell and `SectorView` from one page. When the map's sectors are pages
     (`sector_cells == 64`), `sector_dijkstra_crowd` (one generic copy per kind) and the flow
     field's `best_step_spread` and `best_step_toward` resolve the sector's page once; their edges
     keep both ends in the sector. Other sector sizes and the cross-sector edges (the hierarchy's
     portals, the planner) read through the terrain (`traversal_cost_units`, unchanged).
   - `recompute_rect` runs `base_ok` on three row cursors (rows y-1, y and y+1), each holding the
     bed and blocked pages of the last page it read and moving at page seams; the surface, depth
     and open test are computed from the bed and the level as the accessors do. There is no
     scratch copy of the window.
   - `resolve_obstacles` reads one tile when the body's cell box lies on one page on the map, and
     cell by cell across a seam or the map's edge. On a dry map a tile's open test reads only the
     blocked byte (`medium.allows(0)`).

   Every fast path returns the same values, and none is measured yet. Unit tests compare each
   with the per-cell reads on a 130 × 70 map (pages cut at both edges), dry and flooded:
   `row_cursors_read_what_the_cells_read` (against the per-cell `base_ok_cell`) and
   `a_repaired_rect_matches_a_full_build` (rects across seams and edges), each for five media at
   two clearances; `a_sector_view_reads_the_terrain_surface` (every in-sector edge cost); and
   `a_tile_reads_what_the_cells_read` (four media). `ae_nav`'s `golden`, `reference_sim`,
   `service_vs_reference`, `water` and `coast` pass unchanged; the frozen reference's text is
   unchanged.
8. **The service commits the ground at once; a repair takes the pinned version**
   (`ae_nav::service`, `workers`):
   - `queue_update(patch, ground)` queues a patch with the ground right after it, and sets the
     service's latest ground to it. `queue_terrain_patch` (standalone use: the tests, the
     scenarios and navbench) commits the
     patch's ground part to the service's own `GroundStore`, made at its first call from the
     latest ground, then calls `queue_update` with the version that made. An overlay patch has no
     ground part and is queued with the latest ground.
   - When a queued patch is handled, its ground becomes the committed ground. `start_repair`
     takes every handled patch not yet repaired, so it submits `WorkerJob::RepairOnto` with the
     committed ground, never the store's current one. The worker copies the previous terrain,
     takes that ground whole and applies only the patches' costs and overlays (`apply_costs`).
   - The frozen reference still applies whole patches at repair (`RepairHierarchy`, unchanged),
     so `service_vs_reference`'s per-repair `(version, digest)` compares ground committed at once
     with ground applied at repair.

   `ae_nav`'s `golden`, `reference_sim` (with `sim_golden_body`), `service_vs_reference` and
   `overlay` pass, with every digest unchanged; the frozen reference's text is unchanged. The new
   `overlay::an_overlay_after_a_ground_edit_lands_on_its_ground` queues a brush and an overlay
   before one tick (two repairs) and checks that the result equals both patches applied in order
   with the brush still standing; it fails if `queue_update` does not advance the latest ground.
   `overlay::a_repair_lands_its_own_patches_ground` queues two brushes before one tick: the first
   repair lands the first brush only (equal to the start plus it, the second's cells still open),
   the second both, and the cached terrain digest equals a full one after each; it fails if
   `start_repair` takes the latest ground instead of the committed one.
   Found on the way, older than this change: the first overlay changes every band's hash (the
   overlay words start), but the install rehashes only the repair's rows, so from then on the
   service's cached terrain digest differed from a full `Terrain::digest` (fixed in item 11).
9. **Nav commits into the plugin's ground store** (`ae_services::nav`). `NavPlugin`'s
   `instantiate` builds each world's `GroundStore` from the nav service's start ground (its pages
   shared, not copied), an `Arc<Mutex<GroundStore>>` the `nav` system holds (built per world, not
   kept in the plugin, which serves several worlds). Each step's terrain patch commits its ground
   part there at once, and the service queues the patch with the version that made
   (`queue_update`); overlays are queued with the latest ground as before. The `GroundFeed` push
   (the step's patches, for the client) is unchanged.

   The skirmish golden bot match (`skirmish::defs_spawn_with_their_values_and_team`) keeps its
   winner, tick and total, and now also pins its digest parts one by one (`GOLDEN_PARTS`: each
   component, `(events)`, `(host catalog_spawn)` and `(host nav)`), so the next change can show
   every part but a new one equal. `ground_feed` and `nav_dying` pass; `ae-headless --game skirmish
   --content games/skirmish/content --nav land --map-cells 256 --units 200 --param-hi 0 --ticks 300
   --workers 1,2 --digest --compare` prints the same
   world digest and `(host nav)` part as before the change (its standalone comparison differs
   before and after alike: Skirmish's units do not follow the map's plan).

10. **`host(ground)` carries the ground's digest** (decision D2(B); `ae_services::ground`).
    `NavPlugin` also provides `ground`: no query, no events, a run that does nothing, and as its
    digest the world's `GroundStore` digest. `instantiate` builds the one store before its systems,
    so `nav` commits to it and `ground` hashes it; `ground` scheduled without `nav` is an error
    naming both (`nav::tests::ground_needs_nav`). Skirmish's `schedule!` appends `host(ground)`
    last, so no system's index moves and no event reader is added; it lands in the first layer.
    The commit still runs inside `nav`; step 4 moves it into `ground`, before `nav`, reading the
    edit events itself (D2(A)), which shifts the indices.

    The skirmish golden bot match keeps every part pinned at item 9 and gains one row,
    `("(host ground)", 0xb8bb75505730adc3c06c185beb36b584, 28)`; the winner and tick are unchanged
    (allyteam 0 at tick 11,657), the same at 1, 2 and 4 workers, and the total was re-pinned to
    `95a5417a…` (was `dce9cc2a…`). The parts are now checked before the total, so one run shows
    both. `ae-headless --test packages` pins the archive game's total, which gains the same row:
    re-pinned to `a4ff4834…` (was `932ec1d4…`); with `host(ground)` taken out of the schedule it
    passes at the old pin. `ground_feed`, `nav_dying`, `input`, `skirmish`'s
    `unit_commands_queue_and_advance` and `the_content_fox_is_the_converted_khronos_fox`, and
    ae-headless's `replay` and `lockstep` pass (`skirmish_stream` and the 10,000-fox test, which
    pin no digest, were not run). The schema changed, so replays recorded before
    this change no longer verify.

11. **The cached terrain digest after the first overlay** (`NavService::refresh_terrain_digest`).
   A band's words include each cell's overlay word once any overlay exists, so the first overlay
   changes every band's hash. Since cost overlays (M2) the install rehashed only the repair's rows,
   and from the first overlay on the service's cached terrain digest, part of `state_hash`, no
   longer equalled a full `Terrain::digest`. The cache now remembers whether its bands were hashed
   with overlay words and rehashes every band when that changes. Only runs with cost overlays
   change their digest: no pinned digest has one (Skirmish emits none). `overlay`'s
   `an_overlay_after_a_ground_edit_lands_on_its_ground` now checks the cached digest against a
   full one after the overlay too, and fails without the fix.
12. **Step 3 started: `GroundOut` publishes ground versions** (`ae_ground::out`), beside the
    `GroundFeed`, which the client still reads. `GroundOut` holds the latest committed version and
    the rects changed since a reader last took it: `publish` swaps the `Arc` and extends the rects
    under a lock, `take` empties the slot (`None` when nothing came). `NavPlugin::ground_out`
    (default `None`) gives it to `nav`, which publishes each commit that changed the ground (the
    store's version, shared; a cost-only patch publishes nothing).

    `ae_ground`'s `take_returns_the_latest_version_and_every_rect_since` checks the slot.
    `ground_feed` now runs its fed world with both outputs: the digest equals the plain run's, and
    after every one of the 2,000 ticks the version taken (the start map's until the first) equals
    the feed's patches applied to the start map, nav's committed ground, cell for cell (bed,
    blocked, material, level, wet), so after a repair it is the ground that repair landed; every
    cell a taken version changed lies in its rects. At 200 foxes a side on the 256-cell land map,
    73 versions came in 73 ticks with 76 rects.
13. **The terrain editor samples a ground and keeps no heightmap** (`ae_render::terrain::{cells,
    edit, view}`). `ae_render` depends on neither `ae_ground` nor `ae_sim`:
    - `CellGround` is the ground a client hands the renderer: `cells`, `height` (metres) and
      `material` per cell. `CellArray` holds one in two arrays (tests, ae-tool); ae-client's
      `NavGround` wraps a `GroundVersion` (`bed × 0.1 × relief`).
    - `TerrainSource` is `{ ground, pyramid, info, range }`. Its `SourceGround` is either
      `Cells` (a slot holding the shown `Arc<dyn CellGround>`; the map has materials) or `Corners`
      (a heightmap, for generated maps and tests, with no materials). `TerrainSource::cells` makes
      the corner heightmap once, for the pyramid and the range, and drops it. The height texture,
      the materials and the camera's `height_at` derive each corner from the cells when needed
      (`corner_sample`: the mean of the cells around it, normalised with the load-time scale and
      offset). `Heightmap::from_cells` now wraps `range_of_cells` and `corner_normalised`.
    - `build_pyramid` and `Pyramid::update` take samplers, `Fn(x, y) -> world height`, which clamp
      beyond the map: the heights after the edit, and for `update` also those before it.
    - `TerrainEditor` keeps the pyramid, the info and a `GroundRange`. `edit(version, rects,
      before, after)` reads the corners before the edit from `before` and builds the height and
      material regions from `after`. `edit_from` takes the earlier corners as a sampler instead,
      for a corner map. The client's ground thread takes the version before the patches as
      `before` (an `Arc` clone; the patches then copy the pages they write).
    - `GroundRange` keeps a (min, max) of world corner heights per 64 × 64-corner tile. An edit
      rescans the tiles its corners fall in, and the range folds the tiles. It gives the
      `TerrainUpdate.range` and the scene's start range, so the pyramid's `world_range` has no
      reader left outside tests.
    - The scene's `Ground::create` makes the height samples and the materials for the upload and
      drops them after it. The source keeps no copy.

    Every texel, range and camera height has the same bits as before. `ae_render`'s unit tests:
    - `edits_equal_a_map_built_from_the_edited_cells` runs on a 150 × 90 map, which spans several
      range tiles. It checks that a source made from cells has the reference heightmap's height
      texture, pyramid, range and `height_at`. Then come seven edits, one at a time, then three
      in one update. They cross tile and block seams, touch the map's edges and lower the highest
      cell. Each must leave the pyramid, the range and the height regions with the bits of a map
      built from scratch.
    - `the_tiled_range_equals_the_pyramid_s` checks the range against `Pyramid::world_range` and
      `Heightmap::world_range` the same way.
    - The pyramid tests (`pyramid_updates_equal_a_rebuild`, `threaded_scans_equal_a_rebuild`,
      `errors_follow_from_the_changed_samples_unless_the_worst_sample_drops`) pass with samplers.

    `ae_render --test golden` passes with the `.dot` files unchanged. These `--test skirmish` GPU
    tests pass with zero validation messages: `terrain_edits_reach_the_heightfield`, the hill-shadow
    and slope edit tests, `coast_fixture_renders`, `coast_planar_reflection_is_clipped_and_observer_safe`,
    and the tileset, water, vision and terrain tests. The four `m16_baseline_*_frame_is_unchanged`
    tests draw nav maps from cells. They give the same frame hashes before and after the change
    (dry `218e0c7b…`, wet `737bbd1b…`, observer `1bdb52b9…`, off `93064d94…`). Their pins in
    `tests/data/m16_baseline.txt` are older and fail at the parent commit too: frames changed
    after 2026-12-08 without a re-pin. ae-client's `changed_cells_are_grouped_tile_by_tile`,
    `nav_terrain_becomes_a_corner_heightmap`, `the_hud_camera_projects_what_a_click_picks`,
    `the_observer_vision_hand_off_publishes_frames` and the play rig's tests pass.
14. **The client's ground thread reads ground versions; one start terrain** (`bins/ae-client/src/
    ground.rs`, `ae_services::nav`, `ae_nav::scenario`).
    - `NavPlugin::ground` is now the `GroundOut` (`ground_out` is gone with the old field). The
      `GroundFeed`, `nav::Ground`, `NavService::{keep_new_patches, take_new_patches}` and
      `TerrainPatch::ground_cells` are removed: no patch leaves nav for the client any more.
    - ae-client's ground thread holds `Shown`: the version shown, the `TerrainEditor` and the
      source. Each turn it takes the latest version and every rect since. `changed_cells` narrows
      the rects to the cells whose bed or material differ from the version shown, skipping pages
      both versions share (`same_page`) and comparing a copied page cell by cell, so blocking-only
      changes and rewrites with equal values make no update. `tile_rects` groups the cells, and
      the editor reads the two versions (`VersionGround`, `bed × 0.1 × relief`; the relief went
      in item 15). The update's version is the ground's `seq`. Every version taken becomes the source's
      ground (`TerrainSource::show`), so `height_at`, and with it the camera, the HUD's picks and
      markers and `ground_at`, read the version shown. A capture takes one version after its
      ticks and shows it the same way.
    - **One start terrain.** `terrain_source` makes the map's terrain once (a package map's `Arc`
      as loaded) and the capture and the window give the same `Arc` to the sim
      (`SimOptions::terrain` → `NavPlugin::terrain`). `NavPlugin::terrain` is now used for every
      map kind when set: `plan` goes through the new `scenario::{land_crossing, water_crossing,
      coast}_plan_on(units, terrain, ..)` (the `*_plan_with` functions generate and call them),
      and `start_terrain` (`nav:ground`) returns it. The service's terrain then shares the
      renderer's ground pages.

    Tests: ae-client's `changed_cells_are_grouped_tile_by_tile` now runs on versions from a
    `GroundStore` (shared pages skipped, a copied page with only a blocking change and an equal
    rewrite give no cells, a cost-only commit gives no version), and
    `a_shown_version_is_the_ground_the_camera_reads` checks that after a version is shown the
    source's `height_at` has the bits of a source made from that version with the same scale and
    offset, and that a blocking-only version makes no update but is shown. The other ae-client
    unit tests pass. `ae_services`' `a_shared_start_terrain_plans_the_same_service` checks, for
    the land, water and coast maps, the same `state_hash`, terrain digest and plan with and without
    a given terrain, and that the service shares its ground. `ground_feed` now checks, after every
    one of the 2,000 ticks, that the version taken rehashed as a `GroundStore` gives the world's
    `(host ground)` digest part, and that every cell a version changed lies in its rects (73
    versions, 76 rects, 271 cells changed: 237 lower, 34 higher); the digest still equals the plain
    run's. `skirmish`'s golden match counts craters and steep steps on the versions taken; its
    winner, tick and total are unchanged. `held_edits_land_together_and_their_patches_make_the_landed_terrain`
    applies each patch to its copy as it queues it. `held_crater_repairs_match_full_builds` and
    `ae_render --test golden` pass (`.dot` files unchanged).
15. **`--relief` goes** (`bins/ae-client`). The option and `Options::relief` are removed, and so
    is the relief factor of `nav_source`, `Shown::new` and `GroundThread::start`.
    `VersionGround` is now a newtype over the version, with heights `bed × 0.1`. The generated
    map's scale is a plain 3000. The old default was relief 1, and multiplying by 1.0 changes no
    bits, so rendering is unchanged. `decal_relief` and `--decal-relief*` are a different
    feature and stay. Tests: the ae-client unit tests pass (27, 6 ignored).
    `nav_terrain_becomes_a_corner_heightmap` now checks relief 1, with heights and the water
    level × 0.1.
16. **Module storage handles per mip** (`ae_render_abi::table`, `ae_render_sdk::scene`,
    `ae_render::scene`). A module image with storage usage and more than one mip gets a storage
    handle per mip besides the one on all its mips (which a shader writes at mip 0): a view of
    that mip alone, made with the image and retired and destroyed with it. The index table gains
    a part after the assets, one word per such mip in resource order (`storage_mips`, which the
    SDK and the host both count by; `NO_INDEX` for transient images). `Indices::storage_image_mip`
    reads it. Modules that declare no such image keep their table, so the contract version stays
    8. Tests: `ae_render_abi`'s `the_index_table_puts_samplers_after_resources_then_assets_then_mips`;
    the GPU pyramid of item 17 writes every mip through these handles with zero validation
    messages.
17. **The error pyramid is built on the GPU by the client module** (`client/skirmish/src/
    pyramid.rs`, `ground_pyramid.comp`). The module owns `ground pyramid` (RGBA32F, `root/4` a
    side, level 2 at mip 0: min, max, E_l, max E_{l-2}) and `ground errors` (R32F, `root/2` a
    side, level 1 at mip 0) and builds them from `engine.ground.heights` with the old CPU block
    layout: corners clamped to the map, samples scanned up to the far corners clipped to it,
    E_l against both diagonal splits. One `ground pyramid` pass: level 2 a thread a block (with
    its four level-1 blocks and E_0 of its 16 cells); then every level from 3 scans its blocks,
    a thread per 8 × 8 samples, and meets the deviations in a scratch word per block by atomic
    max of the float bits (one atomic per subgroup when its threads share a block); then level
    by level, behind a barrier, each block takes min and max from its 2 × 2 sub-blocks, E_l from
    its scratch word (zeroed again) and max E_{l-2} from its 4 × 4, writing each mip through its
    own storage handle (item 16). Arithmetic is `precise`, in the CPU's order. It builds every
    block on the first frame, on a fresh state and on a change with no rectangles; after an edit
    `jobs` gives, per level, the blocks that read a changed corner (merged until disjoint, as a
    resolve zeroes its words), each recomputed whole.
    - The engine drops `engine.ground.pyramid`/`errors`, `Pyramid`, `Pyramid::update`,
      `TerrainSource::pyramid`, the editor's pyramid and `TerrainUpdate::{pyramid, errors}`.
      `TerrainEditor::edit(version, rects, after)` reads only the ground after the edit
      (`edit_from` goes); `TerrainInfo::new` and `TerrainSource::corners` take no pyramid
      (`heightmap::root_cells`). `build_pyramid` is now only the GPU tests' reference
      (`crates/ae_render/tests/support/pyramid.rs`).
    - The scene's `Ground::create` takes the height range from the heights it uploads (the
      ground shown at that moment, `TerrainSource::range_of_samples`), no longer the source's
      start range; when the inputs are made again the module's images are fresh too, so it
      rebuilds the pyramid from those heights. `samples_made_after_a_show_give_the_shown_range`
      tests the range.
    - The tests' image readback (`TailPass::Readback`) copies every mip.

    Tests: the module's host tests `fresh_images_build_everything`,
    `edits_build_the_blocks_that_read_their_corners` (a 150 × 90 map: at every level exactly the
    blocks that read a changed corner, by brute force, including the padded blocks past the last
    row and column; several edits give disjoint rectangles covering theirs) and
    `overlapping_rectangles_merge_until_none_overlap`. The GPU test
    `ground_pyramid_is_built_on_the_gpu` (150 × 90 cells, steps, spikes and slopes) reads both
    images back: fresh and after an update of five rectangles (one at the map's corner, one that
    lowers the highest cell) they equal `build_pyramid` within 1e-4 of the height span; on an
    NVIDIA GeForce RTX 3060 Ti every value has the reference's bits (0 values differ). The edited pyramid has
    the bits of one built whole from the edited cells, and of one an app made over the source
    already showing them builds. Validation reports nothing. `ae_render --lib terrain::`,
    ae-client's ground tests, and the GPU tests `terrain_*`, `hill*`, `ground_slope_*`, `coast_*`,
    `water_covers_the_low_ground_only`, `units_render_over_terrain` and
    `vision_shades_the_terrain` pass with zero validation messages. The four
    `m16_baseline_*_frame_is_unchanged` frames hash as before (dry `218e0c7b…`, wet `737bbd1b…`,
    observer `1bdb52b9…`, off `93064d94…`; the pins are older, item 13). The `.dot` goldens were
    regenerated: they gain the `ground pyramid` pass and its edges to every pass that samples
    the images; the passes after it renumber and the water goldens' transient slots reorder.
18. **Step 4 started: `host(ground)` commits the edits, before `nav`** (decision D2(A);
    `ae_services::ground`). `ground` now reads the `TerrainEdit` and `TerrainCrater` events, makes
    the patch (`nav::terrain_patch`, `nav::crater`), commits its ground part to the world's store,
    publishes the commit to the `GroundOut` when it changed the ground, and hands `nav` the patch
    with its version through a one-slot hand-off; `nav` reads only `MoveOrder`, `OrderPoint` and
    `CostOverlay`, runs after `ground` (an `after` edge, as the hand-off is outside the schema)
    and queues the patch. A module schedules both or neither: either alone is an error naming
    both (`ground_and_nav_go_together`); `nav_dying_guest` now schedules `host(ground)` too.
    Skirmish lists `host(ground)` right before `host(nav)`; it stays in the first layer.

    The golden bot match: every component part and the `(host ground)` and `(host nav)` hashes
    are unchanged; `(host ground)` moved to index 5 and `(host nav)` to 6, and `(events)` changed
    (its cursor rows follow the system indices). Winner and tick unchanged (allyteam 0 at tick
    11,657) at every worker count the test runs; the total re-pinned to `2f710dd7…` (was
    `95a5417a…`). The archive game's total re-pinned to `e9bb637f…` (was `a4ff4834…`).
    `ground_feed`, `nav_dying`, `input`, `coast`, `skirmish_stream`'s
    `streaming_leaves_the_match_alone` and ae_services' unit tests pass. The schema changed, so
    replays recorded before this change no longer verify.

19. **Step 4: each unit and building gets the ground under it** (`ae_ground::sample`,
    `ae_services::ground`, `ae_sdk::nav::Ground`). Decisions: `Ground { y, nx, nz }` is an engine
    component (`ae_abi::engine::GROUND`), interpolated, view `los`, hashed in the digest; it is
    what the body stands on by its movement class (the bed for land units, submarines and rows
    without a `NavAgent`; for a surface mover, the water level with the normal straight up where
    the water covers the bed, as `loadUnit` raises floating classes; the wave tilt stays the
    renderer's). `sample::bed` follows the client module's terrain: each corner the mean of the
    cells around it, the point's height the four corners around it bilinearly, each corner's
    slope a 3×3 Sobel over the corners (edge corners repeated), filtered the same way, and the
    normal `normalize(-sx, 1, -sz)`; only `+ - * /` and `sqrt`. It reads 16 corners (64 cells) a
    row. A host query has no optional term, so two host systems write it: `ground_units` (rows
    with a `NavAgent`, dying ones too, after `nav`) and `ground_fixed` (rows without, after
    `ground`); both read the store's current version, in slices of 512 rows on the nav service's pool (item 26). Skirmish schedules them
    right after `host(nav)` and gives `Ground` to its `unit` and `structure` defs; they pack into
    the layers after `nav` (`ground_units` beside `face`, which reads nothing of it yet).

    Tests: `ae_ground`'s `sample` tests (flat ground, a plane's height and normal and the gentler
    edge, continuity across cells, surface movers on the water and the bank); ae-client's
    `the_sims_ground_height_is_the_drawn_one` (the land crossing map at 4,000 points, edges
    included: the sample's height is `TerrainSource::height_at`'s within 1e-4 of the height span);
    `ground_feed` now checks that after 2,000 ticks of fighting every row's `Ground` is the last
    committed version sampled at its `Position`, bit for bit (331 rows, all tilted, 25 on
    craters). The golden bot match: every other part unchanged, a new `Ground` part (82 rows),
    `(events)` moved with the system indices; winner and tick unchanged, total re-pinned to
    `57ad91a1…` (was `2f710dd7…`), the archive game's to `d7d115d8…` (was `e9bb637f…`).
    `engine_ids`, `skirmish_stream`, `nav_dying`, `input`, `coast`, `skirmish`'s other quick
    tests, the `ae_services` and `ae_ground` unit tests, ae-client's tests and ae-headless's
    `lockstep`, `replay` and `packages` pass. The normal is not compared with the GPU's slope
    texture.

20. **Step 5: units stand on the ground by their uprightness** (`games/skirmish`'s `face`,
    `Upright`; `ae_sdk::aim::bone_world`). `Upright { u }` is Skirmish's component (content data;
    the abstract `unit` def 0.7; buildings have none and stay level, as `face` does not run on
    them). Each tick `face` takes the unit's turn about up out of its orientation (`untilted`:
    the shortest arc from where it carries up back to up, applied after it, keeping only the y
    and w terms; a pure turn about up is kept as it is), turns that as before, and tilts it again
    (`stood`: the shortest arc from up to `normalize(lerp(up, n, 1 − u))` of its `Ground` normal,
    applied after the heading; `u` 1 or level ground leave the heading as it is), on every row
    whether it turned or not. `face` and `acquire` now read `Ground` and land after both
    samplers (still 15 layers: `… | ground_fixed sort_seen | orders face | acquire | …`).
    `bone_world` takes the unit's `Ground` and gives heights from its `y`, so `acquire` aims from
    its aim-from bone to the target's chest across real height differences (the no-model
    fallback is the target's ground plus half its radius). Effects keep heights above the unit's
    ground point until step 6: `fx::at_bone` and `fire` pass `Ground::default()`, as does the
    script's `on_target`, which uses only the direction.

    With `u` 1 and `acquire`'s heights ground-relative, the golden bot match gave every part
    pinned at step 4 and one new `Upright` part (81 rows). At 0.7: allyteam 0 still wins, at tick
    11,280 (was 11,657); every part moved, and 36 units end mid-aim (`BoneId`, `BoneAnim` and
    `(hierarchy)` parts, 36 rows); total re-pinned to `bbefa46b…` (was `57ad91a1…`), the same in
    release; the archive game's to `d474edd9…` (was `d7d115d8…`), equal to its source run part
    for part. `ground_feed` now also checks that every live unit's orientation carries up to its
    ground's normal blended by its `Upright` (within 1e-5): 329 units, all leaning. Taking the
    turn about up out and tilting again 10,000 times on slopes up to 0.6 moved the heading by at
    most 4e-6 rad (a float32 model of the same steps). `skirmish` (the 10,000-fox test too),
    `skirmish_stream`, `fx`, `anim`, `nav_dying`, `input`, `coast`, `engine_ids` and
    ae-headless's `lockstep`, `replay` and `packages` pass. The schema changed, so replays
    recorded before this change no longer verify.

21. **Step 5: a floating hull's wave tilt scales by its uprightness** (`client/skirmish`).
    `Upright` has view `los`; the feed gives each row `ATTR_UPRIGHT` (attribute 17 of 18; 0
    without an `Upright`, so buildings and blips ride the waves fully, as before), and
    `rideWaves` scales the wave slope (the hull's tilt and the plane its ends are checked
    against) by `1 − u`. The golden bot match and `skirmish_stream` pass unchanged, as do the
    module's host tests, `ae_render`'s `golden` and 64 of the 68 scene GPU tests, with no
    validation messages. The four `m16_baseline_*` frame pins fail with this change and without
    it alike (the dry frame `218e0c7b…` against the pinned `9afce93b…`): older than it, to be
    checked against master. No Skirmish unit floats with an `Upright`, so no test draws the
    scaled tilt.

22. **Step 6: effects on a unit move and turn with it as drawn** (`games/skirmish`'s `effect`,
    `view`; `ae_sdk::fx`; `client/skirmish`'s `fx`, `particles`, `particles_spawn.comp`).
    `FxRecord` gains `FX_ATTACHED` and `local` (the point in the `from` unit's frame from its
    ground point; 104 bytes, was 96), and the lasting `Fx` the same two fields. `pos` stays the
    world point (the stream's visibility and water flag, and the client's fallback when the unit
    is not in its feed). `fx::at_bone` gives `BonePoint::local`, and `fx::local` turns a point
    into it; Skirmish puts muzzle flashes, impacts and wreck smoke on their units, and leaves the
    death explosion where it went off. The module places each layer of an effect on a unit from
    the unit as drawn (`fx::place`: position lerped, rotation slerped, the offset turned by it),
    its height over the unit's ground point: a `Burst` names where its ground is taken
    (`ground_at`; spawn info bit 17, the point in `age.yz`), which fixes a flash on a slope
    taking the ground under itself (slope × offset off). A `follow` layer of an effect on a unit
    keeps its offset; one of an effect that is not still takes the unit's centre.

    Tests: the golden bot match now checks every record on a unit against the unit's position
    and orientation at the end of its tick (3,622 records, within 1e-3); only the `Fx` part moved
    (its layout), winner and tick unchanged, total re-pinned to `b8721eb8…` (was `bbefa46b…`).
    The archive game ends with no `Fx` rows, so its total is unchanged. The module's
    `an_effect_on_a_unit_moves_and_turns_with_it` places one on a unit turning a quarter about up
    at two alphas, without its unit, and through a burst layer. `skirmish_stream` (records read
    at 104 bytes), `fx`, `anim`, `ground_feed`, ae-headless's `packages`, `lockstep` and `replay`
    pass; 64 of the 68 scene GPU tests pass with no validation messages, the four
    `m16_baseline_*` failing with the same hashes as before. Burst lights are still lifted by the
    ground under the light, and the drawn size's enlargement at a distance (`sizeUnit`) and the
    wave tilt do not move an effect's offset.

23. **Step 7: picking on volumes** (Skirmish's `Volume` and `fit_volumes`; `ae_ui`'s `camera`
    import; `client/skirmish`'s `pick`, `ui`, `feed`). `Volume { shape, centre, half }` is
    Skirmish's component (view `los`, in the unit's frame from its ground point): a sphere, a box,
    a cylinder about the unit's up or an ellipsoid, or `VOLUME_FIT` (all zeros, the `unit` and
    `structure` defaults), which `fit_volumes` (last in the tick) replaces once the row exists: a
    box around the model's rest bounds scaled by `radius / footprint` (as the renderer draws it),
    or without a model an upright cylinder of the body's radius, as tall as it is wide. The HUD
    gets the frame's camera through a new `ae_ui` import, `camera` (the world-to-clip matrix and
    the drawable's size; `ViewCamera`, set beside the projector). A click casts the camera's ray
    through its pixel (two points unprojected at clip depths 0.25 and 0.75, turned so clip w
    grows along it) against each own unit's volume at its `Ground.y`, turned by its
    `Orientation`, and picks the nearest hit by clip w; without a hit, the nearest own ground
    point within 24 px as before. A drag takes the own units whose volume's centre projects into
    the box (the ground point for a row without a fitted volume). This departs from the design's
    `Stance` read by the module from `units.json`: the volume is streamed (the module has no
    model bounds; the sim does, through `model_info`), as `Upright` is.

    Tests: the golden bot match gains a `Volume` part (81 rows), every other part, the winner
    and the tick unchanged (new total `29c2885c…`, was `b8721eb8…`); the archive game's total
    re-pinned to `da007558…` (was `d474edd9…`), equal to its source run part for part.
    `ground_feed` checks every row's fitted volume after 2,000 ticks (330 boxes, all extents
    positive; 2 buildings' cylinders of their radius). `skirmish_stream` checks that every own
    and in-sight row of either observer's frame holds the sim's `Ground`, `Upright` and `Volume`
    (241,320 rows over the run) and a blip none of them. The module's `pick` tests: the ray
    through a point's pixel passes through it, pointing away from the camera (with standard
    depth and with the client's infinite reversed depth, y flipped); each shape is hit
    at its centre and missed 8 m beside it; a box turned a quarter about up is hit along its
    length and missed across it; a cylinder leaning 30 degrees is hit at its leaning top and
    missed where an upright one's top would be; of two spheres on one ray the nearer wins either
    way round. `ae_ui`'s `gives_the_camera_when_there_is_one`. `skirmish`, `skirmish_stream`,
    `fx`, `anim`, `nav_dying`, `input`, `engine_ids`, ae-headless's `packages`, `lockstep` and
    `replay`, ae-client's tests and the module's host tests pass; 64 of the 68 scene GPU tests
    pass with no validation messages (the four `m16_baseline_*` with the same hashes as before). An
    effect's unit is found by a
    binary search of the feed's rows (they ascend by entity).

24. **Skirmish's units at uprightness 0.5** (the abstract `unit` def; was 0.7). The golden bot
    match: allyteam 0 still wins, now at tick 10,586 (was 11,280); total re-pinned to
    `618764a2…` (was `29c2885c…`), the same in release; the archive game's to `af6c3e53…` (was
    `da007558…`). `skirmish`, `ground_feed`, `skirmish_stream` and ae-headless's `packages`,
    `lockstep` and `replay` pass.

25. **Measured at the branch's end (2026-12-11, machine idle, with consent).** `ae-headless
    --game skirmish --content games/skirmish/content --nav land --map-cells 256 --units 0
    --param-hi 2560008 --ticks 900 --workers 4 --par-stats` (16,009 units), release, master and
    the branch alternated (master, branch, master, branch):

    | | master | branch |
    |---|---|---|
    | tick median | 7.06, 6.88 ms | 8.87, 8.90 ms |
    | WASM systems | 5.28, 5.25 ms/tick | 6.01, 6.01 ms/tick |
    | host systems | 3.16, 3.02 ms/tick | 4.82, 4.85 ms/tick |
    | `host ground_units` | — | 1.69, 1.71 ms/tick |

    The sample costs about 1.7 ms a tick on one thread (`ground.sample`: 1.52 s over 900 ticks,
    both samplers), and holds layer 5 open (1.89 ms against its other systems); the WASM
    systems' +0.7 ms is `face`'s tilt, `acquire`'s ground reads and `fit_volumes`. The two runs
    differ slightly in play (949,150 commands against 949,682). Picking: a click's ray against
    10,000 tilted boxes takes 0.19 to 0.21 ms natively (a throwaway host test, not kept; the
    module runs it in WASM). Item 26 moved the sample onto the workers.

    The full suites: the workspace (`--no-fail-fast`) fails three tests this branch does not
    touch: `ae_model`'s `the_basis_branch_follows_the_codes` and
    `the_games_models_pack_within_their_bounds` fail on master too, and `ae_store`'s
    `a_side_waits_for_the_other_and_only_the_holder_commits` (a timing test) passed three times
    alone. `ae_render --test gpu` passes, 19 of 19 (its validation messages are the three tests
    that provoke them); `--test skirmish` 64 of 68, and the four `m16_baseline_*` fail on master
    with the same hashes (`218e0c7b…`, `1bdb52b9…`, `93064d94…`, `737bbd1b…`).

26. **The samplers on the workers.** `ground_units` and `ground_fixed` cut every table of their
    query into slices of 512 rows and sample them with one `Par::map` on the nav service's
    shared pool, then copy the results into the `Ground` column in row order. A row's sample
    depends on its own position and class alone, so no digest moves (`8276001f…` in the run
    below, the same on both builds; `skirmish` and `ground_feed` pass unchanged). One
    dispatch a tick, not one per table: the units come in about 19 tables a tick, most under
    the pool's 1,024-row floor, and a per-table first version reached only 2.7× (0.82 ms).
    Measured 2026-12-11, machine idle, with consent, the command of item 25 (16,009 units, 4
    workers, release), the previous commit and this one alternated:

    | | before | after |
    |---|---|---|
    | tick median | 9.43, 9.32 ms | 8.53, 8.00 ms |
    | host systems | 5.04, 5.05 ms/tick | 4.05, 3.84 ms/tick |
    | `host ground_units` | 1.76, 1.76 ms/tick | 0.62, 0.60 ms/tick |
    | layer 5 (`ground_units spatial scan craters judge`) | 1.97, 1.98 ms | 0.88, 0.84 ms |

    The units' map runs at 3.6× on 4 threads; `ground_fixed`'s few rows make one slice and stay
    on the caller. The before runs' medians sit above item 25's (8.87, 8.90 ms) on the same
    binary: compare within one session only.

Accepted limits (TODO once built): units tilt and aim on the committed ground while nav moves
them on its repaired one (up to about 2 s behind); picking ignores the wave tilt, the
interpolation (it places units where the last tick has them) and a diver's depth; volumes use
the rest bounds; the normal is one point, not the
footprint; the ground may move into the game's WASM later; the material on unblocking follows
the cell's blocked state, not its cost, so a solid map type below cost 255 now turns to grass when
unblocked, as does a blocked cell whose cost a `COST` edit lowered, and an open cell at cost 255
no longer does (Skirmish emits only craters; to be revisited). Not measured (at the end, with
consent): craters on the sim thread, page indexing on nav's flow-field paths, the GPU pyramid's cost (a whole build at load; after an edit the
blocks that read it, whose top levels span about the whole map each edit frame).

## Shadow levels follow the receiver (2026-12-09)

The units' virtual shadow map has three nested clipmap levels centred on the camera's focus
(`client/skirmish/src/shadows.rs`'s `cascades`), each covering the inner half of the next, texels
doubling a level (2,048 texels across, pages of 64, a pool of 2,048 pages). Pages are addressed in
each level's own light space from its snapped origin (no toroidal wrap). When the focus distance
crosses an octave, every level doubles; `finest_weight` fades level 0 out over the last tenth of an
octave before.

What changed:

- **The level comes from the receiver.** `shadow_pages.glsl`'s `shadowLodAt`: the pixel's footprint
  at the receiver's view depth (its clip w; 2 tan(fovY / 2) / the render height a metre) against the
  finest texel, log2, plus `shadows.lod_bias`; clamped to [1 - finest_weight, 1 + coarsest_weight].
  The floor fades as the legacy selector's level 0 does (a tenth of an octave). `coarsest_weight` is
  new: the ceiling rises from level 1 to 2 linearly over the first half of each octave after the
  jump (a receiver at the ceiling meanwhile reads a finer level than it needs: pages, not detail).
  With both clamps the picked texel is continuous across the jump; the module's host tests sweep it
  (240 to 2160 px high, receivers 0.25 to 8 times the focus distance: under 0.03 octaves a 0.1% zoom
  step; a fixed ceiling jumps over 0.2).
- **Coverage before blending.** `shadowPick` takes floor(lod) and the next level; a level whose
  coverage (`shadowCoverage`: the receiver's place in the level's own light space, padded by the soft
  filter's reach and a bilinear texel) is 0 passes its share up, and near its edge the fine level's
  share fades to the coarse one while both cover. `unitShadowAt` looks each picked level up in its
  own light space with its own texel and bias and blends the lit fractions (tint and penumbra radius
  likewise), never depths, never one level twice. A level that cannot answer passes its share to
  the other, else to the next coarser one.
- **Requests.** `shadow_reset.comp` bounds each page column's view depths (the corners of the box the
  frustum leaves, with the terrain's margin) and requests a level only where a receiver there can
  pick it; a coarse page only the finer level's edge needs is optional (pruned when the pool fits, as
  before). The request key, the allocator, the cache and the pool are unchanged.
- **No silent lit.** A page with casters but no request used to read as empty (lit); it now has no
  backing, so a lookup there falls back to another level and is counted. This holds for the legacy
  selector too.
- **Stats** in `shadows.history` (`shadow_cache.glsl`'s `stats`, cleared each frame): fallbacks and
  misses (the sun mask's lookups, a subgroup add each; both selectors), pages with view requests,
  pages requested, backed, unbacked. The forward lookups (the water, the units over it) are not
  counted.
- **Switches** (module settings; `ae-client` flags): `shadows.selector=legacy` (the old selector,
  kept whole, and its requests), `shadows.lod_bias`, `shadows.level=N` (forced),
  `shadows.lod_view=1` (the sun tinted by the levels' shares: red, green, blue).

Measured (`ae_render --test skirmish shadow_levels_follow_the_receiver`, 640x480, a flat 1,024 m
map seen at pitch 0.55 from 160 m, 358 darts, the default 10 degree sun; ground points on a 1 m
grid 200 m around the target, those within 70% of the coarsest level's reach, on the ground in both
frames of a step). No fallbacks, misses or unbacked pages in any sweep or selector; the GPU's level
is within 0.005 of the formula wherever the picked level covers, the shares summing to 1 within
0.0005. "Jumps": point steps whose picked texel moved over a quarter octave; "lit": point steps
whose lit fraction moved over 0.25, and the worst.

| sweep | bias | selector | view-requested pages | requested pages | jumps | lit (worst) |
|---|---|---|---|---|---|---|
| zoom 220 → 85 m, 4% steps (908,677 point steps) | 0 | legacy | 1,049 | 592 | 40,040 | 48 (0.98) |
| | 0 | receiver | 836 | 542 | 371 | 4 (0.52) |
| | -1.2 | receiver | 1,049 | 646 | 27,080 | 48 (0.78) |
| | -2 | receiver | 1,049 | 594 | 39,817 | 48 (0.98) |
| field of view 0.6 → 1.0 rad (890,441) | 0 | legacy | 1,146 | 682 | 65,104 | 24 (1.00) |
| | 0 | receiver | 888 | 589 | 0 | 0 (0.21) |
| pan 30 m along the light's x, 0.5 m steps (2,839,590) | 0 | legacy | 1,215 | 730 | 8,890 | 141 (1.00) |
| | 0 | receiver | 937 | 635 | 0 | 4 (0.32) |
| | -1.2 | receiver | 1,215 | 833 | 3,014 | 126 (0.98) |
| | -2 | receiver | 1,215 | 738 | 8,833 | 141 (1.00) |

Page counts are means over the sweep's frames. A bias of -1.2 levels is what 1920x1080 picks, -2
what a view four times as tall picks. The lit steps include ones where the level holds: a far
pixel's ground point crossing a shadow's edge as the view moves, and the sun mask's screen-space
blur.

- At 640x480 the receiver's levels cut the jumps to under 1% of the legacy selector's and request
  8–14% fewer pages.
- At the 1080p bias the jumps fall by a third (zoom) and two thirds (pan), and 9–14% more pages are
  requested: where the level is fractional both levels' pages are needed, and the column's view
  depths are a loose bound.
- At -2 most receivers in level 0's reach want finer than it and sit at the floor, which fades as
  the legacy selector does; the requests are within 1% of its.
- A coarse page is requested only for a receiver whose LOD lies more than `SHADOW_LEVEL_SLACK`
  above the level below it, and `shadowPick` drops coarse shares of twice that. The first version
  requested it for any LOD above that level less the slack: the LOD's floor (level 0) and ceiling
  (level 1) pass that test with no share, so no coarse page under the finer level was ever
  optional. That cost 4–16% more pages than the table's above and twice the casters' draw at
  1080p (below).
- A tall dart near the camera against the far ground: its pixels read level 0.56 on average, the
  ground behind it level 2, no fallbacks.

The counters were checked against two deliberate faults, then reverted (before the coarse pages'
fix above):

- With level 0's requests dropped, the receiver counted 3.5 million fallbacks and 611,735 misses.
  The misses were a bug, since fixed: a fallback skipped the coarse level when that level had no
  share. With the fix the same fault counts 4.1 million fallbacks and no misses.
- With the pool cut to 300 pages, the legacy selector counted 4.6 million fallbacks and the receiver
  2.7 million, with no misses.

At 320x240 a pixel at the focus is 4.5 finest texels (level 2.2): `units_cast_shadows` now sets
`shadows.lod_bias=-2`; with it, and with the legacy selector, its numbers are as before (89 penumbra
points against 61).

GPU time (`ae-client --bench orbit,army,army-fox,live-fox,overview --bench-size 1920x1080 --frames
600`, RTX 3060 Ti, 2026-12-09; master at the fork point 7643113, then the branch with the receiver
selector, then with `shadows.selector=legacy`, twice in that order; medians from the second round,
the first within 5% of it; in an earlier round master against itself changed 0 of 536 metrics in
`ae-tool bench-diff`, and `scar-orbit` and `close`, which draw no unit shadows, did not change).
"casters' vertices": the `shadows` pass's pipeline statistics, the casters drawn into each level
they reach:

| scene | pass | master | receiver | legacy |
|---|---|---|---|---|
| orbit | `sun mask` | 163 µs | 271 µs | 189 µs |
| | `water` | 91 µs | 160 µs | 97 µs |
| | total | 1.98 ms | 2.16 ms | 2.02 ms |
| overview | `sun mask` | 157 µs | 262 µs | 185 µs |
| | `water` | 38 µs | 61 µs | 40 µs |
| | total | 1.84 ms | 1.97 ms | 1.87 ms |
| army | `sun mask` | 233 µs | 310 µs | 261 µs |
| | total | 1.91 ms | 1.99 ms | 1.93 ms |
| army-fox | `shadow pages` | 48 µs | 49 µs | 49 µs |
| | `shadows` | 96 µs | 100 µs | 96 µs |
| | casters' vertices | 1,200,012 | 1,223,532 | 1,200,012 |
| | `sun mask` | 233 µs | 309 µs | 260 µs |
| | total | 2.37 ms | 2.46 ms | 2.40 ms |
| live-fox | `shadow pages` | 72 µs | 76 µs | 72 µs |
| | `shadows` | 151 µs | 233 µs | 154 µs |
| | casters' vertices | 1,451,772 | 2,229,624 | 1,451,772 |
| | `sun mask` | 247 µs | 329 µs | 282 µs |
| | total | 2.97 ms | 3.18 ms | 3.05 ms |

- The receiver selector costs 0.08–0.21 ms a frame at 1080p: the sun mask's two lookups (+76–108
  µs), the water's forward lookups (+23–69 µs), and in live-fox the casters' draw (+82 µs): 54% of
  its casters' vertices are drawn twice, into both levels of a fractional LOD (army-fox: 2%).
- Before the coarse pages' fix every caster under level 0 was drawn into level 1 too: twice
  master's vertices in both fox scenes, `shadows` 183 µs in army-fox and 282 µs in live-fox.
- `shadow pages` (the marking) grows 1–4 µs in the fox scenes and not at all elsewhere.
- The legacy selector on the branch costs the sun mask 27–35 µs over master (+11–14%); its
  requests and its casters' draw match master, its water within 6 µs. The counters (a subgroup add
  and an atomic per pixel) and the lookup's extra outputs are the change there; which of them costs
  it was not measured.

The table above predates the lookup's one call site and the narrower blend (below).

### The lookup's one call site, the counters on request, a narrower blend (2026-12-09)

- **One call site.** The sun mask's extra time did not depend on the lookups made: with
  `shadows.level=0` (one level, one lookup a pixel) it cost what the blend did (orbit 272 µs against
  the legacy selector's 189 µs). `unitShadowAt` had the soft filter inlined four times (the two
  picked levels, the fallbacks). It now walks the levels from the first picked one up through one
  call: the picked levels blended by their shares, one that cannot answer passing its share to the
  other, then the first coarser level that answers. Same results (the guard test's counts; a fault
  with level 0's requests dropped counts 4,121,272 fallbacks and 3 misses with either version). The
  sun mask fell from 272 to 219 µs in orbit and 262 to 191 µs in overview, the water from 159 to
  105 µs and 61 to 43 µs. Compiling the legacy selector's path out saves 3 µs.
- **Counters on request.** The sun mask counts its fallbacks and misses only with `shadows.stats=1`
  (`SHADOW_LOD_STATS`; the guard test sets it): they cost it 9–12 µs with the receiver's levels.
- **`shadows.blend`** (`--shadow-blend X`, 0.01 to 1, default 0.5): the coarse level's share rises
  over that part of each level's step, around its middle (`shadowBlendShare`), one level alone on
  either side. The requests follow it (`receiverLevels`: a level as the fine one below L + 1/2 +
  band/2, as the coarse one above L - 1/2 - band/2); the share starts twice `SHADOW_LEVEL_SLACK` past
  the band's start and ends at its end, continuous at any band (host test
  `the_blend_band_keeps_the_level_continuous`).

The guard test at three bands (640x480; no fallbacks, misses or unbacked pages in any; pages
requested, jumps of the picked texel over a quarter octave):

| sweep | legacy | band 1 | 0.5 | 0.25 |
|---|---|---|---|---|
| zoom, bias 0 | 592, 40,040 | 542, 371 | 420, 663 | 378, 52,508 |
| field of view, bias 0 | 682, 65,104 | 589, 0 | 470, 250 | 411, 65 |
| pan, bias 0 | 730, 8,890 | 635, 0 | 508, 0 | 453, 0 |
| zoom, bias -1.2 | 592, 40,040 | 646, 27,381 | 568, 29,186 | 554, 26,656 |
| pan, bias -1.2 | 730, 8,890 | 833, 3,021 | 795, 2,576 | 770, 2,412 |

At 0.25 a 4% zoom step crosses most of a band (a quarter of a level, 19% of zoom): the zoom's jumps
exceed the legacy selector's.

GPU time (as above: 1920x1080, 600 frames, RTX 3060 Ti; master, the legacy selector, the receiver at
bands 1, 0.5, 0.25, twice in that order, the rounds within 2% of each other but live-fox, a live
battle, whose passes moved up to 30% between rounds; its casters' vertices are counts and repeat;
load average about 5 during the runs):

| scene | pass | master | legacy | band 1 | 0.5 | 0.25 |
|---|---|---|---|---|---|---|
| orbit | `sun mask` | 163 µs | 179 µs | 208 µs | 207 µs | 205 µs |
| | `water` | 91 µs | 94 µs | 105 µs | 106 µs | 104 µs |
| | total | 1.98 ms | 2.01 ms | 2.05 ms | 2.07 ms | 2.04 ms |
| overview | `sun mask` | 157 µs | 181 µs | 179 µs | 179 µs | 179 µs |
| | total | 1.84 ms | 1.86 ms | 1.87 ms | 1.87 ms | 1.87 ms |
| army-fox | `shadows` | 96 µs | 96 µs | 100 µs | 97 µs | 96 µs |
| | `sun mask` | 233 µs | 250 µs | 279 µs | 275 µs | 276 µs |
| | total | 2.37 ms | 2.39 ms | 2.43 ms | 2.42 ms | 2.42 ms |
| live-fox | casters' vertices | 1,451,772 | 1,451,772 | 2,229,624 | 1,501,092 | 1,451,772 |

- The receiver's levels now cost 0.03–0.06 ms a frame over master in orbit, overview and army-fox
  (0.13–0.18 ms before): the sun mask 22–46 µs, the water 5–14 µs.
- The band does not change the sun mask's time: the lookups made are not what it costs. It cuts
  the casters drawn into both levels: live-fox's 54% extra vertices to 3% at 0.5, none at 0.25.
  live-fox alone, three runs each way (band 1, 0.5 alternating; load average 4–8): `shadows`
  220–234 µs at band 1, 158–163 µs at 0.5; its total moves more than that between runs.
- 0.5 is the default: almost no casters drawn twice, at 663 zoom jumps against band 1's 371 (the
  legacy selector's 40,040). The guard test asserts against the legacy selector at 0.5 and
  measures 1 and 0.25.
- The legacy selector's sun mask is still 16–24 µs over master's (the lookup's extra outputs and
  branches; its counters are off now).

### Which backed pages are read; a ceiling on the requests (2026-12-10)

- **`ae-client --bench <scenes> --bench-shadow-pages`** (`bins/ae-client/src/shadow_pages.rs`): a
  diagnostic, not a measurement. With `shadows.stats=1` the history (`shadow_cache.glsl`) keeps, per
  level, the pages backed this frame and the dirty among them (`shadow_allocate.comp`), the backed
  pages the sun mask's lookups read (each lookup's footprint, the soft search's reach included), and
  those under a visible receiver at the level whatever level it picked (`sun_mask.comp`; a bit a
  page each, cleared by `shadow_reset.comp`). The flag copies the history to the host after every
  measured frame and prints the means and the range of the unread share; it saves no record. The
  water's own lookups are not counted, so on a view with water the read pages are a lower bound.
- **What it found** (1280x720, 60 frames, default settings, every count the same in each frame):

  | scene | backed | read | unread: under a receiver that picked another level | under none |
  |---|---|---|---|---|
  | near-fox | 748 | 439 | 180 | 129 |
  | army-fox | 94 | 83 | 11 (all level 1) | 0 |
  | live-fox | 121 | 112 | 9 (all level 1) | 0 |

  Almost every backed page was dirty in every frame (the units' clips play), so an unread page is
  a page of casters drawn for nothing. overview and orbit back no pages (the placeholder units cast
  no page shadows); close and cliffs have no units.
- **The ceiling.** A page column was clipped by the view and below by its ground floor only, so its
  air toward the sun crossed the view over ground out of it and widened its view depths (the level
  of detail asked for finer levels than its receivers pick). `pageGroundRange` (`shadow_reset.comp`)
  now bounds the receivers above as well, a seventh plane: the highest ground under the column's
  footprint at the receivers' heights, or the water level with its waves (4 m, `WAVE_BOUND`), plus
  the tallest unit (`SHADOW_RECEIVER_HEADROOM`, `SHADOW_SOFT_REACH`'s 40 m), the footprint widened
  by that headroom too (a unit's body stands off its feet's ground); each refinement keeps the
  tighter bound. near-fox: 624 pages backed, from 748; the 439 read unchanged, no fallbacks or
  misses; unread 118 under a receiver and 67 under none. army-fox, live-fox and army-model-lights:
  the same counts as without it (their columns have no air in view to cut).
- **`battle2-mech`**: a bench scene as `ae-client --battle2` (the bases across the causeway, both
  bots, the mechs, tick 300, `--battle2`'s camera). The baseline has no record of it yet.
- **GPU time** of the ceiling: with it and without, alternating twice, the second pair compared;
  1280x720, 300 frames, RTX 3060 Ti; "battle2-mech close" is `--camera
  10508,12987,1003,0.780,0.950`:

  | scene | `shadows` | `units pose` | `shadow pages` + `tiles` | total | casters' vertices |
  |---|---|---|---|---|---|
  | near-fox | 146 → 132 µs | 188 → 174 µs | 139 → 126 µs | 1.89 → 1.85 ms | −10.2% |
  | battle2-mech close | 128 → 116 µs | 173 → 138 µs | 82 → 80 µs | 1.63 → 1.58 ms | −10.1% |
  | battle-mech | 381 → 368 µs | 789 → 755 µs | 100 → 102 µs | 2.58 → 2.54 ms | −2.2% |
  | battle2-mech | 461 → 452 µs | 788 → 788 µs | 101 → 108 µs | 2.81 → 2.81 ms | 0 |
  | live-fox | 355 → 361 µs | 544 → 556 µs | 134 → 136 µs | 2.91 → 2.96 ms | 0 |

  `units pose` poses only the rows some view draws, the shadow levels' included, so a unit whose
  bounds touch only dropped pages is neither posed nor drawn. battle-mech's first pair moved
  `shadows` 5 µs and `units pose` 15 µs: part of its second pair is noise. live-fox and
  `battle2-mech` draw the same casters either way; live-fox is CPU-bound and its clocks move its
  passes. `bench-diff` flagged only `units cull` in `battle2-mech` (34.8 → 39.9 µs; the other three
  runs read 39.9–41.0 µs).

### The lookup's levels, the blend's default, coarse pages derived (2026-12-11)

- **The levels a pixel is placed in.** `unitShadowAt` places the receiver in the level it wants
  (`shadowWantLevel`, floor of its level of detail) and walks up only until a level covers its
  footprint; it used to place it in all three and take each one's coverage. `shadowPick` then pairs
  that level with the next.
- **One blocker search a pixel.** In a blend the coarse level takes the hard lookup under the fine
  level's penumbra radius (`shadowPenumbra`'s lit fraction is the hard lookup already).
- **The sun mask's debug build.** `shadows.selector=legacy`, `shadows.lod_view` and `shadows.stats`
  pick `sun_mask_debug.comp`; the default build carries the receiver's lookup only.
- **The caustics** under the water read the units' shadow from the sun mask instead of looking it up
  again at the same ground point.
- **`shadows.blend` defaults to 0.125** (was 0.5): the coarse level's share rises over an eighth of
  each level's step around its middle, one level alone elsewhere. The receiver test asserts the picked
  texel's continuity against the legacy selector at 0.5, where it holds (663 point steps over a quarter
  octave in the zoom against 40,040); at 0.125 the texel jumps more (75,757) but the lit fraction steps
  over 0.25 at 6 point steps against the legacy selector's 48 (worst 0.56 against 0.98), which it
  asserts.
- **Coarse pages derived from the level below** (always, since the options' removal below; then
  `shadows.derive`, default 1, `--shadow-no-derive`).
  A level-1 page is exactly the 2x2 level-0 pages under it (each level's centre snaps to its own
  pages, and all levels share one depth range). `shadow_allocate.comp` decides, level 1 then 2, in
  shared memory: a backed page whose four pages below are each backed or hold no casters is derived
  (`SHADOW_PAGE_DERIVED`, a bit of the entry; slots keep 30 bits). It is dirty when a page below is,
  or when it switches between drawn and derived. The allocation lists the dirty derived pages
  (`derivePages` in the history) and writes their indirect dispatches into `shadows.derived`;
  `shadow_derive.comp` runs a group a page in the `shadow tiles` pass, before the tiles' summary, each
  texel the nearest to the sun of the four below it (an edge can move by half a coarse texel). A pass
  of its own cost about 5 µs with nothing to derive (orbit, lights-200: 8 µs).
  The cull and the raster skip derived pages. `--bench-shadow-pages` counts them.
  - **Why it was needed.** At 1280x720 live-fox's level-1 pages (21, each 256 m across) lie over the
    army: the receivers' level of detail crosses 0.5 400–700 m past the focus, inside it, and a page
    is requested from all the view depths its column could hold. Every live unit dirties its pages,
    so a caster touching one was drawn into level 1 too: 2.61M shadow vertices against level 0
    alone's 1.42M. With derivation all 21 are derived and it draws 1.44M, master's count.
  - **Against drawn pages**, the receiver test's zoom (ground pixels reading level 1): 3 of 575,886
    move over 0.05 at blend 0.125 (worst 0.16), 17 of 690,269 at 0.5 (2 over 0.25). The test
    asserts under one in 10,000 over 0.05. The units' own pixels are not compared.
- **Casters' vertices** (`stats/shadows/vertices`, bench scenes):

  | scene | master | blend 0.5 | blend 0.125 | 0.125, derived |
  |---|---|---|---|---|
  | live-fox 720p | 1.44M | 2.88M | 2.65M | 1.44M |
  | battle2-mech 720p | 2.42M | 4.83M | 3.20M | 2.42M |
  | army-fox 720p | 1.20M | 2.05M | 1.51M | 1.20M |
  | near-fox 720p | 1.13M | | 1.33M | 0.92M |
  | near-fox 1080p | 1.34M | | 1.33M | 1.03M |

  The other scenes at 1080p draw master's counts with any of them.
- **The sun mask's lookup, straight** (`unitShadowAt`, the penumbra path): the full lookup
  (`shadowPenumbra`) runs once, at the first picked level, outside any loop; the coarse level of a
  blend and the fallbacks take the hard lookup in a small loop after it. The receivers' own lookup
  (the water, the units over it) keeps the loop through one call site. Registers (the driver's
  statistics, `VK_KHR_pipeline_executable_properties`): 57, from 64; master's 60. The `sun mask`
  pass, the derived pages in, against master (µs, 720p / 1080p): live-fox 167 → 174 / 247 → 252
  (188 / 300 with the loop), battle2-mech 79 → 83 / 158 → 166 (87 / 173), army-fox 120 → 127 /
  234 → 247 (131 / 258).
- **GPU time** against master, RTX 3060 Ti, two runs each alternating, the better of each compared
  (ms):

  | scene | 720p master | 720p branch | 1080p master | 1080p branch |
  |---|---|---|---|---|
  | live-fox | 2.78 | 2.83 (+1.6%) | 2.92 | 2.88 (−1.3%) |
  | battle2-mech | 2.54 | 2.53 (−0.3%) | 3.33 | 3.35 (+0.4%) |
  | army-fox | 1.63 | 1.65 (+1.2%) | 2.37 | 2.39 (+0.7%) |
  | near-fox | 1.76 | 1.72 (−2.1%) | 2.69 | 2.67 (−0.6%) |
  | orbit | 1.21 | 1.23 (+1.2%) | 1.99 | 2.01 (+1.2%) |
  | water-overview | 1.76 | 1.77 (+0.7%) | 2.86 | 2.87 (+0.5%) |
  | water-close | 1.73 | 1.70 (−1.3%) | 2.81 | 2.74 (−2.4%) |
  | lights-200 | 1.38 | 1.39 (+0.9%) | 2.25 | 2.26 (+0.4%) |

  What is left over master: `shadow pages` 1–16 µs (live-fox's 16 µs at 720p), `sun mask` 2–14 µs,
  `shadow tiles` 4–10 µs (the derived pages and their tiles). `water` reads 18–43 µs more in the
  water scenes, inside totals that match master's or beat them (the caustics read the sun mask).
  Before the straight lookup and the merged pass, live-fox measured +6–8% in three benchmarks, its
  untouched passes (`units pose`, `terrain`, `depth prepass`) about 7% slower too: its clocks; they
  now read as master's.
- **Options removed before the merge** (d463b0a): `shadows.selector` (the legacy selector, its
  requests in `shadow_reset.comp` and its lookup), `shadows.lod_bias`, `shadows.level`,
  `shadows.lod_view` and `shadows.derive`, with `--shadow-selector`, `--shadow-lod-bias`,
  `--shadow-level`, `--shadow-lod-view` and `--shadow-no-derive`. The coarse pages are always
  derived. `shadows.blend` (`--shadow-blend`) and `shadows.stats` (`--bench-shadow-pages`) stay;
  with the stats the sun mask's debug build also writes each pixel's level shares into
  `sun mask.levels` (the receiver test's probe, which the LOD view's tint was; nothing shades with
  it). `CascadeUniforms::lod`'s z is 0 and `SHADOW_LOD_STATS` is the mode's only bit.
  - The receiver test asserts against the legacy selector's numbers measured on its scene before
    the removal (zoom 40,040 texel jumps, 48 lit steps over 0.25, worst 0.981; field of view
    65,104, 26, 0.996; pan 8,890, 141, 1.0); its own numbers are unchanged. The bias sweeps, the
    forced level's check and the derived-against-drawn comparison went with their settings; the
    test now checks that the zoom derives level-1 pages (725 over its frames). `units_cast_shadows`
    renders at 1280x960 (level 0 at the focus) instead of biasing a 320x240 view two levels finer:
    93 points deep in A's shadow, all a quarter darker or more.
  - The eight shadow GPU tests pass; the module's host tests and clippy are clean.
- **Before the merge** (2026-12-11, at 262b047, the same runs): totals against master −2.0% to +1.0%
  in every scene but live-fox, +3.6% at 720p and +3.1% at 1080p (+1.6% and −1.3% the run before).
  `ae-tool bench-diff` (master's run against the branch's, each of the four pairs) exits 1 on
  `shadow pages` (+10–21%: army-fox, battle2-mech, live-fox, near-fox, lights-200, water-overview)
  and `shadow tiles` (+18–29%: the derived pages built there) in every pair; `units cull` in
  battle2-mech (+27%, +33%) and `water` in orbit (+10%, +11%) in one pair of two each.
- **Full GPU suites** (2026-12-11, at fbe8ff0): `--test gpu` 19 of 19; `--test skirmish` 65 of 69,
  the four `m16_baseline_*` frame pins failing, as they fail on master (5fcbe89, its own hashes
  differing from the pins too); no validation messages.

## TODO (open, not a priority now)

- **Render scale and sharpening** (§ RG12, Built):
  - The game's material samplers get no mip LOD bias for the render scale (NIS's guide:
    `log2(internal / output)`), so upscaled textures sample coarser mips. The module would need
    the scale at declare time.
  - The cost of `upscale`, `downscale` and `sharpen` is not measured (`bench-diff`, with the
    user's consent). `ae-client --bench` takes no render scale yet.
  - NVScaler's workgroup is NVIDIA's (128 threads; the SDK picks 256 for AMD and Intel).
  - NVScaler darkens small dark units on bright ground even at its lowest sharpness (0.9% of the
    battle's unit pixels near black at render scale 0.67, none native; § RG12, Built). An
    upscaler that clamps to its neighbourhood (FSR 1's EASU clamps to the 2×2 texels' range) would
    not.
  - The units' level of detail follows the internal size (`client/skirmish/src/units.rs` sizes
    units in the frame's pixels), the terrain's the output's. Render scale 2 picks finer unit
    levels and 0.5 coarser ones.
  - The render scale is fixed for the run; there is no in-game setting.

- **Shadow levels** (§ Shadow levels follow the receiver):
  - The sun mask is 2–14 µs over master's (§ The lookup's levels): the level of detail and the
    coverage before the lookup.
  - `shadow pages` is up to 16 µs over master's in live-fox at 720p (the allocation's derivation
    and lists).
  - Derived pages are compared with drawn ones on the ground only; the units' own pixels are not.
  - The requests are analytic (a page column's view depths, between its ground floor and its
    ceiling), not from the depth buffer: `shadow pages` runs before the depth prepass, which needs
    the poses the casters' cull queues. Depth-driven requests would need the allocation, the
    casters' cull and their draw after the prepass. With the ceiling they would drop at most 30%
    of near-fox's backed pages and 7–12% of the army views' (§ Which backed pages are read),
    nearly all pages under a receiver that picks another level, not hidden ones.
  - `SHADOW_RECEIVER_HEADROOM` is 40 m for every unit; the units' tallest class would tighten the
    ceiling.
  - `--bench-shadow-pages` keeps its counts in the history in every frame (a few atomics in the
    allocation, a bitmap cleared in the reset); their cost with the stats off is not measured.
  - The look depends on the resolution (a 320x240 view reads level 2 at the focus, a 1080p one
    about level 0); there is no bias setting since the options' removal.

- **MSAA left** (§ MSAA on the visibility buffer):
  - the water, the overlay's units and the particles draw at one sample, so shorelines stay
    jagged;
  - the unit-shadow mask is read at sample 0, so an edge sample can take its neighbour's shadow;
  - `visibility.samples` is full size (about 100 MB at 1080p 4x): store only the edge samples;
  - interior pixels shade at sample 0's position, not the pixel centre;
  - `ae-client` does not check the device's supported sample counts;
  - time 1x against 2x, 4x and 8x, and check units close up.

- **Thread pools and serial work.** Measured above (§ Parallel sections and thread pools
  measured, and § What grows). Left, in order:
  - context rebuilds after every terrain repair: a repair bumps the hierarchy version and drops
    every cached context (in `--battle2`'s last window 3.8 of the 5.0 contexts missing a tick,
    most of its 0.7 ms a tick of context builds);
    keeping the contexts a repair cannot change would change behaviour (when stages get theirs);
  - `contexts_attached` resets every unit's `last_region` whenever a command is touched, which
    with 1,000 live commands is most ticks; narrowing it to the commands' units changes
    behaviour;
  - the serial steps left in `contexts` and `statuses` are each a pass over every `Unit` (60-90
    µs) and per-command work: counts kept as units change would replace the passes;
  - the hierarchy install's 4-7 ms spike (purge 1.2 ms, routes 1.0, crowd 0.6, slots 0.5);
  - `sort_seen`'s 18,000 `emit` host calls a tick (about 0.7 ms): an `emit` of a slice (an ABI
    addition);
  - stream systems run as one job (one worker holds the frame): the stream pass's `view_rows`
    and `view_bones` would need per-range frame writes (an ABI change);
  - the `Par` pool (`sim-par-*`, N threads) is not the crew (`sim-worker-*`): when a host
    system hands it work (nav's step, the ground samplers since item 26 of § Ground service,
    uprightness and unit volumes), the sim thread sleeps while the crew's helpers run the layer's module systems
    beside it, up to 2N − 1 busy threads for an N-worker world (layer 5: the 4 samplers' threads
    beside `scan`, `craters` and `judge`). Measured only on 24 cores, where it costs nothing; on
    about N cores it would oversubscribe. The fix: the crew takes native jobs (work ranges, as
    for module systems) and nav, the sensors and the samplers run on it;
  - the field cache at its cap (2,048) in long fights: 16,228 fields dropped (evictions and
    repair purges together) against 15,221 field jobs in `--battle2`'s last window, so most
    builds replace an evicted field; a larger cap costs memory, and each eviction scans every
    field;
  - the client's default workers (half the cores up to 8): 12 saved 6% of the fight's tick for
    15% more CPU; decide after the work on one thread shrinks;
  - one thread budget for the crew and nav (and the crew's spin), for machines with fewer cores;
  - a width tuner per site only where a section turns out not to scale.

  Decided against: hierarchy repairs on `sim-par` instead of scoped threads. They run on nav's
  job workers during the tick, so their pieces would queue ahead of the tick's own sections;
  starting the threads costs about 0.04 ms a tick.
- **`host(spatial)` has no reader in Skirmish.** It rebuilds its grid every tick (0.13 ms at
  10,000 units). Drop it from Skirmish's schedule, or use it for `nearest_enemy`.
- **Remove or improve the lesser water tiers.** Only `full` looks good (2026-12-07, battle2 at
  300-2,785 m). `m7` is milky, with its own constants, and ignores the map's look. `refract` (and
  `reflect`) shade with `water.frag`'s eight analytic sine trains, which beat into regular rings
  in the sun's path from 800 m. Either drop them (and `--water-quality`'s values, the bench
  scenes' `m7` default, the tests that pin them) or bring them to `full`'s look: the map's
  look, the prototype's normal composition, detail octaves instead of the trains.
- **Sim module hot reload** (not built; dev and single-player only, as the catalogue's: in
  lockstep every player would have to swap at the same tick with the same bytes). A client module
  reload never touches the sim: the new instance's render world fills at the next stream. For
  the sim guest (`games/skirmish`) there are two ways; keeping the memory first, the copy later
  with saves:
  - **Keep the memory, swap the code.** The sim's memory is shared, made by the host and imported
    by every worker instance (`env.memory`): the module's part (static data, stack, libc's
    `sbrk` region) up to `module_pages`, then the page pool (`GuestSpace`). A new module
    instantiates over the same memory.
    - Kept as they are: the columns (pool pages; the entities, archetypes and rows are
      `ae_ecs`'s, on the host), the entity ids, the tick and the host's ranges.
    - Reset, as the old build's: the module's part, zeroed before the new module instantiates
      (a threaded module initialises its data once, behind a flag in that data, so the old flag
      would skip the new data); the new build's initial memory must still fit under
      `module_pages`. The guest heap's pool pages, freed together (`GuestPages` knows them):
      dlmalloc's state is in the old statics. This holds only while the guest keeps no state on
      its heap across ticks, which nothing checks; what its constructors build, they build
      again.
    - Lost: the unit scripts. A script is a suspended `async fn` in the slot arena whose state
      machine and drop function are the old build's (`script.rs`: the arena "loads only into the
      same module build"). The arena is zeroed and every unit's script starts again; the drops
      run with the old code first, or are skipped, the heap being freed anyway.
    - Checked first, refused otherwise: every existing component keeps its id, size and layout
      in the new schema. A new component starts as an empty column; systems, the schedule,
      events and stream systems may change (the layers follow the new schema).
    - Cost: one instantiation a worker, whatever the number of units.
  - **A new sim, the entities copied.** Build a runtime from the new module, copy every entity's
    components into it by the schema (ids, sizes, the digest layout: no game code), keep the
    entity ids (orders and the client's selection carry them), and retire the old one at a tick
    boundary. It allows a changed schema through a migration step, costs a copy of every column,
    and is the core of saves (none exist yet). The scripts start again here too.
- **Client module reload gaps** ("Client module hot reload keeps the scene"):
  - With the sim paused, a reload shows no units until it resumes: only a tick streams into the
    new instance's render world.
  - A new instance that loads but fails `declare` has already replaced the old one, which
    `SceneApp::declare` destroyed: the scene stops instead of keeping the running module, as the
    watcher's doc says it does.
  - The executor's `external_states` keeps the old instance's identities after a reload (a few
    dozen entries each): nothing removes an external's state when its object is destroyed.
- **The device loss of 2026-12-07** ("Device loss names the passes in flight"): not found. Its
  next occurrence prints the passes in flight; a full-scale run under `AE_VK_GPU_AV=1` should
  name the shader and the index. Suspects: `resolveModel`'s chain of unchecked indices (visibility
  texel, row, class, command, draw record, material, texture slot) and the sun mask's passes.
- **Device-loss recovery** is not built: a loss ends the render thread. Recreating the device
  would replay the same frame and fault again for a bug like the one above; it is worth having
  only for losses the engine does not cause (driver resets).
- **Checkpoints outside the window.** Headless captures and tests report a loss without the
  passes (only the render thread prints them).
- **What per-draw profiling costs.** With the user's consent for a bench: the same scene's
  `pass/*` at `ProfileLevel::Passes` against `Draws` (each pass's time and the sum of its
  shaders'), to know how far F8's numbers sit above the bench's.
- **Soft shadows** ("Soft shadows: a sun disc for the hills and the units"):
  - The sun mask (screen-space PCSS, "Depth prepass and visibility buffer" above) costs about
    what master's per-pixel soft lookup did: 0.50 ms near (mask 0.24, blur 0.27). Not built:
    - Half resolution for the mask and its blur, upsampled by depth in the terrain's and the
      units' shading (the particles' composite does the same): about 0.3 ms near estimated from
      the breakdown; the risk is units a few pixels across and contact shadows.
    - One blocker search for each 2x2 pixels, the hard lookup kept per pixel (the search is
      0.10 ms near), and fewer blur taps (5 a side: B, −19% of the blur near).
    - Skipping the blur's tiles with no penumbra: at most part of its 0.064 ms floor.
    - The water's surface is not in the prepass's depth, so it keeps its own lookup: the hard
      one (no search), on water pixels only. The particles receive no unit shadow.
  - `units models prepass` is bound by triangles, not vertices: 10.30M vertex invocations and
    3.43M triangles in 0.971 ms at far (`--battle2`), 0.28 ns a triangle, against 0.26 for the
    indexed `units models mirror` with half the invocations. About 10 triangles a covered pixel
    when zoomed out: the 2 px error rule keeps mechs a few pixels across near 340 triangles.
    `--unit-lod-budget` (above) is the lever; an indexed prepass with `gl_PrimitiveID` would
    save about 7%.
  - With a point sun the module could leave `shadow tiles` undeclared (5 µs at the timer's floor).
  - Close up, a penumbra wider than 8 texels of the finest level is cut to it. Filtering it on the
    coarser level whose texels fit (the coarse levels' interior pages, pruned today when the pool
    fits) would keep it.
  - One angle serves the hills and the units; at 10 degrees a hill whose shadow reaches 300 m over
    flat ground (the sun 42 degrees up) has a penumbra some 100 m wide there, and at 30 degrees a
    mesa's shadow is mostly penumbra. Separate angles would let the terrain stay sharper.
  - The bake's cost is not measured: the whole map's, in one dispatch on the first frame and after
    an edit that moves the highest point, and an edit's. If the whole map's shows as a hitch, it
    could be spread over frames or skip ground with the pyramid's maxima. The 8 bytes a corner
    could be 4 (lit and umbra as 16 bits over the map's height range).
  - No test holds the fade never to fall along a shadow since the CPU bake's went.
  - The whole map bakes again whenever the host marks the module's state fresh, which it does
    when any `State` or `Upload` resource is made: the first frame, and a redeclare that remakes
    one (none of the module's is sized by the window, so a resize should not; not checked by a
    run).
  - `SHADOW_SOFT_REACH` is a constant; the tallest caster's height would bound the search.

- **Skirmish monsters** ("Skirmish monsters: a second faction"):
  - The left-arm aim and the weapon's direction have not been looked at close up. The aim test
    scores the monsters' aims with the mechs' (count the monsters' apart to know they are covered).
  - `the_games_models_pack_within_their_bounds` holds every model to the monsters' 4e-3 posed
    bound; a bound per model would keep the mechs' 1.5e-3.
  - Check `MONSTER_GAITS` on running units (feet sliding or not). The same measure gives the
    mechs 0.09 to 0.15, under their `MECH_GAITS` (0.139 to 0.327).
  - The monsters reach past their radius (the Frog twice); look at a packed group.
  - Bench: `battle-mech` and the `-fox` scenes now carry monsters and eight looks, so they are not
    comparable with the committed baseline; not run.

- **Unit levels of detail** (prototype above, the ladder in "Unit levels of detail: a ladder to
  40 triangles"; measured there):
  - Choose the triangle budget's default (`--unit-lod-budget`, 0 now) by eye: 1 saves about
    1.1 ms at 700 m in `battle-mech`, but forces 40-triangle mechs up to about 9 px across.
  - `units pose` (1.0–2.0 ms in `battle-mech`, noisy run to run) is now the largest unit cost.
  - Add a close Fox scene (a camera at about 100 m) for the intermediate levels and the
    switching, and check the 2 px default there (4 px looked as good in the user's view).
  - The shadow casters need only positions: they could draw the simplifier's own index list
    over the shared vertices (level 3: 114 vertices, not 216), which is about 35 µs of
    `army-fox`'s shadows.
  - Corners with no wedge (0.2–23% a level on the mechs) still take the nearest point's
    attributes, but their UVs come from their triangle's texture island ("one texture island a
    triangle"). A coarse triangle over several islands still stretches its one island's texture;
    splitting such triangles at the seams, or baking a texture per level, is untried. Of the
    wedge-copied corners, 0–1.1% differ from the old nearest-point sample by more than 15° or
    0.01 UV; which side is right was not checked.
  - Errors are measured at the rest pose. Running clips move the legs, so the real error is
    larger.
- **Unit triangles** ("Unit vertex work: meshlets estimated, the passes counted"): the units'
  and shadows' passes are bound by primitives (about 4.6 billion a second, 0.1 fragment a
  triangle at 700 m). Cut triangles: choose the triangle budget's default, or pick levels by
  triangles a pixel. Measured levers ("Unit triangles: back faces, vertex outputs, the shadow
  casters measured"): back-face culling (built, the open pieces two-sided: 700 m −0.24 ms, 3,600 m unchanged), fewer vertex outputs (−20% camera
  at 700 m), a tighter test for casters outside the view (33% of the shadows' model triangles at
  700 m; to revisit with the shadows' camera).
- **Unit vertices** ("Unit vertices: one stream per attribute, packed"; frame time unchanged,
  memory 60% less). Positions relative to each
  primitive's box (unorm16, or f16 about its centre) would cut their error 2 to 20 times if f16
  ever shows.
  - There is no hysteresis: a unit at a threshold may switch levels from frame to frame, and each
    switch redraws its cached shadow pages. A panning camera changes the level of every unit
    entering or leaving the view.
  - The L key tints the terrain's LOD and the units' levels together.
- **Measure the effects in the fight.** Each stream pass takes the `fx` channel's lock, asks
  `cover` for the tick's sends and the lasting effects, and copies the buffer in and out; the
  module copies it each frame and starts a burst per layer (a flash is 2 particles, an impact 18, an
  explosion about 90 and a light). Measure the stream, the lock's waits and the frame in `--battle`
  against `1623e30`, with the user's consent.

- **Re-record the baselines** (2026-12-04): the fox scenes are measured against `53ba988` (§
  Animation redesign), but `bench/results/baseline/` still holds the fox scenes from before the
  client module (with `cpu_anim_pack`, which no run reports now); re-record them with the user's
  consent.
- **A culled unit's custom bones**: the pose runs for the rows the cull keeps, and the cull uses
  the clip frame's sphere (the turned sphere was removed), so a head turned far outside it could
  be culled while visible. Not seen on the fox; check on a model with long custom chains.
- **The custom-record pool** is shared by all units and holds 2 records per unit of capacity (at
  least 16); once it is full, further custom bones get no record and pose from their clips. Size
  it from the content, or grow it.
- **The module's unit feed on the render thread**: 3.3 ms of `cpu_frame` on each new tick at
  16,655 posed foxes (`build` 17%, `pack_slot` 16%, `pose` 14%, `read` 14%, `record` 14%;
  measured before the animation redesign, which replaced `pack_slot` and `pose`),
  where the native packer ran off the render thread. Next: skip rows that did not change, or
  pack on a second module instance beside the render thread.
- **The module's passes cost more than master's identical shaders** (measured above):
  tonemap +4 µs, scar terrain +29 µs, scorched particles +1 ms, scorched terrain about +0.45
  ms at master's band. Compare a pass's inputs and state with master's under a GPU profiler
  (Nsight: memory heaps of the `Upload` buffers, formats, barriers).
- **Zoomed out, the foxes are drawn again by the shadows and the reflection** (2026-12-02;
  `army-fox`, 10,000 posed foxes, 2560×1440, full water, RTX 3060 Ti; only the camera's
  distance changed). `gpu_total` 7.2 ms at 1,700 m, 9.2 ms at 2.5–5 km, 10.6–11.1 ms from
  10 km to the 40,960 m limit (the window: 144 fps, capped, against about 100). The main
  `units` pass is flat (2.6 ms) and `terrain` falls (1.0 → 0.47 ms); two passes grow:
  - `units reflect` 3 µs → 2.4 ms from 10 km: the mirror cull's screen box
    (`units_mirror_cull.glsl`, widened by `REFLECT_SHIFT`, a fraction of the screen) spans
    kilometres of map, reaches the river, and keeps every fox on land. Done for the mechs
    (2026-12-05: water tiles, "Mechs in the battle" above).
  - `shadows` 1.8 → 3.7 ms from 2.5 km: probably the whole disc (680 m) falling inside all
    three cascades (`shadows.rs` `cascades`, nested about the focus and scaled with it), so
    every fox is drawn three times (not yet checked against the cascades' sizes). Next: draw a
    fox only into the cascades where it covers a few texels.
  - The 2.6 ms of `units` at any distance: a distance LOD for the fox (a reduced mesh or the
    dart) would cut it.
- **Seen in `ae-client --battle2`** (2026-12-06, the user's run: both bots, the bases on either
  side of the causeway over the water map's river; screenshots, no captures kept):
  - **Units' shadows flicker when zoomed out**, most on the units along the river bank. The
    diagnosis (branch `fix/shadow-flicker`, not merged: captures of the `--battle2` scene with
    shadows on, off and on again, the cascades' focus or the units' view point drifted with the
    image held, the receivers' cascade as LOD colours) found four causes:
    1. **The soft shadows' tap noise re-rolled at each snap of a cascade's origin.** Fixed:
       `shadowSoft` took the noise from the quarter texel's place in the level, and the origins
       snap a page (64 texels) at a time as the camera moves, so every penumbra on a level changed
       in one frame. At 683 m that was about 11,173 pixels every 64 m of panning; the noise is now
       an integer hash of the quarter texel's place in the world (the diagnosis's counts with its
       prototype, which the fix ports unchanged: 6 pixels at 683 m, 649 → 0 at 1,600 m; their
       capture size and frames are not recorded). `soft_shadow_noise_holds_as_the_cascades_snap` holds it (320×240, two tall
       darts): a 2 mm step across the finest cascade's snap changes 18 of 481 penumbra pixels, the
       same step beside it 21 (before the fix, 214 of 472 across it). The four M16 baseline
       frames are re-pinned (with a point sun they match before and after bit for bit), under
       driver 620.85.2, on which the gate had been skipping as an unknown device (it drew the old
       hashes bit for bit).
    2. **A wheel notch jumped across the cascades' fade.** Fixed: a notch multiplied the
       distance by 0.88 at once, 0.18 of an octave against the finest cascades' 0.1-octave fade
       (`shadows.rs` `cascades`), so one notch could switch every shadow's texel size, and the
       units' minimum-size enlargement, in one frame. The wheel now aims a distance and the
       camera glides there (`ae-client`'s `Zoom`: the logarithm closes by a factor e every 0.1 s
       of frame time; one notch moves 0.03 octave in a 60 fps frame). A fast spin still moves more
       than 0.1 octave in a frame: four notches in one 60 fps frame, or a steady spin of more
       than a notch every two frames.
    3. **The shadows resize with the units' minimum-size enlargement when zoomed out.** Open:
       to be decided with the shadows' cost.
    4. **Moving casters alias at the coarse cascades' texels with the sim running.** Open; the
       user reports this as their case, which 1 and 2 leave open.
  - **Two groups stopped on the shores and do not move** (not even trying), by their looks one
    of mechs and one of monsters, each of several hundred units of every kind (not only the
    amphibious ones), standing on the sand at the water's edge while the rest of their army
    went on. **Cause found and fixed** ("The lake's banks ramp from the smooth shoreline"
    above): the lake's banks carried per-cell height noise from the shoreline's jitter, a belt
    of sand no profile could cross; units pushed onto it were on no passable cell, and every
    order failed (unreachable). In `battle2_census` (10,000 a side, both bots) unreachable
    agents at tick 6,000 went from 1,023 / 1,786 (allyteam 0 / 1) to 3 / 11. Open:
    - The causeway-end wedges: the road keeps the natural ground's height above the lowered
      bank, about 170 impassable cells at the causeway's two ends, where about 15 units still
      strand (the diagnosis's prototype to tick 17,100).
    - The jagged rim: bank cells beside water that the jitter pushed past the ramp's foot are
      too steep for amphibious units and hovercraft to step into the water from.
  - **The particles' coloured shadows were blocky, already at a moderate zoom, and vanished when
    zoomed out.** Blocky at `--camera 10507,12901,683,0.793,0.802` (683 m; the HUD showed an
    error target of 2.00 px): a smoke column over the causeway cast a shadow of a few large,
    hard-edged rectangles. Further out the rectangles grew, then the coloured shadow was gone.
    Fixed on 2026-12-06 (`10e9ff3`); open below.
    - The coloured map is 384² texels a cascade (`COLOR_HEIGHT`) against the depth pool's
      2,048² (`LEVEL_TEXELS`): 5.3 times coarser in every cascade. At 683 m (16:9) the
      cascades' radii are 1,024, 2,048 and 4,096 m, so the coloured texels are 5.3, 10.7 and
      21.3 m; at 2000 m, 10.7 to 42.7 m; at 4000 m, 21.3 to 85.3 m.
    - Cause of the blocks (diagnosis branch `fix/particle-shadows`, debug modes, at full scale):
      receivers at 683 m read level 0. Alpha, one sunward depth a texel in a target cleared to
      0, was filtered bilinearly: a covered texel's depth blended with the empty texels' 0
      fell below the receiver almost exactly at the covered texel's centre, and against the
      2 m ramp (of an 8,592 m depth range) the cut was a step on the texel grid. The max of
      the four texels instead (one gather) gave the same shadow with soft edges.
    - Cause of the vanishing: puffs narrower than a texel missed the texels' centres (at
      2000 m, 1,582 fragments for 1,337 casters over 3 cascades; 370 at 4000 m); the bilinear
      cut needed a whole 2x2 footprint covered; and the depth test at the receiver's own depth
      rejected ground within the footprint that lies metres above a low puff's stored depth
      (ground depth changes about 1 m a metre across the light map). Half floats near 0.5
      also stepped by 2.1 m (683 m) to 8.1 m (4000 m), at the scale of the 2 m ramp.
    - The fix (`shadowTint` in `unit_shadows.glsl`, `particles_shadow.*`; "Particles' coloured
      shadows" above): rgb bilinear; alpha gathered over the same four texels, each compared
      with the receiver's plane carried to that texel's centre (the slope-corrected test, exact
      for a planar receiver: a puff buried 0.5 m under flat ground still tints nothing);
      alpha stored less 0.5 (about 0.13 m steps at the focus); a puff under a texel's radius
      splatted as a tent a texel wide each way, its optical depth times its area kept, the
      same total darkening at any position against the grid (the faint smudges the user
      chose over an explicit fade). Water particles (bubbles, splash, bow spray, water
      columns) still cast.
    - Checked at full scale (`ae-client --battle2`, 10,000 a side, 1280x720 captures with
      `--gpu-profile`, master's module against the branch's through `--client-module`; ticks
      1,700 then 4 s streamed, unless noted), each against a module with the coloured lookup
      off (the tick-16,945 row against master's frame directly):

      | view | `particle shadows` fragments a frame, master → branch | what changes |
      |---|---|---|
      | 683 m | 5,709 → 14.8k | the hard-edged rectangles beside the west column (a notched block) are soft blobs of the same extent |
      | 683 m, tick 16,945 (the user's moment, HUD 09:24; 12 frames, no streaming) | 1,602 → 5,307 | the stepped, hard-edged rectangles beside the west column are one soft blob; the east column's shadow softens too |
      | 2000 m | 1,214 → 13.6k | master casts no coloured shadow; the branch, soft smudges beside both columns and fainter ones on the banks, the same extent as the diagnosis's prototype (a flat colour texel of tolerance) |
      | 4000 m | 248 → 13.7k | no smudge told apart from the units' between-run noise, on master or the branch |
      | 28 m (tick 1,541, 6 s streamed) | 2.74M → 2.76M | no visible change |

      Medians over the captured frames (`--gpu-profile`). Images compared as the lit frame over
      the frame with the coloured lookup off; units move a little between runs, so single
      pixels differ in every pair.
    - Test `particle_shadows_ramp_across_texels_and_keep_small_puffs` (skirmish GPU tests): a
      puff 1.5 texels in radius steps by at most 0.02 of its 0.11 darkening between
      neighbouring pixels (master: the whole 0.11 in one step); puffs of 0.4 texel's radius at
      six phases across a texel each leave a smudge, summed darkening 5.2 to 6.5 (master:
      none). `particles_cast_coloured_shadows` passes unchanged (80 and 77 pixels of its smoke
      frames differ from master's by 1 or 2 codes, at the shadows' edges); the M16 frames'
      hashes on this machine are master's.
    - Open:
      - The pass draws more fragments (the table above): every puff now covers at least a
        texel each way in each of the three cascades. Its time and the receivers' cost of the
        extra gather are not measured.
      - A cascade picked per puff size (option B: puffs drawn only into the cascades where
        they cover a few texels), pending the 28 m view's measured cost (the pass draws every
        live smoke particle into all three cascades, "Low fps zoomed right in" below).
      - Finer colour texels (option C) if the 5.3 m soft blobs at 683 m look too coarse.
      - Puffs at the ground: the plane is carried from the receiver's biased depth (the
        normal offset, about `1.5 / nl.z + 1` depth texels toward the sun: 3 m on flat ground
        at 683 m, 6.5 m at 2000 m, level 0), so a puff whose top lies less than that above the
        ground tints nothing, and a tent's centre depth stored up to a texel up-slope can
        miss that lobe. Not seen in the checks above (2000 m matched the prototype with a
        flat texel of tolerance); every puff in the test is 10 m up.
  - **High GPU load, 80 fps, at the same camera** (`--camera 10507,12901,683,0.793,0.802`;
    match time 9:25, tick 16,945, 6,720 units, the sim paused, v-sync on, HDR10, a 3809×1539
    window, 1.59 times 2560×1440's pixels). The view: the two armies packed along the
    causeway, a line each side of an empty gap where they fight, water over most of the
    screen. The user's toggles in the window (frame rates as shown, v-sync on, so a rate near
    the display's refresh may be capped):
    - H (shadows off): 80 → 140 fps, 12.5 → 7.1 ms a frame: the shadows cost at least 5.4 ms.
    - O (water surface off): 80 → 94 fps, 12.5 → 10.6 ms: the water costs about 1.9 ms.

    No per-pass timings then: the client had none in a window (F8 and P give them now, "GPU
    profiling in the window" above), and no bench scene holds this view. Candidates, none
    checked:
    - The units' reflection: every unit on the causeway is beside water, so the water tiles
      that cut `units reflect` for the mechs in `--battle` keep all of them here, and each is
      drawn a second time.
    - The units' shadows (the toggle says they are most of it): at 683 m the finest cascade's
      radius is 1,024 m, so every unit in view is drawn into the shadow pages. Counted since
      (2026-12-06, `fix/shadow-cost`'s temporary counters; this camera and a 300 m one,
      `--camera 10507,12901,300,0.793,0.802`, after 16,945 ticks of
      `--battle2 --units 10000`, 3809×1539 captures; the counters' 300 m view is the 683 m
      capture's camera moved, 60 frames on): not into all three cascades, as guessed
      here before. At 683 m only cascade 0 gets model casters (cascades 1 and 2 drew only the
      darts' 70,680 vertices); at 300 m cascade 1 gets a few too (270,825 model vertices
      against cascade 0's 6.20 million); the diagnosis found cascade 0 only at 1,400 m. From
      2.5 km out (the foxes' case, "Zoomed out, the foxes are drawn again by the shadows"
      above) it is unchecked. With a sun disc (default 10°) the receivers' soft lookup
      searches too; `--sun-angle 0` would split the two. Trimmed since, the image unchanged:
      - `water underwater` multiplied its caustic's hill and unit shadow lookups by
        `resolved`, which is 0 where the web is finer than a pixel. Its factors that need no
        lookup now come first, and the lookups and the web's two fetches run only where none
        is 0: the pass's `unitShadowAt` calls fell from 2,820,334 to 0 at 683 m and from
        4,238,347 to 663,735 at 300 m.
      - The darts' shadow draw ran once a cascade for every row, also into cascades with no
        page to draw (the darts write only to backed dirty pages). It is indirect now, its
        instances set by `shadow_allocate.comp` (0 for a cascade without such a page):
        `shadow darts` fell from 212.0k vertex invocations to 70.7k at 683 m (cascades 1
        and 2 skipped) and to 141.4k at 300 m (cascade 2). The models' casters were
        indirect already, counted only for casters touching such a page.
      - The captures before and after (`--gpu-profile`, the counts above from its table and
        the counters): equal but for 68 pixels at 683 m and 8 at 300 m, one level of one
        channel apart, in the smoke over the causeway; two captures of the same build differ
        the same way there (60 and 476 pixels). With `--no-particles` both pairs are
        byte-identical.

      Open: the receivers' soft search over the packed armies (12.6 million `unitShadowAt`
      calls on 5.86 million pixels at 683 m before the trim, 2.82 million of them
      underwater's); the casters' level, picked by the camera's error rather than the
      cascade's texels; caching the pages of posed casters (an animated caster marks its pages
      dirty every frame, `shadow_mark.comp`); and the units' reflection (above).
    - The units themselves at full model in a 683 m view (error target 2 px), and the water's
      tier over most of a large window.
    - Next: a bench scene from `--battle2` (the armies on the causeway, this camera), then
      `pass/*` against `battle-mech`, to split the shadows' 5.4 ms between `shadow pages`,
      `shadows`, `shadow tiles` and the receivers' lookups.
  - **Low fps zoomed right in, too**: 64 fps (15.6 ms) at
    `--camera 10537,13092,28,0.648,0.874` (28 m; match time 0:58, tick 1,721, 20,618 units,
    the sim paused, v-sync off, HDR10, a 3089×1546 window). The view: a few mechs, the
    causeway's ground and a smoke column with fire that covers most of the screen. The frame
    should be cheap and is not, so some work does not scale with the view: drawn for things
    that do not reach the picture.
    - Done ("The close view's hidden work" above): the terrain culls its back faces (at this
      camera, 3089x1546 capture: 8.64M → 7.09M terrain fragments, 1.81 → 1.48 a pixel), and the
      water volume pass, which copied the whole screen (4.78M fragments), is skipped with the
      eye above the water.
    - A depth prepass is built on its branch ("Depth prepass and visibility buffer"; the terrain
      shaded 1.48 fragments a pixel, and what later geometry covers was shaded too). Its first
      depth-only mode (removed) was measured at 1280x720 (0.4 ms saved near, 0.5 ms lost far);
      the one path now, which shades from the visibility buffer in compute, saves 32% of the terrain's and the units'
      time near and mid against master (about 0.5 ms) and is even far.
    - Still open: the smoke's layers, and the water's passes that
      shade pixels nothing shows.
    Candidates from the code, not measured:
    - The particles' coloured shadows draw every live smoke particle of the whole battle, once
      per cascade (`particles_shadow.vert`: the simulation's caster list, not the camera's, "so
      smoke off screen still shades the view"); at 28 m the cascades' radii are 32, 64 and
      128 m, so nearly all of it is clipped after its vertices.
    - The unit shadows' casters: everything within the cascades and `CASTER_REACH` (400 m)
      toward the sun; with the armies packed on the causeway that may be thousands of units for
      a 128 m view.
    - The smoke itself: with the camera inside the column, each puff covers much of the screen
      and many layer up (the packets' full-resolution blend, the default since `542be3d`); this
      is in the picture but may cost more than it shows.
    - Work for all units or particles whatever the view: the units' cull and pose, the
      particles' simulation, sort and binning.
    - Tooling: built since ("GPU profiling in the window" above): at either camera, F8 then P
      prints every pass and every shader in it, timed and counted; with v-sync off (V) the
      times are not inflated by FIFO's lower clocks.
- **The shadow snapshot is serial**: `snapshot_shadows` copies every `.prev` column on the
  tick's thread while the crew waits (`sim-dispatch` `tick_8t` +8% for one 8-byte column at
  50,000 rows). Split it by page across the crew.
- **Smaller pages in the render world.** A render archetype holds at least a page per column
  per store (R, M, W: 1,024 rows a page, so ~300 KB of `Anim` for one row); rare archetypes
  (props, projectiles) would waste most of it. `ae_ecs` sets rows per page per world; the render
  world could take 64 or 128.
- **A stream-cost bench suite** to replace the removed `view` suite: `Runtime::stream` for K
  observers over a synthetic battle (`ae-headless --observers` prints it meanwhile).

- **A thread-friendly guest heap.** `ae-sdk`'s heap is one dlmalloc behind one spin-then-yield
  lock for every instance (`ae_sim --test guest_alloc` counts 24 million `sched_yield` waits at 8
  workers). Look at allocators with per-thread caches or arenas (mimalloc, rpmalloc, snmalloc or
  dlmalloc per worker) that take their pages from the pool through `env.ae_pages_alloc`, and
  whether a block freed on another instance stays cheap.
- **Return freed pool pages to the OS.** Pages the pool gets back keep their physical memory and
  the memory keeps its size. Look at `madvise(MADV_DONTNEED)` on Linux and macOS (pages read as zero
  afterwards) and `MEM_RESET` / `DiscardVirtualMemory` on Windows (not `MEM_DECOMMIT`, whose
  pages fault), for a run of free pages past a threshold, and what a wasmtime shared memory lets
  the host do to its own mapping.

- **Player `MoveOrder`s.** Either take `MoveOrder` off the player streams for games with their own
  commands, or have nav drop a malformed order instead of stopping the tick.
- **Craters and the renderer.** In a battle the ground feed brings patches nearly every tick, and
  each update the render thread applies runs `device_wait_idle` before its upload
  (`scene::ground::apply_edits`). Measure what a 10,000-fox battle costs there. If it is too much,
  have the update wait on the fences of the frame slots that read the heightmap instead, or
  gather updates on the ground thread.
- **Nav in a battle.** At 4 workers the fight's tick is 30 to 33 ms; at 8 (2026-12-04) nav is
  13 ms of the fight's 26.7 ms tick plus stream, its largest part. Local avoidance is the
  largest nav phase (about 5.5 ms, `Grid::nearest`). Each chaser gets its own move order to its
  target's exact position, re-sent when the target moves 32 m, so hundreds of single-unit
  commands, cohorts and fields run at once; sharing destinations would cut that.
  `NavPlugin::used_groups` keeps every group id ever used (66,000 after 80 s).
- **`--observer all` looks.** Without an observer the stream classes units by nav profile, not
  `Look`, and has no enemy tint, so both armies are drawn alike.
- **Measure the unit placement and overlay changes.** `near-fox` at `m7` against `afe4e62`
  (6.63 ms) and `5fb47ed` (7.65 ms), and the windowed 10k-Fox fps, with the
  user's consent. If the size's per-vertex cost shows, the cull could store
  the final size for non-wave lists.
- **Bench the client's default water tier.** `near-fox` and `live-fox` default to `m7`
  while `ae-client` defaults to `full`, so `bench-diff` cannot catch a regression in
  `full` with dense units. Add a `full` fox scene, or make those scenes use `full`.
- **Low cameras and the mirror cull.** A widened screen box that reaches the horizon keeps
  the unit, so a low camera keeps the units near the top of the screen. Bounding those
  rays by the far distance or the map edge would tighten the test.

- Shared frame constants (borrowed from Recoil's `UniformConstants`): one per-slot std140 block,
  written once per frame at a fixed reserved uniform-array index that every shader reads through a
  common include without a handle-table lookup. Contents: the camera's view, projection and
  view-projection and their inverses, the camera position, the viewport size, the shadow cascades,
  the sun, fog and photometry, time (sim tick, drawn sim seconds, the interpolation alpha, wall
  seconds), the mouse (screen position, buttons, world position) and wind. The terrain, units,
  particles and lights `FrameUbo`s keep only their own fields; the render module's per-frame
  uniforms stay as they are.
- Generate the GLSL declaration of the shared block (above) from its Rust struct at build time
  (as Recoil's `GetGLSLDefinition` does from creg), so the two layouts cannot drift; the other
  blocks stay hand-written and keep their `offset_of!` tests.
- Units: upload rarely changing per-unit data (Recoil's `UpdateList`) as dirty ranges in a buffer
  apart from the per-tick positions. This needs a stable per-entity slot (stream rows are rebuilt
  in entity order every tick, so a row index is good for one tick only), allocated and freed as
  the module's `Poser` (`client/skirmish/src/feed.rs`) already does for the animation table, with
  the slot index as an instance attribute.
- **CI: GitHub Actions, the CPU half** (requested 2026-11-22 as GitLab; the remote is GitHub,
  so it is `.github/workflows/ci.yml`, built 2026-11-27). It runs on pushes to `master`, on
  pull requests and on manual dispatch, with stale runs cancelled:
  - `Format`: `tools/fmt.sh --check`, which reaches the non-member guest manifests (`games/*`,
    `render/*`, the test guests) that `cargo fmt --all` cannot, and never `vendor/`.
  - `Clippy`: `cargo clippy --locked --workspace --all-targets -- -D warnings`, the same gate
    as the pre-commit hook. It installs `glslc` (the `ae_render` build script compiles the
    shaders) and `libfontconfig1-dev` (`ae_text` → `parley/system` → `yeslogic-fontconfig-sys`
    probes it with `pkg_config`), but not SDL3: clippy never links.
  - `Test`: `cargo test --locked --workspace` on Linux x86-64 (`ubuntu-26.04`), Linux aarch64
    (`ubuntu-26.04-arm`), Windows x86-64 and macOS arm64, `fail-fast: false`. The
    `#[ignore]`d GPU tests are skipped, so this is every CPU test, the pinned `ae_sim` digests
    included. Each job installs `glslc` and SDL3 — apt `libsdl3-dev` on 26.04, which is the
    first Ubuntu that packages it; `brew install sdl3 shaderc`; the official MSVC zip wired in
    through `LIB` and `PATH` — and builds `render/*` once before the tests, so a module that no
    longer compiles fails as its own step rather than inside a test.
  - The SPIR-V hash gate stays advisory: the runners' `glslc` is not the pinned 2026.4, which
    is the toolchain the test keys strictness to.
  - `.gitattributes` pins `*.dot text eol=lf`, because the frame graph goldens are compared
    byte for byte and a Windows checkout under `core.autocrlf` compared unequal on the last
    line while every line matched. (The catalogue test's canonical-form check on
    `games/skirmish/content/defs/units.json` was the second casualty, so the rule is `*
    text=auto eol=lf` for every text file.)
  First green run: 2026-11-27, all six jobs (Format 25 s, Clippy 1m20s, Linux x86-64 9m33s,
  Linux aarch64 8m46s, Windows 8m22s, macOS 5m56s).
  Caching is `Swatinem/rust-cache` under that action: the cargo registry plus the workspace
  `target/`, keyed on the rustc versions, a few `CARGO_*` variables and the workspace manifests,
  ~560-590 MB per job and platform, saved in the post step. The times above were *not* taking
  it: the first run, the one that failed at SDL, saved a registry-only 79.8 MB entry under
  exactly the key later Linux runs compute, and `actions/cache` never overwrites a key while
  rust-cache saves nothing on a hit, so both Linux jobs restored 79.8 MB of nothing and
  recompiled every crate on every run for an hour. After deleting the two dead entries, a run
  compiles 32 crates and reaches its first test binary in 136 s, against 298 and 337 s before,
  and the jobs take 5m14s (Linux x86-64), 4m43s (Linux aarch64), 8m49s (Windows) and 5m25s
  (macOS). A hit that restores under ~100 MB is that failure; delete the key.
  Not built yet: a GPU runner (`ae_render --test gpu -- --ignored --test-threads=1` with the
  validation layers reporting zero messages, and `ae-client --test water_visibility`); clippy
  on the wasm guest crates; `ae-headless` digest and `--replay --verify` jobs that isolate the
  worker-count sweep rather than riding inside `cargo test`; a nightly wall-time bench on one
  pinned machine with `AE_BENCH_MACHINE` set, `ae-tool bench-diff` against
  `bench/results/baseline`; and a `default-members` split (or checked-in SPIR-V) so a job that
  only needs the sim stops installing `glslc` and SDL3.

Physics integration (2026-11-27). Real work, not a maybe: the engine will need collision and
rigid-body physics as soon as projectiles, debris, buildings, vehicles and 3D movement arrive, and
this choice is the first task of that work, before each feature grows its own collision path.

- **Parry / Rapier for collisions and physics.** Evaluate Parry (collision: shapes, broad phase,
  GJK/EPA distance and contact queries, shape casts, time of impact, CCD) and Rapier (rigid bodies
  on top of it: joints and limits, constraints, sleeping, a query pipeline) as the engine's physics
  basis instead of more in-house collision code. Both are pure Rust, build for wasm and are
  Apache-2.0. Today the sim only has what the pathsim lift brought: nav's deterministic swept-circle
  collision and substeps, `ae_spatial`'s batch radius, box, nearest-k and swept-circle queries, one
  circle per unit (`Body.radius`) and a heightfield. Rotated boxes and polygons, compound shapes,
  contact manifolds beyond circles, joints and limits, ray casts against arbitrary geometry,
  rigid-body response and CCD do not exist. The likely first users: projectile sweeps against units
  and static shapes, rotated or compound footprints for buildings, vehicles and ships, 3D movement
  (aircraft, dropping projectiles, collapsing structures), and view-side debris and ragdolls, which
  need no determinism at all.
  - The blocker is determinism, not capability. A digest must be identical at any worker count, in
    dev and release, on Linux x86-64/aarch64 and Windows. Parry and Rapier make no guarantee that
    matches: their `enhanced-determinism` feature turns SIMD off and routes float maths through
    `libm`, which is close to our rules (no FMA, `libm` transcendentals, NaN canonicalised) but has
    to be tested, and the `parallel` feature's result at different thread counts has to be checked
    against the sim's own worker counts.
  - Integration options, to be settled by the survey:
    1. Use Rapier view-side only (debris, ragdolls, presentation physics) from the observer's stream
       on the render thread, where nothing reaches the digest and only the per-frame cost matters,
       as with particles and decals.
    2. Use Parry or Rapier inside the sim behind a host system (`ae_services`, columns in and out as
       `nav` does; `ae_sim` must not depend on them), with `enhanced-determinism`, no SIMD and a
       pinned version, for the shapes the games actually need. The gate is the determinism suite
       plus cross-platform digests, which do not run yet (the CI TODO's cross-platform job is the
       place).
    3. Keep both out of the sim and use Parry only as a reference and property-test oracle for the
       collision and sweep code the sim writes, taking GJK/EPA, casts and TOI as the reference, not
       the code. This is the fallback if the determinism gate fails.
  - Nav's mover stays: its collision is one coupled loop with steering and ORCA and its goldens are
    bit-identical to pathsim's, so a swap would re-pin them and lose the reference equality. The new
    layer serves the features above.
  - Survey first: which shapes and queries a game needs; a 10k-unit Rapier world's tick against
    nav's 4.0–4.2 ms; whether its broad phase and solver can be stepped from columns without a copy;
    and the wasm size if it ever runs guest-side. The dependency enters with the first feature that
    needs it, as that feature's first task.

From the M14 animation work (2026-11-18; the hybrid design was replaced on 2026-12-04, see
§ Animation redesign); each needs a decision before it is done.

- **`Bounds` at creation.** Should the engine guarantee it (filled when a unit with a model
  is spawned, the catalogue spawner included), rather than each game measuring once?
- **`Bounds` units.** Model space today; metres (scaled by the unit's size) instead?
- **The eaa0fa7 `gpu_total` rise** in the fox scenes not explained by `pass/water` (all of
  `army-fox`'s, about half of the others'); `pass/water`'s two modes (3–4 vs about 180 µs)
  not investigated. `cliffs`' `pass/exposure meter` has the same kind of two modes (19 or
  195 µs, fixed for a process's lifetime; 2026-11-22), and so do the fox scenes' water: about
  175 µs that one pass carries or not. A guess to test first: a layout transition or depth
  decompression that the consuming pass's barriers pay (the begin timestamp is written before
  them), depending on where the image's memory landed. A flagged `pass/water` or `cliffs`
  exposure meter is checked against this before it is called a regression.
  At 2026-11-22 (step 6, F) army-fox and live-fox measured `pass/terrain`
  +38–44% and `pass/water` +22–86% against the 335e770 baseline, the same in
  two runs; no step 6 change touches those passes.
- **Why scenes slow down inside one bench process** (2026-11-22). After the fox and model
  scenes, later scenes in the same process measured up to 3x slow in some runs, at full clocks
  and with VRAM to spare; the bench now runs one process per scene instead. Conditions for
  going back to one process: find the state that carries over (allocations, descriptor pools,
  the model cache, threads left running) and show two whole one-process runs diffing clean.

- **Interpolated unit rotation** (step 6, A): a unit is drawn with the tick's
  `Orientation`, snapped; turning at 180°/s moves 6° a tick. Interpolation needs the previous
  tick's quaternion, four more stream words, and the renderer's lerp.
- **Bursts held to the drawn tick** (step 6, B): an effect of tick N starts when the stream of
  tick N+1 is published, up to one tick before the drawn unit reaches the bone. A start tick
  on `Burst`, held until the drawn tick reaches it, fixes it.
- **The observer path's `Orientation`** (step 6, A): `Orientation` is not a viewed field, so an
  observer's units are still turned by their velocity.
- **An engine death backstop** (step 6, D): a game whose death script never
  ends keeps its unit `Dying` forever; the cap lives in the SDK's
  `resume_with_death`, and only a game that uses it has one.
- **Corpse models** (step 6, D/F): a `Fate::Corpse` keeps the entity and its
  last frame; there is no corpse model or per-model pose for one.
- **The death sequence across save → load** (step 6, F): waits for M9.

From the M14 coroutine spike (2026-11-19):

- **A global wake queue for unit scripts.** `ae_sdk::script::resume` visits every `Script`
  row for its wake tick. Visiting only the woken units needs a run over rows across tables
  (an ABI change). A cheap version: a host-side ordered set of (due tick, entity) that adds an
  `Awake` tag through commands, the resume system querying `(Script, Awake)`; it costs tag
  churn every tick and is not needed while the scan is cheap.

From M14 step 5 (2026-11-19):

- The renderer drawing `Facing` (now `Orientation`), queries of other units, effects at
  joints and step 6 itself: done in M14 step 6 (2026-11-22).
- Optional: **nav writing `Facing` and posting the start/stop moving callins.** Right now the
  game does both itself.

From M12 (2026-11-19):

- **Particle half resolution with blend mode 8 — done (2026-11-21).** Mode 8 is
  `ParticleBlend::Packets` (`--particle-blend packets`); it measured 2.5 times cheaper at half
  resolution than at full (274 against 681 µs draw in `bench battle`), but 1.8 times the
  sorted draw at either, so the sorted half-resolution draw stays the default and `Packets`
  stays a comparison blend. Write-up above ("Packets, blend mode 8, and the half/full
  decision").
- **Packets at full resolution as the default — done (2026-12-06, `542be3d`).** Measurements
  and the decision: "Packets, the default" above.
- **The checkerboard where puffs are small.** In `battle` (900 m) it costs 42% more than shading
  every pixel (461 against 324 µs). Not checked, but likely: nearly every puff there is under 4
  pixels, so the small-puff rule traces nearly every skipped pixel and each tile walks its list
  twice. A puff wider than 2 pixels always reaches a shaded neighbour, so the rule could stop at
  2 (`SMALL_LOD` 6); then bench `battle` and `scorched` again.
- **Sparks smaller than a pixel** still hit or miss pixel centres in both blends (they flicker as
  the camera moves): draw them no smaller than a pixel, as antialiased points.
- **`bench/results/baseline`** predates the packets' default: `battle` and `scorched` record the
  sorted half-resolution draw; re-record them before judging later particle changes against it.
- **Automatic exposure (eye adaptation), as AAA games do — done (2026-11-21).** A compute pass
  meters the HDR scene's log luminance into a 128-bin histogram (four taps per 4×4 block);
  `exposure.adapt` trims the darkest and brightest 2%, targets the key, eases exponentially in EV
  space (1.5/s toward a brighter scene, 0.5/s toward a darker one, wall-clock time), weights the
  centre of the frame 4× and counts the glow the bloom shows, clamps to 10..18 EV and writes a
  1×1 exposure image the bloom
  and the tonemap sample, with no CPU readback. The scene is stored at the camera's reference EV
  and the tonemap applies the eased EV's scale, so a new EV takes effect in the same frame's
  bloom and tonemap. The bloom's 4.0 clamp is exposure-relative (the scale is applied before the
  clamp). The fog of war's dimming is divided out of the metering. Write-up in
  [lighting.md](lighting.md) ("Automatic exposure"). Not done: spot metering on a selection or
  the cursor, excluding the sky, and per-scene tuning beyond the constants.
- **glTF's default metallic 1.0.** A material that omits its pbr block renders as a fully
  rough metal (no diffuse, only the sky's and the lights' specular), as the spec says; content
  authored before M12 step 3 looked different. Decide whether the importer should warn on
  omitted pbr data, or whether generated materials get metallic 0 by convention.
- **glTF `KHR_lights_punctual` conformance** — decided and done with M12 step 2's second part
  (2026-11-20). What the importer does, and where it deliberately differs:
  - Types: point and spot map to our point and cone; **directional** lights are ignored with a
    warning that names the light and its node (one fixed sun; a per-unit directional light
    would swing the scene with the unit's facing, and instancing would give one per unit). This
    knowingly departs from the spec's "must render all three types".
  - Intensity: passed through as candela; the colour is the linear tint. (Superseded the
    earlier `CANDELA_TO_ENGINE` bridge with step 2.5's photometric units.)
  - Range: absent (infinite in the spec) is no authored cutoff (`range = 0`); the renderer
    bounds it by the exposure-derived cull radius. A non-positive range warns and takes the
    same.
  - Radial attenuation: physical inverse square with the spec's quartic window
    (`max(1 − (d/range)^4, 0) / max(d², r_s²)`), the source radius regularising only the near
    field (step 2.5). Departs from the spec only in that regularisation.
  - Spot angles: clamped to [0, π/2] and inner ≤ outer, then our inner/outer cosines.
  - Beam: engine-only (not expressible in the extension; no glTF asset produces one).
  - Check: an authored glTF with point, spot and directional lights in `ae_gltf`'s tests;
    position and direction through the rest palette, the candela mapping, the warning, and the
    model's round trip. The GPU side is `model_lights_light_the_ground` (above).
- **Lights seen in the air (participating media, maybe particles).** A light with nothing
  opaque near it (a flare or tracer in the air, a flash over water or a cliff edge) shows
  nothing today: only surfaces and particles take light. Let a scene define a medium (haze,
  dust, smoke, fog: a density and colour, global or in volumes) that the lights scatter in, so
  they show as glows or shafts in the air. The default shape is a single-scatter view-ray march
  with a shadow test per sample (see "Participating media and volumetric fog" below); the
  alternatives are froxel in-scattering on the light clusters' grid (with the sun's shadow map
  for shafts), an analytic glow per light (the integral of its falloff along the view ray,
  cheap but without occlusion), or emitting particles (dust or sparks) for a light to light.
  Bloom (M12 step 4) covers only the sources themselves.
- **Participating media and volumetric fog: march it like the Weather Package, with Hi-Z where
  it pays.** This is the reference implementation to copy the shape from when the item above,
  the M7 stretch goal's volumetric smoke, or any other fog is built. The implementation is a
  shader, not a paper, and it produces the look to aim for: bright wedges of air where a mesa's
  or a unit's shadow ends, coloured by the current sun.
  - **Source.** The original archive on this machine is
    `/home/ak/_tmp/weather package zk slop+src.7z` (1.8 MB, outside this repo; unpack with
    `7z x FILE`). It contains both trees, so nothing needs downloading:
    - `weather-package-source/weather-package/` — the verbatim unpack of the upstream
      Zero-K Weather Package zip;
    - `weather-package-modified/` — the adapted copy this note cites, with the anti-zebra
      distance LODs, the static dither and the library search-order changes.
    `COMPATIBILITY-REPORT.md` and `FOG-SHADER-WALKTHROUGH.md` sit at the archive root. The
    report also names the upstream zip it was checked against,
    `D:\je\zbad steam\steamapps\common\Zero-K\Weather Package.zip` (a Windows path, recorded
    for provenance only; the 7z above is the copy to use). Read in this order:
    - `FOG-SHADER-WALKTHROUGH.md` — a 413-line explainer of the whole effect, written for this
      package; the fastest way in.
    - `weather-package-modified/LuaUI/Widgets/gfx_timecyclesweathereffects_fog.lua` — the
      shader itself (`marchFS`, `compositeFS`, `blurFS`; about 240 lines of GLSL inside a Lua
      widget). Either tree reads the same way; the modified one is the reference described
      below.
    - `COMPATIBILITY-REPORT.md` — engine requirements, what was changed and why.
    - `gfx_timecyclesweathereffects_weather.lua` (same directory) — rewrites the sun and
      ambient colours every frame, which is why the shafts change colour with the time of day
      without the fog shader knowing about it.
    - The engine contract it relies on is in
      `weather-package-modified/LuaUI/weather_support/LuaShader.lua`: `shadowView`,
      `cameraViewProjInv`, `sunDir`, `sunDiffuseMap`, `sunAmbientMap`, `mapSize`, and the
      `$shadow` and `$heightmap` engine textures.
    - Licence: the widget is GPL-2.0-or-later (its header says so). Use it as a design
      reference and re-implement the ~30 lines of integration and the march loop; do not paste
      the file into the engine.
    - The archive is outside the repo and may be gone later; re-extract it or copy
      `FOG-SHADER-WALKTHROUGH.md` and the two Lua files into `docs/reference/` before starting.
  - **What the march does, in the order to build it.** One fullscreen pass at half (or third)
    resolution, per pixel:
    1. reconstruct the world position from the scene depth (`cameraViewProjInv * ndc`), which
       gives the ray's endpoint;
    2. clip the ray to the media slab (a bottom and top height), so clear sky and an empty
       volume cost nothing;
    3. march 12/22/40 fixed steps between the slab entry and the scene;
    4. per step, evaluate density and scattered light, and shadow-test the sample;
    5. integrate front to back with transmittance and stop below 1 %;
    6. composite at full resolution with a 3×3 tent and a depth-edge guard.
  - **Why it reads as light leaving shadows.** The shadow lookup is done in the *air*, per march
    sample, against the sun's shadow map (`shadowView * p`, `sampler2DShadow`), not on surfaces.
    An occluder therefore shadows the whole wedge of volume behind it, so the fog shows the
    occluder's silhouette as a beam. Only the sun term is multiplied by the test
    (`sunLight * lit + ambLight`), so a shadowed beam is dimmed to ambient rather than black.
    Henyey–Greenstein forward scattering (`g = 0.55`, blended 60 % toward isotropic, capped at
    3.5×) makes the beams appear when looking toward the sun, which is why the reference images
    all face it.
  - **The integration is the whole trick.** Per step:
    `p = eye + dir * t`, `d = t`, then
    `a = 1 - exp(-sigma * ds)` and
    `scatter += trans * (a * albedo * (sun * lit + ambient) + emission * ds)`,
    `trans *= 1 - a`, break at `trans < 0.01`. `sigma` is the layer's extinction plus local
    volumes. Density is `density * exp(-max(h, 0))` where `h` is the height above a heavily
    blurred copy of the terrain, plus two octaves of drifting 3D noise that carve the top and
    the wisps. A depth-aware 3×3 upsample (`1 / (1 + 40 * |Δdepth| / depth)`) turns the
    half-resolution grain into smooth beams and keeps fog off unit silhouettes.
  - **Starting parameters** (the reference's defaults; treat its elmos as metres):
    extinction 0.0042/m at the base, scale height 120, base bias −0.25, terrain blur radius 520,
    march top 3.2 scale heights, noise octaves 1500 m and 430 m at 0.85 strength, wind 14 m/s,
    sun scatter 1.25, ambient scatter 0.85, edge fade 1400. Quality 12/22/40 steps at ⅓/½/½
    resolution; shadows only on the two upper tiers.
  - **The two anti-aliasing devices are part of the design, not polish.** A static
    interleaved-gradient-noise dither on the first sample turns step banding into grain the
    tent filter removes (the original animated it, which shimmered because nothing averaged
    frames). Distance LODs fade the two noise octaves toward their mean and stop the shadow
    lookup past 5 km, because at range a step is larger than a shadow texel; both were added
    to fix zebra stripes. Keep both.
  - **Hi-Z, and where it does and does not help.** The obvious accelerator is a hierarchical
    depth (Hi-Z) pyramid of the scene depth, traversed coarse-to-fine in screen space so the
    march can jump over empty intervals (Greene et al.'s hierarchical Z-buffer; the same
    traversal as a Hi-Z ray cast). It fits these cases:
    - **Local media** (smoke puffs, a dust volume, a fog blob around a building): density is
      zero outside the volume, so once the ray is known to be in front of or behind all opaque
      geometry in a tile, whole segments can be skipped. This is the real win and it is the
      same data the M7 volumetric smoke wants.
    - **Bounding the ray cheaply**: a half- or quarter-resolution depth gives `tmax` for the
      whole tile without a full-resolution fetch, and a tile whose entire footprint misses the
      media slab or the volume records nothing.
    - **The composite's depth-edge weight**: a coarse depth per tile is enough for the
      silhouette rejection, so the full-resolution 3×3 loop can use the pyramid instead of nine
      depth fetches.
    It does **not** accelerate a global height fog: fog fills the empty space in front of the
    ground, so skipping opaque geometry removes no fog samples. For that case the analogue is a
    conservative *density* hierarchy (min/max density per tile or block, from the height
    field and the noise's bounds, or the existing terrain min/max pyramid), and it only pays
    when most tiles are empty. A Hi-Z traversal can also cost more than 22 uniform steps for
    rays nearly parallel to the screen plane, which is the RTS camera's normal case, so measure
    a coarse march against the fixed one before choosing. Suggested order: keep the fixed-step
    march for the global fog; extend the depth chain first and use it for tile culling and the
    local media; only then measure a coarse-to-fine Hi-Z traversal for the volumes.
  - **What already exists.** `crates/ae_render/shaders/particles_depth_down.frag` (recorded
    inside `particles.draw`, `crates/ae_render/src/particles.rs`) is one half-resolution level
    of exactly this shape: a fullscreen fragment pass that reduces the scene depth per 2×2 block
    into a separate target. Two differences matter before reusing it:
    - it keeps the **farthest** depth of the block (the smallest raw value, in the engine's
      infinite reverse-Z), deliberately, so a puff behind a silhouette survives the soft-edge
      test and the composite; a Hi-Z for skipping wants the **nearest** surface per tile (the
      largest raw value), the opposite extreme;
    - it is one level, made for the particle draw, with no chain and no traversal.
    So extend it into a proper `depth.hiz` chain (or add the nearest-extreme reduction beside
    it) and keep the particle pass's farthest-depth level for the particles. The engine's
    terrain min/max height pyramid is a heightfield analogue used by the reflection's unit
    cull and shadow pages; it is not a replacement for a scene-depth Hi-Z.
  - **Shape in the frame graph.** A `fog.march` pass (compute, or fullscreen graphics) writes a
    half-resolution `fog.volume` (premultiplied scatter rgb + transmittance a, in paper-white
    units like the scene), then a `fog.composite` reads it over the HDR scene after the draws
    and before the exposure meter, the bloom and the tonemap. Inputs: the scene depth, the
    terrain's shadow-height texture (hills), `shadows.map` (units) and `shadows.color` (smoke's
    tint), a blurred heightmap and its pyramid, the vision texture, the light list if the
    media takes clustered light, and optional local-volume parameters. Declare it like water
    and the shadows (`DECLARE_FOG`, `when: fog` in graph files, both modules, new goldens); a
    graph without it renders as today. Under fog of war, mask the media by the observer's
    vision like the terrain and water, so no beam reveals an unseen cell. Note as an open
    decision that the clustered lights have no shadows, so their in-scattering is unshadowed;
    the sun's beams are the ones the reference shows.
  - **Verification to plan for.** A CPU reference integral for a uniform medium on a straight
    ray; steps against error; Hi-Z off/on step counts and time; one scene with a mesa and units
    where a beam is visible only toward the sun and a shadowed one is ambient; the volume switched
    off byte-identical to no pass; zero validation messages; `bench-diff` on new fog scenes.
    The M7 order test's volume reference (removed in `3e9d510`; its parent has it) was a
    per-pixel exact integrator, a correctness oracle for local media worth bringing back here.
- **Glow for lights with a visible representation (volumetric or textured).** The glow is
  emitter-only, so a clustered light with no geometry (the `--lights` scenes, a glTF
  `KHR_lights_punctual` on a bone) writes nothing, and its ground pool — a lit surface — is
  deliberately not bloomed. Revisit this with "Lights seen in the air" and any textured light
  representation (a billboard or sprite for a lamp, flare, muzzle flash or light shaft):
  - a medium's in-scattered radiance: decide whether it writes the glow, in what units
    (exposed, like the scene) and under which clamp, and how geometry occludes it;
  - an emissive texture/billboard: write it like a model's emissive, depth-tested against the
    scene, with its fade/LOD and camera-facing size, so it cannot bloom through walls;
  - keep lit surfaces out (the contract "a visible source, not a lit surface"); re-check that
    sunlit snow and white sails stay unbloomed;
  - cost at `lights-*` (1 000–4 000 lights): whether many small sources need a sparse or
    quarter-size glow pass, and whether a light's representation blooms through water (the
    water replaces the glow today);
  - test: a lamp billboard or in-scattering adds a halo with bloom on and none with it off,
    while the ground it lights changes by 0.0; plus an occlusion case.

From M13 stage 1 (2026-11-21):

- **Look check: the curve's toe.** The solved Lottes curve has slope `1 / c` ≈ 1.29 at zero,
  which lifts the darks; with the lowered midtones the far ground reads greyer and flatter in
  the stage 1 captures. If it reads muddy on the display, try `contrast` (`a`) above 1, which
  deepens the toe without moving the anchors.
- **Look check in stage 5: HDR darks against SDR.** With `a = 1` the HDR curve's toe is flatter
  than SDR's (slope at zero 1.00 at the reference panel's headroom 1.778 against 1.29), so HDR
  shows the darks about 17% darker (scene 0.1: 0.095 against 0.115) and the key-to-paper-white
  range brighter than SDR. Compare on the display; if
  the darks read crushed, solve `a` per output so the HDR curve also meets the SDR one at a
  dark anchor (scene 0.1 → 0.115), keeping the key and peak anchors.

From M13 stage 3 (2026-11-21):

- **Gamut compression that also bounds the top channel.** The compression lifts negative
  channels only and keeps luminance, so a saturated wide colour can still exceed the output's
  top: BT.2020 red at 1.0 becomes (1.211, 0.000, 0.072) in BT.709, and the SDR target clips
  the red (as does the HDR peak clamp). Reduce chroma until the largest channel also fits, at
  the same hue, and measure the change on saturated emitters.

From the render side (2026-11-22):

- **A screen-space distortion effect** (heat haze over burning ground, the shockwave ring of
  an explosion, a cloaked unit's shimmer, the lensing above a water splash). It displaces where
  the already-rendered scene is sampled instead of drawing geometry, so it is a view-side
  effect like the particles: its targets come from the observer's effects, never enter the sim
  digest, and the fog of war hides them with everything else. Style it after the water's
  missing refraction (`water_ra`, M16, wants the same scene copy) rather than as a second
  mechanism.
  - **Collect the individual targets first, summarise second.** Each live distortion writes a
    target into a per-frame list: a world position and height, a radius (or box), a direction
    field (radial for a shockwave, an upward ripple for heat, along a normal for a cloak), a
    strength, a falloff and a life or noise phase. Then one summary step turns the list into a
    coarse screen-space field — a quarter-resolution texture, or a binning compute pass over
    8x8 or 16x16 pixel tiles — holding one offset vector per texel. The distortion pass reads
    that one sample (bilinear) per pixel, so N overlapping effects cost the same as one and the
    list stays a data structure the benches and the editor can show.
  - **Make overlapping distortions sane, not additive.** Summing the vectors gives a pixel
    twice the offset where two identical effects overlap and lets a crowd smear the image
    without bound. Combine instead as a weight-normalised average, `v = Σ w_i v_i /
    max(1, Σ w_i)`: two identical distortions of one pixel then give the offset of one, and a
    single effect is left untouched. Then clamp `|v|` to a fixed maximum (a few pixels, or a
    fraction of the screen), so no pile-up distorts more than the limit. Every candidate below
    must be order independent — commutative and associative, up to the clamp — so the frame
    does not depend on emitter order, on which worker appended a target, or on a sort:
    - **A. weight-normalised average, clamped** (the default above): smooth, exact for
      identical overlaps, but a strong and a weak effect meeting give a mean rather than the
      strong one;
    - **B. max magnitude, direction from the stronger target**: exactly one effect where they
      coincide, hard creases where two fields of different direction cross;
    - **C. coverage saturate `1 - Π (1 - c_i)`, times one direction** (as the particles'
      optical depth does with `exp(-Σ)`): only the strength saturates and the direction needs a
      separate choice;
    - also try drawing each target's quad into the coarse target with a saturating blend
      (`MAX`, or `1 - (1 - a)(1 - b)`), which gets an order-free combine for free and is
      cheaper than a binning pass.
    - Measure A against B and the quad variant on a dense overlap scene (a dozen shockwaves
      in one spot), for both the combine's sanity (two identical targets versus one) and the
      look at the crossing points; keep the one that reads best and is cheapest.
  - **Where it sits in the frame.** The warp is a uv offset into the scene colour, so it belongs
    between the scene's draws and the bloom and the tonemap (the same place the exposure
    meter sits), and the depth, the vision lookup and the HDR exposure stay unwarped. Decide:
    - whether the bloom is sampled at the same warped uv (the glow then bends with the scene)
      or at the pixel's own uv (the glow stays put);
    - whether the distortion samples the scene only, or the scene and the glow, so a fire
      behind heat haze keeps its bloom;
    - edge handling: clamp the uv and fade the offset to zero at the screen edge, since there
      is nothing outside the frame to pull in;
    - a screen-space field is rebuilt every frame (the camera moves), so do not try to cache
      it; a world-space field would need the depth buffer to reconstruct positions, and that is
      its own design.
  - **Graph and ABI.** Like water and the shadows: a library pass (`distortion.summarise`,
    `distortion.apply`), a library resource or two, `DECLARE_DISTORTION` (or the field declared
    as optional, with the pass recording nothing when no target is live), `when: distortion` in
    graph files, both modules and both `.graph.json` files, new goldens, and the `library`
    checks (a graph with a distortion target feed needs the pass). A module that knows nothing
    about it keeps rendering as today. The UI (M8) and the render module's grade and vignette
    draw after it, so they are never warped; a module's own post chain would need the pass
    inserted, which is why the field is a library pass and not baked into the tonemap.
  - **Cost and tests.** One quarter-resolution target plus the collect/summary pass and a
    fullscreen apply (the tonemap's own 17 µs at 1280x720 is the scale), measured in `battle`
    and a new `heat` bench scene with dozens of live fields against `bench-diff`. Gates:
    distortion off is byte-identical to today; two identical overlapping targets change the
    frame exactly as one does; the clamped maximum is never exceeded; a shockwave over the sky
    does nothing; emitters outside the observer's sight distort nothing; the field is
    deterministic for a given target list.
  - Not decided: whether the target list is filtered by the observer's vision at collect time
    or the field is masked by the vision texture in the apply; whether a target is a screen
    quad (cheap, camera-facing) or a world sphere projected at collect time; whether the water's
    refraction (M16) reuses the same combine and field.

From M13 stage 6 (2026-11-22):

- **The post module's grade in a BT.2020 working space.** Its saturation mixes around Rec. 709's
  luminance row (a shader constant), so it keeps luminance only in the default BT.709 working
  space. Pass the working space's row in the grade's uniform (the module has
  `DeclareEnv::working_space`), and measure a saturated patch's luminance before and after.

From M13 stage 7 (2026-11-22):

- **Bound the top channel in gamut compression.** `colorspace::compress` scales a colour toward
  its luminance until the lowest channel reaches 0 (`t = y / (y - lo)`), so compressing wide
  colour into a narrower output gamut raises the top channel — the further the negative, the
  larger the raise — and it can leave the output gamut's own maximum. Conditions for a fix: cap
  or soft-limit the top channel when the source's was inside the output gamut, and measure a
  saturated P3/BT.2020 patch's per-channel values, luminance and hue against stage 3's
  synthetic patches (`post.encode`'s out-of-gamut test).
- **Look checks waiting on the user's display** (nothing here changes the curve or the grade
  until they report):
  - the HDR curve's toe: with `a = 1`, HDR's slope at zero is 1.00 at headroom 1.778 against
    SDR's 1.29, so scene 0.1 displays at 0.095 instead of 0.115 and the far ground/foliage may
    read crushed or muddy; if so, solve `a` per output so HDR meets SDR at the anchors and
    deepen the toe without moving paper white.
  - the post module's grade above paper white: whether the +12% contrast and +15% saturation
    around 0.18 read right on the display where only the explosion core reaches it, and
    whether the HDR vignette (a multiply in linear light, not the SDR black blend) darkens the
    corners smoothly on a bright sky.
  - HDR darks against SDR and whether the P3 fire reads redder in HDR than in SDR.
  Record any result here as reported, with the display and settings used.
- **Query the compositor's target primaries instead of `--display-gamut`.** SDL does not expose
  them; KWin does over `wp_color_management` (the probe's reference machine reports about 96% of
  P3) or they can come from the EDID in sysfs. Conditions: the queried primaries drive the
  output gamut and the `vkSetHdrMetadataEXT` primaries, `--display-gamut` stays the override,
  and a run reports the queried values beside the chosen ones.
- **Reinspect `--working-space` and `--display-gamut`, and remove both if neither earns its
  keep** (added 2026-11-22). At the defaults neither changes a visible pixel:
  - a BT.709 scene lies inside P3, so `--display-gamut bt2020` compresses nothing, and its only
    other effect, the metadata primaries, is probably ignored by KWin (unchecked);
  - in SDR, `--working-space bt2020` moves sunlit ground by a channel mean of 1.54 codes, max 2
    (stage 3's measurement, taken under the since-removed Lottes curve), and its wider colours
    are compressed straight back into BT.709.

  The case for keeping them is HDR on a wide-gamut panel: saturated lit colour beyond BT.709
  that P3 output can show. Conditions:
  - re-measure without the curve, in SDR, HDR10 and scRGB: a saturated scene (fire, team
    colours, coloured lights on grass) lit in BT.709 against BT.2020, with the share of display
    pixels outside BT.709;
  - check whether KWin uses the HDR metadata primaries;
  - look at the result on the reference panel.

  If no case shows a difference worth the option, remove the switch and keep the fixed choice:
  - the working space stays BT.709;
  - the output gamut follows the encoding (BT.709 for SDR, P3 for HDR10, BT.2020 for scRGB)
    until the queried primaries above replace it.

  Remove the matching render-module ABI fields only if no module reads them. If one case does
  show a difference, keep the option for that case alone and record the numbers that justify
  it.
- **HDR captures.** `--capture` still writes the SDR readback (8-bit sRGB), so a capture shows
  neither the encoding nor the display's levels. Conditions: a capture option selects
  `sdr|hdr10|scrgb` (the readback already supports all three), writes the packed 10-bit or 16F
  pixels (or a PNG beside the raw), and a test decodes a known display value through the chosen
  encoding.

From the M16.21 measurements (2026-11-25; [water.md](water.md) "Benchmarks (M16.10,
M16.21)"). Each needs a measurement run, which needs the user's consent first.

- **The waterline refinement's cost to the frame.** The M16.21 write-up said `gpu_total`
  "does not move", but `bench-diff`'s 10% time tolerance hides the +44 µs (about 6%) of
  terrain draw at overview and orbit, and the 8c5cbb9 records were not kept. Against the
  335e770 baseline, overview's `gpu_total` is 650.7 → 719.2 µs and orbit's 810.5 → 874.3 µs,
  with the M15 and decal work in between. Measure 8c5cbb9 against the M16 tree with the same
  scenes and keep both records; state the frame change, not only the tolerance verdict.
- **Close's surface pass costs 2.65× `m7` per pixel**, against about 2.15× at overview and
  fleet once triangles are taken out. Guesses to test: the churned-water branch near the
  units (up to 18 more texture reads), or the sharper texture mips up close missing the
  cache. A probe run of `water-close` with the churn forced off separates the two.
- **The water CBT LOD costs a fixed ~137 µs** (135.4–137.9 µs) whether it keeps 6 leaves or
  1,340, so the cost is not in the mesh work. Find the fixed part (a full-tree reduction, a
  chain of dependent dispatches and barriers) from the pass's dispatches. It is about 22% of
  the water stack.
- **The blur doubles under the surface** (214.0 µs against 96.3–106.5 µs above it) at the
  same 1024² dispatch. The patch's footprint (300–1,600 m) changes with the camera, but
  nothing yet shows why that should double a fixed-size blur. Find out what the under camera
  does differently (static displacement folded over more of the patch, more particle stamps).

Pie in the sky, some time:

- **`KHR_physics_rigid_bodies` for collision volumes and IK joint limits.** Explore the glTF
  physics extension and decide what of it to take: its shapes (box, sphere, capsule, convex
  hull, compound) as the units' collision volumes, and its joints' limits (hinge ranges, swing
  and twist cones) as the limits a look-at/IK solver must respect ("Pie in the sky, some time:
  look-at / IK for unit scripts", under Later improvements). Today a unit has one volume and
  aiming is by joint turns and clips only. Survey first: what exporters write, how other
  engines read it, and whether its shapes suit the one volume per unit that the nav and spatial
  services read (a hitbox per body part would be a new sim concept, not just a loader change).

## Render graph and rendering research (TODO)

This section is the renderer work that follows M18. None of it changes the game-facing render ABI
unless an item says so. Each item names the code and the external source to read first, the change
to make, and the tests that decide whether it stays. Every timing result follows the measurement
rule: ask the user, idle the machine, record the conditions, and do not call a difference a
regression or a win without a repeated run.

### Sources and where to look

- **Render graph design.** Ipotrick, [Practical, efficient render graphs](https://ipotrick.github.io/site/blogs/practical-efficient-rendergraphs/).
  Read "Resource timelines form the graph", "Grouping accesses", "Batching passes", "Reordering
  passes", "Aliasing memory", "Wiggling passes for aliasing", "Avoiding subchannel switches",
  "Splitting barriers", "Using async compute and multiple queues", and the notes "Image layout
  tracking" and "Bindings from attachments". Our code: `crates/ae_framegraph/src/{lib,bake,barriers}.rs`
  and `crates/ae_render/src/executor.rs`.
- **Daxa's implementation of the same graph.** [Daxa](https://github.com/Ipotrick/Daxa):
  `include/daxa/utils/task_graph.hpp`, `task_graph.inl`, `task_graph_types.hpp`,
  `src/utils/impl_task_graph.cpp`, and `tests/2_daxa_api/6_task_graph/transient_overlap.hpp`. Daxa's
  README states the record-once/execute-many model and the transient aliasing.
- **Mesh preprocessing, clusters, cone/bbox culling, GPU occlusion, forward vs deferred.** Kirill
  (baz), [Why you should never use deferred shading](https://docs.google.com/presentation/d/1kaeg2qMi3_8nQqoR3Y2Ax9fJKUYLigPLPfdjfuEGowY/edit?slide=id.p#slide=id.p)
  and [Why you should _still_ never use deferred shading](https://docs.google.com/presentation/d/1-wu7DxmiIxHK7n5_nBElIhU8xnD2cf44FD28F-zsbwM/edit?slide=id.p#slide=id.p).
  The first has meshlet generation/instancing and the cone-apex test; the second has the "we're
  vertex bound" checklist and the visibility-buffer complexity warning. Our code:
  `crates/ae_gltf`, `crates/ae_model`, `crates/ae_render/src/{models,units}.rs`, `shaders/units_*`.
- **Timberdoodle's VSM, visbuffer and LOD experience.**
  [Timberdoodle](https://github.com/Sunset-Flock/Timberdoodle), README sections "Virtual Shadow
  Maps", "Visbuffer Geometry Pipeline", "GPU Culling" and "Skybox". VSM code:
  `src/rendering/virtual_shadow_maps/` (`vsm.hpp`, `vsm.inl`, `vsm_state.hpp`,
  `allocate_pages.hlsl`, `find_free_pages.glsl`, `free_wrapped_pages.hlsl`,
  `mark_required_pages.hlsl`, `gen_dirty_bit_hiz.hlsl`, `cull_and_draw_*`); shared:
  `src/shader_shared/vsm_shared.inl`, `src/shader_lib/vsm_util.glsl`, `vsm_sampling.hlsl`.
  Meshlets: `src/rendering/rasterize_visbuffer/`, `src/scene/mesh_lod.hpp`,
  `src/shader_lib/mesh_lod.hlsl`. Our code: `crates/ae_render/src/shadow.rs`,
  `shaders/shadow_*`, `shaders/unit_shadows.glsl`; `units.rs`, `models.rs`.
- **meshoptimizer.** [zeux/meshoptimizer](https://github.com/zeux/meshoptimizer):
  `meshopt_optimizeVertexCache`, `meshopt_optimizeVertexFetch`, `meshopt_optimizeOverdraw`,
  `meshopt_simplify`, `meshopt_encodeVertexBuffer`, `meshopt_buildMeshlets`,
  `meshopt_computeMeshletBounds`. Our code: `crates/ae_gltf`, `crates/ae_model`.
- **Physical sky and atmosphere.** Timberdoodle's README section "Skybox", which implements
  Hillaire's scalable atmosphere LUTs plus a temporally accumulated cubemap; [Hillaire
  2020](https://sebh.github.io/publications/egsr2020.pdf). Our code: `shaders/water.frag`,
  `shaders/terrain_shading.glsl`, `src/lighting.rs`; there is no sky pass today.

### Decisions fixed for this pass

- **No mesh or task shaders for now.** Meshlets are still allowed; they are culled and drawn with
  compute and indirect indexed draws. Do not add a mesh/task-shader path, a shader-object path, or a
  device requirement for either. This is also why the meshlet plan below uses one indirect draw per
  cluster, grouped by mesh/material, rather than one mesh-shader dispatch.
- **Visibility buffer: not now.** It is recorded as a deliberately skipped item with a gate for
  revisiting it, not as a milestone. The slides above are the reference for the complexity side of
  that decision.
- **The game-facing graph stays declarative and hardware-agnostic.** It says which passes exist and
  which resources they read and write. It does not say `async = true`, `split_barrier = false`, which
  queue to use, or how barriers are merged. Those are engine policies chosen from the device and the
  loading probe (RG7/RG11). The topology signature, goldens and content hash must not change with the
  machine.
- **Keep per-pass command buffers and parallel recording.** Daxa records a batch into one command
  buffer; we record one pass per primary command buffer and submit them in baked order. A barrier at
  the head of the first pass of a batch still orders later command buffers in the same submission.
  Do not give up the parallel recording to copy Daxa's recording shape.
- **Whole-resource state, no subresource tracking.** The blog recommends this and our state machine
  already does it. Static material/model textures stay in the bindless registry, not in the graph.
- **No full Vulkan heap aliasing yet.** RG4 first relaxes the exact-descriptor match without
  `VK_IMAGE_CREATE_ALIAS_BIT`. Full offset-based aliasing is a later, separately measured step.

### RG1. Store resource timelines explicitly, then group reads

**Why.** `bake::analyze` already walks the declaration order and tracks the last writer and the
readers, but it throws away the ordered access list. Keeping a per-resource timeline makes the next
items much simpler and lets consecutive reads share one merged layout and one merged visibility
barrier. This is the blog's central data structure, not just an optimization.

**Plan.**

- In `crates/ae_framegraph/src/bake.rs`, add:

  ```rust
  struct TimelineAccess {
      pass: PassId,
      role: Role,
      usage: Usage,
      discard: bool,
      read_group: Option<u32>,
  }

  struct ResourceTimeline {
      accesses: Vec<TimelineAccess>,
  }
  ```

  `Analysis` carries `timelines: Vec<ResourceTimeline>` beside `deps` and `edges`. Build it in the
  same traversal as `analyze`: every intent appends one entry, in declaration order.
- Group consecutive reads of one resource. A read group records the merged pipeline stages, merged
  access flags, the first and last pass, and one layout that every read role accepts. Suggested
  layout choice:

  | Group contains | Layout |
  | --- | --- |
  | `DepthRead`, or `Sampled` of a depth image, only | `DEPTH_STENCIL_READ_ONLY_OPTIMAL` (valid for sampling and for dynamic-rendering depth read) |
  | only `Sampled` (colour) | `SHADER_READ_ONLY_OPTIMAL` |
  | any `StorageImageRead` | `GENERAL` |
  | any `TransferSrc` | `GENERAL` |
  | mixed depth and transfer/storage reads | `GENERAL` |

  This is a per-resource/per-group choice, not a blanket move to `GENERAL`. The blog's
  recommendation to use `GENERAL` if you can is the fallback when no more specific layout covers the
  group.
- Do not make reads depend on each other. A read group is one logical access for dependency and
  scheduling purposes; the group's `min` and `max` scheduled levels are enough for a later writer.
- Store the chosen read layout in `BakedGraph` (for example `read_layouts: Vec<Option<vk::ImageLayout>>`)
  and use it in `Role::usage` overrides for baked accesses. `Role::usage()` remains the default for
  accesses outside a group.
- Update `crates/ae_render/src/executor.rs::sampled_layout` to return the bake's read layout, not the
  first `Role::Sampled` it finds. The descriptor's `image_layout` must match the layout the graph
  actually leaves the image in.
- A concrete existing case is the water depth read in `render/default/src/lib.rs`: the underwater
  particles sample `depth` (`Sampled`, lines around 458/474), then `water` uses the same depth image
  as `depth_read` (around line 485). That is a `SHADER_READ_ONLY_OPTIMAL ->
  DEPTH_STENCIL_READ_ONLY_OPTIMAL` read-to-read transition today. A single depth read layout removes
  it.
- The first version only needs the timeline, the read groups and the merged layouts. The barrier
  emission for a group is completed by RG3; until then the state machine may still emit a barrier
  when a later read uses a stage that has not seen the write. That is correct, just not yet minimal.

**Tests.** Timeline shape and read-group merging in `ae_framegraph` unit tests; the existing barrier
tests extended for a merged layout; `render/default` captures byte-identical with the merged depth
layout; zero validation messages. No timing gate until the user consents.

**References.** Blog "Resource timelines form the graph", "Grouping accesses", "Image layout
tracking"; Daxa `src/utils/impl_task_graph.cpp`.

### RG2. Experiment: replace the greedy reorder score with ASAP levels

**Why.** `bake::reorder` (`crates/ae_framegraph/src/bake.rs:516`) is a greedy list scheduler. It
preserves dependencies and prefers consumers near producers, but it does not produce explicit
batches and does not guarantee the critical-path minimum number of barrier boundaries. The blog's
"schedule as early as possible" is simple and gives the minimum number of batches:

```
level[pass] = max(level[dependency] + 1), or 0 when the pass has no dependency
```

This is longest-path layering over our existing `analysis.deps`, which already contains read-after-
write, write-after-read and write-after-write edges.

**Plan.**

- Compute `level` for every reachable pass after `topological_from_roots`. Schedule in level order.
- Inside a level, order deterministically:
  1. by `PassKind` rank (`Transfer`, `Compute`, `Graphics`, `Present`), so equal kinds are adjacent;
  2. by the original topological index (or the pass declaration index) as the tie-break.
- Keep `conditional` passes in the plan. Levels assume they run; skipped passes still record no
  barriers and change no state, as today.
- Keep the existing `edges` for the `.dot` output and diagnostics. The level schedule changes pass
  order, so the golden `.dot` files are expected to change; verify the captures stay byte-identical
  unless a pass order change is meant to alter a blend.
- First land it behind a bake option (`PassOrder::Greedy` vs `PassOrder::AsapLevels`) so the two can
  be compared on the same scene. The final default is chosen by the gate below.
- Do not merge command buffers. The per-pass recording and the one-submit order stay.

**Why kind sorting is part of this item.** Passes in one level are independent, so any order inside
the level is legal. Grouping by kind reduces NVIDIA subchannel switches, which the blog reports as a
drain distinct from barriers. It is free to try once levels exist; if it hurts on our scenes, keep
level order without the kind sort and record why.

**Tests.** A unit test with two independent chains and one with several attachments, checking the
level numbers and the barrier count; `.dot` goldens regenerated only for the intended order change;
GPU captures byte-identical; `ae-tool bench-diff` with the user's consent. The deterministic gate is
the barrier count per frame, not wall time.

**References.** Blog "Batching passes", "Reordering passes", "Scheduling access groups", "Avoiding
subchannel switches"; Daxa `src/utils/impl_task_graph.cpp`.

### RG3. Experiment: batch-level barrier planning

**Why.** `barriers::pass_barriers` (`crates/ae_framegraph/src/barriers.rs:221`) and
`executor::emit_barriers` (`crates/ae_render/src/executor.rs:1165`) emit one barrier call per pass,
placed as late as possible. That is correct and already better than a barrier at every batch
boundary for overlap, but it can emit several calls for one logical boundary: for example a vertex
read and a fragment read of the same write in the same level can each get a barrier because the
write has not yet been made visible to the second stage.

**Plan.**

- Add a barrier placement mode:

  ```rust
  enum BarrierPlacement {
      Late,      // today: before each pass, as late as possible
      PerLevel,  // one merged list before the first recorded pass of each level
  }
  ```

  Put it in the executor config/policy, not in the render ABI.
- With `PerLevel`, after the skip set is known, walk each level's accesses in order, simulate the
  same `AccessState`, and produce one merged barrier list. Merge read visibility stages and access
  masks for every read in the level, and merge barriers that name the same source/destination.
  Attach the list to the first recorded pass of the level. If that pass is skipped, attach it to the
  next recorded pass; a level with no recorded pass emits nothing and changes no state.
- A barrier recorded at the head of a level's first command buffer orders the later command buffers
  in the same submission. No command-buffer merging is needed. Keep the serial barrier planning and
  the parallel per-pass recording.
- Caveat from the blog: moving a later pass's barrier to the start of a batch can delay independent
  work that could have overlapped the previous batch. Split barriers are the advanced fix, but the
  blog found drivers often treat them as normal barriers at the wait point. Treat `PerLevel` as an
  A/B experiment, not as an automatic replacement for `Late`.
- The gate: same captures, zero sync-validation messages, fewer barrier calls and fewer barrier
  bytes, then a timing comparison with consent. If `PerLevel` is not a repeatable win, keep `Late`.

**Tests.** A barrier-count test per level for a graph with two read stages and one write; a
conditional-pass test where the first pass of a level is skipped; sync validation; captures
byte-identical; `ExecutorStats::barriers` and a new per-level count.

**References.** Blog "Batching passes" and "Splitting barriers"; Daxa's task-graph barrier
generation.

### RG4. Size-aware transient aliasing

**Why.** `bake::assemble` (`crates/ae_framegraph/src/bake.rs:627`) only reuses a physical allocation
when `candidate.desc == resource.desc`. Only identical images and buffers alias. The blog's aliasing
result (about 350 MB, half of Timberdoodle's transient memory) comes from aliasing different-sized
resources by lifetime, not just identical ones. We can capture most of that without Vulkan memory
aliasing.

**Plan, first step (safe, no `VK_IMAGE_CREATE_ALIAS_BIT`).**

- Relax physical compatibility:
  - Images: same format, aspect, samples, mip count and layer count; usage is the union of the
    members; extents may differ. The physical image is created at the maximum extent of its members.
  - Buffers: same usage family; the physical buffer is created at the maximum size; a member's
    binding uses its own size (offset 0 is enough for the first version).
- Create one `vk::ImageView` per logical member over the physical image, at the member's extent. The
  physical image owns the base object; the executor keeps member views. `Binding::Image` uses the
  member view and the member's logical extent, not `image.desc.extent()`. Attachments and render
  areas use the member extent.
- Register one bindless sampled/storage handle per logical member pointing at its view and the
  merged read layout. `sync_graph_handles` already keys handles by resource name; the view is the
  only change.
- Allocation order: sort transient resources by lifetime length descending, then first use, then
  resource id; first-fit the lowest compatible physical slot whose `physical_end < first`. This is
  the blog's "fill the glass with the big grains first" heuristic. Keep the existing deterministic
  tie-breaks.
- `BakedGraph::estimated_bytes` should use the format's bytes per texel instead of a flat 4, so the
  comparison is meaningful. A small format-size table is enough; unknown formats can stay at 4 with
  a comment.
- Add the blog's wiggle as a second, separately gated step: after levels are stable, sweep the
  passes that can move without changing the level structure, back to front, moving a pass later one
  level while total `lifetime_batches * bytes` decreases and no dependency or kind constraint
  breaks. This is a heuristic; make it opt-in until it is measured. It needs RG2's levels to be
  meaningful.
- Do not do full 2D offset-based heap aliasing yet. That needs `VK_IMAGE_CREATE_ALIAS_BIT`, memory
  type compatibility checks, `vkBindImageMemory2`, and careful synchronization between alias
  members. It is a separate experiment after this step's numbers are known.

**Tests.** Extend the existing aliasing tests in `bake.rs`: different extents alias; different
formats do not; buffers of different sizes alias; a member's view/extent is the logical one; captures
are byte-identical; validation clean. Report `estimated_bytes` before/after and the physical image
count. A resize/rebake test keeps handles valid. Timing is not a gate; memory is.

**References.** Blog "Aliasing memory" and "Wiggling passes for aliasing"; Daxa
`tests/2_daxa_api/6_task_graph/transient_overlap.hpp`; Vulkan memory-aliasing rules for the later
full-heap option.

### RG5. Check Timberdoodle's VSM and measure it against ours

**Why.** Ours is a working VSM variant, not a cascaded shadow map: three nested 2048² clipmaps,
2,048 shared 64² pages, page snapping, page cache and dirty-page caster culling. Timberdoodle has a
much larger VSM (16 overlapping 4096² cascades, 128² pages, virtual/physical page tables, page
caching, 2D wraparound addressing, hierarchical page buffer). The useful question is not "port their
scale"; it is which of their cache and culling mechanisms improve our unit shadows, and what they
cost.

**Scope caveat.** Our terrain shadows are an exact heightfield shadow and our VSM covers unit
casters only. Timberdoodle's VSM covers all opaque geometry. Compare the page/cache algorithms and
the unit-caster path, not total frame times or total VRAM. Do not copy their 16 cascades or 4096²
resolution unless our camera range and quality target argue for it.

**Plan.**

1. **Read and map.** Read `src/rendering/virtual_shadow_maps/` and the README section. Write a short
   feature matrix in `docs/` (or a PLAN progress note) with: cascades and page size, virtual page
   table / physical page table, allocation, page caching, wraparound, dirty-bit hierarchy, caster
   culling, receiver sampling, filtering, point lights, reflection, debug views. Map each row to our
   `shadow.rs` and `shaders/shadow_*`. If a Timberdoodle build is feasible here (Daxa, assets and a
   scene with comparable caster counts), capture its VSM debug views and page statistics too;
   otherwise the comparison is our implementation of its two mechanisms against our baseline, and
   the source/code comparison is recorded as such.
2. **Implement two feature-gated experiments on our side.**
   - **2D wraparound addressing.** Our `shadow_bounds.glsl` computes page coordinates relative to
     the moving light-space origin. A page-sized camera pan shifts every page's table coordinate, so
     cached pages do not stay at the same address. Wrap page coordinates modulo `SHADOW_LEVEL_PAGES`
     and store a per-cascade page offset, as Timberdoodle does; only pages entering at the edge are
     new. Update receivers, the allocator, the dirty mark and the cache reuse together.
   - **HPB (hierarchical page buffer).** Timberdoodle's `gen_dirty_bit_hiz.hlsl` reduces the dirty
     bit into a hierarchy. Our `shadow_cull.comp` loops every page a caster touches. Build a
     max-reduction of the dirty bit (and, if useful, the backed/unbacked state) over the page table
     and test caster bounds against the hierarchy before the per-page loop.
3. **Measure each alone and combined**, with the user's consent, on the same camera path:
   - static camera; slow pan; fast pan; zoom across a clipmap octave; a camera cut/teleport; moving
     units; a terrain edit; pool pressure near exhaustion.
   - **Quality:** page pop/shimmer, missing or stale pages, acne/peter-panning, cascade transitions,
     thin casters, moving casters, off-screen casters, reflection (ours requests no pages today).
     Save captures and compare; a numerical difference is not enough without a look.
   - **Resources:** pool bytes, table bytes, backed/free/dirty pages, per-cascade occupancy, peak
     pool use, over-allocation. Add deterministic counters (requested, allocated, dirtied, redrawn,
     culled) so the comparison does not depend on wall time.
   - **Performance:** `shadows.prepare` (request/allocate/clear), `shadow_cull`, `shadows.draw`,
     and the page counters. Use `ae-client --bench` and `bench-diff`; do not use a single frame.
   - **Robustness:** camera cuts, map edges, resize, caster churn, page pool exhaustion, a moving
     sun if it is ever supported, several frames in flight, and zero validation messages. A cache
     mechanism that is faster but pops or leaks is rejected.
4. **Decide.** Adopt wraparound and/or HPB only where the measurements show a quality-neutral or
   quality-positive win with acceptable resource use. Keep the current path as the fallback and make
   the new path feature-gated at first. Do not change the `shadows.map`/`shadows.draw` graph contract
   just to carry the implementation detail.

**Files.** Ours: `crates/ae_render/src/shadow.rs`; `shaders/shadow_pages.glsl`,
`shadow_bounds.glsl`, `shadow_allocate.comp`, `shadow_cull.comp`, `shadow_mark.comp`,
`shadow_clear.comp`, `shadow_storage.glsl`, `shadow_write.glsl`, `unit_shadows.glsl`. Timberdoodle:
the paths in the source table above.

**References.** Timberdoodle README "Virtual Shadow Maps"; its `virtual_shadow_maps/` code; the
blog's aliasing/caching discussion for lifetime thinking (not VSM-specific).

### RG6. Physical sky and atmosphere

**Why.** We have no sky pass. The water reflects an analytic sky and the terrain/units use a sky
lighting term; a physical atmosphere gives a consistent sun, horizon, ambient and water reflection,
and it gives the exposure meter a physical sky instead of a tuned constant.

**Plan.**

- Add the Hillaire atmosphere LUTs as load-time or topology-time compute passes:
  transmittance, multiscattering, and the sky-view LUT for the current sun. These are static per
  sun/time-of-day; rebuild only when the sun or atmosphere parameters change.
- Add a `sky.view` pass that renders the sky into a colour target (skybox or fullscreen) for the
  frame. A sun disc is optional; if added, keep it in the HDR scene and let the existing bloom see
  it.
- Add a low-resolution ambient cubemap (or an equirect 2D equivalent if adding a cube sampled kind
  to the bindless registry is too much for the first cut). Convolve the sky into it, and accumulate
  it temporally with an exponential running average, as Timberdoodle does, so the cubemap is not
  noisy. Feed it to terrain, units and water ambient/specular in place of the constant sky.
- Keep the analytic sky as the fallback for graphs that do not declare the sky resources. A graph
  without sky must render as today; `water.frag` and `terrain_shading.glsl` need a specialization or
  a runtime branch for the fallback.
- Graph/ABI: new library resources and passes (`sky.lut`, `sky.view`, `sky.ambient`), a
  `DECLARE_SKY`/`when: sky` flag, both reference modules and graph files, and new goldens. The
  `display` handoff and the UI tail are unchanged.
- Photometry: the sky radiance is in physical units, exposed like the scene. Re-calibrate the
  sun/sky illuminance and the water's Fresnel/sky term against the existing `docs/lighting.md`
  numbers. The sky must not double-count the constant sky ambient after the switch.
- Tests: sun below the horizon, sun near the horizon, high sun; no NaN at the horizon; the LUT
  matches the analytic reference on a few directions; sky-off captures byte-identical to today;
  water reflection changes only where the sky is visible; ambient is stable after temporal
  accumulation; zero validation messages. Cost is measured with consent.

**References.** Timberdoodle README "Skybox" (Hillaire LUT + temporally accumulated cubemap);
[Hillaire 2020](https://sebh.github.io/publications/egsr2020.pdf); our `docs/lighting.md` for the
current calibration.

### RG7. Loading probe for split barriers and async compute

**Why.** The blog and Daxa both say the same thing: split barriers and async compute are
hardware/driver specific. Split barriers are often treated as normal barriers at the wait point, and
can add a second drain; async compute can help on one GPU and hurt on another. We should not decide
either from a paper. We also should not make the game author decide.

**Plan.**

- **Keep the game-facing interface transparent.** The render module declares passes, pass kinds,
  resources and accesses. It does not get `async`, `split_barrier`, queue indices or barrier flags.
  The engine chooses a `SyncPolicy` per device/driver and applies it in the executor. The policy must
  not change `FrameGraph::signature`, the bake, the `.dot` goldens, captures (for correctness) or
  the content hash.
- Add a load-time probe, after device creation and before the first frame graph bake. It is a small
  offscreen workload with timestamp queries, a fixed seed and a warm-up. It first checks capability:
  a compute-capable secondary queue family, timeline semaphores, `synchronization2`, concurrent
  sharing, timestamp support. If any is missing, mark that path unsupported and use the safe default.
- Measure four cases with the same small dependent compute/graphics workload:
  1. dependent passes with a normal barrier (baseline);
  2. the same with a split barrier (event begin/end);
  3. independent passes with no barrier, to see whether the hardware overlaps them at all;
  4. independent work on a second queue with timeline semaphores, against the main queue.
  Repeat, take a median, and require a repeatable improvement over the baseline, not a single
  reading. The probe is advisory: on a weak or ambiguous result, keep normal barriers and one queue.
- Store the result in an engine-side `SyncPolicy { split_barriers, async_compute, ... }`, with
  overrides for tests (`AE_SYNC_POLICY=normal|split|async`). Optionally cache it by device UUID,
  driver version and engine build; a cache miss reruns the short probe. The probe's timing run
  follows the measurement rule during development; its correctness tests (same pixels, zero
  validation messages) run without a timing assertion.
- **Async execution, if the policy enables it.** Follow Daxa's manual model rather than a fully
  automatic scheduler: split the graph into sections that end in a submit; no reordering across a
  section; an engine-chosen pass may run on the async queue only when every resource it touches is
  confined to that queue within the section; transfer access at submit boundaries with concurrent
  sharing. Candidate engine passes are light clustering, particle simulation, and possibly shadow
  page preparation, but only after a dependency audit. Keep submits to a minimum.
- **Split barriers, if the policy enables it.** Begin a split barrier right after the producer and
  end it immediately before the consumer; combine ends with normal barriers at the batch boundary.
  Do not split a barrier when the wait is already hidden by independent work. The probe decides
  whether the driver actually benefits.
- The first implementation only needs the `SyncPolicy` plumbing and the probe result; no graph
  reordering or new ABI. If the probe says no, the executor uses today's path.

**Tests.** The probe's workload is deterministic and validates; forcing each policy renders
byte-identical frames; synchronization validation is clean for both; the probe result cannot change
the bake/signature; a device without secondary queues falls back cleanly. Timing gates only with
consent.

**References.** Blog "Splitting barriers" and "Using async compute and multiple queues"; Daxa's
multi-queue task graph and `src/utils/impl_task_graph.cpp`; Vulkan `synchronization2` and timeline
semaphore rules.

### RG8. meshoptimizer geometry preparation and optional LODs

**Why.** The slides' "we're vertex bound" checklist is directly applicable: cache-efficient
geometry, packed vertices, suballocated buffers, LODs and occlusion culling are cheaper than adding
another geometry pass. We already have GPU culling; this item fixes the geometry itself.

**Progress.**

- Vertex cache and fetch order — done (2026-11-30). `ae_gltf/src/optimize.rs` runs
  `meshopt_optimizeVertexCache` and then `meshopt_optimizeVertexFetch` on each primitive in the
  offline converter. The library is the `meshopt` crate, which builds meshoptimizer 1.3 (C++) and
  is a dependency of `ae_gltf` only. It was chosen over the pure-Rust ports so the later steps use
  the upstream library. Static analysis on smooth-shaded test models (not in the content): ACMR on
  a 16-entry FIFO drops from 0.82–2.08 to 0.66–0.97, overfetch from up to 2.01 to at most 1.08;
  table in `docs/models.md` § Measured. The Fox is flat-shaded and unindexed (no corner shared),
  so its converted model is byte-identical. Frame time not measured.
- Not built yet: overdraw order, attribute packing, LODs (the rest of the plan below). Open
  questions: whether blended primitives should keep their source triangle order (today they are
  reordered like the rest); whether the Fox should share corners, with flat normals derived in the
  shader, so the cache step can help it.

**Plan.**

- Add a geometry preparation step in `ae_gltf`/`ae_model` (load time, or an offline tool; keep the
  source glTF as content and cache the derived buffers by source hash + settings):
  - `meshopt_optimizeVertexCache`, `meshopt_optimizeVertexFetch`, and
    `meshopt_optimizeOverdraw` with a measured threshold; reorder indices and vertices together.
  - Pack attributes to the smallest sensible types: positions (quantized with a per-model scale and
    offset), normals/tangents (octahedral 16-bit), UVs (16-bit or 32-bit when needed), colours
    (8-bit), joints (8/16-bit), weights (8-bit normalized); decode in the shader. Pad each vertex
    stride to a multiple of 32 bytes (the slide's checklist) and measure the trade against memory.
  - Suballocate the model's vertex/index data from one large buffer and draw with offsets, rather
    than one small buffer per mesh.
  - Build optional LODs with `meshopt_simplify` (or `simplifySloppy` where the former refuses) in
    the bind pose; re-index every attribute and validate skin weights after simplification. Use
    `meshopt_simplifyWithAttributes` where UV or skin seams must be respected. Record each LOD's
    error and bounds, and stop at the error threshold or the requested count.
- **LOD count.** Let the game specify it per model through import/model settings: `lod_count` from 0
  to 8, default 4; 0 and 1 mean no LOD. A game-wide default may override the engine default. The
  engine validates the count and refuses an impossible LOD chain. This answers the "game specifies
  how many?" question; confirm the default and cap with the user before locking the content format.
- **LOD selection.** Select by projected pixel error, not distance. Project each LOD's bounding
  sphere/box with a rotated view (so camera orientation does not change the choice), compute its
  pixel size, and multiply by the LOD's error. Choose the coarsest LOD whose error stays under the
  target (start at about one pixel), with a hysteresis band or a short hold to avoid flapping at the
  threshold. Do this on the CPU per instance first (simple, deterministic, enough for 10k units) or
  in the game's unit cull shader; expose the LOD metadata in the model table either way. The engine's
  renderer must not depend on the sim.
- `ae_gltf`, `ae_model` and `models.rs` get the packed layout and LOD table; `units.rs`/the game's
  unit cull get the selected LOD index. The model cull sphere covers every LOD and every animation
  frame; the pose pass stays as it is.
- Do not add mesh/task shaders for LOD or culling. The existing indirect draws and one-draw-per-
  command path remain.

**Tests.** Vertex-cache/overdraw/quantization unit tests; decode matches the CPU source within the
chosen tolerance; LOD error is monotone and the selected LOD changes at the expected projected size;
the cull sphere covers all LODs; captures at LOD transitions; zero validation messages. Measure
memory and frame time only with consent.

**References.** Slides "Why you should never…" (mesh preprocessing) and "Why you should _still_…"
(the "we're vertex bound" checklist); Timberdoodle README "Mesh Preparation" and "CPU Side Drawing /
LOD Selection"; meshoptimizer documentation.

### RG9. Meshlets with bounding-box and cone culling (after RG8)

**Why.** Meshlets cut vertex work and make culling granular without a visibility buffer. The slides
give the recipe: generate clusters with meshoptimizer, store a bbox and a bounding cone per cluster,
cull the bbox against the frustum/HiZ and the cone against the camera, then append the survivors to
per-mesh/material indirect command buffers. No mesh shader is required.

**Plan.**

- Preprocess each mesh (or each LOD) with `meshopt_buildMeshlets` and
  `meshopt_computeMeshletBounds`; start with 64 vertices and 64 triangles per meshlet (the slides
  use up to 126 triangles; tune on our models), and store the vertex/index range, bbox and cone.
- Compute culling:
  - bbox vs frustum; add a HiZ/depth-pyramid test when a depth pyramid exists (it is not part of
    this pass);
  - cone test from the slides:
    `dot(normalize(apex - camera_position), cone_axis) < cone_cutoff`, or the equivalent
    `axis.w >= 1.0` early-out. Use meshoptimizer's normalized cone values exactly.
  - backface and degenerate/small-triangle rejection where it pays.
- Append visible clusters to a per-(mesh, material) command buffer with an atomic counter. Each
  cluster is one indirect indexed draw. Group by mesh/material so state changes are minimal. Do not
  use mesh/task shaders.
- Our render ABI currently records one draw per indirect command and treats multi-draw indirect as
  optional. Add the smallest path that works: a batch draw of N indirect commands, or a loop over
  commands in the engine's recorder; gate it on `multiDrawIndirect` only if it is actually used. The
  game's graph still declares one indirect buffer/pass.
- Skinned units are the hard case: bind-pose meshlet bounds can be too tight after posing. Start
  with static/rigid models and darts, or use conservative bounds over all clips; do not claim
  meshlet culling for skinned units until a pose-aware bound or a pre-skinned path exists. This is
  the same skinning caveat Timberdoodle notes for visbuffers.
- Build LOD-specific meshlet sets if LODs exist; select the LOD first, then cull its meshlets.

**Tests.** CPU reference culling vs GPU (the existing `units_cull_matches_the_cpu_reference` pattern):
bbox frustum, HiZ, cone, and an off-screen/behind-camera cluster; a cluster whose cone faces away is
rejected; an empty/overflowing command buffer is refused; captures are byte-identical when culling
is disabled; zero validation messages. Do not measure before consent.

**References.** Slides "Why you should never…" (mesh preprocessing, cluster instancing, cone apex
test); Timberdoodle README "Visbuffer Geometry Pipeline" (meshlet generation, culling, work
expansion); meshoptimizer.

### RG10. Visibility buffer: skip for now

**Decision.** Do not build a visibility buffer in this pass. The current renderer is forward/
clustered and the slides' follow-up is explicit that a visibility buffer adds streaming, skinning,
vertex-format and material-complexity problems; it is justified for pixel-sized triangles, not as a
general cleanup. Revisit only if, after RG8/RG9/HiZ, the renderer is demonstrably vertex- or
overdraw-bound and the simpler path is exhausted. Keep the item here so the decision is not
forgotten. The branch `feat/depth-prepass` now builds one ("Depth prepass and visibility
buffer"): the depth prepass writes an `R32G32_UINT` buffer naming each pixel's surface, and the
terrain and the units are shaded from it in compute, the pixels grouped by kind (the only path;
the branch's other modes are removed). At 1280x720 in `--battle2`, run back to back with master, it takes 32% less time than
master's terrain and units near and mid (about 0.5 ms; 8–9% of the frame) and the same far.

**Gate to reopen.** A measured scene where meshlet/LOD/HiZ culling is already on and the remaining
cost is dominated by shading the same triangle multiple times or by vertex work that clustering
cannot remove. Then compare a visbuffer prototype against the forward path on that scene, with
capture quality and cost, before changing the architecture.

**References.** Slides "Why you should _still_ never use deferred shading" (the visibility-buffer
complexity section); Timberdoodle README "Visbuffer" for what the full path entails.

### RG11. What the game-facing interface may say about sync

**Decision: nothing about async or split barriers.** A render module declares:

- passes and their `PassKind` (graphics, compute, transfer);
- resources and their classes (transient, persistent, external, backbuffer);
- each pass's resource accesses and roles;
- conditional/root information and its programs.

The engine owns queues, submissions, barrier placement, layout transitions, aliasing and the choice
of split/merged barriers. This keeps content portable across GPUs and drivers, keeps the topology
signature and goldens stable, and keeps correctness out of game code. A game cannot know whether a
given driver's split barrier is real or a no-op.

If a semantic hint is ever needed, it must be a correctness/visibility property, not a performance
switch. The only candidate in this plan is `write_concurrent` for genuinely disjoint or atomic
writes: the graph cannot infer that two writes are safe to overlap, so the pass should be able to
say it. Even that is opt-in and versioned; it is not `async = true`. Do not add it until a real
multi-writer pass needs it.

The engine may expose `SyncPolicy` through `ExecutorConfig`/environment variables for tests and
diagnostics; that is not part of `ae_render_abi`, and a game module cannot read or set it. A future
"latency-tolerant pass" hint can be considered only if a game's pass genuinely benefits from a
different queue and the engine can prove resource confinement; it is not needed for M18 or this
plan.

### RG12. Upscaling in the graph (FSR, XeSS)

**Why.** Every scene renders at the swapchain's native size today; at 4K this forward+ frame
(terrain, water, units, particles, bloom) is fill-bound long before its quality asks for it. A
temporal upscaler (AMD FSR 2/3.1, Intel XeSS) rebuilds a native-looking image from a smaller
internal render; a spatial upscaler (FSR 1's EASU + RCAS, or an owned filter) needs no history and
is the low-risk first step. The engine should own both as library passes, and the host should
insert them at the one place in the chain where they are correct, so the game-facing graph stays
declarative and no module names an upscaler or its internals.

**Candidates to survey.**
- **AMD FidelityFX Super Resolution.** FSR 1 is spatial: one EASU pass and RCAS sharpening, no
  jitter, motion vectors or history, so it drops into today's chain and is the first step. FSR
  2/3.1 is temporal: jittered projection, per-pixel motion vectors, depth, exposure and reactive
  and transparency-and-composition masks; FSR 3.1 decouples the upscaler from frame generation.
  Frame generation (FSR 3) and the ML path (FSR 4, RDNA4) are out of scope. Check the licence,
  whether the release ships SPIR-V/Vulkan or HLSL only, and what its HLSL would add to the
  toolchain (dxc beside glslc, or a port to our GLSL).
- **Intel XeSS.** XeSS 2's super-resolution is temporal with the same inputs; its SDK ships a
  library with a Vulkan backend and a DP4a path for non-Intel GPUs. Weigh the binary dependency,
  licence and cost against FSR. Not DLSS: NVIDIA-only and proprietary, though it consumes the
  same inputs, so the plumbing should serve any of them.

**Where it sits.** The scene is stored exposed HDR (RGBA16F) at the camera EV, with separate glow
and bloom, then `post.tonemap` writes the display and `post.encode` the target. A temporal upscaler
runs before the tonemap, on the stored scene (a fixed exposure, as its history wants), and the
tonemap samples the upscaled result. A spatial upscaler (FSR 1, NIS) does not use that slot: both
vendors' guides place it after the tonemap, on display-referred values, which is where the built
render scale runs (below). The post module's grade and
vignette stay after the tonemap, so they work at the output size and are never upscaled. Decide the
bloom: built at the internal size (cheaper, softer) or at the output's from an upscaled scene. The
particles' half-resolution composite is inside the scene, so their result is upscaled with it
unless they move after the upscale, in which case their depth-aware composite needs
output-resolution depth.

**Inputs the temporal path needs.**
- **Jitter**: a per-frame subpixel offset in the projection. Every consumer of the projection must
  use the jittered one or account for it: the culling planes (a margin), the light clusters' tiles,
  the terrain's error metric, the water's mirrored camera and the shadow cascades. The upscaler
  removes the jitter for its output.
- **Motion vectors**, one texture: terrain needs camera-only motion (the previous view-projection)
  and a reactive mark where its LOD pops, with an edit's cells marking themselves; units and models
  have the previous position and rotation in the stream and the pose pass evaluates two tick
  records, so a vertex can project its previous and current positions; water's analytic waves
  either give a velocity from the wave field or are marked reactive; particles are marked reactive
  or composite after the upscale; the sky uses the previous view-projection at infinite depth.
- **Depth**: check each SDK's convention against our infinite reverse-Z buffer (FSR 2/3 and XeSS
  both have reversed and infinite-depth flags; ours must set them or convert).
- **Masks**: a conservative reactive mask over water, particles and LOD transitions first, then
  narrowed by measurement. It is deterministic data, never a timing choice.
- **History resets**: resize, graph rebake, observer switch, camera cuts (minimap jumps and the
  client's presets), a pause (wall time moves, the image does not) and the first frame. A hash of
  the drawn tick, the camera and the observer is the cheap trigger.

**Resolution policy.** The internal size is a per-frame setting (a scale of the output, or explicit
width and height) with the usual presets (native, quality, balanced, performance) mapped to the
upscalers' recommended scales. The scene, depth, glow, particles and the bloom's input follow the
internal size; the output, the UI (M8) and the swapchain stay native. Bench records carry the
internal scale beside the frame so `bench-diff` compares like with like, and a `--bench-upscale`
switch sets it. Dynamic resolution is a later decision, changes the graph only at a safe boundary,
and is never chosen from a single frame's time.

**Graph and ABI.** Library passes (`upscale.spatial`, `upscale.temporal`) and library resources
(motion vectors, reactive mask, history and output images) sized by the host as the water and
shadow images are. `DECLARE_UPSCALE` carries the preset and the spatial/temporal choice; graph files
take `when: upscale`; both reference modules and both `.graph.json` files declare it; new `.dot`
goldens. `library::check` rejects a temporal upscaler without motion vectors, a scene at the
output's size with an upscaler that expects a smaller one, an upscale after the tonemap, and a
graph whose output is not the upscaler's. A module that declares nothing renders as today, native.

**Tests.**
- Upscaling off: captures byte-identical to today.
- The spatial path at scale 1 matches the native frame within a code or two; a resolution chart's
  edges land where the kernel puts them and RCAS's halos are bounded.
- The temporal path on a still camera advances its history without changing the image beyond float
  noise; a pan and a walking unit leave a bounded luma delta behind the mover, not a ghost.
- A teleport, observer switch, resize, pause and rebake each reset the history: the first frame
  after them equals a fresh run's.
- Geometry with jitter on equals the same capture with it off to the subpixel.
- Quality: paired native/upscaled captures at each preset in `overview`, `army`, `battle`,
  `water-close` and `near-fox`, looked at, with PSNR/SSIM recorded if useful; the gates are no
  shimmer on thin geometry, no ghosts behind units, and acceptable water and particles.
- Validation and synchronization validation silent at every preset; cost from `bench-diff` at
  1280×720 and 1440p, with the user's consent.

**References.** [AMD FidelityFX SDK](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK)
(FSR 1/2/3 sources, licences, integration guides); [Intel XeSS](https://github.com/intel/xess)
(SDK, Vulkan backend, DP4a path). Ours: `post.tonemap`, `post.encode`, `exposure`, `bloom`,
`particles`, and the camera in `ae-client` and `ae_render`'s terrain renderer for the chain, the
half-resolution composite and where the jitter must go.

**Built (2026-12-12): render scale and sharpening in the tail** (`ae_render::scaling`,
`ae-client --render-scale S --sharpen X`). The spatial step, with NVIDIA Image Scaling (NIS SDK
v1.0.3, MIT, vendored in `crates/ae_render/shaders/nis/`) in place of FSR 1's upscaler and our own
contrast adaptive sharpening (after AMD's CAS) in place of RCAS:

- The scene module declares its graph for the internal size (the output's size times S, 0.5 to 2
  per axis) and sees nothing else. The camera and the terrain LOD's pixel scale follow the output.
- The engine's tail takes the game's `display` at that size. Below 1, `upscale` runs NIS's
  NVScaler at its lowest sharpness. Above 1 (supersampling), `downscale` averages each output
  pixel's footprint by area (a 2×2 box at 2; `shaders/downscale.comp`). With `--sharpen` above 0,
  `sharpen` (`shaders/cas.comp`) runs at the output's size after either (0 skips it). Then the UI,
  the encode and the present run at the output's size as before.
- NVScaler runs in NIS's linear HDR mode in SDR and HDR alike, because `display` is linear light in
  paper-white units in both. The mode's luma (`sqrt(Y) × 0.2828`, which takes 1.0 as 80 nits) is
  scaled by `sqrt(paper white / 80)` in HDR. NVScaler's output is clamped to the range of the 2×2
  source texels around its sample, as FSR 1's EASU does, in place of the SDK's 0 to 12.5; without
  it the scaler's own lobes left 0.9% of the units' pixels near black (table below). The SDK's
  header has two changes for these, each an `#ifndef`: `kHDRCompressionFactor` and `NVCLAMP`.
- The sharpen pass is CAS's filter rewritten as plain GLSL: four neighbours through a negative
  weight, scaled by `sqrt` of the room between the five pixels' luminance range and black or the
  peak. It filters `display / headroom` (1.0 at the display's peak, as CAS wants; headroom 1 in SDR)
  and scales back. Unlike CAS it clamps each channel to the five pixels' range, widened by an
  overshoot that grows with the sharpness: at 1, half the range above the brightest (at most halfway
  to the peak) and 0.15 of it below the darkest (at most 0.15 of the darkest). With the range alone,
  sharpness 1 after a supersample measured below the native frame's edge energy (31.7 against
  31.8); the dark side stays small because the near-black pixels come from undershoots there (an
  equal 0.5 on both sides left 5.7% near black at native, CAS 1).
- Why not NIS's sharpener, and why the clamps. In a 10,000-a-side battle at sun 3°
  (`--battle --sun-angle 3`, camera 1750,1850,1003,0.78,0.95, 40 s, 1280×720 SDR), on the
  foreground army's pixels (62,656, masked as not-grass in the native frame). Edge energy is the
  mean absolute luminance step to the right and down neighbours (sRGB 8-bit values), over the
  army's region and over a patch of bare ground:

  | mode | units' mean | darkest 10% | near black (< 0.01) | army edges | ground edges |
  | --- | --- | --- | --- | --- | --- |
  | native | 0.145 | 0.027 | 0.0% | 31.8 | 23.7 |
  | NIS NVSharpen 0.5 | 0.153 | 0.011 | 9.4% | | |
  | CAS 0.5, unclamped | 0.140 | 0.006 | 14.0% | | |
  | CAS 0.5 (built) | 0.149 | 0.023 | 0.2% | 37.8 | 31.0 |
  | CAS 1 (built) | 0.145 | 0.021 | 0.6% | 41.9 | 37.1 |
  | render scale 2 | 0.174 | 0.049 | 0.0% | 27.8 | 28.3 |
  | render scale 2, CAS 0.5 | 0.171 | 0.041 | 0.0% | 34.3 | 38.2 |
  | render scale 2, CAS 1 | 0.171 | 0.038 | 0.0% | 39.3 | 46.4 |
  | render scale 2, CAS 1, range clamp only | 0.169 | 0.042 | 0.0% | 31.7 | 33.9 |
  | render scale 0.67 (NVScaler, clamped) | 0.180 | 0.038 | 0.0% | 23.8 | 15.8 |
  | render scale 0.67, CAS 0.5 | 0.179 | 0.030 | 0.0% | 28.7 | 20.4 |

  NIS's linear mode multiplies a pixel by its sharpened luma squared, so the undershoot at a small
  dark unit on bright grass is squared. Unclamped CAS keeps enough room there (a 0.03 pixel among
  0.4 neighbours has room 0.075, weight `sqrt` 0.27 of the lobe) to drive the pixel below 0, where
  it clips. Render scale 2 brightens the units' mean: units pick finer levels of detail and
  their edges average with the grass. Its box downscale softens edges about as much as the range
  clamp let CAS sharpen them, hence the overshoot.
- Tests: `scaling` unit tests (NIS's config port against the SDK's values, CAS's lobe, the size
  rules), and the GPU test `the_tail_scales_and_sharpens_the_display_in_sdr_and_hdr`. On the sloped
  terrain at 320×200 it compares upscale 0.5, upscale 0.5 with sharpen 0.5, supersample 2, sharpen
  0.5 and supersample 1.5 with sharpen 0.5 to the native frame in SDR, scRGB and HDR10 (paper
  white 203, peak 361). The mean luminance moves at most 0.0007 of 0.294. The mean absolute
  difference is 0.0025 (supersample 2) to 0.0075 (upscale 0.5 with sharpen 0.5). In HDR the passes
  at the output's size keep highlights above paper white (sharpen 0.5: 1.23). Validation and
  synchronization validation are silent. Not measured: cost (no benchmark run).
- Upscaled ground textures look softer than native: at the internal size they sample coarser mips.
  The game's samplers have no mip bias for the render scale (TODO).

### Order and gates

1. **RG1** (timelines/read layouts) — small, no ABI, removes read-to-read transitions. Land first.
2. **RG2** (ASAP levels + kind order) — small, changes order and goldens; keep it behind a bake
   option until captures and barrier counts compare.
3. **RG3** (per-level barriers) — after RG2; A/B against late placement.
4. **RG4** (size-aware aliasing) — after RG1's timelines; memory is the gate.
5. **RG7** (sync probe + policy plumbing) — can run in parallel with RG1–RG4; no graph ABI change.
6. **RG8** (meshoptimizer geometry + LOD) — after the graph work settles; content/cache decisions.
7. **RG9** (meshlets) — after RG8 and a HiZ; static/rigid first.
8. **RG5** (VSM comparison) — read/map first; implement wraparound/HPB only after the comparison
   plan and the user's measurement consent.
9. **RG6** (sky/atmosphere) — independent visual work; can be done before or after RG5.
10. **RG10** — no implementation; revisit only at the gate.
11. **RG12** (upscaling) — the spatial path can land early, independent of the graph items; the
   temporal path after the draws can write motion vectors, so after RG8/RG9 settle the geometry.

Each item gets its own commit and its own `docs:` commit for the PLAN/architecture/README update.
The graph items must keep `render/default`, both modules and both graph files rendering the same
pixels unless the change is meant to alter output; every GPU test runs with validation and
synchronization validation silent. The per-frame barrier count, physical bytes, page counters and
LOD levels are deterministic gates; wall time and GPU time are compared only with the user's
consent.

**Open decisions to confirm before implementation.**

- RG4: whether the first size-aware aliasing step is enough, or whether the full
  `VK_IMAGE_CREATE_ALIAS_BIT` heap is wanted after the measurements.
- RG5: which VSM quality target decides adoption (page pop vs memory vs draw time), and whether
  wraparound/HPB are allowed to change the page table or only the allocator.
- RG6: sun disc on/off, and whether the ambient cubemap is a cube or an equirect 2D texture in the
  bindless registry.
- RG7: whether the probe result is cached on disk or rerun per process; the proposed default is a
  short rerun with a safe fallback.
- RG8: LOD default/cap (proposed 4/8) and the sidecar/settings format the game uses to specify it.
- RG9: whether skinned units join meshlets before a pose-aware bound exists.
- RG12: FSR 1's spatial path first against FSR 2/3.1 or XeSS temporal; bloom at the internal or the
  output size; particles composited before or after the upscale; whether XeSS's binary SDK is
  acceptable beside FSR's source.

## Later improvements

- **Virtual shadow maps** (https://graphics-programming.org/blog/virtual-shadow-maps).
  - Opaque units use three nested 2048² clipmaps backed by 2,048 shared 64² pages.
    Receiver depth intervals in the camera frustum combine with caster bounds to determine
    demand. Each page's light-space column is clipped below by a ground floor: the lowest
    terrain in its footprint, read from the min/max pyramid, which terrain edits keep current.
    Receivers stand on the ground or above it, and the camera's projection has no far plane,
    so without the floor, columns passing under the visible terrain requested pages nothing samples.
    Above, a ceiling clips it at the highest receiver: the highest ground or water there plus the
    tallest unit (§ Which backed pages are read; a ceiling on the requests).
    Static pages are reused while their clipmap projection and physical slot remain stable.
    Animated casters and moved, removed or hidden units dirty the pages they affect.
  - The water reflection requests no pages, and units cast no shadows in it. Its upward,
    unbounded mirrored frustum used to fill the pool before the finest clipmap, because coarse
    levels are assigned first. In a level-tint capture (headless 1280x720, 10,000 scripted foxes,
    camera distance 47, default water settings), every caster page of the finest clipmap was
    unbacked and fell back to the next level, which has twice the texel size. After the change the
    whole view samples the finest clipmap.
  - The `shadows.map` resource is now an unsigned storage image. `shadows.prepare`
    allocates and clears pages and compacts model-caster lists before `shadows.draw`.
  - Still open for this path: depth-buffer page marking, page reuse across clipmap
    shifts, and migrating particle optical depth from its dense colour atlas to pages.
- **Anti-tiling of the terrain's material tilesets** — done (2026-11-16; a tileset degree since
  2026-11-21).
  - After Quílez's "texture repetition", technique 3: a smooth tiling noise texture (one fetch)
    indexes `degree × 8` offset (or rotated) versions of each layer's texture; two blend only near
    the steps, with a variance-preserving blend around the layer's mean. The degree (0..1) is a
    property of the tileset, not a specialization constant: 0 samples each layer once, 1 uses 8
    versions, and the shader always carries the path. Each layer's `directional` flag shifts
    instead of rotating, for textures with a direction (strata, ripples). There is no
    `--no-anti-tiling` switch; a degree-0 tileset is the comparison.
  - From above, the correlation at one repeat (above its baseline) falls 0.56 → 0.02 on mud and
    0.41 → 0.11 on grass at degree 1 (a tenth of the degree leaves 0.21 and 0.25: the knob is
    continuous), with mean and contrast within 1 %. Cost at degree 1, against degree 0: +45 µs
    close, +57 µs overview, +228 µs cliffs (720p; 186.0 → 231.3, 239.6 → 297.0, 503.0 → 730.7).
    The cliffs increase is mostly the rock layer, now anti-tiled as part of the tileset.
  - Not adopted: the first example's constant-overlap triplanar weights and RNM normals.
  - Details, the variants measured and not kept, are in `docs/antitiling.md`.
- **glTF loaded at run time; `.aemodel` removed** (decided 2026-11-16; after M11, before the
  pie-in-the-sky items, not immediately).
  - What: the engine loads `.gltf`/`.glb` from the content as it is; `ae_model`'s file format,
    `ae-tool model convert` and the client's conversion step go. The load does what the
    converter does now (layouts, merged primitives, tangents, joints), in memory.
  - Textures:
    - default: PNG/JPEG decoded at load into RGBA8 with mips;
    - option (a setting): KTX2. At engine start every PNG/JPEG texture not yet converted is
      encoded to a GPU format (BC7) and cached; later loads read the cache. Cache key: a fast
      hash of the source bytes (xxh3-128, already in the engine, rather than SHA-512), plus the
      encoder and its settings, so a new encoder version re-encodes. The cache is local, never
      synced content. The first start with many textures is slow (BC7 encoding); encode on the
      job pool and show progress.
    - KTX2 with Basis (`KHR_texture_basisu`) in a glTF: accepted, so the engine needs a Basis
      transcoder to BC7 (decided 2026-11-16). Candidate: the pure-Rust `basisu` crate (0.1.0,
      a port of the C++ transcoder, upstream v2_1_0, claims bit-exact; very new): compare its BC7
      output with the C++ transcoder's on the test textures. Fallback: the C++ transcoder the
      converter links now (`basisu_c_sys`, transcoder only). Writing our own (UASTC to BC7 is
      the small part, ETC1S the large one) only if both fail.
  - Axes: the synthetic root takes glTF's Y-up to the engine's axes (and any unit scale) at
    load, so nothing downstream converts.
  - Rigid and skinned layouts stay as they are.
  - `KHR_materials_emissive_strength`: folded into the material's emissive factor.
    `KHR_texture_transform`: folded into the UVs at load when every texture of a material that
    reads that UV set has the same transform; otherwise the material keeps the transform (a
    per-texture 2x3 in the material table) or the load warns. To decide when such a model shows
    up.
  - Clips: kept on the CPU only (M14), not baked for the GPU.
  - Costs to measure: load time per model (the Fox reads in 0.08 ms as `.aemodel` today; parsing,
    PNG decoding, mip generation and tangents now happen at every load), and the client's size
    (glTF parsing and image decoders linked in). If load time asks for it, the processed
    geometry can go into the same local cache; the cache is an implementation detail, not a
    content format.
- **Effects follow the sim's speed** (requested 2026-11-16) — done (2026-11-16): with a live
  unit stream, the frame's effect time is the sim time drawn
  (`InstanceStream::sim_time`, `FrameParams::effect_time`); particles step by it (at most 0.1 s
  a frame, so past 6x at 60 fps they lag the sim), decals fade and cool by it (`u.effects.x`);
  water and the render module stay on wall time; readback keeps the deterministic time. Seen
  in the client under validation, not yet checked by eye at other speeds.
  - Particles step by `effect_time` (`particles.rs`: `dt` from `frame.time`), and decals fade,
    cool and expire by the same time, so both speed up, slow down and stop with the sim.
  - Water ripples and the render module stay on wall time at other sim speeds; the Pause key
    holds their clocks too (and skips the paused interval on resume).
- **Pie in the sky, some time: look-at / IK for unit scripts** (TODO, not planned in detail;
  after M14). Aiming a joint chain at a point, feet on uneven ground.
- **Pie in the sky, some time: zstd-backed archives instead of zip** (`ae_vfs`; the mount/read
  abstraction stays, the container changes).
  - Why: archives are now how a whole game ships, and deflate is the weak link: modest ratios, a
    slow decoder, and every read inflates again. zstd at a high level (packing is offline) should
    shrink `module.wasm` and the JSON defs, and at any level it decompresses several times faster
    than `miniz_oxide`, in a smaller archive held in memory. The KTX2/PNG payloads are already
    compressed and would be stored, so expect the gain in the small-file tail, not across the board.
  - Container: a small native format (`AEPKG` magic + version), a sorted path table (path, method,
    uncompressed size, xxh3-128, offset) in a footer, and one independent zstd frame per file (or
    stored when zstd does not shrink it), so a read decompresses one file and a corrupt entry fails
    only itself. Same path rules and duplicate checks as the zip reader; no zip64 or central-directory
    scan. Large files can be split into independent frames later if range reads are wanted.
  - Unchanged: mounts and override order, `manifest.json`, `content_hash` over the uncompressed
    visible files, `Library::scan`/`resolve`, replay and lockstep headers, `ae-tool pack`/
    `unpack-list`. Because the hash is over files, switching the container keeps every existing
    replay valid; only the committed packages need repacking. Zip stays a read-only mount (found by
    magic), so old packages and third-party tooling keep working, and `ae-tool pack --format zip`
    keeps interop.
  - Determinism: sorted paths, fixed metadata, one thread and a pinned zstd level and version make a
    package's bytes follow from its files again. A zstd upgrade that changes the output is a repack
    diff only, never a content or replay change.
  - Optional: a per-package zstd dictionary (trained on `defs/*.json` and other small files, shipped
    as package metadata, not content) for the small-file tail; long-distance matching for the wasm
    module.
  - Alternatives: ZIP method 93 (zstd inside zip) keeps the familiar container but not the interop
    (tool support varies, `miniz_oxide` has no zstd), so it buys little; tar.zst is trivial but has
    no per-file random access, so mounting decompresses all of it.
  - Gate: a pack/unpack bench (ratio, pack time, cold and warm read time, peak RSS) over the
    skirmish game package, the map package, the Fox model and a texture-heavy library against
    today's deflate; adopt zstd as the default only if the win is clear. "If possible" is the point
    of the item: the format work is small once the numbers ask for it.

## Not yet researched

Recoil's Skirmish AI interface (`RecoilEngine/rts/ExternalAI/`) is outside the functional docs; review before M9.
