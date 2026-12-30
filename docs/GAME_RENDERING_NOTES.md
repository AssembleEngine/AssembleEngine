# Game-side rendering: working notes

> The log of how scene rendering moved from the engine to the game (from 2026-11-30): the plan, the
> decisions, what each step changed and what was measured. It is kept as history and is not a
> description of the present code. To write a renderer, read [GAME_RENDERING.md](GAME_RENDERING.md).

## Context

`CLAUDE.md` says the engine holds only heavy CPU work and what is omnipresent and universally
useful; everything else is game code. Rendering does not follow that yet. On master the engine
draws the whole scene: `crates/ae_render` is about 40,000 lines and 142 shaders, and a render
module can only wire engine "library" passes by name (`terrain.draw`, `units.cull`, …) or supply
a fullscreen fragment shader (render contract version 4).

The first attempt (branch `game-rendering`, 65 commits, +32,000 lines) moved one system at a time
across several games, kept engine and game versions of each pass alive side by side, and went
through 15 contract versions. It became impossible to follow. It is reference material only.

This attempt moves all eligible rendering to Skirmish's render module in one move, on a new
contract, and only then deals with the data the game's rendering turns out to lack.

Decided with the user (2026-11-30):

- A pass has a callback that issues a command list (the form of
  <https://ipotrick.github.io/site/blogs/practical-efficient-rendergraphs/>).
- The failed branch is mined, not cherry-picked. The new contract is written fresh on master.
- Skirmish's module is the only scene renderer. The engine keeps HDR output, the UI (RmlUi, text),
  the render scale and sharpening (`ae_render::scaling`), and whatever else proves universal.
- Every rendering variant is ported as is (all particle blends, all water tiers, virtual shadow
  maps, the decal relief modes, the units' models).
- The engine's gatherers of effect data (explosions, their lights, scorch marks, water impacts,
  wakes) are deleted with the move, not kept as temporary inputs. Until each is decided in part 3,
  Skirmish draws without them.
- `render/default`, `render/post` and the `.graph.json` graphs (`graph_file.rs`) are deleted. The
  scene GPU tests, goldens and `--bench` scenes are re-homed onto Skirmish's module.

- The render graph can still be dumped as a `.dot` file. Both existing paths stay and cover the
  whole graph, the game's passes and the engine's tail together:
  - `AE_RENDER_TRACE=1` prints the baked plan and writes `frame_graph.dot` with GPU pass times
    (`thread.rs::dump_plan`, `ae_framegraph::dot`);
  - the golden test (`crates/ae_render/tests/golden.rs`, `tests/golden/*.dot`) pins the baked
    plan of `client/skirmish` instead of the native graph's.
  A new `ae-tool render-graph <module> [--out file.dot]` declares and bakes a module's graph with
  no GPU and no window and writes the same `.dot` (`ae_framegraph` bakes without a device), so
  the graph can be looked at without running the client.

## The boundary

| Stays in the engine (`ae_render`) | Moves to the game (`client/skirmish`) |
| --- | --- |
| device, swapchain, window, render thread, frames in flight | terrain: CBT LOD, cull, shading, tileset blending, the hills' shadows (baked over the heights, `hills.rs`) and their shading, the ground's slopes (its normal, `slopes.rs`), the LOD's error pyramid (built over the heights, `pyramid.rs`), fog of war shading |
| graph bake and execution (`ae_framegraph`, `executor.rs`), barriers, the bindless set | units: the render world's rows into instance rows and poses (`feed.rs`), cull, interpolation, skinning on the GPU, draw, reflection draw, water overlay, selection |
| uploads and GPU mips (`upload.rs`, `mipgen.comp`), memory | shadows: virtual shadow pages, unit and particle shadows |
| the module host (`module.rs`) and the command replay | water: every tier, shore and caustics bakes, waves |
| the tail: render scale and sharpening (`scaling/`: NIS, CAS), UI composite, HDR/SDR encode (`encode.rs`, `colorspace.rs`, `display.rs`, `ui.rs`, `text.rs`), present, readback | particles: effects, spawn, sim, sort, every blend; decals and their relief |
| loaders: glTF models, textures (handles to the game) | lights: the list and its clusters |
| heavy CPU work on map data: corner heights from the ground's cells, the height range, terrain edits as texture regions (`terrain/cells.rs`, `terrain/heightmap.rs`, `terrain/edit.rs`) | post: exposure, bloom, tonemap to `display` |
| the render world's link: the sim thread streams into the module's memory (`units::RenderLink`) | sky, the camera's shading inputs, debug views |

The render thread stages terrain edits in the current frame slot after its fence signals.
The executor records the copies in the primary command buffer before any scene pass.
Image barriers order them after earlier sampling and before the new frame's reads. Multiple
ticks can change the same region, so each tick's copies stay in order. The terrain edit
time in the client log measures CPU preparation.

Tonemapping is the game's; the engine's tail starts at `display`.

## 1. The render contract (new version 5, replaces 4)

Files: `crates/ae_render_abi/src/{lib,module}.rs`, `sdk/ae-render-sdk/src/lib.rs`,
`crates/ae_render/src/{module,executor}.rs`, new `crates/ae_render/src/replay.rs` and
`crates/ae_render/src/tail.rs`.

**Declaring (static; rebuilt on load, reload, resize or a display change).** The SDK gets the
blog's surface over the existing wire format (`GraphBuilder`, kept):

```rust
fn add_terrain(g: &mut Graph, scene: ImageId, depth: ImageId) -> Terrain {
    let leaves = g.add_buffer("terrain.leaves", BufferDesc { size, usage }, Class::State);
    g.add_pass(Pass::compute("terrain lod").write(leaves).executes(lod));
    g.add_pass(Pass::raster("terrain").color(scene, Clear).depth(depth, Clear)
        .read(leaves).executes(draw));
    Terrain { leaves }
}
// declare(): the frame is function calls
let terrain = add_terrain(&mut g, scene, depth);
let units   = add_units(&mut g, scene, depth, &terrain);
```

- Resources are typed ids (`ImageId`, `BufferId`). Classes:
  - `Transient`: the graph's, may alias.
  - `State`: one copy kept from frame to frame, written by passes (particle pool, shadow pool,
    wave textures, exposure).
  - `Upload`: written by the module from its CPU side, buffers **and images** (new).
  - `Engine(name)`: an engine input (below), read-only.
- A pass declares each access with a role (the existing `Role` set). Order is by data dependency
  and, for writers of one resource, declaration order (the bake's existing rules).
- Pipelines are declared beside the graph: graphics (vertex + fragment SPIR-V, vertex input,
  topology, cull, depth test/write/compare/bias, stencil, per-attachment blend) and compute.
  Shaders are SPIR-V embedded by the module's `build.rs` (`glslc`), reflected and checked as
  `fullscreen.rs::reflect` does today.
- Shaders keep master's bindless form (`shaders/bindless.glsl`, `program.glsl`): the global set,
  and a 128-byte push block of the pass's own words, 16 image indices and 8 sampler indices. The
  engine's library shaders already use it, so they move with few edits. `bindless.glsl` ships in
  the SDK. The engine resolves the indices of a pass's declared accesses; the callback pushes
  its own words.
- What the wire format lacked and the ported passes use: samplers the game declares (filter,
  wrap, compare; `bindless.rs` and `decals_relief.rs` create them today). A grep of master
  (2026-11-30) found no access to one mip or layer: the particles' half-resolution images and
  the bloom are whole images inside one engine pass, which become graph images and passes of
  their own. No scene pass uses a stencil test (only the UI's clip mask, which stays in the
  tail), nor 3D or cube images, nor `draw_indirect_count`.
- Content: a module loads no files (since contract 7 it reads a loaded model's bones and clips
  through the `ae_model` `query` import). `declare` returns an asset table (content
  path and kind: texture, texture array, model) and the engine loads each through its loaders
  (`ae_vfs`, `ae_model::ktx`, `ae_gltf`, `upload::image_mipped`) and gives the handle as an
  `Engine` input. Loaders now inside files that move (the scar images in `decals.rs`, the unit
  textures in `models.rs`, `terrain/tileset.rs`) stay in the engine; each such file is split, not
  moved whole.
- The graph ends by writing `display` (RGBA16F, paper-white units, working space). The engine
  appends its tail (`tail.rs`): UI → encode → present or readback. A graph that declares an
  output image or a tail pass is refused. This replaces `library::check_graph`'s display rule.

**Each frame.** The host writes `FrameInput` and calls `frame` once. The SDK runs every pass's
`.executes` callback, and each writes commands into one buffer:

- `bind(pipeline)`, `push(bytes)`, `viewport`/`scissor`, `vertex_buffer`/`index_buffer`,
- `draw`, `draw_indexed`, `draw_indirect`, `draw_indexed_indirect`,
- `dispatch`, `dispatch_indirect`,
- transfer: `fill_buffer`, `copy_buffer`, `clear_image`,
- a global memory `barrier` between two commands of one compute or transfer pass (master's
  passes have about 25 such barriers inside them),
- `front_face` for a pipeline with a dynamic front face (the mirrored views),
- a pass with no commands is skipped (replaces the disabled-program bitset).

`frame` also returns the uploads (byte ranges into `Upload` buffers and images), applied before
the passes record. The engine validates every command against the pass's declared accesses and
bounds (`replay.rs`) and records it. A bad command stops the module like a trap and keeps the
last good frame's graph, as a failed declare does today.

**Engine inputs** (`Engine(name)`, layouts documented in `ae_render_abi` and pinned by a test).
At first exactly what the engine already has on the GPU, so the move does not wait for data:
`frame` (camera, time, tick, extent, display spec, debug flags), the heightmap and its error
pyramid, the instance stream (latest and previous rows) and pose palettes, the assets the module
asked for, vision. The error pyramid has since moved to the module, which builds it on the GPU
from the heights (`client/skirmish/src/pyramid.rs`): the engine's ground inputs are the heights,
the materials and the tileset (`scene/ground.rs`'s table). The failed branch's `FrameInput` (`TerrainInputs`, `UnitInputs`,
`WaterInputs`, `ShoreInputs`, `ExposureInputs`; `git show
game-rendering:crates/ae_render_abi/src/module.rs`, lines 1083–1420) lists what its ported passes
read; its `LightInputs`, `ParticleInputs` and `ViewTableInputs` are not carried over.

## 2. The move (one move, not staged per system)

New guest `client/skirmish` (own manifest, like `ui-modules/skirmish`; built by
`ae_render::module::build`). A `render_module` key in the package manifest
(`games/skirmish/content/manifest.json`, read in `ae_vfs`) is new work: master has only the
client's `--render-module` flag.
One source file per feature (`terrain.rs`, `units.rs`, `shadows.rs`, `water/`, `particles/`,
`decals.rs`, `lights.rs`, `post.rs`, `sky.rs`), each an `add_*` function and its callbacks.
Shaders move from `crates/ae_render/shaders/` to `client/skirmish/shaders/` unchanged apart from
their resource declarations.

What moves, and from where:

- **Graph topology**: `terrain/app.rs::native_graph*` (lines 2601–3240) and
  `render/default/src/lib.rs` → the `add_*` functions.
- **Recording**: `terrain/app.rs` `SceneRecorder` (2273–2600) and each feature's `record` →
  callbacks.
- **CPU side of each feature** → the module's Rust: `particles.rs`, `decals.rs`,
  `decals_relief.rs`, `lights.rs`, `lighting.rs`, `shadow.rs`, `units.rs` (draw side),
  `terrain/{renderer,leb,tileset,sun,camera}.rs`, `water/*`, `bloom.rs`, `exposure.rs`,
  `tonemap.rs`.
- **Reference**: `git show game-rendering:render/default/src/*.rs`, `render/particles`,
  `client/skirmish` hold working module-side ports of most of these. Read them for the ported
  logic and shader edits; rewrite to the callback form.

Then deleted from the engine: `library.rs`, `library/`, `graph_file.rs`, `demo.rs`, the files
above (less the loaders split out of them), `render/default`, `render/post`,
`render/*.graph.json`, the native graph, every shader but the tail's, and the gatherers of effect
data with their client side (`bins/ae-client/src/death_gpu.rs`, the effect feeds in `sim.rs`). `TerrainApp` shrinks to an app that loads the module, feeds the engine inputs and
runs the graph. `bins/ae-client` always loads the package's render module; `--render-module`
stays as an override.

The branch does not render between the start of the move and its end. That is accepted: there is
no second copy of any pass at any time.

## 3. Missing data

While porting, a pass that lacks data goes without it and the gap is written to a list in
`docs/GAME_RENDERING.md` (what, who had it on master, what the pass does meanwhile). Known
entries, since their gatherers are deleted: explosions and weapon fire for particles, their
lights, scorch marks, water impacts and wakes, unit deaths, selection state. Their passes are
ported all the same and are tested with data the module makes itself (a fixed burst, a fixed
light list). Terrain data stays an engine input. When the move is done the list goes to the user, one decision per item.
The failed branch's view tables are not carried over (the user was not satisfied with them).

## Done means

- `crates/ae_render/shaders/` holds only the tail's shaders: encode, gamut, UI/MSDF text, mipgen,
  the fullscreen vertex shader.
- `LibraryPass` and `LibraryResource` do not exist. No scene noun (terrain, water, particle,
  decal, shadow, light) names a pass or a pipeline in `crates/ae_render/src`; they appear only as
  engine inputs.
- `cargo run --release --bin ae-client` and `--battle` draw Skirmish through `client/skirmish`
  alone, with zero validation messages.
- Captures of what has data (terrain, sky, water, units, shadows, post) match the ones taken on
  master before the move; every difference is listed with its cause. Passes without data
  (particles, effect lights, decals, wakes) are covered by GPU tests on module-made data.
- The missing-data list is written and handed to the user.

## Verification

- Before the move: save reference captures from master (`AE_TEST_CAPTURE_DIR`, the client's
  capture scenes) outside the tree.
- Contract: unit tests in `ae_render_abi` (round trips, damage) and `replay.rs` (every refusal);
  GPU tests with tiny test modules for the executor, uploads, state resources and the tail.
- Scene: the GPU tests and goldens that covered library passes are rewritten to run
  `client/skirmish`, and `bins/ae-client/src/bench.rs`'s scenes with them; `AE_UPDATE_GOLDEN=1` re-pins the frame-graph goldens once.
- Commands: `cargo test -p ae_render --test gpu -- --ignored --test-threads=1` once at the end,
  targeted tests while working; `cargo clippy --workspace --all-targets -- -D warnings`;
  `tools/fmt.sh --check`.
- Frame times: `ae-client --bench` and `ae-tool bench-diff` only with the user's consent, as the
  last step. The `--battle` run also needs consent (memory).

## Git

- `git switch game-rendering-2 && git merge --ff-only master` (the branch is an ancestor of
  master, so the rebase is a fast-forward). Nothing is pushed.
- Commits on that branch as the work proceeds, `area: lowercase summary`; approving this plan
  approves those commits. `game-rendering` is left untouched.
- `docs/PLAN.md` gets one pointer to `docs/GAME_RENDERING.md` at the end, not progress notes.

## Progress

### 1. The contract (done, `35cd409`)

- `ae_render_abi::table` (the module table: pipelines, samplers, assets, clears; the index table's
  layout), `ae_render_abi::commands` (the command stream and uploads), and in
  `ae_render_abi::module` the version-6 exports: `DeclareOutput`, `FrameOutput`, `FrameData`
  (512 bytes) and the settings area (`key=value` lines after `DeclareInput`).
- The wire class gains `State`, `Upload` and `Engine`. The graph decoder binds all three as
  external; `ae_render_abi::resource_classes` gives the host the real class.
- SDK: `ae_render_sdk::scene` (`Graph`, `Pass::raster/compute/transfer(..).executes(..)`,
  typed ids, `Recorder`, `Uploads`, `Push`, `SceneModule`, `scene_module!`) and
  `ae_render_sdk::build::Shaders` for a module's build script. `bindless.glsl` is in
  `sdk/ae-render-sdk/shaders/`.
- Host: `crates/ae_render/src/scene/` with `mod.rs` (`ModuleScene`: declare, host-kept
  resources, indices, frame), `pipelines.rs`, `replay.rs`, `tail.rs` and `app.rs` (`SceneApp`, a
  `RenderApp` over an `EngineSide`). `RenderApp::on_rebake` now receives the graph's bindless
  indices.
- Rules as built:
  - `State`: one allocation, zeroed when made, kept across frames and declarations while its
    name and description stay the same. `FRAME_STATE_FRESH` marks the frame after one was made.
    A pass that writes one is a root.
  - `Upload`: buffers only, one host-visible copy per frame in flight under one bindless index.
    A frame's writes reach its own copy; `FrameData::upload_copies` says how many there are,
    so a module that writes only what changed writes it that many frames running (Skirmish's
    unit rows), and again after `FRAME_STATE_FRESH`, which also marks `Upload` resources made.
  - A module pass that records nothing is skipped, unless it clears an attachment.
  - Clear values are per pass and attachment in the table; depth clears to 0 (reverse-Z) unless
    given.
  - SDR goes through the display too: `encode` gained an SDR mode (working space to BT.709,
    compressed when wider; the sRGB attachment encodes and saturates), the same math master's
    SDR tonemap did, so SDR captures may differ from master's by fp16 rounding.
- Test: `cargo test -p ae_render --test scene -- --ignored --test-threads=1` runs the tiny module
  in `crates/ae_render/tests/scene_module`; zero validation messages.
- Reference captures of master (before the move) are in `~/ae-refcaps/` (outside the tree):
  land, land-units, water-m7/refl/refr/full, coast, noshadow, autoexp, tiles-none.

### 2. The move (done)

Done (`7520209`):

- Contract additions: specialization constants, depth bias and vertex input in the pipeline record;
  a `VertexBuffer` command; uploads into `State` buffers (applied with the GPU idle); `update()`
  gets the indices (for handle tables); in a compute or transfer pass, copies, fills and indirect
  dispatches may use buffers the pass declares for storage, ordered by the module's own barriers.
- Engine inputs: `scene/inputs.rs` (`InputSet`) and `scene/ground.rs` (`Ground`: heights,
  pyramid, errors, materials, tileset arrays, noise and table, and the edits; the pyramid and
  errors later moved to the module, `pyramid.rs`). The
  map's shape reaches `declare` through settings (`ground.*`, `tileset`).
- `client/skirmish`: crate, `build.rs` with the engine's variant list, all 120 scene shaders
  (copied; the engine's copies go with the deletion), a stub `lib.rs`.

Done (`331ac58`): step 1 of the order below. The module has `settings.rs`, `colorspace.rs` and
`lighting.rs` (copies of the engine's), `frame.rs` (the frame block), `leb.rs`, `program.rs` (the
`program.glsl` fullscreen form), `lights.rs`, `terrain.rs` (LOD, draw, the stand-ins in
`Received`), `post.rs`. The engine side is `scene/game.rs` (`GameInputs`: ground, view, clocks,
options). `FrameData` gained the LOD's camera and the client's view switches (`debug::*`). The
client's `--scene` renders a capture through it: `ae-client --map land --units 0 --scene
--capture F` matches `~/ae-refcaps/land.ppm` bit for bit outside the HUD (834,909 of 921,600
pixels equal, 39 off by one, the rest the two HUD panels; the scene path does not draw the HUD
yet), zero validation messages. Compare with
`scratchpad/ppmdiff.py REF NEW [DIFF.ppm]` (a 30-line script: per-pixel max channel difference).

Port order and the module's files (each mirrors the engine file it replaces, with Vulkan
creation turned into declarations and recording into `Recorder` commands):

1. `settings.rs`, `lighting.rs`, `frame.rs` (the shared frame block), `leb.rs`, `lights.rs`,
   `terrain.rs`, `post.rs` (exposure, bloom, tonemap). Then a GPU test drawing the land map
   through the module, compared with `~/ae-refcaps/land.ppm` and `tiles-none.ppm`.
2. Units (instance stream and palettes as engine inputs), models, shadows.
3. Water tiers, shore, caustics, waves.
4. Particles, decals, effect-free lights.
5. Client switch to `SceneApp`, deletions, tests, goldens, bench scenes.

Rules found while porting:

- Engine-side content: the decal atlas (scar images and their CPU-made cone maps) and the
  tileset are engine inputs; the seabed layers and the caustic web are generated CPU textures
  (decide when porting water).
- Lights: the list and clusters are per-frame (`Transient`); the host's list is gone (effect
  lights are the bursts', from the module's effects: § Effects). Lasting lights (the settings' points, the
  `lights.scatter=N` scatter, `Lights::add`, `set`, `remove`) live in a `State` store, a slot each
  (`9c65006`): `lights store` copies in the slots that changed, `lights list` copies the store and
  the frame's burst lights into the list, and the bounds step tests each light against the view's
  planes on the GPU (the CPU tested them before). A removed light's slot is zeroed until reused;
  `MAX_LIGHTS` caps the store and the bursts together, visible or not.
- The clusters' slices span master's band: the map's heights with 80 m above (`e810a09`). The
  port had narrowed it to 1 m, which moved the slices: the `scorched` bench frame differed from
  master's along the seams and its terrain pass measured 1.47 ms against 2.37 ms (RTX 3060 Ti,
  1280×720). With master's band the frame is within 1 level of master's (1/255 on about 37,000
  pixels, as before the port's band) and the terrain measures 2.34 ms. A narrower band is a possible optimisation if anything shaded above the map's top
  still finds its slice.

Units, vision and shadows (done, `061a742`, `62ed6c4`):

- Engine: `scene/units.rs` (`Units`: the instance stream per slot, posing's CPU side, the model
  set's buffers; `settings()` and `prepare()`), vision planes in `GameInputs` (`engine.vision`,
  `vision=w,h,cell,words` in the settings), `GameInputs::with_units`, `with_vision`,
  `with_shadows`. `InputSet::buffer` takes `(vk::Buffer, size)` pairs; `buffer_range` makes the
  models' geometry two inputs (`engine.models.vertices`, `engine.models.indices`: a pass gives a
  resource one role).
- Module: `units.rs` (rest palettes once, anim writes and poses, indirect reset, cull, the
  model lights' append inside `lights`, the model multi-draws), `shadows.rs` (pool, pages,
  casters, cascades). `Received` takes the real pool when the scene has shadows.
- Checked against master's path in the same build (the old path still runs without `--scene`):
  `--map land --units 40 --no-shadows` matches outside the HUD; a close view
  (`--camera 3072,3072,60,0.6,0.6`) with and without shadows matches except about 12,800
  pixels one level apart on the moving commander's dart (its interpolation weight follows the
  wall clock in both paths).

Water (in progress): the plain tier (`water.rs`, `6d3ffdf`) and the reflection tier
(`reflect.rs`) match master's path outside the HUD with and without units. Still to port:
refraction (the terrain's `terrain_refract_owner.frag` draw, `water underwater` with the
caustic web and the seabed layers, `water_refract`/`water_full` surfaces, the units' `SUB`
variants and water overlay, the underwater frame block from `water/underwater.rs` and
`WaterParams`), the volume (`water_volume.frag`), and the waves (`water/waves.rs`,
`mesh.rs`, `detail.rs`, `shore.rs`: emit, splat, churn, blur, the conforming mesh LOD, the
shore bake; units and particles riding them). The seabed layers and the caustic web are
CPU-made textures: engine inputs (`engine.water.seabed`, `engine.water.caustics`).

The visibility pass clears the list counters. Terrain (including sky) and models
write every pixel of the scene and glow images between them. With MSAA, the
classifier specializes its distinct-surface loop for the prepass sample count.

The terrain's checkerboard (`terrain.rate`, on by default; `terrain.rate=0` shades every terrain
pixel): the classify pass drops the two odd pixels ((x + y) odd) of each 2×2 quad whose four
pixels are terrain with one surface each (with MSAA, no edge), and flags the quad
(`terrain.rate.flags`). After the units' shading, `terrain rate fill`
(`visibility_terrain_fill.comp`) rebuilds each dropped pixel from its four shaded neighbours,
each axis's pair weighted by how little it differs. A pixel whose neighbours differ by more than
`terrain.rate.contrast` (relative, the largest `|a − b| / max(a, b)` of a channel; default 0.4,
0 never re-shades) is queued instead (`terrain.rate.queue`), and `terrain reshade` shades the
queue with the terrain's pipeline (with decals, the scars' stage 2). The terrain shader takes the
queue in push word 3 (0: the pixel list). The rebuild is spatial only (there is no TAA): thin dark
streaks turn dotted and fine speckle softens.

Refraction and volume (done, `70f803c`): `water.rs` (underwater view, refract/full/rich surfaces,
volume pass), `params.rs` (`WaterParams` from `water.*` settings, `UnderwaterFrame`), the
terrain's `terrain_refract_owner` draw over the map's own materials, the units' `SUB` variants and
`units water overlay`, `SUB` casters. Skirmish uses the same submerged ground with the surface
on and off. The refraction pass takes over absorption and scattering when the surface is on.
The host still offers `engine.water.seabed` for other modules.
As on master, the refract variants (the terrain's owner draw, the units' `SUB` cull, draws, model
lights and casters) are used only while the water is drawn; with the water switched off the
plain pipelines draw and the overlay records nothing (`water_quality_draws_and_resizes_*`).
The units' `SUB` variants are also used only while some row is a blip, a ghost or under the
water (`Feed::overlay_rows`, `submerged_rows`): without one they draw what the plain ones do,
and the overlay, which holds only blips and ghosts, records nothing (`battle-mech`, full
tier, after the riding gate: `units` 3.97 → 3.74–3.77 ms). The reflection's lists are filled only while the water is drawn.

Terrain and wave mesh updates share `cbt_reduce.comp`. Each workgroup sums up to
256 bitfield words into a subtree in shared memory, writing every level back for
leaf decoding. Later dispatches combine the subtree roots. The first dispatch also
saves the bits that produced the counts, so the next split or merge can decode a
stable snapshot as it changes the live bits. A fresh tree starts with both copies
equal. The root sets the next indirect dispatch size within the pass. The terrain
merge emits its draw before reduction and keeps that draw's original leaf count.

On devices with fragment stores, `mirror needed` draws the surface mesh with the same
vertex shader and read-only depth test as the water. Any passing fragment sets a flag.
With no passing fragments, the terrain mirror's indirect cull dispatch and draw are empty.
Even one passing fragment keeps the whole reflection because the surface can sample away
from its own pixel. The units keep their own mirror cull.
Casters ride the waves with the full tier (`units_shadow_wave*`), as master's `wave_casters` did,
when some unit class floats.

Waves (done, `c754bfa`): `waves.rs` (patch, emit/splat/churn/blur, the mesh LOD, the shore
bake), the surfaces' `water_mesh*` variants, the underwater and volume `_waves` variants, units,
casters and mirror riding the waves; the detail textures are engine inputs
(`engine.water.static`, `.ripples`, `.foam`). `--map water --units 40 --water-quality full`
matches master outside the HUD. The wave sources (wakes, impacts) are the module's since
§ Effects.

The shore travel time uses a fixed breaking depth. Only the binary land/water
classification of the heightmap affects the jump flood. The host stores one bit
per corner on maps with water and compares incoming R32F edits against the
same normalised level as `water_shore.comp`. With `FRAME_WATER_MASK_UNCHANGED`
the module skips the flood. A fresh field or a waterline crossing still
requires a full bake. Slopes, shadows and terrain LOD receive edits as usual.

Particles (done, `ad0b847`): `particles.rs` (pool, spawn, sim, radix sort, the water split's
partition and underwater draw, the sorted and packets blends at half or full resolution; the
coloured shadows; the bursts' lights) and `effects.rs`
(master's `assets/effects.json` as Rust data). The bursts are the module's: `particles.explode=N`
sets off N explosions around the first frame's focus, seeded as master's `--explode` (the client
passes `--explode`, `--particle-blend`, `--particles-full`/`--particles-half`,
`--no-particle-checkerboard` as settings; `--particle-blend` takes `packets`, the default since
`542be3d` at full resolution, or `sorted`: the moments, slices, froxels, reference and volume
blends were removed in `3e9d510`; without `DECLARE_SUBGROUP_32` the module draws sorted). At full resolution, packets use adaptive 2×2 sampling when merging effects and
a checkerboard otherwise. Use `--set particles.quad=1` to force 2×2 reconstruction or
`--set particles.quad=0` for the checkerboard. `--no-particle-checkerboard` overrides
both and traces every pixel. `--particles-half` still downsamples the entire buffer
and uses the direct overlay.

With adaptive sampling, each 16×16 tile containing captured effects traces every
pixel once. A separate shader handles the remaining tiles without the per-pixel
sorting arrays. It traces one pixel in each 2×2 block, interpolates smooth areas
and queues additional samples where exposed colour or opacity changes sharply,
scene depth steps under smoke, or a small puff could fall between samples.
A tile's last blocks are sampled at its outer pixels, so every skipped pixel lies
between two samples of its own tile and no colour is carried on to the border.
The repair queue holds at most 192 pixels per tile. Both shaders write the
full-resolution colour and glow targets.

Puffs near one another are blended as one cloud, with no order among them
(`settle`, `blendPuff` in `particles_packets.comp`): turning the camera changes
their order, and a flat puff over another would change at once. A cloud's share
that goes on to what is behind it falls by e every 0.7 m. The state of a cloud is
eight floats a pixel, so the shader of the tiles with few captured fragments has
no arrays for the bins past the 16th: it sums a bin when it is asked for. With the
arrays the driver gave it 203 registers instead of 64, and the pass took twice as long.

- A particle may be drawn with one of the content's pictures (`content/particles/*.ktx2`: BC5, 256², all
  mips: how much is there, how hot it is) in place of the puff: `AssetKind::TextureArray` of that directory, a layer each in the order of
  their names (`ae_render::scene::ContentAssets`; slot 10 of the particles' set). `NAME.0.ktx2`,
  `NAME.1.ktx2` and on are versions of one picture: each particle is one of them. The kind's entry in the
  GPU's table says which, how it is turned and how its size and brightness vary.
- Contract: `AssetKind::Texels` (`Graph::texels`): a texture the module made (the puff), mipped
  by the engine's mip generator and kept while its bytes are the same. A graphics pass may write
  storage buffers from the fragment stage with no attachment (the lists); its render area is the
  first image it samples in the fragment stage.
- Lights: a light the module puts on the ground (`GROUND`, `GROUND_WATER` kind flags) is lifted by
  the heights on the GPU (`lights_ground.comp`, in the `lights` pass), so the bursts' lights and
  the `--lights N` scatter (`lights.scatter=N`) work without CPU heights.
- Checked against master's path in the same build, `--map land --units 0 --explode 6 --camera
  3072,3072,180,0.3,0.6 --capture-frames 20`, outside the HUD: every blend, and
  `--particles-full` sorted and packets, within 1 level; `--units 40 --explode 4` close up
  (coloured shadows) within 1 level; `--lights 200` within 1 level; zero validation messages.
  (Up to 7 levels before the decals were ported: master's scars were under the bursts.) Master
  is deterministic run to run (at most 1 level, on 489 pixels of the slices blend).
- The water split: `--map coast --water-quality full --explode 1 --camera
  7880,10240,40,0,0.7 --capture-frames 40` (a land explosion at the waterline, water in frame)
  within 1 level. A few metres east (`7905`) master's CPU heights put the target under water and
  it throws a water hit instead (`--explode` still sets off land explosions everywhere; the X key
  and `--exercise` tell water by the host's heights, § Effects).
- A redeclare (resize, display, settings) keeps the module's CPU state (`b089b8b`): the
  particles' queue, clocks, ring head and lights, the decals, the light scatter, the settings'
  explosions gone off. Not yet tested on a resize (with the window).
- Master's captures of every configuration above are banked in `~/ae-refcaps/move/`
  (`README.txt` lists each one's arguments), for the comparisons after master's path is deleted.

Lasers, their lights, and effects merged with the particles (done; PLAN.md "Effects merged with
the particles").

At 1× the instant laser in `effects.json` burns for 230 ms, then fades
over 130 ms. Its muzzle flare lasts 340 ms and its impact 460 ms. That leaves
a visible break in the beam between the scout's shots while sparks cool across
shots. Continuous beams still follow the simulation's on/off signal.

Continuous beams are violet, with a muzzle and an impact of their own (`steady_muzzle`,
`steady_impact`); the instant lasers stay blue. The plasma of beams, bolts and flares is
marched at places that hold still as the camera zooms (`march.glsl`): a step that a closer
view adds fades in, so the noise does not jump.

Continuous beams use `gamma`, which leaves no motion blur and no wake. A look with a `sweep` of
its own (`heavy_sweep`: 50 ms of blur, a 220 ms wake) leaves both as it turns, at any frame
rate. The renderer samples up to eight intervals of beam history, clips each to the shorter of
the two lengths and shades the wake with world-space noise. Its age keeps advancing after
shutdown. `--set beams.look=NAME` shows another look.

A shot's `FX_LINE` record carries the firing entity in `from` when the muzzle
is visible. Seeing only the impact reveals the line but clears `from`.
Instant beams and their flares follow the interpolated horizontal movement of
visible units. Ground hits, emitted sparks and vapor stay in world space.
Flying bolts keep their launch point. One whose target goes out of sight but stays on the
radar ends where the target was last seen. The flare shader uses scene depth to
light the patch of surface intersecting the impact volume.

Smoke and dust sample clustered lights at each puff's centre. Fire and sparks emit
their own light. The client prioritises beam segments and flare sites closest to the
camera's orbit target so turning around a battle keeps both sides eligible. By default
512 beams (`beams.lights`) and 512 flares (`bursts.lights`) can light the scene. More can be visible.
The same selection applies to particles and surfaces in every rendering mode.

Use `--set lights.stats=1` to see six GPU counters at the bottom left, in order.

- **L** counts lights on the frame list, including offscreen entries (capacity 8,192).
- **P** shows peak demand in one cluster, after the tile candidate limit of 1,024. A cluster
  holds as many.
- **I** counts requested indices. The shared pool holds 1,474,560.
- **O** counts truncated tile and cluster lists, including clusters cut short by the
  shared pool. A nonzero value appears red. Each affected list counts once.
- **N** and **F** are the view depths the slices are spread over, the nearest and the
  farthest, in decimetres.

Compare `--bench lasers --set beams.show=529` with the same command plus
`--set beams.converge=1` to aim every beam at the camera target. Use
`--set beams.lights=64 --set bursts.lights=64` for the previous budgets.
For timing, leave the counters off to skip the peak tracking and overlay.

Shots stream a public `ShotLook` alongside `ShotMotion`. The launch effect's
`flies` selects a bolt or one of the catalogue's `shots`, a model aligned to
interpolated velocity ([models.md](models.md), Shots in flight). The streamed
position is the tip. The tail of one with an exhaust emits its flame
(`rocket_flame`) six times per tick and its smoke (`rocket_smoke`) three times
per tick. A shot whose model the content lacks is a small procedural mesh
(`rockets.vert`).
These world-space particles share the shell tracer budget and age independently
after the shot ends. Other shots keep their `shell` tracer.

The beam box turns its narrow face towards the eye while the material keeps its
original orientation. Plasma draws two smooth noise fields from a repeating 256×256
texture. RG and BA store adjacent slices so a bilinear fetch and a mix interpolate
all three dimensions. This changes the fine pattern of plasma. The clustered lights
use 48 depth slices and test beam capsules against the cluster box on its axes and
their cross products with the beam direction. The number of lights is unchanged.

The slices are spread over the view depths where the lights in view begin and end
(`lights_fit.comp`, the first step of the `lights` pass; `--set lights.fit=0` spreads them
over the depths the map can occupy, as before). The GPU takes the depths: the module has no
CPU heights, and the units' model lights are made on the GPU. The fit counts where the
lights' depth spans begin and end in quarter octaves, leaves out the nearest and the farthest
sixteenth, and starts no nearer than half an octave before the level plane through the
camera's focus. The first slice still starts at the near plane and the last has no far end,
so a point gets every light whose reach holds it under any slicing: thinner slices only
shorten the lists. The rays' and the bolts' lights reach 10 m (`effects.json`: a beam
look's and a plasma's `light.range`; a plasma's `light` is the bolt's light, candela and
metres, and a shot's `exhaust.light` a rocket's).

The water's surface walks its lights once a quad (`water.frag` under `LIGHTS_QUAD`): each of
the four pixels takes every fourth light of the first one's cluster at its own point and
normal, and quad subgroup operations sum the four. No light is left out; a light's glint is
that of the pixel that took it, so bright streaks step by two pixels. A pixel hidden by the
shapes off the map stays until the end for the other three. These are shader variants of
their own (`water*_quad.frag`), drawn where the device has quad operations in fragments, full
quads and maximal reconvergence (`DECLARE_FRAGMENT_QUADS`). Elsewhere, and with
`--set water.lights.quad=0`, every pixel walks its own list, by shaders without quad
operations.

Full-resolution packets also composite beams, bolts, rockets, flares, sparks and sweeps when the
device exposes `DECLARE_FRAGMENT_STORES`. Use `--set particles.effect_oit=0` to compare
with the direct overlay used by sorted and half-resolution rendering. The host and client
module both need rebuilding to enable capture.

- Each effect shader submits its exposed colour, opacity and independent glow to
  `effects_oit.glsl`. Each plasma volume uses one representative view depth per pixel,
  clamped to the visible integration interval. A long volume seen end-on can still cross
  a puff within that interval. A flare's depth is its near side's and a spark's is 4 m nearer
  than it is, so that a beam ends inside its flare and the sparks fly before it from any view.
- The packet walk picks the 16 nearest fragments of each pixel's list and merges them with
  puffs in ascending view depth. Those past them are added up in eight bins by depth, and a
  bin is blended at its mean depth using the combined coverage. Colour, glow and
  opacity break depth ties. The order of arrival affects only rounding.
  With 2×2 reconstruction, each 16×16 tile's captured fragment count selects the
  shader. The GPU builds three tile lists in the packet mask buffer, one per
  indirect dispatch. Each list can hold the whole screen. Tiles with no captured
  fragments reconstruct smoke or write zeros when the smoke mask is also empty.
  Up to four fragments per pixel
  on average, insertion sort touches only occupied slots. Denser tiles update all
  16 slots in parallel and revisit the list for ties across the cutoff. Both
  sorters trace every pixel and use the same ordering and overflow bins.
  The dense sorter links what is past the 16 into a list a bin in one walk (`splitBins`), in
  the pixel's own nodes: the blend writes the fragment buffer, and a pixel's list can be
  read only once. The insertion sorter walks the whole list for each bin, as few of its
  pixels have any.
  Foreground opacity attenuates both light and glow.
  In checkerboard mode a skipped pixel is traced where it or a neighbour has a captured fragment.
- `particles bins` also writes a word for each 16x16 tile: whether a puff may touch it. The packet walk does not look for
  puffs where none may. Sweeps are listed in every tile, though they only add light: drawn into the background they are
  behind every beam, so a choice made by tile shows the tiles' edges where many beams overlap.
- `effects.fragments` allocates four bytes per pixel plus a shared pool of 16-byte
  fragments, up to eight per screen pixel on average, with a 512 MiB total limit (5.2 per
  pixel at 3840x1600), or 128 MiB without `DECLARE_LARGE_BUFFERS`: 490 MB at 3072x1208. It is a `State` buffer: the frames in
  flight share one copy. A fragment that gives and hides at most 1/255 of the display's
  white is not drawn.
- The pool is kept from running out by a cut (`effects_budget.comp`, the third word): over nine tenths of it asked for
  by the last frame, the cut rises by up to three stops a frame, and under about three quarters it falls by a twentieth
  of one. A fragment under the cut is blended into the background, one of twice as much is captured, and one in
  between is split between the two, so there is no edge.
  The first two words count attempted pool allocations and overflows. Fragments beyond
  the pool blend directly into the background, behind all puffs. Sparks are submitted first,
  then flares, rockets, bolts and beams (the nearest bolts and beams first), and sweeps last, so those are mostly
  what lies behind the rest anyway. The overlay is used if the header cannot fit.
- The GPU test `beams_glow_along_their_lines` swaps opaque smoke from behind a beam
  to in front of it. `ae-client --bench lasers` exercises moving beams and their impacts.

Decals (done, `4dbb9a3`): the module's `decals.rs` (master's `DecalSet`: the spatial hash, fades,
glow, the RCSM clearance; the relief settings as `decals.*` settings; since `ce5ba89` the list is a
`State` buffer patched where it changed, below) and the terrain's decal pipelines (one per relief mode,
picked each frame while a decal may be on screen or a debug view is on). The engine keeps the
atlas loading and the cone bake (loaders): `scene/decals.rs` gives `engine.decals.atlas`,
`.surface`, `.normals`, `.cones`, `.materials`, and `decals=CAP`, `decals.layers`,
`decals.scars` settings. The module's explosions scar the ground as master's `--explode` did.

- Contract: `DeclareInput.reserved[0]` carries the frames in flight (`Env::frames`); a module
  sampler's anisotropy is clamped to the device's (the decals' is 8, as master's; the tilesets' 4).
- The list is kept in step instead of rebuilt (`ce5ba89`): each decal has a slot (its record)
  for its life, each bucket of the hash a block of an index arena (power-of-two sizes, packed
  again when none fits), so a placed or ended decal changes its record and its buckets' words
  only. `DecalSet::take_changes` gives the changed runs and the `decals store` pass copies them in;
  a new store is written whole. The words read as master's rebuild (per bucket the newest 255,
  oldest first), which the module's host tests check frame by frame against a full rebuild.
  A bucket offset counts indices. In the arena each group of 32 indices has 64 extra
  words, one mask per 4 m square of the 32 m cell. Bit `i` includes the group's index
  `i` if the decal's bounding circle may touch that square. The masks repeat across cells
  so a decal can use the same bits in every bucket it touches. The terrain scans the
  selected bits oldest first, then tests the bounding circle and unfolded footprint.
  The dominant RCSM search scans the same masks in reverse for the newest visible
  source. Lists of at most 16 use their indices directly.
  The terrain shades decals in a second stage: the first compute dispatch shades each sample
  without them and queues those a decal covers (`terrain.scars`), and an indirect dispatch over
  the queue shades them again with decals, so the decal-free stage needs fewer registers.
  CPU bucket membership changes immediately for clearance queries. At upload each
  changed bucket is encoded once. Appending within a block preserves the previous
  indices and dirties the suffix and its groups' masks. Removals, block moves and
  a sliding 255-entry window rewrite the displayed list. Nearby patches are merged.
  Decals can be removed early by id. The overlap clearance (RCSM's normal-fallback policy) is the
  least gap over all pairs; master's loop skipped pairs within 1 mm of the current value.
- CPU frame after the light and decal stores (RTX 3060 Ti, 1280×720, the bench's warm-up without
  explosions, two runs; master under the same warm-up in brackets): scorched 193/199 µs (196),
  battle 199/194 µs (209), lights-4000 154/149 µs (243), scar-close 79/82 µs (77); before them
  scorched 245, battle 237, lights-4000 344 µs. GPU totals unchanged; frames identical apart from
  the particles' run-to-run noise.
- Checked against master's path: `--map land --units 0 --explode 1 --camera
  3072,3072,30,0.3,1.2 --capture-frames 240` with `--decal-relief rcsm|normal|off`,
  `--rcsm-overlap dominant`, `--decal-debug height|cone`, `--scars generated`: within 1 level
  outside the HUD (the height view bit for bit); zero validation messages.

The client on the module (`e82e021`, `d0e29d7`, `799fdca`):

- Captures (`--scene` for now): the HUD composited by the tail, the sim's craters applied,
  `--capture-seconds`, `--record-threads`, `--client-module`. Whole frames, HUD included, match
  master's path: land, units, the full water tier and a live second bit for bit; explosions and
  coloured shadows within 1 level.
- The window runs `SceneApp` (Skirmish's module, or `--client-module`, hot-reloaded): the
  scene's inputs as captures build them (`scene_inputs`), the sim's and ground's threads, the
  HUD. `SceneApp` follows the swapchain's colour space and the window's HDR settings
  (`with_hdr`; new levels redeclare), sets the HDR metadata, and on a format change re-creates
  only its tail (keeping the module's state and the inputs' handles). `GameInputs` freezes its
  clocks while paused, and takes the decals' relief and debug view from the view (a change
  redeclares). Checked: `--map land --units 40`, `--exercise` (six resizes) with live
  explosions, `--hdr off` with the full water tier, HDR toggled four times
  (`AE_HDR_TOGGLE_SECONDS=1`): zero validation messages. `--battle` uses this path; not run
  (heavy: consent first).
- `ae-client --bench` scenes run through the module; their explosions are the module's
  settings (`particles.per_frame`, `particles.per_frame_spread`, seeded as the bench's;
  `particles.explode`, `particles.spread` for the scars). Not run (benchmarks wait for consent).

Moved out of the files to delete (`1383551`): `terrain/view.rs` (the source, edits, view with
`TerrainView::new`, the fog of war's feed) and `terrain/info.rs` (`TerrainInfo`, `TerrainUpdate`,
`VisionGrid`, `LodView`, `Wireframe`, `frustum_planes`); the old modules re-export them.

The scene tests on the module (`614e0be`..): `crates/ae_render/tests/skirmish.rs` holds a
harness (`App`: a `TerrainSource`, `GameInputs`, settings and `SceneApp`, with the builders of
master's `TerrainApp`) and 53 scene tests of `gpu.rs` ported to it, their pixel invariants kept.
`App::with_probe(name)` copies one of the module's images to the host after each frame (as master's
tests copied `water.refraction` and `water.reflection`). Not ported: `units_pose_models`,
`units_cull_matches_the_cpu_reference`, `mirror_cull_drops_units_whose_reflection_misses_the_water`
and `lights_clusters_match_the_unculled_reference` (their invariants are GPU readbacks of counts
and lists: the missing-data list below), `surface_refraction_grows_with_depth_*` (a probe of an
engine water shader function), the v4 module tests and the native graph's own. The mirror cull
has a test of its own again: `mirror_tiles_keep_the_reflections_the_water_shows` (2026-12-05)
reads the reflection's indirect counts and the reflection target through probes.

The graph without a GPU: `ModuleScene::describe` declares, checks and appends the tail with no
device (the tail keeps its UI mask format from `create`; an engine side that is `lenient`, as
`Placeholders` is, keeps the module's placeholders for its inputs, with every usage).
`ae_render::scene::describe::{graph, dot}` bake it. `tests/golden.rs` pins 12 plans of
`client/skirmish` with the tail (land with units, shadows, particles and decals presenting, reading
back, HDR10, scRGB, without units; the water map dry and in each tier); the old 37 goldens of the
native graph, `render/default` and the `.graph.json` are gone. `ae-tool render-graph [MODULE]`
writes the same `.dot` for the client's default scene (`--map DIR`, a map package; `--units`,
`--water-quality`, `--readback`, `--hdr`, `--size`, `--set KEY=VALUE`, `--out`), in 0.2 s.
`described_plan_matches_the_declared_one` (GPU) checks that the description bakes the same passes
in the same order as the scene app on a device.

The deletions (`c3dedd0`, `c33f1ec`, `8228188`):

- Client: captures always draw through the module (`--scene` is gone), and `--map demo|text`
  with them. The effect gatherers go: `death_gpu.rs`, `sim::Effects` (deaths, the `fx`
  system's effects as bursts, wakes, water impacts, scorch marks), the X key's and
  `--exercise`'s explosions. The sim's `fx` feed is drained and drawn by nobody. The client's
  `ParticleBlend` is the module setting's name (`particles.blend`).
- Engine: the native graph and `TerrainApp`, `library.rs` and `library/`, `graph_file.rs`, the v4
  module host (`RenderModule`), the terrain, unit, particle, light, shadow, bloom, exposure,
  tonemap and water renderers, and 117 shaders. What stays: the scene host and the tail
  (`scene/`, `encode.rs`, `ui.rs`, `text.rs`), the loaders (`models.rs`'s `ModelSet`,
  `decals.rs`'s atlas, `terrain/tileset.rs`), the CPU terrain work (`terrain/{heightmap,edit,sun,
  view,info,camera}.rs`), the CPU water textures (`water/{caustics,detail,params}.rs`),
  `units.rs`'s instance stream, `lighting.rs`'s tone defaults. `crates/ae_render/src` went from
  about 42,500 lines to 21,000.
- `ae_render_abi` keeps contract v5 and the formats the module and the tail share; the SDK keeps
  `scene`, `build` and `spirv!`. `render/default`, `render/post`, `render/*.graph.json` and
  `assets/effects.json` (now `client/skirmish/src/effects.rs`) are gone.
- The demo graph and the tests' shaders moved into `crates/ae_render/tests/{support,shaders}`
  (`build.rs` compiles `tests/shaders` beside `shaders/`). The SPIR-V gate pins the 19 that
  remain.

The game names its client module (HUD and scene, § One client module below): a package
manifest's `client_module` (a `client/*.wasm` path, game packages only, outside the synced content
hash like `ui/`), packed by `ae-tool pack DIR OUT --client-module NAME|FILE.wasm`. The client takes
`--client-module`, else the game package's module, else the checkout's `client/<game>` (built and
watched).

The tests:

- `tests/skirmish.rs`: 55 scene tests on the module (ported from `gpu.rs`, with the description
  and rebuild-leak tests). `rebuilding_the_renderer_does_not_leak_handles` found
  two leaks, fixed in `c33f1ec`: a rebuild over a running `SceneApp` kept the module's images
  (and their layouts) and leaked the engine inputs' handles, and a full retarget gave none of the
  module's or the tail's handles back.
- `tests/gpu.rs`: the 18 engine tests (executor, aliasing, bindless, mips, encode, text,
  validation, parallel recording).
- Not ported, with the reason:
  - readbacks of counts and lists (on the missing-data list below): `units_pose_models`,
    `units_cull_matches_the_cpu_reference`, `mirror_cull_drops_units_whose_reflection_misses_the_water`
    (replaced by `mirror_tiles_keep_the_reflections_the_water_shows`),
    `lights_clusters_match_the_unculled_reference`;
  - the native graph, `render/default`, `render/post`, graph files and contract v4:
    `the_default_module_renders_like_the_native_graph{,_in_hdr10}`,
    `render_modules_swap_graphs_in_hdr10`, `render_modules_reload_while_running`,
    `the_post_grade_works_above_paper_white`, `tests/module.rs`, `tests/graph_file.rs`;
  - the engine's water renderer internals (the shore field, its declarations, the caustics and
    water inputs' allocation): 16 tests; and `surface_refraction_grows_with_depth_*` (an engine
    water shader probe);
  - `bins/ae-client/tests/water_visibility.rs` (4 tests): the sim's observer stream through the
    native app and the deleted feeds (wakes, impacts, bursts). Their invariants on the module:
    blips and ghosts stay out of the refraction copy
    (`refraction_frames_draw_ghosts_and_radar_dots_over_the_water_only`); floating hulls riding the
    swell are in the full-tier capture, bit for bit with master.

Checked at the end (release client, `AE_VK_VALIDATION=1`, every capture zero validation
messages), against master's captures in `~/ae-refcaps/`:

- bit for bit: `land-units`, `noshadow`, `autoexp`, `coast`, `water-full`, `dc-rcsm`, `dc-off`,
  `dc-normal`, `dc-height`;
- within 1 level (fp16 rounding of the SDR path through the display): `land`, `tiles-none`,
  `water-m7`, `water-refl`, `water-refr`, `dc-cone`, `su`, `lights` and the eight particle-blend
  captures (`ex-*`, `exf-*`).

The decal captures first differed: the client never seeded the view's relief and debug view from
`--decal-relief` and `--decal-debug`, and the view's lines come first in the module's settings.
`scene_inputs` sets them now.

GPU suites: `skirmish` 55, `gpu` 18, `scene` 1, all passing with zero validation messages; clippy
and fmt clean. Not run: the workspace-wide `cargo test` (the permission check refused a run that
heavy; the touched packages ran: `ae_render`, `ae_render_abi`, `ae-render-sdk`, `ae_framegraph`,
`ae-client`, `ae-tool`), benchmarks and `--battle` (they wait for the user's consent).

Guards that cover less than before:

- The SPIR-V gate (`tests/spirv.rs`) pins only the engine's and the tests' 19 shaders; the
  module's are not pinned, and no test pins a whole frame's hash.
- The goldens and `ae-tool render-graph` declare the units before the engine inputs are created:
  the model settings are not there yet, so their plans declare the model passes with no commands.
- `ae-client --bench` records no longer carry the readback counters (`leaves`, `drawn`,
  `units_visible`, `units_cascade*`, `water_triangles`, `lights`, the `anim_*` uploads):
  `bench-diff` against the committed baseline will report them missing.
  The engine's own counters stand in for part of them: on a device with
  `pipelineStatisticsQuery` the profiler runs a pipeline statistics query per pass
  (`Executor::pass_statistics`), and each drawing pass records its last frame's
  `stats/<pass>/vertices`, `vertex_invocations`, `primitives`, `clipped_primitives` and
  `fragment_invocations` (2026-12-05).
- Render modules build with WASM SIMD (`ae_modules::CLIENT_RUSTFLAGS`, `-Ctarget-feature=+simd128`)
  and Skirmish's links with LTO (`5a504ae`); the UI, now the same module's other half, takes them
  too: a client module's floats need not be exact, only the
  sim's must. On the bench the CPU frame moved within noise (the per-frame work was not
  vectorisable as written); the stores above are what cut it.
- `client/skirmish` is not under the workspace's clippy gate (it builds for
  `wasm32-wasip1-threads`); `cargo clippy --manifest-path client/skirmish/Cargo.toml --target
  wasm32-wasip1-threads` shows its style lints.

Exceptions to the boundary, for the user to decide:

- The decal relief's cone maps are baked by the engine (`decals_relief.rs`, `decal_cones.comp`,
  cached on disk), as master did: asset preprocessing beside the atlas loader, like `mipgen`. The
  module could bake them itself into a `State` image on its first frame.
- `models.rs` builds the units' indirect template in the module's layout
  (`ae_render_abi::module::SHADOW_CASCADES` copies, the water overlay's commands): the engine knows
  the module's culls' list layout. The module could build the template from the model tables.
- `fullscreen.rs` keeps `FullscreenProgram` (a fullscreen pass over bindless images); only the
  engine tests use it now. `BindlessProgram` serves the encode.

### Missing data

| What | Master's source | What the module does meanwhile |
| --- | --- | --- |
| Terrain, units and lights counts readbacks (the window title's leaves and drawn, the bench's `leaves`, `drawn`, `units_visible`, `units_cascade*`, `water_triangles`, `lights`, `anim_*` uploads) | `HostRead` passes, `TerrainApp` stats | not shown or reported |
| GPU readbacks the scene tests checked: the units' rows culled, each cascade's model units, the skinning palettes (master's `units_pose_models` compared them with the sim's poses: not ported), the light list's count | `TerrainApp::last_unit_counts`, `last_unit_cascade_counts`, `last_unit_poses`, `light_stats` | the tests keep their pixel checks only |
| An unculled lights reference (every light at every pixel) | `TerrainApp::with_unculled_lights` | none: `model_lights_light_the_ground` checks determinism only |

Selection state needs no entry: the HUD's selection is the client module's own state, which its
scene half draws (§ One client module). The effects' entries (explosions, weapon fire, the X key,
water hits, wakes and impacts, scorch marks, `--exercise`'s explosions, the sim's `fx` effects, bow
spray and bubbles) are served since § Effects.

### Effects

The sim's effects reach the module on a channel (`ae_store::channel`, `ae_abi::channel`): a
content-blind connection from the sim to render that the engine never reads. A stream system alone
decides what goes on it, as it does for rows.

- **The registry** is the game's data, which game code parses (`ae_sdk::content` through the
  catalogue service's `content:read`, `ae_render_sdk::content` through `ae_content::read`).
  Skirmish's `content/data/weapons.json` gives each weapon its range, damage, reload (seconds) and
  the effects it fires (`fire`, at the muzzle) and shows where it hits (`hit`). A unit names its
  weapon (`Weapon`) and its death (`Death`, a weapon whose `hit` is its explosion).
  `content/data/effects.json` lists the effects and the pieces they are made of. Each
  effect has a `life` (seconds) and layers. A layer is a piece, a burst or an emitter of particles, a
  scar or a blast in the waves. It can have a delay, a height, the surfaces it shows on (`ground`, `water`,
  `underwater`, `air`), and can follow the effect's `from` entity or spread from it to its `to`. Its
  particles may be aimed (`aim`, `cone`), and their values follow curves over their life
  (`docs/PLAN.md` § The effect editor). A layer of particles names its `picture` and says all of
  itself; the file's `pieces` are lists of such layers, and an effect has a piece for a layer
  (`{"piece": "shell_hit", "sized_for": 6}`: it is as large as it was made where the sim plays the effect
  at scale 6). A burst that is short and that no one would see does not start (`seen.rs`: out of view, under
  1.5 pixels, or no place left in a very large battle). The file's particle kinds are what the trails, the shells, the vapour and the water's
  spray name. Game code
  asks an effect's index by name. An unknown name stops the match at its first tick.
- **The sim** (`games/skirmish/src/effect.rs`). An effect of no lifetime (a muzzle flash, an
  impact, a fallen unit's smoke) is a record (`FxRecord`) sent on the `fx` channel in the tick
  (`ae_sdk::channel::send`). The runtime merges the workers' sends in key order into the channel's
  outbox. A lasting one (the explosion, 1.5 s) is an entity of its own: `Fx` and an `Expires`, no
  `Position` or `Body`, so nothing targets, senses or streams it as a unit. `expire` despawns it.
  One a script holds (`effect::hold`, `held` in the file) is such an entity with no `Expires`: it is
  on until the script lets go of it, which its owner's `FxSlots` say and the system `held` acts on.
  Sends never change the sim: with no channel (headless, replays) they are dropped. An effect may
  be on its `from` unit (`FX_ATTACHED`; Skirmish's flashes, impacts and smoke): `local` is where on
  the unit, in its frame from its ground point (`fx::at_bone`'s `BonePoint::local`), and `pos`
  stays the world point the stream's visibility and water flag use.
- **The stream** (`view.rs`). `view_fx` takes the sim's turn on the channel (`begin`, `commit`).
  It appends the outbox's records whose point the observer has in line of sight (all for the
  spectator), flagging one over water (`nav:water`). It drops what has expired, and empties the
  buffer for a new observer. `view_fx_lasting` adds each `Fx` entity the observer sees and the
  buffer lacks, with its start. Each record is sent once and kept until it expires; a held one
  (`FX_HELD`) until it ends or goes out of sight.
- **The module** (`client/skirmish/src/fx.rs`). Each frame it takes its turn. It acknowledges each
  record not drawn yet once the frame shows its tick (`ack`, that tick), and starts it as far into
  its life as the frame is past its start. Each layer of an effect on a unit is placed from the
  unit as `loadUnit` draws it (its position lerped and its rotation slerped by the frame's alpha,
  the offset turned by it), its height over the unit's ground point (a burst names where its
  ground is taken: spawn info bit 17, the point in `age.yz`), and at `pos` when the unit is not in
  the feed. A lasting effect seen late starts part way: its bursts
  spawn aged, and the spawn shader moves each particle where the simulation's step would have it by
  then (gravity, then exponential drag, in closed form). An emitter skips what it would have
  emitted. A new observer drops what runs and wipes the particles, so what it sees starts again
  without drawing twice; a lasting effect already started lays no second scar or blast. A held one
  stops once its record is gone, and its particles live on.
- **The client's explosions.** The X key (under the cursor) and `--exercise` (three around the
  target every second) queue up to three shells a frame in `FrameData::shells` (x, z, scale, a seed
  whose top bit says the host's heights put the point under water). A shell is the catalogue's
  `explosion`, or over water its `water_hit` (a column of spray, a splash, a blast in the waves, no
  fireball or scar). A `water_hit`'s scale is the blast's radius in metres, as the sim's weapons
  send it (the cannon's 6, the rockets' 4), so a shell of scale 1 passes 6. They go off
  wherever the observer looks.
- **The water's motion** (master's, from the rows): every 5 ticks a moving floating hull (its
  class's `units.class.N` fourth word, bit 0) throws bow spray and a diving one bubbles, and on each
  tick every unit under way in the water near the wave patch lays its wake (`wave_sources.rs`): hulls on
  the surface and, in Skirmish, the units that wade. The GPU keeps the live sources and a frame
  uploads the new ones ([water.md](water.md) § Wakes, silt and blasts).
- Tests:
  - `ae_services --test fx`: channel sends in key order, the same at every worker count, and the
    digest the same with no channel.
  - `ae_services --test skirmish_stream`: each tick, per observer, the shared buffer holds exactly
    the tick's effects of no lifetime in the allyteam's sight and every lasting effect it sees,
    once each. Acks persist. 1,888 such effects and 79 explosions in its 2,000-tick fight.
  - `ae_services --test skirmish`: flashes, impacts, smoke and every death's explosion in the golden
    match.
  - The module's host tests (`effects::`, `fx::`: late starts, surfaces, delays, emitters).
- Not built: colour and size curves (a layer keeps the kind's start and end values), particle budgets
  and LOD, projectiles. Nothing uses `follow` or `along` yet (beam weapons have their own pass, `beams`, which also draws the effects' `line` layers; a bolt's plasma, `plasmas` in `effects.json`, is `bolts.frag`'s, a beam's look, `beams` there, `rays.frag`'s, and what is at their ends, `bursts` and `sparks` there, `flares.rs`'s).

## One client module (HUD and scene)

Branch `one-client-module`. Skirmish's UI module (`ui-modules/skirmish`, named in
`games/skirmish/client-ui.json`) and its render module (`render/skirmish`) were two WASM
programs on two threads: the HUD on the main (SDL) thread, the scene on the render thread. The UI's
selection reached the renderer through the sim thread and a fake unit class in the stream. They
are one now.

- **One WASM.** `client/skirmish` (crate `ae_client_skirmish`) holds the scene and the HUD
  (`src/ui.rs`, through `ae-ui-sdk`), one program whose halves share their state. A package names
  it with `client_module` (`client/*.wasm`); `ui_module` and `render_module` are gone, and so are
  `client-ui.json` and the client's UI build (`hud/build.rs`).
- **One instance.** `ModuleScene` links the UI's `ae_ui` imports into the module's store and calls
  `ae_ui_init` and `ae_ui_update` on the same instance as `declare` and `frame`
  (`module::SceneWasm::{ui_init, ui_update, set_projector}`). `ae_ui::module` is the imports and
  the calls only (`link`, `UiExports`, `project`, which maps world points to the screen
  through the engine's `Projector`, and `camera`, the frame's world-to-clip matrix and drawable
  size, `ViewCamera`, for rays the module casts itself); the HUD reads its units from the render world, so
  `ae_ui` and `ae_render` depend on no sim crate.
- **The hang guard.** Fuel is gone (it instruments every instruction of the frame path): one engine
  per process with epoch interruption, a thread ticking it every 100 ms, and a 2 s deadline per
  call, scene or UI (`module::HANG_SECONDS`; `a_hung_call_is_stopped_and_the_module_has_no_ui`).
  **Memory** (2026-12-01): a client module builds for `wasm32-wasip1-threads` and imports a
  shared `env.memory` the host makes, laid out as the sim's (`ae_wasm::guest::GuestSpace`): the
  module's part (its initial memory plus 4 MiB for libc's own malloc), then one page pool that
  its heap (`ae-render-sdk` installs `ae-heap`'s dlmalloc) and the render world's columns share,
  and that alone grows the memory, up to 4 GiB (`module::MAX_MEMORY_PAGES`). A shared memory
  never moves. The host runs wasi-libc's `__wasi_init_tp` and the constructors at load (a cdylib
  has no `_initialize`); without the first, std's pthread keys spin. Imports: `ae_ui`, the
  guest heap's (`env.ae_pages_*`, `env.ae_sbrk`) and WASI, of which the few std calls work
  (`ae_wasm::guest::link_io`) and the rest trap. A trap's error carries what the module wrote to
  stderr.
- **One thread.** The client step (`bins/ae-client/src/play.rs`, `SceneApp::with_client`) runs on
  the render thread at the top of each frame, before the engine inputs refresh and the module's
  `frame`: it takes the queued input, routes it through the HUD first, then acts on the world's
  share (right clicks order the selection, the camera, pause, X, Y), pumps the UI half and has
  RmlUi lay the HUD out for the tail. RmlUi's context is made there (it stays on the thread that
  made it). The main thread pumps SDL, sends each batch over a channel (`std::sync::mpsc`), and does
  what the step asks of the window (quit, HDR, vsync, text input). `ae_ui::Feed` is gone: the tail
  takes the step's frame.
- **Selection is the client's.** The UI half keeps it; the scene half turns it into a bit per
  instance row each frame (the stream writes the observer's rows in the view's order; the bits are
  built only when the view's tick is the stream's) and uploads it (`units.selected`): a selected
  model's base colour goes halfway to white (in its fragment shader, after the class colour: the
  fox's vertex colour is white already; the flag rides on the top bit of the flat material word,
  since a vertex output of its own cost the fox scenes 3–4% on `pass/units`), the reflection draws none
  (`the_module_draws_the_units_its_hud_selected`, the placeholder and a block model, which fails
  without the tint). The bits are made once per view tick and selection change and kept for the last
  two ticks: the sim publishes the view before the stream, so a frame can read a view a tick
  ahead of its stream; a frame whose stream is a tick ahead of the view draws no selection. The sim thread
  keeps no selection: the module's orders carry the ids (`guest::send`, `docs/COMMANDS.md`), the
  client queues them with their observer epoch (`UiInput::Send`), and the sim orders only the
  sender's own units among them.
- **Observer changes** are an event (`Event::Observer { ally }`, UI ABI 5), not a module restart,
  which would wipe the scene's state. A rebuilt module is a new instance: its UI starts again from
  its declaration. A load whose UI declaration RmlUi refuses runs its scene with the UI stopped.

- **The tail keeps the HUD's frame** (`Tail::set_ui_frame`) over a retarget (an HDR toggle) or a
  rebuild; `rebuilding_the_renderer_does_not_leak_handles` draws a HUD box through every cycle.

What changed in behaviour:

- Linear memory was capped at 1 GiB (the UI module had 256 MiB, the render module none); since
  2026-12-01 it grows to 4 GiB with the page pool. The 16 MiB module size cap is not enforced.
- A module load whose UI declaration RmlUi refuses stops the HUD (the scene runs on); the UI
  module's own reload used to keep the running UI.
- A game whose module has no UI half has no selection: the client's own left-click selection
  (`UiInput::Select`) is gone.
- `ae-client --bench` runs no HUD, so `bench-diff` does not see the HUD's work, which now runs in
  the render thread's frame.

Checked: `cargo test --workspace` (311 passed), the scene GPU suite (56, with the selection test)
and the engine GPU suite (18) before the review fixes; after them the selection and rebuild tests
again, the HUD tests (4, on a module instance with no GPU) and `play.rs`'s 2, the goldens
(unchanged), the module's host tests (17), clippy and fmt. Captures against master's in
`~/ae-refcaps/` (HUD included): `land-units` bit for bit, `land` and `su` within 1 level, as
before the merge; zero validation messages. 6 s window runs (one with `AE_VK_VALIDATION=1`,
`--exercise` and HDR toggles: 8 swapchain recreates, zero validation messages). 
Timings (`ae-client --bench all`, RTX 3060 Ti, 1280x720, `bench-diff` against master fef64cf, two
runs each side, alternating): `gpu_total`, `cpu_frame` and `cpu_record` are unchanged in every
scene (within run-to-run spread). The flags `bench-diff` raised were the known two-mode passes
(`pass/water`, `pass/lights`, `pass/particles composite`: master hits the same high mode on a
rerun). With the selection as its own vertex output, `pass/units` in the fox scenes was 3–4%
slower in every run (`live-fox` 2735 → 2823 µs); with the flag on the material word, three
alternating runs each: `live-fox` 2720 vs 2696 µs, `near-fox` 1430 vs 1422, `army-fox` 2381 vs
2367, `army-model-lights` 3744 vs 3714 (master vs branch, best of three). No HUD in these runs.
