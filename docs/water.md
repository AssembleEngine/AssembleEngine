# Water (M16)

> Since the move to game-side rendering ([GAME_RENDERING.md](GAME_RENDERING.md)), the passes,
> pipelines and shaders this page describes are Skirmish's render module (`client/skirmish`); the
> engine keeps the loaders, the CPU textures and the map's CPU work. Names of engine code from
> before the move (`TerrainApp`, library passes, `assets/effects.json`) refer to that history.

M16 ports the water stack of `~/RedAlert-graphics` (the C++/Vulkan reconstruction of Red
Alert 3's look) into the frame graph. This document is the survey the port starts from:
the prototype's passes, resources, parameters and published costs, captures of the
prototype and this engine at RTS cameras, and the mapping from one to the other.

- Scope and milestones: `docs/PLAN.md` § M16 and the M16 plan.
- Engine baseline: M7 water at `8c5cbb9` (one flat quad; no reflection, refraction,
  underwater pass, displaced mesh, wakes, spray or bubbles).
- Prototype: `21c28f9`.
- Survey and captures: 2026-11-23, stage 1 (M16.3).

Status: complete (2026-11-25). The survey, the coast fixture, the tiers and the
passes are in; M16.10's four coast scenes and M16.21's measurements are in
"Benchmarks (M16.10, M16.21)" below. The engine's GPU times were measured with
the user's consent on an idle machine.

## Captures

All captures are 1280x720 and are stored at 800x450 under `docs/water/`. The machine is an
NVIDIA GeForce RTX 3060 Ti (device `driverVersion` `0x9b124100`, i.e. 620.73.04), Linux
7.3.5, Vulkan loader 1.4.363, device API 1.4.357, with `VK_LAYER_KHRONOS_validation`.

| Capture | Camera | Settings |
| --- | --- | --- |
| [prototype overview](water/prototype-overview.png) | eye (157.8, 390, 275.1) m, yaw −2.54, pitch −0.95, 48° fov, looking at the island | 180 frames from t = 9 s at 1/60 s; waves 1, bloom, cloud shadows and merge on |
| [prototype fleet](water/prototype-fleet.png) | eye (52.6, 130, 91.7) m, yaw −2.54, pitch −0.95 (the prototype's default) | as above |
| [prototype close](water/prototype-close.png) | eye (110, 35, 110) m, yaw −2.264, pitch −0.242 | as above |
| [prototype blast](water/prototype-blast.png) | fleet camera | bomb at world (0, 80) at t = 10.2 s, crater radius 10 m; 21 frames from t = 10.2 s (the capture is t = 10.53 s) |
| [engine overview](water/engine-overview.png) | `--camera 4300,4000,5200,0.35,0.70` (target x, z; distance; yaw; pitch) | `--map coast --map-cells 1024 --units 600 --ticks 30 --capture-frames 8`; M7 water on, shadows on, fog on, temperate tileset |
| [engine fleet](water/engine-fleet.png) | `--camera 6300,3700,1300,0.35,0.45` | as above |
| [engine close](water/engine-close.png) | `--camera 6300,3700,220,0.35,0.30` | as above |
| [engine below](water/engine-below.png) | `--camera 6300,3700,260,0.35,0.02`: the eye is about 30 m under the 42 m surface | as above |

The prototype has no camera command line and clamps its camera above the water (its
`moveCamera` keeps `cameraPos_.y >= 2.5`), so its stills come from a temporary copy of the
checkout with a `--camera X Y Z YAW PITCH` option added (option parsing plus a
`Renderer::setCamera` setter; no rendering change). The user's checkout is untouched.

The overview, fleet and close captures are the three matched pairs. The blast capture is a
standalone prototype reference: M7 has no blast ring to pair it with. The below-surface
capture is engine-only: the prototype has no such view, so its baseline stands alone and
stage 6 (M16.19) designs the look.

`engine-below.png` is the pre-M16 look from under the plane: the M7 quad has no back face,
so the surface is absent, the sky is visible, and the seabed and the ships' markers are
not refracted. That missing surface, the fog and Snell's window are exactly what M16.19
adds.

### What the captures show

- **The prototype reads at its scale.** At its default camera (130 m up, a 2.6 km ocean
  square around a small island) the shallow shelf turns from sand to turquoise to deep
  blue over some 100 m, the shore breakers are readable, hulls carry paint, and the blast
  is visible as a spray ring plus a whitewater centre. The submarines' propeller bubbles
  and their submerged hulls are only just visible at this camera; the large dark
  red-brown patch under the island is the sea bed at depth, tinted by the water.
- **The engine's M7 surface is a flat quad.** The coast's shelf colouring and the material
  patches are already there — `terrain.frag` owns the depth tint and caustics under
  `FLAG_WATER` — but the surface is one plane: no hull reflection, no bent refraction, no
  displaced crests, no wake and no ring. The close capture shows the surface's fine
  analytic ripples and the sun's glints; the fleet and close captures show how small the
  client's placeholder unit markers are at these distances, so hull readability must be
  judged after M16.8/M16.16 (models and riding hulls), not from these markers.
- **The scales differ by more than an order of magnitude.** The prototype's wave
  simulation covers 600 m and its mesh square 2.6 km; the coast fixture is 8.2 km (1024
  cells x 8 m), and the engine overview camera is 3.3 km up against the prototype's 390 m.
  Wave trains of 0.75-48 m and wakes a few metres wide are sub-pixel at the overview
  camera. This is why M16 clips wakes to a camera-centred patch with a distance cut-off
  and fades to the analytic trains outside it, rather than refining the whole map.
- **The prototype's mesh edge shows** as the square's rim in the overview capture (the
  sky beyond it). The engine's camera-centred patch avoids that only if the far water
  hands over to the M7 analytic surface; a hard patch edge would be worse than the
  prototype's.

## Prototype frame

`src/draw.cpp` (pass order ~240-490), with the resource sizes the prototype allocates for
a `w` x `h` swapchain (`src/renderer.cpp`, `src/scene_types.hpp`):

| # | Pass | Writes | Reads | Notes |
| --- | --- | --- | --- | --- |
| 1 | Wave particles | `simImage_[1]` 2048² RGBA16F, `churnImage_` 1024² RGBA16F | 65 536-slot particle ring | Additive quads; the vertex shader evaluates `pos = start + vel x age`; amplitude fades `exp(-age/4)`, clamped `min(amp, 1)`; wakes at the Kelvin half-angle (0.354 x hull speed) from bow and stern every 0.05 s. The same ring is drawn twice: first with `particle_churn.vert/frag` into the churn target (unblurred: the churn footprints are soft and wide already), then into the raw displacement (`src/draw.cpp:263-275`) |
| 2 | Effect particles | `simImage_[1]` 2048² RGBA16F | 4096-slot effect ring | Blast splash and bow spray stamp a 4x4 procedural flip-book (cavity/rim, collapse, jet) into the raw displacement only; they make no churn (`src/draw.cpp:263-275`) |
| 3 | Static displacement + blur | `simImage_[0]` 2048² RGBA16F | `simImage_[1]` | One 32x32-tile compute dispatch: separably blurs U then V in shared memory, adding two scrolling static octaves and RA3's transversal/longitudinal kernel; 600 m over 2048² = 0.29 m per texel |
| 4 | Adaptive ocean mesh | draw list and indirect args; ~38k-167k triangles | `simImage_`, error grid 256² | CBT/LEB over a 2.6 km square (`kOceanExtent` 1300); split above 1 px, merge below 0.7 px, spacing capped at 48 px; error = analytic swell `A (kL)²/8` plus measured displacement curvature |
| 5 | Shadow map | 2048² D32 | terrain, objects | One orthographic sun shadow: `lookAt` from the sun 300 m out, an orthographic box of ±235 m around the island, depth 1-750 m (`src/draw.cpp:63-69, 295-321`). The water receives it, hulls darken the water's environment term, and the caustics are scaled by it |
| 6 | Reflection | full-size RGBA16F colour + D24S8 depth | terrain and above-plane units | Mirrored camera, geometry only, sky and water excluded; detail normals break it up |
| 7 | Opaque scene | full-size RGBA16F + D24S8 | | Terrain, objects, sea floor |
| 8 | Underwater pass | `refractionImage_` full-size RGBA16F | opaque HDR colour + depth, caustics, shadow | Full screen: reconstructs world position from depth, leaves above-water/sky pixels; depth LUT tint (absorption + in-scatter), caustics projected along the sun and scaled by the shadow; submerged-unit tint and optional aids |
| 9 | Bubbles | `bubbleImage_` full-size RGBA16F | scene depth | Separate premultiplied layer of small rim-lit bubbles, drawn after the underwater pass; the ocean samples and softens it |
| 10 | Water surface | HDR scene | `simImage_[0]`, churn, reflection, refraction, bubbles, shadow | `ocean.vert` displaces by the simulation and analytic swell (`.13` clamp, eased). `ocean.frag` starts from the refracted, tinted water and adds `min(reflection, 1) * (0.3 * clamp(fresnel * 2, 0, 1))` plus `skyLum * ENV_COLOR * fresnel * 2 * shadow` (`shaders/ocean.frag:434-438`); RA3's flat `reflection * .5` is not what the prototype does, it weights the HDR reflection by Fresnel so looking straight down mostly shows the water. Churn normals (churn, not foam colour), shore foam and sun glints are added on top |
| 11 | Spray | HDR scene | | Ballistic clumps with soft-particle fades over the water |
| 12 | Post | LDR | glow | Bloom (0.3 strength, quarter res) and the tone curve |

The prototype's host also draws the sea floor's material (sand, weed, rock), a seabed
texture whose third channel is the shore travel time (Dijkstra to 8 m depth), a baked
caustic web (256²), a 64-frame wind-ripple normal array (256², 12 s loop), a foam texture
(512²) and a 512² cloud-shadow map. Cloud shadows, the sky, its bloom and the decal merge
are outside M16's committed scope.

### Parameters (prototype)

| Constant | Value | Meaning |
| --- | --- | --- |
| `kSimArea` | 600 m | Side of the wave simulation square; the camera-centred patch M16 builds on |
| `kSimTexSize` | 2048 | Simulation texture side (0.29 m/texel) |
| `kDispScale` | 5.0 | Horizontal displacement scale of the height field |
| `kHeightScale` | 8.0 | Vertical displacement scale |
| `WATER_ABSORB` | (0.22, 0.10, 0.09) x 0.5 per m | Channel absorption (inverse metres) |
| `SUB_ABSORB` | 0.6 | Submerged-unit absorption multiplier |
| `SUB_TINT` / `SUB_TINT_MAX` / `SUB_KEEP` | 4.0 / 24 m / 0.6 | Unit tint: as if through 4x the water above, at most 24 m, keeping at least 0.6 of its brightness |
| `CAUSTIC_TILE` / `CAUSTIC_STRENGTH` / `CAUSTIC_SPEED` / `CAUSTIC_FADE` | 14 m / 0.6 / 0.012 s^-1 / 9 m | Caustic web scale, strength, drift and depth fade |
| `kWaterLodTargetPx` / `kWaterLodMaxSpacingPx` | 1.0 / 48 px | Split threshold and spacing cap |
| `cbt_error` grid | 256² | Curvature/amplitude grid over the simulation area |
| `SPRAY_SOFT` | 0.2 | Spray soft-particle depth scale (m) |

### Published costs (prototype README, RTX 3060 Ti)

| Work | Cost |
| --- | --- |
| Tiled blur, both axes in one dispatch | 0.27 ms (two fragment passes: 0.60 ms) |
| Plain 2048² copy | 0.17 ms |
| Blur with the static displacement folded in | 0.36 ms (the separate pass it replaces: 0.165 ms) |
| Curvature pyramid rebuild / amortised | 0.24 / 0.12 ms per frame |
| Anisotropic caustic filtering (not used) | 0.20-0.25 ms |
| Bloom and cloud shadows, whole frame | about 0.1 ms |
| Terrain shading after the LOD change | 0.69 -> 0.15 ms |

Triangle counts at 1920x1080 (prototype README): 38k / 52k / 74k at default view with
`--waves` 0 / 1 / 2; 50k / 97k / 167k at its low oblique camera. The same capture prints
28k (overview), 43.8k (fleet) and 20k (close) at 1280x720.

## Engine baseline (M7) and where each pass goes

Today the engine's frame is: units reset/pose, terrain LOD, units cull/count, shadows,
lights, particles sim and shadows, terrain, units, **water**, particles, exposure, bloom,
tonemap, readback. The water is one pass:

| Today | Pass | Writes | Reads |
| --- | --- | --- | --- |
| Water surface | `water.draw` (graph name `water`) | `scene` (load), `glow` (load) | `depth` (read-only), `shadows`, lights tables |

`water.vert/frag` draw one map-sized quad at the water level. `water.frag` builds normals
from eight analytic sine trains (0.75-48 m, angles 0.2-1.4 rad, slopes 0.05-0.08) that
fade to a roughness term at distance and pixel size, adds Fresnel sky, sun glints (GGX
through the M12 light path), distance fog and shore foam, and blends over the opaque
scene with the depth test deciding coverage. Under `FLAG_WATER`, `terrain.frag` owns the
depth tint and caustics for the seabed (`terrain.frag:422-444`).

M16's pass map, from the architecture's §2.2 (all new names are graph resources, and all
barriers are inferred):

| Prototype pass | Engine pass | Tier flag | Writes |
| --- | --- | --- | --- |
| Wave and effect particles | - (uploaded into buffers that the GPU keeps) | `water_waves` | `water.points`, `water.rings`, `water.wakes` |
| Particle displacement stamps | `water.splat`, `water.churn` | `water_waves` | `water.raw` (RGBA16F camera patch), `water.churn` (RG16F) |
| Static displacement + blur | `water.blur` | `water_waves` | `water.waves` (height + normal) |
| Adaptive mesh | `water.lod` | `water_waves` | `water.mesh.*` (indirect list) |
| - | `water.shore` | data | `water.shore` (R16F travel time), `water.caustics` |
| Reflection | `terrain.cull_reflect`, `units.reset_reflect`, `terrain.reflect`, `units.reflect`; `units.cull` also writes the reflection's unit lists (or a module declares `units.cull_reflect`) | `water_reflect` | `water.reflection` (scene format, scale 0.5) + depth, `water.reflection.mips` (`mirror mips`) |
| Underwater pass | `water.underwater` | `water_refract` | `water.refraction` (scene format, full size) |
| Bubbles | `particles.underwater` (the split's below-water run) | `water_refract` | `water.refraction` (load) |
| Water surface | `water.draw` (RICH adds the underside) | tier-specific variants | `scene`, `glow`, depth read |
| Spray | `particles.draw` (above-water run) | `water_waves` | as today |
| Underwater view | `water.volume` | `water_volume` (requires `water_refract`) | `water.volume.out`, which the meter and tonemap read in place of `scene` on the frames it draws (skipped while the near plane is above the level plus the waves' bound, or the water is off) |

Ownership is decided by the baked graph, not the flags: `terrain.frag` loses the tint and
caustics only in a graph with `water.underwater`; `water.draw` samples refraction only in
a graph with `water.refraction`; `render/post`, which declares no water pass, therefore
keeps M7 water byte for byte. The M7 shaders never read `WaterLook`, so their SPIR-V
stays identical (`tests/spirv.rs`).

## Contracts that shape the port

- **One owner per effect.** The tint and caustics belong to `terrain.frag` in the M7 path
  and to `water.underwater` in the refract path, never both. The surface's reflection and
  refraction sampling belongs to `water.draw`'s RICH variant.
- **Visibility.** Every copied target draws from the observer's view stream only: blips,
  ghosts and explored-only cells contribute nothing (strict everywhere; the shadow pass
  included). A reflection of a ghost would be a lie. Hidden-unit frames must be
  byte-identical to frames with the unit removed (criteria 12-14).
- **Determinism.** All water animation is view-side: emitters come from the view stream
  and impacts from the client's water feed. No water state enters a sim digest, and no
  render pass stalls a tick.
- **Single scene transform owner.** All passes consume the graph's depth and colour with
  declared roles; the copies are graph resources so barriers, lifetimes and resize follow
  the executor, not hand-written transitions.
- **Data.** Absorption, wind, swell, foam, caustics and the aids move to
  `MapInfo.water` (`WaterLook`) with defaults equal to today's constants; old archives are
  byte-identical (`map.json` gains no field). The M7 path ignores the settings on purpose.

## The coast fixture map (M16.2)

`ae_nav::scenario::coast_terrain(cells)` is deterministic (`COAST_SEED`) and 8 m per cell:

- a north-south coastline with a sand beach;
- a 0-4 m shelf with sand, rock and weed (forest) patches;
- a drop to a basin 30-34 m deep;
- a river entering at the north edge, bending east and opening into the sea at a mouth,
  with one ford (1.5 m) a land unit can cross;
- water at 42 m (`COAST_WATER_LEVEL`), start points on land (`coast_starts`).

`ae_services::nav::Map::Coast` and the GPU test `coast_fixture_renders` use it. The client plays it
from a package: `ae-tool map-export coast 768 target/coast`, then `ae-client --package target/coast`
(it was the client's `--map coast` until 2026-12-18, which the captures' settings below name; a
package names no tileset, so its ground is drawn in plain colours). `ae_map` exports and loads it bit-identically (nav digest
included). The render-side GPU tests take the same generator's terrain through
`Heightmap::from_cells`, so the fixture the shaders see is the fixture the client loads.

## Water settings and the data bake (M16.4, M16.5)

A map package may carry a `water` object in `map.json` (`ae_map::WaterLook`): absorption per
channel, the shallow and deep in-scattered radiance, the wind's direction and speed, the
dominant swell's amplitude and length, foam, the caustic scale, the submerged-unit limits
(`sub_tint`, `sub_keep`, `sub_tint_max`) and the outline aid. Every field is optional and
defaults to the M7 frame's values (the table test in `crates/ae_render/src/water/params.rs`
ties each default to its source constant); an archive without the object loads and
re-exports byte for byte. The client converts it into `ae_render::water::WaterParams` field
by field. The default client tier is `m7`. Select `off`, `reflect`, `refract` or `full`
with `--water-quality`.

Two baked inputs exist for the rich tiers, made when a graph asks for them and neither
sampled by M7:

- **Shore travel time** (`water.shore`, R16F, one texel per ground height sample): a jump
  flood from the waterline, baked on the GPU. A texel holds the seconds a swell crest
  takes to reach the shore: zero at the waterline and rising seaward, its distance taken
  over the shallow-water speed at the 1 m break depth (`0.6 sqrt(g * 1 m)`). The seeds are
  the water texels with a land neighbour, stored as integer texel coordinates (RG16UI):
  exact at the 2560-cell default and the 8192-cell archive limit, where a half-float
  centre would already round. The `water.shore` pass is conditional: it records only after
  the ground changed (the app marks it from a terrain update's cells) and on the first
  frame. On an edit the field is rebuilt in full — a new waterline can be the nearest shore
  for a wedge of the sea, so a partial rebuild would be wrong beyond the edit — and the
  values outside the new shore's influence are unchanged; the GPU test raises an island in
  the river channel and checks that only its neighbourhood moved. There is no offline bake,
  and the field follows every live edit.
- **Caustic web** (`water.caustics`, RGBA8 256² with the full mip chain): a deterministic,
  tileable pattern with integer wave periods, computed on the CPU and uploaded once through
  `upload::image_mipped`, whose GPU mip generator makes its chain. Being uploaded already,
  it starts shader-read-only and its first graph read keeps it (the graph executor starts
  an external image at the layout its binding declares, so the upload is not discarded).

Both are `library.rs` resources. A graph declares them as External images with the library's
format and size; a graph file or module may instead name them as `library` resources
without a descriptor and the host fills it in. `water.shore` is a compute pass; the caustic
web has no pass (it is made with the renderer, like the terrain's textures). A scene
without water cannot declare them.

`TerrainApp::with_water_data` requests both images for the native graph. The default
refract graph requests the caustic web. A graph
that declares either image makes the app allocate the data before wiring, and a graph that
stops declaring them drops it. The M16.1 frame gate covers M7, water-off and dry scenes.

## Refraction and submerged units (M16.9–M16.14)

`water.underwater` samples the opaque HDR scene and reverse-Z depth. It reconstructs the
world point and writes a full-resolution `water.refraction` texture. Wet pixels carry
alpha 1. The sky and above-water geometry clear to zero. `water.draw` increases the
sample offset with seabed depth and blends back toward the centre sample at mixed wet/dry
footprints and sharp colour changes. `full` also samples the planar reflection.

The underwater pass linearly interpolates a per-channel absorption table at one-metre
intervals from 0 to 128 m. Sun-projected caustics fade with depth and use the terrain and
unit shadows. The refractive terrain variant supplies mipped sand ripples and grain, weed
and pebble layers. Units the observer owns or sees mark their scene pixels with alpha 0.5
(`rowSceneAlpha`), the submarine and what walks the bed or wades alike, and so do units' wrecks; props and shots
do not, and the water tints them as it does the bed. Over a marked pixel the pass multiplies the
tint path by `sub_tint` (1), floors transmission at `sub_keep` (0.4: a unit keeps that much of
its paint however deep it is; the player's setting `water.units`, in percent, goes before the map's and takes effect at once), caps the path at `sub_tint_max` and adds a soft outline when
requested by the map. The copy's alpha is 2 there, and `water.sub.surface` (1: all of it) says how
much of the surface's sheen and glints lies over such a pixel. The marking (`SUB`) variants run
while a unit is under the water or stands on ground below its level (`Feed::submerged_rows`), or a wreck lies there
(`props::wrecks_under`).
`the_water_is_clearer_over_a_unit_than_over_a_prop` compares a unit and a prop of one model.

Crossing's coast places submarines among its ships. Enemy submerged hulls require sonar
coverage. Radar-only, explored-only and ghost rows contribute no geometry, lights or
shadows to the water copies. Blips and ghosts draw over the surface in their own pass
(`units.water_overlay`). The units' cull sorts each row once by its state: Own and Seen rows
into the scene's lists and the shadow cascades', blips and ghosts into the overlay's (the
back of each camera region, under their own indirect commands), so neither draw runs the
other's vertices.
Submerged effects use sonar and surface effects use line of sight. Switching allyteams with
Y clears pending impacts and particle bursts, retires live particles and starts fresh
ghost history for the new observer; what its side has explored is the sim's (`Visibility`)
and stays.

```sh
cargo run --bin ae-client -- --package target/coast --units 200 \
  --water-quality full --camera 4820,2520,550,0.4,0.54
cargo test -p ae_render --test skirmish -- --ignored --test-threads=1 refraction
```

Add `--teams 2 --observer 0` to exercise sonar and observer switching. The client's
visibility tests (`water_visibility`) ran on the native app and went with it; on the module,
`refraction_frames_draw_ghosts_and_radar_dots_over_the_water_only` checks that blips and ghosts stay
out of the refraction copy.

## Surface dynamics (M16.15–M16.18)

`full` adds a 1024×1024 world-space wave patch whose footprint grows with the
camera distance, from 300 m (the prototype's 0.29 m texel) to 1600 m across.
The patch follows the view and fades into the analytic swell at its edges.
Moving floating units in the current observer stream drop wave particles;
eligible impacts drop a blast's. GPU passes stamp them into `water.raw` and
`water.churn`, and a tiled blur adds the static displacement and the swell
and writes slopes and height to `water.waves`. Delivery 4 (below) replaced
the first version's ribbons and single sine with the prototype's model.

The surface has its own conforming concurrent binary tree (CBT) and uses
terrain's longest-edge bisection and reduction shaders. It refines the
patch using projected displacement error and a spacing bound. The
surface, refraction mask and floating hulls sample the same height field.
The close-camera probe checks hull motion between a swell crest and
trough and verifies that the crest leaves the visible hull clear.

Moving visible ships throw spray to both sides of their bows (at the end of the model, not of the circle they steer by:
`units::Hull`), low, so that none of it hangs over the deck; units that walk the bed lay a wake and stir up silt. Moving submarines emit propeller
bubbles when owned or visible to sonar. An impact can produce surface
splash or submerged bubbles. Sorted and packet blends split the visible
particle list at the displaced waterline. Surface bursts keep emissive
spawn centres above the water. Emissive particles use their centres to
choose a layer so a surface explosion keeps the flash intact. Submerged
flashes fade out toward the waterline. Other particles that intersect the
surface go into the submerged layer. The underwater draw writes exposed
refraction colour with the wet mask intact at either particle resolution. It comes after the
underwater pass, so it tints its particles itself, by the map's water and their depth: light is dimmed
on the way down (all colours alike) and on the way up (red first), and the water's own colour lies over
them. A shot's model (a torpedo's) is dimmed both ways too. No effect has colours of
its own for being under water.
Above-water particles draw over the surface.

Loss of sight stops new wakes and bubbles from the contact. Effects
already emitted decay over their own lifetimes. Switching observers clears
pending effects and retires the live ones. Client GPU probes exercise
hidden ships and submarines, radar and ghost states, the sonar transition,
observer switching and the two particle draws.

## Underwater view and quality (M16.19–M16.20)

The volume pass tests each near-plane pixel against the displaced waterline. Its entry
blend and the surface's near-plane fade smooth the crossing. The underside shows light
transmitted inside Snell's window and total internal reflection outside it. The reflected
colour uses nearby wet refraction samples and a colour between the deep and shallow
water, so the mirror beyond the window still reads lighter than a look down. The final pass
uses distance-based absorption and in-scatter to shade wet geometry, bubbles and the
surface. Light comes from above: the in-scatter is brighter looking up and darker looking
down, and it and the geometry under water darken with depth (to a quarter of daylight in
the deep), so the view keeps a sense of up and down. A unit the observer owns or sees keeps `sub_keep`
of its paint here too, however far from the eye, and as much of its light; the refraction image leaves
out the tint of the water over it while the eye is under water, or it would be tinted twice. Rays that start in air copy the scene
through exactly. The volume image feeds both exposure and tonemap.

The client keeps the camera's eye out of a 2 m band around the water level, which the
displaced surface can reach (the swell lifts it up to about a metre, the patch is clamped
to ±4 m): an eye in it moves to the nearer edge, or above the
water when the seabed leaves no room below. Without it the swell carried an eye at the
surface in and out of the water every few seconds.

The surface and the ground both end at the map's edge. In the tiers with refraction the bed's
tint is in the refraction image, which only the surface samples, so from outside the map the bare
bed showed under the surface's edge. `water_wall.vert` and `water_wall.frag` close that side: four
upright quads along the map's edges, drawn in the `water` pass before the surface, show the
refraction image, or the water's own colour over an assumed bed where a ray meets no ground (the
far side, seen from inside the map). The `water` pass has one sample a pixel and comes after the
MSAA resolve, so the wall smooths its own edges: its bottom runs a few pixels past the bed's edge,
over the ground mesh's, and fades out over the sky; its top runs under the surface, whose own edge
at the map's fades over a pixel (`water.frag`). `m7` and `reflect` have no wall: their terrain tints its own
bed. The land's side at the map's edge stays open.

The client defaults to `full` on maps with water. `--water-quality m7` selects the analytic
surface, `reflect` adds planar reflection, `refract` adds the shaded seabed and submerged
hulls, and `off` removes the surface. Unsupported rich formats or usages trigger an M7
fallback. O toggles the installed surface. The camera orbits a point on the ground, which
under water is the seabed. With the volume on, F (or a right-drag up) tilts the camera past
horizontal, down to 4 m above the seabed. Over water the wheel zooms in to 5 m from the
orbit point instead of 20 m, so zooming in carries the camera down to the seabed. Page Up raises
the orbit point off the seabed and up through the water, Page Down lowers it, and Home
returns it to the ground; Ctrl+P prints the camera with that height. Looking down, the wheel lowers
a raised orbit point too, once it is at the closest distance: zooming in goes on down to the
ground, which the point then follows. To look up at the surface
from below, raise the orbit point above the water and tilt down. The optional sixth
`--camera` value sets the same height from the command line:

```sh
cargo run --locked --bin ae-client -- --package target/coast --units 120 \
  --camera 4816,2800,22,0.1,-1,57.5
```

## The prototype's pieces in `full` (M16 deliveries 4 and 5)

Delivery 3's `full` tier had the passes but cut-down contents: one sine of swell, wakes
stamped as ribbons that lived 1.8 s, a 3×3 blur, foam only where the water was under 1.6 m,
a sky reflection that turned the sea milky, and explosions on the water that used the land's
fireball. Delivery 4 ports the prototype's pieces themselves (`~/RedAlert-graphics`:
`ocean_waves.glsl`, `wave_particle.glsl`, `blur.comp`, `particle_churn.*`, `ocean.frag`,
`scene.cpp` `emitBoat` and `emitBomb`). The port is not a match for the prototype's look:
its constants assume a 640 m island seen from 100-300 m, and several of them had to change
for an RTS map (below). Delivery 5 changes the seabed, the underwater pass and the caustic
web, which the `refract` tier shares; the M7 and `reflect` frames are unchanged.

The prototype was written from EA's published Red Alert 3 shaders, which are under the GPL. On
2026-12-19 the parts that still followed them (the static displacement, the blur's kernel, the wave
particles' fade, the ripple octaves with the normal they compose into, and the sheen's weight) were
replaced by this engine's own, described below. The captures in this file are from before that.

- **Swell** (`water_swell.glsl`): the prototype's three trains, each A((1 + sin)/2)²,
  turned so the first runs with the map's wind, scaled from its 105 m train to the map's
  swell length and from its default sea (0.4 m) to the map's amplitude, and depth-limited
  near the shore. The blur adds it to the patch, where floating hulls ride it; beyond the
  patch the surface takes its gradient.
- **Wind chop** (`windChop` in `water_blur.comp`): two trains of a tileable fBm height, on 47 m
  and 29 m tiles, running 22° and 35° either side of the swell's heading at a quarter of the
  deep-water speed of their length, added as the filter loads its tile.
- **Wave sources** (`wave_sources.rs`, `waves.rs`): records evaluated in closed form on the GPU, in buffers
  that it keeps; a frame uploads only the new ones. Three kinds: a point (`water_splat.*`, at most 32,768:
  a blast's splash stamp, the prototype's crater flip-book evaluated, and nine bumps of churned water whose
  whitewater comes as the thrown water falls back), a ring (`water_ring.*`, 4,096: all the waves that a
  blast sends out, in one strip) and a stretch of a wake (`water_wake.*`, 131,072 and 16,384 being laid). As
  a kind's slots fill past half, new records get shorter lives, so that none is cut off. § Wakes, silt and
  blasts below has what they look like.
- **Filter** (`water_blur.comp`): a biweight bell, (1 − (k/10)²)² over its sum, along U then V
  on a 32×32 tile in shared memory; its derivative taps give the slopes from the same pass. A
  soft limit (linear to 0.72 m, easing towards 12.8 m) at 2 m a raw unit; the patch is clamped
  to ±4 m (`WAVE_BOUND`). The surface moves vertically only.
- **Surface** (`water_ocean.glsl`, under `WATER_MESH` in `water.frag`): the layers'
  slopes add before one normalisation, each with its own weight (`*_TILT`): the swell, the
  simulated waves at 2.2 times the swell's weight, two copies of a 64-frame 12 s loop of wind
  ripples on 47.6 m and 33.1 m tiles, 18° and 30° either side of the swell's heading (from 0.3 to 0.5 m a pixel they go over to one copy with stochastic
  tiling: the 48 m tile showed as a weave from afar), fine ripples and the churned water's facets from the static map
  with stochastic tiling, growing and easing as the churn ages; churned water lightens where
  its facets face the sun while it is young (its bubbles rise out within seconds). The composition is the prototype's: the sky's luminance through a
  dark teal (`ENV_COLOR`) weighted by a ramp with the view angle (0.2 overhead, 2 along the
  water) and by the shadow, plus the planar reflection at 0.3 of that ramp (at most 0.3), added over the refraction.
- **The units' shadow on the surface** (the sheen, the sun's glints, the foam's sunlight):
  from the sun mask (`sun_mask.rs`), which holds the shadow of what the depth prepass drew.
  The surface is not in that depth, so `water.frag` (`unitSunMaskAt`) follows the sun's ray
  from the surface point down to the bed (the water's depth there, once more with the ground's
  height at the point found) and reads the mask at that point's pixel: what shades the surface
  shades the bed there. The mask marks the pixels whose shadow is not the surface's (`SUN_MASK_SPARES`,
  since 2026-12-31), and the surface is lit there: those shaded only by what is under water, which
  shades the bed and not the surface (the mask's lookup compares the casters it finds with the
  surface's depth up the ray), and those where a unit stands in front of the bed. Two places differ
  from the shadow map's own lookup, which the surface made before: a shadow on the surface has a hole
  where a unit hides the bed point, and where the ray reaches the bed off the screen the surface is lit
  (the shadow fades out over the screen's last 16 pixels; that is deep water on the screen's side away
  from the sun, 1.1 m a metre of depth under the default sun).
  Measured on 2026-12-29 (RTX 3060 Ti, offscreen at 3072x1208 with 4x MSAA, the shelf map's
  battle of `--units 400` at ticks 630 to 690, each run's median of 120 frames, four runs of each
  in turn): the `water` pass takes 2.64 ms (2.58 to 2.71) against 3.64 ms (3.61 to 3.66) with the
  shadow map's lookup, and no other pass moves by more than 0.05 ms. With no units, where neither
  shader reads a shadow, it takes 1.37 and 1.38 ms against 1.55 and 1.66 ms (two runs of each).
- **Foam**: crests at the swell's periods breaking on the shore, each a contour of the shore
  field's travel time, so they run straight in whatever the swell's heading
  (the default graph's waves tier now bakes and samples `water.shore`); the simulated waves
  breaking in the shallows; an impact's whitewater, breaking into lace as it thins.
- **Explosions on the water**: a shell or bomb that lands in the water (X, `--explode`) throws up spray (the
  piece `water_burst` of `effects.json`), with the blast's crater, rings and churned water on the surface; no
  fireball and no scorch. A unit that dies on the water keeps its fireball, inside the spray.
- **Detail textures** (`water/detail.rs`): the static map (512²), the ripple loop (256² × 64)
  and the foam (512²), generated on the CPU once per process as the prototype does, mipped by
  `upload::image_mipped` (averaged: the shaders expect coarser normal mips to be flatter).
- **Riding hulls**: the shadow casters ride the waves as the draw does (`RIDE_WAVES`
  variants; the units and shadows passes sample `water.waves`), and the culls widen a floating
  row's sphere by `WAVE_BOUND`. The riding pipelines exist only when some unit class floats
  (`units.class.N`'s fourth word): without one, every vertex of the camera's and the casters'
  draws paid a heightmap read and the class test for nothing (`battle-mech` at the full tier:
  `units` 4.98 → 3.97 ms, `shadows` 4.75 → 3.55 ms). The mirrored draw does not ride: its
  `MIRROR,RIDE_WAVES` variants are compiled but no pipeline uses them.

Where an RTS map differs from the prototype's island, the port departs from it:

- A wake is a length, not a time: it reaches 22 of its unit's radii behind it, whatever the speed.
- The shore field is a signed distance smoothed over about 30 m near the waterline, which
  steps along the 8 m cells; a broad noise shifts the crests' timing along the coast, and each
  crest breaks in stretches of its own. The breakers thin out between about 40 and 95 m from
  land. Bands too fine for the pixels tend to their mean brightness, so the surf has no
  cutoff with the camera's distance.
- The coast's beaches are nearly flat at 8 m cells: the breakers also run through the last
  10 s of the crests' run in (about 20 m) wherever the water is under 4 m, and the swell's
  run-up ends 0.15 m above the rest level (the prototype's metre flooded tens of metres of
  sand in tongues). The crest bands are wider and the shore foam stronger than the
  prototype's, so they read from an RTS camera.
- The whitewater of blasts and wakes (`whitewater` in `water_ocean.glsl`) is a cloud of bubbles in the water's own colour,
  lightened, and froth on it in drifts that shrink as it thins; three scales of noise tear the edges of both. It was a
  12% white film under lace whose fine scales are lost from playing height, and read as grey discs with white blots.
  Fresh churn takes most of the glints on it, which ringed the cloud with sparks. What it costs is not measured. The lights near it light it no more than
  three quarters of full daylight do (`FOAM_LIT` in `water.frag`), or a fight's blasts burn it out to white plates.
- Troughs of wakes and rings, and a blast's hollow, flatten out at 0.6 of the depth, so that shallow water never lays its bed bare.
- The patch's texel grows with the camera distance (0.29 to 1.6 m): a particle keeps at least
  1.5 texels and its volume, so wakes widen rather than vanish from afar.
- The caustics fade out between 12 and 5 pixels a thread: from RTS heights the threads land
  a few pixels apart, where the two drifting copies read as a regular weave. The caustic web is jittered
  cells with warped edges (it was crossed integer sines, a visible lattice from any height),
  and the underwater pass takes the two copies' mean, as the prototype does.
- The coast's shelf is 0.8-4 m deep and 700 m wide, where the prototype's clear water hides
  nothing: the coast look absorbs about three times as fast (0.42, 0.15, 0.13 per metre) with
  a greener, brighter in-scatter. The sea floor is the map's own material with its fine
  detail and normals damped (the beach sand's 3.6 m ripple normals had striped the whole
  shelf). The water's colour goes on once: in the underwater pass, or in `terrain.frag` in the
  tiers without one and with the surface off. The depth that sets it comes from the
  heightfield, not the mesh, which coarsens with distance; only hulls use the depth buffer's.
- The light the water scatters toward the eye is fogged with the scene under it; it was
  added after the fog, so from afar the sea stayed saturated while the land greyed.
- The terrain refines where it crosses the water level, in every tier. Its LOD discounts a
  height error seen from above (the error projects to the screen with the sine of the view
  angle, floored at 0.15), but at the waterline the same error moves the shoreline sideways:
  the coast's river, 2.8-4.2 m deep between banks half a metre to several metres high,
  showed its bed as triangles of sand above the water and the water over its banks, and
  from the whole map it read as a dry road. Nodes whose height range comes within 1 m of
  the water level take their error undiscounted and doubled (`cbt_update.comp`). From afar
  a channel narrower than the sub-mesh's spacing still fell between its vertices, so where
  such a node is off by more than 0.25 m, half its spacing also counts as shoreline error.
  On the coast (768 cells) the terrain goes from 105 to 1,506 leaves seen from 2.6 km (41
  to 1,153 drawn), from 24 to 961 from 7 km, and from 280 to 1,577 from 700 m; not timed
  yet.

Every map without its own `water` object (the coast fixture, the crossing maps, generated
maps) takes the prototype's sea in the client (`ae_map::WaterLook::prototype`: the absorption
and in-scatter above, the prototype's swell and caustic tile); a package's object wins, and
the fields it leaves out keep the M7 defaults. The look the M7 constants reproduce made the
full tier's water milky, and its 48 m swell (2.2 times shorter and steeper than the
prototype's) crossed the three trains into a lattice from RTS heights. The M7 tier does not
read the look. The full tier composes its normal as the prototype's `nDisp` (the waves at
half and the churn over an up of 0.5, plus the detail octaves before normalising), and each
swell train fades out of the shading as its crests close to within 20 to 8 pixels
(`swellShadeGrad`, `water_ocean.glsl`), its slope counted as roughness. From 0.3 to 1 m a pixel
the shading also goes over to bent crests in travelling groups, since straight trains showed as
ruled stripes in the sun's path. The patch's height, which floating units ride, keeps the whole
swell. Crossing's coast now runs a shipping lane: one hull in ten, a third of them
submarines, gather off the shelf at the southern end and sail north along the coast about a
kilometre off the beach (`ae_nav::scenario::coast_plan_with`; the coast plan's digest is
re-pinned).

| Live capture | Command |
| --- | --- |
| [shipping lane](water/engine-d4-lane.png) | `--map coast --map-cells 768 --units 120 --ticks 60 --capture-frames 30 --capture-seconds 6 --camera 3500,5300,380,0.35,0.85` |
| [shore](water/engine-d4-shore.png) | `--map coast --map-cells 768 --units 0 --capture-frames 30 --capture-seconds 2 --camera 2500,3400,700,-1.57,1.0` |
| [blasts, 1.2 s in](water/engine-d4-blast.png) | `--map coast --map-cells 768 --units 0 --capture-frames 10 --capture-seconds 1.2 --explode 3 --camera 4300,2400,160,0.35,0.85` |

The GPU costs of the new passes (the blur's larger kernel, up to 65,536 particles drawn
twice, the surface's extra texture reads) are in "Benchmarks (M16.10, M16.21)" below.

### Wakes, silt and blasts

- **Who lays a wake.** Every unit under way in the water that the observer sees: hulls on the surface and units
  that walk the bed. The height of a wader's waves follows its size, its speed and how much of it is in the water;
  deeper than two of its radii, which is about its height, they soon fade to nothing. Slower than 0.6 m/s it lays none.
  A hull's waves are lower for its size, below its deck, and start at its bow; so does the foam along its sides, and the churned lane starts at its stern.
  They go by the way the hull points and its speed that way, not by where it slides in a turn, and a hull that turns on the spot lays none
  (`parted`). Their crests carry no foam: each is as long as a house and lay beside the ship as a pale line.
- **The wake** is one ribbon a unit, in stretches of at most two radii, each a quad between two places that the unit
  passed; turns end a stretch early. When the sim runs faster than the frames come (speed 8), a stretch goes on
  over the ticks no frame saw, up to 2 s of them. `water_kelvin.glsl` evaluates the wave pattern in the unit's own frame: the
  Kelvin wedge (19.5° a side) with its crossing arms and the transverse waves, and foam on the crests near the
  unit. The waves are 3.6 radii long at any speed (a real wake's grow with the speed squared), so that a unit's
  wake always looks its size.
- **Silt.** The same ribbon carries what a wader stirs up, in the churn image's fourth channel, for 11 s;
  a blast's stays 18 s. The underwater pass draws it as brown water between the surface and
  the bed (`water_underwater.frag`): it hides the bed and the caustics, and takes the sun and the units' shadows. Its
  own noise breaks it into clouds. A cloud spreads as it fades: a unit of 2 m radius has 3 m of it to either side after
  a second, hiding three quarters of the bed, and 6 m, hiding next to nothing, at its end. Where clouds overlap the
  thickest counts (`Blend::AdditiveMaxAlpha`), so a crowd's mud clears as one unit's does. The waves' patch has it only about the camera's target, so `water silt` draws
  the churn again over a far patch (`water.far`, 2.4 km a side in texels of 2.3 m, ahead of the target the more the
  camera is tilted), and the underwater pass goes over to that past the first. Units that only the far patch reaches
  lay stretches four times as long. Wakes' waves and whitewater still end with the waves' patch.
- **A blast's spray** (`water_burst`): a column, a skirt and a foot of round soft puffs, with drops and mist. No
  puff has a picture or a way it is turned. What is seen in them is one pattern that belongs to the whole burst
  (`flames_thrown`, `thrownIn` in `particles_common.glsl`): noise over the velocity at which each bit of water was
  thrown. All of it left one place at once, so that a place in the air has one such velocity (`packThrown`), the
  pattern runs on from puff to puff, and it flies, spreads and falls with the water. It is threads that run out
  from the blast, get farther one way than another, and break into finer ones as they age. The light is of the
  burst's shape, not the puffs'.
- **Its puffs in the pool.** From afar a third of them stand for all (`standsFor`), and only those start; a splash out
  of view does not start (`Seen::share`, `Seen::worth`).
- **By weapon.** On open water the torpedo and the rockets have effects of their own (`heavy_splash`,
  `amphibian_splash`): the burst with a flash in the weapon's colour, which lights the spray and the water. A hit on a
  unit in the water keeps the weapon's fire and has the spray too, but not its smoke.
- **Under the water** (`deep_blast`): a glow, gas and mud at the depth it went off, and at the surface the spray and
  waves, by e^(−depth / 6 m). One over the water splashes by e^(−height / 4 m). Fire and smoke belong to land and
  the surface; a flame whose foot is under the water is not drawn, and what burns there steams.

## Final coast captures (M16.21)

| View | Prototype | Engine M7 | Engine full |
| --- | --- | --- | --- |
| Overview | [overview](water/prototype-overview.png) | [overview](water/engine-overview.png) | [overview](water/engine-final-overview.png) |
| Fleet | [fleet](water/prototype-fleet.png) | [fleet](water/engine-fleet.png) | [fleet](water/engine-final-fleet.png) |
| Close | [close](water/prototype-close.png) | [close](water/engine-close.png) | [close](water/engine-final-close.png) |
| Basin, looking across from depth |  | [below](water/engine-below.png) | [below](water/engine-final-below.png) |
| Looking up from 3 m below |  |  | [Snell's window](water/engine-final-window.png) |

The first four engine comparisons reuse the M16.3 cameras, map settings and frame count. The
overview, fleet and close frames were captured again after delivery 4; the coast's ships now
sail the lane, so the fleet and close cameras show open water.
The last uses the `water-under` camera above, with 30 ticks and eight frames.

The engine's pass costs, the reflection scale comparison, and the water mesh's triangle
counts and error measure are in the next section, over the four coast benchmark scenes
(`water-overview`, `water-fleet`, `water-close`, `water-under`). The current settings use a
half-resolution reflection and an adaptive CBT surface; the budget is signed off there.

## Benchmarks (M16.10, M16.21)

The four coast scenes are `water-overview`, `water-fleet`, `water-close` and
`water-under` (`ae-client --bench list`): the coast map at 768 cells, 1,000 units
at tick 300, the fixed cameras above, and `full` water unless the run overrides
the tier. `--bench-water-quality off|m7|reflect|refract|full` selects a tier and
`--bench-reflection half|full` the reflection targets' divisor. The method:
release, offscreen at 1280x720 with the SDR readback, 60 warm-up frames plus at
least one second for the GPU clocks, then 300 measured frames, one process per
scene. The machine was idle and committed to the run: RTX 3060 Ti, driver
620.73.04, `AE_BENCH_MACHINE=rtx3060ti`. Two complete `full` runs
(`m16-full`, `m16-full-2`) agree within `bench-diff`'s default 10% time
tolerance on all 192 metrics. They are close, not identical: `gpu_total` differs
by at most 0.3% (fleet 1,161.9 against 1,158.8 µs), any GPU pass over 20 µs by
at most 1.9%, and the CPU frame by up to 5%. The numbers below are one run, not
a best pick.

```sh
AE_BENCH_MACHINE=rtx3060ti ./target/release/ae-client \
  --bench water-overview,water-fleet,water-close,water-under --bench-water-quality full
AE_BENCH_MACHINE=rtx3060ti ./target/release/ae-client \
  --bench water-overview,water-fleet,water-close,water-under --bench-reflection full
```

### The tiers' totals

Median GPU time per frame, in µs, with the change against `m7`:

| Scene | `m7` | `reflect` | `refract` | `full` |
| --- | ---: | ---: | ---: | ---: |
| water-overview | 740.6 | 831.8 (+12%) | 813.8 (+10%) | 1,272.5 (+72%) |
| water-fleet | 678.2 | 707.4 (+4%) | 760.1 (+12%) | 1,162.0 (+71%) |
| water-close | 614.8 | 663.7 (+8%) | 694.4 (+13%) | 1,133.5 (+84%) |
| water-under | 283.3 | 313.2 (+11%) | 302.9 (+7%) | 907.8 (+221%) |

`reflect`'s extra over `m7` is the mirrored terrain and units; `refract` replaces
the surface with the refracting one and adds the underwater pass and the richer
seabed, without the reflection passes, so it is not always above `reflect`.
`full` adds both, the wave simulation, the displaced CBT surface, the volume and
the underwater view.

### `full` per pass

Median µs per frame. "Water stack" is the blur, LOD, surface, underwater,
volume, emit/splat/churn and the reflection passes together; the rest of the
frame is the terrain, units, lights, exposure, bloom, tonemap and the readback
copy (left out of `gpu_total`).

| Pass | overview | fleet | close | under |
| --- | ---: | ---: | ---: | ---: |
| water splat + churn (and the `water emit` of then) | 5.3 | 5.2 | 5.2 | 5.3 |
| water blur | 96.3 | 98.3 | 106.5 | 214.0 |
| water lod (CBT) | 137.9 | 137.3 | 137.7 | 135.4 |
| water surface (`water`) | 169.0 | 205.8 | 190.5 | 179.2 |
| water underwater | 56.3 | 60.4 | 52.2 | 17.4 |
| water volume | 20.5 | 21.5 | 20.5 | 47.1 |
| reflection (cull + terrain + units) | 100.2 | 34.8 | 58.3 | 33.4 |
| **water stack** | **585.3** | **563.3** | **570.9** | **631.8** |
| terrain lod | 186.5 | 182.1 | 186.4 | 182.4 |
| terrain | 385.0 | 304.1 | 275.5 | 8.2 |
| units | 8.2 | 1.0 | 1.0 | 2.1 |
| exposure meter | 33.8 | 43.0 | 32.8 | 17.4 |
| tonemap | 15.4 | 15.4 | 15.4 | 14.3 |
| CPU frame (render thread) | 228.5 | 231.3 | 235.2 | 223.5 |
| **`gpu_total`** | **1,272.5** | **1,162.0** | **1,133.5** | **907.8** |

The water stack is 0.56–0.63 ms of a 0.91–1.27 ms frame. The surface and the
CBT are the two largest parts; the prototype's own blur (0.36 ms at 2048² over
600 m) is 96–106 µs here above water and 214 µs below it, at 1024² and the
patch's 300–1,600 m footprint. The underwater camera is the cheapest frame
overall even with the most water work: no terrain or units fill the view.

### Reflection resolution

`full` reflects into half-resolution colour and depth, with 8 samples a pixel
where the device has them, else 4 (`water.reflection_samples`: 2, 4 or 8; the
camera's MSAA does not reach the mirror). The figures below were taken with
one sample. What the samples cost has not been measured; by their formats the two
images take about 89 MB at 3072×1208, and took 11 MB. A full-resolution
comparison (`--bench-reflection full`) measures the alternative:

| Scene | total half → full | terrain reflect | frame change |
| --- | ---: | ---: | ---: |
| water-overview | 1,271.3 → 1,353.5 µs | 67.6 → 143.4 µs (+112%) | +82.2 µs (+6.5%) |
| water-fleet | 1,161.9 → 1,160.7 | 9.2 → 11.3 | within the run's spread |
| water-close | 1,130.7 → 1,157.8 | 30.7 → 53.2 (+73%) | +27.1 µs (+2.4%) |
| water-under | 910.7 → 915.2 | 9.2 → 11.3 | within the run's spread |

A capture of the overview camera with both settings differs on 3,779 of
2,764,800 channels (0.14%), by a mean of 0.002 codes and at most 26; the close
camera differs on 3,599 (0.13%), mean 0.004, at most 18. Half resolution stays:
the full target costs up to 6.5% of the frame for a change that is invisible at
these distances.

### The mirror from afar

`mirror mips` averages the mirrored scene's samples into an image with eight levels, each the mean of 2x2 texels of the one
before (`mirror_mips.comp`), and the surface samples that one with the level its look-up's spread asks for. The waves move
the look-up by tens of texels, and from afar the ripples are finer than a pixel: with one level each pixel took a
texel of its own from somewhere in the mirrored hull, and a yard or a ship seen from 800 m stood in coloured specks that changed with
every frame of a zoom (a full-size mirror had as many). Neighbours that read far apart now each get the mean of
what lies between.

**The waves move the image by metres, not by a share of the screen** (`mirrored` in `water_reflect.glsl`). The reflected
ray of the waves a pixel resolves goes up to `MIRROR_HEIGHT` (10 m: hulls, decks and the yards' lamps are 2 to 20 m
up), and what it meets there is looked up at its own place in the mirror. Waves finer than the pixel do not move it: their
slope, known from the levels of the detail texture and the trains that were faded out, sets the level read. Until
2027-01-01 the look-up moved by three fixed shares of the screen, up to about 90 pixels, which is some 50 m of water
from 882 m: a lamp was scattered there as specks that changed with every frame.

Measured at the shipyard, the camera zooming from 882 to 1,100 m in 30 frames and back, 3072×1208, MSAA 4: how much the light of everything
mirrored near the yard changes from one frame to the next.

| | mean | worst |
| --- | ---: | ---: |
| one sample, fixed shares | 7.1% | 18.7% |
| 8 samples, by metres (now) | 3.0% | 7.9% |
| the camera at rest (one sample, fixed shares) | 1.1% | 3.9% |

Close up the image is broken into finer pieces than it was. A ship's wake in front of a mirror image has not been looked at.
`coast_planar_reflection_is_clipped_and_observer_safe` looks at the image the surface samples.

### Which units the reflection draws

The default graphs fill the reflection's unit lists in the main cull
(`units.cull`, which also writes `units.visible_reflect` and
`units.indirect_reflect` after `units.reset_reflect`). One dispatch loads
each unit once and tests the camera, the shadow cascades and the
mirror. A module may instead declare the separate `units.cull_reflect`,
which runs the `MIRROR` variants, but it may not declare both. Either way
the mirror test is `units_mirror_cull.glsl`. It keeps an observer-eligible
unit only when its reflection can land on a water pixel:

- its bounding sphere reaches above the water level, since the mirror draws
  clip there;
- its mirrored screen box, widened by the water's largest sample shift, covers
  a screen tile where water may show. `units_mirror_water.comp` marks the tiles
  at the start of `units.cull`, while the water is drawn: a fixed 128 × 72 grid
  over the camera's screen (about 10 px a tile at 720p). A tile is wet when the
  rays through its corners meet the map, through the wave slab (level ±
  `WAVE_BOUND`), over ground that is below the slab's top somewhere; the
  terrain's min pyramid answers that with at most 6 × 6 blocks. A summed-area
  table of the tiles answers each unit with four reads. The buffer is
  `units.water_tiles`, and the handle rides in push words 2;
- and its whole widened box passes the same slab test. Both tests are
  conservative, so their conjunction is. The tiles reject most units at once;
  the box trims the tiles' rounding (a unit's box reaches up to a tile past its
  edge). `units.mirror_tiles=0` turns the tiles off.

Before the tiles (until 2026-12-05), each unit ran the slab test on its whole
widened box. From afar that box spans kilometres of map: its rays' hits were
boxed to a world rectangle and rounded out to pyramid blocks up to 1 km wide,
which reached water that no pixel near the unit shows. In `battle-mech`
(20,002 mechs on dry ground, the river 1.5–3 km away) `units reflect` cost
2.25 ms from 9,600 m; with the tiles it costs 0.01 ms.

The shift bound is `REFLECT_SHIFT` (`water_reflect.glsl`, 0.08 UV per axis).
`mirrored` clamps the waves' offset to it, so the cull
stays conservative. The test keeps the unit when the eye is inside the slab,
a box corner is behind the eye, or a widened corner looks at or above the
horizon. A low camera therefore keeps the units near the top of the screen.
Occlusion is not tested.

Offscreen captures (1280×720, release, single frames; not benchmarks):

- The fox camera of the M16 regression report
  (`--game scripted --units 10000 --model …/Fox.glb --camera 2900,17900,600,0.4,0.7`)
  shows no water. `units reflect` falls from 1.75 ms to 0.003 ms, and the image
  is bit-identical.
- Three coast views with 2,000 Foxes across beach and shallows are bit-identical
  to the tree without the cull.
- The clamp changes one pixel by one code in two of four coast views.

The tiles were checked the same way (2026-12-05, against `1e8fabe`): `--battle`
from 9,600 m, the water-crossing match from its default camera, from 3 km, from
the fleet camera and from 600 m, and a coast view with `--observer all`. All are
bit-identical, except that the default camera's image differs by one pixel by one
code between two runs of the same build. Where mechs stand at the river crossing,
`units reflect` stays near 3 ms (2.9–3.3 ms against 3.2–3.7 before): those
units are within the shift of visible water. The tiles add about 20 µs to
`units cull`.

The GPU test `mirror_tiles_keep_the_reflections_the_water_shows` (`ae_render
--test skirmish`) renders an 8 km map with sea along one edge, 20 units on the
shore and 400 about 3.5 km inland, with the tiles and with
`units.mirror_tiles=0`. The reflection target must be identical, the shore's
units must stay, and the tiles must never keep more units. From 20 km the
tiles keep the 20 and the box alone keeps all 420.

### The surface mesh

The water CBT's drawn triangles in the last measured frame, and its cost. The
split target is a 1 px screen-space error; each leaf draws a 16-triangle
submesh.

| Scene | triangles | leaves | water lod | water surface |
| --- | ---: | ---: | ---: | ---: |
| water-overview | 21,440 | 1,340 | 137.9 µs | 169.0 µs |
| water-fleet | 6,048 | 378 | 137.3 µs | 205.8 µs |
| water-close | 3,824 | 239 | 137.7 µs | 190.5 µs |
| water-under | 96 | 6 | 135.4 µs | 179.2 µs |

As an error measure, the same frames were rendered with the split threshold at
0.25 px (4× finer; 73,920 triangles, 4,620 leaves in the overview). At the
overview camera 1.23% of channels changed (mean 0.019 codes, at most 29, p99 1);
at the close camera 0.67% changed (mean 0.009, at most 9, p99 0). The finer mesh
costs 212.0 µs in the surface pass against 169.0 (+25% on the pass) and
1,306 µs in total against 1,272 (+2.7% on the frame). The comparison is against
a finer adaptive mesh, not a ground-truth surface, so it bounds the error rather
than proving a pixel figure; the 1 px split target remains the design bound.

The surface pass is bound by its per-pixel shading, not by its triangles. The
`m7` surface is one map-sized quad of two triangles, so its pass time measures
how much water each camera covers at a fixed, light per-pixel cost. The `full`
surface follows it scene for scene (median µs per frame, from the `m16-m7` and
`m16-full` records):

| Scene | `m7` surface (2 triangles) | `full` surface | `full` triangles | `full` / `m7` |
| --- | ---: | ---: | ---: | ---: |
| water-overview | 69.6 | 169.0 | 21,440 | 2.43 |
| water-fleet | 94.2 | 205.8 | 6,048 | 2.18 |
| water-close | 70.7 | 190.5 | 3,824 | 2.69 |
| water-under | 9.2 | 179.2 | 96 | — |

- Fleet costs the most because its camera sees the most water: its `m7` quad
  already costs 35% more than overview's.
- The 0.25 px run bounds the triangle cost: 52,480 more triangles for +43 µs,
  at most 0.82 ns each. That bound includes the extra shading of small
  triangles' partly covered 2×2 quads, so the real geometry cost is lower. It
  puts triangles at no more than 18 µs of overview's 169 µs and 5 µs of fleet's
  206 µs.
- Without the triangles, overview and fleet shade at the same cost per pixel,
  about 2.15× `m7` (151 / 69.6 and 201 / 94.2). Close shades at 2.65× `m7`,
  which is not explained yet (PLAN.md TODO).
- Under the surface the `m7` shader discards every pixel (9.2 µs), while the
  `full` underside covers the whole screen.

Blending and output writes are a small part of this: two 1280x720 targets and
no depth write. The cost is the fragment shader. Before any churn, `water.frag`
with `water_ocean.glsl` reads about 20 textures per pixel: two wave-patch
reads, four animated-normal reads, three fine-ripple reads, the churn, two foam
and shore reads, the shadows and clustered lights, the planar reflection and
two refraction reads. Churned water adds up to 18 more reads for its aged churn
octaves. The underside block that the `full` variants run on every pixel costs
one matrix multiply, one wave-patch read and an `fwidth` with the camera above
the water.

### The waterline refinement

M16 delivery 5 makes the terrain LOD refine where a node crosses the water
level. Against the pre-M16 tree (`8c5cbb9`), on the same M7-water scenes, with
the same 300-frame records (`leaves` and `drawn` are sums over the frames;
divide by 300 for per frame):

| Scene | leaves | drawn | terrain draw |
| --- | ---: | ---: | ---: |
| overview | 266,700 → 1,207,200 (4.53×) | 126,900 → 545,400 | 308.2 → 352.3 µs (+14.3%) |
| orbit | 1,021,999 → 2,076,211 (2.03×) | 785,768 → 1,393,674 | 440.3 → 484.4 µs (+10.0%) |
| army | 82,500 → 293,700 (3.56×) | 13,800 → 13,800 | 267.3 → 270.3 µs (+1.1%) |
| close | 94,500 → 309,300 (3.27×) | 12,600 → 12,600 | 240.4 → 241.9 µs (+0.6%) |
| battle | 95,700 → 306,900 (3.21×) | 15,000 → 15,000 | 448.5 → 457.7 µs (+2.1%) |
| lights-low | 154,200 → 434,700 (2.82×) | 63,900 → 150,000 | within the spread |
| scorched | 90,000 → 316,800 (3.52×) | 5,100 → 5,100 | 1,803.3 → 1,829.9 µs (+1.5%) |

The extra leaves cost 10–14% of the terrain draw at the two cameras where the
waterline is most of the view and 0.3–2.5% elsewhere. `bench-diff` of the
pre-M16 tree against this one reports 867 metrics, 520 unchanged and 21
regressed: all 21 are these `leaves`/`drawn` counters and the overview and orbit
terrain draws. `gpu_total` is not among them, but that only means it rose by
less than the 10% time tolerance: +44 µs of terrain draw is about 6% of the
overview's frame. The 8c5cbb9 records were not kept, so the size of the
`gpu_total` change cannot be read back. Against the last committed baseline
before M16 (335e770, which also predates the M15 and decal work), overview's
`gpu_total` is 650.7 → 719.2 µs (+10.5%) and orbit's 810.5 → 874.3 µs (+7.9%).
The extra leaves are the price of the shoreline fix; how much of the frame
total they account for is open (PLAN.md TODO).
The CPU benches against the committed baseline report 707 metrics, 0 regressed.

### Budget

At 1280x720 on the reference GPU, the four coast scenes at `full` cost
0.91–1.27 ms of GPU time, of which the water stack is 0.56–0.63 ms, and the
render thread's CPU frame is 0.22–0.24 ms. That is the budget signed off here:
the water stays on by default on wet maps, with `--water-quality m7|reflect|
refract|off` as the fallback ladder and `--water-reflection half` (the default)
kept over full resolution. A device that lacks a rich pass's format or usage
still falls back to `m7`. Nothing in the sim digest changes: all water animation
is view-side.

## Reproducing the captures

Engine (from the repository root; the client writes PPM):

```sh
cargo run --bin ae-tool -- map-export coast 1024 target/coast-1024
cargo run -q --bin ae-client -- --package target/coast-1024 --units 600 --ticks 30 \
  --water-quality full --capture /tmp/overview.ppm --capture-frames 8 --camera 4300,4000,5200,0.35,0.70
```

A plain capture renders one frozen stream, so it shows no wakes and only the first frames
of a ring. `--capture-seconds S` keeps the sim running for S seconds of game time after the
settling frames (two frames per tick, the water clock pinned to the ticks). The coast's
three ships start near (4892, 2413):

```sh
cargo run --release --bin ae-client -- --package target/coast --units 120 --ticks 150 \
  --capture-frames 30 --capture-seconds 1.5 --camera 4892,2413,200,0.35,0.95 --capture /tmp/ships.ppm
```

The prototype (a checkout with the temporary `--camera` option described above):

```sh
./build/redalert-graphics --headless --width 1280 --height 720 --frames 180 --time 9 \
  --camera 110 35 110 -2.264 -0.242 --out /tmp/close.png
```

The checked-in images are those captures resized to 800x450 with optimized PNG encoding.
The gate that pins the engine's shader binaries is `crates/ae_render/tests/spirv.rs`, with
their hashes in `tests/data/m16_spirv.txt`. It pins the compiler's
identity with the binaries: on the pinned toolchain a hash difference is shader drift and
fails, on a different supported compiler it is advisory (with the files printed), and
`AE_STRICT_SPIRV=1` requires the pinned toolchain.
