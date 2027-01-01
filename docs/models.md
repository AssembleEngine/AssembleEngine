# Models (M11)

> Since the move to game-side rendering ([GAME_RENDERING.md](GAME_RENDERING.md)), the passes,
> pipelines and shaders this page describes are Skirmish's render module (`client/skirmish`); the
> engine keeps the loaders, the CPU textures and the map's CPU work. Names of engine code from
> before the move (`TerrainApp`, library passes, `assets/effects.json`) refer to that history.

One model format for everything the engine draws besides terrain, water and particles: a skinned
model. glTF 2.0 is converted offline; the runtime reads only the engine format.

```text
ae-tool model convert IN.gltf|IN.glb OUT.aemodel   # prints warnings, size, convert time
ae-tool model convert --stance Idle IN.glb OUT.aemodel   # the footprint from clip Idle's first frame (a T-pose rig)
ae-tool model convert --footprint 1.26 IN.glb OUT.aemodel   # the footprint given: a unit of radius r draws the model r / 1.26 times its size
ae-tool model convert --scan 3000 IN.gltf OUT.aemodel   # a scan (ae_gltf::scan): 3,000 triangles at the full level, its normals baked into the normal map: the props (tools/props)
ae-tool model convert --levels IN.gltf OUT.aemodel   # the file brings its levels of detail (ae_gltf::levels): the plants (tools/props/plants.py)
ae-tool model info FILE.aemodel                    # parts, textures, clips, load time
```

- `crates/ae_model`: the format (read, write, validate), KTX2 textures (`ktx`), poses and clips
  (`pose`). Light dependencies only (serde_json, glam, `ktx2`, pure-Rust zstd decoding).
- `crates/ae_gltf`: the converter, used by `ae-tool`. It pulls the image decoders, MikkTSpace, the
  Basis Universal transcoder (C++) and meshoptimizer (C++, the `meshopt` crate), so the client and
  renderer never build them.
- `crates/ae_wreck`: a model's wreck or corpse made from the model (`ae-tool model wreck`,
  [wrecks.md](wrecks.md)).

## The format

Little-endian: magic `AEMODEL\0`, version (u32, now 7: each level of detail has vertices of its own), header length (u32), a JSON header padded
to 16 bytes, then a blob. The header's byte ranges point into the blob, 16-byte aligned. A model
of another version is refused ("convert it again").

- **Bones**: the glTF nodes of the scene, parents before children, under one synthetic root
  (bone 0, `__gltf_root`). That root turns glTF's axes (+Y up, front +Z, +X left) into the engine's
  (+X forward, +Y up, +Z right) with a quarter turn about +Y. Each bone has its rest transform as a
  full matrix (non-uniform scale kept) and as TRS for clips to override.
- **Joints**: the skinning palette, each a bone and an inverse bind matrix. A skinned mesh's vertices
  reference its skin's joints. A mesh hanging on a node (a piece) gets one joint, that node's bone
  with the identity, and every vertex on it at weight 1. So pieces and skins share one vertex
  layout and one draw path; moving a bone moves either kind. Joints are shared where bone and
  matrix agree.
- **Vertices** (80 bytes): position, normal, tangent (xyz + bitangent sign), UV0, UV1, colour
  (RGBA unorm16, linear), four joints (u16), four weights (unorm16, summing to 65535).
- **Primitives**: triangle lists, one material each, in one shared vertex and index buffer. Each
  has a layout (decision 2026-11-16, after RecoilEngine's GL4 model path): **rigid** (every
  vertex on one joint at weight 1) or **skinned** (four joints and weights). The converter gives
  each primitive the cheapest layout its vertices allow and merges the primitives of one material
  and layout (`Model::merge_primitives`): a piece model draws once per material, its per-vertex
  joint picking the piece. In memory and in the file every vertex is the 80-byte f32 one.
- **On the GPU** (`ae_model::gpu`, 2026-12-05) each primitive at each level is a block of streams,
  one per attribute, not interleaved, so a pass reads only what it uses (the shadow casters read
  the positions and the skin):

  | stream | bytes a vertex |
  |---|---|
  | position: x, y, z as f16, and the tangent's second octahedral code (10 bits) | 8 |
  | frame: the normal's two octahedral codes, the tangent's first, the bitangent's sign (`gpu::encode_frame`) | 4 |
  | uv0, uv1: unorm16 x, y over the primitive's range (in its draw record) | 4 each |
  | colour: linear RGBA8 | 4 |
  | joints: skinned four u16; rigid one u16 | 8; 2 |
  | weights: four unorm8 summing to 255 (skinned only) | 4 |

  Every stream starts on 16 bytes (`gpu::ALIGN_WORDS`; a block ends on them too), so the shader
  reads the 8-byte streams (positions, skinned joints) with one `uvec2` load a vertex,
  through a second view of the same buffer. A uv or colour stream whose vertices all hold one value
  is left out, its value in the draw record. A skinned vertex with every stream is 36 bytes (80 interleaved before), a rigid one 26
  (68). The game's models have no vertex colours and one uv set: the skinned ones (Mike, George,
  Stan, the Fox) take 28 bytes a vertex, Leela (rigid) 18. With every level, Mike's vertices are
  1.05 MB as f32 and were 0.42 MB packed with the earlier 8-byte frame (`ae-tool model info`; not
  re-measured since the frame became one word). `Streams::vertex` is
  the shader's decode on the CPU; `tests/content.rs` measures it on the game's models: positions
  within 1e-3 of the footprint (f16 keeps 11 bits; a mech's mesh reaches about 2.5 times its
  footprint radius in its T-pose), 3 to 8% of level 1's error, and within 1.2e-3 in the frames of
  every clip (8-bit weights); uvs within 0.016 texels. Normals were within 0.04° with the earlier
  f16 frame. The frame holds the normal and the tangent each on the octahedral map, 10 bits a
  coordinate (code 511 the coordinate 0, so 0 and the folds are exact; each rounding searched), 41
  bits with the sign: 31 in the frame word and 10 in the position word's high half, which the shadow
  casters' load reads and ignores. The tangent is stored as given: a model's tangents, averaged over
  the triangles round a vertex, need not be normal to its normals, and the fragment shader makes them
  so. Measured (2026-12-11): over every direction 0.153° for the normal and 0.141° for the tangent at
  worst; on the game's models normals 0.140° to 0.159°, tangents at most 0.130°. The tests bound both
  at 0.2°.
- **Materials**: glTF's metallic-roughness: base colour, metallic-roughness, normal (with scale),
  occlusion (with strength), emissive (`KHR_materials_emissive_strength` multiplied in); alpha
  opaque, mask (cutoff) or blend; double-sided. Each texture reference carries its UV set, its
  sampler and its `KHR_texture_transform` (kept per reference, not baked into UVs: two textures may
  share a UV set with different transforms).
- **Textures**: KTX2 files in a GPU format (decision 2026-11-16: "whatever format the glTF brings,
  preferably from the KTX2 suite"):
  - PNG / JPEG: encoded to BC7 (sRGB for base colour and emissive, UNORM otherwise) with a full
    mip chain, through Basis Universal's UASTC at its highest quality and the same transcode a
    Basis file takes; zstd level 19 on top. A quarter of RGBA8's GPU memory: Skirmish's five
    textured models (four 2048² atlases and the Fox's 1024²) went from 90.7 MB with their mips to
    22.7 MB. The encoder gives the same bytes on x86-64 and arm64 (the content tests compare them).
    A 2048² atlas takes about 20 s to convert.
  - KTX2 already in a GPU format (RGBA8, BC1–BC7): kept, its VkFormat switched to the sRGB or
    UNORM twin its use asks for.
  - Basis Universal KTX2 (`KHR_texture_basisu`, ETC1S or UASTC): transcoded to BC7, every level
    it has. The runtime needs no transcoder.
  - The same image used as colour and as data is stored twice (sRGB and UNORM).
- **Lights**: `KHR_lights_punctual` point and spot lights, each on the joint of the node that
  carries it (a joint with the identity inverse bind), so it follows the node's pose. A light
  shines along its node's local -Z (glTF's convention; node scale is ignored). `color` is the
  linear tint and `intensity` the luminous intensity in candela. A glTF `range` absent
  (infinite) is `range = 0`: no authored cutoff, so the renderer derives one from the
  intensity and the frame's exposure. The source radius is `range / 8`, or
  `DEFAULT_SOURCE_RADIUS` (0.25 m) without a range. The renderer appends one light per unit and
  model light to the frame's clustered light list (`docs/PLAN.md`, M12;
  [lighting.md](lighting.md)).
- **Stance** (optional; absent from files converted without it, so they are unchanged): the
  vertices' box in the first frame of a clip the model stands in (`--stance CLIP`), for a model
  whose rest pose is not a standing one. A T-posed rig's arms would otherwise set its footprint
  (`Model::footprint`: of the stance's box if there is one, else of the rest box), and with it the
  size it is drawn at for a unit's radius, the same for the renderer's fit and the sim's
  `bone_world`.
- **Clips**: glTF animations as data: per channel a bone, a path (translation, rotation, scale), the
  interpolation (step, linear, cubic spline) and the keys as they are. `pose::Pose::sample` plays
  them (slerp for linear rotations; held at the first and last key outside them).
  `pose::bake` samples a clip at 60 frames per second or a little more (so the last frame falls on
  its duration) into per-frame TRS of the bones it animates; `BakedClip::locals` plays that the
  way the renderer's pose pass does (two frames blended: lerp, nlerp; clips loop). Baking shifts a
  step-interpolated key by up to a frame. The sim does not drive bones yet (`PieceTransform`).

## The renderer (`ae_render::models`, the units)

`UnitsSetup::models[class]` gives a unit class a model; the others get the engine's placeholder
(`models::placeholder`): a flat-shaded tetrahedron nose forward, authored as glTF
(`assets/models/placeholder/dart.glb`, written by `tools/placeholder_dart.py`) and converted by
`ae_render`'s build script (footprint radius 1), so every unit is a model. Its one material is
named `ae.class_colour` (`models::CLASS_COLOUR`): the material table flags it (`params.w`) and the
shading multiplies its base colour by the unit's class colour (in the working space, before the
selection's lightening), by as much as the base colour's alpha says (factor × vertex colour ×
texture): 1 takes the class colour whole, 0 keeps the material's own. Any model's
material may take that name to show the unit's side. An opaque material's alpha has no other use in
glTF; a masked or blended one's is its cut-out, so its class colour cannot have a mask. The masked
texels should be a light grey, which the multiplication turns into the class colour with their
shading.

Skirmish's classes have their side's colour, the icons' (blue for the mechs, orange-red for the
monsters), whichever side looks (`SKIRMISH_LOOKS` in `bins/ae-client/src/sim.rs`). Every unit
and factory has a part in it, and keeps its own colours elsewhere:

- The mechs, by a mask in their base texture (`tools/team_mask.py`): George's and Stan's green
  paint, Mike's pale blue, Leela's orange and her broad white plates (not her white letters).
- The monsters, which have no textures, by a material of its own for the skin that the trunk, the
  upper arms and the upper legs move (`tools/team_parts.py`): 28% (Orc) to 39% (Frog) of the surface.
- The factories, by a mask their painter makes (`tools/blender/buildings.py`): the station's arch
  and the altar's pillars.

The wrecks of the mechs and the factories have their textures; their class is a dark grey (`BURNT` in
`bins/ae-client/src/lib.rs`), so that paint shows burnt, of no side.

GPU-driven and bindless, after RecoilEngine's GL4 model path (one global geometry buffer,
per-unit transform ranges, multi-draw) without its per-vertex quaternion interpolation:

- **Resources**: one geometry buffer (every model's vertices as streams per primitive and level,
  `ae_model::gpu`, read by vertex pulling, then every index); one material table; one partially bound array of
  1024 textures the materials index; an animation table (bones, joints, clips, baked frames); one
  palette buffer (`units.palette`); per frame slot a rows buffer (pose offsets and jobs) and a
  light-offset buffer. The visible list holds per model class a region for the camera and one
  per shadow cascade.
- **Lights** (`units_lights.comp`, M12): each model's `ModelLight`s are a table per class; when
  the stream's rows are written, the host also writes each row's offset in the frame's light
  list and the slot's total. The `lights.cluster` pass appends one light per unit and model
  light, between its copy and its bounds: the light's palette joint gives its world position
  and direction (the node's -Z), placed as the model is drawn (fitted, turned, at the unit's
  height and drawn size). Host lights come first, then model lights in row order; the list is
  capped at `MAX_LIGHTS` and the rest is counted as dropped. A graph that clusters the lights
  before `units.pose` is rejected: the append reads the palettes it writes.
- **Levels of detail** (`Model::lods`, generated by `ae_gltf::lod`; at most 7 past the full one,
  `ae_model::MAX_LEVELS`): per level and primitive, a vertex and an index range of its own (same
  material, layout and skin), and the level's measured error at the rest pose. The levels' triangle
  counts fall geometrically from the full mesh's to about 40, whatever the model. Each level
  triangle takes its UVs from one texture island of the full mesh (the island of the face nearest
  its centre), so none spans the atlas. Mirrored textures' folds (halves meeting at equal
  positions and UVs, their UV areas of opposite sign) are kept as seams the simplifier may not
  collapse across, unless that strays more than 1.25 times as far from the full mesh as
  collapsing across them. `ae-tool model convert` prints each level's triangles,
  vertices, errors, the corners that found no wedge and those whose wedge lay off their
  triangle's island.
  PLAN.md § Unit levels of detail has the generation, the selection and the measured levels.
- **Commands**: one `VkDrawIndexedIndirectCommand` per (class, level of detail, primitive), with
  a draw record (material, class, level, vertex base and layout, the level's region of the
  visible list) the shaders read by `gl_DrawID`. Opaque commands first, then alpha-masked ones
  (a shader that discards loses early depth), each split culled and two-sided (Back faces,
  below): four pipelines. The camera draws every model in four multi-draws; the shadow map in four
  per cascade.
- **Back faces**: each (class, level, primitive) has two commands, split by
  `Model::sided_indices` (`ae_model::faces`): its closed pieces, drawn with back faces culled, and,
  for a double-sided material, its open pieces, drawn two-sided (pieces: triangles joined by
  edges between welded positions; open unless every directed edge meets exactly one opposite).
  A closed piece's back faces are hidden anyway; an open one (a plate, a hole the simplifier
  opened) keeps both sides. A one-sided material is all culled, as glTF asks. The commands come
  in four pipeline groups (`ModelSet::groups`, the module's `models.groups`: opaque culled,
  opaque two-sided, masked culled, masked two-sided), so every view draws the models with four
  multi-draws (the camera's, the reflection's with the winding flipped, each cascade's). `ae-tool model info` prints each level's open pieces: on the mechs 11–21% of
  the full levels' triangles (Leela 11%, George 21%), up to all of a coarse level (George's level 7:
  47 of 47). A back face (only the two-sided commands draw them) is shaded with its normal
  reversed, as glTF asks: the raster draws know it by `gl_FrontFacing`, the shading from the
  visibility buffer by the winding of the triangle's projected corners (the slot's low bit says
  the command is two-sided). The light's view is mirrored (its up axis runs down the map), so the culled casters
  cull the front: the faces toward the sun stay and the map is unchanged.
- **Cull** (`units_models_cull.comp`, in the units' cull pass): a model unit is tested with its
  model's bounding sphere, appended to its class's region at the level the camera picks (by its
  distance, seen or not) and counted in each of that level's commands; the
  shadows, the reflection and the water overlay draw the unit at that level. The reset copies the commands' template (instance counts 0).
- **Shadows**: with the units' shadow map on, the cull also tests each model unit's sphere against
  each cascade's sides in light space (not its depth: a caster nearer the sun than the cascade's
  box still shadows what is in it) and appends it to its class's region for that cascade, counted
  in that cascade's copy of the commands (after the camera's in the indirect buffer). The shadow
  caster draws each cascade's commands. Opaque and masked commands in a multi-draw each per cascade; the masked caster tests
  alpha as the camera does, so what is masked away casts no shadow. The graphs declare the reset
  and the cull before the shadows.
- **Poses** (docs/animation.md, which replaced the hybrid design of `docs/hybrid-animation.md`):
  the sim holds each unit's clip layers (`Layers`) and its custom bones (child entities with
  `BoneId` and `BoneAnim`) as closed forms of time; it never samples a clip. Skirmish's render
  module poses on the GPU what a view draws, at the drawn time (`client/skirmish/src/pose.rs` has
  the layouts and a CPU reference):
  - **Clip table:** packed once per declare from the model API (`ae_model` imports): per model its
    rest TRS, its clips' durations, a directory per (clip, bone), and each track's key times then
    its keys (`ae_model::Key`, 48 bytes).
  - **Animation table:** per posed unit a slot holding its four layers and its bone map, then a
    pool of custom records, each channel's speed profile solved on the CPU. The module keeps a
    mirror and uploads only the cells that changed; a unit's cells change only when the sim gives
    it a command. The engine's part is the bone and joint table (`models::animation`: rest locals,
    parents, inverse binds).
  - **Order:** every cull (the camera's, the water overlay's, the reflection's, each shadow
    cascade's) queues the rows it appends, once each, and counts an indirect dispatch's groups.
    `units pose` then scatters the frame's cells, and one invocation per queued row walks the
    bones parents first:
    - the layers are blended over the rest TRS (each clip sampled by a binary search over its
      track's times);
    - a custom bone takes its synced chain's 3x3, and its translation under its drawn parent;
    - a fade blends the two;
    - then each joint's bone times its inverse bind goes into the row's palette range.
  - **Model lights:** a row whose class has model lights is posed whether or not a view draws it,
    and the lights pass runs after the pose.
  - **Skinning:** the vertex shader only blends up to four matrices (`palette[offset + joint]`),
    normals by the cofactor matrix (right under non-uniform scale).
  - **Memory:** the palette is sized for every unit posed with the largest posable model
    (capacity × (joints + bones) × 48 bytes; Fox, 10 000 units: 23 MB).
- **Cull sphere**: a model with clips is culled with a sphere covering every vertex in every frame
  of every clip, 5% larger (motion between frames), for all units of its class. A custom bone's
  turn is not bounded: a head turned past that sphere can be culled at the screen's edge.
- **Fit and frame**: model space is the unit's local frame (+X along the heading, +Y up, +Z to the
  right). The model's footprint radius (`Model::footprint`: its stance's or else its rest bounds'
  largest extent from the origin along x or z) is drawn at the unit's drawn size, so the minimum
  pixel size applies to every model.
- **Materials**: base colour (factor × vertex colour × texture), alpha mask, normal map, occlusion,
  emissive, double-sided, metallic-roughness (factors and texture) for the GGX speculars, the
  class colour on `ae.class_colour` materials (by the base colour's alpha); lit by the sun past the hills, units and
  particles, the sky and fog. glTF's default metallic 1 and
  roughness 1 stand: a material with no pbr block is a rough metal. Blending is still drawn as a
  mask at 0.5.
  Implemented but not yet covered by a GPU test: normal maps, occlusion, emissive, the UV
  transform, non-default samplers. BC7 is what every textured content model draws with.
- **Device**: needs `multiDrawIndirect`, `shaderDrawParameters` and
  `descriptorBindingPartiallyBound` (enabled when present; the units renderer (every class has a model)
  refuses to start without them), 1028 samplers per shader stage (checked), and `textureCompressionBC` for BC
  textures. A model without triangles is refused.

Tests (`crates/ae_render/tests/gpu.rs`, validation on): `units_draw_models`, a piece model built in
the test (opaque front, masked right side, a block masked away), the Fox and a class without a
model (the placeholder, in its class colour) in one frame,
without and with the units' shadow map; front and right land where the heading puts them (not
turned, not mirrored), the mask discards, the Fox shows its texture, the blocks cast shadows and
the masked-away block none. `units_pose_matches_the_cpu_reference` (`tests/skirmish.rs`): two
Foxes, one crossfading Walk into Run, with custom heads fully and half faded in; the palette,
animation table and clip table read back, and every joint equals the module's CPU reference
(`client/skirmish/src/pose.rs`) to 1e-3 relative (measured 5.4e-5). `units_model_shadows_culled`: a pillar far outside every
cascade is counted in none; a pillar off screen toward the sun is in a cascade and shadows the
ground in view (checked to fail when the cascades take only the units the camera sees). The
module's host tests (`client/skirmish/src/pose_tests.rs`) tie the reference to the Fox's keys,
to the sim's synced chain and to `Segment::distance`.

## Shots in flight

A shot can be drawn as a model of its own (Skirmish: the Amphibian's rockets, the ships' shells, torpedoes
and depth charges). It takes a glTF, one
command and two entries of `games/skirmish/content/data/effects.json`; the sim's data does not change.

```text
ae-tool model convert missile.glb games/skirmish/content/models/shots/missile.aemodel
```

```json
"shots": {
  "missile": {
    "model": "missile", "length": 2.65, "nose": 0.0, "scale": 1.0,
    "exhaust": {"flame": "rocket_flame", "smoke": "rocket_smoke", "color": [1.0, 0.28, 0.035]}
  }
}
```

and `"flies": "missile"` on the gun's `fire` effect (`flies` names a shot, or an effect with a bolt).

- **Axes and size**: the glTF's front (+Z) goes the way the shot flies, its top stays up, and it does not
  roll. It is drawn in its own metres times `scale` (default 1), not fitted to a body.
- **`nose`** (default 0): how far the nose is in front of the model's origin, metres as drawn. The nose is
  where the sim has the shot, so a model with its origin in the middle says half its length.
- **`length`**: metres from the nose to the tail. The exhaust burns there.
- **`exhaust`** (may be left out: a solid shell): the particle kinds of the flame and the smoke, and the
  colour (linear BT.709) of the light along the model.
- **`--set shots.show=N`** hangs N of each up about the camera's target, each its own way, to look at one
  that nobody has fired. It needs a scene with units (not `--units 0`):
  `ae-client --battle --units 20 --camera 1500,1500,14,0.6,0.35 --set shots.show=5`.
- The model stands at its rest pose: clips do not play. A `KHR_lights_punctual` light of it does not shine.

`tools/shot_models.py` writes the six shots (`assets/models/shots/`, no textures): the Amphibian's `rocket`
(464 triangles, seven materials), the aircraft's `missile` (512, eight), the jet's `bomb` (496, five; no `exhaust`),
and the ships' `shell`, `fish`, the torpedo, and `charge`.

The engine reads `models/shots/*.aemodel` as classes of their own (`add_still`, `bins/ae-client/src/lib.rs`),
with 2,048 rows for all of them together. The module writes a row a shot each frame (`client/skirmish/src/shells.rs`:
place, scale, way, class) between the wrecks' rows and the decor's, and the shaders place it in the air
(`loadShot`, `units_common.glsl`). From there a shot is drawn as the units are: culled, with levels of detail,
in the depth prepass, lit by the same shading and in the water's reflection. With more shots than rows those
nearest to the eye are drawn. They cast no shadow unless `shots.shadows=1`: each would draw the shadow pages
it passes over anew every frame, and what that costs is not measured. Where the content lacks the model
(or with `shots.models=0`) the shot is drawn as the rocket `rockets.vert` builds.

## The client

```text
ae-tool model convert assets/models/khronos/Fox/Fox.glb target/fox.aemodel
ae-client --model [CLASS=]target/fox.aemodel
```

`--model` draws class CLASS with the model; without CLASS every class (but the observer's blips).
A glTF is converted with `ae-tool model convert` first: the client does not link the converter. The model is also one of the sim's
(`ae_services::model::ModelPlugin`), named by the file's lower-case stem (`Fox.aemodel`: `fox`),
next to the content's `models/*.aemodel`; the renderer gets the same models (`RenderLink`), which
the scene module reads through the model API. Units whose `Layers` names their class's model are
posed as above; the rest stand at the rest pose. What units play is the game's. `--clip` (M11's
client-side clip choice) is gone.

## Benches

`ae-client --bench battle-mech,battle2-mech,live-mech` (`bins/ae-client/src/bench.rs`) run Skirmish
with its own models, animated by the sim. `battle-mech` and `battle2-mech` draw one tick of 10 000
units a side; `live-mech` keeps the sim of 1 000 a side running, a tick every second frame. The sim
ticks in the `--warmup` frames and the measured ones only, so the workload does not follow the
frame rate.

The numbers below are of scenes that put the Fox on every unit (`army-fox`, `near-fox`, `live-fox`,
`army-model-lights`); they were removed with their baselines on 2026-12-28, and git history has them.

The pose of docs/animation.md, against the commit before it (2026-12-04, RTX 3060 Ti, medians
of two alternated rounds): `units pose` 398 → 292 µs in `live-fox`, 338 → 180 µs in `near-fox`
(only the rows the culls keep are posed), `units cull` 1–2 µs more, `live-fox`'s `cpu_frame`
3.20 → 2.82 ms. The table and its conditions: docs/PLAN.md § Animation redesign.

The M11 numbers (the crossing army playing `--clip`):

RTX 3060 Ti, 1280x720, 300 frames, median GPU times (2026-11-16), before and after the shadow
cascades' cull (casters: model units drawn into the three cascades, summed):

| Scene | Visible | Pose | Cull | Shadows | Casters | Units | GPU total | Model setup |
|---|---|---|---|---|---|---|---|---|
| army (darts) | 8 606 | — | 0.005 ms | 0.044 ms | — | 0.036 ms | 0.53 ms | — |
| army-fox, before | 8 594 | 0.31 ms | 0.010 ms | 5.3 ms | 30 000 | 2.07 ms | 8.9 ms | 16 ms |
| army-fox, after | 8 594 | 0.31 ms | 0.024 ms | 4.4 ms | 28 313 | 2.08 ms | 8.1 ms | 17 ms |
| near-fox, before | 4 398 | 0.31 ms | 0.007 ms | 4.8 ms | 30 000 | 1.08 ms | 7.4 ms | 18 ms |
| near-fox, after | 4 398 | 0.31 ms | 0.020 ms | 3.9 ms | 25 077 | 1.07 ms | 6.5 ms | 16 ms |

Before the cull every unit went into every cascade, at any view (a `--capture` with 424 units
visible: 4.9 ms of shadows). The cull leaves out what no cascade holds, but the cascades are large
and nested, so in these views nearly every Fox is drawn into all three: the shadows stay
vertex-bound (about 48 million vertices). The pose pass, 31 ns a unit, stays as it is.
Validation runs (`AE_VK_VALIDATION=1`: army, army-fox, near-fox, battle): 0 errors, 0 warnings.

## The converter: what it reads, drops and refuses

Read: the default scene (or the first one; with no scene, every root node). It reads:

- POSITION, NORMAL, TANGENT, TEXCOORD_0/1, COLOR_0, JOINTS_0/1 + WEIGHTS_0/1;
- sparse accessors;
- triangle lists, strips and fans;
- the inverse bind matrices (identity when absent).

- No normals: flat normals.
- No tangents and a normal map: MikkTSpace tangents on the normal map's UV set (unwelded, then
  welded back).
- A skinned mesh ignores its node's transform (as glTF prescribes).
- Every primitive goes through meshoptimizer (`ae_gltf/src/optimize.rs`, after the vertices and
  triangles are built): `meshopt_optimizeVertexCache` reorders the triangles for the
  post-transform cache, then `meshopt_optimizeVertexFetch` renumbers the vertices in first-use
  order and drops the unreferenced ones. Triangles keep their winding. This applies to blended
  materials too, so triangle order inside a blended primitive is meshoptimizer's, not the
  source's. A flat-shaded mesh (no normals) has no shared corners, so nothing changes for it: the
  converted Fox is byte-identical.

A scan (`--scan N`, `ae_gltf::scan`) is converted another way. It must be one rigid mesh of one material without clips,
with a normal map on TEXCOORD_0:

- its levels of detail are all made from the whole mesh, the full one of about N triangles;
- its normals are baked into the normal map, in the model's space at rest (`Material::object_normals`), so every
  level is shaded alike;
- a level's error counts how far its texture moved, too;
- the texels no triangle covers take the nearest covered one's colour.

A plant (`--levels`, `ae_gltf::levels`) brings its levels of detail: simplifying drops whole leaves, and a crown would grow
bald with the distance. The scene has a node `LOD0` (the full level), `LOD1`, … at its root, all in one place and
of the same materials, and each after the first names its error in metres in `extras` (`{"error": 0.35}`). A cut-out
texture's mips keep the share of texels that pass the cutoff, so leaves do not thin out far away.

Decisions taken with the user (docs/PLAN.md, M11):

- More than four influences: the four strongest kept and renormalised, with a warning.
- TEXCOORD_2 and above, COLOR_1 and above: dropped, with a warning.
- Non-uniform node scale: kept (bones are full matrices).
- Taken extensions: `KHR_texture_transform`, `KHR_materials_emissive_strength`, `KHR_texture_basisu`,
  `KHR_lights_punctual`, `KHR_materials_diffuse_transmission` (its factor alone: a leaf, `Material::transmission`,
  whose normals hold from both sides). Any other required extension (Draco, meshopt, ...) fails the conversion,
  naming it; optional ones are ignored with a warning.
- Morph targets and their weight channels, points and lines, cameras: dropped, with a warning.
- Lights (`KHR_lights_punctual`): point and spot become model lights (above) with the intensity
  passed through as candela. Deliberate deviations from the spec, all documented in `ae_model`:
  - **Directional** lights are ignored with a warning naming the light and its node: the engine
    has one fixed sun, and a directional light on a unit would swing the scene's light with the
    unit's facing (and instancing gives one per unit).
  - **Range** absent (infinite) is no authored cutoff; the renderer bounds it by the
    exposure-derived cull radius (the widest exposure automatic exposure may reach, so
    adaptation never culls a light it would show).
  - **Falloff** is physical inverse square with the spec's quartic window; the source radius
    regularises only the near field (glTF has no source radius).
  - **Spot angles** are clamped to [0, π/2] and inner ≤ outer.
  - **Emissive** factors are dimensionless; the engine reads the product as luminance at
    19 660.8 cd/m² per unit (see [lighting.md](lighting.md)).
  - **Beams** (a capsule along a segment) are engine-only and not expressible in the extension, so
    no glTF asset produces one.

## Measured

`ae-tool model convert` on the Khronos samples (release build; load = parse and validate,
textures not decoded):

| Model | glTF | Model file | Convert | Load | Contents |
|---|---|---|---|---|---|
| SimpleSkin | 3.5 KB | 3.0 KB | 0.2 ms | 0.006 ms | 2 joints, 10 vertices, 1 clip |
| BoxAnimated | 12 KB | 31 KB | 0.3 ms | 0.022 ms | 2 pieces, 320 vertices (rigid: 68 B each on the GPU), 1 clip |
| Fox | 163 KB | 295 KB | 332 ms | 0.075 ms | 24 joints, 1,728 vertices, 1024² texture, 3 clips |
| CesiumMan | 438 KB | 906 KB | 596 ms | 0.094 ms | 20 joints, 3,273 vertices, 1024² texture |
| AnimatedCube | 568 KB | 739 KB | 236 ms | 0.028 ms | 512² texture, 1 clip |

The table was measured when PNG and JPEG were kept as lossless RGBA8, which made the files larger
than the glTF where textures dominate, and converting mostly zstd at level 19. Textures are BC7
now (above): the Fox's file is 504 KB, and converting is mostly the BC7 encode.

meshoptimizer's static analysis of the converted models, without and with the cache and fetch
step (2026-11-30; `meshopt_analyzeVertexCache` and `meshopt_analyzeVertexFetch` over each
primitive, weighted by triangles and vertices; the 80-byte vertex). ACMR is vertices transformed per
triangle (lower is better). The cache models are a 16-entry FIFO, as on AMD, and 32/32/32, close to
NVIDIA. Overfetch is the vertex bytes fetched relative to the minimum. These are not timings, and
none of these models is in the content: they are smooth-shaded models found on the development
machine (MaterialX geometry, Sascha Willems' Vulkan samples).

| Model | Triangles | ACMR, FIFO 16 | ACMR, 32/32/32 | Overfetch |
|---|---|---|---|---|
| teapot | 9,128 | 2.08 → 0.69 | 1.76 → 0.84 | 2.01 → 1.01 |
| deer | 3,588 | 1.94 → 0.77 | 1.98 → 0.89 | 1.00 → 1.00 |
| venus | 31,398 | 1.82 → 0.97 | 1.88 → 1.07 | 1.67 → 1.01 |
| boombox | 6,036 | 0.90 → 0.72 | 0.98 → 0.85 | 1.00 → 1.00 |
| shaderball | 88,264 | 0.89 → 0.68 | 0.94 → 0.83 | 1.06 → 1.08 |
| chess_set | 1,500,224 | 0.82 → 0.66 | 0.85 → 0.83 | 1.07 → 1.03 |
| oaktree | 5,302 | 1.09 → 1.10 | 1.23 → 1.19 | 1.00 → 1.00 |

The Fox stays at ACMR 3.0 (its 576 triangles share no corners). Frame time has not been measured.

Tests: `cargo test -p ae_model -p ae_gltf`. They cover:

- glTFs built in the tests: axes, pieces, influences, extensions, textures and transforms,
  tangents, sparse accessors, strips, clips, and a Basis UASTC KTX2 made by the encoder and
  transcoded;
- the meshoptimizer step on a shuffled grid: the same triangles and windings, every vertex used
  in first-use order, the unused vertex dropped, a lower ACMR, the same output on a second run;
- the vendored Khronos samples (`assets/models/khronos`, with their licences).

`cargo test -p ae_gltf --test content -- --ignored` (22 s) checks that each of Skirmish's models is its
source converted now. Run it after any change to the converter, the format or a model; CI runs it on every
platform.

Skirmish's mechs are reconverted from their sources in `assets/models/quaternius` (its README has
the commands), its monsters from `assets/models/quaternius/monsters` (likewise), its aircraft from
`assets/models/quaternius/aircraft` (likewise) and `assets/models/wyvern` (na3ee1, CC BY 3.0; animated by
`tools/wyvern.py`) and `assets/models/drone` (Adam Marc Williams, CC BY 3.0), and its two
factories, the robots' station and the demons' altar, from `assets/models/buildings` (likewise).
