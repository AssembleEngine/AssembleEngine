# Triangle cull pass: design draft

Status: the triangle cull is a proposal, not built. Option B (below) was built, measured
slower and reverted.

A compute pass skins each kept row's vertices into shared memory only, tests every triangle
against every view, and writes per-view triangle lists that the views then draw indirectly.
No skinned vertex buffer: the draws keep skinning in their vertex shaders, but only for the
triangles that survived.

## What happens today

Each view's cull (`units_models_cull.comp`, `shadow_cull.comp`) keeps whole rows with a
bounding sphere, or a dirty-page test for the shadow cascades. It counts them into
per-(class, level, primitive, side) instanced commands. Every triangle of a kept row is then
drawn in that view:

| Consumer | Per kept row |
|---|---|
| `units_models.vert` PULL (depth prepass; opaque and masked; wave and SUB variants) | non-indexed: every corner of every triangle is skinned and placed |
| `units_models_shadow.vert.glsl` (each cascade with dirty pages the row touches) | position skin per vertex, indexed |
| `units_models.vert` MIRROR (reflection) and the SUB overlay | full skin per vertex, indexed |
| `resolveModel` (visibility shading) | three full skins per shaded pixel; **unchanged by this design** |

## The pass: `units triangles`

Compute, in `client/skirmish`. It runs after `units pose` (it needs the posed palettes), and
after every cull, the shadows' included. It runs before the casters, the depth prepass, the
reflection and the overlay.

### Work items, from the culls

The culls keep doing what they do now: pick the level, test spheres and pages, queue the
pose. They also record which views kept each row. Every view draws the row at the camera's
level.

- A view mask per row (a word): bit 0 the camera's scene list, bit 1 the water overlay,
  bit 2 the reflection, bits 3.. the cascades. Each `append*` ORs in its bit.
- The first time a row is marked, it is queued once (mark bits, same subgroup pattern as
  `flushPose`). The queue holds a record per (row, primitive) of its level, and the
  indirect dispatch's group count.

The culls no longer count rows into the model commands: the per-class instanced commands go
away for models (see "Draws").

### One workgroup per (row, primitive)

256 invocations, two phases:

1. **Skin into shared memory.** The workgroup loops over the primitive's vertices, strided
   by 256. It skins the position only (`skinPosition`: no frame, no uvs) and stores the
   fitted model-space point in shared memory, 12 B a vertex. The Fox's level 0 is 1,728
   vertices, 20 KB. A primitive over the budget (about 3,000 vertices at 36 KB) runs in
   vertex batches: its triangles whose corners fall outside the batch wait for the next one.
   Or it falls back to keeping every triangle in its views. The fallback is simpler; which
   models need it is measured, not assumed.
2. **`barrier()`, then test triangles.** The workgroup loops over the primitive's triangles,
   both sides' ranges (`modelIndices`, from the commands' first index and count). Each
   invocation reads its triangle's three corners from shared memory and places them once per
   view in the row's mask. The camera's placement serves the scene, the overlay and the
   cascades; the reflection uses `mirrorUnit`'s.
   - **Every view:** reject if the three corners are outside the same plane of the view's
     frustum or cascade box (outcodes AND).
   - **Camera (scene, overlay):**
     - back face, only for the culled side's triangles (the two-sided command's skip it);
     - zero coverage: the triangle's screen box contains no pixel centre (no sample with
       MSAA).
   - **Reflection:** frustum and back face, with the mirror's winding.
   - **Cascades:** the cascade box. Optionally, the triangle's light-space box against the
     row's dirty pages (`touchesDirtyPage`, per triangle). That costs page-table reads per
     triangle; it is worth trying only if the page test rejects many triangles.

   **Conservative by construction.** The compute shader and the vertex shader skin the same
   expression, but they may round differently. FMA contraction differs between stages, and
   the vertex shaders are `invariant gl_Position`; the compute shader is not. A triangle the
   compute shader wrongly rejects would be a hole. So every test keeps a margin:
   - back face: reject only when the signed area is below `-ε`, relative to the
     triangle's size;
   - zero coverage: grow the box by a small fraction of a pixel;
   - frustum: widen the planes by a small ε.

   A triangle that is kept wrongly is only work.

3. **Output.** Each survivor is appended to its view's list for its pipeline group (opaque
   or masked, culled or two-sided: the triangle's slot gives the material, the slot's low bit
   the side). The append uses a subgroup ballot per (view, group) and one global
   `atomicAdd` per subgroup per non-empty list. An entry is `uvec2(row, triangle)`, where
   `triangle` is the static id: its first index in `engine.models.indices` / 3.

### Draws

Per view and pipeline group, one non-indexed `draw_indirect` with a count of 1:
`[3 × survivors, 1, 0, 0]`, written by the pass. Views: the scene, the overlay, the
reflection and each cascade, times 4 groups. Each draw is a single command, so the engine's
recorder needs nothing new (no `vkCmdDrawIndirectCount`).

The vertex shader, in every variant:

```glsl
uvec2 e = tris[listBase + gl_VertexIndex / 3];   // row, static triangle
uint corner = 3u * e.y + uint(gl_VertexIndex) % 3u;
uint v = modelIndices[corner];
DrawRecord d = draws[classCommands[modelClasses[cls(e.x)].cmd.x + modelTriangleSlot(e.y)]];
// then as today: skinVertex(d, v, poseOffset(e.x)), place, project
```

- The prepass's visibility texel keeps `(row, static triangle)`. The resolve is
  unchanged.
- `invariant gl_Position` holds: the prepass and everything drawn over its depth still run
  the same vertex code on the same inputs.
- `gl_DrawID` no longer selects the record. The record comes from the triangle's slot,
  as the resolve already finds it. `ae.words.y` (the multi-draw's first command) goes away.
- The shadow casters and the reflection lose index reuse (they draw indexed today, so a
  vertex shared by six triangles is skinned once per draw in the cache's reach). On the Fox
  that costs nothing: it is flat-shaded, a vertex per corner. On the smooth mechs it is up
  to about 3x more vertex work per *surviving* triangle. The cull has to reject more than
  that to win in those views. See "Later options" for the indexed form.

### Memory

8 B per surviving triangle per view. The worst case is every row at level 0 in every view.
Each list gets a fixed capacity from a setting (`units.triangle_lists`, in triangles), and a
frame counter of triangles that did not fit; a triangle that does not fit is not drawn (the
counter shows it). The default is sized from a measured `live-fox` / 10k a side, with all
four cascades dirty.

### Engine change

One field. The workgroup must know the primitive's vertex count to skin it into shared
memory, and `GpuDraw` does not carry it. `GpuDraw` gains `vertices` (the primitive's block's
vertex count). That is a loader table field only.

## What it does not change

The visibility shading still skins three vertices per shaded pixel. That remains the largest
skinning cost. The stored-vertex design (this file's previous draft) removed it, at the price
of 16 B a vertex of every kept row, an overflow policy and the frame's quantisation. The two
designs are compatible. If profiles show the resolve dominating after this, the same
workgroup can also write the camera's survivors' corners, a skinned record per kept vertex,
with no second dispatch.

## Later options

- **Indexed per-(row, segment) draws** for the cascades and the reflection, to get index
  reuse back. Each list stores u32 triangle ids grouped per (row, primitive, side), with one
  command per non-empty segment: `firstInstance` = row, so `gl_InstanceIndex` gives the row.
  This needs `vkCmdDrawIndirectCount` in the engine's recorder (Vulkan 1.2 core,
  universally useful). It also halves the list memory.
- **Packing small LOD blocks.** A 40-vertex level leaves most of a 256-wide group idle.
  Several (row, primitive) records could share a group, at offsets into its shared memory.

## Built: per-tile triangle setup in the visibility shading ("option B")

The models' shading from the visibility buffer (`units_models.frag.glsl`, RESOLVE) set up
each pixel's triangle itself: the draw record, three skins, their placement and clip
positions. Option B shares that work within a workgroup:

- The 64 entries of a workgroup are consecutive in the model run, about an 8×8 tile in
  Morton order. Each entry reads its (row, triangle) key into shared memory. The first entry
  with a key takes a slot.
- After a `barrier()`, one invocation per slot sets up its triangle into shared memory,
  about 20 KB per workgroup.
- After a second `barrier()`, each entry computes its barycentrics and interpolates from its
  slot. The arithmetic is the same as before, only split.

Measured on 2026-12-09 (RTX 3060 Ti, `ae-client --bench all`, master 9a51916 against the
branch, run ABAB, judged on the second pair with `ae-tool bench-diff`; master against
master: no regressions). `pass/units`, µs:

| scene | 1280×720 master | 1280×720 B | 2560×1440 master | 2560×1440 B |
|---|---|---|---|---|
| battle | 71.7 | 148.5 | 213.0 | 482.3 |
| near-fox | 42.0 | 73.7 | 97.3 | 224.3 |
| live-fox | 55.3 | 108.5 | 95.2 | 213.0 |
| army-fox | 30.7 | 45.1 | 49.2 | 79.9 |
| battle-mech | 30.7 | 31.7 | 65.5 | 79.9 |
| lights-low | 141.3 | 294.9 | 475.1 | 1,010.7 |
| lights-4000 | 194.6 | 389.1 | 633.9 | 1,315.8 |

The pass costs about twice as much at both sizes, and its share of `gpu_total` rises by
1–4% in the unit scenes and by 10–12% in the lighting scenes. The depth prepass did not
change. The likely cause, not profiled: the shared memory limits the workgroups per SM, and
the latency-bound lighting loop loses occupancy. Also, 32 lanes in lockstep make one lane's
setup no shorter than 32 lanes' own setups: sharing saves traffic, not time. Before
option B, per-pixel reconstruction was at most the whole pass, 2–3% of the frame in the unit
scenes.

**Why, from the driver** (`VK_KHR_pipeline_executable_properties`, the no-MSAA resolve):
master 96 registers and 1,280 B of shared memory; option B 142 registers and 22,064 B. On
sm_86 (64K registers, 100 KB of shared memory) that is 20 resident warps against 8: the
latency-bound shading, its light loop most, ran at 2.5× fewer warps.

**A lean form at master's occupancy** (2026-12-09, not committed). Each slot held only the
world corners, normals and tangents as f16, the raw uv and colour stream words, the draw
record and flags: 80 registers and 9,184 B, 20 resident warps. One `--bench <scene>
--bench-size 2560x1440` run each against master `d90f0bd`, `pass/units`:

| scene | master | lean B |
|---|---|---|
| battle | 215.0 µs | 254.0 µs (+18%) |
| near-fox | 97.3 µs | 124.9 µs (+28%) |

It lost most where triangles are largest. The per-pixel setup is cheap on this GPU:
neighbouring pixels skin the same corners in parallel from the cache. The dedupe's barriers,
key scan, shared traffic and idle lanes cost more than they save. Option B is reverted.

## Benchmarks

`ae-client --bench` scenes (`live-fox`, the army scenes), run ABAB against `master` with
`AE_BENCH_MACHINE` set, judged with `ae-tool bench-diff`, memory-capped with `systemd-run`.
Only with the user's consent and an otherwise idle machine. Tests are not run (as asked), so
the `.dot` goldens and GPU validation stay unverified until someone runs them.
