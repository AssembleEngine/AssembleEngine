# Animation — design for the redesign

Status: built (2026-12-04). It supersedes [hybrid-animation.md](hybrid-animation.md) (kept as
history). Every decision below was settled in a design review; the rationale is kept with each
decision. §17 says where the code is and where it differs from the design.

## 1. Summary

The engine's only animation code is the model loader. It cooks glTF clips into tracks with unified
key times and hands their data to whoever asks. Everything else is game code:

- the sim side lives in `ae-sdk`, in WASM, with strict f32;
- the render side lives in `client/skirmish`.

`host(anim)`, `ae_model::anim` and the `Anim` component are removed.

The split is **hybrid**:

| | Synced (sim columns, hashed, saved) | Presentation (GPU only) |
|---|---|---|
| Clips | which clip on which layer, anchor frame, speed, mode, kind, weight ramps | sampling, blending, the pose |
| Custom animation (turn, spin, move, scale) | closed-form segments per bone, held values | evaluation at frame time, the model-space override, fades |
| Gameplay queries | `bone_world` over custom and rest locals | — |
| Completion | end frames, `AnimFinished`, wait results | — |

The sim never samples a clip. A clip pose cannot influence synced state.

Custom animation is a **closed-form function of time**, and the sim and the GPU evaluate the same
formula:
- the sim at whole frames;
- the GPU at the frame's fractional time.

So nothing is stepped per tick, nothing is interpolated between a previous and a current state, and
a segment crosses PCIe once per command.

## 2. Scale target and why the split is hybrid

The target is 50,000 units of about 20 bones each, with 20–50% animating at once (10–25k units,
200–500k bones). Scaled from the measured baseline in hybrid-animation.md §2.1 (10k foxes, 24
bones, 24 threads, RTX 3060 Ti: CPU posing ~650 ns per unit, GPU pose ~43 ns per unit, 1.1 ms of
staging per 7.4 MB):

| | All synced (the CPU samples clips each tick) | Hybrid (this design) | All presentation |
|---|---|---|---|
| Sim CPU per tick | 6.5–16 ms native, ×~2 as WASM: 13–32 ms of a 33 ms tick | O(commands) + O(queries × chain depth), well under 1 ms | ~0 |
| PCIe | 10–24 MB per tick (290–720 MB/s), 1.5–3.6 ms of staging | per change only: ~64 B per changed record, ~160 KB per tick at 5% of units changing | the same as hybrid |
| GPU pose per frame | ~0 | 0.4–1.1 ms (visible animating units) | the same as hybrid |
| Exact in the sim | every bone | custom bones, and chains of custom and rest bones | nothing below the unit |

These are estimates from scaling, not measurements.
- **All synced** is out at this scale.
- **All presentation** saves almost nothing over the hybrid, because the sim still needs segments
  for `WaitForTurn` timing, and it loses `bone_world`.

**Kept open:** on-demand CPU clip sampling, for exact clip-driven bone positions or posed bounds.
Clip layers stay synced so that it can be added later. The model API (§4) already serves keys to
the sim.

## 3. Loader and cook (engine)

`ae-tool model convert` (glTF → `.aemodel`) always processes animation. `.aemodel` stores the
processed tracks. A game decides at load time whether it reads them (§4).

### 3.1 Unified tracks

The unit of data is a **track**: one clip × one bone.
- The track's key times are the union of the times of its T, R and S channels.
- A channel that lacks a key at one of those times is resampled there: lerp for T and S, slerp for
  R.
- At the end, the T, R and S of every key share one time.

The interpolation modes are handled like this:
- **Linear:** kept as is.
- **Step:** each key gets a duplicate key at `t_next − ε` holding its value, so linear sampling
  reproduces the step.
- **CubicSpline:** converted into linear segments. Each cubic segment is subdivided until the
  linear error is below the tolerance:
  - rotation within **3°**;
  - translation and scale within **1% of the track's range**, per component (max − min over the
    clip), with an absolute floor of **1e-4** model units so near-constant tracks don't demand
    endless keys;
  - keys at least **1/60 s** apart.

  All three can be overridden with convert flags.

Key times are **not snapped to sim frames**:
- The sim never samples clips.
- The GPU samples at fractional frame time, 60–144 times a second, so snapping wouldn't stop keys
  being skipped.
- Snapping would move keys off their authored times.
- It would also tie `.aemodel` to one game's sim rate, which the cook does not know.

### 3.2 What a track holds

- **Presence bits (T/R/S) per track.** A channel the clip doesn't animate must not override the
  layer below with rest values when layers blend. The bits live in the track header. Per-key
  `flags` stay reserved.
- **No track for a bone the clip doesn't animate.**
- **No automatic filtering.** The cook does not drop tracks that hold the rest pose, and does not
  collapse constant tracks. Exporting clean clips is the asset author's job (§10.3: in Blender,
  untick "Force Keeping Channels for Bones").

### 3.3 Key record

One key is 48 bytes, three `vec4`s:

```
struct Key {
    vec3 position; float time_seconds;   // seconds from the clip's start
    vec4 rotation;                       // unit quaternion, xyzw
    vec3 scale;    uint  flags;          // reserved
};
```

### 3.4 Bones and rigid parts

- **Every node of the model hierarchy is a bone**, skin joint or not, for clips, custom animation
  and `bone_world`.
- **Rigid parts are cooked into a skin with one influence.** A mesh attached to a node (a turret
  on a hull, Recoil-style) has its vertices moved into model space at rest, with one joint (its
  node's bone) at weight 1 and an inverse bind equal to the inverse of the node's rest global. It
  uses the same vertex format as skinned meshes, so the pose → palette → skin path is the only
  path. Packing the joint and weight attributes for rigid vertices tighter is a later
  optimisation.
- **A static model is one root bone** with a shared rest palette. A unit with no layers and no
  custom bones uses its model's rest palette and is not posed.

### 3.5 Bounds

Bounds are the **rest-pose bounds** of the model. The `Bounds` component, `Anim::bounds`,
`update_bounds` and the `anim:bounds` query are removed. Posed bounds can come back later through
on-demand sampling (§2).

## 4. Model API (engine → sim guests and client modules)

One read-only API of granular calls. Sim guests get it as `ae_abi` imports, and client modules as
`ae_render_abi` imports, with the same shape:

- `model(name) → handle`
- `clip_count`, `clip_name(i)`, `clip_duration(i)`
- `bone_count`, `bone_name(i)`, `bone_parent(i)`, `bone_rest(i)`: rest TRS, and the 3x4 matrix
  for rest nodes that are not TRS
- `track(clip, bone) → { presence T/R/S, key count }`
- `keys(clip, bone) → Key[]`

The engine reads each `.aemodel` once. A requester that never calls `keys` never makes the engine
keep or copy keys, and that is a game's "don't load animation". The data is fixed content, so the
calls are deterministic for the sim.

The sim needs only names, durations, parents and rest locals. The client module needs everything.

## 5. Time

- **Anchors are integer sim frames.** A clip layer or a custom segment is anchored at the frame
  its command was issued in. That frame is its local 0.0 s.
- **Everything else is f32 seconds relative to the anchor:** durations, speeds, phases, fade
  lengths, accelerations.
- **No f32 holds time since the game's start, anywhere.**
- **Local time is computed the same way on both sides.** For a frame `now` with interpolation
  fraction `frac`, a record's local time is
  `local = f32(now − anchor) · frame_seconds + frac · frame_seconds`. The subtraction is exact in
  integers, so the f32 is always a small relative value. The sim uses `frac = 0`.
- **The frame length is a per-game constant** (1/10, 1/30 or any rate the game fixes). No
  animation code may assume 30 Hz. Sim speed (0.5×, 2×) needs nothing special, because render time
  is interpolated sim time, never wall time.
- **Scripts get only `sleep(ms)`.** `sleep_ticks`, `next_tick` and every other API in ticks are
  removed from `ae-sdk`. `sleep(ms)` rounds up to whole frames at the game's frame length and
  waits at least one frame, so `sleep(0)` means "the next frame". Integer frames stay internal:
  anchors, end frames of waits, wake frames.

## 6. Clip layers (sim, `ae-sdk`)

### 6.1 The layers

Each unit has **4 layers** in one per-unit component. They are applied in index order on the GPU.
Each layer holds:

- `clip` (`u16`, 0 = empty) and a reserved `u16`
- `anchor` (frame) and `start_at` (seconds into the clip at the anchor)
- `speed`: clip seconds per second. Any non-zero value; negative plays in reverse.
- `mode`: `loop`, `ping_pong` or `once`
- `kind`: `blend` (lerp or nlerp over what is below, by weight) or `additive` (the clip's change
  from its first frame, added to what is below)
- the weight as a closed-form ramp: `(w_from, w_to, ramp anchor frame, ramp seconds)`, which gives
  `fade_in` and `fade_out`
- the wait and superseded bits (§8)

### 6.2 Playing a clip

`play(layer, clip)` returns a builder that sets speed, mode, additive, weight, fades and
`start_at`. **There is no bone subset and no mask.**
- A blend layer touches only the bones its clip has tracks for, and only the channels present in
  each track. Partial-body clips are authored that way (§10.3).
- Masks and `rig.json` are removed. If masks come back, the reserved `u16` takes a mask id without
  changing the layout.

### 6.3 Other rules

- **Ground speed** (`per_metre` today) becomes game code: the game re-anchors a layer's speed when
  the unit's ground speed changes by more than a threshold, so the upload happens on a change and
  not every tick.
- **All layers come from the sim**, including cosmetic ones such as idle fidgets. The client
  module starts no clips of its own.

## 7. Custom animation (sim, `ae-sdk`)

### 7.1 Bone entities

Custom state lives on **sparse bone entities**:
- **One entity per custom-driven bone**, spawned as a **child of the unit** by the first custom
  command on that bone.
- Its components are `BoneId` (the bone's index in the model) and `BoneAnim` (its channels).
- It is despawned by `release` after its `fade_out`, or with its unit: a plain despawn takes
  descendants with it (`ae_ecs` `Store::despawn`).
- There is **no fixed cap** on how many bones a unit can drive.
- The bone tree itself always comes from the loader's `bone_parent`, never from entity parentage.

### 7.2 Channels

Each bone has **one rotation, one move and one scale channel**. Rotation is **axis/angle**, one
rotation channel per bone. There are no per-axis Euler channels: they would depend on composition
order. A new command on a channel replaces what is there. Axes are given as today:
- `Axis::model(v)`: in the unit's frame, as the bone is at rest;
- `Axis::bone(v)`: in the bone's own frame.

Each channel is a path plus one scalar speed profile:

| Channel | Path | Value at distance `s` along it |
|---|---|---|
| turn | start orientation `q0`, axis `a`, goal angle | `q0 · rot(a, s)` |
| spin | `q0`, axis `a`, unbounded | `q0 · rot(a, s)` |
| move | start offset `p0`, direction, distance | `p0 + dir · s` |
| scale | start factors `k0`, direction in factor space, distance | `k0 + dir · s` |

The **profile** is closed form in local time:
- start speed, top speed, accel, decel;
- trapezoidal for a turn, move or scale;
- for a spin: ramp up to the rate, then constant;
- `stop_spin(decel)` turns a spin into a finite spin-down.

So every channel's end frame is known when the command is issued, except a running spin.

### 7.3 Completion, retargeting and fades

- **When a segment finishes**, it becomes a **held value** (the goal), and the bone stays custom
  until `release`. Removing the motion never hands the bone back to its clips by itself.
- **Retargeting mid-motion** evaluates the current value and speed at the command's frame and
  starts a new segment from them. Speed carries over only along the same axis or direction;
  otherwise the new segment starts from rest speed.
- **`turn_toward`** computes the shortest arc in `ae-sdk` and issues an axis/angle turn.
- **Every custom command takes `fade_in`, and `release` takes `fade_out`**, in seconds, with a
  default of 0. These fades are presentation only (§9.4). The sim treats the bone as fully custom
  from the command's frame.

## 8. Commands, completion and waits

### 8.1 Commands

- **Every animation call is a command**: `play`, `stop`, the layer builders, `turn`, `spin`,
  `stop_spin`, `move`, `scale`, `release`. Commands merge at the end of the tick in the usual
  `{system, range, seq}` key order. They spawn or update bone entities and write the layer
  component. The anchor is the frame the command was issued in.
- **Same-frame conflicts are real.** `parallel!` and `first!` poll every branch in one poll
  (`script.rs`), the same way Recoil's `CobEngine::TickRunningThreads` runs every due thread one
  after another in a frame. Ordinary systems also write animation, such as Skirmish's movement
  system playing clips.
- **The rule for a conflict:** the later command in merge order wins.

### 8.2 `AnimFinished`

Before a command replaces or cancels a record whose **wait bit** is set, it raises
**`AnimFinished(false)`** for that record. That covers:
- a same-type replacement (turn → turn);
- a conflicting type (turn → spin);
- `release` and `stop`;
- a new clip on a waited layer.

This differs from Recoil on purpose. Recoil overwrites a same-type anim in place and its waiter
waits for the new goal (§10.1).

`AnimFinished` is a callin on the unit. The replaced channel or layer keeps a **superseded bit**,
which the woken waiter reads and clears. A waiter whose bone entity is gone also gets `false`.

### 8.3 Waits

- **`turned(bone)`, `moved(bone)`, `scaled(bone)` and `ended(layer)`** set the wait bit. They
  sleep until the record's known end frame (no polling every tick) and return a **bool**: `true`
  if it completed, `false` if it was superseded or cancelled.
- **Waiting on a spin, a looped clip or a ping-pong clip returns `false` at once.** They have no
  end.
- **A spin-down after `stop_spin`, and a `once` clip, are waitable.**
- **No generation counter.** The wait bit plus the superseded bit is the whole mechanism.

## 9. The synced chain and the GPU pose

### 9.1 What the sim's `bone_world` computes

`bone_world` lives in `ae-sdk`, in strict f32. It walks from the bone up the loader's
`bone_parent`. For each bone on the chain, it uses that bone's custom local (from the unit's child
bone entity, found by scanning the unit's children) or its rest local, and composes **3x4
matrices**. A clip-driven ancestor counts as being at rest, so the sim's view of a custom bone
ignores what the clips do above it.

If a script drives a parent while its children play clips, the children keep their clips
relative to the custom parent. If a script drives a bone and its clip-driven parent moves,
position-sensitive queries such as fire-from carry the parent's clip motion as a visual-only
error. Both are accepted: a script that needs exactness drives the whole chain.

### 9.2 Where TRS is allowed

- **Local values are TRS:** clip keys and custom channel values. glTF locals are TRS by definition.
- **Composition is only ever by 3x4 matrices**, on both sides. A model-space transform is never
  stored as TRS and never interpolated, so non-uniform scale in a parent is exact.
- **The one decomposition is a fade** (§9.4).

### 9.3 The GPU pose, per bone, parents first

For each bone `b` of a posed unit, the GPU keeps two globals:

- **`S[b]`, the synced chain:** `S[parent] · L_sync(b)`, where `L_sync` is the custom local if the
  unit has a bone entity for `b`, else rest. This is the same composition `ae-sdk` does.
- **`G[b]`, the drawn global:**
  - A clip-driven bone gets `G[b] = G[parent] · L_clip(b)`. `L_clip` starts from rest and applies
    the layers in order, each by weight: blend lerps or nlerps on one hemisphere, additive adds
    the change from the clip's first frame. Only channels present in each track (§3.2) are
    applied.
  - A custom bone takes the **3x3 block of `S[b]` whole** (rotation, non-uniform scale, any
    shear), so where it points matches the sim regardless of the clips above it. Its
    **translation is `G[parent]` applied to its local translation** (custom move or rest), so it
    stays attached to its animated parent.
  - Children of a custom bone continue their clips relative to its `G`.

Then the palette gets each joint's `G` times its inverse bind.

The pass (`units_pose.comp`) gives each queued row a workgroup of 64 lanes, with the bones in
shared memory. Every bone's `L_clip` is computed at once, a lane a bone (lane, lane + 64, ...).
Then `G` is computed a depth of the hierarchy at a time, with a barrier between depths, and each
`G[b]` is the same single multiplication as above. Then each lane takes a joint.

Where the bone matrices live depends on the most bones of a posed model, a specialization constant
(`PoseBones` in `src/units.rs`):

- up to 341 bones (48 bytes each), they fit Vulkan's least shared memory (16 KB), and the dispatch
  has at most 4,096 groups;
- beyond that (a model may have 65,535), each workgroup keeps them in a range of the palette's
  scratch, after the engine's entries. The scratch is at most 32 MiB, so the larger the model, the
  fewer the groups.

Past its most groups, each group strides over the rows.

### 9.4 Fades and timing

- **Fades are stateless weighted overrides**, as in Unreal's Transform (Modify) Bone and Control
  Rig alpha, Unity Animation Rigging weights and Godot's `SkeletonModifier3D.influence`. The clip
  layers stay evaluable during a fade, so no history buffer is needed.
- **During a `fade_in` or `fade_out`**, the custom bone's 3x3 blends between the clip-driven 3x3
  and `S[b]`'s 3x3:
  - rotation is taken from Gram–Schmidt-orthonormalised columns, by slerp;
  - column lengths lerp;
  - translation lerps.

  This is exact without shear and approximate with shear, only during the fade.
- **Inertialization** (Unreal 5, after Bollo, GDC 2018) and **dead blending** (Holden, 2023) need
  per-bone history, about 24 MB at 10k foxes. They are a later upgrade if fades look wrong.
- **Segments and clips are evaluated at the frame's fractional local time** (§5). There is no
  previous/current pair to interpolate. The only prev/current interpolation left is the unit's
  own transform (`Position`, `Orientation`).

## 10. Prior art checked

### 10.1 Recoil (`rts/Sim/Units/Scripts`)

- **`UnitScript.cpp` `AddAnim`:**
  - A same-type anim on the same piece and axis is overwritten in place (`dest`, `speed`, `accel`,
    `done = false`) with no `AnimFinished`. Its comment says: "threads blocking on turn
    completion will now wait for this new turn instead".
  - A conflicting type (Turn vs Spin) goes through `RemoveAnim`, which calls `AnimFinished` if the
    entry `hasWaiting`.
  - `TickAllAnims` erases every done anim, waited on or not.
- **`CobEngine.cpp`:** `TickRunningThreads` runs every running thread in a frame. Then
  `WakeSleepingThreads` runs the sleepers that are due. A thread started or woken during frame N
  first runs in N+1, and a thread never runs twice in a frame.

### 10.2 The pop when custom animation takes a clip-driven bone

The weighted override with a fade (§9.4) is the common approach.

### 10.3 Blender's glTF exporter (tested with Blender 5.3)

The test used a 4-bone chain (hip → spine → neck → head) and an action "Bark" keying neck and head
rotation only.

| Setting | What Bark exports |
|---|---|
| defaults ("Force Keeping Channels for Bones" on) | **12 channels**: T/R/S on all 4 bones. The 10 unkeyed tracks are 2-key STEP tracks at rest. |
| **"Force Keeping Channels for Bones" off** (`export_optimize_animation_keep_anim_armature = False`) | **`neck:R, head:R` only**, linear. A bone keyed to hold a constant non-rest pose is kept (2-key STEP). |
| "Always Sample Animations" off | neck:R, head:R, but as raw CUBICSPLINE |

The rule for authors: untick **"Force Keeping Channels for Bones"**. The cook does no filtering of
its own (§3.2).

The three animated models in the repository: the fox's Survey, Walk and Run each key 20 of 24
joints (rotation, plus translation on `b_Hip_01`). Khronos' SimpleSkin keys 1 of 2 joints.
BoxAnimated animates 2 rigid nodes with no skin.

## 11. Hierarchy across sim and render

**Parent links are real hierarchy on both sides. No component duplicates the parent (no
`BoneOf`).**

- **Sim:** `ae_abi` and `ae-sdk` expose `spawn_child`, `set_parent`, `parent` and children
  iteration. Plain despawn cascades. Today the sim uses no `ae_ecs` hierarchies
  (AE_ECS.md: "Unused by the sim: … hierarchies").
- **Render world:** gets the same parent links. Today `ae_ecs` states: "streamed segments and
  `commit` do not carry parent links" (`ae_ecs/README.md`, Hierarchies).
- **To fix, one of two ways, chosen at implementation:**
  - `ae_ecs` carries parent links in segments and `commit` (a change in the `ae_ecs` repository,
    then a submodule bump here); or
  - the streamer replays parent changes into the render world's forest.

  Either way the client module reads a row's parent and children through `ae_world` imports, as a
  hierarchy query, not as a copied column or component.
- **Streaming:** a bone row reaches the render world only with its unit, at its unit's view level
  (`games/skirmish/src/view.rs`). An enemy's custom bones are hidden exactly when the enemy is.

## 12. GPU data (`client/skirmish`)

### 12.1 The clip table

One SSBO per loaded model set, laid out as GPU-search's `inline` layout, the fastest in cache:

- **A directory** of `uvec2(offset, count)` per (model, clip, bone), with `count = 0` for no
  track.
- **Each track** is a block: `[count floats of key times, padded to 48 B][count × Key]`.
- **One padding record between tracks** breaks power-of-two strides. GPU-search measured that
  stride aliasing halves throughput.
- **Lookup** is a binary search over the time block. It won from 8–16 keys up in every layout.
  Then two `Key` reads and an interpolation. Each `Key` also carries its time, so the
  interpolation doesn't re-read the block.

The client module packs this from the model API (§4). The GPU layout is scene code.

### 12.2 Per-unit data, uploaded only on change

- the layer records (§6);
- a `bone → custom record` table: a `u16` per bone, `0xFFFF` = none. It is re-uploaded only when
  the unit's set of custom bones changes;
- the custom channel records (§7).

The client module finds what changed and uploads it. Idle units and running closed-form segments
cost no bytes.

### 12.3 Per frame

- **Uniforms:** `now_frame` (u32), `frac` and `frame_seconds`.
- **Order:**
  1. Cull every view (the main view and each shadow cascade) with rest-pose bounds.
  2. Compact the units drawn by any view into one list.
  3. Run an indirect pose dispatch over that list.
  4. Draw.

  Today the pose runs before the cull, over every posed unit (`client/skirmish/src/units.rs`,
  `record_pose`). The `POSE_MANUAL` bounds case in the cull goes away.
- **Pose LOD** is not part of this design.

## 13. What is removed and what changes

Removed:
- **`crates/ae_services/src/anim.rs`** (`host(anim)`, `AnimPlugin`, the ticker, `anim:dir_in`,
  `anim:bounds`), and its tests and bench (`crates/ae_services/tests/anim.rs`,
  `crates/ae_bench/src/suites/anim.rs`).
- **`ae_model::anim`** (`Rig`, the 60 Hz bake, `advance`, `pose`, `bounds`), and the clip sampling
  in `ae_model::pose` (`BAKE_RATE`).
- **`ae_sdk::anim::Anim` and `Bounds`**, and `fox.rig.json`.
- **In `client/skirmish`:** the `Poser` and its two-record tables (`src/feed.rs`), and
  `units_anim_writes.comp`. `units_pose.comp` is rewritten.

Changed:
- **`ae_gltf` / `ae-tool model convert`:** unified tracks, Step and cubic handling, rigid-part
  skinning. `.aemodel` gets a format bump.
- **`ae_sdk::aim`:** `bone_world` is rewritten over the model API and bone entities.
- **`ae_sdk::script`:** the waits return bool, `sleep(ms)` is the only sleep, and `sleep_ticks`
  and `next_tick` are removed (callers such as `games/coro` are ported).
- **`games/skirmish`:** ported (`play` on layer 0, head turns, `bone_world` of the chest for aiming).
- **Other users of the current types** (from a grep): `bins/ae-client` (`models.rs`, `sim.rs`,
  `hud.rs`, `play.rs`, `main.rs`), `bins/ae-headless/src/setup.rs`, `crates/ae_abi`,
  `crates/ae_render/src/{models,units}.rs`, `crates/ae_model/src/tests.rs`,
  `crates/ae_gltf/tests/khronos.rs`, `crates/ae_nav/src/bin/navbench.rs` and the
  `crates/ae_services/tests` files that set up `AnimPlugin`. `archive/` was not built and was
  left alone (it has since been removed).

**One atomic change.** There is no intermediate step that keeps the old path alive to pass tests.
Digests change on purpose (sim behaviour changes) and are re-pinned.

## 14. Tests

- **Loader:**
  - T/R/S time unification and presence bits;
  - Step duplicates;
  - the cubic → linear error bound at the default tolerances;
  - rigid-part cooking (BoxAnimated);
  - the Khronos models.
- **`ae-sdk`:**
  - segment values at frames;
  - end frames for any frame length;
  - retargeting, spin and spin-down;
  - `bone_world` chains with non-uniform scale.
- **Sim:**
  - wait results (completed, superseded by the same type, conflicting type, release, despawn);
  - same-frame conflicts resolved by merge order;
  - digests equal at worker counts 1–8 and in dev and release.
- **GPU:** one test comparing `units_pose` with a test-only CPU reference pose in the client
  module's host tests, within a tolerance. It covers the custom-bone override (§9.3) and a fade.

## 15. Not built yet

- masks or bone subsets for layers
- client-only layers
- inertialization or dead blending
- pose LOD
- on-demand CPU clip sampling, exact clip-driven queries and posed bounds
- tighter vertex packing for rigid parts

## 16. Left to the implementer

- **Parent links on the render side:** `ae_ecs` carrying them, or the streamer replaying them
  (§11).
- **The exact packing** of the layer, channel and per-unit GPU records (the fields are fixed
  above).
- **The `ε` of Step duplicates** and the convert flag names.
- **Where `frame_seconds` comes from** for guests and the client module, while the sim itself still
  runs at a fixed rate. Animation code must take it as a parameter, not a constant.

## 17. As built

Where the code is:

| Part | Code |
|---|---|
| Unified tracks, presence bits, Step and cubic cooking | `crates/ae_gltf`, `crates/ae_model` (`Track`, `Key`) |
| The model API's encoding (sim and client) | `crates/ae_model/src/api.rs`; the sim's `ModelPlugin` (`crates/ae_services/src/model.rs`), the client's `ae_model` imports (`crates/ae_render/src/module.rs`, `ae-render-sdk`'s `model`) |
| Layers, bone entities, commands, apply and reap, closed forms, `bone_world` | `sdk/ae-sdk/src/anim/` (`mod.rs`, `apply.rs`, `motion.rs`, `math.rs`), `sdk/ae-sdk/src/aim.rs` |
| Waits (`AnimFinished` is the callin `callin::ANIM_FINISHED`) | `sdk/ae-sdk/src/script.rs` |
| Skirmish's systems (`animate`, `bones`, `view_bones`) | `games/skirmish/src/lib.rs`, `games/skirmish/src/view.rs` |
| Parent links in the render world | the streamer (`crates/ae_sim/src/imports.rs`, `ae_stream_submit`) looks up each streamed row's sim parent; `ae_store::render::Frame::link` applies them at publish; `View::parents`/`children` and the `ae_world` imports read them |
| GPU layouts, clip table packer, CPU reference | `client/skirmish/src/pose.rs` |
| Per-unit uploads | `client/skirmish/src/feed.rs` |
| Pose queue and pass | `client/skirmish/src/units.rs`, `shaders/units_models.glsl` (`queuePose`), `shaders/units_pose.comp` |

Where it differs from the design, or fills in what §16 left open:

- **Parent links (§11):** the streamer replays them, as links collected per frame; `ae_ecs` does
  not carry links in segments.
- **Frame seconds (§16):** the sim's guests take `ae_sdk::tick_hz()`; the client module takes the
  engine's `units.tick_hz` setting (`UnitsSetup::tick_hz`).
- **Rigid parts (§3.4):** a piece keeps its vertices in its node's space with an identity inverse
  bind. The palette entry is the same.
- **Released bones:** a command to a released bone whose fade has not ended takes it back, starting
  from its held channels. Once the fade has ended, the command spawns a new bone entity. Until
  `reap` despawns the old one, the bone map and `Bones::find` take the live record over the
  released one. In a synced chain (`bone_world` and the GPU's `S`), a released ancestor counts as
  at rest. The released bone itself fades from its held channels back to the clips.
- **Lookups in the sim:** `Bones::of` reads a unit's bones from the host once per system call
  (a call sees its layer's start throughout) and shares them (`Rc<Bones>`), in one of 8 buffers
  per worker refilled in place (no allocation); `rest` and the chains (`rest_chain`) ask the
  model API once per worker for the run. Both caches sit behind a
  per-instance pointer: a `thread_local!` with a destructor never returns on
  `wasm32-wasip1-threads`, and what they hold is allocated off a script's poll arena
  (`script::off_arena`), since it outlives the poll.
- **Model API (§4):** `query` only. Names are not looked up through the imports. The client
  module needs only numbers.
- **The clip table (§12.1):**
  - It starts with a directory of each unit class's model block.
  - A model block holds its rest TRS per bone, its clips' durations, the `(first word, keys |
    presence << 24)` directory per (clip, bone), then the tracks in the inline layout.
  - It is packed once per declare, from the model API.
- **Per-unit data (§12.2):**
  - A posed unit's slot holds its four layers (2 cells each) and its bone map (a `u16` per bone).
  - Custom records (16 cells each) live in a pool after the slots, sized at 2 per unit of
    capacity. A bone the pool cannot hold is drawn clip-driven.
  - Each channel's speed profile is solved on the CPU at upload (`motion::Plan`); the GPU evaluates
    only `Plan::at` and a spin's modulo.
  - The module keeps a mirror of the table and uploads the cells that changed, through the scatter
    pass that was already there (`units_anim_writes.comp` is kept).
  - A unit with no clip on any layer and no custom bone is not posed.
- **Per frame (§12.3):**
  - Every view's append queues the row for the pose, once: the camera's, the water overlay's, the
    reflection's (in the camera's cull) and each shadow cascade's (in `shadow pages`, now declared
    before the pose).
  - The queue counts the indirect dispatch's groups as rows are added, so there is no compaction
    pass.
  - A row whose class has model lights is queued whether or not a view draws it (`POSE_ALWAYS` in
    its `pose` attribute), because the lights pass reads its joints.
  - The lights pass now runs after the pose.
  - The turned-joint cull sphere is gone. A model with clips is still culled with the sphere that
    covers its clip frames (`ae_render::models`), not only its rest bounds.
- **Tests (§14):**
  - The GPU test is `units_pose_matches_the_cpu_reference` in `crates/ae_render/tests/skirmish.rs`.
    It probes the palette, the animation table, the clip table, the rows and the instances, and
    runs the reference on them. Two Foxes, a layer crossfade, and custom heads fully and half faded
    in all match within 1e-3 relative; measured 5.4e-5.
  - The module's host tests (`client/skirmish/src/pose_tests.rs`) tie the reference to the Fox's
    keys, to the sim's synced chain and to `Segment::distance`.
