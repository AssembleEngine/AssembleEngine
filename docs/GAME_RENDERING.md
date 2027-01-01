# Drawing a game's scene

A game draws its own scene. It says which passes a frame has and what each of them reads and writes; the
engine works out the order, the synchronisation and the memory, and runs them on Vulkan 1.3. This page
explains how that works, builds a small renderer from nothing, and shows the graph of a real one.

You need some GPU knowledge: what a texture, a shader, a draw call and a compute dispatch are. You do not
need Vulkan barriers, layouts or descriptor sets, because you never write them.

- [The boundary](#the-boundary): what the engine does, what the game does
- [The frame graph](#the-frame-graph): the idea
- [Resources](#resources): images and buffers, and how long they live
- [Passes](#passes): what they declare, what they record
- [From declaration to frame](#from-declaration-to-frame): order, barriers, memory, skipping
- [A complete renderer](#a-complete-renderer): three passes that draw a map, every file
- [The graph of a real game](#the-graph-of-a-real-game): Skirmish's 61 passes, and how to look at yours
- [Drawing units](#drawing-units)
- [When it goes wrong](#when-it-goes-wrong)

## The boundary

The renderer is Rust compiled to WebAssembly: the game's **client module**, which also holds its HUD
([game-ui.md](game-ui.md)). It never calls Vulkan. It hands the engine a description of the frame once, and a
list of commands every frame.

| The engine | The game |
|---|---|
| The window, the GPU device, the swapchain, frames in flight | Which passes there are, and what each draws |
| Orders the passes, places barriers, allocates memory | Its shaders and pipelines |
| Checks the module's commands and records them | Its images and buffers |
| Loads models and textures, makes mipmaps | Terrain, units, shadows, water, particles, lights, sky |
| Keeps the map's heights on the GPU, terrain edits included | Exposure, bloom, tone mapping |
| Draws the HUD, encodes for the display, presents | |

The engine has no pass that draws terrain, a unit or a shadow. Everything in the right column is yours to do
differently, or not at all.

### The passes the engine adds

Your graph ends by writing an image named `display`. The engine appends its own passes after it, in the same
graph:

| Pass | When | What it does |
|---|---|---|
| `upscale` or `downscale` | With a render scale (`--render-scale`) | Brings `display` to the window's size. Your passes ran at the smaller or larger size |
| `sharpen` | With `--sharpen` | Sharpens it |
| `encode` | Always | Converts to what the display takes: sRGB, HDR10 or scRGB |
| `ui` | In the client | Draws the HUD. In HDR it comes before `encode`, else after |
| `present` | In a window | Hands the image to the window system |
| `copy`, `host read` | For a capture, in place of `present` | Bring the image back to the CPU |

You write `display` in linear light, where 1.0 is the white of a page; brighter values are highlights an
HDR display can show. That one image serves every kind of display.

One more thing happens outside the graph: when the terrain changed, the engine copies the new heights to the
GPU before your first pass.

## The frame graph

A frame is a list of **passes**. A pass is one step of GPU work: fill a texture with a compute shader, draw all
units into the scene, blur an image. Passes hand their results on in **resources**, which are images and buffers.

Draw the passes as boxes and an arrow wherever one uses what another wrote, and you have the **frame graph**
(also called a render graph). This is the one of the small renderer [further down](#a-complete-renderer):

![slopes, then ground, then tonemap; then encode, ui and present, added by the engine](readme/render-graph-ground.svg)

`slopes` computes how steep the ground is and writes that into an image, `ground.slopes`. `ground` reads it and
draws the map into `scene`. `tonemap` turns `scene` into `display`. The rest is the engine's.

You never draw the arrows. Each pass declares what it reads and writes, and the engine derives them. From the
arrows it knows:

- **the order**: `ground` has to come after `slopes`;
- **the barriers**: the GPU must have finished writing `ground.slopes`, and put it in a form a shader can
  sample, before `ground` starts;
- **the memory**: `scene` is needed from `ground` to `tonemap`, so another image can have its memory
  afterwards.

Done by hand, those three are where most Vulkan bugs live, and every new pass means going over the old ones.
Here a new feature declares its own passes, and the rest of the frame adapts.

## Resources

A resource has a name, a description and a **class**, which says who fills it and how long its contents last:

| Class | Its contents | For |
|---|---|---|
| `Transient` | Last for one frame. Memory may be shared with other transients | The scene's colour, depth, blur steps |
| `State` | Stay from frame to frame. Zero at first | Particles, baked maps, exposure |
| `Upload` | Written by your Rust code each frame. Buffers only | The camera, lists of lights or units |
| `Engine` | Given by the engine, read-only | The map's heights, models |

They are declared on the graph `g`. These lines are from the complete renderer below:

```rust
// The engine's: only the name is needed.
let heights = g.engine_image("engine.ground.heights");

// Name, description (format, width, height, uses), class.
let scene = g.image(
    "scene",
    ImageSpec::color_2d(vk::FORMAT_R16G16B16A16_SFLOAT, w, h, vk::USAGE_COLOR_ATTACHMENT | vk::USAGE_SAMPLED),
    Class::Transient,
);

// Name, size in bytes, uses, class.
let camera = g.buffer("camera", 80, vk::BUFFER_UNIFORM, Class::Upload);
```

The *uses* list everything any pass will do with the resource; using it in another way is an error. What comes
back is a small id, which passes and callbacks use to name the resource. The names have to be unique. They
appear in error messages, in profiles and in the graph's picture.

Two classes have a rule to remember:

- **`State`** is kept as long as its name and description stay the same, also when the window's size changes.
  When one is new, the frame carries the flag `FRAME_STATE_FRESH`: fill it again.
- **`Upload`** has one copy per frame in flight, so that you never write what the GPU is still reading. A
  write reaches this frame's copy only. Write the whole buffer every frame, or repeat each change
  `env.frames` frames in a row.

### What the engine offers

| Inputs | What they are | There when |
|---|---|---|
| `engine.ground.heights`, `engine.ground.materials` | The map: a height for each corner, a material for each cell | Always |
| `engine.tileset.albedo`, `.normals`, `.noise`, `.table` | The ground's textures | Always |
| `engine.ground.tint` | The map's own colours, one texture over all of it | When the map has them (`ground.tint=1`) |
| `engine.models.vertices`, `.indices`, `.materials`, `.commands`, and others | All models of the game, in shared buffers | With units |
| `engine.vision` | What the player sees and has seen | When one player's view is shown |
| `engine.decals.atlas`, `.normals`, and others | Scorch marks and craters | With decals |
| `engine.water.caustics`, `.foam`, `.ripples`, and others | Textures for water | On a map with water |

The sizes that go with them come as text, one `key=value` a line, which `declare` reads with
`env.setting("ground.cells")`. The player's options arrive the same way, and so does anything you pass to the
client as `--set KEY=VALUE`. Those a player should find in the menu are declared with
`ae_render_sdk::settings!` ([game-ui.md](game-ui.md) § The menu) and read with `env.get`.

A texture of your own is an *asset*: `g.asset(..)` takes a directory of KTX2 files in the game's content, which
become the layers of one texture array, and `g.texels(..)` a texture computed in Rust. Both are read-only and
always ready, so they are no part of the graph.

## Passes

A pass has a kind, a name, the resources it uses and a callback. Again from the complete renderer:

```rust
g.add_pass(
    Pass::raster("ground")                          // the kind and the name
        .color_clear(scene, [0.45, 0.6, 0.8, 1.0])  // draws into scene, cleared to a sky colour
        .depth_clear(depth, 0.0)                    // depth-tested, cleared to "far"
        .uniform(camera, ShaderStage::Vertex)       // the vertex shader reads the camera,
        .sampled(heights, ShaderStage::Vertex)      // the heights
        .sampled(slopes, ShaderStage::Vertex)       // and what the slopes pass wrote
        .executes(|m: &mut Ground, r| m.record_ground(r)),
);
```

`ShaderStage` says which shader touches the resource: `Vertex`, `Fragment`, `Graphics` (both) or `Compute`.
Depth runs from 1 near the camera to 0 far away, so "far" is 0 and the nearer surface has the greater value.

The three kinds:

| Kind | Its callback may |
|---|---|
| `Pass::raster` | Draw |
| `Pass::compute` | Dispatch compute shaders; fill and copy buffers it writes |
| `Pass::transfer` | Fill and copy buffers, clear images |

What a pass can declare:

| | Reads | Writes |
|---|---|---|
| Images | `sampled`, `image_read`, `depth_read` | `color`, `color_clear`, `depth`, `depth_clear`, `image_write`, `image_read_write` |
| Buffers | `uniform`, `read`, `vertex`, `index`, `indirect` | `write`, `read_write` |
| Either | `transfer_src` | `transfer_dst` |

`color` and `depth` also take what to do with the old contents: `LoadOp::Load` draws on top of them,
`LoadOp::DontCare` says every pixel will be overwritten. A pass names each resource once: one that is both read
and written takes a `read_write` form.

### The callback

The callback runs every frame. Its first argument is your module's state, the second a recorder `r` that
collects commands: `bind` a pipeline, `push` its parameters, then `draw` or `dispatch`, or one of their
indirect forms, whose counts a compute pass wrote on the GPU.

Shaders find their resources by number. All images, samplers and buffers sit in one big table on the GPU, and
`r.sampled(image)`, `r.uniform(buffer)` and so on give a resource's place in it. You pass those numbers in the
**push block**: 128 bytes that go along with the draw, with room for eight words of your own, sixteen image
numbers and eight sampler numbers. On the shader's side, `bindless.glsl` from the SDK reads them back.

> [!IMPORTANT]
> The engine cannot see which numbers a shader follows. Reading an image the pass did not declare is not
> reported, but there is no arrow for it, so it may be read before it is written. Declare everything a shader
> touches.

### One pass or several steps

A callback may dispatch more than once. So work in stages, where each stage uses the result of the one before,
can be several passes or several steps inside one compute pass. **Start with separate passes**: the engine then
orders them and places the barriers. Put the steps in one pass when the graph has nothing to gain from
seeing them apart.

| Make them separate passes when | Because |
|---|---|
| One computes and the next draws | A pass is of one kind |
| The next one samples an image the first wrote, or uses it as a colour or depth image | A pass uses each resource in one way |
| Another pass needs the result in between | The graph can only put a pass before or after another, not in the middle |
| They need different large transients | A transient keeps its memory for the whole pass, so two in one pass can never share |
| You want to see what each costs | The picture and the GPU times are per pass |

| Make them steps of one pass when | Because |
|---|---|
| Their number changes from frame to frame | The list of passes is fixed until the next `declare`; a loop in a callback is not |
| Each works on another part of the same resource, such as the mips of an image | The graph sees a whole image or buffer, not its parts |
| They hand the same few buffers on, and no other pass needs them in between | More passes would only make the graph longer |

The mips of an image are the usual case. The pass declares the image once, as `image_read_write`, and its callback
makes each mip from the larger one before it:

```rust
r.bind(self.halve);
for mip in 1..MIPS {
    if mip > 1 {
        r.barrier(Barrier::compute());   // wait for the mip the last step wrote
    }
    let side = SIDE >> mip;
    push.words = [side, r.storage_image_mip(self.map, mip - 1), r.storage_image_mip(self.map, mip), 0];
    r.push(&push);
    r.dispatch(side.div_ceil(8), side.div_ceil(8), 1);
}
```

**Between steps, the barriers are yours.** The engine places them before a pass, never inside it. Without
one, the GPU may run two dispatches at the same time:

- Put a barrier between two steps if one of them writes something the other reads or writes.
- Leave it out between steps that have nothing like that in common, so that they can overlap.
- `Barrier::compute()` is the usual one. Use `Barrier::compute_to_indirect()` if the next step is a
  `dispatch_indirect` whose counts the last one wrote, and `Barrier::transfer_to_compute()` after a `fill` or `copy`.
- A raster pass takes no barriers, and its draws blend and test depth in the order you record them. If a draw has
  to read what an earlier one drew, that is a second pass.

Skirmish's shadows show both. `shadow pages` decides which parts of the shadow map to draw: up to five steps
(reset, mark, allocate, clear, cull) that hand the same few buffers on, so it is one compute pass. `shadows` then
draws into those parts, so it is a raster pass. `shadow tiles` computes again, from what was drawn, so it is a third.

## From declaration to frame

**`declare` runs rarely**: when the module is loaded, and when the window's size, the display or an option
changes. It returns the whole graph, which the engine checks and turns into a plan:

1. **Arrows.** A pass that reads a resource depends on the last pass declared before it that wrote it (if
   there is none, on the first one after it). One that writes depends on those that used the old
   contents. So where several passes draw into `scene`, they do it in the order you declared them.
2. **Pruning.** Starting from the engine's last pass and from every pass that writes a `State` resource, the
   engine follows the arrows backwards. A pass it never reaches has no effect on anything, and is dropped.
3. **Order.** Any order that respects the arrows is correct. The engine picks one that puts a pass soon
   after those it depends on, so that transients are needed for a short time.
4. **Memory.** Two transients with the same description that are never needed at the same time get the same
   memory. In Skirmish the smoke's colour takes over the memory of the sunlight's tint.

**Every frame**, on the render thread:

1. The HUD handles input.
2. The engine calls your `update`, with the camera, the time and the frame's flags. Here you do the CPU work
   and write the `Upload` buffers. Work that only a new tick needs can be done
   [before the frame](#work-on-a-tick-before-the-frame), on another thread.
3. It calls every pass's callback, in the order of declaration.
4. It goes through the passes in the plan's order. For each it places the barriers that are needed, checks the
   commands against what the pass declared, and records them.
5. It submits the frame.

A pass whose callback recorded nothing is **skipped** in that frame, unless it clears something. That is how
you switch work off: return early. A bake that is needed once, a reflection with no water in view or an empty
particle system then costs nothing on the GPU, and the plan stays as it is.

## A complete renderer

This one draws the ground of any map: three passes, with one resource of each class. It is a real module; these
are all its files. Make a directory `client/ground` in the repository.

![The renderer below on Skirmish's Mesas map](readme/render-ground.jpg)

`client/ground/Cargo.toml`. The crate has to be called `ae_client_` and the directory's name:

```toml
[package]
name = "ae_client_ground"
version = "0.0.1"
edition = "2024"

[lib]
crate-type = ["cdylib"]

[dependencies]
ae-render-sdk = { path = "../../sdk/ae-render-sdk" }

[build-dependencies]
ae-render-sdk = { path = "../../sdk/ae-render-sdk" }

[profile.release]
panic = "abort"

[workspace]
```

`client/ground/build.rs` compiles every shader in `shaders/` with `glslc`:

```rust
fn main() {
    ae_render_sdk::build::Shaders::new("shaders").compile();
}
```

### The module

`client/ground/src/lib.rs` starts with what the callbacks will need: the ids of the resources and pipelines,
and a few numbers about the map.

```rust
//! Draws the map's ground: three passes.

use ae_render_sdk::abi::table::vk as state;
use ae_render_sdk::scene::*;
use ae_render_sdk::{spirv, vk};

/// What the callbacks need every frame.
struct Ground {
    heights: ImageId,
    slopes: ImageId,
    scene: ImageId,
    camera: BufferId,
    bake: PipelineId,
    draw: PipelineId,
    tonemap: PipelineId,
    nearest: SamplerId,
    /// The map in cells, and metres a cell.
    cells: [u32; 2],
    cell: f32,
    /// World height = texel * height[0] + height[1].
    height: [f32; 2],
    /// Bake the slopes this frame.
    stale: bool,
}
```

`declare` builds the graph. First the resources, as [above](#resources). `env` has the size to draw at and the
settings; without a map there is nothing to draw, so the `?` declines.

```rust
impl SceneModule for Ground {
    fn declare(env: &Env, g: &mut Graph<Self>, _previous: Option<Self>) -> Option<Self> {
        let (w, h) = (env.width, env.height);
        let cells = pair(env.setting("ground.cells")?)?;
        let height = pair(env.setting("ground.height")?)?;

        // 1. The resources.
        let heights = g.engine_image("engine.ground.heights");
        let slopes = g.image(
            "ground.slopes",
            ImageSpec::color_2d(
                vk::FORMAT_R16G16_SFLOAT,
                cells[0] + 1,
                cells[1] + 1,
                vk::USAGE_STORAGE | vk::USAGE_SAMPLED,
            ),
            Class::State,
        );
        let camera = g.buffer("camera", 80, vk::BUFFER_UNIFORM, Class::Upload);
        let target = vk::USAGE_COLOR_ATTACHMENT | vk::USAGE_SAMPLED;
        let scene = g.image(
            "scene",
            ImageSpec::color_2d(vk::FORMAT_R16G16B16A16_SFLOAT, w, h, target),
            Class::Transient,
        );
        let depth = g.image(
            "depth",
            ImageSpec::depth_2d(vk::FORMAT_D32_SFLOAT, w, h, vk::USAGE_DEPTH_STENCIL_ATTACHMENT),
            Class::Transient,
        );
        let display = g.image(DISPLAY_NAME, display_spec(w, h), Class::Transient);
```

The slopes are `State` because they change only when the ground does: baked once, then kept. The buffer's
80 bytes are a 4×4 matrix (64) and four numbers (16).

Then the pipelines. A pipeline is a shader with its fixed settings; `spirv!` embeds what `build.rs` compiled.

```rust
        // 2. The pipelines.
        let bake = g.pipeline(&Pipeline::Compute {
            name: "slopes",
            code: spirv!("slopes.comp"),
            flags: 0,
            spec: Vec::new(),
        });
        let raster = |g: &mut Graph<Self>, name, vertex, fragment, depth| {
            g.pipeline(&Pipeline::Graphics {
                name,
                vertex,
                fragment,
                topology: state::TOPOLOGY_TRIANGLE_LIST,
                polygon: state::POLYGON_FILL,
                cull: state::CULL_NONE,
                depth,
                colors: vec![ColorTarget::new(vk::FORMAT_R16G16B16A16_SFLOAT, Blend::Off)],
                flags: 0,
                extra: Extra::default(),
            })
        };
        let nearer = DepthTarget {
            format: vk::FORMAT_D32_SFLOAT,
            test: true,
            write: true,
            compare: state::COMPARE_GREATER,
        };
        let draw = raster(g, "ground", spirv!("ground.vert"), spirv!("ground.frag"), Some(nearer));
        let tonemap = raster(g, "tonemap", spirv!("fullscreen.vert"), spirv!("tonemap.frag"), None);
        let nearest = g.sampler(&Sampler::nearest(state::ADDRESS_CLAMP_TO_EDGE));
```

- `polygon`, `cull`: filled triangles, both sides drawn.
- `depth`: `None` for no depth buffer; `nearer` draws a pixel if it is nearer than what is there.
- `colors`: the format of each image drawn into, and how to blend. They have to match the pass's images.
- `flags`, `spec`, `extra`: rarer options, such as depth bias and shader constants. None here.

Then the passes, and the state that the callbacks get:

```rust
        // 3. The passes.
        g.add_pass(
            Pass::compute("slopes")
                .sampled(heights, ShaderStage::Compute)
                .image_write(slopes, ShaderStage::Compute)
                .executes(|m: &mut Ground, r| m.record_slopes(r)),
        );
        g.add_pass(
            Pass::raster("ground")
                .color_clear(scene, [0.45, 0.6, 0.8, 1.0])
                .depth_clear(depth, 0.0)
                .uniform(camera, ShaderStage::Vertex)
                .sampled(heights, ShaderStage::Vertex)
                .sampled(slopes, ShaderStage::Vertex)
                .executes(|m: &mut Ground, r| m.record_ground(r)),
        );
        g.add_pass(
            Pass::raster("tonemap")
                .sampled(scene, ShaderStage::Fragment)
                .color(display, LoadOp::DontCare)
                .executes(|m: &mut Ground, r| m.record_tonemap(r)),
        );

        Some(Ground {
            heights,
            slopes,
            scene,
            camera,
            bake,
            draw,
            tonemap,
            nearest,
            cells,
            cell: env.setting_or("ground.cell", 1.0),
            height,
            stale: false,
        })
    }
```

`update` runs at the start of every frame. It writes the camera into the `Upload` buffer (the matrix at byte 0,
the map's numbers at byte 64), and decides whether the slopes have to be baked:

```rust
    fn update(&mut self, frame: &FrameData, _ix: &Indices<'_>, uploads: &mut Uploads) {
        uploads.write_pod(self.camera, 0, &frame.view_proj);
        uploads.write_pod(self.camera, 64, &[self.cell, self.height[0], self.height[1], 0.0]);
        self.stale = frame.flags & (FRAME_STATE_FRESH | FRAME_GROUND_CHANGED) != 0;
    }
}
```

Last, the callbacks. Each fills a push block, binds its pipeline and draws or dispatches:

```rust
impl Ground {
    fn record_slopes(&self, r: &mut Recorder<'_>) {
        if !self.stale {
            return; // nothing recorded: the engine leaves the pass out
        }
        let mut push = Push::default();
        push.word(0, r.storage_image(self.slopes))
            .word(1, (self.height[0] / (2.0 * self.cell)).to_bits())
            .image(0, r.sampled(self.heights))
            .sampler(0, r.sampler(self.nearest));
        r.bind(self.bake);
        r.push(&push);
        r.dispatch((self.cells[0] + 1).div_ceil(8), (self.cells[1] + 1).div_ceil(8), 1);
    }

    fn record_ground(&self, r: &mut Recorder<'_>) {
        let mut push = Push::default();
        push.word(0, r.uniform(self.camera))
            .word(1, self.cells[0])
            .image(0, r.sampled(self.heights))
            .image(1, r.sampled(self.slopes))
            .sampler(0, r.sampler(self.nearest));
        r.bind(self.draw);
        r.push(&push);
        r.draw(self.cells[0] * self.cells[1] * 6, 1);
    }

    fn record_tonemap(&self, r: &mut Recorder<'_>) {
        let mut push = Push::default();
        push.image(0, r.sampled(self.scene)).sampler(0, r.sampler(self.nearest));
        r.bind(self.tonemap);
        r.push(&push);
        r.draw(3, 1);
    }
}

/// `"512,256"` as `[512, 256]`.
fn pair<T: std::str::FromStr>(text: &str) -> Option<[T; 2]> {
    let (a, b) = text.split_once(',')?;
    Some([a.parse().ok()?, b.parse().ok()?])
}

ae_render_sdk::scene_module!(Ground);
```

- `word(0, ..)` is the first of the pass's own eight words, `image(0, ..)` the first image number,
  `sampler(0, ..)` the first sampler number. A float goes in as its bits.
- `dispatch` counts groups of 8×8 texels, the size `slopes.comp` declares, hence `div_ceil(8)`.
- `draw(vertices, instances)`: six vertices, so two triangles, for every cell of the map. There is no vertex
  buffer: the vertex shader works out the corner from the vertex's number. The tonemap's three are one triangle
  that covers the screen.
- `scene_module!` exports the module's functions to the engine.

### The shaders

All in `client/ground/shaders/`. `ae.words.x` is word 0, `ae.words.y` word 1, and `AE_S2D(0, 0)` means image 0
with sampler 0.

`slopes.comp`:

```glsl
#version 460
#include "bindless.glsl"
layout(local_size_x = 8, local_size_y = 8) in;
layout(rg16f, set = AE_BINDLESS_SET, binding = AE_STORAGE_IMAGES) uniform writeonly image2D slopes[];

float height(ivec2 at) {
    ivec2 last = textureSize(AE_S2D(0, 0), 0) - 1;
    return texelFetch(AE_S2D(0, 0), clamp(at, ivec2(0), last), 0).r;
}

void main() {
    ivec2 at = ivec2(gl_GlobalInvocationID.xy);
    float x = height(at + ivec2(1, 0)) - height(at - ivec2(1, 0));
    float z = height(at + ivec2(0, 1)) - height(at - ivec2(0, 1));
    float scale = uintBitsToFloat(ae.words.y);
    imageStore(slopes[ae.words.x], at, vec4(x * scale, z * scale, 0.0, 0.0));
}
```

`ground.vert`:

```glsl
#version 460
#include "bindless.glsl"
layout(std140, set = AE_BINDLESS_SET, binding = AE_UNIFORM_BLOCKS) uniform Camera {
    mat4 view_proj;
    vec4 ground; // metres a cell, height scale, height offset
} cameras[];
layout(location = 0) out vec3 normal;

const ivec2 CORNERS[6] = ivec2[](ivec2(0, 0), ivec2(0, 1), ivec2(1, 0), ivec2(1, 0), ivec2(0, 1), ivec2(1, 1));

void main() {
    int cell = gl_VertexIndex / 6;
    int across = int(ae.words.y);
    ivec2 at = ivec2(cell % across, cell / across) + CORNERS[gl_VertexIndex % 6];
    vec4 ground = cameras[ae.words.x].ground;
    float y = texelFetch(AE_S2D(0, 0), at, 0).r * ground.y + ground.z;
    vec2 slope = texelFetch(AE_S2D(1, 0), at, 0).rg;
    normal = vec3(-slope.x, 1.0, -slope.y);
    gl_Position = cameras[ae.words.x].view_proj * vec4(at.x * ground.x, y, at.y * ground.x, 1.0);
}
```

`ground.frag`:

```glsl
#version 460
layout(location = 0) in vec3 normal;
layout(location = 0) out vec4 color;

void main() {
    vec3 n = normalize(normal);
    float sun = max(dot(n, normalize(vec3(0.5, 0.7, 0.3))), 0.0);
    vec3 base = mix(vec3(0.45, 0.3, 0.2), vec3(0.6, 0.5, 0.35), smoothstep(0.6, 0.9, n.y));
    color = vec4(base * (0.15 + 1.2 * sun), 1.0);
}
```

`fullscreen.vert`:

```glsl
#version 460
// One triangle that covers the target.
void main() {
    vec2 at = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
    gl_Position = vec4(at * 2.0 - 1.0, 0.0, 1.0);
}
```

`tonemap.frag` brings any brightness below 1:

```glsl
#version 460
#include "bindless.glsl"
layout(location = 0) out vec4 color;

void main() {
    vec3 light = texelFetch(AE_S2D(0, 0), ivec2(gl_FragCoord.xy), 0).rgb;
    color = vec4(light / (1.0 + light), 1.0);
}
```

### Run it

```sh
cargo game ground
cargo run --release --bin ae-client -- --client-module ground --units 0
```

`cargo game ground` compiles the module, and the client draws the map with it. Leave the client open, run
`cargo game ground --watch` in another terminal and edit a shader or `lib.rs`: the module is built again and the
client swaps it in. If it does not compile, the running one stays.

A game's own module needs no option: the client takes `client/<name of the game>`.

### Add a pass

To add mist in the valleys, for example, you would:

1. give `depth` the use `vk::USAGE_SAMPLED` as well, so that a shader can read it;
2. add a `Pass::raster("mist")` between `ground` and `tonemap`, with `.sampled(depth, ShaderStage::Fragment)`
   and `.color(scene, LoadOp::Load)`;
3. give it a pipeline whose `ColorTarget` blends (`Blend::Straight`), a fragment shader and a callback.

Nothing else changes. The engine sees that `mist` reads the depth `ground` wrote and that `tonemap` now has to
wait for `mist`, and adds the barriers.

## The graph of a real game

This is Skirmish's frame in an SDR window, with units, shadows, particles, decals and the best water. It has 62
passes, of which 59 are the game's. Other options, such as the fog of war, anti-aliasing or HDR, change it:

[![Skirmish's frame graph from the bakes at the top to present at the bottom](readme/render-graph-skirmish.svg)](readme/render-graph-skirmish.svg)

<!-- Made from the golden plan (tests/golden). To make it again, from the repository root:
tred crates/ae_render/tests/golden/skirmish_water_full_volume_present.dot \
  | sed -e 's/rankdir=LR/rankdir=TB; ranksep=0.3; nodesep=0.15/' \
        -e 's/^}$/  subgraph cluster_engine { label="added by the engine"; labeljust=l; style=dashed; color="#7d8896"; fontcolor="#7d8896"; fontname=Helvetica; p59; p60; p61; }\n}/' \
  | dot -Tsvg -Gbgcolor=transparent -Ecolor=#7d8896 -Efontcolor=#7d8896 -Nfontname=Helvetica -Efontname=Helvetica -Efontsize=11 \
  > docs/readme/render-graph-skirmish.svg
(p59, p60 and p61 are encode, ui and present.) -->

- The number is the pass's place in the order the engine chose. Green is compute, blue draws, yellow copies.
- "Conditional" passes are skipped when they record nothing. `ground slopes`, for one, runs at
  the start and after a terrain edit.
- An arrow's label is a resource the two passes share. Only the arrows that decide the order are drawn, 73 of 290:
  if A comes before B and B before C, the one from A to C is left out.

From top to bottom, with the source of each part in [`client/skirmish/src/`](../client/skirmish/src/):

| Part | Passes | Source |
|---|---|---|
| Bakes, run again only when something changed | `hill shadows`, `ground slopes`, `ground pyramid`, `sky bake`, `shore bake` | `hills.rs`, `slopes.rs`, `pyramid.rs`, `sky.rs`, `waves.rs` |
| What is in view, and in what detail | `terrain lod`, `units cull`, `units pose`, `lights` | `terrain.rs`, `units.rs`, `lights.rs` |
| Simulated on the GPU | `water splat` to `water lod`, `particles sim` | `waves.rs`, `particles.rs` |
| Shadows | `shadow pages`, `shadows`, `shadow tiles`, `particle shadows`, `sun mask` | `shadows.rs`, `sun_mask.rs` |
| Which surface each pixel shows | `depth prepass`, `visibility scatter`, `visibility spans` | `visibility.rs` |
| Shading | `terrain`, `units`, `terrain rate fill`, `terrain reshade` | `terrain.rs`, `units.rs`, `visibility.rs` |
| Water | `terrain reflect`, `units reflect`, `water underwater`, `water`, `water volume` | `reflect.rs`, `water.rs` |
| Smoke, fire, beams | `particles bins`, `particles packets`, `particles composite`, `beams` | `particles.rs`, `beams.rs` |
| The finished image | `exposure meter`, `exposure adapt`, `bloom ..`, `tonemap`, `unit icons`, `orders` | `post.rs`, `icons.rs`, `orders.rs` |

[`lib.rs`](../client/skirmish/src/lib.rs) puts them together: its `declare` calls one function per part, and each
returns the resources the next one needs.

### Look at it yourself

The picture's source is a [`.dot` file](../crates/ae_render/tests/golden/skirmish_water_full_volume_present.dot),
a text format of [Graphviz](https://graphviz.org). A test compares it with the code, so it is up to date.
[xdot](https://github.com/jrfonseca/xdot.py) shows such a file in a window you can zoom, and lights up a pass's
arrows under the mouse:

```sh
cargo run --bin ae-tool -- render-graph --out frame.dot       # Skirmish's graph; needs no GPU
cargo run --bin ae-tool -- render-graph ground --out frame.dot # the one of client/ground

xdot frame.dot                # every arrow

tred frame.dot > order.dot    # only the arrows that decide the order; tred comes with Graphviz
xdot order.dot
```

A big graph is long and thin, so it opens as a small strip across the window. Zoom in with the mouse wheel, or
hold Shift and drag a box around the part you want.

The options change what is declared: `--water-quality off`, `--no-shadows`, `--hdr hdr10` and others.
At the end of the file, comments list which resources share memory.

To see how long each pass takes on your GPU, start the client with `AE_RENDER_TRACE=1` and close it after a
while. It leaves a `frame_graph.dot` in the current directory with the average GPU time in each pass's box.

## Drawing units

Units come from the simulation, not from the graph. After each tick the game decides what the player may see, and
those rows arrive in the client module's memory. `update` reads them, usually into an `Upload` buffer. This is
the reading part; `Position` is a component the simulation declared:

```rust
use ae_render_sdk::world;
use ae_sdk::Component; // for Position::ID

if let Some(frame) = world::acquire() {
    for chunk in world::Query::new(&[Position::ID]).chunks() {
        // SAFETY: the type is that of the id above.
        let at = unsafe { chunk.column::<Position>(0) };
        // copy them into the upload; `frame.alpha()` is how far we are between two ticks
    }
}
```

[ecs.md](ecs.md#what-the-client-sees) explains
where these rows come from, and [`feed.rs`](../client/skirmish/src/feed.rs) is how Skirmish reads them.

### Work on a tick before the frame

Most frames show a tick that an earlier frame already took. The frame that takes a new one has all its rows to
read, and with the simulation at full speed nearly every frame is such a frame. A module can do that work ahead,
on a thread of its own. It exports a second function with `scene_ahead!`:

```rust
use ae_render_sdk::world::{self, STORES};
use std::sync::Mutex;

/// What the work makes, one place for each store of the render world.
static MADE: [Mutex<Option<(u64, Vec<[f32; 2]>)>>; STORES] = [const { Mutex::new(None) }; STORES];

fn ahead(tick: u64, _observer: u32) {
    // Reads the rows with `world::Query`, as `update` does. It does not acquire.
    *MADE[world::store()].lock().unwrap() = Some((tick, positions()));
}
ae_render_sdk::scene_ahead!(ahead);

// In `update`:
if let Some(frame) = world::acquire() {
    let made = MADE[world::store()].lock().unwrap().take().filter(|m| m.0 == frame.tick);
    let ahead = made.is_some();
    let at = made.map_or_else(positions, |m| m.1);
    world::go_on(ahead); // the thread may begin the next tick
    // copy `at` into the upload
}
```

- The engine runs `ahead` in a second instance of the module over the same memory. A `static` is shared
  between the two; a `thread_local!` is not, and one whose value has a destructor must not be used there.
- A tick reaches `acquire` only once `ahead` is done with it. Until then frames go on drawing the tick
  before, so nothing waits. The thread works on one tick at a time and takes the newest one next.
- `update` must be able to do the work itself, as above. Captures, benchmarks and the effect editor run without
  the thread, and what it made may not fit any more (Skirmish: the pose table was made again).
- A panic in `ahead` ends the drawing with an error, like one in `update`.

In Skirmish ([`ahead.rs`](../client/skirmish/src/ahead.rs)) the thread reads the units' rows and makes their
instance columns and poses, the HUD's view of them and the movement hum. The icons' groups, the beams and the
uploads are made in the frame.

## When it goes wrong

`ae-tool render-graph <module>` finds the mistakes in a declaration without starting the game. The one-word names
below are what it prints; the client says the same in a sentence.

| Message or symptom | Cause |
|---|---|
| `MissingUsage` | The resource's uses lack what the pass does with it. Add the `vk::USAGE_..` or `vk::BUFFER_..` named |
| `DuplicateIntent` | The pass names a resource twice. Use one form, such as `image_read_write` |
| `UninitializedTransient` | The first pass to use a transient reads it or draws on top of it. Clear it there, or use `LoadOp::DontCare` |
| `Cycle` | Passes wait for each other, often because one reads a resource that a later one writes. Declare the writer first, or split a pass |
| ``the engine has no input `x` `` | A misspelt name, or this scene does not have it (no water on this map) |
| ``the scene graph declares no `display` image`` | The graph has to end in one |
| `recording "tonemap": .. command 2 (..): ..` | A callback did what its kind of pass may not, or named a resource the pass did not declare |
| `pipeline x renders to colours ..; the pass has ..` | The pipeline's `colors` or `depth` differ from the pass's images |
| A pass is missing from the picture | Nothing that reaches the screen or a `State` resource uses what it writes |
| A pass is in the picture but does nothing | Its callback recorded nothing |
| Wrong only sometimes, or on some GPUs | A shader reads something its pass did not declare, or a step inside a pass lacks its [`barrier`](#one-pass-or-several-steps) |

If a change makes `declare` fail, the previous graph goes on running and the message is in the terminal. A refused
command, a panic in `update` or a callback, or one that takes over two seconds ends the drawing with an error.
`AE_VK_VALIDATION=1` turns on Vulkan's own checks.

## Where to look next

- [`scene.rs`](../sdk/ae-render-sdk/src/scene.rs): everything `Graph`, `Pass` and `Recorder` can do.
- [`module.rs`](../crates/ae_render_abi/src/module.rs): the frame's data (`FrameData`), flags and settings.
- [`bindless.glsl`](../sdk/ae-render-sdk/shaders/bindless.glsl): the shader's side.
- [`post.rs`](../client/skirmish/src/post.rs): a short, complete part of Skirmish, from exposure to tone mapping.
- [lighting.md](lighting.md), [water.md](water.md), [tilesets.md](tilesets.md), [models.md](models.md): how
  Skirmish draws each of these.
- [architecture.md](architecture.md): the threads, and the engine's side of the graph.
