# Cross-platform shader probe

Can one shader, written once in GLSL, Slang or WGSL, run on both Vulkan and
Metal with the capabilities the engine's shaders use? The probe is one
compute shader with the same meaning in the three languages
(`shaders/probe.comp`, `shaders/probe.slang`, `shaders/probe.wgsl`).

| Path | Vulkan | Metal |
|---|---|---|
| GLSL | glslc | glslc, then SPIRV-Cross |
| Slang | slangc | slangc |
| WGSL | naga | naga |

`gen` writes every SPIR-V and MSL file (and MSL for the engine's own shaders
through SPIRV-Cross). `vulkan` runs the SPIR-V on Vulkan 1.3 with the
validation layer. `metal/run.swift` compiles the MSL at runtime and runs it
on Metal. `.github/workflows/shader-xplat.yml` runs all of it on push to this
branch.

```sh
cargo run --release --manifest-path tools/shader-xplat/gen/Cargo.toml -- . out
cargo run --release --manifest-path tools/shader-xplat/vulkan/Cargo.toml -- \
    out/glsl/probe.spv out/slang/probe.spv out/wgsl/probe.spv
swiftc -O tools/shader-xplat/metal/run.swift -o run    # macOS
./run argbuf out/glsl/probe.metal main0 argbuf out/slang/probe.metal main_0 naga out/wgsl/probe.metal main_
```

## What the probe does

Set 0 has one array of 1024 per resource type: sampled float images (0),
sampled uint images (1), samplers (2), comparison samplers (3), depth images
(4), r32ui storage images (5), storage buffers (6) and uniform buffers (7).
The 48-byte push block gives each array's base index. One workgroup of 64
invocations; invocation `i` with `k = i & 3` writes 12 words, all with
indices that differ within a subgroup:

| Word | Value | Tests |
|---|---|---|
| 0 | `10 (k + 1)` | sampled image, texel fetch |
| 1 | `100 + k` | uint sampled image |
| 2 | `10 (k + 1)` | separate sampler (`k & 1` picks one of two) |
| 3 | `k >= 2` | comparison sampler on a depth image (ref 0.5, depth `0.2 (k + 1)`, `<=`) |
| 4 | `1000 + k` | uniform buffer |
| 5 | `10000 k + i` | storage buffer |
| 6 | `6 s / 4` | subgroup add (`s` is the subgroup size) |
| 7 | `i % s` | subgroup exclusive add |
| 8 | `s / 4` | subgroup ballot, bit count |
| 9 | `i - i % s` | subgroup min |
| 10 | `s` | subgroup size |
| 11 | `3 i` | specialization constant `K` (WGSL: an override naga resolves) |

Each invocation also adds 1 to a counter buffer (expected 64) and to texel
(0, 0) of storage image `k` (expected 16 each).

On Metal, `argbuf` is one argument buffer at `buffer(0)` whose binding `b`
starts at id `b * 1024` (SPIRV-Cross is told so; Slang's ParameterBlock lays
it out that way), with the push block at `buffer(1)`. `naga` is one buffer of
resource IDs per binding at `buffer(b)`, the push block at `buffer(8)`.

## Differences between the sources

- WGSL cannot alias bindings, so every type has its own binding in all three
  (the engine's `bindless.glsl` aliases the image types on binding 0; the
  engine's real shaders cover that path through SPIRV-Cross).
- Slang: the arrays are fixed-size members of a `ParameterBlock` (unsized
  arrays cannot share one), and `nonuniform()` is a no-op on Metal because
  slangc rejects `NonUniformResourceIndex` for Metal.
- WGSL: buffers are `atomic<u32>` throughout (no aliasing of one buffer as
  atomic and plain), and naga resolves `K` at generation time.
