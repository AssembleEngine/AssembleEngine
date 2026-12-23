# Terrain checkerboard experiments

These follow [the original report](../terrain-rate-report.md). All changes are opt-in.
Full rate remains the default. Use `--set terrain.rate=1 --set terrain.rate.contrast=0.4`
for the accepted checkerboard setting. The original default threshold remains 0.15.
Timings are in [Timings](#timings). Direct fill is the fastest variant tested.

## Controls

Each row gives the first argument to `tools/terrain_rate_capture.sh` and settings
relative to the accepted checkerboard. Prefix each key with `terrain.rate.`.

| Name | Override | Purpose |
| --- | --- | --- |
| off | `terrain.rate=0` | Full-rate reference |
| tiled | none | Original tiled fill and scar stage 2 replay |
| direct | `fill=1` | Fetch neighbours directly, keep depth/visibility checks and glow, omit stores to pixels that will be re-shaded |
| no-glow | `fill=2` | Direct with zero glow at reconstructed pixels, diagnostic only |
| fused | `fill=3` | Reconstruct workgroup-local pixels in the main pass, then finish with direct fill |
| minimal | `fill=4` | Four valid terrain neighbours or exact shading. No visibility or depth fetches |
| minimal-color | `fill=5` | Minimal with zero reconstructed glow, diagnostic only |
| tracked | `fill=6` | Minimal with glow fetches only near emissive terrain |
| split | `fill=1 replay=1` | Repeat the normal two stages on the re-shade list |
| plain | `fill=1 replay=2` | Replay without decals to isolate their cost, diagnostic only |
| stationary | `fill=1 predict=1` | Reuse decisions only when the camera matrix is unchanged |
| history | `fill=1 predict=2` | Also reproject decisions during camera motion |
| random | `fill=1 pattern=1` | Replay a deterministic random selection, diagnostic only |
| bands | `fill=1 pattern=2` | Replay contiguous horizontal bands, diagnostic only |

Use `fraction` (default 0.1) to control synthetic selections. Bands round up to
whole rows per 128. Use 0.09375 for 12 rows. Terrain coverage varies by row,
so the two populations are only approximately matched. Compare the replay pass
alone for those controls. The shader can optimize away unused contrast tests.
Prediction or synthetic selection with fused fill falls back to direct fill.
Debug colours (`terrain.rate=2`) use the original tiled diagnostic.

## What changes

The low bit of each quad word still means four single-surface terrain pixels.
Bits 1 and 2 mark the two odd pixels already handled. In prediction mode the
classifier keeps these pixels in the ordinary Morton-ordered terrain list.
The fill measures current contrast even for retained pixels, so old decisions
expire and missed detail gets an immediate replay. The previous mask uses one
32-bit word per quad (5.86 MiB at 3840×1600). It stores no colour. A fresh
frame or a live toggle invalidates the mask. Motion uses the current quad's
depth and the previous view-projection. One lookup per quad can overestimate
the need for shading during pans. Prediction also adds a dependency on the
single-sample depth copy. Include that in whole-frame checks.

Minimal fill shades uncertain boundaries exactly, including cases where the
original checker could use just one neighbour on an axis. That can move
substantial cost from fill to replay. Tracked glow uses bit 3, set by the
main scar stage when it actually emits light. Only the three quads touched
by the four-tap footprint need checking. Sky, models and MSAA edges cannot
enter that footprint. The split replay reuses the scar queue after the main
scar pass completes and retains its 262,144-candidate cap.

Fusion exploits the existing Morton order without a new list or a sort. Each
even pixel owns the other pixel on its row. It estimates three lane offsets
and verifies every coordinate in 64-lane shared memory. Boundaries, scars,
non-black glow, failed lane checks and high contrast fall back to direct
fill. Fusion still dispatches the cleanup pass. Its extra register, shared
memory and atomic costs could outweigh the reduction in image reads.

## Timings

Two batches were run on 2026-12-23 on an idle machine (GPU at 1965 MHz):
- Rocky, 120 units, all observers, 3840×1600, MSAA 4, HDR off, contrast 0.4, 240 frames.
- Each variant ran twice, once in each order direction, after a warm-up.
- All runs reported zero validation messages.
- Medians are over frames 129–238. A frame is kept if it is within 1.3× the fastest run of
  the same variant at that frame. At least 219 of 220 frames were kept per variant.

"Sum" is visibility scatter, terrain, terrain rate fill and terrain reshade, summed per frame.
"Frame" is the sum of all GPU passes. Times are in ms. These variants were not timed:
no-glow, minimal-color, plain, stationary, random and bands.

Camera at 60 m, still:

| Variant | Sum | vs off | Terrain | Fill | Reshade | Frame vs off |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| off | 2.865 | | 2.518 | | | |
| tiled | 2.335 | −0.53 | 1.393 | 0.438 | 0.210 | −0.52 |
| direct | 2.188 | −0.68 | 1.394 | 0.287 | 0.219 | −0.66 |
| split | 2.212 | −0.65 | 1.389 | 0.287 | 0.246 | −0.63 |
| minimal | 2.243 | −0.62 | 1.392 | 0.256 | 0.299 | −0.58 |
| tracked | 2.199 | −0.67 | 1.390 | 0.216 | 0.302 | −0.61 |
| history | 2.158 | −0.71 | 1.495 | 0.306 | 0.057 | −0.64 |
| fused | 2.361 | −0.50 | 1.577 | 0.272 | 0.221 | −0.47 |

Camera at 400 m, still:

| Variant | Sum | vs off | Terrain | Fill | Reshade | Frame vs off |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| off | 4.001 | | 3.696 | | | |
| tiled | 3.315 | −0.69 | 2.175 | 0.613 | 0.249 | −0.61 |
| direct | 3.175 | −0.83 | 2.185 | 0.445 | 0.255 | −0.73 |
| tracked | 3.247 | −0.75 | 2.175 | 0.281 | 0.511 | −0.65 |
| history | 3.141 | −0.86 | 2.315 | 0.477 | 0.065 | −0.73 |

Camera at 60 m with `AE_CAPTURE_MOTION=pan`, frames 161–238:

| Variant | Sum | vs off | Terrain | Fill | Reshade | Frame vs off |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| off | 2.765 | | 2.457 | | | |
| direct | 2.134 | −0.63 | 1.362 | 0.304 | 0.191 | −0.62 |
| history | 2.190 | −0.58 | 1.460 | 0.326 | 0.108 | −0.57 |

The pan's frame column leaves out the sun mask pass. In one of the two history pan runs,
that pass rose to as much as 7 ms late in the pan, and the frame then measured 0.5 ms
slower than off. The other history run and both direct runs showed no such rise. The cause
is unknown.

What the timings show:
- Direct fill saves 0.63–0.83 ms and is 0.15 ms faster than tiled in every case. Its output
  is identical to tiled. It passes the 0.3 ms gate everywhere and reaches the 0.8 ms
  stretch target only at 400 m.
- History moves most re-shading into the main pass. With a still camera it ties direct over
  the whole frame. During the pan it trails direct by about 0.05 ms.
- Tracked and minimal make the fill cheaper but re-shade more pixels. At 400 m, tracked's
  reshade pass doubles and it ends up 0.08 ms behind direct.
- Split is level with direct, within noise.
- Fused adds about 0.18 ms to the terrain pass and is slower than tiled.
- The two off runs at 60 m differed by 0.1 ms. Differences of about 0.05 ms between
  variants are within noise.

Not measured yet:
- the scar queue's count under `--explode 16`;
- motion with `fast` or `zoom`;
- contrast 0.25.

## How to measure

Run only from the authorized master session on an idle machine. The capture
helper uses the worktree's target directory and the existing 12 GiB slot.
It requires the local Rocky package in `target/try/rocky`. Without `PROFILE=1`
it performs a visual capture only. From this branch's worktree root:

```bash
export CARGO_TARGET_DIR="$PWD/target"
../bin/slot build cargo build --release -p ae-client -j4
tools/terrain_rate_capture.sh direct target/rate/example
```

For a consented batch, alternate order. Each invocation writes a PPM, log
and per-frame CSV. The first batch tests the two independent costs and the
quality-preserving candidates. Stop after the approved time budget.

```bash
out=$(mktemp -d target/rate-profile.XXXXXX)
i=0
for variant in off tiled direct split minimal tracked history fused \
               fused history tracked minimal split direct tiled off; do
    i=$((i+1))
    PROFILE=1 tools/terrain_rate_capture.sh "$variant" "$out/$i-$variant" || break
done
```

Compare matched frames 129–238. Sum visibility scatter, terrain, terrain rate
fill and terrain reshade per frame before taking medians. Also inspect the
depth copy, visibility spans, MSAA resolve and whole-frame GPU time. Record
slow stretches and retained counts. The main baseline is this build's
`off`. Compare against `tiled` to measure incremental benefit at 0.4.
The original gate is 0.3 ms versus off. The stretch target is 0.8 ms.

For follow-up batches, use the same loop with `direct no-glow minimal
minimal-color tracked` to isolate glow, or `direct plain split random bands`
for replay. Reverse the order on the return leg. Repeat finalists at
`DIST=400`, and compare direct against history at `CONTRAST=0.25`.
Set `AE_CAPTURE_MOTION=pan`, `fast` or `zoom` for motion after frame 160.
Compare frames 161–238 separately. A pan moves at 0.9× camera distance per
second, fast at 2.5×, and zoom returns to the original distance after reaching
one third of it.

## Visual checks

Rocky, 120 units, all observers, 3840×1600, MSAA 4, HDR off, frame 240,
camera `5158,4040,60,0.5,0.6`. The table counts pixels where the largest
absolute output RGB channel difference exceeds 8/255. The full-rate
comparison excludes the yellow 32×32 marker. These are whole output
images including the UI, so they are different metrics from the original
report's percentages of rebuilt pixels.

| Mode | vs tiled | vs full rate |
| --- | ---: | ---: |
| tiled | 0 | 208,570 |
| direct | 0 | 208,570 |
| split | 0 | 208,568 |
| fused | 3 | 208,580 |
| history | 72 | 208,497 |
| minimal | 9,058 | 199,511 |

Direct and split were within 1/255 of tiled throughout. All 72 large
differences for history and all 9,058 for minimal were within 1/255 of
full shading. The fused path rounds through shader half conversion,
which can differ from a storage-image round trip. Its largest difference
from tiled was 11/255. Tracked glow matched minimal within 1/255 on the
ordinary scene.

At the end of the pan, 247,443 pixels differed from full rate by more
than 8/255 with direct fill and 223,084 with reprojected prediction.
All 24,354 large differences between these methods matched full shading
within 1/255 with prediction. That suggests extra main-pass work during
motion. A final frame cannot establish freedom from temporal shimmer.

The first `--explode 16` comparison between minimal and tracked differed
by more than 8/255 at 163 pixels. Identical-setting repeats differed at
1,310 (minimal) and 1,894 (tracked) pixels, so the live effects obscured
this comparison.

The main table and the two checkerboard pan captures predate the addition
of tracked glow. The tracked, explosion, full-rate pan and odd-size
961×417 MSAA 1 fusion plus split captures use the later module.
Local diagnostic images are in `target/rate/` under `comparison.png`,
`near.png`, `motion.png`, `difference.png` and `glow.png`.

With `--explode 16 --no-particles`, a sharp cutoff across one scar moved
between repeated captures of the same mode. Minimal vs tracked differed
at 558 pixels above 8/255, while minimal vs itself differed at 2,209 and
tracked vs itself at 954. See `target/rate/scar-limit.png`. This is
consistent with overflow of the existing finite scar queue, which leaves
excess candidates unscarred. The actual queue count was not read back.
Treat the stress case as unresolved. Extra main-pass samples from
prediction could also bring that queue to capacity sooner.

With `--explode 1 --no-particles`, only three pixels differed by more
than 1/255, with a maximum difference of 5/255. All 27 completed visual
captures reported zero Vulkan validation errors or warnings. All 12
affected compute shader binaries passed `spirv-val --target-env vulkan1.3`.
