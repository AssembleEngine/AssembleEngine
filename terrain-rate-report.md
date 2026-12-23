# Adaptive terrain shading rate: implementation report

This reports on your proposal "Adaptive terrain shading rate", which claimed 0.5–1.1 ms. I built a checkerboard-only prototype with a re-shade queue. At the quality the user accepts, it saves **0.50 ms at 60 m and 0.59 ms at 400 m**. That clears the 0.3 ms gate but sits at the bottom of your range. The 2×2 and 4×4 rates were not built.

## Where the code is

- Worktree: `/home/ak/AssembleEngine-wt/terrain-rate`
- Branch: `terrain-rate`, based on master 4466f2ea
- Status: uncommitted, about 300 lines in 8 files plus 1 new shader

| File | Change |
|---|---|
| `client/skirmish/shaders/visibility_classify.comp` | Spec constant `checker` (constant_id 1). A 2×2 quad qualifies if its 4 pixels are single-surface terrain (no MSAA edge) and inside the screen. For such a quad, the pass drops the odd pixels, (1,0) and (0,1), from the terrain pixel list and writes a per-quad flag (`ClassifyFlags`, at `words2.w`). |
| `client/skirmish/shaders/visibility_terrain_fill.comp` (new) | Runs after the terrain pass and rebuilds the dropped pixels. The kernel is the particles' axis-weighted average: weight `1/(0.01+d)` per axis, where d is the relative difference \|a−b\|/max(a,b) (largest channel). A neighbour counts only if it is terrain within 0.03 depth of the centre, or if its own quad is flagged. Scene and glow are filled. One workgroup covers a 16×16-pixel tile plus a 1-pixel border, held in shared memory. A pixel whose contrast (the larger of the two axes' d) exceeds `terrain.rate.contrast` is appended to a re-shade queue. Each subgroup appends with one atomic, and the same atomics keep the indirect dispatch's group count up to date. Mode 2 is a debug view: dropped pixels show red if re-shaded, green if rebuilt. |
| `client/skirmish/shaders/terrain.frag` | When push sampler slot 7 is 1 (RESOLVE build only), each invocation reads its pixel entry from `ReshadeQueue` (`AE_BUF(17)`) instead of the pixel list. Everything else is the normal shading path. |
| `client/skirmish/src/visibility.rs` | `Shading::declare` takes `(rate, contrast)` and creates `terrain.rate.flags` (transient) and `terrain.rate.queue` (state; storage, indirect and transfer-dst). It adds the spec constant to the classify pass and declares a "terrain rate fill" pass, which resets the queue, then dispatches. `RATE_FLIPPED` lets the window toggle the feature live. |
| `client/skirmish/src/terrain.rs` | `declare_reshade` and `record_reshade` add a "terrain reshade" pass: an indirect dispatch of the terrain resolve pipeline (the scars' stage-2 pipeline when decals are live). The frame graph refused the queue as both storage and indirect in one pass, so it is declared as storage RW only, with a manual barrier from compute writes to indirect reads. |
| `client/skirmish/src/lib.rs` | Settings `terrain.rate` (0 off, 1 on, 2 debug colours) and `terrain.rate.contrast` (default 0.15). Fill and re-shade run after the units' draw and before the MSAA resolve. |
| `crates/ae_render_abi/src/module.rs`, `crates/ae_render/src/scene/game.rs` | **Engine ABI change, for the prototype only.** Adds `debug::MODULE_0` (bit 28), which forwards `View::module_flags` bit 0. That bit is the N key, so N flips the checkerboard live. While the checkerboard is on, a yellow square marks the bottom-left corner. |
| `bins/ae-client/src/main.rs` | Per-frame GPU timings: `AE_GPU_FRAMES=<csv>` together with `--gpu-profile`, ported from matfam be62c535. |

To run it: `--set terrain.rate=1 --set terrain.rate.contrast=0.4`.

## Test conditions

- Map and units: rocky package, `--units 120 --observer all`.
- Output: `--msaa 4 --hdr off --capture-size 3840x1600`.
- Cameras:
  - 60 m: `5158,4040,60,0.5,0.6`
  - 400 m: `5158,4040,400,0.5,0.6`
- Validation: zero validation-layer messages in every run.

## How much can be dropped

At 3840×1600, nearly all terrain pixels are in quads that qualify: about 100% at 60 m and 94% at 400 m. Half of each such quad is dropped, so 50.5% and 46.8% of terrain pixels go unshaded. The tile classes you proposed (silhouettes, scars, material transitions) turned out to matter less than reconstruction quality.

## Look

With the rebuild alone (no re-shade):
- Rebuilt pixels have a mean error of 4.7/255 (p90 10, p99 23).
- Soft shadows and smooth sand are indistinguishable from full rate.
- Thin dark streaks turn into a dotted zipper, faint distant streaks vanish, and rocky speckle softens.
- With no TAA, the error is purely spatial and crawls in motion. The user called it "slightly blurry, but not that much" in a live A/B.

The particles' re-shade rule (0.1 in x/(1+x) space) would catch only 6.5% of the dropped pixels and misses the visible errors. Hence the relative-contrast rule and the re-shade queue. Re-shaded pixels match full-rate shading to within 1/255.

| Contrast threshold | Dropped pixels re-shaded (60 m / 400 m) | Net terrain pixels skipped | Rebuilt pixels off by >8/255 |
|---|---|---|---|
| 0.25 | 23% / 24% | 39% / 38% | 8.4% / 5.6% |
| 0.15 | 55% / 49% | 22% / 25% | 3.8% / 2.3% |
| 0.10 (60 m only) | 79% | 10% | 1.3% |

The user accepts the look up to **0.4**.

## Timing

Each batch ran on an idle machine with the user's consent. The GPU held 1950 MHz. Frames 129–238 were used, keeping a frame only if it was within 1.3× of the fastest run at the same frame. Over 99% of frames were kept. Values are medians in ms. The sum is the terrain pass, fill, re-shade and classify.

**Batch 1: no re-shade, first fill (one thread per quad).** This is the ceiling.

| Camera | Off | Checkerboard | Change | Terrain pass | Fill |
|---|---|---|---|---|---|
| 60 m | 2.946 | 2.157 | −0.79 | 2.475 → 1.367 | 0.333 |
| 400 m | 3.992 | 3.073 | −0.92 | 3.688 → 2.241 | 0.534 |

**Batch 2: tiled fill plus re-shade, 32 runs.**

| | Sum | Change | Terrain | Fill | Re-shade | Classify |
|---|---|---|---|---|---|---|
| 60 m, off | 2.996 | | 2.652 | – | – | 0.311 |
| 60 m, 0.4 | 2.496 | **−0.50** | 1.403 | 0.437 | 0.207 | 0.282 |
| 60 m, 0.25 | 2.826 | −0.17 | 1.567 | 0.449 | 0.496 | 0.283 |
| 60 m, 0.15 | 3.373 | +0.38 | 1.424 | 0.454 | 0.969 | 0.283 |
| 400 m, off | 3.881 | | 3.567 | – | – | 0.301 |
| 400 m, 0.4 | 3.294 | **−0.59** | 2.158 | 0.614 | 0.244 | 0.269 |
| 400 m, 0.25 | 3.635 | −0.25 | 2.166 | 0.627 | 0.530 | 0.268 |
| 400 m, 0.15 | 4.050 | +0.17 | 2.166 | 0.637 | 0.959 | 0.269 |

In the window, the user saw 110 FPS with the checkerboard off and 120 FPS with it on and no re-shade. At 0.15 there was no FPS gain, which matches the table.

## Findings

1. **Halving the terrain pass works.** Dropping half the pixels cuts the terrain pass by 42–45%, and the classify pass gets slightly cheaper. Your estimate holds only without any quality recovery.
2. **Re-shading is expensive per pixel.** A re-shaded pixel costs about 1.07 ns, against about 0.65 ns in the main pass. These pixels are scattered and are the high-contrast, divergent ones. Once more than about half the dropped pixels are re-shaded, the feature costs more than it saves.
3. **The fill is the largest overhead.** It costs 0.44–0.64 ms, about a third of the terrain savings, which is far too much for a 4-tap average. The tiled rewrite (shared memory, lazy depth, batched queue atomics) was no faster than the first fill (0.33–0.53 ms). That comparison spans two batches, and the first fill wrote no queue, but the rewrite clearly did not help. Suspects, all untested:
   - the glow image's format or bandwidth;
   - the full-screen dispatch with no early-out per tile;
   - the depth and visibility loads for the neighbour test.

   A fill near 0.1 ms would make 0.4 worth about −0.85 to −1.1 ms and 0.25 about −0.5 ms.
4. **No TAA.** The engine has none, so all reconstruction is spatial. The 2×2 and 4×4 rates from your proposal would need temporal accumulation to look acceptable. They were not tried.

## Open work, nothing started

- Find out why the fill costs what it does: try without glow, try other workgroup shapes, try a fill that only writes the queue. Then run one short consented timing batch.
- If kept, turn it into a real change. The engine ABI bit (`debug::MODULE_0`) and the borrowed push slot (sampler 7) are prototype shortcuts. It also needs tests, docs and a decision on defaults (0.4).
- Dropped pixels never queue scars. A re-shaded pixel on a scar uses the stage-2 pipeline. A dropped scar pixel that is not re-shaded gets its scar only through the neighbour average.

## Follow-up: fill variants (2026-12-23)

A second round of variants is in [docs/TERRAIN_RATE.md](docs/TERRAIN_RATE.md), with its timings there. Direct fill reads neighbours without shared memory and produces the same image. It cuts the fill to 0.29 ms at 60 m and 0.45 ms at 400 m. The checkerboard then saves 0.68 ms at 60 m, 0.83 ms at 400 m and 0.63 ms while panning at 60 m, all at contrast 0.4. History prediction, tracked glow, minimal fill, split replay and fused fill bring no reliable gain over direct.
