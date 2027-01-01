# Terrain material tilesets

> Since the move to game-side rendering ([GAME_RENDERING.md](GAME_RENDERING.md)), the passes,
> pipelines and shaders this page describes are Skirmish's render module (`client/skirmish`); the
> engine keeps the loaders, the CPU textures and the map's CPU work. Names of engine code from
> before the move (`TerrainApp`, library passes, `assets/effects.json`) refer to that history.

How AssembleEngine colours terrain: reusable, per-environment surface libraries instead of
per-map colour and normal textures (MrBob's proposal, `docs/PLAN.md` "Terrain appearance").
This document is the M3 validation write-up the proposal asks for:
- the blending logic and where its shader code is;
- the tileset structure, with texture counts, sizes and formats;
- the engine inputs and controls;
- how tilesets are shared and replaced;
- the checks, the numbers, and what is not done.

Code:
- `crates/ae_render/src/terrain/tileset.rs`: data, the baked sets' files, uniform table;
- `client/skirmish/shaders/terrain.frag`: the functions `project`, `groundTap`, `cliffTap`, `tileset`;
- `client/skirmish/shaders/terrain_relief.glsl`: the layers' own shadows;
- `crates/ae_render/src/scene/ground.rs`: GPU upload;
- `bins/ae-tool/src/tileset.rs`: the bake of a scanned set;
- `tools/tilesets/mars/`: the scripts that rebuild the game's scanned set;
- `tools/maps/paint.py`: suggests a material per cell from the shape of the land, for a map's maker.

## The idea

**The ground shows what its authors put there and nothing else.** Three places decide the look (a map may also
bring its own colours, § A map's own colours):

| Where | What it decides |
|---|---|
| The map (`map.json`, `types.png`) | the material of every cell, by name, and the tileset |
| The tileset (`tileset.json`) | each material's two layers (on flat ground, on cliffs), and every effect drawn over them |
| The shader | how layers are projected, blended and filtered |

The shader places no layer on its own account, and an effect the tileset does not declare is not drawn:
each is a number whose default is 0. Ripples, broken rock and stones are materials like sand; a
map has them in the cells that name them. The GPU test `a_map_shows_the_materials_it_names_and_nothing_else`
holds this.

A map supplies the layout: its heightmap and a material per cell. A **tileset** supplies the look: a few
tileable surface layers, each with an albedo and a matching normal map. The terrain shader puts them
together per pixel from:
- the material cells;
- the surface orientation;
- the layers' own relief.

The same tileset therefore dresses any heightmap without repainting. Map creators own layout;
material artists own surface libraries. A new look replaces the textures and the table, not the
shader.

The blend-weight debug view (`--weights` or B) shows each pixel's mix of layers as flat colours.

The game's set, `mars`, on a map of mesas (a test terrain, not in the repository):

| Open plain, 200 m | Cliff, 120 m |
|---|---|
| ![](tilesets/mars-plain.jpg) | ![](tilesets/mars-cliff.jpg) |
| **300 m** | **300 m, the weights view** |
| ![](tilesets/mars-mid.jpg) | ![](tilesets/mars-weights.jpg) |

## Tileset structure

| Part | Contents |
|---|---|
| Layers | 1 to 12 (`MAX_LAYERS`). `mars` has 10. |
| Albedo array | `BC7_SRGB` 2D array, one array layer per tileset layer, every mip baked. RGB is albedo; A is the layer's height (0..1, linear: alpha is never sRGB-encoded). |
| Normal array | `BC7_UNORM` 2D array with the same shape. B carries squared XY length. Tangent-space normal x and y (z is reconstructed); x runs along the texture's u axis, y along v. |
| Size | Square, a power of two (`mars`: 1024). |
| Materials | By name, each a **ground** layer for flat ground and a **cliff** layer for steep slopes. A set may have any number; a map uses up to 12 (`MATERIAL_SLOTS`). |
| Per-layer settings | `tile_size`: world metres per repeat. `normal_strength`. `height` (default 0): the metres between 0 and 1 of the height map in the albedo's alpha; above 0 the layer's relief shades itself from the sun (see "The layers' own shadows"). `roughness`: the layer's GGX specular response (0 mirror, 1 matte). `specular` (0..1, default 1): the strength of that response; `mars` has 0.25 on its two sands (see "What a tileset may declare"). `projection`: `ByOrientation` (planar on ground, duoplanar on cliffs) or `Triplanar`. `directional`: the texture has a direction (strata, ripples), so anti-tiling shifts its copies instead of rotating them. `anti_tiling`: the layer's share of the set's degree. `detail` (0..1, default 0): how much of the texture's second octave is added close up. `strata` (default none): on cliffs, level bands of lighter and darker rock, as their share of the albedo and a band's height in metres. |
| Per-tileset settings | `anti_tiling`: the degree of anti-tiling, 0..1 (0 samples each layer once, 1 uses 8 versions; see "Anti-tiling" below). `cliff_slope`: the slope range over which ground turns to cliff, as 1 − n.y (`mars`: 0.16..0.36). `blend_depth`: the sharpness of the height blend (`mars`: 0.5). `detail_tilt`: how much detail normals move the cliff mask (`mars`: 0.35). `warp`: boundary meander (`mars`: 2 cells with 40 m features). `macro_variation`: anti-tiling brightness (`mars`: ±20 % with 160 m features). `relief_tint` (0..1, default 0): ridges and rims lighter, hollows and the feet of slopes darker. |

**Memory.** `mars`, 10 layers of 1024² in BC7, is 26.7 MB with its mips; the client prints the size at
start-up.

**GPU side.** The renderer uploads both arrays once with `upload::image_layers`, every level from the files. (A
`Tileset` can also hold uncompressed texels, whose mips the GPU makes; only the tests use that.)
It uploads the table (`TilesetUbo`, 1,008 bytes, std140 with only 16-byte members, size asserted)
as a device-local uniform buffer. They are bound at set 0, bindings 10, 11 and 12 of the terrain
pipeline, sampled with a trilinear REPEAT sampler. Without a tileset the bindings hold 1×1
placeholders and the shader takes the palette path.

Skirmish samples the tilesets with up to 4× anisotropy where available (a sampler of their own:
the water's textures keep 8×). Albedo and normals are both read at the mip
the pixel asks for, and half the unresolved XY variance is added to squared GGX alpha: what the mips
average out of the normals comes back as roughness.

### A set's files

A set is a directory of the game's content, `tilesets/<name>/`: `tileset.json`
(`tileset::File`; an unknown key is an error) and two KTX2 files a layer, `N.albedo.ktx2` and
`N.normal.ktx2`, in BC7 with every mip. `--tileset <name>` loads it from a directory or a package.

`ae-tool tileset bake SPEC.json OUT_DIR` makes one. The spec is the same description with, per
layer, a `source` directory instead of the measured values: four square PNG maps as Poly Haven names
them (`Diffuse`, `Displacement`, `nor_gl`, `Rough`). An optional `tint` gives the layer's mean colour.
The bake stretches the height over its range, measures the mean colour and the roughness, and
averages the normals' squared length down the mips.

`mars` is the game's scanned set: Poly Haven scans under CC0, credited in its `LICENSE.md`, which
the release's `THIRD_PARTY.txt` includes. `tools/tilesets/mars/build.sh WORK_DIR` rebuilds it: it
fetches the scans (`sources.txt`, checked by sha256), generates the two sand layers over the sand
scan (`sand.py`) and the meadow over the sand (`meadow.py`), and bakes `mars.json`. Before the meadow was added, a rebuild from an empty directory gave the committed files
byte for byte (x86-64, NumPy 2.5.5, Pillow 13.0.0; arm64 not tried).

| Layer | Scan | Repeat |
|---|---|---|
| sand | Park Sand, with generated streaks, small ripples and grit | 32 m |
| rippled sand | the same sand with ridges 3.6 m apart | 32 m |
| rock (every cliff) | Cliff Side, triplanar, no anti-tiling | 30 m |
| talus (broken rock) | Rock Face 04 | 20 m |
| stony ground | Dry Ground Rocks | 8 m |
| slabs (a road's cliffs) | none: generated rock (`stones.py`) | 48 m |
| road pebbles | none: generated gravel, the same | 12 m |
| meadow | the grass of Sparse Grass, over the sand layer | 18 m |

| Material | On flat ground | On cliffs |
|---|---|---|
| sand, rippled sand, stony ground, rock | the layer of that name | rock |
| broken rock | talus | rock |
| road | road pebbles | slabs |
| verge (beside a raised road, whose boundary wanders up to two cells) | sand | slabs |
| meadow, thin meadow, tufts | the same: grass over 77%, 44% and 18% of the sand | rock |

The natural layers have close-up detail; rock has strata, 6 m a band at 45%; the set has a relief tint of
0.5. The slabs and the pebbles declare nothing.

The meadow fades into the sand over a long way, though a blend between two materials is only about two cells wide. Two
thinner grasses lie between them (`meadow.py`, by its COVER). The gaps of all three show the sand layer itself, and the
tufts of a thinner one are the cores of the thicker one's, in the same places and drier in colour: the grass thins out
and the ground does not change. A layer's height is its grass's, so in a blend the thin edges go first. Where each grows is
the map's (`tools/maps/scatter.py`, `green`).

Two rules came out of making it. Nothing a viewer can pick out may be in a tileable sand: it shows as
a grid from above, so broad variation comes from noise fixed to the map. And a layer whose mean colour
equals its neighbour's fades into it once its mips average it out, which suits ripples and not stones.

## The shader: projection and blending

All of this is the `tileset()` function in `terrain.frag`. Inputs come from the vertex and the
existing terrain uniforms:
- the world position;
- the geometric normal: central differences of the height texture, as before;
- the cell position, which reads the material texture.

**Projection by orientation** (`project`, `groundTap`, `cliffTap`):
- **Ground layers:** sampled planar, from above. A `Triplanar` layer instead uses all three axes,
  weighted by |n|⁴. An axis with under 4% of the weight is not sampled
  (`TRIPLANAR_FLOOR`; the rest is renormalised): it is the projection the surface lies nearly along,
  where the anisotropic filter takes the most probes.
- **Cliff layers:** sampled duoplanar, from the two horizontal axes weighted by |n.x|⁴ and |n.z|⁴,
  so steep faces are never stretched. A `Triplanar` cliff layer adds the top axis.
- **Normal signs:** each projection flips its u coordinate by the side the surface faces, and
  flips the tangent normal's x with it, so relief tilts the right way on faces pointing down
  either axis.
- **Combining normals:** tangent normals are combined with the geometric normal by a whiteout
  blend.
- **Gradients:** every layer sample uses `textureGrad` with world-position derivatives taken once at the
  top of `main`. The sampling can therefore branch without breaking mip selection.

**Two-level blending:**
1. **Broad masks.** The 4×4 material cells around the pixel give cubic B-spline weights (the
   nearest four cells alone would print the 8 m staircase on the boundary). The two largest
   materials are kept, each less the third's weight, so nothing jumps where the second and the
   third change places. Raised to the power 1.5 and normalised, the weights change across a boundary as
   fast as bilinear ones. The lookup
   position is first displaced by up to `warp` cells by a smooth value noise, so boundaries
   meander across cells instead of tracing the 8 m grid. The cliff mask is
   `smoothstep(cliff_slope, 1 − n.y)`. Its slope is taken from the geometric normal tilted towards
   the ground layers' detail normals (`detail_tilt`), so the pixel normals of the ground already
   break up where cliffs begin.
2. **Height blend.** The candidates are the two ground taps, weighted by their broad weight ×
   (1 − cliff), and the cliff tap, weighted by cliff. Each gets the score `layer height + weight`.
   Only candidates scoring within `blend_depth` of the best one survive, in proportion to how
   far above that floor they are. A layer whose texture is high at a pixel (a pebble, a rock
   ridge, a clump) wins there even with a lower broad weight. Boundaries become irregular and
   detailed, and follow the textures' own relief, rather than being a smooth line set by slope
   alone. The relief flattens to each layer's mean under water, where it would comb the boundary
   instead.

**Detail and distance.** The layers have no fade of their own: their detail ends where their mips
average it out. Against the same view rendered at four times the resolution and averaged down, the
1080p frame keeps this much of the contrast of features 2 to 24 pixels wide (`mars`):

| Camera distance | Normals one mip coarser, before | Now |
|---|---|---|
| 150 m | 69% | 90% |
| 300 m | 53% | 77% |
| 600 m | 64% | 75% |
| 900 m | 90% | 92% |

**Finishing.** The blended albedo is modulated by `macro_variation` (a broad brightness noise
against visible tiling), and the blended normal replaces the geometric one for lighting. Water
tint, fog and the LOD/wireframe overlays then apply as before.

### The layers' own shadows

A layer with a `height` shades itself from the sun: cracks, ledges and ripples get the shadow their relief
throws (`terrain_relief.glsl`). It is on by default; `--set terrain.relief=0` compiles the ground's shader without
it.

- **The march.** From the pixel 5 to 12 steps toward the sun through the height map, closer together near the
  pixel, each on the mip its length asks for. It ends at the layer's top. The height is the albedo's alpha, so
  there is no further texture.
- **What it changes.** Sunlight only. The layers, their blend, the sky's light, the lights and the decals stay as they
  are. There is one exception: with it, ground that is nearly flat never turns to cliff, or the steep sides of ripples
  would show dots of rock in their shadow.
- **Where it runs.** In sunlight, on the layer that shows most, if that is more than half of the pixel. It fades out where
  the longest shadow is under three pixels, where the sun grazes the surface, and under water. The water's mirror
  draws the ground without it.
- **The height in metres** is that of the scan. `mars` has 1.0 on its rock, 1.03 on the slabs, 0.53 on talus, 0.15 on
  the road's pebbles, and 0.65 on the ripples, whose scan gives 0.47: at that height the sun, 42 degrees up,
  hardly leaves a shadow. The metres come from fitting the slopes of the height map to those of the normal map,
  since the scans do not state them. Sand and stony ground are at 0: their relief (0.12 and 0.05 m) throws no
  shadow one sees, and the march took 0.18 ms. The grasses are at 0 because their height only orders the blend.
- **Known.** A few dark dots stay on rock faces that lie nearly along the sun's rays.

### What a tileset may declare

Each of these is off unless `tileset.json` asks for it, and is a branch on the uniform block: there
is one ground shader for every set.

- **`detail`**, per layer: its own texture at six times the repeats, until a pixel is about a third of
  its repeat. It is sampled without anti-tiling (the layer under it has it).
- **`strata`**, per layer, on cliffs: level bands of lighter and darker rock, bent by a noise.
- **`specular`**, per layer: below 1 its sun, light and sky reflections weaken at every angle, and the
  diffuse light gets the rest ([lighting.md](lighting.md) § Speculars). Loose, dusty ground has less of
  a sheen than the solid surface the formula describes: at 1 the sands turn pale towards a low sun.
  Decals over the layer keep their whole reflection.
- **`relief_tint`**, per set: the ground's curvature over 3 and 10 cells in the colour.

### A map's own colours

A map's package may hold `tint.ktx2`: one sRGB texture with every mip over the whole map, x east and y south, of any
size (`ae_map::TINT_KTX2`), in BC1 (half a byte a texel) or BC7 (a byte, and finer colours). The ground is then drawn in its colours, and a layer gives only what its texel differs from the
layer's mean: `colour = tint × texel ÷ mean`, of the two's brightness in linear light, with at most four times the mean. Everything else is the
tileset's as before: normals, roughness, the borders, the effects it declares.

- **On cliffs** nothing finer than 16 m of it is read: from above it would be drawn out down a face into streaks.
- **Without the file** nothing changes: the shading is compiled without it (the constant `TINT`), and the Mesas are drawn byte for byte as before.
- **Any tileset** works under it, as the layers' own colours drop out. A set for such a map leaves `macro_variation` and
  `relief_tint` at 0, or they come on top.
- **Edits** (craters) do not change it. Decals are drawn over it.

`ae-tool map-import` writes it ([recoil-maps.md](recoil-maps.md)). The GPU test `a_maps_own_colours_show_through_its_layers` holds the
rules above. Its cost is not measured: one more texture read a pixel, two where a cliff shows.

### Painting a map

`types.png` has a type per cell, `map.json` the types' table. A type's `material` is one of the map's
`materials` (at most 12 names; without the field the seven of `MATERIALS`), and the client finds each name
in the tileset. A map that names its tileset and a material the set does not have is refused; under
another set (`--tileset`) such a material is drawn as that set's first, and the client says so. The sim
knows two materials by their place: it shows a cell it blocks as the fourth of the list, and one it opens
again as the first.

A type's `hardness` (1 to 255; without it 1, ordinary ground) is how many times as hard to dig it is: at 20 a shell's crater is a
twentieth as deep, and where softer ground beside it is dug away the hard side hardly slumps. For rock, the foot and the rim of a wall, and
under what should not sink (a rock stands on the ground as it is and goes down with it). Its material is drawn as any other, so
it does not show.

`tools/maps/paint.py` suggests a material per cell from the land's shape, for maps made by a script:
ripples on the open floor of low ground, broken rock on medium slopes and in lobes out from the feet of
steep ones, stones in patches on level ground beside slopes and on high ground. `tools/maps/mesas.py`
puts its answer into the map; any cell can then be painted over.

A cell is 8 m, so that is the finest a material can be placed; the boundary itself wanders and frays
below that (see the shader, above). The ground's edits (craters) change a material only where they name one.

**Anti-tiling** (`docs/antitiling.md`, after Quílez's "texture repetition", technique 3). The
tileset's `anti_tiling` degree (0..1) picks, per pixel, among `degree × 8` versions of a layer's
texture, each offset (and rotated, unless the layer is `directional`) by a seed; the degree also
scales each version's rotation and offset toward zero. The index is a smooth tiling noise (one
fetch from a generated 256² `R8_UNORM` texture at binding 20, 16 features, values spread evenly
over 0..1) read at 1/48 of the layer's uv, so its features span about 3 repeats. Two versions
blend only in the middle fifth of each index step, the transition pushed by their colour
difference so it follows the texture. The blend is re-centred on the layer's mean albedo and
height (averaged over mip 0 on the CPU, in the table) and scaled to keep the contrast. Normals
rotate back into the uv frame. `directional` keeps a texture's direction (strata, ripples).

The degree is continuous: 0 samples once, 0.5 uses about 4 versions at half their rotation and
offset, 1 uses 8 at full. It is a tileset property, not a compile-time switch; the shader always
carries the path.

`mars` uses degree 1; its rock takes none of it, and its rippled sand is directional.

Measured from above (GPU test `anti_tiling_breaks_the_repeat_and_keeps_the_contrast`), the image's
correlation with itself one repeat away, above its correlation at 1.5 repeats: rippled sand 0.83 → 0.18,
the road's pebbles 0.55 → 0.06; at degree 0.1 the same measure is 0.55 and 0.15, so the knob is continuous.
Mean and standard deviation of luminance stay within 1 %. Cost of the terrain pass (bench,
1280×720, RTX 3060 Ti, a generated set since removed, against itself at degree 0): close +45 µs (186.0 → 231.3),
overview +57 µs (239.6 → 297.0), cliffs +228 µs (503.0 → 730.7). The cliffs increase is mostly
the rock layer, which is anti-tiled too now that the degree belongs to the tileset.

**Cost control.** Where several corners share a layer, which is the case inside any material,
the shader samples it once. The cliff layer is sampled only where the cliff mask is above 0.
Taps are reused by constant index: a runtime index into the tap array cost 2–3× in GPU time.

## Engine inputs and controls

**API:**
- `TerrainApp::with_tileset(Arc<Tileset>)`. The tileset is separate from the map (`TerrainSource`)
  and optional; without it the terrain is drawn exactly as before.
- `TerrainView::tileset` (use it if present) and `TerrainView::weights` (the debug view).
- `tileset::load`, `load_with`, `Tileset::for_map`, `Tileset::validate`.

**`ae-client`:**
- `--tileset NAME|none` (default: the one the map names in `map.json`'s `tileset`, as the Mesas name `mars`;
  a map that names none is drawn in the palette). The name is a directory of the content's `tilesets/`.
- `--weights` starts in the weights view.
- **M** toggles between the tileset and the palette; **B** toggles the weights view.

Terrain edits from the sim (`--quake`) change material cells and heights. The tileset reads the
same material and height textures the edits update, so it should follow them; no test or capture
has looked at an edit under a tileset yet.

## Sharing and replacing tilesets

- **Shared:** one `Arc<Tileset>` can be given to any number of apps and maps, as in the water and
  bench's scenes. A map never names texture files; it names materials, and
  may name a tileset (`map.json`'s `tileset`).
- **Replaced:** a different tileset on the same map (`--tileset NAME`) changes the whole look
  without touching the map or the shader. Within a tileset, the table re-points materials at
  layers, so two materials can share a layer, or a material can take another cliff.
- **Not yet:** swapping a tileset while running. The renderer uploads it when it is created.
  Replacing it at runtime would be the same kind of device-idle upload the terrain edits use.

## Checks and numbers

**Equivalence:** `--tileset none` gives byte-identical captures to before the change (water map
and generated map, 1280×720). The shader's palette path is textually unchanged; the tileset only
overrides its result.

**`cargo test -p ae_render --lib tileset`:** broken tables are rejected, a map's materials pick the layers by
name, and the uniform table holds the declared numbers.

**GPU test `a_map_shows_the_materials_it_names_and_nothing_else`**, on a profile of a low flat, a medium
slope, a cliff and a high flat:
- Each of `mars`'s seven materials in the weights view: its ground layer on both flats and the slope, its
  cliff layer on the cliff.
- A set of one grey layer that declares no effect is one colour over both flats, up to the foot of the slope
  and the rim; with a relief tint or macro variation declared it is not.

**`cargo test -p ae-tool tileset`** bakes two small scans and reads them back: every setting, the
measured means and roughness, the tint, every mip; an unknown key and a missing layer are errors.

**GPU test `tileset_boundaries_are_irregular_and_bounded`** (weights view, from straight above):
- A boundary between `mars`'s sand and stony ground meanders across 16 px (more than a cell) and frays: 30
  of 232 rows jump 2+ px from the row before. It stays inside the band the warp allows around the
  cell boundary.
- With the palette, the same boundary is a straight line (spread 0).
- A ramp that steepens through the cliff thresholds shows rock where it is steep and sand on
  both flats, with an irregular edge (6 px spread).

**GPU time.** The figures below predate the current shader: it then placed the ripples, the broken rock and the
stones by the land's shape, with five candidates a pixel where it now has three. They compare `mars` with
`temperate`, a generated set of seven uncompressed 512² layers, on the generated maps; that set, those maps and
the `scan-` scenes are gone (2026-12-18).

**The current shader against that one**, both with `mars` on the Mesas (the bench's `close` and `cliffs`, the same
pixels; 2026-12-18). Terrain pass in ms, the `p10/terrain` frame, medians of four interleaved rounds of 400
frames (rounds within 2% on the RTX 3060 Ti, 0.5% on the DGX Spark):

| | RTX 3060 Ti, close / cliffs | DGX Spark, close / cliffs |
|---|---|---|
| 1280×720, before | 0.518 / 0.525 | 0.837 / 0.838 |
| 1280×720, now | 0.426 / 0.422 | 0.750 / 0.734 |
| 3840×2160, before | 4.62 / 4.67 | 7.52 / 7.47 |
| 3840×2160, now | 3.91 / 3.89 | 6.78 / 6.69 |

That is 15 to 20% less on the 3060 Ti and 10 to 12% on the Spark. "Before" is the build just ahead of the
materials painted in the map: the shader with its own placement, the same cuts and 4× anisotropy.

**`mars` against `temperate`, before the two cuts below** (terrain pass, RTX 3060 Ti,
2026-12-18; `ae-client --bench close,cliffs,scan-close,scan-cliffs`). At 1280×720 the median of 300
frames, two runs that agree within 1%; at 3840×2160 the lowest median of seven runs, because the
desktop's own drawing doubles some of them:

| Scene | Size | `temperate` before this work | `temperate` | `mars` |
|---|---|---|---|---|
| Close | 1280×720 | 0.305 ms | 0.294 ms | 0.508 ms |
| Cliffs | 1280×720 | 0.429 ms | 0.422 ms | 0.610 ms |
| Close | 3840×2160 | 2.81 ms | 2.72 ms | 5.40 ms |
| Cliffs | 3840×2160 | 3.95 ms | 3.95 ms | 7.13 ms |

With parts switched off at 1280×720: without anti-tiling on top of the parts below, close falls from
0.48 to 0.41 ms and cliffs from 0.58 to 0.53 ms; the ground's close-up detail is 0.05 ms of close; the
lookups of the land's shape are 0.02 to 0.04 ms. Reading the normals at the pixel's own mip costs
nothing measurable.

**At 3840×2160, with two cuts** (2026-12-18; terrain pass in ms, close / cliffs). The RTX 3060 Ti
column is the bench's `p10/terrain` (the 10th-percentile frame), the median of four interleaved
rounds of 400 frames that agree within 3%: on that desktop another program's drawing fell inside the
pass in most frames, and the median was 1.8 to 3.6 ms over the 10th percentile in 106 of 120 runs
(within 0.2 ms in the rest). These figures are not comparable with the table above. The DGX Spark column is `pass/terrain` (medians; five rounds agree
within 0.1%).

| | RTX 3060 Ti | DGX Spark |
|---|---|---|
| `temperate` | 2.52 / 3.61 | 4.37 / 5.95 |
| `mars` before | 4.97 / 6.69 | 7.62 / 10.36 |
| triplanar floor | 4.96 / 5.26 | 7.60 / 8.12 |
| triplanar floor, detail without anti-tiling | 4.18 / 4.89 | 6.93 / 7.80 |
| both, and 4× anisotropy instead of 8× (the build) | see below | 6.82 / 7.35 |

- **The cuts:** the triplanar floor changes up to 1.4% of a frame's pixels by more than 4 of 255 in
  five views; the detail's grain differs everywhere and reads the same. The procedural sets' frames
  are byte-identical at 8×. The 3060 Ti rows were measured through a specialization constant; the
  code itself gives the same frames. In a later, noisier session it measured 4.35 / 5.09 ms against
  `temperate`'s 2.52 / 3.80 ms (rounds within 3 to 10%); on the Spark the two agree within 0.01 ms.
- **Where the rest goes** (3060 Ti, before the cuts, each part switched off alone; they overlap, so
  they do not add up): the close-up detail 1.32 / 1.55 ms, anti-tiling 1.41 / 1.33 ms, the overlay,
  talus and strewn layers 1.20 / 1.08 ms, anisotropic filtering (8× to none) 0.27 / 1.42 ms. The
  lookups of the land's shape (8 slope fetches, 8 pyramid fetches) are 0.38 / 0.48 ms on the Spark,
  measured by doing them twice: a baked texture in their place would save at most that.
- **Anisotropic filtering is 4×, was 8×** (the tilesets' own sampler). With the cuts, on the Spark,
  4× gives 6.82 / 7.35 ms and 2× 6.36 / 6.75 ms (`temperate`: 4.32 / 5.45 and 4.08 / 4.84 ms at 4×
  and 2×, from 4.37 / 5.95 ms). On the 3060 Ti, in the later session, 4× gives 4.29 / 4.88 ms against
  4.35 / 5.09 ms (`temperate`: 2.51 / 3.50 against 2.52 / 3.80 ms): inside the rounds' spread on
  close, 4 to 8% on cliffs. In `mars` at 4× distant ripples are slightly softer in a tilted view; at
  2× they blur away. In `temperate` and `desert` 4× changes up to 0.9% of a frame's pixels by more
  than 4 of 255 (three views, one from a low camera).
- **Tried and dropped:** fetching the talus lobes' noise only where its weight is above 0 (0.20 to 0.25 ms
  slower on the Spark: the branch costs more than the fetch); the detail taps' anisotropy capped at 2
  (0.08 ms at best).

## Not done

- **Normal signs:** checked by eye only, from opposite camera yaws (lit faces and relief agree on
  east- and west-facing cliffs). No automated test.
- **More sets:** there is one, dry and sandy. No set has grass, forest or wet ground.
- **A painting tool:** materials are painted by a script or in an image editor (`types.png` holds type
  numbers, so its greys are nearly black).
- **Ripples** run one way everywhere; they do not bend around hills.
- **Rock on narrow winding cliffs** still reads as wood grain from above, and smears at the foot of the
  steepest walls.
- **The palette** (`--tileset none`, M, or a map that names no tileset) colours material ids by the seven
  standard names, so the Mesas' sand is green in it.
- **Under water:** the river bed is just its layer under the existing depth tint until a water pass
  (M7).
- **Swapping:** no runtime tileset swap.
