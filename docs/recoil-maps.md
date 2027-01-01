# Maps from Recoil

`ae-tool map-import` turns a map made for the Recoil engine (Spring, Beyond All Reason) into a map you can play in
Skirmish. This page is for map authors: first how to convert a map, look at it and adjust it, then
[how it works](#how-it-works) for those who want the details. You need no knowledge of this engine.

- [Convert a map](#convert-a-map)
- [Read what the tool says](#read-what-the-tool-says)
- [Look at the map](#look-at-the-map)
- [Adjust it](#adjust-it)
- [What the tool reads from your map](#what-the-tool-reads-from-your-map)
- [When something is wrong](#when-something-is-wrong)
- [Share it](#share-it)
- [How it works](#how-it-works)

**A converted map is still its authors' work.** The map's licence holds for the converted one too, and the tool does
not know what it is. If the map is not yours, read its licence before you pass the result on.

## Convert a map

**1. Build the tools, once.** [README.md](../README.md#run-it) lists what has to be installed. Then, in the
repository's folder:

```sh
cargo build --release --bin ae-tool --bin ae-client --bin ae-headless
export PATH="$PWD/target/release:$PATH"      # in this terminal, so that the commands below are found
```

**2. Have the map at hand.** Any of these will do:

- an archive, `.sd7` or `.sdz`, such as those on <https://www.beyondallreason.info/maps>;
- the folder you work in (`.sdd`, or an unpacked archive), the one with `mapinfo.lua` in it. You need not pack it first.

**3. Convert it.** Name the map, then a folder for the result:

```sh
ae-tool map-import altair_crossing_v4.1.sd7 ~/ae-maps/altair
```

The result's folder must be new, empty, or an earlier conversion, which is replaced. Your own map is only read.

**4. Open it.**

```sh
ae-client --map ~/ae-maps/altair --units 2 --observer all
```

## Read what the tool says

This is what it prints for Altair Crossing (without the full paths):

```text
light painted into its texture: 44% of the brightness, from 135 degrees east of south
11 layers of ground, and one of cliffs
Altair_Crossing_V4.1: 512 by 512 cells (4.1 by 4.1 km), ground 5 to 172 m, dry; solid 4.1%, open to heavy units 92%
6 starts; on foot, the bases are connected
0 bare trees and rocks of the game's, 526 props of the map's own (37 kinds); left out: 2 geovent
altair/tilesets/bar-altair-crossing-v4-1: 11 layers of 1024², 29.3 MB on the GPU
its own colours: 4096x4096, 10.7 MB on the GPU
altair: map bar-altair-crossing-v4-1
```

| It says | It means |
|---|---|
| light painted into its texture | How much of the texture's light and dark follows the slopes, as if a sun were painted in. The tool takes it out, because the game lights the ground itself. |
| layers of ground | How many ground materials it made from your texture and detail textures. |
| cells, ground, dry or water | The map's size (a cell is 8 by 8, as a Recoil square), its lowest and highest ground, and how much of it is under water. |
| solid | How much no land unit can enter: slopes over 45 degrees, and terrain types with a speed of 0. |
| open to heavy units | How much the largest land units can reach. |
| the bases are connected | A heavy land unit can go between the two bases, which are the two start points farthest apart. **NOT connected** is no error: it is what an island map should say. On a land map, look for a ramp that is too steep or a ford that is too deep. |
| bare trees and rocks of the game's | Features whose model is not in the map: Skirmish's own stand there. |
| props of the map's own | Features drawn with the models your map brings. "(48 kinds for its 77)" means that the rarest kinds are drawn as similar ones: a map can have 48. |
| of the engine's firs | Trees whose model is not in the map: Recoil's standard firs stand there. |
| crystals of this tool's | Crystals whose model is not in the map: the tool made some of the colour that the feature's name says. |
| left out | Features with nothing to stand for them, by name. Skirmish has no metal or geothermal power, so vents are always here. |
| start … is not on open ground: moved … | That start point was on a cliff, in water or too near to either, and was put on the nearest open ground. |
| warning: … | A model was converted, but something in it was not. The line names the model. |

The last line has the map's **name** (`bar-altair-crossing-v4-1`). The menu and `--map` know the map by it, not by its folder.

## Look at the map

| To | Run |
|---|---|
| look around without fog | `ae-client --map ~/ae-maps/altair --units 2 --observer all` |
| watch two bots fight on it | `ae-client --map ~/ae-maps/altair --battle --units 500` |
| play against a bot | `ae-client --map ~/ae-maps/altair --units 500` |
| choose among all your maps in the menu | `ae-client --packages ~/ae-maps --menu` |

`--units` is the number of units a side. Without it there are 10,000, and with `--units 0` the map has no trees or rocks.
The arrows or the screen's edge pan, the wheel zooms, and the middle button turns the camera.
Ctrl+G shows or hides the fog, and Ctrl+P prints the camera's place as a `--camera` option, which takes you back to the same view after the next conversion.

What to look for:

- **Ramps and passes.** Order a few units across each one.
- **Start points.** Is there room for a base around the two bases?
- **Shores and fords.** Are the crossings where you meant them to be?
- **Trees and rocks.** Are they the right ones, and of a good size beside the units?
- **The ground, near and far.** From afar it should have your texture's colours, and close up your detail textures' grain.

**A check without the window.** From the repository's folder, this runs 500 units a side on the map for 150 steps (5 seconds of a game), once on one thread and once on four:

```sh
ae-headless --game skirmish --content games/skirmish/content --package ~/ae-maps/altair --nav land \
  --units 0 --param-hi 128000 --ticks 150 --workers 1,4 --digest
```

It should end with `digests equal at every worker count`, which network games depend on. The line `Prop 526 rows` is the number of trees and
rocks that stand on the map. (`--param-hi` is the units a side times 256. This program takes the map with `--package`, not `--map`.)

## Adjust it

Change your map or an option, and convert into the same folder again.

| Option | Without it | What it does |
|---|---|---|
| `--trees S` | 0.15 | The size of trees and other plants against Recoil's, 0.01 to 4. They are small because Recoil's trees are 40 to 210 m high: 0.3 makes them twice as large as without the option. |
| `--props S` | 0.25 | The same for rocks and everything else that is no plant. |
| `--grain G` | 1 | How strong the ground's fine detail is, 0 to 8: 1 is as in Recoil, 0 is smooth. |
| `--scale S` | 1 | The whole land larger or smaller, up to 4: 0.5 is half as wide and half as high, so every slope stays. Trees and rocks keep their size. Both sides must be multiples of 64 cells, so the tool takes the nearest scale that fits, and says which. |
| `--name NAME` | `bar-` and the map's name | The name in the menu: lower case letters, digits and dashes. |
| `--sheet FILE.png` | | Also draws your texture beside the colours of the materials made from it. |
| `--gltf DIR` | | Also keeps the map's models as `.glb` files, which Blender opens. |

For example, larger trees and a rougher ground:

```sh
ae-tool map-import altair_crossing_v4.1.sd7 ~/ae-maps/altair --trees 0.3 --grain 2
```

- **To compare two versions**, give each its own folder and its own `--name`. Of two maps with one name the menu shows only the first.
- **Do not edit the converted files.** The next conversion overwrites them. Change your Recoil map, as the tool can convert its folder directly.

## What the tool reads from your map

The Lua files are read, never run. **A value must be written out**: `maxheight = 400` is seen, and
`maxheight = base + 100` is taken as not there. Upper and lower case do not matter.

| From | What |
|---|---|
| the `.smf` and its `.smt` | heights, the ground texture, terrain types, the minimap (the menu's picture), features |
| `mapinfo.lua`, at the top | `name`, `author`, `description`, `mapfile`, `maphardness`, `voidwater` |
| its `smf` | `minheight`, `maxheight`, `smtFileName0` and on |
| its `teams` | each team's `startPos`. Start boxes are not read. |
| its `terrainTypes` | `moveSpeeds` of `tank` and `kbot` (the slower counts), `hardness` |
| its `resources` | `detailTex`, `detailNormalTex`, `splatDistrTex`, `splatDetailNormalTex1` to `4`, `splatDetailNormalDiffuseAlpha` |
| its `splats` | `texScales`, `texMults` |
| its `lighting` | `sunDir`, `groundAmbientColor`, `groundDiffuseColor`: only for the tint of the colours |
| `featureplacer/set.lua`, `mapconfig/model.lua` | features placed by the feature placer and by SpringBoard |
| `features/*.lua` | a feature's `object`, `normaltex`, `blocking`, `upright` |
| `objects3d/`, `unittextures/` | the features' models, `.s3o` only, and their textures |

Textures can be PNG, TGA, BMP, JPEG or DDS. Of DDS the tool reads DXT1, DXT3, DXT5 (BC1 to BC3) and uncompressed files of 24 or 32 bits.

It does not use metal spots, grass, or the settings of water, sky and fog, and nothing that the map's Lua does in a game happens.

**To have your own trees and rocks on the converted map, put their models into it.** A map that only names Beyond All Reason's models gets stand-ins,
because [their licence](#models-that-are-not-taken) keeps them out of other games.

## When something is wrong

| You see | What to do |
|---|---|
| Trees or rocks too large or too small | `--trees` and `--props`. |
| Firs or plain boulders in place of your models | The model was not found. It must be a `.s3o` under `objects3d/`, named by `object` in the feature's definition or called like the feature. |
| A feature is missing | See `left out` in the output. Trees under water are left out too. |
| The ground is too smooth or too rough close up | `--grain`. If the output says `no detail normals in it`, the map has no `splatDetailNormalTex`, and there is less to work with. |
| The wrong height, or no start points | The value in `mapinfo.lua` is computed. Write it out as a number. |
| Cliffs do not look like your texture | They are of Skirmish's rock, in your texture's broad colours: a texture laid on from above is drawn out into streaks down a steep face. |
| Metal spots on the ground, but no metal | They are painted into the texture, so they stay. |
| Only the land around the base shows | That is the fog of war: `--observer all`, or Ctrl+G. |

Messages that stop the tool:

| Message | What to do |
|---|---|
| `… holds something that is not a map: nothing written` | The result's folder has other files in it. Name a new one. |
| `no .smf in it: not a Recoil map` | Name the folder that `mapinfo.lua` and `maps/` are in, not one above or below it. |
| `not a 7z archive that can be read` | The download is damaged or is not a `.sd7`. Download it again. |
| `the tiles … are not in it` | The `.smt` is missing, or has another name than the `.smf` or `mapinfo.lua` gives it. |
| `no texture …` | A model names a texture that is not in `unittextures/`. |
| `a DDS of … (DXT1, DXT3 and DXT5 are read)` | Save that texture in one of those formats, or as PNG. |
| `--name …: lower case letters, digits and dashes` | `my-map`, not `My Map`. |
| `… starts: Skirmish needs two` (the tool goes on) | Write at least two `startPos` into `teams` in `mapinfo.lua`. |

And from the client: `no map … (there are: …)` lists the names that it knows. Give `--map` one of them, or the folder's path.

## Share it

Check first that the map's licence lets you. Then pack the folder into one file:

```sh
ae-tool pack ~/ae-maps/altair altair.aemap
```

Others open it with `ae-client --map altair.aemap`, or put it into their folder of maps. For a network game every player needs the same
file: [multiplayer.md](multiplayer.md).

No converted map is in this repository, and none should be added to it.

# How it works

The rest of this page is reference: what the tool makes of each part of a map, and why.

## What becomes of what

| Recoil | Here |
|---|---|
| heights (`.smf`, with `mapinfo.lua`'s `minheight` and `maxheight`) | `height.png` over `map.json`'s `heights`, as high as there, corner for corner: both engines have square cells 8 units a side |
| water, at height 0 | `water_level`; the lowest ground is at 5 m |
| water up to 20 m deep, which Beyond All Reason's land units wade | up to 1.9 m deep, as land units wade 2 m here; the bed under it is 18.1 m higher |
| slopes | cells steeper than 45 degrees are solid, as on the Mesas |
| terrain types: speeds, hardness, `maphardness` | a type's `cost` (the slower of tanks and bots) and `hardness` (100 there is 1 here) |
| the texture over the map, its normals, four detail textures and their distribution | the map's own colours, `tint.ktx2`, as fine as there, and a tileset of its own for what is finer |
| start points | the same, the bases first: the two farthest apart on the land with most starts, or of all when no land has two. One not on open ground is moved there |
| what stands on it (`.smf`, `featureplacer/set.lua`, SpringBoard's `model.lua`) and whose model the map has | props of the map's own ([below](#props-of-the-maps-own)): a quarter as large (`--props`), trees and other plants 0.15 (`--trees`; Recoil's trees are 40 to 210 m high) |
| trees whose model it has not, `treetype0` to `15` among them | the engine's firs, which are Recoil's standard trees (below); a bare or burnt one is Skirmish's dead tree |
| rocks and crystals whose model is Beyond All Reason's | Skirmish's boulders, a quarter as large; crystals that the tool makes, of the colour the name says |
| the minimap | the menu's picture |

Left out: metal and geothermal vents (Skirmish has no economy), other features (counted in the output), the water's, sky's and
sun's settings, grass, and whatever the map's Lua does. The Lua is read as data and never run, so a value that is computed is
taken as not there.

## The look

A map here names a material per cell, and may bring its ground's colours as one texture ([tilesets.md](tilesets.md) § A map's
own colours). So the map's texture (the painting, a texel a metre) becomes `tint.ktx2`, and what Recoil
adds to it close up (the detail textures) goes into the materials, fitted to it, for the game's own shader.

- **The colours** are the painting texel for texel, without its painted light (below), in its own format: BC1, with every mip. A
  block starts from the painting's own (which texel has which of the block's four colours), so little is lost twice. A
  highlight on an edge that faces away from that light is no shade to lift, so nothing gets more than 15% brighter than the
  ground around it by it. The mips are means of the sRGB values, as Recoil's are. They take 10.7 MB on the GPU on a map of 512
  cells, 24 MB on 768 and 96 MB on 1,536.
- **Groups.** The cells of the ground are grouped by their colour and by how much of each detail texture they have (k-means,
  where what covers little of the map counts for more than its cells), into at most eleven groups. Each is a layer.
- **A layer's texture** is a tile 48, 64 or 96 m wide, woven from patches of the map's own normals (`detailNormalTex`) where the
  group is (image quilting, `weave.rs`). Over it come the map's detail textures, mixed at the group's mean weights as Recoil
  mixes them: their normals, and their alpha as grain, as strong as there (`--grain`: a multiple of that).
- **Between groups** the cells are diffused (Floyd and Steinberg, damped): over a few cells the materials' mean colour is the
  painting's, so what fades there fades here. The colours hide the cells' borders: what changes there is the grain.
- **Cliffs** start at 47 degrees and are of Skirmish's own scanned rock (`mars`), in the painting's broad colours: Recoil lays
  everything on from above, which draws it out down a steep face. The package has a copy of that layer, without its strata.
- **Painted light.** Most paintings have sunlit and shaded sides in them, which the game's own sun would shade again. So the
  tool fits how the painting's brightness follows the side the ground faces, and divides it out before grouping. The fit is to
  the painting, as its light can come from another side than the map's sun (Into Battle, Flats and Forests). It is 87% of the
  brightness on Geyser Plains, 44% on Altair Crossing and 1 to 2% on Callisto and Evad River. Painted crevices and cast shadows stay.
- **Colour space.** Recoil has no linear light: it filters, adds grain to and lights a texture's sRGB values as they are. So all of
  this is done on those values, and a layer is scaled until its mean in linear light, which is what shows from afar here, is that
  of its values' mean.
- **Light.** The colours take the tint of the map's own sun and ambient light. Brightness is the game's: its exposure makes
  a dark map lighter than it is in Recoil.

**Sides.** A map has the sides it has in Recoil. Of the 220 maps of Beyond All Reason that were at hand (the site lists
230), 89 are not square. Only the menu's picture is square, with the map in the middle of it.

## Props of the map's own

A prop's kind is the game's or the map's. The game's are in `content/data/props.json` with models in
`content/models/props/`; a map may bring `data/map_props.json`, of the same form, and `models/props/<kind>.aemodel`. Its kinds come after
the game's, and one with the name of a game's is refused. The importer writes both (`s3o.rs`, `own.rs`): it makes a model and its textures a binary glTF,
with the glow, metalness and roughness of Recoil's second texture, converts that as `ae-tool model convert` does (`--gltf DIR` keeps the files), and measures what stands in units' way and what stops shots on the
model as it is drawn. What its definition calls `blocking = false` any land unit flattens (hovercraft steer around it, as around trees); the rest is as strong as Skirmish's boulders. At most 48
kinds, those with most first: of a map with more, the rarest are drawn as the kind most like them (of the same texture and the same part of it), each at its own size. So all that stands on
Flats and Forests (3,578, of 77 kinds), Hide and Seek (1,667 and 112 crystals, 58 kinds), Angel Crossing (1,219), Evad River (885), Altair Crossing (526), Quicksilver
(351) and Red Triangle (128) is the maps' own, but for the crystals.

## Trees

Their leaves are cards, cut out where the second texture's alpha is under a half, as in Recoil. Their glTF has two more levels of detail,
made by the rule of `tools/props/plants.py`: a half and a quarter of the cards, each larger. A tree is as strong as Skirmish's, burns, and falls over; that the client knows by
`tree` in its kind's name, so the tool puts it there. It leaves no wreck. The textures are so dark (1 to 2% of the light) that the grey 4% which
any surface here reflects made them grey: a plant is said to be 0.6 metallic, which gives most of that its own colour, and its texture is made lighter, the darkest most.

## Standard trees

Recoil has four firs of its own, which a map gets by the names `treetype0` to `treetype15`. They are 0 A.D.'s, by Wildfire
Games, adapted by Beherith, under CC BY-SA 3.0, so the engine has them too: three models (one of the four is another, 1.3 times as large) in the package
`packages/standard` (`ae-standard`, a `library`; its `LICENSE.md` has the authors). A living tree whose model a map lacks is one of them. The map's
`manifest.json` then depends on `ae-standard@1`, and the map has only what the game is told of them (`data/map_props.json`), not the
models. `ae-client`, `ae-headless` and the importer find the package by themselves: in `packages/` beside the program, as in a release, else in
the source tree. None of the fourteen maps has a tree without a model, so none depends on it.

## Models that are not taken

The models that maps only name are Beyond All Reason's own, under a licence (CC BY-NC-ND) that keeps them out of other games, so they
are not taken: the crystals of Argent Strata (341) and Hide and Seek (112), for which the tool makes its own (`own.rs`, `crystal`), and the rocks of All That Glitters and
Ascendancy, for which Skirmish's boulders stand.

## Known

Metal spots
are in the maps' textures, so they show. On cliffs hundreds of metres high (Ascendancy) the rock's
tile repeats visibly.

## Converted so far

Fourteen maps of <https://www.beyondallreason.info/maps> (2027-01-01; 24 to 110 MB a package, all at full size, 32 MB of layers on the GPU where there are twelve, and the colours):

| Map | Cells | Ground, m | Water | The bases, on foot |
|---|---|---|---|---|
| Altair Crossing 4.1 | 512 | 5 to 172 | dry | connected |
| Geyser Plains 1.2.1 | 512 | 5 to 164 | under 1% | connected |
| Into Battle Redux | 768 | 5 to 132 | dry | connected |
| Flats and Forests 2.2 | 1,536 | 5 to 181 | dry | connected |
| Evad River Confluence 2 | 640 | 5 to 234 | 28% | apart: a deep river |
| Silent Sea | 896 | 5 to 225 | 65% | apart: islands |
| Red Triangle Remake 1.3 | 1,152 | 5 to 283 | 74% | connected (three of the nine starts are on small islands) |
| Callisto | 896 | 5 to 242 | 6% | connected |
| Quicksilver Remake | 896 | 5 to 392 | 50% | connected |
| Hide and Seek 2.2.3 | 896 | 5 to 408 | dry | connected |
| Argent Strata 1.1 | 1,024 | 5 to 359 | 27% | connected |
| Angel Crossing 1.5.1 | 1,024 | 5 to 563 | 26% | connected |
| All That Glitters 2.2.3 | 768 by 1,280 | 5 to 384 | dry | connected |
| Ascendancy 2.2 | 1,536 | 5 to 4,217 | 11% | connected |

All were converted once more with their sides and props as they are now, and drawn in the client, with no validation messages. The sim's digests
are the same at 1 and 4 workers on Altair Crossing, Evad River, Quicksilver, Red Triangle, Hide and Seek and All That Glitters (200 ticks), and on
Ascendancy and Angel Crossing (300), at about 5,000 units a side. No match was played on any of them.

Four that are not square were converted to check that (2027-01-01) and drawn, with no validation messages: Great Divide V1 (384
by 512 cells), Coast To Coast 1.0 (768 by 512), All That Glitters 2.2.3 (768 by 1,280) and Speed Metal 2 (1,664 by 256). On the
first three, 900 ticks of two bots with 500 units a side have the same digest at 1 and 4 workers.

## The code

`bins/ae-tool/src/map_import/`: `smf.rs` (the archive, `.smf`, `.smt`), `lua.rs`, `picture.rs` (DDS, DXT1), `s3o.rs` and `own.rs` (the map's own models), `look.rs`
(the tileset and the colours), `tint.rs` (their file), `mod.rs` (the land, types, starts, props).
