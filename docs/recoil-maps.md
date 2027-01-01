# Maps from Recoil

`ae-tool map-import` turns a map of the Recoil engine (Spring, Beyond All Reason) into a map package for Skirmish.

```sh
ae-tool map-import altair_crossing_v4.1.sd7 ~/ae-maps/altair     # an archive (.sd7, .sdz), or a directory it was unpacked to
ae-client --packages ~/ae-maps --menu                            # the maps of that directory are in the menu's list
ae-client --map ~/ae-maps/altair                                 # or straight onto one
```

| Option | |
|---|---|
| `--name NAME` | the package's name (default: `bar-` and the map's own) |
| `--scale S` | the whole map smaller or larger, heights too, so every slope stays; rounded so that both sides are whole sectors of 64 cells |
| `--sheet FILE.png` | the map's texture, and beside it the colours its cells have here |

**A converted map is its authors' work.** Their licence holds for the package as for the map, and it is not known to
the tool. No converted map is in this repository.

Code: `bins/ae-tool/src/map_import/`: `smf.rs` (the archive, `.smf`, `.smt`), `lua.rs`, `picture.rs` (DDS, DXT1), `s3o.rs` and `own.rs` (the map's own models), `look.rs`
(the tileset and the colours), `tint.rs` (their file), `mod.rs` (the land, types, starts, props).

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
| what stands on it (`.smf`, `featureplacer/set.lua`, SpringBoard's `model.lua`) and whose model the map has | props of the map's own (below): a quarter as large (`--props`), trees and other plants 0.15 (`--trees`; Recoil's trees are 40 to 210 m high) |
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

- **Sides.** A map has the sides it has in Recoil. Of the 220 maps of Beyond All Reason that were at hand (the site lists
  230), 89 are not square. Only the menu's picture is square, with the map in the middle of it.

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

**Props of the map's own.** A prop's kind is the game's or the map's. The game's are in `content/data/props.json` with models in
`content/models/props/`; a map may bring `data/map_props.json`, of the same form, and `models/props/<kind>.aemodel`. Its kinds come after
the game's, and one with the name of a game's is refused. The importer writes both (`s3o.rs`, `own.rs`): it makes a model and its textures a binary glTF,
with the glow, metalness and roughness of Recoil's second texture, converts that as `ae-tool model convert` does (`--gltf DIR` keeps the files), and measures what stands in units' way and what stops shots on the
model as it is drawn. What its definition calls `blocking = false` any land unit flattens (hovercraft steer around it, as around trees); the rest is as strong as Skirmish's boulders. At most 48
kinds, those with most first: of a map with more, the rarest are drawn as the kind most like them (of the same texture and the same part of it), each at its own size. So all that stands on
Flats and Forests (3,578, of 77 kinds), Hide and Seek (1,667 and 112 crystals, 58 kinds), Angel Crossing (1,219), Evad River (885), Altair Crossing (526), Quicksilver
(351) and Red Triangle (128) is the maps' own, but for the crystals.

**Trees.** Their leaves are cards, cut out where the second texture's alpha is under a half, as in Recoil. Their glTF has two more levels of detail,
made by the rule of `tools/props/plants.py`: a half and a quarter of the cards, each larger. A tree is as strong as Skirmish's, burns, and falls over; that the client knows by
`tree` in its kind's name, so the tool puts it there. It leaves no wreck. The textures are so dark (1 to 2% of the light) that the grey 4% which
any surface here reflects made them grey: a plant is said to be 0.6 metallic, which gives most of that its own colour, and its texture is made lighter, the darkest most.

**Standard trees.** Recoil has four firs of its own, which a map gets by the names `treetype0` to `treetype15`. They are 0 A.D.'s, by Wildfire
Games, adapted by Beherith, under CC BY-SA 3.0, so the engine has them too: three models (one of the four is another, 1.3 times as large) in the package
`packages/standard` (`ae-standard`, a `library`; its `LICENSE.md` has the authors). A living tree whose model a map lacks is one of them. The map's
`manifest.json` then depends on `ae-standard@1`, and the map has only what the game is told of them (`data/map_props.json`), not the
models. `ae-client`, `ae-headless` and the importer find the package by themselves: in `packages/` beside the program, as in a release, else in
the source tree. None of the fourteen maps has a tree without a model, so none depends on it.

The models that maps only name are Beyond All Reason's own, under a licence (CC BY-NC-ND) that keeps them out of other games, so they
are not taken: the crystals of Argent Strata (341) and Hide and Seek (112), for which the tool makes its own (`own.rs`, `crystal`), and the rocks of All That Glitters and
Ascendancy, for which Skirmish's boulders stand.

**Known.** Metal spots
are in the maps' textures, so they show. On cliffs hundreds of metres high (Ascendancy) the rock's
tile repeats visibly.
