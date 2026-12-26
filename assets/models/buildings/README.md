# Skirmish's production buildings

The sources of the two models Skirmish draws its factories with
(`games/skirmish/content/models/station.aemodel` and `altar.aemodel`):

| File | Building | Skirmish def | Original |
|---|---|---|---|
| `station.glb` | the robots' assembly station | `factory` | "Build Station" by Heathal, https://opengameart.org/content/build-station |
| `altar.glb` | the demons' altar | `den` | "Altar" by mess110, https://opengameart.org/content/altar |

Both originals are CC0 (`LICENSE.md`). Each is a `.blend` with one mesh and one flat 1024² colour
map. `tools/blender/buildings.py` keeps the mesh and its UVs, centres it on its footprint, makes
its edges over 30 degrees hard and paints new textures: base colour and normal map (1024²),
metallic-roughness and emission (512²). The base colour's alpha is the mask of the side's colour, on
the station's arch and the altar's pillars, which are grey (`docs/models.md`). The station is also scaled by 0.8, to keep it under 4 units,
where half-float positions get coarser; the game sizes a model by its footprint. It was run with Blender 5.3 on the downloaded files:

```sh
blender -b --factory-startup --python tools/blender/buildings.py -- \
    station "build station.blend" "build station texture.png" assets/models/buildings/station.glb
blender -b --factory-startup --python tools/blender/buildings.py -- \
    altar altar.blend altar.png assets/models/buildings/altar.glb
```

A last argument `b` or `c` paints another look of the building (`STATION` and `ALTAR` in the
script; the default is `a`).

The content is converted from here:

```sh
for m in station altar; do
    ae-tool model convert assets/models/buildings/$m.glb games/skirmish/content/models/$m.aemodel
done
```
