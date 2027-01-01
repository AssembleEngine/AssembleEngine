# Skirmish's navies

The sources of the ships, submarines, crawlers and shipyards of `games/skirmish/content/models`. `LICENSE.md` has
where the originals are from and who made them; each was downloaded as a `.glb` from its page.

`tools/blender/naval.py` turns an original into the `.glb` here (its bow, origin, paint, bones and clips; its
header has the bones), and `tools/blender/yards.py` makes the two yards from nothing. Run with Blender 5.3:

```sh
blender -b --factory-startup --python tools/blender/naval.py -- battleship IN.glb assets/models/naval/battleship.glb
blender -b --factory-startup --python tools/blender/yards.py -- shipyard assets/models/naval/shipyard.glb
```

The content is converted from here. A unit of radius r is drawn r / footprint times its model:

```sh
ae-tool model convert --stance Idle --footprint 1.2 assets/models/naval/battleship.glb games/skirmish/content/models/battleship.aemodel
ae-tool model convert --stance Idle --footprint 1.15 assets/models/naval/submarine.glb games/skirmish/content/models/submarine.aemodel
ae-tool model convert --stance Idle --footprint 1.35 assets/models/naval/crawler.glb games/skirmish/content/models/crawler.aemodel
ae-tool model convert --stance Idle --footprint 1.2 assets/models/naval/galleon.glb games/skirmish/content/models/galleon.aemodel
ae-tool model convert --stance Idle --footprint 1.35 assets/models/naval/shark.glb games/skirmish/content/models/shark.aemodel
ae-tool model convert --stance Idle --footprint 0.75 assets/models/naval/crab.glb games/skirmish/content/models/crab.aemodel
for m in shipyard wharf; do
    ae-tool model convert --footprint 20 assets/models/naval/$m.glb games/skirmish/content/models/$m.aemodel
done
```
