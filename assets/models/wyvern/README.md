# The wyvern

`dragon.glb` is the source of `games/skirmish/content/models/dragon.aemodel`, allyteam 1's fixed-wing
aircraft: "Dragon Rigged" by na3ee1 (CC BY 3.0, `LICENSE.md`). It was published with a skeleton and no
animation; `tools/wyvern.py` makes its clips and puts its side's colour on its wings, and
`tools/aircraft.py` turns it about its middle:

```sh
python3 -I tools/wyvern.py downloads/wyvern.glb clips.glb
python3 -I tools/aircraft.py clips.glb assets/models/wyvern/dragon.glb --centre 0,2.5,0.4
ae-tool model convert --stance Fly --footprint 4.4 assets/models/wyvern/dragon.glb \
    games/skirmish/content/models/dragon.aemodel
```

This reproduces the committed `.aemodel` byte for byte (`cargo test -p ae_gltf --test content -- --ignored`).
