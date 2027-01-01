# The drone

`drone.glb` is the source of `games/skirmish/content/models/drone.aemodel`, allyteam 0's scout:
"Anti-Gravity Drone" by Adam Marc Williams (CC BY 3.0, `LICENSE.md`). `tools/aircraft.py` puts its
side's colour on its arms and its ring and marks where it smokes from when it is hurt:

```sh
python3 -I tools/aircraft.py downloads/drone.glb assets/models/drone/drone.glb --centre 0,0,0 \
    --part mat15 --mount Engine=0,0.05,0
ae-tool model convert --footprint 0.6 assets/models/drone/drone.glb \
    games/skirmish/content/models/drone.aemodel
```

This reproduces the committed `.aemodel` byte for byte (`cargo test -p ae_gltf --test content -- --ignored`).
