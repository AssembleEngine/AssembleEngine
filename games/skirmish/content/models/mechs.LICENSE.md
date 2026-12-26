# LICENSE file for the models: george, leela, mike, stan

`george.aemodel`, `leela.aemodel`, `mike.aemodel` and `stan.aemodel` are the four mechs of
Quaternius' "Animated Mech Pack" (March 2021, https://opengameart.org/content/animated-mech-pack),
converted. The pack's License.txt:

> LowPoly Models by @Quaternius
>
> License: CC0 1.0 Universal (CC0 1.0) Public Domain Dedication
> https://creativecommons.org/publicdomain/zero/1.0/

[SPDX license identifier: "CC0-1.0"]

Each was exported from the pack's `.blend` with its `Idle`, `Run`, `Shoot` and `Death` actions
(`tools/blender/export_glb.py`) to `assets/models/quaternius/`, then converted standing in `Idle`:

```sh
blender -b Stan.blend --python tools/blender/export_glb.py -- stan.glb Idle Run Shoot Death
python3 -I tools/metal_map.py stan.glb stan.glb   # Stan only: its metallic-roughness texture
python3 -I tools/team_mask.py stan.glb stan.glb   # its team-colour mask (the others': assets/models/quaternius/README.md)
ae-tool model convert --stance Idle assets/models/quaternius/stan.glb games/skirmish/content/models/stan.aemodel
```
