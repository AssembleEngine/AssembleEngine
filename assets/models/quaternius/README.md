# Quaternius mechs

The four mechs of Quaternius' "Animated Mech Pack" (March 2021,
https://opengameart.org/content/animated-mech-pack), exported from the pack's `.blend` files with
their `Idle`, `Run`, `Shoot` and `Death` actions. They are the sources of Skirmish's unit models
(`games/skirmish/content/models/*.aemodel`); `LICENSE.md` keeps the pack's licence.

| File | Mech | Skirmish def |
|---|---|---|
| `leela.glb` | Leela (no arms) | `fox` |
| `mike.glb` | Mike | `big_fox` |
| `george.glb` | George | `marsh_fox` |
| `stan.glb` | Stan | `gunner` |

Each was exported by `tools/blender/export_glb.py`, which gives a material whose surface is not a
Principled BSDF one fed by its image texture (Blender's glTF exporter drops a Diffuse BSDF's
texture):

```sh
blender -b Stan.blend --python tools/blender/export_glb.py -- stan.glb Idle Run Shoot Death
```

`stan.glb` also has a metallic-roughness texture, made from the colours of its base texture
(needs Pillow and numpy; run again on its own output, it replaces the map):

```sh
python3 -I tools/metal_map.py stan.glb stan.glb
```

Each has a team-colour mask in the alpha of its base texture, over some of its paint, which is
grey there (`docs/models.md`). It is made from the exported file, once (Stan's after its map):

```sh
python3 -I tools/team_mask.py george.glb george.glb
python3 -I tools/team_mask.py stan.glb stan.glb
python3 -I tools/team_mask.py mike.glb mike.glb primer "green paint"
python3 -I tools/team_mask.py leela.glb leela.glb "orange paint" marking
```

The content is reconverted from here, standing in `Idle`:

```sh
for m in leela mike george stan; do
    ae-tool model convert --stance Idle assets/models/quaternius/$m.glb games/skirmish/content/models/$m.aemodel
done
```

This reproduces the committed `.aemodel` files byte for byte (`cargo test -p ae_gltf --test content
-- --ignored`).
