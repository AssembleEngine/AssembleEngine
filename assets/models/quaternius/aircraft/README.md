# Quaternius aircraft

Two ships, a dragon and a bat by Quaternius, the sources of the models of four of Skirmish's aircraft
(`games/skirmish/content/models/*.aemodel`); `LICENSE.md` says where they come from and under what
licence.

| File | Skirmish def | What it is |
|---|---|---|
| `jet.glb` | `jet` | allyteam 0's fixed-wing aircraft |
| `gunship.glb` | `gunship` | allyteam 0's gunship |
| `drake.glb` | `drake` | the `gunship` of allyteam 1 |
| `imp.glb` | `imp` | allyteam 1's scout |

Each is the `.glb` published on Poly Pizza (`downloads/`, the URLs are in `LICENSE.md`), turned about
its middle and given places for its guns and engine by `tools/aircraft.py`. The dragon and the bat keep only the
animations the game plays (`tools/glb_clips.py`). The side's colour (`docs/models.md`) is on the ships'
orange and green paint, and on the dragon's wings and back and the bat's skin (`tools/team_parts.py`):

```sh
A=assets/models/quaternius/aircraft
python3 -I tools/aircraft.py downloads/jet.glb $A/jet.glb --centre 0,0.6,0.3 --paint orange \
    --mount Gun=0,0.3,6.6 --mount Rail.L=4,0.4,1.4 --mount Rail.R=-4,0.4,1.4 \
    --mount Bay=0,-0.4,0.2 --mount Engine=0,0.9,-4.1
python3 -I tools/aircraft.py downloads/gunship.glb $A/gunship.glb --centre 0,0.3,0 --paint green \
    --mount Gun=0,-1.0,1.9 --mount Pod.L=2.1,1.3,1.4 --mount Pod.R=-2.1,1.3,1.4 --mount Engine=0,0.6,-2.1

python3 -I tools/glb_clips.py downloads/drake.glb clips.glb 'Fly=CharacterArmature|Flying_Idle' \
    'Shoot=CharacterArmature|Headbutt' 'Death=CharacterArmature|Death'
python3 -I tools/aircraft.py clips.glb turned.glb --centre 0,1.3,0.2 --pitch 0
python3 -I tools/team_parts.py turned.glb $A/drake.glb Dragon_Main \
    Wing1 Wing2 Wing3 Wing4 Shoulder UpperArm Neck Torso Body1 Body2

python3 -I tools/glb_clips.py downloads/imp.glb clips.glb 'Fly=CharacterArmature|Fast_Flying' \
    'Death=CharacterArmature|Death'
python3 -I tools/aircraft.py clips.glb turned.glb --centre 0,2.0,0
python3 -I tools/team_parts.py turned.glb $A/imp.glb Goleling_Main \
    Wing1 Wing2 Wing3 Wing4 Neck Head Torso Body1
```

The content is reconverted from here, each with the footprint its unit's radius is fitted to given
(their boxes would count the wing tips):

```sh
for m in jet:4.17 gunship:4.17; do
    ae-tool model convert --footprint ${m#*:} $A/${m%:*}.glb games/skirmish/content/models/${m%:*}.aemodel
done
ae-tool model convert --stance Fly --footprint 1.72 $A/drake.glb games/skirmish/content/models/drake.aemodel
ae-tool model convert --stance Fly --footprint 1.5 $A/imp.glb games/skirmish/content/models/imp.aemodel
```

The other two are in `assets/models/wyvern` (allyteam 1's `dragon`) and `assets/models/drone` (allyteam 0's scout).

This reproduces the committed `.aemodel` files byte for byte (`cargo test -p ae_gltf --test content
-- --ignored`).
