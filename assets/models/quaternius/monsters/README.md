# Quaternius monsters

Four monsters by Quaternius, the sources of the models Skirmish's allyteam 1 fields
(`games/skirmish/content/models/*.aemodel`); `LICENSE.md` says where they come from and under what
licence.

| File | Monster | Skirmish def | The mech def it plays |
|---|---|---|---|
| `alien.glb` | Alien | `alien` | `fox` (Scout) |
| `demon.glb` | Demon (a trident in its left hand) | `demon` | `gunner` (Scout) |
| `orc.glb` | Orc (an axe in its left hand) | `orc` | `big_fox` (Heavy) |
| `frog.glb` | Frog | `frog` | `marsh_fox` (Amphibious) |

Each is the `.glb` Quaternius published on Poly Pizza (the URLs are in `LICENSE.md`), with only
the animations the game plays kept and renamed by `tools/glb_clips.py` (the buffer repacked
without the rest; meshes, skins, nodes and materials as published, but for the part below). The game's `Shoot` is the
monster's punch:

```sh
for m in alien demon orc frog; do
    python3 -I tools/glb_clips.py downloads/$m.glb assets/models/quaternius/monsters/$m.glb \
        'Idle=CharacterArmature|Idle' 'Run=CharacterArmature|Run' \
        'Shoot=CharacterArmature|Punch' 'Death=CharacterArmature|Death'
done
```

Then part of each one's skin was given the material that shows its side's colour (`docs/models.md`):

```sh
for m in alien:Alien demon:Demon orc:Orc frog:Frog; do
    f=assets/models/quaternius/monsters/${m%:*}.glb
    python3 -I tools/team_parts.py $f $f ${m#*:}_Main \
        Torso Abdomen Hips Body Neck Shoulder UpperArm UpperLeg
done
```

The content is reconverted from here, standing in `Idle`, each with the footprint its unit's radius
is fitted to given rather than taken from its box (the A-pose arms and the weapons would make the
monsters small), so that each is drawn about as tall as the mech it stands in for:

```sh
for m in alien:1.08 demon:1.26 orc:1.57 frog:0.811; do
    ae-tool model convert --stance Idle --footprint ${m#*:} \
        assets/models/quaternius/monsters/${m%:*}.glb games/skirmish/content/models/${m%:*}.aemodel
done
```

| Monster | Footprint given (its box's) | Height drawn (the mech's) |
|---|---|---|
| Alien | 1.08 (1.61) | 7.8 m (Leela 7.8 m) |
| Demon | 1.26 (2.03) | 6.9 m (Stan 6.9 m) |
| Orc | 1.57 (1.65) | 9.6 m (Mike 9.6 m) |
| Frog | 0.811 (1.61) | 10.8 m (George 10.8 m) |

Drawn at that size they reach past their units' radius across the ground: the Alien 1.5 times, the
Demon 1.6, the Orc 1.05, the Frog 2.0 (their boxes' half widths over the given footprint).

The four share one rig (43 joints, five-fingered hands) and its clips. The Demon and the Orc carry
their weapon as a second mesh with a skin of its own over the same joints, so their models have 86
joints: the weapon's inverse bind matrices differ from the body's (they hold the weapon mesh's own
bind), so the two skins cannot simply be merged.
