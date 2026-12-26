# LICENSE file for the models: alien, demon, orc, frog

`alien.aemodel`, `demon.aemodel`, `orc.aemodel` and `frog.aemodel` are four monsters by Quaternius,
converted. Poly Pizza, where they were downloaded, marks each "Public Domain (CC0)";
`assets/models/quaternius/monsters/LICENSE.md` lists the pages. By their upload date they appear
to be of Quaternius' "Ultimate Monsters" pack (October 2022,
https://quaternius.com/packs/ultimatemonsters.html, listed as CC0 there).

License: CC0 1.0 Universal (CC0 1.0) Public Domain Dedication
https://creativecommons.org/publicdomain/zero/1.0/

[SPDX license identifier: "CC0-1.0"]

Each kept its `Idle`, `Run`, `Punch` (as `Shoot`) and `Death` animations (`tools/glb_clips.py`)
in `assets/models/quaternius/monsters/` and was given a team-coloured part (`tools/team_parts.py`), then was converted standing in `Idle` with a given
footprint (that directory's `README.md` has each one's):

```sh
ae-tool model convert --stance Idle --footprint 1.26 assets/models/quaternius/monsters/demon.glb games/skirmish/content/models/demon.aemodel
```
