# LICENSE file for the models: boulder_a, boulder_b, boulder_c, outcrop, slab, cliff_a, cliff_b, log, dead_tree_a, dead_tree_b, tree_a, tree_b; the decor's stone_a, stone_b, branch, tumbleweed, dry_bush, dry_grass, grass (`client/decor/`)

The rocks and the log are scans, and the plants' leaves, twigs and bark are cut from scans' textures, from Poly Haven (https://polyhaven.com), published under CC0 1.0
(https://polyhaven.com/license):

| Model | Scan | By |
|---|---|---|
| boulder_a | [Namaqualand Boulder 03](https://polyhaven.com/a/namaqualand_boulder_03) | Jenelle van Heerden (modeling), Dario Barresi (photography) |
| boulder_b, stone_a | [Namaqualand Boulder 04](https://polyhaven.com/a/namaqualand_boulder_04) | Jenelle van Heerden |
| boulder_c | [Namaqualand Boulder 06](https://polyhaven.com/a/namaqualand_boulder_06) | Jenelle van Heerden (modeling), Greg Zaal (photography) |
| outcrop | [Namaqualand Boulder 02](https://polyhaven.com/a/namaqualand_boulder_02) | Rico Cilliers (modeling), Greg Zaal (photography) |
| slab, stone_b | [Namaqualand Boulder 05](https://polyhaven.com/a/namaqualand_boulder_05) | Jenelle van Heerden (modeling), Dario Barresi (photography) |
| cliff_a | [Namaqualand Cliff 01](https://polyhaven.com/a/namaqualand_cliff_01) | Rico Cilliers (modeling), Jenelle van Heerden (photography) |
| cliff_b | [Namaqualand Cliff 02](https://polyhaven.com/a/namaqualand_cliff_02) | Rico Cilliers (modeling), Dario Barresi (photography) |
| log | [Dead Tree Trunk 02](https://polyhaven.com/a/dead_tree_trunk_02) | Rico Cilliers (processing), Jenelle van Heerden (photography) |
| tree_a, tree_b (leaves) | [Jacaranda Tree](https://polyhaven.com/a/jacaranda_tree) | Rico Cilliers, Rob Tuytel (guidance) |
| every tree's bark; dead_tree_a, dead_tree_b, branch, tumbleweed, dry_bush (twigs) | [Searsia Burchellii](https://polyhaven.com/a/searsia_burchellii) | James Ray Cock (modeling), Jenelle van Heerden (photography) |
| dry_grass, grass | [Grass Medium 01](https://polyhaven.com/a/grass_medium_01) | Rico Cilliers (modeling), Rob Tuytel (photography) |

[SPDX license identifier: "CC0-1.0"]

Changed: the meshes reduced to 2,000 to 8,000 triangles (the stones 400), with coarser levels of detail, and their
normals put into the normal maps; the colour matched
to the `mars` tileset's rock and darkened by the scans' occlusion; the roughness one value a model. The plants' shapes are generated (`tools/props/plants.py`), the colours of their parts changed.

`tools/props/build.sh WORK_DIR` fetches the scans, checks them against `sources.txt` and rebuilds these files.
