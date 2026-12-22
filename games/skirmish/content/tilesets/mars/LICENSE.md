# LICENSE file for the tileset: mars

The ground textures are scans from Poly Haven (https://polyhaven.com), published under CC0 1.0
(https://polyhaven.com/license):

| Layer | Scan | By |
|---|---|---|
| sand, rippled sand | [Park Sand](https://polyhaven.com/a/park_sand) | Amal Kumar |
| rock | [Cliff Side](https://polyhaven.com/a/cliff_side) | James Ray Cock and Dario Barresi (photography), Jenelle van Heerden (processing) |
| talus | [Rock Face 04](https://polyhaven.com/a/rock_face_04) | Dimitrios Savva |
| stony ground | [Dry Ground Rocks](https://polyhaven.com/a/dry_ground_rocks) | Rob Tuytel |
| meadow | [Sparse Grass](https://polyhaven.com/a/sparse_grass) | Amal Kumar |

[SPDX license identifier: "CC0-1.0"]

Changed: every scan is tinted, its height stretched over the full range, and encoded to BC7 with
its mips. The two sand layers are generated over the sand scan (colour streaks, small ripples,
grit and the ridges). The meadow is the grass scan's blades over the generated sand. The stone slabs and the road pebbles are generated, from no scan
(`tools/tilesets/mars/stones.py`).

`tools/tilesets/mars/build.sh WORK_DIR` fetches the scans, checks them against `sources.txt` and
rebuilds these files.
