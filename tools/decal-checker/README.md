# Decal checker

Test decals for looking at how the client draws decals: 8×8 cells named A1 to H8 (letter: row,
number: column), the four centre ones orange and red. Two sets share the colour map and differ in
the surface texture, `a_checker_mat.tga` (linear height, metalness, roughness and glow in RGBA):

- `atlas/` has the same neutral surface everywhere, to look at the mapping alone.
- `atlas-full/` tests every channel, each in its own cells:

| Cells | Channel | Content |
| --- | --- | --- |
| B2–B7 | roughness | 0 to 1 in fifths, dielectric |
| C2–C7 | roughness | 0 to 1 in fifths, metal |
| D2, E2, D7, E7 | metalness | 1/4, 1/2, 3/4, 1 |
| D3–D6, E3–E6 | glow | 1/4 to 1 along D, 1 to 1/4 along E (1/4 is too cold to see) |
| F2–F7 | height | raised block, sunken block, dome, bowl, pyramid, pit |
| G2–G7 | height | ridge along u, ridge along v, diagonal ridge, ripples, stairs, raised label |

The rim cells (rows A and H, columns 1 and 8) stay neutral: the decal fades out there.

`generate.py` writes both sets (it needs Pillow and numpy).

## Look at it in the client

From the repository's root, one 40 m checker in front of the camera:

```sh
cargo run --release --bin ae-client -- --map land --units 0 \
  --scars tools/decal-checker/atlas-full \
  --set decals.place=1000,1000,20,20,0,2,1,0,0,0,1,1000,0,0,0.1875 \
  --camera 1000,1000,60,0.5,0.9 \
  --decal-relief rcsm
```

`--decal-relief off|normal|rcsm` selects the technique the client starts with and
`--decal-debug VIEW` a debug view. In the window:

- **F6** cycles the relief mode (off, normal mapping, RCSM); the title shows it.
- **F7** cycles the debug views.
- **F9** cycles the RCSM overlap policy.
- **X** sets off an explosion under the mouse cursor, which leaves a checker as its scar: the way
  to try cliffs and slopes.

[Terrain decal relief](../../docs/decal-relief.md) describes the modes, the views and the RCSM
options.

## Save images

One image per technique, without a window:

```sh
for mode in off normal rcsm; do
  cargo run --release --bin ae-client -- --map land --units 0 --no-audio \
    --scars tools/decal-checker/atlas-full \
    --set decals.place=1000,1000,20,20,0,2,1,0,0,0,1,1000,0,0,0.1875 \
    --camera 1000,1000,60,0.5,0.9 \
    --decal-relief $mode --capture-size 1600x1200 --capture /tmp/checker-$mode.ppm
done
```

## `decals.place`

Fifteen numbers a decal. Separate several decals with `;` and quote the setting.

| Values above | Meaning |
| --- | --- |
| `1000,1000` | position, world x and z in metres |
| `20,20` | half-sizes in metres |
| `0` | rotation in radians |
| `2` | atlas layer: 0 and 1 are the generated scorch and crater, 2 the first of `--scars` |
| `1` | opacity |
| `0,0,0` | fade-in, life and fade-out in seconds (all 0: it stays) |
| `1,1000` | glow (0 to 1) and the seconds it takes to fade (an explosion's scar: 2) |
| `0` | blend: 0 replaces the ground's colour, 1 multiplies it, as explosion scars do |
| `0,0.1875` | relief: 0 for a share of the decal's width (explosion scars use 0.1875), 1 for metres |
