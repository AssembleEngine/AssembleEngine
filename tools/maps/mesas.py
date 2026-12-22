#!/usr/bin/env python3
"""The Mesas map package (`games/skirmish/maps/mesas`), from noise.

    tools/maps/mesas.py OUT_DIR [--preview FILE.png] [--seed N]

1,024 cells (8.2 km) of two-tier mesas, rocky hills and sand flats, drawn with
the `mars` tileset. A river winds between the bases, through canyons where it
meets a mesa: a causeway crosses it in the middle and a ford on either side (units
wade 2 m), and each side has a pond. A half turn maps the ground onto itself, so both sides play
the same map. Each base has flat ground 850 m around it; sand drifted up some
of the cliffs makes the ramps. Cells steeper than 45 degrees are solid, for every class.
Ripples, broken rock, stones and meadow are materials of the map's cells (`paint.py` and `scatter.py`
suggest where); its props (rocks, trees) and its decor (stones, grass, dead wood) are `scatter.py`'s, the same
on both sides. Green grows along all the water, most at the ponds and at four stretches of the river (`GREEN`).

It refuses to write a map whose bases the heavy units cannot walk between.
Needs numpy and Pillow; the committed files are seed 7's.
"""
import argparse
import collections
import json
import pathlib
import sys

import numpy as np
from PIL import Image

import paint
import scatter

args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
args.add_argument("out", type=pathlib.Path)
args.add_argument("--preview", type=pathlib.Path, help="a shaded view; blue: heavy units cannot get there")
args.add_argument("--seed", type=int, default=7)
args = args.parse_args()
SEED = args.seed
cells = 1024; n = cells + 1; CELL = 8.0
BASE = 1500.0                       # both bases' distance from their corner's edges, metres
SIDE = cells * CELL
WATER = 12.0                        # the water's level, metres
FORD = 2050.0                       # the fords' distance from the causeway, along the river
DECK = 20.0                         # the causeway's top above the water
HARD = 20                           # how many times as hard to dig as the flats the mesas are
POND = (3300.0, 1500.0)             # side 0's
GREEN = [(-3150.0, 330.0), (-1080.0, 260.0), (1250.0, 300.0), (3350.0, 360.0)]   # where side 0's river banks are greenest: where along the river, how far
yy, xx = np.mgrid[0:n, 0:n] * CELL
def ss(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
half = ss(-500, 500, (xx + yy - SIDE) / np.sqrt(2))      # 0 on side 0's half, 1 on side 1's
def sym(a):
    return (1 - half) * a + half * a[::-1, ::-1]
def noise(freq, seed):
    r = np.random.default_rng([SEED, seed]); g = r.random((freq + 2, freq + 2))
    x = np.linspace(0, freq, n, endpoint=False); i = x.astype(int); f = x - i; f = f * f * (3 - 2 * f)
    a = g[np.ix_(i, i)]; b = g[np.ix_(i, i + 1)]; c = g[np.ix_(i + 1, i)]; d = g[np.ix_(i + 1, i + 1)]
    fy = f[:, None]; fx = f[None, :]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy
def fbm(freq, seed, octaves=4, gain=0.5):
    return sym(sum(noise(freq * 2 ** o, seed + o) * gain ** o for o in range(octaves)) / sum(gain ** o for o in range(octaves)))
def ridged(freq, seed, octaves=3, gain=0.5):
    return sym(sum((1 - np.abs(2 * noise(freq * 2 ** o, seed + o) - 1)) ** 2 * gain ** o for o in range(octaves)) / sum(gain ** o for o in range(octaves)))
def soft(a):                        # a 1-2-1 blur, twice: no cell-wide peaks
    for _ in range(2):
        for axis in (0, 1):
            a = (np.roll(a, 1, axis) + 2 * a + np.roll(a, -1, axis)) / 4
    return a
d0 = np.hypot(xx - BASE, yy - BASE); near = np.minimum(d0, d0[::-1, ::-1])
clear = 1 - ss(850, 1350, near)     # 1 on a base's ground
f = fbm(8, 1, 4) + 0.045 * (fbm(56, 20, 3) - 0.5) + 0.02 * (ridged(120, 25, 2) - 0.5)
f = f - 0.30 * clear
# the river's frame: u across it (from base 0 to base 1), v along it, d from its middle line
u = (xx + yy - SIDE) / np.sqrt(2); v = (xx - yy) / np.sqrt(2)
def bend(v):                        # odd, so the half turn keeps it; due south at the causeway
    return -v * np.exp(-(v / 480) ** 2) + 420 * np.sin(v / 620) * (1 - np.exp(-(v / 900) ** 2)) + 130 * np.sin(v / 233) * (1 - np.exp(-(v / 700) ** 2))
d = np.abs(u - bend(v)) / np.sqrt(1 + np.gradient(bend(np.arange(-6000, 6001.0)))[np.clip(np.round(v) + 6000, 0, 12000).astype(int)] ** 2)
width = 45 + 110 * fbm(22, 110, 2)                       # half of it, metres
def spot(x, y):                     # the distance from a place or its twin
    e = np.hypot(xx - x, yy - y); return np.minimum(e, e[::-1, ::-1])
ford = np.hypot(np.abs(v) - FORD, u - bend(v))           # from either ford's middle
pond = spot(*POND)
# open ground around the crossings and the ponds
for e, near_, far_ in ((ford, 300, 650), (np.hypot(u, v), 350, 800), (pond, 420, 700)):
    f = f - 0.30 * (1 - ss(near_, far_, e))
h = 7.0 * fbm(9, 40, 3) * (1 - 0.7 * clear)              # the flats: long swells
crag = ridged(192, 70, 1); broad = ridged(96, 71, 1)
rocky = ss(0.4, 0.6, fbm(28, 95, 2))
ramp = ss(0.56, 0.68, fbm(12, 90, 2))                    # where sand has drifted up a cliff
for level, (t, height) in enumerate([(0.53, 46.0), (0.61, 38.0)]):
    w = 0.015 + 0.085 * ramp
    h += height * ss(t, t + w, f)
    foot = ss(t - 0.06, t - 0.006, f) * (0.25 + 0.75 * rocky) * (1 - ss(t - 0.004, t + w * 0.25, f)) * (1 - 0.9 * ramp)
    h += foot * (34.0 * crag * broad + 12.0 * broad - 2.0)
    h += 2.5 * ss(t + w, t + w + 0.06, f) * fbm(40, 60 + level, 3)
hill = ss(0.60, 0.80, fbm(22, 80, 3)) * (1 - ss(0.45, 0.52, f)) * (1 - ss(0.0, 0.4, clear))
h += soft(hill * (10.0 + 50.0 * ridged(80, 84, 2, 0.5) + 14.0 * crag * broad))
h += WATER + 3.0 - np.percentile(h, 1)
h = np.maximum(h, WATER + 1.5)                           # dry but where water is cut in
def cut(h, d, half, depth):
    """A channel or basin `half` metres to its shore: a bed, a beach, then the bank."""
    bed = WATER - depth * (1 - np.clip(d / half, 0, 1) ** 2)
    beach = np.clip(d - half, 0, None)
    bank = WATER + 0.07 * beach + 1.6 * np.clip(beach - 70, 0, None)
    return np.minimum(h, np.where(d < half, bed, bank))
shallow = 1 - ss(60, 150, np.abs(np.abs(v) - FORD))      # 1 on a ford
h = cut(h, d, width * (1 + 0.5 * shallow), 6.0 - 4.8 * shallow)
h = cut(h, pond + 420 * (fbm(26, 120, 2) - 0.5), 200.0, 7.0)
# the causeway: a wall of rock along a row of cells (across them its sides would be a saw's
# edge, and the rock blended from two projections), with a level top wide enough for heavy
# units, a ramp up at either end, and sides the tileset draws as cliff down to the water
along = np.abs(xx - SIDE / 2); across = np.abs(yy - SIDE / 2)
top = WATER + DECK - 0.1 * np.clip(along - 130, 0, None)
deck = top - 3.2 * np.clip(across + 3 * ridged(150, 130, 1) - 40, 0, None)
h = np.where(along < 360, np.maximum(h, deck), h)
h = (h + h[::-1, ::-1]) / 2
cm = np.clip(np.round(h * 100), 0, 24000).astype(np.uint16)
q = np.stack([cm[:-1, :-1], cm[1:, :-1], cm[:-1, 1:], cm[1:, 1:]]).astype(int)
rise = q.max(0) - q.min(0)
depth = round(WATER * 100) - q.min(0)
solid = rise > 800                  # cliffs: steeper than 45 degrees, for every class
# checks: what each land class can walk (nav's rule: a cell's rise over its corners, and clearance)
def flood(ok, s):
    seen = np.zeros(ok.shape, bool); dist = np.full(ok.shape, -1); seen[s] = True; dist[s] = 0; todo = collections.deque([s])
    while todo:
        y, x = todo.popleft()
        for a, b in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
            if 0 <= a < cells and 0 <= b < cells and ok[a, b] and not seen[a, b]:
                seen[a, b] = True; dist[a, b] = dist[y, x] + 1; todo.append((a, b))
    return seen, dist
s0 = int(BASE / CELL); s1 = cells - 1 - s0
for name, limit, r in (("scout", 1350, 0), ("heavy", 950, 2)):
    bad = np.pad(((rise > limit) | solid | (depth > 200)).astype(int), r); ok = np.ones((cells, cells), bool)
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            ok &= bad[dy:dy + cells, dx:dx + cells] == 0
    seen, dist = flood(ok, (s0, s0))
    c = (np.arange(cells) + 0.5) * CELL; top = (h[:-1, :-1] > 55) & ok
    print(f"{name}: open {100*ok.mean():.1f}%, reached from base 0 {100*seen.mean():.1f}%, base 1 {'reached' if seen[s1, s1] else 'CUT OFF'} "
          f"({dist[s1, s1] * CELL:.0f} m of steps, {2*(s1-s0)*CELL:.0f} straight); mesa tops reached {100*(seen&top).sum()/max(top.sum(),1):.0f}%; "
          f"base disc (700 m) open {100*ok[(near[:-1,:-1] < 700)].mean():.1f}%")
for name, wall in (("causeway", np.abs(v) < 400), ("fords", np.abs(v) > 400)):
    way, _ = flood(ok & ~(wall & (np.abs(u - bend(v)) < 300))[:-1, :-1], (s0, s0))
    print(f"heavy, without the {name}: base 1 {'reached' if way[s1, s1] else 'CUT OFF'}")
if not seen[s1, s1]:
    sys.exit("heavy units cannot walk between the bases: nothing written")
gy, gx = np.gradient(h, CELL); s = np.degrees(np.arctan(np.hypot(gx, gy)))
print(f"height {h.min():.0f}..{h.max():.0f} m; slope median {np.median(s):.1f}; >15 {100*(s>15).mean():.1f}%; >35 {100*(s>35).mean():.1f}%; water {100*(h<WATER).mean():.1f}%")

args.out.mkdir(parents=True, exist_ok=True)
Image.fromarray(cm).save(args.out / "height.png")
# the causeway is a pebbled road with sides of stone slabs (`mars`: the road's cliff layer, and
# the verge's, since the tileset lets a boundary wander two cells)
c = (np.arange(cells) + 0.5) * CELL - SIDE / 2
along, across = np.abs(c)[None, :], np.abs(c)[:, None]
noise_at = lambda metres, seed: fbm(max(round(SIDE / metres), 1), 200 + 10 * seed, 2)
ground = paint.land(h, CELL, noise_at)
ground[h[:-1, :-1] < WATER] = paint.SAND                # no wind down there
# what stands and lies on base 0's half, and the same a half turn on; nothing in the water, on the crossings
# or close around a base
mine = (xx + yy < SIDE - 40)[:-1, :-1]
free = mine & (near[:-1, :-1] > 300) & (ford[:-1, :-1] > 200) & (np.hypot(u, v)[:-1, :-1] > 420)
free[0] = free[:, 0] = False
land = scatter.Land(h, CELL, solid, free, WATER, lambda metres, seed: paint.even(noise_at(metres, 30 + seed)[:-1, :-1]),
                    np.random.default_rng([SEED, 400]))
MEADOWS = (6, 7, 8)                 # from thick to thin
# green grows along all the water; more of it at the ponds and in places along the river
rich = 0.75 * ss(0.35, 0.75, paint.even(noise_at(700, 90)[:-1, :-1]))
for along_, reach in GREEN:         # on the river's middle line
    across_ = bend(np.array(along_))
    from_ = np.hypot(xx - (SIDE + np.sqrt(2) * (across_ + along_)) / 2, yy - (SIDE + np.sqrt(2) * (across_ - along_)) / 2)[:-1, :-1]
    rich = np.maximum(rich, 1 - ss(0.4 * reach, 2.2 * reach, from_))
rich = np.maximum(rich, 1 - ss(450, 1000, pond[:-1, :-1]))
floor = (pond[:-1, :-1] < 500) & (h[:-1, :-1] < WATER)
calm = ss(300, 520, near[:-1, :-1]) * ss(200, 380, ford[:-1, :-1]) * ss(420, 640, np.hypot(u, v)[:-1, :-1])
land.green(rich, floor, calm, ground, MEADOWS)
land.rocks()
tops = land.outcrops(ground, paint.BROKEN_ROCK)
beds = land.dead_wood(ground, paint.STONES, near[:-1, :-1] > 800)
land.blown(tops)
order = np.add.outer(np.arange(cells), np.arange(cells)) * cells + np.arange(cells)[:, None]
ground = np.where(order < order[::-1, ::-1], ground, ground[::-1, ::-1])
kind = np.where((along < 300) & (across < 48), 4, np.where((along < 340) & (across < 80), 5, ground))
things = {}
for file, kinds, own in (("props.json", scatter.PROPS, land.props), ("decor.json", scatter.DECOR, land.decor)):
    own = [p for p in own if p[1] + p[2] < SIDE - 40 and min(p[1], p[2]) > 1]
    things[file] = own + [(k, SIDE - x, SIDE - z, turn + 180, *rest) for k, x, z, turn, *rest in own]
# hard ground, which shells hardly dig: the mesas from wall to wall, with their ramps; the cells beside every
# wall, so that neither its foot nor its rim is worn away; and those under the rims of the open scans, which
# are hollow
hard = np.zeros((cells + 2, cells + 2), bool)
for a in (0, 1, 2):
    for b in (0, 1, 2):
        hard[a:cells + a, b:cells + b] |= solid
hard = hard[1:-1, 1:-1] | (f >= 0.53)[:-1, :-1]
for k, x, z, turn, radius, *_ in things["props.json"]:
    if scatter.PROPS[k] in scatter.SHELLS:
        hard[scatter.rim_cells(scatter.PROPS[k], x, z, turn, radius, CELL, cells)] = True
hard = (hard | hard[::-1, ::-1]) & ~solid
print(f"hard: {100*hard.mean():.1f}%")
types = np.where(hard, 18 + kind, 2 * kind + solid)
print("cells of " + ", ".join(f"{k} {100*(ground == i).mean():.1f}%" for i, k in enumerate(("sand", "ripples", "stones", "broken rock", "", "", "meadow", "thin meadow", "tufts")) if k))
Image.fromarray(types.astype(np.uint8)).save(args.out / "types.png")
MATERIALS = (("sand", 10), ("rippled sand", 10), ("stony ground", 10), ("broken rock", 10), ("road", 8), ("verge", 10), ("meadow", 10), ("thin meadow", 10), ("tufts", 10))
def write(name, value):
    (args.out / name).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
write("map.json", {
    "version": 2,
    "cells": cells,
    "description": "Mesas and sand flats (tools/maps/mesas.py)",
    "seed": 7,
    "starts": [[BASE, BASE], [SIDE - BASE, SIDE - BASE]],
    "tileset": "mars",
    "water_level": round(WATER * 10),
    "materials": ["sand", "rippled sand", "stony ground", "rock", "broken rock", "road", "verge", "meadow", "thin meadow", "tufts"],
    "types": [
        {"cost": cost, "material": material, "name": material + (" cliff" if solid else ""), "solid": solid}
        for material, cost in MATERIALS
        for solid in (False, True)
    ] + [
        {"cost": cost, "material": material, "name": "hard " + material, "solid": False, "hardness": HARD}
        for material, cost in MATERIALS
    ],
})
for file, kinds in (("props.json", scatter.PROPS), ("decor.json", scatter.DECOR)):
    (args.out / file).write_text(scatter.package(kinds, things[file]))
    print(f"{file}: " + ", ".join(f"{name} {sum(p[0] == i for p in things[file])}" for i, name in enumerate(kinds)) + f"; {len(things[file])} in all")
write("manifest.json", {"name": "skirmish-mesas", "version": "1", "kind": "map", "depends": []})

if args.preview:
    shade = np.clip(0.5 + (gx * 0.6 + gy * 0.4) * 0.8, 0, 1) * (0.5 + 0.5 * h / h.max())
    im = np.stack([shade * 255] * 3, -1).astype(np.uint8)
    im[(near < 700) & (near > 680)] = (255, 60, 60)
    im[h < WATER] = (40, 150, 170)
    no = np.pad(~seen, ((0, 1), (0, 1)))
    no &= h >= WATER
    im[no] = im[no] // 2 + np.array([0, 0, 110], np.uint8)
    im = im.repeat(2, 0).repeat(2, 1)
    beds = beds | beds[::-1, ::-1]
    tint = {"boulder": (255, 220, 60), "slab": (255, 220, 60), "outcrop": (255, 120, 0), "cliff": (255, 120, 220), "log": (90, 50, 20), "dead": (90, 50, 20),
            "tree": (0, 120, 0), "stone": (200, 170, 120), "branch": (140, 90, 50), "tumbleweed": (255, 255, 255), "dry": (200, 190, 60), "grass": (60, 220, 60)}
    im[:-2, :-2][np.kron(np.isin(kind, MEADOWS), np.ones((2, 2), bool))] //= 2
    im[:-2, :-2][np.kron(beds, np.ones((2, 2), bool))] = (60, 60, 160)
    for file, kinds in (("decor.json", scatter.DECOR), ("props.json", scatter.PROPS)):
        for k, x, z, *_ in things[file]:
            im[int(2 * z / CELL), int(2 * x / CELL)] = tint[kinds[k].split("_")[0]]
    Image.fromarray(im).save(args.preview)
