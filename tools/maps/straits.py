#!/usr/bin/env python3
"""The Straits map package (`games/skirmish/maps/straits`), from noise.

    tools/maps/straits.py OUT_DIR [--preview FILE.png] [--seed N]

768 cells (6.1 km) drawn with the `mars` tileset: a land for each side in its
corner, a strait 20 m deep between them from edge to edge, islands in it, and
a sandy isthmus of shallows in the middle that units wade (2 m) and ships go
round. A half turn maps the ground onto itself, so both sides play the same
map. Each base stands on flat ground close to its coast, by a bay deep enough
for ships and submarines (`YARD`, where its shipyard floats).

It refuses to write a map whose bases the heavy units cannot walk between, or
whose bays are not joined by water deep enough for a submarine.
Needs numpy and Pillow; the committed files are seed 11's.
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
args.add_argument("--preview", type=pathlib.Path, help="a shaded view")
args.add_argument("--seed", type=int, default=11)
args = args.parse_args()
SEED = args.seed
cells = 768; n = cells + 1; CELL = 8.0
SIDE = cells * CELL
BASE = (1500.0, 1500.0)             # side 0's base
YARD = (1500 + 520 / np.sqrt(2), 1500 + 520 / np.sqrt(2))   # the middle of its bay
WATER = 26.0                        # the water's level, metres
DEEP = 20.0                         # the strait's depth
HARD = 20
yy, xx = np.mgrid[0:n, 0:n] * CELL
def ss(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
half = ss(-500, 500, (xx + yy - SIDE) / np.sqrt(2))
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
def smin(a, b, k):                  # the lower, rounded over `k` metres where they meet
    t = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1); return b * (1 - t) + a * t - k * t * (1 - t)
def spot(x, y):                     # the distance from a place or its twin
    e = np.hypot(xx - x, yy - y); return np.minimum(e, e[::-1, ::-1])
u = np.abs(xx + yy - SIDE) / np.sqrt(2)                 # from the strait's middle line
v = (xx - yy) / np.sqrt(2)                              # along it
near, bay = spot(*BASE), spot(*YARD)
# `shore`: metres inland of the coast (below 0: out at sea)
shore = u - 1020 + 520 * (fbm(6, 1, 4) - 0.5) * ss(380, 900, near)
shore = np.maximum(shore, 420 - near)                   # the base's ground
rough = fbm(16, 110, 4) - 0.5
shore = smin(shore, bay - 230 - 330 * rough, 160)       # its bay
way = np.where((xx + yy < SIDE), (xx - YARD[0]) + (yy - YARD[1]), (SIDE - xx - YARD[0]) + (SIDE - yy - YARD[1])) / np.sqrt(2)
aside = np.abs(v)
aside_bent = np.abs(v + 90 * np.sin(way / 210) * ss(0, 300, way))
mouth = 170 + 0.55 * np.clip(way, 0, 900) + 300 * rough
shore = smin(shore, np.where(way > -60, aside_bent - mouth + 200 * ss(60, -60, way), 1e4), 160)   # and the bay's way out, wider to the sea
# islands in the strait, clear of the bays' ways out and of the edges
isle = ss(0.53, 0.70, fbm(9, 30, 3)) * ss(420, 620, aside) * ss(1000, 560, u) * ss(250, 600, np.minimum(np.minimum(xx, yy), SIDE - np.maximum(xx, yy)))
shore = np.maximum(shore, -260 + 420 * isle)
# the shallows, off to either side of the middle, that join the two lands
bar = np.abs(np.abs(v) - 1250 - 150 * np.sin(u / 300) - 420 * (fbm(8, 41, 3) - 0.5)) - 60 - 130 * fbm(18, 40, 3)
beach = 0.055 * np.clip(shore, 0, 90) + 3.0 * fbm(9, 50, 3) * ss(30, 200, shore)
hills = ss(0.52, 0.75, fbm(10, 60, 3)) * ss(120, 420, shore) * ss(520, 900, near)
top = beach + hills * (18 + 60 * ridged(24, 70, 3))
bed = -DEEP * ss(0, 190, -shore) - 1.5 * ss(0, 60, -shore) + 2.5 * (fbm(24, 80, 3) - 0.5) * ss(150, 260, -shore)
h = WATER + np.where(shore > 0, top, bed)
sand = WATER - 1.1 - 0.12 * np.clip(bar, 0, None) - 0.5 * fbm(30, 90, 2)
h = np.where(shore < 40, np.maximum(h, np.where(bar < 200, sand, 0)), h)
h = (h + h[::-1, ::-1]) / 2
cm = np.clip(np.round(h * 100), 0, 24000).astype(np.uint16)
q = np.stack([cm[:-1, :-1], cm[1:, :-1], cm[:-1, 1:], cm[1:, 1:]]).astype(int)
rise = q.max(0) - q.min(0)
deepest = round(WATER * 100) - q.min(0); least = round(WATER * 100) - q.max(0)
solid = rise > 800
def flood(ok, s):
    seen = np.zeros(ok.shape, bool); seen[s] = True; todo = collections.deque([s])
    while todo:
        y, x = todo.popleft()
        for a, b in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
            if 0 <= a < cells and 0 <= b < cells and ok[a, b] and not seen[a, b]:
                seen[a, b] = True; todo.append((a, b))
    return seen
def wide(bad, r):
    bad = np.pad(bad.astype(int), r); ok = np.ones((cells, cells), bool)
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            ok &= bad[dy:dy + cells, dx:dx + cells] == 0
    return ok
def cell(p):
    return int(p[1] / CELL), int(p[0] / CELL)
twin = lambda c: (cells - 1 - c[0], cells - 1 - c[1])
cut = False
for name, bad, r, s in (("scout", (rise > 1350) | solid | (deepest > 200), 1, cell(BASE)), ("heavy", (rise > 950) | solid | (deepest > 200), 2, cell(BASE)),
                        ("amphibious", (rise > 1100) | solid, 1, cell(BASE)),
                        ("ship", least < 300, 2, cell(YARD)), ("submarine", least < 1200, 2, cell(YARD))):
    ok = wide(bad, r); seen = flood(ok, s)
    print(f"{name}: open {100*ok.mean():.1f}%, reached {100*seen.mean():.1f}%, the other side {'reached' if seen[twin(s)] else 'CUT OFF'}")
    cut |= not (ok[s] and seen[twin(s)])
print(f"height {h.min():.0f}..{h.max():.0f} m; water {100*(h < WATER).mean():.1f}%")
if cut:
    sys.exit("a class cannot get from side to side: nothing written")

args.out.mkdir(parents=True, exist_ok=True)
Image.fromarray(cm).save(args.out / "height.png")
noise_at = lambda metres, seed: fbm(max(round(SIDE / metres), 1), 200 + 10 * seed, 2)
ground = paint.land(h, CELL, noise_at)
ground[h[:-1, :-1] < WATER + 0.6] = paint.SAND
mine = (xx + yy < SIDE - 40)[:-1, :-1]
free = mine & (near[:-1, :-1] > 260) & (bay[:-1, :-1] > 300)
free[0] = free[:, 0] = False
land = scatter.Land(h, CELL, solid, free, WATER, lambda metres, seed: paint.even(noise_at(metres, 30 + seed)[:-1, :-1]),
                    np.random.default_rng([SEED, 400]))
MEADOWS = (6, 7, 8)
rich = np.maximum(0.75 * ss(0.35, 0.75, paint.even(noise_at(700, 90)[:-1, :-1])), (1 - ss(60, 420, shore)[:-1, :-1]) * ss(0.4, 0.7, fbm(14, 95, 2)[:-1, :-1]))
land.green(rich, np.zeros((cells, cells), bool), ss(260, 460, near[:-1, :-1]), ground, MEADOWS)
land.rocks()
tops = land.outcrops(ground, paint.BROKEN_ROCK)
land.dead_wood(ground, paint.STONES, near[:-1, :-1] > 600)
land.blown(tops)
order = np.add.outer(np.arange(cells), np.arange(cells)) * cells + np.arange(cells)[:, None]
ground = np.where(order < order[::-1, ::-1], ground, ground[::-1, ::-1])
things = {}
for file, own in (("props.json", land.props), ("decor.json", land.decor)):
    own = [p for p in own if p[1] + p[2] < SIDE - 40 and min(p[1], p[2]) > 1]
    things[file] = own + [(k, SIDE - x, SIDE - z, t + 180, *rest) for k, x, z, t, *rest in own]
hard = np.zeros((cells + 2, cells + 2), bool)
for a in (0, 1, 2):
    for b in (0, 1, 2):
        hard[a:cells + a, b:cells + b] |= solid
hard = hard[1:-1, 1:-1]
for k, x, z, t, radius, *_ in things["props.json"]:
    if scatter.PROPS[k] in scatter.SHELLS:
        hard[scatter.rim_cells(scatter.PROPS[k], x, z, t, radius, CELL, cells)] = True
hard = (hard | hard[::-1, ::-1]) & ~solid
types = np.where(hard, 18 + ground, 2 * ground + solid)
Image.fromarray(types.astype(np.uint8)).save(args.out / "types.png")
MATERIALS = (("sand", 10), ("rippled sand", 10), ("stony ground", 10), ("broken rock", 10), ("road", 8), ("verge", 10), ("meadow", 10), ("thin meadow", 10), ("tufts", 10))
def write(name, value):
    (args.out / name).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
write("map.json", {
    "version": 2,
    "cells": cells,
    "description": "Two coasts, a deep strait and its islands (tools/maps/straits.py)",
    "seed": SEED,
    "starts": [list(BASE), [SIDE - BASE[0], SIDE - BASE[1]]],
    "tileset": "mars",
    "water_level": round(WATER * 10),
    "materials": ["sand", "rippled sand", "stony ground", "rock", "broken rock", "road", "verge", "meadow", "thin meadow", "tufts"],
    "types": [
        {"cost": cost, "material": material, "name": material + (" cliff" if wall else ""), "solid": wall}
        for material, cost in MATERIALS
        for wall in (False, True)
    ] + [
        {"cost": cost, "material": material, "name": "hard " + material, "solid": False, "hardness": HARD}
        for material, cost in MATERIALS
    ],
})
for file, kinds in (("props.json", scatter.PROPS), ("decor.json", scatter.DECOR)):
    (args.out / file).write_text(scatter.package(kinds, things[file]))
    print(f"{file}: {len(things[file])} in all")
write("manifest.json", {"name": "skirmish-straits", "version": "1", "kind": "map", "depends": []})
if args.preview:
    gy, gx = np.gradient(h, CELL)
    shade = np.clip(0.6 + (gx * 0.6 + gy * 0.4) * 0.8, 0, 1)
    im = np.stack([shade * 200, shade * 165, shade * 120], -1)
    t = np.clip((WATER - h) / DEEP, 0, 1)[..., None]
    im = np.where(h[..., None] < WATER, (1 - t) * np.array([120, 200, 190]) + t * np.array([10, 40, 90]), im).astype(np.uint8)
    im[(near < 26)] = (255, 60, 60); im[(bay < 26)] = (255, 220, 60)
    Image.fromarray(im).save(args.preview)
