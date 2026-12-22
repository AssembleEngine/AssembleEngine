#!/usr/bin/env python3
"""A grass layer of the Mars tileset: grass over the sand layer.

    meadow.py SAND_DIR GRASS_DIR OUT_DIR COVER

The grass of the scan (what is greener than its soil) lies over the map's own sand, and is the high part of
the layer. The height blend (docs/tilesets.md) then lets sand win where there is sand, so toward the
meadow's edge the grass thins out on ground that does not change. COVER is the share of the ground in
grass: the tileset has the meadow at 0.86 and two thinner ones, whose tufts are the cores of the meadow's
in the same places, for the long way from it to bare sand. Writes Diffuse, Displacement, nor_gl and
Rough as the scans have them; the colours are final (the layer has no tint).
"""
import pathlib
import sys

import numpy as np
from PIL import Image

sand, scan, out = map(pathlib.Path, sys.argv[1:4])
COVER = float(sys.argv[4])
out.mkdir(parents=True, exist_ok=True)
SAND = (0.80, 0.50, 0.42)           # the sand layer's tint (mars.json), sRGB
GRASS = np.array([0.43, 0.45, 0.20]) + [0.10, 0.02, 0.04] * np.array((0.86 - COVER) / 0.66)  # drier where it is thin
STRAW = (0.66, 0.50, 0.29)          # a tuft's thin edge
SIZE = 1024


def load(folder, name, mode="RGB"):
    picture = Image.open(folder / f"{name}.png")
    if mode == "L" and picture.mode.startswith("I"):
        a = np.asarray(picture).astype(float) / 65535
    else:
        a = np.asarray(picture.convert(mode)).astype(float) / 255
    assert a.shape[0] == SIZE, folder
    return a


def linear(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def blur(a, times):                 # wraps, as the layer does
    for _ in range(times):
        for axis in (0, 1):
            a = (np.roll(a, 1, axis) + 2 * a + np.roll(a, -1, axis)) / 4
    return a


ground = linear(load(sand, "Diffuse")); ground *= linear(SAND) / ground.reshape(-1, 3).mean(0)
grass = linear(load(scan, "Diffuse"))
# how green a texel is, and whether it is in a tuft
green = grass[..., 1] / (grass[..., 0] + grass[..., 1] + 1e-4)
rank = lambda a: (np.argsort(np.argsort(a, axis=None)) / a.size).reshape(a.shape)
tuft = rank(0.45 * rank(green) + 0.8 * rank(blur(green, 60)) + 0.35 * rank(blur(green, 6)))
thick = np.clip((tuft - (1 - COVER)) / COVER, 0, 1)       # 0 at a tuft's edge, 1 at its core
over = np.clip(thick / 0.22, 0, 1)
light = grass.mean(-1, keepdims=True)
full = np.clip(thick / 0.45, 0, 1)[..., None]
blades = (linear(STRAW) * (1 - full) + linear(GRASS) * full) * (light / light[over > 0.5].mean()) ** 0.8
blades *= np.stack([1 + 0.25 * (0.5 - rank(green)), np.ones_like(green), np.ones_like(green)], -1)
w = over[..., None]
# the ground among the tufts is damp and lies in their shade; out in the open it is the sand
close = np.clip(blur(over, 40), 0, 1)[..., None]
ground = ground * (1 - close) + ground * [0.50, 0.68, 0.54] * close
colour = ground * (1 - w) + blades * w
Image.fromarray(np.round(srgb(colour) * 255).astype(np.uint8)).save(out / "Diffuse.png")
low, high = load(sand, "Displacement", "L"), load(scan, "Displacement", "L")
spread = lambda a: (a - a.min()) / np.ptp(a)
# a tuft is the higher the thicker it is: where the layer fades its core goes last
height = 0.30 * spread(low) * (1 - over) + (0.30 + 0.55 * thick + 0.15 * spread(high)) * over
Image.fromarray(np.round(height * 65535).astype(np.uint16)).save(out / "Displacement.png")
normal = load(sand, "nor_gl") * (1 - w) + load(scan, "nor_gl") * w
Image.fromarray(np.round(normal * 255).astype(np.uint8)).save(out / "nor_gl.png")
rough = load(sand, "Rough", "L") * (1 - over) + load(scan, "Rough", "L") * over
Image.fromarray(np.round(rough * 255).astype(np.uint8)).save(out / "Rough.png")
print(f"{out.name}: grass over {100 * (over > 0.5).mean():.0f}% of the sand")
