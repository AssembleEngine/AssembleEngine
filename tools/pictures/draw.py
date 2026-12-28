#!/usr/bin/env python3
"""Draw the particles' pictures: python3 tools/pictures/draw.py [OUT_DIR]

Each is a grey PNG, 256 x 256: how much of the particle is there (its colour and
brightness are the layer's own). Whatever is drawn is gone before the circle that
fits in the picture: a particle is drawn as a disc. A picture made by hand goes in
the same directory; `ae-tool pictures` makes the game's files of them all.

Those in `shader` are only for the effect editor to show: the shader draws the like
itself (`DRAWN` of `client/skirmish/src/effects.rs`).

Needs numpy and Pillow.
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

SIZE = 256
FINE = 2 * SIZE  # drawn twice as large, then halved
OUT = Path(__file__).resolve().parents[2] / "games/skirmish/pictures"

y, x = (np.mgrid[0:FINE, 0:FINE] + 0.5) / FINE * 2 - 1
r = np.hypot(x, y)
angle = np.arctan2(y, x)


def step(a, b, v):
    t = np.clip((v - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def grid(seed, n):
    return np.random.default_rng(seed).random((n, n))


def value(seed, u, v, n):
    """Value noise that repeats, `n` cells across the picture."""
    g = grid(seed, n)
    u, v = (u * 0.5 + 0.5) * n, (v * 0.5 + 0.5) * n
    i, j = np.floor(u).astype(int), np.floor(v).astype(int)
    fu, fv = u - i, v - j
    fu, fv = fu * fu * (3 - 2 * fu), fv * fv * (3 - 2 * fv)
    at = lambda a, b: g[(j + b) % n, (i + a) % n]
    top = at(0, 0) * (1 - fu) + at(1, 0) * fu
    return top * (1 - fv) + (at(0, 1) * (1 - fu) + at(1, 1) * fu) * fv


def cloud(seed, cells=3, octaves=6, warp=0.0, u=x, v=y):
    """Noise of several sizes, 0 to 1, bent by more of it."""
    if warp:
        du, dv = cloud(seed + 101, cells, 4, 0, u, v), cloud(seed + 202, cells, 4, 0, u, v)
        u, v = u + warp * (du - 0.5), v + warp * (dv - 0.5)
    total = sum(0.5**k * value(seed + k, u, v, cells * 2**k) for k in range(octaves))
    return total / (2 - 2.0 ** (1 - octaves))


def billow(seed, cells=3, octaves=5, warp=0.0):
    """Rounded lumps with creases between them."""
    u, v = x, y
    if warp:
        u, v = x + warp * (cloud(seed + 101, cells) - 0.5), y + warp * (cloud(seed + 202, cells) - 0.5)
    total = sum(0.5**k * (1 - np.abs(2 * value(seed + k, u, v, cells * 2**k) - 1)) for k in range(octaves))
    return total / (2 - 2.0 ** (1 - octaves))


def edge(inner=0.75, outer=0.97):
    return step(outer, inner, r)


def needles(seed, count, near, far, wide, taper=1.0):
    """Lines out from the middle: where each starts, ends, how wide."""
    rng = np.random.default_rng(seed)
    out = np.zeros_like(x)
    for k in range(count):
        t = (k + rng.uniform(-0.45, 0.45)) / count * 2 * np.pi
        a, b, w = rng.uniform(*near), rng.uniform(*far), rng.uniform(*wide)
        along = x * np.cos(t) + y * np.sin(t)
        across = -x * np.sin(t) + y * np.cos(t)
        share = np.clip((along - a) / (b - a), 0, 1)
        width = w * (1 - taper * share) + 0.002
        there = step(a - 0.02, a + 0.05, along) * step(b, b - 0.12, along)
        out = np.maximum(out, np.exp(-((across / width) ** 2)) * there * rng.uniform(0.55, 1))
    return out


def glow():
    return np.exp(-6.5 * r * r) * edge(0.6, 0.97)


def flash():
    long = needles(3, 7, (0.0, 0.0), (0.55, 0.93), (0.035, 0.08))
    short = needles(11, 19, (0.0, 0.0), (0.25, 0.6), (0.015, 0.05))
    return np.clip(0.9 * long + 0.6 * short + 1.2 * np.exp(-22 * r * r) + 0.25 * np.exp(-5 * r * r), 0, 1) * edge()


def fireball():
    lumps = billow(25, 4, 6, 0.35)
    body = step(0.95, 0.3, r + 0.7 * (0.6 - lumps))
    return np.clip(body * (0.3 + 0.95 * step(0.35, 0.9, lumps)), 0, 1) * edge(0.8)


def flame():
    # Drawn out along one way, torn at the edges.
    u, v = x * 1.3, y * 0.6 + 0.2
    tongues = cloud(35, 4, 6, 0.8, u, v)
    body = step(0.9, 0.2, np.hypot(x * 1.35, y * 0.95) + 0.8 * (0.5 - tongues))
    return np.clip(body * (0.35 + step(0.35, 0.75, tongues)), 0, 1) * edge(0.8)


def smoke():
    lumps = billow(41, 3, 6, 0.6)
    body = step(0.95, 0.25, r + 0.9 * (0.6 - lumps))
    return np.clip(body * (0.45 + 0.75 * lumps), 0, 1) * edge(0.8)


def wisps():
    thin = np.abs(cloud(51, 3, 5, 1.6) - 0.5) * 2
    return np.clip(step(0.42, 0.0, thin) * step(0.95, 0.1, r + 0.5 * (cloud(57, 3) - 0.5)) * 0.9, 0, 1) * edge()


def dust():
    grain = cloud(61, 4, 7, 0.8)
    return np.clip(step(0.95, 0.0, r + 0.7 * (0.55 - grain)) * (0.35 + 0.9 * grain), 0, 1) ** 1.3 * edge()


def dirt():
    # Clods and spikes of earth that a hit throws up and out.
    spikes = needles(71, 23, (0.02, 0.12), (0.4, 0.94), (0.03, 0.11), 0.9)
    clods = step(0.62, 0.72, cloud(77, 9, 4)) * step(0.95, 0.4, r)
    torn = 0.5 + 0.8 * cloud(79, 8, 4)
    return np.clip((1.1 * spikes + 0.45 * clods + step(0.4, 0.05, r)) * torn, 0, 1) * edge(0.85)


def sparks():
    return np.clip(needles(81, 26, (0.12, 0.5), (0.45, 0.95), (0.008, 0.02), 0.6) * 1.2, 0, 1) * edge(0.88)


def embers():
    rng = np.random.default_rng(91)
    out = np.zeros_like(x)
    for _ in range(26):
        t, d, s = rng.uniform(0, 2 * np.pi), 0.82 * np.sqrt(rng.random()), rng.uniform(0.012, 0.05)
        out += np.exp(-(((x - d * np.cos(t)) ** 2 + (y - d * np.sin(t)) ** 2) / s**2)) * rng.uniform(0.5, 1.2)
    return np.clip(out, 0, 1) * edge(0.85)


def ring():
    rough = cloud(97, 6, 5)
    at = 0.78 + 0.05 * (rough - 0.5)
    line = np.exp(-(((r - at) / 0.045) ** 2)) * (0.5 + 0.9 * rough)
    inside = 0.28 * step(0.25, 0.78, r) * step(0.85, 0.75, r)
    return np.clip(line + inside * (0.5 + rough), 0, 1) * edge(0.86)


def spark():
    # One, flying to the right: a bright head and a long tail.
    head = np.exp(-(((x - 0.62) / 0.12) ** 2 + (y / 0.06) ** 2))
    share = np.clip((x + 0.9) / 1.55, 0, 1)
    tail = np.exp(-((y / (0.012 + 0.045 * share)) ** 2)) * share**1.5 * step(0.8, 0.6, x)
    return np.clip(head + tail, 0, 1) * edge(0.85)


def puff():
    # As `puff_texels` has it, near enough.
    noise = sum(0.5 ** (k + 1) * value(700 + k, x, y, 4 * 2**k) for k in range(4))
    return np.clip(np.clip(1 - r * r, 0, 1) ** 2 * (0.35 + 1.3 * noise) - 0.04, 0, 1)


def streak():
    # `wetShape`, flying to the right.
    along = np.clip(0.5 * x / 0.95 + 0.5, 0, 1)
    wide = 0.2 * 1.6 * np.sqrt(1 - along) * step(0, 0.8, along)
    return np.where(np.abs(x) < 0.95, 1 - step(0, 1, (np.abs(y) - 0.6 * wide) / (0.4 * wide + 0.02)), 0) * edge(0.9)


def splash():
    # `wetSplash`.
    tongues = value(801, x / np.maximum(r, 1e-3), y / np.maximum(r, 1e-3), 4) - 0.5
    lumps, specks = value(802, x, y, 5) - 0.5, value(803, x, y, 18) - 0.5
    heap = 0.5 - r + (0.3 + 0.6 * r) * tongues + 0.5 * lumps + 0.16 * specks
    thick = np.maximum(heap, 0.9 * (specks - 0.18 - 0.22 * r) * step(0.1, 0.5, r))
    return step(0, 0.04, thick) * (0.55 + 0.45 * step(0, 0.3, thick)) * edge(0.85, 0.97)


def lumps(seed):
    """Smoke that has rolled up: big heads, smaller ones on them, dark seams between."""
    rng = np.random.default_rng(seed)
    high = np.zeros_like(x)
    u = x + 0.16 * (cloud(seed + 1, 6, 5) - 0.5)
    v = y + 0.16 * (cloud(seed + 2, 6, 5) - 0.5)
    for count, (least, most), reach, share in (
        (16, (0.2, 0.36), 0.72, 0.55),
        (90, (0.09, 0.17), 0.80, 0.42),
        (420, (0.035, 0.075), 0.84, 0.22),
    ):
        heads = np.zeros_like(x)
        for _ in range(count):
            size = rng.uniform(least, most)
            off, turn = (reach - size) * np.sqrt(rng.random()), rng.uniform(0, 2 * np.pi)
            apart = ((u - off * np.cos(turn)) ** 2 + (v - off * np.sin(turn)) ** 2) / size**2
            heads = np.maximum(heads, np.sqrt(np.clip(1 - apart, 0, 1)) * size / most)
        high += heads * share
    high *= (0.8 + 0.4 * cloud(seed + 4, 14, 4)) / np.percentile(high, 99.7)
    ragged = r + 0.45 * (cloud(seed + 6, 5, 6, 0.5) - 0.5)
    return np.clip(high, 0, 1) * step(0.86, 0.5, ragged) * step(0.95, 0.75, r)


def billow_dark():
    return lumps(501)


def billow_dust():
    return lumps(633)


def blaze():
    """A few soft, round lumps of fire: hot in the middle, dim between, no lines."""
    rng = np.random.default_rng(901)
    high = np.zeros_like(x)
    u, v = x + 0.55 * (cloud(902, 4, 4) - 0.5), y + 0.55 * (cloud(903, 4, 4) - 0.5)
    for count, (least, most), share in ((11, (0.22, 0.40), 0.62), (46, (0.10, 0.19), 0.5)):
        gap = np.ones_like(x)
        for _ in range(count):
            size = rng.uniform(least, most)
            off, turn = max(0.78 - size, 0) * np.sqrt(rng.random()), rng.uniform(0, 2 * np.pi)
            apart = ((u - off * np.cos(turn)) ** 2 + (v - off * np.sin(turn)) ** 2) / size**2
            gap *= 1 - 0.85 * np.exp(-2.6 * apart) * size / most
        high += share * (1 - gap)
    high /= np.percentile(high, 99.5)
    thick = np.clip((high - 0.18) * 1.15, 0, 1) ** 1.7 * (0.55 + 0.95 * cloud(911, 5, 6, 0.9))
    return np.clip(thick, 0, 1) * step(1.0, 0.45, r + 0.5 * (cloud(913, 3, 5, 0.4) - 0.5)) * edge(0.94, 0.97)


def burst():
    """Gas torn out from the middle every way."""
    u = x + 0.84 * r * (cloud(925, 4, 6, 0.6) - 0.5)
    v = y + 0.84 * r * (cloud(927, 4, 6, 0.6) - 0.5)
    q = np.hypot(u, v) + 1e-4
    far = 0.30 + 0.75 * step(0.28, 0.72, cloud(921, 7, 5, 0, 0.64 * u / q**0.75, 0.64 * v / q**0.75))
    gas = step(1, 0.05, q / far) ** 1.1 * (0.25 + 1.2 * cloud(931, 6, 6, 1.2))
    return np.clip(gas + 0.75 * np.exp(-((r / 0.17) ** 2)), 0, 1) * edge(0.72, 0.96)


def jet():
    """A gun's flame: from the middle out to the right."""
    along = np.clip((x + 0.06) / 0.98, 0, 1)
    n = cloud(941, 5, 5, 0.5, x * 0.55 - 0.2, y * 1.6)
    wide = (0.05 + 0.30 * np.sqrt(along) * (1 - along) ** 0.75) * (0.65 + 0.8 * n)
    flame = np.exp(-((y / np.maximum(wide, 0.01)) ** 2) * 1.8) * step(0, 0.06, along) * (1 - along) ** 0.6
    root = 0.8 * np.exp(-((x / 0.12) ** 2 + (y / 0.1) ** 2))
    return np.clip(1.25 * flame * (0.65 + 0.6 * n) + root, 0, 1) * edge(0.8)


def flare():
    """A hot point drawn out sideways, as a lens does."""
    bar = np.exp(-((y / (0.012 + 0.03 * np.exp(-6 * np.abs(x)))) ** 2)) * np.exp(-3.2 * np.abs(x))
    return np.clip(0.85 * bar + np.exp(-26 * r * r) + 0.3 * np.exp(-9 * r * r), 0, 1) * edge(0.7)


def shock():
    """A thin, soft ring."""
    line = np.exp(-(((r - 0.8) / 0.05) ** 2)) * (0.35 + 0.9 * cloud(951, 5, 4))
    return np.clip(line + 0.22 * step(0.3, 0.8, r) * step(0.86, 0.78, r), 0, 1) * edge(0.86)


SHADER = [puff, streak, splash]
ALL = [glow, flash, fireball, flame, smoke, wisps, dust, dirt, sparks, embers, ring, spark]
ALL += [billow_dark, billow_dust, blaze, burst, jet, flare, shock]


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT
    out.mkdir(parents=True, exist_ok=True)
    (out / "shader").mkdir(exist_ok=True)
    for draw in ALL + SHADER:
        v = draw()
        v = (v[::2, ::2] + v[1::2, ::2] + v[::2, 1::2] + v[1::2, 1::2]) / 4
        to = out / "shader" if draw in SHADER else out
        Image.fromarray((v * 255 + 0.5).astype(np.uint8), "L").save(to / f"{draw.__name__}.png", optimize=True)
        print(draw.__name__)


if __name__ == "__main__":
    main()
