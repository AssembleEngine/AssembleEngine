"""stones.py SLABS_DIR PEBBLES_DIR: the Mars set's two built layers.

The stone slabs and the road pebbles of the first procedural sets, since removed (`temperate`'s
rock and gravel as `terrain/tileset.rs` made them up to 9eb754a6), as the
maps `ae-tool tileset bake` reads. The same noise and seeds: the same stones.
"""

import os
import sys

import numpy as np
from PIL import Image

N = 1024
TAU = 2 * np.pi
v, u = (np.mgrid[0:N, 0:N] + 0.5) / N


def hash2(x, y, seed):
    mask = np.uint64(0xFFFFFFFF)
    x, y = (np.asarray(a, np.int64).astype(np.uint64) & mask for a in (x, y))
    h = (x * np.uint64(0x8DA6B343) ^ y * np.uint64(0xD8163841) ^ np.uint64(seed * 0xCB1AB31F & 0xFFFFFFFF)) & mask
    h ^= h >> np.uint64(13)
    h = h * np.uint64(0x5BD1E995) & mask
    return h ^ (h >> np.uint64(15))


def unit(h):
    return (h >> np.uint64(8)).astype(float) / (1 << 24)


def gradient(x, y, period, seed):
    fx, fy = np.floor(x), np.floor(y)
    tx, ty = x - fx, y - fy

    def corner(dx, dy):
        a = unit(hash2((fx + dx) % period, (fy + dy) % period, seed)) * TAU
        return np.cos(a) * (tx - dx) + np.sin(a) * (ty - dy)

    s, t = (c * c * c * (c * (c * 6 - 15) + 10) for c in (tx, ty))
    a = corner(0, 0) + (corner(1, 0) - corner(0, 0)) * s
    b = corner(0, 1) + (corner(1, 1) - corner(0, 1)) * s
    return (a + (b - a) * t) * 1.4


def fbm(period, octaves, gain, seed):
    total, amp, norm = 0.0, 1.0, 0.0
    for o in range(octaves):
        p = period << o
        total = total + amp * gradient(u * p, v * p, p, seed + o * 977)
        norm += amp
        amp *= gain
    return total / norm


def cellular(period, seed):
    """Distances to the nearest and the second feature point, and the nearest's hash."""
    x, y = u * period, v * period
    cx, cy = np.floor(x), np.floor(y)
    d1, d2, near = np.full_like(x, 1e9), np.full_like(x, 1e9), np.zeros(x.shape, np.uint64)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            h = hash2((cx + dx) % period, (cy + dy) % period, seed)
            d = np.hypot(cx + dx + unit(h) - x, cy + dy + unit(hash2(h, 7, seed)) - y)
            closer = d < d1
            d2 = np.where(closer, d1, np.minimum(d2, d))
            near = np.where(closer, h, near)
            d1 = np.where(closer, d, d1)
    return d1, d2, near


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    a, b = (np.broadcast_to(np.asarray(c, float), (N, N, 3)) for c in (a, b))
    return a + (b - a) * t[..., None]


def slabs(seed, light, dark, strata):
    ridged = 1 - np.abs(fbm(4, 5, 0.55, seed))
    d1, d2, stone = cellular(6, seed + 1)
    crack = smooth(0, 0.08, d2 - d1)
    bands = np.sin(TAU * (v * strata + fbm(2, 2, 0.5, seed + 2) * 0.6)) * 0.5 + 0.5
    height = (ridged * 0.6 + bands * 0.15 + 0.25 * unit(stone)) * (0.35 + 0.65 * crack)
    colour = mix(dark, light, np.clip(ridged * 0.5 + bands * 0.3 + unit(stone) * 0.2, 0, 1))
    return height, colour * (0.55 + 0.45 * crack)[..., None]


def pebbles(seed, stone, fill, cells):
    d1, _, which = cellular(cells, seed)
    dome = np.sqrt(np.maximum(1 - d1 / 0.6, 0))
    fine = fbm(32, 2, 0.5, seed + 1) * 0.5 + 0.5
    height = dome * (0.7 + 0.3 * unit(which)) * 0.85 + fine * 0.15
    ground = np.asarray(fill) * (0.8 + 0.4 * fine)[..., None]
    stones = np.asarray(stone) * (0.75 + 0.5 * unit(which))[..., None]
    return height, mix(ground, stones, smooth(0.05, 0.2, dome))


def write(out, height, colour, bump):
    os.makedirs(out, exist_ok=True)
    height = np.clip(height, 0, 1)
    c = np.clip(colour, 0, 1)
    srgb = np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)
    k = bump * N / 64
    du = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * 0.5 * k
    dv = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) * 0.5 * k
    # y up the image, as a scan's: the bake flips it.
    normal = np.stack([-du, dv, np.ones_like(du)], -1) / np.sqrt(du * du + dv * dv + 1)[..., None]

    def save(name, a):
        Image.fromarray(np.round(a * 255).astype(np.uint8)).save(os.path.join(out, name))

    save("Diffuse.png", srgb)
    save("Displacement.png", height)
    save("nor_gl.png", normal * 0.5 + 0.5)


SEED = 0x5EED
write(sys.argv[1], *slabs(SEED + 3 * 131, (0.33, 0.31, 0.29), (0.12, 0.11, 0.10), 5), 2.0)
write(sys.argv[2], *pebbles(SEED + 5 * 131, (0.38, 0.35, 0.31), (0.25, 0.22, 0.18), 22), 1.0)
