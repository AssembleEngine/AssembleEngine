#!/usr/bin/env python3
"""Grows the plants, green and dead: `tools/props/build.sh` calls it.

    plants.py PROPS.json NAME SCAN_DIR OUT_DIR

Writes OUT_DIR/NAME.gltf for `ae-tool model convert --levels`, with its geometry and one texture. Wood is
tubes about a skeleton grown into the crown's volume (space colonization, Runions 2007); leaves, twigs and
blades are cut-out cards whose pictures are put together from the leaves, twigs and bark of CC0 scans. No scan
of a tree is used whole: those have millions of triangles.

The levels of detail are made here and not by simplifying. A level has the first so many of the full level's
cards (in a random order, so the crown thins evenly), each as much larger as keeps what the crown covers from
above and from the side (Cook 2007), and the wood without its thinnest branches. So a crown keeps its size, its
colour and its gaps at every level.

The same seed gives the same plant. Metres; +y is up.
"""
import json
import pathlib
import sys

import numpy as np
from PIL import Image

UP = np.array([0.0, 1.0, 0.0])
SIZE = 1024                         # the texture's side
BARK = (0.77, 0.985)                # the bark's part of it, left to right
CELL = 384                          # a sprite's


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def turn(v, axis, angle):
    """`v` turned by `angle` about the unit `axis`."""
    return v * np.cos(angle) + np.cross(axis, v) * np.sin(angle) + axis * np.dot(axis, v) * (1 - np.cos(angle))


# ---- pictures

def scan(folder, name, part=""):
    """A scan's colour and cut-out as one RGBA picture."""
    stem = f"{name}/{name}{part}"
    colour = Image.open(folder / f"{stem}_diff.jpg").convert("RGB")
    colour.putalpha(Image.open(folder / f"{stem}_alpha.png").convert("L").resize(colour.size))
    return colour


def cut(picture, box):
    """The part `box` without its empty margin."""
    part = picture.crop(box)
    return part.crop(part.getchannel("A").point(lambda a: 255 * (a > 100)).getbbox())


def tinted(picture, colour, contrast=1.0):
    """Its light scaled per channel so that the mean of what shows is `colour` (linear)."""
    a = np.asarray(picture).astype(float) / 255
    linear = np.where(a[..., :3] <= 0.04045, a[..., :3] / 12.92, ((a[..., :3] + 0.055) / 1.055) ** 2.4)
    linear = linear * np.maximum(linear.mean(-1, keepdims=True), 1e-4) ** (contrast - 1)
    shows = a[..., 3] > 0.5
    linear = np.clip(linear * np.array(colour) / linear[shows].mean(0), 0, 1)
    a[..., :3] = np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055)
    return Image.fromarray(np.round(a * 255).astype(np.uint8), "RGBA")


def stamp(canvas, sprite, at, angle, length, root):
    """`sprite` onto `canvas` with its point `root` (shares of its size) at `at`, its way from there
    turned to `angle` (0: up), `length` pixels long."""
    k = length / max(sprite.size)
    s = sprite.resize((max(1, round(sprite.width * k)), max(1, round(sprite.height * k))), Image.Resampling.LANCZOS)
    r = int(np.hypot(*s.size)) + 2
    big = Image.new("RGBA", (2 * r, 2 * r))
    big.paste(s, (round(r - root[0] * s.width), round(r - root[1] * s.height)))
    big = big.rotate(-np.degrees(angle), Image.Resampling.BICUBIC)
    canvas.alpha_composite(big, (max(0, round(at[0] - r)), max(0, round(at[1] - r))),
                           (max(0, round(r - at[0])), max(0, round(r - at[1]))))


def spray(rng, leaves, count, spread, length, stem=None):
    """Leaves (picture, the root's place, the angle it points up at) about a point at the bottom's middle."""
    n = 4 * CELL
    canvas = Image.new("RGBA", (n, n))
    if stem:
        stamp(canvas, stem[0], (n / 2, 0.99 * n), stem[2], 0.75 * n, stem[1])
    for i in rng.permutation(count):
        a = spread * (2 * (i + 0.5) / count - 1) + rng.normal(0, 0.08)
        picture, root, up = leaves[rng.integers(len(leaves))]
        along = 0.30 * (1 - abs(a) / max(spread, 1e-6)) * n
        stamp(canvas, picture, (n / 2 + 0.2 * along * np.sin(a), 0.96 * n - along), a + up,
              length * n * rng.uniform(0.8, 1.05), root)
    return canvas.resize((CELL, CELL), Image.Resampling.BOX)


def filled(picture, dark=0):
    """What does not show, its blurred edge and (a cut-out's own rim) what is `dark` takes the colour around
    it, so no mip and no filter reads a background."""
    a = np.asarray(picture).astype(float)
    own = (a[..., 3:] > 200) & (a[..., :3].max(-1, keepdims=True) > dark)
    levels = [(a[..., :3] * own, own.astype(float))]
    while len(levels[-1][0]) > 1:
        c, w = levels[-1]
        add = lambda x: x[::2, ::2] + x[1::2, ::2] + x[::2, 1::2] + x[1::2, 1::2]
        levels.append((add(c), add(w)))
    colour = levels[-1][0] / np.maximum(levels[-1][1], 1e-9)
    for c, w in levels[-2::-1]:
        colour = np.where(w > 0, c / np.maximum(w, 1e-9), colour.repeat(2, 0).repeat(2, 1))
    a[..., :3] = np.where(own, a[..., :3], colour)
    return Image.fromarray(np.round(a).astype(np.uint8), "RGBA")


class Atlas:
    """Up to four sprites and the bark."""

    def __init__(self, sprites, bark=None):
        self.picture = Image.new("RGBA", (SIZE, SIZE))
        self.sprites = []
        for i, s in enumerate(sprites):
            x, y = CELL * (i % 2), CELL * (i // 2)
            inner = CELL - 12
            k = inner / max(s.size)
            s = s.resize((round(s.width * k), round(s.height * k)), Image.Resampling.LANCZOS)
            x0, y0 = x + (CELL - s.width) // 2, y + CELL - 6 - s.height
            self.picture.paste(s, (x0, y0))
            box = np.array([x0, y0, x0 + s.width, y0 + s.height]) / SIZE
            alpha = np.asarray(s.getchannel("A")) > 127
            self.sprites.append((box, s.width / max(s.size), s.height / max(s.size), alpha))
        if bark:
            width = SIZE - 2 * CELL
            b = np.asarray(bark.convert("RGB").resize((width, SIZE), Image.Resampling.LANCZOS)).astype(float)
            # from top to bottom without a seam: its end runs over into its start
            over = 128
            b = np.asarray(Image.fromarray(b.astype(np.uint8)).resize((width, SIZE + over))).astype(float)
            t = (np.arange(over) / over)[:, None, None]
            b[:over] = b[:over] * t + b[SIZE:] * (1 - t)
            self.picture.paste(Image.fromarray(b[:SIZE].astype(np.uint8)).convert("RGBA"), (2 * CELL, 0))


# ---- geometry

class Mesh:
    def __init__(self):
        self.p, self.n, self.uv, self.c, self.i, self.count = [], [], [], [], [], 0

    def add(self, p, n, uv, c, i):
        self.i.append(np.asarray(i).reshape(-1) + self.count)
        for to, v in ((self.p, p), (self.n, n), (self.uv, uv), (self.c, c)):
            to.append(np.asarray(v, float))
        self.count += len(p)


def grow(rng, trunk, attractors, step, reach, kill, wander=0.15, rise=0.1):
    """A skeleton (positions, parents) from the polyline `trunk` into the cloud `attractors`."""
    pos = [np.array(p, float) for p in trunk]
    parent = [-1] + list(range(len(trunk) - 1))
    left = np.array(attractors)
    for _ in range(300):
        p = np.array(pos)
        d = np.linalg.norm(left[:, None] - p[None], axis=-1)
        near = d.argmin(1)
        dist = d[np.arange(len(left)), near]
        ok = dist < reach
        if not ok.any():
            if len(left) == 0 or dist.min() > 4 * reach:
                break
            ok = dist <= dist.min() + step
        before = len(pos)
        for i in np.unique(near[ok]):
            way = unit(unit(left[ok & (near == i)] - p[i]).sum(0) + 1e-3 * rng.normal(size=3))
            way = unit(way + wander * rng.normal(size=3) + rise * UP)
            new = p[i] + step * way
            if np.linalg.norm(p - new, axis=1).min() > 0.4 * step:
                pos.append(new); parent.append(int(i))
        if len(pos) == before:
            left = np.delete(left, near.argmin() if not len(dist) else dist.argmin(), 0)
        if len(left) == 0:
            break
        p = np.array(pos)
        left = left[np.linalg.norm(left[:, None] - p[None], axis=-1).min(1) > kill]
        if len(left) == 0:
            break
    return np.array(pos), np.array(parent)


def radii(parent, base, tip, power=2.1):
    """A branch is as thick as all that grows from it."""
    n = len(parent)
    load = np.zeros(n)
    kids = np.bincount(parent[parent >= 0], minlength=n)
    load[kids == 0] = 1
    for i in range(n - 1, 0, -1):
        load[parent[i]] += load[i]
    return np.maximum(base * (load / load[0]) ** (1 / power), tip), load


def chains(parent, load):
    """The skeleton as lines: on from each fork by its thickest branch, the others start there."""
    kids = [[] for _ in parent]
    for i, p in enumerate(parent):
        if p >= 0:
            kids[p].append(i)
    out, todo = [], [(0, None)]
    while todo:
        i, start = todo.pop()
        line = [] if start is None else [start]
        while True:
            line.append(i)
            if not kids[i]:
                break
            rest = sorted(kids[i], key=lambda k: -load[k])
            todo += [(k, i) for k in rest[1:]]
            i = rest[0]
        out.append(line)
    return out


def thinned(points, tolerance):
    """The line's points without those that lie `tolerance` or less off it (Douglas-Peucker)."""
    if len(points) < 3:
        return list(range(len(points)))
    a, b = points[0], points[-1]
    t = np.clip(((points - a) @ (b - a)) / max((b - a) @ (b - a), 1e-9), 0, 1)
    off = np.linalg.norm(points - a - t[:, None] * (b - a), axis=1)
    k = int(off.argmax())
    if off[k] <= tolerance:
        return [0, len(points) - 1]
    return thinned(points[:k + 1], tolerance)[:-1] + [k + i for i in thinned(points[k:], tolerance)]


def wood(mesh, pos, parent, r, load, least, tolerance, sides, flare=1.0, shade=lambda p: np.ones(len(p))):
    """Tubes along the skeleton, without the branches thinner than `least`."""
    for line in chains(parent, load):
        # a branch starts as thick as it goes on, not as what it grows from
        rr = r[line].copy()
        if len(line) > 1 and line[0] != 0:
            rr[0] = rr[1]
        keep = max(int((rr >= least).sum()), 2 if line[0] == 0 else 0)
        if keep < 2:
            continue
        p, rr = pos[line][:keep], rr[:keep]
        k = thinned(p, tolerance)
        length = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])[k]
        p, rr = p[k], rr[k].copy()
        if line[0] == 0:
            rr[0] *= flare
        rr[-1] *= 0.25
        m = next(s for at, s in sides if rr[0] >= at)
        way = unit(np.gradient(p, axis=0))
        side = unit(np.cross(way[0], [0.3, 0.1, 1.0]))
        rings, normals, uvs = [], [], []
        a = np.arange(m) * 2 * np.pi / m
        across = np.abs(1 - 2 * np.arange(m) / m)          # there and back, so no seam
        for j in range(len(p)):
            side = unit(side - way[j] * (side @ way[j]))
            n = np.cos(a)[:, None] * side + np.sin(a)[:, None] * np.cross(way[j], side)
            rings.append(p[j] + rr[j] * n); normals.append(n)
            uvs.append(np.stack([BARK[0] + (BARK[1] - BARK[0]) * across, np.full(m, length[j] / 3.0)], 1))
        tri = []
        for j in range(len(p) - 1):
            for q in range(m):
                a0, a1, b0, b1 = j * m + q, j * m + (q + 1) % m, (j + 1) * m + q, (j + 1) * m + (q + 1) % m
                tri += [a0, a1, b1, a0, b1, b0]
        points = np.concatenate(rings)
        c = np.ones((len(points), 4)); c[:, :3] *= shade(points)[:, None]
        mesh.add(points, np.concatenate(normals), np.concatenate(uvs), c, tri)


class Cards:
    """Cut-out cards: where each starts, the way it goes, the way it faces, its length, its sprite."""

    def __init__(self, at, way, face, length, sprite, fold=0.0, rim=0.0):
        self.rim = rim
        self.at, self.length, self.sprite, self.fold = np.array(at), np.array(length), np.array(sprite), fold
        self.way = unit(np.array(way))
        face = np.array(face)
        self.face = unit(face - self.way * (face * self.way).sum(1, keepdims=True))

    def __len__(self):
        return len(self.at)

    def corners(self, atlas, n, scale):
        """Of the first `n` cards, scaled about their middles: six points each (left, middle, right at the
        start, then at the end), and their texture coordinates. With a `rim` they move in as they grow, lie
        flatter, to stay within its radius and height."""
        at, way, face = self.at[:n], self.way[:n], self.face[:n]
        if self.rim:
            at = at * ([1, 1, 1] - np.array([1, 0, 1]) * np.clip((scale - 1) * self.length.mean() / 2 / self.rim, 0, 0.8))
            way = unit(way * [1, 1 / scale, 1])
        length = self.length[:n, None]
        box = np.array([atlas.sprites[s][0] for s in self.sprite[:n]])
        w = np.array([atlas.sprites[s][1] for s in self.sprite[:n]])[:, None] * length * scale / 2
        tall = np.array([atlas.sprites[s][2] for s in self.sprite[:n]])[:, None] * length
        start = at + way * tall * (1 - scale) / 2 * (0 if self.rim else 1)
        end = start + way * tall * scale
        side = np.cross(way, face)
        down = -face * np.sin(self.fold) * w
        out = np.stack([start - side * np.cos(self.fold) * w + down, start, start + side * np.cos(self.fold) * w + down,
                        end - side * np.cos(self.fold) * w + down, end, end + side * np.cos(self.fold) * w + down], 1)
        mid = (box[:, 0] + box[:, 2]) / 2
        uv = np.stack([np.stack([x, y], 1) for y in (box[:, 3], box[:, 1]) for x in (box[:, 0], mid, box[:, 2])], 1)
        return out, uv

    def covers(self, atlas, n, scale, grid):
        """How much the first `n` cover seen from above, from the side and slantwise, in cells of `grid` metres."""
        k = int(np.clip(np.ceil(self.length[:n].max() * scale / grid * 1.6), 6, 90))
        t = (np.arange(k) + 0.5) / k
        corners, _ = self.corners(atlas, n, scale)
        points = []
        for c, s in zip(corners, self.sprite[:n]):
            alpha = atlas.sprites[s][3]
            hit = alpha[((1 - t) * alpha.shape[0]).astype(int)[:, None], (t * alpha.shape[1]).astype(int)[None]]
            v, x = np.nonzero(hit)
            x, v = t[x][:, None], t[v][:, None]
            row = lambda a, b, d: np.where(x < 0.5, a + (b - a) * 2 * x, b + (d - b) * (2 * x - 1))
            points.append(row(c[0], c[1], c[2]) * (1 - v) + row(c[3], c[4], c[5]) * v)
        p = np.concatenate(points)
        total = 0
        for a, b in ((UP, np.array([1.0, 0, 0])), (np.array([0, 0, 1.0]), UP), (np.array([0, 0.7, 0.7]), np.array([1.0, 0, 0]))):
            c = np.cross(a, b)
            total += len(np.unique(np.floor(np.stack([p @ b, p @ c], 1) / grid).astype(int), axis=0))
        return total

    def scale_of(self, atlas, n, grid):
        """How much larger `n` cards must be to cover what all do."""
        wanted = self.covers(atlas, len(self), 1.0, grid)
        low, high = 1.0, 6.0
        for _ in range(12):
            mid = (low + high) / 2
            low, high = (mid, high) if self.covers(atlas, n, mid, grid) < wanted else (low, mid)
        return high

    def into(self, mesh, atlas, n, scale, normal, shade, flat=False, root=1.0):
        """`root`: how light a card is at its start, 1 at its end."""
        corners, uv = self.corners(atlas, n, scale)
        p = corners.reshape(-1, 3)
        if flat:                                   # two triangles, no fold
            corners, uv = corners[:, [0, 2, 3, 5]], uv[:, [0, 2, 3, 5]]
            p, one, m = corners.reshape(-1, 3), np.array([0, 1, 3, 0, 3, 2]), 4
        else:
            one, m = np.array([0, 1, 4, 0, 4, 3, 1, 2, 5, 1, 5, 4]), 6
        c = np.ones((len(p), 4)); c[:, :3] *= np.repeat(shade[:n], m)[:, None]
        c[np.arange(len(p)) % m < m // 2, :3] *= root
        mesh.add(p, normal(p), uv.reshape(-1, 2), c, one[None] + m * np.arange(n)[:, None])


# ---- plants

def ball(rng, n, centre, size):
    """Points evenly in an ellipsoid."""
    p = unit(rng.normal(size=(n, 3))) * rng.random((n, 1)) ** (1 / 3)
    return np.array(centre) + p * np.array(size)


def bent_trunk(rng, height, lean, step=0.4):
    a = rng.uniform(0, 2 * np.pi)
    way = np.array([np.cos(a), 0, np.sin(a)])
    other = np.array([-np.sin(a), 0, np.cos(a)])
    t = np.linspace(0, 1, max(3, int(height / step)))
    sway = rng.uniform(-0.5, 0.5, 2)
    return [UP * height * s + lean * height * (way * s ** 1.6 + other * 0.35 * np.sin(np.pi * s + sway[0]) * s) for s in t]


def tree(rng, spec, pictures):
    """Acacia-like: a forked trunk under flat lobes of feathery leaves."""
    atlas = Atlas(pictures["sprays"], pictures["bark"])
    height, spread = spec["height"], spec["spread"]
    trunk = bent_trunk(rng, 0.38 * height, spec.get("lean", 0.15))
    top = trunk[-1]
    lobes = [(top + np.array([0, 0.48 * height, 0]), np.array([0.62 * spread, 0.16 * height, 0.62 * spread]))]
    for i in range(spec["lobes"]):
        a = 2 * np.pi * (i + rng.uniform(-0.25, 0.25)) / spec["lobes"]
        d = spread * rng.uniform(0.55, 0.68)
        size = spread * rng.uniform(0.34, 0.46)
        lobes.append((top + np.array([d * np.cos(a), height * rng.uniform(0.22, 0.42), d * np.sin(a)]),
                      np.array([size, 0.12 * height, size])))
    share = np.array([s[0] ** 2 for _, s in lobes]); share = share / share.sum()
    cloud = np.concatenate([ball(rng, int(spec["points"] * f) + 4, c, s) for f, (c, s) in zip(share, lobes)])
    pos, parent = grow(rng, trunk, cloud, 0.45, 2.6, 0.9)
    r, load = radii(parent, spec["trunk"], 0.02, 1.8)

    centres = np.array([c for c, _ in lobes]); sizes = np.array([s for _, s in lobes])

    def depth(p):                                  # 1 on a lobe's skin, 0 in its middle
        e = np.linalg.norm((p[:, None] - centres) / sizes, axis=-1)
        return e.min(1), e.argmin(1)

    def normal(p):                                 # the lobe's own, so that light falls on a crown and not on cards
        _, i = depth(p)
        return unit(unit((p - centres[i]) / sizes[i] ** 2 * sizes[i].mean(1, keepdims=True)) + 0.45 * UP)

    # leaves on the young wood, most of them at its ends
    kids = np.bincount(parent[parent >= 0], minlength=len(pos))
    young = np.arange(len(trunk), len(pos))
    young = young[r[young] <= np.quantile(r[young], 0.7)]
    weight = np.where(kids[young] == 0, 3.0, 1.0)
    pick = rng.choice(young, spec["cards"], p=weight / weight.sum())
    way = unit(pos[pick] - pos[parent[pick]])
    out = normal(pos[pick])
    way = unit(0.6 * way + 0.6 * out * [1, 0.35, 1] + 0.55 * rng.normal(size=way.shape))
    length = spec["leaf"] * rng.uniform(0.75, 1.2, len(pick))
    at = pos[pick] + rng.normal(0, 0.15, way.shape) - 0.25 * way * length[:, None]
    cards = Cards(at, way, UP + 0.55 * rng.normal(size=way.shape), length, rng.integers(4, size=len(pick)), fold=0.35)
    inside, _ = depth(at + 0.4 * way * length[:, None])
    low = np.clip((at[:, 1] - at[:, 1].min()) / np.ptp(at[:, 1]), 0, 1)
    shade = np.clip(0.50 + 0.45 * np.clip(inside, 0, 1.1) ** 1.5 + 0.12 * low, 0, 1) * rng.uniform(0.86, 1.08, len(pick))
    under = lambda p: np.clip(1.0 - 0.45 * np.clip((p[:, 1] - 0.25 * height) / (0.25 * height), 0, 1), 0, 1)

    levels = []
    for share, error, least, tolerance, sides in (
            (1.0, 0, 0.03, 0.05, ((0.2, 8), (0.07, 5), (0, 3))),
            (0.6, 0.35, 0.05, 0.12, ((0.2, 6), (0.07, 4), (0, 3))),
            (0.33, 0.7, 0.09, 0.25, ((0.2, 5), (0, 3))),
            (0.16, 1.4, 0.14, 0.5, ((0, 3),)),
            (0.06, 2.8, 0.2, 1.0, ((0, 3),))):
        bark, leaves = Mesh(), Mesh()
        wood(bark, pos, parent, r, load, least, tolerance, sides, 1.5, under)
        n = max(6, round(share * len(cards)))
        scale = 1.0 if share == 1 else cards.scale_of(atlas, n, spread / 40)
        cards.into(leaves, atlas, n, scale, normal, shade, flat=share < 0.2)
        levels.append((error, bark, leaves, scale))
    return atlas, levels


def dead_tree(rng, spec, pictures):
    """Bare: the wood is the tree, its last twigs are cards. `fallen`: a limb that lies on the ground."""
    atlas = Atlas(pictures["twigs"], pictures["bark"])
    height, spread, fallen = spec["height"], spec["spread"], spec.get("fallen", False)
    trunk = bent_trunk(rng, spec["bole"] * height, spec.get("lean", 0.2), 0.3)
    top = trunk[-1]
    cloud = ball(rng, 4 * spec["points"], top + UP * (1 - spec["bole"]) * 0.5 * height, (spread, (1 - spec["bole"]) * 0.55 * height, spread))
    # a few ragged limbs and not a ball
    a = np.arctan2(cloud[:, 2], cloud[:, 0])
    limbs = rng.uniform(-np.pi, np.pi, spec["limbs"])
    off = np.abs((a[:, None] - limbs + np.pi) % (2 * np.pi) - np.pi).min(1)
    cloud = cloud[off < 0.45][:spec["points"]]
    pos, parent = grow(rng, trunk, cloud, 0.3, 2.4, 0.5, wander=0.38, rise=0.03)
    r, load = radii(parent, spec["trunk"], 0.014, 1.9)
    kids = np.bincount(parent[parent >= 0], minlength=len(pos))
    tips = np.nonzero((kids == 0) | ((r < 0.04) & (rng.random(len(pos)) < 0.25)))[0]
    tips = rng.permutation(tips[tips >= len(trunk)])[:spec["cards"]]
    way = unit(pos[tips] - pos[parent[tips]])
    way = unit(way + 0.45 * rng.normal(size=way.shape))
    length = spec["twig"] * rng.uniform(0.7, 1.2, len(tips))
    at = pos[tips] - 0.06 * way * length[:, None]
    if fallen:
        # laid down along x and pressed flat, the middle of it over the origin
        flat = lambda p: np.stack([p[:, 1], 0.22 * p[:, 0], p[:, 2]], 1)
        pos, at, way = flat(pos), flat(at), unit(flat(way))
        low = min(pos[:, 1].min(), at[:, 1].min())
        middle = np.array([(pos[:, 0].min() + pos[:, 0].max()) / 2, 0.6 * low, 0])
        pos, at = pos - middle, at - middle
    cards = Cards(at, way, rng.normal(size=way.shape) + (2 * UP if fallen else 0), length, rng.integers(4, size=len(tips)))
    shade = rng.uniform(0.8, 1.05, len(tips))
    middle = pos.mean(0)
    levels = []
    for share, error, least, tolerance, sides in (
            (1.0, 0, 0.016, 0.03, ((0.15, 8), (0.05, 5), (0, 3))),
            (0.7, 0.10, 0.03, 0.07, ((0.15, 6), (0.05, 4), (0, 3))),
            (0.4, 0.25, 0.05, 0.16, ((0.15, 5), (0, 3))),
            (0.2, 0.6, 0.08, 0.35, ((0, 3),))):
        k = spec["trunk"] / 0.3
        bark, twigs = Mesh(), Mesh()
        wood(bark, pos, parent, r, load, least * k, tolerance * k, sides, 1.6)
        n = max(4, round(share * len(cards)))
        scale = 1.0 if share == 1 else cards.scale_of(atlas, n, spread / 40)
        cards.into(twigs, atlas, n, scale, lambda p: unit(unit(p - middle) + 0.8 * UP), shade, flat=True)
        levels.append((error * k, bark, twigs, scale))
    return atlas, levels


def ball_of_twigs(rng, spec, pictures):
    """A tumbleweed, one metre in radius: discs of tangled twigs through a ball."""
    atlas = Atlas(pictures["tangles"])
    n = spec["cards"]
    face = unit(rng.normal(size=(n, 3)))
    off = np.concatenate([rng.uniform(0, 0.25, n // 2), rng.uniform(0.5, 0.8, n - n // 2)])
    order = rng.permutation(n); off = off[order]
    way = unit(np.cross(face, rng.normal(size=(n, 3))))
    size = np.sqrt(1 - off ** 2)
    at = face * off[:, None] - way * size[:, None] + UP * 0.93
    cards = Cards(at, way, face, 2 * size, rng.integers(4, size=n))
    middle = UP * 0.93
    shade = rng.uniform(0.75, 1.05, n)
    levels = []
    for share, error in ((1.0, 0), (0.5, 0.15), (0.25, 0.4)):
        m = Mesh(); k = max(3, round(share * n))
        scale = 1.0 if share == 1 else min(cards.scale_of(atlas, k, 0.05), 1.35)
        cards.into(m, atlas, k, scale, lambda p: unit(unit(p - middle) + 0.3 * UP), shade, flat=True)
        levels.append((error, None, m, scale))
    return atlas, levels


def tufts(rng, spec, pictures):
    """A patch of grass, or (`bush`) a dry bush: cards from the ground, the outer ones leaning out."""
    atlas = Atlas(pictures["blades"])
    n, spread = spec["cards"], spec["spread"]
    d = spread * rng.random(n) ** 0.62 if spread else 0.12 * rng.random(n)
    a = np.arange(n) * 2.39996 + rng.normal(0, 0.3, n)
    out = np.stack([np.cos(a), np.zeros(n), np.sin(a)], 1)
    edge = d / max(spread, 1e-6) if spread else np.ones(n)
    lean = rng.uniform(0.0, spec["lean"], n)
    heading = turn_about(out, rng.normal(0, 1.1 if spread else 0.35, n))
    way = heading * np.sin(lean)[:, None] + UP * np.cos(lean)[:, None]
    length = spec["blade"] * rng.uniform(0.7, 1.15, n) * (1 - 0.45 * edge ** 3 if spread else 1)
    at = out * d[:, None] - UP * 0.04
    # it faces up as it leans, and any way it stands
    face = UP - heading * 0.5 + 0.35 * rng.normal(size=way.shape)
    order = rng.permutation(n)
    cards = Cards(at[order], way[order], face[order], length[order], rng.integers(4, size=n), rim=spread)
    shade = rng.uniform(0.75, 1.05, n)
    levels = []
    for share, error in spec["levels"]:
        m = Mesh(); k = max(3, round(share * n))
        scale = 1.0 if share == 1 else cards.scale_of(atlas, k, max(spread, 1.0) / 40)
        lift = spec.get("up", 1.6)
        cards.into(m, atlas, k, scale, lambda p: unit(unit(p * [1, 0.3, 1]) * 0.5 + lift * UP), shade, flat=True, root=spec.get("root", 1.0))
        levels.append((error, None, m, scale))
    return atlas, levels


def turn_about(v, angle):
    """Level vectors turned about +y."""
    c, s = np.cos(angle), np.sin(angle)
    return np.stack([v[:, 0] * c - v[:, 2] * s, v[:, 1], v[:, 0] * s + v[:, 2] * c], 1)


def pictures(rng, folder, table):
    """The sprites of a kind of plant."""
    made, colours = {}, table
    kind = table["sprites"]
    if kind == "fronds":
        leaves = tinted(scan(folder, "jacaranda_tree", "_leaves"), colours["leaf_colour"], colours.get("contrast", 1))
        fronds = [(cut(leaves, (160, 0, 1024, 490)), (0.0, 0.5), -np.pi / 2), (cut(leaves, (0, 325, 445, 720)), (0.0, 0.45), -np.pi / 2),
                  (cut(leaves, (240, 595, 1024, 1024)), (1.0, 0.5), np.pi / 2)]
        made["sprays"] = [spray(rng, fronds, count, 1.25, 0.58) for count in (5, 6, 5, 7)]
    twigs = tinted(scan(folder, "searsia_burchellii"), colours["wood"])
    if kind in ("twigs", "tangles", "bush"):
        bare = [(cut(twigs, (285, 495, 482, 1024)), (0.05, 1.0), 0.0), (cut(twigs, (20, 380, 262, 1010)), (0.0, 0.0), np.pi),
                (cut(twigs, (488, 670, 598, 1010)), (0.5, 1.0), 0.0)]
    if kind == "twigs":
        made["twigs"] = [spray(rng, bare, count, 0.75, 0.66) for count in (3, 4, 5, 4)]
    if kind == "bush":
        made["blades"] = [spray(rng, bare, count, 0.85, 0.72) for count in (9, 11, 10, 12)]
    if kind == "tangles":
        made["tangles"] = []
        for _ in range(4):
            n = 4 * CELL
            canvas = Image.new("RGBA", (n, n))
            for _ in range(46):
                # round the ball's middle, thicker toward its skin
                a, d = rng.uniform(0, 2 * np.pi), 0.40 * n * rng.random() ** 0.4
                picture, root, up = bare[rng.integers(3)]
                stamp(canvas, picture, (n / 2 + d * np.cos(a), n / 2 + d * np.sin(a)), a + np.pi + rng.choice((-1, 1)) * rng.uniform(0.1, 0.9) + up,
                      rng.uniform(0.3, 0.5) * n, root)
            y, x = np.mgrid[0:n, 0:n] - n / 2 + 0.5
            alpha = np.asarray(canvas.getchannel("A")) * (np.hypot(x, y) < 0.497 * n)
            canvas.putalpha(Image.fromarray(alpha.astype(np.uint8)))
            made["tangles"].append(canvas.resize((CELL, CELL), Image.Resampling.BOX))
    if kind == "grass":
        grass = Image.open(folder / "grass_medium_01" / ("grass_medium_01_dry.jpg" if table.get("dry") else "grass_medium_01_diff.jpg")).convert("RGB")
        grass.putalpha(Image.open(folder / "grass_medium_01" / "grass_medium_01_alpha.png").convert("L").resize(grass.size))
        grass = filled(grass, 70)
        clumps = [cut(grass, b) for b in ((200, 758, 500, 900), (36, 888, 205, 1000), (246, 908, 510, 1006), (592, 880, 806, 1014))]
        whole = Image.new("RGBA", (1024, 1024))
        for i, c in enumerate(clumps):
            whole.paste(c, (512 * (i % 2), 300 * (i // 2)))
        whole = tinted(whole, colours["leaf_colour"], colours.get("contrast", 1))
        clumps = [whole.crop((512 * (i % 2), 300 * (i // 2), 512 * (i % 2) + c.width, 300 * (i // 2) + c.height)) for i, c in enumerate(clumps)]
        made["blades"] = clumps
    if kind in ("fronds", "twigs"):
        made["bark"] = tinted(scan(folder, "searsia_burchellii").crop((672, 330, 1014, 1014)), colours["wood"])
    return made


def write(out, name, atlas, levels, table):
    """The glTF: a node a level, the bark's and the cards' primitives in each."""
    blob, views, accessors, meshes, nodes = bytearray(), [], [], [], []

    def accessor(a, kind, component, target):
        a = np.ascontiguousarray(a)
        while len(blob) % 4:
            blob.append(0)
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": a.nbytes, "target": target})
        blob.extend(a.tobytes())
        accessors.append({"bufferView": len(views) - 1, "componentType": component, "count": len(a), "type": kind})
        if kind == "VEC3":
            accessors[-1] |= {"min": a.min(0).tolist(), "max": a.max(0).tolist()}
        return len(accessors) - 1

    has_bark = levels[0][1] is not None
    for k, (error, bark, cards, scale) in enumerate(levels):
        primitives, count = [], []
        for material, m in enumerate([bark, cards] if has_bark else [cards]):
            p, n, uv, c, i = (np.concatenate(x) for x in (m.p, m.n, m.uv, m.c, m.i))
            primitives.append({"material": material, "indices": accessor(i.astype("<u4"), "SCALAR", 5125, 34963), "attributes": {
                "POSITION": accessor(p.astype("<f4"), "VEC3", 5126, 34962), "NORMAL": accessor(unit(n).astype("<f4"), "VEC3", 5126, 34962),
                "TEXCOORD_0": accessor(uv.astype("<f4"), "VEC2", 5126, 34962), "COLOR_0": accessor(np.clip(c, 0, 1).astype("<f4"), "VEC4", 5126, 34962)}})
            count.append(len(i) // 3)
        meshes.append({"primitives": primitives})
        nodes.append({"name": f"LOD{k}", "mesh": k} | ({"extras": {"error": error}} if k else {}))
        print(f"{name} LOD{k}: {' + '.join(map(str, count))} triangles, cards {scale:.2f} times as large, error {error:.2f} m")
    picture = filled(atlas.picture)
    size = table.get("size", SIZE)
    picture.resize((size, size), Image.Resampling.BOX).save(out / f"{name}.png")
    (out / f"{name}.bin").write_bytes(blob)
    texture = {"baseColorTexture": {"index": 0}, "metallicFactor": 0}
    materials = [{"name": f"{name}_bark", "pbrMetallicRoughness": texture | {"roughnessFactor": 0.9}}] if has_bark else []
    materials.append({"name": f"{name}_cards", "doubleSided": True, "alphaMode": "MASK", "alphaCutoff": 0.5,
                      "pbrMetallicRoughness": texture | {"roughnessFactor": table.get("roughness", 0.75)},
                      "extensions": {"KHR_materials_diffuse_transmission": {"diffuseTransmissionFactor": table["transmission"]}}})
    (out / f"{name}.gltf").write_text(json.dumps({
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}], "nodes": nodes, "meshes": meshes,
        "extensionsUsed": ["KHR_materials_diffuse_transmission"],
        "buffers": [{"uri": f"{name}.bin", "byteLength": len(blob)}], "bufferViews": views, "accessors": accessors, "materials": materials,
        "images": [{"uri": f"{name}.png"}], "samplers": [{"magFilter": 9729, "minFilter": 9987}], "textures": [{"source": 0, "sampler": 0}]}))


if __name__ == "__main__":
    file, name, scans, out = sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3]), pathlib.Path(sys.argv[4])
    table = json.loads(pathlib.Path(file).read_text())["models"][name]
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng([table["seed"], 7])
    make = {"tree": tree, "dead_tree": dead_tree, "tumbleweed": ball_of_twigs, "tufts": tufts}[table["plant"]]
    atlas, levels = make(rng, table, pictures(rng, scans, table))
    write(out, name, atlas, levels, table)
