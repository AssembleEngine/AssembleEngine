"""Suggests a ground material for every cell of a map from the shape of its land.

The renderer draws the material a cell names and places nothing itself, so what
this returns goes into the map (`types.png`), where it can be looked at and
painted over. `tools/maps/mesas.py` shows its use.

- ripples on the open floor of low ground, away from slopes, where the wind has room;
- broken rock on medium slopes and out from the feet of steep ones, in lobes;
- stones in patches of about 130 m, on level ground beside slopes and on high ground;
- sand everywhere else.
"""
import numpy as np

SAND, RIPPLES, STONES, BROKEN_ROCK = range(4)


def ss(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def even(a):
    """`a` with its values spread evenly over 0..1 (their ranks): a threshold is then a share of the map."""
    _, i, n = np.unique(a, return_inverse=True, return_counts=True)
    return ((np.cumsum(n) - n / 2) / a.size)[i].reshape(a.shape)


def span(h, size):
    """The lowest and highest ground in blocks of `size` cells, blended between blocks, per cell."""
    cells = len(h) - 1
    k = cells // size
    c = (np.arange(cells) + 0.5) / size - 0.5
    i = np.floor(c).astype(int)
    f = ss(0, 1, c - i)
    out = []
    for pick in (np.min, np.max):
        b = np.array([[pick(h[y * size:(y + 1) * size + 1, x * size:(x + 1) * size + 1]) for x in range(k)] for y in range(k)])
        at = lambda dy, dx: b[np.ix_(np.clip(i + dy, 0, k - 1), np.clip(i + dx, 0, k - 1))]
        fy, fx = f[:, None], f[None, :]
        out.append((at(0, 0) * (1 - fx) + at(0, 1) * fx) * (1 - fy) + (at(1, 0) * (1 - fx) + at(1, 1) * fx) * fy)
    return out


def land(h, cell, noise):
    """A material per cell. `h`: the ground at the cells' corners (metres, `cells + 1` a side, a
    multiple of 64 cells); `cell`: a cell's side in metres; `noise(metres, seed)`: a noise per corner with
    features that size."""
    corner = lambda a: (a[:-1, :-1] + a[1:, :-1] + a[:-1, 1:] + a[1:, 1:]) / 4
    field = lambda metres, seed: even(corner(noise(metres, seed)))
    dy = corner(np.gradient(h, cell, axis=0))
    dx = corner(np.gradient(h, cell, axis=1))
    slope = 1 - 1 / np.sqrt(1 + dx * dx + dy * dy)       # 1 - normal.y, as a tileset's `cliff_slope`

    def moved(a, y, x):                                  # the value `y`, `x` cells away
        n = np.arange(len(a))
        return a[np.ix_(np.clip(n + y, 0, len(a) - 1), np.clip(n + x, 0, len(a) - 1))]

    around = [(0, -3), (0, 3), (-3, 0), (3, 0)]
    steep = np.max([np.hypot(moved(dx, *o), moved(dy, *o)) for o in around], axis=0)
    hollow = moved(dx, 0, 3) - moved(dx, 0, -3) + moved(dy, 3, 0) - moved(dy, -3, 0)  # above 0 at a slope's foot
    lo, hi = span(h, 8)
    open_ = 1 - ss(0.12, 0.55, (hi - lo) / (8 * cell))
    lo, hi = span(h, 64)
    raised = (corner(h) - lo) / np.maximum(hi - lo, 0.2 * 8 * cell)
    floor = open_ * (1 - ss(0.2, 0.5, raised))           # 1 on the open floor of low ground
    edge = np.maximum(1 - open_, 0.5 * ss(0.4, 0.8, raised))  # 1 beside slopes and rims

    out = np.full(slope.shape, SAND)
    out[0.63 * field(52, 1) + 0.37 * field(26, 2) - 0.35 + 0.44 * floor > 0.58] = RIPPLES
    banked = slope + 0.18 * (field(30, 3) - 0.5) * ss(0.25, 0.7, steep) + 0.14 * ss(0.35, 0.9, steep) * np.clip(hollow, -1, 1)
    stones = 0.6 * field(130, 4) + 0.4 * field(45, 5) - 0.30 + 0.36 * edge > 0.63
    out[stones & (banked < 0.035)] = STONES
    out[banked > 0.095] = BROKEN_ROCK
    return out
