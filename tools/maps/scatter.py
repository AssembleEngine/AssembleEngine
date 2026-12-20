"""Suggests what stands and lies on a map from the shape of its land.

What this returns goes into the map (`props.json`, `decor.json`, and the ground it paints into
`types.png`), where it can be looked at and edited. `tools/maps/mesas.py` shows its use. Nothing is
strewn at random: everything has a cause in the land, and noise only varies how much of it there is.

- **Rock falls from walls.** Pieces of cliff stand against the feet of cliffs, over the stretched rock;
  boulders lie out from the feet, the more the higher the wall, the farther the fewer; slabs lie along the
  rims; small stones lie among them and thin out with them. Elsewhere rock shows in a few places alone, where
  a rise has worn down to it: an outcrop with its rubble, on ground painted as broken rock.
- **Dead wood stands where water once ran.** The rain's way over the land (its drainage) gives the washes.
  Groves of dead trees stand along them, their fallen trunks and branches at their feet, dry bushes and
  grass down the bed.
- **The wind takes the tumbleweeds** until something stops them: walls that face it, dead groves, outcrops.
- **Green grows at chosen shores** (`oases`): trees back from the water, grass thick along it, dry
  grass where it ends, on ground painted as meadow.

A thing is a prop when it is in somebody's way and decor when it is not: stones under `LEAST` metres in
radius, grass, branches, bushes, tumbleweeds.
"""
import heapq
import json
import pathlib

import numpy as np

PROPS = ["boulder_a", "boulder_b", "boulder_c", "outcrop", "slab", "cliff",
         "log", "dead_tree_a", "dead_tree_b", "tree_a", "tree_b"]
DECOR = ["stone_a", "stone_b", "branch", "tumbleweed", "dry_bush", "dry_grass", "grass"]
BOULDERS = ("boulder_a", "boulder_b", "boulder_c")
LEAST = 1.5
# the open scans' rims and faces (tools/props/shells.py)
SHELLS = {name: {k: np.array(v) for k, v in shell.items()}
          for name, shell in json.loads((pathlib.Path(__file__).parent / "shells.json").read_text()).items()}
WIND = np.array([0.8, 0.6])         # the way it blows (x, z)


def ss(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def near(solid, height, reach):
    """Per cell how many solid cells lie within `reach` cells, and the way to them and their
    height on average (0 where there are none)."""
    n = len(solid)
    count = np.zeros((n, n)); gx = np.zeros((n, n)); gy = np.zeros((n, n)); up = np.zeros((n, n))
    s = np.pad(solid.astype(float), reach); h = np.pad(height, reach)
    for dy in range(-reach, reach + 1):
        for dx in range(-reach, reach + 1):
            d = np.hypot(dx, dy)
            if 0 < d <= reach:
                at = np.s_[reach + dy:reach + dy + n, reach + dx:reach + dx + n]
                count += s[at]; gx += s[at] * dx / d; gy += s[at] * dy / d; up += s[at] * h[at]
    return count, gx, gy, up / np.maximum(count, 1)


def distance(mask, reach):
    """Cells to the nearest one of `mask`, `reach` where there is none nearer."""
    n = len(mask)
    out = np.where(mask, 0.0, float(reach))
    m = np.pad(mask, reach)
    for dy in range(-reach, reach + 1):
        for dx in range(-reach, reach + 1):
            d = np.hypot(dx, dy)
            if 0 < d < reach:
                out = np.where(m[reach + dy:reach + dy + n, reach + dx:reach + dx + n], np.minimum(out, d), out)
    return out


def drainage(ground, mouths, rough):
    """How many cells' rain runs through each, and the cell it goes to (-1: none): every cell gives its own
    the way to one of `mouths` (the cost of starting there; inf: none) that costs least, where a step costs
    the `rough`ness of the ground and, dearly, what it climbs. On ground too flat to decide, the roughness
    does, so a stream winds."""
    n = len(ground)
    cost = np.where(np.isfinite(mouths), mouths, np.inf).reshape(-1)
    way = np.full(n * n, -1)
    g, r = ground.reshape(-1).tolist(), rough.reshape(-1).tolist()
    done = np.zeros(n * n, bool)
    heap = [(cost[i], i) for i in np.nonzero(np.isfinite(cost))[0].tolist()]
    heapq.heapify(heap)
    cost = cost.tolist()
    order = []
    steps = [(dy, dx, float(np.hypot(dy, dx))) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
    while heap:
        c, i = heapq.heappop(heap)
        if done[i]:
            continue
        done[i] = True
        order.append(i)
        y, x = divmod(i, n)
        for dy, dx, d in steps:
            if 0 <= y + dy < n and 0 <= x + dx < n:
                j = i + dy * n + dx
                to = c + d * r[j] + 6 * max(g[i] - g[j], 0)
                if to < cost[j]:
                    cost[j] = to
                    way[j] = i
                    heapq.heappush(heap, (to, j))
    rain = np.ones(n * n)
    for i in reversed(order):
        if way[i] >= 0:
            rain[way[i]] += rain[i]
    return rain.reshape(n, n), way.reshape(n, n)


class Land:
    """The land's fields, per cell, and the lists that fill."""

    def __init__(self, h, cell, solid, allowed, water, noise, rng):
        """`h`: the ground at the cells' corners, metres; `solid`: the cells that are cliff; `allowed`: the
        cells that may hold anything; `water`: its level; `noise(metres, seed)`: a noise per cell, 0 to 1
        evenly."""
        self.h, self.cell, self.solid, self.allowed, self.rng, self.noise = h, cell, solid, allowed, rng, noise
        self.n = len(solid)
        corners = np.stack([h[:-1, :-1], h[1:, :-1], h[:-1, 1:], h[1:, 1:]])
        self.ground, self.rise = corners.mean(0), np.ptp(corners, axis=0)
        self.water = water
        self.wet = corners.min(0) < water
        self.shore = distance(self.wet, 16)
        self.count, self.gx, self.gy, self.top = near(solid, self.ground, 2)
        self.far, _, _, self.far_top = near(solid, self.ground, 5)
        self.flat = allowed & ~solid & (self.rise < 5) & ~self.wet
        self.wall = np.where(self.far > 0, np.maximum(self.far_top - self.ground, 0), 0)   # the wall's height above, about
        self.foot = self.flat & (self.count > 0) & (self.top > self.ground + 4)
        self.apron = self.flat & (self.far > 0) & (self.far_top > self.ground + 4)
        self.rim = self.flat & (self.count > 0) & (self.top < self.ground - 4)
        self.open = self.flat & (self.far == 0) & (self.rise < 2.5)
        self.props, self.decor = [], []
        self.taken, self.small = {}, {}                # what is there already: the props; the decor too

    def at(self, px, pz):                              # the ground's height there
        n, h = self.n, self.h
        px, pz = np.clip(px / self.cell, 0, n - 1e-3), np.clip(pz / self.cell, 0, n - 1e-3)
        i, j = int(pz), int(px)
        f, g = pz - i, px - j
        return (h[i, j] * (1 - g) + h[i, j + 1] * g) * (1 - f) + (h[i + 1, j] * (1 - g) + h[i + 1, j + 1] * g) * f

    def of(self, field, x, z):
        i, j = int(z // self.cell), int(x // self.cell)
        return field[i, j] if 0 <= i < self.n and 0 <= j < self.n else field.dtype.type(0)

    def slot(self, grid, x, z, apart, size=32.0):
        """Takes the place unless something kept is nearer than `apart` metres."""
        cx, cz = int(x // size), int(z // size)
        for gx in range(cx - 1, cx + 2):
            for gz in range(cz - 1, cz + 2):
                for px, pz, pr in grid.get((gx, gz), ()):
                    if (x - px) ** 2 + (z - pz) ** 2 < max(apart, pr) ** 2:
                        return False
        grid.setdefault((cx, cz), []).append((x, z, apart))
        return True

    def put(self, kind, x, z, turn, radius, share, lean, foot=None):
        """`share` of its radius in the ground, under the lowest ground around it (or around `foot`), so that
        no edge shows over a slope."""
        fx, fz, reach = (x, z, 0.7 * radius) if foot is None else (*foot, 0.4 * radius)
        low = min(self.at(fx + reach * np.cos(a), fz + reach * np.sin(a)) for a in np.arange(8) * np.pi / 4)
        sink = radius * share + (1 - lean) * max(self.at(x, z) - low, 0)
        props = kind in PROPS
        (self.props if props else self.decor).append(((PROPS if props else DECOR).index(kind), x, z, turn, radius, sink, lean))

    def ats(self, px, pz):                             # `at`, of arrays
        n, h = self.n, self.h
        px, pz = np.clip(px / self.cell, 0, n - 1e-3), np.clip(pz / self.cell, 0, n - 1e-3)
        i, j = pz.astype(int), px.astype(int)
        f, g = pz - i, px - j
        return (h[i, j] * (1 - g) + h[i, j + 1] * g) * (1 - f) + (h[i + 1, j] * (1 - g) + h[i + 1, j + 1] * g) * f

    def fit(self, kind, x, z, turn, radius, *, tries=1, shift=0.0, sway=0.0, least=0.25, deep=0.3):
        """Puts an open scan where no part of its rim shows: its highest point of the rim is `deep` metres in
        the ground. Of `tries` places up to `shift` radii into what it faces away from (and half as far out),
        a radius of 0.6 to 1.1 and a turn within `sway` degrees, the one that shows the most; none when that
        is under `least` of its face. What keeps others away is then its own place."""
        rng, shell = self.rng, SHELLS[kind]
        a = np.radians(turn + rng.uniform(-1, 1, tries) * sway)
        c = radius * (rng.uniform(0.6, 1.1, tries) if tries > 1 else np.ones(1))
        into, side = rng.uniform(-0.5 * shift, shift, tries) * radius, rng.uniform(-0.5, 0.5, tries) * shift * radius
        px = x - np.cos(a) * into + np.sin(a) * side
        pz = z + np.sin(a) * into + np.cos(a) * side

        def over(points):                              # how far they are over the ground with the origin at height 0
            qx, qy, qz = (points * 1.0).T[:, None, :] * c[None, :, None]
            gx = px[:, None] + np.cos(a)[:, None] * qx + np.sin(a)[:, None] * qz
            gz = pz[:, None] - np.sin(a)[:, None] * qx + np.cos(a)[:, None] * qz
            return qy - self.ats(gx, gz)
        y = -deep - over(shell["rim"]).max(1)
        shown = over(shell["face"]) + y[:, None]
        part = (shown > 0.3).mean(1) * (shown.max(1) > 1.2)
        best = int(np.argmax(part * c))
        if part[best] < least or not self.slot(self.taken, px[best], pz[best], 1.1 * c[best]):
            return False
        self.props.append((PROPS.index(kind), px[best], pz[best], np.degrees(a[best]), c[best],
                           self.at(px[best], pz[best]) - y[best], 0))
        return True

    def plant(self, kind, x, z, radius, apart, lean=0.0, sink=0.03, turn=None):
        """One that grows or lies there, when it may."""
        if not self.of(self.flat, x, z):
            return False
        small = kind in DECOR
        if not self.slot(self.small if small else self.taken, x, z, apart):
            return False
        if small:                                      # not inside a prop
            for gx in range(-1, 2):
                for gz in range(-1, 2):
                    for px, pz, pr in self.taken.get((int(x // 32) + gx, int(z // 32) + gz), ()):
                        if (x - px) ** 2 + (z - pz) ** 2 < (0.7 * pr) ** 2 and pr < 30:
                            return False
        # (a trunk's foot alone stands on the ground, not its crown)
        fx = self.at(x, z) - min(self.at(x + 0.5 * np.cos(a), z + 0.5 * np.sin(a)) for a in np.arange(8) * np.pi / 4) if lean == 0 else 0
        (self.decor if small else self.props).append(
            ((DECOR if small else PROPS).index(kind), x, z, self.rng.uniform(0, 360) if turn is None else turn, radius,
             radius * sink + fx, lean))
        return True

    def pick(self, share):
        """Places in the cells, as many as `share` a cell on average, in a random order."""
        many = self.rng.poisson(share)
        cy, cx = np.nonzero(many)
        cy, cx = (np.repeat(a, many[cy, cx]) for a in (cy, cx))
        jx, jz = self.rng.random((2, len(cx)))
        order = self.rng.permutation(len(cx))
        return cy[order], cx[order], ((cx + jx) * self.cell)[order], ((cy + jz) * self.cell)[order]

    def facing(self, cy, cx):                          # the turn whose front (+x) looks away from the cliff
        return np.degrees(np.arctan2(self.gy[cy, cx], -self.gx[cy, cx]))

    # ---- rock

    def rocks(self):
        rng, cell = self.rng, self.cell
        high = ss(2, 18, self.wall)
        fall = high * (0.45 + 0.55 * ss(0.15, 0.8, self.noise(220, 1)))     # where more has come down
        # cliff pieces stand out of the wall, their open backs in it; where none fits, a great rock lies at
        # its foot now and then
        beside, *_ = near(self.solid, self.ground, 1)
        cy, cx, x, z = self.pick(np.where(self.foot & (beside > 0), 0.8 * fall, 0))
        radius = rng.uniform(9, 17, len(cx))
        for i in range(len(cx)):
            turn = self.facing(cy[i], cx[i])
            if not self.fit("cliff", x[i], z[i], turn, radius[i], tries=300, shift=1.6, sway=30) \
                    and rng.random() < 0.25:
                self.fit("outcrop", x[i], z[i], turn + 90, rng.uniform(4, 8), tries=20, shift=0.6, sway=40, least=0.45)
        # fallen boulders, then stones among and below them
        away = distance(self.solid, 8)
        for share, low, span in ((0.24 * fall * np.exp(-(away - 1) / 1.1), 1.8, 5.5), (0.06 * fall * np.exp(-(away - 1) / 2.0), 1.6, 3.0)):
            cy, cx, x, z = self.pick(np.where(self.apron, share, 0))
            radius = low + span * rng.random(len(cx)) ** 2.2
            for i in range(len(cx)):
                if self.slot(self.taken, x[i], z[i], radius[i] * 1.1):
                    self.put(rng.choice(BOULDERS), x[i], z[i], rng.uniform(0, 360), radius[i], rng.uniform(0.15, 0.4), rng.uniform(0.4, 1))
        self.stones(np.where(self.apron, 2.3 * fall * np.exp(-(away - 1) / 1.5), 0))
        # the rims, and what is about to fall from them
        cy, cx, x, z = self.pick(np.where(self.rim, 0.05 + 0.06 * self.noise(160, 2), 0))
        way = np.hypot(self.gx[cy, cx], self.gy[cy, cx]) + 1e-6
        for i in range(len(cx)):
            r = rng.uniform(1.6, 4.0)
            px, pz = x[i] + self.gx[cy[i], cx[i]] / way[i] * 3, z[i] + self.gy[cy[i], cx[i]] / way[i] * 3      # toward the edge
            if self.slot(self.taken, px, pz, r * 1.2):
                self.put("slab" if rng.random() < 0.7 else rng.choice(BOULDERS), px, pz, self.facing(cy[i], cx[i]) + 90 + rng.normal(0, 25), r,
                         rng.uniform(0.15, 0.35), 0.7)
        self.stones(np.where(self.rim, 0.35, 0))

    def stones(self, share):
        rng = self.rng
        _, _, x, z = self.pick(share)
        for i in range(len(x)):
            r = 0.4 + (LEAST - 0.4) * rng.random() ** 2
            if self.of(self.flat, x[i], z[i]) and self.slot(self.small, x[i], z[i], r):
                self.put("stone_a" if rng.random() < 0.6 else "stone_b", x[i], z[i], rng.uniform(0, 360), r, rng.uniform(0.15, 0.45), 1)

    def outcrops(self, paint, broken, apart=620.0):
        """Rock where a rise is worn down to it: the tops of the open ground's swells."""
        rng, cell = self.rng, self.cell
        n = self.n
        k = 14
        ground = np.pad(self.ground, k, mode="edge")
        top = np.ones((n, n), bool); low = np.full((n, n), np.inf)
        for dy in range(-k, k + 1, 2):
            for dx in range(-k, k + 1, 2):
                g = ground[k + dy:k + dy + n, k + dx:k + dx + n]
                top &= self.ground >= g
                low = np.minimum(low, g)
        clear = distance(self.solid | self.wet, 12) >= 12
        ys, xs = np.nonzero(top & clear & self.open & (self.ground - low > 2.0))
        places = {}
        for i in np.argsort(-(self.ground - low)[ys, xs]):
            x, z = (xs[i] + 0.5) * cell, (ys[i] + 0.5) * cell
            if not self.slot(places, x, z, apart, apart):
                continue
            size = rng.uniform(6, 10)
            self.fit("outcrop", x, z, rng.uniform(0, 360), size, tries=40, shift=0.4, sway=180, least=0.4)
            lie = rng.uniform(0, np.pi)                # the bed of rock shows along a line
            for _ in range(rng.integers(5, 9)):
                d, r = rng.normal(0, 1.7) * size, rng.uniform(LEAST, 0.5 * size)
                px, pz = x + d * np.cos(lie) + rng.normal(0, 0.5) * size, z + d * np.sin(lie) + rng.normal(0, 0.5) * size
                if self.slot(self.taken, px, pz, 1.1 * r):
                    self.put(rng.choice(BOULDERS + ("slab",)), px, pz, np.degrees(-lie) + rng.normal(0, 30), r, rng.uniform(0.2, 0.45), 1)
            yy, xx = np.mgrid[0:n, 0:n]
            a, b = (xx + 0.5) * cell - x, (yy + 0.5) * cell - z
            along, across = a * np.cos(lie) + b * np.sin(lie), -a * np.sin(lie) + b * np.cos(lie)
            bed = np.hypot(along / (3.4 * size), across / (1.7 * size)) + 0.5 * (self.noise(40, 3) - 0.5)
            paint[(bed < 1) & self.flat] = broken
            self.stones(np.where((bed < 1.6) & self.flat, 2.2 * np.clip(1.6 - bed, 0, 1), 0))
        return [(x, z) for rows in places.values() for x, z, _ in rows]

    # ---- plants

    def washes(self, clear, least=600):
        """The cells of `clear` where the water of `least` cells and more came together, on open ground; how
        many it was; the way it ran (a unit vector)."""
        # to the river and the ponds, or off the map
        mouths = np.where(self.wet, 0.0, np.inf)
        edge = np.ones(self.wet.shape, bool); edge[1:-1, 1:-1] = False
        mouths = np.where(edge & ~self.wet, 60.0, mouths)
        rough = 0.12 + 3.5 * self.noise(170, 12) ** 3 + 1.5 * self.noise(70, 13) ** 3 + 0.5 * self.rng.random(self.wet.shape)
        rain, way = drainage(self.ground, mouths, rough)
        bed = (rain >= least) & clear & self.flat & (self.far == 0) & (self.shore >= 12)
        i = np.where(way >= 0, way, np.arange(self.n ** 2).reshape(self.n, self.n))
        # where it goes over the next few cells
        for _ in range(3):
            i = np.where(way.reshape(-1)[i] >= 0, way.reshape(-1)[i], i)
        y, x = np.divmod(i, self.n)
        yy, xx = np.mgrid[0:self.n, 0:self.n]
        d = np.stack([x - xx, y - yy], -1).astype(float)
        return bed, rain, d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-9)

    def dead_wood(self, paint, stony, clear, apart=120.0):
        rng, cell = self.rng, self.cell
        bed, rain, way = self.washes(clear)
        near_bed = distance(bed, 6)
        paint[(near_bed < 0.6 + 1.0 * self.noise(110, 16)) & self.flat & (self.life < 0.1) & (self.noise(60, 4) > 0.06)] = stony
        # the groves: along the washes, the greater first
        ys, xs = np.nonzero(bed)
        places = {}
        order = np.argsort(-np.log(rain[ys, xs]) + rng.normal(0, 0.8, len(ys)))
        for i in order:
            x, z = (xs[i] + rng.random()) * cell, (ys[i] + rng.random()) * cell
            gap = apart * rng.uniform(0.75, 1.5)
            if not self.slot(places, x, z, gap, 200.0):
                continue
            run = way[ys[i], xs[i]]
            bank = np.array([-run[1], run[0]])
            trees = []
            for _ in range(rng.integers(3, 9)):
                along, off = rng.normal(0, 22), rng.choice((-1, 1)) * rng.uniform(5, 17)
                px, pz = np.array([x, z]) + along * run + off * bank
                r = rng.uniform(4.2, 7.4)
                if self.plant("dead_tree_a" if rng.random() < 0.55 else "dead_tree_b", px, pz, r, 10):
                    trees.append((px, pz, r))
            if trees and rng.random() < 0.55:          # one that fell, along the stream
                px, pz = np.array([x, z]) + rng.normal(0, 14) * run + rng.normal(0, 4) * bank
                self.plant("log", px, pz, rng.uniform(2.8, 4.6), 6, lean=1, sink=0.05,
                           turn=np.degrees(np.arctan2(-run[1], run[0])) + rng.normal(0, 25))
            for px, pz, r in trees:                    # what broke off lies under it
                for _ in range(rng.integers(3, 7)):
                    a, d = rng.uniform(0, 2 * np.pi), r * rng.uniform(0.35, 1.5)
                    self.plant("branch", px + d * np.cos(a), pz + d * np.sin(a), rng.uniform(1.8, 3.8), 2.4, lean=1, sink=0.0)
                if rng.random() < 0.4:                 # and what the wind brought
                    p = np.array([px, pz]) - WIND * rng.uniform(1.0, 2.2)
                    self.plant("tumbleweed", *p, rng.uniform(0.6, 1.1), 1.5, sink=0.05)
        # bushes and grass down the beds
        thick = self.noise(90, 5)
        wet = np.clip(1 - near_bed / 3.5, 0, 1) * self.flat * (self.shore >= 10)
        for kind, share, low, high_ in (("dry_bush", 0.34, 1.4, 3.0), ("dry_grass", 0.95, 1.6, 3.4)):
            _, _, x, z = self.pick(share * wet * ss(0.5, 0.8, thick))
            for px, pz in zip(x, z):
                self.plant(kind, px, pz, rng.uniform(low, high_), 2.2, lean=1 if kind == "dry_grass" else 0.3)
        # the foot of a wall has the shade and the rain off the rock
        _, _, x, z = self.pick(np.where(self.apron & (self.far < 12), 0.22 * ss(0.62, 0.85, self.noise(140, 6)), 0))
        for px, pz in zip(x, z):
            self.plant("dry_bush", px, pz, rng.uniform(1.2, 2.6), 2.8, lean=0.3)
        return bed

    def blown(self, outcrops):
        """Tumbleweeds against what stopped them."""
        rng = self.rng
        way = np.hypot(self.gx, self.gy) + 1e-6
        faces = (self.gx * WIND[0] + self.gy * WIND[1]) / way        # 1: the wind blows right onto the wall
        pocket = np.where(self.foot, ss(0.5, 0.95, faces) * ss(0.45, 0.8, self.noise(110, 7)), 0)
        cy, cx, x, z = self.pick(0.5 * pocket)
        for i in range(len(x)):
            self.plant("tumbleweed", x[i], z[i], rng.uniform(0.7, 1.4), 1.6, sink=0.05)
        for ox, oz in outcrops:
            for _ in range(rng.integers(2, 6)):
                p = np.array([ox, oz]) - WIND * rng.uniform(9, 15) + np.array([-WIND[1], WIND[0]]) * rng.normal(0, 7)
                self.plant("tumbleweed", *p, rng.uniform(0.7, 1.4), 1.6, sink=0.05)

    def green(self, rich, beds, calm, paint, meadows):
        """Green along all the water, as far as the water reaches: thickest at its edge, then thinner and
        thinner grass, then tufts on bare sand. `rich`: per cell how much grows there (0 to 1); `beds`: the
        cells whose ground is green under water too (a pond's); `calm`: where things may stand, 0 to 1 (they
        thin out toward what must stay clear; the ground's grass does not stop there); `meadows`: the
        materials, from thick to thin."""
        rng, n = self.rng, self.n
        # from the water, cells: ragged bays and tongues, and a long way in some places, a short one in others
        away = distance(self.wet, 40)
        ragged = 0.5 * self.noise(150, 8) + 0.3 * self.noise(60, 9) + 0.2 * self.noise(28, 15) - 0.5
        reach = (16 + 20 * rich) * (1 + 0.9 * ragged)
        low = 1 - ss(7, 24, self.ground - self.water)
        life = np.clip(1 - away / np.maximum(reach, 1), 0, 1) ** 0.8 * low * (0.55 + 0.45 * rich)
        life *= 1 - 0.8 * (self.rise > 5)
        life = self.life = np.where(away < 40, life, 0)
        # each grass gives way to the next by patches, some large, some a cell wide
        patches = 0.40 * self.noise(45, 17) + 0.30 * self.noise(20, 18) + 0.30 * rng.random((n, n))
        patches = (np.argsort(np.argsort(patches, axis=None)) / n ** 2).reshape(n, n) - 0.5
        dry = ~self.solid & (self.ground > self.water - 0.6)
        value = life + 0.28 * patches
        paint[(life > 0.02) & dry & (paint != 3)] = 0
        for material, least in zip(reversed(meadows), (0.12, 0.34, 0.60)):
            paint[(value > least) & (life > 0.02) & dry] = material
        paint[beds] = meadows[0]
        stand = self.allowed * calm
        # trees in clumps, back from the edge of the water, the fewer the drier
        clump = self.noise(70, 10)
        _, _, x, z = self.pick(np.where(self.flat & (away > 1), 0.55 * stand * ss(0.25, 0.75, life) * ss(0.50, 0.72, clump + 0.18 * rich), 0))
        trees = []
        for px, pz in zip(x, z):
            big = rng.random() < 0.55
            r = rng.uniform(6.0, 9.5) if big else rng.uniform(4.2, 6.5)
            if self.plant("tree_a" if big else "tree_b", px, pz, r, r * rng.uniform(1.25, 2.4)):
                trees.append((px, pz))
        # grass: in drifts, closed along the water; drier kinds take over farther out
        damp = self.allowed & ~self.solid & (self.rise < 5) & (self.ground > self.water - 0.15)
        drift = 0.12 + 0.88 * ss(0.35, 0.75, self.noise(28, 11))
        _, _, x, z = self.pick(np.where(damp, 2.6 * stand * ss(0.2, 0.95, life) * drift, 0))
        for px, pz in zip(x, z):
            if self.of(damp, px, pz) and self.at(px, pz) > self.water + 0.05 and self.slot(self.small, px, pz, 2.0):
                self.put("grass", px, pz, rng.uniform(0, 360), rng.uniform(2.2, 4.8), 0.01, 1)
        _, _, x, z = self.pick(np.where(self.flat, 0.5 * stand * ss(0.02, 0.22, life) * (1 - ss(0.3, 0.6, life)) * drift, 0))
        for px, pz in zip(x, z):
            self.plant("dry_grass" if rng.random() < 0.8 else "dry_bush", px, pz, rng.uniform(1.6, 3.2), 2.2, lean=1)
        return trees


def rim_cells(kind, x, z, turn, radius, cell, cells):
    """The cells (rows, columns) the rim of an open scan that stands there goes through."""
    a, (qx, _, qz) = np.radians(turn), SHELLS[kind]["rim"].T * radius
    at = np.stack([z - np.sin(a) * qx + np.cos(a) * qz, x + np.cos(a) * qx + np.sin(a) * qz])
    return tuple(np.clip(at // cell, 0, cells - 1).astype(int))


def package(kinds, things):
    """The file's text: a line a thing."""
    rows = ",\n".join("[%d,%.1f,%.1f,%.0f,%.2f,%.2f,%.2g]" % (k, x, z, t % 360, r, s, l) for k, x, z, t, r, s, l in things)
    names = ", ".join(f'"{k}"' for k in kinds)
    return f'{{\n"version": 1,\n"kinds": [{names}],\n"props": [\n{rows}\n]\n}}\n'
