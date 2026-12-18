"""sand.py SCAN_DIR SAND_DIR RIPPLES_DIR: the Mars set's two sand layers.

A wide wind-blown sand (32 m a repeat) and its rippled twin, both tileable,
as the four maps of a scan. The grain, the colour and the roughness are the
sand scan's, tiled 4 x 4; the rest is generated: colour streaks drawn out by
the wind, small ripples, grit, and the twin's ridges 3.6 m apart. Nothing
broader than a few metres goes in: whatever the eye can pick out shows as a
grid from above. Both layers keep the scan's mean colour, so the ripples
fade into the sand where a pixel no longer resolves them.
"""

import os
import sys

import numpy as np
from PIL import Image

SRC, SAND, RIPPLES = sys.argv[1:4]
N = 1024
METRES = 32.0

rng = np.random.default_rng(23)
y, x = np.mgrid[0:N, 0:N] / N
KX, KY = np.meshgrid(*[np.fft.fftfreq(N) * N] * 2)


def noise(lo, hi, slope=1.0, stretch=1.0):
    """Periodic noise of lo..hi cycles a repeat, longer along x by `stretch`;
    zero mean, unit deviation."""
    k = np.hypot(KX * stretch, KY)
    a = np.where((k >= lo) & (k <= hi), 1.0 / np.maximum(k, 1) ** slope, 0)
    f = np.fft.ifft2(a * np.exp(2j * np.pi * rng.random((N, N)))).real
    return (f - f.mean()) / f.std()


def sample(f, u, v):
    """`f` at u, v (in repeats), bilinear and wrapping."""
    u = (u % 1) * N
    v = (v % 1) * N
    i, j = u.astype(int), v.astype(int)
    a, b = u - i, v - j
    i1, j1 = (i + 1) % N, (j + 1) % N
    i, j = i % N, j % N
    return (f[j, i] * (1 - a) + f[j, i1] * a) * (1 - b) + (f[j1, i] * (1 - a) + f[j1, i1] * a) * b


def smoothstep(a, b, v):
    t = np.clip((v - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def scan(name, mode):
    """A map of the scan, 0..1, tiled 4 x 4."""
    im = Image.open(f"{SRC}/{name}")
    if im.mode.startswith("I"):  # 16-bit heights
        im = Image.fromarray((np.asarray(im, float) / 65535 * 255).astype(np.uint8))
    a = np.asarray(im.convert(mode).resize((N // 4, N // 4), Image.LANCZOS), float) / 255.0
    return np.tile(a, (4, 4) + (1,) * (a.ndim - 2))


def save(a, path):
    Image.fromarray((np.clip(a, 0, 1) * 255).round().astype(np.uint8)).save(path)


def write(out, h, shade, warm):
    """The layer's four maps from its height (metres), its brightness (1: the
    scan's) and its warmth (above 0 toward ochre, below toward rose)."""
    os.makedirs(out, exist_ok=True)
    e = METRES / N
    dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / (2 * e)
    dy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) / (2 * e)
    fine = scan("nor_gl.png", "RGB") * 2 - 1
    nx, ny = -dx + 0.4 * fine[..., 0], dy + 0.4 * fine[..., 1]
    length = np.sqrt(nx * nx + ny * ny + 1)
    save(np.stack([nx / length, ny / length, 1 / length], -1) * 0.5 + 0.5, f"{out}/nor_gl.png")
    lo, hi = np.percentile(h, 0.2), np.percentile(h, 99.8)
    save((h - lo) / (hi - lo), f"{out}/Displacement.png")
    tint = np.stack([1 + 0.03 * warm, 1 + 0.10 * warm, 1 - 0.07 * warm], -1)
    c = base * np.clip(shade, 0.35, 1.5)[..., None] * tint
    c *= base.mean((0, 1)) / c.mean((0, 1))
    save(np.clip(c, 0, 1) ** (1 / 2.2), f"{out}/Diffuse.png")
    save(scan("Rough.png", "L"), f"{out}/Rough.png")


wx, wy = noise(1, 5, 1.6), noise(1, 5, 1.6)
u, v = x + 0.012 * wx, y + 0.012 * wy
streak = sample(noise(9, 70, 0.9, 2.2), u, v)  # drawn out along the wind
cloud = sample(noise(8, 60, 0.6, 1.6), u, v)  # patches of a few metres
swell = noise(5, 14, 1.0, 1.5)
# Small ripples, a metre apart, where the wind left them.
small = np.sin(2 * np.pi * (30 * v + 2 * u) + 1.6 * sample(noise(3, 16, 1.2), x, y))
small = small * smoothstep(-0.3, 0.9, sample(noise(2, 10, 1.2, 1.5), u, v))
grain = scan("Displacement.png", "L")
grain = (grain - grain.mean()) / grain.std()

# Grit: sparse stones of 10 to 30 cm.
grit = np.zeros((N, N))
tone = np.zeros((N, N))
where = smoothstep(-0.2, 1.2, cloud)
for _ in range(2600):
    cx, cy = rng.integers(0, N, 2)
    if rng.random() > 0.15 + 0.85 * where[cy, cx]:
        continue
    r = 1.3 + 2.6 * rng.random() ** 3
    side = int(np.ceil(r)) + 1
    jj, ii = np.mgrid[-side : side + 1, -side : side + 1]
    d = np.clip(1 - (ii**2 + (jj * rng.uniform(0.8, 1.4)) ** 2) / r**2, 0, 1)
    at = (cy + jj) % N, (cx + ii) % N
    grit[at] = np.maximum(grit[at], d * r / 4)
    tone[at] = np.where(d > 0, rng.uniform(-1, 0.5), tone[at])

base = scan("Diffuse.png", "RGB") ** 2.2
stone = (grit > 0.05) * (0.16 * tone - 0.06)
streaks = 0.035 * np.clip(streak, -2.2, 2.2) + 0.045 * np.clip(cloud, -2, 2)
warm = 0.22 * np.clip(cloud, -2, 2) + 0.10 * np.clip(streak, -2, 2)
flat = 0.018 * swell + 0.014 * small + 0.008 * streak + 0.002 * grain
write(SAND, flat + 0.05 * grit, 1 + streaks + 0.05 * small + stone, warm)

# The ridges: short, nearly parallel, steeper on the lee side.
phase = 2 * np.pi * (9 * y + x) + 0.8 * noise(1, 3, 1.0) + 0.10 * noise(4, 8, 1.2, 0.6)
crest = 0.5 + 0.5 * np.sin(phase + 0.55 * np.sin(phase))
height = smoothstep(-0.8, 0.9, noise(8, 24, 0.8, 3.0))
trough = (1 - crest) ** 3 * height
write(
    RIPPLES,
    flat * 0.7 + 0.34 * crest * height + 0.03 * grit,
    1 + 0.8 * streaks - 0.26 * trough + 0.06 * height * crest**2 + 0.7 * stone,
    warm,
)
