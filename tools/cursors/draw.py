#!/usr/bin/env python3
"""Draws Skirmish's command cursors: games/skirmish/content/ui/cursors/<command>.png,
each a strip of FRAMES square frames side by side, SIDE pixels each (shown at
half that, so a scaled desktop has the pixels for a sharp one). The hot spot is
the frame's middle. Needs rsvg-convert and Pillow.

    tools/cursors/draw.py [--look reticle|pointer|badge] [--out DIR]
"""
import argparse, io, math, subprocess
from pathlib import Path
from PIL import Image

FRAMES, SIDE = 12, 96
# The orders' colours on the ground (client/skirmish/src/orders.rs).
COLOURS = {"move": "#4fe07a", "fight": "#b98cff", "attack": "#ff5346", "patrol": "#5aa2ff", "guard": "#4fe0e6"}


def stroke(d, colour, width=3.2, fill="none"):
    """A path with a dark rim, so it reads on snow and on lava."""
    return (f'<path d="{d}" fill="none" stroke="#0a0d10" stroke-opacity=".85" stroke-width="{width + 3}"/>'
            f'<path d="{d}" fill="{fill}" stroke="{colour}" stroke-width="{width}"/>')


def solid(d, colour):
    return f'<path d="{d}" fill="{colour}" stroke="#0a0d10" stroke-opacity=".85" stroke-width="2.4" paint-order="stroke"/>'


def turned(body, degrees, x=0, y=0, scale=1.0):
    return f'<g transform="translate({x:.3f} {y:.3f}) rotate({degrees:.3f}) scale({scale:.4f})">{body}</g>'


def ring(r):
    return f"M{r} 0A{r} {r} 0 1 1 {-r} 0A{r} {r} 0 1 1 {r} 0Z"


def arc(r, a, b):
    p = [(r * math.cos(math.radians(t)), r * math.sin(math.radians(t))) for t in (a, b)]
    return f"M{p[0][0]:.3f} {p[0][1]:.3f}A{r} {r} 0 {int(b - a > 180)} 1 {p[1][0]:.3f} {p[1][1]:.3f}"


SHIELD = "M0 -9L8 -6V1C8 6 4 9 0 11C-4 9 -8 6 -8 1V-6Z"
DOT = ring(1.6)


def reticle(kind, t):
    """Marks around the point, open in the middle."""
    c, wave = COLOURS[kind], 0.5 - 0.5 * math.cos(2 * math.pi * t)
    if kind == "attack":  # a cross-hair that closes in
        r = 17 - 4 * wave
        ticks = "".join(turned(stroke(f"M{r - 6:.2f} 0H{r + 4:.2f}", c), a) for a in (0, 90, 180, 270))
        return stroke(ring(13), c, 2.4) + ticks + solid(DOT, c)
    if kind == "move":  # four chevrons pointing in at the place
        r = 17 - 6 * wave
        return "".join(turned(stroke(f"M{r + 5:.2f} -5L{r:.2f} 0L{r + 5:.2f} 5", c), a) for a in (45, 135, 225, 315)) + solid(DOT, c)
    if kind == "fight":  # the cross-hair's ring with the move's chevrons
        r = 16 - 4 * wave
        return stroke(ring(8), c, 2.4) + "".join(
            turned(stroke(f"M{r + 5:.2f} -5L{r:.2f} 0L{r + 5:.2f} 5", c), a) for a in (0, 90, 180, 270)) + solid(DOT, c)
    if kind == "patrol":  # two arrows going round
        head = "M-5 -4L0 1L5 -4"
        arrows = "".join(stroke(arc(14, a + 25, a + 150), c) + turned(stroke(head, c), a + 150, 14 * math.cos(math.radians(a + 150)), 14 * math.sin(math.radians(a + 150))) for a in (0, 180))
        return turned(arrows, 180 * t) + solid(DOT, c)
    # guard: a shield with a ring that spreads
    r = 13 + 6 * t
    return f'<g opacity="{1 - t:.3f}">{stroke(ring(round(r, 2)), c, 2.2)}</g>' + turned(stroke(SHIELD, c, 2.8, c + "55"), 0)


ARROW = "M0 0L0 19L5 14.5L8.5 22L12 20.4L8.6 13H15Z"


def glyph(kind, t):
    """A small sign for a command, about 16 across."""
    c, wave = COLOURS[kind], 0.5 - 0.5 * math.cos(2 * math.pi * t)
    if kind == "attack":
        r = 7 - 1.5 * wave
        return stroke(ring(5), c, 2) + "".join(turned(stroke(f"M{r - 2:.2f} 0H{r + 2.5:.2f}", c, 2.2), a) for a in (0, 90, 180, 270))
    if kind == "move":
        return "".join(f'<g opacity="{0.35 + 0.65 * max(0, math.cos(2 * math.pi * (t - k / 3))):.3f}">'
                       + stroke(f"M{-6 + 5 * k} -5L{-1 + 5 * k} 0L{-6 + 5 * k} 5", c, 2.6) + "</g>" for k in range(3))
    if kind == "fight":
        swing = 10 * wave
        blade = stroke("M0 8V-8M-3.5 4H3.5", c, 2.4)
        return turned(blade, 45 + swing) + turned(blade, -45 - swing)
    if kind == "patrol":
        return turned("".join(stroke(arc(6.5, a + 20, a + 140), c, 2.4) + turned(solid("M-3.6 -1.5H3.6L0 4Z", c), a + 140, 6.5 * math.cos(math.radians(a + 140)), 6.5 * math.sin(math.radians(a + 140))) for a in (0, 180)), 180 * t)
    return turned(stroke(SHIELD, c, 2.4, c + "77"), 0, 0, 0, 0.72 + 0.1 * wave)


def pointer(kind, t):
    """The usual arrow in the command's colour, its sign beside it."""
    return solid(ARROW, COLOURS[kind]) + turned(glyph(kind, t), 0, 13, -11)


def badge(kind, t):
    """A white cross at the point, the command's sign on a disc below."""
    cross = "".join(turned(stroke("M4 0H11", "#ffffff", 2.4), a) for a in (0, 90, 180, 270))
    disc = f'<circle cx="13" cy="13" r="10.5" fill="#0d1216" fill-opacity=".82" stroke="{COLOURS[kind]}" stroke-width="1.6"/>'
    return cross + disc + turned(glyph(kind, t), 0, 13, 13, 0.72)


LOOKS = {"reticle": reticle, "pointer": pointer, "badge": badge}


def strip(look, kind):
    frames = "".join(f'<svg x="{48 * k}" width="48" height="48" viewBox="-24 -24 48 48">{LOOKS[look](kind, k / FRAMES)}</svg>' for k in range(FRAMES))
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{48 * FRAMES}" height="48" fill="none" stroke-linecap="round" stroke-linejoin="round">{frames}</svg>'
    png = subprocess.run(["rsvg-convert", "-w", str(SIDE * FRAMES), "-h", str(SIDE)], input=svg.encode(), stdout=subprocess.PIPE, check=True).stdout
    return Image.open(io.BytesIO(png)).convert("RGBA")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--look", choices=LOOKS, default="reticle")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[2] / "games/skirmish/content/ui/cursors")
    o = p.parse_args()
    o.out.mkdir(parents=True, exist_ok=True)
    for kind in COLOURS:
        strip(o.look, kind).save(o.out / f"{kind}.png", optimize=True)
