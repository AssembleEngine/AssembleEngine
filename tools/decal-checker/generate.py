#!/usr/bin/env python3
"""Writes the labelled checker decals, for looking at how decals are drawn.

Both sets share one colour map: 8x8 cells named A1 to H8 (letter: row, number:
column), the four centre ones orange and red. They differ in the second
texture, `a_checker_mat.tga` (linear RGBA: height with 128 neutral, metalness,
roughness, glow):

- `atlas/`: the same neutral surface everywhere, to look at the mapping alone.
- `atlas-full/`: every channel tested, each in its own cells. The rim cells
  (rows A and H, columns 1 and 8) stay neutral: the decal fades out there.

      column   2       3       4       5       6       7
      row B    roughness 0 to 1 in fifths, dielectric
      row C    roughness 0 to 1 in fifths, metal
      row D    metal   glow    glow    glow    glow    metal
               1/4     1/4     1/2     3/4     1       3/4
      row E    metal   glow    glow    glow    glow    metal
               1/2     1       3/4     1/2     1/4     1
      row F    raised  sunken  dome    bowl    pyramid pit
               block   block
      row G    ridge   ridge   ridge   ripples stairs  raised
               along u along v diagonal        up +u   label

  Metal cells in rows D and E have roughness 1/4. Glow sits at the centre
  because the shader holds it there, and it shows only while the decal itself
  glows (two seconds for an explosion's scar). It is a black body's, so 1/4 is
  too cold to see.

Needs Pillow and numpy.

    tools/decal-checker/generate.py
    cargo run --release --bin ae-client -- --scars tools/decal-checker/atlas-full --decal-relief rcsm
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SIZE = 512
CELL = SIZE // 8
NEUTRAL = (128, 0, 200, 0)
# Height of the shapes over and under neutral, of 255.
RELIEF = 48
HERE = Path(__file__).resolve().parent
FONT = ImageFont.load_default(size=44)


def label(draw, row, col, fill):
    centre = (col * CELL + CELL // 2, row * CELL + CELL // 2)
    draw.text(centre, "ABCDEFGH"[row] + str(col + 1), font=FONT, fill=fill, anchor="mm")


def colour_map():
    image = Image.new("RGBA", (SIZE, SIZE))
    draw = ImageDraw.Draw(image)
    for row in range(8):
        for col in range(8):
            light = (row + col) % 2 == 1
            if row in (3, 4) and col in (3, 4):
                fill = (230, 150, 60, 255) if light else (170, 60, 40, 255)
            else:
                fill = (235, 235, 225, 255) if light else (40, 70, 120, 255)
            x, y = col * CELL, row * CELL
            draw.rectangle([x, y, x + CELL - 1, y + CELL - 1], fill=fill)
            label(draw, row, col, (20, 20, 20, 255) if light else (255, 255, 255, 255))
    return image


def full_material():
    m = np.empty((SIZE, SIZE, 4), np.float64)
    m[:] = NEUTRAL
    height, metal, rough, glow = (m[..., i] for i in range(4))

    def cell(row, col):
        """The texels of a cell by its name: cell("B", 2) is B2."""
        y, x = "ABCDEFGH".index(row) * CELL, (col - 1) * CELL
        return slice(y, y + CELL), slice(x, x + CELL)

    for i in range(6):
        rough[cell("B", 2 + i)] = rough[cell("C", 2 + i)] = 51 * i
        metal[cell("C", 2 + i)] = 255
    for at, level in ((("D", 2), 64), (("E", 2), 128), (("D", 7), 192), (("E", 7), 255)):
        metal[cell(*at)] = level
        rough[cell(*at)] = 64
    for i, level in enumerate((64, 128, 192, 255)):
        glow[cell("D", 3 + i)] = level
        glow[cell("E", 6 - i)] = level

    # Shapes in -1..1 over a cell (u right, v down), 0 on the cell's border.
    axis = (np.arange(CELL) + 0.5) / CELL * 2 - 1
    u, v = np.meshgrid(axis, axis)
    square = np.maximum(abs(u), abs(v))
    inside = np.clip((0.9 - square) / 0.15, 0, 1)  # bevelled edge
    block = np.clip((0.8 - square) / 0.2, 0, 1)
    dome = np.sqrt(np.clip(1 - (u**2 + v**2) / 0.8**2, 0, 1))
    pyramid = np.clip(1 - square / 0.85, 0, 1)

    def ridge(across):
        return np.clip(1 - abs(across) / 0.3, 0, 1) * inside

    shapes = {
        ("F", 2): block,
        ("F", 3): -block,
        ("F", 4): dome,
        ("F", 5): -dome,
        ("F", 6): pyramid,
        ("F", 7): -pyramid,
        ("G", 2): ridge(v),
        ("G", 3): ridge(u),
        ("G", 4): ridge((u - v) / np.sqrt(2)),
        ("G", 5): 0.5 * np.sin(4 * np.pi * u) * inside,
        ("G", 6): np.floor((u + 1) * 2) / 3 * inside,
    }
    for at, shape in shapes.items():
        height[cell(*at)] += RELIEF * shape

    text = Image.new("L", (SIZE, SIZE))
    label(ImageDraw.Draw(text), 6, 6, 255)
    height[cell("G", 7)] += RELIEF * (np.asarray(text)[cell("G", 7)] / 255)
    return Image.fromarray(np.round(m).astype(np.uint8), "RGBA")


colour = colour_map()
for folder, material in (
    ("atlas", Image.new("RGBA", (SIZE, SIZE), NEUTRAL)),
    ("atlas-full", full_material()),
):
    out = HERE / folder
    out.mkdir(exist_ok=True)
    colour.save(out / "a_checker.tga")
    material.save(out / "a_checker_mat.tga")
