#!/usr/bin/env python3
"""Gives a Quaternius mech's .glb a team-colour mask, in the alpha of its base
colour texture, made from the texture's colours.

    python3 -I tools/team_mask.py IN.glb OUT.glb [SURFACE...]

The texels of the SURFACEs (`metal_map.py`'s names; "green paint" by default;
of "marking", the white paint, only the broad plates, not letters and stripes)
take alpha 1 and become a neutral grey with their shading, the others keep
their colour and take alpha 0. The material is named `ae.class_colour`: the
renderer multiplies its base colour by the unit's side's colour, by as much as
the alpha says (docs/models.md).

`metal_map.py` tells the surfaces by their colours too, so it runs first.

Needs Pillow and numpy.
"""
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from metal_map import SURFACES, classify, read_glb, write_glb  # noqa: E402

CLASS_COLOUR = "ae.class_colour"
# The masked texels' median grey, linear.
GREY = 0.62


def broad(of):
    """The areas of the mask `of`, each whole, that are somewhere at least a
    20th of the texture wide, over their rust and lines."""
    small = Image.fromarray(of.astype(np.uint8) * 255).reduce(of.shape[0] // 512)
    area = small.point(lambda v: 255 * (v > 127))
    grow, shrink = ImageFilter.MaxFilter(3), ImageFilter.MinFilter(3)
    core = area.filter(grow).filter(grow).filter(shrink).filter(shrink)
    for _ in range(12):
        core = core.filter(shrink)
    area, core = np.asarray(area) > 0, np.asarray(core) > 0
    core &= area
    while True:
        wider = (np.asarray(Image.fromarray(core).convert("L").filter(ImageFilter.MaxFilter(5))) > 0) & area
        if (wider == core).all():
            break
        core = wider
    whole = Image.fromarray(core).convert("L").filter(grow).resize(of.shape[::-1], Image.Resampling.NEAREST)
    return of & (np.asarray(whole) > 0)


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    surfaces = sys.argv[3:] or ["green paint"]
    if unknown := set(surfaces) - set(SURFACES):
        sys.exit(f"team_mask: no surface {', '.join(unknown)}: {', '.join(SURFACES)}")
    gltf, blob = read_glb(sys.argv[1])
    if len(gltf["materials"]) != 1:
        sys.exit("team_mask: only a model of one material")
    material = gltf["materials"][0]
    if material.get("name") == CLASS_COLOUR:
        sys.exit("team_mask: the model has its mask already: start from the one without")
    base = gltf["textures"][material["pbrMetallicRoughness"]["baseColorTexture"]["index"]]
    view = gltf["bufferViews"][gltf["images"][base["source"]]["bufferView"]]
    start = view.get("byteOffset", 0)
    rgb = np.asarray(Image.open(io.BytesIO(blob[start : start + view["byteLength"]])).convert("RGB"))

    kinds = classify(rgb)
    c = rgb / 255.0
    linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    grey = linear @ np.array([0.2126, 0.7152, 0.0722])
    mask = np.zeros(kinds.shape, bool)
    for name in surfaces:
        of = kinds == list(SURFACES).index(name)
        if name == "orange paint":  # not the pale rust, which is greyer
            of &= rgb.max(-1) - rgb.min(-1).astype(np.int16) > 0.65 * rgb.max(-1)
        if name == "marking":
            of = broad(of)
        if not of.any():
            sys.exit(f"team_mask: the texture has no {name}")
        grey[of] *= GREY / np.median(grey[of])
        mask |= of
    grey = np.clip(grey, 0, 1)
    grey = np.where(grey <= 0.0031308, grey * 12.92, 1.055 * grey ** (1 / 2.4) - 0.055)
    grey = np.round(grey * 255).astype(np.uint8)[..., None]
    out = np.dstack([np.where(mask[..., None], grey, rgb), mask.astype(np.uint8) * 255])
    file = io.BytesIO()
    Image.fromarray(out).save(file, "PNG", optimize=True)
    png = file.getvalue()

    # The texture takes its old one's place; the views after it move.
    later = [v for v in gltf["bufferViews"] if v.get("byteOffset", 0) > start]
    end = min((v["byteOffset"] for v in later), default=len(blob))
    padded = png + b"\0" * (-len(png) % 16)
    blob = blob[:start] + padded + blob[end:]
    for v in later:
        v["byteOffset"] += len(padded) - (end - start)
    view["byteLength"] = len(png)
    gltf["buffers"][0]["byteLength"] = len(blob)
    material["name"] = CLASS_COLOUR
    write_glb(sys.argv[2], gltf, blob)
    print(f"team_mask: {sys.argv[2]}: {100 * mask.mean():.1f}% of the texture")


if __name__ == "__main__":
    main()
