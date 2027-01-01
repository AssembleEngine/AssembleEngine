#!/usr/bin/env python3
"""Makes a downloaded .glb an aircraft's: turned about its middle, with places
for its guns, and its side's colour on its paint.

    python3 -I tools/aircraft.py IN.glb OUT.glb --centre X,Y,Z [--pitch DEG]
        [--mount NAME=X,Y,Z ...] [--paint orange|green | --part MATERIAL]

An aircraft turns about its middle, and the game has it at that height, so the
point X,Y,Z of the model (glTF's axes: +Z ahead, +Y up; metres as published)
becomes its origin: the scene goes under a node `Middle` that moves it there,
tipped nose up by --pitch about it. Each --mount is a node of its own beside it
(the converter makes every node a bone), at a place given as --centre is: where
a gun or an engine is. The game finds them by their names
(`games/skirmish/src/air_script.rs`).

--paint is for the models that share Quaternius' colour atlas: the texels of
that colour become a neutral grey with their shading and take alpha 1, the
others keep theirs and take alpha 0, and the material is named
`ae.class_colour`, as `team_mask.py` does for the mechs (docs/models.md).

--part is for a model without textures: that material of it becomes the one in
its side's colour, a light grey named `ae.class_colour`.

Needs Pillow and numpy.
"""
import argparse
import io
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from metal_map import read_glb, write_glb  # noqa: E402

CLASS_COLOUR = "ae.class_colour"
# The masked texels' median grey, linear (team_mask.py's).
GREY = 0.62
# Hues, degrees.
PAINTS = {"orange": (10, 48), "green": (60, 170)}


def linear(c):
    c = c / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def srgb(c):
    c = np.clip(c, 0, 1)
    return np.round(255 * np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)).astype(np.uint8)


def painted(png, colour):
    rgb = np.asarray(Image.open(io.BytesIO(png)).convert("RGB")).astype(np.float64)
    r, g, b = (rgb[..., k] for k in range(3))
    top, low = rgb.max(-1), rgb.min(-1)
    span = np.maximum(top - low, 1e-6)
    hue = 60 * np.where(top == r, ((g - b) / span) % 6, np.where(top == g, (b - r) / span + 2, (r - g) / span + 4))
    of = (hue >= PAINTS[colour][0]) & (hue < PAINTS[colour][1]) & (top - low > 0.35 * top)
    light = linear(rgb) @ np.array([0.2126, 0.7152, 0.0722])
    grey = light * GREY / np.median(light[of])
    out = np.dstack([rgb.astype(np.uint8), np.zeros(of.shape, np.uint8)])
    out[of] = np.dstack([srgb(np.minimum(grey, 0.95))] * 3 + [np.full(of.shape, 255, np.uint8)])[of]
    data = io.BytesIO()
    Image.fromarray(out, "RGBA").save(data, "PNG", optimize=True)
    return data.getvalue()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source")
    p.add_argument("target")
    p.add_argument("--centre", required=True)
    p.add_argument("--pitch", type=float, default=0.0)
    p.add_argument("--mount", action="append", default=[])
    p.add_argument("--paint", choices=PAINTS)
    p.add_argument("--part")
    a = p.parse_args()
    gltf, blob = read_glb(a.source)
    if any(n.get("name") == "Middle" for n in gltf["nodes"]):
        sys.exit("aircraft: it has its middle already: start from the model as published")
    centre = np.array([float(v) for v in a.centre.split(",")])
    # Nose up: about -X, for a model that looks along +Z.
    half = math.radians(-a.pitch) / 2
    turn = np.array([[1, 0, 0], [0, math.cos(2 * half), -math.sin(2 * half)], [0, math.sin(2 * half), math.cos(2 * half)]])
    placed = lambda v: [round(float(c), 6) for c in turn @ (np.asarray(v) - centre)]
    nodes, scene = gltf["nodes"], gltf["scenes"][gltf.get("scene", 0)]
    nodes.append(
        {
            "name": "Middle",
            "children": scene["nodes"],
            "translation": placed([0, 0, 0]),
            "rotation": [round(math.sin(half), 7), 0, 0, round(math.cos(half), 7)],
        }
    )
    scene["nodes"] = [len(nodes) - 1]
    for m in a.mount:
        name, at = m.split("=")
        nodes.append({"name": name, "translation": placed([float(v) for v in at.split(",")])})
        scene["nodes"].append(len(nodes) - 1)
    if a.paint:
        if len(gltf["materials"]) != 1 or len(gltf["images"]) != 1:
            sys.exit("aircraft: --paint is for a model of one material and one image")
        material, image = gltf["materials"][0], gltf["images"][0]
        view = gltf["bufferViews"][image["bufferView"]]
        start = view.get("byteOffset", 0)
        png = painted(blob[start : start + view["byteLength"]], a.paint)
        blob += b"\0" * (-len(blob) % 4)
        gltf["bufferViews"].append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(png)})
        image["bufferView"], image["mimeType"] = len(gltf["bufferViews"]) - 1, "image/png"
        # (The old picture's few kilobytes stay in the buffer, unused.)
        blob += png
        gltf["buffers"][0]["byteLength"] = len(blob)
        material["name"] = CLASS_COLOUR
        material["pbrMetallicRoughness"].update(metallicFactor=0.3, roughnessFactor=0.45)
        material.pop("extras", None)
    if a.part:
        parts = [m for m in gltf["materials"] if m.get("name") == a.part]
        if len(parts) != 1 or gltf.get("images"):
            sys.exit("aircraft: --part is for a material of a model without textures")
        parts[0]["name"] = CLASS_COLOUR
        parts[0]["pbrMetallicRoughness"] = {
            "baseColorFactor": [GREY] * 3 + [1.0],
            "metallicFactor": 0.3,
            "roughnessFactor": 0.45,
        }
    write_glb(a.target, gltf, blob)


main()
