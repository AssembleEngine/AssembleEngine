#!/usr/bin/env python3
"""Prepares a scan for `ae-tool model convert`: `tools/props/build.sh` calls it.

    prepare.py PROPS.json NAME SCAN_DIR OUT_DIR

Writes OUT_DIR/NAME.gltf beside its geometry and two textures:

- the colour (`colour`, `contrast` and `occlusion` are the table's, or the model's own): its light and dark `contrast` times as far apart (a power of its brightness), scaled per
  channel in linear light so that its mean is `colour` (between the rock and the sand of the `mars`
  tileset), and darkened in its cracks by `occlusion` times the scan's baked occlusion;
- the normal map as it is.

Both `size` texels a side (1024 if not given). The roughness becomes its mean, so a model has two textures
and not three. Only a `shell` (a scan
of a cliff's face, with no back) stays double-sided.
"""
import json
import pathlib
import shutil
import sys

import numpy as np
from PIL import Image

table, name, scans, out = sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3]), pathlib.Path(sys.argv[4])
table = json.loads(pathlib.Path(table).read_text())
prop = table["models"][name]
scan = prop["scan"]
folder = scans / scan
table |= {key: prop[key] for key in ("colour", "contrast", "occlusion") if key in prop}
out.mkdir(parents=True, exist_ok=True)


def image(suffix):
    return np.asarray(Image.open(folder / "textures" / f"{scan}_{suffix}_1k.jpg").convert("RGB")) / 255.0


srgb = image("diff")
occlusion, roughness, _ = np.moveaxis(image("arm"), -1, 0)
linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
linear *= linear.mean(-1, keepdims=True) ** (table["contrast"] - 1)
linear *= np.array(table["colour"]) / linear.reshape(-1, 3).mean(0)
linear *= (1 - table["occlusion"] * (1 - occlusion))[..., None]
linear = np.clip(linear, 0, 1)
srgb = np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055)
size = (prop.get("size", 1024),) * 2


def shrunk(picture):
    return picture if picture.size == size else picture.resize(size, Image.Resampling.BOX)


shrunk(Image.fromarray(np.round(srgb * 255).astype(np.uint8))).save(out / f"{name}_colour.png")
shrunk(Image.open(folder / "textures" / f"{scan}_nor_gl_1k.jpg").convert("RGB")).save(out / f"{name}_normal.png")
shutil.copyfile(folder / f"{scan}.bin", out / f"{name}.bin")

gltf = json.loads((folder / f"{scan}.gltf").read_text())
assert len(gltf["materials"]) == 1 and len(gltf["buffers"]) == 1, scan
material = gltf["materials"][0]
gltf["buffers"][0]["uri"] = f"{name}.bin"
gltf["images"] = [{"uri": f"{name}_colour.png"}, {"uri": f"{name}_normal.png"}]
gltf["textures"] = [{"source": 0, "sampler": 0}, {"source": 1, "sampler": 0}]
gltf["samplers"] = [{"magFilter": 9729, "minFilter": 9987}]
gltf["materials"] = [{
    "name": name,
    "doubleSided": prop.get("shell", False),
    "normalTexture": {"index": 1, "scale": material["normalTexture"].get("scale", 1)},
    "pbrMetallicRoughness": {
        "baseColorTexture": {"index": 0},
        "metallicFactor": 0,
        "roughnessFactor": round(float(roughness.mean()), 3),
    },
}]
(out / f"{name}.gltf").write_text(json.dumps(gltf))
