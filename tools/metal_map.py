#!/usr/bin/env python3
"""Gives a Quaternius mech's .glb a metallic-roughness texture, made from the
colours of its base colour texture.

    python3 -I tools/metal_map.py IN.glb OUT.glb [PREVIEW.png]

The mechs' textures are flat colours: green paint, grey plates, orange trim,
white markings, rust and dark panel lines. Each texel is told by its hue,
saturation and value, and takes its row of SURFACES. Run again on its own
output, it replaces the map it made.

The paint and the plates are only partly metallic. The renderer reflects a
clear sky and one ground colour: a full metal, which has no diffuse, comes
out nearly black from above, where it reflects the zenith.

The map is half the base texture's size, BC7 with its mips (mode 6 blocks),
in a KTX2 image that `ae-tool model convert` keeps as it is. Roughness is in
G and metalness in B (glTF), R and A are 1.

Needs Pillow and numpy.
"""
import io
import json
import struct
import sys

import numpy as np
from PIL import Image

JSON, BIN = 0x4E4F534A, 0x004E4942
IMAGE = "metallic_roughness"

# Metalness and roughness.
SURFACES = {
    "line": (0.0, 0.70),  # panel lines, gaps, the space between the islands
    "dark metal": (0.80, 0.35),  # joints, barrels
    "plate": (0.85, 0.25),
    "marking": (0.0, 0.45),  # white paint
    "green paint": (0.65, 0.20),
    "primer": (0.0, 0.55),  # the bluish chips in the plates
    "orange paint": (0.15, 0.35),
    "rust": (0.0, 0.85),
}


def classify(rgb):
    """Per texel, its index into SURFACES."""
    c = rgb.astype(np.float32)
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    top, low = c.max(-1), c.min(-1)
    span = np.maximum(top - low, 1e-6)
    sat = (top - low) / np.maximum(top, 1.0)
    hue = np.where(top == r, ((g - b) / span) % 6, np.where(top == g, (b - r) / span + 2, (r - g) / span + 4)) * 60
    name = list(SURFACES).index
    grey = np.select(
        [top < 56, top < 100, top < 182], [name("line"), name("dark metal"), name("plate")], name("marking")
    )
    warm = np.where((sat > 0.87) | (top < 100), name("rust"), name("orange paint"))
    cool = np.where(sat > 0.45, name("green paint"), name("primer"))
    return np.select(
        [(sat < 0.15) | (top < 48), (hue < 75) | (hue > 330), hue < 185],
        [grey, warm, name("green paint")],
        cool,
    )


def half(a):
    h, w = a.shape[:2]
    if min(h, w) == 1:
        return a.reshape(max(h // 2, 1), -1, 2).mean(1, keepdims=True) if h > 1 else a
    return a.reshape(h // 2, 2, w // 2, 2, -1).mean((1, 3))


WEIGHTS = np.array([0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64])


def bc7(level):
    """(roughness, metalness) in 0..1 as BC7 mode 6 blocks, R and A 255."""
    h, w = level.shape[:2]
    pad = np.pad(level, ((0, -h % 4), (0, -w % 4), (0, 0)), mode="edge") * 255.0
    bh, bw = pad.shape[0] // 4, pad.shape[1] // 4
    px = pad.reshape(bh, 4, bw, 4, 2).transpose(0, 2, 1, 3, 4).reshape(-1, 16, 2)
    # The block's texels along their principal axis, from end to end.
    mean = px.mean(1, keepdims=True)
    d = px - mean
    xx, yy, xy = (d[..., 0] ** 2).sum(1), (d[..., 1] ** 2).sum(1), (d[..., 0] * d[..., 1]).sum(1)
    angle = 0.5 * np.arctan2(2 * xy, xx - yy)
    axis = np.stack([np.cos(angle), np.sin(angle)], -1)[:, None]
    t = (d * axis).sum(-1, keepdims=True)
    # Endpoints of 7 bits and a low bit of 1 (which R and A, 255, need).
    ends = [mean + reach * axis for reach in (t.min(1, keepdims=True), t.max(1, keepdims=True))]
    e0, e1 = (np.clip(np.round((e[:, 0] - 1) / 2), 0, 127).astype(np.int64) for e in ends)

    def indices(e0, e1):
        a, b = (2 * e0 + 1)[:, None], (2 * e1 + 1)[:, None]
        ramp = ((64 - WEIGHTS[:, None]) * a + WEIGHTS[:, None] * b + 32) >> 6
        return ((px[:, :, None] - ramp[:, None]) ** 2).sum(-1).argmin(-1)

    i = indices(e0, e1)
    # The first texel's index has 3 bits: its top bit must be 0.
    swap = i[:, 0] >= 8
    e0, e1 = np.where(swap[:, None], e1, e0), np.where(swap[:, None], e0, e1)
    i = np.where(swap[:, None], 15 - i, i)
    bits = np.zeros((len(px), 128), np.uint8)
    at = 0

    def put(value, n):
        nonlocal at
        for k in range(n):
            bits[:, at] = (value >> k) & 1
            at += 1

    put(np.full(len(px), 1 << 6), 7)
    full = np.full(len(px), 127)
    for value in (full, full, e0[:, 0], e1[:, 0], e0[:, 1], e1[:, 1], full, full):
        put(value, 7)
    put(full, 1)
    put(full, 1)
    for k in range(16):
        put(i[:, k], 3 if k == 0 else 4)
    assert at == 128
    return np.packbits(bits, axis=1, bitorder="little").tobytes()


def ktx2(width, height, levels):
    """A KTX2 file of BC7_UNORM levels, largest first."""
    # The basic data format descriptor: BC7, BT.709, linear, 4x4 blocks of
    # 16 bytes, one sample.
    block = struct.pack("<IHHBBBB4B8B", 0, 2, 40, 134, 1, 1, 0, 3, 3, 0, 0, 16, 0, 0, 0, 0, 0, 0, 0)
    block += struct.pack("<HBB4BII", 0, 127, 0, 0, 0, 0, 0, 0, 0xFFFFFFFF)
    dfd = struct.pack("<I", len(block) + 4) + block
    head = 80 + 24 * len(levels)
    at = head + len(dfd)
    body, index = b"", [None] * len(levels)
    for k in reversed(range(len(levels))):
        body += b"\0" * (-(at + len(body)) % 16)
        index[k] = (at + len(body), len(levels[k]), len(levels[k]))
        body += levels[k]
    out = bytes([0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A])
    out += struct.pack("<9I", 145, 1, width, height, 0, 0, 1, len(levels), 0)
    out += struct.pack("<4I2Q", head, len(dfd), 0, 0, 0, 0)
    for entry in index:
        out += struct.pack("<3Q", *entry)
    return out + dfd + body


def read_glb(path):
    data = open(path, "rb").read()
    magic, version, _ = struct.unpack_from("<4sII", data)
    if magic != b"glTF" or version != 2:
        sys.exit(f"metal_map: {path} is not a glTF 2.0 binary")
    chunks, at = {}, 12
    while at < len(data):
        size, kind = struct.unpack_from("<II", data, at)
        chunks[kind] = data[at + 8 : at + 8 + size]
        at += 8 + size
    return json.loads(chunks[JSON]), chunks[BIN]


def write_glb(path, gltf, blob):
    text = json.dumps(gltf, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    blob += b"\0" * (-len(blob) % 4)
    out = struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(blob))
    out += struct.pack("<II", len(text), JSON) + text + struct.pack("<II", len(blob), BIN) + blob
    open(path, "wb").write(out)


def main():
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    gltf, blob = read_glb(sys.argv[1])
    if len(gltf["materials"]) != 1:
        sys.exit("metal_map: only a model of one material")
    if gltf["materials"][0].get("name") == "ae.class_colour":
        sys.exit("metal_map: team_mask.py has greyed the paint: start from the model without its mask")
    pbr = gltf["materials"][0]["pbrMetallicRoughness"]
    base = gltf["textures"][pbr["baseColorTexture"]["index"]]
    view = gltf["bufferViews"][gltf["images"][base["source"]]["bufferView"]]
    start = view.get("byteOffset", 0)
    rgb = np.asarray(Image.open(io.BytesIO(blob[start : start + view["byteLength"]])).convert("RGB"))
    if rgb.shape[0] != rgb.shape[1] or rgb.shape[0] & (rgb.shape[0] - 1):
        sys.exit("metal_map: only a square base texture, a power of two a side")

    kinds = classify(rgb)
    values = np.array(list(SURFACES.values()), np.float64)[:, ::-1]
    level = half(values[kinds])
    side = level.shape[0]
    if len(sys.argv) == 4:
        shown = np.concatenate([np.ones_like(level[..., :1]), level], -1)
        Image.fromarray(np.round(shown * 255).astype(np.uint8)).save(sys.argv[3])
    levels = []
    while True:
        levels.append(bc7(level))
        if level.shape[0] == 1:
            break
        level = half(level)
    file = ktx2(side, side, levels)

    # The map replaces its own earlier version (the last view), or is added.
    image = {"bufferView": len(gltf["bufferViews"]), "mimeType": "image/ktx2", "name": IMAGE}
    if gltf["images"][-1].get("name") == IMAGE:
        image["bufferView"] = gltf["images"][-1]["bufferView"]
        old = gltf["bufferViews"].pop()
        if image["bufferView"] != len(gltf["bufferViews"]):
            sys.exit("metal_map: the earlier map is not the last buffer view")
        blob = blob[: old["byteOffset"]]
        gltf["images"].pop()
        gltf["textures"].pop()
    blob += b"\0" * (-len(blob) % 16)
    gltf["bufferViews"].append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(file)})
    blob += file
    gltf["buffers"][0]["byteLength"] = len(blob)
    gltf["images"].append(image)
    texture = {"extensions": {"KHR_texture_basisu": {"source": len(gltf["images"]) - 1}}}
    if "sampler" in base:
        texture["sampler"] = base["sampler"]
    gltf["textures"].append(texture)
    for key in ("extensionsUsed", "extensionsRequired"):
        gltf[key] = sorted(set(gltf.get(key, [])) | {"KHR_texture_basisu"})
    pbr["metallicRoughnessTexture"] = dict(pbr["baseColorTexture"], index=len(gltf["textures"]) - 1)
    pbr["metallicFactor"] = pbr["roughnessFactor"] = 1.0
    write_glb(sys.argv[2], gltf, blob)
    for k, name in enumerate(SURFACES):
        print(f"{name:13} {100 * (kinds == k).mean():5.1f}%")
    print(f"metal_map: {sys.argv[2]}: {side}x{side}, {sum(map(len, levels))} bytes")


if __name__ == "__main__":
    main()
