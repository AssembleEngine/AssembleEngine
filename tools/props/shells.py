#!/usr/bin/env python3
"""Measures the open scans for the map's scatterer (`tools/maps/scatter.py`).

    shells.py PROPS.json SCAN_DIR OUT.json

A scan of a cliff's face is a shell: seen from behind, or over its upper edge, it is a hollow sheet. What
places one must keep its whole rim in the ground. For every `shell` (and the outcrop, open below) this writes
the points of the rim and some of the face, in the game's axes (+x the front, +y up), in units of the footprint, which
is drawn at a prop's radius. The committed `tools/maps/shells.json` is its output.
"""
import json
import pathlib
import sys

import numpy as np

table, scans, out = json.loads(pathlib.Path(sys.argv[1]).read_text())["models"], pathlib.Path(sys.argv[2]), sys.argv[3]
shells = {}
for name, prop in table.items():
    if not (prop.get("shell") or name == "outcrop"):
        continue
    scan = prop["scan"]
    gltf, data = json.loads((scans / scan / f"{scan}.gltf").read_text()), (scans / scan / f"{scan}.bin").read_bytes()

    def read(i):
        a = gltf["accessors"][i]
        v = gltf["bufferViews"][a["bufferView"]]
        kind = {5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]]
        width = {"SCALAR": 1, "VEC3": 3}[a["type"]]
        return np.frombuffer(data, kind, a["count"] * width, v.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(-1, width)

    primitive = gltf["meshes"][0]["primitives"][0]
    points, faces = read(primitive["attributes"]["POSITION"]).astype(float), read(primitive["indices"]).reshape(-1, 3)
    # one point where vertices differ only in their UVs or normals
    _, first, one = np.unique(np.round(points / 1e-4).astype(int), axis=0, return_index=True, return_inverse=True)
    points, faces = points[first], one.ravel()[faces]
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    edges = edges[edges[:, 0] != edges[:, 1]]
    edges, uses = np.unique(edges, axis=0, return_counts=True)
    rim = np.unique(edges[uses == 1])
    foot = np.abs(points[:, [0, 2]]).max()             # (ae_model: the farthest along an axis)
    rng = np.random.default_rng(1)
    # (the scan's +z is the game's +x)
    pack = lambda i: [[round(float(c), 3) for c in (points[k, 2] / foot, points[k, 1] / foot, -points[k, 0] / foot)] for k in i]
    shells[name] = {"rim": pack(rim), "face": pack(rng.choice(len(points), 240, replace=False))}
pathlib.Path(out).write_text(json.dumps(shells, separators=(",", ":")).replace('{"rim"', '\n{"rim"') + "\n")
