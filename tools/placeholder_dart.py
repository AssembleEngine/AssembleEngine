#!/usr/bin/env python3
"""Writes assets/models/placeholder/dart.glb: the units' placeholder model
(a class without a model of its own is drawn with it). A flat-shaded
tetrahedron, its nose forward, in body radii; one white material named
`ae.class_colour`, which the units' shading tints by the unit's class
colour. glTF's front is +Z and up +Y (the converter turns +Z to the
engine's +X)."""
import json, struct, sys
from pathlib import Path

# Corners in the engine's frame (x forward, y up, z right), body radii.
CORNERS = [(1.3, 0.25, 0.0), (-0.9, 0.0, -0.8), (-0.9, 0.0, 0.8), (-0.5, 0.9, 0.0)]
FACES = [(0, 1, 3), (0, 3, 2), (1, 2, 3), (0, 2, 1)]

def gltf(p):  # engine (x, y, z) -> glTF: forward to +Z, right to -X
    return (-p[2], p[1], p[0])

def sub(a, b): return tuple(x - y for x, y in zip(a, b))
def cross(a, b): return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
def dot(a, b): return sum(x * y for x, y in zip(a, b))

corners = [gltf(c) for c in CORNERS]
centre = tuple(sum(c[i] for c in corners) / 4 for i in range(3))
positions, normals = [], []
for f in FACES:
    a, b, c = (corners[i] for i in f)
    n = cross(sub(b, a), sub(c, a))
    mid = tuple((a[i] + b[i] + c[i]) / 3 for i in range(3))
    if dot(n, sub(mid, centre)) < 0:  # counter-clockwise seen from outside
        b, c = c, b
        n = tuple(-x for x in n)
    length = dot(n, n) ** 0.5
    n = tuple(x / length for x in n)
    positions += [a, b, c]
    normals += [n, n, n]

pos = b"".join(struct.pack("<3f", *p) for p in positions)
nor = b"".join(struct.pack("<3f", *n) for n in normals)
blob = pos + nor
lo = [min(p[i] for p in positions) for i in range(3)]
hi = [max(p[i] for p in positions) for i in range(3)]
doc = {
    "asset": {"version": "2.0", "generator": "tools/placeholder_dart.py"},
    "scene": 0,
    "scenes": [{"nodes": [0]}],
    "nodes": [{"mesh": 0, "name": "dart"}],
    "meshes": [{"name": "dart", "primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}, "material": 0}]}],
    "materials": [{"name": "ae.class_colour",
                   "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.0, "roughnessFactor": 0.7}}],
    "buffers": [{"byteLength": len(blob)}],
    "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(pos), "target": 34962},
                    {"buffer": 0, "byteOffset": len(pos), "byteLength": len(nor), "target": 34962}],
    "accessors": [{"bufferView": 0, "componentType": 5126, "count": 12, "type": "VEC3", "min": lo, "max": hi},
                  {"bufferView": 1, "componentType": 5126, "count": 12, "type": "VEC3"}],
}
text = json.dumps(doc, separators=(",", ":")).encode()
text += b" " * (-len(text) % 4)
blob += b"\0" * (-len(blob) % 4)
out = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(text) + 8 + len(blob))
out += struct.pack("<II", len(text), 0x4E4F534A) + text + struct.pack("<II", len(blob), 0x004E4942) + blob
target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "assets/models/placeholder/dart.glb"
target.write_bytes(out)
print(f"wrote {target} ({len(out)} bytes)")
