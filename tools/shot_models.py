#!/usr/bin/env python3
"""Writes the solid shots' models, assets/models/shots/NAME.glb: the Amphibian's
rocket, the aircraft's missile, the jet's bomb, and the ships' shell, torpedo and
depth charge.

  tools/shot_models.py [FOLDER]

In metres, the origin at the nose and the front along glTF's +Z (docs/models.md,
Shots in flight). Then, for each,

  ae-tool model convert assets/models/shots/NAME.glb games/skirmish/content/models/shots/NAME.aemodel

Materials are factors alone, no textures. The emissive factor times its
strength times 19,660.8 is the luminance in cd/m2 (docs/lighting.md)."""
import json, math, struct, sys
from pathlib import Path

SIDES = 16
GLOW = [1.0, 0.28, 0.035]
STEEL = ([0.10, 0.11, 0.12], 0.7, 0.42, 0.0)
# A shot's `body`, from the nose back: metres behind it, the radius, and the
# material of the band that starts there. A radius given twice is a hard edge.
# Its `fins`, four of each: (metres behind the nose, metres out) round the edge.
# Its `materials`: base colour, metallic, roughness, emissive strength.
SHOTS = {
    "rocket": {
        "body": [
            (0.00, 0.000, "nose"), (0.10, 0.085, "nose"), (0.28, 0.165, "nose"), (0.48, 0.228, "nose"), (0.69, 0.272, "nose"),
            (0.69, 0.290, "stripe"), (0.90, 0.290, "stripe"),
            (0.90, 0.284, "enamel"), (2.20, 0.284, "enamel"),
            (2.20, 0.262, "collar"), (2.50, 0.240, "collar"), (2.65, 0.205, "collar"),
            (2.65, 0.205, "rim"), (2.65, 0.165, "rim"),
            (2.65, 0.165, "nozzle"), (2.52, 0.080, "nozzle"), (2.52, 0.000, "nozzle"),
        ],
        "fins": [[(1.70, 0.27), (2.40, 0.69), (2.73, 0.69), (2.52, 0.23)]],
        "thick": 0.016,
        "materials": {
            "nose": ([0.115, 0.120, 0.130], 0.0, 0.42, 0.0),
            "stripe": ([0.62, 0.075, 0.030], 0.0, 0.45, 0.0),
            "enamel": ([0.58, 0.58, 0.56], 0.0, 0.38, 0.0),
            "collar": ([0.20, 0.19, 0.18], 0.9, 0.45, 0.0),
            "rim": ([0.09, 0.08, 0.075], 0.9, 0.55, 0.12),
            "nozzle": ([0.05, 0.04, 0.035], 0.0, 0.8, 2.1),
            "fin": ([0.16, 0.165, 0.175], 0.2, 0.5, 0.0),
        },
    },
    # Slender: a glass seeker, small wings in front of the middle, a long motor.
    "missile": {
        "body": [
            (0.00, 0.000, "seeker"), (0.04, 0.060, "seeker"), (0.13, 0.110, "seeker"), (0.26, 0.142, "seeker"),
            (0.26, 0.150, "nose"), (0.62, 0.165, "nose"),
            (0.62, 0.170, "stripe"), (0.74, 0.170, "stripe"),
            (0.74, 0.165, "enamel"), (2.86, 0.165, "enamel"),
            (2.86, 0.152, "collar"), (3.02, 0.135, "collar"),
            (3.02, 0.135, "rim"), (3.02, 0.108, "rim"),
            (3.02, 0.108, "nozzle"), (2.92, 0.050, "nozzle"), (2.92, 0.000, "nozzle"),
        ],
        "fins": [
            [(0.95, 0.16), (1.28, 0.44), (1.40, 0.44), (1.40, 0.16)],
            [(2.35, 0.16), (2.74, 0.54), (3.00, 0.54), (2.98, 0.14)],
        ],
        "thick": 0.013,
        "materials": {
            "seeker": ([0.020, 0.024, 0.032], 0.0, 0.10, 0.0),
            "nose": ([0.150, 0.155, 0.165], 0.3, 0.42, 0.0),
            "stripe": ([0.70, 0.42, 0.030], 0.0, 0.45, 0.0),
            "enamel": ([0.66, 0.67, 0.68], 0.0, 0.34, 0.0),
            "collar": ([0.20, 0.19, 0.18], 0.9, 0.45, 0.0),
            "rim": ([0.09, 0.08, 0.075], 0.9, 0.55, 0.12),
            "nozzle": ([0.05, 0.04, 0.035], 0.0, 0.8, 2.1),
            "fin": ([0.24, 0.245, 0.255], 0.3, 0.5, 0.0),
        },
    },
    # Falls free: no motor. A blunt nose with its fuze, the fattest third of the
    # way back, a tail cone in its fins.
    "bomb": {
        "body": [
            (0.00, 0.000, "fuze"), (0.01, 0.055, "fuze"), (0.12, 0.070, "fuze"),
            (0.12, 0.105, "case"), (0.24, 0.205, "case"), (0.42, 0.295, "case"), (0.64, 0.350, "case"), (0.70, 0.358, "case"),
            (0.70, 0.366, "stripe"), (0.80, 0.366, "stripe"),
            (0.80, 0.360, "case"), (1.30, 0.352, "case"), (1.62, 0.310, "case"), (1.92, 0.235, "case"), (2.20, 0.150, "case"),
            (2.20, 0.150, "plate"), (2.20, 0.000, "plate"),
        ],
        "fins": [[(1.60, 0.30), (1.86, 0.46), (2.40, 0.46), (2.40, 0.10)]],
        "thick": 0.018,
        "materials": {
            "fuze": ([0.42, 0.36, 0.22], 0.9, 0.35, 0.0),
            "case": ([0.115, 0.135, 0.085], 0.0, 0.50, 0.0),
            "stripe": ([0.70, 0.46, 0.035], 0.0, 0.45, 0.0),
            "plate": ([0.10, 0.10, 0.10], 0.6, 0.55, 0.0),
            "fin": ([0.095, 0.110, 0.075], 0.0, 0.55, 0.0),
        },
    },
    # The ships' gun shell: a pointed nose, copper bands.
    "shell": {
        "body": [
            (0.00, 0.000, "nose"), (0.12, 0.05, "nose"), (0.40, 0.14, "nose"), (0.75, 0.22, "nose"), (1.10, 0.27, "nose"),
            (1.10, 0.27, "case"), (1.55, 0.28, "case"),
            (1.55, 0.30, "band"), (1.72, 0.30, "band"),
            (1.72, 0.27, "case2"), (2.05, 0.23, "case2"), (2.05, 0.00, "case2"),
        ],
        "fins": [],
        "thick": 0.016,
        "materials": {
            "nose": STEEL,
            "case": ([0.24, 0.25, 0.22], 0.3, 0.5, 0.0),
            "band": ([0.55, 0.24, 0.10], 0.9, 0.35, 0.0),
            "case2": STEEL,
        },
    },
    # A blunt torpedo with a painted head and a ring of fins.
    "fish": {
        "body": [
            (0.00, 0.000, "head"), (0.03, 0.17, "head"), (0.14, 0.29, "head"), (0.34, 0.36, "head"), (0.62, 0.38, "head"),
            (0.62, 0.38, "body"), (3.30, 0.38, "body"),
            (3.30, 0.38, "tail"), (3.80, 0.27, "tail"), (4.20, 0.12, "tail"), (4.20, 0.00, "tail"),
        ],
        "fins": [[(3.45, 0.30), (3.85, 0.62), (4.15, 0.62), (4.10, 0.12)]],
        "thick": 0.016,
        "materials": {
            "head": ([0.62, 0.075, 0.030], 0.0, 0.42, 0.0),
            "body": ([0.36, 0.38, 0.38], 0.5, 0.36, 0.0),
            "tail": STEEL,
            "fin": STEEL,
        },
    },
    # A drum with rims, thrown end over end no more than any shot.
    "charge": {
        "body": [
            (0.00, 0.00, "end"), (0.00, 0.52, "end"),
            (0.00, 0.60, "rim"), (0.12, 0.60, "rim"),
            (0.12, 0.54, "drum"), (0.62, 0.54, "drum"),
            (0.62, 0.60, "rim2"), (0.74, 0.60, "rim2"),
            (0.74, 0.54, "drum2"), (1.24, 0.54, "drum2"),
            (1.24, 0.60, "rim3"), (1.36, 0.60, "rim3"),
            (1.36, 0.52, "end2"), (1.36, 0.00, "end2"),
        ],
        "fins": [],
        "thick": 0.016,
        "materials": {
            "end": STEEL,
            "rim": STEEL,
            "drum": ([0.13, 0.16, 0.11], 0.2, 0.55, 0.0),
            "rim2": STEEL,
            "drum2": ([0.50, 0.30, 0.03], 0.1, 0.5, 0.0),
            "rim3": STEEL,
            "end2": STEEL,
        },
    },
}

def sub(a, b): return tuple(x - y for x, y in zip(a, b))
def cross(a, b): return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
def dot(a, b): return sum(x * y for x, y in zip(a, b))
def unit(a):
    n = math.sqrt(dot(a, a))
    return tuple(x / n for x in a)

def make(name, shot):
    """The shot's .glb."""
    meshes = {m: ([], [], []) for m in shot["materials"]}  # positions, normals, indices

    def vertex(m, p, n):
        positions, normals, _ = meshes[m]
        positions.append(p)
        normals.append(n)
        return len(positions) - 1

    def triangle(m, a, b, c):
        """Counter-clockwise seen from where its normals point."""
        positions, normals, indices = meshes[m]
        pa, pb, pc = (positions[k] for k in (a, b, c))
        face = cross(sub(pb, pa), sub(pc, pa))
        if dot(face, face) < 1e-14:
            return
        out = tuple(sum(normals[k][i] for k in (a, b, c)) for i in range(3))
        indices += [a, b, c] if dot(face, out) > 0 else [a, c, b]

    def slope(a, b):
        """The outward normal of the band from a to b: (out, forward)."""
        along, out = b[0] - a[0], b[1] - a[1]
        n = math.hypot(along, out)
        return along / n, out / n

    bands = [(a, b) for a, b in zip(shot["body"], shot["body"][1:]) if a[2] == b[2] and a[:2] != b[:2]]
    bands += [(a, b) for a, b in zip(shot["body"], shot["body"][1:]) if a[2] != b[2] and a[1] != b[1]]  # the steps between them
    for k, (a, b) in enumerate(bands):
        m = b[2]
        here = slope(a, b)
        ends = []
        for at in (a, b):
            # Smooth with the next band of the same material where they bend a little.
            n = here
            for c, d in bands:
                if c[2] == d[2] == a[2] == b[2] and (c, d) != (a, b) and at in (c, d):
                    other = slope(c, d)
                    if other[0] * here[0] + other[1] * here[1] > 0.8:
                        n = (here[0] + other[0], here[1] + other[1])
            s = math.hypot(*n)
            n = (n[0] / s, n[1] / s)
            ring = []
            for i in range(SIDES + 1):
                t = 2.0 * math.pi * i / SIDES
                x, y = math.cos(t), math.sin(t)
                ring.append(vertex(m, (at[1] * x, at[1] * y, -at[0]), (n[0] * x, n[0] * y, n[1])))
            ends.append(ring)
        for i in range(SIDES):
            p, q, r, s = ends[0][i], ends[0][i + 1], ends[1][i], ends[1][i + 1]
            triangle(m, p, q, r)
            triangle(m, q, s, r)

    for fin in shot["fins"]:
        for k in range(4):
            t = math.pi * (0.25 + 0.5 * k)
            out, side = (math.cos(t), math.sin(t), 0.0), (-math.sin(t), math.cos(t), 0.0)
            def at(p, s): return tuple(out[i] * p[1] + side[i] * s * shot["thick"] - (p[0] if i == 2 else 0.0) for i in range(3))
            for s in (1.0, -1.0):
                a, b, c, d = (vertex("fin", at(p, s), tuple(s * x for x in side)) for p in fin)
                triangle("fin", a, b, c)
                triangle("fin", a, c, d)
            middle = tuple(sum(p[i] for p in fin) / 4 for i in range(2))
            for p, q in zip(fin, fin[1:] + fin[:1]):
                n = unit(cross(sub(at(q, 0), at(p, 0)), side))
                if dot(n, sub(at(p, 0), at(middle, 0))) < 0:
                    n = tuple(-x for x in n)
                a, b, c, d = vertex("fin", at(p, 1), n), vertex("fin", at(q, 1), n), vertex("fin", at(q, -1), n), vertex("fin", at(p, -1), n)
                triangle("fin", a, b, c)
                triangle("fin", a, c, d)

    blob, views, accessors, primitives, materials = b"", [], [], [], []
    def add(data, target, accessor):
        nonlocal blob
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data), "target": target})
        blob += data + b"\0" * (-len(data) % 4)
        accessors.append({"bufferView": len(views) - 1, **accessor})
        return len(accessors) - 1

    for m, (color, metallic, roughness, glow) in shot["materials"].items():
        positions, normals, indices = meshes[m]
        material = {"name": m, "pbrMetallicRoughness": {
            "baseColorFactor": [*color, 1.0], "metallicFactor": metallic, "roughnessFactor": roughness}}
        if glow:
            material["emissiveFactor"] = GLOW
            material["extensions"] = {"KHR_materials_emissive_strength": {"emissiveStrength": glow}}
        materials.append(material)
        v3 = {"componentType": 5126, "count": len(positions), "type": "VEC3"}
        lo, hi = ([f(p[i] for p in positions) for i in range(3)] for f in (min, max))
        primitives.append({
            "attributes": {
                "POSITION": add(b"".join(struct.pack("<3f", *p) for p in positions), 34962, {**v3, "min": lo, "max": hi}),
                "NORMAL": add(b"".join(struct.pack("<3f", *n) for n in normals), 34962, v3),
            },
            "indices": add(struct.pack(f"<{len(indices)}H", *indices), 34963,
                           {"componentType": 5123, "count": len(indices), "type": "SCALAR"}),
            "material": len(materials) - 1,
        })

    doc = {
        "asset": {"version": "2.0", "generator": "tools/shot_models.py"},
        "extensionsUsed": ["KHR_materials_emissive_strength"],
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": name}],
        "meshes": [{"name": name, "primitives": primitives}],
        "materials": materials, "buffers": [{"byteLength": len(blob)}], "bufferViews": views, "accessors": accessors,
    }
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    out = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(text) + 8 + len(blob))
    out += struct.pack("<II", len(text), 0x4E4F534A) + text + struct.pack("<II", len(blob), 0x004E4942) + blob
    return out, sum(len(i) for _, _, i in meshes.values()) // 3

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "assets/models/shots"
for name, shot in SHOTS.items():
    out, triangles = make(name, shot)
    (folder / f"{name}.glb").write_bytes(out)
    print(f"wrote {folder / name}.glb ({len(out)} bytes, {triangles} triangles)")
