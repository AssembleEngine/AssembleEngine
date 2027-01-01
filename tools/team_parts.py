#!/usr/bin/env python3
"""Gives a rigged .glb without textures a team-coloured part: the faces of its
skin that chosen bones move.

    python3 -I tools/team_parts.py IN.glb OUT.glb MATERIAL BONE...

The faces of MATERIAL whose weights lie most on the BONEs (a name without
`.L` or `.R` is both sides') take a material of their own, `ae.class_colour`: a copy of MATERIAL
in a light grey, which the renderer multiplies by the unit's side's colour
(docs/models.md). The vertices stay as they are. Without BONEs it prints each
bone's share of the model's surface in MATERIAL and writes nothing.

Needs numpy.
"""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from metal_map import read_glb, write_glb  # noqa: E402

CLASS_COLOUR = "ae.class_colour"
# The part's base colour, linear: George's paint has the same (team_mask.py).
GREY = 0.62
TYPES = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def accessor(gltf, blob, index):
    a = gltf["accessors"][index]
    view = gltf["bufferViews"][a["bufferView"]]
    kind, width = TYPES[a["componentType"]], WIDTHS[a["type"]]
    size = np.dtype(kind).itemsize
    start = view.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride = view.get("byteStride", 0) or width * size
    values = np.ndarray((a["count"], width), kind, blob, start, (stride, size)).copy()
    return values / np.iinfo(kind).max if a.get("normalized") else values


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    source, target, name, bones = sys.argv[1], sys.argv[2], sys.argv[3], set(sys.argv[4:])
    gltf, blob = read_glb(source)
    names = [m.get("name") for m in gltf["materials"]]
    if CLASS_COLOUR in names:
        sys.exit("team_parts: the model has its part already: start from the one without")
    if name not in names:
        sys.exit(f"team_parts: no material {name}: {', '.join(map(str, names))}")
    skin_of = {n["mesh"]: n["skin"] for n in gltf["nodes"] if "mesh" in n and "skin" in n}
    shares, whole, taken, found = {}, 0.0, 0.0, set()
    for m, mesh in enumerate(gltf["meshes"]):
        if m not in skin_of:
            continue  # On a joint of its own (a dragon's eyes): never part of it.
        joints = [gltf["nodes"][j]["name"] for j in gltf["skins"][skin_of[m]]["joints"]]
        plain = [j.removesuffix(".L").removesuffix(".R") for j in joints]
        ours = np.array([j in bones or p in bones for j, p in zip(joints, plain)])
        found |= {b for j, p in zip(joints, plain) for b in (j, p) if b in bones}
        for prim in list(mesh["primitives"]):
            at = prim["attributes"]
            faces = accessor(gltf, blob, prim["indices"])[:, 0].astype(np.uint32).reshape(-1, 3)
            p = accessor(gltf, blob, at["POSITION"])[faces]
            area = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
            whole += area.sum()
            if names[prim["material"]] != name:
                continue
            joint, weight = (accessor(gltf, blob, at[k])[faces] for k in ("JOINTS_0", "WEIGHTS_0"))
            most = np.zeros((len(faces), len(joints)))
            for corner in range(3):
                for k in range(4):
                    np.add.at(most, (np.arange(len(faces)), joint[:, corner, k]), weight[:, corner, k])
            for j, a in zip(most.argmax(1), area):
                shares[plain[j]] = shares.get(plain[j], 0.0) + a
            in_part = most[:, ours].sum(1) > 0.5 * most.sum(1)
            if not in_part.any():
                continue
            taken += area[in_part].sum()
            for chosen, material in ((faces[~in_part], prim["material"]), (faces[in_part], len(names))):
                if len(chosen) == 0:
                    continue
                blob += b"\0" * (-len(blob) % 4)
                data = chosen.astype("<u4").tobytes()
                gltf["bufferViews"].append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)})
                blob += data
                view = len(gltf["bufferViews"]) - 1
                gltf["accessors"].append(
                    {"bufferView": view, "componentType": 5125, "count": chosen.size, "type": "SCALAR"}
                )
                mesh["primitives"].append(dict(prim, indices=len(gltf["accessors"]) - 1, material=material))
            mesh["primitives"].remove(prim)
    if not bones:
        for bone, a in sorted(shares.items(), key=lambda s: -s[1]):
            print(f"{bone:12} {100 * a / whole:5.1f}%")
        return
    if bones - found:
        sys.exit(f"team_parts: no bone {', '.join(sorted(bones - found))}")
    if taken == 0.0:
        sys.exit(f"team_parts: those bones move none of {name}")
    part = dict(gltf["materials"][names.index(name)], name=CLASS_COLOUR)
    part["pbrMetallicRoughness"] = dict(part["pbrMetallicRoughness"], baseColorFactor=[GREY, GREY, GREY, 1.0])
    gltf["materials"].append(part)
    gltf["buffers"][0]["byteLength"] = len(blob)
    write_glb(target, gltf, blob)
    print(f"team_parts: {target}: {100 * taken / whole:.1f}% of the surface")


if __name__ == "__main__":
    main()
