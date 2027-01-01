#!/usr/bin/env python3
"""Gives the rigged wyvern its clips: `Fly`, `Shoot` and `Death`.

    python3 -I tools/wyvern.py IN.glb OUT.glb

The model comes with a skeleton, posed by hand, and no animation. A clip here
is a list of moments; at each a bone turns by so many degrees about the
model's axes (`pitch`: its nose down, `yaw`: to its left, `roll`: its left wing
up) from how it is bound, its parents' turns under it. The bones that end in
`.L` and `.R` mirror each other. The nodes are set to the first moment of
`Fly`, and two are renamed as the game looks for them: `Head`, its mouth, and
`Body`. The skin of its wings takes its side's colour (docs/models.md).

Needs numpy.
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from metal_map import read_glb, write_glb  # noqa: E402
from team_parts import CLASS_COLOUR, GREY, accessor  # noqa: E402

RENAMED = {"Head.001": "Head", "Spine.003": "Body"}
WINGS = "Green"
RATE = 15


def about(axis, degrees):
    a = math.radians(degrees)
    c, s = math.cos(a), math.sin(a)
    x, y, z = np.eye(3)[axis]
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + s * k + (1 - c) * (k @ k)


def quaternion(m):
    """`m`'s rotation as glTF's x, y, z, w."""
    k = np.array(
        [
            [m[0, 0] - m[1, 1] - m[2, 2], 0, 0, 0],
            [m[0, 1] + m[1, 0], m[1, 1] - m[0, 0] - m[2, 2], 0, 0],
            [m[0, 2] + m[2, 0], m[1, 2] + m[2, 1], m[2, 2] - m[0, 0] - m[1, 1], 0],
            [m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1], m[0, 0] + m[1, 1] + m[2, 2]],
        ]
    )
    values, vectors = np.linalg.eigh(k / 3)
    q = vectors[:, np.argmax(values)]
    return q if q[3] >= 0 else -q


# The flight pose: the neck stretched ahead, the legs laid back, the wings swept.
GLIDE = {
    "Spine.005": (10, 0, 0),
    "Spine.006": (14, 0, 0),
    "Spine.007": (17, 0, 0),
    "Spine.008": (12, 0, 0),
    "Spine.009": (-6, 0, 0),
    "SkullControl": (-44, 0, 0),
    "Jaw.001": (-12, 0, 0),
    "Thigh": (72, 0, 4),
    "Shin": (14, 0, 0),
    "Foot": (48, 0, 0),
    "Arm": (0, 13, 4),
    "Forearm": (0, 6, -4),
}


def pose(*turns):
    out = {}
    for t in turns:
        for bone, v in t.items():
            out[bone] = tuple(np.add(out.get(bone, (0, 0, 0)), v))
    return out


def fly(t):
    """A beat of its wings in the first half, and a glide: 2.4 s, a loop."""
    whole = 2.0 * math.pi * t / 2.4
    # The beat, eased in and out: down, then up past where it glides, and back.
    beat = lambda at: (lambda x: -math.sin(2 * math.pi * x) * math.sin(math.pi * x) if 0 < x < 1 else 0.0)((at % 2.4) / 1.35)
    arm, fore, tip = beat(t), beat(t - 0.09), beat(t - 0.18)
    turns = {
        "Arm": (0, 3 * arm, 30 * arm),
        "Forearm": (0, 0, 20 * fore),
        "Spine.001": (2.5 * beat(t - 0.05), 0, 0),
        "Spine.005": (-2.5 * beat(t - 0.05), 0, 0),
    }
    for finger in range(1, 5):
        turns[f"Finger{finger}.001"] = (0, 0, 13 * tip + 1.2 * math.sin(3 * whole + finger))
        turns[f"Finger{finger}.002"] = (0, 0, 9 * beat(t - 0.24))
    for k in range(1, 8):
        turns[f"Tail.00{k}"] = (2.2 * math.sin(whole - 0.6 * k), 2.8 * math.sin(whole - 0.55 * k + 1), 0)
    return pose(GLIDE, turns)


def shoot(t):
    """Its head thrust ahead with its jaws open: 0.5 s, back where it began."""
    x = math.sin(math.pi * min(t / 0.5, 1.0)) ** 2
    return pose(GLIDE, {"Spine.007": (-5 * x, 0, 0), "Spine.009": (6 * x, 0, 0), "SkullControl": (-9 * x, 0, 0), "Jaw.001": (26 * x, 0, 0)})


def death(t):
    """It crumples: the wings blown up and folded, the neck and the legs limp."""
    x = min(t / 0.9, 1.0)
    x = x * x * (3 - 2 * x)
    flap = math.sin(9 * t) * (1 - 0.6 * x)
    turns = {
        "Arm": (0, 22 * x, (38 + 7 * flap) * x),
        "Forearm": (0, 30 * x, (14 + 9 * flap) * x),
        "Spine.006": (14 * x, 9 * x, 0),
        "Spine.008": (18 * x, 12 * x, 0),
        "SkullControl": (22 * x, 8 * x, 0),
        "Jaw.001": (20 * x, 0, 0),
        "Thigh": (-46 * x, 0, 8 * x),
        "Shin": (30 * x, 0, 0),
    }
    for finger in range(1, 5):
        turns[f"Finger{finger}.001"] = (0, 9 * finger * x, (12 + 6 * flap) * x)
    for k in range(1, 8):
        turns[f"Tail.00{k}"] = (-7 * x, 5 * x * math.sin(4 * t - 0.5 * k), 0)
    return pose(GLIDE, turns)


CLIPS = {"Fly": (2.4, fly), "Shoot": (0.5, shoot), "Death": (1.6, death)}


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    gltf, blob = read_glb(sys.argv[1])
    nodes, skin = gltf["nodes"], gltf["skins"][0]
    if gltf.get("animations"):
        sys.exit("wyvern: it has its clips already: start from the model as published")
    joints = skin["joints"]
    # Where each joint is bound, in the skeleton's space (z up, -y ahead).
    bound = np.linalg.inv(accessor(gltf, blob, skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1).astype(np.float64))
    bound = dict(zip(joints, bound))
    parent = {c: n for n in joints for c in nodes[n].get("children", []) if c in bound}
    place = {n: (np.linalg.inv(bound[parent[n]]) if n in parent else np.eye(4)) @ bound[n] for n in joints}
    unit = lambda m: m / np.linalg.norm(m, axis=0)
    turns_at = {n: unit(bound[n][:3, :3]) for n in joints}
    names = {n: nodes[n]["name"] for n in joints}

    def turned(n, at):
        name = names[n]
        side = {".L": 1, ".R": -1}.get(name[-2:] if name[-2:] in (".L", ".R") else name[-6:-4], 0)
        bare = name.replace(".L", "").replace(".R", "") if side else name
        pitch, yaw, roll = at.get(bare, (0, 0, 0))
        if side:
            yaw, roll = yaw * side, roll * side
        # Ahead is -y: nose down is +x; to its left +z; its left wing up -y.
        r = about(2, yaw) @ about(1, -roll) @ about(0, pitch)
        above = turns_at[parent[n]] if n in parent else np.eye(3)
        return quaternion(above.T @ r @ turns_at[n])

    def add(values, kind, bounds=False):
        nonlocal blob
        data = np.asarray(values, np.float32)
        blob += b"\0" * (-len(blob) % 4)
        gltf["bufferViews"].append({"buffer": 0, "byteOffset": len(blob), "byteLength": data.nbytes})
        blob += data.tobytes()
        a = {"bufferView": len(gltf["bufferViews"]) - 1, "componentType": 5126, "count": len(data), "type": kind}
        if bounds:
            a.update(min=[float(data.min())], max=[float(data.max())])
        gltf["accessors"].append(a)
        return len(gltf["accessors"]) - 1

    known = {b.replace(".L", "").replace(".R", "") for b in names.values()}
    gltf["animations"] = []
    for clip, (seconds, at) in CLIPS.items():
        times = np.arange(round(seconds * RATE) + 1) / RATE
        poses = [at(float(t)) for t in times]
        missing = set().union(*poses) - known
        if missing:
            sys.exit(f"wyvern: no bones {sorted(missing)}")
        when, samplers, channels = add(times, "SCALAR", True), [], []
        for n in joints:
            q = np.array([turned(n, p) for p in poses])
            for k in range(1, len(q)):
                if q[k] @ q[k - 1] < 0:
                    q[k] = -q[k]
            if clip == "Fly":
                nodes[n]["rotation"] = [round(float(c), 7) for c in q[0]]
            # A bone that keeps as the nodes have it needs no track.
            if clip != "Fly" and np.abs(q - nodes[n]["rotation"]).max() < 1e-5 or np.ptp(q, axis=0).max() < 1e-6 and clip == "Fly":
                continue
            samplers.append({"input": when, "output": add(q, "VEC4")})
            channels.append({"sampler": len(samplers) - 1, "target": {"node": n, "path": "rotation"}})
        gltf["animations"].append({"name": clip, "samplers": samplers, "channels": channels})
    for n in joints:
        nodes[n]["translation"] = [float(c) for c in place[n][:3, 3]]
        nodes[n]["scale"] = [round(float(c), 5) for c in np.linalg.norm(place[n][:3, :3], axis=0)]
        nodes[n]["name"] = RENAMED.get(names[n], names[n])
        nodes[n].pop("matrix", None)
    skin_of_wings = next(m for m in gltf["materials"] if m["name"] == WINGS)
    skin_of_wings["name"] = CLASS_COLOUR
    skin_of_wings["pbrMetallicRoughness"]["baseColorFactor"] = [GREY, GREY, GREY, 1.0]
    gltf["buffers"][0]["byteLength"] = len(blob)
    write_glb(sys.argv[2], gltf, blob)


main()
