# Keep a .glb's named animations, renamed, and drop the rest, for
# `ae-tool model convert` (which takes every animation as a clip, by its
# glTF name). The buffer is repacked with only the data still referenced;
# meshes, skins, nodes and materials are left as they are.
#
#   python3 -I tools/glb_clips.py IN.glb OUT.glb NEW=OLD [NEW=OLD ...]
#
# Skirmish's monsters (assets/models/quaternius/monsters/README.md) were
# made with it, e.g.
#
#   python3 -I tools/glb_clips.py Demon.glb demon.glb 'Idle=CharacterArmature|Idle' \
#       'Run=CharacterArmature|Run' 'Shoot=CharacterArmature|Punch' 'Death=CharacterArmature|Death'
import json
import struct
import sys

JSON, BIN = 0x4E4F534A, 0x004E4942


def read_glb(path):
    data = open(path, "rb").read()
    magic, version, _ = struct.unpack_from("<4sII", data)
    if magic != b"glTF" or version != 2:
        sys.exit(f"glb_clips: {path} is not a glTF 2.0 binary")
    chunks, at = {}, 12
    while at < len(data):
        size, kind = struct.unpack_from("<II", data, at)
        chunks[kind] = data[at + 8 : at + 8 + size]
        at += 8 + size
    return json.loads(chunks[JSON]), chunks.get(BIN, b"")


def write_glb(path, gltf, blob):
    text = json.dumps(gltf, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    blob += b"\0" * (-len(blob) % 4)
    total = 12 + 8 + len(text) + (8 + len(blob) if blob else 0)
    out = struct.pack("<4sII", b"glTF", 2, total) + struct.pack("<II", len(text), JSON) + text
    if blob:
        out += struct.pack("<II", len(blob), BIN) + blob
    open(path, "wb").write(out)


def accessors_used(gltf):
    used = set()
    for mesh in gltf.get("meshes", []):
        for p in mesh["primitives"]:
            used.update(p["attributes"].values())
            if "indices" in p:
                used.add(p["indices"])
            for target in p.get("targets", []):
                used.update(target.values())
    for skin in gltf.get("skins", []):
        if "inverseBindMatrices" in skin:
            used.add(skin["inverseBindMatrices"])
    for anim in gltf.get("animations", []):
        for s in anim["samplers"]:
            used.update((s["input"], s["output"]))
    return used


def repack(gltf, blob):
    """Drop unreferenced accessors and buffer views; one buffer, packed."""
    if len(gltf.get("buffers", [])) > 1 or any("uri" in b for b in gltf.get("buffers", [])):
        sys.exit("glb_clips: only a .glb with its one embedded buffer")
    acc_used = sorted(accessors_used(gltf))
    acc_map = {old: new for new, old in enumerate(acc_used)}
    accessors = [gltf["accessors"][i] for i in acc_used]
    views_used = sorted(
        {a["bufferView"] for a in accessors if "bufferView" in a}
        | {img["bufferView"] for img in gltf.get("images", []) if "bufferView" in img}
        | {
            a["sparse"][k]["bufferView"]
            for a in accessors
            if "sparse" in a
            for k in ("indices", "values")
        }
    )
    view_map, views, packed = {}, [], bytearray()
    for old in views_used:
        v = dict(gltf["bufferViews"][old])
        start = v.get("byteOffset", 0)
        packed += b"\0" * (-len(packed) % 16)
        v["byteOffset"] = len(packed)
        packed += blob[start : start + v["byteLength"]]
        view_map[old] = len(views)
        views.append(v)
    for a in accessors:
        if "bufferView" in a:
            a["bufferView"] = view_map[a["bufferView"]]
        for k in ("indices", "values"):
            if "sparse" in a:
                a["sparse"][k]["bufferView"] = view_map[a["sparse"][k]["bufferView"]]
    for img in gltf.get("images", []):
        if "bufferView" in img:
            img["bufferView"] = view_map[img["bufferView"]]
    for mesh in gltf.get("meshes", []):
        for p in mesh["primitives"]:
            p["attributes"] = {k: acc_map[v] for k, v in p["attributes"].items()}
            if "indices" in p:
                p["indices"] = acc_map[p["indices"]]
            if "targets" in p:
                p["targets"] = [{k: acc_map[v] for k, v in t.items()} for t in p["targets"]]
    for skin in gltf.get("skins", []):
        if "inverseBindMatrices" in skin:
            skin["inverseBindMatrices"] = acc_map[skin["inverseBindMatrices"]]
    for anim in gltf.get("animations", []):
        for s in anim["samplers"]:
            s["input"], s["output"] = acc_map[s["input"]], acc_map[s["output"]]
    gltf["accessors"], gltf["bufferViews"] = accessors, views
    gltf["buffers"] = [{"byteLength": len(packed)}]
    return bytes(packed)


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__ or "usage: glb_clips.py IN.glb OUT.glb NEW=OLD [NEW=OLD ...]")
    src, out, pairs = sys.argv[1], sys.argv[2], sys.argv[3:]
    gltf, blob = read_glb(src)
    by_name = {a.get("name"): a for a in gltf.get("animations", [])}
    kept = []
    for pair in pairs:
        new, sep, old = pair.partition("=")
        if not sep or not new:
            sys.exit(f"glb_clips: `{pair}` is not NEW=OLD")
        if old not in by_name:
            sys.exit(f"glb_clips: no animation `{old}` (has {sorted(by_name)})")
        anim = dict(by_name[old])
        anim["name"] = new
        kept.append(anim)
    gltf["animations"] = kept
    write_glb(out, gltf, repack(gltf, blob))
    print(f"glb_clips: {out}: {', '.join(a['name'] for a in kept)}")


if __name__ == "__main__":
    main()
