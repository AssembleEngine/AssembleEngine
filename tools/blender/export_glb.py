# Export a rigged, animated .blend as a glb that `ae-tool model convert`
# takes, keeping only the named actions.
#
#   blender -b MODEL.blend --python tools/blender/export_glb.py -- OUT.glb [ACTION ...]
#
# No actions named: every action is kept. A material whose surface is not a
# Principled BSDF (Blender's glTF exporter reads only that one; a Diffuse
# BSDF exports untextured) gets one, its base colour from the material's
# first image texture. Skirmish's mechs (games/skirmish/content/models,
# mechs.LICENSE.md) were exported with it:
#
#   blender -b Stan.blend --python tools/blender/export_glb.py -- stan.glb Idle Run Shoot Death
import sys

import bpy

args = sys.argv[sys.argv.index("--") + 1 :]
out, keep = args[0], set(args[1:])

for m in bpy.data.materials:
    t = m.node_tree
    if t is None or any(n.type == "BSDF_PRINCIPLED" for n in t.nodes):
        continue
    output = next((n for n in t.nodes if n.type == "OUTPUT_MATERIAL"), None)
    if output is None:
        continue
    image = next((n for n in t.nodes if n.type == "TEX_IMAGE"), None)
    p = t.nodes.new("ShaderNodeBsdfPrincipled")
    p.inputs["Roughness"].default_value = 0.8
    if image is not None:
        t.links.new(image.outputs["Color"], p.inputs["Base Color"])
    t.links.new(p.outputs["BSDF"], output.inputs["Surface"])
    print(f"export_glb: {m.name}: Principled BSDF in place of the surface")

if keep:
    missing = keep - {a.name for a in bpy.data.actions}
    if missing:
        sys.exit(f"export_glb: no action {sorted(missing)}")
    for a in list(bpy.data.actions):
        if a.name not in keep:
            bpy.data.actions.remove(a)

bpy.ops.export_scene.gltf(
    filepath=out,
    export_format="GLB",
    export_animations=True,
    export_animation_mode="ACTIONS",
)
