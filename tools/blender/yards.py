# Skirmish's two shipyards, made here from boxes and tubes, as the glbs that
# `ae-tool model convert` takes (assets/models/naval/README.md):
#
#   blender -b --factory-startup --python tools/blender/yards.py -- shipyard|wharf OUT.glb
#
# In metres, 40 across, the origin on the waterline; what is under it is the
# pontoons'. The parts in the side's colour have the material
# `ae.class_colour` (docs/models.md).
import math
import random
import sys

import bpy
from mathutils import Matrix, Vector

kind, out = sys.argv[sys.argv.index("--") + 1 :][:2]
bpy.ops.wm.read_factory_settings(use_empty=True)
random.seed(7)


def material(label, colour, metal=0.0, rough=0.6, emit=None, strength=1.0):
    m = bpy.data.materials.new(label)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*colour, 1.0)
    b.inputs["Metallic"].default_value = metal
    b.inputs["Roughness"].default_value = rough
    if emit:
        b.inputs["Emission Color"].default_value = (*emit, 1.0)
        b.inputs["Emission Strength"].default_value = strength
    return m


def light(m, total, area):
    """The emission with which lamps of `area` m2 (seen from the front) send
    out `total` together, in strength x m2: larger lamps are dimmer. A lamp
    about a pixel in size blinks as the camera moves, so they are large."""
    m.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = total / area


def put(o, m, turn=(0, 0, 0)):
    o.rotation_euler = [math.radians(d) for d in turn]
    o.data.materials.append(m)
    return o


def box(at, size, m, turn=(0, 0, 0), bevel=0.12):
    bpy.ops.mesh.primitive_cube_add(size=1, location=at)
    o = put(bpy.context.object, m, turn)
    o.scale = size
    if bevel:
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        b = o.modifiers.new("Bevel", "BEVEL")
        b.width, b.segments = min(bevel, 0.3 * min(size)), 1
    return o


def tube(a, b, r, m, r2=None, sides=10):
    a, b = Vector(a), Vector(b)
    bpy.ops.mesh.primitive_cone_add(vertices=sides, radius1=r, radius2=r if r2 is None else r2, depth=(b - a).length, location=(a + b) / 2)
    o = bpy.context.object
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = (b - a).to_track_quat("Z", "Y")
    o.data.materials.append(m)
    return o


def shipyard():
    """A floating dock, open at both ends: two walls on a deck, a crane that
    runs along them."""
    team = material("ae.class_colour", (0.62, 0.62, 0.62), 0.2, 0.45)
    hull = material("hull", (0.10, 0.12, 0.13), 0.5, 0.5)
    red = material("bottom", (0.18, 0.035, 0.025), 0.1, 0.7)
    deck = material("deck", (0.17, 0.175, 0.17), 0.2, 0.75)
    steel = material("steel", (0.30, 0.32, 0.33), 0.6, 0.45)
    trim = material("trim", (0.55, 0.30, 0.02), 0.1, 0.5)
    # (Of a strong colour, over dark glass: pale ones look like white paint by day.)
    lamp = material("lamps", (0.5, 0.21, 0.04), 0.0, 0.4, (1.0, 0.42, 0.08), 10.5)
    for s in (-1, 1):
        box((s * 14.5, 0, -1.2), (7.5, 38, 2.6), red)
        box((s * 14.5, 0, 0.9), (7.5, 38, 2.0), hull)
        box((s * 14.5, 0, 5.4), (5.2, 34, 7.2), hull)
        # Panels of the side's colour, outside and in.
        for y in (-11.4, -3.8, 3.8, 11.4):
            box((s * 17.15, y, 5.6), (0.35, 6.2, 4.6), team, bevel=0.1)
            box((s * 11.85, y, 6.4), (0.35, 6.2, 3.0), team, bevel=0.1)
        box((s * 14.5, 0, 9.15), (5.8, 34.6, 0.5), deck)
        for x in (12.4, 16.6):  # the crane's rails
            box((s * x, 0, 9.55), (0.35, 34, 0.35), steel, bevel=0)
        for y in range(-16, 17, 8):  # rail posts
            tube((s * 17.2, y, 9.3), (s * 17.2, y, 10.5), 0.09, steel, sides=6)
        for y in (-18.2, 18.2):  # fenders
            for x in (11.6, 14.5, 17.4):
                tube((s * x, y, -0.4), (s * x, y, 2.2), 0.5, trim, sides=8)
    decklights = [(1, -14), (1, -7), (1, 0), (1, 14), (-1, -5), (-1, 0), (-1, 14)]  # clear of the crane's feet and the bridge
    for s, y in decklights:
        box((s * 14.5, y, 9.5), (1.8, 1.8, 0.3), lamp, bevel=0)
    box((0, 0, -1.6), (22, 36, 1.4), deck)  # under the water: what a hull stands on
    # The crane.
    y = 6.0
    for s in (-1, 1):
        for dy in (-3.0, 3.0):
            tube((s * 14.5, y + dy, 9.7), (s * 13.2, y + dy * 0.45, 20.0), 0.55, trim, 0.4, 8)
            box((s * 14.5, y + dy, 9.9), (5.0, 1.4, 0.8), steel)
        tube((s * 14.1, y - 2.2, 13.0), (s * 14.1, y + 2.2, 13.0), 0.3, trim, sides=6)
    for dy in (-1.3, 1.3):
        box((0, y + dy, 20.4), (32, 0.9, 1.5), trim)
    for x in range(-14, 15, 4):
        box((x, y, 20.4), (0.4, 2.2, 0.6), steel, bevel=0)
    box((3.5, y, 21.9), (4.6, 3.8, 1.8), team)
    box((3.5, y - 1.9, 21.9), (3.6, 0.3, 1.4), lamp, bevel=0)
    for dx in (-0.8, 0.8):
        tube((3.5 + dx, y, 21.0), (3.5 + dx, y, 10.4), 0.09, steel, sides=5)
    box((3.5, y, 9.9), (2.6, 1.2, 1.2), steel)
    # The bridge on one wall, its mast.
    box((-14.5, -11.5, 11.6), (4.6, 6.5, 4.4), steel)
    box((-14.5, -11.5, 14.2), (5.4, 7.4, 0.7), team)
    box((-14.5, -11.5, 12.3), (4.75, 5.6, 1.8), lamp, bevel=0)
    tube((-14.5, -9.6, 14.4), (-14.5, -9.6, 21.5), 0.2, steel, 0.08, 6)
    tube((-16.0, -9.6, 18.6), (-13.0, -9.6, 18.6), 0.1, steel, sides=5)


def wharf():
    """Timber decks round a pool, on tarred piles, with a beast's ribs for a
    slipway and a painted sail over the huts."""
    team = material("ae.class_colour", (0.62, 0.62, 0.62), 0.0, 0.8)
    wood = material("wood", (0.21, 0.115, 0.05), 0.0, 0.85)
    dark = material("dark wood", (0.085, 0.045, 0.022), 0.0, 0.9)
    bone = material("bone", (0.62, 0.55, 0.42), 0.0, 0.6)
    iron = material("iron", (0.07, 0.065, 0.06), 0.8, 0.5)
    fire = material("fire", (1.0, 0.45, 0.12), 0.0, 0.5, (1.0, 0.34, 0.06))
    for s in (-1, 1):
        for k in range(12):  # planks across
            y = -17.6 + 3.2 * k
            box((s * (14.4 + random.uniform(-0.3, 0.3)), y, 1.7 + random.uniform(-0.06, 0.06)), (9.0, 2.9, 0.55), wood, (0, 0, random.uniform(-1.6, 1.6)), 0.08)
        for x in (10.9, 18.0):
            box((s * x, 0, 1.0), (0.9, 37, 0.9), dark)
            for y in (-17, -8.5, 0, 8.5, 17):
                tube((s * x, y, -5.0), (s * x, y, 3.2 + random.uniform(-0.3, 0.5)), 0.6, dark, 0.5, 8)
    for k in range(5):  # the deck at the back
        box((-7.4 + 3.7 * k, 16.4, 1.7), (3.4, 6.6, 0.55), wood, (0, 0, random.uniform(-1.6, 1.6)), 0.08)
    # Ribs over the pool.
    for k, y in enumerate((-12.0, -5.0, 2.0, 9.0)):
        r = 10.6 - 0.5 * abs(k - 1)
        for s in (-1, 1):
            last = None
            for i in range(8):
                a = math.radians(8 + i * 11.0)
                p = (s * r * math.cos(a) * 1.08, y - 1.6 * math.sin(a), 1.6 + 1.45 * r * math.sin(a))
                if last:
                    tube(last, p, 0.85 - 0.085 * i, bone, 0.85 - 0.085 * (i + 1), 8)
                last = p
    # Huts under sails of the side's colour.
    for s, y in ((-1, 7.5), (1, -5.5)):
        box((s * 14.6, y, 4.2), (6.2, 8.4, 4.6), dark)
        for q in (-1, 1):
            box((s * 14.6 + q * 2.3, y, 8.0), (6.0, 10.4, 0.35), team, (0, q * 38, 0), 0.05)
        tube((s * 14.6, y - 5.2, 1.9), (s * 14.6, y - 5.2, 12.8), 0.32, dark, 0.2, 7)
        box((s * 14.6, y - 5.3, 11.0), (4.4, 0.18, 3.0), team, (0, 0, 0), 0)
        box((s * 14.6 - s * 3.15, y, 3.9), (0.3, 3.4, 3.6), fire, bevel=0)
    for x, y in ((-15.6, -14.5), (15.8, 14.6), (-11.8, 16.8), (11.8, -16.6)):  # braziers
        tube((x, y, 1.9), (x, y, 5.0), 0.22, iron, sides=6)
        tube((x, y, 4.7), (x, y, 5.9), 0.7, iron, 1.75, 8)
        tube((x, y, 5.7), (x, y, 8.1), 1.5, fire, 0.15, 7)
    for x, y in ((-17.0, -6.0), (-15.6, -7.2), (-16.8, -8.4), (17.0, 5.0), (15.8, 6.4), (16.9, 7.6)):  # barrels
        tube((x, y, 1.9), (x, y, 3.8), 0.75, wood, 0.75, 9)
        tube((x, y, 2.5), (x, y, 3.2), 0.82, iron, 0.82, 9)
    light(fire, 78.0, 2 * 3.4 * 3.6 + 4 * (1.5 + 0.15) * 2.4)


{"shipyard": shipyard, "wharf": wharf}[kind]()
for o in list(bpy.context.scene.objects):
    bpy.context.view_layer.objects.active = o
    for m in list(o.modifiers):
        bpy.ops.object.modifier_apply(modifier=m.name)
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.join()
o = bpy.context.object
o.data.transform(o.matrix_world)
o.matrix_world = Matrix.Identity(4)
o.name = kind
bpy.ops.object.shade_smooth_by_angle(angle=math.radians(32))
bpy.ops.export_scene.gltf(filepath=out, export_format="GLB", export_yup=True, export_animations=False)
