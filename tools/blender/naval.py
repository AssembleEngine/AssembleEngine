# Skirmish's ships, submarines and crawlers from their originals, as the glbs
# that `ae-tool model convert` takes (assets/models/naval/README.md has the
# sources and the commands).
#
#   blender -b --factory-startup --python tools/blender/naval.py -- NAME IN.glb OUT.glb
#
# NAME: battleship, submarine, crawler, galleon, shark or crab.
#
# Every model comes out with its bow to -Y (glTF's +Z), its origin on the
# waterline (what floats), on its middle (what dives) or on the ground (what
# walks), and with the bones the game's scripts look for (`names`,
# games/skirmish/src/lib.rs): a gun platform's `Turret` turns about up,
# `Barrel` on it lifts and `Muzzle` is at the barrel's end (`Turret2`,
# `Barrel2`, ... follow it); what aims with its whole body has a `Core` and a
# `Muzzle`, or a `Port` and a `Starboard` its broadsides leave from. A `Rack`
# is where the weapons after the first leave from. All have the clips `Idle`, `Run`, `Shoot` and `Death`.
# The parts in the side's colour have the material `ae.class_colour`
# (docs/models.md).
import math
import sys

import bpy
from mathutils import Euler, Matrix, Quaternion, Vector

name, src, out = sys.argv[sys.argv.index("--") + 1 :][:3]
FPS = 30
TEAM = "ae.class_colour"


# ---- the original -----------------------------------------------------------

def load(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.render.fps = FPS
    bpy.ops.import_scene.gltf(filepath=path)
    for o in list(bpy.context.scene.objects):
        if o.name.startswith("Icosphere"):  # the importer's bone shape
            bpy.data.objects.remove(o)
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    for o in meshes:  # vertex colours would tint the new paint
        while o.data.color_attributes:
            o.data.color_attributes.remove(o.data.color_attributes[0])
    return meshes


def joined(meshes):
    """The meshes as one, in the world's place, with no parent."""
    for o in meshes:
        world = o.matrix_world.copy()
        o.parent = None
        o.data = o.data.copy()
        o.data.transform(world)
        o.matrix_world = Matrix.Identity(4)
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    o = bpy.context.view_layer.objects.active
    for other in list(bpy.context.scene.objects):
        if other != o:
            bpy.data.objects.remove(other)
    return o


def islands(me):
    """Each vertex's island (vertices at one place are one)."""
    parent = list(range(len(me.vertices)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    at = {}
    for v in me.vertices:
        k = tuple(round(c, 4) for c in v.co)
        if k in at:
            parent[find(v.index)] = find(at[k])
        else:
            at[k] = v.index
    for e in me.edges:
        parent[find(e.vertices[0])] = find(e.vertices[1])
    return [find(v.index) for v in me.vertices]


class Box:
    def __init__(self, points):
        self.lo = [min(p[k] for p in points) for k in range(3)]
        self.hi = [max(p[k] for p in points) for k in range(3)]
        self.mid = [(a + b) / 2 for a, b in zip(self.lo, self.hi)]
        self.size = [b - a for a, b in zip(self.lo, self.hi)]


def boxes(me):
    ids, points = islands(me), {}
    for v in me.vertices:
        points.setdefault(ids[v.index], []).append(v.co)
    return ids, {i: Box(p) for i, p in points.items()}


# ---- materials ----------------------------------------------------------------

def material(label, colour, metal=0.0, rough=0.6, emit=None):
    """`colour`: linear."""
    m = bpy.data.materials.new(label)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*colour, 1.0)
    b.inputs["Metallic"].default_value = metal
    b.inputs["Roughness"].default_value = rough
    if emit:
        b.inputs["Emission Color"].default_value = (*emit, 1.0)
        b.inputs["Emission Strength"].default_value = 1.0
    return m


def team(metal=0.2, rough=0.45):
    return material(TEAM, (0.62, 0.62, 0.62), metal, rough)


def repaint(o, mats, pick):
    """`pick(polygon, its old material's name)` gives each face its index in
    `mats` (materials, or names of the original's)."""
    me = o.data
    old = [m.name if m else "" for m in me.materials]
    kept = {m.name: m for m in me.materials if m}
    chosen = [pick(p, old[p.material_index] if old else "") for p in me.polygons]
    me.materials.clear()
    for m in mats:
        me.materials.append(kept[m] if isinstance(m, str) else m)
    for p, k in zip(me.polygons, chosen):
        p.material_index = k


def flat(o, degrees=30):
    me = o.data
    for p in me.polygons:
        p.use_smooth = True
    me.set_sharp_from_angle(angle=math.radians(degrees))


# ---- rigs -----------------------------------------------------------------------

def rig(o, bones, weight):
    """An armature of `bones` ({name: (parent, head)}), all along +Y as the
    world stands; `weight(vertex)` names the bone each vertex hangs on."""
    a = bpy.data.objects.new("Rig", bpy.data.armatures.new("Rig"))
    bpy.context.scene.collection.objects.link(a)
    bpy.context.view_layer.objects.active = a
    bpy.ops.object.mode_set(mode="EDIT")
    for n, (parent, head) in bones.items():
        b = a.data.edit_bones.new(n)
        b.head, b.tail = Vector(head), Vector(head) + Vector((0, 0.3, 0))
        if parent:
            b.parent = a.data.edit_bones[parent]
    bpy.ops.object.mode_set(mode="OBJECT")
    groups = {n: o.vertex_groups.new(name=n) for n in bones}
    for v in o.data.vertices:
        groups[weight(v)].add([v.index], 1.0, "REPLACE")
    o.parent = a
    o.modifiers.new("Rig", "ARMATURE").object = a
    return a


def clip(a, label, keys):
    """`keys`: {bone: [(seconds, (degrees about x, y, z), (x, y, z))]}, in the
    world's axes (every bone here rests along them)."""
    act = bpy.data.actions.new(label)
    a.animation_data_create()
    a.animation_data.action = act
    for b in a.pose.bones:
        b.rotation_mode = "QUATERNION"
        b.rotation_quaternion, b.location = Quaternion(), Vector()
    for n, ks in keys.items():
        b = a.pose.bones[n]
        for t, turn, move in ks:
            b.rotation_quaternion = Euler([math.radians(d) for d in turn]).to_quaternion()
            b.location = move
            b.keyframe_insert("rotation_quaternion", frame=t * FPS)
            b.keyframe_insert("location", frame=t * FPS)
    keep(a, act)


def keep(a, act, cut=0):
    """The action, less its last `cut` frames, on a track of its own: the
    exporter writes each as a clip."""
    a.animation_data.action = None
    t = a.animation_data.nla_tracks.new()
    t.name = act.name
    s = t.strips.new(act.name, int(act.frame_range[0]), act)
    s.name = act.name
    s.action_frame_end -= cut


O = (0, 0, 0)


def ship_clips(a, size, turrets=(), recoil=0.0, aft=()):
    """A hull that rocks, and one that dies: it lists and is down by the stern,
    still afloat. Its wreck floods and sinks from there (`sink_wrecks`)."""
    back = {t: [(0, (0, 0, 180), O), (2, (0, 0, 180), O)] for t in aft}
    rock = {"Hull": [(0, (0, 0, 0), O), (1, (0.5, 1.2, 0), O), (2, (0, 0, 0), O), (3, (-0.5, -1.2, 0), O), (4, (0, 0, 0), O)]}
    clip(a, "Idle", rock | back)
    clip(a, "Run", {"Hull": [(0, (-1.5, 0, 0), O), (1, (-2.2, 0.8, 0), O), (2, (-1.5, 0, 0), O), (3, (-0.9, -0.8, 0), O), (4, (-1.5, 0, 0), O)]} | back)
    kick = {b: [(0, O, O), (0.06, O, (0, recoil, 0)), (0.5, O, O)] for b in turrets}
    clip(a, "Shoot", kick or {"Hull": [(0, O, O), (0.1, (1.5, 0, 0), O), (0.6, O, O)]})
    clip(a, "Death", {"Hull": [(0, O, O), (1.2, (4, 14, 0), (0, 0, -0.1 * size)), (3.0, (9, 24, 0), (0, 0, -0.2 * size))]} | back)


# ---- the models ----------------------------------------------------------------

def turn(o, degrees, scale=1.0, origin=(0, 0, 0)):
    o.data.transform(Matrix.Scale(scale, 4) @ Matrix.Rotation(math.radians(degrees), 4, "Z") @ Matrix.Translation([-c for c in origin]))
    o.data.update()


def battleship(meshes):
    o = joined(meshes)
    # 41 long, its bow at +Y; the hull ends just under the water.
    turn(o, 180, 0.09, (0, 6.24, 0.45))
    ids, box = boxes(o.data)
    S = 0.09

    def was(y):
        return -(y - 6.24) * S

    # The three triple turrets: a house of 848 (768) vertices and its barrels.
    houses = [b for b in box.values() if 0.2 < b.size[0] < 0.32 and 0.25 < b.size[1] < 0.36 and b.hi[2] - b.lo[2] < 0.13]
    houses.sort(key=lambda b: b.mid[1])
    assert len(houses) == 3, [(b.lo, b.hi) for b in houses]
    bones, of = {"Hull": (None, O)}, {}
    centres = []
    for k, h in enumerate(houses):
        n = "" if k == 0 else str(k + 1)
        aft = k == 2
        out_ = 1 if aft else -1
        centre = Vector((h.mid[0], h.mid[1], h.lo[2]))
        barrels = [i for i, b in box.items() if 0.02 < b.size[2] < 0.06 and b.size[1] > 0.17 and b.size[0] < 0.16
                   and abs(b.mid[0]) < 0.2 and 0.06 < (b.mid[1] - h.mid[1]) * out_ < 0.36 and abs(b.mid[2] - h.mid[2]) < 0.07]
        assert len(barrels) == 4, (k, len(barrels))
        # As modelled each looks a little aside: straight ahead at rest.
        mid = sum((Vector(box[i].mid) for i in barrels), Vector()) / 4
        aside = math.atan2(mid.x - centre.x, -(mid.y - centre.y))
        for v in o.data.vertices:
            i = ids[v.index]
            if i in barrels or box[i] is h:
                of[i] = ("Barrel" if i in barrels else "Turret") + n
                v.co = Matrix.Rotation(-aside, 3, "Z") @ (v.co - centre) + centre
        r = (mid - centre).length
        z = mid.z
        bones["Turret" + n] = ("Hull", centre)
        bones["Barrel" + n] = ("Turret" + n, (centre.x, centre.y - 0.35 * r, z))
        bones["Muzzle" + n] = ("Barrel" + n, (centre.x, centre.y - 1.5 * r, z))
        centres.append(centre)
    bones["Rack"] = ("Hull", (0, 1.5, 0.22))  # the depth charges', aft
    hull = material("hull", (0.12, 0.14, 0.15), 0.5, 0.5)
    red = material("bottom", (0.18, 0.035, 0.025), 0.1, 0.7)
    deck = material("deck", (0.16, 0.10, 0.055), 0.0, 0.8)
    guns = material("guns", (0.07, 0.075, 0.08), 0.8, 0.38)
    house = material("house", (0.33, 0.35, 0.36), 0.4, 0.5)
    glass = material("lights", (0.02, 0.05, 0.06), 0.2, 0.2)
    verts = o.data.vertices

    def pick(p, old):
        i = ids[p.vertices[0]]
        bone = of.get(i, "Hull")
        if bone.startswith("Barrel"):
            return 4
        if bone.startswith("Turret"):
            return 0
        b = box[i]
        if b.size[1] > 1.4:  # the hull's halves, the decks
            if p.normal.z > 0.9:
                return 3
            return 2 if p.center.z < 0.01 else 1
        if b.size[0] < 0.1:
            return 4
        return 0 if p.normal.z > 0.6 and b.size[1] > 0.3 else 5

    repaint(o, [team(), hull, red, deck, guns, house, glass], pick)
    flat(o)
    a = rig(o, bones, lambda v: of.get(ids[v.index], "Hull"))
    ship_clips(a, 0.5, ["Barrel", "Barrel2", "Barrel3"], 0.05, ["Turret3"])


def submarine(meshes):
    o = joined(meshes)
    # 677 long, its bow at -Y, its axis at the height 0.
    turn(o, 0, 1 / 180, (0, 10, 0))
    ids, box = boxes(o.data)
    hull = material("hull", (0.045, 0.055, 0.065), 0.35, 0.5)
    bottom = material("bottom", (0.16, 0.035, 0.028), 0.1, 0.7)
    dark = material("dark", (0.025, 0.028, 0.03), 0.6, 0.4)
    lamp = material("lamp", (0.1, 0.5, 0.45), 0.0, 0.3, (0.2, 1.6, 1.4))

    def pick(p, old):
        b = box[ids[p.vertices[0]]]
        if max(b.size) < 0.035 and b.mid[2] > 0.6:
            return 4
        if max(b.size) < 1.0:
            return 3
        if p.center.z > 0.36 or p.center.y > 1.45 and p.center.z > 0.25:  # the sail, the fin
            return 0
        # A band along the back.
        if p.normal.z > 0.55 and p.center.y < 1.3:
            return 0
        return 2 if p.normal.z < -0.55 else 1

    repaint(o, [team(0.3, 0.4), hull, bottom, dark, lamp], pick)
    flat(o)
    screw = {i for i, b in box.items() if b.mid[1] > 1.84 and b.size[1] < 0.05}
    a = rig(o, {"Hull": (None, O), "Core": ("Hull", O), "Muzzle": ("Core", (0, -1.95, -0.05)), "Screw": ("Hull", (0, 1.9, 0))},
            lambda v: "Screw" if ids[v.index] in screw else "Hull")
    spin = [(t / 4, (0, 90 * t, 0), O) for t in range(5)]
    clip(a, "Idle", {"Hull": [(0, O, O), (2, (0.6, 0, 0), (0, 0, 0.02)), (4, O, O)]})
    clip(a, "Run", {"Screw": spin})
    clip(a, "Shoot", {"Hull": [(0, O, O), (0.1, O, (0, 0.04, 0)), (0.6, O, O)]})
    clip(a, "Death", {"Hull": [(0, O, O), (1, (-4, 9, 0), (0, 0, -0.05)), (2.5, (-10, 20, 0), (0, 0, -0.15))]})


def crawler(meshes):
    kind = {}
    for m in meshes:
        m.data = m.data.copy()
    names = [m.name.split(".")[0] if not m.name.startswith("Track") else "Track" for m in meshes]
    # A part of its own a mesh: told apart after the join by a colour index.
    for m, n in zip(meshes, names):
        at = m.data.attributes.new("part", "INT", "POINT")
        at.data.foreach_set("value", [["Tank_body", "Track", "Tank_Turret", "Tank_Gun"].index(n) if n in ("Tank_body", "Track", "Tank_Turret", "Tank_Gun") else 0] * len(m.data.vertices))
    o = joined(meshes)
    turn(o, 90, 1 / 4)  # its gun was at -X
    part = [d.value for d in o.data.attributes["part"].data]
    ids, box = boxes(o.data)
    plate = material("plate", (0.13, 0.15, 0.15), 0.5, 0.5)
    track = material("track", (0.03, 0.03, 0.028), 0.5, 0.6)
    gun = material("guns", (0.06, 0.065, 0.07), 0.85, 0.36)
    trim = material("trim", (0.55, 0.22, 0.02), 0.1, 0.5)

    def pick(p, old):
        k = part[p.vertices[0]]
        if k == 1:
            return 2
        if k == 3:
            return 3
        if k == 2:
            return 0
        if p.center.z > 0.62 and p.normal.z > 0.5 and abs(p.center.x) > 0.68:
            return 0
        b = box[ids[p.vertices[0]]]
        return 4 if max(b.size) < 0.6 and b.mid[2] > 0.7 else 1

    repaint(o, [team(), plate, track, gun, trim], pick)
    o.data.attributes.remove(o.data.attributes["part"])
    flat(o)
    house = [v.co for v, k in zip(o.data.vertices, part) if k == 2]
    barrel = Box([v.co for v, k in zip(o.data.vertices, part) if k == 3])
    h = Box(house)
    a = rig(o, {
        "Hull": (None, O),
        "Turret": ("Hull", (h.mid[0], h.mid[1], h.lo[2])),
        "Barrel": ("Turret", (barrel.mid[0], barrel.hi[1], barrel.mid[2])),
        "Muzzle": ("Barrel", (barrel.mid[0], barrel.lo[1], barrel.mid[2])),
    }, lambda v: {2: "Turret", 3: "Barrel"}.get(part[v.index], "Hull"))
    clip(a, "Idle", {"Hull": [(0, O, O), (1, O, (0, 0, 0.004)), (2, O, O)]})
    clip(a, "Run", {"Hull": [(0, O, O), (0.25, (0.7, 0.3, 0), (0, 0, 0.012)), (0.5, O, O), (0.75, (-0.6, -0.3, 0), (0, 0, 0.01)), (1, O, O)]})
    clip(a, "Shoot", {"Barrel": [(0, O, O), (0.05, O, (0, 0.28, 0)), (0.6, O, O)]})
    clip(a, "Death", {"Hull": [(0, O, O), (0.15, (3, -2, 0), (0, 0, 0.12)), (0.4, (0, 4, 0), (0, 0, -0.05)), (1, (-3, 6, 0), (0, 0, -0.06))],
                      "Turret": [(0, O, O), (0.3, (6, 9, 25), (0, 0, 0.22)), (0.8, (10, 16, 42), (0.12, 0, -0.03))]})


def galleon(meshes):
    o = joined(meshes)
    turn(o, 90, 1 / 5, (0.2, 0, -0.55))  # its bow was at -X
    ids, box = boxes(o.data)
    # The sails (thin, wide, tall) and the flags.
    cloth = {i for i, b in box.items() if b.size[0] > 0.55 and b.size[2] > 0.4 and b.size[1] < 0.16 or b.size[0] < 0.22 and b.size[1] < 0.02 and b.mid[2] > 1.4}
    old = o.data.materials[0].name
    repaint(o, [team(0.0, 0.85), old], lambda p, _: 0 if ids[p.vertices[0]] in cloth else 1)
    flat(o)
    a = rig(o, {"Hull": (None, O), "Core": ("Hull", (0, 0, 0.45)), "Muzzle": ("Core", (0, -0.2, 0.62)),
                "Port": ("Core", (0.36, -0.1, 0.42)), "Starboard": ("Core", (-0.36, -0.1, 0.42)),
                "Rack": ("Core", (0, 0.95, 0.75))}, lambda v: "Hull")
    ship_clips(a, 0.6)


def beast(meshes, core, muzzle, clips, parts, turned=0, cut=None):
    """A rigged creature: its own bones and clips, with a `Core` and a
    `Muzzle` on the bone `core[0]`. `cut` has the frames to leave off at the
    end of a clip."""
    (o,) = meshes
    a = o.find_armature()
    a.animation_data_clear()
    for b in a.pose.bones:
        b.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.objects.active = a
    bpy.ops.object.mode_set(mode="EDIT")
    into = a.matrix_world.inverted()
    for n, at in (("Core", core[1]), ("Muzzle", muzzle)):
        b = a.data.edit_bones.new(n)
        b.head = into @ Vector(at)
        b.tail = into @ (Vector(at) + Vector((0, 0.2, 0)))
        b.parent = a.data.edit_bones[core[0]]
    bpy.ops.object.mode_set(mode="OBJECT")
    a.animation_data_create()
    for act in list(bpy.data.actions):
        short = act.name.split("|")[-1].split(".")[0]
        want = [k for k, v in clips.items() if v == short]
        if not want:
            bpy.data.actions.remove(act)
            continue
        for k in want:
            copy = act.copy()
            copy.name = k
            keep(a, copy, (cut or {}).get(k, 0))
        bpy.data.actions.remove(act)
    parts(o)


def shark(meshes):
    def parts(o):
        repaint(o, [team(0.0, 0.4), "GoblinShark_Dark", "GoblinShark_Light", "Eyes"],
                lambda p, old: {"GoblinShark_Main": 0, "GoblinShark_Dark": 1, "GoblinShark_Light": 2, "Eyes": 3}[old])

    # (It dies belly up; the clip's last two frames turn it back to its first pose.)
    beast(meshes, ("Main2", (0, 0, 0.1)), (0, -2.2, 0.2), {"Idle": "Swimming_Normal", "Run": "Swimming_Fast", "Shoot": "Attack", "Death": "Death"}, parts, cut={"Death": 2})


def crab(meshes):
    def parts(o):
        ids, box = boxes(o.data)
        big = max(box, key=lambda i: max(box[i].size))
        # (The mesh is not in metres: by its share of the shell's height, its up.)
        up = o.matrix_world.to_3x3().inverted() @ Vector((0, 0, 1))
        k = max(range(3), key=lambda k: abs(up[k]))

        def height(c):
            t = (c[k] - box[big].lo[k]) / box[big].size[k]
            return t if up[k] > 0 else 1 - t

        # Its shell is the side's; claws, legs and brows are its own.
        repaint(o, [team(0.0, 0.4), "Main", "Black", "Main_Dark", "White"],
                lambda p, old: 0 if old == "Main" and ids[p.vertices[0]] == big and height(p.center) > 0.38 else {"Main": 1, "Black": 2, "Main_Dark": 3, "White": 4}[old])

    beast(meshes, ("Body", (0, 0, 0.8)), (0, -0.7, 0.75), {"Idle": "Idle", "Run": "Walk", "Shoot": "Bite_Front", "Death": "Death"}, parts)


{f.__name__: f for f in (battleship, submarine, crawler, galleon, shark, crab)}[name](load(src))
bpy.ops.export_scene.gltf(filepath=out, export_format="GLB", export_animation_mode="NLA_TRACKS", export_yup=True,
                          export_materials="EXPORT", export_image_format="AUTO", export_optimize_animation_size=True)
