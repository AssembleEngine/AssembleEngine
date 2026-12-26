# Skirmish's two production buildings from their CC0 originals: the robots'
# assembly station and the demons' altar, as the glbs that `ae-tool model
# convert` takes (assets/models/buildings/README.md has the sources).
#
#   blender -b --factory-startup --python tools/blender/buildings.py -- \
#       station|altar IN.blend IN.png OUT.glb [LOOK]
#
# The originals are one mesh with one flat colour map each. The mesh keeps its
# shape and its UVs; it is centred on its footprint, stood on the ground, and
# its edges over 30 degrees are made hard. The textures are painted anew: the
# original's colours say what each texel is (frame, ring, arm, carving, ...),
# and the place on the model under the texel says where seams, stripes and
# runes go. Out come a base colour, a normal map (the seams' relief),
# a metallic-roughness and an emissive map. The base colour's alpha says where
# the building shows its side's colour (docs/models.md): it is grey there.
import math
import os
import sys
import tempfile

import bpy
import numpy as np
from mathutils import Matrix

kind, blend, png, out = sys.argv[sys.argv.index("--") + 1 :][:4]
look = (sys.argv[sys.argv.index("--") + 5 :] or ["a"])[0]
SIZE = 1024
# The base colour (sRGB) under the side's colour: 0.62 linear, as the mechs'
# (tools/team_mask.py).
TEAM = 0.81

# Paints: base colour (sRGB 0..1), metalness, roughness. The arch's (`frame`)
# colour is the side's: only its finish counts.
STATION = {
    # Teal paint and grey plates, as the mechs are painted.
    "a": dict(frame=((0.20, 0.36, 0.34), 0.45, 0.42), ring=((0.30, 0.32, 0.33), 0.6, 0.45), arm=((0.62, 0.65, 0.66), 0.6, 0.35), trim=((0.85, 0.42, 0.10), 0.15, 0.45), glow=(0.15, 1.0, 0.65)),
    # White plates and orange trim.
    "b": dict(frame=((0.74, 0.74, 0.71), 0.2, 0.45), ring=((0.33, 0.35, 0.38), 0.6, 0.45), arm=((0.85, 0.45, 0.12), 0.2, 0.4), trim=((0.85, 0.42, 0.10), 0.15, 0.45), glow=(0.25, 0.75, 1.0)),
    # Gunmetal and amber light.
    "c": dict(frame=((0.24, 0.26, 0.29), 0.75, 0.38), ring=((0.17, 0.18, 0.20), 0.7, 0.45), arm=((0.50, 0.52, 0.54), 0.7, 0.32), trim=((0.90, 0.66, 0.10), 0.1, 0.5), glow=(1.0, 0.55, 0.12)),
}
ALTAR = {
    # Basalt, its runes and candles burning red.
    "a": dict(stone=(0.17, 0.15, 0.16), floor=(0.22, 0.17, 0.17), light=(0.35, 0.24, 0.22), glow=(1.0, 0.13, 0.03)),
    # Blood-red stone, orange fire.
    "b": dict(stone=(0.38, 0.13, 0.10), floor=(0.27, 0.10, 0.09), light=(0.58, 0.28, 0.20), glow=(1.0, 0.38, 0.06)),
    # Bone-pale stone, a red circle.
    "c": dict(stone=(0.55, 0.48, 0.40), floor=(0.40, 0.33, 0.28), light=(0.72, 0.64, 0.52), glow=(1.0, 0.08, 0.05)),
}


def mesh_of(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    with bpy.data.libraries.load(path) as (src, dst):
        dst.objects = src.objects
    (o,) = [o for o in dst.objects if o and o.type == "MESH"]
    bpy.context.scene.collection.objects.link(o)
    bpy.context.view_layer.update()
    m, world = o.data, o.matrix_world.copy()
    o.modifiers.clear()
    o.parent = None
    o.matrix_world = Matrix()
    m.transform(world)
    p = np.array([v.co for v in m.vertices])
    lo, hi = p.min(0), p.max(0)
    m.transform(Matrix.Translation((-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2])))
    m.shade_smooth()
    m.set_sharp_from_angle(angle=math.radians(30))
    m.update()
    return o


def raster(m):
    """Per texel: covered, the place and the normal of the surface there."""
    m.calc_loop_triangles()
    uv = m.uv_layers.active.data
    hit = np.zeros((SIZE, SIZE), bool)
    pos, nor = np.zeros((SIZE, SIZE, 3)), np.zeros((SIZE, SIZE, 3))
    for t in m.loop_triangles:
        q = np.array([uv[i].uv for i in t.loops]) * SIZE - 0.5
        v = np.array([m.vertices[i].co for i in t.vertices])
        x0, y0 = np.maximum(np.floor(q.min(0)).astype(int) - 1, 0)
        x1, y1 = np.minimum(np.ceil(q.max(0)).astype(int) + 2, SIZE)
        (a, b, c) = q
        d = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if abs(d) < 1e-9 or x1 <= x0 or y1 <= y0:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
        w1 = ((gx - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (gy - a[1])) / d
        w2 = ((b[0] - a[0]) * (gy - a[1]) - (gx - a[0]) * (b[1] - a[1])) / d
        w0 = 1 - w1 - w2
        e = -1.0 / max(math.sqrt(abs(d)), 1.0)
        on = (w0 >= e) & (w1 >= e) & (w2 >= e)
        s = (slice(y0, y1), slice(x0, x1))
        hit[s] |= on
        pos[s][on] = (w0[..., None] * v[0] + w1[..., None] * v[1] + w2[..., None] * v[2])[on]
        nor[s][on] = np.array(t.normal)
    return hit, pos, nor


def spread(hit, *maps):
    """Grows the painted texels over the gaps, so mips take no background."""
    hit = hit.copy()
    for _ in range(24):
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            near = np.roll(hit, (dy, dx), (0, 1)) & ~hit
            for m in maps:
                m[near] = np.roll(m, (dy, dx), (0, 1))[near]
            hit |= near
    for m in maps:
        m[~hit] = m[hit].mean(0)


def noise(p, scale, seed):
    """Smooth value noise at the places `p`, 0..1."""
    q = p * scale + seed * 17.3
    i = np.floor(q).astype(np.int64)
    f = q - i
    f = f * f * (3 - 2 * f)
    r = 0.0
    for c in np.ndindex(2, 2, 2):
        k = i + np.array(c)
        h = (k[..., 0] * 374761393 + k[..., 1] * 668265263 + k[..., 2] * 2147483647 + seed * 974711) & 0xFFFFFFFF
        h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
        w = np.prod(np.where(np.array(c) == 1, f, 1 - f), -1)
        r = r + w * ((h ^ (h >> 16)) & 0xFFFF) / 65535.0
    return r


def line(x, every, width):
    """1 on lines `every` apart, `width` wide, 0 off them."""
    d = np.abs((x / every + 0.5) % 1.0 - 0.5) * every
    return np.clip(1.5 - d / (width / 2), 0, 1)


def ring(r, at, width):
    return np.clip(1.5 - np.abs(r - at) / (width / 2), 0, 1)


def mix(a, b, t):
    return a * (1 - t[..., None]) + np.asarray(b) * t[..., None]


def station(rgb, hit, pos, nor):
    c = STATION[look]
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    top, low = rgb.max(-1), rgb.min(-1)
    red, green = (r > g * 1.6) & (r > 0.35), (g > r * 1.5) & (g > 0.3)
    purple = ~red & ~green & (b > r * 1.25) & (top < 0.63)
    arm = ~red & ~green & ~purple & (top >= 0.5)
    base = np.zeros_like(rgb)
    metal, rough = np.zeros(top.shape), np.full(top.shape, 0.6)
    for on, name in ((np.ones_like(red), "ring"), (purple, "frame"), (arm, "arm")):
        base[on], metal[on], rough[on] = c[name]
    base[purple] = TEAM
    # The original's painted shade, kept as a little occlusion.
    for on in (purple, arm, ~(purple | arm | red | green)):
        if (on & hit).any():
            base[on] *= np.clip(top[on] / np.median(top[on & hit]), 0.45, 1.15)[:, None]
    x, y, z = pos[..., 0], pos[..., 1], pos[..., 2]
    frame, floor = purple, ~(purple | arm | red | green)
    rad, ang = np.hypot(x, y), np.arctan2(y, x)
    # The arch lies in one plane: along it, the angle round its foot.
    wide = x if np.ptp(x[purple & hit]) > np.ptp(y[purple & hit]) else y
    deep = y if wide is x else x
    arc = np.arctan2(z - 0.8, wide)
    seams = np.zeros(top.shape)
    seams[frame] = np.maximum(line(arc, math.pi / 12, 0.02), 0.8 * line(deep - deep[purple & hit].mean(), 0.42, 0.028))[frame]
    seams[floor] = np.maximum(line(ang, math.pi / 12, 0.014), 0.9 * line(z, 0.3, 0.03))[floor]
    seams[arm] = line(z, 0.28, 0.03)[arm]
    # Bolts beside the seams of the arch; panels of slightly different shade.
    cell = np.floor(arc / (math.pi / 12)) * 7 + np.floor(deep / 0.42) * 3 + np.floor(ang / (math.pi / 12)) * 5
    base *= (0.90 + 0.2 * ((np.sin(cell * 12.9898) * 43758.5453) % 1.0))[..., None]
    # Trim: bands across the arch, striped warnings on the ring's top edge.
    band = frame & (np.abs(np.abs(arc - math.pi / 2) - math.pi * 0.29) < 0.055)
    flat = nor[..., 2] > 0.6
    # The ring is a polygon: its outer edge by the angle.
    bins = np.linspace(-math.pi, math.pi, 181)
    which = np.clip(np.digitize(ang, bins) - 1, 0, 179)
    reach = np.zeros(180)
    np.maximum.at(reach, which[floor & hit & flat], rad[floor & hit & flat])
    outer = np.interp(ang, (bins[:-1] + bins[1:]) / 2, reach)
    edge = floor & flat & (rad > outer - 0.30) & (rad < outer + 1)
    stripe = ((ang * 24 / math.pi + (rad - outer) * 2) % 1.0) < 0.5
    # The side's colour: the arch between its bands, where the paint holds.
    team = (frame & ~band).astype(float)
    for on in (band, edge & stripe):
        base[on], metal[on], rough[on] = c["trim"]
    base[edge & ~stripe] = (0.06, 0.06, 0.065)
    # Wear: bare, duller spots where the noise is high; dust low down.
    n = 0.6 * noise(pos, 3.0, 1) + 0.4 * noise(pos, 9.0, 2)
    worn = np.clip((n - 0.60) * 9, 0, 1) * ~(red | green)
    base = mix(base, (0.36, 0.34, 0.32), worn * 0.55)
    team *= 1 - worn
    rough = np.clip(rough + worn * 0.2 + (noise(pos, 6.0, 3) - 0.5) * 0.12, 0.2, 0.95)
    dust = np.clip(0.55 - z, 0, 0.55) / 0.55 * floor * (0.4 + 0.6 * noise(pos, 4.0, 4))
    base = mix(base, (0.50, 0.30, 0.19), dust * 0.6)
    team *= 1 - dust
    metal = metal * (1 - 0.8 * dust)
    base *= (1 - 0.72 * seams)[..., None]
    # Lights: the plate units are put together on, the tool's tip, a ring of
    # lamps on the platform.
    glow = np.zeros_like(rgb)
    ribs = np.clip(top / np.median(top[green & hit]), 0.2, 1.0) ** 2
    glow[green] = (np.array(c["glow"]) * ribs[..., None])[green]
    glow[red] = (1.0, 0.22, 0.05)
    lamp = floor & flat & (np.abs(rad - (outer - 0.48)) < 0.055) & (np.abs((ang / (math.pi / 12)) % 1.0 - 0.5) < 0.22)
    glow[lamp] = c["glow"]
    lit = green | red | lamp
    base[lit] = np.maximum(glow[lit] * 0.5, 0.05)
    metal[lit], rough[lit] = 0.0, 0.5
    team[lit] = 0.0
    return base, team, metal, rough, glow, -seams, 3.0


def altar(rgb, hit, pos, nor):
    c = ALTAR[look]
    top = rgb.max(-1)
    mid = np.median(top[hit])
    x, y, z = pos[..., 0], pos[..., 1], pos[..., 2]
    # What the original paints lighter: edges, carvings, the wax.
    light = np.clip((top / mid - 1.12) * 3.5, 0, 1)
    base = np.broadcast_to(np.array(c["stone"]), rgb.shape).copy()
    flat = nor[..., 2] > 0.9
    floor = flat & (np.abs(z - 2.0) < 0.12)
    base[floor] = c["floor"]
    base = mix(base, c["light"], light * 0.8)
    # The side's colour: the pillars.
    team = ((z > 2.75) & ~flat).astype(float)
    base[team > 0] = TEAM
    n = 0.5 * noise(pos, 0.9, 1) + 0.3 * noise(pos, 2.7, 2) + 0.2 * noise(pos, 8.0, 3)
    base *= (0.72 + 0.56 * n)[..., None]
    base *= np.clip(0.55 + 0.45 * top / mid, 0.5, 1.1)[..., None]
    # Slabs: round the middle of the floor, courses on the pillars.
    cx, cy = 0.0, 1.0
    rad, ang = np.hypot(x - cx, y - cy), np.arctan2(y - cy, x - cx)
    pillar = z > 2.75
    seams = np.zeros(top.shape)
    seams[pillar] = line(z, 1.15, 0.07)[pillar]
    # The circle: two rings, a five-pointed star between them, ticks.
    R = 2.9
    star = np.zeros(top.shape)
    pts = [(R * math.cos(a), R * math.sin(a)) for a in (math.pi / 2 + k * 4 * math.pi / 5 for k in range(5))]
    u, v = x - cx, y - cy
    for (ax, ay), (bx, by) in zip(pts, pts[1:] + pts[:1]):
        dx, dy = bx - ax, by - ay
        t = np.clip(((u - ax) * dx + (v - ay) * dy) / (dx * dx + dy * dy), 0, 1)
        star = np.maximum(star, np.clip(1.5 - np.hypot(u - ax - t * dx, v - ay - t * dy) / 0.07, 0, 1))
    runes = np.maximum.reduce([ring(rad, R, 0.15), ring(rad, R + 0.55, 0.11), star])
    ticks = ((rad > R + 0.14) & (rad < R + 0.42) & (np.abs((ang * 15 / math.pi) % 1.0 - 0.5) < 0.12)).astype(float)
    runes = np.maximum(runes, ticks) * floor
    seams[floor] = np.maximum(line(rad, 1.9, 0.07) * (rad > 4), line(ang, math.pi / 8, 0.016) * (rad > 3.8))[floor]
    # Fire: the circle, the carvings of the front, the wax at the pillars' tops.
    # (the far pair stands taller).
    wax = np.clip(light * 1.4 - 0.25, 0, 1) * (z > np.where(y > 1, 7.7, 5.4))
    hot = pillar & flat
    carved = np.clip(light * 1.5 - 0.5, 0, 1) * (np.abs(nor[..., 2]) < 0.3) * (z < 1.85) * (z > 0.35) * (y < -0.9)
    cracks = np.clip(1 - np.abs(noise(pos, 0.8, 7) - 0.5) / 0.012, 0, 1) * (noise(pos, 0.45, 8) > 0.6) * ~floor
    fire = np.clip(np.maximum.reduce([runes, wax, carved, 0.7 * cracks, hot * (0.35 + 0.65 * noise(pos, 3.0, 5))]), 0, 1)
    glow = np.array(c["glow"]) * fire[..., None]
    glow[..., 1] *= 0.6 + 0.8 * noise(pos, 2.0, 6)
    base *= (1 - 0.6 * np.maximum(seams, fire))[..., None]
    metal = np.zeros(top.shape)
    rough = np.clip(0.62 + (n - 0.5) * 0.5, 0.3, 0.95)
    return base, team, metal, rough, glow, -np.maximum(seams, runes) + 0.5 * n, 2.5


def normals(height, strength):
    """The tangent-space normal map (+Y up) of a height per texel, v up."""
    h = height
    dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 0.5 * strength
    dy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 0.5 * strength
    n = np.stack([-dx, -dy, np.ones_like(h)], -1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True) * 0.5 + 0.5


def half(a):
    return (a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2]) / 4


def image(name, a, colour, alpha=None):
    h, w = a.shape[:2]
    i = bpy.data.images.new(name, w, h, alpha=alpha is not None)
    i.colorspace_settings.name = "sRGB" if colour else "Non-Color"
    i.pixels.foreach_set(np.dstack([np.clip(a, 0, 1), np.ones((h, w)) if alpha is None else alpha]).astype(np.float32).ravel())
    i.filepath_raw = os.path.join(tempfile.mkdtemp(), name + ".png")
    i.file_format = "PNG"
    i.save()
    return i


o = mesh_of(blend)
src = bpy.data.images.load(os.path.abspath(png))
w, h = src.size
assert (w, h) == (SIZE, SIZE), (w, h)
rgb = np.array(src.pixels[:], np.float64).reshape(h, w, 4)[..., :3]
hit, pos, nor = raster(o.data)
base, team, metal, rough, glow, height, strength = {"station": station, "altar": altar}[kind](rgb, hit, pos, nor)
relief = normals(height, strength)
relief[~hit] = (0.5, 0.5, 1.0)
mr = np.stack([np.ones_like(metal), rough, metal], -1)
spread(hit, base, team, mr, glow, relief)

m = bpy.data.materials.new("ae.class_colour")
m.use_nodes = True
t = m.node_tree
p = next(n for n in t.nodes if n.type == "BSDF_PRINCIPLED")


def texture(i):
    n = t.nodes.new("ShaderNodeTexImage")
    n.image = i
    return n.outputs["Color"]


t.links.new(texture(image("base", base, True, team)), p.inputs["Base Color"])
s = t.nodes.new("ShaderNodeSeparateColor")
t.links.new(texture(image("metallic_roughness", half(mr), False)), s.inputs["Color"])
t.links.new(s.outputs["Green"], p.inputs["Roughness"])
t.links.new(s.outputs["Blue"], p.inputs["Metallic"])
nm = t.nodes.new("ShaderNodeNormalMap")
t.links.new(texture(image("normal", relief, False)), nm.inputs["Color"])
t.links.new(nm.outputs["Normal"], p.inputs["Normal"])
t.links.new(texture(image("glow", half(glow), True)), p.inputs["Emission Color"])
p.inputs["Emission Strength"].default_value = 4.0
o.data.materials.clear()
o.data.materials.append(m)
for f in o.data.polygons:
    f.material_index = 0
if kind == "station":
    # The GPU's positions are half floats, twice as coarse from 4 units on: the
    # 4.7 units tall station goes under that. The game sizes a model by its
    # footprint, so it is drawn as large as before.
    o.data.transform(Matrix.Scale(0.8, 4))
o.name = o.data.name = kind
bpy.ops.object.select_all(action="DESELECT")
o.select_set(True)
bpy.ops.export_scene.gltf(filepath=out, export_format="GLB", use_selection=True, export_animations=False)
