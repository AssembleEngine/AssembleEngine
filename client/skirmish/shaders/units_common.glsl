// Shared by units_cull.comp, units.vert and units.frag (ae_render::units).
//
// The instance stream is attribute-major: attribute a of instance i is word
// a * capacity + i (ATTRIBUTES in units.rs gives the order). Positions are
// on the ground plane (nav x, y = world x, z); the height comes from the
// terrain's height texture, or the water surface for classes that float; an
// aircraft's is its own.

#include "bindless.glsl"

#define ATTR_X 0u
#define ATTR_Y 1u
#define ATTR_PREV_X 2u
#define ATTR_PREV_Y 3u
// The unit's rotation from its frame (forward +x, up +y, right +z) to the
// world's: a quaternion (x, y, z, w), zero for the identity; the previous
// tick's, which loadUnit slerps to this one by the frame's alpha.
#define ATTR_ROT_X 4u
#define ATTR_ROT_Y 5u
#define ATTR_ROT_Z 6u
#define ATTR_ROT_W 7u
#define ATTR_PREV_ROT_X 8u
#define ATTR_PREV_ROT_Y 9u
#define ATTR_PREV_ROT_Z 10u
#define ATTR_PREV_ROT_W 11u
#define ATTR_RADIUS 12u
#define ATTR_CLASS 13u
// A posed unit's slot in the animation table (its first cell; src/pose.rs),
// POSE_ALWAYS set when the cull poses it whatever draws it (its model
// lights ride its joints); ae_render::units::NO_POSE: at rest.
#define ATTR_POSE 14u
#define ATTR_WATER 15u
#define ATTR_VIEW 16u
// The unit's uprightness (games/skirmish's Upright: 1 upright, 0 lying on
// the ground; 0 without one): a floating hull's wave tilt is scaled by
// 1 - it (the sim tilts the unit on the ground by it).
#define ATTR_UPRIGHT 17u
// The height of an aircraft's middle, now and a tick ago; 0: it stands on
// the ground.
#define ATTR_ALOFT 18u
#define ATTR_PREV_ALOFT 19u
#define ATTRIBUTE_COUNT 20u
#define VIEW_SEEN 1u
// On radar only: no model, a dot (radar_dots.vert).
#define VIEW_BLIP 2u
#define NO_POSE 0xffffffffu
#define POSE_ALWAYS 0x80000000u
#define MAX_CLASSES 128u

// Buffers: the handle table holds the frame block, the instances, the
// visible list, the indirect, the lights (AE_LIGHT_BASE 4), then the
// models' (units_models.glsl).
#define AE_LIGHT_BASE 4
layout(std140, set = AE_BINDLESS_SET, binding = AE_UNIFORM_BLOCKS) uniform Frame {
    mat4 viewProj;
    vec4 camPos;      // xyz eye; w = pixels per world unit at distance 1
    vec4 frustum[6];  // normalised planes, inside >= 0
    vec4 map;         // cell size, 1/(corners x), 1/(corners y), interpolation alpha
    vec4 height;      // scale, offset, water level, has water
    vec4 sun;         // xyz direction; w = minimum unit size in pixels
    vec4 fog;         // rgb, density (0 = off)
    uvec4 counts;     // instances, capacity, flags (1: hills' shadows), model commands
    vec4 classes[MAX_CLASSES]; // rgb; w: 1 = floats on the water surface, + 2 = has a model
    // The units' shadow cascades (src/shadow.rs, unit_shadows.glsl).
    vec4 unitShadowAxes[3];   // light axes: right, up, toward the sun
    vec4 unitShadowOrigin[4]; // per cascade: centre x, y, depth origin; w: world texel size
    vec4 unitShadowScale[4];  // per cascade: 1/half-size x, y, 1/depth range; w: 1 = on
    vec4 unitShadowLod;       // the receivers' level of detail (shadow_pages.glsl's shadowLodAt)
    uvec4 anim;               // x: the tick drawn from (the stream's - 1); y: the fraction past it (float bits); z: animation table writes
    vec4 photometry;          // x: exposure, y: unused, z: sun lux, w: sky lux
    uvec4 lists;              // x: the placement records' first word in each visible list (placedUnit); y: the selection's buffer (bindless index); z: its words (0: none selected); w: the units' capacity with the still rows (isStill)
    uvec4 pose;               // x: the custom records' first cell; y: seconds a sim frame (float bits); z: the palette's first pose scratch entry; w: the pose's most workgroups
    vec4 lod;                 // x: the most pixels a level of detail's error may cover (0: the full level everywhere); y: 1 = tint units by their level; z: the triangle budget a pixel of the unit's box (0: none)
    vec4 clouds;         // the clouds (clouds.glsl): cover, shadow, the base's height
    uvec4 cloudMap;      // their noise's and sampler's indices, the wind's offset (float bits)
    uvec4 sky;           // the sky's map, its sampler, its diffuse light, 1 = reflected (sky_map.glsl)
    vec4 vision;         // the vision grid (vision.glsl), w 0: everything is seen
    uvec4 decor;         // x: the decor's first row (isDecor); y, z: its classes that cast no shadow, a bit each from the first on (castsNone); w: the fog of war's look (vision.glsl)
    uvec4 wrecks;        // the wrecks of units (src/props.rs, Wrecks): x their first row, y their rows, z the palette's first entry of their ranges, w the joints a range (0: no wreck's pieces are fitted; units_wrecks_fit.comp)
    uvec4 shots;         // the shots in flight that have a model (src/shells.rs): x their first row (isShot; the decor's follows their last), y how many there are this frame, z: 1 = they cast shadows; w: the decor's first class (castsNone)
    vec4 iconDrop[MAX_CLASSES / 4]; // per class: the pixels wide under which only its icon is drawn (0: never; src/icons.rs, drop_pixels)
// The mirror frame (src/water/reflect.rs) and the camera's inverse
// view-projection: written whenever the scene has water (the cull reads
// them only while it fills the reflection's lists).
#if defined(MIRROR) || defined(CULL)
    mat4 mirrorProj;
    vec4 mirrorCamera;
    vec4 mirrorPlanes[6];
    mat4 inverseViewProj; // the camera's (units_mirror_cull.glsl)
#endif
} ae_Frame[];
#define u ae_Frame[AE_BUF(0)]

layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer Instances { uint words[]; } ae_Instances[];
#define inst ae_Instances[AE_BUF(1)]

#ifdef MIRROR
#define UNIT_VIEW_POS u.mirrorCamera.xyz
#define UNIT_VIEW_PLANES u.mirrorPlanes
#define UNIT_VISIBLE_INDEX ae.words.z
#define UNIT_INDIRECT_INDEX ae.words.w
#else
#define UNIT_VIEW_POS u.camPos.xyz
#define UNIT_VIEW_PLANES u.frustum
#define UNIT_VISIBLE_INDEX AE_BUF(2)
#define UNIT_INDIRECT_INDEX AE_BUF(3)
#endif

#ifdef CULL
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) writeonly buffer Visible { uint visible[]; } ae_Visible[];
#define visible ae_Visible[UNIT_VISIBLE_INDEX].visible
// One VkDrawIndexedIndirectCommand (5 words) per model primitive and
// class (counts.w of them), then the same commands again for each shadow
// cascade, then the water overlay's (overlayWord).
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) buffer Indirect { uint cmdWords[]; } ae_Indirect[];
#define cmdWords ae_Indirect[UNIT_INDIRECT_INDEX].cmdWords
#else
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer Visible { uint visible[]; } ae_Visible[];
#define visible ae_Visible[UNIT_VISIBLE_INDEX].visible
#endif

// Each visible list (the camera's and the reflection's) ends with the
// units' placement records: two vec4 per row from word u.lists.x (a
// multiple of 4), the cull's loadUnit once per unit (position, body
// radius; rotation), so the draws do not rebuild it per vertex
// (placedUnit). The camera's list has every row's; the reflection's, its
// eligible rows' as the reflection places them.
#ifdef CULL
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) writeonly buffer Placed { vec4 placed[]; } ae_Placed[];
#else
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer Placed { vec4 placed[]; } ae_Placed[];
#endif
uint placedAt(uint i) { return u.lists.x / 4u + 2u * i; }

// After the placement records, the camera's list holds each row's level of
// detail (a word per row), as the camera's cull picked it
// (units_models_cull.comp): the shadows' mark and cull draw the row at it.
#ifdef CULL
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) buffer Levels { uint levelWords[]; } ae_Levels[];
#else
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer Levels { uint levelWords[]; } ae_Levels[];
#endif
uint levelAt(uint i) { return u.lists.x + 8u * u.lists.w + i; }

#define heightTex AE_S2D(0, 1)
// Shadow heights (src/terrain/sun.rs), world units; used when counts.z & 1.
#define sunShadowTex AE_S2D(1, 1)

#include "unit_shadows.glsl"
#include "clouds.glsl"

// Sunlight reaching world point p (normal n) past the units; `tint` past
// the particles. Handles: the units' shadow map 2 with the nearest
// sampler 4, the particles' coloured shadows 3 with sampler 3 (each a
// 1x1 stand-in when off). The shading from the visibility buffer
// (RESOLVE) reads the sun mask instead (units_shade.glsl).
#ifndef RESOLVE
float unitSunAt(vec3 p, vec3 n, out vec3 tint) {
    float radius;
    uint status;
    vec4 weights;
    return unitShadowAt(AE_IMAGE(2), AE_SAMPLER(4), AE_IMAGE(3), AE_SAMPLER(3), u.unitShadowAxes, u.unitShadowOrigin, u.unitShadowScale,
                        u.unitShadowLod, normalize(u.sun.xyz), p, (u.viewProj * vec4(p, 1.0)).w, n, false, tint,
                        radius, status, weights);
}
#endif

// Sunlight reaching world point p past the hills and the clouds (terrain_shading.glsl's
// sunAt with the units' uniforms).
float sunAt(vec3 p) {
    float clouds = cloudSunAt(u.clouds, u.cloudMap, u.sun.xyz, p);
    if ((u.counts.z & 1u) == 0u) {
        return clouds;
    }
    vec2 s = textureLod(sunShadowTex, (p.xz / u.map.x + 0.5) * u.map.yz, 0.0).rg;
    return clouds * (1.0 - smoothstep(0.0, max(1.0, 0.8 * u.map.x) + (s.x - s.y), s.x - p.y));
}

float attrf(uint a, uint i) { return uintBitsToFloat(inst.words[a * u.counts.y + i]); }
uint attru(uint a, uint i) { return inst.words[a * u.counts.y + i]; }

// The HUD's selection: a bit per instance row (src/units.rs), written for
// the first u.lists.z words.
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer Selected { uint bits[]; } ae_Selected[];
bool selectedRow(uint i) {
    return (i >> 5) < u.lists.z && (ae_Selected[u.lists.y].bits[i >> 5] & (1u << (i & 31u))) != 0u;
}

// The rows from the capacity on are no units: the map's props, the wrecks of
// units, the shots in flight (isShot), then the map's decor (isDecor;
// src/props.rs). Each has two vec4 after the units' columns: x, z, the body radius, the metres it is sunk into the
// ground; then its turn about the vertical (the sine and cosine of half the
// angle), how far it leans to the ground's normal (0 to 1; below 0 it falls
// over, loadStill) and its class.
// Nothing else of a unit holds for them: no pose, no level of water, no
// smallest size on the screen, and every observer sees them.
bool isStill(uint i) { return i >= u.counts.y; }
bool isDecor(uint i) { return i >= u.decor.x; }
// Those between the wrecks and the decor are shots in flight: nothing of
// them is on the ground. Theirs are the place (x, y, z) and the scale; the way
// they fly (a unit vector) and the class. New each frame.
bool isShot(uint i) { return i >= u.shots.x && i < u.decor.x; }
// A class so low that the shadow map loses it (src/props.rs, FLAT).
// Those are among the first 64: only wrecks come after.
bool castsNone(uint cls) {
    uint k = cls - u.shots.w; // (of an earlier class: beyond 64)
    return k < 64u && (u.decor[1u + (k >> 5u)] >> (k & 31u) & 1u) != 0u;
}
float groundAt(vec2 p) {
    vec2 uv = (p / u.map.x + 0.5) * u.map.yz;
    return textureLod(heightTex, uv, 0.0).r * u.height.x + u.height.y;
}
vec4 propAt(uint i, uint part) {
    uint at = ATTRIBUTE_COUNT * u.counts.y + 8u * (i - u.counts.y) + 4u * part;
    return uintBitsToFloat(uvec4(inst.words[at], inst.words[at + 1u], inst.words[at + 2u], inst.words[at + 3u]));
}

// A row's class and depth under the water's surface.
uint rowClass(uint i) {
    return min(isStill(i) ? uint(propAt(i, 1u).w) : attru(ATTR_CLASS, i), MAX_CLASSES - 1u);
}
float rowWater(uint i) { return isStill(i) ? 0.0 : attrf(ATTR_WATER, i); }
// The scene's alpha of row i's pixels: 0.5 for a unit the observer owns or
// sees and for a unit's wreck, which the water over it leaves clearer than the
// bed (water_underwater.frag); props and shots are as the bed.
float rowSceneAlpha(uint i) {
    bool clear = isStill(i) ? i - u.wrecks.x < u.wrecks.y : attru(ATTR_VIEW, i) <= VIEW_SEEN;
    return clear || rowWater(i) > 0.0 ? 0.5 : 1.0;
}

// Own and Seen rows have current positions that auxiliary passes may use.
bool eligible(uint i) { return isStill(i) || attru(ATTR_VIEW, i) <= VIEW_SEEN; }

#ifdef RIDE_WAVES
#define WAVE_SAMPLE 14
#include "water_patch.glsl"
#endif

struct Unit {
    vec3 pos;      // on the ground (or water surface); an aircraft's middle
    vec4 rot;      // unit frame (forward +x, up +y, right +z) to the world, normalised
    float size;    // drawn radius: the body radius, enlarged to the minimum pixel size
    uint cls;
};

// v turned by the unit quaternion q (x, y, z, w).
vec3 rotate(vec4 q, vec3 v) {
    vec3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

vec4 quatAt(uint a, uint i) {
    return vec4(attrf(a, i), attrf(a + 1u, i), attrf(a + 2u, i), attrf(a + 3u, i));
}

vec4 unitQuat(vec4 q) {
    return dot(q, q) > 1e-12 ? normalize(q) : vec4(0.0, 0.0, 0.0, 1.0);
}

// Shortest-arc SLERP of two unit quaternions. Keep b when the dot is zero
// so a 180-degree turn chooses one of the two equally short arcs.
vec4 slerp(vec4 a, vec4 b, float t) {
    float cosHalfTheta = dot(a, b);
    if (cosHalfTheta < 0.0) {
        b = -b;
        cosHalfTheta = -cosHalfTheta;
    }
    if (cosHalfTheta >= 1.0 - 0.005) return normalize(mix(a, b, t));

    float halfTheta = acos(cosHalfTheta);
    // Normalisation supplies the common factor 1 / sin(halfTheta).
    return normalize(a * sin((1.0 - t) * halfTheta) + b * sin(t * halfTheta));
}

vec4 unitRotation(uint i, float alpha) {
    vec4 rot = quatAt(ATTR_ROT_X, i);
    if (alpha >= 1.0) return unitQuat(rot);
    vec4 prev = quatAt(ATTR_PREV_ROT_X, i);
    if (alpha <= 0.0 || all(equal(prev, rot))) return unitQuat(prev);

    return slerp(unitQuat(prev), unitQuat(rot), alpha);
}

#if defined(CULL) && !defined(MIRROR)
// The unit's height in the reflection (loadUnit sets it): a floating hull
// at the water level, a submerged row at its depth, as the MIRROR
// variant places it.
float unitMirrorY;
#endif

#ifdef RIDE_WAVES
// A floating hull (at p, over ground height `ground`, body radius `radius`)
// tilted by 1 - its uprightness onto the full tier's waves, and lifted
// onto them.
void rideWaves(inout Unit unit, uint i, vec2 p, float ground, float radius) {
    // A wreck that goes down from the surface moves with the waves over it, less
    // the deeper it is.
    if (isStill(i) && i - u.wrecks.x < u.wrecks.y && u.height.w > 0.5 && unit.pos.y > ground + 0.01) {
        float under = max(u.height.z - unit.pos.y, 0.0);
        unit.pos.y = max(ground, unit.pos.y + waterWave(p).z * patchWeight(patchUV(p)) * exp(-0.4 * under));
        return;
    }
    if (!isStill(i) && eligible(i) && u.height.w > 0.5 && ground < u.height.z && attrf(ATTR_WATER, i) <= 0.0
        && (uint(u.classes[unit.cls].w) & 1u) != 0u) {
        vec4 wave = waterWave(p);
        float weight = patchWeight(patchUV(p));
        vec2 slope = wave.xy * weight * (1.0 - clamp(attrf(ATTR_UPRIGHT, i), 0.0, 1.0));
        vec3 normal = normalize(vec3(-slope.x, 1.0, -slope.y));
        vec4 tilt = normalize(vec4(normal.z, 0.0, -normal.x, 1.0 + normal.y));
        unit.rot = vec4(tilt.w * unit.rot.xyz + unit.rot.w * tilt.xyz + cross(tilt.xyz, unit.rot.xyz),
            tilt.w * unit.rot.w - dot(tilt.xyz, unit.rot.xyz));
        // Check the surface under the hull's ends. A local nonlinear
        // crest can rise above the tangent plane used to tilt the hull.
        float height = wave.z * weight;
        vec2 axis = rotate(unit.rot, vec3(1.0, 0.0, 0.0)).xz * radius;
        vec2 side = vec2(-axis.y, axis.x) * 0.8;
        float lift = 0.0;
        for (int k = 0; k < 4; ++k) {
            vec2 offset = (k < 2 ? axis : -axis) + ((k & 1) == 0 ? side : -side);
            lift = max(lift, waterDisplacement(p + offset) - (height + dot(slope, offset)));
        }
        unit.pos.y = max(ground, u.height.z + height + min(lift, 0.2) + 0.06 * weight);
    }
}
#endif

// The drawn radius: the body radius, enlarged to the minimum pixel size as
// seen from the view (a still row's is not).
void sizeUnit(inout Unit unit, uint i, float radius) {
    if (isStill(i)) {
        unit.size = radius;
        return;
    }
    float pixels = 2.0 * radius * u.camPos.w / max(distance(unit.pos, UNIT_VIEW_POS), 1e-3);
    unit.size = radius * max(1.0, u.sun.w / max(pixels, 1e-6));
}

// A unit of class `cls` at `pos`, `radius` its body's (ATTR_RADIUS), so
// small on the screen that its icon is solid (src/icons.rs): then nothing
// of it is drawn, in any view. Seen from the camera, as the icon is (from
// its place over the ground or water), also by the reflection's passes,
// so every view drops the same units. Not for the still rows (isStill):
// props and decor have no icon.
bool dropped(vec3 pos, float radius, uint cls) {
    float px = u.iconDrop[cls >> 2u][cls & 3u];
    if (px <= 0.0) return false;
    float top = groundAt(pos.xz);
    if (u.height.w > 0.5) top = max(top, u.height.z);
    top = max(top, pos.y); // (an aircraft)
    return 2.0 * radius * u.camPos.w <= px * distance(vec3(pos.x, top + radius, pos.z), u.camPos.xyz);
}

// How much of its size decor i is drawn at: all while it is a few pixels
// wide, less as it gets smaller, nothing under about one, so that it goes
// where it is hardly seen. Each has a limit of its own, half or twice its
// neighbour's: a field of them thins out over a long way instead of ending
// at a line. By eighths, as a new size draws its shadow anew.
float decorShown(uint i, vec3 pos, float radius) {
    float pixels = radius * u.camPos.w / max(distance(pos, u.camPos.xyz), 1e-3);
    float own = exp2(fract(float(i) * 0.618034) - 0.5);
    return ceil(clamp(pixels / own - 0.6, 0.0, 1.0) * 8.0) / 8.0;
}

// Shot i where it flies (of no size past the frame's last): its model's
// front (+x) the way it goes and its top up, with no roll.
Unit loadShot(uint i) {
    vec4 a = propAt(i, 0u), b = propAt(i, 1u);
    Unit unit;
    unit.cls = rowClass(i);
    unit.pos = a.xyz;
    unit.size = i - u.shots.x < u.shots.y ? a.w : 0.0;
    // The turn about +y, then the climb about the side it has by then.
    float level = length(b.xz);
    float turn = level > 1e-5 ? 0.5 * atan(-b.z, b.x) : 0.0;
    float climb = 0.5 * atan(b.y, max(level, 1e-6));
    unit.rot = vec4(sin(turn) * sin(climb), sin(turn) * cos(climb), cos(turn) * sin(climb), cos(turn) * cos(climb));
#if defined(CULL) && !defined(MIRROR)
    unitMirrorY = unit.pos.y;
#endif
    return unit;
}

// Prop or decor i on the ground as it is now: a crater under it lowers it.
Unit loadStill(uint i) {
    if (isShot(i)) {
        return loadShot(i);
    }
    Unit unit;
    vec4 a = propAt(i, 0u), b = propAt(i, 1u);
    vec2 p = a.xy;
    if (isDecor(i)) {
        a.zw *= decorShown(i, vec3(p.x, groundAt(p), p.y), a.z);
    }
    unit.cls = rowClass(i);
    // One that falls over (Props::felled): by the angle -b.z toward the heading a.w.
    bool falls = b.z < 0.0;
    unit.pos = vec3(p.x, groundAt(p) - (falls ? 0.03 * a.z : a.w), p.y);
    unit.size = a.z;
    // The ground's slope over the prop, at least a cell across.
    float reach = max(a.z, 0.5 * u.map.x);
    vec2 slope = vec2(groundAt(p + vec2(reach, 0.0)) - groundAt(p - vec2(reach, 0.0)),
                      groundAt(p + vec2(0.0, reach)) - groundAt(p - vec2(0.0, reach))) / (2.0 * reach);
    vec3 normal = falls ? vec3(cos(a.w) * sin(-b.z), cos(b.z), sin(a.w) * sin(-b.z))
                        : normalize(vec3(-slope.x * b.z, 1.0, -slope.y * b.z));
    // The turn about +y (b.x, b.y), then the shortest arc from +y to the
    // normal.
    vec4 turn = vec4(0.0, b.x, 0.0, b.y);
    vec4 tilt = normalize(vec4(normal.z, 0.0, -normal.x, 1.0 + normal.y));
    unit.rot = vec4(tilt.w * turn.xyz + turn.w * tilt.xyz + cross(tilt.xyz, turn.xyz),
                    tilt.w * turn.w - dot(tilt.xyz, turn.xyz));
#if defined(CULL) && !defined(MIRROR)
    unitMirrorY = unit.pos.y;
#endif
    return unit;
}

Unit loadUnit(uint i) {
    if (isStill(i)) {
        return loadStill(i);
    }
    Unit unit;
    vec2 p = mix(vec2(attrf(ATTR_PREV_X, i), attrf(ATTR_PREV_Y, i)), vec2(attrf(ATTR_X, i), attrf(ATTR_Y, i)), u.map.w);
    float h = groundAt(p);
#if defined(SUB) || defined(RIDE_WAVES)
    float ground = h;
#endif
    unit.cls = min(attru(ATTR_CLASS, i), MAX_CLASSES - 1u);
    if (u.height.w > 0.5 && (uint(u.classes[unit.cls].w) & 1u) != 0u) {
        h = max(h, u.height.z);
    }
    float aloft = attrf(ATTR_ALOFT, i);
    if (aloft != 0.0) h = mix(attrf(ATTR_PREV_ALOFT, i), aloft, u.map.w);
#if defined(CULL) && !defined(MIRROR)
    unitMirrorY = h - max(attrf(ATTR_WATER, i), 0.0);
#endif
#ifdef MIRROR
    h -= max(attrf(ATTR_WATER, i), 0.0);
#elif defined(SUB)
    if (u.height.w > 0.5 && attrf(ATTR_WATER, i) > 0.0) {
        h = max(ground, u.height.z - attrf(ATTR_WATER, i));
    }
#endif
    unit.pos = vec3(p.x, h, p.y);
    unit.rot = unitRotation(i, u.map.w);
    float radius = attrf(ATTR_RADIUS, i);
#ifdef RIDE_WAVES
    rideWaves(unit, i, p, ground, radius);
#endif
    sizeUnit(unit, i, radius);
    return unit;
}

#ifdef CULL
// Row i's placement record in list `list` (a buffer handle): `unit` from
// loadUnit(i) (or mirrorUnit), before any wave riding.
void placeUnit(uint list, uint i, Unit unit) {
    uint at = placedAt(i);
    ae_Placed[list].placed[at] = vec4(unit.pos, isStill(i) ? unit.size : attrf(ATTR_RADIUS, i));
    ae_Placed[list].placed[at + 1u] = unit.rot;
}
#else
// Row i as loadUnit places it, from the cull's placement record in this
// pass's visible list (the reflection's for MIRROR); floating hulls then
// ride the waves (RIDE_WAVES) and the size follows the view.
Unit placedUnit(uint i) {
    uint at = placedAt(i);
    vec4 a = ae_Placed[UNIT_VISIBLE_INDEX].placed[at];
    Unit unit;
    unit.pos = a.xyz;
    unit.rot = ae_Placed[UNIT_VISIBLE_INDEX].placed[at + 1u];
    unit.cls = rowClass(i);
#ifdef RIDE_WAVES
    rideWaves(unit, i, unit.pos.xz, groundAt(unit.pos.xz), a.w);
#endif
    sizeUnit(unit, i, a.w);
    return unit;
}
#endif

#if defined(CULL) && !defined(MIRROR)
// `unit` (from loadUnit(i)) as the MIRROR variant's loadUnit places and
// sizes it: at unitMirrorY, its minimum pixel size seen from the mirrored
// camera.
Unit mirrorUnit(Unit unit, uint i) {
    unit.pos.y = unitMirrorY;
    if (isStill(i)) {
        return unit;
    }
    float radius = attrf(ATTR_RADIUS, i);
    float pixels = 2.0 * radius * u.camPos.w / max(distance(unit.pos, u.mirrorCamera.xyz), 1e-3);
    unit.size = radius * max(1.0, u.sun.w / max(pixels, 1e-6));
    return unit;
}

// The reflection's lists, filled by the same dispatch (`units.cull` with
// the reflection's buffers): words.y = 1, words.z the visible list,
// words.w the indirect arguments (water/reflect.rs push_buffers), in the
// main lists' layout.
// Declared apart so the main lists' macros do not rename them.
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) writeonly buffer MirrorVisible { uint mirrorVisible[]; } ae_MirrorVisible[];
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) buffer MirrorIndirect { uint mirrorWords[]; } ae_MirrorIndirect[];
#define mirrorVisible ae_MirrorVisible[ae.words.z].mirrorVisible
#define mirrorWords ae_MirrorIndirect[ae.words.w].mirrorWords
bool mirrorListsBound() { return ae.words.y != 0u; }

bool inMirrorView(vec3 centre, float r) {
    for (int k = 0; k < 6; k++) {
        if (dot(u.mirrorPlanes[k].xyz, centre) + u.mirrorPlanes[k].w < -r) {
            return false;
        }
    }
    return true;
}
#endif

// The water overlay's commands in the indirect buffer (models.rs
// overlay_offset, in words): after the camera's model commands and each
// shadow cascade's copy; laid out as the camera's. In
// refraction frames the SUB cull splits the camera's lists by eligible():
// Own and Seen rows from the front of each region under the camera's
// commands (drawn before the water copy), blips and ghosts from the back
// under the overlay's (drawn over the water, units.water_overlay).
uint overlayWord() { return 5u * u.counts.w * (1u + uint(UNIT_CASCADES)); }

#ifndef CULL
// The row of instance `instance` in the list region at `base`: from the
// back for the water overlay's draw (SUB, ae.words.x = 1).
uint drawnRow(uint base, uint instance) {
#ifdef SUB
    if (ae.words.x != 0u) {
        return visible[base + u.counts.y - 1u - instance];
    }
#endif
    return visible[base + instance];
}
#endif

// The class has a model (src/models.rs; every class the engine gives
// does, the placeholder by default).
bool hasModel(uint cls) {
    return (uint(u.classes[cls].w) & 2u) != 0u;
}
