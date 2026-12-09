#ifndef AE_UNITS_MIRROR_CULL
#define AE_UNITS_MIRROR_CULL
// The units' mirror cull (units_cull.comp, units_models_cull.comp with
// MIRROR): whether a unit's bounding sphere can show in the planar
// reflection at all. Conservative: it never drops a unit whose reflection
// some water pixel samples (M16 reflection cost: a unit-dense view with
// little or no water drew every unit a second time).
//
// * The mirror draw clips at the water level (units*.vert,
//   gl_ClipDistance), so a sphere wholly below it draws nothing.
// * The mirrored terrain hides it wherever the ground is above the water:
//   the terrain's mirror draw (terrain_mirror.vert) keeps every leaf above
//   the level in the mirror's frustum, clipped at the level, two-sided, so
//   a ray through the reflection's pixel P that meets the water plane over
//   dry ground starts inside the mirrored ground and meets it before any
//   mirrored unit. So the part of the sphere above the water, mirrored and
//   projected, is drawn only where its own rays meet the level over ground
//   below it (MIRROR_GROUND_MARGIN for the terrain's mesh): the map's
//   height corners under a small footprint, the min pyramid under a wide
//   one. Water under those rays is not enough: the mirrored ground between
//   the plane and the image hides it too (a unit on a causeway's edge, 50 m
//   up, whose rays meet the river past it: its image lies under the
//   mirrored causeway). mirrorWallHides marches the reflected rays from
//   the unit toward the mirrored eye and drops it where the ground covers
//   all of them before any reaches the water. The water reads the reflection at its own
//   position moved by up to REFLECT_SHIFT (water.frag), but that needs no
//   widening: what it reads at P is the unit only if P passes this test,
//   and where P does the water is drawn too. (Widened by the shift, 0.17
//   NDC, the box kept every unit of a river battle seen from afar: 3.7M
//   triangles drawn for some 700 reflected pixels.)
// * That test also runs per screen tile (units_mirror_water.comp, before
//   the cull): a tile is wet when its own small footprint passes it. A unit
//   is kept only when some tile under its widened box is wet (a
//   summed-area table: 4 reads) and its whole box passes. The whole box
//   alone rounded a far view's kilometres-wide footprint to its world AABB
//   and then to pyramid blocks up to 1 km wide, which reached water no
//   pixel near the unit shows; the tiles alone keep up to a tile past the
//   box. Without the tiles bound (ae.words2.y 0) only the whole box is
//   tested.
//
// Needs water_patch.glsl (WAVE_BOUND) and the mirror frame's inverse
// view-projection (units_common.glsl). Image slot 5 is the terrain's
// min/max pyramid (src/terrain/heightmap.rs, world heights; level
// PYRAMID_BASE_LEVEL at mip 0).
#include "water_reflect.glsl"

#define mirrorPyramid AE_S2D(5, 1)
const int MIRROR_PYRAMID_BASE = 2;

// The water tiles (src/reflect.rs WATER_TILES_*, the buffer handle in
// ae.words2.x, bound when ae.words2.y is 1): a fixed grid over the camera's
// screen, one word per tile (1: water may show there), then its summed-area
// table, (X + 1) x (Y + 1) words with a zero first row and column.
const uint WATER_TILES_X = 128u;
const uint WATER_TILES_Y = 72u;
#ifdef WATER_TILES_WRITE
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) coherent buffer WaterTiles { uint words[]; } ae_WaterTiles[];
#else
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer WaterTiles { uint words[]; } ae_WaterTiles[];
#endif
#define waterTiles ae_WaterTiles[ae.words2.x].words
bool waterTilesBound() { return ae.words2.y != 0u; }
uint waterTileSumAt(uint x, uint y) { return waterTiles[WATER_TILES_X * WATER_TILES_Y + y * (WATER_TILES_X + 1u) + x]; }

// Edge n of N tiles in NDC (each tile's edges and its neighbour's are the
// same floats).
float waterTileEdge(uint n, uint count) { return float(n) / float(count) * 2.0 - 1.0; }

// Whether any tile overlapping the NDC box [lo, hi] (on the screen) is wet.
bool waterTilesAny(vec2 lo, vec2 hi) {
    ivec2 n = ivec2(WATER_TILES_X, WATER_TILES_Y);
    uvec2 t0 = uvec2(clamp(ivec2(floor((lo * 0.5 + 0.5) * vec2(n))), ivec2(0), n - 1));
    uvec2 t1 = uvec2(clamp(ivec2(floor((hi * 0.5 + 0.5) * vec2(n))), ivec2(0), n - 1)) + 1u;
    uint wet = waterTileSumAt(t1.x, t1.y) - waterTileSumAt(t0.x, t1.y) - waterTileSumAt(t1.x, t0.y) + waterTileSumAt(t0.x, t0.y);
    return wet != 0u;
}

// Whether any ground over cells [a, b] (cell coordinates, clamped to the
// map) lies below `top`, from the pyramid level whose blocks are at least a
// quarter of the box's longer side: at most 6 x 6 blocks, so a long thin
// footprint (a far, grazing view) is not rounded up to blocks that reach
// the shore past it.
// Metres the terrain's mesh (its level of detail, a few pixels off) may
// sag under the map's samples between its vertices and open a hole in the
// mirrored ground: ground up to this above the level counts as below it,
// and a wall must stand this much over the rays it hides.
const float MIRROR_GROUND_MARGIN = 1.0;

// The widest footprint (cells) tested against the height corners (at most
// 8 x 8 reads); a wider one reads the pyramid.
const float MIRROR_CORNER_SPAN = 6.0;

bool mirrorGroundBelow(vec2 a, vec2 b, float top) {
    int root = textureSize(mirrorPyramid, 0).x << MIRROR_PYRAMID_BASE;
    int coarsest = findMSB(root);
    float extent = max(max(b.x - a.x, b.y - a.y) * 0.25, 1.0);
    int level = clamp(int(ceil(log2(extent))), MIRROR_PYRAMID_BASE, coarsest);
    int n = root >> level;
    ivec2 t0 = clamp(ivec2(floor(a / float(1 << level))), ivec2(0), ivec2(n - 1));
    ivec2 t1 = clamp(ivec2(floor(b / float(1 << level))), ivec2(0), ivec2(n - 1));
    int mip = level - MIRROR_PYRAMID_BASE;
    for (int y = t0.y; y <= t1.y; y++) {
        for (int x = t0.x; x <= t1.x; x++) {
            if (texelFetch(mirrorPyramid, ivec2(x, y), mip).r < top) {
                return true;
            }
        }
    }
    return false;
}

// Whether some water may show in the NDC box [lo, hi] (on the screen) seen
// from `eye` above the slab [low, high]: the box's corner rays through the
// slab bound every water point it shows; some ground under that rectangle
// must be below the slab's top.
bool slabFootprintWet(vec3 eye, vec2 lo, vec2 hi, float low, float high) {
    vec2 a = vec2(1e30), b = vec2(-1e30);
    for (int k = 0; k < 4; k++) {
        vec2 ndc = vec2((k & 1) != 0 ? hi.x : lo.x, (k & 2) != 0 ? hi.y : lo.y);
        vec4 p = u.inverseViewProj * vec4(ndc, 0.5, 1.0);
        vec3 dir = p.xyz / p.w - eye;
        // Level or rising: it reaches the horizon, never the slab's far side.
        if (dir.y >= -1e-6 * length(dir)) {
            return true;
        }
        for (int s = 0; s < 2; s++) {
            float t = ((s == 0 ? high : low) - eye.y) / dir.y;
            vec2 hit = eye.xz + t * dir.xz;
            a = min(a, hit);
            b = max(b, hit);
        }
    }
    // A small footprint (a unit's own box): the height corners under it,
    // the map's own samples (8 m cells), not the pyramid's blocks of four
    // cells, which kept every unit within some 40 m of a river. A point of
    // a cell lies on its bilinear surface between the cell's corners.
    vec2 cells = 1.0 / u.map.yz - 1.0;
    vec2 ca = a / u.map.x, cb = b / u.map.x;
    if (all(lessThanEqual(cb - ca, vec2(MIRROR_CORNER_SPAN)))) {
        ivec2 c0 = ivec2(clamp(floor(ca), vec2(0.0), cells));
        ivec2 c1 = ivec2(clamp(ceil(cb), vec2(0.0), cells));
        if (any(lessThan(cb, vec2(0.0))) || any(greaterThan(ca, cells))) {
            return false;
        }
        for (int y = c0.y; y <= c1.y; y++) {
            for (int x = c0.x; x <= c1.x; x++) {
                if (texelFetch(heightTex, ivec2(x, y), 0).r * u.height.x + u.height.y < high) {
                    return true;
                }
            }
        }
        return false;
    }
    // To cells (a cell's bilinear surface spans its corner samples: one
    // more on each side), then the map (the water is drawn over it only).
    a = max(a / u.map.x - 1.0, vec2(0.0));
    b = min(b / u.map.x + 1.0, cells);
    if (any(greaterThan(a, b))) {
        return false;
    }
    return mirrorGroundBelow(a, b, high);
}

// Whether the ground hides the sphere (centre, r) from every water point
// that reflects it. The rays a water point P reflects toward the unit run
// from the mirrored eye E' through P to the sphere: between P and the
// unit, the real-world half of the mirrored ray that meets the image
// (terrain_mirror draws the ground above the level two-sided). Marched
// from the unit toward E' while the lowest ray is still above the water:
// the rays at fraction f lie within r (horizontally and vertically) of the
// central one, so where the lowest ground of the cells under that disc
// stands MIRROR_GROUND_MARGIN over the highest ray, every ray is under the
// ground before it reaches any water, and the image is hidden. Sparse
// samples only miss walls: conservative.
const int MIRROR_WALL_STEPS = 16;

bool mirrorWallHides(vec3 eye, vec3 centre, float r, float level) {
    vec3 d = vec3(eye.x, 2.0 * level - eye.y, eye.z) - centre;
    // The lowest ray meets the level at f_low.
    float lowest = centre.y - r - level;
    if (d.y >= -1e-3 || lowest <= 0.0) {
        return false;
    }
    float fLow = lowest / -d.y;
    float run = fLow * length(d.xz);
    int steps = clamp(int(ceil(run / u.map.x)), 1, MIRROR_WALL_STEPS);
    vec2 cells = 1.0 / u.map.yz - 1.0;
    for (int s = 1; s <= steps; s++) {
        vec3 p = centre + d * (fLow * float(s) / float(steps));
        vec2 ca = (p.xz - r) / u.map.x, cb = (p.xz + r) / u.map.x;
        if (any(lessThan(ca, vec2(0.0))) || any(greaterThan(cb, cells))) {
            return false;
        }
        ivec2 c0 = ivec2(floor(ca)), c1 = ivec2(ceil(cb));
        float ground = 1e30;
        for (int y = c0.y; y <= c1.y; y++) {
            for (int x = c0.x; x <= c1.x; x++) {
                ground = min(ground, texelFetch(heightTex, ivec2(x, y), 0).r * u.height.x + u.height.y);
            }
        }
        if (ground > p.y + r + MIRROR_GROUND_MARGIN) {
            return true;
        }
    }
    return false;
}

bool mirrorReachesWater(vec3 centre, float r) {
    float level = u.height.z;
    if (centre.y + r < level) {
        return false;
    }
    // units.mirror_cull=0 (ae.words2.z 1): no test past the clip.
    if (ae.words2.z != 0u) {
        return true;
    }
    vec3 eye = u.camPos.xyz;
    float low = level - WAVE_BOUND, high = level + WAVE_BOUND;
    // An eye inside or under the slab: the rays below need not meet it.
    if (eye.y <= high) {
        return true;
    }
    // The part above the water, mirrored, on the screen (NDC).
    vec3 lo3 = vec3(centre.x - r, max(centre.y - r, level), centre.z - r);
    vec3 hi3 = centre + r;
    vec2 lo = vec2(1e30), hi = vec2(-1e30);
    for (int k = 0; k < 8; k++) {
        vec3 corner = mix(lo3, hi3, vec3(ivec3(k, k >> 1, k >> 2) & 1));
        vec4 clip = u.mirrorProj * vec4(corner, 1.0);
        if (clip.w <= 1e-4) {
            return true;
        }
        lo = min(lo, clip.xy / clip.w);
        hi = max(hi, clip.xy / clip.w);
    }
    // The pixels the unit is drawn over (where the mirrored ground must
    // leave it a hole: the water's bilinear tap reads it only there) and a
    // little for the box's projection, clamped to the screen (the
    // reflection covers it only).
    float margin = 0.002;
    lo = max(lo - margin, vec2(-1.0));
    hi = min(hi + margin, vec2(1.0));
    if (any(greaterThan(lo, hi))) {
        return false;
    }
    // Both tests are conservative, so their conjunction is: the tiles
    // reject most units with four reads (from afar the whole box rounds out
    // to kilometres of map), and the whole box trims the tiles' rounding
    // (up to a tile past the box on each side) for the rest.
    if (waterTilesBound() && !waterTilesAny(lo, hi)) {
        return false;
    }
    // The reflection is drawn against the flat level and the mirrored
    // ground is clipped there (the waves' slab, WAVE_BOUND, bounds where
    // the water is drawn, not what hides a reflection): the box's rays meet
    // ground below the level (plus MIRROR_GROUND_MARGIN), and no wall
    // stands between the unit and that water.
    if (!slabFootprintWet(eye, lo, hi, level, level + MIRROR_GROUND_MARGIN)) {
        return false;
    }
    return !mirrorWallHides(eye, centre, r, level);
}
#endif
