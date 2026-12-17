// Shading helpers shared by the terrain and the water surface (both
// include terrain_common.glsl first): the hills' and the units' shadows, fog of war,
// distance fog, noise.

// The hills' shadow (src/terrain/sun.rs), per heightmap corner: the lit
// height (r: the whole sun's disc shows above it) and the umbra's (g: none
// below; equal with a point sun).
#define sunShadowTex AE_S2D(6, 1)

#include "unit_shadows.glsl"
#include "clouds.glsl"

// Sunlight reaching world point p (normal n) past the units; `tint` past
// the particles. Handles: the units' shadow map 7 with the comparison
// sampler 4, the particles' coloured shadows 8 with sampler 3 (each a
// 1x1 stand-in when off). The terrain's shading from the visibility buffer
// (RESOLVE) reads the sun mask instead (terrain.frag).
#ifndef RESOLVE
float unitSunAt(vec3 p, vec3 n, out vec3 tint) {
    float radius;
    uint status;
    vec3 weights;
    return unitShadowAt(AE_IMAGE(7), AE_SAMPLER(4), AE_IMAGE(8), AE_SAMPLER(3), u.unitShadowAxes, u.unitShadowOrigin, u.unitShadowScale,
                        u.unitShadowLod, normalize(u.sun.xyz), p, (u.viewProj * vec4(p, 1.0)).w, n, false, tint,
                        radius, status, weights);
}
#endif

// Where the units' shadow is looked up for the ground drawn at `world`:
// the bilinear ground under it (what the hills' shadow heights and the
// units' feet are measured against), not the LOD mesh's height, held
// within the margin the page requests allow; the terrain's shading and the
// sun mask (sun_mask.comp) alike.
vec3 unitShadowReceiver(vec3 world) {
    float ground = sampleHeight(world.xz / u.map.w);
    float margin = shadowTerrainHeightMargin(u.unitShadowOrigin[UNIT_CASCADES - 1].w);
    return vec3(world.x, clamp(ground, world.y - margin, world.y + margin), world.z);
}

// Sunlight reaching height `y` over world point `xz` past the hills and
// the clouds. Past the hills: 1 at
// the lit height and above, 0 a metre or so (a third of a cell on coarse
// maps) under the umbra's. With FLAG_SHADOWS off, 1.
float sunAt(vec2 xz, float y) {
    float clouds = cloudSunAt(u.clouds, u.cloudMap, u.sun.xyz, vec3(xz.x, y, xz.y));
    if ((u.cfg.z & FLAG_SHADOWS) == 0u) {
        return clouds;
    }
    vec2 s = textureLod(sunShadowTex, (xz / u.map.w + 0.5) * u.height.zw, 0.0).rg;
    return clouds * (1.0 - smoothstep(0.0, max(1.0, 0.8 * u.map.w) + (s.x - s.y), s.x - y));
}

// Vision (fog of war): two bit planes over the vision grid, line of sight
// then explored, rows of u.vision.w words.
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer VisionBuf { uint vision[]; } ae_VisionBuf[];
// Not `vision`: the frame block has a member of that name.
#define visionPlanes ae_VisionBuf[AE_BUF(7)].vision

// 1 in line of sight, 0.5 explored, 0.2 never seen; cells off the grid read
// as the nearest edge cell (the blend reaches half a cell past the map).
float visionCell(ivec2 c) {
    c = clamp(c, ivec2(0), ivec2(u.vision.xy) - 1);
    uint stride = uint(u.vision.w);
    uint i = uint(c.y) * stride + uint(c.x) / 32u;
    uint bit = 1u << (uint(c.x) % 32u);
    if ((visionPlanes[i] & bit) != 0u) {
        return 1.0;
    }
    return (visionPlanes[stride * uint(u.vision.y) + i] & bit) != 0u ? 0.5 : 0.2;
}

// Bilinear over the four nearest cells, so 32 m cells do not show as blocks.
float visionAt(vec2 world) {
    vec2 p = world / u.vision.z - 0.5;
    ivec2 c = ivec2(floor(p));
    vec2 f = fract(p);
    float a = mix(visionCell(c), visionCell(c + ivec2(1, 0)), f.x);
    float b = mix(visionCell(c + ivec2(0, 1)), visionCell(c + ivec2(1, 1)), f.x);
    return mix(a, b, f.y);
}

// Dimmed by the vision at `world`; out of sight also loses colour, so it
// reads as remembered, not dark. Exactly `color` in line of sight.
vec3 applyVision(vec3 color, vec2 world) {
    float v = visionAt(world);
    color *= v;
    return mix(vec3(dot(color, vec3(0.3, 0.59, 0.11))), color, 0.4 + 0.6 * v);
}

// Share of the fog colour at distance `dist`.
float fogAmount(float dist) {
    return 1.0 - exp(-pow(dist * u.fog.w, 1.5));
}

float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

// Smooth value noise in 0..1.
//
// The corners are built from integers: hash12 turns an ulp of its input
// into about 1e-4 of output per unit of magnitude, and with float corners
// the compiler may fold `(i + 1) * 0.1031` differently in the two cells
// that share a lattice line, so they disagreed on its corners and the
// noise stepped along it (a straight seam across the seabed's weed beds,
// where the lattice coordinates reach a thousand).
float valueNoise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    vec2 t = f * f * (3.0 - 2.0 * f);
    ivec2 k = ivec2(i);
    float a = hash12(vec2(k)), b = hash12(vec2(k + ivec2(1, 0))), c = hash12(vec2(k + ivec2(0, 1))),
          d = hash12(vec2(k + ivec2(1, 1)));
    return mix(mix(a, b, t.x), mix(c, d, t.x), t.y);
}

// Three independent ones, for little more than the price of one.
vec3 hash32(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yxz + 33.33);
    return fract((p3.xxy + p3.yzz) * p3.zyx);
}

vec3 valueNoise3(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    vec2 t = f * f * (3.0 - 2.0 * f);
    ivec2 k = ivec2(i);
    vec3 a = hash32(vec2(k)), b = hash32(vec2(k + ivec2(1, 0))), c = hash32(vec2(k + ivec2(0, 1))),
         d = hash32(vec2(k + ivec2(1, 1)));
    return mix(mix(a, b, t.x), mix(c, d, t.x), t.y);
}
