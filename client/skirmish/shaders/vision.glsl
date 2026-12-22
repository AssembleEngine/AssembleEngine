#ifndef AE_VISION_GLSL
#define AE_VISION_GLSL
// Vision (fog of war), as the ground and the props on it are dimmed. Two bit
// planes over the vision grid, line of sight then explored, rows of
// VISION_GRID.w words, and the field made of them (src/vision.rs). The
// includer defines VISION_GRID (x, y its cells, z a cell's side in metres, w
// the words a row), VISION_BUFFER (the planes' storage buffer index),
// VISION_FIELD (the field's sampler) and FOG_LOOK (the look, an int).
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer VisionBuf { uint vision[]; } ae_VisionBuf[];
// Not `vision`: the frame block has a member of that name.
#define visionPlanes ae_VisionBuf[VISION_BUFFER].vision

// 1 in line of sight, 0.5 explored, 0.2 never seen; cells off the grid read
// as the nearest edge cell (the blend reaches half a cell past the map).
float visionCell(ivec2 c) {
    c = clamp(c, ivec2(0), ivec2(VISION_GRID.xy) - 1);
    uint stride = uint(VISION_GRID.w);
    uint i = uint(c.y) * stride + uint(c.x) / 32u;
    uint bit = 1u << (uint(c.x) % 32u);
    if ((visionPlanes[i] & bit) != 0u) {
        return 1.0;
    }
    return (visionPlanes[stride * uint(VISION_GRID.y) + i] & bit) != 0u ? 0.5 : 0.2;
}

// Bilinear over the four nearest cells, so 32 m cells do not show as blocks.
float visionAt(vec2 world) {
    vec2 p = world / VISION_GRID.z - 0.5;
    ivec2 c = ivec2(floor(p));
    vec2 f = fract(p);
    float a = mix(visionCell(c), visionCell(c + ivec2(1, 0)), f.x);
    float b = mix(visionCell(c + ivec2(0, 1)), visionCell(c + ivec2(1, 1)), f.x);
    return mix(a, b, f.y);
}

#include "fog_field.glsl"

vec3 fogFieldAt(vec2 world) {
    return textureLod(VISION_FIELD, world / (VISION_GRID.xy * VISION_GRID.z), 0.0).xyz;
}

// Dimmed by the vision at `world`; out of sight also loses colour, so it
// reads as remembered, not dark. Exactly `color` in line of sight. Light
// only: no overlay (terrain_shading.glsl's applyVision draws those).
vec3 dimVision(vec3 color, vec2 world) {
    const vec3 LUMA = vec3(0.3, 0.59, 0.11);
    if (FOG_LOOK == 0) {
        float v = visionAt(world);
        color *= v;
        return mix(vec3(dot(color, LUMA)), color, 0.4 + 0.6 * v);
    }
    FogOfWar f = fogOfWar(fogFieldAt(world), FOG_LOOK, 0.0);
    color *= fogDim(f, FOG_LOOK);
    float keep = FOG_LOOK == FOG_SOFT ? 0.45 : FOG_LOOK == FOG_TACTICAL ? 0.15 : 0.40;
    vec3 coolness = FOG_LOOK == FOG_SOFT ? vec3(1.0) : FOG_LOOK == FOG_TACTICAL ? vec3(0.82, 1.0, 1.17) : vec3(0.88, 1.0, 1.12);
    return mix(mix(vec3(dot(color, LUMA)), color, keep) * coolness, color, f.sight);
}
#endif
