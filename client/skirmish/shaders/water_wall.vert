#version 460
// The water's side at the map's edge: an upright quad on each of the map's
// four sides (two triangles each, from gl_VertexIndex), from the lowest the
// ground gets to the highest the surface gets. water_wall.frag cuts it to
// the water.
#define GRAPHICS
#include "terrain_common.glsl"
#ifdef WATER_MESH
#include "water_patch.glsl"
#endif

layout(location = 0) out vec3 outWorld;
layout(location = 1) flat out vec2 outOutward; // the side's normal, off the map

const vec2 OUTWARD[4] = vec2[](vec2(0.0, -1.0), vec2(1.0, 0.0), vec2(0.0, 1.0), vec2(-1.0, 0.0));
const vec2 CORNERS[4] = vec2[](vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(1.0, 1.0), vec2(0.0, 1.0));
// x: along the side, y: up.
const vec2 QUAD[6] = vec2[](vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(1.0, 1.0), vec2(0.0, 0.0), vec2(1.0, 1.0), vec2(0.0, 1.0));

void main() {
    int side = gl_VertexIndex / 6;
    vec2 q = QUAD[gl_VertexIndex % 6];
    vec2 xz = mix(CORNERS[side], CORNERS[(side + 1) % 4], q.x) * u.map.xy * u.map.w;
    float top = u.water.x;
#ifdef WATER_MESH
    top += WAVE_BOUND;
#endif
    float bottom = min(min(u.height.y, u.height.y + u.height.x), u.water.x);
    // Room for the pixels water_wall.frag draws past the bed's edge, also
    // seen steeply from above.
    bottom -= 64.0 * distance(u.camPos.xyz, vec3(xz.x, bottom, xz.y)) / max(u.lod.y, 1.0);
    outOutward = OUTWARD[side];
    outWorld = vec3(xz.x, mix(bottom, top, q.y), xz.y);
    gl_Position = u.viewProj * vec4(outWorld, 1.0);
    // A side the eye looks into from outside the map: a little nearer, or the
    // ground's edge keeps some of its pixels (with MSAA the depth is sample
    // 0's, off the pixel's centre). Nothing stands off the map to be hidden.
    // The far sides keep their depth: hulls stand before them.
    if (dot(xz - u.camPos.xz, outOutward) < 0.0) {
        gl_Position.z *= 1.0 + 16.0 / max(u.lod.y, 1.0);
    }
}
