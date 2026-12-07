#version 460
// One instance per visible unit (index into the instance stream from the
// cull pass); 12 vertices: a dart (units_dart.glsl), flat-shaded per face.
#include "units_common.glsl"
#include "units_dart.glsl"
#include "visibility.glsl"

// PREPASS (the depth prepass's variant): only the position and the
// surface (visibility.glsl).
#ifndef PREPASS
layout(location = 0) flat out vec3 outNormal;
layout(location = 1) flat out vec3 outColor;
layout(location = 2) out vec3 outWorld;

#ifdef SUB
layout(location = 3) flat out float outSceneAlpha;
#endif
#else
layout(location = 7) flat out uvec2 outVis;
#endif
// Every variant places a vertex bit for bit as the depth prepass's
// (PREPASS) does: what draws over its depth (the wireframe, the water
// overlay) meets it exactly.
invariant gl_Position;

void main() {
    // With SUB, the cull's split list: the scene's rows, or the water
    // overlay's (ae.words.x).
    uint row = drawnRow(0u, uint(gl_InstanceIndex));
#if defined(SUB) && !defined(PREPASS)
    outSceneAlpha = attrf(ATTR_WATER, row) > 0.0 ? 0.5 : 1.0;
#endif
    Unit unit = placedUnit(row);
    vec3 world = place(unit, CORNERS[FACES[gl_VertexIndex]]);
#ifndef PREPASS
    vec3 a, b, c;
    outNormal = dartFace(unit, uint(gl_VertexIndex) / 3u, a, b, c);
    outColor = dartColor(unit, row);
    outWorld = world;
#else
    outVis = uvec2(VIS_DART | row, uint(gl_VertexIndex));
#endif
#ifdef MIRROR
    gl_Position = u.mirrorProj * vec4(world, 1.0);
    gl_ClipDistance[0] = world.y - u.height.z;
#else
    gl_Position = u.viewProj * vec4(world, 1.0);
#endif
}
