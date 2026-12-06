#version 460
// Every model command of one pipeline in one multi-draw: the command's
// record by gl_DrawID; one instance per visible unit of its class (its
// region of the visible list), skinned by the unit's palette range and
// placed like the dart (units_dart.glsl).
#define MODELS
#include "units_common.glsl"
#include "units_models.glsl"
#include "units_dart.glsl"
#include "visibility.glsl"

// PREPASS (the depth prepass's variants): the position and the surface
// (visibility.glsl; none with PREPASS_DEPTH), and with PREPASS_MASKED what
// the alpha mask reads (units_models_prepass.frag).
#ifndef PREPASS
layout(location = 0) out vec3 outWorld;
layout(location = 1) out vec3 outNormal;
layout(location = 2) out vec4 outTangent;
#endif
#if !defined(PREPASS) || defined(PREPASS_MASKED)
layout(location = 3) out vec4 outUv;
layout(location = 4) out vec4 outColor;
layout(location = 5) flat out uint outMaterial;
#endif

#if defined(SUB) && !defined(PREPASS)
layout(location = 6) flat out float outSceneAlpha;
#endif
#if defined(PREPASS) && !defined(PREPASS_DEPTH)
layout(location = 7) flat out uvec2 outVis;
#endif
// The depth prepass (PREPASS) and the shading after it test depth EQUAL:
// their positions must be bit-identical.
invariant gl_Position;

void main() {
    uint record = ae.words.y + uint(gl_DrawID);
    DrawRecord d = draws[record];
    // With SUB, the cull's split list: the scene's rows, or the water
    // overlay's (ae.words.x).
    uint row = drawnRow(d.visibleBase, uint(gl_InstanceIndex));
#if defined(SUB) && !defined(PREPASS)
    outSceneAlpha = attrf(ATTR_WATER, row) > 0.0 ? 0.5 : 1.0;
#endif
    Unit unit = placedUnit(row);
    Skinned s = skinVertex(d, uint(gl_VertexIndex), poseOffset(row));
    vec3 world = place(unit, s.pos * modelClasses[d.cls].fit.x);
#ifndef PREPASS
    outWorld = world;
    outNormal = orient(unit, s.normal);
    outTangent = vec4(orient(unit, s.tangent.xyz), s.tangent.w);
#endif
#if !defined(PREPASS) || defined(PREPASS_MASKED)
    outUv = s.uv;
    outColor = s.color;
    // The top bit: a unit the HUD selected (never in the reflection);
    // bits 28..30: the level of detail (the tint of u.lod.y). They ride on
    // the material word to keep the vertex outputs as they were.
    uint word = d.material | (min(d.level, 7u) << 28u);
#ifdef MIRROR
    outMaterial = word;
#else
    outMaterial = word | (selectedRow(row) ? 0x80000000u : 0u);
#endif
#endif
#if defined(PREPASS) && !defined(PREPASS_DEPTH)
    outVis = uvec2(VIS_MODEL | row, (record << VIS_RECORD_SHIFT) | uint(gl_VertexIndex));
#endif
#ifdef MIRROR
    gl_Position = u.mirrorProj * vec4(world, 1.0);
    gl_ClipDistance[0] = world.y - u.height.z;
#else
    gl_Position = u.viewProj * vec4(world, 1.0);
#endif
}
