#version 460
// Every model command of one pipeline in one multi-draw: the command's
// record by gl_DrawID; one instance per visible unit of its class (its
// region of the visible list), skinned by the unit's palette range and
// placed by the unit (units_place.glsl).
#define MODELS
#include "units_common.glsl"
#include "units_models.glsl"
#include "units_place.glsl"

// PREPASS (the depth prepass's variants): the position, and with
// PREPASS_MASKED what the alpha mask reads (units_models_prepass.frag).
// PULL: the visibility buffer's draws, non-indexed over the same commands
// (gl_VertexIndex is the corner's place in the index buffer, which the
// vertex reads itself): the row, the triangle (the corner / 3) and the
// normal are the surface (visibility.glsl).
#if !defined(PREPASS) || defined(PULL)
layout(location = 1) out vec3 outNormal;
#endif
#ifndef PREPASS
layout(location = 0) out vec3 outWorld;
layout(location = 2) out vec4 outTangent;
// The unit's class (its colour tints the class-colour materials).
layout(location = 8) flat out uint outClass;
#endif
#if !defined(PREPASS) || defined(PREPASS_MASKED)
layout(location = 3) out vec4 outUv;
layout(location = 4) out vec4 outColor;
layout(location = 5) flat out uint outMaterial;
#endif

#if defined(SUB) && !defined(PREPASS)
layout(location = 6) flat out float outSceneAlpha;
#endif
#ifdef PULL
layout(location = 7) flat out uvec2 outVis;
#endif
// Every variant places a vertex bit for bit as the depth prepass's
// (PREPASS) does: what draws over its depth (the wireframe, the water
// overlay) meets it exactly.
invariant gl_Position;

void main() {
    uint record = ae.words.y + uint(gl_DrawID);
    DrawRecord d = draws[record];
    // With SUB, the cull's split list: the scene's rows, or the water
    // overlay's (ae.words.x).
    uint row = drawnRow(d.visibleBase, uint(gl_InstanceIndex));
#if defined(SUB) && !defined(PREPASS)
    outSceneAlpha = rowWater(row) > 0.0 ? 0.5 : 1.0;
#endif
    Unit unit = placedUnit(row);
#ifdef PULL
    uint corner = uint(gl_VertexIndex);
    Skinned s = skinVertex(d, modelIndices[corner], poseOffset(row));
#else
    Skinned s = skinVertex(d, uint(gl_VertexIndex), poseOffset(row));
#endif
    vec3 world = place(unit, s.pos * modelClasses[d.cls].fit.x);
#if !defined(PREPASS) || defined(PULL)
    outNormal = orient(unit, s.normal);
#endif
#ifndef PREPASS
    outWorld = world;
    outTangent = objectNormals(d.material) ? unit.rot : vec4(orient(unit, s.tangent.xyz), s.tangent.w);
    outClass = unit.cls;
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
#ifdef PULL
    outVis = uvec2(row, corner / 3u);
#endif
#ifdef MIRROR
    gl_Position = u.mirrorProj * vec4(world, 1.0);
    gl_ClipDistance[0] = world.y - u.height.z;
#else
    gl_Position = u.viewProj * vec4(world, 1.0);
#endif
}
