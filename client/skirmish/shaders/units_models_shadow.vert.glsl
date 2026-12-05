// The units' shadow map (src/shadow.rs) for the classes with models: every
// model command in one multi-draw per cascade (ae.words.x), one instance
// per unit of the command's class the cull found in the cascade (the
// class's region of the visible list for that cascade), skinned as
// units_models.vert. Opaque commands
// with units_models_shadow.vert + units_shadow.frag, masked ones with
// units_models_shadow_masked.vert (MASKED) + units_models_shadow_masked.frag.
#define MODELS
#include "units_common.glsl"
#include "units_models.glsl"
#include "units_dart.glsl"

#ifdef MASKED
// For the masked caster's alpha test (units_models_shadow_masked.frag):
// the uv of its base colour texture's set.
layout(location = 0) out vec2 outUv;
layout(location = 1) out float outAlpha;
layout(location = 2) flat out uint outMaterial;
#endif

void main() {
    DrawRecord d = draws[ae.words.y + uint(gl_DrawID)];
    uint row = visible[d.visibleBase + (ae.words.x + 1u) * u.counts.y + uint(gl_InstanceIndex)];
    // Only eligible rows are in the cascades' lists (units_models_cull.comp).
    Unit unit = placedUnit(row);
    // The position and skin streams alone (the masked caster adds a uv
    // and the colour's alpha).
    uint v = uint(gl_VertexIndex);
    vec3 world = place(unit, skinPosition(d, v, poseOffset(row)) * modelClasses[d.cls].fit.x);
#ifdef MASKED
    outUv = vertexUvSet(d, v, materials[d.material].uvSet.x);
    outAlpha = vertexColor(d, v).a;
    outMaterial = d.material;
#endif
    uint k = ae.words.x;
    vec3 l = vec3(dot(u.unitShadowAxes[0].xyz, world), dot(u.unitShadowAxes[1].xyz, world), dot(u.unitShadowAxes[2].xyz, world));
    gl_Position = vec4((l - u.unitShadowOrigin[k].xyz) * u.unitShadowScale[k].xyz, 1.0);
}
