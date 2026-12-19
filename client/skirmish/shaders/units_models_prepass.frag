#version 460
// The depth prepass's alpha-masked models: the mask's test only (the base
// colour's alpha against the material's cutoff, as units_models.frag.glsl's
// MASKED), and the surface (visibility.glsl; as prepass_visibility.frag).
#define MODELS
#include "units_common.glsl"
#include "units_models.glsl"
#include "visibility.glsl"

layout(location = 1) in vec3 inNormal;
layout(location = 3) in vec4 inUv;
layout(location = 4) in vec4 inColor;
layout(location = 5) flat in uint inMaterial;
layout(location = 7) flat in uvec2 inVis;
layout(location = 0) out uvec2 outVis;

void main() {
    Material m = materials[inMaterial & 0x0fffffffu];
    float alpha = m.baseColor.a * inColor.a;
    if (m.tex.x != 0u) {
        vec2 uv = m.uvSet.x == 0u ? inUv.xy : inUv.zw;
        vec4 a = m.xform[0];
        uv = mat2(a.xy, a.zw) * uv + m.xform[1].xy;
        alpha *= texture(sampler2D(ae_images[nonuniformEXT(m.tex.x)], ae_samplers[nonuniformEXT(m.texSampler.x)]), uv).a;
    }
    if (alpha < m.emissive.w) {
        discard;
    }
    outVis = visPack(true, inVis.x, inVis.y, gl_FrontFacing || m.pbr.w > 0.0 ? inNormal : -inNormal);
}
