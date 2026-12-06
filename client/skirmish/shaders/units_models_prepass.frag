#version 460
// The depth prepass's alpha-masked models: the mask's test only (the base
// colour's alpha against the material's cutoff, as units_models.frag.glsl's
// MASKED), and with VISIBILITY the surface (visibility.glsl). The shading
// after it tests the mask again: a discarded face can tie the depth of the
// surface behind it, which EQUAL alone would let through.
#define MODELS
#include "units_common.glsl"
#include "units_models.glsl"
#include "visibility.glsl"

layout(location = 3) in vec4 inUv;
layout(location = 4) in vec4 inColor;
layout(location = 5) flat in uint inMaterial;
#ifdef VISIBILITY
layout(location = 7) flat in uvec2 inVis;
layout(location = 0) out uvec2 outVis;
#endif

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
#ifdef VISIBILITY
    outVis = inVis;
#endif
}
