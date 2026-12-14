#version 460
#include "beams.glsl"
#define EFFECT_CAPTURE
#include "effects_oit.glsl"

layout(location = 0) in vec3 color;
layout(location = 1) in vec3 glow;
layout(location = 0) out vec4 outColor;
layout(location = 1) out vec4 outGlow;

void main() {
    if (gl_FragCoord.z < texelFetch(AE_PROGRAM_IMAGE(0), ivec2(gl_FragCoord.xy), 0).r) discard;
    outColor = vec4(color, 1.);
    outGlow = vec4(glow, 1.);
#ifdef EFFECT_OIT
    submitEffect(1. / gl_FragCoord.w, outColor, outGlow.rgb);
#endif
}
