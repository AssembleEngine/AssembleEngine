#version 460
// A faint sheet, fading from the beam's new edge to its old, that adds and
// hides nothing.
#include "beams.glsl"
#define EFFECT_CAPTURE
#include "effects_oit.glsl"
#include "plasma_noise.glsl"

layout(location = 0) in vec2 inPlace;
layout(location = 1) flat in vec4 inGlow;
layout(location = 2) flat in vec4 inEdges;
layout(location = 0) out vec4 outColor;
layout(location = 1) out vec4 outGlow;

void main() {
    float d = texelFetch(AE_PROGRAM_IMAGE(0), ivec2(gl_FragCoord.xy), 0).r;
    float scene = d > 0.0 ? u.camPos.w / d : 1e30;
    float soft = clamp((scene - 1.0 / gl_FragCoord.w) + 0.5, 0.0, 1.0);
    float streaks = 0.6 + 0.8 * noise1(inPlace.x * 0.12 + inEdges.w, 0x5bu);
    float ends = smoothstep(0.0, 3.0, inPlace.x) * smoothstep(0.0, 1.5, inEdges.z - inPlace.x);
    float bright = mix(inEdges.x, inEdges.y, inPlace.y) * streaks * ends * soft;
    outColor = vec4(inGlow.rgb * bright, 0.0);
    outGlow = outColor * 0.1;
#ifdef EFFECT_OIT
    submitEffect(1.0 / gl_FragCoord.w, outColor, outGlow.rgb);
#endif
}
