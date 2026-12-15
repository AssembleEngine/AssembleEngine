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
layout(location = 3) in vec4 inWake;
layout(location = 0) out vec4 outColor;
layout(location = 1) out vec4 outGlow;

void main() {
    float d = texelFetch(AE_PROGRAM_IMAGE(0), ivec2(gl_FragCoord.xy), 0).r;
    float scene = d > 0.0 ? u.camPos.w / d : 1e30;
    float soft = clamp((scene - 1.0 / gl_FragCoord.w) + 0.5, 0.0, 1.0);
    float streaks = 0.6 + 0.8 * noise1(inPlace.x * 0.12 + inEdges.w, 0x5bu);
    float ends = smoothstep(0.0, 3.0, inPlace.x) * smoothstep(0.0, 1.5, inEdges.z - inPlace.x);
    float bright = mix(inEdges.x, inEdges.y, inPlace.y) * streaks * ends * soft;
    vec3 tint = inGlow.rgb;
    // The most the wake's noise can make of it.
    float fade = (1.0 - inWake.w) * (1.0 - inWake.w);
    if (faint(tint * bright * (inWake.w > 0.0 ? 2.3 * 1.5 * fade : 1.0), vec3(0.0), 0.0)) discard;
    if (inWake.w > 0.0) {
        // Anchor the eddies in the air across strip boundaries. The hotter
        // strands persist as the surrounding haze disperses.
        float age = inWake.w;
        vec3 q = inWake.xyz * 0.32 - vec3(0.0, age * age, 0.0);
        vec2 swirl = noise3(q, uint(inEdges.w));
        vec2 fine = noise3(q * 2.7 + swirl.xyx, uint(inEdges.w) ^ 0x613u);
        // Stretch the bright wisps along the old beam. Their phase
        // varies continuously over the whole wake, even through a turn.
        float phase = age * 4.5 + 0.5 * swirl.y + 0.12 * fine.x;
        float ridge = abs(fract(phase) - 0.5);
        float width = 0.09 + 0.15 * age;
        float wisps = exp(-ridge * ridge / (width * width));
        float haze = smoothstep(0.05, 0.9, swirl.x + 0.3 * fine.y - age);
        bright *= (0.45 + haze * (0.6 + 1.25 * wisps)) * fade;
        tint *= mix(vec3(1.5, 1.4, 1.0), vec3(0.8, 0.4, 0.85), age);
    }
    outColor = vec4(tint * bright, 0.0);
    outGlow = outColor * 0.1;
#ifdef EFFECT_OIT
    if (smokeAt(uvec2(gl_FragCoord.xy), uvec2(textureSize(AE_PROGRAM_IMAGE(0), 0)))) {
        submitEffect(1.0 / gl_FragCoord.w, outColor, outGlow.rgb);
    } else if (strength(outColor.rgb, outGlow.rgb, 0.0) <= FAINT) {
        discard;
    }
#endif
}
