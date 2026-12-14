#version 460
// A spark: bright and round in front, thinning and fading to its tail, its
// outline as ragged as its kind.
#include "beams.glsl"
#define EFFECT_CAPTURE
#include "effects_oit.glsl"
#include "plasma_noise.glsl"

layout(location = 0) in vec2 inPlace;
layout(location = 1) flat in vec4 inShape;
layout(location = 2) flat in vec4 inTint;
layout(location = 0) out vec4 outColor;
layout(location = 1) out vec4 outGlow;

void main() {
    float d = texelFetch(AE_PROGRAM_IMAGE(0), ivec2(gl_FragCoord.xy), 0).r;
    if (d > gl_FragCoord.z) {
        discard;
    }
    float len = inShape.x;
    float x = inPlace.x;
    // How far back from its head, 0 to 1.
    float back = len > 0.0 ? clamp((len - x) / (len + 1.0), 0.0, 1.0) : 0.0;
    float wide = mix(1.0, 0.18, back);
    float past = x > len ? x - len : x < 0.0 ? -x : 0.0;
    vec2 off = vec2(past, inPlace.y / wide);
    if (inShape.y > 0.0) {
        float n = noise1(x * 1.7 + inShape.z, 0x21u) + noise1(atan(off.y, past + 0.3) * 2.2 + inShape.z * 3.0, 0x37u) - 1.0;
        off *= 1.0 + inShape.y * 1.3 * n;
    }
    float r2 = dot(off, off);
    float body = exp(-2.8 * r2) * (1.0 - smoothstep(0.6, 1.0, r2 * 0.8)) * (1.0 - back) * (1.0 - back * 0.5);
    float shown = body * inTint.w;
    outColor = vec4(inTint.rgb * shown, min(shown * 1.6, 1.0) * 0.55);
    outGlow = vec4(inTint.rgb * (0.28 * shown), 0.0);
#ifdef EFFECT_OIT
    // Before the flare they fly out of, which is as deep as its near side.
    float far = 1.0 / gl_FragCoord.w;
    submitEffect(max(far - 4.0, 0.5 * far), outColor, outGlow.rgb);
#endif
}
