#version 460
// Flames on burning armour, marched as a gas that gives light and hides next
// to nothing: how bright and hot it looks is how much of it the eye looks
// through. Its noise stands in the air, so the gas is torn as the armour moves
// under it. Where the armour is in it, it is burnt black, and its hole glows.
//
// Lengths are half widths of its foot.
#include "beams.glsl"
#include "fires.glsl"
#define EFFECT_CAPTURE
#include "effects_oit.glsl"
#include "plasma_noise.glsl"
#include "march.glsl"

layout(location = 0) in vec3 inPlace;
layout(location = 1) flat in vec4 inAt;
layout(location = 2) flat in vec4 inUp;
layout(location = 3) flat in vec4 inBend;
layout(location = 4) flat in vec4 inShown;
layout(location = 5) flat in uint inSeed;
layout(location = 6) flat in vec3 inOff;
layout(location = 7) flat in vec3 inAlong;
layout(location = 0) out vec4 outColor;
layout(location = 1) out vec4 outGlow;

// The light of so much burning gas (BT.709 tints, near enough in either
// working space): deep red where it is thin, near white where it is thick.
vec3 flame(float much) {
    return vec3(1.0, 0.13, 0.006) * much + vec3(0.16, 0.15, 0.016) * much * much;
}

// Noise that stands in the air: the foot's place, wrapped where the noise
// repeats, and the way from it.
vec2 air(vec3 p, vec3 waves, vec3 flows, uint seed) {
    return noise3(mod(inAt.xyz / inAt.w * waves + flows, 256.0) + p * waves, seed);
}

// How much gas burns at `p` (from the foot, the world's axes).
float gas(vec3 p, float t, float fine, uint seed) {
    float tall = inUp.w, h = dot(p, inUp.xyz) / tall;
    if (h > 1.25 || h < -0.4) {
        return 0.0;
    }
    float up = clamp(h, 0.0, 1.0);
    vec3 q = p - inUp.xyz * (h * tall) - inBend.xyz * (4.0 * up * (1.0 - up));
    // It licks to and fro, the more the higher.
    vec2 sway = air(p, vec3(0.5), vec3(0.0, -2.6 * t, 0.0), seed) * 2.0 - 1.0;
    q.xz += sway * 0.9 * up;
    float r = length(q) / mix(1.0, 0.5, up);
    if (r > 1.6) {
        return 0.0;
    }
    // Thin sheets drawn out along the way it rises: where the noise crosses
    // its middle.
    vec2 bend = air(p, vec3(0.9, 0.55, 0.9), vec3(0.0, -4.0 * t, 0.0), seed ^ 0xa3u) * 2.0 - 1.0;
    vec2 m = air(p + vec3(bend.x, 0.0, bend.y) * 0.45, vec3(1.7, 0.6, 1.7), vec3(0.0, -5.2 * t, 0.0), seed ^ 0x1fu);
    float torn = m.x;
    if (fine > 0.0) {
        torn += fine * 0.35 * (air(p, vec3(4.1, 1.7, 4.1), vec3(0.0, -11.0 * t, 0.0), seed ^ 0x77u).x - 0.5);
    }
    float sheet = 1.0 - min(abs(2.0 * m.y - 1.0) * 2.2, 1.0);
    // The noise eats it from its edge and its top.
    float body = 0.95 - 0.75 * r * r - 0.85 * up + 2.1 * (torn - 0.5) - 1.4 * (1.0 - inBend.w);
    body = smoothstep(0.0, 0.9, body) * smoothstep(-0.4, 0.0, h);
    return body * (0.25 + 1.6 * sheet * sheet);
}

void main() {
    float wide = inAt.w, tall = inUp.w, on = inBend.w, t = inShown.y + float(inSeed & 255u);
    uint seed = scramble(inSeed);
    vec3 o = (u.camPos.xyz - inAt.xyz) / wide;
    vec3 d = inPlace - u.camPos.xyz;
    float far = length(d);
    d /= far;
    far /= wide;

    // To its box's far side, or the scene; from as far before its middle.
    float depth = texelFetch(AE_PROGRAM_IMAGE(0), ivec2(gl_FragCoord.xy), 0).r;
    float scene = depth > 0.0 ? (u.camPos.w / depth) * gl_FragCoord.w * far : 1e9;
    float detail = inShown.x;
    // The ray where it is near the line from the foot to the tip.
    vec3 up = inUp.xyz;
    float du = dot(d, up), ou = dot(o, up);
    float reach = FIRE_WIDE + length(inBend.xyz);
    vec3 dq = d - up * du, oq = o - up * ou;
    float a = max(dot(dq, dq), 1e-5), b = dot(dq, oq), c = dot(oq, oq) - reach * reach;
    float root = b * b - a * c;
    float t0 = 1.0, t1 = 0.0, mid = -dot(o - up * 0.4 * tall, d);
    if (root > 0.0) {
        root = sqrt(root);
        float da = (-0.4 * tall - ou) / (abs(du) < 1e-5 ? 1e-5 : du), db = (1.25 * tall - ou) / (abs(du) < 1e-5 ? 1e-5 : du);
        t0 = max(max((-b - root) / a, min(da, db)), 0.0);
        t1 = min(min((-b + root) / a, max(da, db)), scene);
    }
    float much = 0.0;
    if (t1 > t0) {
        March march = marchOver(mid, t0, t1, clamp(8.0 + 0.5 * detail, 8.0, 28.0));
        float fine = smoothstep(8.0, 24.0, detail);
        for (int i = march.first; i <= march.last; ++i) {
            float dt;
            vec3 p = o + d * marchAt(march, i, dt);
            if (dt > 0.0) {
                much += dt * gas(p, t, fine, seed);
            }
        }
    }
    // So many nits as the scene has them: by the exposure alone.
    float nits = exp2(-u.pixel.w) / 1.2;
    much = 2.4 * (1.0 - exp(-0.8 * much));
    vec3 light = flame(much) * 24000.0 * nits;
    float clear = 1.0 - 0.9 * (1.0 - exp(-2.2 * much));
    vec3 glow = 0.35 * light;

    // The armour in it, by the noise that turns with its joint.
    float wound = inShown.z;
    if (wound > 0.0 && scene < 1e8) {
        vec3 hit = o + d * scene;
        vec3 q = vec3(dot(hit, inOff), dot(hit, inAlong), dot(hit, cross(inOff, inAlong))) / wound;
        // A hole's rim is not round, and its soot is drawn up.
        vec2 g = noise3(q * 3.1 + 40.0, seed ^ 0x37u), k = noise3(q * 8.3 + 90.0, seed ^ 0x59u);
        float r = length(q * vec3(0.6, 1.0, 1.0)) + 0.55 * (g.x - 0.5) + 0.22 * (k.x - 0.5);
        float black = (1.0 - smoothstep(0.35, 0.95, r)) * on;
        if (black > 0.0) {
            // Hot metal: brightest in the hole's middle, and in its cracks.
            float crack = pow(1.0 - abs(2.0 * g.y - 1.0), 9.0) * (1.0 - smoothstep(0.3, 0.75, r));
            float hole = 1.0 - smoothstep(0.05, 0.34, r);
            float beat = 0.75 + 0.5 * noise3(vec3(1.7 * t, q.yz * 1.5), seed ^ 0x91u).x;
            float hot = clamp(hole + 0.7 * crack, 0.0, 1.0) * beat * on * inShown.w;
            vec3 ember = (vec3(1.0, 0.10, 0.006) + vec3(0.25, 0.32, 0.05) * hot * hot) * hot * 42000.0 * nits;
            light += clear * ember;
            glow += 0.35 * clear * ember;
            clear *= 1.0 - 0.93 * black;
        }
    }
    if (clear > 0.998 && max(light.r, light.g) < 1e-3) {
        discard;
    }
    outColor = vec4(light, 1.0 - clear);
    outGlow = vec4(glow, 0.0);
#ifdef EFFECT_OIT
    float at = min(mid - 0.6, scene);
    submitEffect(max(at, 1e-3) * wide / (far * wide * gl_FragCoord.w), outColor, outGlow.rgb);
#endif
}
