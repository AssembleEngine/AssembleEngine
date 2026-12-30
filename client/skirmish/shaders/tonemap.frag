#version 460
// post.tonemap (src/tonemap.rs): the HDR scene (linear light, stored at the
// camera's reference exposure) to the output. There is no tone curve. With
// auto-exposure the stored scene is scaled by the metered, eased EV read from
// the 1x1 exposure image before the bloom joins it (the bloom is already
// display-referred: bloom.downsample applies the same scale). The output is
// the only limit: in SDR the output's format encodes (an sRGB attachment,
// which saturates at 1). In HDR the target is the display intermediate
// (RGBA16F, paper-white units) and post.encode encodes it, clipping at the
// display's peak.
#include "gamut.glsl"
// A fullscreen program (M15 F): its block and its three sampled images are
// in the global set, reached through its handle table.
#define AE_DECLARE_PUSH 0
#include "bindless.glsl"
#include "program.glsl"

#ifdef LIGHT_STATS
#define AE_LIGHT_BASE 3
#include "lights.glsl"

// Six seven-digit fields along the bottom. Each glyph is a 3x5 bitmap.
vec3 lightStats(ivec2 px) {
    const uint glyph[10] = uint[](0x7b6fu, 0x2492u, 0x73e7u, 0x73cfu, 0x5bc9u,
                                  0x79cfu, 0x79efu, 0x7249u, 0x7befu, 0x7bcfu);
    ivec2 cell = px / 3;
    int field = cell.x / 32;
    // L (list), P (peak), I (indices), O (overflows), N and F (the view
    // depths the slices are spread over, nearest and farthest, in
    // decimetres).
    const uint labels[6] = uint[](0x4927u, 0x7be4u, 0x7497u, 0x2b6au, 0x7b6du, 0x79a4u);
    int x = cell.x % 32;
    vec3 bg = vec3(0.01);
    if (x % 4 == 3) return bg;
    uint bit = uint(14 - cell.y * 3 - x % 4);
    if (x < 4) return (labels[field] & (1u << bit)) != 0u ? vec3(0.2, 0.8, 1.0) : bg;
    x -= 4;
    uint data[6] = uint[](0u, 0u, 0u, 0u, 0u, 0u);
    if (lightsOn()) {
        vec2 by = lightSlicing.xy;
        float far = by.x * exp(float(lf.grid.z - 1u) / by.y);
        data = uint[](lightCount, peakCluster, indexCount, overflow, uint(by.x * 10.0 + 0.5), uint(far * 10.0 + 0.5));
    }
    uint v = data[field];
    for (int i = x / 4; i < 6; ++i) v /= 10u;
    if (v == 0u && x < 24) return bg;
    if ((glyph[v % 10u] & (1u << bit)) == 0u) return bg;
    return field == 3 && data[3] != 0u ? vec3(1.0, 0.1, 0.1) : vec3(1.0);
}
#endif

layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
layout(std140, set = AE_BINDLESS_SET, binding = AE_UNIFORM_BLOCKS) uniform Tonemap {
    vec4 params;   // x: bloom strength, y: 1 when the graph has a bloom,
                   // z: 1 when it has the exposure image, w: the EV100 the
                   // scene was stored at
    mat3 toOutput; // the working space to the gamut written: SDR's BT.709,
                   // or in HDR the working space itself (the identity)
    vec4 outLuma;  // xyz: the written gamut's luminance row (the compression);
                   // w: 1 when it is narrower than the working space
    vec4 grade;     // xyz: warm shift, w: split tone strength
} ae_uniforms[];
// Sampled images, in the pass's order: scene 0, bloom 1, exposure 2.
#define t AE_UNIFORMS
#define scene AE_PROGRAM_IMAGE(0)
#define bloom AE_PROGRAM_IMAGE(1)
#define exposureTex AE_PROGRAM_IMAGE(2)

void main() {
    vec3 c = max(texelFetch(scene, ivec2(gl_FragCoord.xy), 0).rgb, vec3(0.0));
    if (t.params.z > 0.5) {
        // EV100 is logarithmic: the display's exposure over the scene's is
        // 2^(scene EV - eased EV). Clamped so a garbage texel cannot blow
        // the image up or out.
        float ev = texelFetch(exposureTex, ivec2(0), 0).x;
        c *= clamp(exp2(t.params.w - ev), 1.0 / 256.0, 256.0);
    }
    // The bloom joins the scene's light (RA3's post.frag).
    if (t.params.y > 0.5) {
        c += texture(bloom, uv).rgb * t.params.x;
    }
    // Cool the shadows and warm the lights around middle grey. Subtract
    // the luma-weighted mean shift so the gain preserves luminance in
    // either working gamut. No offset, even at black.
    if (t.grade.w > 0.0) {
        vec3 weights = c * t.outLuma.xyz;
        float y = dot(weights, vec3(1.0));
        float split = smoothstep(0.025, 0.11, y) + smoothstep(0.11, 0.32, y) - 1.0;
        vec3 shift = t.grade.xyz * (split * t.grade.w);
        c *= 1.0 + shift - dot(weights, shift) / max(y, 1e-10);
    }
    // SDR's output is BT.709; a BT.2020 working space is mapped into it
    // (and out-of-gamut colour compressed) here, since SDR has no
    // post.encode. In HDR the display stays in the working space (the
    // identity) and post.encode maps it. At the default working space the
    // matrix is the identity and nothing is compressed.
    c = t.toOutput * c;
    if (t.outLuma.w > 0.5) {
        c = aeGamutCompress(c, t.outLuma.xyz);
    }
#ifdef LIGHT_STATS
    ivec2 px = ivec2(gl_FragCoord.xy) - ivec2(12, int(lf.slicing.w) - 30);
    if (all(greaterThanEqual(px, ivec2(0))) && all(lessThan(px, ivec2(576, 15)))) c = lightStats(px);
#endif
    color = vec4(c, 1.0);
}
