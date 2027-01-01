#version 460
// An icon for each group of units (src/icons.rs): a square that faces the
// screen, its size in pixels, faded in and grown as the units under it get
// as small as it is.
#include "icons.glsl"

struct Icon {
    vec2 at;
    float size;
    float alpha;
    float radius;
    uint kind;
    float selected;
    uint count;
};
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer Icons { Icon icons[]; } ae_Icons[];

layout(location = 0) out vec2 outAt;           // pixels from its middle, down
layout(location = 1) flat out vec4 outLook;    // its half size (pixels), alpha, selected part, 0
layout(location = 2) flat out uvec3 outKind;   // role, side, the count's glyphs (icons.frag)

float heightAt(vec2 p) {
    float ground = textureLod(AE_PROGRAM_IMAGE(1), (p / u.map.x + 0.5) * u.ground.zw, 0.0).r * u.ground.x + u.ground.y;
    return max(ground, u.map.y);
}

// The count in up to four glyphs, a byte each, the first lowest: digits,
// 10 'k', 11 '.'; 255: none.
uint glyphs(uint n) {
    if (n < 10u) return 0xffffff00u | n;
    if (n < 100u) return 0xffff0000u | (n / 10u) | (n % 10u) << 8;
    if (n < 1000u) return 0xff000000u | (n / 100u) | (n / 10u % 10u) << 8 | (n % 10u) << 16;
    uint k = n / 100u; // tenths of a thousand
    if (k < 100u) return (k / 10u) | 11u << 8 | (k % 10u) << 16 | 10u << 24;
    k /= 10u;
    return 0xff000000u | min(k / 10u, 9u) | (k % 10u) << 8 | 10u << 16;
}

void main() {
    Icon icon = ae_Icons[AE_BUF(2)].icons[gl_InstanceIndex];
    vec3 world = vec3(icon.at.x, heightAt(icon.at) + icon.radius + float(icon.kind >> 16) / 16.0, icon.at.y);
    float metres = u.screen.z * distance(u.eye.xyz, world);
    float role = icon.size;
    // Its units' width against a single icon's: 0 where they are fade_start
    // times as wide, 1 at fade_end (src/icons.rs, shown).
    uint shape = icon.kind & 0xffu;
    const float SCALES[10] = float[10](1.0, 1.0, 1.1, 1.3, 1.5, 1.1, 1.1, 1.0, 1.5, 1.3);
    float full = u.screen.w * SCALES[min(shape, 9u)];
    float smaller = log2(full * metres / max(2.0 * icon.radius, 1e-3));
    float span = u.look.y - u.look.z;
    float shown = FLAG(HARD) || span < 1e-4 ? step(-u.look.z, smaller) : clamp((smaller + u.look.y) / span, 0.0, 1.0);
    float eased = 1.0 - (1.0 - shown) * (1.0 - shown);
    float halfSize = 0.5 * u.screen.w * icon.size * mix(0.4, 1.0, eased);
    float alpha = shown * icon.alpha;

    vec4 clip = u.viewProj * vec4(world, 1.0);
    if (clip.w > 0.0) {
        vec2 at = clip.xy / clip.w * 0.5 + 0.5;
        if (all(greaterThan(at, vec2(0.0))) && all(lessThan(at, vec2(1.0)))) {
            float depth = texelFetch(AE_PROGRAM_IMAGE(0), ivec2(at * u.screen.xy), 0).r;
            float before = depth > 0.0 ? clip.w - u.eye.w / depth : 0.0;
            alpha *= mix(1.0, 0.4, smoothstep(15.0, 45.0, before));
        }
    }
    // The rims about it, and the count below.
    float reach = halfSize * 1.15 + 4.0;
    float below = FLAG(COUNTS) && icon.count > 1u ? 7.0 * max(1.0, round(u.screen.y / 1080.0 * 1.4)) + 2.0 : 0.0;
    vec2 corner = vec2(gl_VertexIndex & 1, gl_VertexIndex >> 1);
    vec2 pixel = mix(vec2(-max(reach, below > 0.0 ? 20.0 : 0.0), -reach), vec2(max(reach, below > 0.0 ? 20.0 : 0.0), reach + below), corner);
    outAt = pixel;
    outLook = vec4(halfSize, alpha, icon.selected, 0.0);
    outKind = uvec3(shape, icon.kind >> 8 & 0xffu, below > 0.0 ? glyphs(icon.count) : ~0u);
    clip.xy += pixel * 2.0 / u.screen.xy * clip.w;
    gl_Position = alpha > 0.004 ? clip : vec4(0.0, 0.0, -1.0, 1.0);
}
