#version 460
// A radar contact (radar_dots.vert): a bright disc in a dark rim, so it
// reads on pale cloud and dark ground alike, a little glow about it, and a
// slow ping going out where it is large enough to show one.
#include "radar_dots.glsl"

layout(location = 0) in vec2 inAt;
layout(location = 1) flat in vec3 inShown;
layout(location = 0) out vec4 outColor;

const float PERIOD = 2.6; // seconds a ping

void main() {
    float r = length(inAt);
    float px = 1.0 / inShown.x;
    float disc = 1.0 - smoothstep(0.68 - px, 0.68 + 0.5 * px, r);
    float rim = 1.0 - smoothstep(1.0 - px, 1.0 + 0.5 * px, r);
    float beat = fract(u.screen.w / PERIOD + inShown.z);
    float bright = 0.86 + 0.3 * exp(-5.0 * beat);
    float edge = 1.0 - smoothstep(1.5, 1.9, r);
    float glow = 0.16 * exp(-1.1 * r * r) * edge;
    float out_ = mix(0.8, 1.75, beat);
    float ping = exp(-pow((r - out_) / max(0.10, px), 2.0)) * (1.0 - beat) * 0.45 * smoothstep(4.5, 6.5, inShown.x) * edge;
    // Hottest in its middle.
    vec3 hot = mix(u.color.rgb, vec3(max(u.color.r, max(u.color.g, u.color.b))), 0.45 * (1.0 - smoothstep(0.0, 0.45, r)));
    vec3 light = hot * disc * bright + u.color.rgb * (glow + ping) * (1.0 - disc);
    float hides = max(disc, 0.62 * rim);
    outColor = vec4(light, max(hides, ping)) * inShown.y;
}
