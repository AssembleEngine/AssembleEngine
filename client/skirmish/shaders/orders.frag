#version 460
// An order's segment or marker (orders.vert): its colour in a dark rim, so
// it reads on pale and dark ground alike.
#include "orders.glsl"

layout(location = 0) in vec2 inAt;
layout(location = 1) flat in vec4 inColor;
layout(location = 2) flat in vec2 inShape;
layout(location = 0) out vec4 outColor;

void main() {
    // Metres a pixel along a segment (for its dashes), here where every
    // invocation takes it.
    float metres = max(length(vec2(dFdx(inAt.y), dFdy(inAt.y))), 1e-6);
    float px = 1.0 / inShape.x;
    float body;
    float rim;
    if (inShape.y < 0.0) {
        // A segment: its line inShape.x - 1 pixels each side of its
        // middle, a pixel of rim about it where it is at least 2 wide.
        float r = abs(inAt.x) * inShape.x;
        float core = inShape.x - 1.0;
        body = clamp(core + 0.5 - r, 0.0, 1.0);
        rim = clamp(core + 1.5 - r, 0.0, 1.0) * step(2.0, inShape.x);
        if (u.look.x > 0.5) {
            // Dashes flowing toward the point: DASH pixels lit in PERIOD,
            // at SPEED pixels a second (of a screen 1080 high).
            const float PERIOD = 14.0;
            const float DASH = 8.0;
            const float SPEED = 24.0;
            float s = u.screen.z;
            float d = mod(inAt.y / metres + u.screen.w * SPEED * s, PERIOD * s);
            float lit = smoothstep(0.0, 1.0, d) * (1.0 - smoothstep(DASH * s - 1.0, DASH * s, d));
            body *= lit;
            rim *= mix(0.35, 1.0, lit);
        }
    } else {
        float r = length(inAt);
        rim = 1.0 - smoothstep(1.0, 1.0 + px, r);
        if (inShape.y < 0.5) {
            body = 1.0 - smoothstep(1.0 - 1.5 * px, 1.0 - 0.5 * px, r);
        } else {
            // A ring a fifth of its radius wide, its rim on both sides.
            float w = max(0.2, 2.5 * px);
            float d = abs(r - (1.0 - 0.5 * w - px));
            body = 1.0 - smoothstep(0.5 * w - px, 0.5 * w, d);
            rim = 1.0 - smoothstep(0.5 * w, 0.5 * w + px, d);
        }
    }
    float a = inColor.a;
    vec3 light = inColor.rgb * body * a;
    float cover = max(body, 0.55 * rim) * a;
    outColor = vec4(light, cover);
}
