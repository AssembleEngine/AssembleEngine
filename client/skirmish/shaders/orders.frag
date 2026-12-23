#version 460
// An order's segment or marker (orders.vert): its colour in a dark rim, so
// it reads on pale and dark ground alike.
#include "orders.glsl"

layout(location = 0) in vec2 inAt;
layout(location = 1) flat in vec4 inColor;
layout(location = 2) flat in vec2 inShape;
layout(location = 3) flat in vec2 inRibbon;
layout(location = 4) flat in float inLook;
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
        // middle, a pixel of rim about it where it is at least 2 wide; the
        // ribbon is inRibbon.x each side.
        float r = abs(inAt.x) * inRibbon.x;
        float core = inShape.x - 1.0;
        float s = u.screen.z;
        // Pixels to the segment's end (dashes, arrows and dots move toward
        // it), and how far along it is (0 at its start).
        float ahead = inAt.y / metres;
        float along = 1.0 - inAt.y / max(inRibbon.y, 1e-3);
        body = clamp(core + 0.5 - r, 0.0, 1.0);
        rim = clamp(core + 1.5 - r, 0.0, 1.0) * step(2.0, inShape.x);
        int look = int(inLook + 0.5);
        if (look == 1) {
            // B: dashes flowing toward the point.
            float d = mod(ahead + u.screen.w * 24.0 * s, 14.0 * s);
            float lit = smoothstep(0.0, 1.0, d) * (1.0 - smoothstep(8.0 * s - 1.0, 8.0 * s, d));
            body *= lit;
            rim *= mix(0.35, 1.0, lit);
        } else if (look == 2) {
            // C: a thin line and chevrons along it pointing to the point,
            // flowing toward it.
            float period = 22.0 * s;
            float d = mod(ahead + u.screen.w * 20.0 * s, period) - 0.5 * period;
            float w = inRibbon.x - 1.0;
            float arm = abs(d - 0.9 * (abs(inAt.x) * inRibbon.x));
            float chevron = (1.0 - smoothstep(0.8, 1.8, arm)) * step(r, w);
            float thin = clamp(0.5 + 0.5 - r, 0.0, 1.0) * 0.7;
            body = max(chevron, thin);
            rim = max((1.0 - smoothstep(1.8, 2.8, arm)) * step(r, w + 1.0), clamp(1.5 - r, 0.0, 1.0)) * step(2.0, inShape.x);
        } else if (look == 3) {
            // D: faint at the unit, bright at the point, no rim.
            float ramp = mix(0.2, 1.0, along * along);
            body *= ramp;
            rim = 0.0;
        } else if (look == 4) {
            // E: round dots, still.
            float period = 9.0 * s;
            float d = mod(ahead, period) - 0.5 * period;
            float dot_ = length(vec2(d, r));
            float radius = max(core + 0.5, 1.5);
            body = clamp(radius + 0.5 - dot_, 0.0, 1.0);
            rim = clamp(radius + 1.5 - dot_, 0.0, 1.0) * step(2.0, inShape.x);
        } else if (look == 5) {
            // F: a bright core in a soft glow, no dark rim.
            float glow = exp(-2.0 * (r / max(inRibbon.x, 1.0)) * (r / max(inRibbon.x, 1.0)) * 4.0);
            body = max(clamp(core + 0.5 - r, 0.0, 1.0), 0.45 * glow);
            rim = 0.0;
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
