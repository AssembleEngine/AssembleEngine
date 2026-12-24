#version 460
// An order's segment or marker (orders.vert). A queue's segment is faint at
// the unit's end and bright at the command's point, the others even, with
// no rim; a marker is its colour in a dark rim, so it reads on pale and
// dark ground alike.
#include "orders.glsl"

layout(location = 0) in vec2 inAt;
layout(location = 1) flat in vec4 inColor;
layout(location = 2) flat in vec2 inShape;
layout(location = 3) flat in vec2 inRibbon;
layout(location = 0) out vec4 outColor;

void main() {
    float px = 1.0 / inShape.x;
    float body;
    float rim;
    if (inShape.y < 0.0) {
        // A segment: its line inShape.x - 1 pixels each side of its
        // middle (the ribbon is inRibbon.x each side); a fading one
        // brighter the further along it is (0 at its start).
        float r = abs(inAt.x) * inRibbon.x;
        float core = inShape.x - 1.0;
        float along = 1.0 - inAt.y / max(inRibbon.y, 1e-3);
        float ramp = inShape.y < -1.5 ? mix(0.2, 1.0, along * along) : 1.0;
        body = clamp(core + 0.5 - r, 0.0, 1.0) * ramp;
        rim = 0.0;
    } else {
        float r = length(inAt);
        rim = 1.0 - smoothstep(1.0, 1.0 + px, r);
        if (inShape.y < 0.5) {
            body = 1.0 - smoothstep(1.0 - 1.5 * px, 1.0 - 0.5 * px, r);
        } else if (inShape.y > 1.5) {
            // The attack pointer's cross-hair (tools/cursors/draw.py): a
            // ring, a dot and four ticks that close in and open, 0.84 s a
            // round.
            float wave = 0.5 - 0.5 * cos(inRibbon.x * 6.2831853 / 0.84);
            float w = max(0.065, 1.0 * px);
            vec2 q = abs(inAt);
            q = q.x > q.y ? q : q.yx;
            float from = 0.50 - 0.18 * wave;
            float ticks = length(vec2(q.x - clamp(q.x, from, from + 0.44), q.y));
            float d = min(min(abs(r - 0.60), ticks), r) - w;
            body = 1.0 - smoothstep(-0.5 * px, 0.5 * px, d);
            rim = 1.0 - smoothstep(1.5 * px, 2.5 * px, d);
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
