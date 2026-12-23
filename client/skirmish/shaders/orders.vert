#version 460
// The orders (src/orders.rs): an instance a segment, a ribbon along the
// ground cut into the draw's pieces, its width in pixels; or, in a draw of
// no pieces, a marker, a quad facing the screen.
#include "orders.glsl"

struct Item {
    vec4 a;      // a segment's ends (x, y, x, y); a marker's place, radius (pixels at 1080), shape
    vec4 color;
    vec4 b;      // a segment's width (pixels at 1080), 1 if of the line being drawn
};
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer Items { Item items[]; } ae_Items[];
#define ITEM ae_Items[AE_BUF(1)].items[(ae_program.pad & 0xFFFFFFu) + gl_InstanceIndex]

layout(location = 0) out vec2 outAt;            // a segment's: across (-1..1), metres to its end; a marker's: from its middle, of its radius
layout(location = 1) flat out vec4 outColor;
layout(location = 2) flat out vec2 outShape;    // a segment's half width in pixels, -1; a marker's radius in pixels, shape
layout(location = 3) flat out vec2 outRibbon;   // a segment's ribbon's half width in pixels, its length in metres
layout(location = 4) flat out float outLook;    // the segment's look (0 to 5)

float heightAt(vec2 p) {
    float ground = textureLod(AE_PROGRAM_IMAGE(0), (p / u.map.x + 0.5) * u.ground.zw, 0.0).r * u.ground.x + u.ground.y;
    return max(ground, u.map.y);
}

vec4 project(vec2 p) {
    return u.viewProj * vec4(p.x, heightAt(p) + LIFT, p.y, 1.0);
}

const vec4 NOWHERE = vec4(0.0, 0.0, -1.0, 1.0);

void main() {
    Item it = ITEM;
    outColor = it.color;
    uint pieces = ae_program.pad >> 24;
    if (pieces > 0u) {
        // A segment: the piece's point and the next one's (the last's the
        // one before), the ribbon across the way they go on the screen.
        uint k = uint(gl_VertexIndex) >> 1;
        float side = float(gl_VertexIndex & 1) * 2.0 - 1.0;
        float t = float(k) / float(pieces);
        float dt = (k == pieces ? -1.0 : 1.0) / float(pieces);
        vec4 here = project(mix(it.a.xy, it.a.zw, t));
        vec4 next = project(mix(it.a.xy, it.a.zw, t + dt));
        if (here.w <= 0.0 || next.w <= 0.0) {
            gl_Position = NOWHERE;
            return;
        }
        vec2 px = here.xy / here.w * 0.5 * u.screen.xy;
        vec2 along = (next.xy / next.w * 0.5 * u.screen.xy - px) * sign(dt);
        float l = length(along);
        vec2 across = l > 1e-4 ? vec2(-along.y, along.x) / l : vec2(0.0, 1.0);
        // Its line, at least a pixel, and a pixel each side for the rim;
        // the looks that draw beside the line (arrows, dots, a glow) more.
        float half_ = 0.5 * max(it.b.x * u.screen.z, 1.0) + 1.0;
        // Looks 6 and 7: the line being drawn as chevrons (2), the queues
        // solid (0) or in a glow (5).
        float look = u.look.x;
        if (look > 5.5) {
            look = it.b.y > 0.5 ? 2.0 : (look > 6.5 ? 5.0 : 0.0);
        }
        outLook = look;
        float ribbon = look > 1.5 && look < 2.5 || look > 3.5 ? max(half_ * 2.2, half_ + 2.0) : half_;
        here.xy += across * side * ribbon * 2.0 / u.screen.xy * here.w;
        gl_Position = here;
        outAt = vec2(side, (1.0 - t) * distance(it.a.xy, it.a.zw));
        outShape = vec2(half_, -1.0);
        outRibbon = vec2(ribbon, distance(it.a.xy, it.a.zw));
    } else {
        vec4 clip = project(it.a.xy);
        if (clip.w <= 0.0) {
            gl_Position = NOWHERE;
            return;
        }
        float radius = max(it.a.z * u.screen.z, 2.5);
        vec2 corner = vec2(gl_VertexIndex & 1, gl_VertexIndex >> 1) * 2.0 - 1.0;
        float reach = radius + 1.5;
        clip.xy += corner * reach * 2.0 / u.screen.xy * clip.w;
        gl_Position = clip;
        outAt = corner * reach / radius;
        outShape = vec2(radius, it.a.w);
        outRibbon = vec2(0.0);
        outLook = 0.0;
    }
}
