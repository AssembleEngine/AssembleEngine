#version 460
// A box about each bolt of plasma, its corona and its wake: the fragment
// shader looks through it along the eye's ray. Its back faces are drawn, so
// the eye may be inside. Far away it stays a few pixels wide and dims
// instead.
#include "beams.glsl"

layout(location = 0) out vec3 outPlace;       // in the world
layout(location = 1) flat out vec4 outTail;   // where its tail is (shown or not); w: its radius, metres
layout(location = 2) flat out vec4 outDir;    // to its nose; w: its length, radii
layout(location = 3) flat out vec4 outShown;  // what shows of it, from, to (radii from its tail); pixels a radius; brightness
layout(location = 4) flat out vec4 outTint;   // its colour, exposed; w: seconds flown
layout(location = 5) flat out uvec2 outLook;

const float LEAST_PIXELS = 1.6;
const float REACH = 2.0;  // the corona's, radii (bolts.frag)

void main() {
    Beam b = beams[gl_InstanceIndex + ae_program.pad];
    vec3 line = b.to.xyz - b.from.xyz;
    float shown = length(line);
    vec3 dir = shown > 1e-4 ? line / shown : vec3(0.0, 1.0, 0.0);
    float len = b.flight.y;
    vec3 tail = b.to.xyz + dir * (b.flight.z - len);
    float near = clamp(dot(u.camPos.xyz - tail, dir), 0.0, len);
    float apart = distance(u.camPos.xyz, tail + dir * near);
    float own = u.pixel.z * b.to.w;
    float px = max(u.pixel.x * apart, 1e-6);
    float radius = max(own, LEAST_PIXELS * px);

    Plasma p = u.plasmas[b.look.x - 1u];
    float from = len - b.flight.z - shown;
    float lo = max(from - b.flight.w, -2.5 * p.shape[1].z * len);
    float hi = len - b.flight.z;

    // A strip round a box.
    int i = 1 << gl_VertexIndex;
    vec3 c = vec3((0x287a & i) != 0, (0x02af & i) != 0, (0x31e3 & i) != 0);
    vec3 side = normalize(cross(dir, abs(dir.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0)));
    vec3 up = cross(side, dir);
    float ends = 0.5 * radius;
    vec3 place = tail + dir * mix(lo - ends, hi + ends, c.x)
               + (side * (2.0 * c.y - 1.0) + up * (2.0 * c.z - 1.0)) * (REACH * radius);
    gl_Position = u.viewProj * vec4(place, 1.0);
    if (shown < 1e-3) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    }
    outPlace = place;
    outTail = vec4(tail, radius);
    outDir = vec4(dir, len / radius);
    outShown = vec4(vec2(lo, hi) / radius, radius / px, max(own / radius, 0.6) * b.from.w);
    outTint = vec4(b.glow.rgb, b.flight.x);
    outLook = uvec2(b.look.x - 1u, b.look.y);
}
