#version 460
// A box about each flare (src/flares.rs), its far faces: the fragment shader
// looks through it along the eye's ray. Far away it stays a few pixels wide
// and dims instead.
#include "beams.glsl"

layout(location = 0) out vec3 outPlace;       // in the world
layout(location = 1) flat out vec4 outAt;     // w: its radius as drawn, metres
layout(location = 2) flat out vec4 outAxis;   // the way it gushes; w: how much longer than wide
layout(location = 3) flat out vec4 outSide;   // across it; w: how much of its plasma is on
layout(location = 4) flat out vec4 outShown;  // pixels a radius; how bright; seconds on; its core
layout(location = 5) flat out vec4 outTint;   // its weapon's colour, exposed; w: how much it shows
layout(location = 6) flat out vec4 outLean;   // how the shot leaves the surface, across it; w: its corona
layout(location = 7) flat out uvec3 outLook;  // its burst, its seed, what it met

const float LEAST_PIXELS = 2.2;

void main() {
    Beam b = beams[gl_InstanceIndex + ae_program.pad];
    vec3 axis = b.to.xyz, side = b.side.xyz;
    if (b.look.w == MET_GROUND) {
        axis = groundNormal(b.from.xz);
        side = normalize(cross(axis, abs(axis.x) < 0.9 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 0.0, 1.0)));
    }
    vec3 up = cross(side, axis);
    float px = max(u.pixel.x * distance(u.camPos.xyz, b.from.xyz), 1e-6);
    float own = max(b.to.w, 1e-4);
    float radius = max(own, LEAST_PIXELS * px);

    int i = 1 << gl_VertexIndex;
    vec3 c = vec3((0x287a & i) != 0, (0x02af & i) != 0, (0x31e3 & i) != 0);
    vec2 far = flareFar(b.look.w, b.flight.z);
    float x = mix(far.x, far.y, c.x);
    vec3 place = b.from.xyz + (axis * x + (side * (2.0 * c.y - 1.0) + up * (2.0 * c.z - 1.0)) * FLARE_WIDE) * radius;
    gl_Position = u.viewProj * vec4(place, 1.0);
    outPlace = place;
    outAt = vec4(b.from.xyz, radius);
    outAxis = vec4(axis, b.flight.z);
    outSide = vec4(side, b.side.w);
    outShown = vec4(radius / px, b.flight.y, b.flight.x, b.flight.w);
    outTint = vec4(b.glow.rgb, b.from.w * max(own / radius, 0.5));
    vec3 bounce = reflect(b.life.xyz, axis);
    outLean = vec4(b.look.w == 0u ? vec3(0.0) : bounce - axis * dot(bounce, axis), b.life.w);
    outLook = uvec3(b.look.x - 1u, b.look.y, b.look.w);
}
