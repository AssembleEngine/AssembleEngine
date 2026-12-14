#version 460
// A box about each beam (src/rays.rs), its far faces: the fragment shader
// looks through it along the eye's ray. Far away it stays a few pixels wide
// and dims instead.
#include "beams.glsl"

layout(location = 0) out vec3 outPlace;      // in the world
layout(location = 1) flat out vec4 outFrom;  // the muzzle; w: its radius as drawn, metres
layout(location = 2) flat out vec4 outDir;   // w: its length, metres
layout(location = 3) flat out vec4 outSide;  // w: its own radius, metres
layout(location = 4) flat out vec4 outShown; // pixels a radius; how bright; seconds on; its ignition's flash
layout(location = 5) flat out vec4 outTint;  // its colour, exposed; w: how spread its sheath is
layout(location = 6) flat out vec4 outLife;
layout(location = 7) flat out uvec2 outLook;

const float LEAST_PIXELS = 1.6;

void main() {
    Beam b = beams[gl_InstanceIndex + ae_program.pad];
    Look l = u.looks[b.look.x - 1u];
    vec3 line = b.to.xyz - b.from.xyz;
    float len = length(line);
    vec3 dir = len > 1e-4 ? line / len : vec3(0.0, 1.0, 0.0);
    float near = clamp(dot(u.camPos.xyz - b.from.xyz, dir), 0.0, len);
    float apart = distance(u.camPos.xyz, b.from.xyz + dir * near);
    float own = u.pixel.z * b.to.w;
    float px = max(u.pixel.x * apart, 1e-6);
    float radius = max(own, LEAST_PIXELS * px);

    int i = 1 << gl_VertexIndex;
    vec3 c = vec3((0x287a & i) != 0, (0x02af & i) != 0, (0x31e3 & i) != 0);
    vec3 side = b.side.xyz;
    // Turn only the bounding box towards the eye. Its diagonal can
    // otherwise cost up to sqrt(2) times the cylinder's projected width.
    // The material keeps the original side so the plasma never rotates.
    vec3 normal = cross(dir, u.camPos.xyz - b.from.xyz);
    vec3 edge = dot(normal, normal) > 1e-8 ? normalize(normal) : side;
    vec3 up = cross(edge, dir);
    float reach = l.arcs.w * max(b.side.w, 1.0) * radius;
    vec3 place = b.from.xyz + dir * (len * c.x) + (edge * (2.0 * c.y - 1.0) + up * (2.0 * c.z - 1.0)) * reach;
    gl_Position = len < 1e-3 ? vec4(2.0, 2.0, 2.0, 1.0) : u.viewProj * vec4(place, 1.0);
    outPlace = place;
    outFrom = vec4(b.from.xyz, radius);
    outDir = vec4(dir, len);
    outSide = vec4(side, own);
    outShown = vec4(radius / px, max(own / radius, 0.45), b.flight.x, b.flight.y);
    outTint = vec4(b.glow.rgb, b.side.w);
    outLife = b.life;
    outLook = uvec2(b.look.x - 1u, b.look.y);
}
