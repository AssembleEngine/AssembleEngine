#version 460
// What a turning beam leaves between where it was and where it is: the
// surface it swept (src/rays.rs `swept`).
#include "beams.glsl"

layout(location = 0) out vec2 outPlace;      // metres from the muzzle; 0 at its new edge, 1 at its old
layout(location = 1) flat out vec4 outGlow_; // its colour, exposed
layout(location = 2) flat out vec4 outEdges; // how bright at the new edge and the old; its length; its seed
layout(location = 3) out vec4 outWake; // world position and normalized age

void main() {
    Beam b = beams[gl_InstanceIndex + ae_program.pad];
    bool end = (gl_VertexIndex & 1) != 0, old = gl_VertexIndex >= 2;
    vec3 from = old ? b.side.xyz : b.from.xyz;
    vec3 to = old ? b.life.xyz : b.to.xyz;
    gl_Position = u.viewProj * vec4(end ? to : from, 1.0);
    outWake = vec4(end ? to : from, old ? b.flight.y : b.flight.x);
    float len = distance(b.from.xyz, b.to.xyz);
    outPlace = vec2(end ? len : 0.0, old ? 1.0 : 0.0);
    outGlow_ = vec4(b.glow.rgb, 0.0);
    outEdges = vec4(b.from.w, b.to.w, len, float(b.look.y & 1023u));
}
