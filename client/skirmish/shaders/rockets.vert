#version 460
// A small faceted model built around the nozzle-to-tip axis. One instance
// per visible rocket, no per-shot vertex uploads.
#include "beams.glsl"
layout(location = 0) out vec3 color;
layout(location = 1) out vec3 glow;

void main() {
    Beam b = beams[gl_InstanceIndex + ae_program.pad];
    vec3 axis = normalize(b.to.xyz - b.from.xyz);
    vec3 side = normalize(cross(axis, abs(axis.y) < 0.99 ? vec3(0,1,0) : vec3(1,0,0)));
    vec3 up = cross(axis, side);
    int quad = gl_VertexIndex / 6;
    int corner = int[6](0,1,2,2,1,3)[gl_VertexIndex % 6];
    int i = corner & 1, j = corner >> 1;
    float x, radius, paint;
    vec3 normal, radial;
    vec3 heat = vec3(0);
    if (quad < 50) {
        int band = quad / 10;
        float angle = 0.62831853 * float(quad % 10 + i);
        radial = cos(angle) * side + sin(angle) * up;
        // Hot disc, graphite collar, enamel, safety stripe, dark nose.
        const float along[6] = float[6](0., 0., 0.17, 0.66, 0.74, 1.);
        const float width[6] = float[6](0., 0.215, 0.29, 0.29, 0.29, 0.);
        x = along[band + j];
        radius = width[band + j];
        normal = normalize(radial * (along[band+1] - along[band]) * length(b.to.xyz - b.from.xyz)
                         - axis * (width[band+1] - width[band]));
        paint = float[5](0., 0.065, 0.58, 0.075, 0.135)[band];
        heat = b.glow.rgb * float[5](3.0, 0.18, 0., 0.28, 0.)[band];
    } else {
        // Swept fins. Reverse one face of each pair.
        float angle = 1.57079633 * float((quad - 50) / 2) + 0.785398;
        radial = cos(angle) * side + sin(angle) * up;
        if ((quad & 1) != 0) i = 1 - i;
        radius = i == 0 ? 0.205 : 0.69;
        x = i == 0 ? mix(0.06, 0.37, float(j)) : mix(-0.03, 0.095, float(j));
        normal = cross(radial, axis) * ((quad & 1) == 0 ? 1. : -1.);
        paint = 0.085;
        heat = b.glow.rgb * (0.12 * (1. - float(i)));
    }
    vec3 pos = mix(b.from.xyz, b.to.xyz, x) + radial * radius;
    gl_Position = u.viewProj * vec4(pos, 1);
    float sun = max(dot(normal, b.side.xyz), 0.);
    vec3 eye = normalize(u.camPos.xyz - pos);
    float highlight = pow(max(dot(reflect(-b.side.xyz, normal), eye), 0.), 18.);
    color = vec3((paint * (0.14 + sun) + 0.26 * highlight) * b.side.w) + heat;
    glow = heat;
}
