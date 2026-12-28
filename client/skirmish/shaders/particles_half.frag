#version 460
// Sorted half-resolution particles: premultiplied "over" into the colour
// target, and their light into a second half-resolution glow target with
// the same sorted blend. The glow is decided per particle, as the
// full-resolution path decides it: an emissive puff adds its light (and
// masks the light behind it by its cover); a medium writes black and masks
// the light behind it by its coverage. The composite upsamples both, so smoke in front of a fire
// masks it by its coverage and smoke behind it does not, instead of the
// accumulated alpha hiding all of a pixel's emission. The exposure is
// applied by the composite (this target holds physical radiance).
#include "particles_common.glsl"
#include "particles_frag.glsl"

layout(location = 0) out vec4 outColor;
layout(location = 1) out vec4 outGlow;

void main() {
    float front;
    vec2 shape;
    float k = coverage(front, shape);
    if (k <= 0.0) {
        discard;
    }
    vec4 c = shaded(k, shape);
    outColor = c;
    // The bloom's light sources: only emissive particles. Smoke writes
    // black and keeps its coverage, so a puff hides the glints
    // behind it; the blend is premultiplied, so its coverage also masks
    // the light already written behind it.
    outGlow = vec4(emissive() ? c.rgb : vec3(0.0), c.a);
}
