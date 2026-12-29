#version 460
// A blast's ring waves (water_ring.vert): their slope and height, exact, past
// the wave filter: g, b the slope, a the height.
#include "water_source.glsl"

layout(location = 0) in vec2 offset;
layout(location = 1) flat in vec4 ring;
layout(location = 0) out vec4 color;

void main() {
    const float G = 9.81;
    float r = max(length(offset), 0.05), age = ring.x, R = ring.y;
    float k = G * age * age / (4.0 * r * r);
    float kR = k * R;
    // The lengths a blast this wide makes, and the patch can hold.
    float share = exp(-kR * kR * 0.16) * (1.0 - exp(-kR * kR * 2.2)) * exp(-pow(k * patchTexel(), 2.0) * 1.4);
    // Not as strong all round.
    float a = atan(offset.y, offset.x);
    float around = 1.0 + 0.3 * sin(3.0 * a + ring.w) + 0.2 * sin(7.0 * a + 2.3 * ring.w);
    float h = ring.z * share * around * sqrt(R / (R + 0.6 * r)) * 1.6;
    float phase = k * r;
    // d(phase)/dr = -k.
    float slope = h * k * sin(phase);
    color = vec4(0.0, slope * offset / r, h * cos(phase));
}
