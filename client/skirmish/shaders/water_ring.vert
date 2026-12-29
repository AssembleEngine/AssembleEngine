#version 460
// The waves a blast sends out over deep water, all in one record
// (src/wave_sources.rs): a strip round the circle, as wide as the waves reach.
//
// A push at one place (Cauchy and Poisson) makes waves whose length at `r`
// metres after `T` seconds is 8 pi r^2 / (g T^2): the long ones run ahead. A
// blast of radius R makes those from about 2 R to 14 R long.
#define VERTEX
#include "water_source.glsl"

struct Ring { vec4 atBirthRadius; vec4 heightLifePhase; };
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer Rings { Ring entries[]; } rings[];

layout(location = 0) out vec2 offset;    // from the middle, metres
layout(location = 1) flat out vec4 ring; // age, radius, height, phase

const float G = 9.81;
const int SIDES = 40;

void main() {
    Ring w = rings[ae.words.y].entries[sourceSlot()];
    float age = waterClock() - w.atBirthRadius.z, life = w.heightLifePhase.y;
    if (age <= 0.02 || age >= life) {
        gl_Position = NOWHERE;
        offset = vec2(0.0);
        ring = vec4(0.0);
        return;
    }
    float r = w.atBirthRadius.w;
    // Where the shortest and the longest of them are.
    float inner = age * sqrt(G * r / 4.0 / 3.3), outer = age * sqrt(G * r / 4.0 / 0.35) + 0.5 * r;
    int k = gl_VertexIndex / 6, v = gl_VertexIndex % 6;
    float side = float(k + int(v == 1 || v == 2 || v == 4));
    bool out_ = v == 2 || v == 4 || v == 5;
    float a = TAU * side / float(SIDES);
    // (The strip's straight sides take in the whole circle.)
    offset = vec2(cos(a), sin(a)) * (out_ ? outer / cos(0.5 * TAU / float(SIDES)) : inner);
    ring = vec4(age, r, w.heightLifePhase.x * (1.0 - smoothstep(0.35 * life, life, age)), w.heightLifePhase.z);
    gl_Position = onPatch(w.atBirthRadius.xy + offset);
}
