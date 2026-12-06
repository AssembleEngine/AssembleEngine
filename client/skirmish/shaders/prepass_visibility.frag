#version 460
// The depth prepass's opaque surfaces (the terrain, the darts, the opaque
// models): only their visibility (visibility.glsl).
#include "visibility.glsl"

layout(location = 7) flat in uvec2 inVis;
layout(location = 0) out uvec2 outVis;

void main() {
    outVis = inVis;
}
