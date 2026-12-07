#version 460
// The depth prepass's opaque surfaces (the terrain, the darts, the opaque
// models): only their visibility (visibility.glsl).
#include "visibility.glsl"

layout(location = 7) flat in uvec2 inVis;
layout(location = 0) out uvec2 outVis;

void main() {
#ifdef WIRE
    // The terrain's wireframe (`prepass_wire.frag`): a line over the
    // surface, which the terrain's shading draws.
    outVis = uvec2(inVis.x, VIS_WIRE);
#else
    outVis = inVis;
#endif
}
