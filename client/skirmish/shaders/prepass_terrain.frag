#version 460
// The depth prepass's terrain: its surface (visibility.glsl), the leaf from
// the vertex stage and the ground's normal (`groundNormalAt`: the slopes
// filtered, slopes.rs). WIRE (`prepass_wire.frag`): the wireframe's line
// over the surface, which the terrain's shading draws.
#define GRAPHICS
#include "terrain_common.glsl"
#include "visibility.glsl"

layout(location = 0) in vec2 inXZ;
layout(location = 7) flat in uint inLeaf;
layout(location = 0) out uvec2 outVis;

void main() {
    outVis = visPackTerrain(inLeaf, groundNormalAt(inXZ / u.map.w));
#ifdef WIRE
    outVis.y |= VIS_WIRE;
#endif
}
