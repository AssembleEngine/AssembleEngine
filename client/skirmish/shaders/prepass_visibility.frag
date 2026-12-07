#version 460
// The depth prepass's opaque models: their surface (visibility.glsl), the
// row and the triangle from the vertex stage (PULL in units_models.vert)
// and the normal interpolated.
#include "visibility.glsl"

layout(location = 1) in vec3 inNormal;
layout(location = 7) flat in uvec2 inVis;
layout(location = 0) out uvec2 outVis;

void main() {
    // Only the two-sided commands draw back faces (a double-sided
    // material's open pieces): the normal reversed (glTF), as their shading
    // reverses it (units_models.frag.glsl's inBackFace).
    outVis = visPack(true, inVis.x, inVis.y, gl_FrontFacing ? inNormal : -inNormal);
}
