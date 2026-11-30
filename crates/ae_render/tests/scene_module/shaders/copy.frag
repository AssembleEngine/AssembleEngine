#version 460
// The scene to the display, texel for texel.
#include "bindless.glsl"
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 o;
void main() {
    o = texelFetch(AE_S2D(0, 0), ivec2(gl_FragCoord.xy), 0);
}
