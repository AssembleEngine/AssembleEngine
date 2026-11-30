#version 460
// Red and blue from the Upload uniform, green once the State counter has
// reached the threshold (push word z).
#include "bindless.glsl"
layout(std140, set = AE_BINDLESS_SET, binding = AE_UNIFORM_BLOCKS) uniform Params {
    vec4 color;
} params[];
layout(set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer Counter {
    uint value[];
} counters[];
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 o;
void main() {
    vec4 c = params[ae.words.x].color;
    uint n = counters[ae.words.y].value[0];
    o = vec4(c.r, n >= ae.words.z ? 1.0 : 0.0, c.b, 1.0);
}
