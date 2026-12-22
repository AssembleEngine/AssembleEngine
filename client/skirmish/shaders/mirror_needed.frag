#version 460
// Rasterize the surface against the same depth as the final water draw.
// A single passing fragment anywhere needs the reflection, including
// neighbouring texels sampled through the ripples.
#include "bindless.glsl"
layout(early_fragment_tests) in;
layout(location = 0) in vec3 inWorld;
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) buffer MirrorFlags { uint needed; uint lanes[]; } flags[];
void main() {
    // Spread contending pixels across 64x64 words. Only the first
    // writer of each word has to set the shared flag.
    uvec2 q = uvec2(gl_FragCoord.xy) & 63u;
    if (atomicOr(flags[ae.words.x].lanes[q.y * 64u + q.x], 1u) == 0u)
        atomicOr(flags[ae.words.x].needed, 1u);
}
