#version 460
// MSAA (src/visibility.rs): the depth prepass's multisampled depth and
// visibility buffer, sample 0 of each, into the single-sampled pair every
// later pass reads (the sun mask, the water, the particles, the post's
// fog). A fullscreen triangle; the depth test always passes.
// Push: words.x the MS depth's, words.y the MS buffer's sampled indices.
#extension GL_EXT_samplerless_texture_functions : require
#include "bindless.glsl"

layout(set = AE_BINDLESS_SET, binding = 0) uniform texture2DMS ae_CopyDepth[];
layout(set = AE_BINDLESS_SET, binding = 0) uniform utexture2DMS ae_CopyVisibility[];

layout(location = 0) out uvec2 outVis;

void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    gl_FragDepth = texelFetch(ae_CopyDepth[ae.words.x], p, 0).r;
    outVis = texelFetch(ae_CopyVisibility[ae.words.y], p, 0).xy;
}
