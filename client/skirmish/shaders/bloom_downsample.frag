#version 460
// bloom.downsample: the glow target to one texel per 4x4 of the scene, at
// a quarter of the size (RA3-graphics' first bloom pass): the mean over 8x8
// pixels, the nearer ones weighing more. The windows overlap and the weights of
// each pixel add up to the same wherever it is on the grid, so a light gives the
// bloom as much however it lies there: any other mean (the brightest, a root
// mean square) has a light's glow rise and fall as it crosses the grid.
//
// The glow holds only light sources (a glowing decal, a water glint, an
// emissive model or particle), stored at the camera's reference exposure.
// Auto-exposure's display scale joins here, before the limit, so that is
// exposure-relative, whatever the EV does: a sun glint many times the display's
// white would otherwise bloom into a large blob. It is a limit of each pixel's
// own, of its strongest channel (the colour stays). What is left of a large
// bright area is limited after the blur (bloom_blur_y.frag), not here: a limit
// of a mean would depend on the grid again.
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
#define AE_DECLARE_PUSH 0
#include "bindless.glsl"
#include "program.glsl"
layout(std140, set = AE_BINDLESS_SET, binding = AE_UNIFORM_BLOCKS) uniform Bloom {
    vec4 params; // x: the EV100 the scene was stored at, y: 1 when the graph has the exposure image
} ae_uniforms[];
// Sampled images, in the pass's order: glow 0, exposure 1.
#define b AE_UNIFORMS
#define glow AE_PROGRAM_IMAGE(0)
#define exposureTex AE_PROGRAM_IMAGE(1)

// The most of one pixel, in the display's white.
const float PIXEL_MOST = 16.0;

void main() {
    ivec2 corner = 4 * ivec2(gl_FragCoord.xy) - 2;
    ivec2 last = textureSize(glow, 0) - 1;
    float scale = 1.0;
    if (b.params.y > 0.5) {
        float ev = texelFetch(exposureTex, ivec2(0), 0).x;
        scale = clamp(exp2(b.params.x - ev), 1.0 / 256.0, 256.0);
    }
    vec3 acc = vec3(0.0);
    for (int j = 0; j < 8; ++j) {
        for (int i = 0; i < 8; ++i) {
            vec3 g = texelFetch(glow, clamp(corner + ivec2(i, j), ivec2(0), last), 0).rgb * scale;
            g *= PIXEL_MOST / max(max(g.x, max(g.y, g.z)), PIXEL_MOST);
            vec2 w = 4.0 - abs(vec2(i, j) - 3.5);
            acc += w.x * w.y * g;
        }
    }
    // (0.5, 1.5, 2.5, 3.5 and back: 16 either way.)
    color = vec4(acc / 256.0, 1.0);
}
