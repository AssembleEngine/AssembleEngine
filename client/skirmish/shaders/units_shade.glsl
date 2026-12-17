// The units' shading from the visibility buffer in compute (units.frag's
// and units_models.frag.glsl's RESOLVE): the buffer is image 13, the pixel
// list and its spans images 6 and 7 (storage buffer indices), the scene
// and the glow images 8 and 9 (storage image indices), the sun mask and its
// tint images 2 and 3; the draws' main is renamed resolveMain, the compute
// main calls it.
#ifndef AE_UNITS_SHADE_GLSL
#define AE_UNITS_SHADE_GLSL
#define SHADE_PIXELS AE_IMAGE(6)
#define SHADE_SPANS AE_IMAGE(7)
#define SHADE_SCENE AE_IMAGE(8)
#define SHADE_GLOW AE_IMAGE(9)
// MSAA: words.z the other samples' results (visibility_shade.glsl).
#define SHADE_SAMPLES ae.words.z
#define SHADE_VISIBILITY AE_IMAGE(13)
#include "visibility_shade.glsl"
#ifdef MSAA
#define resolveVisAt(p) texelFetch(ae_ShadeImagesUintMs[AE_IMAGE(13)], p, shadeSample)
#define resolveSize vec2(textureSize(ae_ShadeImagesUintMs[AE_IMAGE(13)]))
#else
#define resolveVisibility usampler2D(ae_images_uint[AE_IMAGE(13)], ae_samplers[AE_SAMPLER(1)])
#define resolveVisAt(p) texelFetch(resolveVisibility, p, 0)
#define resolveSize vec2(textureSize(resolveVisibility, 0))
#endif

// Image 15 is the opaque depth at the same sample as the visibility buffer.
#ifdef MSAA
#define resolveDepthAt(p) texelFetch(ae_ShadeImagesMs[AE_IMAGE(15)], p, shadeSample)
#else
#define resolveDepthAt(p) texelFetch(sampler2D(ae_images[AE_IMAGE(15)], ae_samplers[AE_SAMPLER(1)]), p, 0)
#endif
#include "sky_visibility.glsl"

// Sunlight reaching the shaded pixel past the units, `tint` past the
// particles: the sun mask's (sun_mask.comp, its blur), images 2 and 3 in
// place of the shadow map and the coloured shadows. p and n are the mask's
// to choose.
float unitSunAt(vec3 p, vec3 n, out vec3 tint) {
    tint = vec3(1.0);
    if (!UNIT_SHADOWS || u.unitShadowScale[0].w < 0.5) return 1.0;
    if (u.unitShadowAxes[0].w > 0.5) {
        tint = texelFetch(sampler2D(ae_images[AE_IMAGE(3)], ae_samplers[AE_SAMPLER(1)]), shadePixel, 0).rgb;
    }
    // The mask's lit fraction (sun_mask.glsl's texel, x).
    return uintBitsToFloat(texelFetch(usampler2D(ae_images_uint[AE_IMAGE(2)], ae_samplers[AE_SAMPLER(1)]),
                                      shadePixel, 0).x);
}
vec4 outColor;
vec4 outGlow;
#define main resolveMain
#endif
