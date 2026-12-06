// The units' shading from the visibility buffer in compute (units.frag's
// and units_models.frag.glsl's RESOLVE): the buffer is image 13, the pixel
// list and its spans images 6 and 7 (storage buffer indices), the scene
// and the glow images 8 and 9 (storage image indices); the draws' main is
// renamed resolveMain, the compute main calls it.
#ifndef AE_UNITS_SHADE_GLSL
#define AE_UNITS_SHADE_GLSL
#define SHADE_PIXELS AE_IMAGE(6)
#define SHADE_SPANS AE_IMAGE(7)
#define SHADE_SCENE AE_IMAGE(8)
#define SHADE_GLOW AE_IMAGE(9)
#include "visibility_shade.glsl"
#define resolveVisibility usampler2D(ae_images_uint[AE_IMAGE(13)], ae_samplers[AE_SAMPLER(1)])
vec4 outColor;
vec4 outGlow;
#define main resolveMain
#endif
