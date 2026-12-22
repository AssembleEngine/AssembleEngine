// The visibility buffer's shading in compute (RESOLVE): an invocation per
// pixel of one kind, from the pixel list the classify pass wrote
// (src/visibility.rs): kind k's pixels are pixels[first .. first + count),
// with count and first at spans[4k], spans[4k + 1]. The includer defines
// SHADE_PIXELS and SHADE_SPANS (storage buffer indices), SHADE_SCENE and
// SHADE_GLOW (storage image indices: the scene and the bloom's sources).
//
// MSAA (`msaa=N`, src/visibility.rs): the visibility buffer and the depth
// have N samples, and an entry is a sample: x in bits 0..13, y in 14..27,
// the sample in 28..31. Only a pixel's distinct surfaces are listed (a
// sample whose texel an earlier sample of the pixel holds is not), and each
// is shaded at its sample's position (the standard locations). Sample 0's
// result goes to the scene and the glow; another's to SHADE_SAMPLES (a
// storage buffer index: uvec4 a sample, the colour's and the glow's halves,
// sample s at (s - 1) * width * height), which visibility_msaa_resolve.comp
// averages in. The includer defines SHADE_VISIBILITY (the MS buffer's
// sampled index) and reads the depth and the buffer at shadeSample.
#ifndef AE_VISIBILITY_SHADE_GLSL
#define AE_VISIBILITY_SHADE_GLSL
#ifdef MSAA
#extension GL_EXT_samplerless_texture_functions : require
layout(set = AE_BINDLESS_SET, binding = 0) uniform texture2DMS ae_ShadeImagesMs[];
layout(set = AE_BINDLESS_SET, binding = 0) uniform utexture2DMS ae_ShadeImagesUintMs[];
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) writeonly buffer ShadeSamples { uvec4 shadeSamples[]; } ae_ShadeSamples[];
int shadeSample; // the sample shaded

// Sample s's position in its pixel (Vulkan's standard sample locations).
vec2 shadeSampleOffset(int n, int s) {
    if (n == 2) {
        const vec2 o2[2] = vec2[](vec2(0.75, 0.75), vec2(0.25, 0.25));
        return o2[s];
    }
    if (n == 4) {
        const vec2 o4[4] = vec2[](vec2(0.375, 0.125), vec2(0.875, 0.375), vec2(0.125, 0.625), vec2(0.625, 0.875));
        return o4[s];
    }
    if (n == 8) {
        const vec2 o8[8] = vec2[](vec2(0.5625, 0.3125), vec2(0.4375, 0.6875), vec2(0.8125, 0.5625),
                                  vec2(0.3125, 0.1875), vec2(0.1875, 0.8125), vec2(0.0625, 0.4375),
                                  vec2(0.6875, 0.9375), vec2(0.9375, 0.0625));
        return o8[s];
    }
    return vec2(0.5);
}
#endif

layout(local_size_x = 64) in;

layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer ShadePixels { uint shadePixels[]; } ae_ShadePixels[];
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer ShadeSpans { uint shadeSpans[]; } ae_ShadeSpans[];
layout(rgba16f, set = AE_BINDLESS_SET, binding = AE_STORAGE_IMAGES) uniform writeonly image2D ae_ShadeScene[];
layout(r11f_g11f_b10f, set = AE_BINDLESS_SET, binding = AE_STORAGE_IMAGES) uniform writeonly image2D ae_ShadeGlow[];

ivec2 shadePixel; // the pixel shaded
vec2 shadeXY;     // its centre (gl_FragCoord.xy)
uint shadeEntry;  // its pixel list entry

// Shade the pixel (with MSAA, the sample) of pixel list entry `p`.
void shadeAt(uint p) {
    shadeEntry = p;
#ifdef MSAA
    shadePixel = ivec2(p & 0x3fffu, (p >> 14u) & 0x3fffu);
    shadeSample = int(p >> 28u);
    shadeXY = vec2(shadePixel) + shadeSampleOffset(textureSamples(ae_ShadeImagesUintMs[SHADE_VISIBILITY]), shadeSample);
#else
    shadePixel = ivec2(p & 0xffffu, p >> 16u);
    shadeXY = vec2(shadePixel) + 0.5;
#endif
}

// This invocation's pixel of kind `kind`: false past the kind's count.
bool shadeBegin(uint kind) {
    uint i = gl_GlobalInvocationID.x;
    if (i >= ae_ShadeSpans[SHADE_SPANS].shadeSpans[4u * kind]) {
        return false;
    }
    shadeAt(ae_ShadePixels[SHADE_PIXELS].shadePixels[ae_ShadeSpans[SHADE_SPANS].shadeSpans[4u * kind + 1u] + i]);
    return true;
}

void shadeEnd(vec4 color, vec4 glow) {
#ifdef MSAA
    if (shadeSample != 0) {
        uvec2 size = uvec2(imageSize(ae_ShadeScene[SHADE_SCENE]));
        uint i = (uint(shadeSample - 1) * size.y + uint(shadePixel.y)) * size.x + uint(shadePixel.x);
        ae_ShadeSamples[SHADE_SAMPLES].shadeSamples[i] =
            uvec4(packHalf2x16(color.rg), packHalf2x16(color.ba), packHalf2x16(glow.rg), packHalf2x16(glow.ba));
        return;
    }
#endif
    imageStore(ae_ShadeScene[SHADE_SCENE], shadePixel, color);
    imageStore(ae_ShadeGlow[SHADE_GLOW], shadePixel, glow);
}
#endif
