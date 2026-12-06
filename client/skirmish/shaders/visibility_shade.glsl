// The visibility buffer's shading in compute (RESOLVE): an invocation per
// pixel of one kind, from the pixel list the classify passes wrote
// (src/visibility.rs): kind k's pixels are pixels[first .. first + count),
// with count and first at spans[4k], spans[4k + 1]. The includer defines
// SHADE_PIXELS and SHADE_SPANS (storage buffer indices), SHADE_SCENE and
// SHADE_GLOW (storage image indices: the scene and the bloom's sources).
#ifndef AE_VISIBILITY_SHADE_GLSL
#define AE_VISIBILITY_SHADE_GLSL

layout(local_size_x = 64) in;

layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer ShadePixels { uint shadePixels[]; } ae_ShadePixels[];
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer ShadeSpans { uint shadeSpans[]; } ae_ShadeSpans[];
layout(rgba16f, set = AE_BINDLESS_SET, binding = AE_STORAGE_IMAGES) uniform writeonly image2D ae_ShadeScene[];
layout(r11f_g11f_b10f, set = AE_BINDLESS_SET, binding = AE_STORAGE_IMAGES) uniform writeonly image2D ae_ShadeGlow[];

ivec2 shadePixel; // the pixel shaded
vec2 shadeXY;     // its centre (gl_FragCoord.xy)

// This invocation's pixel of kind `kind`: false past the kind's count.
bool shadeBegin(uint kind) {
    uint i = gl_GlobalInvocationID.x;
    if (i >= ae_ShadeSpans[SHADE_SPANS].shadeSpans[4u * kind]) {
        return false;
    }
    uint p = ae_ShadePixels[SHADE_PIXELS].shadePixels[ae_ShadeSpans[SHADE_SPANS].shadeSpans[4u * kind + 1u] + i];
    shadePixel = ivec2(p & 0xffffu, p >> 16u);
    shadeXY = vec2(shadePixel) + 0.5;
    return true;
}

void shadeEnd(vec4 color, vec4 glow) {
    imageStore(ae_ShadeScene[SHADE_SCENE], shadePixel, color);
    imageStore(ae_ShadeGlow[SHADE_GLOW], shadePixel, glow);
}
#endif
