// NVIDIA Image Scaling's passes in the tail (src/scaling/mod.rs), shared by
// nis.comp (NVScaler: the display at the internal size to the output's) and
// nis_sharpen.comp (NVSharpen: the display at the output's size, sharpened).
// The includer defines NIS_SCALER (1 or 0) and NIS_BLOCK_HEIGHT (the SDK's
// choice for NVIDIA GPUs: 24 for the scaler, 32 for the sharpener).
//
// The display is linear light in paper-white units in SDR and HDR alike, so
// NIS runs in its linear HDR mode for both: its luma is
// sqrt(Y) * kHDRCompressionFactor, which assumes 1.0 = 80 nits. The factor is
// scaled by sqrt(paper white / 80) (1 in SDR), which equals scaling the input
// by paper white / 80 and the output back. The output is not clamped: HDR
// highlights above paper white pass.
//
// Bindings: the global set (bindless.glsl). The handle table holds the
// input's sampled index (0), the scaler's two filter tables' (1, 2; unused
// by the sharpener) and the output's storage index (3); the sampler is a
// linear clamp.
#ifndef AE_NIS_GLSL
#define AE_NIS_GLSL
#define AE_DECLARE_PUSH 0
#include "bindless.glsl"
#include "program.glsl"

#define NIS_GLSL 1
#define NIS_HDR_MODE 1
#define NIS_BLOCK_WIDTH 32
#define NIS_THREAD_GROUP_SIZE 128

layout(std140, set = AE_BINDLESS_SET, binding = AE_UNIFORM_BLOCKS) uniform Nis {
    float kDetectRatio;
    float kDetectThres;
    float kMinContrastRatio;
    float kRatioNorm;

    float kContrastBoost;
    float kEps;
    float kSharpStartY;
    float kSharpScaleY;

    float kSharpStrengthMin;
    float kSharpStrengthScale;
    float kSharpLimitMin;
    float kSharpLimitScale;

    float kScaleX;
    float kScaleY;
    float kDstNormX;
    float kDstNormY;

    float kSrcNormX;
    float kSrcNormY;
    // sqrt(paper white / 80): the linear mode's luma scale.
    float lumaScale;
    float pad;
} ae_uniforms[];

layout(rgba16f, set = AE_BINDLESS_SET, binding = AE_STORAGE_IMAGES) uniform writeonly image2D ae_nis_out[];

// The names NIS_Scaler.h reads. Its constants are globals, filled from the
// block at the start of main (a uniform block member cannot be shadowed by
// the header's own local `kEps`).
float kDetectRatio;
float kDetectThres;
float kMinContrastRatio;
float kRatioNorm;
float kContrastBoost;
float kEps;
float kSharpStartY;
float kSharpScaleY;
float kSharpStrengthMin;
float kSharpStrengthScale;
float kSharpLimitMin;
float kSharpLimitScale;
float kScaleX;
float kScaleY;
float kDstNormX;
float kDstNormY;
float kSrcNormX;
float kSrcNormY;
float lumaScale;

#define kHDRCompressionFactor (0.282842712f * lumaScale)
#define in_texture ae_images[AE_BUF(0)]
#define coef_scaler ae_images[AE_BUF(1)]
#define coef_usm ae_images[AE_BUF(2)]
#define out_texture ae_nis_out[AE_BUF(3)]
#define samplerLinearClamp ae_samplers[ae_program.samplerIndex]

#include "nis/NIS_Scaler.h"

layout(local_size_x = NIS_THREAD_GROUP_SIZE) in;
void main() {
    kDetectRatio = AE_UNIFORMS.kDetectRatio;
    kDetectThres = AE_UNIFORMS.kDetectThres;
    kMinContrastRatio = AE_UNIFORMS.kMinContrastRatio;
    kRatioNorm = AE_UNIFORMS.kRatioNorm;
    kContrastBoost = AE_UNIFORMS.kContrastBoost;
    kEps = AE_UNIFORMS.kEps;
    kSharpStartY = AE_UNIFORMS.kSharpStartY;
    kSharpScaleY = AE_UNIFORMS.kSharpScaleY;
    kSharpStrengthMin = AE_UNIFORMS.kSharpStrengthMin;
    kSharpStrengthScale = AE_UNIFORMS.kSharpStrengthScale;
    kSharpLimitMin = AE_UNIFORMS.kSharpLimitMin;
    kSharpLimitScale = AE_UNIFORMS.kSharpLimitScale;
    kScaleX = AE_UNIFORMS.kScaleX;
    kScaleY = AE_UNIFORMS.kScaleY;
    kDstNormX = AE_UNIFORMS.kDstNormX;
    kDstNormY = AE_UNIFORMS.kDstNormY;
    kSrcNormX = AE_UNIFORMS.kSrcNormX;
    kSrcNormY = AE_UNIFORMS.kSrcNormY;
    lumaScale = AE_UNIFORMS.lumaScale;
#if NIS_SCALER
    NVScaler(gl_WorkGroupID.xy, gl_LocalInvocationID.x);
#else
    NVSharpen(gl_WorkGroupID.xy, gl_LocalInvocationID.x);
#endif
}
#endif
