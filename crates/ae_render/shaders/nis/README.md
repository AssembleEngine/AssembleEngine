# NVIDIA Image Scaling (NIS)

`NIS_Scaler.h` is `NIS/NIS_Scaler.h` from the
[NVIDIA Image Scaling SDK](https://github.com/NVIDIAGameWorks/NVIDIAImageScaling) v1.0.3,
commit `35e13ba316c98eeecf16f37eae70ce88019911f6`, under the MIT licence in `LICENSE.txt`.

One change: the `#define kHDRCompressionFactor` is wrapped in `#ifndef kHDRCompressionFactor`, so
`nis_pass.glsl` can scale the linear HDR mode's luma by the display's paper white at run time
(`crate::scaling`).

The SDK's `NIS_Config.h` (C++) is not vendored. Its config function is ported to Rust in
`src/scaling/mod.rs` and its fp32 filter tables in `src/scaling/coef.rs`.

`nis_pass.glsl` is ours, not the SDK's: it binds the header's names to the engine's bindless set
for `../nis.comp` (NVScaler) and `../nis_sharpen.comp` (NVSharpen).
