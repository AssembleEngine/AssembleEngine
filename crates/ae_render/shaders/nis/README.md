# NVIDIA Image Scaling (NIS)

`NIS_Scaler.h` is `NIS/NIS_Scaler.h` from the
[NVIDIA Image Scaling SDK](https://github.com/NVIDIAGameWorks/NVIDIAImageScaling) v1.0.3,
commit `35e13ba316c98eeecf16f37eae70ce88019911f6`, under the MIT licence in `LICENSE.txt`.

Two changes, each an `#ifndef` guard so `../nis.comp` can define the name first:

- `kHDRCompressionFactor`, so the linear HDR mode's luma scales by the display's paper white at
  run time (`crate::scaling`);
- `NVCLAMP` (the output clamp), so the output is clamped to the 2x2 input texels around its
  source position instead of to 0..12.5.

The SDK's `NIS_Config.h` (C++) is not vendored. Its config function is ported to Rust in
`src/scaling/mod.rs` and its fp32 filter tables in `src/scaling/coef.rs`.
