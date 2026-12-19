# Third-party notices

Notices for third-party code and data that the engine's binaries and Skirmish's modules carry, where
the licence asks for one. Crates under MIT or Apache-2.0 (the rest of `Cargo.lock`) are not listed here.

## Symphonia (MPL-2.0)

`ae_audio` decodes sound files with Symphonia 0.6.1: the crates `symphonia`, `symphonia-core`,
`symphonia-common`, `symphonia-format-riff`, `symphonia-format-ogg`, `symphonia-codec-pcm`,
`symphonia-codec-adpcm`, `symphonia-codec-vorbis` and `symphonia-metadata`, used unmodified.

- Copyright (c) 2019-2026 The Project Symphonia Developers.
- Licence: Mozilla Public License 2.0, <https://mozilla.org/MPL/2.0/>.
- Source: <https://github.com/pdeljanov/Symphonia> (release 0.6.1), and each crate's source on
  crates.io.

## SADIE II HRIRs (Apache-2.0)

`ae_audio` embeds the HRIR set `assets/hrtf/SADIE_II_D1_48k_15+cube.bin`, converted from the SADIE
II Database, so every client binary carries it.

- Copyright 2018, University of York. Licensed under the Apache License, Version 2.0; the full
  text is in `assets/hrtf/LICENSE`, and `assets/hrtf/NOTICE` holds this notice beside the file.
- The original dataset: the SADIE II Database, AudioLab, University of York; Zenodo record
  12092466, DOI 10.5281/zenodo.12092466, version 2-2 (2024-06-18); subject D1 (Neumann KU100 dummy
  head), its file `D1_48K_24bit_256tap_FIR_SOFA.sofa` from `D1_HRIR_SOFA.zip`. The paper:
  Armstrong, Thresh, Murphy and Kearney, "A Perceptual Evaluation of Individual and
  Non-Individual HRTFs: A Case Study of the SADIE II Database", Applied Sciences 8(11), 2029,
  2018, DOI 10.3390/app8112029.
- Changed: converted from SADIE II D1 48K SOFA by `ae-tool hrir`: a subset of 202 directions,
  rotated by 0.05°, float32, zero-padded to 257 taps, in the `hrtf` crate's `.bin` format.

## RVO2 Library (Apache-2.0)

`crates/ae_nav/src/avoidance.rs` (the units' collision avoidance) is ported from the RVO2 Library.

- Copyright 2008 University of North Carolina at Chapel Hill. Licensed under the Apache License,
  Version 2.0; the full text is in `assets/hrtf/LICENSE`.
- Source: <https://github.com/snape/RVO2>.
- Changed: translated from C++ to Rust; the neighbour search, the share of each correction, the
  per-agent horizon and the stepping aside of standing units are this engine's own.

## VkRadixSort (MIT)

Skirmish's particle sort (`client/skirmish/shaders/particles_sort.glsl`,
`particles_sort_histogram.comp` and `particles_sort_scatter.comp`) is ported from VkRadixSort, which
is based on the GPU sort of Intel's Embree.

- Source: <https://github.com/MircoWerner/VkRadixSort>. Changed: it sorts keys only, and reads their
  count from the indirect buffer.
- Embree: Copyright 2009-2021 Intel Corporation. Licensed under the Apache License, Version 2.0;
  source: <https://github.com/embree/embree> (`kernels/rthwif/builder/gpu/sort.h`).

MIT License

Copyright (c) 2023 Mirco Werner

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## NVIDIA Image Scaling SDK (MIT)

`ae_render` carries the SDK's scaler (`crates/ae_render/shaders/nis/NIS_Scaler.h`) and its filter
tables (`crates/ae_render/src/scaling/coef.rs`), version 1.0.3.

- Source: <https://github.com/NVIDIAGameWorks/NVIDIAImageScaling>.

The MIT License(MIT)

Copyright(c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files(the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and / or sell copies of
the Software, and to permit persons to whom the Software is furnished to do so,
subject to the following conditions :

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
