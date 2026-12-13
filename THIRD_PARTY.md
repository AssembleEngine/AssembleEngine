# Third-party notices

Notices for third-party code and data that the client's binaries carry, where the licence asks for
one. Crates under MIT or Apache-2.0 (the rest of `Cargo.lock`) are not listed here.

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
