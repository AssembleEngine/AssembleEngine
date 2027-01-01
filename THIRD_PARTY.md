# Third-party notices

What AssembleEngine and Skirmish use from others: code, data and art, each with its licence.

- **In this file:** what is copied or ported into this repository, native libraries, the crates by licence, art
  and music, and the published work some of the code follows.
- **In a release:** each archive's `THIRD_PARTY.txt` has this file, the art's and music's licence files, and
  the licence text of every crate the programs link that carries one. `python3 tools/release/release.py notices OUT`
  writes it from `Cargo.lock`, so it follows the dependencies by itself.

| Used | Licence | Where |
|---|---|---|
| [Rust crates](#rust-crates) | mostly MIT or Apache-2.0 | the programs and the modules |
| [Symphonia](#symphonia-mpl-20) | MPL-2.0 | sound decoding |
| [SDL3](#sdl3-zlib) | Zlib | window, input, sound output |
| [RmlUi](#rmlui-mit) | MIT | the HUD |
| [meshoptimizer](#meshoptimizer-mit) | MIT | model conversion |
| [Rust's standard library, wasi-libc](#rusts-standard-library-and-wasi-libc) | MIT, Apache-2.0, BSD-2-Clause | the programs and the modules |
| [Microsoft's C++ runtime](#microsofts-c-runtime) | Microsoft's terms | the Windows archive |
| [SADIE II HRIRs](#sadie-ii-hrirs-apache-20) | Apache-2.0 | binaural sound |
| [RVO2 Library](#rvo2-library-apache-20) | Apache-2.0 | collision avoidance |
| [VkRadixSort, Embree](#vkradixsort-mit) | MIT, Apache-2.0 | particle sort |
| [NVIDIA Image Scaling](#nvidia-image-scaling-sdk-mit) | MIT | upscaling |
| [Models, textures, sounds, music](#art-sounds-and-music) | CC0, CC BY; the standard firs CC BY-SA | Skirmish, `packages/standard` |
| [Published work](#published-work) | named there | shaders and terrain |

## Rust crates

`Cargo.lock` and the locks of `games/skirmish` and `client/skirmish` name every crate and version. Most are
under MIT or Apache-2.0, or offer one of them. The others that the programs link:

| Licence | Crates |
|---|---|
| Apache-2.0 WITH LLVM-exception | Wasmtime with Cranelift, Pulley and its internal crates (from [a fork](https://github.com/AssembleEngine/wasmtime), which is changed), `regalloc2`, `target-lexicon` |
| MPL-2.0 | Symphonia (below); `option-ext`, unmodified, source: <https://github.com/soc/option-ext> |
| Unicode-3.0 | ICU4X: the `icu_*` crates, `litemap`, `potential_utf`, `tinystr`, `writeable`, `yoke`, `zerofrom`, `zerotrie`, `zerovec`; the tables in `unicode-ident` |
| BSD-3-Clause | `subtle`; `zstd`, `zstd-safe` and `zstd-sys` with Meta's Zstandard (also BSD-2-Clause); part of `encoding_rs`; `ittapi`, which also offers GPL-2.0: we use it under BSD-3-Clause |
| ISC | `libloading`, `rustls-webpki`, `untrusted`, part of `ring` |
| Zlib | `sdl3-sys`, `sdl3-src`, `foldhash`, `zlib-rs`, part of `bevy_mikktspace` |
| BSL-1.0 | `xxhash-rust` |

`ae_ecs` is this project's own, in its own repository. Its benchmarks compare it with Flecs (MIT, in its
`vendor/flecs`); nothing of Flecs is in the engine.

## Symphonia (MPL-2.0)

`ae_audio` decodes sound files with Symphonia 0.6.1: the crates `symphonia`, `symphonia-core`,
`symphonia-common`, `symphonia-format-riff`, `symphonia-format-ogg`, `symphonia-codec-pcm`,
`symphonia-codec-adpcm`, `symphonia-codec-vorbis` and `symphonia-metadata`, used unmodified.

- Copyright (c) 2019-2026 The Project Symphonia Developers.
- Licence: Mozilla Public License 2.0, <https://mozilla.org/MPL/2.0/>.
- Source: <https://github.com/pdeljanov/Symphonia> (release 0.6.1), and each crate's source on
  crates.io.

## SDL3 (Zlib)

`ae-client` uses SDL3 for its window, input and sound output, and `ae_audio` plays through it. The release
programs have it linked in, built unmodified from the `sdl3-src` crate; a build from this repository uses the
system's by default.

- Copyright (C) 1997-2026 Sam Lantinga <slouken@libsdl.org>.
- Source: <https://github.com/libsdl-org/SDL>. The crate keeps the licences of what SDL carries.

## RmlUi (MIT)

`ae_ui` builds the core library of RmlUi 6.3, unmodified, from `vendor/rmlui-6.3.tar.gz`. The archive holds
its licence, and those of the containers and the debugger's font it carries.

- Copyright (c) 2008-2014 CodePoint Ltd, Shift Technology Ltd, and contributors.
- Copyright (c) 2019-2026 The RmlUi Team, and contributors.
- Containers inside it, all MIT: robin_hood (Copyright (c) 2018-2020 Martin Ankerl) and itlib
  (Copyright (c) 2016-2019 Chobolabs Inc., Copyright (c) 2020-2023 Borislav Stanimirov).
- Source: <https://github.com/mikke89/RmlUi>.

## meshoptimizer (MIT)

The `meshopt` crate, which prepares models' triangles and levels of detail, builds meshoptimizer 1.3. The crate
has no licence file, so the library's notice is here.

- Source: <https://github.com/zeux/meshoptimizer>.

Copyright (c) 2016-2026 Arseny Kapoulkine

Permission is hereby granted, free of charge, to any person
obtaining a copy of this software and associated documentation
files (the "Software"), to deal in the Software without
restriction, including without limitation the rights to use,
copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following
conditions:

The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES
OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
OTHER DEALINGS IN THE SOFTWARE.

## Rust's standard library and wasi-libc

Every program and WebAssembly module has Rust's standard library linked in: Copyright The Rust Project
Developers, under MIT or Apache-2.0, with Unicode's tables under Unicode-3.0. The toolchain's
`share/doc/rust/COPYRIGHT-library.html` lists the crates inside it.

The modules, built for `wasm32-wasip1-threads`, also have wasi-libc linked in
(<https://github.com/WebAssembly/wasi-libc>): under Apache-2.0 WITH LLVM-exception, Apache-2.0 or MIT, with
parts of musl (MIT) and cloudlibc (BSD-2-Clause), whose notices follow.

musl:

Copyright © 2005-2020 Rich Felker, et al.

Permission is hereby granted, free of charge, to any person obtaining
a copy of this software and associated documentation files (the
"Software"), to deal in the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to
permit persons to whom the Software is furnished to do so, subject to
the following conditions:

The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

cloudlibc:

Copyright (c) 2015-2017 Nuxi (https://nuxi.nl/) and contributors.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:
1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE AUTHOR AND CONTRIBUTORS ``AS IS'' AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED.  IN NO EVENT SHALL THE AUTHOR OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS
OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY
OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF
SUCH DAMAGE.

## Microsoft's C++ runtime

The Windows archive has `msvcp140.dll`, `vcruntime140.dll` and `vcruntime140_1.dll` beside the programs:
the redistributable files of Visual Studio, unmodified, under Microsoft's licence terms.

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

## Art, sounds and music

Each has a file beside it with the authors, the pages it came from and what was changed.

| What | By | Licence | Details |
|---|---|---|---|
| Mechs | Quaternius | CC0 | [mechs](games/skirmish/content/models/mechs.LICENSE.md) |
| Monsters | Quaternius | CC0 | [monsters](games/skirmish/content/models/monsters.LICENSE.md) |
| Station, altar | Heathal, mess110 | CC0 | [buildings](games/skirmish/content/models/buildings.LICENSE.md) |
| Jet, gunship, drake, imp | Quaternius | CC0 | [aircraft](games/skirmish/content/models/aircraft.LICENSE.md) |
| Dragon | na3ee1 | CC BY 3.0 | [aircraft](games/skirmish/content/models/aircraft.LICENSE.md) |
| Drone | Adam Marc Williams | CC BY 3.0 | [aircraft](games/skirmish/content/models/aircraft.LICENSE.md) |
| Battleship | angelo raffaele Catalano | CC BY 3.0 | [naval](games/skirmish/content/models/naval.LICENSE.md) |
| Submarine | Poly by Google | CC BY 3.0 | [naval](games/skirmish/content/models/naval.LICENSE.md) |
| Crawler, galleon, shark, crab | Quaternius | CC0 | [naval](games/skirmish/content/models/naval.LICENSE.md) |
| Rocks, trees, grass | Poly Haven's artists | CC0 | [props](games/skirmish/content/models/props.LICENSE.md) |
| Wrecks | made from the models above | CC0 | [wrecks](games/skirmish/content/models/wrecks.LICENSE.md) |
| Ground textures | Poly Haven's artists | CC0 | [mars](games/skirmish/content/tilesets/mars/LICENSE.md) |
| The engine's standard firs (`packages/standard`) | Wildfire Games (0 A.D.), adapted by Beherith for Recoil | CC BY-SA 3.0: what is made from them stays under it | [standard](packages/standard/LICENSE.md) |
| Sounds | Kenney and others on OpenGameArt; the rest synthesised here | CC0 | [sounds](games/skirmish/sounds/SOURCES.md) |
| Music | Alexander Nakarada, BoxCat Games, David J. Barrios, HoliznaCC0, John Bartmann, Kevin MacLeod, Komiku, TeknoAXE, Tri-Tachyon | CC0, CC BY 4.0, CC BY 3.0 | [music](games/skirmish/content/audio/music/LICENSE.md), with the credits their authors ask for |
| Explosion scars | one painted by an artist for this project's owner, nine generated | the project's | [scars](games/skirmish/content/decals/scars/README.md) |
| Test models (not in a release) | Cesium; PixelMannen, tomkranis, AsoboStudio and scurest; Marco Hutter | CC BY 4.0, CC0 | [khronos](assets/models/khronos/README.md) |

The particles' pictures and the command pointers are drawn by scripts in `tools/`.

## Published work

Code in this repository that follows published methods, as its comments say. What is copied or ported from
someone's source has a section of its own above.

- **Terrain decal relief** (`decal_relief.glsl`, `decal_cones.comp`, `decals_relief.rs`): Bán, Valasek,
  Bálint and Vad, "Robust Cone Step Mapping", 2024, <https://doi.org/10.2312/sr.20241146>, CC BY.
  Changed: clamped edges, and every proposed jump is verified cell by cell.
- **Terrain subdivision** (`client/skirmish/src/leb.rs` and its shaders): J. Dupuy, "Concurrent Binary Trees (with
  application to longest edge bisection)", HPG 2020, and its reference libraries libcbt and libleb.
- **Sharpening** (`cas.comp`): after AMD FidelityFX CAS by Timothy Lottes (MIT).
- **Collision avoidance**: ORCA, van den Berg et al., 2011, through the RVO2 Library.
- **Specular albedo** (`lights.glsl`): the fit of Brian Karis, "Physically Based Shading on Mobile", 2014,
  after Dimitar Lazarov.
- **Hiding texture repetition** (`terrain.frag`): Inigo Quilez, "Texture repetition", technique 3.
- **Dithering** (`encode.frag`): interleaved gradient noise, Jorge Jimenez, 2014.
