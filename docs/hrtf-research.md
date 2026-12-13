# HRTF research: the `hrtf` crate 0.10.0, the HRIR data, the DSP (2026-12-12)

The fact sheet behind `docs/PLAN.md` § Sound: our own mixer over SDL3, HRTF from the `hrtf` crate.

Sections 0-4 are the first round, written when IRCAM's `IRC_1002_C` was the candidate set. The
user rejected IRCAM's set on 2026-12-12 (its licence requests a written acknowledgment sent to
IRCAM for a commercial product, a future obligation) and chose SADIE II with a converter of our
own. Section 5, SADIE II, is the second round; where it corrects sections 0-4, the earlier line
says so. The IRCAM facts stay as background.

FACT SHEET: `hrtf` 0.10.0 for the audio design (research only; nothing built or run except two small Python scripts of mine that read a data file and evaluate a formula)

Sources downloaded (to a temporary session scratch directory, which will be cleared; re-download
from static.crates.io to re-check): the crates hrtf-0.10.0 / 0.9.0 / 0.8.1 and rustfft-6.4.1 from
static.crates.io, unpacked under /tmp/claude-1000/s/920122939414/scratchpad/hrtf_dl/ (x10/, x09/,
x08/, rfft/). The data file IRC_1002_C.bin is in
/tmp/claude-1000/s/920122939414/scratchpad/irc_bin/, and I probed it with
/tmp/claude-1000/s/920122939414/scratchpad/scripts/probe.py.
"lib.rs:N" below means hrtf-0.10.0/src/lib.rs line N.

== 0. CORRECTION FIRST: the task's API is the 0.8/0.9 API, not 0.10's ==
- 0.10.0 has **no `interpolation_steps`**. The constructor is `HrtfProcessor::new(hrir_sphere: HrirSphere, source_len: usize)` (lib.rs:844).
- `HrtfContext` 0.10 (lib.rs:806-829):
  - `source: &[T]` where T is `f32` or `(f32,f32)`. It is mono: only `.left()` is read (lib.rs:788-803). Its length must equal `source_len`, or the call panics (lib.rs:1027).
  - `output: &mut [(f32,f32)]`. Stereo tuples, **accumulated with +=** (lib.rs:973-974). Its length must be >= `source_len` (lib.rs:1028).
  - `new_sample_vector`, `prev_sample_vector: Vec3`.
  - `new_gain`, `prev_gain: f32`.
  - `history: &mut Vec<f32>`: one buffer per source, length 2*(L-1), where L is the HRIR length (lib.rs:1021-1024).
- 0.8.1/0.9.0 had a different shape: `new(sphere, interpolation_steps, block_len)`, a source of `interpolation_steps*block_len` samples, and `prev_left_samples` / `prev_right_samples` / `new_distance_gain` / `prev_distance_gain`. They lerped the sampling vector over sub-blocks (x08 lib.rs:870, 838-862, 957-1000; x09 lib.rs:906, 877-898).

== 1. The hrtf crate 0.10.0 ==
Release and activity:
- Published 2026-11-08, MIT (crates.io API). Versions: 0.9.0 on 2026-08-06, 0.8.1 on 2023-10-17, 0.8.0 on 2022-01-22.
- Repo github.com/mrDIMAS/hrtf, default branch `main`: 102 stars, 1 open issue, not archived, last push 2026-11-08 (GitHub API).
- Commits in 2026:
  - 2026-08-06: PR #11 (Otto Rottier) fixed HRIR resampling gain and length; Debug/PartialEq impls; 0.9.0.
  - 2026-09-06: PR #13 (Douglas Dwyer) moved to rubato 5; CI added, including a wasm job.
  - 2026-11-07/08: PR #15 "Fixed buzzing distortions for rapidly changing sampling vector". It rewrote the algorithm to use a crossfade, added criterion benches and made "few percent perf improvement"; this is 0.10.0. The crate's .cargo_vcs_info sha is e75ccc3d, inside that squash.
- Dependencies: rustfft 6.4.1, byteorder 1.5.0, rubato 5.0.1 with default-features=false (Cargo.toml.orig). `#![forbid(unsafe_code)]` (lib.rs:56).
- Reverse dependencies (crates.io): 6 in total.
  - None of the published ones is on 0.10: web-audio-api 1.8.0 (^0.9), fyrox-sound 1.0.1 (^0.8.0), gst-plugin-audiofx 0.15.4 (^0.8), firewheel-ircam-hrtf 0.6.0 (^0.8.1), mulciber-audio 0.4.2 (^0.9, optional), rg3d-sound (^0.7).
  - Only Fyrox master uses `hrtf = "0.10.0"` (fyrox-sound/Cargo.toml:20 on GitHub master).
  - So 0.10's API has one real-world user so far.

Breaking changes 0.8 -> 0.10:
- 0.9 kept the 0.8 API; only the rubato dependency changed (0.14 -> 3), plus the #11 fix.
- 0.10 changes:
  - `new(sphere, source_len)`.
  - Two history vectors became one `history`.
  - `*_distance_gain` became `new_gain`/`prev_gain`.
  - The per-sub-block lerp became two full convolutions plus a crossfade.
  - `HrtfSphere::sample_bilinear` is now public (lib.rs:686).
  - The README's "Known problems: buzzing" section was removed (diff of #15).

Algorithm, from the source:
- **Load** (`HrirSphere::new(reader, device_sample_rate)`, lib.rs:355; `from_file`, lib.rs:333):
  - Reads the .bin.
  - Resamples every HRIR with rubato `Async::new_sinc`, parameters: sinc_len 256, f_cutoff 0.95, oversampling 160, Cubic, BlackmanHarris2, ratio device_rate/file_rate (lib.rs:372-388).
  - The resampler runs even at the same rate (test at lib.rs:1267).
  - All points must end up the same length (lib.rs:405-410).
  - At 48 kHz the resampled length L is about 512*48000/44100 ≈ 557, but the exact value comes from rubato's `process_all_needed_output_len` (lib.rs:274). **Not verified; read `sphere.len()` at runtime.**
- **Precompute** (lib.rs:651-678): each point's HRIR is zero-padded to `pad = source_len + L - 1` (lib.rs:733) and forward-FFT'd into complex spectra. A face BSP is built for the lookup.
- **Direction lookup** (`sample_bilinear`, lib.rs:686-722):
  - The face is found by a BSP of planes through the origin (lib.rs:465-641).
  - A ray from the origin along `dir*10` is intersected with that triangle (lib.rs:189-208).
  - The **complex spectra of the 3 corners are linearly mixed with barycentric weights** (lib.rs:703-720). It is barycentric on the sphere's triangles, in the frequency domain.
  - Note (my analysis, not from the source): interpolating complex spectra mixes phase and ITD, which can comb-filter between points with different delays.
- **Convolution** (lib.rs:893-957): overlap-save.
  - The buffer is [L-1 history samples | source_len new samples], of length `pad`.
  - One forward FFT, copy, multiply by the left and right HRTF, two inverse FFTs.
  - It keeps the last `source_len` samples and scales by k = gain/pad (rustfft is unnormalised, lib.rs:1040).
  - It uses a full complex FFT on real data (no real FFT), so a real-FFT path could roughly halve the FFT work (my estimate).
- **Per call** (`process_samples`, lib.rs:1008-1047):
  - Convolves the block **twice**: once with (prev_sample_vector, prev_gain, first half of history) and once with (new_sample_vector, new_gain, second half).
  - Then crossfades linearly from prev to new over the **whole block** (lib.rs:959-978) and adds the result into `output`.
  - This happens even when prev == new, so a static source or a fixed virtual speaker pays for both convolutions.
- **Block-length constraint:**
  - Any `source_len` > 0 works (lib.rs:845). The FFT size is `source_len + L - 1`.
  - The doc says "2^N + 1 (513, 1025, 2049)" gives about 3.5x speed (lib.rs:839-843). That only produces a power-of-two FFT when L = 512: 513 + 511 = 1024, but 1025 -> 1536 and 2049 -> 2560.
  - General rule (derived): `source_len = 2^k - L + 1`. At 44.1 kHz with L = 512 that is 513 or 1537; at 48 kHz use the runtime L.
- **Latency:** no algorithmic latency beyond the block. Each call outputs the current block, convolved (lib.rs:948-956). Mixer latency is the block length.
- **Allocation in `process_samples`:**
  - The first call (or a wrong history length) allocates `history` (lib.rs:1021-1023), so pre-size it to 2*(L-1).
  - `sample_bilinear`'s `resize` is a no-op once sized (lib.rs:702, 712).
  - `mem::take` of the crossfade buffers does not allocate (lib.rs:1030).
  - The FFTs use `process_with_scratch` with pre-allocated scratch (lib.rs:931, 940, 944, 860-868).
  - So the steady state is allocation-free (by inspection, not measured).
- **Thread safety:**
  - `HrtfProcessor` holds Vecs and `Arc<dyn Fft<f32>>`, and rustfft declares `trait Fft: ... + Sync + Send` (rustfft-6.4.1/src/lib.rs:184). The processor is therefore auto Send + Sync (by inspection, not compiled).
  - `process_samples` takes `&mut self`, so use one processor per mixing thread.
  - Per-source state is only `history` plus the previous vector and gain, which the caller keeps. Fyrox uses **one processor for all sources** and keeps the history in each source (fyrox-sound/src/renderer/hrtf.rs:146-150, 220-241).
- **Memory:**
  - Each processor owns a full copy of the HRTF sphere spectra: points × 2 ears × pad × 8 bytes (Complex<f32>).
  - For IRC_1002_C (187 points) with pad = 2048 that is about 6.1 MB; with pad = 1024, about 3.1 MB (derived).
  - `Clone` copies all of it (lib.rs:756-771).
- **Hazards on the audio thread:**
  - `face_bsp.query(dir).unwrap()` can panic (lib.rs:693).
  - The length asserts can panic (lib.rs:1027-1028; also 911-912, 925, 950-951).
  - If the ray misses (zero, NaN or very long vector: `t` must be in [0, 1] after the ×10 scale, lib.rs:200 and 692), the function **silently keeps the previous HRTF**. Because the processor is shared, that HRTF belongs to the previously processed source (lib.rs:697-721).
  - Pass a unit vector and guard against zero. Fyrox falls back to (0,0,1) (fyrox-sound/src/source.rs:438-442).
- **Load bug:** the magic check uses `&&` (`magic[0] != b'H' && magic[1] != b'R' && ...`, lib.rs:358). It rejects only a file in which all four bytes differ, so in practice it accepts almost any file.
- **Other API:**
  - `HrirSphere::transform(&[f32;16])` rotates the points at load (lib.rs:431-442).
  - `points()` and `points_mut()` are exposed (lib.rs:445-452).
  - The doc says the spheres are "right-handed; for left-handed invert X" (lib.rs:344-348).

Coordinate system. The writer needs this, and part of it is unresolved:
- The builder's code: `x = cos(el)cos(az')`, `y = sin(el)`, `z = -cos(el)sin(az')` with az' = 90° + IRCAM azimuth (hrir_sphere_builder src/hrtf_builder.cpp:155-162, 180). IRCAM azimuth runs 0-180 on the left (comment at :178-179).
  - That puts front (T000) at (0,0,-1), left (T090) at (-1,0,0) and up at (0,1,0).
  - The builder's own comment says "Y up, Z forward, X right" (:157). The maths gives **-Z forward**.
- **Checked in the data** (probe.py on IRC_1002_C.bin):
  - Header: HRIR, 44100 Hz, L = 512, 187 vertices, 1110 indices.
  - The y levels are {-0.707 … 1.0}, with exactly one vertex at y = +1 and nothing below -45°. So **+Y is up** (the IRCAM grid stops at -45°).
  - The vertex at (-1,0,0) has left/right energy 37.6 and a left onset 24 samples (0.54 ms) earlier. The vertex at (+1,0,0) has ratio 0.03. So **-X is left and +X is right**.
  - Front against back (-Z against +Z) cannot be separated from the data cheaply (ratios 1.18 and 0.94). -Z = front rests on the builder's maths only.
- So the sphere frame is x right, y up, z back (front -Z), right-handed, like OpenGL eye space. `sample_bilinear` casts a ray from the origin along `dir` (lib.rs:692-698), so **`dir` must point from the head toward the source, in that frame** (derived, not run).
- **Conflict, resolved since by a run (§ 5.0): `dir` is head→source; the doc at lib.rs:815 is
  wrong.** As first written:
  - The crate doc says the vector goes "from a sound source position to a listener" (lib.rs:815).
  - Fyrox passes `listener.basis() * (listener - source)` (source.rs:436-438), with basis columns [up×look, up, look] for right-handed input or [look×up, up, look] for left-handed (listener.rs:59-67). Fyrox's scene calls `set_orientation_lh` (fyrox-impl/src/scene/sound/listener.rs:120).
  - A source→listener vector is a point reflection of listener→source; it is not a rotation. Whatever the basis, it cannot get left/right, front/back **and** up/down right all at once. Either the doc wording is loose or Fyrox's elevation is flipped. I did not resolve which.
  - Recommendation: follow the data, i.e. d = normalize(src − listener) in (right, up, −forward).
- **Pinning tests for the writer:**
  1. A source hard left gives a louder and earlier left channel.
  2. A source straight up samples the single pole vertex: a `points()` check that the vertex nearest `dir` has y ≈ 1.
  3. A source straight down clamps to the -45° ring. (IRCAM's grid; with SADIE II, straight down
     samples the -90° point, interpolated from -81°: § 5.1.)

== 2. HRIR data ==
- **Format:** only the crate's own `.bin` (`HrirSphere::new` reads only "HRIR" files; there is no SOFA or WAV loader in lib.rs).
  - Layout (builder README "File format"; lib.rs:356-427): magic "HRIR", then u32 sample_rate, length, vertex_count, index_count; then u32 indices (triangles of a convex hull); then per vertex f32 x, y, z, L×f32 left, L×f32 right. Little-endian.
  - The converter `hrir_sphere_builder` (C++, MIT, (c) 2019 Dmitry Stepanov) reads an IRCAM subject folder of WAVs, parses `_T###_P###` from the file names (:171-193), builds a convex hull with convhull_3d (:77-100) and writes the .bin (:120-148).
  - I read only lines 1-200 of hrtf_builder.cpp; `main` is unread. Any other set (SOFA or SADIE WAVs) needs **our own converter**. It is simple: the format is above, plus a convex hull with the origin inside, which the BSP requires (lib.rs:597-599).
- **One subject's size:** IRC_1002_C.bin is 772,656 bytes. Check: 20 + 4×1110 + 187×(12 + 8×512) = 772,656.
  - IRCAM LISTEN grid (from the data): 15° rings from -45° to +90°; 24 azimuths per ring up to ±45°, then 12, 6 and 1 = 187 points; 512 taps at 44.1 kHz, "C" = compensated (builder hrtf_base/IRCAM/README.md: "HRTF IRCAM Compensated database").
- **What Fyrox ships:** fyrox-sound/examples/data/IRC_1002_C.bin (772,656 bytes, GitHub tree), used in the example and the docs (fyrox-sound/src/renderer/hrtf.rs:51-56). The hrtf repo also carries benches/IRC_1002_C.bin.
- **IRCAM licence (primary source, read 2026-12-12):** the `License` attribute of IRCAM's own IRC_1002_C_44100.sofa (http://opendap.ircam.fr/download/SimpleFreeFieldHRIR/LISTEN/COMPENSATED/44100/): "Copyright (c) 2014 - 2017 IRCAM. All Rights Reserved" … "IRCAM hereby grants users permission to use materials available therein for any purpose-educational, research or commercial. However, each reproduction of any part of the materials must include the copyright notice, if it is present." Published research should acknowledge it as a courtesy; for commercial products IRCAM requests a written acknowledgment sent to IRCAM - 1, place Stravinsky 75004 PARIS FRANCE. No warranty. The libmysofa Debian copyright file says the same in short ("public and available for any use"). The MIT licence of hrir_sphere_builder covers the tool, not the converted data.
- **MIT KEMAR (second-hand, same Debian file):** "Copyright 1994 by the MIT Media Laboratory. It is provided free with no restrictions on use, provided the authors are cited when the data is used in any research or commercial application." libmysofa ships share/MIT_KEMAR_normal_pinna.sofa.
- **SADIE II: the clearly redistributable alternative, verified.**
  - Zenodo record 12092466, "SADIE II Database", version 2-2, 2024-06-18, **license apache2.0**, LICENSE.txt in the record (Zenodo API).
  - HRIRs on 22 rings plus two poles (the 15° rings and more; § 5.1 corrects "a 15°-elevation
    grid"), plus measured **Ambisonic loudspeaker layouts including Cube**, octahedron, icosahedron,
    7-design and Lebedev 26/50.
  - 44.1 kHz/16-bit, **48 kHz/24-bit** and 96 kHz WAV, plus SOFA.
  - Azimuth runs anticlockwise (left-positive) from the front, like IRCAM.
  - Per-subject HRIR SOFA zips are about 9-12 MB; the dummy-head sets D1/D2 are about 38 MB.
  - Credit required: Armstrong, Thresh, Kearney, University of York. (Superseded by § 5.1: the
    Apache-2.0 notice, York's copyright line and a reference to the dataset.)
  - hrtf cannot load it directly. It needs conversion to .bin. ~~At 48 kHz no resampling is
    needed.~~ Wrong for `hrtf`: its loader resamples even at the same rate (§ 5.0).

== 3. DSP facts for the writer (short) ==
- **Format (ambiX = ACN/SN3D):**
  - ACN = n(n+1) + m, SN3D normalisation (RFC 8486 §3.1, /tmp/claude-1000/s/920122939414/scratchpad/rfc/rfc8486.txt:143-177, which defers to the ambiX paper: Nachbar, Zotter, Deleflie, Sontacchi, "AmbiX - A Suggested Ambisonics Format", Ambisonics Symposium 2011).
  - First-order channels in order: W, Y, Z, X.
  - Encode gains for azimuth φ (0 = front, positive anticlockwise toward the left) and elevation θ (positive up): W = 1, Y = sin φ cos θ, Z = sin θ, X = cos φ cos θ. N3D = √3·SN3D at order 1 (https://en.wikipedia.org/wiki/Ambisonic_data_exchange_formats; that page is marked "under construction", so these are reconstructed values; they agree with the ambiX convention).
  - Ambisonic frame: X front, Y left, Z up, right-handed.
  - **Mapping to the hrtf frame:** hrtf (x, y, z) = (−Y_amb, Z_amb, −X_amb), i.e. hrtf x = right = −Y, y = up = Z, z = back = −X (derived).
- **Rotation, order 1:**
  - W is invariant, and (X, Y, Z) transform as a Cartesian vector, because the encode gains are the direction cosines.
  - To turn the field for the listener, apply the 3×3 world→head rotation R to [X, Y, Z] in ambisonic axis order (derived from the gains; Zotter & Frank, "Ambisonics", Springer 2019, open access, https://link.springer.com/10.1007/978-3-030-17207-7, cover rotation; exact section not checked).
- **Decode to virtual speakers:**
  - Sampling ("basic") decoder for L speakers at unit vectors v_l: s_l = (1/L)·[W + 3·g1·(X·v_x + Y·v_y + Z·v_z)], with SN3D input and v in the ambisonic frame.
    - Basic: g1 = 1. Max-rE in 3D: g1 = 1/√3 ≈ 0.577 (P1 at the largest root of P2). Max-rE in 2D: g1 = cos 45° = 0.707.
    - The formula is derived from N3D sampling plus the √3 factor. The 2D value and "arccos‖rE‖ = 45°" for 2D max-rE are confirmed in Zotter & Frank (search excerpt). The 3D value is my derivation. The general approximation g_n ≈ P_n(cos(137.9°/(N + 1.51))) is from Zotter & Frank, "All-Round Ambisonic Panning and Decoding", JAES 2012 (not fetched).
  - Layout: the cube's 8 corners (±1/√3 each axis) form a spherical 3-design, which is enough for order 1 (t ≥ 2N). For an energy-preserving pressure sum, Σ s_l = W.
    - An octagon plus 2 poles is not a t-design. A horizontal octagon alone suits a 2D decode with g1 = 0.707 and gives up elevation (my analysis).
    - SADIE II has **measured HRIRs at the Cube layout**, so the virtual speakers need no interpolation.
  - Quality: at first order with max-rE, |rE| = 0.577, i.e. about 55° of spread (3D, derived; 2D 45°). It is blurry but fine for diffuse or distant ambience; front/back confusion is common.
- **Cheaper alternative (my analysis):**
  - Decode and HRIR are both linear, so the 8 speakers collapse into 4 fixed filters per ear (one per W/Y/Z/X): h_c,ear = Σ_l D_l,c · HRIR_l,ear.
  - The cost is 4 forward FFTs plus 2 inverse FFTs per block (sum per ear in the frequency domain), against 8 × 6 = 48 FFTs through `hrtf` (which double-convolves even fixed directions).
  - That needs our own small rustfft or realfft convolver, not `hrtf`.
  - This virtual-loudspeaker / SH-domain binaural decoding is standard (e.g. Noisternig et al., AES 24th Conf. 2003; citation not fetched).
- **Stereo (speaker) decode:** two virtual cardioids at ±90°: L = 0.5·W + 0.5·Y, R = 0.5·W − 0.5·Y (SN3D, Y = left). General virtual microphone: p = (1 − α)·W + α·(u·[X, Y, Z]); α = 0.5 is a cardioid (standard, derived from the gains).
- **Equal-power pan:** L = cos(p·π/2), R = sin(p·π/2) for p in [0, 1]. L² + R² = 1, so the centre is −3 dB (standard; not fetched).
- **Air absorption:**
  - ISO 9613-1:1993 covers 50 Hz-10 kHz, −20 to +50 °C, 10-100 % RH at 1 atm, and gives an analytic α(f, T, RH) (ISO scope pages via search; the standard is behind a paywall).
  - My evaluation of the ISO formula (typed from memory, so label it **transcription unverified**; the values match the commonly quoted table) at 20 °C:
    - 50 % RH: 250 Hz 1.3, 500 Hz 2.7, 1 kHz 4.7, 2 kHz 9.9, 4 kHz 29.7, 8 kHz 105, 10 kHz 159 dB/km.
    - 70 % RH: 1 kHz 5.0, 4 kHz 23, 8 kHz 78 dB/km.
  - Cross-check, Steam Audio (Apache-2.0): gain = exp(−k·d) per band, defaults k = {0.0002, 0.0017, 0.0182} per metre for bands 0-800, 800-8000 and 8000-22000 Hz (steam-audio core/src/core/air_absorption.cpp:41, 84; bands.cpp:31-32).
    - That is 1.7 / 14.8 / 158 dB/km. The top band matches the 10 kHz ISO value.
    - At 100 m: −0.2 / −1.5 / −15.8 dB.
  - Cross-check, OpenAL Soft: drygain.HF *= AirAbsorptionGainHF^(metres × AirAbsorptionFactor), applied as a high shelf at HFReference (alc/alu.cpp:1980-1982, 1678-1688). The EFX default is 0.994 per metre, range 0.892-1.0 (include/AL/efx.h:302-304, 383-385), i.e. about 52 dB/km. The default HFReference of 5 kHz was not checked.
  - One-pole low-pass: y += a·(x − y), a = 1 − exp(−2π·fc/fs) (standard).
  - Cutoff heuristic, derived from the ISO numbers above: put fc where α(f)·d ≈ 3 dB. That gives about 4 kHz at 100 m, 2 kHz at 300 m and 0.6 kHz at 1 km. A one-pole falls at 6 dB/octave, while air's loss grows about as f² (≈ 12 dB/octave in dB per km), so the filter is approximate. Steam Audio's 3-band exp(−k·d) is the cheap, better-matched alternative.
- **Limiter:**
  - Look-ahead peak limiter: a delay line of D = 1-5 ms; gain target g = min(1, ceiling / max|x| over the look-ahead window); attack ramps over D; exponential release, 50-200 ms; ceiling around −1 dBFS.
  - The reference is Giannoulis, Massberg, Reiss, "Digital Dynamic Range Compressor Design — A Tutorial and Analysis", JAES 60(6) 2012 (not fetched; the parameter values are typical, not sourced).
  - A soft clip (tanh) after it catches residual overs.

== 4. Cost ==
- Published numbers:
  - Fyrox docs: "400-450 μs per source on Ryzen 1700", "4-5 slower than default renderer" (fyrox-sound/src/renderer/hrtf.rs:62-65). **Stale:** that text predates 0.10 (the same doc block still lists the buzzing problem that 0.10 fixed). The block length was not stated; Fyrox uses `SAMPLES_PER_CHANNEL = 2048 + 1` (fyrox-sound/src/context.rs:320) at 44.1 kHz (engine.rs:54), i.e. about 46 ms per block, which would be about 1 % of a core per source.
  - The repo's 0.10 criterion bench (benches/benches.rs: source_len 2049, IRC_1002_C, 44.1 kHz) has no published results.
- Estimate (**labelled estimate, nothing measured**):
  - Per call and source: 2 forward + 4 inverse complex FFTs of size pad, 2 barycentric mixes (2 ears × pad × 3 complex terms), and 4 complex multiplies of length pad (lib.rs:1031-1043, 931-945, 703-720).
  - With pad = 2048: about 6 × 5·N·log2 N ≈ 0.68 Mflop for the FFTs, plus about 0.13 Mflop for the rest, ≈ 0.8 Mflop per block of about 1,490 output samples at 48 kHz. That is about 26 Mflop/s per source.
  - Assuming 5-20 Gflop/s effective for rustfft on one core, that is about 0.15-0.5 % of a core per HRTF source.
  - 8 fixed virtual speakers would cost about 1.5-4 % of a core, or roughly 8× less with the 4-filter collapse above.
  - Memory traffic is about 200 KB per source per block from the interpolation reads, out of a 3-6 MB per-processor spectrum set that does not fit in L2.
  - Any real figure needs a benchmark, which needs the user's consent.

Sources not reached: IRCAM's LISTEN page (403); the ambiX paper's full text; the ISO 9613-1 tables; the Giannoulis paper. The claims that rest on them are marked above.

== 5. SADIE II as the HRIR set, and our converter (second round, 2026-12-12) ==

Research only; nothing was written in the tree. The downloads, the paper, the web pages, the
Python scripts (the prototype converter `conv.py`), the Rust probe and the generated `.bin` files
were in a session scratch directory (`/tmp/claude-1000/s/920122939414/scratchpad/`: `sadie/`,
`paper/`, `web/`, `scripts/`, `rs/`, `out/`). That directory is temporary and will be cleared;
re-download from the Zenodo record to re-check. Python ran in an isolated venv (h5py 3.16, numpy,
scipy). No timings: no benchmark consent was given.

5.0. Corrections to sections 0-4

- **"At 48 kHz no resampling is needed" is wrong for `hrtf`.** `HrirSphere::new(.., 48000)` on a
  48 kHz file keeps the length (256, 257 and 513 taps stay so; `sphere.len()`), but the rubato
  pass still runs (lib.rs:372-400). It moves every HRIR exactly one sample earlier (best match
  `loaded[i-1]` against `file[i]`, max error 4.7e-3 against a 0.169 peak). The magnitude is
  unchanged to 0.00 dB below 20 kHz and changes by at most -0.02 dB from 20 to 22 kHz; 22-24 kHz
  is cut by up to 67 dB (f_cutoff 0.95). The same for every point, so ITD and ILD are unaffected;
  not audible.
- **The ray direction, resolved by a run:** `dir` = head→source. With the converted SADIE files,
  (-1,0,0) gives a left/right energy ratio of 35.2 and onsets at taps 89 (left) and 132 (right);
  (1,0,0) gives 0.02. On IRC_1002_C, (-1,0,0) gives 41.2, and its front (0,0,-1) carries
  0.478/0.370 against back 0.112/0.126, which supports -Z = front there. The doc at lib.rs:815
  ("from a sound source position to a listener") is wrong. With our own converter the frame is our
  choice (5.3).
- **Lookup misses are frequent on hull edges** (crate behaviour, 5.2).

5.1. SADIE II, verified at primary sources

- **Record:** Zenodo 12092466, DOI 10.5281/zenodo.12092466, "SADIE II Database", version "2-2",
  published 2024-06-18, licence id `apache2.0` (the record's metadata). Creators "AudioLab,
  University of York" and Gavin Kearney; data collectors Callum Armstrong and Lewis Thresh;
  funding EPSRC EP/M001210/1. md5 of every file downloaded matched the record: LICENSE.txt
  `0ba5044c64ef53cb0189c9546081e228`, README.pdf `da0d5fea67c6aba70fba0cca4f14d643`,
  D1_HRIR_SOFA.zip `4850c1eb8e63e2d4f605edcdb4d5c883`, D2_HRIR_SOFA.zip
  `f555491d1b6b1a108bb4d26b63ad84a4`, H3_HRIR_SOFA.zip `145826ddba3db973bec5340322b27909`, D1.zip
  `468f0fce29c2f5880627c571b73e64c3`. The unpacked `D1_48K_24bit_256tap_FIR_SOFA.sofa` has md5
  `3f35de94c36d585755eef204b3ad0a56` (computed here, not in the record).
- **Licence:**
  - `LICENSE.txt` is the stock Apache License 2.0 (`diff -B -w` against
    apache.org/licenses/LICENSE-2.0.txt: no difference); its only copyright line is the
    appendix's placeholder.
  - There is no NOTICE file: none in the record's file list, none in D1.zip (full listing; it holds
    only data, scans and figures).
  - The README PDF is a changelog only (V2-2 "D2.zip file corrected"; V2-1 "Erroneous azimuth
    values corrected in HRIRs", BRIR zero-padding, BRIRs converted to SingleRoomSRIR).
  - Every SOFA file's global `License` attribute (h5dump; the same in D1, D2 and H3): "Copyright
    2018, University of York, Licensed under the Apache License, Version 2.0 …".
  - The one statement outside the Apache text is on the database page
    (https://www.york.ac.uk/sadie-project/database.html, fetched 2026-12-12): the same notice,
    "All measurements are Copyright University of York", no warranty, the right to modify, then
    "The original dataset must be referenced whenever used in original or modified form. If used
    for academic work, please cite the following Open Access journal paper DOI:
    10.3390/app8112029". It asks for a reference, not a notification or a letter.
  - **Trap:** https://www.york.ac.uk/sadie-project/ambidec.html says "This database is distributed
    free of charge under a non-commercial LICENSE". That page covers York's Ambix decoder
    configuration files (2018), not the HRIRs. The design takes none of them.
  - **Apache-2.0 § 4 for a redistributor** (LICENSE.txt lines 90-129; my reading, not legal
    advice): (a) give recipients a copy of the licence; (b) modified files carry prominent notices
    that they were changed (our `.bin` is a converted subset: say so); (c) keep the copyright and
    attribution notices ("Copyright 2018, University of York"); (d) does not apply, no NOTICE
    file. With `include_bytes!`, every shipped client binary redistributes the data, so the
    licence text, York's line and the change note ship with the game. Passive, once per
    distribution; no contact with anyone. Putting the dataset reference (the Zenodo DOI) in the
    same notices also meets the database page's "must be referenced".
- **Subjects** (SOFA `Comment`): D1 "8802 source positions. KU100 subject … KU100 built in mics";
  D2 "8802 … KEMAR subject"; H3 "2818 source positions. Human subject … Knowles FG-23329-C05".
  The paper: dummy heads at 1° resolution, 8802 measurements; humans at 5° (2818) or 10° (2114)
  (paper.txt about lines 350-357).
- **Files:** HDF5 (netCDF-4.8.1, HDF5 1.10.8), Conventions "SOFA" / "SimpleFreeFieldHRIR" 1.0,
  DataType "FIR". Each `*_HRIR_SOFA.zip` holds `*_44K_16bit_256tap`, `*_48K_24bit_256tap` and
  `*_96K_24bit_512tap` `_FIR_SOFA.sofa` (D1/D2 36,310,650 / 36,310,650 / 72,366,402 bytes; H3
  11,654,654 / 11,654,654 / 23,198,128).
  - 48K: `Data.SamplingRate` 48000; `Data.IR` f64, shape (8802, 2, 256) for D1/D2, (2818, 2, 256)
    for H3; chunked (4401,1,128), shuffle and deflate level 0. The values are exact 24-bit
    quantisations (the 48K WAV matches bit for bit). `Data.Delay` is [0,0]: the ITD is in the IRs.
  - Peaks at taps 90-140 (D1). The paper (lines 540-542): "time aligned and trimmed to 512
    samples (256 samples at 48/44.1 KHz) … at least 180 samples [at 96k] before each peak", about
    100 samples left for ITD. `Comment`: "(approx.) Linear phase HRIRs".
  - The pre-peak region is not silent: the first 64 taps hold up to -17.4 dB of an IR's energy
    (`lead.py`). Do not trim leading taps.
- **Coordinates:** `SourcePosition` (M,3), spherical, "degree, degree, metre", r = 1.2 m for all;
  `ListenerView` (1,0,0), `ListenerUp` (0,0,1); receiver 0 at y = +0.09 (left), receiver 1 at
  -0.09, so IR channel 0 = left (at az 90, el 0: energy L 1.357, R 0.036). The Zenodo description:
  "Azimuth is measured anti-clockwise (to the left) … 0° marks directly in front … Elevation …
  above (positive)". Azimuths 0-359.
- **Grid:** every ring holds the same azimuths, 400 for D1/D2 (each integer degree plus 40 layout
  azimuths), 128 for H3 (every 5° plus extra integer and layout azimuths); all IRs distinct.
  Rings at -81, ±75, ±64.8, ±60, ±54, ±45, ±35.3, ±30, ±25, ±17.5, ±15 and 0, plus single points at
  +90 and -90 (D1 = 22×400+2 = 8802; H3 = 22×128+2 = 2818). The regular set is "Twelve elevations
  … at 15° intervals between −75° and 90°" (paper line 259); 10 more rings come from the
  loudspeaker layouts (Table 3), and −81° from the stand-in for −90° (below).
  - **The bottom is not measured:** "An elevation angle of −90° could not be measured … −81° was
    measured … interpolated to approximate a measurement at −90°" (lines 323-330; Table 3's
    footnote).
  - **The cube layout is measured:** Table 3 lists "Cube" at ±35.3°; az 45/135/225/315 at el
    ±35.3 exist in D1, D2 and H3 (`an4.py`).
- **WAV alternative** (D1.zip, 116,718,629 bytes): `D1/D1_HRIR_WAV/{44K_16bit,48K_24bit,96K_24bit}/
  azi_<deg>_ele_<deg>.wav` with a decimal comma (`azi_90,0_ele_0,0.wav`); 9201 files a rate
  against 8802 SOFA positions (el 90 has 400 WAVs, one a turntable stop; whether they differ was
  not checked). Each 48K file is stereo 24-bit PCM, 256 frames, bit-identical to the SOFA IR. The
  SOFA file is the simpler input.
- **Subject choice:** the paper's conclusion (lines 1019-1023): "An overall preference for the
  measurement set of the KU100 dummy head is seen, followed closely by the the measurement set of
  the KEMAR mannequin" (a binaural jazz rendering, rated on brightness, richness, externalisation
  and preference); "81% of participants preferred the KU100 HRTFs to their own" (line 1001); on
  games (lines 1006-1009): "in gaming environments, it is understandable that accurate source
  localisation may be prioritized … designers may utilize individual measurements for games, but
  opt for more generally preferred HRTF sets (for example, that of the KU100) for entertainment".
  KU100 has no shoulders (line 964) and a flat diffuse-field response (lines 477-478); KEMAR
  peaks about 17 dB near 4 kHz before diffuse-field equalisation (line 472); all sets are
  diffuse-field equalised. Humans: 5° or 10° only, and subject movement may hurt them (lines
  969-976). Recommendation: D1 (KU100); D2 (KEMAR, with a torso) converts the same way.

5.2. The `hrtf` crate's `.bin` and its lookup (lib.rs; the builder's `src/hrtf_builder.cpp`)

- **Layout**, little-endian (lib.rs:355-427; builder `Save` :120-148): "HRIR", u32 sample_rate,
  u32 length, u32 vertex_count, u32 index_count; index_count × u32 (3 a face, no winding rule);
  per vertex f32 x, y, z, length × f32 left, length × f32 right. Size = 20 + 4·index_count +
  V·(12 + 8·length).
- **Loader:** the magic check accepts almost any file (lib.rs:358); length 0 is rejected; every
  point is resampled and must keep one length (lib.rs:405-410); the faces are not validated.
- **Hull use:** `FaceBsp` (lib.rs:470-641) assumes vertices in [-1,1] (EPS = 4·f32::EPSILON, :503)
  and the origin inside a convex hull (asserts :531-536, 598-603). `sample_bilinear` (:686-722)
  scales dir by 10 and needs t in [0,1] (:200): write unit-radius positions, pass a unit dir. A
  miss leaves the HRTF vectors as they were (the previous voice's, or point 0's in a new
  processor).
- **The builder** (MIT, (c) 2019 Dmitry Stepanov; convhull_3d and AudioFile): x = -cos e sin a,
  y = sin e, z = -cos e cos a (:155-162, 180): front (0,0,-1), left (-1,0,0), up (0,1,0). It
  parses only IRCAM's `_T###_P###` names (:171-193), so SADIE needs our own converter.
- **Lookup misses, run on `hrtf` 0.10.0** (a miss = `sample_bilinear` leaves the vector empty):
  - random unit directions: 0 of 20,000 on every file, IRC_1002_C included;
  - exact vertex directions: 8-40 per file (IRC_1002_C 10, so not a SADIE or converter defect);
  - vertices nudged by ≤1e-4 per axis: up to 1 of 1,616; by 1e-3: 0;
  - edge midpoints: 26-144 per file (about 2-9 %);
  - 0.1° sweeps of the planes y=0, x=0, z=0: 41-332 of 10,800 (ear-height sources lie on the
    0° ring's edges);
  - fixed directions: (0,0,1) missed in the 15° sets, where back is a vertex; a fresh processor
    then plays point 0's HRIR (the bottom). The 8 corners at exactly ±1/√3 and (0,0,-1) hit in
    every file.
  - Cause (read, not isolated): BSP ties on edge planes (`normal.dot(dir) > 0.0`, :626) send the
    ray to a neighbouring face, and `inside()` rejects it by more than its f32::EPSILON tolerance
    (:160-167).
  - **Workaround, run:** rotate the sphere by a small fixed angle so no hull edge lies in an axis
    plane of the listener's frame. 0.05° or 0.5° about (1,2,3) gave 0 misses on the three sweeps
    (10,800 each) and on every fixed direction, for D1 15+cube, D1 10+cube and IRC_1002_C; only
    exact rotated-vertex directions still miss. At load (`HrirSphere::transform`, lib.rs:431; how
    the probe did it) or baked into the converter's positions. 0.05° is far below localisation
    blur (the paper cites ±9°, lines 260-262). Alternative: a fallback in the crate (fork or
    upstream) that clamps the barycentrics on a miss.

5.3. The converter (prototype verified; the Rust tool not written)

- **Reading SOFA in pure Rust** (built in the probe; `cargo tree -e normal,build` shows no -sys,
  cc, cmake or bindgen crates):
  - `hdf5-reader` =0.13.0 (MIT OR Apache-2.0, 33 crates in its tree: flate2/miniz_oxide, memmap2,
    libc, ndarray, parking_lot, lru): `Hdf5File::open(..).dataset("Data.IR").read_array::<f64>()`
    and `SourcePosition` bit-identical to h5py on D1 48K; the `License` attribute reads with
    `root_group().attribute("License").read_string()`. Raw spherical positions. Recommended.
  - `sofar` =0.4.0 (MIT OR Apache-2.0, 14 crates; a libmysofa port with a NOTICE for its BSD-3
    parts): `OpenOptions::new().sample_rate(48000.0).normalized(false)` reads the IRs
    bit-identical too; the default `normalized` (true) rescales. Converts positions to Cartesian.
  - Not tested: `netcdf-reader`, `hdf5-pure`, `openjoc-sofa`; `sofa-reader` has a placeholder
    repository URL.
- **Hull, pure Rust** (built; the result loaded in `hrtf`): `chull` =0.2.4 (MIT/Apache, 2020;
  num-bigint, num-traits; exact predicates): 400 faces for 202 points (2V-4), 556 for 280, every
  vertex used; it returns rescaled vertices, so map back by nearest point. `quickhull` =0.1.0
  (MIT/Apache, 2026-09, 399 downloads) also gives 2V-4 but pulls glam 0.32 beside the workspace's
  0.30.10. scipy's qhull gave the same counts. All three load without BSP asserts, with misses of
  the same order: the hull choice does not fix the misses, the rotation does. A hand-written hull
  must handle the lat-long grid's coplanar quads (two rings at the same azimuths are concyclic; a
  brute-force triple test emits both diagonals). Recommended: `chull` plus our own checks.
- **Subsets** (measured IRs only; dummy heads have 1° azimuths):
  - "15": rings 0 and ±15 with 24 azimuths (every 15°), ±30 with 24, ±45 with 18 (every 20°), ±60
    with 12, ±75 with 6, the +90 pole and the interpolated -90 point: 194 points.
  - "15+cube": plus the 8 cube corners (az 45/135/225/315, el ±35.3): 202 points, the whole
    sphere (IRC_1002_C: 187, stopping at -45°). Converts for D2 and H3 too.
  - "10": 36/36/36/30/30/24/24/18/18/9/9 + poles + cube = 280 points (dummy heads only; H3 has no
    az 12°).
- **Taps and FFT** for a 512-sample frame (FFT = source_len + L - 1, lib.rs:733):

  | L | FFT size | Note |
  |---|---|---|
  | 256 (as measured) | 767 | 13·59 |
  | 257 (one zero appended) | 768 | 2^8·3 |
  | 513 (257 zeros appended) | 1024 | a power of two |

  The speed of 768 against 1024 was not measured (needs consent).
- **Sizes** (measured files; spectra = points × 2 × FFT × 8 bytes):

  | Set | Taps | `.bin` size | Spectra per processor |
  |---|---|---|---|
  | D1 15+cube (202 points) | 257 | 422,556 B | 2.48 MB at FFT 768 |
  | D1 15+cube (202 points) | 513 | 836,252 B | 3.31 MB at FFT 1024 |
  | D1 10+cube (280 points) | 257 | 585,732 B | — |
  | D1 10+cube (280 points) | 513 | 1,159,172 B | 4.59 MB at FFT 1024 |

  Plus LICENSE.txt (11,558 bytes) beside the file.
- **Frame and channels:** X = cos e cos a, Y = cos e sin a, Z = sin e (SOFA: X front, Y left, Z
  up); write x = -Y (right), y = Z (up), z = -X (back), the builder's frame, so the PLAN's
  mapping stays. Channel 0 → left, 1 → right; f64 → f32 is exact for these values.
- **Steps:** (1) `Data.SamplingRate` must be 48000; (2) `SourcePosition` spherical, `Comment`
  names the KU100, copy the `License` attribute into the notices; (3) the subset by exact
  (az, el) match, failing on a missing one; (4) the hull, checked: faces = 2V-4, every vertex
  used, each face's plane more than 0.9 from the origin (measured 0.9831 and 0.9877); (5) the
  rotation, optionally baked; (6) write the `.bin`; (7) self-check: load through
  `HrirSphere::new(.., 48000)` and `HrtfProcessor::new(.., 512)`, assert `len()`; (8)
  `hrtf_sphere().sample_bilinear` on the 8 corners as the mixer computes them, the guard
  (0,0,-1), the ± axes and the three plane sweeps, failing on an empty result; (9) tests: hard
  left louder and earlier on the left (prototype: 35.2, onsets 89/132), up hits the pole.
- **To commit:** `assets/hrtf/SADIE_II_D1_48k_<set>.bin`, `assets/hrtf/LICENSE` (the Apache
  text) and a NOTICE holding York's copyright line, the dataset reference (Zenodo DOI, v2-2, the
  D1 48K SOFA md5), the paper's DOI and the change note.
- **Latency:** SADIE's direct sound arrives at tap 88-89 or later at 48 kHz (about 1.85 ms; peaks
  at taps 90-140), against IRCAM's onset at about 29 taps after resampling: about 1.2 ms more pure
  delay. It cannot be trimmed safely (the pre-peak energy above).

5.4. Unverified or not done

- Whether the 400 el-90 WAVs differ.
- `netcdf-reader`, `hdf5-pure` and `openjoc-sofa`.
- FFT speed at 767, 768 and 1024, and any CPU cost (needs consent).
- The exact code path behind the edge misses (inferred from reading).
- Whether a ring stitching that is not a hull would also load.
- The licence reading is mine, not legal advice.
