//! `ae-tool hrir <sofa> <out.bin> [--taps 257|513]`: SADIE II's D1 (KU100)
//! 48 kHz SOFA file to the HRIR set `ae_audio` embeds, in the `hrtf`
//! crate's `.bin` format (docs/PLAN.md § Sound, Decoding and assets, The
//! converter).
//!
//! Three stages: [`read`] takes what the SOFA file holds (the only code
//! that touches HDF5), [`convert`] picks the subset, places the points,
//! builds the hull and writes the bytes (arrays in, no file: the unit
//! tests run it), and [`check`] loads the bytes through `hrtf` as the
//! mixer will and looks every test direction up. Beside the `.bin` the
//! tool writes `NOTICE` (York's copyright line, the dataset reference, the
//! change note); `LICENSE`, the Apache-2.0 text, is copied by hand from
//! the Zenodo record.
//!
//! The input is untrusted data: every size and index is checked before
//! use.

use anyhow::{Context, Result, bail, ensure};
use std::path::Path;

/// The rate the mixer runs at, and the only one converted.
pub const RATE: u32 = 48_000;
/// The mixer's frame (`ae_audio::FRAME`), for the self-check's processor.
const FRAME: usize = 512;
/// The turn baked into the positions, about [`AXIS`], so no hull edge lies
/// in an axis plane of the listener's frame (`hrtf`'s lookup misses on
/// such edges; § Coordinates, Lookup misses).
pub const TURN_DEGREES: f64 = 0.05;
pub const AXIS: [f64; 3] = [1.0, 2.0, 3.0];
/// Each face's plane must lie at least this far from the origin: a hull
/// with a sliver or a face through the middle fails.
pub const MIN_PLANE: f64 = 0.9;
/// How close (degrees) a position must be to a wanted direction.
const MATCH: f64 = 1e-6;

/// The file's name in `assets/hrtf/`.
pub const NAME: &str = "SADIE_II_D1_48k_15+cube.bin";

/// The SADIE II record and the input this set was converted from (checked
/// by hand with `md5sum` before a run; the tool does not hash its input).
const ZIP_MD5: &str = "4850c1eb8e63e2d4f605edcdb4d5c883";
const SOFA_MD5: &str = "3f35de94c36d585755eef204b3ad0a56";

/// What the converter takes from a SOFA file.
#[derive(Clone, Debug, Default)]
pub struct Input {
    /// `Data.SamplingRate`.
    pub rate: f64,
    /// `SourcePosition`: azimuth (degrees, anticlockwise from the front),
    /// elevation (degrees, up), radius (metres).
    pub positions: Vec<[f64; 3]>,
    /// Taps per IR.
    pub taps: usize,
    /// `Data.IR`: per position, the left then the right IR, `taps` each.
    pub irs: Vec<f64>,
}

/// The "15+cube" subset: 202 measured directions, (azimuth, elevation) in
/// degrees. Rings 0° and ±15° with 24 azimuths, ±30° with 24, ±45° with 18,
/// ±60° with 12, ±75° with 6, the two poles (−90° interpolated by SADIE
/// from its −81° ring), and the 8 cube corners at ±35.3°.
pub fn subset() -> Vec<(f64, f64)> {
    let rings: [(f64, u32); 11] = [
        (0.0, 24),
        (15.0, 24),
        (-15.0, 24),
        (30.0, 24),
        (-30.0, 24),
        (45.0, 18),
        (-45.0, 18),
        (60.0, 12),
        (-60.0, 12),
        (75.0, 6),
        (-75.0, 6),
    ];
    let mut out = Vec::new();
    for (el, n) in rings {
        for k in 0..n {
            out.push((360.0 * k as f64 / n as f64, el));
        }
    }
    out.push((0.0, 90.0));
    out.push((0.0, -90.0));
    for az in [45.0, 135.0, 225.0, 315.0] {
        for el in [35.3, -35.3] {
            out.push((az, el));
        }
    }
    out
}

/// Read what the converter needs from a SOFA file, checking that it is the
/// set the converter is for: 48 kHz, spherical positions, the KU100.
/// Returns the input and the file's `License` attribute.
pub fn read(path: &Path) -> Result<(Input, String)> {
    let file = hdf5_reader::Hdf5File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let root = file.root_group()?;
    let text = |name: &str| -> Result<String> {
        root.attribute(name)
            .and_then(|a| a.read_string())
            .with_context(|| format!("the SOFA attribute {name}"))
    };
    let comment = text("Comment")?;
    ensure!(
        comment.contains("KU100"),
        "the SOFA file's Comment does not name the KU100 (SADIE II's D1): {comment:?}"
    );
    let license = text("License")?;

    let rate: Vec<f64> = file
        .dataset("Data.SamplingRate")?
        .read_array::<f64>()?
        .iter()
        .copied()
        .collect();
    ensure!(rate.len() == 1, "Data.SamplingRate holds {} values", rate.len());

    let source = file.dataset("SourcePosition")?;
    let kind = source
        .attribute("Type")
        .and_then(|a| a.read_string())
        .context("SourcePosition's Type")?;
    ensure!(kind == "spherical", "SourcePosition is {kind:?}, not spherical");
    let shape = source.shape().to_vec();
    ensure!(shape.len() == 2 && shape[1] == 3, "SourcePosition's shape is {shape:?}");
    let flat: Vec<f64> = source.read_array::<f64>()?.iter().copied().collect();
    let positions: Vec<[f64; 3]> = flat.as_chunks::<3>().0.to_vec();

    let ir = file.dataset("Data.IR")?;
    let shape = ir.shape().to_vec();
    ensure!(
        shape.len() == 3 && shape[0] as usize == positions.len() && shape[1] == 2,
        "Data.IR's shape is {shape:?} for {} positions",
        positions.len()
    );
    let irs: Vec<f64> = ir.read_array::<f64>()?.iter().copied().collect();
    let input = Input {
        rate: rate[0],
        positions,
        taps: shape[2] as usize,
        irs,
    };
    Ok((input, license))
}

/// A direction (azimuth, elevation in degrees) as a unit vector in the
/// `.bin`'s frame, `hrtf`'s builder's: x right, y up, z back (front −z).
/// SOFA's frame is X front, Y left, Z up.
pub fn unit(az: f64, el: f64) -> [f64; 3] {
    let (a, e) = (az.to_radians(), el.to_radians());
    let (x, y, z) = (e.cos() * a.cos(), e.cos() * a.sin(), e.sin());
    [-y, z, -x]
}

/// The turn by `degrees` about `axis` (Rodrigues), applied to `p`.
pub fn turn(p: [f64; 3], axis: [f64; 3], degrees: f64) -> [f64; 3] {
    let len = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let [x, y, z] = axis.map(|a| a / len);
    let (s, c) = degrees.to_radians().sin_cos();
    let t = 1.0 - c;
    let r = [
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ];
    r.map(|row| row[0] * p[0] + row[1] * p[1] + row[2] * p[2])
}

/// The index of the one position at `(az, el)`; none or two fail.
fn find(positions: &[[f64; 3]], az: f64, el: f64) -> Result<usize> {
    let close = |p: &[f64; 3]| {
        let daz = (p[0] - az).rem_euclid(360.0);
        let daz = daz.min(360.0 - daz);
        // At a pole every azimuth is the same direction, but SADIE lists
        // one: the azimuth is still matched.
        daz < MATCH && (p[1] - el).abs() < MATCH
    };
    let mut hits = positions.iter().enumerate().filter(|(_, p)| close(p)).map(|(i, _)| i);
    match (hits.next(), hits.next()) {
        (Some(i), None) => Ok(i),
        (None, _) => bail!("no measured direction at azimuth {az}°, elevation {el}°"),
        (Some(_), Some(_)) => bail!("two measured directions at azimuth {az}°, elevation {el}°"),
    }
}

/// The convex hull's faces over `points` (indices into it), checked:
/// 2V − 4 faces, every point used, every face's plane at least
/// [`MIN_PLANE`] from the origin. Returns the faces and the nearest plane.
pub fn hull(points: &[[f32; 3]]) -> Result<(Vec<[u32; 3]>, f64)> {
    let p: Vec<Vec<f64>> = points.iter().map(|q| q.iter().map(|&c| c as f64).collect()).collect();
    let h = chull::ConvexHullWrapper::try_new(&p, None).map_err(|e| anyhow::anyhow!("the convex hull: {e:?}"))?;
    let (vertices, indices) = h.vertices_indices();
    // `chull` hands back its own copy of the vertices: map each back to
    // the nearest input point.
    let nearest = |q: &Vec<f64>| {
        (0..p.len())
            .min_by(|&i, &j| {
                let d = |k: usize| (0..3).map(|c| (p[k][c] - q[c]).powi(2)).sum::<f64>();
                d(i).total_cmp(&d(j))
            })
            .unwrap_or(0)
    };
    let map: Vec<usize> = vertices.iter().map(nearest).collect();
    ensure!(
        indices.len() % 3 == 0,
        "the hull's index count {} is not whole faces",
        indices.len()
    );
    let mut faces: Vec<[u32; 3]> = indices
        .as_chunks::<3>()
        .0
        .iter()
        .map(|c| {
            // Each face from its smallest index, its turn kept.
            let mut f = c.map(|i| map[i] as u32);
            let first = (0..3).min_by_key(|&k| f[k]).unwrap_or(0);
            f.rotate_left(first);
            f
        })
        .collect();
    // `chull` lists its faces in no fixed order: sorted, the output is the
    // same on every run.
    faces.sort_unstable();
    let v = points.len();
    ensure!(
        faces.len() == 2 * v - 4,
        "the hull has {} faces for {v} points, not 2V − 4 = {}",
        faces.len(),
        2 * v - 4
    );
    let mut used = vec![false; v];
    let mut nearest_plane = f64::MAX;
    for f in &faces {
        let [a, b, c] = f.map(|i| {
            used[i as usize] = true;
            p[i as usize].clone()
        });
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let n = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        ensure!(len > 0.0, "a degenerate face {f:?}");
        let d = (n[0] * a[0] + n[1] * a[1] + n[2] * a[2]).abs() / len;
        nearest_plane = nearest_plane.min(d);
    }
    let unused = used.iter().filter(|u| !**u).count();
    ensure!(unused == 0, "{unused} points are not on the hull");
    ensure!(
        nearest_plane >= MIN_PLANE,
        "a face's plane lies {nearest_plane:.4} from the origin (at least {MIN_PLANE})"
    );
    Ok((faces, nearest_plane))
}

/// What [`convert`] made.
pub struct Converted {
    pub bytes: Vec<u8>,
    pub points: usize,
    pub faces: usize,
    /// The face plane nearest the origin.
    pub nearest_plane: f64,
}

/// The `.bin` for the directions `wanted` of `input`, each HRIR
/// zero-padded to `taps`: "HRIR", then u32 rate, taps, point count and
/// index count, the u32 indices (3 a face), then per point f32 x, y, z,
/// the left and the right HRIR; little-endian.
pub fn convert(input: &Input, wanted: &[(f64, f64)], taps: usize) -> Result<Converted> {
    ensure!(
        input.rate == RATE as f64,
        "the input is sampled at {} Hz; only {RATE} Hz is converted",
        input.rate
    );
    ensure!(input.taps > 0, "the input's IRs are empty");
    ensure!(
        taps >= input.taps,
        "{taps} taps would cut the input's {}-tap IRs",
        input.taps
    );
    ensure!(
        input.irs.len() == input.positions.len() * 2 * input.taps,
        "{} IR samples for {} positions of {} taps",
        input.irs.len(),
        input.positions.len(),
        input.taps
    );
    ensure!(wanted.len() >= 4, "{} directions make no hull", wanted.len());
    let picked = wanted
        .iter()
        .map(|&(az, el)| find(&input.positions, az, el))
        .collect::<Result<Vec<usize>>>()?;
    let points: Vec<[f32; 3]> = picked
        .iter()
        .map(|&i| {
            let [az, el, _] = input.positions[i];
            turn(unit(az, el), AXIS, TURN_DEGREES).map(|c| c as f32)
        })
        .collect();
    // The hull over the positions as written (rounded to f32).
    let (faces, nearest_plane) = hull(&points)?;

    let mut out = Vec::with_capacity(20 + 12 * faces.len() + points.len() * (12 + 8 * taps));
    out.extend_from_slice(b"HRIR");
    for word in [RATE, taps as u32, points.len() as u32, 3 * faces.len() as u32] {
        out.extend_from_slice(&word.to_le_bytes());
    }
    for i in faces.iter().flatten() {
        out.extend_from_slice(&i.to_le_bytes());
    }
    for (&i, p) in picked.iter().zip(&points) {
        for c in p {
            out.extend_from_slice(&c.to_le_bytes());
        }
        for ear in 0..2 {
            let at = (2 * i + ear) * input.taps;
            for k in 0..taps {
                // 24-bit values: f32 holds them exactly.
                let s = if k < input.taps { input.irs[at + k] as f32 } else { 0.0 };
                out.extend_from_slice(&s.to_le_bytes());
            }
        }
    }
    Ok(Converted {
        bytes: out,
        points: points.len(),
        faces: faces.len(),
        nearest_plane,
    })
}

/// The directions the self-check and `ae_audio`'s tests look up, in the
/// listener's frame (x right, y up, z back): the 8 cube corners as the
/// mixer computes them, the guard (0, 0, −1), ±x, ±y, ±z, and a 0.1° sweep
/// of each axis plane.
pub fn probe_directions() -> Vec<[f32; 3]> {
    let mut out = Vec::new();
    let k = 1.0 / 3f32.sqrt();
    for x in [-k, k] {
        for y in [-k, k] {
            for z in [-k, k] {
                out.push([x, y, z]);
            }
        }
    }
    out.push([0.0, 0.0, -1.0]);
    for axis in 0..3 {
        for s in [-1.0, 1.0] {
            let mut d = [0.0; 3];
            d[axis] = s;
            out.push(d);
        }
    }
    for i in 0..3600 {
        let (s, c) = (i as f32 * 0.1).to_radians().sin_cos();
        out.push([c, s, 0.0]);
        out.push([0.0, c, s]);
        out.push([s, 0.0, c]);
    }
    out
}

/// Load `bytes` through `hrtf` as the mixer does (at 48 kHz, a processor
/// for 512-sample frames) and look every [`probe_directions`] up: the
/// length must be `taps` and no lookup may come back empty (a miss leaves
/// the vectors as they were, so each starts empty).
pub fn check(bytes: &[u8], taps: usize) -> Result<()> {
    let sphere = hrtf::HrirSphere::new(std::io::Cursor::new(bytes), RATE)
        .map_err(|e| anyhow::anyhow!("hrtf does not load the set: {e:?}"))?;
    ensure!(sphere.len() == taps, "hrtf loads {} taps, not {taps}", sphere.len());
    let processor = hrtf::HrtfProcessor::new(sphere, FRAME);
    let sphere = processor.hrtf_sphere();
    let mut missed = Vec::new();
    for d in probe_directions() {
        let (mut left, mut right) = (Vec::<rustfft::num_complex::Complex<f32>>::new(), Vec::new());
        sphere.sample_bilinear(&mut left, &mut right, hrtf::Vec3::new(d[0], d[1], d[2]));
        if left.is_empty() || right.is_empty() {
            missed.push(d);
        }
    }
    ensure!(
        missed.is_empty(),
        "{} directions miss the hull in hrtf's lookup, the first {:?}",
        missed.len(),
        missed[0]
    );
    Ok(())
}

/// `NOTICE`, beside the `.bin`.
pub fn notice(license: &str, taps: usize, points: usize) -> String {
    format!(
        "The HRIR set {NAME}\n\
         \n\
         Copyright 2018, University of York. Licensed under the Apache License, Version 2.0\n\
         (the full text is in LICENSE, beside this file).\n\
         \n\
         The SOFA file's own notice: {license}\n\
         \n\
         The original dataset: the SADIE II Database, AudioLab, University of York;\n\
         Zenodo record 12092466, DOI 10.5281/zenodo.12092466, version 2-2 (2024-06-18).\n\
         Subject D1 (Neumann KU100 dummy head), D1_HRIR_SOFA.zip (md5 {ZIP_MD5}),\n\
         its file D1_48K_24bit_256tap_FIR_SOFA.sofa (md5 {SOFA_MD5}).\n\
         The paper: C. Armstrong, L. Thresh, D. Murphy and G. Kearney, \"A Perceptual\n\
         Evaluation of Individual and Non-Individual HRTFs: A Case Study of the SADIE II\n\
         Database\", Applied Sciences 8(11), 2029, 2018, DOI 10.3390/app8112029.\n\
         \n\
         Changed: converted from SADIE II D1 48K SOFA by ae-tool hrir: a subset of\n\
         {points} directions, rotated by {TURN_DEGREES}°, float32, zero-padded to {taps} taps,\n\
         in the hrtf crate's .bin format.\n"
    )
}

/// The subcommand.
pub fn hrir(args: &[String]) -> Result<()> {
    let mut taps = 257;
    let mut files = Vec::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--taps" => {
                taps = it.next().context("--taps needs a value")?.parse().context("--taps")?;
                ensure!(taps == 257 || taps == 513, "--taps is 257 or 513");
            }
            _ => files.push(a.clone()),
        }
    }
    let [sofa, out] = &files[..] else {
        bail!("usage: ae-tool hrir <sofa> <out.bin> [--taps 257|513]");
    };
    let (input, license) = read(Path::new(sofa))?;
    let converted = convert(&input, &subset(), taps)?;
    check(&converted.bytes, taps)?;
    let out = Path::new(out);
    std::fs::write(out, &converted.bytes).with_context(|| format!("writing {}", out.display()))?;
    let notice_path = out.parent().unwrap_or(Path::new(".")).join("NOTICE");
    std::fs::write(&notice_path, notice(&license, taps, converted.points))
        .with_context(|| format!("writing {}", notice_path.display()))?;
    println!(
        "{}: {} points, {} faces (the nearest plane {:.4} from the origin), {taps} taps, {} bytes; {}",
        out.display(),
        converted.points,
        converted.faces,
        converted.nearest_plane,
        converted.bytes.len(),
        notice_path.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A lat-long sphere: rings every 30° (−60° to 60°) with 12 azimuths,
    /// plus the poles: 62 points, its rings' quads coplanar. Each IR is
    /// its index in both ears' first taps.
    fn sphere(taps: usize) -> (Input, Vec<(f64, f64)>) {
        let mut dirs = Vec::new();
        for el in [-60.0, -30.0, 0.0, 30.0, 60.0] {
            for k in 0..12 {
                dirs.push((30.0 * k as f64, el));
            }
        }
        dirs.push((0.0, 90.0));
        dirs.push((0.0, -90.0));
        let mut irs = Vec::new();
        for i in 0..dirs.len() {
            for ear in 0..2 {
                for k in 0..taps {
                    irs.push(if k == ear { i as f64 / 64.0 } else { 0.0 });
                }
            }
        }
        let input = Input {
            rate: 48_000.0,
            positions: dirs.iter().map(|&(az, el)| [az, el, 1.2]).collect(),
            taps,
            irs,
        };
        (input, dirs)
    }

    fn word(b: &[u8], at: usize) -> u32 {
        u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
    }

    #[test]
    fn a_lat_long_sphere_gives_its_hull_header_and_size() -> Result<()> {
        let (input, dirs) = sphere(4);
        let c = convert(&input, &dirs, 9)?;
        assert_eq!((c.points, c.faces), (62, 120), "2V − 4 faces");
        assert!(
            (c.nearest_plane - 0.935).abs() < 0.002 && c.nearest_plane >= MIN_PLANE,
            "{}",
            c.nearest_plane
        );
        let b = &c.bytes;
        assert_eq!(&b[..4], b"HRIR");
        assert_eq!([word(b, 4), word(b, 8), word(b, 12), word(b, 16)], [48_000, 9, 62, 360]);
        assert_eq!(b.len(), 20 + 4 * 360 + 62 * (12 + 8 * 9));
        assert!((0..360).all(|k| word(b, 20 + 4 * k) < 62), "indices in range");
        // Point 7: on the unit sphere, its IRs copied and zero-padded.
        let at = 20 + 4 * 360 + 7 * (12 + 8 * 9);
        let f = |k: usize| f32::from_le_bytes(b[at + 4 * k..at + 4 * k + 4].try_into().unwrap());
        let r = (f(0) * f(0) + f(1) * f(1) + f(2) * f(2)).sqrt();
        assert!((r - 1.0).abs() < 1e-6, "radius {r}");
        let left: Vec<f32> = (3..12).map(f).collect();
        let right: Vec<f32> = (12..21).map(f).collect();
        let v = 7.0 / 64.0;
        assert_eq!(left, [v, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(right, [0.0, v, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        // The same bytes every run (`chull`'s face order is not fixed).
        for _ in 0..4 {
            assert!(convert(&input, &dirs, 9)?.bytes == c.bytes);
        }
        Ok(())
    }

    #[test]
    fn a_missing_direction_or_another_rate_fails() {
        let (input, mut dirs) = sphere(4);
        let rate = Input {
            rate: 44_100.0,
            ..input.clone()
        };
        let e = convert(&rate, &dirs, 8).err().expect("44.1 kHz is refused");
        assert!(format!("{e}").contains("44100"), "{e}");
        dirs.push((15.0, 0.0));
        let e = convert(&input, &dirs, 8).err().expect("a missing direction fails");
        assert!(format!("{e}").contains("azimuth 15"), "{e}");
        let e = convert(&input, &dirs[..62], 3).err().expect("taps that would cut fail");
        assert!(format!("{e}").contains("cut"), "{e}");
    }

    #[test]
    fn the_subset_is_202_directions_and_the_frame_is_hrtfs() {
        let s = subset();
        assert_eq!(s.len(), 202);
        let close = |a: [f64; 3], b: [f64; 3]| (0..3).all(|k| (a[k] - b[k]).abs() < 1e-12);
        assert!(close(unit(0.0, 0.0), [0.0, 0.0, -1.0]), "front is −z");
        assert!(close(unit(90.0, 0.0), [-1.0, 0.0, 0.0]), "left (azimuth 90°) is −x");
        assert!(close(unit(0.0, 90.0), [0.0, 1.0, 0.0]), "up is +y");
        // The turn keeps lengths and moves a point by its angle.
        let p = turn([1.0, 0.0, 0.0], AXIS, TURN_DEGREES);
        let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        assert!((len - 1.0).abs() < 1e-12);
        let angle = p[0].clamp(-1.0, 1.0).acos().to_degrees();
        assert!(angle > 0.0 && angle <= TURN_DEGREES + 1e-9, "{angle}");
    }

    /// The committed set (written by this tool from SADIE's file, which is
    /// not committed) still loads and looks every probe direction up.
    #[test]
    fn the_committed_set_passes_the_self_check() -> Result<()> {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../assets/hrtf/SADIE_II_D1_48k_15+cube.bin"
        );
        let bytes = std::fs::read(path)?;
        assert_eq!(bytes.len(), 20 + 4 * 1200 + 202 * (12 + 8 * 257));
        check(&bytes, 257)
    }

    #[test]
    fn the_probe_directions_cover_the_corners_axes_and_sweeps() {
        assert_eq!(probe_directions().len(), 8 + 1 + 6 + 3 * 3600);
    }
}
