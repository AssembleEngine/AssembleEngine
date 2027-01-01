//! `ae-tool tileset bake SPEC.json OUT_DIR`: scanned ground textures to a
//! baked tileset (`ae_render::terrain::tileset::load` reads it; `docs/tilesets.md`).
//!
//! The spec is the tileset's description (`tileset::File`) without the
//! values the bake finds, each layer naming its `source`: a directory, from
//! the spec's, with the scan's maps as Poly Haven names them, `size` square:
//!
//! - `Diffuse.png`: the albedo (sRGB);
//! - `Displacement.png`: the height, stretched so its 1st and 99th
//!   percentiles are 0 and 1 (the height blend compares layers' heights);
//! - `nor_gl.png`: the tangent-space normal, y up the image (the engine's y
//!   runs down it, so its sign flips);
//! - `Rough.png`: its mean is the layer's roughness, unless the spec gives one.
//!
//! Per layer it writes the albedo with the height in alpha as BC7 sRGB,
//! mips by the encoder, and the normal's x, y with their squared length in
//! B as BC7 UNORM, each level the box average of the one above (the
//! shader reads the spread of normals in a footprint from it) and encoded
//! on its own.

use ae_model::ktx;
use ae_render::terrain::tileset::{self, FILE, File, FileLayer, MaterialLayers};
use anyhow::{Context as _, Result, bail, ensure};
use std::path::Path;

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Spec {
    pub name: String,
    pub size: u32,
    pub anti_tiling: f32,
    pub cliff_slope: (f32, f32),
    pub blend_depth: f32,
    pub detail_tilt: f32,
    pub warp: (f32, f32),
    pub macro_variation: (f32, f32),
    #[serde(default)]
    pub relief_tint: f32,
    pub materials: Vec<MaterialLayers>,
    pub layers: Vec<SpecLayer>,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpecLayer {
    pub name: String,
    pub source: String,
    pub tile_size: f32,
    pub normal_strength: f32,
    #[serde(default)]
    pub height: f32,
    pub roughness: Option<f32>,
    pub specular: Option<f32>,
    #[serde(default)]
    pub triplanar: bool,
    #[serde(default)]
    pub directional: bool,
    #[serde(default)]
    pub detail: f32,
    #[serde(default = "tileset::no_strata")]
    pub strata: (f32, f32),
    pub anti_tiling: Option<f32>,
    /// The layer's mean colour (sRGB, 0..=1 a channel): the albedo is
    /// scaled per channel in linear light to have it.
    pub tint: Option<[f32; 3]>,
}

/// A layer's maps, RGBA8 and as large as the set's layers: the module's
/// `Diffuse`, `Displacement` (in R), `nor_gl` and `Rough` (in R; not needed
/// when the spec says the roughness).
pub struct Scan {
    pub albedo: Vec<u8>,
    pub height: Vec<u8>,
    pub normal: Vec<u8>,
    pub rough: Option<Vec<u8>>,
}

pub fn tileset(args: &[String]) -> Result<()> {
    let [cmd, spec, out] = args else {
        bail!("usage: ae-tool tileset bake SPEC.json OUT_DIR");
    };
    ensure!(cmd == "bake", "usage: ae-tool tileset bake SPEC.json OUT_DIR");
    let spec_path = Path::new(spec);
    let s: Spec = serde_json::from_slice(&std::fs::read(spec_path).with_context(|| spec.clone())?)
        .with_context(|| spec.clone())?;
    let base = spec_path.parent().unwrap_or(Path::new("."));
    let size = s.size;
    bake(s, Path::new(out), &|_, l| {
        let dir = base.join(&l.source);
        Ok(Scan {
            albedo: map(&dir, "Diffuse.png", size)?,
            height: map(&dir, "Displacement.png", size)?,
            normal: map(&dir, "nor_gl.png", size)?,
            rough: match l.roughness {
                Some(_) => None,
                None => Some(map(&dir, "Rough.png", size)?),
            },
        })
    })
}

/// The tileset `s` in the directory `out`, each layer from its `scan`.
pub fn bake(s: Spec, out: &Path, scan: &(dyn Fn(usize, &SpecLayer) -> Result<Scan> + Sync)) -> Result<()> {
    ensure!(
        s.size.is_power_of_two() && s.size >= 4,
        "size {} is not a power of two of at least 4",
        s.size
    );
    std::fs::create_dir_all(out).with_context(|| format!("{}", out.display()))?;
    let size = s.size;
    // A layer a thread: the encoder takes seconds a layer.
    let baked: Vec<Result<FileLayer>> = std::thread::scope(|scope| {
        let handles: Vec<_> = s
            .layers
            .iter()
            .enumerate()
            .map(|(i, l)| {
                scope.spawn(move || {
                    scan(i, l)
                        .and_then(|maps| layer(i, l, size, maps, out))
                        .with_context(|| l.name.clone())
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("layer bake")).collect()
    });
    let file = File {
        name: s.name,
        size: s.size,
        anti_tiling: s.anti_tiling,
        cliff_slope: s.cliff_slope,
        blend_depth: s.blend_depth,
        detail_tilt: s.detail_tilt,
        warp: s.warp,
        macro_variation: s.macro_variation,
        relief_tint: s.relief_tint,
        materials: s.materials,
        layers: baked.into_iter().collect::<Result<_>>()?,
    };
    let mut json = serde_json::to_string_pretty(&file)?;
    json.push('\n');
    std::fs::write(out.join(FILE), json)?;
    let t = tileset::load(out)?;
    eprintln!(
        "{}: {} layers of {}², {:.1} MB on the GPU",
        out.display(),
        t.layers.len(),
        t.size,
        t.bytes() as f64 / (1 << 20) as f64
    );
    Ok(())
}

/// One map of a scan, `size` square, as RGBA8.
fn map(dir: &Path, name: &str, size: u32) -> Result<Vec<u8>> {
    let path = dir.join(name);
    let (w, h, texels) =
        ae_gltf::textures::decode_rgba8(&std::fs::read(&path).with_context(|| format!("{}", path.display()))?)
            .with_context(|| format!("{}", path.display()))?;
    ensure!(w == size && h == size, "{}: {w}x{h}, not {size}²", path.display());
    Ok(texels)
}

fn layer(index: usize, l: &SpecLayer, size: u32, maps: Scan, out: &Path) -> Result<FileLayer> {
    let Scan {
        mut albedo,
        height,
        normal,
        rough,
    } = maps;
    let texels = (size * size) as usize;

    // The height between its 1st and 99th percentiles, into alpha.
    let mut histogram = [0usize; 256];
    for t in height.as_chunks::<4>().0 {
        histogram[t[0] as usize] += 1;
    }
    let percentile = |share: usize| {
        let mut below = 0;
        (0..256usize)
            .find(|&v| {
                below += histogram[v];
                below * 100 > texels * share
            })
            .unwrap_or(255) as i32
    };
    let (lo, hi) = (percentile(1), percentile(99));
    let span = (hi - lo).max(1);
    let mut height_sum = 0u64;
    for (a, h) in albedo.as_chunks_mut::<4>().0.iter_mut().zip(height.as_chunks::<4>().0) {
        a[3] = (((h[0] as i32 - lo) * 255 + span / 2) / span).clamp(0, 255) as u8;
        height_sum += a[3] as u64;
    }

    // The mean albedo in linear light, as `tileset::Layer::mean` has it.
    let decode: [f64; 256] = std::array::from_fn(|b| {
        let s = b as f64 / 255.0;
        if s <= 0.040_45 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    });
    let mut sum = [0.0f64; 3];
    for t in albedo.as_chunks::<4>().0 {
        for c in 0..3 {
            sum[c] += decode[t[c] as usize];
        }
    }
    if let Some(tint) = l.tint {
        // A table per channel: the gain that takes the mean to the tint.
        for c in 0..3 {
            let target = decode[(tint[c].clamp(0.0, 1.0) * 255.0).round() as usize];
            let gain = target / (sum[c] / texels as f64).max(1e-6);
            let table: [u8; 256] = std::array::from_fn(|b| {
                let v = (decode[b] * gain).min(1.0);
                let s = if v <= 0.003_130_8 {
                    v * 12.92
                } else {
                    1.055 * v.powf(1.0 / 2.4) - 0.055
                };
                (s * 255.0).round() as u8
            });
            sum[c] = 0.0;
            for t in albedo.as_chunks_mut::<4>().0 {
                t[c] = table[t[c] as usize];
                sum[c] += decode[t[c] as usize];
            }
        }
    }
    let round = |v: f64| ((v * 10_000.0).round() / 10_000.0) as f32;
    let mean = [
        round(sum[0] / texels as f64),
        round(sum[1] / texels as f64),
        round(sum[2] / texels as f64),
        round(height_sum as f64 / 255.0 / texels as f64),
    ];
    let roughness = match l.roughness {
        Some(r) => r,
        None => {
            let rough = rough.context("no roughness: neither a map nor the spec's")?;
            let sum: u64 = rough.as_chunks::<4>().0.iter().map(|t| t[0] as u64).sum();
            ((sum as f64 / 255.0 / texels as f64 * 100.0).round() / 100.0) as f32
        }
    };

    let (albedo_file, normal_file) = tileset::layer_files(index);
    let image = ae_gltf::textures::bc7(&albedo, size, size, true, true)?;
    std::fs::write(out.join(albedo_file), ktx::write(&image, true)?)?;

    // x, y (y's sign flipped) and their squared length, then every level
    // the box average of the one above.
    let mut level: Vec<u8> = normal
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|t| normal_texel(t[0], t[1]))
        .collect();
    let mut side = size as usize;
    let mut levels = Vec::new();
    loop {
        let encoded = ae_gltf::textures::bc7(&level, side as u32, side as u32, false, false)?;
        levels.push(encoded.levels.into_iter().next().context("no level")?);
        if side == 1 {
            break;
        }
        let half = side / 2;
        let mut next = vec![255u8; half * half * 4];
        for y in 0..half {
            for x in 0..half {
                for c in 0..3 {
                    let at = |dx: usize, dy: usize| level[((2 * y + dy) * side + 2 * x + dx) * 4 + c] as u32;
                    next[(y * half + x) * 4 + c] = ((at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1) + 2) / 4) as u8;
                }
            }
        }
        level = next;
        side = half;
    }
    let image = ktx::Image {
        format: ktx::Format::BC7_UNORM,
        width: size,
        height: size,
        levels,
    };
    std::fs::write(out.join(normal_file), ktx::write(&image, true)?)?;

    Ok(FileLayer {
        name: l.name.clone(),
        tile_size: l.tile_size,
        normal_strength: l.normal_strength,
        height: l.height,
        roughness,
        specular: l.specular.unwrap_or(1.0),
        triplanar: l.triplanar,
        directional: l.directional,
        detail: l.detail,
        strata: l.strata,
        anti_tiling: l.anti_tiling.unwrap_or(1.0),
        mean,
    })
}

/// A scan's normal texel (x in `r`, y up the image in `g`) as the tileset
/// stores it: y's sign flipped, and x² + y² in B.
fn normal_texel(r: u8, g: u8) -> [u8; 4] {
    let g = 255 - g;
    let x = 2 * i32::from(r) - 255;
    let y = 2 * i32::from(g) - 255;
    [r, g, ((x * x + y * y + 127) / 255).min(255) as u8, 255]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_normal_keeps_x_flips_y_and_carries_its_squared_length() {
        assert_eq!(
            normal_texel(255, 255),
            [255, 0, 255, 255],
            "both axes at full tilt: clamped"
        );
        assert_eq!(normal_texel(255, 128), [255, 127, 255, 255], "x = 1");
        assert_eq!(
            normal_texel(128, 0),
            [128, 255, 255, 255],
            "y = -1 in the scan is +1 here"
        );
        assert_eq!(normal_texel(128, 128)[2], 0, "flat");
        assert_eq!(normal_texel(218, 128)[2], 128, "x = 0.71: a half");
    }

    /// Two 16² scans, baked and read back: the description carries what the
    /// bake found, and every level of both textures is there.
    #[test]
    fn a_bake_loads_with_its_means_roughness_and_every_level() {
        let dir = std::env::temp_dir().join(format!("ae-tileset-bake-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let size = 16u32;
        // (albedo, height of the left and right halves, roughness)
        let scans = [
            ("a", [255u8, 0, 0], (40u8, 200u8), 128u8),
            ("b", [0, 0, 255], (90, 90), 255),
        ];
        for (name, colour, (left, right), rough) in scans {
            let source = dir.join("sources").join(name);
            std::fs::create_dir_all(&source).unwrap();
            let save = |file: &str, texel: &dyn Fn(u32) -> [u8; 3]| {
                let texels: Vec<u8> = (0..size * size).flat_map(|i| texel(i % size)).collect();
                image::save_buffer(source.join(file), &texels, size, size, image::ColorType::Rgb8).unwrap();
            };
            save("Diffuse.png", &|_| colour);
            save("Displacement.png", &|x| [if x < size / 2 { left } else { right }; 3]);
            save("nor_gl.png", &|_| [128, 128, 255]);
            save("Rough.png", &|_| [rough; 3]);
        }
        let spec = dir.join("spec.json");
        std::fs::write(
            &spec,
            r#"{"name": "test", "size": 16, "anti_tiling": 0.5, "cliff_slope": [0.2, 0.4], "blend_depth": 0.2,
                "detail_tilt": 0.3, "warp": [2.0, 40.0], "macro_variation": [0.2, 100.0],
                "relief_tint": 0.5,
                "materials": [{"name": "a", "ground": 0, "cliff": 1}, {"name": "b", "ground": 1, "cliff": 1}],
                "layers": [{"name": "a", "source": "sources/a", "tile_size": 20.0, "normal_strength": 1.0,
                            "directional": true, "anti_tiling": 0.25, "tint": [0.5, 0.25, 0.0]},
                           {"name": "b", "source": "sources/b", "tile_size": 8.0, "normal_strength": 2.0,
                            "height": 0.5, "roughness": 0.4, "specular": 0.25, "triplanar": true, "detail": 1.0, "strata": [0.25, 4.0]}]}"#,
        )
        .unwrap();
        let out = dir.join("out");
        let args = ["bake", spec.to_str().unwrap(), out.to_str().unwrap()].map(String::from);
        tileset(&args).unwrap();

        let t = tileset::load(&out).unwrap();
        assert_eq!((t.name.as_str(), t.size, t.layers.len()), ("test", 16, 2));
        assert_eq!(
            (t.anti_tiling, t.cliff_slope, t.blend_depth, t.detail_tilt),
            (0.5, (0.2, 0.4), 0.2, 0.3)
        );
        assert_eq!((t.warp, t.macro_variation), ((2.0, 40.0), (0.2, 100.0)));
        assert_eq!((t.materials[0].ground, t.materials[0].cliff), (0, 1));
        assert_eq!(t.materials[1].ground, 1);
        let (a, b) = (&t.layers[0].settings, &t.layers[1].settings);
        assert_eq!(a.roughness, 0.5, "the scan's mean roughness, to two decimals");
        assert_eq!(b.roughness, 0.4, "the spec's");
        assert_eq!((a.specular, b.specular), (1.0, 0.25), "whole unless the spec asks");
        assert_eq!((a.height, b.height), (0.0, 0.5));
        assert_eq!(b.projection, tileset::Projection::Triplanar);
        let u = t.ubo();
        assert_eq!(u.anti_tiling, [0.5, 0.5, 0.0, 0.0], "the degree and the relief tint");
        assert_eq!(
            u.layers[0],
            [1.0 / 20.0, 1.0, 2.0, 0.25],
            "directional, a quarter of the degree"
        );
        assert_eq!(u.layers[1], [1.0 / 8.0, 2.0, 1.0, 1.0], "triplanar, the whole degree");
        assert_eq!(
            u.roughness[0],
            [0.5, 0.0, 0.0, 1.0],
            "neither detail nor strata unless the spec asks"
        );
        assert_eq!(u.roughness[1], [0.4, 1.0, 0.25, 0.25]);
        // The tint is the mean's colour, as far as the scan has the channel
        // (pure red has no green to raise); the height is stretched over its
        // range, half low, half high.
        assert_eq!(u.means[0], [0.2159, 0.0, 0.0, 0.5]);
        // A flat height has no range to stretch: it stays at the bottom.
        assert_eq!(u.means[1], [0.0, 0.0, 1.0, 0.0]);
        let baked = t.baked.as_ref().unwrap();
        for levels in baked.albedo.iter().chain(&baked.normal) {
            let sizes: Vec<usize> = levels.iter().map(Vec::len).collect();
            assert_eq!(sizes, [256, 64, 16, 16, 16], "BC7 blocks of 16², 8², 4², 2², 1²");
        }

        // A key the bake does not know is an error, not a silent default.
        let text = std::fs::read_to_string(&spec).unwrap();
        std::fs::write(&spec, text.replacen("\"size\"", "\"ripples\": 1.0, \"size\"", 1)).unwrap();
        let error = format!("{:#}", tileset(&args).unwrap_err());
        assert!(error.contains("ripples"), "{error}");
        // And so is a material of a layer the set does not have.
        std::fs::write(&spec, text.replace("\"ground\": 1", "\"ground\": 2")).unwrap();
        let error = format!("{:#}", tileset(&args).unwrap_err());
        assert!(error.contains("material `b` uses layer 2"), "{error}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
