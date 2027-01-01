//! A Recoil map's pictures: its DXT1 tiles and the textures beside them
//! (DDS here, the rest by the `image` crate).

use anyhow::{Context, Result, bail, ensure};

/// The most texels of a picture (a splat distribution is up to 8,192²).
const MOST: u64 = 1 << 28;

/// RGBA8 texels, row by row.
#[derive(Clone)]
pub struct Picture {
    pub w: usize,
    pub h: usize,
    pub texels: Vec<[u8; 4]>,
    /// Its file has an alpha channel.
    pub alpha: bool,
}

/// A DXT1 block's 16 texels (a transparent one is black).
pub fn dxt1(block: &[u8; 8], opaque: bool) -> [[u8; 4]; 16] {
    let end = |i: usize| u16::from_le_bytes([block[i], block[i + 1]]);
    let (a, z) = (end(0), end(2));
    let rgb = |c: u16| {
        let (r, g, b) = (c as u32 >> 11, c as u32 >> 5 & 63, c as u32 & 31);
        [(r * 255 + 15) / 31, (g * 255 + 31) / 63, (b * 255 + 15) / 31]
    };
    let (p, q) = (rgb(a), rgb(z));
    let mix = |m: u32, n: u32| {
        let c: [u8; 3] = std::array::from_fn(|i| ((m * p[i] + n * q[i]) / (m + n)) as u8);
        [c[0], c[1], c[2], 255]
    };
    let palette = match opaque || a > z {
        true => [mix(1, 0), mix(0, 1), mix(2, 1), mix(1, 2)],
        false => [mix(1, 0), mix(0, 1), mix(1, 1), [0; 4]],
    };
    let bits = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
    std::array::from_fn(|i| palette[(bits >> (2 * i) & 3) as usize])
}

/// The alphas of a DXT5 block's first half.
fn dxt5_alpha(block: &[u8]) -> [u8; 16] {
    let (a, z) = (block[0] as u32, block[1] as u32);
    let bits = (0..6).fold(0u64, |v, i| v | (block[2 + i] as u64) << (8 * i));
    std::array::from_fn(|i| {
        let k = (bits >> (3 * i) & 7) as u32;
        (match k {
            0 => a,
            1 => z,
            _ if a > z => ((8 - k) * a + (k - 1) * z) / 7,
            6 => 0,
            7 => 255,
            _ => ((6 - k) * a + (k - 1) * z) / 5,
        }) as u8
    })
}

/// Blocks of 4 by 4 texels as a picture.
pub fn blocks(w: usize, h: usize, alpha: bool, block: impl Fn(usize) -> [[u8; 4]; 16]) -> Picture {
    let mut texels = vec![[0; 4]; w * h];
    let across = w.div_ceil(4);
    for i in 0..across * h.div_ceil(4) {
        let (x, y) = (i % across * 4, i / across * 4);
        for (k, t) in block(i).into_iter().enumerate() {
            if x + k % 4 < w && y + k / 4 < h {
                texels[(y + k / 4) * w + x + k % 4] = t;
            }
        }
    }
    Picture { w, h, texels, alpha }
}

/// A DDS file's first level: DXT1, DXT3, DXT5 or plain 24 and 32 bits.
fn dds(b: &[u8]) -> Result<Picture> {
    ensure!(b.len() >= 128, "a DDS of {} bytes", b.len());
    let word = |i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
    let (h, w) = (word(12) as usize, word(16) as usize);
    ensure!(w > 0 && h > 0 && w as u64 * h as u64 <= MOST, "a DDS of {w}x{h}");
    let (flags, code, bits) = (word(80), &b[84..88], word(88) as usize);
    let (data, code): (&[u8], &[u8]) = match code {
        b"DX10" => {
            ensure!(b.len() >= 148, "a DDS cut short");
            let code: &[u8] = match word(128) {
                70..=72 => b"DXT1",
                73..=75 => b"DXT3",
                76..=78 => b"DXT5",
                n => bail!("a DDS of DXGI format {n} (BC1 to BC3 are read)"),
            };
            (&b[148..], code)
        }
        _ => (&b[128..], code),
    };
    let count = w.div_ceil(4) * h.div_ceil(4);
    if flags & 4 != 0 {
        let size = if code == b"DXT1" { 8 } else { 16 };
        ensure!(data.len() >= count * size, "a DDS cut short");
        let colour = |i: usize, opaque| dxt1(data[(i + 1) * size - 8..][..8].try_into().unwrap(), opaque);
        return Ok(match code {
            b"DXT1" => blocks(w, h, false, |i| colour(i, false)),
            b"DXT3" => blocks(w, h, true, |i| {
                let mut t = colour(i, true);
                for (k, t) in t.iter_mut().enumerate() {
                    t[3] = (data[i * 16 + k / 2] >> (4 * (k % 2)) & 15) * 17;
                }
                t
            }),
            b"DXT5" => blocks(w, h, true, |i| {
                let (mut t, alpha) = (colour(i, true), dxt5_alpha(&data[i * 16..]));
                for (t, a) in t.iter_mut().zip(alpha) {
                    t[3] = a;
                }
                t
            }),
            other => bail!(
                "a DDS of {:?} (DXT1, DXT3 and DXT5 are read)",
                String::from_utf8_lossy(other)
            ),
        });
    }
    ensure!(
        bits == 24 || bits == 32,
        "a plain DDS of {bits} bits (24 and 32 are read)"
    );
    let bytes = bits / 8;
    ensure!(data.len() >= w * h * bytes, "a DDS cut short");
    let masks = [
        word(92),
        word(96),
        word(100),
        if flags & 1 != 0 { word(104) } else { 0 },
    ];
    let texels = (data.chunks_exact(bytes).take(w * h))
        .map(|t| {
            let v = t.iter().rev().fold(0u32, |v, &b| v << 8 | b as u32);
            std::array::from_fn(|c| match masks[c] {
                0 => 255,
                m => (v & m).checked_shr(m.trailing_zeros()).unwrap_or(0).min(255) as u8,
            })
        })
        .collect();
    Ok(Picture {
        w,
        h,
        texels,
        alpha: masks[3] != 0,
    })
}

/// The picture in a file's bytes; its name says a TGA, which nothing in it
/// does.
pub fn read(bytes: &[u8], name: &str) -> Result<Picture> {
    if bytes.starts_with(b"DDS ") {
        return dds(bytes).with_context(|| name.to_string());
    }
    let mut r = image::ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format()?;
    if r.format().is_none() {
        r.set_format(image::ImageFormat::Tga);
    }
    let mut limits = image::Limits::default();
    limits.max_alloc = Some(MOST * 8);
    r.limits(limits);
    let image = r.decode().with_context(|| name.to_string())?;
    let alpha = image.color().has_alpha();
    let image = image.into_rgba8();
    let (w, h) = (image.width() as usize, image.height() as usize);
    ensure!(w > 0 && h > 0, "{name} is empty");
    Ok(Picture {
        w,
        h,
        texels: image.into_raw().as_chunks::<4>().0.to_vec(),
        alpha,
    })
}

impl Picture {
    /// Its texels averaged over `w` by `h` equal parts.
    pub fn parts(&self, w: usize, h: usize) -> Vec<[f32; 4]> {
        let span = |i: usize, n: usize, of: usize| {
            let from = i * of / n;
            from..((i + 1) * of).div_ceil(n).clamp(from + 1, of)
        };
        let mut out = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let (xs, ys) = (span(x, w, self.w), span(y, h, self.h));
                let n = (xs.len() * ys.len()) as f32;
                let mut sum = [0u32; 4];
                for row in ys {
                    for t in &self.texels[row * self.w + xs.start..row * self.w + xs.end] {
                        (0..4).for_each(|c| sum[c] += t[c] as u32);
                    }
                }
                out.push(sum.map(|s| s as f32 / n));
            }
        }
        out
    }

    /// The picture `side` square.
    pub fn resized(self, side: usize) -> Self {
        if (self.w, self.h) == (side, side) {
            return self;
        }
        let image = image::RgbaImage::from_raw(self.w as u32, self.h as u32, self.texels.as_flattened().to_vec());
        let to = side as u32;
        let image = image::imageops::resize(&image.unwrap(), to, to, image::imageops::FilterType::Lanczos3);
        Self {
            w: side,
            h: side,
            texels: image.into_raw().as_chunks::<4>().0.to_vec(),
            alpha: self.alpha,
        }
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// A DDS header for `code`, or for 32 bits BGRA.
    pub fn header(w: u32, h: u32, code: Option<&[u8; 4]>) -> Vec<u8> {
        let mut b = vec![0u8; 128];
        b[..4].copy_from_slice(b"DDS ");
        let mut put = |i: usize, v: u32| b[i..i + 4].copy_from_slice(&v.to_le_bytes());
        put(12, h);
        put(16, w);
        match code {
            Some(code) => {
                put(80, 4);
                put(84, u32::from_le_bytes(*code));
            }
            None => {
                put(80, 0x41);
                put(88, 32);
                for (i, mask) in [0xff0000, 0xff00, 0xff, 0xff000000].into_iter().enumerate() {
                    put(92 + 4 * i, mask);
                }
            }
        }
        b
    }

    #[test]
    fn dds_files_are_read() {
        // Red and blue ends, the texels of the first row 0, 1, 2, 3.
        let block = [0x00, 0xf8, 0x1f, 0x00, 0b11100100, 0, 0, 0];
        let mut file = header(4, 4, Some(b"DXT1"));
        file.extend(block);
        let p = read(&file, "a.dds").unwrap();
        assert_eq!(
            p.texels[..5],
            [
                [255, 0, 0, 255],
                [0, 0, 255, 255],
                [170, 0, 85, 255],
                [85, 0, 170, 255],
                [255, 0, 0, 255]
            ]
        );
        assert!(!p.alpha);

        // DXT5: alphas 200 and 60, the first texel the second's, the next the mean nearest the first.
        let mut file = header(4, 4, Some(b"DXT5"));
        file.extend([200, 60, 0b010_001, 0, 0, 0, 0, 0]);
        file.extend(block);
        let p = read(&file, "a.dds").unwrap();
        assert_eq!([p.texels[0], p.texels[1], p.texels[2]].map(|t| t[3]), [60, 180, 200]);
        assert!(p.alpha);

        let mut file = header(2, 1, None);
        file.extend([1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(read(&file, "a.dds").unwrap().texels, [[3, 2, 1, 4], [7, 6, 5, 8]]);

        file.truncate(132);
        assert!(read(&file, "a.dds").is_err(), "cut short");
        assert!(read(&header(1 << 20, 1 << 20, None), "a.dds").is_err(), "too large");
    }

    #[test]
    fn parts_are_means() {
        let p = Picture {
            w: 4,
            h: 2,
            texels: [0, 10, 20, 30, 40, 50, 60, 70].map(|v| [v; 4]).to_vec(),
            alpha: false,
        };
        assert_eq!(p.parts(2, 1), [[25.0; 4], [45.0; 4]]);
        assert_eq!(p.parts(8, 2)[3], [10.0; 4], "finer than it is");
    }
}
