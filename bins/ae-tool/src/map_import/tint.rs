//! The map's own colours as `tint.ktx2`: BC1 sRGB with every mip, as the
//! painting they are from is. A texel has one of four colours of its block
//! there, and keeps its place among them here: a block is fitted from the
//! painting's own.

use super::look::Colour;
use ae_model::ktx;
use anyhow::{Context, Result};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Rows of blocks that are encoded at a time.
const STRIP: usize = 32;
/// How much of its block's first colour a texel has, by its two bits.
const FIRST: [f32; 4] = [1.0, 0.0, 2.0 / 3.0, 1.0 / 3.0];
/// How often a block's texels are dealt to its colours anew.
const ROUNDS: usize = 3;
/// The steps of each channel of a block's two colours.
const STEPS: [f32; 3] = [31.0, 63.0, 31.0];

/// The next mip: each texel the mean of those of `from` it covers. Of their
/// sRGB values, as Recoil's: what shows from afar there is that mean. Nothing
/// wraps at the edges, as a tile's mips would.
fn halved(from: &[Colour], w: usize) -> (Vec<Colour>, usize) {
    let h = from.len() / w;
    let (to_w, to_h) = ((w / 2).max(1), (h / 2).max(1));
    let part = |i: usize, n: usize, of: usize| i * of / n..((i + 1) * of).div_ceil(n);
    let texel = |i: usize| {
        let (mut sum, mut n) = ([0.0; 3], 0.0);
        for y in part(i / to_w, to_h, h) {
            for x in part(i % to_w, to_w, w) {
                (0..3).for_each(|c| sum[c] += from[y * w + x][c]);
                n += 1.0;
            }
        }
        sum.map(|v| v / n)
    };
    ((0..to_w * to_h).map(texel).collect(), to_w)
}

/// The two colours (in steps) that fit the texels best when each has the
/// mixture its bits say.
fn ends(texels: &[Colour; 16], bits: u32) -> [[f32; 3]; 2] {
    let (mut aa, mut ab, mut bb) = (0.0f32, 0.0, 0.0);
    let (mut av, mut bv) = ([0.0f32; 3], [0.0f32; 3]);
    for (i, t) in texels.iter().enumerate() {
        let a = FIRST[(bits >> (2 * i) & 3) as usize];
        let b = 1.0 - a;
        (aa, ab, bb) = (aa + a * a, ab + a * b, bb + b * b);
        (0..3).for_each(|c| (av[c], bv[c]) = (av[c] + a * t[c], bv[c] + b * t[c]));
    }
    let det = aa * bb - ab * ab;
    let mut out = [[0.0; 3]; 2];
    for c in 0..3 {
        let to = STEPS[c] / 255.0;
        // (Of one mixture all: near the mean, both.)
        let (p, q) = match det > 1e-3 {
            true => ((av[c] * bb - bv[c] * ab) / det, (bv[c] * aa - av[c] * ab) / det),
            false => ((av[c] + bv[c]) / 16.0, (av[c] + bv[c]) / 16.0),
        };
        // The steps around them: with both the error is least, not with each
        // rounded alone.
        let (p, q) = ((p * to).round(), (q * to).round());
        let mut best = f32::MAX;
        for dp in [0.0, -1.0, 1.0] {
            for dq in [0.0, -1.0, 1.0] {
                let (p, q) = ((p + dp).clamp(0.0, STEPS[c]), (q + dq).clamp(0.0, STEPS[c]));
                let (x, y) = (p / to, q / to);
                let error = aa * x * x + 2.0 * ab * x * y + bb * y * y - 2.0 * (av[c] * x + bv[c] * y);
                if error < best {
                    best = error;
                    (out[0][c], out[1][c]) = (p, q);
                }
            }
        }
    }
    out
}

/// Each texel's nearest of the four colours between two, and the squared error.
fn deal(texels: &[Colour; 16], ends: &[[f32; 3]; 2]) -> (u32, f32) {
    let colours: [Colour; 4] =
        FIRST.map(|a| std::array::from_fn(|c| (ends[0][c] * a + ends[1][c] * (1.0 - a)) * 255.0 / STEPS[c]));
    let (mut bits, mut sum) = (0, 0.0);
    for (i, t) in texels.iter().enumerate() {
        let far = |k: usize| (0..3).map(|c| (t[c] - colours[k][c]).powi(2)).sum::<f32>();
        let (k, error) = (0..4).map(|k| (k, far(k))).min_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
        bits |= (k as u32) << (2 * i);
        sum += error;
    }
    (bits, sum)
}

/// A block's texels by their place along the line they lie about.
fn along(texels: &[Colour; 16]) -> u32 {
    let mean: Colour = std::array::from_fn(|c| texels.iter().map(|t| t[c]).sum::<f32>() / 16.0);
    let off = texels.map(|t| -> Colour { std::array::from_fn(|c| t[c] - mean[c]) });
    // From the texel farthest from the mean, some steps of the power method.
    let long = |v: &Colour| v.iter().map(|v| v * v).sum::<f32>();
    let mut line = *off.iter().max_by(|a, b| long(a).total_cmp(&long(b))).unwrap();
    for _ in 0..4 {
        let size = long(&line).sqrt();
        if size < 1e-3 {
            return 0xAAAA_AAAA;
        }
        let on = off.map(|t| (0..3).map(|c| t[c] * line[c]).sum::<f32>() / size);
        line = std::array::from_fn(|c| (0..16).map(|i| off[i][c] * on[i]).sum());
    }
    let on = off.map(|t| (0..3).map(|c| t[c] * line[c]).sum::<f32>());
    let (low, high) = on.iter().fold((f32::MAX, f32::MIN), |(l, h), v| (l.min(*v), h.max(*v)));
    (0..16).fold(0, |bits, i| {
        let k = ((on[i] - low) / (high - low).max(1e-9) * 3.0).round() as usize;
        bits | [1, 3, 2, 0][k.min(3)] << (2 * i)
    })
}

/// A block's eight bytes. `like`: its texels' bits in the painting.
fn block(texels: &[Colour; 16], like: Option<u32>) -> [u8; 8] {
    let (mut best, mut least) = (([[0.0; 3]; 2], 0), f32::MAX);
    for start in [like, Some(along(texels))].into_iter().flatten() {
        let mut bits = start;
        for _ in 0..ROUNDS {
            let ends = ends(texels, bits);
            let (next, error) = deal(texels, &ends);
            if error < least {
                (best, least) = ((ends, next), error);
            }
            if next == bits {
                break;
            }
            bits = next;
        }
    }
    let ([a, b], mut bits) = best;
    let packed = |c: [f32; 3]| (c[0] as u16) << 11 | (c[1] as u16) << 5 | c[2] as u16;
    let (mut a, mut b) = (packed(a), packed(b));
    // The first is the greater, or the block would have three colours and black.
    if a < b {
        (a, b) = (b, a);
        bits ^= 0x5555_5555;
    } else if a == b {
        bits = 0;
    }
    let mut out = [0; 8];
    out[..2].copy_from_slice(&a.to_le_bytes());
    out[2..4].copy_from_slice(&b.to_le_bytes());
    out[4..].copy_from_slice(&bits.to_le_bytes());
    out
}

/// One level's blocks, its strips encoded side by side.
fn blocks(texels: &[Colour], w: usize, like: &(dyn Fn(usize) -> Option<u32> + Sync)) -> Vec<u8> {
    let h = texels.len() / w;
    let (across, down) = (w.div_ceil(4), h.div_ceil(4));
    let mut out = vec![[0u8; 8]; across * down];
    let strips: Vec<_> = (out.chunks_mut(STRIP * across).enumerate())
        .map(|strip| std::sync::Mutex::new(Some(strip)))
        .collect();
    let next = AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map_or(4, usize::from).min(12);
    std::thread::scope(|scope| {
        for _ in 0..threads.min(strips.len()) {
            scope.spawn(|| {
                while let Some(strip) = strips.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let (first, strip) = strip.lock().unwrap().take().unwrap();
                    for (i, to) in strip.iter_mut().enumerate() {
                        let i = first * STRIP * across + i;
                        // (A level less than a block across: its last texels again.)
                        let at = |k: usize| {
                            let (x, y) = (i % across * 4 + k % 4, i / across * 4 + k / 4);
                            texels[y.min(h - 1) * w + x.min(w - 1)]
                        };
                        *to = block(&std::array::from_fn(at), like(i));
                    }
                }
            });
        }
    });
    out.into_flattened()
}

/// The file of a texture of these texels, `w` across. `like`: the bits of each
/// of the painting's blocks, if it has four colours.
pub fn encode(mut texels: Vec<Colour>, mut w: usize, like: &(dyn Fn(usize) -> Option<u32> + Sync)) -> Result<Vec<u8>> {
    let mut image = ktx::Image {
        format: ktx::Format::BC1_SRGB,
        width: w as u32,
        height: (texels.len() / w) as u32,
        levels: vec![blocks(&texels, w, like)],
    };
    while texels.len() > 1 {
        (texels, w) = halved(&texels, w);
        image.levels.push(blocks(&texels, w, &|_| None));
    }
    println!(
        "its own colours: {}x{}, {:.1} MB on the GPU",
        image.width,
        image.height,
        image.levels.iter().map(Vec::len).sum::<usize>() as f64 / (1 << 20) as f64
    );
    ktx::write(&image, true).context("the map's colours")
}

#[cfg(test)]
mod tests {
    use super::super::picture::dxt1;
    use super::*;

    fn worst(texels: &[Colour; 16], block: &[u8; 8]) -> f32 {
        (texels.iter().zip(dxt1(block, false)))
            .flat_map(|(t, d)| (0..3).map(move |c| (t[c] - d[c] as f32).abs()))
            .fold(0.0, f32::max)
    }

    #[test]
    fn mips_are_the_means_of_what_they_cover_and_do_not_wrap() {
        // Black in the west and white in the east, 12 across: 12, 6, 3, 1.
        let texels: Vec<Colour> = (0..12 * 12)
            .map(|i| [if i % 12 < 6 { 0.0 } else { 200.0 }; 3])
            .collect();
        let (half, w) = halved(&texels, 12);
        assert_eq!((w, half.len()), (6, 36));
        assert_eq!((half[0][0], half[5][0]), (0.0, 200.0), "the edges keep their own");
        let (quarter, w) = halved(&half, w);
        assert_eq!((w, quarter[0][0], quarter[1][0], quarter[2][0]), (3, 0.0, 100.0, 200.0));
        assert_eq!(halved(&quarter, w), (vec![[100.0; 3]], 1));
    }

    #[test]
    fn a_block_of_the_paintings_comes_back() {
        // All four colours, and only three of them: the places are kept.
        for bits in [0xE4E4_E4E4u32, 0xB8B8_B8B8, 0x0000_AAAA] {
            let mut was = [0; 8];
            was[..2].copy_from_slice(&0xC5A8u16.to_le_bytes());
            was[2..4].copy_from_slice(&0x3945u16.to_le_bytes());
            was[4..].copy_from_slice(&bits.to_le_bytes());
            let texels = dxt1(&was, false).map(|t| [t[0] as f32, t[1] as f32, t[2] as f32]);
            let back = block(&texels, Some(bits));
            assert!(
                worst(&texels, &back) <= 1.5,
                "{bits:x}: off by {}",
                worst(&texels, &back)
            );
        }
    }

    #[test]
    fn an_even_colour_is_nearer_than_a_step() {
        // A step is 8 of 255 in red and blue: between two there are mixtures.
        for v in 0..=255 {
            let texels = [[v as f32, 255.0 - v as f32, v as f32 / 2.0]; 16];
            let off = worst(&texels, &block(&texels, None));
            assert!(off <= 2.5, "{v}: off by {off}");
        }
    }

    #[test]
    fn strips_come_out_in_their_order() {
        // Three strips and a piece of a fourth, each of a colour.
        let (w, h) = (16, 4 * (3 * STRIP + 4));
        let texels: Vec<Colour> = (0..w * h)
            .map(|i| [(i / w / 4 / STRIP * 60) as f32, 90.0, 30.0])
            .collect();
        let whole = blocks(&texels, w, &|_| None);
        assert_eq!(whole.len(), w * h / 2);
        for (i, strip) in texels.chunks(4 * STRIP * w).enumerate() {
            let one = blocks(strip, w, &|_| None);
            assert_eq!(whole[i * 2 * STRIP * w..][..one.len()], one, "strip {i}");
        }
        let image = ae_render::scene::ground::load_tint(&encode(texels, w, &|_| None).unwrap()).unwrap();
        assert_eq!((image.width, image.height), (w as u32, h as u32));
    }
}
