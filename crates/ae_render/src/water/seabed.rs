//! The seabed's layers, which the refractive water shows through: sand,
//! weed and pebbles, made on the CPU from periodic noise, so they tile.

use crate::terrain::noise::{cellular, fbm, mix3, scale3, smooth, srgb_encode, unit};

pub const SIZE: u32 = 128;

const SEED: u32 = 1934;

/// A layer at tile coordinates `(u, v)`: its height (0..1) and linear albedo.
type Layer = fn(u: f32, v: f32, seed: u32) -> (f32, [f32; 3]);

/// Sand: broad swells and fine grain.
fn sand(u: f32, v: f32, seed: u32) -> (f32, [f32; 3]) {
    let (light, dark) = ([0.48, 0.43, 0.28], [0.23, 0.19, 0.12]);
    let grain = fbm(u, v, 64, 2, 0.5, seed + 1) * 0.5 + 0.5;
    let broad = fbm(u, v, 4, 4, 0.5, seed + 2) * 0.5 + 0.5;
    let h = 0.225 + broad * 0.4 + grain * 0.15;
    (h, mix3(dark, light, broad * 0.6 + 0.125 + grain * 0.15))
}

/// Weed: leaves over dark ground.
fn weed(u: f32, v: f32, seed: u32) -> (f32, [f32; 3]) {
    let (d1, _, id) = cellular(u, v, 14, seed);
    let leaf = 1.0 - smooth(0.25, 0.55, d1);
    let ground = fbm(u, v, 8, 4, 0.55, seed + 3) * 0.5 + 0.5;
    let h = (ground * 0.5 + leaf * 0.5 * (0.6 + 0.4 * unit(id))).clamp(0.0, 1.0);
    let leaf_col = mix3([0.20, 0.12, 0.05], [0.10, 0.17, 0.05], unit(id));
    (h, mix3(scale3([0.09, 0.11, 0.05], 0.7 + 0.6 * ground), leaf_col, leaf))
}

/// Pebbles in silt.
fn pebbles(u: f32, v: f32, seed: u32) -> (f32, [f32; 3]) {
    let (stone, fill) = ([0.36, 0.33, 0.28], [0.17, 0.15, 0.11]);
    let grit = fbm(u, v, 82, 2, 0.6, seed + 1);
    let (d1, _, id) = cellular(u + grit * 0.003, v, 9, seed);
    let dome = (1.0 - d1 / (0.12 + 0.38 * unit(id))).max(0.0);
    let stone_h = dome.sqrt();
    let is_stone = smooth(0.08, 0.58, stone_h);
    let fine = fbm(u, v, 7, 4, 0.6, seed + 2) + grit * 0.45;
    let h = 0.21 + stone_h * 0.43 + fine * 0.26;
    let col = mix3(
        scale3(fill, 0.71 + 0.55 * fine),
        scale3(stone, 0.36 + 0.47 * unit(id.rotate_left(16)) + 0.2 * grit),
        is_stone,
    );
    (h, col)
}

/// Mip 0 of a layer ([`SIZE`] square): `R8G8B8A8_SRGB`, A = height.
fn texels(layer: Layer) -> Vec<u8> {
    let n = SIZE as usize;
    (0..n * n)
        .flat_map(|i| {
            let (x, y) = ((i % n) as f32 + 0.5, (i / n) as f32 + 0.5);
            let (height, c) = layer(x / n as f32, y / n as f32, SEED);
            let height = (height.clamp(0.0, 1.0) * 255.0).round() as u8;
            [srgb_encode(c[0]), srgb_encode(c[1]), srgb_encode(c[2]), height]
        })
        .collect()
}

/// The three layers: sand, weed, pebbles.
pub fn layers() -> [Vec<u8>; 3] {
    [sand as Layer, weed, pebbles].map(texels)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every layer tiles: the step across the wrap edge is like a step
    /// inside (the GPU's 2x2 box mips of a power-of-two tile never cross its
    /// edge, so they tile as mip 0 does). And the heights use their range.
    #[test]
    fn layers_tile_and_have_relief() {
        let n = SIZE as usize;
        for (k, img) in layers().iter().enumerate() {
            for c in 0..4 {
                for vertical in [false, true] {
                    let at = |along: usize, i: usize| {
                        let (x, y) = if vertical { (along, i) } else { (i, along) };
                        img[(y * n + x) * 4 + c] as f64
                    };
                    let step = |i: usize| (0..n).map(|a| (at(a, i) - at(a, (i + 1) % n)).abs()).sum::<f64>() / n as f64;
                    let inside = (0..n - 1).map(step).sum::<f64>() / (n - 1) as f64;
                    let edge = step(n - 1);
                    assert!(
                        edge <= inside * 2.5 + 1.0,
                        "layer {k} channel {c}: {edge:.2} across the edge, {inside:.2} inside"
                    );
                }
            }
            let heights = || img.chunks(4).map(|p| p[3]);
            let (lo, hi) = (heights().min().unwrap(), heights().max().unwrap());
            assert!(hi - lo > 60, "layer {k}: heights {lo}..{hi}");
        }
    }
}
