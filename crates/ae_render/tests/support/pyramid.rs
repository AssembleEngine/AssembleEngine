//! The CPU reference of the terrain LOD's error pyramid, which the client
//! module builds on the GPU (`client/skirmish/src/pyramid.rs`,
//! `ground_pyramid.comp`): the GPU tests compare its images with this.
//! Not in the engine's runtime path.

#![allow(dead_code)]

/// An inclusive rectangle `(x0, y0, x1, y1)` of samples.
pub type Rect = (usize, usize, usize, usize);

/// Lowest pyramid level stored on the GPU (level L = blocks of 2^L x 2^L cells).
pub const PYRAMID_BASE_LEVEL: u32 = 2;

/// Per-block statistics over the map padded to a power-of-two square of `root_cells`.
/// Level L block = (min height, max height, E_L, max E_{L-2} over the block), where E_L is
/// the max deviation of the true heights from either triangulation of the block
/// corners, i.e. the geometric error of a mesh with vertex spacing 2^L, at least
/// E_0 of its cells ([`cell_error`]).
/// `levels[i]` is level `PYRAMID_BASE_LEVEL + i`, `(root_cells >> L)^2` texels.
#[derive(Clone)]
pub struct Pyramid {
    pub root_cells: usize,
    pub levels: Vec<Vec<[f32; 4]>>,
    /// `errors[i]` = (E_l, max E_0 of its cells) for l = i + 1 (blocks of 2^l cells,
    /// `(root_cells >> l)^2` values). Lets the LOD
    /// test look only at the blocks a triangle actually overlaps.
    pub errors: Vec<Vec<[f32; 2]>>,
}

impl Pyramid {
    /// The lowest and highest world height of the map (the top block's).
    pub fn world_range(&self) -> [f32; 2] {
        let [lo, hi, _, _] = self.levels.last().expect("the pyramid has a top level")[0];
        [lo, hi]
    }
}

/// E_0 of cell `(x, y)`: how far its bilinear ground is from either diagonal
/// split, at its middle.
fn cell_error(h: &impl Fn(usize, usize) -> f32, x: usize, y: usize) -> f32 {
    ((h(x, y) - h(x + 1, y)) - (h(x, y + 1) - h(x + 1, y + 1))).abs() * 0.25
}

/// The corner heights of the level-`l` block `(bx, by)` of a map of
/// `cells` cells (world heights from `h`, which clamps beyond the map) and
/// the samples its stats read: up to its far corners, clamped to the map
/// (nodes beyond it are clamped copies, so they are skipped).
fn block_frame(
    h: &impl Fn(usize, usize) -> f32,
    cells: (usize, usize),
    l: u32,
    bx: usize,
    by: usize,
) -> ([f32; 4], Rect) {
    let (cx, cy) = cells;
    let s = 1usize << l;
    let (x0, y0) = (bx * s, by * s);
    let c = [h(x0, y0), h(x0 + s, y0), h(x0, y0 + s), h(x0 + s, y0 + s)];
    let xe = (x0 + s).min(cx.max(x0));
    let ye = (y0 + s).min(cy.max(y0));
    (c, (x0, y0, xe, ye))
}

/// `(min, max, E_l)` of the level-`l` block `(bx, by)` (2^l cells a side)
/// of a map of `cells` cells, with world heights from `h` (which clamps
/// beyond the map). The one definition both the full build and the
/// incremental update use, so they agree bit for bit.
fn block_stats(h: &impl Fn(usize, usize) -> f32, cells: (usize, usize), l: u32, bx: usize, by: usize) -> [f32; 3] {
    let (c, area) = block_frame(h, cells, l, bx, by);
    scan(h, c, (bx << l, by << l), 1 << l, area)
}

/// `(min, max, largest deviation)` of the samples `rows` (inclusive) of
/// the block at `origin`, `s` cells a side, with corner heights `c`.
fn scan(h: &impl Fn(usize, usize) -> f32, c: [f32; 4], origin: (usize, usize), s: usize, rows: Rect) -> [f32; 3] {
    let (x0, y0) = origin;
    let (mut lo, mut hi, mut err) = (f32::MAX, f32::MIN, 0.0f32);
    for y in rows.1..=rows.3 {
        let ty = (y - y0) as f32 / s as f32;
        for x in rows.0..=rows.2 {
            let tx = (x - x0) as f32 / s as f32;
            let v = h(x, y);
            // The mesh is triangles, not bilinear patches: measure against
            // both diagonal splits of the block (whichever LEB uses), which
            // across sharp features deviates up to ~2x more than bilinear.
            let [c00, c10, c01, c11] = c;
            let diag_a = if tx >= ty {
                c00 + (c10 - c00) * tx + (c11 - c10) * ty
            } else {
                c00 + (c11 - c01) * tx + (c01 - c00) * ty
            };
            let diag_b = if tx + ty <= 1.0 {
                c00 + (c10 - c00) * tx + (c01 - c00) * ty
            } else {
                c11 + (c11 - c01) * (tx - 1.0) + (c11 - c10) * (ty - 1.0)
            };
            err = err.max((v - diag_a).abs()).max((v - diag_b).abs());
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    [lo, hi, err]
}

/// Level-`l` pyramid entry of block `i` (row-major, `n` a side): its own
/// stats and the largest `E_{l-2}` among its 4x4 sub-blocks.
fn level_entry(stats: [f32; 3], fine_error: impl Fn(usize, usize) -> f32, n: usize, i: usize) -> [f32; 4] {
    let (bx, by) = (i % n, i / n);
    let mut e2 = 0.0f32;
    for y in 0..4 {
        for x in 0..4 {
            e2 = e2.max(fine_error(bx * 4 + x, by * 4 + y));
        }
    }
    let [lo, hi, e] = stats;
    [lo, hi, e, e2]
}

/// The pyramid of a map of `cells` cells whose sample `(x, y)` has the
/// world height `h(x, y)` (clamped beyond the map, as
/// [`Heightmap::sampler`]).
pub fn build_pyramid(cells: (usize, usize), h: impl Fn(usize, usize) -> f32 + Sync) -> Pyramid {
    let root_cells = cells
        .0
        .max(cells.1)
        .next_power_of_two()
        .max(1 << (PYRAMID_BASE_LEVEL + 2));
    let k = root_cells.trailing_zeros();
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get());

    // stats[L] for L in 0..=k as (min, max, E_L)
    let mut stats: Vec<Vec<[f32; 3]>> = Vec::new();
    for l in 0..=k {
        let n = root_cells >> l;
        let mut out = vec![[0.0f32; 3]; n * n];
        let rows_per = n.div_ceil(threads);
        let h = &h;
        std::thread::scope(|sc| {
            for (ci, chunk) in out.chunks_mut(rows_per * n).enumerate() {
                sc.spawn(move || {
                    for (i, o) in chunk.iter_mut().enumerate() {
                        *o = block_stats(h, cells, l, i % n, ci * rows_per + i / n);
                    }
                });
            }
        });
        stats.push(out);
    }
    // The largest E_0 per block, which its E_l is at least.
    let n = root_cells;
    for (i, s) in stats[0].iter_mut().enumerate() {
        s[2] = cell_error(&h, i % n, i / n);
    }
    let mut cell_errors = vec![stats[0].iter().map(|s| s[2]).collect::<Vec<f32>>()];
    for l in 1..=k as usize {
        let (n, fine) = (root_cells >> l, &cell_errors[l - 1]);
        let most = |i: usize| {
            let (x, y) = (2 * (i % n), 2 * (i / n));
            let at = |dx: usize, dy: usize| fine[(y + dy) * 2 * n + x + dx];
            at(0, 0).max(at(1, 0)).max(at(0, 1)).max(at(1, 1))
        };
        let coarse: Vec<f32> = (0..n * n).map(most).collect();
        for (s, &e) in stats[l].iter_mut().zip(&coarse) {
            s[2] = s[2].max(e);
        }
        cell_errors.push(coarse);
    }

    let levels = (PYRAMID_BASE_LEVEL..=k)
        .map(|l| {
            let n = root_cells >> l;
            let fine = &stats[(l - 2) as usize];
            (0..n * n)
                .map(|i| level_entry(stats[l as usize][i], |x, y| fine[y * n * 4 + x][2], n, i))
                .collect()
        })
        .collect();
    let errors = (stats[1..].iter().zip(&cell_errors[1..]))
        .map(|(l, cells)| l.iter().zip(cells).map(|(s, &e)| [s[2], e]).collect())
        .collect();
    Pyramid {
        root_cells,
        levels,
        errors,
    }
}
