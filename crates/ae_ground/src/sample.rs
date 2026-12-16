//! The ground under a point, as the renderer draws it, for the sim.
//!
//! [`bed`] samples a [`GroundVersion`] where the client module draws its
//! terrain and slopes (`client/skirmish`: `terrain_common.glsl`'s
//! `sampleHeight` and `groundNormalAt`, `ground_slopes.comp`): the height
//! of each corner of the cell grid is the mean of the (up to four) cells
//! around it; the point's height is the four corners around it filtered
//! bilinearly; each corner's slope is a 3×3 Sobel over the corners' heights
//! (the [1 2 1] weights across, the edge corners repeated past the map),
//! filtered the same way, and the normal is `normalize(-sx, 1, -sz)`.
//!
//! The arithmetic follows the sim's float rules (no fused multiply-add,
//! nothing but `+ - * /` and `sqrt`), so the result is the same on every
//! peer. It matches the renderer's to the GPU's precision, not bit for bit
//! (its heights are normalised, its filter weights fixed-point and its
//! slopes RG16F).

use crate::version::{GroundVersion, NO_WATER};

/// What a point stands on: its height (world units, metres) and the
/// horizontal parts of the surface's unit normal along the grid's x
/// (`nx`) and y (`nz`, the world's z); the up part is
/// `sqrt(1 - nx² - nz²)`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sample {
    pub y: f32,
    pub nx: f32,
    pub nz: f32,
}

/// World height of corner `(cx, cy)` (clamped to `0..=cells`): the mean of
/// the cells around it, metres.
fn corner(v: &GroundVersion, cx: i32, cy: i32) -> f32 {
    let (cx, cy) = (cx.clamp(0, v.cells_x), cy.clamp(0, v.cells_y));
    let (mut sum, mut n) = (0.0f32, 0.0f32);
    for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
        let (x, y) = (cx - dx, cy - dy);
        if x >= 0 && y >= 0 && x < v.cells_x && y < v.cells_y {
            sum += v.bed(x, y) as f32 * 0.1;
            n += 1.0;
        }
    }
    sum / n
}

/// The heights of the `N` by `N` corners from `(cx, cy)` on, `[row][column]`:
/// [`corner`]'s, bit for bit. `M` is `N + 1`, the cells a side around them.
/// Away from the map's edge each of those cells is read once, where `corner`
/// by `corner` would read most of them four times.
#[inline]
pub(crate) fn corners<const N: usize, const M: usize>(v: &GroundVersion, cx: i32, cy: i32) -> [[f32; N]; N] {
    const { assert!(M == N + 1) };
    let mut h = [[0.0f32; N]; N];
    if cx < 1 || cy < 1 || cx + N as i32 > v.cells_x || cy + N as i32 > v.cells_y {
        for (j, row) in h.iter_mut().enumerate() {
            for (i, c) in row.iter_mut().enumerate() {
                *c = corner(v, cx + i as i32, cy + j as i32);
            }
        }
        return h;
    }
    let cells = v.bed_block::<M>(cx - 1, cy - 1).map(|row| row.map(|c| c as f32 * 0.1));
    for (j, row) in h.iter_mut().enumerate() {
        let (above, below) = (&cells[j], &cells[j + 1]);
        for (i, c) in row.iter_mut().enumerate() {
            // In `corner`'s order.
            *c = (below[i + 1] + below[i] + above[i + 1] + above[i]) / 4.0;
        }
    }
    h
}

/// `a` to `b` by `t`.
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// The bed at world `(x, y)` on cells of `cell_size` world units (clamped
/// to the map): its height and normal, as the renderer draws the terrain.
pub fn bed(v: &GroundVersion, cell_size: f32, x: f32, y: f32) -> Sample {
    let gx = (x / cell_size).clamp(0.0, v.cells_x as f32);
    let gy = (y / cell_size).clamp(0.0, v.cells_y as f32);
    // The cell whose corners surround the point (the last one on the
    // map's far edges) and where in it the point lies.
    let (ix, iy) = ((gx as i32).min(v.cells_x - 1), (gy as i32).min(v.cells_y - 1));
    let (fx, fy) = (gx - ix as f32, gy - iy as f32);
    // Corners ix - 1 ..= ix + 2 across, iy - 1 ..= iy + 2 down: the four
    // around the point and the ring their Sobel reads.
    let h = corners::<4, 5>(v, ix - 1, iy - 1);
    // The Sobel slopes (metres a world unit) of corner (i, j), 1..=2 each.
    let scale = 1.0 / (8.0 * cell_size);
    let slope = |i: usize, j: usize| -> (f32, f32) {
        let sx = (h[j - 1][i + 1] + 2.0 * h[j][i + 1] + h[j + 1][i + 1])
            - (h[j - 1][i - 1] + 2.0 * h[j][i - 1] + h[j + 1][i - 1]);
        let sz = (h[j + 1][i - 1] + 2.0 * h[j + 1][i] + h[j + 1][i + 1])
            - (h[j - 1][i - 1] + 2.0 * h[j - 1][i] + h[j - 1][i + 1]);
        (sx * scale, sz * scale)
    };
    let [s00, s10, s01, s11] = [slope(1, 1), slope(2, 1), slope(1, 2), slope(2, 2)];
    let sx = lerp(lerp(s00.0, s10.0, fx), lerp(s01.0, s11.0, fx), fy);
    let sz = lerp(lerp(s00.1, s10.1, fx), lerp(s01.1, s11.1, fx), fy);
    let len = ae_math::sqrt(sx * sx + 1.0 + sz * sz);
    Sample {
        y: lerp(lerp(h[1][1], h[1][2], fx), lerp(h[2][1], h[2][2], fx), fy),
        nx: -sx / len,
        nz: -sz / len,
    }
}

/// The height of the bed at world `(x, y)`: [`bed`]'s `y`, the same bits,
/// without its normal.
pub fn height(v: &GroundVersion, cell_size: f32, x: f32, y: f32) -> f32 {
    let gx = (x / cell_size).clamp(0.0, v.cells_x as f32);
    let gy = (y / cell_size).clamp(0.0, v.cells_y as f32);
    let (ix, iy) = ((gx as i32).min(v.cells_x - 1), (gy as i32).min(v.cells_y - 1));
    let (fx, fy) = (gx - ix as f32, gy - iy as f32);
    let h = corners::<2, 3>(v, ix, iy);
    lerp(lerp(h[0][0], h[0][1], fx), lerp(h[1][0], h[1][1], fx), fy)
}

/// What a surface mover (a ship, a hovercraft) stands on at world
/// `(x, y)`: the water level, its normal straight up, where the water is
/// above the [`bed`] (the renderer raises such units to it the same way);
/// else the bed.
pub fn surface(v: &GroundVersion, cell_size: f32, x: f32, y: f32) -> Sample {
    let b = bed(v, cell_size, x, y);
    if v.water_level == NO_WATER {
        return b;
    }
    let water = v.water_level as f32 * 0.1;
    match water > b.y {
        true => Sample {
            y: water,
            nx: 0.0,
            nz: 0.0,
        },
        false => b,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CELL: f32 = 8.0;

    /// A dry map of `cx` by `cy` cells whose bed (decimetres) is `bed(x, y)`.
    fn map(cx: i32, cy: i32, water_level: i16, bed: impl Fn(i32, i32) -> i16) -> GroundVersion {
        let cells: Vec<i16> = (0..cy)
            .flat_map(|y| (0..cx).map(move |x| (x, y)))
            .map(|(x, y)| bed(x, y))
            .collect();
        let n = cells.len();
        GroundVersion::from_flat(
            cx,
            cy,
            &cells,
            &vec![0; n],
            &vec![0; n],
            water_level,
            water_level != NO_WATER,
        )
    }

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() <= 1e-5 * (1.0 + b.abs())
    }

    #[test]
    fn flat_ground_is_level_everywhere() {
        let v = map(9, 7, NO_WATER, |_, _| 250);
        for (x, y) in [(0.0, 0.0), (3.3, 17.9), (71.9, 55.9), (72.0, 56.0), (-5.0, 1e6)] {
            let s = bed(&v, CELL, x, y);
            assert_eq!((s.y, s.nx, s.nz), (25.0, 0.0, 0.0), "at ({x}, {y})");
        }
    }

    /// A plane's corners are the plane, so inside the map (where the Sobel
    /// reads no repeated edge corner) the sample is the plane and its
    /// normal; on the edge the repeated corners halve the slope across it.
    #[test]
    fn a_plane_gives_its_height_and_normal() {
        // 3 dm a cell along x, -2 along y.
        let v = map(16, 16, NO_WATER, |x, y| (1000 + 3 * x - 2 * y) as i16);
        let (ax, az) = (0.3 / CELL, -0.2 / CELL);
        let len = ae_math::sqrt(ax * ax + 1.0 + az * az);
        for (x, y) in [(20.0, 20.0), (37.5, 61.25), (100.0, 100.0), (64.0, 16.0)] {
            let s = bed(&v, CELL, x, y);
            // The corners sit between cells: corner (cx, cy) is the plane at
            // cell (cx - 0.5, cy - 0.5).
            let want = (1000.0 + 3.0 * (x / CELL - 0.5) - 2.0 * (y / CELL - 0.5)) * 0.1;
            assert!(close(s.y, want), "height at ({x}, {y}): {} vs {want}", s.y);
            assert!(
                close(s.nx, -ax / len) && close(s.nz, -az / len),
                "normal at ({x}, {y}): {s:?}"
            );
        }
        // On the edge (corner 0) the Sobel reads corner 0 for corner -1, and
        // corner 0 averages only the cells on the map: a gentler slope the
        // same way.
        let edge = bed(&v, CELL, 0.0, 64.0);
        assert!(edge.nx < 0.0 && edge.nx > -ax / len, "{edge:?}");
    }

    /// Every block of corners, the map's edges and the pages' borders among
    /// them, holds the bits `corner` gives one at a time.
    #[test]
    fn corners_are_the_corner_of_each() {
        let bits = |h: f32| h.to_bits();
        for (cx, cy) in [(1, 1), (2, 3), (5, 4), (131, 69)] {
            let v = map(cx, cy, NO_WATER, |x, y| ((x * 7919 + y * 104_729) % 5000 - 1500) as i16);
            for y in -1..=cy {
                for x in -1..=cx {
                    let one = |i: usize, j: usize| bits(corner(&v, x + i as i32, y + j as i32));
                    let four: [[u32; 4]; 4] = std::array::from_fn(|j| std::array::from_fn(|i| one(i, j)));
                    assert_eq!(corners::<4, 5>(&v, x, y).map(|r| r.map(bits)), four, "at ({x}, {y})");
                    let two: [[u32; 2]; 2] = std::array::from_fn(|j| std::array::from_fn(|i| one(i, j)));
                    assert_eq!(corners::<2, 3>(&v, x, y).map(|r| r.map(bits)), two, "at ({x}, {y})");
                }
            }
        }
    }

    /// The height is continuous across cell borders (the four corners
    /// around a point change there, the value does not).
    #[test]
    fn the_height_is_continuous_across_cells() {
        let v = map(12, 12, NO_WATER, |x, y| ((x * 97 + y * 31) % 400) as i16);
        for k in 1..11 {
            let at = k as f32 * CELL;
            let (below, on) = (bed(&v, CELL, at - 1e-3, 40.0), bed(&v, CELL, at, 40.0));
            assert!((below.y - on.y).abs() < 1e-2, "x border {k}: {} vs {}", below.y, on.y);
            let (below, on) = (bed(&v, CELL, 40.0, at - 1e-3), bed(&v, CELL, 40.0, at));
            assert!((below.y - on.y).abs() < 1e-2, "y border {k}: {} vs {}", below.y, on.y);
        }
    }

    /// A surface mover stands on the water where it covers the bed, level,
    /// and on the bed where the bed is higher; dry maps and bed movers
    /// always on the bed.
    #[test]
    fn surface_movers_stand_on_the_water() {
        // A bank: the bed rises 40 dm a cell along x through the level (100).
        let v = map(16, 4, 100, |x, _| (40 * x) as i16);
        let deep = surface(&v, CELL, 4.0, 16.0);
        assert_eq!((deep.y, deep.nx, deep.nz), (10.0, 0.0, 0.0));
        assert!(bed(&v, CELL, 4.0, 16.0).y < 10.0);
        let land = surface(&v, CELL, 100.0, 16.0);
        assert_eq!(land, bed(&v, CELL, 100.0, 16.0));
        assert!(land.y > 10.0 && land.nx < 0.0, "{land:?}");
        let dry = map(16, 4, NO_WATER, |x, _| (40 * x) as i16);
        assert_eq!(surface(&dry, CELL, 4.0, 16.0), bed(&dry, CELL, 4.0, 16.0));
    }
}
