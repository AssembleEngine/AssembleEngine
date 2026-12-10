//! The map as cells: [`CellGround`], the ground a client hands the
//! renderer (cell heights in metres and materials), the corner heights the
//! textures and the error pyramid derive from it on the fly, and
//! [`GroundRange`], the height range kept by tiles of corners so an edit
//! rescans only the tiles it touches.

use super::heightmap::{Heightmap, Rect};

/// A map's cells as the renderer reads them. The renderer keeps no copy
/// of the heights: it derives each corner (the mean of the cells around
/// it, [`Heightmap::corner`]) from the ground when it needs one.
pub trait CellGround: Send + Sync {
    /// Cells across and down.
    fn cells(&self) -> (usize, usize);
    /// The world height (metres) of cell `(x, y)` of the map.
    fn height(&self, x: usize, y: usize) -> f32;
    /// The material id of cell `(x, y)` of the map.
    fn material(&self, x: usize, y: usize) -> u8;
}

/// A ground held in two row-major arrays (tests and tools).
pub struct CellArray {
    pub cells: (usize, usize),
    pub heights: Vec<f32>,
    pub materials: Vec<u8>,
}

impl CellArray {
    pub fn new(
        cells: (usize, usize),
        height: impl Fn(usize, usize) -> f32,
        material: impl Fn(usize, usize) -> u8,
    ) -> Self {
        let all = || (0..cells.1).flat_map(move |y| (0..cells.0).map(move |x| (x, y)));
        Self {
            cells,
            heights: all().map(|(x, y)| height(x, y)).collect(),
            materials: all().map(|(x, y)| material(x, y)).collect(),
        }
    }
}

impl CellGround for CellArray {
    fn cells(&self) -> (usize, usize) {
        self.cells
    }

    fn height(&self, x: usize, y: usize) -> f32 {
        self.heights[y * self.cells.0 + x]
    }

    fn material(&self, x: usize, y: usize) -> u8 {
        self.materials[y * self.cells.0 + x]
    }
}

/// The normalised height of corner `(x, y)` of `ground` (clamped to the
/// map): the sample the height texture holds.
pub fn corner_sample(ground: &dyn CellGround, scale: f32, offset: f32, x: usize, y: usize) -> f32 {
    let cells = ground.cells();
    let (x, y) = (x.min(cells.0), y.min(cells.1));
    Heightmap::corner_normalised(cells, |x, y| ground.height(x, y), x, y, scale, offset)
}

/// The world height of corner `(x, y)` of `ground` (clamped to the map) as
/// the textures give it: the normalised sample × `scale` + `offset`, the
/// same bits as [`Heightmap::sampler`] of the map built from the cells.
pub fn corner_world(ground: &dyn CellGround, scale: f32, offset: f32, x: usize, y: usize) -> f32 {
    corner_sample(ground, scale, offset, x, y) * scale + offset
}

/// Side of [`GroundRange`]'s tiles, in corners: the ground's page size.
pub const RANGE_TILE: usize = 64;

/// The lowest and highest world height of a map's corners, kept per tile
/// of [`RANGE_TILE`]² corners (each corner in one tile): an edit rescans
/// the tiles its corners fall in, and the range folds the tiles. The
/// result has the same bits as the error pyramid's top block
/// ([`super::heightmap::Pyramid::world_range`]) and
/// [`Heightmap::world_range`] of the same samples.
#[derive(Clone, Debug)]
pub struct GroundRange {
    /// Corners across and down.
    corners: (usize, usize),
    tiles_x: usize,
    /// `(min, max)` per tile, row-major.
    tiles: Vec<[f32; 2]>,
}

impl GroundRange {
    /// The range of `corners` corners whose world heights `h` gives.
    pub fn new(corners: (usize, usize), h: impl Fn(usize, usize) -> f32) -> Self {
        let tiles_x = corners.0.div_ceil(RANGE_TILE);
        let tiles_y = corners.1.div_ceil(RANGE_TILE);
        let mut range = Self {
            corners,
            tiles_x,
            tiles: vec![[f32::MAX, f32::MIN]; tiles_x * tiles_y],
        };
        for ty in 0..tiles_y {
            for tx in 0..tiles_x {
                range.scan(tx, ty, &h);
            }
        }
        range
    }

    fn scan(&mut self, tx: usize, ty: usize, h: &impl Fn(usize, usize) -> f32) {
        let (x0, y0) = (tx * RANGE_TILE, ty * RANGE_TILE);
        let x1 = (x0 + RANGE_TILE).min(self.corners.0);
        let y1 = (y0 + RANGE_TILE).min(self.corners.1);
        let (mut lo, mut hi) = (f32::MAX, f32::MIN);
        for y in y0..y1 {
            for x in x0..x1 {
                let v = h(x, y);
                (lo, hi) = (lo.min(v), hi.max(v));
            }
        }
        self.tiles[ty * self.tiles_x + tx] = [lo, hi];
    }

    /// The corners in `rects` (inclusive, clipped to the map) changed: `h`
    /// gives the world heights after the change. Rescans each tile they
    /// touch once.
    pub fn update(&mut self, rects: &[Rect], h: impl Fn(usize, usize) -> f32) {
        let mut tiles: Vec<(usize, usize)> = Vec::new();
        for &(x0, y0, x1, y1) in rects {
            if x0 >= self.corners.0 || y0 >= self.corners.1 {
                continue;
            }
            let (x1, y1) = (x1.min(self.corners.0 - 1), y1.min(self.corners.1 - 1));
            for ty in y0 / RANGE_TILE..=y1 / RANGE_TILE {
                for tx in x0 / RANGE_TILE..=x1 / RANGE_TILE {
                    tiles.push((ty, tx));
                }
            }
        }
        tiles.sort_unstable();
        tiles.dedup();
        for (ty, tx) in tiles {
            self.scan(tx, ty, &h);
        }
    }

    /// The lowest and highest world height of the map.
    pub fn range(&self) -> [f32; 2] {
        self.tiles
            .iter()
            .fold([f32::MAX, f32::MIN], |[lo, hi], &[a, b]| [lo.min(a), hi.max(b)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::terrain::heightmap::build_pyramid;

    /// The tiled range equals the pyramid's top block and the heightmap's
    /// range, fresh and after edits that lower the highest corner and
    /// straddle tile boundaries.
    #[test]
    fn the_tiled_range_equals_the_pyramid_s() {
        let cells = (150usize, 90usize);
        let base = |x: usize, y: usize| ((x * 37 + y * 11) % 23) as f32 * 1.5 + y as f32 * 0.25;
        let mut ground = CellArray::new(cells, base, |_, _| 0);
        let (hm, scale, offset) = Heightmap::from_cells(cells, |x, y| ground.height(x, y), None);
        let corners = (cells.0 + 1, cells.1 + 1);
        let mut range = GroundRange::new(corners, |x, y| corner_world(&ground, scale, offset, x, y));
        assert_eq!(range.range(), hm.world_range(scale, offset));
        assert_eq!(
            range.range(),
            build_pyramid(hm.cells(), hm.sampler(scale, offset)).world_range()
        );
        let top = (0..cells.1)
            .flat_map(|y| (0..cells.0).map(move |x| (x, y)))
            .max_by(|a, b| ground.height(a.0, a.1).total_cmp(&ground.height(b.0, b.1)))
            .unwrap();
        for (x0, y0, x1, y1, h) in [
            // Raise across the tile corner at (64, 64).
            (60, 60, 70, 68, 90.0),
            // Lower it again under everything.
            (60, 60, 70, 68, -10.0),
            // Lower the highest cell.
            (top.0, top.1, top.0, top.1, 0.0),
            // The map's last row and column.
            (140, 85, 149, 89, 55.5),
        ] {
            for y in y0..=y1 {
                for x in x0..=x1 {
                    ground.heights[y * cells.0 + x] = h;
                }
            }
            range.update(&[(x0, y0, x1 + 1, y1 + 1)], |x, y| {
                corner_world(&ground, scale, offset, x, y)
            });
            let (hm, _, _) = Heightmap::from_cells(cells, |x, y| ground.height(x, y), Some((scale, offset)));
            assert_eq!(range.range(), hm.world_range(scale, offset), "after {x0},{y0}");
            assert_eq!(
                range.range(),
                build_pyramid(hm.cells(), hm.sampler(scale, offset)).world_range(),
                "after {x0},{y0}"
            );
        }
    }
}
