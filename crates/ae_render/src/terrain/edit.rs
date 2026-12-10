//! Terrain edits on the render side: the error pyramid and the height
//! range, which take changed cells of a ground ([`CellGround`]) and
//! produce the [`TerrainUpdate`] the renderer applies (texture regions
//! only, so a small edit uploads a few kilobytes). The editor keeps no
//! heightmap: it reads the corners from the grounds before and after the
//! edit.
//!
//! The textures are built from per-cell ground heights the way
//! [`Heightmap::from_cells`] builds them at load: corners average the
//! cells around them, normalised with the map's load-time scale and offset
//! (an edit may leave [0, 1]; the textures are float), so an edited map
//! has the same heights and pyramid as one built from scratch with the
//! same scale and offset. Each update carries the map's height range after
//! it ([`GroundRange`]), for the bakes the scene module runs over the
//! ground.
//!
//! [`Heightmap::from_cells`]: super::heightmap::Heightmap::from_cells

use super::cells::{CellGround, GroundRange, corner_sample, corner_world};
use super::heightmap::{PYRAMID_BASE_LEVEL, Pyramid, Rect};
use super::info::{TerrainInfo, TerrainUpdate};
use super::view::TerrainSource;
use crate::upload::Region;

pub struct TerrainEditor {
    pyramid: Pyramid,
    range: GroundRange,
    info: TerrainInfo,
    /// The map has materials ([`TerrainSource::has_materials`]).
    materials: bool,
}

/// The texels of `rect` (inclusive) of mip `mip`, which `texel` gives.
fn region<T: Copy>(mip: u32, rect: Rect, texel: impl Fn(usize, usize) -> T) -> Region {
    let (x0, y0, x1, y1) = rect;
    let mut bytes = Vec::with_capacity((x1 - x0 + 1) * (y1 - y0 + 1) * size_of::<T>());
    for y in y0..=y1 {
        for x in x0..=x1 {
            let v = texel(x, y);
            // Safety: plain-old-data (floats and bytes) only.
            bytes.extend_from_slice(unsafe {
                std::slice::from_raw_parts((&v as *const T).cast::<u8>(), size_of::<T>())
            });
        }
    }
    Region {
        mip,
        x: x0 as u32,
        y: y0 as u32,
        width: (x1 - x0 + 1) as u32,
        height: (y1 - y0 + 1) as u32,
        bytes,
    }
}

impl TerrainEditor {
    /// An editor of `source`'s textures as made (the renderer's textures
    /// hold the same).
    pub fn new(source: &TerrainSource) -> Self {
        Self {
            pyramid: source.pyramid.clone(),
            range: source.range.clone(),
            info: source.info,
            materials: source.has_materials(),
        }
    }

    pub fn pyramid(&self) -> &Pyramid {
        &self.pyramid
    }

    /// The map's lowest and highest world height now.
    pub fn range(&self) -> [f32; 2] {
        self.range.range()
    }

    /// The cells in `rects` (inclusive cell rectangles `(x0, y0, x1, y1)`,
    /// clipped to the map) changed from `before` to `after` (the grounds
    /// the textures showed and will show; they agree outside the
    /// rectangles). Returns the regions to upload, a few per rectangle
    /// (`None` if every rectangle misses the map).
    pub fn edit(
        &mut self,
        version: u32,
        rects: &[(i32, i32, i32, i32)],
        before: &dyn CellGround,
        after: &dyn CellGround,
    ) -> Option<TerrainUpdate> {
        let (scale, offset) = (self.info.height_scale, self.info.height_offset);
        self.edit_from(version, rects, |x, y| corner_world(before, scale, offset, x, y), after)
    }

    /// [`Self::edit`] with the textures' corners before the edit given as
    /// world heights (`was(x, y)`, clamped beyond the map, as
    /// [`Heightmap::sampler`]): for a map that was not made from cells
    /// ([`super::view::SourceGround::Corners`]).
    ///
    /// [`Heightmap::sampler`]: super::heightmap::Heightmap::sampler
    pub fn edit_from(
        &mut self,
        version: u32,
        rects: &[(i32, i32, i32, i32)],
        was: impl Fn(usize, usize) -> f32,
        after: &dyn CellGround,
    ) -> Option<TerrainUpdate> {
        let (cx, cy) = (self.info.cells.0 as usize, self.info.cells.1 as usize);
        debug_assert_eq!(after.cells(), (cx, cy), "the ground has the map's cells");
        let clip = |v: i32, n: usize| v.clamp(0, n as i32 - 1) as usize;
        let cells: Vec<Rect> = rects
            .iter()
            .filter(|&&(x0, y0, x1, y1)| x1 >= 0 && y1 >= 0 && x0 < cx as i32 && y0 < cy as i32 && x1 >= x0 && y1 >= y0)
            .map(|&(x0, y0, x1, y1)| (clip(x0, cx), clip(y0, cy), clip(x1, cx), clip(y1, cy)))
            .collect();
        if cells.is_empty() {
            return None;
        }
        // A cell moves its four corners.
        let corners: Vec<Rect> = cells.iter().map(|&(x0, y0, x1, y1)| (x0, y0, x1 + 1, y1 + 1)).collect();
        let (scale, offset) = (self.info.height_scale, self.info.height_offset);
        let h = |x: usize, y: usize| corner_world(after, scale, offset, x, y);
        let change = self.pyramid.update((cx, cy), h, was, &corners);
        self.range.update(&corners, h);
        let mut update = TerrainUpdate {
            version,
            range: self.range.range(),
            ..TerrainUpdate::default()
        };
        update.heights = corners
            .iter()
            .map(|&r| region(0, r, |x, y| corner_sample(after, scale, offset, x, y)))
            .collect();
        for (i, rects) in change.levels.iter().enumerate() {
            let side = self.pyramid.root_cells >> (PYRAMID_BASE_LEVEL as usize + i);
            let level = &self.pyramid.levels[i];
            update
                .pyramid
                .extend(rects.iter().map(|&r| region(i as u32, r, |x, y| level[y * side + x])));
        }
        for (i, rects) in change.errors.iter().enumerate() {
            let side = self.pyramid.root_cells >> (i + 1);
            let errors = &self.pyramid.errors[i];
            update
                .errors
                .extend(rects.iter().map(|&r| region(i as u32, r, |x, y| errors[y * side + x])));
        }
        if self.materials {
            update.materials = cells
                .iter()
                .map(|&r| region(0, r, |x, y| after.material(x, y)))
                .collect();
        }
        Some(update)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::terrain::cells::CellArray;
    use crate::terrain::heightmap::{Heightmap, build_pyramid};
    use std::sync::Arc;

    /// Cell heights of a small test map; each bump sets a rectangle (later
    /// ones win).
    fn ground(x: usize, y: usize, bumps: &[(Rect, f32)]) -> f32 {
        let base = ((x * 37 + y * 11) % 23) as f32 * 1.5 + y as f32 * 0.25;
        bumps
            .iter()
            .rev()
            .find(|((x0, y0, x1, y1), _)| (*x0..=*x1).contains(&x) && (*y0..=*y1).contains(&y))
            .map_or(base, |b| b.1)
    }

    fn cells_of(cells: (usize, usize), bumps: &[(Rect, f32)], material: u8) -> CellArray {
        CellArray::new(
            cells,
            |x, y| ground(x, y, bumps),
            |x, y| {
                if bumps.is_empty() {
                    ((y * cells.0 + x) % 5) as u8
                } else {
                    material
                }
            },
        )
    }

    /// The map built the old way from the cells: the corner heightmap, its
    /// pyramid.
    fn reference(cells: (usize, usize), bumps: &[(Rect, f32)], scale_offset: (f32, f32)) -> (Heightmap, Pyramid) {
        let (hm, scale, offset) = Heightmap::from_cells(cells, |x, y| ground(x, y, bumps), Some(scale_offset));
        let pyramid = build_pyramid(hm.cells(), hm.sampler(scale, offset));
        (hm, pyramid)
    }

    fn bits(d: &[f32]) -> Vec<u32> {
        d.iter().map(|v| v.to_bits()).collect()
    }

    fn pyramid_bits(p: &Pyramid) -> (Vec<Vec<[u32; 4]>>, Vec<Vec<u32>>) {
        (
            p.levels
                .iter()
                .map(|l| l.iter().map(|v| v.map(f32::to_bits)).collect())
                .collect(),
            p.errors.iter().map(|l| bits(l)).collect(),
        )
    }

    /// A map made from cells has the textures, pyramid and range of the
    /// corner heightmap built from them; an edit leaves the pyramid and
    /// range exactly as a map built from scratch from the edited cells
    /// (with the load-time scale and offset), and the regions it returns
    /// hold those texels. The map spans several range tiles; the edits
    /// cross tile and block boundaries and lower the highest cell.
    #[test]
    fn edits_equal_a_map_built_from_the_edited_cells() {
        let cells = (150, 90);
        let start = TerrainSource::cells(Arc::new(cells_of(cells, &[], 0)), 8.0, None, None);
        let (scale, offset) = (start.info.height_scale, start.info.height_offset);
        let (hm, pyramid) = reference(cells, &[], (scale, offset));
        let (_, s0, o0) = Heightmap::from_cells(cells, |x, y| ground(x, y, &[]), None);
        assert_eq!((s0.to_bits(), o0.to_bits()), (scale.to_bits(), offset.to_bits()));
        assert_eq!(bits(&start.corner_samples()), bits(&hm.data), "the height texture");
        assert_eq!(pyramid_bits(&start.pyramid), pyramid_bits(&pyramid));
        assert_eq!(start.range.range(), pyramid.world_range());
        assert_eq!(start.range.range(), hm.world_range(scale, offset));
        assert_eq!(start.materials().unwrap()[151], (151 % 5) as u8);
        // The camera's ground: the same bits as the corner heightmap's.
        let corners = TerrainSource::corners(hm.clone(), pyramid.clone(), start.info);
        for p in [
            (0.0, 0.0),
            (-30.0, 17.5),
            (403.3, 299.9),
            (1199.0, 719.0),
            (5000.0, 9000.0),
        ] {
            let p = glam::Vec2::new(p.0, p.1);
            assert_eq!(start.height_at(p).to_bits(), corners.height_at(p).to_bits(), "at {p}");
        }
        let mut editor = TerrainEditor::new(&start);
        let mut shown = cells_of(cells, &[], 0);
        let mut bumps = Vec::new();
        let top = (0..cells.1)
            .flat_map(|y| (0..cells.0).map(move |x| (x, y)))
            .max_by(|a, b| ground(a.0, a.1, &[]).total_cmp(&ground(b.0, b.1, &[])))
            .unwrap();
        for (rect, h) in [
            ((10, 10, 14, 12), 90.0),
            ((0, 0, 2, 2), -20.0),
            ((145, 86, 149, 89), 3.0),
            ((60, 58, 70, 67), 140.0),
            ((60, 58, 70, 67), 1.0),
            ((top.0, top.1, top.0, top.1), 0.0),
            ((12, 8, 20, 11), 40.0),
        ] {
            bumps.push((rect, h));
            let after = cells_of(cells, &bumps, 9);
            let update = editor
                .edit(
                    7,
                    &[(rect.0 as i32, rect.1 as i32, rect.2 as i32, rect.3 as i32)],
                    &shown,
                    &after,
                )
                .unwrap();
            shown = after;
            let (fresh, pyramid) = reference(cells, &bumps, (scale, offset));
            assert_eq!(
                pyramid_bits(editor.pyramid()),
                pyramid_bits(&pyramid),
                "the pyramid after {rect:?}"
            );
            assert_eq!(update.range, pyramid.world_range(), "the height range after {rect:?}");
            assert_eq!(update.range, fresh.world_range(scale, offset));
            // The height region is the cells' corners, with the fresh map's
            // samples.
            let r = &update.heights[0];
            assert_eq!(
                (r.x, r.y, r.width, r.height),
                (
                    rect.0 as u32,
                    rect.1 as u32,
                    (rect.2 - rect.0 + 2) as u32,
                    (rect.3 - rect.1 + 2) as u32
                )
            );
            let texels: Vec<u8> = (rect.1..=rect.3 + 1)
                .flat_map(|y| (rect.0..=rect.2 + 1).map(move |x| (x, y)))
                .flat_map(|(x, y)| fresh.data[y * fresh.width + x].to_le_bytes())
                .collect();
            assert_eq!(r.bytes, texels, "the height region after {rect:?}");
            let m = &update.materials[0];
            assert!(m.bytes.iter().all(|&b| b == 9) && m.bytes.len() == (rect.2 - rect.0 + 1) * (rect.3 - rect.1 + 1));
            assert_eq!(
                update.pyramid.len(),
                start.pyramid.levels.len(),
                "every level has a block over the edit"
            );
        }
        // Several rectangles in one edit: the same as one at a time.
        let more = [((30, 30, 31, 31), 70.0), ((40, 5, 44, 6), -5.0), ((2, 38, 3, 43), 12.0)];
        bumps.extend(more);
        let rects: Vec<_> = more
            .iter()
            .map(|&((x0, y0, x1, y1), _)| (x0 as i32, y0 as i32, x1 as i32, y1 as i32))
            .collect();
        let after = cells_of(cells, &bumps, 9);
        let update = editor.edit(8, &rects, &shown, &after).unwrap();
        shown = after;
        let (fresh, pyramid) = reference(cells, &bumps, (scale, offset));
        assert_eq!(pyramid_bits(editor.pyramid()), pyramid_bits(&pyramid));
        assert_eq!(editor.range(), fresh.world_range(scale, offset));
        assert_eq!((update.heights.len(), update.materials.len()), (3, 3));
        // Clipped to the map; outside it, nothing.
        assert!(editor.edit(1, &[(-5, -5, -1, 3)], &shown, &shown).is_none());
        let u = editor
            .edit(1, &[(-5, -5, -1, 3), (148, -3, 160, 1)], &shown, &shown)
            .unwrap();
        assert_eq!(
            (u.heights[0].x, u.heights[0].y, u.heights[0].width, u.heights[0].height),
            (148, 0, 3, 3)
        );
    }
}
