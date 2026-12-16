//! Versions of the ground and the store that commits edits into them.
//!
//! A [`GroundVersion`] is the whole ground at one commit: per cell the bed
//! (the ground under any water, decimetres), whether the cell is blocked
//! and its material, each a [`Paged`] field, plus the map's one water
//! level. Versions share every page neither edited, so holding an old
//! version costs only the pages written since.
//!
//! The [`GroundStore`] holds the current version and a hash per page, and
//! [`GroundStore::commit`] applies a patch's ground part to it, rehashing
//! only the pages it wrote. Its digest hashes values only, never an
//! address or a refcount.

use std::sync::Arc;

use xxhash_rust::xxh3::{Xxh3, xxh3_64};

use crate::crater::{Crater, GroundCells};
use crate::edit::{CellEdit, apply_ground};
use crate::page::{PAGE, Page, PageSet, Paged, in_page};

/// The water level of a dry map.
pub const NO_WATER: i16 = i16::MIN;

/// The ground at one commit.
#[derive(Clone, Debug)]
pub struct GroundVersion {
    pub cells_x: i32,
    pub cells_y: i32,
    /// The ground's own commit count (not nav's terrain version).
    pub seq: u32,
    /// The water surface (decimetres); [`NO_WATER`] when dry.
    pub water_level: i16,
    /// Whether the map was flooded (it has water storage): a shape flag
    /// nav's digest needs, set even when no cell is under the level.
    pub wet: bool,
    bed: Paged<i16>,
    blocked: Paged<u8>,
    material: Paged<u8>,
}

/// One page of a version: its bed and blocked cells, the page's first
/// cell and the water level. Cells off the map are padding.
pub struct Tile<'a> {
    pub bed: &'a Page<i16>,
    pub blocked: &'a Page<u8>,
    pub origin: (i32, i32),
    pub water_level: i16,
}

/// A span of one row on one page: the first cell's x and the cells' bed
/// and blocked values.
pub struct RowSpan<'a> {
    pub x0: i32,
    pub bed: &'a [i16],
    pub blocked: &'a [u8],
}

impl GroundVersion {
    /// A version at `seq` 0 from row-major cells.
    #[allow(clippy::too_many_arguments)]
    pub fn from_flat(
        cells_x: i32,
        cells_y: i32,
        bed: &[i16],
        blocked: &[u8],
        material: &[u8],
        water_level: i16,
        wet: bool,
    ) -> Self {
        Self {
            cells_x,
            cells_y,
            seq: 0,
            water_level,
            wet,
            bed: Paged::from_flat(cells_x, cells_y, bed),
            blocked: Paged::from_flat(cells_x, cells_y, blocked),
            material: Paged::from_flat(cells_x, cells_y, material),
        }
    }

    /// Ground under any water at `(x, y)`, decimetres.
    #[inline]
    pub fn bed(&self, x: i32, y: i32) -> i16 {
        self.bed.get(x, y)
    }
    /// The bed of the `N` by `N` cells from `(x, y)` on, `[row][column]`,
    /// decimetres; all must lie on the map.
    #[inline]
    pub(crate) fn bed_block<const N: usize>(&self, x: i32, y: i32) -> [[i16; N]; N] {
        self.bed.block(x, y)
    }
    /// What lies on top at `(x, y)`: the water surface over the bed, or the
    /// bed where it is higher or the map is dry.
    #[inline]
    pub fn surface(&self, x: i32, y: i32) -> i16 {
        self.bed(x, y).max(self.water_level)
    }
    /// Water depth over `(x, y)`, decimetres; 0 when dry.
    #[inline]
    pub fn depth(&self, x: i32, y: i32) -> i16 {
        (self.water_level as i32 - self.bed(x, y) as i32).max(0) as i16
    }
    #[inline]
    pub fn blocked(&self, x: i32, y: i32) -> bool {
        self.blocked.get(x, y) != 0
    }
    #[inline]
    pub fn material(&self, x: i32, y: i32) -> u8 {
        self.material.get(x, y)
    }

    pub fn pages_x(&self) -> i32 {
        self.bed.pages_x()
    }
    pub fn pages_y(&self) -> i32 {
        self.bed.pages_y()
    }
    pub fn page_count(&self) -> usize {
        self.bed.page_count()
    }
    /// The page holding cell `(x, y)`.
    #[inline]
    pub fn page_of(&self, x: i32, y: i32) -> usize {
        self.bed.page_of(x, y)
    }

    /// Page `(px, py)`.
    pub fn tile(&self, px: i32, py: i32) -> Tile<'_> {
        Tile {
            bed: self.bed.page(px, py),
            blocked: self.blocked.page(px, py),
            origin: (px * PAGE, py * PAGE),
            water_level: self.water_level,
        }
    }

    /// Row `y` from `x0` to `x1` (exclusive, clamped to the map), a span
    /// per page.
    pub fn row(&self, y: i32, x0: i32, x1: i32) -> impl Iterator<Item = RowSpan<'_>> {
        self.bed
            .row(y, x0, x1)
            .zip(self.blocked.row(y, x0, x1))
            .map(|((x0, bed), (_, blocked))| RowSpan { x0, bed, blocked })
    }

    /// Whether page `p` of all three fields is the same allocation in both
    /// versions. A reader's shortcut; the sim never asks it.
    pub fn same_page(&self, other: &Self, p: usize) -> bool {
        self.bed.same_page(&other.bed, p)
            && self.blocked.same_page(&other.blocked, p)
            && self.material.same_page(&other.material, p)
    }

    pub(crate) fn bed_field_mut(&mut self) -> &mut Paged<i16> {
        &mut self.bed
    }
    pub(crate) fn blocked_field_mut(&mut self) -> &mut Paged<u8> {
        &mut self.blocked
    }
    pub(crate) fn material_field_mut(&mut self) -> &mut Paged<u8> {
        &mut self.material
    }

    /// The hash of page `p`'s cells on the map: per cell, row-major, the
    /// bed (little-endian), blocked and material bytes.
    fn page_hash(&self, p: usize) -> u64 {
        let px = p as i32 % self.pages_x();
        let py = p as i32 / self.pages_x();
        let (x0, y0) = (px * PAGE, py * PAGE);
        let w = (self.cells_x - x0).min(PAGE);
        let h = (self.cells_y - y0).min(PAGE);
        let (bed, blocked, material) = (self.bed.page_at(p), self.blocked.page_at(p), self.material.page_at(p));
        let mut bytes = Vec::with_capacity((w * h) as usize * 4);
        for y in 0..h {
            for x in 0..w {
                let k = in_page(x, y);
                bytes.extend_from_slice(&bed[k].to_le_bytes());
                bytes.push(blocked[k]);
                bytes.push(material[k]);
            }
        }
        xxh3_64(&bytes)
    }
}

impl GroundCells for GroundVersion {
    fn is_open(&self, x: i32, y: i32) -> bool {
        !self.blocked(x, y)
    }
    fn ground_height(&self, x: i32, y: i32) -> i16 {
        self.bed(x, y)
    }
    fn set_ground(&mut self, x: i32, y: i32, ground: i16) {
        self.bed.set(x, y, ground);
    }
}

/// The current ground and a hash per page.
pub struct GroundStore {
    current: Arc<GroundVersion>,
    page_hash: Vec<u64>,
}

/// What one commit made: the version after it and the cell rects it may
/// have changed, inclusive `(x0, y0, x1, y1)`: one per run of adjacent
/// ground edits along a row, and each crater's window whole.
pub struct Commit {
    pub version: Arc<GroundVersion>,
    pub rects: Vec<(i32, i32, i32, i32)>,
}

impl GroundStore {
    /// A store starting at `start`; hashes every page once.
    pub fn new(start: Arc<GroundVersion>) -> Self {
        let page_hash = (0..start.page_count()).map(|p| start.page_hash(p)).collect();
        Self {
            current: start,
            page_hash,
        }
    }

    pub fn current(&self) -> &Arc<GroundVersion> {
        &self.current
    }

    /// Apply the ground part of a patch: `cells` in order, then `craters`
    /// in order. A patch with no ground part (only costs) leaves the
    /// version as it is; any other bumps `seq`. Pages that older versions
    /// still hold are copied before they are written.
    pub fn commit(&mut self, cells: &[CellEdit], craters: &[Crater]) -> Commit {
        if craters.is_empty() && !cells.iter().any(CellEdit::changes_ground) {
            return Commit {
                version: Arc::clone(&self.current),
                rects: Vec::new(),
            };
        }
        let v = Arc::make_mut(&mut self.current);
        let mut written = PageSet::new(v.page_count());
        apply_ground(v, cells, craters, &mut written);
        v.seq += 1;
        for &p in written.pages() {
            self.page_hash[p] = v.page_hash(p);
        }
        let rects = rects(cells, craters, v.cells_x, v.cells_y);
        Commit {
            version: Arc::clone(&self.current),
            rects,
        }
    }

    /// Digest of the current ground: its `seq`, water level, wet flag and
    /// every page's hash in page order.
    pub fn digest(&self) -> u128 {
        let v = &self.current;
        let mut h = Xxh3::new();
        h.update(&v.seq.to_le_bytes());
        h.update(&v.water_level.to_le_bytes());
        h.update(&[v.wet as u8]);
        for ph in &self.page_hash {
            h.update(&ph.to_le_bytes());
        }
        h.digest128()
    }
}

/// The rects a commit may change: one per run of ground edits on the map
/// at adjacent cells of a row (edits in patch order), then each crater's
/// window.
fn rects(cells: &[CellEdit], craters: &[Crater], cells_x: i32, cells_y: i32) -> Vec<(i32, i32, i32, i32)> {
    let mut out: Vec<(i32, i32, i32, i32)> = Vec::new();
    let on_map = |e: &&CellEdit| e.x >= 0 && e.y >= 0 && e.x < cells_x && e.y < cells_y;
    for e in cells.iter().filter(|e| e.changes_ground()).filter(on_map) {
        match out.last_mut() {
            Some(r) if r.1 == e.y && r.3 == e.y && r.2 + 1 == e.x => r.2 = e.x,
            _ => out.push((e.x, e.y, e.x, e.y)),
        }
    }
    out.extend(craters.iter().map(|c| c.window));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edit::Material;

    /// A `cx` by `cy` map with varied beds, some blocked cells and some
    /// rock.
    fn version(cx: i32, cy: i32, water_level: i16, wet: bool) -> GroundVersion {
        let n = (cx * cy) as usize;
        let bed: Vec<i16> = (0..n).map(|i| (200 + (i * 37 % 300)) as i16).collect();
        let blocked: Vec<u8> = (0..n).map(|i| (i % 11 == 0) as u8).collect();
        let material: Vec<u8> = (0..n)
            .map(|i| {
                if i % 11 == 0 {
                    Material::Rock as u8
                } else {
                    (i % 3) as u8
                }
            })
            .collect();
        GroundVersion::from_flat(cx, cy, &bed, &blocked, &material, water_level, wet)
    }

    /// A copy of `v` that shares no page with it.
    fn deep(v: &GroundVersion) -> GroundVersion {
        let mut d = GroundVersion::from_flat(
            v.cells_x,
            v.cells_y,
            &v.bed.to_flat(),
            &v.blocked.to_flat(),
            &v.material.to_flat(),
            v.water_level,
            v.wet,
        );
        d.seq = v.seq;
        d
    }

    fn edit(x: i32, y: i32) -> CellEdit {
        CellEdit {
            x,
            y,
            blocked: None,
            height: None,
            lower: None,
            cost: None,
            material: None,
        }
    }

    fn crater(cx: f32, cy: f32, cells_x: i32, cells_y: i32) -> Crater {
        let radius = 4.0;
        let ejecta = 2.0;
        Crater {
            cx,
            cy,
            radius,
            depth: 40.0,
            rim: 10.0,
            ejecta,
            retention: 0.8,
            exact: false,
            max_step: 30,
            window: Crater::window_of(cx, cy, radius, ejecta, cells_x, cells_y).unwrap(),
        }
    }

    #[test]
    fn from_flat_round_trips() {
        for (cx, cy) in [(1, 1), (64, 64), (65, 65), (100, 33)] {
            let n = (cx * cy) as usize;
            let bed: Vec<i16> = (0..n).map(|i| i as i16 - 50).collect();
            let blocked: Vec<u8> = (0..n).map(|i| (i % 5 == 0) as u8).collect();
            let material: Vec<u8> = (0..n).map(|i| (i % 7) as u8).collect();
            let v = GroundVersion::from_flat(cx, cy, &bed, &blocked, &material, 10, true);
            for y in 0..cy {
                for x in 0..cx {
                    let i = (y * cx + x) as usize;
                    assert_eq!(v.bed(x, y), bed[i]);
                    assert_eq!(v.blocked(x, y), blocked[i] != 0);
                    assert_eq!(v.material(x, y), material[i]);
                    assert_eq!(v.surface(x, y), bed[i].max(10));
                    assert_eq!(v.depth(x, y), (10 - bed[i]).max(0));
                }
                let spans: Vec<RowSpan> = v.row(y, 0, cx).collect();
                let beds: Vec<i16> = spans.iter().flat_map(|s| s.bed.iter().copied()).collect();
                let blocks: Vec<u8> = spans.iter().flat_map(|s| s.blocked.iter().copied()).collect();
                assert_eq!(beds, bed[(y * cx) as usize..((y + 1) * cx) as usize]);
                assert_eq!(blocks, blocked[(y * cx) as usize..((y + 1) * cx) as usize]);
            }
            let t = v.tile(0, 0);
            assert_eq!(t.origin, (0, 0));
            let last = cx.min(PAGE) - 1;
            assert_eq!(t.bed[in_page(last, 0)], bed[last as usize]);
            assert_eq!(t.blocked[in_page(last, 0)], blocked[last as usize]);
        }
        // Dry: the surface is the bed and nothing is under water.
        let v = version(65, 3, NO_WATER, false);
        assert!((0..65).all(|x| v.surface(x, 1) == v.bed(x, 1) && v.depth(x, 1) == 0));
    }

    #[test]
    fn padding_is_never_hashed() {
        // 65 x 70: every edge page has pad cells.
        let start = Arc::new(version(65, 70, NO_WATER, false));
        let store = GroundStore::new(Arc::clone(&start));
        let mut padded = (*start).clone();
        assert!(padded.bed.page_at(1)[in_page(1, 0)] == 0);
        // Write pad cells directly, past Paged::set's bounds check.
        Arc::make_mut(&mut padded.bed.pages_mut()[1])[in_page(5, 5)] = 1234;
        Arc::make_mut(&mut padded.blocked.pages_mut()[3])[in_page(63, 63)] = 1;
        Arc::make_mut(&mut padded.material.pages_mut()[2])[in_page(0, 63)] = 9;
        let other = GroundStore::new(Arc::new(padded));
        assert_eq!(store.digest(), other.digest());
        assert_eq!(store.page_hash, other.page_hash);
    }

    #[test]
    fn the_digest_follows_values_not_page_sharing() {
        let start = Arc::new(version(130, 100, 300, true));
        let patch = [
            CellEdit {
                height: Some(500),
                ..edit(63, 10)
            },
            CellEdit {
                blocked: Some(true),
                ..edit(64, 10)
            },
            CellEdit {
                material: Some(Material::Sand as u8),
                ..edit(129, 99)
            },
        ];
        let craters = [crater(64.0, 64.0, 130, 100)];

        // One store whose start version is still held by someone else (so
        // every write copies a page), and one on a deep copy that nobody
        // else holds (so writes land in place).
        let start_digest = GroundStore::new(Arc::clone(&start)).digest();
        let mut shared = GroundStore::new(Arc::clone(&start));
        let mut alone = GroundStore::new(Arc::new(deep(&start)));
        let mut held = Vec::new();
        let c = shared.commit(&patch, &craters);
        held.push(c.version);
        let c = alone.commit(&patch, &craters);
        drop(c);
        assert_eq!(shared.digest(), alone.digest());
        assert_ne!(shared.digest(), GroundStore::new(Arc::clone(&start)).digest());

        assert_eq!(
            GroundStore::new(Arc::new(deep(shared.current()))).digest(),
            shared.digest()
        );

        // The incremental page hashes equal a rehash of the whole version,
        // after craters straddling page seams.
        for (i, (cx, cy)) in [(63.5, 63.5), (64.0, 30.0), (10.0, 64.0), (128.0, 98.0)]
            .into_iter()
            .enumerate()
        {
            let c = shared.commit(&[], &[crater(cx, cy, 130, 100)]);
            if i % 2 == 0 {
                held.push(c.version);
            }
            let full = GroundStore::new(Arc::clone(shared.current()));
            assert_eq!(full.page_hash, shared.page_hash, "crater {i}");
            assert_eq!(full.digest(), shared.digest());
        }
        // The held start version is untouched.
        assert_eq!(GroundStore::new(start).digest(), start_digest);
    }

    #[test]
    fn a_commit_copies_only_written_pages_and_keeps_older_versions() {
        let mut store = GroundStore::new(Arc::new(version(200, 200, NO_WATER, false)));
        let before = Arc::clone(store.current());
        let c = store.commit(
            &[CellEdit {
                height: Some(7),
                ..edit(70, 3)
            }],
            &[],
        );
        assert_eq!(c.version.seq, 1);
        assert_eq!(before.seq, 0);
        assert_eq!(c.version.bed(70, 3), 7);
        assert_ne!(before.bed(70, 3), 7);
        let written = c.version.page_of(70, 3);
        for p in 0..before.page_count() {
            assert_eq!(c.version.same_page(&before, p), p != written, "page {p}");
        }
        assert_eq!(c.rects, vec![(70, 3, 70, 3)]);

        // Once nobody else holds the version, a commit writes in place.
        drop((before, c));
        let page = store.current().bed.page_at(written) as *const _;
        let c = store.commit(
            &[CellEdit {
                lower: Some(2),
                ..edit(71, 3)
            }],
            &[],
        );
        assert_eq!(c.version.bed.page_at(written) as *const _, page);
        assert_eq!(c.version.seq, 2);
    }

    #[test]
    fn a_cost_only_commit_changes_nothing() {
        let mut store = GroundStore::new(Arc::new(version(70, 70, NO_WATER, false)));
        let d = store.digest();
        let before = Arc::clone(store.current());
        let c = store.commit(
            &[CellEdit {
                cost: Some(40),
                ..edit(3, 3)
            }],
            &[],
        );
        assert!(Arc::ptr_eq(&c.version, &before));
        assert_eq!(c.version.seq, 0);
        assert!(c.rects.is_empty());
        assert_eq!(store.digest(), d);
    }

    #[test]
    fn rects_follow_runs_of_ground_edits_and_crater_windows() {
        let mut store = GroundStore::new(Arc::new(version(100, 100, NO_WATER, false)));
        let lower = |x, y| CellEdit {
            lower: Some(5),
            ..edit(x, y)
        };
        let k = crater(50.0, 50.0, 100, 100);
        let c = store.commit(
            &[
                lower(3, 4),
                lower(4, 4),
                lower(5, 4),
                CellEdit {
                    cost: Some(9),
                    ..edit(6, 4)
                },
                lower(7, 4),
                lower(7, 5),
                lower(200, 5),
            ],
            &[k],
        );
        assert_eq!(c.rects, vec![(3, 4, 5, 4), (7, 4, 7, 4), (7, 5, 7, 5), k.window]);
    }

    #[test]
    fn cell_edits_follow_todays_rules() {
        let mut v = GroundVersion::from_flat(
            4,
            1,
            &[100, 100, 100, -20],
            &[1, 0, 1, 0],
            &[Material::Rock as u8, Material::Rock as u8, Material::Sand as u8, 0],
            NO_WATER,
            false,
        );
        let mut w = PageSet::new(v.page_count());
        apply_ground(
            &mut v,
            &[
                // Unblocking a blocked rock cell turns it into grass.
                CellEdit {
                    blocked: Some(false),
                    ..edit(0, 0)
                },
                // Unblocking an open rock cell keeps its rock; a height is
                // clamped and then lowered, stopping at 0.
                CellEdit {
                    blocked: Some(false),
                    height: Some(3000),
                    lower: Some(100),
                    ..edit(1, 0)
                },
                // Blocking makes rock whatever the material edit said.
                CellEdit {
                    blocked: Some(true),
                    material: Some(Material::Sand as u8),
                    lower: Some(500),
                    ..edit(2, 0)
                },
                // No height edit: a negative bed stays as it is.
                CellEdit {
                    material: Some(Material::Mud as u8),
                    ..edit(3, 0)
                },
                // Off the map: skipped.
                CellEdit {
                    blocked: Some(true),
                    ..edit(4, 0)
                },
            ],
            &[],
            &mut w,
        );
        assert_eq!(
            (0..4).map(|x| v.material(x, 0)).collect::<Vec<_>>(),
            vec![
                Material::Grass as u8,
                Material::Rock as u8,
                Material::Rock as u8,
                Material::Mud as u8
            ]
        );
        assert_eq!(
            (0..4).map(|x| v.blocked(x, 0)).collect::<Vec<_>>(),
            vec![false, false, true, false]
        );
        assert_eq!((0..4).map(|x| v.bed(x, 0)).collect::<Vec<_>>(), vec![100, 2300, 0, -20]);
        assert_eq!(w.pages(), &[0]);
    }

    #[test]
    fn apply_ground_records_a_crater_as_a_plain_apply_lands_it() {
        // The recording wrapper and the plain GroundCells impl agree.
        let base = version(130, 130, 260, true);
        let k = crater(64.0, 63.0, 130, 130);
        let mut a = base.clone();
        k.apply(&mut a);
        let mut b = base.clone();
        let mut w = PageSet::new(b.page_count());
        apply_ground(&mut b, &[], &[k], &mut w);
        assert_eq!(a.bed.to_flat(), b.bed.to_flat());
        assert_ne!(a.bed.to_flat(), base.bed.to_flat());
        // Every page that differs from the base was noted.
        for p in 0..base.page_count() {
            if !b.bed.same_page(&base.bed, p) {
                assert!(w.contains(p), "page {p}");
            }
        }
    }
}
