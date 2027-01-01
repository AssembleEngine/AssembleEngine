//! Versions of the ground and the store that commits edits into them.
//!
//! A [`GroundVersion`] is the whole ground at one commit. The bed (the
//! ground under any water) is a height per corner of the cell grid, in
//! metres: `cells + 1` corners a side, and the surface over a cell is
//! the bilinear blend of its four. What digs or piles moves a corner to a whole
//! centimetre ([`metres`]), and what derives from the corners reads them to
//! the centimetre ([`centimetres`]), so both are sums of whole numbers. What describes an area stays with the
//! cell: whether it is blocked and its material. The map has one water
//! level. Each is a [`Paged`] field, so versions share every page neither
//! edited, and holding an old version costs only the pages written since.
//!
//! Derived from the corners and kept beside them, out of the digest:
//! - each corner's slopes ([`GroundVersion::slope`]), which the normal under
//!   a unit blends;
//! - each cell's slopes ([`CellSlope`]): how far a step over the cell climbs,
//!   which path searches read for every step;
//! - each cell's steepest way ([`CellSteep`]), which says who can cross it;
//! - each cell's one height ([`GroundVersion::bed`], decimetres, the mean of
//!   its corners), for the water's depth over it.
//!
//! [`crate::edit::apply_ground`] keeps them up to date.
//!
//! The [`GroundStore`] holds the current version and a hash per page, and
//! [`GroundStore::commit`] applies a patch's ground part to it, rehashing
//! only the pages it wrote. Its digest hashes values only, never an
//! address or a refcount, and nothing derived.

use std::sync::Arc;

use xxhash_rust::xxh3::{Xxh3, xxh3_64};

use crate::crater::Crater;
use crate::edit::{CellEdit, apply_ground};
use crate::page::{PAGE, PAGE_CELLS, Page, Paged, Pages, in_page};

/// The water level of a dry map.
pub const NO_WATER: i16 = i16::MIN;
/// Centimetres of a corner's height in a decimetre.
pub const CM_PER_DM: i32 = 10;
/// The highest ground there can be, metres. (The sum of a cell's four corners
/// and everything else made of them is far inside an `i32` of centimetres.)
pub const MAX_GROUND: f32 = 8192.0;

/// A height (metres) to the nearest centimetre.
#[inline(always)]
pub fn centimetres(height: f32) -> i32 {
    ae_math::floor(height * 100.0 + 0.5) as i32
}

/// The height (metres) of whole centimetres: [`centimetres`] gives them back.
#[inline(always)]
pub fn metres(cm: i32) -> f32 {
    cm as f32 * 0.01
}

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
    /// The bed at each corner, metres: `cells + 1` a side.
    corners: Paged<f32>,
    blocked: Paged<u8>,
    material: Paged<u8>,
    /// How hard each cell is ([`Self::with_hardness`]), row by row; none where
    /// all is ordinary ground. Not in the digest: it is the map's, as its size is.
    hard: Option<Arc<[u8]>>,
    /// Derived: each corner's slopes ([`slope_of`]).
    slopes: Paged<Slope>,
    /// Derived: each cell's slopes, steepness and height.
    shape: Pages<ShapePage>,
}

/// What derives from the corners for one page of cells. One page, as they
/// change together: a commit copies a page table per [`Pages`] it writes.
/// Arrays of their own, as a path search reads the slopes alone.
#[derive(Clone, Debug)]
struct ShapePage {
    slopes: Page<CellSlope>,
    steep: Page<CellSteep>,
    /// The mean of the cell's corners, decimetres.
    bed: Page<i16>,
}

/// The rise over one cell along the grid's x and y, centimetres a cell, of
/// what a unit stands on (the water's surface where it covers the bed): the
/// mean of the cell's two edges that way.
///
/// Corners that touch a blocked cell are left out: a rock stands higher than
/// the ground around it, and the corners they share are part of its side,
/// not of the way past it. A cell with no edge left is level.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CellSlope {
    pub x: i16,
    pub y: i16,
}

/// The greatest difference between two of a cell's corners, centimetres,
/// without the corners a [`CellSlope`] leaves out.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CellSteep {
    /// On the bed.
    pub bed: i16,
    /// On the water's surface where it covers the bed.
    pub surface: i16,
}

/// The shape of a cell whose corners are `bed` (centimetres,
/// `[row][column]`), `open` where no cell around them is blocked, under
/// water up to `level` (centimetres).
fn cell_shape_of(bed: [[i32; 2]; 2], open: [[bool; 2]; 2], level: i32) -> (CellSlope, CellSteep) {
    let top = bed.map(|row| row.map(|h| h.max(level)));
    let steep = |h: [[i32; 2]; 2]| {
        let (mut lo, mut hi) = (i32::MAX, i32::MIN);
        for j in 0..2 {
            for i in 0..2 {
                if open[j][i] {
                    (lo, hi) = (lo.min(h[j][i]), hi.max(h[j][i]));
                }
            }
        }
        (hi.saturating_sub(lo)).clamp(0, i16::MAX as i32) as i16
    };
    // The mean rise of the edges whose both ends are open, towards 0 when
    // between two centimetres: mirrored ground has mirrored slopes.
    let rise = |edges: [((usize, usize), (usize, usize)); 2]| {
        let (mut sum, mut n) = (0, 0);
        for (a, b) in edges {
            if open[a.0][a.1] && open[b.0][b.1] {
                sum += top[b.0][b.1] - top[a.0][a.1];
                n += 1;
            }
        }
        (sum / n.max(1)).clamp(-(i16::MAX as i32), i16::MAX as i32) as i16
    };
    let slope = CellSlope {
        x: rise([((0, 0), (0, 1)), ((1, 0), (1, 1))]),
        y: rise([((0, 0), (1, 0)), ((0, 1), (1, 1))]),
    };
    let steep = CellSteep {
        bed: steep(bed),
        surface: steep(top),
    };
    (slope, steep)
}

/// The ground's rise at a corner along the grid's x and y, in centimetres
/// over [`SLOPE_CELLS`] cells.
pub type Slope = [i16; 2];
/// The run of a [`Slope`], in cells: the Sobel's reach.
pub const SLOPE_CELLS: f32 = 2.0;

/// The slopes of the corner in the middle of `h` (centimetres,
/// `[row][column]`): a 3×3 Sobel (the [1 2 1] weights across), whose sum is
/// four times the rise over two cells, rounded.
fn slope_of(h: [[i32; 3]; 3]) -> Slope {
    let x = (h[0][2] + 2 * h[1][2] + h[2][2]) - (h[0][0] + 2 * h[1][0] + h[2][0]);
    let y = (h[2][0] + 2 * h[2][1] + h[2][2]) - (h[0][0] + 2 * h[0][1] + h[0][2]);
    [x, y].map(|s| ((s + 2) >> 2).clamp(i16::MIN as i32, i16::MAX as i32) as i16)
}

/// One page of a version's cells: their bed, slopes, steepness and blocked
/// flags, the page's first cell and the water level. Cells off the map are padding.
pub struct Tile<'a> {
    pub bed: &'a Page<i16>,
    pub slopes: &'a Page<CellSlope>,
    pub steep: &'a Page<CellSteep>,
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

/// The corners' heights (metres, row-major, `cells + 1` a side) of a
/// map given as a height per cell (decimetres, row-major): each corner the
/// mean of the up to four cells around it, rounded to the centimetre. For
/// maps made as cells (the generators).
fn corners_of_cells(cells_x: i32, cells_y: i32, bed: &[i16]) -> Vec<f32> {
    assert_eq!(bed.len(), cells_x as usize * cells_y as usize, "a height per cell");
    let mut out = Vec::with_capacity((cells_x as usize + 1) * (cells_y as usize + 1));
    for cy in 0..=cells_y {
        for cx in 0..=cells_x {
            let (mut sum, mut n) = (0i32, 0i32);
            for y in (cy - 1).max(0)..=cy.min(cells_y - 1) {
                for x in (cx - 1).max(0)..=cx.min(cells_x - 1) {
                    sum += bed[(y * cells_x + x) as usize] as i32;
                    n += 1;
                }
            }
            let cm = match n {
                0 => 0,
                n => (2 * sum * CM_PER_DM + n).div_euclid(2 * n),
            };
            out.push(metres(cm));
        }
    }
    out
}

impl GroundVersion {
    /// Compare the authoritative data when reconnecting separately decoded versions.
    pub fn same_content(&self, other: &Self) -> bool {
        self.seq == other.seq
            && self.cells_x == other.cells_x
            && self.cells_y == other.cells_y
            && self.water_level == other.water_level
            && self.wet == other.wet
            && self.hard == other.hard
            && (0..self.corners.page_count()).all(|p| self.corners.page_at(p) == other.corners.page_at(p))
            && (0..self.blocked.page_count()).all(|p| {
                self.blocked.page_at(p) == other.blocked.page_at(p)
                    && self.material.page_at(p) == other.material.page_at(p)
            })
    }
}

impl GroundVersion {
    /// A version at `seq` 0: the `corners`' heights (metres,
    /// `cells + 1` a side) and the cells' flags and materials, row-major.
    #[allow(clippy::too_many_arguments)]
    pub fn from_corners(
        cells_x: i32,
        cells_y: i32,
        corners: &[f32],
        blocked: &[u8],
        material: &[u8],
        water_level: i16,
        wet: bool,
    ) -> Self {
        let mut v = Self {
            cells_x,
            cells_y,
            seq: 0,
            water_level,
            wet,
            corners: Paged::from_flat(cells_x + 1, cells_y + 1, corners),
            blocked: Paged::from_flat(cells_x, cells_y, blocked),
            material: Paged::from_flat(cells_x, cells_y, material),
            hard: None,
            slopes: Paged::from_flat(0, 0, &[]),
            shape: Pages::build(0, 0, |_, _| unreachable!()),
        };
        let slopes: Vec<Slope> = (0..=cells_y)
            .flat_map(|y| (0..=cells_x).map(move |x| (x, y)))
            .map(|(x, y)| slope_of(v.ring(x, y)))
            .collect();
        v.slopes = Paged::from_flat(cells_x + 1, cells_y + 1, &slopes);
        v.shape = Pages::build(cells_x, cells_y, |x0, y0| {
            let mut page = Arc::new(ShapePage {
                slopes: [CellSlope::default(); PAGE_CELLS],
                steep: [CellSteep::default(); PAGE_CELLS],
                bed: [0; PAGE_CELLS],
            });
            let to = Arc::make_mut(&mut page);
            for y in y0..(y0 + PAGE).min(cells_y) {
                for x in x0..(x0 + PAGE).min(cells_x) {
                    let k = in_page(x, y);
                    (to.slopes[k], to.steep[k]) = v.shape_over(x, y);
                    to.bed[k] = v.mean(x, y);
                }
            }
            page
        });
        v
    }

    /// This ground with cells as hard as `hard` says (of x and y): how many
    /// times as hard to dig as ordinary ground (1). It is the map's to say, and
    /// every version of the ground has the same.
    pub fn with_hardness(mut self, hard: impl Fn(i32, i32) -> u8) -> Self {
        let cells = (0..self.cells_y).flat_map(|y| (0..self.cells_x).map(move |x| (x, y)));
        let all: Vec<u8> = cells.map(|(x, y)| hard(x, y).max(1)).collect();
        self.hard = all.iter().any(|&h| h > 1).then(|| all.into());
        self
    }

    /// How hard cell `(x, y)`, which is on the map, is.
    #[inline]
    pub fn cell_hardness(&self, x: i32, y: i32) -> u8 {
        let at = || y as usize * self.cells_x as usize + x as usize;
        self.hard.as_ref().map_or(1, |hard| hard[at()])
    }

    /// How hard the ground at corner `(x, y)` is: as the hardest cell around it.
    #[inline]
    pub fn hardness(&self, x: i32, y: i32) -> i32 {
        if self.hard.is_none() {
            return 1;
        }
        let cells = |c: i32, n: i32| (c - 1).max(0)..=c.min(n - 1);
        let around = cells(y, self.cells_y).flat_map(|y| cells(x, self.cells_x).map(move |x| (x, y)));
        around.map(|(x, y)| self.cell_hardness(x, y)).max().unwrap_or(1) as i32
    }

    /// [`Self::from_corners`] of a map given as a height per cell
    /// (decimetres): each corner the mean of the cells around it.
    #[allow(clippy::too_many_arguments)]
    pub fn from_cells(
        cells_x: i32,
        cells_y: i32,
        bed: &[i16],
        blocked: &[u8],
        material: &[u8],
        water_level: i16,
        wet: bool,
    ) -> Self {
        let corners = corners_of_cells(cells_x, cells_y, bed);
        Self::from_corners(cells_x, cells_y, &corners, blocked, material, water_level, wet)
    }

    /// The bed at corner `(x, y)` (`0..=cells`), metres.
    #[inline]
    pub fn corner(&self, x: i32, y: i32) -> f32 {
        self.corners.get(x, y)
    }
    /// The corners from `(x, y)` on, `[row][column]`, metres; all must
    /// lie on the map.
    #[inline]
    pub(crate) fn corner_block<const N: usize>(&self, x: i32, y: i32) -> [[f32; N]; N] {
        self.corners.block(x, y)
    }
    /// The corners of cell `(x, y)`, `[row][column]`, metres.
    #[inline]
    pub fn cell_corners(&self, x: i32, y: i32) -> [[f32; 2]; 2] {
        self.corner_block(x, y)
    }
    /// Every corner's height, row-major (a copy, for map files).
    pub fn corners_flat(&self) -> Vec<f32> {
        self.corners.to_flat()
    }
    /// Corner `(x, y)` and the eight around it, centimetres; past the map the
    /// edge corners repeat.
    fn ring(&self, x: i32, y: i32) -> [[i32; 3]; 3] {
        if x >= 1 && y >= 1 && x < self.cells_x && y < self.cells_y {
            return self.corner_block::<3>(x - 1, y - 1).map(|row| row.map(centimetres));
        }
        std::array::from_fn(|j| {
            std::array::from_fn(|i| {
                let (cx, cy) = (x - 1 + i as i32, y - 1 + j as i32);
                centimetres(self.corner(cx.clamp(0, self.cells_x), cy.clamp(0, self.cells_y)))
            })
        })
    }
    /// The bed's slopes at corner `(x, y)`.
    #[inline]
    pub fn slope(&self, x: i32, y: i32) -> Slope {
        self.slopes.get(x, y)
    }
    /// The ground's slopes over cell `(x, y)`.
    #[inline]
    pub fn cell_slope(&self, x: i32, y: i32) -> CellSlope {
        self.shape_page(x, y).slopes[in_page(x, y)]
    }
    /// Cell `(x, y)`'s slopes and steepness, made from the corners and the
    /// blocked flags.
    fn shape_over(&self, x: i32, y: i32) -> (CellSlope, CellSteep) {
        let inside = x >= 1 && y >= 1 && x + 2 <= self.cells_x && y + 2 <= self.cells_y;
        let open = match inside && self.blocked.block::<3>(x - 1, y - 1) == [[0; 3]; 3] {
            true => [[true; 2]; 2],
            false => [[(x, y), (x + 1, y)], [(x, y + 1), (x + 1, y + 1)]]
                .map(|row| row.map(|(cx, cy)| self.corner_open(cx, cy))),
        };
        let level = self.water_level as i32 * CM_PER_DM;
        let bed = self.cell_corners(x, y).map(|row| row.map(centimetres));
        cell_shape_of(bed, open, level)
    }
    /// The slopes at the corners of cell `(x, y)`, `[row][column]`.
    #[inline]
    pub(crate) fn corner_slopes(&self, x: i32, y: i32) -> [[Slope; 2]; 2] {
        self.slopes.block(x, y)
    }
    /// The ground under any water at the middle of cell `(x, y)`, however
    /// high: the mean of its corners, rounded to the decimetre.
    pub fn middle(&self, x: i32, y: i32) -> i32 {
        let [[a, b], [c, d]] = self.corner_block::<2>(x, y).map(|row| row.map(centimetres));
        (a + b + c + d + 2 * CM_PER_DM).div_euclid(4 * CM_PER_DM)
    }
    /// [`Self::middle`] as [`Self::bed`] keeps it.
    fn mean(&self, x: i32, y: i32) -> i16 {
        self.middle(x, y).clamp(i16::MIN as i32 + 1, i16::MAX as i32) as i16
    }

    #[inline(always)]
    fn shape_page(&self, x: i32, y: i32) -> &ShapePage {
        debug_assert!(x >= 0 && y >= 0 && x < self.cells_x && y < self.cells_y);
        self.shape.page_at(self.shape.page_of(x, y))
    }

    /// Ground under any water at the middle of cell `(x, y)`: the mean of
    /// its corners, decimetres. Kept for the water's depth over it, in an
    /// `i16`: land over 3,276 m counts as that high ([`Self::middle`]: as high
    /// as it is).
    #[inline]
    pub fn bed(&self, x: i32, y: i32) -> i16 {
        self.shape_page(x, y).bed[in_page(x, y)]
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
    /// Whether no cell around corner `(x, y)` is blocked.
    pub fn corner_open(&self, x: i32, y: i32) -> bool {
        let cells = |c: i32, n: i32| (c - 1).max(0)..=c.min(n - 1);
        cells(y, self.cells_y).all(|y| cells(x, self.cells_x).all(|x| !self.blocked(x, y)))
    }

    pub fn pages_x(&self) -> i32 {
        self.blocked.pages_x()
    }
    pub fn pages_y(&self) -> i32 {
        self.blocked.pages_y()
    }
    /// Pages of cells (the corners' pages are their own).
    pub fn page_count(&self) -> usize {
        self.blocked.page_count()
    }
    /// The page holding cell `(x, y)`.
    #[inline]
    pub fn page_of(&self, x: i32, y: i32) -> usize {
        self.blocked.page_of(x, y)
    }
    /// Pages of corners.
    pub fn corner_page_count(&self) -> usize {
        self.corners.page_count()
    }
    /// The corners' page holding corner `(x, y)`.
    #[inline]
    pub fn corner_page_of(&self, x: i32, y: i32) -> usize {
        self.corners.page_of(x, y)
    }

    /// Page `(px, py)` of the cells.
    pub fn tile(&self, px: i32, py: i32) -> Tile<'_> {
        let shape = self.shape.page(px, py);
        Tile {
            bed: &shape.bed,
            slopes: &shape.slopes,
            steep: &shape.steep,
            blocked: self.blocked.page(px, py),
            origin: (px * PAGE, py * PAGE),
            water_level: self.water_level,
        }
    }

    /// Row `y` from `x0` to `x1` (exclusive, clamped to the map), a span
    /// per page.
    pub fn row(&self, y: i32, x0: i32, x1: i32) -> impl Iterator<Item = RowSpan<'_>> {
        self.shape
            .row_of(|page| &page.bed, y, x0, x1)
            .zip(self.blocked.row(y, x0, x1))
            .map(|((x0, bed), (_, blocked))| RowSpan { x0, bed, blocked })
    }

    /// Whether nothing on page `p` of the cells can differ between the
    /// versions: its flags, its materials and the (up to four) pages its
    /// cells' corners lie on are the same allocations. A reader's shortcut;
    /// the sim never asks it.
    pub fn same_page(&self, other: &Self, p: usize) -> bool {
        let (px, py) = (p as i32 % self.pages_x(), p as i32 / self.pages_x());
        let (x0, y0) = (px * PAGE, py * PAGE);
        let (x1, y1) = ((x0 + PAGE).min(self.cells_x), (y0 + PAGE).min(self.cells_y));
        self.blocked.same_page(&other.blocked, p)
            && self.material.same_page(&other.material, p)
            && [(x0, y0), (x1, y0), (x0, y1), (x1, y1)]
                .iter()
                .all(|&(x, y)| self.corners.same_page(&other.corners, self.corner_page_of(x, y)))
    }

    pub(crate) fn set_corner(&mut self, x: i32, y: i32, height: f32) -> bool {
        self.corners.set(x, y, height)
    }
    /// Bring what is derived up to date after the corners of `rect`
    /// (inclusive, on the map) or the blocked flags around them changed.
    pub(crate) fn refresh(&mut self, (x0, y0, x1, y1): (i32, i32, i32, i32)) {
        for y in (y0 - 1).max(0)..=(y1 + 1).min(self.cells_y) {
            for x in (x0 - 1).max(0)..=(x1 + 1).min(self.cells_x) {
                let slope = slope_of(self.ring(x, y));
                self.slopes.set(x, y, slope);
            }
        }
        for y in (y0 - 1).max(0)..=y1.min(self.cells_y - 1) {
            for x in (x0 - 1).max(0)..=x1.min(self.cells_x - 1) {
                let (bed, (slope, steep)) = (self.mean(x, y), self.shape_over(x, y));
                let (p, k) = (self.shape.page_of(x, y), in_page(x, y));
                let old = self.shape.page_at(p);
                if (old.bed[k], old.slopes[k], old.steep[k]) != (bed, slope, steep) {
                    let page = self.shape.page_mut(p);
                    (page.bed[k], page.slopes[k], page.steep[k]) = (bed, slope, steep);
                }
            }
        }
    }
    pub(crate) fn blocked_field_mut(&mut self) -> &mut Paged<u8> {
        &mut self.blocked
    }
    pub(crate) fn material_field_mut(&mut self) -> &mut Paged<u8> {
        &mut self.material
    }

    /// The hash of page `p`'s cells on the map: per cell, row-major, the
    /// blocked and material bytes.
    fn cells_hash(&self, p: usize) -> u64 {
        let (blocked, material) = (self.blocked.page_at(p), self.material.page_at(p));
        let mut bytes = Vec::with_capacity(2 * blocked.len());
        self.blocked
            .each_on_page(p, |k| bytes.extend_from_slice(&[blocked[k], material[k]]));
        xxh3_64(&bytes)
    }
    /// The hash of the corners on their page `p`, row-major, little-endian.
    fn corners_hash(&self, p: usize) -> u64 {
        let corners = self.corners.page_at(p);
        let mut bytes = Vec::with_capacity(4 * corners.len());
        self.corners
            .each_on_page(p, |k| bytes.extend_from_slice(&corners[k].to_le_bytes()));
        xxh3_64(&bytes)
    }
}

/// The current ground and a hash per page.
pub struct GroundStore {
    current: Arc<GroundVersion>,
    /// A hash per page of the cells and per page of the corners.
    cells_hash: Vec<u64>,
    corners_hash: Vec<u64>,
}

/// What one commit made: the version after it and the cell rects it may
/// have changed, inclusive `(x0, y0, x1, y1)`: one per run of adjacent
/// ground edits along a row (with the cells around it where the edits move
/// its corners), and the cells of each crater's window.
pub struct Commit {
    pub version: Arc<GroundVersion>,
    pub rects: Vec<(i32, i32, i32, i32)>,
}

impl GroundStore {
    /// A store starting at `start`; hashes every page once.
    pub fn new(start: Arc<GroundVersion>) -> Self {
        Self {
            cells_hash: (0..start.page_count()).map(|p| start.cells_hash(p)).collect(),
            corners_hash: (0..start.corner_page_count()).map(|p| start.corners_hash(p)).collect(),
            current: start,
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
        let written = apply_ground(v, cells, craters);
        v.seq += 1;
        for &p in written.cells.pages() {
            self.cells_hash[p] = v.cells_hash(p);
        }
        for &p in written.corners.pages() {
            self.corners_hash[p] = v.corners_hash(p);
        }
        let rects = rects(cells, craters, v.cells_x, v.cells_y);
        Commit {
            version: Arc::clone(&self.current),
            rects,
        }
    }

    /// Digest of the current ground: its `seq`, water level, wet flag and
    /// every page's hash in page order, the cells' pages first.
    pub fn digest(&self) -> u128 {
        let v = &self.current;
        let mut h = Xxh3::new();
        h.update(&v.seq.to_le_bytes());
        h.update(&v.water_level.to_le_bytes());
        h.update(&[v.wet as u8]);
        for ph in self.cells_hash.iter().chain(&self.corners_hash) {
            h.update(&ph.to_le_bytes());
        }
        h.digest128()
    }
}

/// The rects a commit may change: one per run of ground edits on the map
/// at adjacent cells of a row (edits in patch order), widened by the cells
/// around it where they move the corners, then each crater's cells.
fn rects(cells: &[CellEdit], craters: &[Crater], cells_x: i32, cells_y: i32) -> Vec<(i32, i32, i32, i32)> {
    let mut out: Vec<(i32, i32, i32, i32)> = Vec::new();
    // The run `out` ends with: its row, its last cell and whether it moves
    // corners.
    let mut run: Option<(i32, i32, bool)> = None;
    let on_map = |e: &&CellEdit| e.x >= 0 && e.y >= 0 && e.x < cells_x && e.y < cells_y;
    for e in cells.iter().filter(|e| e.changes_ground()).filter(on_map) {
        let moves = e.moves_corners();
        let (x0, y0, x1, y1) = e.cells();
        let (x0, y0, x1, y1) = (x0.max(0), y0.max(0), x1.min(cells_x - 1), y1.min(cells_y - 1));
        match (run, out.last_mut()) {
            (Some((y, x, m)), Some(r)) if y == e.y && x + 1 == e.x && m == moves => r.2 = x1,
            _ => out.push((x0, y0, x1, y1)),
        }
        run = Some((e.y, e.x, moves));
    }
    out.extend(craters.iter().filter_map(Crater::cells));
    out
}

// Serialize only authoritative cell values. Rebuild the derived slopes and
// page tables with the same constructor used to load a map.
impl serde::Serialize for GroundVersion {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        (
            self.cells_x,
            self.cells_y,
            self.seq,
            self.water_level,
            self.wet,
            self.corners_flat(),
            self.blocked.to_flat(),
            self.material.to_flat(),
            &self.hard,
        )
            .serialize(s)
    }
}

impl<'de> serde::Deserialize<'de> for GroundVersion {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        type GroundData = (i32, i32, u32, i16, bool, Vec<f32>, Vec<u8>, Vec<u8>, Option<Arc<[u8]>>);
        let (w, h, seq, water, wet, corners, blocked, material, hard): GroundData = serde::Deserialize::deserialize(d)?;
        if !(1..=32768).contains(&w)
            || !(1..=32768).contains(&h)
            || corners.len() != ((w + 1) * (h + 1)) as usize
            || blocked.len() != (w * h) as usize
            || material.len() != blocked.len()
            || hard.as_ref().is_some_and(|h| h.len() != blocked.len())
        {
            return Err(serde::de::Error::custom("invalid ground dimensions"));
        }
        if !corners.iter().all(|h| h.abs() <= MAX_GROUND) {
            return Err(serde::de::Error::custom("a height that is none"));
        }
        let mut version = Self::from_corners(w, h, &corners, &blocked, &material, water, wet);
        version.seq = seq;
        version.hard = hard;
        Ok(version)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edit::Material;
    use crate::page::{PageSet, in_page};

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
        GroundVersion::from_cells(cx, cy, &bed, &blocked, &material, water_level, wet)
    }

    /// A copy of `v` that shares no page with it.
    fn deep(v: &GroundVersion) -> GroundVersion {
        let mut d = GroundVersion::from_corners(
            v.cells_x,
            v.cells_y,
            &v.corners.to_flat(),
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

    /// What derives from the corners, made from scratch.
    fn assert_derived(v: &GroundVersion, what: &str) {
        let fresh = deep(v);
        assert!(v.slopes.to_flat() == fresh.slopes.to_flat(), "{what}: the slopes");
        for p in 0..v.shape.page_count() {
            let (a, b) = (v.shape.page_at(p), fresh.shape.page_at(p));
            assert!(a.bed == b.bed, "{what}: the cells' heights on page {p}");
            assert!(a.slopes == b.slopes, "{what}: the cells' slopes on page {p}");
            assert!(a.steep == b.steep, "{what}: the cells' steepness on page {p}");
        }
    }

    #[test]
    fn a_version_holds_its_corners_and_cells() {
        for (cx, cy) in [(1, 1), (63, 64), (64, 64), (65, 65), (100, 33)] {
            let n = (cx * cy) as usize;
            let w = cx as usize + 1;
            let cm: Vec<i32> = (0..w * (cy as usize + 1))
                .map(|i| (i * 7919 % 30_000) as i32 - 5000)
                .collect();
            let corners: Vec<f32> = cm.iter().map(|&h| metres(h)).collect();
            let blocked: Vec<u8> = (0..n).map(|i| (i % 5 == 0) as u8).collect();
            let material: Vec<u8> = (0..n).map(|i| (i % 7) as u8).collect();
            let v = GroundVersion::from_corners(cx, cy, &corners, &blocked, &material, 10, true);
            assert_eq!(v.corners_flat(), corners);
            for y in 0..cy {
                for x in 0..cx {
                    let i = (y * cx + x) as usize;
                    let k = y as usize * w + x as usize;
                    let sum: i32 = [k, k + 1, k + w, k + w + 1].iter().map(|&k| cm[k]).sum();
                    // Rounded, halves up.
                    let bed = ((sum + 20 + 40 * 10_000) / 40 - 10_000) as i16;
                    assert_eq!(v.bed(x, y), bed);
                    assert_eq!(v.blocked(x, y), blocked[i] != 0);
                    assert_eq!(v.material(x, y), material[i]);
                    assert_eq!(v.surface(x, y), bed.max(10));
                    assert_eq!(v.depth(x, y), (10 - bed).max(0));
                }
                let spans: Vec<RowSpan> = v.row(y, 0, cx).collect();
                let beds: Vec<i16> = spans.iter().flat_map(|s| s.bed.iter().copied()).collect();
                let blocks: Vec<u8> = spans.iter().flat_map(|s| s.blocked.iter().copied()).collect();
                assert_eq!(beds, (0..cx).map(|x| v.bed(x, y)).collect::<Vec<_>>());
                assert_eq!(blocks, blocked[(y * cx) as usize..((y + 1) * cx) as usize]);
            }
            let t = v.tile(0, 0);
            assert_eq!(t.origin, (0, 0));
            let last = cx.min(PAGE) - 1;
            assert_eq!(t.bed[in_page(last, 0)], v.bed(last, 0));
            assert_eq!(t.blocked[in_page(last, 0)], blocked[last as usize]);
        }
        // Dry: the surface is the bed and nothing is under water.
        let v = version(65, 3, NO_WATER, false);
        assert!((0..65).all(|x| v.surface(x, 1) == v.bed(x, 1) && v.depth(x, 1) == 0));
    }

    /// A corner's slopes are the rise over the two cells around it, the
    /// edge corners repeated past the map.
    #[test]
    fn slopes_are_the_rise_over_two_cells() {
        // 30 cm a cell along x, -20 along y.
        let corners: Vec<f32> = (0..6 * 5).map(|i| metres(3000 + 30 * (i % 6) - 20 * (i / 6))).collect();
        let v = GroundVersion::from_corners(5, 4, &corners, &[0; 20], &[0; 20], NO_WATER, false);
        assert_eq!(v.slope(2, 2), [60, -40]);
        assert_eq!(v.slope(0, 2), [30, -40]);
        assert_eq!(v.slope(5, 4), [30, -20]);
        // One corner raised by 400: its neighbours' Sobels weigh it by 2 and
        // by 1 of 4.
        let mut v = v;
        assert!(v.set_corner(2, 2, metres(3020 + 400)));
        v.refresh((2, 2, 2, 2));
        assert_eq!(v.slope(2, 2), [60, -40]);
        assert_eq!(v.slope(1, 2), [60 + 200, -40]);
        assert_eq!(v.slope(3, 3), [60 - 100, -40 - 100]);
        assert_eq!(v.slope(4, 2), [60, -40]);
    }

    /// A cell's slopes are its edges' mean rise and its corners' greatest
    /// difference, on the bed and on the water over it; corners that touch
    /// a blocked cell count for neither.
    #[test]
    fn a_cells_slopes_leave_out_rock_and_follow_the_water() {
        let all = [[true; 2]; 2];
        let h = [[100, 130], [60, 85]];
        let dry = NO_WATER as i32 * CM_PER_DM;
        assert_eq!(
            cell_shape_of(h, all, dry),
            (CellSlope { x: 27, y: -42 }, CellSteep { bed: 70, surface: 70 })
        );
        // Mirrored ground, mirrored slopes.
        let (m, _) = cell_shape_of([[130, 100], [85, 60]], all, dry);
        assert_eq!((m.x, m.y), (-27, -42));
        // Water up to 90 covers the lower edge.
        assert_eq!(
            cell_shape_of(h, all, 90),
            (CellSlope { x: 15, y: -25 }, CellSteep { bed: 70, surface: 40 })
        );
        // A rock beside the cell: only the edge away from it.
        let (wall, steep) = cell_shape_of([[100, 900], [60, 900]], [[true, false]; 2], dry);
        assert_eq!((wall.x, wall.y, steep.bed), (0, -40, 40));
        assert_eq!(
            cell_shape_of([[0, 900], [900, 900]], [[false; 2]; 2], dry),
            (CellSlope::default(), CellSteep::default())
        );
        // In a version: blocking a cell takes its corners out of the eight
        // around it.
        let mut v = GroundVersion::from_cells(5, 5, &[500; 25], &[0; 25], &[0; 25], NO_WATER, false);
        let raise = CellEdit {
            height: Some(900),
            blocked: Some(true),
            ..edit(2, 2)
        };
        apply_ground(&mut v, &[raise], &[]);
        assert_derived(&v, "a rock");
        assert!((0..5).all(|y| (0..5).all(|x| (x, y) == (2, 2) || v.cell_slope(x, y) == CellSlope::default())));
        let open = CellEdit {
            blocked: Some(false),
            ..edit(2, 2)
        };
        apply_ground(&mut v, &[open], &[]);
        assert_derived(&v, "the rock opened");
        assert_eq!(v.cell_slope(1, 2).x, 4000);
    }

    /// A map of whole centimetres reads back as the same centimetres, up to
    /// the highest ground.
    #[test]
    fn a_centimetre_survives_metres() {
        for cm in 0..=MAX_GROUND as i32 * 100 {
            assert_eq!(centimetres(metres(cm)), cm);
            assert_eq!(centimetres(metres(-cm)), -cm);
        }
    }

    /// Heights between centimetres and far over what an `i16` of them held
    /// stay as they are; what moves lands on a centimetre.
    #[test]
    fn a_height_is_kept_as_it_is_until_it_moves() {
        for cm in (0..=centimetres(MAX_GROUND)).step_by(7) {
            assert_eq!(centimetres(metres(cm)), cm);
        }
        let high = 4_096.004;
        let mut v = GroundVersion::from_corners(3, 3, &[high; 16], &[0; 9], &[0; 9], 100, true);
        assert_eq!((v.middle(1, 1), v.bed(1, 1), v.depth(1, 1)), (40_960, i16::MAX, 0));
        let lower = CellEdit {
            lower: Some(20),
            ..edit(0, 0)
        };
        apply_ground(&mut v, &[lower], &[]);
        assert_eq!((v.corner(1, 1), v.corner(2, 2)), (4094.0, high));
        assert_eq!(v.cell_slope(1, 1).x, 100, "half of a rise of 2 m");
        let bytes = postcard::to_allocvec(&v).unwrap();
        assert!(postcard::from_bytes::<GroundVersion>(&bytes).unwrap().same_content(&v));
        v.corners.page_mut(0)[0] = f32::NAN;
        assert!(postcard::from_bytes::<GroundVersion>(&postcard::to_allocvec(&v).unwrap()).is_err());
    }

    /// A map made as cells: each corner is the mean of the cells around it.
    #[test]
    fn a_map_of_cells_has_their_means_at_its_corners() {
        let corners = corners_of_cells(3, 2, &[0, 10, 20, 31, 40, -55]).into_iter();
        assert_eq!(
            corners.map(centimetres).collect::<Vec<_>>(),
            // 31 + 0 + 40 + 10 = 81 / 4 = 20.25 dm, rounded to 203 cm.
            [0, 50, 150, 200, 155, 203, 38, -175, 310, 355, -75, -550]
        );
        let v = GroundVersion::from_cells(3, 2, &[250; 6], &[0; 6], &[0; 6], NO_WATER, false);
        assert!((0..2).all(|y| (0..3).all(|x| v.bed(x, y) == 250)));
    }

    #[test]
    fn padding_is_never_hashed() {
        // 65 x 70: every edge page has pad cells.
        let start = Arc::new(version(65, 70, NO_WATER, false));
        let store = GroundStore::new(Arc::clone(&start));
        let mut padded = (*start).clone();
        assert!(padded.material.page_at(1)[in_page(1, 0)] == 0);
        // Write pad cells and corners directly, past Paged::set's bounds
        // check. The corners (66 x 71) reach one further.
        padded.corners.page_mut(1)[in_page(2, 5)] = 12.5;
        padded.corners.page_mut(2)[in_page(0, 7)] = 12.5;
        padded.blocked.page_mut(3)[in_page(63, 63)] = 1;
        padded.material.page_mut(2)[in_page(0, 63)] = 9;
        let other = GroundStore::new(Arc::new(padded));
        assert_eq!(store.digest(), other.digest());
        // The last corner is hashed.
        let mut last = (*start).clone();
        assert!(last.set_corner(65, 70, 0.5));
        assert_ne!(store.digest(), GroundStore::new(Arc::new(last)).digest());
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
            assert_eq!(full.cells_hash, shared.cells_hash, "crater {i}");
            assert_eq!(full.corners_hash, shared.corners_hash, "crater {i}");
            assert_eq!(full.digest(), shared.digest());
            assert_derived(shared.current(), &format!("crater {i}"));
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
            // The cells along the page's left border have corners on it too.
            let touched = p == written || p + 1 == written;
            assert_eq!(c.version.same_page(&before, p), !touched, "page {p}");
        }
        assert_derived(&c.version, "a height edit");
        // The cells around it share its corners.
        assert_eq!(c.rects, vec![(69, 2, 71, 4)]);
        assert_ne!(c.version.bed(71, 4), before.bed(71, 4));

        // Once nobody else holds the version, a commit writes in place.
        drop((before, c));
        let corners = store.current().corner_page_of(71, 3);
        let page = store.current().corners.page_at(corners) as *const _;
        let c = store.commit(
            &[CellEdit {
                lower: Some(2),
                ..edit(71, 3)
            }],
            &[],
        );
        assert_eq!(c.version.corners.page_at(corners) as *const _, page);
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
        let (x0, y0, x1, y1) = k.window;
        assert_eq!(
            c.rects,
            vec![(2, 3, 6, 5), (6, 3, 8, 5), (6, 4, 8, 6), (x0, y0, x1 - 1, y1 - 1)]
        );
    }

    /// Every cell that a commit changes lies in its rects, and an edit on a
    /// page's last cell reaches the pages beyond it.
    #[test]
    fn rects_hold_every_changed_cell() {
        let mut store = GroundStore::new(Arc::new(version(130, 130, 300, true)));
        let height = |x, y, h| CellEdit {
            height: Some(h),
            ..edit(x, y)
        };
        for (cells, craters) in [
            (vec![height(63, 63, 900)], vec![]),
            (vec![height(0, 0, 900), height(129, 129, 900)], vec![]),
            (vec![], vec![crater(64.0, 63.0, 130, 130), crater(1.0, 129.5, 130, 130)]),
        ] {
            let before = Arc::clone(store.current());
            let c = store.commit(&cells, &craters);
            assert_derived(&c.version, "a commit");
            let mut changed = 0;
            for y in 0..130 {
                for x in 0..130 {
                    let four = |v: &GroundVersion| v.corner_block::<2>(x, y);
                    if four(&c.version) != four(&before) {
                        changed += 1;
                        assert!(
                            c.rects.iter().any(|r| x >= r.0 && y >= r.1 && x <= r.2 && y <= r.3),
                            "cell ({x}, {y})"
                        );
                        let p = before.page_of(x, y);
                        assert!(!c.version.same_page(&before, p), "page {p} of cell ({x}, {y})");
                    }
                }
            }
            assert!(changed >= 8, "{changed} cells changed");
        }
    }

    #[test]
    fn cell_edits_change_flags_materials_and_the_corners() {
        let mut v = GroundVersion::from_corners(
            5,
            1,
            &[10.0, 10.0, 10.0, 10.0, -2.0, -2.0, 10.0, 10.0, 10.0, 10.0, -2.0, -2.0],
            &[1, 0, 1, 0, 0],
            &[Material::Rock as u8, Material::Rock as u8, Material::Sand as u8, 0, 0],
            NO_WATER,
            false,
        );
        let w = apply_ground(
            &mut v,
            &[
                // Unblocking a blocked rock cell turns it into grass.
                CellEdit {
                    blocked: Some(false),
                    ..edit(0, 0)
                },
                // Unblocking an open rock cell keeps its rock; a height is
                // set and then lowered.
                CellEdit {
                    blocked: Some(false),
                    height: Some(3000),
                    lower: Some(100),
                    ..edit(1, 0)
                },
                // Blocking makes rock whatever the material edit said; the
                // ground stops at 0.
                CellEdit {
                    blocked: Some(true),
                    material: Some(Material::Sand as u8),
                    lower: Some(500),
                    ..edit(2, 0)
                },
                // No height edit: a negative bed stays as it is.
                CellEdit {
                    material: Some(Material::Mud as u8),
                    ..edit(4, 0)
                },
                // Off the map: skipped.
                CellEdit {
                    blocked: Some(true),
                    ..edit(5, 0)
                },
            ],
            &[],
        );
        assert_eq!(
            (0..5).map(|x| v.material(x, 0)).collect::<Vec<_>>(),
            vec![
                Material::Grass as u8,
                Material::Rock as u8,
                Material::Rock as u8,
                Material::Grass as u8,
                Material::Mud as u8
            ]
        );
        assert_eq!(
            (0..5).map(|x| v.blocked(x, 0)).collect::<Vec<_>>(),
            vec![false, false, true, false, false]
        );
        // The corner between the raised and the lowered cell takes the mean
        // of 290 m and 0.
        let row = [10.0, 290.0, 145.0, 0.0, -2.0, -2.0];
        assert_eq!(v.corners_flat(), [row, row].concat());
        assert_derived(&v, "cell edits");
        assert_eq!((w.cells.pages(), w.corners.pages()), (&[0][..], &[0][..]));
    }

    /// A rectangle of equal edits is flat to its border, or lowered by the
    /// same everywhere, however many of its cells share a corner; two
    /// lowerings of a cell add up.
    #[test]
    fn a_rectangle_moves_as_one() {
        let base = version(80, 80, NO_WATER, false);
        let rect = |e: CellEdit| -> Vec<CellEdit> {
            (60..70)
                .flat_map(|y| (60..70).map(move |x| (x, y)))
                .map(|(x, y)| CellEdit { x, y, ..e.clone() })
                .collect()
        };
        let each = |f: &dyn Fn(i32, i32, bool)| {
            for y in 0..=80 {
                for x in 0..=80 {
                    f(x, y, (60..=70).contains(&x) && (60..=70).contains(&y));
                }
            }
        };
        let mut pad = base.clone();
        apply_ground(
            &mut pad,
            &rect(CellEdit {
                height: Some(321),
                ..edit(0, 0)
            }),
            &[],
        );
        each(&|x, y, on| {
            assert_eq!(
                pad.corner(x, y),
                if on { metres(3210) } else { base.corner(x, y) },
                "({x}, {y})"
            )
        });
        assert_derived(&pad, "a pad");
        let mut dug = base.clone();
        let lower = rect(CellEdit {
            lower: Some(7),
            ..edit(0, 0)
        });
        apply_ground(&mut dug, &[lower.clone(), lower].concat(), &[]);
        each(&|x, y, on| {
            let want = centimetres(base.corner(x, y)) - if on { 140 } else { 0 };
            assert_eq!(dug.corner(x, y), metres(want), "({x}, {y})");
        });
        assert_derived(&dug, "a dig");
    }

    /// Hard ground is lowered by as much less, to its border; a height is set
    /// as asked.
    #[test]
    fn hard_ground_is_lowered_less() {
        let start = GroundVersion::from_cells(20, 20, &[500; 400], &[0; 400], &[0; 400], NO_WATER, false)
            .with_hardness(|x, _| if x >= 10 { 8 } else { 1 });
        let mut store = GroundStore::new(Arc::new(start));
        let lower = |x| CellEdit {
            lower: Some(80),
            ..edit(x, 5)
        };
        let v = store.commit(&[lower(4), lower(14)], &[]).version;
        assert_eq!((v.corner(4, 5), v.corner(14, 5)), (42.0, 49.0));
        assert_eq!((v.hardness(9, 5), v.hardness(10, 5)), (1, 8));
        assert_derived(&v, "a dig");
        let pad = CellEdit {
            height: Some(900),
            ..edit(14, 5)
        };
        assert_eq!(store.commit(&[pad], &[]).version.corner(14, 5), 90.0);
    }

    /// A version read back from its bytes is dug as the one written.
    #[test]
    fn a_saved_version_keeps_its_hardness() -> Result<(), postcard::Error> {
        let start = GroundVersion::from_cells(20, 20, &[500; 400], &[0; 400], &[0; 400], NO_WATER, false)
            .with_hardness(|x, _| if x >= 10 { 8 } else { 1 });
        let read: GroundVersion = postcard::from_bytes(&postcard::to_allocvec(&start)?)?;
        assert!(read.same_content(&start));
        let dug = |v| {
            let commit = GroundStore::new(Arc::new(v)).commit(&[], &[crater(10.0, 10.0, 20, 20)]);
            commit.version.corners.to_flat()
        };
        assert_eq!(dug(read), dug(start));
        Ok(())
    }

    /// The corners of a blocked cell stay where a crater digs.
    #[test]
    fn a_crater_leaves_the_corners_of_blocked_cells() {
        let mut v = GroundVersion::from_cells(20, 20, &[500; 400], &[0; 400], &[0; 400], NO_WATER, false);
        v.blocked_field_mut().set(10, 10, 1);
        apply_ground(&mut v, &[], &[crater(10.0, 10.0, 20, 20)]);
        for (x, y) in [(10, 10), (11, 10), (10, 11), (11, 11)] {
            assert!(!v.corner_open(x, y));
            assert_eq!(v.corner(x, y), 50.0, "({x}, {y})");
        }
        assert!(v.corner_open(9, 10) && v.corner(9, 10) < 50.0);
    }

    #[test]
    fn every_written_page_is_noted() {
        let base = version(130, 130, 260, true);
        let mut v = base.clone();
        let w = apply_ground(&mut v, &[], &[crater(64.0, 63.0, 130, 130)]);
        assert_ne!(v.corners.to_flat(), base.corners.to_flat());
        let noted = |s: &PageSet, p| s.contains(p);
        for p in 0..base.corner_page_count() {
            assert!(
                v.corners.same_page(&base.corners, p) || noted(&w.corners, p),
                "page {p}"
            );
        }
    }
}
