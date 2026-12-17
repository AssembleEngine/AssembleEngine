//! A field of cells on square pages of [`PAGE`] by [`PAGE`] cells, each
//! behind an `Arc`, and the page table behind one too. Cloning a field
//! copies nothing; a write copies the table and the page only while another
//! field still holds them (copy-on-write), so versions of the ground share
//! every page neither edited, and the tables of the fields no edit touched.
//!
//! A page's refcount decides only whether a write copies it, never a
//! value: nothing read from a field depends on which pages are shared.

use std::sync::Arc;

/// Pages are `1 << PAGE_SHIFT` cells on a side.
pub const PAGE_SHIFT: u32 = 6;
/// Cells on a page's side (64).
pub const PAGE: i32 = 1 << PAGE_SHIFT;
/// Cells on a page (4,096).
pub const PAGE_CELLS: usize = 1 << (2 * PAGE_SHIFT);
const MASK: i32 = PAGE - 1;

/// One page, row-major.
pub type Page<T> = [T; PAGE_CELLS];

/// A map's pages, each a `P`: one array of cells ([`Paged`]) or several
/// that change together, which then share a page table.
#[derive(Clone, Debug)]
pub struct Pages<P> {
    cells_x: i32,
    cells_y: i32,
    pages_x: i32,
    pages: Arc<[Arc<P>]>,
}

/// A `cells_x` by `cells_y` field on pages, row-major. The edge pages are
/// padded with `T::default()`; pad cells are never written ([`Paged::set`]
/// is bounds-checked) and never read by a loop over the map's cells.
pub type Paged<T> = Pages<Page<T>>;

/// The index of cell `(x, y)` within its page.
#[inline(always)]
pub fn in_page(x: i32, y: i32) -> usize {
    (((y & MASK) << PAGE_SHIFT) | (x & MASK)) as usize
}

impl<P: Clone> Pages<P> {
    /// The pages of a map of `cells_x` by `cells_y` cells, each made from
    /// its first cell.
    pub fn build(cells_x: i32, cells_y: i32, mut page: impl FnMut(i32, i32) -> Arc<P>) -> Self {
        assert!(cells_x >= 0 && cells_y >= 0, "negative field size");
        let pages_x = (cells_x + MASK) >> PAGE_SHIFT;
        let pages_y = (cells_y + MASK) >> PAGE_SHIFT;
        let pages = (0..pages_y)
            .flat_map(|py| (0..pages_x).map(move |px| (px * PAGE, py * PAGE)))
            .map(|(x0, y0)| page(x0, y0))
            .collect();
        Self {
            cells_x,
            cells_y,
            pages_x,
            pages,
        }
    }

    pub fn cells_x(&self) -> i32 {
        self.cells_x
    }
    pub fn cells_y(&self) -> i32 {
        self.cells_y
    }
    pub fn pages_x(&self) -> i32 {
        self.pages_x
    }
    pub fn pages_y(&self) -> i32 {
        if self.pages_x == 0 {
            0
        } else {
            self.pages.len() as i32 / self.pages_x
        }
    }
    /// Number of pages.
    pub fn page_count(&self) -> usize {
        self.pages.len()
    }

    /// The page holding cell `(x, y)`.
    #[inline(always)]
    pub fn page_of(&self, x: i32, y: i32) -> usize {
        ((y >> PAGE_SHIFT) * self.pages_x + (x >> PAGE_SHIFT)) as usize
    }

    /// Page `(px, py)`.
    #[inline]
    pub fn page(&self, px: i32, py: i32) -> &P {
        &self.pages[(py * self.pages_x + px) as usize]
    }

    /// Page `p` in row-major page order.
    #[inline(always)]
    pub fn page_at(&self, p: usize) -> &P {
        &self.pages[p]
    }

    /// Page `p`, to write: the table and the page are copied first, each
    /// only if another field still holds it.
    pub fn page_mut(&mut self, p: usize) -> &mut P {
        Arc::make_mut(&mut Arc::make_mut(&mut self.pages)[p])
    }

    /// `each` of the in-page indices of page `p`'s cells that lie on the
    /// map, row-major.
    pub fn each_on_page(&self, p: usize, mut each: impl FnMut(usize)) {
        let (px, py) = (p as i32 % self.pages_x, p as i32 / self.pages_x);
        let w = (self.cells_x - px * PAGE).min(PAGE);
        let h = (self.cells_y - py * PAGE).min(PAGE);
        for y in 0..h {
            for x in 0..w {
                each(in_page(x, y));
            }
        }
    }

    /// Row `y` from `x0` to `x1` (exclusive, both clamped to the map), in
    /// spans of one page each, of the array `of` picks from a page:
    /// `(first x, cells)`.
    pub fn row_of<'a, T: 'a>(
        &'a self,
        of: impl Fn(&'a P) -> &'a Page<T>,
        y: i32,
        x0: i32,
        x1: i32,
    ) -> impl Iterator<Item = (i32, &'a [T])> {
        let x0 = x0.max(0);
        let x1 = x1.min(self.cells_x);
        let on = y >= 0 && y < self.cells_y && x0 < x1;
        let (mut x, end) = if on { (x0, x1) } else { (0, 0) };
        std::iter::from_fn(move || {
            if x >= end {
                return None;
            }
            let stop = ((x | MASK) + 1).min(end);
            let page = of(&self.pages[self.page_of(x, y)]);
            let at = in_page(x, y);
            let span = &page[at..at + (stop - x) as usize];
            let start = x;
            x = stop;
            Some((start, span))
        })
    }

    /// Whether page `p` is the same allocation in both fields. A reader's
    /// shortcut for skipping unchanged pages; the sim never asks it.
    pub fn same_page(&self, other: &Self, p: usize) -> bool {
        Arc::ptr_eq(&self.pages[p], &other.pages[p])
    }
}

impl<T: Copy + Default + PartialEq + 'static> Paged<T> {
    /// The field of `cells_x` by `cells_y` cells from a row-major `flat`.
    pub fn from_flat(cells_x: i32, cells_y: i32, flat: &[T]) -> Self {
        assert_eq!(flat.len(), cells_x as usize * cells_y as usize, "flat field size");
        Self::build(cells_x, cells_y, |x0, y0| {
            let mut page: Box<Page<T>> = vec![T::default(); PAGE_CELLS]
                .into_boxed_slice()
                .try_into()
                .ok()
                .unwrap();
            let x1 = (x0 + PAGE).min(cells_x);
            for y in y0..(y0 + PAGE).min(cells_y) {
                let row = (y * cells_x) as usize;
                let at = in_page(0, y);
                page[at..at + (x1 - x0) as usize].copy_from_slice(&flat[row + x0 as usize..row + x1 as usize]);
            }
            Arc::from(page)
        })
    }

    /// The field as one row-major slice of the map's cells.
    pub fn to_flat(&self) -> Vec<T> {
        let mut out = Vec::with_capacity(self.cells_x as usize * self.cells_y as usize);
        for y in 0..self.cells_y {
            for (_, span) in self.row(y, 0, self.cells_x) {
                out.extend_from_slice(span);
            }
        }
        out
    }

    /// Cell `(x, y)`, which must lie on the map.
    #[inline(always)]
    pub fn get(&self, x: i32, y: i32) -> T {
        debug_assert!(x >= 0 && y >= 0 && x < self.cells_x && y < self.cells_y);
        self.pages[self.page_of(x, y)][in_page(x, y)]
    }

    /// The `N` by `N` cells from `(x, y)` on, `[row][column]`; all must lie
    /// on the map. Most blocks lie on one page, and are read from it row by
    /// row.
    #[inline]
    pub fn block<const N: usize>(&self, x: i32, y: i32) -> [[T; N]; N] {
        let n = N as i32;
        debug_assert!(x >= 0 && y >= 0 && x + n <= self.cells_x && y + n <= self.cells_y);
        let mut out = [[T::default(); N]; N];
        if (x & MASK) + n <= PAGE && (y & MASK) + n <= PAGE {
            let page: &Page<T> = &self.pages[self.page_of(x, y)];
            let at = in_page(x, y);
            for (row, cells) in out.iter_mut().zip(page[at..].chunks(PAGE as usize)) {
                row.copy_from_slice(&cells[..N]);
            }
        } else {
            for (j, row) in out.iter_mut().enumerate() {
                for (i, c) in row.iter_mut().enumerate() {
                    *c = self.get(x + i as i32, y + j as i32);
                }
            }
        }
        out
    }

    /// Set cell `(x, y)` to `v`; `false`, with nothing written, when the
    /// cell is off the map or already holds `v`. The page is copied first
    /// only if another field still holds it.
    pub fn set(&mut self, x: i32, y: i32, v: T) -> bool {
        if x < 0 || y < 0 || x >= self.cells_x || y >= self.cells_y {
            return false;
        }
        let (p, k) = (self.page_of(x, y), in_page(x, y));
        if self.pages[p][k] == v {
            return false;
        }
        self.page_mut(p)[k] = v;
        true
    }

    /// [`Pages::row_of`] of the field.
    pub fn row(&self, y: i32, x0: i32, x1: i32) -> impl Iterator<Item = (i32, &[T])> {
        self.row_of(|page| page, y, x0, x1)
    }
}

/// A set of pages, by index, kept in the order they were first added.
#[derive(Clone, Debug, Default)]
pub struct PageSet {
    marked: Vec<bool>,
    list: Vec<usize>,
}

impl PageSet {
    /// An empty set over `pages` pages.
    pub fn new(pages: usize) -> Self {
        Self {
            marked: vec![false; pages],
            list: Vec::new(),
        }
    }
    pub fn insert(&mut self, p: usize) {
        if !self.marked[p] {
            self.marked[p] = true;
            self.list.push(p);
        }
    }
    pub fn contains(&self, p: usize) -> bool {
        self.marked[p]
    }
    /// The pages, in the order they were first added.
    pub fn pages(&self) -> &[usize] {
        &self.list
    }
    pub fn is_empty(&self) -> bool {
        self.list.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field(cx: i32, cy: i32) -> (Vec<i16>, Paged<i16>) {
        let flat: Vec<i16> = (0..cx * cy).map(|i| (i * 7 % 3001) as i16).collect();
        let p = Paged::from_flat(cx, cy, &flat);
        (flat, p)
    }

    #[test]
    fn from_flat_round_trips_at_odd_sizes() {
        for (cx, cy) in [(1, 1), (64, 64), (65, 65), (130, 7), (7, 130), (0, 0)] {
            let (flat, p) = field(cx, cy);
            assert_eq!(p.to_flat(), flat, "{cx}x{cy}");
            for y in 0..cy {
                for x in 0..cx {
                    assert_eq!(p.get(x, y), flat[(y * cx + x) as usize]);
                }
            }
            assert_eq!(p.page_count(), (((cx + 63) / 64) * ((cy + 63) / 64)) as usize);
        }
    }

    #[test]
    fn a_block_is_its_cells() {
        let (_, p) = field(130, 70);
        for y in 0..=70 - 5 {
            for x in 0..=130 - 5 {
                let want: [[i16; 5]; 5] =
                    std::array::from_fn(|j| std::array::from_fn(|i| p.get(x + i as i32, y + j as i32)));
                assert_eq!(p.block::<5>(x, y), want, "at ({x}, {y})");
            }
        }
    }

    #[test]
    fn rows_come_in_page_spans() {
        let (flat, p) = field(150, 3);
        let spans: Vec<(i32, usize)> = p.row(1, 10, 140).map(|(x, s)| (x, s.len())).collect();
        assert_eq!(spans, vec![(10, 54), (64, 64), (128, 12)]);
        let cells: Vec<i16> = p.row(1, 10, 140).flat_map(|(_, s)| s.iter().copied()).collect();
        assert_eq!(cells, flat[150 + 10..150 + 140]);
        assert_eq!(p.row(1, -5, 500).map(|(_, s)| s.len()).sum::<usize>(), 150);
        assert_eq!(p.row(3, 0, 150).count(), 0);
        assert_eq!(p.row(0, 20, 20).count(), 0);
    }

    #[test]
    fn a_write_copies_a_page_only_while_it_is_shared() {
        let (_, mut a) = field(130, 130);
        // Not shared: the write lands in place.
        let before = Arc::as_ptr(&a.pages[0]);
        assert!(a.set(1, 1, -1));
        assert_eq!(Arc::as_ptr(&a.pages[0]), before);

        // Shared: the write copies that page only; the other copy keeps
        // its value.
        let b = a.clone();
        assert!((0..a.page_count()).all(|p| a.same_page(&b, p)));
        assert!(a.set(70, 2, -2));
        assert!(!a.same_page(&b, a.page_of(70, 2)));
        for p in (0..a.page_count()).filter(|&p| p != a.page_of(70, 2)) {
            assert!(a.same_page(&b, p), "page {p}");
        }
        assert_eq!(a.get(70, 2), -2);
        assert_ne!(b.get(70, 2), -2);

        // A second write to the now unshared page copies nothing.
        let copied = Arc::as_ptr(&a.pages[a.page_of(70, 2)]);
        assert!(a.set(71, 2, -3));
        assert_eq!(Arc::as_ptr(&a.pages[a.page_of(71, 2)]), copied);

        // Writing the value a cell holds, or off the map, copies nothing.
        let c = a.clone();
        assert!(!a.set(1, 1, -1));
        assert!(!a.set(130, 0, 5) && !a.set(-1, 0, 5) && !a.set(0, 130, 5));
        assert!((0..a.page_count()).all(|p| a.same_page(&c, p)));
    }

    #[test]
    fn page_sets_keep_first_insertion_order() {
        let mut s = PageSet::new(8);
        for p in [5, 2, 5, 7, 2] {
            s.insert(p);
        }
        assert_eq!(s.pages(), &[5, 2, 7]);
        assert!(s.contains(7) && !s.contains(0));
    }
}
