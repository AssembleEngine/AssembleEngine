//! A grid over points, for the searches of avoidance and of the collision step.
use crate::math::WorldPos;
use crate::par::Par;
use std::ops::{Range, Sub};

/// Buckets a grid has a table for: as many per point, and at least so many.
const TABLE_BUCKETS_PER_POINT: i64 = 8;
const TABLE_BUCKETS_MIN: i64 = 1 << 12;

/// Points by (bucket row, bucket column, index).
///
/// Where the points stand close enough together (`TABLE_BUCKETS_PER_POINT`),
/// a table says where each bucket starts: the points are counted into it, not
/// sorted, and a lookup is two reads. A few points far apart are sorted, and a
/// row's buckets are found by binary search, so that memory and time follow
/// the number of points and not the size of the map.
pub(crate) struct Grid {
    pub(crate) cell: f32,
    min_x: i32,
    min_y: i32,
    /// Bucket columns of the table; 0 without one.
    pub(crate) cols: usize,
    rows: usize,
    /// Where each bucket starts, row by row, or without a table each row.
    start: Vec<u32>,
    /// The points' bucket columns, without a table only.
    columns: Vec<i32>,
    /// The points' positions and indices, in the grid's order.
    pub(crate) at: Vec<WorldPos>,
    pub(crate) ids: Vec<u32>,
}

impl Grid {
    pub(crate) fn build(n: usize, cell: f32, par: &Par, pos: impl Fn(usize) -> WorldPos + Sync) -> Self {
        let mut buckets = vec![(0i32, 0i32); n];
        par.chunks_mut_at(&mut buckets, |first, chunk| {
            for (k, b) in chunk.iter_mut().enumerate() {
                let p = pos(first + k);
                *b = (ae_math::floor(p.y / cell) as i32, ae_math::floor(p.x / cell) as i32);
            }
        });
        let (mut min, mut max) = ((i32::MAX, i32::MAX), (i32::MIN, i32::MIN));
        for b in &buckets {
            min = (min.0.min(b.0), min.1.min(b.1));
            max = (max.0.max(b.0), max.1.max(b.1));
        }
        if n == 0 {
            (min, max) = ((0, 0), (0, 0));
        }
        let rows = (max.0 as i64 - min.0 as i64 + 1) as usize;
        let cols = max.1 as i64 - min.1 as i64 + 1;
        let most = (n as i64 * TABLE_BUCKETS_PER_POINT).max(TABLE_BUCKETS_MIN);
        let cols = if (rows as i64).saturating_mul(cols) <= most {
            cols as usize
        } else {
            0
        };
        let mut grid = Self {
            cell,
            min_x: min.1,
            min_y: min.0,
            cols,
            rows,
            start: vec![0u32; rows * cols.max(1) + 1],
            columns: Vec::new(),
            at: Vec::new(),
            ids: Vec::new(),
        };
        if cols > 0 {
            let of = |b: &(i32, i32)| (b.0 - min.0) as usize * cols + (b.1 - min.1) as usize;
            for b in &buckets {
                grid.start[of(b)] += 1;
            }
            // Each bucket's end, then filled from the back: the points come
            // out in index order and the ends have become the starts.
            let mut sum = 0;
            for s in &mut grid.start {
                sum += *s;
                *s = sum;
            }
            grid.ids = vec![0; n];
            for (i, b) in buckets.iter().enumerate().rev() {
                let s = &mut grid.start[of(b)];
                *s -= 1;
                grid.ids[*s as usize] = i as u32;
            }
        } else {
            let mut keys: Vec<(i32, i32, u32)> =
                buckets.iter().enumerate().map(|(i, b)| (b.0, b.1, i as u32)).collect();
            par.sort_unstable(&mut keys);
            for k in &keys {
                grid.start[(k.0 - min.0) as usize + 1] += 1;
            }
            for r in 1..grid.start.len() {
                grid.start[r] += grid.start[r - 1];
            }
            grid.columns = keys.iter().map(|k| k.1).collect();
            grid.ids = keys.iter().map(|k| k.2).collect();
        }
        grid.at = vec![WorldPos::ZERO; n];
        let ids = &grid.ids;
        par.chunks_mut_at(&mut grid.at, |first, chunk| {
            for (q, &i) in chunk.iter_mut().zip(&ids[first..]) {
                *q = pos(i as usize);
            }
        });
        grid
    }

    /// Whether any point lies within `range` of `p`.
    pub(crate) fn any_within(&self, p: WorldPos, range: f32) -> bool {
        let r = ae_math::ceil(range / self.cell) as i32;
        let bx = ae_math::floor(p.x / self.cell) as i32;
        let by = ae_math::floor(p.y / self.cell) as i32;
        let range_sq = range * range;
        (by - r..=by + r).any(|y| {
            self.at[self.row(y, bx - r, bx + r)].iter().any(|q| {
                let d = q.sub(p);
                d.x * d.x + d.y * d.y <= range_sq
            })
        })
    }

    /// Places of the points in bucket row `y`, columns `x0..=x1`.
    #[inline]
    pub(crate) fn row(&self, y: i32, x0: i32, x1: i32) -> Range<usize> {
        let r = y - self.min_y;
        if r < 0 || r as usize >= self.rows {
            return 0..0;
        }
        let r = r as usize;
        if self.cols > 0 {
            let x0 = (x0 - self.min_x).max(0);
            let x1 = (x1 - self.min_x).min(self.cols as i32 - 1);
            if x0 > x1 {
                return 0..0;
            }
            let row = r * self.cols;
            return self.start[row + x0 as usize] as usize..self.start[row + x1 as usize + 1] as usize;
        }
        let first = self.start[r] as usize;
        let row = &self.columns[first..self.start[r + 1] as usize];
        let lo = row.partition_point(|&x| x < x0);
        let hi = row.partition_point(|&x| x <= x1);
        first + lo..first + hi.max(lo)
    }
}
