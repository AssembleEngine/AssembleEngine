//! The square a map lies in: the engine's maps are square, and some of Recoil's
//! are not. Such a map is in the middle. Beside it its ground goes on
//! mirrored, as the land past a map's edge does, and darker; it is closed.

use super::look::Colour;

/// How bright the colours are beside the map, and over how many metres they
/// get so.
const DIM: f32 = 0.4;
const FADE: f32 = 64.0;

/// Cells, all of them.
pub struct Frame {
    w: usize,
    h: usize,
    pub side: usize,
    /// How much of the square is left of the map and over it.
    pub left: usize,
    pub top: usize,
}

/// A place along a side `n` long that is mirrored at both ends, and whether
/// it is on the side itself. `both`: the ends are places too (corners).
fn mirrored(at: isize, n: usize, both: bool) -> (usize, bool) {
    let (n, last) = (n as isize, n as isize - 1 + both as isize);
    let to = at.rem_euclid(2 * n);
    let to = if to <= last { to } else { 2 * n - 1 + both as isize - to };
    (to as usize, (0..=last).contains(&at))
}

impl Frame {
    pub fn new(w: usize, h: usize) -> Self {
        let side = w.max(h);
        Self {
            w,
            h,
            side,
            left: (side - w) / 2,
            top: (side - h) / 2,
        }
    }

    /// Where the map's own corner is, metres.
    pub fn origin(&self) -> [f64; 2] {
        [self.left, self.top].map(|v| v as f64 * super::CELL)
    }

    /// The map's place that is at one of the square, for a grid with `n`
    /// places to a cell, and whether it is on the map.
    fn place(&self, x: usize, y: usize, n: usize, both: bool) -> (usize, usize, bool) {
        let of = |v: usize, off: usize, size: usize| mirrored(v as isize - (off * n) as isize, size * n, both);
        let ((x, across), (y, down)) = (of(x, self.left, self.w), of(y, self.top, self.h));
        (x, y, across && down)
    }

    pub fn cell(&self, x: usize, y: usize) -> (usize, usize, bool) {
        self.place(x, y, 1, false)
    }

    /// A value per corner.
    pub fn corners(&self, of: &[f32]) -> Vec<f32> {
        let n = self.side + 1;
        (0..n * n)
            .map(|i| {
                let (x, y, _) = self.place(i % n, i / n, 1, true);
                of[y * (self.w + 1) + x]
            })
            .collect()
    }

    /// The map's block of 4 by 4 texels (8 texels to a cell) at the `i`th of
    /// the square; none beside the map.
    pub fn block(&self, i: usize) -> Option<usize> {
        let (x, y, inside) = self.place(i % (self.side * 2), i / (self.side * 2), 2, false);
        inside.then_some(y * self.w * 2 + x)
    }

    /// A colour per texel, 8 to a cell.
    pub fn colours(&self, of: Vec<Colour>) -> Vec<Colour> {
        if self.w == self.h {
            return of;
        }
        let n = self.side * 8;
        // How far past the map's side a texel is.
        let past = |v: usize, off: usize, size: usize| {
            let (from, to) = (off * 8, (off + size) * 8);
            from.saturating_sub(v).max((v + 1).saturating_sub(to)) as f32
        };
        (0..n * n)
            .map(|i| {
                let (x, y, _) = self.place(i % n, i / n, 8, false);
                let far = past(i % n, self.left, self.w).max(past(i / n, self.top, self.h));
                let share = 1.0 - (1.0 - DIM) * (far / FADE).min(1.0);
                of[y * self.w * 8 + x].map(|v| v * share)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_map_is_mirrored_beside_itself() {
        let row = |both| -> Vec<(usize, bool)> { (-4..8).map(|i| mirrored(i, 3, both)).collect() };
        let at = |both| -> Vec<usize> { row(both).iter().map(|r| r.0).collect() };
        assert_eq!(at(false), [2, 2, 1, 0, 0, 1, 2, 2, 1, 0, 0, 1]);
        assert_eq!(at(true), [2, 3, 2, 1, 0, 1, 2, 3, 2, 1, 0, 1]);
        assert_eq!(row(false).iter().filter(|r| r.1).count(), 3);
        assert_eq!(row(true).iter().filter(|r| r.1).count(), 4);
    }

    #[test]
    fn a_square_map_is_its_own_frame() {
        let f = Frame::new(4, 4);
        assert_eq!((f.side, f.origin()), (4, [0.0, 0.0]));
        let corners: Vec<f32> = (0..25).map(|i| i as f32).collect();
        assert_eq!(f.corners(&corners), corners);
        assert!((0..64).all(|i| f.block(i) == Some(i)));
    }

    #[test]
    fn blocks_and_colours_stay_together() {
        // Two cells across and four down: one cell on each side.
        let f = Frame::new(2, 4);
        assert_eq!((f.side, f.left, f.top), (4, 1, 0));
        let of: Vec<Colour> = (0..16 * 32)
            .map(|i| [(i % 16) as f32 + 1.0, (i / 16) as f32, 0.0])
            .collect();
        let to = f.colours(of);
        assert_eq!(to.len(), 32 * 32);
        for i in 0..8 * 8 {
            let c = to[i / 8 * 4 * 32 + i % 8 * 4];
            match f.block(i) {
                Some(b) => assert_eq!(c, [(b % 4 * 4) as f32 + 1.0, (b / 4 * 4) as f32, 0.0], "block {i}"),
                None => assert!(!(2..6).contains(&(i % 8)), "block {i}"),
            }
        }
        // The first texel past the map is the map's last, a little darker.
        assert!(
            to[24][0] < 16.0 && to[24][0] > 15.0 && to[7][0] < 1.0,
            "{} {}",
            to[24][0],
            to[7][0]
        );
    }
}
