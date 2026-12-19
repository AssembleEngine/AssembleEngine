//! Visibility: which cells of the map each side sees now and has ever seen,
//! a bitmap per flag, as a singleton of the sim.
//!
//! The engine's `host(sensors)` fills it at the end of every tick, after
//! every system scheduled before it, from each entity's `Position`, `Team`
//! and `Sensor` (`ae_sdk::nav`). Any system may read it: one of the tick
//! sees the last tick's, a stream system the one just done.
//!
//! The game declares the singleton, named `Visibility`, because only it
//! knows how many sides there are:
//!
//! ```ignore
//! #[repr(C)]
//! #[derive(Clone, Copy, Component)]
//! #[component(singleton)]
//! pub struct Visibility {
//!     #[field(bytes)]
//!     pub grid: Grid,
//!     #[field(bytes)]
//!     pub sides: [Side; ALLIES as usize],
//! }
//! ```
//!
//! Side `n` is allyteam `n` (`Team::ally`). The service sets the value the
//! first time it runs; before that the world has none. It is far too big
//! for a stack: read it in place (`Run::single`).

use crate::math::floor;

/// In line of sight now.
pub const IN_LOS: u8 = 1 << 0;
/// On radar now, in line of sight or not.
pub const IN_RADAR: u8 = 1 << 1;
/// On sonar now. `host(sensors)` does not stamp sonar yet: never set.
pub const IN_SONAR: u8 = 1 << 2;
/// Has been in line of sight at some tick, this one included: explored.
pub const PREV_LOS: u8 = 1 << 3;
/// Has been on radar at some tick, this one included.
pub const PREV_RADAR: u8 = 1 << 4;
/// Has been on sonar at some tick, this one included.
pub const PREV_SONAR: u8 = 1 << 5;

/// Flags, and so bitmaps, a side.
pub const PLANES: usize = 6;

/// Most cells along a side of the map: 20,480 m of 32 m cells.
pub const MAX_CELLS: usize = 640;

/// Words of a bitmap; a smaller map uses the first `stride * height`.
pub const PLANE_WORDS: usize = MAX_CELLS.div_ceil(64) * MAX_CELLS;

/// The cells the bitmaps are over.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grid {
    pub width: u32,
    pub height: u32,
    /// Words a row: a row starts at a word of its own.
    pub stride: u32,
    /// A cell's side, world units.
    pub cell: f32,
}

impl Grid {
    /// The cell of a world position, clamped to the map.
    pub fn cell_of(&self, x: f32, y: f32) -> (u32, u32) {
        let c = |v: f32, n: u32| {
            let f = floor(v / self.cell);
            if f < 0.0 { 0 } else { (f as u32).min(n - 1) }
        };
        (c(x, self.width), c(y, self.height))
    }
}

/// One side's bitmaps: bit `x % 64` of word `y * stride + x / 64` is cell
/// (x, y).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Side {
    /// By flag: `IN_LOS` (bit 0) first.
    pub planes: [[u64; PLANE_WORDS]; PLANES],
}

impl Side {
    /// The flags of the cell of a world position.
    pub fn at(&self, grid: &Grid, x: f32, y: f32) -> u8 {
        let (cx, cy) = grid.cell_of(x, y);
        let word = (cy * grid.stride + cx / 64) as usize;
        let bit = |(i, plane): (usize, &[u64; PLANE_WORDS])| ((plane[word] >> (cx % 64) & 1) as u8) << i;
        self.planes.iter().enumerate().map(bit).fold(0, |flags, b| flags | b)
    }

    /// The bitmap of one flag, `stride * height` words.
    pub fn plane(&self, grid: &Grid, flag: u8) -> &[u64] {
        &self.planes[flag.trailing_zeros() as usize][..(grid.stride * grid.height) as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cell_has_the_flags_of_its_bitmaps() {
        // Two words a row, cells of 32.
        let grid = Grid {
            width: 70,
            height: 3,
            stride: 2,
            cell: 32.0,
        };
        // SAFETY: integers, all zero.
        let mut side: Box<Side> = unsafe { Box::new_zeroed().assume_init() };
        // Cell (65, 2): word 5, bit 1.
        side.planes[1][5] = 2;
        side.planes[3][5] = 2;
        assert_eq!(side.at(&grid, 65.5 * 32.0, 2.5 * 32.0), IN_RADAR | PREV_LOS);
        assert_eq!(side.at(&grid, 64.5 * 32.0, 2.5 * 32.0), 0);
        assert_eq!(grid.cell_of(-5.0, 1e6), (0, 2), "clamped to the map");
        assert_eq!(side.plane(&grid, PREV_LOS), [0, 0, 0, 0, 0, 2]);
    }
}
