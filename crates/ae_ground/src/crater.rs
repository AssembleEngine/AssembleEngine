//! Impact craters on the corners of the cell grid: a bowl dug below the
//! ground, a raised rim and an ejecta blanket thinning outward, the material
//! for both taken from what the bowl dug out. A crater lands with its terrain patch
//! (`ae_nav::terrain::TerrainPatch::craters`), after the patch's cell
//! edits, and works on the ground as it stands then, through
//! [`GroundCorners`].
//!
//! The shape is fixed by the crater alone (whole centimetres a corner, from
//! the corner's distance to the crater's centre), so it costs nothing to
//! recompute and every copy of the terrain gets the same one. Then the
//! ground under the crater's window is evened out: no step between two
//! open 8-neighbours (corners) in the window may end steeper than
//! [`Crater::max_step`] or than it was before the crater, whichever is
//! more. Material moves from the higher corner to the lower one, so stacked
//! craters widen into a basin instead of digging a well no unit climbs
//! out of.
//!
//! The window's outermost ring of corners stays as it is, and bounds the
//! rest: no corner digs deeper or piles higher than `max_step` a step of
//! distance from the ring allows. If the evening out cannot meet the limit
//! anyway, the crater is tried at half and a quarter of its depth, and
//! otherwise left out. The corners of blocked cells are left as they are and
//! take no part in the evening out.
//!
//! Hard ground ([`GroundCorners::hardness`]) is dug less: the bowl's depth at a
//! corner is divided by its hardness, and the rim and the ejecta shrink by as
//! much as the whole bowl did. In the evening out the softer of two corners
//! moves more, by the same measure, so a pit beside hard ground slopes up to it
//! and hardly wears it.
//! Ground stays within 0..=2400 decimetres; the water surface stays.

use serde::{Deserialize, Serialize};

use crate::version::CM_PER_DM;

/// The ground a crater works on: the corners of a cell grid, addressed by
/// `(x, y)`. The crater only touches corners inside its window, which lies
/// on the map.
pub trait GroundCorners {
    /// Whether no cell around corner `(x, y)` is blocked.
    fn is_open(&self, x: i32, y: i32) -> bool;
    /// How many times as hard to dig as ordinary ground corner `(x, y)` is, at
    /// least 1.
    fn hardness(&self, _x: i32, _y: i32) -> i32 {
        1
    }
    /// The ground's height at corner `(x, y)`, under any water,
    /// centimetres.
    fn height(&self, x: i32, y: i32) -> i16;
    fn set_height(&mut self, x: i32, y: i32, cm: i16);
}

/// Ejecta thickness falls off as the cube of the distance in radii.
const EJECTA_EXPONENT: i32 = 3;
/// Sweeps of the evening out at most (it stops at the first sweep that
/// moves nothing).
const MAX_SWEEPS: usize = 64;
/// Highest ground (centimetres), as for height edits.
const MAX_GROUND: i32 = 2400 * CM_PER_DM;

/// A crater in cell units: the centre `(cx, cy)` in cells (cell `(x, y)`
/// spans `x..x + 1`), the radius in cells, the bowl's depth and the
/// requested rim height in decimetres.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Crater {
    pub cx: f32,
    pub cy: f32,
    pub radius: f32,
    pub depth: f32,
    pub rim: f32,
    /// How far the ejecta blanket reaches, in radii (at least 1).
    pub ejecta: f32,
    /// Fraction of the dug volume (0..=1) the rim and ejecta take.
    pub retention: f32,
    /// `true`: the rim takes exactly `retention` of the dug volume (its
    /// height follows); `false`: at most that, and never above `rim`.
    pub exact: bool,
    /// The steepest step (decimetres) the crater may leave between open
    /// 8-neighbours (corners), unless the ground was steeper there before it.
    pub max_step: i32,
    /// The inclusive window of corners the crater works on, clipped to the
    /// map; its outermost ring stays as it is.
    pub window: (i32, i32, i32, i32),
}

/// The corners beyond the ejecta that the evening out may still reach.
pub const MARGIN: i32 = 3;

impl Crater {
    /// The inclusive window of corners of a crater at `(cx, cy)` (cells) with
    /// `radius` (cells) and ejecta reaching `ejecta` radii, widened by
    /// [`MARGIN`] and clipped to a map of `cells_x` by `cells_y`. `None`
    /// when it misses the map.
    pub fn window_of(
        cx: f32,
        cy: f32,
        radius: f32,
        ejecta: f32,
        cells_x: i32,
        cells_y: i32,
    ) -> Option<(i32, i32, i32, i32)> {
        let reach = radius * ejecta.max(1.0);
        let x0 = (ae_math::ceil(cx - reach) as i32 - MARGIN).max(0);
        let y0 = (ae_math::ceil(cy - reach) as i32 - MARGIN).max(0);
        let x1 = (ae_math::floor(cx + reach) as i32 + MARGIN).min(cells_x);
        let y1 = (ae_math::floor(cy + reach) as i32 + MARGIN).min(cells_y);
        (x0 <= x1 && y0 <= y1).then_some((x0, y0, x1, y1))
    }

    /// The cells whose ground the crater may change, inclusive: all whose
    /// corners lie in the window (the ring around them stays). `None` for a
    /// window one corner wide.
    pub fn cells(&self) -> Option<(i32, i32, i32, i32)> {
        let (x0, y0, x1, y1) = self.window;
        (x0 < x1 && y0 < y1).then_some((x0, y0, x1 - 1, y1 - 1))
    }

    /// The crater's change of each corner of its window, row-major, in whole
    /// centimetres: negative inside the bowl, positive on the rim and the
    /// ejecta.
    pub fn shape(&self) -> Vec<i32> {
        self.shape_in(|_| 1)
    }

    /// [`Self::shape`] in ground whose hardness at each corner of the window
    /// (row-major) is `hard`.
    fn shape_in(&self, hard: impl Fn(usize) -> i32) -> Vec<i32> {
        let (x0, y0, x1, y1) = self.window;
        let (w, h) = ((x1 - x0 + 1) as usize, (y1 - y0 + 1) as usize);
        let (depth, rim) = (self.depth * CM_PER_DM as f32, self.rim * CM_PER_DM as f32);
        let inv_r2 = 1.0 / (self.radius * self.radius);
        let extent2 = self.ejecta.max(1.0) * self.ejecta.max(1.0);
        let mut dug = vec![0i32; w * h];
        let mut weight = vec![0f32; w * h];
        let mut weight_sum = 0f32;
        let (mut dug_sum, mut soft_sum) = (0i64, 0i64);
        for y in 0..h {
            let dy = (y0 + y as i32) as f32 - self.cy;
            for x in 0..w {
                let dx = (x0 + x as i32) as f32 - self.cx;
                let u2 = (dx * dx + dy * dy) * inv_r2;
                let k = y * w + x;
                if u2 < 1.0 {
                    let soft = round(depth * (1.0 - u2));
                    dug[k] = match hard(k) {
                        1 => soft,
                        n => round(soft as f32 / n as f32),
                    };
                    soft_sum += soft as i64;
                    dug_sum += dug[k] as i64;
                }
                weight[k] = deposit_weight(u2, self.ejecta.max(1.0), extent2);
                weight_sum += weight[k];
            }
        }
        let available = dug_sum as f32 * self.retention;
        // As much lower as the bowl is smaller for the hardness.
        let rim = match dug_sum == soft_sum {
            true => rim,
            false => rim * (dug_sum as f32 / soft_sum as f32),
        };
        let rim = if weight_sum <= 0.0 {
            0.0
        } else if self.exact {
            available / weight_sum
        } else {
            rim.min(available / weight_sum)
        };
        let mut out: Vec<i32> = dug.iter().zip(&weight).map(|(&d, &wt)| round(rim * wt) - d).collect();
        // Rounding may deposit more than the budget allows: take the excess
        // back from the thickest deposits, in corner order.
        let budget = if self.exact {
            i64::MAX
        } else {
            (ae_math::floor(available) as i64).max(0)
        };
        let mut deposited: i64 = out.iter().zip(&dug).map(|(&o, &d)| (o + d) as i64).sum();
        while deposited > budget {
            let Some(k) = (0..out.len())
                .filter(|&k| out[k] + dug[k] > 0)
                .max_by_key(|&k| (out[k] + dug[k], std::cmp::Reverse(k)))
            else {
                break;
            };
            out[k] -= 1;
            deposited -= 1;
        }
        out
    }

    /// Apply the crater to `terrain`: the shape, kept within the bounds
    /// the window's fixed border ring allows ([`bounds`]), then the evening
    /// out. If a step is still steeper than the limit and than before, it
    /// is tried again at half and a quarter of its depth and rim, and
    /// otherwise left out: a crater never leaves such a step.
    pub fn apply(&self, terrain: &mut impl GroundCorners) {
        let (x0, y0, x1, y1) = self.window;
        let (w, h) = ((x1 - x0 + 1) as usize, (y1 - y0 + 1) as usize);
        let max_step = self.max_step * CM_PER_DM;
        let corner = |k: usize| (x0 + (k % w) as i32, y0 + (k / w) as i32);
        let open: Vec<bool> = (0..w * h)
            .map(|k| {
                let (x, y) = corner(k);
                terrain.is_open(x, y)
            })
            .collect();
        let fixed: Vec<bool> = (0..w * h)
            .map(|k| k % w == 0 || k / w == 0 || k % w == w - 1 || k / w == h - 1)
            .collect();
        let before: Vec<i32> = (0..w * h)
            .map(|k| {
                let (x, y) = corner(k);
                terrain.height(x, y) as i32
            })
            .collect();
        let (low, high) = bounds(&before, &fixed, w, h, max_step);
        let hard: Vec<i32> = (0..w * h)
            .map(|k| {
                let (x, y) = corner(k);
                terrain.hardness(x, y).max(1)
            })
            .collect();
        let shape = match hard.iter().any(|&h| h > 1) {
            true => self.shape_in(|k| hard[k]),
            false => self.shape(),
        };
        for halving in 0..3 {
            let mut g = before.clone();
            for k in 0..w * h {
                if open[k] && !fixed[k] {
                    let d = shape[k] >> halving;
                    let (lo, hi) = (low[k].min(before[k]), high[k].max(before[k]));
                    g[k] = (before[k] + d).clamp(lo, hi).clamp(0, MAX_GROUND);
                }
            }
            even_out(&mut g, &before, &open, &fixed, &hard, w, h, max_step);
            if steepened(&g, &before, &open, w, h, max_step) {
                continue;
            }
            for k in 0..w * h {
                if g[k] != before[k] {
                    let (x, y) = corner(k);
                    terrain.set_height(x, y, g[k] as i16);
                }
            }
            return;
        }
    }
}

/// Round to the nearest whole number, halves away from zero.
fn round(v: f32) -> i32 {
    if v >= 0.0 {
        ae_math::floor(v + 0.5) as i32
    } else {
        -(ae_math::floor(-v + 0.5) as i32)
    }
}

/// The rim's share of a corner at `u2` (squared distance in radii): rising
/// as `u2` to the rim inside the bowl (the uplift under it), falling as the
/// distance's cube outside, tapered to 0 over the last fifth of the blanket.
fn deposit_weight(u2: f32, extent: f32, extent2: f32) -> f32 {
    if u2 <= 1.0 {
        return u2;
    }
    if u2 >= extent2 {
        return 0.0;
    }
    let u = ae_math::sqrt(u2);
    let taper_start = 1.0 + 0.8 * (extent - 1.0);
    let taper = 1.0 - smoothstep(taper_start, extent, u);
    let mut falloff = 1.0;
    for _ in 0..EJECTA_EXPONENT {
        falloff *= u;
    }
    taper / falloff
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    if b <= a {
        return if x < a { 0.0 } else { 1.0 };
    }
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Each pair of 8-neighbours once: east, south-west, south, south-east.
const FORWARD: [(i32, i32); 4] = [(1, 0), (-1, 1), (0, 1), (1, 1)];

/// The lowest and highest ground each corner of a `w` by `h` window may take
/// so that, from the fixed corners' `ground`, no path of 8-neighbour steps
/// needs one steeper than `max_step`: the fixed heights less and plus
/// `max_step` a step of distance (two passes each way, exact for
/// 8-neighbour distance).
fn bounds(ground: &[i32], fixed: &[bool], w: usize, h: usize, max_step: i32) -> (Vec<i32>, Vec<i32>) {
    let mut low: Vec<i32> = (0..w * h)
        .map(|k| if fixed[k] { ground[k] } else { i32::MIN / 2 })
        .collect();
    let mut high: Vec<i32> = (0..w * h)
        .map(|k| if fixed[k] { ground[k] } else { i32::MAX / 2 })
        .collect();
    let pass = |low: &mut Vec<i32>, high: &mut Vec<i32>, k: usize, j: usize| {
        low[k] = low[k].max(low[j] - max_step);
        high[k] = high[k].min(high[j] + max_step);
    };
    for y in 0..h {
        for x in 0..w {
            for (dx, dy) in [(-1, -1), (0, -1), (1, -1), (-1, 0)] {
                let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                if nx >= 0 && ny >= 0 && nx < w as i32 {
                    pass(&mut low, &mut high, y * w + x, ny as usize * w + nx as usize);
                }
            }
        }
    }
    for y in (0..h).rev() {
        for x in (0..w).rev() {
            for (dx, dy) in FORWARD {
                let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                if nx >= 0 && nx < w as i32 && ny < h as i32 {
                    pass(&mut low, &mut high, y * w + x, ny as usize * w + nx as usize);
                }
            }
        }
    }
    (low, high)
}

/// Whether a step between open 8-neighbours of the window is steeper in `g`
/// than `max_step` and than in `before`.
fn steepened(g: &[i32], before: &[i32], open: &[bool], w: usize, h: usize, max_step: i32) -> bool {
    (0..w * h).any(|i| {
        let (x, y) = ((i % w) as i32, (i / w) as i32);
        open[i]
            && FORWARD.iter().any(|&(dx, dy)| {
                let (nx, ny) = (x + dx, y + dy);
                if nx < 0 || nx >= w as i32 || ny >= h as i32 {
                    return false;
                }
                let j = ny as usize * w + nx as usize;
                open[j] && (g[i] - g[j]).abs() > max_step.max((before[i] - before[j]).abs())
            })
    })
}

/// Even out the ground `g` of a `w` by `h` window: while a step between two
/// open 8-neighbours exceeds `max_step` and its step in `before`, move half
/// the excess from the higher corner to the lower (row-major sweeps, at most
/// [`MAX_SWEEPS`]). The total stays, except against a `fixed` corner:
/// the other alone moves, to the limit.
///
/// Of two corners that are not as hard as each other the harder moves less, in
/// the ratio of their hardness; then the total does not stay either.
#[allow(clippy::too_many_arguments)]
fn even_out(
    g: &mut [i32],
    before: &[i32],
    open: &[bool],
    fixed: &[bool],
    hard: &[i32],
    w: usize,
    h: usize,
    max_step: i32,
) {
    for _ in 0..MAX_SWEEPS {
        let mut moved = false;
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                if !open[i] {
                    continue;
                }
                for (dx, dy) in FORWARD {
                    let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                    if nx < 0 || nx >= w as i32 || ny >= h as i32 {
                        continue;
                    }
                    let j = ny as usize * w + nx as usize;
                    if !open[j] {
                        continue;
                    }
                    let limit = max_step.max((before[i] - before[j]).abs());
                    let d = g[i] - g[j];
                    if d.abs() <= limit {
                        continue;
                    }
                    let (hi, lo) = if d > 0 { (i, j) } else { (j, i) };
                    let excess = d.abs() - limit;
                    match (fixed[hi], fixed[lo]) {
                        (true, true) => continue,
                        (true, false) => g[lo] += excess,
                        (false, true) => g[hi] -= excess,
                        (false, false) if hard[hi] != hard[lo] => {
                            // The softer's share, rounded up: it always moves.
                            let (a, b) = (hard[hi] as i64, hard[lo] as i64);
                            let soft = ((excess as i64 * a.max(b) + a + b - 1) / (a + b)) as i32;
                            let rest = excess - soft;
                            let (down, up) = if a > b { (rest, soft) } else { (soft, rest) };
                            g[hi] -= down;
                            g[lo] += up;
                        }
                        (false, false) => {
                            let m = (excess + 1) / 2;
                            g[hi] -= m;
                            g[lo] += m;
                        }
                    }
                    moved = true;
                }
            }
        }
        if !moved {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A square grid of corners, heights in centimetres.
    struct Terrain {
        cells: i32,
        height: Vec<i16>,
        blocked: Vec<u8>,
        hard: Vec<i32>,
    }

    impl Terrain {
        fn index(&self, x: i32, y: i32) -> usize {
            (y * self.cells + x) as usize
        }
    }

    impl GroundCorners for Terrain {
        fn is_open(&self, x: i32, y: i32) -> bool {
            self.blocked[self.index(x, y)] == 0
        }
        fn hardness(&self, x: i32, y: i32) -> i32 {
            self.hard[self.index(x, y)]
        }
        fn height(&self, x: i32, y: i32) -> i16 {
            self.height[self.index(x, y)]
        }
        fn set_height(&mut self, x: i32, y: i32, ground: i16) {
            let i = self.index(x, y);
            self.height[i] = ground;
        }
    }

    /// `height` decimetres everywhere.
    fn flat(cells: i32, height: i16) -> Terrain {
        let n = (cells * cells) as usize;
        let height = height * 10;
        Terrain {
            cells,
            height: vec![height; n],
            blocked: vec![0; n],
            hard: vec![1; n],
        }
    }

    fn crater(t: &Terrain, cx: f32, cy: f32) -> Crater {
        let (radius, ejecta) = (1.5, 3.0);
        Crater {
            cx,
            cy,
            radius,
            depth: 30.0,
            rim: 8.0,
            ejecta,
            retention: 0.6,
            exact: false,
            max_step: 60,
            window: Crater::window_of(cx, cy, radius, ejecta, t.cells - 1, t.cells - 1).unwrap(),
        }
    }

    /// Steps between open 8-neighbours steeper than `limit` (decimetres).
    fn steep(t: &Terrain, limit: i32) -> usize {
        let n = t.cells;
        let mut count = 0;
        for y in 0..n {
            for x in 0..n {
                for (dx, dy) in [(1, 0), (-1, 1), (0, 1), (1, 1)] {
                    let (a, b) = (x + dx, y + dy);
                    if (0..n).contains(&a) && (0..n).contains(&b) {
                        count += ((t.height(x, y) - t.height(a, b)).abs() as i32 > limit * 10) as usize;
                    }
                }
            }
        }
        count
    }

    #[test]
    fn a_crater_digs_a_bowl_and_raises_a_rim_from_what_it_dug() {
        let mut t = flat(64, 500);
        let c = crater(&t, 32.0, 32.0);
        let shape = c.shape();
        let dug: i32 = -shape.iter().filter(|&&d| d < 0).sum::<i32>();
        let laid: i32 = shape.iter().filter(|&&d| d > 0).sum();
        assert!(dug > 0 && laid > 0, "dug {dug}, laid {laid}");
        assert!(laid as f32 <= dug as f32 * c.retention, "laid {laid} of {dug} dug");
        c.apply(&mut t);
        let at = |x: i32, y: i32| t.height[(y * 64 + x) as usize];
        assert_eq!(at(32, 32), 4700, "the bowl's floor is `depth` down");
        assert!(at(34, 32) > 5000, "the rim stands above the ground");
        assert_eq!(at(10, 10), 5000, "far ground stays");
        assert_eq!(steep(&t, c.max_step), 0);
    }

    #[test]
    fn exact_retention_lays_that_share_of_what_it_dug() {
        let t = flat(64, 500);
        let c = Crater {
            exact: true,
            retention: 0.8,
            ..crater(&t, 20.25, 30.75)
        };
        let shape = c.shape();
        let dug = -shape.iter().filter(|&&d| d < 0).sum::<i32>() as f32;
        let laid = shape.iter().filter(|&&d| d > 0).sum::<i32>() as f32;
        // Whole centimetres a corner: within one a touched corner.
        let corners = shape.iter().filter(|&&d| d != 0).count() as f32;
        assert!((laid - dug * 0.8).abs() <= corners, "laid {laid} of {dug} dug");
    }

    /// Hundreds of craters on one spot widen into a basin: no step between
    /// open neighbours ends steeper than the limit.
    #[test]
    fn stacked_craters_leave_no_step_steeper_than_the_limit() {
        for (depth, count) in [(30.0, 5000), (300.0, 1000)] {
            let mut t = flat(96, 2000);
            for k in 0..count {
                let c = Crater {
                    depth,
                    ..crater(&t, 48.0 + (k % 5) as f32 * 0.3, 48.0 + (k % 3) as f32 * 0.4)
                };
                c.apply(&mut t);
            }
            let lowest = *t.height.iter().min().unwrap();
            println!(
                "depth {depth}, {count} craters: basin {} cm deep",
                20_000 - lowest as i32
            );
            assert_eq!(steep(&t, 60), 0, "depth {depth}, {count} craters");
        }
        // A front: overlapping craters scattered over 24 by 24 cells.
        let mut t = flat(96, 2000);
        let mut seed = 5u32;
        for _ in 0..3000 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let (x, y) = ((seed >> 8) % 2400, (seed >> 20) % 2400);
            crater(&t, 36.0 + x as f32 / 100.0, 36.0 + y as f32 / 100.0).apply(&mut t);
        }
        assert_eq!(steep(&t, 60), 0, "a front of craters");
    }

    /// Hard ground is dug by as much less, and wears hardly at all where soft
    /// ground beside it is dug away; no step is left that a unit could not climb.
    #[test]
    fn hard_ground_is_dug_less() {
        let sank = |hard: i32, n: i32| {
            let mut t = flat(96, 2000);
            t.hard = (0..96 * 96).map(|k| if k % 96 >= 48 { hard } else { 1 }).collect();
            for k in 0..n {
                let c = crater(&t, 38.5 + (k % 21) as f32, 43.5 + (k / 21 % 9) as f32);
                c.apply(&mut t);
            }
            assert_eq!(steep(&t, 60), 0, "hardness {hard}");
            let mean = |xs: std::ops::Range<i32>| {
                let n = xs.len() as i32 * 5;
                let all = xs.flat_map(|x| (46..51).map(move |y| (x, y)));
                all.map(|(x, y)| 20_000 - t.height(x, y) as i32).sum::<i32>() / n
            };
            [mean(40..46), mean(48..50), mean(52..58)]
        };
        let (one, ten, fifty) = (sank(1, 189), sank(10, 189), sank(50, 189));
        assert!(one.iter().all(|&s| s > 300), "{one:?}");
        assert!(ten[0] > one[0] / 2, "the soft side is dug: {ten:?} {one:?}");
        assert!(ten[2] * 7 < one[2] && ten[2] > 0, "{ten:?} {one:?}");
        assert!(ten[1] * 4 < one[1], "the edge, beside the soft side: {ten:?} {one:?}");
        assert!(fifty[2] < ten[2] && fifty[1] < ten[1], "{fifty:?} {ten:?}");
    }

    /// Ground steeper than the limit before the crater stays as steep, no
    /// steeper; a blocked cell keeps its height.
    #[test]
    fn steps_steeper_before_stay_and_blocked_cells_keep_their_height() {
        let mut t = flat(64, 900);
        for y in 0..64 {
            for x in 34..64 {
                t.height[(y * 64 + x) as usize] = 11_000;
            }
        }
        t.blocked[(30 * 64 + 30) as usize] = 1;
        let before = steep(&t, 60);
        for _ in 0..50 {
            crater(&t, 31.5, 31.5).apply(&mut t);
        }
        assert_eq!(t.height[(30 * 64 + 30) as usize], 9000);
        let max_cliff = (0..64)
            .map(|y| (t.height[(y * 64 + 33) as usize] - t.height[(y * 64 + 34) as usize]).abs())
            .max()
            .unwrap();
        assert!(max_cliff <= 2000, "the 20 m cliff became {max_cliff} cm");
        assert!(before > 0);
    }
}
