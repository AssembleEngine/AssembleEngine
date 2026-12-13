//! A segment against the ground: where it first meets the bed or crosses
//! the water's surface.
//!
//! World points are `[x, height, y]`: the cell grid's x, the height
//! (metres) and the grid's y. The bed is [`sample::height`]'s surface:
//! over each cell, the bilinear blend of its four corners' heights (each
//! the mean of the cells around the corner). [`march`] walks the cells the
//! segment's horizontal projection crosses, in order (a DDA: each piece of
//! the segment between two grid lines lies over one cell), and in each
//! solves where the segment's height minus the blend, a quadratic in the
//! segment's parameter there, first reaches 0, so it finds grazes and
//! saddles that a test of the ends would miss.
//!
//! The ground and the water exist over the map only: the segment is
//! clipped to the map's rectangle, and the part outside it hits nothing
//! (a segment that starts off the map under the ground's height hits where
//! it reaches the map's edge).
//!
//! The arithmetic follows the sim's float rules (plain `+ - * /`, `sqrt`
//! through `ae_math`, no fused multiply-add, a fixed order), and finite
//! input makes no NaN.

use crate::sample;
use crate::version::{GroundVersion, NO_WATER};

/// Where a segment first meets the ground: the parameter along it (`toi`,
/// 0..=1), the point there, and whether it is the water's surface (else
/// the bed).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    pub toi: f32,
    pub point: [f32; 3],
    pub water: bool,
}

/// The first point of the segment `from → to` at or under the bed (with
/// `ground`), or where it crosses the water's surface, from above or from
/// below (with `water`; where the water covers the bed there), on cells of
/// `cell_size` world units. A segment starting under the bed hits it at 0
/// (or where it enters the map); one that stays in the water never hits
/// the surface. On a tie the bed wins.
pub fn march(
    v: &GroundVersion,
    cell_size: f32,
    from: [f32; 3],
    to: [f32; 3],
    ground: bool,
    water: bool,
) -> Option<Hit> {
    let (w, h) = (v.cells_x as f32 * cell_size, v.cells_y as f32 * cell_size);
    let (t0, t1) = clip(from[0], to[0] - from[0], w).and_then(|(a, b)| {
        let (c, d) = clip(from[2], to[2] - from[2], h)?;
        let (lo, hi) = (if a > c { a } else { c }, if b < d { b } else { d });
        (lo <= hi).then_some((lo, hi))
    })?;
    let on_bed = if ground {
        bed_toi(v, cell_size, from, to, t0, t1)
    } else {
        None
    };
    let in_water = if water {
        water_toi(v, cell_size, from, to, t0, t1)
    } else {
        None
    };
    let (toi, water) = match (on_bed, in_water) {
        (Some(b), Some(w)) if w < b => (w, true),
        (Some(b), _) => (b, false),
        (None, Some(w)) => (w, true),
        (None, None) => return None,
    };
    let point = [
        from[0] + (to[0] - from[0]) * toi,
        from[1] + (to[1] - from[1]) * toi,
        from[2] + (to[2] - from[2]) * toi,
    ];
    Some(Hit { toi, point, water })
}

/// The parameters of `p + t d` in `0..=extent`, within `0..=1`.
fn clip(p: f32, d: f32, extent: f32) -> Option<(f32, f32)> {
    if d == 0.0 {
        return (p >= 0.0 && p <= extent).then_some((0.0, 1.0));
    }
    let (a, b) = ((0.0 - p) / d, (extent - p) / d);
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    let (lo, hi) = (if lo > 0.0 { lo } else { 0.0 }, if hi < 1.0 { hi } else { 1.0 });
    (lo <= hi).then_some((lo, hi))
}

/// Where the segment crosses the water's surface, into the water or out of
/// it (its level, over water deeper than the bed), within `t0..=t1`.
fn water_toi(v: &GroundVersion, cell_size: f32, from: [f32; 3], to: [f32; 3], t0: f32, t1: f32) -> Option<f32> {
    if v.water_level == NO_WATER {
        return None;
    }
    let level = v.water_level as f32 * 0.1;
    let (z0, z1) = (from[1], to[1]);
    let (down, up) = (z0 > level && z1 <= level, z0 < level && z1 >= level);
    if !(down || up) {
        return None;
    }
    let t = (z0 - level) / (z0 - z1);
    if t < t0 || t > t1 {
        return None;
    }
    let (x, y) = (from[0] + (to[0] - from[0]) * t, from[2] + (to[2] - from[2]) * t);
    (sample::height(v, cell_size, x, y) < level).then_some(t)
}

/// The next grid line the projection crosses after `after` along one axis:
/// its parameter, or infinity.
fn next_line(p: f32, d: f32, cell_size: f32, after: f32) -> f32 {
    if d == 0.0 {
        return f32::INFINITY;
    }
    let at = p + d * after;
    let k = ae_math::floor(at / cell_size);
    // The candidate lines around the point, in the direction of travel;
    // the first strictly after `after` (rounding may put one at it).
    let ks = if d > 0.0 {
        [k, k + 1.0, k + 2.0]
    } else {
        [k + 1.0, k, k - 1.0]
    };
    for k in ks {
        let t = (k * cell_size - p) / d;
        if t > after {
            return t;
        }
    }
    f32::INFINITY
}

/// The first parameter in `t0..=t1` at which the segment is at or under
/// the bed, cell by cell.
fn bed_toi(v: &GroundVersion, cell_size: f32, from: [f32; 3], to: [f32; 3], t0: f32, t1: f32) -> Option<f32> {
    let d = [to[0] - from[0], to[1] - from[1], to[2] - from[2]];
    let mut ta = t0;
    loop {
        let tx = next_line(from[0], d[0], cell_size, ta);
        let ty = next_line(from[2], d[2], cell_size, ta);
        let mut tb = if tx < ty { tx } else { ty };
        if tb > t1 {
            tb = t1;
        }
        if let Some(t) = in_cell(v, cell_size, from, d, ta, tb) {
            return Some(t);
        }
        if tb >= t1 {
            return None;
        }
        ta = tb;
    }
}

/// The first parameter in `ta..=tb` (a piece of the segment over one cell)
/// at which the segment is at or under the bed there.
fn in_cell(v: &GroundVersion, cell_size: f32, from: [f32; 3], d: [f32; 3], ta: f32, tb: f32) -> Option<f32> {
    // The cell under the piece's middle (the last on the map's far edges,
    // as `sample::height` takes it).
    let tm = ta + (tb - ta) * 0.5;
    let cell = |p: f32, d: f32, cells: i32| {
        let g = ((p + d * tm) / cell_size).clamp(0.0, cells as f32);
        (g as i32).min(cells - 1)
    };
    let (ix, iy) = (cell(from[0], d[0], v.cells_x), cell(from[2], d[2], v.cells_y));
    let c = |i: i32, j: i32| sample::corner(v, ix + i, iy + j);
    let (h00, h10, h01, h11) = (c(0, 0), c(1, 0), c(0, 1), c(1, 1));
    // Height over the cell: A + B u + C v + D u v, (u, v) in 0..=1.
    let (b, cc, dd) = (h10 - h00, h01 - h00, h11 - h10 - h01 + h00);
    // The piece from `ta`: u = ua + s du, v = va + s dv, z = za + s dz.
    let ua = (from[0] + d[0] * ta) / cell_size - ix as f32;
    let va = (from[2] + d[2] * ta) / cell_size - iy as f32;
    let (du, dv) = (d[0] / cell_size, d[2] / cell_size);
    let za = from[1] + d[1] * ta;
    // f(s) = z - height = f0 + f1 s + f2 s².
    let f0 = za - (h00 + b * ua + cc * va + dd * (ua * va));
    if f0 <= 0.0 {
        return Some(ta);
    }
    let f1 = d[1] - (b * du + cc * dv + dd * (ua * dv + va * du));
    let f2 = 0.0 - dd * (du * dv);
    let len = tb - ta;
    let root = if f2 == 0.0 {
        (f1 < 0.0).then(|| f0 / (0.0 - f1))
    } else {
        let disc = f1 * f1 - 4.0 * f2 * f0;
        if disc >= 0.0 {
            // q = -(f1 + sign(f1) √disc) / 2 is not 0 (f0 > 0, f2 ≠ 0);
            // the roots are q / f2 and f0 / q. The least in 0..=len.
            let s = ae_math::sqrt(disc);
            let q = if f1 > 0.0 { (f1 + s) * -0.5 } else { (f1 - s) * -0.5 };
            let (r1, r2) = (q / f2, f0 / q);
            let (lo, hi) = if r1 < r2 { (r1, r2) } else { (r2, r1) };
            [lo, hi].into_iter().find(|&r| r >= 0.0 && r <= len)
        } else {
            None
        }
    };
    if let Some(s) = root.filter(|&s| s <= len) {
        let t = ta + s;
        return Some(if t < tb { t } else { tb });
    }
    // Rounding may leave the end at or under the bed with no root found:
    // the next cell starts there, so take it here.
    let fe = f0 + f1 * len + f2 * (len * len);
    (fe <= 0.0).then_some(tb)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crater::Crater;
    use crate::version::GroundStore;
    use std::sync::Arc;

    const CELL: f32 = 8.0;

    struct Rng(u64);
    impl Rng {
        fn f(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 40) as f32 / (1u64 << 24) as f32
        }
        fn range(&mut self, lo: f32, hi: f32) -> f32 {
            lo + (hi - lo) * self.f()
        }
    }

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

    /// Rough ground: hills of a few metres a cell and a ridge.
    fn rough(seed: u64, water_level: i16) -> GroundVersion {
        let mut rng = Rng(seed);
        let noise: Vec<i16> = (0..24 * 20).map(|_| rng.range(0.0, 300.0) as i16).collect();
        map(24, 20, water_level, |x, y| {
            let ridge = if x == 11 || x == 12 { 900 } else { 0 };
            (200 + 20 * y + ridge) as i16 + noise[(y * 24 + x) as usize]
        })
    }

    /// The same ground with craters dug into it.
    fn cratered(seed: u64) -> GroundVersion {
        let start = Arc::new(rough(seed, NO_WATER));
        let mut store = GroundStore::new(Arc::clone(&start));
        let craters: Vec<Crater> = [(5.5, 5.5, 3.0, 60.0), (16.2, 12.7, 4.0, 90.0), (11.5, 3.0, 2.5, 40.0)]
            .into_iter()
            .map(|(cx, cy, radius, depth)| Crater {
                cx,
                cy,
                radius,
                depth,
                rim: 15.0,
                ejecta: 2.0,
                retention: 0.6,
                exact: false,
                max_step: 400,
                window: Crater::window_of(cx, cy, radius, 2.0, 24, 20).unwrap(),
            })
            .collect();
        let commit = store.commit(&[], &craters);
        assert!(commit.version.seq > start.seq, "the craters changed the ground");
        (*commit.version).clone()
    }

    /// Height above the bed at `t` along the segment, on the map (give or
    /// take `slack` world units), else `None`.
    fn above(v: &GroundVersion, from: [f32; 3], to: [f32; 3], t: f32, slack: f32) -> Option<f32> {
        let p = [
            from[0] + (to[0] - from[0]) * t,
            from[1] + (to[1] - from[1]) * t,
            from[2] + (to[2] - from[2]) * t,
        ];
        let (w, h) = (v.cells_x as f32 * CELL, v.cells_y as f32 * CELL);
        (p[0] >= -slack && p[0] <= w + slack && p[2] >= -slack && p[2] <= h + slack)
            .then(|| p[1] - sample::height(v, CELL, p[0], p[2]))
    }

    /// The march against dense sampling of the same blend: a hit is at or
    /// under the bed, and no sample before it is clearly under; no hit, no
    /// sample clearly under.
    fn check(v: &GroundVersion, from: [f32; 3], to: [f32; 3]) -> Option<Hit> {
        const SAMPLES: usize = 20_000;
        const TOL: f32 = 5e-3;
        let hit = march(v, CELL, from, to, true, false);
        if let Some(h) = hit {
            assert!(!h.water && (0.0..=1.0).contains(&h.toi), "{h:?}");
            let gap = above(v, from, to, h.toi, 1e-3).expect("a hit on the map");
            assert!(gap <= TOL, "hit {h:?} is {gap} above the bed ({from:?} -> {to:?})");
        }
        let limit = hit.map_or(2.0, |h| h.toi - 1e-4);
        for k in 0..=SAMPLES {
            let t = k as f32 / SAMPLES as f32;
            if t >= limit {
                break;
            }
            if let Some(gap) = above(v, from, to, t, 0.0) {
                assert!(
                    gap > -TOL,
                    "sample {t} is {gap} under the bed before the hit {hit:?} ({from:?} -> {to:?})"
                );
            }
        }
        hit
    }

    fn segments(v: &GroundVersion, seed: u64, n: usize, mut each: impl FnMut([f32; 3], [f32; 3])) {
        let mut rng = Rng(seed);
        let (w, h) = (v.cells_x as f32 * CELL, v.cells_y as f32 * CELL);
        for i in 0..n {
            let point = |rng: &mut Rng| {
                [
                    rng.range(-30.0, w + 30.0),
                    rng.range(0.0, 160.0),
                    rng.range(-30.0, h + 30.0),
                ]
            };
            let mut from = point(&mut rng);
            let mut to = point(&mut rng);
            match i % 8 {
                // Straight down, and a point.
                0 => to = [from[0], rng.range(0.0, 40.0), from[2]],
                1 => to = from,
                // Nearly level, long: grazes the hills.
                2 => to[1] = from[1] + rng.range(-3.0, 3.0),
                // Along a grid line.
                3 => {
                    let x = (rng.range(0.0, 24.0) as i32) as f32 * CELL;
                    (from[0], to[0]) = (x, x);
                }
                _ => {}
            }
            each(from, to);
        }
    }

    #[test]
    fn a_level_ground_is_hit_where_the_segment_reaches_it() {
        let v = map(16, 16, NO_WATER, |_, _| 250);
        let h = march(&v, CELL, [20.0, 35.0, 30.0], [60.0, 15.0, 90.0], true, false).unwrap();
        assert!((h.toi - 0.5).abs() < 1e-6 && (h.point[1] - 25.0).abs() < 1e-4, "{h:?}");
        // Starts under it: at 0. Stays over it: no hit. A point under it.
        assert_eq!(
            march(&v, CELL, [20.0, 10.0, 30.0], [60.0, 50.0, 90.0], true, false)
                .unwrap()
                .toi,
            0.0
        );
        assert!(march(&v, CELL, [20.0, 30.0, 30.0], [60.0, 26.0, 90.0], true, false).is_none());
        assert_eq!(
            march(&v, CELL, [20.0, 3.0, 30.0], [20.0, 3.0, 30.0], true, false)
                .unwrap()
                .toi,
            0.0
        );
        // Off the map nothing is hit; a segment from off the map under the
        // ground's height hits at the map's edge.
        assert!(march(&v, CELL, [-50.0, 0.0, 30.0], [-10.0, 0.0, 90.0], true, false).is_none());
        let edge = march(&v, CELL, [-40.0, 0.0, 30.0], [40.0, 0.0, 30.0], true, false).unwrap();
        assert!((edge.toi - 0.5).abs() < 1e-6 && edge.point[0].abs() < 1e-4, "{edge:?}");
        // Neither asked for: nothing.
        assert!(march(&v, CELL, [20.0, 35.0, 30.0], [60.0, 15.0, 90.0], false, false).is_none());
    }

    /// A level segment along a cell's diagonal that passes over the cell's
    /// corners and under the blend's crest between them (a saddle: both
    /// ends and both borders over the ground) is found: the march solves
    /// within the cell.
    #[test]
    fn a_dip_inside_a_cell_is_found() {
        let v = rough(7, NO_WATER);
        let mut found = 0;
        for iy in 0..v.cells_y {
            for ix in 0..v.cells_x {
                let at = |u: f32, w: f32| sample::height(&v, CELL, (ix as f32 + u) * CELL, (iy as f32 + w) * CELL);
                let (a, mid, b) = (at(0.02, 0.02), at(0.5, 0.5), at(0.98, 0.98));
                if mid < a.max(b) + 0.5 {
                    continue;
                }
                let z = (a.max(b) + mid) * 0.5;
                let from = [(ix as f32 + 0.02) * CELL, z, (iy as f32 + 0.02) * CELL];
                let to = [(ix as f32 + 0.98) * CELL, z, (iy as f32 + 0.98) * CELL];
                let hit = check(&v, from, to).expect("the crest is hit");
                assert!(hit.toi > 0.0 && hit.toi < 1.0, "{hit:?}");
                found += 1;
            }
        }
        assert!(found > 5, "{found} cells with a crest across their diagonal");
    }

    #[test]
    fn the_march_matches_sampling_on_rough_ground() {
        let v = rough(7, NO_WATER);
        let (mut hits, mut misses) = (0, 0);
        segments(&v, 11, 600, |from, to| match check(&v, from, to) {
            Some(_) => hits += 1,
            None => misses += 1,
        });
        assert!(hits > 100 && misses > 100, "{hits} hits, {misses} misses");
    }

    #[test]
    fn the_march_matches_sampling_on_cratered_ground() {
        let v = cratered(3);
        let mut hits = 0;
        segments(&v, 5, 600, |from, to| hits += check(&v, from, to).is_some() as u32);
        assert!(hits > 100, "{hits} hits");
        // Straight down into each crater's bowl: on its floor.
        for (cx, cy) in [(5.5, 5.5), (16.2, 12.7)] {
            let (x, y) = (cx * CELL, cy * CELL);
            let h = check(&v, [x, 300.0, y], [x, -10.0, y]).unwrap();
            assert!((h.point[1] - sample::height(&v, CELL, x, y)).abs() < 1e-3, "{h:?}");
        }
    }

    /// The water is hit where the segment crosses its surface, from above
    /// or from below, over water; over dry ground above the level, the bed;
    /// a segment that stays in the water only reaches the bed.
    #[test]
    fn the_water_is_hit_where_its_surface_is_crossed() {
        // A bank: the bed rises 40 dm a cell along x through the level (100).
        let v = map(16, 4, 100, |x, _| (40 * x) as i16);
        let (z0, z1) = (30.0, -10.0);
        // Over deep water (x 4..12): the surface at toi 0.5.
        let h = march(&v, CELL, [4.0, z0, 16.0], [12.0, z1, 16.0], true, true).unwrap();
        assert!(
            h.water && (h.toi - 0.5).abs() < 1e-6 && (h.point[1] - 10.0).abs() < 1e-4,
            "{h:?}"
        );
        // The water alone, the same; the bed alone, further down.
        assert_eq!(march(&v, CELL, [4.0, z0, 16.0], [12.0, z1, 16.0], false, true), Some(h));
        let bed = march(&v, CELL, [4.0, z0, 16.0], [12.0, z1, 16.0], true, false).unwrap();
        assert!(!bed.water && bed.toi > h.toi, "{bed:?}");
        // Over the dry bank (the bed above the level there): the bed, even
        // with the water asked for, and no water alone.
        let dry = march(&v, CELL, [100.0, 60.0, 16.0], [100.0, 0.0, 16.0], true, true).unwrap();
        assert!(!dry.water, "{dry:?}");
        assert!(march(&v, CELL, [100.0, 60.0, 16.0], [100.0, 0.0, 16.0], false, true).is_none());
        // From under the surface: no water, the bed.
        let under = march(&v, CELL, [4.0, 5.0, 16.0], [4.0, -10.0, 16.0], true, true).unwrap();
        assert!(!under.water, "{under:?}");
        // Out of the water: the surface, at the same place as the way in;
        // not asked for, it is passed.
        let out = march(&v, CELL, [12.0, z1, 16.0], [4.0, z0, 16.0], false, true).unwrap();
        assert!(
            out.water && (out.toi - 0.5).abs() < 1e-6 && (out.point[1] - 10.0).abs() < 1e-4,
            "{out:?}"
        );
        assert!(march(&v, CELL, [4.0, 5.0, 16.0], [4.0, 30.0, 16.0], true, false).is_none());
        // Under the surface all the way: nothing.
        assert!(march(&v, CELL, [4.0, 5.0, 16.0], [8.0, 6.0, 16.0], true, true).is_none());
        // A dry map has no water.
        let dry_map = map(16, 4, NO_WATER, |x, _| (40 * x) as i16);
        assert!(march(&dry_map, CELL, [4.0, z0, 16.0], [12.0, z1, 16.0], false, true).is_none());
    }
}
