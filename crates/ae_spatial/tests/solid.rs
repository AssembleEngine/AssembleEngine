//! Solids: the exact segment tests against dense sampling of each shape
//! (rotated and tilted, from outside, inside, tangent, degenerate) and
//! against Parry (ball, cuboid, cylinder); the grid's segment query against
//! a brute-force scan over random scenes, at any batch split and thread
//! count, unfiltered and filtered per query (as `spatial:rays` filters by
//! allyteam).

use ae_spatial::solid::{Segment3, Shape, Solid, Solids, rotate, unit_quat};
use ae_spatial::{Bounds, Hits};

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
    fn point(&mut self, c: [f32; 3], r: f32) -> [f32; 3] {
        [
            c[0] + self.range(-r, r),
            c[1] + self.range(-r, r),
            c[2] + self.range(-r, r),
        ]
    }
}

/// The rotation matrix of a unit quaternion, in f64 (rows).
fn matrix(q: [f32; 4]) -> [[f64; 3]; 3] {
    let [x, y, z, w] = q.map(|c| c as f64);
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - z * w),
            2.0 * (x * z + y * w),
        ],
        [
            2.0 * (x * y + z * w),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - x * w),
        ],
        [
            2.0 * (x * z - y * w),
            2.0 * (y * z + x * w),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

/// A random rotation: a quarter of them none, a quarter a turn about up,
/// the rest any (tilted).
fn rotation(rng: &mut Rng, k: usize) -> [f32; 4] {
    match k % 4 {
        0 => [0.0, 0.0, 0.0, 1.0],
        1 => {
            let a = rng.range(-3.2, 3.2) * 0.5;
            [0.0, ae_math::sin(a), 0.0, ae_math::cos(a)]
        }
        _ => unit_quat([
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
        ]),
    }
}

fn shape(rng: &mut Rng, kind: usize) -> Shape {
    let mut d = || rng.range(0.3, 5.0);
    match kind {
        0 => Shape::Sphere(d()),
        1 => Shape::Box([d(), d(), d()]),
        2 => Shape::Cylinder {
            radius: d(),
            half_height: d(),
        },
        _ => Shape::Ellipsoid([d(), d(), d()]),
    }
}

/// How far `p` (world) is outside the solid, roughly: negative inside, in
/// f64 with its own rotation (the matrix).
fn outside(s: &Solid, p: [f64; 3]) -> f64 {
    let m = matrix(s.rot);
    let r = [0, 1, 2].map(|k| p[k] - s.ground[k] as f64);
    // The transpose turns back.
    let l = [0, 1, 2].map(|k| m[0][k] * r[0] + m[1][k] * r[1] + m[2][k] * r[2] - s.centre[k] as f64);
    let len = |v: [f64; 3]| ae_math::f64::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    match s.shape {
        Shape::Sphere(r) => len(l) - r as f64,
        Shape::Box(h) => (0..3).map(|k| l[k].abs() - h[k] as f64).fold(f64::MIN, f64::max),
        Shape::Cylinder { radius, half_height } => {
            (ae_math::f64::sqrt(l[0] * l[0] + l[2] * l[2]) - radius as f64).max(l[1].abs() - half_height as f64)
        }
        Shape::Ellipsoid(h) => {
            let m = h[0].min(h[1]).min(h[2]) as f64;
            (len([0, 1, 2].map(|k| l[k] / h[k] as f64)) - 1.0) * m
        }
    }
}

fn at(from: [f32; 3], to: [f32; 3], t: f64) -> [f64; 3] {
    [0, 1, 2].map(|k| from[k] as f64 + (to[k] as f64 - from[k] as f64) * t)
}

/// `enter` against dense sampling: a hit is in or on the solid, and no
/// sample before it is clearly inside; no hit, no sample clearly inside.
fn check(s: &Solid, from: [f32; 3], to: [f32; 3]) -> Option<f32> {
    const SAMPLES: usize = 4000;
    const TOL: f64 = 2e-3;
    let hit = s.enter(from, to);
    if let Some(t) = hit {
        assert!((0.0..=1.0).contains(&t), "{t}");
        let gap = outside(s, at(from, to, t as f64));
        assert!(gap <= TOL, "hit at {t} is {gap} outside {s:?} ({from:?} -> {to:?})");
    }
    let limit = hit.map_or(2.0, |t| t as f64 - 1e-4);
    for k in 0..=SAMPLES {
        let t = k as f64 / SAMPLES as f64;
        if t >= limit {
            break;
        }
        let gap = outside(s, at(from, to, t));
        assert!(
            gap > -TOL,
            "sample {t} is {gap} inside {s:?} before the hit {hit:?} ({from:?} -> {to:?})"
        );
    }
    hit
}

#[test]
fn rotate_matches_the_matrix() {
    let mut rng = Rng(3);
    for k in 0..2000 {
        let q = rotation(&mut rng, k);
        let v = rng.point([0.0; 3], 50.0);
        let m = matrix(q);
        let want = [0, 1, 2].map(|i| (0..3).map(|j| m[i][j] * v[j] as f64).sum::<f64>());
        let got = rotate(q, v);
        for i in 0..3 {
            assert!(
                (got[i] as f64 - want[i]).abs() < 1e-4,
                "{q:?} {v:?}: {got:?} vs {want:?}"
            );
        }
    }
}

#[test]
fn each_shape_matches_sampling() {
    let mut rng = Rng(17);
    for kind in 0..4 {
        let (mut hits, mut inside, mut misses) = (0, 0, 0);
        for k in 0..1500 {
            let s = Solid {
                ground: rng.point([0.0; 3], 40.0),
                rot: rotation(&mut rng, k),
                centre: rng.point([0.0; 3], 2.0),
                shape: shape(&mut rng, kind),
            };
            let world_centre = {
                let c = rotate(s.rot, s.centre);
                [0, 1, 2].map(|i| s.ground[i] + c[i])
            };
            let from = match k % 10 {
                // From inside (near the centre).
                0 => rng.point(world_centre, 0.2),
                _ => rng.point(world_centre, 12.0),
            };
            let to = match k % 10 {
                // A point.
                1 => from,
                // Aimed across the centre, give or take.
                2..=5 => {
                    let across = [0, 1, 2].map(|i| 2.0 * world_centre[i] - from[i]);
                    rng.point(across, 4.0)
                }
                _ => rng.point(world_centre, 12.0),
            };
            match check(&s, from, to) {
                Some(0.0) => inside += 1,
                Some(_) => hits += 1,
                None => misses += 1,
            }
        }
        assert!(
            hits > 200 && inside > 100 && misses > 200,
            "shape {kind}: {hits} hits, {inside} inside, {misses} misses"
        );
    }
}

#[test]
fn hits_misses_tangents_and_points() {
    let ball = Solid {
        ground: [10.0, 5.0, 20.0],
        rot: [0.0, 0.0, 0.0, 1.0],
        centre: [0.0, 2.0, 0.0],
        shape: Shape::Sphere(2.0),
    };
    // Through the middle: enters 2 m before the centre.
    assert_eq!(ball.enter([0.0, 7.0, 20.0], [20.0, 7.0, 20.0]), Some(0.4));
    // A tangent touches (closed); just past it misses.
    assert_eq!(ball.enter([0.0, 9.0, 20.0], [20.0, 9.0, 20.0]), Some(0.5));
    assert_eq!(ball.enter([0.0, 9.01, 20.0], [20.0, 9.01, 20.0]), None);
    // Ending on the surface hits at 1; ending short misses.
    assert_eq!(ball.enter([0.0, 7.0, 20.0], [8.0, 7.0, 20.0]), Some(1.0));
    assert_eq!(ball.enter([0.0, 7.0, 20.0], [7.9, 7.0, 20.0]), None);
    // From inside: 0. A point inside: 0; outside: none.
    assert_eq!(ball.enter([10.5, 7.0, 20.0], [30.0, 7.0, 20.0]), Some(0.0));
    assert_eq!(ball.enter([10.5, 7.0, 20.0], [10.5, 7.0, 20.0]), Some(0.0));
    assert_eq!(ball.enter([13.0, 7.0, 20.0], [13.0, 7.0, 20.0]), None);
    // Leaving it behind: none.
    assert_eq!(ball.enter([13.0, 7.0, 20.0], [30.0, 7.0, 20.0]), None);

    // A 6 m box (along its forward) turned a quarter about up to point
    // along the world's z (the nav plane's y): 2.5 m along z from its
    // centre is in it, 2.5 m along x is not.
    let a = -std::f32::consts::FRAC_PI_4;
    let turned = Solid {
        ground: [10.0, 5.0, 20.0],
        rot: [0.0, ae_math::sin(a), 0.0, ae_math::cos(a)],
        centre: [0.0, 1.0, 0.0],
        shape: Shape::Box([3.0, 1.0, 1.0]),
    };
    let down = |x: f32, z: f32| turned.enter([x, 20.0, z], [x, 0.0, z]);
    assert!(down(10.0, 22.5).is_some());
    assert!(down(12.5, 20.0).is_none());
    // Its top is 2 m up, so a ray down hits at (20 - 7) / 20.
    assert!((down(10.0, 22.5).unwrap() - 0.65).abs() < 1e-6);

    // A cylinder 8 m tall leaning 30 degrees toward +x: 6.5 m up its axis
    // is 3.75 m over, so a level segment there across x = 13.75 hits it and
    // one across the upright axis (x = 10) does not.
    let b = -std::f32::consts::FRAC_PI_6 * 0.5;
    let lean = Solid {
        ground: [10.0, 5.0, 20.0],
        rot: [0.0, 0.0, ae_math::sin(b), ae_math::cos(b)],
        centre: [0.0, 4.0, 0.0],
        shape: Shape::Cylinder {
            radius: 0.5,
            half_height: 4.0,
        },
    };
    let across = |x: f32| lean.enter([x, 11.5, 10.0], [x, 11.5, 30.0]);
    assert!(across(13.75).is_some());
    assert!(across(10.0).is_none());
    // Straight down beside it: none.
    assert!(lean.enter([10.0, 11.5, 25.0], [10.0, -10.0, 25.0]).is_none());

    // A flat ellipsoid is nothing.
    let flat = Solid {
        ground: [0.0; 3],
        rot: [0.0, 0.0, 0.0, 1.0],
        centre: [0.0; 3],
        shape: Shape::Ellipsoid([2.0, 0.0, 2.0]),
    };
    assert_eq!(flat.enter([-5.0, 0.0, 0.0], [5.0, 0.0, 0.0]), None);
}

/// Ball, cuboid and cylinder against Parry's ray casts (`solid`: a ray
/// starting inside hits at 0). Cases whose segment only grazes the shape
/// (it passes within a few centimetres of the surface at its deepest) are
/// left out: the two may round them either way.
#[test]
fn ball_cuboid_and_cylinder_match_parry() {
    use parry3d::math::{Pose3, Vec3};
    use parry3d::query::{Ray, RayCast};
    use parry3d::shape::{Ball, Cuboid, Cylinder};
    let mut rng = Rng(29);
    let mut compared = 0;
    for kind in 0..3 {
        for k in 0..2000 {
            let s = Solid {
                ground: rng.point([0.0; 3], 40.0),
                rot: rotation(&mut rng, k),
                centre: rng.point([0.0; 3], 2.0),
                shape: shape(&mut rng, kind),
            };
            let c = rotate(s.rot, s.centre);
            let centre = [0, 1, 2].map(|i| s.ground[i] + c[i]);
            let from = rng.point(centre, 12.0);
            let to = rng.point(centre, 12.0);
            let deepest = (0..=2000)
                .map(|j| outside(&s, at(from, to, j as f64 / 2000.0)))
                .fold(f64::MAX, f64::min);
            if deepest.abs() < 0.05 {
                continue;
            }
            let pose = Pose3::from_parts(
                Vec3::from(centre),
                parry3d::math::Rot3::from_xyzw(s.rot[0], s.rot[1], s.rot[2], s.rot[3]),
            );
            let ray = Ray::new(Vec3::from(from), Vec3::from(to) - Vec3::from(from));
            let theirs = match s.shape {
                Shape::Sphere(r) => Ball::new(r).cast_ray(&pose, &ray, 1.0, true),
                Shape::Box(h) => Cuboid::new(Vec3::from(h)).cast_ray(&pose, &ray, 1.0, true),
                Shape::Cylinder { radius, half_height } => {
                    Cylinder::new(half_height, radius).cast_ray(&pose, &ray, 1.0, true)
                }
                Shape::Ellipsoid(_) => unreachable!(),
            };
            let ours = s.enter(from, to);
            let len = ae_math::sqrt((0..3).map(|i| (to[i] - from[i]) * (to[i] - from[i])).sum::<f32>());
            match (ours, theirs) {
                (None, None) => {}
                (Some(a), Some(b)) => assert!(
                    (a - b).abs() * len < 1e-2,
                    "{s:?} {from:?} -> {to:?}: {a} vs Parry's {b}"
                ),
                _ => panic!("{s:?} {from:?} -> {to:?}: {ours:?} vs Parry's {theirs:?}"),
            }
            compared += 1;
        }
    }
    assert!(compared > 4000, "{compared} compared");
}

const B: Bounds = Bounds {
    min_x: 0.0,
    min_y: 0.0,
    max_x: 1000.0,
    max_y: 600.0,
};

/// A random scene: solids of every shape (some outside the bounds, some
/// twins at one place with different ids), ids not in item order.
fn scene(n: usize, seed: u64) -> (Vec<Solid>, Vec<u64>) {
    let mut rng = Rng(seed);
    let (mut solids, mut ids) = (Vec::new(), Vec::new());
    for i in 0..n {
        let s = if i % 17 == 16 {
            solids[i - 1]
        } else {
            let (x, z) = match i % 10 {
                0 => (rng.range(-100.0, 1100.0), rng.range(-100.0, 700.0)),
                _ => (rng.range(0.0, 1000.0), rng.range(0.0, 600.0)),
            };
            Solid {
                ground: [x, rng.range(0.0, 30.0), z],
                rot: rotation(&mut rng, i),
                centre: [rng.range(-1.0, 1.0), rng.range(0.0, 3.0), rng.range(-1.0, 1.0)],
                shape: shape(&mut rng, i % 4),
            }
        };
        solids.push(s);
        ids.push((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 8);
    }
    (solids, ids)
}

fn segments(n: usize, seed: u64, ids: &[u64]) -> Vec<Segment3> {
    let mut rng = Rng(seed);
    (0..n)
        .map(|i| {
            let from = [rng.range(-50.0, 1050.0), rng.range(-5.0, 40.0), rng.range(-50.0, 650.0)];
            let to = match i % 6 {
                // Straight down.
                0 => [from[0], rng.range(-5.0, 40.0), from[2]],
                // Short.
                1 => rng.point(from, 20.0),
                _ => [rng.range(-50.0, 1050.0), rng.range(-5.0, 40.0), rng.range(-50.0, 650.0)],
            };
            Segment3 {
                from,
                to,
                skip: (i % 3 == 0).then(|| ids[i % ids.len()]),
            }
        })
        .collect()
}

/// Every solid's entry, sorted by (toi, id, item), the skipped one left
/// out.
fn brute(solids: &[Solid], ids: &[u64], q: &Segment3) -> Vec<(f32, u32)> {
    brute_where(solids, ids, q, |_| true)
}

/// [`brute`] over the solids `keep` takes (by item).
fn brute_where(solids: &[Solid], ids: &[u64], q: &Segment3, keep: impl Fn(u32) -> bool) -> Vec<(f32, u32)> {
    let mut hits: Vec<(f32, u64, u32)> = solids
        .iter()
        .enumerate()
        .filter(|(i, _)| q.skip != Some(ids[*i]) && keep(*i as u32))
        .filter_map(|(i, s)| Some((s.enter(q.from, q.to)?, ids[i], i as u32)))
        .collect();
    hits.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    hits.into_iter().map(|(t, _, i)| (t, i)).collect()
}

#[test]
fn the_grid_query_matches_brute_force() {
    for (seed, cell) in [(1, 25.0), (2, 64.0), (3, 7.0)] {
        let (solids, ids) = scene(700, seed);
        let mut grid = Solids::new(B, cell);
        grid.rebuild(&solids, &ids);
        let queries = segments(500, seed + 100, &ids);
        let (mut hit, mut many, mut ties) = (0, 0, 0);
        let mut got = Vec::new();
        for q in &queries {
            let want = brute(&solids, &ids, q);
            grid.segment_one(q, false, &mut got);
            assert_eq!(got, want, "{q:?}");
            grid.segment_one(q, true, &mut got);
            assert_eq!(got, want.iter().copied().take(1).collect::<Vec<_>>(), "first of {q:?}");
            hit += !want.is_empty() as u32;
            many += (want.len() > 1) as u32;
            ties += want.windows(2).any(|w| w[0].0 == w[1].0) as u32;
        }
        assert!(
            hit > 100 && many > 20 && ties > 0,
            "{hit} hit, {many} several, {ties} with ties"
        );
        // Filtered per query, as `spatial:rays` filters by allyteam: each
        // solid one of three tags, each query a set of them. The queries,
        // and long ones across the scene low over its solids, whose first
        // kept hit is often behind solids passed over.
        let mut rng = Rng(seed + 200);
        let across: Vec<Segment3> = (0..400)
            .map(|i| Segment3 {
                from: [rng.range(-50.0, 50.0), rng.range(0.0, 20.0), rng.range(0.0, 600.0)],
                to: [rng.range(950.0, 1050.0), rng.range(0.0, 20.0), rng.range(0.0, 600.0)],
                skip: (i % 4 == 0).then(|| ids[i % ids.len()]),
            })
            .collect();
        let (mut passed, mut kept) = (0, 0);
        for (k, q) in queries.iter().chain(&across).enumerate() {
            let keep = |i: u32| keeps(k, tag(i));
            let all = brute(&solids, &ids, q);
            let want = brute_where(&solids, &ids, q, keep);
            grid.segment_one_where(q, false, keep, &mut got);
            assert_eq!(got, want, "filtered {k}: {q:?}");
            grid.segment_one_where(q, true, keep, &mut got);
            assert_eq!(
                got,
                want.iter().copied().take(1).collect::<Vec<_>>(),
                "first filtered {k}: {q:?}"
            );
            passed += (all.first().is_some_and(|h| !keep(h.1)) && !want.is_empty()) as u32;
            kept += !want.is_empty() as u32;
        }
        assert!(
            passed > 20 && kept > 50,
            "{passed} first hits behind a filtered one, {kept} hit"
        );
    }
}

/// A solid's tag in the filtered tests (as an allyteam would be).
fn tag(item: u32) -> u32 {
    (item.wrapping_mul(2_654_435_761) >> 7) % 3
}

/// The tags query `k` keeps: all, none, or one or two of the three.
fn keeps(k: usize, tag: u32) -> bool {
    match k % 5 {
        0 => true,
        1 => false,
        2 => tag == 0,
        3 => tag != 1,
        _ => tag == 2,
    }
}

/// Solids that moved meanwhile: the grid's answer is that of every solid
/// met in its own frame.
#[test]
fn moving_solids_match_brute_force() {
    const MOST: f32 = 4.0;
    let (solids, ids) = scene(700, 5);
    let mut grid = Solids::new(B, 64.0);
    grid.rebuild(&solids, &ids);
    let mut rng = Rng(77);
    let moved: Vec<[f32; 3]> = solids.iter().map(|_| rng.point([0.0; 3], MOST)).collect();
    let most = MOST * std::f32::consts::SQRT_2;
    let (mut hit, mut differ) = (0, 0);
    let mut got = Vec::new();
    // Short steps, as shots take, ending near a solid; and long ones.
    let mut queries = segments(500, 600, &ids);
    for k in 0..2000 {
        let to = rng.point(solids[k % solids.len()].ground, 6.0);
        let from = rng.point(to, 8.0);
        queries.push(Segment3 { from, to, skip: None });
    }
    for (k, q) in queries.iter().enumerate() {
        // Some as they are, some grown, as a fuse makes them.
        let grown = [0.0, 0.5, 7.0][k % 3];
        let mut want: Vec<(f32, u32)> = (0..solids.len())
            .filter(|&i| q.skip != Some(ids[i]))
            .filter_map(|i| {
                let from = [0, 1, 2].map(|k| q.from[k] + moved[i][k]);
                Some((solids[i].grown(grown).enter(from, q.to)?, i as u32))
            })
            .collect();
        want.sort_by(|a, b| a.0.total_cmp(&b.0).then(ids[a.1 as usize].cmp(&ids[b.1 as usize])));
        grid.segment_moving_where(q, |i| moved[i as usize], most, grown, false, |_| true, &mut got);
        assert_eq!(got, want, "{q:?}");
        grid.segment_moving_where(q, |i| moved[i as usize], most, grown, true, |_| true, &mut got);
        assert_eq!(got.first(), want.first(), "first of {q:?}");
        hit += !want.is_empty() as u32;
        grid.segment_one(q, true, &mut got);
        differ += (got.first().map(|h| h.1) != want.first().map(|h| h.1)) as u32;
        // Solids that stand still: the plain query.
        let still = got.clone();
        grid.segment_moving_where(q, |_| [0.0; 3], 0.0, 0.0, true, |_| true, &mut got);
        assert_eq!(got, still);
    }
    assert!(hit > 300 && differ > 50, "{hit} hit, {differ} unlike standing solids");
}

#[test]
fn batches_match_one_by_one_at_any_split_and_thread_count() {
    let (solids, ids) = scene(900, 9);
    let mut grid = Solids::new(B, 32.0);
    grid.rebuild(&solids, &ids);
    let queries = segments(700, 10, &ids);
    for (first, filtered) in [(false, false), (true, false), (false, true), (true, true)] {
        let keep = |q: usize, i: u32| !filtered || keeps(q, tag(i));
        let mut one = Vec::new();
        let mut want = Hits::default();
        want.offsets.push(0);
        for (k, q) in queries.iter().enumerate() {
            grid.segment_one_where(q, first, |i| keep(k, i), &mut one);
            for &(t, i) in &one {
                want.items.push(i);
                want.values.push(t);
            }
            want.offsets.push(want.items.len() as u32);
        }
        for threads in [1, 8] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            let mut got = Hits::default();
            pool.install(|| grid.segments_where(&queries, first, keep, &mut got));
            assert_eq!(got, want, "{threads} threads, first {first}, filtered {filtered}");
            if !filtered {
                pool.install(|| grid.segments(&queries, first, &mut got));
                assert_eq!(got, want, "{threads} threads, first {first}");
            }
            // Split in two batches: the same hits, query by query.
            let (a, b) = queries.split_at(301);
            let (mut ha, mut hb) = (Hits::default(), Hits::default());
            pool.install(|| {
                grid.segments_where(a, first, keep, &mut ha);
                grid.segments_where(b, first, |q, i| keep(q + 301, i), &mut hb);
            });
            for q in 0..queries.len() {
                let (h, k) = if q < 301 { (&ha, q) } else { (&hb, q - 301) };
                assert_eq!(h.of(k), want.of(q));
                assert_eq!(h.values_of(k), want.values_of(q));
            }
        }
    }
}

// ---- Long rays ---------------------------------------------------------

/// The distances of the long-ray tests, metres (maps reach about 20 km).
const RANGES: [f64; 5] = [300.0, 1_000.0, 3_000.0, 10_000.0, 20_000.0];

/// The hit/miss band of [`long_rays_match_an_f64_solve`], per metre of the
/// distance from the segment's start to the shape: `enter` must hit when
/// the shape shrunk by this much is hit, and miss when the shape grown by
/// it is missed.
const BAND_PER_M: f64 = 1e-6;

type V64 = [f64; 3];

fn add64(a: V64, b: V64) -> V64 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn sub64(a: V64, b: V64) -> V64 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn scale64(a: V64, k: f64) -> V64 {
    [a[0] * k, a[1] * k, a[2] * k]
}
fn dot64(a: V64, b: V64) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross64(a: V64, b: V64) -> V64 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn unit64(a: V64) -> V64 {
    scale64(a, 1.0 / ae_math::f64::sqrt(dot64(a, a)))
}

/// Where the line `o + t d` is within `r` of the origin, by closest
/// approach (f64).
fn ball_span64(o: V64, d: V64, r: f64) -> Option<(f64, f64)> {
    let a = dot64(d, d);
    if a == 0.0 {
        return (dot64(o, o) <= r * r).then_some((f64::NEG_INFINITY, f64::INFINITY));
    }
    let tc = -dot64(o, d) / a;
    let m = add64(o, scale64(d, tc));
    let h2 = r * r - dot64(m, m);
    if r <= 0.0 || h2 < 0.0 {
        return None;
    }
    let h = ae_math::f64::sqrt(h2 / a);
    Some((tc - h, tc + h))
}

fn slab64(o: f64, d: f64, half: f64) -> Option<(f64, f64)> {
    if half < 0.0 {
        return None;
    }
    if d == 0.0 {
        return (o.abs() <= half).then_some((f64::NEG_INFINITY, f64::INFINITY));
    }
    let (a, b) = ((-half - o) / d, (half - o) / d);
    Some((a.min(b), a.max(b)))
}

fn meet(a: Option<(f64, f64)>, b: Option<(f64, f64)>) -> Option<(f64, f64)> {
    let (a, b) = (a?, b?);
    let (lo, hi) = (a.0.max(b.0), a.1.min(b.1));
    (lo <= hi).then_some((lo, hi))
}

/// The shape grown by `grow` (shrunk when negative) against the line
/// `o + t d` in its frame, in f64.
fn span64(shape: Shape, o: V64, d: V64, grow: f64) -> Option<(f64, f64)> {
    match shape {
        Shape::Sphere(r) => ball_span64(o, d, r as f64 + grow),
        Shape::Ellipsoid(h) => {
            let h = h.map(|v| v as f64 + grow);
            if h.iter().any(|&v| v <= 0.0) {
                return None;
            }
            ball_span64([0, 1, 2].map(|k| o[k] / h[k]), [0, 1, 2].map(|k| d[k] / h[k]), 1.0)
        }
        Shape::Box(h) => (0..3).try_fold((f64::NEG_INFINITY, f64::INFINITY), |s, k| {
            meet(Some(s), slab64(o[k], d[k], h[k] as f64 + grow))
        }),
        Shape::Cylinder { radius, half_height } => meet(
            ball_span64([o[0], 0.0, o[2]], [d[0], 0.0, d[2]], radius as f64 + grow),
            slab64(o[1], d[1], half_height as f64 + grow),
        ),
    }
}

/// `s.enter(from, to)` in f64 on the same f32 inputs, with the shape grown
/// by `grow`.
fn enter64(s: &Solid, from: [f32; 3], to: [f32; 3], grow: f64) -> Option<f64> {
    let m = matrix(s.rot);
    let back = |v: V64| [0, 1, 2].map(|k| m[0][k] * v[0] + m[1][k] * v[1] + m[2][k] * v[2]);
    let f = from.map(|c| c as f64);
    let o = sub64(back(sub64(f, s.ground.map(|c| c as f64))), s.centre.map(|c| c as f64));
    let d = back(sub64(to.map(|c| c as f64), f));
    let (enter, exit) = span64(s.shape, o, d, grow)?;
    (exit >= 0.0 && enter <= 1.0).then_some(enter.max(0.0))
}

/// The shape's centre in the world (f64).
fn world_centre(s: &Solid) -> V64 {
    let m = matrix(s.rot);
    let c = s.centre.map(|v| v as f64);
    let r = [0, 1, 2].map(|i| m[i][0] * c[0] + m[i][1] * c[1] + m[i][2] * c[2]);
    add64(s.ground.map(|v| v as f64), r)
}

/// How far from `centre` (along `e`, square to `u`) the line along `u`
/// leaves the solid: the line through `centre + p e` meets the solid for
/// `p` below it (bisection in f64).
fn rim(s: &Solid, centre: V64, u: V64, e: V64) -> f64 {
    let meets = |p: f64| {
        let o = add64(centre, scale64(e, p));
        let (from, to) = (sub64(o, scale64(u, 100.0)), add64(o, scale64(u, 100.0)));
        let m = matrix(s.rot);
        let back = |v: V64| [0, 1, 2].map(|k| m[0][k] * v[0] + m[1][k] * v[1] + m[2][k] * v[2]);
        let lo = sub64(
            back(sub64(from, s.ground.map(|c| c as f64))),
            s.centre.map(|c| c as f64),
        );
        span64(s.shape, lo, back(sub64(to, from)), 0.0).is_some()
    };
    let (mut lo, mut hi) = (0.0, 1.0);
    while meets(hi) {
        hi *= 2.0;
    }
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if meets(mid) { lo = mid } else { hi = mid }
    }
    lo
}

/// A random unit direction, mostly near level, some steep.
fn direction(rng: &mut Rng, k: usize) -> V64 {
    let yaw = rng.range(0.0, std::f32::consts::TAU) as f64;
    let slope = if k.is_multiple_of(5) {
        rng.range(-4.0, 4.0)
    } else {
        rng.range(-0.3, 0.3)
    } as f64;
    unit64([ae_math::f64::cos(yaw), slope, ae_math::f64::sin(yaw)])
}

/// Some unit vector square to `u`.
fn square_to(rng: &mut Rng, u: V64) -> V64 {
    let r = [
        rng.range(-1.0, 1.0) as f64,
        rng.range(-1.0, 1.0) as f64,
        rng.range(-1.0, 1.0) as f64,
    ];
    unit64(cross64(u, add64(r, [0.0, 0.1, 0.0])))
}

fn f32s(v: V64) -> [f32; 3] {
    v.map(|c| c as f32)
}

/// The curved shapes of the long-ray tests, `k`-th: spheres (some centred
/// on the ground point, so they touch their bound), the FIT cylinder
/// (Skirmish's fallback: radius r, centre `[0, r, 0]`), cylinders and
/// ellipsoids (some flat), turned and tilted, on a 20 km map.
fn long_solid(rng: &mut Rng, k: usize) -> Solid {
    let ground = [
        rng.range(0.0, 20_480.0),
        rng.range(0.0, 300.0),
        rng.range(0.0, 20_480.0),
    ];
    let r = rng.range(0.5, 5.0);
    let (centre, shape) = match k % 6 {
        0 => ([0.0; 3], Shape::Sphere(r)),
        1 => ([0.0, r, 0.0], Shape::Sphere(r)),
        2 => (
            [0.0, r, 0.0],
            Shape::Cylinder {
                radius: r,
                half_height: r,
            },
        ),
        3 => (
            rng.point([0.0; 3], 2.0),
            Shape::Cylinder {
                radius: r,
                half_height: rng.range(0.3, 5.0),
            },
        ),
        4 => (
            [0.0; 3],
            Shape::Ellipsoid([r, rng.range(0.3, 5.0), rng.range(0.3, 5.0)]),
        ),
        _ => (rng.point([0.0; 3], 2.0), Shape::Ellipsoid([r, rng.range(0.05, 0.3), r])),
    };
    Solid {
        ground,
        rot: rotation(rng, k / 6),
        centre,
        shape,
    }
}

/// A segment from `range` metres before the solid's centre to some way
/// past it, along `u`, `p` off its centre along `e` (f64, then rounded
/// to f32).
fn long_segment(rng: &mut Rng, c: V64, u: V64, e: V64, p: f64, range: f64) -> ([f32; 3], [f32; 3]) {
    let mid = add64(c, scale64(e, p));
    let past = match rng.f() {
        x if x < 0.2 => 0.0,
        x => x as f64 * range * 0.3 + 10.0,
    };
    (f32s(sub64(mid, scale64(u, range))), f32s(add64(mid, scale64(u, past))))
}

/// `Solid::enter` against an f64 solve on the same f32 inputs, from 300 m
/// to 20 km, for rays aimed within a few millimetres of each curved
/// shape's rim (and some through it). Outside a band of
/// [`BAND_PER_M`] × the range, hit or miss agree; a hit's toi lies between
/// the grown and the shrunk shapes' entries (give or take the band). Prints
/// the widest band each case needed.
#[test]
fn long_rays_match_an_f64_solve() {
    let mut rng = Rng(41);
    let names = [
        "centred sphere",
        "sphere",
        "fit cylinder",
        "cylinder",
        "ellipsoid",
        "flat ellipsoid",
    ];
    for range in RANGES {
        let band = BAND_PER_M * range;
        let mut worst = [0.0f64; 6];
        let mut differ = [0u32; 6];
        let (mut hits, mut misses) = (0, 0);
        for k in 0..6 * 400 {
            let s = long_solid(&mut rng, k);
            let c = world_centre(&s);
            let u = direction(&mut rng, k / 6);
            let e = square_to(&mut rng, u);
            let edge = rim(&s, c, u, e);
            let p = match k % 7 {
                // Through the middle.
                0 => edge * rng.range(0.0, 0.9) as f64,
                // Within a few bands of the rim.
                _ => edge + band * rng.range(-4.0, 4.0) as f64,
            };
            let (from, to) = long_segment(&mut rng, c, u, e, p, range);
            let ours = s.enter(from, to);
            let exact = enter64(&s, from, to, 0.0);
            let (grown, shrunk) = (enter64(&s, from, to, band), enter64(&s, from, to, -band));
            let len = {
                let d = sub64(to.map(|c| c as f64), from.map(|c| c as f64));
                ae_math::f64::sqrt(dot64(d, d))
            };
            let what = || {
                format!(
                    "{} at {range} m: {s:?} {from:?} -> {to:?}: {ours:?}, f64 {exact:?}",
                    names[k % 6]
                )
            };
            if shrunk.is_some() {
                assert!(ours.is_some(), "a miss inside the band: {}", what());
            }
            if grown.is_none() {
                assert!(ours.is_none(), "a hit outside the band: {}", what());
            }
            if let Some(t) = ours {
                let t = t as f64;
                let slack = band / len;
                assert!(t >= grown.unwrap() - slack, "entered early: {}", what());
                if let Some(late) = shrunk {
                    assert!(t <= late + slack, "entered late: {}", what());
                }
                hits += 1;
            } else {
                misses += 1;
            }
            // The band this case needed: how far the shape must grow (a
            // hit the exact solve misses) or shrink (a miss it hits) for
            // the f64 solve to agree.
            if ours.is_some() != exact.is_some() {
                differ[k % 6] += 1;
                let sign = if ours.is_some() { 1.0 } else { -1.0 };
                let (mut lo, mut hi) = (0.0, band);
                for _ in 0..60 {
                    let mid = 0.5 * (lo + hi);
                    if enter64(&s, from, to, sign * mid).is_some() == ours.is_some() {
                        hi = mid
                    } else {
                        lo = mid
                    }
                }
                worst[k % 6] = worst[k % 6].max(hi);
            }
        }
        println!("{range} m: {hits} hits, {misses} misses; band {band:.2e} m");
        for i in 0..6 {
            println!(
                "  {:15} {:4} differ from f64, widest needed {:.2e} m ({:.2e} per m)",
                names[i],
                differ[i],
                worst[i],
                worst[i] / range
            );
        }
        assert!(hits > 600 && misses > 600, "{hits} hits, {misses} misses at {range} m");
    }
}

/// The grid's segment query against brute force over `Solid::enter`, on
/// rays from 300 m to 20 km: solids that touch their bound grazed at its
/// rim, and pairs whose entries differ by millimetres where the later one's
/// bound is entered first (and it has the lower id).
#[test]
fn long_rays_in_the_grid_match_brute_force() {
    let bounds = Bounds {
        min_x: 0.0,
        min_y: 0.0,
        max_x: 20_480.0,
        max_y: 20_480.0,
    };
    let mut rng = Rng(43);
    let mut got = Vec::new();
    for range in RANGES {
        let (mut pairs_first, mut rims_hit) = (0, 0);
        for k in 0..1000 {
            // The near solid: one that touches its bound (centred sphere or
            // ellipsoid), or the FIT cylinder.
            let r = rng.range(0.5, 5.0);
            let ground = [
                rng.range(500.0, 19_980.0),
                rng.range(0.0, 300.0),
                rng.range(500.0, 19_980.0),
            ];
            let near = match k % 3 {
                0 => Solid {
                    ground,
                    rot: [0.0, 0.0, 0.0, 1.0],
                    centre: [0.0; 3],
                    shape: Shape::Sphere(r),
                },
                1 => Solid {
                    ground,
                    rot: rotation(&mut rng, 1),
                    centre: [0.0; 3],
                    shape: Shape::Ellipsoid([r, r * 0.5, r * 0.5]),
                },
                _ => Solid {
                    ground,
                    rot: [0.0, 0.0, 0.0, 1.0],
                    centre: [0.0, r, 0.0],
                    shape: Shape::Cylinder {
                        radius: r,
                        half_height: r,
                    },
                },
            };
            let c = world_centre(&near);
            // Near level: the horizontal rim is the bound's.
            let u = {
                let yaw = rng.range(0.0, std::f32::consts::TAU) as f64;
                unit64([
                    ae_math::f64::cos(yaw),
                    rng.range(-0.02, 0.02) as f64,
                    ae_math::f64::sin(yaw),
                ])
            };
            let e = unit64(cross64(u, [0.0, 1.0, 0.0]));
            let edge = rim(&near, c, u, e);
            // Rounding's reach: about 1e-7 of the range (and a little).
            let near_miss = 2e-7 * range + 1e-4;
            let (p, pair) = match k % 4 {
                // At the rim, through a lone solid.
                0 | 1 => (edge + near_miss * rng.range(-1.0, 1.0) as f64, false),
                // Through both of a pair.
                _ => (edge * rng.range(0.0, 0.05) as f64, true),
            };
            let (from, to) = long_segment(&mut rng, c, u, e, p, range);
            let mut solids = vec![near];
            let mut ids = vec![1000 + k as u64];
            if pair {
                // The far one: a small ball high above a ground point
                // beside the ray (a big bound, entered on the flat before
                // the near one), whose surface the ray reaches a few
                // millimetres after the near one's.
                let f = from.map(|v| v as f64);
                let d = sub64(to.map(|v| v as f64), f);
                let t = enter64(&near, from, to, 0.0).unwrap_or(0.5);
                let entry = add64(f, scale64(d, t));
                let small = rng.range(0.2, 0.5);
                let gap = near_miss * rng.f() as f64;
                let ball = add64(entry, scale64(unit64(d), gap + small as f64));
                let lift = rng.range(10.0, 40.0);
                solids.push(Solid {
                    ground: [ball[0] as f32, (ball[1] - lift as f64) as f32, ball[2] as f32],
                    rot: [0.0, 0.0, 0.0, 1.0],
                    centre: [0.0, lift, 0.0],
                    shape: Shape::Sphere(small),
                });
                ids.push(k as u64);
            }
            // Clutter along the ray.
            for _ in 0..6 {
                let f = from.map(|v| v as f64);
                let d = sub64(to.map(|v| v as f64), f);
                let at = add64(f, scale64(d, rng.f() as f64));
                let mut s = long_solid(&mut rng, solids.len());
                s.ground = f32s(add64(
                    at,
                    [rng.range(-6.0, 6.0) as f64, -2.0, rng.range(-6.0, 6.0) as f64],
                ));
                solids.push(s);
                ids.push(5000 + rng.range(0.0, 1000.0) as u64);
            }
            let mut grid = Solids::new(bounds, 64.0);
            grid.rebuild(&solids, &ids);
            let q = Segment3 { from, to, skip: None };
            let want = brute(&solids, &ids, &q);
            grid.segment_one(&q, false, &mut got);
            assert_eq!(got, want, "all, at {range} m: {q:?} {solids:?}");
            grid.segment_one(&q, true, &mut got);
            assert_eq!(got, want[..want.len().min(1)], "first, at {range} m: {q:?} {solids:?}");
            // The clutter filtered out by turns (the near and far ones
            // kept): the first kept hit behind the passed ones.
            let keep = |i: u32| i < 2 || (i as usize + k).is_multiple_of(2);
            let want = brute_where(&solids, &ids, &q, keep);
            grid.segment_one_where(&q, false, keep, &mut got);
            assert_eq!(got, want, "filtered, at {range} m: {q:?} {solids:?}");
            grid.segment_one_where(&q, true, keep, &mut got);
            assert_eq!(
                got,
                want[..want.len().min(1)],
                "first filtered, at {range} m: {q:?} {solids:?}"
            );
            // The near one (item 0) before the far one (item 1).
            let at = |item: u32| want.iter().position(|h| h.1 == item);
            pairs_first += (pair && matches!((at(0), at(1)), (Some(a), Some(b)) if a < b)) as u32;
            rims_hit += (!pair && want.iter().any(|h| h.1 == 0)) as u32;
        }
        println!("{range} m: the near one of a pair first {pairs_first} times, a rim hit {rims_hit} times");
        assert!(
            pairs_first > 100 && rims_hit > 50,
            "{pairs_first} pairs, {rims_hit} rims at {range} m"
        );
    }
    // A rim 20 km down the ray that a 1 mm pad on the bound alone (no pad
    // for the range) dropped from the candidates (found by a run of 20,000
    // cases a range).
    let rim = Solid {
        ground: [3529.342, 43.596394, 4698.315],
        rot: [0.0, 0.7131986, 0.0, 0.70096207],
        centre: [0.0; 3],
        shape: Shape::Ellipsoid([1.9264543, 0.96322715, 0.96322715]),
    };
    let q = Segment3 {
        from: [-16467.531, 395.319, 4734.596],
        to: [5084.8857, 16.236183, 4697.572],
        skip: None,
    };
    let mut grid = Solids::new(bounds, 64.0);
    grid.rebuild(&[rim], &[1]);
    let want = brute(&[rim], &[1], &q);
    assert_eq!(want.len(), 1);
    grid.segment_one(&q, false, &mut got);
    assert_eq!(got, want);
}

#[test]
fn a_quaternion_that_is_not_finite_is_identity() {
    let id = [0.0, 0.0, 0.0, 1.0];
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e30] {
        assert_eq!(unit_quat([bad, 0.0, 0.0, 1.0]), id);
        assert_eq!(unit_quat([0.0, 0.0, 0.0, bad]), id);
    }
    assert_eq!(unit_quat([0.0; 4]), id);
    assert_eq!(unit_quat([0.0, 0.0, 0.0, 2.0]), id);
    assert_eq!(unit_quat([0.0, 3.0, 0.0, 0.0]), [0.0, 1.0, 0.0, 0.0]);
}
