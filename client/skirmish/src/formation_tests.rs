//! Host tests of the game's line-move layout (`ae_skirmish_components::
//! formation`), which the sim lays its line orders out with and this module
//! previews them with.

use ae_skirmish_components::formation::{OPTIMAL, assign, chord, route, slots, spacing};

fn far2(a: [f32; 2], b: [f32; 2]) -> f32 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)
}

fn cost(starts: &[[f32; 2]], places: &[[f32; 2]], of: &[usize]) -> f32 {
    starts.iter().zip(of).map(|(s, &k)| far2(*s, places[k]).sqrt()).sum()
}

fn near(a: &[[f32; 2]], b: &[[f32; 2]]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(p, q)| far2(*p, *q) < 1e-6)
}

/// A small deterministic generator (xorshift).
struct Rng(u32);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        (self.0 >> 8) as f32 / (1 << 24) as f32
    }
}

#[test]
fn a_long_line_takes_one_row_evenly_from_end_to_end() {
    let line = [[0.0, 0.0], [100.0, 0.0]];
    let s = slots(&line, 6, spacing(3.0), [50.0, -40.0]);
    let even = [
        [0.0, 0.0],
        [20.0, 0.0],
        [40.0, 0.0],
        [60.0, 0.0],
        [80.0, 0.0],
        [100.0, 0.0],
    ];
    assert!(near(&s, &even), "{s:?}");
}

#[test]
fn a_short_line_stacks_rows_behind_it_on_the_groups_side() {
    let line = [[0.0, 0.0], [20.0, 0.0]];
    let gap = spacing(4.0);
    // Two rows of three (20 m holds three at 9.4 m), and one of two spread
    // along the line, all behind it toward the group (north, y < 0).
    let s = slots(&line, 8, gap, [10.0, -100.0]);
    assert_eq!(s.len(), 8);
    let rows: Vec<f32> = s.iter().map(|p| p[1]).collect();
    assert_eq!(&rows[..3], [0.0; 3]);
    assert!(rows[3..6].iter().all(|&y| (y + gap).abs() < 1e-4), "{rows:?}");
    assert!(rows[6..].iter().all(|&y| (y + 2.0 * gap).abs() < 1e-4), "{rows:?}");
    assert_eq!([s[6][0], s[7][0]], [5.0, 15.0], "the short row spreads");
    // From the other side, the rows stand on the other side.
    let other = slots(&line, 8, gap, [10.0, 100.0]);
    assert!(other[3][1] > 0.0);
}

#[test]
fn a_curved_line_keeps_its_places_on_it() {
    let line = [[0.0, 0.0], [50.0, 0.0], [50.0, 50.0]];
    let s = slots(&line, 5, spacing(2.0), [0.0, 50.0]);
    // 100 m of line: every 25 m along it.
    let even = [[0.0, 0.0], [25.0, 0.0], [50.0, 0.0], [50.0, 25.0], [50.0, 50.0]];
    assert!(near(&s, &even), "{s:?}");
}

/// Up to `OPTIMAL` units the assignment is the least sum of distances:
/// equal to every permutation's best, for small groups.
#[test]
fn a_small_group_takes_the_best_assignment() {
    let mut rng = Rng(0x1234_5678);
    for n in 1..=7 {
        for _ in 0..20 {
            let starts: Vec<[f32; 2]> = (0..n).map(|_| [rng.next() * 100.0, rng.next() * 100.0]).collect();
            let places: Vec<[f32; 2]> = (0..n).map(|_| [rng.next() * 100.0, rng.next() * 100.0]).collect();
            let got = assign(&starts, &places, [1.0, 0.0]);
            let mut sorted = got.clone();
            sorted.sort_unstable();
            assert_eq!(sorted, (0..n).collect::<Vec<_>>(), "each place once");
            let best = permutations(n)
                .iter()
                .map(|p| cost(&starts, &places, p))
                .fold(f32::MAX, f32::min);
            let ours = cost(&starts, &places, &got);
            assert!(ours <= best * (1.0 + 1e-5) + 1e-3, "n {n}: {ours} against {best}");
        }
    }
}

fn permutations(n: usize) -> Vec<Vec<usize>> {
    if n == 0 {
        return vec![Vec::new()];
    }
    let mut out = Vec::new();
    for p in permutations(n - 1) {
        for k in 0..=p.len() {
            let mut q = p.clone();
            q.insert(k, n - 1);
            out.push(q);
        }
    }
    out
}

/// Two straight ways cross.
fn cross(a: [f32; 2], b: [f32; 2], c: [f32; 2], d: [f32; 2]) -> bool {
    let side = |p: [f32; 2], q: [f32; 2], r: [f32; 2]| (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
    let (d1, d2) = (side(c, d, a), side(c, d, b));
    let (d3, d4) = (side(a, b, c), side(a, b, d));
    d1 * d2 < 0.0 && d3 * d4 < 0.0
}

/// Past `OPTIMAL`, a group in a loose block going to a line ahead of it takes
/// places whose ways do not cross, and no worse than in plain order along
/// the line.
#[test]
fn a_large_group_takes_places_whose_ways_do_not_cross() {
    let mut rng = Rng(0x9e37_79b9);
    let n = 120;
    assert!(n > OPTIMAL);
    let starts: Vec<[f32; 2]> = (0..n)
        .map(|k| {
            [
                (k % 12) as f32 * 6.0 + rng.next() * 3.0,
                (k / 12) as f32 * 6.0 + rng.next() * 3.0,
            ]
        })
        .collect();
    let line = [[-100.0, 300.0], [200.0, 300.0]];
    let places = slots(&line, n, spacing(2.0), [36.0, 30.0]);
    let got = assign(&starts, &places, chord(&line));
    let mut sorted = got.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, (0..n).collect::<Vec<_>>(), "each place once");
    let crossings = (0..n)
        .flat_map(|i| (i + 1..n).map(move |j| (i, j)))
        .filter(|&(i, j)| cross(starts[i], places[got[i]], starts[j], places[got[j]]))
        .count();
    assert_eq!(crossings, 0);
    assert_eq!(got, assign(&starts, &places, chord(&line)), "the same every time");
}

#[test]
fn a_route_keeps_its_end_and_fits_the_queue() {
    let line: Vec<[f32; 2]> = (0..=100).map(|k| [k as f32 * 2.0, 0.0]).collect();
    let r = route(&line, 24.0, 32);
    assert_eq!(*r.last().unwrap(), [200.0, 0.0]);
    assert!(
        r.windows(2).all(|w| w[1][0] - w[0][0] >= 24.0 || w[1] == [200.0, 0.0]),
        "{r:?}"
    );
    let few = route(&line, 1.0, 5);
    assert!(few.len() <= 5 && *few.last().unwrap() == [200.0, 0.0], "{few:?}");
}

/// Other shapes past `OPTIMAL`: a line narrower than the group, one off to
/// the side and slanted, one through the group, and a large group: no ways
/// cross (up to `UNCROSS` units every crossing pair is swapped).
#[test]
fn other_lines_leave_no_crossings() {
    let mut rng = Rng(0x0bad_cafe);
    let cases: [(usize, [[f32; 2]; 2]); 4] = [
        (120, [[20.0, 300.0], [50.0, 300.0]]),
        (120, [[300.0, -100.0], [400.0, 200.0]]),
        (120, [[-50.0, 30.0], [120.0, 30.0]]),
        (600, [[-300.0, 500.0], [400.0, 700.0]]),
    ];
    for (n, line) in cases {
        let side = (n as f32).sqrt() as usize;
        let starts: Vec<[f32; 2]> = (0..n)
            .map(|k| {
                let (i, j) = (k % side, k / side);
                [i as f32 * 6.0 + rng.next() * 3.0, j as f32 * 6.0 + rng.next() * 3.0]
            })
            .collect();
        let middle = starts
            .iter()
            .fold([0.0; 2], |m, s| [m[0] + s[0] / n as f32, m[1] + s[1] / n as f32]);
        let places = slots(&line, n, spacing(2.0), middle);
        let got = assign(&starts, &places, chord(&line));
        let crossings = (0..n)
            .flat_map(|i| (i + 1..n).map(move |j| (i, j)))
            .filter(|&(i, j)| cross(starts[i], places[got[i]], starts[j], places[got[j]]))
            .count();
        println!("{n} units to {line:?}: {crossings} crossings");
        assert_eq!(crossings, 0, "{n} units to {line:?}");
    }
}

/// A large group's ways are as short in all as when the search was tuned
/// (the last number, metres), within a thousandth: a faster search may not
/// be a worse one.
#[test]
fn large_groups_ways_stay_short() {
    let mut rng = Rng(0x5eed_1234);
    let cases: [(usize, [[f32; 2]; 2], f32); 5] = [
        (200, [[-100.0, 300.0], [200.0, 300.0]], 55_955.0),
        (1000, [[-400.0, 300.0], [400.0, 300.0]], 299_483.0),
        (1000, [[300.0, -100.0], [500.0, 300.0]], 339_040.0),
        (1000, [[100.0, 100.0], [160.0, 100.0]], 92_004.0),
        (10_000, [[-400.0, 700.0], [400.0, 700.0]], 4_796_310.0),
    ];
    for (n, line, tuned) in cases {
        let side = (n as f32).sqrt() as usize;
        let starts: Vec<[f32; 2]> = (0..n)
            .map(|k| {
                let (i, j) = (k % side, k / side);
                [i as f32 * 4.0 + rng.next() * 2.0, j as f32 * 4.0 + rng.next() * 2.0]
            })
            .collect();
        let middle = starts
            .iter()
            .fold([0.0; 2], |m, s| [m[0] + s[0] / n as f32, m[1] + s[1] / n as f32]);
        let places = slots(&line, n, spacing(1.5), middle);
        let got = assign(&starts, &places, chord(&line));
        let total = cost(&starts, &places, &got);
        println!("{n} units to {line:?}: {total:.0} m in all");
        assert!(
            total <= tuned * 1.001,
            "{n} units to {line:?}: {total} m, {tuned} before"
        );
    }
}
