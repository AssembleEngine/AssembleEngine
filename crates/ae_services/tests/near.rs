//! Skirmish's searches for enemies (`games/skirmish/src/near.rs`, compiled
//! here for the host) against ones that look at every `Seen`, and what sorts
//! the `Seen`s (`seen.rs`) against a plain sort and plain sums.

use ae_sdk::Entity;
use ae_sdk::math::{floor, sqrt};
use near::{CELL, Near, PROBES, order};

#[path = "../../../games/skirmish/src/near.rs"]
mod near;
#[path = "../../../games/skirmish/src/seen.rs"]
mod seen;

const ALLIES: u32 = 2;

/// The game's `Seen`, as far as the searches read it.
#[derive(Clone, Copy, Debug)]
struct Seen {
    key: u64,
    entity: Entity,
    ally: u32,
    x: f32,
    y: f32,
    seq: u32,
    due: f32,
    up: f32,
    next_row: u32,
}

/// SplitMix64.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    /// From `-half` to `half`: on a cell's edge, beside one, on a whole
    /// metre (so that many are equally far) or anywhere.
    fn place(&mut self, half: f32) -> f32 {
        let v = (self.next() as f32 / u64::MAX as f32 * 2.0 - 1.0) * half;
        let edge = floor(v / CELL + 0.5) * CELL;
        match self.below(5) {
            0 => edge,
            1 => edge.next_down(),
            2 => edge.next_up(),
            3 => floor(v + 0.5),
            _ => v,
        }
    }
}

/// `n` units and shots of both allyteams around `(cx, cy)`, sorted as
/// `sort_seen` does.
fn world(rng: &mut Rng, n: usize, (cx, cy): (f32, f32), half: f32) -> Vec<Seen> {
    let mut seen: Vec<Seen> = (0..n)
        .map(|k| {
            let ally = match rng.below(4) {
                0 => ALLIES + rng.below(ALLIES as u64) as u32,
                _ => rng.below(ALLIES as u64) as u32,
            };
            let (x, y) = (cx + rng.place(half), cy + rng.place(half));
            Seen {
                key: Near::key(ally, x, y),
                entity: Entity(k as u64 + 1),
                ally,
                x,
                y,
                seq: k as u32,
                due: rng.below(5) as f32 * 0.3,
                up: rng.below(60) as f32,
                next_row: 0,
            }
        })
        .collect();
    seen.sort_by_key(|p| (p.key, p.seq));
    order(&mut seen);
    seen
}

/// The squared distance, as the searches take it.
fn apart2(p: &Seen, x: f32, y: f32) -> f32 {
    (p.x - x) * (p.x - x) + (p.y - y) * (p.y - y)
}

#[test]
fn every_search_finds_what_a_look_at_all_does() {
    let mut rng = Rng(7);
    let (mut found, mut none, mut ties, mut all_doomed) = (0, 0, 0, 0);
    for round in 0..240 {
        // Few and many, close together and far apart, about 0 and out at the
        // edge of a large map.
        let n = [0, 1, 7, 60, 900][round % 5];
        let half = [20.0, 150.0, 900.0][round % 3];
        let centre = [(0.0, 0.0), (-310.0, 470.0), (20_000.0, 19_000.0)][round / 5 % 3];
        let seen = world(&mut rng, n, centre, half);
        let near = Near::new(&seen);
        for _ in 0..60 {
            let (x, y) = (centre.0 + rng.place(half * 1.3), centre.1 + rng.place(half * 1.3));
            let me = rng.below(ALLIES as u64 + 1) as u32;
            let mut r = rng.place(half).abs();
            // As far as one of them is, to the bit where the root is exact.
            if n > 0 && rng.below(3) == 0 {
                r = sqrt(apart2(&seen[rng.below(n as u64) as usize], x, y));
            }
            let (pass, kind) = (rng.next(), rng.below(3));
            // None, some or all but a few passed over.
            let skip = |p: &Seen| match kind {
                0 => false,
                1 => pass >> (p.seq % 64) & 1 == 1,
                _ => !(p.seq as u64 + pass).is_multiple_of(17),
            };
            let most = [0.0, 0.75, 2.0][rng.below(3) as usize];
            let doomed = |p: &Seen| p.due >= most;

            let mut want: Vec<&Seen> = seen
                .iter()
                .filter(|p| p.ally < ALLIES && p.ally != me && apart2(p, x, y) <= r * r && !skip(p))
                .collect();
            want.sort_by(|a, b| {
                let d = apart2(a, x, y).total_cmp(&apart2(b, x, y));
                d.then(a.seq.cmp(&b.seq))
            });
            let seqs = |v: &[&Seen]| v.iter().map(|p| p.seq).collect::<Vec<_>>();

            let first = near.nearest_enemy(me, x, y, r, skip);
            assert_eq!(
                first.map(|(d2, p)| (d2.to_bits(), p.seq)),
                want.first().map(|p| (apart2(p, x, y).to_bits(), p.seq)),
                "nearest_enemy of {me} within {r} of {x}, {y}"
            );
            let spared = want.iter().find(|p| !doomed(p)).or(want.first());
            assert_eq!(
                near.nearest_spared(me, x, y, r, skip, doomed).map(|p| p.seq),
                spared.map(|p| p.seq),
                "nearest_spared of {me} within {r} of {x}, {y}"
            );
            let turn = rng.below(9);
            let turns = want.len().div_ceil(PROBES).max(1);
            let from = turn as usize % turns * PROBES;
            let looked = near.look(me, x, y, r, turn, skip);
            let page: Vec<&Seen> = want.iter().copied().skip(from).take(PROBES).collect();
            assert_eq!(seqs(&looked.iter().collect::<Vec<_>>()), seqs(&page), "look");

            let (up, held) = (rng.below(60) as f32, Entity(rng.below(n as u64 + 1)));
            let far = |p: &Seen| apart2(p, x, y) + (p.up - up) * (p.up - up);
            let mut shots: Vec<&Seen> = seen
                .iter()
                .filter(|p| p.ally >= ALLIES && p.ally != ALLIES + me && far(p) <= r * r && p.due < 1.0)
                .collect();
            shots.sort_by(|a, b| {
                let held = (a.entity != held).cmp(&(b.entity != held));
                held.then(far(a).total_cmp(&far(b))).then(a.seq.cmp(&b.seq))
            });
            shots.truncate(PROBES);
            let (mut all, mut got) = (Vec::new(), Vec::new());
            near.shots(me, [x, up, y], r, held, &mut all, &mut got);
            assert_eq!(seqs(&got.iter().collect::<Vec<_>>()), seqs(&shots), "shots");

            match want.as_slice() {
                [] => none += 1,
                [a, rest @ ..] => {
                    found += 1;
                    ties += rest.first().is_some_and(|b| apart2(a, x, y) == apart2(b, x, y)) as u32;
                    all_doomed += want.iter().all(|p| doomed(p)) as u32;
                }
            }
        }
        for p in &seen {
            for me in 0..ALLIES {
                let there = near.find(me, p.entity, p.x, p.y).map(|f| f.seq);
                let want = (p.ally < ALLIES && p.ally != me).then_some(p.seq);
                assert_eq!(there, want, "find");
            }
        }
    }
    // The cases the searches differ in all came up.
    assert!(
        found > 2_000 && none > 2_000 && ties > 50 && all_doomed > 500,
        "{found} {none} {ties} {all_doomed}"
    );
}

#[test]
fn the_order_is_a_stable_sorts() {
    let mut rng = Rng(5);
    for round in 0..400 {
        let n = [0, 1, 2, 60, 3000][round % 5];
        // Far apart at the last one: not counted.
        let half = [20.0, 300.0, 5000.0, 9e6][round % 4];
        let keys: Vec<u64> = (0..n)
            .map(|_| Near::key(rng.below(4) as u32, rng.place(half), rng.place(half)))
            .collect();
        let mut want: Vec<u32> = (0..n as u32).collect();
        want.sort_by_key(|&k| keys[k as usize]);
        assert_eq!(seen::order(&keys), want, "round {round}");
    }
}

#[test]
fn the_sums_are_added_in_order() {
    let mut rng = Rng(6);
    for round in 0..300 {
        let (n, targets) = ([0, 1, 7, 900][round % 4], [1, 5, 700][round % 3]);
        // As entity ids are: an index below a generation.
        let id = |k: u64| (k % 3) << 32 | (k + 1);
        let each: Vec<(u64, f32, f32)> = (0..n)
            .map(|_| {
                let a = rng.below(1 << 20) as f32 * 0.013;
                (id(rng.below(targets)), a, if rng.below(2) == 0 { a } else { 0.0 })
            })
            .collect();
        let sums = seen::Sums::new(each.iter().copied());
        for target in (0..targets + 50).map(id) {
            let want = each
                .iter()
                .filter(|e| e.0 == target)
                .fold((0.0f32, 0.0f32), |s, e| (s.0 + e.1, s.1 + e.2));
            let got = sums.of(target);
            assert_eq!((got.0.to_bits(), got.1.to_bits()), (want.0.to_bits(), want.1.to_bits()));
        }
    }
}
