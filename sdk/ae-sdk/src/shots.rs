//! Shots that fly (feature `shots`): a shot's rows ([`Shot`],
//! [`ShotMotion`]), the event its flight ends in ([`ShotImpact`]), and the
//! arithmetic of flight, shared by the game that aims and the engine's
//! `host(shots)` that flies them, so both compute the same bits.
//!
//! A game spawns a row with a `Shot` and a `ShotMotion`, no `Position`,
//! `Body` or `Team`: it is not a unit. Each tick `host(shots)` moves every
//! shot one step ([`step`]) and sweeps the step against the units' volumes
//! (each where it was as the tick went on), the ground and the water, by the
//! shot's [`Shot::flags`]. A shot that meets something, has flown past
//! [`Shot::ends`] or whose motion is not a sane number emits one
//! [`ShotImpact`]; a game system makes of it what it likes and despawns the
//! shot. One left alive flies on next tick from where it stopped. A shot
//! spawned in a tick first moves in the next.
//!
//! A shot may fly in several phases, steer, and be shot down, all by the
//! game: before `host(shots)` it turns the velocity ([`steer`]), and after an
//! impact it may write the next phase into the row ([`Shot::phase`],
//! [`Shot::ends`] and what else changes) in place of despawning it. The
//! engine adds what only the sweep can tell: the fuse ([`Shot::fuse`]) and
//! the meeting with the shot it was fired at (`collide::PROJECTILE`).
//!
//! World points are `[x, height, y]`, metres and seconds.

use crate::math::sqrt;
use crate::{Component, Entity, Event, abi};

/// A shot in flight: who fired it, what it may hit, and what its explosion
/// will be (fixed when it was fired: its owner may be gone).
///
/// Never streamed: it names its owner and its target, which an observer may
/// not see.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Component)]
pub struct Shot {
    /// Who fired it (never hit by it).
    pub owner: Entity,
    /// Whom it was fired at (0: a point).
    pub target: Entity,
    /// The weapon (the `name_id` of its definition's name).
    pub weapon: u64,
    /// The tick it was fired in, and the last it flies in.
    pub born: u64,
    pub ends: u64,
    pub damage: u32,
    /// The owner's allyteam and slot.
    pub ally: u32,
    pub slot: u32,
    /// What it may hit: `ae_abi::collide` bits.
    pub flags: u32,
    /// Metres a second squared, down (0: it flies straight).
    pub gravity: f32,
    /// Its explosion's, as `ae_sdk::weapons::Explosion`'s.
    pub radius: f32,
    pub edge: f32,
    pub impulse: f32,
    pub handled: u32,
    /// Which of its weapon's phases it is in (the game's; the engine does
    /// not read it).
    pub phase: u32,
    /// The share of its speed it loses a second (0: none), as the air or the
    /// water slows it.
    pub drag: f32,
    /// Metres: coming this near to a unit it may hit, or to the shot it was
    /// fired at, it ends where it passes nearest the middle of it
    /// (`HIT_NEAR`, `HIT_SHOT`), if it does not hit it before (0: none; at
    /// most [`MOST_FUSE`]).
    pub fuse: f32,
    /// What it takes to shoot it down (0: it can not be; the game's, as are
    /// the next two).
    pub health: u32,
    /// Where its target was seen last.
    pub aim: [f32; 3],
    /// The last tick it steers in (0: it does not).
    pub fuel: u64,
    /// The middle of its weapon's range as it was fired, and that range,
    /// metres (the game's: how long it flies follows from them, [`way_out`]).
    pub from: [f32; 3],
    pub reach: f32,
    /// That range's [`RangeShape`].
    pub shape: u32,
    pub reserved: u32,
}

/// The longest fuse, metres.
pub const MOST_FUSE: f32 = 64.0;
/// How near a shot without a fuse must pass the shot it was fired at to hit
/// it, metres.
pub const SHOT_RADIUS: f32 = 0.5;

const _: () = assert!(<Shot as Component>::ID == abi::engine::SHOT);

/// Where a shot is and how it moves: metres, metres a second.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Component)]
#[component(view = "los", interpolated)]
pub struct ShotMotion {
    pub pos: [f32; 3],
    pub vel: [f32; 3],
}

const _: () = assert!(<ShotMotion as Component>::ID == abi::engine::SHOT_MOTION);

/// A shot's flight ended this tick: what it met and where.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Component)]
#[component(event)]
pub struct ShotImpact {
    pub shot: Entity,
    /// With `HIT_UNIT` and `HIT_NEAR`: the unit; with `HIT_SHOT`: the shot.
    pub hit: Entity,
    /// Where (the shot's last place, with `HIT_NONE`).
    pub point: [f32; 3],
    /// The way it was going, metres a second.
    pub vel: [f32; 3],
    /// What it met (`ae_abi::query`'s `HIT_*`; `HIT_NONE`: it is lost).
    pub kind: u32,
    pub reserved: u32,
}

const _: () = assert!(<ShotImpact as Event>::ID == abi::engine::SHOT_IMPACT);

/// One step of `h` seconds: the place and the velocity after it. Exact for a
/// parabola, so every step without `drag` ends on the arc [`at`] gives, up to
/// rounding.
pub fn step(m: &ShotMotion, gravity: f32, drag: f32, h: f32) -> ShotMotion {
    let (p, v) = (m.pos, m.vel);
    let drop = 0.5 * gravity * (h * h);
    if drag > 0.0 {
        // Implicit: it never turns the shot round, however strong.
        let k = 1.0 / (1.0 + drag * h);
        let vel = [v[0] * k, (v[1] - gravity * h) * k, v[2] * k];
        return ShotMotion {
            pos: [0, 1, 2].map(|c| p[c] + vel[c] * h),
            vel,
        };
    }
    ShotMotion {
        pos: [p[0] + v[0] * h, p[1] + (v[1] * h - drop), p[2] + v[2] * h],
        vel: [v[0], v[1] - gravity * h, v[2]],
    }
}

/// Where a shot that left `from` with velocity `vel` is after `t` seconds.
pub fn at(from: [f32; 3], vel: [f32; 3], gravity: f32, t: f32) -> [f32; 3] {
    [
        from[0] + vel[0] * t,
        from[1] + (vel[1] * t - 0.5 * gravity * (t * t)),
        from[2] + vel[2] * t,
    ]
}

/// How a shot is sent to a point: the velocity it leaves with and the
/// seconds it takes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Launch {
    pub vel: [f32; 3],
    pub time: f32,
}

/// The launch at `speed` that passes through the point `d` (from the
/// muzzle) under `gravity`: the flatter of the two arcs, or the `high` one.
/// `None`: the point is out of reach, or at the muzzle (nearer than 1 mm).
/// Without gravity, straight at it.
///
/// Solved for the time: `|d + g t²/2 ŷ| = speed · t` is a quadratic in `t²`.
pub fn solve(d: [f32; 3], speed: f32, gravity: f32, high: bool) -> Option<Launch> {
    let r = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    if r < 1e-3 || speed <= 0.0 {
        return None;
    }
    let time = if gravity > 0.0 {
        let b = speed * speed - gravity * d[1];
        let gr = gravity * r;
        if b < gr {
            return None;
        }
        // Factored: the difference of two near squares keeps its digits.
        let s = sqrt((b - gr) * (b + gr));
        if high {
            sqrt(2.0 * (b + s)) / gravity
        } else {
            r * sqrt(2.0 / (b + s))
        }
    } else {
        r / speed
    };
    Some(Launch {
        vel: [d[0] / time, d[1] / time + 0.5 * gravity * time, d[2] / time],
        time,
    })
}

/// [`solve`] for a point that moves with velocity `drift`: where it will be
/// met (from the muzzle) and the launch that meets it there. Without gravity
/// exact, and `None` when the shot never catches it. With it, two fixed
/// iterations of the flight time and one extrapolation from them, so the
/// cost and the result never depend on convergence: near for a shot well
/// faster than its target, and any place, however far, for a slower one (the
/// caller bounds it).
pub fn lead(d: [f32; 3], drift: [f32; 3], speed: f32, gravity: f32, high: bool) -> Option<([f32; 3], Launch)> {
    let first = solve(d, speed, gravity, high)?;
    if drift == [0.0; 3] {
        return Some((d, first));
    }
    let then = |t: f32| [d[0] + drift[0] * t, d[1] + drift[1] * t, d[2] + drift[2] * t];
    if gravity <= 0.0 {
        // |d + drift t| = speed t: a t² - 2 b t - c = 0, its first root after 0.
        let dot = |p: [f32; 3], q: [f32; 3]| p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
        let (a, b, c) = (speed * speed - dot(drift, drift), dot(d, drift), dot(d, d));
        let disc = b * b + a * c;
        if disc < 0.0 || (a <= 0.0 && b >= 0.0) {
            return None;
        }
        let root = sqrt(disc);
        // Either way a sum, never a difference of near numbers.
        let t = if b < 0.0 { c / (root - b) } else { (b + root) / a };
        let p = then(t);
        return Some((p, solve(p, speed, gravity, high)?));
    }
    let t0 = first.time;
    let t1 = solve(then(t0), speed, gravity, high)?.time;
    let t2 = solve(then(t1), speed, gravity, high)?.time;
    // Aitken's: the limit of a sequence whose error shrinks by a constant
    // factor. Not taken where it does not shrink.
    let (a, b) = (t1 - t0, t2 - t1);
    let mut t = t2;
    if b.abs() < 0.9 * a.abs() {
        let limit = t2 - b * b / (b - a);
        if limit > 0.0 {
            t = limit;
        }
    }
    let p = then(t);
    Some((p, solve(p, speed, gravity, high)?))
}

/// The shape of a weapon's range about where it is fired from. It stands
/// upright in the world, however the unit that fires turns or leans.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RangeShape {
    Cylinder = 0,
    /// As high as it is wide: a sphere.
    Ellipsoid = 1,
}

impl RangeShape {
    /// The one a [`Shot::shape`] names.
    pub fn of(shape: u32) -> Self {
        match shape {
            0 => Self::Cylinder,
            _ => Self::Ellipsoid,
        }
    }
}

/// How far a shot at `at` (from the shape's middle) that flies along `dir` (any
/// length) goes until it leaves a range of this `shape`, `radius` along the
/// ground and `height` up and down, metres. 0 for one that is out of it and not
/// on its way in, for no `dir` and for no range.
pub fn way_out(shape: RangeShape, radius: f32, height: f32, at: [f32; 3], dir: [f32; 3]) -> f32 {
    let long = sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
    if long < 1e-6 || radius <= 0.0 || height <= 0.0 {
        return 0.0;
    }
    let d = dir.map(|c| c / long);
    // Where |p + u t|² = radius², the later one: a t² + 2 b t + c = 0.
    let out = |a: f32, b: f32, c: f32| {
        let disc = b * b - a * c;
        if disc < 0.0 { 0.0 } else { (sqrt(disc) - b) / a }
    };
    let way = match shape {
        RangeShape::Cylinder => {
            let side = match d[0] * d[0] + d[2] * d[2] {
                a if a > 1e-9 => out(
                    a,
                    at[0] * d[0] + at[2] * d[2],
                    at[0] * at[0] + at[2] * at[2] - radius * radius,
                ),
                _ => f32::MAX,
            };
            let end = match d[1] {
                up if up > 1e-6 => (height - at[1]) / up,
                up if up < -1e-6 => (-height - at[1]) / up,
                _ => f32::MAX,
            };
            side.min(end)
        }
        // Drawn out to a sphere.
        RangeShape::Ellipsoid => {
            let k = radius / height;
            let (p, u) = ([at[0], at[1] * k, at[2]], [d[0], d[1] * k, d[2]]);
            let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
            out(dot(u, u), dot(p, u), dot(p, p) - radius * radius)
        }
    };
    way.max(0.0)
}

/// The seconds a shot that leaves with the upward velocity `up` takes to
/// fall `drop` metres below where it left, under `gravity` (above 0).
pub fn fall_time(up: f32, gravity: f32, drop: f32) -> f32 {
    (up + sqrt(up * up + 2.0 * gravity * drop.max(0.0))) / gravity
}

/// `vel` turned toward `to` (any length) by at most `most` radians, at
/// `speed`. With `to` right behind it turns to its side along the ground; a
/// `vel` or `to` of no length stays, or is taken at once.
pub fn steer(vel: [f32; 3], to: [f32; 3], most: f32, speed: f32) -> [f32; 3] {
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let unit = |v: [f32; 3]| {
        let l = sqrt(dot(v, v));
        (l > 1e-6).then(|| v.map(|c| c / l))
    };
    let (u, d) = match (unit(vel), unit(to)) {
        (Some(u), Some(d)) => (u, d),
        (u, d) => return u.or(d).unwrap_or([0.0; 3]).map(|c| c * speed),
    };
    let (sin, cos) = (crate::math::sin(most), crate::math::cos(most));
    let along = dot(u, d);
    if most >= core::f32::consts::PI || along >= cos {
        return d.map(|c| c * speed);
    }
    // The part of `d` across `u`.
    let side = unit([0, 1, 2].map(|c| d[c] - u[c] * along))
        .or_else(|| unit([-u[2], 0.0, u[0]]))
        .unwrap_or([1.0, 0.0, 0.0]);
    [0, 1, 2].map(|c| (u[c] * cos + side[c] * sin) * speed)
}

/// The points that stand for a launch's path, as fractions of its time: the
/// path is tested as the chords between them (from the muzzle, at 0). Each
/// lies under the arc, by `gravity · Δt² / 8` at most.
pub fn chords(gravity: f32, high: bool) -> &'static [f32] {
    const STRAIGHT: [f32; 1] = [1.0];
    const LOW: [f32; 8] = [0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0];
    // Steep near both ends, far above the ground between.
    const HIGH: [f32; 7] = [0.0625, 0.125, 0.25, 0.75, 0.875, 0.9375, 1.0];
    match (gravity > 0.0, high) {
        (false, _) => &STRAIGHT,
        (true, false) => &LOW,
        (true, true) => &HIGH,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const H: f32 = 1.0 / 30.0;

    /// Every way out of a range, from its middle and beside it, level, steep
    /// and straight up, ends on its edge; one that starts outside and flies off
    /// has none left.
    #[test]
    fn a_shot_leaves_its_range_at_the_edge() {
        let inside = |shape, r: f32, h: f32, p: [f32; 3]| {
            let flat = (p[0] * p[0] + p[2] * p[2]) / (r * r);
            match shape {
                RangeShape::Cylinder => flat <= 1.0 && p[1].abs() <= h,
                RangeShape::Ellipsoid => flat + p[1] * p[1] / (h * h) <= 1.0,
            }
        };
        let mut n = 0;
        for shape in [RangeShape::Cylinder, RangeShape::Ellipsoid] {
            for (r, h) in [(240.0f32, 240.0f32), (240.0, 60.0), (100.0, 400.0)] {
                for at in [[0.0, 0.0, 0.0], [12.0, 5.0, -8.0], [-60.0, -30.0, 40.0]] {
                    for dir in points() {
                        let way = way_out(shape, r, h, at, dir);
                        let long = apart(dir, [0.0; 3]);
                        let on = |t: f32| [0, 1, 2].map(|k| at[k] + dir[k] / long * t);
                        assert!(
                            inside(shape, r, h, on(way * 0.999)) && !inside(shape, r, h, on(way * 1.001)),
                            "{shape:?} {r} by {h}, from {at:?} along {dir:?}: {way}"
                        );
                        n += 1;
                    }
                }
                assert_eq!(way_out(shape, r, h, [2.0 * r, 0.0, 0.0], [1.0, 0.0, 0.0]), 0.0);
                assert_eq!(way_out(shape, r, h, [0.0, 2.0 * h, 0.0], [0.0, 1.0, 0.0]), 0.0);
            }
            assert_eq!(way_out(shape, 0.0, 0.0, [0.0; 3], [1.0, 0.0, 0.0]), 0.0);
            assert_eq!(way_out(shape, 9.0, 9.0, [0.0; 3], [0.0; 3]), 0.0);
        }
        assert!(n > 800);
        // Level a range is the same in either; up a slope of 45 degrees a
        // cylinder as high as it is wide goes on to its rim.
        let up = [1.0, 1.0, 0.0];
        let [c, e] = [RangeShape::Cylinder, RangeShape::Ellipsoid].map(|s| way_out(s, 100.0, 100.0, [0.0; 3], up));
        assert!((c - 141.42).abs() < 0.01 && (e - 100.0).abs() < 0.01, "{c} {e}");
    }

    fn apart(a: [f32; 3], b: [f32; 3]) -> f32 {
        sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]))
    }

    /// Points all round, level, above and below, near and far.
    fn points() -> Vec<[f32; 3]> {
        let mut out = Vec::new();
        for far in [2.0f32, 30.0, 120.0, 220.0] {
            for k in 0..12 {
                let a = k as f32 * 0.55;
                for up in [-40.0f32, 0.0, 25.0] {
                    out.push([far * crate::math::cos(a), up, far * crate::math::sin(a)]);
                }
            }
        }
        out.push([0.0, 30.0, 0.0]);
        out.push([0.0, -30.0, 0.0]);
        out
    }

    #[test]
    fn a_launch_passes_through_its_point() {
        for d in points() {
            for (speed, gravity) in [(100.0, 20.0), (80.0, 9.81), (120.0, 0.0)] {
                for high in [false, true] {
                    let l = solve(d, speed, gravity, high).expect("in reach");
                    let v = sqrt(l.vel[0] * l.vel[0] + l.vel[1] * l.vel[1] + l.vel[2] * l.vel[2]);
                    assert!((v - speed).abs() < speed * 1e-4, "{d:?} {speed} {gravity} {high}: {v}");
                    let p = at([0.0; 3], l.vel, gravity, l.time);
                    assert!(apart(p, d) < 0.01, "{d:?} {speed} {gravity} {high}: {p:?}");
                }
                if gravity > 0.0 {
                    let (low, high) = (solve(d, speed, gravity, false), solve(d, speed, gravity, true));
                    assert!(low.unwrap().time < high.unwrap().time);
                }
            }
        }
    }

    #[test]
    fn drag_slows_a_shot_to_its_falling_speed() {
        let mut m = ShotMotion {
            pos: [0.0; 3],
            vel: [30.0, 10.0, 0.0],
        };
        for _ in 0..300 {
            m = step(&m, 6.0, 2.0, H);
        }
        // Gravity over drag; and 30 m/s over drag is how far it got.
        assert!(apart(m.vel, [0.0, -3.0, 0.0]) < 0.01, "{m:?}");
        assert!((m.pos[0] - 15.0).abs() < 0.01, "{m:?}");
        let hard = step(
            &ShotMotion {
                pos: [0.0; 3],
                vel: [30.0, 0.0, 0.0],
            },
            0.0,
            1e6,
            H,
        );
        assert!((0.0..0.01).contains(&hard.vel[0]), "{hard:?}");
    }

    #[test]
    fn steering_turns_by_no_more_than_told() {
        let angle = |a: [f32; 3], b: [f32; 3]| {
            let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
            let c = [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ];
            crate::math::atan2(sqrt(dot(c, c)), dot(a, b))
        };
        let mut ways = points();
        ways.push([-40.0, 0.0, 0.0]);
        for to in ways {
            let mut v = [40.0, 0.0, 0.0];
            let mut left = angle(v, to);
            for _ in 0..40 {
                let next = steer(v, to, 0.1, 50.0);
                assert!((sqrt(next.iter().map(|c| c * c).sum()) - 50.0).abs() < 1e-3);
                assert!(angle(v, next) < 0.101, "{to:?}: {v:?} to {next:?}");
                let now = angle(next, to);
                assert!(now < left - 0.09 || now < 2e-3, "{to:?}: {left} then {now}");
                (v, left) = (next, now);
            }
            assert!(left < 2e-3, "{to:?}: {left} off in the end");
        }
        assert_eq!(steer([0.0; 3], [0.0, 2.0, 0.0], 0.1, 5.0), [0.0, 5.0, 0.0]);
        assert_eq!(steer([3.0, 0.0, 0.0], [0.0; 3], 0.1, 5.0), [5.0, 0.0, 0.0]);
        // Straight up, and back down.
        let v = steer([0.0, 9.0, 0.0], [0.0, -1.0, 0.0], 0.5, 9.0);
        assert!((angle(v, [0.0, 1.0, 0.0]) - 0.5).abs() < 1e-3, "{v:?}");
    }

    #[test]
    fn a_shot_falls_as_long_as_told() {
        for (up, drop) in [(0.0, 10.0), (37.0, 0.0), (37.0, 80.0), (-20.0, 80.0)] {
            let t = fall_time(up, 20.0, drop);
            let p = at([0.0; 3], [0.0, up, 0.0], 20.0, t);
            assert!(t > 0.0 && (p[1] + drop).abs() < 1e-3, "{up} {drop}: {t} s, {p:?}");
        }
    }

    #[test]
    fn what_is_out_of_reach_has_no_launch() {
        // On the level: speed² / gravity.
        assert!(solve([499.0, 0.0, 0.0], 100.0, 20.0, false).is_some());
        assert!(solve([501.0, 0.0, 0.0], 100.0, 20.0, false).is_none());
        // Straight up: speed² / 2 gravity.
        assert!(solve([0.0, 249.0, 0.0], 100.0, 20.0, true).is_some());
        assert!(solve([0.0, 251.0, 0.0], 100.0, 20.0, true).is_none());
        assert!(solve([0.0; 3], 100.0, 20.0, false).is_none());
        assert!(solve([1.0, 0.0, 0.0], 0.0, 0.0, false).is_none());
    }

    #[test]
    fn steps_follow_the_arc() {
        // Near the origin, and far from it, where f32 is coarser: metres off
        // by the flat arc and the high one.
        for (from, flat, steep) in [
            ([1800.0, 40.0, 900.0], 0.02, 0.05),
            ([18_000.0, 40.0, 18_000.0], 0.15, 0.6),
        ] {
            for (d, high) in points().into_iter().flat_map(|d| [(d, false), (d, true)]) {
                let l = solve(d, 100.0, 20.0, high).unwrap();
                let mut m = ShotMotion { pos: from, vel: l.vel };
                let n = (l.time / H) as u32;
                for k in 1..=n {
                    m = step(&m, 20.0, 0.0, H);
                    let p = at(from, l.vel, 20.0, k as f32 * H);
                    let most = if high { steep } else { flat };
                    assert!(apart(m.pos, p) < most, "{d:?}, step {k}: {:?}, the arc {p:?}", m.pos);
                }
            }
        }
    }

    #[test]
    fn a_straight_shot_is_led_exactly_or_not_at_all() {
        for d in points() {
            for drift in [[26.0, 0.0, 0.0], [0.0, 2.0, -26.0], [-18.0, -1.0, 18.0]] {
                for speed in [3.0f32, 26.0, 30.0, 100.0] {
                    let Some((p, l)) = lead(d, drift, speed, 0.0, false) else {
                        // A faster one meets everything.
                        assert!(speed < 30.0, "{d:?} {drift:?} at {speed}");
                        continue;
                    };
                    let then = [0, 1, 2].map(|k| d[k] + drift[k] * l.time);
                    assert!(
                        apart(p, then) < 0.01 * l.time.max(1.0),
                        "{d:?} {drift:?} at {speed}: {p:?}, {then:?}"
                    );
                }
            }
        }
        // Away from it faster than it flies, and towards it.
        assert_eq!(lead([180.0, 0.0, 0.0], [26.0, 0.0, 0.0], 3.0, 0.0, false), None);
        let (p, _) = lead([180.0, 0.0, 0.0], [-27.0, 0.0, 0.0], 3.0, 0.0, false).unwrap();
        assert!(apart(p, [18.0, 0.0, 0.0]) < 1e-3, "{p:?}");
    }

    #[test]
    fn a_led_shot_meets_a_moving_point() {
        for d in points().into_iter().filter(|d| d[0].abs() + d[2].abs() > 20.0) {
            for drift in [[26.0, 0.0, 0.0], [0.0, 2.0, -26.0], [-18.0, -1.0, 18.0]] {
                let (p, l) = lead(d, drift, 100.0, 20.0, false).expect("in reach");
                let then = [
                    d[0] + drift[0] * l.time,
                    d[1] + drift[1] * l.time,
                    d[2] + drift[2] * l.time,
                ];
                assert!(
                    apart(p, then) < 0.5,
                    "{d:?} {drift:?}: aimed at {p:?}, it is at {then:?}"
                );
            }
            let (p, l) = lead(d, [0.0; 3], 100.0, 20.0, false).unwrap();
            assert_eq!((p, Some(l)), (d, solve(d, 100.0, 20.0, false)));
        }
    }

    #[test]
    fn chords_stay_close_under_the_arc() {
        let l = solve([220.0, 0.0, 0.0], 100.0, 20.0, false).unwrap();
        let mut was = 0.0;
        for &k in chords(20.0, false) {
            let mid = 0.5 * (was + k) * l.time;
            let (a, b) = (
                at([0.0; 3], l.vel, 20.0, was * l.time),
                at([0.0; 3], l.vel, 20.0, k * l.time),
            );
            let sag = at([0.0; 3], l.vel, 20.0, mid)[1] - 0.5 * (a[1] + b[1]);
            assert!((0.0..0.25).contains(&sag), "{sag} m at {mid} s");
            was = k;
        }
        assert_eq!(was, 1.0);
        assert_eq!(chords(0.0, true), [1.0]);
        assert_eq!(chords(20.0, true).last(), Some(&1.0));
    }
}
