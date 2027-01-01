//! Aircraft: how they fly ([`fly`]). Who flies them is [`crate::pilots`], what
//! they shoot with [`crate::air_arms`].
//!
//! An aircraft has an [`Airframe`] (content), an [`Aloft`] and a
//! [`Pilot`](crate::Pilot), and no `NavAgent`: nav never sees it, and nothing
//! on the ground stands in its way. Its `Ground`, which the engine places every
//! unit by (its volume for the shots, its bones, its muzzle, and the client's
//! picture of it), is not the ground under it but the height it flies at,
//! level: `host(ground_fixed)` samples the ground there each tick, and [`fly`],
//! next, keeps that in [`Aloft::ground`] and writes the height in its place. So
//! an aircraft's `Ground.y` is its middle's height, where a unit's is its
//! foot's ([`middle`]).
//!
//! * **A jet** flies by its wings. Lift is along its own up, as much as its
//!   speed gives (one weight at `stall`, by the square of the speed) and its
//!   wings stand (`load`); to turn it rolls until its up points into the turn,
//!   at `roll` radians a second, and pulls. Its engine pushes along its nose
//!   with at most `thrust`; the air holds it back by the square of its speed (as
//!   much as the engine pushes at `top`) and by the square of the lift
//!   ([`INDUCED`]), so a hard turn costs speed and a slow jet turns wide, or
//!   falls through.
//! * **A gunship** hangs from its rotors: they push along its own up, so it
//!   leans where it wants to go, by at most what `thrust` asks for, and leans
//!   back to stop. It turns about up as it likes, whichever way it goes.
//! * **One that is killed** falls ([`aloft::FALLS`]): a jet rolls on along a
//!   curve that bends down, a gunship spins about its mast. What is shot at it
//!   hits it as before. Where it meets the
//!   ground it digs its crater and is [`aloft::DOWN`]; its death script
//!   ([`crate::air_script`]) has the rest.
//!
//! All of it is integrated at the tick's rate from what the pilot asks for,
//! with nothing random in it.

use crate::flight::water_at;
use crate::{Airframe, Aloft, Match, Pilot, START_TICKS, airframe, aloft, crater, crater_percent, rally_point};
use ae_sdk::aim::Orientation;
use ae_sdk::anim::math::{Vec3, add, axis_angle, cross, dot, len, mat3_rotation, norm, qconj, qmul, qnorm, scale, sub};
use ae_sdk::life::Dying;
use ae_sdk::nav::{Body, Ground, Position, Team, TerrainCrater};
use ae_sdk::spatial::{VOLUME_WHILE_DYING, Volume};
use ae_sdk::{Entity, Run, emit, system};

/// One weight, metres a second squared.
pub const G: f32 = 9.81;
/// What lift costs a jet: metres a second squared for one weight at 60 m/s, by
/// the square of the lift and the inverse square of the speed.
pub const INDUCED: f32 = 0.5;
/// How fast a jet's roll changes, radians a second squared, and how fast it
/// closes what it is off by, a second.
const ROLL_ACCEL: f32 = 14.0;
const ROLL_GAIN: f32 = 4.5;
/// How fast a jet's path turns onto where it is to go, a second.
const TURN_GAIN: f32 = 2.4;
/// A dive less steep than this under its path, radians, is flown right way up,
/// by easing off rather than by rolling over.
const EASY: f32 = 0.6;
/// What a jet's brakes take off, metres a second squared.
const BRAKE: f32 = 7.0;
/// How far a jet's nose stands over its path at most, radians.
const ALPHA: f32 = 0.22;
/// How a gunship's rotors follow what its pilot asks for: the velocity and the
/// attitude it closes a second, how fast its turn changes, and what the air
/// takes off its speed a second.
const HOVER_GAIN: f32 = 1.5;
const LEAN_GAIN: f32 = 4.5;
const LEAN_RATE: f32 = 1.6;
const LEAN_ACCEL: f32 = 7.0;
const ROTOR_DRAG: f32 = 0.12;
/// What pulls one down that was shot, metres a second squared: more than its
/// weight, for true falls look slow from the height the game is seen from.
const FALL: f32 = 2.0 * G;
/// No aircraft moves further in a tick than the engine takes for a move
/// (`host(spatial)`: 4 m along an axis at 30 ticks a second), metres a second.
const FASTEST: f32 = 118.0;
/// How near the ground one that lives gets at most, metres.
const LOWEST: f32 = 5.0;
/// How near the edge of the map one gets, metres.
const EDGE: f32 = 4.0;
/// How hard one that falls is turned along the edge of the map, metres a second
/// squared.
const TURNED_IN: f32 = 45.0;
const UP: Vec3 = [0.0, 1.0, 0.0];

/// Whether `e` flies.
pub fn flies(run: &Run, e: Entity) -> bool {
    run.get_of::<Aloft>(e).is_some()
}

/// Whether `e` is an aircraft that was shot down and has not met the ground yet.
pub fn is_falling(run: &Run, e: Entity) -> bool {
    run.get_of::<Aloft>(e).is_some_and(|a| a.state == aloft::FALLS)
}

/// The height of the middle of `e`, whose `Ground` is at `y`: over its foot by
/// its radius, or for what flies just there.
pub fn middle(run: &Run, e: Entity, y: f32, radius: f32) -> f32 {
    if flies(run, e) { y } else { y + radius }
}

/// The way `o` has its nose and its up.
pub fn axes(o: &Orientation) -> (Vec3, Vec3) {
    (o.to_world([1.0, 0.0, 0.0]), o.to_world(UP))
}

/// The orientation with its nose along `nose` and its up as near `up` as that
/// lets it (neither zero, nor one along the other).
fn facing(nose: Vec3, up: Vec3) -> Orientation {
    let f = norm(nose);
    let u = across(up, f);
    let r = cross(f, u);
    Orientation {
        rot: mat3_rotation(&[f[0], u[0], r[0], f[1], u[1], r[1], f[2], u[2], r[2]]),
    }
}

/// The part of `v` across the unit vector `along`, one long; some way across it
/// if there is none.
fn across(v: Vec3, along: Vec3) -> Vec3 {
    let a = sub(v, scale(along, dot(v, along)));
    if dot(a, a) > 1e-6 {
        return norm(a);
    }
    let other = if along[1].abs() < 0.9 { UP } else { [1.0, 0.0, 0.0] };
    norm(sub(other, scale(along, dot(other, along))))
}

/// `v` turned about the unit vector `axis` by `angle`.
fn turned(v: Vec3, axis: Vec3, angle: f32) -> Vec3 {
    ae_sdk::anim::math::qrot(axis_angle(axis, angle), v)
}

/// The most a jet lifts at `v` metres a second, metres a second squared.
pub fn lift_at(f: &Airframe, v: f32) -> f32 {
    let s = v / f.stall.max(1.0);
    G * (s * s).min(f.load)
}

/// A jet's tick of `h` seconds, `speed` and `want` what its pilot asks for:
/// its new velocity and orientation, its roll and its pull.
fn jet(f: &Airframe, a: &mut Aloft, o: &mut Orientation, want: Vec3, speed: f32, h: f32) {
    let v = len(a.vel).max(1.0);
    let dir = scale(a.vel, 1.0 / v);
    let up = across(axes(o).1, dir);
    let most = lift_at(f, v);
    // What it is off by, in heading and in climb: apart, so that a turn on the
    // level stays there however far round it is.
    let flat = |d: Vec3| ae_sdk::math::sqrt(d[0] * d[0] + d[2] * d[2]);
    let (level, asked) = (flat(dir).max(0.05), flat(want));
    let round = ae_sdk::math::atan2(dir[0] * want[2] - dir[2] * want[0], dir[0] * want[0] + dir[2] * want[2]);
    let climb = ae_sdk::math::atan2(want[1], asked) - ae_sdk::math::atan2(dir[1], level);
    let right = [-dir[2] / level, 0.0, dir[0] / level];
    let over = cross(right, dir);
    // Its height comes first, the turn has what lift is left.
    let rise = (climb * TURN_GAIN * v + G * level).clamp(-0.8 * most, 0.8 * most);
    let rest = ae_sdk::math::sqrt((most * most - rise * rise).max(0.0));
    let turn = (round * TURN_GAIN * v * level).clamp(-rest, rest);
    // Right way up, unless it is to dive hard: down by easing off.
    let rise = if climb > -EASY { rise.max(0.25 * G) } else { rise };
    let pull = add(scale(over, rise), scale(right, turn));
    // It rolls its up onto that.
    let to = across(pull, dir);
    let off = ae_sdk::math::atan2(dot(cross(up, to), dir), dot(up, to));
    let rate = (off * ROLL_GAIN).clamp(-f.roll, f.roll);
    a.spin[0] += (rate - a.spin[0]).clamp(-ROLL_ACCEL * h, ROLL_ACCEL * h);
    let up = across(turned(up, dir, a.spin[0] * h), dir);
    let lift = dot(pull, up).clamp(-G, most);
    a.pull = lift / G;
    push(f, a, dir, up, lift, speed, h);
    *o = nose(f, a, up, lift);
}

/// A jet's forces over `h` seconds: `lift` along `up`, its engine along `dir`
/// for `speed` (0: it is dead), what holds it back, and its weight.
fn push(f: &Airframe, a: &mut Aloft, dir: Vec3, up: Vec3, lift: f32, speed: f32, h: f32) {
    let v = len(a.vel).max(1.0);
    let (air, load, slow) = (v / f.top, lift / G, 60.0 / v);
    let drag = f.thrust * air * air + INDUCED * load * load * slow * slow;
    let engine = match speed > 0.0 {
        true => (drag + G * dir[1] + 1.5 * (speed - v)).clamp(0.0, f.thrust),
        false => 0.0,
    };
    let brake = if speed > 0.0 && v > speed + 4.0 { BRAKE } else { 0.0 };
    let along = engine - drag - brake;
    let force = add(add(scale(up, lift), scale(dir, along)), [0.0, -G, 0.0]);
    a.vel = add(a.vel, scale(force, h));
}

/// How a jet points: its nose over its path by what its wings pull.
fn nose(f: &Airframe, a: &Aloft, up: Vec3, lift: f32) -> Orientation {
    let v = len(a.vel).max(1.0);
    let dir = scale(a.vel, 1.0 / v);
    let up = across(up, dir);
    // The lift one weight takes at `stall` is all its wings give.
    let share = lift / (G * (v / f.stall.max(1.0)) * (v / f.stall.max(1.0))).max(1e-3);
    let alpha = ALPHA * share.clamp(-0.5, 1.0);
    let (sin, cos) = (ae_sdk::math::sin(alpha), ae_sdk::math::cos(alpha));
    facing(
        add(scale(dir, cos), scale(up, sin)),
        sub(scale(up, cos), scale(dir, sin)),
    )
}

/// A gunship's tick of `h` seconds: toward velocity `want`, looking along
/// `face` (nav x, y).
fn gunship(f: &Airframe, a: &mut Aloft, o: &mut Orientation, want: Vec3, face: [f32; 2], h: f32) {
    let ask = scale(sub(want, a.vel), HOVER_GAIN);
    let flat = ae_sdk::math::sqrt(ask[0] * ask[0] + ask[2] * ask[2]);
    let k = if flat > f.thrust { f.thrust / flat } else { 1.0 };
    let drag = scale(a.vel, ROTOR_DRAG);
    // What its rotors are to push with.
    let push = [
        ask[0] * k + drag[0],
        G + ask[1].clamp(-0.6 * G, 0.8 * G) + drag[1],
        ask[2] * k + drag[2],
    ];
    let mast = norm(push);
    let to = facing([face[0], 0.0, face[1]], UP);
    // Its nose as `face` says, then the mast leant over.
    let lean = qnorm([mast[2], 0.0, -mast[0], 1.0 + mast[1]]);
    let to = qnorm(qmul(lean, to.rot));
    let mut off = qmul(to, qconj(o.rot));
    if off[3] < 0.0 {
        off = off.map(|c| -c);
    }
    // Twice the vector part: the turn left, as long as it is small.
    let left = [2.0 * off[0], 2.0 * off[1], 2.0 * off[2]];
    let rate = [
        (left[0] * LEAN_GAIN).clamp(-LEAN_RATE, LEAN_RATE),
        (left[1] * LEAN_GAIN).clamp(-f.roll, f.roll),
        (left[2] * LEAN_GAIN).clamp(-LEAN_RATE, LEAN_RATE),
    ];
    for (s, r) in a.spin.iter_mut().zip(rate) {
        *s += (r - *s).clamp(-LEAN_ACCEL * h, LEAN_ACCEL * h);
    }
    *o = spun(*o, a.spin, h);
    let up = axes(o).1;
    // They push along the mast as it is, enough to hold it up.
    let lift = (push[1] / up[1].max(0.5)).clamp(0.0, 2.2 * G);
    a.pull = lift / G;
    let force = sub(scale(up, lift), add(drag, [0.0, G, 0.0]));
    a.vel = add(a.vel, scale(force, h));
}

/// `o` turned on with `spin` (radians a second, about the world's axes) for `h`
/// seconds.
fn spun(o: Orientation, spin: Vec3, h: f32) -> Orientation {
    let rate = len(spin);
    if rate < 1e-4 {
        return o;
    }
    let by = axis_angle(scale(spin, 1.0 / rate), rate * h);
    Orientation {
        rot: qnorm(qmul(by, o.rot)),
    }
}

/// A fall's tick of `h` seconds.
fn falls(f: &Airframe, a: &mut Aloft, o: &mut Orientation, h: f32) {
    if f.kind == airframe::JET {
        let v = len(a.vel).max(1.0);
        let dir = scale(a.vel, 1.0 / v);
        let up = turned(across(axes(o).1, dir), dir, a.spin[0] * h);
        // Its wings still pull a little: its path curls as it rolls.
        let lift = (0.5 * lift_at(f, v)).min(0.8 * G);
        push(f, a, dir, up, lift, 0.0, h);
        a.vel[1] -= (FALL - G) * h;
        *o = nose(f, a, up, 0.0);
    } else {
        *o = spun(*o, a.spin, h);
        // The mast wobbles further off as it goes round.
        let nose = axes(o).0;
        let lean = 0.35 * a.spin[1].signum();
        *o = spun(*o, scale(nose, lean), h);
        let force = sub([0.0, -FALL, 0.0], scale(a.vel, 4.0 * ROTOR_DRAG));
        a.vel = add(a.vel, scale(force, h));
    }
}

/// The velocity `vel` of one that falls at `at` (nav x, y), its way out of the
/// map bent along the edge: it comes down on the map without a wall to stop it.
/// `edge`: how far the map goes.
fn kept_in(vel: Vec3, at: [f32; 2], edge: [f32; 2]) -> Vec3 {
    let mut v = [vel[0], vel[2]];
    for (k, far) in edge.into_iter().enumerate() {
        let room = if v[k] < 0.0 { at[k] } else { far - at[k] } - 2.0 * EDGE;
        // The most it can go out with and still be turned within that.
        let most = ae_sdk::math::sqrt(2.0 * TURNED_IN * room.max(0.0));
        let out = v[k].abs();
        if out <= most {
            continue;
        }
        v[k] = most.copysign(v[k]);
        // What it loses, half of it goes along the edge.
        let along = &mut v[1 - k];
        let more = ae_sdk::math::sqrt(*along * *along + 0.5 * (out * out - most * most));
        // The way it goes already, or, straight at the edge, to where there is more room.
        let way = if along.abs() > 1.0 {
            *along
        } else {
            0.5 * edge[1 - k] - at[1 - k]
        };
        *along = more.copysign(way);
    }
    [v[0], vel[1], v[1]]
}

/// Every aircraft's flight, dying ones' too: from what its pilot asked for in
/// the last tick, one step on. It writes what the rest of the tick goes by: its
/// `Position`, its `Body`'s velocity, its `Orientation`, and its height as its
/// `Ground` (after `host(ground_fixed)`, before the engine takes the volumes the
/// shots meet).
#[system(
    read(Airframe, Pilot, Team),
    write(Position, Body, Orientation, Ground, Aloft, Volume),
    get(Dying),
    single(Match),
    emits(TerrainCrater)
)]
pub fn fly(run: &Run) {
    let (frames, pilots, teams, ids) = (
        run.read::<Airframe>(),
        run.read::<Pilot>(),
        run.read::<Team>(),
        run.entities(),
    );
    let (positions, bodies, orientations, grounds, alofts, volumes) = (
        run.write::<Position>(),
        run.write::<Body>(),
        run.write::<Orientation>(),
        run.write::<Ground>(),
        run.write::<Aloft>(),
        run.write::<Volume>(),
    );
    let h = 1.0 / ae_sdk::tick_hz() as f32;
    for i in run.rows() {
        let (f, w, a) = (&frames[i], &pilots[i], &mut alofts[i]);
        let (p, b, o, g) = (&mut positions[i], &mut bodies[i], &mut orientations[i], &mut grounds[i]);
        if a.state == aloft::DOWN {
            continue;
        }
        // The ground as `host(ground_fixed)` has just sampled it, under last
        // tick's place.
        let (_, water) = water_at(p.x, p.y);
        let top = water.map_or(g.y, |s| s.max(g.y));
        a.ground = top;
        if a.height == 0.0 {
            // Just made: the armies' first ones are up already, those of a
            // factory come out of its roof.
            let ready = run.tick() < START_TICKS;
            let way = run
                .single::<Match>()
                .and_then(|m| rally_point(m, teams[i].ally))
                .map_or([1.0, 0.0], |(x, y)| [x - p.x, y - p.y]);
            *o = Orientation::along(way[0], way[1]);
            let nose = axes(o).0;
            a.height = top + if ready { f.altitude } else { 2.0 * b.radius + 12.0 };
            a.vel = match (f.kind, ready) {
                (airframe::JET, true) => scale(nose, f.cruise),
                (airframe::JET, false) => add(scale(nose, 1.3 * f.stall), [0.0, 0.5 * f.stall, 0.0]),
                _ => [0.0; 3],
            };
        } else {
            if a.state == aloft::FLIES && run.get_of::<Dying>(ids[i]).is_some() {
                a.state = aloft::FALLS;
                // Shots still meet it.
                volumes[i].shape |= VOLUME_WHILE_DYING;
                let bits = ae_sdk::weapons::shot_hash(ids[i], 0, 0, 0);
                let way = if bits & 1 == 0 { 1.0 } else { -1.0 };
                let fast = 1.0 + (bits >> 8 & 0xFF) as f32 / 255.0;
                a.spin = match f.kind {
                    airframe::JET => [way * 2.0 * fast, 0.0, 0.0],
                    _ => [0.0, way * 3.0 * fast, 0.0],
                };
            }
            match (a.state, f.kind) {
                (aloft::FALLS, _) => {
                    falls(f, a, o, h);
                    if w.edge != [0.0; 2] {
                        a.vel = kept_in(a.vel, [p.x, p.y], w.edge);
                    }
                }
                (_, airframe::JET) if w.speed > 0.0 => jet(f, a, o, w.want, w.speed, h),
                (_, airframe::JET) => {
                    let ahead = norm([a.vel[0], 0.0, a.vel[2]]);
                    jet(f, a, o, ahead, f.cruise, h)
                }
                _ if w.face != [0.0; 2] => gunship(f, a, o, w.want, w.face, h),
                _ => {
                    let nose = axes(o).0;
                    gunship(f, a, o, [0.0; 3], [nose[0], nose[2]], h)
                }
            }
            let v = len(a.vel);
            if v > FASTEST {
                a.vel = scale(a.vel, FASTEST / v);
            }
            p.x += a.vel[0] * h;
            p.y += a.vel[2] * h;
            a.height += a.vel[1] * h;
            if w.edge != [0.0; 2] {
                p.x = p.x.clamp(EDGE, w.edge[0] - EDGE);
                p.y = p.y.clamp(EDGE, w.edge[1] - EDGE);
            }
        }
        if a.state == aloft::FALLS && a.height <= top + 0.4 * b.radius {
            // Its `Ground` is the ground again: what is left of it lies there.
            a.state = aloft::DOWN;
            (a.vel, a.spin, a.height) = ([0.0; 3], [0.0; 3], top);
            (b.vx, b.vy) = (0.0, 0.0);
            if water.is_none() {
                emit(&crater(*p, *b, crater_percent(run.param2())));
            }
            continue;
        }
        if a.state == aloft::FLIES && a.height < top + LOWEST {
            a.height = top + LOWEST;
            a.vel[1] = a.vel[1].max(0.0);
        }
        (b.vx, b.vy) = (a.vel[0], a.vel[2]);
        *g = Ground {
            y: a.height,
            nx: 0.0,
            nz: 0.0,
        };
    }
}
