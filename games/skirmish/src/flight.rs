//! Shots on their way: what each will likely do ([`incoming`]), those that
//! steer ([`guide`]), what they change into or end in ([`impacts`]), and
//! those shot down ([`shoot_down`]). The engine's `host(shots)` moves them,
//! between [`guide`] and [`impacts`]; `fire` sends them off.

use crate::data::{self, Medium, OFF_SURFACE, Phase, WeaponDef};
use crate::{
    ALLIES, Aloft, Armor, DOOMED, Flying, Inbound, Incoming, Near, Presence, SKY, STRAY, SURE, SURFACE_BACKOFF, Seen,
    air, dot3, drift, effect, go_off, sub3,
};
use ae_sdk::life::Dying;
use ae_sdk::nav::{Body, CELL_SIZE, Ground, Position, start_ground, start_water};
use ae_sdk::shots::{self, RangeShape, SHOT_RADIUS, Shot, ShotImpact, ShotMotion};
use ae_sdk::spatial::{HIT_COVER, HIT_NONE, HIT_SHOT, HIT_UNIT, HIT_WATER};
use ae_sdk::weapons::{Explosion, amount, collide, domain, falloff, medium};
use ae_sdk::{Entity, Run, despawn, emit, fx, system};

/// Seconds a shot may fall once its fuel is out, or sink.
const SPENT: f32 = 60.0;
/// Metres above its bed a shot in the water keeps.
const OFF_BED: f32 = 2.0;
/// [`Shot::phase`] of a shot that ended this tick.
const OVER: u32 = u32::MAX;

/// The ground's height at `(x, y)` and the water's surface over it, as the
/// map starts, metres.
pub(crate) fn water_at(x: f32, y: f32) -> (f32, Option<f32>) {
    let cell = |v: f32| ae_sdk::math::floor(v / CELL_SIZE) as i32;
    let (top, depth) = (start_ground(cell(x), cell(y)), start_water(cell(x), cell(y)));
    ((top - depth) as f32 / 10.0, (depth > 0).then_some(top as f32 / 10.0))
}

/// Whether the map has no water at `(x, y)` as it starts.
pub fn dry(x: f32, y: f32) -> bool {
    let cell = |v: f32| ae_sdk::math::floor(v / CELL_SIZE) as i32;
    start_water(cell(x), cell(y)) <= 0
}

/// What a point is in: under the water's surface, or out of it.
pub fn medium_at(p: [f32; 3]) -> Medium {
    match water_at(p[0], p[2]).1 {
        Some(s) if p[1] < s => Medium::Water,
        _ => Medium::Air,
    }
}

/// How far out of the water a target's aim point must be, metres, to be
/// shot at from above it.
pub const WADE: f32 = 0.1;

/// Whether enough of a unit that reaches up to `top` is out of the water, its
/// surface at `surface`, to be shot at from above it.
pub fn stands_out(top: f32, surface: f32) -> bool {
    top > surface + 2.0 * WADE
}

/// Where a unit is (`ae_sdk::weapons::domain`): `floats` on the water, or how
/// far up it reaches, asked only in water.
pub fn domain_of(x: f32, y: f32, floats: bool, top: impl Fn() -> f32) -> u32 {
    match water_at(x, y).1 {
        Some(_) if floats => domain::SURFACE,
        Some(s) if !stands_out(top(), s) => domain::UNDERWATER,
        _ => domain::GROUND,
    }
}

/// The middle and the shape of the range a unit at `at` shoots within from its
/// muzzle at `pos`: that by which its targets are picked. What stands on the
/// ground picks units by how far they are along the ground (`acquire`): an
/// upright cylinder about it, taken for as high as it is wide. What `flies`
/// picks by how far they are from its gun (`air_acquire`), and a shot is picked
/// so too (`at_shot`): a sphere.
pub fn range_of(at: &Position, pos: [f32; 3], flies: bool, at_shot: bool) -> ([f32; 3], RangeShape) {
    let about = [at.x, pos[1], at.y];
    match (flies, at_shot) {
        (true, _) => (pos, RangeShape::Ellipsoid),
        (_, true) => (about, RangeShape::Ellipsoid),
        _ => (about, RangeShape::Cylinder),
    }
}

/// How many ticks `shot`, at `pos` with velocity `vel`, may need in phase `p`,
/// which steers or flies straight, to get out of its weapon's range the way it
/// is fired ([`shots::way_out`]): at its target, or straight on. The range has
/// the shape its target was picked by ([`range_of`]). No
/// less than to its target, which may be further off since it was fired, or
/// another by then ([`WeaponDef::retarget`]). One that steers may need more: for
/// a turn, and for the way to the height it keeps and back.
fn lasts(shot: &Shot, p: &Phase, pos: [f32; 3], vel: [f32; 3]) -> u64 {
    let now = ae_sdk::math::sqrt(dot3(vel, vel));
    let speed = if p.speed > 0.0 { p.speed } else { now.max(1.0) };
    let shape = RangeShape::of(shot.shape);
    let out = |dir: [f32; 3]| shots::way_out(shape, shot.reach, shot.reach, sub3(pos, shot.from), dir);
    let way = match p.turn_rate > 0.0 {
        true => {
            let to = sub3(shot.aim, pos);
            let cruise = if p.height > 0.0 {
                to[1].abs() + 2.0 * p.height
            } else {
                0.0
            };
            out(to).max(ae_sdk::math::sqrt(dot3(to, to))) + cruise + speed / p.turn_rate
        }
        false => out(vel),
    };
    // While it gains speed it falls behind one that has it from the start.
    let late = match p.accel > 0.0 {
        true => (speed - now).max(0.0) * (speed - now) / (2.0 * p.accel * speed),
        false => 0.0,
    };
    data::ticks(way / speed + late) + 1
}

/// Put `shot` (at `pos`, with velocity `vel`) into phase `k` of its weapon in
/// tick `tick`: the fields the phase decides.
pub fn enter(shot: &mut Shot, w: &WeaponDef, k: usize, tick: u64, pos: [f32; 3], vel: [f32; 3]) {
    let p = &w.phases[k];
    let steers = p.turn_rate > 0.0;
    let lasts = lasts(shot, p, pos, vel);
    shot.phase = k as u32;
    shot.gravity = if steers { 0.0 } else { p.gravity };
    shot.drag = p.drag;
    shot.fuse = p.fuse;
    shot.fuel = if steers { tick + lasts } else { 0 };
    shot.ends = tick
        + match (p.time, steers) {
            (0, true) if p.gravity > 0.0 => lasts + data::ticks(SPENT),
            (0, true) => lasts,
            // It lands, or has left the map and fallen past all ground.
            (0, false) if p.gravity > 0.0 && p.drag == 0.0 => {
                data::ticks(shots::fall_time(vel[1], p.gravity, pos[1] + SKY).min(600.0)) + 1
            }
            (0, false) if p.gravity == 0.0 && p.drag == 0.0 => lasts,
            (0, false) => data::ticks(SPENT),
            (time, _) => time,
        };
}

/// What each shot in flight will likely do to what it was fired at
/// ([`Incoming`]): its damage less the armour, times the chance it hits as
/// both fly and walk now ([`chance`]). And each shot that can be shot down,
/// as a target ([`Presence`], [`Flying`]); and each that steers at an
/// aircraft, for its pilot ([`Inbound`]).
#[system(
    serial,
    read(Shot, ShotMotion),
    get(Position, Ground, Body, Armor, ShotMotion, Aloft),
    emits(Incoming, Presence, Flying, Inbound)
)]
pub fn incoming(run: &Run) {
    let (all, motions, ids) = (run.read::<Shot>(), run.read::<ShotMotion>(), run.entities());
    let tick = run.tick();
    for i in run.rows() {
        let (shot, m, e) = (&all[i], &motions[i], all[i].target);
        if shot.health > 0 {
            emit(&Presence {
                entity: ids[i],
                ally: ALLIES + shot.ally,
                radius: 0.0,
                x: m.pos[0],
                y: m.pos[2],
                up: m.pos[1],
                hp: shot.health,
                domain: domain::PROJECTILE,
                reserved: 0,
            });
            emit(&Flying {
                shot: ids[i],
                pos: m.pos,
                vel: m.vel,
            });
        }
        if e == Entity(0) {
            continue;
        }
        let (at, walks, radius) = if let Some(t) = run.get_of::<ShotMotion>(e) {
            // What `host(shots)` takes for a hit.
            (t.pos, t.vel, shot.fuse.max(SHOT_RADIUS))
        } else if let (Some(p), Some(g), Some(b)) = (
            run.get_of::<Position>(e),
            run.get_of::<Ground>(e),
            run.get_of::<Body>(e),
        ) {
            if shot.fuel >= tick && air::flies(run, e) {
                emit(&Inbound {
                    target: e,
                    pos: m.pos,
                    vel: m.vel,
                });
            }
            (
                [p.x, air::middle(run, e, g.y, b.radius), p.y],
                drift(run, e, 1.0),
                b.radius,
            )
        } else {
            continue;
        };
        let to = sub3(at, m.pos);
        let reach = radius + 0.5 * shot.radius;
        let odds = match shot.fuel >= tick {
            true => homing(
                to,
                walks,
                m.vel,
                reach,
                &data::weapon(shot.weapon).phases[shot.phase as usize],
            ),
            false => chance(to, walks, m.vel, shot.gravity, reach),
        };
        if odds > 0.0 {
            let armor = run.get_of::<Armor>(e).map_or(0, |a| a.value);
            let damage = odds * shot.damage.saturating_sub(armor).max(1) as f32;
            // (One that can be shot down may never get there.)
            let certain = shot.fuel >= tick && odds >= SURE && shot.health == 0;
            emit(&Incoming {
                target: e,
                damage,
                sure: if certain { damage } else { 0.0 },
            });
        }
    }
}

/// How likely a shot that no longer steers hits a target `to` metres from it
/// that moves with velocity `walks`: by how far they pass each other if it
/// keeps on, and by how far it may stray from that meanwhile ([`STRAY`]),
/// against `reach`, the distance that still hurts it.
fn chance(to: [f32; 3], walks: [f32; 3], vel: [f32; 3], gravity: f32, reach: f32) -> f32 {
    let v = sub3(vel, walks);
    let across = v[0] * v[0] + v[2] * v[2];
    // Straight up or down, over it or not: by where it is now.
    let t = match across > 1.0 {
        true => ((to[0] * v[0] + to[2] * v[2]) / across).max(0.0),
        false => 0.0,
    };
    let up = match across > 1.0 {
        true => to[1] - (v[1] * t - 0.5 * gravity * (t * t)),
        false => 0.0,
    };
    let miss = [to[0] - v[0] * t, up, to[2] - v[2] * t];
    within(
        ae_sdk::math::sqrt(dot3(miss, miss)) + STRAY * t * ae_sdk::math::sqrt(dot3(walks, walks)),
        reach,
    )
}

/// [`chance`] of one that steers: it makes good what its target strays but
/// for the last moment, the time it takes to turn by a radian.
fn homing(to: [f32; 3], walks: [f32; 3], vel: [f32; 3], reach: f32, p: &Phase) -> f32 {
    let speed = ae_sdk::math::sqrt(dot3(vel, vel)).max(p.speed).max(1.0);
    let t = (ae_sdk::math::sqrt(dot3(to, to)) / speed).min(1.0 / p.turn_rate);
    within(STRAY * t * ae_sdk::math::sqrt(dot3(walks, walks)), reach)
}

fn within(off: f32, reach: f32) -> f32 {
    if off <= reach { 1.0 } else { reach / off }
}

/// Turn the shots that steer toward their targets: where each will be met
/// ([`shots::lead`]), by at most the phase's `turn_rate`, the speed toward the
/// phase's. With a `height` they fly level until a descent brings them down
/// on it. One whose target is gone takes the nearest enemy within its
/// weapon's `retarget` of where that was ([`Shot::aim`]), one that the shots
/// in flight will not kill first; with none it goes on after an aircraft that
/// falls, and else comes down on that place. Out of fuel it falls.
#[system(
    serial,
    write(Shot, ShotMotion),
    get(Position, Ground, Body, Dying, Aloft),
    reads_events(Seen, Flying)
)]
pub fn guide(run: &Run) {
    let (all, motions) = (run.write::<Shot>(), run.write::<ShotMotion>());
    let (near, flying) = (Near::new(run.events::<Seen>()), run.events::<Flying>());
    let (tick, h) = (run.tick(), 1.0 / ae_sdk::tick_hz() as f32);
    let place = |e: Entity, falling: bool| -> Option<([f32; 3], [f32; 3])> {
        if let Some(p) = run.get_of::<Position>(e) {
            let (g, b) = (run.get_of::<Ground>(e)?, run.get_of::<Body>(e)?);
            let there = run.get_of::<Dying>(e).is_none() || (falling && air::is_falling(run, e));
            return there.then(|| ([p.x, air::middle(run, e, g.y, b.radius), p.y], drift(run, e, 1.0)));
        }
        flying.iter().find(|f| f.shot == e).map(|f| (f.pos, f.vel))
    };
    for i in run.rows() {
        let (shot, m) = (&mut all[i], &mut motions[i]);
        if shot.fuel == 0 {
            continue;
        }
        let w = data::weapon(shot.weapon);
        let p = &w.phases[shot.phase as usize];
        if tick > shot.fuel {
            (shot.fuel, shot.gravity) = (0, p.gravity);
            continue;
        }
        let mut seen = match shot.target {
            Entity(0) => None,
            e => place(e, false),
        };
        if seen.is_none() && shot.target != Entity(0) && w.retarget > 0.0 {
            let fits = |s: &Seen| w.targets & s.domain != 0;
            let next = |skip: &dyn Fn(&Seen) -> bool| {
                near.nearest_enemy(shot.ally, shot.aim[0], shot.aim[2], w.retarget, |s| !fits(s) || skip(s))
            };
            if let Some((_, s)) = next(&|s| s.due >= DOOMED).or_else(|| next(&|_| false)) {
                shot.target = s.entity;
                seen = place(s.entity, false);
                // Which may be out of its weapon's range.
                if let Some((at, _)) = seen {
                    shot.aim = at;
                    let more = (tick + lasts(shot, p, m.pos, m.vel)).saturating_sub(shot.fuel);
                    shot.fuel += more;
                    if p.time == 0 {
                        shot.ends += more;
                    }
                }
            }
        }
        if seen.is_none() && shot.target != Entity(0) {
            seen = place(shot.target, true);
        }
        let walks = seen.map_or([0.0; 3], |(at, walks)| {
            shot.aim = at;
            walks
        });
        let speed = {
            let now = ae_sdk::math::sqrt(dot3(m.vel, m.vel));
            match p.speed {
                0.0 => now,
                to if p.accel == 0.0 => to,
                to => now + (to - now).clamp(-p.accel * h, p.accel * h),
            }
        };
        // A target that is gone leaves the ground it stood on: in the air
        // there, the shot would pass it and circle.
        let aim = match seen {
            None if shot.target != Entity(0) => {
                let [x, y, z] = shot.aim;
                [x, y.min(water_at(x, z).0 - 1.0), z]
            }
            _ => shot.aim,
        };
        let d = sub3(aim, m.pos);
        let mut to = shots::lead(d, walks, speed, 0.0, false).map_or(d, |l| l.0);
        level(p, m, speed, d, &mut to);
        m.vel = shots::steer(m.vel, to, p.turn_rate * h, speed);
    }
}

/// Where a shot in phase `p` heads for, `to` metres off (its target `d`),
/// with the height it keeps: level until it is as near its target as it is
/// above or below it, and its turn down.
fn level(p: &Phase, m: &ShotMotion, speed: f32, d: [f32; 3], to: &mut [f32; 3]) {
    let wet = p.medium == Medium::Water;
    let here = water_at(m.pos[0], m.pos[2]);
    let flat = ae_sdk::math::sqrt(d[0] * d[0] + d[2] * d[2]);
    if p.height > 0.0 && flat > d[1].abs() + speed / p.turn_rate {
        // A second ahead.
        let [ux, uz] = [to[0], to[2]].map(|c| c / ae_sdk::math::sqrt(to[0] * to[0] + to[2] * to[2]).max(1.0));
        let there = water_at(m.pos[0] + ux * speed, m.pos[2] + uz * speed);
        let want = match (wet, here.1) {
            (true, Some(s)) => (s - p.height).max(here.0.max(there.0) + OFF_BED),
            _ => {
                let top = |(ground, water): (f32, Option<f32>)| water.unwrap_or(ground).max(ground);
                top(here).max(top(there)).max(m.pos[1] + d[1]) + p.height
            }
        };
        *to = [ux * speed, want - m.pos[1], uz * speed];
    }
    // Never out of the water.
    if let (true, Some(s)) = (wet, here.1) {
        to[1] = to[1].min(s - OFF_SURFACE - m.pos[1]);
    }
}

/// The shots whose flight ended this tick ([`ShotImpact`], from
/// `host(shots)`): one whose phase ends so goes on in the next ([`enter`]);
/// the others go off where they met something, as an instant shot does (just
/// short of the ground or the water), or where the time of their last phase
/// ran out, and are gone; one that met nothing, or left the water with no
/// phase for the air, is only gone.
#[system(
    serial,
    write(Shot, ShotMotion),
    get(Position, Ground, Aloft),
    reads_events(ShotImpact),
    emits(Explosion)
)]
pub fn impacts(run: &Run) {
    let events = run.events::<ShotImpact>();
    if events.is_empty() {
        return;
    }
    let mut order: Vec<(u64, usize)> = events.iter().enumerate().map(|(k, i)| (i.shot.0, k)).collect();
    order.sort_unstable();
    let (all, motions, ids) = (run.write::<Shot>(), run.write::<ShotMotion>(), run.entities());
    let tick = run.tick();
    for r in run.rows() {
        let Ok(k) = order.binary_search_by_key(&ids[r].0, |o| o.0) else {
            continue;
        };
        let (i, shot, m) = (&events[order[k].1], &mut all[r], &mut motions[r]);
        let w = data::weapon(shot.weapon);
        let (n, now) = (shot.phase as usize, &w.phases[shot.phase as usize]);
        let timed = i.kind == HIT_NONE && now.time > 0 && tick >= shot.ends;
        if let Some(next) = w.phases.get(n + 1) {
            let crossed = i.kind == HIT_WATER && next.medium != now.medium;
            if crossed || (timed && next.medium == now.medium) {
                if crossed {
                    // Past the surface, or the next step meets it again.
                    let past = if next.medium == Medium::Water { -0.05 } else { 0.05 };
                    m.pos[1] = i.point[1] + past;
                }
                if next.speed > 0.0 && next.turn_rate == 0.0 {
                    m.vel = shots::steer(m.vel, m.vel, 0.0, next.speed);
                }
                enter(shot, w, n + 1, tick, m.pos, m.vel);
                continue;
            }
        }
        shot.phase = OVER;
        despawn(i.shot);
        if (i.kind == HIT_NONE && !timed) || (i.kind == HIT_WATER && now.medium == Medium::Water) {
            continue;
        }
        let mut point = i.point;
        if i.kind != HIT_UNIT {
            let v = ae_sdk::math::sqrt(dot3(i.vel, i.vel));
            if v > 0.0 {
                let k = SURFACE_BACKOFF / v;
                point = [0, 1, 2].map(|c| point[c] - i.vel[c] * k);
            }
        }
        go_off(
            run,
            &mut Explosion {
                owner: shot.owner,
                // A fuse went off beside what it met.
                direct: if matches!(i.kind, HIT_UNIT | HIT_SHOT | HIT_COVER) {
                    i.hit
                } else {
                    Entity(0)
                },
                weapon: shot.weapon,
                point,
                radius: shot.radius,
                edge: shot.edge,
                impulse: shot.impulse,
                damage: shot.damage,
                ally: shot.ally,
                slot: shot.slot,
                handled: shot.handled,
                flags: shot.flags,
                medium: medium::GROUND,
                hit: i.kind,
                beam: 0,
            },
        );
    }
}

/// The shots that can be shot down, hurt by the explosions at them
/// (`collide::PROJECTILE`): on one directly in full, else by the blast's
/// falloff. One with no health left is gone, with its weapon's effect in the
/// air and no harm done.
#[system(serial, write(Shot), read(ShotMotion), reads_events(Explosion))]
pub fn shoot_down(run: &Run) {
    let at_shots: Vec<&Explosion> = run
        .events::<Explosion>()
        .iter()
        .filter(|x| x.flags & collide::PROJECTILE != 0)
        .collect();
    if at_shots.is_empty() {
        return;
    }
    let (all, motions, ids) = (run.write::<Shot>(), run.read::<ShotMotion>(), run.entities());
    for i in run.rows() {
        let (shot, at) = (&mut all[i], motions[i].pos);
        if shot.health == 0 || shot.phase == OVER {
            continue;
        }
        let mut hurt = 0u32;
        for x in at_shots.iter().filter(|x| x.ally != shot.ally) {
            let off = sub3(at, x.point);
            let share = match x.direct == ids[i] {
                true => Some(1.0),
                false if x.radius > 0.0 => falloff(x.radius, x.edge, ae_sdk::math::sqrt(dot3(off, off))),
                false => None,
            };
            hurt = hurt.saturating_add(share.map_or(0, |s| amount(x.damage, s)));
        }
        if hurt < shot.health {
            shot.health -= hurt;
            continue;
        }
        shot.phase = OVER;
        despawn(ids[i]);
        if let Some(e) = data::weapon(shot.weapon).explosion.effect(medium::AIR) {
            let (ground, water) = water_at(at[0], at[2]);
            let up = (at[1] - water.unwrap_or(ground)).max(0.0);
            let seed = fx::seed(ids[i], run.tick(), e as u64, 0);
            effect::spawn(
                run.tick(),
                e,
                effect::At {
                    afloat: true,
                    air: true,
                    ..effect::At::new([at[0], up, at[2]], shot.radius.max(1.0), seed)
                },
            );
        }
    }
}
