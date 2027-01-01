//! What aircraft shoot with. A slot's guns are fixed to the airframe, but for a
//! turret's: each slot has a cone about the nose ([`Airframe::cone_0`]) and
//! shoots at what the pilot brings into it, or at anything else that is there
//! ([`air_acquire`]); `fire` does the rest, as for the units on the ground. A
//! weapon that drops ([`data::WeaponDef::drop`]) is let go of where it will fall
//! on what the pilot flies at ([`drop_bombs`]).

use crate::air::axes;
use crate::near::Near;
use crate::{
    Airframe, Aloft, DOOMED, NameCache, Pick, Pilot, Queue, Seen, ShotLook, aim_point, commands, data, effect, flight,
    pilot, sub3,
};
use ae_sdk::aim::{Orientation, Weapons, bone_world};
use ae_sdk::anim::math::{dot, len, scale};
use ae_sdk::anim::{self, BoneAnim, BoneId, Layers};
use ae_sdk::life::Dying;
use ae_sdk::nav::{Body, Ground, Position, Team};
use ae_sdk::shots::{Shot, ShotMotion};
use ae_sdk::weapons::{Arms, Attacked, SLOTS, Stance, domain, outcome, shot_hash, target};
use ae_sdk::{Entity, Run, Spawn, fx, system};

/// The most a bomb may be off to the side of its target as it is let go of,
/// metres.
const ASIDE: f32 = 14.0;

/// The bones an aircraft's weapons shoot from, by slot; two take turns.
fn mounts(model: u64) -> [[u16; 2]; SLOTS] {
    let bone = |name: &str| anim::bone(model, name);
    // A monster breathes it.
    let mouth = bone("Head").unwrap_or(0);
    let pair = |l: &str, r: &str| bone(l).zip(bone(r)).map(|(l, r)| [l, r]);
    let gun = [bone("Gun").unwrap_or(mouth); 2];
    match (pair("Rail.L", "Rail.R"), pair("Pod.L", "Pod.R")) {
        // A jet: its missiles, its cannon, its bombs.
        (Some(rails), _) => [rails, gun, [bone("Bay").unwrap_or(0); 2], gun],
        // A gunship: its turret, its rockets.
        (_, Some(pods)) => [gun, pods, gun, gun],
        _ => [gun; SLOTS],
    }
}

/// The cosine of the half-angle of slot `s`'s cone.
fn cone(f: &Airframe, s: usize) -> f32 {
    let degrees = [f.cone_0, f.cone_1, f.cone_2, 180.0][s];
    match degrees < 180.0 {
        true => ae_sdk::math::cos(degrees * (core::f32::consts::PI / 180.0)),
        false => -1.1,
    }
}

/// Each slot's target, every tick: the ground its aircraft is told to shoot at,
/// whom its pilot is after, whom it has, or the nearest, whichever first is
/// within its reach and its cone. Its aim is answered at once: the pilot points
/// the gun.
#[system(
    read(
        Airframe,
        Aloft,
        Pilot,
        Team,
        Position,
        Body,
        Orientation,
        Layers,
        Stance,
        Queue,
        Attacked
    ),
    write(Arms, Weapons),
    get(Position, Body, Layers, Orientation, Ground, Dying, BoneId, BoneAnim, Aloft),
    reads_events(Seen),
    without(Dying)
)]
pub fn air_acquire(run: &Run) {
    let (frames, alofts, pilots, teams, positions, bodies, orientations, layers, stances, queues, attacked, ids) = (
        run.read::<Airframe>(),
        run.read::<Aloft>(),
        run.read::<Pilot>(),
        run.read::<Team>(),
        run.read::<Position>(),
        run.read::<Body>(),
        run.read::<Orientation>(),
        run.read::<Layers>(),
        run.read::<Stance>(),
        run.read::<Queue>(),
        run.read::<Attacked>(),
        run.entities(),
    );
    let (arms, weapons) = (run.write::<Arms>(), run.write::<Weapons>());
    let near = Near::new(run.events::<Seen>());
    let tick = run.tick();
    let mut cache = NameCache::new();
    let mut models: Vec<(u64, [[u16; 2]; SLOTS])> = Vec::new();
    for i in run.rows() {
        let (a, w, me) = (&mut arms[i], &mut weapons[i], teams[i].ally);
        if alofts[i].height == 0.0 {
            continue;
        }
        let model = layers[i].model;
        let from = match models.iter().find(|m| m.0 == model) {
            Some(m) => m.1,
            None => {
                models.push((model, mounts(model)));
                mounts(model)
            }
        };
        let nose = axes(&orientations[i]).0;
        let there = Ground {
            y: alofts[i].height,
            nx: 0.0,
            nz: 0.0,
        };
        let told = commands::told_ground(&queues[i]);
        for s in 0..(a.count as usize).min(SLOTS) {
            let def = data::weapon(a.weapon[s]);
            // The mount whose turn it is.
            let bone = from[s][(a.shots[s] & 1) as usize];
            (w.aim_from[s], w.fire_from[s]) = (bone, bone);
            if def.drop {
                continue;
            }
            let r = data::reach_of(def, a.range[s]);
            let c = cone(&frames[i], s);
            let eye = bone_world(
                ids[i],
                model,
                bone,
                tick,
                &positions[i],
                &bodies[i],
                &orientations[i],
                &there,
            )
            .pos;
            let bears = |to: [f32; 3]| {
                let d = sub3(to, eye);
                let l = len(d);
                l <= r && dot(d, nose) >= c * l
            };
            let ground = told.filter(|&(x, y)| def.targets & commands::ground_domain(x, y) != 0);
            if let Some((x, y)) = ground {
                let (bed, water) = flight::water_at(x, y);
                let to = [x, water.unwrap_or(bed), y];
                if bears(to) {
                    a.set_point(s, to);
                    w.ask(s, sub3(to, eye));
                    w.set_aimed(s, w.asked[s]);
                    continue;
                }
            }
            let mut point = |p: &Seen| {
                let p = Pick {
                    entity: p.entity,
                    radius: p.radius,
                    x: p.x,
                    y: p.y,
                    due: p.due,
                };
                aim_point(run, &mut cache, &p, tick, false, || Some(eye[1]))
            };
            // Where its middle is, near enough to choose by.
            let about = |p: &Seen| [p.x, if p.domain == domain::AIR { p.up } else { p.up + p.radius }, p.y];
            let fits = |p: &Seen| {
                def.targets & p.domain != 0
                    && bears(about(p))
                    && match stances[i].fire {
                        Stance::AT_WILL => true,
                        Stance::RETURN => p.entity == attacked[i].by,
                        _ => false,
                    }
            };
            let of = |e: Entity| {
                let p = run.get_of::<Position>(e)?;
                near.find(me, e, p.x, p.y)
            };
            let prey = Some(pilots[i].prey).filter(|e| *e != Entity(0)).and_then(of);
            let has = (a.target_kind[s] == target::OBJECT).then_some(a.target[s]).and_then(of);
            // What the pilot is after, whatever the stance: they were told to.
            let chosen = prey
                .filter(|p| def.targets & p.domain != 0 && bears(about(p)) && p.sure < 1.0)
                .or_else(|| has.filter(|p| fits(p) && p.due < 1.0))
                .copied()
                .or_else(|| {
                    let at = positions[i];
                    near.nearest_spared(me, at.x, at.y, r, |p| !fits(p), |p| p.due >= DOOMED)
                });
            let Some(p) = chosen else {
                if a.target_kind[s] != target::NONE {
                    a.clear(s);
                }
                continue;
            };
            let to = point(&p);
            a.set_object(s, p.entity, to);
            w.ask(s, sub3(to, eye));
            w.set_aimed(s, w.asked[s]);
        }
        // The other slots wait for the first to have been raised (`fire`).
        if w.aimed[0] == 0 {
            w.ask(0, nose);
            w.set_aimed(0, w.asked[0]);
        }
    }
}

/// How long what is let go of `up` metres over the ground at `rise` metres a
/// second falls, at `gravity`, seconds.
pub fn falls_for(up: f32, rise: f32, gravity: f32) -> f32 {
    let g = gravity.max(0.1);
    (rise + ae_sdk::math::sqrt((rise * rise + 2.0 * g * up).max(0.0))) / g
}

/// The bombs, let go of one after the other so that the middle one falls on what
/// the pilot flies at.
#[system(
    read(Airframe, Aloft, Pilot, Team, Position, Body, Orientation, Layers, Queue),
    write(Arms),
    get(Position, Body, Ground, BoneId, BoneAnim),
    without(Dying)
)]
pub fn drop_bombs(run: &Run) {
    let (alofts, pilots, teams, positions, bodies, orientations, layers, queues, arms, ids) = (
        run.read::<Aloft>(),
        run.read::<Pilot>(),
        run.read::<Team>(),
        run.read::<Position>(),
        run.read::<Body>(),
        run.read::<Orientation>(),
        run.read::<Layers>(),
        run.read::<Queue>(),
        run.write::<Arms>(),
        run.entities(),
    );
    let tick = run.tick();
    for i in run.rows() {
        let (a, craft, mind) = (&mut arms[i], &alofts[i], &pilots[i]);
        for s in 0..(a.count as usize).min(SLOTS) {
            let w = data::weapon(a.weapon[s]);
            if !w.drop || a.cooldown[s] > 0 {
                continue;
            }
            let gravity = w.phases[0].gravity;
            // One begun goes on to its end.
            let begun = !a.shots[s].is_multiple_of(w.salvo);
            // What it is at: the middle, how it moves, and the ground there.
            let at = match (mind.prey, commands::told_ground(&queues[i])) {
                (Entity(0), Some((x, y))) => Some(([x, y], [0.0; 2], mind.floor, 0.0)),
                (Entity(0), None) => None,
                (e, _) => run.get_of::<Position>(e).map(|p| {
                    let b = run.get_of::<Body>(e);
                    let (v, r) = b.map_or(([0.0; 2], 0.0), |b| ([b.vx, b.vy], b.radius));
                    ([p.x, p.y], v, run.get_of::<Ground>(e).map_or(mind.floor, |g| g.y), r)
                }),
            };
            if !begun {
                let Some((to, walks, ground, wide)) = at.filter(|_| mind.mode == pilot::BOMB) else {
                    continue;
                };
                let t = falls_for(craft.height - ground, craft.vel[1], gravity);
                let v = [craft.vel[0], craft.vel[2]];
                let fast = ae_sdk::math::sqrt(v[0] * v[0] + v[1] * v[1]).max(1.0);
                let way = [v[0] / fast, v[1] / fast];
                let off = [
                    to[0] + walks[0] * t - (positions[i].x + v[0] * t),
                    to[1] + walks[1] * t - (positions[i].y + v[1] * t),
                ];
                // Half of the stick falls short of it.
                let half = 0.5 * fast * ((w.salvo - 1) * w.gap) as f32 / ae_sdk::tick_hz() as f32;
                let (ahead, aside) = (off[0] * way[0] + off[1] * way[1], off[0] * way[1] - off[1] * way[0]);
                if ahead > half || ahead < -half - fast * 0.2 || aside.abs() > ASIDE + wide {
                    continue;
                }
            }
            let model = layers[i].model;
            let bay = mounts(model)[s][0];
            let level = Ground {
                y: craft.height,
                nx: 0.0,
                nz: 0.0,
            };
            let (p, b, o) = (&positions[i], &bodies[i], &orientations[i]);
            let pos = bone_world(ids[i], model, bay, tick, p, b, o, &level).pos;
            // Each a little its own way, pushed clear of the wing.
            let bits = shot_hash(ids[i], tick, s as u32, 0);
            let stray = |k: u32| ((bits >> k & 0xFF) as f32 / 128.0 - 1.0) * 1.2;
            let down = scale(axes(o).1, -2.0);
            let vel = [
                craft.vel[0] + down[0] + stray(0),
                craft.vel[1] + down[1],
                craft.vel[2] + down[2] + stray(8),
            ];
            let mut shot = Shot {
                owner: ids[i],
                target: mind.prey,
                weapon: a.weapon[s],
                born: tick,
                damage: data::scaled(w.damage, a.damage[s]),
                ally: teams[i].ally,
                slot: s as u32,
                flags: w.collide,
                radius: w.explosion.radius,
                edge: w.explosion.edge,
                impulse: w.explosion.impulse,
                handled: w.explosion.handled as u32,
                health: w.health,
                aim: at.map_or(pos, |(to, _, ground, _)| [to[0], ground, to[1]]),
                ..Shot::default()
            };
            flight::enter(&mut shot, w, 0, tick, pos, vel);
            Spawn::new()
                .with(&shot)
                .with(&ShotMotion { pos, vel })
                .with(&ShotLook {
                    launch: w.fire.unwrap_or(u32::MAX),
                })
                .submit();
            a.shots[s] = a.shots[s].wrapping_add(1);
            a.cooldown[s] = data::next_shot(w, a.shots[s], data::scaled(w.reload, a.reload[s]));
            a.outcome[s] = outcome::FLYING;
            if let Some(effect) = w.fire {
                let over = [pos[0], pos[1] - craft.ground, pos[2]];
                let local = fx::local(p, o, [pos[0], pos[1] - craft.height, pos[2]]);
                let seed = fx::seed(ids[i], tick, effect as u64 | (s as u64) << 32, bay);
                let at = effect::At {
                    dir: scale(axes(o).1, -1.0),
                    ..effect::At::new(over, b.radius, seed).on(ids[i], local)
                };
                effect::spawn(tick, effect, at);
            }
        }
    }
}
