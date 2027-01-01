//! Beams that are on ([`beams`]): a row each ([`Beam`], [`BeamLine`]) that
//! `fire` spawns when a slot's beam comes on and that is gone when it goes off.
//! Whether it is on is its shooter's slot's to say (`Arms::beam_on`): `fire`
//! keeps it on by firing again.

use crate::{
    Aloft, Beam, BeamAim, BeamLine, NameCache, SHOT_REACH, SURFACE_BACKOFF, crater_percent, data, dot3, go_off,
    impact_crater, muzzle, sub3,
};
use ae_sdk::aim::{Orientation, Weapons};
use ae_sdk::anim::{BoneAnim, BoneId, Layers};
use ae_sdk::life::Dying;
use ae_sdk::nav::{Body, Ground, Position, TerrainCrater};
use ae_sdk::spatial::{HIT_GROUND, HIT_NONE, HIT_UNIT, Ray, RayHit};
use ae_sdk::weapons::{Arms, Explosion, collide, medium, target};
use ae_sdk::{Run, despawn, emit, shots, system};

/// How long a beam digs in one place before the ground gives way there,
/// seconds (sooner if it burns elsewhere or goes off, later if that is not
/// yet [`LEAST_DIG`]).
pub const DIG_FOR: f32 = 1.0;
/// The shallowest crater a beam leaves, metres: the ground's own step. One
/// that only passes over digs nothing.
pub const LEAST_DIG: f32 = 0.1;

/// Each beam that is on, from its shooter's side ([`BeamAim`]): where its
/// slot's muzzle is now and what the slot aims at. A dying unit's get none. One
/// whose muzzle has come where it cannot start ([`data::WeaponDef::fires_from`])
/// goes off.
#[system(
    write(Arms),
    read(Weapons, Layers, Orientation, Position, Body, Ground),
    get(BoneId, BoneAnim),
    emits(BeamAim),
    without(Dying)
)]
pub fn beam_aims(run: &Run) {
    let (arms, ids, tick) = (run.write::<Arms>(), run.entities(), run.tick());
    let mut cache = NameCache::new();
    for i in run.rows() {
        let a = &mut arms[i];
        for s in 0..a.count as usize {
            if !a.beam_on(s, tick) {
                continue;
            }
            let from = muzzle(
                &mut cache,
                ids[i],
                run.read::<Layers>()[i].model,
                run.read::<Weapons>()[i].fire_from[s],
                tick,
                &run.read::<Position>()[i],
                &run.read::<Body>()[i],
                &run.read::<Orientation>()[i],
                &run.read::<Ground>()[i],
            );
            if !data::weapon(a.weapon[s]).fires_from(from.world) {
                a.beam_off(s);
                continue;
            }
            emit(&BeamAim {
                owner: ids[i],
                born: a.beam_from[s],
                slot: s as u32,
                aims: (a.target_kind[s] != target::NONE) as u32,
                range: data::reach(a, s),
                factor: a.damage[s],
                from: from.world,
                point: a.point(s),
            });
        }
    }
}

/// Each beam that is on: from its slot's muzzle as it is now, turned toward
/// the slot's target point by at most its weapon's `sweep` (with no target it
/// stays as it points), to the first thing it meets within its range, where
/// its tick's share of the damage goes off as an [`Explosion`]
/// (`Explosion::beam`). Its direction is its own, not its gun's: a gun turns
/// in steps and only nearly at its target (`AIM_COS`), off by a unit's width
/// far away. On dry ground it digs: what it digs within half its crater's
/// radius adds up to one crater, dug when it burns the ground elsewhere, goes
/// off, or after [`DIG_FOR`]. One its slot sends no [`BeamAim`] for (it is off, or its
/// shooter is dying or gone) is despawned.
#[system(
    serial,
    write(Beam, BeamLine),
    get(Position, Ground, Aloft),
    reads_events(BeamAim),
    emits(Explosion, TerrainCrater)
)]
pub fn beams(run: &Run) {
    let (all, lines, ids) = (run.write::<Beam>(), run.write::<BeamLine>(), run.entities());
    let (tick, h) = (run.tick(), 1.0 / ae_sdk::tick_hz() as f32);
    let percent = crater_percent(run.param2());
    let aims = run.events::<BeamAim>();
    let mut order: Vec<(u64, u32, usize)> = aims.iter().enumerate().map(|(k, a)| (a.owner.0, a.slot, k)).collect();
    order.sort_unstable();
    let (mut on, mut rays): (Vec<usize>, Vec<Ray>) = (Vec::new(), Vec::new());
    for i in run.rows() {
        let b = &mut all[i];
        let aim = order
            .binary_search_by_key(&(b.owner.0, b.slot), |o| (o.0, o.1))
            .ok()
            .map(|k| &aims[order[k].2])
            .filter(|a| a.born == b.born);
        let Some(&BeamAim {
            from,
            point,
            aims,
            range,
            factor,
            ..
        }) = aim
        else {
            dig(b, percent);
            despawn(ids[i]);
            continue;
        };
        // An upgrade reaches a beam that is on.
        if factor != b.factor && b.factor > 0.0 {
            b.damage = data::scaled(b.damage, factor / b.factor);
            b.factor = factor;
        }
        let mut length = range;
        if aims != 0 {
            let d = sub3(point, from);
            b.dir = shots::steer(b.dir, d, sweep(b) * h, 1.0);
            length = length.max(SHOT_REACH * ae_sdk::math::sqrt(dot3(d, d)));
        }
        on.push(i);
        rays.push(Ray {
            from,
            to: [0, 1, 2].map(|c| from[c] + b.dir[c] * length),
            skip: b.owner,
            flags: b.flags & collide::ALL,
            ally: b.ally,
        });
    }
    if rays.is_empty() {
        return;
    }
    let mut hits = vec![RayHit::default(); rays.len()];
    ae_sdk::spatial::rays(&rays, &mut hits);
    for ((i, ray), hit) in on.into_iter().zip(&rays).zip(&hits) {
        let b = &mut all[i];
        let to = if hit.kind == HIT_NONE { ray.to } else { hit.point };
        lines[i] = BeamLine { from: ray.from, to };
        b.hit = hit.kind;
        if hit.kind == HIT_NONE {
            continue;
        }
        let on_unit = hit.kind == HIT_UNIT;
        let mut x = Explosion {
            owner: b.owner,
            // A unit or a rock (the ground is no entity).
            direct: hit.entity,
            weapon: b.weapon,
            // Just short of the ground or the water, as a shot's.
            point: match on_unit {
                true => to,
                false => [0, 1, 2].map(|c| to[c] - b.dir[c] * SURFACE_BACKOFF),
            },
            radius: b.radius,
            edge: b.edge,
            impulse: b.impulse,
            damage: b.damage,
            ally: b.ally,
            slot: b.slot,
            handled: b.handled,
            flags: b.flags,
            medium: medium::GROUND,
            hit: hit.kind,
            beam: (tick - b.born) as u32 + 1,
        };
        go_off(run, &mut x);
        let crater = data::weapon(b.weapon).explosion.crater;
        if let Some(c) = crater.filter(|_| x.hit == HIT_GROUND && x.medium == medium::GROUND && x.handled == 0) {
            let (dx, dy) = (x.point[0] - b.dug[0], x.point[2] - b.dug[1]);
            let near = 0.5 * c.radius;
            // A slow one goes on until what it dug shows.
            let left = dx * dx + dy * dy > near * near;
            if left || (b.dig >= DIG_FOR && c.depth * b.dig * percent as f32 / 100.0 >= LEAST_DIG) {
                dig(b, percent);
            }
            if b.dig == 0.0 {
                b.dug = [x.point[0], x.point[2]];
            }
            b.dig += h;
        }
    }
}

fn sweep(b: &Beam) -> f32 {
    data::weapon(b.weapon).beam.map_or(0.0, |b| b.sweep)
}

/// Dig what `b` has dug up since its last crater, if it shows.
fn dig(b: &mut Beam, percent: u32) {
    let seconds = core::mem::take(&mut b.dig);
    let Some(c) = data::weapon(b.weapon).explosion.crater else {
        return;
    };
    let c = data::CraterDef {
        depth: c.depth * seconds,
        rim: c.rim * seconds,
        ..c
    };
    if c.depth * percent as f32 / 100.0 >= LEAST_DIG {
        emit(&impact_crater(&c, b.dug[0], b.dug[1], 1.0, percent));
    }
}
