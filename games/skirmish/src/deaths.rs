//! What units do when they are killed: the death scripts, one a kind of
//! body, by the name their def gives (`Death::script`; [`death`]).
//!
//! A death script knows what killed its unit ([`Blow`]: the weapon, how, how
//! much more damage than was needed, and which way) and says what is left of
//! it ([`leave`]):
//! * [`machine`]: a blast that did far more than was needed blows it apart
//!   where it stands: no clip plays, and its wreck flies apart as it comes.
//!   Else it falls ([`fall`]).
//! * [`beast`]: such a blast leaves the heap of its corpse, where there is one.
//!   Else it falls.
//! * [`air_script::dies`]: an aircraft falls out of the sky, or bursts in it.
//! * [`building_dies`]: blasts go off all over it, then it is its wreck.

use crate::wrecks::{self, How};
use crate::{
    APART, BLOW_BLAST, Blow, CAP_MS, Death, Factory, LIE_MS, Names, RELEASE_MS, Remains, Rig, SHOOT_LAYER, Upright,
    WRECK_SMOKE, air_script, crossfade, data, effect, explode, flight, gait, names_of, untilted,
};
use ae_sdk::aim::Orientation;
use ae_sdk::anim::Layers;
use ae_sdk::life::Fate;
use ae_sdk::nav::{Body, Ground, Obstacle, Position, Team};
use ae_sdk::script::{self, Callins, Script, Unit, with_death};
use ae_sdk::spatial::HIT_NONE;
use ae_sdk::weapons::{Explosion, medium};
use ae_sdk::{Entity, Run, emit, system};
use core::ops::Range;

/// The scripts' names in the defs.
const MACHINE: u64 = ae_sdk::abi::name_id("machine");
const BEAST: u64 = ae_sdk::abi::name_id("beast");
const BUILDING: u64 = ae_sdk::abi::name_id("building");
const AIRCRAFT: u64 = ae_sdk::abi::name_id("aircraft");

/// The blasts that go off over a building before it is its wreck, and how
/// long it is between two, at least and at most.
const BLASTS: u16 = 4;
const BLASTS_EVERY_MS: Range<u32> = 150..450;
const BUILDING_BLAST: &str = "wreck_burst";

/// Whether `u` is a machine, by the death its def gives it.
pub fn is_machine(u: Unit) -> bool {
    u.get::<Death>().script == MACHINE
}

/// The death of `u`: its def's script.
pub async fn death(u: Unit) -> Fate {
    // A unit killed by other than a hit has no blow: it falls.
    let blow = u.get_of::<Blow>(u.entity());
    match u.get::<Death>().script {
        MACHINE => machine(u, blow).await,
        BEAST => beast(u, blow).await,
        AIRCRAFT => air_script::dies(u, blow).await,
        other => panic!("no death script {other:#x} (a def's `Death.script`)"),
    }
}

/// Every building's script.
#[system(
    read(Factory, Position, Body, Ground, Death),
    write(Script, Callins),
    get(Remains, Orientation, Blow, Ground, Team),
    emits(Explosion)
)]
pub fn buildings(run: &Run) {
    script::resume(run, building);
}

/// A building's script: it does nothing till it is killed.
pub async fn building(u: Unit) {
    with_death(u, |_| async {}, building_dies, CAP_MS).await;
}

/// Blasts go off over it, one after the other, then its death weapon, in which
/// its wreck takes its place. A blast much harder than needed does it at once.
async fn building_dies(u: Unit) -> Fate {
    let script = u.get::<Death>().script;
    assert!(script == BUILDING, "no building's death script {script:#x}");
    let r = u.get::<Body>().radius;
    if !apart(u.get_of(u.entity())) {
        for k in 0..BLASTS {
            // Each in its own quarter round the middle.
            let (cos, sin) = crate::cos_sin((k as f32 + 0.5) * core::f32::consts::FRAC_PI_2);
            let out = 0.01 * r * u.random(20..70) as f32;
            let up = 0.01 * r * u.random(20..90) as f32;
            let p = u.get::<Position>();
            let effect = data::effect_id(BUILDING_BLAST);
            let at = effect::At::new([p.x + out * cos, up, p.y + out * sin], 0.4 * r, u.seed());
            effect::spawn(u.tick(), effect, at);
            u.sleep(u.random(BLASTS_EVERY_MS)).await;
        }
    }
    let p = u.get::<Position>();
    blows_up(u, [p.x, 1.0, p.y], 0);
    if let Some(left) = u.get_of::<Remains>(u.entity()) {
        let turn = u.get_of::<Orientation>(u.entity());
        let place = wrecks::Place {
            at: p,
            ground: u.get::<Ground>(),
            radius: r,
            turn: turn.map_or([0.0, 1.0], |o| [o.rot[1], o.rot[3]]),
            lean: 0.0,
        };
        wrecks::leave(u.tick(), &left, place, How::Fallen);
    }
    Fate::Remove
}

/// Whether `blow` blows a body apart.
fn apart(blow: Option<Blow>) -> bool {
    blow.is_some_and(|b| b.how == BLOW_BLAST && b.severity() >= APART)
}

async fn machine(u: Unit, blow: Option<Blow>) -> Fate {
    let n = names_of(u);
    blast(u, n);
    if apart(blow) && leave(u, How::Apart).is_some() {
        return Fate::Remove;
    }
    fall(u, n).await
}

async fn beast(u: Unit, blow: Option<Blow>) -> Fate {
    let n = names_of(u);
    blast(u, n);
    let heap = u.get_of::<Remains>(u.entity()).is_some_and(|r| wrecks::has_heap(&r));
    if heap && apart(blow) && leave(u, How::Heap).is_some() {
        return Fate::Remove;
    }
    fall(u, n).await
}

/// `u`'s death weapon goes off at its spine.
fn blast(u: Unit, n: Names) {
    let at = u.at_bone(n.spine, [0.0; 3]);
    blows_up(u, at.pos, n.spine);
}

/// `u`'s death weapon goes off at `at` (its height above `u`'s ground), on
/// `bone`: its effect, and its blast as an [`Explosion`] this tick, which hurts
/// and pushes what it reaches as a shot's does (`on_hit`, `on_hit_props`,
/// `on_hit_wrecks`). What that kills blows up in the next tick. Once a death:
/// what is left giving way to its wreck ([`leave`]) is only seen.
fn blows_up(u: Unit, at: [f32; 3], bone: u16) {
    let (name, r) = (u.get::<Death>().weapon, u.get::<Body>().radius);
    explode(u.entity(), Some(name), u.tick(), at, r, bone);
    let ground = u.get_of::<Ground>(u.entity()).unwrap_or_default().y;
    hurts_around(u, [at[0], ground + at[1], at[2]]);
}

/// The blast of `u`'s death weapon at a point in the world: what [`blows_up`]
/// does to those around.
pub(crate) fn hurts_around(u: Unit, point: [f32; 3]) {
    let name = u.get::<Death>().weapon;
    let weapon = data::weapon(name);
    let x = &weapon.explosion;
    let Some(team) = u.get_of::<Team>(u.entity()).filter(|_| x.radius > 0.0) else {
        return;
    };
    emit(&Explosion {
        owner: u.entity(),
        direct: Entity(0),
        weapon: name,
        point,
        radius: x.radius,
        edge: x.edge,
        impulse: x.impulse,
        damage: weapon.damage,
        ally: team.ally,
        slot: Explosion::NO_SLOT,
        handled: x.handled as u32,
        flags: weapon.collide,
        medium: medium::GROUND,
        hit: HIT_NONE,
        beam: 0,
    });
}

/// `u` falls: its aim bones go back to the clips, then its `Death` clip plays
/// once. Its wreck then takes its place, or its pose is held a while, lying
/// still.
async fn fall(u: Unit, n: Names) -> Fate {
    let r = u.get::<Body>().radius;
    if let Some(obstacle) = in_the_way(u) {
        ae_sdk::add(u.entity(), &obstacle);
    }
    let anim = u.anim();
    for bone in [n.chest, n.neck, n.head]
        .into_iter()
        .chain(n.turrets.iter().flatten().flat_map(|t| [t[0], t[1]]))
    {
        anim.release(bone, RELEASE_MS);
    }
    let l = u.get::<Layers>();
    if let Some(a) = n.arm {
        anim.release(a.upper, RELEASE_MS);
        anim.release(a.lower, RELEASE_MS);
    }
    anim.stop(SHOOT_LAYER, RELEASE_MS);
    // The layer `crossfade` plays it on.
    let layer = match gait(&l) {
        (0, c) if c != 0 => 1,
        _ => 0,
    };
    crossfade(&anim, &l, n.death, 200).once();
    u.ended(layer).await;
    // The sim sees a clip-posed bone at rest (standing): the smoke goes on
    // the ground, under the model's root.
    let at = u.at_bone(0, [0.0, 0.2 * r, 0.0]);
    // Walked over while it fell, it no longer stands in the way.
    let crushed = in_the_way(u).is_some() && u.get_of::<Obstacle>(u.entity()).is_none();
    let how = if crushed { How::Crushed } else { How::Fallen };
    // A hull in the water has gone down in its clip: nothing is left to see.
    let p = u.get::<Position>();
    if n.rig != Rig::Walker && flight::water_at(p.x, p.y).1.is_some() && u.get_of::<Remains>(u.entity()).is_none() {
        return Fate::Remove;
    }
    if leave(u, how).is_none() {
        let on = effect::At::new(at.pos, r, u.seed()).on(u.entity(), at.local);
        effect::spawn(u.tick(), data::effect_id(WRECK_SMOKE), on);
        u.sleep(LIE_MS).await;
    }
    Fate::Remove
}

/// What `u`'s wreck is to units, from the kill on ([`wrecks::in_the_way`]).
fn in_the_way(u: Unit) -> Option<Obstacle> {
    let left = u.get_of::<Remains>(u.entity())?;
    let turn = untilted(u.get::<Orientation>()).rot;
    wrecks::in_the_way(&left, u.get::<Position>(), u.get::<Body>().radius, [turn[1], turn[3]])
}

/// `u` gives way to its wreck when its def leaves one ([`Remains`]; `None`:
/// it does not), in smoke, for the script to end in the same tick, so that no
/// frame shows both or neither. Only a body that has fallen has a blast cover
/// the change ([`Remains::blast`]): one blown apart was just hidden by its
/// death's, and one walked over shows only the smoke puff.
fn leave(u: Unit, how: How) -> Option<()> {
    let left = u.get_of::<Remains>(u.entity())?;
    let (at, r) = (u.get::<Position>(), u.get::<Body>().radius);
    let turn = untilted(u.get::<Orientation>()).rot;
    let turn = [turn[1], turn[3]];
    let lies = match how {
        How::Fallen | How::Crushed => wrecks::lies(&left, at, r, turn),
        How::Apart | How::Heap => at,
    };
    let low = [lies.x, 0.2 * r, lies.y];
    let blast = Some(left.blast).filter(|&b| b != 0 && how == How::Fallen);
    explode(u.entity(), blast, u.tick(), low, r, 0);
    let place = wrecks::Place {
        at,
        ground: u.get_of::<Ground>(u.entity()).unwrap_or_default(),
        radius: r,
        turn,
        lean: 1.0 - u.get_of::<Upright>(u.entity()).map_or(1.0, |u| u.u.clamp(0.0, 1.0)),
    };
    wrecks::leave(u.tick(), &left, place, how);
    let smoke = effect::At::new(low, r, u.seed());
    effect::spawn(u.tick(), data::effect_id(WRECK_SMOKE), smoke);
    Some(())
}
