//! The script of a living unit: what it does when it is asked to aim, is hit,
//! has fired or has lost its target, a function each. ([`deaths`] has what
//! follows, [`damage`](mod@damage) what a hurt one shows meanwhile.)

use crate::{AIM_COS, ARM_FADE_MS, LOST, Names, RELEASE_MS, Rig, SHOOT_LAYER, air_script, damage, deaths, names_of};
use ae_sdk::aim::{Orientation, Weapons, bone_world};
use ae_sdk::anim::{self, Axis, Layers, aim_angle, deg};
use ae_sdk::nav::{Body, Ground, Position};
use ae_sdk::script::{AimRequest, Unit, callin, on, parallel};
use ae_sdk::weapons::Arms;

/// How often a gun with no target looks whether its beam has gone off, ms.
const BEAM_WAIT_MS: u32 = 100;

/// A unit's script: a function for each callin ([`fights`]), the recoil of its
/// shots beside them, and a damaged machine shows it ([`damage`](mod@damage)).
/// An aircraft has its own ([`air_script`]).
pub async fn unit(u: Unit) {
    if air_script::is(u) {
        return air_script::aircraft(u).await;
    }
    let n = names_of(u);
    let recoils = on! { callin::FIRED => on_fired(u, n) };
    if deaths::is_machine(u) {
        parallel!(recoils, fights(u, n), damage::damaged(u, n)).await;
    } else {
        parallel!(recoils, fights(u, n), damage::wounded(u, n)).await;
    }
}

/// How a unit fights (the gait is `face`'s): it aims weapon 0 when asked,
/// flinches when hit while not aiming, and gives its aim bones back to the
/// clips when its target is lost. These share its body, so one runs at a time.
/// Its other weapons turn on their own, like turrets (`acquire` answers them),
/// once the gun is up; with nothing for weapon 0 it is asked to point at
/// theirs.
async fn fights(u: Unit, n: Names) {
    // Aimed from the chest (a stable origin), fired from the head or the
    // gun arm's palm (the muzzle): the head's forward, or the upper arm,
    // follows the chest-to-target line. The other weapons from the same
    // bones.
    u.update(|w: &mut Weapons| {
        w.aim_from = [n.chest; ae_sdk::aim::WEAPONS];
        let muzzle = n.arm.map_or(n.head, |a| a.palm);
        w.fire_from = [n.rack.unwrap_or(muzzle); ae_sdk::aim::WEAPONS];
        w.fire_from[0] = muzzle;
    });
    on! {
        // Before the aim: `face` may have asked for the target just lost.
        LOST => on_lost(u, n),
        callin::AIM => on_aim(u, n),
        callin::HIT if n.rig == Rig::Walker && !holds_aim(u, n) => on_hit(u, n),
    }
    .await;
}

/// A script has its chest: it aims, holds its aim or lowers its gun.
fn holds_aim(u: Unit, n: Names) -> bool {
    anim::is_custom(u.entity(), n.chest)
}

/// The recoil of a shot, clip `Shoot` added over the gait (an arm the aim holds keeps its
/// aim). The next shot is another turret's, where there are more.
async fn on_fired(u: Unit, n: Names) {
    let _ = u.anim().play(SHOOT_LAYER, n.shoot).additive().once();
    let muzzles = || core::iter::once(n.head).chain(n.turrets.iter().flatten().map(|t| t[2]));
    if n.turrets[0].is_some() {
        u.update(|w: &mut Weapons| {
            let next = muzzles().skip_while(|&m| m != w.fire_from[0]).nth(1);
            w.fire_from[0] = next.unwrap_or(n.head);
        });
    }
}

/// The head jerked up and back, then given back to the clips.
async fn on_hit(u: Unit, n: Names) {
    u.anim()
        .turn_by(n.head, Axis::RIGHT, deg(-15.0), deg(720.0))
        .ramp(deg(3600.0));
    u.turned(n.head).await;
    u.anim()
        .turn_by(n.head, Axis::RIGHT, deg(15.0), deg(240.0))
        .ramp(deg(1200.0));
    u.turned(n.head).await;
    u.anim().release(n.head, RELEASE_MS);
}

/// The last target is gone: once weapon 0's beam has gone off, the aim bones
/// turn back to rest and go back to the clips. A gun arm's rest (a T-pose or an
/// A-pose) is no pose to turn back to: its chain fades back to the clips from
/// where it aims, and its answer goes with it (no request, none answered).
async fn on_lost(u: Unit, n: Names) {
    while u.get::<Arms>().beam_was_on(0, u.tick()) {
        u.sleep(BEAM_WAIT_MS).await;
    }
    let anim = u.anim();
    let unanswered = || {
        u.update(|w: &mut Weapons| {
            w.asked[0] = 0;
            w.aimed[0] = 0;
        })
    };
    if let Some(a) = n.arm {
        for bone in [n.chest, a.upper, a.lower] {
            anim.release(bone, RELEASE_MS);
        }
        unanswered();
        return;
    }
    if n.rig == Rig::Hull {
        unanswered();
        return;
    }
    // The other turrets rest as the clips have them, one looking aft.
    for bone in n.turrets.iter().flatten().flat_map(|t| [t[0], t[1]]) {
        anim.release(bone, TURRET_FADE_MS);
    }
    for bone in [n.chest, n.neck, n.head] {
        if anim::is_custom(u.entity(), bone) {
            anim.turn(bone, Axis::UP, 0.0, deg(180.0)).ramp(deg(720.0));
        }
    }
    parallel!(u.turned(n.chest), u.turned(n.neck), u.turned(n.head)).await;
    for bone in [n.chest, n.neck, n.head] {
        u.anim().release(bone, RELEASE_MS);
    }
}

/// The gun turned to point where it is asked to; then it may fire. It is asked
/// again every [`AIM_EVERY`](crate::AIM_EVERY) ticks and in each tick its body
/// turns: that starts this again, and the bones go on from where they are.
///
/// The chest turns about up, and at the same time what it carries turns to
/// point: the gun arm, or the neck with the head held straight on it. A gun arm
/// fades in from its clips ([`ARM_FADE_MS`]; its rest is a T-pose or an A-pose)
/// with its lower arm held as at rest.
async fn on_aim(u: Unit, n: Names) {
    let request = u.aim_request(0);
    if n.rig == Rig::Hull {
        return on_aim_hull(u, n, request);
    }
    let speed = match n.rig {
        Rig::Turret => TURRET_SPEED,
        _ => deg(180.0),
    };
    // (Again, if its body turned meanwhile.)
    while !points_along(u, n, request.to) {
        let anim = u.anim();
        let to = u.to_unit(request.to);
        let yaw = aim_angle(Axis::UP, Axis::FORWARD, to);
        anim.turn(n.chest, Axis::UP, yaw, speed).ramp(4.0 * speed);
        let to = anim::after_turn(Axis::UP, yaw, to);
        for &[turret, barrel, _] in n.turrets.iter().flatten() {
            anim.turn(turret, Axis::UP, yaw, speed)
                .ramp(4.0 * speed)
                .fade_in(TURRET_FADE_MS);
            anim.turn_toward(barrel, Axis::FORWARD, to, speed)
                .ramp(4.0 * speed)
                .fade_in(TURRET_FADE_MS);
        }
        let carried = if let Some(a) = n.arm {
            if !anim::is_custom(u.entity(), a.lower) {
                let _ = anim.turn(a.lower, Axis::UP, 0.0, deg(720.0)).fade_in(ARM_FADE_MS);
                // The aim does not move its head: what a flinch cut short left bent.
                anim.release(n.head, RELEASE_MS);
            }
            anim.turn_toward(a.upper, a.pointing, to, deg(720.0))
                .ramp(deg(3600.0))
                .fade_in(ARM_FADE_MS);
            a.upper
        } else {
            anim.turn_toward(n.neck, Axis::FORWARD, to, deg(720.0))
                .ramp(deg(3600.0));
            anim.turn(n.head, Axis::UP, 0.0, deg(720.0)).ramp(deg(3600.0));
            n.neck
        };
        parallel!(u.turned(n.chest), u.turned(carried)).await;
    }
    u.aimed(request);
}

/// How fast a turret turns.
const TURRET_SPEED: f32 = deg(100.0);
/// How long a turret after the first fades between its clips and its aim, ms.
const TURRET_FADE_MS: u32 = 600;
/// How far off its bow or its side a [`Rig::Hull`]'s target may be for it to
/// fire: the cosine of 50°.
const HULL_COS: f32 = 0.642_787_6;

/// What aims with its whole body turns by itself (`face`) and says only
/// whether it points well enough: ahead, or to either side, from which its
/// shots then leave. If not, it is asked again.
fn on_aim_hull(u: Unit, n: Names, request: AimRequest) {
    let to = u.to_unit(request.to);
    let flat = ae_sdk::math::sqrt(to[0] * to[0] + to[2] * to[2]);
    let off = match n.sides {
        Some(_) => to[2].abs(),
        None => to[0],
    };
    if off < HULL_COS * flat {
        return;
    }
    if let Some([port, starboard]) = n.sides {
        u.update(|w: &mut Weapons| w.fire_from[0] = if to[2] > 0.0 { starboard } else { port });
    }
    u.aimed(request);
}

/// The muzzle bone ([`Names::muzzle`]) points within [`AIM_COS`] of `to`, a
/// direction in the world.
fn points_along(u: Unit, n: Names, to: [f32; 3]) -> bool {
    let (bone, pointing) = n.muzzle();
    let f = bone_world(
        u.entity(),
        u.get::<Layers>().model,
        bone,
        u.tick(),
        &u.get::<Position>(),
        &u.get::<Body>(),
        &u.get::<Orientation>(),
        // Only the direction is used: no height needed.
        &Ground::default(),
    )
    .dir(pointing);
    f[0] * to[0] + f[1] * to[1] + f[2] * to[2] >= AIM_COS
}
