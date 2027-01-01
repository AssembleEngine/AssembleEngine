//! The script of a living unit: what it does when it is asked to aim, is hit,
//! has fired or has lost its target, a function each. ([`deaths`] has what
//! follows, [`damage`](mod@damage) what a hurt one shows meanwhile.)

use crate::{AIM_COS, ARM_FADE_MS, LOST, Names, RELEASE_MS, SHOOT_LAYER, air_script, damage, deaths, names_of};
use ae_sdk::aim::{Orientation, Weapons, bone_world};
use ae_sdk::anim::{self, Axis, Layers, aim_angle, deg};
use ae_sdk::nav::{Body, Ground, Position};
use ae_sdk::script::{Unit, callin, on, parallel};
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
    let shoot = n.shoot;
    let recoils = on! { callin::FIRED => on_fired(u, shoot) };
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
        w.fire_from = [n.arm.map_or(n.head, |a| a.palm); ae_sdk::aim::WEAPONS];
    });
    on! {
        // Before the aim: `face` may have asked for the target just lost.
        LOST => on_lost(u, n),
        callin::AIM => on_aim(u, n),
        callin::HIT if !holds_aim(u, n) => on_hit(u, n),
    }
    .await;
}

/// A script has its chest: it aims, holds its aim or lowers its gun.
fn holds_aim(u: Unit, n: Names) -> bool {
    anim::is_custom(u.entity(), n.chest)
}

/// The recoil of a shot, clip `shoot` added over the gait (an arm the aim holds keeps its
/// aim).
async fn on_fired(u: Unit, shoot: u16) {
    let _ = u.anim().play(SHOOT_LAYER, shoot).additive().once();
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
    if let Some(a) = n.arm {
        for bone in [n.chest, a.upper, a.lower] {
            anim.release(bone, RELEASE_MS);
        }
        u.update(|w: &mut Weapons| {
            w.asked[0] = 0;
            w.aimed[0] = 0;
        });
        return;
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
    // (Again, if its body turned meanwhile.)
    while !points_along(u, n, request.to) {
        let anim = u.anim();
        let to = u.to_unit(request.to);
        let yaw = aim_angle(Axis::UP, Axis::FORWARD, to);
        anim.turn(n.chest, Axis::UP, yaw, deg(180.0)).ramp(deg(720.0));
        let to = anim::after_turn(Axis::UP, yaw, to);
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
