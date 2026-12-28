//! The animation test module (docs/animation.md §14, sim): units on the
//! Fox, each scripted through one case by its `Role`, logging what its
//! waits returned and where its bones point (`Log`). The test
//! (`crates/ae_services/tests/anim.rs`) reads the logs and the bone
//! entities.
//!
//! Systems, in schedule order:
//! * `start` (tick 0): [`UNITS_PER_ROLE`] units of each role, with `Layers`
//!   on the Fox, a `Script`, `Callins` and a `Log`.
//! * `scripts`: each unit's case ([`case`]).
//! * `poke`: a turn of a role-7 unit's neck in the tick its script turns
//!   it (`Log::reserved`), issued after the script's in merge order (a
//!   later system): it wins.
//! * `animate`, `bones`: `ae_sdk::anim::apply` and `reap`.

use ae_sdk::anim::{self, AnimCmd, Animator, Axis, BoneAnim, BoneId, Bones, Layers, deg, math, model_id};
use ae_sdk::script::{self, Callins, Script, Unit, callin, first, on, parallel};
use ae_sdk::{Component, Run, Spawn, schedule, system};

pub const SLOTS: u32 = 4096;
ae_sdk::script_slots!(SLOTS, case);

pub const MODEL: &str = "fox";
pub const ROLES: u32 = 11;
pub const UNITS_PER_ROLE: u32 = 12;

/// A wait's result in the log: 1 true, 2 false.
pub const TRUE: u32 = 1;
pub const FALSE: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy, Default, Component)]
pub struct Role {
    pub role: u32,
    pub reserved: u32,
}

/// What a unit's case saw: its waits' results (and the ticks they
/// returned), and yaws (millidegrees, about up, of a bone's forward as the
/// sim sees it, `anim::synced`).
#[repr(C)]
#[derive(Clone, Copy, Default, Component)]
pub struct Log {
    pub results: [u32; 8],
    pub ticks: [u32; 8],
    pub yaws: [i32; 4],
    pub waits: u32,
    pub yawed: u32,
    /// The tick the case ended.
    pub done: u32,
    /// Role 7: one more than the tick its script turned the neck.
    pub reserved: u32,
}

#[system()]
fn start(run: &Run) {
    if run.tick() != 0 {
        return;
    }
    for k in 0..ROLES * UNITS_PER_ROLE {
        Spawn::new()
            .with(&Role {
                role: k % ROLES,
                reserved: 0,
            })
            .with(&Layers::new(model_id(MODEL)))
            .with(&Script::default())
            .with(&Callins::default())
            .with(&Log::default())
            .submit();
    }
}

#[system(
    read(Role, Layers),
    write(Script, Callins, Log),
    get(BoneId, BoneAnim),
    emits(AnimCmd)
)]
fn scripts(run: &Run) {
    script::resume(run, case);
}

#[system(read(Role, Layers, Log), emits(AnimCmd))]
fn poke(run: &Run) {
    let (roles, layers, logs, ids) = (
        run.read::<Role>(),
        run.read::<Layers>(),
        run.read::<Log>(),
        run.entities(),
    );
    for i in run.rows() {
        if roles[i].role == 7 && logs[i].reserved as u64 == run.tick() + 1 {
            let neck = anim::bone(layers[i].model, "b_Neck_04").unwrap();
            Animator::new(ids[i], run.tick()).turn_now(neck, Axis::UP, deg(50.0));
        }
    }
}

#[system(write(Layers, Callins), get(BoneId, BoneAnim), reads_events(AnimCmd))]
fn animate(run: &Run) {
    anim::apply(run);
}

#[system(read(BoneAnim))]
fn bones(run: &Run) {
    anim::reap(run);
}

fn log_wait(u: Unit, done: bool) {
    let tick = u.tick() as u32;
    u.update(|l: &mut Log| {
        let k = l.waits as usize;
        l.results[k] = if done { TRUE } else { FALSE };
        l.ticks[k] = tick;
        l.waits += 1;
    });
}

/// `bone`'s yaw as the sim sees it, its turns at their goals.
fn log_yaw(u: Unit, bone: u16) {
    let model = u.get::<Layers>().model;
    let s = anim::synced(model, &Bones::of(u.entity()), bone, u.tick(), true).unwrap();
    let carried = math::mat3_mul(&math::mat3(&s.global), &math::mat3_inverse(&math::mat3(&s.rest_global)));
    let f = math::mat3_apply(&carried, [1.0, 0.0, 0.0]);
    let yaw = ae_sdk::math::atan2(-f[2], f[0]) * (180_000.0 / core::f32::consts::PI);
    u.update(|l: &mut Log| {
        l.yaws[l.yawed as usize] = ae_sdk::math::round(yaw) as i32;
        l.yawed += 1;
    });
}

/// Role 10: `on!`. Each function logs its number as it starts, by `step`.
async fn on_case(u: Unit) {
    on! {
        callin::HIT => async {
            step(u, 3);
            // Its own, though the list has a function for it.
            u.callin(callin::KILLED).await;
            step(u, 5);
        },
        // Ignored: its `if` does not hold.
        callin::FIRED if u.get::<Log>().waits != 1 => async { step(u, 9) },
        callin::AIM | callin::STOPPED_MOVING => async {
            step(u, 2);
            u.sleep(u32::MAX).await;
        },
        callin::KILLED => async {
            // Over at once: `_` is on again in the same tick.
            step(u, 4);
        },
        _ => async {
            step(u, 1);
            u.sleep(u32::MAX).await;
        },
    }
    .await;
}

fn step(u: Unit, n: u32) {
    let tick = u.tick() as u32;
    u.update(|l: &mut Log| {
        let k = l.waits as usize;
        (l.results[k], l.ticks[k]) = (n, tick);
        l.waits += 1;
    });
}

async fn case(u: Unit) {
    let model = u.get::<Layers>().model;
    let bone = |name: &str| anim::bone(model, name).unwrap();
    let (head, neck, tail) = (bone("b_Head_05"), bone("b_Neck_04"), bone("b_Tail01_012"));
    let clip = |name: &str| anim::clip(model, name).unwrap();
    let a = u.anim();
    match u.get::<Role>().role {
        // A turn waited for to its end.
        0 => {
            a.turn(head, Axis::UP, deg(90.0), deg(180.0));
            let done = u.turned(head).await;
            log_wait(u, done);
            log_yaw(u, head);
        }
        // Retargeted by a turn of the same bone: false, then the new one
        // ends.
        1 => {
            a.turn(head, Axis::UP, deg(90.0), deg(45.0));
            let (first, ()) = parallel(u.turned(head), async {
                u.sleep(200).await;
                u.anim().turn(head, Axis::UP, deg(-30.0), deg(180.0));
            })
            .await;
            log_wait(u, first);
            let second = u.turned(head).await;
            log_wait(u, second);
            log_yaw(u, head);
        }
        // Replaced by a spin: false; a spin has no end (false at once);
        // its spin-down ends.
        2 => {
            a.turn(head, Axis::UP, deg(90.0), deg(45.0));
            let (first, ()) = parallel(u.turned(head), async {
                u.sleep(200).await;
                u.anim().spin(head, Axis::UP, deg(90.0));
            })
            .await;
            log_wait(u, first);
            let spinning = u.turned(head).await;
            log_wait(u, spinning);
            u.anim().stop_spin(head, deg(180.0));
            let stopped = u.turned(head).await;
            log_wait(u, stopped);
        }
        // Released with a fade: false; the bone is gone once it faded.
        3 => {
            a.turn(head, Axis::UP, deg(90.0), deg(45.0));
            let (first, ()) = parallel(u.turned(head), async {
                u.sleep(200).await;
                u.anim().release(head, 300);
            })
            .await;
            log_wait(u, first);
        }
        // Released at once (despawned): false.
        4 => {
            a.turn(head, Axis::UP, deg(90.0), deg(45.0));
            let (first, ()) = parallel(u.turned(head), async {
                u.sleep(200).await;
                u.anim().release(head, 0);
            })
            .await;
            log_wait(u, first);
        }
        // Clip layers: a `once` clip ends; played over: false; a looping
        // clip: false at once.
        5 => {
            a.play(0, clip("Walk")).once();
            let ended = u.ended(0).await;
            log_wait(u, ended);
            u.anim().play(0, clip("Walk")).once();
            let (over, ()) = parallel(u.ended(0), async {
                u.sleep(100).await;
                u.anim().play(0, clip("Run"));
            })
            .await;
            log_wait(u, over);
            let looping = u.ended(0).await;
            log_wait(u, looping);
        }
        // Two turns of one bone in one poll: the later wins.
        6 => {
            a.turn_now(head, Axis::UP, deg(30.0));
            a.turn_now(head, Axis::UP, deg(60.0));
            u.sleep(0).await;
            log_yaw(u, head);
        }
        // A turn, and `poke`'s in the same tick after it: `poke`'s wins.
        7 => {
            u.sleep(0).await;
            u.anim().turn_now(neck, Axis::UP, deg(10.0));
            let tick = u.tick() as u32;
            u.update(|l: &mut Log| l.reserved = tick + 1);
            u.sleep(0).await;
            log_yaw(u, neck);
        }
        // Released, then taken again on the tick `bones` despawns it (its
        // fade, 100 ms, ends 3 frames on at 30 Hz): one live head bone,
        // where the new turn puts it.
        8 => {
            a.turn_now(head, Axis::UP, deg(20.0));
            u.sleep(100).await;
            u.anim().release(head, 100);
            u.sleep(100).await;
            u.anim().turn_now(head, Axis::UP, deg(40.0));
            u.sleep(0).await;
            log_yaw(u, head);
        }
        // A function for each callin ([`on_case`]).
        10 => {
            let _ = first!(on_case(u), async {
                // (`HIT` and `AIM` at once: the first of the list.)
                let (two, killed) = (callin::HIT | callin::AIM, callin::KILLED);
                for kinds in [callin::FIRED, callin::AIM, two, killed, killed] {
                    u.sleep(100).await;
                    u.update(|c: &mut Callins| c.post(kinds));
                }
                u.sleep(200).await;
            })
            .await;
        }
        // Waits on, and a release of, a bone that is not custom: false,
        // and nothing happens.
        _ => {
            let done = u.turned(tail).await;
            log_wait(u, done);
            u.anim().release(tail, 0);
            let ended = u.ended(3).await;
            log_wait(u, ended);
        }
    }
    let tick = u.tick() as u32;
    u.update(|l: &mut Log| l.done = tick + 1);
    u.sleep(u32::MAX).await;
}

schedule!(start, scripts, poke, animate, bones);
