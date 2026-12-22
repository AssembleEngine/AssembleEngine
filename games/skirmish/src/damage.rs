//! What a damaged machine shows while it lives: sparks fly off it, and smoke
//! and fire break out on it, last some seconds and go out, the worse the more
//! it is hurt. They break out as it is hit, though not each time, and now and
//! then after. Its script starts and stops them ([`damaged`], next to the one
//! it fights by).

use crate::{Health, Names, between, data, deaths, effect};
use ae_sdk::anim::Axis;
use ae_sdk::fx;
use ae_sdk::nav::Body;
use ae_sdk::script::{Either, Unit, callin, race};

/// The callin of a unit hit that has [`SPARKS`] of its health or less left.
pub const HURT: u32 = callin::GAME << 3;
/// The shares of its full health at which a machine sparks, smokes and burns.
pub const SPARKS: f32 = 0.7;
const SMOKES: f32 = 0.5;
/// At or under each of these one more spot of it burns.
const FIRES: [f32; 3] = [0.3, 0.2, 0.1];
/// How long nothing shows between two times something breaks out, at least and
/// at most, unless a hit starts it.
const QUIET_MS: [u32; 2] = [1500, 5000];
/// How long smoke or fire lasts, at least and at most.
const LASTS_MS: [u32; 2] = [4000, 9000];
/// One hit in this many shows.
const HITS: u32 = 3;

/// The share of its full health that is left.
pub fn left(h: &Health) -> f32 {
    h.hp as f32 / h.max.max(1) as f32
}

/// Something breaks out from time to time for as long as it lives; until it is
/// hurt it only waits for that.
pub async fn damaged(u: Unit, n: Names) {
    while left(&u.get::<Health>()) > SPARKS {
        u.callin(HURT).await;
    }
    loop {
        let quiet = race(u.sleep(between(u, QUIET_MS, 3)), hit(u)).await;
        let left = left(&u.get::<Health>());
        // By itself it may be nothing this time.
        if left > SPARKS || (matches!(quiet, Either::Left(())) && between(u, [0, 4], 4) == 0) {
            continue;
        }
        sparks(u, n);
        if left > SMOKES {
            continue;
        }
        // Out when these go: in a while, or as the unit dies.
        let first = between(u, [0, SPOTS], 7);
        let _on: [Option<effect::Held>; FIRES.len()] = core::array::from_fn(|k| {
            let burns = left <= FIRES[k];
            let shows = if burns { "damage_fire" } else { "damage_smoke" };
            // Where nothing burns it smokes, from one spot.
            (burns || k == 0).then(|| {
                let (effect, at) = on(u, n, shows, first + k as u32);
                effect::hold(u, effect, at, 0)
            })
        });
        race(u.sleep(between(u, LASTS_MS, 5)), async {
            loop {
                hit(u).await;
                sparks(u, n);
            }
        })
        .await;
    }
}

/// At or under each of these shares of its health a beast has one more wound.
const WOUNDS: [f32; 3] = [0.5, 0.3, 0.15];

/// One hit in so many splashes a beast's blood.
const SPLASHES: u32 = 2;

/// A beast bleeds as it is hit, and its wounds stay open until it dies, one
/// more the worse it is hurt.
pub async fn wounded(u: Unit, n: Names) {
    let first = between(u, [0, SPOTS], 7);
    let mut open: [Option<effect::Held>; WOUNDS.len()] = [const { None }; WOUNDS.len()];
    loop {
        let left = left(&u.get::<Health>());
        for k in 0..WOUNDS.len() {
            if left <= WOUNDS[k] && open[k].is_none() {
                let last = k + 1 == WOUNDS.len();
                let shows = if last { "wound_dire" } else { "wound_open" };
                let (effect, at) = on(u, n, shows, first + k as u32);
                open[k] = Some(effect::hold(u, effect, at, 0));
            }
        }
        u.callin(HURT).await;
        if between(u, [0, SPLASHES], 6) == 0 {
            spurt(u, n, "wound_spurt");
        }
    }
}

/// A hit that shows.
async fn hit(u: Unit) {
    loop {
        u.callin(HURT).await;
        if between(u, [0, HITS], 6) == 0 {
            return;
        }
    }
}

fn sparks(u: Unit, n: Names) {
    spurt(u, n, "damage_sparks");
}

/// Effect `name`, over at once, at one of its spots.
fn spurt(u: Unit, n: Names, name: &str) {
    let (effect, at) = on(u, n, name, between(u, [0, SPOTS], 8));
    effect::spawn(
        u.tick(),
        effect,
        effect::At {
            bone: None,
            dir: [0.0; 3],
            ..at
        },
    );
}

/// The spots on its body where something breaks out.
const SPOTS: u32 = 5;

/// Effect `name` at `spot` (any number: they repeat): just outside its armour,
/// as the joint next to it carries it.
fn on(u: Unit, n: Names, name: &str, spot: u32) -> (u32, effect::At) {
    let effect = data::effect_id(name);
    let spot = spot % SPOTS;
    // The joint, and from there forward, up and to the right, in radii: past
    // the armour of every machine (it is 0.05 to 0.45 off these joints), and on
    // the hide of a beast (within 0.17 of where each of them has it).
    let (bone, [forward, up, right]) = match (spot, n.arm) {
        (0, _) if !deaths::is_machine(u) => (n.spine2, [-0.33, 0.15, 0.0]),
        (1, _) if !deaths::is_machine(u) => (n.spine2, [0.0, 0.0, 0.48]),
        (2, _) if !deaths::is_machine(u) => (n.spine, [0.5, 0.15, 0.0]),
        (3, _) if !deaths::is_machine(u) => (n.spine2, [0.0, 0.1, -0.46]),
        (_, _) if !deaths::is_machine(u) => (n.spine, [-0.27, 0.15, 0.0]),
        (0, _) => (n.spine2, [-0.32, 0.12, 0.08]),
        (1, Some(arm)) => (arm.upper, [0.0, 0.2, 0.0]),
        (1, None) => (n.neck, [0.0, 0.05, 0.38]),
        (2, _) => (n.spine, [0.3, 0.05, -0.1]),
        (3, _) => (n.head, [-0.42, 0.1, 0.0]),
        _ => (n.spine2, [0.36, 0.1, -0.1]),
    };
    let radius = u.get::<Body>().radius;
    let along = |k: usize| radius * (forward * Axis::FORWARD.v[k] + up * Axis::UP.v[k] + right * Axis::RIGHT.v[k]);
    let offset = [along(0), along(1), along(2)];
    let at = u.at_bone(bone, offset);
    let seed = fx::seed(u.entity(), u.tick(), effect as u64, spot as u16);
    let scale = (0.35 * radius).clamp(0.8, 2.0);
    (
        effect,
        effect::At::new(at.pos, scale, seed)
            .on(u.entity(), at.local)
            .joint(bone, offset),
    )
}
