//! An aircraft's scripts: what it shows while it flies ([`aircraft`]) and how
//! it ends ([`dies`]). How it moves is [`crate::air`]'s, in both.

use crate::damage::{HURT, SPARKS, left};
use crate::deaths::hurts_around;
use crate::wrecks::{self, How};
use crate::{Aloft, BLOW_BLAST, Blow, Death, Health, Remains, SHOOT_LAYER, WRECK_SMOKE, aloft, data, effect, explode};
use ae_sdk::aim::Orientation;
use ae_sdk::anim::{self, Layers};
use ae_sdk::life::Fate;
use ae_sdk::nav::{Body, Ground, Position};
use ae_sdk::script::{Unit, callin, on, parallel};

/// What burns behind its engines, while its script has them on.
pub const EXHAUST: &str = "engine_exhaust";
/// At or under these shares of its health it trails smoke, and burns.
const SMOKES: f32 = 0.55;
const BURNS: f32 = 0.28;
/// The share of its full health a blast must do beyond what kills it to blow it
/// to pieces in the air.
const BURSTS: f32 = 0.35;
/// How often it looks at them, and how often a fall looks for the ground, ms.
const LOOKS_MS: u32 = 400;
/// The longest a fall takes before it goes off in the air, ms: a death has
/// `CAP_MS`.
const FALLS_MS: u32 = 7000;

/// Whether `u` flies.
pub fn is(u: Unit) -> bool {
    u.get_of::<Aloft>(u.entity()).is_some()
}

/// A place on it: `local` metres from its middle, ahead, up and to its right.
/// (An effect's height is over the ground, its aircraft's `Ground` its own.)
fn on(u: Unit, bone: u16, local: [f32; 3]) -> effect::At {
    let at = u.at_bone(bone, local);
    let up = u.get_of::<Aloft>(u.entity()).map_or(0.0, |a| a.height - a.ground);
    let r = u.get::<Body>().radius;
    let at = effect::At::new(
        [at.pos[0], at.pos[1] + up, at.pos[2]],
        (0.35 * r).clamp(0.8, 2.0),
        u.seed(),
    )
    .on(u.entity(), at.local)
    .joint(bone, local);
    effect::At { air: true, ..at }
}

/// The bone its smoke comes from: its engine, or its body.
fn hurt_at(u: Unit) -> u16 {
    let model = u.get::<Layers>().model;
    let bone = |n| anim::bone(model, n);
    bone("Engine")
        .or_else(|| bone("Torso"))
        .or_else(|| bone("Body"))
        .unwrap_or(0)
}

/// A living aircraft's script: its wings beat if it has any (a clip `Fly`), it
/// bites as it shoots (`Shoot`), its engines burn if it has any, and it trails
/// smoke, then fire, once it is hurt.
pub async fn aircraft(u: Unit) {
    let model = u.get::<Layers>().model;
    if let Some(fly) = anim::clip(model, "Fly") {
        // Not all in step.
        let at = 0.01 * u.random(0..100) as f32;
        let _ = u.anim().play(0, fly).looping().at(at);
    }
    // On until it is killed: that ends this script. (How hard they burn is how
    // it flies.)
    let _engines = data::has_engine(model).then(|| engines(u));
    let shoot = anim::clip(model, "Shoot");
    let bites = on! { callin::FIRED => bite(u, shoot) };
    parallel!(bites, hurts(u)).await;
}

/// Start its engines: they burn until what this gives is dropped.
fn engines(u: Unit) -> effect::Held {
    effect::hold(u, data::effect_id(EXHAUST), on(u, 0, [0.0; 3]), 0)
}

async fn bite(u: Unit, shoot: Option<u16>) {
    if let Some(clip) = shoot {
        let _ = u.anim().play(SHOOT_LAYER, clip).additive().once();
    }
}

async fn hurts(u: Unit) {
    while left(&u.get::<Health>()) > SPARKS {
        u.callin(HURT).await;
    }
    let bone = hurt_at(u);
    let share = |u: Unit| left(&u.get::<Health>());
    while share(u) > SMOKES {
        u.sleep(LOOKS_MS).await;
    }
    let smoke = effect::hold(u, data::effect_id("aircraft_smoke"), on(u, bone, [0.0; 3]), 0);
    while share(u) > BURNS {
        u.sleep(LOOKS_MS).await;
    }
    let _fire = effect::hold(u, data::effect_id("aircraft_fire"), on(u, bone, [0.0; 3]), 0);
    // For good: nothing mends it.
    u.until(|| false).await;
    drop(smoke);
}

/// Its end: a blast much harder than needed, or a fall that finds no ground,
/// blows it to pieces in the air. Else it falls, burning ([`crate::air`]), and
/// goes off where it meets the ground, where its wreck lies. Either way its
/// death weapon hurts those around, as a unit's on the ground does.
pub async fn dies(u: Unit, blow: Option<Blow>) -> Fate {
    let (r, weapon) = (u.get::<Body>().radius, u.get::<Death>().weapon);
    let bursts = |u: Unit| {
        let at = effect::At {
            air: true,
            afloat: true,
            ..on(u, 0, [0.0; 3])
        };
        let at = effect::At {
            bone: None,
            local: None,
            ..at
        };
        effect::spawn(
            u.tick(),
            data::effect_id("aircraft_burst"),
            effect::At { scale: r, ..at },
        );
        let (p, a) = (u.get::<Position>(), u.get_of::<Aloft>(u.entity()));
        hurts_around(u, [p.x, a.map_or(0.0, |a| a.height), p.y]);
    };
    if blow.is_some_and(|b| b.how == BLOW_BLAST && b.severity() >= BURSTS) {
        bursts(u);
        return Fate::Remove;
    }
    let model = u.get::<Layers>().model;
    if let Some(death) = anim::clip(model, "Death") {
        let _ = u.anim().play(0, death).blend_in(200).once();
    }
    {
        let bone = hurt_at(u);
        let _smoke = effect::hold(u, data::effect_id("aircraft_smoke"), on(u, bone, [0.0; 3]), 0);
        let _fire = effect::hold(u, data::effect_id("aircraft_fire"), on(u, bone, [0.0; 3]), 0);
        let begun = u.tick();
        let most = ae_sdk::ms_ticks(FALLS_MS);
        u.until(|| {
            let down = u.get_of::<Aloft>(u.entity()).is_none_or(|a| a.state == aloft::DOWN);
            down || u.tick() >= begun + most
        })
        .await;
    }
    let down = u.get_of::<Aloft>(u.entity()).is_none_or(|a| a.state == aloft::DOWN);
    if !down {
        bursts(u);
        return Fate::Remove;
    }
    let p = u.get::<Position>();
    explode(u.entity(), Some(weapon), u.tick(), [p.x, 0.2 * r, p.y], 1.4 * r, 0);
    let under = u.get_of::<Aloft>(u.entity()).map_or(0.0, |a| a.ground);
    hurts_around(u, [p.x, under + 0.2 * r, p.y]);
    let dry = crate::flight::water_at(p.x, p.y).1.is_none();
    if let Some(left) = u.get_of::<Remains>(u.entity()).filter(|_| dry) {
        let nose = crate::air::axes(&u.get::<Orientation>()).0;
        let level = Orientation::along(nose[0], nose[2]).rot;
        let place = wrecks::Place {
            at: p,
            ground: u.get_of::<Ground>(u.entity()).unwrap_or_default(),
            radius: r,
            turn: [level[1], level[3]],
            lean: 0.0,
        };
        wrecks::leave(u.tick(), &left, place, How::Fallen);
        let smoke = effect::At::new([p.x, 0.2 * r, p.y], r, u.seed());
        effect::spawn(u.tick(), data::effect_id(WRECK_SMOKE), smoke);
    }
    Fate::Remove
}
