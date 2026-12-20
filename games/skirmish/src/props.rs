//! The map's props in the sim: rocks, trees and fallen trunks that stand in
//! units' way.
//!
//! Each is an entity of its own: a [`Prop`] (which of the map's `props.json`
//! it is, the one the clients draw), a `Position`, a `Health` and an
//! `Obstacle` (`ae_sdk::nav`), as strong as its health. It has no `Team`,
//! `Body` or `Volume`: no unit targets it, no shot meets it, and no search for
//! units finds it.
//!
//! [`place_props`] spawns them in the first tick from the map's `MapProp`s.
//! `host(nav_obstacles)` and `host(nav)` hold units off those they may not
//! crush (`MovementClass::crush` against the strength) and say which ones a
//! unit went through (`Crushed`); [`crush`] fells those: the entity stays
//! without its `Obstacle` and `Health`, and with a [`Felled`], which a player
//! is shown once their side sees the place (`view::view_props`).
//!
//! What a kind is like is content (`content/data/props.json`):
//!
//! ```json
//! "log": {"health": 2.0, "half": 0.7, "radius": 0.24, "turn": 176, "at": [-0.04, 0.0], "effect": "wood_crushed"}
//! ```
//!
//! `health` a square metre of the drawn radius squared, so that a rock twice
//! as wide is four times as strong. The rest is where its model stands on the
//! ground, in drawn radii (measured on the models, `ae_services`'
//! `props` test): a capsule `radius` wide about a line of `half` to either side
//! of `at` (the model's x and z), turned `turn` degrees. `effect` is shown
//! where one is crushed.

use crate::{Felled, Health, Prop, data, effect};
use ae_sdk::abi::name_id;
use ae_sdk::fx;
use ae_sdk::nav::{Body, Crushed, MapProp, Obstacle, Position};
use ae_sdk::{Run, Spawn, add, remove, system};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::sync::OnceLock;

pub const PROPS: &str = "data/props.json";
/// The data format's version this game reads.
const VERSION: u32 = 1;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    version: u32,
    kinds: BTreeMap<String, KindFile>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct KindFile {
    health: f32,
    radius: f32,
    #[serde(default)]
    half: f32,
    #[serde(default)]
    turn: f32,
    #[serde(default)]
    at: [f32; 2],
    effect: String,
}

/// A kind of prop.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Kind {
    /// Its name's id, as [`MapProp::kind`].
    pub name: u64,
    health: f32,
    radius: f32,
    half: f32,
    /// Degrees.
    turn: f32,
    at: [f32; 2],
    effect: u32,
}

impl Kind {
    /// Where one `radius` wide that is turned `turn` degrees at `(x, y)`
    /// stands, and how strong it is.
    pub fn stand(&self, x: f32, y: f32, turn: f32, radius: f32) -> (Position, Obstacle) {
        // The renderer turns a model about +y: its x toward its -z.
        let rad = |degrees: f32| {
            let turns = degrees / 360.0;
            (turns - ae_sdk::math::floor(turns)) * core::f32::consts::TAU
        };
        let (cos, sin) = crate::cos_sin(rad(turn));
        let (dx, dy) = crate::cos_sin(rad(self.turn - turn));
        let at = [self.at[0] * radius, self.at[1] * radius];
        let strength = (self.health * radius * radius).max(1.0) as u32;
        (
            Position {
                x: x + at[0] * cos + at[1] * sin,
                y: y - at[0] * sin + at[1] * cos,
            },
            Obstacle {
                radius: self.radius * radius,
                half: self.half * radius,
                dx,
                dy,
                strength,
            },
        )
    }
}

/// The kinds of `file`, by name; `effect` finds an effect's index.
pub fn parse(file: &[u8], effect: impl Fn(&str) -> Option<u32>) -> Result<Vec<Kind>, String> {
    let file: File = serde_json::from_slice(file).map_err(|e| format!("{PROPS}: {e}"))?;
    if file.version != VERSION {
        return Err(format!("{PROPS}: version {} (this game reads {VERSION})", file.version));
    }
    let kinds = file.kinds.iter().map(|(name, k)| {
        let shape = [k.half, k.turn, k.at[0], k.at[1]];
        if !(k.health > 0.0 && k.radius > 0.0 && k.half >= 0.0 && shape.iter().all(|v| v.is_finite())) {
            return Err(format!(
                "{PROPS}: `{name}`: health {}, radius {}, half {}",
                k.health, k.radius, k.half
            ));
        }
        let effect = effect(&k.effect).ok_or_else(|| format!("{PROPS}: `{name}`: no effect `{}`", k.effect))?;
        Ok(Kind {
            name: name_id(name),
            health: k.health,
            radius: k.radius,
            half: k.half,
            turn: k.turn,
            at: k.at,
            effect,
        })
    });
    kinds.collect()
}

/// The content's kinds (read at the first call); a [`Prop::kind`] is an index.
fn kinds() -> &'static [Kind] {
    static KINDS: OnceLock<Vec<Kind>> = OnceLock::new();
    KINDS.get_or_init(|| {
        let file = ae_sdk::content::read(PROPS).unwrap_or_else(|| panic!("the content has no {PROPS}"));
        let names = &data::tables().effect_names;
        let effect = |name: &str| names.iter().position(|&n| n == name_id(name)).map(|k| k as u32);
        parse(&file, effect).unwrap_or_else(|e| panic!("{e}"))
    })
}

/// The map's props, spawned in their order (tick 0). One of a kind the content
/// does not have stops the match there.
#[system(reads_events(MapProp))]
pub fn place_props(run: &Run) {
    for p in run.events::<MapProp>() {
        let kind = kinds().iter().position(|k| k.name == p.kind);
        let kind = kind.unwrap_or_else(|| panic!("the map's prop {} is of a kind {PROPS} lacks", p.index));
        let (position, obstacle) = kinds()[kind].stand(p.x, p.y, p.turn, p.radius);
        Spawn::new()
            .with(&Prop {
                index: p.index,
                kind: kind as u32,
            })
            .with(&position)
            .with(&obstacle)
            .with(&Health {
                hp: obstacle.strength,
                max: obstacle.strength,
            })
            .submit();
    }
}

/// The obstacles units went through this tick, felled: the way the unit
/// went.
#[system(get(Prop, Position, Obstacle, Body), reads_events(Crushed))]
pub fn crush(run: &Run) {
    let tick = run.tick();
    for c in run.events::<Crushed>() {
        let e = c.obstacle;
        let (Some(prop), Some(p), Some(o)) = (
            run.get_of::<Prop>(e),
            run.get_of::<Position>(e),
            run.get_of::<Obstacle>(e),
        ) else {
            continue;
        };
        let (vx, vy) = run.get_of::<Body>(c.by).map_or((0.0, 0.0), |b| (b.vx, b.vy));
        let speed = ae_sdk::math::sqrt(vx * vx + vy * vy);
        let (dx, dy) = if speed > 0.1 {
            (vx / speed, vy / speed)
        } else {
            (1.0, 0.0)
        };
        remove::<Obstacle>(e);
        remove::<Health>(e);
        add(e, &Felled { tick, dx, dy });
        let kind = &kinds()[prop.kind as usize];
        let seed = fx::seed(e, tick, kind.effect as u64, 0);
        // As large as it is drawn.
        let scale = o.radius / kind.radius;
        effect::spawn(tick, kind.effect, effect::At::new([p.x, 0.0, p.y], scale, seed));
    }
}
