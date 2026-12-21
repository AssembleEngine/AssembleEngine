//! Starting an effect ([`spawn`]): by its `life` in `effects.json`, a
//! record on the [`FX_CHANNEL`] (no lifetime: the client shows it if its
//! player sees it that tick) or an entity of its own ([`Fx`] and an
//! `Expires`) that the stream systems send once the player sees it, for
//! as long as it lasts.

use crate::data;
use crate::{FX_ATTACHED, FX_CHANNEL, FX_LINE, FX_MISSED, Fx, FxRecord};
use ae_sdk::expire::Expires;
use ae_sdk::{Entity, Spawn};

/// Where an effect starts and what varies it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct At {
    /// World nav x, the height above the ground point, nav y (under the
    /// water, with `depth`: added to the height `depth` below the surface).
    pub pos: [f32; 3],
    pub dir: [f32; 3],
    /// Metres below the water's surface (0: at or above it).
    pub depth: f32,
    /// Multiplies its layers' sizes (game code's: a unit's radius, an
    /// explosion's size).
    pub scale: f32,
    pub seed: u32,
    /// An entity a layer follows, and one a layer spans to.
    pub from: Entity,
    pub to: Entity,
    /// On `from`: where on it, in its frame from its ground point
    /// ([`crate::FX_ATTACHED`]); the client places it from the unit as
    /// drawn, and at `pos` when the unit is not drawn.
    pub local: Option<[f32; 3]>,
}

impl At {
    pub fn new(pos: [f32; 3], scale: f32, seed: u32) -> Self {
        Self {
            pos,
            dir: [0.0; 3],
            depth: 0.0,
            scale,
            seed,
            from: Entity(0),
            to: Entity(0),
            local: None,
        }
    }

    /// On unit `unit` at `local` (its frame, from its ground point).
    pub fn on(self, unit: Entity, local: [f32; 3]) -> Self {
        Self {
            from: unit,
            local: Some(local),
            ..self
        }
    }

    fn flags(&self) -> u32 {
        if self.local.is_some() { FX_ATTACHED } else { 0 }
    }
}

/// Show a shot's line, effect `effect` (one of no lifetime), from `from` to
/// `to` (world heights); `met`: what it ended at (0: the ground or water;
/// `None`: nothing), and `on` how much farther it would have gone from there.
pub fn line(
    tick: u64,
    effect: u32,
    (source, from): (Entity, [f32; 3]),
    to: [f32; 3],
    on: [f32; 3],
    met: Option<Entity>,
    seed: u32,
) {
    ae_sdk::channel::send_value(
        FX_CHANNEL,
        &FxRecord {
            start: tick,
            expires: tick + 1,
            pos: from,
            from: source.0,
            dir: on,
            scale: 1.0,
            effect,
            seed,
            flags: FX_LINE | if met.is_some() { 0 } else { FX_MISSED },
            local: to,
            to: met.map_or(0, |e| e.0),
            ..FxRecord::default()
        },
    );
}

/// Start effect `effect` (an index, [`data::effect_id`]) at `tick`. A
/// system that starts a lasting one issues a spawn command.
pub fn spawn(tick: u64, effect: u32, at: At) {
    let life = data::effect(effect).life;
    if life == 0 {
        ae_sdk::channel::send_value(
            FX_CHANNEL,
            &FxRecord {
                id: 0,
                start: tick,
                expires: tick + 1,
                ack: 0,
                pos: at.pos,
                scale: at.scale,
                dir: at.dir,
                depth: at.depth,
                from: at.from.0,
                to: at.to.0,
                effect,
                seed: at.seed,
                flags: at.flags(),
                local: at.local.unwrap_or_default(),
            },
        );
        return;
    }
    lasting(tick, tick + life, effect, at);
}

/// Start lasting effect `effect` at `tick` so far into it that it ends at
/// `ends` (one shorter than that ends sooner).
pub fn spawn_until(tick: u64, ends: u64, effect: u32, at: At) {
    let life = data::effect(effect).life;
    assert!(life > 0, "an effect of no `life` ends as it starts");
    let start = ends.saturating_sub(life).min(tick);
    lasting(start, start + life, effect, at);
}

fn lasting(start: u64, ends: u64, effect: u32, at: At) {
    Spawn::new()
        .with(&Fx {
            start,
            pos: at.pos,
            scale: at.scale,
            dir: at.dir,
            depth: at.depth,
            from: at.from,
            to: at.to,
            effect,
            seed: at.seed,
            flags: at.flags(),
            local: at.local.unwrap_or_default(),
        })
        .with(&Expires { at: ends })
        .submit();
}
