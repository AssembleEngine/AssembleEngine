//! Starting an effect ([`spawn`]): by its `life` in `effects.json`, a
//! record on the [`FX_CHANNEL`] (no lifetime: the client shows it if its
//! player sees it that tick) or an entity of its own ([`Fx`] and an
//! `Expires`) that the stream systems send once the player sees it, for
//! as long as it lasts.

use crate::data;
use crate::{FX_ATTACHED, FX_CHANNEL, Fx, FxRecord};
use ae_sdk::expire::Expires;
use ae_sdk::{Entity, Spawn};

/// Where an effect starts and what varies it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct At {
    /// World nav x, the height above the ground point, nav y.
    pub pos: [f32; 3],
    pub dir: [f32; 3],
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
                depth: 0.0,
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
    Spawn::new()
        .with(&Fx {
            start: tick,
            pos: at.pos,
            scale: at.scale,
            dir: at.dir,
            depth: 0.0,
            from: at.from,
            to: at.to,
            effect,
            seed: at.seed,
            flags: at.flags(),
            local: at.local.unwrap_or_default(),
        })
        .with(&Expires { at: tick + life })
        .submit();
}
