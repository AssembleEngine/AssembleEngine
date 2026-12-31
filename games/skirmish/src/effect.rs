//! Starting an effect ([`spawn`]): by its `life` in `effects.json`, a
//! record on the [`FX_CHANNEL`] (no lifetime: the client shows it if its
//! player sees it that tick) or an entity of its own ([`Fx`] and an
//! `Expires`) that the stream systems send once the player sees it, for
//! as long as it lasts.
//!
//! A script [`hold`]s an effect that has no end of its own (`held` in
//! `effects.json`): it is on for as long as the script keeps the [`Held`],
//! so what drops the script's part (a race lost, its unit's death) ends it.

use crate::{
    FX_AIR, FX_ATTACHED, FX_BONE_SHIFT, FX_CHANNEL, FX_HELD, FX_JOINT, FX_LINE, FX_MISSED, FX_SURFACE, Fx, FxRecord,
    FxSlots,
};
use crate::{data, flight};
use ae_sdk::expire::Expires;
use ae_sdk::nav::Position;
use ae_sdk::script::{self, Unit};
use ae_sdk::{Entity, Run, Spawn, despawn, system};

/// Where an effect starts and what varies it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct At {
    /// World nav x, the height above the ground point, nav y (under the
    /// water, with `depth`: added to the height `depth` below the surface).
    pub pos: [f32; 3],
    /// Which way the gun points or the shot came ([`came`]), for the layers
    /// that are aimed; 0: none.
    pub dir: [f32; 3],
    /// Metres below the water's surface (0: at or above it).
    pub depth: f32,
    /// Over water the height is over its surface ([`FX_SURFACE`]).
    pub afloat: bool,
    /// It goes off in the air, at `pos`'s height ([`FX_AIR`]).
    pub air: bool,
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
    /// And there on this bone, `dir` from it ([`crate::FX_JOINT`]).
    pub bone: Option<u16>,
}

impl At {
    pub fn new(pos: [f32; 3], scale: f32, seed: u32) -> Self {
        Self {
            pos,
            dir: [0.0; 3],
            depth: 0.0,
            afloat: false,
            air: false,
            scale,
            seed,
            from: Entity(0),
            to: Entity(0),
            local: None,
            bone: None,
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

    /// Its ground point is at the height `y`: over water that is so far under the
    /// surface, or on it.
    pub fn over(self, y: f32) -> Self {
        let depth = flight::water_at(self.pos[0], self.pos[2]).1.map(|s| s - y);
        Self {
            depth: depth.unwrap_or(0.0).max(0.0),
            afloat: depth.is_some_and(|d| d <= 0.0),
            ..self
        }
    }

    /// It stays on `bone` as that moves, `offset` from it (metres, in the
    /// unit's axes at rest); for an effect with a fire.
    pub fn joint(self, bone: u16, offset: [f32; 3]) -> Self {
        Self {
            bone: Some(bone),
            dir: offset,
            ..self
        }
    }

    fn flags(&self) -> u32 {
        let on = if self.local.is_some() { FX_ATTACHED } else { 0 };
        let afloat = if self.afloat { FX_SURFACE } else { 0 };
        let air = if self.air { FX_AIR } else { 0 };
        on | afloat | air | self.bone.map_or(0, |b| FX_JOINT | (b as u32) << FX_BONE_SHIFT)
    }
}

/// Which way what `owner` shot came to `to` (x, z), for a hit's effect: level,
/// from where it stands now, and 1 long (how far off it stands is not for
/// everyone who sees the hit). 0 once it is gone.
pub fn came(run: &Run, owner: Entity, to: [f32; 2]) -> [f32; 3] {
    let Some(p) = run.get_of::<Position>(owner) else {
        return [0.0; 3];
    };
    let (x, z) = (to[0] - p.x, to[1] - p.y);
    let long = ae_sdk::math::sqrt(x * x + z * z);
    if long < 0.01 {
        return [0.0; 3];
    }
    [x / long, 0.0, z / long]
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
    let data::EffectDef { life, held } = *data::effect(effect);
    assert!(!held, "a script holds a `held` effect");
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

/// An effect that is on for as long as the script keeps this.
#[must_use = "dropped, it stops at once"]
pub struct Held {
    slot: usize,
}

/// Start `held` effect `effect` on `u`, until the script drops what this
/// gives. With a `life` it is started so far into it that it has run its
/// whole `life` in `ms`: for one that builds up to something. At most
/// [`FX_SLOTS`](crate::FX_SLOTS) at once.
pub fn hold(u: Unit, effect: u32, at: At, ms: u32) -> Held {
    let data::EffectDef { life, held } = *data::effect(effect);
    assert!(held, "an effect a script holds is `held` in effects.json");
    let (slot, count) = u.update(|s: &mut FxSlots| {
        let free = s.counts.iter().position(|c| c & 1 == 0);
        let slot = free.expect("a script holds more effects than it has slots for");
        s.counts[slot] = s.counts[slot].wrapping_add(1);
        (slot, s.counts[slot])
    });
    let start = match life {
        0 => u.tick(),
        life => (u.tick() + ae_sdk::ms_ticks(ms)).saturating_sub(life).min(u.tick()),
    };
    Spawn::new()
        .with(&Fx {
            from: u.entity(),
            flags: at.flags() | FX_HELD,
            slot: slot as u32,
            count: count as u32,
            ..made(start, effect, at)
        })
        .submit();
    Held { slot }
}

impl Drop for Held {
    fn drop(&mut self) {
        // Dropped after its unit went, it has ended with that.
        if script::polling() {
            let slot = self.slot;
            Unit::default().update(|s: &mut FxSlots| s.counts[slot] = s.counts[slot].wrapping_add(1));
        }
    }
}

/// The held effects go with their owners, and end when their scripts let go of
/// them or the owners are gone.
#[system(write(Fx), get(FxSlots, Position))]
pub fn held(run: &Run) {
    let (effects, ids) = (run.write::<Fx>(), run.entities());
    for i in run.rows() {
        let e = &mut effects[i];
        if e.flags & FX_HELD == 0 {
            continue;
        }
        let slots = run.get_of::<FxSlots>(e.from);
        if slots.is_none_or(|s| s.counts[e.slot as usize] as u32 != e.count) {
            despawn(ids[i]);
        } else if e.flags & FX_ATTACHED != 0
            && let Some(p) = run.get_of::<Position>(e.from)
        {
            (e.pos[0], e.pos[2]) = (p.x, p.y);
        }
    }
}

fn lasting(start: u64, ends: u64, effect: u32, at: At) {
    Spawn::new()
        .with(&made(start, effect, at))
        .with(&Expires { at: ends })
        .submit();
}

fn made(start: u64, effect: u32, at: At) -> Fx {
    Fx {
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
        slot: 0,
        count: 0,
    }
}
