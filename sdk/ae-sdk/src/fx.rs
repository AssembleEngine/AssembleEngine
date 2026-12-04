//! Effects at joints (feature `fx`, M14): an [`Effect`] event emitted where
//! a bone is, with its direction and a seed, for the view to turn into
//! particles. The sim knows no renderer indices: `effect` is the
//! [`name_id`](crate::abi::name_id) of the effect's name.
//!
//! Opt-in, as `aim` (every event a module declares takes an entity id in
//! it), and it pulls `aim` in: an effect is placed by the unit's
//! [`Orientation`](crate::aim::Orientation) and [`bone_world`].

use crate::Entity;
use crate::abi;
use crate::aim::{Orientation, bone_world};
use crate::anim::Axis;
use crate::nav::{Body, Position};
use crate::{Component, Event};

/// A particle effect at a bone, in the world: the event a game's system
/// emits (`emits(Effect)`) at the tick it happens. The view starts it when
/// it draws that tick.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Component)]
#[component(event)]
pub struct Effect {
    /// The unit the effect belongs to (a flash's light rides it).
    pub entity: Entity,
    /// The tick it was emitted at.
    pub tick: u64,
    /// World nav x, the height above the unit's ground point, nav y
    /// (`aim::bone_world`'s frame).
    pub pos: [f32; 3],
    /// The bone's world forward (a unit vector); zero for none.
    pub dir: [f32; 3],
    /// [`name_id`](crate::abi::name_id) of the effect's name (`"flash"`,
    /// `"fire"`, `"smoke"`, …).
    pub effect: u64,
    pub count: u32,
    /// Multiplies the effect's sizes, speeds and spread.
    pub scale: f32,
    /// Varies the particles between bursts: hashed from the entity, tick,
    /// effect and bone.
    pub seed: u32,
    /// The bone the effect is at.
    pub bone: u16,
    /// Reserved for directional effects; zero.
    pub flags: u16,
}

const _: () = assert!(<Effect as Event>::ID == abi::engine::EFFECT);
const _: () = assert!(size_of::<Effect>() == abi::query::EFFECT_BYTES);

/// [`EffectRow::flags`].
pub mod row {
    /// The effect is over water (the map's water at its cell as the map
    /// starts, `nav::start_water`).
    pub const WATER: u32 = 1;
}

/// An [`Effect`] as a row of a player's render world: what a stream
/// system ([`show`]) puts there of the effects its player sees, for the
/// client to start. No sim entity has one.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Component)]
pub struct EffectRow {
    /// The unit the effect belongs to.
    pub entity: Entity,
    /// The tick it was emitted at.
    pub tick: u64,
    /// [`name_id`](crate::abi::name_id) of the effect's name.
    pub effect: u64,
    /// As [`Effect::pos`]: world nav x, the height above the unit's ground
    /// point, nav y.
    pub pos: [f32; 3],
    pub dir: [f32; 3],
    pub count: u32,
    pub scale: f32,
    pub seed: u32,
    /// Metres below the water's surface (a diving unit's `Dive`); 0 at or
    /// above it.
    pub depth: f32,
    /// [`row`] flags.
    pub flags: u32,
    pub bone: u32,
}

impl EffectRow {
    pub fn of(e: &Effect, depth: f32, flags: u32) -> Self {
        Self {
            entity: e.entity,
            tick: e.tick,
            effect: e.effect,
            pos: e.pos,
            dir: e.dir,
            count: e.count,
            scale: e.scale,
            seed: e.seed,
            depth,
            flags,
            bone: e.bone as u32,
        }
    }
}

/// From a stream system: the effects emitted at tick `since` or later
/// that the engine's stream host system `host(fx_view)` still keeps (the
/// last `abi::query::FX_KEEP_TICKS` ticks), in the order the ticks emitted
/// them. Schedule `host(fx)` in the tick and `host(fx_view)` before the
/// stream systems.
pub fn recent(since: u64) -> Vec<Effect> {
    const PAGE: usize = 4096 / abi::query::EFFECT_BYTES;
    let op = abi::name_id(abi::query::FX_RECENT);
    let mut out: Vec<Effect> = Vec::new();
    loop {
        let mut input = [0u8; 16];
        input[..8].copy_from_slice(&since.to_le_bytes());
        input[8..12].copy_from_slice(&(out.len() as u32).to_le_bytes());
        out.reserve(PAGE);
        // SAFETY: the host writes at most `PAGE` whole effects into the
        // spare capacity; `set_len` covers only what it wrote.
        let n = unsafe {
            let at = out.as_mut_ptr().add(out.len());
            crate::host::ae_query(
                op,
                input.as_ptr() as usize as u32,
                16,
                at as usize as u32,
                (PAGE * abi::query::EFFECT_BYTES) as u32,
            )
        };
        assert!(
            n != abi::query::MISSING,
            "no effects to stream: schedule `host(fx_view)` and ask from a stream system"
        );
        let k = n as usize / abi::query::EFFECT_BYTES;
        // SAFETY: see above.
        unsafe { out.set_len(out.len() + k) };
        if k < PAGE {
            return out;
        }
    }
}

/// From a stream system: `rows` into its player's render world, one row
/// each under a made-up id: indices from [`Run::spare_index`] on (above
/// every live sim entity's), generation 0. One stream system a frame may
/// show effects.
pub fn show(run: &crate::Run, rows: &[EffectRow]) {
    use crate::stream::Batch;
    if rows.is_empty() {
        return;
    }
    let first = run.spare_index() as u64;
    let ids: Vec<u64> = (first..first + rows.len() as u64).collect();
    let mut batch = Batch::new();
    let r = batch.reserve(&[<EffectRow as Component>::ID], rows.len());
    batch.copy(r, abi::stream::ENTITIES, 0, ids.as_ptr().cast(), rows.len());
    batch.copy(r, 0, 0, rows.as_ptr().cast(), rows.len());
    batch.submit();
}

/// The seed of an effect: a deterministic hash of `(entity, tick, effect,
/// bone)`, so two effects of one kind from different bones in one tick
/// differ (splitmix64's finaliser over the four).
pub fn seed(entity: Entity, tick: u64, effect: u64, bone: u16) -> u32 {
    let mix = |mut h: u64| {
        h ^= h >> 30;
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= h >> 27;
        h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^ (h >> 31)
    };
    (mix(mix(mix(mix(entity.0) ^ tick) ^ effect) ^ bone as u64) >> 32) as u32
}

/// Emit an [`Effect`] at `bone` of `unit` (on model `model`) at `tick`:
/// its origin, plus `offset` in the unit-frame axes as the bone carries
/// them (`BoneWorld::point`, so `0.3 * Axis::FORWARD.v` puts it at a muzzle
/// ahead of the bone). `effect` is the name's
/// [`name_id`](crate::abi::name_id); the emitting system declares
/// `emits(Effect)` and `get(BoneId, BoneAnim)`. A script's poll uses
/// [`Unit::effect_at`](crate::script::Unit::effect_at).
#[allow(clippy::too_many_arguments)]
pub fn effect_at(
    unit: Entity,
    model: u64,
    tick: u64,
    bone: u16,
    offset: [f32; 3],
    pos: &Position,
    body: &Body,
    orientation: &Orientation,
    effect: u64,
    count: u32,
    scale: f32,
) {
    let at = bone_world(unit, model, bone, tick, pos, body, orientation);
    let o = at.point(offset);
    let dir = at.dir(Axis::FORWARD);
    crate::emit(&Effect {
        entity: unit,
        tick,
        pos: [at.pos[0] + o[0], at.pos[1] + o[1], at.pos[2] + o[2]],
        dir,
        effect,
        count,
        scale,
        seed: seed(unit, tick, effect, bone),
        bone,
        flags: 0,
    });
}

#[cfg(feature = "script")]
impl crate::script::Unit {
    /// Emit an [`Effect`] at `bone` of the polled unit: its entity, tick
    /// and model (`Layers`), and its `Position`, `Body` and `Orientation`
    /// (terms of the resuming system). See [`effect_at`].
    pub fn effect_at(&self, bone: u16, offset: [f32; 3], effect: u64, count: u32, scale: f32) {
        effect_at(
            self.entity(),
            self.get::<crate::anim::Layers>().model,
            self.tick(),
            bone,
            offset,
            &self.get::<Position>(),
            &self.get::<Body>(),
            &self.get::<Orientation>(),
            effect,
            count,
            scale,
        );
    }
}
