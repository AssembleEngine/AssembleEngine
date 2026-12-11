//! Effects at joints (feature `fx`, M14): where a bone of a unit is in the
//! world, for an effect there ([`at_bone`]), and effect seeds ([`seed`]).
//! What an effect is and how it reaches the client is the game's (a
//! `channel` record, or an entity of its own).
//!
//! Opt-in, as `aim`, and it pulls `aim` in: a point is placed by the
//! unit's [`Orientation`] and [`bone_world`].

use crate::Entity;
use crate::aim::{Orientation, bone_world};
use crate::anim::Axis;
use crate::nav::{Body, Ground, Position};

/// A point at a bone, in the world: world nav x, the height above the
/// unit's ground point, nav y (`aim::bone_world` with `Ground::default()`:
/// the client lifts an effect by the terrain under it), and the bone's
/// world forward (a unit vector).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BonePoint {
    pub pos: [f32; 3],
    pub dir: [f32; 3],
    /// The point in the unit's frame (x forward, y up, z right) from its
    /// ground point: where on the unit it is, for an effect that moves
    /// with the unit as drawn.
    pub local: [f32; 3],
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

/// `bone` of `unit` (on model `model`) at `tick`: its origin plus `offset`
/// in the unit-frame axes as the bone carries them (`BoneWorld::point`, so
/// `0.3 * Axis::FORWARD.v` is a muzzle ahead of the bone), and its
/// forward. The calling system declares `get(BoneId, BoneAnim)`. A
/// script's poll uses [`Unit::at_bone`](crate::script::Unit::at_bone).
#[allow(clippy::too_many_arguments)]
pub fn at_bone(
    unit: Entity,
    model: u64,
    tick: u64,
    bone: u16,
    offset: [f32; 3],
    pos: &Position,
    body: &Body,
    orientation: &Orientation,
) -> BonePoint {
    let at = bone_world(unit, model, bone, tick, pos, body, orientation, &Ground::default());
    let o = at.point(offset);
    let p = [at.pos[0] + o[0], at.pos[1] + o[1], at.pos[2] + o[2]];
    BonePoint {
        pos: p,
        dir: at.dir(Axis::FORWARD),
        local: local(pos, orientation, p),
    }
}

/// `point` (nav x, the height above the unit's ground point, nav y) in
/// the frame of the unit at `pos` with `orientation`, from its ground
/// point.
pub fn local(pos: &Position, orientation: &Orientation, point: [f32; 3]) -> [f32; 3] {
    orientation.to_unit([point[0] - pos.x, point[1], point[2] - pos.y])
}

#[cfg(feature = "script")]
impl crate::script::Unit {
    /// [`at_bone`] of the polled unit: its entity, tick and model
    /// (`Layers`), and its `Position`, `Body` and `Orientation` (terms of
    /// the resuming system).
    pub fn at_bone(&self, bone: u16, offset: [f32; 3]) -> BonePoint {
        at_bone(
            self.entity(),
            self.get::<crate::anim::Layers>().model,
            self.tick(),
            bone,
            offset,
            &self.get::<Position>(),
            &self.get::<Body>(),
            &self.get::<Orientation>(),
        )
    }
}
