//! Solids and segments against them (feature `spatial`): a unit's or
//! building's [`Volume`], which the engine's `host(spatial)` reads, and
//! [`rays`], segments against the units' volumes, the ground and the water
//! (`ae_abi::query::SPATIAL_RAYS`).
//!
//! World points are `[x, height, y]`: the nav plane's x, the height and the
//! nav plane's y (the renderer's x, y, z; `Orientation`'s world).

use crate::{Component, Entity, abi};

pub use abi::volume::{
    BOX as VOLUME_BOX, CYLINDER as VOLUME_CYLINDER, ELLIPSOID as VOLUME_ELLIPSOID, FIT as VOLUME_FIT,
    SPHERE as VOLUME_SPHERE, WHILE_DYING as VOLUME_WHILE_DYING,
};

/// A unit's or building's volume (content data, in its frame: x forward, y
/// up, z right, from its ground point): a [`VOLUME_SPHERE`] (radius
/// `half[0]`), [`VOLUME_BOX`] (half extents), [`VOLUME_CYLINDER`] (about its
/// up: radius `half[0]`, half height `half[1]`) or [`VOLUME_ELLIPSOID`]
/// (semi-axes), centred at `centre`. [`VOLUME_FIT`] (the default, all
/// zeros) is fitted by the game once the row exists; until then the engine
/// takes it as an upright cylinder of the body's radius, as tall as it is
/// wide, standing on the ground point. With [`VOLUME_WHILE_DYING`] in its
/// `shape` rays and shots meet the unit while it dies too.
///
/// `host(spatial)` places it at the row's ground point (`Position`,
/// `Ground::y`) turned by its `Orientation` (none: upright, facing nav +x),
/// as the last tick left them where a later system of the tick writes them.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Component)]
#[component(view = "los")]
pub struct Volume {
    pub shape: u32,
    pub centre: [f32; 3],
    pub half: [f32; 3],
}

const _: () = assert!(<Volume as Component>::ID == abi::engine::VOLUME);

/// A solid that stands still and stops shots: a rock, a wall. Of `shape`
/// (as [`Volume`]'s, but [`VOLUME_FIT`]) and `half`, turned by the unit
/// quaternion `rot`, its middle `centre` from the point at its entity's
/// `Position` and the world height `foot`, in its own frame. The height is its
/// own and not the ground's: where the ground under it changes, the game
/// moves it.
///
/// `host(cover)` gathers them and `host(spatial)` answers for them: a ray or a
/// shot with [`collide::NEUTRAL`] ends on one ([`HIT_COVER`]), but for one it
/// starts inside (a gun pushed into a rock shoots out of it). No search for
/// units finds them.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Component)]
pub struct Cover {
    pub rot: [f32; 4],
    pub centre: [f32; 3],
    pub half: [f32; 3],
    pub foot: f32,
    pub shape: u32,
}

const _: () = assert!(<Cover as Component>::ID == abi::engine::COVER);

/// What a ray may hit ([`Ray::flags`]): a mask of these bits, a weapon's
/// `collide` as it is (`ae_sdk::weapons::collide` re-exports them).
pub use abi::collide;
/// What a ray hit ([`RayHit::kind`]).
pub const HIT_NONE: u32 = abi::query::HIT_NONE;
pub const HIT_UNIT: u32 = abi::query::HIT_UNIT;
pub const HIT_GROUND: u32 = abi::query::HIT_GROUND;
pub const HIT_WATER: u32 = abi::query::HIT_WATER;
pub const HIT_NEAR: u32 = abi::query::HIT_NEAR;
pub const HIT_SHOT: u32 = abi::query::HIT_SHOT;
pub const HIT_COVER: u32 = abi::query::HIT_COVER;

/// A segment from `from` to `to` (world points), never hitting `skip` (the
/// shooter; `Entity(0)`: none), hitting what `flags` allows ([`collide`]
/// bits): a unit only when its relation to the shooter, of allyteam `ally`,
/// is in it ([`collide::relation`]: a unit of `ally` is
/// [`collide::ALLY`], one of another allyteam [`collide::ENEMY`], one of
/// none [`collide::NEUTRAL`], as [`Cover`] is; `skip` is never hit, so
/// [`collide::OWN`] matches nothing).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Ray {
    pub from: [f32; 3],
    pub to: [f32; 3],
    pub skip: Entity,
    pub flags: u32,
    pub ally: u32,
}

/// A ray's first hit: what (`kind`, and the unit for [`HIT_UNIT`]), where
/// along the segment (`toi`, 0..=1) and the point there.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RayHit {
    pub entity: Entity,
    pub toi: f32,
    pub kind: u32,
    pub point: [f32; 3],
    pub reserved: u32,
}

const _: () = assert!(size_of::<Ray>() == abi::query::RAY_BYTES && size_of::<RayHit>() == abi::query::HIT_BYTES);

impl RayHit {
    pub fn is_hit(&self) -> bool {
        self.kind != HIT_NONE
    }
}

/// Each ray's first hit among the units' volumes, the ground and the water
/// (by its flags and allyteam), into `out[k]` for `rays[k]` (`out` at least as long),
/// from the index `host(spatial)` built last: a module that calls this lists
/// `host(spatial)` in its `schedule!`, and a system that wants this tick's
/// positions runs after it. The first hit is the least by (toi, kind,
/// entity). Any number of rays: they go in calls of
/// `ae_abi::query::MAX_RAYS`. Traps without a spatial index, on a
/// non-finite or huge coordinate, or on a flag outside [`collide::ALL`].
pub fn rays(rays: &[Ray], out: &mut [RayHit]) {
    assert!(out.len() >= rays.len(), "{} hits for {} rays", out.len(), rays.len());
    let op = abi::name_id(abi::query::SPATIAL_RAYS);
    for (batch, hits) in rays
        .chunks(abi::query::MAX_RAYS)
        .zip(out.chunks_mut(abi::query::MAX_RAYS))
    {
        let (input, n_in) = (batch.as_ptr() as usize as u32, size_of_val(batch) as u32);
        let n_out = (batch.len() * abi::query::HIT_BYTES) as u32;
        let n = unsafe { crate::host::ae_query(op, input, n_in, hits.as_mut_ptr() as usize as u32, n_out) };
        assert!(n == n_out, "the engine has no spatial rays (`ae_query` {n})");
    }
}
