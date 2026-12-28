//! Aiming in the world (feature `aim`, M14): a unit's [`Orientation`] (its
//! frame's orientation, synced), where its bones are in the world
//! ([`bone_world`]), and its [`Weapons`] (aim-from and fire-from bones, aim
//! requests and answers). Opt-in, as `nav`: every component compiled takes
//! an entity id in the module, used or not.

use crate::anim::math::{self, Mat3, norm, qconj, qmul, qnorm, qrot};
use crate::anim::{Axis, Bones, model_info, synced};
use crate::nav::{Body, Ground, Position};
use crate::{Component, Entity, abi};

/// A unit's orientation: the rotation from its frame (x forward, y up, z
/// right: the model's) to the world's (nav x, up, nav y; the renderer's x,
/// y, z), a unit quaternion (x, y, z, w). Synced and saved; whoever places
/// the unit writes it (the game; later the movement service). Tilt is
/// allowed. Identity: facing nav +x, upright.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Component)]
#[component(view = "los", interpolated)]
pub struct Orientation {
    pub rot: [f32; 4],
}

const _: () = assert!(<Orientation as Component>::ID == abi::engine::ORIENTATION);

impl Default for Orientation {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Orientation {
    pub const IDENTITY: Orientation = Orientation {
        rot: [0.0, 0.0, 0.0, 1.0],
    };

    /// Upright, turned to the ground direction `(dx, dy)` (nav; need not be
    /// unit length; zero: [`Orientation::IDENTITY`]).
    pub fn along(dx: f32, dy: f32) -> Orientation {
        let len = crate::math::sqrt(dx * dx + dy * dy);
        if len == 0.0 {
            return Self::IDENTITY;
        }
        // The shortest turn from +x to (dx, 0, dy), about up.
        let (c, s) = (dx / len, dy / len);
        if c <= -1.0 + 1e-6 {
            return Orientation {
                rot: [0.0, 1.0, 0.0, 0.0],
            };
        }
        // Half-way vector: (1 + c, 0, s) normalised; the axis +x × it.
        let q = [0.0, -s, 0.0, 1.0 + c];
        let n = crate::math::sqrt(q[1] * q[1] + q[3] * q[3]);
        Orientation {
            rot: [0.0, q[1] / n, 0.0, q[3] / n],
        }
    }

    /// Turned further by `q` (in the unit's frame: a tilt about
    /// [`Axis::RIGHT`] is `rot · q`).
    pub fn then(self, q: [f32; 4]) -> Orientation {
        Orientation {
            rot: qnorm(qmul(self.rot, q)),
        }
    }

    /// A world direction in the unit's frame (by its full orientation).
    pub fn to_unit(&self, dir: [f32; 3]) -> [f32; 3] {
        qrot(qconj(self.rot), dir)
    }

    /// A direction in the unit's frame in the world.
    pub fn to_world(&self, dir: [f32; 3]) -> [f32; 3] {
        qrot(self.rot, dir)
    }
}

/// The rotation by `angle` radians about `axis` (a unit vector), as
/// [`Orientation::then`] takes it.
pub fn rotation(axis: [f32; 3], angle: f32) -> [f32; 4] {
    let a = norm(axis);
    let (s, c) = (crate::math::sin(angle * 0.5), crate::math::cos(angle * 0.5));
    [a[0] * s, a[1] * s, a[2] * s, c]
}

/// Weapons per unit in [`Weapons`].
pub const WEAPONS: usize = 4;

/// A unit's weapons as aiming sees them (the weapons system is the game's,
/// for now): per weapon, the bone its aim is measured from and the bone
/// shots leave from (the script writes them, and may alternate barrels by
/// changing `fire_from` after each shot), and its aim requests. Whoever
/// asks a weapon to aim ([`Weapons::ask`]) posts the `AIM` callin; the
/// script turns its bones and answers (`script::Unit::aim_request`,
/// `script::Unit::aimed`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Component)]
pub struct Weapons {
    pub aim_from: [u16; WEAPONS],
    pub fire_from: [u16; WEAPONS],
    /// The world direction each weapon is asked to point (unit length),
    /// three floats a weapon.
    pub dir: [f32; 3 * WEAPONS],
    /// Requests made, by weapon (one more with each new direction).
    pub asked: [u32; WEAPONS],
    /// The request the script last finished aiming for.
    pub aimed: [u32; WEAPONS],
}

const _: () = assert!(<Weapons as Component>::ID == abi::engine::WEAPONS);

impl Weapons {
    /// Ask weapon `w` to point along world direction `dir` (normalised
    /// here). Post `callin::AIM` with it.
    pub fn ask(&mut self, w: usize, dir: [f32; 3]) {
        let d = norm(dir);
        self.dir[3 * w..3 * w + 3].copy_from_slice(&d);
        self.asked[w] = self.asked[w].wrapping_add(1);
    }

    /// The direction weapon `w` was last asked to point.
    pub fn dir(&self, w: usize) -> [f32; 3] {
        [self.dir[3 * w], self.dir[3 * w + 1], self.dir[3 * w + 2]]
    }

    /// Weapon `w` has a request not yet answered.
    pub fn wants_aim(&self, w: usize) -> bool {
        self.asked[w] != self.aimed[w]
    }

    /// The script answers request `request` of weapon `w` (the `asked` it
    /// aimed for): aimed, unless a newer request came meanwhile.
    pub fn set_aimed(&mut self, w: usize, request: u32) {
        self.aimed[w] = request;
    }

    /// Weapon `w` points where it was last asked (its turns done): it may
    /// fire.
    pub fn is_aimed(&self, w: usize) -> bool {
        self.asked[w] != 0 && self.aimed[w] == self.asked[w]
    }
}

/// Where a bone is in the world ([`bone_world`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoneWorld {
    /// Its origin: nav x, height (the ground's `y` given to
    /// [`bone_world`] plus the bone's height above the unit's ground
    /// point), nav y.
    pub pos: [f32; 3],
    /// From the unit's frame at rest to the world, as the bone carries it
    /// (the unit's facing, and the bone's motion from its rest; scale and
    /// all), rows first.
    pub basis: Mat3,
}

impl BoneWorld {
    /// Where `axis` (in the unit's frame, as the bone was at rest: its
    /// pointing, e.g. [`Axis::FORWARD`]) points now, in the world.
    pub fn dir(&self, axis: Axis) -> [f32; 3] {
        assert!(!axis.bone, "BoneWorld::dir takes an axis in the unit's frame");
        norm(math::mat3_apply(&self.basis, axis.v))
    }

    /// `offset` in the unit-frame axes, as the bone carries them.
    pub fn point(&self, offset: [f32; 3]) -> [f32; 3] {
        math::mat3_apply(&self.basis, offset)
    }
}

/// Where `bone` of `unit` (on model `model`) is in the world at frame
/// `now`, for a unit at `pos`, of `body`'s radius, with `orientation`: the
/// sim's view of the pose ([`crate::anim::synced`]: custom bones and rest
/// locals; a clip-driven bone counts as at rest), the model fitted to the
/// unit's radius as the renderer draws it, from the unit's ground point at
/// `ground`'s height (the unit's [`Ground`]; `Ground::default()` gives
/// heights above the ground point). Where aim directions are measured
/// from, and shots leave from. The calling system declares `get(BoneId,
/// BoneAnim)`.
#[allow(clippy::too_many_arguments)]
pub fn bone_world(
    unit: Entity,
    model: u64,
    bone: u16,
    now: u64,
    pos: &Position,
    body: &Body,
    orientation: &Orientation,
    ground: &Ground,
) -> BoneWorld {
    bone_world_of(model, &Bones::of(unit), bone, now, pos, body, orientation, ground)
}

/// [`bone_world`] with the unit's custom bones read already.
#[allow(clippy::too_many_arguments)]
pub fn bone_world_of(
    model: u64,
    bones: &Bones,
    bone: u16,
    now: u64,
    pos: &Position,
    body: &Body,
    orientation: &Orientation,
    ground: &Ground,
) -> BoneWorld {
    let facing = math::quat_mat3(orientation.rot);
    let (Some(info), Some(s)) = (model_info(model), synced(model, bones, bone, now, false)) else {
        return BoneWorld {
            pos: [pos.x, ground.y, pos.y],
            basis: facing,
        };
    };
    let k = if info.footprint > 0.0 {
        body.radius / info.footprint
    } else {
        1.0
    };
    let p = [s.global[3] * k, s.global[7] * k, s.global[11] * k];
    let v = qrot(orientation.rot, p);
    let carried = math::mat3_mul(&math::mat3(&s.global), &math::mat3_inverse(&math::mat3(&s.rest_global)));
    BoneWorld {
        pos: [pos.x + v[0], ground.y + v[1], pos.y + v[2]],
        basis: math::mat3_mul(&facing, &carried),
    }
}
