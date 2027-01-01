//! Aircraft: what one can do ([`Airframe`], content) and how it flies now
//! ([`Aloft`], [`Pilot`]). The game's `air` moves them; nav has no part in it.

use ae_sdk::{Component, Entity};

/// What an aircraft can do (content data). It flies: it has no `NavAgent`, and
/// its `Ground` is the height of its middle, level, not the ground under it.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Component)]
pub struct Airframe {
    /// [`airframe`].
    pub kind: u32,
    /// How fast it goes about its way, and at most, metres a second.
    pub cruise: f32,
    pub top: f32,
    /// How high it goes over the ground and the water, metres.
    pub altitude: f32,
    /// The most its engine pushes, metres a second squared: a jet's along its
    /// nose, a gunship's to the side, by leaning into it.
    pub thrust: f32,
    /// The slowest a jet's wings carry it on the level, metres a second, and
    /// the most lift they stand, in weights (a gunship: 0).
    pub stall: f32,
    pub load: f32,
    /// How fast it rolls (a jet) or turns about up (a gunship), radians a
    /// second.
    pub roll: f32,
    /// The most a gunship climbs and sinks at, metres a second (a jet: 0).
    pub climb: f32,
    /// How far off its nose each weapon slot shoots, degrees: a gun that is
    /// fixed a few, a turret 180.
    pub cone_0: f32,
    pub cone_1: f32,
    pub cone_2: f32,
}

/// [`Airframe::kind`].
pub mod airframe {
    /// Flies by its wings: it must keep going.
    pub const JET: u32 = 1;
    /// Hangs from its rotors.
    pub const GUNSHIP: u32 = 2;
}

/// How an aircraft moves (`fly` writes it): what has one is in the air. Points
/// and directions are the world's: nav x, height, nav y. All zeros: it has just
/// been made.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Component)]
#[component(view = "los", interpolated)]
pub struct Aloft {
    /// Metres a second.
    pub vel: [f32; 3],
    /// Radians a second: a gunship's turn; a jet's roll about its nose alone, in
    /// the first.
    pub spin: [f32; 3],
    /// The height of its middle (0: not in the air yet).
    pub height: f32,
    /// The top of the ground or the water under it.
    pub ground: f32,
    /// How hard its wings or rotors pull, in weights.
    pub pull: f32,
    /// [`aloft`].
    pub state: u32,
}

/// [`Aloft::state`].
pub mod aloft {
    pub const FLIES: u32 = 0;
    /// Killed: it falls.
    pub const FALLS: u32 = 1;
    /// It has met the ground.
    pub const DOWN: u32 = 2;
}

/// What an aircraft's pilot is about, and what they ask of it. All zeros: it
/// has just been made.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Component)]
pub struct Pilot {
    /// Whom it is after (0: nobody).
    pub prey: Entity,
    /// The tick `mode` began in, and the one it lasts until at least.
    pub since: u64,
    pub until: u64,
    /// [`pilot`].
    pub mode: u32,
    /// Which way it goes round things: 1 or -1.
    pub side: f32,
    /// What the pilot asks for: a jet, the direction to fly in and how fast; a
    /// gunship, a velocity.
    pub want: [f32; 3],
    pub speed: f32,
    /// Where a gunship is to look (nav x, y; a unit vector).
    pub face: [f32; 2],
    /// The highest of what is under it and ahead of it.
    pub floor: f32,
    /// The place it keeps about with no orders.
    pub home: [f32; 2],
    /// How far the map goes from 0 along nav x and y.
    pub edge: [f32; 2],
    /// How many ticks an unarmed one still stays where it was sent before it
    /// goes on patrol again.
    pub rests: u32,
}

/// [`Pilot::mode`].
pub mod pilot {
    /// Made in this tick: not in the air yet.
    pub const NEW: u32 = 0;
    /// On its way, or about its place.
    pub const CRUISE: u32 = 1;
    /// After another aircraft.
    pub const CHASE: u32 = 2;
    /// Turning away from what is coming at it.
    pub const EVADE: u32 = 3;
    /// Straight on, to get room and speed for the next turn.
    pub const EXTEND: u32 = 4;
    /// Straight at what it bombs.
    pub const BOMB: u32 = 5;
    /// Shooting at the ground from about it.
    pub const STRAFE: u32 = 6;
    /// Unarmed, and going round what may shoot it.
    pub const SHY: u32 = 7;
}

/// A shot that steers at an aircraft: where it is and how it goes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Component)]
#[component(event)]
pub struct Inbound {
    pub target: Entity,
    pub pos: [f32; 3],
    pub vel: [f32; 3],
}
