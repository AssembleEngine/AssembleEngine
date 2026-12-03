//! Skirmish's components and events: the data its sim module declares.
//!
//! They live apart from the game's systems so other modules that read the
//! sim's data (the client module, `client/skirmish`) share the definitions.

#![no_std]

use ae_sdk::{Component, Entity};

/// Hit points.
#[repr(C)]
#[derive(Clone, Copy, Component)]
#[component(view = "los")]
pub struct Health {
    pub hp: u32,
    pub max: u32,
}

/// How clients draw the unit (an index into their looks; content data).
#[repr(C)]
#[derive(Clone, Copy, Component)]
#[component(view = "los")]
pub struct Look {
    pub class: u32,
}

/// A ghost: a row of a player's render world showing where that player
/// last saw an enemy building, not where it is (`tick`: when). Only the
/// stream systems make them; no sim entity has one.
#[repr(C)]
#[derive(Clone, Copy, Component)]
pub struct Ghost {
    #[field(unhashed)]
    pub tick: u32,
}

/// Damage taken off every hit (a hit does at least 1).
#[repr(C)]
#[derive(Clone, Copy, Component)]
pub struct Armor {
    pub value: u32,
}

/// A unit's weapon, as content gives it.
#[repr(C)]
#[derive(Clone, Copy, Component)]
pub struct Weapon {
    pub range: f32,
    pub damage: u32,
    /// Ticks between shots.
    pub reload: u32,
}

/// Ticks until the unit's [`Weapon`] may fire again (0: ready). Every unit
/// with a `Weapon` has one (content).
#[repr(C)]
#[derive(Clone, Copy, Component)]
pub struct WeaponCooldown {
    pub ticks: u32,
}

/// A unit's target: the nearest enemy in weapon range (`Entity(0)`:
/// none) and where it was this tick.
#[repr(C)]
#[derive(Clone, Copy, Component)]
pub struct Aim {
    pub target: Entity,
    pub x: f32,
    pub y: f32,
}

/// A factory with its own economy. Only its owner sees it: what it builds
/// is content, which every player knows from its `Def`.
#[repr(C)]
#[derive(Clone, Copy, Component)]
#[component(view = "owner")]
pub struct Factory {
    /// The defs it builds, in turn (0: none).
    pub builds: u64,
    pub builds_2: u64,
    pub builds_3: u64,
    pub metal: u32,
    pub income: u32,
    pub cost: u32,
    pub build_ticks: u32,
    /// Ticks into the unit being built (0: idle).
    pub progress: u32,
    /// Which of its defs it builds next (0, 1, 2).
    pub next: u32,
    /// The tick it starts earning metal (the match opens with its
    /// starting units alone).
    pub start_tick: u32,
    pub reserved: u32,
}

/// A unit's command queue: up to [`QUEUE`] commands (`kind`, `x`, `y`;
/// the head first) and what it is doing about the head (`state`). All
/// zeros is a unit fresh from the factory ([`state::NEW`]).
#[repr(C)]
#[derive(Clone, Copy, Component)]
#[component(view = "owner")]
pub struct Queue {
    pub kind: [u32; QUEUE],
    pub x: [f32; QUEUE],
    pub y: [f32; QUEUE],
    pub len: u32,
    pub state: u32,
    /// The enemy being chased or held against ([`state::CHASE`], [`state::HOLD`]).
    pub target: Entity,
    /// Tick of the last nav order.
    pub since: u64,
    /// Where the last nav order sent it.
    pub ox: f32,
    pub oy: f32,
}

pub const QUEUE: usize = 4;

/// [`Queue::state`].
pub mod state {
    /// Fresh from the factory: gets its rally order.
    pub const NEW: u32 = 0;
    /// Nothing ordered to nav for the head (an empty queue: idle).
    pub const IDLE: u32 = 1;
    /// Ordered to the head's point.
    pub const HEADING: u32 = 2;
    /// Attack-moving, diverted toward an enemy out of range.
    pub const CHASE: u32 = 3;
    /// Attack-moving, stopped with an enemy in range.
    pub const HOLD: u32 = 4;
}

/// A player's command for one of their units ([`UnitCommand::kind`]).
pub mod command {
    /// Go to `(x, y)`, ignoring enemies on the way.
    pub const MOVE: u32 = 1;
    /// Go to `(x, y)`, engaging every enemy that comes within acquisition
    /// range (the game's `ACQUIRE` × weapon range) on the way, then going on.
    pub const ATTACK: u32 = 2;
    /// Clear the queue and stop.
    pub const STOP: u32 = 3;
}

/// A command for a unit (sent by players and bots as tick commands):
/// `append` 0 replaces the queue, 1 adds to its end (dropped when full).
/// Commands for entities that are gone or have no queue are ignored.
#[repr(C)]
#[derive(Clone, Copy, Component)]
#[component(event, command)]
pub struct UnitCommand {
    pub entity: Entity,
    pub kind: u32,
    pub append: u32,
    pub x: f32,
    pub y: f32,
}

/// The match: the winning allyteam (`NO_WINNER` until decided) and when,
/// and where each allyteam's base is (every player knows).
#[repr(C)]
#[derive(Clone, Copy, Component)]
#[component(view = "always")]
pub struct Match {
    pub winner: u32,
    pub reserved: u32,
    pub ended_at: u64,
    pub base_x: [f32; ALLIES as usize],
    pub base_y: [f32; ALLIES as usize],
}

/// Allyteam `ally`'s base, published every tick by `bases` (from `Match`).
#[repr(C)]
#[derive(Clone, Copy, Component)]
#[component(event)]
pub struct Base {
    pub ally: u32,
    pub x: f32,
    pub y: f32,
}

pub const NO_WINNER: u32 = u32::MAX;
pub const DRAW: u32 = u32::MAX - 1;

#[repr(C)]
#[derive(Clone, Copy, Component)]
#[component(event)]
pub struct Presence {
    pub entity: Entity,
    pub ally: u32,
    pub radius: f32,
    pub x: f32,
    pub y: f32,
}

/// This tick's [`Presence`]s in the game's `Near` order: by allyteam and cell
/// (`key`), then as `scan` emitted them (`seq`, the `Presence`'s index).
/// `sort_seen` sorts them once a tick; the readers run once a row range
/// and would each sort them again.
#[repr(C)]
#[derive(Clone, Copy, Component)]
#[component(event)]
pub struct Seen {
    pub key: u64,
    pub entity: Entity,
    pub ally: u32,
    pub radius: f32,
    pub x: f32,
    pub y: f32,
    pub seq: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Component)]
#[component(event)]
pub struct DamageRequest {
    pub target: Entity,
    pub amount: u32,
    /// The shooter's allyteam.
    pub ally: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Component)]
#[component(event)]
pub struct Damage {
    pub target: Entity,
    pub amount: u32,
    pub ally: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Component)]
#[component(event)]
pub struct FactoryCount {
    pub ally: u32,
    pub count: u32,
}

pub const ALLIES: u32 = 2;
