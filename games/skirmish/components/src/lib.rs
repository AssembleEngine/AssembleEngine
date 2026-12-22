//! Skirmish's components and events: the data its sim module declares.
//!
//! They live apart from the game's systems so other modules that read the
//! sim's data (the client module, `client/skirmish`) share the definitions.

#![no_std]

extern crate alloc;

use alloc::vec::Vec;
use ae_sdk::vision::{Grid, Side};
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

/// How far a unit stays upright on a slope (content data, 0 to 1): 1
/// stands straight up, 0 leans to the ground's normal under it, between
/// them its up is `normalize(lerp(up, normal, 1 - u))`. `face` tilts the
/// unit's `Orientation` by it each tick; the client module scales a
/// floating hull's wave tilt by `1 - u`.
#[repr(C)]
#[derive(Clone, Copy, Component)]
#[component(view = "los")]
pub struct Upright {
    pub u: f32,
}

/// A unit's or building's volume, for picking and for the engine's
/// segment queries: `ae_sdk::spatial`'s, which the engine reads.
pub use ae_sdk::spatial::{VOLUME_BOX, VOLUME_CYLINDER, VOLUME_ELLIPSOID, VOLUME_FIT, VOLUME_SPHERE, Volume};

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

/// How a unit or a building dies (content data).
#[repr(C)]
#[derive(Clone, Copy, Component)]
pub struct Death {
    /// The weapon its death fires (its `explosion.effect.ground` where it
    /// dies): the `name_id` of its name in `content/data/weapons.json`.
    pub weapon: u64,
    /// The `name_id` of its death script (`deaths` in the game).
    pub script: u64,
}

/// What killed a unit or a building, for its death script (added with
/// `Dying`), or felled a prop.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Component)]
pub struct Blow {
    /// The hardest hit of the tick it died in (the first of equals): its
    /// weapon (a `name_id`) and who fired it, who may be gone.
    pub weapon: u64,
    pub by: Entity,
    /// What that tick's hits did to it, less its armour, and how much of that
    /// was more than it had left.
    pub damage: u32,
    pub overkill: u32,
    /// Its full health.
    pub max: u32,
    /// How the hardest hit did it: [`BLOW_SHOT`], [`BLOW_BLAST`],
    /// [`BLOW_BEAM`] or [`BLOW_CRUSHED`].
    pub how: u32,
    /// The way that hit pushed it (nav x, y; a unit vector, or 0, 0 when it
    /// went off at its middle).
    pub dx: f32,
    pub dy: f32,
}

/// [`Blow::how`]: a shot that hurts only what it hits.
pub const BLOW_SHOT: u32 = 0;
/// [`Blow::how`]: an explosion with a radius, whether it hit directly or not.
pub const BLOW_BLAST: u32 = 1;
/// [`Blow::how`]: a beam.
pub const BLOW_BEAM: u32 = 2;
/// [`Blow::how`]: a unit went through it (no weapon, no damage).
pub const BLOW_CRUSHED: u32 = 3;

impl Blow {
    /// How much worse than needed it was: the overkill as a share of the full
    /// health.
    pub fn severity(&self) -> f32 {
        self.overkill as f32 / self.max.max(1) as f32
    }
}

/// The channel the effects go to the client on (`ae_sdk::channel`).
pub const FX_CHANNEL: u64 = ae_sdk::abi::name_id("fx");

/// [`FxRecord::flags`]: the effect is over water (the map's water at its
/// cell as the map starts).
pub const FX_WATER: u32 = 1;
/// [`FxRecord::flags`]: the effect is on its `from` unit, at `local` in
/// the unit's frame (x forward, y up, z right) from its ground point: the
/// client places it from the unit as drawn (tilted and interpolated), and
/// at `pos` when the unit is not drawn.
pub const FX_ATTACHED: u32 = 2;
/// [`FxRecord::flags`]: the observer has the effect's point on radar and
/// not in line of sight: the client plays its sound and draws nothing
/// ([`FxRecord::radar`] makes one).
pub const FX_RADAR: u32 = 4;
/// [`FxRecord::flags`]: the effect is a shot's line: `pos` and `local` are
/// its ends, world heights both. Who sees either end sees it whole.
pub const FX_LINE: u32 = 8;
/// With [`FX_LINE`]: the shot met nothing, so its far end is only a point in
/// the air, and seeing that shows no line.
pub const FX_MISSED: u32 = 16;
/// A script holds it ([`FxSlots`]): it runs until its record leaves the
/// channel, not for a time of its own.
pub const FX_HELD: u32 = 32;
/// With [`FX_ATTACHED`]: a fire on a joint of its unit. The flags' bits from
/// [`FX_BONE_SHIFT`] up are the bone and `dir` is where from it, metres in the
/// unit's axes as the bone is at rest: the client keeps it on the joint as the
/// unit moves.
pub const FX_JOINT: u32 = 64;
pub const FX_BONE_SHIFT: u32 = 16;

/// An effect as the sim and the client module pass it on the
/// [`FX_CHANNEL`]: sent in the tick for an effect of no lifetime, or made
/// by the stream systems from a lasting effect's entity ([`Fx`]). The
/// channel's shared buffer is a [`FxHeader`] and then these.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FxRecord {
    /// The lasting effect's entity; 0 for one of no lifetime.
    pub id: u64,
    /// The tick it started at.
    pub start: u64,
    /// The last tick (a stream's world tick) it is kept at.
    pub expires: u64,
    /// The tick the client module first drew it at; 0: not yet.
    pub ack: u64,
    /// World nav x, the height above the ground point, nav y.
    pub pos: [f32; 3],
    /// Multiplies the layers' sizes, speeds and spreads (the effect's
    /// `scale` from game code, such as a unit's radius).
    pub scale: f32,
    pub dir: [f32; 3],
    /// Metres below the water's surface (0 at or above it).
    pub depth: f32,
    /// Entities a layer may follow (`from`) or span (`from` → `to`); 0:
    /// none.
    pub from: u64,
    pub to: u64,
    /// The effect's index in `content/data/effects.json`.
    pub effect: u32,
    pub seed: u32,
    /// [`FX_WATER`], [`FX_ATTACHED`], [`FX_RADAR`], [`FX_LINE`],
    /// [`FX_MISSED`].
    pub flags: u32,
    /// With [`FX_ATTACHED`]: where on the `from` unit, in its frame from
    /// its ground point. With [`FX_LINE`]: the far end (and
    /// `dir` is how much farther the shot would have gone from there).
    pub local: [f32; 3],
}

impl FxRecord {
    /// This record as radar shows it ([`FX_RADAR`]): a blip, not a unit's
    /// frame or heading and not a shot's line, so `dir`, `from`, `to` and
    /// `local` are zeroed and [`FX_ATTACHED`], [`FX_LINE`] and [`FX_MISSED`]
    /// cleared. Where it is (`pos`, `depth`, [`FX_WATER`]),
    /// what it is (`effect`, `seed`, `scale`) and its ticks and id stay.
    pub fn radar(&self) -> Self {
        Self {
            dir: [0.0; 3],
            from: 0,
            to: 0,
            local: [0.0; 3],
            flags: (self.flags & !(FX_ATTACHED | FX_LINE | FX_MISSED | FX_JOINT) & ((1 << FX_BONE_SHIFT) - 1)) | FX_RADAR,
            ..*self
        }
    }
}

/// The head of the [`FX_CHANNEL`]'s shared buffer: whom its records are
/// for (an observer switch empties it).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FxHeader {
    /// The observer plus one (0: none yet).
    pub observer: u32,
    pub reserved: u32,
}

/// The [`FX_CHANNEL`]'s shared buffer: its header and records (an empty or
/// malformed buffer is a fresh one).
pub fn fx_read(bytes: &[u8]) -> (FxHeader, Vec<FxRecord>) {
    const H: usize = size_of::<FxHeader>();
    const R: usize = size_of::<FxRecord>();
    if bytes.len() < H || !(bytes.len() - H).is_multiple_of(R) {
        return (FxHeader::default(), Vec::new());
    }
    // SAFETY: plain data, read unaligned from bytes of the right size.
    let header = unsafe { core::ptr::read_unaligned(bytes.as_ptr().cast::<FxHeader>()) };
    let records = bytes[H..]
        .chunks_exact(R)
        .map(|r| unsafe { core::ptr::read_unaligned(r.as_ptr().cast::<FxRecord>()) })
        .collect();
    (header, records)
}

/// [`fx_read`]'s inverse.
pub fn fx_write(header: &FxHeader, records: &[FxRecord]) -> Vec<u8> {
    let mut out = Vec::with_capacity(size_of::<FxHeader>() + size_of_val(records));
    // SAFETY: `#[repr(C)]` plain data with no padding.
    unsafe {
        out.extend_from_slice(core::slice::from_raw_parts(
            (header as *const FxHeader).cast::<u8>(),
            size_of::<FxHeader>(),
        ));
        out.extend_from_slice(core::slice::from_raw_parts(records.as_ptr().cast::<u8>(), size_of_val(records)));
    }
    out
}

const _: () = assert!(size_of::<FxRecord>() == 104 && size_of::<FxHeader>() == 8);

/// The lasting effects' records a [`FX_CHANNEL`] buffer holds (by id), for
/// adding the ones an observer has in sight or on radar.
pub struct FxHeld {
    /// Id and index, by id.
    ids: Vec<(u64, usize)>,
    /// The [`FX_RADAR`] ones.
    radar: usize,
}

impl FxHeld {
    pub fn of(records: &[FxRecord]) -> Self {
        let mut ids: Vec<(u64, usize)> = records
            .iter()
            .enumerate()
            .filter(|(_, r)| r.id != 0)
            .map(|(k, r)| (r.id, k))
            .collect();
        ids.sort_unstable();
        let radar = records.iter().filter(|r| r.id != 0 && r.flags & FX_RADAR != 0).count();
        Self { ids, radar }
    }

    /// Whether [`FxHeld::add`] would change `records` for the lasting
    /// effect `id`: asked first, so the records held already (most, every
    /// tick) are not built.
    pub fn wants(&self, records: &[FxRecord], id: u64, seen: bool, cap: usize) -> bool {
        match self.place(id) {
            Some(k) => seen && records[k].flags & FX_RADAR != 0,
            None => seen || self.radar < cap,
        }
    }

    /// Where `records` holds the lasting effect `id`.
    fn place(&self, id: u64) -> Option<usize> {
        let h = self.ids.binary_search_by_key(&id, |&(id, _)| id).ok()?;
        Some(self.ids[h].1)
    }

    /// The lasting effect `full` (its whole record, `ack` 0), in sight
    /// (`seen`) or on radar only: one not held joins `records` in full,
    /// or as its radar record while fewer than `cap` radar records are
    /// held; one held as a radar record and now in sight is replaced in
    /// place by `full`, whatever the cap. True when `records` changed.
    /// Each effect is added once between two [`FxHeld::of`].
    pub fn add(&mut self, records: &mut Vec<FxRecord>, full: FxRecord, seen: bool, cap: usize) -> bool {
        if !self.wants(records, full.id, seen, cap) {
            return false;
        }
        match self.place(full.id) {
            Some(k) => {
                records[k] = full;
                self.radar -= 1;
            }
            None if seen => records.push(full),
            None => {
                records.push(full.radar());
                self.radar += 1;
            }
        }
        true
    }
}

/// A lasting effect (an `effects.json` `life` above 0): an entity of its
/// own with this and an `Expires`, no `Position` or `Body`, so nothing
/// targets, senses or streams it as a unit. The stream systems send it
/// once the observer sees it.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Component)]
pub struct Fx {
    pub start: u64,
    pub pos: [f32; 3],
    pub scale: f32,
    pub dir: [f32; 3],
    pub depth: f32,
    pub from: Entity,
    pub to: Entity,
    pub effect: u32,
    pub seed: u32,
    /// [`FX_ATTACHED`] and [`FX_HELD`] (or 0), and its `local`, as
    /// [`FxRecord`]'s.
    pub flags: u32,
    pub local: [f32; 3],
    /// With [`FX_HELD`]: which of `from`'s [`FxSlots`] holds it, and that
    /// slot's count then.
    pub slot: u32,
    pub count: u32,
}

/// The most effects one script holds at once.
pub const FX_SLOTS: usize = 4;

/// The effects an entity's script holds: a slot's count is odd while it holds
/// one, and goes up as it starts and as it stops. Its [`Fx`] ends once its
/// slot's count is another, or this is gone.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Component)]
pub struct FxSlots {
    pub counts: [u16; FX_SLOTS],
}

/// A beam that is on: whose, and what it does where it meets something, as
/// its slot fired it (`damage`, `impulse`: a second's). The game's `beams`
/// moves it.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Component)]
pub struct Beam {
    pub owner: Entity,
    pub weapon: u64,
    /// The tick it came on in (its slot's `Arms::beam_from`).
    pub born: u64,
    pub slot: u32,
    pub ally: u32,
    /// Whom it may hurt and what it meets (`ae_sdk::weapons::collide`).
    pub flags: u32,
    /// At a damage factor of `factor`.
    pub damage: u32,
    pub radius: f32,
    pub edge: f32,
    pub impulse: f32,
    pub handled: u32,
    pub factor: f32,
    /// Where it points, a unit vector.
    pub dir: [f32; 3],
    /// The seconds it has dug about `dug` (nav x, y) with no crater there
    /// yet.
    pub dig: f32,
    pub dug: [f32; 2],
    /// What it met this tick (`ae_sdk::spatial`'s `HIT_*`).
    pub hit: u32,
}

/// Where a beam that is on leaves from this tick and the point its slot aims
/// at (`beam_aims`; nav x, height, nav y).
#[repr(C)]
#[derive(Clone, Copy, Debug, Component)]
#[component(event)]
pub struct BeamAim {
    pub owner: Entity,
    /// The beam's [`Beam::born`].
    pub born: u64,
    pub slot: u32,
    /// 0: the slot has no target.
    pub aims: u32,
    /// The slot's range and how its damage differs from its weapon's, as they
    /// are now.
    pub range: f32,
    pub factor: f32,
    pub from: [f32; 3],
    pub point: [f32; 3],
}

/// Public launch effect for choosing the in-flight model. No shooter or target.
#[repr(C)]
#[derive(Clone, Copy, Component)]
#[component(view = "los")]
pub struct ShotLook {
    /// Effect index, or u32::MAX for a plain shell.
    pub launch: u32,
}

/// Where a beam goes from and to, as it was last tick and is now: all the
/// client gets of it. World nav x, height, nav y.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Component)]
#[component(view = "los", interpolated)]
pub struct BeamLine {
    pub from: [f32; 3],
    pub to: [f32; 3],
}

/// A prop of the map: a rock, a tree, a fallen trunk. Every player has the
/// map, so a client draws it from there (`props.json`) and is told only of its
/// end ([`Felled`]).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Component)]
#[component(view = "los")]
pub struct Prop {
    /// Its place in the map's `props.json`.
    pub index: u32,
    /// Its kind, an index into the game's `data/props.json` (by name).
    pub kind: u32,
    /// The world heights of its foot and its top.
    pub foot: f32,
    pub top: f32,
}

/// How a [`Prop`] stands on the ground, of the map and as the ground is now: it
/// sinks with it, and leans along it (`props::settle`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Component)]
pub struct Stand {
    /// The map's: where it is drawn, its turn in degrees, its radius, how deep
    /// it is sunk, and how far it leans to the ground's normal (0 to 1).
    pub x: f32,
    pub y: f32,
    pub turn: f32,
    pub radius: f32,
    pub sink: f32,
    pub lean: f32,
    /// The level part of its up.
    pub nx: f32,
    pub nz: f32,
}

/// A [`Prop`] that was destroyed, or broken: when, and the way it was pushed (a unit
/// vector along nav x and y).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Component)]
#[component(view = "los")]
pub struct Felled {
    pub tick: u64,
    pub dx: f32,
    pub dy: f32,
    /// How far gone it is: [`BROKEN`] or [`RUBBLE`].
    pub degree: u32,
    pub reserved: u32,
}

/// [`Felled::degree`]: a large rock in chunks that still stand, in units' way and
/// in the shots'.
pub const BROKEN: u32 = 1;
/// [`Felled::degree`]: nothing left to go around.
pub const RUBBLE: u32 = 2;

/// What a unit or a building leaves where it dies (content data; a def without one
/// leaves nothing): its [`Wreck`], in its place once its death has played. What
/// the wreck is like is in `data/wrecks.json`.
#[repr(C)]
#[derive(Clone, Copy, Component)]
pub struct Remains {
    /// The `name_id` of the wreck, whose model is `models/wrecks/<name>`.
    pub wreck: u64,
    /// The weapon whose explosion covers the change from the one to the other,
    /// as [`Death::weapon`] (0: none).
    pub blast: u64,
}

/// A wreck: an entity of its own, with a `Position`, a `Ground`, a `Health` and
/// a script, which says what becomes of it, an `Obstacle` if it is in units'
/// way and a `Cover` if it stops shots. It lies as the unit did that left it.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Component)]
#[component(view = "los")]
pub struct Wreck {
    /// [`Remains::wreck`].
    pub model: u64,
    /// The ticks it came at and is gone at (`u64::MAX`: it is not going yet).
    pub tick: u64,
    pub ends: u64,
    /// The ticks before its end it takes to go into the ground.
    pub sinks: u64,
    /// The tick it flies apart at, if its model can (`u64::MAX`: it holds its
    /// body's pose, 0: it lies broken).
    pub breaks: u64,
    /// The unit's body radius, which its model's footprint is drawn as wide as.
    pub radius: f32,
    /// Its turn about up, the sine and cosine of half the angle.
    pub sin: f32,
    pub cos: f32,
    /// How far it leans from upright (0) to the ground's normal (1).
    pub lean: f32,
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
    pub builds_4: u64,
    pub metal: u32,
    pub income: u32,
    pub cost: u32,
    pub build_ticks: u32,
    /// Ticks into the unit being built (0: idle).
    pub progress: u32,
    /// Which of its defs it builds next (0 to 3).
    pub next: u32,
    /// The tick it starts earning metal (the match opens with its
    /// starting units alone).
    pub start_tick: u32,
    pub reserved: u32,
}

/// A unit's command queue: up to [`QUEUE`] commands (`kind`, `x`, `y`,
/// `units`; the head first) and what it is doing about the head (`state`). All
/// zeros is a unit fresh from the factory ([`state::NEW`]).
#[repr(C)]
#[derive(Clone, Copy, Component)]
#[component(view = "owner")]
pub struct Queue {
    pub kind: [u32; QUEUE],
    /// Each command's point; an [`command::ATTACK_UNIT`]'s `x` is how far from
    /// the unit it last arrived out of range (0: it did not).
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
    /// Each command's unit ([`command::ATTACK_UNIT`]; else 0).
    pub units: [Entity; QUEUE],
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
    /// Attack-moving, diverted toward an enemy out of range, or after the
    /// unit it was told to attack.
    pub const CHASE: u32 = 3;
    /// Attacking, stopped with an enemy in range.
    pub const HOLD: u32 = 4;
    /// Attacking, on its way to a place to shoot from ([`super::Seek`]).
    pub const SEEK: u32 = 5;
}

/// Where a unit goes for a clear line of fire while its first slot is
/// blocked (the game's `fire` finds the place, `orders` goes there). All
/// zeros: nowhere ([`seek::NONE`]).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Component)]
pub struct Seek {
    /// The place to shoot from.
    pub x: f32,
    pub y: f32,
    /// Where a unit with no orders stood before, to go back to.
    pub home_x: f32,
    pub home_y: f32,
    /// [`seek`].
    pub state: u32,
    /// The places it was sent to from about (`from_x`, `from_y`), a bit each
    /// (the game's `find_spots`): it did not get to them if it looks from
    /// there again. 0 once its line is clear or it looks from elsewhere.
    pub tried: u32,
    /// The tick of the last order or, in [`seek::AWAY`], target.
    pub at: u64,
    /// The tick of the last search (0: none since it set out or stopped).
    pub searched: u64,
    /// Where the unit was at that search.
    pub from_x: f32,
    pub from_y: f32,
}

/// [`Seek::state`].
pub mod seek {
    pub const NONE: u32 = 0;
    /// A place was found: `orders` sends the unit there.
    pub const FOUND: u32 = 1;
    /// On its way there.
    pub const GOING: u32 = 2;
    /// With no orders: away from its place, where its line cleared, it gave
    /// up, or it arrived and looks again.
    pub const AWAY: u32 = 3;
    /// With no orders: on its way back to its place.
    pub const HOME: u32 = 4;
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
    /// Set the unit's stance (`ae_sdk::weapons::Stance`), its queue left
    /// as it is: `append` carries it, bits 0..8 its `fire`, bits 8..32 its
    /// `flags` (a `fire` the stance does not know is ignored).
    pub const STANCE: u32 = 4;
    /// Attack the enemy `UnitCommand::target` until it is gone: go after it
    /// and shoot at it, whatever the stance.
    pub const ATTACK_UNIT: u32 = 5;
}

/// A command for a unit (sent by players and bots as tick commands):
/// `append` 0 replaces the queue, 1 adds to its end (dropped when full;
/// for [`command::STANCE`], the stance).
/// Commands for entities that are gone or have no queue are ignored, and so
/// are those for units of another allyteam than the sender's.
#[repr(C)]
#[derive(Clone, Copy, Component)]
#[component(event, command)]
pub struct UnitCommand {
    pub entity: Entity,
    pub kind: u32,
    pub append: u32,
    pub x: f32,
    pub y: f32,
    /// [`command::ATTACK_UNIT`]'s enemy (else not read).
    pub target: Entity,
    /// Who sent it: player `n` has allyteam `n`.
    #[field(sender)]
    pub player: u32,
    pub reserved: u32,
}

/// The match: the winning allyteam (`NO_WINNER` until decided) and when,
/// and where each allyteam's base is (every player knows). The world has
/// one once `start` ran.
#[repr(C)]
#[derive(Clone, Copy, Component)]
#[component(singleton, view = "always")]
pub struct Match {
    pub winner: u32,
    pub reserved: u32,
    pub ended_at: u64,
    pub base_x: [f32; ALLIES as usize],
    pub base_y: [f32; ALLIES as usize],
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
    /// Its height, metres.
    pub up: f32,
    /// Its health.
    pub hp: u32,
    /// Where it is (`ae_sdk::weapons::domain`). A shot that can be shot
    /// down is here too, its `ally` counted from `ALLIES` on.
    pub domain: u32,
    pub reserved: u32,
}

/// A shot in flight that can be shot down: where it is and how it moves.
#[repr(C)]
#[derive(Clone, Copy, Component)]
#[component(event)]
pub struct Flying {
    pub shot: Entity,
    pub pos: [f32; 3],
    pub vel: [f32; 3],
}

/// The damage a shot in flight is expected to do to the unit it was fired
/// at (`incoming`): what it would do, times how likely it is to hit.
#[repr(C)]
#[derive(Clone, Copy, Component)]
#[component(event)]
pub struct Incoming {
    pub target: Entity,
    pub damage: f32,
    /// `damage` again if it is as good as certain (else 0): the shot still
    /// steers and its target cannot get away from it.
    pub sure: f32,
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
    /// The damage in flight at it ([`Incoming`]) over its health: from 1 on
    /// it is expected to die of what is on its way.
    pub due: f32,
    pub up: f32,
    pub domain: u32,
    /// `due`, of the certain damage alone ([`Incoming::sure`]).
    pub sure: f32,
    /// Where the next row of cells starts, an index of this tick's `Seen`s.
    pub next_row: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Component)]
#[component(event)]
pub struct FactoryCount {
    pub ally: u32,
    pub count: u32,
}

pub const ALLIES: u32 = 2;

/// What each allyteam sees now and has seen, filled by `host(sensors)` at
/// the end of every tick (`ae_sdk::vision`). The client gets the bitmaps of
/// the side it shows, not this.
#[repr(C)]
#[derive(Clone, Copy, Component)]
#[component(singleton)]
pub struct Visibility {
    #[field(bytes)]
    pub grid: Grid,
    #[field(bytes)]
    pub sides: [Side; ALLIES as usize],
}

impl Visibility {
    /// The flags (`ae_sdk::vision`) allyteam `ally` has at a world position;
    /// none for a side the game does not have.
    pub fn at(&self, ally: u32, x: f32, y: f32) -> u8 {
        self.sides.get(ally as usize).map_or(0, |s| s.at(&self.grid, x, y))
    }
}
