//! Skirmish: two allyteams of foxes on a nav map, defined by content.
//!
//! The bases are the map's first two start points (`MapStart`, from a map
//! package). Game parameter: bits 0..24 = 0 (the map spawns no units of
//! its own); bits 24..40 = the map's side in metres, used only on a map
//! without start points (bases then sit 15% in from opposite corners, or
//! further in where the starting units would not fit);
//! bits 40..56 = units each allyteam starts with (0: [`START_UNITS`]);
//! bits 56..64 = allyteam 1's starting units instead, when not 0. A map
//! package with start points needs no parameter at all. The client starts
//! 10,000 a side (its `--units`).
//!
//! The units are three kinds of fox (`content/defs/units.json`), each on
//! its own movement class and drawn at its own size (the model is fitted
//! to `Body.radius`): `fox` (Scout), `big_fox` (Heavy, twice the size) and
//! `marsh_fox` (Amphibious). Every one wears model [`MODEL`]
//! (`content/models/fox.aemodel`) and runs a script ([`unit`]): it aims
//! its weapon by turning its spine, neck and head at its target, recoils
//! when it fires, flinches when hit, and on death falls on its side, smokes
//! and is removed.
//!
//! Systems, in schedule order:
//! * `map_starts` (host, tick 0): the map's start points.
//! * `start` (tick 0): each allyteam's `factory` at its base and its
//!   starting units ([`ROSTER`]) in a disc around it ([`place`]), as
//!   `SpawnRequest`s, and the `Match` entity (with the bases); the
//!   engine's catalogue service spawns the defs (`content/defs/`). The
//!   starting units hold their places until ordered.
//! * `publish_bases`: the bases as `Base` events, every tick.
//! * `produce`: from its `start_tick` (content: 1,800, a minute in), a
//!   factory earns `income` metal a tick; when it has `cost`
//!   it starts a unit and spawns it `build_ticks` later beside itself,
//!   taking its defs in turn (`builds`, `builds_2`, `builds_3`).
//! * `scan`: every damageable unit that is not dying publishes where it is
//!   (`Presence`).
//! * `orders`: players' `UnitCommand`s (move, attack-move, stop; replace
//!   or append) into each unit's `Queue`, and the queue's head into nav
//!   orders (nav takes them next tick). A unit from the factory first gathers
//!   at its allyteam's rally point; an attack-move diverts to enemies within
//!   acquisition range, then goes on. Nothing moves to attack on its own:
//!   players and bots (`ae_bot`) send the attacks.
//! * `face`: a fox turns toward where it moves, or, standing, toward its
//!   target ([`TURN_RATE`]); it runs (`Run`, by the metre) while it moves
//!   and idles (`Survey`) while it stands.
//! * `acquire`: a fox takes the nearest enemy in weapon range as its
//!   target (`Aim`) and asks weapon 0 to point from its aim-from bone at
//!   the target's chest, on a new target and every [`AIM_EVERY`] ticks
//!   (posting `AIM`); losing it posts [`LOST`].
//! * `scripts`: every fox's script and death (`resume_with_death`).
//! * `host(anim)`: the engine advances the channels.
//! * `fire` → `armor` → `apply` → `react`: a weapon off cooldown whose
//!   aim the script has answered shoots its target (`DamageRequest`, a
//!   muzzle flash at the fire-from bone, `FIRED`); armor reduces each
//!   request (`Damage`, at least 1); damage lowers health; a hit fox shows
//!   an impact at its chest and gets `HIT`, and one at 0 health is killed
//!   into its death script (`life::kill`), while a building at 0 is
//!   despawned; a killed fox leaves a crater in its cell (the map's
//!   ground lowered by [`CRATER_DM_PER_M`] a metre of its radius, through
//!   nav's terrain edits), landed in batches every [`CRATER_EVERY`] ticks
//!   (`craters`). Each step is a stream the next reads, in event order, so
//!   the result never depends on how many workers emitted.
//! * `census` → `judge`: factories counted per allyteam; when one has none
//!   left, the other wins (`Match.winner`, `Match.ended_at`); when both lose
//!   their last in the same tick it is a draw (`DRAW`).
//! * `host(fx)`: the effects sink, last.

use ae_sdk::abi::name_id;
use ae_sdk::aim::{Orientation, Weapons};
use ae_sdk::anim::{self, Anim, Axis, aim_angle, deg};
use ae_sdk::catalog::{SpawnRequest, def_id};
use ae_sdk::fx::Effect;
use ae_sdk::life::{self, Dying, Fate};
use ae_sdk::nav::{
    ANY_DEPTH, Body, CELL_SIZE, MapStart, MoveOrder, MovementClass, NavAgent, Team, TerrainEdit, mode, start_ground,
    terrain,
};
use ae_sdk::script::{self, Callins, Either, Script, ScriptAlloc, Unit, callin, join, race};
use ae_sdk::{Component, Entity, Run, Spawn, despawn, emit, schedule, system};

ae_sdk::movement_classes![
    MovementClass {
        name: "Scout",
        clearance_cells: 1,
        max_slope: 135,
        radius: CELL_SIZE * 0.34,
        speed: CELL_SIZE * 14.0,
        min_depth: 0,
        max_depth: 20,
        hover: false
    },
    MovementClass {
        name: "Heavy",
        clearance_cells: 2,
        max_slope: 95,
        radius: CELL_SIZE * 0.52,
        speed: CELL_SIZE * 10.0,
        min_depth: 0,
        max_depth: 20,
        hover: false
    },
    MovementClass {
        name: "Ship",
        clearance_cells: 2,
        max_slope: 60,
        radius: CELL_SIZE * 0.62,
        speed: CELL_SIZE * 9.0,
        min_depth: 30,
        max_depth: ANY_DEPTH,
        hover: false
    },
    MovementClass {
        name: "Hover",
        clearance_cells: 1,
        max_slope: 110,
        radius: CELL_SIZE * 0.40,
        speed: CELL_SIZE * 13.0,
        min_depth: 0,
        max_depth: ANY_DEPTH,
        hover: true
    },
    MovementClass {
        name: "Amphibious",
        clearance_cells: 1,
        max_slope: 110,
        radius: CELL_SIZE * 0.48,
        speed: CELL_SIZE * 9.0,
        min_depth: 0,
        max_depth: ANY_DEPTH,
        hover: false
    },
];

// The engine services' components (Def, Team and Body are only ever
// created by the catalogue service).
ae_sdk::use_catalog!();

/// Script slots: entity indices below this. A slot is one unit's script
/// and death (176 bytes: 5.5 MiB in all). A long bot match stays under
/// index 1000; one that starts with 10,000 foxes, under 11,000.
pub const SLOTS: u32 = 1 << 15;
ae_sdk::script_slots!(SLOTS, with_death(unit, death));

#[global_allocator]
static ALLOC: ScriptAlloc = ScriptAlloc;

/// The units' model (`content/models/fox.aemodel`).
pub const MODEL: &str = "fox";

/// Hit points.
#[repr(C)]
#[derive(Clone, Copy, Component)]
pub struct Health {
    #[field(view = "los")]
    pub hp: u32,
    #[field(view = "los")]
    pub max: u32,
}

/// How clients draw the unit (an index into their looks; content data).
#[repr(C)]
#[derive(Clone, Copy, Component)]
pub struct Look {
    #[field(view = "los")]
    pub class: u32,
}

// Only content sets it; no system names it.
ae_sdk::declare!(Look);

/// Damage taken off every hit (a hit does at least 1).
#[repr(C)]
#[derive(Clone, Copy, Component)]
pub struct Armor {
    #[field(view = "los")]
    pub value: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Component)]
pub struct Weapon {
    #[field(view = "los")]
    pub range: f32,
    #[field(view = "los")]
    pub damage: u32,
    /// Ticks between shots.
    #[field(view = "los")]
    pub reload: u32,
    #[field(view = "owner")]
    pub cooldown: u32,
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

/// A factory with its own economy.
#[repr(C)]
#[derive(Clone, Copy, Component)]
pub struct Factory {
    /// The defs it builds, in turn (0: none).
    #[field(view = "los")]
    pub builds: u64,
    #[field(view = "los")]
    pub builds_2: u64,
    #[field(view = "los")]
    pub builds_3: u64,
    #[field(view = "owner")]
    pub metal: u32,
    #[field(view = "owner")]
    pub income: u32,
    #[field(view = "owner")]
    pub cost: u32,
    #[field(view = "owner")]
    pub build_ticks: u32,
    /// Ticks into the unit being built (0: idle).
    #[field(view = "owner")]
    pub progress: u32,
    /// Which of its defs it builds next (0, 1, 2).
    #[field(view = "owner")]
    pub next: u32,
    /// The tick it starts earning metal (the match opens with its
    /// starting units alone).
    #[field(view = "owner")]
    pub start_tick: u32,
    pub reserved: u32,
}

/// A unit's command queue: up to [`QUEUE`] commands (`kind`, `x`, `y`;
/// the head first) and what it is doing about the head (`state`). All
/// zeros is a unit fresh from the factory ([`state::NEW`]).
#[repr(C)]
#[derive(Clone, Copy, Component)]
pub struct Queue {
    pub kind: [u32; QUEUE],
    pub x: [f32; QUEUE],
    pub y: [f32; QUEUE],
    #[field(view = "owner")]
    pub len: u32,
    #[field(view = "owner")]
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
    /// range ([`super::ACQUIRE`] × weapon range) on the way, then going on.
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

/// Attack-move acquisition range as a multiple of the weapon's range.
pub const ACQUIRE: f32 = 1.5;
/// How far in front of its base (toward the enemy) a new unit gathers, metres.
pub const RALLY: f32 = 220.0;
/// Units that first show up before this tick are the starting units: they
/// stay where `start` put them rather than rally.
pub const START_TICKS: u64 = 30;

/// The match: the winning allyteam (`NO_WINNER` until decided) and when,
/// and where each allyteam's base is (every player knows).
#[repr(C)]
#[derive(Clone, Copy, Component)]
pub struct Match {
    #[field(view = "always")]
    pub winner: u32,
    pub reserved: u32,
    #[field(view = "always")]
    pub ended_at: u64,
    #[field(view = "always")]
    pub base_x: [f32; ALLIES as usize],
    #[field(view = "always")]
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

/// This tick's [`Presence`]s in [`Near`]'s order: by allyteam and cell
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

/// Units each allyteam starts with when the parameter does not say.
pub const START_UNITS: u64 = 6;
/// The starting units' defs, in turn around the ring.
pub const ROSTER: [&str; 6] = ["fox", "fox", "big_fox", "fox", "marsh_fox", "big_fox"];

/// The callin `acquire` posts when a unit's target is gone.
pub const LOST: u32 = callin::GAME;
/// Ticks between aim requests at the same target.
pub const AIM_EVERY: u64 = 10;
/// How fast a unit turns its body, radians a second.
pub const TURN_RATE: f32 = core::f32::consts::PI;
/// How close the head must point along an aim request for the script to
/// answer it: the cosine of 2°.
pub const AIM_COS: f32 = 0.999_391_2;
/// A body turn in one tick past this (radians, 1°) asks the aim again.
pub const RESOLVE_TURN: f32 = core::f32::consts::PI / 180.0;
/// Speeds (metres a second) at which a standing unit starts running, and
/// a running one stops.
pub const RUN_FROM: f32 = 1.0;
pub const STAND_BELOW: f32 = 0.4;
/// `Run` clip seconds per metre, times the radius.
pub const RUN_PER_METRE: f32 = 0.6;
/// The death script's cap, milliseconds.
pub const CAP_MS: u32 = 8000;
/// How long a fallen unit lies before it is removed, milliseconds.
pub const LIE_MS: u32 = 3000;
/// A killed unit's crater depth, decimetres a metre of its radius.
pub const CRATER_DM_PER_M: f32 = 2.0;
/// Ticks between crater batches: each batch is one nav repair (a repair
/// drops nav's destination contexts), not one a death. Shorter than a
/// fallen unit lies, so every one is still there for its batch.
pub const CRATER_EVERY: u64 = 60;
const _: () = assert!(CRATER_EVERY * 1000 < LIE_MS as u64 * 30);
/// Effects, by name in the client's catalogue.
pub const FLASH: &str = "flash";
pub const SMOKE: &str = "smoke";
pub const FIRE: &str = "fire";
pub const SPARKS: &str = "sparks";
/// Effect scales per metre of a unit's radius (the catalogue's effects
/// are sized for a small vehicle's explosion at scale 1): the muzzle flash
/// [`FLASH_OFFSET`] ahead of the fire-from bone, the impact at a hit
/// unit's chest, and the smoke of a fallen one.
pub const FLASH_SCALE: f32 = 0.05;
pub const FLASH_OFFSET: f32 = 0.3;
pub const IMPACT_FIRE_SCALE: f32 = 0.1;
pub const IMPACT_SPARKS_SCALE: f32 = 0.15;
pub const SMOKE_SCALE: f32 = 0.15;

const DT: f32 = 1.0 / 30.0;

/// The bases: the map's first two start points; on a map without them
/// (the generated maps), 15% in from opposite corners of a map whose side
/// in metres is in the parameter.
/// Where the parameter does not say otherwise, the bases move in from the
/// corners until a disc of `reach` metres around each fits on the map.
fn bases(run: &Run, starts: &[MapStart], reach: [f32; ALLIES as usize]) -> [(f32, f32); ALLIES as usize] {
    let at = |i: u32| starts.iter().find(|s| s.index == i).map(|s| (s.x, s.y));
    if let (Some(a), Some(b)) = (at(0), at(1)) {
        return [a, b];
    }
    let e = ((run.param() >> 24) & 0xFFFF) as f32;
    let fit = |c: f32, r: f32| c.max(r).min(e - r).max(e * 0.15).min(e * 0.85);
    [
        (fit(e * 0.15, reach[0]), fit(e * 0.15, reach[0])),
        (fit(e * 0.85, reach[1]), fit(e * 0.85, reach[1])),
    ]
}

/// Starting units' spacing: each has about this many square metres.
pub const PLACE_AREA: f32 = 144.0;
/// The clear ring around the factory, metres.
pub const PLACE_HOLE: f32 = 40.0;

/// Starting unit `i`'s offset from its base: a sunflower disc (golden-angle
/// turns, radius growing with the square root of the count), each unit
/// about [`PLACE_AREA`] square metres, leaving the factory [`PLACE_HOLE`]
/// metres clear.
pub fn place(i: u64) -> (f32, f32) {
    const GOLDEN: f32 = 2.399_963;
    let c = libm::sqrtf(PLACE_AREA / core::f32::consts::PI);
    let skip = (PLACE_HOLE / c) * (PLACE_HOLE / c);
    let r = c * libm::sqrtf(i as f32 + skip);
    let turns = i as f32 * GOLDEN / core::f32::consts::TAU;
    let a = (turns - libm::floorf(turns)) * core::f32::consts::TAU;
    let (cos, sin) = cos_sin(a);
    (r * cos, r * sin)
}

/// How far [`place`] reaches for `units` units, with a margin.
fn reach(units: u64) -> f32 {
    let (x, y) = place(units.saturating_sub(1));
    libm::sqrtf(x * x + y * y) + 30.0
}

fn spawn(def: &str, ally: u32, x: f32, y: f32) {
    emit(&SpawnRequest {
        def: def_id(def),
        ally,
        reserved: 0,
        x,
        y,
    });
}

#[system(reads_events(MapStart), emits(SpawnRequest))]
fn start(run: &Run) {
    if run.tick() != 0 {
        return;
    }
    let units = match (run.param() >> 40) & 0xFFFF {
        0 => START_UNITS,
        n => n,
    };
    let count = [
        units,
        match run.param() >> 56 {
            0 => units,
            n => n,
        },
    ];
    let at = bases(run, run.events::<MapStart>(), count.map(reach));
    Spawn::new()
        .with(&Match {
            winner: NO_WINNER,
            reserved: 0,
            ended_at: 0,
            base_x: at.map(|b| b.0),
            base_y: at.map(|b| b.1),
        })
        .submit();
    for ally in 0..ALLIES {
        let (bx, by) = at[ally as usize];
        spawn("factory", ally, bx, by);
        for i in 0..count[ally as usize] {
            let (dx, dy) = place(i);
            spawn(ROSTER[i as usize % ROSTER.len()], ally, bx + dx, by + dy);
        }
    }
}

/// cos and sin of `a` in [0, 2π) by Taylor series around the nearest
/// multiple of π/2 (only + - *: the same on every machine).
fn cos_sin(a: f32) -> (f32, f32) {
    let q = (a / core::f32::consts::FRAC_PI_2 + 0.5) as i32;
    let x = a - q as f32 * core::f32::consts::FRAC_PI_2;
    let x2 = x * x;
    let s = x * (1.0 - x2 / 6.0 * (1.0 - x2 / 20.0 * (1.0 - x2 / 42.0)));
    let c = 1.0 - x2 / 2.0 * (1.0 - x2 / 12.0 * (1.0 - x2 / 30.0));
    match q.rem_euclid(4) {
        0 => (c, s),
        1 => (-s, c),
        2 => (-c, -s),
        _ => (s, -c),
    }
}

#[system(serial, read(Team, Body), write(Factory), emits(SpawnRequest))]
fn produce(run: &Run) {
    let (teams, bodies, factories) = (run.read::<Team>(), run.read::<Body>(), run.write::<Factory>());
    for i in run.rows() {
        let f = &mut factories[i];
        if run.tick() < f.start_tick as u64 {
            continue;
        }
        f.metal = f.metal.saturating_add(f.income);
        if f.progress == 0 {
            if f.metal >= f.cost {
                f.metal -= f.cost;
                f.progress = 1;
            }
        } else if f.progress >= f.build_ticks {
            f.progress = 0;
            let defs = [f.builds, f.builds_2, f.builds_3];
            // The next def it has, in turn.
            let Some(k) = (0..3).map(|k| (f.next as usize + k) % 3).find(|&k| defs[k] != 0) else {
                continue;
            };
            f.next = (k as u32 + 1) % 3;
            let b = bodies[i];
            emit(&SpawnRequest {
                def: defs[k],
                ally: teams[i].ally,
                reserved: 0,
                x: b.x + b.radius + 12.0,
                y: b.y + b.radius + 12.0,
            });
        } else {
            f.progress += 1;
        }
    }
}

/// Every allyteam's base as an event, for systems over other rows.
#[system(serial, read(Match), emits(Base))]
fn publish_bases(run: &Run) {
    let matches = run.read::<Match>();
    for i in run.rows() {
        for ally in 0..ALLIES {
            emit(&Base {
                ally,
                x: matches[i].base_x[ally as usize],
                y: matches[i].base_y[ally as usize],
            });
        }
    }
}

/// Where allyteam `ally`'s new units gather: [`RALLY`] metres from its
/// base toward the enemy's (`None` before the bases are known).
fn rally_point(bases: &[Base], ally: u32) -> Option<(f32, f32)> {
    let at = |a: u32| bases.iter().find(|b| b.ally == a).map(|b| (b.x, b.y));
    let ((bx, by), (ex, ey)) = (at(ally)?, at((ally + 1) % ALLIES)?);
    let (dx, dy) = (ex - bx, ey - by);
    let d = (dx * dx + dy * dy).sqrt().max(1.0);
    Some((bx + dx / d * RALLY, by + dy / d * RALLY))
}

/// Nav order groups of one tick: orders to the same point share a group
/// (one flow field), whichever row range gives them (`orders` runs once a
/// range, so the id is the point's, not a count kept by the call): a hash
/// of the tick and the point's bits, in 62 bits (a stop's point is NaN, so
/// never a move's).
struct Groups {
    tick: u64,
}

impl Groups {
    fn of(&mut self, x: f32, y: f32) -> u64 {
        let mix = |mut h: u64| {
            h ^= h >> 33;
            h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
            h ^= h >> 33;
            h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
            h ^ (h >> 33)
        };
        let h = mix(mix(self.tick) ^ ((x.to_bits() as u64) << 32 | y.to_bits() as u64));
        1u64 << 62 | h >> 2
    }
}

fn pop(q: &mut Queue) {
    for k in 1..QUEUE {
        q.kind[k - 1] = q.kind[k];
        q.x[k - 1] = q.x[k];
        q.y[k - 1] = q.y[k];
    }
    q.len = q.len.saturating_sub(1);
    q.kind[QUEUE - 1] = 0;
    q.state = state::IDLE;
    q.target = Entity(0);
}

fn push(q: &mut Queue, kind: u32, x: f32, y: f32) {
    let n = q.len as usize;
    if n < QUEUE {
        (q.kind[n], q.x[n], q.y[n]) = (kind, x, y);
        q.len += 1;
    }
}

/// Players' commands into queues, then each unit's head into nav orders:
/// * a new unit queues a move to its allyteam's rally point;
/// * a move goes to its point; on arrival (or when it cannot get there)
///   the queue moves on;
/// * an attack-move also looks for the nearest enemy within acquisition
///   range every 8 ticks (staggered by entity): out of weapon range it
///   chases it, in range it stops and holds (the weapon fires on its
///   own); with none left it goes on to its point.
///
/// Runs after `scan` (this tick's `Presence`); nav takes its orders next
/// tick. A dying unit takes no orders.
#[system(
    serial,
    read(Team, Body, NavAgent, Weapon),
    write(Queue),
    reads_events(UnitCommand, Seen, Base),
    emits(MoveOrder),
    without(Dying)
)]
fn orders(run: &Run) {
    let (teams, bodies, agents, weapons, queues, ids) = (
        run.read::<Team>(),
        run.read::<Body>(),
        run.read::<NavAgent>(),
        run.read::<Weapon>(),
        run.write::<Queue>(),
        run.entities(),
    );
    let tick = run.tick();
    let mut cmds: Vec<(u64, usize)> = run
        .events::<UnitCommand>()
        .iter()
        .enumerate()
        .map(|(k, c)| (c.entity.0, k))
        .collect();
    cmds.sort_unstable();
    let all = run.events::<UnitCommand>();
    let seen = run.events::<Seen>();
    let bases = run.events::<Base>();
    let mut groups = Groups { tick };
    // Built when the first attack-move looks.
    let mut near: Option<Near> = None;
    for i in run.rows() {
        let (q, e, ally, b) = (&mut queues[i], ids[i], teams[i].ally, bodies[i]);
        if q.state == state::NEW && tick < START_TICKS {
            // A starting unit: it holds its place.
            q.state = state::IDLE;
        } else if q.state == state::NEW
            && let Some((x, y)) = rally_point(bases, ally)
        {
            push(q, command::MOVE, x, y);
            q.state = state::IDLE;
        }
        let from = cmds.partition_point(|c| c.0 < e.0);
        for &(_, k) in cmds[from..].iter().take_while(|c| c.0 == e.0) {
            let c = all[k];
            if c.kind == command::STOP {
                q.len = 0;
                q.state = state::IDLE;
                q.target = Entity(0);
                q.since = tick;
                emit(&MoveOrder::stop(e, groups.of(f32::NAN, 0.0)));
                continue;
            }
            if c.kind != command::MOVE && c.kind != command::ATTACK {
                continue;
            }
            if c.append == 0 {
                q.len = 0;
                q.state = state::IDLE;
                q.target = Entity(0);
            }
            push(q, c.kind, c.x, c.y);
        }
        if q.len == 0 {
            continue;
        }
        // The head reached: next command.
        let settled = matches!(agents[i].mode, mode::ARRIVED | mode::UNREACHABLE) && tick > q.since + 2;
        if q.state == state::HEADING && settled {
            pop(q);
            if q.len == 0 {
                continue;
            }
        }
        let (kind, hx, hy) = (q.kind[0], q.x[0], q.y[0]);
        if kind == command::ATTACK && (e.0 + tick).is_multiple_of(8) {
            let w = weapons[i];
            let reach = w.range * ACQUIRE;
            let best = near
                .get_or_insert_with(|| Near::new(seen))
                .nearest_enemy(ally, b.x, b.y, reach);
            match best {
                Some((d2, p)) if d2 <= (w.range * 0.9) * (w.range * 0.9) => {
                    if q.state != state::HOLD {
                        q.state = state::HOLD;
                        q.target = p.entity;
                        q.since = tick;
                        emit(&MoveOrder::stop(e, groups.of(f32::NAN, 0.0)));
                    }
                }
                Some((_, p)) => {
                    let moved = (p.x - q.ox) * (p.x - q.ox) + (p.y - q.oy) * (p.y - q.oy) > 32.0 * 32.0;
                    if q.state != state::CHASE || q.target != p.entity || moved {
                        (q.state, q.target, q.since, q.ox, q.oy) = (state::CHASE, p.entity, tick, p.x, p.y);
                        emit(&MoveOrder::move_to(e, p.x, p.y, groups.of(p.x, p.y)));
                    }
                }
                None => {
                    if q.state != state::HEADING {
                        q.state = state::IDLE;
                    }
                }
            }
        }
        if q.state == state::IDLE {
            (q.state, q.target, q.since, q.ox, q.oy) = (state::HEADING, Entity(0), tick, hx, hy);
            emit(&MoveOrder::move_to(e, hx, hy, groups.of(hx, hy)));
        }
    }
}

/// Side of [`Near`]'s cells, metres.
const NEAR_CELL: f32 = 64.0;

/// This tick's `Presence`s by allyteam and [`NEAR_CELL`] cell ([`Seen`],
/// sorted once a tick), for the nearest-enemy searches: the same answer as
/// checking every one in event order (the nearest; of equals, the first
/// seen), at a cost that follows how many are near rather than how many
/// there are.
struct Near<'a> {
    /// Ascending by ([`Near::key`], `seq`): a row of cells is one run.
    seen: &'a [Seen],
}

impl<'a> Near<'a> {
    fn new(seen: &'a [Seen]) -> Self {
        Near { seen }
    }

    fn cell(v: f32) -> u32 {
        // Offset so that the order of cells is the order of coordinates
        // (20 bits: ±33,000 km).
        ((libm::floorf(v / NEAR_CELL) as i32).wrapping_add(1 << 19) as u32) & 0xF_FFFF
    }

    fn key(ally: u32, cx: u32, cy: u32) -> u64 {
        (ally as u64) << 40 | (cy as u64) << 20 | cx as u64
    }

    /// The nearest `Presence` of another allyteam than `me` within `r` of
    /// `(x, y)`, with its squared distance.
    fn nearest_enemy(&self, me: u32, x: f32, y: f32, r: f32) -> Option<(f32, Seen)> {
        // Padded: a point the distance test takes is always in a cell
        // searched, whatever the rounding.
        let pad = r * 1.001 + 0.01;
        let (x0, x1) = (Self::cell(x - pad), Self::cell(x + pad));
        let (y0, y1) = (Self::cell(y - pad), Self::cell(y + pad));
        // (squared distance, seq, index).
        let mut best: Option<(f32, u32, usize)> = None;
        for ally in (0..ALLIES).filter(|&a| a != me) {
            for cy in y0..=y1 {
                let (lo, hi) = (Self::key(ally, x0, cy), Self::key(ally, x1, cy));
                let from = self.seen.partition_point(|p| p.key < lo);
                for (at, p) in self.seen[from..].iter().enumerate() {
                    if p.key > hi {
                        break;
                    }
                    let (dx, dy) = (p.x - x, p.y - y);
                    let d2 = dx * dx + dy * dy;
                    // Of equals, the first `scan` emitted.
                    if d2 <= r * r && best.is_none_or(|(bd, bseq, _)| d2 < bd || (d2 == bd && p.seq < bseq)) {
                        best = Some((d2, p.seq, from + at));
                    }
                }
            }
        }
        best.map(|(d2, _, at)| (d2, self.seen[at]))
    }
}

#[system(serial, read(Team, Body, Health), emits(Presence), without(Dying))]
fn scan(run: &Run) {
    let (teams, bodies, ids) = (run.read::<Team>(), run.read::<Body>(), run.entities());
    for i in run.rows() {
        emit(&Presence {
            entity: ids[i],
            ally: teams[i].ally,
            radius: bodies[i].radius,
            x: bodies[i].x,
            y: bodies[i].y,
        });
    }
}

/// [`Seen`]: this tick's `Presence`s sorted once (a system without rows
/// runs once a tick).
#[system(reads_events(Presence), emits(Seen))]
fn sort_seen(run: &Run) {
    let seen = run.events::<Presence>();
    let mut order: Vec<(u64, u32)> = seen
        .iter()
        .enumerate()
        .map(|(k, p)| (Near::key(p.ally, Near::cell(p.x), Near::cell(p.y)), k as u32))
        .collect();
    order.sort_unstable();
    for (key, k) in order {
        let p = seen[k as usize];
        emit(&Seen {
            key,
            entity: p.entity,
            ally: p.ally,
            radius: p.radius,
            x: p.x,
            y: p.y,
            seq: k,
            reserved: 0,
        });
    }
}

/// The model's clips and bones the game uses.
#[derive(Clone, Copy)]
struct Names {
    survey: u16,
    run: u16,
    head: u16,
    neck: u16,
    spine2: u16,
    spine: u16,
    root: u16,
}

fn names(model: u64) -> Option<Names> {
    Some(Names {
        survey: anim::clip(model, "Survey")?,
        run: anim::clip(model, "Run")?,
        head: anim::bone(model, "b_Head_05")?,
        neck: anim::bone(model, "b_Neck_04")?,
        spine2: anim::bone(model, "b_Spine02_03")?,
        spine: anim::bone(model, "b_Spine01_02")?,
        root: anim::bone(model, "b_Root_00")?,
    })
}

/// [`names`] of the rows' models, looked up once per model in a run (the
/// defs all name [`MODEL`]).
struct NameCache(Option<(u64, Option<Names>)>);

impl NameCache {
    fn of(&mut self, model: u64) -> Option<Names> {
        match self.0 {
            Some((m, n)) if m == model => n,
            _ => {
                let n = names(model);
                self.0 = Some((model, n));
                n
            }
        }
    }
}

fn wrap(a: f32) -> f32 {
    use core::f32::consts::{PI, TAU};
    if a > PI {
        a - TAU
    } else if a < -PI {
        a + TAU
    } else {
        a
    }
}

/// `o` turned about up toward ground direction `(dx, dy)`, by at most
/// `step` radians, and how far it turned.
fn turn_toward(o: Orientation, dx: f32, dy: f32, step: f32) -> (Orientation, f32) {
    if dx == 0.0 && dy == 0.0 {
        return (o, 0.0);
    }
    let f = o.to_world([1.0, 0.0, 0.0]);
    let heading = libm::atan2f(f[2], f[0]);
    let d = wrap(libm::atan2f(dy, dx) - heading);
    if d.abs() < 1e-4 {
        return (o, 0.0);
    }
    let turn = d.clamp(-step, step);
    let h = heading + turn;
    (Orientation::along(libm::cosf(h), libm::sinf(h)), turn.abs())
}

/// Facing and gait: a moving unit turns toward its velocity, a standing
/// one toward its target; it runs while it moves and idles while it
/// stands. A new clip takes back the bones the script turned (`play`), and
/// a body turning faster than [`RESOLVE_TURN`] carries the aim chain off
/// its solve, so then a unit that has a target is asked to aim again: it
/// answers (and fires) once its body has settled.
#[system(read(Body, Aim), write(Orientation, Anim, Weapons, Callins), without(Dying))]
fn face(run: &Run) {
    let (bodies, aims, orientations, anims, weapons, posts) = (
        run.read::<Body>(),
        run.read::<Aim>(),
        run.write::<Orientation>(),
        run.write::<Anim>(),
        run.write::<Weapons>(),
        run.write::<Callins>(),
    );
    let mut cache = NameCache(None);
    for i in run.rows() {
        let (b, aim, o) = (bodies[i], aims[i], &mut orientations[i]);
        // A def's `Orientation` is all zeros: upright, facing +x.
        if o.rot == [0.0; 4] {
            *o = Orientation::IDENTITY;
        }
        let speed2 = b.vx * b.vx + b.vy * b.vy;
        let mut turned = 0.0;
        if speed2 > STAND_BELOW * STAND_BELOW {
            (*o, turned) = turn_toward(*o, b.vx, b.vy, TURN_RATE * DT);
        } else if aim.target != Entity(0) {
            (*o, turned) = turn_toward(*o, aim.x - b.x, aim.y - b.y, TURN_RATE * DT);
        }
        let a = &mut anims[i];
        let Some(n) = cache.of(a.model) else { continue };
        let running = a.playing(0) == n.run;
        let clip = if !running && speed2 > RUN_FROM * RUN_FROM {
            Some(n.run)
        } else if (running && speed2 < STAND_BELOW * STAND_BELOW) || a.playing(0) == 0 {
            Some(n.survey)
        } else {
            None
        };
        match clip {
            Some(c) if c == n.run => {
                a.play(0, n.run).per_metre(RUN_PER_METRE / b.radius).blend_in(200);
            }
            Some(_) => {
                a.play(0, n.survey).blend_in(300);
            }
            None if turned <= RESOLVE_TURN => continue,
            None => {}
        }
        if aim.target != Entity(0) {
            let w = &mut weapons[i];
            w.ask(0, w.dir(0));
            posts[i].post(callin::AIM);
        }
    }
}

/// Each armed unit's target: the nearest enemy in weapon range. On a new
/// target, and every [`AIM_EVERY`] ticks (staggered by entity), weapon 0
/// is asked to point from the aim-from bone at the target's chest (its
/// `b_Spine02_03` if it has a model, else half its radius up) and `AIM`
/// is posted; a target lost posts [`LOST`].
#[system(
    serial,
    read(Team, Body, Weapon, Anim, Orientation),
    write(Aim, Weapons, Callins),
    get(Body, Anim, Orientation),
    reads_events(Seen),
    without(Dying)
)]
fn acquire(run: &Run) {
    let (teams, bodies, weapon, anims, orientations, aims, weapons, posts, ids) = (
        run.read::<Team>(),
        run.read::<Body>(),
        run.read::<Weapon>(),
        run.read::<Anim>(),
        run.read::<Orientation>(),
        run.write::<Aim>(),
        run.write::<Weapons>(),
        run.write::<Callins>(),
        run.entities(),
    );
    let near = Near::new(run.events::<Seen>());
    let tick = run.tick();
    let mut cache = NameCache(None);
    for i in run.rows() {
        let (me, b, r) = (teams[i].ally, bodies[i], weapon[i].range);
        // The nearest enemy in range; ties keep the first seen.
        let best = near.nearest_enemy(me, b.x, b.y, r);
        let aim = &mut aims[i];
        let Some((_, p)) = best else {
            if aim.target != Entity(0) {
                *aim = Aim {
                    target: Entity(0),
                    x: 0.0,
                    y: 0.0,
                };
                posts[i].post(LOST);
            }
            continue;
        };
        let new = aim.target != p.entity;
        *aim = Aim {
            target: p.entity,
            x: p.x,
            y: p.y,
        };
        if !new && !(ids[i].0 + tick).is_multiple_of(AIM_EVERY) {
            continue;
        }
        let chest = match (
            run.get_of::<Anim>(p.entity),
            run.get_of::<Body>(p.entity),
            run.get_of::<Orientation>(p.entity),
        ) {
            (Some(a), Some(tb), Some(to)) => match cache.of(a.model) {
                Some(n) => a.bone_world(n.spine2, &tb, &to).pos,
                None => [p.x, p.radius * 0.5, p.y],
            },
            _ => [p.x, p.radius * 0.5, p.y],
        };
        let w = &mut weapons[i];
        let from = anims[i].bone_world(w.aim_from[0], &b, &orientations[i]).pos;
        w.ask(0, [chest[0] - from[0], chest[1] - from[1], chest[2] - from[2]]);
        posts[i].post(callin::AIM);
    }
}

/// Every unit's script and, once it is killed, its death.
#[system(read(Body, Orientation), write(Script, Callins, Anim, Weapons), emits(Effect))]
fn scripts(run: &Run) {
    script::resume_with_death(run, unit, death, CAP_MS);
}

/// A weapon off cooldown, with a target and its aim answered by the
/// script, fires: a `DamageRequest`, a muzzle flash, and `FIRED`.
#[system(
    serial,
    read(Team, Body, Anim, Orientation, Weapons, Aim),
    write(Weapon, Callins),
    emits(DamageRequest, Effect),
    without(Dying)
)]
fn fire(run: &Run) {
    let (teams, bodies, anims, orientations, aimed, aims, weapons, posts, ids) = (
        run.read::<Team>(),
        run.read::<Body>(),
        run.read::<Anim>(),
        run.read::<Orientation>(),
        run.read::<Weapons>(),
        run.read::<Aim>(),
        run.write::<Weapon>(),
        run.write::<Callins>(),
        run.entities(),
    );
    for i in run.rows() {
        let w = &mut weapons[i];
        if w.cooldown > 0 {
            w.cooldown -= 1;
            continue;
        }
        let target = aims[i].target;
        if target == Entity(0) || !aimed[i].is_aimed(0) {
            continue;
        }
        emit(&DamageRequest {
            target,
            amount: w.damage,
            ally: teams[i].ally,
        });
        w.cooldown = w.reload;
        let r = bodies[i].radius;
        anims[i].effect_at(
            ids[i],
            run.tick(),
            aimed[i].fire_from[0],
            [FLASH_OFFSET * r, 0.0, 0.0],
            &bodies[i],
            &orientations[i],
            name_id(FLASH),
            2,
            FLASH_SCALE * r,
        );
        posts[i].post(callin::FIRED);
    }
}

/// Each request on one of this range's rows, reduced by its armor. (A
/// system runs once per row range, serial or not, so it emits only for its
/// own rows; a request for a unit without `Armor` is dropped.)
#[system(serial, read(Armor), reads_events(DamageRequest), emits(Damage))]
fn armor(run: &Run) {
    let (armors, ids) = (run.read::<Armor>(), run.entities());
    let requests = run.events::<DamageRequest>();
    let mut by_target: Vec<(u64, usize)> = requests.iter().enumerate().map(|(k, r)| (r.target.0, k)).collect();
    by_target.sort_unstable();
    for i in run.rows() {
        let e = ids[i].0;
        let from = by_target.partition_point(|t| t.0 < e);
        for &(_, k) in by_target[from..].iter().take_while(|t| t.0 == e) {
            let r = requests[k];
            emit(&Damage {
                target: r.target,
                amount: r.amount.saturating_sub(armors[i].value).max(1),
                ally: r.ally,
            });
        }
    }
}

/// This tick's damage: `(target, shooter's allyteam, amount)`, sorted.
fn hits(run: &Run) -> Vec<(u64, u32, u32)> {
    let mut hits: Vec<(u64, u32, u32)> = run
        .events::<Damage>()
        .iter()
        .map(|d| (d.target.0, d.ally, d.amount))
        .collect();
    hits.sort_unstable();
    hits
}

/// The damage `e` takes from enemies of `ally` this tick.
fn taken(hits: &[(u64, u32, u32)], e: u64, ally: u32) -> u32 {
    let from = hits.partition_point(|h| h.0 < e);
    hits[from..]
        .iter()
        .take_while(|h| h.0 == e)
        .filter(|h| h.1 != ally)
        .map(|h| h.2)
        .fold(0, u32::saturating_add)
}

/// Damage lowers health; a unit without a script (a building) at 0 is
/// despawned (a scripted one is killed by `react`).
#[system(serial, read(Team), write(Health), get(Script), reads_events(Damage))]
fn apply(run: &Run) {
    let (teams, health, ids) = (run.read::<Team>(), run.write::<Health>(), run.entities());
    let hits = hits(run);
    for i in run.rows() {
        let total = taken(&hits, ids[i].0, teams[i].ally);
        if total == 0 {
            continue;
        }
        health[i].hp = health[i].hp.saturating_sub(total);
        if health[i].hp == 0 && run.get_of::<Script>(ids[i]).is_none() {
            despawn(ids[i]);
        }
    }
}

/// The crater a killed unit leaves: its cell, [`CRATER_DM_PER_M`]
/// decimetres a metre of its radius below the map's ground there (never
/// deeper, however often units die on it).
fn crater(b: Body) -> TerrainEdit {
    let (x, y) = ((b.x / CELL_SIZE) as i32, (b.y / CELL_SIZE) as i32);
    let depth = (b.radius * CRATER_DM_PER_M) as i32;
    TerrainEdit {
        x0: x,
        y0: y,
        x1: x,
        y1: y,
        set: terrain::HEIGHT,
        blocked: 0,
        height: (start_ground(x, y) - depth).max(0),
        cost: 0,
    }
}

/// A scripted unit hit this tick: an impact (fire and sparks) at its
/// chest and `HIT`; at 0 health it is killed (`life::kill`: its death
/// script runs), and `craters` gives it its [`crater`].
#[system(
    serial,
    read(Team, Health, Body, Anim, Orientation),
    write(Callins),
    get(Dying),
    reads_events(Damage),
    emits(Effect),
    without(Dying)
)]
fn react(run: &Run) {
    let (teams, health, bodies, anims, orientations, posts, ids) = (
        run.read::<Team>(),
        run.read::<Health>(),
        run.read::<Body>(),
        run.read::<Anim>(),
        run.read::<Orientation>(),
        run.write::<Callins>(),
        run.entities(),
    );
    let hits = hits(run);
    let mut cache = NameCache(None);
    for i in run.rows() {
        if taken(&hits, ids[i].0, teams[i].ally) == 0 {
            continue;
        }
        let r = bodies[i].radius;
        if let Some(n) = cache.of(anims[i].model) {
            for (effect, count, scale) in [(FIRE, 6, IMPACT_FIRE_SCALE), (SPARKS, 12, IMPACT_SPARKS_SCALE)] {
                anims[i].effect_at(
                    ids[i],
                    run.tick(),
                    n.spine2,
                    [0.0; 3],
                    &bodies[i],
                    &orientations[i],
                    name_id(effect),
                    count,
                    scale * r,
                );
            }
        }
        posts[i].post(callin::HIT);
        if health[i].hp == 0 {
            life::kill(ids[i], &mut posts[i], run.tick(), 0);
        }
    }
}

/// Every [`CRATER_EVERY`] ticks, the [`crater`]s of the units killed in the
/// ticks since the last batch (a kill's `Dying` is there from the next
/// tick, so each kill is in exactly one batch).
#[system(serial, read(Dying, Body), emits(TerrainEdit))]
fn craters(run: &Run) {
    let tick = run.tick();
    if !tick.is_multiple_of(CRATER_EVERY) {
        return;
    }
    let (dying, bodies) = (run.read::<Dying>(), run.read::<Body>());
    for i in run.rows() {
        let at = dying[i].killed_at;
        if at < tick && at + CRATER_EVERY >= tick {
            emit(&crater(bodies[i]));
        }
    }
}

#[system(serial, read(Team, Factory), emits(FactoryCount))]
fn census(run: &Run) {
    let teams = run.read::<Team>();
    let mut count = [0u32; ALLIES as usize];
    for i in run.rows() {
        if let Some(c) = count.get_mut(teams[i].ally as usize) {
            *c += 1;
        }
    }
    for (ally, count) in count.into_iter().enumerate() {
        emit(&FactoryCount {
            ally: ally as u32,
            count,
        });
    }
}

#[system(serial, write(Match), reads_events(FactoryCount))]
fn judge(run: &Run) {
    let matches = run.write::<Match>();
    let counts = run.events::<FactoryCount>();
    for i in run.rows() {
        let m = &mut matches[i];
        if m.winner != NO_WINNER || run.tick() == 0 {
            continue;
        }
        // One count per allyteam from each of `census`'s row ranges.
        let mut total = [0u32; ALLIES as usize];
        for c in counts {
            if let Some(t) = total.get_mut(c.ally as usize) {
                *t += c.count;
            }
        }
        let lost: Vec<u32> = (0..ALLIES).filter(|&a| total[a as usize] == 0).collect();
        match lost.len() {
            0 => {}
            1 => m.winner = (lost[0] + 1) % ALLIES,
            _ => m.winner = DRAW,
        }
        if m.winner != NO_WINNER {
            m.ended_at = run.tick();
        }
    }
}

/// The callins a unit's script wakes for.
const WAKE: u32 = callin::AIM | callin::FIRED | callin::HIT | LOST;

fn names_of(u: Unit) -> Names {
    let model = u.get::<Anim>().model;
    names(model).unwrap_or_else(|| panic!("model {model:#x} lacks a clip or bone the script uses (is it {MODEL}?)"))
}

/// `wait`, or the first callin of [`WAKE`] (its bits; 0: `wait` ended).
async fn or_callin(u: Unit, wait: impl Future<Output = ()>) -> u32 {
    match race(wait, u.callin(WAKE)).await {
        Either::Left(()) => 0,
        Either::Right(k) => k,
    }
}

/// A unit's script (the gait is `face`'s): it aims weapon 0 when asked,
/// recoils when it fires, flinches when hit while not aiming, and gives
/// its spine, neck and head back to the clips when its target is lost.
async fn unit(u: Unit) {
    let n = names_of(u);
    // Aimed from the body (a stable origin), fired from the head (the
    // muzzle): the head's forward follows the spine-to-target line.
    u.update(|w: &mut Weapons| {
        w.aim_from[0] = n.spine2;
        w.fire_from[0] = n.head;
    });
    let mut next = 0;
    loop {
        let c = match core::mem::take(&mut next) {
            0 => u.callin(WAKE).await,
            c => c,
        };
        if c & callin::FIRED != 0 {
            // The kick: the head up and back; the next aim turns it again.
            u.update(|a: &mut Anim| {
                a.turn_by(n.head, Axis::RIGHT, deg(-6.0), deg(720.0)).ramp(deg(3600.0));
            });
        }
        if c & callin::HIT != 0 && !u.get::<Anim>().is_manual(n.spine2) {
            next |= flinch(u, n).await;
        }
        if c & LOST != 0 {
            next |= relax(u, n).await;
        }
        if u.get::<Weapons>().wants_aim(0) {
            next |= aim(u, n).await;
        }
    }
}

/// The head jerked up and back, then given back to the clips.
async fn flinch(u: Unit, n: Names) -> u32 {
    u.update(|a: &mut Anim| {
        a.turn_by(n.head, Axis::RIGHT, deg(-15.0), deg(720.0)).ramp(deg(3600.0));
    });
    let k = or_callin(u, u.turned(n.head)).await;
    if k != 0 {
        return k;
    }
    u.update(|a: &mut Anim| {
        a.turn_by(n.head, Axis::RIGHT, deg(15.0), deg(240.0)).ramp(deg(1200.0));
    });
    let k = or_callin(u, u.turned(n.head)).await;
    if k == 0 {
        u.update(|a: &mut Anim| a.release(n.head));
    }
    k
}

/// The aim bones turned back to rest, then given back to the clips
/// (unless a callin comes first: its bits).
async fn relax(u: Unit, n: Names) -> u32 {
    u.update(|a: &mut Anim| {
        for bone in [n.spine2, n.neck, n.head] {
            if a.is_manual(bone) {
                a.turn(bone, Axis::UP, 0.0, deg(180.0)).ramp(deg(720.0));
            }
        }
    });
    let k = or_callin(u, async {
        join(u.turned(n.spine2), join(u.turned(n.neck), u.turned(n.head))).await;
    })
    .await;
    if k == 0 {
        u.update(|a: &mut Anim| {
            for bone in [n.spine2, n.neck, n.head] {
                a.release(bone);
            }
        });
    }
    k
}

/// Answer weapon 0's requests: the spine about up, then the neck, then the
/// head toward the asked direction; a new request retargets the turn in
/// progress. Returns the callins other than `AIM` that came meanwhile; a
/// [`LOST`] ends it.
async fn aim(u: Unit, n: Names) -> u32 {
    let mut other = 0;
    while u.get::<Weapons>().wants_aim(0) {
        for bone in [n.spine2, n.neck, n.head] {
            loop {
                let d = u.to_unit(u.get::<Weapons>().dir(0));
                u.update(|a: &mut Anim| {
                    if bone == n.spine2 {
                        let yaw = aim_angle(Axis::UP, Axis::FORWARD, a.dir_in(bone, d));
                        a.turn(bone, Axis::UP, yaw, deg(180.0)).ramp(deg(720.0));
                    } else {
                        let d = a.dir_in(bone, d);
                        a.turn_toward(bone, Axis::FORWARD, d, deg(720.0)).ramp(deg(3600.0));
                    }
                });
                let k = or_callin(u, u.turned(bone)).await;
                other |= k & !callin::AIM;
                if k & LOST != 0 {
                    return other;
                }
                if k == 0 {
                    break;
                }
            }
        }
        // The idle clip and the body carry the chain while it turns:
        // answer the newest request once the head points along it, else go
        // round the chain again.
        let (a, w) = (u.get::<Anim>(), u.get::<Weapons>());
        let f = a
            .bone_world(n.head, &u.get::<Body>(), &u.get::<Orientation>())
            .dir(Axis::FORWARD);
        let d = w.dir(0);
        if f[0] * d[0] + f[1] * d[1] + f[2] * d[2] < AIM_COS {
            continue;
        }
        u.update(|w: &mut Weapons| w.set_aimed(0, w.asked[0]));
    }
    other
}

/// The death: the aim bones back to the clips, `Survey` once, a fall on
/// its side, its pose held, smoke where the spine lies, a while lying
/// still; then `Fate::Remove` despawns it.
async fn death(u: Unit) -> Fate {
    let n = names_of(u);
    let r = u.get::<Body>().radius;
    u.update(|a: &mut Anim| {
        for bone in [n.spine2, n.neck, n.head] {
            a.release(bone);
        }
        a.play(0, n.survey).once().blend_in(200);
        a.turn(n.root, Axis::FORWARD, deg(90.0), deg(360.0)).ramp(deg(720.0));
    });
    u.turned(n.root).await;
    // Down: the pose holds while it lies.
    u.update(|a: &mut Anim| {
        a.layer(0).speed(0.0);
    });
    u.effect_at(n.spine, [0.0, 0.2 * r, 0.0], name_id(SMOKE), 8, SMOKE_SCALE * r);
    u.sleep(LIE_MS).await;
    Fate::Remove
}

schedule!(
    host(map_starts),
    start,
    publish_bases,
    produce,
    host(catalog_spawn),
    host(nav),
    host(spatial),
    scan,
    sort_seen,
    orders,
    face,
    acquire,
    scripts,
    host(anim),
    fire,
    armor,
    apply,
    react,
    craters,
    census,
    judge,
    host(fx)
);
