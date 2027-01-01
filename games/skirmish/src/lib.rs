//! Skirmish: two allyteams of units on a nav map, defined by content.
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
//! Second game parameter: bits 0..16 = the crater depth in percent of
//! [`CRATER_DEPTH`]'s and of each weapon's crater's (0: 100%;
//! [`crater_percent`]); bits 16..32, 32..48 and 48..64 = the jets, gunships
//! and scouts each allyteam starts with ([`start_aircraft`]; the client gives
//! one aircraft for twelve units).
//!
//! The units are four kinds (`content/defs/units.json`) in two factions
//! ([`FACTIONS`]): allyteam 0 fields mechs, allyteam 1 monsters. Each is
//! drawn at its own size (the model is fitted to `Body.radius`) and wears
//! the model its `Layers` names: `scout` (Scout, the mech Leela) and `alien`,
//! `heavy` (Heavy, Mike) and `orc`, `amphibian` (Amphibious, George) and
//! `frog`, `gunner` (Scout, Stan) and `demon`. A monster def is its mech
//! def on another model. Each runs a script ([`unit_script`]) over its model's rig ([`names`]): it
//! aims its weapon by turning its chest, then its gun arm (George, Mike,
//! Stan, and every monster: the left arm, whose hand holds the Demon's
//! trident and the Orc's axe) or its neck and head (Leela); it plays its
//! `Shoot` clip over its gait when it fires (a monster's is its punch,
//! thrown with the free hand), flinches when hit, and on death plays its
//! `Death` clip, smokes and is removed.
//!
//! Systems, in schedule order:
//! * `map_starts` (host, tick 0): the map's start points.
//! * `start` (tick 0): each allyteam's factory at its base and its
//!   starting units ([`FACTIONS`]) in a disc around it ([`place`]; places a
//!   unit cannot stand in are left out), as
//!   `SpawnRequest`s, and the `Match` (with the bases); the
//!   engine's catalogue service spawns the defs (`content/defs/`). The
//!   starting units hold their places until ordered.
//! * `produce`: from its `start_tick` (content: 1,800, a minute in), a
//!   factory earns `income` metal a tick; when it has `cost`
//!   it starts a unit and spawns it `build_ticks` later beside itself,
//!   taking its defs in turn (`builds` to `builds_11`).
//! * `host(ground)` → `host(nav)` → `host(ground_units)`,
//!   `host(ground_fixed)`: last tick's craters committed to the world's
//!   ground (its digest part), nav steps the units on it, then every unit
//!   and building gets the ground under it (`Ground`: height and normal;
//!   ships on the water).
//! * `scan`: every damageable unit that is not dying publishes where it is
//!   (`Presence`).
//! * `incoming` → `sort_seen` ([`flight`]): what the shots in flight will
//!   likely do to their targets, and where those that can be shot down are;
//!   then everything seen sorted for the searches ([`Near`]), each with
//!   what is on its way to it ([`Seen::due`]).
//! * `guide` → `host(shots)` ([`flight`]): the shots that steer turn toward
//!   their targets, or take another when theirs is gone; then the engine
//!   moves every shot (`ae_sdk::shots`) and tells whose flight ended.
//! * `mount`: a new unit's `Loadout` (content) into its weapon slots
//!   (`ae_sdk::weapons::Arms`), in the tick it is spawned.
//! * `engage`: each armed unit's `Engage` from its hooks ([`hooks`]): hold
//!   at 0.9 of its first weapon's range, enemies looked for out to
//!   [`ACQUIRE`] times it, a blocked target kept for [`PATIENCE`].
//! * `issue` → `orders` ([`commands`]): players' `Order`s (move, fight,
//!   attack a unit or an area, patrol, guard, stop; replace, append, insert
//!   at the front, toggle; stance), each unit's share (its place on a drawn
//!   line), into each unit's `Queue` (or `Stance`), and the queue's head into
//!   nav orders (nav takes them next tick). A unit from the factory first
//!   gathers at its allyteam's rally point; a fight engages around its way
//!   and goes back onto it; an attack goes after its unit until that is
//!   gone. Nothing moves to attack on its own: players and bots (`ae_bot`)
//!   send the attacks. A unit whose first slot is blocked goes to the place
//!   `fire` found for a clear line (`Seek`): attacking, until its line
//!   clears or it gives up; with no orders, within [`LEASH`] of its place,
//!   where it goes back once it has no target.
//! * `face`: a unit turns toward where it moves, or, standing, toward its
//!   target ([`TURN_RATE`]); it runs (`Run`, its pace following the ground
//!   speed, its rig's [`Names::run_per_metre`]) while it moves and idles
//!   (`Idle`) while it stands (`AnimCmd`s).
//! * `acquire`: each of a unit's weapon slots takes a target by its
//!   `Stance` (at will: the nearest enemy in the slot's weapon range that
//!   its weapon picks, those that will likely die of what is in flight at
//!   them last; for a while after giving up on one, the nearest it can
//!   shoot; before any, under every stance but hold, a shot to shoot down,
//!   for a weapon that picks `projectile`; and before the stance's, the one
//!   its unit is told to attack) and asks
//!   its aim to point from its aim-from bone at the target's chest, on a
//!   new target and every [`AIM_EVERY`] ticks (posting `AIM`); the last
//!   slot to lose its target posts [`LOST`].
//! * `scripts`: every unit's script and death (`resume_with_death`).
//! * `animate`: the tick's `AnimCmd`s folded into each unit's clip layers
//!   (`Layers`) and its custom bones, child entities with a `BoneId` and a
//!   `BoneAnim` (`ae_sdk::anim::apply`); `bones` despawns released bones
//!   whose fade has ended (`ae_sdk::anim::reap`). The sim never samples a
//!   clip: the client poses every visible unit on the GPU.
//! * `impacts` ([`flight`]): the shots whose flight ended go into their next
//!   phase, or end in an `Explosion` as `fire`'s do; `shoot_down`, after
//!   `fire`: those shot at lose health, and are gone at 0.
//! * `fire` → `on_hit`, `blasts`: a weapon slot off cooldown whose aim the
//!   script has answered shoots at its target's chest, unless something
//!   its shot would hit blocks its line of fire from the muzzle (the
//!   ground, a rock, the water, an ally it avoids: it holds its fire, the unit
//!   looks for a place to shoot from, and after [`PATIENCE`], or twice that
//!   on its way to one, the slot gives up on the target for
//!   [`GIVE_UP_FOR`]): a shot along a ray
//!   (`ae_sdk::spatial::rays`), spread by the weapon's half-angles, ends in
//!   an `Explosion` (its weapon's damage, blast radius and falloff, collide
//!   mask, crater and effects; `data`) on the first unit, ground or water
//!   it meets, or is lost; a `target_only` weapon's explosion is on its
//!   target; a `projectile` weapon's is a `Shot` of its own, aimed at where
//!   its target will be; a `beam` weapon's is a [`Beam`] of its own that
//!   `beams` ([`beams`](mod@beams)) turns after the slot's target and lets burn, an
//!   `Explosion` a tick, while it is on. Each shot (a beam as it
//!   comes on) shows a muzzle flash at the fire-from bone and posts
//!   `FIRED`. Each row with `Health` hands the explosions that reach it to
//!   its hooks ([`hooks::Standard::on_hit`]): one on it directly in full,
//!   a blast whose sphere reaches its body (a sphere of its radius on its
//!   ground) a share falling off linearly to the blast's `edge` at its
//!   radius, and only where the blast's collide mask lets it hurt the row
//!   (enemies, by default); each hit does its share less armour (at least
//!   1), a hit unit shows an impact at its chest and gets `HIT`, and one at
//!   0 health is killed into its death script (`life::kill`, [`deaths`]), as is a
//!   building. Either blows up as it dies, by its death weapon: an
//!   `Explosion` too, which hurts all near it, its own side's as well. One
//!   that lives is pushed away from each blast by its `impulse` (nav's
//!   `Push`). Either leaves its
//!   wreck ([`wrecks`]). `blasts` shows each blast's
//!   effect where it goes off by medium (ground, water, under water, air:
//!   the map's starting water), and digs its crater where it goes off on
//!   the ground, or less the higher above it (`impact_crater`). A killed unit blows a crater where it
//!   fell (a bowl [`CRATER_RADIUS`] times its radius wide, [`CRATER_DEPTH`]
//!   of that deep times the second parameter's crater scale, a rim and
//!   ejecta from what it dug; nav evens the ground out so that no step ends
//!   steeper than [`CRATER_MAX_STEP`], and craters on one spot widen into a
//!   basin) through nav's `TerrainCrater`, the tick after the kill
//!   (`craters`); every crater lands the tick after it is emitted (the
//!   ground a player sees follows at once, movement when nav's next repair
//!   lands them, at most every 2 s). `on_hit` and `blasts` read the stream
//!   `fire` emits, in event order, so the result never depends on how many
//!   workers emitted.
//! * `census` → `judge`: factories counted per allyteam; when one has none
//!   left, the other wins (`Match.winner`, `Match.ended_at`); when both lose
//!   their last in the same tick it is a draw (`DRAW`).
//! * `place_props`, `crush` ([`props`]): the map's props, spawned as entities
//!   that stand in units' way, and felled when a unit strong enough walks
//!   through one; `on_hit_props`, after `fire`: the explosions off their
//!   health. `host(cover)`: the rocks, which stop shots.
//! * `expire`: lasting effects' entities whose time is up are despawned.
//! * `host(sensors)`: what each allyteam sees now and has seen
//!   ([`Visibility`]), from where the tick left everyone.
//! * `view_rows`, `view_bones`, `view_shots`, `view_beams`, `view_fx`,
//!   `view_fx_lasting`, `view_singles`: outside the tick, when a player's frame is
//!   streamed: what each player sees ([`view`]), effects included (on the
//!   `fx` channel).
//!
//! Hooks ([`hooks`], `ae_sdk::weapons::UnitHooks`): `engage`, `fire` and
//! `on_hit` call each unit's hooks for what is the unit's to decide (one
//! kind for every unit and building so far).
//!
//! Effects ([`effect`]): a weapon (`content/data/weapons.json`, [`data`])
//! names its muzzle effect (`fire`) and its explosion's effects by medium
//! (the ground's is a victim's impact); a unit's death is a weapon too
//! (`Death`), whose explosion's ground effect is the one it dies in. An
//! effect of no lifetime is a record on the `fx` channel; a lasting one
//! (the explosion) is an entity of its own until it expires.

use ae_sdk::aim::{Orientation, Weapons, bone_world};
use ae_sdk::anim::{self, AnimCmd, Animator, Axis, BoneAnim, BoneId, Layers};
use ae_sdk::catalog::{SpawnRequest, def_id};
use ae_sdk::expire::{Expires, despawn_expired};
use ae_sdk::fx;
use ae_sdk::life::Dying;
use ae_sdk::nav::{
    ANY_DEPTH, Body, CELL_SIZE, Ground, MapProp, MapStart, MovementClass, NavAgent, Obstacle, Position, Push, Team,
    TerrainCrater, start_ground, start_water,
};
use ae_sdk::script::{self, Callins, Script, Unit, callin};
use ae_sdk::shots::{self, Launch, Shot, ShotMotion};
use ae_sdk::spatial::{HIT_COVER, HIT_GROUND, HIT_NONE, HIT_UNIT, HIT_WATER, Ray, RayHit};
use ae_sdk::water::{Dive, step_dive};
use ae_sdk::weapons::{
    Arms, Attacked, Ctx, Engage, Explosion, Loadout, Reach, Stance, arc, blocked, collide, domain, medium, outcome,
    shot_hash, spread, target, turned,
};
use ae_sdk::{Entity, Run, Spawn, emit, emit_all, schedule, set_single, system};

/// The movement classes; a def's `NavAgent::profile` is an index. A class's
/// `radius` covers its widest def, `crush` is what its units walk through
/// ([`props`]).
pub const MOVERS: [MovementClass; 7] = [
    MovementClass {
        name: "Scout",
        clearance_cells: 1,
        max_slope: 135,
        radius: 3.0,
        speed: CELL_SIZE * 14.0,
        min_depth: 0,
        max_depth: 20,
        hover: false,
        crush: 60,
    },
    MovementClass {
        name: "Heavy",
        clearance_cells: 2,
        max_slope: 95,
        radius: 5.0,
        speed: CELL_SIZE * 10.0,
        min_depth: 0,
        max_depth: 20,
        hover: false,
        crush: 400,
    },
    MovementClass {
        name: "Ship",
        clearance_cells: 2,
        max_slope: 60,
        radius: 10.0,
        speed: CELL_SIZE * 9.0,
        min_depth: 30,
        max_depth: ANY_DEPTH,
        hover: false,
        crush: 0,
    },
    MovementClass {
        name: "Hover",
        clearance_cells: 1,
        max_slope: 110,
        radius: CELL_SIZE * 0.40,
        speed: CELL_SIZE * 13.0,
        min_depth: 0,
        max_depth: ANY_DEPTH,
        hover: true,
        crush: 0,
    },
    MovementClass {
        name: "Amphibious",
        clearance_cells: 1,
        max_slope: 110,
        radius: CELL_SIZE * 0.48,
        speed: CELL_SIZE * 9.0,
        min_depth: 0,
        max_depth: ANY_DEPTH,
        hover: false,
        crush: 150,
    },
    // It dives ([`depths`]): the water is deep enough to be under it.
    MovementClass {
        name: "Submarine",
        clearance_cells: 2,
        max_slope: 120,
        radius: 8.0,
        speed: CELL_SIZE * 9.0,
        min_depth: 120,
        max_depth: ANY_DEPTH,
        hover: false,
        crush: 0,
    },
    MovementClass {
        name: "Crawler",
        clearance_cells: 2,
        max_slope: 95,
        radius: 5.0,
        speed: CELL_SIZE * 9.0,
        min_depth: 0,
        max_depth: ANY_DEPTH,
        hover: false,
        crush: 400,
    },
];
/// The classes of ships and of what dives, in [`MOVERS`].
pub const SHIP: usize = 2;
pub const SUBMARINE: usize = 5;
ae_sdk::movement_classes![
    MOVERS[0], MOVERS[1], MOVERS[2], MOVERS[3], MOVERS[4], MOVERS[5], MOVERS[6]
];

// The engine services' components (Def, Team and Body are only ever
// created by the catalogue service).
ae_sdk::use_catalog!();

/// Script slots: the most units and wrecks with a script at once. A slot is
/// one unit's script and death, or a building's, a wreck's or a burning prop's.
pub const SLOTS: u32 = 1 << 16;
ae_sdk::script_slots!(
    SLOTS,
    with_death(unit_script::unit, deaths::death),
    deaths::building,
    props::burning,
    wreck_scripts::wreck
);

pub use ae_skirmish_components::*;

pub mod air;
pub mod air_arms;
pub mod air_script;
pub mod beams;
pub mod commands;
pub mod damage;
pub mod data;
pub mod deaths;
pub mod effect;
pub mod flight;
pub mod hooks;
pub mod near;
pub mod patrol;
pub mod pilots;
pub mod props;
mod seen;
pub mod unit_script;
pub mod view;
pub mod wreck_scripts;
pub mod wrecks;
use air::fly;
use air_arms::{air_acquire, drop_bombs};
use beams::{beam_aims, beams};
use commands::{issue, orders};
use deaths::buildings;
use effect::held;
use flight::{guide, impacts, incoming, shoot_down};
use hooks::hooks;
use near::Near;
use patrol::patrol;
use pilots::pilots;
use props::{Solids, burning_props, crush, on_hit_props, place_props, settle};
use view::{
    view_beams, view_bones, view_fx, view_fx_lasting, view_props, view_rows, view_shots, view_singles, view_wrecks,
};
use wreck_scripts::{crushed_wrecks, thin_wrecks, wreck_scripts};
use wrecks::{on_hit_wrecks, settle_wrecks, sink_wrecks, trodden};

// `Look`: only content sets it; no system names it. Its record goes in this
// crate so it is in the module's schema.
ae_sdk::declare!(Look);
// `Ghost`: the stream systems' rows only (none yet).
ae_sdk::declare!(Ghost);

/// `Run` clip seconds a metre, times the radius, of a model with no gait of
/// its own here (one given by `--model`).
pub const RUN_PER_METRE: f32 = 0.6;
/// The mechs' `Run` clip seconds a metre, times the radius: the clip's
/// length times the model's footprint over its stride, the ground a cycle
/// covers in model units (measured in Blender: how far a foot slides back
/// while it bears weight, over the cycle; Leela and George 12.5, Mike 8.8,
/// Stan 9.5).
pub const MECH_GAITS: [(&str, f32); 4] = [("leela", 0.139), ("george", 0.140), ("mike", 0.327), ("stan", 0.305)];
/// The monsters' `Run` clip seconds a metre, times the radius: the model's
/// footprint (as given at convert, to draw each about as tall as the mech
/// it stands in for) over how fast a planted foot slides back while the
/// clip plays, the pace at which the feet would hold the ground. An
/// estimate from the foot bones of the `.glb`s (the four share the clip):
/// the feet slide at 5.3 and 8.2 model units a second, 6.75 taken; not yet
/// checked on a running unit. The same measure gives the mechs 0.09 to
/// 0.15, under their [`MECH_GAITS`].
pub const MONSTER_GAITS: [(&str, f32); 4] = [("alien", 0.160), ("demon", 0.187), ("orc", 0.233), ("frog", 0.120)];
/// The layer a fired `Shoot` plays on, added over the gait's two.
pub const SHOOT_LAYER: usize = 2;
/// How long a gun arm fades from its clips into its aim, ms.
pub const ARM_FADE_MS: u32 = 150;

/// Attack-move acquisition range as a multiple of the weapon's range.
pub const ACQUIRE: f32 = 1.5;
/// How far in front of its base (toward the enemy) a new unit gathers, metres.
pub const RALLY: f32 = 220.0;
/// Units that first show up before this tick are the starting units: they
/// stay where `start` put them rather than rally.
pub const START_TICKS: u64 = 30;

/// Units each allyteam starts with when the parameter does not say.
pub const START_UNITS: u64 = 6;
/// An allyteam's side: the factory def it starts with (which builds its
/// unit defs) and its starting units' defs, in turn around the ring.
pub struct Faction {
    pub factory: &'static str,
    pub roster: [&'static str; 6],
    /// The roster's movement classes ([`MOVERS`]): the defs'
    /// `NavAgent::profile`.
    pub classes: [usize; 6],
    /// Its jet, its gunship and its scout.
    pub aircraft: [&'static str; 3],
    /// What it has besides on a map with deep water near its base: the def
    /// that builds its navy there ([`yard`]) and the ones it starts with.
    pub shipyard: &'static str,
    pub navy: [&'static str; 4],
    pub navy_classes: [usize; 4],
}

/// Each allyteam's faction: allyteam 0 fields the mechs, allyteam 1 the
/// monsters. A monster def is the mech def of its role on a monster's
/// model (`content/defs/units.json`): `alien` a `scout`, `demon` a
/// `gunner`, `orc` a `heavy`, `frog` a `amphibian`, `dragon` a `jet` and
/// `drake` a `gunship`; the `den` a
/// `factory` that builds them.
pub const FACTIONS: [Faction; ALLIES as usize] = [
    Faction {
        factory: "factory",
        roster: ["scout", "gunner", "heavy", "scout", "amphibian", "gunner"],
        classes: [0, 0, 1, 0, 4, 0],
        aircraft: ["jet", "gunship", "drone"],
        shipyard: "shipyard",
        navy: ["battleship", "submarine", "crawler", "crawler"],
        navy_classes: [SHIP, SUBMARINE, 6, 6],
    },
    Faction {
        factory: "den",
        roster: ["alien", "demon", "orc", "alien", "frog", "demon"],
        classes: [0, 0, 1, 0, 4, 0],
        aircraft: ["dragon", "drake", "imp"],
        shipyard: "wharf",
        navy: ["galleon", "shark", "crab", "crab"],
        navy_classes: [SHIP, SUBMARINE, 6, 6],
    },
];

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
/// A running unit's clip speed is set again when the ground speed asks
/// for one this far off (a fraction): each change is a command and a
/// layer upload, so small drifts are left alone.
pub const PACE_SLACK: f32 = 0.1;
/// The death script's cap, milliseconds.
pub const CAP_MS: u32 = 8000;
/// How long a fallen unit lies before it is removed, milliseconds.
pub const LIE_MS: u32 = 3000;
/// A killed unit's crater radius, in its body's radii.
pub const CRATER_RADIUS: f32 = 4.0;
/// The crater's depth at its centre, in crater radii (at a crater scale of
/// 100%): a tenth of an impact crater's 0.25, so a battle scars the ground
/// rather than ploughing it.
pub const CRATER_DEPTH: f32 = 0.025;
/// The rim's height at most, in crater radii (a tenth of 0.06).
pub const CRATER_RIM: f32 = 0.006;
/// How far the ejecta reach, in crater radii.
pub const CRATER_EJECTA: f32 = 3.0;
/// The share of the dug material the rim and ejecta take (the rest is
/// dust).
pub const CRATER_RETENTION: f32 = 0.6;
/// The steepest step (decimetres) between neighbouring cells a crater may
/// leave: below every land class's `max_slope` (the heavy's 95).
pub const CRATER_MAX_STEP: u32 = 80;

/// The jets, gunships and scouts each side starts with: the second game
/// parameter's bits from 16, from 32 and from 48, 16 each (0 there: none).
pub fn start_aircraft(param2: u64) -> [u64; 3] {
    [16, 32, 48].map(|from| (param2 >> from) & 0xFFFF)
}

/// The crater scale in the second game parameter, percent (0 there: 100).
pub fn crater_percent(param2: u64) -> u32 {
    match param2 & 0xFFFF {
        0 => 100,
        n => n as u32,
    }
}
/// A blast whose overkill is this share of the unit's full health or more
/// ([`Blow::severity`]) blows it apart ([`deaths`]).
pub const APART: f32 = 0.2;
/// How long a wreck takes to go into the ground at its end, milliseconds.
pub const WRECK_SINKS_MS: u32 = 6000;
/// The most wrecks that stay (`lasts_ms` 0) at once: past it the oldest go
/// into the ground.
pub const WRECKS_STAY: usize = 2048;
/// A fallen unit's smoke (`content/data/effects.json`), at the scale of
/// its radius.
pub const WRECK_SMOKE: &str = "wreck_smoke";
/// A death's explosion scale a metre of the unit's radius, within
/// [`EXPLOSION_SCALES`] (master's `radius / 6`, 0.6 to 3). Muzzle and
/// impact effects take the unit's radius as their scale; their layers
/// size themselves from it.
pub const EXPLOSION_SCALE: f32 = 1.0 / 6.0;
pub const EXPLOSION_SCALES: (f32, f32) = (0.6, 3.0);
/// The muzzle effect's place: ahead of the fire-from bone along where the
/// muzzle points ([`Names::muzzle`]), metres a metre of the unit's radius.
pub const FLASH_OFFSET: f32 = 0.3;

/// How far before a shot's point the ground or the water must be hit to
/// block its line of fire, metres: a point on the ground (or a target's
/// aim point just above it) is not blocked by the ground there.
pub const LOF_SLACK: f32 = 1.0;
/// How near the ground it is told to shoot at ([`command::GROUND`]) a shot
/// must meet the ground, a rock or the water to be let go, metres: along
/// flat ground the least rise stops it short.
pub const SPOT_SLACK: f32 = 8.0;
/// How long a slot keeps a target its line of fire to is blocked, seconds,
/// before it gives up on it (`Engage::patience`; twice that once it
/// went for a place to shoot from), and how long it then leaves it alone and is wary
/// ([`Arms::wary`]: it takes only enemies its line of fire to is clear),
/// and for how long after a shot it stays wary, on top of its reload.
pub const PATIENCE: f32 = 5.0;
pub const GIVE_UP_FOR: f32 = 15.0;
pub const WARY_AFTER: f32 = 1.0;
/// How long a line of fire must be blocked before anything is done about
/// it, seconds (a limb or a step may block it for a moment). A slot the
/// water blocks gives up then: no place helps.
pub const SETTLE: f32 = 0.5;
/// How far from its place a unit with no orders goes for a clear line,
/// metres (`Engage::leash`), and how long after it last had a target it
/// goes back, seconds.
pub const LEASH: f32 = 40.0;
pub const HOME_AFTER: f32 = 1.0;
/// The places a blocked unit looks at for a clear line ([`find_spots`]):
/// this far from where it is, metres, in each of [`SEEK_TURNS`], and the
/// time between two looks that found none, seconds.
pub const SEEK_STEPS: [f32; 3] = [16.0, 32.0, 64.0];
/// The (cosine, sine) of 0°, ±45°, ±90° and ±135° off the target's
/// direction.
pub const SEEK_TURNS: [(f32, f32); 7] = [
    (1.0, 0.0),
    (DIAGONAL, DIAGONAL),
    (DIAGONAL, -DIAGONAL),
    (0.0, 1.0),
    (0.0, -1.0),
    (-DIAGONAL, DIAGONAL),
    (-DIAGONAL, -DIAGONAL),
];
const DIAGONAL: f32 = core::f32::consts::FRAC_1_SQRT_2;
pub const SEARCH_EVERY: f32 = 0.5;
/// A target chosen on its own is passed over while the damage in flight at
/// it is expected to kill it: from this share of its health on
/// ([`Seen::due`]), the one a slot has from all of it, so that a slot does
/// not go back and forth. With none else it is as good as any.
pub const DOOMED: f32 = 0.75;
pub const DOOMED_HELD: f32 = 1.0;
/// How likely a shot that steers must be to hit for its damage to count as
/// certain ([`Incoming::sure`]).
pub const SURE: f32 = 0.95;
/// A unit that attacks stops at this share of its weapon's reach.
pub const HOLD_WITHIN: f32 = 0.9;
/// How far a target may get from where it was heading, as a share of the way
/// it walks while a shot flies there.
pub const STRAY: f32 = 0.35;
/// A place to shoot from is within this share of the weapon's range: a few
/// metres inside where `orders` holds (`Engage::a`, 0.9 of it), so a unit
/// that stops a little off it does not go on toward its target.
pub const SEEK_WITHIN: f32 = 0.85;
/// With no clear place an attack-moving unit goes this far toward its
/// target, metres, and looks again.
pub const ADVANCE: f32 = 32.0;
/// Above every map's ground, and this far below 0 below it, metres.
const SKY: f32 = 4000.0;
/// How far the gun may point under a high arc's launch and shoot (the
/// difference of the two directions' rises).
pub const RAISED: f32 = 0.1;
/// A shot reaches at least this many times the distance to its point.
pub const SHOT_REACH: f32 = 1.05;
/// A shot that hits the ground or the water goes off this far back along
/// its path, metres: on the side it came from (and so on the map: the
/// ground march clips the shot to it).
pub const SURFACE_BACKOFF: f32 = 0.01;

/// How often a beam's hits show an effect, and how often the unit it is on
/// feels them (`HIT`), seconds.
pub const BEAM_SHOWN: f32 = 0.1;
pub const BEAM_FELT: f32 = 0.5;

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
    let c = ae_sdk::math::sqrt(PLACE_AREA / core::f32::consts::PI);
    let skip = (PLACE_HOLE / c) * (PLACE_HOLE / c);
    let r = c * ae_sdk::math::sqrt(i as f32 + skip);
    let turns = i as f32 * GOLDEN / core::f32::consts::TAU;
    let a = (turns - ae_sdk::math::floor(turns)) * core::f32::consts::TAU;
    let (cos, sin) = cos_sin(a);
    (r * cos, r * sin)
}

/// How far [`place`] reaches for `units` units, with a margin.
fn reach(units: u64) -> f32 {
    let (x, y) = place(units.saturating_sub(1));
    ae_sdk::math::sqrt(x * x + y * y) + 30.0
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

/// How many of [`place`]'s places in a row may be none for a unit before it is
/// put in the first of them after all: some 430 m around the base.
const PLACES: u64 = 4096;

/// Which of [`place`]'s places each starting unit of an army takes: the next
/// one its class can stand in (`fits(class, x, y)`), so none starts in a
/// cliff, a rock or water too deep for it. `classes`: the units'.
fn places(
    classes: impl Iterator<Item = usize>,
    place: impl Fn(u64) -> (f32, f32),
    fits: impl Fn(usize, f32, f32) -> bool,
) -> Vec<(f32, f32)> {
    let (mut next, mut nowhere) = (0, [false; MOVERS.len()]);
    let mut out = Vec::new();
    for class in classes {
        let free = match nowhere[class] {
            true => None,
            false => (next..next + PLACES).find(|&i| {
                let (x, y) = place(i);
                fits(class, x, y)
            }),
        };
        nowhere[class] = free.is_none();
        let i = free.unwrap_or(next);
        out.push(place(i));
        next = i + 1;
    }
    out
}

/// Where the navy of the base at `base` is built: the nearest open water a
/// submarine can dive in, first looked for toward the enemy's base `foe`, and
/// at most [`YARD_REACH`] away. `None`: this map has none, and so no navy.
fn yard(base: (f32, f32), foe: (f32, f32)) -> Option<(f32, f32)> {
    let deep = |x: f32, y: f32| {
        let cell = |v: f32| ae_sdk::math::floor(v / CELL_SIZE) as i32;
        start_water(cell(x), cell(y)) >= MOVERS[SUBMARINE].min_depth as i32 && MOVERS[SUBMARINE].fits(cell(x), cell(y))
    };
    let (dx, dy) = (foe.0 - base.0, foe.1 - base.1);
    let d = ae_sdk::math::sqrt(dx * dx + dy * dy).max(1.0);
    let ahead = (dx / d, dy / d);
    // The point `r` metres off, `k` 24ths of a turn from straight ahead.
    let at = |(x, y): (f32, f32), r: f32, k: u32| {
        let (c, s) = cos_sin(k as f32 * core::f32::consts::TAU / 24.0);
        (x + r * (ahead.0 * c - ahead.1 * s), y + r * (ahead.1 * c + ahead.0 * s))
    };
    let mut r = PLACE_HOLE;
    while r <= YARD_REACH {
        // To one side and the other by turns.
        for k in (0..24u32).map(|i| if i % 2 == 0 { i / 2 } else { 24 - i.div_ceil(2) }) {
            let p = at(base, r, k);
            let open = || {
                (0..24u32).step_by(3).all(|k| {
                    [40.0, 90.0].iter().all(|&r| {
                        let (x, y) = at(p, r, k);
                        deep(x, y)
                    })
                })
            };
            if deep(p.0, p.1) && open() {
                return Some(p);
            }
        }
        r += 2.0 * CELL_SIZE;
    }
    None
}

/// How far from its base a side's navy is built at most, metres.
pub const YARD_REACH: f32 = 1000.0;

#[system(reads_events(MapStart, MapProp), emits(SpawnRequest))]
fn start(run: &Run) {
    if run.tick() != 0 {
        return;
    }
    data::check(&[WRECK_SMOKE, air_script::EXHAUST]);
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
    set_single(&Patrols::NONE);
    let yards = [yard(at[0], at[1]), yard(at[1], at[0])];
    set_single(&Match {
        winner: NO_WINNER,
        yards: (0..ALLIES)
            .filter(|&a| yards[a as usize].is_some())
            .map(|a| 1 << a)
            .sum(),
        ended_at: 0,
        base_x: at.map(|b| b.0),
        base_y: at.map(|b| b.1),
        yard_x: yards.map(|y| y.map_or(0.0, |y| y.0)),
        yard_y: yards.map(|y| y.map_or(0.0, |y| y.1)),
    });
    let solids = Solids::new(run);
    for ally in 0..ALLIES {
        let (bx, by) = at[ally as usize];
        let faction = &FACTIONS[ally as usize];
        spawn(faction.factory, ally, bx, by);
        let class = |i: u64| faction.classes[i as usize % faction.classes.len()];
        let fits = |class: usize, dx: f32, dy: f32| {
            let (class, x, y) = (&MOVERS[class], bx + dx, by + dy);
            let cell = |v: f32| ae_sdk::math::floor(v / CELL_SIZE) as i32;
            class.fits(cell(x), cell(y)) && solids.clear(x, y, class)
        };
        for (i, (dx, dy)) in places((0..count[ally as usize]).map(class), place, fits)
            .into_iter()
            .enumerate()
        {
            spawn(faction.roster[i % faction.roster.len()], ally, bx + dx, by + dy);
        }
        // Its aircraft, in lines abreast over the base and behind it.
        let (ex, ey) = at[(ally as usize + 1) % ALLIES as usize];
        let (dx, dy) = (ex - bx, ey - by);
        let d = ae_sdk::math::sqrt(dx * dx + dy * dy).max(1.0);
        let (ax, ay) = (dx / d, dy / d);
        for (def, (n, apart)) in faction
            .aircraft
            .into_iter()
            .zip(start_aircraft(run.param2()).into_iter().zip([60.0, 30.0, 45.0]))
        {
            for i in 0..n {
                let (row, k) = ((i / 12) as f32, (i % 12) as f32);
                let across = apart * (k - 0.5 * (n.min(12) - 1) as f32);
                let back = apart * row;
                spawn(def, ally, bx - ax * back - ay * across, by - ay * back + ax * across);
            }
        }
        let Some((yx, yy)) = yards[ally as usize] else {
            continue;
        };
        spawn(faction.shipyard, ally, yx, yy);
        let fits = |class: usize, dx: f32, dy: f32| {
            let cell = |v: f32| ae_sdk::math::floor(v / CELL_SIZE) as i32;
            // All of them start in the water, those that walk too.
            let (x, y) = (cell(yx + dx), cell(yy + dy));
            MOVERS[class].fits(x, y) && start_water(x, y) > 0
        };
        // Hulls are longer than their bodies are wide: every fourth place.
        let spread = |i: u64| place(i * 4 + 6);
        for (def, (dx, dy)) in faction
            .navy
            .iter()
            .zip(places(faction.navy_classes.into_iter(), spread, fits))
        {
            spawn(def, ally, yx + dx, yy + dy);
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

/// The place of a factory's scout among its defs (`builds_11`), and in one of
/// how many rounds it is built: they are hardly shot at, and would pile up.
const SCOUT: usize = 10;
const SCOUT_ROUNDS: u32 = 3;

/// Each factory's production. A unit is made inside it, halfway to its edge
/// on the side of its allyteam's rally point, and walks out: the factory's
/// `Obstacle` lets out what is made in it and nothing in.
#[system(
    serial,
    read(Team, Position, Body),
    write(Factory),
    single(Match),
    emits(SpawnRequest),
    without(Dying)
)]
fn produce(run: &Run) {
    let (teams, positions, bodies, factories) = (
        run.read::<Team>(),
        run.read::<Position>(),
        run.read::<Body>(),
        run.write::<Factory>(),
    );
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
            let defs = [
                f.builds,
                f.builds_2,
                f.builds_3,
                f.builds_4,
                f.builds_5,
                f.builds_6,
                f.builds_7,
                f.builds_8,
                f.builds_9,
                f.builds_10,
                f.builds_11,
            ];
            let n = defs.len();
            // The next def it has, in turn.
            let due = |k: usize| defs[k] != 0 && (k != SCOUT || f.rounds.is_multiple_of(SCOUT_ROUNDS));
            let Some(k) = (0..n).map(|k| (f.next as usize + k) % n).find(|&k| due(k)) else {
                continue;
            };
            f.rounds += (k == SCOUT || k < f.next as usize) as u32;
            f.next = ((k + 1) % n) as u32;
            let (p, b) = (positions[i], bodies[i]);
            let rally = run
                .single::<Match>()
                .and_then(|m| rally_from(m, teams[i].ally, (p.x, p.y)));
            let (dx, dy) = rally.map_or((1.0, 0.0), |(x, y)| {
                let (dx, dy) = (x - p.x, y - p.y);
                let d = ae_sdk::math::sqrt(dx * dx + dy * dy);
                if d > 1e-3 { (dx / d, dy / d) } else { (1.0, 0.0) }
            });
            emit(&SpawnRequest {
                def: defs[k],
                ally: teams[i].ally,
                reserved: 0,
                x: p.x + dx * 0.5 * b.radius,
                y: p.y + dy * 0.5 * b.radius,
            });
        } else {
            f.progress += 1;
        }
    }
}

/// Where a new unit of allyteam `ally` made at `at` goes: [`rally_point`], or,
/// made in the water, [`YARD_RALLY`] metres on toward the enemy's base.
fn rally_from(m: &Match, ally: u32, at: (f32, f32)) -> Option<(f32, f32)> {
    if flight::water_at(at.0, at.1).1.is_none() {
        return rally_point(m, ally);
    }
    let foe = ((ally + 1) % ALLIES) as usize;
    let (dx, dy) = (m.base_x.get(foe)? - at.0, m.base_y.get(foe)? - at.1);
    let d = ae_sdk::math::sqrt(dx * dx + dy * dy).max(1.0);
    Some((at.0 + dx / d * YARD_RALLY, at.1 + dy / d * YARD_RALLY))
}

/// How far from its shipyard a new unit gathers, metres.
pub const YARD_RALLY: f32 = 110.0;

/// Where allyteam `ally`'s new units gather: [`RALLY`] metres from its
/// base toward the enemy's.
fn rally_point(m: &Match, ally: u32) -> Option<(f32, f32)> {
    let at = |a: u32| Some((*m.base_x.get(a as usize)?, *m.base_y.get(a as usize)?));
    let ((bx, by), (ex, ey)) = (at(ally)?, at((ally + 1) % ALLIES)?);
    let (dx, dy) = (ex - bx, ey - by);
    let d = ae_sdk::math::sqrt(dx * dx + dy * dy).max(1.0);
    Some((bx + dx / d * RALLY, by + dy / d * RALLY))
}

/// Each unit's [`Loadout`] mounted into its [`Arms`] once its row exists
/// (in the tick it is spawned): its weapons in slots from 0, with their
/// definitions' spreads.
#[system(read(Loadout), write(Arms))]
fn mount(run: &Run) {
    let (loadouts, arms) = (run.read::<Loadout>(), run.write::<Arms>());
    for i in run.rows() {
        if arms[i].count != 0 || loadouts[i].weapons() == [0; ae_sdk::weapons::SLOTS] {
            continue;
        }
        arms[i] = Arms::mounted(&loadouts[i], |w| data::weapon(w).spreads);
    }
}

/// Each armed unit's [`Engage`], from its hooks
/// ([`UnitHooks::engage`](ae_sdk::weapons::UnitHooks::engage)), for
/// `orders`. An aircraft's stays empty: its pilot decides.
#[system(read(Arms), write(Engage), get(NavAgent), without(Dying, Aloft))]
fn engage(run: &Run) {
    let (arms, engages, ids) = (run.read::<Arms>(), run.write::<Engage>(), run.entities());
    let hooks = hooks();
    for i in run.rows() {
        let ctx = Ctx {
            run,
            row: i,
            entity: ids[i],
        };
        engages[i] = hooks.engage(ctx, &arms[i]);
    }
}

#[system(
    read(Team, Position, Body, Health, Ground),
    get(NavAgent, Dive, Aloft, Layers, Orientation),
    emits(Presence),
    without(Dying)
)]
fn scan(run: &Run) {
    let (teams, positions, bodies, healths, grounds, ids) = (
        run.read::<Team>(),
        run.read::<Position>(),
        run.read::<Body>(),
        run.read::<Health>(),
        run.read::<Ground>(),
        run.entities(),
    );
    let mut found = Vec::with_capacity(run.len());
    for i in run.rows() {
        found.push(Presence {
            entity: ids[i],
            ally: teams[i].ally,
            radius: bodies[i].radius,
            x: positions[i].x,
            y: positions[i].y,
            up: grounds[i].y,
            hp: healths[i].hp,
            domain: match air::flies(run, ids[i]) {
                true => domain::AIR,
                false => {
                    let dive = run.get_of::<Dive>(ids[i]);
                    match dive.is_some_and(|d| d.depth > 0.0) {
                        true => domain::UNDERWATER,
                        false => flight::domain_of(
                            positions[i].x,
                            positions[i].y,
                            dive.is_some() || floats(run, ids[i]),
                            || grounds[i].y + reaches_up(run, ids[i], bodies[i].radius),
                        ),
                    }
                }
            },
            reserved: 0,
        });
    }
    emit_all(&found);
}

/// [`Seen`]: this tick's `Presence`s sorted once (a system without rows
/// runs once a tick), each with what is in flight at it ([`Incoming`]).
#[system(reads_events(Presence, Incoming), emits(Seen))]
fn sort_seen(run: &Run) {
    let seen = run.events::<Presence>();
    let due = seen::Sums::new(run.events::<Incoming>().iter().map(|d| (d.target.0, d.damage, d.sure)));
    let keys: Vec<u64> = seen.iter().map(|p| Near::key(p.ally, p.x, p.y)).collect();
    let mut sorted: Vec<Seen> = seen::order(&keys)
        .into_iter()
        .map(|k| {
            let p = &seen[k as usize];
            let ((due, sure), hp) = (due.of(p.entity.0), p.hp.max(1) as f32);
            Seen {
                key: keys[k as usize],
                entity: p.entity,
                ally: p.ally,
                radius: p.radius,
                x: p.x,
                y: p.y,
                seq: k,
                due: due / hp,
                up: p.up,
                domain: p.domain,
                sure: sure / hp,
                next_row: 0,
            }
        })
        .collect();
    near::order(&mut sorted);
    emit_all(&sorted);
}

/// What a unit aims with, by the bones its model has ([`names`]).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Rig {
    /// A walker: its chest, then its head or its gun arm.
    Walker,
    /// A gun platform: a `Turret` on its `Hull` turns about up, the `Barrel`
    /// on it lifts, the shots leave from the `Muzzle` at its end. More of them
    /// (`Turret2`, `Barrel2`, `Muzzle2`, ..) turn as the first does.
    Turret,
    /// Its whole body ([`Helm`]): its shots leave from a `Muzzle`, or from
    /// the side its target is on (`Port`, `Starboard`). Only its height and
    /// its place are its `Core`'s.
    Hull,
}

/// A turret after the first: the bones that turn and lift, and its muzzle.
type Turret = [u16; 3];

/// The model's clips and bones the game uses: a mech's (Quaternius'
/// mech rig: `Body`, `Torso`, `Chest`, `Neck`, `Head`, arms),
/// a monster's (the rig of Quaternius' Ultimate Monsters: `Body`,
/// `Abdomen`, `Torso`, `Neck`, `Head`, arms with fingers), or a ship's or
/// crawler's ([`Rig`]; `tools/blender/naval.py` makes them): its turret,
/// barrel and muzzle in the places of the chest, neck and head.
#[derive(Clone, Copy)]
pub struct Names {
    pub rig: Rig,
    turrets: [Option<Turret>; 2],
    /// `Port` and `Starboard`.
    sides: Option<[u16; 2]>,
    /// Where the weapons after the first leave from, if not where that does.
    rack: Option<u16>,
    idle: u16,
    run: u16,
    /// Played over the gait when the unit fires.
    shoot: u16,
    /// Played once when it dies.
    death: u16,
    head: u16,
    neck: u16,
    /// The chest: the aim's origin and the target's aim point.
    chest: u16,
    spine: u16,
    /// The gun arm, aimed in place of the neck and head (none: the head
    /// aims and fires).
    arm: Option<Arm>,
    /// `Run` clip seconds a metre, times the radius.
    pub run_per_metre: f32,
}

/// A gun arm: the upper arm turns so that `pointing` lies along the aim,
/// the lower arm is held as it is at rest, and the palm is the muzzle. A
/// mech's is its right arm (straight out to the right at rest, a T-pose;
/// the palm `PalmR.R`); a monster's its left, the hand that holds its
/// weapon (`Middle1.L`; at rest, an A-pose, the arm hangs out and down
/// with the elbow a little bent, and `pointing` runs from the shoulder to
/// the hand, so the hand lies on the aim).
#[derive(Clone, Copy)]
struct Arm {
    upper: u16,
    lower: u16,
    palm: u16,
    /// Along the arm at rest, in the unit's frame.
    pointing: Axis,
}

/// From bone `from` to bone `to` at rest, in the unit's (the model's)
/// frame, normalised (`None`: no such bones, or one at the other).
fn rest_dir(model: u64, from: u16, to: u16) -> Option<Axis> {
    let at = |bone: u16| {
        let mut chain = [(0u16, anim::math::IDENTITY); anim::MAX_CHAIN];
        let n = anim::rest_chain(model, bone, &mut chain);
        // Root first: the rest global of `bone`.
        let g = chain[..n]
            .iter()
            .rev()
            .fold(anim::math::IDENTITY, |g, (_, local)| anim::math::mul(&g, local));
        (n > 0).then(|| anim::math::point(&g, [0.0; 3]))
    };
    let d = anim::math::sub(at(to)?, at(from)?);
    (anim::math::len(d) > 0.0).then(|| Axis::model(anim::math::norm(d)))
}

fn names(model: u64) -> Option<Names> {
    let clip = |name| anim::clip(model, name);
    let bone = |name| anim::bone(model, name);
    let platform = match (bone("Turret"), bone("Core")) {
        (Some(turret), _) => Some((Rig::Turret, turret, bone("Hull")?, bone("Barrel")?)),
        (None, Some(core)) => Some((Rig::Hull, core, core, core)),
        _ => None,
    };
    if let Some((rig, chest, spine, neck)) = platform {
        return Some(Names {
            rig,
            turrets: [["Turret2", "Barrel2", "Muzzle2"], ["Turret3", "Barrel3", "Muzzle3"]].map(|names| {
                let [turret, barrel, muzzle] = names.map(bone);
                Some([turret?, barrel?, muzzle?])
            }),
            sides: bone("Port").zip(bone("Starboard")).map(|(p, s)| [p, s]),
            rack: bone("Rack"),
            idle: clip("Idle")?,
            run: clip("Run")?,
            shoot: clip("Shoot")?,
            death: clip("Death")?,
            head: bone("Muzzle")?,
            neck,
            chest,
            spine,
            arm: None,
            run_per_metre: RUN_PER_METRE,
        });
    }
    // A mech's chest is `Chest` over `Torso`; a monster's `Torso` over
    // `Abdomen`.
    let (chest, spine) = match bone("Chest") {
        Some(chest) => (chest, bone("Torso")?),
        None => (bone("Torso")?, bone("Abdomen")?),
    };
    let arm = match (bone("UpperArm.R"), bone("LowerArm.R"), bone("PalmR.R")) {
        (Some(upper), Some(lower), Some(palm)) => Some(Arm {
            upper,
            lower,
            palm,
            pointing: Axis::RIGHT,
        }),
        _ => match (bone("UpperArm.L"), bone("LowerArm.L"), bone("Middle1.L")) {
            (Some(upper), Some(lower), Some(hand)) => Some(Arm {
                upper,
                lower,
                palm: hand,
                pointing: rest_dir(model, upper, hand)?,
            }),
            _ => None,
        },
    };
    Some(Names {
        rig: Rig::Walker,
        turrets: [None; 2],
        sides: None,
        rack: None,
        idle: clip("Idle")?,
        run: clip("Run")?,
        shoot: clip("Shoot")?,
        death: clip("Death")?,
        head: bone("Head")?,
        neck: bone("Neck")?,
        chest,
        spine,
        arm,
        run_per_metre: MECH_GAITS
            .iter()
            .chain(&MONSTER_GAITS)
            .find(|(name, _)| anim::model_id(name) == model)
            .map_or(RUN_PER_METRE, |&(_, g)| g),
    })
}

impl Names {
    /// The bone that points along the aim, and where it points at rest:
    /// the upper arm (along the arm) or the head (forward).
    fn muzzle(&self) -> (u16, Axis) {
        match self.arm {
            Some(a) => (a.upper, a.pointing),
            None => (self.head, Axis::FORWARD),
        }
    }

    /// Where a shot from `bone` leaves toward, as it is at rest.
    fn pointing(&self, bone: u16) -> Axis {
        match self.sides {
            Some([port, _]) if bone == port => Axis::model([0.0, 0.0, -1.0]),
            Some([_, starboard]) if bone == starboard => Axis::RIGHT,
            _ => self.muzzle().1,
        }
    }
}

/// [`names`] of the rows' models, looked up once per model in a run.
struct NameCache(Vec<(u64, Option<Names>)>);

impl NameCache {
    fn new() -> Self {
        NameCache(Vec::new())
    }

    fn of(&mut self, model: u64) -> Option<Names> {
        if let Some(&(_, n)) = self.0.iter().find(|(m, _)| *m == model) {
            return n;
        }
        let n = names(model);
        self.0.push((model, n));
        n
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

/// `o` with its tilt taken off: the shortest arc from where `o` carries up
/// back to up, applied after `o`, keeping only the turn about up (so the
/// result is exactly a turn about up). An orientation that is already a
/// turn about up is returned as it is.
fn untilted(o: Orientation) -> Orientation {
    use ae_sdk::anim::math::{qmul, qnorm};
    if o.rot[0] == 0.0 && o.rot[2] == 0.0 {
        return o;
    }
    let m = o.to_world([0.0, 1.0, 0.0]);
    // The arc from m to up: axis m × up, half-way by 1 + m·up.
    let back = qnorm([-m[2], 0.0, m[0], 1.0 + m[1]]);
    let h = qmul(back, o.rot);
    Orientation {
        rot: qnorm([0.0, h[1], 0.0, h[3]]),
    }
}

/// `heading` (a turn about up) stood on `ground` by `upright`: tilted by
/// the shortest arc from up to `normalize(lerp(up, n, 1 - upright))` of
/// the ground's normal `n`, applied after the heading. Upright 1 or level
/// ground leaves it as it is.
fn stood(heading: Orientation, ground: &Ground, upright: f32) -> Orientation {
    use ae_sdk::anim::math::{qmul, qnorm};
    let t = 1.0 - upright.clamp(0.0, 1.0);
    if t == 0.0 || (ground.nx == 0.0 && ground.nz == 0.0) {
        return heading;
    }
    let ny = ae_sdk::math::sqrt((1.0 - ground.nx * ground.nx - ground.nz * ground.nz).max(0.0));
    let (x, y, z) = (ground.nx * t, 1.0 + (ny - 1.0) * t, ground.nz * t);
    let len = ae_sdk::math::sqrt(x * x + y * y + z * z);
    let (x, y, z) = (x / len, y / len, z / len);
    // The arc from up to (x, y, z): axis up × n, half-way by 1 + up·n.
    let tilt = qnorm([z, 0.0, -x, 1.0 + y]);
    Orientation {
        rot: qnorm(qmul(tilt, heading.rot)),
    }
}

/// `o` turned about up toward ground direction `(dx, dy)`, by at most
/// `step` radians, and how far it turned.
fn turn_toward(o: Orientation, dx: f32, dy: f32, step: f32) -> (Orientation, f32) {
    if dx == 0.0 && dy == 0.0 {
        return (o, 0.0);
    }
    let f = o.to_world([1.0, 0.0, 0.0]);
    let heading = ae_sdk::math::atan2(f[2], f[0]);
    let d = wrap(ae_sdk::math::atan2(dy, dx) - heading);
    if d.abs() < 1e-4 {
        return (o, 0.0);
    }
    let turn = d.clamp(-step, step);
    let h = heading + turn;
    (
        Orientation::along(ae_sdk::math::cos(h), ae_sdk::math::sin(h)),
        turn.abs(),
    )
}

/// The gait's layer and clip: the top of layers 0 and 1 that plays (0:
/// none).
fn gait(l: &Layers) -> (usize, u16) {
    match l.playing(1) {
        0 => (0, l.playing(0)),
        c => (1, c),
    }
}

/// The gait crossfaded to `clip` over `ms` on two layers: over the clip
/// on layer 0, `clip` fades in on layer 1; under one on layer 1, `clip`
/// starts on layer 0 and layer 1 fades out. (A clip played over another on
/// one layer would fade in from the rest pose.) Its command, to adjust.
fn crossfade(anim: &Animator, l: &Layers, clip: u16, ms: u32) -> anim::Cmd {
    match gait(l) {
        (_, 0) => anim.play(0, clip),
        (0, _) => anim.play(1, clip).blend_in(ms),
        _ => {
            anim.stop(1, ms);
            anim.play(0, clip)
        }
    }
}

/// Facing and gait: a moving unit turns toward its velocity, a standing
/// one toward its target, and every unit stands on the ground under it by
/// its [`Upright`] (its turn about up taken from its orientation, turned,
/// then tilted again: [`untilted`], [`stood`]); it runs while it moves, at
/// a pace that follows its ground speed, and idles while it stands. A body turning faster than
/// [`RESOLVE_TURN`] carries the aim chain off its solve, so then a unit
/// that has a target is asked to aim again: it answers (and fires) once
/// its gun points there again. One that backs off ([`state::BACK`]) faces its
/// target and runs backwards. A hull turns as its [`Helm`] says.
#[system(
    read(Position, Body, Arms, Layers, Ground, Upright, Queue),
    write(Orientation, Weapons, Callins),
    get(Helm),
    emits(AnimCmd),
    without(Dying)
)]
fn face(run: &Run) {
    let (positions, bodies, arms, layers, grounds, upright, orientations, weapons, posts, ids) = (
        run.read::<Position>(),
        run.read::<Body>(),
        run.read::<Arms>(),
        run.read::<Layers>(),
        run.read::<Ground>(),
        run.read::<Upright>(),
        run.write::<Orientation>(),
        run.write::<Weapons>(),
        run.write::<Callins>(),
        run.entities(),
    );
    let queues = run.read::<Queue>();
    let mut cache = NameCache::new();
    for i in run.rows() {
        let (p, b, o) = (positions[i], bodies[i], &mut orientations[i]);
        // Slot 0's target.
        let (aiming, at) = (arms[i].target_kind[0] != target::NONE, arms[i].point(0));
        // A def's `Orientation` is all zeros: upright, facing +x.
        if o.rot == [0.0; 4] {
            *o = Orientation::IDENTITY;
        }
        let speed2 = b.vx * b.vx + b.vy * b.vy;
        let mut turned = 0.0;
        let mut heading = untilted(*o);
        let to = (at[0] - p.x, at[2] - p.y);
        let backs = aiming && queues[i].state == state::BACK && b.vx * to.0 + b.vy * to.1 < 0.0;
        let (rate, faces) = run
            .get_of::<Helm>(ids[i])
            .map_or((TURN_RATE, helm::BOW), |h| (h.turn_rate, h.faces));
        if speed2 > STAND_BELOW * STAND_BELOW && !backs {
            (heading, turned) = turn_toward(heading, b.vx, b.vy, rate * DT);
        } else if aiming && faces != helm::NONE {
            let to = match faces {
                helm::SIDE => {
                    let f = heading.to_world([1.0, 0.0, 0.0]);
                    let nearer = if f[0] * -to.1 + f[2] * to.0 >= 0.0 { 1.0 } else { -1.0 };
                    (-to.1 * nearer, to.0 * nearer)
                }
                _ => to,
            };
            (heading, turned) = turn_toward(heading, to.0, to.1, rate * DT);
        }
        *o = stood(heading, &grounds[i], upright[i].u);
        let l = &layers[i];
        let Some(n) = cache.of(l.model) else { continue };
        let anim = Animator::new(ids[i], run.tick());
        let (layer, clip) = gait(l);
        let running = clip == n.run;
        let pace = ae_sdk::math::sqrt(speed2) * n.run_per_metre / b.radius * if backs { -1.0 } else { 1.0 };
        if !running && speed2 > RUN_FROM * RUN_FROM {
            crossfade(&anim, l, n.run, 200).speed(pace);
        } else if (running && speed2 < STAND_BELOW * STAND_BELOW) || clip == 0 {
            let _ = crossfade(&anim, l, n.idle, 300);
        } else if running && (l.layer[layer].speed - pace).abs() > PACE_SLACK * pace.abs() {
            anim.layer(layer).speed(pace);
        }
        if turned > RESOLVE_TURN && aiming {
            let w = &mut weapons[i];
            w.ask(0, w.dir(0));
            posts[i].post(callin::AIM);
        }
    }
}

/// A target candidate: who and where.
#[derive(Clone, Copy)]
struct Pick {
    entity: Entity,
    radius: f32,
    x: f32,
    y: f32,
    /// [`Seen::due`] (0 where no one asks).
    due: f32,
}

/// Slot `s` has lost its target: [`LOST`], unless another has one (the arm
/// stays up for it: `acquire` asks the script to aim at that one's).
fn lose(a: &Arms, s: usize, posts: &mut Callins) {
    let others = (0..a.count as usize).any(|o| o != s && a.target_kind[o] != target::NONE);
    if !others {
        posts.post(LOST);
    }
}

/// Whether the script holds the bones the shots leave from: it has answered
/// an aim since it last gave them to the clips ([`unit_script`]). Before, the sim
/// takes a gun arm to be as at rest, straight out, not where it is drawn.
fn raised(w: &Weapons) -> bool {
    w.aimed[0] != 0
}

/// Each armed unit's slots' targets, by its [`Stance`]. A slot whose weapon
/// picks `projectile` takes an enemy shot that can be shot down first, under
/// every stance but hold: the one it has or the nearest, of those in range,
/// in the open and that its own shots can meet, unless what is in flight at
/// it will do ([`Near::shots`]); a block of its unit waits meanwhile
/// ([`Arms::hold_block`]). Of the units its weapon's `targets` let it pick:
/// the one its unit is told to attack ([`commands::told`]) while it is
/// in range, under every stance and however much is in flight at it, unless
/// that is certain to kill it ([`Seen::sure`]), when the stance may name a
/// better one for the while; given up on, it is looked at every
/// [`SEARCH_EVERY`] and taken again once it steps into the open. Else, or
/// for a slot that cannot shoot at it, by the stance: at will the nearest
/// enemy in the slot's weapon range, those that will likely die of the shots
/// in flight at them last ([`DOOMED`]); on return fire only its last attacker
/// ([`Attacked`]) while it is in range and not dying; held, none; never one
/// the slot gave up on ([`Arms::gave_up_on`]). A slot blocked for twice its
/// unit's `Engage::patience` without `fire` giving up on its target (it was
/// not aimed since) gives up here; a target's death ends its block. At will,
/// a wary slot ([`Arms::wary`]) keeps its target while that is in range and
/// every [`SEARCH_EVERY`] looks at the enemies nearer than it (all, when it
/// has none or has been blocked for [`SETTLE`]; [`Near::look`]) for the
/// nearest its line of fire to is clear ([`clear_lines`]); it gives up on a
/// blocked one it leaves. With none it has no target. One it gave up on it
/// takes again before its time once it steps into the open
/// ([`Arms::sighted`]: such ones are looked at too), or, with no target, when
/// that one hits the unit ([`Arms::provoked`], once); on return fire too,
/// where meanwhile it keeps the target it has. On a new
/// target, and every [`AIM_EVERY`] ticks (staggered by entity), the slot is
/// asked to point from its aim-from bone at the target's chest (its
/// `b_Spine02_03` if it has a model, else half its radius up) and `AIM` is
/// posted; the last target lost posts [`LOST`]. The script aims slot 0: while
/// that has no target, it is asked to point where the first other slot that has
/// one is (that fires once the gun is up, [`raised`]).
/// The ground its unit is told to shoot at ([`commands::told_ground`]) comes
/// before any unit, for the slots it is in range of that can.
/// A slot whose weapon's shots cannot start where its muzzle is, nor at the
/// height it aims from ([`data::WeaponDef::fires_from`]), has no target of any
/// kind, and is [`muted`](Arms::muted) for as long.
/// The slot's target point ([`aim_point`]) is on the target's own axis at
/// its chest's height, so inside its volume however it leans, or above the
/// water where its chest is under it (taken again on those ticks and on any
/// the slot may fire in, so a shot's point is the target's as it fires). A game system
/// may overwrite the targets after it.
#[system(
    read(Team, Position, Body, Layers, Orientation, Ground, Stance, Attacked, Engage, Queue),
    write(Arms, Weapons, Callins),
    get(Position, Body, Layers, Orientation, Ground, Dying, BoneId, BoneAnim, Aloft),
    reads_events(Seen, Flying),
    without(Dying, Aloft)
)]
fn acquire(run: &Run) {
    let (teams, positions, bodies, layers, orientations, grounds, stances, attacked, arms, weapons, posts, ids) = (
        run.read::<Team>(),
        run.read::<Position>(),
        run.read::<Body>(),
        run.read::<Layers>(),
        run.read::<Orientation>(),
        run.read::<Ground>(),
        run.read::<Stance>(),
        run.read::<Attacked>(),
        run.write::<Arms>(),
        run.write::<Weapons>(),
        run.write::<Callins>(),
        run.entities(),
    );
    let (engages, queues) = (run.read::<Engage>(), run.read::<Queue>());
    let (near, flying) = (Near::new(run.events::<Seen>()), run.events::<Flying>());
    let tick = run.tick();
    let mut cache = NameCache::new();
    let (mut all, mut seen) = (Vec::new(), Vec::new());
    let (mut rays, mut hits): (Vec<Ray>, Vec<RayHit>) = (Vec::new(), Vec::new());
    for i in run.rows() {
        let (me, at, b, a) = (teams[i].ally, positions[i], bodies[i], &mut arms[i]);
        // What stands on dry land has its guns in the air.
        let dry = flight::dry(at.x, at.y);
        // The slots asked to aim, at a new target or in their turn.
        let mut asked = [false; ae_sdk::weapons::SLOTS];
        // The ground it is told to shoot at, and what may.
        let ground = commands::told_ground(&queues[i]).map(|(x, y)| (x, y, commands::ground_domain(x, y)));
        // (`s` is the slot in every array of `a`, not only in `asked`.)
        #[allow(clippy::needless_range_loop)]
        for s in 0..(a.count as usize).min(ae_sdk::weapons::SLOTS) {
            let w = data::weapon(a.weapon[s]);
            let r = data::reach_of(w, a.range[s]);
            // Above its own axis (it may turn to fire) at the height it aims
            // from: the muzzle lies on that line once it is aimed, not while
            // the arm is at rest.
            let aim_from = weapons[i].aim_from[s];
            let eye = || {
                let (l, o) = (&layers[i], &orientations[i]);
                let from = bone_world(ids[i], l.model, aim_from, tick, &at, &b, o, &grounds[i]);
                [at.x, from.pos[1], at.y]
            };
            // A gun that hangs in the water is out of it once it is raised to that
            // height: no pose helps only where both are in the wrong one. (`fire` goes by
            // the muzzle as it is then.)
            let fires = match dry {
                true => w.starts_in(data::Medium::Air),
                false => {
                    let (l, o, bone) = (&layers[i], &orientations[i], weapons[i].fire_from[s]);
                    let m = muzzle(&mut cache, ids[i], l.model, bone, tick, &at, &b, o, &grounds[i]);
                    w.fires_from(m.world) || w.fires_from(eye())
                }
            };
            if !fires {
                if a.target_kind[s] != target::NONE {
                    a.clear(s);
                    lose(a, s, &mut posts[i]);
                }
                a.block(s, blocked::MEDIUM, tick);
                continue;
            }
            if a.muted(s) && a.target_kind[s] == target::NONE {
                a.unblock(s);
            }
            // What blocked the line to one that is dead ends with it.
            if a.blocked[s] != blocked::NONE
                && a.target_kind[s] == target::OBJECT
                && !a.at_shot(s)
                && (run.get_of::<Position>(a.target[s]).is_none() || run.get_of::<Dying>(a.target[s]).is_some())
            {
                a.unblock(s);
            }
            let patience = data::ticks(engages[i].patience);
            if a.blocked_for(s, tick)
                .is_some_and(|t| t >= 2 * patience.max(data::ticks(SETTLE)))
                && a.target_kind[s] != target::POINT
            {
                a.give_up(s, tick + data::ticks(GIVE_UP_FOR));
                lose(a, s, &mut posts[i]);
            }
            // A shot to shoot down comes first: the nearest in the open, and
            // that its own can meet if they fly.
            if w.targets & domain::PROJECTILE != 0 && stances[i].fire != Stance::HOLD {
                let held = match a.at_shot(s) {
                    true => a.target[s],
                    false => Entity(0),
                };
                let mid = [at.x, grounds[i].y + b.radius, at.y];
                near.shots(me, mid, r, held, &mut all, &mut seen);
                let mut open = None;
                if !seen.is_empty() {
                    let from = eye();
                    if let Some(f) = &w.flight {
                        seen.retain(|p| {
                            let Some(m) = flying.iter().find(|m| m.shot == p.entity) else {
                                return false;
                            };
                            let high = takes_high(f, if p.entity == held { a.arc[s] } else { arc::LOW });
                            departure(f, sub3(m.pos, from), m.vel.map(|v| v * f.lead), high)
                                .is_some_and(|(d, _)| dot3(d, d) <= r * r)
                        });
                    }
                    // What stops its shots hides one: always the ground.
                    let stops = match w.flight.is_some() {
                        true => collide::WATER | w.avoid,
                        false => collide::WATER,
                    };
                    let mut clear = |seen: &[Seen]| {
                        rays.clear();
                        rays.extend(seen.iter().map(|p| Ray {
                            from,
                            to: [p.x, p.up, p.y],
                            skip: ids[i],
                            flags: collide::GROUND | (w.collide & w.line() & stops),
                            ally: me,
                        }));
                        hits.clear();
                        hits.resize(rays.len(), RayHit::default());
                        if !rays.is_empty() {
                            ae_sdk::spatial::rays(&rays, &mut hits);
                        }
                        hits.iter().position(|h| h.kind == HIT_NONE)
                    };
                    // Mostly the first is in the open: the others are looked at
                    // only when it is not.
                    let (first, others) = seen.split_at(seen.len().min(1));
                    open = clear(first).or_else(|| Some(1 + clear(others)?)).map(|k| seen[k]);
                }
                if let Some(p) = open {
                    let new = held != p.entity;
                    if new {
                        a.arc[s] = arc::LOW;
                    }
                    let to = [p.x, p.up, p.y];
                    // Its block is of the units it shoots at, and waits.
                    a.set_shot(s, p.entity, to);
                    a.hold_block(s);
                    // It is fast: a slot that turns on its own follows it
                    // every tick.
                    if s > 0 || new || (ids[i].0 + tick).is_multiple_of(AIM_EVERY) {
                        let from = bone_world(
                            ids[i],
                            layers[i].model,
                            aim_from,
                            tick,
                            &at,
                            &b,
                            &orientations[i],
                            &grounds[i],
                        );
                        weapons[i].ask(s, sub3(to, from.pos));
                        asked[s] = new || (ids[i].0 + tick).is_multiple_of(AIM_EVERY);
                        match s {
                            0 => posts[i].post(callin::AIM),
                            _ => weapons[i].set_aimed(s, weapons[i].asked[s]),
                        }
                    }
                    continue;
                }
            }
            if let Some((x, y, there)) = ground
                && w.targets & there != 0
                && (x - at.x) * (x - at.x) + (y - at.y) * (y - at.y) <= r * r
            {
                let was = a.point(s);
                let new = a.target_kind[s] != target::POINT || (was[0], was[2]) != (x, y);
                if !new && !(ids[i].0 + tick).is_multiple_of(AIM_EVERY) {
                    continue;
                }
                // Where the ground was when it began, or is if that is higher:
                // its shots dig, and the near lip of what they dug would stop
                // a flat one meant for the bottom.
                let up = ground_height(ids[i], w, x, y);
                let up = match new {
                    true => up.unwrap_or(0.0),
                    false => up.map_or(was[1], |up| up.max(was[1])),
                };
                let to = [x, up, y];
                a.set_point(s, to);
                if new {
                    a.arc[s] = arc::LOW;
                    // What blocked its line to another says nothing of this.
                    a.unblock(s);
                }
                let (l, o) = (&layers[i], &orientations[i]);
                let from = bone_world(ids[i], l.model, aim_from, tick, &at, &b, o, &grounds[i]);
                point_at(
                    w,
                    a.arc[s],
                    s,
                    sub3(to, from.pos),
                    [0.0; 3],
                    &mut weapons[i],
                    &mut posts[i],
                );
                asked[s] = true;
                continue;
            }
            let fits = |domain: u32| w.targets & domain != 0;
            let apart2 = |p: &Pick| (p.x - at.x) * (p.x - at.x) + (p.y - at.y) * (p.y - at.y);
            // A unit as a candidate, while it lives and is in range.
            let pick = |entity: Entity| {
                let (p, b) = (run.get_of::<Position>(entity)?, run.get_of::<Body>(entity)?);
                let p = Pick {
                    entity,
                    radius: b.radius,
                    x: p.x,
                    y: p.y,
                    due: 0.0,
                };
                let there = match air::flies(run, entity) {
                    true => fits(domain::AIR),
                    // On dry land there is nothing to look up.
                    false if flight::dry(p.x, p.y) => fits(domain::GROUND),
                    false => near.find(me, entity, p.x, p.y).is_some_and(|p| fits(p.domain)),
                };
                (run.get_of::<Dying>(entity).is_none() && apart2(&p) <= r * r && there).then_some(p)
            };
            let due = |p: &Pick| near.find(me, p.entity, p.x, p.y).map_or(0.0, |p| p.due);
            let every = data::ticks(SEARCH_EVERY);
            let turn = ids[i].0 + tick;
            // Its attacker, if that hit it last tick (or, by the systems'
            // order, this one) and is one the slot gave up on.
            let Attacked { by, at: hit_at } = attacked[i];
            let hit_by = (by != Entity(0) && hit_at + 1 >= tick && a.gave_up_on(s, by, tick)).then_some(by);
            let held = (a.target_kind[s] == target::OBJECT)
                .then_some(a.target[s])
                .and_then(pick);
            // It gave up this tick or the last: a look at once, so that one
            // hidden then is seen hidden before it can step out.
            let gave_up = a.target_kind[s] == target::NONE
                && a.wary(s, tick)
                && a.wary_until[s] + 1 >= tick + data::ticks(GIVE_UP_FOR);
            let looks = gave_up || turn.is_multiple_of(every);
            let q = &queues[i];
            let told = commands::told(q)
                .and_then(pick)
                .and_then(|p| Some((p, near.find(me, p.entity, p.x, p.y)?.sure)))
                .filter(|(p, _)| {
                    !a.gave_up_on(s, p.entity, tick)
                        || looks && {
                            let clear = clear_lines(run, &mut cache, w, ids[i], me, eye, &[*p], tick);
                            a.sighted(s, p.entity, clear[0], tick)
                        }
                });
            let by_stance = |a: &mut Arms, cache: &mut NameCache| match stances[i].fire {
                Stance::HOLD => None,
                Stance::RETURN if by == Entity(0) => None,
                Stance::RETURN if !a.gave_up_on(s, by, tick) => pick(by),
                // An attacker it gave up on does not take it off another.
                Stance::RETURN => {
                    let attacker = pick(by);
                    let seen = attacker.filter(|p| {
                        looks && {
                            let clear = clear_lines(run, cache, w, ids[i], me, eye, &[*p], tick);
                            a.sighted(s, by, clear[0], tick)
                        }
                    });
                    seen.or(held)
                        .or_else(|| attacker.filter(|_| hit_by.is_some() && a.provoked(s, by, tick)))
                }
                _ if a.wary(s, tick) => {
                    let lost = a.target_kind[s] != target::NONE && held.is_none();
                    let mut best = held;
                    if lost || looks {
                        let stuck = a.blocked_for(s, tick).is_some_and(|t| t >= data::ticks(SETTLE));
                        // One that will die of what is in flight at it is
                        // left for any other it can shoot.
                        let doomed = held.is_some_and(|p| due(&p) >= DOOMED_HELD);
                        let within = match &held {
                            Some(p) if !stuck && !doomed => ae_sdk::math::sqrt(apart2(p)),
                            _ => r,
                        };
                        let keeps = held.is_some() && !stuck;
                        let held = held.map(|p| p.entity);
                        let mut picks: Vec<Pick> = near
                            .look(me, at.x, at.y, within, turn / every, |p| {
                                held == Some(p.entity) || a.gave_up_on(s, p.entity, tick) || !fits(p.domain)
                            })
                            .into_iter()
                            .map(|p| Pick {
                                entity: p.entity,
                                radius: p.radius,
                                x: p.x,
                                y: p.y,
                                due: p.due,
                            })
                            .collect();
                        // Those it gave up on, at any distance: whether they
                        // hide is worth knowing before they are the nearest.
                        let given_up = a.given_up_by(s, tick).filter(|&e| held != Some(e));
                        picks.extend(given_up.filter_map(pick).map(|p| Pick { due: due(&p), ..p }));
                        picks.sort_by(|p, q| apart2(p).total_cmp(&apart2(q)));
                        let clear = clear_lines(run, cache, w, ids[i], me, eye, &picks, tick);
                        let (mut found, mut dying) = (None, None);
                        for (p, clear) in picks.iter().zip(clear) {
                            let takes = a.sighted(s, p.entity, clear, tick);
                            if takes && apart2(p) <= within * within {
                                let first = if p.due < DOOMED { &mut found } else { &mut dying };
                                *first = first.or(Some(*p));
                            }
                        }
                        // Not from one target to another that is as good as
                        // dead.
                        let found = found.or(dying.filter(|_| !keeps));
                        // The one it leaves is not the next look's answer
                        // again, and its block not the next one's.
                        if found.is_some() && stuck {
                            a.give_up(s, tick + data::ticks(GIVE_UP_FOR));
                        }
                        best = found.or(best);
                    }
                    best.or_else(|| hit_by.and_then(pick).filter(|p| a.provoked(s, p.entity, tick)))
                }
                // The nearest enemy in range that what is in flight will not
                // kill, else the nearest; ties keep the first seen.
                _ => {
                    let held = held.map(|p| p.entity);
                    let gave_up = |p: &Seen| a.gave_up_on(s, p.entity, tick) || !fits(p.domain);
                    let doomed = |p: &Seen| {
                        let most = if held == Some(p.entity) { DOOMED_HELD } else { DOOMED };
                        p.due >= most
                    };
                    near.nearest_spared(me, at.x, at.y, r, gave_up, doomed).map(|p| Pick {
                        entity: p.entity,
                        radius: p.radius,
                        x: p.x,
                        y: p.y,
                        due: p.due,
                    })
                }
            };
            let best = match told {
                Some((p, sure)) if sure < 1.0 => Some(p),
                // As good as dead: another, if the stance has one.
                _ => by_stance(a, &mut cache).or(told.map(|t| t.0)),
            };
            let Some(p) = best else {
                if a.target_kind[s] != target::NONE {
                    a.clear(s);
                    lose(a, s, &mut posts[i]);
                }
                continue;
            };
            let new = a.target_kind[s] != target::OBJECT || a.target[s] != p.entity;
            let ask = new || (ids[i].0 + tick).is_multiple_of(AIM_EVERY);
            // The chest, on a new target, a tick the slot is asked and one it
            // may fire in (its cooldown over in this tick's `fire`, which
            // fires at its point); between those the height seen last.
            // A beam that is on follows it every tick.
            if !ask && a.cooldown[s] > 1 && !a.beam_was_on(s, tick) {
                let y = a.point(s)[1];
                a.set_object(s, p.entity, [p.x, y, p.y]);
                continue;
            }
            let from = || {
                let (l, o) = (&layers[i], &orientations[i]);
                bone_world(ids[i], l.model, aim_from, tick, &at, &b, o, &grounds[i]).pos
            };
            let chest = aim_point(run, &mut cache, &p, tick, w, || from()[1]);
            a.set_object(s, p.entity, chest);
            if new {
                a.arc[s] = arc::LOW;
            }
            if !ask {
                continue;
            }
            let walks = w.flight.map_or([0.0; 3], |f| drift(run, p.entity, f.lead));
            let d = sub3(chest, from());
            point_at(w, a.arc[s], s, d, walks, &mut weapons[i], &mut posts[i]);
            asked[s] = true;
        }
        // With nothing for slot 0, the gun points at another's target.
        if a.count > 1 && a.target_kind[0] == target::NONE {
            let lead = (1..(a.count as usize).min(ae_sdk::weapons::SLOTS)).find(|&s| a.target_kind[s] != target::NONE);
            if let Some(s) = lead.filter(|&s| asked[s]) {
                let w = &mut weapons[i];
                w.ask(0, w.dir(s));
                posts[i].post(callin::AIM);
            }
        }
    }
}

/// Ask slot `s` to point its weapon `w` at a target `d` from where it aims
/// from that moves with `drift`, by the arc `chosen`.
fn point_at(
    w: &data::WeaponDef,
    chosen: u32,
    s: usize,
    d: [f32; 3],
    drift: [f32; 3],
    weapons: &mut Weapons,
    posts: &mut Callins,
) {
    // A flying shot leaves where it will meet the target from.
    let launch = (w.flight.as_ref()).and_then(|f| departure(f, d, drift, takes_high(f, chosen)));
    weapons.ask(s, launch.map_or(d, |(_, l)| l.vel));
    if s == 0 {
        posts.post(callin::AIM);
    } else {
        // The other slots turn on their own, like turrets (until weapons
        // have arcs): aimed when asked, with no callin to wake the script.
        weapons.set_aimed(s, weapons.asked[s]);
    }
}

/// The height a shot of `w` from `who` meets the ground at `(x, y)` at, as it
/// is now: the water's surface, for a weapon the water stops. `None` off the
/// map.
fn ground_height(who: Entity, w: &data::WeaponDef, x: f32, y: f32) -> Option<f32> {
    let down = Ray {
        from: [x, SKY, y],
        to: [x, -SKY, y],
        skip: who,
        flags: collide::GROUND | if w.surface_stops() { collide::WATER } else { 0 },
        ally: 0,
    };
    let mut hit = [RayHit::default()];
    ae_sdk::spatial::rays(&[down], &mut hit);
    (hit[0].kind != HIT_NONE).then_some(hit[0].point[1])
}

/// Whether the line of fire of weapon `w` to each of `picks` is clear, for a
/// shooter `who` of allyteam `ally` at `eye` (above where it stands, at the
/// height it aims from; asked only with a pick): what would block its shot
/// ([`blocks`]) is not in the way. Told from the rays' kinds alone: they pass
/// every unit the weapon does not avoid.
#[allow(clippy::too_many_arguments)]
fn clear_lines(
    run: &Run,
    cache: &mut NameCache,
    w: &data::WeaponDef,
    who: Entity,
    ally: u32,
    eye: impl Fn() -> [f32; 3],
    picks: &[Pick],
    tick: u64,
) -> Vec<bool> {
    // A weapon without a line of fire is never blocked.
    if w.target_only || picks.is_empty() {
        return vec![true; picks.len()];
    }
    let eye = eye();
    let lines: Vec<Ray> = picks
        .iter()
        .map(|p| Ray {
            from: eye,
            to: aim_point(run, cache, p, tick, w, || eye[1]),
            skip: who,
            flags: w.collide & w.line() & (!collide::UNITS | w.avoid | collide::NEUTRAL),
            ally,
        })
        .collect();
    let clear = |high: bool| {
        let mut paths = Paths::default();
        for line in &lines {
            paths.add(line, w.flight.as_ref(), high);
        }
        paths.cast();
        (0..lines.len())
            .map(|k| {
                paths
                    .first(k)
                    .is_some_and(|(ray, h, last)| h.kind != HIT_UNIT && stops(ray, h, last).is_none())
            })
            .collect::<Vec<bool>>()
    };
    match &w.flight {
        Some(f) if f.arc == data::Arc::Auto => {
            let high = clear(true);
            clear(false).into_iter().zip(high).map(|(a, b)| a || b).collect()
        }
        Some(f) => clear(f.arc == data::Arc::High),
        None => clear(false),
    }
}

/// Whether a shot of `f` takes the high arc, with its slot's choice `chosen`
/// (an `ae_sdk::weapons::arc`).
fn takes_high(f: &data::Flight, chosen: u32) -> bool {
    match f.arc {
        _ if f.climbs => true,
        data::Arc::Low => false,
        data::Arc::High => true,
        data::Arc::Auto => chosen == arc::HIGH,
    }
}

/// How a shot of `f` leaves for a point `d` from its muzzle that moves with
/// `drift`, and where it is aimed at (from the muzzle): where it will meet it
/// ([`shots::lead`]); as far towards it as the weapon throws; or, for one that
/// climbs first, half way up over it.
fn departure(f: &data::Flight, d: [f32; 3], drift: [f32; 3], high: bool) -> Option<([f32; 3], Launch)> {
    let flat = ae_sdk::math::sqrt(d[0] * d[0] + d[2] * d[2]);
    if f.climbs && flat > 0.1 {
        let (along, up) = (f.speed * DIAGONAL / flat, f.speed * DIAGONAL);
        let launch = Launch {
            vel: [d[0] * along, up, d[2] * along],
            time: ae_sdk::math::sqrt(dot3(d, d)) / f.speed,
        };
        return Some((d, launch));
    }
    if f.throw > 0.0 && flat > f.throw {
        let to = thrown(f, d);
        return shots::solve(to, f.speed, f.gravity, high).map(|l| (to, l));
    }
    shots::lead(d, drift, f.speed, f.gravity, high)
}

/// Where a shot of `f` at a point `d` from its muzzle is aimed at: as far
/// towards it as the weapon throws, or at it.
fn thrown(f: &data::Flight, d: [f32; 3]) -> [f32; 3] {
    let flat = ae_sdk::math::sqrt(d[0] * d[0] + d[2] * d[2]);
    match f.throw > 0.0 && flat > f.throw {
        true => [d[0] * (f.throw / flat), d[1], d[2] * (f.throw / flat)],
        false => d,
    }
}

/// How a target moves, for a shot that aims ahead by `lead` of it: metres a
/// second, along the slope it stands on.
fn drift(run: &Run, e: Entity, lead: f32) -> [f32; 3] {
    if let Some(a) = run.get_of::<Aloft>(e) {
        return a.vel.map(|v| v * lead);
    }
    let Some(b) = run.get_of::<Body>(e) else {
        return [0.0; 3];
    };
    let up = run.get_of::<Ground>(e).map_or(0.0, |g| {
        let ny2 = 1.0 - g.nx * g.nx - g.nz * g.nz;
        // Upright enough to stand on; a fresh row's normal may be anything.
        match ny2 > 0.04 {
            true => -(g.nx * b.vx + g.nz * b.vy) / ae_sdk::math::sqrt(ny2),
            false => 0.0,
        }
    });
    [b.vx * lead, up * lead, b.vy * lead]
}

/// The paths shots would take, each as the straight pieces that stand for it
/// (one, or an arc's [`shots::chords`]), cast in one `rays` call.
#[derive(Default)]
struct Paths {
    rays: Vec<Ray>,
    hits: Vec<RayHit>,
    /// Where each path's pieces are in `rays`; `None`: out of reach.
    of: Vec<Option<(usize, usize)>>,
}

impl Paths {
    /// The path along `line` (its ends; its `skip`, `flags` and `ally` for
    /// every piece) of a shot that flies as `flight` says, or straight.
    fn add(&mut self, line: &Ray, flight: Option<&data::Flight>, high: bool) {
        let Some(f) = flight.filter(|f| f.gravity > 0.0) else {
            self.of.push(Some((self.rays.len(), 1)));
            self.rays.push(*line);
            return;
        };
        let mut line = *line;
        let mut to = sub3(line.to, line.from);
        if f.throw > 0.0 {
            to = thrown(f, to);
            line.to = [line.from[0] + to[0], line.from[1] + to[1], line.from[2] + to[2]];
        }
        let launch = shots::solve(to, f.speed, f.gravity, high);
        self.add_arc(&line, launch.as_ref(), f.gravity, high);
    }

    /// [`Paths::add`] for a launch already solved (`None`: out of reach).
    fn add_arc(&mut self, line: &Ray, launch: Option<&Launch>, gravity: f32, high: bool) {
        let Some(l) = launch else {
            self.of.push(None);
            return;
        };
        let at = self.rays.len();
        let mut from = line.from;
        for &k in shots::chords(gravity, high) {
            let to = match k < 1.0 {
                true => shots::at(line.from, l.vel, gravity, k * l.time),
                false => line.to,
            };
            self.rays.push(Ray { from, to, ..*line });
            from = to;
        }
        self.of.push(Some((at, self.rays.len() - at)));
    }

    fn cast(&mut self) {
        self.hits = vec![RayHit::default(); self.rays.len()];
        if !self.rays.is_empty() {
            ae_sdk::spatial::rays(&self.rays, &mut self.hits);
        }
    }

    /// What path `k` meets first: the piece, the hit, and whether that is the
    /// last piece (which meets nothing, if none does). `None`: there is no
    /// such path, it is out of reach.
    fn first(&self, k: usize) -> Option<(&Ray, &RayHit, bool)> {
        let (at, n) = self.of[k]?;
        let j = (at..at + n)
            .find(|&j| self.hits[j].kind != HIT_NONE)
            .unwrap_or(at + n - 1);
        Some((&self.rays[j], &self.hits[j], j == at + n - 1))
    }

    /// Why a shot along path `k` would not get there ([`blocks`]).
    /// For a shot at the ground (`spot`) what stops it within [`SPOT_SLACK`]
    /// of the path's end does not.
    fn blocked(&self, run: &Run, k: usize, avoid: u32, spot: bool) -> Option<u32> {
        let there = |h: &RayHit| {
            let end = self.of[k].map(|(at, n)| self.rays[at + n - 1].to);
            end.is_some_and(|end| {
                let d = sub3(h.point, end);
                dot3(d, d) <= SPOT_SLACK * SPOT_SLACK
            })
        };
        match self.first(k) {
            Some((_, h, _)) if spot && matches!(h.kind, HIT_GROUND | HIT_WATER | HIT_COVER) && there(h) => None,
            Some((ray, h, last)) => blocks(run, ray, h, last, avoid),
            None => Some(blocked::REACH),
        }
    }
}

/// Where a shot at `p` aims: on the axis the target stands along (up, as its
/// `Orientation` tilts it) at its chest's height, so inside its volume; half
/// its radius up without a model. A weapon `w` whose shots the surface stops
/// is aimed, from above the water (`above`: the shooter's height, asked only for
/// a target in water), at a target whose chest is under the surface but that
/// [stands out](flight::stands_out) of it, half
/// way up what is out. A shot that swims all the way is aimed at what is in
/// the water: no higher than just under the surface. The water is the map's as
/// it starts ([`site`]). At an aircraft, its middle.
fn aim_point(
    run: &Run,
    cache: &mut NameCache,
    p: &Pick,
    tick: u64,
    w: &data::WeaponDef,
    above: impl Fn() -> f32,
) -> [f32; 3] {
    let ground = run.get_of::<Ground>(p.entity).unwrap_or_default();
    let base = [p.x, ground.y, p.y];
    if air::flies(run, p.entity) {
        return base;
    }
    let (mut up, mut height) = ([0.0, 1.0, 0.0], p.radius * 0.5);
    if let (Some(l), Some(tp), Some(tb), Some(to)) = (
        run.get_of::<Layers>(p.entity),
        run.get_of::<Position>(p.entity),
        run.get_of::<Body>(p.entity),
        run.get_of::<Orientation>(p.entity),
    ) && let Some(n) = cache.of(l.model)
    {
        let chest = bone_world(p.entity, l.model, n.chest, tick, &tp, &tb, &to, &ground).pos;
        up = to.to_world(up);
        height = dot3(sub3(chest, base), up);
    }
    let cell = |v: f32| ae_sdk::math::floor(v / CELL_SIZE) as i32;
    let (cx, cy) = (cell(p.x), cell(p.y));
    if start_water(cx, cy) > 0 {
        let surface = start_ground(cx, cy) as f32 / 10.0;
        if w.surface_stops() && base[1] + up[1] * height < surface + flight::WADE {
            let top = base[1] + reaches_up(run, p.entity, p.radius);
            if flight::stands_out(top, surface) && above() > surface {
                height = ((surface + top) * 0.5 - base[1]) / up[1];
            }
        }
        if w.swims() && up[1] > 0.0 {
            height = height.min((surface - data::OFF_SURFACE - base[1]) / up[1]);
        }
    }
    [
        base[0] + up[0] * height,
        base[1] + up[1] * height,
        base[2] + up[2] * height,
    ]
}

/// How far above its ground a unit's volume reaches, metres, as it stands
/// ([`fit_volumes`]; twice its radius without a model). The calling system
/// declares `get(Layers, Orientation)`.
fn reaches_up(run: &Run, e: Entity, radius: f32) -> f32 {
    let (Some(l), Some(o)) = (run.get_of::<Layers>(e), run.get_of::<Orientation>(e)) else {
        return 2.0 * radius;
    };
    let top = match anim::model_info(l.model).filter(|m| m.footprint > 0.0) {
        Some(m) => m.stance_max[1] * radius / m.footprint,
        None => 2.0 * radius,
    };
    top * o.to_world([0.0, 1.0, 0.0])[1]
}

/// Every unit's script and, once it is killed, its death.
#[system(
    read(Position, Body, Orientation, Layers, Death, Arms, Health),
    write(Script, Callins, Weapons, FxSlots),
    get(BoneId, BoneAnim, Remains, Upright, Ground, Obstacle, Blow, Aloft, Airframe, Team),
    emits(AnimCmd, Explosion)
)]
fn scripts(run: &Run) {
    script::resume_with_death(run, unit_script::unit, deaths::death, CAP_MS);
}

/// Each armed unit's slots: a slot off cooldown, with a target and its aim
/// answered by the script, that its hooks let fire
/// ([`UnitHooks::can_fire`](ae_sdk::weapons::UnitHooks::can_fire)) fires
/// its weapon's [`Explosion`] (the weapon's damage, blast, collide mask and
/// `handled`; `direct` the target entity, `point` the slot's target point),
/// which the `prepare` hook may change first. Then, unless the weapon hits
/// its target alone (`target_only`: the explosion on the target), the shot
/// is physical (`ae_sdk::spatial::rays`, this tick's units and ground):
/// * **The muzzle**: the fire-from bone in the world (on the shooter's
///   `Ground`), [`FLASH_OFFSET`] ahead along where it points (the muzzle
///   effect's place).
///   Where the weapon's shots cannot start there
///   ([`data::WeaponDef::fires_from`]), the slot does not fire, whatever its
///   weapon.
/// * **The line of fire**: a ray from the muzzle to the explosion's point
///   that collides with what the explosion does, so only what its shots
///   would hit is in the way ([`blocks`]): an ally the weapon avoids
///   (`avoid`), the ground or the water more than [`LOF_SLACK`] before the
///   point. An ally its shots pass, or ground they pass, never is.
/// * **A blocked slot** does not fire: it stays off cooldown and tries
///   again next tick ([`Arms::block`]). Once slot 0 has been blocked for
///   [`SETTLE`], a unit that may move for it (attack-moving, or with no
///   orders, at will and on a `leash`; never holding its position) is found
///   a place to shoot from ([`find_spots`]), which `orders` sends it to. A
///   slot blocked for its unit's `Engage::patience` (twice that on its way
///   to a place) gives up on its target for [`GIVE_UP_FOR`]
///   ([`Arms::give_up`]): `acquire` takes the next one it can shoot, and
///   slot 0 posts [`LOST`]. One the water blocks gives up after [`SETTLE`],
///   unless it is on its way: no place helps. Only a clear line, losing the
///   target, its death and giving up end a block, so a slot is never held longer by targets or
///   reasons that change (one not aimed meanwhile gives up in `acquire`).
/// * **The shot**: a ray from the muzzle toward the point, turned by an
///   angle drawn uniformly over the ellipse of the slot's spread
///   half-angles (`spread_h`, `spread_v`, plus `spread_moving` on both
///   while the shooter moves faster than [`STAND_BELOW`]) from
///   `shot_hash(shooter, tick, slot, 0)`, as long as the slot's reach
///   ([`data::reach`]), at least [`SHOT_REACH`] times the distance to the
///   point, colliding with what the explosion does. A unit hit is the
///   explosion's `direct`, at the hit point; the ground or the water,
///   `direct` 0 at the hit point taken [`SURFACE_BACKOFF`] back along the
///   shot; nothing, no explosion (the shot is lost; its muzzle effect still
///   shows).
/// * **A beam** (`Arms::beam`): its row, which [`beams`](mod@beams) lets burn for
///   the weapon's `duration`; the reload runs from its end. Fired again in
///   the tick it would go off it stays on, without waiting for the gun to be
///   aimed, but with a clear line. What the `prepare` hook makes of its
///   explosion holds from when it comes on (not its point: it follows the
///   slot's); the slot's damage and range factors, while it is on. With the unit on hold fire and no target
///   it goes off at once.
///
/// The explosion is emitted with its [`medium`] (what a shot along a ray
/// hit; else by its height, [`site`]); the `fire` effect shows at the
/// muzzle, slot 0 posts `FIRED`, and the slot waits its reload, records the
/// shot (`Arms::shots`, `Arms::outcome`) and tells its hooks
/// ([`UnitHooks::fire`](ae_sdk::weapons::UnitHooks::fire)).
///
/// A call collects its rows' firing slots (the `prepare` hook runs then),
/// asks the lines of fire in one `rays` call, the shots of those that fire
/// in a second, and emits in the order it collected (row, then slot); the
/// units that look for a place take two more. Each ray stands alone, so the
/// result does not depend on how rows fall in calls.
#[system(
    read(Team, Position, Body, Layers, Orientation, Weapons, Queue, Stance, Engage),
    write(Arms, Callins, Seek),
    get(Position, Ground, Body, Team, NavAgent, BoneId, BoneAnim, ShotMotion, Aloft),
    emits(Explosion),
    without(Dying)
)]
fn fire(run: &Run) {
    let (teams, positions, bodies, layers, orientations, aimed, arms, posts, ids) = (
        run.read::<Team>(),
        run.read::<Position>(),
        run.read::<Body>(),
        run.read::<Layers>(),
        run.read::<Orientation>(),
        run.read::<Weapons>(),
        run.write::<Arms>(),
        run.write::<Callins>(),
        run.entities(),
    );
    let (queues, stances, engages, seeks) = (
        run.read::<Queue>(),
        run.read::<Stance>(),
        run.read::<Engage>(),
        run.write::<Seek>(),
    );
    let tick = run.tick();
    let hooks = hooks();
    let mut cache = NameCache::new();
    // The call's firing slots, in row and slot order.
    let mut shots: Vec<Firing> = Vec::new();
    for i in run.rows() {
        let a = &mut arms[i];
        for s in 0..(a.count as usize).min(ae_sdk::weapons::SLOTS) {
            if a.cooldown[s] > 0 {
                a.cooldown[s] -= 1;
            }
            let kind = a.target_kind[s];
            // Told to hold its fire, a beam goes off at once.
            if kind == target::NONE && stances[i].fire == Stance::HOLD && a.beam_was_on(s, tick) {
                a.beam_off(s);
                // Its reload runs from now.
                let reload = data::scaled(data::weapon(a.weapon[s]).reload, a.reload[s]);
                a.cooldown[s] = a.cooldown[s].min(reload);
            }
            if a.cooldown[s] > 0 {
                continue;
            }
            // A beam that is on turns on its own: it need not go off while
            // the gun catches up.
            if kind == target::NONE || !(aimed[i].is_aimed(s) || a.beam_was_on(s, tick)) {
                continue;
            }
            // The others turn on their own, but leave from the same gun.
            if s > 0 && !raised(&aimed[i]) && !a.beam_was_on(s, tick) {
                continue;
            }
            // The shot it is to shoot down ended this tick (`impacts`).
            if a.at_shot(s) && run.get_of::<ShotMotion>(a.target[s]).is_none() {
                continue;
            }
            // An arc is several rays: a blocked one is looked at again now and
            // then, not every tick. Counted from its last look: a fixed tick
            // could be one it is never aimed in, as it turns on every ask.
            if !a.at_shot(s)
                && data::weapon(a.weapon[s]).flight.is_some()
                && a.blocked[s] != blocked::NONE
                && tick < a.looked_at[s] + data::ticks(SEARCH_EVERY)
            {
                continue;
            }
            let ctx = Ctx {
                run,
                row: i,
                entity: ids[i],
            };
            if !hooks.can_fire(ctx, a, s) {
                continue;
            }
            let id = a.weapon[s];
            let w = data::weapon(id);
            let muzzle = muzzle(
                &mut cache,
                ids[i],
                layers[i].model,
                aimed[i].fire_from[s],
                tick,
                &positions[i],
                &bodies[i],
                &orientations[i],
                &run.get_of::<Ground>(ids[i]).unwrap_or_default(),
            );
            // (`acquire` takes its target, or gives up on it in time.)
            if !w.fires_from(muzzle.world) {
                a.block(s, blocked::MEDIUM, tick);
                continue;
            }
            let mut x = Explosion {
                owner: ids[i],
                direct: if kind == target::OBJECT { a.target[s] } else { Entity(0) },
                weapon: id,
                point: a.point(s),
                radius: w.explosion.radius,
                edge: w.explosion.edge,
                impulse: w.explosion.impulse,
                damage: data::scaled(w.damage, a.damage[s]),
                ally: teams[i].ally,
                slot: s as u32,
                handled: w.explosion.handled as u32,
                flags: w.collide,
                medium: medium::GROUND,
                hit: HIT_NONE,
                beam: 0,
            };
            hooks.prepare(ctx, a, s, &mut x);
            // A shot it is to shoot down: met by one that flies to it, else
            // (along rays) always hit.
            let at_shot = w.targets & domain::PROJECTILE != 0
                && x.direct != Entity(0)
                && run.get_of::<ShotMotion>(x.direct).is_some();
            if at_shot {
                x.flags |= collide::PROJECTILE;
                // Where it is: it has moved since `acquire`.
                x.point = run.get_of::<ShotMotion>(x.direct).map_or(x.point, |m| m.pos);
            }
            let flight = w.flight.as_ref().or(w.intercept.as_ref().filter(|_| at_shot));
            let physical = !w.target_only && !(at_shot && flight.is_none());
            // A point at the muzzle has no line: hit as `target_only`.
            let line = sub3(x.point, muzzle.world);
            let physical = physical && dot3(line, line) > 1e-6;
            shots.push(Firing {
                row: i,
                slot: s,
                target: x.direct,
                x,
                reload: data::scaled(w.reload, a.reload[s]) + w.beam.map_or(0, |b| b.duration as u32),
                beam: w.beam.as_ref(),
                effect: w.fire,
                trace: w.trace,
                muzzle,
                physical,
                at_shot,
                spot: kind == target::POINT,
                seen: x.point,
                end: x.point,
                avoid: w.avoid,
                weapon: w,
                flight: flight.filter(|_| physical),
                high: flight.is_some_and(|f| takes_high(f, a.arc[s])),
                launch: None,
                life: 0.0,
                range: data::reach(a, s),
                blocked: false,
                held: false,
                outcome: outcome::TARGET,
            });
        }
    }
    if shots.is_empty() {
        return;
    }
    // The lines of fire, in one call.
    let rays_of = |f: &Firing, to: [f32; 3], flags: u32| Ray {
        from: f.muzzle.world,
        to,
        skip: f.x.owner,
        flags: flags & collide::ALL,
        ally: f.x.ally,
    };
    aim_ahead(run, &mut shots, |f| f.high);
    let mut lines = Paths::default();
    for f in shots.iter().filter(|f| f.physical) {
        lines.add_shot(f, &rays_of(f, f.x.point, f.x.flags & f.weapon.line()), f.high);
    }
    lines.cast();
    let mut whys: Vec<Option<u32>> = shots
        .iter()
        .filter(|f| f.physical)
        .enumerate()
        .map(|(k, f)| lines.blocked(run, k, f.avoid, f.spot))
        .collect();
    // Those that may go over what is in the way: a third call, rarely.
    let over = |f: &Firing, why: Option<u32>| {
        !f.high && matches!(why, Some(blocked::GROUND)) && f.flight.is_some_and(|f| f.arc == data::Arc::Auto)
    };
    let mut lobs: Vec<(usize, Firing)> = shots
        .iter()
        .filter(|f| f.physical)
        .enumerate()
        .filter(|&(k, f)| over(f, whys[k]))
        .map(|(k, f)| {
            (
                k,
                Firing {
                    high: true,
                    ..f.clone()
                },
            )
        })
        .collect();
    if !lobs.is_empty() {
        let mut high: Vec<Firing> = lobs.iter().map(|l| l.1.clone()).collect();
        aim_ahead(run, &mut high, |_| true);
        let mut paths = Paths::default();
        for (l, f) in lobs.iter_mut().zip(high) {
            paths.add_shot(&f, &rays_of(&f, f.x.point, f.x.flags & f.weapon.line()), true);
            l.1 = f;
        }
        paths.cast();
        for (n, (k, f)) in lobs.into_iter().enumerate() {
            if paths.blocked(run, n, f.avoid, f.spot).is_none() {
                // Once the gun points that way (`acquire` asks for it).
                let a = &mut arms[f.row];
                a.arc[f.slot] = arc::HIGH;
                if !f.at_shot {
                    a.unblock(f.slot);
                }
                whys[k] = None;
            }
        }
    }
    // The units whose slot 0 looks for a place to shoot from.
    let mut seekers: Vec<Seeker> = Vec::new();
    for (f, why) in shots.iter_mut().filter(|f| f.physical).zip(whys) {
        let (i, s) = (f.row, f.slot);
        let Some(why) = why else {
            // A steep shot waits for the gun to be raised.
            if let (Some(l), Some(flight)) = (&f.launch, f.flight)
                && takes_high(flight, arms[i].arc[s])
            {
                f.held = !f.high || aimed[i].dir(s)[1] < l.vel[1] / flight.speed - RAISED;
            }
            continue;
        };
        f.blocked = true;
        // `acquire` looks for another shot by itself.
        if f.at_shot {
            continue;
        }
        let (a, g, k, q) = (&mut arms[i], &engages[i], &seeks[i], &queues[i]);
        a.block(s, why, tick);
        a.looked_at[s] = tick;
        let waited = a.blocked_for(s, tick).unwrap_or(0);
        let settle = data::ticks(SETTLE);
        let going = s == 0 && matches!(k.state, seek::FOUND | seek::GOING);
        let patience = match why {
            _ if going => 2 * data::ticks(g.patience),
            blocked::WATER => settle,
            // It went for a place and is still blocked: time to look on from
            // there.
            _ if s == 0 && k.tried != 0 => 2 * data::ticks(g.patience),
            _ => data::ticks(g.patience),
        };
        // The ground it is told to shoot at is `orders`' to give up on.
        if waited >= patience && f.spot {
            continue;
        }
        if waited >= patience {
            a.give_up(s, tick + data::ticks(GIVE_UP_FOR));
            lose(a, s, &mut posts[i]);
            continue;
        }
        // Attacking, or with no orders: at will, on its leash.
        let attacking = q.len > 0
            && g.mode != Engage::NONE
            && match entry::kind(q.kind[0]) {
                command::FIGHT | command::PATROL => q.state != state::BACK,
                command::GROUND => f.spot,
                _ if q.state == state::BACK => false,
                // Not for what it shoots at on its way.
                _ => commands::told(q) == Some(a.target[0]),
            };
        let idle = q.len == 0 && stances[i].fire == Stance::AT_WILL && g.leash > 0.0;
        let looks = !going && (k.searched == 0 || tick >= k.searched + data::ticks(SEARCH_EVERY));
        if s == 0
            && why != blocked::WATER
            // (Places are looked for on the ground or the surface.)
            && !dives(run, ids[i])
            && waited >= settle
            && (attacking || idle)
            && stances[i].flags & Stance::HOLD_POSITION == 0
            && looks
        {
            let at = [positions[i].x, positions[i].y];
            let (dx, dy) = (at[0] - k.from_x, at[1] - k.from_y);
            seekers.push(Seeker {
                row: i,
                at,
                home: match k.state {
                    seek::NONE => at,
                    _ => [k.home_x, k.home_y],
                },
                leash: if attacking { f32::INFINITY } else { g.leash },
                rise: f.muzzle.rise,
                range: f.range,
                avoid: f.avoid,
                spot: f.spot,
                afloat: floats(run, ids[i]),
                // From elsewhere every place is new.
                tried: match dx * dx + dy * dy <= CELL_SIZE * CELL_SIZE {
                    true => k.tried,
                    false => 0,
                },
                weapon: f.weapon,
                flight: f.flight,
                high: f.high,
                // Each place throws from where it is.
                line: match f.flight {
                    Some(flight) if flight.throw > 0.0 => rays_of(f, f.seen, f.x.flags & f.weapon.line()),
                    _ => rays_of(f, f.x.point, f.x.flags & f.weapon.line()),
                },
            });
        }
    }
    if !seekers.is_empty() {
        for (who, spot) in seekers.iter().zip(find_spots(run, &seekers)) {
            let k = &mut seeks[who.row];
            (k.searched, k.tried) = (tick, who.tried);
            (k.from_x, k.from_y) = (who.at[0], who.at[1]);
            if let Some((place, [x, y])) = spot {
                *k = Seek {
                    x,
                    y,
                    home_x: who.home[0],
                    home_y: who.home[1],
                    state: seek::FOUND,
                    tried: k.tried | 1 << place,
                    ..*k
                };
            }
        }
    }
    // The shots of those that fire, in a second call.
    let mut fired: Vec<Ray> = Vec::new();
    for f in shots.iter_mut().filter(|f| f.physical && !f.blocked && !f.held) {
        let a = &arms[f.row];
        let s = f.slot;
        let from = f.muzzle.world;
        let line = sub3(f.x.point, from);
        if f.beam.is_some() {
            f.outcome = outcome::BEAM;
            continue;
        }
        let dist = ae_sdk::math::sqrt(dot3(line, line));
        let length = f.range.max(dist * SHOT_REACH);
        let b = bodies[f.row];
        let moving = if b.vx * b.vx + b.vy * b.vy > STAND_BELOW * STAND_BELOW {
            a.spread_moving[s]
        } else {
            0.0
        };
        let (h, v) = (a.spread_h[s] + moving, a.spread_v[s] + moving);
        if let (Some(flight), Some(l)) = (f.flight, &mut f.launch) {
            let hash = shot_hash(f.x.owner, tick, s as u32, 0);
            if h > 0.0 || v > 0.0 {
                let (dh, dv) = spread(hash, h, v);
                l.vel = turned(l.vel, dh, dv).map(|c| c * flight.speed);
            }
            let mut speed = flight.speed;
            if a.speed_spread[s] > 0.0 {
                // The bits `spread` leaves: from -1 to 1.
                let k = (hash & 0xFFFF) as f32 / 32768.0 - 1.0;
                let k = 1.0 + a.speed_spread[s] * k;
                l.vel = l.vel.map(|c| c * k);
                speed *= k;
            }
            // One that steers keeps the way its aircraft has on.
            if let Some(a) = run.get_of::<Aloft>(f.x.owner)
                && data::weapon(f.x.weapon).phases[0].turn_rate > 0.0
            {
                let k = 1.0 + (dot3(a.vel, l.vel) / (speed * speed)).max(0.0);
                l.vel = l.vel.map(|c| c * k);
                speed *= k;
            }
            // A straight one ends at its range.
            f.life = length / speed;
            f.end = [0, 1, 2].map(|c| from[c] + l.vel[c] * (dist / speed));
            f.outcome = outcome::FLYING;
            continue;
        }
        let to = if h > 0.0 || v > 0.0 {
            let (dh, dv) = spread(shot_hash(f.x.owner, tick, s as u32, 0), h, v);
            let d = turned(line, dh, dv);
            [
                from[0] + d[0] * length,
                from[1] + d[1] * length,
                from[2] + d[2] * length,
            ]
        } else {
            // Unspread: along the line itself, through the point.
            let k = length / dist;
            [from[0] + line[0] * k, from[1] + line[1] * k, from[2] + line[2] * k]
        };
        fired.push(rays_of(f, to, f.x.flags));
    }
    let mut hits = vec![RayHit::default(); fired.len()];
    if !fired.is_empty() {
        ae_sdk::spatial::rays(&fired, &mut hits);
    }
    let mut next = fired.iter().zip(&hits);
    for f in shots
        .iter_mut()
        .filter(|f| f.physical && !f.blocked && !f.held && f.flight.is_none() && f.beam.is_none())
    {
        let (ray, h) = next.next().expect("a shot a firing");
        f.x.hit = h.kind;
        f.outcome = match h.kind {
            HIT_UNIT => {
                f.x.direct = h.entity;
                f.x.point = h.point;
                if h.entity == f.target {
                    outcome::TARGET
                } else {
                    let them = run.get_of::<Team>(h.entity).map(|t| t.ally);
                    match ae_sdk::abi::collide::relation(f.x.owner.0, f.x.ally, h.entity.0, them) {
                        collide::ALLY => outcome::ALLY,
                        collide::NEUTRAL => outcome::NEUTRAL,
                        _ => outcome::ENEMY,
                    }
                }
            }
            HIT_GROUND | HIT_WATER | HIT_COVER => {
                // Just short of the surface, on the side the shot came from.
                let d = sub3(ray.to, ray.from);
                let k = SURFACE_BACKOFF / ae_sdk::math::sqrt(dot3(d, d));
                f.x.direct = h.entity;
                f.x.point = [h.point[0] - d[0] * k, h.point[1] - d[1] * k, h.point[2] - d[2] * k];
                match h.kind {
                    HIT_GROUND => outcome::GROUND,
                    HIT_WATER => outcome::WATER,
                    _ => outcome::NEUTRAL,
                }
            }
            _ => {
                f.x.direct = Entity(0);
                f.end = ray.to;
                outcome::LOST
            }
        };
        if f.outcome != outcome::LOST {
            f.end = f.x.point;
        }
    }
    // Emitted in the order collected.
    for f in &mut shots {
        if f.blocked || f.held {
            continue;
        }
        let (i, s) = (f.row, f.slot);
        let a = &mut arms[i];
        // One that stays on neither flashes nor kicks again.
        let mut starts = true;
        if let Some(beam) = f.beam {
            f.outcome = outcome::BEAM;
            starts = a.beam(s, tick, beam.duration);
            if starts {
                spawn_beam(&f.x, f.muzzle.world, a.damage[s], tick);
            }
        } else if let (Some(flight), Some(l)) = (f.flight, &f.launch) {
            let x = &f.x;
            let w = data::weapon(x.weapon);
            let pos = f.muzzle.world;
            let (from, shape) = flight::range_of(&positions[i], pos, air::flies(run, x.owner), f.at_shot);
            let mut shot = Shot {
                owner: x.owner,
                target: f.target,
                weapon: x.weapon,
                born: tick,
                damage: x.damage,
                ally: x.ally,
                slot: x.slot,
                flags: x.flags,
                radius: x.radius,
                edge: x.edge,
                impulse: x.impulse,
                handled: x.handled,
                health: w.health,
                aim: f.seen,
                from,
                reach: f.range,
                shape: shape as u32,
                ..Shot::default()
            };
            flight::enter(&mut shot, w, 0, tick, pos, l.vel);
            let first = &w.phases[0];
            if w.phases.len() == 1 && first.turn_rate == 0.0 && first.time == 0 {
                shot.ends = match flight.gravity > 0.0 {
                    true => shot.ends.min(tick + data::ticks(2.0 * l.time + 600.0) + 1),
                    false => tick + data::ticks(f.life) + 1,
                };
            }
            let row = Spawn::new().with(&shot).with(&ShotMotion { pos, vel: l.vel });
            // An instant weapon's is seen as its trace alone: no client gets it.
            match w.flight {
                Some(_) => row.with(&ShotLook {
                    launch: w.fire.unwrap_or(u32::MAX),
                }),
                None => row,
            }
            .submit();
        } else if f.outcome != outcome::LOST {
            go_off(run, &mut f.x);
        }
        a.shots[s] = a.shots[s].wrapping_add(1);
        a.cooldown[s] = data::next_shot(data::weapon(a.weapon[s]), a.shots[s], f.reload);
        a.outcome[s] = f.outcome;
        // One at a shot says nothing of the units it shoots at.
        if !f.at_shot {
            a.unblock(s);
            a.answered(s);
            a.stay_wary(s, tick, tick + f.reload as u64 + data::ticks(WARY_AFTER));
        }
        let ctx = Ctx {
            run,
            row: i,
            entity: ids[i],
        };
        hooks.fire(ctx, a, s);
        if !starts {
            continue;
        }
        let m = &f.muzzle;
        if let Some(effect) = f.effect {
            let r = bodies[i].radius;
            let local = fx::local(&positions[i], &orientations[i], m.pos);
            // An aircraft's `Ground` is its own height; its turret, the way
            // it shoots.
            let (mut pos, mut dir) = (m.pos, m.dir);
            if let Some(a) = run.get_of::<Aloft>(ids[i]) {
                pos[1] += a.height - a.ground;
                dir = shots::steer(m.dir, sub3(f.end, m.world), core::f32::consts::PI, 1.0);
            }
            // The slot in the effect's high bits, so slots firing the same
            // effect from one bone differ (slot 0 as before).
            let seed = fx::seed(ids[i], tick, effect as u64 | (s as u64) << 32, m.bone);
            effect::spawn(
                tick,
                effect,
                effect::At {
                    dir,
                    to: f.x.direct,
                    ..effect::At::new(pos, r, seed).on(ids[i], local)
                },
            );
        }
        if let Some(trace) = f.trace {
            let seed = fx::seed(ids[i], tick, trace as u64 | (s as u64) << 32, m.bone);
            // As far as it goes when nothing stops it.
            let way = sub3(f.end, m.world);
            let long = ae_sdk::math::sqrt(dot3(way, way)).max(1e-3);
            let k = (f.range / long - 1.0).max(0.0);
            let on = [way[0] * k, way[1] * k, way[2] * k];
            // One at a shot does not stop there: what it hits is gone, or
            // flies on.
            let (end, on, met) = match f.outcome {
                _ if f.at_shot => ([f.end[0] + on[0], f.end[1] + on[1], f.end[2] + on[2]], [0.0; 3], None),
                outcome::LOST => (f.end, on, None),
                // Nothing a client has a row of.
                _ if f.x.hit == HIT_COVER => (f.end, on, Some(Entity(0))),
                _ => (f.end, on, Some(f.x.direct)),
            };
            effect::line(tick, trace, (ids[i], m.world), end, on, met, seed);
        }
        // The script recoils for slot 0 only.
        if s == 0 {
            posts[i].post(callin::FIRED);
        }
    }
}

/// The row of a beam that comes on in tick `tick`, from `from` at the point of
/// `x`, what it does at a damage factor of `factor` (`beams` takes it from
/// here).
fn spawn_beam(x: &Explosion, from: [f32; 3], factor: f32, tick: u64) {
    let d = sub3(x.point, from);
    let beam = Beam {
        owner: x.owner,
        weapon: x.weapon,
        born: tick,
        slot: x.slot,
        ally: x.ally,
        flags: x.flags,
        damage: x.damage,
        radius: x.radius,
        edge: x.edge,
        impulse: x.impulse,
        handled: x.handled,
        factor,
        dir: shots::steer(d, d, 0.0, 1.0),
        ..Beam::default()
    };
    Spawn::new().with(&beam).with(&BeamLine { from, to: x.point }).submit();
}

/// Whether the `n`th tick of a beam (`Explosion::beam`; 0: no beam, always) is
/// one of those `every` seconds apart.
pub fn beam_shows(n: u32, every: f32) -> bool {
    n == 0 || (n as u64).wrapping_sub(1).is_multiple_of(data::ticks(every).max(1))
}

/// Emit `x`, with the medium it goes off in, from its point and what it met.
fn go_off(run: &Run, x: &mut Explosion) {
    let at = site(run, x);
    // A hit on a unit takes the medium the unit stands in (at its ground), not
    // the height of its chest; one on a shot or an aircraft, where that was.
    let stands = |e: Entity| run.get_of::<Position>(e).is_some() && !air::flies(run, e);
    let on_unit = x.hit != HIT_COVER && stands(x.direct);
    let y = if on_unit { at.ground } else { x.point[1] };
    x.medium = match x.hit {
        // What strikes a hull or a wader over the water splashes nothing.
        _ if on_unit && at.surface.is_some_and(|s| x.point[1] > s) => medium::AIR,
        // The ground and the water a ray met are the map's as they stand, not
        // `site`'s: what it hit says where it went off.
        HIT_WATER => medium::WATER,
        HIT_GROUND | HIT_COVER if at.surface.is_some_and(|s| y < s) => medium::UNDERWATER,
        HIT_GROUND | HIT_COVER => medium::GROUND,
        _ => medium::of(y, at.ground, at.surface, x.radius),
    };
    emit(x);
}

/// Solve the launches of those of `shots` that fly: at where their target
/// will be. How far it will have climbed by then is the ground's to say: one
/// ray down where each is expected, for all in one call.
fn aim_ahead(run: &Run, shots: &mut [Firing], high: impl Fn(&Firing) -> bool) {
    let from = |f: &Firing| f.muzzle.world;
    let mut down: Vec<Ray> = Vec::new();
    let mut of: Vec<usize> = Vec::new();
    for (k, f) in shots.iter_mut().enumerate() {
        let Some(flight) = f.flight else { continue };
        let at = from(f);
        let at_shot = f.x.flags & collide::PROJECTILE != 0;
        let drift = match f.x.direct {
            Entity(0) => [0.0; 3],
            e if at_shot => run
                .get_of::<ShotMotion>(e)
                .map_or([0.0; 3], |m| m.vel.map(|v| v * flight.lead)),
            e => drift(run, e, flight.lead),
        };
        // One it would meet only far off, if ever, is out of its reach.
        let met = departure(flight, sub3(f.seen, at), drift, high(f))
            .filter(|(d, _)| dot3(*d, *d) <= 4.0 * data::MAX_RANGE * data::MAX_RANGE);
        f.launch = met.map(|m| m.1);
        f.x.point = met.map_or(f.seen, |(d, _)| [at[0] + d[0], at[1] + d[1], at[2] + d[2]]);
        if met.is_none() || (drift == [0.0; 3] && flight.throw == 0.0) {
            f.x.point = f.seen;
            continue;
        }
        // (What dives keeps its depth, whatever the bed does.)
        let keeps = |e: Entity| air::flies(run, e) || dives(run, e);
        if at_shot || flight.climbs || flight.throw > 0.0 || keeps(f.x.direct) {
            continue;
        }
        let [x, _, y] = f.x.point;
        of.push(k);
        down.push(Ray {
            from: [x, SKY, y],
            to: [x, -SKY, y],
            skip: f.x.owner,
            flags: match floats(run, f.x.direct) {
                true => collide::GROUND | collide::WATER,
                false => collide::GROUND,
            },
            ally: f.x.ally,
        });
    }
    if down.is_empty() {
        return;
    }
    let mut grounds = vec![RayHit::default(); down.len()];
    ae_sdk::spatial::rays(&down, &mut grounds);
    for (k, g) in of.into_iter().zip(&grounds) {
        let f = &mut shots[k];
        // Off the map there is no ground: the slope it is on will do.
        if let (Some(flight), Some(stands)) = (f.flight, run.get_of::<Ground>(f.x.direct))
            && g.kind != HIT_NONE
        {
            f.x.point[1] = g.point[1] + (f.seen[1] - stands.y);
            f.launch = shots::solve(sub3(f.x.point, from(f)), flight.speed, flight.gravity, high(f));
        }
    }
}

/// Whether `e` moves on the water's surface, not on the bed.
fn floats(run: &Run, e: Entity) -> bool {
    run.get_of::<NavAgent>(e)
        .and_then(|n| MOVERS.get(n.profile as usize))
        .is_some_and(|c| c.on_surface())
}

/// Whether `e` moves under the water's surface ([`depths`]).
fn dives(run: &Run, e: Entity) -> bool {
    run.get_of::<NavAgent>(e)
        .is_some_and(|n| n.profile as usize == SUBMARINE)
}

/// Every row with a [`Dive`] put at its depth under the water's surface (0:
/// on it, a building too), on its way to the one it is to have, and off the
/// bed: what else asks where it is takes its [`Ground`]. After the engine's
/// `ground_units` and `ground_fixed`, which put it on the surface or the bed.
/// The water is the map's as it starts, as everywhere ([`site`]).
#[system(read(Position), write(Dive, Ground))]
fn depths(run: &Run) {
    let (positions, dives, grounds) = (run.read::<Position>(), run.write::<Dive>(), run.write::<Ground>());
    for i in run.rows() {
        step_dive(&mut dives[i], DIVE_RATE * DT);
        let (bed, surface) = flight::water_at(positions[i].x, positions[i].y);
        let Some(surface) = surface else { continue };
        grounds[i] = Ground {
            y: (surface - dives[i].depth).max(bed + DIVE_OFF_BED).min(surface),
            nx: 0.0,
            nz: 0.0,
        };
    }
}

/// How fast a submarine dives and comes up, metres a second.
pub const DIVE_RATE: f32 = 2.0;
/// How far over the bed its middle stays, metres.
const DIVE_OFF_BED: f32 = 3.0;

/// Where a shot leaves unit `e` from: ahead of its fire-from bone `bone` along
/// where its gun points (forward for a head, along the arm as it is at rest
/// for a gun arm), above the unit's ground point for the effect (the client
/// lifts an effect by the terrain under it), in the world for the rays.
#[allow(clippy::too_many_arguments)]
fn muzzle(
    cache: &mut NameCache,
    e: Entity,
    model: u64,
    bone: u16,
    tick: u64,
    p: &Position,
    b: &Body,
    o: &Orientation,
    ground: &Ground,
) -> Muzzle {
    let pointing = cache.of(model).map_or(Axis::FORWARD, |n| n.pointing(bone));
    let at = bone_world(e, model, bone, tick, p, b, o, &Ground::default());
    let o = at.point(pointing.v.map(|v| v * FLASH_OFFSET * b.radius));
    let pos = [at.pos[0] + o[0], at.pos[1] + o[1], at.pos[2] + o[2]];
    // `bone_world` on the real ground: the same sums with its height for 0
    // (`0 + h` is `h`, so these are its bits).
    let world = [pos[0], (ground.y + at.pos[1]) + o[1], pos[2]];
    Muzzle {
        pos,
        world,
        rise: world[1] - ground.y,
        dir: at.dir(pointing),
        bone,
    }
}

/// Where a slot's shot leaves from.
#[derive(Clone)]
struct Muzzle {
    /// Above the unit's ground point (the effect's place).
    pos: [f32; 3],
    /// In the world (the rays').
    world: [f32; 3],
    /// Above the unit's ground, metres.
    rise: f32,
    /// Where it points.
    dir: [f32; 3],
    bone: u16,
}

/// A slot that fires (or tries to) in a call of [`fire`].
#[derive(Clone)]
struct Firing {
    row: usize,
    slot: usize,
    /// Whom it is fired at (0: a point), as the `prepare` hook left it.
    target: Entity,
    x: Explosion,
    reload: u32,
    effect: Option<u32>,
    /// The effect along its line.
    trace: Option<u32>,
    muzzle: Muzzle,
    /// Along rays (not `target_only`, and the point is off the muzzle).
    physical: bool,
    /// At a shot, not a unit.
    at_shot: bool,
    /// At the ground its unit is told to shoot at.
    spot: bool,
    /// The weapon's `avoid` mask.
    avoid: u32,
    weapon: &'static data::WeaponDef,
    /// The point it is fired at, as it is now (`x.point` is where a flying
    /// shot meets it).
    seen: [f32; 3],
    /// Where a ray's shot ended: what it met, or as far as it went.
    end: [f32; 3],
    /// It is a beam.
    beam: Option<&'static data::BeamDef>,
    /// Its shots fly, by the high arc or not: how it leaves (`None`: the
    /// point is out of reach), and the seconds a straight one flies.
    flight: Option<&'static data::Flight>,
    high: bool,
    launch: Option<Launch>,
    life: f32,
    /// Metres ([`data::reach`]).
    range: f32,
    /// Something is in its line of fire: it does not fire this tick.
    blocked: bool,
    /// Nothing is, but the gun is not raised yet.
    held: bool,
    outcome: u32,
}

impl Paths {
    /// The path of `f`'s shot along `line`, by its launch if it flies.
    fn add_shot(&mut self, f: &Firing, line: &Ray, high: bool) {
        match (f.flight, &f.launch) {
            (Some(flight), l) if flight.gravity > 0.0 || l.is_none() => {
                self.add_arc(line, l.as_ref(), flight.gravity, high)
            }
            _ => self.add(line, None, false),
        }
    }
}

/// Why a shot along `ray` (muzzle to aim point, with the weapon's collide
/// mask as its flags) that first meets `h` would not get there, for a
/// weapon that avoids `avoid` (an `ae_sdk::weapons::blocked`): an avoided
/// unit, or the ground, a rock or the water more than [`LOF_SLACK`] before
/// the point. An enemy in the way is as good a target.
fn blocks(run: &Run, ray: &Ray, h: &RayHit, last: bool, avoid: u32) -> Option<u32> {
    match h.kind {
        HIT_UNIT => {
            let them = run.get_of::<Team>(h.entity).map(|t| t.ally);
            let relation = ae_sdk::abi::collide::relation(ray.skip.0, ray.ally, h.entity.0, them);
            (avoid & relation != 0).then_some(blocked::ALLY)
        }
        _ => stops(ray, h, last),
    }
}

/// [`blocks`], of the ground (a rock counts as it) and the water alone. `last`: `ray` ends at the
/// point; on an earlier piece of an arc they are in the way wherever they are
/// met.
fn stops(ray: &Ray, h: &RayHit, last: bool) -> Option<u32> {
    match h.kind {
        HIT_GROUND | HIT_WATER | HIT_COVER => {
            let d = sub3(ray.to, ray.from);
            let len = ae_sdk::math::sqrt(dot3(d, d));
            let why = if h.kind == HIT_WATER {
                blocked::WATER
            } else {
                blocked::GROUND
            };
            (!last || h.toi * len < len - LOF_SLACK).then_some(why)
        }
        _ => None,
    }
}

/// A unit that looks for a place to shoot from.
struct Seeker {
    row: usize,
    /// Where it is and, for `leash`, its place (nav x, y).
    at: [f32; 2],
    home: [f32; 2],
    /// How far from `home` it may go (infinite: attack-moving).
    leash: f32,
    /// Its muzzle above its ground, metres.
    rise: f32,
    /// Its weapon's reach, metres, and what it avoids.
    range: f32,
    avoid: u32,
    /// It shoots at the ground.
    spot: bool,
    /// It stands on the water's surface, not on the bed
    /// ([`MovementClass::on_surface`]).
    afloat: bool,
    /// The places not to look at ([`Seek::tried`]).
    tried: u32,
    weapon: &'static data::WeaponDef,
    /// How its shots fly, if they do, and by the high arc.
    flight: Option<&'static data::Flight>,
    high: bool,
    /// Its line of fire from where it is.
    line: Ray,
}

/// For each of `seekers` the place it should go for a clear line of fire:
/// of those [`SEEK_STEPS`] metres away in each of [`SEEK_TURNS`] off its
/// target's direction (at cells' centres, so neighbours share them), on the
/// map, within [`SEEK_WITHIN`] of its range and its leash, the nearest from
/// which nothing blocks a shot from its muzzle's height (the first of
/// equals); with none, an attack-moving one's next [`ADVANCE`] toward its
/// target, if that gets it closer. Each place with its bit in
/// [`Seek::tried`]. `None`: nowhere to go. Whether it can get there is nav's
/// to say: one it could not get to is passed by the next time, and the slot
/// gives up in time.
///
/// Two `rays` calls: what the unit stands on at every place (the ground, for
/// one afloat the water's surface), then the lines of fire from there.
fn find_spots(run: &Run, seekers: &[Seeker]) -> Vec<Option<(u32, [f32; 2])>> {
    /// The bit of the fallback, after the steps' by the turns'.
    const FALLBACK: u32 = (SEEK_STEPS.len() * SEEK_TURNS.len()) as u32;
    let centre = |v: f32| (ae_sdk::math::floor(v / CELL_SIZE) + 0.5) * CELL_SIZE;
    let apart2 = |a: [f32; 2], b: [f32; 2]| (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]);
    // Each place: its seeker and its bit.
    let mut places: Vec<(usize, [f32; 2], u32)> = Vec::new();
    for (n, who) in seekers.iter().enumerate() {
        let to = [who.line.to[0], who.line.to[2]];
        let d = ae_sdk::math::sqrt(apart2(to, who.at));
        let ahead = if d > 1.0 {
            [(to[0] - who.at[0]) / d, (to[1] - who.at[1]) / d]
        } else {
            [1.0, 0.0]
        };
        let here = [centre(who.at[0]), centre(who.at[1])];
        for (j, step) in SEEK_STEPS.into_iter().enumerate() {
            for (k, (c, s)) in SEEK_TURNS.into_iter().enumerate() {
                let bit = (j * SEEK_TURNS.len() + k) as u32;
                if who.tried & 1 << bit != 0 {
                    continue;
                }
                let p = [
                    centre(who.at[0] + (ahead[0] * c - ahead[1] * s) * step),
                    centre(who.at[1] + (ahead[0] * s + ahead[1] * c) * step),
                ];
                let reach = who.range * SEEK_WITHIN;
                if p != here && apart2(p, to) <= reach * reach && apart2(p, who.home) <= who.leash * who.leash {
                    places.push((n, p, bit));
                }
            }
        }
        if who.leash == f32::INFINITY && d > 2.0 * ADVANCE && who.tried & 1 << FALLBACK == 0 {
            let p = [
                centre(who.at[0] + ahead[0] * ADVANCE),
                centre(who.at[1] + ahead[1] * ADVANCE),
            ];
            places.push((n, p, FALLBACK));
        }
    }
    let down: Vec<Ray> = places
        .iter()
        .map(|&(n, [x, y], _)| Ray {
            from: [x, SKY, y],
            to: [x, -SKY, y],
            // (`NEUTRAL`: a rock.)
            flags: match seekers[n].afloat {
                true => collide::GROUND | collide::WATER | collide::NEUTRAL,
                false => collide::GROUND | collide::NEUTRAL,
            },
            ..seekers[n].line
        })
        .collect();
    let mut grounds = vec![RayHit::default(); down.len()];
    if !down.is_empty() {
        ae_sdk::spatial::rays(&down, &mut grounds);
    }
    // Off the map there is no ground, and in a rock no room: a line of fire
    // from inside one would pass it.
    let stands = |g: &RayHit| !matches!(g.kind, HIT_NONE | HIT_COVER);
    let mut k = 0;
    places.retain(|_| {
        k += 1;
        stands(&grounds[k - 1])
    });
    grounds.retain(stands);
    let mut lines = Paths::default();
    for (&(n, [x, y], _), g) in places.iter().zip(&grounds) {
        let who = &seekers[n];
        let line = Ray {
            from: [x, g.point[1] + who.rise, y],
            ..who.line
        };
        lines.add(&line, who.flight, who.high);
    }
    lines.cast();
    /// A fallback or not, the distance, the place's bit and the place.
    type Best = (bool, f32, u32, [f32; 2]);
    // Per seeker, the least by (a fallback, distance), the first of equals.
    let mut best: Vec<Option<Best>> = vec![None; seekers.len()];
    for (k, &(n, p, bit)) in places.iter().enumerate() {
        let fallback = bit == FALLBACK;
        let muzzle = [p[0], grounds[k].point[1] + seekers[n].rise, p[1]];
        let fires = seekers[n].weapon.fires_from(muzzle);
        if !fallback && (!fires || lines.blocked(run, k, seekers[n].avoid, seekers[n].spot).is_some()) {
            continue;
        }
        let d = apart2(p, seekers[n].at);
        if best[n].is_none_or(|(f, bd, ..)| (fallback, d) < (f, bd)) {
            best[n] = Some((fallback, d, bit, p));
        }
    }
    best.into_iter().map(|b| b.map(|(.., bit, p)| (bit, p))).collect()
}

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The ground under an explosion's point and the water's surface there
/// (world heights, metres).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Site {
    pub ground: f32,
    /// `None`: no water there as the map starts.
    pub surface: Option<f32>,
}

/// Where explosion `x` goes off: on its direct target, the target's
/// [`Ground`] and the map's starting water at the cell it stands in; with
/// none (or one gone, or one that flies), the map's starting ground and water at its point's
/// cell (off the map, the nearest cell on it). The calling system declares `get(Position, Ground, Aloft)`. The water is
/// the map's as it starts until the sim can ask for the ground as it
/// stands.
pub fn site(run: &Run, x: &Explosion) -> Site {
    let cell = |v: f32| ae_sdk::math::floor(v / CELL_SIZE) as i32;
    let on = match x.direct {
        Entity(0) => None,
        d if air::flies(run, d) => None,
        d => run.get_of::<Position>(d).zip(run.get_of::<Ground>(d)),
    };
    let (cx, cy, ground) = match on {
        Some((p, g)) => (cell(p.x), cell(p.y), Some(g.y)),
        None => (cell(x.point[0]), cell(x.point[2]), None),
    };
    let water = start_water(cx, cy);
    let start = || start_ground(cx, cy);
    let surface = (water > 0).then(|| start() as f32 / 10.0);
    let ground = ground.unwrap_or_else(|| (start() - water) as f32 / 10.0);
    Site { ground, surface }
}

/// The hits that reach each row with `Health` this tick ([`Reach`]: the
/// explosions on it directly, in full, and the blasts whose sphere reaches
/// its body, a sphere of its radius standing on its ground, with their
/// falloff), handed to its hooks in event order
/// ([`UnitHooks::on_hit`](ae_sdk::weapons::UnitHooks::on_hit); Skirmish's:
/// [`hooks::Standard`]). Rows without `Armor` or `Ground` take nothing
/// (every def with `Health` has both).
#[system(
    read(Team, Position, Body, Ground, Armor),
    write(Health, Callins, Attacked),
    get(Layers, Orientation, Dying, BoneId, BoneAnim, Position, Aloft),
    reads_events(Explosion),
    emits(Push)
)]
fn on_hit(run: &Run) {
    let (teams, positions, bodies, grounds, ids) = (
        run.read::<Team>(),
        run.read::<Position>(),
        run.read::<Body>(),
        run.read::<Ground>(),
        run.entities(),
    );
    let all = run.events::<Explosion>();
    if all.is_empty() {
        return;
    }
    let reach = Reach::new(all);
    let hooks = hooks();
    let mut hits = Vec::new();
    for i in run.rows() {
        let (p, r) = (positions[i], bodies[i].radius);
        reach.hits(
            ids[i],
            teams[i].ally,
            [p.x, air::middle(run, ids[i], grounds[i].y, r), p.y],
            r,
            &mut hits,
        );
        if hits.is_empty() {
            continue;
        }
        let ctx = Ctx {
            run,
            row: i,
            entity: ids[i],
        };
        hooks.on_hit(ctx, &hits);
    }
}

/// The automatic handling of the tick's explosions that no custom code
/// handles (`handled` 0), in event order: one without a direct target, or
/// with a radius, shows its weapon's effect for its [`medium`] at its point
/// (a direct hit of radius 0 shows only the victim's impact, `on_hit`'s);
/// so does one on a rock, where the shot met it; a death's
/// (`Explosion::NO_SLOT`) does neither, as its script shows it and
/// [`craters`] digs;
/// one with a crater on dry ground ([`site`]) digs it ([`impact_crater`]),
/// the less the higher over the ground it goes off ([`ground_share`]: a shell
/// that meets a unit's chest digs less than one that lands), for
/// `host(ground)` to commit next tick, as [`craters`]' are.
#[system(get(Position, Ground, Aloft), reads_events(Explosion), emits(TerrainCrater))]
fn blasts(run: &Run) {
    let tick = run.tick();
    let percent = crater_percent(run.param2());
    let all = run.events::<Explosion>();
    // How high on the rocks the shots met them: above the ground there.
    let down = |x: &Explosion| Ray {
        from: x.point,
        to: [x.point[0], -SKY, x.point[2]],
        flags: collide::GROUND,
        ..Ray::default()
    };
    let on_rock: Vec<Ray> = all.iter().filter(|x| x.hit == HIT_COVER).map(down).collect();
    let mut grounds = vec![RayHit::default(); on_rock.len()];
    if !on_rock.is_empty() {
        ae_sdk::spatial::rays(&on_rock, &mut grounds);
    }
    let mut grounds = grounds.iter();
    for (k, x) in all.iter().enumerate() {
        let under = (x.hit == HIT_COVER).then(|| grounds.next()).flatten();
        if x.handled != 0 || x.slot == Explosion::NO_SLOT {
            continue;
        }
        let blast = &data::weapon(x.weapon).explosion;
        let effect = ((x.direct == Entity(0) || x.radius > 0.0 || x.hit == HIT_COVER)
            && beam_shows(x.beam, BEAM_SHOWN))
        .then(|| blast.effect(x.medium))
        .flatten();
        if effect.is_none() && blast.crater.is_none() {
            continue;
        }
        let at = site(run, x);
        if let Some(effect) = effect {
            // Heights above the ground (or the water's surface) under it;
            // under the water, its depth below the surface.
            let base = at.surface.unwrap_or(at.ground);
            let (height, depth) = match (x.medium, at.surface) {
                (medium::GROUND, _) if under.is_some() => {
                    let met = under.filter(|g| g.kind == HIT_GROUND);
                    (met.map_or(0.0, |g| x.point[1] - g.point[1]), 0.0)
                }
                // (A unit hit takes the medium it stands in: its chest may
                // be out of the water.)
                (medium::UNDERWATER, Some(s)) => ((x.point[1] - s).max(0.0), (s - x.point[1]).max(0.0)),
                // On the surface a shot met, as it stands.
                _ if matches!(x.hit, HIT_GROUND | HIT_WATER) => (0.0, 0.0),
                _ => ((x.point[1] - base).max(0.0), 0.0),
            };
            // The event's index in the effect's high bits, the slot as the
            // bone: two blasts of one owner in a tick differ.
            let seed = fx::seed(x.owner, tick, effect as u64 | (k as u64) << 32, x.slot as u16);
            effect::spawn(
                tick,
                effect,
                effect::At {
                    depth,
                    afloat: true,
                    air: x.medium == medium::AIR,
                    dir: effect::came(run, x.owner, [x.point[0], x.point[2]]),
                    ..effect::At::new([x.point[0], height, x.point[2]], x.radius.max(1.0), seed)
                },
            );
        }
        let share = |c: &data::CraterDef| match x.hit {
            HIT_GROUND if x.medium == medium::GROUND => 1.0,
            HIT_GROUND | HIT_WATER => 0.0,
            _ if at.surface.is_some() => 0.0,
            // (One with no blast reaches as far down as its crater is wide.)
            _ => ground_share(x.point[1] - at.ground, if x.radius > 0.0 { x.radius } else { c.radius }),
        };
        // A beam's is `beams`' to dig.
        if let Some(c) = blast.crater.filter(|_| x.beam == 0) {
            let share = share(&c);
            if share > 0.0 {
                emit(&impact_crater(&c, x.point[0], x.point[2], share, percent));
            }
        }
    }
}

/// The share of its crater that an explosion of `radius` metres digs from
/// `height` metres above the ground: all of it on the ground, linearly less
/// up to its radius, none from there on.
pub fn ground_share(height: f32, radius: f32) -> f32 {
    (1.0 - height.max(0.0) / radius).max(0.0)
}

/// An explosion's crater `c` at `(x, y)`, its depth and rim times `share`
/// ([`ground_share`]) and `percent` / 100, within `TerrainCrater`'s ranges as
/// [`crater`]'s.
pub fn impact_crater(c: &data::CraterDef, x: f32, y: f32, share: f32, percent: u32) -> TerrainCrater {
    let scale = share * percent as f32 / 100.0;
    TerrainCrater {
        x,
        y,
        radius: c.radius.min(16.0 * CELL_SIZE),
        depth: (c.depth * scale).min(240.0),
        rim: (c.rim * scale).min(240.0),
        ejecta: c.ejecta,
        retention: c.retention,
        flags: 0,
        max_step: CRATER_MAX_STEP,
        reserved: 0,
    }
}

/// An explosion's scale for a unit of `radius` metres.
fn explosion_scale(radius: f32) -> f32 {
    (EXPLOSION_SCALE * radius).clamp(EXPLOSION_SCALES.0, EXPLOSION_SCALES.1)
}

/// The ground effect of weapon `death` (a [`Death::weapon`]) at `pos` (its
/// height above the ground), sized by the `radius` of `unit`, which dies.
/// What it does to those around is [`deaths`]'.
fn explode(unit: Entity, death: Option<u64>, tick: u64, pos: [f32; 3], radius: f32, bone: u16) {
    let Some(effect) = death.and_then(|w| data::weapon(w).explosion.effect(medium::GROUND)) else {
        return;
    };
    let seed = fx::seed(unit, tick, effect as u64, bone);
    let at = effect::At {
        from: unit,
        ..effect::At::new(pos, explosion_scale(radius), seed)
    };
    effect::spawn(tick, effect, at);
}

/// The crater a killed unit blows where it fell: [`CRATER_RADIUS`] of its
/// body's radius wide, [`CRATER_DEPTH`] of that deep times `percent` / 100.
fn crater(p: Position, b: Body, percent: u32) -> TerrainCrater {
    let radius = (b.radius * CRATER_RADIUS).min(16.0 * CELL_SIZE);
    let scale = percent as f32 / 100.0;
    TerrainCrater {
        x: p.x,
        y: p.y,
        radius,
        depth: (radius * CRATER_DEPTH * scale).min(240.0),
        rim: (radius * CRATER_RIM * scale).min(240.0),
        ejecta: CRATER_EJECTA,
        retention: CRATER_RETENTION,
        flags: 0,
        max_step: CRATER_MAX_STEP,
        reserved: 0,
    }
}

/// The [`crater`]s of the units (not buildings, nor aircraft: `fly` digs
/// theirs where they fall) killed in the previous tick (a kill's
/// `Dying` is there from the next tick, so each kill digs once). Nav
/// gathers them into its repairs (`ae_services::nav::REPAIR_EVERY_MS`).
#[system(serial, read(Dying, Position, Body), emits(TerrainCrater), without(Factory, Aloft))]
fn craters(run: &Run) {
    let tick = run.tick();
    let (dying, positions, bodies) = (run.read::<Dying>(), run.read::<Position>(), run.read::<Body>());
    let percent = crater_percent(run.param2());
    for i in run.rows() {
        if dying[i].killed_at + 1 == tick {
            emit(&crater(positions[i], bodies[i], percent));
        }
    }
}

#[system(serial, read(Team, Factory), emits(FactoryCount), without(Dying))]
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

#[system(single_mut(Match), reads_events(FactoryCount))]
fn judge(run: &Run) {
    let Some(m) = run.single_mut::<Match>() else { return };
    if m.winner != NO_WINNER || run.tick() == 0 {
        return;
    }
    // One count per allyteam from each of `census`'s row ranges.
    let mut total = [0u32; ALLIES as usize];
    for c in run.events::<FactoryCount>() {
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

fn names_of(u: Unit) -> Names {
    let model = u.get::<Layers>().model;
    names(model).unwrap_or_else(|| panic!("model {model:#x} lacks a clip or bone the script uses (see `names`)"))
}

/// How long a bone the script gives back to the clips fades over, ms.
const RELEASE_MS: u32 = 200;

/// Each [`VOLUME_FIT`] volume fitted (once its row exists): a box around
/// the model as it stands (its stance's bounds: a T-pose's arms are not
/// part of it) scaled as the renderer draws it (`radius / footprint`), or
/// without a model an upright cylinder of the body's
/// radius, as tall as it is wide.
#[system(read(Body), write(Volume), get(Layers))]
fn fit_volumes(run: &Run) {
    let (bodies, volumes, ids) = (run.read::<Body>(), run.write::<Volume>(), run.entities());
    for i in run.rows() {
        if volumes[i].shape != VOLUME_FIT {
            continue;
        }
        let r = bodies[i].radius;
        let info = run
            .get_of::<Layers>(ids[i])
            .and_then(|l| anim::model_info(l.model))
            .filter(|m| m.footprint > 0.0);
        volumes[i] = match info {
            Some(m) => {
                let k = r / m.footprint;
                Volume {
                    shape: VOLUME_BOX,
                    centre: core::array::from_fn(|a| (m.stance_min[a] + m.stance_max[a]) * 0.5 * k),
                    half: core::array::from_fn(|a| (m.stance_max[a] - m.stance_min[a]) * 0.5 * k),
                }
            }
            None => Volume {
                shape: VOLUME_CYLINDER,
                centre: [0.0, r, 0.0],
                half: [r, r, r],
            },
        };
    }
}

/// The tick's animation commands, from `face` and the scripts: each unit's
/// clip layers and custom bones (`ae_sdk::anim::apply`).
#[system(write(Layers, Callins), get(BoneId, BoneAnim), reads_events(AnimCmd))]
fn animate(run: &Run) {
    anim::apply(run);
}

/// Released bones whose fade has ended, despawned.
#[system(read(BoneAnim))]
fn bones(run: &Run) {
    anim::reap(run);
}

/// Lasting effects whose time is up are despawned (`ae_sdk::expire`).
#[system(read(Expires))]
fn expire(run: &Run) {
    despawn_expired(run);
}

schedule!(
    host(map_starts),
    host(map_props),
    start,
    place_props,
    produce,
    host(catalog_spawn),
    host(ground),
    host(nav_obstacles),
    host(nav),
    crush,
    trodden,
    crushed_wrecks,
    host(ground_units),
    host(ground_fixed),
    fly,
    depths,
    sink_wrecks,
    host(cover),
    host(spatial),
    settle,
    settle_wrecks,
    scan,
    incoming,
    sort_seen,
    guide,
    host(shots),
    mount,
    engage,
    issue,
    orders,
    pilots,
    patrol,
    face,
    acquire,
    air_acquire,
    scripts,
    buildings,
    burning_props,
    thin_wrecks,
    wreck_scripts,
    held,
    animate,
    bones,
    impacts,
    fire,
    drop_bombs,
    beam_aims,
    beams,
    shoot_down,
    on_hit,
    on_hit_props,
    on_hit_wrecks,
    craters,
    blasts,
    census,
    judge,
    expire,
    fit_volumes,
    host(sensors),
    view_rows,
    view_props,
    view_wrecks,
    view_bones,
    view_shots,
    view_beams,
    view_fx,
    view_fx_lasting,
    view_singles
);
