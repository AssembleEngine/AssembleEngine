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
//! Second game parameter: bits 0..16 = the crater depth in percent of
//! [`CRATER_DEPTH`]'s and of each weapon's crater's (0: 100%;
//! [`crater_percent`]); the rest is 0.
//!
//! The units are four kinds (`content/defs/units.json`) in two factions
//! ([`FACTIONS`]): allyteam 0 fields mechs, allyteam 1 monsters. Each is
//! drawn at its own size (the model is fitted to `Body.radius`) and wears
//! the model its `Layers` names: `fox` (Scout, the mech Leela) and `alien`,
//! `big_fox` (Heavy, Mike) and `orc`, `marsh_fox` (Amphibious, George) and
//! `frog`, `gunner` (Scout, Stan) and `demon`. A monster def is its mech
//! def on another model; the mech defs keep the names of the foxes they
//! were. Each runs a script ([`unit`]) over its model's rig ([`names`]): it
//! aims its weapon by turning its chest, then its gun arm (George, Mike,
//! Stan, and every monster: the left arm, whose hand holds the Demon's
//! trident and the Orc's axe) or its neck and head (Leela, and the Fox,
//! `content/models/fox.aemodel`, which tests and the bench's fox scenes
//! still use); it plays its `Shoot` clip over its gait when it fires (a
//! monster's is its punch, thrown with the free hand; the Fox kicks its
//! head), flinches when hit, and on death plays its `Death` clip (the Fox
//! falls on its side), smokes and is removed.
//!
//! Systems, in schedule order:
//! * `map_starts` (host, tick 0): the map's start points.
//! * `start` (tick 0): each allyteam's factory at its base and its
//!   starting units ([`FACTIONS`]) in a disc around it ([`place`]), as
//!   `SpawnRequest`s, and the `Match` entity (with the bases); the
//!   engine's catalogue service spawns the defs (`content/defs/`). The
//!   starting units hold their places until ordered.
//! * `publish_bases`: the bases as `Base` events, every tick.
//! * `produce`: from its `start_tick` (content: 1,800, a minute in), a
//!   factory earns `income` metal a tick; when it has `cost`
//!   it starts a unit and spawns it `build_ticks` later beside itself,
//!   taking its defs in turn (`builds` to `builds_4`).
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
//! * `orders`: players' `UnitCommand`s (move, attack-move, attack a unit, stop; replace
//!   or append; stance) into each unit's `Queue` (or `Stance`), and the
//!   queue's head into nav orders (nav takes them next tick). A unit from
//!   the factory first gathers at its allyteam's rally point; an
//!   attack-move diverts to enemies within its `Engage`'s reach, then goes
//!   on; an attack goes after its unit until that is gone. Nothing moves to
//!   attack on its own: players and bots (`ae_bot`)
//!   send the attacks. A unit whose first slot is blocked goes to the place
//!   `fire` found for a clear line (`Seek`): attacking, until its line
//!   clears or it gives up; with no orders, within [`LEASH`] of its place,
//!   where it goes back once it has no target.
//! * `face`: a unit turns toward where it moves, or, standing, toward its
//!   target ([`TURN_RATE`]); it runs (`Run`, its pace following the ground
//!   speed, its rig's [`Names::run_per_metre`]) while it moves and idles
//!   (`Survey` or `Idle`) while it stands (`AnimCmd`s).
//! * `acquire`: each of a fox's weapon slots takes a target by its
//!   `Stance` (at will: the nearest enemy in the slot's weapon range that
//!   its weapon picks, those that will likely die of what is in flight at
//!   them last; for a while after giving up on one, the nearest it can
//!   shoot; before any, under every stance but hold, a shot to shoot down,
//!   for a weapon that picks `projectile`; and before the stance's, the one
//!   its unit is told to attack) and asks
//!   its aim to point from its aim-from bone at the target's chest, on a
//!   new target and every [`AIM_EVERY`] ticks (posting `AIM`); the last
//!   slot to lose its target posts [`LOST`].
//! * `scripts`: every fox's script and death (`resume_with_death`).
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
//!   ground, the water, an ally it avoids: it holds its fire, the unit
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
//!   1), a hit fox shows an impact at its chest and gets `HIT`, and one at
//!   0 health is killed into its death script (`life::kill`), while a
//!   building at 0 explodes and is despawned. `blasts` shows each blast's
//!   effect where it goes off by medium (ground, water, under water, air:
//!   the map's starting water), and digs its crater where it goes off on
//!   the ground (`impact_crater`). A killed fox blows a crater where it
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
//! * `expire`: lasting effects' entities whose time is up are despawned.
//! * `host(sensors)`, `view_rows`, `view_bones`, `view_shots`,
//!   `view_beams`, `view_fx`, `view_fx_lasting`: outside the tick, when a player's frame is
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
use ae_sdk::anim::{self, AnimCmd, Animator, Axis, BoneAnim, BoneId, Layers, aim_angle, deg};
use ae_sdk::catalog::{SpawnRequest, def_id};
use ae_sdk::expire::{Expires, despawn_expired};
use ae_sdk::fx;
use ae_sdk::life::{Dying, Fate};
use ae_sdk::nav::{
    ANY_DEPTH, Body, CELL_SIZE, Ground, MapStart, MoveOrder, MovementClass, NavAgent, NavMode, Position, Team,
    TerrainCrater, mode, start_ground, start_water,
};
use ae_sdk::script::{self, Callins, Either, Script, Unit, callin, join, race};
use ae_sdk::shots::{self, Launch, Shot, ShotMotion};
use ae_sdk::spatial::{HIT_GROUND, HIT_NONE, HIT_UNIT, HIT_WATER, Ray, RayHit};
use ae_sdk::weapons::{
    Arms, Attacked, Ctx, Engage, Explosion, Loadout, Reach, Stance, arc, blocked, collide, domain, medium, outcome,
    shot_hash, spread, target, turned,
};
use ae_sdk::{Entity, Run, Spawn, emit, emit_all, schedule, system};
use std::ops::Range;

/// The movement classes; a def's `NavAgent::profile` is an index.
pub const MOVERS: [MovementClass; 5] = [
    MovementClass {
        name: "Scout",
        clearance_cells: 1,
        max_slope: 135,
        radius: CELL_SIZE * 0.34,
        speed: CELL_SIZE * 14.0,
        min_depth: 0,
        max_depth: 20,
        hover: false,
    },
    MovementClass {
        name: "Heavy",
        clearance_cells: 2,
        max_slope: 95,
        radius: CELL_SIZE * 0.52,
        speed: CELL_SIZE * 10.0,
        min_depth: 0,
        max_depth: 20,
        hover: false,
    },
    MovementClass {
        name: "Ship",
        clearance_cells: 2,
        max_slope: 60,
        radius: CELL_SIZE * 0.62,
        speed: CELL_SIZE * 9.0,
        min_depth: 30,
        max_depth: ANY_DEPTH,
        hover: false,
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
    },
];
ae_sdk::movement_classes![MOVERS[0], MOVERS[1], MOVERS[2], MOVERS[3], MOVERS[4]];

// The engine services' components (Def, Team and Body are only ever
// created by the catalogue service).
ae_sdk::use_catalog!();

/// Script slots: the most units with a script at once. A slot is one unit's
/// script and death (352 bytes: 11 MiB in all).
pub const SLOTS: u32 = 1 << 15;
ae_sdk::script_slots!(SLOTS, with_death(unit, death));

pub use ae_skirmish_components::*;

pub mod beams;
pub mod data;
pub mod effect;
pub mod flight;
pub mod hooks;
pub mod view;
use beams::{beam_aims, beams};
use flight::{guide, impacts, incoming, shoot_down};
use hooks::hooks;
use view::{view_beams, view_bones, view_fx, view_fx_lasting, view_rows, view_shots};

// `Look`: only content sets it; no system names it. Its record goes in this
// crate so it is in the module's schema.
ae_sdk::declare!(Look);
// `Ghost`: the stream systems' rows only (none yet).
ae_sdk::declare!(Ghost);

/// The Fox's `Run` clip seconds a metre, times the radius.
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
}

/// Each allyteam's faction: allyteam 0 fields the mechs, allyteam 1 the
/// monsters. A monster def is the mech def of its role on a monster's
/// model (`content/defs/units.json`): `alien` a `fox`, `demon` a
/// `gunner`, `orc` a `big_fox`, `frog` a `marsh_fox`; the `den` a
/// `factory` that builds them.
pub const FACTIONS: [Faction; ALLIES as usize] = [
    Faction {
        factory: "factory",
        roster: ["fox", "gunner", "big_fox", "fox", "marsh_fox", "gunner"],
    },
    Faction {
        factory: "den",
        roster: ["alien", "demon", "orc", "alien", "frog", "demon"],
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

/// The crater scale in the second game parameter, percent (0 there: 100).
pub fn crater_percent(param2: u64) -> u32 {
    match param2 & 0xFFFF {
        0 => 100,
        n => n as u32,
    }
}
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
/// How many of the enemies in its range a wary slot looks at for a clear
/// line at a time ([`Near::look`]), every [`SEARCH_EVERY`].
pub const PROBES: usize = 8;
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

#[system(reads_events(MapStart), emits(SpawnRequest))]
fn start(run: &Run) {
    if run.tick() != 0 {
        return;
    }
    data::check(&[WRECK_SMOKE]);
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
        let faction = &FACTIONS[ally as usize];
        spawn(faction.factory, ally, bx, by);
        for i in 0..count[ally as usize] {
            let (dx, dy) = place(i);
            let roster = &faction.roster;
            spawn(roster[i as usize % roster.len()], ally, bx + dx, by + dy);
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

#[system(serial, read(Team, Position, Body), write(Factory), emits(SpawnRequest))]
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
            let defs = [f.builds, f.builds_2, f.builds_3, f.builds_4];
            let n = defs.len();
            // The next def it has, in turn.
            let Some(k) = (0..n).map(|k| (f.next as usize + k) % n).find(|&k| defs[k] != 0) else {
                continue;
            };
            f.next = ((k + 1) % n) as u32;
            let (p, b) = (positions[i], bodies[i]);
            emit(&SpawnRequest {
                def: defs[k],
                ally: teams[i].ally,
                reserved: 0,
                x: p.x + b.radius + 12.0,
                y: p.y + b.radius + 12.0,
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
    let d = ae_sdk::math::sqrt(dx * dx + dy * dy).max(1.0);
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
        q.units[k - 1] = q.units[k];
    }
    q.len = q.len.saturating_sub(1);
    (q.kind[QUEUE - 1], q.units[QUEUE - 1]) = (0, Entity(0));
    q.state = state::IDLE;
    q.target = Entity(0);
}

fn push(q: &mut Queue, kind: u32, x: f32, y: f32, unit: Entity) {
    let n = q.len as usize;
    if n < QUEUE {
        (q.kind[n], q.x[n], q.y[n], q.units[n]) = (kind, x, y, unit);
        q.len += 1;
    }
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
/// `orders`.
#[system(read(Arms), write(Engage), without(Dying))]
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

/// No map reaches this far (metres): a command for a place beyond it, or
/// for a NaN, is refused. Nav's arithmetic would stop the sim on one.
const FAR: f32 = 1e6;

/// Players' commands into queues, then each unit's head into nav orders:
/// * a new unit queues a move to its allyteam's rally point;
/// * a move goes to its point; on arrival (or when it cannot get there)
///   the queue moves on;
/// * an attack-move also looks for the nearest enemy within its
///   [`Engage`]'s reach (`b`) every 8 ticks (staggered by entity): beyond
///   its distance (`a`) it chases it, within it it stops and holds (the
///   weapons fire on their own); with none left it goes on to its point.
///   Enemies its first slot gave up on are passed by, and while that slot
///   is wary ([`Arms::wary`]) it stops only for what the slot has taken. So
///   it does on return fire, for its attacker; told to hold its fire, or with
///   [`Engage::NONE`], it engages nothing on its way; `KITE` is held as
///   `HOLD_AT` for now;
/// * an attack on a unit ([`command::ATTACK_UNIT`]) goes after it, stops
///   within [`Engage`]'s distance (by the reach of the first slot that picks
///   it) and is over once it is gone, cannot be reached or is not for the
///   unit's weapons (an ally, a domain none of them picks). While the first
///   slot has given up on it the unit goes on closer, unless it holds its
///   position;
/// * a unit `fire` found a place to shoot from for ([`Seek`]) goes there,
///   until its first slot is no longer blocked (its line cleared, its
///   target is gone or given up on) or it arrives, still blocked, and
///   `fire` looks again from there (a place it could not get to is not
///   tried again, [`Seek::tried`]). An attack then goes on as above;
///   a unit with no orders stays, shooting, until it has had no target for
///   [`HOME_AFTER`], and goes back to its place. A command ends it, a
///   stance that holds its position too;
/// * a stance command sets the unit's [`Stance`] and leaves its queue.
///
/// A unit takes commands from its allyteam's player alone, and gets one order
/// a tick, the last it was given.
///
/// Runs after `scan` (this tick's `Presence`) and `engage`; nav takes its
/// orders next tick. Only armed units (a weapon in their `Arms`) take
/// orders; a dying unit takes none.
#[system(
    read(Team, Position, NavMode, Arms, Engage),
    write(Queue, Stance, Seek),
    reads_events(UnitCommand, Seen, Base),
    emits(MoveOrder),
    get(Position),
    without(Dying)
)]
fn orders(run: &Run) {
    let (teams, positions, modes, arms, engages, queues, stances, seeks, ids) = (
        run.read::<Team>(),
        run.read::<Position>(),
        run.read::<NavMode>(),
        run.read::<Arms>(),
        run.read::<Engage>(),
        run.write::<Queue>(),
        run.write::<Stance>(),
        run.write::<Seek>(),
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
    let near = Near::new(seen);
    for i in run.rows() {
        if arms[i].count == 0 {
            continue;
        }
        let (q, e, ally, b) = (&mut queues[i], ids[i], teams[i].ally, positions[i]);
        // What nav is told: one order a unit and tick, the last given (nav
        // takes a tick's orders by groups, not by unit).
        let mut order: Option<MoveOrder> = None;
        'unit: {
            if q.state == state::NEW && tick < START_TICKS {
                // A starting unit: it holds its place.
                q.state = state::IDLE;
            } else if q.state == state::NEW
                && let Some((x, y)) = rally_point(bases, ally)
            {
                push(q, command::MOVE, x, y, Entity(0));
                q.state = state::IDLE;
            }
            let g = engages[i];
            // An enemy it may be told to attack, with the first slot that
            // picks it.
            let foe = |unit: Entity| {
                let at = run.get_of::<Position>(unit).filter(|_| g.mode != Engage::NONE)?;
                let p = near.find(ally, unit, at.x, at.y)?;
                let slots = 0..(arms[i].count as usize).min(ae_sdk::weapons::SLOTS);
                let s = slots
                    .into_iter()
                    .find(|&s| data::weapon(arms[i].weapon[s]).targets & p.domain != 0)?;
                Some((*p, s))
            };
            // (Before its commands: one may clear the state, not the walk.)
            let walks = matches!(q.state, state::CHASE | state::SEEK);
            let from = cmds.partition_point(|c| c.0 < e.0);
            for &(_, k) in cmds[from..].iter().take_while(|c| c.0 == e.0) {
                let c = all[k];
                // Not this player's unit, or a place on no map (or none).
                let on_map = c.x.abs() <= FAR && c.y.abs() <= FAR;
                if c.player != ally || !on_map {
                    continue;
                }
                if c.kind == command::STOP {
                    q.len = 0;
                    q.state = state::IDLE;
                    q.target = Entity(0);
                    q.since = tick;
                    seeks[i] = Seek::default();
                    order = Some(MoveOrder::stop(e, groups.of(f32::NAN, 0.0)));
                    continue;
                }
                if c.kind == command::STANCE {
                    let fire = c.append & 0xFF;
                    if fire <= Stance::HOLD {
                        stances[i] = Stance {
                            fire,
                            flags: c.append >> 8,
                        };
                    }
                    // Told to hold its position on the way to a place to shoot
                    // from (or back): here.
                    if stances[i].flags & Stance::HOLD_POSITION != 0 && seeks[i].state != seek::NONE {
                        seeks[i] = Seek::default();
                        if q.len == 0 {
                            order = Some(MoveOrder::stop(e, groups.of(f32::NAN, 0.0)));
                        } else if q.state == state::SEEK {
                            q.state = state::IDLE;
                        }
                    }
                    continue;
                }
                if !matches!(c.kind, command::MOVE | command::ATTACK | command::ATTACK_UNIT) {
                    continue;
                }
                // No such enemy, or none for its weapons: what it was doing.
                if c.kind == command::ATTACK_UNIT && foe(c.target).is_none() {
                    continue;
                }
                if c.append == 0 {
                    q.len = 0;
                    q.state = state::IDLE;
                    q.target = Entity(0);
                }
                match c.kind {
                    command::ATTACK_UNIT => push(q, c.kind, 0.0, 0.0, c.target),
                    _ => push(q, c.kind, c.x, c.y, Entity(0)),
                }
                seeks[i] = Seek::default();
                if q.state == state::SEEK {
                    q.state = state::IDLE;
                }
            }
            // Those that are gone, or not for it, are done with.
            let mut done = false;
            while q.len > 0 && q.kind[0] == command::ATTACK_UNIT && foe(q.units[0]).is_none() {
                pop(q);
                done = true;
            }
            if done {
                seeks[i] = Seek::default();
                if q.len == 0 {
                    if walks {
                        order = Some(MoveOrder::stop(e, groups.of(f32::NAN, 0.0)));
                    }
                    break 'unit;
                }
            }
            // On its way to a place to shoot from, or back from one.
            let there = |since: u64| matches!(modes[i].mode, mode::ARRIVED | mode::UNREACHABLE) && tick > since + 2;
            let k = &mut seeks[i];
            if arms[i].blocked[0] == blocked::NONE {
                k.tried = 0;
            }
            // Its line is clear again, or it looks on from where it arrived:
            // what it engages is decided this tick.
            let mut resumed = false;
            'seek: {
                if k.state == seek::NONE {
                    break 'seek;
                }
                let blocked = arms[i].blocked[0] != blocked::NONE;
                let idle = q.len == 0;
                if !idle && !matches!(q.kind[0], command::ATTACK | command::ATTACK_UNIT) {
                    *k = Seek::default();
                } else if k.state == seek::FOUND {
                    (k.state, k.at) = (seek::GOING, tick);
                    if !idle {
                        (q.state, q.target, q.since, q.ox, q.oy) = (state::SEEK, arms[i].target[0], tick, k.x, k.y);
                    }
                    order = Some(MoveOrder::move_to(e, k.x, k.y, groups.of(k.x, k.y)));
                    break 'unit;
                } else if k.state == seek::GOING && blocked && !there(k.at) {
                    break 'unit;
                } else if k.state == seek::GOING || !idle {
                    if !idle {
                        *k = Seek {
                            tried: k.tried,
                            from_x: k.from_x,
                            from_y: k.from_y,
                            ..Seek::default()
                        };
                        q.state = state::IDLE;
                        resumed = true;
                        break 'seek;
                    }
                    (k.state, k.at, k.searched) = (seek::AWAY, tick, 0);
                    order = Some(MoveOrder::stop(e, groups.of(f32::NAN, 0.0)));
                } else if k.state == seek::AWAY {
                    if arms[i].target_kind[0] != target::NONE {
                        k.at = tick;
                    } else if tick >= k.at + data::ticks(HOME_AFTER) {
                        (k.state, k.at) = (seek::HOME, tick);
                        order = Some(MoveOrder::move_to(e, k.home_x, k.home_y, groups.of(k.home_x, k.home_y)));
                    }
                } else if there(k.at) {
                    *k = Seek::default();
                }
            }
            if q.len == 0 {
                break 'unit;
            }
            // The head reached: next command.
            if q.state == state::HEADING && there(q.since) {
                pop(q);
                if q.len == 0 {
                    break 'unit;
                }
            }
            let (kind, hx, hy) = (q.kind[0], q.x[0], q.y[0]);
            if kind == command::ATTACK_UNIT {
                // (Gone: the next tick's to see.)
                let Some((p, s)) = foe(q.units[0]) else {
                    break 'unit;
                };
                if !(resumed || q.state == state::IDLE || (e.0 + tick).is_multiple_of(8)) {
                    break 'unit;
                }
                let a = &arms[i];
                let within = match s {
                    0 => g.a,
                    _ => HOLD_WITHIN * data::reach(a, s),
                };
                let d2 = (p.x - b.x) * (p.x - b.x) + (p.y - b.y) * (p.y - b.y);
                let hidden = a.gave_up_on(s, p.entity, tick) && stances[i].flags & Stance::HOLD_POSITION == 0;
                if d2 <= within * within && !hidden {
                    if q.state != state::HOLD {
                        (q.state, q.target, q.since) = (state::HOLD, p.entity, tick);
                        order = Some(MoveOrder::stop(e, groups.of(f32::NAN, 0.0)));
                    }
                    break 'unit;
                }
                let stands = q.state == state::CHASE && there(q.since);
                if stands && modes[i].mode == mode::UNREACHABLE {
                    pop(q);
                    break 'unit;
                }
                // It follows where the enemy goes, the closer once it is there.
                let far = if stands { CELL_SIZE } else { 32.0 };
                let moved = (p.x - q.ox) * (p.x - q.ox) + (p.y - q.oy) * (p.y - q.oy) > far * far;
                // It arrived and is still out of range: its place in a large
                // group was, or no way leads nearer. It goes again from here,
                // and is done when that got it no nearer.
                let short = stands && !moved && d2 > within * within;
                if short {
                    let (d, last) = (ae_sdk::math::sqrt(d2), q.x[0]);
                    if last > 0.0 && d > last - CELL_SIZE {
                        pop(q);
                        break 'unit;
                    }
                    q.x[0] = d;
                } else if moved || q.state != state::CHASE {
                    q.x[0] = 0.0;
                }
                if q.state != state::CHASE || moved || short {
                    (q.state, q.target, q.since, q.ox, q.oy) = (state::CHASE, p.entity, tick, p.x, p.y);
                    order = Some(MoveOrder::move_to(e, p.x, p.y, groups.of(p.x, p.y)));
                }
                break 'unit;
            }
            if kind == command::ATTACK && g.mode != Engage::NONE && (resumed || (e.0 + tick).is_multiple_of(8)) {
                let a = &arms[i];
                // (squared distance, who, where).
                let best = match stances[i].fire {
                    Stance::HOLD => None,
                    // What its slot may shoot or found it can, where it stands.
                    fire if fire == Stance::RETURN || a.wary(0, tick) => {
                        let [x, _, y] = a.point(0);
                        // A shot it shoots at on the way does not stop it.
                        let engaged = a.target_kind[0] == target::OBJECT && !a.at_shot(0);
                        engaged.then_some((0.0, a.target[0], x, y))
                    }
                    _ => near
                        .nearest_enemy(ally, b.x, b.y, g.b, |p| {
                            a.gave_up_on(0, p.entity, tick) || data::weapon(a.weapon[0]).targets & p.domain == 0
                        })
                        .map(|(d2, p)| (d2, p.entity, p.x, p.y)),
                };
                match best {
                    Some((d2, p, ..)) if d2 <= g.a * g.a => {
                        if q.state != state::HOLD {
                            q.state = state::HOLD;
                            q.target = p;
                            q.since = tick;
                            order = Some(MoveOrder::stop(e, groups.of(f32::NAN, 0.0)));
                        }
                    }
                    Some((_, p, x, y)) => {
                        let moved = (x - q.ox) * (x - q.ox) + (y - q.oy) * (y - q.oy) > 32.0 * 32.0;
                        if q.state != state::CHASE || q.target != p || moved {
                            (q.state, q.target, q.since, q.ox, q.oy) = (state::CHASE, p, tick, x, y);
                            order = Some(MoveOrder::move_to(e, x, y, groups.of(x, y)));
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
                order = Some(MoveOrder::move_to(e, hx, hy, groups.of(hx, hy)));
            }
        }
        if let Some(order) = order {
            emit(&order);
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
    /// The rows of cells that hold any, ascending: a search finds its rows
    /// here and reads `seen` only where they reach it.
    rows: Vec<CellRow>,
}

/// One allyteam's row of cells: its run in [`Near::seen`].
struct CellRow {
    /// [`Near::key`] without the column.
    row: u64,
    start: usize,
    end: usize,
    /// The keys of its first and last cell.
    first: u64,
    last: u64,
}

impl<'a> Near<'a> {
    fn new(seen: &'a [Seen]) -> Self {
        let mut rows = Vec::new();
        let mut start = 0;
        while let Some(p) = seen.get(start) {
            let row = p.key >> 20;
            let end = start + seen[start..].partition_point(|p| p.key >> 20 == row);
            rows.push(CellRow {
                row,
                start,
                end,
                first: p.key,
                last: seen[end - 1].key,
            });
            start = end;
        }
        Near { seen, rows }
    }

    fn cell(v: f32) -> u32 {
        // Offset so that the order of cells is the order of coordinates
        // (20 bits: ±33,000 km).
        ((ae_sdk::math::floor(v / NEAR_CELL) as i32).wrapping_add(1 << 19) as u32) & 0xF_FFFF
    }

    fn key(ally: u32, cx: u32, cy: u32) -> u64 {
        (ally as u64) << 40 | (cy as u64) << 20 | cx as u64
    }

    /// The nearest `Presence` of another allyteam than `me` within `r` of
    /// `(x, y)` that `skip` does not pass over, with its squared distance.
    fn nearest_enemy(&self, me: u32, x: f32, y: f32, r: f32, skip: impl Fn(&Seen) -> bool) -> Option<(f32, Seen)> {
        // (squared distance, seq, index).
        let mut best: Option<(f32, u32, usize)> = None;
        self.enemies(me, x, y, r, |d2, at| {
            let p = &self.seen[at];
            // Of equals, the first `scan` emitted.
            if best.is_none_or(|(bd, bseq, _)| d2 < bd || (d2 == bd && p.seq < bseq)) && !skip(p) {
                best = Some((d2, p.seq, at));
            }
        });
        best.map(|(d2, _, at)| (d2, self.seen[at]))
    }

    /// [`Self::nearest_enemy`] that `doomed` does not pass over either; with
    /// none, the nearest that `skip` alone does not.
    fn nearest_spared(
        &self,
        me: u32,
        x: f32,
        y: f32,
        r: f32,
        skip: impl Fn(&Seen) -> bool,
        doomed: impl Fn(&Seen) -> bool,
    ) -> Option<Seen> {
        // (squared distance, seq, index): the nearest, and the nearest not
        // doomed, which is never nearer.
        let (mut any, mut spared): (Option<(f32, u32, usize)>, Option<(f32, u32, usize)>) = (None, None);
        self.enemies(me, x, y, r, |d2, at| {
            let p = &self.seen[at];
            let nearer =
                |b: Option<(f32, u32, usize)>| b.is_none_or(|(bd, bseq, _)| d2 < bd || (d2 == bd && p.seq < bseq));
            if !nearer(spared) || skip(p) {
                return;
            }
            if nearer(any) {
                any = Some((d2, p.seq, at));
            }
            if !doomed(p) {
                spared = Some((d2, p.seq, at));
            }
        });
        spared.or(any).map(|(.., at)| self.seen[at])
    }

    /// Look number `turn` of a slot at the enemies within `r` that `skip`
    /// does not pass over: [`PROBES`] of them, nearest first; with more, the
    /// next ones each turn, and round again.
    fn look(&self, me: u32, x: f32, y: f32, r: f32, turn: u64, skip: impl Fn(&Seen) -> bool) -> Vec<Seen> {
        let mut all: Vec<(f32, u32, usize)> = Vec::new();
        self.enemies(me, x, y, r, |d2, at| {
            if !skip(&self.seen[at]) {
                all.push((d2, self.seen[at].seq, at));
            }
        });
        all.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let turns = all.len().div_ceil(PROBES).max(1);
        let from = (turn % turns as u64) as usize * PROBES;
        all.iter().skip(from).take(PROBES).map(|k| self.seen[k.2]).collect()
    }

    /// `e`, an enemy of allyteam `me` that stands at `(x, y)` this tick.
    fn find(&self, me: u32, e: Entity, x: f32, y: f32) -> Option<&Seen> {
        (0..ALLIES).filter(|&a| a != me).find_map(|ally| {
            let (cx, cy) = (Self::cell(x), Self::cell(y));
            self.runs(ally, (cx, cx), (cy, cy))
                .flat_map(|(run, key)| self.seen[run].iter().take_while(move |p| p.key == key))
                .find(|p| p.entity == e)
        })
    }

    /// The enemy shots that can be shot down within `r` of `at` (its `up`
    /// counts) and that those on their way will not shoot down: `held` first,
    /// while it is one, then the nearest, at most [`PROBES`].
    fn shots(&self, me: u32, at: [f32; 3], r: f32, held: Entity) -> Vec<Seen> {
        let mut all: Vec<(bool, f32, u32, usize)> = Vec::new();
        for ally in (0..ALLIES).filter(|&a| a != me) {
            self.of_side(ALLIES + ally, at[0], at[2], r, |d2, k| {
                let p = &self.seen[k];
                let d2 = d2 + (p.up - at[1]) * (p.up - at[1]);
                if d2 <= r * r && p.due < 1.0 {
                    all.push((p.entity != held, d2, p.seq, k));
                }
            });
        }
        all.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)).then(a.2.cmp(&b.2)));
        all.iter().take(PROBES).map(|k| self.seen[k.3]).collect()
    }

    /// Every `Presence` of another allyteam than `me` within `r` of
    /// `(x, y)`: its squared distance and its index.
    fn enemies(&self, me: u32, x: f32, y: f32, r: f32, mut found: impl FnMut(f32, usize)) {
        for ally in (0..ALLIES).filter(|&a| a != me) {
            self.of_side(ally, x, y, r, &mut found);
        }
    }

    /// The rows of `ally` from `y0` to `y1` that reach the columns `x0` to
    /// `x1`: where in `seen` each goes on from `x0`, to the row's end, and
    /// the key of its cell at `x1`, the last to take.
    fn runs(&self, ally: u32, (x0, x1): (u32, u32), (y0, y1): (u32, u32)) -> impl Iterator<Item = (Range<usize>, u64)> {
        let (top, bottom) = (Self::key(ally, 0, y0) >> 20, Self::key(ally, 0, y1) >> 20);
        let at = self.rows.partition_point(|r| r.row < top);
        let rows = self.rows[at..].iter().take_while(move |r| r.row <= bottom);
        rows.filter_map(move |r| {
            let (lo, hi) = (r.row << 20 | x0 as u64, r.row << 20 | x1 as u64);
            if r.last < lo || r.first > hi {
                return None;
            }
            let skipped = match r.first >= lo {
                true => 0,
                false => self.seen[r.start..r.end].partition_point(|p| p.key < lo),
            };
            Some((r.start + skipped..r.end, hi))
        })
    }

    /// Every `Presence` with `ally` within `r` of `(x, y)`.
    fn of_side(&self, ally: u32, x: f32, y: f32, r: f32, mut found: impl FnMut(f32, usize)) {
        // Padded: a point the distance test takes is always in a cell
        // searched, whatever the rounding.
        let pad = r * 1.001 + 0.01;
        let (x0, x1) = (Self::cell(x - pad), Self::cell(x + pad));
        let (y0, y1) = (Self::cell(y - pad), Self::cell(y + pad));
        for (run, hi) in self.runs(ally, (x0, x1), (y0, y1)) {
            let from = run.start;
            for (at, p) in self.seen[run].iter().enumerate() {
                if p.key > hi {
                    break;
                }
                let (dx, dy) = (p.x - x, p.y - y);
                let d2 = dx * dx + dy * dy;
                if d2 <= r * r {
                    found(d2, from + at);
                }
            }
        }
    }
}

#[system(
    read(Team, Position, Body, Health, Ground),
    get(NavAgent),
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
            // Asked only where a weapon picks by it.
            domain: match data::tables().picky {
                true => flight::domain_of(
                    positions[i].x,
                    positions[i].y,
                    grounds[i].y,
                    bodies[i].radius,
                    floats(run, ids[i]),
                ),
                false => domain::GROUND,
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
    // By target; a stable sort, so each one's are added in event order.
    let mut due: Vec<Incoming> = run.events::<Incoming>().to_vec();
    due.sort_by_key(|d| d.target.0);
    let due_of = |p: &Presence| {
        let from = due.partition_point(|d| d.target.0 < p.entity.0);
        let (due, sure) = due[from..]
            .iter()
            .take_while(|d| d.target == p.entity)
            .fold((0.0, 0.0), |(due, sure), d| (due + d.damage, sure + d.sure));
        let hp = p.hp.max(1) as f32;
        (due / hp, sure / hp)
    };
    let mut order: Vec<(u64, u32)> = seen
        .iter()
        .enumerate()
        .map(|(k, p)| (Near::key(p.ally, Near::cell(p.x), Near::cell(p.y)), k as u32))
        .collect();
    radix_sort(&mut order);
    let mut sorted = Vec::with_capacity(order.len());
    for (key, k) in order {
        let p = seen[k as usize];
        let (due, sure) = due_of(&p);
        sorted.push(Seen {
            key,
            entity: p.entity,
            ally: p.ally,
            radius: p.radius,
            x: p.x,
            y: p.y,
            seq: k,
            due,
            up: p.up,
            domain: p.domain,
            sure,
            reserved: 0,
        });
    }
    emit_all(&sorted);
}

/// Sort `(key, index)` pairs given in index order by key, then index: a
/// stable sort by key, a byte at a time from the lowest, skipping bytes
/// every key shares (the order `sort_unstable` gives the pairs, in a
/// fraction of the time).
fn radix_sort(pairs: &mut Vec<(u64, u32)>) {
    let n = pairs.len();
    if n < 2 {
        return;
    }
    let mut counts = [[0u32; 256]; 8];
    for &(key, _) in pairs.iter() {
        for (byte, c) in counts.iter_mut().enumerate() {
            c[(key >> (8 * byte)) as usize & 0xFF] += 1;
        }
    }
    let mut tmp = vec![(0u64, 0u32); n];
    for (byte, c) in counts.iter_mut().enumerate() {
        let shift = 8 * byte;
        if c[(pairs[0].0 >> shift) as usize & 0xFF] as usize == n {
            continue;
        }
        let mut at = 0;
        for slot in c.iter_mut() {
            (*slot, at) = (at, at + *slot);
        }
        for &pair in pairs.iter() {
            let d = (pair.0 >> shift) as usize & 0xFF;
            tmp[c[d] as usize] = pair;
            c[d] += 1;
        }
        std::mem::swap(pairs, &mut tmp);
    }
}

/// The model's clips and bones the game uses: the Fox's, a mech's
/// (Quaternius' mech rig: `Body`, `Torso`, `Chest`, `Neck`, `Head`, arms)
/// or a monster's (the rig of Quaternius' Ultimate Monsters: `Body`,
/// `Abdomen`, `Torso`, `Neck`, `Head`, arms with fingers).
#[derive(Clone, Copy)]
pub struct Names {
    /// The idle clip (`Survey`, `Idle`).
    survey: u16,
    run: u16,
    /// Played over the gait when the unit fires (0: none, the head kicks).
    shoot: u16,
    /// Played once when it dies (0: none, it falls on its side).
    death: u16,
    head: u16,
    neck: u16,
    /// The chest: the aim's origin and the target's aim point.
    spine2: u16,
    spine: u16,
    root: u16,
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
    if let Some(survey) = clip("Survey") {
        return Some(Names {
            survey,
            run: clip("Run")?,
            shoot: 0,
            death: 0,
            head: bone("b_Head_05")?,
            neck: bone("b_Neck_04")?,
            spine2: bone("b_Spine02_03")?,
            spine: bone("b_Spine01_02")?,
            root: bone("b_Root_00")?,
            arm: None,
            run_per_metre: RUN_PER_METRE,
        });
    }
    // A mech's chest is `Chest` over `Torso`; a monster's `Torso` over
    // `Abdomen`.
    let (spine2, spine) = match bone("Chest") {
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
        survey: clip("Idle")?,
        run: clip("Run")?,
        shoot: clip("Shoot").unwrap_or(0),
        death: clip("Death").unwrap_or(0),
        head: bone("Head")?,
        neck: bone("Neck")?,
        spine2,
        spine,
        root: bone("Body")?,
        arm,
        run_per_metre: MECH_GAITS
            .iter()
            .chain(&MONSTER_GAITS)
            .find(|(name, _)| anim::model_id(name) == model)
            .map_or(RUN_PER_METRE, |&(_, g)| g),
    })
}

impl Names {
    /// The bones the aim turns, in order: the chest about up, then each
    /// of the rest to point along the aim.
    fn chain(&self) -> ([u16; 3], usize) {
        match self.arm {
            Some(a) => ([self.spine2, a.upper, 0], 2),
            None => ([self.spine2, self.neck, self.head], 3),
        }
    }

    /// The bone that points along the aim, and where it points at rest:
    /// the upper arm (along the arm) or the head (forward).
    fn muzzle(&self) -> (u16, Axis) {
        match self.arm {
            Some(a) => (a.upper, a.pointing),
            None => (self.head, Axis::FORWARD),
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
/// its body has settled.
#[system(
    read(Position, Body, Arms, Layers, Ground, Upright),
    write(Orientation, Weapons, Callins),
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
        if speed2 > STAND_BELOW * STAND_BELOW {
            (heading, turned) = turn_toward(heading, b.vx, b.vy, TURN_RATE * DT);
        } else if aiming {
            (heading, turned) = turn_toward(heading, at[0] - p.x, at[2] - p.y, TURN_RATE * DT);
        }
        *o = stood(heading, &grounds[i], upright[i].u);
        let l = &layers[i];
        let Some(n) = cache.of(l.model) else { continue };
        let anim = Animator::new(ids[i], run.tick());
        let (layer, clip) = gait(l);
        let running = clip == n.run;
        let pace = ae_sdk::math::sqrt(speed2) * n.run_per_metre / b.radius;
        if !running && speed2 > RUN_FROM * RUN_FROM {
            crossfade(&anim, l, n.run, 200).speed(pace);
        } else if (running && speed2 < STAND_BELOW * STAND_BELOW) || clip == 0 {
            let _ = crossfade(&anim, l, n.survey, 300);
        } else if running && (l.layer[layer].speed - pace).abs() > PACE_SLACK * pace {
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
/// an aim since it last gave them to the clips ([`relax`]). Before, the sim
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
/// the one its unit is told to attack ([`command::ATTACK_UNIT`]) while it is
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
/// The slot's target point ([`aim_point`]) is on the target's own axis at
/// its chest's height, so inside its volume however it leans, or above the
/// water where its chest is under it (taken again on those ticks and on any
/// the slot may fire in, so a shot's point is the target's as it fires). A game system
/// may overwrite the targets after it.
#[system(
    read(Team, Position, Body, Layers, Orientation, Ground, Stance, Attacked, Engage, Queue),
    write(Arms, Weapons, Callins),
    get(Position, Body, Layers, Orientation, Ground, Dying, BoneId, BoneAnim),
    reads_events(Seen, Flying),
    without(Dying)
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
    for i in run.rows() {
        let (me, at, b, a) = (teams[i].ally, positions[i], bodies[i], &mut arms[i]);
        // The slots asked to aim, at a new target or in their turn.
        let mut asked = [false; ae_sdk::weapons::SLOTS];
        for s in 0..(a.count as usize).min(ae_sdk::weapons::SLOTS) {
            let r = data::reach(a, s);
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
            {
                a.give_up(s, tick + data::ticks(GIVE_UP_FOR));
                lose(a, s, &mut posts[i]);
            }
            let w = data::weapon(a.weapon[s]);
            // Above its own axis (it may turn to fire) at the height it aims
            // from: the muzzle lies on that line once it is aimed, not while
            // the arm is at rest.
            let aim_from = weapons[i].aim_from[s];
            let eye = || {
                let (l, o) = (&layers[i], &orientations[i]);
                let from = bone_world(ids[i], l.model, aim_from, tick, &at, &b, o, &grounds[i]);
                [at.x, from.pos[1], at.y]
            };
            // A shot to shoot down comes first: the nearest in the open, and
            // that its own can meet if they fly.
            if w.targets & domain::PROJECTILE != 0 && stances[i].fire != Stance::HOLD {
                let held = match a.at_shot(s) {
                    true => a.target[s],
                    false => Entity(0),
                };
                let mid = [at.x, grounds[i].y + b.radius, at.y];
                let mut seen = near.shots(me, mid, r, held);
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
                    let rays: Vec<Ray> = seen
                        .iter()
                        .map(|p| Ray {
                            from,
                            to: [p.x, p.up, p.y],
                            skip: ids[i],
                            flags: collide::GROUND | (w.collide & w.line() & stops),
                            ally: me,
                        })
                        .collect();
                    let mut hits = vec![RayHit::default(); rays.len()];
                    if !rays.is_empty() {
                        ae_sdk::spatial::rays(&rays, &mut hits);
                    }
                    let mut hits = hits.iter();
                    seen.retain(|_| hits.next().is_some_and(|h| h.kind == HIT_NONE));
                }
                if let Some(p) = seen.first() {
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
                let there = w.targets & domain::DEFAULT == domain::DEFAULT
                    || near.find(me, entity, p.x, p.y).is_some_and(|p| fits(p.domain));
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
            let told = (q.len > 0 && q.kind[0] == command::ATTACK_UNIT)
                .then_some(q.units[0])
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
            let dips = w.collide & w.line() & collide::WATER != 0;
            let chest = aim_point(run, &mut cache, &p, tick, || dips.then(|| from()[1]));
            a.set_object(s, p.entity, chest);
            if new {
                a.arc[s] = arc::LOW;
            }
            if !ask {
                continue;
            }
            let d = sub3(chest, from());
            // A flying shot leaves where it will meet the target from.
            let launch = w.flight.as_ref().and_then(|f| {
                let high = takes_high(f, a.arc[s]);
                departure(f, d, drift(run, p.entity, f.lead), high)
            });
            let w = &mut weapons[i];
            w.ask(s, launch.map_or(d, |(_, l)| l.vel));
            asked[s] = true;
            if s == 0 {
                posts[i].post(callin::AIM);
            } else {
                // The other slots turn on their own, like turrets (until
                // weapons have arcs): aimed when asked, with no callin to
                // wake the script.
                w.set_aimed(s, w.asked[s]);
            }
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
    let dips = w.collide & w.line() & collide::WATER != 0;
    let lines: Vec<Ray> = picks
        .iter()
        .map(|p| Ray {
            from: eye,
            to: aim_point(run, cache, p, tick, || dips.then_some(eye[1])),
            skip: who,
            flags: w.collide & w.line() & (!collide::UNITS | w.avoid),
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
    fn blocked(&self, run: &Run, k: usize, avoid: u32) -> Option<u32> {
        match self.first(k) {
            Some((ray, h, last)) => blocks(run, ray, h, last, avoid),
            None => Some(blocked::REACH),
        }
    }
}

/// Where a shot at `p` aims: on the axis the target stands along (up, as its
/// `Orientation` tilts it) at its chest's height, so inside its volume; half
/// its radius up without a model. From above the water (`above`, asked only
/// for a target in water: the shooter's height, for a weapon whose shots
/// the water stops) at a target
/// whose chest is under the surface but whose volume reaches out of it, half
/// way up what is out. The water is the map's as it starts ([`site`]).
fn aim_point(run: &Run, cache: &mut NameCache, p: &Pick, tick: u64, above: impl Fn() -> Option<f32>) -> [f32; 3] {
    let ground = run.get_of::<Ground>(p.entity).unwrap_or_default();
    let base = [p.x, ground.y, p.y];
    // `top`: how far its volume reaches up that axis ([`fit_volumes`]).
    let (mut up, mut height, mut top) = ([0.0, 1.0, 0.0], p.radius * 0.5, 2.0 * p.radius);
    if let (Some(l), Some(tp), Some(tb), Some(to)) = (
        run.get_of::<Layers>(p.entity),
        run.get_of::<Position>(p.entity),
        run.get_of::<Body>(p.entity),
        run.get_of::<Orientation>(p.entity),
    ) && let Some(n) = cache.of(l.model)
    {
        let chest = bone_world(p.entity, l.model, n.spine2, tick, &tp, &tb, &to, &ground).pos;
        up = to.to_world(up);
        height = dot3(sub3(chest, base), up);
        if let Some(m) = anim::model_info(l.model).filter(|m| m.footprint > 0.0) {
            top = m.stance_max[1] * p.radius / m.footprint;
        }
    }
    let cell = |v: f32| ae_sdk::math::floor(v / CELL_SIZE) as i32;
    let (cx, cy) = (cell(p.x), cell(p.y));
    if start_water(cx, cy) > 0 {
        let surface = start_ground(cx, cy) as f32 / 10.0;
        let top = base[1] + top * up[1];
        if base[1] + up[1] * height < surface + WADE
            && top > surface + 2.0 * WADE
            && above().is_some_and(|from| from > surface)
        {
            height = ((surface + top) * 0.5 - base[1]) / up[1];
        }
    }
    [
        base[0] + up[0] * height,
        base[1] + up[1] * height,
        base[2] + up[2] * height,
    ]
}

/// How far out of the water a target's aim point must be, metres, to be
/// shot at from above it.
const WADE: f32 = 0.1;

/// Every unit's script and, once it is killed, its death.
#[system(
    read(Position, Body, Orientation, Layers, Death, Arms),
    write(Script, Callins, Weapons),
    get(BoneId, BoneAnim),
    emits(AnimCmd)
)]
fn scripts(run: &Run) {
    script::resume_with_death(run, unit, death, CAP_MS);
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
    get(Position, Ground, Body, Team, NavAgent, BoneId, BoneAnim, ShotMotion),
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
            // A shot it is to shoot down: along rays always hit, else met by
            // one that flies to it.
            let at_shot = w.targets & domain::PROJECTILE != 0
                && x.direct != Entity(0)
                && run.get_of::<ShotMotion>(x.direct).is_some();
            if at_shot {
                x.flags |= collide::PROJECTILE;
                // Where it is: it has moved since `acquire`.
                x.point = run.get_of::<ShotMotion>(x.direct).map_or(x.point, |m| m.pos);
            }
            let physical = !w.target_only && !(at_shot && w.flight.is_none());
            let muzzle = (w.fire.is_some() || w.trace.is_some() || physical).then(|| {
                muzzle(
                    &mut cache,
                    ids[i],
                    layers[i].model,
                    aimed[i].fire_from[s],
                    tick,
                    &positions[i],
                    &bodies[i],
                    &orientations[i],
                    &run.get_of::<Ground>(ids[i]).unwrap_or_default(),
                )
            });
            // A point at the muzzle has no line: hit as `target_only`.
            let line = muzzle.as_ref().map_or([0.0; 3], |m| sub3(x.point, m.world));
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
                seen: x.point,
                end: x.point,
                avoid: w.avoid,
                line: w.line(),
                medium: w.phases.first().filter(|_| w.dives()).map(|p| p.medium),
                flight: w.flight.as_ref().filter(|_| physical),
                high: w.flight.as_ref().is_some_and(|f| takes_high(f, a.arc[s])),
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
        from: f.muzzle.as_ref().expect("a physical shot has a muzzle").world,
        to,
        skip: f.x.owner,
        flags: flags & collide::ALL,
        ally: f.x.ally,
    };
    aim_ahead(run, &mut shots, |f| f.high);
    let mut lines = Paths::default();
    for f in shots.iter().filter(|f| f.physical) {
        lines.add_shot(f, &rays_of(f, f.x.point, f.x.flags & f.line), f.high);
    }
    lines.cast();
    let mut whys: Vec<Option<u32>> = shots
        .iter()
        .filter(|f| f.physical)
        .enumerate()
        .map(|(k, f)| {
            let from = f.muzzle.as_ref().expect("a physical shot has a muzzle").world;
            match f.medium {
                Some(m) if flight::submerged(from) != (m == data::Medium::Water) => Some(blocked::WATER),
                _ => lines.blocked(run, k, f.avoid),
            }
        })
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
            paths.add_shot(&f, &rays_of(&f, f.x.point, f.x.flags & f.line), true);
            l.1 = f;
        }
        paths.cast();
        for (n, (k, f)) in lobs.into_iter().enumerate() {
            if paths.blocked(run, n, f.avoid).is_none() {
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
        if waited >= patience {
            a.give_up(s, tick + data::ticks(GIVE_UP_FOR));
            lose(a, s, &mut posts[i]);
            continue;
        }
        // Attacking, or with no orders: at will, on its leash.
        let attacking = q.len > 0
            && g.mode != Engage::NONE
            && match q.kind[0] {
                command::ATTACK => true,
                // Not for what it shoots at on its way.
                command::ATTACK_UNIT => a.target[0] == q.units[0],
                _ => false,
            };
        let idle = q.len == 0 && stances[i].fire == Stance::AT_WILL && g.leash > 0.0;
        let looks = !going && (k.searched == 0 || tick >= k.searched + data::ticks(SEARCH_EVERY));
        if s == 0
            && why != blocked::WATER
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
                rise: f.muzzle.as_ref().expect("a physical shot has a muzzle").rise,
                range: f.range,
                avoid: f.avoid,
                afloat: floats(run, ids[i]),
                // From elsewhere every place is new.
                tried: match dx * dx + dy * dy <= CELL_SIZE * CELL_SIZE {
                    true => k.tried,
                    false => 0,
                },
                flight: f.flight,
                high: f.high,
                // Each place throws from where it is.
                line: match f.flight {
                    Some(flight) if flight.throw > 0.0 => rays_of(f, f.seen, f.x.flags & f.line),
                    _ => rays_of(f, f.x.point, f.x.flags & f.line),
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
        let from = f.muzzle.as_ref().expect("a physical shot has a muzzle").world;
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
            // A straight one ends at its range.
            f.life = length / speed;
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
            HIT_GROUND | HIT_WATER => {
                // Just short of the surface, on the side the shot came from.
                let d = sub3(ray.to, ray.from);
                let k = SURFACE_BACKOFF / ae_sdk::math::sqrt(dot3(d, d));
                f.x.direct = Entity(0);
                f.x.point = [h.point[0] - d[0] * k, h.point[1] - d[1] * k, h.point[2] - d[2] * k];
                if h.kind == HIT_GROUND {
                    outcome::GROUND
                } else {
                    outcome::WATER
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
        if let (Some(beam), Some(m)) = (f.beam, &f.muzzle) {
            f.outcome = outcome::BEAM;
            starts = a.beam(s, tick, beam.duration);
            if starts {
                spawn_beam(&f.x, m.world, a.damage[s], tick);
            }
        } else if let (Some(flight), Some(l)) = (f.flight, &f.launch) {
            let x = &f.x;
            let w = data::weapon(x.weapon);
            let pos = f.muzzle.as_ref().expect("a physical shot has a muzzle").world;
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
                ..Shot::default()
            };
            flight::enter(&mut shot, w, 0, tick, pos, l.vel[1]);
            let first = &w.phases[0];
            if w.phases.len() == 1 && first.turn_rate == 0.0 && first.time == 0 {
                shot.ends = match flight.gravity > 0.0 {
                    true => shot.ends.min(tick + data::ticks(2.0 * l.time + 600.0) + 1),
                    false => tick + data::ticks(f.life) + 1,
                };
            }
            Spawn::new()
                .with(&shot)
                .with(&ShotMotion { pos, vel: l.vel })
                .with(&ShotLook {
                    launch: w.fire.unwrap_or(u32::MAX),
                })
                .submit();
        } else if f.outcome != outcome::LOST {
            go_off(run, &mut f.x);
        }
        a.cooldown[s] = f.reload;
        a.shots[s] = a.shots[s].wrapping_add(1);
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
        if let (Some(effect), Some(m)) = (f.effect, &f.muzzle) {
            let r = bodies[i].radius;
            let local = fx::local(&positions[i], &orientations[i], m.pos);
            // The slot in the effect's high bits, so slots firing the same
            // effect from one bone differ (slot 0 as before).
            let seed = fx::seed(ids[i], tick, effect as u64 | (s as u64) << 32, m.bone);
            effect::spawn(
                tick,
                effect,
                effect::At {
                    dir: m.dir,
                    to: f.x.direct,
                    ..effect::At::new(m.pos, r, seed).on(ids[i], local)
                },
            );
        }
        if let (Some(trace), Some(m)) = (f.trace, &f.muzzle) {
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
    // A hit on a unit takes the medium the unit stands in (at its ground: a
    // ship on the surface, a walker on the bed), not the height of its chest;
    // one on a shot, where that was.
    let y = match run.get_of::<Position>(x.direct) {
        Some(_) => at.ground,
        None => x.point[1],
    };
    x.medium = match x.hit {
        // The ground and the water a ray met are the map's as they stand, not
        // `site`'s: what it hit says where it went off.
        HIT_WATER => medium::WATER,
        HIT_GROUND if at.surface.is_some_and(|s| y < s) => medium::UNDERWATER,
        HIT_GROUND => medium::GROUND,
        _ => medium::of(y, at.ground, at.surface, x.radius),
    };
    emit(x);
}

/// Solve the launches of those of `shots` that fly: at where their target
/// will be. How far it will have climbed by then is the ground's to say: one
/// ray down where each is expected, for all in one call.
fn aim_ahead(run: &Run, shots: &mut [Firing], high: impl Fn(&Firing) -> bool) {
    let from = |f: &Firing| f.muzzle.as_ref().expect("a physical shot has a muzzle").world;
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
        if at_shot || flight.climbs || flight.throw > 0.0 {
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
    let pointing = cache.of(model).map_or(Axis::FORWARD, |n| n.muzzle().1);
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
    muzzle: Option<Muzzle>,
    /// Along rays (not `target_only`, and the point is off the muzzle).
    physical: bool,
    /// At a shot, not a unit.
    at_shot: bool,
    /// The weapon's `avoid` mask.
    avoid: u32,
    /// Its [`data::WeaponDef::line`].
    line: u32,
    /// For a weapon whose shots enter or leave the water: where its muzzle
    /// must be.
    medium: Option<data::Medium>,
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
/// unit, or the ground or the water more than [`LOF_SLACK`] before the
/// point. An enemy in the way is as good a target.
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

/// [`blocks`], of the ground and the water alone. `last`: `ray` ends at the
/// point; on an earlier piece of an arc they are in the way wherever they are
/// met.
fn stops(ray: &Ray, h: &RayHit, last: bool) -> Option<u32> {
    match h.kind {
        HIT_GROUND | HIT_WATER => {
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
    /// It stands on the water's surface, not on the bed
    /// ([`MovementClass::on_surface`]).
    afloat: bool,
    /// The places not to look at ([`Seek::tried`]).
    tried: u32,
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
            flags: match seekers[n].afloat {
                true => collide::GROUND | collide::WATER,
                false => collide::GROUND,
            },
            ..seekers[n].line
        })
        .collect();
    let mut grounds = vec![RayHit::default(); down.len()];
    if !down.is_empty() {
        ae_sdk::spatial::rays(&down, &mut grounds);
    }
    // Off the map there is no ground.
    let mut k = 0;
    places.retain(|_| {
        k += 1;
        grounds[k - 1].kind != HIT_NONE
    });
    grounds.retain(|g| g.kind != HIT_NONE);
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
    // Per seeker, the least by (a fallback, distance), the first of equals.
    let mut best: Vec<Option<(bool, f32, u32, [f32; 2])>> = vec![None; seekers.len()];
    for (k, &(n, p, bit)) in places.iter().enumerate() {
        let fallback = bit == FALLBACK;
        if !fallback && lines.blocked(run, k, seekers[n].avoid).is_some() {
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
/// none (or one gone), the map's starting ground and water at its point's
/// cell (off the map, the nearest cell on it). The calling system declares `get(Position, Ground)`. The water is
/// the map's as it starts until the sim can ask for the ground as it
/// stands.
pub fn site(run: &Run, x: &Explosion) -> Site {
    let cell = |v: f32| ae_sdk::math::floor(v / CELL_SIZE) as i32;
    let on = match x.direct {
        Entity(0) => None,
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
    get(Script, Death, Layers, Orientation, Dying, BoneId, BoneAnim, Position),
    reads_events(Explosion)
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
        reach.hits(ids[i], teams[i].ally, [p.x, grounds[i].y + r, p.y], r, &mut hits);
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
/// one with a crater that met dry ground, or that met no surface and whose
/// point is within the crater's radius of the ground, on dry ground
/// ([`site`]), digs it ([`impact_crater`]), for
/// `host(ground)` to commit next tick, as [`craters`]' are.
#[system(get(Position, Ground), reads_events(Explosion), emits(TerrainCrater))]
fn blasts(run: &Run) {
    let tick = run.tick();
    let percent = crater_percent(run.param2());
    for (k, x) in run.events::<Explosion>().iter().enumerate() {
        if x.handled != 0 {
            continue;
        }
        let blast = &data::weapon(x.weapon).explosion;
        let effect = ((x.direct == Entity(0) || x.radius > 0.0) && beam_shows(x.beam, BEAM_SHOWN))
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
                (medium::UNDERWATER, Some(s)) => (0.0, s - x.point[1]),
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
                    ..effect::At::new([x.point[0], height, x.point[2]], x.radius.max(1.0), seed)
                },
            );
        }
        let digs = |c: &data::CraterDef| match x.hit {
            HIT_GROUND => x.medium == medium::GROUND,
            HIT_WATER => false,
            _ => at.surface.is_none() && x.point[1] - at.ground <= c.radius,
        };
        // A beam's is `beams`' to dig.
        if let Some(c) = blast.crater.filter(|c| x.beam == 0 && digs(c)) {
            emit(&impact_crater(&c, x.point[0], x.point[2], percent));
        }
    }
}

/// An explosion's crater `c` at `(x, y)`, its depth and rim times `percent`
/// / 100, within `TerrainCrater`'s ranges as [`crater`]'s.
pub fn impact_crater(c: &data::CraterDef, x: f32, y: f32, percent: u32) -> TerrainCrater {
    let scale = percent as f32 / 100.0;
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

/// `unit`'s death weapon (`death`, a [`Death::weapon`]) fires where it
/// dies: its explosion's ground effect at `pos`, sized by the unit's
/// `radius`.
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

/// The [`crater`]s of the units killed in the previous tick (a kill's
/// `Dying` is there from the next tick, so each kill digs once). Nav
/// gathers them into its repairs (`ae_services::nav::REPAIR_EVERY_MS`).
#[system(serial, read(Dying, Position, Body), emits(TerrainCrater))]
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
    let model = u.get::<Layers>().model;
    names(model).unwrap_or_else(|| panic!("model {model:#x} lacks a clip or bone the script uses (see `names`)"))
}

/// `wait`, or the first callin of [`WAKE`] (its bits; 0: `wait` ended, as
/// it did or not).
async fn or_callin<T>(u: Unit, wait: impl Future<Output = T>) -> u32 {
    match race(wait, u.callin(WAKE)).await {
        Either::Left(_) => 0,
        Either::Right(k) => k,
    }
}

/// How long a bone the script gives back to the clips fades over, ms.
const RELEASE_MS: u32 = 200;
/// How often a gun with no target looks whether its beam has gone off, ms.
const BEAM_WAIT_MS: u32 = 100;

/// `dir` (in the unit's frame) as `bone` sees it ([`anim::dir_in`]).
fn dir_in(u: Unit, bone: u16, dir: [f32; 3]) -> [f32; 3] {
    anim::dir_in(u.entity(), u.get::<Layers>().model, bone, u.tick(), dir)
}

/// A unit's script (the gait is `face`'s): it aims weapon 0 when asked,
/// recoils when it fires, flinches when hit while not aiming, and gives
/// its aim bones back to the clips when its target is lost. Its other
/// weapons turn on their own, like turrets (`acquire` answers them), once the
/// gun is up; with nothing for weapon 0 it is asked to point at theirs.
async fn unit(u: Unit) {
    let n = names_of(u);
    // Aimed from the chest (a stable origin), fired from the head or the
    // gun arm's palm (the muzzle): the head's forward, or the upper arm,
    // follows the chest-to-target line. The other weapons from the same
    // bones.
    u.update(|w: &mut Weapons| {
        w.aim_from = [n.spine2; ae_sdk::aim::WEAPONS];
        w.fire_from = [n.arm.map_or(n.head, |a| a.palm); ae_sdk::aim::WEAPONS];
    });
    let mut next = 0;
    loop {
        let c = match core::mem::take(&mut next) {
            0 => u.callin(WAKE).await,
            c => c,
        };
        if c & callin::FIRED != 0 {
            if n.shoot != 0 {
                // The recoil, added over the gait (an arm the aim holds
                // keeps its aim).
                let _ = u.anim().play(SHOOT_LAYER, n.shoot).additive().once();
            } else {
                // The kick: the head up and back; the next aim turns it again.
                u.anim()
                    .turn_by(n.head, Axis::RIGHT, deg(-6.0), deg(720.0))
                    .ramp(deg(3600.0));
            }
        }
        if c & callin::HIT != 0 && !anim::is_custom(u.entity(), n.spine2) {
            next |= flinch(u, n).await;
        }
        if c & LOST != 0 {
            // Its beam is still on: the gun stays up till it goes off.
            // (Asked before the match: else a copy of `Arms` stays in every
            // script's slot over the waits.)
            let on = u.get::<Arms>().beam_was_on(0, u.tick());
            next |= match on {
                true => match or_callin(u, u.sleep(BEAM_WAIT_MS)).await {
                    k if k & callin::AIM != 0 => k,
                    k => k | LOST,
                },
                false => relax(u, n).await,
            };
        }
        if u.get::<Weapons>().wants_aim(0) {
            // A request the head already points along (a re-ask at the same
            // target, `acquire`'s every `AIM_EVERY` ticks) is answered as
            // is; only one it does not turns the chain.
            if on_target(u, n) {
                u.update(|w: &mut Weapons| w.set_aimed(0, w.asked[0]));
            } else {
                next |= aim(u, n).await;
            }
        }
    }
}

/// The muzzle bone ([`Names::muzzle`]) points within [`AIM_COS`] of
/// weapon 0's last request.
fn on_target(u: Unit, n: Names) -> bool {
    let (bone, pointing) = n.muzzle();
    let f = bone_world(
        u.entity(),
        u.get::<Layers>().model,
        bone,
        u.tick(),
        &u.get::<Position>(),
        &u.get::<Body>(),
        &u.get::<Orientation>(),
        // Only the direction is used: no height needed.
        &Ground::default(),
    )
    .dir(pointing);
    let d = u.get::<Weapons>().dir(0);
    f[0] * d[0] + f[1] * d[1] + f[2] * d[2] >= AIM_COS
}

/// The head jerked up and back, then given back to the clips.
async fn flinch(u: Unit, n: Names) -> u32 {
    u.anim()
        .turn_by(n.head, Axis::RIGHT, deg(-15.0), deg(720.0))
        .ramp(deg(3600.0));
    let k = or_callin(u, u.turned(n.head)).await;
    if k != 0 {
        return k;
    }
    u.anim()
        .turn_by(n.head, Axis::RIGHT, deg(15.0), deg(240.0))
        .ramp(deg(1200.0));
    let k = or_callin(u, u.turned(n.head)).await;
    if k == 0 {
        u.anim().release(n.head, RELEASE_MS);
    }
    k
}

/// The aim bones turned back to rest, then given back to the clips
/// (unless a callin comes first: its bits). A gun arm's rest (a T-pose or
/// an A-pose) is no pose to turn back to: its chain fades back to the
/// clips from where it aims at once, and its
/// answer goes with it (no request, none answered: an answer given this
/// tick no longer holds); the script sleeps through the fade before it
/// answers an aim again (callins that come meanwhile wait in `Callins`):
/// the releases land at the tick's end, and until then the sim still sees
/// the arm where it aimed.
async fn relax(u: Unit, n: Names) -> u32 {
    let anim = u.anim();
    if let Some(a) = n.arm {
        for bone in [n.spine2, a.upper, a.lower] {
            anim.release(bone, RELEASE_MS);
        }
        u.update(|w: &mut Weapons| {
            w.asked[0] = 0;
            w.aimed[0] = 0;
        });
        u.sleep(RELEASE_MS).await;
        return 0;
    }
    for bone in [n.spine2, n.neck, n.head] {
        if anim::is_custom(u.entity(), bone) {
            anim.turn(bone, Axis::UP, 0.0, deg(180.0)).ramp(deg(720.0));
        }
    }
    let k = or_callin(u, async {
        join(u.turned(n.spine2), join(u.turned(n.neck), u.turned(n.head))).await;
    })
    .await;
    if k == 0 {
        for bone in [n.spine2, n.neck, n.head] {
            u.anim().release(bone, RELEASE_MS);
        }
    }
    k
}

/// Answer weapon 0's requests: the chest about up, then the rest of the
/// chain ([`Names::chain`]: the neck and head, or the gun arm) toward the
/// asked direction; a new request retargets the turn in progress. A gun
/// arm fades in from its clips ([`ARM_FADE_MS`]; its rest is a T-pose or
/// an A-pose) with its lower arm held as at rest. Returns the callins
/// other than `AIM`
/// that came meanwhile; a [`LOST`] ends it.
async fn aim(u: Unit, n: Names) -> u32 {
    let mut other = 0;
    let (chain, len) = n.chain();
    let (_, pointing) = n.muzzle();
    if let Some(a) = n.arm.filter(|a| !anim::is_custom(u.entity(), a.lower)) {
        let _ = u.anim().turn(a.lower, Axis::UP, 0.0, deg(720.0)).fade_in(ARM_FADE_MS);
    }
    while u.get::<Weapons>().wants_aim(0) {
        for &bone in &chain[..len] {
            loop {
                // As the bone sees it, its parents where they are going.
                let d = dir_in(u, bone, u.to_unit(u.get::<Weapons>().dir(0)));
                if bone == n.spine2 {
                    let yaw = aim_angle(Axis::UP, Axis::FORWARD, d);
                    u.anim().turn(bone, Axis::UP, yaw, deg(180.0)).ramp(deg(720.0));
                } else if n.arm.is_some() {
                    u.anim()
                        .turn_toward(bone, pointing, d, deg(720.0))
                        .ramp(deg(3600.0))
                        .fade_in(ARM_FADE_MS);
                } else {
                    u.anim()
                        .turn_toward(bone, Axis::FORWARD, d, deg(720.0))
                        .ramp(deg(3600.0));
                }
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
        // The body carries the chain while it turns: answer the newest
        // request once the muzzle points along it, else go round the chain
        // again.
        if !on_target(u, n) {
            continue;
        }
        u.update(|w: &mut Weapons| w.set_aimed(0, w.asked[0]));
    }
    other
}

/// The death: its death weapon's explosion at the spine, the aim bones
/// back to the clips; then its `Death` clip once, or (the Fox) `Survey`
/// once and a fall on its side; its pose held, smoke where it lies, a
/// while lying still; then `Fate::Remove` despawns it.
async fn death(u: Unit) -> Fate {
    let n = names_of(u);
    let r = u.get::<Body>().radius;
    let at = u.at_bone(n.spine, [0.0; 3]);
    explode(u.entity(), Some(u.get::<Death>().weapon), u.tick(), at.pos, r, n.spine);
    let anim = u.anim();
    for bone in [n.spine2, n.neck, n.head] {
        anim.release(bone, RELEASE_MS);
    }
    let l = u.get::<Layers>();
    if n.death != 0 {
        if let Some(a) = n.arm {
            anim.release(a.upper, RELEASE_MS);
            anim.release(a.lower, RELEASE_MS);
        }
        anim.stop(SHOOT_LAYER, RELEASE_MS);
        // The layer `crossfade` plays it on.
        let layer = match gait(&l) {
            (0, c) if c != 0 => 1,
            _ => 0,
        };
        crossfade(&anim, &l, n.death, 200).once();
        u.ended(layer).await;
        // The sim sees a clip-posed bone at rest (standing): the smoke
        // goes on the ground, under the model's root.
        let at = u.at_bone(0, [0.0, 0.2 * r, 0.0]);
        let smoke = data::effect_id(WRECK_SMOKE);
        let seed = fx::seed(u.entity(), u.tick(), smoke as u64, 0);
        let at = effect::At::new(at.pos, r, seed).on(u.entity(), at.local);
        effect::spawn(u.tick(), smoke, at);
        u.sleep(LIE_MS).await;
        return Fate::Remove;
    }
    crossfade(&anim, &l, n.survey, 200).once();
    anim.turn(n.root, Axis::FORWARD, deg(90.0), deg(360.0)).ramp(deg(720.0));
    u.turned(n.root).await;
    // Down: the pose holds while it lies (`Survey`'s layer, as the
    // crossfade left it).
    let layer = gait(&u.get::<Layers>()).0;
    u.anim().layer(layer).speed(0.0);
    let at = u.at_bone(n.spine, [0.0, 0.2 * r, 0.0]);
    let smoke = data::effect_id(WRECK_SMOKE);
    let seed = fx::seed(u.entity(), u.tick(), smoke as u64, n.spine);
    let at = effect::At::new(at.pos, r, seed).on(u.entity(), at.local);
    effect::spawn(u.tick(), smoke, at);
    u.sleep(LIE_MS).await;
    Fate::Remove
}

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
    start,
    publish_bases,
    produce,
    host(catalog_spawn),
    host(ground),
    host(nav),
    host(ground_units),
    host(ground_fixed),
    host(spatial),
    scan,
    incoming,
    sort_seen,
    guide,
    host(shots),
    mount,
    engage,
    orders,
    face,
    acquire,
    scripts,
    animate,
    bones,
    impacts,
    fire,
    beam_aims,
    beams,
    shoot_down,
    on_hit,
    craters,
    blasts,
    census,
    judge,
    expire,
    fit_volumes,
    host(sensors),
    view_rows,
    view_bones,
    view_shots,
    view_beams,
    view_fx,
    view_fx_lasting
);
