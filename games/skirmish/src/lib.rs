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
//! [`CRATER_DEPTH`]'s (0: 100%; [`crater_percent`]); the rest is 0.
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
//! * `orders`: players' `UnitCommand`s (move, attack-move, stop; replace
//!   or append) into each unit's `Queue`, and the queue's head into nav
//!   orders (nav takes them next tick). A unit from the factory first gathers
//!   at its allyteam's rally point; an attack-move diverts to enemies within
//!   acquisition range, then goes on. Nothing moves to attack on its own:
//!   players and bots (`ae_bot`) send the attacks.
//! * `face`: a unit turns toward where it moves, or, standing, toward its
//!   target ([`TURN_RATE`]); it runs (`Run`, its pace following the ground
//!   speed, its rig's [`Names::run_per_metre`]) while it moves and idles
//!   (`Survey` or `Idle`) while it stands (`AnimCmd`s).
//! * `acquire`: a fox takes the nearest enemy in weapon range as its
//!   target (`Aim`) and asks weapon 0 to point from its aim-from bone at
//!   the target's chest, on a new target and every [`AIM_EVERY`] ticks
//!   (posting `AIM`); losing it posts [`LOST`].
//! * `scripts`: every fox's script and death (`resume_with_death`).
//! * `animate`: the tick's `AnimCmd`s folded into each unit's clip layers
//!   (`Layers`) and its custom bones, child entities with a `BoneId` and a
//!   `BoneAnim` (`ae_sdk::anim::apply`); `bones` despawns released bones
//!   whose fade has ended (`ae_sdk::anim::reap`). The sim never samples a
//!   clip: the client poses every visible unit on the GPU.
//! * `fire` → `armor` → `apply` → `react`: a weapon off cooldown whose
//!   aim the script has answered shoots its target (`DamageRequest`, a
//!   muzzle flash at the fire-from bone, `FIRED`); armor reduces each
//!   request (`Damage`, at least 1); damage lowers health; a hit fox shows
//!   an impact at its chest and gets `HIT`, and one at 0 health is killed
//!   into its death script (`life::kill`), while a building at 0 is
//!   despawned; a killed fox blows a crater where it fell (a bowl
//!   [`CRATER_RADIUS`] times its radius wide, [`CRATER_DEPTH`] of that deep
//!   times the second parameter's crater scale, a rim and ejecta from what
//!   it dug; nav evens the ground out so that no step ends steeper than
//!   [`CRATER_MAX_STEP`], and craters on one spot widen into a basin)
//!   through nav's `TerrainCrater`, the tick after the kill (`craters`;
//!   the ground a player sees follows at once, movement when nav's next
//!   repair lands them, at most every 2 s). Each step is a stream the next reads, in event order, so
//!   the result never depends on how many workers emitted.
//! * `census` → `judge`: factories counted per allyteam; when one has none
//!   left, the other wins (`Match.winner`, `Match.ended_at`); when both lose
//!   their last in the same tick it is a draw (`DRAW`).
//! * `expire`: lasting effects' entities whose time is up are despawned.
//! * `host(sensors)`, `view_rows`, `view_bones`, `view_fx`,
//!   `view_fx_lasting`: outside the tick, when a player's frame is
//!   streamed: what each player sees ([`view`]), effects included (on the
//!   `fx` channel).
//!
//! Effects ([`effect`]): a weapon (`content/data/weapons.json`, [`data`])
//! names its muzzle effect (`fire`) and its impact (`hit`); a unit's
//! death is a weapon too (`Death`), whose `hit` is its explosion. An
//! effect of no lifetime is a record on the `fx` channel; a lasting one
//! (the explosion) is an entity of its own until it expires.

use ae_sdk::aim::{Orientation, Weapons, bone_world};
use ae_sdk::anim::{self, AnimCmd, Animator, Axis, BoneAnim, BoneId, Layers, aim_angle, deg};
use ae_sdk::catalog::{SpawnRequest, def_id};
use ae_sdk::expire::{Expires, despawn_expired};
use ae_sdk::fx;
use ae_sdk::life::{self, Dying, Fate};
use ae_sdk::nav::{
    ANY_DEPTH, Body, CELL_SIZE, Ground, MapStart, MoveOrder, MovementClass, NavMode, Position, Team, TerrainCrater,
    mode,
};
use ae_sdk::script::{self, Callins, Either, Script, Unit, callin, join, race};
use ae_sdk::{Entity, Run, Spawn, despawn, emit, schedule, system};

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

pub use ae_skirmish_components::*;

pub mod data;
pub mod effect;
pub mod view;
use view::{view_bones, view_fx, view_fx_lasting, view_rows};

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
    read(Team, Position, NavMode, Weapon),
    write(Queue),
    reads_events(UnitCommand, Seen, Base),
    emits(MoveOrder),
    without(Dying)
)]
fn orders(run: &Run) {
    let (teams, positions, modes, weapons, queues, ids) = (
        run.read::<Team>(),
        run.read::<Position>(),
        run.read::<NavMode>(),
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
        let (q, e, ally, b) = (&mut queues[i], ids[i], teams[i].ally, positions[i]);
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
        let settled = matches!(modes[i].mode, mode::ARRIVED | mode::UNREACHABLE) && tick > q.since + 2;
        if q.state == state::HEADING && settled {
            pop(q);
            if q.len == 0 {
                continue;
            }
        }
        let (kind, hx, hy) = (q.kind[0], q.x[0], q.y[0]);
        if kind == command::ATTACK && (e.0 + tick).is_multiple_of(8) {
            let w = data::weapon(weapons[i].weapon);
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
        ((ae_sdk::math::floor(v / NEAR_CELL) as i32).wrapping_add(1 << 19) as u32) & 0xF_FFFF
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

#[system(serial, read(Team, Position, Body, Health), emits(Presence), without(Dying))]
fn scan(run: &Run) {
    let (teams, positions, bodies, ids) = (
        run.read::<Team>(),
        run.read::<Position>(),
        run.read::<Body>(),
        run.entities(),
    );
    for i in run.rows() {
        emit(&Presence {
            entity: ids[i],
            ally: teams[i].ally,
            radius: bodies[i].radius,
            x: positions[i].x,
            y: positions[i].y,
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
    radix_sort(&mut order);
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
    read(Position, Body, Aim, Layers, Ground, Upright),
    write(Orientation, Weapons, Callins),
    emits(AnimCmd),
    without(Dying)
)]
fn face(run: &Run) {
    let (positions, bodies, aims, layers, grounds, upright, orientations, weapons, posts, ids) = (
        run.read::<Position>(),
        run.read::<Body>(),
        run.read::<Aim>(),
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
        let (p, b, aim, o) = (positions[i], bodies[i], aims[i], &mut orientations[i]);
        // A def's `Orientation` is all zeros: upright, facing +x.
        if o.rot == [0.0; 4] {
            *o = Orientation::IDENTITY;
        }
        let speed2 = b.vx * b.vx + b.vy * b.vy;
        let mut turned = 0.0;
        let mut heading = untilted(*o);
        if speed2 > STAND_BELOW * STAND_BELOW {
            (heading, turned) = turn_toward(heading, b.vx, b.vy, TURN_RATE * DT);
        } else if aim.target != Entity(0) {
            (heading, turned) = turn_toward(heading, aim.x - p.x, aim.y - p.y, TURN_RATE * DT);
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
        if turned > RESOLVE_TURN && aim.target != Entity(0) {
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
    read(Team, Position, Body, Weapon, Layers, Orientation, Ground),
    write(Aim, Weapons, Callins),
    get(Position, Body, Layers, Orientation, Ground, BoneId, BoneAnim),
    reads_events(Seen),
    without(Dying)
)]
fn acquire(run: &Run) {
    let (teams, positions, bodies, weapon, layers, orientations, grounds, aims, weapons, posts, ids) = (
        run.read::<Team>(),
        run.read::<Position>(),
        run.read::<Body>(),
        run.read::<Weapon>(),
        run.read::<Layers>(),
        run.read::<Orientation>(),
        run.read::<Ground>(),
        run.write::<Aim>(),
        run.write::<Weapons>(),
        run.write::<Callins>(),
        run.entities(),
    );
    let near = Near::new(run.events::<Seen>());
    let tick = run.tick();
    let mut cache = NameCache::new();
    for i in run.rows() {
        let (me, at, b, r) = (
            teams[i].ally,
            positions[i],
            bodies[i],
            data::weapon(weapon[i].weapon).range,
        );
        // The nearest enemy in range; ties keep the first seen.
        let best = near.nearest_enemy(me, at.x, at.y, r);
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
        let tg = run.get_of::<Ground>(p.entity).unwrap_or_default();
        let chest = match (
            run.get_of::<Layers>(p.entity),
            run.get_of::<Position>(p.entity),
            run.get_of::<Body>(p.entity),
            run.get_of::<Orientation>(p.entity),
        ) {
            (Some(l), Some(tp), Some(tb), Some(to)) => match cache.of(l.model) {
                Some(n) => bone_world(p.entity, l.model, n.spine2, tick, &tp, &tb, &to, &tg).pos,
                None => [p.x, tg.y + p.radius * 0.5, p.y],
            },
            _ => [p.x, tg.y + p.radius * 0.5, p.y],
        };
        let w = &mut weapons[i];
        let from = bone_world(
            ids[i],
            layers[i].model,
            w.aim_from[0],
            tick,
            &at,
            &b,
            &orientations[i],
            &grounds[i],
        )
        .pos;
        w.ask(0, [chest[0] - from[0], chest[1] - from[1], chest[2] - from[2]]);
        posts[i].post(callin::AIM);
    }
}

/// Every unit's script and, once it is killed, its death.
#[system(
    read(Position, Body, Orientation, Layers, Death),
    write(Script, Callins, Weapons),
    get(BoneId, BoneAnim),
    emits(AnimCmd)
)]
fn scripts(run: &Run) {
    script::resume_with_death(run, unit, death, CAP_MS);
}

/// A weapon off cooldown, with a target and its aim answered by the
/// script, fires: a `DamageRequest`, its `fire` effect at the muzzle, and
/// `FIRED`.
#[system(
    serial,
    read(Team, Position, Body, Layers, Orientation, Weapons, Aim, Weapon),
    write(WeaponCooldown, Callins),
    get(BoneId, BoneAnim),
    emits(DamageRequest),
    without(Dying)
)]
fn fire(run: &Run) {
    let (teams, positions, bodies, layers, orientations, aimed, aims, weapons, cooldowns, posts, ids) = (
        run.read::<Team>(),
        run.read::<Position>(),
        run.read::<Body>(),
        run.read::<Layers>(),
        run.read::<Orientation>(),
        run.read::<Weapons>(),
        run.read::<Aim>(),
        run.read::<Weapon>(),
        run.write::<WeaponCooldown>(),
        run.write::<Callins>(),
        run.entities(),
    );
    let tick = run.tick();
    let mut cache = NameCache::new();
    for i in run.rows() {
        let cooldown = &mut cooldowns[i].ticks;
        if *cooldown > 0 {
            *cooldown -= 1;
            continue;
        }
        let target = aims[i].target;
        if target == Entity(0) || !aimed[i].is_aimed(0) {
            continue;
        }
        let w = data::weapon(weapons[i].weapon);
        emit(&DamageRequest {
            target,
            amount: w.damage,
            ally: teams[i].ally,
            weapon: weapons[i].weapon,
        });
        *cooldown = w.reload;
        if let Some(effect) = w.fire {
            let r = bodies[i].radius;
            let bone = aimed[i].fire_from[0];
            let model = layers[i].model;
            // Ahead of the muzzle along where it points: forward for a
            // head, along the arm (as it is at rest) for a gun arm.
            let pointing = cache.of(model).map_or(Axis::FORWARD, |n| n.muzzle().1);
            // Above the unit's ground point: the client lifts an effect by
            // the terrain under it.
            let at = bone_world(
                ids[i],
                model,
                bone,
                tick,
                &positions[i],
                &bodies[i],
                &orientations[i],
                &Ground::default(),
            );
            let o = at.point(pointing.v.map(|v| v * FLASH_OFFSET * r));
            let pos = [at.pos[0] + o[0], at.pos[1] + o[1], at.pos[2] + o[2]];
            let local = fx::local(&positions[i], &orientations[i], pos);
            let seed = fx::seed(ids[i], tick, effect as u64, bone);
            effect::spawn(
                tick,
                effect,
                effect::At {
                    dir: at.dir(pointing),
                    to: target,
                    ..effect::At::new(pos, r, seed).on(ids[i], local)
                },
            );
        }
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
                weapon: r.weapon,
            });
        }
    }
}

/// This tick's damage: `(target, shooter's allyteam, amount, shooter's
/// weapon)`, sorted.
fn hits(run: &Run) -> Vec<(u64, u32, u32, u64)> {
    let mut hits: Vec<(u64, u32, u32, u64)> = run
        .events::<Damage>()
        .iter()
        .map(|d| (d.target.0, d.ally, d.amount, d.weapon))
        .collect();
    hits.sort_unstable();
    hits
}

/// The hits `e` takes from enemies of `ally` this tick.
fn hits_on(hits: &[(u64, u32, u32, u64)], e: u64, ally: u32) -> impl Iterator<Item = &(u64, u32, u32, u64)> {
    let from = hits.partition_point(|h| h.0 < e);
    hits[from..]
        .iter()
        .take_while(move |h| h.0 == e)
        .filter(move |h| h.1 != ally)
}

/// The damage `e` takes from enemies of `ally` this tick.
fn taken(hits: &[(u64, u32, u32, u64)], e: u64, ally: u32) -> u32 {
    hits_on(hits, e, ally).map(|h| h.2).fold(0, u32::saturating_add)
}

/// Damage lowers health; a unit without a script (a building) at 0
/// explodes and is despawned (a scripted one is killed by `react`).
#[system(
    serial,
    read(Team),
    write(Health),
    get(Script, Position, Body, Death),
    reads_events(Damage)
)]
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
            if let (Some(p), Some(b)) = (run.get_of::<Position>(ids[i]), run.get_of::<Body>(ids[i])) {
                let death = run.get_of::<Death>(ids[i]).map(|d| d.weapon);
                explode(ids[i], death, run.tick(), [p.x, 1.0, p.y], b.radius, 0);
            }
            despawn(ids[i]);
        }
    }
}

/// An explosion's scale for a unit of `radius` metres.
fn explosion_scale(radius: f32) -> f32 {
    (EXPLOSION_SCALE * radius).clamp(EXPLOSION_SCALES.0, EXPLOSION_SCALES.1)
}

/// `unit`'s death weapon (`death`, a [`Death::weapon`]) fires where it
/// dies: its `hit` effect at `pos`, sized by the unit's `radius`.
fn explode(unit: Entity, death: Option<u64>, tick: u64, pos: [f32; 3], radius: f32, bone: u16) {
    let Some(effect) = death.and_then(|w| data::weapon(w).hit) else {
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

/// A scripted unit hit this tick: an impact (fire and sparks) at its
/// chest and `HIT`; at 0 health it is killed (`life::kill`: its death
/// script runs), and `craters` gives it its [`crater`].
#[system(
    serial,
    read(Team, Health, Position, Body, Layers, Orientation),
    write(Callins),
    get(Dying, BoneId, BoneAnim),
    reads_events(Damage),
    without(Dying)
)]
fn react(run: &Run) {
    let (teams, health, positions, bodies, layers, orientations, posts, ids) = (
        run.read::<Team>(),
        run.read::<Health>(),
        run.read::<Position>(),
        run.read::<Body>(),
        run.read::<Layers>(),
        run.read::<Orientation>(),
        run.write::<Callins>(),
        run.entities(),
    );
    let hits = hits(run);
    let mut cache = NameCache::new();
    let tick = run.tick();
    for i in run.rows() {
        // The first hit's weapon shows its impact (the hits sort by
        // allyteam, amount and weapon).
        let Some(&(_, _, _, weapon)) = hits_on(&hits, ids[i].0, teams[i].ally).next() else {
            continue;
        };
        let r = bodies[i].radius;
        let model = layers[i].model;
        if let (Some(n), Some(effect)) = (cache.of(model), data::weapon(weapon).hit) {
            let at = fx::at_bone(
                ids[i],
                model,
                tick,
                n.spine2,
                [0.0; 3],
                &positions[i],
                &bodies[i],
                &orientations[i],
            );
            let seed = fx::seed(ids[i], tick, effect as u64, n.spine2);
            let at = effect::At::new(at.pos, r, seed).on(ids[i], at.local);
            effect::spawn(tick, effect, at);
        }
        posts[i].post(callin::HIT);
        if health[i].hp == 0 {
            life::kill(ids[i], &mut posts[i], run.tick(), 0);
        }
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

/// `dir` (in the unit's frame) as `bone` sees it ([`anim::dir_in`]).
fn dir_in(u: Unit, bone: u16, dir: [f32; 3]) -> [f32; 3] {
    anim::dir_in(u.entity(), u.get::<Layers>().model, bone, u.tick(), dir)
}

/// A unit's script (the gait is `face`'s): it aims weapon 0 when asked,
/// recoils when it fires, flinches when hit while not aiming, and gives
/// its aim bones back to the clips when its target is lost.
async fn unit(u: Unit) {
    let n = names_of(u);
    // Aimed from the chest (a stable origin), fired from the head or the
    // gun arm's palm (the muzzle): the head's forward, or the upper arm,
    // follows the chest-to-target line.
    u.update(|w: &mut Weapons| {
        w.aim_from[0] = n.spine2;
        w.fire_from[0] = n.arm.map_or(n.head, |a| a.palm);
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
            next |= relax(u, n).await;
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
/// the model's rest bounds scaled as the renderer draws it (`radius /
/// footprint`), or without a model an upright cylinder of the body's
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
                    centre: core::array::from_fn(|a| (m.min[a] + m.max[a]) * 0.5 * k),
                    half: core::array::from_fn(|a| (m.max[a] - m.min[a]) * 0.5 * k),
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
    sort_seen,
    orders,
    face,
    acquire,
    scripts,
    animate,
    bones,
    fire,
    armor,
    apply,
    react,
    craters,
    census,
    judge,
    expire,
    fit_volumes,
    host(sensors),
    view_rows,
    view_bones,
    view_fx,
    view_fx_lasting
);
