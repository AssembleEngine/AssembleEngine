//! The game's data files, parsed once at first use: the weapons
//! (`content/data/weapons.json`) and the effects
//! (`content/data/effects.json`; the sim reads only each effect's name and
//! `life`, the client module its looks). The engine hands the bytes over
//! (`ae_sdk::content`) and never reads them.
//!
//! A weapon (format version 2) names the effect it fires (`fire`, at the
//! muzzle; an `instant` one may also name a `trace`, of no `life`, drawn
//! from the muzzle to where the shot ends) and the explosion it ends in (`explosion`: its blast, crater
//! and effects by medium; a unit's or a building's death weapon is one too:
//! `explosion.effect.ground` is the effect it dies in, and its `damage`,
//! `radius`, `edge`, `impulse` and `collide` what that does to those around;
//! its crater is `craters`', not this one's); an effect is known by
//! its index in the effects list ([`effect_id`]). A name either file lacks,
//! a field neither knows or a value out of range stops the match at its
//! first tick ([`check`]).
//!
//! ```json
//! "heavy_gun": {
//!   "family": "instant", "range": 220.0, "damage": 60, "reload": 1.0,
//!   "fire": "muzzle_flash", "spread_h": 0.006, "spread_v": 0.006,
//!   "collide": ["enemy", "neutral", "ground"], "avoid": ["ally"], "target_only": false,
//!   "explosion": {
//!     "radius": 6.0, "edge": 0.3, "impulse": 0.0, "handled": false,
//!     "crater": { "radius": 8.0, "depth": 0.2, "rim": 0.05, "ejecta": 2.0, "retention": 0.6 },
//!     "effect": { "ground": "impact", "water": "water_hit" }
//!   }
//! }
//! ```
//!
//! A `projectile`'s shots fly (`ae_sdk::shots`), and it says how:
//!
//! ```json
//! "family": "projectile", "speed": 100.0, "gravity": 20.0, "arc": "low", "lead": 1.0
//! ```
//!
//! `speed` at the muzzle, metres a second; `gravity`, metres a second
//! squared (0, the default: straight); `arc`, which of the two ways to its
//! target a falling shot takes: `low` (the default), `high`, or `auto` (low,
//! or high when the ground is in the way of that); `lead`, the share of the
//! target's motion it aims ahead by (default 1). Its `range` is at most 0.95
//! of how far such a shot gets on the level, and one that may go `high` gets
//! at most 32,768 m up (its fastest, straight up).
//!
//! Shots that steer, or change how they fly on the way, have `phases` in
//! place of `speed` and `gravity`:
//!
//! ```json
//! "family": "projectile", "range": 260.0, "health": 20, "retarget": 60.0,
//! "phases": [
//!   { "speed": 25.0, "time": 0.4 },
//!   { "speed": 80.0, "accel": 60.0, "turn_rate": 2.0, "height": 25.0, "gravity": 20.0 }
//! ]
//! ```
//!
//! One ends, and the next begins, after its `time` (seconds) or where the
//! shot crosses the water's surface into the next one's `medium` (`air`, the
//! default, or `water`). The last one's `time` sets the shot off, a fuse
//! for what falls or sinks; for how long a shot steers or flies straight there
//! is no field: long enough for the `range`, by its speeds, worked out as it
//! is fired (`flight::enter`). Leaving the
//! water for no phase in the air loses it. A phase has: `speed`, metres a second (the first's: at the muzzle;
//! later 0, the default, keeps what it has), reached by `accel` (0: at once,
//! else metres a second squared, only while it steers); `gravity`; `drag`,
//! the share of its speed lost a second (not in a first phase that does not
//! steer: the gun could not aim by it; one that falls limits the `range` as
//! above, unless the weapon has a `throw`); `turn_rate`, radians a second, by
//! which it steers at its target until it has gone as far as the weapon's
//! `range` may ask of it (its `gravity` takes it only after that); `height`: while it steers it flies this high above the
//! ground ahead of it and comes down on its target at the end, or, in water,
//! swims this deep (0: straight at it); `fuse`: it goes off this near a unit
//! it may hit, metres (at most its explosion's `radius`); one that steers
//! or flies straight in the water at `surface` targets needs more than 1, as it
//! keeps that far under them. A weapon whose
//! first phase steers with a `height` leaves upwards and needs no clear line
//! to its target. `throw`, metres: the first phase is aimed this far along
//! the way to the target, not at it (a torpedo into the water before its
//! boat; 0, the default: at it). `retarget`, metres: when its target is gone
//! a shot that steers takes the nearest enemy this near where that was.
//!
//! What a weapon's shots go through, the air or the water, is its path: its
//! phases' `medium`s from first to last, and the air for a weapon without
//! phases. All else about water follows from it, and no field says it again:
//! * its muzzle must be where the path starts ([`WeaponDef::fires_from`]), or
//!   the slot has no target and a beam goes off;
//! * it reaches what is where the path ends ([`WeaponDef::reaches`]): in the
//!   air what is on land, wades, floats or flies, in the water what floats or
//!   is under it;
//! * the water's surface stops its shots unless the path goes through the
//!   water ([`WeaponDef::surface_stops`]).
//!
//! A `beam` stays on for a while and moves with its target:
//!
//! ```json
//! "family": "beam", "duration": 1.0, "sweep": 1.5, "range": 200.0, "damage": 55, "reload": 0.0
//! ```
//!
//! It is on for `duration` seconds a shot, then off for `reload`; with a
//! `reload` of 0 it stays on from one target to the next while there is one
//! it can shoot at. It turns toward its target by `sweep` radians a second at
//! most and burns what it passes over on the way. Its `damage`, its
//! explosion's `impulse` and its crater's `depth` and `rim` are a second's. It
//! has no spread, meets what is in its way (no `target_only`) and does not
//! pick or hit `projectile`.
//!
//! `targets` says what the weapon picks of what it reaches: `ground`, `surface`
//! (on water), `underwater` (the default: those of the three it reaches), `air` (what flies) and
//! `projectile`, enemy shots that can be shot down, which it prefers. One it
//! does not reach is an error. Shots that can be shot down are those of a weapon with
//! `health`, the damage that takes. A shot along rays at one always hits it,
//! at once, unless its `instant` weapon has an `intercept`:
//!
//! ```json
//! "intercept": { "speed": 350.0, "near": 0.8 }
//! ```
//!
//! Its shots at a `projectile` (those alone) then fly, straight and `speed`
//! metres a second fast, at where that will be, spread as its others are, and
//! hit if they pass within `near` metres of it (above 0, at most 64). The
//! client draws the `trace` for them: `speed` is to be its bolt's.
//!
//! A `salvo` is several shots, then the `reload`:
//!
//! ```json
//! "salvo": { "count": 4, "gap": 0.12 }
//! ```
//!
//! `count` shots, `gap` seconds apart. A `projectile` with `drop` is not aimed
//! but let go of by an aircraft as it passes over (`air_arms::drop_bombs`): it
//! falls by its `gravity` from the way the aircraft has on.
//!
//! Every field but the effects' names has a default: `family` `instant`,
//! `collide` `enemy, neutral, ground`,
//! `avoid` `ally` (the only name it takes: the weapon never fires while an
//! ally its shots would hit stands in its line of fire; with no `ally` in
//! its `collide` its shots pass allies, and none is ever in its way),
//! `target_only`
//! false (true: the shot hits its target alone, with no line of fire,
//! spread or ray), the spreads 0 (`spread_h`, `spread_v`: half-angles in
//! radians, horizontal and vertical, over which the shots are spread
//! uniformly; `spread_moving`, added to both while the unit moves;
//! `speed_spread`, the share a projectile's speed varies by, either way,
//! at most 0.5), `radius` 0 (the
//! target alone), `edge` 1, `impulse` 0 (metres a second it pushes a body of
//! 3 m radius by at its point, a bigger one less: `hooks`), `handled` false, no crater, no
//! effects. An effect a medium lacks falls back to `ground`'s.

use crate::flight;
use ae_sdk::abi::name_id;
use ae_sdk::nav::CELL_SIZE;
use ae_sdk::shots::MOST_FUSE;
use ae_sdk::weapons::{Spreads, collide, domain, medium};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::sync::OnceLock;

/// The largest blast radius, metres (each blast is entered in every
/// 64 m cell its radius touches).
pub const MAX_RADIUS: f32 = 128.0;
/// The longest range, metres: a shot's ray ends this far from the muzzle,
/// and a ray's ends lie within 65,536 m of the origin.
pub const MAX_RANGE: f32 = 16_384.0;
/// The fastest shot, metres a second.
pub const MAX_SPEED: f32 = 2000.0;
/// Most metres a shot sent the high way may climb: well inside what a ray
/// may reach (`RAY_LIMIT`).
const MAX_CLIMB: f32 = 32_768.0;
/// Metres under the water's surface a shot that steers in it keeps, and one
/// that starts in it is aimed at most.
pub const OFF_SURFACE: f32 = 1.0;
pub const WEAPONS: &str = "data/weapons.json";
pub const EFFECTS: &str = "data/effects.json";

/// The data format's version this game reads.
pub const VERSION: u32 = 2;

/// How a weapon's shots travel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Family {
    /// Hits on the tick it fires.
    #[default]
    Instant,
    /// Its shots fly ([`Flight`]).
    Projectile,
    /// It stays on and burns along a line ([`BeamDef`]).
    Beam,
}

/// How a beam goes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BeamDef {
    /// Ticks it is on for a shot.
    pub duration: u64,
    /// Radians a second it turns by at most.
    pub sweep: f32,
}

/// Which way a falling shot takes to its target.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Arc {
    #[default]
    Low,
    High,
    /// Low, or high when the ground is in the way of that.
    Auto,
}

/// How a projectile's shots leave the gun: what it aims by.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Flight {
    /// Metres a second, at the muzzle.
    pub speed: f32,
    /// Metres a second squared (0: straight, as one that steers at once).
    pub gravity: f32,
    pub arc: Arc,
    /// The share of the target's motion it aims ahead by.
    pub lead: f32,
    /// It leaves upwards and comes down on its target by steering.
    pub climbs: bool,
    /// Metres towards the target it is aimed at (0: at the target).
    pub throw: f32,
}

/// Where a phase flies.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Medium {
    #[default]
    Air,
    Water,
}

impl Medium {
    /// Where a target may be (`ae_sdk::weapons::domain` bits) for a shot that
    /// ends in this medium to reach it.
    pub fn holds(self) -> u32 {
        match self {
            Medium::Air => domain::GROUND | domain::SURFACE | domain::AIR | domain::PROJECTILE,
            Medium::Water => domain::SURFACE | domain::UNDERWATER,
        }
    }
}

/// One phase of a projectile's flight (the module's doc has the fields).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Phase {
    pub medium: Medium,
    pub speed: f32,
    pub accel: f32,
    pub gravity: f32,
    pub drag: f32,
    /// Radians a second (0: it does not steer).
    pub turn_rate: f32,
    pub height: f32,
    pub fuse: f32,
    /// Ticks (0: no end of its own).
    pub time: u64,
}

/// A projectile's range is at most this share of how far it gets on the
/// level: near the end of that its two arcs meet and a small rise is out of
/// reach.
pub const MOST_REACH: f32 = 0.95;

/// A weapon as the sim uses it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WeaponDef {
    pub family: Family,
    /// With [`Family::Projectile`].
    pub flight: Option<Flight>,
    /// With [`Family::Instant`]: how its shots at shots fly (`None`: they
    /// hit at once).
    pub intercept: Option<Flight>,
    /// With [`Family::Beam`].
    pub beam: Option<BeamDef>,
    /// Its flight's, at least one with [`Family::Projectile`], and one with an
    /// `intercept`.
    pub phases: &'static [Phase],
    /// What it picks (`ae_sdk::weapons::domain` bits), of what it
    /// [`reaches`](WeaponDef::reaches).
    pub targets: u32,
    /// Metres round a lost target that its steering shots look for another
    /// (0: they do not).
    pub retarget: f32,
    /// What it takes to shoot one of its shots down (0: none can be).
    pub health: u32,
    pub range: f32,
    pub damage: u32,
    /// Ticks between shots (its `reload` seconds, rounded); a beam's are from
    /// when it goes off.
    pub reload: u32,
    /// Shots in a row before that, and the ticks between them (1: no salvo).
    pub salvo: u32,
    pub gap: u32,
    /// An aircraft lets go of its shots: they are not aimed.
    pub drop: bool,
    /// The muzzle effect's index ([`effect_id`]).
    pub fire: Option<u32>,
    /// The effect along each shot's line, with [`Family::Instant`].
    pub trace: Option<u32>,
    /// What its explosions may hurt and its shots hit
    /// (`ae_sdk::weapons::collide`).
    pub collide: u32,
    /// The rows it does not fire at when they stand in its line of fire and
    /// its shots would hit them (`ae_sdk::weapons::collide` bits: `ALLY` or
    /// none).
    pub avoid: u32,
    /// Its shots hit their target alone: no line of fire, spread or ray.
    pub target_only: bool,
    pub explosion: ExplosionDef,
    /// Copied into a slot when it is mounted (`ae_sdk::weapons::Arms`):
    /// half-angles in radians.
    pub spreads: Spreads,
}

impl WeaponDef {
    /// What its shots go through, first to last.
    fn path(&self) -> impl Iterator<Item = Medium> {
        path(self.phases)
    }

    /// Whether its shots can start at `muzzle` (the world, metres): it is in the
    /// medium their path starts in. The one rule for every weapon and every
    /// place that asks.
    pub fn fires_from(&self, muzzle: [f32; 3]) -> bool {
        self.starts_in(flight::medium_at(muzzle))
    }

    /// [`WeaponDef::fires_from`], of a muzzle that is in `medium`.
    pub fn starts_in(&self, medium: Medium) -> bool {
        self.path().next() == Some(medium)
    }

    /// Where its shots can end at a target (`ae_sdk::weapons::domain` bits).
    pub fn reaches(&self) -> u32 {
        reaches(self.phases)
    }

    /// The water's surface ends its shots: they never go through the water.
    pub fn surface_stops(&self) -> bool {
        self.path().all(|m| m == Medium::Air)
    }

    /// Its shots are in the water all the way.
    pub fn swims(&self) -> bool {
        self.path().all(|m| m == Medium::Water)
    }

    /// What of its `collide` stops it on the way to its target as it is
    /// fired: not the surface it dives through, nor the ground and the rocks
    /// (`NEUTRAL`) it climbs over.
    pub fn line(&self) -> u32 {
        let mut mask = collide::ALL & !collide::PROJECTILE;
        if !self.surface_stops() {
            mask &= !collide::WATER;
        }
        if self.flight.is_some_and(|f| f.climbs) {
            mask &= !(collide::GROUND | collide::WATER | collide::NEUTRAL);
        }
        mask
    }
}

/// What shots of these phases go through, first to last: the air, for a weapon
/// without any.
fn path(phases: &[Phase]) -> impl Iterator<Item = Medium> {
    let none = phases.is_empty().then_some(Medium::Air);
    none.into_iter().chain(phases.iter().map(|p| p.medium))
}

/// [`WeaponDef::reaches`].
fn reaches(phases: &[Phase]) -> u32 {
    path(phases).last().map_or(0, Medium::holds)
}

/// The explosion a weapon ends in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExplosionDef {
    /// Metres (0: its direct target alone).
    pub radius: f32,
    /// The share of the damage left at `radius`.
    pub edge: f32,
    pub impulse: f32,
    /// Custom code handles it: the automatic handling skips it.
    pub handled: bool,
    /// Dug where it goes off on the ground.
    pub crater: Option<CraterDef>,
    /// Effect indices by `ae_sdk::weapons::medium`, each falling back to
    /// the ground's ([`ExplosionDef::effect`]).
    pub effects: [Option<u32>; medium::COUNT],
}

impl ExplosionDef {
    /// The effect it shows in `medium` (an `ae_sdk::weapons::medium`).
    pub fn effect(&self, medium: u32) -> Option<u32> {
        self.effects.get(medium as usize).copied().flatten()
    }
}

/// An explosion's crater, as `ae_sdk::nav::TerrainCrater` takes it
/// (before the game's crater scale).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CraterDef {
    /// Metres (0 < radius <= 16 cells).
    pub radius: f32,
    /// Metres at its centre.
    pub depth: f32,
    /// The rim's height at most, metres.
    pub rim: f32,
    /// How far the ejecta reach, in radii (1..=8).
    pub ejecta: f32,
    /// The share of the dug material the rim and ejecta take (0..=1).
    pub retention: f32,
}

/// An effect as the sim uses it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EffectDef {
    /// Ticks it lasts (its `life` seconds, rounded; 0: none).
    pub life: u64,
    /// It is on for as long as a script holds it (`effect::hold`).
    pub held: bool,
}

pub struct Tables {
    /// By the name's `name_id`.
    pub weapons: BTreeMap<u64, WeaponDef>,
    pub effects: Vec<EffectDef>,
    /// Effect names' `name_id`s, by index.
    pub effect_names: Vec<u64>,
    /// The models that have an engine (`engines` in the effects' file), by
    /// their names' `name_id`s.
    pub engines: Vec<u64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WeaponsFile {
    version: u32,
    weapons: BTreeMap<String, WeaponSpec>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WeaponSpec {
    #[serde(default)]
    family: Family,
    #[serde(default)]
    range: f32,
    #[serde(default)]
    damage: u32,
    #[serde(default)]
    reload: f32,
    salvo: Option<SalvoSpec>,
    #[serde(default)]
    drop: bool,
    fire: Option<String>,
    trace: Option<String>,
    collide: Option<Vec<String>>,
    avoid: Option<Vec<String>>,
    #[serde(default)]
    target_only: bool,
    #[serde(default)]
    explosion: ExplosionSpec,
    #[serde(default)]
    spread_h: f32,
    #[serde(default)]
    spread_v: f32,
    #[serde(default)]
    spread_moving: f32,
    #[serde(default)]
    speed_spread: f32,
    speed: Option<f32>,
    gravity: Option<f32>,
    arc: Option<Arc>,
    lead: Option<f32>,
    phases: Option<Vec<PhaseSpec>>,
    throw: Option<f32>,
    retarget: Option<f32>,
    health: Option<u32>,
    intercept: Option<InterceptSpec>,
    targets: Option<Vec<String>>,
    duration: Option<f32>,
    sweep: Option<f32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SalvoSpec {
    count: u32,
    gap: f32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct InterceptSpec {
    speed: f32,
    near: f32,
}

/// How an instant weapon's shots at shots fly, checked: the flight and its one
/// phase.
fn intercept(i: &InterceptSpec) -> Result<(Flight, Phase), &'static str> {
    if !((1.0..=MAX_SPEED).contains(&i.speed) && i.near > 0.0 && i.near <= MOST_FUSE) {
        return Err("an `intercept`'s `speed` is 1 to 2,000 m/s, its `near` above 0 and at most 64 m");
    }
    let flight = Flight {
        speed: i.speed,
        gravity: 0.0,
        arc: Arc::Low,
        lead: 1.0,
        climbs: false,
        throw: 0.0,
    };
    let phase = Phase {
        medium: Medium::Air,
        speed: i.speed,
        accel: 0.0,
        gravity: 0.0,
        drag: 0.0,
        turn_rate: 0.0,
        height: 0.0,
        fuse: i.near,
        time: 0,
    };
    Ok((flight, phase))
}

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields, default)]
struct PhaseSpec {
    medium: Medium,
    speed: f32,
    accel: f32,
    gravity: f32,
    drag: f32,
    turn_rate: f32,
    height: f32,
    fuse: f32,
    time: f32,
}

/// A projectile's phases and how it leaves the gun, checked.
fn flies(w: &WeaponSpec) -> Result<(Flight, Vec<Phase>), &'static str> {
    let specs = match &w.phases {
        None => &vec![PhaseSpec {
            speed: w.speed.unwrap_or(0.0),
            gravity: w.gravity.unwrap_or(0.0),
            ..PhaseSpec::default()
        }],
        Some(_) if w.speed.is_some() || w.gravity.is_some() => {
            return Err("with `phases`, `speed` and `gravity` are each phase's");
        }
        Some(p) => p,
    };
    let Some(first) = specs.first() else {
        return Err("`phases` has none");
    };
    for (k, p) in specs.iter().enumerate() {
        let speeds = if k == 0 { 1.0..=MAX_SPEED } else { 0.0..=MAX_SPEED };
        if !(speeds.contains(&p.speed) && (0.0..=1000.0).contains(&p.gravity)) {
            return Err("a projectile's `speed` is 1 to 2,000 m/s, its `gravity` 0 to 1,000 m/s²");
        }
        if !((0.0..=10_000.0).contains(&p.accel)
            && (0.0..=100.0).contains(&p.drag)
            && (0.0..=20.0).contains(&p.turn_rate)
            && (0.0..=1000.0).contains(&p.height)
            && (0.0..=600.0).contains(&p.time))
        {
            return Err(
                "a phase's `accel` is 0 to 10,000, its `drag` 0 to 100, its `turn_rate` 0 to 20, its `time` 0 to 600 s, its `height` 0 to 1,000 m",
            );
        }
        if p.turn_rate > 0.0 && p.drag > 0.0 {
            return Err("a phase that steers keeps its speed: no `drag`");
        }
        // How long one flies follows from the `range` (`flight::enter`).
        if k + 1 == specs.len() && p.time > 0.0 && (p.turn_rate > 0.0 || p.gravity == 0.0) {
            return Err("the last phase's `time` is a fuse for what falls or sinks: others fly as far as the `range`");
        }
        if p.turn_rate == 0.0 && (p.height > 0.0 || p.accel > 0.0) {
            return Err("`height` and `accel` are a steering phase's");
        }
        if !(0.0..=MOST_FUSE.min(w.explosion.radius)).contains(&p.fuse) {
            return Err("a `fuse` is at most 64 m and the explosion's `radius`");
        }
        if specs.get(k + 1).is_some_and(|n| n.medium == p.medium) && p.time == 0.0 {
            return Err("a phase before another in the same `medium` ends by its `time`");
        }
    }
    let steers = first.turn_rate > 0.0;
    if first.drag > 0.0 && !steers {
        return Err("no `drag` in a first phase that does not steer");
    }
    let f = Flight {
        speed: first.speed,
        gravity: if steers { 0.0 } else { first.gravity },
        arc: w.arc.unwrap_or_default(),
        lead: w.lead.unwrap_or(1.0),
        climbs: steers && first.height > 0.0 && first.medium == Medium::Air,
        throw: w.throw.unwrap_or(0.0),
    };
    if !((0.0..=1.0).contains(&f.lead) && (0.0..=MAX_RANGE).contains(&f.throw)) {
        return Err("a projectile's `lead` is 0 to 1, its `throw` 0 to 16,384 m");
    }
    let far = if f.throw > 0.0 { f.throw } else { w.range };
    if f.gravity > 0.0 && far > MOST_REACH * f.speed * f.speed / f.gravity {
        return Err("its `range` is more than 0.95 of how far its shots get on the level (speed² / gravity)");
    }
    let fastest = f.speed * (1.0 + w.speed_spread);
    if f.gravity > 0.0 && f.arc != Arc::Low && fastest * fastest > 2.0 * f.gravity * MAX_CLIMB {
        return Err("its shots, sent `high`, climb more than 32,768 m (speed² / (2 gravity), with `speed_spread`)");
    }
    let phases = specs
        .iter()
        .map(|p| Phase {
            medium: p.medium,
            speed: p.speed,
            accel: p.accel,
            gravity: p.gravity,
            drag: p.drag,
            turn_rate: p.turn_rate,
            height: p.height,
            fuse: p.fuse,
            time: if p.time > 0.0 { ticks(p.time).max(1) } else { 0 },
        })
        .collect();
    Ok((f, phases))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, default)]
struct ExplosionSpec {
    radius: f32,
    edge: f32,
    impulse: f32,
    handled: bool,
    crater: Option<CraterSpec>,
    effect: MediaSpec,
}

impl Default for ExplosionSpec {
    fn default() -> Self {
        Self {
            radius: 0.0,
            edge: 1.0,
            impulse: 0.0,
            handled: false,
            crater: None,
            effect: MediaSpec::default(),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CraterSpec {
    radius: f32,
    depth: f32,
    rim: f32,
    ejecta: f32,
    retention: f32,
}

/// Effect names by medium.
#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct MediaSpec {
    ground: Option<String>,
    water: Option<String>,
    underwater: Option<String>,
    air: Option<String>,
}

#[derive(Deserialize)]
struct EffectsFile {
    effects: Vec<EffectSpec>,
    /// By model. What they look like is the client's.
    #[serde(default)]
    engines: BTreeMap<String, serde::de::IgnoredAny>,
}

#[derive(Deserialize)]
struct EffectSpec {
    name: String,
    #[serde(default)]
    life: f32,
    #[serde(default)]
    held: bool,
}

/// Seconds as ticks at the runtime's rate (`ae_sdk::tick_hz`), rounded to
/// the nearest.
pub fn ticks(seconds: f32) -> u64 {
    let t = seconds * ae_sdk::tick_hz() as f32;
    let whole = t as u64;
    whole + u64::from(t - whole as f32 >= 0.5)
}

fn parse(weapons: &[u8], effects: &[u8]) -> Result<Tables, String> {
    let effects: EffectsFile = serde_json::from_slice(effects).map_err(|e| format!("{EFFECTS}: {e}"))?;
    let effect_names: Vec<u64> = effects.effects.iter().map(|e| name_id(&e.name)).collect();
    let index = |name: &Option<String>, weapon: &str, role: &str| -> Result<Option<u32>, String> {
        let Some(name) = name else { return Ok(None) };
        let id = name_id(name);
        effect_names
            .iter()
            .position(|&e| e == id)
            .map(|k| Some(k as u32))
            .ok_or_else(|| format!("{WEAPONS}: weapon `{weapon}`'s {role} effect `{name}` is not in {EFFECTS}"))
    };
    let file: WeaponsFile = serde_json::from_slice(weapons).map_err(|e| format!("{WEAPONS}: {e}"))?;
    if file.version != VERSION {
        return Err(format!(
            "{WEAPONS}: version {}, this game reads {VERSION}",
            file.version
        ));
    }
    let mut table = BTreeMap::new();
    for (name, w) in &file.weapons {
        let bad = |what: &str| Err(format!("{WEAPONS}: weapon `{name}`: {what}"));
        let collide = match &w.collide {
            None => collide::DEFAULT,
            Some(names) => {
                // (The surface, all shots meet: what they do there is their path's.)
                let mut mask = collide::WATER;
                for n in names {
                    match collide::bit(n) {
                        Some(collide::WATER) => {
                            return bad(
                                "no `water` in `collide`: whether it stops its shots follows from its `phases`",
                            );
                        }
                        Some(b) => mask |= b,
                        None => return bad(&format!("`collide` has `{n}`")),
                    }
                }
                mask
            }
        };
        let avoid = match &w.avoid {
            None => collide::ALLY,
            Some(names) => {
                let mut mask = 0;
                for n in names {
                    match n.as_str() {
                        "ally" => mask |= collide::ALLY,
                        _ => return bad(&format!("`avoid` has `{n}` (only `ally`)")),
                    }
                }
                mask
            }
        };
        if !((0.0..=MAX_RANGE).contains(&w.range) && w.reload >= 0.0) {
            return bad("`range` is 0 to 16,384 m, `reload` at least 0");
        }
        let angles = [w.spread_h, w.spread_v, w.spread_moving];
        if !(angles.iter().all(|v| (0.0..=0.5).contains(v)) && (0.0..=0.5).contains(&w.speed_spread)) {
            return bad("`spread_h`, `spread_v` and `spread_moving` are 0 to 0.5 (radians), `speed_spread` 0 to 0.5");
        }
        let named = match &w.targets {
            None => None,
            Some(names) => {
                let mut mask = 0;
                for n in names {
                    match domain::bit(n) {
                        Some(b) => mask |= b,
                        None => return bad(&format!("`targets` has `{n}`")),
                    }
                }
                Some(mask)
            }
        };
        let at_projectiles = named.is_some_and(|t| t & domain::PROJECTILE != 0);
        let beam = match w.family {
            Family::Beam => {
                let (duration, sweep) = (w.duration.unwrap_or(0.0), w.sweep.unwrap_or(0.0));
                if !((0.1..=600.0).contains(&duration) && sweep > 0.0 && sweep <= 20.0) {
                    return bad(
                        "a beam's `duration` is 0.1 to 600 s, its `sweep` above 0 and at most 20 (radians a second)",
                    );
                }
                if angles.iter().any(|&v| v > 0.0) || w.speed_spread > 0.0 || w.target_only {
                    return bad("a beam has no spread and hits what it meets: not `target_only`");
                }
                if at_projectiles || collide & collide::PROJECTILE != 0 {
                    return bad("a beam does not shoot at a `projectile`");
                }
                Some(BeamDef {
                    duration: ticks(duration).max(1),
                    sweep,
                })
            }
            _ if w.duration.is_some() || w.sweep.is_some() => {
                return bad("`duration` and `sweep` are a beam's");
            }
            _ => None,
        };
        let at_shots = match &w.intercept {
            None => None,
            Some(_) if w.family != Family::Instant || w.target_only || !at_projectiles => {
                return bad("an `intercept` is an instant weapon's that `targets` a `projectile`, not `target_only`");
            }
            Some(i) => match intercept(i) {
                Ok(i) => Some(i),
                Err(what) => return bad(what),
            },
        };
        let (flight, phases) = match w.family {
            Family::Instant | Family::Beam => {
                if w.speed.is_some()
                    || w.gravity.is_some()
                    || w.arc.is_some()
                    || w.lead.is_some()
                    || w.phases.is_some()
                    || w.throw.is_some()
                    || w.retarget.is_some()
                    || w.health.is_some()
                {
                    return bad(
                        "`speed`, `gravity`, `arc`, `lead`, `phases`, `throw`, `retarget` and `health` are a projectile's",
                    );
                }
                (None, at_shots.iter().map(|i| i.1).collect())
            }
            Family::Projectile => {
                if w.target_only {
                    return bad("a projectile hits what it meets: not `target_only`");
                }
                match flies(w) {
                    Ok((f, phases)) => (Some(f), phases),
                    Err(what) => return bad(what),
                }
            }
        };
        let reaches = reaches(&phases);
        let targets = named.unwrap_or(domain::DEFAULT & reaches);
        if let Some(n) = (w.targets.iter().flatten()).find(|n| domain::bit(n).is_some_and(|b| b & reaches == 0)) {
            return bad(&format!(
                "`targets` has `{n}`, which its shots do not reach: see where its last phase is, in the air or the water"
            ));
        }
        // One that steers or swims straight in the water keeps under its surface.
        let wet = |p: &Phase| p.medium == Medium::Water && (p.turn_rate > 0.0 || p.gravity == 0.0);
        if targets & domain::SURFACE != 0 && phases.iter().any(|p| wet(p) && p.fuse <= OFF_SURFACE) {
            return bad(
                "a phase that steers or flies straight in the water passes under `surface` targets: a `fuse` above 1 m",
            );
        }
        if let Some(v) = &w.salvo
            && !((2..=64).contains(&v.count) && v.gap >= 0.0 && v.gap <= w.reload && w.family != Family::Beam)
        {
            return bad("a `salvo` has a `count` of 2 to 64 and a `gap` of 0 to its `reload`, and is not a beam's");
        }
        if w.drop && !(phases.len() == 1 && phases[0].gravity > 0.0 && phases[0].turn_rate == 0.0) {
            return bad("what an aircraft drops is a `projectile` that falls: a `gravity`, no `phases`");
        }
        let retarget = w.retarget.unwrap_or(0.0);
        if !(0.0..=MAX_RANGE).contains(&retarget) {
            return bad("`retarget` is 0 to 16,384 m");
        }
        let x = &w.explosion;
        if !((0.0..=MAX_RADIUS).contains(&x.radius) && (0.0..=1.0).contains(&x.edge) && x.impulse >= 0.0) {
            return bad("an explosion's `radius` is 0 to 128 m, its `impulse` at least 0, its `edge` 0 to 1");
        }
        let crater = match &x.crater {
            None => None,
            Some(c) => {
                let ok = c.radius > 0.0
                    && c.radius <= 16.0 * CELL_SIZE
                    && c.depth >= 0.0
                    && c.rim >= 0.0
                    && (1.0..=8.0).contains(&c.ejecta)
                    && (0.0..=1.0).contains(&c.retention);
                if !ok {
                    return bad(
                        "a crater's `radius` is above 0 and at most 16 cells, `depth` and `rim` at least 0, `ejecta` 1 to 8, `retention` 0 to 1",
                    );
                }
                Some(CraterDef {
                    radius: c.radius,
                    depth: c.depth,
                    rim: c.rim,
                    ejecta: c.ejecta,
                    retention: c.retention,
                })
            }
        };
        let trace = index(&w.trace, name, "trace")?;
        if let Some(k) = trace
            && (w.family != Family::Instant || ticks(effects.effects[k as usize].life) != 0)
        {
            return Err(format!(
                "{WEAPONS}: `{name}`: a `trace` is an instant weapon's, an effect of no `life`"
            ));
        }
        let e = &x.effect;
        let ground = index(&e.ground, name, "ground")?;
        let mut effects = [ground; medium::COUNT];
        for (m, n, role) in [
            (medium::WATER, &e.water, "water"),
            (medium::UNDERWATER, &e.underwater, "underwater"),
            (medium::AIR, &e.air, "air"),
        ] {
            if let Some(k) = index(n, name, role)? {
                effects[m as usize] = Some(k);
            }
        }
        table.insert(
            name_id(name),
            WeaponDef {
                family: w.family,
                flight,
                intercept: at_shots.map(|i| i.0),
                beam,
                // Read once and kept for good, as the table is.
                phases: Vec::leak(phases),
                targets,
                retarget,
                health: w.health.unwrap_or(0),
                range: w.range,
                damage: w.damage,
                reload: ticks(w.reload) as u32,
                salvo: w.salvo.as_ref().map_or(1, |v| v.count),
                gap: w.salvo.as_ref().map_or(0, |v| ticks(v.gap) as u32),
                drop: w.drop,
                fire: index(&w.fire, name, "fire")?,
                trace,
                collide,
                avoid,
                target_only: w.target_only,
                explosion: ExplosionDef {
                    radius: x.radius,
                    edge: x.edge,
                    impulse: x.impulse,
                    handled: x.handled,
                    crater,
                    effects,
                },
                spreads: Spreads {
                    h: w.spread_h,
                    v: w.spread_v,
                    moving: w.spread_moving,
                    speed: w.speed_spread,
                },
            },
        );
    }
    Ok(Tables {
        weapons: table,
        effects: effects
            .effects
            .iter()
            .map(|e| EffectDef {
                life: ticks(e.life),
                held: e.held,
            })
            .collect(),
        effect_names,
        engines: effects.engines.keys().map(|model| name_id(model)).collect(),
    })
}

/// The tables (read and parsed at the first call).
pub fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let read = |path: &str| ae_sdk::content::read(path).unwrap_or_else(|| panic!("no content to read {path} from"));
        parse(&read(WEAPONS), &read(EFFECTS)).unwrap_or_else(|e| panic!("{e}"))
    })
}

/// Read and check the tables and the effects game code names (the first
/// tick's): a bad file or a name it lacks stops the match there, not
/// mid-fight. (A unit's weapon is checked when it is first used.)
pub fn check(effects: &[&str]) {
    tables();
    for name in effects {
        effect_id(name);
    }
}

/// Weapon `id` (an `Arms::weapon`, from the unit's `Loadout`); a unit
/// naming a weapon the file lacks stops the match.
pub fn weapon(id: u64) -> &'static WeaponDef {
    tables()
        .weapons
        .get(&id)
        .unwrap_or_else(|| panic!("weapon {id:#x} is not in {WEAPONS}"))
}

/// How far slot `s` of `arms` reaches, metres: its weapon's range times the
/// slot's factor, at most [`MAX_RANGE`] and what its shots can fly
/// ([`MOST_REACH`]).
pub fn reach(arms: &ae_sdk::weapons::Arms, s: usize) -> f32 {
    reach_of(weapon(arms.weapon[s]), arms.range[s])
}

/// [`reach`] of a slot with weapon `w` and this factor.
pub fn reach_of(w: &WeaponDef, factor: f32) -> f32 {
    let r = (w.range * factor).min(MAX_RANGE);
    match &w.flight {
        Some(f) if f.gravity > 0.0 && f.throw == 0.0 => r.min(MOST_REACH * f.speed * f.speed / f.gravity),
        _ => r,
    }
}

/// `n` (a damage, ticks) times a slot's factor, truncated; `n` itself at a
/// factor of 1.
pub fn scaled(n: u32, factor: f32) -> u32 {
    if factor == 1.0 { n } else { (n as f32 * factor) as u32 }
}

/// The ticks until a slot with weapon `w` shoots again, once it has shot
/// `shots` times: its salvo's gap, or `reload` at its end.
pub fn next_shot(w: &WeaponDef, shots: u32, reload: u32) -> u32 {
    if shots.is_multiple_of(w.salvo) { reload } else { w.gap }
}

/// Whether slot `s` can shoot, or is in the middle of a salvo.
pub fn ready(arms: &ae_sdk::weapons::Arms, s: usize) -> bool {
    arms.cooldown[s] == 0 || !arms.shots[s].is_multiple_of(weapon(arms.weapon[s]).salvo)
}

/// The index of the effect named `name`.
pub fn effect_id(name: &str) -> u32 {
    let id = name_id(name);
    tables()
        .effect_names
        .iter()
        .position(|&e| e == id)
        .unwrap_or_else(|| panic!("effect `{name}` is not in {EFFECTS}")) as u32
}

/// Whether `model` (a `Layers::model`) has an engine to burn.
pub fn has_engine(model: u64) -> bool {
    tables().engines.contains(&model)
}

pub fn effect(index: u32) -> &'static EffectDef {
    &tables().effects[index as usize]
}
