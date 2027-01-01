//! What units and buildings leave where they die: entities of their own, a
//! [`Wreck`] each, which nothing owns.
//!
//! A def's [`Remains`] names the first one. What each is like is content
//! (`content/data/wrecks.json`), by the name of its model
//! (`models/wrecks/<name>`), lengths in radii of the body that left it:
//!
//! ```json
//! "mike": {"health": 130, "lasts_ms": 60000, "at": [1.2, 0.2], "radius": 1.0,
//!          "height": 0.6, "next": "mike_heap"},
//! "station": {"health": 900, "radius": 0.8, "height": 0.9, "way": false, "effect": "explosion",
//!             "cover": {"at": [0, 0.3, 0], "half": [0.8, 0.4, 0.8]}, "next": "station_heap"}
//! ```
//!
//! `at` is where a unit's body lies when its death has played, from where it stood
//! (ahead, and to its right): the wreck is there, its model's middle over its
//! `Position` (where the unit stood when that is off the map). Only a def's first wreck is moved so.
//!
//! `radius` wide about a line of `half` ahead and behind (0), it is that high for
//! what hits it, and in units' way unless `way` is false or ships pass over it
//! ([`Kind::stops`]). Its strength
//! there is its health: explosions take from it as from a prop's
//! ([`on_hit_wrecks`]), and a unit whose class crushes more than is left goes
//! through it ([`crate::wreck_scripts::crushed_wrecks`]). `cover` is the ellipsoid that stops shots.
//!
//! `keel` is how far below its origin the body reaches as it dies: of what floats or
//! dives. Such a wreck starts with its lowest point there, the air still in it, and one that comes to be over
//! deeper ground in the water starts at the body's height with none: both sink
//! ([`sink_wrecks`]).
//!
//! `script` says what becomes of it ([`crate::wreck_scripts`]): `"machine"`
//! cooks off, `"still"` (the default) does not. The scripts go by the rest:
//! `lasts_ms`, how long it lies (0: it stays); `next`, what it becomes at 0
//! health or run over, in the same place, so that a big thing is destroyed by
//! degrees (without one it goes into the ground); and `effect`, shown where
//! it is shot apart, after a puff of smoke (run over, it shows only the puff).

use crate::props::{CoverFile, damage, off, rad};
use crate::wreck_scripts::{SINKS_MS, STRIKES};
use crate::{DT, FxSlots, Health, MOVERS, Prop, Remains, SHIP, Sinking, Wreck, data, effect, flight};
use ae_sdk::abi::name_id;
use ae_sdk::aim::Orientation;
use ae_sdk::nav::{
    ANY_DEPTH, CELL_SIZE, Crushed, Ground, MovementClass, Obstacle, Position, start_ground, start_water,
};
use ae_sdk::script::{Callins, Script, callin};
use ae_sdk::spatial::{Cover, VOLUME_ELLIPSOID};
use ae_sdk::weapons::{Explosion, Reach};
use ae_sdk::{Entity, Run, Spawn, add, remove, system};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::sync::OnceLock;

pub const WRECKS: &str = "data/wrecks.json";
/// The data format's version this game reads.
const VERSION: u32 = 1;
/// How far a wreck's foot must move with its ground, metres, for its cover to
/// follow (the index of all cover is made anew for one).
const SETTLES: f32 = 0.05;

/// The pull of the earth, metres a second squared.
const G: f32 = 9.8;
/// What the water a wreck's body takes the place of weighs, of its own weight,
/// once it is full of water: it goes down by the rest.
const LIGHTER: f32 = 0.92;
/// The water's drag on it, at a metre a second and a metre of height, metres a second squared: it
/// comes to sink at 1 (a shark) to 2 m/s (a battleship).
const DRAG: f32 = 1.5;
/// The water it has to push aside as it speeds up, of its own weight.
const PUSHED: f32 = 0.5;
/// The seconds in which it loses all but 37% of its air.
const FLOODS: f32 = 1.8;
/// The least of its height that is in the water as it starts to flood.
const LEAST_WET: f32 = 0.1;
/// One nearer the ground than this lies on it, metres.
const LIES: f32 = 0.3;
/// A bubble or two rise from it this often, ticks.
const BUBBLES_EVERY: u64 = 5;
const BUBBLES: &str = "wreck_bubbles";
const FROTH: &str = "wreck_froth";
/// How far up the bubbles of one burst rise before they are gone, metres.
const BUBBLES_RISE: f32 = 2.5;
/// The share of the bursts with which some break at the surface.
const FROTHS: f32 = 0.6;
const LANDS: &str = "wreck_lands";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    version: u32,
    wrecks: BTreeMap<String, KindFile>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct KindFile {
    health: u32,
    #[serde(default)]
    lasts_ms: u32,
    #[serde(default)]
    at: [f32; 2],
    radius: f32,
    #[serde(default)]
    half: f32,
    height: f32,
    #[serde(default)]
    keel: f32,
    #[serde(default = "yes")]
    way: bool,
    cover: Option<CoverFile>,
    next: Option<String>,
    effect: Option<String>,
    #[serde(default)]
    script: Lies,
}

/// Which script a wreck has ([`crate::wreck_scripts`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Lies {
    Machine,
    #[default]
    Still,
}

fn yes() -> bool {
    true
}

/// What one wreck is like.
#[derive(Clone, Debug, PartialEq)]
pub struct Kind {
    health: u32,
    pub lasts_ms: u32,
    at: [f32; 2],
    radius: f32,
    half: f32,
    height: f32,
    keel: f32,
    way: bool,
    cover: Option<CoverFile>,
    pub next: Option<u64>,
    pub effect: Option<u32>,
    pub script: Lies,
}

/// The wrecks of `file` by their names' ids; `effect` finds an effect's index.
pub fn parse(file: &[u8], effect: impl Fn(&str) -> Option<u32>) -> Result<BTreeMap<u64, Kind>, String> {
    let file: File = serde_json::from_slice(file).map_err(|e| format!("{WRECKS}: {e}"))?;
    if file.version != VERSION {
        return Err(format!(
            "{WRECKS}: version {} (this game reads {VERSION})",
            file.version
        ));
    }
    let one = |(name, k): (&String, &KindFile)| {
        let sizes = k.radius > 0.0 && k.half >= 0.0 && k.height > 0.0 && k.keel >= 0.0;
        let finite = [k.radius, k.half, k.height, k.keel, k.at[0], k.at[1]]
            .iter()
            .all(|v| v.is_finite());
        if !(k.health > 0 && sizes && finite && k.cover.is_none_or(|c| c.ok())) {
            return Err(format!("{WRECKS}: `{name}`: its health, a size or its cover"));
        }
        if let Some(next) = k.next.as_ref().filter(|n| !file.wrecks.contains_key(*n)) {
            return Err(format!("{WRECKS}: `{name}`: no wreck `{next}`"));
        }
        let effect = match &k.effect {
            Some(e) => Some(effect(e).ok_or_else(|| format!("{WRECKS}: `{name}`: no effect `{e}`"))?),
            None => None,
        };
        let kind = Kind {
            health: k.health,
            lasts_ms: k.lasts_ms,
            at: k.at,
            radius: k.radius,
            half: k.half,
            height: k.height,
            keel: k.keel,
            way: k.way,
            cover: k.cover,
            next: k.next.as_deref().map(name_id),
            effect,
            script: k.script,
        };
        Ok((name_id(name), kind))
    };
    file.wrecks.iter().map(one).collect()
}

/// The content's wreck `name` (the file is read at the first call); a def that
/// names one the file lacks stops the match.
pub fn kind(name: u64) -> &'static Kind {
    static KINDS: OnceLock<BTreeMap<u64, Kind>> = OnceLock::new();
    let kinds = KINDS.get_or_init(|| {
        let file = ae_sdk::content::read(WRECKS).unwrap_or_else(|| panic!("the content has no {WRECKS}"));
        let names = &data::tables().effect_names;
        let effect = |name: &str| names.iter().position(|&n| n == name_id(name)).map(|k| k as u32);
        parse(&file, effect).unwrap_or_else(|e| panic!("{e}"))
    });
    kinds
        .get(&name)
        .unwrap_or_else(|| panic!("the wreck {name:#x} is not in {WRECKS}"))
}

impl Kind {
    /// Where it is for units and blasts, left by a body `r` wide turned by
    /// `turn` (the sine and cosine of half its angle about up).
    fn stands(&self, r: f32, turn: [f32; 2]) -> Obstacle {
        let ahead = about_up(turn).to_world([1.0, 0.0, 0.0]);
        Obstacle {
            radius: self.radius * r,
            half: self.half * r,
            dx: ahead[0],
            dy: ahead[2],
            strength: self.health,
            // (One that came down on a unit does not hold it.)
            lets_out: self.floats() as u32,
        }
    }

    /// Whether it is of what floats or dives.
    fn floats(&self) -> bool {
        self.keel > 0.0
    }

    /// Whether it stops units where it lies at `p`, `r` the radius of the body
    /// that left it: an obstacle has no height, so one that ships float over is
    /// in nobody's way.
    fn stops(&self, p: Position, r: f32) -> bool {
        let cell = |v: f32| ae_sdk::math::floor(v / CELL_SIZE) as i32;
        let over = start_water(cell(p.x), cell(p.y)) as f32 - 10.0 * self.height * r;
        self.way && over < MOVERS[SHIP].min_depth as f32
    }

    /// How the wreck of a body at the height `y` starts to sink to where it
    /// lies at `p` (`None`: it is there).
    fn sinks(&self, p: Position, y: f32, r: f32) -> Option<Sinking> {
        let surface = flight::water_at(p.x, p.y).1?;
        let y = y - self.keel * r;
        let over = y - bed_at(p);
        if over < LIES {
            return None;
        }
        // Afloat, or at its depth, it weighed what it took the place of.
        let air = match self.floats() {
            true => (1.0 / self.wet(y, surface, r).max(LEAST_WET) - LIGHTER).max(0.0),
            false => 0.0,
        };
        Some(Sinking {
            y,
            over,
            fell: 0.0,
            air,
        })
    }

    /// How much of it is in the water with its surface at `surface`, 0 to 1, its lowest point at the
    /// height `y`.
    fn wet(&self, y: f32, surface: f32, r: f32) -> f32 {
        ((surface - y) / r).clamp(0.0, self.height) / self.height
    }

    /// `s` a tick later, `y` its height now: its weight against what the water lifts and holds back.
    fn sink(&self, s: &mut Sinking, y: f32, surface: Option<f32>, r: f32) {
        let wet = surface.map_or(0.0, |s| self.wet(y, s, r));
        let pull = G * (1.0 - wet * (LIGHTER + s.air)) / (1.0 + PUSHED * wet);
        let was = s.fell / DT;
        let drag = DRAG * wet * was / (self.height * r);
        // (It does not come up again.)
        let speed = ((was + pull * DT) / (1.0 + drag * DT)).max(0.0);
        s.air -= s.air * DT / FLOODS;
        s.fell = speed * DT;
    }

    fn cover(&self, w: &Wreck, foot: f32) -> Option<Cover> {
        let c = self.cover?;
        let (cos, sin) = crate::cos_sin(0.5 * rad(c.turn));
        let own = about_up([w.sin * cos + w.cos * sin, w.cos * cos - w.sin * sin]);
        let middle = about_up([w.sin, w.cos]).to_world(c.at.map(|v| v * w.radius));
        Some(Cover {
            rot: own.rot,
            centre: own.to_unit(middle),
            half: c.half.map(|v| v * w.radius),
            foot,
            shape: VOLUME_ELLIPSOID,
        })
    }
}

/// The height of the ground at `p` as the map starts, as `ground_fixed` has it
/// while nothing has dug there: between the corners of its cell, each the mean
/// of the cells round it.
fn bed_at(p: Position) -> f32 {
    let (gx, gy) = (p.x / CELL_SIZE, p.y / CELL_SIZE);
    let (ix, iy) = (ae_sdk::math::floor(gx), ae_sdk::math::floor(gy));
    let share = |f: f32| [0.5 * (1.0 - f), 0.5, 0.5 * f];
    let (wx, wy) = (share(gx - ix), share(gy - iy));
    let mut y = 0.0;
    for (j, wy) in wy.into_iter().enumerate() {
        for (i, wx) in wx.into_iter().enumerate() {
            let (cx, cy) = (ix as i32 + i as i32 - 1, iy as i32 + j as i32 - 1);
            y += wx * wy * (start_ground(cx, cy) - start_water(cx, cy)) as f32;
        }
    }
    0.1 * y
}

fn about_up([sin, cos]: [f32; 2]) -> Orientation {
    Orientation {
        rot: [0.0, sin, 0.0, cos],
    }
}

/// What the wreck of a unit with these `remains` is to units, from the kill on:
/// the unit itself is it while it dies, so that none stands where the wreck will
/// lie, `at` (the unit's height is `y`). `None`: in nobody's way, or not yet.
pub fn in_the_way(remains: &Remains, at: Position, y: f32, r: f32, turn: [f32; 2]) -> Option<Obstacle> {
    let kind = kind(remains.wreck);
    (kind.stops(at, r) && kind.sinks(at, y, r).is_none()).then(|| kind.stands(r, turn))
}

/// Where a body was that leaves a wreck.
pub struct Place {
    pub at: Position,
    /// The ground there.
    pub ground: Ground,
    /// The radius of the body that left it.
    pub radius: f32,
    /// The sine and cosine of half its turn about up.
    pub turn: [f32; 2],
    /// [`Wreck::lean`].
    pub lean: f32,
}

/// Where the wreck of a body at `at` comes to lie, `r` wide and turned by
/// `turn`: beside it, as it fell, or where it stood when that is off the map
/// (nothing may stand there) or in a cliff.
pub fn lies(remains: &Remains, at: Position, r: f32, turn: [f32; 2]) -> Position {
    let off = kind(remains.wreck).at;
    let off = about_up(turn).to_world([off[0] * r, 0.0, off[1] * r]);
    let to = Position {
        x: at.x + off[0],
        y: at.y + off[2],
    };
    let cell = |v: f32| ae_sdk::math::floor(v / CELL_SIZE) as i32;
    match ANYWHERE.fits(cell(to.x), cell(to.y)) {
        true => to,
        false => at,
    }
}

/// What may stand in any open cell of the map ([`MovementClass::fits`]).
const ANYWHERE: MovementClass = MovementClass {
    name: "",
    clearance_cells: 0,
    max_slope: i16::MAX as u32,
    radius: 0.0,
    speed: 0.0,
    min_depth: 0,
    max_depth: ANY_DEPTH,
    hover: false,
    crush: 0,
};

/// How a body leaves its wreck ([`leave`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum How {
    /// Its death has played: the wreck lies where the body fell.
    Fallen,
    /// Blown apart where it stood: the wreck flies apart as it comes, if its
    /// model can.
    Apart,
    /// Where it stood, already a heap (the `next` of its first wreck; one
    /// without a next sinks into the ground at once).
    Heap,
    /// A unit walked over the body while it died: as [`How::Heap`], where it
    /// fell (its body's smoke puff hides the swap).
    Crushed,
}

/// Whether the first wreck of these `remains` has a next one, a heap.
pub fn has_heap(remains: &Remains) -> bool {
    kind(remains.wreck).next.is_some()
}

/// A body leaves its wreck at `place`.
pub fn leave(tick: u64, remains: &Remains, place: Place, how: How) {
    let Place {
        at,
        ground,
        radius,
        turn: [sin, cos],
        lean,
    } = place;
    let first = kind(remains.wreck);
    let at = match how {
        How::Fallen | How::Crushed => lies(remains, at, radius, [sin, cos]),
        How::Apart | How::Heap => at,
    };
    let mut wreck = Wreck {
        model: remains.wreck,
        tick,
        ends: u64::MAX,
        sinks: 0,
        breaks: match how {
            How::Fallen => u64::MAX,
            How::Apart => tick,
            How::Heap | How::Crushed => 0,
        },
        radius,
        sin,
        cos,
        lean,
    };
    if matches!(how, How::Heap | How::Crushed) {
        match first.next {
            Some(next) => wreck.model = next,
            None => {
                // Into the ground at once.
                wreck.sinks = ae_sdk::ms_ticks(SINKS_MS);
                wreck.ends = tick + wreck.sinks;
                scripted(&wreck, &at, &ground).submit();
                return;
            }
        }
    }
    let kind = kind(wreck.model);
    let sinks = kind.sinks(at, ground.y, radius);
    // Its lowest point is what lies on the ground, or is on its way there.
    let ground = Ground {
        y: match sinks {
            Some(s) => s.y,
            None if kind.floats() => bed_at(at),
            None => ground.y,
        },
        ..ground
    };
    let mut spawn = scripted(&wreck, &at, &ground).with(&Health {
        hp: kind.health,
        max: kind.health,
    });
    match sinks {
        Some(sinks) => spawn = spawn.with(&sinks),
        None if kind.stops(at, radius) => spawn = spawn.with(&kind.stands(radius, [sin, cos])),
        None => {}
    }
    if let Some(cover) = kind.cover(&wreck, ground.y) {
        spawn = spawn.with(&cover);
    }
    spawn.submit();
}

/// A wreck with its script.
fn scripted(wreck: &Wreck, at: &Position, ground: &Ground) -> Spawn {
    Spawn::new()
        .with(wreck)
        .with(at)
        .with(ground)
        .with(&Script::default())
        .with(&Callins::default())
        .with(&FxSlots::default())
}

/// Wreck `e`, which was `w` and whose ground is at `foot`, is a `next` one
/// from `tick` on, in the same place: what it is then.
pub fn turn_into(e: Entity, w: &Wreck, next: u64, tick: u64, (at, foot): (Position, f32)) -> Wreck {
    let is = kind(next);
    let wreck = Wreck {
        model: next,
        tick,
        ends: u64::MAX,
        sinks: 0,
        breaks: 0,
        ..*w
    };
    add(
        e,
        &Health {
            hp: is.health,
            max: is.health,
        },
    );
    match is.stops(at, w.radius) {
        true => add(e, &is.stands(w.radius, [w.sin, w.cos])),
        false => remove::<Obstacle>(e),
    }
    match is.cover(&wreck, foot) {
        Some(cover) => add(e, &cover),
        None => remove::<Cover>(e),
    }
    wreck
}

/// Wreck `e` is there only to be seen: it stops no unit and no shot, and none
/// hits it.
pub fn no_longer_there(e: Entity) {
    remove::<Obstacle>(e);
    remove::<Health>(e);
    remove::<Cover>(e);
}

/// A dying unit that others went through this tick is no longer in the way:
/// it leaves its wreck crushed (`deaths`). (The wrecks are
/// [`crushed_wrecks`](crate::wreck_scripts::crushed_wrecks)', the props
/// `crush`'s.)
#[system(get(Wreck, Prop), reads_events(Crushed))]
pub fn trodden(run: &Run) {
    for c in run.events::<Crushed>() {
        let e = c.obstacle;
        if run.get_of::<Wreck>(e).is_none() && run.get_of::<Prop>(e).is_none() {
            remove::<Obstacle>(e);
        }
    }
}

/// The wrecks over the ground come down to it: a hull floods and goes under,
/// slowly at first, and sinks as fast as the water lets it; what fell from the air drops into the
/// water. After `ground_fixed`, which put them on the ground. It is told as it strikes the
/// ground ([`STRIKES`]): one that still holds its body's pose breaks up.
#[system(read(Wreck, Position), write(Sinking, Ground, Callins), get(Health))]
pub fn sink_wrecks(run: &Run) {
    let (wrecks, positions, ids) = (run.read::<Wreck>(), run.read::<Position>(), run.entities());
    let (sinking, grounds, posts) = (run.write::<Sinking>(), run.write::<Ground>(), run.write::<Callins>());
    let tick = run.tick();
    for i in run.rows() {
        let (w, p, s) = (&wrecks[i], positions[i], &mut sinking[i]);
        if s.over <= 0.0 {
            // (It lay down in the last tick, and was drawn on its way there in this one's frames.)
            remove::<Sinking>(ids[i]);
            continue;
        }
        let (kind, bed) = (kind(w.model), grounds[i].y);
        let (_, surface) = flight::water_at(p.x, p.y);
        kind.sink(s, s.y, surface, w.radius);
        s.fell = s.fell.min((s.y - bed).max(0.0));
        s.y = (s.y - s.fell).max(bed);
        s.over = s.y - bed;
        if s.over <= 0.0 {
            posts[i].post(STRIKES);
            if kind.stops(p, w.radius) && run.get_of::<Health>(ids[i]).is_some() {
                add(ids[i], &kind.stands(w.radius, [w.sin, w.cos]));
            }
            show(tick, LANDS, w, p, bed, ids[i]);
        }
        grounds[i].y = s.y;
        if (tick + ids[i].0).is_multiple_of(BUBBLES_EVERY) {
            bubbles(tick, w, p, grounds[i].y, 1.0, tick as u32 ^ ids[i].0 as u32);
        }
    }
}

/// The air that leaves the wreck `w` at `p`, its foot at the height `y` (`share` of what one that floods
/// loses): bubbles somewhere on their way up from it, and the froth where others
/// break. Nothing on dry land.
pub fn bubbles(tick: u64, w: &Wreck, p: Position, y: f32, share: f32, seed: u32) {
    let Some(surface) = flight::water_at(p.x, p.y).1 else {
        return;
    };
    let room = surface - y;
    if room <= 0.0 {
        return;
    }
    let part = |k: u32| ((seed ^ k.wrapping_mul(0x85eb_ca6b)).wrapping_mul(0x9e37_79b9) >> 16) as f32 / 65536.0;
    let off = |k: u32| w.radius * (part(k) - 0.5);
    let at = |x: f32, z: f32, scale: f32| effect::At::new([p.x + x, 0.0, p.y + z], scale, seed);
    if room > BUBBLES_RISE {
        let up = part(1) * (room - BUBBLES_RISE);
        let from = at(off(2), off(3), w.radius * (0.4 + 0.6 * share)).over(y + up);
        effect::spawn(tick, data::effect_id(BUBBLES), from);
    }
    if part(4) < FROTHS * share {
        effect::spawn(tick, data::effect_id(FROTH), at(off(5), off(6), w.radius).over(surface));
    }
}

/// `effect` on the wreck `w`, `e`, whose foot is at the height `y`.
fn show(tick: u64, effect: &str, w: &Wreck, p: Position, y: f32, e: Entity) {
    let seed = (tick as u32).wrapping_mul(0x9e37_79b9) ^ e.0 as u32;
    let at = effect::At::new([p.x, 0.2 * w.radius, p.y], w.radius, seed).over(y);
    effect::spawn(tick, data::effect_id(effect), at);
}

/// The tick's explosions off the wrecks they reach, as off the props
/// (`props::on_hit_props`). One with no health left is told (`KILLED`). One
/// that came this tick is what a death's blast left: that does not hurt it.
#[system(
    read(Wreck, Position, Ground),
    write(Health, Callins),
    get(Obstacle),
    reads_events(Explosion)
)]
pub fn on_hit_wrecks(run: &Run) {
    let all = run.events::<Explosion>();
    if all.is_empty() {
        return;
    }
    let (wrecks, positions, grounds, ids) = (
        run.read::<Wreck>(),
        run.read::<Position>(),
        run.read::<Ground>(),
        run.entities(),
    );
    let (healths, posts) = (run.write::<Health>(), run.write::<Callins>());
    let reach = Reach::new(all);
    let mut hits = Vec::new();
    for i in run.rows() {
        let (w, p, foot) = (&wrecks[i], &positions[i], grounds[i].y);
        let kind = kind(w.model);
        let o = kind.stands(w.radius, [w.sin, w.cos]);
        let tall = [foot, foot + kind.height * w.radius];
        let off = |at| off(at, tall, p, &o);
        reach.hits_neutral(ids[i], [p.x, foot, p.y], o.half + o.radius, off, &mut hits);
        if w.tick == run.tick() {
            hits.retain(|h| h.x.slot != Explosion::NO_SLOT);
        }
        let (total, _) = damage(&hits);
        if total == 0 || healths[i].hp == 0 {
            continue;
        }
        let hp = healths[i].hp.saturating_sub(total);
        healths[i].hp = hp;
        if hp == 0 {
            posts[i].post(callin::KILLED);
        } else if let Some(o) = run.get_of::<Obstacle>(ids[i]) {
            add(ids[i], &Obstacle { strength: hp, ..o });
        }
    }
}

/// The wrecks that stop shots sink with their ground.
#[system(read(Wreck, Ground, Cover))]
pub fn settle_wrecks(run: &Run) {
    let (wrecks, grounds, covers, ids) = (
        run.read::<Wreck>(),
        run.read::<Ground>(),
        run.read::<Cover>(),
        run.entities(),
    );
    for i in run.rows() {
        if (covers[i].foot - grounds[i].y).abs() >= SETTLES
            && let Some(cover) = kind(wrecks[i].model).cover(&wrecks[i], grounds[i].y)
        {
            add(ids[i], &cover);
        }
    }
}
