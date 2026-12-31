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
//! ([`under_ships`]). Its strength
//! there is its health: explosions take from it as from a prop's
//! ([`on_hit_wrecks`]), and a unit whose class crushes more than is left goes
//! through it ([`crate::wreck_scripts::crushed_wrecks`]). `cover` is the ellipsoid that stops shots.
//!
//! `script` says what becomes of it ([`crate::wreck_scripts`]): `"machine"`
//! cooks off, `"still"` (the default) does not. The scripts go by the rest:
//! `lasts_ms`, how long it lies (0: it stays); `next`, what it becomes at 0
//! health or run over, in the same place, so that a big thing is destroyed by
//! degrees (without one it goes into the ground); and `effect`, shown where
//! it is shot apart, after a puff of smoke (run over, it shows only the puff).

use crate::props::{CoverFile, damage, off, rad};
use crate::wreck_scripts::SINKS_MS;
use crate::{FxSlots, Health, MOVERS, Prop, Remains, SHIP, Wreck, data};
use ae_sdk::abi::name_id;
use ae_sdk::aim::Orientation;
use ae_sdk::nav::{ANY_DEPTH, CELL_SIZE, Crushed, Ground, MovementClass, Obstacle, Position, start_water};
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
        let sizes = k.radius > 0.0 && k.half >= 0.0 && k.height > 0.0;
        let finite = [k.radius, k.half, k.height, k.at[0], k.at[1]]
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
            lets_out: 0,
        }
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

fn about_up([sin, cos]: [f32; 2]) -> Orientation {
    Orientation {
        rot: [0.0, sin, 0.0, cos],
    }
}

/// What the wreck of a unit with these `remains` is to units, from the kill on:
/// the unit itself is it while it dies, so that none stands where the wreck will
/// lie, `at`. `None`: in nobody's way.
pub fn in_the_way(remains: &Remains, at: Position, r: f32, turn: [f32; 2]) -> Option<Obstacle> {
    let kind = kind(remains.wreck);
    (kind.way && !under_ships(at)).then(|| kind.stands(r, turn))
}

/// Whether what lies on the bed at `p` has water over it that ships float in: an
/// obstacle has no height, and would stop them too.
fn under_ships(p: Position) -> bool {
    let cell = |v: f32| ae_sdk::math::floor(v / CELL_SIZE) as i32;
    start_water(cell(p.x), cell(p.y)) >= MOVERS[SHIP].min_depth as i32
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
    let mut spawn = scripted(&wreck, &at, &ground).with(&Health {
        hp: kind.health,
        max: kind.health,
    });
    if kind.way && !under_ships(at) {
        spawn = spawn.with(&kind.stands(radius, [sin, cos]));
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
pub fn turn_into(e: Entity, w: &Wreck, next: u64, tick: u64, foot: f32) -> Wreck {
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
    match is.way {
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
