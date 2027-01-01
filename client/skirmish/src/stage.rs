//! The effect editor's stage (`ae-effects`, `bins/ae-client/src/effects.rs`):
//! one effect of the catalogue played over and over at one place on the map,
//! on a clock of its own, with no match. `ui/effects.rml` shows it
//! (`stage_ui.rs`).
//!
//! It is there when the client gives the `stage.*` settings, and nothing of it
//! runs in a match. Each frame ([`frame`]) the scene asks it for the effects'
//! clock and what starts; the scene draws that as it draws the sim's effects.
//!
//! The content's `effects.json` is looked at every [`LOOKS_EVERY`] seconds. One
//! that changed is played at once; one that does not parse is said to
//! ([`Stage::error`]) while the last good one goes on. What the file said when
//! the editor opened (or was last told to keep, [`Stage::keep`]) stays to
//! compare with.
//!
//! The panel edits what the file says ([`crate::edit`], [`crate::knobs`]), and
//! that is played as it changes; the file has it once it is saved
//! ([`Stage::save`]).
//!
//! The beam that stays on is no effect of the catalogue: here it is one more
//! ([`BEAM`]), with one layer, its line ([`Turn::beams`] is what the scene draws
//! as the sim's). What happens at an end of a line can be opened
//! ([`Stage::open_end`]): its parts take the place of the layers in the panel.
//!
//! A piece of the file plays as an effect does. A weapon ([`WEAPON`]) plays the
//! effect of its hit on the ground; `weapons.json` says which that is. The first
//! change made to it there gives the weapon an effect of its own
//! ([`Stage::own_hit`]), and the two files are saved one after the other
//! ([`Stage::save`]).

use crate::bursts::{self, Burst, Part};
use crate::edit::{Document, EFFECTS, View, WEAPONS};
use crate::effects::{
    self, Catalogue, DRAWN, FILE, Layer, LayerKind, MOST_BURSTS, MOST_SPARKS, PIECE, Shows, met, picture_at, surface,
};
use crate::feed;
use crate::fx::Placed;
use crate::knobs::{self, End, Knobs, Of, Row};
use ae_render_sdk::scene::Env;
use glam::{Quat, Vec3};
use serde_json::{Value, json};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

/// The files that are edited, by their places in the [`Document`].
pub const FILES: [&str; 2] = [FILE, "data/weapons.json"];
/// What starts the name of a weapon among what can be open ([`Stage::choose`]).
pub const WEAPON: &str = "weapon:";
/// Seconds between looks at the file.
const LOOKS_EVERY: f32 = 0.4;
/// Seconds an effect that only stops when it is told to is shown for, and the
/// pause after each.
const HELD_FOR: f32 = 4.0;
const PAUSE: f32 = 0.6;
/// Seconds a mark on the ground, and what a blast does to the water, are shown
/// for at least.
const MARK_FOR: f32 = 1.5;
/// What the beam that stays on (`steady` of the file) is called here.
pub const BEAM: &str = "steady_beam";
/// Seconds after it came on that its far end begins to move, how far that goes
/// (metres) and how long it takes there and back.
const MOVES_AFTER: f32 = 2.0;
const MOVES: f32 = 4.0;
const MOVES_IN: f32 = 2.0;
/// How far this side of what it shows the camera looks, of its distance; the
/// distance that has a shot whole in the picture, of its length, and the least.
const NEARER: f32 = 0.22;
const WHOLE: f32 = 1.1;
const LEAST_VIEW: f32 = 45.0;
/// How far from its middle a unit is hit, on the side the shot comes from, in its
/// radii; and how far to its side the beam goes there and back.
const CHEST: f32 = 0.3;
const CHEST_WIDE: f32 = 0.3;
/// The ends of a line that can be opened: where in a layer each is.
const ENDS: [&str; 2] = ["line.muzzle", "line.impact"];
/// How many play at once in a crowd, how far apart they are about (metres), and
/// over how many seconds they start.
const CROWD: u32 = 50;
const CROWD_APART: f32 = 12.0;
const CROWD_OVER: f32 = 1.5;
/// How much faster than life a paused effect gets back to where it was after
/// an edit.
const RUSH: f32 = 2.0;
/// The least time between two catalogues of a lever on its way, and how long
/// after its last move what it changed starts again, seconds.
const REMAKES_EVERY: f32 = 0.05;
const SETTLES: f32 = 0.3;

/// Where what breaks out on the unit's body is, from the joint that carries it:
/// forward, up and to the right in its radii (a spot of the sim's,
/// `games/skirmish/src/damage.rs`).
const BODY_FROM_JOINT: [f32; 3] = [0.36, 0.1, -0.1];

/// What of the window's width the timeline has not (`effects.rcss`: the panels
/// beside it, and what is before it in its lines), and the least it has, dp.
const NO_TRACK: f32 = 950.0;
const LEAST_TRACK: f32 = 200.0;

/// What starts the names of the effects that only aircraft have, but for their
/// engines'.
const AIRCRAFT: &str = "aircraft_";

const CHANGED_UNDER: &str =
    "The file was changed outside the editor, and that is what it has now. Undo brings your edits back.";

/// Where an effect plays.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    /// On the ground of the stage.
    Ground,
    /// At the end of the unit's gun.
    Gun,
    /// On the unit's body.
    Body,
    /// From the unit's gun to the stage.
    Shot,
}

impl Place {
    pub const ALL: [(Self, &'static str); 4] = [
        (Self::Ground, "ground"),
        (Self::Gun, "gun"),
        (Self::Body, "body"),
        (Self::Shot, "shot"),
    ];

    pub fn name(self) -> &'static str {
        Self::ALL.iter().find(|p| p.0 == self).expect("every place is listed").1
    }

    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.iter().find(|p| p.1 == name).map(|p| p.0)
    }
}

/// A unit that can be beside the stage: its name in the panel, its entity, how high
/// over the ground its middle is (an aircraft; 0: it stands), its radius and the
/// joint what breaks out on it stays on. It faces east, to the stage.
#[derive(Clone, Debug, PartialEq)]
struct Beside {
    name: String,
    entity: u64,
    lift: f32,
    radius: f32,
    joint: u32,
    /// Forward, up and to the right of its ground point (an aircraft: its middle),
    /// metres: where its shots leave, and the joint.
    gun: [f32; 3],
    body: [f32; 3],
}

impl Beside {
    /// The `;`-separated units of the `stage.units` setting: name, entity, lift, radius,
    /// joint, then `gun` and `body`.
    fn all(text: &str) -> Vec<Self> {
        let one = |s: &str| {
            let (name, rest) = s.split_once(',')?;
            let v: Vec<f32> = rest.split(',').filter_map(|v| v.parse().ok()).collect();
            let [entity, lift, radius, joint, a, b, c, x, y, z] = v[..] else {
                return None;
            };
            Some(Self {
                name: name.to_owned(),
                entity: entity as u64,
                lift,
                radius,
                joint: joint as u32,
                gun: [a, b, c],
                body: [x, y, z],
            })
        };
        text.split(';').filter_map(one).collect()
    }

    fn flies(&self) -> bool {
        self.lift > 0.0
    }
}

/// How hard an aircraft's engines can be had to run here, of their most.
pub const POWERS: [(&str, f32); 3] = [("idle", 0.0), ("half", 0.5), ("full", 1.0)];

/// One of the places the stage can be: the point, where the unit beside it stands,
/// and how far shots may go from there and to where.
#[derive(Clone, Debug, PartialEq)]
struct Site {
    at: [f32; 3],
    stands: [f32; 3],
    shots: Vec<(f32, [f32; 3])>,
}

/// Where a unit is shown (x, z), and its turn.
type Shown = ([f32; 2], [f32; 4]);

/// Where the stage's units are: the one that is there of those that fire (x, z), with
/// the ground's height, its own and its engines' power if it flies, and the one that is
/// hit with its turn, where it is shown.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Laid {
    unit: Option<(u64, [f32; 2], Option<[f32; 3]>)>,
    target: Option<(u64, Option<Shown>)>,
}

/// How the game plays an effect: where, at which scale, how high.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Usual {
    place: Place,
    scale: f32,
    lift: f32,
}

/// A layer of what plays, on the timeline.
#[derive(Clone, Debug, PartialEq)]
pub struct Track {
    /// Seconds from the start: when the first of it shows, and the last is gone.
    pub start: f32,
    pub end: f32,
    /// What it looks like on its way, [`CELLS`] colours.
    pub cells: Vec<String>,
    /// The picture it has, or the first of its piece's.
    pub picture: Option<&'static str>,
}

/// The colours a [`Track`] is drawn in.
pub const CELLS: usize = 16;

/// A piece in the panel's list: its name, how many effects have it, a picture.
#[derive(Clone, Debug, PartialEq)]
pub struct Piece {
    pub name: String,
    pub used: usize,
    pub picture: Option<&'static str>,
}

/// What the scene does this frame.
#[derive(Debug, Default)]
pub struct Turn {
    /// The effects' clock.
    pub now: f32,
    /// What it plays from now on is another catalogue ([`crate::fx::show`]).
    pub cat: Option<&'static Catalogue>,
    /// What played is over, and what it left on the ground goes.
    pub over: bool,
    /// Its live particles go too.
    pub wipe: bool,
    /// What starts, and when.
    pub starts: Vec<(u32, Placed, f32)>,
    /// The beams that are on: who fires, from where to where.
    pub beams: Vec<(u64, [f32; 3], [f32; 3])>,
    /// Shots here meet water, at this height.
    pub water: Option<f32>,
}

/// A list of the panel: the one of it that is selected, those that are off, and
/// the one that alone is on.
#[derive(Debug, Default)]
struct Listed {
    selected: usize,
    muted: BTreeSet<usize>,
    solo: Option<usize>,
}

impl Listed {
    /// Whether the `k`th is on, and on alone.
    fn on(&self, k: usize) -> (bool, bool) {
        match self.solo {
            Some(solo) => (solo == k, solo == k),
            None => (!self.muted.contains(&k), false),
        }
    }

    /// There are only `n`.
    fn fewer(&mut self, n: usize) {
        self.muted.retain(|k| *k < n);
        self.solo = self.solo.filter(|k| *k < n);
        self.selected = self.selected.min(n.saturating_sub(1));
    }
}

pub struct Stage {
    at: [f32; 3],
    /// Where its shots may go: how far that is, metres, and the point; and which
    /// of them they go to.
    shots: Vec<(f32, [f32; 3])>,
    pub shot: usize,
    /// The units that can be beside it, which one is, and where that stands.
    units: Vec<Beside>,
    beside: usize,
    stands: [f32; 3],
    /// How hard its engines run, of their most.
    pub power: f32,
    /// The unit its shots hit.
    target: Option<u64>,
    /// The stage at the water while it is on the land, and the other way round.
    other: Option<Site>,
    laid: Option<Laid>,
    /// The file as last read well, and as it was to compare with.
    now: &'static Catalogue,
    before: &'static Catalogue,
    /// The bytes of each file last looked at, and what is wrong with them.
    bytes: [Vec<u8>; 2],
    pub error: Option<String>,
    weapons_error: Option<String>,
    /// The files as the panel edits them, once the effects' was read well.
    file: Option<Document>,
    /// What went wrong with an edit or with saving.
    pub trouble: Option<String>,
    /// What was last given to save, and of which file, until that is seen to say
    /// it; then what is to be saved after it.
    sent: Option<(usize, String)>,
    after: Option<(usize, String)>,
    /// The list of layers to add is out.
    pub adding: bool,
    /// The panel lists the effects, not the pieces.
    pub lists_effects: bool,
    /// The effect's layers, and the parts of the burst that is open.
    list: Listed,
    parts: Listed,
    /// The end of the selected layer's line that is open, of [`ENDS`].
    end: Option<&'static str>,
    /// The colour or the curve whose levers are out.
    open: Option<String>,
    /// The point of the open curve that has the levers, and the one that is
    /// dragged.
    point: usize,
    grab: Option<Grab>,
    /// Edited since [`Self::now`] was made of it, and when that was.
    edited: bool,
    made_at: f32,
    /// Seconds until what an edit changed starts again.
    settle: Option<f32>,
    /// Seconds since the editor opened.
    real: f32,
    looked: f32,
    /// The unit's radius, the scale of much that it does.
    radius: f32,
    /// How the game's weapons play their effects, by name.
    usual: BTreeMap<String, Usual>,
    /// Which of its weapons fire each line.
    weapons: BTreeMap<String, Vec<String>>,
    /// The weapons' file as it was to compare with.
    before_weapons: Value,
    /// The weapon that is open: [`Self::effect`] is its hit's.
    weapon: Option<String>,
    effect: String,
    /// Where on the timeline the pointer took a layer (dp), and when that
    /// started; the timeline stays as long as it was while it is dragged.
    held: Option<(f32, f32)>,
    stays: Option<f32>,
    /// The timeline's length on the screen, dp.
    pub wide: f32,
    /// It plays the file as it was.
    pub shows_before: bool,
    /// Where instead of where the game plays it.
    place: Option<Place>,
    /// On the water: the layers that show there, at the shore if the map has one.
    pub water: bool,
    /// How far under it, metres.
    depth: f32,
    /// It hits a unit.
    pub armour: bool,
    pub crowd: bool,
    /// Times the scale the game gives it.
    pub size: f32,
    pub speed: f32,
    pub playing: bool,
    /// Seconds still to wait before the first start.
    wait: f32,
    /// It stops once it is this old.
    hold: Option<f32>,
    /// On its way back to [`Self::hold`] after an edit.
    rush: bool,
    clock: f32,
    /// When what plays started.
    t0: f32,
    plays: u32,
    /// The particles it has made since.
    made: u32,
    /// Start again; what it plays is to be made again first.
    again: bool,
    stale: bool,
}

/// A curve's point under the pointer: where that took it, and where the point
/// was then.
struct Grab {
    x: f32,
    y: f32,
    at: [f64; 2],
}

thread_local! {
    static STAGE: RefCell<Option<Stage>> = const { RefCell::new(None) };
}

/// Set the stage, at the first declaration with its settings.
pub fn start(env: &Env) {
    if env.setting("stage.at").is_none() || is_on() {
        return;
    }
    let read = ae_render_sdk::content::read;
    let mut stage = Stage::new(&|key| env.setting(key), crate::fx::catalogue());
    stage.look(EFFECTS, read(FILES[EFFECTS]));
    stage.look(WEAPONS, read(FILES[WEAPONS]));
    // (A piece or a weapon is none of the game's effects.)
    let hold = stage.hold;
    stage.choose(env.setting("stage.effect").unwrap_or_default());
    match env.setting("stage.hits") {
        Some("unit") => _ = stage.hits(met::UNIT),
        Some("water") => _ = stage.hits(met::WATER),
        _ => {}
    }
    stage.hold = hold;
    if let Some(k) = stage
        .units
        .iter()
        .position(|u| Some(&*u.name) == env.setting("stage.unit"))
    {
        stage.set_unit(k);
    }
    // (For a picture: `--set stage.layer=2`, `--set stage.adding=1`.)
    stage.select(env.setting("stage.layer").and_then(|k| k.parse().ok()).unwrap_or(0));
    stage.adding = env.setting("stage.adding").is_some();
    // (For pictures: `--set stage.end=line.impact`, `--hits unit`.)
    stage.open_end(env.setting("stage.end").unwrap_or_default());
    STAGE.set(Some(stage));
}

/// Whether this is the editor.
pub fn is_on() -> bool {
    STAGE.with_borrow(Option::is_some)
}

/// `f` on the stage, in the editor.
pub fn with<R>(f: impl FnOnce(&mut Stage) -> R) -> Option<R> {
    STAGE.with_borrow_mut(|s| s.as_mut().map(f))
}

/// The scene's turn, `dt` seconds after the last (`None`: a match).
pub fn frame(dt: f32) -> Option<Turn> {
    with(|s| {
        s.looked += dt;
        if s.looked >= LOOKS_EVERY {
            s.looked = 0.0;
            for (k, file) in FILES.into_iter().enumerate() {
                s.look(k, ae_render_sdk::content::read(file));
            }
        }
        s.turn(dt)
    })
}

/// Whether the stage's units moved since the last frame.
pub fn moved() -> bool {
    with(Stage::moved).unwrap_or(false)
}

/// The rows of the render world with the stage's units where it has them.
pub fn lay(rows: &mut Vec<feed::Row<'_>>) {
    with(|s| s.lay(rows));
}

/// The particles this frame's effects made.
pub fn made(particles: u32) {
    with(|s| s.made += particles);
}

impl Stage {
    fn new<'a>(setting: &dyn Fn(&str) -> Option<&'a str>, cat: &'static Catalogue) -> Self {
        let numbers = |key: &str| -> Vec<f64> {
            let text = setting(key).unwrap_or_default();
            text.split(',').filter_map(|v| v.trim().parse().ok()).collect()
        };
        let number = |key: &str| setting(key).and_then(|v| v.parse::<f32>().ok());
        let point = |key: &str| match numbers(key)[..] {
            [x, y, z] => [x, y, z].map(|v| v as f32),
            _ => [0.0; 3],
        };
        let at = point("stage.at");
        let units = Beside::all(setting("stage.units").unwrap_or_default());
        let shots = |key: &str| -> Vec<(f32, [f32; 3])> {
            (setting(key).unwrap_or_default().split(';'))
                .filter_map(|s| {
                    let v: Vec<f32> = s.split(',').filter_map(|v| v.parse().ok()).collect();
                    let [range, x, y, z] = v[..] else { return None };
                    Some((range, [x, y, z]))
                })
                .collect()
        };
        let other = match numbers("stage.shore")[..] {
            [x, y, z, a, b, c] => Some(Site {
                at: [x, y, z].map(|v| v as f32),
                stands: [a, b, c].map(|v| v as f32),
                shots: shots("stage.shore_shots"),
            }),
            _ => None,
        };
        let shots = shots("stage.shots");
        let shot = number("stage.range").and_then(|range| shots.iter().position(|s| s.0 == range));
        let radius = units.first().map_or(1.0, |u| u.radius);
        let first = cat.effects.iter().find(|e| !e.layers.is_empty());
        // (A weapon is opened once its file is read.)
        let there = |e: &&str| *e == BEAM || cat.effect(e).is_some();
        let effect = setting("stage.effect").filter(there).map(String::from);
        let mut stage = Self {
            at,
            shots,
            shot: shot.unwrap_or(0),
            units,
            beside: 0,
            stands: point("stage.stands"),
            power: number("stage.power").unwrap_or(1.0).clamp(0.0, 1.0),
            target: setting("stage.target").and_then(|v| v.parse().ok()),
            other,
            laid: None,
            now: cat,
            before: cat,
            bytes: Default::default(),
            error: None,
            weapons_error: None,
            file: None,
            trouble: None,
            sent: None,
            after: None,
            adding: false,
            lists_effects: !effect.as_deref().is_some_and(|e| e.starts_with(PIECE)),
            list: Listed::default(),
            parts: Listed::default(),
            end: None,
            open: None,
            point: 0,
            grab: None,
            edited: false,
            made_at: 0.0,
            settle: None,
            real: 0.0,
            looked: LOOKS_EVERY,
            radius,
            usual: usual(&Value::Null, radius),
            weapons: BTreeMap::new(),
            before_weapons: Value::Null,
            weapon: None,
            held: None,
            stays: None,
            wide: LEAST_TRACK,
            effect: effect.or_else(|| first.map(|e| e.name.clone())).unwrap_or_default(),
            shows_before: false,
            place: None,
            water: false,
            depth: number("stage.depth").unwrap_or(0.0),
            armour: false,
            crowd: setting("stage.crowd").is_some_and(|v| v != "0"),
            size: number("stage.size").unwrap_or(1.0),
            speed: number("stage.speed").unwrap_or(1.0),
            playing: true,
            wait: number("stage.wait").unwrap_or(0.0),
            hold: number("stage.hold"),
            rush: false,
            clock: 0.0,
            t0: 0.0,
            plays: 0,
            made: 0,
            again: true,
            stale: false,
        };
        stage.set_unit(stage.own_unit());
        stage
    }

    /// The file `k` of [`FILES`] is `bytes` now (`None`: there is none).
    fn look(&mut self, k: usize, bytes: Option<Vec<u8>>) {
        let Some(bytes) = bytes else {
            *self.wrong(k) = Some(format!("no {} in the content", FILES[k]));
            return;
        };
        if bytes == self.bytes[k] {
            return;
        }
        if self
            .sent
            .as_ref()
            .is_some_and(|(n, s)| *n == k && s.as_bytes() == bytes)
        {
            // The panel's own: what it changed since then goes on.
            self.bytes[k] = bytes;
            *self.wrong(k) = None;
            if let (Some(file), Some((_, text))) = (&mut self.file, self.sent.take()) {
                file.wrote(k, text);
            }
            return;
        }
        if k == WEAPONS && self.file.is_none() {
            // Its turn comes once the effects' file was read well.
            return;
        }
        let text = String::from_utf8_lossy(&bytes).into_owned();
        self.bytes[k] = bytes;
        if k == WEAPONS {
            return self.look_weapons(text);
        }
        let parsed = Catalogue::parse(text.as_bytes());
        self.error = parsed.as_ref().err().cloned();
        let Ok(cat) = parsed else { return };
        // (It parsed as a catalogue: it is JSON.)
        self.trouble = self.unsaved_in(k).then(|| CHANGED_UNDER.into());
        match &mut self.file {
            Some(file) => drop(file.take(EFFECTS, text)),
            None => self.file = Document::new(text).ok(),
        }
        self.edited = false;
        if cat != *self.now {
            self.now = kept(cat);
            self.fewer();
            if !self.shows_before {
                self.changed();
            }
        }
    }

    fn look_weapons(&mut self, text: String) {
        let unsaved = self.unsaved_in(WEAPONS);
        let Some(file) = &mut self.file else { return };
        let first = file.weapons().is_null();
        let taken = file.take(WEAPONS, text);
        self.weapons_error = taken.err().map(|e| format!("{}: {e}", FILES[WEAPONS]));
        if self.weapons_error.is_some() {
            return;
        }
        if first {
            self.before_weapons = file.weapons().clone();
        }
        if unsaved {
            self.trouble = Some(CHANGED_UNDER.into());
        }
        self.weapons_changed();
    }

    /// What is wrong with the file `k`.
    fn wrong(&mut self, k: usize) -> &mut Option<String> {
        match k {
            WEAPONS => &mut self.weapons_error,
            _ => &mut self.error,
        }
    }

    /// The first thing that is wrong with the files.
    pub fn errors(&self) -> Option<&str> {
        self.error.as_deref().or(self.weapons_error.as_deref())
    }

    /// The weapons' file says something else: who plays what, and how large.
    fn weapons_changed(&mut self) {
        let was = (self.effect.clone(), self.usual());
        let weapons = self.file.as_ref().map_or(&Value::Null, |f| f.weapons());
        self.usual = usual(weapons, self.radius);
        self.weapons = firing(weapons);
        self.fewer();
        if was != (self.effect.clone(), self.usual()) {
            self.changed();
        }
    }

    /// The effect of the hit of the weapon `name`, one that can be changed here:
    /// of a shot that is no laser.
    fn hit(&self, name: &str) -> Option<String> {
        let now = self.file.as_ref()?.weapons();
        let all = if self.shows_before { &self.before_weapons } else { now };
        hit_of(all["weapons"].get(name)?).map(String::from)
    }

    /// The weapons that can be opened.
    pub fn armed(&self) -> Vec<String> {
        let all = self.file.as_ref().and_then(|f| f.weapons()["weapons"].as_object());
        let all = all.into_iter().flatten().filter(|(_, w)| hit_of(w).is_some());
        all.map(|(name, _)| name.clone()).collect()
    }

    /// Layers were added or moved, and which was meant is not known.
    fn fewer(&mut self) {
        if let Some(hit) = self.weapon.as_ref().and_then(|w| self.hit(w)) {
            self.effect = hit;
        }
        let layers = if self.is_beam() { 1 } else { self.edits().len() };
        self.list.fewer(layers);
        match self.burst() {
            Some((_, b)) => self.parts.fewer(b.parts().len()),
            None => self.close_end(),
        }
    }

    /// It plays the beam that stays on.
    pub fn is_beam(&self) -> bool {
        self.effect == BEAM
    }

    /// The file has a beam that stays on.
    pub fn has_beam(&self) -> bool {
        self.file.as_ref().is_some_and(|f| f.now()["steady"].is_object())
    }

    /// The piece that is open, by name.
    pub fn piece(&self) -> Option<&str> {
        self.effect.strip_prefix(PIECE)
    }

    pub fn weapon(&self) -> Option<&str> {
        self.weapon.as_deref()
    }

    /// What is open, as [`Self::choose`] takes it.
    pub fn open_now(&self) -> String {
        match &self.weapon {
            Some(w) => format!("{WEAPON}{w}"),
            None => self.effect.clone(),
        }
    }

    /// The effect's layers as the file is edited to have them.
    pub fn edits(&self) -> &[Value] {
        self.file.as_ref().map_or(&[], |f| f.layers(&self.effect))
    }

    /// The selected layer. (The beam's is made of what the file says of it.)
    fn layer(&self) -> Option<Value> {
        match self.is_beam() {
            true => Some(json!({"line": self.file.as_ref()?.now().get("steady")?})),
            false => self.edits().get(self.list.selected).cloned(),
        }
    }

    /// The burst that is open, and its name.
    fn burst(&self) -> Option<(String, Burst)> {
        let layer = self.layer()?;
        let name = knobs::walk(&layer, self.end?)?.as_str()?;
        Some((name.into(), Burst::read(self.file.as_ref()?.now(), name)?))
    }

    /// The part of it that is selected.
    fn part(&self, b: &Burst) -> Part {
        b.parts().get(self.parts.selected).copied().unwrap_or(Part::Flare)
    }

    /// The list that the panel shows.
    fn listed(&mut self) -> &mut Listed {
        match self.end {
            Some(_) => &mut self.parts,
            None => &mut self.list,
        }
    }

    /// `f` of the rows of what is selected.
    fn ask<R>(&self, f: impl FnOnce(&Knobs) -> Option<R>) -> Option<R> {
        let file = self.file.as_ref()?;
        let [beams, plasmas, bursts, sparks, kinds] =
            ["beams", "plasmas", "bursts", "sparks", "particles"].map(|s| file.names(s));
        let mut end = End::default();
        let held = self.is_beam() || file.held(&self.effect);
        let (layer, base, of, others);
        if let Some((name, b)) = self.burst() {
            let part = self.part(&b);
            (layer, base) = b.edited(part, file.now());
            of = part.of();
            let spark = layer["of"].as_str().filter(|_| of == Of::Spray);
            let mut all = spark.map_or(Vec::new(), |s| bursts::sends(file.now(), s));
            all.retain(|n| *n != name);
            others = all;
            end = End {
                gun: self.end == Some(ENDS[0]),
                sparks: &sparks,
                kinds: &kinds,
                like: bursts::like(file.now(), &name).unwrap_or_default(),
                own_list: b.own_list(part),
                others: &others,
                hits: match (self.armour, self.water) {
                    (true, _) => "unit",
                    (_, true) => "water",
                    _ => "ground",
                },
            };
        } else {
            layer = self.layer()?;
            base = match layer["particles"].as_str() {
                Some(k) => file.kind(k).cloned(),
                None => layer.get("picture").map(|_| effects::blank().clone()),
            };
            of = match () {
                () if self.is_beam() => Of::Beam,
                () if layer.get("piece").is_some() => Of::Piece,
                () => Of::Layer,
            };
        }
        f(&Knobs {
            layer: &layer,
            base: base.as_ref(),
            held,
            beams: &beams,
            plasmas: &plasmas,
            bursts: &bursts,
            curves: file.curves(),
            point: self.point,
            of,
            game: self.usual().scale.into(),
            end,
        })
    }

    /// The burst that is open, by name.
    pub fn end(&self) -> Option<String> {
        self.burst().map(|b| b.0)
    }

    /// Open the end `id` of the selected line.
    pub fn open_end(&mut self, id: &str) {
        self.close_end();
        self.end = ENDS.into_iter().find(|e| *e == id);
        self.fewer();
    }

    /// Back to the layers, with all its parts on.
    pub fn close_end(&mut self) {
        let parts = std::mem::take(&mut self.parts);
        if self.end.take().is_some() {
            self.open = None;
        }
        if !parts.muted.is_empty() || parts.solo.is_some() {
            self.changed();
        }
    }

    /// Who else has the burst `name` than what plays: the effects whose lines
    /// end in it (with their weapons), and the bursts that are like it.
    fn sharing(&self, name: &str) -> (Vec<String>, Vec<String>) {
        let Some(file) = &self.file else {
            return Default::default();
        };
        let end = self.end.unwrap_or(ENDS[0]);
        let has = |l: &Value, but: Option<&str>| {
            let mut ends = ENDS.iter().filter(|e| Some(**e) != but);
            ends.any(|e| knobs::walk(l, e).is_some_and(|n| n == name))
        };
        let but = |effect: &str| (effect == self.effect).then_some(end);
        let effects = file.names("effects").into_iter();
        // (Pieces have no lines.)
        let mut all: Vec<String> = effects
            .filter(|e| file.layers(e).iter().any(|l| has(l, but(e))))
            .collect();
        if has(&json!({"line": file.now()["steady"]}), but(BEAM)) {
            all.push(BEAM.into());
        }
        let all = all.iter().map(|e| self.fired(e)).collect();
        (all, bursts::builds_on(file.now(), name))
    }

    /// The effect `name` with the weapons that fire it.
    fn fired(&self, name: &str) -> String {
        match self.weapons.get(name) {
            Some(by) => format!("{name} ({})", by.join(", ")),
            None => name.into(),
        }
    }

    /// What there is to know of the burst that is open, and whether something
    /// else has it too.
    pub fn note(&self) -> Option<(String, bool)> {
        let name = self.end()?;
        let (all, like) = self.sharing(&name);
        let mut text = match all.is_empty() {
            true => format!("Only {} plays it.", self.fired(&self.effect)),
            false => format!("Changes {} too.", all.join(", ")),
        };
        if !like.is_empty() {
            let like = like.join(", ");
            text += &format!(" What starts from it changes too, but for its own values: {like}.");
        }
        if let Some(of) = bursts::like(self.file.as_ref()?.now(), &name) {
            text += &format!(" It starts from {of}: a bright label is its own value, × gives {of}'s back.");
        }
        Some((text, !(all.is_empty() && like.is_empty())))
    }

    /// The names in the panel's list: the layers', or the open burst's parts'.
    pub fn list(&self) -> Vec<(String, bool, bool)> {
        let texts: Vec<String> = match self.burst() {
            Some((_, b)) => (b.parts().into_iter()).map(|p| b.describe(p, self.is_beam())).collect(),
            None if self.is_beam() => vec!["beam that stays on".into()],
            None => self.rows_of().iter().map(|r| self.said(r)).collect(),
        };
        let of = if self.end.is_some() { &self.parts } else { &self.list };
        let one = |(k, text)| {
            let (on, alone) = of.on(k);
            (text, on, alone)
        };
        texts.into_iter().enumerate().map(one).collect()
    }

    /// The entry of what plays.
    fn entry(&self) -> Option<&'static effects::Effect> {
        let cat = self.catalogue();
        cat.effect(&self.effect).map(|e| &cat.effects[e as usize])
    }

    /// The layers of what plays, those that each layer of the file is.
    fn rows_of(&self) -> Vec<(&'static effects::Named, Vec<&'static Layer>)> {
        let Some(e) = self.entry() else { return Vec::new() };
        let of = |k: usize| e.layers.iter().filter(|l| l.row as usize == k).collect();
        e.rows.iter().enumerate().map(|(k, n)| (n, of(k))).collect()
    }

    /// One of those in a few words.
    fn said(&self, (named, layers): &(&effects::Named, Vec<&Layer>)) -> String {
        match (&named.piece, &layers[..]) {
            (Some(piece), _) => plain(piece),
            (None, [l, ..]) => describe(self.catalogue(), l, named.name.as_deref()),
            (None, []) => "nothing".into(),
        }
    }

    /// The same on the timeline.
    pub fn tracks(&self) -> Vec<Track> {
        if self.end.is_some() || self.is_beam() {
            return Vec::new();
        }
        let cat = self.catalogue();
        let track = |(_, layers): (_, Vec<&Layer>)| {
            let spans: Vec<_> = layers.iter().map(|l| self.span(l)).collect();
            let start = spans.iter().map(|s| s.0).fold(f32::INFINITY, f32::min);
            let end = spans.iter().map(|s| s.1).fold(0.0, f32::max);
            let start = if start.is_finite() { start } else { 0.0 };
            let all: Vec<_> = layers.iter().copied().zip(spans).collect();
            Track {
                start,
                end,
                cells: cells(cat, &all, start, end),
                picture: layers.iter().find_map(|l| picture_of(cat, l)),
            }
        };
        self.rows_of().into_iter().map(track).collect()
    }

    /// The seconds the timeline shows.
    pub fn shown(&self) -> f32 {
        self.stays.unwrap_or(1.05 * self.length().max(0.2))
    }

    /// The pointer, at `x`, is on layer `k` of the timeline.
    pub fn hold_track(&mut self, k: usize, x: f32) {
        self.select(k);
        let delay = self.layer().map_or(0.0, |l| l["delay"].as_f64().unwrap_or(0.0));
        (self.held, self.stays) = (Some((x, delay as f32)), None);
    }

    /// It has gone to `x`, and when the layer starts with it.
    pub fn drag_track(&mut self, x: f32) {
        let Some((from, delay)) = self.held else { return };
        let long = *self.stays.get_or_insert(self.shown());
        let to = (delay + (x - from) / self.wide * long).max(0.0);
        self.change("delay", |k| k.typed("delay", &format!("{to:.2}")));
    }

    /// The window's width, dp: the timeline has what the panels leave.
    pub fn fit(&mut self, window: f32) {
        self.wide = (window - NO_TRACK).max(LEAST_TRACK);
    }

    pub fn drop_track(&mut self) {
        (self.held, self.stays) = (None, None);
        self.remake();
    }

    /// The pieces, with how many effects have each.
    pub fn pieces(&self) -> Vec<Piece> {
        let Some(file) = &self.file else { return Vec::new() };
        let cat = self.now;
        let one = |name: String| Piece {
            used: self.used(&name).len(),
            picture: (cat.effect(&format!("{PIECE}{name}")))
                .and_then(|e| cat.effects[e as usize].layers.iter().find_map(|l| picture_of(cat, l))),
            name,
        };
        file.names("pieces").into_iter().map(one).collect()
    }

    /// The effects that have the piece `name`, a weapon's hit as the weapon.
    pub fn used(&self, name: &str) -> Vec<String> {
        let Some(file) = &self.file else { return Vec::new() };
        let mut names = file.names("effects");
        names.retain(|e| file.layers(e).iter().any(|l| l["piece"] == name));
        let by = |e: &String| {
            let armed = self.armed();
            let all: Vec<_> = (armed
                .iter()
                .filter(|w| hit_of(&file.weapons()["weapons"][w]) == Some(e)))
            .map(|w| plain(w))
            .collect();
            if all.is_empty() { plain(e) } else { all.join(", ") }
        };
        names.iter().map(by).collect()
    }

    /// A new piece with nothing in it.
    pub fn new_piece(&mut self) {
        let Some(file) = &self.file else { return };
        let name = bursts::unused(&file.now()["pieces"], "piece");
        self.put_piece("new piece", &name, json!({"layers": []}));
        self.adding = true;
    }

    /// The open piece once more under another name.
    pub fn copy_piece(&mut self) {
        let (Some(file), Some(name)) = (&self.file, self.piece()) else {
            return;
        };
        let new = bursts::unused(&file.now()["pieces"], name);
        let whole = file.now()["pieces"][name].clone();
        self.put_piece("copy piece", &new, whole);
    }

    fn put_piece(&mut self, what: &str, name: &str, piece: Value) {
        let then = format!("{PIECE}{name}");
        let put = |file: &mut Value| {
            if !file["pieces"].is_object() {
                file["pieces"] = json!({});
            }
            file["pieces"][name] = piece;
        };
        if self.edit_to(Some(then.clone()), &[], what, put) {
            self.remake();
            self.choose(&then);
        }
    }

    /// The open piece is called `to` from now on, by all that have it too.
    pub fn rename_piece(&mut self, to: &str) {
        let (Some(file), Some(name)) = (&self.file, self.piece()) else {
            return;
        };
        let (name, to) = (name.to_owned(), as_name(to));
        if to == name || to.is_empty() {
            return;
        }
        if file.entry("pieces", &to).is_some() {
            self.trouble = Some(format!("There is a piece {} already.", plain(&to)));
            return;
        }
        let then = format!("{PIECE}{to}");
        let named = self.edit_to(Some(then.clone()), &[], "rename piece", |file| {
            if let Some(all) = file["pieces"].as_object_mut()
                && let Some(piece) = all.remove(&name)
            {
                all.insert(to.clone(), piece);
            }
            for l in (file["effects"].as_array_mut().into_iter().flatten())
                .filter_map(|e| e["layers"].as_array_mut())
                .flatten()
                .filter(|l| l["piece"] == *name)
            {
                l["piece"] = to.clone().into();
            }
        });
        if named {
            self.remake();
            self.choose(&then);
        }
    }

    /// The open piece goes, if nothing has it.
    pub fn drop_piece(&mut self) {
        let Some(name) = self.piece().map(String::from) else {
            return;
        };
        let by = self.used(&name);
        if !by.is_empty() {
            self.trouble = Some(format!("{} has it: take it off there first.", by.join(", ")));
            return;
        }
        let all = self.pieces();
        let other = all
            .iter()
            .find(|p| p.name != name)
            .map(|p| format!("{PIECE}{}", p.name));
        let first = || self.now.effects.first().map(|e| e.name.clone());
        let Some(then) = other.or_else(first) else { return };
        let dropped = self.edit_to(Some(then.clone()), &["pieces"], "drop piece", |all| {
            drop(all.as_object_mut().and_then(|all| all.remove(&name)));
        });
        if dropped {
            self.remake();
            self.choose(&then);
        }
    }

    /// Open the piece that the selected layer is.
    pub fn open_piece(&mut self) {
        let piece = self
            .layer()
            .and_then(|l| Some(format!("{PIECE}{}", l["piece"].as_str()?)));
        if let Some(piece) = piece {
            self.choose(&piece);
        }
    }

    /// The selected layer is a piece of its own from now on, a copy of the one it
    /// was.
    pub fn own_piece(&mut self) {
        let was = self.layer().and_then(|l| Some(l["piece"].as_str()?.to_owned()));
        let (Some(was), Some(file)) = (was, &self.file) else {
            return;
        };
        let new = bursts::unused(&file.now()["pieces"], &was);
        let k = self.list.selected;
        let to = new.clone();
        // (The effect may be a new one too: then that is the edit.)
        if self.edit("own piece", |layers| layers[k]["piece"] = to.into()) {
            self.file
                .as_mut()
                .expect("it was edited")
                .amend(|file| file["pieces"][&new] = file["pieces"][&was].clone());
            self.remake();
            self.fewer();
        }
    }

    /// What there is to know of the weapon or the piece that is open.
    pub fn about(&self) -> Option<String> {
        if let Some(name) = self.piece() {
            let by = self.used(name);
            return Some(match by.is_empty() {
                true => "No weapon has it yet. Open one on the left and add it there.".into(),
                false => format!("Changes {} too.", by.join(", ")),
            });
        }
        let weapon = self.weapon.as_ref()?;
        let text = match self.is_own(weapon) {
            true => "Its hit on the ground. Only this weapon plays it.".to_owned(),
            false => format!(
                "Its hit on the ground, {}, which others may play too: the first change here gives {} its own.",
                plain(&self.effect),
                plain(weapon)
            ),
        };
        Some(text)
    }

    /// What can be added to that.
    pub fn addable(&self) -> Vec<String> {
        let names = |s: &str| self.file.as_ref().map_or(Vec::new(), |f| f.names(s));
        match self.end {
            Some(_) => bursts::more(&names("sparks"), &names("particles")),
            // (A piece's are pictures: [`Self::more_pictures`].)
            None if self.piece().is_some() => vec!["scar".into()],
            None => knobs::MARKS.map(String::from).into(),
        }
    }

    /// The pictures that can be added, and the pieces.
    pub fn more_pictures(&self) -> Vec<&'static str> {
        match self.piece() {
            Some(_) => knobs::every_picture().collect(),
            None => Vec::new(),
        }
    }

    pub fn more_pieces(&self) -> Vec<Piece> {
        match self.end.is_some() || self.is_beam() || self.piece().is_some() {
            true => Vec::new(),
            false => {
                let mut all = self.pieces();
                if !self.file.as_ref().is_some_and(|f| f.held(&self.effect)) {
                    all.retain(|p| !self.never_ends(&p.name));
                }
                all
            }
        }
    }

    /// Whether the piece goes on for as long as a script holds what has it: no
    /// other effect may.
    fn never_ends(&self, piece: &str) -> bool {
        let e = self.now.effect(&format!("{PIECE}{piece}"));
        e.is_some_and(|e| self.now.effects[e as usize].layers.iter().any(Layer::is_endless))
    }

    /// The host could not save, and says `why`.
    pub fn not_saved(&mut self, why: &str) {
        (self.sent, self.after) = (None, None);
        self.trouble = Some(format!("Not saved: {why}"));
    }

    /// The rows in the panel of what is selected.
    pub fn rows(&self) -> Vec<Row> {
        self.ask(|k| Some(k.rows(self.open.as_deref()))).unwrap_or_default()
    }

    pub fn selected(&self) -> usize {
        if self.end.is_some() { &self.parts } else { &self.list }.selected
    }

    pub fn select(&mut self, k: usize) {
        if k < self.list().len() {
            self.listed().selected = k;
            (self.open, self.adding) = (None, false);
        }
    }

    /// Bring out the levers of the colour or the curve `id`, or put them away.
    pub fn open(&mut self, id: &str) {
        self.open = (self.open.as_deref() != Some(id)).then(|| id.to_owned());
        self.point = 0;
    }

    /// The pointer, at `(x, y)`, is on point `k` of the curve `id`.
    pub fn grab(&mut self, id: &str, k: usize, x: f32, y: f32) {
        if let Some(at) = self.ask(|n| n.point_at(id, k)) {
            (self.point, self.grab) = (k, Some(Grab { x, y, at }));
        }
    }

    /// It has gone to `(x, y)`, and the point with it.
    pub fn drag(&mut self, id: &str, x: f32, y: f32) {
        let (Some(Grab { x: x0, y: y0, at }), k) = (&self.grab, self.point) else {
            return;
        };
        let [w, h] = knobs::GRAPH;
        let to = [at[0] + f64::from((x - x0) / w), at[1] - f64::from((y - y0) / h)];
        self.change(&format!("{id}:drag{k}"), |n| {
            n.moved(id, k, to.map(|v| (v * 100.0).round() / 100.0))
        });
    }

    /// One more point on the curve `id`, `t` along it or in its widest gap.
    pub fn more(&mut self, id: &str, t: Option<f64>) {
        let mut to = self.point;
        self.change(&format!("{id}:more"), |n| {
            let (layer, k) = n.more(id, t)?;
            to = k;
            Some(layer)
        });
        self.point = to;
    }

    /// The point with the levers goes from the curve `id`.
    pub fn less(&mut self, id: &str) {
        let k = self.point;
        self.change(&format!("{id}:less"), |n| n.less(id, k));
        self.point = k.saturating_sub(1);
    }

    /// Change the row `id` of what is selected: `to` gives what it is to be.
    pub fn change(&mut self, id: &str, to: impl FnOnce(&Knobs) -> Option<Value>) {
        let Some((of, new)) = self.ask(|k| Some((k.of, to(k)?))) else {
            return;
        };
        if !self.take(id, new) {
            return;
        }
        // What is in the air shows it, or it takes a new start. (A beam that
        // is on shows all of it as it goes on.)
        if !self.is_beam() && !knobs::is_live(of, id) {
            self.settle = Some(SETTLES);
        }
    }

    /// The same with `name` picked in the row `id`: it is no lever on its way.
    pub fn pick(&mut self, id: &str, name: &str) {
        self.change(id, |k| k.picked(id, name));
        self.remake();
    }

    /// Have the file say that what is selected is `new`, by the row `id`.
    fn take(&mut self, id: &str, mut new: Value) -> bool {
        let k = self.selected();
        if let Some((name, b)) = self.burst() {
            let part = self.part(&b);
            let spark = new.as_object_mut().and_then(|v| v.remove("spark"));
            if let Some(spark) = spark.filter(|_| id.starts_with("spark.")) {
                let of = new["of"].as_str().unwrap_or_default().to_owned();
                return self.edit_at(&["sparks", &of], id, |v| *v = spark);
            }
            let entry = b.with(part, new);
            return self.edit_at(&["bursts", &name], &format!("{k} {id}"), |v| *v = entry);
        }
        if self.is_beam() {
            return self.edit_at(&["steady"], id, |v| *v = new["line"].take());
        }
        self.edit(&format!("{k} {id}"), |layers| layers[k] = new)
    }

    /// The list that the open part is in is again that of the burst this one is
    /// like.
    pub fn as_like(&mut self) {
        let Some((name, b)) = self.burst() else { return };
        if let Some(entry) = b.without_list(self.part(&b)) {
            self.rearrange_parts("list", &name, entry, 0, &[]);
        }
    }

    /// The open burst is a new one from now on, for the effect that plays
    /// alone; it starts from the one it was.
    pub fn own_end(&mut self) {
        let (Some(end), Some((name, _)), Some(file)) = (self.end, self.burst(), &self.file) else {
            return;
        };
        if file.names("bursts").len() >= MOST_BURSTS {
            self.trouble = Some(format!("The file has {MOST_BURSTS} bursts, and that is the most."));
            return;
        }
        let key = &end["line.".len()..];
        let new = bursts::unused(&file.now()["bursts"], &format!("{}_{key}", self.effect));
        let (effect, beam) = (self.effect.clone(), self.is_beam());
        let k = self.parts.selected;
        self.edit_at(&[], "own end", |file| {
            file["bursts"][&new] = json!({"like": name});
            if beam {
                file["steady"][key] = new.into();
                return;
            }
            let effects = file["effects"].as_array_mut().into_iter().flatten();
            for e in effects.filter(|e| e["name"] == *effect) {
                for l in e["layers"].as_array_mut().into_iter().flatten() {
                    if knobs::walk(l, end).is_some_and(|n| *n == name) {
                        l["line"][key] = new.clone().into();
                    }
                }
            }
        });
        self.remake();
        self.fewer();
        self.parts.selected = k;
    }

    /// The sparks of the open part are a new kind of its own from now on.
    pub fn own_spark(&mut self) {
        let (Some((name, b)), Some(file)) = (self.burst(), &self.file) else {
            return;
        };
        let part = self.part(&b);
        let (mut v, _) = b.edited(part, file.now());
        let Some(spark) = v.as_object_mut().and_then(|v| v.remove("spark")) else {
            return;
        };
        if file.names("sparks").len() >= MOST_SPARKS {
            self.trouble = Some(format!(
                "The file has {MOST_SPARKS} kinds of sparks, and that is the most."
            ));
            return;
        }
        let was = v["of"].as_str().unwrap_or_default();
        let new = bursts::unused(&file.now()["sparks"], &format!("{name}_{was}"));
        v["of"] = new.clone().into();
        let entry = b.with(part, v);
        self.edit_at(&[], "own spark", |file| {
            file["sparks"][&new] = spark;
            file["bursts"][&name] = entry;
        });
        self.remake();
    }

    /// Edit the layers; whether anything changed.
    fn edit(&mut self, what: &str, edit: impl FnOnce(&mut Vec<Value>)) -> bool {
        self.show_before(false);
        if let Some(weapon) = self.weapon.clone().filter(|w| !self.is_own(w)) {
            return self.own_hit(&weapon, what, edit);
        }
        let open = self.open_now();
        let Some(file) = &mut self.file else { return false };
        if !file.edit(&self.effect, open, what, self.real, edit) {
            return false;
        }
        self.was_edited();
        true
    }

    /// The hit of the weapon `name` is an effect that was made for it here.
    fn is_own(&self, name: &str) -> bool {
        self.effect.starts_with(&format!("{name}{HIT}"))
    }

    /// The weapon `name` has an effect of its own for its hit from now on: what it
    /// had with its layers edited. What others play stays as it is.
    fn own_hit(&mut self, name: &str, what: &str, edit: impl FnOnce(&mut Vec<Value>)) -> bool {
        let mut layers = self.edits().to_vec();
        edit(&mut layers);
        let Some(file) = &mut self.file else { return false };
        if layers == file.layers(&self.effect) {
            return false;
        }
        let was = &self.effect;
        let names: serde_json::Map<_, _> = file.names("effects").into_iter().map(|n| (n, Value::Null)).collect();
        let new = bursts::unused(&names.into(), &format!("{name}{HIT}"));
        let view = View {
            effect: format!("{WEAPON}{name}"),
            ..View::default()
        };
        let what = format!("{new} {what}");
        let edited = file.edit_both(view, &what, self.real, |effects, weapons| {
            let Some(all) = effects["effects"].as_array_mut() else {
                return;
            };
            let Some(mut own) = all.iter().find(|e| e["name"] == **was).cloned() else {
                return;
            };
            // (It is heard as what it was; the sim knows effects by their places,
            // so it goes after the others.)
            if own.get("sounds").is_none() {
                own["sounds"] = was.clone().into();
            }
            own["name"] = new.clone().into();
            own["layers"] = layers.into();
            all.push(own);
            weapons["weapons"][name]["explosion"]["effect"]["ground"] = new.clone().into();
        });
        if edited {
            self.was_edited();
            self.weapons_changed();
            self.remake();
        }
        edited
    }

    /// Edit the value at `path` of the file; whether anything changed.
    fn edit_at(&mut self, path: &[&str], what: &str, edit: impl FnOnce(&mut Value)) -> bool {
        self.edit_to(None, path, what, edit)
    }

    /// The same, where that opens `then`.
    fn edit_to(&mut self, then: Option<String>, path: &[&str], what: &str, edit: impl FnOnce(&mut Value)) -> bool {
        self.show_before(false);
        let view = View {
            effect: self.open_now(),
            then,
            end: self.end.map(|e| (self.list.selected, e)),
        };
        let Some(file) = &mut self.file else { return false };
        let what = format!("{} {what}", path.join("/"));
        if !file.edit_at(path, view, &what, self.real, edit) {
            return false;
        }
        self.was_edited();
        true
    }

    fn was_edited(&mut self) {
        self.show_before(false);
        (self.edited, self.trouble) = (true, None);
    }

    /// Play what the file is edited to say.
    fn remake(&mut self) {
        let Some(file) = self.file.as_mut().filter(|_| std::mem::take(&mut self.edited)) else {
            return;
        };
        self.made_at = self.real;
        let cat = match Catalogue::read(file.now()) {
            Ok(cat) => cat,
            Err(e) => {
                file.refuse();
                self.trouble = Some(e);
                return self.weapons_changed();
            }
        };
        if cat == *self.now {
            return;
        }
        let was = std::mem::replace(&mut self.now, kept(cat));
        self.stale = true;
        // What is in the air is of the old catalogue's kinds.
        let kinds = |cat: &Catalogue| -> Option<Vec<Option<u32>>> {
            let e = &cat.effects[cat.effect(&self.effect)? as usize];
            let kind = |l: &Layer| match l.kind {
                LayerKind::Particles(k) => Some(k),
                _ => None,
            };
            Some(e.layers.iter().map(kind).collect())
        };
        // (A shot's ends are by their places among the names too.)
        let names = was.burst_names != self.now.burst_names || was.spark_names != self.now.spark_names;
        if names || kinds(was) != kinds(self.now) {
            self.settle = None;
            self.changed();
        }
    }

    /// Edit the list of layers, and select `then`. `from` says which each was.
    fn rearrange(&mut self, what: &str, then: usize, from: &[Option<usize>], edit: impl FnOnce(&mut Vec<Value>)) {
        if !self.edit(what, edit) {
            return;
        }
        self.rearranged(then, from);
    }

    fn rearranged(&mut self, then: usize, from: &[Option<usize>]) {
        let list = self.listed();
        let was = std::mem::take(&mut list.muted);
        let off = |k: &usize| from[*k].is_some_and(|k| was.contains(&k));
        list.muted = (0..from.len()).filter(off).collect();
        list.solo = (list.solo).and_then(|solo| from.iter().position(|k| *k == Some(solo)));
        list.selected = then;
        self.open = None;
        self.remake();
        self.fewer();
    }

    /// The same of the open burst `name`, whose entry is `entry` from now on.
    fn rearrange_parts(&mut self, what: &str, name: &str, entry: Value, then: usize, from: &[Option<usize>]) {
        if self.edit_at(&["bursts", name], what, |v| *v = entry) {
            self.rearranged(then, from);
            self.changed();
        }
    }

    /// `entry` has one more part than the open burst `name`, `new`.
    fn one_more(&mut self, what: &str, name: &str, b: &Burst, (entry, new): (Value, Part)) {
        // (Its place among the parts: after those of the lists before it.)
        let mut all = b.parts();
        let at = match new {
            Part::Flare => 0,
            Part::Heat => all.len(),
            Part::Spray(k) => 1 + k,
            Part::Vapor(k) => all.iter().filter(|p| matches!(p, Part::Flare | Part::Spray(_))).count() + k,
        };
        all.insert(at, new);
        let from: Vec<_> = (0..all.len())
            .map(|k| (k != at).then(|| k - usize::from(k > at)))
            .collect();
        self.rearrange_parts(&format!("{what} {}", all.len()), name, entry, at, &from);
    }

    /// A new layer of `what` ([`knobs::layer_of`]), or part ([`bursts::more`]),
    /// after the selected one.
    pub fn add(&mut self, what: &str) {
        if let Some((name, b)) = self.burst() {
            if let Some(new) = b.add(what, self.part(&b)) {
                self.one_more("add", &name, &b, new);
            }
            return;
        }
        if self.is_beam() {
            return;
        }
        self.insert("add", knobs::layer_of(what));
    }

    pub fn duplicate(&mut self) {
        if let Some((name, b)) = self.burst() {
            if let Some(new) = b.twice(self.part(&b)) {
                self.one_more("copy", &name, &b, new);
            }
        } else if let Some(layer) = self.edits().get(self.list.selected) {
            self.insert("copy", layer.clone());
        }
    }

    /// `layer` after the selected one, in a pattern no other has.
    fn insert(&mut self, what: &str, mut layer: Value) {
        let layers = self.edits();
        let (n, at) = (layers.len(), (self.list.selected + 1).min(layers.len()));
        let seed_of = |l: &Value| l["seed"].as_u64().unwrap_or(0) as u32;
        let mut seed = seed_of(&layer);
        while layers.iter().any(|l| seed_of(l) == seed) {
            seed = knobs::another(seed);
        }
        let twice = layer["piece"].is_string() && layers.iter().any(|l| l["piece"] == layer["piece"]);
        let has_seed = twice || ["particles", "picture", "stain"].iter().any(|k| layer.get(k).is_some());
        if seed != 0 && has_seed {
            layer["seed"] = seed.into();
        }
        let from = |k: usize| match k.cmp(&at) {
            std::cmp::Ordering::Less => Some(k),
            std::cmp::Ordering::Equal => None,
            std::cmp::Ordering::Greater => Some(k - 1),
        };
        let from: Vec<_> = (0..=n).map(from).collect();
        self.rearrange(&format!("{what} {n}"), at, &from, |l| l.insert(at, layer));
    }

    pub fn remove(&mut self) {
        if let Some((name, b)) = self.burst() {
            let (n, at) = (b.parts().len(), self.parts.selected);
            if let Some(entry) = b.remove(self.part(&b)) {
                let from: Vec<_> = (0..n).filter(|k| *k != at).map(Some).collect();
                self.rearrange_parts(&format!("remove {n}"), &name, entry, at.min(n - 2), &from);
            }
            return;
        }
        let (n, at) = (self.edits().len(), self.list.selected);
        if at < n {
            let from: Vec<_> = (0..n).filter(|k| *k != at).map(Some).collect();
            let then = at.min(n.saturating_sub(2));
            self.rearrange(&format!("remove {n}"), then, &from, |l| drop(l.remove(at)));
        }
    }

    /// Move the selected layer one up or down. That is for whoever reads the
    /// list: particles are drawn by how far they are, whatever their layer.
    pub fn shift(&mut self, up: bool) {
        let (n, at) = (self.edits().len(), self.list.selected);
        if self.end.is_some() {
            return;
        }
        let to = if up { at.wrapping_sub(1) } else { at + 1 };
        if at < n && to < n {
            let mut from: Vec<_> = (0..n).map(Some).collect();
            from.swap(at, to);
            self.rearrange(&format!("shift {at} {to}"), to, &from, |l| l.swap(at, to));
        }
    }

    /// Undo the last edit (`back`), or do it again.
    pub fn go(&mut self, back: bool) {
        let Some(view) = self.file.as_mut().and_then(|f| f.go(back)) else {
            return;
        };
        self.show_before(false);
        (self.edited, self.trouble, self.settle) = (true, None, None);
        self.remake();
        self.weapons_changed();
        if let Some(View { effect, end, .. }) = view {
            self.choose(&effect);
            if self.end != end.map(|e| e.1) || end.is_some_and(|e| e.0 != self.list.selected) {
                self.close_end();
                if let Some((layer, id)) = end {
                    (self.list.selected, self.end) = (layer, Some(id));
                }
            }
        }
        self.fewer();
        self.changed();
    }

    /// Whether [`Self::go`] would.
    pub fn can_go(&self, back: bool) -> bool {
        self.file.as_ref().is_some_and(|f| f.can_go(back))
    }

    /// Whether the panel changed what the files do not have yet.
    pub fn unsaved(&self) -> bool {
        self.unsaved_in(EFFECTS) || self.unsaved_in(WEAPONS)
    }

    fn unsaved_in(&self, file: usize) -> bool {
        self.file.as_ref().is_some_and(|f| f.unsaved(file))
    }

    /// What to save, and in which of [`FILES`]. `read` gives what a file says now:
    /// one that someone else wrote since it was last looked at, or that is
    /// broken, is not written over.
    ///
    /// A weapon that names an effect that is not there stops the game: of both
    /// files the one goes first that the other can do without. The other follows
    /// ([`Self::save_on`]) once that one is there.
    pub fn save(&mut self, read: &dyn Fn(&str) -> Option<Vec<u8>>) -> Option<(usize, String)> {
        self.remake();
        for (k, name) in FILES.into_iter().enumerate() {
            let on_disk = read(name);
            if k == WEAPONS && self.file.as_ref().is_none_or(|f| f.weapons().is_null()) {
                continue;
            }
            if on_disk.as_ref().is_some_and(|b| *b != self.bytes[k]) {
                let ours =
                    (self.sent.as_ref()).is_some_and(|(n, s)| *n == k && Some(s.as_bytes()) == on_disk.as_deref());
                self.look(k, on_disk);
                if !ours {
                    return None;
                }
            }
        }
        if self.errors().is_some() {
            self.trouble = Some("The file has an error: it is not written over. Put that right first.".into());
            return None;
        }
        let file = self.file.as_ref()?;
        let mut order = [EFFECTS, WEAPONS];
        let names = file.names("effects");
        let mut hits = hits(file.saved(WEAPONS));
        if hits.any(|h| !names.iter().any(|n| n == h)) {
            order.reverse();
        }
        let unsaved = order.into_iter().filter(|k| file.unsaved(*k));
        let mut texts = unsaved.map(|k| (k, file.text(k)));
        (self.sent, self.after) = (texts.next(), texts.next());
        self.sent.clone()
    }

    /// The other file, once the first is saved.
    pub fn save_on(&mut self, read: &dyn Fn(&str) -> Option<Vec<u8>>) -> Option<(usize, String)> {
        self.after.as_ref()?;
        if let Some((k, _)) = self.sent {
            self.look(k, read(FILES[k]));
        }
        if self.sent.is_some() {
            return None;
        }
        let (k, text) = self.after.take()?;
        let on_disk = read(FILES[k]);
        if on_disk.as_ref() != Some(&self.bytes[k]) {
            self.look(k, on_disk);
            return None;
        }
        self.sent = Some((k, text));
        self.sent.clone()
    }

    /// What it plays changed: from the start again, and to where it stood when
    /// it stands still.
    pub fn changed(&mut self) {
        self.stale = true;
        self.again = true;
        if !self.playing || self.rush {
            let stood = if self.rush { self.hold } else { Some(self.age()) };
            (self.hold, self.rush, self.playing) = (stood, true, true);
        }
    }

    /// From the start, going.
    pub fn restart(&mut self) {
        (self.again, self.playing, self.hold, self.rush) = (true, true, None, false);
    }

    pub fn play(&mut self, on: bool) {
        (self.playing, self.hold, self.rush) = (on, None, false);
    }

    /// On by `seconds`, then still.
    pub fn step(&mut self, seconds: f32) {
        (self.hold, self.playing, self.rush) = (Some(self.age() + seconds), true, false);
    }

    /// Compare with the file as it is now.
    pub fn keep(&mut self) {
        self.remake();
        self.before = self.now;
        if let Some(file) = &self.file {
            self.before_weapons = file.weapons().clone();
        }
        if self.shows_before {
            self.shows_before = false;
            self.changed();
        }
    }

    /// The file is not as it was.
    pub fn differs(&self) -> bool {
        let weapons = self.file.as_ref().is_some_and(|f| *f.weapons() != self.before_weapons);
        self.now != self.before || weapons
    }

    pub fn show_before(&mut self, before: bool) {
        if before != self.shows_before {
            self.shows_before = before;
            self.fewer();
            self.changed();
        }
    }

    /// Open an effect, a piece ([`PIECE`] and its name) or a weapon ([`WEAPON`]
    /// and its).
    pub fn choose(&mut self, what: &str) {
        let weapon = what.strip_prefix(WEAPON);
        let effect = match weapon {
            Some(w) => self.hit(w).unwrap_or_default(),
            None => what.to_owned(),
        };
        let there = match &*effect {
            BEAM => self.has_beam(),
            name => self.catalogue().effect(name).is_some() || self.now.effect(name).is_some(),
        };
        if what == self.open_now() || !there {
            return;
        }
        self.close_end();
        (self.effect, self.weapon) = (effect, weapon.map(String::from));
        (self.place, self.open, self.settle) = (None, None, None);
        self.adding = false;
        // (A weapon is in neither of the lists.)
        if self.weapon.is_none() {
            self.lists_effects = self.piece().is_none();
        }
        self.drop_track();
        self.list = Listed::default();
        self.set_unit(self.own_unit());
        self.stale = true;
        self.restart();
    }

    /// Turn the `k`th of the list off or on.
    pub fn mute(&mut self, k: usize) {
        let list = self.listed();
        list.solo = None;
        if !list.muted.remove(&k) {
            list.muted.insert(k);
        }
        self.changed();
    }

    /// The `k`th alone, or all of them again.
    pub fn alone(&mut self, k: usize) {
        let list = self.listed();
        list.solo = (list.solo != Some(k)).then_some(k);
        self.changed();
    }

    /// Whether layer `k` is on, and on alone.
    pub fn layer_on(&self, k: usize) -> (bool, bool) {
        self.list.on(k)
    }

    /// It hits what `on` says: a unit, the water, or else the ground. The water is
    /// elsewhere on the map: whether the stage went there, or came back.
    pub fn hits(&mut self, on: u8) -> bool {
        let goes = self.water != (on == met::WATER);
        (self.armour, self.water) = (on == met::UNIT, on == met::WATER);
        let other = self.other.as_mut().filter(|_| goes && !self.units.is_empty());
        let went = other.is_some();
        if let Some(other) = other {
            let range = self.shots.get(self.shot).map(|s| s.0);
            std::mem::swap(&mut self.at, &mut other.at);
            std::mem::swap(&mut self.stands, &mut other.stands);
            std::mem::swap(&mut self.shots, &mut other.shots);
            self.shot = self.shots.iter().position(|s| Some(s.0) == range).unwrap_or(0);
        }
        // (What is in the air stays behind.)
        if went {
            self.restart()
        } else {
            self.changed()
        }
        went
    }

    /// Where the unit that is hit stands and how it is turned, to the one that fires:
    /// where something hits it.
    fn victim(&self) -> Option<([f32; 2], [f32; 4])> {
        let met = self.armour && matches!(self.place(), Place::Ground | Place::Shot);
        self.unit().filter(|_| met && self.target.is_some())?;
        let ([x, _, z], [a, _, b]) = (self.target(), self.foot());
        let turn = Quat::from_axis_angle(Vec3::Y, (z - b).atan2(a - x));
        Some(([x, z], turn.to_array()))
    }

    fn lay_out(&self) -> Laid {
        Laid {
            unit: self.unit().map(|u| {
                let [x, y, z] = self.foot();
                (u.entity, [x, z], u.flies().then_some([y, y + u.lift, self.power]))
            }),
            target: self.target.map(|t| (t, self.victim())),
        }
    }

    /// Whether the units are elsewhere than they were at the last call.
    pub fn moved(&mut self) -> bool {
        let laid = Some(self.lay_out());
        std::mem::replace(&mut self.laid, laid) != laid
    }

    /// Put the units among `rows` where the stage has them.
    pub fn lay(&self, rows: &mut Vec<feed::Row<'_>>) {
        let laid = self.lay_out();
        rows.retain_mut(|r| {
            if let Some((_, at, air)) = laid.unit.filter(|u| u.0 == r.entity) {
                (r.pos, r.prev) = (at, at);
                if let Some([under, height, burn]) = air {
                    // (As an aircraft's is in the sim: its own height.)
                    r.ground = Some(height);
                    r.air = Some(feed::Air {
                        height,
                        prev: height,
                        under,
                        burn,
                    });
                }
            } else if self.units.iter().any(|u| u.entity == r.entity) {
                return false;
            }
            match laid.target.filter(|t| t.0 == r.entity) {
                Some((_, None)) => return false,
                Some((_, Some((at, turn)))) => (r.pos, r.prev, r.rot) = (at, at, Some((turn, turn))),
                None => {}
            }
            true
        });
    }

    /// What of the stage is to be seen, and from how far: a shot whole.
    pub fn view(&self) -> ([f32; 2], f32) {
        let [x, _, z] = self.target();
        match self.place() {
            Place::Shot => self.whole_shot(),
            _ => ([x, z], LEAST_VIEW),
        }
    }

    /// The unit beside the stage.
    fn unit(&self) -> Option<&Beside> {
        self.units.get(self.beside)
    }

    /// The point on the ground that is under it. What an aircraft shows on itself is
    /// shown on the stage: it has nothing to face there.
    fn foot(&self) -> [f32; 3] {
        let shows = self.unit().is_some_and(Beside::flies) && self.place() == Place::Body;
        if shows { self.at } else { self.stands }
    }

    /// Its middle, if it flies, or its foot.
    fn middle(&self, u: &Beside) -> Vec3 {
        Vec3::from(self.foot()) + Vec3::Y * u.lift
    }

    /// The names of those that can be there, and whether each is.
    pub fn units(&self) -> Vec<(&str, bool)> {
        let all = self.units.iter().enumerate();
        all.map(|(k, u)| (&*u.name, k == self.beside)).collect()
    }

    /// The one that has what plays: an aircraft for what is an aircraft's alone.
    fn own_unit(&self) -> usize {
        let flies = self.has_engines() || self.effect.starts_with(AIRCRAFT);
        let own = self.units.iter().position(|u| u.flies() == flies);
        own.unwrap_or(0)
    }

    /// Have the `k`th there, until another effect is opened.
    pub fn set_unit(&mut self, k: usize) {
        let Some(u) = self.units.get(k) else { return };
        (self.beside, self.radius) = (k, u.radius);
        self.usual = usual(self.file.as_ref().map_or(&Value::Null, |f| f.weapons()), self.radius);
        self.changed();
    }

    fn has_engines(&self) -> bool {
        self.layers().iter().any(|l| l.kind == LayerKind::Engine)
    }

    /// Whether how hard the engines run is to be seen.
    pub fn has_power(&self) -> bool {
        self.has_engines() && self.unit().is_some_and(Beside::flies)
    }

    pub fn set_place(&mut self, place: Place) {
        self.place = Some(place);
        self.changed();
    }

    /// How far its shots may go, metres; none where nothing is shot.
    pub fn ranges(&self) -> Vec<f32> {
        let shoots = self.place() == Place::Shot;
        self.shots.iter().filter(|_| shoots).map(|s| s.0).collect()
    }

    pub fn set_shot(&mut self, k: usize) {
        self.shot = k.min(self.shots.len().saturating_sub(1));
        self.changed();
    }

    /// Where it plays, or where its shots go.
    pub fn target(&self) -> [f32; 3] {
        let shot = self.shots.get(self.shot).filter(|_| self.place() == Place::Shot);
        shot.map_or(self.at, |s| s.1)
    }

    /// What is seen from `distance` metres when that shows `at` (x, z): the panel
    /// under the picture leaves the upper part of the window.
    pub fn seen(at: [f32; 2], distance: f32) -> [f32; 2] {
        [at[0], at[1] + NEARER * distance]
    }

    /// The middle of a shot, and the distance that all of it is seen from.
    pub fn whole_shot(&self) -> ([f32; 2], f32) {
        let ([x, _, z], range) = (self.target(), self.shots.get(self.shot).map_or(0.0, |s| s.0));
        let [a, _, b] = if self.units.is_empty() {
            [x, 0.0, z]
        } else {
            self.foot()
        };
        ([0.5 * (x + a), 0.5 * (z + b)], (WHOLE * range).max(LEAST_VIEW))
    }

    pub fn place(&self) -> Place {
        let own = self.place.filter(|_| !self.is_beam());
        own.unwrap_or(self.usual().place)
    }

    /// The scale it plays at: the game's, times [`Self::size`].
    pub fn scale(&self) -> f32 {
        self.usual().scale * self.size
    }

    pub fn effect(&self) -> &str {
        &self.effect
    }

    /// The catalogue it plays from, all layers on.
    pub fn catalogue(&self) -> &'static Catalogue {
        if self.shows_before { self.before } else { self.now }
    }

    /// The effect's layers, on or off.
    pub fn layers(&self) -> &'static [Layer] {
        let cat = self.catalogue();
        cat.effect(&self.effect)
            .map_or(&[], |e| &cat.effects[e as usize].layers)
    }

    /// Seconds since it started.
    pub fn age(&self) -> f32 {
        self.clock - self.t0
    }

    pub fn made(&self) -> u32 {
        self.made
    }

    fn usual(&self) -> Usual {
        let is = |kind: fn(&LayerKind) -> bool| self.layers().iter().any(|l| kind(&l.kind));
        let weapon = self.weapon.as_ref().zip(self.file.as_ref());
        if let Some((name, file)) = weapon {
            return hits_as(&file.weapons()["weapons"][name], self.radius);
        }
        self.usual.get(&self.effect).copied().unwrap_or(Usual {
            place: match () {
                () if self.is_beam() || is(|k| matches!(k, LayerKind::Line(_))) => Place::Shot,
                () if is(|k| matches!(k, LayerKind::Fire(_) | LayerKind::Engine)) => Place::Body,
                () => Place::Ground,
            },
            scale: 1.0,
            lift: 0.0,
        })
    }

    /// How long one play of it takes, seconds, without the pause after it.
    pub fn length(&self) -> f32 {
        let cat = self.catalogue();
        if self.is_beam() {
            let life = cat.looks.get(cat.steady.look as usize).map(|l| l.life);
            return HELD_FOR + life.map_or(0.0, |l| l.shutdown.max(l.residual));
        }
        let on = self.layers().iter().filter(|l| self.layer_on(l.row.into()).0);
        on.map(|l| self.span(l).1).fold(0.0, f32::max) + if self.crowd { CROWD_OVER } else { 0.0 }
    }

    /// When the first of a layer shows and the last of it is gone, seconds from
    /// the start.
    fn span(&self, l: &Layer) -> (f32, f32) {
        let cat = self.catalogue();
        let gun = self.unit().map(|u| self.middle(u) + Vec3::from(u.gun));
        let way = gun.map_or(1.0, |gun| gun.distance(self.target().into()));
        let arrival = self.entry().and_then(|e| e.arrival());
        let lasts = if l.duration.is_infinite() { HELD_FOR } else { l.duration };
        let emits = if l.rate > 0.0 { lasts } else { 0.0 };
        let arrives = if l.arrives {
            arrival.map_or(0.0, |v| way / v)
        } else {
            0.0
        };
        let start = l.delay + arrives;
        let one = match l.kind {
            LayerKind::Particles(k) => cat.kinds.get(k as usize).map_or(0.0, |k| k.max_life()),
            LayerKind::Line(line) => match line.shows {
                Shows::Flash { life, .. } => life,
                Shows::Bolt { speed, length, .. } => (way + length) / speed,
            },
            LayerKind::Fire(_) | LayerKind::Engine => HELD_FOR,
            LayerKind::Scar(_) | LayerKind::Stain(_) | LayerKind::Blast(_) | LayerKind::Burns => MARK_FOR,
        };
        (start, start + emits + one)
    }

    fn turn(&mut self, dt: f32) -> Turn {
        let mut turn = Turn::default();
        self.real += dt;
        if self.real - self.made_at >= REMAKES_EVERY {
            self.remake();
        }
        self.settle = self.settle.map(|left| left - dt);
        if self.settle.is_some_and(|left| left <= 0.0) {
            self.settle = None;
            self.changed();
        }
        if self.wait > 0.0 {
            self.wait -= dt;
            self.clock += dt;
            turn.now = self.clock;
            return turn;
        }
        if self.playing {
            let mut step = dt * if self.rush { RUSH.max(self.speed) } else { self.speed };
            let age = if self.again { 0.0 } else { self.age() };
            if let Some(hold) = self.hold
                && age + step >= hold
            {
                step = (hold - age).max(0.0);
                // (What starts in this frame is not on its way yet.)
                if !self.again {
                    (self.playing, self.hold, self.rush) = (false, None, false);
                }
            }
            self.clock += if self.again { 0.0 } else { step };
        }
        turn.now = self.clock;
        if std::mem::take(&mut self.stale) {
            turn.cat = Some(self.played());
        }
        let ended = self.age() >= self.length() + PAUSE;
        if self.again || ended {
            // One that ended goes on where it is; one that is started again
            // leaves nothing.
            (turn.over, turn.wipe) = (true, self.again);
            self.again = false;
            self.t0 = self.clock;
            self.made = 0;
            turn.starts = self.starts();
            self.plays = self.plays.wrapping_add(1);
        }
        turn.beams = self.beams();
        turn.water = self.water.then_some(self.at[1]);
        turn
    }

    /// The beams that are on now, as the sim would send them. Whom each is of
    /// says what it burns (`rays.rs`).
    fn beams(&self) -> Vec<(u64, [f32; 3], [f32; 3])> {
        let age = self.age();
        if !self.is_beam() || !self.list.on(0).0 || age >= HELD_FOR {
            return Vec::new();
        }
        let way = ((age - MOVES_AFTER).max(0.0) / MOVES_IN * std::f32::consts::TAU).cos();
        let moves = if self.armour { CHEST_WIDE * self.radius } else { MOVES };
        let aside = 0.5 * moves * (1.0 - way);
        let n = if self.crowd { CROWD } else { 1 };
        (0..n)
            .map(|k| {
                let at = self.placed(k, 1);
                let [x, y, z] = at.end.unwrap_or(at.pos);
                let who = u64::MAX - u64::from(4 * k + if self.armour { 2 } else { 0 });
                (who, at.sent, [x, y, z + aside])
            })
            .collect()
    }

    /// The catalogue as it is played: the effect without the layers that are
    /// off.
    fn played(&self) -> &'static Catalogue {
        let cat = self.catalogue();
        let all = |l: &Listed| l.muted.is_empty() && l.solo.is_none();
        if all(&self.list) && all(&self.parts) {
            return cat;
        }
        let mut cat = cat.clone();
        let open = self.end().and_then(|n| cat.burst_names.iter().position(|b| *b == n));
        if let Some(k) = open {
            quiet(&mut cat.bursts[k], &|k| self.parts.on(k).0);
        }
        if let Some(e) = cat.effect(&self.effect) {
            let layers = &mut cat.effects[e as usize].layers;
            layers.retain(|l| self.layer_on(l.row.into()).0);
        }
        kept(cat)
    }

    /// What starts now: the effect where it plays, or a crowd of it.
    fn starts(&self) -> Vec<(u32, Placed, f32)> {
        let Some(effect) = self.catalogue().effect(&self.effect) else {
            return Vec::new();
        };
        let n = if self.crowd { CROWD } else { 1 };
        (0..n)
            .map(|k| {
                let seed = (self.plays.wrapping_mul(CROWD) + k + 1).wrapping_mul(0x9e37_79b9);
                let seed = seed ^ seed >> 15;
                let share = if k == 0 { 0.0 } else { (seed >> 16) as f32 / 65535.0 };
                (effect, self.placed(k, seed), self.clock + share * CROWD_OVER)
            })
            .collect()
    }

    /// Where the `k`th of a crowd plays: the first on the stage, the others
    /// round it.
    fn placed(&self, k: u32, seed: u32) -> Placed {
        let (usual, scale, [x, y, z]) = (self.usual(), self.scale(), self.target());
        let (sin, cos) = (k as f32 * 2.399_963).sin_cos();
        let out = CROWD_APART * (k as f32).sqrt();
        let (dx, dz) = (out * cos, out * sin);
        let on_ground = |x: f32, lift: f32, z: f32| {
            let under = if self.water { self.depth } else { 0.0 };
            Placed::at(x + dx, lift - under, z + dz, self.water, scale, seed)
        };
        let gun = self.unit().map(|u| self.middle(u) + Vec3::from(u.gun));
        // (A shot comes from the unit's gun, and one at the unit from the stage.)
        let shot = gun.map_or(Vec3::X, |gun| Vec3::new(x, y, z) - gun);
        // On the armour, on the side that faces the gun, as high as the chest.
        // (The one that is hit is as the first of the units.)
        let chest = self.units.first().filter(|_| self.armour).map(|u| {
            let back = Vec3::new(-shot.x, 0.0, -shot.z).normalize_or_zero() * CHEST * u.radius;
            Vec3::new(x + back.x, u.body[1], z + back.z)
        });
        let Some(u) = self.unit().filter(|_| self.place() != Place::Ground) else {
            let [x, lift, z] = (chest.filter(|_| k == 0)).map_or([x, usual.lift, z], |c| c.to_array());
            return Placed {
                way: shot,
                ..on_ground(x, lift, z)
            };
        };
        // (An aircraft's is at the joint: `air_script.rs`.)
        let from_joint = BODY_FROM_JOINT.map(|v| if u.flies() { 0.0 } else { v * u.radius });
        let local = match self.place() {
            Place::Body => [0, 1, 2].map(|k| u.body[k] + from_joint[k]),
            _ => u.gun,
        };
        let [gx, gy, gz] = (self.middle(u) + Vec3::from(local)).to_array();
        let mut at = on_ground(gx, u.lift + local[1], gz);
        if u.flies() && self.place() == Place::Body {
            at.surface = surface::AIR;
        }
        at.way = match self.place() {
            Place::Body => -Vec3::X,
            Place::Gun => Vec3::X,
            _ => shot,
        };
        if self.place() == Place::Shot {
            at.sent = [gx + dx, gy, gz + dz];
            let [ex, up, ez] = chest.map_or([x, 0.0, z], |c| c.to_array());
            at.end = Some([ex + dx, y + up, ez + dz]);
            at.met = true;
            // (Of a crowd only the first hits one that is there: of the others only
            // that it is a unit counts.)
            at.to = match (self.armour, self.target) {
                (true, Some(target)) if k == 0 => target,
                (true, _) => u64::MAX,
                _ => 0,
            };
        }
        if k == 0 {
            at.from = u.entity;
            if self.place() != Place::Shot {
                (at.local, at.pos[1]) = (Some(local), 0.0);
            }
            if self.place() == Place::Body {
                at.joint = Some((u.joint, from_joint));
            }
        }
        at
    }
}

/// `b` without its parts that are not `on` ([`Burst::parts`]).
fn quiet(b: &mut effects::Burst, on: &dyn Fn(usize) -> bool) {
    if !on(0) {
        let f = &mut b.flare;
        (f.nits, f.core.nits, f.corona.nits, f.light, f.cover) = (0.0, 0.0, 0.0, 0.0, 0.0);
        f.arcs.count = 0;
    }
    let mut k = 0;
    let mut next = || {
        k += 1;
        on(k)
    };
    b.sprays.retain(|_| next());
    b.vapors.retain(|_| next());
    b.heat = b.heat.filter(|_| next());
}

/// The weapons of `file` (the content's `weapons.json`) by the line each fires.
fn firing(file: &Value) -> BTreeMap<String, Vec<String>> {
    let mut all: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (name, w) in file["weapons"].as_object().into_iter().flatten() {
        let line = if w["family"] == "beam" {
            Some(BEAM)
        } else {
            w["trace"].as_str()
        };
        if let Some(line) = line {
            all.entry(line.into()).or_default().push(name.clone());
        }
    }
    all
}

/// What ends the name of an effect that was made for a weapon's hit.
const HIT: &str = "_hit";

/// The effect of the hit of the weapon `w` on the ground, if it is one that is
/// seen by itself: of a shot that is no laser.
fn hit_of(w: &Value) -> Option<&str> {
    let shot = w["family"].is_string() && w["family"] != "beam" && w["trace"].is_null();
    w["explosion"]["effect"]["ground"].as_str().filter(|_| shot)
}

/// The effects of all the hits of `weapons.json`.
fn hits(file: &Value) -> impl Iterator<Item = &str> {
    let all = file["weapons"].as_object().into_iter().flat_map(|w| w.values());
    all.flat_map(|w| {
        w["explosion"]["effect"]
            .as_object()
            .into_iter()
            .flat_map(|e| e.values())
    })
    .filter_map(|n| n.as_str())
}

/// How the hit of the weapon `w` plays, or of a unit of `radius` that dies.
fn hits_as(w: &Value, radius: f32) -> Usual {
    let (scale, lift) = match w["family"].is_string() {
        true => {
            let r = w["explosion"]["radius"].as_f64();
            (r.map_or(1.0, |r| r.max(1.0) as f32), 0.0)
        }
        // A death's is as large as who dies (`explosion_scale`).
        false => ((radius / 6.0).clamp(0.6, 3.0), 1.0),
    };
    Usual {
        place: Place::Ground,
        scale,
        lift,
    }
}

/// `name` as it is read.
pub fn plain(name: &str) -> String {
    name.replace('_', " ")
}

/// What was typed, as a name in the file.
fn as_name(typed: &str) -> String {
    let one = |c: char| {
        if c.is_alphanumeric() {
            c.to_ascii_lowercase()
        } else {
            '_'
        }
    };
    let name: String = typed.trim().chars().map(one).collect();
    name.trim_matches('_').to_owned()
}

/// The picture of a layer's particles.
fn picture_of(cat: &Catalogue, l: &Layer) -> Option<&'static str> {
    let k = match l.kind {
        LayerKind::Particles(k) => k,
        LayerKind::Scar(_) | LayerKind::Burns => return Some("embers"),
        _ => return None,
    };
    let kind = cat.kinds.get(k as usize)?;
    match kind.picture {
        0 => DRAWN.iter().find(|d| d.1 == kind.shape).map(|d| d.0),
        k => picture_at(k - 1).map(|p| &*p.name),
    }
}

/// What the `layers`, each with when it shows, look like from `start` to `end`:
/// [`CELLS`] colours on the panel's dark.
fn cells(cat: &Catalogue, layers: &[(&Layer, (f32, f32))], start: f32, end: f32) -> Vec<String> {
    // What burns fades to what it leaves.
    let mark = |born: [f32; 3], left: [f32; 3], t: f32| {
        let t = (6.0 * t).min(1.0);
        ([0, 1, 2].map(|k| born[k] + (left[k] - born[k]) * t), 1.0)
    };
    let look = |l: &Layer, t: f32| match l.kind {
        LayerKind::Particles(k) => cat.kinds.get(k as usize).map_or(([0.0; 3], 0.0), |k| k.shown(t)),
        LayerKind::Scar(_) | LayerKind::Burns => mark([1.0, 0.3, 0.05], [0.06, 0.03, 0.02], t),
        LayerKind::Stain(s) => (s.color, 1.0),
        LayerKind::Line(l) => (l.color, 1.0 - t),
        LayerKind::Fire(f) => (f.tint, 1.0),
        LayerKind::Engine => (cat.engines.first().map_or([0.0; 3], |e| e.color), 1.0),
        LayerKind::Blast(_) => ([0.1, 0.3, 0.4], 1.0 - t),
    };
    let share = |k: usize| (k as f32 + 0.5) / CELLS as f32;
    let most: Vec<f32> = (layers.iter())
        .map(|(l, _)| (0..CELLS).map(|k| look(l, share(k)).1).fold(1e-6, f32::max))
        .collect();
    let cell = |k: usize| {
        let at = start + (end - start) * share(k);
        let mut sum = [0.0f32; 3];
        for ((l, (from, to)), most) in layers.iter().zip(&most) {
            if !(from..=to).contains(&&at) || to <= from {
                continue;
            }
            let (c, seen) = look(l, (at - from) / (to - from));
            // (A glow's colour says its hue: how bright it is at its brightest
            // is not told here.)
            let glows =
                matches!(l.kind, LayerKind::Particles(k) if cat.kinds.get(k as usize).is_some_and(|k| k.emissive));
            let top = if glows { c.into_iter().fold(1e-6, f32::max) } else { 1.0 };
            let much = if glows { seen / most } else { seen };
            sum = [0, 1, 2].map(|k| sum[k].max(c[k] / top * much));
        }
        knobs::css(sum.map(|v| f64::from(v.min(1.0))))
    };
    (0..CELLS).map(cell).collect()
}

/// A catalogue for as long as the editor runs: what plays points into it. (The
/// game's is 32 KB, and a lever on its way makes one each [`REMAKES_EVERY`].)
fn kept(cat: Catalogue) -> &'static Catalogue {
    Box::leak(Box::new(cat))
}

/// How the game plays its effects, by name: a weapon's as `file` (the
/// content's `weapons.json`) has it, with a unit of `radius` firing; the others
/// as the sim's scripts do (`games/skirmish/src/damage.rs`, `air_script.rs`, `deaths.rs`,
/// `wreck_scripts.rs`, `props.rs`).
fn usual(file: &Value, radius: f32) -> BTreeMap<String, Usual> {
    let on = |place, scale, lift| Usual { place, scale, lift };
    let hurt = (0.35 * radius).clamp(0.8, 2.0);
    let mut all: BTreeMap<String, Usual> = [
        ("damage_sparks", on(Place::Body, hurt, 0.0)),
        ("damage_smoke", on(Place::Body, hurt, 0.0)),
        ("damage_fire", on(Place::Body, hurt, 0.0)),
        ("wound_spurt", on(Place::Body, hurt, 0.0)),
        ("wound_open", on(Place::Body, hurt, 0.0)),
        ("wound_dire", on(Place::Body, hurt, 0.0)),
        ("aircraft_smoke", on(Place::Body, hurt, 0.0)),
        ("aircraft_fire", on(Place::Body, hurt, 0.0)),
        ("aircraft_burst", on(Place::Body, radius, 0.0)),
        ("wreck_smoke", on(Place::Ground, radius, 0.2 * radius)),
        ("wreck_burst", on(Place::Ground, radius, 0.3 * radius)),
        (
            "wreck_fire",
            on(Place::Ground, (0.35 * radius).clamp(0.8, 2.5), 0.3 * radius),
        ),
    ]
    .map(|(name, u)| (name.to_owned(), u))
    .into();
    for w in file["weapons"].as_object().into_iter().flat_map(|w| w.values()) {
        for (key, place, scale) in [("fire", Place::Gun, radius), ("trace", Place::Shot, 1.0)] {
            if let Some(name) = w[key].as_str() {
                all.insert(name.into(), on(place, scale, 0.0));
            }
        }
        let hits = hits_as(w, radius);
        for name in (w["explosion"]["effect"].as_object().into_iter())
            .flat_map(|e| e.values())
            .filter_map(|n| n.as_str())
        {
            // One that several weapons share, as the largest of them has it.
            let u = all.entry(name.into()).or_insert(hits);
            if hits.scale > u.scale {
                *u = hits;
            }
        }
    }
    all
}

/// What a layer is, in a few words: what the file calls it, or what it is of.
fn describe(cat: &Catalogue, l: &Layer, name: Option<&str>) -> String {
    let kind = |k: u32| match cat.kind_names.get(k as usize)? {
        n if n == "picture" => picture_of(cat, l),
        n => Some(&**n),
    };
    let what = match l.kind {
        _ if let Some(name) = name => name,
        LayerKind::Particles(k) => kind(k).unwrap_or("?"),
        LayerKind::Scar(_) => "scar",
        LayerKind::Blast(_) => "blast in the water",
        LayerKind::Stain(_) => "stain",
        LayerKind::Line(_) => "line",
        LayerKind::Fire(_) => "fire on the unit",
        LayerKind::Burns => "burnt ground",
        LayerKind::Engine => "aircraft's engines",
    };
    let mut text = what.replace('_', " ");
    if l.rate > 0.0 {
        text += &format!(" · {} a second", l.rate);
    } else if matches!(l.kind, LayerKind::Particles(_)) {
        text += &format!(" · {}", l.count);
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::surface;

    /// A file of the game's. Its guns have simple hits here, and two of them the
    /// same one.
    fn content(file: &str) -> Vec<u8> {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../games/skirmish/content/");
        let mut text = std::fs::read_to_string(format!("{dir}{file}")).unwrap();
        if file == FILES[WEAPONS] {
            for (own, simple) in [("heavy_hit", "impact"), ("amphibian_hit", "rocket_hit")] {
                assert!(text.contains(own), "{own}");
                text = text.replace(own, simple);
            }
        }
        text.into_bytes()
    }

    fn stage(more: &[(&str, &'static str)]) -> Stage {
        let cat = kept(Catalogue::parse(&content(FILE)).unwrap());
        let setting = |key: &str| match key {
            "stage.at" => Some("100,20,200"),
            "stage.stands" => Some("86,19,200"),
            "stage.units" => {
                Some("robot,1,0,5,7,2,4,1,0,5,0;jet,7,7,5,2,4,-1,0,-4,0.5,0;gunship,8,7,5,2,3,-1,0,-2,0,0")
            }
            _ => more.iter().find(|s| s.0 == key).map(|s| s.1),
        };
        let mut s = Stage::new(&setting, cat);
        for (k, file) in FILES.into_iter().enumerate() {
            s.look(k, Some(content(file)));
        }
        s.choose(setting("stage.effect").unwrap_or_default());
        s
    }

    #[test]
    fn its_shots_go_as_far_as_is_asked() {
        let mut s = stage(&[
            ("stage.effect", "laser_bolts"),
            ("stage.shots", "14,100,20,200;100,186,25,210"),
        ]);
        assert_eq!(
            (s.ranges(), s.placed(0, 1).end),
            (vec![14.0, 100.0], Some([100.0, 20.0, 200.0]))
        );
        let near = s.length();
        s.set_shot(1);
        let shot = s.placed(0, 1);
        assert_eq!((shot.sent, shot.end), ([88.0, 23.0, 201.0], Some([186.0, 25.0, 210.0])));
        assert!(
            (s.length() - near - (98.4 - 12.4) / 350.0).abs() < 0.01,
            "{near} {}",
            s.length()
        );
        let (middle, distance) = s.whole_shot();
        assert_eq!(middle, [136.0, 205.0]);
        assert!((distance - 110.0).abs() < 0.01);
        // What is no shot plays on the stage.
        s.choose("impact");
        assert_eq!((s.ranges(), s.target()), (vec![], [100.0, 20.0, 200.0]));
    }

    /// A row of the render world for `entity`.
    fn row(entity: u64) -> feed::Row<'static> {
        feed::Row {
            entity,
            pos: [1.0, 2.0],
            prev: [1.0, 2.0],
            ally: 0,
            radius: None,
            look: None,
            rot: None,
            layers: None,
            depth: None,
            upright: None,
            ground: None,
            volume: None,
            air: None,
            ghost: false,
            dead: false,
            radar: None,
        }
    }

    #[test]
    fn a_unit_stands_where_it_is_hit_and_nowhere_else() {
        let mut s = stage(&[
            ("stage.effect", "laser_bolts"),
            ("stage.target", "2"),
            ("stage.shots", "14,100,20,200;100,86,25,300"),
        ]);
        let laid = |s: &Stage| {
            let mut rows = vec![row(1), row(2), row(3)];
            s.lay(&mut rows);
            rows
        };
        assert!(s.moved() && !s.moved());
        let rows = laid(&s);
        assert_eq!(rows.iter().map(|r| r.entity).collect::<Vec<_>>(), [1, 3]);
        assert_eq!((rows[0].pos, rows[1].pos), ([86.0, 200.0], [1.0, 2.0]));
        s.hits(met::UNIT);
        assert!(s.moved());
        assert_eq!(laid(&s)[1].pos, [100.0, 200.0]);
        let shot = s.placed(0, 1);
        assert_eq!((shot.to, s.placed(1, 1).to), (2, u64::MAX));
        // It is where the shot goes, and looks at the gun.
        s.set_shot(1);
        assert!(s.moved());
        let target = laid(&s)[1];
        let ahead = Quat::from_array(target.rot.unwrap().0) * Vec3::X;
        assert_eq!(target.pos, [86.0, 300.0]);
        assert!(ahead.distance(-Vec3::Z) < 1e-5, "{ahead}");
        // What bursts on it is on it, and what the other one has on its body is not.
        s.choose("impact");
        let hit = s.placed(0, 1);
        assert!(hit.pos[0] < 100.0 && hit.pos[1] == 5.0, "{:?}", hit.pos);
        s.set_place(Place::Body);
        assert_eq!(laid(&s).len(), 2);
    }

    #[test]
    fn an_aircraft_takes_the_robot_s_place() {
        let mut s = stage(&[("stage.effect", "engine_exhaust"), ("stage.target", "2")]);
        let laid = |s: &Stage| {
            let mut rows = vec![row(1), row(2), row(5), row(7), row(8)];
            s.lay(&mut rows);
            rows
        };
        let beside = |s: &Stage| laid(s).into_iter().find(|r| [1, 7, 8].contains(&r.entity)).unwrap();
        let there = |s: &Stage| s.units().into_iter().find(|u| u.1).unwrap().0.to_owned();
        // Engines are an aircraft's, which is over the stage.
        assert_eq!((&*there(&s), s.place(), s.has_power()), ("jet", Place::Body, true));
        let rows = laid(&s);
        assert_eq!(rows.iter().map(|r| r.entity).collect::<Vec<_>>(), [5, 7]);
        let air = rows[1].air.unwrap();
        assert_eq!(
            (rows[1].pos, air.under, air.height, air.burn),
            ([100.0, 200.0], 20.0, 27.0, 1.0)
        );
        let at = s.placed(0, 1);
        assert_eq!(
            (at.from, at.local, at.surface),
            (7, Some([-4.0, 0.5, 0.0]), surface::AIR)
        );
        assert_eq!(at.joint, Some((2, [0.0; 3])));
        assert!(s.moved() && !s.moved());
        s.power = 0.0;
        assert!(s.moved());
        assert_eq!(beside(&s).air.unwrap().burn, 0.0);
        // Another one, until another effect is opened.
        s.set_unit(2);
        assert_eq!((&*there(&s), beside(&s).entity), ("gunship", 8));
        s.choose("aircraft_fire");
        assert_eq!((&*there(&s), s.place(), s.has_power()), ("jet", Place::Body, false));
        s.choose("laser_bolts");
        assert_eq!((&*there(&s), beside(&s).entity), ("robot", 1));
        assert!(beside(&s).air.is_none());
        // It shoots from where the robot stands, and hits the other as high as that is.
        s.set_unit(1);
        s.hits(met::UNIT);
        let shot = s.placed(0, 1);
        assert_eq!((shot.sent, shot.end.unwrap()[1]), ([90.0, 25.0, 200.0], 25.0));
        assert_eq!(beside(&s).pos, [86.0, 200.0]);
        // The robot has no engines to run.
        s.choose("engine_exhaust");
        s.set_unit(0);
        assert!(!s.has_power());
    }

    #[test]
    fn on_the_water_it_is_at_the_shore() {
        let mut s = stage(&[
            ("stage.effect", "laser_bolts"),
            ("stage.shots", "14,100,20,200;50,136,20,200;100,186,25,210"),
            ("stage.shore", "500,12,600,486,14,600"),
            ("stage.shore_shots", "14,500,12,600;100,586,12,600"),
        ]);
        s.set_shot(2);
        assert!(s.hits(met::WATER));
        assert_eq!((s.ranges(), s.shot), (vec![14.0, 100.0], 1));
        let shot = s.placed(0, 1);
        assert_eq!(
            (shot.sent, shot.end),
            ([488.0, 18.0, 601.0], Some([586.0, 12.0, 600.0]))
        );
        assert_eq!(shot.surface, surface::WATER);
        let turn = until_start(&mut s).1;
        assert_eq!((turn.water, turn.wipe), (Some(12.0), true));
        assert_eq!(s.view().0, [536.0, 600.0]);
        // And back, by the button of the other as well.
        assert!(s.hits(met::UNIT) && !s.hits(met::GROUND));
        assert_eq!((s.shot, s.target()), (2, [186.0, 25.0, 210.0]));
    }

    #[test]
    fn a_depth_puts_it_under_the_water_and_not_into_the_ground() {
        let mut s = stage(&[
            ("stage.effect", "heavy_hit"),
            ("stage.shore", "500,12,600,486,14,600"),
            ("stage.depth", "2.5"),
        ]);
        assert!(s.hits(met::WATER));
        let under = s.placed(0, 1);
        assert_eq!((under.pos[1], under.surface), (-2.5, surface::UNDERWATER));
        assert!(s.hits(met::GROUND));
        let dry = s.placed(0, 1);
        assert_eq!((dry.pos[1], dry.surface), (0.0, surface::GROUND));
    }

    /// Turns of 1/60 s until one starts something: how many, and that one.
    fn until_start(s: &mut Stage) -> (u32, Turn) {
        for n in 1..10_000 {
            let t = s.turn(1.0 / 60.0);
            if !t.starts.is_empty() {
                return (n, t);
            }
        }
        panic!("nothing starts")
    }

    #[test]
    fn an_effect_plays_again_once_it_is_over() {
        let mut s = stage(&[("stage.effect", "impact")]);
        let first = until_start(&mut s);
        assert_eq!((first.0, first.1.wipe), (1, true));
        let (frames, next) = until_start(&mut s);
        let took = frames as f32 / 60.0;
        assert!((took - s.length() - PAUSE).abs() < 0.05, "{took} s of {}", s.length());
        // What is still in the air stays, the marks go.
        assert!(next.over && !next.wipe && next.cat.is_none());
        assert_ne!(first.1.starts[0].1.seed, next.starts[0].1.seed);
    }

    #[test]
    fn it_plays_where_and_as_large_as_the_game_does() {
        let mut s = stage(&[("stage.effect", "impact")]);
        // The cannon's blast has a radius of 6 m.
        assert_eq!((s.place(), s.scale()), (Place::Ground, 6.0));
        let hit = s.placed(0, 1);
        assert_eq!((hit.pos, hit.surface), ([100.0, 0.0, 200.0], surface::GROUND));
        s.choose("rocket_hit");
        assert_eq!(s.scale(), 4.0);
        s.choose("muzzle_flash");
        assert_eq!((s.place(), s.scale()), (Place::Gun, 5.0));
        assert_eq!((s.placed(0, 1).from, s.placed(1, 1).from), (1, 0));
        assert_eq!(s.placed(0, 1).local, Some([2.0, 4.0, 1.0]));
        s.choose("damage_fire");
        assert_eq!(s.place(), Place::Body);
        assert_eq!(s.placed(0, 1).joint.unwrap().0, 7);
        s.choose("laser_bolts");
        let shot = s.placed(0, 1);
        assert_eq!((s.place(), shot.end, shot.met), (Place::Shot, Some(s.at), true));
        assert_eq!(shot.sent, [88.0, 23.0, 201.0]);
        s.size = 0.5;
        s.choose("unit_blast");
        assert!((s.scale() - 0.5 * 5.0 / 6.0).abs() < 1e-6);
    }

    #[test]
    fn every_effect_of_the_game_ends() {
        let mut s = stage(&[]);
        let names: Vec<String> = s.now.effects.iter().map(|e| e.name.clone()).collect();
        for name in names {
            s.choose(&name);
            assert!((0.0..20.0).contains(&s.length()), "{name}: {} s", s.length());
        }
    }

    #[test]
    fn a_saved_file_plays_at_once_and_a_bad_one_only_says_so() {
        let mut s = stage(&[("stage.effect", "piece:shell_hit")]);
        until_start(&mut s);
        let text = String::from_utf8(content(FILE)).unwrap();
        s.look(EFFECTS, Some(text.replacen('{', "", 1).into_bytes()));
        assert!(s.error.is_some() && !s.differs());
        assert!(s.turn(1.0 / 60.0).starts.is_empty(), "the last good one goes on");
        let mut file: serde_json::Value = serde_json::from_str(&text).unwrap();
        file["pieces"]["shell_hit"]["layers"][0]["count"] = 21.into();
        s.look(EFFECTS, Some(serde_json::to_vec(&file).unwrap()));
        assert!(s.error.is_none() && s.differs());
        let count = |cat: &Catalogue| cat.effects[cat.effect("piece:shell_hit").unwrap() as usize].layers[0].count;
        let t = s.turn(1.0 / 60.0);
        assert_eq!((count(t.cat.unwrap()), t.wipe, t.starts.len()), (21, true, 1));
        // As it was, and then no longer.
        s.show_before(true);
        assert_ne!(count(s.turn(1.0 / 60.0).cat.unwrap()), 21);
        s.keep();
        assert_eq!(count(s.turn(1.0 / 60.0).cat.unwrap()), 21);
        assert!(!s.differs());
    }

    /// Turns of 1/60 s for `seconds`; the last catalogue they gave, and whether
    /// any started it again.
    fn go_on(s: &mut Stage, seconds: f32) -> (Option<&'static Catalogue>, bool) {
        let turns = (0..(seconds * 60.0) as u32).map(|_| s.turn(1.0 / 60.0));
        turns.fold((None, false), |(cat, wiped), t| (t.cat.or(cat), wiped | t.wipe))
    }

    #[test]
    fn an_edit_shows_at_once_and_a_start_waits_for_the_lever_to_rest() {
        let mut s = stage(&[("stage.effect", "piece:shell_hit")]);
        until_start(&mut s);
        let kind = |cat: &Catalogue| {
            let LayerKind::Particles(k) = cat.effects[cat.effect("piece:shell_hit").unwrap() as usize].layers[0].kind
            else {
                panic!("particles")
            };
            (k, cat.kinds[k as usize])
        };
        let was = kind(s.now);
        s.change("size.0", |k| k.typed("size.0", "7"));
        let (cat, wiped) = go_on(&mut s, 0.1);
        let (own, def) = kind(cat.unwrap());
        assert!(!wiped && own == was.0 && def.size == [7.0, 6.6], "{own} {def:?}");
        assert!(s.unsaved() && s.can_go(true));
        // What is in the air changes as it flies.
        s.change("size.0", |k| k.typed("size.0", "8"));
        let (cat, wiped) = go_on(&mut s, 0.1);
        assert!(
            !wiped
                && kind(cat.unwrap())
                    == (
                        own,
                        crate::effects::EffectDef {
                            size: [8.0, 6.6],
                            ..def
                        }
                    )
        );
        // How fast they leave does not show on them: once the lever rests.
        s.change("speed.1", |k| k.typed("speed.1", "30"));
        assert!(!go_on(&mut s, 0.1).1);
        assert!(go_on(&mut s, 0.4).1);
        // Before and after, with the file as it is.
        s.show_before(true);
        assert_eq!(kind(go_on(&mut s, 0.02).0.unwrap()), was);
        s.change("cover", |k| k.typed("cover", "0.1"));
        assert!(!s.shows_before);
        // All three are one undo each.
        for _ in 0..3 {
            s.go(true);
        }
        assert!(!s.unsaved() && !s.can_go(true) && kind(s.now) == was);
    }

    #[test]
    fn layers_come_go_and_move_with_what_is_off() {
        let mut s = stage(&[("stage.effect", "piece:shell_hit")]);
        let names = |s: &Stage| -> Vec<String> {
            let layers = s.edits().iter();
            layers
                .map(|l| {
                    l["name"]
                        .as_str()
                        .or(l["picture"].as_str())
                        .unwrap_or("mark")
                        .to_owned()
                })
                .collect()
        };
        s.mute(1);
        s.add("picture:smoke");
        assert_eq!(
            (names(&s), s.selected()),
            (["fire", "smoke", "sparks"].map(String::from).into(), 1)
        );
        assert_eq!(s.layers().len(), 3, "it plays at once");
        assert!(s.layer_on(1).0 && !s.layer_on(2).0, "the sparks are still off");
        s.duplicate();
        let seeds: BTreeSet<u64> = s.edits().iter().map(|l| l["seed"].as_u64().unwrap_or(0)).collect();
        assert_eq!((s.edits().len(), seeds.len()), (4, 3), "in a pattern of its own");
        s.shift(false);
        assert_eq!((names(&s)[3].as_str(), s.selected()), ("smoke", 3));
        assert!(!s.layer_on(2).0 && s.layer_on(3).0);
        s.shift(false);
        s.remove();
        assert_eq!((names(&s).len(), s.selected()), (3, 2));
        for _ in 0..3 {
            s.remove();
        }
        assert!(s.edits().is_empty() && s.rows().is_empty());
        s.remove();
        s.add("scar");
        assert_eq!((names(&s), s.selected()), (vec!["mark".into()], 0));
        while s.can_go(true) {
            s.go(true);
        }
        assert_eq!(names(&s), ["fire", "sparks"]);
    }

    #[test]
    fn saving_keeps_what_others_wrote() {
        let mut s = stage(&[("stage.effect", "piece:shell_hit")]);
        // The disk, with the effects as `text`.
        let disk = |text: &str| {
            let text = text.to_owned().into_bytes();
            move |file: &str| Some(if file == FILE { text.clone() } else { content(file) })
        };
        let first = String::from_utf8(content(FILE)).unwrap();
        assert_eq!(s.save(&disk(&first)), None, "nothing to save");
        s.change("count", |k| k.typed("count", "9"));
        let (file, saved) = s.save(&disk(&first)).unwrap();
        assert!(file == EFFECTS && saved.contains("\"count\": 9,"));
        // Edited again before the file is seen to be saved: that goes on.
        s.change("count", |k| k.typed("count", "11"));
        s.look(EFFECTS, Some(saved.clone().into_bytes()));
        assert!(s.unsaved() && s.edits()[0]["count"] == 11);
        let (_, second) = s.save(&disk(&saved)).unwrap();
        s.look(EFFECTS, Some(second.clone().into_bytes()));
        assert!(!s.unsaved() && s.error.is_none() && s.trouble.is_none());
        // Someone else's file is not written over, nor are the edits lost.
        s.change("count", |k| k.typed("count", "12"));
        let theirs = second.replace("\"spread\": 0.45", "\"spread\": 0.46");
        assert_eq!(s.save(&disk(&theirs)), None);
        assert!(s.trouble.is_some() && s.edits()[0]["count"] == 11);
        s.go(true);
        assert!(s.edits()[0]["count"] == 12 && s.unsaved());
        // Nor is one with an error.
        s.look(EFFECTS, Some(b"{".to_vec()));
        assert!(s.error.is_some());
        assert_eq!(s.save(&disk("{")), None);
    }

    /// What a [`Stage`] saves goes here, and what it reads comes from here.
    struct Disk([RefCell<Vec<u8>>; 2]);

    impl Disk {
        fn read(&self, file: &str) -> Option<Vec<u8>> {
            let k = FILES.iter().position(|f| *f == file)?;
            Some(self.0[k].borrow().clone())
        }

        /// Save all there is to: the files written, in order. No weapon ever names
        /// an effect that is not there.
        fn save(&self, s: &mut Stage) -> Vec<usize> {
            let read = |file: &str| self.read(file);
            let (mut next, mut all) = (s.save(&read), Vec::new());
            while let Some((k, text)) = next {
                *self.0[k].borrow_mut() = text.into_bytes();
                all.push(k);
                let [effects, weapons] =
                    (self.0.each_ref()).map(|b| serde_json::from_slice::<Value>(&b.borrow()).unwrap());
                let effects = effects["effects"].as_array().unwrap();
                for hit in hits(&weapons) {
                    assert!(effects.iter().any(|e| e["name"] == *hit), "{hit} after {all:?}");
                }
                next = s.save_on(&read);
            }
            for (k, file) in FILES.into_iter().enumerate() {
                s.look(k, read(file));
            }
            assert!(!s.unsaved() && s.errors().is_none() && s.trouble.is_none());
            all
        }
    }

    #[test]
    fn a_hit_is_made_from_nothing_and_put_on_a_gun() {
        let mut s = stage(&[]);
        let disk = Disk(FILES.map(|f| RefCell::new(content(f))));
        assert!(
            ["heavy_gun", "amphibian_rockets"]
                .iter()
                .all(|w| s.armed().iter().any(|a| a == w))
        );
        assert!(
            !s.armed()
                .iter()
                .any(|w| ["gunner_gun", "scout_gun", "amphibian_gun"].contains(&w.as_str())),
            "beams"
        );
        // A piece, and its layers, a picture each.
        s.new_piece();
        assert_eq!(
            (s.piece(), s.edits().len(), s.trouble.as_deref()),
            (Some("piece"), 0, None)
        );
        s.rename_piece(" Cannon burst");
        assert_eq!(s.open_now(), "piece:cannon_burst");
        for (n, p) in ["flash", "fireball", "spark", "smoke"].into_iter().enumerate() {
            s.add(&format!("{}{p}", knobs::PICTURE));
            assert_eq!(
                (s.edits().len(), s.selected(), s.trouble.as_deref()),
                (n + 1, n, None),
                "{p}"
            );
        }
        s.add("scar");
        s.select(2);
        assert_eq!(s.list()[2].0, "spark · 16");
        s.change("count", |k| k.typed("count", "30"));
        s.change("picture", |k| k.picked("picture", "embers"));
        s.change("spin.1", |k| k.typed("spin.1", "90"));
        s.remake();
        assert_eq!(s.list()[2].0, "embers · 30");
        // On the timeline each is where it plays; one is dragged.
        s.wide = 100.0;
        let long = s.shown();
        let was = s.tracks();
        assert_eq!((was.len(), was[2].start, was[2].picture), (5, 0.0, Some("embers")));
        s.hold_track(2, 10.0);
        s.drag_track(20.0);
        s.remake();
        assert_eq!(s.shown(), long, "it stays as long while it is dragged");
        s.drop_track();
        let moved = s.tracks()[2].start;
        assert!((moved - 0.1 * long).abs() < 0.006, "{moved} of {long}");
        assert!(s.tracks()[2].cells[0] != s.tracks()[2].cells[CELLS - 1]);
        // Off alone: only its own layer goes.
        s.mute(2);
        let cat = s.played();
        let of = |cat: &Catalogue, name: &str| cat.effects[cat.effect(name).unwrap() as usize].layers.clone();
        assert_eq!(of(cat, "piece:cannon_burst").len(), 4);
        s.mute(2);

        // The gun's hit is one that others play: the first change makes it its own.
        s.choose("weapon:heavy_gun");
        assert_eq!((s.effect(), s.scale(), s.list().len()), ("impact", 6.0, 1));
        let before = s.now.effects.iter().filter(|e| !e.name.starts_with(PIECE)).count();
        s.add("piece:cannon_burst");
        assert_eq!(s.trouble, None);
        assert_eq!((s.effect(), s.scale(), s.list().len()), ("heavy_gun_hit", 6.0, 2));
        assert_eq!(s.used("cannon_burst"), ["heavy gun"]);
        s.select(0);
        s.remove();
        assert_eq!(s.list(), [("cannon burst".to_owned(), true, false)]);
        s.change("scale", |k| k.typed("scale", "2"));
        s.change("delay", |k| k.typed("delay", "0.5"));
        s.remake();
        let (own, piece) = (of(s.now, "heavy_gun_hit"), of(s.now, "piece:cannon_burst"));
        assert_eq!(own.len(), piece.len());
        for (own, piece) in own.iter().zip(&piece) {
            assert_eq!((own.scale, own.delay), (2.0 * piece.scale, 0.5 + piece.delay));
            assert!(own.metres && own.row == 0);
        }
        // The others hear and play what they did, and the sim's places stay.
        let game = Catalogue::parse(&content(FILE)).unwrap();
        for (k, e) in game.effects.iter().filter(|e| !e.name.starts_with(PIECE)).enumerate() {
            assert_eq!(
                (&s.now.effects[k].name, s.now.effects[k].layers.len()),
                (&e.name, e.layers.len())
            );
        }
        assert_eq!(s.now.effects[before].sounds.as_deref(), Some("impact"));
        // As it was: the effect the gun had.
        s.show_before(true);
        assert_eq!((s.effect(), s.list().len()), ("impact", 1));
        s.show_before(false);
        assert_eq!(s.effect(), "heavy_gun_hit");

        assert_eq!(disk.save(&mut s), [EFFECTS, WEAPONS]);
        let weapons = String::from_utf8(disk.read(FILES[WEAPONS]).unwrap()).unwrap();
        let old = String::from_utf8(content(FILES[WEAPONS])).unwrap();
        let changed = old.lines().zip(weapons.lines()).filter(|(a, b)| a != b).count();
        assert_eq!((old.lines().count(), changed), (weapons.lines().count(), 1));
        assert!(Catalogue::parse(&disk.read(FILE).unwrap()).is_ok());
        // A piece that something has does not go, and goes by its new name there.
        s.choose("piece:cannon_burst");
        s.drop_piece();
        assert!(s.trouble.take().is_some_and(|t| t.contains("heavy gun")));
        s.rename_piece("boom");
        s.choose("weapon:heavy_gun");
        assert_eq!(s.list()[0].0, "boom");
        s.own_piece();
        assert_eq!(s.list()[0].0, "boom 2");
        assert_eq!((s.used("boom").len(), s.used("boom_2").len()), (0, 1));
        s.go(true);
        assert_eq!((s.list()[0].0.as_str(), s.pieces().len()), ("boom", 1 + pieces_now()));
        // All the way back: what is saved again names nothing that is gone.
        while s.can_go(true) {
            s.go(true);
            assert_eq!(s.trouble, None);
        }
        assert_eq!(disk.save(&mut s), [WEAPONS, EFFECTS]);
        for (k, file) in FILES.into_iter().enumerate() {
            let [now, was] =
                [disk.read(FILES[k]).unwrap(), content(file)].map(|b| serde_json::from_slice::<Value>(&b).unwrap());
            assert!(now == was, "{file}");
        }
        while s.can_go(false) {
            s.go(false);
        }
        s.choose("weapon:heavy_gun");
        assert_eq!((s.effect(), s.list()[0].0.as_str()), ("heavy_gun_hit", "boom 2"));
    }

    #[test]
    fn a_piece_grows_with_what_plays_it_or_not() {
        let mut s = stage(&[("stage.effect", "rocket_hit")]);
        // Of a blast of 4 m, a piece made for one of 6.
        let large = |s: &Stage| {
            let l = s.now.effects[s.now.effect("rocket_hit").unwrap() as usize].layers[0];
            l.of(4.0) * l.scale
        };
        assert_eq!(large(&s), 4.0 / 6.0);
        s.change("grows", |k| k.picked("grows", "always as made"));
        s.remake();
        assert_eq!(large(&s), 1.0);
        // From here on it grows, and is as large here as it was.
        s.change("grows", |k| k.picked("grows", "with what plays it"));
        s.remake();
        assert_eq!((large(&s), &s.edits()[0]["sized_for"]), (1.0, &json!(4.0)));
        // The same once more is not the same pattern.
        s.duplicate();
        assert!(s.edits()[1]["seed"].as_u64().is_some_and(|k| k != 0));
        // What never ends is only for what a script holds.
        let offers = |s: &Stage| s.more_pieces().iter().any(|p| p.name == "thin_smoke");
        assert!(!offers(&s));
        s.choose("damage_fire");
        assert!(offers(&s));
        let held = |s: &Stage| s.ask(|k| Some(k.held)).unwrap();
        s.choose("piece:thin_smoke");
        assert!(held(&s));
        s.choose("piece:shell_hit");
        assert!(!held(&s));
    }

    #[test]
    fn the_weapons_are_there_once_a_broken_file_is_put_right() {
        let cat = kept(Catalogue::parse(&content(FILE)).unwrap());
        let mut s = Stage::new(&|_| None, cat);
        s.look(EFFECTS, Some(b"{".to_vec()));
        s.look(WEAPONS, Some(content(FILES[WEAPONS])));
        assert!(s.errors().is_some() && s.armed().is_empty());
        for (k, file) in FILES.into_iter().enumerate() {
            s.look(k, Some(content(file)));
        }
        assert!(s.errors().is_none() && s.armed().iter().any(|w| w == "heavy_gun"));
    }

    /// The pieces of the game's own file.
    fn pieces_now() -> usize {
        let cat = Catalogue::parse(&content(FILE)).unwrap();
        cat.effects.iter().filter(|e| e.name.starts_with(PIECE)).count()
    }

    #[test]
    fn layers_go_off_and_on_alone() {
        let mut s = stage(&[("stage.effect", "piece:shell_hit")]);
        until_start(&mut s);
        let left = |t: Turn| {
            let cat = t.cat.unwrap();
            cat.effects[cat.effect("piece:shell_hit").unwrap() as usize]
                .layers
                .clone()
        };
        let all = s.layers();
        assert_eq!(all.len(), 2);
        s.mute(0);
        assert_eq!(left(s.turn(0.01)), all[1..]);
        s.alone(0);
        assert_eq!(left(s.turn(0.01)), all[..1]);
        s.alone(0);
        s.mute(0);
        assert_eq!(left(s.turn(0.01)), all);
    }

    #[test]
    fn it_stands_still_where_it_is_told_to_and_an_edit_brings_it_back_there() {
        let mut s = stage(&[
            ("stage.effect", "explosion"),
            ("stage.wait", "1"),
            ("stage.hold", "0.5"),
        ]);
        let (frames, _) = until_start(&mut s);
        assert!((60..=62).contains(&frames));
        for _ in 0..40 {
            s.turn(1.0 / 60.0);
        }
        assert!(!s.playing && (s.age() - 0.5).abs() < 1e-4, "{}", s.age());
        s.mute(0);
        let mut frames = 0;
        while s.playing {
            s.turn(1.0 / 60.0);
            frames += 1;
        }
        assert!(
            (s.age() - 0.5).abs() < 1e-4 && frames < 30,
            "{frames} frames to {}",
            s.age()
        );
        s.step(0.1);
        for _ in 0..10 {
            s.turn(1.0 / 60.0);
        }
        assert!((s.age() - 0.6).abs() < 1e-4);
        // Half as fast.
        (s.speed, s.playing) = (0.5, true);
        let from = s.age();
        s.turn(0.02);
        assert!((s.age() - from - 0.01).abs() < 1e-5);
    }

    #[test]
    fn a_crowd_is_many_of_it_over_a_while() {
        let mut s = stage(&[("stage.effect", "impact"), ("stage.crowd", "1")]);
        let (_, t) = until_start(&mut s);
        assert_eq!(t.starts.len(), CROWD as usize);
        assert!(t.starts.iter().all(|s| (t.now..=t.now + CROWD_OVER).contains(&s.2)));
        let far = |p: &Placed| (p.pos[0] - 100.0).hypot(p.pos[2] - 200.0);
        assert!(t.starts.iter().all(|s| far(&s.1) < 100.0));
    }

    fn flare<'a>(cat: &'a Catalogue, name: &str) -> &'a effects::Flare {
        &cat.bursts[cat.burst_names.iter().position(|n| n == name).unwrap()].flare
    }

    #[test]
    fn an_end_of_a_laser_is_opened_and_changed() {
        let mut s = stage(&[("stage.effect", "laser_flash")]);
        until_start(&mut s);
        s.open_end("line.impact");
        assert_eq!(s.end().as_deref(), Some("beam_impact"));
        let texts: Vec<String> = s.list().into_iter().map(|l| l.0).collect();
        assert_eq!((texts.len(), &*texts[0], &*texts[9]), (10, "glow", "burn mark"));
        assert_eq!(texts[1], "sparks (streaks) · 18 · unit");
        let (note, shared) = s.note().unwrap();
        assert!(
            shared && note.contains("its own values: laser_touch, steady_impact."),
            "{note}"
        );
        // The glow changes in the air, and in this burst's entry alone.
        s.change("nits", |k| k.typed("nits", "20000"));
        let (cat, wiped) = go_on(&mut s, 0.1);
        let nits = |n: &str| flare(cat.unwrap(), n).nits;
        assert!(!wiped);
        assert_eq!(
            ["blaster_impact", "beam_impact", "steady_impact"].map(nits),
            [15000.0, 20000.0, 16000.0]
        );
        // Its spark is the file's.
        s.select(1);
        s.change("spark.gravity", |k| k.typed("spark.gravity", "5"));
        assert_eq!(s.file.as_ref().unwrap().now()["sparks"]["streaks"]["gravity"], 5.0);
        // Back, the end is shown again.
        s.close_end();
        s.choose("impact");
        s.go(true);
        assert_eq!((s.effect(), s.end().as_deref()), ("laser_flash", Some("beam_impact")));
        s.go(true);
        assert!(!s.unsaved());
    }

    #[test]
    fn a_burst_of_its_own_leaves_the_others() {
        let mut s = stage(&[("stage.effect", "laser_flash")]);
        until_start(&mut s);
        s.open_end("line.impact");
        s.own_end();
        assert_eq!(s.end().as_deref(), Some("laser_flash_impact"));
        // The places of the bursts moved: what is in the air goes.
        assert!(s.turn(0.01).wipe);
        s.change("radius.1", |k| k.typed("radius.1", "9"));
        go_on(&mut s, 0.1);
        let last = |s: &Stage, n: &str| flare(s.now, n).radius;
        assert_eq!(
            (last(&s, "laser_flash_impact"), last(&s, "beam_impact")),
            ([3.2, 9.0], [3.2, 7.2])
        );
        assert!(!s.note().unwrap().1, "nothing else has it");
        let (_, text) = s.save(&|file| Some(content(file))).unwrap();
        let entry = r#""laser_flash_impact": {"like": "beam_impact", "flare": {"radius": [3.2, 9.0]}}"#;
        assert!(text.contains(entry), "{text}");
        // Its sparks too.
        s.select(1);
        s.own_spark();
        s.change("spark.drag", |k| k.typed("spark.drag", "1"));
        go_on(&mut s, 0.1);
        let now = s.file.as_ref().unwrap().now();
        assert_eq!(
            now["bursts"]["laser_flash_impact"]["sprays"][0]["of"],
            "laser_flash_impact_streaks"
        );
        assert_eq!(
            (&now["sparks"]["streaks"]["drag"], s.now.sparks.len()),
            (&json!(2.6), 6)
        );
        while s.can_go(true) {
            s.go(true);
            s.turn(0.01);
        }
        assert_eq!((s.end().as_deref(), s.now.bursts.len()), (Some("beam_impact"), 7));
    }

    #[test]
    fn parts_come_and_go_and_are_off() {
        let mut s = stage(&[("stage.effect", "laser_flash")]);
        until_start(&mut s);
        s.open_end("line.impact");
        let of = |cat: &Catalogue| {
            let k = cat.burst_names.iter().position(|n| n == "beam_impact").unwrap();
            let b = &cat.bursts[k];
            (b.flare.nits > 0.0, b.sprays.len(), b.vapors.len(), b.heat.is_some())
        };
        s.alone(2);
        assert_eq!(of(s.turn(0.01).cat.unwrap()), (false, 1, 0, false));
        s.alone(2);
        s.mute(9);
        assert_eq!(of(s.turn(0.01).cat.unwrap()), (true, 6, 2, false));
        s.select(1);
        s.add("fine sparks");
        assert_eq!((s.selected(), s.list().len()), (2, 11));
        assert!(!s.list()[10].1, "the mark is still the one that is off");
        s.duplicate();
        s.select(10);
        s.remove();
        s.select(11);
        s.remove();
        assert_eq!(of(s.turn(0.01).cat.unwrap()), (true, 8, 1, false));
        s.add("burn mark");
        assert_eq!(s.list().last().unwrap().0, "burn mark");
        s.select(0);
        s.remove();
        assert_eq!(s.list().len(), 11, "the glow stays");
        // Closed, all are on.
        s.mute(0);
        s.close_end();
        assert!(of(s.turn(0.01).cat.unwrap()).0);
        assert_eq!(s.list().len(), 1);
    }

    #[test]
    fn the_beam_that_stays_on_plays_and_is_changed() {
        let mut s = stage(&[("stage.effect", BEAM)]);
        assert_eq!(s.list(), [("beam that stays on".to_owned(), true, false)]);
        let first = s.turn(1.0 / 60.0);
        assert!(first.wipe && first.starts.is_empty());
        assert_eq!(first.beams, [(u64::MAX, [88.0, 23.0, 201.0], [100.0, 20.0, 200.0])]);
        // It is on for a while, moves, goes off and comes again.
        let turns: Vec<Turn> = (0..600).map(|_| s.turn(1.0 / 60.0)).collect();
        let on = turns.iter().filter(|t| !t.beams.is_empty()).count();
        assert!((400..560).contains(&on), "{on}");
        assert!(
            turns
                .iter()
                .any(|t| t.beams.iter().any(|b| (b.2[2] - 204.0).abs() < 0.1))
        );
        // Its colour is the file's, and it goes on as that changes.
        s.change("line.color", |k| k.typed("line.color", "0.6 0.03 0.08"));
        let (cat, wiped) = go_on(&mut s, 0.1);
        assert!(!wiped && cat.unwrap().steady.color == [0.6, 0.03, 0.08]);
        s.hits(met::UNIT);
        s.turn(0.01);
        // (On the chest, on the side of the gun.)
        let (who, _, to) = s.turn(0.01).beams[0];
        assert_eq!(who, u64::MAX - 2);
        assert!((to[0] - 98.5).abs() < 0.02 && (to[1] - 25.0).abs() < 1e-3, "{to:?}");
        assert!(!s.hits(met::WATER), "a map with no water");
        assert_eq!(s.turn(0.01).water, Some(20.0));
        s.open_end("line.impact");
        assert_eq!(s.end().as_deref(), Some("steady_impact"));
        let (note, shared) = s.note().unwrap();
        assert!(
            !shared && note.starts_with("Only steady_beam (gunner_gun) plays it."),
            "{note}"
        );
        s.open_end("line.muzzle");
        s.own_end();
        assert_eq!(s.file.as_ref().unwrap().now()["steady"]["muzzle"], "steady_beam_muzzle");
        s.go(true);
        s.go(true);
        assert!(!s.unsaved());
        s.choose("impact");
        assert!(s.turn(0.01).beams.is_empty());
    }
}
