//! What stands and lies on the map, in two files of one form
//! (`ae_map::props`):
//!
//! * its **props** (`props.json`): rocks, trees, fallen trunks, what a unit
//!   goes around or crushes. Things of the world, and entities of the sim
//!   (`games/skirmish/src/props.rs`), which says only which of them are
//!   gone ([`Fallen`]);
//! * its **decor** (`decor.json`): stones, grass, twigs, tumbleweeds, which
//!   are in nobody's way. The client's alone: units walk over it, no
//!   message names it, and whether it is drawn is the player's (`decor`).
//!
//! What is left of a prop that was destroyed is its **wreck**, a model of its
//! own in the prop's row (`models/props/wrecks/<kind>`; a kind without one goes
//! into the ground). It is in nobody's way and stays. A large rock is in
//! chunks first, which stand as it did (`<kind>_broken`). The wreck of a unit
//! (`models/wrecks/<name>`) is an entity of the sim, a [`Wreck`], which takes
//! one of the rows kept for them while it is in sight ([`Wrecks`]).
//!
//! All are drawn as the units are, by the same cull, levels of detail,
//! prepass, shading and shadow pages, as the rows after the units' capacity
//! (`units_common.glsl`'s `isStill`; the decor's the last, `isDecor`), so
//! one costs its 32 bytes a frame copy, its placement and its caster
//! record, and none of a unit's columns, palette range, animation or
//! per-tick work. Decor too small to see shrinks away (`decorShown`).

use ae_render_sdk::scene::Env;
use ae_sdk::abi::name_id;
use ae_skirmish_components::{BROKEN, RUBBLE, Wreck};
use std::collections::{BTreeMap, BTreeSet};

pub const PROPS: &str = "props.json";
pub const DECOR: &str = "decor.json";
/// Bytes of a row after the units' columns.
pub const ROW_BYTES: u64 = 32;
const VERSION: u32 = 1;
/// Decor that casts no shadow. It is lower than the shadow lookup's offset
/// (2.5 texels, `unitShadowAt`) as soon as the camera is a little way off,
/// and the texels double at once, so its shadow went out in one step while
/// the camera zoomed. Its models are painted dark toward the ground instead
/// (`tools/props/plants.py`, `root`).
const FLAT: [&str; 2] = ["grass", "dry_grass"];
/// Ticks a tree takes to fall, and then to go; a rock breaks up in the last.
const TOPPLE: u64 = 18;
const SINK: u64 = 12;
/// A row nothing is drawn for: of no size.
const EMPTY: [f32; 8] = [0.0; 8];

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    version: u32,
    /// Model names (`models/props/<kind>.aemodel`, `client/decor/<kind>.aemodel`).
    kinds: Vec<String>,
    /// `[kind, x, z, turn, radius, sink, lean]` each: metres, the turn about
    /// the vertical in degrees, the lean to the ground's normal 0 to 1.
    props: Vec<(u32, f32, f32, f32, f32, f32, f32)>,
}

/// The rows as the shaders read them, two `vec4` each.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Props {
    /// The props', then those for the wrecks of units, then the decor's.
    pub rows: Vec<[f32; 8]>,
    /// How many of them are props.
    pub props: u32,
    /// The decor's first.
    pub decor: u32,
    /// The classes that cast no shadow ([`FLAT`]), a bit each.
    pub flat: u64,
    /// The props' classes that fall over, a bit each: the trees.
    tall: u64,
    /// By a prop's class and how far gone it is (`Felled::degree`), the one
    /// what is left of it is drawn as.
    left: BTreeMap<(u32, u32), u32>,
    /// The class of a unit's wreck, by its model's name.
    pub(crate) wrecks: BTreeMap<u64, u32>,
    /// Each piece of a wreck of a unit lies on the ground under it
    /// (`units_wrecks_fit.comp`; the setting `wrecks.fit`, default 1).
    fit: bool,
    /// The wrecks' classes whose models have a clip, their `Break`: such a
    /// wreck holds its body's pose a while, then flies apart (filled with
    /// the clip table, `units.rs`).
    pub(crate) breaks: BTreeSet<u32>,
    /// The setting `wrecks.break_at` (a tick; captures): each wreck that
    /// cooks off and came before it breaks from it, as far after it as it
    /// would after its shortest cooking.
    break_at: Option<u64>,
    /// The wrecks, by their models' names, that are corpses: they do not
    /// burn (`data/wrecks.json`'s `"remains": "rots"`).
    pub(crate) rots: BTreeSet<u64>,
}

/// The sim's wrecks (`games/skirmish/src/wrecks.rs`); the client reads
/// what each leaves.
pub const WRECKS: &str = "data/wrecks.json";

/// The wrecks of `bytes` (`data/wrecks.json`) that rot, by their names.
pub fn rotting(bytes: &[u8]) -> BTreeSet<u64> {
    #[derive(serde::Deserialize)]
    struct File {
        wrecks: BTreeMap<String, Kind>,
    }
    #[derive(serde::Deserialize)]
    struct Kind {
        remains: Option<String>,
    }
    let Ok(f) = serde_json::from_slice::<File>(bytes) else {
        return BTreeSet::new();
    };
    (f.wrecks.into_iter())
        .filter(|(_, k)| k.remains.as_deref() == Some("rots"))
        .map(|(name, _)| name_id(&name))
        .collect()
}

/// How long after it came a wreck that breaks holds its body's pose, at
/// least and at most: the smoke it came in has thinned. Each its own, so
/// that a battle's do not break together.
pub const BREAK_AFTER: [f32; 2] = [2.5, 4.0];
/// How long after its tick a wreck that breaks while in sight still makes
/// its pop (one that came into sight later breaks without).
const POP_LATE_TICKS: u64 = 15;

/// The tick wreck `entity`, come at tick `came`, breaks at: a share of
/// [`BREAK_AFTER`] from both.
pub fn breaks_at(entity: u64, came: u64) -> u64 {
    let seconds = BREAK_AFTER[0] + (BREAK_AFTER[1] - BREAK_AFTER[0]) * share(mix(entity, came));
    came + (seconds * crate::TICKS_PER_SECOND as f32).round() as u64
}

/// How long after it came a wreck that cooks off starts to burn.
const COOK_FROM: f32 = 0.6;
/// How long `wreck_fire` burns (its layers' longest): a wreck that cooks
/// off sooner starts it that far into it, so that it ends as it blows up.
const BURNS: f32 = 3.4;

/// What a wreck shows where the player sees it: its place, the radius of
/// the body that left it, a seed and what it is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pop {
    pub at: [f32; 2],
    pub radius: f32,
    pub seed: u32,
    pub kind: PopKind,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PopKind {
    /// A cooking wreck burns (`wreck_fire`, silent), from `age` seconds
    /// into it.
    Burn { age: f32 },
    /// It blows up and breaks (`wreck_burst`).
    Burst,
}

/// A hash of `a` and `b` (splitmix64).
fn mix(a: u64, b: u64) -> u64 {
    let mut h = a ^ b.rotate_left(32) ^ 0x9e37_79b9_7f4a_7c15;
    h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

/// A share in [0, 1) of `h`.
fn share(h: u64) -> f32 {
    (h >> 40) as f32 / (1u64 << 24) as f32
}

/// The most joints of a wreck whose pieces are fitted: `ae_wreck`'s
/// `max_pieces` (32), the body's and the root's. The engine says no still
/// class's joints, so each wreck row's palette range holds this many and
/// the shader fits a class of 2 to this many (`piecesFitted`).
pub const WRECK_JOINTS: u32 = 34;

/// The still classes the engine names (`units.still.named`), in their order
/// after those it does not: `class:rows:name` each.
fn named(setting: &str) -> Vec<(u32, u32, u64)> {
    let one = |s: &str| {
        let mut w = s.split(':');
        let (class, rows, name) = (w.next()?, w.next()?, w.next()?);
        Some((
            class.parse().ok()?,
            rows.parse().ok()?,
            u64::from_str_radix(name, 16).ok()?,
        ))
    };
    setting.split(',').map(|s| one(s).expect("units.still.named")).collect()
}

impl Props {
    /// The map's, when the engine has their models: its still classes, the
    /// props' kinds, then the decor's, then the wrecks' by name
    /// (`units.still`; a scene without units has none).
    pub fn of(env: &Env) -> Self {
        let (first, still) = (
            env.setting_or("units.still.first", 0u32),
            env.setting_or("units.still", 0u32),
        );
        let named = env.setting("units.still.named").map_or(Vec::new(), named);
        let still = still - named.len() as u32;
        let mut all = Self::default();
        let mut kinds = 0;
        let mut read = |file: &str| {
            let bytes = (kinds < still).then(|| ae_render_sdk::content::read(file)).flatten()?;
            let (rows, names) = Self::parse(&bytes, first + kinds).expect(file);
            let of = first + kinds;
            kinds += names.len() as u32;
            assert!(kinds <= still, "{file} is not the engine's");
            Some((rows, names, of))
        };
        let props = read(PROPS);
        let decor = match env.setting_or("decor", 1u32) {
            0 => None,
            _ => read(DECOR),
        };
        if let Some((rows, names, first)) = props {
            all.tall = bits(&names, first, |n| n.contains("tree"));
            all.rows = rows;
            all.name(&names, first, &named);
        } else {
            all.name(&[], first, &named);
        }
        if let Some((rows, names, first)) = decor {
            all.flat = bits(&names, first, |n| FLAT.contains(&n));
            all.rows.extend(rows);
        }
        // `wrecks.fit=0`: each wreck lies whole, as its row stands.
        all.fit = env.setting_or("wrecks.fit", 1u8) != 0 && !all.wrecks.is_empty();
        all.break_at = env.setting("wrecks.break_at").and_then(|t| t.parse().ok());
        all.rots = ae_render_sdk::content::read(WRECKS).map_or_else(BTreeSet::new, |b| rotting(&b));
        all
    }

    /// The rows kept for the wrecks of units: the first (after the units'
    /// capacity) and how many.
    pub fn wreck_rows(&self) -> (u32, u32) {
        (self.props, self.decor - self.props)
    }

    /// The joints of each wreck row's palette range (0: no wreck's pieces
    /// are fitted to the ground).
    pub fn piece_joints(&self) -> u32 {
        if self.fit { WRECK_JOINTS } else { 0 }
    }

    /// The `named` classes are the wrecks of the props' `kinds`, kind k being
    /// class `first` + k, and the others the units', which get rows after the
    /// props': as many as the engine draws of one.
    fn name(&mut self, kinds: &[String], first: u32, named: &[(u32, u32, u64)]) {
        self.props = self.rows.len() as u32;
        let kinds: BTreeMap<u64, (u32, u32)> = (kinds.iter().zip(first..))
            .flat_map(|(k, class)| {
                let broken = name_id(&format!("{k}_broken"));
                [(name_id(k), (class, RUBBLE)), (broken, (class, BROKEN))]
            })
            .collect();
        let mut rows = 0;
        for &(class, most, name) in named {
            match kinds.get(&name) {
                Some(&left) => {
                    self.left.insert(left, class);
                }
                None => {
                    self.wrecks.insert(name, class);
                    rows = rows.max(most);
                }
            }
        }
        self.decor = self.props + rows;
        self.rows.resize(self.decor as usize, EMPTY);
    }

    /// The rows of `bytes`, kind k drawn as class `first` + k, and the
    /// kinds' names.
    fn parse(bytes: &[u8], first: u32) -> Result<(Vec<[f32; 8]>, Vec<String>), String> {
        let file: File = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        if file.version != VERSION {
            return Err(format!("version {} (this module reads {VERSION})", file.version));
        }
        let rows = file
            .props
            .iter()
            .map(|&(kind, x, z, turn, radius, sink, lean)| {
                if kind as usize >= file.kinds.len() {
                    return Err(format!("kind {kind} of {}", file.kinds.len()));
                }
                let (sin, cos) = (0.5 * turn.to_radians()).sin_cos();
                Ok([x, z, radius, sink, sin, cos, lean, (first + kind) as f32])
            })
            .collect::<Result<_, _>>()?;
        Ok((rows, file.kinds))
    }
}

/// The bits of the `kinds` that `are`, kind k being class `first` + k.
fn bits(kinds: &[String], first: u32, are: impl Fn(&str) -> bool) -> u64 {
    (kinds.iter().zip(first..))
        .filter(|(kind, _)| are(kind))
        .fold(0, |bits, (_, class)| bits | 1 << class)
}

impl Props {
    /// Prop `index`'s row `age` ticks after it was felled the way `dir`
    /// points. A tree falls over first. Then its wreck is there, where its
    /// kind has one: a rock's lies as the rock did, a tree's the way the tree
    /// fell (its model lies along +x) and along the slope. Another goes into
    /// the ground, and is of no size once it is gone: nothing draws it then.
    /// One that is only broken stands as it stood.
    fn felled(&self, index: u32, age: u64, dir: [f32; 2], degree: u32) -> [f32; 8] {
        let mut row = self.rows[index as usize];
        let class = row[7] as u32;
        if degree == BROKEN {
            row[7] = self.left.get(&(class, BROKEN)).map_or(row[7], |&c| c as f32);
            return row;
        }
        let tall = self.tall >> (class & 63) & 1 != 0;
        let falls = if tall { TOPPLE } else { 0 };
        if let Some(&wreck) = self.left.get(&(class, RUBBLE)).filter(|_| age >= falls) {
            row[7] = wreck as f32;
            if tall {
                // A turn about +y takes +x toward -z.
                let (sin, cos) = (-0.5 * dir[1].atan2(dir[0])).sin_cos();
                (row[4], row[5], row[6]) = (sin, cos, 1.0);
            }
            return row;
        }
        if age >= falls + SINK {
            row[2] = 0.0;
            return row;
        }
        let going = age.saturating_sub(falls) as f32 / SINK as f32;
        if tall {
            // Leaning past the ground's normal: over by this angle, toward
            // the heading in place of the depth (`units_common.glsl`).
            let t = (age as f32 / TOPPLE as f32).min(1.0);
            row[6] = -(t * t * 1.45).max(1e-3);
            row[3] = dir[1].atan2(dir[0]);
            row[2] *= 1.0 - going;
        } else {
            row[3] += going * 1.2 * row[2];
        }
        row
    }
}

/// The props this player has seen gone, from the sim's `Felled` rows. They stay
/// gone out of sight, so it is kept here and not read off a frame; another
/// observer's are others, and so are another match's.
#[derive(Debug, Default)]
pub struct Fallen {
    observer: Option<u32>,
    /// The last frame's tick: an earlier one is of another match.
    tick: u64,
    /// Those still going, a prop each.
    going: BTreeMap<u32, Fell>,
    /// Those told of, as they were last.
    all: BTreeMap<u32, Fell>,
}

/// How a prop was felled: the tick, which way and how far (`Felled::degree`).
pub type Fell = (u64, [f32; 2], u32);

impl Fallen {
    /// The frame of `tick` for `observer` names `felled`: the rows that are
    /// others from now on go to `out` (the row's place and itself). `whole`:
    /// every row ever changed, as the buffers were made anew.
    pub fn update(
        &mut self,
        props: &Props,
        tick: u64,
        observer: u32,
        felled: impl Iterator<Item = (u32, Fell)>,
        whole: bool,
        out: &mut Vec<(u32, [f32; 8])>,
    ) {
        if self.observer != Some(observer) || tick < self.tick {
            // What the last one knew stands again, until this one sees it.
            out.extend(self.all.keys().map(|&k| (k, props.rows[k as usize])));
            *self = Self {
                observer: Some(observer),
                ..Self::default()
            };
        }
        self.tick = tick;
        for (k, f) in felled.filter(|f| f.0 < props.props) {
            if self.all.get(&k).is_none_or(|was| was.2 < f.2) {
                self.all.insert(k, f);
                self.going.insert(k, f);
            }
        }
        let row = |(&k, f): (&u32, &Fell)| (k, props.felled(k, tick.saturating_sub(f.0), f.1, f.2));
        out.extend(if whole { &self.all } else { &self.going }.iter().map(row));
        self.going.retain(|_, f| tick.saturating_sub(f.0) < TOPPLE + SINK);
    }
}

/// The wrecks of units in sight, each in one of the rows kept for them.
#[derive(Debug, Default)]
pub struct Wrecks {
    /// Whose a row is, and the row as it was last said.
    rows: Vec<(Option<u64>, [f32; 8])>,
    /// Each row's tick to break at, as the shader counts ticks (0: none, or
    /// it lies broken), whether its pop is made and whether it burns.
    breaks: Vec<(u32, bool, bool)>,
    /// The pops of the ticks since they were last taken.
    pub pops: Vec<Pop>,
}

impl Wrecks {
    /// `seen` are in sight at `tick` (the entity, the wreck, its place): the
    /// rows that are others from now on go to `out`, all with a wreck in them
    /// if the buffers were made anew (`whole`). One of a model there is no
    /// class for is not drawn, and with more than there are rows the oldest.
    pub fn update(
        &mut self,
        props: &Props,
        tick: u64,
        mut seen: Vec<(u64, Wreck, [f32; 2])>,
        whole: bool,
        out: &mut Vec<(u32, [f32; 8])>,
    ) {
        let rows = (props.decor - props.props) as usize;
        if whole {
            *self = Self::default();
        }
        self.rows.resize(rows, (None, EMPTY));
        self.breaks.resize(rows, (0, false, false));
        seen.retain(|(_, w, _)| props.wrecks.contains_key(&w.model));
        if seen.len() > rows {
            seen.sort_unstable_by_key(|&(e, w, _)| (std::cmp::Reverse(w.tick), e));
            seen.truncate(rows);
        }
        let mut new: BTreeMap<u64, _> = seen.iter().map(|(e, w, at)| (*e, (w, at))).collect();
        let row = |(w, at): (&Wreck, &[f32; 2])| {
            let left = w.ends.saturating_sub(tick).min(w.sinks) as f32 / w.sinks.max(1) as f32;
            let sink = (1.0 - left) * 1.2 * w.radius;
            let class = props.wrecks[&w.model];
            // Its pieces lie each on its own ground: it does not lean whole.
            let lean = if props.fit { 0.0 } else { w.lean };
            [at[0], at[1], w.radius, sink, w.sin, w.cos, lean, class as f32]
        };
        // Those that have a row keep it; the others take the free ones.
        let mut next: Vec<_> = (self
            .rows
            .iter()
            .map(|(e, _)| e.and_then(|e| Some((e, new.remove(&e)?)))))
        .collect();
        for (e, w) in new {
            let free = next.iter_mut().find(|s| s.is_none());
            *free.expect("as many rows as wrecks") = Some((e, w));
        }
        let rows = self.rows.iter_mut().zip(&mut self.breaks);
        for (k, ((was, breaks), next)) in rows.zip(next).enumerate() {
            let now = (next.map(|n| n.0), next.map_or(EMPTY, |n| row(n.1)));
            if now.1 != was.1 {
                out.push((props.props + k as u32, now.1));
            }
            // A new wreck in the row (or a heap in its place, which does not
            // break) breaks anew. A machine's first wreck cooks off: it burns
            // and blows up. One destroyed as it came (crushed while its body
            // died) lies broken as it sinks, and a corpse rots.
            let anchor = match next {
                Some((e, (w, _)))
                    if props.breaks.contains(&props.wrecks[&w.model])
                        && !props.rots.contains(&w.model)
                        && w.ends > w.tick + w.sinks =>
                {
                    match props.break_at {
                        // Blown apart: it says when.
                        _ if w.breaks != 0 => w.breaks,
                        // Each still its own share of the spread.
                        Some(t) if w.tick < t => {
                            let least = (BREAK_AFTER[0] * crate::TICKS_PER_SECOND as f32).round() as u64;
                            t + (breaks_at(e, w.tick) - w.tick).saturating_sub(least)
                        }
                        _ => breaks_at(e, w.tick),
                    }
                }
                _ => 0,
            };
            if anchor as u32 != breaks.0 || now.0 != was.0 {
                *breaks = (anchor as u32, false, false);
            }
            let Some((e, (w, at))) = next.filter(|_| anchor != 0) else {
                *was = now;
                continue;
            };
            // It blows up.
            if !breaks.1 && tick > anchor {
                breaks.1 = true;
                // (The frames of tick anchor + 1 draw it from its start.)
                if tick - anchor <= POP_LATE_TICKS {
                    self.pops.push(Pop {
                        at: *at,
                        radius: w.radius,
                        seed: (e ^ (e >> 32) ^ anchor) as u32,
                        kind: PopKind::Burst,
                    });
                }
            }
            // It burns till then.
            let rate = crate::TICKS_PER_SECOND as f32;
            let from = w.tick + (COOK_FROM * rate).round() as u64;
            // So that it ends as it blows up.
            let lit = from.max(anchor.saturating_sub((BURNS * rate).round() as u64));
            if !breaks.2 && tick >= lit && tick < anchor {
                breaks.2 = true;
                let skipped = lit.saturating_sub(from) as f32 / rate;
                self.pops.push(Pop {
                    at: *at,
                    radius: w.radius,
                    seed: (e ^ (e >> 32) ^ w.tick) as u32,
                    kind: PopKind::Burn {
                        age: skipped + (tick - lit) as f32 / rate,
                    },
                });
            }
            *was = now;
        }
    }
}

impl Wrecks {
    /// Each row's tick to break at, as `units_wrecks_fit.comp` reads them.
    pub fn breaks(&self) -> impl Iterator<Item = u32> + '_ {
        self.breaks.iter().map(|b| b.0)
    }
}

/// The frame's wrecks of units: the entity, the wreck and its place.
pub fn wrecks() -> Vec<(u64, Wreck, [f32; 2])> {
    use ae_sdk::Component;
    use ae_sdk::nav::Position;
    let mut out = Vec::new();
    for chunk in ae_render_sdk::world::Query::new(&[Wreck::ID, Position::ID]).chunks() {
        // SAFETY: the columns hold these components (the sim's layouts).
        let (wrecks, at) = unsafe { (chunk.column::<Wreck>(0), chunk.column::<Position>(1)) };
        let rows = chunk.entities().iter().zip(wrecks.iter().zip(at));
        out.extend(rows.map(|(&e, (w, p))| (e, *w, [p.x, p.y])));
    }
    out
}

/// The frame's felled props: each one's place in `props.json`, when it was
/// felled, which way and how far.
pub fn felled() -> Vec<(u32, Fell)> {
    use ae_sdk::Component;
    use ae_skirmish_components::{Felled, Prop};
    let mut out = Vec::new();
    for chunk in ae_render_sdk::world::Query::new(&[Prop::ID, Felled::ID]).chunks() {
        // SAFETY: the columns hold these components (the sim's layouts).
        let (props, felled) = unsafe { (chunk.column::<Prop>(0), chunk.column::<Felled>(1)) };
        out.extend(
            props
                .iter()
                .zip(felled)
                .map(|(p, f)| (p.index, (f.tick, [f.dx, f.dy], f.degree))),
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_creatures_corpses_rot_and_the_machines_wrecks_burn() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../games/skirmish/content/data/wrecks.json"
        );
        let rots = rotting(&std::fs::read(path).unwrap());
        for name in ["alien", "demon", "frog", "orc", "orc_heap"] {
            assert!(rots.contains(&name_id(name)), "{name}");
        }
        for name in ["leela", "mike", "mike_heap", "station"] {
            assert!(!rots.contains(&name_id(name)), "{name}");
        }
    }

    #[test]
    fn a_row_is_its_place_then_its_turn_and_class() {
        let file = br#"{"version": 1, "kinds": ["a", "b"], "props": [[1, 10, 20, 180, 3, 0.5, 0.25]]}"#;
        let rows = Props::parse(file, 19).unwrap().0;
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0][..4], [10.0, 20.0, 3.0, 0.5]);
        assert!((rows[0][4] - 1.0).abs() < 1e-6 && rows[0][5].abs() < 1e-6);
        assert_eq!(rows[0][6..], [0.25, 20.0]);
    }

    /// The shaders find the props' rows after the units' columns.
    #[test]
    fn the_shaders_count_the_columns_as_the_feed_does() {
        let glsl = include_str!("../shaders/units_common.glsl");
        let define = format!("#define ATTRIBUTE_COUNT {}u", crate::feed::ATTRIBUTE_COUNT);
        assert!(glsl.lines().any(|l| l == define));
    }

    #[test]
    fn a_kind_the_file_does_not_name_is_refused() {
        let file = br#"{"version": 1, "kinds": ["a"], "props": [[1, 0, 0, 0, 1, 0, 0]]}"#;
        assert!(Props::parse(file, 0).is_err());
    }

    #[test]
    fn low_grass_casts_no_shadow() {
        let kinds = ["stone_a", "grass", "dry_bush", "dry_grass"].map(String::from);
        let flat = bits(&kinds, 30, |n| FLAT.contains(&n));
        assert_eq!(flat, 1 << 31 | 1 << 33);
        let decor = include_bytes!("../../../games/skirmish/maps/mesas/decor.json");
        let names = Props::parse(decor, 0).unwrap().1;
        assert!(FLAT.iter().all(|f| names.iter().any(|n| n == f)), "{names:?}");
    }

    /// A felled prop goes over some ticks, stays gone out of sight and in
    /// buffers made anew, and stands again for another observer.
    #[test]
    fn a_felled_prop_goes_and_stays_gone() {
        let file = br#"{"version": 1, "kinds": ["rock", "tree_a"], "props":
            [[0, 10, 20, 0, 3, 0.5, 0.25], [1, 30, 20, 0, 5, 0.5, 0.0], [0, 50, 20, 0, 3, 0.5, 0.25]]}"#;
        let (rows, names) = Props::parse(file, 4).unwrap();
        let props = Props {
            props: 3,
            tall: bits(&names, 4, |n| n.contains("tree")),
            rows,
            ..Props::default()
        };
        let mut fallen = Fallen::default();
        let mut step = |tick: u64, observer: u32, felled: &[u32], whole: bool| {
            let mut out = Vec::new();
            let felled = felled.iter().map(|&k| (k, (100, [0.0, 1.0], RUBBLE)));
            fallen.update(&props, tick, observer, felled, whole, &mut out);
            out
        };
        assert!(step(99, 0, &[], true).is_empty());
        let first = step(100, 0, &[0, 1], false);
        assert_eq!(first[0], (0, props.rows[0]));
        assert!(first[1].1[6] < 0.0 && first[1].1[2] == 5.0);
        // Out of sight at once: they go on going.
        let mid = step(106, 0, &[], false);
        assert!(mid[0].1[3] > 1.0 && mid[0].1[2] == 3.0, "{mid:?}");
        assert!((mid[1].1[3] - 0.5 * std::f32::consts::PI).abs() < 1e-6, "toward +y");
        assert!(mid[1].1[6] < first[1].1[6]);
        let end = step(100 + TOPPLE + SINK, 0, &[], false);
        assert!(end.iter().all(|(_, r)| r[2] == 0.0) && end.len() == 2);
        assert!(step(200, 0, &[0, 1], false).is_empty(), "told of again");
        assert_eq!(step(201, 0, &[], true).len(), 2);
        assert_eq!(step(202, 1, &[], false), [(0, props.rows[0]), (1, props.rows[1])]);
        // Found gone later: no fall to see.
        assert_eq!(step(900, 1, &[1], false)[0].1[2], 0.0);
        // The next match starts with all of them.
        assert_eq!(step(3, 1, &[], false), [(1, props.rows[1])]);
    }

    /// What is left of a prop stays: a rock's as the rock lay, at once, a
    /// tree's the way it fell, once it is down.
    #[test]
    fn a_felled_prop_leaves_its_wreck() {
        let file = br#"{"version": 1, "kinds": ["rock", "tree_a", "log"], "props":
            [[0, 10, 20, 90, 3, 0.5, 0.25], [1, 30, 20, 0, 5, 0.5, 0.0], [2, 50, 20, 0, 3, 0.5, 0.25]]}"#;
        let (rows, names) = Props::parse(file, 4).unwrap();
        let mut props = Props {
            tall: bits(&names, 4, |n| n.contains("tree")),
            rows,
            ..Props::default()
        };
        let engine = format!(
            "7:1:{:x},8:1:{:x},9:40:{:x},10:1:{:x}",
            name_id("rock"),
            name_id("tree_a"),
            name_id("stan"),
            name_id("rock_broken")
        );
        props.name(&names, 4, &named(&engine));
        assert_eq!((props.props, props.decor, props.rows.len()), (3, 43, 43));
        assert_eq!(props.wrecks, BTreeMap::from([(name_id("stan"), 9)]));
        let rock = props.felled(0, 0, [0.0, 1.0], RUBBLE);
        assert_eq!(rock[..7], props.rows[0][..7]);
        assert_eq!(rock[7], 7.0);
        assert_eq!(props.felled(0, 10_000, [0.0, 1.0], RUBBLE), rock);
        // Broken first, then rubble, each once told; a broken one whose model
        // the content lacks stands whole.
        let mut fallen = Fallen::default();
        let mut told = |tick: u64, degree: u32| {
            let mut out = Vec::new();
            let felled = [(0, (tick, [0.0, 1.0], degree))];
            fallen.update(&props, tick, 0, felled.into_iter(), false, &mut out);
            out.iter().map(|(_, r)| r[7]).collect::<Vec<_>>()
        };
        assert_eq!(told(100, BROKEN), [10.0]);
        assert!(told(200, BROKEN) == [10.0] && told(201, BROKEN).is_empty());
        assert_eq!(told(300, RUBBLE), [7.0]);
        assert_eq!(props.felled(2, 5, [1.0, 0.0], BROKEN), props.rows[2]);
        let falling = props.felled(1, TOPPLE - 1, [0.6, 0.8], RUBBLE);
        assert!(falling[7] == 5.0 && falling[6] < -1.0);
        let down = props.felled(1, TOPPLE, [0.6, 0.8], RUBBLE);
        assert_eq!((down[2], down[3], down[6], down[7]), (5.0, 0.5, 1.0, 8.0));
        // Its +x turned about +y by the row's quaternion, as `rotate` does.
        let (s, c) = (down[4], down[5]);
        let x = [1.0 - 2.0 * s * s, -2.0 * s * c];
        assert!(
            (x[0] - 0.6).abs() < 1e-6 && (x[1] - 0.8).abs() < 1e-6,
            "lies along {x:?}"
        );
        // The log's kind has none: gone.
        assert_eq!(props.felled(2, SINK, [1.0, 0.0], RUBBLE)[2], 0.0);
    }

    /// A unit's wreck has a row of its own while it is in sight, goes into the
    /// ground at its end, and leaves the row to another.
    #[test]
    fn a_wreck_has_a_row_while_it_is_seen() {
        let mut props = Props {
            rows: vec![[1.0; 8]; 5],
            ..Props::default()
        };
        props.name(&[], 4, &[(9, 2, 77)]);
        let wreck = |tick: u64| Wreck {
            model: 77,
            tick,
            ends: tick + 1000,
            sinks: 60,
            breaks: 0,
            radius: 3.0,
            sin: 0.6,
            cos: 0.8,
            lean: 0.5,
        };
        let at = |e: u64, tick: u64| (e, wreck(tick), [e as f32, 20.0]);
        let drawn = |e: u64, sink: f32| [e as f32, 20.0, 3.0, sink, 0.6, 0.8, 0.5, 9.0];
        let mut all = Wrecks::default();
        let mut step = |tick: u64, seen: &[(u64, u64)], whole: bool| {
            let mut out = Vec::new();
            let seen = seen.iter().map(|&(e, t)| at(e, t)).collect();
            all.update(&props, tick, seen, whole, &mut out);
            out
        };
        assert_eq!(step(10, &[(30, 10)], true), [(5, drawn(30, 0.0))]);
        assert!(step(11, &[(30, 10)], false).is_empty(), "nothing is new");
        assert_eq!(step(12, &[(30, 10), (20, 12)], false), [(6, drawn(20, 0.0))]);
        assert_eq!(step(13, &[(30, 10), (20, 12)], true).len(), 2, "in buffers made anew");
        // A third takes the oldest's row; out of sight, a row is empty.
        let three = step(14, &[(30, 10), (20, 12), (40, 14)], false);
        assert_eq!(three.len(), 1);
        assert_eq!(three[0].1, drawn(40, 0.0));
        let gone = step(15, &[(40, 14)], false);
        assert!(gone.len() == 1 && gone[0].1 == EMPTY, "{gone:?}");
        // Half under at half of its last ticks.
        let end = step(14 + 1000 - 30, &[(40, 14)], false);
        assert!((end[0].1[3] - 1.8).abs() < 1e-5, "{end:?}");
        // One of a model there is no class for.
        let mut other = at(50, 900);
        other.1.model = 78;
        let mut out = Vec::new();
        Wrecks::default().update(&props, 900, vec![other], true, &mut out);
        assert!(out.is_empty());
    }

    /// The committed map's files read.
    #[test]
    fn the_mesas_props_read() {
        let props = include_bytes!("../../../games/skirmish/maps/mesas/props.json");
        let decor = include_bytes!("../../../games/skirmish/maps/mesas/decor.json");
        for file in [&props[..], &decor[..]] {
            assert!(!Props::parse(file, 19).unwrap().0.is_empty());
        }
    }
}
