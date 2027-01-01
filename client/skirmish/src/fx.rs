//! The effects the module starts:
//!
//! * the sim's: the records on the game's `fx` channel, which Skirmish's
//!   stream systems keep (`games/skirmish/src/view.rs`): each frame
//!   ([`Fx::take`]) the module takes its turn, acknowledges each record it
//!   has not drawn yet once the frame shows its tick (`ack`, the tick),
//!   and starts it as far into its life as the frame is past its start (a
//!   lasting effect the player saw late starts part way). A radar record
//!   (`FX_RADAR`: the player has its point on radar, not in sight) is
//!   only heard: it starts no layer. When its lasting effect comes into
//!   sight the full record replaces it and starts drawn, part way, without
//!   a second sound. An effect a script holds (`FX_HELD`) runs until its
//!   record leaves the channel;
//! * the client's: the X key's and `--exercise`'s shells
//!   (`FrameData::shells`, [`Fx::shells`]): an `explosion` on land, a
//!   `water_hit` on the water, and the settings' explosions;
//! * the water motion of the rows ([`Fx::motion`], master's): a floating
//!   hull's bow spray, a diving unit's bubbles.
//!
//! An effect is its layers in the catalogue (`effects::catalogue`, the
//! game's `content/data/effects.json`): bursts and emitters of particle
//! kinds, scorch marks and blasts in the waves, each on the surfaces it
//! names. A started effect runs ([`Fx::advance`]) until its last layer is
//! done. What a frame starts ([`Started`]) goes to the particles, the
//! decals and the waves.

use crate::beams::{MOST_FIRES, Ribbon};
use crate::effects::{Aim, Catalogue, FILE, Layer, LayerKind, Shows, surface};
use crate::feed::{
    ATTR_ALOFT, ATTR_CLASS, ATTR_PREV_ALOFT, ATTR_PREV_ROT_X, ATTR_PREV_X, ATTR_PREV_Y, ATTR_RADIUS, ATTR_ROT_X,
    ATTR_VIEW, ATTR_WATER, ATTR_X, ATTR_Y, Feed, VIEW_SEEN,
};
use crate::flares::{Shot, Site};
use crate::particles::{Burst, Toward};
use crate::rays;
use crate::units::Hull;
use ae_skirmish_components::{
    FX_AIR, FX_ATTACHED, FX_BONE_SHIFT, FX_CHANNEL, FX_HELD, FX_JOINT, FX_LINE, FX_MISSED, FX_RADAR, FX_WATER,
    FxRecord, fx_read, fx_write,
};
use glam::{Quat, Vec2, Vec3};

/// The client's shells: on land, on the water.
pub const EXPLOSION: &str = "explosion";
pub const WATER_HIT: &str = "water_hit";
/// How deep an explosion throws up a third of what one at the surface does, metres.
const HEAVE_DEPTH: f32 = 6.0;
/// How far over the water one splashes a third of what one at the surface does, metres.
const SPLASH_HEIGHT: f32 = 4.0;
/// A shell's blast radius on the water, metres a unit of its scale: a
/// `water_hit`'s scale is its blast's radius in metres, as the sim's
/// weapons send it (`blasts`), and a shell's is about 1.
const SHELL_BLAST: f32 = 6.0;
/// Ticks between water-motion bursts (master's 0.16 s).
pub const MOTION_TICKS: u64 = 5;
/// Ticks between a floating hull's sprays: one goes metres in the time
/// between two bursts of bubbles, and its spray would come in puffs.
pub const SPRAY_TICKS: u64 = 1;
/// How far out a bow meets the water, of how far out its deck ends.
const RAKE: f32 = 0.9;

pub use ae_render_sdk::abi::module::SHELL_WATER;

/// A bolt whose target died longer ago than this, seconds, as it gets there
/// flies on.
const FALLS_FOR: f32 = 0.2;
/// One that meets nothing fades from this share of its way on, and ends within
/// these shares of the shot's length.
const FADES_FROM: f32 = 0.6;
const ENDS: [f32; 2] = [0.9, 1.15];

/// What a frame starts.
#[derive(Debug, Default, PartialEq)]
pub struct Started {
    pub bursts: Vec<Burst>,
    /// Scorch marks: where (x, z), the size, the seed.
    pub scars: Vec<([f32; 2], f32, u32)>,
    /// What fell wet on the ground: where (x, z), how large, the seed.
    pub stains: Vec<([f32; 2], crate::effects::Stain, u32)>,
    /// Blasts in the waves: where (x, z), the crater radius, the seed, and
    /// how long ago it went off (seconds).
    pub blasts: Vec<([f32; 2], f32, u32, f32)>,
    /// The shots' lines as bright as they still are, drawn this frame only.
    pub lines: Vec<Ribbon>,
    /// What the lasers set off at their ends.
    pub shots: Vec<Shot>,
    pub fires: Vec<Fire>,
    /// The aircraft whose engines burn, and how much of that is there (0 to 1: one
    /// starts, or goes out).
    pub engines: Vec<(u64, f32)>,
    /// Where the sim says a beam burns the ground.
    pub burns: Vec<Vec2>,
}

impl Started {
    pub fn clear(&mut self) {
        self.bursts.clear();
        self.scars.clear();
        self.stains.clear();
        self.blasts.clear();
        self.lines.clear();
        self.shots.clear();
        self.burns.clear();
        self.fires.clear();
        self.engines.clear();
    }
}

/// Flames on a joint of a unit, as they are this frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fire {
    pub look: crate::effects::Fire,
    /// The unit's row in the feed, the bone, and where from it (metres).
    pub row: u32,
    pub bone: u32,
    pub offset: [f32; 3],
    /// About where that is: x, the height over the unit's ground, z.
    pub near: [f32; 3],
    pub scale: f32,
    pub seed: u32,
    /// Its own of [`MOST_FIRES`] for as long as it burns.
    pub slot: u32,
    /// Seconds it has burnt, and how much of it is there.
    pub age: f32,
    pub on: f32,
}

/// A fire or an engine takes so long to catch, and to go out once it is let go of,
/// seconds.
const CATCHES: f32 = 0.5;
const GOES_OUT: f32 = 0.7;

/// `n` of the game's first plasma bolts that hang in the air about `focus` and
/// stream there, each its own way (the `bolts.show` setting).
pub fn hang(n: u32, focus: Vec3, now: f32) -> Vec<Ribbon> {
    let bolt = catalogue().effects.iter().find_map(|e| e.bolt_line());
    let Some((line, length, p)) = bolt else {
        return Vec::new();
    };
    let wide = (n as f32).sqrt().ceil().max(1.0) as u32;
    (0..n)
        .map(|k| {
            let place = |i: u32, n: u32| i as f32 - 0.5 * (n - 1) as f32;
            let (x, z) = (place(k % wide, wide), place(k / wide, n.div_ceil(wide)));
            let at = focus + Vec3::new(x * 1.2 * length, 4.0, z * 0.5 * length);
            let turn = 0.35 * k as f32;
            let half = Vec3::new(turn.cos(), 0.12 * (1.7 * k as f32).sin(), turn.sin()) * (0.5 * length);
            let (from, to) = ((at - half).to_array(), (at + half).to_array());
            Ribbon::new(from, to, 1.0, line.width, line.color).plasma(
                p,
                k.wrapping_mul(0x9e37_79b9),
                now,
                (at + half - (at - half)).length(),
                0.0,
                100.0,
            )
        })
        .collect()
}

thread_local! {
    /// What the effect editor plays in place of the content's file.
    static SHOWN: std::cell::Cell<Option<&'static Catalogue>> = const { std::cell::Cell::new(None) };
}

/// From now on [`catalogue`] is `cat` (the effect editor's). What was made
/// from the last one (the particles' kinds, [`Fx`]) is the caller's to renew.
pub fn show(cat: &'static Catalogue) {
    SHOWN.set(Some(cat));
}

/// The game's catalogue (read at the first call; empty, with a warning,
/// when the module has no content or the file is bad).
pub fn catalogue() -> &'static Catalogue {
    if let Some(shown) = SHOWN.get() {
        return shown;
    }
    static CATALOGUE: std::sync::OnceLock<Catalogue> = std::sync::OnceLock::new();
    CATALOGUE.get_or_init(|| {
        let Some(bytes) = ae_render_sdk::content::read(FILE) else {
            eprintln!("no {FILE} in the content: no effects");
            return Catalogue::default();
        };
        Catalogue::parse(&bytes).unwrap_or_else(|e| {
            eprintln!("{e}: no effects");
            Catalogue::default()
        })
    })
}

/// Where a started effect is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placed {
    /// x, the height (above the ground or the water where `ground`; else
    /// the world's), z.
    pub pos: [f32; 3],
    pub ground: bool,
    /// A [`surface`] bit: the layers that show.
    pub surface: u8,
    /// Metres above the water's surface, below 0 under it (`None`: on land).
    pub over: Option<f32>,
    pub scale: f32,
    pub seed: u32,
    /// The entities a `follow` or `along` layer uses (0: none).
    pub from: u64,
    pub to: u64,
    /// On `from` ([`FX_ATTACHED`]): where on it, in its frame from its
    /// ground point. Each layer is placed from the unit as drawn then
    /// (`pos` keeps the height base: 0 above the ground, or the world
    /// height of a diver's ground point), and at `pos` as sent when the
    /// unit is not in the feed.
    pub local: Option<[f32; 3]>,
    /// The record's `pos` (where it is when its unit is not drawn).
    pub sent: [f32; 3],
    /// A shot's line ([`FX_LINE`]): its far end (its near one is `sent`).
    pub end: Option<[f32; 3]>,
    /// The shot met something there.
    pub met: bool,
    /// How much farther it would have gone, metres.
    pub on: f32,
    /// The bone it stays on, and where from it ([`FX_JOINT`]).
    pub joint: Option<(u32, [f32; 3])>,
    /// Which way the gun points or the shot flew, of any length; 0: not known.
    pub way: Vec3,
    /// How the aircraft it is on flies, metres a second: what it sets off there
    /// goes on with that.
    pub vel: Vec3,
}

impl Placed {
    /// A record's place: under the water at its depth (world height), over
    /// it (`FX_WATER`), or on land.
    pub fn of(r: &FxRecord, water: Option<f32>) -> Self {
        // Over water, how far above its surface it is (below 0: under it).
        let level = water.unwrap_or(0.0);
        let over = match (r.depth > 0.0, r.flags & FX_WATER != 0) {
            (true, _) => Some(r.pos[1] - r.depth),
            (false, true) if r.flags & FX_LINE != 0 => Some(r.local[1] - level),
            (false, true) => Some(r.pos[1]),
            (false, false) => None,
        };
        let surface = match over {
            _ if r.flags & FX_AIR != 0 => surface::AIR,
            None => surface::GROUND,
            Some(over) if over < -0.05 => surface::UNDERWATER,
            Some(_) => surface::WATER,
        };
        let (pos, ground) = if r.depth > 0.0 {
            ([r.pos[0], level - r.depth + r.pos[1], r.pos[2]], false)
        } else {
            (r.pos, true)
        };
        let attached = r.flags & FX_ATTACHED != 0;
        // On a unit, the height base: over the ground, or a diver's ground
        // point under the water.
        let base = if r.depth > 0.0 {
            water.unwrap_or(0.0) - r.depth
        } else {
            0.0
        };
        Self {
            pos: if attached { [pos[0], base, pos[2]] } else { pos },
            ground,
            surface,
            over,
            scale: r.scale,
            seed: r.seed,
            from: r.from,
            to: r.to,
            local: attached.then_some(r.local),
            sent: pos,
            end: (r.flags & FX_LINE != 0).then_some(r.local),
            met: r.flags & (FX_LINE | FX_MISSED) == FX_LINE,
            on: Vec3::from(r.dir).length(),
            joint: (r.flags & FX_JOINT != 0).then_some((r.flags >> FX_BONE_SHIFT, r.dir)),
            way: match r.flags {
                f if f & FX_JOINT != 0 => Vec3::ZERO,
                f if f & FX_LINE != 0 => Vec3::from(r.local) - Vec3::from(r.pos),
                _ => r.dir.into(),
            },
            vel: Vec3::ZERO,
        }
    }

    /// On land (`water` false) or on the water at `(x, z)`, `y` above it (below
    /// 0: under the water).
    pub fn at(x: f32, y: f32, z: f32, water: bool, scale: f32, seed: u32) -> Self {
        Self {
            pos: [x, y, z],
            ground: true,
            surface: match water {
                false => surface::GROUND,
                true if y < -0.05 => surface::UNDERWATER,
                true => surface::WATER,
            },
            over: water.then_some(y),
            scale,
            seed,
            from: 0,
            to: 0,
            local: None,
            sent: [x, y, z],
            end: None,
            met: false,
            on: 0.0,
            joint: None,
            way: Vec3::ZERO,
            vel: Vec3::ZERO,
        }
    }

    /// What the particles of `l` fly toward: up where there is no way.
    fn toward(&self, l: &Layer) -> Toward {
        let mut way = self.way.normalize_or_zero();
        // What comes down on the ground (or the water) flies on off it.
        let lands = self.local.is_none() && self.to == 0 && (self.end.is_none() || l.arrives);
        if lands && l.aim == Aim::Forward {
            way.y = way.y.abs();
        }
        let way = match l.aim {
            Aim::Forward if way != Vec3::ZERO => way,
            Aim::Back if way != Vec3::ZERO => -way,
            _ => Vec3::Y,
        };
        Toward {
            way: way.to_array(),
            cone: l.cone,
        }
    }
}

/// An effect running: its layers fire as its time passes.
#[derive(Clone, Debug)]
struct Running {
    effect: u32,
    /// Its entity when a script holds it ([`FX_HELD`]; else 0).
    held: u64,
    /// When its script let go of it: only its fire and engines are left, and go out.
    out: Option<f32>,
    /// Its fire's ([`Fire::slot`]).
    slot: Option<u32>,
    at: Placed,
    /// The module clock when it started (its time 0).
    t0: f32,
    /// Per layer: fired (a burst), or particles emitted (an emitter; `None`
    /// until its first frame).
    fired: Vec<bool>,
    emitted: Vec<Option<u32>>,
    /// Its scars and blasts are already on the ground and in the waves (a
    /// lasting effect started again for a new observer).
    marked: bool,
    /// Per layer, of a bolt that has left: how far the firing unit had moved
    /// by then.
    left: Vec<Option<Vec3>>,
    /// How far it has moved since the effect started.
    carried: Vec3,
    /// Previous interpolated positions of the firing unit and contact.
    source: Option<Spot>,
    target: Option<Spot>,
    /// The contact's unit has had a row (seen, or on the radar).
    known: bool,
    /// The effect's time when that was first seen dying or gone.
    lost: Option<f32>,
}

/// Which of the [`MOST_FIRES`] places for a fire the running effects have, a
/// bit each.
#[derive(Debug, Default)]
struct Slots([u64; MOST_FIRES / 64]);

impl Slots {
    /// The first free one, taken; `None`: all are.
    fn take(&mut self) -> Option<u32> {
        let word = self.0.iter().position(|w| *w != u64::MAX)?;
        let bit = self.0[word].trailing_ones();
        self.0[word] |= 1 << bit;
        Some(word as u32 * 64 + bit)
    }

    fn free(&mut self, slot: Option<u32>) {
        if let Some(slot) = slot {
            self.0[slot as usize / 64] &= !(1 << (slot % 64));
        }
    }
}

#[derive(Debug)]
pub struct Fx {
    cat: &'static Catalogue,
    running: Vec<Running>,
    /// The fires' of `running`.
    slots: Slots,
    /// The observer the running effects are for.
    observer: Option<u32>,
    /// The lasting effects (their entities) whose scars and blasts were
    /// laid, while the channel holds them.
    marked: std::collections::BTreeSet<u64>,
    /// The lasting effects (their entities) heard from a radar record,
    /// while the channel holds them: their full record, when they come
    /// into sight, is drawn and not heard again. Emptied by a switch (the
    /// world's voices stop; what the new observer has is heard again).
    sounded: std::collections::BTreeSet<u64>,
    /// The module clock of the last frame.
    now: f32,
    /// The tick of the last water motion.
    motion: Option<u64>,
    sprayed: Option<u64>,
    bubble: Option<u32>,
    bow_spray: Option<u32>,
    explosion: Option<u32>,
    water_hit: Option<u32>,
    /// The records started since the caller last took them, for their
    /// sounds (`sound::Want::of`).
    pub heard: Vec<Heard>,
}

/// A record's effect as its sound needs it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Heard {
    /// The effect's index in the catalogue.
    pub effect: u32,
    pub at: Placed,
    /// Seconds into its life at the frame.
    pub age: f32,
}

impl Heard {
    /// Its place in world metres: the record's place as sent, its height
    /// over the water at `water`, over the ground taken at `ground` (the
    /// module has no heights on the CPU: the caller passes the camera's
    /// focus height).
    pub fn world(&self, water: Option<f32>, ground: f32) -> [f32; 3] {
        let [x, y, z] = self.at.sent;
        let base = match (self.at.ground, self.at.surface) {
            (false, _) => 0.0,
            (true, surface::WATER) => water.unwrap_or(ground),
            (true, surface::AIR) if self.at.over.is_some() => water.unwrap_or(ground),
            (true, _) => ground,
        };
        [x, base + y, z]
    }
}

impl Default for Fx {
    fn default() -> Self {
        Self::with(catalogue())
    }
}

/// The particles a burst layer makes at `scale` (scaled ones within 0.5
/// to 4 of it, rounded).
fn count(l: &Layer, scale: f32) -> u32 {
    match l.scaled {
        true => (l.count as f32 * scale.clamp(0.5, 4.0)).round() as u32,
        false => l.count,
    }
}

impl Fx {
    pub fn with(cat: &'static Catalogue) -> Self {
        Self {
            cat,
            running: Vec::new(),
            slots: Slots::default(),
            observer: None,
            marked: Default::default(),
            sounded: Default::default(),
            now: 0.0,
            motion: None,
            sprayed: None,
            bubble: cat.kind("bubble"),
            bow_spray: cat.kind("bow_spray"),
            explosion: cat.effect(EXPLOSION),
            water_hit: cat.effect(WATER_HIT),
            heard: Vec::new(),
        }
    }

    /// Drop all that runs, for the same observer (the effect editor: what it
    /// plays from now on is the catalogue shown, [`show`]).
    pub fn stop(&mut self) {
        let observer = self.observer;
        *self = Self {
            observer,
            ..Self::default()
        };
    }

    /// What runs goes on as `cat` has it (the effect editor's: the same layers
    /// with other values).
    pub fn recast(&mut self, cat: &'static Catalogue) {
        self.cat = cat;
        self.running
            .retain(|r| (cat.effects.get(r.effect as usize)).is_some_and(|e| e.layers.len() == r.fired.len()));
    }

    /// The module's turn on the `fx` channel (on the engine only) for a
    /// frame showing `tick` at `alpha` for `observer`, the module clock at
    /// `now`: each record not drawn yet whose tick the frame shows is
    /// acknowledged (`ack = tick`) and started as far into its life as the
    /// frame is past its start. A new observer drops what runs; true then
    /// (the caller wipes the particles: what the new observer sees starts
    /// again).
    pub fn take(&mut self, tick: u64, alpha: f32, observer: u32, now: f32, water: Option<f32>) -> bool {
        let Some(mut turn) = ae_render_sdk::channel::begin(FX_CHANNEL) else {
            return false;
        };
        let (header, mut records) = fx_read(&turn.shared);
        let new = Self::acknowledge(&mut records, tick);
        if !new.is_empty() {
            turn.shared = fx_write(&header, &records);
            turn.commit();
        } else {
            drop(turn);
        }
        self.forget(&records);
        self.from_records(&new, tick, alpha, observer, now, water)
    }

    /// [`Fx::take`]'s handling of the channel's `records` at `tick`, apart
    /// from the channel: each record not drawn yet whose tick the frame
    /// shows is acknowledged (`ack = tick`) and returned.
    pub fn acknowledge(records: &mut [FxRecord], tick: u64) -> Vec<FxRecord> {
        let mut new = Vec::new();
        for r in records.iter_mut() {
            if r.ack == 0 && r.start < tick {
                r.ack = tick;
                new.push(*r);
            }
        }
        new
    }

    /// The lasting effects the channel's `records` no longer hold leave
    /// `marked` and `sounded`, and the held ones stop: they make no more
    /// particles, and those they made live on. After the turn: the sim may be waiting for
    /// it.
    pub fn forget(&mut self, records: &[FxRecord]) {
        if self.marked.is_empty() && self.sounded.is_empty() && self.running.iter().all(|r| r.held == 0) {
            return;
        }
        let held: std::collections::BTreeSet<u64> = records.iter().map(|r| r.id).collect();
        let (cat, now) = (self.cat, self.now);
        self.running.retain_mut(|r| {
            if r.held == 0 || held.contains(&r.held) {
                return true;
            }
            (r.held, r.out) = (0, Some(now));
            let layers = &cat.effects[r.effect as usize].layers;
            let stays = (layers.iter()).any(|l| matches!(l.kind, LayerKind::Fire(_) | LayerKind::Engine));
            if !stays {
                self.slots.free(r.slot);
            }
            stays
        });
        self.marked.retain(|id| held.contains(id));
        self.sounded.retain(|id| held.contains(id));
    }

    /// Start `records` (just acknowledged) for a frame at `tick` and
    /// `alpha`: the frame draws `tick - 1 + alpha`, a record's effect began
    /// at its `start`. True when `observer` is new (what ran is dropped).
    /// A lasting effect started before lays no second scar or blast. A
    /// radar record ([`FX_RADAR`]) is heard and starts nothing; a lasting
    /// effect heard so is not heard again when its full record comes.
    // (It starts effects from records; it constructs nothing.)
    #[allow(clippy::wrong_self_convention)]
    pub fn from_records(
        &mut self,
        records: &[FxRecord],
        tick: u64,
        alpha: f32,
        observer: u32,
        now: f32,
        water: Option<f32>,
    ) -> bool {
        let switched = self.observer.is_some_and(|o| o != observer);
        if self.observer != Some(observer) {
            self.running.clear();
            self.slots = Slots::default();
            self.sounded.clear();
            self.observer = Some(observer);
        }
        let rate = crate::TICKS_PER_SECOND as f32;
        for r in records {
            let elapsed = ((tick as f32 - 1.0 + alpha - r.start as f32) / rate).max(0.0);
            let at = Placed::of(r, water);
            let heard = Heard {
                effect: r.effect,
                at,
                age: elapsed,
            };
            if r.flags & FX_RADAR != 0 {
                if r.id == 0 || self.sounded.insert(r.id) {
                    self.heard.push(heard);
                }
                continue;
            }
            if r.id == 0 || !self.sounded.contains(&r.id) {
                self.heard.push(heard);
            }
            let marked = r.id != 0 && !self.marked.insert(r.id);
            self.start(r.effect, at, now - elapsed);
            if let Some(run) = self.running.last_mut() {
                run.marked = marked;
                run.held = if r.flags & FX_HELD != 0 { r.id } else { 0 };
            }
        }
        switched
    }

    /// Start effect `effect` at `at`, its time 0 at module clock `t0`; an
    /// index the catalogue lacks is skipped.
    pub fn start(&mut self, effect: u32, at: Placed, t0: f32) {
        let Some(e) = self.cat.effects.get(effect as usize) else {
            return;
        };
        // (No fire where there is no slot left.)
        let burns = e.layers.iter().any(|l| matches!(l.kind, LayerKind::Fire(_)));
        let slot = if burns { self.slots.take() } else { None };
        self.running.push(Running {
            effect,
            held: 0,
            out: None,
            slot,
            at,
            t0,
            fired: vec![false; e.layers.len()],
            emitted: vec![None; e.layers.len()],
            left: vec![None; e.layers.len()],
            carried: Vec3::ZERO,
            marked: false,
            source: None,
            target: None,
            known: false,
            lost: None,
        });
    }

    /// The frame's shells (`FrameData::shells`): x, z, scale as `f32` bits
    /// (scale 0: none), then the seed, its top bit [`SHELL_WATER`]. On land
    /// an explosion, on the water a water hit.
    pub fn shells(&mut self, words: &[[u32; 4]], now: f32) {
        for w in words {
            let scale = f32::from_bits(w[2]);
            if scale > 0.0 {
                let (x, z) = (f32::from_bits(w[0]), f32::from_bits(w[1]));
                self.shell(x, z, scale, w[3] & !SHELL_WATER, w[3] & SHELL_WATER != 0, now);
            }
        }
    }

    /// A shell at `(x, z)`: an explosion on land, a water hit over `water`.
    pub fn shell(&mut self, x: f32, z: f32, scale: f32, seed: u32, water: bool, now: f32) {
        let (effect, y, scale) = match water {
            true => (self.water_hit, 0.0, scale * SHELL_BLAST),
            false => (self.explosion, 1.0, scale),
        };
        if let Some(e) = effect {
            self.start(e, Placed::at(x, y, z, water, scale, seed), now);
        }
    }

    /// Fire what is due of the running effects at module clock `now`
    /// (`feed`: where `follow` and `along` layers' entities are, at
    /// `alpha`); drop the finished ones.
    pub fn advance(&mut self, now: f32, feed: Option<&Feed>, alpha: f32, out: &mut Started) {
        let cat = self.cat;
        self.now = now;
        self.running.retain_mut(|r| {
            let e = &cat.effects[r.effect as usize];
            let t = now - r.t0;
            let mut done = true;
            let bolt = e.bolt();
            // Keep a flash attached while it burns. A flying bolt retains
            // its launch point, where the unit was as it left. Ground
            // contacts remain in world space.
            if let Some(end) = &mut r.at.end {
                if let Some(p) = contact_at(feed, r.at.from, alpha) {
                    let moved = p.since(r.source.replace(p).unwrap_or(p));
                    if bolt.is_none() {
                        r.at.sent = (Vec3::from(r.at.sent) + moved).to_array();
                    } else {
                        r.carried += moved;
                    }
                }
                if let Some(p) = contact_at(feed, r.at.to, alpha) {
                    let moved = p.since(r.target.replace(p).unwrap_or(p));
                    *end = (Vec3::from(*end) + moved).to_array();
                }
                // Out of sight but on the radar it still stands: the end
                // stays where it was last seen, and the shot gets there.
                let there = entity_at(feed, r.at.to, alpha).is_some();
                r.known |= there;
                let dead = match there {
                    // (An aircraft that falls is still there to be hit.)
                    true => feed.is_some_and(|f| f.is_dying(r.at.to)) && aloft_at(feed, r.at.to, alpha).is_none(),
                    false => r.known,
                };
                if dead {
                    r.lost.get_or_insert(t);
                }
            }
            let (met, lost) = (r.at.met, r.lost);
            // Whether what gets to its end at `at` stops there.
            let stops = |at: f32| met && lost.is_none_or(|lost| at - lost <= FALLS_FOR);
            // Where the bolt of the layers that follow it leaves from.
            let mut gun = Vec3::from(r.at.sent) + r.carried;
            for (k, l) in e.layers.iter().enumerate() {
                let mark = matches!(l.kind, LayerKind::Scar(_) | LayerKind::Blast(_));
                if l.on & r.at.surface == 0 || (mark && r.marked) {
                    continue;
                }
                let mut since = t - l.delay;
                let left = r.out.map_or(1.0, |out| 1.0 - (now - out) / GOES_OUT);
                if let LayerKind::Engine = l.kind {
                    if left > 0.0 {
                        done = false;
                        let on = (since / CATCHES).clamp(0.0, 1.0) * left.min(1.0);
                        out.engines.push((r.at.from, on));
                    }
                    continue;
                }
                if let LayerKind::Fire(look) = l.kind {
                    if left > 0.0 {
                        done = false;
                        let fire = burning(&r.at, look, l, since, left.min(1.0), feed, alpha);
                        out.fires.extend(fire.zip(r.slot).map(|(f, slot)| Fire { slot, ..f }));
                    }
                    continue;
                }
                if r.out.is_some() {
                    continue;
                }
                if let LayerKind::Line(line) = l.kind {
                    let Some(to) = r.at.end else { continue };
                    if since >= 0.0 {
                        r.left[k].get_or_insert(r.carried);
                    }
                    let carried = r.left[k].unwrap_or(r.carried);
                    let from = Vec3::from(r.at.sent) + carried;
                    gun = from;
                    let way = Vec3::from(to) - from;
                    let long = way.length();
                    // The part of it that shows, metres along, and how bright.
                    let (a, b, bright, life) = match line.shows {
                        Shows::Flash { life, .. } => (0.0, long, (1.0 - since / life).powi(2), life),
                        Shows::Bolt { speed, length, .. } => {
                            let head = since * speed;
                            if stops(l.delay + long / speed) {
                                let a = (head - length).clamp(0.0, long);
                                (a, head.clamp(0.0, long), 1.0, (long + length) / speed)
                            } else {
                                // Not all at one distance.
                                let h = (r.at.seed ^ k as u32).wrapping_mul(0x9e37_79b9) >> 16;
                                let share = ENDS[0] + (ENDS[1] - ENDS[0]) * h as f32 / 65535.0;
                                let reach = (long + r.at.on) * share;
                                let x = ((head / reach - FADES_FROM) / (1.0 - FADES_FROM)).clamp(0.0, 1.0);
                                let bright = 1.0 - x * x * (3.0 - 2.0 * x);
                                ((head - length).max(0.0), head, bright, reach / speed)
                            }
                        }
                    };
                    // What it sets off at the gun, and where it burns as it
                    // gets there: once each, unless it is long past.
                    let dir = way.normalize_or(Vec3::X);
                    let mut go = |burst: Option<u8>, site: Site, ago: f32| {
                        if let Some(burst) = burst.filter(|_| ago < 0.5) {
                            let unit = if site.met == 0 { r.at.from } else { r.at.to };
                            let anchor = contact_at(feed, unit, alpha).map(|p| (unit, p));
                            out.shots.push(Shot {
                                anchor,
                                burst,
                                site,
                                seed: (r.at.seed ^ (k as u32 + 1).wrapping_mul(0x9e37_79b9)) ^ site.met as u32,
                                color: line.color,
                                age: ago,
                            });
                        }
                    };
                    if since >= 0.0 && !std::mem::replace(&mut r.fired[k], true) {
                        go(line.bursts.muzzle, Site::muzzle(from, dir, line.width), since);
                    }
                    let gets = match line.shows {
                        Shows::Flash { .. } => 0.0,
                        Shows::Bolt { speed, .. } => long / speed,
                    };
                    if since >= gets && r.emitted[k].is_none() {
                        r.emitted[k] = Some(0);
                        let hits = match line.shows {
                            Shows::Flash { .. } => met,
                            Shows::Bolt { .. } => stops(l.delay + gets),
                        };
                        if hits {
                            let end = Vec3::from(to);
                            let site = match r.at.to {
                                0 => Site::ground(end, dir, line.width),
                                unit => Site::unit(end, dir, entity_at(feed, unit, alpha), line.width),
                            };
                            go(line.bursts.impact, site, since - gets);
                        }
                    }
                    if (0.0..life).contains(&since) {
                        let at = |d: f32| (from + way * (d / long.max(1e-6))).to_array();
                        let mut ribbon = Ribbon::new(at(a), at(b), bright, line.width, line.color);
                        let t = rays::tuning();
                        if let Shows::Flash { life, look } = line.shows {
                            let which = rays::picked(t.pick, look, r.at.seed as usize, cat);
                            let s = rays::flash_shown(&cat.looks[which as usize].life, since, life);
                            let side = rays::side_of(way.normalize_or(Vec3::X));
                            ribbon = Ribbon::new(at(a), at(b), 1.0, line.width, line.color)
                                .ray(which, r.at.seed, since, side, &s);
                        }
                        if let Shows::Bolt { speed, length, plasma } = line.shows {
                            let seed = r.at.seed ^ (k as u32 + 1).wrapping_mul(0x9e37_79b9);
                            ribbon = ribbon.plasma(plasma, seed, since, length, since * speed - b, a);
                        }
                        out.lines.push(ribbon);
                    }
                    done &= since >= life;
                    continue;
                }
                let mut place = r.at;
                if l.arrives {
                    let (Some(to), Some(speed), true) = (r.at.end, e.arrival(), r.at.met) else {
                        continue;
                    };
                    let arrives = gun.distance(Vec3::from(to)) / speed;
                    if !stops(arrives) {
                        continue;
                    }
                    since -= arrives;
                    (place.pos, place.sent, place.ground) = (to, to, false);
                    place.vel = flight_of(feed, r.at.to);
                } else if r.at.end.is_some() {
                    // At the gun: a shot's own place is no height above the ground.
                    let at = gun.to_array();
                    (place.pos, place.sent, place.ground) = (at, at, false);
                    place.vel = flight_of(feed, r.at.from);
                }
                if l.rate > 0.0 {
                    let through = l.rate * since.clamp(0.0, l.duration);
                    let mut due = through as u32;
                    if l.uneven {
                        // Each comes some time within its turn.
                        let h = (r.at.seed ^ l.seed ^ due.wrapping_mul(0x9e37_79b9)).wrapping_mul(0x85eb_ca6b);
                        due += u32::from(through.fract() >= (h >> 16) as f32 / 65536.0);
                    }
                    // A late start skips what it would have emitted.
                    let mut from = *r.emitted[k].get_or_insert(due);
                    if l.duration.is_infinite() {
                        // Nor does one left alone (no frames were drawn)
                        // make up for more than half a second.
                        from = from.max(due.saturating_sub((0.5 * l.rate).ceil() as u32));
                    }
                    if due > from {
                        // Each lot its own seed, or all would fly one way.
                        place.seed ^= from.wrapping_mul(0x85eb_ca6b);
                        fire(cat, l, &place, due - from, 0.0, feed, alpha, out);
                        r.emitted[k] = Some(due);
                    }
                    done &= since >= l.duration;
                } else if !r.fired[k] {
                    if since < 0.0 {
                        done = false;
                        continue;
                    }
                    r.fired[k] = true;
                    let n = count(l, l.of(r.at.scale));
                    fire(cat, l, &place, n, since, feed, alpha, out);
                }
            }
            if done {
                self.slots.free(r.slot);
            }
            !done
        });
    }
    /// The rows the observer owns or sees that moved: every
    /// [`SPRAY_TICKS`] of `feed`'s ticks a floating hull (`hulls`, by class)
    /// throws spray to both sides of its bow, every [`MOTION_TICKS`] a diving
    /// one (its `Dive` depth) bubbles at its stern. Only on a map with water
    /// (`water`, its level).
    pub fn motion(&mut self, feed: &Feed, hulls: &[Hull], water: Option<f32>, out: &mut Started) {
        let Some(level) = water else { return };
        let (Some(bubble), Some(bow_spray)) = (self.bubble, self.bow_spray) else {
            return;
        };
        let due = |last: Option<u64>, every: u64| {
            feed.tick != 0 && last.is_none_or(|last| last > feed.tick || feed.tick - last >= every)
        };
        let (sprays, bubbles) = (due(self.sprayed, SPRAY_TICKS), due(self.motion, MOTION_TICKS));
        if sprays {
            self.sprayed = Some(feed.tick);
        }
        if bubbles {
            self.motion = Some(feed.tick);
        }
        if !sprays && !bubbles {
            return;
        }
        const MIN_TRAVEL_SQ: f32 = 0.01;
        let c = &feed.columns;
        let f = |attr: usize, row: usize| f32::from_bits(c[attr][row]);
        // (`c` is indexed by column, then by row: `r` is a row.)
        #[allow(clippy::needless_range_loop)]
        for r in 0..feed.len() {
            if c[ATTR_VIEW][r] > VIEW_SEEN {
                continue;
            }
            let p = Vec2::new(f(ATTR_X, r), f(ATTR_Y, r));
            let travel = p - Vec2::new(f(ATTR_PREV_X, r), f(ATTR_PREV_Y, r));
            if travel.length_squared() <= MIN_TRAVEL_SQ {
                continue;
            }
            let depth = f(ATTR_WATER, r);
            let hull = hulls.get(c[ATTR_CLASS][r] as usize).copied().unwrap_or_default();
            let radius = f(ATTR_RADIUS, r).clamp(1.0, 12.0);
            let burst = |at: Vec2, y: f32| Burst {
                pos: [at.x, y, at.y],
                ground: false,
                ground_at: None,
                effect: bubble,
                count: 3,
                scale: (radius / 3.0).clamp(0.7, 1.8),
                seed: feed.tick as u32 ^ at.x.to_bits().rotate_left(13) ^ at.y.to_bits(),
                age: 0.0,
                toward: Toward::default(),
                vel: [0.0; 3],
            };
            // Where it points, not where it drifts: a long hull slides in a turn.
            let turned = Quat::from_xyzw(
                f(ATTR_ROT_X, r),
                f(ATTR_ROT_X + 1, r),
                f(ATTR_ROT_X + 2, r),
                f(ATTR_ROT_X + 3, r),
            );
            let nose = turned * Vec3::X;
            let ahead = (Vec2::new(nose.x, nose.z).try_normalize()).unwrap_or_else(|| travel.normalize());
            if depth > 0.0 {
                if bubbles {
                    out.bursts.push(burst(p - ahead * (radius * hull.stern), level - depth));
                }
            } else if hull.floats && sprays && travel.dot(ahead) > 0.0 {
                // (The stem rakes back from the deck to the water.)
                let bow = p + ahead * (radius * RAKE * hull.bow);
                for side in [ahead.perp(), -ahead.perp()] {
                    // Off the stem and low: what goes up falls on the deck.
                    let way = Vec3::new(side.x * 0.8 + ahead.x * 0.35, 0.42, side.y * 0.8 + ahead.y * 0.35);
                    let b = burst(bow + side * (0.05 * radius), 0.2);
                    out.bursts.push(Burst {
                        ground: true,
                        effect: bow_spray,
                        count: 5,
                        scale: (radius / 8.0).clamp(0.6, 1.2),
                        toward: Toward {
                            way: way.normalize().to_array(),
                            cone: Some([0.0, 16.0]),
                        },
                        ..b
                    });
                }
            }
        }
    }
}

/// Where a unit is drawn: x and z, and the height of an aircraft's middle in
/// the air (`None`: it is on the ground, whose height the GPU has).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spot {
    pub at: Vec2,
    pub up: Option<f32>,
}

impl Spot {
    /// How far it has moved since it was at `was`.
    pub fn since(self, was: Spot) -> Vec3 {
        let moved = self.at - was.at;
        let rose = self.up.zip(was.up).map_or(0.0, |(now, was)| now - was);
        Vec3::new(moved.x, rose, moved.y)
    }
}

/// Only attach visible effects to visible models. Radar and last-known
/// positions can jump away from the point where the shot was last seen.
pub(crate) fn contact_at(feed: Option<&Feed>, id: u64, alpha: f32) -> Option<Spot> {
    if id == 0 {
        return None;
    }
    let feed = feed?;
    let row = feed.entities.binary_search(&id).ok()?;
    let c = &feed.columns;
    if c[ATTR_VIEW][row] > VIEW_SEEN {
        return None;
    }
    let pos = |x: usize, z: usize| Vec2::new(f32::from_bits(c[x][row]), f32::from_bits(c[z][row]));
    Some(Spot {
        at: pos(ATTR_PREV_X, ATTR_PREV_Y).lerp(pos(ATTR_X, ATTR_Y), alpha),
        up: aloft(feed, row, alpha),
    })
}

/// How `id`, an aircraft in the air that is seen, flies, metres a second; 0:
/// it is none.
fn flight_of(feed: Option<&Feed>, id: u64) -> Vec3 {
    let ends = [0.0, 1.0].map(|alpha| contact_at(feed, id, alpha).filter(|s| s.up.is_some()));
    match ends {
        [Some(was), Some(now)] => now.since(was) * crate::TICKS_PER_SECOND as f32,
        _ => Vec3::ZERO,
    }
}

/// Where entity `e` is in `feed` at `alpha` (x, z), if it is there.
fn entity_at(feed: Option<&Feed>, e: u64, alpha: f32) -> Option<Vec2> {
    unit_at(feed, e, alpha).map(|(p, _)| p)
}

/// Where entity `e` is in `feed` at `alpha` (x, z) and how it is turned,
/// as `loadUnit` draws it (its position lerped, its rotation slerped; a
/// zero quaternion is the identity), if it is there.
fn unit_at(feed: Option<&Feed>, e: u64, alpha: f32) -> Option<(Vec2, Quat)> {
    let feed = feed?;
    // The feed's rows ascend by entity (`Feed::build`).
    let row = feed.entities.binary_search(&e).ok()?;
    let c = &feed.columns;
    let f = |attr: usize| f32::from_bits(c[attr][row]);
    let prev = Vec2::new(f(ATTR_PREV_X), f(ATTR_PREV_Y));
    let quat = |a: usize| {
        let q = Quat::from_xyzw(f(a), f(a + 1), f(a + 2), f(a + 3));
        if q.length_squared() > 1e-12 {
            q.normalize()
        } else {
            Quat::IDENTITY
        }
    };
    let rot = quat(ATTR_PREV_ROT_X).slerp(quat(ATTR_ROT_X), alpha.clamp(0.0, 1.0));
    Some((prev.lerp(Vec2::new(f(ATTR_X), f(ATTR_Y)), alpha), rot))
}

/// Where the middle of `e`, an aircraft in the air, is in the world and how it is
/// turned, as drawn ([`unit_at`]).
pub(crate) fn flier_at(feed: &Feed, e: u64, alpha: f32) -> Option<(Vec3, Quat)> {
    let (at, rot) = unit_at(Some(feed), e, alpha)?;
    Some((Vec3::new(at.x, aloft_at(Some(feed), e, alpha)?, at.y), rot))
}

/// The height of the middle of `e`, an aircraft in the air, as drawn; `None`:
/// it is none.
fn aloft_at(feed: Option<&Feed>, e: u64, alpha: f32) -> Option<f32> {
    let feed = feed?;
    aloft(feed, feed.entities.binary_search(&e).ok()?, alpha)
}

/// [`aloft_at`] of the unit of a row already found.
fn aloft(feed: &Feed, row: usize, alpha: f32) -> Option<f32> {
    let [prev, now] = [ATTR_PREV_ALOFT, ATTR_ALOFT].map(|a| f32::from_bits(feed.columns[a][row]));
    (now != 0.0).then_some(prev + (now - prev) * alpha)
}

/// `at` on a unit whose middle is at `height` ([`aloft_at`]): on an aircraft its heights are the world's, not
/// over the ground.
fn flown(at: &Placed, height: Option<f32>) -> Placed {
    match height {
        Some(height) => Placed {
            pos: [at.pos[0], height, at.pos[2]],
            ground: false,
            ..*at
        },
        None => *at,
    }
}

/// Where `at` ([`flown`]) is this frame: x, the height (as [`Placed::pos`]), z,
/// and where its ground is taken. An effect on a unit is placed from the unit
/// as drawn, its height over the unit's ground point; else (and when the
/// unit is not drawn) where it was sent.
fn place(at: &Placed, feed: Option<&Feed>, alpha: f32) -> ([f32; 3], Option<[f32; 2]>) {
    if let Some(local) = at.local
        && let Some((p, rot)) = unit_at(feed, at.from, alpha)
    {
        let w = rot * Vec3::from(local);
        let ground = at.ground.then_some([p.x, p.y]);
        return ([p.x + w.x, at.pos[1] + w.y, p.y + w.z], ground);
    }
    (at.sent, None)
}

/// The flames of layer `l` of an effect on a unit's joint, if that is seen.
fn burning(
    at: &Placed,
    look: crate::effects::Fire,
    l: &Layer,
    age: f32,
    left: f32,
    feed: Option<&Feed>,
    alpha: f32,
) -> Option<Fire> {
    let (bone, offset) = at.joint?;
    contact_at(feed, at.from, alpha)?;
    let row = feed?.entities.binary_search(&at.from).ok()? as u32;
    // (Its height is from the unit's ground point, as `fires_place.comp` has it.)
    let mut near = place(at, feed, alpha).0;
    near[1] -= at.pos[1];
    Some(Fire {
        look,
        row,
        bone,
        offset,
        near,
        scale: l.of(at.scale) * l.scale,
        seed: at.seed ^ l.seed,
        slot: 0,
        age,
        on: (age / CATCHES).clamp(0.0, 1.0) * left,
    })
}

/// Layer `l` of an effect at `at`, `age` seconds after it was due: `n`
/// particles (a burst or an emitter's share), a scar or a blast. A burst
/// whose particles would all be dead is skipped.
#[allow(clippy::too_many_arguments)]
fn fire(cat: &Catalogue, l: &Layer, at: &Placed, n: u32, age: f32, feed: Option<&Feed>, alpha: f32, out: &mut Started) {
    // What an explosion under the water throws up at its surface (a layer with
    // a height of its own): less, the deeper it is.
    let heave = match (at.surface, l.y) {
        (surface::UNDERWATER, Some(_)) => (at.over.unwrap_or(0.0) / HEAVE_DEPTH).exp(),
        // The splash of one over the water, likewise.
        (surface::WATER, Some(_)) if l.on & surface::GROUND == 0 => (-at.over.unwrap_or(0.0) / SPLASH_HEIGHT).exp(),
        _ => 1.0,
    };
    let up = at.local.and_then(|_| aloft_at(feed, at.from, alpha));
    let own = Placed {
        scale: l.of(at.scale) * heave,
        ..flown(at, up)
    };
    let n = (n as f32 * heave).round() as u32;
    let at = &own;
    let seed = at.seed ^ l.seed;
    // An effect on a unit follows it with its offset; a `follow` layer
    // of one that is not takes the unit's centre.
    let flies = up.is_some();
    let (pos, ground_at) = place(at, feed, alpha);
    let (mut x, mut z) = (pos[0], pos[2]);
    if l.follow
        && at.local.is_none()
        && let Some(p) = entity_at(feed, at.from, alpha)
    {
        (x, z) = (p.x, p.y);
    }
    match l.kind {
        // `advance` draws it, every frame of its life.
        LayerKind::Line(_) | LayerKind::Fire(_) | LayerKind::Engine => {}
        // (On a unit it says so only for some: `Rays::stand` finds them.)
        LayerKind::Burns if at.local.is_some() => {}
        LayerKind::Burns => out.burns.push(Vec2::new(x, z)),
        // A hit on a unit (one record a unit a splash hurt) leaves none: the
        // explosion's own record, at its point, scars the ground.
        LayerKind::Scar(_) if at.local.is_some() => {}
        LayerKind::Scar(size) => out.scars.push(([x, z], size * at.scale, seed)),
        LayerKind::Stain(s) => {
            // Not all fall on one spot, nor spread as far.
            let h = (seed ^ x.to_bits() ^ z.to_bits().rotate_left(16)).wrapping_mul(0x9e37_79b9);
            let h = (h ^ h >> 15).wrapping_mul(0x85eb_ca6b);
            let [a, b, c] = [0, 10, 20].map(|k| (h >> k & 0x3ff) as f32 / 1023.0);
            let radius = s.radius * at.scale * l.scale * (0.6 + 0.6 * a);
            let off = Vec2::new(b - 0.5, c - 0.5) * 1.2 * s.radius;
            out.stains
                .push(([x + off.x, z + off.y], crate::effects::Stain { radius, ..s }, h));
        }
        LayerKind::Blast(radius) => {
            // The less the farther from the surface it goes off.
            let radius = radius * at.scale;
            let left = match at.over.unwrap_or(0.0) {
                over if over > 0.0 => 1.0 - over / (2.5 * radius),
                under => (under / (2.0 * radius)).exp(),
            };
            if radius * left > 0.1 {
                out.blasts.push(([x, z], radius * left, seed, age));
            }
        }
        LayerKind::Particles(kind) => {
            let Some(def) = cat.kinds.get(kind as usize) else {
                return;
            };
            if n == 0 || age >= def.max_life() {
                return;
            }
            let (y, ground, ground_at) = match l.y {
                // Above where the shot met it, which may be high on a unit.
                Some(y) if l.arrives || flies => (pos[1] + y, at.ground, ground_at),
                // Above where it went off, not above the ground under that.
                Some(y) if at.surface == surface::AIR => (pos[1] + y, at.ground, ground_at),
                Some(y) => (y, true, None),
                None => (pos[1], at.ground, ground_at),
            };
            let burst = |pos: Vec2, count: u32, k: u32| Burst {
                pos: [pos.x, y, pos.y],
                ground,
                ground_at,
                effect: kind,
                count,
                scale: at.scale * l.scale,
                seed: seed ^ k.wrapping_mul(0x9e37_79b9),
                age,
                toward: at.toward(l),
                vel: at.vel.to_array(),
            };
            let ends = (l.along)
                .then(|| entity_at(feed, at.from, alpha).zip(entity_at(feed, at.to, alpha)))
                .flatten();
            match ends {
                // A beam: up to 8 bursts spread from one end to the other.
                Some((a, b)) => {
                    let parts = n.min(8);
                    for k in 0..parts {
                        let share = n / parts + u32::from(k < n % parts);
                        let t = (k as f32 + 0.5) / parts as f32;
                        out.bursts.push(burst(a.lerp(b, t), share, k));
                    }
                }
                None => out.bursts.push(burst(Vec2::new(x, z), n, 0)),
            }
        }
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    pub fn cat() -> &'static Catalogue {
        static CAT: std::sync::OnceLock<Catalogue> = std::sync::OnceLock::new();
        CAT.get_or_init(|| {
            let path = concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../games/skirmish/content/data/effects.json"
            );
            Catalogue::parse(&std::fs::read(path).unwrap()).unwrap()
        })
    }

    fn record(start: u64, name: &str, flags: u32, depth: f32) -> FxRecord {
        FxRecord {
            start,
            pos: [10.0, 2.0, 20.0],
            scale: 1.0,
            effect: cat().effect(name).unwrap(),
            seed: start as u32,
            flags,
            depth,
            ..FxRecord::default()
        }
    }

    /// An effect on a unit is placed from the unit as drawn: its offset
    /// turned by the unit's slerped rotation from its lerped position, its
    /// ground taken at the unit's ground point; where it was sent when the
    /// unit is not in the feed.
    #[test]
    fn an_effect_on_a_unit_moves_and_turns_with_it() {
        let mut feed = Feed::default();
        // Unit 7 from (0, 0) to (10, 20), turned from none to a quarter
        // turn about up (+x forward to -z).
        let half = std::f32::consts::FRAC_1_SQRT_2;
        let mut words = [0u32; crate::feed::ATTRIBUTE_COUNT];
        words[ATTR_X] = 10f32.to_bits();
        words[ATTR_Y] = 20f32.to_bits();
        for (k, v) in [0.0, half, 0.0, half].into_iter().enumerate() {
            words[ATTR_ROT_X + k] = f32::to_bits(v);
        }
        words[ATTR_PREV_ROT_X + 3] = 1f32.to_bits();
        for (c, w) in feed.columns.iter_mut().zip(words) {
            c.push(w);
        }
        feed.entities.push(7);
        feed.shown.push(crate::feed::Shown::Own);
        feed.dying.push(false);
        let mut r = record(1, "muzzle_flash", FX_ATTACHED, 0.0);
        (r.from, r.local) = (7, [2.0, 1.0, 0.0]);
        let at = Placed::of(&r, None);
        // At the end of the step: 2 m forward is 2 m along -z.
        let (pos, ground) = place(&at, Some(&feed), 1.0);
        let want = [10.0, 1.0, 18.0];
        assert!(pos.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-5), "{pos:?}");
        assert_eq!(ground, Some([10.0, 20.0]));
        // Half way: half the turn, half the way.
        let (pos, _) = place(&at, Some(&feed), 0.5);
        let a = std::f32::consts::FRAC_PI_4;
        let want = [5.0 + 2.0 * a.cos(), 1.0, 10.0 - 2.0 * a.sin()];
        assert!(pos.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-5), "{pos:?}");
        // Not drawn: where it was sent, over the ground under it.
        r.from = 8;
        assert_eq!(place(&Placed::of(&r, None), Some(&feed), 1.0), (r.pos, None));
        // A burst layer takes the placement.
        let mut out = Started::default();
        let mut fx = Fx::with(cat());
        r.from = 7;
        fx.start(r.effect, Placed::of(&r, None), 0.0);
        fx.advance(0.0, Some(&feed), 1.0, &mut out);
        let b = out.bursts.first().expect("a burst");
        assert!(
            (b.pos[0] - 10.0).abs() < 1e-5 && (b.pos[2] - 18.0).abs() < 1e-5,
            "{b:?}"
        );
        assert_eq!(b.ground_at, Some([10.0, 20.0]));
    }

    /// What particles fly toward: the way the record has, where it has one.
    #[test]
    fn particles_fly_the_way_their_effect_has() {
        let layer = |aim| Layer {
            aim,
            cone: Some([0.0, 20.0]),
            ..cat().effects[cat().effect("impact").unwrap() as usize].layers[0]
        };
        let way = |r: &FxRecord, aim| Placed::of(r, None).toward(&layer(aim)).way;
        let mut r = record(1, "impact", 0, 0.0);
        for aim in [Aim::Up, Aim::Forward, Aim::Back] {
            assert_eq!(way(&r, aim), [0.0, 1.0, 0.0], "none is known");
        }
        // Down at the ground: off it, and back.
        r.dir = [3.0, -4.0, 0.0];
        assert_eq!(way(&r, Aim::Up), [0.0, 1.0, 0.0]);
        assert_eq!(way(&r, Aim::Forward), [0.6, 0.8, 0.0]);
        assert_eq!(way(&r, Aim::Back), [-0.6, 0.8, 0.0]);
        assert_eq!(Placed::of(&r, None).toward(&layer(Aim::Up)).cone, Some([0.0, 20.0]));
        // On a unit it goes on, as a gun's flash does that points down.
        r.flags = FX_ATTACHED;
        assert_eq!(way(&r, Aim::Forward), [0.6, -0.8, 0.0]);
        // With a joint it says where that is.
        r.flags = FX_ATTACHED | FX_JOINT;
        assert_eq!(way(&r, Aim::Forward), [0.0, 1.0, 0.0]);
        // A shot's line goes to its end.
        (r.flags, r.pos, r.local) = (FX_LINE, [0.0, 2.0, 0.0], [0.0, 2.0, 9.0]);
        assert_eq!(way(&r, Aim::Forward), [0.0, 0.0, 1.0]);
    }

    fn kinds(out: &Started) -> Vec<u32> {
        out.bursts.iter().map(|b| b.effect).collect()
    }

    /// The kind of the layer called `layer` of the game's `piece`.
    fn kind_of(piece: &str, layer: &str) -> u32 {
        let c = cat();
        let e = &c.effects[c.effect(&format!("piece:{piece}")).unwrap() as usize];
        let row = e.rows.iter().position(|r| r.name.as_deref() == Some(layer)).unwrap();
        match e.layers[row].kind {
            LayerKind::Particles(k) => k,
            other => panic!("{other:?}"),
        }
    }

    /// A rocket shot down goes off where it was, over land or water, and
    /// leaves the ground alone; one that comes down is on the ground.
    #[test]
    fn what_goes_off_in_the_air_stays_there() {
        let fire = |flags: u32| {
            let mut r = record(10, "amphibian_hit", flags, 0.0);
            r.pos[1] = 15.0;
            let (mut fx, mut out) = (Fx::with(cat()), Started::default());
            fx.from_records(&[r], 11, 0.0, 0, 5.0, Some(-1.0));
            for k in 0..20 {
                fx.advance(5.0 + 0.05 * k as f32, None, 0.0, &mut out);
            }
            let heard = fx.heard[0].world(Some(-1.0), 4.0)[1];
            (out, heard)
        };
        let dust = kind_of("cannon_blast", "dust ring");
        for (flags, heard) in [(FX_AIR, 19.0), (FX_AIR | FX_WATER, 14.0)] {
            let (out, at) = fire(flags);
            assert!(out.bursts.len() >= 5);
            assert!(out.bursts.iter().all(|b| b.ground && (15.0..18.0).contains(&b.pos[1])));
            assert!(kinds(&out).contains(&kind_of("cannon_blast", "dark smoke")));
            assert!(!kinds(&out).contains(&dust));
            assert!(out.scars.is_empty() && out.blasts.is_empty());
            assert_eq!(at, heard);
        }
        let (out, _) = fire(0);
        assert!(out.bursts.iter().all(|b| b.pos[1] < 3.0) && kinds(&out).contains(&dust));
        assert_eq!(out.scars.len(), 1);
    }

    #[test]
    fn each_record_started_is_heard_at_its_age_and_world_place() {
        let c = cat();
        let mut fx = Fx::with(c);
        // Drawn 15 ticks (0.5 s) after it began; on land, on the water and
        // under it (3 m down, its height 1 over a diver's ground point).
        let records = [
            record(100, "explosion", 0, 0.0),
            record(100, "explosion", FX_WATER, 0.0),
            record(100, "muzzle_flash", 0, 3.0),
        ];
        fx.from_records(&records, 116, 0.0, 0, 9.0, Some(-1.0));
        assert_eq!(fx.heard.len(), 3);
        assert!(fx.heard.iter().all(|h| (h.age - 0.5).abs() < 1e-4));
        assert_eq!(fx.heard[0].effect, c.effect("explosion").unwrap());
        assert_eq!(fx.heard[2].effect, c.effect("muzzle_flash").unwrap());
        // The ground's height taken as 5: 2 over it; 2 over the water at
        // −1; under the water at −1 − 3 + 2.
        assert_eq!(fx.heard[0].world(Some(-1.0), 5.0), [10.0, 7.0, 20.0]);
        assert_eq!(fx.heard[1].world(Some(-1.0), 5.0), [10.0, 1.0, 20.0]);
        assert_eq!(fx.heard[2].world(Some(-1.0), 5.0), [10.0, -2.0, 20.0]);
    }

    #[test]
    fn a_record_starts_as_far_in_as_the_frame_is_past_it() {
        let c = cat();
        let mut fx = Fx::with(c);
        let mut out = Started::default();
        // Tick 10's impact, drawn at tick 11 (alpha 0): just begun.
        fx.from_records(&[record(10, "impact", 0, 0.0)], 11, 0.0, 0, 5.0, None);
        fx.advance(5.0, None, 0.0, &mut out);
        let (fire, sparks) = (kind_of("shell_hit", "fire"), kind_of("shell_hit", "sparks"));
        assert_eq!(kinds(&out), [fire, sparks]);
        assert_eq!(out.bursts[0].age, 0.0);
        assert_eq!((out.bursts[0].count, out.bursts[0].scale), (6, 1.0 / 6.0));
        // Done: a later frame fires nothing again.
        out.clear();
        fx.advance(5.1, None, 0.0, &mut out);
        assert!(out.bursts.is_empty());
        // An explosion seen 15 ticks (0.5 s) late: its bursts are half a
        // second old, the flash (0.2 s at most) already gone.
        fx.from_records(&[record(100, "explosion", 0, 0.0)], 116, 0.0, 0, 9.0, None);
        fx.advance(9.0, None, 0.0, &mut out);
        assert!(!kinds(&out).contains(&kind_of("blast", "flash")));
        assert!(out.bursts.iter().all(|b| (b.age - 0.5).abs() < 1e-4));
        assert_eq!(out.scars.len(), 1, "on land, its scar");
    }

    #[test]
    fn a_shots_line_fades_where_it_was_fired() {
        let mut fx = Fx::with(cat());
        let mut out = Started::default();
        let mut r = record(10, "laser_flash", FX_LINE, 0.0);
        r.local = [90.0, 4.0, 20.0];
        fx.from_records(&[r], 11, 0.0, 0, 5.0, None);
        fx.advance(5.0, None, 0.0, &mut out);
        assert_eq!(out.lines.len(), 1);
        let first = out.lines[0];
        assert_eq!(
            (&first.from[..3], &first.to[..3]),
            (&r.pos[..], &r.local[..]),
            "all of it at once"
        );
        assert_eq!((first.to[3], first.life[0]), (0.5, 1.0));
        assert!(first.flight[1] > 0.0, "it flashes");
        assert!(out.bursts.is_empty());
        // At its end a glow with no core; then nothing.
        out.clear();
        fx.advance(5.2, None, 0.0, &mut out);
        assert_eq!(out.lines[0].life[0], 1.0);
        assert!(out.shots.is_empty());
        out.clear();
        fx.advance(5.32, None, 0.0, &mut out);
        assert!(
            out.lines[0].life[0] == 0.0 && out.lines[0].life[2] > 0.0,
            "{:?}",
            out.lines
        );
        out.clear();
        fx.advance(5.38, None, 0.0, &mut out);
        assert!(out.lines.is_empty() && fx.running.is_empty());
    }

    #[test]
    fn a_shots_layers_are_at_the_gun_and_where_it_lands() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../games/skirmish/content/data/effects.json"
        );
        let mut file: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        for e in file["effects"].as_array_mut().unwrap() {
            if ["laser_flash", "laser_bolts"].contains(&e["name"].as_str().unwrap()) {
                let layer = |arrives: bool| serde_json::json!({"picture": "glow", "count": 1, "life": [1, 1], "arrives": arrives});
                e["layers"].as_array_mut().unwrap().extend([layer(false), layer(true)]);
            }
        }
        let cat: &'static Catalogue = Box::leak(Box::new(Catalogue::read(&file).unwrap()));
        // Heights of the world, not over the ground; a flash is there at once.
        for (name, lands) in [("laser_flash", 0.0), ("laser_bolts", 70.0 / 350.0)] {
            let mut fx = Fx::with(cat);
            let mut out = Started::default();
            let mut r = record(10, name, FX_LINE, 0.0);
            r.local = [80.0, 2.0, 20.0];
            fx.from_records(&[r], 11, 0.0, 0, 5.0, None);
            fx.advance(5.0, None, 0.0, &mut out);
            assert_eq!((out.bursts[0].pos, out.bursts[0].ground), (r.pos, false), "{name}");
            assert_eq!(out.bursts.len(), if lands == 0.0 { 2 } else { 1 }, "{name}");
            fx.advance(5.0 + lands + 0.01, None, 0.0, &mut out);
            assert_eq!((out.bursts[1].pos, out.bursts[1].ground), (r.local, false), "{name}");
            assert_eq!(out.bursts.len(), 2, "{name}");
        }
    }

    #[test]
    fn a_layers_height_is_above_what_the_shot_met_and_no_two_lots_are_the_same() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../games/skirmish/content/data/effects.json"
        );
        let mut file: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        let effects = file["effects"].as_array_mut().unwrap();
        let shot = effects.iter_mut().find(|e| e["name"] == "laser_flash").unwrap();
        let line = shot["layers"][0].clone();
        shot["layers"] = serde_json::json!([line, {"picture": "spark", "count": 1, "life": [1, 1],
            "arrives": true, "y": 0.5, "rate": 40, "duration": 0.3}]);
        let cat: &'static Catalogue = Box::leak(Box::new(Catalogue::read(&file).unwrap()));
        let (mut fx, mut out) = (Fx::with(cat), Started::default());
        // 30 m up: a unit on a hill, or its head.
        let mut r = record(10, "laser_flash", FX_LINE, 0.0);
        r.local = [80.0, 30.0, 20.0];
        fx.from_records(&[r], 11, 0.0, 0, 5.0, None);
        for k in 0..30 {
            fx.advance(5.0 + k as f32 * 0.01, None, 0.0, &mut out);
        }
        assert!(out.bursts.len() > 8, "{}", out.bursts.len());
        assert!(out.bursts.iter().all(|b| b.pos == [80.0, 30.5, 20.0] && !b.ground));
        let mut seeds: Vec<_> = out.bursts.iter().map(|b| b.seed).collect();
        seeds.sort_unstable();
        seeds.dedup();
        assert_eq!(seeds.len(), out.bursts.len(), "some are the same");
    }

    #[test]
    fn a_flash_follows_visible_units_without_repeating_its_sprays() {
        let mut feed = Feed::default();
        feed.entities.extend([6, 7]);
        feed.dying.extend([false; 2]);
        for column in &mut feed.columns {
            column.extend([0; 2]);
        }
        feed.columns[ATTR_X].copy_from_slice(&[4f32.to_bits(), 8f32.to_bits()]);
        let mut fx = Fx::with(cat());
        let mut out = Started::default();
        let mut r = record(10, "laser_flash", FX_LINE, 0.0);
        (r.from, r.to, r.local) = (6, 7, [90.0, 4.0, 20.0]);
        fx.from_records(&[r], 11, 0.0, 0, 5.0, None);
        fx.advance(5.0, Some(&feed), 0.0, &mut out);
        assert_eq!(out.shots.len(), 2);
        let on = Spot {
            at: Vec2::ZERO,
            up: None,
        };
        assert_eq!(out.shots[0].anchor, Some((6, on)));
        assert_eq!(out.shots[1].anchor, Some((7, on)));
        out.clear();
        fx.advance(5.1, Some(&feed), 0.5, &mut out);
        assert_eq!((out.lines[0].from[0], out.lines[0].to[0]), (12.0, 94.0));
        assert!(out.shots.is_empty());
        feed.columns[ATTR_VIEW][1] = VIEW_SEEN + 1;
        out.clear();
        fx.advance(5.2, Some(&feed), 1.0, &mut out);
        assert_eq!((out.lines[0].from[0], out.lines[0].to[0]), (14.0, 94.0));
    }

    #[test]
    fn each_bolt_leaves_from_where_its_unit_is_then() {
        let mut feed = Feed::default();
        feed.entities.push(6);
        feed.dying.push(false);
        for column in &mut feed.columns {
            column.push(0);
        }
        feed.columns[ATTR_X][0] = 4f32.to_bits();
        let mut fx = Fx::with(cat());
        let mut out = Started::default();
        let mut r = record(10, "laser_bolts", FX_LINE, 0.0);
        (r.from, r.local) = (6, [110.0, 2.0, 20.0]);
        fx.from_records(&[r], 11, 0.0, 0, 5.0, None);
        // The unit goes 2 m, then 2 m more; the second bolt leaves between.
        for (now, alpha) in [(5.0, 0.0), (5.07, 0.5), (5.1, 1.0)] {
            fx.advance(now, Some(&feed), alpha, &mut out);
        }
        let at: Vec<f32> = out.shots.iter().map(|s| s.site.at.x).collect();
        assert_eq!(at, [r.pos[0], r.pos[0] + 2.0]);
        // They do not move with it once they have left.
        let first = out.lines.last().unwrap();
        assert_eq!(first.from[0], r.pos[0] + 2.0);
    }

    #[test]
    fn bolts_fly_to_their_target_and_spark_there() {
        let mut feed = Feed::default();
        let mut words = [0u32; crate::feed::ATTRIBUTE_COUNT];
        (words[ATTR_X], words[ATTR_PREV_X]) = (115f32.to_bits(), 110f32.to_bits());
        for (c, w) in feed.columns.iter_mut().zip(words) {
            c.push(w);
        }
        feed.entities.push(7);
        feed.shown.push(crate::feed::Shown::Own);
        feed.dying.push(false);
        let hits = |out: &Started| -> Vec<Site> { out.shots.iter().map(|s| s.site).filter(|s| s.met != 0).collect() };
        let mut fx = Fx::with(cat());
        let mut out = Started::default();
        // 100 m along x, at a unit that moves 5 m on.
        let mut r = record(10, "laser_bolts", FX_LINE, 0.0);
        (r.to, r.local) = (7, [110.0, 2.0, 20.0]);
        fx.from_records(&[r], 11, 0.0, 0, 5.0, None);
        fx.advance(5.0, Some(&feed), 0.0, &mut out);
        // It flashes at the gun, the way it goes.
        assert_eq!((out.shots.len(), out.shots[0].site.met), (1, 0));
        assert_eq!(
            (out.shots[0].site.at, out.shots[0].site.axis),
            (Vec3::from(r.pos), Vec3::X)
        );
        out.clear();
        fx.advance(5.15, Some(&feed), 1.0, &mut out);
        assert_eq!(out.lines.len(), 3, "a burst of them");
        let first = out.lines[0];
        assert!(first.from[0] > 10.0 && first.to[0] < 100.0, "on its way: {first:?}");
        assert!(first.from[0] > out.lines[1].to[0], "apart");
        // All of the first is on its way; its plasma is as old as its flight.
        assert!(
            (first.flight[0] - 0.15).abs() < 1e-3 && first.flight[2].abs() < 1e-3,
            "{first:?}"
        );
        assert_eq!(first.flight[1], 12.0);
        assert_eq!(first.look[0], 1);
        assert_ne!(first.look[1], out.lines[1].look[1], "not alike");
        assert!(hits(&out).is_empty(), "not there yet");
        assert_eq!(out.shots.len(), 2, "a flash a bolt");
        out.clear();
        fx.advance(5.4, Some(&feed), 1.0, &mut out);
        let hit = hits(&out)[0];
        assert_eq!(
            (hit.at, hit.met),
            (Vec3::new(115.0, 2.0, 20.0), crate::effects::met::UNIT)
        );
        assert!(hit.axis.x < 0.0, "back at the gun");
        fx.advance(5.5, Some(&feed), 1.0, &mut out);
        fx.advance(6.0, Some(&feed), 1.0, &mut out);
        assert_eq!(hits(&out).len(), 3, "each of them once");
        assert!(fx.running.is_empty());
        // Its target dies well before they get there: they fly on and fade
        // out, 60 m farther or so, with no sparks.
        r.dir = [60.0, 0.0, 0.0];
        let flies_on = |fx: &mut Fx, feed: &Feed, t: f32| {
            let mut out = Started::default();
            fx.advance(t, Some(feed), 1.0, &mut out);
            assert!(hits(&out).is_empty());
            out.lines
        };
        fx.from_records(&[r], 11, 0.0, 0, 7.0, None);
        assert!(flies_on(&mut fx, &feed, 7.0).iter().all(|b| b.from[3] == 1.0));
        feed.dying[0] = true;
        flies_on(&mut fx, &feed, 7.03);
        let past = flies_on(&mut fx, &feed, 7.35);
        assert!(
            past[0].to[0] > 115.0 && (0.01..0.95).contains(&past[0].from[3]),
            "{past:?}"
        );
        assert!(flies_on(&mut fx, &feed, 7.9).is_empty() && fx.running.is_empty());
        // Dead just as they get there: they hit it.
        feed.dying[0] = false;
        fx.from_records(&[r], 11, 0.0, 0, 8.0, None);
        fx.advance(8.2, Some(&feed), 1.0, &mut out);
        feed.dying[0] = true;
        out.clear();
        fx.advance(8.25, Some(&feed), 1.0, &mut out);
        fx.advance(8.4, Some(&feed), 1.0, &mut out);
        assert!(!hits(&out).is_empty());
        fx.advance(9.0, Some(&feed), 1.0, &mut out);
        // It drives out of sight, still on the radar: they hit where it was
        // last seen. Gone from there too, they fly on.
        feed.dying[0] = false;
        for (gone, t) in [(false, 20.0), (true, 30.0)] {
            fx.from_records(&[r], 11, 0.0, 0, t, None);
            fx.advance(t, Some(&feed), 1.0, &mut out);
            feed.columns[ATTR_VIEW][0] = VIEW_SEEN + 1;
            feed.columns[ATTR_X][0] = 300f32.to_bits();
            out.clear();
            fx.advance(t + 0.03, Some(&feed), 1.0, &mut out);
            if gone {
                feed.entities[0] = 8;
                fx.advance(t + 0.04, Some(&feed), 1.0, &mut out);
            }
            fx.advance(t + 0.4, Some(&feed), 1.0, &mut out);
            assert_eq!(hits(&out).is_empty(), gone);
            assert!(hits(&out).iter().all(|s| s.at.x == 110.0), "{:?}", hits(&out));
            fx.advance(t + 1.0, Some(&feed), 1.0, &mut out);
            feed.columns[ATTR_VIEW][0] = VIEW_SEEN;
            feed.columns[ATTR_X][0] = 115f32.to_bits();
            feed.entities[0] = 7;
        }
        // One that met nothing flies on too.
        r.flags |= FX_MISSED;
        feed.dying[0] = false;
        fx.from_records(&[r], 11, 0.0, 0, 10.0, None);
        assert!(flies_on(&mut fx, &feed, 10.35)[0].to[0] > 115.0);
    }

    /// A bolt at an aircraft gets to it: its end keeps to the height the
    /// aircraft is at by then, what it sets off there goes on with it, and one
    /// killed that still falls stops the bolts that killed it.
    #[test]
    fn a_bolt_meets_an_aircraft_where_it_has_flown() {
        // Unit 7 goes 3 m along x and 2 m up a tick, from 50 m up.
        let mut feed = Feed::default();
        let mut words = [0u32; crate::feed::ATTRIBUTE_COUNT];
        for (attr, v) in [
            (ATTR_PREV_X, 110.0),
            (ATTR_X, 113.0),
            (ATTR_PREV_Y, 20.0),
            (ATTR_Y, 20.0),
            (ATTR_PREV_ALOFT, 50.0),
            (ATTR_ALOFT, 52.0f32),
        ] {
            words[attr] = v.to_bits();
        }
        for (c, w) in feed.columns.iter_mut().zip(words) {
            c.push(w);
        }
        feed.entities.push(7);
        feed.shown.push(crate::feed::Shown::Own);
        feed.dying.push(false);
        // Hit 1 m under its middle.
        let mut r = record(10, "heavy_bolts", FX_LINE, 0.0);
        (r.pos, r.to, r.local) = ([10.0, 40.0, 20.0], 7, [110.0, 49.0, 20.0]);
        for falls in [false, true] {
            let mut fx = Fx::with(cat());
            let mut out = Started::default();
            feed.dying[0] = false;
            fx.from_records(&[r], 11, 0.0, 0, 5.0, None);
            fx.advance(5.0, Some(&feed), 0.0, &mut out);
            assert!(!out.bursts.is_empty() && out.bursts.iter().all(|b| b.pos[1] == 40.0 && b.vel == [0.0; 3]));
            // Shot down at once, long before they get there.
            feed.dying[0] = falls;
            fx.advance(5.01, Some(&feed), 0.0, &mut out);
            out.clear();
            fx.advance(5.3, Some(&feed), 1.0, &mut out);
            assert_eq!(out.lines[0].to[..3], [113.0, 51.0, 20.0], "falls: {falls}");
            let hit = &out.bursts;
            assert!(hit.len() >= 3, "falls: {falls}, {hit:?}");
            for b in hit {
                assert!(
                    (b.pos[1] - 51.35).abs() < 0.1 && b.pos[0] == 113.0 && !b.ground,
                    "{b:?}"
                );
                assert_eq!(b.vel, [90.0, 60.0, 0.0], "{b:?}");
            }
        }
        // One that is not in the air is a unit like the others: they fly on.
        let mut fx = Fx::with(cat());
        let mut out = Started::default();
        r.dir = [60.0, 0.0, 0.0];
        fx.from_records(&[r], 11, 0.0, 0, 5.0, None);
        feed.columns[ATTR_ALOFT][0] = 0;
        fx.advance(5.0, Some(&feed), 0.0, &mut out);
        out.clear();
        fx.advance(5.4, Some(&feed), 0.0, &mut out);
        assert!(out.bursts.is_empty() && out.lines[0].to[0] > 113.0);
    }

    /// The second and third bolts of a burst, and the gun's flash for each,
    /// leave from where an aircraft has got to by then, and the flash goes on
    /// with it.
    #[test]
    fn a_burst_leaves_an_aircraft_where_it_has_flown() {
        let mut feed = Feed::default();
        let mut words = [0u32; crate::feed::ATTRIBUTE_COUNT];
        for (attr, v) in [(ATTR_X, 3.0), (ATTR_PREV_ALOFT, 50.0), (ATTR_ALOFT, 52.0f32)] {
            words[attr] = v.to_bits();
        }
        for (c, w) in feed.columns.iter_mut().zip(words) {
            c.push(w);
        }
        feed.entities.push(7);
        feed.shown.push(crate::feed::Shown::Own);
        feed.dying.push(false);
        let mut r = record(10, "heavy_bolts", FX_LINE | FX_MISSED, 0.0);
        (r.pos, r.from, r.local) = ([2.0, 50.0, 0.0], 7, [202.0, 50.0, 0.0]);
        let mut fx = Fx::with(cat());
        let mut out = Started::default();
        fx.from_records(&[r], 11, 0.0, 0, 5.0, None);
        fx.advance(5.0, Some(&feed), 0.0, &mut out);
        out.clear();
        fx.advance(5.07, Some(&feed), 1.0, &mut out);
        assert!(!out.bursts.is_empty());
        for b in &out.bursts {
            assert_eq!((b.pos, b.vel), ([5.0, 52.0, 0.0], [90.0, 60.0, 0.0]));
        }
    }

    #[test]
    fn a_new_observer_restarts_what_it_sees_without_a_second_scar() {
        let c = cat();
        let mut fx = Fx::with(c);
        let mut out = Started::default();
        let boom = FxRecord {
            id: 0x1_0000_0007,
            ..record(10, "explosion", 0, 0.0)
        };
        assert!(!fx.from_records(&[boom], 11, 0.0, 0, 1.0, None), "the first observer");
        fx.advance(1.0, None, 0.0, &mut out);
        assert_eq!(out.scars.len(), 1);
        // Observer 1 sees it 6 ticks later: its bursts again, no scar.
        out.clear();
        assert!(fx.from_records(&[boom], 17, 0.0, 1, 1.2, None), "a switch");
        fx.advance(1.2, None, 0.0, &mut out);
        assert!(!out.bursts.is_empty() && out.scars.is_empty());
        assert!(out.bursts.iter().all(|b| (b.age - 0.2).abs() < 1e-4));
        // The same observer again is no switch.
        assert!(!fx.from_records(&[], 18, 0.0, 1, 1.3, None));
    }

    // The stream systems' radar records (`ae_skirmish_components`, built
    // for the sim and here; tested here, where its host tests run).
    use ae_skirmish_components::FxHeld;

    fn lasting(id: u64) -> FxRecord {
        FxRecord {
            id,
            start: 10,
            expires: 55,
            pos: [id as f32, 1.0, 2.0],
            scale: 1.5,
            dir: [1.0, 0.0, 0.0],
            depth: 0.5,
            from: 3,
            to: 4,
            effect: 2,
            seed: 9,
            flags: FX_ATTACHED | FX_WATER,
            local: [2.0, 1.0, 0.5],
            ..FxRecord::default()
        }
    }

    #[test]
    fn a_radar_record_zeroes_the_units_frame_and_keeps_where_and_what() {
        let r = FxRecord { ack: 11, ..lasting(7) };
        let b = r.radar();
        assert_eq!((b.dir, b.from, b.to, b.local), ([0.0; 3], 0, 0, [0.0; 3]));
        assert_eq!(b.flags, FX_WATER | FX_RADAR, "attached cleared, radar set");
        assert_eq!(
            (
                b.id, b.start, b.expires, b.ack, b.pos, b.scale, b.depth, b.effect, b.seed
            ),
            (
                r.id, r.start, r.expires, r.ack, r.pos, r.scale, r.depth, r.effect, r.seed
            )
        );
    }

    #[test]
    fn a_lasting_effect_joins_on_radar_up_to_the_cap_and_is_upgraded_in_sight() {
        // Held: 1 in full (acknowledged), 2 on radar (acknowledged).
        let mut records = vec![
            FxRecord { ack: 20, ..lasting(1) },
            FxRecord {
                ack: 20,
                ..lasting(2).radar()
            },
        ];
        let mut held = FxHeld::of(&records);
        // Held already: no change, in sight or not.
        assert!(!held.add(&mut records, lasting(1), true, 2));
        assert!(!held.add(&mut records, lasting(1), false, 2));
        // On radar, new: joins as a radar record (2 held now, the cap).
        assert!(held.add(&mut records, lasting(3), false, 2));
        assert_eq!(records[2], lasting(3).radar());
        // On radar past the cap: left out.
        assert!(!held.add(&mut records, lasting(4), false, 2));
        assert_eq!(records.len(), 3);
        // In sight, new: joins in full past the cap.
        assert!(held.add(&mut records, lasting(5), true, 2));
        assert_eq!(records[3], lasting(5));
        // A radar one still on radar stays as it is.
        assert!(!held.add(&mut records, lasting(2), false, 2));
        assert_eq!(records[1].ack, 20);
        // In sight now: replaced in place, unacknowledged, at the cap.
        assert!(held.add(&mut records, lasting(2), true, 2));
        assert_eq!(records[1], lasting(2));
        assert_eq!(records.len(), 4);
        // That freed a place under the cap.
        assert!(held.add(&mut records, lasting(6), false, 2));
        assert_eq!(records[4], lasting(6).radar());
        // Held again from the buffer: the counts carry.
        let mut held = FxHeld::of(&records);
        assert!(!held.add(&mut records, lasting(7), false, 2));
        assert!(held.add(&mut records, lasting(3), true, 2));
        assert!(held.add(&mut records, lasting(7), false, 2));
    }

    /// A radar record is heard and starts nothing: no burst (so no light:
    /// the lights are the particles'), no scar, no blast. Its lasting
    /// effect's full record, when it comes into sight, is drawn part way
    /// with its scar and is not heard again; a new observer hears it again.
    #[test]
    fn a_radar_record_is_heard_and_drawn_only_when_it_comes_into_sight() {
        let c = cat();
        let mut fx = Fx::with(c);
        let mut out = Started::default();
        let boom = FxRecord {
            id: 0x1_0000_0007,
            ..record(10, "explosion", 0, 0.0)
        };
        let shot = record(10, "muzzle_flash", 0, 0.0).radar();
        fx.from_records(&[boom.radar(), shot], 11, 0.0, 0, 1.0, None);
        let heard: Vec<u32> = fx.heard.drain(..).map(|h| h.effect).collect();
        assert_eq!(heard, [boom.effect, shot.effect]);
        for t in [1.0, 1.1, 3.0] {
            fx.advance(t, None, 0.0, &mut out);
        }
        assert_eq!(out, Started::default(), "nothing drawn");
        assert!(fx.running.is_empty());
        // The same radar record again (it is never re-sent; if it were) is
        // not heard twice.
        fx.from_records(&[boom.radar()], 12, 0.0, 0, 1.0, None);
        assert!(fx.heard.is_empty());
        // In sight 6 ticks later: drawn 0.2 s in, its scar laid, no sound.
        fx.from_records(&[boom], 17, 0.0, 0, 1.2, None);
        assert!(fx.heard.is_empty(), "no second sound");
        fx.advance(1.2, None, 0.0, &mut out);
        assert!(!out.bursts.is_empty());
        assert!(out.bursts.iter().all(|b| (b.age - 0.2).abs() < 1e-4));
        assert_eq!(out.scars.len(), 1, "the scar is laid");
        // A full record that was never on radar is heard.
        let other = FxRecord {
            id: 0x1_0000_0008,
            ..boom
        };
        fx.from_records(&[other], 18, 0.0, 0, 1.3, None);
        assert_eq!(fx.heard.drain(..).count(), 1);
        // A new observer: heard again (the switch stopped the world's
        // voices), its scar not laid twice.
        out.clear();
        fx.from_records(&[boom.radar()], 19, 0.0, 1, 1.4, None);
        assert_eq!(fx.heard.drain(..).count(), 1);
        fx.from_records(&[boom], 20, 0.0, 1, 1.5, None);
        assert!(fx.heard.is_empty());
        fx.advance(1.5, None, 0.0, &mut out);
        assert!(!out.bursts.is_empty() && out.scars.is_empty());
    }

    /// Through `take`'s record handling (`acknowledge`, `forget`, then
    /// `from_records`) over the channel's buffer: a lasting radar record is
    /// acknowledged and heard; held, it is not taken again; replaced in
    /// place by its full record (`ack` 0, the same slot) it is taken again,
    /// drawn and not heard; expired, it leaves `marked` and `sounded`.
    #[test]
    fn a_radar_record_upgraded_in_place_is_taken_drawn_and_not_heard() {
        let mut fx = Fx::with(cat());
        let mut out = Started::default();
        let boom = FxRecord {
            id: 0x1_0000_0007,
            expires: 70,
            ..record(10, "explosion", 0, 0.0)
        };
        let shot = record(10, "muzzle_flash", 0, 0.0);
        let take = |fx: &mut Fx, buffer: &mut Vec<FxRecord>, tick: u64| {
            let new = Fx::acknowledge(buffer, tick);
            fx.forget(buffer);
            fx.from_records(&new, tick, 0.0, 0, tick as f32 / 30.0, None);
            new.len()
        };
        // Not before the frame shows its tick.
        let mut buffer = vec![boom.radar(), shot];
        assert_eq!(take(&mut fx, &mut buffer, 10), 0);
        assert!(buffer.iter().all(|r| r.ack == 0));
        // Acknowledged and heard, nothing drawn.
        assert_eq!(take(&mut fx, &mut buffer, 11), 2);
        assert!(buffer.iter().all(|r| r.ack == 11));
        assert_eq!(fx.heard.drain(..).count(), 2);
        assert!(
            fx.running.iter().all(|r| r.effect == shot.effect),
            "the boom is not drawn"
        );
        assert!(fx.sounded.contains(&boom.id) && fx.marked.is_empty());
        // Held (the stream dropped the shot): not taken again, still
        // sounded.
        buffer.retain(|r| r.id != 0);
        assert_eq!(take(&mut fx, &mut buffer, 12), 0);
        assert!(fx.sounded.contains(&boom.id));
        // Upgraded in place: taken, drawn 0.2 s in with its scar, silent.
        buffer[0] = boom;
        assert_eq!(take(&mut fx, &mut buffer, 17), 1);
        assert_eq!(buffer[0].ack, 17);
        assert!(fx.heard.is_empty(), "no second sound");
        fx.advance(17.0 / 30.0, None, 0.0, &mut out);
        assert!(!out.bursts.is_empty());
        assert_eq!(out.scars.len(), 1, "the scar is laid");
        assert!(fx.sounded.contains(&boom.id) && fx.marked.contains(&boom.id));
        // Held in full: not taken again.
        assert_eq!(take(&mut fx, &mut buffer, 18), 0);
        // Expired (the stream dropped it): it leaves both sets.
        buffer.clear();
        assert_eq!(take(&mut fx, &mut buffer, 71), 0);
        assert!(fx.sounded.is_empty() && fx.marked.is_empty());
    }

    /// An effect a script holds makes particles until its record leaves the
    /// channel, however long, and one that is not held runs on without its.
    #[test]
    fn a_held_effect_stops_with_its_record() {
        let mut fx = Fx::with(cat());
        let smoke = FxRecord {
            id: 9,
            expires: u64::MAX,
            ..record(10, "damage_smoke", FX_HELD, 0.0)
        };
        let boom = FxRecord {
            id: 7,
            expires: 70,
            ..record(10, "explosion", 0, 0.0)
        };
        fx.from_records(&[smoke, boom], 11, 0.0, 0, 11.0 / 30.0, None);
        let made = |fx: &mut Fx, from: u64, to: u64| {
            let mut out = Started::default();
            for tick in from..to {
                fx.advance(tick as f32 / 30.0, None, 0.0, &mut out);
            }
            let kind = kind_of("thin_smoke", "smoke");
            out.bursts
                .iter()
                .filter(|b| b.effect == kind)
                .map(|b| b.count)
                .sum::<u32>()
        };
        // Twenty-four a second, for as long as it is held.
        assert!((237..=243).contains(&made(&mut fx, 11, 311)));
        // (After a pause it makes up for half a second of it.)
        assert!((248..=256).contains(&made(&mut fx, 3011, 3311)));
        fx.forget(&[smoke]);
        assert!(fx.running.iter().any(|r| r.held == 9));
        fx.start(boom.effect, Placed::of(&boom, None), 3311.0 / 30.0);
        fx.forget(&[]);
        assert!(fx.running.iter().all(|r| r.held == 0) && !fx.running.is_empty());
        assert_eq!(made(&mut fx, 3311, 3400), 0);
    }

    /// The lowest free place each time, none twice, none past the last.
    #[test]
    fn a_fire_takes_the_first_free_slot() {
        let mut slots = Slots::default();
        let all: Vec<_> = (0..MOST_FIRES).map(|_| slots.take()).collect();
        assert!(all.iter().enumerate().all(|(k, s)| *s == Some(k as u32)));
        assert_eq!(slots.take(), None);
        slots.free(None);
        slots.free(Some(700));
        slots.free(Some(65));
        assert_eq!([slots.take(), slots.take(), slots.take()], [Some(65), Some(700), None]);
    }

    /// A fire burns on the joint its record names while its unit is seen,
    /// catches slowly, and goes out in a moment once its script lets go of it,
    /// with no more smoke.
    #[test]
    fn a_fire_burns_on_its_joint_and_goes_out_when_let_go_of() {
        let mut fx = Fx::with(cat());
        let mut feed = Feed::default();
        feed.columns.iter_mut().for_each(|c| c.push(0));
        feed.columns[ATTR_X][0] = 30f32.to_bits();
        feed.columns[ATTR_PREV_X][0] = 30f32.to_bits();
        feed.entities.push(7);
        feed.shown.push(crate::feed::Shown::Own);
        feed.dying.push(false);
        let r = FxRecord {
            id: 9,
            expires: u64::MAX,
            from: 7,
            local: [0.0, 3.0, 0.0],
            dir: [0.1, 0.2, 0.3],
            ..record(
                0,
                "damage_fire",
                FX_HELD | FX_ATTACHED | FX_JOINT | 5 << FX_BONE_SHIFT,
                0.0,
            )
        };
        fx.from_records(&[r], 1, 0.0, 0, 0.0, None);
        let at = |fx: &mut Fx, now: f32, feed: Option<&Feed>| {
            let mut out = Started::default();
            fx.advance(now, feed, 1.0, &mut out);
            out
        };
        assert!(at(&mut fx, 0.1, Some(&feed)).fires[0].on < 0.5);
        let burns = at(&mut fx, 2.0, Some(&feed)).fires;
        assert_eq!(burns.len(), 1);
        let f = burns[0];
        assert_eq!((f.row, f.bone, f.offset, f.on), (0, 5, [0.1, 0.2, 0.3], 1.0));
        assert_eq!(f.near, [30.0, 3.0, 0.0]);
        // Not seen: nothing.
        assert!(at(&mut fx, 2.1, None).fires.is_empty());
        fx.forget(&[]);
        let out = at(&mut fx, 2.4, Some(&feed));
        assert!(out.bursts.is_empty() && out.fires[0].on > 0.0 && out.fires[0].on < 0.7);
        assert!(at(&mut fx, 3.0, Some(&feed)).fires.is_empty() && fx.running.is_empty());
        // And its slot is free again.
        assert_eq!(fx.slots.take(), Some(0));
    }

    /// An aircraft's engines come on and go out as its script says, in a moment,
    /// and those of one that came into sight late are on at once.
    #[test]
    fn engines_burn_while_their_effect_is_held() {
        let mut fx = Fx::with(cat());
        let on = |from: u64, start: u64| FxRecord {
            id: 9,
            expires: u64::MAX,
            from,
            ..record(start, "engine_exhaust", FX_HELD | FX_ATTACHED | FX_AIR, 0.0)
        };
        let at = |fx: &mut Fx, now: f32| {
            let mut out = Started::default();
            fx.advance(now, None, 1.0, &mut out);
            out.engines
        };
        fx.from_records(&[on(7, 30)], 31, 0.0, 0, 1.0, None);
        let first = at(&mut fx, 1.1);
        assert!(first.len() == 1 && first[0].0 == 7 && 0.0 < first[0].1 && first[0].1 < 0.5);
        assert_eq!(at(&mut fx, 60.0), [(7, 1.0)]);
        fx.forget(&[]);
        let last = at(&mut fx, 60.3);
        assert!(last.len() == 1 && 0.0 < last[0].1 && last[0].1 < 0.7, "{last:?}");
        assert!(at(&mut fx, 61.0).is_empty() && fx.running.is_empty());
        fx.from_records(&[on(8, 30)], 1831, 0.0, 0, 61.0, None);
        assert_eq!(at(&mut fx, 61.0), [(8, 1.0)]);
    }

    /// A wound leaves stains where its unit goes, however few a second.
    #[test]
    fn a_wound_drips_and_stains_the_ground() {
        let c = cat();
        let mut fx = Fx::with(c);
        fx.from_records(&[record(7, "wound_open", FX_HELD, 0.0)], 1, 0.0, 0, 0.0, None);
        let (mut stains, mut drips) = (0, 0);
        let mut out = Started::default();
        for frame in 0..600 {
            out.clear();
            fx.advance(frame as f32 / 60.0, None, 1.0, &mut out);
            stains += out.stains.len();
            drips += out.bursts.iter().map(|b| b.count).sum::<u32>();
        }
        assert!((6..=9).contains(&stains), "{stains} in 10 s");
        assert!((23..=26).contains(&drips), "{drips} in 10 s");
    }

    #[test]
    fn an_explosion_scars_the_land_and_blasts_the_water() {
        let c = cat();
        let column = |out: &Started| {
            let of = kind_of("water_burst", "column");
            let b = out.bursts.iter().find(|b| b.effect == of).unwrap();
            (b.pos[1], b.scale)
        };
        let mut fx = Fx::with(c);
        let mut out = Started::default();
        fx.from_records(&[record(1, "explosion", 0, 0.0)], 2, 0.0, 0, 0.0, Some(5.0));
        fx.advance(0.0, None, 0.0, &mut out);
        assert_eq!(
            kinds(&out),
            [
                kind_of("blast", "flash"),
                kind_of("blast", "fire"),
                kind_of("blast", "sparks"),
                kind_of("blast_smoke", "smoke")
            ]
        );
        assert_eq!(out.scars, [([10.0, 20.0], 1.0, 1)]);
        assert!(out.blasts.is_empty());
        // Over water: a splash and a blast, no mark.
        out.clear();
        fx.from_records(&[record(2, "explosion", FX_WATER, 0.0)], 3, 0.0, 0, 0.0, Some(5.0));
        fx.advance(0.0, None, 0.0, &mut out);
        assert!(kinds(&out).contains(&kind_of("water_burst", "column")));
        assert_eq!(out.blasts.len(), 1);
        assert!(out.scars.is_empty());
        // Under it: bubbles at the diver's depth, no fire, and the water over it thrown
        // up from the surface, the less the deeper it was.
        out.clear();
        fx.from_records(&[record(3, "explosion", 0, 4.0)], 4, 0.0, 0, 0.0, Some(5.0));
        fx.advance(0.0, None, 0.0, &mut out);
        let bubbles = kind_of("blast_in_water", "bubbles");
        let b = out.bursts.iter().find(|b| b.effect == bubbles).unwrap();
        assert_eq!((b.pos[1], b.ground), (5.0 - 4.0 + 2.0, false));
        assert!(!kinds(&out).contains(&kind_of("blast", "fire")));
        assert!(out.scars.is_empty());
        let shallow = column(&out);
        out.clear();
        fx.from_records(&[record(5, "explosion", 0, 9.0)], 6, 0.0, 0, 0.0, Some(5.0));
        fx.advance(0.0, None, 0.0, &mut out);
        let deep = column(&out);
        assert!(deep.1 < 0.7 * shallow.1, "{deep:?}, {shallow:?}");
        assert_eq!(deep.0, shallow.0, "both from the surface");
    }

    /// Rockets that met the ground and wrecks that cook off scar it; a
    /// rocket's hit on a unit (its record on the unit) does not.
    #[test]
    fn rocket_hits_and_wreck_bursts_scar_the_land() {
        let c = cat();
        let mut fx = Fx::with(c);
        let mut out = Started::default();
        let records = [record(1, "rocket_hit", 0, 0.0), record(1, "wreck_burst", 0, 0.0)];
        fx.from_records(&records, 2, 0.0, 0, 0.0, Some(5.0));
        fx.advance(0.0, None, 0.0, &mut out);
        assert_eq!(out.scars.len(), 2);
        out.clear();
        fx.from_records(&[record(3, "rocket_hit", FX_ATTACHED, 0.0)], 4, 0.0, 0, 0.0, Some(5.0));
        fx.advance(0.0, None, 0.0, &mut out);
        assert!(!out.bursts.is_empty() && out.scars.is_empty());
        out.clear();
        fx.from_records(&[record(5, "rocket_hit", FX_WATER, 0.0)], 6, 0.0, 0, 0.0, Some(5.0));
        fx.advance(0.0, None, 0.0, &mut out);
        assert!(out.scars.is_empty());
    }

    #[test]
    fn a_shell_over_water_throws_a_column_and_no_fireball() {
        let c = cat();
        let mut fx = Fx::with(c);
        let mut out = Started::default();
        fx.shell(3.0, 4.0, 1.0, 9, true, 0.0);
        fx.advance(0.0, None, 0.0, &mut out);
        assert!(kinds(&out).contains(&kind_of("water_burst", "column")));
        assert!(!kinds(&out).contains(&kind_of("blast", "fire")));
        assert_eq!(out.blasts.len(), 1);
        out.clear();
        fx.shell(3.0, 4.0, 1.0, 9, false, 0.0);
        fx.advance(0.0, None, 0.0, &mut out);
        assert_eq!(out.bursts.len(), 4);
        assert_eq!(out.scars.len(), 1);
    }

    /// The sim sends a weapon's blast radius in metres as the scale. The
    /// column stays in proportion to it: at most twice as high.
    #[test]
    fn a_weapons_splash_is_in_proportion_to_its_blast() {
        let c = cat();
        let column = kind_of("water_burst", "column");
        // The cannon's and the rockets' (`weapons.json`).
        for radius in [6.0f32, 4.0] {
            let mut fx = Fx::with(c);
            let mut out = Started::default();
            let r = FxRecord {
                scale: radius,
                ..record(1, "water_hit", FX_WATER, 0.0)
            };
            fx.from_records(&[r], 2, 0.0, 0, 0.0, Some(5.0));
            fx.advance(0.0, None, 0.0, &mut out);
            let b = out.bursts.iter().find(|b| b.effect == column).unwrap();
            let def = &c.kinds[column as usize];
            // Straight up at its fastest, without drag.
            let v = def.speed[1] * b.scale;
            let height = v * v / (2.0 * def.gravity);
            assert!(
                (0.5 * radius..2.0 * radius).contains(&height),
                "{height} m at {radius} m"
            );
            let [(_, crater, ..)] = out.blasts[..] else {
                panic!("{:?}", out.blasts)
            };
            assert!((1.0..radius).contains(&crater), "{crater} m at {radius} m");
        }
    }

    #[test]
    fn a_delayed_layer_waits_and_an_emitter_skips_what_a_late_start_missed() {
        static CAT: std::sync::OnceLock<Catalogue> = std::sync::OnceLock::new();
        let c = CAT.get_or_init(|| {
            Catalogue::parse(
                br#"{"particles": [{"name": "p", "gamut": "bt709", "color_start": [1,1,1,1], "color_end": [1,1,1,0],
                    "size": [1,1], "life": [1,1], "speed": [1,1], "up": 0, "spread": 0, "gravity": 0, "drag": 0,
                    "emissive": false, "emission": [0,0], "cover": 0, "fade_in": 0}],
                    "effects": [{"name": "e", "life": 2, "layers": [
                        {"particles": "p", "count": 3, "delay": 0.5},
                        {"particles": "p", "rate": 10, "duration": 1}]}]}"#,
            )
            .unwrap()
        });
        let mut fx = Fx::with(c);
        let mut out = Started::default();
        let at = Placed::at(0.0, 0.0, 0.0, false, 1.0, 0);
        // Started 0.3 s ago: the emitter skips its first 3, the burst waits.
        fx.start(0, at, -0.3);
        fx.advance(0.0, None, 0.0, &mut out);
        assert!(out.bursts.is_empty());
        fx.advance(0.25, None, 0.0, &mut out);
        let counts: Vec<u32> = out.bursts.iter().map(|b| b.count).collect();
        assert_eq!(counts, [3, 2], "the burst at 0.5 s, the emitter's 4th and 5th");
        assert!((out.bursts[0].age - 0.05).abs() < 1e-5);
        out.clear();
        fx.advance(5.0, None, 0.0, &mut out);
        assert_eq!(out.bursts.iter().map(|b| b.count).sum::<u32>(), 5);
        assert!(fx.running.is_empty(), "done");
    }
    #[test]
    fn floating_hulls_spray_and_divers_bubble() {
        use crate::feed::{ATTRIBUTE_COUNT, Shown};
        let mut feed = Feed {
            tick: 10,
            ..Default::default()
        };
        // Three moving rows (a hull of class 1, a diver, a walker) and a
        // still hull.
        let rows: [([f32; 2], [f32; 2], u32, f32); 4] = [
            ([10.0, 0.0], [9.0, 0.0], 1, 0.0),
            ([20.0, 0.0], [19.0, 0.0], 0, 3.0),
            ([30.0, 0.0], [29.0, 0.0], 0, 0.0),
            ([40.0, 0.0], [40.0, 0.0], 1, 0.0),
        ];
        for (k, (pos, prev, class, depth)) in rows.into_iter().enumerate() {
            let mut words = [0u32; ATTRIBUTE_COUNT];
            words[ATTR_X] = pos[0].to_bits();
            words[ATTR_Y] = pos[1].to_bits();
            words[ATTR_PREV_X] = prev[0].to_bits();
            words[ATTR_PREV_Y] = prev[1].to_bits();
            words[ATTR_RADIUS] = 4.0f32.to_bits();
            words[ATTR_CLASS] = class;
            words[ATTR_WATER] = depth.to_bits();
            for (c, w) in feed.columns.iter_mut().zip(words) {
                c.push(w);
            }
            feed.entities.push(k as u64 + 1);
            feed.shown.push(Shown::Own);
            feed.dying.push(false);
        }
        // (The hull is long: 1.5 of its radii ahead of its place.)
        let hulls = [
            Hull::default(),
            Hull {
                floats: true,
                bow: 1.5,
                stern: 1.5,
            },
        ];
        let mut fx = Fx::with(cat());
        let mut out = Started::default();
        fx.motion(&feed, &hulls, Some(0.0), &mut out);
        let (spray, bubble) = (cat().kind("bow_spray").unwrap(), cat().kind("bubble").unwrap());
        let kinds = |out: &Started| -> Vec<(u32, bool)> { out.bursts.iter().map(|b| (b.effect, b.ground)).collect() };
        assert_eq!(kinds(&out), [(spray, true), (spray, true), (bubble, false)]);
        for (b, side) in [(0, 1.0), (1, -1.0)] {
            let b = &out.bursts[b];
            assert_eq!(b.pos[0], 10.0 + 6.0 * RAKE, "at the bow, not on the deck");
            assert!(
                b.toward.way[2] * side > 0.5 && b.pos[2] * side > 0.0,
                "a side each: {b:?}"
            );
        }
        assert!(
            out.bursts[2].pos[0] == 17.0 && out.bursts[2].pos[1] == -3.0,
            "bubbles behind, at depth"
        );
        // No bubbles again until MOTION_TICKS later; nothing twice in a tick,
        // nor on a dry map.
        out.clear();
        fx.motion(&feed, &hulls, Some(0.0), &mut out);
        assert!(out.bursts.is_empty());
        feed.tick = 12;
        fx.motion(&feed, &hulls, Some(0.0), &mut out);
        assert_eq!(kinds(&out), [(spray, true), (spray, true)]);
        out.clear();
        feed.tick = 15;
        fx.motion(&feed, &hulls, None, &mut out);
        assert!(out.bursts.is_empty());
        fx.motion(&feed, &hulls, Some(0.0), &mut out);
        assert_eq!(out.bursts.len(), 3);
        // A hull that slides sprays where it points (here 45 degrees off its way).
        out.clear();
        feed.tick = 16;
        let turn = Quat::from_rotation_y(-std::f32::consts::FRAC_PI_4).to_array();
        for (k, v) in turn.into_iter().enumerate() {
            feed.columns[ATTR_ROT_X + k][0] = v.to_bits();
        }
        fx.motion(&feed, &hulls, Some(0.0), &mut out);
        let middle = (out.bursts[0].pos[2] + out.bursts[1].pos[2]) / 2.0;
        assert!(
            (middle - 6.0 * RAKE * std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-3,
            "{middle}"
        );
    }
}
