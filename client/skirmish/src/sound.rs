//! Skirmish's sounds (`ae-render-sdk`'s `audio`): which sound plays when
//! is the game's; the engine decodes, mixes and plays them, positioned ones
//! from where they are relative to the listener.
//!
//! # How sound carries
//!
//! Every sound in the world has the same three numbers in the sound table,
//! `audio/sounds.json` ([`Table`]; client content, out of the content
//! hash): its `level` (dB), how loud it is up close; `near` (metres), full
//! level within it; and `far`, silent from it on. Between the two every
//! sound fades by the one curve, [`distance_gain`]. The distance is the
//! plain one from the listener, whatever the camera's height, and the
//! engine applies the curve to each voice every frame. So no steady sound
//! is ever cut while it is heard, and the table alone says from where.
//! `ae-tool sounds` prints each sound's level at a range of zooms.
//!
//! Four kinds of sound follow it: the effects' (one shot each), the beams'
//! that stay on, the moving units' hum and the din of battle.
//!
//! # The effects
//!
//! The table gives each effect's and each HUD sound's files (a record's
//! `seed` picks among them), its priority and delay, the surfaces it plays
//! on and its budget of starts a second. Each frame ([`Player::frame`]):
//!
//! - an observer switch stops every world voice (they were the last
//!   observer's) and drops the delayed starts;
//! - the debug pause pauses the `WORLD` bus (the `UI` bus plays on);
//! - the listener goes between the camera's eye and its focus
//!   ([`listener_at`], the setting `audio.listener`);
//! - each new `fx` record of an effect with a sound starts it as far in as
//!   the effect is past its start less the entry's delay, waits out the
//!   delay, or starts nothing once it is older than the sound;
//! - the limits (the table's `limits`; they keep the mixer's load and the
//!   clutter down): the records of one effect within one cell of the
//!   ground (`cell` metres) start one sound, at the loudest one's place,
//!   its gain raised by the square root of their count (at most `raise`);
//!   a start far below hearing (`threshold`) plays nothing; and each
//!   effect starts at most its `budget` a second, the loudest first and
//!   the quieter ones leaving room for louder ones to come ([`take`]).
//!   The engine's voice limit is the backstop.
//!
//! Under the water a sound plays with the table's `underwater` level
//! and cutoff (a low-pass in the engine). The HUD's sounds ([`hud`]) play flat
//! on the `UI` bus.
//!
//! # The movement hum
//!
//! (the table's `movement`, [`Movement`]) On each new tick of the feed, the
//! rows the observer owns or sees that move ([`movers`]) are ranked by how
//! loud their hum would be, and the loudest `voices` of them hum, each a
//! looping voice faded in where the unit is and moved with it tick by
//! tick. A unit that stops, leaves the feed or falls out of the loudest
//! ends its voice with a fade, and so do all of them when the feed has had
//! no new tick for a second.
//!
//! # The beams
//!
//! (the table's `beams`, [`Beams`]) Each frame the beams drawn are ranked
//! by how loud they would be, and the loudest `voices` of them each play a
//! looping voice at the beam's point nearest to the listener, so a beam is
//! heard along all of it. One that goes off ends its voice with a fade.
//!
//! # The din
//!
//! (the table's `din`, [`Din`]) The sound of a battle as a whole, which
//! carries much farther than any one shot. Every new record of an effect
//! with an entry, whether it starts a sound or not, adds its entry's gain
//! to its ground zone's activity (`zone` metres a side), which fades over
//! `fade` seconds. The loudest `voices` zones each play a looping voice at
//! their activity's centre, louder the busier the zone (half its level's
//! gain at `busy`). What the battle is doing sets it, never the listener:
//! that is left to `near` and `far`, as for any sound.
//!
//! The module picks its voice handles and keeps those still playing until
//! the engine reports them ended. Without sound (captures, tests,
//! `--no-audio`) each handle ends at once, so the module runs the same.

use crate::effects::{Catalogue, surface};
use crate::feed::{Row, Shown};
use crate::fx::Heard;
pub use crate::sound_table::*;
use ae_render_sdk::abi::module::{FrameData, debug};
use ae_render_sdk::audio::{
    self, BUS_UI, BUS_WORLD, Batch, Bus, Command, FLAT, Gain, LOOP, Listener, Move, Play, Stop, distance_gain,
};
use std::cell::RefCell;
use std::collections::BTreeMap;

/// The fade of the world voices an observer switch stops (seconds).
pub const SWITCH_FADE: f32 = 0.1;
/// The fade of the `WORLD` bus's pause and resume (seconds).
pub const PAUSE_FADE: f32 = 0.05;
/// A sound this late or less (real seconds past its start, such as the
/// feed's interpolation delay) starts from its beginning: a late start
/// skips only what was missed by more.
pub const LATE_GRACE: f32 = 0.1;
/// [`SimRate`]'s smoothing (seconds).
pub const SIM_RATE_SMOOTH: f32 = 0.5;
/// The most delayed starts held (the oldest go first).
pub const MAX_PENDING: usize = 4096;
/// A loop (a hum, the din) starts at this share of its gain and fades
/// up to it: not 0, so with the engine's voices full it is weighed by
/// its audibility (a gain of 0 is never heard, so always dropped) and is
/// not the first stolen while it fades in.
pub const LOOP_START: f32 = 0.25;
/// A zone's din starts when it would be heard at this gain or more, and
/// keeps on down to half of it.
pub const DIN_START: f32 = 0.003;
/// A zone whose activity falls under this is forgotten.
pub const DIN_GONE: f32 = 0.01;
/// The din's fade in and out (seconds).
pub const DIN_FADE: f32 = 1.0;
/// A zone's din glides to a new level over this (seconds) ...
pub const DIN_GLIDE: f32 = 0.5;
/// ... sent when it changes by more than this share.
pub const DIN_STEP: f32 = 0.1;
/// A zone's din moves when its centre moves farther than this (metres).
pub const DIN_MOVE: f32 = 20.0;
/// The starts that one at the edge of hearing leaves for louder ones
/// ([`take`]). Few, so a battle that grows faint at once (a fast zoom out)
/// does not fall silent while its bucket fills.
pub const HOLD: f32 = 3.0;
/// The fade-in of a unit's movement hum (seconds).
pub const HUM_FADE_IN: f32 = 0.15;
/// The fades of a beam that comes on and goes off (seconds).
pub const BEAM_FADE_IN: f32 = 0.04;
pub const BEAM_FADE: f32 = 0.12;
/// The fade-out of a movement hum that ends (seconds).
pub const HUM_FADE: f32 = 0.25;
/// How long a unit whose hum the engine ended unasked (stolen, dropped,
/// not ready) waits before it is tried again (seconds).
pub const HUM_RETRY: f32 = 1.0;
/// A humming unit keeps humming down to this share of `speed`.
pub const HUM_KEEP_SPEED: f32 = 0.5;
/// A humming unit's loudness counts this much more in the ranking, so a
/// unit on the edge of the loudest does not stop and start each tick.
pub const HUM_KEEP_LOUD: f32 = 1.5;
/// A moving unit's hum sounds this far above its ground (metres).
pub const HUM_HEIGHT: f32 = 1.0;
/// With no new tick of the feed for this long (seconds of frame steps, so
/// not in a pause), the hums end: the units they followed are no longer
/// known to move.
pub const HUM_STALE: f32 = 1.0;

/// The [`surface`] bits an entry plays on.
fn surfaces(e: &Entry) -> u8 {
    let Some(on) = &e.on else { return surface::ALL };
    let bit = |name: &str| match name {
        "ground" => surface::GROUND,
        "water" => surface::WATER,
        "air" => surface::AIR,
        _ => surface::UNDERWATER,
    };
    on.iter().fold(0, |bits, s| bits | bit(s))
}

/// What the module asks of the engine's sound: the audio imports, or a
/// fake in the host tests.
pub trait Host {
    /// A sound file's id.
    fn sound(&mut self, path: &str) -> u32;
    /// Its length in seconds (0 until ready, or missing).
    fn length(&self, id: u32) -> f32;
}

/// The engine's imports.
pub struct Engine;

impl Host for Engine {
    fn sound(&mut self, path: &str) -> u32 {
        audio::sound(path)
    }
    fn length(&self, id: u32) -> f32 {
        audio::length(id)
    }
}

/// A started record's sound as the frame wants it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Want {
    /// The effect's index in the catalogue.
    pub effect: u32,
    /// World metres.
    pub pos: [f32; 3],
    /// Seconds into the effect's life at the frame.
    pub age: f32,
    pub seed: u32,
    /// A [`surface`] bit.
    pub surface: u8,
}

impl Want {
    /// A started record's (`Fx::heard`), its height over the water at
    /// `water` or over the ground taken at `ground` ([`Heard::world`]).
    pub fn of(h: &Heard, water: Option<f32>, ground: f32) -> Self {
        Self {
            effect: h.effect,
            pos: h.world(water, ground),
            age: h.age,
            seed: h.at.seed,
            surface: h.at.surface,
        }
    }
}

/// A row of the feed that moves, for its hum.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mover {
    pub entity: u64,
    /// World metres, at the tick.
    pub pos: [f32; 3],
    /// Metres a second over the last tick.
    pub speed: f32,
    /// Under the water (it dives).
    pub under: bool,
}

/// The rows of a new tick of the feed (`rows`, streamed for `observer`;
/// `tick_hz` ticks a second) that move: those the observer owns or sees
/// (a blip's place is wobbled, a ghost stands still) whose position left
/// its previous tick's. Each sounds [`HUM_HEIGHT`] over the ground it
/// stands at (`Ground.y`; with none, `ground`, the camera focus's height),
/// a diver at its depth under the water at `water`.
pub fn movers(rows: &[Row<'_>], observer: u32, tick_hz: u32, water: Option<f32>, ground: f32) -> Vec<Mover> {
    let hz = tick_hz.max(1) as f32;
    rows.iter()
        .filter(|r| matches!(crate::feed::shown(observer, r), Shown::Own | Shown::Seen))
        .filter_map(|r| {
            let d = [r.pos[0] - r.prev[0], r.pos[1] - r.prev[1]];
            let travel = (d[0] * d[0] + d[1] * d[1]).sqrt();
            if travel.is_nan() || travel <= 0.0 {
                return None;
            }
            let depth = r.depth.unwrap_or(0.0);
            let (y, under) = match water {
                Some(level) if depth > 0.0 => (level - depth, true),
                _ => (r.ground.unwrap_or(ground) + HUM_HEIGHT, false),
            };
            Some(Mover {
                entity: r.entity,
                pos: [r.pos[0], y, r.pos[1]],
                speed: travel * hz,
                under,
            })
        })
        .collect()
}

/// A beam that is on: its entity and its ends (world metres).
pub type Beam = (u64, [f32; 3], [f32; 3]);

/// The point of a beam nearest to `p`.
fn nearest(&(_, from, to): &Beam, p: [f32; 3]) -> [f32; 3] {
    let (from, to, p) = (glam::Vec3::from(from), glam::Vec3::from(to), glam::Vec3::from(p));
    let way = to - from;
    let t = (p - from).dot(way) / way.length_squared().max(1e-6);
    (from + way * t.clamp(0.0, 1.0)).into()
}

/// One frame's sound input.
#[derive(Clone, Copy, Debug)]
pub struct Frame<'a> {
    /// Seconds since the last frame (0 in a pause). The player keeps no
    /// clock of its own: its budgets refill and its delays run down by
    /// these steps, so nothing it keeps grows with the session.
    pub dt: f32,
    /// Sim seconds a real second ([`SimRate`]; 1 when not known): an
    /// effect's age and delay, in sim seconds, are turned into real ones
    /// by it, so a faster sim does not start its sounds later into their
    /// files.
    pub speed: f32,
    pub listener: Listener,
    /// The debug pause (`debug::PAUSED`).
    pub paused: bool,
    /// The observer changed (`Fx::take`).
    pub switched: bool,
    pub wants: &'a [Want],
    /// On a new tick of the feed, its moving rows ([`movers`]); `None`
    /// when the feed did not change (the hums stay as they are).
    pub movers: Option<&'a [Mover]>,
    /// The beams that are on, as drawn.
    pub beams: &'a [Beam],
}

impl<'a> Frame<'a> {
    /// A scene frame's: its step (`FrameData::dt`, 0 in the debug pause),
    /// the listener at `listener` of the way from the eye to the focus,
    /// the pause, the switch (`Fx::take`), the new records' sounds
    /// ([`wants`]) and, on a new tick of the feed, its moving rows.
    pub fn of(
        f: &FrameData,
        speed: f32,
        listener: f32,
        switched: bool,
        wants: &'a [Want],
        movers: Option<&'a [Mover]>,
        beams: &'a [Beam],
    ) -> Self {
        let paused = f.flags & debug::PAUSED != 0;
        Self {
            dt: if paused { 0.0 } else { f.dt },
            speed,
            listener: listener_at(f.eye, f.focus, listener),
            paused,
            switched,
            wants,
            movers,
            beams,
        }
    }
}

/// The started records' sounds (`Fx::heard`), at their heights over the
/// water at `water` or over the ground taken at the camera's focus.
pub fn wants(heard: impl IntoIterator<Item = Heard>, water: Option<f32>, f: &FrameData) -> Vec<Want> {
    heard.into_iter().map(|h| Want::of(&h, water, f.focus[1])).collect()
}

/// An effect's counts since the start: what the culling did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    /// Records of the effect.
    pub seen: u64,
    /// On a surface it does not play on.
    pub surface: u64,
    /// Older than the sound.
    pub late: u64,
    /// Below the threshold.
    pub quiet: u64,
    /// Stood for by another start in their cell.
    pub clustered: u64,
    /// Past the budget.
    pub over: u64,
    pub started: u64,
}

/// A start waiting for its delay.
#[derive(Clone, Copy, Debug)]
struct Pending {
    /// Seconds until it starts (lowered by each frame's step; at or below
    /// 0 it is due, that far late).
    wait: f32,
    want: Want,
}

/// A start that passed the late rule and the threshold, for the culling.
#[derive(Clone, Copy, Debug)]
struct Start {
    kind: usize,
    pos: [f32; 3],
    offset: f32,
    seed: u32,
    under: bool,
    /// The gain it would be heard at.
    loud: f32,
}

/// A zone's fading activity: the summed entry gains of its records and
/// their gain-weighted positions.
#[derive(Clone, Copy, Debug, Default)]
struct Zone {
    activity: f32,
    at: [f32; 3],
}

/// A zone's din: its handle, and the gain and place last sent.
#[derive(Clone, Copy, Debug)]
struct Roar {
    voice: u32,
    gain: f32,
    pos: [f32; 3],
}

/// A unit's movement hum: its handle, and the place last sent.
#[derive(Clone, Copy, Debug)]
struct Hum {
    voice: u32,
    pos: [f32; 3],
}

/// The most starts an effect's bucket holds: one second's, and one to
/// leave beside one to take.
fn full(budget: f32) -> f32 {
    budget.max(2.0)
}

/// Take a start from an effect's bucket (refilled at its `budget` a
/// second, up to [`full`]), if it may have one. A bucket knows nothing of
/// what comes next, so the loudest first holds over time only if a quieter
/// start leaves room: one heard at the share `loud` of its level (1 or
/// more: whole) leaves up to [`HOLD`] starts behind it. So a busy fight far
/// off uses what a near one leaves and never takes a near one's starts,
/// with no line between near and far.
fn take(tokens: &mut f32, budget: f32, loud: f32) -> bool {
    let held = HOLD.min(full(budget) - 1.0) * (1.0 - loud.clamp(0.0, 1.0));
    let some = *tokens >= 1.0 + held;
    if some {
        *tokens -= 1.0;
    }
    some
}

/// The module's sound state (one per module instance).
pub struct Player {
    table: Table,
    /// Per catalogue effect: its kind (None: silent).
    by_effect: Vec<Option<usize>>,
    /// The effects' entries, in the table's order, and their names.
    kinds: Vec<Entry>,
    names: Vec<String>,
    /// Per kind: its surfaces.
    surfaces: Vec<u8>,
    /// Per kind and per HUD sound: its files' ids (asked for at the first
    /// use).
    ids: Vec<Vec<Option<u32>>>,
    hud_ids: BTreeMap<String, Vec<Option<u32>>>,
    /// Per kind: the starts it may make now.
    tokens: Vec<f32>,
    pending: Vec<Pending>,
    /// The last handle given (0 is reserved).
    handle: u32,
    /// Handles not yet reported ended: their bus, and whether a stop was
    /// sent.
    playing: BTreeMap<u32, (u32, bool)>,
    paused: bool,
    /// The HUD's variant turn.
    turn: u32,
    /// The commands since the last [`Player::take`].
    out: Vec<Command>,
    /// Per kind.
    counts: Vec<Counts>,
    /// The movement hum's files' ids.
    hum_ids: Vec<Option<u32>>,
    /// The humming units, by entity.
    hums: BTreeMap<u64, Hum>,
    /// Units whose hum the engine ended unasked: seconds until they are
    /// tried again.
    hum_wait: BTreeMap<u64, f32>,
    /// Seconds of frame steps since the feed's last new tick.
    hum_stale: f32,
    /// The beams' files' ids, those heard, by entity, and those whose voice
    /// the engine ended unasked, as the hums'.
    beam_ids: Vec<Option<u32>>,
    beams: BTreeMap<u64, Hum>,
    beam_wait: BTreeMap<u64, f32>,
    /// The din's zones by cell, their voices, the zones whose voice the
    /// engine ended unasked (seconds until tried again), and its files'
    /// ids.
    zones: BTreeMap<(i64, i64), Zone>,
    roars: BTreeMap<(i64, i64), Roar>,
    din_wait: BTreeMap<(i64, i64), f32>,
    din_ids: Vec<Option<u32>>,
    /// [`Player::report`]'s: the counts at the last report, the seconds
    /// since it, and the nearest and farthest record heard since (metres
    /// from the listener).
    reported: Vec<Counts>,
    since: f32,
    span: Option<(f32, f32)>,
}

impl Player {
    pub fn new(table: Table, cat: &Catalogue) -> Self {
        let names: Vec<String> = table.effects.keys().cloned().collect();
        let kinds: Vec<Entry> = table.effects.values().cloned().collect();
        let mut by_effect = vec![None; cat.effects.len()];
        for (k, name) in names.iter().enumerate() {
            match cat.effect(name) {
                Some(e) => by_effect[e as usize] = Some(k),
                None => eprintln!("{TABLE}: no effect {name:?} in the catalogue: never heard"),
            }
        }
        for (k, e) in cat.effects.iter().enumerate() {
            if let Some(like) = e.sounds.as_ref().and_then(|n| cat.effect(n)) {
                by_effect[k] = by_effect[k].or(by_effect[like as usize]);
            }
        }
        Self {
            surfaces: kinds.iter().map(surfaces).collect(),
            ids: kinds.iter().map(|e| vec![None; e.files.len()]).collect(),
            hud_ids: table
                .hud
                .iter()
                .map(|(n, e)| (n.clone(), vec![None; e.files.len()]))
                .collect(),
            tokens: kinds.iter().map(|e| full(e.budget)).collect(),
            counts: vec![Counts::default(); kinds.len()],
            hum_ids: vec![None; table.movement.as_ref().map_or(0, |m| m.files.len())],
            hums: BTreeMap::new(),
            hum_wait: BTreeMap::new(),
            hum_stale: 0.0,
            beam_ids: vec![None; table.beams.as_ref().map_or(0, |b| b.files.len())],
            beams: BTreeMap::new(),
            beam_wait: BTreeMap::new(),
            zones: BTreeMap::new(),
            roars: BTreeMap::new(),
            din_wait: BTreeMap::new(),
            din_ids: vec![None; table.din.as_ref().map_or(0, |d| d.files.len())],
            reported: vec![Counts::default(); kinds.len()],
            since: 0.0,
            span: None,
            table,
            by_effect,
            kinds,
            names,
            pending: Vec::new(),
            handle: 0,
            playing: BTreeMap::new(),
            paused: false,
            turn: 0,
            out: Vec::new(),
        }
    }

    /// The effect `name`'s counts.
    pub fn counts(&self, name: &str) -> Option<Counts> {
        self.names.iter().position(|n| n == name).map(|k| self.counts[k])
    }

    /// Ask for every file of the table (the HUD's, then the effects'), so
    /// they are decoded by their first use.
    pub fn start(&mut self, host: &mut dyn Host) {
        let hud = &self.table.hud;
        for (name, e) in hud {
            let ids = self.hud_ids.get_mut(name).expect("a HUD entry's ids");
            for (f, id) in e.files.iter().zip(ids.iter_mut()) {
                id.get_or_insert_with(|| host.sound(f));
            }
        }
        for (e, ids) in self.kinds.iter().zip(&mut self.ids) {
            for (f, id) in e.files.iter().zip(ids.iter_mut()) {
                id.get_or_insert_with(|| host.sound(f));
            }
        }
        if let Some(b) = &self.table.beams {
            for (f, id) in b.files.iter().zip(&mut self.beam_ids) {
                id.get_or_insert_with(|| host.sound(f));
            }
        }
        if let Some(m) = &self.table.movement {
            for (f, id) in m.files.iter().zip(&mut self.hum_ids) {
                id.get_or_insert_with(|| host.sound(f));
            }
        }
        if let Some(d) = &self.table.din {
            for (f, id) in d.files.iter().zip(&mut self.din_ids) {
                id.get_or_insert_with(|| host.sound(f));
            }
        }
    }

    /// The units humming now, by entity.
    pub fn humming(&self) -> Vec<u64> {
        self.hums.keys().copied().collect()
    }

    /// Every `every` seconds of frame steps, a line of what the culling
    /// did since the last (`--audio-debug`): the speed, the nearest and farthest record heard, and per effect with records
    /// its counts (seen, then why not started: surface, late, quiet,
    /// clustered, over the budget).
    pub fn report(&mut self, dt: f32, speed: f32, every: f32) -> Option<String> {
        self.since += dt.max(0.0);
        if self.since < every {
            return None;
        }
        let mut line = format!(
            "sound: {:.1} s, speed {speed:.2}, {} beams, {} hums, the din of {} of {} zones",
            self.since,
            self.beams.len(),
            self.hums.len(),
            self.roars.len(),
            self.zones.len()
        );
        match self.span.take() {
            Some((lo, hi)) => line += &format!(", heard {lo:.0}..{hi:.0} m"),
            None => line += ", no record past its delay and surface",
        }
        for (k, name) in self.names.iter().enumerate() {
            let (now, was) = (self.counts[k], self.reported[k]);
            let n = |f: fn(&Counts) -> u64| f(&now) - f(&was);
            if n(|c| c.seen) == 0 && n(|c| c.started) == 0 {
                continue;
            }
            line += &format!(
                "; {name} {} seen: {} started, {} surface, {} late, {} quiet, {} clustered, {} over",
                n(|c| c.seen),
                n(|c| c.started),
                n(|c| c.surface),
                n(|c| c.late),
                n(|c| c.quiet),
                n(|c| c.clustered),
                n(|c| c.over),
            );
        }
        self.reported.clone_from(&self.counts);
        self.since = 0.0;
        Some(line)
    }

    fn next(&mut self) -> u32 {
        self.handle = self.handle.wrapping_add(1).max(1);
        self.handle
    }

    /// The handles not reported ended.
    pub fn playing(&self) -> usize {
        self.playing.len()
    }

    /// Forget the handles that ended.
    pub fn ended(&mut self, handles: impl IntoIterator<Item = u32>) {
        for h in handles {
            self.playing.remove(&h);
        }
    }

    /// The commands made since the last call, in order.
    pub fn take(&mut self) -> Vec<Command> {
        std::mem::take(&mut self.out)
    }

    /// The HUD's sound `name` (flat, on the `UI` bus; its variants in
    /// turn); a name the table lacks plays nothing.
    pub fn hud(&mut self, host: &mut dyn Host, name: &str) {
        let Some(e) = self.table.hud.get(name) else {
            return;
        };
        let v = self.turn as usize % e.files.len();
        self.turn = self.turn.wrapping_add(1);
        let ids = self.hud_ids.get_mut(name).expect("a HUD entry's ids");
        let sound = *ids[v].get_or_insert_with(|| host.sound(&e.files[v]));
        let (gain, priority) = (gain(e.level), e.priority);
        let voice = self.next();
        self.out.push(Command::Play(Play {
            voice,
            sound,
            bus: BUS_UI,
            flags: FLAT,
            gain,
            pitch: 1.0,
            priority,
            ..Play::default()
        }));
        self.playing.insert(voice, (BUS_UI, false));
    }

    /// One frame: the switch, the pause, the listener, then the records'
    /// sounds through the culling.
    pub fn frame(&mut self, host: &mut dyn Host, f: &Frame<'_>) {
        if f.switched {
            for (&voice, (bus, stopped)) in &mut self.playing {
                if *bus == BUS_WORLD && !*stopped {
                    *stopped = true;
                    self.out.push(Command::Stop(Stop {
                        voice,
                        fade: SWITCH_FADE,
                    }));
                }
            }
            self.pending.clear();
            // Their hums were stopped with the rest: the new observer's
            // start below, under new handles.
            self.hums.clear();
            self.hum_wait.clear();
            self.beams.clear();
            self.beam_wait.clear();
            // And the din: the new observer's records make its zones.
            self.zones.clear();
            self.roars.clear();
            self.din_wait.clear();
        }
        if f.paused != self.paused {
            self.paused = f.paused;
            self.out.push(Command::Bus(Bus {
                bus: BUS_WORLD,
                gain: 1.0,
                fade: PAUSE_FADE,
                paused: f.paused as u32,
            }));
        }
        self.out.push(Command::Listener(f.listener));
        // The budgets, refilled by the frame's step.
        let dt = f.dt.max(0.0);
        for (t, e) in self.tokens.iter_mut().zip(&self.kinds) {
            *t = (*t + dt * e.budget).min(full(e.budget));
        }
        // What starts this frame: the delayed ones now due, then the new.
        let mut starts = Vec::new();
        for p in &mut self.pending {
            p.wait -= dt;
        }
        let (due, wait): (Vec<Pending>, Vec<Pending>) = std::mem::take(&mut self.pending)
            .into_iter()
            .partition(|p| p.wait <= 0.0);
        self.pending = wait;
        for p in due {
            self.consider(host, f, p.want, -p.wait, false, &mut starts);
        }
        for &w in f.wants {
            self.consider(host, f, w, w.age, true, &mut starts);
        }
        self.cull(host, starts);
        self.beam(host, f, dt);
        self.hum(host, f, dt);
        self.din(host, f, dt);
    }

    /// How much a record adds to a battle: its entry's gain, as its own
    /// sound would have it (none on a surface it does not play on, less
    /// under the water). The din's zones and the music's mood
    /// (`music.rs`) both count by it.
    fn weight(&self, w: &Want) -> Option<f32> {
        let kind = (*self.by_effect.get(w.effect as usize)?)?;
        if self.surfaces[kind] & w.surface == 0 {
            return None;
        }
        let under = w.surface == surface::UNDERWATER;
        let g = gain(self.kinds[kind].level) * self.table.underwater.gain(under);
        (g > 0.0).then_some(g)
    }

    /// The din of battle: the frame's records into their zones' activity,
    /// faded by the step; then the loudest zones each play (a looping
    /// voice, its gain and place following the zone's), and the others'
    /// voices fade out.
    fn din(&mut self, host: &mut dyn Host, f: &Frame<'_>, dt: f32) {
        let Some(din) = self.table.din.clone() else { return };
        let keep = (-dt / din.fade).exp();
        self.zones.retain(|_, z| {
            z.activity *= keep;
            z.at = z.at.map(|c| c * keep);
            z.activity > DIN_GONE
        });
        for w in f.wants {
            let Some(g) = self.weight(w).filter(|_| w.pos.iter().all(|c| c.is_finite())) else {
                continue;
            };
            let cell = (
                (w.pos[0] / din.zone).floor() as i64,
                (w.pos[2] / din.zone).floor() as i64,
            );
            let z = self.zones.entry(cell).or_default();
            z.activity += g;
            for k in 0..3 {
                z.at[k] += g * w.pos[k];
            }
        }
        self.din_wait.retain(|_, w| {
            *w -= dt;
            *w > 0.0
        });
        let playing = &self.playing;
        let wait = &mut self.din_wait;
        self.roars.retain(|&c, v| {
            let on = playing.contains_key(&v.voice);
            if !on {
                wait.insert(c, HUM_RETRY);
            }
            on
        });
        // Each zone's loudness where the listener is (a playing one's
        // counted louder, as a hum's, and kept down to half the start's),
        // its gain up close and its place.
        type Ranked = (f32, (i64, i64), f32, [f32; 3]);
        let mut ranked: Vec<Ranked> = self
            .zones
            .iter()
            .filter_map(|(&c, z)| {
                let pos = z.at.map(|v| v / z.activity);
                let gain = din.gain(z.activity);
                let loud = gain * distance_gain(distance(f.listener.pos, pos), din.near, din.far);
                let on = self.roars.contains_key(&c);
                let least = if on { 0.5 * DIN_START } else { DIN_START };
                (loud >= least).then_some((if on { loud * HUM_KEEP_LOUD } else { loud }, c, gain, pos))
            })
            .collect();
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        ranked.truncate(din.voices as usize);
        let chosen: BTreeMap<(i64, i64), (f32, [f32; 3])> =
            ranked.into_iter().map(|(_, c, g, p)| (c, (g, p))).collect();
        let ending: Vec<((i64, i64), u32)> = self
            .roars
            .iter()
            .filter(|(c, _)| !chosen.contains_key(c))
            .map(|(&c, v)| (c, v.voice))
            .collect();
        for (c, voice) in ending {
            self.roars.remove(&c);
            if let Some((_, stopped)) = self.playing.get_mut(&voice)
                && !*stopped
            {
                *stopped = true;
                self.out.push(Command::Stop(Stop { voice, fade: DIN_FADE }));
            }
        }
        for (c, (gain, pos)) in chosen {
            if let Some(v) = self.roars.get_mut(&c) {
                if (v.gain - gain).abs() > DIN_STEP * v.gain.max(gain) {
                    v.gain = gain;
                    self.out.push(Command::Gain(Gain {
                        voice: v.voice,
                        gain,
                        fade: DIN_GLIDE,
                    }));
                }
                if distance(v.pos, pos) > DIN_MOVE {
                    v.pos = pos;
                    self.out.push(Command::Move(Move { voice: v.voice, pos }));
                }
                continue;
            }
            if self.din_wait.contains_key(&c) {
                continue;
            }
            let hash = (c.0 as u64).wrapping_mul(0x9E37_79B9).wrapping_add(c.1 as u64);
            let k = (hash % din.files.len() as u64) as usize;
            let sound = *self.din_ids[k].get_or_insert_with(|| host.sound(&din.files[k]));
            let length = host.length(sound);
            if length.is_nan() || length <= 0.0 {
                continue;
            }
            let voice = self.next();
            self.out.push(Command::Play(Play {
                voice,
                sound,
                bus: BUS_WORLD,
                flags: LOOP,
                pos,
                gain: LOOP_START * gain,
                pitch: 1.0,
                priority: din.priority,
                offset: spread(hash) * length,
                near: din.near,
                far: din.far,
                ..Play::default()
            }));
            self.out.push(Command::Gain(Gain {
                voice,
                gain,
                fade: DIN_FADE,
            }));
            self.playing.insert(voice, (BUS_WORLD, false));
            self.roars.insert(c, Roar { voice, gain, pos });
        }
    }

    /// The beams: the loudest of those that are on each play a looping
    /// voice, moved with the beam's point nearest to the listener; the
    /// others' end.
    fn beam(&mut self, host: &mut dyn Host, f: &Frame<'_>, dt: f32) {
        let Some(b) = &self.table.beams else { return };
        if f.beams.is_empty() && self.beams.is_empty() {
            self.beam_wait.clear();
            return;
        }
        self.beam_wait.retain(|_, w| {
            *w -= dt;
            *w > 0.0
        });
        let (playing, wait) = (&self.playing, &mut self.beam_wait);
        self.beams.retain(|&e, h| {
            let on = playing.contains_key(&h.voice);
            if !on {
                wait.insert(e, HUM_RETRY);
            }
            on
        });
        let threshold = gain(self.table.limits.threshold);
        let level = gain(b.level);
        let mut ranked: Vec<(f32, u64, [f32; 3])> = f
            .beams
            .iter()
            .filter_map(|beam| {
                let pos = nearest(beam, f.listener.pos);
                let loud = level * distance_gain(distance(f.listener.pos, pos), b.near, b.far);
                let on = self.beams.contains_key(&beam.0);
                (loud >= threshold && loud > 0.0).then_some((if on { loud * HUM_KEEP_LOUD } else { loud }, beam.0, pos))
            })
            .collect();
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        ranked.truncate(b.voices as usize);
        let chosen: BTreeMap<u64, [f32; 3]> = ranked.into_iter().map(|(_, e, pos)| (e, pos)).collect();
        let (playing, out) = (&mut self.playing, &mut self.out);
        self.beams.retain(|e, h| {
            let on = chosen.contains_key(e);
            if !on
                && let Some((_, stopped)) = playing.get_mut(&h.voice)
                && !*stopped
            {
                *stopped = true;
                out.push(Command::Stop(Stop {
                    voice: h.voice,
                    fade: BEAM_FADE,
                }));
            }
            on
        });
        let b = b.clone();
        for (e, pos) in chosen {
            if let Some(h) = self.beams.get_mut(&e) {
                if h.pos != pos {
                    h.pos = pos;
                    self.out.push(Command::Move(Move { voice: h.voice, pos }));
                }
                continue;
            }
            if self.beam_wait.contains_key(&e) {
                continue;
            }
            let v = (e % b.files.len() as u64) as usize;
            let sound = *self.beam_ids[v].get_or_insert_with(|| host.sound(&b.files[v]));
            let length = host.length(sound);
            if length.is_nan() || length <= 0.0 {
                continue;
            }
            let voice = self.next();
            self.out.push(Command::Play(Play {
                voice,
                sound,
                bus: BUS_WORLD,
                flags: LOOP,
                pos,
                gain: LOOP_START * level,
                pitch: 1.0,
                priority: b.priority,
                offset: spread(e) * length,
                near: b.near,
                far: b.far,
                ..Play::default()
            }));
            self.out.push(Command::Gain(Gain {
                voice,
                gain: level,
                fade: BEAM_FADE_IN,
            }));
            self.playing.insert(voice, (BUS_WORLD, false));
            self.beams.insert(e, Hum { voice, pos });
        }
    }

    /// The movement hum: on a new tick of the feed, the loudest moving
    /// units hum (a looping voice faded in, moved with the unit), and the
    /// others' hums end.
    fn hum(&mut self, host: &mut dyn Host, f: &Frame<'_>, dt: f32) {
        self.hum_wait.retain(|_, w| {
            *w -= dt;
            *w > 0.0
        });
        // A hum the engine ended unasked (stolen, dropped, its sound not
        // ready) waits before it is tried again, so a unit whose hum
        // cannot play does not send a play each tick.
        let playing = &self.playing;
        let wait = &mut self.hum_wait;
        self.hums.retain(|&e, h| {
            let on = playing.contains_key(&h.voice);
            if !on {
                wait.insert(e, HUM_RETRY);
            }
            on
        });
        let movers = match f.movers {
            Some(movers) => {
                self.hum_stale = 0.0;
                movers
            }
            None => {
                // No new tick: the hums stay, unless the feed has stood
                // still for long without a pause (the sim stalled, or its
                // frames stopped coming).
                self.hum_stale += dt;
                if self.hum_stale < HUM_STALE {
                    return;
                }
                &[]
            }
        };
        let Some(m) = &self.table.movement else { return };
        let threshold = gain(self.table.limits.threshold);
        let uw = self.table.underwater;
        let level = gain(m.level);
        let gain_of = |u: &Mover| level * uw.gain(u.under);
        // Each mover's loudness where the listener is (a humming one's
        // raised, and its speed held down to a share of the table's); the
        // loudest `voices` hum.
        let mut ranked: Vec<(f32, &Mover)> = movers
            .iter()
            .filter_map(|u| {
                let on = self.hums.contains_key(&u.entity);
                let speed = if on { m.speed * HUM_KEEP_SPEED } else { m.speed };
                if u.speed < speed {
                    return None;
                }
                let loud = gain_of(u) * distance_gain(distance(f.listener.pos, u.pos), m.near, m.far);
                (loud >= threshold && loud > 0.0).then_some((if on { loud * HUM_KEEP_LOUD } else { loud }, u))
            })
            .collect();
        let order = |a: &(f32, &Mover), b: &(f32, &Mover)| b.0.total_cmp(&a.0).then(a.1.entity.cmp(&b.1.entity));
        let n = m.voices as usize;
        if ranked.len() > n {
            if n == 0 {
                ranked.clear();
            } else {
                ranked.select_nth_unstable_by(n - 1, order);
                ranked.truncate(n);
            }
        }
        let chosen: BTreeMap<u64, &Mover> = ranked.into_iter().map(|(_, u)| (u.entity, u)).collect();
        // The hums that end.
        let mut ending = Vec::new();
        for (&e, h) in &self.hums {
            if !chosen.contains_key(&e) {
                ending.push((e, h.voice));
            }
        }
        for (e, voice) in ending {
            self.hums.remove(&e);
            if let Some((_, stopped)) = self.playing.get_mut(&voice)
                && !*stopped
            {
                *stopped = true;
                self.out.push(Command::Stop(Stop { voice, fade: HUM_FADE }));
            }
        }
        // The hums that go on move; the new ones start.
        let m = m.clone();
        for (e, u) in chosen {
            if let Some(h) = self.hums.get_mut(&e) {
                if h.pos != u.pos {
                    h.pos = u.pos;
                    self.out.push(Command::Move(Move {
                        voice: h.voice,
                        pos: u.pos,
                    }));
                }
                continue;
            }
            if self.hum_wait.contains_key(&e) {
                continue;
            }
            let v = (e % m.files.len() as u64) as usize;
            let sound = *self.hum_ids[v].get_or_insert_with(|| host.sound(&m.files[v]));
            let length = host.length(sound);
            if length.is_nan() || length <= 0.0 {
                // Not decoded yet (or missing): tried again next tick.
                continue;
            }
            let gain = gain_of(u);
            let cutoff = if u.under { uw.cutoff } else { 0.0 };
            let voice = self.next();
            // Each unit's loop from its own place in the sound, so the same
            // loop on many units does not sound as one.
            let offset = spread(e) * length;
            self.out.push(Command::Play(Play {
                voice,
                sound,
                bus: BUS_WORLD,
                flags: LOOP,
                pos: u.pos,
                gain: LOOP_START * gain,
                pitch: 1.0,
                priority: m.priority,
                offset,
                near: m.near,
                far: m.far,
                cutoff,
            }));
            self.out.push(Command::Gain(Gain {
                voice,
                gain,
                fade: HUM_FADE_IN,
            }));
            self.playing.insert(voice, (BUS_WORLD, false));
            self.hums.insert(e, Hum { voice, pos: u.pos });
        }
    }

    /// A record's sound: its surface and its delay (a `fresh` record not
    /// yet due waits), then `age` (seconds into the sound's own time line)
    /// through the late rule and the threshold.
    fn consider(&mut self, host: &mut dyn Host, f: &Frame<'_>, w: Want, age: f32, fresh: bool, out: &mut Vec<Start>) {
        let Some(Some(kind)) = self.by_effect.get(w.effect as usize).copied() else {
            return;
        };
        let e = &self.kinds[kind];
        let mut age = age;
        if fresh {
            self.counts[kind].seen += 1;
            if self.surfaces[kind] & w.surface == 0 {
                self.counts[kind].surface += 1;
                return;
            }
            // The age and the delay are sim seconds: real ones at the
            // frame's speed.
            let speed = if f.speed.is_finite() && f.speed > 0.0 {
                f.speed
            } else {
                1.0
            };
            let delay = e.delay / speed;
            age /= speed;
            if age < delay {
                if self.pending.len() == MAX_PENDING {
                    self.pending.remove(0);
                }
                self.pending.push(Pending {
                    wait: delay - age.max(0.0),
                    want: w,
                });
                return;
            }
            age -= delay;
            // Only as late as the feed's delay: from the start, its
            // attack whole.
            if age < LATE_GRACE {
                age = 0.0;
            }
        }
        let d = distance(f.listener.pos, w.pos);
        self.span = Some(self.span.map_or((d, d), |(lo, hi)| (lo.min(d), hi.max(d))));
        let v = w.seed as usize % e.files.len();
        let sound = *self.ids[kind][v].get_or_insert_with(|| host.sound(&e.files[v]));
        let Some(offset) = late_start(age, host.length(sound)) else {
            self.counts[kind].late += 1;
            return;
        };
        let under = w.surface == surface::UNDERWATER;
        let loud = gain(e.level) * self.table.underwater.gain(under) * distance_gain(d, e.near, e.far);
        if loud < gain(self.table.limits.threshold) || loud == 0.0 {
            self.counts[kind].quiet += 1;
            return;
        }
        out.push(Start {
            kind,
            pos: w.pos,
            offset,
            seed: w.seed,
            under,
            loud,
        });
    }

    /// Cluster the frame's starts by kind and cell, then start the loudest
    /// clusters each kind's budget allows.
    fn cull(&mut self, host: &mut dyn Host, starts: Vec<Start>) {
        let cell = self.table.limits.cell;
        // (kind, cell x, cell z, under the water) → its loudest start and
        // the count.
        let mut cells: BTreeMap<(usize, i64, i64, bool), (Start, u32)> = BTreeMap::new();
        for s in starts {
            let key = (
                s.kind,
                (s.pos[0] / cell).floor() as i64,
                (s.pos[2] / cell).floor() as i64,
                s.under,
            );
            match cells.get_mut(&key) {
                Some((best, n)) => {
                    *n += 1;
                    self.counts[s.kind].clustered += 1;
                    if s.loud > best.loud {
                        *best = s;
                    }
                }
                None => {
                    cells.insert(key, (s, 1));
                }
            }
        }
        let raise = self.table.limits.raise;
        let raised = |n: u32| (n as f32).sqrt().min(raise);
        let mut clusters: Vec<(Start, u32)> = cells.into_values().collect();
        // The loudest first (raised by their counts); ties in cell order.
        clusters.sort_by(|a, b| (b.0.loud * raised(b.1)).total_cmp(&(a.0.loud * raised(a.1))));
        for (s, n) in clusters {
            let e = &self.kinds[s.kind];
            let share = s.loud * raised(n) / gain(e.level);
            if !take(&mut self.tokens[s.kind], e.budget, share) {
                self.counts[s.kind].over += 1;
                continue;
            }
            self.counts[s.kind].started += 1;
            let v = s.seed as usize % e.files.len();
            let sound = *self.ids[s.kind][v].get_or_insert_with(|| host.sound(&e.files[v]));
            let uw = &self.table.underwater;
            let gain = gain(e.level) * uw.gain(s.under);
            let cutoff = if s.under { uw.cutoff } else { 0.0 };
            let (near, far, priority) = (e.near, e.far, e.priority);
            let voice = self.next();
            self.out.push(Command::Play(Play {
                voice,
                sound,
                bus: BUS_WORLD,
                pos: s.pos,
                gain: gain * raised(n),
                pitch: 1.0,
                priority,
                offset: s.offset,
                near,
                far,
                cutoff,
                ..Play::default()
            }));
            self.playing.insert(voice, (BUS_WORLD, false));
        }
    }
}

/// A number in [0, 1) that `entity` picks (a fixed hash).
fn spread(entity: u64) -> f32 {
    (entity.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as f32 / (1u64 << 24) as f32
}

fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

/// The sim's speed, measured: sim seconds a real second, from the feed's
/// tick and interpolation over the frames' steps, smoothed over
/// [`SIM_RATE_SMOOTH`], within [`SIM_RATE_MIN`]..[`SIM_RATE_MAX`]. 1 until
/// it has two frames of a feed, and again when the sim's time goes back.
#[derive(Clone, Copy, Debug)]
pub struct SimRate {
    last: Option<f64>,
    rate: f32,
}

impl Default for SimRate {
    fn default() -> Self {
        Self { last: None, rate: 1.0 }
    }
}

impl SimRate {
    /// The frame's step `dt` (real seconds; 0 in a pause), and the sim's
    /// time the frame shows (`None` without a feed): the speed now.
    pub fn step(&mut self, sim: Option<f64>, dt: f32) -> f32 {
        let Some(at) = sim else {
            return self.rate;
        };
        match self.last.replace(at) {
            // Time went back (a new feed): start again from here, at 1.
            Some(last) if at < last => self.rate = 1.0,
            Some(last) if dt > 0.0 => {
                let now = ((at - last) / dt as f64) as f32;
                if now.is_finite() {
                    let rate = self.rate + (now - self.rate) * (dt / SIM_RATE_SMOOTH).min(1.0);
                    self.rate = rate.clamp(SIM_RATE_MIN, SIM_RATE_MAX);
                }
            }
            _ => {}
        }
        self.rate
    }
}

/// [`SimRate`]'s bounds: a stalled sim (its tick held, as in a pause the
/// frames did not see) does not make every effect late.
pub const SIM_RATE_MIN: f32 = 0.1;
pub const SIM_RATE_MAX: f32 = 100.0;

/// The listener for a frame whose camera is at `eye` looking at `focus`
/// (`FrameData`'s), `t` of the way from the eye (0) to the focus (1),
/// facing the focus, up the world's up (the engine squares it).
pub fn listener_at(eye: [f32; 4], focus: [f32; 4], t: f32) -> Listener {
    let d = [focus[0] - eye[0], focus[1] - eye[1], focus[2] - eye[2]];
    Listener {
        pos: [eye[0] + t * d[0], eye[1] + t * d[1], eye[2] + t * d[2]],
        forward: d,
        up: [0.0, 1.0, 0.0],
    }
}

/// A sound `length` seconds long, `age` seconds into its time line: its
/// start offset, or `None` once it is past the sound's end (or the sound
/// is not ready: length 0).
pub fn late_start(age: f32, length: f32) -> Option<f32> {
    let age = age.max(0.0);
    (age < length).then_some(age)
}

thread_local! {
    static PLAYER: RefCell<Option<Player>> = const { RefCell::new(None) };
    static OUT: RefCell<(Batch, Vec<u32>)> = RefCell::default();
}

/// The module's player, made at its first use from the content's table
/// (with none, or a bad one, it plays nothing and says so).
fn with<R>(f: impl FnOnce(&mut Player) -> R) -> R {
    PLAYER.with_borrow_mut(|p| {
        let p = p.get_or_insert_with(|| {
            let table = match ae_render_sdk::content::read(TABLE) {
                Some(bytes) => Table::parse(&bytes).unwrap_or_else(|e| {
                    eprintln!("{e}: no sounds");
                    Table::empty()
                }),
                None => {
                    eprintln!("no {TABLE} in the content: no sounds");
                    Table::empty()
                }
            };
            Player::new(table, crate::fx::catalogue())
        });
        f(p)
    })
}

/// Send what the player made; take the ended handles.
fn send(p: &mut Player) {
    OUT.with_borrow_mut(|(batch, ended)| {
        for c in p.take() {
            batch.push(c);
        }
        batch.submit();
        audio::ended(ended);
        p.ended(ended.drain(..));
    });
}

/// Ask for the table's sounds, so they are decoded by their first use.
pub fn start() {
    with(|p| p.start(&mut Engine));
}

/// Once a frame, from the scene: the frame's sounds, sent.
pub fn frame(f: &Frame<'_>) {
    with(|p| {
        p.frame(&mut Engine, f);
        send(p);
    });
}

/// What the records `wants` add to a battle ([`Player::weight`]).
pub fn weight(wants: &[Want]) -> f32 {
    with(|p| wants.iter().filter_map(|w| p.weight(w)).sum())
}

/// [`Player::report`] every 2 s, to the log (`--audio-debug`).
pub fn report(dt: f32, speed: f32) {
    if let Some(line) = with(|p| p.report(dt, speed, 2.0)) {
        eprintln!("{line}");
    }
}

/// The HUD's sound `name` ([`HUD`]), sent at once.
pub fn hud(name: &str) {
    with(|p| {
        p.hud(&mut Engine, name);
        send(p);
    });
}

/// Once a UI update: take the ended handles.
pub fn update() {
    with(send);
}

#[cfg(test)]
#[path = "sound_tests.rs"]
mod tests;
