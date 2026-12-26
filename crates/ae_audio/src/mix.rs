//! The mixer the device's callback runs: voices into buses, buses into
//! stereo frames, frames through a small FIFO into whatever byte count the
//! device asks for.
//!
//! It runs on SDL's audio thread and never locks or waits. Each module
//! instance's sink talks to it over a [`Link`]: a bounded queue of commands
//! one way, a bounded queue of ended handles the other (`crossbeam-queue`'s
//! `ArrayQueue`, lock-free). New links arrive on the hub's queue; links
//! whose sink was dropped go back on the hub's `retired` queue for the
//! loader thread to free.
//!
//! Flat voices (`FLAT`: UI, music) mix straight into their bus in stereo.
//! A positioned voice is mono (a stereo sound is mixed down) and is heard
//! from its position relative to its instance's listener: a distance gain
//! (1 within the `Play`'s `near`, falling to 0 at its `far`) and air
//! absorption (a one-pole low-pass whose cutoff falls with distance; see
//! [`space`]). Each frame the [`NEAREST`] most audible positioned voices
//! are heard directly: on headphones through `hrtf` (one shared processor,
//! a slot with its own history per voice; [`binaural`]), on speakers panned
//! with equal power. A voice that played out through `hrtf` feeds its slot
//! one more frame of silence for the convolution's tail, outside the
//! ranking. The rest go into the ambisonic field ([`field`]), decoded to 8
//! virtual speakers through `hrtf` or to two cardioids. A voice that moves
//! between the two paths crossfades over one frame; one that comes to
//! `hrtf` from the field fills its slot's history with its last samples.
//! Direction and distance gain ramp across each frame from the last
//! frame's values.
//!
//! A voice reads its sound at its pitch (linear interpolation between
//! samples; at pitch 1 a plain copy) and its gain ramps linearly when a
//! `Gain` fades it. One that starts inside its sound (a loop, whose ends
//! meet at any level, or an `offset`) rises from silence over
//! [`START_RISE`], as its first sample would else be a step, heard as a
//! click; a one-shot played from its start keeps its attack whole. Each
//! instance has its own state of the three buses (gain, its fade, pause),
//! so a reload's two instances do not share a pause: a voice is multiplied
//! by its instance's bus gain, and a voice on a paused bus stands still
//! once the pause has faded in (a stopped one ends at once). The buses are
//! then summed, limited and soft-clipped ([`limit`](crate::limit)), at the
//! user's volumes and the master volume
//! ([`Audio::set_volume`](crate::Audio::set_volume)), which come after the
//! limiter's gain on the effects.
//!
//! The pool holds [`VOICES`] voices that play, plus [`SPARE`] that only
//! fade out (stopped, replaced, stolen). A `Play` with the voice limit
//! reached steals the playing voice with the lowest priority times
//! audibility, if that is below its own, with a [`STEAL_FADE`] fade;
//! otherwise it is dropped. With a clock ([`Mixer::set_clock`], which the
//! device sets), a frame that took more than half its period lowers the
//! limit and steals down to it; a second of frames under budget raises it
//! again. Mixing a frame allocates and frees nothing (`tests/alloc.rs`).
//!
//! Music is no voice: each playlist playing is a deck ([`Deck`]), a ring
//! the music thread fills ([`music`](crate::music)), copied into the
//! `MUSIC` bus a frame at a time. A deck counts against no limit and is
//! never stolen. On a change the old deck fades out while the new one fades
//! in, at constant power; a paused `MUSIC` bus holds the decks where they
//! are, and so does the end of an instance's frames ([`Op::EndAll`]) until
//! its next command.

use crate::binaural::{self, Binaural};
use crate::decode::Sound;
use crate::field::{self, Field};
use crate::limit::Limiter;
use crate::music::{Cue, Popped, Ring};
use crate::space::{self, Head, Reach, V3};
use crate::timing::{Load, Recorder};
use crate::{BUSES, FRAME, RATE, VOICES};
use crossbeam_queue::ArrayQueue;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::Duration;

/// A Play on a handle still playing fades the old voice over this long.
pub const REPLACE_FADE: f32 = 0.005;
/// A dropped sink fades its voices over this long.
pub const CLOSE_FADE: f32 = 0.05;
/// A stolen voice fades over this long.
pub const STEAL_FADE: f32 = 0.005;
/// A voice that starts inside its sound rises over this long.
pub const START_RISE: f32 = 0.01;
/// [`START_RISE`] in samples. A voice's first frame holds it whole.
const RISE: usize = (START_RISE * RATE as f32) as usize;
const _: () = assert!(RISE <= FRAME);
/// A bus's pause and resume fade over at least this long.
pub const PAUSE_FADE: f32 = 0.005;
/// The decks: each instance's music, and what fades out under it.
pub const DECKS: usize = 8;
/// A deck fades at least this long (a mix frame), so it does not click.
const DECK_FADE: f32 = FRAME as f32 / RATE as f32;
/// Music held by [`Op::EndAll`] comes back over this long.
const HOLD_FADE: f32 = 0.5;
/// Changes of music that may wait for the mixer.
const CUES: usize = 64;
/// Pool places beyond [`VOICES`] for voices that only fade out.
pub const SPARE: usize = 64;
/// The pool.
pub const POOL: usize = VOICES + SPARE;
/// The bus the decks play on.
const MUSIC: usize = ae_render_abi::module::audio::BUS_MUSIC as usize;
/// The voice limit under load goes no lower.
pub const MIN_LIMIT: usize = 32;
/// What a second under budget raises the limit by.
pub const LIMIT_STEP: usize = VOICES / 8;
/// Frames in a second (rounded up): under budget this long, the limit
/// rises.
pub const CALM_FRAMES: u32 = (RATE as usize).div_ceil(FRAME) as u32;
/// A pitch is clamped to this range (0 or less, or not finite, is 1).
pub const PITCH_MIN: f32 = 1.0 / 16.0;
pub const PITCH_MAX: f32 = 16.0;
/// Instances the mixer keeps a listener and buses for: those alive and
/// those whose voices still fade out.
const INSTS: usize = 2 * LINKS;
/// Commands a link holds (whole batches, so the sink drops `Play`s only
/// when the audio thread falls this far behind).
pub const COMMANDS: usize = 4096;
/// The most module instances at once (a reload has two).
pub const LINKS: usize = 16;
/// The positioned voices heard each frame, the most audible.
pub const NEAREST: usize = 64;
/// `hrtf` slots: the [`NEAREST`] heard, and as many voices that played
/// out last frame and carry their convolution's tail (a tail is not
/// ranked, so it never takes a place among the nearest).
const SLOTS: usize = 2 * NEAREST;

/// One command as the audio thread takes it: the sink resolved the sound.
pub(crate) enum Op {
    Play {
        handle: u32,
        sound: Arc<Sound>,
        bus: u32,
        looped: bool,
        /// A stereo sound played with a position: mixed down to mono.
        mono: bool,
        gain: f32,
        /// In [`PITCH_MIN`, `PITCH_MAX`].
        pitch: f32,
        /// 0 or more, finite.
        priority: f32,
        offset: f32,
        /// Where it plays from (`None`: `FLAT`).
        place: Option<Place>,
    },
    Stop {
        handle: u32,
        fade: f32,
    },
    /// Take the voice from its handle (its end is not reported) and fade
    /// it out over [`REPLACE_FADE`], as a `Play` of the handle would: the
    /// `Play` was dropped (the sink's queue was full).
    Detach {
        handle: u32,
    },
    /// Ramp a voice's gain to `gain` over `fade` seconds.
    Gain {
        handle: u32,
        gain: f32,
        fade: f32,
    },
    Pitch {
        handle: u32,
        pitch: f32,
    },
    /// The instance's bus `bus` (below [`BUSES`]).
    Bus {
        bus: usize,
        gain: f32,
        fade: f32,
        paused: bool,
    },
    /// Every voice of the instance (a trap, or its frames stopped); its
    /// music is held until its next command.
    EndAll {
        fade: f32,
    },
    /// The instance's listener.
    Listener(Head),
    Move {
        handle: u32,
        pos: V3,
    },
}

/// A positioned voice's place: world metres, and how far it carries.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Place {
    pub pos: V3,
    pub reach: Reach,
    /// The `Play`'s own low-pass coefficient
    /// ([`space::cutoff_coefficient`]; 1: none).
    pub lowpass: f32,
}

/// One module instance's queues.
pub(crate) struct Link {
    pub generation: u64,
    pub commands: ArrayQueue<Op>,
    pub ended: ArrayQueue<u32>,
    /// The sink was dropped: its voices fade out, the link is retired.
    pub closed: AtomicBool,
}

impl Link {
    pub fn new(generation: u64) -> Self {
        Self {
            generation,
            commands: ArrayQueue::new(COMMANDS),
            ended: ArrayQueue::new(COMMANDS + POOL),
            closed: AtomicBool::new(false),
        }
    }
}

/// The counters the mixer keeps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Mix frames rendered.
    pub frames: u64,
    /// `Play`s dropped: the voice limit reached and nothing quieter to
    /// steal, or the command queue full.
    pub dropped: u64,
    /// Voices stolen: by a `Play` with the limit reached, or by the limit
    /// lowered under load.
    pub stolen: u64,
    /// Frames whose mix took longer than the sound they make (with a
    /// clock: [`Mixer::set_clock`]).
    pub underruns: u64,
    /// Frames that took more than half their period (with a clock).
    pub over_budget: u64,
    /// The voice limit now, and the voices playing (fading ones not
    /// counted), at the last frame.
    pub limit: u64,
    pub voices: u64,
    /// Frames that panicked (rendered as silence; positioned voices are
    /// panned from then on).
    pub panics: u64,
    /// Ended handles that found no room to be reported.
    pub lost: u64,
    /// `Stop`s, `Gain`s and `Pitch`es a sink dropped: the queue stayed
    /// full and its carry was full too (`Carry` in `lib.rs`).
    pub unsent: u64,
    /// Frames the music thread had no samples ready for (silence).
    pub starved: u64,
}

/// The `hrtf` processor, its slots and the field's speakers' histories,
/// built on the loader thread.
pub(crate) struct Spatial {
    binaural: Binaural,
    slots: Vec<Slot>,
    /// Per bus, each virtual speaker's convolution history.
    speakers: Vec<Vec<f32>>,
}

impl Spatial {
    pub fn new(binaural: Binaural) -> Self {
        let slots = (0..SLOTS)
            .map(|_| Slot {
                history: binaural.history(),
                owner: None,
                keep: false,
                taken: false,
            })
            .collect();
        let speakers = (0..BUSES * field::SPEAKERS).map(|_| binaural.history()).collect();
        Self {
            binaural,
            slots,
            speakers,
        }
    }
}

/// One `hrtf` voice's state.
struct Slot {
    history: Vec<f32>,
    /// The voice (index, serial) it convolves.
    owner: Option<(usize, u64)>,
    keep: bool,
    /// Taken this frame, its history cleared: a voice that was playing
    /// fills it from its last samples ([`Voice::read_back`]).
    taken: bool,
}

/// What the render side and the audio thread share besides the links.
pub(crate) struct Hub {
    pub links: ArrayQueue<Arc<Link>>,
    pub retired: ArrayQueue<Arc<Link>>,
    /// The music thread's changes.
    pub music: ArrayQueue<Cue>,
    /// The loader's `hrtf` processor, handed over once.
    pub spatial: ArrayQueue<Box<Spatial>>,
    /// Pan positioned voices (speakers) rather than `hrtf` (headphones).
    pub speakers: AtomicBool,
    /// The user's volume of each bus, then the master volume (`f32`
    /// bits).
    pub volumes: [AtomicU32; BUSES + 1],
    pub frames: AtomicU64,
    pub dropped: AtomicU64,
    pub stolen: AtomicU64,
    pub underruns: AtomicU64,
    pub over_budget: AtomicU64,
    pub limit: AtomicU64,
    pub voices: AtomicU64,
    pub panics: AtomicU64,
    pub lost: AtomicU64,
    pub unsent: AtomicU64,
    pub starved: AtomicU64,
    /// The frames' times (with a clock).
    pub timing: Recorder,
}

impl Hub {
    pub fn new() -> Self {
        Self {
            links: ArrayQueue::new(LINKS),
            retired: ArrayQueue::new(LINKS),
            music: ArrayQueue::new(CUES),
            spatial: ArrayQueue::new(1),
            speakers: AtomicBool::new(false),
            volumes: std::array::from_fn(|_| AtomicU32::new(1.0f32.to_bits())),
            frames: AtomicU64::new(0),
            dropped: AtomicU64::new(0),
            stolen: AtomicU64::new(0),
            underruns: AtomicU64::new(0),
            over_budget: AtomicU64::new(0),
            limit: AtomicU64::new(VOICES as u64),
            voices: AtomicU64::new(0),
            panics: AtomicU64::new(0),
            lost: AtomicU64::new(0),
            unsent: AtomicU64::new(0),
            starved: AtomicU64::new(0),
            timing: Recorder::new(),
        }
    }

    /// The user's volume of `bus`, or of `abi::MASTER` (`Audio::set_volume`).
    pub fn set_volume(&self, bus: u32, volume: f32) {
        if let Some(v) = self.volumes.get(bus as usize)
            && volume.is_finite()
        {
            v.store(volume.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
        }
    }

    pub fn volume(&self, bus: u32) -> f32 {
        let v = self.volumes.get(bus as usize);
        v.map_or(1.0, |v| f32::from_bits(v.load(Ordering::Relaxed)))
    }

    /// Free the links the audio thread retired (off the audio thread).
    pub fn sweep(&self) {
        while self.retired.pop().is_some() {}
    }

    /// Build the `hrtf` processor and hand it to the audio thread (the
    /// loader thread, once).
    pub fn give_spatial(&self) {
        let _ = self.spatial.push(Box::new(Spatial::new(binaural::load())));
    }

    pub fn stats(&self) -> Stats {
        Stats {
            frames: self.frames.load(Ordering::Relaxed),
            dropped: self.dropped.load(Ordering::Relaxed),
            stolen: self.stolen.load(Ordering::Relaxed),
            underruns: self.underruns.load(Ordering::Relaxed),
            over_budget: self.over_budget.load(Ordering::Relaxed),
            limit: self.limit.load(Ordering::Relaxed),
            voices: self.voices.load(Ordering::Relaxed),
            panics: self.panics.load(Ordering::Relaxed),
            lost: self.lost.load(Ordering::Relaxed),
            unsent: self.unsent.load(Ordering::Relaxed),
            starved: self.starved.load(Ordering::Relaxed),
        }
    }
}

/// The share of itself a voice that starts inside its sound plays at sample
/// `i` of its first frame: a smooth step from 0 to 1 over [`RISE`].
#[inline]
fn rise(i: usize) -> f32 {
    let t = (i as f32 / RISE as f32).min(1.0);
    t * t * (3.0 - 2.0 * t)
}

/// No slot.
const NO_SLOT: usize = usize::MAX;

/// Seconds as a whole number of samples (0 for 0 or less).
fn samples(seconds: f32) -> u32 {
    (seconds.max(0.0) * RATE as f32).round().min(u32::MAX as f32) as u32
}

/// Sound frame `j` as (left, right): a mono sound on both sides, a stereo
/// one mixed down to `(l + r) / 2` when `mono`.
#[inline]
fn frame_of(sound: &Sound, j: usize, mono: bool) -> (f32, f32) {
    match sound.channels {
        1 => (sound.samples[j], sound.samples[j]),
        _ if mono => {
            let m = (sound.samples[2 * j] + sound.samples[2 * j + 1]) * 0.5;
            (m, m)
        }
        _ => (sound.samples[2 * j], sound.samples[2 * j + 1]),
    }
}

#[derive(Default)]
struct Voice {
    /// The instance's generation; 0: the voice is free.
    generation: u64,
    /// The module's handle; 0: detached (replaced, stolen or its sink
    /// dropped), so its end is reported to no one.
    handle: u32,
    /// Tells a reused voice from the one a slot convolved.
    serial: u64,
    sound: Option<Arc<Sound>>,
    /// The play position: sample frame `at`, `frac` of the way to the next.
    at: usize,
    frac: f32,
    /// Sample frames the position moves per output sample.
    pitch: f32,
    looped: bool,
    /// Mix a stereo sound down to mono, `(l + r) / 2`.
    mono: bool,
    gain: f32,
    /// A `Gain` fade: the target, the step per sample, the samples left.
    gain_to: f32,
    gain_step: f32,
    gain_left: u32,
    /// The module's priority (stealing takes the lowest priority times
    /// audibility).
    priority: f32,
    bus: usize,
    /// This frame's bus curve ([`Mixer::curves`]).
    lane: usize,
    /// The fade's envelope, and what it loses each sample (0: no fade).
    env: f32,
    fall: f32,
    /// Positioned (not `FLAT`): where, and how far it carries.
    spatial: bool,
    pos: V3,
    reach: Reach,
    /// The `Play`'s own low-pass coefficient (1: none); the air's and this,
    /// whichever cuts lower, filter the voice.
    lowpass: f32,
    /// The air's low-pass state.
    air: f32,
    /// Last frame's direction (in the listener's frame) and distance gain:
    /// this frame ramps from them.
    dir: V3,
    distance_gain: f32,
    /// Not mixed yet: it starts at its place, no ramp.
    fresh: bool,
    /// Heard directly last frame (one of the nearest; otherwise in the
    /// field), and through `hrtf`.
    heard: bool,
    convolved: bool,
    slot: usize,
    /// It played out through `hrtf`: one more frame of silence through its
    /// slot carries the convolution's tail, then it ends.
    tail: bool,
    /// Its entry in [`Mixer::ranks`] (0: none).
    rank: u64,
}

impl Voice {
    fn fade(&mut self, seconds: f32) {
        let samples = (seconds.max(0.0) * RATE as f32).max(1.0);
        self.fall = self.fall.max(self.env / samples);
    }

    /// Fading out (stopped, replaced, stolen, its sink dropped): it does
    /// not count against the voice limit.
    fn released(&self) -> bool {
        self.fall > 0.0
    }

    /// Playing and not fading out: it counts against the voice limit.
    fn live(&self) -> bool {
        self.generation != 0 && !self.released()
    }

    /// Ramp the gain to `gain` over `seconds`.
    fn ramp_gain(&mut self, gain: f32, seconds: f32) {
        let n = samples(seconds);
        if n == 0 {
            self.gain = gain;
            self.gain_left = 0;
        } else {
            self.gain_to = gain;
            self.gain_step = (gain - self.gain) / n as f32;
            self.gain_left = n;
        }
    }

    /// The sample frame at the play position, linearly between the two
    /// around it (past the last, silence unless it loops). The caller
    /// checked `frames > 0`.
    #[inline]
    fn current(&self, sound: &Sound, frames: usize, mono: bool) -> (f32, f32) {
        let a = frame_of(sound, self.at, mono);
        if self.frac == 0.0 {
            return a;
        }
        let b = if self.at + 1 < frames {
            frame_of(sound, self.at + 1, mono)
        } else if self.looped {
            frame_of(sound, 0, mono)
        } else {
            (0.0, 0.0)
        };
        (a.0 + (b.0 - a.0) * self.frac, a.1 + (b.1 - a.1) * self.frac)
    }

    /// Its first frame, begun inside its sound: it rises ([`rise`]).
    fn rises(&self) -> bool {
        self.fresh && (self.looped || self.at > 0)
    }

    /// Past one output sample: the gain's ramp, the fade, the position;
    /// whether the voice ended (faded out or played out).
    #[inline]
    fn advance(&mut self, frames: usize) -> bool {
        if self.gain_left > 0 {
            self.gain_left -= 1;
            // From the target back, so the ramp does not drift.
            self.gain = self.gain_to - self.gain_step * self.gain_left as f32;
        }
        if self.fall > 0.0 {
            self.env -= self.fall;
            if self.env <= 0.0 {
                return true;
            }
        }
        // At pitch 1 from a whole position: 1.0, one frame on, `frac` 0.
        self.frac += self.pitch;
        let whole = self.frac as usize;
        self.at += whole;
        self.frac -= whole as f32;
        if self.at >= frames {
            if !self.looped {
                return true;
            }
            self.at %= frames;
        }
        false
    }

    /// The `out.len()` mono samples before the play position (stepping
    /// back at its pitch), times its gain, envelope and bus `level` (zeros
    /// before the start, unless it loops), low-passed by air coefficient
    /// `a` from rest.
    fn read_back(&self, out: &mut [f32], a: f32, level: f32) {
        out.fill(0.0);
        let Some(sound) = self.sound.as_deref() else { return };
        let frames = sound.frames();
        if frames == 0 {
            return;
        }
        let n = out.len();
        let here = self.at as f64 + self.frac as f64;
        for (i, o) in out.iter_mut().enumerate() {
            let mut p = here - (n - i) as f64 * self.pitch as f64;
            if p < 0.0 {
                if !self.looped {
                    continue;
                }
                p = p.rem_euclid(frames as f64);
            }
            let j = (p as usize).min(frames - 1);
            let f = (p - j as f64) as f32;
            let s0 = frame_of(sound, j, true).0;
            let s = if f == 0.0 {
                s0
            } else {
                let s1 = if j + 1 < frames {
                    frame_of(sound, j + 1, true).0
                } else if self.looped {
                    frame_of(sound, 0, true).0
                } else {
                    0.0
                };
                s0 + (s1 - s0) * f
            };
            *o = s * self.gain * self.env * level;
        }
        if a < 1.0 {
            let mut y = 0.0;
            for s in out {
                y += a * (*s - y);
                *s = y;
            }
        }
    }

    /// The next frame of a positioned voice: mono samples times its gain,
    /// envelope and bus `curve`, zeros past its end; whether it ended.
    fn read_mono(&mut self, out: &mut [f32], curve: &[f32]) -> bool {
        let Some(sound) = self.sound.clone() else {
            out.fill(0.0);
            return true;
        };
        let frames = sound.frames();
        if frames == 0 {
            out.fill(0.0);
            return true;
        }
        let rises = self.rises();
        for i in 0..out.len() {
            let mut s = self.current(&sound, frames, true).0;
            if rises {
                s *= rise(i);
            }
            out[i] = s * self.gain * self.env * curve[i];
            if self.advance(frames) {
                out[i + 1..].fill(0.0);
                return true;
            }
        }
        false
    }
}

/// One instance's state of a bus: its gain and the gain's fade, its pause
/// and the pause's fade.
#[derive(Clone, Copy, Debug)]
struct BusState {
    gain: f32,
    to: f32,
    step: f32,
    left: u32,
    /// 1 playing, 0 paused; `pause_step` moves it per sample.
    pause: f32,
    pause_step: f32,
    paused: bool,
}

impl Default for BusState {
    fn default() -> Self {
        Self {
            gain: 1.0,
            to: 1.0,
            step: 0.0,
            left: 0,
            pause: 1.0,
            pause_step: 0.0,
            paused: false,
        }
    }
}

impl BusState {
    /// A `Bus` command: the gain ramps to `gain` over `fade`; a change of
    /// `paused` fades over `fade`, at least [`PAUSE_FADE`].
    fn set(&mut self, gain: f32, fade: f32, paused: bool) {
        let n = samples(fade);
        if n == 0 {
            self.gain = gain;
            self.left = 0;
        } else {
            self.to = gain;
            self.step = (gain - self.gain) / n as f32;
            self.left = n;
        }
        if paused != self.paused {
            self.paused = paused;
            let n = samples(fade.max(PAUSE_FADE)).max(1) as f32;
            self.pause_step = if paused { -1.0 / n } else { 1.0 / n };
        }
    }

    /// Paused, and the pause has faded in: its voices stand still.
    fn frozen(&self) -> bool {
        self.paused && self.pause <= 0.0
    }

    /// The gain now.
    fn level(&self) -> f32 {
        self.gain * self.pause
    }

    /// This frame's gain per sample into `out`, the state stepped past it.
    fn curve(&mut self, out: &mut [f32]) {
        for o in out {
            *o = self.gain * self.pause;
            if self.left > 0 {
                self.left -= 1;
                self.gain = self.to - self.step * self.left as f32;
            }
            if self.pause_step != 0.0 {
                self.pause = (self.pause + self.pause_step).clamp(0.0, 1.0);
                if self.pause == 0.0 || self.pause == 1.0 {
                    self.pause_step = 0.0;
                }
            }
        }
    }
}

/// A playlist playing: its ring, and where its fade is.
struct Deck {
    generation: u64,
    ring: Arc<Ring>,
    /// 0 silent to 1 whole, and what it moves by each frame (below 0: the
    /// deck goes once it is silent).
    level: f32,
    step: f32,
}

impl Deck {
    /// [`Deck::level`]'s change a frame for a fade of `seconds`.
    fn step(seconds: f32) -> f32 {
        DECK_FADE / seconds.max(DECK_FADE)
    }

    /// Fade out over `seconds` (sooner if it already fades faster).
    fn release(&mut self, seconds: f32) {
        // At level 0 (it had not begun to fade in) it still goes.
        self.step = self.step.min(-Self::step(seconds) * self.level.max(f32::EPSILON));
    }

    fn released(&self) -> bool {
        self.step < 0.0
    }

    /// The gain at the level: a quarter sine, so one deck fading out as
    /// another fades in keeps their power.
    fn gain(&self) -> f32 {
        (self.level * std::f32::consts::FRAC_PI_2).sin()
    }
}

/// What the mixer keeps per module instance: its listener and its buses.
#[derive(Clone, Copy)]
struct Inst {
    generation: u64,
    head: Head,
    buses: [BusState; BUSES],
    /// The engine's own pause of its music ([`Op::EndAll`]).
    hold: BusState,
}

impl Inst {
    fn new(generation: u64) -> Self {
        Self {
            generation,
            head: Head::default(),
            buses: [BusState::default(); BUSES],
            hold: BusState::default(),
        }
    }
}

/// The bus curve of a voice with no instance state: all ones.
const ONES: usize = INSTS * BUSES;

/// Advances an injected clock: the time since some fixed start.
pub type Clock = Box<dyn FnMut() -> Duration + Send>;

/// The mixer: owned by the device's callback (or a test).
pub struct Mixer {
    hub: Arc<Hub>,
    links: Vec<Arc<Link>>,
    /// Each instance's listener and buses.
    insts: Vec<Inst>,
    voices: Vec<Voice>,
    decks: Vec<Deck>,
    /// A deck's frame.
    music: Vec<f32>,
    /// What the effects reach at the user's full volume ([`Limiter::process`]).
    full: Vec<f32>,
    /// Ended handles no link had room for, by generation.
    pending: Vec<(u64, u32)>,
    /// Per bus, a stereo frame.
    buses: Vec<f32>,
    /// This frame's gain per sample of each instance's buses (`insts`'
    /// order, [`BUSES`] each), then a curve of ones ([`ONES`]).
    curves: Vec<f32>,
    /// Each instance's bus was standing still (paused) at the frame's start.
    frozen: [[bool; BUSES]; INSTS],
    /// Each instance's [`Inst::hold`] at the frame's start and end.
    holds: [(f32, f32); INSTS],
    /// The user's volumes and the master volume the last frame ended on.
    volumes: [f32; BUSES + 1],
    /// The FIFO: one mixed frame and how much of it was handed out.
    frame: Vec<f32>,
    read: usize,
    /// The `hrtf` processor, once the loader handed it over.
    spatial: Option<Box<Spatial>>,
    /// A frame panicked: `hrtf` is not used again (its buffers may be
    /// left taken); positioned voices are panned.
    broken: bool,
    /// Positioned voices by audibility, and one voice's mono frame and
    /// `hrtf` output.
    order: Vec<(f32, usize)>,
    source: Vec<f32>,
    out: Vec<(f32, f32)>,
    /// The voices past the nearest.
    field: Field,
    serial: u64,
    limiter: Limiter,
    limiting: bool,
    /// The voices that may play (fading ones not counted), and the frames
    /// under budget since the last change.
    limit: usize,
    calm: u32,
    clock: Option<Clock>,
    /// What this frame mixes, for its timing.
    load: Load,
    /// The voices counting against the limit ([`Voice::live`]), kept as
    /// they change.
    live: usize,
    /// The live voices by score, lowest first (ties: the lowest place),
    /// built at the first steal of a drain and kept in order as `Play`s,
    /// `Move`s and `Gain`s change one voice: (score, place, stamp). An
    /// entry whose stamp is not its voice's [`Voice::rank`], or whose voice
    /// is no longer live, is stale and skipped. `ranked` is false when it
    /// must be rebuilt (a new frame, a `Listener` or `Bus`); `rank_at` is
    /// its first entry not known to be stale.
    ranks: Vec<(f32, usize, u64)>,
    ranked: bool,
    rank_at: usize,
    stamp: u64,
}

impl Mixer {
    pub(crate) fn new(hub: Arc<Hub>) -> Self {
        Self {
            hub,
            links: Vec::with_capacity(LINKS),
            insts: Vec::with_capacity(INSTS),
            voices: (0..POOL).map(|_| Voice::default()).collect(),
            decks: Vec::with_capacity(DECKS),
            music: vec![0.0; FRAME * 2],
            full: vec![0.0; FRAME * 2],
            pending: Vec::with_capacity(POOL),
            buses: vec![0.0; BUSES * FRAME * 2],
            curves: vec![1.0; (INSTS * BUSES + 1) * FRAME],
            frozen: [[false; BUSES]; INSTS],
            holds: [(1.0, 1.0); INSTS],
            volumes: [1.0; BUSES + 1],
            frame: vec![0.0; FRAME * 2],
            read: FRAME * 2,
            spatial: None,
            broken: false,
            order: Vec::with_capacity(POOL),
            source: vec![0.0; FRAME],
            out: vec![(0.0, 0.0); FRAME],
            field: Field::new(),
            serial: 0,
            limiter: Limiter::new(),
            limiting: true,
            limit: VOICES,
            calm: 0,
            clock: None,
            load: Load::default(),
            live: 0,
            ranks: Vec::with_capacity(2 * POOL),
            ranked: false,
            rank_at: 0,
            stamp: 0,
        }
    }

    /// Time each frame with `clock` (the time since a fixed start): a
    /// frame over half its period lowers the voice limit, and one over its
    /// whole period counts an underrun (whatever sizes the device asks
    /// for, mixing falls behind playing by that frame). The
    /// device sets the wall clock; with none (an offline render, the
    /// default) nothing is timed and the limit stays at [`VOICES`].
    pub fn set_clock(&mut self, clock: Option<Clock>) {
        self.clock = clock;
    }

    /// Whether the limiter runs (the default). Without it the sum is only
    /// clamped to ±1 and comes out with no delay: for offline renders that
    /// check a voice's samples one by one.
    pub fn set_limiter(&mut self, on: bool) {
        self.limiting = on;
    }

    /// The voice limit now.
    pub fn limit(&self) -> usize {
        self.limit
    }

    /// Fill `out` with interleaved stereo samples at [`RATE`], mixing
    /// whole frames as needed.
    pub fn render(&mut self, out: &mut [f32]) {
        let mut done = 0;
        while done < out.len() {
            if self.read == self.frame.len() {
                let begun = self.now();
                self.load = Load::default();
                let mixed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.mix_frame()));
                if mixed.is_err() {
                    self.frame.fill(0.0);
                    self.limiter.reset();
                    self.broken = true;
                    self.hub.panics.fetch_add(1, Ordering::Relaxed);
                    // The count may have stopped halfway through a change.
                    self.live = self.count_live();
                }
                debug_assert_eq!(self.live, self.count_live(), "the live count drifted");
                self.hub.frames.fetch_add(1, Ordering::Relaxed);
                self.read = 0;
                if let (Some(begun), Some(now)) = (begun, self.now()) {
                    let took = now.saturating_sub(begun);
                    self.hub.timing.add(took, self.load);
                    self.budget(took);
                }
            }
            let n = (out.len() - done).min(self.frame.len() - self.read);
            out[done..done + n].copy_from_slice(&self.frame[self.read..self.read + n]);
            done += n;
            self.read += n;
        }
    }

    fn now(&mut self) -> Option<Duration> {
        self.clock.as_mut().map(|c| c())
    }

    /// A frame took `took`: over its period, an underrun. Over half its
    /// period, with more than [`MIN_LIMIT`] voices playing, the limit falls
    /// by an eighth of them (to [`MIN_LIMIT`]) and the quietest go (with
    /// fewer, the voices are not the load, and the limit stays); after
    /// [`CALM_FRAMES`] under it, the limit rises by [`LIMIT_STEP`].
    fn budget(&mut self, took: Duration) {
        let period = Duration::from_secs_f64(FRAME as f64 / RATE as f64);
        if took > period {
            self.hub.underruns.fetch_add(1, Ordering::Relaxed);
        }
        if took > period / 2 {
            self.hub.over_budget.fetch_add(1, Ordering::Relaxed);
            self.calm = 0;
            // The frame played on: every score may have changed.
            self.ranked = false;
            let live = self.live;
            if live > MIN_LIMIT {
                self.limit = self.limit.min(live - (live / 8).max(1)).max(MIN_LIMIT);
            }
            while self.live > self.limit {
                let Some((k, _)) = self.quietest() else { break };
                self.steal(k);
            }
        } else if self.limit < VOICES {
            self.calm += 1;
            if self.calm >= CALM_FRAMES {
                self.calm = 0;
                self.limit = (self.limit + LIMIT_STEP).min(VOICES);
            }
        }
        self.hub.limit.store(self.limit as u64, Ordering::Relaxed);
    }

    /// Voices playing (fading ones included).
    pub fn playing(&self) -> usize {
        self.voices.iter().filter(|v| v.generation != 0).count()
    }

    /// Voices that count against the limit, counted ([`Mixer::live`] is
    /// kept as they change).
    fn count_live(&self) -> usize {
        self.voices.iter().filter(|v| v.live()).count()
    }

    /// Whether positioned voices can go through `hrtf`: the loader has
    /// handed the processor over (taken here if it waits) and no frame has
    /// panicked.
    pub fn binaural(&mut self) -> bool {
        self.take_spatial();
        self.spatial.is_some() && !self.broken
    }

    fn take_spatial(&mut self) {
        if self.spatial.is_none() {
            self.spatial = self.hub.spatial.pop();
        }
    }

    fn mix_frame(&mut self) {
        // Time has passed: gains, fades and bus levels moved on.
        self.ranked = false;
        self.take_links();
        self.take_spatial();
        self.flush_pending();
        for k in 0..self.links.len() {
            let link = Arc::clone(&self.links[k]);
            // The fade of an `EndAll` with no command after it.
            let mut hold = None;
            while let Some(op) = link.commands.pop() {
                hold = Some(match op {
                    Op::EndAll { fade } => Some(fade),
                    _ => None,
                });
                self.apply(link.generation, op);
            }
            if let Some(hold) = hold
                && let Some(i) = self.insts.iter_mut().find(|i| i.generation == link.generation)
            {
                i.hold.set(1.0, hold.unwrap_or(HOLD_FADE), hold.is_some());
            }
        }
        self.take_music();
        self.bus_curves();
        self.buses.fill(0.0);
        for k in 0..self.voices.len() {
            let v = &self.voices[k];
            if v.generation == 0 || v.spatial {
                continue;
            }
            if self.stands(k) {
                if self.voices[k].released() {
                    self.end(k);
                }
                continue;
            }
            if self.mix_flat(k) {
                self.end(k);
            }
        }
        self.mix_positioned();
        self.mix_music();
        self.hub.voices.store(self.live as u64, Ordering::Relaxed);
        self.hub.limit.store(self.limit as u64, Ordering::Relaxed);
        // The user's volumes, ramped across the frame from where the last
        // frame ended: the effects' and the master's after the limiter, so
        // half the volume is half as loud however full the mix is.
        let to: [f32; BUSES + 1] = std::array::from_fn(|i| {
            let v = f32::from_bits(self.hub.volumes[i].load(Ordering::Relaxed));
            if v.is_finite() { v.clamp(0.0, 1.0) } else { 1.0 }
        });
        let from = std::mem::replace(&mut self.volumes, to);
        let ramp = |b: usize| {
            let (f, t) = (from[b], to[b]);
            move |i: usize| {
                if f == t {
                    f
                } else {
                    f + (t - f) * ((i + 1) as f32 / FRAME as f32)
                }
            }
        };
        self.frame.fill(0.0);
        self.full.fill(0.0);
        self.music.fill(0.0);
        for (b, bus) in self.buses.as_chunks::<{ FRAME * 2 }>().0.iter().enumerate() {
            let volume = ramp(b);
            let bus = bus.as_chunks::<2>().0.iter().enumerate();
            // The music apart: the limiter turns the effects down, not it.
            if b == MUSIC {
                for (out, (i, s)) in self.music.as_chunks_mut::<2>().0.iter_mut().zip(bus) {
                    let g = volume(i);
                    out[0] += s[0] * g;
                    out[1] += s[1] * g;
                }
                continue;
            }
            let outs = self.frame.as_chunks_mut::<2>().0.iter_mut();
            let fulls = self.full.as_chunks_mut::<2>().0.iter_mut();
            for ((out, full), (i, s)) in outs.zip(fulls).zip(bus) {
                let g = volume(i);
                out[0] += s[0] * g;
                out[1] += s[1] * g;
                full[0] += s[0].abs();
                full[1] += s[1].abs();
            }
        }
        if self.limiting {
            self.limiter.process(&mut self.frame, &self.full, &self.music);
        } else {
            // The sink refuses non-finite gains; a NaN that gets here
            // anyway is silenced, not handed to the device.
            for (s, m) in self.frame.iter_mut().zip(&self.music) {
                let x = *s + m;
                *s = if x.is_finite() { x.clamp(-1.0, 1.0) } else { 0.0 };
            }
        }
        let master = ramp(BUSES);
        for (i, s) in self.frame.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let g = master(i);
            s[0] *= g;
            s[1] *= g;
        }
    }

    /// Each instance's bus curves for this frame, and which buses stand
    /// still; each voice's lane.
    fn bus_curves(&mut self) {
        for (i, inst) in self.insts.iter_mut().enumerate() {
            for (b, bus) in inst.buses.iter_mut().enumerate() {
                self.frozen[i][b] = bus.frozen();
                let lane = i * BUSES + b;
                bus.curve(&mut self.curves[lane * FRAME..(lane + 1) * FRAME]);
            }
            let from = inst.hold.level();
            inst.hold.curve(&mut self.music);
            self.holds[i] = (from, inst.hold.level());
        }
        for v in &mut self.voices {
            if v.generation != 0 {
                v.lane = self
                    .insts
                    .iter()
                    .position(|i| i.generation == v.generation)
                    .map_or(ONES, |i| i * BUSES + v.bus);
            }
        }
    }

    /// The music thread's changes: what the instance played fades out, the
    /// new deck in.
    fn take_music(&mut self) {
        while let Some(cue) = self.hub.music.pop() {
            for d in &mut self.decks {
                if d.generation == cue.generation {
                    d.release(cue.fade_out);
                }
            }
            // An instance that is gone plays nothing new.
            let alive = self.links.iter().any(|l| l.generation == cue.generation);
            let Some(ring) = cue.ring.filter(|_| alive) else {
                continue;
            };
            if self.decks.len() == DECKS {
                // The one nearest its end makes room.
                let k = (0..DECKS).min_by(|&a, &b| {
                    let key = |k: usize| (!self.decks[k].released(), self.decks[k].level);
                    let (a, b) = (key(a), key(b));
                    a.0.cmp(&b.0).then(a.1.total_cmp(&b.1))
                });
                self.decks.swap_remove(k.unwrap_or(0));
            }
            let step = Deck::step(cue.fade_in);
            self.decks.push(Deck {
                generation: cue.generation,
                ring,
                level: if step < 1.0 { 0.0 } else { 1.0 },
                step,
            });
        }
    }

    /// The decks' next frame into the `MUSIC` bus. A ring let go of here is
    /// still the music thread's, which frees it.
    fn mix_music(&mut self) {
        for k in (0..self.decks.len()).rev() {
            let d = &mut self.decks[k];
            let inst = self.insts.iter_mut().position(|i| i.generation == d.generation);
            let (mut hold, mut lane) = ((1.0, 1.0), ONES);
            if let Some(i) = inst {
                hold = self.holds[i];
                lane = i * BUSES + MUSIC;
                if self.frozen[i][MUSIC] || hold == (0.0, 0.0) {
                    // It stands still; one on its way out would never go.
                    if d.released() {
                        self.decks.swap_remove(k);
                    }
                    continue;
                }
            }
            let played = d.ring.pop(&mut self.music);
            if played == Popped::Ended || (played == Popped::Starved && d.released()) {
                self.decks.swap_remove(k);
                continue;
            }
            if played == Popped::Starved {
                self.hub.starved.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            let from = d.gain() * hold.0;
            d.level = (d.level + d.step).clamp(0.0, 1.0);
            let to = d.gain() * hold.1;
            let curve = &self.curves[lane * FRAME..(lane + 1) * FRAME];
            let bus = &mut self.buses[MUSIC * FRAME * 2..(MUSIC + 1) * FRAME * 2];
            let samples = self.music.as_chunks::<2>().0;
            for (i, ((out, s), c)) in bus
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(samples)
                .zip(curve)
                .enumerate()
            {
                let g = c * (from + (to - from) * ((i + 1) as f32 / FRAME as f32));
                out[0] += s[0] * g;
                out[1] += s[1] * g;
            }
            if d.released() && d.level <= 0.0 {
                self.decks.swap_remove(k);
            }
        }
    }

    /// Every deck has a frame ready or is played out.
    #[cfg(test)]
    pub(crate) fn music_waits(&self) -> bool {
        self.decks.iter().all(|d| d.ring.waiting() > 0 || d.ring.done())
    }

    /// The decks playing (fading ones included).
    pub fn decks(&self) -> usize {
        self.decks.len()
    }

    /// Voice `k`'s bus stands still (paused, the pause faded in).
    fn stands(&self, k: usize) -> bool {
        let lane = self.voices[k].lane;
        lane != ONES && self.frozen[lane / BUSES][lane % BUSES]
    }

    /// New links in; closed ones out, their voices fading.
    fn take_links(&mut self) {
        while self.links.len() < LINKS {
            match self.hub.links.pop() {
                Some(link) => {
                    if self.insts.len() < INSTS {
                        self.insts.push(Inst::new(link.generation));
                    }
                    self.links.push(link)
                }
                None => break,
            }
        }
        for k in (0..self.links.len()).rev() {
            if !self.links[k].closed.load(Ordering::Acquire) {
                continue;
            }
            let generation = self.links[k].generation;
            for v in &mut self.voices {
                if v.generation == generation {
                    let was = v.live();
                    v.handle = 0;
                    v.fade(CLOSE_FADE);
                    self.live -= (was && !v.live()) as usize;
                }
            }
            for d in &mut self.decks {
                if d.generation == generation {
                    d.release(CLOSE_FADE);
                }
            }
            let link = self.links.swap_remove(k);
            if let Err(link) = self.hub.retired.push(link) {
                // Retired next frame; its voices already fade.
                self.links.push(link);
            }
        }
        // A retired instance's listener and buses stay while its voices
        // fade out.
        let (links, voices, decks) = (&self.links, &self.voices, &self.decks);
        self.insts.retain(|i| {
            links.iter().any(|l| l.generation == i.generation)
                || voices.iter().any(|v| v.generation == i.generation)
                || decks.iter().any(|d| d.generation == i.generation)
        });
    }

    /// Report what waited, in order, as far as the links take it.
    fn flush_pending(&mut self) {
        let links = &self.links;
        self.pending.retain(
            |&(generation, handle)| match links.iter().find(|l| l.generation == generation) {
                Some(link) => link.ended.push(handle).is_err(),
                None => false,
            },
        );
    }

    fn report(&mut self, generation: u64, handle: u32) {
        if handle == 0 {
            return;
        }
        let Some(link) = self.links.iter().find(|l| l.generation == generation) else {
            return;
        };
        if link.ended.push(handle).is_err() {
            if self.pending.len() < self.pending.capacity() {
                self.pending.push((generation, handle));
            } else {
                self.hub.lost.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// The place of instance `generation`'s voice `handle`.
    fn find(&self, generation: u64, handle: u32) -> Option<usize> {
        if handle == 0 {
            return None;
        }
        self.voices
            .iter()
            .position(|v| v.generation == generation && v.handle == handle)
    }

    /// Fade voice `k` out over `seconds`, keeping the live count.
    fn fade(&mut self, k: usize, seconds: f32) {
        let v = &mut self.voices[k];
        let was = v.live();
        v.fade(seconds);
        self.live -= (was && !v.live()) as usize;
    }

    fn inst(&self, generation: u64) -> Option<&Inst> {
        self.insts.iter().find(|i| i.generation == generation)
    }

    /// Instance `generation`'s listener ([`Head::default`] until it sends
    /// one).
    fn head(&self, generation: u64) -> Head {
        self.inst(generation).map_or_else(Head::default, |i| i.head)
    }

    /// Instance `generation`'s bus `bus` gain now (1 with no state).
    fn bus_level(&self, generation: u64, bus: usize) -> f32 {
        self.inst(generation).map_or(1.0, |i| i.buses[bus].level())
    }

    /// How loud a voice of `generation` would be: its gain, its bus's gain
    /// now and, positioned, its distance gain.
    fn audibility(&self, generation: u64, bus: usize, gain: f32, place: Option<(V3, Reach)>) -> f32 {
        let distance = place.map_or(1.0, |(pos, reach)| reach.gain(self.head(generation).locate(pos).1));
        let a = (gain * self.bus_level(generation, bus) * distance).abs();
        if a.is_nan() { 0.0 } else { a }
    }

    /// Voice `k`'s priority times audibility.
    fn score(&self, k: usize) -> f32 {
        let v = &self.voices[k];
        let place = v.spatial.then_some((v.pos, v.reach));
        let s = v.priority * self.audibility(v.generation, v.bus, v.gain * v.env, place);
        if s.is_nan() { 0.0 } else { s }
    }

    /// The playing voice (not fading out) with the lowest score (of
    /// equal ones the lowest place), and the score: the first entry of
    /// [`Mixer::ranks`] that is not stale, the ranks built if they must be.
    fn quietest(&mut self) -> Option<(usize, f32)> {
        if !self.ranked {
            self.rank();
        }
        while let Some(&(s, k, stamp)) = self.ranks.get(self.rank_at) {
            let v = &self.voices[k];
            if v.rank == stamp && v.live() {
                return Some((k, s));
            }
            self.rank_at += 1;
        }
        None
    }

    /// Voice `k`'s score as the ranks order it (-0 as 0, so `total_cmp`
    /// orders as `<` does).
    fn rank_key(&self, k: usize) -> f32 {
        self.score(k) + 0.0
    }

    /// Rank every live voice.
    fn rank(&mut self) {
        self.ranks.clear();
        for k in 0..self.voices.len() {
            if self.voices[k].live() {
                self.stamp += 1;
                self.voices[k].rank = self.stamp;
                let s = self.rank_key(k);
                self.ranks.push((s, k, self.stamp));
            }
        }
        self.ranks
            .sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        self.ranked = true;
        self.rank_at = 0;
    }

    /// Voice `k` started or its score changed: in the ranks (if built), its
    /// old entry goes stale and a new one goes in its place in the order.
    fn rerank(&mut self, k: usize) {
        if !self.ranked || !self.voices[k].live() {
            return;
        }
        if self.ranks.len() == self.ranks.capacity() {
            // Stale entries out; the entries before `rank_at` are all stale.
            let voices = &self.voices;
            self.ranks
                .retain(|&(_, k, stamp)| voices[k].rank == stamp && voices[k].live());
            self.rank_at = 0;
        }
        self.stamp += 1;
        self.voices[k].rank = self.stamp;
        let s = self.rank_key(k);
        let at =
            self.rank_at + self.ranks[self.rank_at..].partition_point(|e| e.0.total_cmp(&s).then(e.1.cmp(&k)).is_lt());
        // The live voices are fewer than the pool, so after the sweep
        // there is room.
        self.ranks.insert(at, (s, k, self.stamp));
    }

    /// Take voice `k` from its handle (reported ended now) and fade it out
    /// over [`STEAL_FADE`]; one never mixed, or standing still on a paused
    /// bus, is freed at once.
    fn steal(&mut self, k: usize) {
        self.hub.stolen.fetch_add(1, Ordering::Relaxed);
        let was = self.voices[k].live();
        let (generation, handle) = (self.voices[k].generation, self.voices[k].handle);
        self.report(generation, handle);
        let (fresh, bus) = (self.voices[k].fresh, self.voices[k].bus);
        let silent = fresh || self.inst(generation).is_some_and(|i| i.buses[bus].frozen());
        let v = &mut self.voices[k];
        v.handle = 0;
        if silent {
            *v = Voice::default();
        } else {
            v.fade(STEAL_FADE);
        }
        self.live -= (was && !self.voices[k].live()) as usize;
    }

    /// A free place in the pool; with none, the fading voice nearest its
    /// end is cut short for it.
    fn free_voice(&mut self) -> Option<usize> {
        if let Some(k) = self.voices.iter().position(|v| v.generation == 0) {
            return Some(k);
        }
        let k = (0..self.voices.len())
            .filter(|&k| self.voices[k].released())
            .min_by(|&a, &b| self.voices[a].env.total_cmp(&self.voices[b].env))?;
        self.end(k);
        Some(k)
    }

    fn apply(&mut self, generation: u64, op: Op) {
        match op {
            Op::Play {
                handle,
                sound,
                bus,
                looped,
                mono,
                gain,
                pitch,
                priority,
                offset,
                place,
            } => {
                if handle == 0 {
                    return;
                }
                if let Some(old) = self.find(generation, handle) {
                    self.voices[old].handle = 0;
                    self.fade(old, REPLACE_FADE);
                }
                let frames = sound.frames();
                let mut at = (offset.max(0.0) as f64 * RATE as f64) as usize;
                if at >= frames {
                    if !looped || frames == 0 {
                        self.report(generation, handle);
                        return;
                    }
                    at %= frames;
                }
                let bus = (bus as usize).min(BUSES - 1);
                if self.live >= self.limit {
                    let score = priority * self.audibility(generation, bus, gain, place.map(|p| (p.pos, p.reach)));
                    match self.quietest() {
                        Some((k, s)) if s < score => self.steal(k),
                        _ => {
                            self.hub.dropped.fetch_add(1, Ordering::Relaxed);
                            self.report(generation, handle);
                            return;
                        }
                    }
                }
                let Some(free) = self.free_voice() else {
                    self.hub.dropped.fetch_add(1, Ordering::Relaxed);
                    self.report(generation, handle);
                    return;
                };
                self.serial += 1;
                let (spatial, pos, reach, lowpass) = match place {
                    Some(p) => (true, p.pos, p.reach, p.lowpass),
                    None => (false, [0.0; 3], Reach::default(), 1.0),
                };
                self.voices[free] = Voice {
                    generation,
                    handle,
                    serial: self.serial,
                    sound: Some(sound),
                    at,
                    pitch,
                    looped,
                    mono,
                    gain,
                    priority,
                    bus,
                    lane: ONES,
                    env: 1.0,
                    spatial,
                    pos,
                    reach,
                    lowpass,
                    fresh: true,
                    slot: NO_SLOT,
                    ..Voice::default()
                };
                self.live += 1;
                self.rerank(free);
            }
            Op::Stop { handle, fade } => {
                if let Some(k) = self.find(generation, handle) {
                    self.fade(k, fade);
                }
            }
            Op::Detach { handle } => {
                if let Some(k) = self.find(generation, handle) {
                    self.voices[k].handle = 0;
                    self.fade(k, REPLACE_FADE);
                }
            }
            Op::Gain { handle, gain, fade } => {
                if let Some(k) = self.find(generation, handle) {
                    self.voices[k].ramp_gain(gain, fade);
                    self.rerank(k);
                }
            }
            Op::Pitch { handle, pitch } => {
                if let Some(k) = self.find(generation, handle) {
                    self.voices[k].pitch = pitch;
                }
            }
            Op::Bus {
                bus,
                gain,
                fade,
                paused,
            } => {
                if let Some(i) = self.insts.iter_mut().find(|i| i.generation == generation) {
                    i.buses[bus].set(gain, fade, paused);
                }
                self.ranked = false;
            }
            Op::EndAll { fade } => {
                for k in 0..self.voices.len() {
                    if self.voices[k].generation == generation {
                        self.fade(k, fade);
                    }
                }
            }
            Op::Listener(head) => {
                self.ranked = false;
                self.listener(generation, head);
            }
            Op::Move { handle, pos } => {
                if let Some(k) = self.find(generation, handle) {
                    self.voices[k].pos = pos;
                    self.rerank(k);
                }
            }
        }
    }

    fn listener(&mut self, generation: u64, head: Head) {
        match self.insts.iter_mut().find(|i| i.generation == generation) {
            Some(i) => i.head = head,
            None => {
                if self.insts.len() < INSTS {
                    let mut i = Inst::new(generation);
                    i.head = head;
                    self.insts.push(i);
                }
            }
        }
    }

    /// Mix flat voice `k` into its bus; whether it ended.
    fn mix_flat(&mut self, k: usize) -> bool {
        let v = &mut self.voices[k];
        let Some(sound) = v.sound.clone() else { return true };
        let frames = sound.frames();
        if frames == 0 {
            return true;
        }
        let rises = v.rises();
        // Heard from now on: a steal fades it.
        v.fresh = false;
        let curve = &self.curves[v.lane * FRAME..(v.lane + 1) * FRAME];
        let bus = &mut self.buses[v.bus * FRAME * 2..(v.bus + 1) * FRAME * 2];
        for (i, (out, c)) in bus.as_chunks_mut::<2>().0.iter_mut().zip(curve).enumerate() {
            let (l, r) = v.current(&sound, frames, v.mono);
            let mut g = v.gain * v.env * c;
            if rises {
                g *= rise(i);
            }
            out[0] += l * g;
            out[1] += r * g;
            if v.advance(frames) {
                return true;
            }
        }
        false
    }

    /// The positioned voices: the [`NEAREST`] most audible heard directly
    /// (through `hrtf` or panned), the rest through the field; then the
    /// field's decode.
    fn mix_positioned(&mut self) {
        let binaural = self.spatial.is_some() && !self.broken && !self.hub.speakers.load(Ordering::Relaxed);
        self.order.clear();
        let mut tails = 0;
        for k in 0..self.voices.len() {
            let v = &self.voices[k];
            if v.generation == 0 || !v.spatial {
                continue;
            }
            if self.stands(k) {
                // On a paused bus: it waits where it is, unranked (a
                // stopped one ends: it would never fade).
                if v.released() {
                    self.end(k);
                }
                continue;
            }
            let v = &self.voices[k];
            if v.tail {
                // Not ranked: it keeps its own slot (`SLOTS`) and is mixed
                // beside the nearest.
                tails += 1;
                continue;
            }
            let head = self.head(v.generation);
            let gain = v.reach.gain(head.locate(v.pos).1);
            // The bus's gain at the frame's end (0 at its start on a resume).
            let audible = (v.gain * v.env * gain * self.curves[(v.lane + 1) * FRAME - 1]).abs();
            self.order.push((if audible.is_nan() { 0.0 } else { audible }, k));
        }
        let ranked = self.order.len();
        let mut heard = NEAREST.min(ranked);
        if heard > 0 && heard < ranked {
            self.order.select_nth_unstable_by(heard - 1, |a, b| b.0.total_cmp(&a.0));
        }
        if tails > 0 {
            for k in 0..self.voices.len() {
                let v = &self.voices[k];
                if v.generation != 0 && v.spatial && v.tail && !self.stands(k) {
                    self.order.push((0.0, k));
                }
            }
            // The tails go beside the heard: [heard | tails | field].
            self.order[heard..].rotate_right(tails);
            heard += tails;
        }
        // Summed in voice order on each path, as when all are heard.
        self.order[..heard].sort_unstable_by_key(|&(_, k)| k);
        self.order[heard..].sort_unstable_by_key(|&(_, k)| k);
        self.load.positioned = self.order.len() as u32;
        self.load.field = (self.order.len() - heard) as u32;
        if binaural {
            self.assign_slots(heard);
        }
        for i in 0..self.order.len() {
            let k = self.order[i].1;
            if self.mix_voice(k, i < heard, binaural) {
                self.end(k);
            }
        }
        self.decode_field(binaural);
    }

    /// Give each heard voice (and each tail) an `hrtf` slot: it keeps the
    /// one it had last frame; a voice new to the slots takes a free one,
    /// its history cleared. A voice that leaves the nearest keeps its slot
    /// one more frame to fade out. The heard of last frame that still hold
    /// a slot (kept, tails, leaving) are at most [`NEAREST`], and the new
    /// at most [`NEAREST`], so a free slot is always there.
    fn assign_slots(&mut self, heard: usize) {
        let Some(spatial) = self.spatial.as_deref_mut() else {
            return;
        };
        for s in &mut spatial.slots {
            s.keep = false;
        }
        for (i, &(_, k)) in self.order.iter().enumerate() {
            let v = &mut self.voices[k];
            if i >= heard && !v.heard {
                continue;
            }
            let kept = v.convolved && v.slot < SLOTS && spatial.slots[v.slot].owner == Some((k, v.serial));
            if kept {
                spatial.slots[v.slot].keep = true;
            } else {
                v.slot = NO_SLOT;
            }
        }
        for &(_, k) in &self.order[..heard] {
            let v = &mut self.voices[k];
            if v.slot != NO_SLOT {
                continue;
            }
            if let Some(i) = spatial.slots.iter().position(|s| !s.keep) {
                let s = &mut spatial.slots[i];
                s.keep = true;
                s.taken = true;
                s.owner = Some((k, v.serial));
                s.history.fill(0.0);
                v.slot = i;
            }
        }
        for s in &mut spatial.slots {
            if !s.keep {
                s.owner = None;
            }
        }
    }

    /// Mix positioned voice `k` this frame, heard directly (`direct`) or
    /// through the field; whether it ended.
    ///
    /// A voice that moves between the two paths crossfades over the frame:
    /// its direct output ramps from or to silence while its encoded copy
    /// does the opposite. A voice leaving the nearest fades out through
    /// the slot it had (or panned, if it had none). A new voice starts at
    /// its place on its path, no ramp.
    fn mix_voice(&mut self, k: usize, direct: bool, binaural: bool) -> bool {
        let head = self.head(self.voices[k].generation);
        let v = &mut self.voices[k];
        let (dir, d) = head.locate(v.pos);
        let gain = v.reach.gain(d);
        let was_direct = if v.fresh { direct } else { v.heard };
        if v.fresh {
            (v.dir, v.distance_gain) = (dir, gain);
        }
        let tail = v.tail;
        let a = space::air_coefficient(d).min(v.lowpass);
        if let Some(spatial) = self
            .spatial
            .as_deref_mut()
            .filter(|_| binaural && direct && v.slot < SLOTS)
        {
            let slot = &mut spatial.slots[v.slot];
            if std::mem::take(&mut slot.taken) && !v.fresh && !tail {
                // A voice that was playing (in the field, or panned) comes
                // to `hrtf`: its history holds what it played, not
                // silence, so its first samples do not ring as an onset.
                let half = slot.history.len() / 2;
                let (prev, new) = slot.history.split_at_mut(half);
                v.read_back(prev, a, self.curves[v.lane * FRAME]);
                new.copy_from_slice(prev);
            }
        }
        let ended = if tail {
            self.source.fill(0.0);
            true
        } else {
            v.read_mono(&mut self.source, &self.curves[v.lane * FRAME..(v.lane + 1) * FRAME])
        };
        if a < 1.0 {
            for s in &mut self.source {
                v.air += a * (*s - v.air);
                *s = v.air;
            }
        } else {
            // Unfiltered, the state follows the signal, so the filter
            // resumes where the signal is when the voice moves off.
            v.air = self.source[FRAME - 1];
        }
        let (bus, prev_dir, prev_gain, slot) = (v.bus, v.dir, v.distance_gain, v.slot);
        let mut convolved = false;
        if was_direct || direct {
            // The direct path: from silence when the voice comes in, to
            // silence when it leaves.
            let from = if was_direct { prev_gain } else { 0.0 };
            let to = if direct { gain } else { 0.0 };
            let out = &mut self.buses[bus * FRAME * 2..(bus + 1) * FRAME * 2];
            let spatial = self.spatial.as_deref_mut().filter(|_| binaural && slot < SLOTS);
            convolved = spatial.is_some();
            if let Some(spatial) = spatial {
                self.load.calls += 1;
                self.out.fill((0.0, 0.0));
                let vec3 = |d: V3| hrtf::Vec3::new(d[0], d[1], d[2]);
                spatial.binaural.processor.process_samples(hrtf::HrtfContext {
                    source: &self.source,
                    output: &mut self.out,
                    new_sample_vector: vec3(dir),
                    prev_sample_vector: vec3(prev_dir),
                    new_gain: to,
                    prev_gain: from,
                    history: &mut spatial.slots[slot].history,
                });
                for (o, s) in out.as_chunks_mut::<2>().0.iter_mut().zip(&self.out) {
                    o[0] += s.0;
                    o[1] += s.1;
                }
            } else {
                let (pl, pr) = space::pan(prev_dir);
                let (nl, nr) = space::pan(dir);
                for (i, (o, s)) in out.as_chunks_mut::<2>().0.iter_mut().zip(&self.source).enumerate() {
                    let t = (i + 1) as f32 / FRAME as f32;
                    let g = from + (to - from) * t;
                    o[0] += s * g * (pl + (nl - pl) * t);
                    o[1] += s * g * (pr + (nr - pr) * t);
                }
            }
        }
        if !(was_direct && direct) {
            // The field: the opposite ramp in a crossing frame.
            let from = if was_direct { 0.0 } else { prev_gain };
            let to = if direct { 0.0 } else { gain };
            self.field.add(bus, &self.source, (prev_dir, from), (dir, to));
        }
        let v = &mut self.voices[k];
        v.dir = dir;
        v.distance_gain = gain;
        v.fresh = false;
        v.heard = direct;
        v.convolved = direct && convolved;
        if ended && v.convolved && !tail {
            // Its last samples are still in the slot's history: one more
            // frame of silence plays them out.
            v.tail = true;
            return false;
        }
        ended
    }

    /// Decode each live bus's field into the bus: through `hrtf` at the 8
    /// speakers' directions, or to the two cardioids.
    fn decode_field(&mut self, binaural: bool) {
        let speakers = field::speakers();
        for bus in 0..BUSES {
            if !self.field.take(bus) {
                continue;
            }
            let out = &mut self.buses[bus * FRAME * 2..(bus + 1) * FRAME * 2];
            match self.spatial.as_deref_mut().filter(|_| binaural) {
                Some(spatial) => {
                    let histories = &mut spatial.speakers[bus * field::SPEAKERS..(bus + 1) * field::SPEAKERS];
                    if !self.field.warm(bus, true) {
                        for h in histories.iter_mut() {
                            h.fill(0.0);
                        }
                    }
                    for (v, history) in speakers.iter().zip(histories) {
                        self.field.feed(bus, *v, &mut self.source);
                        self.load.calls += 1;
                        self.out.fill((0.0, 0.0));
                        let dir = hrtf::Vec3::new(v[0], v[1], v[2]);
                        spatial.binaural.processor.process_samples(hrtf::HrtfContext {
                            source: &self.source,
                            output: &mut self.out,
                            new_sample_vector: dir,
                            prev_sample_vector: dir,
                            new_gain: field::HRTF_GAIN,
                            prev_gain: field::HRTF_GAIN,
                            history,
                        });
                        for (o, s) in out.as_chunks_mut::<2>().0.iter_mut().zip(&self.out) {
                            o[0] += s.0;
                            o[1] += s.1;
                        }
                    }
                }
                None => {
                    self.field.warm(bus, false);
                    self.field.stereo(bus, out);
                }
            }
            self.field.clear(bus);
        }
    }

    fn end(&mut self, k: usize) {
        let v = std::mem::take(&mut self.voices[k]);
        self.live -= v.live() as usize;
        self.report(v.generation, v.handle);
    }
}

#[cfg(test)]
mod read_back_tests {
    use super::*;

    /// Sample frame `p` of the ramp: (1000 + 4p) / 32768, linear between.
    fn value(p: f64) -> f32 {
        ((1000.0 + 4.0 * p) / 32768.0) as f32
    }

    /// A voice on a 4,800-frame mono ramp at `at` + `frac`, at `pitch`.
    fn voice(at: usize, frac: f32, pitch: f32, looped: bool) -> Voice {
        let samples = (0..4800).map(|i| (1000 + 4 * i) as f32 / 32768.0).collect();
        Voice {
            generation: 1,
            sound: Some(Arc::new(Sound { channels: 1, samples })),
            at,
            frac,
            pitch,
            looped,
            gain: 1.0,
            env: 1.0,
            ..Voice::default()
        }
    }

    #[test]
    fn read_back_steps_back_at_the_voices_pitch() {
        let mut out = vec![0.0; 64];
        // Pitch 2 from a whole position: every second frame before it.
        voice(1000, 0.0, 2.0, false).read_back(&mut out, 1.0, 1.0);
        for (i, &s) in out.iter().enumerate() {
            assert_eq!(s, value(1000.0 - (64 - i) as f64 * 2.0), "pitch 2, sample {i}");
        }
        // Pitch 1.5 from between two frames: read between them, linearly.
        voice(1000, 0.25, 1.5, false).read_back(&mut out, 1.0, 1.0);
        for (i, &s) in out.iter().enumerate() {
            let want = value(1000.25 - (64 - i) as f64 * 1.5);
            assert!((s - want).abs() < 1e-6, "pitch 1.5, sample {i}: {s} for {want}");
        }
        // Before the start: zeros, unless it loops (then from the end).
        voice(40, 0.0, 2.0, false).read_back(&mut out, 1.0, 1.0);
        for (i, &s) in out.iter().enumerate() {
            let p = 40.0 - (64 - i) as f64 * 2.0;
            assert_eq!(s, if p < 0.0 { 0.0 } else { value(p) }, "sample {i}");
        }
        voice(40, 0.0, 2.0, true).read_back(&mut out, 1.0, 1.0);
        for (i, &s) in out.iter().enumerate() {
            let p = (40.0 - (64 - i) as f64 * 2.0).rem_euclid(4800.0);
            assert_eq!(s, value(p), "looped, sample {i}");
        }
        // Times its gain, envelope and the bus's level.
        let mut v = voice(1000, 0.0, 2.0, false);
        (v.gain, v.env) = (0.5, 0.5);
        v.read_back(&mut out, 1.0, 0.5);
        for (i, &s) in out.iter().enumerate() {
            let want = value(1000.0 - (64 - i) as f64 * 2.0) * 0.125;
            assert!((s - want).abs() < 1e-7, "scaled, sample {i}");
        }
    }
}
