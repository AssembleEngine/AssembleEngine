//! Sound for the client: SDL3's default playback device ([`Device`]), a
//! loader thread that decodes the content's sound files ([`load`]), and
//! the mixer the device's callback runs ([`Mixer`]). Client side only:
//! nothing here reaches the sim.
//!
//! [`Audio::new`] makes the shared side and the mixer; [`Device::open`]
//! hands the mixer to SDL's audio thread. Each client module instance
//! gets its own [`Instance`] ([`Audio::instance`], a new generation): the
//! module's `ae_audio` imports (`ae_render_abi::module::audio`) go to it.
//! An instance sends its commands to the audio thread over a bounded queue
//! and reads back the handles that ended; neither side waits. Dropping an
//! instance fades out every voice it started.
//!
//! The mix: 48 kHz `f32` stereo in frames of [`FRAME`] samples, a pool of
//! [`VOICES`] voices, the buses `WORLD`, `UI` and `MUSIC`. Sounds are
//! decoded once (WAV, Ogg Vorbis) and resampled to [`RATE`] at load. A
//! sound played with a position (no `FLAT`) is mono: a stereo one is mixed
//! down, with a warning. It is heard from its position relative to the
//! instance's listener ([`mix`]): the nearest through `hrtf` and the
//! embedded HRIR set on headphones ([`binaural`]), panned on speakers
//! ([`Audio::set_speakers`]); the rest through a first-order ambisonic
//! field ([`field`]). Voices take a pitch and gain fades; each instance's
//! buses a gain, a fade and a pause; then come a look-ahead limiter
//! ([`limit`]) and the user's volumes ([`Audio::set_volume`]). A `Play` past the voice limit steals the voice with the
//! lowest priority times audibility, and the device's mixer lowers the
//! limit when frames run over budget ([`Mixer::set_clock`]).
//!
//! Music plays beside the voices ([`music`]): playlists whose tracks are
//! decoded as they play on a thread of their own, faded into each other,
//! on the `MUSIC` bus. No sound takes its place.

pub mod binaural;
pub mod decode;
pub mod device;
pub mod field;
pub mod limit;
pub mod load;
pub mod mix;
pub mod music;
pub mod space;
pub mod timing;

pub use decode::Sound;
pub use device::Device;
pub use load::{LOADING, MISSING, READY, Sounds};
pub use mix::{Clock, Mixer, NEAREST, POOL, Stats};

use ae_render_abi::module::audio::{self as abi, Command};
use mix::{Hub, Link, Op, Place};
use music::{Music, Order};
use space::{Head, Reach};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// The mix rate (samples per second per channel).
pub const RATE: u32 = 48_000;
/// Samples per channel in a mix frame (10.67 ms at [`RATE`]).
pub const FRAME: usize = 512;
/// The voices that may play at once (the pool holds [`mix::SPARE`] more
/// that only fade out).
pub const VOICES: usize = 256;
pub const BUSES: usize = abi::BUSES as usize;

/// A content file's bytes by path (`None`: no such file):
/// `ae_store::channel::ReadContent`.
pub type Reader = Arc<dyn Fn(&str) -> Option<bytes::Bytes> + Send + Sync>;

/// The render side of the sound: the sounds' cache and the instances'
/// hub. The [`Mixer`] it was made with plays what its instances send.
pub struct Audio {
    sounds: Arc<Sounds>,
    music: Arc<Music>,
    hub: Arc<Hub>,
    generation: AtomicU64,
}

impl Audio {
    /// The sounds read through `reader`, and the mixer that plays them.
    pub fn new(reader: Reader) -> (Self, Mixer) {
        let hub = Arc::new(Hub::new());
        let sounds = Sounds::start(reader.clone(), hub.clone());
        let music = Music::start(reader, hub.clone());
        let mixer = Mixer::new(hub.clone());
        (
            Self {
                sounds,
                music,
                hub,
                generation: AtomicU64::new(1),
            },
            mixer,
        )
    }

    /// A module instance's sink: a new generation of voice handles.
    pub fn instance(&self) -> Instance {
        let link = Arc::new(Link::new(self.generation.fetch_add(1, Ordering::Relaxed)));
        let attached = self.hub.links.push(link.clone()).is_ok();
        Instance {
            sounds: self.sounds.clone(),
            music: self.music.clone(),
            playing: MISSING,
            heard: Arc::default(),
            hub: self.hub.clone(),
            link,
            attached,
            carry: Carry::default(),
            ended: Vec::new(),
        }
    }

    pub fn sounds(&self) -> &Arc<Sounds> {
        &self.sounds
    }

    pub fn stats(&self) -> Stats {
        self.hub.stats()
    }

    /// What the device's frames cost since the last `reset`.
    pub fn timing(&self, reset: bool) -> timing::Timing {
        self.hub.timing.read(reset)
    }

    /// Pan positioned voices for speakers (`true`) or put the nearest
    /// through `hrtf` for headphones (`false`, the default); from the next
    /// frame.
    pub fn set_speakers(&self, speakers: bool) {
        self.hub.speakers.store(speakers, Ordering::Relaxed);
    }

    /// The user's volume of `bus` (`abi::BUS_*`, or `abi::MASTER`: of all
    /// that is heard), from 0 to 1 (clamped; not finite: ignored); ramped
    /// across the next frame.
    pub fn set_volume(&self, bus: u32, volume: f32) {
        self.hub.set_volume(bus, volume);
    }

    /// The user's volume of `bus` (1 for one that is not there).
    pub fn volume(&self, bus: u32) -> f32 {
        self.hub.volume(bus)
    }
}

/// One module instance's side: its sounds by path, its commands to the
/// audio thread and the handles that ended.
pub struct Instance {
    sounds: Arc<Sounds>,
    music: Arc<Music>,
    /// The playlist its last `Music` command chose.
    playing: u32,
    /// Which of its tracks is heard (the music thread says).
    heard: Arc<music::Heard>,
    hub: Arc<Hub>,
    link: Arc<Link>,
    /// The mixer will take the link (false only with [`mix::LINKS`]
    /// instances waiting: then every `Play` ends at once).
    attached: bool,
    /// The `Stop`s, `Bus`es, `end_all` and `Listener` the full queue did
    /// not take, sent first next time.
    carry: Carry,
    /// Handles ended on this side (the sound not ready, the queue full).
    ended: Vec<u32>,
}

impl Instance {
    pub fn generation(&self) -> u64 {
        self.link.generation
    }

    /// The id of sound file `path`; its decoding starts.
    pub fn sound(&self, path: &str) -> u32 {
        self.sounds.id(path)
    }

    /// [`READY`], [`LOADING`] or [`MISSING`].
    pub fn ready(&self, id: u32) -> u32 {
        self.sounds.ready(id)
    }

    /// The sound's length in seconds (0 until ready).
    pub fn length(&self, id: u32) -> f32 {
        self.sounds.length(id)
    }

    /// The id of a playlist, for the `Music` command; the same one is the
    /// same id, for every instance. Its files are read as they play: one
    /// that is missing or does not decode is reported then, and left out.
    pub fn playlist(&self, list: &abi::Playlist) -> u32 {
        self.music.playlist(list)
    }

    /// Which track of its playlist is heard, by its place in the list: the
    /// one fading in, during a crossfade ([`MISSING`]: none, or the first is
    /// still being decoded). It lags by a tenth of a second at most.
    pub fn track(&self) -> u32 {
        self.heard.get().map_or(MISSING, |(track, _)| track)
    }

    /// [`Audio::set_volume`]: every instance's, and it outlives them.
    pub fn set_volume(&self, bus: u32, volume: f32) {
        self.hub.set_volume(bus, volume);
    }

    /// The user's volume of `bus` (1 for one that is not there).
    pub fn volume(&self, bus: u32) -> f32 {
        self.hub.volume(bus)
    }

    /// The tags of `track`, the one [`Instance::track`] gives (`None`:
    /// another is heard by now).
    pub fn tags(&self, track: u32) -> Option<Arc<decode::Tags>> {
        self.heard.get().filter(|h| h.0 == track).map(|h| h.1)
    }

    /// One batch, in order. A `Play` whose sound is not ready, or whose
    /// gain, offset or position is not finite, ends at once; its pitch is
    /// clamped to [`mix::PITCH_MIN`]..[`mix::PITCH_MAX`] (0 or less, or
    /// not finite: 1), its priority not finite or below 0 is 0. A stereo
    /// sound played without `FLAT` (with a position) is mixed down to
    /// mono, and the first such `Play` of a sound warns; a fade (`Stop`,
    /// `Gain`, `Bus`) not finite is 0. A `Listener` is squared up (`right
    /// = forward × up`); one that is not finite or has no direction is
    /// ignored, as are a `Move` to a position not finite, a `Gain` or
    /// `Bus` gain not finite and a `Bus` past the last. With the queue
    /// full, its `Play`s are dropped (they end) and its `Move`s, `Gain`s
    /// and `Pitch`es too; its `Stop`s, the last `Bus` of each bus and its
    /// last `Listener` go first in the next batch (see [`Carry`]). An
    /// instance the mixer never took (with [`mix::LINKS`] instances alive)
    /// has no voices: its other commands are dropped. A `Music` command
    /// goes to the music thread, unless its playlist plays already and it
    /// does not ask for the next track; its fades not finite are 0.
    pub fn submit(&mut self, batch: &[Command]) {
        let mut ops = Vec::with_capacity(batch.len());
        for c in batch {
            match *c {
                Command::Play(p) => {
                    if p.voice == 0 {
                        continue;
                    }
                    let flat = p.flags & abi::FLAT != 0;
                    let finite = p.gain.is_finite() && p.offset.is_finite() && (flat || finite3(p.pos));
                    match self.sounds.get(p.sound).filter(|_| self.attached && finite) {
                        Some(sound) => {
                            let mono = !flat && sound.channels == 2;
                            if mono {
                                self.sounds.downmix(p.sound);
                            }
                            let near = if p.near > 0.0 && p.near.is_finite() {
                                p.near
                            } else {
                                abi::NEAR
                            };
                            ops.push(Op::Play {
                                handle: p.voice,
                                sound,
                                bus: p.bus,
                                looped: p.flags & abi::LOOP != 0,
                                mono,
                                gain: p.gain,
                                pitch: pitch(p.pitch),
                                priority: if p.priority.is_finite() {
                                    p.priority.max(0.0)
                                } else {
                                    0.0
                                },
                                offset: p.offset,
                                place: (!flat).then_some(Place {
                                    pos: p.pos,
                                    reach: Reach { near, far: p.far },
                                    lowpass: space::cutoff_coefficient(p.cutoff),
                                }),
                            })
                        }
                        None => self.ended.push(p.voice),
                    }
                }
                Command::Stop(s) if self.attached => ops.push(Op::Stop {
                    handle: s.voice,
                    fade: finite_or_zero(s.fade),
                }),
                Command::Listener(l) if self.attached => {
                    if let Some(head) = Head::new(l.pos, l.forward, l.up) {
                        ops.push(Op::Listener(head));
                    }
                }
                Command::Move(m) if self.attached && finite3(m.pos) => ops.push(Op::Move {
                    handle: m.voice,
                    pos: m.pos,
                }),
                Command::Gain(g) if self.attached && g.gain.is_finite() => ops.push(Op::Gain {
                    handle: g.voice,
                    gain: g.gain,
                    fade: finite_or_zero(g.fade),
                }),
                Command::Pitch(p) if self.attached => ops.push(Op::Pitch {
                    handle: p.voice,
                    pitch: pitch(p.pitch),
                }),
                Command::Bus(b) if self.attached && b.bus < abi::BUSES && b.gain.is_finite() => ops.push(Op::Bus {
                    bus: b.bus as usize,
                    gain: b.gain,
                    fade: finite_or_zero(b.fade),
                    paused: b.paused != 0,
                }),
                Command::Music(m)
                    if self.attached && (m.playlist != self.playing || (m.next != 0 && m.playlist != MISSING)) =>
                {
                    let next = m.playlist == self.playing;
                    self.playing = m.playlist;
                    self.heard = Arc::default();
                    self.music.play(Order {
                        generation: self.link.generation,
                        playlist: m.playlist,
                        fade_out: finite_or_zero(m.fade_out),
                        fade_in: finite_or_zero(m.fade_in),
                        next,
                        heard: self.heard.clone(),
                    });
                }
                Command::Music(_)
                | Command::Stop(_)
                | Command::Listener(_)
                | Command::Move(_)
                | Command::Gain(_)
                | Command::Pitch(_)
                | Command::Bus(_) => {}
            }
        }
        self.send(ops);
    }

    /// The carry first, then `ops`, in order, as far as the queue takes
    /// them; the rest is dropped (`Play`s) or carried.
    fn send(&mut self, ops: Vec<Op>) {
        let carried = self.carry.take();
        let mut full = false;
        for op in carried.into_iter().chain(ops) {
            let op = if full {
                op
            } else {
                match self.link.commands.push(op) {
                    Ok(()) => continue,
                    Err(op) => {
                        full = true;
                        op
                    }
                }
            };
            match op {
                Op::Play { handle, .. } => {
                    self.hub.dropped.fetch_add(1, Ordering::Relaxed);
                    self.ended.push(handle);
                    // A `Play` replaces the handle's voice: the old one
                    // goes as it would have, its end not reported again.
                    if !self.carry.detach(handle) {
                        self.hub.unsent.fetch_add(1, Ordering::Relaxed);
                    }
                }
                Op::Detach { handle } => {
                    if !self.carry.detach(handle) {
                        self.hub.unsent.fetch_add(1, Ordering::Relaxed);
                    }
                }
                Op::Stop { handle, fade } => {
                    if !self.carry.stop(handle, fade) {
                        self.hub.unsent.fetch_add(1, Ordering::Relaxed);
                    }
                }
                Op::EndAll { fade } => self.carry.end_all(fade),
                Op::Listener(head) => self.carry.listener = Some(head),
                Op::Bus {
                    bus,
                    gain,
                    fade,
                    paused,
                } => self.carry.buses[bus] = Some((gain, fade, paused)),
                Op::Gain { handle, gain, fade } => {
                    if !self.carry.gain(handle, gain, fade) {
                        self.hub.unsent.fetch_add(1, Ordering::Relaxed);
                    }
                }
                Op::Pitch { handle, pitch } => {
                    if !self.carry.pitch(handle, pitch) {
                        self.hub.unsent.fetch_add(1, Ordering::Relaxed);
                    }
                }
                // A module moves its voices every frame: the next frame
                // sends newer ones.
                Op::Move { .. } => {}
            }
        }
    }

    /// Append the handles that ended since the last call.
    pub fn ended(&mut self, out: &mut Vec<u32>) {
        out.append(&mut self.ended);
        while let Some(h) = self.link.ended.pop() {
            out.push(h);
        }
    }

    /// Fade out every voice this instance started (its module trapped, or
    /// its frames stopped). Its music fades out too, but stands still there
    /// and goes on with the instance's next command.
    pub fn end_all(&mut self, fade: f32) {
        if self.attached {
            self.send(vec![Op::EndAll {
                fade: finite_or_zero(fade),
            }]);
        }
    }
}

fn finite3(v: [f32; 3]) -> bool {
    v.iter().all(|c| c.is_finite())
}

fn finite_or_zero(seconds: f32) -> f32 {
    if seconds.is_finite() { seconds } else { 0.0 }
}

/// A module's pitch as the mixer takes it: 0 or less, or not finite
/// (a `Play` left at its default), is 1.
fn pitch(p: f32) -> f32 {
    if p.is_finite() && p > 0.0 {
        p.clamp(mix::PITCH_MIN, mix::PITCH_MAX)
    } else {
        1.0
    }
}

/// The commands waiting for room in the queue, bounded: every kind but
/// `Play` and `Move` (a module sends its voices' places every frame). A
/// `Play` is dropped and its handle reported ended; it would have replaced
/// the handle's voice, so a `Detach` of the handle is carried in its place.
///
/// Every carried command came after the queue filled, so it comes after
/// everything queued and its `Play`s were dropped: carried commands only
/// change voices already playing, and the kinds commute with each other.
/// Fades commute (a voice takes the fastest), so the carry keeps one
/// `end_all` (the shortest fade) and one `Stop` per handle (the shortest),
/// and drops the `Stop`s an `end_all` as short already covers. A `Gain`
/// sets a target and a time from where the voice is, and a `Pitch` sets
/// the pitch, so of each handle's only the last counts. The `Detach`es go
/// last: the voice of a dropped `Play`'s handle leaves the handle after
/// the commands that came before the `Play`. It holds at most
/// [`mix::COMMANDS`] of each kind (per handle): past
/// that one is dropped and counted ([`Stats::unsent`]). Of the listeners
/// only the last counts, and of each bus's `Bus` commands the last (it
/// sets the bus's whole state).
#[derive(Default)]
struct Carry {
    end_all: Option<f32>,
    stops: HashMap<u32, f32>,
    gains: HashMap<u32, (f32, f32)>,
    pitches: HashMap<u32, f32>,
    detaches: HashSet<u32>,
    listener: Option<Head>,
    buses: [Option<(f32, f32, bool)>; BUSES],
}

impl Carry {
    /// Whether the `Stop` was kept.
    fn stop(&mut self, handle: u32, fade: f32) -> bool {
        if self.end_all.is_some_and(|f| f <= fade) {
            return true;
        }
        if let Some(f) = self.stops.get_mut(&handle) {
            *f = f.min(fade);
            return true;
        }
        if self.stops.len() == mix::COMMANDS {
            return false;
        }
        self.stops.insert(handle, fade);
        true
    }

    /// Whether the `Gain` was kept (a later one replaces an earlier).
    fn gain(&mut self, handle: u32, gain: f32, fade: f32) -> bool {
        if self.gains.len() == mix::COMMANDS && !self.gains.contains_key(&handle) {
            return false;
        }
        self.gains.insert(handle, (gain, fade));
        true
    }

    /// Whether the `Pitch` was kept (a later one replaces an earlier).
    fn pitch(&mut self, handle: u32, pitch: f32) -> bool {
        if self.pitches.len() == mix::COMMANDS && !self.pitches.contains_key(&handle) {
            return false;
        }
        self.pitches.insert(handle, pitch);
        true
    }

    /// Whether the `Detach` was kept.
    fn detach(&mut self, handle: u32) -> bool {
        if self.detaches.len() == mix::COMMANDS && !self.detaches.contains(&handle) {
            return false;
        }
        self.detaches.insert(handle);
        true
    }

    fn end_all(&mut self, fade: f32) {
        let fade = self.end_all.map_or(fade, |f| f.min(fade));
        self.end_all = Some(fade);
        self.stops.retain(|_, f| *f < fade);
    }

    /// The carried commands, the `end_all` first; the carry is emptied.
    fn take(&mut self) -> Vec<Op> {
        let end = self.end_all.take().map(|fade| Op::EndAll { fade });
        let listener = self.listener.take().map(Op::Listener);
        let buses = std::mem::take(&mut self.buses);
        let buses = buses.into_iter().enumerate().filter_map(|(bus, b)| {
            b.map(|(gain, fade, paused)| Op::Bus {
                bus,
                gain,
                fade,
                paused,
            })
        });
        end.into_iter()
            .chain(self.stops.drain().map(|(handle, fade)| Op::Stop { handle, fade }))
            .chain(
                self.gains
                    .drain()
                    .map(|(handle, (gain, fade))| Op::Gain { handle, gain, fade }),
            )
            .chain(self.pitches.drain().map(|(handle, pitch)| Op::Pitch { handle, pitch }))
            .chain(self.detaches.drain().map(|handle| Op::Detach { handle }))
            .chain(buses)
            .chain(listener)
            .collect()
    }
}

impl Drop for Instance {
    /// Every voice of the instance fades out over [`mix::CLOSE_FADE`].
    fn drop(&mut self) {
        self.link.closed.store(true, Ordering::Release);
    }
}

#[cfg(test)]
mod budget_tests;
#[cfg(test)]
mod field_tests;
#[cfg(test)]
mod space_tests;
#[cfg(test)]
mod tests;
