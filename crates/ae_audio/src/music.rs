//! Music: playlists streamed from their files, one a module instance.
//!
//! A module defines its playlists ([`Music::playlist`]) and says which one
//! plays (the `Music` command). The music thread (`audio-music`) turns the
//! playing one into one stream of samples: it decodes each track as it
//! plays (the file's compressed bytes are held, never its samples as a
//! whole), resamples it to [`RATE`] and fades from its end into the next
//! track. It keeps a [`Ring`] of [`RING_SECONDS`] filled ahead of the
//! mixer, which only copies a mix frame out of it at a time: decoding never
//! runs on the audio thread, and the mixer never waits for it (a ring run
//! empty is silence, counted as `Stats::starved`).
//!
//! A change of playlist is a [`Cue`] to the mixer, sent once the new ring
//! holds [`LEAD`] frames: the old music fades out there while the new fades
//! in, so a change is heard at once, not after what the ring holds. The
//! mixer plays each ring as a deck outside its voices (`mix.rs`): music
//! takes no voice, so no sound steals its place and the voice limit does
//! not touch it.
//!
//! The thread keeps an `Arc` of every ring until the mixer let go of its
//! own, so the audio thread frees nothing.

use crate::decode::{Stream, Tags};
use crate::mix::Hub;
use crate::{FRAME, RATE, Reader};
use ae_render_abi::module::audio::{MAX_CROSSFADE, MISSING, Playlist, REPEAT, SHUFFLE};
use anyhow::{Context as _, Result, ensure};
use std::collections::hash_map::RandomState;
use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::{BuildHasher as _, Hasher as _};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// How far ahead of the mixer the music is decoded.
pub const RING_SECONDS: f32 = 2.0;
/// The ring's room in mix frames.
const RING: usize = (RING_SECONDS * RATE as f32) as usize / FRAME;
/// The mix frames a new ring holds before the mixer gets it (0.1 s).
const LEAD: usize = 10;
/// How often the thread fills the rings.
const TICK: Duration = Duration::from_millis(100);

/// Decoded music on its way to the mixer, in whole mix frames of
/// interleaved stereo: one thread writes, one reads, neither waits.
pub(crate) struct Ring {
    /// `f32` bits.
    samples: Box<[AtomicU32]>,
    /// Frames written and read since the start.
    written: AtomicUsize,
    read: AtomicUsize,
    /// Nothing more is written.
    done: AtomicBool,
}

/// What [`Ring::pop`] found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Popped {
    Frame,
    /// Empty: the music thread fell behind.
    Starved,
    /// Played out.
    Ended,
}

impl Ring {
    fn new() -> Self {
        Self {
            samples: (0..RING * FRAME * 2).map(|_| AtomicU32::new(0)).collect(),
            written: AtomicUsize::new(0),
            read: AtomicUsize::new(0),
            done: AtomicBool::new(false),
        }
    }

    fn slot(&self, frame: usize) -> &[AtomicU32] {
        let at = frame % RING * FRAME * 2;
        &self.samples[at..at + FRAME * 2]
    }

    /// Frames that wait to be read.
    pub fn waiting(&self) -> usize {
        self.written.load(Ordering::Acquire) - self.read.load(Ordering::Acquire)
    }

    pub fn done(&self) -> bool {
        self.done.load(Ordering::Acquire)
    }

    /// Write a frame (the music thread, with room for it).
    fn push(&self, frame: &[f32]) {
        let written = self.written.load(Ordering::Relaxed);
        for (to, s) in self.slot(written).iter().zip(frame) {
            to.store(s.to_bits(), Ordering::Relaxed);
        }
        self.written.store(written + 1, Ordering::Release);
    }

    /// Read a frame into `out` (the audio thread).
    pub fn pop(&self, out: &mut [f32]) -> Popped {
        // `done` first: it is set after the last frame.
        let done = self.done();
        let read = self.read.load(Ordering::Relaxed);
        if self.written.load(Ordering::Acquire) == read {
            return if done { Popped::Ended } else { Popped::Starved };
        }
        for (s, from) in out.iter_mut().zip(self.slot(read)) {
            *s = f32::from_bits(from.load(Ordering::Relaxed));
        }
        self.read.store(read + 1, Ordering::Release);
        Popped::Frame
    }
}

/// The mixer's order: what instance `generation` plays fades out, and
/// `ring` (`None`: nothing) fades in.
pub(crate) struct Cue {
    pub generation: u64,
    pub ring: Option<Arc<Ring>>,
    pub fade_out: f32,
    pub fade_in: f32,
}

/// An instance's `Music` command to the thread.
pub(crate) struct Order {
    pub generation: u64,
    pub playlist: u32,
    pub fade_out: f32,
    pub fade_in: f32,
    /// The playlist plays already: on to its next track.
    pub next: bool,
    /// Where the thread says which of the playlist's tracks is heard. Each
    /// order has its own, so what the music before still does is not taken
    /// for the new one's.
    pub heard: Arc<Heard>,
}

/// The track heard, by its place in its playlist, and its tags (`None`: none
/// yet, or no more). The music thread and the module's hold the lock only to
/// put them in and copy them out.
#[derive(Default)]
pub(crate) struct Heard(Mutex<Option<(u32, Arc<Tags>)>>);

impl Heard {
    fn set(&self, track: Option<(u32, Arc<Tags>)>) {
        *self.0.lock().unwrap_or_else(|p| p.into_inner()) = track;
    }

    pub fn get(&self) -> Option<(u32, Arc<Tags>)> {
        self.0.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }
}

/// The playlists by id and the thread that plays them.
pub(crate) struct Music {
    lists: Arc<Mutex<Vec<Arc<Playlist>>>>,
    orders: Mutex<mpsc::Sender<Order>>,
}

impl Music {
    /// The music thread, which reads the tracks through `reader` and hands
    /// the mixer its cues over `hub`. It sleeps while nothing plays, and
    /// ends when this is dropped.
    pub fn start(reader: Reader, hub: Arc<Hub>) -> Arc<Self> {
        let (orders, queue) = mpsc::channel::<Order>();
        let lists: Arc<Mutex<Vec<Arc<Playlist>>>> = Arc::default();
        let known = lists.clone();
        std::thread::Builder::new()
            .name("audio-music".into())
            .spawn(move || {
                ae_threads::place(ae_threads::Role::Background);
                let mut player = Player {
                    files: Files {
                        reader,
                        bad: HashSet::new(),
                    },
                    turns: HashMap::new(),
                    seed: RandomState::new().build_hasher().finish(),
                    decks: Vec::new(),
                };
                loop {
                    let order = if player.decks.is_empty() {
                        queue.recv().map_err(|_| RecvTimeoutError::Disconnected)
                    } else {
                        queue.recv_timeout(TICK)
                    };
                    match order {
                        Ok(o) => {
                            let lists = known.lock().unwrap_or_else(|p| p.into_inner());
                            let list = lists.get(o.playlist as usize).cloned();
                            drop(lists);
                            player.cue(&hub, o, list);
                        }
                        Err(RecvTimeoutError::Timeout) => {}
                        Err(RecvTimeoutError::Disconnected) => break,
                    }
                    player.fill();
                }
            })
            .expect("the music thread");
        Arc::new(Self {
            lists,
            orders: Mutex::new(orders),
        })
    }

    /// The id of `list`: the one it has, if it was defined before (a
    /// reloaded module's playlists go on where they were).
    pub fn playlist(&self, list: &Playlist) -> u32 {
        let mut list = list.clone();
        list.crossfade = if list.crossfade.is_finite() {
            list.crossfade.clamp(0.0, MAX_CROSSFADE)
        } else {
            0.0
        };
        for t in &mut list.tracks {
            t.gain = if t.gain.is_finite() { t.gain } else { 0.0 };
        }
        let mut lists = self.lists.lock().unwrap_or_else(|p| p.into_inner());
        let id = lists.iter().position(|l| **l == list).unwrap_or_else(|| {
            lists.push(Arc::new(list));
            lists.len() - 1
        });
        u32::try_from(id).unwrap_or(MISSING)
    }

    /// The order's instance has this music from now on (an id not given:
    /// none).
    pub fn play(&self, order: Order) {
        // The thread is gone only while the client closes.
        let _ = self.orders.lock().unwrap_or_else(|p| p.into_inner()).send(order);
    }
}

/// The music thread's state.
struct Player {
    files: Files,
    /// Where each playlist is in its tracks.
    turns: HashMap<u32, Turns>,
    seed: u64,
    decks: Vec<Deck>,
}

/// A playlist being played into its ring.
struct Deck {
    /// The instance it plays for.
    generation: u64,
    /// [`Order::heard`].
    heard: Arc<Heard>,
    ring: Arc<Ring>,
    playlist: u32,
    program: Program,
}

impl Player {
    /// Start `list` (`None`: silence) for the order's instance: its ring,
    /// with its first frames, goes to the mixer with the fades.
    fn cue(&mut self, hub: &Hub, order: Order, list: Option<Arc<Playlist>>) {
        let ring = list.map(|list| {
            self.seed = self.seed.wrapping_add(1);
            let seed = self.seed;
            let turns = self
                .turns
                .entry(order.playlist)
                .or_insert_with(|| Turns::new(&list, seed));
            if order.next {
                leave(&mut self.decks, &order, turns);
            }
            turns.start();
            let mut deck = Deck {
                generation: order.generation,
                heard: order.heard.clone(),
                ring: Arc::new(Ring::new()),
                playlist: order.playlist,
                program: Program::new(list),
            };
            deck.fill(turns, &mut self.files, LEAD);
            deck.tell();
            let ring = deck.ring.clone();
            self.decks.push(deck);
            ring
        });
        let cue = Cue {
            generation: order.generation,
            ring,
            fade_out: order.fade_out,
            fade_in: order.fade_in,
        };
        if hub.music.push(cue).is_err() {
            eprintln!("[audio] the mixer takes no music: a change of playlist is lost");
        }
    }

    /// Fill every ring the mixer still plays; free the others.
    fn fill(&mut self) {
        // The only `Arc` left: the mixer let go of the ring.
        self.decks.retain_mut(|d| {
            let plays = Arc::get_mut(&mut d.ring).is_none();
            if !plays {
                d.heard.set(None);
            }
            plays
        });
        for d in &mut self.decks {
            d.tell();
            if let Some(turns) = self.turns.get_mut(&d.playlist) {
                d.fill(turns, &mut self.files, RING);
            }
        }
    }
}

/// The instance's decks of the order's playlist give way to its next track:
/// they open no other track while they fade out, for the new deck has their
/// turns. The next track is the one after the track heard: one that was
/// opened ahead of the mixer, or only fades in yet, is given back.
fn leave(decks: &mut [Deck], order: &Order, turns: &mut Turns) {
    let mut heard = true;
    for d in decks {
        if d.generation == order.generation && d.playlist == order.playlist && !d.program.last {
            // The last such deck is the one that plays.
            heard = d.program.alone <= d.ring.read.load(Ordering::Acquire);
            d.program.last = true;
        }
    }
    if !heard {
        turns.back();
    }
}

impl Deck {
    /// Say which track is heard: the last that began before the mixer's
    /// place in the ring.
    fn tell(&mut self) {
        let read = self.ring.read.load(Ordering::Acquire);
        while let Some((_, track, tags)) = self.program.starts.pop_front_if(|(at, ..)| *at <= read) {
            self.heard.set(Some((track, tags)));
        }
    }

    /// Decode until `frames` mix frames wait in the ring.
    fn fill(&mut self, turns: &mut Turns, files: &mut Files, frames: usize) {
        let mut frame = [0.0; FRAME * 2];
        while !self.ring.done() && self.ring.waiting() < frames {
            let at = self.ring.written.load(Ordering::Relaxed);
            if self.program.frame(at, turns, files, &mut frame) {
                self.ring.push(&frame);
            } else {
                self.ring.done.store(true, Ordering::Release);
            }
        }
    }
}

/// The content's files, and those that did not play (each reported once
/// and left out from then on).
struct Files {
    reader: Reader,
    bad: HashSet<String>,
}

impl Files {
    /// The track at `path`, its first samples decoded.
    fn open(&mut self, path: &str, gain: f32) -> Option<Source> {
        if self.bad.contains(path) {
            return None;
        }
        let open = || -> Result<Source> {
            let bytes = (self.reader)(path).with_context(|| format!("{path}: no such file"))?;
            let mut stream = Stream::open(path, bytes)?;
            let mut source = Source {
                tags: Arc::new(stream.tags()),
                stream: Some(stream),
                gain,
                ahead: VecDeque::new(),
            };
            source.read(1)?;
            ensure!(source.left() > 0, "{path}: no samples");
            Ok(source)
        };
        match open() {
            Ok(s) => Some(s),
            Err(e) => {
                eprintln!("[audio] music: {e:#}");
                self.bad.insert(path.into());
                None
            }
        }
    }
}

/// A track being decoded: the sample frames ahead of its place.
struct Source {
    tags: Arc<Tags>,
    /// `None` once the file ended.
    stream: Option<Stream>,
    gain: f32,
    ahead: VecDeque<(f32, f32)>,
}

impl Source {
    /// Decode until `frames` are ahead, or the file ends.
    fn read(&mut self, frames: usize) -> Result<()> {
        let Self {
            stream, gain, ahead, ..
        } = self;
        while ahead.len() < frames
            && let Some(s) = stream
        {
            // On an error too: what was decoded plays out.
            let more = s.next(|l, r| ahead.push_back((l * *gain, r * *gain)));
            if !matches!(more, Ok(true)) {
                *stream = None;
            }
            more?;
        }
        Ok(())
    }

    fn left(&self) -> usize {
        self.ahead.len()
    }

    /// The frames left are all there are.
    fn ends(&self) -> bool {
        self.stream.is_none()
    }

    fn next(&mut self) -> (f32, f32) {
        self.ahead.pop_front().unwrap_or_default()
    }
}

/// A playlist as one run of samples: its tracks in turn, the end of each
/// faded into the next.
struct Program {
    list: Arc<Playlist>,
    /// The crossfade in sample frames.
    fade: usize,
    now: Option<Source>,
    /// The next track while it fades in: how far, of how many frames.
    next: Option<(Source, usize, usize)>,
    /// No track follows the one playing.
    last: bool,
    /// The mix frame of the ring from which the track opened last plays
    /// alone (`usize::MAX`: it is `next` still).
    alone: usize,
    /// The mix frame of the ring each track begins in (its fade in, too),
    /// and the track with its tags, until it is heard.
    starts: VecDeque<(usize, u32, Arc<Tags>)>,
}

impl Program {
    fn new(list: Arc<Playlist>) -> Self {
        Self {
            fade: (list.crossfade * RATE as f32) as usize,
            list,
            now: None,
            next: None,
            last: false,
            alone: 0,
            starts: VecDeque::new(),
        }
    }

    /// The next track that plays, from mix frame `at` (`None`: the playlist is over, or none of
    /// its tracks does).
    fn open(&mut self, at: usize, turns: &mut Turns, files: &mut Files) -> Option<Source> {
        // Twice through, so that a shuffle dealt again on the way leaves
        // none out.
        for _ in 0..2 * self.list.tracks.len() {
            let track = turns.next()?;
            let t = &self.list.tracks[track];
            if let Some(s) = files.open(&t.path, t.gain) {
                self.starts.push_back((at, track as u32, s.tags.clone()));
                return Some(s);
            }
        }
        None
    }

    /// Its mix frame `at` into `out`; false once it is over.
    fn frame(&mut self, at: usize, turns: &mut Turns, files: &mut Files, out: &mut [f32]) -> bool {
        if self.now.is_none() && !self.last {
            self.now = self.open(at, turns, files);
        }
        // Enough ahead that a track's end is known before its fade begins.
        let ahead = self.fade + FRAME;
        let read = |s: &mut Source, frames| {
            if let Err(e) = s.read(frames) {
                eprintln!("[audio] music: {e:#}: the track ends here");
            }
        };
        let mut any = false;
        for o in out.as_chunks_mut::<2>().0 {
            *o = [0.0; 2];
            while let Some(now) = &mut self.now {
                if now.left() <= self.fade {
                    read(now, ahead);
                }
                if !(now.ends() && now.left() == 0) {
                    break;
                }
                // It ran out: the next, faded in already or from its start.
                self.alone = at;
                self.now = match self.next.take() {
                    Some((s, ..)) => Some(s),
                    None if self.last => None,
                    None => self.open(at, turns, files),
                };
            }
            let Some(now) = &mut self.now else { continue };
            if now.ends() && now.left() <= self.fade && self.next.is_none() && !self.last {
                let total = now.left();
                match self.open(at, turns, files) {
                    Some(s) => {
                        self.next = Some((s, 0, total));
                        self.alone = usize::MAX;
                    }
                    None => self.last = true,
                }
            }
            let Some(now) = &mut self.now else { continue };
            let (mut l, mut r) = now.next();
            if let Some((next, done, total)) = &mut self.next {
                if next.left() == 0 {
                    read(next, FRAME);
                }
                let (sin, cos) =
                    ((*done as f32 + 0.5) / (*total).max(1) as f32 * std::f32::consts::FRAC_PI_2).sin_cos();
                let (nl, nr) = next.next();
                (l, r) = (l * cos + nl * sin, r * cos + nr * sin);
                *done += 1;
            }
            *o = [l, r];
            any = true;
        }
        any
    }
}

/// The order a playlist's tracks play in, and where it is in it. Kept from
/// one time the playlist plays to the next, so it goes on with the track
/// after the last.
struct Turns {
    order: Vec<usize>,
    at: usize,
    repeat: bool,
    shuffle: bool,
    seed: u64,
}

impl Turns {
    fn new(list: &Playlist, seed: u64) -> Self {
        let mut turns = Self {
            order: (0..list.tracks.len()).collect(),
            at: 0,
            repeat: list.flags & REPEAT != 0,
            shuffle: list.flags & SHUFFLE != 0,
            seed,
        };
        turns.deal(None);
        turns
    }

    /// The playlist is put on: one that was played to its end starts over.
    fn start(&mut self) {
        if self.at == self.order.len() {
            self.deal(self.order.last().copied());
        }
    }

    /// The next track (`None`: they all played, and it does not repeat).
    fn next(&mut self) -> Option<usize> {
        if self.at == self.order.len() {
            if !self.repeat {
                return None;
            }
            self.deal(self.order.last().copied());
        }
        let track = self.order.get(self.at).copied();
        self.at += track.is_some() as usize;
        track
    }

    /// The track given last is the next again.
    fn back(&mut self) {
        self.at = self.at.saturating_sub(1);
    }

    /// From the first again, shuffled if it is to be, not beginning with
    /// `last`.
    fn deal(&mut self, last: Option<usize>) {
        self.at = 0;
        if !self.shuffle {
            return;
        }
        for k in (1..self.order.len()).rev() {
            let to = self.random() % (k as u64 + 1);
            self.order.swap(k, to as usize);
        }
        if self.order.len() > 1 && self.order.first().copied() == last {
            let to = 1 + self.random() % (self.order.len() as u64 - 1);
            self.order.swap(0, to as usize);
        }
    }

    /// SplitMix64.
    fn random(&mut self) -> u64 {
        self.seed = self.seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

#[cfg(test)]
#[path = "music_tests.rs"]
mod tests;
