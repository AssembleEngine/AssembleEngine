//! Skirmish's music: which mood it is, and the playlist that goes with it.
//! The engine streams the tracks and does the fades (`ae-render-sdk`'s
//! `audio::playlist`).
//!
//! A set of music is a directory of the content (`audio/music/metal/alexander_nakarada`,
//! `audio/music/metal`) with a pool of tracks for each [`Mood`];
//! `audio/music.json` has what they share ([`Table`]). The player picks the
//! set or none (`--music DIR`, `audio.music`; the HUD's Music dropdown). A track's title and author are
//! its file's tags.
//!
//! The mood ([`Director::step`]):
//!
//! - once the match ended for the observer, `Victory` or `Defeat`, for as
//!   long as the view says so (a rematch ends it); a spectator hears
//!   someone's victory, and a draw, in which both sides lost everything, is
//!   a defeat;
//! - else `Battle` while there is fighting: the effects the player sees or
//!   has on radar, weighed as the din of battle weighs them
//!   (`sound::Player::weight`), come faster than the table's `enter` a
//!   second. The camera does not matter: a base attacked off screen is a
//!   battle. It lasts until they have been slower than `leave` for `hold`
//!   seconds, so a pause in the fighting does not flip the music;
//! - else `Calm`.
//!
//! The debug pause stops the world's sounds, not the music; the fighting
//! before it is then neither over nor going on.

pub use crate::music_table::*;
use crate::outcome::Outcome;
use crate::sound_table::gain;
use ae_render_sdk::audio::{self, Batch, MISSING, Playlist, REPEAT, SHUFFLE};
use ae_render_sdk::content;
use std::cell::{Cell, RefCell};

/// The mood a match that ended `outcome` for the observer leaves.
pub fn after(outcome: Outcome) -> Mood {
    match outcome {
        Outcome::Victory | Outcome::Won(_) => Mood::Victory,
        Outcome::Defeat | Outcome::Draw => Mood::Defeat,
    }
}

/// A change of music to send.
#[derive(Clone, Debug, PartialEq)]
pub struct Change {
    /// [`MISSING`]: none.
    pub playlist: u32,
    pub fade_out: f32,
    pub fade_in: f32,
    /// The playlist plays already: on to its next track.
    pub next: bool,
}

/// The fade of the music the player turns off (seconds).
pub const OFF_FADE: f32 = 0.5;
/// The fades to the next track, when the player asks for it (seconds: out
/// and in).
pub const NEXT_FADES: [f32; 2] = [0.5, 0.2];

/// The module's music state (one per module instance).
pub struct Director {
    table: Table,
    /// The set's directory (`None`: no music).
    set: Option<String>,
    mood: Mood,
    /// The weighed effects of the last seconds, fading over
    /// `Battle::over`.
    activity: f32,
    fighting: bool,
    /// Seconds with less than `Battle::leave`.
    quiet: f32,
    /// What was sent last: the set and the mood.
    playing: Option<(String, Mood)>,
    /// The files of the playlist sent last.
    sent: Vec<String>,
    /// The player asked for the next track.
    skip: bool,
}

impl Director {
    /// Playing the table's default set.
    pub fn new(table: Table) -> Self {
        Self {
            set: Some(table.default.clone()),
            table,
            mood: Mood::Calm,
            activity: 0.0,
            fighting: false,
            quiet: 0.0,
            playing: None,
            sent: Vec::new(),
            skip: false,
        }
    }

    /// Play the set in the content's directory `dir`, or [`OFF`]. A set
    /// elsewhere than in [`SETS`] joins the table; `list` gives the files
    /// under a directory. One without tracks changes nothing and is reported.
    pub fn choose(&mut self, dir: &str, list: impl Fn(&str) -> Vec<String>) {
        if dir == OFF {
            self.set = None;
        } else if self.table.set(dir).is_some() {
            self.set = Some(dir.to_owned());
        } else {
            match self.table.add(dir, list) {
                Ok(dir) => self.set = Some(dir),
                Err(e) => {
                    let dirs: Vec<&str> = self.table.sets.iter().map(|s| s.dir.as_str()).collect();
                    eprintln!(
                        "music: {e}; a set is a directory of the content: {}, or {OFF}",
                        dirs.join(", ")
                    );
                }
            }
        }
    }

    /// Take over `table`, the content read again: what plays plays on, and a
    /// pool that changed is taken when it begins next. Nothing changes if the
    /// set chosen is gone.
    pub fn renew(&mut self, mut table: Table, list: impl Fn(&str) -> Vec<String>) {
        if self.set.as_ref().is_none_or(|dir| table.add(dir, list).is_ok()) {
            self.table = table;
        }
    }

    /// The set playing (`None`: no music).
    pub fn set(&self) -> Option<&Set> {
        self.table.set(self.set.as_deref()?)
    }

    pub fn sets(&self) -> &[Set] {
        &self.table.sets
    }

    /// The next track of the pool that plays (none: nothing).
    pub fn skip(&mut self) {
        self.skip = true;
    }

    /// The file of the track at `at` of the pool sent last.
    pub fn track(&self, at: usize) -> Option<&str> {
        self.sent.get(at).map(String::as_str)
    }

    /// The mood that plays.
    pub fn mood(&self) -> Mood {
        self.mood
    }

    /// Weighed effects a second now.
    pub fn rate(&self) -> f32 {
        self.activity / self.table.battle.over
    }

    /// A frame `dt` seconds after the last (0 in a pause), in which effects
    /// weighing `weight` started, the match ended or not: the change to
    /// send, if there is one. `playlist` gives a playlist's id.
    pub fn step(
        &mut self,
        dt: f32,
        weight: f32,
        ended: Option<Outcome>,
        playlist: impl FnOnce(&Playlist) -> u32,
    ) -> Option<Change> {
        let b = self.table.battle;
        self.activity = self.activity * (-dt.max(0.0) / b.over).exp() + weight.max(0.0);
        let over = self.mood == Mood::Victory || self.mood == Mood::Defeat;
        if ended.is_some() || over {
            // The match's end, and a new one's beginning: no fighting yet.
            (self.activity, self.fighting) = (0.0, false);
        }
        self.quiet = if self.rate() < b.leave { self.quiet + dt } else { 0.0 };
        self.fighting = self.rate() >= b.enter || (self.fighting && self.quiet < b.hold);
        self.mood = match (ended, self.fighting) {
            (Some(outcome), _) => after(outcome),
            (None, true) => Mood::Battle,
            (None, false) => Mood::Calm,
        };
        let want = self.set.clone().map(|s| (s, self.mood));
        // A mood that plays the same tracks as the last one does not begin them
        // again; a change of pool begins another track anyway.
        let same = want == self.playing
            || match (&want, &self.playing) {
                (Some((set, mood)), Some((last, _))) if set == last => {
                    (self.table.set(set)).is_some_and(|s| *s.pools.of(*mood) == self.sent)
                }
                _ => false,
            };
        let next = std::mem::take(&mut self.skip) && want.is_some() && same;
        self.playing = want;
        if same && !next {
            return None;
        }
        self.sent.clear();
        let playing = self.playing.as_ref().and_then(|(s, m)| Some((self.table.set(s)?, m)));
        let Some((set, mood)) = playing else {
            return Some(Change {
                playlist: MISSING,
                fade_out: OFF_FADE,
                fade_in: 0.0,
                next: false,
            });
        };
        let playing = self.table.moods.of(*mood);
        self.sent.clone_from(set.pools.of(*mood));
        let list = Playlist {
            tracks: (self.sent.iter())
                .map(|file| audio::Track {
                    path: file.clone(),
                    gain: gain(playing.level),
                })
                .collect(),
            crossfade: playing.crossfade,
            flags: REPEAT | SHUFFLE,
        };
        let [fade_out, fade_in] = if next {
            NEXT_FADES
        } else {
            [playing.fade_out, playing.fade_in]
        };
        Some(Change {
            playlist: playlist(&list),
            fade_out,
            fade_in,
            next,
        })
    }
}

thread_local! {
    /// `None` inside: no table, so no music.
    static DIRECTOR: RefCell<Option<Option<Director>>> = const { RefCell::new(None) };
    /// The setting was taken.
    static SET: Cell<bool> = const { Cell::new(false) };
    /// The track [`frame`] wrote to the log last.
    static LOGGED: RefCell<String> = const { RefCell::new(String::new()) };
}

/// The module's director, made at its first use from the content's table
/// (with none, or a bad one, there is no music and it says so).
fn with<R>(f: impl FnOnce(&mut Director) -> R) -> Option<R> {
    DIRECTOR.with_borrow_mut(|d| {
        d.get_or_insert_with(|| match Table::load(content::read, content::list) {
            Ok(table) => Some(Director::new(table)),
            Err(e) => {
                eprintln!("{e}: no music");
                None
            }
        })
        .as_mut()
        .map(f)
    })
}

/// The scene is declared with the setting `dir` (`audio.music`), taken the
/// first time: later (a resize) the player's choice stands.
pub fn start(dir: Option<&str>) {
    if !SET.replace(true)
        && let Some(dir) = dir
    {
        choose(dir);
    }
}

/// Once a frame, from the scene ([`Director::step`]): the change, sent.
/// With `log` (`--audio-debug`) it is written to the log too.
pub fn frame(dt: f32, weight: f32, ended: Option<Outcome>, log: bool) {
    if log {
        let now = track().map(|names| names.join(" · ")).unwrap_or_default();
        LOGGED.with_borrow_mut(|last| {
            if !now.is_empty() && *last != now {
                eprintln!("music: {now}");
                *last = now;
            }
        });
    }
    with(|d| {
        let Some(change) = d.step(dt, weight, ended, audio::playlist) else {
            return;
        };
        let mut batch = Batch::default();
        if change.next {
            batch.next_track(change.playlist, change.fade_out, change.fade_in);
        } else {
            batch.music(change.playlist, change.fade_out, change.fade_in);
        }
        batch.submit();
        if log {
            eprintln!(
                "music: {}, {}{} ({:.1} weighed effects a second)",
                d.set().map_or(OFF, Set::name),
                d.mood().name(),
                if change.next { ", next track" } else { "" },
                d.rate()
            );
        }
    });
}

/// The title and the author of the track heard (`None`: none, or not yet).
/// One whose file has no title goes by the file's name.
pub fn track() -> Option<[String; 2]> {
    let at = audio::track()?;
    let [title, by] = audio::tags(at)?;
    if !title.is_empty() {
        return Some([title, by]);
    }
    with(|d| d.track(at).map(|file| [file_name(file), by])).flatten()
}

/// `audio/music/metal/alexander_nakarada/calm/scorched_fields.ogg`: `scorched fields`.
fn file_name(file: &str) -> String {
    let name = file.rsplit('/').next().unwrap_or(file);
    name.rsplit_once('.').map_or(name, |(name, _)| name).replace('_', " ")
}

/// The set playing: its directory and its name ([`OFF`] twice: none).
pub fn set() -> [String; 2] {
    with(|d| d.set().map(entry)).flatten().unwrap_or_else(off)
}

/// Look for the content's sets again: the HUD's Music dropdown opens, and one
/// put there since the start is offered too.
pub fn renew() {
    with(|d| match Table::load(content::read, content::list) {
        Ok(table) => d.renew(table, content::list),
        Err(e) => eprintln!("{e}: the music stays as it was"),
    });
}

/// What the HUD's Music dropdown offers, as [`set`] gives it: the sets, then
/// [`OFF`].
pub fn choices() -> Vec<[String; 2]> {
    let mut all: Vec<_> = with(|d| d.sets().iter().map(entry).collect()).unwrap_or_default();
    all.push(off());
    all
}

fn entry(set: &Set) -> [String; 2] {
    [set.dir.clone(), set.name().to_owned()]
}

fn off() -> [String; 2] {
    [OFF.into(), OFF.into()]
}

/// The HUD's Music dropdown: [`Director::choose`].
pub fn choose(dir: &str) {
    with(|d| d.choose(dir, content::list));
}

/// The HUD's Next track button: [`Director::skip`].
pub fn skip() {
    with(Director::skip);
}

#[cfg(test)]
#[path = "music_tests.rs"]
mod tests;
