//! Sound (`ae_audio` imports, [`ae_render_abi::module::audio`]): name a
//! sound file, then send each frame's commands as one [`Batch`]. Voice
//! handles are the module's own (not 0); [`ended`] says which ended. Music
//! is a [`playlist`], defined once and chosen with [`Batch::music`].
//!
//! Without a sound device, or in a module's host tests, [`sound`] answers
//! [`MISSING`] and every `Play`'s handle ends at once.

pub use ae_render_abi::module::audio::{
    BUS_MUSIC, BUS_UI, BUS_WORLD, Bus, Command, FLAT, Gain, LOOP, Listener, MASTER, MISSING, Move, Music, Pitch, Play,
    Playlist, REPEAT, SHUFFLE, Stop, Track, distance_gain,
};

/// The id of sound file `path` in the content (`audio/...`); the first call
/// starts its decoding. [`MISSING`] without sound.
pub fn sound(path: &str) -> u32 {
    unsafe { host::sound(path.as_ptr() as usize as u32, path.len() as u32) }
}

/// 1 once decoded, 0 while loading, [`MISSING`] if absent or undecodable.
pub fn ready(id: u32) -> u32 {
    unsafe { host::ready(id) }
}

/// The sound's length in seconds (0 until ready).
pub fn length(id: u32) -> f32 {
    unsafe { host::length(id) }
}

/// The id of `list`, for [`Batch::music`]; nothing is decoded until it
/// plays. [`MISSING`] without sound.
pub fn playlist(list: &Playlist) -> u32 {
    let bytes = list.encode();
    unsafe { host::playlist(bytes.as_ptr() as usize as u32, bytes.len() as u32) }
}

/// Which track of the playlist chosen last is heard, by its place in it
/// (`None`: none, or not yet).
pub fn track() -> Option<usize> {
    let track = unsafe { host::track() };
    (track != MISSING).then_some(track as usize)
}

/// The title and the artist in the tags of `track`, the one [`track`] gives,
/// each empty where the file has none (`None`: another is heard by now).
pub fn tags(track: usize) -> Option<[String; 2]> {
    let text = crate::content::whole(|out, cap| unsafe { host::tags(track as u32, out, cap) })?;
    let text = String::from_utf8(text).ok()?;
    let (title, artist) = text.split_once('\n')?;
    Some([title.into(), artist.into()])
}

/// The user's volume of `bus`, or of [`MASTER`], from 0 to 1.
pub fn volume(bus: u32) -> f32 {
    unsafe { host::volume(bus) }
}

/// Set the user's volume of `bus`, or of [`MASTER`]: for the player's own
/// controls. A fade or a balance of the game's is [`Batch::bus`].
pub fn set_volume(bus: u32, volume: f32) {
    unsafe { host::set_volume(bus, volume) }
}

/// One frame's commands, sent in order by [`Batch::submit`].
#[derive(Clone, Debug, Default)]
pub struct Batch {
    bytes: Vec<u8>,
}

impl Batch {
    pub fn push(&mut self, command: Command) -> &mut Self {
        command.encode(&mut self.bytes);
        self
    }

    pub fn play(&mut self, play: Play) -> &mut Self {
        self.push(Command::Play(play))
    }

    pub fn stop(&mut self, voice: u32, fade: f32) -> &mut Self {
        self.push(Command::Stop(Stop { voice, fade }))
    }

    /// Ramp a voice's gain to `gain` over `fade` seconds.
    pub fn gain(&mut self, voice: u32, gain: f32, fade: f32) -> &mut Self {
        self.push(Command::Gain(Gain { voice, gain, fade }))
    }

    pub fn pitch(&mut self, voice: u32, pitch: f32) -> &mut Self {
        self.push(Command::Pitch(Pitch { voice, pitch }))
    }

    /// The module's bus `bus`: its gain (ramped over `fade` seconds) and
    /// its pause.
    pub fn bus(&mut self, bus: u32, gain: f32, fade: f32, paused: bool) -> &mut Self {
        self.push(Command::Bus(Bus {
            bus,
            gain,
            fade,
            paused: paused as u32,
        }))
    }

    /// What the music is from now on ([`Music`]): `playlist`, or
    /// [`MISSING`] for none.
    pub fn music(&mut self, playlist: u32, fade_out: f32, fade_in: f32) -> &mut Self {
        self.push(Command::Music(Music {
            playlist,
            fade_out,
            fade_in,
            next: 0,
        }))
    }

    /// [`Batch::music`], and if `playlist` plays already it goes on to its
    /// next track.
    pub fn next_track(&mut self, playlist: u32, fade_out: f32, fade_in: f32) -> &mut Self {
        self.push(Command::Music(Music {
            playlist,
            fade_out,
            fade_in,
            next: 1,
        }))
    }

    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// Send the batch (nothing when empty) and empty it.
    pub fn submit(&mut self) {
        if !self.bytes.is_empty() {
            unsafe { host::submit(self.bytes.as_ptr() as usize as u32, self.bytes.len() as u32) };
            self.bytes.clear();
        }
    }
}

/// Append the handles that ended since the last call.
pub fn ended(out: &mut Vec<u32>) {
    let n = unsafe { host::ended(0, 0) } as usize;
    if n == 0 {
        return;
    }
    let start = out.len();
    out.resize(start + n, 0);
    let got = unsafe { host::ended(out[start..].as_mut_ptr() as usize as u32, n as u32) } as usize;
    // More may have ended between the calls: then nothing was taken.
    if got > n {
        out.truncate(start);
        ended(out);
    } else {
        out.truncate(start + got);
    }
}

#[cfg(target_family = "wasm")]
mod host {
    #[link(wasm_import_module = "ae_audio")]
    unsafe extern "C" {
        pub fn sound(path: u32, len: u32) -> u32;
        pub fn ready(id: u32) -> u32;
        pub fn length(id: u32) -> f32;
        pub fn playlist(ptr: u32, len: u32) -> u32;
        pub fn track() -> u32;
        pub fn tags(track: u32, out: u32, cap: u32) -> u32;
        pub fn volume(bus: u32) -> f32;
        pub fn set_volume(bus: u32, volume: f32);
        pub fn submit(ptr: u32, len: u32);
        pub fn ended(out: u32, cap: u32) -> u32;
    }
}

/// Outside the engine (a module's host tests) there is no sound.
#[cfg(not(target_family = "wasm"))]
#[allow(clippy::missing_safety_doc)]
mod host {
    use super::MISSING;
    pub unsafe fn sound(_: u32, _: u32) -> u32 {
        MISSING
    }
    pub unsafe fn ready(_: u32) -> u32 {
        MISSING
    }
    pub unsafe fn length(_: u32) -> f32 {
        0.0
    }
    pub unsafe fn playlist(_: u32, _: u32) -> u32 {
        MISSING
    }
    pub unsafe fn track() -> u32 {
        MISSING
    }
    pub unsafe fn tags(_: u32, _: u32, _: u32) -> u32 {
        MISSING
    }
    pub unsafe fn volume(_: u32) -> f32 {
        1.0
    }
    pub unsafe fn set_volume(_: u32, _: f32) {}
    pub unsafe fn submit(_: u32, _: u32) {}
    pub unsafe fn ended(_: u32, _: u32) -> u32 {
        0
    }
}
