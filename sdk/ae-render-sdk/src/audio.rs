//! Sound (`ae_audio` imports, [`ae_render_abi::module::audio`]): name a
//! sound file, then send each frame's commands as one [`Batch`]. Voice
//! handles are the module's own (not 0); [`ended`] says which ended.
//!
//! Without a sound device, or in a module's host tests, [`sound`] answers
//! [`MISSING`] and every `Play`'s handle ends at once.

pub use ae_render_abi::module::audio::{
    BUS_MUSIC, BUS_UI, BUS_WORLD, Bus, Command, FLAT, Gain, LOOP, Listener, MISSING, Move, Pitch, Play, Stop,
    distance_gain,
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
    pub unsafe fn submit(_: u32, _: u32) {}
    pub unsafe fn ended(_: u32, _: u32) -> u32 {
        0
    }
}
