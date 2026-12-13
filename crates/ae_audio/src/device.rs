//! SDL3's default playback device: a stream of 48 kHz `f32` stereo whose
//! callback runs the [`Mixer`] on SDL's audio thread.
//!
//! Open it on the main thread after the window (SDL wants its init there)
//! and drop it before the window, whose drop calls `SDL_Quit`. SDL moves
//! the stream when the default device changes, and converts if the device
//! runs another rate.

use crate::mix::Mixer;
use crate::{FRAME, RATE};
use anyhow::{Result, bail};
use sdl3_sys::everything as sdl;
use std::ffi::{CStr, c_int, c_void};

/// What the callback owns.
struct Callback {
    mixer: Mixer,
    /// Interleaved stereo samples, filled and handed to SDL in turns.
    scratch: Vec<f32>,
}

/// The open device. Not `Send`: opened and closed on the main thread.
pub struct Device {
    stream: *mut sdl::SDL_AudioStream,
    callback: *mut Callback,
}

fn sdl_error() -> String {
    // Safety: SDL_GetError returns a valid C string (possibly empty).
    unsafe { CStr::from_ptr(sdl::SDL_GetError()) }
        .to_string_lossy()
        .into_owned()
}

/// SDL's audio thread asks for `additional` more bytes.
unsafe extern "C" fn feed(user: *mut c_void, stream: *mut sdl::SDL_AudioStream, additional: c_int, _total: c_int) {
    // Safety: `user` is the `Callback` the device owns; SDL runs this on
    // one thread at a time and not after the stream is destroyed.
    let callback = unsafe { &mut *user.cast::<Callback>() };
    let mut bytes = additional.max(0) as usize;
    while bytes > 0 {
        let samples = (bytes.div_ceil(4).div_ceil(2) * 2).min(callback.scratch.len());
        let out = &mut callback.scratch[..samples];
        callback.mixer.render(out);
        // Safety: `out` is `samples` initialised `f32`s.
        unsafe { sdl::SDL_PutAudioStreamData(stream, out.as_ptr().cast(), (samples * 4) as c_int) };
        bytes = bytes.saturating_sub(samples * 4);
    }
}

impl Device {
    /// Start SDL's audio subsystem and play `mixer` on the default
    /// device, timing its frames by the wall clock (the voice limit under
    /// load, the underrun count). An error names SDL's reason (no device,
    /// no server).
    pub fn open(mut mixer: Mixer) -> Result<Self> {
        let start = std::time::Instant::now();
        mixer.set_clock(Some(Box::new(move || start.elapsed())));
        unsafe {
            if !sdl::SDL_InitSubSystem(sdl::SDL_INIT_AUDIO) {
                bail!("SDL's audio subsystem: {}", sdl_error());
            }
            let spec = sdl::SDL_AudioSpec {
                format: sdl::SDL_AUDIO_F32,
                channels: 2,
                freq: RATE as c_int,
            };
            let callback = Box::into_raw(Box::new(Callback {
                mixer,
                scratch: vec![0.0; FRAME * 2 * 4],
            }));
            let stream = sdl::SDL_OpenAudioDeviceStream(
                sdl::SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK,
                &spec,
                Some(feed),
                callback.cast(),
            );
            if stream.is_null() {
                let error = sdl_error();
                drop(Box::from_raw(callback));
                sdl::SDL_QuitSubSystem(sdl::SDL_INIT_AUDIO);
                bail!("the default playback device: {error}");
            }
            let device = Self { stream, callback };
            if !sdl::SDL_ResumeAudioStreamDevice(stream) {
                bail!("starting the playback device: {}", sdl_error());
            }
            Ok(device)
        }
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        unsafe {
            // Stops the callback (waits for a running one) before the
            // mixer is freed.
            sdl::SDL_DestroyAudioStream(self.stream);
            drop(Box::from_raw(self.callback));
            sdl::SDL_QuitSubSystem(sdl::SDL_INIT_AUDIO);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Opens the machine's default playback device and plays silence for
    /// a moment: needs a sound server, so it is not run by default.
    #[test]
    #[ignore = "opens the default playback device"]
    fn the_default_device_opens_and_runs_the_mixer() -> Result<()> {
        let (audio, mixer) = crate::Audio::new(std::sync::Arc::new(|_: &str| None));
        let device = Device::open(mixer)?;
        std::thread::sleep(std::time::Duration::from_millis(200));
        drop(device);
        assert!(audio.stats().frames > 0, "the callback mixed frames");
        Ok(())
    }
}
