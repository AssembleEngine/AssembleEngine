//! The client's sound: SDL's default playback device running `ae_audio`'s
//! mixer, and the output each client module instance gets its sink from
//! (`ae_render::module::AudioOut`). Opened in `run` after the window, and
//! dropped after the render thread stops and before the window.
//!
//! Captures, `--bench`, `--probe-display` and `--no-audio` open no device,
//! nor does a failure to open one (one warning, then no sound).

use ae_audio::timing::{Count, Timing};
use ae_audio::{Audio, Device, Instance, MISSING, Reader, Stats};
use ae_render::module::{AudioOut, AudioSink};
use ae_render_abi::module::audio::{BUS_MUSIC, BUS_UI, BUS_WORLD, Command, MASTER, Playlist};
use anyhow::Context;
use std::sync::Arc;

/// The user's volumes (`--volume`, `--volume-world`, `--volume-ui`,
/// `--volume-music`) at the start, from 0 to 1; the game's HUD may change them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Volumes {
    pub master: f32,
    pub world: f32,
    pub ui: f32,
    pub music: f32,
}

impl Default for Volumes {
    fn default() -> Self {
        Self {
            master: 1.0,
            world: 1.0,
            ui: 1.0,
            music: 1.0,
        }
    }
}

/// A `--volume*` flag's value: a number from 0 to 1.
pub fn volume(flag: &str, text: &str) -> anyhow::Result<f32> {
    text.parse()
        .ok()
        .filter(|v: &f32| (0.0..=1.0).contains(v))
        .with_context(|| format!("{flag} takes a number from 0 to 1, not {text:?}"))
}

/// The window title's piece on the sound: the voices playing against the
/// limit, and the voices stolen and the underruns since the start when
/// there are any.
pub fn title(stats: &Stats) -> String {
    let mut out = format!(" | audio {}/{} voices", stats.voices, stats.limit);
    if stats.stolen > 0 {
        out += &format!(", {} stolen", stats.stolen);
    }
    if stats.underruns > 0 {
        out += &format!(", {} underruns", stats.underruns);
    }
    out
}

/// A window's frames (`AE_AUDIO_STATS=S`): their times against the 10.67 ms
/// of sound each makes, what they mixed, and the mixer's counters since the
/// window before (`was`).
pub fn timing_line(t: &Timing, now: &Stats, was: &Stats) -> String {
    let us = |d: std::time::Duration| d.as_secs_f64() * 1e6;
    let per = |c: &Count| format!("{:.1}/{}", c.sum as f64 / t.frames().max(1) as f64, c.max);
    format!(
        "audio: {} frames, mean/p50/p99/p99.9/max {:.0}/{:.0}/{:.0}/{:.0}/{:.0} µs; a frame's mean/max: {} hrtf calls, {} positioned, {} in the field; {} voices, limit {}, {} stolen, {} dropped, {} over budget, {} underruns",
        t.frames(),
        us(t.mean()),
        us(t.quantile(0.5)),
        us(t.quantile(0.99)),
        us(t.quantile(0.999)),
        us(t.max),
        per(&t.calls),
        per(&t.positioned),
        per(&t.field),
        now.voices,
        now.limit,
        now.stolen - was.stolen,
        now.dropped - was.dropped,
        now.over_budget - was.over_budget,
        now.underruns - was.underruns,
    )
}

/// The open device and the output the scene's module loads take sinks
/// from. Drop it before the window.
pub struct Sound {
    /// Closed (SDL's audio stopped) when dropped: first, so the callback
    /// is gone before the sounds' cache may be freed.
    _device: Device,
    pub out: Arc<Output>,
}

impl Sound {
    /// Open the default playback device, the sounds read through `reader`;
    /// positioned sounds panned for `speakers`, else through `hrtf`; at the
    /// user's `volumes`.
    pub fn open(reader: Reader, speakers: bool, volumes: Volumes) -> anyhow::Result<Self> {
        let (audio, mixer) = Audio::new(reader);
        audio.set_speakers(speakers);
        audio.set_volume(MASTER, volumes.master);
        audio.set_volume(BUS_WORLD, volumes.world);
        audio.set_volume(BUS_UI, volumes.ui);
        audio.set_volume(BUS_MUSIC, volumes.music);
        let device = Device::open(mixer)?;
        Ok(Self {
            _device: device,
            out: Arc::new(Output(audio)),
        })
    }
}

pub struct Output(Audio);

impl Output {
    /// The mixer's counters.
    pub fn stats(&self) -> Stats {
        self.0.stats()
    }

    /// What the device's frames cost since the last `reset`.
    pub fn timing(&self, reset: bool) -> Timing {
        self.0.timing(reset)
    }
}

impl AudioOut for Output {
    fn instance(&self) -> Box<dyn AudioSink> {
        Box::new(Sink(self.0.instance()))
    }
}

/// One module instance's sink; dropping it fades out its voices.
struct Sink(Instance);

impl AudioSink for Sink {
    /// Sounds live under `audio/` (client content, out of the synced hash).
    fn sound(&self, path: &str) -> u32 {
        match ae_vfs::check_audio_path(path) {
            Ok(()) => self.0.sound(path),
            Err(_) => MISSING,
        }
    }

    fn ready(&self, id: u32) -> u32 {
        self.0.ready(id)
    }

    fn length(&self, id: u32) -> f32 {
        self.0.length(id)
    }

    fn playlist(&self, list: &Playlist) -> u32 {
        match list.tracks.iter().all(|t| ae_vfs::check_audio_path(&t.path).is_ok()) {
            true => self.0.playlist(list),
            false => MISSING,
        }
    }

    fn track(&self) -> u32 {
        self.0.track()
    }

    fn tags(&self, track: u32) -> Option<[String; 2]> {
        let tags = self.0.tags(track)?;
        Some([tags.title.clone(), tags.artist.clone()])
    }

    fn volume(&self, bus: u32) -> f32 {
        self.0.volume(bus)
    }

    fn set_volume(&self, bus: u32, volume: f32) {
        self.0.set_volume(bus, volume);
    }

    fn submit(&mut self, batch: &[Command]) {
        self.0.submit(batch);
    }

    fn ended(&mut self, out: &mut Vec<u32>) {
        self.0.ended(out);
    }

    fn end_all(&mut self, fade: f32) {
        self.0.end_all(fade);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ae_render_abi::module::audio::{FLAT, Play};
    use std::time::{Duration, Instant};

    #[test]
    fn a_volume_is_a_number_from_0_to_1() {
        assert_eq!(volume("--volume", "0.25").unwrap(), 0.25);
        assert_eq!(volume("--volume", "0").unwrap(), 0.0);
        assert_eq!(volume("--volume", "1").unwrap(), 1.0);
        for bad in ["1.5", "-0.1", "loud", "NaN", "inf"] {
            let e = volume("--volume-ui", bad).unwrap_err().to_string();
            assert!(e.contains("--volume-ui"), "{e}");
        }
    }

    #[test]
    fn the_title_shows_the_voices_and_only_the_counts_that_happened() {
        let quiet = Stats {
            voices: 12,
            limit: 256,
            ..Stats::default()
        };
        assert_eq!(title(&quiet), " | audio 12/256 voices");
        let busy = Stats {
            voices: 224,
            limit: 224,
            stolen: 31,
            underruns: 2,
            ..Stats::default()
        };
        assert_eq!(title(&busy), " | audio 224/224 voices, 31 stolen, 2 underruns");
    }

    /// Skirmish's explosion from its content, 100 at once around the
    /// listener through the client's sink: the sum clips without the
    /// limiter, and the limiter keeps it under its ceiling, through `hrtf`
    /// and panned.
    #[test]
    fn a_hundred_skirmish_explosions_stay_under_the_limiters_ceiling() {
        use ae_render_abi::module::audio::Listener;
        let render = |speakers: bool, limited: bool| {
            let mut vfs = ae_vfs::Vfs::new();
            vfs.mount(concat!(env!("CARGO_MANIFEST_DIR"), "/../../games/skirmish/content"))
                .unwrap();
            let (audio, mut mixer) = Audio::new(Arc::new(move |path: &str| vfs.read(path).ok()));
            audio.set_speakers(speakers);
            mixer.set_limiter(limited);
            let out = Output(audio);
            let mut sink = out.instance();
            let id = sink.sound("audio/explosion.wav");
            let started = Instant::now();
            while sink.ready(id) == ae_audio::LOADING || (!speakers && !mixer.binaural()) {
                assert!(started.elapsed() < Duration::from_secs(30), "never ready");
                std::thread::sleep(Duration::from_millis(1));
            }
            let mut batch = vec![Command::Listener(Listener {
                pos: [0.0, 10.0, 0.0],
                forward: [0.0, -10.0, -10.0],
                up: [0.0, 1.0, 0.0],
            })];
            for k in 0..100u32 {
                let a = k as f32 * 0.7;
                batch.push(Command::Play(Play {
                    voice: k + 1,
                    sound: id,
                    bus: BUS_WORLD,
                    pos: [20.0 * a.cos(), 0.0, -20.0 + 20.0 * a.sin()],
                    gain: 1.0,
                    pitch: 1.0,
                    priority: 1.0,
                    near: 60.0,
                    ..Play::default()
                }));
            }
            sink.submit(&batch);
            let seconds = sink.length(id);
            let mut samples = vec![0.0; 2 * (seconds * ae_audio::RATE as f32) as usize];
            mixer.render(&mut samples);
            samples
        };
        for speakers in [false, true] {
            // Without the limiter the sum is clamped to ±1.
            let clipped = render(speakers, false).iter().filter(|s| s.abs() >= 1.0).count();
            assert!(
                clipped > 100,
                "speakers {speakers}: the sum clips without the limiter ({clipped})"
            );
            let samples = render(speakers, true);
            let peak = samples.iter().fold(0.0f32, |m, s| m.max(s.abs()));
            let ceiling = ae_audio::limit::CEILING;
            assert!(peak <= ceiling * (1.0 + 1e-5), "speakers {speakers}: peak {peak}");
            assert!(
                peak > 0.8 * ceiling,
                "speakers {speakers}: limited, not silenced ({peak})"
            );
        }
    }

    /// Every file of Skirmish's sound table (`audio/sounds.json`) decodes
    /// through the client's sink; the effects' and the movement hum's and the din's
    /// (played positioned) are mono, so none is mixed down.
    #[test]
    fn every_file_of_skirmishs_sound_table_decodes_and_the_effects_are_mono() {
        let mut vfs = ae_vfs::Vfs::new();
        vfs.mount(concat!(env!("CARGO_MANIFEST_DIR"), "/../../games/skirmish/content"))
            .unwrap();
        let table: serde_json::Value = serde_json::from_slice(&vfs.read("audio/sounds.json").unwrap()).unwrap();
        let files = |part: &str| -> Vec<String> {
            let entries = table[part].as_object().unwrap();
            assert!(!entries.is_empty(), "{part}");
            entries
                .values()
                .flat_map(|e| e["files"].as_array().unwrap().iter())
                .map(|f| f.as_str().unwrap().to_owned())
                .collect()
        };
        // The movement hum's and the din's.
        let loops: Vec<String> = ["movement", "din"]
            .iter()
            .flat_map(|part| table[part]["files"].as_array().expect(part))
            .map(|f| f.as_str().unwrap().to_owned())
            .collect();
        assert!(loops.len() >= 2);
        let (effects, hud) = (files("effects"), files("hud"));
        let positioned: Vec<String> = effects.iter().chain(&loops).cloned().collect();
        for f in &positioned {
            let bytes = vfs.read(f).unwrap();
            assert!(f.ends_with(".wav") && bytes.len() > 44, "{f}");
            assert_eq!(u16::from_le_bytes([bytes[22], bytes[23]]), 1, "{f} is mono");
        }
        let (audio, _mixer) = Audio::new(Arc::new(move |path: &str| vfs.read(path).ok()));
        let out = Output(audio);
        let sink = out.instance();
        for f in positioned.iter().chain(&hud) {
            let id = sink.sound(f);
            let started = Instant::now();
            while sink.ready(id) == ae_audio::LOADING {
                assert!(started.elapsed() < Duration::from_secs(30), "{f} never loaded");
                std::thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(sink.ready(id), ae_audio::READY, "{f}");
            assert!(sink.length(id) > 0.0, "{f}");
        }
    }

    /// Every track of Skirmish's music (`audio/music`) streams through the
    /// client's sink and is heard within its first 10 s, at 48 kHz, so none
    /// is resampled as it plays, and its tags name it as its licence does.
    #[test]
    fn every_track_of_skirmishs_music_plays() {
        use ae_render_abi::module::audio::{Music, Playlist, Track};
        let content = concat!(env!("CARGO_MANIFEST_DIR"), "/../../games/skirmish/content");
        let mut vfs = ae_vfs::Vfs::new();
        vfs.mount(content).unwrap();
        let mut tracks = vfs.under("audio/music").unwrap();
        tracks.retain(|f| f.ends_with(".ogg"));
        let licence = vfs.read_string("audio/music/LICENSE.md").unwrap();
        assert!(tracks.len() >= 8, "{tracks:?}");
        for path in &tracks {
            // The identification header: its rate at byte 12 of the packet.
            let bytes = vfs.read(path).unwrap();
            let at = bytes.windows(7).position(|w| w == b"\x01vorbis").expect("Vorbis");
            let rate = u32::from_le_bytes(bytes[at + 12..at + 16].try_into().unwrap());
            assert_eq!((bytes[at + 11], rate), (2, ae_audio::RATE), "{path}");
        }
        let (audio, mut mixer) = Audio::new(Arc::new(move |path: &str| vfs.read(path).ok()));
        let out = Output(audio);
        let mut sink = out.instance();
        let list = |paths: &[&str]| Playlist {
            tracks: (paths.iter())
                .map(|p| Track {
                    path: p.to_string(),
                    gain: 1.0,
                })
                .collect(),
            ..Playlist::default()
        };
        assert_eq!(sink.playlist(&list(&["data/effects.json"])), MISSING, "only audio/");
        for path in &tracks {
            let playlist = sink.playlist(&list(&[path]));
            sink.submit(&[Command::Music(Music {
                playlist,
                ..Music::default()
            })]);
            let (started, mut heard, mut frame) = (Instant::now(), 0, [0.0f32; 2 * ae_audio::FRAME]);
            // Louder than -40 dBFS for a tenth of a second in all.
            while heard < 10 {
                assert!(started.elapsed() < Duration::from_secs(20), "{path} is not heard");
                mixer.render(&mut frame);
                match frame.iter().any(|s| s.abs() > 0.01) {
                    true => heard += 1,
                    false => std::thread::sleep(Duration::from_micros(200)),
                }
            }
            // Its tags are the title and the author its licence entry gives.
            let named = loop {
                match sink.tags(0) {
                    Some(tags) => break tags,
                    None => std::thread::sleep(Duration::from_millis(1)),
                }
                assert!(started.elapsed() < Duration::from_secs(20), "{path} has no name");
            };
            let entry = format!("| `{}` | [{}](", path.strip_prefix("audio/music/").unwrap(), named[0]);
            let row = licence.lines().find(|l| l.starts_with(&entry)).expect(&entry);
            assert!(row.contains(&format!("| {} |", named[1])), "{named:?}: {row}");
            assert_eq!(sink.tags(1), None, "only the track heard");
        }
    }

    /// Skirmish's click from its content, through the client's sink and
    /// the mixer (no device): it decodes, plays and ends.
    #[test]
    fn the_skirmish_click_plays_through_a_sink() {
        let mut vfs = ae_vfs::Vfs::new();
        vfs.mount(concat!(env!("CARGO_MANIFEST_DIR"), "/../../games/skirmish/content"))
            .unwrap();
        let (audio, mut mixer) = Audio::new(Arc::new(move |path: &str| vfs.read(path).ok()));
        let out = Output(audio);
        let mut sink = out.instance();
        assert_eq!(sink.sound("data/effects.json"), MISSING, "only audio/ holds sounds");
        let id = sink.sound("audio/click.wav");
        let started = Instant::now();
        while sink.ready(id) == ae_audio::LOADING {
            assert!(started.elapsed() < Duration::from_secs(10), "the click never loaded");
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(sink.ready(id), ae_audio::READY);
        assert!((sink.length(id) - 0.03).abs() < 1e-3, "{} s", sink.length(id));

        sink.submit(&[Command::Play(Play {
            voice: 1,
            sound: id,
            bus: BUS_UI,
            flags: FLAT,
            gain: 1.0,
            pitch: 1.0,
            ..Play::default()
        })]);
        let mut samples = vec![0.0; 2 * 4096];
        mixer.render(&mut samples);
        let peak = samples.iter().fold(0.0f32, |m, s| m.max(s.abs()));
        assert!(peak > 0.1, "peak {peak}");
        let mut ended = Vec::new();
        sink.ended(&mut ended);
        assert_eq!(ended, [1], "played out");
    }

    /// Skirmish's movement hum from its content, played as the module
    /// plays it (looping, at gain 0 with a fade-in in the same batch, from
    /// near its end) through the client's sink and the mixer, panned: it
    /// fades in, wraps with no step larger than the loop's own, plays on
    /// past its length, and ends after its stop.
    #[test]
    fn the_skirmish_hum_fades_in_loops_with_no_step_and_ends_after_its_stop() {
        use ae_render_abi::module::audio::{Gain, LOOP, Listener, Stop};
        let mut vfs = ae_vfs::Vfs::new();
        vfs.mount(concat!(env!("CARGO_MANIFEST_DIR"), "/../../games/skirmish/content"))
            .unwrap();
        let (audio, mut mixer) = Audio::new(Arc::new(move |path: &str| vfs.read(path).ok()));
        audio.set_speakers(true);
        let out = Output(audio);
        let mut sink = out.instance();
        let id = sink.sound("audio/hum.wav");
        let started = Instant::now();
        while sink.ready(id) == ae_audio::LOADING {
            assert!(started.elapsed() < Duration::from_secs(30), "never ready");
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(sink.ready(id), ae_audio::READY);
        let length = sink.length(id);
        assert!((length - 2.0).abs() < 1e-3, "{length}");
        sink.submit(&[
            Command::Listener(Listener {
                pos: [0.0, 10.0, 0.0],
                forward: [0.0, -10.0, -10.0],
                up: [0.0, 1.0, 0.0],
            }),
            Command::Play(Play {
                voice: 1,
                sound: id,
                bus: BUS_WORLD,
                flags: LOOP,
                pos: [3.0, 1.0, -8.0],
                gain: 0.0,
                pitch: 1.0,
                priority: 0.3,
                offset: 1.9,
                near: 15.0,
                ..Play::default()
            }),
            Command::Gain(Gain {
                voice: 1,
                gain: 0.3,
                fade: 0.15,
            }),
        ]);
        // 3 s: the loop wraps 0.1 s in and again 2.1 s in.
        const RATE: usize = 48_000;
        let mut mix = vec![0.0f32; 2 * 3 * RATE];
        for chunk in mix.chunks_mut(2 * 512) {
            mixer.render(chunk);
        }
        let left: Vec<f32> = mix.iter().step_by(2).copied().collect();
        let rms = |a: usize, b: usize| (left[a..b].iter().map(|v| v * v).sum::<f32>() / (b - a) as f32).sqrt();
        let start = rms(0, 240);
        let steady = rms(RATE / 5, 3 * RATE);
        assert!(steady > 1e-3, "heard: {steady}");
        assert!(start < 0.2 * steady, "faded in: {start} against {steady}");
        // Played on past its length, as loud as before.
        assert!(rms(2 * RATE + RATE / 5, 3 * RATE) > 0.5 * rms(RATE / 5, RATE));
        let step = |a: usize, b: usize| left[a..b].windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0, f32::max);
        let wrap = 2 * RATE + RATE / 10;
        let seam = step(wrap - 1000, wrap + 1000);
        let elsewhere = step(RATE / 5, wrap - 1000).max(step(wrap + 1000, 3 * RATE));
        assert!(seam <= 1.1 * elsewhere, "the wrap's step {seam} against {elsewhere}");
        sink.submit(&[Command::Stop(Stop { voice: 1, fade: 0.25 })]);
        // 0.5 s, stereo: silent from 0.3 s, after the fade and the
        // limiter's delay.
        let mut tail = vec![0.0f32; RATE];
        for chunk in tail.chunks_mut(2 * 512) {
            mixer.render(chunk);
        }
        assert!(
            tail[2 * (3 * RATE / 10)..].iter().all(|&v| v == 0.0),
            "silent after its fade"
        );
        let mut ended = Vec::new();
        sink.ended(&mut ended);
        assert_eq!(ended, [1]);
    }

    /// Skirmish's shot and explosion from its content, played at a place
    /// on the listener's right through the client's sink: heard from the
    /// right, through `hrtf` and panned.
    #[test]
    fn the_skirmish_shot_and_explosion_are_heard_from_their_side() {
        use ae_render_abi::module::audio::{BUS_WORLD, Listener};
        for speakers in [false, true] {
            let mut vfs = ae_vfs::Vfs::new();
            vfs.mount(concat!(env!("CARGO_MANIFEST_DIR"), "/../../games/skirmish/content"))
                .unwrap();
            let (audio, mut mixer) = Audio::new(Arc::new(move |path: &str| vfs.read(path).ok()));
            audio.set_speakers(speakers);
            let out = Output(audio);
            let mut sink = out.instance();
            let ids = [sink.sound("audio/shot.wav"), sink.sound("audio/explosion.wav")];
            let started = Instant::now();
            while ids.iter().any(|&id| sink.ready(id) == ae_audio::LOADING) || (!speakers && !mixer.binaural()) {
                assert!(started.elapsed() < Duration::from_secs(30), "never ready");
                std::thread::sleep(Duration::from_millis(1));
            }
            for (k, &id) in ids.iter().enumerate() {
                assert_eq!(sink.ready(id), ae_audio::READY);
                sink.submit(&[
                    Command::Listener(Listener {
                        pos: [0.0, 10.0, 0.0],
                        forward: [0.0, -10.0, -10.0],
                        up: [0.0, 1.0, 0.0],
                    }),
                    Command::Play(Play {
                        voice: k as u32 + 1,
                        sound: id,
                        bus: BUS_WORLD,
                        pos: [8.0, 0.0, -10.0],
                        gain: 1.0,
                        pitch: 1.0,
                        near: 20.0,
                        ..Play::default()
                    }),
                ]);
                let mut samples = vec![0.0; 2 * 8192];
                mixer.render(&mut samples);
                let side = |c: usize| samples.iter().skip(c).step_by(2).map(|s| s * s).sum::<f32>();
                // About 30° to the right: the explosion's low rumble has
                // little level difference between the ears (measured 1.45
                // through `hrtf`).
                assert!(
                    side(1) > 1.2 * side(0),
                    "{} (speakers {speakers}): left {} right {}",
                    ["shot", "explosion"][k],
                    side(0),
                    side(1)
                );
            }
        }
    }
}
