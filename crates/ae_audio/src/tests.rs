//! The mixer rendered into buffers, with no device.

use super::*;
use abi::{BUS_UI, FLAT, LOOP, Play, Stop};
use std::sync::Mutex;
use std::time::{Duration, Instant};

fn reader(files: &[(&str, Vec<u8>)]) -> Reader {
    let files: Vec<(String, Vec<u8>)> = files.iter().map(|(p, b)| (p.to_string(), b.clone())).collect();
    Arc::new(move |path: &str| files.iter().find(|(p, _)| p == path).map(|(_, b)| b.clone().into()))
}

/// A mixer without the limiter: these tests check the voices' samples
/// one by one, with no delay (the limiter has its own tests).
fn unlimited(reader: Reader) -> (Audio, Mixer) {
    let (audio, mut mixer) = Audio::new(reader);
    mixer.set_limiter(false);
    (audio, mixer)
}

fn wait_ready(sink: &Instance, id: u32) {
    let started = Instant::now();
    while sink.ready(id) == LOADING {
        assert!(started.elapsed() < Duration::from_secs(10), "the sound never loaded");
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(sink.ready(id), READY);
}

fn play(voice: u32, sound: u32, gain: f32, flags: u32) -> Command {
    Command::Play(Play {
        voice,
        sound,
        bus: BUS_UI,
        flags: FLAT | flags,
        gain,
        pitch: 1.0,
        ..Play::default()
    })
}

fn ended(sink: &mut Instance) -> Vec<u32> {
    let mut out = Vec::new();
    sink.ended(&mut out);
    out
}

/// `frames` stereo sample frames of the mix.
fn render(mixer: &mut Mixer, frames: usize) -> Vec<f32> {
    let mut out = vec![1.0; frames * 2];
    mixer.render(&mut out);
    out
}

#[test]
fn with_no_voice_the_mix_is_silent() {
    let (audio, mut mixer) = unlimited(reader(&[]));
    let _sink = audio.instance();
    // Not a multiple of the frame: the FIFO hands out part frames.
    assert!(render(&mut mixer, 1500).iter().all(|&s| s == 0.0));
    assert!(render(&mut mixer, 7).iter().all(|&s| s == 0.0));
    assert_eq!(audio.stats().frames, 3);
}

#[test]
fn a_voice_is_its_samples_times_its_gain_and_a_stop_ends_it() {
    let samples: Vec<i16> = (0..3000).map(|i| ((i * 37) % 2000 - 1000) as i16 * 16).collect();
    let (audio, mut mixer) = unlimited(reader(&[("audio/a.wav", decode::wav_i16(RATE, 1, &samples))]));
    let mut sink = audio.instance();
    let id = sink.sound("audio/a.wav");
    assert_eq!(sink.sound("audio/a.wav"), id, "one id per path");
    wait_ready(&sink, id);
    assert_eq!(sink.length(id), 3000.0 / RATE as f32);

    sink.submit(&[play(5, id, 0.5, 0)]);
    let out = render(&mut mixer, 1000);
    for (k, s) in samples[..1000].iter().enumerate() {
        let want = *s as f32 / 32768.0 * 0.5;
        assert_eq!([out[2 * k], out[2 * k + 1]], [want, want], "sample {k}");
    }
    assert_eq!(mixer.playing(), 1);
    assert!(ended(&mut sink).is_empty());

    // A stop with no fade ends it at the next frame.
    sink.submit(&[Command::Stop(Stop { voice: 5, fade: 0.0 })]);
    render(&mut mixer, 24 + FRAME);
    assert_eq!(mixer.playing(), 0);
    assert_eq!(ended(&mut sink), [5]);
    assert!(render(&mut mixer, FRAME).iter().all(|&s| s == 0.0));

    // One that plays out ends too, and a stop on a handle not playing does
    // nothing.
    sink.submit(&[play(6, id, 1.0, 0), Command::Stop(Stop { voice: 9, fade: 0.0 })]);
    render(&mut mixer, 3000 + FRAME);
    assert_eq!(ended(&mut sink), [6]);
    assert_eq!(mixer.playing(), 0);
}

#[test]
fn a_play_before_its_sound_is_ready_ends_at_once() {
    // The loader waits on the gate, so the sound is still loading.
    let (open, gate) = std::sync::mpsc::channel::<()>();
    let gate = Mutex::new(gate);
    let bytes = decode::wav_i16(RATE, 1, &[8192; 100]);
    let (audio, mut mixer) = unlimited(Arc::new(move |_: &str| {
        gate.lock().unwrap().recv().ok();
        Some(bytes.clone().into())
    }));
    let mut sink = audio.instance();
    let id = sink.sound("audio/late.wav");
    assert_eq!(sink.ready(id), LOADING);
    assert_eq!(sink.length(id), 0.0);
    sink.submit(&[play(3, id, 1.0, 0)]);
    assert_eq!(ended(&mut sink), [3], "reported before any mixing");
    assert!(render(&mut mixer, FRAME).iter().all(|&s| s == 0.0));
    open.send(()).unwrap();
    wait_ready(&sink, id);

    // An absent file, or an id never given, is MISSING, and its Play ends.
    let (audio2, _) = Audio::new(reader(&[]));
    let mut other = audio2.instance();
    let missing = other.sound("audio/none.wav");
    let started = Instant::now();
    while other.ready(missing) == LOADING && started.elapsed() < Duration::from_secs(10) {
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(other.ready(missing), MISSING);
    assert_eq!(other.ready(77), MISSING);
    other.submit(&[play(4, missing, 1.0, 0), play(5, 77, 1.0, 0)]);
    assert_eq!(ended(&mut other), [4, 5]);
}

#[test]
fn dropping_an_instance_ends_its_voices_and_only_its() {
    let (audio, mut mixer) = unlimited(reader(&[
        ("audio/quarter.wav", decode::wav_i16(RATE, 1, &[8192; 64])),
        ("audio/half.wav", decode::wav_i16(RATE, 1, &[16384; 64])),
    ]));
    let mut a = audio.instance();
    let mut b = audio.instance();
    assert_ne!(a.generation(), b.generation());
    let (quarter, half) = (a.sound("audio/quarter.wav"), b.sound("audio/half.wav"));
    wait_ready(&a, quarter);
    wait_ready(&b, half);
    // The same handle in each instance names its own voice.
    a.submit(&[play(1, quarter, 1.0, LOOP)]);
    b.submit(&[play(1, half, 1.0, LOOP)]);
    // A loop rises over its first 10 ms.
    render(&mut mixer, FRAME);
    assert!(render(&mut mixer, FRAME).iter().all(|&s| s == 0.75));
    assert_eq!(mixer.playing(), 2);

    drop(a);
    // The dropped instance's voice fades over 50 ms (5 frames) and ends.
    render(&mut mixer, 6 * FRAME);
    assert_eq!(mixer.playing(), 1);
    assert!(render(&mut mixer, FRAME).iter().all(|&s| s == 0.5));
    assert!(ended(&mut b).is_empty());

    // A trap's end_all ends the rest, reported.
    b.end_all(0.0);
    render(&mut mixer, FRAME);
    assert_eq!(mixer.playing(), 0);
    assert_eq!(ended(&mut b), [1]);
    assert!(render(&mut mixer, FRAME).iter().all(|&s| s == 0.0));
}

#[test]
fn a_play_on_a_playing_handle_replaces_its_voice() {
    let (audio, mut mixer) = unlimited(reader(&[("audio/quarter.wav", decode::wav_i16(RATE, 1, &[8192; 64]))]));
    let mut sink = audio.instance();
    let id = sink.sound("audio/quarter.wav");
    wait_ready(&sink, id);
    sink.submit(&[play(2, id, 1.0, LOOP)]);
    render(&mut mixer, FRAME);
    sink.submit(&[play(2, id, 2.0, LOOP)]);
    // The old voice fades over 5 ms (240 samples) under the new one.
    render(&mut mixer, FRAME);
    assert_eq!(mixer.playing(), 1);
    assert!(render(&mut mixer, FRAME).iter().all(|&s| s == 0.5));
    assert!(ended(&mut sink).is_empty(), "the handle lives on");
}

#[test]
fn a_stereo_voice_plays_its_two_channels() {
    let samples: Vec<i16> = (0..200).map(|i| if i % 2 == 0 { 8192 } else { -16384 }).collect();
    let (audio, mut mixer) = unlimited(reader(&[("audio/st.wav", decode::wav_i16(RATE, 2, &samples))]));
    let mut sink = audio.instance();
    let id = sink.sound("audio/st.wav");
    wait_ready(&sink, id);
    sink.submit(&[play(1, id, 0.5, 0)]);
    let out = render(&mut mixer, 100);
    for k in 0..100 {
        assert_eq!([out[2 * k], out[2 * k + 1]], [0.125, -0.25], "frame {k}");
    }
}

#[test]
fn a_stereo_file_played_with_a_position_is_downmixed_and_warned_about() {
    let samples: Vec<i16> = (0..200).map(|i| if i % 2 == 0 { 8192 } else { -16384 }).collect();
    let (audio, mut mixer) = unlimited(reader(&[
        ("audio/st.wav", decode::wav_i16(RATE, 2, &samples)),
        ("audio/mono.wav", decode::wav_i16(RATE, 1, &[8192; 100])),
        ("audio/st2.wav", decode::wav_i16(RATE, 2, &samples)),
    ]));
    // Panned, so the mix is plain arithmetic: a voice at the listener is
    // heard straight ahead, cos(π/4) on each side.
    audio.set_speakers(true);
    let mut sink = audio.instance();
    let (stereo, mono) = (sink.sound("audio/st.wav"), sink.sound("audio/mono.wav"));
    wait_ready(&sink, stereo);
    wait_ready(&sink, mono);
    let positioned = |voice, sound| {
        Command::Play(Play {
            voice,
            sound,
            gain: 0.5,
            pitch: 1.0,
            ..Play::default()
        })
    };

    // Flat, it stays stereo and nothing is said.
    sink.submit(&[play(1, stereo, 0.5, 0)]);
    render(&mut mixer, FRAME);
    assert!(!audio.sounds().downmixed(stereo));

    // With a position: (0.25 - 0.5) / 2, times the gain, the same on both
    // sides; the warning is noted once for the file.
    sink.submit(&[positioned(2, stereo), positioned(3, mono)]);
    let out = render(&mut mixer, 100);
    let want = (-0.0625 + 0.125) * std::f32::consts::FRAC_1_SQRT_2;
    for k in 0..100 {
        assert!((out[2 * k] - want).abs() < 1e-6, "frame {k}: {}", out[2 * k]);
        assert_eq!(out[2 * k], out[2 * k + 1], "frame {k}");
    }
    assert!(audio.sounds().downmixed(stereo));
    assert!(!audio.sounds().downmixed(mono), "a mono file needs no downmix");

    // Played with a position again, it is mixed down again but not warned
    // about again: the first positioned `Play` took the warning.
    sink.submit(&[positioned(4, stereo)]);
    render(&mut mixer, 100);
    assert!(!audio.sounds().downmix(stereo), "warned a second time");

    // The warning's edge on its own: once for a file, then never.
    let other = sink.sound("audio/st2.wav");
    wait_ready(&sink, other);
    assert!(audio.sounds().downmix(other), "the first downmix warns");
    assert!(!audio.sounds().downmix(other), "the second does not");
    assert!(audio.sounds().downmixed(other));
}

#[test]
fn an_ogg_file_at_44_1_khz_plays_at_48_khz() {
    let bytes = include_bytes!("../fixtures/vorbis_44k_mono.ogg").to_vec();
    let (audio, mut mixer) = unlimited(reader(&[("audio/tone.ogg", bytes)]));
    let mut sink = audio.instance();
    let id = sink.sound("audio/tone.ogg");
    wait_ready(&sink, id);
    // 2,205 frames at 44.1 kHz: 2,400 at 48 kHz, 50 ms.
    assert_eq!(sink.length(id), 2400.0 / RATE as f32);
    sink.submit(&[play(1, id, 1.0, 0)]);
    let out = render(&mut mixer, 2400);
    assert!(out.iter().any(|s| s.abs() > 0.3), "it is heard");
    render(&mut mixer, FRAME);
    assert_eq!(ended(&mut sink), [1]);
}

#[test]
fn a_gain_or_offset_not_finite_ends_the_play_and_the_mix_stays_finite() {
    let (audio, mut mixer) = unlimited(reader(&[
        ("audio/zero.wav", decode::wav_i16(RATE, 1, &[0; 64])),
        ("audio/quarter.wav", decode::wav_i16(RATE, 1, &[8192; 64])),
    ]));
    let mut sink = audio.instance();
    let (zero, quarter) = (sink.sound("audio/zero.wav"), sink.sound("audio/quarter.wav"));
    wait_ready(&sink, zero);
    wait_ready(&sink, quarter);
    let mut far = play(4, quarter, 1.0, LOOP);
    if let Command::Play(p) = &mut far {
        p.offset = f32::NAN;
    }
    sink.submit(&[
        play(1, quarter, 1.0, LOOP),
        play(2, zero, f32::NAN, LOOP),
        play(3, zero, f32::INFINITY, LOOP),
        far,
    ]);
    assert_eq!(ended(&mut sink), [2, 3, 4], "refused at the sink");
    // A loop rises over its first 10 ms.
    render(&mut mixer, FRAME);
    assert!(render(&mut mixer, FRAME).iter().all(|&s| s == 0.25));

    // Past the sink, the mixer silences a sample that is not finite rather
    // than hand it to the device.
    let pushed = sink.link.commands.push(mix::Op::Play {
        handle: 5,
        sound: sink.sounds.get(zero).unwrap(),
        bus: abi::BUS_WORLD,
        looped: true,
        mono: false,
        gain: f32::INFINITY,
        pitch: 1.0,
        priority: 0.0,
        offset: 0.0,
        place: None,
    });
    assert!(pushed.is_ok());
    assert!(render(&mut mixer, FRAME).iter().all(|&s| s == 0.0));
    assert_eq!(mixer.playing(), 2);

    // A Stop whose fade is not finite stops at once.
    sink.submit(&[Command::Stop(Stop {
        voice: 1,
        fade: f32::NAN,
    })]);
    render(&mut mixer, FRAME);
    assert_eq!(mixer.playing(), 1);
    assert_eq!(ended(&mut sink), [1]);
}

/// A sink with `quarter.wav` ready, and its id.
fn quarter() -> (Audio, Mixer, Instance, u32) {
    let (audio, mixer) = unlimited(reader(&[("audio/quarter.wav", decode::wav_i16(RATE, 1, &[8192; 64]))]));
    let sink = audio.instance();
    let id = sink.sound("audio/quarter.wav");
    wait_ready(&sink, id);
    (audio, mixer, sink, id)
}

fn stop(voice: u32) -> Command {
    Command::Stop(Stop { voice, fade: 0.0 })
}

#[test]
fn a_full_queue_drops_plays_and_carries_stops() {
    let (audio, mut mixer, mut sink, id) = quarter();
    sink.submit(&[play(2, id, 1.0, LOOP)]);
    render(&mut mixer, FRAME);
    assert_eq!(mixer.playing(), 1);

    // The queue full (no frame mixed), a Play is dropped and ends, a Stop
    // waits.
    sink.submit(&vec![stop(9999); mix::COMMANDS]);
    sink.submit(&[play(3, id, 1.0, LOOP), stop(2)]);
    assert_eq!(ended(&mut sink), [3]);
    assert_eq!(audio.stats().dropped, 1);
    render(&mut mixer, FRAME);
    assert_eq!(mixer.playing(), 1, "the stop is still carried");
    // The next batch sends it first: the Play after it is not stopped.
    sink.submit(&[play(2, id, 2.0, LOOP)]);
    render(&mut mixer, FRAME);
    assert_eq!(mixer.playing(), 1);
    assert!(ended(&mut sink).is_empty(), "stopped, then played again");
    assert!(render(&mut mixer, FRAME).iter().all(|&s| s == 0.5));

    // The carry keeps one Stop per handle and at most COMMANDS of them.
    sink.submit(&vec![stop(9999); mix::COMMANDS]);
    sink.submit(&vec![stop(2); 10_000]);
    assert_eq!(sink.carry.stops.len(), 1);
    let many: Vec<Command> = (100..100 + mix::COMMANDS as u32 + 1).map(stop).collect();
    sink.submit(&many);
    assert_eq!(sink.carry.stops.len(), mix::COMMANDS);
    assert_eq!(audio.stats().unsent, 2, "voice 2 kept, two of the new ones not");
    // An end_all covers every Stop as fast.
    sink.end_all(0.0);
    assert!(sink.carry.stops.is_empty());
    assert_eq!(sink.carry.end_all, Some(0.0));
    render(&mut mixer, FRAME);
    sink.submit(&[]);
    render(&mut mixer, FRAME);
    assert_eq!(mixer.playing(), 0);
    assert_eq!(ended(&mut sink), [2]);
}

#[test]
fn an_instance_the_mixer_never_took_carries_nothing() {
    // The first instance is attached (waiting for the mixer's next frame).
    let (audio, _mixer, _first, id) = quarter();
    let mut others: Vec<Instance> = (1..mix::LINKS).map(|_| audio.instance()).collect();
    let mut last = audio.instance();
    assert!(!last.attached);
    last.submit(&[play(1, id, 1.0, 0)]);
    assert_eq!(ended(&mut last), [1]);
    last.submit(&vec![stop(1); 2 * mix::COMMANDS]);
    last.end_all(0.0);
    assert!(last.carry.stops.is_empty() && last.carry.end_all.is_none());
    others.clear();
}

#[test]
fn a_play_with_no_free_voice_ends_at_once() {
    let (audio, mut mixer, mut sink, id) = quarter();
    let plays: Vec<Command> = (1..=VOICES as u32 + 1).map(|v| play(v, id, 0.0, LOOP)).collect();
    sink.submit(&plays);
    render(&mut mixer, FRAME);
    assert_eq!(mixer.playing(), VOICES);
    assert_eq!(ended(&mut sink), [VOICES as u32 + 1]);
    assert_eq!(audio.stats().dropped, 1);
}

#[test]
fn ended_handles_wait_when_the_instance_does_not_take_them() {
    let (audio, mut mixer, mut sink, id) = quarter();
    // Plays past their sound's end end as soon as the mixer takes them.
    let past = |from: u32| -> Vec<Command> {
        (from..from + mix::COMMANDS as u32)
            .map(|v| {
                let mut c = play(v, id, 1.0, 0);
                if let Command::Play(p) = &mut c {
                    p.offset = 1.0;
                }
                c
            })
            .collect()
    };
    sink.submit(&past(1));
    render(&mut mixer, FRAME);
    sink.submit(&past(1 + mix::COMMANDS as u32));
    render(&mut mixer, FRAME);
    // The ended queue holds COMMANDS + POOL, the mixer's pending list
    // POOL more; the rest are lost.
    let room = mix::COMMANDS + POOL;
    assert_eq!(audio.stats().lost, (2 * mix::COMMANDS - room - POOL) as u64);
    let first = ended(&mut sink);
    assert_eq!(first, (1..=room as u32).collect::<Vec<_>>());
    render(&mut mixer, FRAME);
    let pending = ended(&mut sink);
    assert_eq!(pending, (room as u32 + 1..=(room + POOL) as u32).collect::<Vec<_>>());
}
