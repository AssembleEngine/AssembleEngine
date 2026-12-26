//! What a mix frame costs, with no device (docs/PLAN.md § Sound, step 9).
//! A benchmark: run it on an idle machine.
//!
//! ```sh
//! cargo run --release -p ae_audio --example mix_cost [-- SET.bin ...]
//! ```
//!
//! Each scene of looping noise voices is mixed flat out, then paced: a
//! frame, then a sleep to the next 10.67 ms, as a device's thread runs
//! (cold caches, a clocked-down core). A frame over budget steals voices
//! for good: a row with `stolen` above 0 is not its scene's cost. Then one `hrtf` call alone, with
//! the embedded HRIR set and each `SET.bin` (`ae-tool hrir --taps 513`),
//! in turns.

use ae_audio::timing::Timing;
use ae_audio::{Audio, FRAME, LOADING, Mixer, NEAREST, RATE, binaural, decode};
use ae_render_abi::module::audio::{self as abi, Command, Listener, Move, Play};
use std::sync::Arc;
use std::time::{Duration, Instant};

fn noise(n: usize) -> Vec<i16> {
    let mut x = 1u32;
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((x >> 16) as i16) / 4
        })
        .collect()
}

#[derive(Clone, Copy)]
struct Scene {
    name: &'static str,
    voices: u32,
    speakers: bool,
    /// Every frame the nearest [`NEAREST`] change places with as many from
    /// the field, so every slot convolves.
    churn: bool,
}

/// Voice `k`'s place in frame `frame`: on a slow ring, the first
/// [`NEAREST`] near and the rest far.
fn place(s: &Scene, k: u32, frame: u32) -> [f32; 3] {
    let n = NEAREST as u32;
    let rank = if s.churn && frame % 2 == 1 {
        (k + n) % s.voices
    } else {
        k
    };
    let a = k as f32 * 2.4 + frame as f32 * 0.002;
    let d = if rank < n { 15.0 } else { 200.0 } + k as f32 * 0.1;
    [d * a.cos(), (k % 7) as f32 - 3.0, d * a.sin()]
}

fn scene(s: &Scene, frames: u32, paced: bool) -> (Timing, u64) {
    let bytes = decode::wav_i16(RATE, 1, &noise(RATE as usize));
    let (audio, mut mixer): (Audio, Mixer) = Audio::new(Arc::new(move |_: &str| Some(bytes.clone().into())));
    audio.set_speakers(s.speakers);
    let start = Instant::now();
    mixer.set_clock(Some(Box::new(move || start.elapsed())));
    let mut sink = audio.instance();
    let sound = sink.sound("audio/noise.wav");
    while sink.ready(sound) == LOADING || !mixer.binaural() {
        assert!(start.elapsed() < Duration::from_secs(30), "never ready");
        std::thread::sleep(Duration::from_millis(1));
    }
    let mut batch = vec![Command::Listener(Listener {
        pos: [0.0; 3],
        forward: [0.0, 0.0, -1.0],
        up: [0.0, 1.0, 0.0],
    })];
    batch.extend((0..s.voices).map(|k| {
        Command::Play(Play {
            voice: k + 1,
            sound,
            bus: abi::BUS_WORLD,
            flags: abi::LOOP,
            pos: place(s, k, 0),
            gain: 0.2,
            pitch: 1.0,
            priority: 1.0,
            offset: (k % 50) as f32 * 0.02,
            near: 10.0,
            ..Play::default()
        })
    }));
    sink.submit(&batch);
    let period = Duration::from_secs_f64(FRAME as f64 / RATE as f64);
    let mut out = vec![0.0; 2 * FRAME];
    let mut next = Instant::now();
    for frame in 1..=frames + 50 {
        if frame == 51 {
            // The warm-up's frames are not counted.
            audio.timing(true);
        }
        let moves: Vec<Command> = (0..s.voices)
            .map(|k| {
                Command::Move(Move {
                    voice: k + 1,
                    pos: place(s, k, frame),
                })
            })
            .collect();
        sink.submit(&moves);
        if paced {
            next += period;
            std::thread::sleep(next.saturating_duration_since(Instant::now()));
        }
        mixer.render(std::hint::black_box(&mut out));
    }
    let stats = audio.stats();
    assert_eq!(stats.panics, 0);
    (audio.timing(true), stats.stolen)
}

/// The median and 99th percentile of `n` single `hrtf` calls.
fn call(processor: &mut hrtf::HrtfProcessor, taps: usize, n: usize) -> (f64, f64) {
    let source: Vec<f32> = noise(FRAME).iter().map(|&s| s as f32 / 32768.0).collect();
    let mut out = vec![(0.0, 0.0); FRAME];
    let mut history = vec![0.0; 2 * (taps - 1)];
    let mut times: Vec<f64> = (0..n)
        .map(|i| {
            let dir = |i: usize| {
                let a = i as f32 * 0.01;
                hrtf::Vec3::new(a.cos(), 0.2, a.sin())
            };
            let begun = Instant::now();
            processor.process_samples(hrtf::HrtfContext {
                source: &source,
                output: &mut out,
                new_sample_vector: dir(i + 1),
                prev_sample_vector: dir(i),
                new_gain: 1.0,
                prev_gain: 1.0,
                history: &mut history,
            });
            begun.elapsed().as_secs_f64() * 1e6
        })
        .collect();
    std::hint::black_box(&out);
    times.sort_unstable_by(f64::total_cmp);
    (times[n / 2], times[n * 99 / 100])
}

fn main() {
    let heads = |name, voices| Scene {
        name,
        voices,
        speakers: false,
        churn: false,
    };
    let pan = |name, voices| Scene {
        speakers: true,
        ..heads(name, voices)
    };
    let n = NEAREST as u32;
    let scenes = [
        heads("headphones, no voice", 0),
        heads("headphones, 8 direct", 8),
        heads("headphones, 16 direct", 16),
        heads("headphones, 32 direct", 32),
        heads("headphones, 64 voices", 64),
        heads("headphones, nearest + 1 in the field", n + 1),
        heads("headphones, 128 voices", 128),
        heads("headphones, 256 voices", 256),
        Scene {
            churn: true,
            ..heads("headphones, 256 voices, all slots", 256)
        },
        pan("speakers, 32 voices", 32),
        pan("speakers, 256 voices", 256),
    ];
    let us = |d: Duration| d.as_secs_f64() * 1e6;
    println!("a frame is {FRAME} samples, 10667 µs; NEAREST {NEAREST}");
    for paced in [false, true] {
        println!("\n{}", if paced { "paced" } else { "flat out" });
        println!(
            "| scene | voices | hrtf calls | mean | p50 | p99 | max | stolen |\n|---|---|---|---|---|---|---|---|"
        );
        for s in &scenes {
            let (t, stolen) = scene(s, if paced { 1000 } else { 5000 }, paced);
            println!(
                "| {} | {:.1} | {:.1} | {:.0} | {:.0} | {:.0} | {:.0} | {stolen} |",
                s.name,
                t.positioned.sum as f64 / t.frames() as f64,
                t.calls.sum as f64 / t.frames() as f64,
                us(t.mean()),
                us(t.quantile(0.5)),
                us(t.quantile(0.99)),
                us(t.max)
            );
        }
    }
    let embedded = binaural::load();
    let mut sets = vec![("embedded".to_string(), embedded.processor, embedded.taps)];
    for path in std::env::args().skip(1) {
        let file = std::fs::File::open(&path).expect("the HRIR set opens");
        let sphere = hrtf::HrirSphere::new(std::io::BufReader::new(file), RATE).expect("the HRIR set loads");
        let taps = sphere.len();
        sets.push((path, hrtf::HrtfProcessor::new(sphere, FRAME), taps));
    }
    println!("\none hrtf call, µs");
    for round in 0..4 {
        for (name, processor, taps) in &mut sets {
            let (p50, p99) = call(processor, *taps, 20_000);
            println!("round {round}: {taps} taps: p50 {p50:.2}, p99 {p99:.2} ({name})");
        }
    }
}
