//! Positioned voices rendered offline, on the embedded HRIR set: the
//! listener's frame, `hrtf` and panning, distance, the nearest voices
//! (docs/PLAN.md § Sound, Coordinates and Steps, step 3).

use super::*;
use abi::{BUS_WORLD, Listener, Move, Play};
use std::time::{Duration, Instant};

pub(crate) fn reader(files: Vec<(&str, Vec<u8>)>) -> Reader {
    let files: Vec<(String, Vec<u8>)> = files.into_iter().map(|(p, b)| (p.to_string(), b)).collect();
    Arc::new(move |path: &str| files.iter().find(|(p, _)| p == path).map(|(_, b)| b.clone().into()))
}

/// White noise from a fixed seed (16-bit).
pub(crate) fn noise(n: usize) -> Vec<i16> {
    let mut x = 0x1234_5678u32;
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((x >> 16) as i16) / 2
        })
        .collect()
}

/// One sample at full scale at `at`, zeros to `len`.
pub(crate) fn click(len: usize, at: usize) -> Vec<i16> {
    let mut s = vec![0; len];
    s[at] = i16::MAX;
    s
}

pub(crate) struct Rig {
    pub audio: Audio,
    pub mixer: Mixer,
    pub sink: Instance,
    pub sound: u32,
}

/// A mixer playing mono `samples` as `audio/s.wav`; with `binaural`, once
/// the loader has handed `hrtf` over, else panned.
pub(crate) fn rig(samples: &[i16], binaural: bool) -> Rig {
    let (rig, _) = rigs(&[samples], binaural);
    rig
}

/// [`rig`] with one mono sound per entry of `files` (`audio/s.wav`,
/// `audio/1.wav`, ...); their ids, the first also in `Rig::sound`.
pub(crate) fn rigs(files: &[&[i16]], binaural: bool) -> (Rig, Vec<u32>) {
    let path = |i: usize| {
        if i == 0 {
            "audio/s.wav".to_string()
        } else {
            format!("audio/{i}.wav")
        }
    };
    let names: Vec<String> = (0..files.len()).map(path).collect();
    let bytes = names
        .iter()
        .zip(files)
        .map(|(n, s)| (n.as_str(), decode::wav_i16(RATE, 1, s)))
        .collect();
    let (audio, mut mixer) = Audio::new(reader(bytes));
    // The voices' arithmetic with no delay (the limiter has its own tests).
    mixer.set_limiter(false);
    audio.set_speakers(!binaural);
    let sink = audio.instance();
    let sounds: Vec<u32> = names.iter().map(|n| sink.sound(n)).collect();
    let started = Instant::now();
    while sounds.iter().any(|&s| sink.ready(s) == LOADING) || (binaural && !mixer.binaural()) {
        assert!(started.elapsed() < Duration::from_secs(30), "never ready");
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(sounds.iter().all(|&s| sink.ready(s) == READY));
    let rig = Rig {
        audio,
        mixer,
        sink,
        sound: sounds[0],
    };
    (rig, sounds)
}

pub(crate) fn listener(pos: [f32; 3], forward: [f32; 3]) -> Command {
    Command::Listener(Listener {
        pos,
        forward,
        up: [0.0, 1.0, 0.0],
    })
}

pub(crate) fn at(voice: u32, sound: u32, pos: [f32; 3], gain: f32) -> Command {
    Command::Play(Play {
        voice,
        sound,
        bus: BUS_WORLD,
        pos,
        gain,
        pitch: 1.0,
        near: 10.0,
        ..Play::default()
    })
}

/// `frames` sample frames as (left, right).
pub(crate) fn render(mixer: &mut Mixer, frames: usize) -> (Vec<f32>, Vec<f32>) {
    let mut out = vec![0.0; 2 * frames];
    mixer.render(&mut out);
    out.as_chunks::<2>().0.iter().map(|s| (s[0], s[1])).unzip()
}

pub(crate) fn energy(x: &[f32]) -> f64 {
    x.iter().map(|&s| s as f64 * s as f64).sum()
}

/// The first sample at half the peak.
fn onset(x: &[f32]) -> usize {
    let peak = x.iter().fold(0.0f32, |m, s| m.max(s.abs()));
    x.iter().position(|s| s.abs() >= 0.5 * peak).unwrap_or(usize::MAX)
}

/// The share of the energy in the first difference: a crude measure of
/// the high band.
fn brightness(x: &[f32]) -> f64 {
    let diff: Vec<f32> = x.windows(2).map(|w| w[1] - w[0]).collect();
    energy(&diff) / energy(x)
}

pub(crate) fn ended(sink: &mut Instance) -> Vec<u32> {
    let mut out = Vec::new();
    sink.ended(&mut out);
    out
}

#[test]
fn a_source_hard_left_is_louder_and_earlier_on_the_left() {
    let mut r = rig(&click(64, 0), true);
    r.sink.submit(&[
        listener([0.0; 3], [0.0, 0.0, -1.0]),
        at(1, r.sound, [-2.0, 0.0, 0.0], 1.0),
    ]);
    let (l, rr) = render(&mut r.mixer, 2 * FRAME);
    let ratio = energy(&l) / energy(&rr);
    assert!(ratio > 10.0, "left/right energy {ratio}");
    assert!(onset(&l) + 20 < onset(&rr), "onsets {} and {}", onset(&l), onset(&rr));
    // SADIE's direct sound arrives at tap 88 or later (§ The mix, Latency).
    assert!(onset(&l) >= 80, "left onset {}", onset(&l));
}

/// Energy (left, right) of noise heard from `pos` by a listener at the
/// origin facing `forward`.
fn sides(binaural: bool, forward: [f32; 3], pos: [f32; 3]) -> (f64, f64) {
    let mut r = rig(&noise(8 * FRAME), binaural);
    r.sink.submit(&[listener([0.0; 3], forward), at(1, r.sound, pos, 0.5)]);
    let (l, rr) = render(&mut r.mixer, 4 * FRAME);
    (energy(&l), energy(&rr))
}

#[test]
fn a_source_on_the_listeners_right_is_louder_on_the_right_in_both_modes() {
    for binaural in [true, false] {
        // Facing −z, right is +x.
        let (l, r) = sides(binaural, [0.0, 0.0, -1.0], [3.0, 0.0, 0.0]);
        assert!(r > 4.0 * l, "binaural {binaural}: {l} {r}");
        // Facing +x, right is forward × up = +z; +x is ahead, balanced.
        let (l, r) = sides(binaural, [1.0, 0.0, 0.0], [0.0, 0.0, 3.0]);
        assert!(r > 4.0 * l, "binaural {binaural}, facing +x: {l} {r}");
        let (l, r) = sides(binaural, [1.0, 0.0, 0.0], [3.0, 0.0, 0.0]);
        assert!((l / r - 1.0).abs() < 0.5, "binaural {binaural}, ahead: {l} {r}");
    }
}

/// The ears' frame as the camera has it: `right = forward × up`, the
/// first row of `look_at_rh`'s view (checked against the renderer's
/// camera in `ae_render`'s `terrain::camera` tests).
#[test]
fn the_listeners_right_is_forward_cross_up() {
    let head = space::Head::new([1.0, 2.0, 3.0], [0.0, -1.0, -1.0], [0.0, 1.0, 0.0]).unwrap();
    let k = std::f32::consts::FRAC_1_SQRT_2;
    let close = |a: [f32; 3], b: [f32; 3]| (0..3).all(|i| (a[i] - b[i]).abs() < 1e-6);
    assert!(close(head.right, [1.0, 0.0, 0.0]), "{:?}", head.right);
    assert!(close(head.up, [0.0, k, -k]), "{:?}", head.up);
    assert!(close(head.forward, [0.0, -k, -k]), "{:?}", head.forward);
    let (dir, d) = head.locate([2.0, 2.0, 3.0]);
    assert!(close(dir, [1.0, 0.0, 0.0]) && (d - 1.0).abs() < 1e-6, "{dir:?} {d}");
    // Not finite, no direction, or forward along up: ignored.
    assert!(space::Head::new([f32::NAN, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]).is_none());
    assert!(space::Head::new([0.0; 3], [0.0; 3], [0.0, 1.0, 0.0]).is_none());
    assert!(space::Head::new([0.0; 3], [0.0, 2.0, 0.0], [0.0, 1.0, 0.0]).is_none());
}

#[test]
fn straight_up_and_down_sample_the_poles() {
    let sphere = binaural::sphere();
    let nearest = |d: [f32; 3]| {
        sphere
            .points()
            .iter()
            .max_by(|a, b| {
                let dot = |p: &hrtf::HrirPoint| p.pos.x * d[0] + p.pos.y * d[1] + p.pos.z * d[2];
                dot(a).total_cmp(&dot(b))
            })
            .unwrap()
    };
    // The +90° point, measured, and the −90° point, which SADIE
    // interpolated from its −81° ring.
    assert!(
        nearest([0.0, 1.0, 0.0]).pos.y > 0.9999,
        "{:?}",
        nearest([0.0, 1.0, 0.0]).pos
    );
    assert!(
        nearest([0.0, -1.0, 0.0]).pos.y < -0.9999,
        "{:?}",
        nearest([0.0, -1.0, 0.0]).pos
    );
    assert_eq!(sphere.points().len(), 202);
    assert_eq!(sphere.len(), 257, "the taps, kept through hrtf's resampling at 48 kHz");
    // An impulse from straight above (below) the listener renders as the
    // pole's HRIR: the lookup lands on the pole vertex, not on a face of
    // the ring next to it. The vertex is about 0.04° off the axis (y is
    // 0.9999997), so its neighbours take a few tenths of a percent.
    let unit = i16::MAX as f32 / 32768.0;
    for y in [1.0, -1.0] {
        let mut r = rig(&click(64, 0), true);
        r.sink
            .submit(&[listener([0.0; 3], [0.0, 0.0, -1.0]), at(1, r.sound, [0.0, y, 0.0], 1.0)]);
        let (l, rr) = render(&mut r.mixer, 2 * FRAME);
        for (out, left) in [(&l, true), (&rr, false)] {
            // The largest difference from each point's HRIR, as a share
            // of that HRIR's peak.
            let mut off: Vec<(f32, f32)> = sphere
                .points()
                .iter()
                .map(|p| {
                    let h = if left { p.left_hrir() } else { p.right_hrir() };
                    let peak = h.iter().fold(0.0f32, |m, s| m.max(s.abs()));
                    let worst = (0..2 * FRAME)
                        .map(|i| (out[i] - unit * h.get(i).copied().unwrap_or(0.0)).abs())
                        .fold(0.0f32, f32::max);
                    (worst / peak, p.pos.y)
                })
                .collect();
            off.sort_by(|a, b| a.0.total_cmp(&b.0));
            let (best, next) = (off[0], off[1]);
            assert!(
                best.1 * y > 0.9999 && best.0 < 0.01 && next.0 > 10.0 * best.0,
                "y {y}, left {left}: the closest HRIRs (share off, their y) {:?}",
                &off[..3]
            );
        }
    }
}

#[test]
fn no_lookup_misses_on_the_corners_the_guard_the_axes_and_the_sweeps() {
    let b = binaural::load();
    let sphere = b.processor.hrtf_sphere();
    let mut dirs = Vec::new();
    let k = 1.0 / 3f32.sqrt();
    for x in [-k, k] {
        for y in [-k, k] {
            for z in [-k, k] {
                dirs.push([x, y, z]);
            }
        }
    }
    dirs.push(space::AHEAD);
    for axis in 0..3 {
        for s in [-1.0, 1.0] {
            let mut d = [0.0; 3];
            d[axis] = s;
            dirs.push(d);
        }
    }
    for i in 0..3600 {
        let (s, c) = (i as f32 * 0.1).to_radians().sin_cos();
        dirs.extend([[c, s, 0.0], [0.0, c, s], [s, 0.0, c]]);
    }
    let missed: Vec<_> = dirs
        .iter()
        .filter(|d| {
            let (mut l, mut r) = (Vec::<rustfft::num_complex::Complex<f32>>::new(), Vec::new());
            sphere.sample_bilinear(&mut l, &mut r, hrtf::Vec3::new(d[0], d[1], d[2]));
            l.is_empty() || r.is_empty()
        })
        .collect();
    assert!(missed.is_empty(), "{} misses, the first {:?}", missed.len(), missed[0]);
}

#[test]
fn distance_lowers_the_level_and_the_high_band() {
    let heard = |distance: f32| {
        let mut r = rig(&noise(8 * FRAME), true);
        r.sink.submit(&[
            listener([0.0; 3], [0.0, 0.0, -1.0]),
            at(1, r.sound, [0.0, 0.0, -distance], 1.0),
        ]);
        let (l, _) = render(&mut r.mixer, 6 * FRAME);
        // Past the first frames (the HRIR's delay).
        let l = &l[2 * FRAME..];
        (energy(l), brightness(l))
    };
    let (near, far, farther) = (heard(5.0), heard(2000.0), heard(8000.0));
    // r / d: 10 / 2000 is −46 dB; the air's low-pass (about 2.7 kHz at
    // 2 km, `AIR_SCALE`) takes more of white noise (measured before the
    // scale, at 200 m and r / d −26 dB: −34.2 dB in all).
    let drop = 10.0 * (far.0 / near.0).log10();
    assert!((-56.0..-52.0).contains(&drop), "{drop} dB at 2 km");
    assert!(
        far.1 < 0.5 * near.1,
        "the high band: {} near, {} at 2 km",
        near.1,
        far.1
    );
    assert!(
        farther.0 < far.0 && farther.1 < far.1,
        "{farther:?} at 8 km, {far:?} at 2 km"
    );
}

#[test]
fn the_air_cutoff_follows_its_table() {
    // The table's points at a tenth of the air's thickness.
    let k = 1.0 / space::AIR_SCALE;
    assert_eq!(space::air_cutoff(3.0 * k), None, "near sources are not filtered");
    for (d, fc) in [(101.0, 4000.0), (303.0, 2000.0), (638.0, 1000.0)] {
        let got = space::air_cutoff(d * k).unwrap();
        assert!((got / fc - 1.0).abs() < 1e-3, "{got} Hz at {} m", d * k);
    }
    let mut last = f32::MAX;
    for d in [6.0, 10.0, 20.0, 50.0, 100.0, 300.0, 1000.0, 3000.0, 1e5] {
        let fc = space::air_cutoff(d * k).unwrap();
        assert!(fc < last && fc >= 100.0, "{fc} Hz at {} m", d * k);
        last = fc;
    }
    assert!(space::air_coefficient(1.0) == 1.0 && space::air_coefficient(500.0 * k) < 0.3);
    // At 300 m, about 7.8 kHz (real air: 2 kHz).
    assert!(space::air_cutoff(300.0).unwrap() > 7000.0);
    // Equal power across the pan.
    for x in [-1.0, -0.3, 0.0, 0.7, 1.0] {
        let (l, r) = space::pan([x, 0.0, 0.0]);
        assert!((l * l + r * r - 1.0).abs() < 1e-6);
    }
}

#[test]
fn a_zero_direction_renders_as_straight_ahead() {
    let heard = |pos: [f32; 3]| {
        let mut r = rig(&noise(4 * FRAME), true);
        r.sink
            .submit(&[listener([4.0, 1.0, 2.0], [0.0, 0.0, -1.0]), at(1, r.sound, pos, 1.0)]);
        render(&mut r.mixer, 3 * FRAME)
    };
    // At the listener, and one metre ahead (both within the reference
    // distance and unfiltered).
    let (l0, r0) = heard([4.0, 1.0, 2.0]);
    let (l1, r1) = heard([4.0, 1.0, 1.0]);
    assert!(energy(&l0) > 0.0);
    assert_eq!((l0, r0), (l1, r1));
}

#[test]
fn a_position_not_finite_ends_the_play() {
    let mut r = rig(&noise(FRAME), false);
    r.sink.submit(&[at(1, r.sound, [f32::NAN, 0.0, 0.0], 1.0)]);
    assert_eq!(ended(&mut r.sink), [1]);
    // A Move to nowhere is ignored: the voice stays where it was.
    r.sink.submit(&[
        at(2, r.sound, [1.0, 0.0, 0.0], 1.0),
        Command::Move(Move {
            voice: 2,
            pos: [0.0, f32::INFINITY, 0.0],
        }),
    ]);
    let (l, rr) = render(&mut r.mixer, FRAME);
    assert!(energy(&rr) > 4.0 * energy(&l));
}

#[test]
fn a_turn_of_the_listener_and_a_move_change_the_side() {
    let mut r = rig(&noise(16 * FRAME), false);
    r.sink.submit(&[
        listener([0.0; 3], [0.0, 0.0, -1.0]),
        at(1, r.sound, [5.0, 0.0, 0.0], 1.0),
    ]);
    let side = |r: &mut Rig| {
        // The ramp's frame, then a frame at rest.
        render(&mut r.mixer, FRAME);
        let (l, rr) = render(&mut r.mixer, FRAME);
        energy(&rr) / energy(&l)
    };
    assert!(side(&mut r) > 4.0, "on the right");
    r.sink.submit(&[listener([0.0; 3], [0.0, 0.0, 1.0])]);
    assert!(side(&mut r) < 0.25, "turned around: on the left");
    r.sink.submit(&[Command::Move(Move {
        voice: 1,
        pos: [-5.0, 0.0, 0.0],
    })]);
    assert!(side(&mut r) > 4.0, "moved across: on the right again");
}

/// A handle past those of the voices that hold the nearest.
const EXTRA: u32 = NEAREST as u32 + 1;

#[test]
fn only_the_nearest_are_heard_directly_and_the_rest_through_the_field() {
    let mix = |extra: bool| {
        let mut r = rig(&noise(2 * FRAME), false);
        let mut batch = vec![listener([0.0; 3], [0.0, 0.0, -1.0])];
        for k in 0..NEAREST as u32 {
            // All within 9 m: louder than the extra one, however many.
            batch.push(at(k + 1, r.sound, [(k % 16) as f32 - 8.0, 0.0, -2.0], 0.05));
        }
        if extra {
            // Quieter than every other: in the field, straight ahead.
            batch.push(at(EXTRA, r.sound, [0.0, 0.0, -2.0], 0.01));
        }
        r.sink.submit(&batch);
        let out = render(&mut r.mixer, FRAME);
        (out, r)
    };
    let (without, _) = mix(false);
    let (with, mut r) = mix(true);
    // The voice past the nearest adds its field's decode: two cardioids, alike for a
    // source ahead, `(W ± Y) / 2 · PAN_GAIN` with Y = 0.
    let samples = noise(2 * FRAME);
    for (i, &sample) in samples[..FRAME].iter().enumerate() {
        let expected = sample as f32 / 32768.0 * 0.01 * 0.5 * field::PAN_GAIN;
        for (w, n) in [(with.0[i], without.0[i]), (with.1[i], without.1[i])] {
            assert!(
                (w - n - expected).abs() < 1e-6,
                "sample {i}: {} against {expected}",
                w - n
            );
        }
    }
    assert_eq!(r.mixer.playing(), NEAREST + 1);
    // It plays on and ends with the others.
    render(&mut r.mixer, 2 * FRAME);
    let mut gone = ended(&mut r.sink);
    gone.sort_unstable();
    assert_eq!(gone.len(), NEAREST + 1);
    assert!(gone.contains(&EXTRA));
    drop(r.audio);
}

/// The first `frames` sample frames of one `hrtf` voice of `samples` at
/// `pos`, alone in a new mixer.
pub(crate) fn alone(samples: &[i16], pos: [f32; 3], frames: usize) -> (Vec<f32>, Vec<f32>) {
    let mut r = rig(samples, true);
    r.sink
        .submit(&[listener([0.0; 3], [0.0, 0.0, -1.0]), at(1, r.sound, pos, 1.0)]);
    render(&mut r.mixer, frames)
}

#[test]
fn tails_take_no_place_among_the_nearest() {
    // `NEAREST` voices play a frame of silence through `hrtf` and end: the
    // next frame they are tails. A shot started then is heard from its
    // first sample, as if it were alone.
    let shot = noise(2 * FRAME);
    let (mut r, sounds) = rigs(&[&vec![0; FRAME], &shot], true);
    let mut batch = vec![listener([0.0; 3], [0.0, 0.0, -1.0])];
    for k in 0..NEAREST as u32 {
        batch.push(at(k + 1, sounds[0], [k as f32 - 8.0, 0.0, -1.0], 1.0));
    }
    r.sink.submit(&batch);
    render(&mut r.mixer, FRAME);
    assert_eq!(r.mixer.playing(), NEAREST, "all in their tails");
    let pos = [3.0, 0.0, -20.0];
    r.sink.submit(&[at(99, sounds[1], pos, 1.0)]);
    let heard = render(&mut r.mixer, 2 * FRAME);
    assert!(energy(&heard.0) > 0.0);
    assert_eq!(heard, alone(&shot, pos, 2 * FRAME));
    let mut gone = ended(&mut r.sink);
    gone.sort_unstable();
    assert_eq!(gone, (1..=NEAREST as u32).collect::<Vec<_>>());
}

#[test]
fn a_voice_back_among_the_nearest_fades_in_through_hrtf() {
    // `NEAREST` silent voices 2 m away hold the nearest; a noise 500 m away is
    // in the field, faint. Then it comes to 3 m and one silent voice
    // leaves: it takes that slot, its history filled from what it played,
    // and fades in over the frame while its field copy fades out.
    let (mut r, sounds) = rigs(&[&vec![0; 8 * FRAME], &noise(8 * FRAME)], true);
    let mut batch = vec![listener([0.0; 3], [0.0, 0.0, -1.0])];
    for k in 0..NEAREST as u32 {
        batch.push(at(k + 1, sounds[0], [k as f32 - 8.0, 0.0, -2.0], 1.0));
    }
    batch.push(at(99, sounds[1], [0.0, 0.0, -500.0], 1.0));
    r.sink.submit(&batch);
    let (far, _) = render(&mut r.mixer, FRAME);
    assert!(energy(&far) > 0.0, "the 17th is heard through the field");
    r.sink.submit(&[
        Command::Move(Move {
            voice: 99,
            pos: [-3.0, 0.0, 0.0],
        }),
        Command::Move(Move {
            voice: 1,
            pos: [0.0, 0.0, -900.0],
        }),
    ]);
    let (back, _) = render(&mut r.mixer, FRAME);
    let (steady, _) = render(&mut r.mixer, FRAME);
    assert!(back.iter().chain(&steady).all(|s| s.is_finite()));
    let half = |x: &[f32]| energy(&x[..FRAME / 2]) / energy(&x[FRAME / 2..]);
    // The ramp from silence: the first half far quieter than the second
    // (about 1 to 7); a frame later the halves are alike.
    assert!(half(&back) < 0.4, "coming back: {}", half(&back));
    assert!((0.5..2.0).contains(&half(&steady)), "steady: {}", half(&steady));
    assert!(energy(&far) < 1e-3 * energy(&steady), "500 m against 3 m");
    assert!(back[0].abs() < 0.05 * steady.iter().fold(0.0f32, |m, s| m.max(s.abs())));
}

#[test]
fn a_reused_voice_starts_with_a_clear_history() {
    // A noise plays through `hrtf`, stops, plays out its tail and ends.
    // A new voice then takes its voice (and a slot that convolved it):
    // it renders exactly as alone.
    let click_at = click(2 * FRAME, 40);
    let (mut r, sounds) = rigs(&[&noise(8 * FRAME), &click_at], true);
    r.sink.submit(&[
        listener([0.0; 3], [0.0, 0.0, -1.0]),
        at(1, sounds[0], [2.0, 0.0, -1.0], 1.0),
    ]);
    render(&mut r.mixer, 2 * FRAME);
    r.sink.submit(&[Command::Stop(abi::Stop { voice: 1, fade: 0.0 })]);
    // The stop, the tail, and the end.
    render(&mut r.mixer, 2 * FRAME);
    assert_eq!(ended(&mut r.sink), [1]);
    assert_eq!(r.mixer.playing(), 0);
    let pos = [-2.0, 1.0, -1.0];
    r.sink.submit(&[at(2, sounds[1], pos, 1.0)]);
    let heard = render(&mut r.mixer, 2 * FRAME);
    assert_eq!(heard, alone(&click_at, pos, 2 * FRAME));
}

#[test]
fn a_newcomer_takes_a_slot_with_its_history_cleared() {
    // A noise and silent voices hold the nearest. The noise moves far
    // off as one more silent voice starts near: the noise fades out through
    // its slot over a frame and goes on in the field. A frame later a click
    // started near (louder than the rest, so one silent voice leaves for
    // the field, silent) takes the noise's slot, whose history still holds
    // the noise. The click adds what it renders alone, to float rounding.
    let click_at = click(2 * FRAME, 40);
    let pos = [-2.0, 1.0, -1.0];
    let run = |with_click: bool| {
        let silence = vec![0; 8 * FRAME];
        let (mut r, sounds) = rigs(&[&noise(8 * FRAME), &silence, &click_at], true);
        let mut batch = vec![
            listener([0.0; 3], [0.0, 0.0, -1.0]),
            at(1, sounds[0], [2.0, 0.0, -1.0], 1.0),
        ];
        for k in 1..NEAREST as u32 {
            batch.push(at(k + 1, sounds[1], [k as f32 - 8.0, 0.0, -2.0], 1.0));
        }
        r.sink.submit(&batch);
        let (l, _) = render(&mut r.mixer, 2 * FRAME);
        assert!(energy(&l) > 0.0);
        r.sink.submit(&[
            Command::Move(Move {
                voice: 1,
                pos: [0.0, 0.0, -900.0],
            }),
            at(EXTRA, sounds[1], [1.0, 0.0, 1.0], 1.0),
        ]);
        render(&mut r.mixer, FRAME);
        if with_click {
            r.sink.submit(&[at(EXTRA + 1, sounds[2], pos, 1.1)]);
        }
        let heard = render(&mut r.mixer, 2 * FRAME);
        assert_eq!(r.mixer.playing(), NEAREST + 1 + with_click as usize);
        heard
    };
    let with = run(true);
    let without = run(false);
    let (l, rr) = alone(&click_at, pos, 2 * FRAME);
    for i in 0..2 * FRAME {
        assert!((with.0[i] - without.0[i] - 1.1 * l[i]).abs() < 1e-5, "left {i}");
        assert!((with.1[i] - without.1[i] - 1.1 * rr[i]).abs() < 1e-5, "right {i}");
    }
    assert!(energy(&l) > 0.1);
}

#[test]
fn switching_modes_mid_play_keeps_the_voices_playing() {
    let mut r = rig(&noise(6 * FRAME), true);
    let mut batch = vec![listener([0.0; 3], [0.0, 0.0, -1.0])];
    for k in 0..NEAREST as u32 + 2 {
        batch.push(at(k + 1, r.sound, [k as f32 - 9.0, 0.0, -3.0], 0.05));
    }
    r.sink.submit(&batch);
    for speakers in [false, true, false, true, false] {
        r.audio.set_speakers(speakers);
        let (l, rr) = render(&mut r.mixer, FRAME);
        assert!(l.iter().chain(&rr).all(|s| s.is_finite()));
        assert!(energy(&l) > 0.0 && energy(&rr) > 0.0, "speakers {speakers}");
    }
    render(&mut r.mixer, 3 * FRAME);
    assert_eq!(ended(&mut r.sink).len(), NEAREST + 2);
    assert_eq!(r.mixer.playing(), 0);
}

#[test]
fn near_sets_the_level_and_falls_back_to_10_m() {
    let heard = |near: f32| {
        let mut r = rig(&noise(4 * FRAME), false);
        r.sink.submit(&[
            listener([0.0; 3], [0.0, 0.0, -1.0]),
            Command::Play(Play {
                voice: 1,
                sound: r.sound,
                bus: BUS_WORLD,
                pos: [10.0, 0.0, -40.0],
                gain: 1.0,
                pitch: 1.0,
                near,
                ..Play::default()
            }),
        ]);
        render(&mut r.mixer, 3 * FRAME)
    };
    let ten = heard(10.0);
    assert_eq!(ten, heard(abi::NEAR));
    for fallback in [0.0, -5.0, f32::NAN, f32::INFINITY] {
        assert_eq!(heard(fallback), ten, "near {fallback}");
    }
    // 20 m against 10 m, the source past both: twice the amplitude.
    let twenty = heard(20.0);
    let ratio = energy(&twenty.0) / energy(&ten.0);
    assert!((ratio - 4.0).abs() < 1e-3, "{ratio}");
}

#[test]
fn an_hrtf_voice_ends_after_its_tail() {
    // The click at its last sample: its convolution runs into the next
    // frame.
    let mut r = rig(&click(FRAME, FRAME - 1), true);
    r.sink.submit(&[
        listener([0.0; 3], [0.0, 0.0, -1.0]),
        at(1, r.sound, [-1.0, 0.0, -1.0], 1.0),
    ]);
    let (l, _) = render(&mut r.mixer, FRAME);
    assert!(ended(&mut r.sink).is_empty(), "the tail still plays");
    assert_eq!(r.mixer.playing(), 1);
    let (l2, _) = render(&mut r.mixer, FRAME);
    assert!(
        energy(&l2) > 10.0 * energy(&l),
        "the tail: {} then {}",
        energy(&l),
        energy(&l2)
    );
    render(&mut r.mixer, FRAME);
    assert_eq!(ended(&mut r.sink), [1]);
    assert_eq!(r.mixer.playing(), 0);
}

#[test]
fn a_full_queue_carries_the_last_listener() {
    let mut r = rig(&noise(4 * FRAME), false);
    r.sink.submit(&[
        at(1, r.sound, [5.0, 0.0, 0.0], 1.0),
        listener([0.0; 3], [0.0, 0.0, -1.0]),
    ]);
    render(&mut r.mixer, FRAME);
    // Fill the queue with no frame mixed, then turn the listener twice:
    // only the last turn is carried, and it arrives.
    let fill: Vec<Command> = (0..mix::COMMANDS)
        .map(|_| listener([0.0; 3], [0.0, 0.0, -1.0]))
        .collect();
    r.sink.submit(&fill);
    r.sink.submit(&[listener([0.0; 3], [1.0, 0.0, 0.0])]);
    r.sink.submit(&[listener([0.0; 3], [0.0, 0.0, 1.0])]);
    render(&mut r.mixer, FRAME);
    r.sink.submit(&[]);
    render(&mut r.mixer, FRAME);
    let (l, rr) = render(&mut r.mixer, FRAME);
    assert!(energy(&l) > 4.0 * energy(&rr), "turned around: the source on the left");
}

#[test]
fn a_plays_cutoff_dulls_it_and_none_or_a_bad_one_changes_nothing() {
    let heard = |binaural: bool, z: f32, cutoff: f32| {
        let mut r = rig(&noise(4 * FRAME), binaural);
        r.sink.submit(&[
            listener([0.0; 3], [0.0, 0.0, -1.0]),
            Command::Play(Play {
                voice: 1,
                sound: r.sound,
                bus: BUS_WORLD,
                pos: [0.0, 0.0, z],
                gain: 1.0,
                pitch: 1.0,
                cutoff,
                ..Play::default()
            }),
        ]);
        render(&mut r.mixer, 3 * FRAME)
    };
    // Near (no air filter), panned and through `hrtf`: the cutoff is the
    // only filter.
    for binaural in [false, true] {
        let near = |cutoff| heard(binaural, -5.0, cutoff);
        let open = near(0.0);
        for none in [-1.0, f32::NAN, f32::INFINITY, 20_000.0, 30_000.0] {
            assert_eq!(near(none), open, "cutoff {none}, binaural {binaural}");
        }
        let muffled = near(600.0);
        // Past the first frame (the HRIR's delay).
        let (o, m) = (&open.0[FRAME..], &muffled.0[FRAME..]);
        let (bright, dull) = (brightness(o), brightness(m));
        // Measured: the high band's share falls to 0.098 of it panned and
        // 0.106 through `hrtf`; the energy to 0.030 and 0.028.
        assert!(
            dull < 0.15 * bright,
            "binaural {binaural}: the high band {bright} open, {dull} at 600 Hz"
        );
        assert!(energy(m) < 0.05 * energy(o), "binaural {binaural}");
        // Below the floor it is the floor: 100 Hz.
        assert_eq!(near(10.0), near(100.0), "binaural {binaural}");
    }
    // The lower of the two filters: at 800 m the air's (about 770 Hz)
    // is lower than 15 kHz, so that cutoff changes nothing there.
    for binaural in [false, true] {
        assert_eq!(heard(binaural, -800.0, 15_000.0), heard(binaural, -800.0, 0.0));
        assert_ne!(heard(binaural, -800.0, 300.0), heard(binaural, -800.0, 0.0));
    }
}

#[test]
fn a_voice_fades_to_silence_at_its_far() {
    // Through the mixer: half way from near to far it plays at half of
    // near / d, and from far on it is silent (though still playing).
    let heard = |d: f32, far: f32| {
        let mut r = rig(&noise(8 * FRAME), true);
        let Command::Play(play) = at(1, r.sound, [0.0, 0.0, -d], 1.0) else {
            unreachable!()
        };
        r.sink.submit(&[
            listener([0.0; 3], [0.0, 0.0, -1.0]),
            Command::Play(Play { far, ..play }),
        ]);
        let (l, _) = render(&mut r.mixer, 6 * FRAME);
        assert_eq!(r.mixer.playing(), 1);
        energy(&l[2 * FRAME..])
    };
    let drop = 10.0 * (heard(55.0, 100.0) / heard(55.0, 0.0)).log10();
    let want = 20.0 * 0.5f64.log10();
    assert!((drop - want).abs() < 0.05, "{drop} dB, {want} dB wanted");
    assert_eq!(heard(100.0, 100.0), 0.0);
    assert_eq!(heard(150.0, 100.0), 0.0);
}
