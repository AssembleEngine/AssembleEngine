//! The ambisonic field, rendered offline on the embedded HRIR set: the
//! decode, the level match, the crossing of the nearest, a turn of the
//! listener (docs/PLAN.md § Sound, The mix and Steps, step 4).

use super::space_tests::{Rig, alone, at, click, ended, energy, listener, noise, render, rigs};
use super::*;
use abi::{Move, Play};
use field::{SPEAKERS, feeds, speakers};

/// `holders` silent voices 1 m around the listener at gain 1: they rank
/// above every voice of gain under 1 within 10 m, so those go to the field.
/// Voice handles 1 to `holders`; the sounds after the silence in `files`.
fn held(holders: usize, files: &[&[i16]], binaural: bool) -> (Rig, Vec<u32>) {
    let silence = vec![0; 64 * FRAME];
    let mut all: Vec<&[i16]> = vec![&silence];
    all.extend_from_slice(files);
    let (mut r, sounds) = rigs(&all, binaural);
    let mut batch = vec![listener([0.0; 3], [0.0, 0.0, -1.0])];
    for k in 0..holders {
        let a = k as f32 / holders as f32 * std::f32::consts::TAU;
        batch.push(at(k as u32 + 1, sounds[0], [a.cos(), 0.0, a.sin()], 1.0));
    }
    r.sink.submit(&batch);
    (r, sounds[1..].to_vec())
}

fn largest(x: &[f32]) -> usize {
    (0..x.len()).max_by(|&a, &b| x[a].total_cmp(&x[b])).unwrap()
}

fn smallest(x: &[f32]) -> usize {
    (0..x.len()).min_by(|&a, &b| x[a].total_cmp(&x[b])).unwrap()
}

#[test]
fn the_decode_puts_a_direction_on_its_nearest_speakers() {
    let v = speakers();
    for (l, &corner) in v.iter().enumerate() {
        let f = feeds(corner);
        assert_eq!(largest(&f), l, "corner {l}: {f:?}");
        // The opposite corner flips every axis.
        assert_eq!(smallest(&f), SPEAKERS - 1 - l, "corner {l}: {f:?}");
        assert!((f.iter().sum::<f32>() - 1.0).abs() < 1e-6, "the feeds sum to W");
    }
    // Front, left and up in `hrtf`'s frame (x right, y up, z back): the
    // four speakers on that side take more than the other four.
    for dir in [[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]] {
        let f = feeds(dir);
        for (l, s) in v.iter().enumerate() {
            let side = space::dot(*s, dir) > 0.0;
            let other = f[l ^ (0..3).map(|a| if dir[a] != 0.0 { 1 << a } else { 0 }).sum::<usize>()];
            assert!((f[l] > other) == side, "{dir:?}: speaker {l}");
        }
        assert!((f.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }
    // max-rE: a source at a corner gives its own speaker (1 + √3) / 8 and
    // the opposite one (1 − √3) / 8.
    let f = feeds(v[0]);
    assert!((f[SPEAKERS - 1] - (1.0 - 3.0f32.sqrt()) / 8.0).abs() < 1e-6, "{f:?}");
    assert!((f[0] - (1.0 + 3.0f32.sqrt()) / 8.0).abs() < 1e-6);
}

/// Noise at `pos`, gain 0.5: (direct, through the field) left and right.
/// Left and right.
type Stereo = (Vec<f32>, Vec<f32>);

fn both_paths(pos: [f32; 3], binaural: bool) -> (Stereo, Stereo) {
    let sound = noise(6 * FRAME);
    let (mut r, sounds) = held(0, &[&sound], binaural);
    r.sink.submit(&[at(99, sounds[0], pos, 0.5)]);
    let direct = render(&mut r.mixer, 6 * FRAME);
    let (mut r, sounds) = held(NEAREST, &[&sound], binaural);
    r.sink.submit(&[at(99, sounds[0], pos, 0.5)]);
    let field = render(&mut r.mixer, 6 * FRAME);
    (direct, field)
}

fn db(x: f64) -> f64 {
    10.0 * x.log10()
}

/// Directions all round: the axes, the corners, and between.
fn directions() -> Vec<[f32; 3]> {
    let mut out = vec![
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];
    out.extend(speakers());
    for k in 0..12 {
        let a = k as f32 * std::f32::consts::FRAC_PI_6 + 0.2;
        let e = (k as f32 * 0.7).sin() * 0.6;
        out.push([a.cos() * e.cos(), e.sin(), a.sin() * e.cos()]);
    }
    out
}

#[test]
fn the_field_matches_a_voices_level() {
    for binaural in [true, false] {
        let mut sum = 0.0;
        let mut worst: f64 = 0.0;
        let dirs = directions();
        for d in &dirs {
            let pos = d.map(|c| 3.0 * c);
            let (direct, field) = both_paths(pos, binaural);
            let ratio = db((energy(&field.0) + energy(&field.1)) / (energy(&direct.0) + energy(&direct.1)));
            sum += ratio;
            worst = worst.max(ratio.abs());
        }
        let mean = sum / dirs.len() as f64;
        eprintln!("binaural {binaural}: mean {mean:.2} dB, worst {worst:.2} dB");
        assert!(mean.abs() < 0.5, "binaural {binaural}: mean {mean} dB");
        // Measured: −2.3 to +5.0 dB through `hrtf` (straight down, where
        // the HRIR is quiet, is the +5.0), −1.25 to +1.76 dB panned.
        let bound = if binaural { 5.5 } else { 2.0 };
        assert!(worst < bound, "binaural {binaural}: worst {worst} dB");
    }
}

/// A 200 Hz sine at half scale.
fn sine(n: usize) -> Vec<i16> {
    (0..n)
        .map(|i| ((i as f64 * 200.0 / RATE as f64 * std::f64::consts::TAU).sin() * 16384.0) as i16)
        .collect()
}

/// The largest step between two samples of `x` in sample frames `range`.
fn step(x: &[f32], range: std::ops::Range<usize>) -> f32 {
    x[range].windows(2).fold(0.0f32, |m, w| m.max((w[1] - w[0]).abs()))
}

#[test]
fn a_source_moved_across_the_nearest_renders_with_no_step() {
    // `NEAREST` silent voices of gain 0.8 hold the nearest. A sine of gain 0.9 at
    // 15 m (0.6 audible) is in the field; at 5 m (0.9) it is among the
    // nearest and a silent voice goes to the field. It crosses in and out.
    // Measured: the crossfade frame's largest step is at most 1.14× the
    // steady one of the louder path it joins, and the frame after it at
    // most 1.09× its own path's; a hard switch between the paths gave 37×,
    // and a cleared history on the way in 3.9×.
    for binaural in [true, false] {
        let (mut r, sounds) = held(0, &[&sine(32 * FRAME)], binaural);
        let silence = r.sink.sound("audio/s.wav");
        let mut batch = Vec::new();
        for k in 0..NEAREST as u32 {
            let a = k as f32 / NEAREST as f32 * std::f32::consts::TAU;
            batch.push(at(k + 1, silence, [3.0 * a.cos(), 0.0, 3.0 * a.sin()], 0.8));
        }
        let (far, near) = ([9.0, 0.0, -12.0], [3.0, 0.0, -4.0]);
        batch.push(at(99, sounds[0], far, 0.9));
        r.sink.submit(&batch);
        let mut left = Vec::new();
        let mut right = Vec::new();
        // Six frames far, six near, six far, six near.
        for pos in [near, far, near, far] {
            let (l, rr) = render(&mut r.mixer, 6 * FRAME);
            left.extend(l);
            right.extend(rr);
            r.sink.submit(&[Command::Move(Move { voice: 99, pos })]);
        }
        for x in [&left, &right] {
            // Steady on each path: the last 4 frames of each stretch.
            let steady: Vec<f32> = (0..4)
                .map(|s| step(x, (6 * s + 2) * FRAME..(6 * s + 6) * FRAME))
                .collect();
            assert!(steady.iter().all(|&s| s > 0.0));
            for s in 1..4 {
                let f = 6 * s * FRAME;
                // The crossfade frame, against the larger of the two paths
                // it joins; then the frame after, on the new path alone,
                // against that path's own steady step (the far one is
                // smaller).
                let fade = step(x, f - 1..f + FRAME) / steady[s - 1].max(steady[s]);
                let after = step(x, f + FRAME - 1..f + 2 * FRAME) / steady[s];
                assert!(
                    fade <= 1.25,
                    "binaural {binaural}, crossing {s}: the fade's step is {fade}×"
                );
                assert!(
                    after <= 1.15,
                    "binaural {binaural}, crossing {s}: the step after is {after}×"
                );
            }
        }
    }
}

#[test]
fn a_source_turned_with_the_listener_keeps_its_side() {
    // A noise in the field 20 m to the listener's right. The listener
    // turns (and looks up and down) mid-play; the source turns with it.
    let turns: [[f32; 3]; 6] = [
        [0.0, 0.0, -1.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, -1.0],
        [0.3, -0.8, -0.5],
        [-0.2, 0.7, 0.6],
    ];
    for binaural in [true, false] {
        let (mut r, sounds) = held(NEAREST, &[&noise(64 * FRAME)], binaural);
        for (i, forward) in turns.into_iter().enumerate() {
            let up = [0.0, 1.0, 0.0];
            let head = space::Head::new([0.0; 3], forward, up).unwrap();
            let pos = head.right.map(|c| 20.0 * c);
            let mut batch = vec![listener([0.0; 3], forward)];
            batch.push(if i == 0 {
                at(99, sounds[0], pos, 0.5)
            } else {
                Command::Move(Move { voice: 99, pos })
            });
            r.sink.submit(&batch);
            render(&mut r.mixer, FRAME);
            let (l, rr) = render(&mut r.mixer, 2 * FRAME);
            let ratio = energy(&rr) / energy(&l);
            // Measured: 9.0 to 10.2 through `hrtf`; panned, the left
            // cardioid is silent (the ratio is infinite).
            assert!(ratio > 5.0, "binaural {binaural}, turn {i}: right / left {ratio}");
        }
    }
}

#[test]
fn a_new_voice_past_the_nearest_is_heard_from_its_start() {
    // With `NEAREST` louder voices playing, a new click goes to the field at
    // once: its onset is heard, not lost as in step 3.
    for binaural in [true, false] {
        let (mut r, sounds) = held(NEAREST, &[&click(2 * FRAME, 0)], binaural);
        render(&mut r.mixer, FRAME);
        r.sink.submit(&[at(99, sounds[0], [-2.0, 0.0, -2.0], 0.5)]);
        let (l, rr) = render(&mut r.mixer, FRAME);
        let peak = l.iter().chain(&rr).fold(0.0f32, |m, s| m.max(s.abs()));
        assert!(peak > 0.01, "binaural {binaural}: {peak}");
        // It came from the left.
        assert!(energy(&l) > energy(&rr), "binaural {binaural}");
    }
}

#[test]
fn the_field_plays_its_tail_out_then_stops() {
    // A click in the field ends with the frame it is in. Through `hrtf`
    // the speakers' convolution rings into the next frame; then the field
    // is not decoded and the output is exactly silent (the `NEAREST` voices that
    // hold the nearest are silent). A second field voice after it renders
    // as in a new mixer, and so does a voice alone after that.
    let click_end = click(FRAME, FRAME - 1);
    let later = click(2 * FRAME, 40);
    for binaural in [true, false] {
        let (mut r, sounds) = held(NEAREST, &[&click_end, &later], binaural);
        r.sink.submit(&[at(99, sounds[0], [-2.0, 0.0, -2.0], 0.5)]);
        let (l, _) = render(&mut r.mixer, FRAME);
        let (tail, _) = render(&mut r.mixer, FRAME);
        let (after_l, after_r) = render(&mut r.mixer, FRAME);
        assert!(energy(&l) > 0.0, "binaural {binaural}: the click");
        assert_eq!(energy(&tail) > 0.0, binaural, "the speakers' tail");
        assert!(
            after_l.iter().chain(&after_r).all(|&s| s == 0.0),
            "binaural {binaural}: silent"
        );
        assert_eq!(ended(&mut r.sink), [99]);
        if binaural {
            // The idle bus's histories are not cleared, but the tail frame
            // fed them 512 zeros (the HRIR is 257 taps): a second field
            // voice renders as in a field never decoded.
            let pos = [-2.0, 0.0, -2.0];
            r.sink.submit(&[at(100, sounds[1], pos, 0.5)]);
            let again = render(&mut r.mixer, 2 * FRAME);
            let (mut fresh, _) = held(NEAREST, &[&click_end, &later], true);
            fresh.sink.submit(&[at(100, sounds[1], pos, 0.5)]);
            assert!(energy(&again.0) > 0.0, "the second voice is heard");
            assert_eq!(again, render(&mut fresh.mixer, 2 * FRAME));
            render(&mut r.mixer, 2 * FRAME);
            assert_eq!(ended(&mut r.sink), [100]);
        }
        let stops: Vec<Command> = (1..=NEAREST as u32)
            .map(|voice| Command::Stop(abi::Stop { voice, fade: 0.0 }))
            .collect();
        r.sink.submit(&stops);
        render(&mut r.mixer, 3 * FRAME);
        assert_eq!(r.mixer.playing(), 0);
        if binaural {
            let pos = [2.0, 0.0, -1.0];
            r.sink.submit(&[at(200, sounds[1], pos, 1.0)]);
            assert_eq!(render(&mut r.mixer, 2 * FRAME), alone(&later, pos, 2 * FRAME));
        }
    }
}

#[test]
fn a_field_on_another_bus_sounds_as_on_world() {
    // The holders are on `WORLD`; a far voice on `MUSIC` goes to that
    // bus's field and is decoded from its own speakers' histories.
    let on = |bus: u32| {
        let (mut r, sounds) = held(NEAREST, &[&noise(4 * FRAME)], true);
        r.sink.submit(&[Command::Play(abi::Play {
            voice: 99,
            sound: sounds[0],
            bus,
            pos: [-30.0, 2.0, -20.0],
            gain: 0.5,
            pitch: 1.0,
            near: 10.0,
            ..abi::Play::default()
        })]);
        render(&mut r.mixer, 4 * FRAME)
    };
    let music = on(abi::BUS_MUSIC);
    assert!(energy(&music.0) > 0.0);
    assert_eq!(music, on(abi::BUS_WORLD));
}

#[test]
fn two_instances_share_the_field_each_from_its_own_listener() {
    // Instance A faces −z, B faces +z; each plays a noise at +x, in the
    // field (`NEAREST` silent voices of A hold the nearest). A hears it on the
    // right, B on the left, and together the field is their sum.
    let run = |a: bool, b: bool| {
        let (mut r, sounds) = held(NEAREST, &[&noise(4 * FRAME)], true);
        let mut other = r.audio.instance();
        if a {
            r.sink.submit(&[at(99, sounds[0], [20.0, 0.0, 0.0], 0.5)]);
        }
        let ear = |forward| listener([0.0; 3], forward);
        other.submit(&[ear([0.0, 0.0, 1.0])]);
        if b {
            other.submit(&[at(99, other.sound("audio/1.wav"), [20.0, 0.0, 0.0], 0.5)]);
        }
        render(&mut r.mixer, 4 * FRAME)
    };
    let (al, ar) = run(true, false);
    let (bl, br) = run(false, true);
    let (l, rr) = run(true, true);
    assert!(energy(&ar) > 5.0 * energy(&al), "A: on the right");
    assert!(energy(&bl) > 5.0 * energy(&br), "B: on the left");
    for i in 0..4 * FRAME {
        assert!((l[i] - al[i] - bl[i]).abs() < 1e-5, "left {i}");
        assert!((rr[i] - ar[i] - br[i]).abs() < 1e-5, "right {i}");
    }
}

#[test]
fn a_voice_that_starts_inside_its_sound_starts_with_no_step() {
    // A 200 Hz sine from its crest (a quarter period in): looped there by
    // its offset, a loop whose own first sample is the crest, and a one-shot
    // started late. Heard whole from the first sample, it started with a
    // step (4.7× the steady one through `hrtf`): a click at each hum that
    // began.
    let sine = sine(32 * FRAME + 60);
    let crest = &sine[60..60 + 240 * 64];
    let late = 60.0 / RATE as f32;
    for (binaural, flags) in [(true, 0), (false, 0), (false, abi::FLAT)] {
        for (file, offset, looped) in [(0, late, abi::LOOP), (1, 0.0, abi::LOOP), (0, late, 0)] {
            let (mut r, sounds) = held(0, &[&sine, crest], binaural);
            let Command::Play(play) = at(99, sounds[file], [3.0, 0.0, -4.0], 0.5) else {
                unreachable!()
            };
            r.sink.submit(&[Command::Play(Play {
                offset,
                flags: flags | looped,
                ..play
            })]);
            let (left, right) = render(&mut r.mixer, 8 * FRAME);
            for x in [left, right] {
                let whole: Vec<f32> = std::iter::once(0.0).chain(x).collect();
                let steady = step(&whole, 4 * FRAME..8 * FRAME);
                let start = step(&whole, 0..2 * FRAME) / steady;
                assert!(steady > 0.0);
                assert!(
                    start <= 1.25,
                    "binaural {binaural}, flags {flags}, file {file}, looped {looped}: the start's step is {start}×"
                );
            }
        }
    }
}
