//! The voice cap and stealing, the voice limit under load, `Gain` and
//! `Pitch`, the buses and the user's volumes, the limiter (docs/PLAN.md
//! § Sound, Steps, step 5).

use super::*;
use crate::limit::{CEILING, DELAY};
use crate::space_tests::{at, ended, energy, listener, noise, render, rigs};
use abi::{BUS_UI, BUS_WORLD, Bus, FLAT, Gain, LOOP, Pitch, Play, Stop};
use std::collections::BTreeSet;
use std::sync::atomic::AtomicU64;
use std::time::Duration;

/// A flat play of `sound` on `bus`.
fn flat(voice: u32, sound: u32, bus: u32, gain: f32, priority: f32, flags: u32) -> Command {
    Command::Play(Play {
        voice,
        sound,
        bus,
        flags: FLAT | flags,
        gain,
        pitch: 1.0,
        priority,
        ..Play::default()
    })
}

fn bus(bus: u32, gain: f32, fade: f32, paused: bool) -> Command {
    Command::Bus(Bus {
        bus,
        gain,
        fade,
        paused: paused as u32,
    })
}

/// Interleaved stereo `out`'s left channel.
fn left(out: &[f32]) -> Vec<f32> {
    out.iter().step_by(2).copied().collect()
}

fn mix(r: &mut crate::space_tests::Rig, frames: usize) -> Vec<f32> {
    let mut out = vec![0.0; 2 * frames];
    r.mixer.render(&mut out);
    out
}

/// A clock that moves on by `step` microseconds at every reading: a frame
/// takes one step (from its start's reading to its end's).
fn clock(step: &Arc<AtomicU64>) -> Clock {
    let step = step.clone();
    let mut t = 0u64;
    Box::new(move || {
        t += step.load(Ordering::Relaxed);
        Duration::from_micros(t)
    })
}

/// Handle `h`'s priority in the cap test: 1 to 300, each once.
fn priority(h: u32) -> f32 {
    ((h * 7919) % 300 + 1) as f32
}

#[test]
fn three_hundred_plays_with_a_256_cap_keep_the_256_highest() {
    let tone = vec![8192i16; 4 * FRAME];
    // In one batch in three orders (rising: every one past the cap steals;
    // falling: every one is dropped; mixed), and in two batches with a
    // frame between (the stolen voices fade out in the pool's spare).
    let rising: Vec<u32> = {
        let mut h: Vec<u32> = (1..=300).collect();
        h.sort_by(|a, b| priority(*a).total_cmp(&priority(*b)));
        h
    };
    let falling: Vec<u32> = rising.iter().rev().copied().collect();
    let mixed: Vec<u32> = (1..=300).collect();
    let lowest: BTreeSet<u32> = falling[VOICES..].iter().copied().collect();
    for (name, order, split) in [
        ("rising", &rising, None),
        ("falling", &falling, None),
        ("mixed", &mixed, None),
        ("mixed, two batches", &mixed, Some(VOICES)),
    ] {
        let (mut r, _) = rigs(&[&tone], false);
        let plays: Vec<Command> = order
            .iter()
            .map(|&h| flat(h, r.sound, BUS_UI, 0.001, priority(h), LOOP))
            .collect();
        match split {
            None => r.sink.submit(&plays),
            Some(n) => {
                r.sink.submit(&plays[..n]);
                mix(&mut r, FRAME);
                r.sink.submit(&plays[n..]);
            }
        }
        mix(&mut r, 2 * FRAME);
        let gone: BTreeSet<u32> = ended(&mut r.sink).into_iter().collect();
        assert_eq!(gone, lowest, "{name}: the 44 lowest end");
        assert_eq!(r.mixer.playing(), VOICES, "{name}: the stolen faded out");
        let stats = r.audio.stats();
        assert_eq!(stats.stolen + stats.dropped, 44, "{name}");
        match name {
            "rising" => assert_eq!(stats.stolen, 44),
            "falling" => assert_eq!(stats.dropped, 44),
            _ => {}
        }
        // The rest keep playing.
        mix(&mut r, FRAME);
        assert!(ended(&mut r.sink).is_empty());
    }
}

#[test]
fn a_steal_takes_the_lowest_priority_times_audibility_and_not_an_equal() {
    let tone = vec![8192i16; 4 * FRAME];
    let (mut r, _) = rigs(&[&tone], false);
    // The pool full of positioned voices: the far one is the least audible
    // although its priority is the highest of the near ones' but one.
    let mut plays = Vec::new();
    for h in 1..=VOICES as u32 {
        let (pos, p) = if h == 7 {
            ([0.0, 0.0, -1000.0], 50.0)
        } else {
            ([0.0, 0.0, -5.0], 1.0 + h as f32)
        };
        if let Command::Play(mut play) = at(h, r.sound, pos, 1.0) {
            play.priority = p;
            play.flags = LOOP;
            plays.push(Command::Play(play));
        }
    }
    r.sink.submit(&plays);
    mix(&mut r, FRAME);
    // 50 × 10/1000 = 0.5 is the lowest score; a new one at 0.5 does not
    // steal, one at 0.6 does.
    r.sink.submit(&[flat(1000, r.sound, BUS_UI, 1.0, 0.5, LOOP)]);
    mix(&mut r, FRAME);
    assert_eq!(ended(&mut r.sink), [1000], "an equal score is dropped");
    r.sink.submit(&[flat(1001, r.sound, BUS_UI, 1.0, 0.6, LOOP)]);
    mix(&mut r, FRAME);
    assert_eq!(ended(&mut r.sink), [7], "the far voice was stolen");
    assert_eq!(r.audio.stats().stolen, 1);
    assert_eq!(r.audio.stats().dropped, 1);
}

#[test]
fn steals_in_one_batch_see_the_moves_gains_and_listener_before_them() {
    let tone = vec![8192i16; 4 * FRAME];
    let (mut r, _) = rigs(&[&tone], false);
    // The pool at the limit: voice h at 10 + h/10 m ahead, so the quietest
    // is the last.
    let mut batch = vec![listener([0.0; 3], [0.0, 0.0, -1.0])];
    for h in 1..=VOICES as u32 {
        if let Command::Play(mut play) = at(h, r.sound, [0.0, 0.0, -(10.0 + 0.1 * h as f32)], 1.0) {
            play.flags = LOOP;
            play.priority = 1.0;
            batch.push(Command::Play(play));
        }
    }
    r.sink.submit(&batch);
    mix(&mut r, FRAME);
    // One batch: the first `Play` (score 1) steals the last voice; then
    // each change makes another voice the quietest just before a `Play`
    // steals it.
    let play = |h| flat(h, r.sound, BUS_UI, 1.0, 1.0, LOOP);
    r.sink.submit(&[
        play(999),
        Command::Move(abi::Move {
            voice: 5,
            pos: [0.0, 0.0, -5000.0],
        }),
        play(1000),
        Command::Gain(Gain {
            voice: 10,
            gain: 1e-4,
            fade: 0.0,
        }),
        play(1001),
        // Now voice 1 is the farthest.
        listener([0.0, 0.0, -5000.0], [0.0, 0.0, -1.0]),
        play(1002),
        // And WORLD at 1e-3: every positioned voice under the flat ones;
        // of them, voice 2 is the farthest.
        bus(BUS_WORLD, 1e-3, 0.0, false),
        play(1003),
    ]);
    mix(&mut r, FRAME);
    assert_eq!(ended(&mut r.sink), [VOICES as u32, 5, 10, 1, 2]);
    assert_eq!(r.audio.stats().stolen, 5);
}

#[test]
fn the_ranks_keep_their_order_past_their_capacity() {
    let tone = vec![8192i16; 4 * FRAME];
    let (mut r, _) = rigs(&[&tone], false);
    let mut batch = vec![listener([0.0; 3], [0.0, 0.0, -1.0])];
    for h in 1..=VOICES as u32 {
        if let Command::Play(mut play) = at(h, r.sound, [0.0, 0.0, -(10.0 + 0.1 * h as f32)], 1.0) {
            play.flags = LOOP;
            play.priority = 1.0;
            batch.push(Command::Play(play));
        }
    }
    r.sink.submit(&batch);
    mix(&mut r, FRAME);
    // The first `Play` ranks the voices (and steals the last); then each of
    // the other 255 moves 3 times, more entries than the ranks hold, so
    // stale ones are swept out. In the end voice 7 is the farthest.
    let mut batch = vec![flat(999, r.sound, BUS_UI, 1.0, 1.0, LOOP)];
    for round in 0..3 {
        for h in 1..VOICES as u32 {
            let d = if round == 2 && h == 7 {
                100.0
            } else {
                10.0 + 0.1 * ((h * 37 + round * 11) % 255) as f32
            };
            batch.push(Command::Move(abi::Move {
                voice: h,
                pos: [0.0, 0.0, -d],
            }));
        }
    }
    batch.push(flat(1000, r.sound, BUS_UI, 1.0, 1.0, LOOP));
    r.sink.submit(&batch);
    mix(&mut r, FRAME);
    assert_eq!(ended(&mut r.sink), [VOICES as u32, 7]);
}

#[test]
fn a_frame_over_budget_lowers_the_limit_and_steals_the_quietest() {
    let tone = vec![8192i16; 4 * FRAME];
    let (mut r, _) = rigs(&[&tone], false);
    let step = Arc::new(AtomicU64::new(1000));
    r.mixer.set_clock(Some(clock(&step)));
    // 40 positioned voices, each priority times audibility its own.
    let place = |h: u32| [0.0, 0.0, -(5.0 + 3.0 * h as f32)];
    let prio = |h: u32| 1.0 + (h % 4) as f32;
    let mut plays = Vec::new();
    for h in 1..=40u32 {
        if let Command::Play(mut play) = at(h, r.sound, place(h), 1.0) {
            play.priority = prio(h);
            play.flags = LOOP;
            plays.push(Command::Play(play));
        }
    }
    r.sink.submit(&plays);
    let mut scores: Vec<(f32, u32)> = (1..=40)
        .map(|h| (prio(h) * abi::distance_gain(-place(h)[2], abi::NEAR, 0.0), h))
        .collect();
    scores.sort_by(|a, b| a.0.total_cmp(&b.0));
    assert!(scores[4].0 < scores[5].0, "the fifth and sixth differ");

    // Under budget: nothing changes.
    mix(&mut r, FRAME);
    assert_eq!(r.mixer.limit(), VOICES);
    assert_eq!(r.audio.stats().over_budget, 0);
    assert_eq!(r.audio.stats().underruns, 0);

    // 6 ms, past half of 10.67: the limit falls by an eighth of the 40
    // playing, and the five quietest go.
    step.store(6000, Ordering::Relaxed);
    mix(&mut r, FRAME);
    assert_eq!(r.mixer.limit(), 35);
    let stolen: BTreeSet<u32> = ended(&mut r.sink).into_iter().collect();
    let want: BTreeSet<u32> = scores[..5].iter().map(|s| s.1).collect();
    assert_eq!(stolen, want);
    let stats = r.audio.stats();
    assert_eq!((stats.stolen, stats.over_budget, stats.limit), (5, 1, 35));
    assert_eq!(stats.underruns, 0, "6 ms to make 10.67 ms of sound");
    // Still over: 35 less an eighth is 31, under the floor of 32.
    mix(&mut r, FRAME);
    assert_eq!(r.audio.stats().voices, 35, "counted before the steal");
    assert_eq!(r.mixer.limit(), mix::MIN_LIMIT);
    assert_eq!(ended(&mut r.sink).len(), 35 - mix::MIN_LIMIT);
    // And again: the floor holds.
    mix(&mut r, FRAME);
    assert_eq!(r.mixer.limit(), mix::MIN_LIMIT);
    assert!(ended(&mut r.sink).is_empty());
    // A Play with the limit reached steals too.
    step.store(1000, Ordering::Relaxed);
    r.sink.submit(&[flat(99, r.sound, BUS_UI, 1.0, 100.0, LOOP)]);
    mix(&mut r, FRAME);
    assert_eq!(ended(&mut r.sink).len(), 1);

    // A second under budget raises the limit by a step.
    mix(&mut r, (mix::CALM_FRAMES as usize - 2) * FRAME);
    assert_eq!(r.mixer.limit(), mix::MIN_LIMIT);
    mix(&mut r, FRAME);
    assert_eq!(r.mixer.limit(), mix::MIN_LIMIT + mix::LIMIT_STEP);
    assert_eq!(r.audio.stats().underruns, 0, "no frame took its whole period");
}

#[test]
fn an_underrun_is_a_frame_slower_than_its_period_at_any_request_size() {
    let tone = vec![8192i16; 4 * FRAME];
    // Each case: the frames' cost in µs, the samples per `render` call,
    // the underruns over 8 frames. A frame is 10,667 µs of sound.
    for (cost, chunk, want) in [
        (5000, 128, 0),
        (5000, FRAME, 0),
        (5000, 4 * FRAME, 0),
        (10_000, 64, 0),
        (11_000, 128, 8),
        (11_000, FRAME, 8),
        (11_000, 2 * FRAME, 8),
    ] {
        let (mut r, _) = rigs(&[&tone], false);
        let step = Arc::new(AtomicU64::new(cost));
        r.mixer.set_clock(Some(clock(&step)));
        r.sink.submit(&[flat(1, r.sound, BUS_UI, 0.01, 1.0, LOOP)]);
        let mut done = 0;
        while done < 8 * FRAME {
            mix(&mut r, chunk);
            done += chunk;
        }
        let stats = r.audio.stats();
        assert_eq!(stats.frames, 8, "{cost} µs, {chunk}-sample calls");
        assert_eq!(stats.underruns, want, "{cost} µs, {chunk}-sample calls");
    }
}

#[test]
fn without_a_clock_nothing_is_timed() {
    let tone = vec![8192i16; 4 * FRAME];
    let (mut r, _) = rigs(&[&tone], false);
    let plays: Vec<Command> = (1..=40).map(|h| flat(h, r.sound, BUS_UI, 0.01, 1.0, LOOP)).collect();
    r.sink.submit(&plays);
    mix(&mut r, 20 * FRAME);
    let stats = r.audio.stats();
    assert_eq!((stats.over_budget, stats.underruns, stats.stolen), (0, 0, 0));
    assert_eq!(r.mixer.limit(), VOICES);
}

#[test]
fn a_gain_fade_reaches_its_target_over_its_time() {
    let tone = vec![8192i16; 20 * FRAME];
    let (mut r, _) = rigs(&[&tone], false);
    r.sink.submit(&[flat(1, r.sound, BUS_UI, 1.0, 1.0, LOOP)]);
    mix(&mut r, FRAME);
    // To 0.5 over 0.1 s (4,800 samples), linearly.
    r.sink.submit(&[Command::Gain(Gain {
        voice: 1,
        gain: 0.5,
        fade: 0.1,
    })]);
    let out = left(&mix(&mut r, 10 * FRAME));
    for k in [0, 1, 1200, 2400, 3600, 4799] {
        let want = 0.25 * (1.0 - 0.5 * k as f32 / 4800.0);
        assert!((out[k] - want).abs() < 1e-5, "sample {k}: {} for {want}", out[k]);
    }
    assert!(out[4800..].iter().all(|&s| s == 0.125), "at the target");
    // A fade of 0 sets it at once; a gain not finite is ignored.
    r.sink.submit(&[
        Command::Gain(Gain {
            voice: 1,
            gain: 2.0,
            fade: 0.0,
        }),
        Command::Gain(Gain {
            voice: 1,
            gain: f32::NAN,
            fade: 0.0,
        }),
    ]);
    assert!(left(&mix(&mut r, FRAME)).iter().all(|&s| s == 0.5));
}

#[test]
fn a_pitch_of_2_halves_a_sounds_length() {
    // A ramp, so each output sample tells where it was read.
    let ramp: Vec<i16> = (0..4800).map(|i| 1000 + 4 * i as i16).collect();
    let value = |p: f32| (1000.0 + 4.0 * p) / 32768.0;
    let (mut r, _) = rigs(&[&ramp], false);
    let sound = r.sound;
    let play = |voice, pitch| {
        Command::Play(Play {
            voice,
            sound,
            bus: BUS_UI,
            flags: FLAT,
            gain: 1.0,
            pitch,
            ..Play::default()
        })
    };
    r.sink.submit(&[play(1, 2.0)]);
    let out = left(&mix(&mut r, 5 * FRAME));
    for (k, &s) in out[..2400].iter().enumerate() {
        assert_eq!(s, value(2.0 * k as f32), "sample {k}");
    }
    assert!(out[2400..].iter().all(|&s| s == 0.0), "2,400 samples long");
    assert_eq!(ended(&mut r.sink), [1]);

    // A pitch between samples reads between them, linearly; a `Pitch`
    // changes it in play; 0 (a `Play` left at its default) is 1.
    r.sink.submit(&[play(2, 1.5)]);
    let out = left(&mix(&mut r, FRAME));
    for (k, &s) in out.iter().enumerate() {
        let want = value(1.5 * k as f32);
        assert!((s - want).abs() < 1e-6, "sample {k}: {s} for {want}");
    }
    r.sink.submit(&[Command::Pitch(Pitch { voice: 2, pitch: 0.5 })]);
    let out = left(&mix(&mut r, FRAME));
    let from = 1.5 * FRAME as f32;
    for (k, &s) in out.iter().enumerate() {
        let want = value(from + 0.5 * k as f32);
        assert!((s - want).abs() < 1e-6, "sample {k}: {s} for {want}");
    }
    r.sink.submit(&[Command::Stop(Stop { voice: 2, fade: 0.0 })]);
    mix(&mut r, FRAME);
    r.sink.submit(&[play(3, 0.0)]);
    let out = left(&mix(&mut r, FRAME));
    for (k, &s) in out.iter().enumerate() {
        assert_eq!(s, value(k as f32), "pitch 0 plays at 1: sample {k}");
    }
}

#[test]
fn a_positioned_voice_at_pitch_2_plays_half_its_length_panned() {
    let ramp: Vec<i16> = (0..4800).map(|i| 1000 + 4 * i as i16).collect();
    let value = |p: usize| (1000 + 4 * p) as f32 / 32768.0;
    let (mut r, _) = rigs(&[&ramp], false);
    // 5 m straight ahead: within `near` (gain 1) and the
    // air's first band (unfiltered), panned to the middle.
    let mut play = at(1, r.sound, [0.0, 0.0, -5.0], 1.0);
    if let Command::Play(p) = &mut play {
        p.pitch = 2.0;
    }
    r.sink.submit(&[listener([0.0; 3], [0.0, 0.0, -1.0]), play]);
    let (l, rr) = render(&mut r.mixer, 4 * FRAME);
    let (pl, pr) = space::pan([0.0, 0.0, -1.0]);
    for k in 0..4 * FRAME {
        assert!((l[k] - value(2 * k) * pl).abs() < 1e-6, "left, sample {k}");
        assert!((rr[k] - value(2 * k) * pr).abs() < 1e-6, "right, sample {k}");
    }
    assert!(ended(&mut r.sink).is_empty());
    let (l, _) = render(&mut r.mixer, FRAME);
    let end = 2400 - 4 * FRAME;
    assert!((l[end - 1] - value(4798) * pl).abs() < 1e-6);
    assert!(l[end..].iter().all(|&s| s == 0.0), "2,400 samples long");
    assert_eq!(ended(&mut r.sink), [1]);
}

#[test]
fn a_positioned_voice_at_pitch_2_renders_as_its_sound_at_half_the_rate() {
    // A ramp at pitch 2 against every second frame of it at pitch 1: the
    // same samples, so the same output on every path (the field, `hrtf`,
    // panned), across the nearest both ways: a voice that comes into
    // `hrtf` from the field fills the slot's history by stepping back at
    // its pitch (`read_back`). They end in the same frame (through `hrtf`
    // a frame after the last sample, for the convolution's tail).
    let ramp: Vec<i16> = (0..4800).map(|i| 1000 + 4 * i as i16).collect();
    let half: Vec<i16> = ramp.iter().step_by(2).copied().collect();
    for binaural in [true, false] {
        let run = |sound: usize, pitch: f32| {
            let silence = vec![0i16; 64 * FRAME];
            let (mut r, ids) = rigs(&[&silence, &ramp, &half], binaural);
            // `NEAREST` silent voices of gain 0.8 3 m around hold the nearest; the
            // ramp at gain 0.9 is in the field at 15 m (0.6 audible) and
            // among the nearest at 5 m (0.9).
            let mut batch = vec![listener([0.0; 3], [0.0, 0.0, -1.0])];
            for k in 0..NEAREST as u32 {
                let a = k as f32 / NEAREST as f32 * std::f32::consts::TAU;
                batch.push(at(k + 1, ids[0], [3.0 * a.cos(), 0.0, 3.0 * a.sin()], 0.8));
            }
            let (far, near) = ([9.0, 0.0, -12.0], [3.0, 0.0, -4.0]);
            let mut play = at(99, ids[sound], far, 0.9);
            if let Command::Play(p) = &mut play {
                p.pitch = pitch;
            }
            batch.push(play);
            r.sink.submit(&batch);
            let (mut left, mut right, mut ends) = (Vec::new(), Vec::new(), Vec::new());
            // Far 2 frames, near 1, far 1, near 2 (it ends in the fifth).
            for (frames, pos) in [(2, near), (1, far), (1, near), (2, near)] {
                for _ in 0..frames {
                    let (l, rr) = render(&mut r.mixer, FRAME);
                    left.extend(l);
                    right.extend(rr);
                    ends.push(ended(&mut r.sink));
                }
                r.sink.submit(&[Command::Move(abi::Move { voice: 99, pos })]);
            }
            (left, right, ends)
        };
        let (a, b) = (run(1, 2.0), run(2, 1.0));
        assert!(energy(&a.0[2 * FRAME..3 * FRAME]) > 0.0, "binaural {binaural}");
        for k in 0..a.0.len() {
            assert!(
                (a.0[k] - b.0[k]).abs() < 1e-6 && (a.1[k] - b.1[k]).abs() < 1e-6,
                "binaural {binaural}, sample {k}: {:?} for {:?}",
                (a.0[k], a.1[k]),
                (b.0[k], b.1[k])
            );
        }
        // 2,400 samples: in the fifth frame, or the sixth with the tail.
        let last = if binaural { 5 } else { 4 };
        assert_eq!(a.2, b.2, "binaural {binaural}");
        assert_eq!(a.2[last], [99], "binaural {binaural}");
    }
}

#[test]
fn a_paused_bus_holds_its_voices_and_resumes_where_it_stopped() {
    let ramp: Vec<i16> = (0..9600).map(|i| (i * 2) as i16).collect();
    let value = |p: usize| (2 * p) as f32 / 32768.0;
    let ui = vec![4096i16; 4 * FRAME];
    let other = vec![2048i16; 4 * FRAME];
    let (mut r, ids) = rigs(&[&ramp, &ui, &other], false);
    let (ramp_id, ui_id, other_id) = (ids[0], ids[1], ids[2]);
    // A second instance, whose WORLD bus is its own.
    let mut b = r.audio.instance();
    b.submit(&[flat(1, other_id, BUS_WORLD, 1.0, 1.0, LOOP)]);
    r.sink.submit(&[
        flat(1, ramp_id, BUS_WORLD, 1.0, 1.0, 0),
        flat(2, ui_id, BUS_UI, 1.0, 1.0, LOOP),
    ]);
    let (ui_level, b_level) = (0.125, 0.0625);
    let near = |a: f32, b: f32| (a - b).abs() < 1e-6;
    let out = left(&mix(&mut r, FRAME));
    // Past the loops' rise, over their first 10 ms.
    assert!(near(out[500], value(500) + ui_level + b_level));

    // The pause fades over 5 ms (240 samples), then WORLD stands still.
    r.sink.submit(&[bus(BUS_WORLD, 1.0, 0.0, true)]);
    let out = left(&mix(&mut r, FRAME));
    let fading = out[120] - ui_level - b_level;
    assert!((fading - value(FRAME + 120) * 0.5).abs() < 1e-4, "{fading}");
    assert!(
        out[300..].iter().all(|&s| s == ui_level + b_level),
        "silent past the fade"
    );
    for _ in 0..3 {
        let out = left(&mix(&mut r, FRAME));
        assert!(
            out.iter().all(|&s| s == ui_level + b_level),
            "UI and the other instance play on"
        );
    }
    assert!(ended(&mut r.sink).is_empty());

    // Resumed, it goes on from where it stopped, fading in.
    r.sink.submit(&[bus(BUS_WORLD, 1.0, 0.0, false)]);
    let out = left(&mix(&mut r, FRAME));
    assert!(
        near(out[300], value(2 * FRAME + 300) + ui_level + b_level),
        "{}",
        out[300]
    );

    // A voice stopped while its bus stands still ends at once.
    r.sink.submit(&[bus(BUS_WORLD, 1.0, 0.0, true)]);
    mix(&mut r, 2 * FRAME);
    r.sink.submit(&[Command::Stop(Stop { voice: 1, fade: 1.0 })]);
    mix(&mut r, FRAME);
    assert_eq!(ended(&mut r.sink), [1]);
}

#[test]
fn a_bus_gain_fades_and_the_users_volumes_scale_the_mix() {
    let tone = vec![8192i16; 4 * FRAME];
    let (mut r, _) = rigs(&[&tone], false);
    r.sink.submit(&[flat(1, r.sound, BUS_UI, 1.0, 1.0, LOOP)]);
    mix(&mut r, FRAME);
    r.sink.submit(&[bus(BUS_UI, 0.5, 0.1, false)]);
    let out = left(&mix(&mut r, 10 * FRAME));
    assert!((out[2400] - 0.1875).abs() < 1e-5, "{}", out[2400]);
    assert!(out[4800..].iter().all(|&s| s == 0.125));
    // The user's volume of UI and the master, ramped over a frame.
    r.audio.set_volume(BUS_UI, 0.5);
    r.audio.set_volume(abi::MASTER, 0.5);
    r.audio.set_volume(7, 0.0);
    r.audio.set_volume(abi::MASTER, f32::NAN);
    let out = left(&mix(&mut r, FRAME));
    assert!(out[0] < 0.125 && out[0] > 0.03125);
    let out = left(&mix(&mut r, FRAME));
    assert!(out.iter().all(|&s| s == 0.03125));
    // Clamped to 1.
    r.audio.set_volume(abi::MASTER, 4.0);
    mix(&mut r, FRAME);
    assert!(left(&mix(&mut r, FRAME)).iter().all(|&s| s == 0.0625));
}

/// The volumes scale what is heard, not what goes into the limiter: a
/// battle far over the ceiling is half as loud at half its volume.
#[test]
fn the_users_volumes_turn_down_a_mix_over_the_ceiling() {
    let run = |world: f32, ui: f32, master: f32| {
        let (mut r, _) = rigs(&[&noise(4 * FRAME)], false);
        r.mixer.set_limiter(true);
        for (bus, v) in [(BUS_WORLD, world), (BUS_UI, ui), (abi::MASTER, master)] {
            r.audio.set_volume(bus, v);
            assert_eq!(r.sink.volume(bus), v);
        }
        // The ramp to the volumes.
        mix(&mut r, FRAME);
        let battle = (1..=20).map(|h| flat(h, r.sound, BUS_WORLD, 1.0, 1.0, LOOP));
        r.sink.submit(&battle.collect::<Vec<_>>());
        mix(&mut r, 20 * FRAME)
    };
    let peak = |out: &[f32]| out.iter().fold(0.0f32, |m, s| m.max(s.abs()));
    let whole = run(1.0, 1.0, 1.0);
    assert!(peak(&whole) > 0.8 * CEILING, "the limiter works: {}", peak(&whole));
    let near = |out: &[f32], by: f32| {
        assert!(out.iter().zip(&whole).all(|(a, b)| (a - b * by).abs() < 1e-6), "x{by}");
    };
    near(&run(0.5, 1.0, 1.0), 0.5);
    near(&run(1.0, 1.0, 0.25), 0.25);
    near(&run(0.5, 1.0, 0.5), 0.25);
    near(&run(0.0, 1.0, 1.0), 0.0);
    near(&run(1.0, 0.0, 1.0), 1.0);
}

#[test]
fn a_full_queue_carries_the_last_bus_gain_and_pitch() {
    let tone = vec![8192i16; 4 * FRAME];
    let long = vec![8192i16; 8 * FRAME];
    let (mut r, ids) = rigs(&[&tone, &long], false);
    // Voice 2, silent on WORLD, tells the pitch by when it ends.
    r.sink.submit(&[
        flat(1, ids[0], BUS_UI, 1.0, 1.0, LOOP),
        flat(2, ids[1], BUS_WORLD, 0.0, 1.0, 0),
    ]);
    mix(&mut r, FRAME);
    r.sink
        .submit(&vec![Command::Stop(Stop { voice: 9999, fade: 0.0 }); mix::COMMANDS]);
    let gain = |voice, gain| Command::Gain(Gain { voice, gain, fade: 0.0 });
    r.sink.submit(&[
        gain(1, 0.0),
        gain(1, 0.5),
        Command::Pitch(Pitch { voice: 2, pitch: 2.0 }),
        Command::Pitch(Pitch { voice: 2, pitch: 16.0 }),
        bus(BUS_UI, 0.25, 0.0, false),
        bus(BUS_UI, 0.5, 0.0, false),
    ]);
    assert_eq!(r.sink.carry.buses[BUS_UI as usize], Some((0.5, 0.0, false)));
    assert_eq!(r.sink.carry.gains.get(&1), Some(&(0.5, 0.0)), "the last Gain");
    assert_eq!(r.sink.carry.pitches.get(&2), Some(&16.0), "the last Pitch");
    // Sent again with the queue still full: carried again.
    r.sink.submit(&[]);
    assert_eq!(r.sink.carry.gains.get(&1), Some(&(0.5, 0.0)));
    assert_eq!(r.sink.carry.pitches.get(&2), Some(&16.0));
    mix(&mut r, FRAME);
    assert!(
        left(&mix(&mut r, FRAME)).iter().all(|&s| s == 0.25),
        "nothing applied yet"
    );
    assert!(ended(&mut r.sink).is_empty());
    r.sink.submit(&[]);
    assert!(
        left(&mix(&mut r, FRAME)).iter().all(|&s| s == 0.0625),
        "the last Bus and the last Gain applied"
    );
    // 4 of its 8 frames left at 16 times the speed: it ends in this frame,
    // not 4 frames on.
    assert_eq!(ended(&mut r.sink), [2], "the last Pitch applied");
    assert_eq!(r.audio.stats().unsent, 0);
}

#[test]
fn a_carried_gain_comes_before_the_next_frames_play_of_its_handle() {
    let tone = vec![8192i16; 4 * FRAME];
    let (mut r, _) = rigs(&[&tone], false);
    r.sink.submit(&[flat(1, r.sound, BUS_UI, 1.0, 1.0, LOOP)]);
    mix(&mut r, FRAME);
    r.sink
        .submit(&vec![Command::Stop(Stop { voice: 9999, fade: 0.0 }); mix::COMMANDS]);
    // Faded to 0 over a second: carried.
    r.sink.submit(&[Command::Gain(Gain {
        voice: 1,
        gain: 0.0,
        fade: 1.0,
    })]);
    mix(&mut r, FRAME);
    // The next frame's batch plays handle 1 anew at 0.5: the carried Gain
    // goes first, to the old voice, which the Play then replaces.
    r.sink.submit(&[flat(1, r.sound, BUS_UI, 0.5, 1.0, LOOP)]);
    mix(&mut r, FRAME);
    assert_eq!(ended(&mut r.sink), [] as [u32; 0]);
    let out = left(&mix(&mut r, FRAME));
    assert!(out.iter().all(|&s| s == 0.125), "the new voice at 0.5, unfaded");
    assert_eq!(r.mixer.playing(), 1);
}

#[test]
fn a_play_dropped_by_a_full_queue_still_replaces_its_handles_voice() {
    let tone = vec![8192i16; 4 * FRAME];
    let (mut r, _) = rigs(&[&tone], false);
    r.sink.submit(&[flat(1, r.sound, BUS_UI, 1.0, 1.0, LOOP)]);
    mix(&mut r, FRAME);
    r.sink
        .submit(&vec![Command::Stop(Stop { voice: 9999, fade: 0.0 }); mix::COMMANDS]);
    r.sink.submit(&[flat(1, r.sound, BUS_UI, 0.5, 1.0, LOOP)]);
    assert_eq!(ended(&mut r.sink), [1], "the Play dropped");
    assert_eq!(r.audio.stats().dropped, 1);
    mix(&mut r, FRAME);
    r.sink.submit(&[]);
    mix(&mut r, 2 * FRAME);
    assert_eq!(r.mixer.playing(), 0, "the old voice stopped");
    assert!(ended(&mut r.sink).is_empty(), "its end not reported again");
    assert!(left(&mix(&mut r, FRAME)).iter().all(|&s| s == 0.0));
}

/// A synthesised explosion: noise under a falling envelope, peaking near
/// full scale.
fn explosion() -> Vec<i16> {
    noise(RATE as usize / 2)
        .iter()
        .enumerate()
        .map(|(i, &s)| (s as f32 * 1.9 * (-(i as f32) / 6000.0).exp()) as i16)
        .collect()
}

#[test]
fn the_limiter_stays_under_its_ceiling_for_100_summed_explosions() {
    for binaural in [false, true] {
        let boom = explosion();
        let peak_of = |limited: bool| {
            let (mut r, _) = rigs(&[&boom], binaural);
            r.mixer.set_limiter(limited);
            let mut batch = vec![listener([0.0; 3], [0.0, 0.0, -1.0])];
            for k in 0..100u32 {
                let a = k as f32 * 0.7;
                let d = 2.0 + (k % 9) as f32;
                batch.push(at(k + 1, r.sound, [d * a.cos(), 0.0, d * a.sin()], 1.0));
            }
            r.sink.submit(&batch);
            let (l, rr) = render(&mut r.mixer, RATE as usize / 2 + 2 * FRAME);
            let all: Vec<f32> = l.into_iter().chain(rr).collect();
            assert!(all.iter().all(|s| s.is_finite()));
            let peak = all.iter().fold(0.0f32, |m, s| m.max(s.abs()));
            let unclamped = all.iter().filter(|s| s.abs() >= 1.0).count();
            (peak, unclamped)
        };
        let (raw, clipped) = peak_of(false);
        assert!(
            clipped > 100,
            "binaural {binaural}: the sum clips without the limiter ({clipped})"
        );
        let (peak, _) = peak_of(true);
        assert!(raw >= 1.0);
        assert!(peak <= CEILING * (1.0 + 1e-5), "binaural {binaural}: peak {peak}");
        assert!(peak > 0.8 * CEILING, "binaural {binaural}: not silenced ({peak})");
    }
}

#[test]
fn a_quiet_mix_passes_the_limiter_unchanged_and_late() {
    let quiet: Vec<i16> = noise(6 * FRAME).iter().map(|s| s / 2).collect();
    let run = |limited: bool| {
        let (mut r, _) = rigs(&[&quiet], false);
        r.mixer.set_limiter(limited);
        r.sink.submit(&[flat(1, r.sound, BUS_UI, 1.0, 1.0, 0)]);
        mix(&mut r, 7 * FRAME)
    };
    let (off, on) = (run(false), run(true));
    assert!(off.iter().any(|&s| s != 0.0));
    assert!(on[..2 * DELAY].iter().all(|&s| s == 0.0));
    assert_eq!(
        on[2 * DELAY..],
        off[..off.len() - 2 * DELAY],
        "bit-identical, DELAY late"
    );
}

#[test]
fn the_soft_clip_is_the_identity_to_the_ceiling_and_stays_under_1() {
    use crate::limit::soft_clip;
    for x in [0.0, 0.25, -0.5, CEILING, -CEILING] {
        assert_eq!(soft_clip(x), x);
    }
    let mut last = CEILING;
    for k in 1..100 {
        let x = CEILING + k as f32 * 0.05;
        let y = soft_clip(x);
        assert!(y >= last && y <= 1.0, "{x} -> {y}");
        assert_eq!(soft_clip(-x), -y);
        last = y;
    }
}

#[test]
fn voices_standing_on_a_paused_bus_end_at_once_when_stopped_or_dropped() {
    let tone = vec![8192i16; 4 * FRAME];
    for binaural in [false, true] {
        let (mut r, _) = rigs(&[&tone], binaural);
        let mut b = r.audio.instance();
        let mut batch = vec![listener([0.0; 3], [0.0, 0.0, -1.0])];
        // Positioned voices, more than the nearest, and a flat one.
        let positioned = NEAREST as u32 + 4;
        for h in 1..=positioned {
            if let Command::Play(mut p) = at(h, r.sound, [h as f32, 0.0, -5.0], 0.5) {
                p.flags = LOOP;
                batch.push(Command::Play(p));
            }
        }
        batch.push(flat(positioned + 1, r.sound, BUS_WORLD, 0.5, 1.0, LOOP));
        batch.push(bus(BUS_WORLD, 1.0, 0.0, true));
        b.submit(&batch);
        mix(&mut r, 3 * FRAME);
        assert_eq!(r.mixer.playing(), positioned as usize + 1);
        let (l, rr) = render(&mut r.mixer, FRAME);
        assert!(l.iter().chain(&rr).all(|&s| s == 0.0), "binaural {binaural}: paused");
        // A Stop ends a voice standing still at once; dropping the
        // instance ends the rest at once.
        b.submit(&[Command::Stop(Stop { voice: 3, fade: 0.5 })]);
        mix(&mut r, FRAME);
        assert_eq!(ended(&mut b), [3]);
        assert_eq!(r.mixer.playing(), positioned as usize);
        drop(b);
        mix(&mut r, FRAME);
        assert_eq!(r.mixer.playing(), 0, "binaural {binaural}");
    }
}

/// An `end_all` with a fade (the module's frames stopped:
/// `ae_render::module::IDLE_FADE`, 0.1 s) ends every voice of the
/// instance, positioned and flat, and reports each, whether its bus runs or
/// stands still in a pause.
#[test]
fn an_end_all_with_a_fade_ends_and_reports_every_voice_on_a_running_or_paused_bus() {
    let tone = vec![8192i16; 4 * FRAME];
    for paused in [false, true] {
        let (mut r, _) = rigs(&[&tone], false);
        let mut b = r.audio.instance();
        let mut batch = vec![listener([0.0; 3], [0.0, 0.0, -1.0])];
        for h in 1..=3u32 {
            if let Command::Play(mut p) = at(h, r.sound, [h as f32, 0.0, -5.0], 0.5) {
                p.flags = LOOP;
                batch.push(Command::Play(p));
            }
        }
        batch.push(flat(4, r.sound, BUS_UI, 0.5, 1.0, LOOP));
        batch.push(bus(BUS_WORLD, 1.0, 0.0, paused));
        b.submit(&batch);
        mix(&mut r, 3 * FRAME);
        assert_eq!(r.mixer.playing(), 4);
        b.end_all(0.1);
        // 0.1 s is 4,800 samples: past it, every voice has ended.
        mix(&mut r, 4800 + 2 * FRAME);
        assert_eq!(r.mixer.playing(), 0, "paused {paused}");
        let mut out = ended(&mut b);
        out.sort();
        assert_eq!(out, [1, 2, 3, 4], "paused {paused}");
        let (l, rr) = render(&mut r.mixer, FRAME);
        assert!(l.iter().chain(&rr).all(|&s| s == 0.0), "paused {paused}: silent");
    }
}

#[test]
fn a_stolen_voice_that_was_heard_fades_out() {
    let tone = vec![8192i16; 4 * FRAME];
    let (mut r, _) = rigs(&[&tone], false);
    // 255 nearly silent voices of high priority, and one heard voice of
    // the lowest score.
    let mut plays: Vec<Command> = (1..VOICES as u32)
        .map(|h| flat(h, r.sound, BUS_UI, 1e-4, 1000.0, LOOP))
        .collect();
    plays.push(flat(1000, r.sound, BUS_UI, 1.0, 0.01, LOOP));
    r.sink.submit(&plays);
    mix(&mut r, 2 * FRAME);
    let rest = 0.25 * 1e-4 * (VOICES - 1) as f32;
    // A nearly silent newcomer steals it: it fades over 5 ms (240
    // samples), not at once.
    r.sink.submit(&[flat(2000, r.sound, BUS_UI, 1e-6, 1e5, LOOP)]);
    let out = left(&mix(&mut r, FRAME));
    assert_eq!(ended(&mut r.sink), [1000]);
    let near = |a: f32, b: f32| (a - b).abs() < 1e-3;
    assert!(near(out[0], 0.25 + rest), "{}", out[0]);
    assert!(near(out[120], 0.125 + rest), "half way: {}", out[120]);
    assert!(out[240..].iter().all(|&s| near(s, rest)), "faded out");
}

#[test]
fn a_slow_frame_with_few_voices_leaves_the_limit() {
    let tone = vec![8192i16; 4 * FRAME];
    let (mut r, _) = rigs(&[&tone], false);
    let step = Arc::new(AtomicU64::new(6000));
    r.mixer.set_clock(Some(clock(&step)));
    let plays: Vec<Command> = (1..=3).map(|h| flat(h, r.sound, BUS_UI, 0.1, 1.0, LOOP)).collect();
    r.sink.submit(&plays);
    mix(&mut r, 3 * FRAME);
    assert_eq!(r.mixer.limit(), VOICES, "3 voices are not the load");
    let stats = r.audio.stats();
    assert_eq!((stats.over_budget, stats.stolen), (3, 0));
    assert!(ended(&mut r.sink).is_empty());
}

#[test]
fn the_effects_and_music_past_its_ceiling_sum_to_the_ceiling_at_most() {
    use crate::limit::{Limiter, MUSIC_CEILING};
    let loud = |seed: usize, by: f32| -> Vec<f32> {
        (0..200 * FRAME)
            .map(|i| {
                // Bursts, so the gains fall and come back.
                let on = !(i / (seed * 1000)).is_multiple_of(3);
                let x = ((i * 7919 * seed) % 20_011) as f32 / 10_005.0 - 1.0;
                if on { x * by } else { x * by * 0.1 }
            })
            .collect()
    };
    for (effects, music) in [(3.0, 0.5), (3.0, 1.0), (0.4, 2.0), (0.0, 2.0)] {
        let (mut frame, music_in) = (loud(3, effects), loud(5, music));
        let full: Vec<f32> = frame.iter().map(|s| s.abs()).collect();
        Limiter::new().process(&mut frame, &full, &music_in);
        let peak = frame.iter().fold(0.0f32, |m, s| m.max(s.abs()));
        let most = if effects == 0.0 { MUSIC_CEILING } else { CEILING };
        assert!(peak <= most * (1.0 + 1e-5), "{effects} on {music}: peak {peak}");
        assert!(peak > 0.8 * most, "{effects} on {music}: peak {peak}");
    }
}

#[test]
fn the_limiters_release_comes_back_to_exactly_1() {
    let mut limiter = crate::limit::Limiter::new();
    let mut loud = vec![2.0f32; 2 * FRAME];
    let silence = vec![0.0f32; 2 * FRAME];
    let full = loud.clone();
    limiter.process(&mut loud, &full, &silence);
    // A second and a half of a quiet signal: the release reaches 1, and
    // the output is the input, DELAY samples late.
    let quiet: Vec<f32> = (0..2 * FRAME).map(|i| ((i % 37) as f32 - 18.0) / 100.0).collect();
    let mut out = Vec::new();
    for _ in 0..150 {
        let mut f = quiet.clone();
        let full: Vec<f32> = f.iter().map(|s| s.abs()).collect();
        limiter.process(&mut f, &full, &silence);
        out = f;
    }
    let mut late = vec![0.0; 2 * FRAME];
    late[2 * DELAY..].copy_from_slice(&quiet[..2 * (FRAME - DELAY)]);
    late[..2 * DELAY].copy_from_slice(&quiet[2 * (FRAME - DELAY)..]);
    assert_eq!(out, late);
}
