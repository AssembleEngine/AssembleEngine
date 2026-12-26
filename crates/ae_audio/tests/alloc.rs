//! The mixer allocates nothing (docs/PLAN.md § Sound, Threads; step 4's
//! check): a counting allocator, counting on the mixing thread only and
//! only inside `Mixer::render`, sees no allocation, reallocation or free
//! over a thousand frames with 200 positioned voices. The voices cross
//! the nearest both ways, the listener turns, voices end and start, a
//! flat voice plays, and the mode switches between headphones and
//! speakers. Step 5's paths run too: the limiter, 300 more `Play`s past
//! the cap (stealing), `Gain` fades, `Pitch` changes, a bus paused and
//! resumed with fades, the user's volumes, and a clock that puts frames
//! over budget (the limit lowered, voices stolen, then raised). Music
//! plays under it all: playlists fade into each other, one ends, the
//! music stops, its bus pauses and an `end_all` holds it (the decks'
//! rings are freed by the music thread, not here). A test
//! binary of its own, so the allocator counts no other test.

use ae_audio::{Audio, FRAME, LOADING, Mixer, RATE, READY, decode};
use ae_render_abi::module::audio::{self as abi, Bus, Command, Gain, Listener, Move, Pitch, Play, Stop};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

struct Counting;

static COUNT: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static ON: Cell<bool> = const { Cell::new(false) };
}

fn note() {
    if ON.try_with(Cell::get).unwrap_or(false) {
        COUNT.fetch_add(1, Ordering::Relaxed);
    }
}

// Safety: every call goes to `System` unchanged; `note` only counts.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note();
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        note();
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        note();
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        note();
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Render `out` and count the allocations it made.
fn counted(mixer: &mut Mixer, out: &mut [f32]) -> usize {
    let before = COUNT.load(Ordering::Relaxed);
    ON.with(|c| c.set(true));
    mixer.render(out);
    ON.with(|c| c.set(false));
    COUNT.load(Ordering::Relaxed) - before
}

fn noise(n: usize, seed: u32) -> Vec<i16> {
    let mut x = seed;
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((x >> 16) as i16) / 4
        })
        .collect()
}

fn play(voice: u32, sound: u32, flags: u32, pos: [f32; 3], gain: f32) -> Command {
    Command::Play(Play {
        voice,
        sound,
        bus: if flags & abi::FLAT != 0 {
            abi::BUS_UI
        } else {
            abi::BUS_WORLD
        },
        flags,
        pos,
        gain,
        pitch: 1.0,
        priority: 1.0,
        near: 10.0,
        ..Play::default()
    })
}

/// A place on a ring around the origin: near for small `k`, far for large.
fn place(k: u32, frame: u32) -> [f32; 3] {
    let a = (k * 37 + frame) as f32 * 0.05;
    let d = 2.0 + (k % 50) as f32 * 6.0;
    [d * a.cos(), (k % 7) as f32 - 3.0, d * a.sin()]
}

#[test]
fn the_mixer_allocates_nothing_over_a_thousand_frames_with_200_voices() {
    // The counter counts.
    let before = COUNT.load(Ordering::Relaxed);
    ON.with(|c| c.set(true));
    drop(std::hint::black_box(Vec::<u8>::with_capacity(16)));
    ON.with(|c| c.set(false));
    assert_eq!(COUNT.load(Ordering::Relaxed) - before, 2, "an allocation and its free");

    let files: Vec<(String, Vec<u8>)> = vec![
        (
            "audio/loop.wav".into(),
            decode::wav_i16(RATE, 1, &noise(3 * FRAME + 17, 1)),
        ),
        ("audio/short.wav".into(), decode::wav_i16(RATE, 1, &noise(FRAME / 3, 2))),
        ("audio/flat.wav".into(), decode::wav_i16(RATE, 2, &noise(4 * FRAME, 3))),
        (
            "audio/song.wav".into(),
            decode::wav_i16(44_100, 2, &noise(44_100 * 4, 4)),
        ),
    ];
    let reader: ae_audio::Reader =
        Arc::new(move |path: &str| files.iter().find(|(p, _)| p == path).map(|(_, b)| b.clone().into()));
    let (audio, mut mixer) = Audio::new(reader);
    // A clock that moves `step` µs at each reading: a frame takes a step.
    let step = Arc::new(AtomicU64::new(1000));
    let clock_step = step.clone();
    let mut t = 0u64;
    mixer.set_clock(Some(Box::new(move || {
        t += clock_step.load(Ordering::Relaxed);
        Duration::from_micros(t)
    })));
    let mut sink = audio.instance();
    let sounds = ["audio/loop.wav", "audio/short.wav", "audio/flat.wav"].map(|p| sink.sound(p));
    let started = Instant::now();
    while sounds.iter().any(|&s| sink.ready(s) == LOADING) || !mixer.binaural() {
        assert!(started.elapsed() < Duration::from_secs(30), "never ready");
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(sounds.iter().all(|&s| sink.ready(s) == READY));
    let [looped, short, flat] = sounds;

    let mut batch = vec![Command::Listener(Listener {
        pos: [0.0; 3],
        forward: [0.0, 0.0, -1.0],
        up: [0.0, 1.0, 0.0],
    })];
    for k in 1..=200 {
        batch.push(play(k, looped, abi::LOOP, place(k, 0), 1.0 - k as f32 / 400.0));
    }
    batch.push(play(500, flat, abi::FLAT | abi::LOOP, [0.0; 3], 0.2));
    sink.submit(&batch);

    let songs = [0.5, 0.0].map(|crossfade| {
        sink.playlist(&abi::Playlist {
            tracks: vec![abi::Track {
                path: "audio/song.wav".into(),
                gain: 0.5,
            }],
            crossfade,
            // The second ends.
            flags: if crossfade > 0.0 { abi::REPEAT } else { 0 },
        })
    });
    let mut decks = 0;

    let mut out = vec![0.0; 2 * FRAME];
    let mut odd = vec![0.0; 2 * 300];
    let mut total = 0;
    let mut ended = Vec::new();
    for frame in 0..1000u32 {
        if frame % 250 == 125 {
            audio.set_speakers(frame % 500 == 125);
        }
        // Over budget now and then: the limit falls, voices are stolen,
        // and it rises again after a second under budget.
        step.store(if frame % 150 == 140 { 6000 } else { 1000 }, Ordering::Relaxed);
        if frame % 100 == 50 {
            audio.set_volume(abi::BUS_WORLD, 0.5 + (frame % 200) as f32 / 400.0);
            audio.set_volume(abi::MASTER, 0.9);
        }
        let a = frame as f32 * 0.01;
        let mut batch = vec![Command::Listener(Listener {
            pos: [a.sin(), 0.0, 0.0],
            forward: [a.sin(), 0.1, -a.cos()],
            up: [0.0, 1.0, 0.0],
        })];
        // Voices move between near and far: across the nearest both ways.
        for k in (1 + frame % 10..=200).step_by(10) {
            batch.push(Command::Move(Move {
                voice: k,
                pos: place((k + frame / 7) % 200, frame),
            }));
        }
        // Short voices start and end, some stopped early.
        if frame % 5 == 0 {
            for j in 0..4 {
                batch.push(play(1000 + (frame * 4 + j) % 64, short, 0, place(j * 13, frame), 0.7));
            }
            batch.push(Command::Stop(Stop {
                voice: 1000 + (frame * 4 + 2) % 64,
                fade: 0.002,
            }));
        }
        // Gains fade, pitches change.
        if frame % 7 == 0 {
            batch.push(Command::Gain(Gain {
                voice: 1 + frame % 200,
                gain: 0.2 + (frame % 5) as f32 * 0.2,
                fade: 0.05,
            }));
            batch.push(Command::Pitch(Pitch {
                voice: 1 + (frame * 3) % 200,
                pitch: 0.5 + (frame % 4) as f32 * 0.5,
            }));
        }
        // WORLD paused and resumed, its gain faded.
        if frame == 400 || frame == 460 {
            batch.push(Command::Bus(Bus {
                bus: abi::BUS_WORLD,
                gain: if frame == 400 { 0.5 } else { 1.0 },
                fade: 0.02,
                paused: (frame == 400) as u32,
            }));
        }
        // The music changes, stops, and is paused with its bus.
        if frame % 60 == 20 {
            batch.push(Command::Music(abi::Music {
                playlist: match frame / 60 % 3 {
                    2 => abi::MISSING,
                    k => songs[k as usize],
                },
                fade_out: 0.1,
                fade_in: 0.2,
                next: 1,
            }));
            // Its first frames are decoded by the next change.
            std::thread::sleep(Duration::from_millis(5));
        }
        if frame == 300 || frame == 320 {
            batch.push(Command::Bus(Bus {
                bus: abi::BUS_MUSIC,
                gain: 1.0,
                fade: 0.01,
                paused: (frame == 300) as u32,
            }));
        }
        if frame == 800 {
            sink.end_all(0.02);
        }
        // 300 more past the cap: the louder steal the quieter.
        if frame == 600 {
            for k in 0..300u32 {
                batch.push(play(
                    2000 + k,
                    flat,
                    abi::FLAT | abi::LOOP,
                    [0.0; 3],
                    0.001 * (k % 37) as f32,
                ));
            }
        }
        sink.submit(&batch);
        total += if frame % 3 == 0 {
            counted(&mut mixer, &mut odd)
        } else {
            counted(&mut mixer, &mut out)
        };
        sink.ended(&mut ended);
        decks = decks.max(mixer.decks());
    }
    assert_eq!(decks, 2, "one playlist faded into another");
    assert!(!ended.is_empty(), "short voices ended");
    assert!(out.iter().any(|&s| s != 0.0));
    let stats = audio.stats();
    assert_eq!(stats.panics, 0);
    assert!(stats.stolen > 0 && stats.over_budget > 0, "{stats:?}");
    assert_eq!(total, 0, "allocations in the mixer");
}
