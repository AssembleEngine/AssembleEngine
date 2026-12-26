//! Playlists streamed through the music thread and mixed with no device.

use super::*;
use crate::{Audio, Instance, Mixer, decode};
use ae_render_abi::module::audio::{
    BUS_MUSIC, BUS_UI, Bus, Command, FLAT, LOOP, Listener, Music as Choice, Play, Track,
};
use std::sync::atomic::AtomicUsize;
use std::time::Instant;

const A: &str = "audio/a.wav";
const B: &str = "audio/b.wav";
const C: &str = "audio/c.wav";

/// `frames` of a constant level, stereo at 48 kHz.
fn level(v: f32, frames: usize) -> Vec<u8> {
    decode::wav_i16(RATE, 2, &vec![(v * 32768.0) as i16; frames * 2])
}

type Files = Vec<(&'static str, Vec<u8>)>;

/// The mixer without its limiter, so samples come out as mixed; and how
/// often each file was read.
fn start(files: Files) -> (Audio, Mixer, Arc<AtomicUsize>) {
    let reads = Arc::new(AtomicUsize::new(0));
    let count = reads.clone();
    let (audio, mut mixer) = Audio::new(Arc::new(move |path: &str| {
        count.fetch_add(1, Ordering::Relaxed);
        files.iter().find(|(p, _)| *p == path).map(|(_, b)| b.clone().into())
    }));
    mixer.set_limiter(false);
    (audio, mixer, reads)
}

fn list(tracks: &[&str], crossfade: f32, flags: u32) -> Playlist {
    Playlist {
        tracks: tracks
            .iter()
            .map(|p| Track {
                path: p.to_string(),
                gain: 1.0,
            })
            .collect(),
        crossfade,
        flags,
    }
}

fn choose(sink: &mut Instance, playlist: u32, fade_out: f32, fade_in: f32) {
    sink.submit(&[Command::Music(Choice {
        playlist,
        fade_out,
        fade_in,
        next: 0,
    })]);
}

fn next(sink: &mut Instance, playlist: u32, fade: f32) {
    sink.submit(&[Command::Music(Choice {
        playlist,
        fade_out: fade,
        fade_in: fade,
        next: 1,
    })]);
}

fn until(what: &str, mut done: impl FnMut() -> bool) {
    let started = Instant::now();
    while !done() {
        assert!(started.elapsed() < Duration::from_secs(20), "{what}: never");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Wait for the thread's change of music.
fn cued(audio: &Audio) {
    until("a cue", || !audio.hub.music.is_empty());
}

/// The left side of `frames` mix frames, rendered no faster than the music
/// thread decodes.
fn render(mixer: &mut Mixer, frames: usize) -> Vec<f32> {
    let mut left = Vec::new();
    let mut out = [0.0; FRAME * 2];
    for _ in 0..frames {
        until("decoded music", || mixer.music_waits());
        mixer.render(&mut out);
        left.extend(out.iter().step_by(2));
    }
    left
}

#[test]
fn a_stream_gives_the_samples_a_whole_decode_gives() {
    let tone = |rate: u32, channels: u16, frames: usize| {
        let samples: Vec<i16> = (0..frames * channels as usize)
            .map(|i| ((i * 7919) % 20011) as i16 - 10000)
            .collect();
        decode::wav_i16(rate, channels, &samples)
    };
    let mut files = vec![
        ("v48.ogg", include_bytes!("../fixtures/vorbis_48k_stereo.ogg").to_vec()),
        ("v44.ogg", include_bytes!("../fixtures/vorbis_44k_mono.ogg").to_vec()),
        ("48.wav", tone(48_000, 2, 5000)),
    ];
    // Shorter than a block, a whole number of blocks, and in between.
    for frames in [1, 147, 1029, 1176, 2058, 4410, 44_100] {
        files.push(("44.wav", tone(44_100, 2, frames)));
        files.push(("96.wav", tone(96_000, 1, frames)));
        files.push(("22.wav", tone(22_050, 2, frames)));
    }
    for (name, bytes) in files {
        let whole = decode::decode(name, bytes.clone()).unwrap();
        let mut stream = Stream::open(name, bytes).unwrap();
        let mut got = Vec::new();
        while stream.next(|l, r| got.push([l, r])).unwrap() {}
        let want: Vec<[f32; 2]> = (0..whole.frames())
            .map(|i| match whole.channels {
                1 => [whole.samples[i]; 2],
                _ => [whole.samples[2 * i], whole.samples[2 * i + 1]],
            })
            .collect();
        assert_eq!(got.len(), want.len(), "{name}");
        assert!(got == want, "{name}: other samples");
    }
}

#[test]
fn a_playlist_plays_its_tracks_with_no_gap_and_repeats() {
    // Neither is a whole number of mix frames.
    let (a, b) = (3 * FRAME + 100, 2 * FRAME + 7);
    let (audio, mut mixer, _) = start(vec![(A, level(0.25, a)), (B, level(0.5, b))]);
    let mut sink = audio.instance();
    let id = sink.playlist(&list(&[A, B], 0.0, REPEAT));
    assert_eq!(
        id,
        sink.playlist(&list(&[A, B], 0.0, REPEAT)),
        "one id for one playlist"
    );
    assert_ne!(id, sink.playlist(&list(&[B, A], 0.0, REPEAT)));
    choose(&mut sink, id, 0.0, 0.0);
    cued(&audio);
    let out = render(&mut mixer, 20);
    for (i, &s) in out.iter().enumerate() {
        let want = if i % (a + b) < a { 0.25 } else { 0.5 };
        assert_eq!(s, want, "sample {i}");
    }
    assert_eq!(audio.stats().starved, 0);
}

#[test]
fn without_repeat_the_music_ends_and_starts_over_when_chosen_again() {
    let (audio, mut mixer, _) = start(vec![(A, level(0.25, FRAME + 10)), (B, level(0.5, FRAME))]);
    let mut sink = audio.instance();
    let id = sink.playlist(&list(&[A, B], 0.0, 0));
    for _ in 0..2 {
        choose(&mut sink, id, 0.0, 0.0);
        cued(&audio);
        let out = render(&mut mixer, 4);
        assert_eq!(out.iter().filter(|&&s| s == 0.25).count(), FRAME + 10);
        assert_eq!(out.iter().filter(|&&s| s == 0.5).count(), FRAME);
        assert!(out[2 * FRAME + 10..].iter().all(|&s| s == 0.0));
        assert_eq!(mixer.decks(), 0);
        choose(&mut sink, MISSING, 0.0, 0.0);
        cued(&audio);
        render(&mut mixer, 1);
    }
}

#[test]
fn a_track_fades_into_the_next_at_constant_power() {
    let fade = RATE as usize / 10;
    let len = RATE as usize / 2;
    let (audio, mut mixer, _) = start(vec![(A, level(0.25, len)), (B, level(0.5, len))]);
    let mut sink = audio.instance();
    let id = sink.playlist(&list(&[A, B], 0.1, 0));
    choose(&mut sink, id, 0.0, 0.0);
    cued(&audio);
    let out = render(&mut mixer, 100);
    // A alone, the fade over its last 0.1 s, then B to its end.
    assert!(out[..len - fade].iter().all(|&s| s == 0.25));
    for i in 0..fade {
        let x = (i as f32 + 0.5) / fade as f32 * std::f32::consts::FRAC_PI_2;
        let want = 0.25 * x.cos() + 0.5 * x.sin();
        assert!((out[len - fade + i] - want).abs() < 1e-4, "{i}");
    }
    assert!(out[len..2 * len - fade].iter().all(|&s| s == 0.5));
    assert!(out[2 * len - fade..].iter().all(|&s| s == 0.0));
}

#[test]
fn a_change_of_playlist_fades_one_out_as_the_other_fades_in() {
    let long = 20 * RATE as usize;
    let (audio, mut mixer, _) = start(vec![(A, level(0.25, long)), (B, level(0.5, long))]);
    let mut sink = audio.instance();
    let a = sink.playlist(&list(&[A], 0.0, REPEAT));
    let b = sink.playlist(&list(&[B], 0.0, REPEAT));
    // From nothing: a fade in alone, no step.
    choose(&mut sink, a, 0.0, 0.2);
    cued(&audio);
    let out = render(&mut mixer, 40);
    assert!(out[0].abs() < 1e-3);
    assert!(out.windows(2).all(|w| w[1] >= w[0] && w[1] - w[0] < 1e-3));
    assert_eq!(out.last(), Some(&0.25));
    // The change is heard at once, though the ring holds seconds of A.
    choose(&mut sink, b, 0.2, 0.2);
    cued(&audio);
    let out = render(&mut mixer, 40);
    assert_eq!(mixer.decks(), 1, "A is gone");
    let mid = out[RATE as usize / 10];
    let want = (0.25 + 0.5) * std::f32::consts::FRAC_1_SQRT_2;
    assert!((mid - want).abs() < 0.02, "{mid} for {want}");
    assert!(out.windows(2).all(|w| (w[1] - w[0]).abs() < 1e-3), "no step");
    assert_eq!(out.last(), Some(&0.5));
    // The one that plays, chosen again, plays on.
    choose(&mut sink, b, 0.0, 0.0);
    std::thread::sleep(Duration::from_millis(50));
    assert!(audio.hub.music.is_empty());
    // None: it fades out and its ring is freed.
    choose(&mut sink, MISSING, 0.1, 0.0);
    cued(&audio);
    let out = render(&mut mixer, 20);
    assert_eq!((mixer.decks(), out.last()), (0, Some(&0.0)));
}

#[test]
fn a_change_before_the_fade_in_began_leaves_no_deck_behind() {
    let long = 20 * RATE as usize;
    let (audio, mut mixer, _) = start(vec![(A, level(0.25, long)), (B, level(0.5, long))]);
    let mut sink = audio.instance();
    let a = sink.playlist(&list(&[A], 0.0, REPEAT));
    let b = sink.playlist(&list(&[B], 0.0, REPEAT));
    choose(&mut sink, a, 1.0, 1.0);
    choose(&mut sink, b, 1.0, 0.0);
    until("both cues", || audio.hub.music.len() == 2);
    let out = render(&mut mixer, 3);
    assert_eq!(mixer.decks(), 1);
    assert_eq!(out.last(), Some(&0.5));
}

#[test]
fn a_playlist_goes_on_with_the_track_after_the_last_it_played() {
    let long = 20 * RATE as usize;
    let (audio, mut mixer, _) = start(vec![
        (A, level(0.25, long)),
        (B, level(0.5, long)),
        (C, level(0.75, long)),
    ]);
    let mut sink = audio.instance();
    let id = sink.playlist(&list(&[A, B, C], 0.0, REPEAT));
    for want in [0.25, 0.5, 0.75, 0.25] {
        choose(&mut sink, id, 0.0, 0.0);
        cued(&audio);
        assert_eq!(render(&mut mixer, 3).last(), Some(&want));
        choose(&mut sink, MISSING, 0.0, 0.0);
        cued(&audio);
        render(&mut mixer, 2);
    }
}

#[test]
fn the_next_track_fades_in_at_once_and_goes_round() {
    let long = 20 * RATE as usize;
    let (audio, mut mixer, _) = start(vec![
        (A, level(0.25, long)),
        (B, level(0.5, long)),
        (C, level(0.75, long)),
    ]);
    let mut sink = audio.instance();
    let id = sink.playlist(&list(&[A, B, C], 1.0, REPEAT));
    // Nothing plays yet: it begins with the first.
    next(&mut sink, id, 0.0);
    cued(&audio);
    assert_eq!(render(&mut mixer, 3).last(), Some(&0.25));
    for want in [0.5, 0.75, 0.25] {
        next(&mut sink, id, 0.1);
        cued(&audio);
        let out = render(&mut mixer, 20);
        assert!(out.windows(2).all(|w| (w[1] - w[0]).abs() < 2e-3), "no step");
        assert_eq!((mixer.decks(), out.last()), (1, Some(&want)));
    }
    // Asked twice at once: two on.
    next(&mut sink, id, 0.0);
    next(&mut sink, id, 0.0);
    until("both cues", || audio.hub.music.len() == 2);
    assert_eq!(render(&mut mixer, 3).last(), Some(&0.75));
    // With no music there is no next track.
    choose(&mut sink, MISSING, 0.0, 0.0);
    cued(&audio);
    render(&mut mixer, 2);
    next(&mut sink, MISSING, 0.0);
    std::thread::sleep(Duration::from_millis(50));
    assert!(audio.hub.music.is_empty());
}

/// The thread opens a track seconds before it is heard. The next track is
/// the one after what the player hears, not after what is open: with two
/// tracks that would be the one playing again.
#[test]
fn the_next_track_is_not_skipped_when_it_was_opened_ahead() {
    // A ends inside the ring, or its fade into B is under way.
    let (second, long) = (RATE as usize, 20 * RATE as usize);
    for (crossfade, played) in [(0.0, 0.1), (0.5, 0.1), (0.5, 0.75)] {
        let (audio, mut mixer, reads) = start(vec![(A, level(0.25, second)), (B, level(0.5, long))]);
        let mut sink = audio.instance();
        let id = sink.playlist(&list(&[A, B], crossfade, REPEAT));
        choose(&mut sink, id, 0.0, 0.0);
        cued(&audio);
        until("B opened", || reads.load(Ordering::Relaxed) == 2);
        render(&mut mixer, (played * second as f32) as usize / FRAME);
        next(&mut sink, id, 0.0);
        cued(&audio);
        let out = render(&mut mixer, 3);
        assert_eq!(out.last(), Some(&0.5), "crossfade {crossfade}, {played} s played");
    }
    // B alone is heard, so A is next.
    let (audio, mut mixer, _) = start(vec![(A, level(0.25, second)), (B, level(0.5, long))]);
    let mut sink = audio.instance();
    let id = sink.playlist(&list(&[A, B], 0.5, REPEAT));
    choose(&mut sink, id, 0.0, 0.0);
    cued(&audio);
    assert_eq!(render(&mut mixer, 2 * second / FRAME).last(), Some(&0.5));
    next(&mut sink, id, 0.0);
    cued(&audio);
    assert_eq!(render(&mut mixer, 3).last(), Some(&0.25));
}

/// What fades out plays on to its end and takes no turn of the playlist.
#[test]
fn the_track_left_opens_no_other_while_it_fades_out() {
    let (second, long) = (RATE as usize, 20 * RATE as usize);
    let files = vec![
        (A, level(0.25, 3 * second)),
        (B, level(0.5, long)),
        (C, level(0.75, long)),
    ];
    let (audio, mut mixer, _) = start(files);
    let mut sink = audio.instance();
    let id = sink.playlist(&list(&[A, B, C], 0.0, REPEAT));
    choose(&mut sink, id, 0.0, 0.0);
    cued(&audio);
    render(&mut mixer, 3);
    // A's end comes within the fade.
    next(&mut sink, id, 5.0);
    cued(&audio);
    assert_eq!(render(&mut mixer, 6 * second / FRAME).last(), Some(&0.5));
    next(&mut sink, id, 0.0);
    cued(&audio);
    assert_eq!(render(&mut mixer, 3).last(), Some(&0.75), "C, not the track after it");
}

/// The track named is the one the mixer plays, not the one decoded for later
/// or that of the music before.
#[test]
fn the_track_heard_is_named() {
    let (second, long) = (RATE as usize, 20 * RATE as usize);
    let (audio, mut mixer, reads) = start(vec![
        (A, level(0.25, second)),
        (B, level(0.5, long)),
        (C, level(0.75, long)),
    ]);
    let mut sink = audio.instance();
    assert_eq!(sink.track(), MISSING);
    // A file that is not there keeps its place in the list.
    let id = sink.playlist(&list(&["audio/none.wav", A, B], 0.5, REPEAT));
    choose(&mut sink, id, 0.0, 0.0);
    cued(&audio);
    until("A", || sink.track() == 1);
    until("B opened", || reads.load(Ordering::Relaxed) == 3);
    render(&mut mixer, 40);
    // Two of the thread's rounds: B is decoded, A is heard.
    std::thread::sleep(3 * TICK);
    assert_eq!(sink.track(), 1);
    // B, once it fades in.
    render(&mut mixer, 20);
    until("B", || sink.track() == 2);
    // Another playlist's: never B's place in it.
    let other = sink.playlist(&list(&[C], 0.0, REPEAT));
    choose(&mut sink, other, 1.0, 1.0);
    until("C", || match sink.track() {
        MISSING => false,
        k => {
            assert_eq!(k, 0);
            true
        }
    });
    cued(&audio);
    render(&mut mixer, 10);
    std::thread::sleep(3 * TICK);
    assert_eq!(sink.track(), 0);
    choose(&mut sink, MISSING, 0.0, 0.0);
    assert_eq!(sink.track(), MISSING);
    // One that ends: none.
    let once = sink.playlist(&list(&[A], 0.0, 0));
    choose(&mut sink, once, 0.0, 0.0);
    until("both cues", || audio.hub.music.len() == 2);
    until("A", || sink.track() == 0);
    render(&mut mixer, second / FRAME + 2);
    until("its end", || sink.track() == MISSING);
}

#[test]
fn music_takes_no_voice_and_no_sound_takes_its_place() {
    let (audio, mut mixer, _) = start(vec![(A, level(0.25, 20 * RATE as usize)), (B, level(0.001, 1000))]);
    let mut sink = audio.instance();
    let id = sink.playlist(&list(&[A], 0.0, REPEAT));
    choose(&mut sink, id, 0.0, 0.0);
    cued(&audio);
    let effect = sink.sound(B);
    until("the effect", || sink.ready(effect) == crate::READY);
    // Twice as many loud, important sounds as may play.
    let batch: Vec<Command> = (1..=2 * crate::VOICES as u32)
        .map(|voice| {
            Command::Play(Play {
                voice,
                sound: effect,
                bus: BUS_UI,
                flags: FLAT | LOOP,
                gain: 0.0,
                priority: 1e6,
                ..Play::default()
            })
        })
        .collect();
    sink.submit(&batch);
    let out = render(&mut mixer, 10);
    assert!(out.iter().all(|&s| s == 0.25), "the music, whole");
    let stats = audio.stats();
    assert_eq!(stats.voices, crate::VOICES as u64, "every voice is a sound's");
    assert_eq!((mixer.decks(), stats.starved), (1, 0));
}

#[test]
fn loud_effects_make_room_for_the_music_and_do_not_lower_it() {
    use crate::limit::{CEILING, DELAY};
    // Music that moves, and an effect on the left only.
    let tune: Vec<i16> = (0..RATE as usize)
        .flat_map(|i| [(12_000.0 * (i as f32 * 0.05).sin()) as i16; 2])
        .collect();
    let blast: Vec<i16> = (0..RATE as usize / 2)
        .flat_map(|i| [((i * 7919) % 60_013) as i16 / 2, 0])
        .collect();
    let run = |blasts: u32| {
        let (audio, mut mixer, _) = start(vec![
            (A, decode::wav_i16(RATE, 2, &tune)),
            (B, decode::wav_i16(RATE, 2, &blast)),
        ]);
        mixer.set_limiter(true);
        let mut sink = audio.instance();
        let id = sink.playlist(&list(&[A], 0.0, REPEAT));
        choose(&mut sink, id, 0.0, 0.0);
        cued(&audio);
        let effect = sink.sound(B);
        until("the effect", || sink.ready(effect) == crate::READY);
        let batch: Vec<Command> = (1..=blasts)
            .map(|voice| {
                Command::Play(Play {
                    voice,
                    sound: effect,
                    bus: BUS_UI,
                    flags: FLAT,
                    gain: 1.0,
                    pitch: 1.0,
                    ..Play::default()
                })
            })
            .collect();
        sink.submit(&batch);
        let mut all = Vec::new();
        let mut out = [0.0; FRAME * 2];
        for _ in 0..40 {
            until("decoded music", || mixer.music_waits());
            mixer.render(&mut out);
            all.extend_from_slice(&out);
        }
        all
    };
    let (alone, battle) = (run(0), run(20));
    let side = |v: &[f32], c: usize| v.iter().skip(c).step_by(2).copied().collect::<Vec<f32>>();
    assert!(side(&alone, 1)[DELAY..].iter().any(|s| s.abs() > 0.3));
    assert!(side(&battle, 1) == side(&alone, 1), "the music, untouched");
    let left = side(&battle, 0);
    let peak = left.iter().fold(0.0f32, |m, s| m.max(s.abs()));
    assert!(peak <= CEILING * (1.0 + 1e-5), "peak {peak}");
    assert!(peak > 0.8 * CEILING, "the effects are limited, not silenced ({peak})");
}

#[test]
fn the_buses_and_the_users_volume_reach_the_music_and_a_pause_holds_it() {
    // A ramp, so a place in it is a value.
    let samples: Vec<i16> = (0..32_000).flat_map(|i| [i as i16; 2]).collect();
    let (audio, mut mixer, _) = start(vec![(A, decode::wav_i16(RATE, 2, &samples))]);
    let mut sink = audio.instance();
    let id = sink.playlist(&list(&[A], 0.0, 0));
    choose(&mut sink, id, 0.0, 0.0);
    cued(&audio);
    let at = |s: f32| (s * 32768.0).round() as i32;
    let first = render(&mut mixer, 2);
    assert_eq!(at(first[2 * FRAME - 1]), 2 * FRAME as i32 - 1);
    let pause = |paused| {
        Command::Bus(Bus {
            bus: BUS_MUSIC,
            gain: 1.0,
            fade: 0.0,
            paused,
        })
    };
    sink.submit(&[pause(1)]);
    // The pause's own fade takes less than a frame; then it stands.
    render(&mut mixer, 1);
    assert!(render(&mut mixer, 30).iter().all(|&s| s == 0.0));
    sink.submit(&[pause(0)]);
    let on = render(&mut mixer, 2);
    assert_eq!(at(on[2 * FRAME - 1]), 5 * FRAME as i32 - 1, "from where it stood");
    audio.set_volume(BUS_MUSIC, 0.0);
    render(&mut mixer, 1);
    assert!(render(&mut mixer, 2).iter().all(|&s| s == 0.0), "the user's volume");
}

#[test]
fn an_instance_whose_frames_stopped_holds_its_music_until_its_next_command() {
    let (audio, mut mixer, _) = start(vec![(A, level(0.25, 20 * RATE as usize))]);
    let mut sink = audio.instance();
    let id = sink.playlist(&list(&[A], 0.0, REPEAT));
    choose(&mut sink, id, 0.0, 0.0);
    cued(&audio);
    render(&mut mixer, 2);
    sink.end_all(0.05);
    let out = render(&mut mixer, 40);
    assert!(out.windows(2).all(|w| w[1] <= w[0]), "it fades out");
    assert!(out[10 * FRAME..].iter().all(|&s| s == 0.0));
    assert_eq!(mixer.decks(), 1, "and waits");
    // The module's next frame, which knows nothing of it.
    sink.submit(&[Command::Listener(Listener {
        pos: [0.0; 3],
        forward: [0.0, 0.0, -1.0],
        up: [0.0, 1.0, 0.0],
    })]);
    let out = render(&mut mixer, 60);
    assert!(out.windows(2).all(|w| w[1] >= w[0]), "it fades in again");
    assert_eq!(out.last(), Some(&0.25));
}

#[test]
fn a_dropped_instances_music_fades_out_and_the_others_plays_on() {
    let long = 20 * RATE as usize;
    let (audio, mut mixer, _) = start(vec![(A, level(0.25, long)), (B, level(0.5, long))]);
    let (mut old, mut new) = (audio.instance(), audio.instance());
    let a = old.playlist(&list(&[A], 0.0, REPEAT));
    let b = new.playlist(&list(&[B], 0.0, REPEAT));
    choose(&mut old, a, 0.0, 0.0);
    cued(&audio);
    render(&mut mixer, 2);
    choose(&mut new, b, 0.0, 0.0);
    cued(&audio);
    assert_eq!(render(&mut mixer, 2).last(), Some(&0.75));
    drop(old);
    let out = render(&mut mixer, 10);
    assert_eq!((mixer.decks(), out.last()), (1, Some(&0.5)));
}

#[test]
fn a_track_that_does_not_play_is_left_out_and_read_once() {
    let short = FRAME * 2;
    let (audio, mut mixer, reads) = start(vec![(A, b"no sound".to_vec()), (B, level(0.5, short))]);
    let mut sink = audio.instance();
    let id = sink.playlist(&list(&[A, "audio/none.ogg", B], 0.0, REPEAT));
    choose(&mut sink, id, 0.0, 0.0);
    cued(&audio);
    assert!(
        render(&mut mixer, 10).iter().all(|&s| s == 0.5),
        "only B, again and again"
    );
    // A playlist of nothing that plays: what played still fades out.
    let none = sink.playlist(&list(&[A, "audio/none.ogg"], 1.0, REPEAT | SHUFFLE));
    let before = reads.load(Ordering::Relaxed);
    choose(&mut sink, none, 0.0, 0.0);
    cued(&audio);
    assert_eq!(render(&mut mixer, 3).last(), Some(&0.0));
    assert_eq!(mixer.decks(), 0);
    assert!(
        reads.load(Ordering::Relaxed) <= before + RING,
        "the bad files are not read again"
    );
    let empty = sink.playlist(&Playlist::default());
    choose(&mut sink, empty, 0.0, 0.0);
    cued(&audio);
    render(&mut mixer, 2);
    assert_eq!(mixer.decks(), 0);
}

#[test]
fn a_shuffle_plays_every_track_each_time_through_and_none_twice_in_a_row() {
    for seed in 0..50 {
        let l = list(&["a", "b", "c", "d"], 0.0, REPEAT | SHUFFLE);
        let mut turns = Turns::new(&l, seed);
        let mut last = None;
        for _ in 0..20 {
            let mut round: Vec<usize> = (0..4).map(|_| turns.next().unwrap()).collect();
            assert_ne!(Some(round[0]), last, "seed {seed}");
            last = round.last().copied();
            round.sort_unstable();
            assert_eq!(round, [0, 1, 2, 3], "seed {seed}");
        }
    }
    let firsts: HashSet<usize> = (0..50)
        .map(|seed| Turns::new(&list(&["a", "b", "c"], 0.0, SHUFFLE), seed).next().unwrap())
        .collect();
    assert_eq!(firsts.len(), 3, "any may begin");
}
