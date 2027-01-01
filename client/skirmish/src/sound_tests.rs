use super::*;
use crate::fx::Fx;
use ae_render_sdk::audio::MISSING;
use ae_skirmish_components::{FX_RADAR, FX_WATER, FxRecord};

fn cat() -> &'static Catalogue {
    static CAT: std::sync::OnceLock<Catalogue> = std::sync::OnceLock::new();
    CAT.get_or_init(|| Catalogue::parse(include_bytes!("../../../games/skirmish/content/data/effects.json")).unwrap())
}

const SOUNDS: &[u8] = include_bytes!("../../../games/skirmish/content/audio/sounds.json");

/// The content's table with no din, so a test's plays are its records'
/// (the din's tests have [`with_din`]).
fn table() -> Table {
    Table {
        din: None,
        ..Table::parse(SOUNDS).unwrap()
    }
}

/// [`table`]'s with the content's din.
fn with_din() -> (Player, Fake) {
    (Player::new(Table::parse(SOUNDS).unwrap(), cat()), Fake::default())
}

/// [`table`]'s with the impacts as loud at any distance, so nothing but
/// the budget holds them back.
fn everywhere() -> (Player, Fake) {
    let mut t = table();
    let impact = t.effects.get_mut("impact").unwrap();
    (impact.near, impact.far) = (1.0e8, 1.0e9);
    (Player::new(t, cat()), Fake::default())
}

/// The engine's sound, faked: each path an id (its index), each id a
/// length (`lengths` by path; 1 s otherwise), and the paths asked for.
#[derive(Default)]
struct Fake {
    paths: Vec<String>,
    lengths: Vec<(&'static str, f32)>,
}

impl Host for Fake {
    fn sound(&mut self, path: &str) -> u32 {
        match self.paths.iter().position(|p| p == path) {
            Some(k) => k as u32,
            None => {
                self.paths.push(path.into());
                self.paths.len() as u32 - 1
            }
        }
    }
    fn length(&self, id: u32) -> f32 {
        let Some(path) = self.paths.get(id as usize) else {
            return 0.0;
        };
        self.lengths.iter().find(|(p, _)| p == path).map_or(1.0, |&(_, l)| l)
    }
}

impl Fake {
    fn path(&self, id: u32) -> &str {
        &self.paths[id as usize]
    }
}

fn listener() -> Listener {
    Listener {
        pos: [0.0, 0.0, 0.0],
        forward: [0.0, 0.0, -1.0],
        up: [0.0, 1.0, 0.0],
    }
}

fn want(name: &str, pos: [f32; 3], age: f32, seed: u32) -> Want {
    Want {
        effect: cat().effect(name).unwrap(),
        pos,
        age,
        seed,
        surface: surface::GROUND,
    }
}

/// A frame `dt` seconds after the last.
fn frame(dt: f32, wants: &[Want]) -> Frame<'_> {
    Frame {
        dt,
        speed: 1.0,
        listener: listener(),
        paused: false,
        switched: false,
        wants,
        movers: None,
        beams: &[],
    }
}

fn plays(commands: &[Command]) -> Vec<Play> {
    commands
        .iter()
        .filter_map(|c| match c {
            Command::Play(p) => Some(*p),
            _ => None,
        })
        .collect()
}

fn player() -> (Player, Fake) {
    (Player::new(table(), cat()), Fake::default())
}

#[test]
fn the_listener_sits_between_the_eye_and_the_focus_facing_it() {
    let l = listener_at([0.0, 100.0, 50.0, 0.8], [10.0, 0.0, -50.0, 150.0], 0.25);
    assert_eq!(l.pos, [2.5, 75.0, 25.0]);
    assert_eq!(l.forward, [10.0, -100.0, -100.0]);
    assert_eq!(l.up, [0.0, 1.0, 0.0]);
    assert_eq!(listener_at([1.0; 4], [5.0; 4], 0.0).pos, [1.0; 3]);
    assert_eq!(listener_at([1.0; 4], [5.0; 4], 1.0).pos, [5.0; 3]);
}

#[test]
fn an_effect_made_for_a_weapon_sounds_as_the_one_it_was() {
    let mut file: serde_json::Value =
        serde_json::from_slice(include_bytes!("../../../games/skirmish/content/data/effects.json")).unwrap();
    let own = serde_json::json!({"name": "own_hit", "sounds": "impact", "layers": [{"piece": "cannon_hit"}]});
    file["effects"].as_array_mut().unwrap().push(own);
    let cat = Catalogue::read(&file).unwrap();
    let p = Player::new(table(), &cat);
    let kind = |name: &str| p.by_effect[cat.effect(name).unwrap() as usize];
    assert!(kind("impact").is_some());
    assert_eq!(kind("own_hit"), kind("impact"));
}

#[test]
fn the_table_covers_every_effect_and_the_huds_sounds_with_files_that_exist() {
    let t = table();
    // (A piece is heard as the effect that has it, and an effect may have the
    // sounds of another.)
    let own = |e: &&crate::effects::Effect| !e.name.starts_with(crate::effects::PIECE) && e.sounds.is_none();
    let names: Vec<&str> = cat().effects.iter().filter(own).map(|e| e.name.as_str()).collect();
    assert_eq!(t.effects.len() + t.silent.len(), names.len());
    for name in &names {
        let silent = t.silent.iter().any(|n| n == name);
        assert!(silent || t.effects.contains_key(*name), "{name} has no sound");
    }
    assert!(HUD.iter().all(|n| t.hud.contains_key(*n)));
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../games/skirmish/content/");
    for f in t.files() {
        assert!(std::path::Path::new(dir).join(f).is_file(), "{f} is missing");
    }
    // The movement hum's loop is asked for last.
    assert_eq!(t.files().last(), Some(&"audio/hum.wav"));
    // The HUD asks for the table's files, the HUD's first.
    let (mut p, mut host) = player();
    p.start(&mut host);
    assert_eq!(host.paths, t.files());
    assert_eq!(
        &host.paths[..3],
        ["audio/click.wav", "audio/order.wav", "audio/select.wav"]
    );
    // A table's smallest sound is fine; a bad table is refused, with what
    // is wrong.
    let least = r#"{"effects": {"impact": {"files": ["audio/x.wav"], "near": 1, "far": 2}}}"#;
    assert_eq!(
        gain(Table::parse(least.as_bytes()).unwrap().effects["impact"].level),
        1.0
    );
    for bad in [
        r#"{"effects": {"impact": {"files": [], "near": 1, "far": 2}}}"#,
        r#"{"effects": {"impact": {"files": ["data/x.wav"], "near": 1, "far": 2}}}"#,
        r#"{"effects": {"impact": {"files": ["audio/x.wav"], "near": 1, "far": 2, "budget": 0}}}"#,
        r#"{"effects": {"impact": {"files": ["audio/x.wav"], "near": 1, "far": 2, "on": ["lava"]}}}"#,
        // A sound in the world says how far it carries.
        r#"{"effects": {"impact": {"files": ["audio/x.wav"]}}}"#,
        r#"{"effects": {"impact": {"files": ["audio/x.wav"], "near": 50}}}"#,
        r#"{"effects": {"impact": {"files": ["audio/x.wav"], "near": 50, "far": 50}}}"#,
        r#"{"effects": {"impact": {"files": ["audio/x.wav"], "near": 0, "far": 50}}}"#,
        r#"{"hud": {"beep": {"files": ["audio/x.wav"]}}}"#,
        r#"{"hud": {"click": {"files": ["audio/x.wav"], "far": 50}}}"#,
        r#"{"limits": {"cell": 0}}"#,
        r#"{"effect": {}}"#,
        r#"{"movement": {"files": [], "near": 1, "far": 2}}"#,
        r#"{"movement": {"files": ["data/hum.wav"], "near": 1, "far": 2}}"#,
        r#"{"movement": {"files": ["audio/hum.wav"], "near": 1, "far": 2, "speed": 0}}"#,
        r#"{"movement": {"files": ["audio/hum.wav"], "near": 2, "far": 1}}"#,
        r#"{"din": {"files": ["audio/rumble.wav"], "near": 2, "far": 1}}"#,
        r#"{"din": {"files": ["audio/rumble.wav"], "near": 1, "far": 2, "busy": 0}}"#,
    ] {
        assert!(Table::parse(bad.as_bytes()).is_err(), "{bad}");
    }
    assert!(Player::new(Table::empty(), cat()).take().is_empty());
}

#[test]
fn a_record_older_than_its_sound_starts_nothing() {
    assert_eq!(late_start(0.0, 0.25), Some(0.0));
    assert_eq!(late_start(-0.02, 0.25), Some(0.0), "a start in the frame's future");
    assert_eq!(late_start(0.25, 0.25), None);
    assert_eq!(late_start(0.0, 0.0), None, "not ready (or no sound)");
    // Through the player: shot.wav is 0.25 s.
    let (mut p, mut host) = player();
    host.lengths = vec![("audio/shot.wav", 0.25), ("audio/shot_b.wav", 0.22)];
    let wants = [
        want("muzzle_flash", [0.0, 0.0, -5.0], 0.1, 0),
        want("muzzle_flash", [40.0, 0.0, -5.0], 0.25, 0),
        want("muzzle_flash", [80.0, 0.0, -5.0], 1.0, 0),
    ];
    p.frame(&mut host, &frame(0.0, &wants));
    let started = plays(&p.take());
    assert_eq!(started.len(), 1);
    assert_eq!(host.path(started[0].sound), "audio/shot.wav");
    assert!((started[0].offset - 0.1).abs() < 1e-6);
    let c = p.counts("muzzle_flash").unwrap();
    assert_eq!((c.seen, c.late, c.started), (3, 2, 1));
    // A sound not ready (length 0) starts nothing either.
    host.lengths = vec![("audio/shot.wav", 0.0)];
    p.frame(&mut host, &frame(1.0 / 60.0, &wants[..1]));
    assert!(plays(&p.take()).is_empty());
}

#[test]
fn a_burst_of_500_impacts_in_one_cell_starts_at_most_the_budget() {
    let t = table();
    let impact = &t.effects["impact"];
    let budget = impact.budget as usize;
    // 500 in one 32 m cell: one start, at the loudest's place, its gain
    // raised by sqrt(500), at most `raise`.
    let (mut p, mut host) = player();
    let one_cell: Vec<Want> = (0..500)
        .map(|k| want("impact", [1.0 + (k % 25) as f32, 0.0, -1.0 - (k / 25) as f32], 0.0, k))
        .collect();
    p.frame(&mut host, &frame(0.0, &one_cell));
    let started = plays(&p.take());
    assert!(started.len() <= budget);
    assert_eq!(started.len(), 1);
    assert_eq!(started[0].pos, [1.0, 0.0, -1.0], "the nearest stands for them");
    assert_eq!(started[0].gain, gain(impact.level) * t.limits.raise);
    assert_eq!(started[0].priority, impact.priority);
    assert_eq!((started[0].near, started[0].far), (impact.near, impact.far));
    let c = p.counts("impact").unwrap();
    assert_eq!((c.seen, c.clustered, c.started), (500, 499, 1));

    // 500 in 500 cells, as loud: the budget's worth.
    let (mut p, mut host) = everywhere();
    let spread: Vec<Want> = (0..500)
        .map(|k| want("impact", [-40.0 * (k as f32 + 1.0), 0.0, 0.0], 0.0, k))
        .collect();
    p.frame(&mut host, &frame(0.0, &spread));
    let started = plays(&p.take());
    assert_eq!(started.len(), budget);
    assert!(
        started.iter().all(|s| s.gain == gain(impact.level)),
        "one each: not raised"
    );
    // The budget refills by the frames' steps: half a second, half of it.
    p.frame(&mut host, &frame(0.5, &spread));
    assert_eq!(plays(&p.take()).len(), budget / 2);
    // The same burst at once again: nothing left.
    p.frame(&mut host, &frame(0.0, &spread));
    assert!(plays(&p.take()).is_empty());
    // Another kind has its own budget.
    p.frame(&mut host, &frame(0.0, &[want("explosion", [0.0, 0.0, -10.0], 0.0, 0)]));
    assert_eq!(plays(&p.take()).len(), 1);

    // With the content's distances, the loudest (nearest) first.
    let (mut p, mut host) = player();
    p.frame(&mut host, &frame(0.0, &spread));
    let mut xs: Vec<f32> = plays(&p.take()).iter().map(|s| -s.pos[0]).collect();
    xs.sort_by(f32::total_cmp);
    assert!((budget / 2..=budget).contains(&xs.len()), "{}", xs.len());
    let nearest: Vec<f32> = (0..xs.len()).map(|k| 40.0 * (k as f32 + 1.0)).collect();
    assert_eq!(xs, nearest);

    // Far below hearing: nothing, and no budget spent.
    let (mut p, mut host) = player();
    let far = [want("impact", [0.0, 0.0, -1.0e6], 0.0, 0)];
    p.frame(&mut host, &frame(0.0, &far));
    assert!(plays(&p.take()).is_empty());
    assert_eq!(p.counts("impact").unwrap().quiet, 1);
}

#[test]
fn a_switch_stops_the_world_voices() {
    let c = cat();
    let mut fx = Fx::with(c);
    let (mut p, mut host) = player();
    let rec = |start: u64, name: &str, x: f32| FxRecord {
        start,
        pos: [x, 0.0, -10.0],
        scale: 1.0,
        effect: c.effect(name).unwrap(),
        seed: start as u32,
        ..FxRecord::default()
    };
    let run = |fx: &mut Fx, p: &mut Player, host: &mut Fake, records: &[FxRecord], tick: u64, observer: u32| {
        let switched = fx.from_records(records, tick, 0.0, observer, tick as f32 / 30.0, None);
        let f = FrameData {
            dt: 1.0 / 30.0,
            ..FrameData::default()
        };
        let wants = wants(fx.heard.drain(..), None, &f);
        p.frame(host, &Frame::of(&f, 1.0, 0.5, switched, &wants, None, &[]));
        (switched, p.take())
    };
    let (switched, first) = run(
        &mut fx,
        &mut p,
        &mut host,
        &[rec(10, "muzzle_flash", 0.0), rec(10, "explosion", 100.0)],
        11,
        0,
    );
    assert!(!switched, "the first observer is no switch");
    let world: Vec<u32> = plays(&first).iter().map(|p| p.voice).collect();
    assert_eq!(world.len(), 2);
    assert!(!first.iter().any(|c| matches!(c, Command::Stop(_))));
    p.hud(&mut host, "click");
    let ui = plays(&p.take())[0].voice;

    // Observer 1: the world voices stop, the HUD's click plays on, and
    // what the new observer sees plays after the stops.
    let (switched, second) = run(&mut fx, &mut p, &mut host, &[rec(12, "impact", 5.0)], 13, 1);
    assert!(switched);
    let stops: Vec<Stop> = second
        .iter()
        .filter_map(|c| match c {
            Command::Stop(s) => Some(*s),
            _ => None,
        })
        .collect();
    assert_eq!(stops.iter().map(|s| s.voice).collect::<Vec<_>>(), world);
    assert!(stops.iter().all(|s| s.fade == SWITCH_FADE));
    assert!(!stops.iter().any(|s| s.voice == ui));
    let new = plays(&second);
    assert_eq!(new.len(), 1);
    assert_eq!(host.path(new[0].sound), "audio/impact.wav");
    let last_stop = second.iter().rposition(|c| matches!(c, Command::Stop(_))).unwrap();
    let play = second.iter().position(|c| matches!(c, Command::Play(_))).unwrap();
    assert!(last_stop < play);
    // A voice stopped once is not stopped again at the next switch; the
    // new observer's is.
    let (_, third) = run(&mut fx, &mut p, &mut host, &[], 14, 2);
    let again: Vec<u32> = third
        .iter()
        .filter_map(|c| match c {
            Command::Stop(s) => Some(s.voice),
            _ => None,
        })
        .collect();
    assert_eq!(again, [new[0].voice]);
    // Ended handles are forgotten.
    assert_eq!(p.playing(), 4);
    p.ended(world.iter().copied().chain([ui, new[0].voice]));
    assert_eq!(p.playing(), 0);
}

#[test]
fn a_radar_record_plays_its_sound_and_its_upgrade_plays_none() {
    // Through the scene's glue and the player: a shot and an explosion on
    // radar start their sounds where the records put them; the
    // explosion's full record (it came into sight) starts no second one.
    let c = cat();
    let mut fx = Fx::with(c);
    let (mut p, mut host) = player();
    let boom = FxRecord {
        id: 0x1_0000_0009,
        start: 10,
        expires: 55,
        pos: [100.0, 1.0, -10.0],
        scale: 1.0,
        effect: c.effect("explosion").unwrap(),
        ..FxRecord::default()
    };
    let shot = FxRecord {
        id: 0,
        expires: 10,
        pos: [-100.0, 1.0, -10.0],
        effect: c.effect("muzzle_flash").unwrap(),
        ..boom
    };
    let f = FrameData {
        dt: 1.0 / 30.0,
        ..FrameData::default()
    };
    let mut run = |records: &[FxRecord], tick: u64| {
        let switched = fx.from_records(records, tick, 0.0, 0, tick as f32 / 30.0, None);
        let wants = wants(fx.heard.drain(..), None, &f);
        p.frame(&mut host, &Frame::of(&f, 1.0, 0.5, switched, &wants, None, &[]));
        plays(&p.take())
    };
    let started = run(&[boom.radar(), shot.radar()], 11);
    assert_eq!(boom.radar().flags, FX_RADAR);
    let mut xs: Vec<f32> = started.iter().map(|s| s.pos[0]).collect();
    xs.sort_by(f32::total_cmp);
    assert_eq!(xs, [-100.0, 100.0]);
    assert!(run(&[boom], 13).is_empty(), "no second sound");
}

#[test]
fn the_pause_pauses_the_world_bus_once_each_way() {
    let (mut p, mut host) = player();
    let buses = |commands: Vec<Command>| -> Vec<Bus> {
        commands
            .into_iter()
            .filter_map(|c| match c {
                Command::Bus(b) => Some(b),
                _ => None,
            })
            .collect()
    };
    let at = |paused: bool| Frame {
        paused,
        ..frame(0.0, &[])
    };
    p.frame(&mut host, &at(false));
    assert!(buses(p.take()).is_empty(), "a fresh instance runs");
    p.frame(&mut host, &at(true));
    let b = buses(p.take());
    assert_eq!(
        b,
        [Bus {
            bus: BUS_WORLD,
            gain: 1.0,
            fade: PAUSE_FADE,
            paused: 1
        }]
    );
    p.frame(&mut host, &at(true));
    assert!(buses(p.take()).is_empty());
    p.frame(&mut host, &at(false));
    assert_eq!(buses(p.take())[0].paused, 0);
    // A new instance's first frame in a pause pauses.
    let (mut p, mut host) = player();
    p.frame(&mut host, &at(true));
    assert_eq!(buses(p.take())[0].paused, 1);
}

#[test]
fn each_frame_sends_its_listener_before_its_sounds() {
    let (mut p, mut host) = player();
    p.frame(&mut host, &frame(0.0, &[want("explosion", [3.0, 0.0, -4.0], 0.0, 0)]));
    let out = p.take();
    assert!(matches!(out[0], Command::Listener(l) if l == listener()));
    assert!(matches!(out[1], Command::Play(_)));
}

#[test]
fn a_delayed_sound_waits_for_its_delay_and_a_switch_drops_it() {
    let mut t = table();
    t.effects.get_mut("explosion").unwrap().delay = 0.3;
    let (mut p, mut host) = (Player::new(t.clone(), cat()), Fake::default());
    let boom = [want("explosion", [0.0, 0.0, -10.0], 0.1, 0)];
    p.frame(&mut host, &frame(0.0, &boom));
    assert!(plays(&p.take()).is_empty(), "0.2 s to wait");
    p.frame(&mut host, &frame(0.1, &[]));
    assert!(plays(&p.take()).is_empty());
    // A pause holds it: its frames step 0.
    for _ in 0..3 {
        p.frame(
            &mut host,
            &Frame {
                paused: true,
                ..frame(0.0, &[])
            },
        );
        assert!(plays(&p.take()).is_empty());
    }
    p.frame(&mut host, &frame(0.15, &[]));
    let started = plays(&p.take());
    assert_eq!(started.len(), 1);
    assert!((started[0].offset - 0.05).abs() < 1e-5, "{}", started[0].offset);
    // A record already past its delay starts that far in.
    p.frame(&mut host, &frame(0.75, &[want("explosion", [0.0, 0.0, -10.0], 0.5, 0)]));
    assert!((plays(&p.take())[0].offset - 0.2).abs() < 1e-5);
    // A switch drops what waits.
    let (mut p, mut host) = (Player::new(t, cat()), Fake::default());
    p.frame(&mut host, &frame(0.0, &boom));
    p.frame(
        &mut host,
        &Frame {
            switched: true,
            ..frame(0.1, &[])
        },
    );
    p.frame(&mut host, &frame(0.9, &[]));
    assert!(plays(&p.take()).is_empty());
}

#[test]
fn under_the_water_a_sound_is_muffled_and_a_seed_picks_the_variant() {
    let t = table();
    let (mut p, mut host) = player();
    let mut under = want("muzzle_flash", [0.0, -3.0, -5.0], 0.0, 0);
    under.surface = surface::UNDERWATER;
    let land = want("muzzle_flash", [200.0, 0.0, -5.0], 0.0, 1);
    p.frame(&mut host, &frame(0.0, &[under, land]));
    let mut started = plays(&p.take());
    started.sort_by(|a, b| a.pos[0].total_cmp(&b.pos[0]));
    let shot = &t.effects["muzzle_flash"];
    assert_eq!(started[0].gain, gain(shot.level) * gain(t.underwater.level));
    assert_eq!(started[0].cutoff, t.underwater.cutoff);
    assert_eq!(started[1].gain, gain(shot.level));
    assert_eq!(started[1].cutoff, 0.0, "no low-pass on land");
    // Seeds 0 and 1 pick the two shots.
    assert_eq!(host.path(started[0].sound), "audio/shot.wav");
    assert_eq!(host.path(started[1].sound), "audio/shot_b.wav");
    // Wreck smoke does not play under the water.
    let mut smoke = want("wreck_smoke", [0.0, -3.0, -5.0], 0.0, 0);
    smoke.surface = surface::UNDERWATER;
    p.frame(&mut host, &frame(0.0, &[smoke]));
    assert!(plays(&p.take()).is_empty());
    assert_eq!(p.counts("wreck_smoke").unwrap().surface, 1);
    // A water record's place is over the water.
    let r = FxRecord {
        pos: [1.0, 0.5, 2.0],
        flags: FX_WATER,
        effect: cat().effect("water_hit").unwrap(),
        ..FxRecord::default()
    };
    let mut fx = Fx::with(cat());
    fx.from_records(&[r], 1, 0.0, 0, 0.0, Some(-1.0));
    let w = Want::of(&fx.heard[0], Some(-1.0), 5.0);
    assert_eq!((w.pos, w.surface), ([1.0, -0.5, 2.0], surface::WATER));
}

#[test]
fn the_huds_sounds_play_flat_on_the_ui_bus() {
    let (mut p, mut host) = player();
    for name in HUD {
        p.hud(&mut host, name);
    }
    p.hud(&mut host, "no such sound");
    let started = plays(&p.take());
    assert_eq!(started.len(), 3);
    for (s, name) in started.iter().zip(HUD) {
        assert_eq!((s.bus, s.flags & FLAT), (BUS_UI, FLAT));
        assert_eq!(host.path(s.sound), format!("audio/{name}.wav"));
    }
    // Without sound (the imports' stub) a sound is MISSING.
    assert_eq!(Engine.sound("audio/click.wav"), MISSING);
}

#[test]
fn a_scene_frame_gives_its_step_pause_listener_and_heights() {
    // The scene's glue (`Frame::of`, `wants`) over a frame's data.
    let mut f = FrameData {
        dt: 0.25,
        eye: [0.0, 100.0, 50.0, 0.8],
        focus: [10.0, 5.0, -50.0, 150.0],
        ..FrameData::default()
    };
    let s = Frame::of(&f, 1.0, 0.25, false, &[], None, &[]);
    assert_eq!((s.dt, s.paused, s.switched), (0.25, false, false));
    assert_eq!(s.listener, listener_at(f.eye, f.focus, 0.25));
    // In the debug pause the frame steps 0: no refill, no delay runs down.
    f.flags |= debug::PAUSED;
    let s = Frame::of(&f, 1.0, 0.5, true, &[], None, &[]);
    assert_eq!((s.dt, s.paused, s.switched), (0.0, true, true));
    assert_eq!(s.listener, listener_at(f.eye, f.focus, 0.5));
    // Heights: on land over the ground taken at the focus (5), on the
    // water over the water (−1).
    let c = cat();
    let rec = |flags: u32| FxRecord {
        start: 100,
        pos: [10.0, 2.0, 20.0],
        scale: 1.0,
        flags,
        effect: c.effect("explosion").unwrap(),
        ..FxRecord::default()
    };
    let mut fx = Fx::with(c);
    fx.from_records(&[rec(0), rec(FX_WATER)], 101, 0.0, 0, 1.0, Some(-1.0));
    let w = wants(fx.heard.drain(..), Some(-1.0), &f);
    assert_eq!(
        w.iter().map(|w| w.pos).collect::<Vec<_>>(),
        [[10.0, 7.0, 20.0], [10.0, 1.0, 20.0]]
    );
    assert_eq!((w[0].surface, w[1].surface), (surface::GROUND, surface::WATER));

    // Through the player: the paused frame pauses the world bus, sends its
    // listener first and refills no budget.
    let (mut p, mut host) = everywhere();
    let budget = table().effects["impact"].budget as usize;
    let spread: Vec<Want> = (0..2 * budget)
        .map(|k| want("impact", [40.0 * (k as f32 + 1.0), 0.0, 0.0], 0.0, k as u32))
        .collect();
    f.flags &= !debug::PAUSED;
    p.frame(&mut host, &Frame::of(&f, 1.0, 0.5, false, &spread, None, &[]));
    assert_eq!(plays(&p.take()).len(), budget);
    f.flags |= debug::PAUSED;
    f.dt = 1.0;
    p.frame(&mut host, &Frame::of(&f, 1.0, 0.5, false, &spread, None, &[]));
    let out = p.take();
    assert!(matches!(out[0], Command::Bus(b) if b.paused == 1));
    assert!(matches!(out[1], Command::Listener(l) if l == listener_at(f.eye, f.focus, 0.5)));
    assert!(plays(&out).is_empty(), "a pause refills nothing");
}

#[test]
fn the_threshold_culls_between_two_distances() {
    // A threshold set between the distance gains at 200 m and 400 m: the
    // nearer plays, the farther is quiet and spends no budget.
    let mut t = table();
    let impact = t.effects["impact"].clone();
    let (near, far) = (200.0f32, 400.0f32);
    assert!(impact.near < near && far < impact.far, "both on the way down");
    let loud = |d: f32| gain(impact.level) * distance_gain(d, impact.near, impact.far);
    let edge = 0.5 * (loud(near) + loud(far));
    t.limits.threshold = 20.0 * edge.log10();
    t.effects.get_mut("impact").unwrap().budget = 2.0;
    assert!(loud(far) < 0.9 * edge && loud(near) > 1.1 * edge);
    let (mut p, mut host) = (Player::new(t, cat()), Fake::default());
    let wants = [
        want("impact", [0.0, 0.0, -near], 0.0, 0),
        want("impact", [0.0, 0.0, -far], 0.0, 1),
    ];
    p.frame(&mut host, &frame(0.0, &wants));
    let started = plays(&p.take());
    assert_eq!(started.len(), 1);
    assert_eq!(started[0].pos, [0.0, 0.0, -near]);
    let c = p.counts("impact").unwrap();
    assert_eq!((c.seen, c.quiet, c.started, c.over), (2, 1, 1, 0));
    // The quiet one took no token: of a budget of 2, one is left.
    let both = [
        want("impact", [40.0, 0.0, 0.0], 0.0, 2),
        want("impact", [80.0, 0.0, 0.0], 0.0, 3),
    ];
    p.frame(&mut host, &frame(0.0, &both));
    assert_eq!(plays(&p.take()).len(), 1);
}

/// Each impact started a second, by `wants`' order (its seed), with
/// `wants` new at every tick of 10 s (after 2 s of it, so past the full
/// bucket), in frames of `frames` a tick.
fn rates(wants: &[Want], frames: u32) -> Vec<f32> {
    let (mut p, mut host) = player();
    let dt = 1.0 / (30 * frames) as f32;
    let mut n = vec![0; wants.len()];
    for k in 0..360 * frames {
        let new = if k % frames == 0 { wants } else { &[] };
        p.frame(&mut host, &frame(dt, new));
        for s in plays(&p.take()) {
            if k >= 60 * frames {
                n[wants.iter().position(|w| w.pos == s.pos).unwrap()] += 1;
            }
        }
    }
    n.into_iter().map(|n| n as f32 / 10.0).collect()
}

#[test]
fn a_busy_far_fight_never_takes_a_near_ones_starts() {
    let t = table();
    let budget = t.effects["impact"].budget;
    // One impact near and ten 900 m off and more, new every tick: the near
    // one alone is a whole budget. And again with the frames faster than the
    // ticks, where a frame's refill is a quarter of a start.
    let line = |x: f32, n: usize| -> Vec<Want> {
        (0..n)
            .map(|k| want("impact", [x + 5.0 * k as f32, 0.0, 40.0 * k as f32], 0.0, k as u32))
            .collect()
    };
    let mut both = line(900.0, 10);
    for frames in [1, 4] {
        let all: f32 = rates(&both, frames).iter().sum();
        assert!((all - budget).abs() < 1.0, "a far fight alone has it all: {all}");
    }
    both.insert(0, want("impact", [10.0, 0.0, 0.0], 0.0, 99));
    for frames in [1, 4] {
        let n = rates(&both, frames);
        assert!(n[0] > 0.95 * budget, "{} near a second of {budget}", n[0]);
        let all: f32 = n.iter().sum();
        assert!(all < budget + 1.0, "{all} of {budget}");
    }
    // Explosions come slower than the ticks, so most ticks' buckets have
    // no whole start to spare: one near, now and then, still plays.
    let boom = |x: f32, k: u32| want("explosion", [x, 0.0, 40.0 * k as f32], 0.0, k);
    let far: Vec<Want> = (0..10).map(|k| boom(2500.0, k)).collect();
    let (mut p, mut host) = player();
    let mut near = 0;
    for k in 0..300 {
        let mut now = far.clone();
        if k % 15 == 7 {
            now.push(boom(20.0, 0));
        }
        p.frame(&mut host, &frame(1.0 / 30.0, &now));
        near += plays(&p.take()).iter().filter(|s| s.pos[0] == 20.0).count();
    }
    assert_eq!(near, 20, "every near explosion");
}

#[test]
fn the_louder_start_goes_first_whatever_makes_it_louder() {
    // Two single impacts a tick nearer, a whole budget and more, against
    // 16 in one cell farther off: a cluster raised to twice as loud as
    // either. The cluster starts every tick.
    let t = table();
    let e = &t.effects["impact"];
    let g = |d: f32| distance_gain(d, e.near, e.far);
    assert!(4.0 * g(250.0) > 2.0 * g(170.0) && g(250.0) < g(170.0));
    let mut wants: Vec<Want> = (0..2)
        .map(|k| want("impact", [170.0, 0.0, 40.0 * k as f32], 0.0, k))
        .collect();
    wants.extend((0..16).map(|k| want("impact", [-250.0, 0.0, 1.0], 0.0, k)));
    let n = rates(&wants, 1);
    assert!(n[2] > 0.95 * e.budget, "the cluster {} a second, {n:?}", n[2]);
}

#[test]
fn a_jump_of_the_camera_does_not_silence_a_busy_battle() {
    // 8 shots, 8 impacts and an explosion a tick, the camera over them
    // for 3 s, then 700 m off at once, and back: each effect's sounds go
    // on, with no longer a gap than four starts of its budget (a tenth of
    // a second for the shots).
    let t = table();
    let mut wants = Vec::new();
    for k in 0..8 {
        wants.push(want("muzzle_flash", [40.0 * k as f32, 0.0, 0.0], 0.0, k));
        wants.push(want("impact", [40.0 * k as f32, 0.0, 40.0], 0.0, k));
    }
    wants.push(want("explosion", [0.0, 0.0, 80.0], 0.0, 0));
    let (mut p, mut host) = player();
    let tick = 1.0 / 30.0;
    let mut gap: BTreeMap<&str, (f32, f32)> = BTreeMap::new();
    let mut was: BTreeMap<&str, u64> = BTreeMap::new();
    for k in 0..270 {
        let h = if (90..180).contains(&k) { 700.0 } else { 30.0 };
        let f = Frame {
            listener: Listener {
                pos: [0.0, h, 0.0],
                ..listener()
            },
            ..frame(tick, &wants)
        };
        p.frame(&mut host, &f);
        for name in ["muzzle_flash", "impact", "explosion"] {
            let n = p.counts(name).unwrap().started;
            let (now, most) = gap.entry(name).or_default();
            *now = if was.insert(name, n) == Some(n) {
                *now + tick
            } else {
                0.0
            };
            *most = most.max(*now);
        }
    }
    for (name, (_, most)) in gap {
        let fill = 4.0 / t.effects[name].budget + 1.5 * tick;
        assert!(most <= fill, "{name}: silent for {most} s of {fill}");
    }
}

#[test]
fn a_small_budget_keeps_a_start_for_a_near_one_too() {
    // A budget of 1 or 2 a second, a far fight wanting far more, and a
    // near impact every 2 s: each near one plays.
    for budget in [1.0f32, 2.0] {
        let mut t = table();
        t.effects.get_mut("impact").unwrap().budget = budget;
        let (mut p, mut host) = (Player::new(t, cat()), Fake::default());
        let far: Vec<Want> = (0..5)
            .map(|k| want("impact", [800.0, 0.0, 40.0 * k as f32], 0.0, k))
            .collect();
        let (mut near, mut all) = (0, 0);
        for k in 0..600 {
            let mut now = far.clone();
            if k % 60 == 50 {
                now.push(want("impact", [10.0, 0.0, 0.0], 0.0, 9));
            }
            p.frame(&mut host, &frame(1.0 / 30.0, &now));
            let started = plays(&p.take());
            near += started.iter().filter(|s| s.pos[0] == 10.0).count();
            all += started.len();
        }
        assert_eq!(near, 10, "a budget of {budget}");
        let whole = 20.0 * budget;
        assert!((0.7 * whole..=whole + 2.0).contains(&(all as f32)), "{all} in 20 s");
    }
}

// The beams.

#[test]
fn a_beam_is_heard_at_its_nearest_point_until_it_goes_off() {
    let b = table().beams.expect("the table has beams");
    let (mut p, mut host) = player();
    fn at(beams: &[Beam]) -> Frame<'_> {
        Frame {
            beams,
            ..frame(1.0 / 60.0, &[])
        }
    }
    // It passes the listener (at 0, 0, 0) ten metres off.
    p.frame(&mut host, &at(&[(7, [-50.0, 0.0, 10.0], [50.0, 0.0, 10.0])]));
    let out = p.take();
    let play = plays(&out)[0];
    assert_eq!(host.path(play.sound), b.files[0]);
    assert_eq!((play.pos, play.flags), ([0.0, 0.0, 10.0], LOOP));
    // It sweeps: the voice goes with it, the same one.
    p.frame(&mut host, &at(&[(7, [-50.0, 0.0, 20.0], [50.0, 0.0, 20.0])]));
    let out = p.take();
    assert!(plays(&out).is_empty());
    assert!(
        out.iter()
            .any(|c| matches!(c, Command::Move(m) if m.voice == play.voice && m.pos == [0.0, 0.0, 20.0]))
    );
    // Off: it ends once.
    for k in 0..2 {
        p.frame(&mut host, &at(&[]));
        let stops = p
            .take()
            .iter()
            .filter(|c| matches!(c, Command::Stop(s) if s.voice == play.voice))
            .count();
        assert_eq!(stops, 1 - k);
    }
    // Of many the nearest, as many as there are voices.
    let many: Vec<Beam> = (0..40)
        .map(|k| (100 + k, [0.0, 0.0, 70.0 + k as f32], [9.0, 0.0, 70.0 + k as f32]))
        .collect();
    p.frame(&mut host, &at(&many));
    let z: Vec<f32> = plays(&p.take()).iter().map(|p| p.pos[2]).collect();
    assert_eq!(z, (0..b.voices).map(|k| 70.0 + k as f32).collect::<Vec<_>>());
}

// The movement hum.

/// The table's movement hum.
fn movement() -> Movement {
    table().movement.expect("the table has a movement hum")
}

/// A unit moving at `speed` m/s at `pos`.
fn mover(entity: u64, pos: [f32; 3], speed: f32) -> Mover {
    Mover {
        entity,
        pos,
        speed,
        under: false,
    }
}

/// A frame of a new tick of the feed with `movers`.
fn tick<'a>(dt: f32, movers: &'a [Mover]) -> Frame<'a> {
    Frame {
        movers: Some(movers),
        beams: &[],
        ..frame(dt, &[])
    }
}

fn stops(commands: &[Command]) -> Vec<Stop> {
    commands
        .iter()
        .filter_map(|c| match c {
            Command::Stop(s) => Some(*s),
            _ => None,
        })
        .collect()
}

fn moves(commands: &[Command]) -> Vec<Move> {
    commands
        .iter()
        .filter_map(|c| match c {
            Command::Move(m) => Some(*m),
            _ => None,
        })
        .collect()
}

/// The engine's report: the handles `stopped` ended.
fn end(p: &mut Player, stopped: &[Stop]) {
    p.ended(stopped.iter().map(|s| s.voice));
}

#[test]
fn a_moving_unit_hums_a_loop_faded_in_and_moved_with_it() {
    let m = movement();
    let (mut p, mut host) = player();
    let a = mover(7, [3.0, 1.0, -4.0], 5.0);
    p.frame(&mut host, &tick(1.0 / 30.0, &[a]));
    let out = p.take();
    let started = plays(&out);
    assert_eq!(started.len(), 1);
    let play = started[0];
    assert_eq!(host.path(play.sound), "audio/hum.wav");
    assert_eq!((play.bus, play.flags), (BUS_WORLD, LOOP));
    assert_eq!(
        (play.pos, play.near, play.far, play.priority),
        (a.pos, m.near, m.far, m.priority)
    );
    assert_eq!(
        (play.gain, play.cutoff),
        (LOOP_START * gain(m.level), 0.0),
        "faded in, not muffled"
    );
    assert!(
        (0.0..1.0).contains(&play.offset),
        "within the 1 s loop: {}",
        play.offset
    );
    // The fade-in comes right after its play.
    let k = out.iter().position(|c| matches!(c, Command::Play(_))).unwrap();
    assert_eq!(
        out[k + 1],
        Command::Gain(Gain {
            voice: play.voice,
            gain: gain(m.level),
            fade: HUM_FADE_IN,
        })
    );
    assert_eq!(p.humming(), [7]);
    // Another unit starts from another place in the loop.
    let (mut q, mut other) = player();
    q.frame(&mut other, &tick(0.0, &[mover(8, a.pos, 5.0)]));
    assert_ne!(plays(&q.take())[0].offset, play.offset);

    // The next tick moves it; a frame with no new tick sends nothing of
    // the hum; a tick where it stands where it stood sends no move.
    let b = mover(7, [3.2, 1.0, -4.0], 6.0);
    p.frame(&mut host, &tick(1.0 / 30.0, &[b]));
    let out = p.take();
    assert!(plays(&out).is_empty() && stops(&out).is_empty());
    assert_eq!(
        moves(&out),
        [Move {
            voice: play.voice,
            pos: b.pos
        }]
    );
    p.frame(&mut host, &frame(1.0 / 60.0, &[]));
    assert!(moves(&p.take()).is_empty());
    p.frame(&mut host, &tick(1.0 / 60.0, &[b]));
    let out = p.take();
    assert!(moves(&out).is_empty() && plays(&out).is_empty() && stops(&out).is_empty());
    // Under the water a diver's hum is muffled.
    let (mut q, mut other) = player();
    q.frame(&mut other, &tick(0.0, &[Mover { under: true, ..a }]));
    let t = table();
    let out = q.take();
    assert_eq!(plays(&out)[0].cutoff, t.underwater.cutoff);
    assert!(out.contains(&Command::Gain(Gain {
        voice: plays(&out)[0].voice,
        gain: gain(m.level) * gain(t.underwater.level),
        fade: HUM_FADE_IN,
    })));
}

#[test]
fn a_unit_that_stops_ends_its_hum() {
    let m = movement();
    let (mut p, mut host) = player();
    let at = [0.0, 1.0, -5.0];
    p.frame(
        &mut host,
        &tick(0.0, &[mover(1, at, 4.0), mover(2, [5.0, 1.0, -5.0], 4.0)]),
    );
    let voices: Vec<u32> = plays(&p.take()).iter().map(|p| p.voice).collect();
    assert_eq!(voices.len(), 2);
    // Slowing to just over the share it keeps humming at, it hums on; a
    // unit that has not hummed needs the whole speed to start.
    let slow = m.speed * HUM_KEEP_SPEED * 1.01;
    p.frame(
        &mut host,
        &tick(0.0, &[mover(1, at, slow), mover(2, [5.0, 1.0, -5.0], 4.0)]),
    );
    assert!(stops(&p.take()).is_empty());
    let (mut q, mut other) = player();
    q.frame(&mut other, &tick(0.0, &[mover(1, at, slow)]));
    assert!(plays(&q.take()).is_empty());
    // Unit 1 stops (its row no longer moves): its voice ends, faded, once.
    p.frame(&mut host, &tick(0.0, &[mover(2, [5.0, 1.0, -5.0], 4.0)]));
    let out = p.take();
    assert_eq!(
        stops(&out),
        [Stop {
            voice: voices[0],
            fade: HUM_FADE,
        }]
    );
    assert!(plays(&out).is_empty());
    assert_eq!(p.humming(), [2]);
    // Too slow to count is a stop too.
    p.frame(
        &mut host,
        &tick(0.0, &[mover(2, [5.0, 1.0, -5.0], m.speed * HUM_KEEP_SPEED * 0.9)]),
    );
    let out = p.take();
    assert_eq!(stops(&out).iter().map(|s| s.voice).collect::<Vec<_>>(), [voices[1]]);
    assert!(p.humming().is_empty());
    // Nothing more once they ended; a switch does not stop them again.
    p.ended(voices.iter().copied());
    assert_eq!(p.playing(), 0);
    p.frame(&mut host, &tick(0.0, &[]));
    p.frame(
        &mut host,
        &Frame {
            switched: true,
            ..tick(0.0, &[])
        },
    );
    assert!(stops(&p.take()).is_empty());
}

#[test]
fn a_unit_that_leaves_the_feed_ends_its_hum() {
    let (mut p, mut host) = player();
    p.frame(&mut host, &tick(0.0, &[mover(3, [0.0, 1.0, -5.0], 4.0)]));
    let voice = plays(&p.take())[0].voice;
    // Its row is gone from the feed (dead, out of sight): its voice ends,
    // even before the engine reports it ended.
    p.frame(&mut host, &tick(0.0, &[]));
    let out = p.take();
    assert_eq!(stops(&out), [Stop { voice, fade: HUM_FADE }]);
    p.frame(&mut host, &tick(0.0, &[]));
    assert!(stops(&p.take()).is_empty(), "stopped once");
    // Back in the feed and moving, it hums again under a new handle.
    p.frame(&mut host, &tick(0.0, &[mover(3, [0.0, 1.0, -5.0], 4.0)]));
    let again = plays(&p.take());
    assert_eq!(again.len(), 1);
    assert_ne!(again[0].voice, voice);
}

#[test]
fn only_the_loudest_units_hum_and_one_on_the_edge_does_not_flap() {
    let m = movement();
    let n = m.voices as u64;
    let (mut p, mut host) = player();
    // 2n movers at 60, 70, 80, … m (past `near`, so each is quieter than
    // the last), and one past `far`.
    let row = |k: u64, d: f32| mover(k, [0.0, 0.0, -d], 4.0);
    assert!(m.near < 60.0 && 60.0 + 20.0 * n as f32 <= m.far);
    let mut all: Vec<Mover> = (0..2 * n).map(|k| row(k, 60.0 + 10.0 * k as f32)).collect();
    all.push(row(1000, m.far));
    p.frame(&mut host, &tick(0.0, &all));
    assert_eq!(p.humming(), (0..n).collect::<Vec<_>>(), "the nearest {n}");
    assert_eq!(plays(&p.take()).len(), n as usize);
    // A unit just nearer than the last humming one does not take its
    // place (the humming count more), so no hum stops and starts.
    let last = 60.0 + 10.0 * (n - 1) as f32;
    all[n as usize] = row(n, last - 1.0);
    p.frame(&mut host, &tick(0.0, &all));
    let out = p.take();
    assert!(plays(&out).is_empty() && stops(&out).is_empty());
    // One much nearer does: the quietest humming one ends.
    all[n as usize] = row(n, 1.0);
    p.frame(&mut host, &tick(0.0, &all));
    let out = p.take();
    assert_eq!(plays(&out).len(), 1);
    assert_eq!(stops(&out).len(), 1);
    let mut hum: Vec<u64> = (0..n - 1).collect();
    hum.push(n);
    assert_eq!(p.humming(), hum);
    // A lone unit hums up to where it would fade under the threshold, just
    // short of `far`.
    let (mut p, mut host) = player();
    p.frame(&mut host, &tick(0.0, &[row(1, m.far)]));
    assert!(p.humming().is_empty());
    p.frame(&mut host, &tick(0.0, &[row(1, 0.9 * m.far)]));
    assert_eq!(p.humming(), [1]);
    let mut quiet = table();
    let edge = 0.5 * m.far;
    quiet.limits.threshold = m.level + 20.0 * distance_gain(edge, m.near, m.far).log10();
    let (mut p, mut host) = (Player::new(quiet, cat()), Fake::default());
    p.frame(&mut host, &tick(0.0, &[row(1, edge * 0.9), row(2, edge * 1.1)]));
    assert_eq!(p.humming(), [1]);
}

#[test]
fn the_hums_end_when_the_feed_stops_ticking_but_not_in_a_pause() {
    let (mut p, mut host) = player();
    p.frame(&mut host, &tick(0.0, &[mover(9, [0.0, 1.0, -5.0], 4.0)]));
    let voice = plays(&p.take())[0].voice;
    // Paused: frames step 0, so the hum waits as long as the pause.
    for _ in 0..100 {
        p.frame(
            &mut host,
            &Frame {
                paused: true,
                ..frame(0.0, &[])
            },
        );
    }
    assert!(stops(&p.take()).is_empty());
    // Running with no new tick: the hum holds just under HUM_STALE, then
    // ends.
    let dt = 0.1;
    let mut t = 0.0;
    loop {
        p.frame(&mut host, &frame(dt, &[]));
        t += dt;
        let ended = stops(&p.take());
        if !ended.is_empty() {
            assert_eq!(ended, [Stop { voice, fade: HUM_FADE }]);
            break;
        }
        assert!(t < HUM_STALE + dt, "never ended");
    }
    assert!(t >= HUM_STALE - 1e-3, "ended after {t} s");
    assert!(p.humming().is_empty());
    // A new tick starts it again.
    p.frame(&mut host, &tick(dt, &[mover(9, [0.0, 1.0, -5.0], 4.0)]));
    assert_eq!(plays(&p.take()).len(), 1);
}

#[test]
fn a_row_that_stops_then_leaves_the_feed_ends_its_hum_through_the_scene_glue() {
    // The scene's path: the feed's rows → `movers` → `Frame::of` →
    // `Player::frame`, one new tick at a time.
    use crate::feed::Row;
    let row = |pos: [f32; 2], prev: [f32; 2]| Row {
        dead: false,
        radar: None,
        entity: 11,
        pos,
        prev,
        ally: 0,
        radius: Some(4.0),
        look: Some(0),
        rot: None,
        layers: None,
        depth: None,
        upright: None,
        ground: Some(0.0),
        volume: None,
        air: None,
        ghost: false,
    };
    let f = FrameData {
        dt: 1.0 / 30.0,
        eye: [0.0, 20.0, 20.0, 1.0],
        focus: [0.0, 0.0, 0.0, 1.0],
        ..FrameData::default()
    };
    let (mut p, mut host) = player();
    let mut run = |rows: &[Row<'_>]| {
        let m = movers(rows, 0, 30, None, f.focus[1]);
        p.frame(&mut host, &Frame::of(&f, 1.0, 0.5, false, &[], Some(&m), &[]));
        p.take()
    };
    let first = run(&[row([1.0, 0.0], [0.8, 0.0])]);
    let started = plays(&first);
    assert_eq!(started.len(), 1);
    assert_eq!(started[0].pos, [1.0, HUM_HEIGHT, 0.0]);
    let moved = run(&[row([1.2, 0.0], [1.0, 0.0])]);
    assert_eq!(moves(&moved).len(), 1);
    assert!(plays(&moved).is_empty());
    // It stops: its position is its last tick's.
    let stopped = run(&[row([1.2, 0.0], [1.2, 0.0])]);
    assert_eq!(
        stops(&stopped),
        [Stop {
            voice: started[0].voice,
            fade: HUM_FADE,
        }]
    );
    // It moves on, hums again, then leaves the feed.
    let again = plays(&run(&[row([1.4, 0.0], [1.2, 0.0])]));
    assert_eq!(again.len(), 1);
    let gone = run(&[]);
    assert_eq!(
        stops(&gone),
        [Stop {
            voice: again[0].voice,
            fade: HUM_FADE,
        }]
    );
    assert!(plays(&gone).is_empty());
    let after = run(&[]);
    assert!(stops(&after).is_empty() && plays(&after).is_empty());
}

#[test]
fn a_hum_the_engine_ended_waits_before_it_is_tried_again() {
    let (mut p, mut host) = player();
    let u = [mover(4, [0.0, 1.0, -5.0], 4.0)];
    p.frame(&mut host, &tick(0.0, &u));
    let voice = plays(&p.take())[0].voice;
    // Stolen: the engine reports it ended though it was not stopped.
    p.ended([voice]);
    let mut waited = 0.0;
    let dt = 1.0 / 30.0;
    let replayed = loop {
        p.frame(&mut host, &tick(dt, &u));
        waited += dt;
        let out = p.take();
        assert!(stops(&out).is_empty() && moves(&out).is_empty());
        if !plays(&out).is_empty() {
            break waited;
        }
        assert!(waited < 2.0 * HUM_RETRY, "never tried again");
    };
    assert!(
        (HUM_RETRY..HUM_RETRY + 2.0 * dt).contains(&replayed),
        "tried again after {replayed} s"
    );
    // A loop not yet decoded (length 0) plays nothing and is asked for
    // again each tick, with no wait.
    let (mut p, mut host) = player();
    host.lengths.push(("audio/hum.wav", 0.0));
    p.frame(&mut host, &tick(dt, &u));
    assert!(plays(&p.take()).is_empty());
    host.lengths.clear();
    p.frame(&mut host, &tick(dt, &u));
    assert_eq!(plays(&p.take()).len(), 1);
}

#[test]
fn a_switch_stops_each_hum_once_and_starts_the_new_observers() {
    let (mut p, mut host) = player();
    let u = [mover(5, [0.0, 1.0, -5.0], 4.0)];
    p.frame(&mut host, &tick(0.0, &u));
    let voice = plays(&p.take())[0].voice;
    let switch = |movers| Frame {
        switched: true,
        ..tick(0.0, movers)
    };
    // The new observer sees it moving too: the old voice stops with the
    // world's, then a new one starts.
    p.frame(&mut host, &switch(&u));
    let out = p.take();
    assert_eq!(
        stops(&out),
        [Stop {
            voice,
            fade: SWITCH_FADE
        }]
    );
    let again = plays(&out);
    assert_eq!(again.len(), 1);
    assert_ne!(again[0].voice, voice);
    let stop = out.iter().position(|c| matches!(c, Command::Stop(_))).unwrap();
    let play = out.iter().position(|c| matches!(c, Command::Play(_))).unwrap();
    assert!(stop < play);
    // The next switch stops the new voice only.
    p.frame(&mut host, &switch(&[]));
    assert_eq!(
        stops(&p.take()),
        [Stop {
            voice: again[0].voice,
            fade: SWITCH_FADE,
        }]
    );
    assert!(p.humming().is_empty());
}

#[test]
fn movers_are_the_own_and_seen_rows_that_move() {
    use crate::feed::Row;
    let row = |entity: u64, pos: [f32; 2], prev: [f32; 2], ally: u32| Row {
        dead: false,
        radar: None,
        entity,
        pos,
        prev,
        ally,
        radius: Some(4.0),
        look: Some(0),
        rot: None,
        layers: None,
        depth: None,
        upright: None,
        ground: Some(12.0),
        volume: None,
        air: None,
        ghost: false,
    };
    let rows = [
        // Its own, moving 0.3 m a tick.
        row(1, [10.3, 5.0], [10.0, 5.0], 0),
        // Seen, moving, with no ground: the focus's height.
        Row {
            ground: None,
            ..row(2, [0.0, 2.0], [0.0, 1.9], 1)
        },
        // A blip (no look) and a ghost, moving: not heard.
        Row {
            look: None,
            ..row(3, [5.0, 0.0], [4.0, 0.0], 1)
        },
        Row {
            ghost: true,
            ..row(4, [5.0, 0.0], [4.0, 0.0], 1)
        },
        // Its own, standing.
        row(5, [7.0, 7.0], [7.0, 7.0], 0),
        // A diver.
        Row {
            depth: Some(3.0),
            ..row(6, [0.0, 0.0], [0.0, 0.5], 0)
        },
    ];
    let m = movers(&rows, 0, 30, Some(-1.0), 40.0);
    let ids: Vec<u64> = m.iter().map(|m| m.entity).collect();
    assert_eq!(ids, [1, 2, 6]);
    assert_eq!(m[0].pos, [10.3, 12.0 + HUM_HEIGHT, 5.0]);
    assert!((m[0].speed - 9.0).abs() < 1e-3, "{}", m[0].speed);
    assert!(!m[0].under);
    assert_eq!(m[1].pos, [0.0, 40.0 + HUM_HEIGHT, 2.0]);
    assert!((m[1].speed - 3.0).abs() < 1e-3, "{}", m[1].speed);
    assert_eq!((m[2].pos, m[2].under), ([0.0, -4.0, 0.0], true));
    // A dry map has no divers; the spectator owns every row, so it hears
    // every moving one (the sim streams it no ghost: every row is its own).
    assert!(!movers(&rows, 0, 30, None, 40.0)[2].under);
    let all: Vec<u64> = movers(&rows, crate::feed::SPECTATOR, 30, None, 40.0)
        .iter()
        .map(|m| m.entity)
        .collect();
    assert_eq!(all, [1, 2, 3, 4, 6]);
}

#[test]
fn the_hum_loops_with_no_step_at_its_seam() {
    let bytes = include_bytes!("../../../games/skirmish/content/audio/hum.wav");
    // A 44-byte header, 48 kHz mono 16-bit.
    assert_eq!(u16::from_le_bytes([bytes[22], bytes[23]]), 1, "mono");
    assert_eq!(u32::from_le_bytes(bytes[24..28].try_into().unwrap()), 48_000);
    assert_eq!(u16::from_le_bytes([bytes[34], bytes[35]]), 16);
    let x: Vec<f32> = bytes[44..]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| i16::from_le_bytes(b) as f32)
        .collect();
    let step = x.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0, f32::max);
    let seam = (x[0] - x[x.len() - 1]).abs();
    assert!(seam <= 0.25 * step, "seam {seam} against the largest step {step}");
    assert!(x.iter().any(|v| v.abs() > 8000.0), "not silent");
}

#[test]
fn a_late_start_counts_real_seconds_and_spares_a_feeds_delay() {
    let (mut p, mut host) = player();
    host.lengths = vec![("audio/shot.wav", 0.25), ("audio/shot_b.wav", 0.25)];
    let at = |age: f32| [want("muzzle_flash", [0.0, 0.0, -5.0], age, 0)];
    // Less than the grace late: from the start.
    p.frame(&mut host, &frame(0.0, &at(0.08)));
    assert_eq!(plays(&p.take())[0].offset, 0.0);
    // At 4x, 0.6 sim seconds are 0.15 real: that far in.
    let fast = |w| Frame {
        speed: 4.0,
        ..frame(0.0, w)
    };
    let w = at(0.6);
    p.frame(&mut host, &fast(&w));
    assert!((plays(&p.take())[0].offset - 0.15).abs() < 1e-6);
    // And 0.3 sim seconds at 4x are within the grace.
    let w = at(0.3);
    p.frame(&mut host, &fast(&w));
    assert_eq!(plays(&p.take())[0].offset, 0.0);
    // 1.2 sim seconds at 1x are past the sound; at 8x, 0.15 s in.
    p.frame(&mut host, &frame(0.0, &at(1.2)));
    assert!(plays(&p.take()).is_empty());
    let w = at(1.2);
    let faster = Frame {
        speed: 8.0,
        ..frame(0.0, &w)
    };
    p.frame(&mut host, &faster);
    assert!((plays(&p.take())[0].offset - 0.15).abs() < 1e-6);
}

#[test]
fn the_sim_rate_follows_the_feed_over_the_frames() {
    let mut r = SimRate::default();
    assert_eq!(r.step(None, 0.016), 1.0, "1 until a feed");
    // A sim at 4x for four seconds of 60 Hz frames.
    let mut sim = 10.0f64;
    let mut speed = r.step(Some(sim), 1.0 / 60.0);
    for _ in 0..240 {
        sim += 4.0 / 60.0;
        speed = r.step(Some(sim), 1.0 / 60.0);
    }
    assert!((speed - 4.0).abs() < 0.05, "{speed}");
    // A pause (step 0) changes nothing; a held tick runs down to the floor.
    assert_eq!(r.step(Some(sim), 0.0), speed);
    for _ in 0..600 {
        speed = r.step(Some(sim), 1.0 / 60.0);
    }
    assert_eq!(speed, SIM_RATE_MIN);
    // Time going back (a new feed) starts again from there, at 1.
    assert_eq!(r.step(Some(1.0), 1.0 / 60.0), 1.0);
    assert_eq!(r.step(Some(1.0 + 1.0 / 60.0), 1.0 / 60.0), 1.0);
}

#[test]
fn the_report_counts_since_the_last_and_names_the_span() {
    let (mut p, mut host) = player();
    assert_eq!(p.report(1.0, 1.0, 2.0), None, "not yet");
    p.frame(
        &mut host,
        &frame(
            0.0,
            &[
                want("explosion", [0.0, 0.0, -30.0], 0.0, 0),
                want("explosion", [0.0, 0.0, -1.0e6], 0.0, 1),
            ],
        ),
    );
    let line = p.report(1.0, 1.0, 2.0).unwrap();
    assert!(line.contains("heard 30..1000000 m"), "{line}");
    assert!(
        line.contains("explosion 2 seen: 1 started, 0 surface, 0 late, 1 quiet"),
        "{line}"
    );
    // Nothing since: no effect, no span.
    let line = p.report(2.0, 1.0, 2.0).unwrap();
    assert!(
        line.contains("no record past its delay") && !line.contains("explosion"),
        "{line}"
    );
}

// The din of battle.

fn din() -> Din {
    Table::parse(SOUNDS).unwrap().din.unwrap()
}

/// `n` explosions at `pos` (one frame's records).
fn battle(pos: [f32; 3], n: u32) -> Vec<Want> {
    (0..n).map(|k| want("explosion", pos, 0.0, k)).collect()
}

/// The loops started (the din's, with no movers).
fn loops(out: &[Command]) -> Vec<Play> {
    plays(out).into_iter().filter(|p| p.flags & LOOP != 0).collect()
}

fn gains(commands: &[Command]) -> Vec<Gain> {
    commands
        .iter()
        .filter_map(|c| match c {
            Command::Gain(g) => Some(*g),
            _ => None,
        })
        .collect()
}

#[test]
fn a_battles_din_is_as_loud_as_it_is_busy_wherever_the_listener_is() {
    let d = din();
    // At a steady `busy` effects a second the activity is `busy * fade`:
    // half the level's gain.
    assert!((d.gain(d.busy * d.fade) - 0.5 * gain(d.level)).abs() < 1e-6);
    // The same battle near and far: the same voice, the table's `near`
    // and `far` left to the engine.
    for x in [20.0, 14_000.0] {
        let at = [x, 0.0, 0.0];
        let (mut p, mut host) = with_din();
        p.frame(&mut host, &frame(0.0, &battle(at, 40)));
        let out = p.take();
        let started = loops(&out);
        assert_eq!(started.len(), 1);
        let play = started[0];
        assert_eq!(host.path(play.sound), "audio/rumble.wav");
        assert_eq!((play.pos, play.near, play.far), (at, d.near, d.far));
        let whole = d.gain(40.0);
        assert_eq!(play.gain, LOOP_START * whole);
        assert!(gains(&out).contains(&Gain {
            voice: play.voice,
            gain: whole,
            fade: DIN_FADE,
        }));
        assert!(p.report(2.0, 1.0, 2.0).unwrap().contains("the din of 1 of 1 zones"));
    }
    // From `far` on it is not started at all.
    let (mut p, mut host) = with_din();
    p.frame(&mut host, &frame(0.0, &battle([d.far + 1.0, 0.0, 0.0], 40)));
    assert!(loops(&p.take()).is_empty());
}

#[test]
fn the_din_follows_its_zone_and_fades_out_when_it_falls_quiet() {
    let (mut p, mut host) = with_din();
    let at = [5_000.0, 0.0, 0.0];
    p.frame(&mut host, &frame(0.0, &battle(at, 40)));
    let voice = loops(&p.take())[0].voice;
    // Another burst in the zone, 100 m over: the din moves to the
    // weighted centre and grows; no new voice.
    let over = [5_100.0, 0.0, 0.0];
    p.frame(&mut host, &frame(0.0, &battle(over, 40)));
    let out = p.take();
    assert!(loops(&out).is_empty());
    assert!(
        out.iter()
            .any(|c| matches!(c, Command::Move(m) if m.voice == voice && m.pos == [5_050.0, 0.0, 0.0]))
    );
    assert!(gains(&out).contains(&Gain {
        voice,
        gain: din().gain(80.0),
        fade: DIN_GLIDE,
    }));
    // Quiet for long: the gain glides down, then the voice stops with a
    // fade, and the zone is forgotten.
    let mut stopped = false;
    for _ in 0..200 {
        p.frame(&mut host, &frame(0.25, &[]));
        let out = p.take();
        if let Some(s) = stops(&out).first() {
            assert_eq!((s.voice, s.fade), (voice, DIN_FADE));
            stopped = true;
            break;
        }
    }
    assert!(stopped, "a quiet zone falls silent");
    for _ in 0..200 {
        p.frame(&mut host, &frame(0.25, &[]));
    }
    assert!(p.report(2.0, 1.0, 2.0).unwrap().contains("the din of 0 of 0 zones"));
}

#[test]
fn only_the_loudest_zones_are_heard_and_a_switch_forgets_them() {
    let d = din();
    let n = d.voices as usize;
    let (mut p, mut host) = with_din();
    // 2n zones past `near`, each a step farther and a little busier, yet
    // quieter: distance and activity both count.
    let place = |k: usize| d.near * (1.2 + 0.4 * k as f32);
    let busy = |k: usize| 20 + k as u32;
    let loud = |k: usize| d.gain(busy(k) as f32) * distance_gain(place(k), d.near, d.far);
    assert!((1..2 * n).all(|k| loud(k) < loud(k - 1)), "farther is quieter here");
    // Around the listener, each in its own zone.
    let wants: Vec<Want> = (0..2 * n)
        .flat_map(|k| {
            let a = k as f32 * std::f32::consts::TAU / (2 * n) as f32;
            battle([place(k) * a.cos(), 0.0, place(k) * a.sin()], busy(k))
        })
        .collect();
    p.frame(&mut host, &frame(0.0, &wants));
    let started = loops(&p.take());
    let mut got: Vec<f32> = started.iter().map(|s| s.pos[0].hypot(s.pos[2])).collect();
    got.sort_by(f32::total_cmp);
    let best: Vec<f32> = (0..n).map(place).collect();
    assert_eq!(got.len(), n);
    for (g, b) in got.iter().zip(&best) {
        assert!((g - b).abs() < 1e-1, "{got:?} against {best:?}");
    }
    // An observer switch stops them with the rest and forgets the zones.
    p.frame(
        &mut host,
        &Frame {
            switched: true,
            ..frame(0.0, &[])
        },
    );
    let stopped: Vec<u32> = stops(&p.take()).iter().map(|s| s.voice).collect();
    assert!(started.iter().all(|s| stopped.contains(&s.voice)));
    assert!(p.report(2.0, 1.0, 2.0).unwrap().contains("the din of 0 of 0 zones"));
}

#[test]
fn the_din_weighs_records_as_their_sounds_would_play() {
    let t = table();
    let (mut p, mut host) = with_din();
    // Wreck smoke does not play under the water: it adds nothing.
    let mut w = want("wreck_smoke", [1_000.0, 0.0, 0.0], 0.0, 0);
    w.surface = surface::UNDERWATER;
    p.frame(&mut host, &frame(0.0, &vec![w; 40]));
    assert!(p.report(2.0, 1.0, 2.0).unwrap().contains("the din of 0 of 0 zones"));
    // Explosions under the water count at the table's underwater level.
    let mut e = want("explosion", [1_000.0, 0.0, 0.0], 0.0, 0);
    e.surface = surface::UNDERWATER;
    p.frame(&mut host, &frame(0.0, &vec![e; 40]));
    let play = loops(&p.take())[0];
    let activity = 40.0 * gain(t.effects["explosion"].level) * gain(t.underwater.level);
    assert!((play.gain - LOOP_START * din().gain(activity)).abs() < 1e-6);
}

// The model: how every sound carries.

/// What is heard, as the engine would play it: each voice's gain (as it
/// settles), place and reach; a one-shot's power spread over the second.
struct Heard {
    loops: BTreeMap<u32, Play>,
    /// The one-shots' power, fading over a second.
    shots: f32,
}

impl Heard {
    fn hear(&mut self, commands: &[Command], at: Listener, dt: f32) {
        self.shots *= (-dt).exp();
        for c in commands {
            match c {
                Command::Play(p) if p.flags & LOOP != 0 => _ = self.loops.insert(p.voice, *p),
                Command::Play(p) => self.shots += (p.gain * carried(p, at)).powi(2),
                Command::Gain(g) => self.loops.get_mut(&g.voice).unwrap().gain = g.gain,
                Command::Move(m) => self.loops.get_mut(&m.voice).unwrap().pos = m.pos,
                Command::Stop(s) => _ = self.loops.remove(&s.voice),
                _ => {}
            }
        }
    }

    /// The loops' power.
    fn steady(&self, at: Listener) -> f32 {
        self.loops.values().map(|p| (p.gain * carried(p, at)).powi(2)).sum()
    }
}

fn carried(p: &Play, at: Listener) -> f32 {
    distance_gain(distance(at.pos, p.pos), p.near, p.far)
}

fn db(power: f32) -> f32 {
    10.0 * power.max(1e-12).log10()
}

#[test]
fn every_sound_is_whole_to_near_and_fades_without_a_step_to_far() {
    let t = Table::parse(SOUNDS).unwrap();
    let mut all: Vec<(&str, f32, f32, f32)> = t
        .effects
        .iter()
        .map(|(n, e)| (n.as_str(), e.level, e.near, e.far))
        .collect();
    let (m, d) = (t.movement.as_ref().unwrap(), t.din.as_ref().unwrap());
    all.push(("movement", m.level, m.near, m.far));
    all.push(("din", d.level, d.near, d.far));
    for (name, level, near, far) in all {
        let at = |d: f32| gain(level) * distance_gain(d, near, far);
        assert_eq!(
            (at(0.5 * near), at(near), at(far)),
            (gain(level), gain(level), 0.0),
            "{name}"
        );
        // A wheel notch out (8%) at a time: never louder, and a step of
        // over 3 dB only once 30 dB under its level.
        let mut d = near;
        while d < far {
            let (a, b) = (at(d), at(1.08 * d));
            assert!(b < a, "{name} at {d:.0} m");
            assert!(b > 0.7 * a || b < 0.032 * gain(level), "{name} at {d:.0} m: {a} to {b}");
            d *= 1.08;
        }
    }
}

#[test]
fn a_battle_only_ever_fades_as_the_camera_zooms_out() {
    // A skirmish, a fight and a battle with their armies on the move, from
    // 20 m up to past the units' and the shots' reach: every 4% up, for
    // the steady sounds (the hums and the din) and for all of them, no
    // louder and no sudden drop.
    for (name, shots, booms) in [("a skirmish", 1, 60), ("a fight", 8, 10), ("a battle", 60, 1)] {
        let army: Vec<Mover> = (0..400)
            .map(|k| {
                mover(
                    k,
                    [15.0 * (k % 20) as f32 - 142.0, 0.0, 15.0 * (k / 20) as f32 - 142.0],
                    5.0,
                )
            })
            .collect();
        let (mut p, mut host) = with_din();
        let mut heard = Heard {
            loops: BTreeMap::new(),
            shots: 0.0,
        };
        let (mut h, mut last) = (20.0f32, None::<[f32; 2]>);
        let mut seed = 0u32;
        while h < 12_000.0 {
            let at = Listener {
                pos: [0.0, h, 0.0],
                ..listener()
            };
            // 4 s at this height: the records of each tick, spread over a
            // 300 m square.
            let (mut steady, mut all) = (0.0, 0.0);
            for k in 0..120 {
                let mut new = Vec::new();
                let mut place = || {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let (a, b) = ((seed >> 8) & 0xfff, (seed >> 20) & 0xfff);
                    [
                        a as f32 * 300.0 / 4096.0 - 150.0,
                        0.0,
                        b as f32 * 300.0 / 4096.0 - 150.0,
                    ]
                };
                for n in 0..shots {
                    new.push(want(["muzzle_flash", "impact"][n % 2], place(), 0.0, n as u32));
                }
                if k % booms == 0 {
                    new.push(want("explosion", place(), 0.0, 0));
                }
                let f = Frame {
                    listener: at,
                    movers: Some(&army),
                    beams: &[],
                    ..frame(1.0 / 30.0, &new)
                };
                p.frame(&mut host, &f);
                heard.hear(&p.take(), at, f.dt);
                if k >= 60 {
                    steady += heard.steady(at) / 60.0;
                    all += (heard.steady(at) + heard.shots) / 60.0;
                }
            }
            let now = [db(steady), db(all)];
            for (k, what) in ["the steady sounds", "all"].into_iter().enumerate() {
                let Some(last) = last else { break };
                let step = now[k] - last[k];
                // The din's gain is sent in steps of DIN_STEP, and the
                // shots' places are drawn anew, so the sums waver.
                let up = if k == 0 { 1.0 } else { 1.5 };
                assert!(
                    step < up,
                    "{name} at {h:.0} m, {what}: louder farther off, {} to {} dB",
                    last[k],
                    now[k]
                );
                assert!(
                    step > -3.0,
                    "{name} at {h:.0} m, {what}: cut, {} to {} dB",
                    last[k],
                    now[k]
                );
            }
            last = Some(now);
            h *= 1.04;
        }
    }
}

#[test]
fn a_distance_is_the_same_whichever_way_it_goes() {
    // 500 m up, along or across: the same sound.
    let t = table();
    let e = &t.effects["explosion"];
    for pos in [[500.0, 0.0, 0.0], [0.0, -500.0, 0.0], [0.0, 300.0, 400.0]] {
        let (mut p, mut host) = player();
        p.frame(&mut host, &frame(0.0, &[want("explosion", pos, 0.0, 0)]));
        let play = plays(&p.take())[0];
        let heard = play.gain * carried(&play, listener());
        let want = gain(e.level) * distance_gain(500.0, e.near, e.far);
        assert!((heard - want).abs() < 1e-5, "{pos:?}");
    }
}
