use super::*;
use std::collections::BTreeSet;

const CONTENT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../games/skirmish/content/");

/// A test's content: `electronic` (its defeat missing) and `metal`, a track
/// a mood, `metal`'s calm and battle of two artists, and `polka` elsewhere.
const FILES: [&str; 13] = [
    "audio/music/LICENSE.md",
    "audio/music/electronic/battle/a.ogg",
    "audio/music/electronic/calm/a.ogg",
    "audio/music/electronic/calm/cover.png",
    "audio/music/electronic/victory/a.ogg",
    "audio/music/metal/a.ogg",
    "audio/music/metal/anvil/calm/a.ogg",
    "audio/music/metal/zinc/battle/a.ogg",
    "audio/music/metal/zinc/calm/a.ogg",
    "audio/music/metal/defeat/a.ogg",
    "audio/music/metal/victory/a.ogg",
    "audio/polka/calm/a.WAV",
    "audio/waltz/loot/a.ogg",
];

fn list(dir: &str) -> Vec<String> {
    let under = |f: &&str| f.strip_prefix(dir).is_some_and(|f| f.starts_with('/'));
    FILES.iter().copied().filter(under).map(String::from).collect()
}

fn read(path: &str) -> Option<Vec<u8>> {
    let mood = |out: f32| format!(r#"{{"level": -6, "fade_out": {out}, "fade_in": 1, "crossfade": 4}}"#);
    let text = format!(
        r#"{{"default": "audio/music/metal",
            "battle": {{"enter": 2, "leave": 0.5, "hold": 10, "over": 4}},
            "moods": {{"calm": {}, "battle": {}, "victory": {}, "defeat": {}}}}}"#,
        mood(4.0),
        mood(1.5),
        mood(2.0),
        mood(3.0),
    );
    (path == TABLE).then(|| text.into())
}

fn table() -> Table {
    Table::load(read, list).unwrap()
}

/// A director and what it asked for: each change's track and fade-out.
struct Rig {
    director: Director,
    sent: Vec<(String, f32)>,
    /// How many of them were the next track.
    nexts: u32,
}

impl Rig {
    fn new(set: Option<&str>) -> Self {
        let mut director = Director::new(table());
        if let Some(dir) = set {
            director.choose(dir, list);
        }
        Self {
            director,
            sent: Vec::new(),
            nexts: 0,
        }
    }

    /// `seconds` at 60 frames a second with `rate` weighed effects a
    /// second.
    fn run(&mut self, seconds: f32, rate: f32, ended: Option<Outcome>) {
        for _ in 0..(seconds * 60.0) as usize {
            let mut asked = None;
            let change = self.director.step(1.0 / 60.0, rate / 60.0, ended, |l| {
                assert_eq!(l.flags, REPEAT | SHUFFLE);
                assert_eq!((l.crossfade, l.tracks[0].gain), (4.0, gain(-6.0)));
                asked = Some(l.tracks[0].path.clone());
                7
            });
            match (change, asked) {
                (Some(c), Some(path)) => {
                    assert_eq!((c.playlist, c.fade_in), (7, if c.next { NEXT_FADES[1] } else { 1.0 }));
                    self.nexts += c.next as u32;
                    self.sent.push((path, c.fade_out));
                }
                (Some(c), None) => {
                    assert_eq!(c.playlist, MISSING);
                    self.sent.push((OFF.into(), c.fade_out));
                }
                (None, asked) => assert_eq!(asked, None),
            }
        }
    }

    fn take(&mut self) -> Vec<String> {
        self.sent.drain(..).map(|s| s.0).collect()
    }
}

#[test]
fn the_music_follows_the_fighting_and_a_lull_does_not_flip_it() {
    let mut r = Rig::new(None);
    r.run(5.0, 0.0, None);
    assert_eq!(
        r.take(),
        ["audio/music/metal/anvil/calm/a.ogg"],
        "once, from the first frame"
    );
    // A few stray shots are no battle.
    r.run(60.0, 1.0, None);
    assert!(r.take().is_empty());
    r.run(10.0, 5.0, None);
    assert_eq!(
        r.sent,
        [("audio/music/metal/zinc/battle/a.ogg".into(), 1.5)],
        "with the battle's fades"
    );
    r.take();
    // It slows down, and stops for less than the hold: still a battle.
    r.run(60.0, 1.0, None);
    r.run(9.0, 0.0, None);
    r.run(5.0, 5.0, None);
    assert!(r.take().is_empty());
    assert_eq!(r.director.mood(), Mood::Battle);
    // It is over.
    r.run(30.0, 0.0, None);
    assert_eq!(r.take(), ["audio/music/metal/anvil/calm/a.ogg"]);
}

#[test]
fn a_pause_neither_ends_a_battle_nor_goes_on_with_it() {
    let mut r = Rig::new(None);
    r.run(5.0, 5.0, None);
    let rate = r.director.rate();
    for _ in 0..100_000 {
        assert_eq!(r.director.step(0.0, 0.0, None, |_| 7), None);
    }
    assert_eq!((r.director.mood(), r.director.rate()), (Mood::Battle, rate));
}

#[test]
fn the_matchs_end_has_its_own_music_until_the_next_match() {
    for (outcome, music) in [
        (Outcome::Victory, "victory"),
        (Outcome::Won(1), "victory"),
        (Outcome::Defeat, "defeat"),
        (Outcome::Draw, "defeat"),
    ] {
        let mut r = Rig::new(None);
        r.run(5.0, 9.0, None);
        r.take();
        // The fighting may go on after it.
        r.run(60.0, 9.0, Some(outcome));
        assert_eq!(r.take(), [format!("audio/music/metal/{music}/a.ogg")], "{outcome:?}");
        // The rematch begins calm: the last match's battle is forgotten.
        r.run(5.0, 0.0, None);
        assert_eq!(r.take(), ["audio/music/metal/anvil/calm/a.ogg"], "{outcome:?}");
    }
}

#[test]
fn the_player_chooses_a_set_or_no_music() {
    let mut r = Rig::new(Some("audio/music/electronic"));
    let playing = |d: &Director| d.set().map(|s| s.name().to_owned());
    r.run(0.1, 0.0, None);
    for (dir, name) in [
        ("audio/music/metal", Some("metal")),
        (OFF, None),
        ("audio/music/electronic", Some("electronic")),
    ] {
        r.director.choose(dir, list);
        assert_eq!(playing(&r.director).as_deref(), name);
        r.run(0.1, 0.0, None);
    }
    let calm = |p: &str| format!("audio/music/{p}/calm/a.ogg");
    assert_eq!(
        r.take(),
        [calm("electronic"), calm("metal/anvil"), OFF.into(), calm("electronic")]
    );
    // Off: the mood changes in silence, and is right when it comes on.
    let mut r = Rig::new(Some(OFF));
    r.run(5.0, 9.0, None);
    assert!(r.take().is_empty());
    r.director.choose("audio/music/electronic", list);
    r.run(0.1, 9.0, None);
    assert_eq!(r.take(), ["audio/music/electronic/battle/a.ogg"]);
}

fn names(d: &Director) -> Vec<String> {
    d.sets().iter().map(|s| s.name().to_owned()).collect()
}

/// Each directory in `audio/music` above a mood's is a set, by its path; any
/// other with tracks for a mood is one too.
#[test]
fn a_directory_with_tracks_is_a_set() {
    let offered = ["electronic", "metal", "metal/anvil", "metal/zinc", "audio/polka"];
    let mut r = Rig::new(Some("audio/polka/"));
    assert_eq!(names(&r.director), offered);
    r.run(0.1, 0.0, None);
    assert_eq!(r.take(), ["audio/polka/calm/a.WAV"]);
    // It has tracks for no other mood: they play on in a battle, and Next
    // track stays in them.
    r.run(5.0, 9.0, None);
    assert!(r.take().is_empty());
    assert_eq!(r.director.mood(), Mood::Battle);
    r.director.skip();
    r.run(1.0, 9.0, None);
    assert_eq!((r.take(), r.nexts), (vec!["audio/polka/calm/a.WAV".into()], 1));
    // Only the tracks, and only those in a mood's directory; those of all
    // the directories inside it.
    let pools = |name: &str| &r.director.table.set(&format!("{SETS}/{name}")).unwrap().pools;
    assert_eq!(pools("electronic").calm, ["audio/music/electronic/calm/a.ogg"]);
    let own = ["calm", "battle", "victory"].map(|m| format!("audio/music/electronic/{m}/a.ogg"));
    assert_eq!(pools("electronic").defeat, own, "all of its own");
    let calm = |artist: &str| format!("audio/music/metal/{artist}/calm/a.ogg");
    assert_eq!(pools("metal").calm, [calm("anvil"), calm("zinc")]);
    assert_eq!(pools("metal/zinc").calm, [calm("zinc")]);
    // As a shell completes it, or as the HUD names it: the one there, not a
    // second.
    for (dir, name) in [
        ("./audio/music/metal/", "metal"),
        ("metal/zinc", "metal/zinc"),
        ("audio/polka", "audio/polka"),
    ] {
        r.director.choose(dir, list);
        assert_eq!(r.director.set().unwrap().name(), name);
        assert_eq!(names(&r.director), offered);
    }
    // No tracks there, or not of the content's sounds: what played plays on.
    for dir in ["polka", "audio/waltz", "audio", "../audio/music/metal", "models", ""] {
        r.director.choose(dir, list);
        assert_eq!(r.director.set().unwrap().dir, "audio/polka", "{dir}");
    }
}

/// An artist chosen is the only one heard, whatever the mood; and a directory
/// with one set inside it is not offered beside it.
#[test]
fn a_set_plays_no_tracks_but_its_own() {
    let mut files: Vec<String> = FILES.iter().map(|f| f.to_string()).collect();
    files.extend(
        [
            "electronic/ohm/victory/a.ogg",
            "dub/one/calm/a.ogg",
            "dub/one/calm/b.ogg",
        ]
        .map(|f| format!("{SETS}/{f}")),
    );
    files.sort();
    let under = |dir: &str| -> Vec<String> {
        let of = format!("{dir}/");
        files.iter().filter(|f| f.starts_with(&of)).cloned().collect()
    };
    let t = Table::load(read, under).unwrap();
    let found: Vec<&str> = t.sets.iter().map(Set::name).collect();
    assert_eq!(
        found,
        [
            "dub/one",
            "electronic",
            "electronic/ohm",
            "metal",
            "metal/anvil",
            "metal/zinc"
        ]
    );
    let ohm = &t.set("audio/music/electronic/ohm").unwrap().pools;
    assert_eq!(ohm.victory, ["audio/music/electronic/ohm/victory/a.ogg"]);
    assert!(MOODS.iter().all(|m| ohm.of(*m) == &ohm.victory));
    for set in &t.sets {
        let own = |f: &String| f.starts_with(&format!("{}/", set.dir));
        assert!(MOODS.iter().all(|m| set.pools.of(*m).iter().all(own)), "{}", set.dir);
    }

    // The dropdown opens and finds them: what plays plays on.
    let mut r = Rig::new(Some("audio/polka"));
    r.run(1.0, 0.0, None);
    r.take();
    r.director.renew(t.clone(), under);
    assert!(names(&r.director).contains(&"electronic/ohm".to_owned()));
    assert_eq!(r.director.set().unwrap().name(), "audio/polka");
    r.run(1.0, 0.0, None);
    assert!(r.take().is_empty());
    assert_eq!(r.director.track(0), Some("audio/polka/calm/a.WAV"));
    // The set that plays is gone: all stays.
    r.director.choose("electronic/ohm", under);
    r.director.renew(table(), list);
    assert_eq!(r.director.set().unwrap().name(), "electronic/ohm");
}

#[test]
fn a_track_without_a_title_goes_by_its_files_name() {
    assert_eq!(
        file_name("audio/music/metal/alexander_nakarada/calm/scorched_fields.ogg"),
        "scorched fields"
    );
}

/// The Next track button stays in the pool that plays, and the fighting
/// still changes the music after it.
#[test]
fn the_next_track_is_of_the_same_mood_and_the_fighting_still_counts() {
    let mut r = Rig::new(None);
    r.run(1.0, 0.0, None);
    r.director.skip();
    r.run(1.0, 0.0, None);
    let calm = "audio/music/metal/anvil/calm/a.ogg".to_owned();
    assert_eq!(r.sent, [(calm.clone(), 4.0), (calm.clone(), NEXT_FADES[0])]);
    assert_eq!(r.nexts, 1);
    r.take();
    r.run(5.0, 9.0, None);
    r.director.skip();
    r.run(1.0, 9.0, None);
    assert_eq!(r.take(), ["audio/music/metal/zinc/battle/a.ogg"; 2]);
    assert_eq!(r.nexts, 2);
    // The place the engine gives is one in the pool sent.
    assert_eq!(r.director.track(0), Some("audio/music/metal/zinc/battle/a.ogg"));
    assert!(r.director.track(1).is_none());
    r.run(40.0, 0.0, None);
    assert_eq!(r.take(), [calm]);
    assert_eq!(r.director.track(0), Some("audio/music/metal/anvil/calm/a.ogg"));
    // Along with another set: that one's track, once.
    r.director.skip();
    r.director.choose("audio/music/electronic", list);
    r.run(1.0, 0.0, None);
    assert_eq!(
        (r.take(), r.nexts),
        (vec!["audio/music/electronic/calm/a.ogg".into()], 2)
    );
    // Off: nothing, then or when it comes on.
    r.director.choose(OFF, list);
    r.run(1.0, 0.0, None);
    assert!(r.director.track(0).is_none());
    r.director.skip();
    r.run(1.0, 0.0, None);
    r.director.choose("audio/music/metal", list);
    r.run(1.0, 0.0, None);
    assert_eq!((r.take().len(), r.nexts), (2, 2));
}

/// The files under `dir` in Skirmish's content.
fn listed(dir: &str) -> Vec<String> {
    let (mut dirs, mut files) = (vec![dir.to_owned()], Vec::new());
    while let Some(dir) = dirs.pop() {
        for entry in std::fs::read_dir(format!("{CONTENT}{dir}")).into_iter().flatten() {
            let entry = entry.unwrap();
            let path = format!("{dir}/{}", entry.file_name().to_str().unwrap());
            if entry.path().is_dir() { &mut dirs } else { &mut files }.push(path);
        }
    }
    files.sort();
    files
}

#[test]
fn a_bad_table_is_refused_with_its_mistake() {
    let refused = |change: &dyn Fn(&mut serde_json::Value), said: &str| {
        let load = |path: &str| {
            let mut v = serde_json::from_slice(&std::fs::read(format!("{CONTENT}{path}")).ok()?).unwrap();
            change(&mut v);
            Some(v.to_string().into())
        };
        let e = Table::load(load, listed).unwrap_err();
        assert!(e.contains(said) && e.contains(TABLE), "{e} should say {said}");
    };
    refused(&|v| v["default"] = "polka".into(), "polka");
    refused(
        &|v| v["default"] = "audio/music/polka".into(),
        "with tracks in audio/music/polka",
    );
    refused(&|v| v["battle"]["leave"] = 100.into(), "leave");
    refused(&|v| v["moods"]["calm"]["fade_in"] = 60.into(), "calm");
    refused(&|v| v["moods"]["loot"] = v["moods"]["calm"].clone(), "loot");
    let e = Table::load(|_| None, listed).unwrap_err();
    assert!(e.contains(TABLE), "{e}");
}

/// The content's sets: each track Ogg Vorbis and named in the licence file
/// above them, and none where nothing plays it. (Their tags are checked where
/// they are read: `ae-client`'s `every_track_of_skirmishs_music_plays`.)
#[test]
fn the_contents_music_is_all_in_a_set_and_licensed() {
    let t = Table::load(|path| std::fs::read(format!("{CONTENT}{path}")).ok(), listed).unwrap();
    for file in t.sets.iter().flat_map(|s| &s.pools.calm) {
        // GENRE/ARTIST/MOOD/NAME.
        assert_eq!(file.strip_prefix(SETS).unwrap().split('/').count(), 5, "{file}");
    }
    let licence = std::fs::read_to_string(format!("{CONTENT}{SETS}/LICENSE.md")).unwrap();
    let played: BTreeSet<&String> = (t.sets.iter())
        .flat_map(|s| MOODS.iter().flat_map(|m| s.pools.of(*m)))
        .collect();
    for file in listed(SETS) {
        if file == format!("{SETS}/LICENSE.md") {
            continue;
        }
        assert!(played.contains(&file), "{file} is in no mood's directory");
        assert!(
            std::fs::read(format!("{CONTENT}{file}")).unwrap().starts_with(b"OggS"),
            "{file}"
        );
        let name = file.strip_prefix(&format!("{SETS}/")).unwrap();
        assert!(
            licence.contains(&format!("| `{name}` | [")),
            "{name} has no licence entry"
        );
    }
}
