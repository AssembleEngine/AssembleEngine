//! The music's files. A set of music is a directory of the content
//! (`audio/music/metal`) with a directory of tracks for each mood (`calm`,
//! `battle`, `victory`, `defeat`); what the sets share is in the table
//! `audio/music.json`. `music.rs` plays by them and
//! `docs/sound-for-designers.md` explains them. `ae-tool music` includes this
//! file too, so it refuses exactly what the client does: only `serde` and
//! `std` here.

use serde::Deserialize;

/// The music table's path in the content.
pub const TABLE: &str = "audio/music.json";

/// The directory whose directories are the sets the player is offered.
pub const SETS: &str = "audio/music";

/// What the music is about. Each has a pool of tracks in every set.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Mood {
    Calm,
    Battle,
    Victory,
    Defeat,
}

pub const MOODS: [Mood; 4] = [Mood::Calm, Mood::Battle, Mood::Victory, Mood::Defeat];

impl Mood {
    /// Its name in the table, and its directory's in a set.
    pub fn name(self) -> &'static str {
        ["calm", "battle", "victory", "defeat"][self as usize]
    }
}

/// Something for each mood.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PerMood<T> {
    pub calm: T,
    pub battle: T,
    pub victory: T,
    pub defeat: T,
}

impl<T> PerMood<T> {
    pub fn of(&self, mood: Mood) -> &T {
        match mood {
            Mood::Calm => &self.calm,
            Mood::Battle => &self.battle,
            Mood::Victory => &self.victory,
            Mood::Defeat => &self.defeat,
        }
    }

    pub fn of_mut(&mut self, mood: Mood) -> &mut T {
        match mood {
            Mood::Calm => &mut self.calm,
            Mood::Battle => &mut self.battle,
            Mood::Victory => &mut self.victory,
            Mood::Defeat => &mut self.defeat,
        }
    }
}

/// `audio/music.json`, and the sets in [`SETS`].
#[derive(Clone, Debug)]
pub struct Table {
    /// The directory of the set played unless the player chose another (one
    /// of `sets`).
    pub default: String,
    /// The tracks of the moods a set has none for.
    fallback: PerMood<Vec<String>>,
    pub battle: Battle,
    pub moods: PerMood<Playing>,
    /// By name.
    pub sets: Vec<Set>,
}

/// A set of music: a directory of the content.
#[derive(Clone, Debug)]
pub struct Set {
    /// `audio/music/metal`.
    pub dir: String,
    /// The files of each mood's tracks (`audio/...`). A pool plays shuffled,
    /// over and over.
    pub pools: PerMood<Vec<String>>,
}

/// The table as written.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    default: String,
    fallback: String,
    #[serde(default)]
    battle: Battle,
    moods: PerMood<Playing>,
}

/// When it is a battle: by how many effects a second (shots, hits,
/// explosions) the player sees or has on radar, wherever the camera is,
/// each counted by its level in the sound table (an explosion at 0 dB is 1,
/// a shot at -8 dB 0.4).
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Battle {
    /// The battle music begins at this many a second ...
    pub enter: f32,
    /// ... and ends when there were fewer than this ...
    pub leave: f32,
    /// ... for this many seconds.
    pub hold: f32,
    /// The rate is taken over about this many seconds.
    pub over: f32,
}

impl Default for Battle {
    fn default() -> Self {
        Self {
            enter: 1.5,
            leave: 0.4,
            hold: 15.0,
            over: 4.0,
        }
    }
}

/// How a mood's music plays.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Playing {
    /// Its tracks' level in dB (0: the files as they are).
    pub level: f32,
    /// What played before fades out over this many seconds ...
    pub fade_out: f32,
    /// ... while the mood's first track fades in over this.
    pub fade_in: f32,
    /// The end of each of its tracks fades into the next over this.
    pub crossfade: f32,
}

/// The content's directory `dir` as its files' paths have it: no `.`, `..` or
/// `/` at its end (`None`: it is not one under `audio/`).
fn tidy(dir: &str) -> Option<String> {
    let mut parts: Vec<&str> = Vec::new();
    for part in dir.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                parts.pop()?;
            }
            _ => parts.push(part),
        }
    }
    (parts.len() > 1 && parts[0] == "audio").then(|| parts.join("/"))
}

/// A file the engine plays, by its name.
pub fn plays(file: &str) -> bool {
    let ext = file.rsplit_once('.').map_or("", |(_, ext)| ext);
    ext.eq_ignore_ascii_case("ogg") || ext.eq_ignore_ascii_case("wav")
}

impl Set {
    /// The set in the content's directory `dir`; `list` gives the files under
    /// one. A mood without tracks has an empty pool.
    fn load(dir: &str, list: impl Fn(&str) -> Vec<String>) -> Result<Self, String> {
        let dir = tidy(dir).ok_or_else(|| format!("{dir:?} is not a directory under the content's audio/"))?;
        let mut pools = PerMood::<Vec<String>>::default();
        for file in list(&dir) {
            let place = file.strip_prefix(&dir).and_then(|f| f.strip_prefix('/'));
            let mood = place.and_then(|f| f.split_once('/')).map_or("", |(mood, _)| mood);
            if let Some(mood) = MOODS.into_iter().find(|m| m.name() == mood)
                && plays(&file)
            {
                pools.of_mut(mood).push(file);
            }
        }
        if MOODS.iter().all(|m| pools.of(*m).is_empty()) {
            return Err(format!("no tracks in {dir}/calm, battle, victory or defeat"));
        }
        Ok(Self { dir, pools })
    }

    /// What the HUD calls it: its directory's own name.
    pub fn name(&self) -> &str {
        self.dir.rsplit('/').next().unwrap_or(&self.dir)
    }
}

impl Table {
    /// Read and check the content's table and its sets: `read` gives a
    /// content file's bytes, `list` the files under a directory.
    pub fn load(read: impl Fn(&str) -> Option<Vec<u8>>, list: impl Fn(&str) -> Vec<String>) -> Result<Self, String> {
        let bytes = read(TABLE).ok_or_else(|| format!("no {TABLE} in the content"))?;
        let t: File = serde_json::from_slice(&bytes).map_err(|e| format!("{TABLE}: {e}"))?;
        let positive = |v: f32| v.is_finite() && v > 0.0;
        let b = &t.battle;
        if !(positive(b.enter) && positive(b.leave) && b.leave <= b.enter && positive(b.hold) && positive(b.over)) {
            return Err(format!(
                "{TABLE}: battle: its numbers must be over 0, and leave at most enter"
            ));
        }
        for mood in MOODS {
            let (p, name) = (t.moods.of(mood), mood.name());
            if ![p.fade_out, p.fade_in, p.crossfade]
                .iter()
                .all(|s| (0.0..=15.0).contains(s))
            {
                return Err(format!("{TABLE}: {name}: a fade is from 0 to 15 seconds"));
            }
            if !p.level.is_finite() {
                return Err(format!("{TABLE}: {name}: its level is not a number"));
            }
        }
        let fallback = Set::load(&t.fallback, &list).map_err(|e| format!("{TABLE}: the fallback: {e}"))?;
        if let Some(mood) = MOODS.into_iter().find(|m| fallback.pools.of(*m).is_empty()) {
            let dir = &fallback.dir;
            return Err(format!(
                "{TABLE}: the fallback, {dir}, has no tracks in {}/",
                mood.name()
            ));
        }
        // A directory in SETS with a track in it, at whatever depth.
        let mut dirs: Vec<String> = (list(SETS).iter())
            .filter(|f| plays(f))
            .filter_map(|f| f.strip_prefix(SETS)?.strip_prefix('/')?.split_once('/'))
            .map(|(name, _)| format!("{SETS}/{name}"))
            .collect();
        dirs.dedup();
        let mut table = Self {
            default: t.default,
            fallback: fallback.pools,
            battle: t.battle,
            moods: t.moods,
            sets: Vec::new(),
        };
        for dir in dirs {
            table.add(&dir, &list)?;
        }
        table.default = (table.add(&table.default.clone(), &list)).map_err(|e| format!("{TABLE}: the default: {e}"))?;
        Ok(table)
    }

    /// The set in `dir` joins the table, unless it is there already; its
    /// directory as [`Set::dir`] has it. A mood it has no tracks for gets the
    /// fallback's.
    pub fn add(&mut self, dir: &str, list: impl Fn(&str) -> Vec<String>) -> Result<String, String> {
        let mut set = Set::load(dir, list)?;
        for mood in MOODS {
            let pool = set.pools.of_mut(mood);
            if pool.is_empty() {
                pool.clone_from(self.fallback.of(mood));
            }
        }
        let dir = set.dir.clone();
        if self.set(&dir).is_none() {
            self.sets.push(set);
        }
        Ok(dir)
    }

    /// The set in `dir`.
    pub fn set(&self, dir: &str) -> Option<&Set> {
        self.sets.iter().find(|s| s.dir == dir)
    }
}

/// The player's choice of no music.
pub const OFF: &str = "off";
