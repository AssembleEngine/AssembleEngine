//! The sound table, `audio/sounds.json`: what `sound.rs` plays by, and what
//! `docs/sound-for-designers.md` explains. `ae-tool sounds` includes this
//! file too, so it refuses exactly what the client does: only `serde` and
//! `std` here.

use serde::Deserialize;
use std::collections::BTreeMap;

/// The sound table's path in the content.
pub const TABLE: &str = "audio/sounds.json";

/// The HUD's sounds the module plays.
pub const HUD: [&str; 3] = ["click", "select", "order"];
/// The surfaces an effect's `on` names.
pub const SURFACES: [&str; 4] = ["ground", "water", "underwater", "air"];

fn one() -> f32 {
    1.0
}

/// A `level` in dB as a gain.
pub fn gain(db: f32) -> f32 {
    10.0f32.powf(db / 20.0)
}

/// The sound table (`audio/sounds.json`). Its levels are in dB (0: the
/// file as it is, -6: half) and its distances in metres from the
/// listener (the module's doc, How sound carries).
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Table {
    /// By effect name (`data/effects.json`).
    #[serde(default)]
    pub effects: BTreeMap<String, Entry>,
    /// The effects with no sound of their own, named so that none is left
    /// out unnoticed: what they belong to has one.
    #[serde(default)]
    pub silent: Vec<String>,
    /// The beams that stay on (none when absent).
    #[serde(default)]
    pub beams: Option<Beams>,
    /// The moving units' hum (none when absent).
    #[serde(default)]
    pub movement: Option<Movement>,
    /// The din of battle (none when absent).
    #[serde(default)]
    pub din: Option<Din>,
    /// By the HUD's names ([`HUD`]).
    #[serde(default)]
    pub hud: BTreeMap<String, HudSound>,
    #[serde(default)]
    pub underwater: Muffle,
    #[serde(default)]
    pub limits: Limits,
}

/// What keeps the effects' sounds few enough to mix and to hear apart.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Limits {
    /// The clustering cell's side on the ground (metres).
    pub cell: f32,
    /// The most a cluster's gain is raised (its count's square root, at
    /// most this).
    pub raise: f32,
    /// A sound that would be heard under this level (dB) plays nothing.
    pub threshold: f32,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            cell: 32.0,
            raise: 4.0,
            threshold: -60.0,
        }
    }
}

/// The din of battle: one looping voice per busy zone.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Din {
    /// Its loops (`audio/...`, seamless); a zone picks one.
    pub files: Vec<String>,
    /// The busiest zone's, up close (dB).
    #[serde(default)]
    pub level: f32,
    /// Full level within this distance of the listener (metres).
    pub near: f32,
    /// Silent from this distance on.
    pub far: f32,
    /// The effects a second in a zone at which its din has half its
    /// level's gain, each effect counted by its own level's gain (an
    /// explosion at 0 dB is 1, a shot at -8 dB 0.4).
    #[serde(default = "Din::busy")]
    pub busy: f32,
    /// A zone's side on the ground (metres).
    #[serde(default = "Din::zone")]
    pub zone: f32,
    /// A zone's activity falls to 1/e in this many seconds.
    #[serde(default = "Din::fade")]
    pub fade: f32,
    /// The most zones heard at once (the loudest).
    #[serde(default = "Din::voices")]
    pub voices: u32,
    /// For the engine's stealing.
    #[serde(default = "Din::priority")]
    pub priority: f32,
}

impl Din {
    fn busy() -> f32 {
        60.0
    }
    fn zone() -> f32 {
        500.0
    }
    fn fade() -> f32 {
        3.0
    }
    fn voices() -> u32 {
        4
    }
    fn priority() -> f32 {
        0.2
    }

    /// A zone's gain up close at `activity` (its effects' gains, summed
    /// and fading: at a steady rate, the rate times `fade`).
    pub fn gain(&self, activity: f32) -> f32 {
        gain(self.level) * activity / (activity + self.busy * self.fade)
    }
}

/// The sound of a beam while it is on: one looping voice a beam.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Beams {
    /// Its loops (`audio/...`, seamless); a beam's entity picks one.
    pub files: Vec<String>,
    /// Up close (dB).
    #[serde(default)]
    pub level: f32,
    /// Full level within this distance of the listener (metres), from the
    /// beam's nearest point.
    pub near: f32,
    /// Silent from this distance on.
    pub far: f32,
    /// For the engine's stealing (priority times audibility).
    #[serde(default = "one")]
    pub priority: f32,
    /// The most beams heard at once (the loudest).
    #[serde(default = "Beams::voices")]
    pub voices: u32,
}

impl Beams {
    fn voices() -> u32 {
        8
    }
}

/// The movement hum: one looping voice per moving unit.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Movement {
    /// Its loops (`audio/...`, seamless); a unit's entity picks one.
    pub files: Vec<String>,
    /// Up close (dB).
    #[serde(default)]
    pub level: f32,
    /// Full level within this distance of the listener (metres).
    pub near: f32,
    /// Silent from this distance on.
    pub far: f32,
    /// For the engine's stealing (priority times audibility).
    #[serde(default = "one")]
    pub priority: f32,
    /// The most units that hum at once (the loudest).
    #[serde(default = "Movement::voices")]
    pub voices: u32,
    /// A unit hums from this speed (metres a second).
    #[serde(default = "Movement::speed")]
    pub speed: f32,
}

impl Movement {
    fn voices() -> u32 {
        12
    }
    fn speed() -> f32 {
        0.5
    }
}

/// How a sound under the water is muffled.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Muffle {
    /// Added to its level (dB).
    pub level: f32,
    /// A low-pass cutoff (Hz).
    pub cutoff: f32,
}

impl Default for Muffle {
    fn default() -> Self {
        Self {
            level: -6.0,
            cutoff: 600.0,
        }
    }
}

impl Muffle {
    /// What a sound's gain is multiplied by, `under` the water or not.
    pub fn gain(&self, under: bool) -> f32 {
        if under { gain(self.level) } else { 1.0 }
    }
}

/// One effect's sound.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Entry {
    /// Its variants (`audio/...`); a record's seed picks one.
    pub files: Vec<String>,
    /// Up close (dB).
    #[serde(default)]
    pub level: f32,
    /// Full level within this distance of the listener (metres).
    pub near: f32,
    /// Silent from this distance on.
    pub far: f32,
    /// For the engine's stealing (priority times audibility).
    #[serde(default = "one")]
    pub priority: f32,
    /// Seconds after the effect's start that the sound starts.
    #[serde(default)]
    pub delay: f32,
    /// Starts a second at most.
    #[serde(default = "Entry::budget")]
    pub budget: f32,
    /// The surfaces it plays on: `ground`, `water`, `underwater`; all when
    /// absent.
    #[serde(default)]
    pub on: Option<Vec<String>>,
}

/// One of the HUD's sounds: not in the world, so with no distances.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HudSound {
    /// Its variants (`audio/...`), in turn.
    pub files: Vec<String>,
    /// In dB.
    #[serde(default)]
    pub level: f32,
    #[serde(default = "one")]
    pub priority: f32,
}

impl Table {
    /// No sounds.
    pub fn empty() -> Self {
        Self::parse(b"{}").expect("the empty table")
    }

    /// Parse and check a table.
    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        let t: Self = serde_json::from_slice(bytes).map_err(|e| format!("{TABLE}: {e}"))?;
        let positive = |v: f32| v.is_finite() && v > 0.0;
        let at_least = |v: f32, min: f32| v.is_finite() && v >= min;
        let (l, uw) = (&t.limits, &t.underwater);
        if !(positive(l.cell) && at_least(l.raise, 1.0) && l.threshold.is_finite()) {
            return Err(format!("{TABLE}: limits: a number out of range"));
        }
        if !(uw.level.is_finite() && positive(uw.cutoff)) {
            return Err(format!("{TABLE}: underwater's level or cutoff out of range"));
        }
        // What every sound has.
        let sound = |name: &str, files: &[String], level: f32, priority: f32| {
            if files.is_empty() || files.iter().any(|f| !f.starts_with("audio/")) {
                return Err(format!("{TABLE}: {name}: files must be audio/ paths, at least one"));
            }
            if !(level.is_finite() && at_least(priority, 0.0)) {
                return Err(format!("{TABLE}: {name}: a number out of range"));
            }
            Ok(())
        };
        // And every sound in the world.
        let carries = |name: &str, near: f32, far: f32| match positive(near) && far.is_finite() && far > near {
            true => Ok(()),
            false => Err(format!("{TABLE}: {name}: near must be over 0 and far over near")),
        };
        for (name, e) in &t.effects {
            sound(name, &e.files, e.level, e.priority)?;
            carries(name, e.near, e.far)?;
            if !(at_least(e.delay, 0.0) && positive(e.budget)) {
                return Err(format!("{TABLE}: {name}: a number out of range"));
            }
            if let Some(s) = e.on.iter().flatten().find(|s| !SURFACES.contains(&s.as_str())) {
                return Err(format!("{TABLE}: {name}: no surface {s:?}"));
            }
        }
        if let Some(name) = t.silent.iter().find(|n| t.effects.contains_key(*n)) {
            return Err(format!("{TABLE}: {name} is silent and has a sound"));
        }
        if let Some(b) = &t.beams {
            sound("beams", &b.files, b.level, b.priority)?;
            carries("beams", b.near, b.far)?;
        }
        if let Some(m) = &t.movement {
            sound("movement", &m.files, m.level, m.priority)?;
            carries("movement", m.near, m.far)?;
            if !positive(m.speed) {
                return Err(format!("{TABLE}: movement: a number out of range"));
            }
        }
        if let Some(d) = &t.din {
            sound("din", &d.files, d.level, d.priority)?;
            carries("din", d.near, d.far)?;
            if !(positive(d.busy) && positive(d.zone) && positive(d.fade)) {
                return Err(format!("{TABLE}: din: a number out of range"));
            }
        }
        for (name, e) in &t.hud {
            sound(name, &e.files, e.level, e.priority)?;
        }
        if let Some(name) = t.hud.keys().find(|n| !HUD.contains(&n.as_str())) {
            return Err(format!("{TABLE}: the HUD has no sound {name:?}"));
        }
        Ok(t)
    }

    /// Every file it names, each once: the HUD's, the effects', the beams',
    /// then the movement hum's and the din's.
    pub fn files(&self) -> Vec<&str> {
        let mut out: Vec<&str> = Vec::new();
        for f in (self.hud.values().flat_map(|e| &e.files))
            .chain(self.effects.values().flat_map(|e| &e.files))
            .chain(self.beams.iter().flat_map(|b| &b.files))
            .chain(self.movement.iter().flat_map(|m| &m.files))
            .chain(self.din.iter().flat_map(|d| &d.files))
        {
            if !out.contains(&f.as_str()) {
                out.push(f);
            }
        }
        out
    }
}

impl Entry {
    fn budget() -> f32 {
        30.0
    }
}
