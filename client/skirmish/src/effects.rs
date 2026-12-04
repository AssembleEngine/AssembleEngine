//! The effects catalogue: the game's `content/data/effects.json`, read
//! through `ae_content` and parsed once (`fx::catalogue`).
//!
//! * **Particle kinds** ([`EffectDef`], the GPU's table, by index): what a
//!   burst's particles look like and do, and the light a burst gives.
//!   Colours are in their `gamut`; the frame converts them to the working
//!   space.
//! * **Effects** ([`Effect`], by index; the sim sends the index): layers,
//!   each a burst or an emitter of a kind, a scorch mark or a blast in the
//!   waves, with an optional delay and the surfaces it shows on.
//!
//! The sim reads the same file for each effect's name and `life`.

use crate::colorspace::Gamut;
use serde::Deserialize;

/// The file, under the game's content.
pub const FILE: &str = "data/effects.json";

/// One effect (master's `EffectDef`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EffectDef {
    pub gamut: Gamut,
    pub color_start: [f32; 4],
    pub color_end: [f32; 4],
    pub size: [f32; 2],
    pub life: [f32; 2],
    pub speed: [f32; 2],
    pub up: f32,
    pub spread: f32,
    pub gravity: f32,
    pub drag: f32,
    pub emissive: bool,
    pub emission: [f32; 2],
    pub cover: f32,
    pub fade_in: f32,
    pub light: Option<EffectLight>,
}

/// The light a burst gives while it lasts (master's `EffectLight`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EffectLight {
    pub color: [f32; 3],
    pub intensity: f32,
    pub range: f32,
    pub size: f32,
    pub height: f32,
    pub life: f32,
    pub flicker: f32,
}

impl EffectDef {
    /// The six vec4s `particles_common.glsl` reads per effect.
    pub fn words(&self) -> [[f32; 4]; 6] {
        [
            self.color_start,
            self.color_end,
            [self.size[0], self.size[1], self.life[0], self.life[1].max(self.life[0])],
            [self.speed[0], self.speed[1], self.up, self.spread],
            [self.gravity, self.drag, self.emissive as u32 as f32, self.fade_in],
            [self.emission[0], self.emission[1], self.cover, 0.0],
        ]
    }

    pub fn max_life(&self) -> f32 {
        self.life[0].max(self.life[1])
    }
}

/// Where an effect is: the surfaces a layer may name ([`Layer::on`]).
pub mod surface {
    /// On land.
    pub const GROUND: u8 = 1;
    /// On the water's surface.
    pub const WATER: u8 = 2;
    /// Below the water's surface.
    pub const UNDERWATER: u8 = 4;
    pub const ALL: u8 = GROUND | WATER | UNDERWATER;
}

/// What a layer makes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LayerKind {
    /// Particles of a kind (its index).
    Particles(u32),
    /// A scorch mark of this size a unit of scale.
    Scar(f32),
    /// A blast in the waves of this crater radius a unit of scale.
    Blast(f32),
}

/// One layer of an effect.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Layer {
    pub kind: LayerKind,
    /// A burst's particles (`scaled`: times the effect's scale within 0.5
    /// to 4, rounded).
    pub count: u32,
    pub scaled: bool,
    /// Multiplies the effect's scale.
    pub scale: f32,
    /// XORed into the effect's seed.
    pub seed: u32,
    /// The height above the ground (or the water) instead of the effect's.
    pub y: Option<f32>,
    /// Seconds after the effect starts.
    pub delay: f32,
    /// An emitter: particles a second for `duration` seconds (`rate` 0: a
    /// burst).
    pub rate: f32,
    pub duration: f32,
    /// [`surface`] bits it shows on.
    pub on: u8,
    /// At the effect's `from` entity, wherever it is now.
    pub follow: bool,
    /// Spread from the effect's `from` entity to its `to` (a beam).
    pub along: bool,
}

/// An effect: its name, how long it lasts (seconds; the sim's), its layers.
#[derive(Clone, Debug, PartialEq)]
pub struct Effect {
    pub name: String,
    pub life: f32,
    pub layers: Vec<Layer>,
}

impl Effect {
    /// Seconds until every layer is done (a burst: its delay; an emitter:
    /// its delay and duration).
    pub fn span(&self) -> f32 {
        self.layers.iter().map(|l| l.delay + l.duration).fold(0.0, f32::max)
    }
}

/// The parsed file.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Catalogue {
    pub kinds: Vec<EffectDef>,
    pub kind_names: Vec<String>,
    pub effects: Vec<Effect>,
}

#[derive(Deserialize)]
struct FileSpec {
    particles: Vec<KindSpec>,
    effects: Vec<EffectSpec>,
}

#[derive(Deserialize)]
struct KindSpec {
    name: String,
    gamut: String,
    color_start: [f32; 4],
    color_end: [f32; 4],
    size: [f32; 2],
    life: [f32; 2],
    speed: [f32; 2],
    up: f32,
    spread: f32,
    gravity: f32,
    drag: f32,
    emissive: bool,
    emission: [f32; 2],
    cover: f32,
    fade_in: f32,
    light: Option<LightSpec>,
}

#[derive(Deserialize)]
struct LightSpec {
    color: [f32; 3],
    intensity: f32,
    range: f32,
    size: f32,
    height: f32,
    life: f32,
    flicker: f32,
}

#[derive(Deserialize)]
struct EffectSpec {
    name: String,
    #[serde(default)]
    life: f32,
    layers: Vec<LayerSpec>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LayerSpec {
    particles: Option<String>,
    scar: Option<f32>,
    blast: Option<f32>,
    #[serde(default)]
    count: u32,
    #[serde(default)]
    scaled: bool,
    scale: Option<f32>,
    #[serde(default)]
    seed: u32,
    y: Option<f32>,
    #[serde(default)]
    delay: f32,
    #[serde(default)]
    rate: f32,
    #[serde(default)]
    duration: f32,
    on: Option<Vec<String>>,
    #[serde(default)]
    follow: bool,
    #[serde(default)]
    along: bool,
}

impl Catalogue {
    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        let f: FileSpec = serde_json::from_slice(bytes).map_err(|e| format!("{FILE}: {e}"))?;
        let mut c = Catalogue::default();
        for k in &f.particles {
            let gamut = match k.gamut.as_str() {
                "bt709" => Gamut::Bt709,
                "p3" => Gamut::P3,
                "bt2020" => Gamut::Bt2020,
                g => return Err(format!("{FILE}: particles `{}`: gamut `{g}`", k.name)),
            };
            c.kind_names.push(k.name.clone());
            c.kinds.push(EffectDef {
                gamut,
                color_start: k.color_start,
                color_end: k.color_end,
                size: k.size,
                life: k.life,
                speed: k.speed,
                up: k.up,
                spread: k.spread,
                gravity: k.gravity,
                drag: k.drag,
                emissive: k.emissive,
                emission: k.emission,
                cover: k.cover,
                fade_in: k.fade_in,
                light: k.light.as_ref().map(|l| EffectLight {
                    color: l.color,
                    intensity: l.intensity,
                    range: l.range,
                    size: l.size,
                    height: l.height,
                    life: l.life,
                    flicker: l.flicker,
                }),
            });
        }
        for e in &f.effects {
            let mut layers = Vec::new();
            for l in &e.layers {
                let at = |what: &str| format!("{FILE}: effect `{}`: {what}", e.name);
                let kind = match (&l.particles, l.scar, l.blast) {
                    (Some(p), None, None) => {
                        LayerKind::Particles(c.kind(p).ok_or_else(|| at(&format!("no particle kind `{p}`")))?)
                    }
                    (None, Some(s), None) => LayerKind::Scar(s),
                    (None, None, Some(b)) => LayerKind::Blast(b),
                    _ => return Err(at("a layer is one of `particles`, `scar` or `blast`")),
                };
                let on = match &l.on {
                    None => surface::ALL,
                    Some(names) => names.iter().try_fold(0u8, |bits, n| {
                        Ok::<u8, String>(
                            bits | match n.as_str() {
                                "ground" => surface::GROUND,
                                "water" => surface::WATER,
                                "underwater" => surface::UNDERWATER,
                                other => return Err(at(&format!("surface `{other}`"))),
                            },
                        )
                    })?,
                };
                layers.push(Layer {
                    kind,
                    count: l.count,
                    scaled: l.scaled,
                    scale: l.scale.unwrap_or(1.0),
                    seed: l.seed,
                    y: l.y,
                    delay: l.delay,
                    rate: l.rate,
                    duration: if l.rate > 0.0 { l.duration } else { 0.0 },
                    on,
                    follow: l.follow,
                    along: l.along,
                });
            }
            c.effects.push(Effect {
                name: e.name.clone(),
                life: e.life,
                layers,
            });
        }
        Ok(c)
    }

    /// A particle kind's index by name.
    pub fn kind(&self, name: &str) -> Option<u32> {
        self.kind_names.iter().position(|n| n == name).map(|k| k as u32)
    }

    /// An effect's index by name.
    pub fn effect(&self, name: &str) -> Option<u32> {
        self.effects.iter().position(|e| e.name == name).map(|k| k as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The game's file, as the module reads it.
    pub fn game() -> Catalogue {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../games/skirmish/content/data/effects.json"
        );
        Catalogue::parse(&std::fs::read(path).unwrap()).unwrap()
    }

    #[test]
    fn the_games_file_parses_with_its_kinds_and_layers() {
        let c = game();
        assert_eq!(c.kinds.len(), 9);
        assert_eq!(c.kind("flash"), Some(0));
        let e = &c.effects[c.effect("explosion").unwrap() as usize];
        assert_eq!(e.life, 1.5);
        assert_eq!(e.layers[0].kind, LayerKind::Particles(0));
        assert_eq!(e.layers.last().unwrap().kind, LayerKind::Scar(1.0));
        assert_eq!(e.layers.last().unwrap().on, surface::GROUND);
        assert!(c.kinds[0].light.is_some());
    }

    #[test]
    fn a_bad_layer_is_an_error() {
        let bad = br#"{"particles": [], "effects": [{"name": "x", "layers": [{"particles": "nope"}]}]}"#;
        assert!(Catalogue::parse(bad).is_err_and(|e| e.contains("no particle kind `nope`")));
        let two = br#"{"particles": [], "effects": [{"name": "x", "layers": [{"scar": 1, "blast": 2}]}]}"#;
        assert!(Catalogue::parse(two).is_err());
    }
}
