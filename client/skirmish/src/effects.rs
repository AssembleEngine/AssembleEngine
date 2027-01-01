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
//! A layer of particles may say how they differ from its kind: any of a
//! kind's values ([`LOOK_KEYS`]) written in the layer is that layer's alone
//! (`{"particles": "fire", "count": 6, "life": [0.2, 0.5]}`), the rest stays
//! the kind's. What it makes is a kind of its own, after the named ones.
//!
//! A colour, an opacity, a size and an emission go from what they are at a
//! particle's birth to what they are at its death: straight, or as their curve
//! says ([`Curve`]; `size_curve` and the others of [`CURVE_KEYS`]): points of
//! `[time, share]`, or the name of one of the file's `curves`. A layer's
//! particles fly up (`up`), the way of the shot or back at the gun ([`Aim`]),
//! drawn there loosely by the kind's `up`, or within a `cone`.
//!
//! An effect a script holds (`held`) may have emitters with no `duration`:
//! they run until it lets go of it.
//!
//! A layer that names no kind but a `picture` (one of the content's `particles`,
//! [`pictures`]) says all of itself: what it leaves out is [`blank`]'s. Such
//! layers make **pieces** (the file's `pieces`, by name), and an effect may have a
//! piece whole for a layer: `{"piece": "fireball", "delay": 0.1, "scale": 2, "on":
//! ["ground"]}`. A piece's lengths are metres wherever it plays: the scale that
//! the sim gives the effect does not count for it, unless the effect says what
//! scale the piece is as it should be at (`"sized_for": 6`): then it is larger and
//! smaller with the sim's. Each piece is an effect too, after the file's
//! ([`PIECE`]), for the editor to play.
//!
//! Three pictures are none of the content's: the shader draws them ([`DRAWN`]).
//!
//! **Engines** ([`Engine`], the file's `engines`, by the model of the aircraft that
//! has them): where its nozzles are and what burns behind them (`engines.rs`), for
//! as long as its script holds an effect with an `engine` layer.
//!
//! The sim reads the same file for each effect's name, `life` and `held`.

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
    pub shape: Shape,
    /// The first of its picture's layers ([`Picture::first`]) from 1; 0: the puff's
    /// own.
    pub picture: u32,
    /// How many versions its picture has: each particle is one of them.
    pub versions: u32,
    pub facing: Facing,
    /// Degrees a second, the least and the most.
    pub spin: [f32; 2],
    /// How much larger or smaller, and brighter or darker, one may be than the
    /// kind says: shares. `None`: as [`Self::varies`] has it.
    pub size_vary: Option<f32>,
    pub bright_vary: Option<f32>,
    /// How its picture is shaded (`pictureShade`), shares: by heat (what is thick is
    /// white-hot, what is thin is dark and hides), worn away from its thin parts by
    /// the end of its life, and brighter on the side of the sun.
    pub heat: f32,
    pub wear: f32,
    pub relief: f32,
    /// How much of a soft puff is flames (`flamesIn`), a share; how large one is, in
    /// the puff's radii, or in metres of those that stay where they are in the air
    /// as the puff flies through; how many of them they rise by a second.
    pub flames: f32,
    pub flame_size: f32,
    pub flame_rise: f32,
    /// How strong the finer flames in them are, a share.
    pub flame_fine: f32,
    pub flames_stay: bool,
    /// They are the burst's, not the puff's: water, thrown out in threads that fly,
    /// spread and fall as it does (`thrownIn`). Of puffs that all start at once
    /// and do not glow.
    pub flames_thrown: bool,
    pub light: Option<EffectLight>,
    /// By [`CURVE_KEYS`].
    pub curves: [Curve; 4],
}

/// The most points of a curve.
pub const MOST_POINTS: usize = 8;

/// How a value gets from what it is at a particle's birth (0) to what it is at
/// its death (1): points of (how much of its life is over, how far the value
/// is), straight lines between them. None: straight all the way.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Curve {
    points: [[f32; 2]; MOST_POINTS],
    count: usize,
}

impl Curve {
    /// `v` of the file: points, or one of the `named`.
    pub fn read(v: &serde_json::Value, named: &Curves) -> Result<Self, String> {
        let v = match v.as_str() {
            Some(name) => named.get(name).ok_or_else(|| format!("no curve `{name}`"))?,
            None => v,
        };
        let points: Vec<[f32; 2]> = Vec::deserialize(v).map_err(|e| format!("a curve: {e}"))?;
        if !(2..=MOST_POINTS).contains(&points.len()) {
            return Err(format!("a curve has 2 to {MOST_POINTS} points"));
        }
        let inside = points.iter().flatten().all(|v| (0.0..=1.0).contains(v));
        if !inside || points.windows(2).any(|p| p[0][0] >= p[1][0]) {
            return Err("a curve's points are `[time, share]`, each from 0 to 1, one later than the other".into());
        }
        let mut curve = Self {
            count: points.len(),
            ..Self::default()
        };
        curve.points[..points.len()].copy_from_slice(&points);
        Ok(curve)
    }

    pub fn points(&self) -> &[[f32; 2]] {
        &self.points[..self.count]
    }

    /// How far the value is, `t` of the way through a life (as `curveAt` of
    /// `particles_common.glsl`).
    pub fn at(&self, t: f32) -> f32 {
        let points = self.points();
        let Some(next) = points.iter().position(|p| t < p[0]) else {
            return points.last().map_or(t, |p| p[1]);
        };
        if next == 0 {
            return points[0][1];
        }
        let ([t0, a], [t1, b]) = (points[next - 1], points[next]);
        a + (b - a) * (t - t0) / (t1 - t0)
    }

    /// The points as the GPU has them, a word each, 0 for none.
    fn words(&self) -> [[f32; 4]; 2] {
        let mut out = [[0.0; 4]; 2];
        for (k, [t, v]) in self.points().iter().enumerate() {
            // (Bit 29 tells one from none, and no such word is a NaN.)
            let word = 1 << 29 | ((v * 8191.0).round() as u32) << 16 | (t * 65535.0).round() as u32;
            out[k / 4][k % 4] = f32::from_bits(word);
        }
        out
    }
}

/// The curves that the file names.
pub type Curves = std::collections::BTreeMap<String, serde_json::Value>;

/// What has a curve: what a colour, an opacity, a size and an emission do, in
/// the order of the GPU's table (`CURVE_*`).
pub const CURVE_KEYS: [&str; 4] = ["color_curve", "opacity_curve", "size_curve", "emission_curve"];

/// What the particles of a layer fly toward.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Aim {
    #[default]
    Up,
    /// The way the gun points or the shot flies; off the ground that it hits.
    Forward,
    /// Back the way the shot came.
    Back,
}

/// What a particle is drawn as.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Shape {
    /// A soft ball of smoke.
    #[default]
    Puff,
    /// A drop of something wet, drawn out along the way it flies.
    Streak,
    /// A ragged sheet of something wet, torn to shreds as it ages.
    Splash,
}

/// How a particle's quad is turned at the start ([`EffectDef::spin`] goes on from
/// there), as `FACING_*` counts them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Facing {
    /// Each its own way.
    #[default]
    Any,
    /// The picture's top is up.
    Upright,
    /// The picture's right is the way it flies.
    Along,
}

/// The pictures that the shader draws itself, by their [`Shape`].
pub const DRAWN: [(&str, Shape); 3] = [
    ("puff", Shape::Puff),
    ("streak", Shape::Streak),
    ("splash", Shape::Splash),
];

/// The directory of the content with the particles' pictures.
pub const PICTURES: &str = "particles";

/// A picture of the content's: its files, `NAME.ktx2` or, of one with several
/// versions, `NAME.0.ktx2`, `NAME.1.ktx2` and on, are layers of the one array.
#[derive(Clone, Debug, PartialEq)]
pub struct Picture {
    pub name: String,
    /// Its first layer.
    pub first: u32,
    pub versions: u32,
}

/// The pictures, in the order the engine has them in (the files' own).
pub fn pictures() -> &'static [Picture] {
    static ALL: std::sync::OnceLock<Vec<Picture>> = std::sync::OnceLock::new();
    ALL.get_or_init(|| pictures_of(&picture_files()))
}

/// The picture that has layer `layer`.
pub fn picture_at(layer: u32) -> Option<&'static Picture> {
    pictures()
        .iter()
        .find(|p| (p.first..p.first + p.versions).contains(&layer))
}

/// (The files are sorted, so those of a name follow one another.)
fn pictures_of(files: &[String]) -> Vec<Picture> {
    let mut all: Vec<Picture> = Vec::new();
    for (k, file) in files.iter().enumerate() {
        let file = file.rsplit('/').next().unwrap_or(file);
        let name = file.split('.').next().unwrap_or(file);
        match all.last_mut() {
            Some(p) if p.name == name => p.versions += 1,
            _ => all.push(Picture {
                name: name.to_owned(),
                first: k as u32,
                versions: 1,
            }),
        }
    }
    all
}

#[cfg(not(test))]
fn picture_files() -> Vec<String> {
    ae_render_sdk::content::list(PICTURES)
}

/// The game's, on the host.
#[cfg(test)]
fn picture_files() -> Vec<String> {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../games/skirmish/content/particles");
    let files = std::fs::read_dir(dir).unwrap();
    // Content paths have `/` on every system.
    let mut files: Vec<_> = files
        .map(|f| format!("{PICTURES}/{}", f.unwrap().file_name().to_string_lossy()))
        .collect();
    files.sort();
    files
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

/// The vec4s of a kind in the GPU's table (`LOOK_VEC4S`).
pub const KIND_VEC4S: usize = 18;

impl EffectDef {
    /// What `particles_common.glsl` reads per effect.
    pub fn words(&self) -> [[f32; 4]; KIND_VEC4S] {
        let [color, opacity, size, emission] = self.curves.map(|c| c.words());
        let [least, most] = self.spin.map(f32::to_radians);
        [
            self.color_start,
            self.color_end,
            [self.size[0], self.size[1], self.life[0], self.life[1].max(self.life[0])],
            [self.speed[0], self.speed[1], self.up, self.spread],
            [self.gravity, self.drag, self.emissive as u32 as f32, self.fade_in],
            [self.emission[0], self.emission[1], self.cover, self.shape as u32 as f32],
            color[0],
            color[1],
            opacity[0],
            opacity[1],
            size[0],
            size[1],
            emission[0],
            emission[1],
            [self.picture as f32, least, most, self.facing as u32 as f32],
            self.varies(),
            [self.heat, self.wear, self.relief, self.versions as f32],
            [
                self.flames,
                1.0 / self.flame_size,
                self.flame_rise,
                self.flame_fine
                    + 2.0 * self.flames_stay as u32 as f32
                    + 4.0 * (self.flames_thrown && !self.emissive) as u32 as f32,
            ],
        ]
    }

    /// What a particle's size and brightness are times: each a least, and up to
    /// how much more. Where the kind does not say, no two wet ones are of a size
    /// and each particle is a little brighter or darker than its neighbours.
    fn varies(&self) -> [f32; 4] {
        let about = |v: f32| [1.0 - v, 2.0 * v];
        let [size, more] = match self.size_vary {
            Some(v) => about(v),
            None if self.shape == Shape::Puff => [1.0, 0.0],
            None => [0.4, 0.6],
        };
        let [bright, brighter] = self.bright_vary.map_or([0.8, 0.4], about);
        [size, more, bright, brighter]
    }

    /// Its colour `t` of the way through a life, and how much of it is seen: how
    /// bright it is, where it glows, times its opacity.
    pub fn shown(&self, t: f32) -> ([f32; 3], f32) {
        let mix = |k: usize, a: f32, b: f32| a + (b - a) * self.curves[k].at(t);
        let color = [0, 1, 2].map(|k| mix(0, self.color_start[k], self.color_end[k]));
        let bright = match self.emissive {
            true => mix(3, self.emission[0], self.emission[1]),
            false => 1.0,
        };
        (color, bright * mix(1, self.color_start[3], self.color_end[3]))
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
    /// In the air, high over either.
    pub const AIR: u8 = 8;
    pub const ALL: u8 = GROUND | WATER | UNDERWATER | AIR;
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
    /// Something wet lands.
    Stain(Stain),
    /// A shot's line, drawn as a beam.
    Line(Line),
    Fire(Fire),
    /// A beam burns here: says no more than where (`flares::Flares::burns`).
    Burns,
    /// The engines of the aircraft it is on burn ([`Catalogue::engines`]), for as
    /// long as the effect is held.
    Engine,
}

/// Something wet lands on the ground: how far it spreads (metres a unit of
/// scale), its colour (BT.709) and how long it stays (seconds).
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Stain {
    pub radius: f32,
    pub color: [f32; 3],
    pub life: f32,
}

/// The glow of a beam, and of a line that names no `color` (BT.709).
pub const LINE_COLOR: [f32; 3] = [0.05, 0.35, 1.0];

/// A bolt's layer: a glow about its line, `falloff` the sharper the thinner
/// (its light goes with `exp(-falloff r²)`, r in the bolt's radii). It is as
/// wide, `u` of the way from its tail to its nose, as `u^tail * sqrt(1 -
/// u^nose)`, of its widest.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Glow {
    /// BT.709; without it, the line's own.
    pub color: Option<[f32; 3]>,
    /// cd/m².
    pub nits: f32,
    pub falloff: f32,
    pub tail: f32,
    pub nose: f32,
}

/// What stirs a bolt's envelope: noise in lengths of the bolt's radius.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Turbulence {
    /// How much of the envelope's density it takes and gives, 0 to 1.
    pub amount: f32,
    /// Waves a radius along the bolt, and across it.
    pub along: f32,
    pub across: f32,
    /// How far the noise is itself displaced, radii.
    pub warp: f32,
    /// How fast it streams back from the nose, metres a second.
    pub flow: f32,
}

/// The bright threads that wind about a bolt's core.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Filaments {
    /// 0 to 4.
    pub count: u32,
    /// BT.709; without it, between the core's and the line's own.
    pub color: Option<[f32; 3]>,
    pub nits: f32,
    /// How far from the line, and how thick: radii.
    pub radius: f32,
    pub width: f32,
    /// Radians a radius along the bolt, and a second.
    pub pitch: f32,
    pub spin: f32,
    /// How much of them is broken off at the tail, 0 to 1.
    pub breakup: f32,
}

/// The light a shot casts along it on what is round it: candela, and how
/// far it reaches, metres.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShotLight {
    pub intensity: f32,
    pub range: f32,
}

/// A bolt of plasma, as `bolts.frag` draws it.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plasma {
    pub core: Glow,
    pub envelope: Glow,
    pub corona: Glow,
    /// The envelope's colour where it is densest, and how bright.
    pub hot: [f32; 3],
    pub hot_nits: f32,
    /// How much brighter its leading region is, and how long: of its length.
    pub head: f32,
    pub head_length: f32,
    /// The faint trail behind it: how long, of its length, and how bright,
    /// of the envelope.
    pub wake: f32,
    pub wake_bright: f32,
    /// How much of what is behind it the envelope hides, 0 to 1.
    pub cover: f32,
    /// How much of its light blooms.
    pub bloom: f32,
    pub turbulence: Turbulence,
    pub filaments: Filaments,
    #[serde(default)]
    pub diamonds: Diamonds,
    pub light: ShotLight,
}

/// Shock diamonds: bright knots that stand still in the core of a jet that leaves its
/// nozzle faster than sound, one behind the other from its head on, each fainter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Diamonds {
    /// How much brighter one is than the core there (0: none).
    pub bright: f32,
    /// From one to the next, in the plasma's radii.
    pub spacing: f32,
}

/// The most plasmas the catalogue names.
pub const MOST_PLASMAS: usize = 8;

impl Plasma {
    fn check(&self) -> Result<(), &'static str> {
        for g in [&self.core, &self.envelope, &self.corona] {
            if !(g.falloff > 0.0 && g.tail > 0.0 && g.nose > 0.0 && g.nits >= 0.0) {
                return Err("a glow's `falloff`, `tail` and `nose` are above 0");
            }
        }
        if self.filaments.count > 4 || self.filaments.width <= 0.0 {
            return Err("up to 4 filaments, their `width` above 0");
        }
        if self.diamonds.bright < 0.0 || (self.diamonds.bright > 0.0 && self.diamonds.spacing <= 0.0) {
            return Err("its `diamonds`: `bright` is not below 0 and `spacing` is above it");
        }
        if self.head_length <= 0.0 || self.wake < 0.0 {
            return Err("`head_length` is above 0 and `wake` not below it");
        }
        if !(self.light.intensity >= 0.0 && self.light.range > 0.0) {
            return Err("its `light`'s `intensity` is not below 0 and its `range` is above it");
        }
        Ok(())
    }
}

/// A layer of a beam: its light goes with `exp(-r² / 2 radius²)`, `radius` in the
/// beam's own (half its ribbon's width). BT.709 and cd/m².
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sheet {
    pub color: [f32; 3],
    pub nits: f32,
    pub radius: f32,
}

/// The line a beam is about: straight, and nearly steady.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Core {
    pub color: [f32; 3],
    pub nits: f32,
    pub radius: f32,
    /// How much its brightness and its width stir.
    pub stir: f32,
}

/// The plasma round the core: coloured by how dense it is, from `cold` through its
/// own colour to `hot`.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sheath {
    pub cold: [f32; 3],
    /// Without it, the weapon's.
    pub color: Option<[f32; 3]>,
    pub hot: [f32; 3],
    pub nits: f32,
    pub radius: f32,
    /// Waves of its noise a radius along it, and across.
    pub along: f32,
    pub across: f32,
    /// How much of it the noise takes and gives; how far the noise is itself
    /// displaced (radii), and the waves of that, of its own.
    pub amount: f32,
    pub warp: f32,
    pub warp_waves: f32,
    /// Metres a second to the target.
    pub flow: f32,
}

/// Broad swells that run to the target.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Waves {
    /// Metres.
    pub length: f32,
    /// Metres a second.
    pub speed: f32,
    /// How much they widen it, and brighten it.
    pub widen: f32,
    pub brighten: f32,
    /// How uneven they are, 0 to 1.
    pub uneven: f32,
}

/// Short bright packets that run to the target: one each `spacing` metres or so.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Packets {
    pub spacing: f32,
    pub length: f32,
    pub speed: f32,
    /// 0: none.
    pub bright: f32,
}

/// What goes round it, torn and uneven.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Corona {
    pub color: [f32; 3],
    pub nits: f32,
    pub radius: f32,
    /// How torn, 0 to 1.
    pub torn: f32,
}

/// Short arcs that leave the sheath and come back.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Arcs {
    /// 0: none; at most 4.
    pub count: u32,
    pub nits: f32,
    /// Radii out, and seconds.
    pub reach: f32,
    pub life: f32,
}

/// What is brighter at the muzzle and where it burns, over `length` metres.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Ends {
    pub muzzle: f32,
    pub impact: f32,
    pub length: f32,
}

/// How it comes on and goes off, seconds; `flash` is how much brighter it starts.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Life {
    pub ignite: f32,
    pub flash: f32,
    pub settle: f32,
    pub shutdown: f32,
    /// The corona is gone last.
    pub residual: f32,
}

/// What a beam that turns leaves behind it: a blur of the last `exposure` seconds, at
/// most `extent` metres of it, and a `trail` of as many seconds (0: none).
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sweep {
    pub exposure: f32,
    pub extent: f32,
    pub blur: f32,
    pub trail: f32,
    pub trail_bright: f32,
}

/// The light along it: candela, and metres.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Lit {
    pub intensity: f32,
    pub range: f32,
    /// How much the waves stir it.
    pub stir: f32,
}

/// A beam, as `rays.frag` draws it.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BeamLook {
    pub core: Core,
    pub sheath: Sheath,
    pub waves: Waves,
    pub packets: Packets,
    pub corona: Corona,
    /// The air about it.
    pub halo: Sheet,
    /// Radii are its own; `breakup` is how much of them is torn.
    pub filaments: Filaments,
    pub arcs: Arcs,
    pub ends: Ends,
    /// How much of what is behind it the sheath hides.
    pub cover: f32,
    pub bloom: f32,
    pub life: Life,
    pub sweep: Sweep,
    pub light: Lit,
}

/// The beams that stay on: the sim names no look for them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Steady {
    pub look: u8,
    pub width: f32,
    pub color: [f32; 3],
    pub bursts: Bursts,
}

impl Default for Steady {
    fn default() -> Self {
        Self {
            look: 0,
            width: 1.0,
            color: LINE_COLOR,
            bursts: Bursts::default(),
        }
    }
}

/// The most beams' looks the catalogue names.
pub const MOST_LOOKS: usize = 8;

impl BeamLook {
    fn check(&self) -> Result<(), &'static str> {
        let above = [
            self.core.radius,
            self.sheath.radius,
            self.corona.radius,
            self.halo.radius,
            self.waves.length,
            self.packets.spacing,
            self.packets.length,
            self.filaments.width,
            self.arcs.life,
            self.ends.length,
            self.life.ignite,
            self.life.settle,
            self.life.shutdown,
            self.life.residual,
        ];
        if above.iter().any(|&v| v.is_nan() || v <= 0.0) {
            return Err("radii, lengths, widths and times are above 0");
        }
        if self.filaments.count > 4 || self.arcs.count > 4 {
            return Err("up to 4 filaments and 4 arcs");
        }
        Ok(())
    }
}

/// The surfaces a burst's parts show on ([`Burst`]): what the shot met.
pub mod met {
    pub const GROUND: u8 = 1;
    pub const UNIT: u8 = 2;
    pub const WATER: u8 = 4;
    pub const ALL: u8 = GROUND | UNIT | WATER;
}

/// A ball of plasma that gushes from a gun or off what a shot burns
/// (`flares.frag`). Its radii are of the burst's own radius; BT.709 and cd/m².
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Flare {
    /// Its radius as it starts and as it ends, in half widths of the beam.
    pub radius: [f32; 2],
    /// How much longer than wide it is, along the shot or off the surface.
    pub stretch: f32,
    /// How long it lasts (a shot's), and how fast it cools over that.
    pub life: f32,
    pub cooling: f32,
    /// The hot spot in it: how wide, and how long it stays (a shot's).
    pub core: Sheet,
    pub core_life: f32,
    /// The plasma by how dense it is; without a `color`, the weapon's.
    pub cold: [f32; 3],
    pub color: Option<[f32; 3]>,
    pub hot: [f32; 3],
    pub nits: f32,
    /// Waves of its noise a radius, how much of it they take, how far they are
    /// displaced (radii) and how fast it all gushes out (radii a second).
    pub waves: f32,
    pub amount: f32,
    pub warp: f32,
    pub flow: f32,
    /// How far its tongues reach out, of its radius, and how fast they change.
    pub lobes: f32,
    pub lobes_speed: f32,
    /// What burns of the target in it: its colour, and how much of the plasma
    /// it is, 0 to 1.
    pub ember: [f32; 3],
    pub ember_share: f32,
    /// The glow round it.
    pub corona: Sheet,
    /// Short arcs that leave it and come back; their `reach` in its radii.
    pub arcs: Arcs,
    pub cover: f32,
    pub bloom: f32,
    /// How much of its size and brightness stays while a beam is on.
    pub steady: [f32; 2],
    /// Candela at its brightest, metres, and how much of it is the ember's.
    pub light: f32,
    pub light_range: f32,
    pub light_ember: f32,
}

/// Which switch a spark is under.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SparkPart {
    /// Shreds of the weapon's plasma.
    Fragments,
    Fine,
    Molten,
    Streaks,
}

/// A kind of spark (`sparks.vert`): where it is follows from its age alone.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Spark {
    pub part: SparkPart,
    /// As it leaves, half way and as it dies; BT.709, with cd/m².
    pub colors: [[f32; 3]; 3],
    pub nits: [f32; 3],
    /// Half its width, metres, the least and the most: most are small.
    pub size: [f32; 2],
    pub speed: [f32; 2],
    pub life: [f32; 2],
    pub gravity: f32,
    pub drag: f32,
    /// It is drawn as long as it went in so many seconds.
    pub exposure: f32,
    /// How uneven its outline is, 0 to 1.
    pub ragged: f32,
    /// It comes to rest on the ground.
    pub lands: bool,
    /// How many go every way off the surface, close to its normal (or along
    /// the shot), along the surface, and the way the shot bounces.
    pub ways: [f32; 4],
}

/// Sparks of a burst: how many at once, and a second while a beam is on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spray {
    pub spark: u8,
    pub count: f32,
    pub rate: f32,
    /// [`met`] bits.
    pub on: u8,
}

/// Particles of a burst (vapour, dust): as [`Spray`], of a particle kind.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vapor {
    pub kind: u32,
    pub count: f32,
    pub rate: f32,
    pub scale: f32,
    pub on: u8,
}

/// What it leaves burnt on the ground.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Heat {
    /// Metres.
    pub radius: f32,
    /// How hot one shot makes it, 0 to 1, and a second of a beam.
    pub shot: f32,
    pub rate: f32,
    /// Seconds it takes to cool, and the mark to go.
    pub cools: f32,
    pub stays: f32,
}

/// What happens at one end of a shot or a beam.
#[derive(Clone, Debug, PartialEq)]
pub struct Burst {
    pub flare: Flare,
    pub sprays: Vec<Spray>,
    pub vapors: Vec<Vapor>,
    pub heat: Option<Heat>,
}

/// The most kinds of particles the catalogue has, those its layers make of
/// their own among them (the size of the GPU's table).
pub const MOST_KINDS: usize = 512;
/// The most bursts and kinds of spark the catalogue names.
pub const MOST_BURSTS: usize = 16;
pub const MOST_SPARKS: usize = 24;

impl Flare {
    fn check(&self) -> Result<(), &'static str> {
        let above = [
            self.radius[0],
            self.radius[1],
            self.stretch,
            self.life,
            self.core.radius,
            self.core_life,
            self.corona.radius,
            self.waves,
            self.arcs.life,
            self.light_range,
        ];
        if above.iter().any(|&v| v.is_nan() || v <= 0.0) {
            return Err("a flare's radii, waves and times are above 0");
        }
        if self.arcs.count > 4 {
            return Err("up to 4 arcs");
        }
        Ok(())
    }
}

impl Spark {
    fn check(&self) -> Result<(), &'static str> {
        let above = [self.size[0], self.life[0], self.exposure, self.drag];
        if above.iter().any(|&v| v.is_nan() || v <= 0.0) || self.ways.iter().sum::<f32>() <= 0.0 {
            return Err("a spark's `size`, `life`, `drag` and `exposure` are above 0, and some of its `ways`");
        }
        Ok(())
    }
}

/// What a shot leaves at its two ends, of [`Catalogue::bursts`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Bursts {
    pub muzzle: Option<u8>,
    pub impact: Option<u8>,
}

/// `over`'s fields laid over `base`'s, to any depth.
fn lay(base: &mut serde_json::Value, over: serde_json::Value) {
    use serde_json::Value::Object;
    match (base, over) {
        (Object(base), Object(over)) => {
            for (k, v) in over {
                lay(base.entry(k).or_insert(serde_json::Value::Null), v);
            }
        }
        (base, over) => *base = over,
    }
}

/// The look (or the burst) `name`, of those `get` finds: with `"like": "other"`, that one's
/// but for what it has itself.
pub(crate) fn look<'a>(
    get: &impl Fn(&str) -> Option<&'a serde_json::Value>,
    name: &str,
    depth: u32,
) -> Result<serde_json::Value, String> {
    let mut own = get(name).cloned().ok_or_else(|| format!("no `{name}`"))?;
    let like = own.as_object_mut().and_then(|o| o.remove("like"));
    let Some(like) = like else { return Ok(own) };
    let like = like.as_str().filter(|_| depth < 8).ok_or("`like` names another")?;
    let mut base = look(get, like, depth + 1)?;
    lay(&mut base, own);
    Ok(base)
}

/// How a shot's line looks: `width` times as wide as a beam that stays on,
/// with a glow of `color` (BT.709).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Line {
    pub width: f32,
    pub color: [f32; 3],
    pub shows: Shows,
    pub bursts: Bursts,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shows {
    /// All of it at once, fading over `life` seconds.
    /// Its look is of [`Catalogue::looks`].
    Flash { life: f32, look: u8 },
    /// A bolt `length` metres long that flies along it at `speed` metres a
    /// second.
    /// Its plasma is of [`Catalogue::plasmas`].
    Bolt { speed: f32, length: f32, plasma: u8 },
}

/// Flames on a joint of a unit (`fires.frag`), for as long as the effect is held.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fire {
    /// Half as wide as its foot, and how high it burns, metres.
    pub width: f32,
    pub height: f32,
    /// How far round it the armour is burnt, metres, and glows (0: not).
    pub wound: f32,
    pub glow: f32,
    /// The light it gives: candela, how far it reaches (metres).
    pub light: f32,
    pub range: f32,
    /// What is there: flames, or a wound in a living thing.
    #[serde(default)]
    pub look: FireLook,
    /// The light it gives and, in a wound, the flesh (BT.709). Flames look the
    /// same whatever it is.
    #[serde(default = "flames")]
    pub tint: [f32; 3],
}

fn flames() -> [f32; 3] {
    [1.0, 0.36, 0.08]
}

/// The looks of [`Fire`], as `fires.frag` counts them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FireLook {
    /// Flames over burnt armour.
    #[default]
    Fire,
    /// Torn hide, wet flesh and the blood that runs from it.
    Flesh,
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
    /// burst; infinite: until its script lets go of it).
    pub rate: f32,
    pub duration: f32,
    /// [`surface`] bits it shows on.
    pub on: u8,
    /// At the effect's `from` entity, wherever it is now.
    pub follow: bool,
    /// Spread from the effect's `from` entity to its `to` (a beam).
    pub along: bool,
    /// Where and when the effect's first line ([`Effect::arrival`]) arrives, if
    /// its shot met something.
    pub arrives: bool,
    /// An emitter's particles come at uneven times, `rate` a second on the whole.
    pub uneven: bool,
    /// Its particles fly there, where the effect has a way (else up), within the
    /// `cone`: degrees off it, the least and the most. `None`: every way, drawn
    /// there by their `up`.
    pub aim: Aim,
    pub cone: Option<[f32; 2]>,
    /// Its lengths are metres: the effect's scale does not count (a piece's),
    /// but for how much more or less it is than what it is `sized_for`.
    pub metres: bool,
    pub sized_for: Option<f32>,
    /// Which of the effect's layers in the file it is, or is of.
    pub row: u16,
}

impl Layer {
    /// The scale it has in an effect that the sim gives `scale`, without its own.
    pub fn of(&self, scale: f32) -> f32 {
        match (self.metres, self.sized_for) {
            (false, _) => scale,
            (true, None) => 1.0,
            (true, Some(usual)) => scale / usual,
        }
    }

    /// Whether it goes on for as long as a script holds its effect.
    pub fn is_endless(&self) -> bool {
        self.duration.is_infinite() || matches!(self.kind, LayerKind::Fire(_) | LayerKind::Engine)
    }

    /// It, `times` as large.
    fn sized(self, times: f32) -> Self {
        let kind = match self.kind {
            LayerKind::Scar(size) => LayerKind::Scar(size * times),
            LayerKind::Blast(size) => LayerKind::Blast(size * times),
            kind => kind,
        };
        Self {
            kind,
            scale: self.scale * times,
            y: self.y.map(|y| y * times),
            ..self
        }
    }
}

fn engine(f: &FileSpec, model: &str, e: &EngineSpec) -> Result<Engine, String> {
    let above = |v: f32| v.is_finite() && v > 0.0;
    let plasma = f.plasmas.keys().position(|n| *n == e.plasma);
    let plasma = plasma.ok_or_else(|| format!("no plasma `{}`", e.plasma))? as u8;
    if !e
        .length
        .into_iter()
        .chain(e.nozzles.iter().map(|n| n.radius))
        .all(above)
    {
        return Err("its `length`s and its nozzles' `radius` are above 0".into());
    }
    if !e.bright.iter().all(|b| (0.0..=10.0).contains(b)) {
        return Err("`bright` is 0 to 10".into());
    }
    Ok(Engine {
        model: ae_sdk::abi::name_id(model),
        plasma,
        color: e.color,
        length: e.length,
        bright: e.bright,
        nozzles: e.nozzles.clone(),
    })
}

/// What the file calls one of an effect's layers, and the piece it is.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Named {
    pub name: Option<String>,
    pub piece: Option<String>,
}

fn named(layers: &[serde_json::Value]) -> Vec<Named> {
    let text = |l: &serde_json::Value, key: &str| Some(l.get(key)?.as_str()?.to_owned());
    let of = |l| Named {
        name: text(l, "name"),
        piece: text(l, "piece"),
    };
    layers.iter().map(of).collect()
}

/// What a gun's shot looks like while it flies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Flies {
    /// The bolt of that effect ([`Effect::bolt_line`]).
    Bolt(u32),
    /// That one of [`Catalogue::shots`].
    Model(u32),
}

/// A shot drawn as a model (`models/shots/<model>`), its front the way it
/// flies.
#[derive(Clone, Debug, PartialEq)]
pub struct ShotModel {
    pub name: String,
    /// The model's name as an id (`ae_abi::name_id`).
    pub model: u64,
    /// Of the model's own metres.
    pub scale: f32,
    /// How far the nose is in front of the model's origin, metres as drawn. The
    /// nose is where the sim has the shot.
    pub nose: f32,
    /// From the nose to the tail, metres as drawn.
    pub length: f32,
    pub exhaust: Option<Exhaust>,
}

/// What burns at a shot's tail.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Exhaust {
    /// The particle kinds.
    pub flame: u32,
    pub smoke: u32,
    /// Its light's colour, BT.709.
    pub color: [f32; 3],
    pub light: ShotLight,
}

/// An aircraft's engine: a plasma behind each of its nozzles, as long and as bright
/// as the engine runs hard.
#[derive(Clone, Debug, PartialEq)]
pub struct Engine {
    /// The model that has it, by its name as an id (`ae_abi::name_id`).
    pub model: u64,
    /// Of [`Catalogue::plasmas`], and what it takes for the bolt's colour (BT.709).
    pub plasma: u8,
    pub color: [f32; 3],
    /// How long it burns, in its nozzle's radii, and how bright, of 1: with the
    /// engine idle and at its most.
    pub length: [f32; 2],
    pub bright: [f32; 2],
    pub nozzles: Vec<Nozzle>,
}

/// Where a plume leaves, in the aircraft's body radii.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Nozzle {
    /// From its middle: ahead, up, to its right.
    pub at: [f32; 3],
    pub radius: f32,
}

/// What an effect's name starts with that is a piece of the file.
pub const PIECE: &str = "piece:";

/// An effect: its name, how long it lasts (seconds; the sim's), its layers.
#[derive(Clone, Debug, PartialEq)]
pub struct Effect {
    pub name: String,
    pub life: f32,
    /// The effect whose sounds it has, where that is another.
    pub sounds: Option<String>,
    /// Of a gun's: what its shot is while it flies.
    pub flies: Option<Flies>,
    pub layers: Vec<Layer>,
    /// By [`Layer::row`].
    pub rows: Vec<Named>,
}

impl Effect {
    /// Its first bolt: the line, how long it is and its plasma.
    pub fn bolt_line(&self) -> Option<(Line, f32, u8)> {
        self.layers.iter().find_map(|l| match l.kind {
            LayerKind::Line(line) => match line.shows {
                Shows::Bolt { length, plasma, .. } => Some((line, length, plasma)),
                Shows::Flash { .. } => None,
            },
            _ => None,
        })
    }

    /// How fast its first line gets where it goes, metres a second: a flash is
    /// there at once.
    pub fn arrival(&self) -> Option<f32> {
        self.layers.iter().find_map(|l| match l.kind {
            LayerKind::Line(line) => Some(match line.shows {
                Shows::Flash { .. } => f32::INFINITY,
                Shows::Bolt { speed, .. } => speed,
            }),
            _ => None,
        })
    }

    /// The speed of its first bolt, metres a second.
    pub fn bolt(&self) -> Option<f32> {
        self.layers.iter().find_map(|l| match l.kind {
            LayerKind::Line(Line {
                shows: Shows::Bolt { speed, .. },
                ..
            }) => Some(speed),
            _ => None,
        })
    }
}

/// The parsed file.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Catalogue {
    /// The named kinds, then the ones layers make of them for themselves,
    /// each with the name of the one it is of.
    pub kinds: Vec<EffectDef>,
    pub kind_names: Vec<String>,
    pub plasmas: Vec<Plasma>,
    pub looks: Vec<BeamLook>,
    pub look_names: Vec<String>,
    pub steady: Steady,
    pub sparks: Vec<Spark>,
    pub spark_names: Vec<String>,
    pub bursts: Vec<Burst>,
    pub burst_names: Vec<String>,
    pub effects: Vec<Effect>,
    /// By name.
    pub shots: Vec<ShotModel>,
    pub engines: Vec<Engine>,
}

#[derive(Deserialize)]
struct FileSpec {
    /// [`KindSpec`]s, whole: a layer may start from one.
    particles: Vec<serde_json::Value>,
    #[serde(default)]
    curves: Curves,
    #[serde(default)]
    plasmas: std::collections::BTreeMap<String, Plasma>,
    #[serde(default)]
    beams: std::collections::BTreeMap<String, serde_json::Value>,
    steady: Option<SteadySpec>,
    #[serde(default)]
    sparks: std::collections::BTreeMap<String, Spark>,
    #[serde(default)]
    bursts: std::collections::BTreeMap<String, serde_json::Value>,
    /// Layers by the piece's name.
    #[serde(default)]
    pieces: std::collections::BTreeMap<String, PieceSpec>,
    #[serde(default)]
    shots: std::collections::BTreeMap<String, ShotSpec>,
    /// By the aircraft's model.
    #[serde(default)]
    engines: std::collections::BTreeMap<String, EngineSpec>,
    effects: Vec<EffectSpec>,
}

fn one() -> f32 {
    1.0
}

/// A [`ShotModel`].
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ShotSpec {
    model: String,
    #[serde(default = "one")]
    scale: f32,
    #[serde(default)]
    nose: f32,
    length: f32,
    exhaust: Option<ExhaustSpec>,
}

/// An [`Exhaust`], its particles by name.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ExhaustSpec {
    flame: String,
    smoke: String,
    color: [f32; 3],
    light: ShotLight,
}

/// An [`Engine`], its plasma by name.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EngineSpec {
    plasma: String,
    color: [f32; 3],
    length: [f32; 2],
    bright: [f32; 2],
    nozzles: Vec<Nozzle>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PieceSpec {
    layers: Vec<serde_json::Value>,
}

/// What a layer with a picture and no kind has where it does not say.
pub fn blank() -> &'static serde_json::Value {
    static BLANK: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();
    BLANK.get_or_init(|| {
        serde_json::json!({
            "name": "picture", "gamut": "bt709",
            "color_start": [1.0, 1.0, 1.0, 1.0], "color_end": [1.0, 1.0, 1.0, 0.0],
            "size": [1.0, 1.0], "life": [0.5, 0.5], "speed": [0.0, 0.0], "up": 0.0, "spread": 0.0,
            "gravity": 0.0, "drag": 0.0, "emissive": true, "emission": [10000.0, 1000.0], "cover": 0.0,
            "fade_in": 0.0, "facing": "any", "spin": [0.0, 0.0], "size_vary": 0.0, "bright_vary": 0.0,
        })
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BurstSpec {
    flare: Flare,
    #[serde(default)]
    sprays: Vec<SpraySpec>,
    #[serde(default)]
    vapors: Vec<SpraySpec>,
    heat: Option<Heat>,
}

/// `of` names a spark or a particle kind.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SpraySpec {
    of: String,
    #[serde(default)]
    count: f32,
    #[serde(default)]
    rate: f32,
    scale: Option<f32>,
    on: Option<Vec<String>>,
}

fn met_bits(on: &Option<Vec<String>>) -> Result<u8, String> {
    let Some(names) = on else { return Ok(met::ALL) };
    names.iter().try_fold(0, |bits, n| {
        Ok(bits
            | match n.as_str() {
                "ground" => met::GROUND,
                "unit" => met::UNIT,
                "water" => met::WATER,
                other => return Err(format!("a burst on `{other}`")),
            })
    })
}

/// What a kind says of its particles (all of [`KindSpec`] but its name), and
/// a layer may say of its own.
pub const LOOK_KEYS: [&str; 34] = [
    "picture",
    "gamut",
    "color_start",
    "color_end",
    "size",
    "life",
    "speed",
    "up",
    "spread",
    "gravity",
    "drag",
    "emissive",
    "emission",
    "cover",
    "fade_in",
    "shape",
    "light",
    "color_curve",
    "opacity_curve",
    "size_curve",
    "emission_curve",
    "facing",
    "spin",
    "size_vary",
    "bright_vary",
    "heat",
    "wear",
    "relief",
    "flames",
    "flame_size",
    "flame_rise",
    "flame_fine",
    "flames_stay",
    "flames_thrown",
];

/// `flame_size` where a layer does not say.
pub const FLAME_SIZE: f64 = 0.4;

fn flame_size() -> f32 {
    FLAME_SIZE as f32
}

/// `flame_fine` where a layer does not say.
pub const FLAME_FINE: f64 = 0.5;

fn flame_fine() -> f32 {
    FLAME_FINE as f32
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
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
    #[serde(default)]
    shape: Shape,
    picture: Option<String>,
    #[serde(default)]
    facing: Facing,
    #[serde(default)]
    spin: [f32; 2],
    size_vary: Option<f32>,
    bright_vary: Option<f32>,
    #[serde(default)]
    heat: f32,
    #[serde(default)]
    wear: f32,
    #[serde(default)]
    relief: f32,
    #[serde(default)]
    flames: f32,
    #[serde(default = "flame_size")]
    flame_size: f32,
    #[serde(default)]
    flame_rise: f32,
    #[serde(default = "flame_fine")]
    flame_fine: f32,
    #[serde(default)]
    flames_stay: bool,
    #[serde(default)]
    flames_thrown: bool,
    light: Option<LightSpec>,
    color_curve: Option<serde_json::Value>,
    opacity_curve: Option<serde_json::Value>,
    size_curve: Option<serde_json::Value>,
    emission_curve: Option<serde_json::Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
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
    #[serde(default)]
    held: bool,
    sounds: Option<String>,
    flies: Option<String>,
    /// [`LayerSpec`]s, a kind's values among them.
    layers: Vec<serde_json::Value>,
}

impl KindSpec {
    fn def(&self, named: &Curves) -> Result<EffectDef, String> {
        let mut curves = [Curve::default(); 4];
        let all = [
            &self.color_curve,
            &self.opacity_curve,
            &self.size_curve,
            &self.emission_curve,
        ];
        for ((curve, key), v) in curves.iter_mut().zip(CURVE_KEYS).zip(all) {
            if let Some(v) = v {
                *curve = Curve::read(v, named).map_err(|e| format!("`{key}`: {e}"))?;
            }
        }
        let gamut = match self.gamut.as_str() {
            "bt709" => Gamut::Bt709,
            "p3" => Gamut::P3,
            "bt2020" => Gamut::Bt2020,
            g => return Err(format!("gamut `{g}`")),
        };
        let drawn = |name: &str| DRAWN.iter().find(|d| d.0 == name).map(|d| d.1);
        let (picture, versions, shape) = match &self.picture {
            None => (0, 1, self.shape),
            Some(_) if self.shape != Shape::Puff => return Err("a `picture` or a `shape`, not both".into()),
            Some(name) if let Some(shape) = drawn(name) => (0, 1, shape),
            Some(name) => match pictures().iter().find(|p| p.name == *name) {
                Some(p) => (p.first + 1, p.versions, Shape::Puff),
                None => {
                    let all: Vec<_> = DRAWN
                        .iter()
                        .map(|d| d.0)
                        .chain(pictures().iter().map(|p| &*p.name))
                        .collect();
                    return Err(format!("no picture `{name}`: it has {}", all.join(", ")));
                }
            },
        };
        for (key, v) in [("size_vary", self.size_vary), ("bright_vary", self.bright_vary)] {
            if v.is_some_and(|v| !(0.0..=1.0).contains(&v)) {
                return Err(format!("`{key}` is a share, 0 to 1"));
            }
        }
        for (key, v) in [("heat", self.heat), ("wear", self.wear), ("relief", self.relief)] {
            if !(0.0..=1.0).contains(&v) {
                return Err(format!("`{key}` is a share, 0 to 1"));
            }
            // (A soft puff's flames wear too.)
            if v > 0.0 && picture == 0 && key != "wear" {
                return Err(format!("`{key}` is of a picture of the content's"));
            }
        }
        if !(0.0..=1.0).contains(&self.flames) {
            return Err("`flames` is a share, 0 to 1".into());
        }
        if self.flames > 0.0 && (picture != 0 || shape != Shape::Puff) {
            return Err("`flames` are of a soft puff, of no picture".into());
        }
        if self.flames_thrown && self.flames_stay {
            return Err("`flames_thrown` or `flames_stay`, not both".into());
        }
        Ok(EffectDef {
            gamut,
            color_start: self.color_start,
            color_end: self.color_end,
            size: self.size,
            life: self.life,
            speed: self.speed,
            up: self.up,
            spread: self.spread,
            gravity: self.gravity,
            drag: self.drag,
            emissive: self.emissive,
            emission: self.emission,
            cover: self.cover,
            fade_in: self.fade_in,
            shape,
            picture,
            versions,
            facing: self.facing,
            spin: self.spin,
            size_vary: self.size_vary,
            bright_vary: self.bright_vary,
            heat: self.heat,
            wear: self.wear,
            relief: self.relief,
            flames: self.flames,
            flame_size: self.flame_size.clamp(0.0625, 4.0),
            flame_rise: self.flame_rise.clamp(0.0, 20.0),
            flame_fine: self.flame_fine.clamp(0.0, 1.0),
            flames_stay: self.flames_stay,
            flames_thrown: self.flames_thrown,
            light: self.light.as_ref().map(|l| EffectLight {
                color: l.color,
                intensity: l.intensity,
                range: l.range,
                size: l.size,
                height: l.height,
                life: l.life,
                flicker: l.flicker,
            }),
            curves,
        })
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SteadySpec {
    beam: String,
    width: f32,
    color: Option<[f32; 3]>,
    muzzle: Option<String>,
    impact: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LineSpec {
    width: f32,
    life: Option<f32>,
    speed: Option<f32>,
    length: Option<f32>,
    color: Option<[f32; 3]>,
    plasma: Option<String>,
    beam: Option<String>,
    muzzle: Option<String>,
    impact: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LayerSpec {
    /// What the editor calls it ([`Named`]).
    #[serde(default, rename = "name")]
    _name: Option<String>,
    particles: Option<String>,
    scar: Option<f32>,
    blast: Option<f32>,
    stain: Option<Stain>,
    line: Option<LineSpec>,
    fire: Option<Fire>,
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
    duration: Option<f32>,
    on: Option<Vec<String>>,
    #[serde(default)]
    follow: bool,
    #[serde(default)]
    along: bool,
    #[serde(default)]
    arrives: bool,
    #[serde(default)]
    uneven: bool,
    #[serde(default)]
    burns: bool,
    #[serde(default)]
    engine: bool,
    aim: Option<Aim>,
    cone: Option<[f32; 2]>,
}

/// A piece as a layer of an effect.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PieceUse {
    piece: String,
    #[serde(default)]
    delay: f32,
    #[serde(default = "whole")]
    scale: f32,
    /// [`Layer::sized_for`].
    sized_for: Option<f32>,
    /// XORed into its layers' seeds: the same piece twice is not the same twice.
    #[serde(default)]
    seed: u32,
    on: Option<Vec<String>>,
}

fn whole() -> f32 {
    1.0
}

/// The bursts of those names, at the gun and where a line hits.
type BurstsOf<'a> = &'a dyn Fn(&Option<String>, &Option<String>) -> Result<Bursts, String>;

fn surfaces(on: &Option<Vec<String>>) -> Result<u8, String> {
    let Some(names) = on else { return Ok(surface::ALL) };
    names.iter().try_fold(0, |bits, n| {
        Ok(bits
            | match n.as_str() {
                "ground" => surface::GROUND,
                "water" => surface::WATER,
                "underwater" => surface::UNDERWATER,
                "air" => surface::AIR,
                other => return Err(format!("surface `{other}`")),
            })
    })
}

type Object = serde_json::Map<String, serde_json::Value>;

/// A layer of the file, and the values it has of a kind's ([`LOOK_KEYS`]).
fn parted(layer: &serde_json::Value) -> Result<(LayerSpec, Object), String> {
    let mut rest = layer.clone();
    let mut own = Object::new();
    if let Some(rest) = rest.as_object_mut() {
        own.extend(LOOK_KEYS.iter().filter_map(|k| rest.remove_entry(*k)));
    }
    let layer = LayerSpec::deserialize(&rest).map_err(|e| e.to_string())?;
    Ok((layer, own))
}

impl Catalogue {
    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        Self::of(serde_json::from_slice(bytes).map_err(|e| format!("{FILE}: {e}"))?)
    }

    /// As [`Self::parse`], of the file already read.
    pub fn read(file: &serde_json::Value) -> Result<Self, String> {
        Self::of(FileSpec::deserialize(file).map_err(|e| format!("{FILE}: {e}"))?)
    }

    fn of(f: FileSpec) -> Result<Self, String> {
        let mut c = Catalogue::default();
        for (name, points) in &f.curves {
            Curve::read(points, &Curves::new()).map_err(|e| format!("{FILE}: curve `{name}`: {e}"))?;
        }
        for k in &f.particles {
            let name = k["name"].as_str().unwrap_or("?");
            let at = |e: String| format!("{FILE}: particles `{name}`: {e}");
            let k = KindSpec::deserialize(k).map_err(|e| at(e.to_string()))?;
            c.kinds.push(k.def(&f.curves).map_err(at)?);
            c.kind_names.push(k.name);
        }
        if f.plasmas.len() > MOST_PLASMAS {
            return Err(format!("{FILE}: more than {MOST_PLASMAS} plasmas"));
        }
        for (name, p) in &f.plasmas {
            p.check().map_err(|e| format!("{FILE}: plasma `{name}`: {e}"))?;
            c.plasmas.push(*p);
        }
        if f.beams.len() > MOST_LOOKS {
            return Err(format!("{FILE}: more than {MOST_LOOKS} beams"));
        }
        for name in f.beams.keys() {
            let at = |e: String| format!("{FILE}: beam `{name}`: {e}");
            let look = look(&|n| f.beams.get(n), name, 0).map_err(at)?;
            let look: BeamLook = serde_json::from_value(look).map_err(|e| at(e.to_string()))?;
            look.check().map_err(|e| at(e.into()))?;
            c.looks.push(look);
            c.look_names.push(name.clone());
        }
        if f.sparks.len() > MOST_SPARKS || f.bursts.len() > MOST_BURSTS {
            return Err(format!(
                "{FILE}: more than {MOST_SPARKS} sparks or {MOST_BURSTS} bursts"
            ));
        }
        for (name, s) in &f.sparks {
            s.check().map_err(|e| format!("{FILE}: spark `{name}`: {e}"))?;
            c.sparks.push(*s);
            c.spark_names.push(name.clone());
        }
        for name in f.bursts.keys() {
            let at = |e: String| format!("{FILE}: burst `{name}`: {e}");
            let b = look(&|n| f.bursts.get(n), name, 0).map_err(at)?;
            let b: BurstSpec = serde_json::from_value(b).map_err(|e| at(e.to_string()))?;
            b.flare.check().map_err(|e| at(e.into()))?;
            let mut burst = Burst {
                flare: b.flare,
                sprays: Vec::new(),
                vapors: Vec::new(),
                heat: b.heat,
            };
            for s in &b.sprays {
                let spark = f.sparks.keys().position(|n| *n == s.of);
                burst.sprays.push(Spray {
                    spark: spark.ok_or_else(|| at(format!("no spark `{}`", s.of)))? as u8,
                    count: s.count,
                    rate: s.rate,
                    on: met_bits(&s.on).map_err(at)?,
                });
            }
            for s in &b.vapors {
                burst.vapors.push(Vapor {
                    kind: c
                        .kind(&s.of)
                        .ok_or_else(|| at(format!("no particle kind `{}`", s.of)))?,
                    count: s.count,
                    rate: s.rate,
                    scale: s.scale.unwrap_or(1.0),
                    on: met_bits(&s.on).map_err(at)?,
                });
            }
            c.bursts.push(burst);
            c.burst_names.push(name.clone());
        }
        let names = c.burst_names.clone();
        let ends = |muzzle: &Option<String>, impact: &Option<String>| -> Result<Bursts, String> {
            let of = |n: &Option<String>| match n {
                None => Ok(None),
                Some(n) => match names.iter().position(|b| b == n) {
                    Some(k) => Ok(Some(k as u8)),
                    None => Err(format!("{FILE}: no burst `{n}`")),
                },
            };
            Ok(Bursts {
                muzzle: of(muzzle)?,
                impact: of(impact)?,
            })
        };
        if let Some(s) = &f.steady {
            c.steady = Steady {
                bursts: ends(&s.muzzle, &s.impact)?,
                look: c.look(&s.beam).ok_or_else(|| format!("{FILE}: no beam `{}`", s.beam))?,
                width: s.width,
                color: s.color.unwrap_or(LINE_COLOR),
            };
        }
        let mut pieces = std::collections::BTreeMap::new();
        for (name, p) in &f.pieces {
            let mut layers = Vec::new();
            for (n, l) in p.layers.iter().enumerate() {
                let at = |e: String| format!("{FILE}: piece `{name}`, layer {}: {e}", n + 1);
                if l.get("piece").is_some() {
                    return Err(at("a piece has no pieces".into()));
                }
                // (Whether what has it is held, that says.)
                let layer = c.layer(&f, l, true, &ends).map_err(at)?;
                layers.push(Layer {
                    metres: true,
                    row: n as u16,
                    ..layer
                });
            }
            pieces.insert(name.as_str(), layers);
        }
        for e in &f.effects {
            let mut layers = Vec::new();
            for (n, l) in e.layers.iter().enumerate() {
                let at = |e_: String| format!("{FILE}: effect `{}`, layer {}: {e_}", e.name, n + 1);
                let row = n as u16;
                if l.get("piece").is_none() {
                    let layer = c.layer(&f, l, e.held, &ends).map_err(at)?;
                    layers.push(Layer { row, ..layer });
                    continue;
                }
                let of = PieceUse::deserialize(l).map_err(|e| at(e.to_string()))?;
                let whole = pieces.get(&*of.piece);
                let whole = whole.ok_or_else(|| at(format!("no piece `{}`", of.piece)))?;
                let on = surfaces(&of.on).map_err(at)?;
                if of.sized_for.is_some_and(|s| s.is_nan() || s <= 0.0) {
                    return Err(at("`sized_for` is above 0".into()));
                }
                if !e.held && whole.iter().any(Layer::is_endless) {
                    let name = &of.piece;
                    return Err(at(format!(
                        "the piece `{name}` never ends, and no script holds the effect"
                    )));
                }
                layers.extend(whole.iter().map(|l| Layer {
                    row,
                    sized_for: of.sized_for,
                    seed: l.seed ^ of.seed,
                    delay: l.delay + of.delay,
                    on: l.on & on,
                    ..l.sized(of.scale)
                }));
            }
            c.effects.push(Effect {
                name: e.name.clone(),
                life: e.life,
                sounds: e.sounds.clone(),
                flies: None,
                layers,
                rows: named(&e.layers),
            });
        }
        for (name, layers) in pieces {
            c.effects.push(Effect {
                name: format!("{PIECE}{name}"),
                life: 0.0,
                sounds: None,
                flies: None,
                layers,
                rows: named(&f.pieces[name].layers),
            });
        }
        for (name, s) in &f.shots {
            let shot = c.shot(name, s).map_err(|e| format!("{FILE}: shot `{name}`: {e}"))?;
            c.shots.push(shot);
        }
        for (model, e) in &f.engines {
            let engine = engine(&f, model, e).map_err(|e| format!("{FILE}: the engine of `{model}`: {e}"))?;
            c.engines.push(engine);
        }
        for (n, e) in f.effects.iter().enumerate() {
            let Some(flies) = &e.flies else { continue };
            let bolt = c
                .effect(flies)
                .filter(|&of| c.effects[of as usize].bolt_line().is_some());
            let shot = c.shots.iter().position(|s| s.name == *flies);
            c.effects[n].flies = match (bolt, shot) {
                (Some(of), None) => Some(Flies::Bolt(of)),
                (None, Some(of)) => Some(Flies::Model(of as u32)),
                (None, None) => {
                    return Err(format!(
                        "{FILE}: effect `{}`: no shot `{flies}`, and no effect of that name with a bolt",
                        e.name
                    ));
                }
                (Some(_), Some(_)) => {
                    return Err(format!(
                        "{FILE}: effect `{}`: `{flies}` is both a shot and an effect with a bolt",
                        e.name
                    ));
                }
            };
        }
        match c.kinds.len() {
            0..=MOST_KINDS => Ok(c),
            n => Err(format!(
                "{FILE}: {n} kinds of particles, those of the layers' own among them: more than {MOST_KINDS}"
            )),
        }
    }

    fn shot(&self, name: &str, s: &ShotSpec) -> Result<ShotModel, String> {
        let above = |v: f32| v.is_finite() && v > 0.0;
        if !above(s.scale) || !above(s.length) || !s.nose.is_finite() {
            return Err("`scale` and `length` are above 0".into());
        }
        let kind = |k: &String| self.kind(k).ok_or_else(|| format!("no particles `{k}`"));
        let exhaust = match &s.exhaust {
            Some(e) => {
                if !(e.light.intensity >= 0.0 && above(e.light.range)) {
                    return Err("its exhaust's `light`: `intensity` is not below 0 and `range` is above it".into());
                }
                Some(Exhaust {
                    flame: kind(&e.flame)?,
                    smoke: kind(&e.smoke)?,
                    color: e.color,
                    light: e.light,
                })
            }
            None => None,
        };
        Ok(ShotModel {
            name: name.to_owned(),
            model: ae_sdk::abi::name_id(&s.model),
            scale: s.scale,
            nose: s.nose,
            length: s.length,
            exhaust,
        })
    }

    /// The layer `l` of the file `f`, of an effect that a script holds (`held`) or
    /// not; `ends` finds the bursts at the ends of a line.
    fn layer(&mut self, f: &FileSpec, l: &serde_json::Value, held: bool, ends: BurstsOf) -> Result<Layer, String> {
        let (l, own) = parted(l)?;
        let particles = l.particles.is_some() || own.contains_key("picture");
        if !own.is_empty() && !particles {
            let named: Vec<_> = own.keys().map(|k| format!("`{k}`")).collect();
            return Err(format!("only `particles` have {}", named.join(", ")));
        }
        if (l.aim.is_some() || l.cone.is_some()) && !particles {
            return Err("only `particles` have an `aim` and a `cone`".into());
        }
        if let Some([least, most]) = l.cone
            && !(0.0 <= least && least <= most && most <= 180.0)
        {
            return Err("a `cone` is the least and the most degrees off its way, 0 to 180".into());
        }
        let kind = match (&l.particles, l.scar, l.blast, &l.line, l.fire) {
            (None, None, None, None, None) if l.burns => LayerKind::Burns,
            (None, None, None, None, None) if l.engine && held => LayerKind::Engine,
            (None, None, None, None, None) if let Some(s) = l.stain => LayerKind::Stain(s),
            (Some(p), None, None, None, None) => {
                let k = self.kind(p).ok_or_else(|| format!("no particle kind `{p}`"))?;
                let k = match own.is_empty() {
                    true => k,
                    false => self.own_kind(p, &f.particles[k as usize], own, &f.curves)?,
                };
                LayerKind::Particles(k)
            }
            (None, None, None, None, None) if own.contains_key("picture") => {
                LayerKind::Particles(self.own_kind("picture", blank(), own, &f.curves)?)
            }
            (None, Some(s), None, None, None) => LayerKind::Scar(s),
            (None, None, Some(b), None, None) => LayerKind::Blast(b),
            (None, None, None, None, Some(f)) if held && f.width > 0.0 && f.height > 0.0 => LayerKind::Fire(f),
            (None, None, None, Some(l), None) => LayerKind::Line(Line {
                width: l.width,
                color: l.color.unwrap_or(LINE_COLOR),
                bursts: ends(&l.muzzle, &l.impact)?,
                shows: match (l.life, l.speed, l.length, &l.plasma, &l.beam) {
                    (Some(life), None, None, None, Some(b)) if life > 0.0 => Shows::Flash {
                        life,
                        look: self.look(b).ok_or_else(|| format!("no beam `{b}`"))?,
                    },
                    (None, Some(speed), Some(length), Some(p), None) if speed > 0.0 && length > 0.0 => {
                        let plasma = f.plasmas.keys().position(|n| n == p);
                        let plasma = plasma.ok_or_else(|| format!("no plasma `{p}`"))? as u8;
                        Shows::Bolt { speed, length, plasma }
                    }
                    _ => {
                        return Err(
                            "a `line` has a `life` and a `beam`, or a `speed`, a `length` and a `plasma`, above 0"
                                .into(),
                        );
                    }
                },
            }),
            _ => {
                return Err("a layer has a `picture` or is one of `particles`, `scar`, `blast`, `stain`, `line` or (held) `fire` and `engine`".into());
            }
        };
        let on = surfaces(&l.on)?;
        let duration = match l.duration {
            _ if l.rate <= 0.0 => 0.0,
            Some(d) => d,
            None if held => f32::INFINITY,
            None => {
                return Err("an emitter has a `duration` when no script holds the effect (`held`)".into());
            }
        };
        Ok(Layer {
            kind,
            count: l.count,
            scaled: l.scaled,
            scale: l.scale.unwrap_or(1.0),
            seed: l.seed,
            y: l.y,
            delay: l.delay,
            rate: l.rate,
            duration,
            on,
            follow: l.follow,
            along: l.along,
            arrives: l.arrives,
            uneven: l.uneven,
            aim: l.aim.unwrap_or_default(),
            cone: l.cone,
            metres: false,
            sized_for: None,
            row: 0,
        })
    }

    /// The kind `name` (`base` in the file) but for what a layer has of its `own`.
    /// Layers that have the same share it.
    fn own_kind(&mut self, name: &str, base: &serde_json::Value, own: Object, named: &Curves) -> Result<u32, String> {
        let mut spec = base.clone();
        lay(&mut spec, own.into());
        let def = KindSpec::deserialize(&spec).map_err(|e| e.to_string())?.def(named)?;
        let same = (self.kinds.iter().zip(&self.kind_names)).position(|(d, n)| *d == def && n == name);
        Ok(same.unwrap_or_else(|| {
            self.kinds.push(def);
            self.kind_names.push(name.into());
            self.kinds.len() - 1
        }) as u32)
    }

    /// A particle kind's index by name.
    pub fn kind(&self, name: &str) -> Option<u32> {
        self.kind_names.iter().position(|n| n == name).map(|k| k as u32)
    }

    /// A beam's look by name.
    pub fn look(&self, name: &str) -> Option<u8> {
        self.look_names.iter().position(|n| n == name).map(|k| k as u8)
    }

    /// A burst's index by name.
    pub fn burst(&self, name: &str) -> Option<u8> {
        self.burst_names.iter().position(|n| n == name).map(|k| k as u8)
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
    fn a_picture_of_several_files_is_one_with_versions() {
        let files = ["a.ktx2", "b.0.ktx2", "b.1.ktx2", "b.2.ktx2", "b_dark.ktx2"];
        let all = pictures_of(&files.map(|f| format!("particles/{f}")));
        let all: Vec<_> = all.iter().map(|p| (&*p.name, p.first, p.versions)).collect();
        assert_eq!(all, [("a", 0, 1), ("b", 1, 3), ("b_dark", 4, 1)]);
    }

    #[test]
    fn the_games_file_parses_with_its_kinds_and_layers() {
        let c = game();
        // (Each layer that is a picture has a kind of its own, after the named.)
        let own = c.kind_names.iter().position(|n| n == "picture").unwrap();
        assert_eq!(own, 13);
        // Those that code or a laser's ends name.
        for kind in [
            "bubble",
            "bow_spray",
            "shell",
            "rocket_flame",
            "rocket_smoke",
            "vapor",
            "splash",
        ] {
            assert!(c.kind(kind).is_some(), "{kind}");
        }
        let hit = &c.effects[c.effect("piece:cannon_hit").unwrap() as usize];
        assert!(hit.layers.len() == hit.rows.len() && hit.layers.iter().all(|l| l.metres));
        // The shader's own pictures, and the content's.
        let looks = |name: &str| -> Vec<_> {
            let e = &c.effects[c.effect(name).unwrap() as usize];
            let kinds = e.layers.iter().filter_map(|l| match l.kind {
                LayerKind::Particles(k) => Some(&c.kinds[k as usize]),
                _ => None,
            });
            kinds.map(|k| (k.picture > 0, k.shape)).collect()
        };
        assert_eq!(looks("impact"), [(false, Shape::Puff); 2]);
        assert_eq!(looks("wound_spurt"), [(false, Shape::Splash), (false, Shape::Streak)]);
        assert!(looks("piece:cannon_hit").iter().all(|l| *l == (true, Shape::Puff)));
        let e = &c.effects[c.effect("explosion").unwrap() as usize];
        assert_eq!(e.life, 1.5);
        let LayerKind::Particles(flash) = e.layers[0].kind else {
            panic!("a flash")
        };
        assert_eq!(e.layers.last().unwrap().kind, LayerKind::Scar(1.0));
        assert_eq!(e.layers.last().unwrap().on, surface::GROUND);
        assert!(c.kinds[flash as usize].light.is_some());
        // The beams' looks, each from the one it is like.
        assert_eq!(c.looks.len(), 8);
        let of = |n: &str| c.looks[c.look(n).unwrap() as usize];
        let (plain, confined) = (of("classic"), of("confined"));
        assert_eq!((plain.filaments.count, confined.filaments.count), (0, 4));
        assert_eq!(plain.core.color, confined.core.color);
        assert_eq!(c.steady.look, c.look("gamma").unwrap());
        // The machine gun's bolts are of its plasma, in their own colour.
        let LayerKind::Line(l) = c.effects[c.effect("laser_bolts").unwrap() as usize].layers[0].kind else {
            panic!("a line")
        };
        assert_eq!(l.color, [1.0, 0.01, 0.0]);
        assert!(matches!(l.shows, Shows::Bolt { plasma: 0, .. }));
    }

    /// `edit` done to the game's file with two effects whose layers are of a kind,
    /// and what it parses to.
    fn edited(edit: impl FnOnce(&mut serde_json::Value)) -> Result<Catalogue, String> {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../games/skirmish/content/data/effects.json"
        );
        let mut file: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        file["particles"].as_array_mut().unwrap().insert(
            1,
            serde_json::json!({
                "name": "fire", "gamut": "p3", "color_start": [2.1, 0.7, 0.1, 0.9], "color_end": [3.8, 0.2, 0.0, 0.0],
                "size": [5.0, 11.0], "life": [0.35, 0.9], "speed": [3.0, 14.0], "up": 0.55, "spread": 3.0,
                "gravity": -9.0, "drag": 2.0, "emissive": true, "emission": [20205.0, 3244.0], "cover": 0.5,
                "fade_in": 0.08, "light": {"color": [1.9, 0.7, 0.2], "intensity": 3e6, "range": 40.0, "size": 10.0,
                    "height": 4.0, "life": 1.2, "flicker": 0.35}
            }),
        );
        for effect in ["impact", "rocket_hit"] {
            *first(&mut file, effect) = serde_json::json!({"particles": "fire", "count": 6, "scale": 0.1});
        }
        edit(&mut file);
        Catalogue::parse(&serde_json::to_vec(&file).unwrap())
    }

    /// The first layer of the file's `effect`.
    fn first<'a>(file: &'a mut serde_json::Value, effect: &str) -> &'a mut serde_json::Value {
        let effects = file["effects"].as_array_mut().unwrap();
        &mut effects.iter_mut().find(|e| e["name"] == effect).unwrap()["layers"][0]
    }

    /// The kind of the first layer of `c`'s `effect`.
    fn kind_of(c: &Catalogue, effect: &str) -> u32 {
        match c.effects[c.effect(effect).unwrap() as usize].layers[0].kind {
            LayerKind::Particles(k) => k,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_layers_own_values_are_its_alone() {
        let was = edited(|_| {}).unwrap();
        let fire = was.kind("fire").unwrap();
        assert_eq!((kind_of(&was, "impact"), kind_of(&was, "rocket_hit")), (fire, fire));
        let c = edited(|f| {
            first(f, "impact")["life"] = serde_json::json!([0.2, 0.5]);
            first(f, "impact")["light"] = serde_json::json!({"range": 12.0});
        })
        .unwrap();
        // One kind more, after the named ones, which stay as they were.
        let named = was.kind_names.iter().position(|n| n == "picture").unwrap();
        assert_eq!(c.kinds.len(), was.kinds.len() + 1);
        assert_eq!(c.kinds[..named], was.kinds[..named]);
        let own = kind_of(&c, "impact");
        assert_eq!((own as usize >= named, kind_of(&c, "rocket_hit")), (true, fire));
        assert_eq!((c.kind("fire"), &*c.kind_names[own as usize]), (Some(fire), "fire"));
        let mut like = was.kinds[fire as usize];
        like.life = [0.2, 0.5];
        like.light.as_mut().unwrap().range = 12.0;
        assert_eq!(c.kinds[own as usize], like);
        // A change to the kind reaches what the layer does not say itself.
        let c = edited(|f| {
            first(f, "impact")["life"] = serde_json::json!([0.2, 0.5]);
            f["particles"][fire as usize]["gravity"] = 3.0.into();
            f["particles"][fire as usize]["life"] = serde_json::json!([5.0, 6.0]);
        })
        .unwrap();
        let own = c.kinds[kind_of(&c, "impact") as usize];
        assert_eq!((own.gravity, own.life), (3.0, [0.2, 0.5]));
    }

    #[test]
    fn layers_with_the_same_values_share_a_kind() {
        let was = edited(|_| {}).unwrap();
        let life = |v: serde_json::Value| {
            edited(|f| {
                first(f, "impact")["life"] = v.clone();
                first(f, "rocket_hit")["life"] = v;
            })
            .unwrap()
        };
        let c = life(serde_json::json!([0.2, 0.5]));
        assert_eq!(c.kinds.len(), was.kinds.len() + 1);
        assert_eq!(kind_of(&c, "impact"), kind_of(&c, "rocket_hit"));
        // What the kind says anyway makes none.
        assert_eq!(life(serde_json::json!([0.35, 0.9])), was);
        // No light where the kind has one.
        let c = edited(|f| first(f, "impact")["light"] = serde_json::Value::Null).unwrap();
        assert!(c.kinds[kind_of(&c, "impact") as usize].light.is_none());
    }

    #[test]
    fn bad_values_of_a_layers_own_are_errors() {
        let bad = |effect: &str, key: &str, v: serde_json::Value| edited(|f| first(f, effect)[key] = v).unwrap_err();
        let e = bad("impact", "lief", 1.into());
        assert!(e.contains("effect `impact`, layer 1") && e.contains("lief"), "{e}");
        assert!(bad("impact", "life", 1.into()).contains("layer 1"));
        assert!(bad("impact", "gamut", "srgb".into()).contains("gamut `srgb`"));
        assert!(bad("impact", "light", serde_json::json!({"rnage": 1})).contains("rnage"));
        let e = bad("laser_flash", "size", serde_json::json!([1, 2]));
        assert!(e.contains("only `particles` have `size`"), "{e}");
        let many = edited(|f| {
            let layer = first(f, "impact").clone();
            let layers = (0..MOST_KINDS).map(|k| {
                let mut l = layer.clone();
                l["gravity"] = (k + 1).into();
                l
            });
            let effects = f["effects"].as_array_mut().unwrap();
            effects[1]["layers"] = layers.collect();
        });
        assert!(many.unwrap_err().contains("more than 512"));
        assert!(edited(|f| f["particles"][1]["fdae_in"] = 1.into()).is_err_and(|e| e.contains("particles `fire`")));
    }

    #[test]
    fn a_curve_says_how_a_value_gets_there() {
        let curve = |v: serde_json::Value| {
            let named = Curves::from([("pop".to_owned(), serde_json::json!([[0, 0], [0.2, 1], [1, 0.5]]))]);
            Curve::read(&v, &named)
        };
        let straight = Curve::default();
        assert_eq!([0.0, 0.3, 1.0].map(|t| straight.at(t)), [0.0, 0.3, 1.0]);
        assert_eq!(straight.words(), [[0.0; 4]; 2]);
        let pop = curve("pop".into()).unwrap();
        let near = |t: f32, v: f32| assert!((pop.at(t) - v).abs() < 1e-6, "{t}: {}", pop.at(t));
        for (t, v) in [(0.0, 0.0), (0.1, 0.5), (0.2, 1.0), (0.6, 0.75), (1.0, 0.5)] {
            near(t, v);
        }
        // It stays at its first point before that, and at its last after.
        let late = curve(serde_json::json!([[0.5, 0.2], [0.6, 0.8]])).unwrap();
        assert_eq!((late.at(0.0), late.at(1.0)), (0.2, 0.8));
        // Each point is a word that the shader takes apart, never a NaN.
        let full: Vec<_> = (0..8).map(|k| [k as f32 / 7.0, 1.0 - k as f32 / 7.0]).collect();
        let words = curve(serde_json::json!(full)).unwrap().words();
        for (w, [t, v]) in words.as_flattened().iter().zip(&full) {
            assert!(w.is_normal());
            let w = w.to_bits();
            assert!(((w & 0xffff) as f32 / 65535.0 - t).abs() < 1e-4 && w >> 29 == 1);
            assert!(((w >> 16 & 0x1fff) as f32 / 8191.0 - v).abs() < 1e-4);
        }
        for (bad, why) in [
            (serde_json::json!("nope"), "no curve `nope`"),
            (serde_json::json!([[0, 1]]), "2 to 8"),
            (serde_json::json!([[0, 1], [0, 0]]), "one later"),
            (serde_json::json!([[0, 1], [1, 1.5]]), "from 0 to 1"),
            (serde_json::json!([0, 1]), "a curve"),
        ] {
            let e = curve(bad).unwrap_err();
            assert!(e.contains(why), "{e}");
        }
    }

    #[test]
    fn a_layer_has_curves_and_a_way_of_its_own() {
        let json = |t: &str| -> serde_json::Value { serde_json::from_str(t).unwrap() };
        let c = edited(|f| {
            f["curves"]["pop"] = json("[[0, 0], [1, 0.5]]");
            f["particles"][1]["size_curve"] = "pop".into();
            first(f, "impact")["opacity_curve"] = json("[[0, 1], [0.5, 1], [1, 0]]");
            first(f, "impact")["aim"] = "back".into();
            first(f, "impact")["cone"] = json("[10, 35]");
            first(f, "rocket_hit")["size_curve"] = serde_json::Value::Null;
        })
        .unwrap();
        let of = |effect: &str| {
            let l = c.effects[c.effect(effect).unwrap() as usize].layers[0];
            (l.aim, l.cone, c.kinds[kind_of(&c, effect) as usize].curves)
        };
        let (aim, cone, [color, opacity, size, emission]) = of("impact");
        assert_eq!((aim, cone), (Aim::Back, Some([10.0, 35.0])));
        assert_eq!(size, c.kinds[1].curves[2], "its kind's");
        assert_eq!((size.points().len(), opacity.points().len()), (2, 3));
        assert_eq!([color, emission], [Curve::default(); 2]);
        assert_eq!(of("rocket_hit"), (Aim::Up, None, [Curve::default(); 4]), "none");
        // The shader finds each where it looks for it.
        let shader = include_str!("../shaders/particles_common.glsl");
        assert!(shader.contains(&format!("const uint LOOK_VEC4S = {KIND_VEC4S}u;")));
        let words = c.kinds[kind_of(&c, "impact") as usize].words();
        let used: Vec<_> = (6..14).filter(|k| words[*k] != [0.0; 4]).collect();
        assert_eq!(used, [8, 10]);

        let bad = |effect: &str, key: &str, v: &str| edited(|f| first(f, effect)[key] = json(v)).unwrap_err();
        assert!(bad("impact", "size_curve", r#""nope""#).contains("layer 1: `size_curve`: no curve `nope`"));
        assert!(bad("impact", "cone", "[40, 20]").contains("a `cone`"));
        assert!(bad("impact", "aim", r#""left""#).contains("left"));
        assert!(bad("laser_flash", "aim", r#""back""#).contains("only `particles`"));
        let e = edited(|f| f["curves"] = json(r#"{"pop": [[0, 2], [1, 1]]}"#)).unwrap_err();
        assert!(e.contains("curve `pop`"), "{e}");
    }

    #[test]
    fn a_bad_layer_is_an_error() {
        let bad = br#"{"particles": [], "effects": [{"name": "x", "layers": [{"particles": "nope"}]}]}"#;
        assert!(Catalogue::parse(bad).is_err_and(|e| e.contains("no particle kind `nope`")));
        let two = br#"{"particles": [], "effects": [{"name": "x", "layers": [{"scar": 1, "blast": 2}]}]}"#;
        assert!(Catalogue::parse(two).is_err());
        let with = |line: &str| {
            let text = format!(r#"{{"particles": [], "effects": [{{"name": "x", "layers": [{{"line": {line}}}]}}]}}"#);
            Catalogue::parse(text.as_bytes()).unwrap_err()
        };
        assert!(with(r#"{"width": 1, "speed": 9, "length": 2, "plasma": "p"}"#).contains("no plasma `p`"));
        assert!(with(r#"{"width": 1, "life": 1, "plasma": "p"}"#).contains("a `line` has"));
        assert!(with(r#"{"width": 1, "speed": 9, "length": 2}"#).contains("a `plasma`"));
    }

    #[test]
    fn a_piece_is_as_large_as_it_was_made_or_as_what_plays_it() {
        let parse = |more: &str, held: bool, layer: &str| {
            let text = format!(
                r#"{{"particles": [], "effects": [{{"name": "x", "held": {held}, "layers": [
                    {{"piece": "p"}}, {{"piece": "p", "scale": 0.5, "seed": 6, "delay": 0.25 {more}}}]}}],
                    "pieces": {{"p": {{"layers": [{layer}]}}}}}}"#
            );
            Catalogue::parse(text.as_bytes())
        };
        let puffs = r#"{"picture": "puff", "count": 3, "seed": 5}"#;
        let c = parse(r#", "sized_for": 6"#, false, puffs).unwrap();
        let [one, two] = c.effects[0].layers[..] else {
            panic!("two")
        };
        assert_eq!([one, two].map(|l| l.of(3.0) * l.scale), [1.0, 0.25]);
        assert_eq!((one.seed, two.seed, two.delay), (5, 5 ^ 6, 0.25));
        assert!(parse(r#", "sized_for": 0"#, false, puffs).is_err_and(|e| e.contains("`sized_for`")));
        // One that never ends is for what a script holds.
        let endless = r#"{"picture": "streak", "rate": 3}"#;
        assert!(parse("", true, endless).is_ok());
        assert!(parse("", false, endless).is_err_and(|e| e.contains("`p` never ends")));
        assert!(parse("", false, r#"{"picture": "nope"}"#).is_err_and(|e| e.contains("puff, streak, splash")));
    }
}
