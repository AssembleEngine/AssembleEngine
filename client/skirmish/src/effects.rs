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
//! An effect a script holds (`held`) may have emitters with no `duration`:
//! they run until it lets go of it.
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
    pub light: Option<EffectLight>,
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
            [self.emission[0], self.emission[1], self.cover, self.shape as u32 as f32],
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
    /// Something wet lands.
    Stain(Stain),
    /// A shot's line, drawn as a beam.
    Line(Line),
    Fire(Fire),
    /// A beam burns here: says no more than where (`flares::Flares::burns`).
    Burns,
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
        if self.head_length <= 0.0 || self.wake < 0.0 {
            return Err("`head_length` is above 0 and `wake` not below it");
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

/// The most kinds of particles the catalogue names (the size of the GPU's
/// table: `MAX_EFFECTS` in `particles_common.glsl`).
pub const MOST_KINDS: usize = 32;
/// The most bursts and kinds of spark the catalogue names.
pub const MOST_BURSTS: usize = 8;
pub const MOST_SPARKS: usize = 12;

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

/// The look (or the burst) `name` of `all`: with `"like": "other"`, that one's but for what
/// it has itself.
fn look(
    all: &std::collections::BTreeMap<String, serde_json::Value>,
    name: &str,
    depth: u32,
) -> Result<serde_json::Value, String> {
    let mut own = all.get(name).cloned().ok_or_else(|| format!("no `{name}`"))?;
    let like = own.as_object_mut().and_then(|o| o.remove("like"));
    let Some(like) = like else { return Ok(own) };
    let like = like.as_str().filter(|_| depth < 8).ok_or("`like` names another")?;
    let mut base = look(all, like, depth + 1)?;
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
    /// Where and when the effect's first bolt ([`Shows::Bolt`]) arrives, if
    /// its shot met something.
    pub arrives: bool,
    /// An emitter's particles come at uneven times, `rate` a second on the whole.
    pub uneven: bool,
}

/// An effect: its name, how long it lasts (seconds; the sim's), its layers.
#[derive(Clone, Debug, PartialEq)]
pub struct Effect {
    pub name: String,
    pub life: f32,
    pub layers: Vec<Layer>,
}

impl Effect {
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
    pub kinds: Vec<EffectDef>,
    pub kind_names: Vec<String>,
    pub plasmas: Vec<Plasma>,
    pub looks: Vec<BeamLook>,
    pub look_names: Vec<String>,
    pub steady: Steady,
    pub sparks: Vec<Spark>,
    pub bursts: Vec<Burst>,
    pub burst_names: Vec<String>,
    pub effects: Vec<Effect>,
}

#[derive(Deserialize)]
struct FileSpec {
    particles: Vec<KindSpec>,
    #[serde(default)]
    plasmas: std::collections::BTreeMap<String, Plasma>,
    #[serde(default)]
    beams: std::collections::BTreeMap<String, serde_json::Value>,
    steady: Option<SteadySpec>,
    #[serde(default)]
    sparks: std::collections::BTreeMap<String, Spark>,
    #[serde(default)]
    bursts: std::collections::BTreeMap<String, serde_json::Value>,
    effects: Vec<EffectSpec>,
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
    #[serde(default)]
    shape: Shape,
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
    #[serde(default)]
    held: bool,
    layers: Vec<LayerSpec>,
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
}

impl Catalogue {
    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        let f: FileSpec = serde_json::from_slice(bytes).map_err(|e| format!("{FILE}: {e}"))?;
        let mut c = Catalogue::default();
        let most = MOST_KINDS;
        if f.particles.len() > most {
            return Err(format!("{FILE}: more than {most} kinds of particles"));
        }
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
                shape: k.shape,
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
            let look = look(&f.beams, name, 0).map_err(at)?;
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
        }
        for name in f.bursts.keys() {
            let at = |e: String| format!("{FILE}: burst `{name}`: {e}");
            let b: BurstSpec =
                serde_json::from_value(look(&f.bursts, name, 0).map_err(at)?).map_err(|e| at(e.to_string()))?;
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
        for e in &f.effects {
            let mut layers = Vec::new();
            for l in &e.layers {
                let at = |what: &str| format!("{FILE}: effect `{}`: {what}", e.name);
                let kind = match (&l.particles, l.scar, l.blast, &l.line, l.fire) {
                    (None, None, None, None, None) if l.burns => LayerKind::Burns,
                    (None, None, None, None, None) if let Some(s) = l.stain => LayerKind::Stain(s),
                    (Some(p), None, None, None, None) => {
                        LayerKind::Particles(c.kind(p).ok_or_else(|| at(&format!("no particle kind `{p}`")))?)
                    }
                    (None, Some(s), None, None, None) => LayerKind::Scar(s),
                    (None, None, Some(b), None, None) => LayerKind::Blast(b),
                    (None, None, None, None, Some(f)) if e.held && f.width > 0.0 && f.height > 0.0 => {
                        LayerKind::Fire(f)
                    }
                    (None, None, None, Some(l), None) => LayerKind::Line(Line {
                        width: l.width,
                        color: l.color.unwrap_or(LINE_COLOR),
                        bursts: ends(&l.muzzle, &l.impact)?,
                        shows: match (l.life, l.speed, l.length, &l.plasma, &l.beam) {
                            (Some(life), None, None, None, Some(b)) if life > 0.0 => Shows::Flash {
                                life,
                                look: c.look(b).ok_or_else(|| at(&format!("no beam `{b}`")))?,
                            },
                            (None, Some(speed), Some(length), Some(p), None) if speed > 0.0 && length > 0.0 => {
                                let plasma = f.plasmas.keys().position(|n| n == p);
                                let plasma = plasma.ok_or_else(|| at(&format!("no plasma `{p}`")))? as u8;
                                Shows::Bolt { speed, length, plasma }
                            }
                            _ => {
                                return Err(at(
                                    "a `line` has a `life` and a `beam`, or a `speed`, a `length` and a `plasma`, above 0",
                                ));
                            }
                        },
                    }),
                    _ => {
                        return Err(at(
                            "a layer is one of `particles`, `scar`, `blast`, `stain`, `line` or (held) `fire`",
                        ));
                    }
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
                let duration = match l.duration {
                    _ if l.rate <= 0.0 => 0.0,
                    Some(d) => d,
                    None if e.held => f32::INFINITY,
                    None => {
                        return Err(at(
                            "an emitter has a `duration` when no script holds the effect (`held`)",
                        ));
                    }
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
                    duration,
                    on,
                    follow: l.follow,
                    along: l.along,
                    arrives: l.arrives,
                    uneven: l.uneven,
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
    fn the_games_file_parses_with_its_kinds_and_layers() {
        let c = game();
        assert_eq!(c.kinds.len(), 20);
        assert_eq!(c.kind("flash"), Some(0));
        let e = &c.effects[c.effect("explosion").unwrap() as usize];
        assert_eq!(e.life, 1.5);
        assert_eq!(e.layers[0].kind, LayerKind::Particles(0));
        assert_eq!(e.layers.last().unwrap().kind, LayerKind::Scar(1.0));
        assert_eq!(e.layers.last().unwrap().on, surface::GROUND);
        assert!(c.kinds[0].light.is_some());
        // The beams' looks, each from the one it is like.
        assert_eq!(c.looks.len(), 6);
        let of = |n: &str| c.looks[c.look(n).unwrap() as usize];
        let (plain, confined) = (of("classic"), of("confined"));
        assert_eq!((plain.filaments.count, confined.filaments.count), (0, 4));
        assert_eq!(plain.core.color, confined.core.color);
        assert_eq!(c.steady.look, c.look("heavy_sweep").unwrap());
        // The machine gun's bolts are of its plasma, in their own colour.
        let LayerKind::Line(l) = c.effects[c.effect("laser_bolts").unwrap() as usize].layers[0].kind else {
            panic!("a line")
        };
        assert_eq!(l.color, [1.0, 0.01, 0.0]);
        assert!(matches!(l.shows, Shows::Bolt { plasma: 0, .. }));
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
}
