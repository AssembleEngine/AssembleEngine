//! What the effect editor offers to change of a layer ([`crate::stage`]): the
//! rows of its panel, and what each does to the layer in the file.
//!
//! A row's id is where its value is in the layer: `count`, `life.0`,
//! `light.range`. A colour's own levers follow a colon: `color_start:hue`. Of
//! particles, what the layer does not say itself is its kind's (`base`), and a
//! value put back to the kind's goes from the layer again.
//!
//! A curve (`size_curve`) has its graph and the levers of one of its points
//! ([`Knobs::point`]) after a colon too: `size_curve:at`. One that the file
//! names is the layer's own from the first point moved in it.
//!
//! A layer that is a picture says all of itself ([`crate::effects::blank`] is its
//! base): no value of it is marked as its own.

use crate::colorspace::Gamut;
use crate::effects::{CURVE_KEYS, Curve, Curves, DRAWN, LINE_COLOR, LOOK_KEYS, MOST_POINTS, PIECE, pictures};
use serde_json::{Map, Value, json};

/// A lever's positions, from 0.
pub const POSITIONS: f64 = 1000.0;

/// The values of a lever from one end to the other.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Scale {
    /// Even steps. (`hard`: nothing past the far end, typed or not.)
    Even { from: f64, to: f64, hard: bool },
    /// Each step so many times the last, 0 at the near end.
    Times { from: f64, to: f64 },
    /// Whole numbers, finer at the near end.
    Whole { to: f64 },
}

use Scale::{Even, Times, Whole};

const fn even(from: f64, to: f64) -> Scale {
    Even { from, to, hard: false }
}
const fn times(from: f64, to: f64) -> Scale {
    Times { from, to }
}
const SHARE: Scale = Even {
    from: 0.0,
    to: 1.0,
    hard: true,
};

impl Scale {
    fn at(self, pos: f64) -> f64 {
        let share = (pos / POSITIONS).clamp(0.0, 1.0);
        match self {
            Even { from, to, .. } => rounded(from + (to - from) * share, (to - from) / POSITIONS),
            Times { .. } if pos < 1.0 => 0.0,
            Times { from, to } => {
                let v = from * (to / from).powf((pos - 1.0) / (POSITIONS - 1.0));
                rounded(v, v / 200.0)
            }
            Whole { to } => (to * share * share).round(),
        }
    }

    fn pos(self, v: f64) -> i64 {
        let share = match self {
            Even { from, to, .. } => (v - from) / (to - from),
            Times { from, .. } if v < from => return i64::from(v > 0.0),
            Times { from, to } => (1.0 + (v / from).ln() / (to / from).ln() * (POSITIONS - 1.0)) / POSITIONS,
            Whole { to } => (v / to).max(0.0).sqrt(),
        };
        (share.clamp(0.0, 1.0) * POSITIONS).round() as i64
    }

    /// `v` typed: the lever's far end is no limit unless it is hard.
    fn typed(self, v: f64) -> f64 {
        match self {
            Even { from, to, hard: true } => v.clamp(from, to),
            Even { from, .. } if from >= 0.0 => v.max(0.0),
            Even { .. } => v,
            Times { .. } => v.max(0.0),
            Whole { to } => v.round().clamp(0.0, 10.0 * to),
        }
    }
}

/// `v` to the decimals that a `step` of it shows.
fn rounded(v: f64, step: f64) -> f64 {
    let places = (-step.log10()).ceil().clamp(-9.0, 9.0) as i32;
    let ten = 10f64.powi(places.abs());
    if places >= 0 {
        (v * ten).round() / ten
    } else {
        (v / ten).round() * ten
    }
}

/// A layer's rows with a number: where it is, what it is called, its lever.
type Number = (&'static str, &'static str, Scale);

const TIMES: [Number; 1] = [("delay", "Starts after, s", even(0.0, 5.0))];
const BURST: [Number; 1] = [("count", "How many", Whole { to: 200.0 })];
const EMITTER: [Number; 2] = [
    ("rate", "A second", times(0.1, 200.0)),
    ("duration", "For, s", times(0.05, 10.0)),
];
const PLACED: [Number; 2] = [
    ("scale", "Scale", times(0.01, 10.0)),
    ("y", "Height, m", even(0.0, 20.0)),
];
/// Of a layer of a piece, and of a piece as a layer.
const HEIGHT: [Number; 1] = [("y", "Height, m", even(0.0, 20.0))];
const PIECE_SCALE: [Number; 1] = [("scale", "Scale", times(0.1, 10.0))];
const PIECE_SIZE: [Number; 1] = [("sized_for", "As made at", times(0.1, 30.0))];
/// Of a picture's particles.
const VARIES: [Number; 2] = [("size_vary", "Varies by", SHARE), ("bright_vary", "Varies by", SHARE)];
const SPIN: [Number; 2] = [
    ("spin.0", "Turns, least, °/s", even(-360.0, 360.0)),
    ("spin.1", "Turns, most, °/s", even(-360.0, 360.0)),
];
const LOOK: [Number; 3] = [
    ("size.0", "Size, born, m", times(0.05, 100.0)),
    ("size.1", "Size, dying, m", times(0.05, 100.0)),
    ("fade_in", "Fades in over", SHARE),
];
const GLOW: [Number; 3] = [
    ("emission.0", "cd/m², born", times(10.0, 1e6)),
    ("emission.1", "cd/m², dying", times(10.0, 1e6)),
    ("cover", "Covers behind", SHARE),
];
/// Of a soft puff: the flames in it, or a smoke's billows. Then of those that fly
/// with it, and of those that stay in the air.
const FLAMES: [Number; 1] = [("flames", "How much", SHARE)];
const FLAME_SIZE: [Number; 2] = [
    ("flame_size", "One is, of a puff's half", times(0.0625, 4.0)),
    ("flame_size", "One is, m", times(0.0625, 4.0)),
];
const FLAME_MOVES: [Number; 3] = [
    ("flame_fine", "Fine detail", SHARE),
    ("flame_rise", "Rise by, a second", even(0.0, 20.0)),
    ("wear", "Worn by the end", SHARE),
];
/// Of one of the content's pictures: how it is shaded.
const SHADED: [Number; 3] = [
    ("heat", "Hotter where thick", SHARE),
    ("wear", "Worn by the end", SHARE),
    ("relief", "Shaded by the sun", SHARE),
];
const PACE: [Number; 4] = [
    ("life.0", "Lives, least, s", times(0.02, 20.0)),
    ("life.1", "Lives, most, s", times(0.02, 20.0)),
    ("speed.0", "Speed, least, m/s", times(0.1, 200.0)),
    ("speed.1", "Speed, most, m/s", times(0.1, 200.0)),
];
const LOOSE: [Number; 1] = [("up", "Holds to it", SHARE)];
const DEGREES: Scale = Even {
    from: 0.0,
    to: 180.0,
    hard: true,
};
const CONE: [Number; 2] = [("cone.0", "Cone, from, °", DEGREES), ("cone.1", "Cone, to, °", DEGREES)];
const MOTION: [Number; 3] = [
    ("spread", "Starts within, m", times(0.01, 30.0)),
    ("gravity", "Gravity, m/s²", even(-30.0, 30.0)),
    ("drag", "Drag", even(0.0, 10.0)),
];
const LIGHT: [Number; 6] = [
    ("light.intensity", "Light, cd", times(100.0, 1e8)),
    ("light.range", "Reaches, m", times(1.0, 300.0)),
    ("light.size", "Source, m", times(0.1, 50.0)),
    ("light.height", "Height, m", even(0.0, 20.0)),
    ("light.life", "Lasts, s", times(0.02, 10.0)),
    ("light.flicker", "Flickers", SHARE),
];
const SCAR: [Number; 1] = [("scar", "Size", times(0.05, 10.0))];
const BLAST: [Number; 1] = [("blast", "Size", times(0.05, 10.0))];
const STAIN: [Number; 2] = [
    ("stain.radius", "Size, m", times(0.05, 20.0)),
    ("stain.life", "Stays, s", times(0.5, 120.0)),
];
const LINE: [Number; 4] = [
    ("line.width", "Width", times(0.02, 5.0)),
    ("line.life", "Lasts, s", times(0.02, 5.0)),
    ("line.speed", "Speed, m/s", times(10.0, 2000.0)),
    ("line.length", "Length, m", times(0.5, 100.0)),
];
const FIRE: [Number; 6] = [
    ("fire.width", "Width, m", times(0.05, 5.0)),
    ("fire.height", "Height, m", times(0.05, 10.0)),
    ("fire.wound", "Burnt round it, m", times(0.05, 10.0)),
    ("fire.glow", "Glows", SHARE),
    ("fire.light", "Light, cd", times(100.0, 1e7)),
    ("fire.range", "Reaches, m", times(1.0, 100.0)),
];
/// What happens at an end of a laser: a shot's, a beam's that stays on, and
/// both's.
const FLARE_SHOT: [Number; 4] = [
    ("radius.0", "Size, first, × beam", times(0.1, 50.0)),
    ("radius.1", "Size, last, × beam", times(0.1, 50.0)),
    ("life", "Lasts, s", times(0.02, 5.0)),
    ("cooling", "Cools", even(0.0, 5.0)),
];
const FLARE_HELD: [Number; 3] = [
    ("radius.1", "Size, × beam", times(0.1, 50.0)),
    ("steady.0", "Of that stays", even(0.0, 2.0)),
    ("steady.1", "Of its light stays", even(0.0, 2.0)),
];
const FLARE_SHAPE: [Number; 1] = [("stretch", "Stretched, ×", times(0.1, 10.0))];
const PLASMA: [Number; 3] = [
    ("nits", "cd/m²", times(10.0, 1e6)),
    ("cover", "Covers behind", SHARE),
    ("bloom", "Blooms", even(0.0, 2.0)),
];
const HOT_SPOT: [Number; 2] = [
    ("core.nits", "cd/m²", times(10.0, 1e6)),
    ("core.radius", "Size, of the glow's", times(0.01, 2.0)),
];
const HOT_FOR: [Number; 1] = [("core_life", "Lasts, s", times(0.01, 5.0))];
const EMBER: [Number; 1] = [("ember_share", "How much", SHARE)];
const HAZE: [Number; 2] = [
    ("corona.nits", "cd/m²", times(10.0, 1e5)),
    ("corona.radius", "Size, of the glow's", times(0.05, 5.0)),
];
const STIR: [Number; 6] = [
    ("waves", "Fine", times(0.1, 20.0)),
    ("amount", "Torn", even(0.0, 2.0)),
    ("warp", "Curls", even(0.0, 2.0)),
    ("flow", "Gushes", even(0.0, 20.0)),
    ("lobes", "Tongues", even(0.0, 2.0)),
    ("lobes_speed", "Tongues, how fast", even(0.0, 20.0)),
];
const ARCS: [Number; 4] = [
    (
        "arcs.count",
        "How many",
        Even {
            from: 0.0,
            to: 4.0,
            hard: true,
        },
    ),
    ("arcs.nits", "cd/m²", times(10.0, 1e6)),
    ("arcs.reach", "Reach, of the glow's", even(0.0, 3.0)),
    ("arcs.life", "Each lasts, s", times(0.01, 1.0)),
];
const FLARE_LIGHT: [Number; 2] = [
    ("light", "Light, cd", times(100.0, 1e8)),
    ("light_range", "Reaches, m", times(1.0, 100.0)),
];
const EMBER_LIGHT: [Number; 1] = [("light_ember", "Of the target's colour", SHARE)];
/// The most sparks of a spray (`flares.rs`).
const MOST_SPRAYED: f64 = 96.0;
const SENT: [Number; 2] = [
    ("count", "At once", Whole { to: MOST_SPRAYED }),
    ("rate", "A second", times(0.1, 1000.0)),
];
const VAPOR: [Number; 1] = [("scale", "Scale, × beam", times(0.01, 10.0))];
const SPARK: [Number; 17] = [
    ("spark.nits.0", "cd/m², leaving", times(10.0, 1e6)),
    ("spark.nits.1", "cd/m², half way", times(10.0, 1e6)),
    ("spark.nits.2", "cd/m², dying", times(10.0, 1e6)),
    ("spark.size.0", "Size, least, m", times(0.005, 5.0)),
    ("spark.size.1", "Size, most, m", times(0.005, 5.0)),
    ("spark.exposure", "Drawn as long as, s", times(0.002, 0.5)),
    ("spark.ragged", "Uneven", SHARE),
    ("spark.life.0", "Lives, least, s", times(0.02, 10.0)),
    ("spark.life.1", "Lives, most, s", times(0.02, 10.0)),
    ("spark.speed.0", "Speed, least, m/s", times(0.1, 200.0)),
    ("spark.speed.1", "Speed, most, m/s", times(0.1, 200.0)),
    ("spark.gravity", "Gravity, m/s²", even(-30.0, 50.0)),
    ("spark.drag", "Drag", times(0.05, 30.0)),
    ("spark.ways.0", "Every way", SHARE),
    ("spark.ways.1", "Straight off", SHARE),
    ("spark.ways.2", "Along the surface", SHARE),
    ("spark.ways.3", "As it bounces", SHARE),
];
const HEAT: [Number; 5] = [
    ("radius", "Size, m", times(0.05, 20.0)),
    ("shot", "Hot at once", SHARE),
    ("rate", "Hotter a second", even(0.0, 5.0)),
    ("cools", "Cools in, s", times(0.05, 60.0)),
    ("stays", "Stays, s", times(0.5, 120.0)),
];
const OPACITY: [Number; 2] = [
    ("color_start.3", "Opacity, born", SHARE),
    ("color_end.3", "Opacity, dying", SHARE),
];
/// A colour's levers.
const HUE: Number = ("hue", "Hue", even(0.0, 359.0));
const SATURATION: Number = ("sat", "Saturation", SHARE);
const LIGHTNESS: Number = ("lum", "Lightness", SHARE);

/// A curve's point: when, and how far the value is by then.
const POINT: [Number; 2] = [("at", "Point, when", SHARE), ("to", "Point, how far", SHARE)];

/// The graph's size (`effects.rcss`), dp, and the parts its line is drawn
/// in.
pub const GRAPH: [f32; 2] = [300.0, 72.0];
pub const BARS: usize = 50;

/// What a layer's particles fly toward, and how close to that.
const AIMS: [&str; 3] = ["up", "forward", "back"];

/// How a picture is turned: as the panel says it, and as the file.
const FACINGS: [(&str, &str); 3] = [("every way", "any"), ("upright", "upright"), ("along its way", "along")];

/// Values that cannot be 0 without the layer being refused or never seen.
const ABOVE: [&str; 10] = [
    "sized_for",
    "life.0",
    "life.1",
    "line.life",
    "line.speed",
    "line.length",
    "fire.width",
    "fire.height",
    "duration",
    "rate",
];

/// The same of a burst's parts.
const PART_ABOVE: [&str; 17] = [
    "radius",
    "radius.0",
    "radius.1",
    "life",
    "stretch",
    "core.radius",
    "core_life",
    "corona.radius",
    "waves",
    "arcs.life",
    "light_range",
    "cools",
    "stays",
    "spark.size.0",
    "spark.life.0",
    "spark.exposure",
    "spark.drag",
];

const SURFACES: [&str; 4] = ["ground", "water", "underwater", "air"];
/// What a laser's shot met.
const MET: [&str; 3] = ["ground", "unit", "water"];

/// What the rows are of: a layer of an effect, the beam that stays on (as the
/// `line` of a layer), or a part of a burst ([`crate::bursts`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Of {
    Layer,
    /// A piece that is a layer of an effect.
    Piece,
    Beam,
    Flare,
    Spray,
    Vapor,
    Heat,
}

/// What a row shows and takes.
#[derive(Clone, Debug, PartialEq)]
pub enum What {
    Head,
    Number {
        text: String,
        pos: i64,
    },
    /// Raw linear numbers, and the colour on the screen.
    Color {
        text: String,
        css: String,
        open: bool,
    },
    /// The colours to pick from ([`palette`]).
    Palette,
    /// Names, those that hold.
    Choice(Vec<(String, bool)>),
    /// The same of the content's pictures.
    Pictures(Vec<(String, bool)>),
    /// A button, and what it says.
    Button(String),
    /// Something to know.
    Note(String),
    /// A curve: how high it is along the way, percent, and what it is called.
    Curve {
        text: String,
        bars: Vec<i64>,
        open: bool,
    },
    /// The same to draw in, with its points: where (dp of [`GRAPH`] from its
    /// top left), and whether it is the one with the levers.
    Graph {
        bars: Vec<i64>,
        dots: Vec<(f32, f32, bool)>,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub id: String,
    pub label: String,
    pub what: What,
    /// The layer says this itself: it can be put back.
    pub own: bool,
}

/// A layer, its kind when it is of particles, and what the file has to name.
pub struct Knobs<'a> {
    pub layer: &'a Value,
    pub base: Option<&'a Value>,
    /// A script holds the effect: an emitter needs no end.
    pub held: bool,
    pub beams: &'a [String],
    pub plasmas: &'a [String],
    pub bursts: &'a [String],
    /// The curves that the file names.
    pub curves: &'a Value,
    /// The point of the open curve that has the levers.
    pub point: usize,
    pub of: Of,
    /// The scale the game plays it at.
    pub game: f64,
    /// Of a part of a burst: more of it.
    pub end: End<'a>,
}

/// What else the rows of a burst's part tell.
#[derive(Clone, Copy, Default)]
pub struct End<'a> {
    /// The burst is at the gun.
    pub gun: bool,
    pub sparks: &'a [String],
    pub kinds: &'a [String],
    /// The burst it is like, and whether the list the part is in is its own.
    pub like: &'a str,
    pub own_list: Option<bool>,
    /// The other bursts with the same spark.
    pub others: &'a [String],
    /// What the shot hits now, of [`MET`].
    pub hits: &'a str,
}

fn is_look(path: &str) -> bool {
    LOOK_KEYS.contains(&path.split('.').next().unwrap_or_default())
}

fn child<'a>(v: &'a Value, key: &str) -> Option<&'a Value> {
    match v {
        Value::Array(a) => a.get(key.parse::<usize>().ok()?),
        v => v.get(key),
    }
}

pub(crate) fn walk<'a>(v: &'a Value, path: &str) -> Option<&'a Value> {
    path.split('.').try_fold(v, child)
}

/// Whether two values say the same (1 and 1.0 do).
fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Array(a), Value::Array(b)) => a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same(a, b)),
        _ => a == b || (a.is_number() && a.as_f64() == b.as_f64()),
    }
}

/// The value at `path`: its own, or else that of `base`.
fn value<'a>(own: &'a Value, base: Option<&'a Value>, path: &str) -> Option<&'a Value> {
    let (top, rest) = path.split_once('.').map_or((path, None), |(t, r)| (t, Some(r)));
    let under = base.and_then(|b| child(b, top));
    // (`"light": null` is one of its own: none.)
    let v = match (child(own, top), rest) {
        (Some(Value::Null), _) => None,
        (Some(v), Some(rest)) => value(v, under, rest),
        (Some(v), None) => Some(v),
        (None, Some(rest)) => walk(under?, rest),
        (None, None) => under,
    };
    v.filter(|v| !v.is_null())
}

/// Have `own` say `v` at `path`, unless that is what `base` says. An item of a
/// list: it has the list whole.
fn put(own: &mut Value, base: Option<&Value>, path: &str, v: Value) {
    let (top, rest) = path.split_once('.').map_or((path, None), |(t, r)| (t, Some(r)));
    let under = base.and_then(|b| b.get(top));
    let whole = match rest {
        None => v,
        Some(k) if let Ok(k) = k.parse::<usize>() => {
            let mut list = value(own, base, top).cloned().unwrap_or_default();
            if let Some(slot) = list.get_mut(k) {
                *slot = v;
            }
            list
        }
        Some(rest) => {
            if !own[top].is_object() {
                own[top] = json!({});
            }
            put(&mut own[top], under, rest, v);
            if own[top].as_object().is_some_and(Map::is_empty) {
                drop_key(own, top);
            }
            return;
        }
    };
    match under.is_some_and(|b| same(b, &whole)) {
        true => drop_key(own, top),
        false => own[top] = whole,
    }
}

fn drop_key(layer: &mut Value, key: &str) {
    if let Some(l) = layer.as_object_mut() {
        l.remove(key);
    }
}

fn color(v: Option<&Value>) -> Option<[f64; 3]> {
    let c = v?.as_array()?;
    Some([c.first()?.as_f64()?, c.get(1)?.as_f64()?, c.get(2)?.as_f64()?])
}

fn luminance(gamut: Gamut, c: [f64; 3]) -> f64 {
    f64::from(gamut.luminance(c.map(|v| v as f32)))
}

/// The hue (degrees) and the saturation of a linear colour.
pub fn hue_of(c: [f64; 3]) -> (f64, f64) {
    let [r, g, b] = c;
    let (most, least) = (r.max(g).max(b), r.min(g).min(b));
    let d = most - least;
    if d <= 1e-9 {
        return (0.0, 0.0);
    }
    let sixth = match () {
        () if most == r => ((g - b) / d).rem_euclid(6.0),
        () if most == g => (b - r) / d + 2.0,
        () => (r - g) / d + 4.0,
    };
    (60.0 * sixth, d / most)
}

/// The linear colour of a hue and a saturation whose largest part is 1.
fn hued(hue: f64, saturation: f64) -> [f64; 3] {
    let part = |n: f64| {
        let k = (n + hue / 60.0).rem_euclid(6.0);
        1.0 - saturation * k.min(4.0 - k).clamp(0.0, 1.0)
    };
    [part(5.0), part(3.0), part(1.0)]
}

/// That with the luminance `y` in `gamut`, as the file has it.
fn lit(gamut: Gamut, c: [f64; 3], y: f64) -> [f64; 3] {
    let k = y / luminance(gamut, c).max(1e-9);
    c.map(|v| rounded(v * k, (v * k).max(1e-3) / 200.0))
}

/// A linear colour on the screen. One brighter than white is shown as its hue.
pub fn css(c: [f64; 3]) -> String {
    let most = c[0].max(c[1]).max(c[2]).max(1.0);
    let [r, g, b] = c.map(|v| {
        let v = (v / most).max(0.0);
        let v = if v <= 0.003_130_8 {
            12.92 * v
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        };
        (255.0 * v).round() as u8
    });
    format!("rgb({r},{g},{b})")
}

/// The colours to pick from: the name each is picked by, and how it looks.
pub fn palette() -> Vec<(String, String)> {
    let saturations = [0.35, 0.7, 0.92, 1.0];
    let of = |s: f64| (0..18).map(move |h| (20.0 * f64::from(h), s));
    let all = saturations.into_iter().flat_map(of);
    all.map(|(h, s)| (format!("{h},{s}"), css(hued(h, s)))).collect()
}

fn text(v: f64) -> String {
    format!("{v}")
}

impl Knobs<'_> {
    /// Whether what is not said at `path` is its base's.
    fn inherits(&self, path: &str) -> bool {
        match self.of {
            Of::Layer => is_look(path),
            Of::Flare | Of::Heat => true,
            Of::Piece | Of::Beam | Of::Spray | Of::Vapor => false,
        }
    }

    /// It is a picture, all of whose values it says itself.
    fn is_picture(&self) -> bool {
        self.of == Of::Layer && self.layer.get("picture").is_some() && self.layer.get("particles").is_none()
    }

    fn base_at(&self, path: &str) -> Option<&Value> {
        self.base.filter(|_| self.inherits(path))
    }

    fn put(&self, layer: &mut Value, path: &str, v: Value) {
        put(layer, self.base_at(path), path, v);
    }

    fn at(&self, path: &str) -> Option<&Value> {
        value(self.layer, self.base_at(path), path)
    }

    /// Where it may show.
    fn surfaces(&self) -> &'static [&'static str] {
        match self.of {
            Of::Spray | Of::Vapor => &MET,
            _ => &SURFACES,
        }
    }

    fn row(&self, id: &str, label: &str, what: What) -> Row {
        Row {
            id: id.into(),
            label: label.into(),
            what,
            own: self.says(id),
        }
    }

    fn head(&self, label: &str) -> Row {
        self.row("", label, What::Head)
    }

    fn numbers(&self, all: &[Number]) -> Vec<Row> {
        let one = |&(id, label, scale): &Number| {
            let v = self.number(id).or(match id {
                // (Without a height it is the effect's.)
                "y" | "duration" => None,
                "scale" => Some(1.0),
                "flame_size" => Some(crate::effects::FLAME_SIZE),
                "flame_fine" => Some(crate::effects::FLAME_FINE),
                _ => Some(0.0),
            });
            let text = v.map_or("—".into(), text);
            let pos = scale.pos(v.unwrap_or(0.0));
            self.row(id, label, What::Number { text, pos })
        };
        all.iter().map(one).collect()
    }

    fn choice(&self, id: &str, label: &str, all: &[(&str, bool)]) -> Row {
        let all = all.iter().map(|(n, on)| ((*n).to_owned(), *on)).collect();
        self.row(id, label, What::Choice(all))
    }

    /// One of `all`, or (`none`) none of them.
    fn named(&self, id: &str, label: &str, all: &[String], none: bool) -> Row {
        let now = self.at(id).and_then(|v| v.as_str());
        let mut all: Vec<_> = all.iter().map(|n| (n.as_str(), now == Some(n))).collect();
        if none {
            all.push(("none", now.is_none()));
        }
        self.choice(id, label, &all)
    }

    fn is_on(&self, surface: &str) -> bool {
        let names = self.layer["on"].as_array();
        names.is_none_or(|names| names.iter().any(|n| n == surface))
    }

    fn shows_on(&self, label: &str) -> Row {
        let all: Vec<_> = self.surfaces().iter().map(|&s| (s, self.is_on(s))).collect();
        self.choice("on", label, &all)
    }

    /// Where a part shows, and why it is not seen now.
    fn met(&self) -> Vec<Row> {
        let mut rows = vec![self.shows_on("Shows on")];
        let hits = self.end.hits;
        if !self.is_on(hits) {
            let text = format!("Not seen now: the shot hits the {hits}. The buttons below the picture change that.");
            rows.push(self.row("on:not", "", What::Note(text)));
        }
        rows
    }

    /// A colour, with its levers where it is `open`.
    fn colored(&self, id: &str, label: &str, open: Option<&str>) -> Vec<Row> {
        let c = self.color(id);
        let open = open == Some(id);
        let what = What::Color {
            text: c.map(text).join(" "),
            css: css(c),
            open,
        };
        let mut rows = vec![self.row(id, label, what)];
        if open {
            rows.push(self.row(id, "", What::Palette));
            let (hue, sat) = hue_of(c);
            let lum = luminance(self.gamut(id), c);
            let levers = [(HUE, hue), (SATURATION, sat), (LIGHTNESS, lum)];
            let levers = levers.iter().take(if self.has_lightness(id) { 3 } else { 2 });
            rows.extend(levers.map(|((key, label, scale), v)| {
                let step = if *key == "hue" { 1.0 } else { 0.01 };
                let what = What::Number {
                    text: text(rounded(*v, step)),
                    pos: scale.pos(*v),
                };
                self.row(&format!("{id}:{key}"), label, what)
            }));
        }
        rows
    }

    /// The rows of a line's colour, size, look and ends.
    fn line(&self, open: Option<&str>) -> Vec<Row> {
        let mut rows = self.colored("line.color", "Colour", open);
        // (One that flies has no life of its own, one that does not no speed.)
        let has: Vec<_> = LINE.into_iter().filter(|n| self.at(n.0).is_some()).collect();
        rows.extend(self.numbers(&has));
        rows.push(match self.at("line.beam") {
            Some(_) => self.named("line.beam", "Beam", self.beams, false),
            None => self.named("line.plasma", "Plasma", self.plasmas, false),
        });
        for (id, label) in [("line.muzzle", "At the gun"), ("line.impact", "Where it hits")] {
            rows.push(self.named(id, label, self.bursts, true));
            if let Some(name) = self.at(id).and_then(|v| v.as_str()) {
                let text = What::Button(format!("Edit {name}"));
                rows.push(self.row(&format!("{id}:edit"), "", text));
            }
        }
        rows
    }

    /// The rows of a burst's part.
    fn part(&self, open: Option<&str>) -> Vec<Row> {
        let (gun, shot) = (self.end.gun, !self.held);
        let mut rows = Vec::new();
        // A list is the burst's own whole, or the other's.
        match (self.end.own_list, self.end.like) {
            (Some(true), like) => {
                rows.push(self.row("list:like", "", What::Button(format!("Have them all as {like}"))))
            }
            (Some(false), like) => {
                let text = format!("These are {like}'s: a change here gives it a list of its own.");
                rows.push(self.row("list:its", "", What::Note(text)));
            }
            (None, _) => {}
        }
        // How many: as a beam comes on, and a second from then on.
        let many = if self.held { &SENT[..] } else { &SENT[..1] };
        match self.of {
            Of::Layer | Of::Piece | Of::Beam => {}
            Of::Flare => {
                rows.push(self.head("SIZE"));
                rows.extend(self.numbers(if shot { &FLARE_SHOT } else { &FLARE_HELD }));
                rows.extend(self.numbers(&FLARE_SHAPE));
                rows.push(self.head("PLASMA"));
                rows.extend(self.colored("cold", "Colour, thin", open));
                let own = self.at("color").is_some();
                let middle = [("the beam's colour", !own), ("its own", own)];
                rows.push(self.choice("middle", "Between", &middle));
                if own {
                    rows.extend(self.colored("color", "Colour, between", open));
                }
                rows.extend(self.colored("hot", "Colour, dense", open));
                rows.extend(self.numbers(&PLASMA));
                rows.push(self.head("HOT SPOT"));
                rows.extend(self.colored("core.color", "Colour", open));
                rows.extend(self.numbers(&HOT_SPOT));
                if shot {
                    rows.extend(self.numbers(&HOT_FOR));
                }
                if !gun {
                    rows.push(self.head("WHAT BURNS OF THE TARGET"));
                    rows.extend(self.colored("ember", "Colour", open));
                    rows.extend(self.numbers(&EMBER));
                }
                rows.push(self.head("HAZE ROUND IT"));
                rows.extend(self.colored("corona.color", "Colour", open));
                rows.extend(self.numbers(&HAZE));
                rows.push(self.head("HOW IT STIRS"));
                rows.extend(self.numbers(&STIR));
                rows.push(self.head("ARCS"));
                rows.extend(self.numbers(&ARCS));
                rows.push(self.head("LIGHT"));
                rows.extend(self.numbers(&FLARE_LIGHT));
                if !gun {
                    rows.extend(self.numbers(&EMBER_LIGHT));
                }
            }
            Of::Spray => {
                rows.push(self.head("HOW MANY"));
                rows.push(self.named("of", "Sparks", self.end.sparks, false));
                rows.extend(self.numbers(many));
                if !gun {
                    rows.extend(self.met());
                }
                rows.push(self.head("EACH SPARK"));
                if !self.end.others.is_empty() {
                    let others = self.end.others.join(", ");
                    rows.push(self.row("spark:shared", "", What::Note(format!("Changes them in {others} too."))));
                    let own = What::Button("Make a copy for this burst".into());
                    rows.push(self.row("spark:own", "", own));
                }
                rows.extend(self.colored("spark.colors.0", "Colour, leaving", open));
                rows.extend(self.colored("spark.colors.1", "Colour, half way", open));
                rows.extend(self.colored("spark.colors.2", "Colour, dying", open));
                rows.extend(self.numbers(&SPARK[..7]));
                rows.push(self.head("MOTION"));
                rows.extend(self.numbers(&SPARK[7..13]));
                let lands = self.at("spark.lands").is_some_and(|v| v == true);
                let lands = [("comes to rest", lands), ("goes on", !lands)];
                rows.push(self.choice("spark.lands", "On the ground", &lands));
                rows.push(self.head("HOW MANY FLY WHERE"));
                rows.extend(self.numbers(&SPARK[13..]));
            }
            Of::Vapor => {
                rows.push(self.head("HOW MUCH"));
                rows.push(self.named("of", "Particles", self.end.kinds, false));
                rows.extend(self.numbers(many));
                rows.extend(self.numbers(&VAPOR));
                if !gun {
                    rows.extend(self.met());
                }
            }
            Of::Heat => {
                rows.push(self.head("BURNT GROUND"));
                let (all, late) = (&HEAT[..2], &HEAT[3..]);
                rows.extend(self.numbers(if shot { all } else { &HEAT[..3] }));
                rows.extend(self.numbers(late));
            }
        }
        rows
    }

    fn number(&self, path: &str) -> Option<f64> {
        self.at(path)?.as_f64()
    }

    fn glows(&self) -> bool {
        self.at("emissive").is_some_and(|v| v == true)
    }

    fn emits(&self) -> bool {
        self.number("rate").is_some_and(|r| r > 0.0)
    }

    fn gamut(&self, path: &str) -> Gamut {
        match self
            .at("gamut")
            .filter(|_| self.of == Of::Layer)
            .and_then(|g| g.as_str())
        {
            Some("p3") if is_look(path) => Gamut::P3,
            Some("bt2020") if is_look(path) => Gamut::Bt2020,
            _ => Gamut::Bt709,
        }
    }

    fn color(&self, path: &str) -> [f64; 3] {
        color(self.at(path)).unwrap_or(match path {
            "line.color" => LINE_COLOR.map(|v| rounded(v.into(), 0.001)),
            "fire.tint" => [1.0, 0.36, 0.08],
            _ => [1.0; 3],
        })
    }

    /// The colour's brightness is its own (a glow's is told apart).
    fn has_lightness(&self, path: &str) -> bool {
        self.of != Of::Layer || !(path == "light.color" || (is_look(path) && self.glows()))
    }

    /// The points of the curve `id`.
    fn points(&self, id: &str) -> Vec<[f64; 2]> {
        let v = self.at(id).map(|v| v.as_str().map_or(v, |name| &self.curves[name]));
        let points = v.and_then(|v| serde_json::from_value(v.clone()).ok());
        points
            .filter(|p: &Vec<_>| p.len() > 1)
            .unwrap_or(vec![[0.0, 0.0], [1.0, 1.0]])
    }

    fn curve_named(&self, id: &str) -> &str {
        self.at(id).map_or("straight", |v| v.as_str().unwrap_or("its own"))
    }

    fn curve(&self, id: &str, label: &str, open: Option<&str>) -> Vec<Row> {
        let points = self.points(id);
        let curve = Curve::read(&json!(points), &Curves::new()).unwrap_or_default();
        let bars = |n: usize| -> Vec<i64> {
            let high = |k| curve.at((k as f32 + 0.5) / n as f32);
            (0..n).map(|k| (100.0 * high(k)).round() as i64).collect()
        };
        let row = |id: &str, label: &str, what: What| Row {
            id: id.into(),
            label: label.into(),
            what,
            own: self.says(id),
        };
        let now = self.curve_named(id);
        let open = open == Some(id);
        let what = What::Curve {
            text: now.into(),
            bars: bars(BARS / 2),
            open,
        };
        let mut rows = vec![row(id, label, what)];
        if !open {
            return rows;
        }
        let point = self.point.min(points.len() - 1);
        let dots = points.iter().enumerate().map(|(k, [t, v])| {
            let (x, y) = (*t as f32 * GRAPH[0], (1.0 - *v as f32) * GRAPH[1]);
            (x, y, k == point)
        });
        let dots = dots.collect();
        rows.push(row(id, "", What::Graph { bars: bars(BARS), dots }));
        let mut names = vec![("straight".to_owned(), now == "straight")];
        if let Some(all) = self.curves.as_object() {
            names.extend(all.keys().map(|n| (n.clone(), n == now)));
        }
        rows.push(row(&format!("{id}:name"), "", What::Choice(names)));
        rows.extend(POINT.into_iter().zip(points[point]).map(|((key, label, scale), v)| {
            let what = What::Number {
                text: text(v),
                pos: scale.pos(v),
            };
            row(&format!("{id}:{key}"), label, what)
        }));
        let more = [("add", points.len() < MOST_POINTS), ("remove", points.len() > 2)];
        let more = more.iter().filter(|m| m.1).map(|m| (m.0.to_owned(), false));
        rows.push(row(&format!("{id}:point"), "Points", What::Choice(more.collect())));
        rows
    }

    /// The layer with `points` for its curve `id`.
    fn bent(&self, id: &str, points: &[[f64; 2]]) -> Value {
        let mut layer = self.layer.clone();
        let straight = points == [[0.0, 0.0], [1.0, 1.0]];
        let v = if straight { Value::Null } else { json!(points) };
        self.put_curve(&mut layer, id, v);
        layer
    }

    /// (`null` where the kind has one: none. Where it has none, nothing.)
    fn put_curve(&self, layer: &mut Value, id: &str, v: Value) {
        let of_kind = self.base.and_then(|b| b.get(id)).is_some_and(|v| !v.is_null());
        match v.is_null() && !of_kind {
            true => drop_key(layer, id),
            false => self.put(layer, id, v),
        }
    }

    /// Where point `k` of the curve `id` is.
    pub fn point_at(&self, id: &str, k: usize) -> Option<[f64; 2]> {
        self.points(id).get(k).copied()
    }

    /// The layer with point `k` of the curve `id` moved to `at`, between the ones
    /// next to it.
    pub fn moved(&self, id: &str, k: usize, at: [f64; 2]) -> Option<Value> {
        let mut points = self.points(id);
        let was = *points.get(k)?;
        let least = if k == 0 { 0.0 } else { points[k - 1][0] + 0.01 };
        let most = points.get(k + 1).map_or(1.0, |p| p[0] - 0.01);
        // (Two that are closer than that stay where they are.)
        let t = if least <= most {
            at[0].clamp(least, most)
        } else {
            was[0]
        };
        let new = [t, at[1].clamp(0.0, 1.0)].map(|v| rounded(v, 0.001));
        points[k] = new;
        (new != was).then(|| self.bent(id, &points))
    }

    /// The layer with one more point on the curve `id`, `t` along it (`None`: in
    /// its widest gap), and which that is.
    pub fn more(&self, id: &str, t: Option<f64>) -> Option<(Value, usize)> {
        let mut points = self.points(id);
        if points.len() == MOST_POINTS {
            return None;
        }
        let widest = || {
            let gap = |p: &&[[f64; 2]]| p[1][0] - p[0][0];
            let p = points.windows(2).max_by(|a, b| gap(a).total_cmp(&gap(b)))?;
            Some(0.5 * (p[0][0] + p[1][0]))
        };
        let t = rounded(t.or_else(widest)?, 0.01);
        if points.iter().any(|p| (p[0] - t).abs() < 0.01) {
            return None;
        }
        let curve = Curve::read(&json!(points), &Curves::new()).ok()?;
        let k = points.iter().position(|p| p[0] > t).unwrap_or(points.len());
        points.insert(k, [t, rounded(curve.at(t as f32).into(), 0.01)]);
        Some((self.bent(id, &points), k))
    }

    /// The layer with point `k` gone from the curve `id`.
    pub fn less(&self, id: &str, k: usize) -> Option<Value> {
        let mut points = self.points(id);
        if points.len() <= 2 || k >= points.len() {
            return None;
        }
        points.remove(k);
        Some(self.bent(id, &points))
    }

    /// The rows of a piece in an effect.
    fn piece(&self) -> Vec<Row> {
        let mut rows = vec![self.head("HOW IT IS USED HERE")];
        rows.extend(self.numbers(&TIMES));
        rows.extend(self.numbers(&PIECE_SCALE));
        let grows = self.at("sized_for").is_some();
        let sizes = [("always as made", !grows), ("with what plays it", grows)];
        rows.push(self.choice("grows", "Its size", &sizes));
        if grows {
            rows.extend(self.numbers(&PIECE_SIZE));
            let text = format!("(The unit or the blast here is {}.)", text(rounded(self.game, 0.01)));
            rows.push(self.row("sized_for:here", "", What::Note(text)));
        }
        rows.push(self.shows_on("Shows on"));
        rows.push(self.choice("seed", "Pattern", &[("another", false)]));
        rows.push(self.head("THE PIECE"));
        rows.push(self.row("piece:open", "", What::Button("Open it to change it".into())));
        rows.push(self.row("piece:own", "", What::Button("Make a separate copy for here".into())));
        rows
    }

    /// The rows of a layer that is a picture: what it is and how it looks, how
    /// many come and for how long, then how they fly.
    fn picture(&self, open: Option<&str>) -> Vec<Row> {
        let now = self.at("picture").and_then(|p| p.as_str());
        let all = every_picture().map(|p| (p.into(), now == Some(p))).collect();
        let mut rows = vec![self.head("PICTURE"), self.row("picture", "", What::Pictures(all))];

        let glows = self.glows();
        if now == Some("puff") {
            rows.push(self.head(if glows { "FLAMES IN IT" } else { "BILLOWS IN IT" }));
            rows.extend(self.numbers(&FLAMES));
            if self.number("flames").is_some_and(|v| v > 0.0) {
                let stay = self.layer["flames_stay"] == true;
                rows.extend(self.numbers(if stay { &FLAME_SIZE[1..] } else { &FLAME_SIZE[..1] }));
                rows.extend(self.numbers(&FLAME_MOVES));
                let thrown = self.layer["flames_thrown"] == true;
                let mut they = vec![("fly with the puff", !stay && !thrown), ("stay in the air", stay)];
                if !glows {
                    they.push(("are the burst's", thrown));
                }
                rows.push(self.choice("flames_stay", "They", &they));
            }
        } else if !["streak", "splash"].map(Some).contains(&now) {
            rows.push(self.head("HOW IT IS SHADED"));
            rows.extend(self.numbers(if glows { &SHADED[..2] } else { &SHADED[1..] }));
        }

        rows.push(self.head("COLOUR AND BRIGHTNESS"));
        let is = [("glowing", glows), ("lit by the sun", !glows)];
        rows.push(self.choice("emissive", "Is", &is));
        rows.extend(self.colored("color_start", "Colour, born", open));
        rows.extend(self.colored("color_end", "Colour, dying", open));
        rows.extend(self.curve("color_curve", "Colour over life", open));
        if glows {
            rows.extend(self.numbers(&GLOW[..2]));
            rows.extend(self.curve("emission_curve", "cd/m² over life", open));
        }
        rows.extend(self.numbers(&VARIES[1..]));
        rows.extend(self.numbers(&OPACITY));
        rows.extend(self.curve("opacity_curve", "Opacity over life", open));
        rows.extend(self.numbers(&LOOK[2..]));
        if glows {
            rows.extend(self.numbers(&GLOW[2..]));
        }

        rows.push(self.head("SIZE"));
        rows.extend(self.numbers(&LOOK[..2]));
        rows.extend(self.curve("size_curve", "Size over life", open));
        rows.extend(self.numbers(&VARIES[..1]));

        rows.push(self.head("HOW MANY, HOW LONG"));
        let comes = [("at once", !self.emits()), ("over time", self.emits())];
        rows.push(self.choice("comes", "Come", &comes));
        rows.extend(self.numbers(if self.emits() { &EMITTER } else { &BURST }));
        rows.extend(self.numbers(&TIMES));
        rows.extend(self.numbers(&PACE[..2]));
        let is = |key: &str| self.layer[key] == true;
        rows.push(match self.emits() {
            true => self.choice("also", "Also", &[("uneven times", is("uneven"))]),
            false => self.choice("also", "Also", &[("more when large", is("scaled"))]),
        });

        rows.push(self.head("HOW THEY FLY"));
        let aim = self.at("aim").and_then(|a| a.as_str()).unwrap_or(AIMS[0]);
        rows.push(self.choice("aim", "Toward", &AIMS.map(|a| (a, a == aim))));
        let cone = self.at("cone").is_some();
        rows.push(self.choice("within", "Spread", &[("loosely", !cone), ("in a cone", cone)]));
        rows.extend(self.numbers(if cone { &CONE[..] } else { &LOOSE[..] }));
        rows.extend(self.numbers(&PACE[2..]));
        rows.extend(self.numbers(&MOTION));

        // (What is wet the shader turns as it flies.)
        if !["streak", "splash"].map(Some).contains(&now) {
            rows.push(self.head("HOW THEY ARE TURNED"));
            let facing = self.at("facing").and_then(|a| a.as_str()).unwrap_or("any");
            let facings = FACINGS.map(|(name, is)| (name, is == facing));
            rows.push(self.choice("facing", "The picture is", &facings));
            if facing != "along" {
                rows.extend(self.numbers(&SPIN));
            }
        }

        rows.push(self.head("WHERE"));
        rows.extend(self.numbers(&HEIGHT));
        rows.push(self.shows_on("Shows on"));
        rows.push(self.choice("seed", "Pattern", &[("another", false)]));

        rows.push(self.head("LIGHT ON THE GROUND"));
        let lights = self.at("light").is_some();
        rows.push(self.choice("light", "Gives light", &[("yes", lights), ("no", !lights)]));
        if lights {
            rows.extend(self.colored("light.color", "Colour", open));
            rows.extend(self.numbers(&LIGHT));
        }
        rows
    }

    /// The panel's rows, with the levers of the colour or the curve `open`.
    pub fn rows(&self, open: Option<&str>) -> Vec<Row> {
        match self.of {
            Of::Layer if self.is_picture() => return self.picture(open),
            Of::Layer => {}
            Of::Piece => return self.piece(),
            Of::Beam => return self.line(open),
            _ => return self.part(open),
        }
        let mut rows = Vec::new();
        let head = |label: &str| self.head(label);
        let numbers = |all: &[Number]| self.numbers(all);
        let choice = |id: &str, label: &str, all: &[(&str, bool)]| self.choice(id, label, all);
        let colored = |id: &str, label: &str| self.colored(id, label, open);
        let flag = |key: &str| self.layer[key] == true;
        let (particles, stains) = (self.base.is_some(), self.layer.get("stain").is_some());

        rows.push(head("WHEN AND WHERE"));
        if particles || stains {
            rows.push(choice(
                "comes",
                "Comes",
                &[("at once", !self.emits()), ("over time", self.emits())],
            ));
        }
        if self.emits() {
            rows.extend(numbers(&EMITTER));
        } else if particles {
            rows.extend(numbers(&BURST));
        }
        rows.extend(numbers(&TIMES));
        if particles {
            rows.extend(numbers(&PLACED));
        } else if stains {
            rows.extend(numbers(&PLACED[..1]));
        }
        rows.push(self.shows_on("Shows on"));
        if particles {
            rows.push(choice(
                "also",
                "Also",
                &[
                    ("more when large", flag("scaled")),
                    ("uneven times", flag("uneven")),
                    ("follows unit", flag("follow")),
                    ("along the beam", flag("along")),
                    ("as the bolt lands", flag("arrives")),
                ],
            ));
            rows.push(choice("seed", "Pattern", &[("another", false)]));

            rows.push(head("LOOK"));
            let shape = self.at("shape").and_then(|s| s.as_str()).unwrap_or("puff");
            let shapes = ["puff", "streak", "splash"].map(|s| (s, s == shape));
            rows.push(choice("shape", "Shape", &shapes));
            let glows = self.glows();
            rows.push(choice("emissive", "Is", &[("lit", !glows), ("glowing", glows)]));
            rows.extend(colored("color_start", "Colour, born"));
            rows.extend(colored("color_end", "Colour, dying"));
            rows.extend(self.curve("color_curve", "Colour over life", open));
            rows.extend(numbers(&OPACITY));
            rows.extend(self.curve("opacity_curve", "Opacity over life", open));
            rows.extend(numbers(&LOOK[2..]));
            if glows {
                rows.extend(numbers(&GLOW[..2]));
                rows.extend(self.curve("emission_curve", "cd/m² over life", open));
                rows.extend(numbers(&GLOW[2..]));
            }
            rows.extend(numbers(&LOOK[..2]));
            rows.extend(self.curve("size_curve", "Size over life", open));

            rows.push(head("MOTION"));
            rows.extend(numbers(&PACE));
            let aim = self.at("aim").and_then(|a| a.as_str()).unwrap_or(AIMS[0]);
            rows.push(choice("aim", "Flies", &AIMS.map(|a| (a, a == aim))));
            let cone = self.at("cone").is_some();
            rows.push(choice("within", "Spreads", &[("loosely", !cone), ("in a cone", cone)]));
            rows.extend(if cone { numbers(&CONE) } else { numbers(&LOOSE) });
            rows.extend(numbers(&MOTION));

            rows.push(head("LIGHT"));
            let lights = self.at("light").is_some();
            rows.push(choice("light", "Gives light", &[("yes", lights), ("no", !lights)]));
            if lights {
                rows.extend(colored("light.color", "Colour"));
                rows.extend(numbers(&LIGHT));
            }
            return rows;
        }
        rows.push(head("LOOK"));
        if stains {
            rows.extend(colored("stain.color", "Colour"));
            rows.extend(numbers(&STAIN));
        } else if self.layer.get("scar").is_some() {
            rows.extend(numbers(&SCAR));
        } else if self.layer.get("blast").is_some() {
            rows.extend(numbers(&BLAST));
        } else if self.layer.get("line").is_some() {
            rows.extend(self.line(open));
        } else if self.layer.get("fire").is_some() {
            let look = self.at("fire.look").and_then(|s| s.as_str()).unwrap_or("fire");
            rows.push(choice("fire.look", "Is", &["fire", "flesh"].map(|s| (s, s == look))));
            rows.extend(colored("fire.tint", "Colour"));
            rows.extend(numbers(&FIRE));
        } else if self.layer.get("engine").is_some() {
            let text = "The plumes are each aircraft's own: `engines` and the plasma `exhaust` in the file.";
            rows.push(self.row("engine:where", "", What::Note(text.into())));
        }
        rows
    }

    /// Whether the layer itself says what the row `id` shows, and need not.
    fn says(&self, id: &str) -> bool {
        match id.split_once('.').map_or(id, |i| i.0) {
            _ if id.is_empty() || id.contains(':') || self.is_picture() => false,
            _ if self.of != Of::Layer && self.base.is_none() => false,
            top if self.inherits(top) => match id.split_once('.') {
                Some((_, key)) if key.parse::<usize>().is_err() => walk(self.layer, id).is_some(),
                _ => self.layer.get(top).is_some(),
            },
            "y" => self.layer.get("y").is_some(),
            "duration" => self.held && self.layer.get("duration").is_some(),
            _ => false,
        }
    }

    fn scale(&self, id: &str) -> Option<Scale> {
        let levers = [HUE, SATURATION, LIGHTNESS];
        let id = id.split_once(':').map_or(id, |i| i.1);
        let found = |all: &[&[Number]]| all.iter().flat_map(|l| l.iter()).find(|n| n.0 == id).map(|n| n.2);
        match self.of {
            Of::Layer | Of::Beam => {}
            Of::Piece => return found(&[&TIMES, &PIECE_SCALE, &PIECE_SIZE]),
            Of::Flare => {
                return found(&[
                    &FLARE_SHOT,
                    &FLARE_HELD,
                    &FLARE_SHAPE,
                    &PLASMA,
                    &HOT_SPOT,
                    &HOT_FOR,
                    &EMBER,
                    &HAZE,
                    &STIR,
                    &ARCS,
                    &FLARE_LIGHT,
                    &EMBER_LIGHT,
                    &levers,
                ]);
            }
            Of::Spray => return found(&[&SENT, &SPARK, &levers]),
            Of::Vapor => return found(&[&SENT, &VAPOR]),
            Of::Heat => return found(&[&HEAT]),
        }
        found(&[
            &TIMES[..],
            &BURST,
            &EMITTER,
            &PLACED,
            &LOOK,
            &VARIES,
            &FLAMES,
            &FLAME_SIZE,
            &FLAME_MOVES,
            &SHADED,
            &SPIN,
            &GLOW,
            &PACE,
            &LOOSE,
            &CONE,
            &MOTION,
            &POINT,
            &LIGHT,
            &SCAR,
            &BLAST,
            &STAIN,
            &LINE,
            &FIRE,
            &OPACITY,
            &levers,
        ])
    }

    /// The layer with the lever `id` at `pos`; `None`: that is where it is.
    pub fn slid(&self, id: &str, pos: f64) -> Option<Value> {
        let scale = self.scale(id)?;
        let is = self.rows(id.split_once(':').map(|i| i.0));
        let is = is.iter().find(|r| r.id == id).map(|r| &r.what);
        // (The lever is put where the value is, and says so.)
        match is? {
            What::Number { pos: is, .. } if *is != pos.round() as i64 => {}
            _ => return None,
        }
        self.set(id, scale.at(pos))
    }

    /// The layer with `text` typed in the row `id`; `None`: it says nothing.
    pub fn typed(&self, id: &str, text: &str) -> Option<Value> {
        let numbers = text.split([' ', ',', ';']).filter(|t| !t.is_empty());
        let numbers: Option<Vec<f64>> = numbers
            .map(|t| t.parse().ok().filter(|v: &f64| v.is_finite()))
            .collect();
        match numbers?[..] {
            [v] => self.set(id, self.scale(id)?.typed(v)),
            [r, g, b] if self.scale(id).is_none() => Some(self.recolored(id, [r, g, b].map(|v| v.clamp(0.0, 1000.0)))),
            _ => None,
        }
    }

    fn set(&self, id: &str, v: f64) -> Option<Value> {
        if let Some((id, lever)) = id.split_once(':').filter(|i| CURVE_KEYS.contains(&i.0)) {
            let mut at = self.point_at(id, self.point)?;
            at[usize::from(lever == "to")] = v;
            return self.moved(id, self.point, at);
        }
        if let Some((id, lever)) = id.split_once(':') {
            let (c, gamut) = (self.color(id), self.gamut(id));
            let ((hue, sat), y) = (hue_of(c), luminance(gamut, c));
            let c = match lever {
                // (A grey has no hue to turn.)
                "hue" => lit(gamut, hued(v, if sat < 0.01 { 0.5 } else { sat }), y),
                "sat" => lit(gamut, hued(hue, v), y),
                _ if y <= 1e-6 => [v; 3],
                _ => lit(gamut, c, v),
            };
            return Some(self.recolored(id, c));
        }
        let mut layer = self.layer.clone();
        let v = match self.of {
            Of::Layer | Of::Beam | Of::Piece if ABOVE.contains(&id) => v.max(0.01),
            Of::Flare | Of::Spray | Of::Heat if PART_ABOVE.contains(&id) => v.max(0.001),
            _ => v,
        };
        match (id, v) {
            // What a layer that says nothing has anyway.
            ("delay", 0.0) | ("scale", 1.0) => drop_key(&mut layer, id),
            ("count", _) if self.of == Of::Spray => self.put(&mut layer, id, json!(v.min(MOST_SPRAYED) as u32)),
            ("count", _) => self.put(&mut layer, id, json!(v as u32)),
            ("arcs.count", _) => self.put(&mut layer, id, json!(v.round() as u32)),
            ("spin.0", _) => self.put(&mut layer, "spin", json!([v, v.max(self.number("spin.1")?)])),
            ("spin.1", _) => self.put(&mut layer, "spin", json!([v.min(self.number("spin.0")?), v])),
            // The least stays the least.
            ("cone.0", _) => layer["cone"] = json!([v, v.max(self.number("cone.1")?)]),
            ("cone.1", _) => layer["cone"] = json!([v.min(self.number("cone.0")?), v]),
            _ => self.put(&mut layer, id, json!(v)),
        }
        Some(layer)
    }

    fn recolored(&self, id: &str, c: [f64; 3]) -> Value {
        let mut layer = self.layer.clone();
        let mut new: Vec<f64> = c.into();
        // Its opacity stays.
        new.extend(self.number(&format!("{id}.3")));
        self.put(&mut layer, id, json!(new));
        layer
    }

    /// The layer with `name` picked in the row `id`.
    pub fn picked(&self, id: &str, name: &str) -> Option<Value> {
        let mut layer = self.layer.clone();
        let l: &mut Map<_, _> = layer.as_object_mut()?;
        let toggle = |l: &mut Map<String, Value>, key: &str| {
            if l.remove(key).is_none_or(|v| v != true) {
                l.insert(key.into(), true.into());
            }
        };
        match id {
            "comes" if (name == "over time") == self.emits() => return None,
            "comes" if name == "over time" => {
                l.remove("count");
                l.insert("rate".into(), json!(10.0));
                if !self.held {
                    l.insert("duration".into(), json!(1.0));
                }
            }
            "comes" => {
                for key in ["rate", "duration", "uneven"] {
                    l.remove(key);
                }
                if self.base.is_some() {
                    l.insert("count".into(), json!(10));
                }
            }
            "on" => {
                let was = l.get("on").and_then(|on| on.as_array()).cloned();
                let was = was.unwrap_or_else(|| self.surfaces().iter().map(|&s| Value::from(s)).collect());
                let on = (self.surfaces().iter().copied()).filter(|s| was.iter().any(|w| w == s) != (*s == name));
                let on: Vec<&str> = on.collect();
                match on.len() {
                    // On none it never shows.
                    0 => return None,
                    n if n == self.surfaces().len() => drop(l.remove("on")),
                    _ => drop(l.insert("on".into(), json!(on))),
                }
            }
            "also" => {
                let key = match name {
                    "more when large" => "scaled",
                    "uneven times" => "uneven",
                    "follows unit" => "follow",
                    "along the beam" => "along",
                    "as the bolt lands" => "arrives",
                    _ => return None,
                };
                toggle(l, key);
            }
            "picture" => {
                // (What only the other kind of picture has.)
                let gone: &[&str] = match name {
                    "puff" => &["heat", "relief"],
                    "streak" | "splash" => &[
                        "flames",
                        "flame_size",
                        "flame_rise",
                        "flames_stay",
                        "flames_thrown",
                        "heat",
                        "wear",
                        "relief",
                    ],
                    _ => &[
                        "flames",
                        "flame_size",
                        "flame_rise",
                        "flame_fine",
                        "flames_stay",
                        "flames_thrown",
                    ],
                };
                for key in gone {
                    l.remove(*key);
                }
                l.insert("picture".into(), name.into());
            }
            "flames_stay" => {
                l.remove("flames_stay");
                l.remove("flames_thrown");
                match name {
                    "stay in the air" => drop(l.insert("flames_stay".into(), true.into())),
                    "are the burst's" => drop(l.insert("flames_thrown".into(), true.into())),
                    _ => {}
                }
            }
            "grows" if (name == "with what plays it") == l.contains_key("sized_for") => return None,
            // As large here as it is now.
            "grows" if name == "with what plays it" => {
                l.insert("sized_for".into(), json!(rounded(self.game.max(0.01), 0.001)));
            }
            "grows" => drop(l.remove("sized_for")),
            "facing" => {
                let facing = FACINGS.iter().find(|f| f.0 == name)?.1;
                self.put(&mut layer, id, facing.into());
            }
            "aim" if name == AIMS[0] => drop(l.remove("aim")),
            "aim" => drop(l.insert("aim".into(), name.into())),
            "within" if name == "loosely" => drop(l.remove("cone")),
            "within" if l.contains_key("cone") => return None,
            "within" => drop(l.insert("cone".into(), json!([0.0, 30.0]))),
            "seed" => {
                let seed = self.number("seed").unwrap_or(0.0) as u32;
                l.insert("seed".into(), another(seed).into());
            }
            "light" if name == "no" => match self.base.and_then(|b| b.get("light")) {
                Some(light) if !light.is_null() => drop(l.insert("light".into(), Value::Null)),
                _ => drop(l.remove("light")),
            },
            "light" if self.at("light").is_none() => {
                l.remove("light");
                if self.base.and_then(|b| b.get("light")).is_none_or(Value::is_null) {
                    let (gamut, c) = (self.gamut("light"), self.color("color_start"));
                    let light = json!({
                        "color": lit(gamut, c, 1.0), "intensity": 1e6, "range": 20.0, "size": 4.0,
                        "height": 2.0, "life": 0.5, "flicker": 0.0,
                    });
                    l.insert("light".into(), light);
                }
            }
            "light" => return None,
            "emissive" => {
                let glows = name == "glowing";
                self.put(&mut layer, "emissive", glows.into());
                let dark = |k| self.number(k).unwrap_or(0.0) <= 0.0;
                if glows && dark("emission.0") && dark("emission.1") {
                    // How bright it is says its emission from now on.
                    self.put(&mut layer, "emission", json!([10000.0, 1000.0]));
                    for id in ["color_start", "color_end"] {
                        let c = lit(self.gamut(id), self.color(id), 1.0);
                        let a = self.number(&format!("{id}.3")).unwrap_or(1.0);
                        self.put(&mut layer, id, json!([c[0], c[1], c[2], a]));
                    }
                }
            }
            "shape" => {
                // (A kind that names none is of puffs.)
                let base = self.base.map(|b| {
                    let mut b = b.clone();
                    if b.get("shape").is_none() {
                        b["shape"] = "puff".into();
                    }
                    b
                });
                put(&mut layer, base.as_ref(), id, name.into());
            }
            "line.muzzle" | "line.impact" if name == "none" => {
                drop_key(&mut layer["line"], &id[5..]);
            }
            "middle" if (name == "its own") == self.at("color").is_some() => return None,
            "middle" if name == "its own" => {
                // (Where it hid the other's, that is back.)
                l.remove("color");
                if self.base.and_then(|b| b.get("color")).is_none_or(Value::is_null) {
                    l.insert("color".into(), json!(self.color("hot")));
                }
            }
            "middle" => match self.base.and_then(|b| b.get("color")) {
                Some(c) if !c.is_null() => drop(l.insert("color".into(), Value::Null)),
                _ => drop(l.remove("color")),
            },
            "spark.lands" => put(&mut layer, None, id, (name == "comes to rest").into()),
            "line.beam" | "line.plasma" | "line.muzzle" | "line.impact" | "fire.look" | "of" => {
                put(&mut layer, None, id, name.into());
            }
            _ if let Some((id, "name")) = id.split_once(':') => {
                let v = if name == "straight" { Value::Null } else { name.into() };
                self.put_curve(&mut layer, id, v);
            }
            _ => {
                // A colour of the palette.
                let (hue, sat) = name.split_once(',')?;
                let (gamut, y) = (self.gamut(id), luminance(self.gamut(id), self.color(id)));
                let c = lit(gamut, hued(hue.parse().ok()?, sat.parse().ok()?), y);
                return Some(self.recolored(id, c));
            }
        }
        Some(layer)
    }

    /// The layer with the row `id` back to what its kind says.
    pub fn reset(&self, id: &str) -> Option<Value> {
        let mut layer = self.layer.clone();
        match id.split_once('.') {
            Some((top, key)) if key.parse::<usize>().is_err() => {
                drop_key(&mut layer[top], key);
                if layer[top].as_object().is_some_and(Map::is_empty) {
                    drop_key(&mut layer, top);
                }
            }
            split => drop_key(&mut layer, split.map_or(id, |s| s.0)),
        }
        Some(layer)
    }
}

/// Another seed than `seed`.
pub fn another(seed: u32) -> u32 {
    let h = seed.wrapping_add(0x9e37_79b9);
    (h ^ h >> 15).wrapping_mul(0x85eb_ca6b)
}

/// What starts the name of a picture, among what a layer can be made of.
pub const PICTURE: &str = "picture:";

/// A new layer of the picture `name`: one that is seen, to change from there.
fn pictured(name: &str) -> Value {
    // Colours are BT.709; a glow's say no more than its hue.
    let (flash, fire, dying) = ([1.0, 0.85, 0.6, 1.0], [1.0, 0.55, 0.2, 1.0], [1.0, 0.2, 0.04, 0.0]);
    let lit = |born: [f64; 4], dying: [f64; 4]| {
        json!({"count": 6, "emissive": false, "emission": [0.0, 0.0], "color_start": born, "color_end": dying,
            "size": [1.5, 5.0], "life": [1.0, 2.0], "speed": [1.0, 4.0], "up": 0.5, "spread": 0.5, "drag": 1.5,
            "fade_in": 0.1, "size_vary": 0.3})
    };
    let mut layer = match name {
        "flash" | "glow" | "ring" => {
            json!({"count": 1, "color_start": flash, "color_end": dying, "size": [2.0, 5.0], "life": [0.12, 0.12],
                "emission": [40000.0, 4000.0]})
        }
        "fireball" | "flame" => {
            json!({"count": 6, "color_start": fire, "color_end": dying, "size": [1.5, 4.0], "life": [0.3, 0.6],
                "speed": [2.0, 6.0], "up": 0.5, "spread": 0.5, "drag": 3.0, "emission": [20000.0, 1500.0],
                "cover": 0.5, "size_vary": 0.3, "bright_vary": 0.3})
        }
        "sparks" | "embers" => {
            json!({"count": 2, "color_start": fire, "color_end": dying, "size": [2.0, 6.0], "life": [0.3, 0.5],
                "emission": [40000.0, 4000.0]})
        }
        "spark" => {
            json!({"count": 16, "facing": "along", "color_start": fire, "color_end": dying, "size": [0.8, 0.3],
                "life": [0.3, 0.8], "speed": [10.0, 30.0], "up": 0.5, "gravity": 18.0, "drag": 1.0,
                "emission": [40000.0, 5000.0], "size_vary": 0.5, "bright_vary": 0.5})
        }
        "dirt" => {
            let mut dirt = lit([0.12, 0.09, 0.06, 1.0], [0.2, 0.16, 0.11, 0.0]);
            for (key, v) in [
                ("facing", json!("upright")),
                ("speed", json!([5.0, 12.0])),
                ("up", json!(0.9)),
                ("gravity", json!(12.0)),
                ("life", json!([0.7, 1.1])),
                ("fade_in", json!(0.0)),
            ] {
                dirt[key] = v;
            }
            dirt
        }
        "dust" => lit([0.42, 0.3, 0.2, 0.6], [0.5, 0.4, 0.3, 0.0]),
        "streak" | "splash" => {
            let mut wet = lit([0.5, 0.55, 0.6, 1.0], [0.5, 0.55, 0.6, 1.0]);
            let size = if name == "streak" {
                json!([0.4, 0.3])
            } else {
                json!([0.8, 2.5])
            };
            for (key, v) in [
                ("size", size),
                ("life", json!([0.4, 0.8])),
                ("speed", json!([3.0, 8.0])),
                ("gravity", json!(9.8)),
                ("fade_in", json!(0.0)),
                ("size_vary", json!(0.4)),
            ] {
                wet[key] = v;
            }
            wet
        }
        "smoke" | "wisps" | "puff" => lit([0.08, 0.075, 0.07, 0.8], [0.3, 0.3, 0.3, 0.0]),
        _ => json!({"count": 1}),
    };
    layer["picture"] = name.into();
    layer
}

/// The pictures a layer may have: the content's, then those the shader draws.
pub fn every_picture() -> impl Iterator<Item = &'static str> {
    pictures().iter().map(|p| &*p.name).chain(DRAWN.iter().map(|d| d.0))
}

/// A new layer of `what`: a picture ([`PICTURE`] and its name), a piece
/// ([`PIECE`] and its name), or one of [`MARKS`].
pub fn layer_of(what: &str) -> Value {
    match what {
        "scar" => json!({"scar": 1.0, "on": ["ground"]}),
        "blast" => json!({"blast": 1.0, "on": ["water"]}),
        what if let Some(piece) = what.strip_prefix(PIECE) => json!({"piece": piece}),
        what if let Some(picture) = what.strip_prefix(PICTURE) => pictured(picture),
        _ => json!({"stain": {"radius": 1.0, "color": [0.05, 0.02, 0.01], "life": 20.0}, "on": ["ground"]}),
    }
}

/// The layers to add that are not of particles.
pub const MARKS: [&str; 3] = ["scar", "blast", "stain"];

/// Whether a change of the row `id` shows at once on what is in the air (the GPU
/// looks these up as it draws), and as it would had it been so from the start.
pub fn is_live(of: Of, id: &str) -> bool {
    match of {
        Of::Layer => {}
        // (A spark's end is set as it leaves.)
        Of::Spray => return id.starts_with("spark.") && !id.starts_with("spark.life"),
        Of::Flare => return true,
        Of::Piece | Of::Beam | Of::Vapor | Of::Heat => return false,
    }
    let top = id.split(['.', ':']).next().unwrap_or_default();
    LOOK_KEYS.contains(&top) && !["life", "speed", "up", "spread", "gravity", "drag"].contains(&top)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fire() -> Value {
        json!({
            "name": "fire", "gamut": "p3", "color_start": [2.125, 0.726, 0.145, 0.9],
            "color_end": [3.784, 0.189, 0.032, 0.0], "size": [5.0, 11.0], "life": [0.35, 0.9],
            "speed": [3.0, 14.0], "up": 0.55, "spread": 3.0, "gravity": -9.0, "drag": 2.0,
            "emissive": true, "emission": [20205.0, 3244.0], "cover": 0.5, "fade_in": 0.08,
            "light": {"color": [1.95, 0.72, 0.2], "intensity": 3170000.0, "range": 40.0, "size": 10.0,
                "height": 4.0, "life": 1.2, "flicker": 0.35}
        })
    }

    fn knobs<'a>(layer: &'a Value, base: Option<&'a Value>) -> Knobs<'a> {
        Knobs {
            layer,
            base,
            held: false,
            beams: &[],
            plasmas: &[],
            bursts: &[],
            curves: &Value::Null,
            point: 0,
            of: Of::Layer,
            game: 1.0,
            end: End::default(),
        }
    }

    fn near(a: f64, b: f64, by: f64) -> bool {
        (a - b).abs() <= by
    }

    #[test]
    fn a_lever_shows_where_a_value_is_and_comes_back_to_it() {
        for (_, name, scale) in [
            &TIMES[..],
            &BURST,
            &EMITTER,
            &PLACED,
            &LOOK,
            &GLOW,
            &PACE,
            &LOOSE,
            &CONE,
            &MOTION,
            &POINT,
            &LIGHT,
            &LINE,
        ]
        .concat()
        {
            for pos in 0..=1000 {
                let v = scale.at(f64::from(pos));
                let back = scale.pos(v);
                // Whole numbers have fewer places than the lever.
                let by = if matches!(scale, Whole { .. }) { 71 } else { 2 };
                assert!((back - i64::from(pos)).abs() <= by, "{name}: {pos} is {v}, {back}");
                assert!(near(scale.at(back as f64), v, v.abs() * 0.02 + 0.07), "{name}: {pos}");
            }
            assert_eq!(scale.pos(-1e9), 0);
        }
        // What is shown is short.
        assert_eq!(text(times(10.0, 1e6).at(617.0)), "12110");
        assert_eq!(text(SHARE.at(333.0)), "0.333");
    }

    #[test]
    fn a_layer_says_only_what_its_kind_does_not() {
        let (base, layer) = (fire(), json!({"particles": "fire", "count": 6, "scale": 0.1}));
        let k = knobs(&layer, Some(&base));
        // The lever put where the value is changes nothing.
        for r in k.rows(Some("color_start")) {
            if let What::Number { pos, .. } = r.what {
                assert_eq!(k.slid(&r.id, pos as f64), None, "{}", r.id);
            }
            assert!(!r.own, "{}", r.id);
        }
        let own = k.typed("life.1", "1.5").unwrap();
        assert_eq!(own["life"], json!([0.35, 1.5]));
        let of = knobs(&own, Some(&base));
        assert!(of.rows(None).iter().all(|r| r.own == r.id.starts_with("life")));
        assert_eq!(of.typed("life.1", "0.9").unwrap(), layer, "back at its kind's");
        assert_eq!(of.reset("life.0").unwrap(), layer);
        // Of the light it says the one value.
        let own = k.typed("light.range", "12").unwrap();
        assert_eq!(own["light"], json!({"range": 12.0}));
        assert_eq!(knobs(&own, Some(&base)).reset("light.range").unwrap(), layer);
        let own = k.picked("light", "no").unwrap();
        assert_eq!(own["light"], Value::Null);
        let of = knobs(&own, Some(&base));
        assert!(!of.rows(None).iter().any(|r| r.id == "light.range"));
        assert_eq!(of.picked("light", "yes").unwrap(), layer);
        // The layer's own values.
        assert_eq!(k.typed("count", "40").unwrap()["count"], json!(40));
        assert_eq!(k.typed("scale", "1").unwrap().get("scale"), None);
        assert_eq!(k.typed("up", "7").unwrap()["up"], json!(1.0));
        assert_eq!(k.typed("size.0", "x"), None);
        assert_eq!(k.typed("size.0", "1 2 3"), None);
    }

    #[test]
    fn a_curve_is_bent_by_its_points() {
        let named = json!({"pop": [[0, 0], [0.2, 1], [1, 0.5]]});
        let (base, layer) = (fire(), json!({"particles": "fire", "count": 6}));
        let of = |layer, base, point| Knobs {
            curves: &named,
            point,
            ..knobs(layer, Some(base))
        };
        let k = of(&layer, &base, 0);
        assert_eq!(k.curve_named("size_curve"), "straight");
        // A point more lies on it, half way, and is moved from there.
        let (more, at) = k.more("size_curve", None).unwrap();
        assert_eq!(
            (&more["size_curve"], at),
            (&json!([[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]]), 1)
        );
        let k = of(&more, &base, 1);
        let bent = k.moved("size_curve", 1, [0.2, 1.7]).unwrap();
        assert_eq!(bent["size_curve"][1], json!([0.2, 1.0]));
        assert_eq!(
            k.typed("size_curve:to", "0.9").unwrap()["size_curve"][1],
            json!([0.5, 0.9])
        );
        // Not past the ones next to it.
        assert_eq!(
            k.moved("size_curve", 1, [2.0, 0.5]).unwrap()["size_curve"][1][0],
            json!(0.99)
        );
        assert_eq!(
            k.moved("size_curve", 0, [0.7, 0.0]).unwrap()["size_curve"][0][0],
            json!(0.49)
        );
        assert_eq!(k.moved("size_curve", 1, [0.5, 0.5]), None, "where it is");
        assert_eq!(k.less("size_curve", 1).unwrap(), layer, "straight again");
        assert_eq!(of(&layer, &base, 0).less("size_curve", 1), None);
        // The graph has a dot a point, its top the value at death.
        let of_bent = of(&bent, &base, 1);
        let rows = of_bent.rows(Some("size_curve"));
        let dots = rows.iter().find_map(|r| match &r.what {
            What::Graph { dots, .. } => Some(dots.clone()),
            _ => None,
        });
        let [w, h] = GRAPH;
        assert_eq!(dots.unwrap(), [(0.0, h, false), (0.2 * w, 0.0, true), (w, 0.0, false)]);
        // A named one, until a point of it is moved.
        let k = of(&layer, &base, 0);
        let pop = k.picked("size_curve:name", "pop").unwrap();
        assert_eq!(pop["size_curve"], json!("pop"));
        let k = of(&pop, &base, 0);
        assert_eq!(
            (k.curve_named("size_curve"), k.points("size_curve")[1]),
            ("pop", [0.2, 1.0])
        );
        let own = k.moved("size_curve", 2, [1.0, 0.3]).unwrap();
        assert_eq!(own["size_curve"], json!([[0.0, 0.0], [0.2, 1.0], [1.0, 0.3]]));
        // Straight where the kind has a curve is said; its kind's is not.
        let mut curved = base.clone();
        curved["size_curve"] = json!("pop");
        let k = of(&layer, &curved, 0);
        let straight = k.picked("size_curve:name", "straight").unwrap();
        assert_eq!(straight["size_curve"], Value::Null);
        assert!(straight.get("size_curve").is_some());
        let k = of(&straight, &curved, 0);
        assert_eq!(k.curve_named("size_curve"), "straight");
        assert_eq!(k.picked("size_curve:name", "pop").unwrap(), layer);
        assert_eq!(k.reset("size_curve").unwrap(), layer);
    }

    #[test]
    fn a_layer_is_aimed() {
        let (base, layer) = (fire(), json!({"particles": "fire", "count": 6}));
        let k = knobs(&layer, Some(&base));
        let has = |k: &Knobs, id: &str| k.rows(None).iter().any(|r| r.id == id);
        assert!(has(&k, "up") && !has(&k, "cone.0"));
        let back = k.picked("aim", "back").unwrap();
        assert_eq!(back["aim"], json!("back"));
        assert_eq!(knobs(&back, Some(&base)).picked("aim", "up").unwrap(), layer);
        let cone = k.picked("within", "in a cone").unwrap();
        let k = knobs(&cone, Some(&base));
        assert!(has(&k, "cone.0") && !has(&k, "up"));
        assert_eq!(k.typed("cone.0", "45").unwrap()["cone"], json!([45.0, 45.0]));
        assert_eq!(k.typed("cone.1", "200").unwrap()["cone"], json!([0.0, 180.0]));
        assert_eq!(k.picked("within", "loosely").unwrap(), layer);
    }

    #[test]
    fn a_colour_changes_its_hue_and_not_its_brightness() {
        let (base, layer) = (fire(), json!({"particles": "fire", "count": 6}));
        let k = knobs(&layer, Some(&base));
        let y = |c: &Value| luminance(Gamut::P3, color(Some(c)).unwrap());
        for new in [
            k.picked("color_start", "120,0.92").unwrap(),
            k.slid("color_start:hue", 700.0).unwrap(),
            k.typed("color_start:sat", "0.2").unwrap(),
        ] {
            let c = &new["color_start"];
            assert!(near(y(c), y(&base["color_start"]), 0.02), "{c}");
            assert_eq!(c[3], json!(0.9), "its opacity stays");
        }
        let (hue, sat) = hue_of(color(k.picked("color_end", "240,0.7").unwrap().get("color_end")).unwrap());
        assert!(near(hue, 240.0, 1.0) && near(sat, 0.7, 0.01), "{hue} {sat}");
        for (h, s) in [(0.0, 1.0), (50.0, 0.3), (199.0, 0.9), (359.0, 0.5)] {
            let (hue, sat) = hue_of(hued(h, s));
            assert!(near(hue, h, 1e-6) && near(sat, s, 1e-6));
        }
        // Raw numbers, as they are.
        let c = k.typed("color_start", "2.5, 0.5 0").unwrap();
        assert_eq!(c["color_start"], json!([2.5, 0.5, 0.0, 0.9]));
        assert_eq!(css([1.0, 0.0, 0.5]), "rgb(255,0,188)");
        assert_eq!(palette().len(), 72);
    }

    #[test]
    fn a_soft_puff_has_flames_until_it_is_another_picture() {
        let base = crate::effects::blank();
        let ids = |l: &Value| {
            knobs(l, Some(base))
                .rows(None)
                .into_iter()
                .map(|r| r.id)
                .collect::<Vec<_>>()
        };
        let has = |l: &Value, id: &str| ids(l).iter().any(|i| i == id);
        let soft = json!({"picture": "puff", "count": 4});
        assert!(has(&soft, "flames") && !has(&soft, "flame_size") && !has(&soft, "heat"));
        let burns = json!({"picture": "puff", "count": 4, "flames": 0.7, "wear": 0.3});
        assert!(
            ["flame_size", "flame_rise", "flame_fine", "wear", "flames_stay"]
                .iter()
                .all(|id| has(&burns, id))
        );
        // (What is not said is what the shader is told.)
        let k = knobs(&burns, Some(base));
        let size = k.rows(None).into_iter().find(|r| r.id == "flame_size").unwrap();
        assert!(matches!(size.what, What::Number { ref text, .. } if text == "0.4"));
        let stay = k.picked("flames_stay", "stay in the air").unwrap();
        assert_eq!(stay["flames_stay"], true);
        assert_eq!(
            knobs(&stay, Some(base))
                .picked("flames_stay", "fly with the puff")
                .unwrap(),
            burns
        );
        let mut water = burns.clone();
        water["emissive"] = false.into();
        let thrown = knobs(&water, Some(base))
            .picked("flames_stay", "are the burst's")
            .unwrap();
        assert_eq!(thrown["flames_thrown"], true);
        let back = knobs(&thrown, Some(base))
            .picked("flames_stay", "stay in the air")
            .unwrap();
        assert!(back["flames_stay"] == true && back.get("flames_thrown").is_none());
        let other = knobs(&stay, Some(base)).picked("picture", "flame").unwrap();
        assert_eq!(other, json!({"picture": "flame", "count": 4, "wear": 0.3}));
        assert!(has(&other, "heat") && !has(&other, "flames"));
    }

    #[test]
    fn what_is_picked_makes_layers_the_parser_takes() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../games/skirmish/content/data/effects.json"
        );
        let mut file: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        // (What a gun's shot flies as must keep its bolt; here every layer goes.)
        for e in file["effects"].as_array_mut().unwrap() {
            e.as_object_mut().unwrap().remove("flies");
        }
        let names = |section: &str| -> Vec<String> { file[section].as_object().unwrap().keys().cloned().collect() };
        let (beams, plasmas, bursts) = (names("beams"), names("plasmas"), names("bursts"));
        let mut tried = 0;
        let effects = file["effects"].as_array().unwrap();
        let mut lists: Vec<_> = (0..effects.len()).map(|e| format!("/effects/{e}")).collect();
        lists.extend(
            file["pieces"]
                .as_object()
                .unwrap()
                .keys()
                .map(|p| format!("/pieces/{p}")),
        );
        for at in &lists {
            let list = file.pointer(at).unwrap();
            let piece = at.strip_prefix("/pieces/");
            let has =
                |e: &&Value| (e["layers"].as_array().unwrap().iter()).any(|l| piece.is_some_and(|p| l["piece"] == p));
            let mut by = effects.iter().filter(has);
            let held = list["held"] == true || by.next().is_some_and(|e| e["held"] == true);
            let mut layers = list["layers"].as_array().unwrap().clone();
            if at == "/pieces/cannon_hit" {
                layers.extend(every_picture().map(|p| layer_of(&format!("{PICTURE}{p}"))));
                layers.extend(MARKS.map(layer_of));
            }
            if at == "/effects/0" {
                // (One that every effect may have, always as large.)
                layers.push(layer_of(&format!("{PIECE}cannon_hit")));
            }
            for layer in &layers {
                let k = Knobs {
                    layer,
                    base: layer.get("picture").map(|_| crate::effects::blank()),
                    held,
                    beams: &beams,
                    plasmas: &plasmas,
                    bursts: &bursts,
                    curves: &file["curves"],
                    point: 1,
                    of: if layer.get("piece").is_some() {
                        Of::Piece
                    } else {
                        Of::Layer
                    },
                    game: 6.0,
                    end: End::default(),
                };
                // Every lever at both its ends and half way, every choice.
                let mut all = Vec::new();
                let opened = CURVE_KEYS.iter().flat_map(|id| k.rows(Some(id)));
                for row in k
                    .rows(None)
                    .into_iter()
                    .chain(opened.filter(|r| r.id.contains("_curve:")))
                {
                    match &row.what {
                        What::Number { .. } => all.extend([0.0, 500.0, 1000.0].map(|p| k.slid(&row.id, p))),
                        What::Choice(_) if row.id.ends_with(":point") => {
                            let id = row.id.trim_end_matches(":point");
                            all.extend([k.more(id, None).map(|m| m.0), k.less(id, 1)]);
                        }
                        What::Choice(names) => all.extend(names.iter().map(|n| k.picked(&row.id, &n.0))),
                        What::Color { .. } => all.push(k.picked(&row.id, "200,0.7")),
                        _ => {}
                    }
                    all.extend(row.own.then(|| k.reset(&row.id)));
                }
                let mut file = file.clone();
                let new: Vec<Value> = all.into_iter().flatten().collect();
                tried += new.len();
                // Few at once: each is a kind of its own.
                for some in new.chunks(100) {
                    file.pointer_mut(at).unwrap()["layers"] = json!(some);
                    if let Err(e) = crate::effects::Catalogue::read(&file) {
                        panic!("{layer}: {e}");
                    }
                }
            }
        }
        assert!(tried > 2000, "{tried}");
    }

    #[test]
    fn an_edit_that_shows_in_the_air_is_told_from_one_that_does_not() {
        for id in [
            "color_start:hue",
            "size.1",
            "emission.0",
            "light.range",
            "size_curve:at",
        ] {
            assert!(is_live(Of::Layer, id), "{id}");
        }
        for id in ["life.0", "gravity", "count", "speed.1", "aim", "cone.1", "within"] {
            assert!(!is_live(Of::Layer, id), "{id}");
        }
    }

    #[test]
    fn every_lever_of_a_burst_makes_one_the_parser_takes() {
        use crate::bursts::Burst;
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../games/skirmish/content/");
        let file = std::fs::read(format!("{dir}{}", crate::effects::FILE)).unwrap();
        let file: Value = serde_json::from_slice(&file).unwrap();
        let names = |s: &str| -> Vec<String> {
            match &file[s] {
                Value::Array(all) => all.iter().map(|k| k["name"].as_str().unwrap().into()).collect(),
                all => all.as_object().unwrap().keys().cloned().collect(),
            }
        };
        let (sparks, kinds) = (names("sparks"), names("particles"));
        let mut made = 0;
        for name in ["steady_impact", "beam_impact", "blaster_muzzle"] {
            let b = Burst::read(&file, name).unwrap();
            for (part, held) in b.parts().into_iter().flat_map(|p| [(p, false), (p, true)]) {
                let (layer, base) = b.edited(part, &file);
                let k = Knobs {
                    held,
                    of: part.of(),
                    end: End {
                        gun: name.ends_with("muzzle"),
                        sparks: &sparks,
                        kinds: &kinds,
                        like: "another",
                        own_list: b.own_list(part),
                        others: &sparks,
                        hits: "water",
                    },
                    ..knobs(&layer, base.as_ref())
                };
                let shut = k.rows(None);
                let colors = shut.iter().filter(|r| matches!(r.what, What::Color { .. }));
                let mut rows: Vec<Row> = colors.flat_map(|r| k.rows(Some(&r.id))).collect();
                rows.extend(shut.iter().cloned());
                let mut ids: Vec<_> = shut.iter().map(|r| &r.id).filter(|i| !i.is_empty()).collect();
                ids.sort();
                let n = ids.len();
                ids.dedup();
                assert_eq!(ids.len(), n, "{name} {part:?}: two rows of one name");
                let mut all = Vec::new();
                for row in rows {
                    match &row.what {
                        What::Number { .. } => {
                            assert!(k.scale(&row.id).is_some(), "{name} {part:?}: no lever for {}", row.id);
                            let at = [0.0, 1.0, 500.0, 1000.0].map(|pos| k.slid(&row.id, pos));
                            all.extend(at.into_iter().flatten().map(|v| (row.id.clone(), v)));
                        }
                        What::Choice(names) => {
                            let picked = names.iter().filter_map(|n| k.picked(&row.id, &n.0));
                            all.extend(picked.map(|v| (row.id.clone(), v)));
                        }
                        What::Palette => all.extend(k.picked(&row.id, "120,0.7").map(|v| (row.id.clone(), v))),
                        _ => {}
                    }
                }
                for (id, mut v) in all {
                    let mut file = file.clone();
                    if let Some(spark) = v.as_object_mut().unwrap().remove("spark")
                        && id.starts_with("spark.")
                    {
                        file["sparks"][v["of"].as_str().unwrap()] = spark;
                    }
                    file["bursts"][name] = b.with(part, v);
                    let read = crate::effects::Catalogue::read(&file);
                    assert!(read.is_ok(), "{name} {part:?} {id}: {:?}", read.err());
                    made += 1;
                }
            }
        }
        assert!(made > 500, "{made}");
    }
}
