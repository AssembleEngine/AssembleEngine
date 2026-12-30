//! The client's settings: one table, [`TABLE`], of everything the command
//! line can say. `--help`, the command line's reader and the game's menu
//! (`ae_ui_sdk::Setting`) all come from it, so an option added here is in the
//! three of them.
//!
//! What was said is kept as it was said ([`Args`]: names and texts, in
//! order), from the command line and then from a menu, and [`Args::options`]
//! makes a match's [`Options`] of it from nothing each time: a match begun
//! from the menu is the one the same options on the command line begin.

use super::*;
use ae_net::Invite;
use ae_ui_sdk::{Applies, Setting, SettingKind};
use std::fmt::Display;
use std::str::FromStr;

/// What the settings said, before the packages, the map and the game's
/// defaults fill in the rest ([`finish`]).
#[derive(Default)]
struct Draft {
    o: Options,
    observer_given: bool,
    units_given: bool,
    tileset_given: bool,
    battle: bool,
    battle2: bool,
    crater_scale: Option<f64>,
    trust_images: bool,
    connect: Option<std::net::SocketAddr>,
    invite: Option<Invite>,
    ev100_given: bool,
    auto: Option<bool>,
}

/// One setting of the table.
struct Def {
    /// `--NAME`, and for a switch that is on unless said otherwise
    /// `--no-NAME`.
    name: &'static str,
    group: Group,
    kind: Kind,
    help: &'static str,
    /// Takes effect in a running match ([`crate::menu::Live`]).
    live: bool,
    set: fn(&mut Draft, &str) -> Result<()>,
    /// Its text in options with nothing said (empty: decided later).
    default: fn(&Options) -> String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Group {
    Game,
    Network,
    Content,
    Sound,
    Display,
    Graphics,
    Light,
    Water,
    Decals,
    Units,
    Performance,
    Debug,
    /// The run itself rather than how it plays: the command line's alone.
    Run,
    Capture,
    Bench,
}

impl Group {
    const ALL: [Self; 15] = [
        Self::Game,
        Self::Network,
        Self::Content,
        Self::Sound,
        Self::Display,
        Self::Graphics,
        Self::Light,
        Self::Water,
        Self::Decals,
        Self::Units,
        Self::Performance,
        Self::Debug,
        Self::Run,
        Self::Capture,
        Self::Bench,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::Game => "game",
            Self::Network => "network",
            Self::Content => "content",
            Self::Sound => "sound",
            Self::Display => "display",
            Self::Graphics => "graphics",
            Self::Light => "light",
            Self::Water => "water",
            Self::Decals => "decals",
            Self::Units => "units",
            Self::Performance => "performance",
            Self::Debug => "debug",
            Self::Run => "run",
            Self::Capture => "capture",
            Self::Bench => "bench",
        }
    }

    /// A menu may offer it: it has the client play in another way, not do
    /// something else than play.
    fn offered(self) -> bool {
        !matches!(self, Self::Run | Self::Capture | Self::Bench)
    }
}

#[derive(Clone, Copy)]
enum Kind {
    Switch,
    Whole(Option<f64>, Option<f64>),
    Number(Option<f64>, Option<f64>),
    Choice(&'static [&'static str]),
    /// Text, called this in `--help`.
    Text(&'static str),
    /// Said any number of times.
    List(&'static str),
}

/// A flag that is another setting's value.
const ALIASES: [(&str, &str, &str); 5] = [
    ("no-audio", "sound", "false"),
    ("mailbox", "vsync", "false"),
    ("fifo", "vsync", "true"),
    ("particles-half", "particles-full", "false"),
    ("rcsm-force", "rcsm-adaptive", "false"),
];

fn number<T: FromStr>(text: &str) -> Result<T> {
    text.parse()
        .ok()
        .with_context(|| format!("expected a number, not {text:?}"))
}

fn switch(text: &str) -> Result<bool> {
    match text {
        "true" => Ok(true),
        "false" => Ok(false),
        _ => bail!("expected true or false, not {text:?}"),
    }
}

/// The one of `values` that `text` names.
fn pick<T: Copy>(text: &str, values: &[(&str, T)]) -> Result<T> {
    let found = values.iter().find(|(name, _)| *name == text);
    found.map(|(_, value)| *value).with_context(|| {
        let names: Vec<&str> = values.iter().map(|(name, _)| *name).collect();
        format!("expected {}, not {text:?}", names.join(", "))
    })
}

/// The name of `value` among `values`.
fn named<T: Copy + PartialEq>(value: T, values: &[(&str, T)]) -> String {
    let found = values.iter().find(|(_, v)| *v == value);
    found.map_or_else(String::new, |(name, _)| (*name).into())
}

fn size(text: &str) -> Result<(u32, u32)> {
    let (w, h) = text.split_once('x').context("expected WxH")?;
    let size = (number(w)?, number(h)?);
    anyhow::ensure!(size.0 > 0 && size.1 > 0, "expected a positive width and height");
    Ok(size)
}

fn given<T: Display>(value: &Option<T>) -> String {
    value.as_ref().map(T::to_string).unwrap_or_default()
}

fn bench(d: &mut Draft) -> &mut bench::BenchOptions {
    d.o.bench.get_or_insert_with(Default::default)
}

const WATERS: [(&str, WaterQuality); 5] = [
    ("off", WaterQuality::Off),
    ("m7", WaterQuality::M7),
    ("reflect", WaterQuality::Reflect),
    ("refract", WaterQuality::Refract),
    ("full", WaterQuality::Full),
];
const HALVES: [(&str, u32); 2] = [("half", 2), ("full", 1)];
pub const HDRS: [(&str, HdrRequest); 4] = [
    ("off", HdrRequest::Off),
    ("auto", HdrRequest::Auto),
    ("hdr10", HdrRequest::Hdr10),
    ("scrgb", HdrRequest::ScRgb),
];
const RELIEFS: [(&str, DecalReliefMode); 3] = [
    ("off", DecalReliefMode::Disabled),
    ("normal", DecalReliefMode::NormalMapping),
    ("rcsm", DecalReliefMode::RobustConeStepMapping),
];
const OVERLAPS: [(&str, DecalParallaxOverlapMode); 3] = [
    ("safe", DecalParallaxOverlapMode::NormalMappingFallback),
    ("dominant", DecalParallaxOverlapMode::DominantDecal),
    ("independent", DecalParallaxOverlapMode::IndependentExperimental),
];
const EARLIES: [(&str, ae_render::thread::Early); 3] = [
    ("never", ae_render::thread::Early::Never),
    ("tick", ae_render::thread::Early::NewTick),
    ("always", ae_render::thread::Early::Always),
];
const OUTPUTS: [(&str, ae_render::encode::OutputEncoding); 3] = [
    ("sdr", ae_render::encode::OutputEncoding::Sdr),
    ("hdr10", ae_render::encode::OutputEncoding::Hdr10Pq),
    ("scrgb", ae_render::encode::OutputEncoding::ScRgb),
];
const GAMUTS: &[&str] = &["bt709", "p3", "bt2020"];

/// The names of a table of values.
const fn names<const N: usize, T: Copy>(values: &[(&'static str, T); N]) -> [&'static str; N] {
    let mut out = [""; N];
    let mut k = 0;
    while k < N {
        out[k] = values[k].0;
        k += 1;
    }
    out
}

/// A setting of the table: its name, group, kind, what sets it, its default
/// and its help.
macro_rules! def {
    ($name:literal, $group:ident, $kind:expr, |$d:ident, $v:ident| $set:expr, |$o:ident| $default:expr, $help:literal) => {
        Def {
            name: $name,
            group: Group::$group,
            kind: $kind,
            help: $help,
            live: false,
            set: |$d, $v| {
                $set;
                Ok(())
            },
            default: |$o| $default,
        }
    };
    (live $($rest:tt)*) => {
        Def { live: true, ..def!($($rest)*) }
    };
}

use Kind::{Choice, List, Number, Switch, Text, Whole};

/// Every setting, by group.
#[rustfmt::skip]
static TABLE: &[Def] = &[
    def!("game", Game, Text("NAME"), |d, v| d.o.game = v.into(), |o| o.game.clone(), "The game: `skirmish`, or a directory of `games/`"),
    def!("units", Game, Whole(Some(0.0), None), |d, v| { d.o.units = number(v)?; d.units_given = true }, |o| o.units.to_string(), "Units a side; 0 shows the map alone"),
    def!("battle", Game, Switch, |d, v| d.battle = switch(v)?, |_o| "false".into(), "Two armies face each other and bots play both sides"),
    def!("battle2", Game, Switch, |d, v| d.battle2 = switch(v)?, |_o| "false".into(), "The same with the river between them"),
    def!("observer", Game, Text("K|all"), |d, v| { d.observer_given = true; d.o.observer = match v { "all" => None, n => Some(number(n)?) } }, |_o| String::new(), "The side whose view is drawn, or `all`"),
    def!(live "sim-speed", Game, Text("X|max"), |d, v| d.o.sim_speed = sim_speed(v)?, |o| o.sim_speed.to_string(), "How fast the game runs: 1 is its own pace, `max` as fast as the computer can"),
    def!("teams", Game, Whole(Some(0.0), None), |d, v| d.o.teams = number(v)?, |o| o.teams.to_string(), "The sides of a test game's units"),
    def!("camera", Game, Text("X,Z,DIST,YAW,PITCH[,FOCUS_Y]"), |d, v| (d.o.camera, d.o.camera_focus) = camera(v)?, |_o| String::new(), "Where the camera starts"),
    def!("crater-scale", Game, Number(Some(0.01), Some(655.35)), |d, v| d.crater_scale = Some(number(v)?), |_o| String::new(), "How deep a killed unit's crater is, times the game's own"),
    def!("quake", Game, Whole(Some(0.0), Some(255.0)), |d, v| d.o.quake = number(v)?, |o| o.quake.to_string(), "An earthquake at this tick; 0 for none"),
    def!("param", Game, Whole(Some(0.0), None), |d, v| d.o.param = Some(number(v)?), |o| given(&o.param), "The game's own parameter"),
    def!("param2", Game, Whole(Some(0.0), None), |d, v| d.o.param2 = number(v)?, |o| o.param2.to_string(), "The game's second parameter"),

    def!("connect", Network, Text("ADDR"), |d, v| d.connect = Some(v.parse()?), |_o| String::new(), "Play over the network through the relay at this address"),
    def!("invite", Network, Text("INVITE"), |d, v| d.invite = Some(v.parse()?), |_o| String::new(), "The relay's invite: it says which side you play"),
    def!("trust-images", Network, Switch, |d, v| d.trust_images = switch(v)?, |_o| "false".into(), "Join a running game from another player's image of it"),

    def!("package", Content, List("SPEC|PATH"), |d, v| d.o.packages.push(v.into()), |_o| String::new(), "Play a package: a game, a map or content"),
    def!("packages", Content, List("DIR"), |d, v| d.o.package_dirs.push(v.into()), |_o| String::new(), "A directory of packages to find them in"),
    def!("content", Content, Text("DIR"), |d, v| d.o.content = Some(v.into()), |_o| String::new(), "The game's content directory"),
    def!("client-module", Content, Text("NAME|FILE.wasm"), |d, v| d.o.client_module = Some(v.into()), |_o| String::new(), "The module that draws the scene and the HUD"),
    def!("model", Content, List("[CLASS=]FILE"), |d, v| d.o.models.push(models::parse_arg(v)?), |_o| String::new(), "Draw a class of units with this model (.aemodel, .glb or .gltf)"),
    def!("tileset", Content, Text("NAME|none"), |d, v| { d.o.tileset = (v != "none").then(|| v.into()); d.tileset_given = true }, |_o| String::new(), "The ground's tileset, in place of the map's"),
    def!("scars", Content, Text("DIR|generated"), |d, v| d.o.scars = Some(v.into()), |_o| String::new(), "The scars explosions leave on the ground"),
    def!("set", Content, List("KEY=VALUE"), |d, v| { anyhow::ensure!(v.contains('='), "expected KEY=VALUE"); d.o.set += v; d.o.set.push('\n') }, |_o| String::new(), "A setting of the client module's own"),

    def!("sound", Sound, Switch, |d, v| d.o.no_audio = !switch(v)?, |o| (!o.no_audio).to_string(), "Play sound (`--no-audio` says off too)"),
    def!("audio", Sound, Choice(&["headphones", "speakers"]), |d, v| d.o.speakers = pick(v, &[("headphones", false), ("speakers", true)])?, |_o| "headphones".into(), "What the sound is placed for"),
    def!(live "volume", Sound, Number(Some(0.0), Some(1.0)), |d, v| d.o.volumes.master = number(v)?, |o| o.volumes.master.to_string(), "The volume of everything"),
    def!(live "volume-world", Sound, Number(Some(0.0), Some(1.0)), |d, v| d.o.volumes.world = number(v)?, |o| o.volumes.world.to_string(), "The volume of the battle"),
    def!(live "volume-ui", Sound, Number(Some(0.0), Some(1.0)), |d, v| d.o.volumes.ui = number(v)?, |o| o.volumes.ui.to_string(), "The volume of the interface"),
    def!(live "volume-music", Sound, Number(Some(0.0), Some(1.0)), |d, v| d.o.volumes.music = number(v)?, |o| o.volumes.music.to_string(), "The volume of the music"),
    def!("music", Sound, Text("DIR|off"), |d, v| { anyhow::ensure!(!v.is_empty() && !v.contains(['\n', '\r']), "expected a set's directory in audio/music, as metal/alexander_nakarada, or off"); d.o.music = Some(v.into()) }, |_o| String::new(), "The music, a directory of the content's audio/music"),
    def!("listener", Sound, Number(Some(0.0), Some(1.0)), |d, v| d.o.listener = number(v)?, |o| o.listener.to_string(), "Where you hear from: 0 the camera, 1 what it looks at"),
    def!("audio-debug", Sound, Switch, |d, v| d.o.audio_debug = switch(v)?, |o| o.audio_debug.to_string(), "Print which sounds are left out"),

    def!(live "vsync", Display, Switch, |d, v| d.o.present = if switch(v)? { PresentPolicy::Fifo } else { PresentPolicy::Mailbox }, |o| (o.present == PresentPolicy::Fifo).to_string(), "Wait for the display (`--mailbox` says off too)"),
    def!("maximized", Display, Switch, |d, v| d.o.maximized = switch(v)?, |o| o.maximized.to_string(), "Open the window maximized"),
    def!(live "hdr", Display, Choice(&names(&HDRS)), |d, v| d.o.hdr = pick(v, &HDRS)?, |o| named(o.hdr, &HDRS), "High dynamic range: the swapchain's encoding"),
    def!("paper-white", Display, Number(None, None), |d, v| d.o.paper_white = Some(number(v)?), |o| given(&o.paper_white), "How bright white is in HDR, nits"),
    def!("peak", Display, Number(None, None), |d, v| d.o.peak = Some(number(v)?), |o| given(&o.peak), "The brightest the display gets in HDR, nits"),
    def!("display-gamut", Display, Choice(GAMUTS), |d, v| d.o.display_gamut = Some(v.parse()?), |_o| String::new(), "The colours the display shows in HDR"),
    def!("working-space", Display, Choice(&["bt709", "bt2020"]), |d, v| d.o.working_space = v.parse()?, |_o| "bt709".into(), "The colours the scene is lit in"),

    def!("render-scale", Graphics, Number(Some(0.5), Some(2.0)), |d, v| d.o.render_scale = number(v)?, |o| o.render_scale.to_string(), "The scene's size against the window's: less is faster, more is finer"),
    def!("sharpen", Graphics, Number(Some(0.0), Some(1.0)), |d, v| d.o.sharpen = Some(number(v)?), |o| o.sharpen.unwrap_or(0.0).to_string(), "Sharpen the picture"),
    def!("msaa", Graphics, Choice(&["1", "2", "4", "8"]), |d, v| d.o.msaa = pick(v, &[("1", 1), ("2", 2), ("4", 4), ("8", 8)])?, |o| o.msaa.to_string(), "Smooth edges: samples a pixel"),
    def!("shadows", Graphics, Switch, |d, v| d.o.shadows = switch(v)?, |o| o.shadows.to_string(), "The sun's shadows"),
    def!("shadow-blend", Graphics, Number(Some(0.01), Some(1.0)), |d, v| d.o.shadow_lod += &format!("shadows.blend={}\n", number::<f32>(v)?), |_o| String::new(), "How wide the shadows' levels fade into each other"),
    def!("particles", Graphics, Switch, |d, v| d.o.particles = switch(v)?, |o| o.particles.to_string(), "Fire, smoke and dust"),
    def!("particles-full", Graphics, Switch, |d, v| d.o.particles_full = switch(v)?, |o| o.particles_full.to_string(), "Particles at the scene's full size (`--particles-half` says off too)"),
    def!("particle-checkerboard", Graphics, Switch, |d, v| d.o.particle_checkerboard = switch(v)?, |o| o.particle_checkerboard.to_string(), "Draw smooth particles at every other pixel"),
    def!("particle-blend", Graphics, Choice(&PARTICLE_BLENDS), |d, v| d.o.particle_blend = pick(v, &PARTICLE_BLENDS.map(|b| (b, b)))?, |o| o.particle_blend.into(), "How particles are blended"),
    def!(live "weights", Graphics, Switch, |d, v| d.o.weights = switch(v)?, |o| o.weights.to_string(), "Show how the ground's materials blend"),

    def!("ev100", Light, Number(None, None), |d, v| { d.o.tone.ev100 = number(v)?; d.ev100_given = true }, |o| o.tone.ev100.to_string(), "The exposure"),
    def!("auto-exposure", Light, Switch, |d, v| d.auto = Some(switch(v)?), |_o| String::new(), "Follow the scene's brightness (on, unless `--ev100` is given)"),
    def!("sun-lux", Light, Number(None, None), |d, v| d.o.tone.sun_illuminance = number(v)?, |o| o.tone.sun_illuminance.to_string(), "The sun's light"),
    def!("sky-lux", Light, Number(None, None), |d, v| d.o.tone.sky_illuminance = number(v)?, |o| o.tone.sky_illuminance.to_string(), "The sky's light"),
    def!("sun-angle", Light, Number(Some(0.0), Some(30.0)), |d, v| d.o.sun_angle = number(v)?, |o| o.sun_angle.to_string(), "The sun's width in degrees: wider softens the shadows"),
    def!("bloom", Light, Number(None, None), |d, v| d.o.tone.bloom = number(v)?, |o| o.tone.bloom.to_string(), "The glow around bright things"),
    def!("clouds", Light, Number(Some(0.0), Some(1.0)), |d, v| d.o.clouds = number(v)?, |o| o.clouds.to_string(), "How much of the sky the clouds cover"),

    def!("water", Water, Switch, |d, v| d.o.water = switch(v)?, |o| o.water.to_string(), "Draw the water's surface"),
    def!("water-quality", Water, Choice(&names(&WATERS)), |d, v| d.o.water_quality = pick(v, &WATERS)?, |o| named(o.water_quality, &WATERS), "The water's surface: flat, or with reflection, refraction and waves"),
    def!("water-reflection", Water, Choice(&names(&HALVES)), |d, v| d.o.reflection_scale = pick(v, &HALVES)?, |o| named(o.reflection_scale, &HALVES), "The reflections' size against the scene's"),

    def!("decals", Decals, Switch, |d, v| d.o.decals = switch(v)?, |o| o.decals.to_string(), "Scars where shots hit the ground"),
    def!("decal-relief", Decals, Choice(&names(&RELIEFS)), |d, v| d.o.decal_relief.mode = pick(v, &RELIEFS)?, |o| named(o.decal_relief.mode, &RELIEFS), "The scars' relief"),
    def!("decal-relief-strength", Decals, Number(None, None), |d, v| d.o.decal_relief.strength = number(v)?, |o| o.decal_relief.strength.to_string(), "How deep the relief is"),
    def!("rcsm-overlap", Decals, Choice(&names(&OVERLAPS)), |d, v| d.o.decal_relief.overlap_mode = pick(v, &OVERLAPS)?, |o| named(o.decal_relief.overlap_mode, &OVERLAPS), "Relief where scars lie over each other"),
    def!("rcsm-steps", Decals, Whole(None, None), |d, v| d.o.decal_relief.max_cone_steps = number(v)?, |o| o.decal_relief.max_cone_steps.to_string(), "The relief's most cone steps"),
    def!("rcsm-refine", Decals, Whole(None, None), |d, v| d.o.decal_relief.max_refine_steps = number(v)?, |o| o.decal_relief.max_refine_steps.to_string(), "The relief's most refining steps"),
    def!("rcsm-min-pixels", Decals, Number(None, None), |d, v| d.o.decal_relief.min_parallax_pixels = number(v)?, |o| o.decal_relief.min_parallax_pixels.to_string(), "Relief starts at this many pixels of depth"),
    def!("rcsm-full-pixels", Decals, Number(None, None), |d, v| d.o.decal_relief.full_parallax_pixels = number(v)?, |o| o.decal_relief.full_parallax_pixels.to_string(), "Relief is whole at this many pixels of depth"),
    def!("rcsm-min-view-dot", Decals, Number(None, None), |d, v| d.o.decal_relief.min_view_normal_dot = number(v)?, |o| o.decal_relief.min_view_normal_dot.to_string(), "No relief seen flatter than this"),
    def!("rcsm-adaptive", Decals, Switch, |d, v| d.o.decal_relief.adaptive_quality = switch(v)?, |o| o.decal_relief.adaptive_quality.to_string(), "Less relief where it shows less (`--rcsm-force` says off too)"),
    def!("decal-debug", Decals, Text("VIEW"), |d, v| d.o.decal_debug = pick(v, &DecalDebug::VIEWS)?, |o| named(o.decal_debug, &DecalDebug::VIEWS), "Show what a scar is made of"),

    def!("unit-lod-pixels", Units, Number(None, None), |d, v| d.o.unit_lod_pixels = number(v)?, |o| o.unit_lod_pixels.to_string(), "How many pixels a simpler model may be off; 0 for whole models everywhere"),
    def!("unit-lod-budget", Units, Number(None, None), |d, v| d.o.unit_lod_budget = number::<f32>(v)?.max(0.0), |o| o.unit_lod_budget.to_string(), "The most triangles a pixel of a unit; 0 for no limit"),
    def!("unit-min-pixels", Units, Number(None, None), |d, v| d.o.unit_min_pixels = number::<f32>(v)?.max(0.0), |o| o.unit_min_pixels.to_string(), "Far units are drawn at least this large, pixels"),

    def!("workers", Performance, Whole(None, None), |d, v| d.o.workers = number::<usize>(v)?.max(1), |o| o.workers.to_string(), "The simulation's threads"),
    def!("record-threads", Performance, Whole(None, None), |d, v| d.o.record_threads = number::<usize>(v)?.max(1), |o| o.record_threads.to_string(), "The threads that record a frame"),
    def!("frames-in-flight", Performance, Whole(None, None), |d, v| d.o.frames_in_flight = number(v)?, |o| o.frames_in_flight.to_string(), "Frames the graphics card works on at once"),
    def!("prepare-early", Performance, Choice(&names(&EARLIES)), |d, v| d.o.early = pick(v, &EARLIES)?, |o| named(o.early, &EARLIES), "Which frames are worked on before the card has room for them"),

    def!("gpu-profile", Debug, Switch, |d, v| d.o.gpu_profile = switch(v)?, |o| o.gpu_profile.to_string(), "Time every pass of the graphics card (F8)"),
    def!("exercise", Debug, Switch, |d, v| d.o.exercise = switch(v)?, |o| o.exercise.to_string(), "Explosions every second, and the window resized and minimized"),
    def!("lights", Debug, Whole(Some(0.0), None), |d, v| d.o.lights = number(v)?, |o| o.lights.to_string(), "Lights scattered around the camera's target"),
    def!("bolts-show", Debug, Whole(Some(0.0), None), |d, v| d.o.bolts_show = number(v)?, |o| o.bolts_show.to_string(), "Laser bolts that hang around the camera's target"),

    def!("menu", Run, Switch, |d, v| d.o.menu = switch(v)?, |o| o.menu.to_string(), "Begin with the game's start menu; leaving a match comes back to it"),
    def!("menu-module", Run, Text("NAME|FILE.wasm"), |d, v| d.o.menu_module = Some(v.into()), |_o| String::new(), "The menu's module, in place of the game's"),
    def!("seconds", Run, Number(None, None), |d, v| d.o.seconds = Some(number(v)?), |_o| String::new(), "Close the window after this long"),
    def!("probe-display", Run, Switch, |d, v| d.o.probe_display = switch(v)?, |o| o.probe_display.to_string(), "Print what the display can do, and end"),

    def!("capture", Capture, Text("FILE.ppm"), |d, v| d.o.capture = Some(v.into()), |_o| String::new(), "Draw one picture to this file, with no window"),
    def!("capture-size", Capture, Text("WxH"), |d, v| d.o.capture_size = size(v)?, |o| format!("{}x{}", o.capture_size.0, o.capture_size.1), "Its size"),
    def!("capture-frames", Capture, Whole(None, None), |d, v| d.o.capture_frames = number::<u32>(v)?.max(1), |o| o.capture_frames.to_string(), "Frames drawn before it is read"),
    def!("capture-seconds", Capture, Number(None, None), |d, v| { let s: f32 = number(v)?; anyhow::ensure!(s > 0.0, "expected a positive number"); d.o.capture_seconds = Some(s) }, |_o| String::new(), "Play on for this long first"),
    def!("capture-zoom", Capture, Text("FAR,DIR[,DEGREES]"), |d, v| d.o.capture_zoom = Some(capture_zoom(v)?), |_o| String::new(), "Meanwhile zoom out to FAR metres and back, every frame written to DIR"),
    def!("ticks", Capture, Whole(Some(0.0), None), |d, v| d.o.ticks = number(v)?, |o| o.ticks.to_string(), "The game's ticks before it"),
    def!("explode", Capture, Whole(Some(0.0), None), |d, v| d.o.explode = number(v)?, |o| o.explode.to_string(), "Explosions around the camera's target before it"),

    def!("bench", Bench, Text("SCENE|all|list"), |d, v| bench(d).target = v.into(), |_o| String::new(), "Measure fixed scenes, with no window"),
    def!("frames", Bench, Whole(None, None), |d, v| bench(d).frames = number(v)?, |_o| bench::BenchOptions::default().frames.to_string(), "Frames measured"),
    def!("warmup", Bench, Whole(None, None), |d, v| bench(d).warmup = number(v)?, |_o| bench::BenchOptions::default().warmup.to_string(), "Frames before them"),
    def!("label", Bench, Text("NAME"), |d, v| bench(d).label = Some(v.into()), |_o| String::new(), "The records' name"),
    def!("out", Bench, Text("DIR"), |d, v| bench(d).out = v.into(), |_o| bench::BenchOptions::default().out.display().to_string(), "Where the records go"),
    def!("save", Bench, Switch, |d, v| bench(d).save = switch(v)?, |_o| "true".into(), "Write the records"),
    def!("bench-output", Bench, Choice(&names(&OUTPUTS)), |d, v| bench(d).output = pick(v, &OUTPUTS)?, |_o| "sdr".into(), "The encoding measured"),
    def!("bench-size", Bench, Text("WxH"), |d, v| bench(d).size = size(v)?, |_o| "1280x720".into(), "The size measured"),
    def!("bench-scars", Bench, Whole(None, None), |d, v| bench(d).scar_count = Some(number(v)?), |_o| String::new(), "The scars of a scene with some"),
    def!("bench-scar-spread", Bench, Number(None, None), |d, v| { let s: f32 = number(v)?; anyhow::ensure!(s.is_finite() && s >= 0.0, "expected a distance"); bench(d).scar_spread = Some(s) }, |_o| String::new(), "How far they lie apart"),
    def!("bench-shadow-pages", Bench, Switch, |d, v| bench(d).shadow_pages = switch(v)?, |_o| "false".into(), "Print the shadow pages in place of times"),
    def!("bench-vision", Bench, Switch, |d, v| bench(d).vision = switch(v)?, |_o| "false".into(), "With the fog of war"),
    def!("bench-water-quality", Bench, Choice(&names(&WATERS)), |d, v| bench(d).water_quality = Some(pick(v, &WATERS)?), |_o| String::new(), "The water measured"),
    def!("bench-reflection", Bench, Choice(&names(&HALVES)), |d, v| bench(d).reflection_scale = pick(v, &HALVES)?, |_o| "half".into(), "The reflections measured"),
];

pub fn sim_speed(text: &str) -> Result<f32> {
    match text {
        "max" => Ok(f32::MAX),
        text => text
            .parse::<f32>()
            .ok()
            .filter(|s| s.is_finite() && *s > 0.0)
            .context("expected a positive number or `max`"),
    }
}

/// `--camera`'s place and the height it looks at.
#[allow(clippy::type_complexity)]
fn camera(text: &str) -> Result<(Option<[f32; 5]>, Option<f32>)> {
    let parts: Vec<f32> = text.split(',').map(number).collect::<Result<_>>()?;
    match parts[..] {
        [x, z, distance, yaw, pitch] => Ok((Some([x, z, distance, yaw, pitch]), None)),
        [x, z, distance, yaw, pitch, focus] => Ok((Some([x, z, distance, yaw, pitch]), Some(focus))),
        _ => bail!("expected X,Z,DIST,YAW,PITCH and an optional focus height"),
    }
}

fn capture_zoom(text: &str) -> Result<(f32, String, f32)> {
    let (far, rest) = text.split_once(',').context("expected FAR,DIR[,DEGREES]")?;
    let (dir, turn) = rest.split_once(',').unwrap_or((rest, "0"));
    let far: f32 = number(far)?;
    anyhow::ensure!(far > 0.0, "FAR is metres");
    Ok((far, dir.into(), number::<f32>(turn)?.to_radians()))
}

fn find(name: &str) -> Option<&'static Def> {
    TABLE.iter().find(|def| def.name == name)
}

impl Def {
    /// Apply `value` to `d`, or say what is wrong with it.
    fn apply(&self, d: &mut Draft, value: &str) -> Result<()> {
        let check = || -> Result<()> {
            match self.kind {
                Kind::Whole(min, max) | Kind::Number(min, max) if min.is_some() || max.is_some() => {
                    let v: f64 = number(value)?;
                    anyhow::ensure!(
                        v >= min.unwrap_or(f64::NEG_INFINITY) && v <= max.unwrap_or(f64::INFINITY),
                        match (min, max) {
                            (Some(min), Some(max)) => format!("expected {min} to {max}"),
                            (Some(min), None) => format!("expected at least {min}"),
                            _ => format!("expected at most {}", max.unwrap_or_default()),
                        }
                    );
                    Ok(())
                }
                _ => Ok(()),
            }
        };
        check()
            .and_then(|()| (self.set)(d, value))
            .with_context(|| format!("--{} {value}", self.name))
    }

    /// As `--help` writes it.
    fn usage(&self) -> String {
        let name = self.name;
        match self.kind {
            Kind::Switch if (self.default)(&Options::default()) == "true" => format!("--no-{name}"),
            Kind::Switch => format!("--{name}"),
            Kind::Whole(..) => format!("--{name} N"),
            Kind::Number(..) => format!("--{name} X"),
            Kind::Choice(names) => format!("--{name} {}", names.join("|")),
            Kind::Text(what) => format!("--{name} {what}"),
            Kind::List(what) => format!("--{name} {what} ..."),
        }
    }
}

/// `--help`: every option, by group.
pub fn help() -> String {
    let plain = Options::default();
    let mut out = String::from("ae-client [OPTION ...]\n");
    for group in Group::ALL {
        out += &format!("\n{}:\n", group.name());
        for def in TABLE.iter().filter(|d| d.group == group) {
            out += &format!("  {}\n      {}", def.usage(), def.help);
            let default = (def.default)(&plain);
            if !default.is_empty() && !matches!(def.kind, Kind::Switch) {
                out += &format!(" [{default}]");
            }
            out.push('\n');
        }
    }
    out
}

/// What was said of the settings, in order: a name and a text each. The last
/// one of a name holds; of a list each does.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Args(Vec<(&'static str, String)>);

impl Args {
    /// The command line (without the program's name). `--help` prints and
    /// ends the process.
    pub fn read(args: impl IntoIterator<Item = String>) -> Result<Self> {
        let mut out = Self::default();
        let mut args = args.into_iter();
        while let Some(arg) = args.next() {
            if matches!(arg.as_str(), "-h" | "--help") {
                print!("{}", help());
                std::process::exit(0);
            }
            let unknown = || format!("unknown argument {arg:?} (--help lists them)");
            let flag = arg.strip_prefix("--").with_context(unknown)?;
            if let Some(&(_, name, value)) = ALIASES.iter().find(|(alias, ..)| *alias == flag) {
                out.0.push((name, value.into()));
                continue;
            }
            let off = flag.strip_prefix("no-").and_then(find);
            let said = match (find(flag), off) {
                (Some(def), _) if matches!(def.kind, Kind::Switch) => (def.name, "true".into()),
                (Some(def), _) => (def.name, args.next().with_context(|| format!("{arg} needs a value"))?),
                (None, Some(def)) if matches!(def.kind, Kind::Switch) => (def.name, "false".into()),
                _ => bail!(unknown()),
            };
            out.0.push(said);
        }
        Ok(out)
    }

    /// What a run with these settings does.
    pub fn options(&self) -> Result<Options> {
        finish(self.draft()?, false)
    }

    /// The same as far as a start menu needs it: the game, its packages and
    /// the window, with no map.
    pub fn front(&self) -> Result<Options> {
        finish(self.draft()?, true)
    }

    fn draft(&self) -> Result<Draft> {
        let mut draft = Draft::default();
        for (name, value) in &self.0 {
            let def = find(name).context("a setting of the table")?;
            def.apply(&mut draft, value)?;
        }
        Ok(draft)
    }

    fn remove(&mut self, name: &str) {
        self.0.retain(|(said, _)| *said != name);
    }

    /// The setting's value: the last said, or the default.
    pub fn value(&self, name: &str) -> String {
        let Some(def) = find(name) else { return String::new() };
        let mut said = self.0.iter().filter(|(n, _)| *n == name).map(|(_, v)| v.as_str());
        match def.kind {
            Kind::List(_) => said.collect::<Vec<_>>().join("\n"),
            _ => said
                .next_back()
                .map_or_else(|| (def.default)(&Options::default()), String::from),
        }
    }

    /// Give a setting a menu offers another value (empty: its default), and
    /// return how it reads now.
    pub fn configure(&mut self, name: &str, value: &str) -> Result<String> {
        let def = find(name)
            .filter(|def| def.group.offered())
            .with_context(|| format!("no setting {name:?}"))?;
        let values: Vec<&str> = match def.kind {
            Kind::List(_) => value.lines().filter(|line| !line.is_empty()).collect(),
            _ if value.is_empty() => Vec::new(),
            _ => vec![value],
        };
        let mut draft = Draft::default();
        for value in &values {
            def.apply(&mut draft, value)?;
        }
        self.remove(name);
        self.0.extend(values.into_iter().map(|v| (def.name, v.into())));
        Ok(self.value(name))
    }

    /// The settings a menu offers, as they are.
    pub fn offered(&self) -> Vec<Setting> {
        let plain = Options::default();
        let range = |whole, min, max| SettingKind::Number { whole, min, max };
        TABLE
            .iter()
            .filter(|def| def.group.offered())
            .map(|def| Setting {
                name: def.name.into(),
                group: def.group.name().into(),
                help: def.help.into(),
                kind: match def.kind {
                    Kind::Switch => SettingKind::Switch,
                    Kind::Whole(min, max) => range(true, min, max),
                    Kind::Number(min, max) => range(false, min, max),
                    Kind::Choice(names) => SettingKind::Choice(names.iter().map(|n| (*n).into()).collect()),
                    Kind::Text(_) => SettingKind::Text,
                    Kind::List(_) => SettingKind::List,
                },
                value: self.value(def.name),
                default: (def.default)(&plain),
                applies: if def.live { Applies::Now } else { Applies::NextMatch },
            })
            .collect()
    }
}

/// A run's options from what was said: the packages', the map's and the
/// game's defaults fill in the rest. `front`: no map, for a start menu.
fn finish(draft: Draft, front: bool) -> Result<Options> {
    let Draft {
        mut o,
        mut observer_given,
        units_given,
        tileset_given,
        battle,
        battle2,
        crater_scale,
        trust_images,
        connect,
        invite,
        ev100_given,
        auto,
    } = draft;
    if o.water_quality == WaterQuality::Off {
        o.water = false;
    }
    let mut game_package = false;
    let mut package_names = Vec::new();
    let mut mesas = false;
    if !o.packages.is_empty() {
        let packages = ae_vfs::resolve_specs(&o.package_dirs, &o.packages)?;
        let mut vfs = ae_vfs::Vfs::new();
        vfs.mount_packages(&packages);
        if let Some(game) = packages.iter().rev().find(|p| p.manifest.kind == "game") {
            game_package = true;
            o.game = game.manifest.name.clone();
            o.game_ui = hud::Source::from_game(game);
            if let Some(entry) = &game.manifest.client_module {
                o.package_client = Some(Arc::new(vfs.read(entry)?.into()));
            }
            if let Some(entry) = &game.manifest.menu_module {
                o.package_menu = Some(Arc::new(vfs.read(entry)?.into()));
            }
        }
        if vfs.exists("module.wasm") {
            o.wasm = Some(Arc::new(vfs.read("module.wasm")?.into()));
        }
        if !front && vfs.exists(ae_map::MAP_JSON) {
            load_map(&mut o, &vfs, tileset_given)?;
            mesas = packages.iter().any(|p| p.manifest.name == MESAS);
        }
        package_names = packages
            .iter()
            .map(|p| format!("{}@{}", p.manifest.name, p.manifest.version))
            .collect();
        o.mounts = vfs;
        // A map package alone is played with the source tree's game.
        if !game_package && o.game == "skirmish" && o.content.is_none() {
            o.content = Some(skirmish_content().to_string_lossy().into_owned());
        }
        // On a map package the packages' defaults (its start points, the
        // game's own starting units) rule, not the client's: parameter 0,
        // unless an option says otherwise. Skirmish on the client's own map
        // takes `--units`, as without packages.
        let client_rules = o.game == "skirmish" && (o.loaded_map.is_none() || units_given || battle || battle2);
        if !client_rules {
            o.param.get_or_insert(0);
        }
        eprintln!(
            "packages: {} mount(s), game {}, {}",
            o.mounts.len(),
            o.game,
            if o.loaded_map.is_some() {
                "map from a package"
            } else {
                "no map package"
            }
        );
    }
    if !game_package
        && let Some(content) = &o.content
        && std::path::Path::new(content).join(ae_vfs::MANIFEST).is_file()
    {
        let game = ae_vfs::Package::open(content)?;
        if game.manifest.kind == "game" && game.manifest.name == o.game {
            o.game_ui = hud::Source::from_game(&game);
        }
    }
    if !game_package && o.wasm.is_none() && o.game_ui.is_none() {
        o.game_ui = hud::Source::from_source_game(&o.game);
    }
    if front {
        return Ok(o);
    }
    anyhow::ensure!(!(battle && battle2), "--battle and --battle2 are two setups: pick one");
    // Before the game's own are added to them.
    o.own_models = models::hash(&o.models);
    anyhow::ensure!(
        connect.is_some() == invite.is_some(),
        "--connect ADDR and --invite INVITE go together (ae-relay prints the invites)"
    );
    if let Some((relay, invite)) = connect.zip(invite) {
        for (given, what) in [
            (observer_given, "--observer: the invite says whose view it is"),
            (o.sim_speed != 1.0, "--sim-speed: the relay sets the pace"),
            (battle2, "--battle2: its bases are not the map's"),
            (!o.models.is_empty(), "--model: the other players would not have it"),
            (o.units == 0, "--units 0: there is no game to play"),
            (
                o.capture.is_some() || o.bench.is_some(),
                "--capture or --bench: they run on their own clock",
            ),
        ] {
            anyhow::ensure!(!given, "--connect does not go with {what}");
        }
        // Until the relay says which side this is.
        observer_given = true;
        o.observer = Some(0);
        o.online = Some(sim::Online {
            trust_images,
            relay,
            invite,
            packages: package_names,
            emulate: (0, 0, 0.0),
            outage: None,
            players: sim::PlayersFeed::default(),
        });
    }
    if (battle || battle2) && !observer_given {
        // Both armies in view, both bots playing.
        observer_given = true;
        o.observer = None;
    }
    if o.game == "skirmish" {
        // `--observer all` draws every unit in its own look (no enemy tint).
        let enemy_looks = !(observer_given && o.observer.is_none());
        skirmish_defaults(&mut o, true, enemy_looks)?;
    }
    // The bench's scenes load their own, and have cameras of their own.
    if o.loaded_map.is_none() && o.bench.is_none() {
        let map = load_own_map(&mut o, tileset_given)?;
        mesas = true;
        if let Some(online) = &mut o.online {
            online.packages.push(map);
        }
    }
    // A game opens on the player's own base, looking to the map's middle.
    if let Some((terrain, starts)) = &o.loaded_map
        && o.camera.is_none()
        && o.bench.is_none()
        && o.online.is_none()
        && !(mesas && (battle || battle2))
        && let Some(&[x, z]) = starts.get(o.observer.unwrap_or(0) as usize)
    {
        let side = terrain.geom.world_width();
        let yaw = (x - side * 0.5).atan2(z - side * 0.5);
        o.camera = Some([x, z, (side * 0.25).min(1200.0), yaw, 0.8]);
    }
    if battle || battle2 {
        let name = if battle { "--battle" } else { "--battle2" };
        anyhow::ensure!(
            o.game == "skirmish" && o.param.is_none(),
            "{name} sets the skirmish game's parameter"
        );
        anyhow::ensure!(mesas || battle, "--battle2 is laid out on the Mesas ({MESAS})");
        // The bases are start points: the parameter gives only the units a
        // side.
        o.param = Some((o.units as u64).min(0xFFFF) << 40);
        o.own_bot = true;
        // A network game starts at the map's own.
        if mesas && o.online.is_none() {
            let (bases, camera) = if battle {
                (BATTLE_BASES, BATTLE_CAMERA)
            } else {
                (BRIDGE_BASES, BRIDGE_CAMERA)
            };
            o.starts = bases.to_vec();
            o.camera.get_or_insert(camera);
        }
    }
    if let Some(scale) = crater_scale {
        anyhow::ensure!(o.game == "skirmish", "--crater-scale is the skirmish game's");
        let percent = (scale * 100.0).round();
        anyhow::ensure!(
            (1.0..=65535.0).contains(&percent),
            "--crater-scale {scale}: expected 0.01 to 655.35"
        );
        o.param2 = o.param2 & !0xFFFF | percent as u64;
    }
    if o.teams > 0 && !observer_given {
        o.observer = Some(0);
    }
    if let Some(k) = o.observer {
        anyhow::ensure!(k < o.teams, "--observer {k} needs --teams of at least {}", k + 1);
    }
    if o.bench.as_ref().is_some_and(|b| b.target.is_empty()) {
        bail!(
            "--frames, --warmup, --label, --out, --no-save and --bench-* options go with --bench (--help lists them)"
        );
    }
    // `--ev100` alone is a manual exposure, which auto-exposure would cancel
    // out; with `--auto-exposure` it is the reference the scene is stored at.
    o.tone.auto = auto.unwrap_or(!ev100_given);
    Ok(o)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(line: &str) -> Result<Args> {
        Args::read(line.split_whitespace().map(String::from))
    }

    fn draft(line: &str) -> Draft {
        read(line).and_then(|args| args.draft()).unwrap()
    }

    /// Each default the menu shows is a value its setting takes, and that
    /// leaves the options as they are.
    #[test]
    fn the_defaults_are_values_of_their_settings() {
        let plain = Options::default();
        let mut names = std::collections::BTreeSet::new();
        for def in TABLE {
            assert!(names.insert(def.name), "{} is there twice", def.name);
            assert!(!def.name.starts_with("no-"), "{}: `no-` turns a switch off", def.name);
            let default = (def.default)(&plain);
            if default.is_empty() {
                assert!(
                    !matches!(def.kind, Switch) || def.name == "auto-exposure",
                    "{}",
                    def.name
                );
                continue;
            }
            let mut draft = Draft::default();
            def.apply(&mut draft, &default).unwrap();
            assert_eq!((def.default)(&draft.o), default, "{}", def.name);
        }
        for (alias, name, value) in ALIASES {
            find(name).unwrap().apply(&mut Draft::default(), value).unwrap();
            assert!(find(alias).is_none(), "{alias}");
        }
    }

    /// Every option there was before the table is still read.
    #[test]
    fn the_command_line_reads_as_it_did() {
        let d = draft(
            "--units 50 --no-shadows --no-water --mailbox --particles-half --no-audio --audio speakers --msaa 4 \
             --camera 1,2,3,4,0.5,6 --set a=1 --set b=2 --hdr hdr10 --rcsm-force --no-decals --battle --observer all \
             --sim-speed max --capture-size 64x32 --no-particle-checkerboard --volume-music 0.25 --tileset none",
        );
        assert_eq!((d.o.units, d.units_given, d.o.msaa), (50, true, 4));
        assert!(!d.o.shadows && !d.o.water && !d.o.decals && !d.o.particles_full && !d.o.particle_checkerboard);
        assert!(d.o.present == PresentPolicy::Mailbox && d.o.no_audio && d.o.speakers);
        assert_eq!(
            (d.o.camera, d.o.camera_focus),
            (Some([1.0, 2.0, 3.0, 4.0, 0.5]), Some(6.0))
        );
        assert_eq!((d.o.set.as_str(), d.o.hdr), ("a=1\nb=2\n", HdrRequest::Hdr10));
        assert!(!d.o.decal_relief.adaptive_quality && d.battle && d.observer_given && d.tileset_given);
        assert_eq!((d.o.sim_speed, d.o.capture_size), (f32::MAX, (64, 32)));
        assert_eq!(d.o.volumes.music, 0.25);
        let d = draft("--bench list --frames 5 --no-save");
        let bench = d.o.bench.unwrap();
        assert_eq!((bench.target.as_str(), bench.frames, bench.save), ("list", 5, false));
        for wrong in [
            "units",
            "--unit 5",
            "--units",
            "--units -1",
            "--units x",
            "--msaa 3",
            "--volume 1.5",
            "--volume NaN",
            "--no-units 5",
            "--no-battle2x",
            "--hdr maybe",
            "--render-scale 3",
            "--set novalue",
            "--capture-size 0x5",
            "--music",
            "--sim-speed 0",
            "--camera 1,2",
        ] {
            assert!(read(wrong).and_then(|args| args.draft()).is_err(), "{wrong}");
        }
    }

    #[test]
    fn a_menu_changes_settings_as_the_command_line_would() -> Result<()> {
        let mut args = read("--units 50 --set a=1 --set b=2 --mailbox")?;
        assert_eq!(args.configure("units", "70")?, "70");
        assert_eq!(args.configure("set", "c=3\nd=4")?, "c=3\nd=4");
        assert_eq!(args.configure("vsync", "true")?, "true");
        assert_eq!(args, read("--units 70 --set c=3 --set d=4 --vsync")?);
        // A wrong value leaves it as it was, and says what is right.
        let error = format!("{:#}", args.configure("volume", "2").unwrap_err());
        assert!(error.contains("expected 0 to 1"), "{error}");
        assert_eq!(
            args.value("volume"),
            args.offered().iter().find(|s| s.name == "volume").unwrap().default
        );
        // Empty: its default, as if never said.
        let units = args.configure("units", "")?;
        assert_eq!(units, Options::default().units.to_string());
        assert!(!args.draft()?.units_given);
        // What is not about playing is the command line's alone.
        for hidden in ["bench", "capture", "menu", "out", "nonsense"] {
            assert!(args.configure(hidden, "1").is_err(), "{hidden}");
            assert!(args.offered().iter().all(|s| s.name != hidden), "{hidden}");
        }
        Ok(())
    }

    #[test]
    fn help_has_every_option() {
        let help = help();
        for def in TABLE {
            assert!(help.contains(&def.usage()), "{}", def.name);
        }
    }
}
