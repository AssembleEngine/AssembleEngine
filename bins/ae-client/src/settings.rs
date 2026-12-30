//! The client's settings: every option of its command line that says how to
//! play, in one table ([`TABLE`]), with the command line as what they are
//! kept in. A game's menu lists and changes them by name
//! ([`Settings::list`], [`Settings::set`]); each match reads the command line
//! they make ([`Settings::options`]), so a setting means in the menu exactly
//! what its option means in a terminal, and is refused for the same reasons.
//!
//! The options that have the client do something else (a capture, a
//! benchmark, `--menu` itself) are [`TOOLS`]: no menu sees them. A test holds
//! the two tables against the arms of [`crate::read_args`].

use crate::audio::Output;
use crate::{Given, Options, PARTICLE_BLENDS, complete, read_args};
use ae_render::decals::{DecalDebug, DecalParallaxOverlapMode, DecalReliefMode};
use ae_render::swapchain::{HdrRequest, PresentPolicy};
use ae_render_abi::module::audio::{BUS_MUSIC, BUS_UI, BUS_WORLD, MASTER};
use ae_ui_sdk::{Applies, Setting, SettingKind};
use anyhow::{Context, Result, ensure};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard};

/// What values a setting takes, and the options that give them: all but a
/// switch take theirs after `--NAME`.
#[derive(Clone, Copy)]
enum Kind {
    /// The options that turn it on and off; the one it has none for is the
    /// default.
    Switch {
        on: Option<&'static str>,
        off: Option<&'static str>,
    },
    /// Whole or not, the least and the most.
    Number(bool, Option<f64>, Option<f64>),
    Choice(fn() -> Vec<&'static str>),
    Text,
    List,
}

struct Def {
    name: &'static str,
    group: &'static str,
    help: &'static str,
    kind: Kind,
    applies: Applies,
    /// Its value in what a command line gave: with nothing said, its default.
    get: fn(&Given) -> String,
}

const fn def(
    group: &'static str,
    name: &'static str,
    kind: Kind,
    get: fn(&Given) -> String,
    help: &'static str,
) -> Def {
    Def {
        name,
        group,
        help,
        kind,
        applies: Applies::NextMatch,
        get,
    }
}

impl Def {
    const fn now(self) -> Self {
        Self {
            applies: Applies::Now,
            ..self
        }
    }

    /// Whether `flag` is one of its options, and what a switch's says.
    fn is(&self, flag: &str) -> Option<bool> {
        match self.kind {
            Kind::Switch { on, .. } if on == Some(flag) => Some(true),
            Kind::Switch { off, .. } if off == Some(flag) => Some(false),
            Kind::Switch { .. } => None,
            _ => (flag.strip_prefix("--") == Some(self.name)).then_some(true),
        }
    }

    fn default(&self) -> String {
        (self.get)(&Given::default())
    }
}

/// On with this option, off without.
const fn on(flag: &'static str) -> Kind {
    Kind::Switch {
        on: Some(flag),
        off: None,
    }
}

/// Off with this option, on without.
const fn off(flag: &'static str) -> Kind {
    Kind::Switch {
        on: None,
        off: Some(flag),
    }
}

const fn whole(min: f64, max: Option<f64>) -> Kind {
    Kind::Number(true, Some(min), max)
}

const fn from(min: f64) -> Kind {
    Kind::Number(false, Some(min), None)
}

const fn within(min: f64, max: f64) -> Kind {
    Kind::Number(false, Some(min), Some(max))
}

const ANY: Kind = Kind::Number(false, None, None);

fn or_none(v: Option<impl ToString>) -> String {
    v.map_or_else(String::new, |v| v.to_string())
}

fn switch(v: bool) -> String {
    v.to_string()
}

const TABLE: &[Def] = &[
    // The game.
    def(
        "game",
        "game",
        Kind::Text,
        |g| g.o.game.clone(),
        "The game, by its name under games/",
    ),
    def(
        "game",
        "package",
        Kind::List,
        |g| g.o.packages.join("\n"),
        "Packages to play from: names or files",
    ),
    def(
        "game",
        "packages",
        Kind::List,
        |g| g.o.package_dirs.join("\n"),
        "Directories packages are looked for in",
    ),
    def(
        "game",
        "map",
        Kind::Text,
        |g| or_none(g.o.map.as_ref()),
        "The map, by its package's name or a path (the packages' own if empty)",
    ),
    def(
        "game",
        "content",
        Kind::Text,
        |g| or_none(g.o.content.as_ref()),
        "The game's content, a directory",
    ),
    def(
        "game",
        "units",
        whole(0.0, None),
        |g| g.o.units.to_string(),
        "Units a side to begin with",
    ),
    def(
        "game",
        "battle",
        on("--battle"),
        |g| switch(g.battle),
        "Bots play both sides, their bases close",
    ),
    def(
        "game",
        "battle2",
        on("--battle2"),
        |g| switch(g.battle2),
        "Bots play both sides, across the river",
    ),
    def(
        "game",
        "observer",
        Kind::Text,
        |g| or_none(g.o.observer),
        "The side whose view is shown, or all",
    ),
    def(
        "game",
        "teams",
        whole(0.0, None),
        |g| g.o.teams.to_string(),
        "Sides a test guest's units are split into",
    ),
    def(
        "game",
        "sim-speed",
        Kind::Text,
        |g| {
            if g.o.sim_speed >= 1e9 {
                "max".into()
            } else {
                g.o.sim_speed.to_string()
            }
        },
        "The game's speed: a number, or max",
    )
    .now(),
    def(
        "game",
        "param",
        whole(0.0, None),
        |g| or_none(g.o.param),
        "The game's own parameter",
    ),
    def(
        "game",
        "param2",
        whole(0.0, None),
        |g| g.o.param2.to_string(),
        "The game's second parameter",
    ),
    def(
        "game",
        "crater-scale",
        within(0.01, 655.35),
        |g| or_none(g.crater_scale),
        "How deep killed units' craters are",
    ),
    def(
        "game",
        "workers",
        whole(1.0, None),
        |g| g.o.workers.to_string(),
        "Threads the simulation runs on",
    ),
    def(
        "game",
        "camera",
        Kind::Text,
        |_| String::new(),
        "Where the camera begins: X,Z,DIST,YAW,PITCH[,FOCUS_Y]",
    ),
    // A network game.
    def(
        "network",
        "connect",
        Kind::Text,
        |g| or_none(g.connect),
        "The relay of a network game, ADDRESS:PORT",
    ),
    def(
        "network",
        "invite",
        Kind::Text,
        |g| or_none(g.invite.as_ref()),
        "The invite the relay printed for this player",
    ),
    def(
        "network",
        "trust-images",
        on("--trust-images"),
        |g| switch(g.trust_images),
        "Join late from another player's saved world",
    ),
    // Sound.
    def(
        "sound",
        "sound",
        off("--no-audio"),
        |g| switch(!g.o.no_audio),
        "Whether anything is heard",
    ),
    def(
        "sound",
        "volume",
        within(0.0, 1.0),
        |g| g.o.volumes.master.to_string(),
        "How loud everything is",
    )
    .now(),
    def(
        "sound",
        "volume-world",
        within(0.0, 1.0),
        |g| g.o.volumes.world.to_string(),
        "How loud the battle is",
    )
    .now(),
    def(
        "sound",
        "volume-ui",
        within(0.0, 1.0),
        |g| g.o.volumes.ui.to_string(),
        "How loud the interface is",
    )
    .now(),
    def(
        "sound",
        "volume-music",
        within(0.0, 1.0),
        |g| g.o.volumes.music.to_string(),
        "How loud the music is",
    )
    .now(),
    def(
        "sound",
        "audio",
        Kind::Choice(|| vec!["headphones", "speakers"]),
        |g| if g.o.speakers { "speakers" } else { "headphones" }.into(),
        "What the sound is mixed for",
    ),
    def(
        "sound",
        "music",
        Kind::Text,
        |g| or_none(g.o.music.as_ref()),
        "The music's set, STYLE/ARTIST, or off",
    ),
    def(
        "sound",
        "listener",
        within(0.0, 1.0),
        |g| g.o.listener.to_string(),
        "Where one listens: 0 at the eye, 1 at the ground looked at",
    ),
    // The window and the picture's output.
    def(
        "display",
        "vsync",
        Kind::Switch {
            on: Some("--fifo"),
            off: Some("--mailbox"),
        },
        |g| switch(g.o.present == PresentPolicy::Fifo),
        "Frames wait for the screen",
    )
    .now(),
    def(
        "display",
        "maximized",
        on("--maximized"),
        |g| switch(g.o.maximized),
        "The window fills the desktop",
    )
    .now(),
    def(
        "display",
        "hdr",
        Kind::Choice(|| vec!["auto", "off", "hdr10", "scrgb"]),
        |g| hdr_name(g.o.hdr).into(),
        "High dynamic range, where the screen has it",
    )
    .now(),
    def(
        "display",
        "paper-white",
        from(1.0),
        |g| or_none(g.o.paper_white),
        "How bright white is in HDR, nits",
    )
    .now(),
    def(
        "display",
        "peak",
        from(1.0),
        |g| or_none(g.o.peak),
        "The brightest the screen shows, nits",
    )
    .now(),
    def(
        "display",
        "display-gamut",
        Kind::Choice(|| vec!["", "bt709", "p3", "bt2020"]),
        |_| String::new(),
        "The colours an HDR picture may use",
    ),
    def(
        "display",
        "working-space",
        Kind::Choice(|| vec!["bt709", "bt2020"]),
        |g| {
            if g.o.working_space == Default::default() {
                "bt709"
            } else {
                "bt2020"
            }
            .into()
        },
        "The colours the scene is lit in",
    ),
    def(
        "display",
        "render-scale",
        within(0.5, 2.0),
        |g| g.o.render_scale.to_string(),
        "The scene's size, of the window's",
    ),
    def(
        "display",
        "sharpen",
        within(0.0, 1.0),
        |g| or_none(g.o.sharpen),
        "Sharpening",
    ),
    def(
        "display",
        "msaa",
        Kind::Choice(|| vec!["1", "2", "4", "8"]),
        |g| g.o.msaa.to_string(),
        "Samples a pixel at edges",
    ),
    def(
        "display",
        "frames-in-flight",
        whole(1.0, None),
        |g| g.o.frames_in_flight.to_string(),
        "Frames the GPU is given ahead",
    ),
    def(
        "display",
        "prepare-early",
        Kind::Choice(|| vec!["tick", "never", "always"]),
        |g| early_name(g.o.early).into(),
        "Frames prepared before the GPU is free",
    ),
    def(
        "display",
        "record-threads",
        whole(1.0, None),
        |g| g.o.record_threads.to_string(),
        "Threads that record a frame",
    ),
    // The scene.
    def(
        "graphics",
        "tileset",
        Kind::Text,
        |g| or_none(g.o.tileset.as_ref()),
        "The ground's textures, or none (the map's own if empty)",
    ),
    def(
        "graphics",
        "shadows",
        off("--no-shadows"),
        |g| switch(g.o.shadows),
        "The sun's shadows",
    ),
    def(
        "graphics",
        "sun-angle",
        within(0.0, 30.0),
        |g| g.o.sun_angle.to_string(),
        "How wide the sun is, degrees: how soft its shadows are",
    ),
    def(
        "graphics",
        "shadow-blend",
        within(0.01, 1.0),
        |_| String::new(),
        "How far shadow levels fade into each other",
    ),
    def(
        "graphics",
        "water",
        off("--no-water"),
        |g| switch(g.o.water),
        "The water's surface",
    ),
    def(
        "graphics",
        "water-quality",
        Kind::Choice(|| vec!["full", "refract", "reflect", "m7", "off"]),
        |g| water_name(g.o.water_quality).into(),
        "How the water is drawn",
    ),
    def(
        "graphics",
        "water-reflection",
        Kind::Choice(|| vec!["half", "full"]),
        |g| if g.o.reflection_scale == 1 { "full" } else { "half" }.into(),
        "The reflections' resolution",
    ),
    def(
        "graphics",
        "particles",
        off("--no-particles"),
        |g| switch(g.o.particles),
        "Fire and smoke",
    ),
    def(
        "graphics",
        "particles-full",
        Kind::Switch {
            on: Some("--particles-full"),
            off: Some("--particles-half"),
        },
        |g| switch(g.o.particles_full),
        "Particles at full resolution",
    ),
    def(
        "graphics",
        "particle-checkerboard",
        off("--no-particle-checkerboard"),
        |g| switch(g.o.particle_checkerboard),
        "Every other pixel of smooth smoke",
    ),
    def(
        "graphics",
        "particle-blend",
        Kind::Choice(|| PARTICLE_BLENDS.to_vec()),
        |g| g.o.particle_blend.into(),
        "How particles are blended",
    ),
    def(
        "graphics",
        "decals",
        off("--no-decals"),
        |g| switch(g.o.decals),
        "Scars on the ground",
    ),
    def(
        "graphics",
        "decal-relief",
        Kind::Choice(|| vec!["rcsm", "normal", "off"]),
        |g| relief_name(g.o.decal_relief.mode).into(),
        "How the scars' depth is drawn",
    ),
    def(
        "graphics",
        "decal-relief-strength",
        ANY,
        |g| g.o.decal_relief.strength.to_string(),
        "How deep the scars look",
    ),
    def(
        "graphics",
        "clouds",
        within(0.0, 1.0),
        |g| g.o.clouds.to_string(),
        "How much of the sky is clouds",
    ),
    def(
        "graphics",
        "bloom",
        from(0.0),
        |g| g.o.tone.bloom.to_string(),
        "The glow round bright light",
    ),
    def(
        "graphics",
        "auto-exposure",
        Kind::Switch {
            on: Some("--auto-exposure"),
            off: Some("--no-auto-exposure"),
        },
        |g| switch(g.auto_given.unwrap_or(true)),
        "The eye gets used to the light",
    ),
    def("graphics", "ev100", ANY, |g| g.o.tone.ev100.to_string(), "The exposure"),
    def(
        "graphics",
        "sun-lux",
        from(0.0),
        |g| g.o.tone.sun_illuminance.to_string(),
        "The sun's light",
    ),
    def(
        "graphics",
        "sky-lux",
        from(0.0),
        |g| g.o.tone.sky_illuminance.to_string(),
        "The sky's light",
    ),
    def(
        "graphics",
        "unit-lod-pixels",
        from(0.0),
        |g| g.o.unit_lod_pixels.to_string(),
        "How far a coarser model may stray, pixels",
    ),
    def(
        "graphics",
        "unit-lod-budget",
        from(0.0),
        |g| g.o.unit_lod_budget.to_string(),
        "Most triangles a pixel of a unit (0: any)",
    ),
    def(
        "graphics",
        "unit-min-pixels",
        from(0.0),
        |g| g.o.unit_min_pixels.to_string(),
        "The smallest a unit is drawn, pixels",
    ),
    // What a developer looks for.
    def(
        "advanced",
        "set",
        Kind::List,
        |g| g.o.set.trim_end().into(),
        "The game's own render settings, KEY=VALUE",
    ),
    def(
        "advanced",
        "model",
        Kind::List,
        |_| String::new(),
        "Models to draw classes with, [CLASS=]FILE",
    ),
    def(
        "advanced",
        "scars",
        Kind::Text,
        |g| or_none(g.o.scars.as_ref()),
        "The scars' pictures, a directory, or generated",
    ),
    def(
        "advanced",
        "client-module",
        Kind::Text,
        |g| or_none(g.o.client_module.as_ref()),
        "The game's client module: a name under client/, or a .wasm file",
    ),
    def(
        "advanced",
        "menu-module",
        Kind::Text,
        |g| or_none(g.o.menu_module.as_ref()),
        "The game's menu module: a name under client/, or a .wasm file",
    ),
    def(
        "advanced",
        "gpu-profile",
        on("--gpu-profile"),
        |g| switch(g.o.gpu_profile),
        "Time every pass from the start",
    ),
    def(
        "advanced",
        "audio-debug",
        on("--audio-debug"),
        |g| switch(g.o.audio_debug),
        "Print which sounds are played",
    ),
    def(
        "advanced",
        "quake",
        whole(0.0, Some(255.0)),
        |g| g.o.quake.to_string(),
        "The tick of a test's earthquake (0: none)",
    ),
    def(
        "advanced",
        "weights",
        on("--weights"),
        |g| switch(g.o.weights),
        "Show the ground's blend weights",
    ),
    def(
        "advanced",
        "decal-debug",
        Kind::Choice(|| DecalDebug::VIEWS.iter().map(|v| v.0).collect()),
        |g| {
            (DecalDebug::VIEWS.iter().find(|v| v.1 == g.o.decal_debug))
                .map_or("off", |v| v.0)
                .into()
        },
        "Show how the scars are made",
    ),
    def(
        "advanced",
        "rcsm-overlap",
        Kind::Choice(|| vec!["safe", "dominant", "independent"]),
        |g| overlap_name(g.o.decal_relief.overlap_mode).into(),
        "Relief where scars overlap",
    ),
    def(
        "advanced",
        "rcsm-steps",
        whole(0.0, None),
        |g| g.o.decal_relief.max_cone_steps.to_string(),
        "Relief: most cone steps",
    ),
    def(
        "advanced",
        "rcsm-refine",
        whole(0.0, None),
        |g| g.o.decal_relief.max_refine_steps.to_string(),
        "Relief: most refining steps",
    ),
    def(
        "advanced",
        "rcsm-min-pixels",
        from(0.0),
        |g| g.o.decal_relief.min_parallax_pixels.to_string(),
        "Relief: the least it moves a scar, pixels",
    ),
    def(
        "advanced",
        "rcsm-full-pixels",
        from(0.0),
        |g| g.o.decal_relief.full_parallax_pixels.to_string(),
        "Relief: from where it is full, pixels",
    ),
    def(
        "advanced",
        "rcsm-min-view-dot",
        within(0.0, 1.0),
        |g| g.o.decal_relief.min_view_normal_dot.to_string(),
        "Relief: the flattest look it is drawn at",
    ),
    def(
        "advanced",
        "rcsm-adaptive",
        off("--rcsm-force"),
        |g| switch(g.o.decal_relief.adaptive_quality),
        "Relief: less of it far away",
    ),
    def(
        "advanced",
        "bolts-show",
        whole(0.0, None),
        |g| g.o.bolts_show.to_string(),
        "Laser bolts to look at",
    ),
    def(
        "advanced",
        "lights",
        whole(0.0, None),
        |g| g.o.lights.to_string(),
        "Test lights around the camera",
    ),
];

/// The options no menu sees, and whether each takes a value.
const TOOLS: &[(&str, bool)] = &[
    ("--menu", false),
    ("--load", true),
    ("--saves", true),
    ("--help", false),
    ("-h", false),
    ("--seconds", true),
    ("--exercise", false),
    ("--probe-display", false),
    ("--capture", true),
    ("--capture-size", true),
    ("--capture-frames", true),
    ("--capture-seconds", true),
    ("--capture-zoom", true),
    ("--ticks", true),
    ("--explode", true),
    ("--bench", true),
    ("--bench-scars", true),
    ("--bench-scar-spread", true),
    ("--bench-output", true),
    ("--bench-size", true),
    ("--bench-shadow-pages", false),
    ("--bench-vision", false),
    ("--bench-water-quality", true),
    ("--bench-reflection", true),
    ("--frames", true),
    ("--warmup", true),
    ("--label", true),
    ("--out", true),
    ("--no-save", false),
];

pub fn hdr_name(request: HdrRequest) -> &'static str {
    match request {
        HdrRequest::Off => "off",
        HdrRequest::Auto => "auto",
        HdrRequest::Hdr10 => "hdr10",
        HdrRequest::ScRgb => "scrgb",
    }
}

fn early_name(early: ae_render::thread::Early) -> &'static str {
    use ae_render::thread::Early;
    match early {
        Early::Never => "never",
        Early::NewTick => "tick",
        Early::Always => "always",
    }
}

fn water_name(quality: crate::WaterQuality) -> &'static str {
    use crate::WaterQuality;
    match quality {
        WaterQuality::Off => "off",
        WaterQuality::M7 => "m7",
        WaterQuality::Reflect => "reflect",
        WaterQuality::Refract => "refract",
        WaterQuality::Full => "full",
    }
}

fn relief_name(mode: DecalReliefMode) -> &'static str {
    match mode {
        DecalReliefMode::Disabled => "off",
        DecalReliefMode::NormalMapping => "normal",
        DecalReliefMode::RobustConeStepMapping => "rcsm",
    }
}

fn overlap_name(mode: DecalParallaxOverlapMode) -> &'static str {
    match mode {
        DecalParallaxOverlapMode::NormalMappingFallback => "safe",
        DecalParallaxOverlapMode::DominantDecal => "dominant",
        DecalParallaxOverlapMode::IndependentExperimental => "independent",
    }
}

/// The settings that make a match what it is, which a save keeps. Not those
/// that say where the game itself comes from: a save goes on in the game that is
/// here, which its image is checked against.
const WORLD: [&str; 10] = [
    "map",
    "units",
    "battle",
    "battle2",
    "observer",
    "teams",
    "param",
    "param2",
    "crater-scale",
    "quake",
];

/// The settings that are a mixer's volume, and its bus.
const VOLUMES: [(&str, u32); 4] = [
    ("volume", MASTER),
    ("volume-world", BUS_WORLD),
    ("volume-ui", BUS_UI),
    ("volume-music", BUS_MUSIC),
];

/// A command line: each option with its value, in order.
#[derive(Clone, Default)]
pub struct Line(Vec<(String, Option<String>)>);

impl Line {
    fn new(args: impl IntoIterator<Item = String>) -> Self {
        let mut args = args.into_iter();
        let mut line = Vec::new();
        while let Some(flag) = args.next() {
            let valued = TOOLS.iter().any(|&(tool, valued)| tool == flag && valued)
                || TABLE
                    .iter()
                    .any(|d| !matches!(d.kind, Kind::Switch { .. }) && d.is(&flag).is_some());
            // (An option not known stands alone: `read_args` names it.)
            let value = if valued { args.next() } else { None };
            line.push((flag, value));
        }
        Self(line)
    }

    fn args(&self) -> impl Iterator<Item = String> {
        self.0
            .iter()
            .flat_map(|(flag, value)| [Some(flag), value.as_ref()])
            .flatten()
            .cloned()
    }

    /// What it says of a setting (`None`: nothing).
    fn value(&self, def: &Def) -> Option<String> {
        let mut said = self.0.iter().filter_map(|(flag, value)| Some((def.is(flag)?, value)));
        match def.kind {
            Kind::Switch { .. } => said.next_back().map(|(on, _)| on.to_string()),
            Kind::List => {
                let all: Vec<&str> = said.filter_map(|(_, value)| value.as_deref()).collect();
                (!all.is_empty()).then(|| all.join("\n"))
            }
            _ => said.next_back()?.1.clone(),
        }
    }

    /// Say `value` of a setting in place of what it said (empty: nothing).
    fn set(&mut self, def: &Def, value: &str) -> Result<()> {
        let flag = || format!("--{}", def.name);
        let said: Vec<(String, Option<String>)> = match def.kind {
            _ if value.is_empty() => Vec::new(),
            Kind::Switch { on, off } => {
                let flag = match value {
                    "true" => on,
                    "false" => off,
                    _ => anyhow::bail!("{} is true or false, not {value:?}", def.name),
                };
                flag.map(|flag| (flag.to_string(), None)).into_iter().collect()
            }
            Kind::List => (value.lines().filter(|l| !l.is_empty()))
                .map(|l| (flag(), Some(l.to_string())))
                .collect(),
            Kind::Number(_, min, max) => {
                let n: f64 = value
                    .trim()
                    .parse()
                    .ok()
                    .filter(|n: &f64| n.is_finite())
                    .with_context(|| format!("{} is a number, not {value:?}", def.name))?;
                // (A range is of f32s mostly: its ends as those.)
                let low = min.is_some_and(|min| n < min && (n as f32) < min as f32);
                let high = max.is_some_and(|max| n > max && (n as f32) > max as f32);
                ensure!(
                    !low && !high,
                    "{} is {}{}, not {value}",
                    def.name,
                    min.map_or_else(String::new, |min| format!("from {min}")),
                    max.map_or_else(|| " up".to_string(), |max| format!(" to {max}"))
                );
                vec![(flag(), Some(value.trim().to_string()))]
            }
            Kind::Choice(_) | Kind::Text => vec![(flag(), Some(value.to_string()))],
        };
        // By itself, as the command line reads it.
        read_args(Self(said.clone()).args())?;
        self.0.retain(|(flag, _)| def.is(flag).is_none());
        self.0.extend(said);
        Ok(())
    }
}

impl Line {
    /// What it says of the [`WORLD`]'s settings.
    fn world(&self) -> BTreeMap<String, String> {
        let said = |name: &&str| Some((name.to_string(), self.value(find(name)?)?));
        let mut world: BTreeMap<String, String> = WORLD.iter().filter_map(said).collect();
        // (A path holds from any directory.)
        if let Some(map) = world.get_mut("map")
            && let Ok(path) = std::fs::canonicalize(&*map)
        {
            *map = path.to_string_lossy().into();
        }
        world
    }
}

struct Inner {
    line: Line,
    /// The match's sound, whose volumes the game's HUD changes too.
    sound: Option<Arc<Output>>,
}

impl Inner {
    /// Take the volumes that are heard into the command line.
    fn hear(&mut self) {
        let Some(sound) = &self.sound else { return };
        for (name, bus) in VOLUMES {
            let def = find(name).expect("a volume's setting");
            let (heard, said) = (sound.volume(bus), self.line.value(def).unwrap_or_else(|| def.default()));
            if said.parse() != Ok(heard) {
                let _ = self.line.set(def, &heard.to_string());
            }
        }
    }
}

/// The settings as they are now, shared by the window and the client step.
#[derive(Clone)]
pub struct Settings(Arc<Mutex<Inner>>);

fn find(name: &str) -> Option<&'static Def> {
    TABLE.iter().find(|d| d.name == name)
}

impl Settings {
    /// Those of a command line (without the program's name).
    pub fn new(args: impl IntoIterator<Item = String>) -> Self {
        Self(Arc::new(Mutex::new(Inner {
            line: Line::new(args),
            sound: None,
        })))
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.0.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// The volumes are `sound`'s from now on (`None`: the match is over, and
    /// they stay as they were heard last).
    pub fn follow(&self, sound: Option<Arc<Output>>) {
        let mut inner = self.lock();
        inner.hear();
        inner.sound = sound;
    }

    /// A setting was changed past them, by a key: so it is now.
    pub fn note(&self, name: &str, value: &str) {
        if let Some(def) = find(name) {
            let _ = self.lock().line.set(def, value);
        }
    }

    /// The keys' speed ([`crate::sim::SimSpeed`]).
    pub fn note_speed(&self, speed: f32) {
        match speed >= 1e9 {
            true => self.note("sim-speed", "max"),
            false => self.note("sim-speed", &speed.to_string()),
        }
    }

    /// What they say, nothing loaded.
    pub fn given(&self) -> Result<Given> {
        let args: Vec<String> = self.lock().line.args().collect();
        read_args(args.into_iter())
    }

    /// The options of the next match: its packages, content and map are
    /// loaded.
    pub fn options(&self) -> Result<Options> {
        let line = {
            let mut inner = self.lock();
            inner.hear();
            inner.line.clone()
        };
        let mut o = complete(read_args(line.args())?)?;
        o.world = line.world();
        Ok(o)
    }

    /// Make the settings of a match's world those of `world`, the ones it does
    /// not say their defaults. Returns the command line before.
    pub fn set_world(&self, world: &BTreeMap<String, String>) -> Result<Line> {
        if let Some(other) = world.keys().find(|k| !WORLD.contains(&k.as_str())) {
            anyhow::bail!("the save has a setting {other:?} that is not of a match's world");
        }
        let mut inner = self.lock();
        inner.hear();
        let mut line = inner.line.clone();
        for name in WORLD {
            let def = find(name).expect("a setting of the world's");
            line.set(def, world.get(name).map_or("", String::as_str))?;
        }
        Ok(std::mem::replace(&mut inner.line, line))
    }

    /// The command line as [`Self::set_world`] found it.
    pub fn put_back(&self, line: Line) {
        self.lock().line = line;
    }

    /// Every setting, as it is.
    pub fn list(&self) -> Vec<Setting> {
        let mut inner = self.lock();
        inner.hear();
        let given = Given::default();
        TABLE
            .iter()
            .map(|def| {
                let default = (def.get)(&given);
                Setting {
                    name: def.name.into(),
                    group: def.group.into(),
                    help: def.help.into(),
                    kind: match def.kind {
                        Kind::Switch { .. } => SettingKind::Switch,
                        Kind::Number(whole, min, max) => SettingKind::Number { whole, min, max },
                        Kind::Choice(of) => SettingKind::Choice(of().into_iter().map(String::from).collect()),
                        Kind::Text => SettingKind::Text,
                        Kind::List => SettingKind::List,
                    },
                    value: inner.line.value(def).unwrap_or_else(|| default.clone()),
                    default,
                    applies: def.applies,
                }
            })
            .collect()
    }

    /// Give setting `name` another value (empty: its default). Returns the
    /// value it has now, and whether that takes effect at once (a volume
    /// already did).
    pub fn set(&self, name: &str, value: &str) -> Result<(String, bool)> {
        let def = find(name).with_context(|| format!("there is no setting {name:?}"))?;
        let mut inner = self.lock();
        inner.hear();
        inner.line.set(def, value)?;
        let value = inner.line.value(def).unwrap_or_else(|| def.default());
        if let Some((_, bus)) = VOLUMES.iter().find(|v| v.0 == name)
            && let Some(sound) = &inner.sound
            && let Ok(volume) = value.parse()
        {
            sound.set_volume(*bus, volume);
        }
        Ok((value, def.applies == Applies::Now))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings(args: &str) -> Settings {
        Settings::new(args.split_whitespace().map(String::from))
    }

    fn value(s: &Settings, name: &str) -> String {
        s.list().into_iter().find(|s| s.name == name).unwrap().value
    }

    /// Every option `read_args` knows is a setting or a tool's, takes a value
    /// when the tables say so, and is in the usage; and the other way round.
    #[test]
    fn every_option_of_the_command_line_is_in_the_tables() {
        let source = include_str!("lib.rs");
        let from = source.find("fn read_args(").unwrap();
        let body = &source[from..from + source[from..].find("\nfn complete(").unwrap()];
        let mut arms = std::collections::BTreeMap::new();
        for line in body.lines() {
            let Some((left, right)) = line.trim().split_once(" => ").or(line.trim().split_once(" =>")) else {
                continue;
            };
            for flag in left.split(" | ").filter_map(|f| f.strip_prefix('"')?.strip_suffix('"')) {
                if flag.starts_with('-') {
                    arms.insert(flag.to_string(), right.to_string());
                }
            }
        }
        assert!(arms.len() > 100, "found {}", arms.len());
        for flag in arms.keys() {
            let setting = TABLE.iter().filter(|d| d.is(flag).is_some()).count();
            let tool = TOOLS.iter().filter(|t| t.0 == flag).count();
            assert_eq!(setting + tool, 1, "{flag} is in one table, once");
            let valued = Line::new([flag.clone(), "x".into()]).0.len() == 1;
            let takes = body.contains(&format!("value(\"{flag}\""));
            assert_eq!(valued, takes, "{flag} takes a value: {takes}");
        }
        let flags = |d: &Def| match d.kind {
            Kind::Switch { on, off } => [on, off].into_iter().flatten().map(String::from).collect(),
            _ => vec![format!("--{}", d.name)],
        };
        let usage: Vec<&str> = crate::USAGE.split(['[', ']', ' ', '|']).collect();
        for def in TABLE {
            for flag in flags(def) {
                assert!(arms.contains_key(&flag), "{flag} is no option");
                assert!(
                    flag == "--fifo" || usage.contains(&flag.as_str()),
                    "{flag} is not in the usage"
                );
            }
        }
        for (flag, _) in TOOLS {
            assert!(arms.contains_key(*flag), "{flag} is no option");
        }
    }

    /// Each setting reads back what its option was given, its default too: the
    /// table's getter and the option are about the same thing.
    #[test]
    fn a_setting_is_what_its_option_sets() {
        // Read nowhere but in a match's options, or no option for its default.
        let unread = [
            "camera",
            "display-gamut",
            "shadow-blend",
            "model",
            "set",
            "invite",
            "tileset",
            "package",
        ];
        for def in TABLE {
            let default = def.default();
            let mut values = Vec::new();
            match def.kind {
                Kind::Switch { .. } => values.extend(["true".to_string(), "false".into()]),
                Kind::Number(_, min, max) => {
                    let low = min.unwrap_or(1.0);
                    let high = max.unwrap_or(low + 3.0);
                    values.extend([low.to_string(), high.to_string()]);
                }
                Kind::Choice(of) => {
                    let of = of();
                    assert!(of.contains(&default.as_str()), "{}: {default:?}", def.name);
                    values.extend(of.into_iter().filter(|v| !v.is_empty()).map(String::from));
                }
                Kind::Text | Kind::List => {}
            }
            values.extend(Some(default.clone()).filter(|d| !d.is_empty()));
            for value in values {
                let mut line = Line::default();
                line.set(def, &value)
                    .unwrap_or_else(|e| panic!("{} {value}: {e:#}", def.name));
                let given = read_args(line.args()).unwrap();
                if !unread.contains(&def.name) {
                    let (got, want) = ((def.get)(&given), &value);
                    let same = got == *want || got.parse::<f32>().is_ok_and(|g| want.parse() == Ok(g));
                    assert!(same, "{} given {want} is {got}", def.name);
                }
            }
        }
    }

    /// The command line is what the settings say, in its own order; a
    /// setting changed replaces every option of it, and its default leaves
    /// none.
    #[test]
    fn a_changed_setting_replaces_its_options() {
        let s = settings("--units 500 --mailbox --set a=1 --units 700 --set b=2 --seconds 3 --no-water");
        assert_eq!(value(&s, "units"), "700");
        assert_eq!(value(&s, "vsync"), "false");
        assert_eq!(value(&s, "water"), "false");
        assert_eq!(value(&s, "set"), "a=1\nb=2");
        assert_eq!(s.set("units", "40").unwrap(), ("40".into(), false));
        assert_eq!(s.set("vsync", "true").unwrap(), ("true".into(), true));
        assert_eq!(s.set("set", "c=3").unwrap().0, "c=3");
        assert_eq!(s.set("water", "").unwrap().0, "true");
        let args: Vec<String> = s.lock().line.args().collect();
        assert_eq!(args.join(" "), "--seconds 3 --units 40 --fifo --set c=3");
        assert_eq!(s.given().unwrap().o.seconds, Some(3.0), "a tool's option stays");
    }

    /// A save's settings replace those of the match's world, and no other; put
    /// back, all are as they were.
    #[test]
    fn a_save_s_settings_are_the_world_s_alone() {
        let s = settings("--units 500 --battle --mailbox --volume 0.5");
        assert_eq!(
            s.lock().line.world(),
            [("units", "500"), ("battle", "true")]
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .into()
        );
        let args = |s: &Settings| s.lock().line.args().collect::<Vec<_>>().join(" ");
        let before = args(&s);
        let saved = BTreeMap::from([("units".into(), "40".into()), ("observer".into(), "1".into())]);
        let line = s.set_world(&saved).unwrap();
        assert_eq!(args(&s), "--mailbox --volume 0.5 --units 40 --observer 1");
        assert_eq!(s.lock().line.world(), saved);
        s.put_back(line);
        assert_eq!(args(&s), before);
        for bad in [("volume", "1"), ("units", "many")] {
            let bad = BTreeMap::from([(bad.0.to_string(), bad.1.to_string())]);
            assert!(s.set_world(&bad).is_err());
            assert_eq!(args(&s), before);
        }
    }

    /// A value the option would refuse is refused with its reason, and
    /// changes nothing.
    #[test]
    fn a_bad_value_is_refused_and_changes_nothing() {
        let s = settings("--units 500");
        for (name, value, says) in [
            ("units", "many", "a number"),
            ("units", "-1", "from 0"),
            ("units", "1.5", "--units"),
            ("clouds", "2", "from 0 to 1"),
            ("msaa", "3", "--msaa"),
            ("hdr", "loud", "--hdr"),
            ("shadows", "perhaps", "true or false"),
            ("connect", "nowhere", "--connect"),
            ("capture", "x.ppm", "no setting"),
            ("help", "", "no setting"),
        ] {
            let e = format!("{:#}", s.set(name, value).unwrap_err());
            assert!(e.contains(says), "{name} {value}: {e}");
        }
        let args: Vec<String> = s.lock().line.args().collect();
        assert_eq!(args.join(" "), "--units 500");
    }

    /// The HUD's levers move the mixer's volumes past the command line: the
    /// settings are what is heard, and the next match begins with it.
    #[test]
    fn the_volumes_are_the_ones_heard() {
        let (audio, _mixer) = ae_audio::Audio::new(Arc::new(|_: &str| None));
        let sound = Arc::new(Output::new(audio));
        let s = settings("");
        s.follow(Some(sound.clone()));
        sound.set_volume(BUS_MUSIC, 0.25);
        assert_eq!(value(&s, "volume-music"), "0.25");
        s.set("volume", "0.5").unwrap();
        assert_eq!(sound.volume(MASTER), 0.5);
        sound.set_volume(BUS_WORLD, 0.75);
        s.follow(None);
        sound.set_volume(BUS_WORLD, 0.1);
        let v = s.given().unwrap().o.volumes;
        assert_eq!((v.master, v.world, v.music, v.ui), (0.5, 0.75, 0.25, 1.0));
    }
}
