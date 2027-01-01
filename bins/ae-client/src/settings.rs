//! The client's settings: every option of its command line that says how to
//! play, in one table ([`TABLE`]), with the command line as what they are
//! kept in. A game's menu lists and changes them by name
//! ([`Settings::list`], [`Settings::set`]); each match reads the command line
//! they make ([`Settings::options`]), so a setting means in the menu exactly
//! what its option means in a terminal, and is refused for the same reasons.
//!
//! What the player gives a value stays from one run to the next
//! ([`Settings::keep_in`]): the settings of how the game looks and sounds, not
//! those of one match ([`Def::kept`]). A value on the command line goes before
//! the kept one and is for its run alone; a kept value that is none any more
//! leaves the setting its default.
//!
//! The options that have the client do something else (a capture, a
//! benchmark, `--menu` itself) are [`TOOLS`]: no menu sees them. A test holds
//! the two tables against the arms of [`crate::read_args`].

use crate::audio::Output;
use crate::{Given, Options, PARTICLE_BLENDS, complete, kept, read_args};
use ae_render::decals::{DecalDebug, DecalParallaxOverlapMode, DecalReliefMode};
use ae_render::swapchain::{HdrRequest, PresentPolicy};
use ae_render_abi::module::audio::{BUS_MUSIC, BUS_UI, BUS_WORLD, MASTER};
use ae_render_abi::settings::{self as abi, Declared};
use ae_sim::schema::custom_sections;
use ae_ui_sdk::{Applies, Choice, Curve, Setting, SettingKind};
use anyhow::{Context, Result, ensure};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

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
    Number(Range),
    /// The values with their labels.
    Choice(fn() -> Vec<(&'static str, &'static str)>),
    Text,
    List,
}

/// A number's values.
#[derive(Clone, Copy)]
struct Range {
    whole: bool,
    min: Option<f64>,
    max: Option<f64>,
    step: Option<f64>,
    unit: &'static str,
    curve: Curve,
}

struct Def {
    name: &'static str,
    /// Where it stands: `Tab/Section/Subsection`, the last left out mostly.
    place: &'static str,
    label: &'static str,
    help: &'static str,
    kind: Kind,
    applies: Applies,
    /// Its value in what a command line gave: with nothing said, its default.
    get: fn(&Given) -> String,
}

const fn def(
    place: &'static str,
    name: &'static str,
    label: &'static str,
    kind: Kind,
    get: fn(&Given) -> String,
    help: &'static str,
) -> Def {
    Def {
        name,
        place,
        label,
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

    /// Whether the player's value stays from one run to the next. Not what is
    /// of one match, or what a developer looks for; and not the ground's
    /// textures, which go with the map.
    fn kept(&self) -> bool {
        let tab = self.place.split('/').next().unwrap_or_default();
        matches!(tab, "Sound" | "Display" | "Graphics") && self.name != "tileset" || self.name == "workers"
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

const fn number(whole: bool, min: Option<f64>, max: Option<f64>) -> Kind {
    Kind::Number(Range {
        whole,
        min,
        max,
        step: None,
        unit: "",
        curve: Curve::Even,
    })
}

const fn whole(min: f64, max: Option<f64>) -> Kind {
    number(true, Some(min), max)
}

const fn from(min: f64) -> Kind {
    number(false, Some(min), None)
}

const fn within(min: f64, max: f64) -> Kind {
    number(false, Some(min), Some(max))
}

const ANY: Kind = number(false, None, None);

/// A volume: a lever at its middle sounds half as loud.
const LOUDNESS: Kind = match within(0.0, 1.0) {
    Kind::Number(range) => Kind::Number(Range {
        curve: Curve::Loudness,
        ..range
    }),
    kind => kind,
};

impl Kind {
    const fn unit(self, unit: &'static str) -> Self {
        match self {
            Self::Number(range) => Self::Number(Range { unit, ..range }),
            kind => kind,
        }
    }

    const fn step(self, step: f64) -> Self {
        match self {
            Self::Number(range) => Self::Number(Range {
                step: Some(step),
                ..range
            }),
            kind => kind,
        }
    }
}

fn or_none(v: Option<impl ToString>) -> String {
    v.map_or_else(String::new, |v| v.to_string())
}

fn switch(v: bool) -> String {
    v.to_string()
}

/// The tab for what a developer looks for.
const ADVANCED: &str = "Advanced";

const TABLE: &[Def] = &[
    // The game.
    def(
        "Game/Match",
        "map",
        "Map",
        Kind::Text,
        |g| or_none(g.o.map.as_ref()),
        "The map, by its package's name or a path (the packages' own if empty)",
    ),
    def(
        "Game/Match",
        "units",
        "Units a side",
        whole(0.0, None),
        |g| g.o.units.to_string(),
        "Units a side to begin with",
    ),
    def(
        "Game/Match",
        "battle",
        "Battle",
        on("--battle"),
        |g| switch(g.battle),
        "Bots play both sides, their bases close",
    ),
    def(
        "Game/Match",
        "battle2",
        "River battle",
        on("--battle2"),
        |g| switch(g.battle2),
        "Bots play both sides, across the river",
    ),
    def(
        "Game/Match",
        "observer",
        "Side",
        Kind::Text,
        |g| or_none(g.o.observer),
        "The side whose view is shown, or all",
    ),
    def(
        "Game/Match",
        "teams",
        "Sides",
        whole(0.0, None),
        |g| g.o.teams.to_string(),
        "Sides a test guest's units are split into",
    ),
    def(
        "Game/Match",
        "sim-speed",
        "Speed",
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
        "Game/Rules",
        "param",
        "Parameter",
        whole(0.0, None),
        |g| or_none(g.o.param),
        "The game's own parameter",
    ),
    def(
        "Game/Rules",
        "param2",
        "Second parameter",
        whole(0.0, None),
        |g| g.o.param2.to_string(),
        "The game's second parameter",
    ),
    def(
        "Game/Rules",
        "crater-scale",
        "Crater depth",
        within(0.01, 655.35),
        |g| or_none(g.crater_scale),
        "How deep killed units' craters are",
    ),
    def(
        "Game/Rules",
        "air",
        "Aircraft",
        Kind::Text,
        |g| g.air.map_or_else(String::new, |n| n.map(|n| n.to_string()).join(",")),
        "The aircraft each side starts with: JETS,GUNSHIPS,SCOUTS (one for twelve units if empty)",
    ),
    def(
        "Game/Simulation",
        "workers",
        "Threads",
        whole(1.0, None),
        |g| g.o.workers.to_string(),
        "Threads the simulation runs on",
    ),
    def(
        "Game/Match",
        "camera",
        "Camera",
        Kind::Text,
        |_| String::new(),
        "Where the camera begins: X,Z,DIST,YAW,PITCH[,FOCUS_Y]",
    ),
    def(
        "Game/Packages",
        "game",
        "Game",
        Kind::Text,
        |g| g.o.game.clone(),
        "The game, by its name under games/",
    ),
    def(
        "Game/Packages",
        "package",
        "Packages",
        Kind::List,
        |g| g.o.packages.join("\n"),
        "Packages to play from: names or files",
    ),
    def(
        "Game/Packages",
        "packages",
        "Package directories",
        Kind::List,
        |g| g.o.package_dirs.join("\n"),
        "Directories packages are looked for in",
    ),
    def(
        "Game/Packages",
        "content",
        "Content",
        Kind::Text,
        |g| or_none(g.o.content.as_ref()),
        "The game's content, a directory",
    ),
    // A network game.
    def(
        "Network/Join a game",
        "connect",
        "Relay",
        Kind::Text,
        |g| or_none(g.connect),
        "The relay of a network game, ADDRESS:PORT",
    ),
    def(
        "Network/Join a game",
        "invite",
        "Invite",
        Kind::Text,
        |g| or_none(g.invite.as_ref()),
        "The invite the relay printed for this player",
    ),
    def(
        "Network/Join a game",
        "trust-images",
        "Trust saved worlds",
        on("--trust-images"),
        |g| switch(g.trust_images),
        "Join late from another player's saved world",
    ),
    // Sound.
    def(
        "Sound/Output",
        "sound",
        "Sound",
        off("--no-audio"),
        |g| switch(!g.o.no_audio),
        "Whether anything is heard",
    ),
    def(
        "Sound/Volume",
        "volume",
        "Everything",
        LOUDNESS,
        |g| g.o.volumes.master.to_string(),
        "How loud everything is",
    )
    .now(),
    def(
        "Sound/Volume",
        "volume-world",
        "Battle",
        LOUDNESS,
        |g| g.o.volumes.world.to_string(),
        "How loud the battle is",
    )
    .now(),
    def(
        "Sound/Volume",
        "volume-ui",
        "Interface",
        LOUDNESS,
        |g| g.o.volumes.ui.to_string(),
        "How loud the interface is",
    )
    .now(),
    def(
        "Sound/Volume",
        "volume-music",
        "Music",
        LOUDNESS,
        |g| g.o.volumes.music.to_string(),
        "How loud the music is",
    )
    .now(),
    def(
        "Sound/Output",
        "audio",
        "Mixed for",
        Kind::Choice(|| vec![("headphones", "Headphones"), ("speakers", "Speakers")]),
        |g| if g.o.speakers { "speakers" } else { "headphones" }.into(),
        "What the sound is mixed for",
    ),
    def(
        "Sound/Music",
        "music",
        "Music set",
        Kind::Text,
        |g| or_none(g.o.music.as_ref()),
        "The music's set, STYLE/ARTIST, or off",
    ),
    def(
        "Sound/Output",
        "listener",
        "Listener",
        within(0.0, 1.0).step(0.05),
        |g| g.o.listener.to_string(),
        "Where one listens: 0 at the eye, 1 at the ground looked at",
    ),
    // The window and the picture's output.
    def(
        "Display/Window",
        "vsync",
        "Vertical sync",
        Kind::Switch {
            on: Some("--fifo"),
            off: Some("--mailbox"),
        },
        |g| switch(g.o.present == PresentPolicy::Fifo),
        "Frames wait for the screen",
    )
    .now(),
    def(
        "Display/Window",
        "native-resolution",
        "Use display native resolution",
        on("--native-resolution"),
        |g| switch(g.o.native_resolution),
        "Sharper on a scaled desktop, but slower",
    )
    .now(),
    def(
        "Display/Window",
        "fullscreen",
        "Fullscreen",
        on("--fullscreen"),
        |g| switch(g.o.fullscreen),
        "The game covers the whole screen; Alt+Tab still goes to other windows",
    )
    .now(),
    def(
        "Display/High dynamic range",
        "hdr",
        "HDR",
        Kind::Choice(|| {
            vec![
                ("auto", "Automatic"),
                ("off", "Off"),
                ("hdr10", "HDR10"),
                ("scrgb", "scRGB"),
            ]
        }),
        |g| hdr_name(g.o.hdr).into(),
        "High dynamic range, where the screen has it",
    )
    .now(),
    def(
        "Display/High dynamic range",
        "paper-white",
        "White",
        from(1.0).unit("nits"),
        |g| or_none(g.o.paper_white),
        "How bright white is in HDR",
    )
    .now(),
    def(
        "Display/High dynamic range",
        "peak",
        "Peak",
        from(1.0).unit("nits"),
        |g| or_none(g.o.peak),
        "The brightest the screen shows",
    )
    .now(),
    def(
        "Display/High dynamic range",
        "display-gamut",
        "Screen colours",
        Kind::Choice(|| {
            vec![
                ("", "Automatic"),
                ("bt709", "BT.709"),
                ("p3", "P3"),
                ("bt2020", "BT.2020"),
            ]
        }),
        |_| String::new(),
        "The colours an HDR picture may use",
    ),
    def(
        "Display/High dynamic range",
        "working-space",
        "Scene colours",
        Kind::Choice(|| vec![("bt709", "BT.709"), ("bt2020", "BT.2020")]),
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
        "Display/Sharpness",
        "render-scale",
        "Scene size",
        within(0.5, 2.0).unit("x").step(0.05),
        |g| g.o.render_scale.to_string(),
        "The scene's size, of the window's",
    ),
    def(
        "Display/Sharpness",
        "sharpen",
        "Sharpening",
        within(0.0, 1.0).step(0.05),
        |g| or_none(g.o.sharpen),
        "Sharpening",
    ),
    def(
        "Display/Sharpness",
        "msaa",
        "Smooth edges",
        Kind::Choice(|| vec![("1", "Off"), ("2", "2x"), ("4", "4x"), ("8", "8x")]),
        |g| g.o.msaa.unwrap_or(crate::MSAA).to_string(),
        "Samples a pixel at edges",
    ),
    def(
        "Display/Frames",
        "frames-in-flight",
        "Frames ahead",
        whole(1.0, None),
        |g| g.o.frames_in_flight.to_string(),
        "Frames the GPU is given ahead",
    ),
    def(
        "Display/Frames",
        "prepare-early",
        "Prepare early",
        Kind::Choice(|| vec![("tick", "New ticks"), ("never", "Never"), ("always", "Always")]),
        |g| early_name(g.o.early).into(),
        "Frames prepared before the GPU is free",
    ),
    def(
        "Display/Frames",
        "record-threads",
        "Recording threads",
        whole(1.0, None),
        |g| g.o.record_threads.to_string(),
        "Threads that record a frame",
    ),
    // The scene.
    def(
        "Graphics/Ground",
        "tileset",
        "Textures",
        Kind::Text,
        |g| or_none(g.o.tileset.as_ref()),
        "The ground's textures, or none (the map's own if empty)",
    ),
    def(
        "Graphics/Shadows",
        "shadows",
        "Shadows",
        off("--no-shadows"),
        |g| switch(g.o.shadows),
        "The sun's shadows",
    ),
    def(
        "Graphics/Shadows",
        "sun-angle",
        "Softness",
        within(0.0, 30.0).unit("degrees").step(0.25),
        |g| g.o.sun_angle.to_string(),
        "How wide the sun is, degrees: how soft its shadows are",
    ),
    def(
        "Graphics/Shadows",
        "shadow-blend",
        "Blend of levels",
        within(0.01, 1.0).step(0.01),
        |_| String::new(),
        "How far shadow levels fade into each other",
    ),
    def(
        "Graphics/Water",
        "water",
        "Water",
        off("--no-water"),
        |g| switch(g.o.water),
        "The water's surface",
    ),
    def(
        "Graphics/Water",
        "water-quality",
        "Quality",
        Kind::Choice(|| {
            vec![
                ("full", "Full"),
                ("refract", "Refraction"),
                ("reflect", "Reflections"),
                ("m7", "Plain"),
                ("off", "Off"),
            ]
        }),
        |g| water_name(g.o.water_quality).into(),
        "How the water is drawn",
    ),
    def(
        "Graphics/Water",
        "water-reflection",
        "Reflections",
        Kind::Choice(|| vec![("half", "Half size"), ("full", "Full size")]),
        |g| if g.o.reflection_scale == 1 { "full" } else { "half" }.into(),
        "The reflections' resolution",
    ),
    def(
        "Graphics/Fire and smoke",
        "particles",
        "Fire and smoke",
        off("--no-particles"),
        |g| switch(g.o.particles),
        "Fire and smoke",
    ),
    def(
        "Graphics/Fire and smoke",
        "particles-full",
        "Full resolution",
        Kind::Switch {
            on: Some("--particles-full"),
            off: Some("--particles-half"),
        },
        |g| switch(g.o.particles_full),
        "Particles at full resolution",
    ),
    def(
        "Graphics/Fire and smoke",
        "particle-checkerboard",
        "Every other pixel",
        off("--no-particle-checkerboard"),
        |g| switch(g.o.particle_checkerboard),
        "Every other pixel of smooth smoke",
    ),
    def(
        "Graphics/Fire and smoke",
        "particle-blend",
        "Blending",
        Kind::Choice(|| {
            PARTICLE_BLENDS
                .map(|b| (b, if b == "sorted" { "Sorted" } else { "Packets" }))
                .to_vec()
        }),
        |g| g.o.particle_blend.into(),
        "How particles are blended",
    ),
    def(
        "Graphics/Ground/Scars",
        "decals",
        "Scars",
        off("--no-decals"),
        |g| switch(g.o.decals),
        "Scars on the ground",
    ),
    def(
        "Graphics/Ground/Scars",
        "decal-relief",
        "Relief",
        Kind::Choice(|| vec![("rcsm", "Deep"), ("normal", "Shaded"), ("off", "Off")]),
        |g| relief_name(g.o.decal_relief.mode).into(),
        "How the scars' depth is drawn",
    ),
    def(
        "Graphics/Ground/Scars",
        "decal-relief-strength",
        "Relief depth",
        ANY,
        |g| g.o.decal_relief.strength.to_string(),
        "How deep the scars look",
    ),
    def(
        "Graphics/Sky",
        "clouds",
        "Clouds",
        within(0.0, 1.0).step(0.05),
        |g| g.o.clouds.to_string(),
        "How much of the sky is clouds",
    ),
    def(
        "Graphics/Light",
        "bloom",
        "Glow",
        from(0.0),
        |g| g.o.tone.bloom.to_string(),
        "The glow round bright light",
    ),
    def(
        "Graphics/Light",
        "auto-exposure",
        "Automatic exposure",
        Kind::Switch {
            on: Some("--auto-exposure"),
            off: Some("--no-auto-exposure"),
        },
        |g| switch(g.auto_given.unwrap_or(true)),
        "The eye gets used to the light",
    ),
    def(
        "Graphics/Light",
        "ev100",
        "Exposure",
        ANY.unit("EV"),
        |g| g.o.tone.ev100.to_string(),
        "The exposure",
    ),
    def(
        "Graphics/Light",
        "sun-lux",
        "Sun",
        from(0.0).unit("lux"),
        |g| g.o.tone.sun_illuminance.to_string(),
        "The sun's light",
    ),
    def(
        "Graphics/Light",
        "sky-lux",
        "Sky",
        from(0.0).unit("lux"),
        |g| g.o.tone.sky_illuminance.to_string(),
        "The sky's light",
    ),
    def(
        "Graphics/Units/Detail",
        "unit-lod-pixels",
        "Coarser models",
        from(0.0).unit("px"),
        |g| g.o.unit_lod_pixels.to_string(),
        "How far a coarser model may stray, pixels",
    ),
    def(
        "Graphics/Units/Detail",
        "unit-lod-budget",
        "Most triangles",
        from(0.0),
        |g| g.o.unit_lod_budget.to_string(),
        "Most triangles a pixel of a unit (0: any)",
    ),
    def(
        "Graphics/Units/Detail",
        "unit-min-pixels",
        "Smallest unit",
        from(0.0).unit("px"),
        |g| g.o.unit_min_pixels.to_string(),
        "The smallest a unit is drawn, pixels",
    ),
    // What a developer looks for.
    def(
        "Advanced/Modules",
        "set",
        "Render settings",
        Kind::List,
        |g| g.o.set.trim_end().into(),
        "A developer's settings of the game's renderer, KEY=VALUE",
    ),
    def(
        "Advanced/Modules",
        "model",
        "Models",
        Kind::List,
        |_| String::new(),
        "Models to draw classes with, [CLASS=]FILE",
    ),
    def(
        "Advanced/Modules",
        "scars",
        "Scars' pictures",
        Kind::Text,
        |g| or_none(g.o.scars.as_ref()),
        "The scars' pictures, a directory, or generated",
    ),
    def(
        "Advanced/Modules",
        "client-module",
        "Client module",
        Kind::Text,
        |g| or_none(g.o.client_module.as_ref()),
        "The game's client module: a name under client/, or a .wasm file",
    ),
    def(
        "Advanced/Modules",
        "menu-module",
        "Menu module",
        Kind::Text,
        |g| or_none(g.o.menu_module.as_ref()),
        "The game's menu module: a name under client/, or a .wasm file",
    ),
    def(
        "Advanced/Diagnostics",
        "gpu-profile",
        "Time the passes",
        on("--gpu-profile"),
        |g| switch(g.o.gpu_profile),
        "Time every pass from the start",
    ),
    def(
        "Advanced/Diagnostics",
        "audio-debug",
        "Print sounds",
        on("--audio-debug"),
        |g| switch(g.o.audio_debug),
        "Print which sounds are played",
    ),
    def(
        "Advanced/Diagnostics",
        "quake",
        "Earthquake",
        whole(0.0, Some(255.0)),
        |g| g.o.quake.to_string(),
        "The tick of a test's earthquake (0: none)",
    ),
    def(
        "Advanced/Diagnostics",
        "weights",
        "Ground weights",
        on("--weights"),
        |g| switch(g.o.weights),
        "Show the ground's blend weights",
    ),
    def(
        "Advanced/Diagnostics",
        "decal-debug",
        "Scar view",
        Kind::Choice(|| DecalDebug::VIEWS.iter().map(|v| (v.0, v.0)).collect()),
        |g| {
            (DecalDebug::VIEWS.iter().find(|v| v.1 == g.o.decal_debug))
                .map_or("off", |v| v.0)
                .into()
        },
        "Show how the scars are made",
    ),
    def(
        "Advanced/Relief of scars",
        "rcsm-overlap",
        "Overlaps",
        Kind::Choice(|| vec![("safe", "Safe"), ("dominant", "Strongest"), ("independent", "Each")]),
        |g| overlap_name(g.o.decal_relief.overlap_mode).into(),
        "Relief where scars overlap",
    ),
    def(
        "Advanced/Relief of scars",
        "rcsm-steps",
        "Cone steps",
        whole(0.0, None),
        |g| g.o.decal_relief.max_cone_steps.to_string(),
        "Relief: most cone steps",
    ),
    def(
        "Advanced/Relief of scars",
        "rcsm-refine",
        "Refining steps",
        whole(0.0, None),
        |g| g.o.decal_relief.max_refine_steps.to_string(),
        "Relief: most refining steps",
    ),
    def(
        "Advanced/Relief of scars",
        "rcsm-min-pixels",
        "Begins",
        from(0.0).unit("px"),
        |g| g.o.decal_relief.min_parallax_pixels.to_string(),
        "Relief: the least it moves a scar, pixels",
    ),
    def(
        "Advanced/Relief of scars",
        "rcsm-full-pixels",
        "Full from",
        from(0.0).unit("px"),
        |g| g.o.decal_relief.full_parallax_pixels.to_string(),
        "Relief: from where it is full, pixels",
    ),
    def(
        "Advanced/Relief of scars",
        "rcsm-min-view-dot",
        "Flattest look",
        within(0.0, 1.0).step(0.01),
        |g| g.o.decal_relief.min_view_normal_dot.to_string(),
        "Relief: the flattest look it is drawn at",
    ),
    def(
        "Advanced/Relief of scars",
        "rcsm-adaptive",
        "Less far away",
        off("--rcsm-force"),
        |g| switch(g.o.decal_relief.adaptive_quality),
        "Relief: less of it far away",
    ),
    def(
        "Advanced/Diagnostics",
        "bolts-show",
        "Laser bolts",
        whole(0.0, None),
        |g| g.o.bolts_show.to_string(),
        "Laser bolts to look at",
    ),
    def(
        "Advanced/Diagnostics",
        "lights",
        "Test lights",
        whole(0.0, None),
        |g| g.o.lights.to_string(),
        "Test lights around the camera",
    ),
];

/// The options no menu sees, and whether each takes a value.
const TOOLS: &[(&str, bool)] = &[
    ("--menu", false),
    // (`--map` and `--battle` in one, each a setting.)
    ("--battle3", false),
    // (The window's title bar does it, too.)
    ("--maximized", false),
    ("--load", true),
    ("--saves", true),
    ("--settings", true),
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
const WORLD: [&str; 11] = [
    "map",
    "units",
    "battle",
    "battle2",
    "observer",
    "teams",
    "param",
    "param2",
    "crater-scale",
    "air",
    "quake",
];

/// With `--ev100` alone the exposure is a fixed one: that this one was said
/// counts, not only its value.
const AUTO_EXPOSURE: &str = "auto-exposure";

/// How often the file gets what changed: a lever that is drawn changes its
/// setting many times a second.
const WRITE_EVERY: Duration = Duration::from_secs(1);

/// Whether two values of a setting are the same one (`0.90` and `0.9` are).
fn same(a: &str, b: &str) -> bool {
    let number = |v: &str| v.trim().parse::<f64>().ok();
    a == b || number(a).is_some_and(|a| number(b) == Some(a))
}

/// The settings that are a mixer's volume, and its bus.
const VOLUMES: [(&str, u32); 4] = [
    ("volume", MASTER),
    ("volume-world", BUS_WORLD),
    ("volume-ui", BUS_UI),
    ("volume-music", BUS_MUSIC),
];

/// Refuse what is no number from `min` to `max`.
fn in_range(name: &str, value: &str, min: Option<f64>, max: Option<f64>) -> Result<()> {
    let n: f64 = value
        .trim()
        .parse()
        .ok()
        .filter(|n: &f64| n.is_finite())
        .with_context(|| format!("{name} is a number, not {value:?}"))?;
    // (A range is of f32s mostly: its ends as those.)
    let low = min.is_some_and(|min| n < min && (n as f32) < min as f32);
    let high = max.is_some_and(|max| n > max && (n as f32) > max as f32);
    ensure!(
        !low && !high,
        "{name} is {}{}, not {value}",
        min.map_or_else(String::new, |min| format!("from {min}")),
        max.map_or_else(|| " up".to_string(), |max| format!(" to {max}"))
    );
    Ok(())
}

/// The option that gives the settings the game's client module declares:
/// `--set KEY=VALUE`.
const SET: &str = "--set";

/// The settings `module`, a client module's WASM, declares
/// (`ae_render_sdk::settings!`).
pub fn declared(module: &[u8]) -> Result<Vec<Declared>> {
    let section = custom_sections(module, abi::SECTION)?;
    let all = abi::parse(&section)
        .map_err(anyhow::Error::msg)
        .context("the client module's settings")?;
    for (i, d) in all.iter().enumerate() {
        let taken = find(&d.key).is_some() || all[..i].iter().any(|other| other.key == d.key);
        ensure!(!taken, "the client module's setting {} is declared twice", d.key);
    }
    Ok(all)
}

/// Refuse a value for a setting that the game says is none of its values.
fn check_declared(d: &Declared, value: &str) -> Result<()> {
    match &d.kind {
        abi::Kind::Switch => ensure!(
            abi::switch(value).is_some(),
            "{} is 1 or 0 (true or false), not {value:?}",
            d.key
        ),
        abi::Kind::Number { whole, min, max, .. } => {
            in_range(&d.key, value, Some(*min), Some(*max))?;
            ensure!(!whole || d.takes(value), "{} is a whole number, not {value}", d.key);
        }
        abi::Kind::Choice(of) => {
            let values: Vec<&str> = of.iter().map(|(v, _)| v.as_str()).collect();
            ensure!(d.takes(value), "{} is {}, not {value:?}", d.key, values.join(", "));
        }
    }
    Ok(())
}

/// Refuse the render settings `set` (`KEY=VALUE` lines) when one gives a
/// setting `module` declares a value it does not have. A key that is not
/// declared is a developer's, and passes.
pub fn check_set(module: &[u8], set: &str) -> Result<()> {
    let all = declared(module)?;
    for (key, value) in set.lines().filter_map(|line| line.split_once('=')) {
        if let Some(d) = all.iter().find(|d| d.key == key.trim()) {
            check_declared(d, value.trim())?;
        }
    }
    Ok(())
}

/// Whether an option of a command line gives the setting `key` of the game's.
fn gives((flag, value): &(String, Option<String>), key: &str) -> bool {
    let given = value.as_ref().and_then(|v| v.split_once('='));
    flag == SET && given.is_some_and(|(k, _)| k.trim() == key)
}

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
            Kind::Number(range) => {
                in_range(def.name, value, range.min, range.max)?;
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
    /// What it says of a setting the game declares: the first `--set` counts,
    /// as in the module.
    fn declared_value(&self, d: &Declared) -> Option<String> {
        let (_, given) = self
            .0
            .iter()
            .find(|arg| gives(arg, &d.key))?
            .1
            .as_ref()?
            .split_once('=')?;
        let given = given.trim();
        Some(match (&d.kind, abi::switch(given)) {
            (abi::Kind::Switch, Some(on)) => on.to_string(),
            _ => given.to_string(),
        })
    }

    /// Say `value` of a setting the game declares (empty: nothing), and leave
    /// the other `--set`s.
    fn set_declared(&mut self, d: &Declared, value: &str) -> Result<()> {
        let value = value.trim();
        if !value.is_empty() {
            check_declared(d, value)?;
        }
        self.0.retain(|arg| !gives(arg, &d.key));
        if !value.is_empty() {
            let value = match (&d.kind, abi::switch(value)) {
                (abi::Kind::Switch, Some(on)) => u8::from(on).to_string(),
                _ => value.to_string(),
            };
            self.0.push((SET.into(), Some(format!("{}={value}", d.key))));
        }
        Ok(())
    }

    /// Without the settings the game declares.
    fn undeclared(&self, all: &[Declared]) -> Self {
        let own = |arg: &&(String, Option<String>)| !all.iter().any(|d| gives(arg, &d.key));
        Self(self.0.iter().filter(own).cloned().collect())
    }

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
    /// What the game's client module declares, once it is read.
    game: Vec<Declared>,
    /// Counts what `game` and `idle` were, and the changes past a menu.
    generation: u64,
    /// The settings that change nothing as things are, and why.
    idle: BTreeMap<&'static str, String>,
    /// The match's sound, whose volumes the game's HUD changes too.
    sound: Option<Arc<Output>>,
    /// The file the player's values are kept in ([`crate::kept`]).
    file: Option<PathBuf>,
    /// What it has, by now.
    kept: BTreeMap<String, String>,
    /// What it is still to get (`None`: the setting has no value of its own).
    changes: BTreeMap<String, Option<String>>,
    /// When it was last seen to.
    written: Instant,
}

impl Inner {
    /// Take the volumes that are heard into the command line.
    fn hear(&mut self) {
        let Some(sound) = self.sound.clone() else { return };
        for (name, bus) in VOLUMES {
            let def = find(name).expect("a volume's setting");
            let (heard, said) = (sound.volume(bus), self.line.value(def).unwrap_or_else(|| def.default()));
            if said.parse() != Ok(heard) && self.line.set(def, &heard.to_string()).is_ok() {
                self.keep_own(def);
            }
        }
    }

    /// The player gave one of the client's settings the value it has now.
    fn keep_own(&mut self, def: &Def) {
        if def.kept() {
            let value = self.line.value(def);
            self.keep(def.name, value, &def.default());
        }
    }

    /// The player gave one of the game's settings the value it has now.
    fn keep_declared(&mut self, d: &Declared) {
        let value = self.line.declared_value(d);
        self.keep(&d.key, value, &d.default);
    }

    /// The file is to have `value` of the setting `name`. A default is not
    /// written: a build with another one brings it.
    fn keep(&mut self, name: &str, value: Option<String>, default: &str) {
        if self.file.is_none() {
            return;
        }
        let value = value.filter(|v| !same(v, default) || name == AUTO_EXPOSURE);
        match &value {
            Some(value) => drop(self.kept.insert(name.into(), value.clone())),
            None => drop(self.kept.remove(name)),
        }
        self.changes.insert(name.into(), value);
    }

    /// Say why the kept value of a setting is not taken.
    fn not_taken(&self, name: &str, why: &dyn std::fmt::Display) {
        self.warn(&format!("{name} has its default: {why}"));
    }

    fn warn(&self, what: &str) {
        let file = self.file.as_deref().unwrap_or(std::path::Path::new(""));
        eprintln!("[settings] {}: {what}", file.display());
    }

    /// Take the kept values of the client's own settings where the command
    /// line says none.
    fn take_own(&mut self) {
        let said = self.line.clone();
        let says = |name: &str| find(name).is_some_and(|def| said.value(def).is_some());
        for (name, value) in self.kept.clone() {
            // (The game's are taken once it has declared them.)
            let Some(def) = find(&name) else { continue };
            if !def.kept() {
                self.not_taken(&name, &"it is not kept from one run to the next");
                continue;
            }
            if says(&name) || (name == AUTO_EXPOSURE && says("ev100")) {
                continue;
            }
            // A mode of its own is an error where the screen does not have it,
            // and this may be another screen.
            let value = match (&name[..], &value[..]) {
                ("hdr", "hdr10" | "scrgb") => "auto",
                (_, value) => value,
            };
            if let Err(error) = self.line.set(def, value) {
                self.not_taken(&name, &format!("{error:#}"));
            }
        }
    }

    /// The same for those the game declares: `game` has just become another.
    fn take_declared(&mut self) {
        let mut unknown: Vec<String> = Vec::new();
        for (name, value) in self.kept.clone() {
            let Some(d) = self.game.iter().find(|d| d.key == name).cloned() else {
                if find(&name).is_none() {
                    unknown.push(name);
                }
                continue;
            };
            let said = self.line.declared_value(&d);
            if let Err(error) = check_declared(&d, value.trim()) {
                self.not_taken(&name, &format!("{error:#}"));
                // (Taken when the module declared other values.)
                if said.is_some_and(|said| same(&said, &value)) {
                    let _ = self.line.set_declared(&d, "");
                }
            } else if said.is_none() {
                let _ = self.line.set_declared(&d, &value);
            }
        }
        if !unknown.is_empty() {
            self.warn(&format!("not settings of this build: {}", unknown.join(", ")));
        }
    }
}

/// `Tab/Section/Subsection`, what is left out empty.
fn place(place: &str) -> [String; 3] {
    let mut parts = place.splitn(3, '/').map(String::from);
    std::array::from_fn(|_| parts.next().unwrap_or_default())
}

fn choice(value: &str, label: &str) -> Choice {
    Choice {
        value: value.into(),
        label: label.into(),
    }
}

/// Those of one tab, section and subsection together, each where its first
/// one stands; what has no section, or no subsection, comes first.
fn together(settings: Vec<Setting>) -> Vec<Setting> {
    let mut order: Vec<[String; 3]> = Vec::new();
    for s in &settings {
        for place in [
            [s.tab.clone(), String::new(), String::new()],
            [s.tab.clone(), s.section.clone(), String::new()],
            [s.tab.clone(), s.section.clone(), s.subsection.clone()],
        ] {
            if !order.contains(&place) {
                order.push(place);
            }
        }
    }
    let at = |tab: &str, section: &str, subsection: &str| order.iter().position(|p| *p == [tab, section, subsection]);
    let mut settings = settings;
    settings.sort_by_key(|s| {
        [
            at(&s.tab, "", ""),
            at(&s.tab, &s.section, ""),
            at(&s.tab, &s.section, &s.subsection),
        ]
    });
    settings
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
            game: Vec::new(),
            generation: 0,
            idle: BTreeMap::new(),
            sound: None,
            file: None,
            kept: BTreeMap::new(),
            changes: BTreeMap::new(),
            written: Instant::now(),
        })))
    }

    /// Take the values `file` has where the command line says none, and keep
    /// there what the player changes from now on.
    pub fn keep_in(&self, file: PathBuf) {
        let mut inner = self.lock();
        inner.kept = kept::read(&file);
        if !inner.kept.is_empty() {
            let all: Vec<String> = inner
                .kept
                .iter()
                .map(|(name, value)| format!("{name} {value}"))
                .collect();
            println!("[settings] {}: {}", file.display(), all.join(", "));
        }
        inner.file = Some(file);
        inner.take_own();
    }

    /// After a run that failed: that kept values were in it.
    pub fn say_kept(&self) {
        let inner = self.lock();
        if let Some(file) = inner.file.as_deref().filter(|_| !inner.kept.is_empty()) {
            eprintln!(
                "(with the settings kept in {}; --settings none begins without them)",
                file.display()
            );
        }
    }

    /// Write what changed into the file, at most once a second but for the
    /// `last` time. Called by the window's thread: a frame waits for no disk.
    pub fn write(&self, last: bool) {
        let mut inner = self.lock();
        if inner.file.is_none() || !last && inner.written.elapsed() < WRITE_EVERY {
            return;
        }
        inner.written = Instant::now();
        inner.hear();
        let changes = std::mem::take(&mut inner.changes);
        let Some(file) = inner.file.clone().filter(|_| !changes.is_empty()) else {
            return;
        };
        drop(inner);
        if let Err(error) = kept::write(&file, &changes) {
            eprintln!("[settings] {} is not written: {error:#}", file.display());
        }
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.0.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// The game's settings are those `module` declares, from now on.
    pub fn declare(&self, module: &[u8]) -> Result<()> {
        let game = declared(module)?;
        let mut inner = self.lock();
        if inner.game != game {
            inner.game = game;
            inner.take_declared();
            inner.generation += 1;
        }
        Ok(())
    }

    /// Counts how often the list got other settings.
    pub fn generation(&self) -> u64 {
        self.lock().generation
    }

    /// The volumes are `sound`'s from now on (`None`: the match is over, and
    /// they stay as they were heard last).
    pub fn follow(&self, sound: Option<Arc<Output>>) {
        let mut inner = self.lock();
        inner.hear();
        inner.sound = sound;
    }

    /// A setting was changed past them, by a key: so it is now, and an open
    /// menu lists them again.
    pub fn note(&self, name: &str, value: &str) {
        let Some(def) = find(name) else { return };
        let mut inner = self.lock();
        let now = |line: &Line| line.value(def).unwrap_or_else(|| def.default());
        let before = now(&inner.line);
        if inner.line.set(def, value).is_ok() && now(&inner.line) != before {
            inner.keep_own(def);
            inner.generation += 1;
        }
    }

    /// Setting `name` changes nothing as things are, and why (`None`: it does).
    pub fn idle(&self, name: &'static str, why: Option<&str>) {
        let mut inner = self.lock();
        let before = match why {
            Some(why) => inner.idle.insert(name, why.into()),
            None => inner.idle.remove(name),
        };
        if before.as_deref() != why {
            inner.generation += 1;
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

    /// Every setting, as it is: the client's and the game's, those of one tab,
    /// section and subsection together.
    pub fn list(&self) -> Vec<Setting> {
        let mut inner = self.lock();
        inner.hear();
        let given = Given::default();
        let own = inner.line.undeclared(&inner.game);
        let client = TABLE.iter().map(|def| {
            let default = (def.get)(&given);
            let [tab, section, subsection] = place(def.place);
            Setting {
                name: def.name.into(),
                label: def.label.into(),
                tab,
                section,
                subsection,
                help: def.help.into(),
                kind: match def.kind {
                    Kind::Switch { .. } => SettingKind::Switch,
                    Kind::Number(r) => SettingKind::Number {
                        whole: r.whole,
                        min: r.min,
                        max: r.max,
                        step: r.step,
                        unit: r.unit.into(),
                        curve: r.curve,
                    },
                    Kind::Choice(of) => SettingKind::Choice(of().into_iter().map(|(v, l)| choice(v, l)).collect()),
                    Kind::Text => SettingKind::Text,
                    Kind::List => SettingKind::List,
                },
                value: own.value(def).unwrap_or_else(|| default.clone()),
                default,
                applies: def.applies,
                idle: inner.idle.get(def.name).cloned(),
            }
        });
        let game = inner.game.iter().map(|d| {
            let [tab, section, subsection] = place(&d.place);
            Setting {
                name: d.key.clone(),
                label: d.label.clone(),
                tab,
                section,
                subsection,
                help: d.help.clone(),
                kind: match &d.kind {
                    abi::Kind::Switch => SettingKind::Switch,
                    abi::Kind::Number {
                        whole,
                        min,
                        max,
                        step,
                        unit,
                    } => SettingKind::Number {
                        whole: *whole,
                        min: Some(*min),
                        max: Some(*max),
                        step: Some(*step).filter(|s| *s > 0.0),
                        unit: unit.clone(),
                        curve: Curve::Even,
                    },
                    abi::Kind::Choice(of) => SettingKind::Choice(of.iter().map(|(v, l)| choice(v, l)).collect()),
                },
                value: inner.line.declared_value(d).unwrap_or_else(|| d.default.clone()),
                default: d.default.clone(),
                // (The module reads them as it declares its scene.)
                applies: match d.at_once {
                    true => Applies::Now,
                    false => Applies::NextMatch,
                },
                idle: None,
            }
        });
        // (The advanced tab stays the last.)
        let (advanced, client): (Vec<Setting>, Vec<Setting>) = client.partition(|s| s.tab == ADVANCED);
        together(client.into_iter().chain(game).chain(advanced).collect())
    }

    /// The value of a setting of the game's that its HUD takes at once
    /// (`None`: `name` is none).
    pub fn at_once(&self, name: &str) -> Option<String> {
        let inner = self.lock();
        let d = inner.game.iter().find(|d| d.at_once && d.key == name)?;
        Some(inner.line.declared_value(d).unwrap_or_else(|| d.default.clone()))
    }

    /// Give setting `name` another value (empty: its default). Returns the
    /// value it has now, and whether that takes effect at once (a volume
    /// already did).
    pub fn set(&self, name: &str, value: &str) -> Result<(String, bool)> {
        let mut inner = self.lock();
        inner.hear();
        let inner = &mut *inner;
        if let Some(d) = inner.game.iter().find(|d| d.key == name).cloned() {
            inner.line.set_declared(&d, value)?;
            inner.keep_declared(&d);
            let value = inner.line.declared_value(&d).unwrap_or(d.default);
            return Ok((value, d.at_once));
        }
        let def = find(name).with_context(|| format!("there is no setting {name:?}"))?;
        if def.is(SET).is_some() {
            // The settings with a place of their own stay as they are, unless
            // one is said here: then it is given as from its place.
            let mut line = inner.line.clone();
            let mut own = Vec::new();
            let mut placed = Vec::new();
            for said in value.lines() {
                let given = said.split_once('=').map(|(key, value)| (key.trim(), value));
                match given.and_then(|(key, value)| Some((inner.game.iter().find(|d| d.key == key)?, value))) {
                    Some((d, value)) => {
                        line.set_declared(d, value)?;
                        placed.push(d.clone());
                    }
                    None => own.push(said),
                }
            }
            let (set, _): (Vec<_>, Vec<_>) =
                (line.0.iter().cloned()).partition(|arg| inner.game.iter().any(|d| gives(arg, &d.key)));
            let mut line = line.undeclared(&inner.game);
            line.set(def, &own.join("\n"))?;
            line.0.splice(0..0, set);
            inner.line = line;
            for d in &placed {
                inner.keep_declared(d);
            }
            let value = inner.line.undeclared(&inner.game).value(def);
            return Ok((value.unwrap_or_default(), false));
        }
        inner.line.set(def, value)?;
        inner.keep_own(def);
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
                Kind::Number(range) => {
                    let low = range.min.unwrap_or(1.0);
                    let high = range.max.unwrap_or(low + 3.0);
                    values.extend([low.to_string(), high.to_string()]);
                }
                Kind::Choice(of) => {
                    let of: Vec<&str> = of().into_iter().map(|(value, _)| value).collect();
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

    /// A setting a key changed is another list for an open menu; one that is
    /// so already is not.
    #[test]
    fn a_key_s_change_is_heard_once() {
        let s = settings("");
        let heard = s.generation();
        s.note("fullscreen", "false");
        assert_eq!(s.generation(), heard);
        s.note("fullscreen", "true");
        s.note("fullscreen", "true");
        assert_eq!((s.generation(), value(&s, "fullscreen")), (heard + 1, "true".into()));
        assert!(s.given().unwrap().o.fullscreen);
    }

    /// A setting without effect says why, for as long as it has none, and an
    /// open menu hears of each change once.
    #[test]
    fn a_setting_without_effect_says_why() {
        let s = settings("");
        let why = |s: &Settings| {
            s.list()
                .into_iter()
                .find(|s| s.name == "native-resolution")
                .unwrap()
                .idle
        };
        let heard = s.generation();
        assert_eq!(why(&s), None);
        s.idle("native-resolution", Some("no use"));
        s.idle("native-resolution", Some("no use"));
        assert_eq!((s.generation(), why(&s)), (heard + 1, Some("no use".into())));
        s.idle("native-resolution", None);
        s.idle("native-resolution", None);
        assert_eq!((s.generation(), why(&s)), (heard + 2, None));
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

    /// Whoever adds a setting names it for the player and says where it
    /// stands.
    #[test]
    fn every_setting_has_a_name_and_a_place() {
        let mut seen = std::collections::BTreeSet::new();
        for s in settings("").list() {
            assert!(
                [&s.label, &s.tab, &s.section, &s.help].iter().all(|t| !t.is_empty()),
                "{s:?}"
            );
            assert!(
                seen.insert((s.tab, s.section, s.subsection, s.label)),
                "{} twice",
                s.name
            );
            if let SettingKind::Choice(of) = &s.kind {
                assert!(of.iter().all(|c| !c.label.is_empty()), "{}", s.name);
            }
        }
    }

    /// A module's bytes with nothing but the settings `text`.
    fn module(text: &str) -> Vec<u8> {
        let name = abi::SECTION;
        let mut wasm = b"\0asm\x01\0\0\0\0".to_vec();
        let size = 1 + name.len() + text.len();
        wasm.extend([(size & 0x7f) as u8 | 0x80, (size >> 7) as u8, name.len() as u8]);
        wasm.extend(name.bytes().chain(text.bytes()));
        wasm
    }

    /// The game's settings stand with the client's, each a `--set` of its own;
    /// changing one leaves the others, and a value it does not have is refused.
    #[test]
    fn the_game_s_settings_are_listed_and_set_as_the_client_s() {
        let s = settings("--set icons=0 --set own=5 --units 40");
        let list = |s: &Settings, name: &str| s.list().into_iter().find(|s| s.name == name);
        assert!(list(&s, "icons").is_none());
        assert_eq!(value(&s, "set"), "icons=0\nown=5");
        let wasm = module(concat!(
            "icons\tIcons\tInterface/Icons\tHelp\tswitch\ttrue\n",
            "foam\tFoam\tGraphics/Water\tHelp\tnumber\t0.90\t0.0\t2.0\t0.05\tm\n",
            "edge\tEdge\tGraphics/Ground\tHelp\tchoice\ta\ta\tMirror\tb\tSea\n",
            "size\tSize\tInterface\tHelp\tchoice at_once\t1\t1\t100%\t2\t200%\n",
        ));
        s.declare(&wasm).unwrap();
        s.declare(&wasm).unwrap();
        assert_eq!(s.generation(), 1);
        let icons = list(&s, "icons").unwrap();
        assert_eq!((&icons.value[..], &icons.default[..]), ("false", "true"));
        assert_eq!(value(&s, "set"), "own=5", "it has a place of its own");
        assert_eq!(value(&s, "foam"), "0.9");
        // Those of a section are together, the client's first.
        let water: Vec<usize> = (s.list().iter().enumerate())
            .filter(|(_, s)| s.section == "Water")
            .map(|(i, _)| i)
            .collect();
        assert_eq!(water.len(), 4);
        assert_eq!(water[3] - water[0], 3);
        assert_eq!(s.list()[water[3]].name, "foam");

        assert_eq!(s.set("size", "2").unwrap(), ("2".into(), true));
        assert_eq!((s.at_once("size"), s.at_once("edge")), (Some("2".into()), None));
        assert_eq!(list(&s, "size").unwrap().applies, Applies::Now);
        assert_eq!(s.set("size", "").unwrap(), ("1".into(), true));
        assert_eq!(s.set("edge", "b").unwrap(), ("b".into(), false));
        assert_eq!(s.set("icons", "true").unwrap().0, "true");
        assert_eq!(s.set("set", "more=1\nother=2").unwrap().0, "more=1\nother=2");
        assert_eq!(s.given().unwrap().o.set, "edge=b\nicons=1\nmore=1\nother=2\n");
        assert_eq!(s.set("set", "icons=0\nmore=1\nother=2").unwrap().0, "more=1\nother=2");
        assert_eq!(value(&s, "icons"), "false", "said among a developer's");
        assert_eq!(s.set("icons", "1").unwrap().0, "true");
        for (name, value, says) in [
            ("set", "more=2\nfoam=3", "from 0 to 2"),
            ("foam", "3", "from 0 to 2"),
            ("edge", "c", "a, b"),
            ("icons", "2", "1 or 0"),
        ] {
            let error = format!("{:#}", s.set(name, value).unwrap_err());
            assert!(error.contains(says), "{error}");
        }
        assert_eq!(s.set("edge", "").unwrap().0, "a", "its default");
        assert_eq!(s.given().unwrap().o.set, "more=1\nother=2\nicons=1\n");
        assert!(check_set(&wasm, "foam=3\n").is_err());
        check_set(&wasm, "foam=2\nother=x\n").unwrap();

        let taken = module("units\tU\tT\tHelp\tswitch\ttrue\n");
        assert!(s.declare(&taken).is_err(), "the client's own name");
        assert!(s.declare(&module("nothing\n")).is_err());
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

    /// A settings file of a test's own, with `text` in it.
    struct Kept(PathBuf);

    impl Kept {
        fn new(name: &str, text: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("ae-settings-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            if !text.is_empty() {
                std::fs::create_dir_all(&dir).unwrap();
                std::fs::write(dir.join("settings.json"), text).unwrap();
            }
            Self(dir)
        }

        fn file(&self) -> PathBuf {
            self.0.join("settings.json")
        }

        /// A run that begins with it.
        fn run(&self, args: &str) -> Settings {
            let s = settings(args);
            s.keep_in(self.file());
            s
        }

        fn has(&self) -> String {
            let all = kept::read(&self.file());
            let all: Vec<String> = all.iter().map(|(name, value)| format!("{name}={value}")).collect();
            all.join(" ")
        }
    }

    impl Drop for Kept {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    const GAME: &str = concat!(
        "icons\tIcons\tInterface/Icons\tHelp\tswitch\ttrue\n",
        "size\tSize\tInterface\tHelp\tchoice at_once\t1\t1\t100%\t2\t200%\n",
        "foam\tFoam\tGraphics/Water\tHelp\tnumber\t0.90\t0.0\t2.0\t0.05\tm\n",
    );

    /// What the player changes is there in the next run, the client's and the
    /// game's; a default is not written, nor what is of one match, nor what
    /// the command line said.
    #[test]
    fn the_player_s_values_stay_for_the_next_run() {
        let kept = Kept::new("stay", "");
        let s = kept.run("--bloom 0.7 --set foam=0.5");
        s.declare(&module(GAME)).unwrap();
        s.write(true);
        assert!(!kept.file().exists(), "nothing changed");
        for (name, value) in [
            ("clouds", "0.25"),
            ("shadows", "false"),
            ("units", "40"),
            ("lights", "3"),
            ("size", "2"),
            ("icons", "0"),
            ("sharpen", "0.5"),
        ] {
            s.set(name, value).unwrap();
        }
        s.note("fullscreen", "true");
        s.note("sim-speed", "2");
        s.set("sharpen", "").unwrap();
        s.write(true);
        assert_eq!(
            kept.has(),
            "clouds=0.25 fullscreen=true icons=false shadows=false size=2"
        );

        // The command line goes before it, for its run alone.
        let s = kept.run("--clouds 0.75 --set size=1");
        assert_eq!(
            (value(&s, "clouds"), value(&s, "shadows")),
            ("0.75".into(), "false".into())
        );
        assert_eq!((value(&s, "units"), value(&s, "bloom")), {
            let new = settings("");
            (value(&new, "units"), value(&new, "bloom"))
        });
        s.declare(&module(GAME)).unwrap();
        assert_eq!(s.given().unwrap().o.set, "size=1\nicons=0\n");
        assert_eq!(s.at_once("size"), Some("1".into()));
        s.set("icons", "true").unwrap();
        s.set("shadows", "true").unwrap();
        s.write(true);
        assert_eq!(kept.has(), "clouds=0.25 fullscreen=true size=2", "defaults again");
    }

    /// A build whose settings are others, or have other values, takes what it
    /// still can: the rest has its default, stays in the file for the build
    /// that wrote it, and stops nothing.
    #[test]
    fn a_kept_value_that_is_none_any_more_is_the_default() {
        let kept = Kept::new(
            "changed",
            r#"{
            "bloom": 0.5, "shadows": false, "clouds": "7", "water-quality": "best", "msaa": "3",
            "volume": null, "units": "9", "hdr": "hdr10", "gone": "1",
            "foam": "3", "size": "4", "icons": "perhaps"
        }"#,
        );
        let s = kept.run("");
        s.declare(&module(GAME)).unwrap();
        let new = settings("");
        new.declare(&module(GAME)).unwrap();
        for name in [
            "clouds",
            "water-quality",
            "msaa",
            "volume",
            "units",
            "foam",
            "size",
            "icons",
        ] {
            assert_eq!(value(&s, name), value(&new, name), "{name}");
        }
        assert_eq!(
            (value(&s, "bloom"), value(&s, "shadows")),
            ("0.5".into(), "false".into())
        );
        assert_eq!(value(&s, "hdr"), "auto", "an error where the screen has none");
        check_set(&module(GAME), &s.given().unwrap().o.set).unwrap();
        s.set("foam", "1.5").unwrap();
        s.write(true);
        assert!(kept.has().contains("foam=1.5 gone=1"), "{}", kept.has());

        // The module changes while the client runs, and so does the range.
        s.declare(&module(
            "foam\tFoam\tGraphics/Water\tHelp\tnumber\t0.90\t0.0\t1.0\t0.05\tm\n",
        ))
        .unwrap();
        assert_eq!(value(&s, "foam"), "0.9");
        assert_eq!(s.given().unwrap().o.set, "");
    }

    /// A change before the game has declared its settings loses none of them,
    /// nor what another client wrote meanwhile; a file that is no JSON is put
    /// aside.
    #[test]
    fn a_change_leaves_the_rest_of_the_file() {
        let kept = Kept::new("rest", r#"{"foam": "0.5", "bloom": "0.5"}"#);
        let (a, b) = (kept.run(""), kept.run(""));
        a.set("clouds", "0.25").unwrap();
        a.write(true);
        b.set("bloom", "").unwrap();
        b.write(true);
        assert_eq!(kept.has(), "clouds=0.25 foam=0.5");

        std::fs::write(kept.file(), "{\"bloom\": ").unwrap();
        let s = kept.run("");
        s.set("clouds", "0.5").unwrap();
        s.write(true);
        assert_eq!(kept.has(), "clouds=0.5");
        assert!(kept.file().with_extension("json.unread").exists());
    }

    /// The HUD's levers are the player's, too; what is heard at the start is not.
    #[test]
    fn a_volume_changed_in_the_hud_is_kept() {
        let kept = Kept::new("volume", r#"{"volume": "0.5"}"#);
        let s = kept.run("--volume-ui 0.25");
        let v = s.given().unwrap().o.volumes;
        let (audio, _mixer) = ae_audio::Audio::new(Arc::new(|_: &str| None));
        for (bus, volume) in [
            (MASTER, v.master),
            (BUS_WORLD, v.world),
            (BUS_UI, v.ui),
            (BUS_MUSIC, v.music),
        ] {
            audio.set_volume(bus, volume);
        }
        let sound = Arc::new(Output::new(audio));
        s.follow(Some(sound.clone()));
        s.write(true);
        assert_eq!(kept.has(), "volume=0.5");
        sound.set_volume(BUS_MUSIC, 0.3);
        s.write(true);
        assert_eq!(kept.has(), "volume=0.5 volume-music=0.3");
    }

    /// With a fixed exposure kept, automatic exposure is said though it is the
    /// default; an exposure on the command line is a fixed one all the same.
    #[test]
    fn automatic_exposure_is_kept_with_an_exposure() {
        let auto = |s: &Settings| {
            let given = s.given().unwrap();
            (given.ev100_given, given.auto_given)
        };
        let kept = Kept::new("exposure", "");
        let s = kept.run("");
        s.set("ev100", "12").unwrap();
        s.write(true);
        assert_eq!(auto(&kept.run("")), (true, None));
        s.set("auto-exposure", "true").unwrap();
        s.write(true);
        assert_eq!(auto(&kept.run("")), (true, Some(true)));
        assert_eq!(auto(&kept.run("--ev100 10")), (true, None));
    }

    /// Whoever adds a setting sees here whether it stays for the next run.
    #[test]
    fn what_is_of_one_match_is_not_kept() {
        let other = |d: &&Def| !d.kept() && !d.place.starts_with(ADVANCED) && !WORLD.contains(&d.name);
        let not: Vec<&str> = TABLE.iter().filter(other).map(|d| d.name).collect();
        assert_eq!(
            not,
            [
                "sim-speed",
                "camera",
                "game",
                "package",
                "packages",
                "content",
                "connect",
                "invite",
                "trust-images",
                "tileset"
            ]
        );
        assert!(
            !TABLE
                .iter()
                .any(|d| d.kept() && (d.place.starts_with(ADVANCED) || WORLD.contains(&d.name)))
        );
    }

    /// A run nobody sits at has no file but the one it names.
    #[test]
    fn a_run_nobody_sits_at_keeps_nothing() {
        let file = |args: &str, tool| kept::file(&settings(args).given().unwrap().o, tool);
        assert_eq!(file("--seconds 5", false).unwrap(), None);
        assert_eq!(file("--exercise", false).unwrap(), None);
        assert_eq!(file("", true).unwrap(), None);
        assert_eq!(file("--settings none", false).unwrap(), None);
        assert_eq!(
            file("--settings a.json --seconds 5", false).unwrap(),
            Some("a.json".into())
        );
        assert!(file("--settings a.json", true).is_err());
        if let Some(own) = file("", false).unwrap() {
            assert!(
                own.ends_with("assemble-engine/skirmish/settings.json"),
                "{}",
                own.display()
            );
        }
    }
}
