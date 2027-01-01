//! Skirmish's own settings: each declared here once, listed in the menu's
//! settings beside the client's (`ae_render_sdk::settings`), read with
//! `env.get(&options::NAME)`, and given on the command line with
//! `--set KEY=VALUE`. They are read when a match begins, and those that are
//! `at_once` when they change too (`Scene::configure`). The others decide
//! what the scene is declared with: its passes, pipelines, rows or buffers.
//!
//! What the client itself writes among the render settings (`msaa`,
//! `clouds.cover`, `decals.*`, `tone.sun`, ...) is a setting of the client's,
//! and what the engine writes there is the map's (`water.foam`, ...).
//! What captures and tests give (`icons.demo`, `shots.show`, `lights.stats`,
//! ...) is none, and is read by its key where it is used.

ae_render_sdk::settings! {
    "Interface/Size" {
        /// How large the panels and menus are, of what suits the window and the desktop
        pub UI_SCALE = choice("ui.scale", "Panels and menus", "1", "0.75" = "75%", "0.9" = "90%", "1" = "100%",
            "1.1" = "110%", "1.25" = "125%", "1.5" = "150%", "2" = "200%") at_once;
    }
    "Interface/Unit icons" {
        /// An icon in place of a unit too small to see
        pub ICONS = switch("icons", "Icons", true) at_once;
        /// How wide an icon is, on a screen 1080 high
        pub ICON_SIZE = number("icons.size", "Size", 16.0 in 4.0..=64.0 step 1.0, "px") at_once;
        /// One icon for units that stand together
        pub ICON_GROUPS = switch("icons.group", "Grouped", true) at_once;
        /// How many are in a group, under its icon
        pub ICON_COUNTS = switch("icons.counts", "Counts", false) at_once;
        /// Selected units' icons are filled white, not rimmed
        pub ICON_WHITE = switch("icons.white", "White when selected", false) at_once;
    }
    "Interface/Unit icons/Grouping" {
        /// How near units are grouped, in widths of an icon
        pub ICON_SPACING = number("icons.spacing", "Distance", 1.0 in 1.0..=8.0 step 0.25, "") at_once;
        /// With more icons than this around it an icon stays where its units are (0: never)
        pub ICON_CROWD = whole("icons.crowd", "Crowd", 8 in 0..=255 step 1, "icons") at_once;
        /// With no more icons than this in all, none counts as crowded
        pub ICON_FEW = whole("icons.few", "Few icons", 1000 in 0..=1000000 step 100, "icons") at_once;
        /// How long the camera is still before the groups change
        pub ICON_DELAY = number("icons.delay", "Delay", 0.12 in 0.0..=5.0 step 0.02, "s") at_once;
        /// Groups change during a zoom, not once it has ended
        pub ICON_STEPS = switch("icons.steps", "Change while zooming", false) at_once;
    }
    "Interface/Unit icons/From unit to icon" {
        /// The icon begins to show where the unit is this wide, in widths of its icon
        pub ICON_FADE_START = number("icons.fade_start", "Begins", 0.5 in 0.05..=8.0 step 0.05, "") at_once;
        /// The unit is gone where it is this wide, in widths of its icon
        pub ICON_FADE_END = number("icons.fade_end", "Ends", 0.3 in 0.05..=4.0 step 0.05, "") at_once;
        /// At once where it ends, not faded
        pub ICON_HARD = switch("icons.hard", "At once", false) at_once;
    }
    "Interface/Fog of war" {
        /// How ground out of sight is drawn
        pub FOG_LOOK = choice("fog.look", "Look", "d", "today" = "Plain", "a" = "Soft edge",
            "b" = "Striped", "c" = "Clouds", "d" = "Living clouds") at_once;
        /// Where the fog goes the light changes this fast (0: at once)
        pub FOG_SPEED = number("fog.speed", "Speed", 5.0 in 0.0..=50.0 step 0.5, "") at_once;
        /// Fill small gaps in what is seen
        pub FOG_FILL = switch("fog.fill", "Fill gaps", false) at_once;
    }
    "Graphics/Ground" {
        /// Pebbles and ripples throw shadows near the camera
        pub GROUND_RELIEF = switch("terrain.relief", "Small shadows", true);
        /// Stones, grass and dead wood
        pub DECOR = switch("decor", "Stones and grass", true);
        /// What is seen past the map's end
        pub EDGES = choice("edges", "Map's end", "3", "0" = "Nothing", "1" = "Mirror", "2" = "Sea",
            "3" = "Slab", "4" = "Dark", "5" = "Clouds") at_once;
        /// Even ground is shaded at every other pixel, which is faster
        pub GROUND_RATE = switch("terrain.rate", "Shade every other pixel", true);
        /// How uneven ground is shaded at every pixel all the same
        pub GROUND_CONTRAST = number("terrain.rate.contrast", "Uneven from", 0.4 in 0.0..=4.0 step 0.05, "");
    }
    "Graphics/Units" {
        /// Shots and rockets are models, not only light
        pub SHOT_MODELS = switch("shots.models", "Shots as models", true) at_once;
        /// Shots throw shadows
        pub SHOT_SHADOWS = switch("shots.shadows", "Shots' shadows", false) at_once;
        /// A killed unit breaks before one's eyes
        pub WRECKS_BREAK = switch("wrecks.break", "Wrecks break", true);
        /// Wrecks bend to the ground they lie on
        pub WRECKS_FIT = switch("wrecks.fit", "Wrecks fit the ground", true);
    }
    "Graphics/Light" {
        /// Brighter or darker, on top of the exposure
        pub COMPENSATION = number("tone.compensation", "Brightness", 0.0 in -2.0..=2.0 step 0.1, "stops") at_once;
        /// How much of the game's own colours the picture has
        pub GRADE = number("tone.grade", "Colour grade", 1.0 in 0.0..=1.0 step 0.05, "") at_once;
        /// Lights are fitted to what they reach, which is faster
        pub LIGHT_FIT = switch("lights.fit", "Fit lights", true) at_once;
    }
    "Graphics/Sky" {
        /// Metal and water mirror the sky
        pub SKY_REFLECTION = switch("sky.reflection", "Reflections of the sky", true) at_once;
        /// How dark the clouds' shadows are
        pub CLOUD_SHADOW = number("clouds.shadow", "Clouds' shadows", 0.35 in 0.0..=1.0 step 0.05, "") at_once;
        /// How high the clouds are
        pub CLOUD_HEIGHT = number("clouds.height", "Clouds' height", 800.0 in 0.0..=5000.0 step 50.0, "m") at_once;
        /// How fast the clouds go
        pub CLOUD_WIND = number("clouds.wind", "Wind", 14.0 in -100.0..=100.0 step 1.0, "m/s") at_once;
    }
    "Graphics/Water" {
        /// Lights on water at every other pixel, which is faster
        pub WATER_LIGHTS_QUAD = switch("water.lights.quad", "Coarse lights", true);
        /// How much of its colours a unit under water keeps, however deep it is
        pub WATER_UNITS = whole("water.units", "Units under water", 40 in 0..=100 step 5, "%") at_once;
    }
}
