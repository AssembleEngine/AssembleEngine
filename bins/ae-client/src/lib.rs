//! Windowed client.
//!
//! ```text
//! ae-client [--camera X,Z,DIST,YAW,PITCH[,FOCUS_Y]] [--seconds S] [--sim-speed X|max] [--exercise] [--gpu-profile] [--mailbox] [--maximized] [--fullscreen] [--native-resolution]
//!           [--frames-in-flight N] [--prepare-early never|tick|always] [--units N] [--workers N] [--ticks N]
//!           [--menu] [--client-module NAME|FILE.wasm] [--menu-module NAME|FILE.wasm] [--capture FILE.ppm]
//! ```
//!
//! The HUD and the scene are the game's client module: Skirmish's (`client/skirmish`), or
//! the one `--client-module` names (`client/<NAME>`, or a `.wasm` file). Its
//! sources (or the file) are watched: an edit rebuilds it and the running
//! client swaps it in at the next frame, or keeps the old one and prints
//! why. Captures (`--capture`) draw through it too.
//!
//! Sound plays on SDL's default playback device (`audio.rs`, `ae_audio`):
//! the client module names its sounds (the content's `audio/`) and sends
//! its commands; Skirmish clicks when a HUD button is pressed and plays the
//! shots' and explosions' sounds where they happen. `--audio
//! headphones|speakers` picks binaural (`hrtf`, the default) or panning,
//! `--listener T` puts the listener between the camera's eye (0) and its
//! focus (1; 0.7 by default; the module's `audio.listener` setting).
//! `--audio-debug` has Skirmish log its sounds' culling every 2 s (the
//! records heard and why each effect's did not start).
//! `--volume V` sets the master volume and `--volume-world`, `--volume-ui`
//! and `--volume-music` each bus's, from 0 to 1 (1 by default).
//! `--no-audio` opens no device; when none opens (no device or sound
//! server) the client warns once and runs silent. Captures and `--bench`
//! never open one. `AE_AUDIO_STATS=S` prints what the mixer's frames cost
//! every S seconds, with the voices, the voice limit, the steals and the
//! underruns.
//!
//! `--probe-display` prints SDL's HDR state for the window and the (format,
//! colour space) pairs the Vulkan surface offers, with the device's HDR
//! extensions, then exits; it renders nothing. The HDR output path is chosen
//! from its report.
//!
//! Plays on Skirmish's Mesas map (`games/skirmish/maps/mesas`), or on the map
//! package `--package` names. The nav heightfield is taken as is: decimetres
//! to world units (1 unit = 1 m). On a map with
//! water, a water surface (waves, sky reflection, sun glints, shore foam)
//! is drawn over the ground under it, which is tinted by its depth and lit
//! by caustics; `--no-water` leaves only the tint. The hills cast the
//! sun's shadows over the ground, the units and the water; `--no-shadows`
//! turns them off. The sun is a disc `--sun-angle DEG` across (5 by
//! default, an art size; 0 is a point sun with hard shadows): the hills'
//! and the units' shadows widen into a penumbra away from their casters.
//! A layer of clouds drifts over the map and shades it: `--clouds X` is the
//! share of the sky it covers (0 to 1, 0.45 by default, 0 for none).
//! The units' shadows read the levels of their virtual shadow map each
//! receiver's pixel calls for, two blended over `--shadow-blend X` of
//! each level's step (0.01 to 1; default 0.125); a coarse page over the
//! finer level's backed pages is built from them. Units that die where the observer sees explode
//! (particles: flash, fire, sparks, smoke, with a light; the game's stream
//! system decides what the observer sees and the client module draws it.
//! X sets one off under the mouse cursor, `--explode N` sets off N around
//! the camera target before a capture, wherever the observer looks; over
//! water a shell throws up a column of spray instead; `--no-particles`
//! turns them off; they draw tile-binned (`--particle-blend sorted`: sorted
//! back to front) at full resolution (`--particles-half`: half), where the
//! packets adapt their sampling to contrast, depth and effect coverage
//! (`--no-particle-checkerboard`: every pixel)) and leave a scar on the ground (a decal,
//! relit by its micro-height, its centre glowing like hot metal for up to
//! two seconds; `--no-decals`). The scars are Recoil's
//! (the content's `decals/scars`; `--scars DIR` for another set, `--scars
//! generated` for the engine's generated scorch mark).
//!
//! A map is drawn with the tileset it names, from the content's `tilesets/`
//! (`--tileset NAME` draws it with another, `none` or a map that names none
//! with a plain colour per material). On a map with start points the window
//! opens on the player's base.
//!
//! The sim runs beside the renderer: the skirmish game
//! (`games/skirmish`, built on first use; `--game NAME` for a test guest)
//! with `--units` (default 10000, 0 for none) units a side on the
//! same map, `--workers` sim workers, ticked at 30 Hz on its own thread.
//! Units and buildings are drawn by look (the content's model of each,
//! `LOOK_MODELS`), interpolated between ticks; the observer's
//! own units, the enemies it sees, and radar blips. The terrain shows at
//! once, the units once the world is built. The renderer has room for the
//! starting units, the factories and [`sim::PRODUCTION_ROOM`] more.
//!
//! `--model [CLASS=]FILE` draws class CLASS (every class without it, but
//! the observer's blips) with a model: an `.aemodel`, or a glTF converted
//! once by `ae-tool` into `target/models` (`models.rs`). The model is also
//! the sim's animation model named by the file's lower-case stem: units
//! whose `Anim` names it are posed by their channels; others stand at the
//! rest pose. A model shows the class colour (Skirmish's: its side's) only on
//! its `ae.class_colour` materials, where their base colour's alpha says.
//!
//! Controls: the arrows or the cursor at the window's edge pan, wheel zooms (a glide: `Zoom`; at the
//! closest distance, looking down, it lowers a raised orbit point to the ground), middle-drag orbits
//! and tilts, Ctrl+Left/Right orbit, Ctrl+Up/Down tilt, Page Up/Page Down raise and lower the
//! orbit point (Home: back to the ground), the eye rises for a hill before a
//! zoom (`Rise`), a pan or an orbit (`Climb`) reaches it, and the orbit point
//! glides to the ground's height (`Pivot`), shift faster; `+`/`-` sim speed (doubles
//! with no upper limit; the sim becomes compute-bound; `--sim-speed X|max` sets
//! where it starts), Pause pauses and
//! resumes the sim and every animation clock (water, decals, particles),
//! `[`/`]` more or less terrain detail, F8 GPU profiling, Esc quits, or is the
//! game's when it has a menu to open with it. The engine's letter keys take
//! Ctrl (plain letters, the left and right buttons are the game's): Ctrl+T wireframe, Ctrl+L
//! colour by LOD depth, Ctrl+G fog, Ctrl+C freeze the LOD, Ctrl+P print the camera (as `--camera`,
//! at the distance the zoom settles at), Ctrl+V v-sync (on by default; `--mailbox` starts it off;
//! `--maximized` opens the window maximized, `--fullscreen` over the whole screen,
//! `--native-resolution` draws with the display's own pixels on a scaled Wayland desktop),
//! F11 or Alt+Enter fullscreen, Ctrl+N toggle render module flag bit 0, Ctrl+M tileset, Ctrl+B blend weights, Ctrl+O water surface, Ctrl+H shadows, Ctrl+Z bloom, Ctrl+X
//! explosion, Ctrl+U HDR/SDR, Ctrl+Y the next observer. Skirmish's client module has I
//! (intelligence) and its commands (`docs/COMMANDS.md`). How its beams and the ends of its
//! lasers are drawn: `--set beams.KEY=VALUE` and `--set bursts.KEY=VALUE`. The fog of war's look:
//! `--set fog.look=today|a|b|c|d`.
//!
//! `--menu` begins with the game's start menu ([`menu`]), not with a match. A
//! game's menu is a module of its own (`client/<game>_menu`, its package's
//! `menu_module`, or `--menu-module`'s), and its settings are this command
//! line ([`settings`]). What the player changes stays for the next run
//! (`--settings`, [`kept`]). `AE_INPUT=3:0.5,0.42;8:escape` presses there at 3 s and
//! Escape at 8 s, for a run nobody sits at.
//!
//! F8 (`--gpu-profile` starts with it on; off by default, and off creates
//! no query pool and records no query) times every pass and every draw and
//! dispatch, with a pipeline-statistics query around each (`ProfileLevel::Draws`).
//! The title then shows the GPU total (the sum of the passes' medians) and
//! the three costliest passes, and Ctrl+P prints, after the camera line, the
//! table of the last 2 s of frames (at most 240; it starts over at a rebake
//! and at each F8): each pass (`pass/<name>`, as the bench names it),
//! costliest first, with its median and max GPU time, its share of the
//! total and its counters, and under it each shader (pipeline) it ran, its
//! draws and dispatches summed per frame, with the time per invocation of
//! its busiest stage. Passes at 0.000 ms fold into one line. The timestamps
//! around each draw may make the GPU finish it before the next begins, so
//! the times may run higher than with F8 off and than the bench's (not
//! measured). With
//! `--capture`, `--gpu-profile` prints the same table for the captured
//! frames.
//!
//! `--msaa 1|2|4|8` sets the scene's samples a pixel (default 4, and 1 in a
//! benchmark; 1 is none): the depth prepass and the shading of the terrain and the units
//! are multisampled; the water, the particles and the overlays are not.
//!
//! `--render-scale S` renders the scene at the window's size times S (0.5 to
//! 2 per axis): below 1 the engine's tail upscales it with NVIDIA Image
//! Scaling, above 1 it supersamples and averages it down
//! (`ae_render::scaling`). `--sharpen X` (0 to 1; 0 skips it) runs contrast
//! adaptive sharpening (after AMD's CAS) at the window's size, after any
//! upscale or downscale. Both run before the UI and the encode; the UI stays
//! at the window's size.
//!
//! `--hdr off|auto|hdr10|scrgb` picks the swapchain's encoding (M13 stage 5;
//! auto by default: HDR10 whenever the surface offers the pair, else scRGB,
//! else SDR; SDL's window HDR state only supplies the levels). An explicit `hdr10` or
//! `scrgb` the surface does not offer is an error naming what it does; it
//! never falls back silently. `--paper-white` and `--peak` (nits) override
//! the levels, both in the signal's nits; the defaults are the reference the
//! Wayland WSI's image description carries (203 nits for PQ, and
//! `set_luminances(0, 80, 203)` for scRGB) and that reference times SDL's
//! headroom (203 × 1.778 = 361 here). The compositor maps the signal's
//! reference onto its own (248 here), so 361 shows at the panel's 441. The swapchain is
//! recreated on `SDL_EVENT_WINDOW_HDR_STATE_CHANGED` and display changes,
//! and `vkSetHdrMetadataEXT` is called after every recreate. `AE_HDR_TOGGLE_SECONDS=N`
//! flips HDR and SDR every N seconds through the `U` key's path (a test
//! hook: a Wayland session has no synthetic keyboard). A render module
//! has no HDR support until M13 stage 6: with `--client-module` the client
//! falls back to SDR and says so once.
//!
//! `--capture` renders 1280x720 offscreen (`--capture-size WxH` sets another
//! size; no window; 60 frames so the subdivision settles) and writes a binary PPM; with units it first runs
//! `--ticks` sim ticks (default 300) and shows that tick. It always uses the
//! SDR readback: a capture shows neither the HDR encoding nor the display's
//! levels. `--capture-seconds S` then keeps the sim running for S seconds
//! of game time, two frames per tick on a clock pinned to the ticks, so the
//! capture shows live wakes, impact rings and particles (without units,
//! only the clock runs). With `--capture-zoom FAR,DIR` the camera goes out to
//! FAR metres and back over those seconds, and every frame is written to DIR;
//! `FAR,DIR,DEGREES` turns it by that much around its target meanwhile.
//!
//! `--bench` measures fixed scenes offscreen and writes `ae_bench` reports
//! (see `bench.rs`; `--bench list` names them).
//!
//! The skirmish game (its content from `--content`, default
//! `games/skirmish/content`; each side starts with `--units` units,
//! factories building more from a minute in; `--param` overrides the game
//! parameter, `--param2` sets the second one and `--crater-scale X` its
//! crater bits: killed units' craters X times as deep, in steps of 0.01,
//! `--air JETS,GUNSHIPS,SCOUTS` its aircraft: what each side starts with)
//! is played as allyteam 0 against allyteam 1's bot
//! (`ae_bot::SkirmishBot`; with `--observer all` the two bots play each
//! other; `--battle` has both bots play a closer start, on the Mesas the
//! bases on one bank of the river ([`BATTLE_BASES`]), on the Straits at both ends
//! of a bar ([`STRAITS_BASES`]), with the camera on both armies, as `--observer all` unless `--observer K` keeps a player's view,
//! whose side a bot then plays too; `--battle2` does the same with the bases
//! on either side of the causeway ([`BRIDGE_BASES`]); on another map
//! `--battle` starts at the map's own points; `--battle3` is `--battle` on the
//! Straits, navies and all): left
//! click selects your units near the clicked ground (white), right click
//! moves them there, right click on an enemy attacks it, ctrl+right click attack-moves, and with
//! shift any of them is queued after their current commands. New units gather
//! at your rally point in front of the base.
//!
//! `--package SPEC|PATH` (repeatable, with `--packages DIR` libraries)
//! plays a game from packages alone: the game package's `module.wasm` and
//! content, a map package's terrain and start points (`ae_map`), e.g.
//! `--package skirmish.aegame --package mesas.aemap`.
//!
//! `--connect ADDR --invite INVITE` plays through `ae-relay`, which prints
//! an invite for each player: the invite says which side this client plays.
//! The other players must have the same game, content, map, `--units` and
//! parameters. There is no pause, no speed and no other observer; `--battle`
//! lets this side's bot play it. Closing the window leaves the game. A lost
//! connection is made again by itself; started again with the same invite
//! while the game runs, the client plays it through from the start, fast, and
//! goes on.
//!
//! `--teams N` splits a test guest's map units into N allyteams (with
//! sensors; the skirmish game always has two); `--observer K` (default 0
//! with teams; `all` for everything) draws the world as allyteam K sees it (Skirmish's stream system): its
//! own units in their class colours, enemies in line of sight tinted red (Skirmish's: each side in its colour),
//! radar blips grey, and the terrain lit where K sees now, dimmed where it
//! has looked before, dark elsewhere.
//!
//! `--record-threads N` records the frame's passes on N threads, one
//! command buffer per pass (default 1: all on the render thread).
//!
//! `AE_PAR_STATS=FROM-TO[,EVERY]` prints, at sim tick TO (or every EVERY
//! ticks, each window on its own), the parallel sections' statistics and
//! each thread group's CPU time and time waiting for a CPU over the window
//! (`ae_profile::par`), with its tick and stream times and tick rate.
//!
//! `--seconds` closes the window after S seconds; `--exercise` sets off
//! explosions every second (with particles) and resizes,
//! minimizes and restores on a schedule. Validation follows
//! `AE_VK_VALIDATION` (default on in debug builds); the exit status is 1 if
//! the layer reported anything.

mod audio;
mod bench;
pub mod effects;
mod ground;
mod hud;
mod input;
mod kept;
mod maps;
mod menu;
mod models;
mod modules;
#[cfg(test)]
mod online_test;
mod play;
mod saves;
mod settings;
mod shadow_pages;
mod sim;
mod watch;

use crate::settings::Settings;
use ae_ground::out::GroundOut;
use ae_nav::terrain::{NO_WATER, Terrain};
use ae_render::decals::{DecalDebug, DecalParallaxOverlapMode, DecalReliefMode, DecalReliefSettings};
use ae_render::device::GpuInstance;
use ae_render::encode::HdrSettings;
use ae_render::swapchain::{HdrRequest, PresentPolicy};
use ae_render::terrain::camera::Camera;
use ae_render::terrain::info::Wireframe;
use ae_render::terrain::tileset::{self, Tileset};
use ae_render::terrain::view::{TerrainSource, TerrainView, VisionFeed};
use ae_render::thread::{GpuRenderConfig, GpuRenderStats, GpuRenderThread, HdrControl, WindowGpu};
use ae_render::units::{RenderLink, Still, UnitClass, UnitsSetup};
use ae_render::window::{HeldKeys, SdlWindow, SurfaceSource as _, keys};
use ae_services::nav::Map;
use anyhow::{Context, Result, bail};
use glam::Vec2;
use std::process::ExitCode;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// The particle blends Skirmish's module draws (its `particles.blend`
/// setting).
const PARTICLE_BLENDS: [&str; 2] = ["sorted", "packets"];

/// The water tiers selected by `--water-quality`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WaterQuality {
    /// No surface, and no tint or caustics under it (`--no-water`, M7's O).
    Off,
    /// Today's surface: one flat quad, analytic waves, tint and caustics.
    M7,
    Reflect,
    Refract,
    /// Reflection, refraction, surface dynamics and the underwater camera.
    Full,
}

impl WaterQuality {
    fn tiers(self) -> ae_render::scene::game::WaterTiers {
        ae_render::scene::game::WaterTiers {
            reflect: matches!(self, Self::Reflect | Self::Full),
            refract: matches!(self, Self::Refract | Self::Full),
            waves: self == Self::Full,
            volume: self == Self::Full,
        }
    }
}

struct Options {
    /// `--sim-speed`: the sim's starting speed (`max`: no wait between
    /// ticks).
    sim_speed: f32,
    camera: Option<[f32; 5]>,
    camera_focus: Option<f32>,
    seconds: Option<f32>,
    exercise: bool,
    /// `--gpu-profile`: start with GPU profiling on (F8).
    gpu_profile: bool,
    game_ui: Option<hud::Source>,
    present: PresentPolicy,
    /// `--maximized`: open the window maximized.
    maximized: bool,
    /// `--fullscreen`: the window covers the whole screen, without borders.
    fullscreen: bool,
    /// `--native-resolution`: draw with the display's own pixels where the
    /// desktop would else enlarge the picture (Wayland, scaled above 100%).
    native_resolution: bool,
    frames_in_flight: usize,
    /// `--prepare-early`: which frames do their slot-free work before the
    /// wait for a frame slot.
    early: ae_render::thread::Early,
    /// Render offscreen without a window and write this PPM file.
    capture: Option<String>,
    units: u32,
    workers: usize,
    /// Sim ticks before a capture.
    ticks: u64,
    /// `--client-module NAME|FILE.wasm`: overrides the game's.
    client_module: Option<String>,
    /// `--menu`: begin with the game's start menu, not with a match.
    menu: bool,
    /// `--menu-module NAME|FILE.wasm`: overrides the game's.
    menu_module: Option<String>,
    /// The game package's client module (its manifest's `client_module`).
    package_client: Option<Arc<Vec<u8>>>,
    /// The game's menu (`None`: it has none).
    menu_from: Option<menu::From>,
    quake: u8,
    /// Start in the tileset's blend-weight view.
    weights: bool,
    /// Draw the water surface on maps with water.
    water: bool,
    /// The water tier (`--water-quality`; default full on wet maps).
    water_quality: WaterQuality,
    /// The loaded map's water settings (a map package's `water` object).
    water_look: Option<ae_map::WaterLook>,
    /// The map's own colours (`tint.ktx2`), if it has them.
    tint: Option<Arc<ae_model::ktx::Image>>,
    /// The map's material names by id (`MapInfo::materials`).
    materials: Vec<String>,
    /// The tileset is the one the map names: it must have them all.
    tileset_of_map: bool,
    /// The reflection targets' divisor (`--water-reflection`): 2 is the
    /// default half resolution, 1 the full-resolution comparison.
    reflection_scale: u32,
    /// The scene's depth prepass's samples a pixel (`--msaa N`: 1, 2, 4 or
    /// 8; 1 is none): the terrain's and the units' edges are antialiased.
    /// None: [`MSAA`], and 1 in a benchmark.
    msaa: Option<u32>,
    /// The sun's shadows.
    shadows: bool,
    /// The sun's angular diameter in degrees (`--sun-angle`).
    sun_angle: f32,
    /// The units' shadow levels: the module's `shadows.*` settings
    /// (`--shadow-blend`), `key=value` lines.
    shadow_lod: String,
    /// The tonemap's exposure, bloom and sun.
    tone: ae_render::scene::game::ToneParams,
    /// Particles (explosions).
    particles: bool,
    /// Scorch marks where explosions go off (`--no-decals`).
    decals: bool,
    decal_debug: DecalDebug,
    decal_relief: DecalReliefSettings,
    /// The scars' directory (`--scars DIR`; `generated`: the generated
    /// scorch mark); the content's [`SCARS`] when `None`.
    scars: Option<String>,
    /// Particles at full resolution (`--particles-half` clears it;
    /// `--particles-full` sets it, the default).
    particles_full: bool,
    /// Reconstruct smooth regions at full resolution.
    /// `--no-particle-checkerboard` traces every pixel.
    particle_checkerboard: bool,
    /// `--particle-blend sorted|packets` (packets by default; the module
    /// draws sorted where the device cannot pin 32-lane subgroups).
    particle_blend: &'static str,
    /// `--unit-lod-pixels P`: the most pixels a unit model's level of
    /// detail may stray on the screen (0: full models everywhere).
    unit_lod_pixels: f32,
    /// `--unit-lod-budget B`: a coarser level while the finer one has more
    /// than B triangles a pixel of the unit's box on the screen (0: no
    /// budget, the error alone decides).
    unit_lod_budget: f32,
    /// `--unit-min-pixels N`: units smaller than this on screen are drawn
    /// this large (pixels across; 0: at their own size at any distance).
    unit_min_pixels: f32,
    /// `--bolts-show N`: this many laser bolts hang about the camera target.
    bolts_show: u32,
    /// `--set KEY=VALUE`: settings for the client module, a line each (the
    /// module's own, such as Skirmish's `beams.look`), and the engine's
    /// `driver.*` ([`ae_render::driver_shenanigans`]), which [`run`] takes out.
    set: String,
    /// `--clouds X`: the share of the sky the clouds cover (0: none).
    clouds: f32,
    /// `--explode`: explosions around the camera target before a capture.
    explode: u32,
    /// `--capture-size WxH`: the capture's size in pixels (default 1280x720).
    capture_size: (u32, u32),
    /// `--capture-frames`: frames rendered before the capture is read.
    capture_frames: u32,
    /// `--capture-zoom FAR,DIR[,DEGREES]`: over `--capture-seconds` the
    /// camera goes out to FAR metres and back and turns DEGREES around its
    /// target, every frame written to DIR. The turn is in radians here.
    capture_zoom: Option<(f32, String, f32)>,
    /// `--capture-seconds S`: after the settling frames, keep the sim
    /// running for S seconds of game time (two frames per tick, the clock
    /// pinned to the ticks), so wakes, rings and particles are live.
    capture_seconds: Option<f32>,
    /// `--lights N`: N fixed point lights scattered around the camera
    /// target (a test of the clustered lights).
    lights: u32,
    /// Material tileset name, `None` for the palette.
    tileset: Option<String>,
    /// `--probe-display`: print the display's HDR capabilities and the
    /// surface's colour spaces, render nothing, and exit.
    probe_display: bool,
    /// `--no-audio`: open no sound device.
    no_audio: bool,
    /// `--audio speakers`: pan positioned sounds rather than put them
    /// through `hrtf` (headphones, the default).
    speakers: bool,
    /// `--listener T`: the listener between the camera's eye (0) and its
    /// focus (1); the module's `audio.listener`.
    listener: f32,
    /// `--audio-debug`: the module logs its sounds' culling every 2 s
    /// (`audio.debug`).
    audio_debug: bool,
    /// `--music DIR|off`: a set's directory in the content
    /// (`audio/music/metal/alexander_nakarada`, or as the HUD names it,
    /// `metal/alexander_nakarada`), the module's `audio.music` (`None`: the game's
    /// default).
    music: Option<String>,
    /// `--volume-world`, `--volume-ui`, `--volume-music` and `--volume`
    /// (the master), from 0 to 1.
    volumes: audio::Volumes,
    /// The scene's working space (M13 stage 3), BT.709 by default.
    working_space: ae_render::colorspace::WorkingSpace,
    /// The output gamut (M13 stage 3); `None` is the encoding's default
    /// (P3 for HDR10). Only an HDR output maps a gamut.
    display_gamut: Option<ae_render::colorspace::Gamut>,
    /// The swapchain's encoding (`--hdr off|auto|hdr10|scrgb`, M13 stage 5).
    hdr: HdrRequest,
    /// `--paper-white` and `--peak` (nits); `None` takes the encoding's
    /// measured reference and SDL's headroom.
    paper_white: Option<f32>,
    peak: Option<f32>,
    /// `--render-scale S`: the scene renders at the output's size times S
    /// and the tail scales it to the output's (1: native).
    render_scale: f32,
    /// `--sharpen X`: CAS's sharpness, 0 to 1 (`None` or 0: no sharpen
    /// pass).
    sharpen: Option<f32>,
    /// `--bench`: scenes to measure instead of opening a window.
    bench: Option<bench::BenchOptions>,
    /// Threads recording render passes (1: the render thread alone).
    record_threads: usize,
    /// Allyteams of a test guest's units (0: none).
    teams: u32,
    /// The allyteam whose view is drawn (`None`: everything).
    observer: Option<u32>,
    /// `--battle`: a bot plays the observer's allyteam too (with
    /// `--observer K`; with `all` both bots play anyway).
    own_bot: bool,
    /// `games/<game>`: `skirmish` (default), or a test guest.
    game: String,
    content: Option<String>,
    param: Option<u64>,
    /// `--connect` and `--invite`.
    online: Option<sim::Online>,
    /// The second game parameter: `--param2`, with `--crater-scale`'s
    /// bits (Skirmish's `crater_percent`).
    param2: u64,
    /// `--package SPEC|PATH` and `--packages DIR`, and what they gave: the
    /// mounts in order, the game's module and the map (terrain, starts).
    packages: Vec<String>,
    package_dirs: Vec<String>,
    /// `--map NAME|PATH`: the map in place of a package's or the client's own.
    map: Option<String>,
    /// `--saves DIR`: where the saves are ([`saves::dir`]).
    saves: Option<String>,
    /// `--settings FILE|none`: where the player's settings are kept
    /// ([`kept::file`]).
    settings: Option<String>,
    /// `--load NAME|FILE`: go on with this save.
    load_save: Option<String>,
    /// The save's image the match begins from.
    load: Option<Arc<Vec<u8>>>,
    /// The settings that make the match what it is ([`Settings::world`]).
    world: std::collections::BTreeMap<String, String>,
    mounts: ae_vfs::Vfs,
    wasm: Option<Arc<Vec<u8>>>,
    loaded_map: Option<(Arc<Terrain>, Vec<[f32; 2]>)>,
    /// Start points in place of the map's own (`--battle2`); empty: the
    /// map's.
    starts: Vec<[f32; 2]>,
    /// `--model [CLASS=]FILE`, in order.
    models: Vec<models::ClassModel>,
    /// `SimOptions::own_models`.
    own_models: Option<u128>,
    /// The effect editor's stage (`ae-effects`), in place of a match.
    stage: Option<effects::Stage>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            sim_speed: 1.0,
            camera: None,
            camera_focus: None,
            seconds: None,
            exercise: false,
            gpu_profile: false,
            game_ui: None,
            present: PresentPolicy::Fifo,
            maximized: false,
            fullscreen: false,
            native_resolution: false,
            frames_in_flight: 2,
            early: ae_render::thread::Early::default(),
            capture: None,
            units: 10_000,
            workers: ae_threads::sim_threads(),
            ticks: 300,
            client_module: None,
            menu: false,
            menu_module: None,
            package_client: None,
            menu_from: None,
            quake: 0,
            tileset: None,
            weights: false,
            water: true,
            water_quality: WaterQuality::Full,
            water_look: None,
            tint: None,
            materials: ae_map::MATERIALS.map(String::from).to_vec(),
            tileset_of_map: false,
            reflection_scale: 2,
            msaa: None,
            shadows: true,
            sun_angle: ae_render::terrain::sun::ANGLE.to_degrees(),
            shadow_lod: String::new(),
            tone: ae_render::scene::game::ToneParams {
                auto: true,
                ..Default::default()
            },
            particles: true,
            decals: true,
            decal_debug: DecalDebug::Off,
            decal_relief: DecalReliefSettings::default(),
            scars: None,
            particles_full: true,
            particle_checkerboard: true,
            particle_blend: "packets",
            unit_lod_pixels: 2.0,
            unit_lod_budget: 0.0,
            unit_min_pixels: UNIT_MIN_PIXELS,
            bolts_show: 0,
            set: String::new(),
            clouds: 0.45,
            explode: 0,
            capture_size: (1280, 720),
            capture_frames: 60,
            capture_zoom: None,
            capture_seconds: None,
            lights: 0,
            bench: None,
            record_threads: 1,
            teams: 0,
            observer: None,
            own_bot: false,
            online: None,
            game: "skirmish".into(),
            content: None,
            param: None,
            param2: 0,
            packages: Vec::new(),
            package_dirs: Vec::new(),
            map: None,
            saves: None,
            settings: None,
            load_save: None,
            load: None,
            world: Default::default(),
            mounts: ae_vfs::Vfs::new(),
            wasm: None,
            loaded_map: None,
            starts: Vec::new(),
            models: Vec::new(),
            own_models: None,
            stage: None,
            probe_display: false,
            no_audio: false,
            speakers: false,
            listener: 0.7,
            audio_debug: false,
            music: None,
            volumes: audio::Volumes::default(),
            working_space: Default::default(),
            display_gamut: None,
            hdr: HdrRequest::Auto,
            paper_white: None,
            peak: None,
            render_scale: 1.0,
            sharpen: None,
        }
    }
}

/// `--unit-min-pixels`' default.
const UNIT_MIN_PIXELS: f32 = 1.0;

/// The scene's samples a pixel where `--msaa` names none: a lamp, a mast or a
/// gun seen from afar is a pixel wide, and with one sample comes and goes.
const MSAA: u32 = 4;

const USAGE: &str = "ae-client [--camera X,Z,DIST,YAW,PITCH[,FOCUS_Y]] [--seconds S] [--sim-speed X|max] [--exercise] [--gpu-profile] [--probe-display] [--no-audio] [--audio headphones|speakers] [--listener T] [--audio-debug] [--volume V] [--volume-world V] [--volume-ui V] [--volume-music V] [--music DIR|off] [--mailbox] [--maximized] [--fullscreen] [--native-resolution] [--frames-in-flight N] [--prepare-early never|tick|always] [--units N] [--workers N] [--ticks N] [--menu] [--client-module NAME|FILE.wasm] [--menu-module NAME|FILE.wasm] [--quake TICK] [--tileset NAME|none] [--weights] [--no-water] [--water-quality off|m7|reflect|refract|full] [--water-reflection half|full] [--msaa 1|2|4|8] [--no-shadows] [--sun-angle DEG] [--shadow-blend X] [--ev100 X] [--auto-exposure|--no-auto-exposure] [--sun-lux X] [--sky-lux X] [--bloom X] [--clouds X] [--no-particles] [--no-decals] [--decal-debug VIEW] [--decal-relief off|normal|rcsm] [--decal-relief-strength N] [--rcsm-overlap safe|dominant|independent] [--rcsm-steps N] [--rcsm-refine N] [--rcsm-min-pixels N] [--rcsm-full-pixels N] [--rcsm-min-view-dot N] [--rcsm-force] [--scars DIR|generated] [--particles-full|--particles-half] [--no-particle-checkerboard] [--unit-lod-pixels P] [--unit-lod-budget B] [--unit-min-pixels N] [--particle-blend sorted|packets] [--working-space bt709|bt2020] [--display-gamut bt709|p3|bt2020] [--hdr off|auto|hdr10|scrgb] [--paper-white N] [--peak N] [--render-scale S] [--sharpen X] [--explode N] [--bolts-show N] [--set KEY=VALUE ...] [--capture-size WxH] [--capture-frames N] [--capture-seconds S] [--lights N] [--record-threads N] [--teams N] [--observer K|all] [--battle|--battle2|--battle3] [--connect ADDR --invite INVITE [--trust-images]] [--game skirmish|NAME] [--content DIR] [--package SPEC|PATH ... [--packages DIR]] [--map NAME|PATH] [--load NAME|FILE] [--saves DIR] [--settings FILE|none] [--param N] [--param2 N] [--crater-scale X] [--air JETS,GUNSHIPS,SCOUTS] [--model [CLASS=]FILE.aemodel ...] [--capture FILE.ppm]
       ae-client --bench SCENE[,SCENE...]|all|list [--frames N] [--warmup N] [--label NAME] [--out DIR] [--no-save] [--bench-output sdr|hdr10|scrgb] [--bench-size WxH] [--bench-scars N] [--bench-scar-spread METRES] [--bench-water-quality off|m7|reflect|refract|full] [--bench-reflection half|full] [--bench-shadow-pages] [--bench-vision]";

/// What a command line says, before anything it names is loaded.
#[derive(Default)]
struct Given {
    o: Options,
    observer_given: bool,
    units_given: bool,
    tileset_given: bool,
    battle: bool,
    battle2: bool,
    crater_scale: Option<f64>,
    /// `--air JETS,GUNSHIPS[,SCOUTS]`: the aircraft each side starts with
    /// (none given: [`aircraft_for`]).
    air: Option<[u16; 3]>,
    trust_images: bool,
    connect: Option<std::net::SocketAddr>,
    invite: Option<ae_net::Invite>,
    /// `--ev100` alone is a manual exposure; with `--auto-exposure` (either
    /// order) it is the reference the scene is stored at.
    ev100_given: bool,
    auto_given: Option<bool>,
}

/// The options in `args` (the command line without the program's name).
fn parse(args: impl Iterator<Item = String>) -> Result<Options> {
    complete(read_args(args)?)
}

/// Read `args`, each checked by itself; nothing is loaded.
fn read_args(mut args: impl Iterator<Item = String>) -> Result<Given> {
    let mut given = Given::default();
    let Given {
        o,
        observer_given,
        units_given,
        tileset_given,
        battle,
        battle2,
        crater_scale,
        air,
        trust_images,
        connect,
        invite,
        ev100_given,
        auto_given,
    } = &mut given;
    let value = |name: &str, args: &mut dyn Iterator<Item = String>| {
        args.next().with_context(|| format!("{name} needs a value"))
    };
    let mut battle3 = false;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--camera" => {
                let text = value("--camera", &mut args)?;
                let parts: Vec<f32> = text
                    .split(',')
                    .map(str::parse)
                    .collect::<Result<_, _>>()
                    .context("--camera X,Z,DIST,YAW,PITCH[,FOCUS_Y]")?;
                let [x, z, distance, yaw, pitch, rest @ ..] = parts.as_slice() else {
                    bail!("--camera takes five numbers and an optional focus height");
                };
                anyhow::ensure!(
                    rest.len() <= 1,
                    "--camera takes five numbers and an optional focus height"
                );
                o.camera = Some([*x, *z, *distance, *yaw, *pitch]);
                o.camera_focus = rest.first().copied();
            }
            "--sim-speed" => {
                o.sim_speed = match value("--sim-speed", &mut args)?.as_str() {
                    "max" => f32::MAX,
                    v => v
                        .parse::<f32>()
                        .ok()
                        .filter(|s| s.is_finite() && *s > 0.0)
                        .context("--sim-speed takes a positive number or `max`")?,
                }
            }
            "--seconds" => o.seconds = Some(value("--seconds", &mut args)?.parse().context("--seconds")?),
            "--exercise" => o.exercise = true,
            "--gpu-profile" => o.gpu_profile = true,
            "--probe-display" => o.probe_display = true,
            "--no-audio" => o.no_audio = true,
            "--audio" => {
                o.speakers = match value("--audio", &mut args)?.as_str() {
                    "headphones" => false,
                    "speakers" => true,
                    other => bail!("--audio takes headphones or speakers, not {other:?}"),
                }
            }
            "--volume" => o.volumes.master = audio::volume("--volume", &value("--volume", &mut args)?)?,
            "--volume-world" => {
                o.volumes.world = audio::volume("--volume-world", &value("--volume-world", &mut args)?)?
            }
            "--volume-ui" => o.volumes.ui = audio::volume("--volume-ui", &value("--volume-ui", &mut args)?)?,
            "--volume-music" => {
                o.volumes.music = audio::volume("--volume-music", &value("--volume-music", &mut args)?)?
            }
            "--audio-debug" => o.audio_debug = true,
            "--music" => {
                let dir = value("--music", &mut args)?;
                anyhow::ensure!(
                    !dir.is_empty() && !dir.contains(['\n', '\r']),
                    "--music takes a set's directory in audio/music, as metal/alexander_nakarada, or off"
                );
                o.music = Some(dir);
            }
            "--listener" => {
                o.listener = value("--listener", &mut args)?
                    .parse()
                    .ok()
                    .filter(|t: &f32| (0.0..=1.0).contains(t))
                    .context("--listener takes a number from 0 (the eye) to 1 (the focus)")?
            }
            "--working-space" => {
                o.working_space = value("--working-space", &mut args)?
                    .parse()
                    .context("--working-space")?
            }
            "--display-gamut" => {
                o.display_gamut = Some(
                    value("--display-gamut", &mut args)?
                        .parse()
                        .context("--display-gamut")?,
                )
            }
            "--hdr" => {
                o.hdr = match value("--hdr", &mut args)?.as_str() {
                    "off" => HdrRequest::Off,
                    "auto" => HdrRequest::Auto,
                    "hdr10" => HdrRequest::Hdr10,
                    "scrgb" => HdrRequest::ScRgb,
                    other => bail!("--hdr {other:?}: expected off, auto, hdr10 or scrgb"),
                }
            }
            "--paper-white" => {
                o.paper_white = Some(value("--paper-white", &mut args)?.parse().context("--paper-white")?)
            }
            "--peak" => o.peak = Some(value("--peak", &mut args)?.parse().context("--peak")?),
            "--render-scale" => {
                o.render_scale = value("--render-scale", &mut args)?.parse().context("--render-scale")?
            }
            "--sharpen" => o.sharpen = Some(value("--sharpen", &mut args)?.parse().context("--sharpen")?),
            "--capture" => o.capture = Some(value("--capture", &mut args)?),
            "--units" => {
                o.units = value("--units", &mut args)?.parse().context("--units")?;
                *units_given = true;
            }
            "--workers" => {
                o.workers = value("--workers", &mut args)?
                    .parse::<usize>()
                    .context("--workers")?
                    .max(1)
            }
            "--ticks" => o.ticks = value("--ticks", &mut args)?.parse().context("--ticks")?,
            "--client-module" => o.client_module = Some(value("--client-module", &mut args)?),
            "--tileset" => {
                let name = value("--tileset", &mut args)?;
                o.tileset = (name != "none").then_some(name);
                *tileset_given = true;
            }
            "--menu-module" => o.menu_module = Some(value("--menu-module", &mut args)?),
            "--menu" => o.menu = true,
            "--weights" => o.weights = true,
            "--no-water" => o.water = false,
            "--water-reflection" => {
                o.reflection_scale = match value("--water-reflection", &mut args)?.as_str() {
                    "half" => 2,
                    "full" => 1,
                    other => bail!("--water-reflection {other:?}: expected half or full"),
                }
            }
            "--msaa" => {
                let n = value("--msaa", &mut args)?.parse().context("--msaa")?;
                if !matches!(n, 1 | 2 | 4 | 8) {
                    bail!("--msaa {n}: expected 1 (none), 2, 4 or 8");
                }
                o.msaa = Some(n);
            }
            "--water-quality" => {
                o.water_quality = match value("--water-quality", &mut args)?.as_str() {
                    "off" => WaterQuality::Off,
                    "m7" => WaterQuality::M7,
                    "reflect" => WaterQuality::Reflect,
                    "refract" => WaterQuality::Refract,
                    "full" => WaterQuality::Full,
                    other => bail!("--water-quality {other:?}: expected off, m7, reflect, refract or full"),
                }
            }
            "--no-shadows" => o.shadows = false,
            "--shadow-blend" => {
                let band: f32 = value("--shadow-blend", &mut args)?.parse().context("--shadow-blend")?;
                anyhow::ensure!(
                    (0.01..=1.0).contains(&band),
                    "--shadow-blend {band}: expected 0.01 to 1"
                );
                o.shadow_lod += &format!("shadows.blend={band}\n");
            }
            "--sun-angle" => {
                o.sun_angle = value("--sun-angle", &mut args)?.parse().context("--sun-angle")?;
                let max = ae_render::terrain::sun::MAX_ANGLE.to_degrees();
                anyhow::ensure!(
                    (0.0..=max).contains(&o.sun_angle),
                    "--sun-angle {}: expected 0 to {max} degrees",
                    o.sun_angle
                );
            }
            "--ev100" => {
                o.tone.ev100 = value("--ev100", &mut args)?.parse().context("--ev100")?;
                *ev100_given = true;
            }
            "--auto-exposure" => *auto_given = Some(true),
            "--no-auto-exposure" => *auto_given = Some(false),
            "--sun-lux" => o.tone.sun_illuminance = value("--sun-lux", &mut args)?.parse().context("--sun-lux")?,
            "--sky-lux" => o.tone.sky_illuminance = value("--sky-lux", &mut args)?.parse().context("--sky-lux")?,
            "--clouds" => {
                o.clouds = value("--clouds", &mut args)?.parse().context("--clouds")?;
                anyhow::ensure!(
                    (0.0..=1.0).contains(&o.clouds),
                    "--clouds {}: expected 0 to 1",
                    o.clouds
                );
            }
            "--bloom" => o.tone.bloom = value("--bloom", &mut args)?.parse().context("--bloom")?,
            "--no-particles" => o.particles = false,
            "--no-decals" => o.decals = false,
            "--decal-debug" => {
                let name = value("--decal-debug", &mut args)?;
                o.decal_debug = DecalDebug::VIEWS
                    .into_iter()
                    .find(|&(key, _)| key == name)
                    .map(|(_, view)| view)
                    .with_context(|| format!("unknown decal debug view {name:?}"))?;
            }
            "--decal-relief" => {
                o.decal_relief.mode = match value("--decal-relief", &mut args)?.as_str() {
                    "off" => DecalReliefMode::Disabled,
                    "normal" => DecalReliefMode::NormalMapping,
                    "rcsm" => DecalReliefMode::RobustConeStepMapping,
                    name => bail!("--decal-relief {name:?}: expected off, normal or rcsm"),
                }
            }
            "--decal-relief-strength" => {
                o.decal_relief.strength = value("--decal-relief-strength", &mut args)?
                    .parse()
                    .context("--decal-relief-strength")?
            }
            "--rcsm-overlap" => {
                o.decal_relief.overlap_mode = match value("--rcsm-overlap", &mut args)?.as_str() {
                    "safe" => DecalParallaxOverlapMode::NormalMappingFallback,
                    "dominant" => DecalParallaxOverlapMode::DominantDecal,
                    "independent" => DecalParallaxOverlapMode::IndependentExperimental,
                    name => bail!("--rcsm-overlap {name:?}: expected safe, dominant or independent"),
                }
            }
            "--rcsm-steps" => {
                o.decal_relief.max_cone_steps = value("--rcsm-steps", &mut args)?.parse().context("--rcsm-steps")?
            }
            "--rcsm-refine" => {
                o.decal_relief.max_refine_steps = value("--rcsm-refine", &mut args)?.parse().context("--rcsm-refine")?
            }
            "--unit-lod-pixels" => {
                o.unit_lod_pixels = value("--unit-lod-pixels", &mut args)?
                    .parse()
                    .context("--unit-lod-pixels")?
            }
            "--unit-lod-budget" => {
                o.unit_lod_budget = value("--unit-lod-budget", &mut args)?
                    .parse::<f32>()
                    .context("--unit-lod-budget")?
                    .max(0.0)
            }
            "--unit-min-pixels" => {
                o.unit_min_pixels = value("--unit-min-pixels", &mut args)?
                    .parse::<f32>()
                    .context("--unit-min-pixels")?
                    .max(0.0)
            }
            "--rcsm-min-pixels" => {
                o.decal_relief.min_parallax_pixels = value("--rcsm-min-pixels", &mut args)?
                    .parse()
                    .context("--rcsm-min-pixels")?
            }
            "--rcsm-full-pixels" => {
                o.decal_relief.full_parallax_pixels = value("--rcsm-full-pixels", &mut args)?
                    .parse()
                    .context("--rcsm-full-pixels")?
            }
            "--rcsm-min-view-dot" => {
                o.decal_relief.min_view_normal_dot = value("--rcsm-min-view-dot", &mut args)?
                    .parse()
                    .context("--rcsm-min-view-dot")?
            }
            "--rcsm-force" => o.decal_relief.adaptive_quality = false,
            "--scars" => o.scars = Some(value("--scars", &mut args)?),
            "--particles-full" => o.particles_full = true,
            "--particles-half" => o.particles_full = false,
            "--no-particle-checkerboard" => o.particle_checkerboard = false,
            "--particle-blend" => {
                let v = value("--particle-blend", &mut args)?;
                o.particle_blend = PARTICLE_BLENDS
                    .iter()
                    .copied()
                    .find(|b| *b == v)
                    .with_context(|| format!("--particle-blend {v}: sorted or packets"))?;
            }
            "--bolts-show" => o.bolts_show = value("--bolts-show", &mut args)?.parse().context("--bolts-show N")?,
            "--set" => {
                let text = value("--set", &mut args)?;
                anyhow::ensure!(text.contains('='), "--set {text}: expected KEY=VALUE");
                o.set += &text;
                o.set.push('\n');
            }
            "--explode" => o.explode = value("--explode", &mut args)?.parse().context("--explode N")?,
            "--capture-size" => {
                let text = value("--capture-size", &mut args)?;
                let (w, h) = text.split_once('x').context("--capture-size WxH")?;
                let size: (u32, u32) = (
                    w.parse().context("--capture-size WxH")?,
                    h.parse().context("--capture-size WxH")?,
                );
                anyhow::ensure!(
                    size.0 > 0 && size.1 > 0,
                    "--capture-size takes a positive width and height"
                );
                o.capture_size = size;
            }
            "--capture-frames" => {
                o.capture_frames = value("--capture-frames", &mut args)?
                    .parse::<u32>()
                    .context("--capture-frames N")?
                    .max(1)
            }
            "--capture-zoom" => {
                let text = value("--capture-zoom", &mut args)?;
                let usage = "--capture-zoom FAR,DIR[,DEGREES]";
                let (far, rest) = text.split_once(',').context(usage)?;
                let (dir, turn) = rest.split_once(',').unwrap_or((rest, "0"));
                let far: f32 = far.parse().context(usage)?;
                let turn: f32 = turn.parse().context(usage)?;
                anyhow::ensure!(far > 0.0, "--capture-zoom {text}: FAR is metres");
                o.capture_zoom = Some((far, dir.into(), turn.to_radians()));
            }
            "--capture-seconds" => {
                let seconds: f32 = value("--capture-seconds", &mut args)?
                    .parse()
                    .context("--capture-seconds S")?;
                anyhow::ensure!(seconds > 0.0, "--capture-seconds takes a positive number");
                o.capture_seconds = Some(seconds);
            }
            "--lights" => o.lights = value("--lights", &mut args)?.parse().context("--lights N")?,
            "--quake" => o.quake = value("--quake", &mut args)?.parse().context("--quake TICK (1..=255)")?,
            "--bench" => o.bench.get_or_insert_with(Default::default).target = value("--bench", &mut args)?,
            "--bench-scars" => {
                o.bench.get_or_insert_with(Default::default).scar_count =
                    Some(value("--bench-scars", &mut args)?.parse().context("--bench-scars")?)
            }
            "--bench-scar-spread" => {
                let spread: f32 = value("--bench-scar-spread", &mut args)?
                    .parse()
                    .context("--bench-scar-spread")?;
                anyhow::ensure!(
                    spread.is_finite() && spread >= 0.0,
                    "--bench-scar-spread needs a finite nonnegative distance"
                );
                o.bench.get_or_insert_with(Default::default).scar_spread = Some(spread);
            }
            "--frames" => {
                o.bench.get_or_insert_with(Default::default).frames =
                    value("--frames", &mut args)?.parse().context("--frames")?
            }
            "--warmup" => {
                o.bench.get_or_insert_with(Default::default).warmup =
                    value("--warmup", &mut args)?.parse().context("--warmup")?
            }
            "--label" => o.bench.get_or_insert_with(Default::default).label = Some(value("--label", &mut args)?),
            "--out" => o.bench.get_or_insert_with(Default::default).out = value("--out", &mut args)?.into(),
            "--no-save" => o.bench.get_or_insert_with(Default::default).save = false,
            "--bench-output" => {
                o.bench.get_or_insert_with(Default::default).output = match value("--bench-output", &mut args)?.as_str()
                {
                    "sdr" => ae_render::encode::OutputEncoding::Sdr,
                    "hdr10" => ae_render::encode::OutputEncoding::Hdr10Pq,
                    "scrgb" => ae_render::encode::OutputEncoding::ScRgb,
                    other => bail!("--bench-output {other}: expected sdr, hdr10 or scrgb"),
                }
            }
            "--bench-size" => {
                let size = value("--bench-size", &mut args)?;
                let (w, h) = size
                    .split_once('x')
                    .with_context(|| format!("--bench-size {size}: expected WxH"))?;
                o.bench.get_or_insert_with(Default::default).size = (
                    w.parse().context("--bench-size W")?,
                    h.parse().context("--bench-size H")?,
                );
            }
            "--bench-shadow-pages" => o.bench.get_or_insert_with(Default::default).shadow_pages = true,
            "--bench-vision" => o.bench.get_or_insert_with(Default::default).vision = true,
            "--bench-water-quality" => {
                o.bench.get_or_insert_with(Default::default).water_quality =
                    Some(match value("--bench-water-quality", &mut args)?.as_str() {
                        "off" => WaterQuality::Off,
                        "m7" => WaterQuality::M7,
                        "reflect" => WaterQuality::Reflect,
                        "refract" => WaterQuality::Refract,
                        "full" => WaterQuality::Full,
                        other => bail!("--bench-water-quality {other:?}: expected off, m7, reflect, refract or full"),
                    });
            }
            "--bench-reflection" => {
                o.bench.get_or_insert_with(Default::default).reflection_scale =
                    match value("--bench-reflection", &mut args)?.as_str() {
                        "half" => 2,
                        "full" => 1,
                        other => bail!("--bench-reflection {other:?}: expected half or full"),
                    };
            }
            "--teams" => o.teams = value("--teams", &mut args)?.parse().context("--teams")?,
            "--game" => o.game = value("--game", &mut args)?,
            "--package" => o.packages.push(value("--package", &mut args)?),
            "--packages" => o.package_dirs.push(value("--packages", &mut args)?),
            "--map" => o.map = Some(value("--map", &mut args)?),
            "--saves" => o.saves = Some(value("--saves", &mut args)?),
            "--settings" => o.settings = Some(value("--settings", &mut args)?),
            "--load" => o.load_save = Some(value("--load", &mut args)?),
            "--content" => o.content = Some(value("--content", &mut args)?),
            "--param" => o.param = Some(value("--param", &mut args)?.parse().context("--param")?),
            "--param2" => o.param2 = value("--param2", &mut args)?.parse().context("--param2")?,
            "--crater-scale" => {
                *crater_scale = Some(
                    value("--crater-scale", &mut args)?
                        .parse::<f64>()
                        .context("--crater-scale")?,
                )
            }
            "--air" => {
                let text = value("--air", &mut args)?;
                let expected = || format!("--air {text}: expected JETS,GUNSHIPS,SCOUTS");
                let mut n = [0; 3];
                for (k, s) in text.split(',').enumerate() {
                    *n.get_mut(k).with_context(expected)? = s.trim().parse().with_context(expected)?;
                }
                *air = Some(n);
            }
            "--trust-images" => *trust_images = true,
            "--connect" => {
                let relay = value("--connect", &mut args)?;
                *connect = Some(relay.parse().with_context(|| format!("--connect {relay}"))?);
            }
            "--invite" => *invite = Some(value("--invite", &mut args)?.parse().context("--invite")?),
            "--battle" => *battle = true,
            "--battle2" => *battle2 = true,
            "--battle3" => battle3 = true,
            "--model" => o.models.push(models::parse_arg(&value("--model", &mut args)?)?),
            "--observer" => {
                *observer_given = true;
                o.observer = match value("--observer", &mut args)?.as_str() {
                    "all" => None,
                    n => Some(n.parse().context("--observer N|all")?),
                }
            }
            "--record-threads" => {
                o.record_threads = value("--record-threads", &mut args)?
                    .parse::<usize>()
                    .context("--record-threads")?
                    .max(1)
            }
            "--fifo" => o.present = PresentPolicy::Fifo,
            "--mailbox" => o.present = PresentPolicy::Mailbox,
            "--maximized" => o.maximized = true,
            "--fullscreen" => o.fullscreen = true,
            "--native-resolution" => o.native_resolution = true,
            "--frames-in-flight" => {
                o.frames_in_flight = value("--frames-in-flight", &mut args)?
                    .parse()
                    .context("--frames-in-flight")?
            }
            "--prepare-early" => {
                let name = value("--prepare-early", &mut args)?;
                o.early = ae_render::thread::Early::parse(&name)
                    .with_context(|| format!("--prepare-early {name}: never, tick or always"))?
            }
            "-h" | "--help" => {
                println!("{USAGE}");
                std::process::exit(0);
            }
            other => bail!("unknown argument {other:?}\n{USAGE}"),
        }
    }
    if battle3 {
        // Short for other options, so that the menu and a save know it as those.
        anyhow::ensure!(
            o.map.is_none(),
            "--battle3 is on the Straits: --battle goes with another --map"
        );
        anyhow::ensure!(!*battle2, "--battle2 and --battle3 are two setups: pick one");
        o.map = Some(STRAITS.into());
        *battle = true;
    }
    Ok(given)
}

/// The options of what was `given`: the packages, the content and the map it
/// names are loaded, and what goes together is checked.
fn complete(given: Given) -> Result<Options> {
    let Given {
        mut o,
        mut observer_given,
        units_given,
        tileset_given,
        battle,
        battle2,
        crater_scale,
        air,
        trust_images,
        connect,
        invite,
        ev100_given,
        auto_given,
    } = given;
    if o.water_quality == WaterQuality::Off {
        o.water = false;
    }
    let mut game_package = false;
    let mut package_names = Vec::new();
    // The battle laid out on the map played, and whether that is the Mesas.
    let mut laid_out = None;
    let mut mesas = false;
    if !o.packages.is_empty() {
        let mut packages = ae_vfs::resolve_specs(&o.package_dirs, &ae_sim::build::engine_packages(), &o.packages)?;
        if o.map.is_some() {
            packages.retain(|p| p.manifest.kind != "map");
        }
        let mut vfs = ae_vfs::Vfs::new();
        vfs.mount_packages(&packages);
        if let Some(game) = packages.iter().rev().find(|p| p.manifest.kind == "game") {
            game_package = true;
            o.game = game.manifest.name.clone();
            o.game_ui = hud::Source::from_game(game);
            o.menu_from = package_menu(game)?;
            if let Some(entry) = &game.manifest.client_module {
                o.package_client = Some(Arc::new(vfs.read(entry)?.into()));
            }
        }
        if vfs.exists("module.wasm") {
            o.wasm = Some(Arc::new(vfs.read("module.wasm")?.into()));
        }
        if vfs.exists(ae_map::MAP_JSON) {
            load_map(&mut o, &vfs, tileset_given)?;
            mesas = packages.iter().any(|p| p.manifest.name == MESAS);
            laid_out = packages.iter().find_map(|p| battle_on(&p.manifest.name));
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
            match &o.map {
                Some(map) => format!("map {map}"),
                None if o.loaded_map.is_some() => "map from a package".into(),
                None => "no map package".into(),
            }
        );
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
        let added = load_own_map(&mut o, tileset_given)?;
        mesas = added.iter().any(|p| p.name == MESAS);
        laid_out = added.iter().find_map(|p| battle_on(&p.name));
        if let Some(online) = &mut o.online {
            for p in added {
                let name = format!("{}@{}", p.name, p.version);
                if !online.packages.contains(&name) {
                    online.packages.push(name);
                }
            }
        }
    }
    // A game opens on the player's own base, looking to the map's middle.
    if let Some((terrain, starts)) = &o.loaded_map
        && o.camera.is_none()
        && o.bench.is_none()
        && o.online.is_none()
        && !((battle && laid_out.is_some()) || (battle2 && mesas))
        && let Some(&[x, z]) = starts.get(o.observer.unwrap_or(0) as usize)
    {
        let (w, h) = (terrain.geom.world_width(), terrain.geom.world_height());
        let yaw = (x - w * 0.5).atan2(z - h * 0.5);
        o.camera = Some([x, z, (w.max(h) * 0.25).min(1200.0), yaw, 0.8]);
    }
    if !game_package
        && let Some(content) = &o.content
        && std::path::Path::new(content).join(ae_vfs::MANIFEST).is_file()
    {
        let game = ae_vfs::Package::open(content)?;
        if game.manifest.kind == "game" && game.manifest.name == o.game {
            o.game_ui = hud::Source::from_game(&game);
            o.menu_from = package_menu(&game)?;
        }
    }
    if !game_package && o.wasm.is_none() && o.game_ui.is_none() {
        o.game_ui = hud::Source::from_source_game(&o.game);
    }
    o.menu_from = menu_from(&o, &o.game, o.menu_from.clone(), game_package);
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
        let setup = if battle {
            laid_out
        } else {
            Some((BRIDGE_BASES, BRIDGE_CAMERA))
        };
        if let (Some((bases, camera)), None) = (setup, &o.online) {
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
    anyhow::ensure!(air.is_none() || o.game == "skirmish", "--air is the skirmish game's");
    // The bench's scenes stay what they were: aircraft are in them when asked for.
    let armies = o.game == "skirmish" && o.bench.is_none() && o.param2 >> 16 == 0;
    if let Some([jets, gunships, scouts]) = air.or_else(|| armies.then(|| aircraft_for(units_a_side(&o)))) {
        o.param2 = o.param2 & 0xFFFF | (jets as u64) << 16 | (gunships as u64) << 32 | (scouts as u64) << 48;
    }
    if o.teams > 0 && !observer_given {
        o.observer = Some(0);
    }
    if let Some(k) = o.observer {
        anyhow::ensure!(k < o.teams, "--observer {k} needs --teams of at least {}", k + 1);
    }
    if o.bench.as_ref().is_some_and(|b| b.target.is_empty()) {
        bail!("--frames, --warmup, --label, --out, --no-save and --bench-* options go with --bench\n{USAGE}");
    }
    // A fixed EV is the manual exposure: auto-exposure would cancel it out.
    o.tone.auto = auto_given.unwrap_or(!ev100_given && o.tone.auto);
    Ok(o)
}

/// The channels' turns (`ae_store::channel::Stats`): a line a side with
/// turns, how many waited (on the sim side, on the render side), wait and
/// hold times (mean, p99 within a factor of two, max) and the buffers' bytes
/// at begin (mean, max).
fn print_channel_stats(channels: &ae_store::channel::Channels, reset: bool) {
    use ae_store::channel::{SideStats, Spread};
    let us = |s: &Spread| {
        format!(
            "{:.1}/{:.1}/{:.1} µs",
            s.mean() / 1e3,
            s.quantile(0.99) as f64 / 1e3,
            s.max as f64 / 1e3
        )
    };
    let bytes = |(sum, max): (u64, usize), n: u64| format!("{:.0}/{max} B", sum as f64 / n.max(1) as f64);
    for (name, st) in channels.stats(reset) {
        for (side, s) in [("sim", &st.sim), ("render", &st.render)] {
            let SideStats { turns, waited, .. } = *s;
            println!(
                "channel {name:#018x} {side:>6}: {turns} turns, waited {} (on sim) + {} (on render); wait {}, hold {}; shared {}, sent {}",
                waited[0],
                waited[1],
                us(&s.wait),
                us(&s.hold),
                bytes(s.shared_bytes, turns),
                bytes(s.sent_bytes, turns),
            );
        }
    }
}

/// The skirmish game's setup: two allyteams, its content
/// (`games/skirmish/content` unless packages or `--content` give it), and,
/// with `models` and no `--model`, the content's model of each look
/// ([`LOOK_MODELS`]), own and, with `enemy_looks`, enemy.
fn skirmish_defaults(o: &mut Options, models: bool, enemy_looks: bool) -> Result<()> {
    o.teams = o.teams.max(2);
    if o.content.is_none() && o.mounts.is_empty() {
        let content = skirmish_content();
        anyhow::ensure!(
            content.is_dir(),
            "no game to run: name one (--package skirmish.aegame --package mesas.aemap, as the scripts \
             beside ae-client do), or run from the checkout or the unpacked SDK to build games/skirmish"
        );
        o.content = Some(content.to_string_lossy().into_owned());
    }
    if models && o.models.is_empty() {
        let mounts = mounts(o)?;
        o.models = Vec::new();
        for (name, look) in LOOK_MODELS {
            let classes: &[u32] = if enemy_looks {
                &[look, look + OWN_LOOKS]
            } else {
                &[look]
            };
            o.models.extend(models::from_content(&mounts, name, classes)?);
        }
    }
    Ok(())
}

/// The units a side begins with, by the skirmish game's parameter where that is
/// given (0 there: the game's own few, too few for aircraft).
fn units_a_side(o: &Options) -> u32 {
    o.param.map_or(o.units, |p| ((p >> 40) & 0xFFFF) as u32)
}

/// The jets, gunships and scouts a side of `units` begins with: an aircraft for
/// twelve units, half of them jets, at most [`MOST_AIRCRAFT`]; and a scout for
/// four of those, at most six.
fn aircraft_for(units: u32) -> [u16; 3] {
    let armed = (units / 12).min(MOST_AIRCRAFT) as u16;
    [armed.div_ceil(2), armed / 2, armed.div_ceil(4).min(6)]
}

/// The most armed aircraft a side begins with. What these cost is in PLAN.md
/// § Aircraft; more were not measured.
const MOST_AIRCRAFT: u32 = 100;

/// The Mesas' package name.
const MESAS: &str = "skirmish-mesas";

/// `--battle`: the bases (world metres, allyteam 0's first) on the Mesas, on
/// one bank of the river and 3.1 km apart, so two discs of 10,000 units (708 m
/// in radius) start about 1.7 km apart with dry, open ground between them.
/// Cliffs take 0.4% and 1.8% of the discs' ground.
const BATTLE_BASES: [[f32; 2]; 2] = [[1604.0, 2084.0], [4676.0, 2084.0]];
/// `--battle`'s camera (`--camera X,Z,DIST,YAW,PITCH`): over the middle,
/// both bases in view.
const BATTLE_CAMERA: [f32; 5] = [3140.0, 2084.0, 3600.0, 0.0, 0.95];

/// The Straits' package name.
const STRAITS: &str = "skirmish-straits";

/// `--battle` on the Straits: the bases on facing coasts, 3.3 km apart, at the
/// two ends of the south-western bar, by which the armies get to each other.
/// Both have deep water within 800 m, on the same side of the bar (ships do not
/// pass it). At least 95% of a disc of 10,000's ground is dry and open.
const STRAITS_BASES: [[f32; 2]; 2] = [[1198.0, 2612.0], [3532.0, 4946.0]];
/// `--battle`'s camera there: over the bar and the water by it, both bases in view.
const STRAITS_CAMERA: [f32; 5] = [2365.0, 3779.0, 3600.0, -0.785, 0.95];

/// `--battle`'s bases and camera on the map named `map`; `None`: none are laid
/// out there, and it starts at the map's own points. (Skirmish's menu module
/// offers the battle on the same maps.)
fn battle_on(map: &str) -> Option<([[f32; 2]; 2], [f32; 5])> {
    match map {
        MESAS => Some((BATTLE_BASES, BATTLE_CAMERA)),
        STRAITS => Some((STRAITS_BASES, STRAITS_CAMERA)),
        _ => None,
    }
}

/// `--battle2`: the bases on the Mesas, a half turn of each other, with the
/// river between them and its causeway (80 m wide) in the middle. The discs
/// of 10,000 start about 2.8 km apart. Cliffs take 5% of their ground for the
/// heavy units, and 0.06% of it is a mesa top they cannot leave (with the
/// bases nearer, 3.4%: 2% of the units never moved). The fords are 2 km to
/// either side.
const BRIDGE_BASES: [[f32; 2]; 2] = [[2308.0, 2996.0], [5884.0, 5196.0]];
/// `--battle2`'s camera: over the causeway's middle, both bases in view.
const BRIDGE_CAMERA: [f32; 5] = [4096.0, 4096.0, 4200.0, -0.55, 0.95];

/// The skirmish looks' models: the `Look.class` of each def
/// (`content/defs/units.json`) and, for the units, its `Layers.model` (the
/// buildings have none: nothing poses them). Enemies' looks are the own
/// ones plus [`OWN_LOOKS`] (with an observer).
const LOOK_MODELS: [(&str, u32); 24] = [
    ("station", 0),
    ("leela", 1),
    ("mike", 2),
    ("george", 3),
    ("stan", 4),
    ("alien", 5),
    ("orc", 6),
    ("frog", 7),
    ("demon", 8),
    ("altar", 9),
    ("jet", 10),
    ("gunship", 11),
    ("dragon", 12),
    ("drake", 13),
    ("drone", 14),
    ("imp", 15),
    ("shipyard", 16),
    ("battleship", 17),
    ("submarine", 18),
    ("crawler", 19),
    ("wharf", 20),
    ("galleon", 21),
    ("shark", 22),
    ("crab", 23),
];
const OWN_LOOKS: u32 = sim::SKIRMISH_LOOKS.len() as u32;

/// The observer's vision feed: the sim publishes the observer's frames and
/// the renderer shades by them, so both sides of the hand-off share one
/// `Arc`. Without an observer, none (everything is drawn).
fn observer_vision(s: &sim::SimOptions) -> Option<Arc<VisionFeed>> {
    s.observer.map(|_| Arc::new(VisionFeed::new(s.vision_grid())))
}

/// The sim for this map, if it has units.
fn sim_options(o: &Options) -> Result<Option<sim::SimOptions>> {
    match o.units {
        0 => Ok(None),
        units => sim_options_for(o, units),
    }
}

/// [`sim_options`] for `units` a side.
fn sim_options_for(o: &Options, units: u32) -> Result<Option<sim::SimOptions>> {
    let Some((terrain, _)) = &o.loaded_map else {
        return Ok(None);
    };
    Ok(Some(sim::SimOptions {
        map: Map::Loaded,
        map_cells: [terrain.geom.cells_x, terrain.geom.cells_y],
        units,
        workers: o.workers,
        quake: o.quake,
        teams: o.teams,
        observer: o.observer,
        own_bot: o.own_bot,
        game: o.game.clone(),
        mounts: mounts(o)?,
        param: o.param,
        param2: o.param2,
        wasm: o.wasm.clone(),
        loaded_map: o.loaded_map.clone(),
        terrain: None,
        starts: o.starts.clone(),
        models: o.models.clone(),
        own_models: o.own_models,
        channels: Default::default(),
        load: o.load.clone(),
        saves: Default::default(),
    }))
}

/// The packages' mounts, shared, and `--content` on top.
fn mounts(o: &Options) -> Result<ae_vfs::Vfs> {
    let mut vfs = o.mounts.clone();
    if let Some(dir) = &o.content {
        vfs.mount(dir)?;
    }
    Ok(vfs)
}

/// The content's files for the client module (`ae_content`): the
/// mounts and `--content`, in the sim's order; Skirmish's own content when
/// neither is given (a scene with no units still has the game's effects);
/// `None` without content.
fn content_reader(o: &Options) -> Result<Option<ae_store::channel::Content>> {
    Ok(content_files(o)?.map(|vfs| {
        let files = vfs.clone();
        ae_store::channel::Content {
            read: Arc::new(move |path| vfs.read(path).ok()),
            list: Arc::new(move |dir| files.under(dir).unwrap_or_default()),
        }
    }))
}

/// Skirmish's content in the source tree (the checkout, or the SDK).
fn skirmish_content() -> std::path::PathBuf {
    ae_sim::build::repo_root().join("games/skirmish/content")
}

/// [`skirmish_content`], mounted.
#[cfg(test)]
fn skirmish_mounts() -> ae_vfs::Vfs {
    let mut vfs = ae_vfs::Vfs::new();
    vfs.mount(skirmish_content()).expect("Skirmish's content");
    vfs
}

/// Play on `--map`'s map, or, for a game whose packages bring none, on the
/// client's own: the Mesas of the source tree (the checkout, or the SDK).
/// Returns the manifests of its package and of those that one depends on.
fn load_own_map(o: &mut Options, tileset_given: bool) -> Result<Vec<ae_vfs::Manifest>> {
    let package = match &o.map {
        Some(map) => maps::find(o, map)?,
        None => {
            let dir = ae_sim::build::repo_root().join("games/skirmish/maps/mesas");
            anyhow::ensure!(
                dir.is_dir(),
                "no map to play on: name one (--package mesas.aemap, as the scripts beside ae-client do)"
            );
            ae_vfs::Package::open(&dir)?
        }
    };
    anyhow::ensure!(
        package.manifest.kind == "map",
        "{} is a {}, no map",
        package.manifest.name,
        package.manifest.kind
    );
    let packages = ae_vfs::with_dependencies(&o.package_dirs, &ae_sim::build::engine_packages(), package)?;
    // The tileset it names is in Skirmish's content, not in a test guest's.
    let tileset_given = tileset_given || o.game != "skirmish";
    let mut vfs = ae_vfs::Vfs::new();
    vfs.mount_packages(&packages);
    load_map(o, &vfs, tileset_given)?;
    o.mounts.mount_packages(&packages);
    Ok(packages.into_iter().map(|p| p.manifest).collect())
}

/// Play on the map package in `vfs`, drawn with the tileset it names unless
/// `--tileset` named one.
fn load_map(o: &mut Options, vfs: &ae_vfs::Vfs, tileset_given: bool) -> Result<()> {
    let map = ae_map::GameMap::load(vfs)?;
    o.loaded_map = Some((Arc::new(map.to_terrain()), map.info.starts.clone()));
    o.water_look = map.info.water;
    o.tint = None;
    if vfs.exists(ae_map::TINT_KTX2) {
        let image = ae_render::scene::ground::load_tint(&vfs.read(ae_map::TINT_KTX2)?).context(ae_map::TINT_KTX2)?;
        eprintln!(
            "the map's own colours: {}x{}, {:.1} MB with mips",
            image.width,
            image.height,
            image.levels.iter().map(Vec::len).sum::<usize>() as f64 / (1 << 20) as f64
        );
        o.tint = Some(Arc::new(image));
    }
    o.materials = map.info.materials;
    if !tileset_given && let Some(name) = map.info.tileset {
        o.tileset = Some(name);
        o.tileset_of_map = true;
    }
    Ok(())
}

/// The files [`content_reader`] reads.
fn content_files(o: &Options) -> Result<Option<ae_vfs::Vfs>> {
    let mut vfs = mounts(o)?;
    if vfs.is_empty() && o.game == "skirmish" {
        vfs.mount(skirmish_content())?;
    }
    Ok((!vfs.is_empty()).then_some(vfs))
}

/// The units for the renderer: the render world the sim streams into
/// (`link`), the classes, each class's model and the rig and model id it
/// is posed by.
fn units_setup(s: &sim::SimOptions, link: Arc<RenderLink>, min_pixels: f32) -> Result<UnitsSetup> {
    let mut classes = s.classes();
    if let Some(c) = s
        .models
        .iter()
        .filter_map(|m| m.class)
        .find(|&c| c as usize >= classes.len())
    {
        bail!(
            "--model {c}=...: there are {} unit classes (0 to {})",
            classes.len(),
            classes.len() - 1
        );
    }
    // With an observer the classes end with the blips'.
    let blip = s.observer.map(|_| classes.len() - 1);
    let mut models = models::per_class(&s.models, classes.len(), blip);
    // Each class's model by name; the module poses a unit whose `Layers`
    // names that model (its clips through the `ae_model` imports).
    let names = models::names_per_class(&s.models, classes.len(), blip);
    let still = add_still(s, &mut classes, &mut models)?;
    Ok(UnitsSetup {
        still,
        world: link,
        looks: s.own_classes().len() as u32,
        posed: names
            .iter()
            .map(|name| name.as_deref().map(ae_sdk::anim::model_id))
            .collect(),
        capacity: s.unit_capacity(),
        classes,
        min_pixels,
        tick_hz: (1.0 / ae_nav::math::TICK_SECONDS).round() as u32,
        models,
    })
}

/// The most wrecks of units drawn at once, of all models together.
const WRECK_ROWS: u32 = 2048;

/// The most shots in flight drawn as models at once, of all models together
/// (a battle of 10,000 a side has some 400 rockets up).
const SHOT_ROWS: u32 = 2048;
/// [`Still::group`] of theirs.
const SHOT: &str = "shot";

/// What the side's colour burns to on a wreck (linear): its paint is a light
/// grey in the texture (`ae.class_colour`; the props have none).
const BURNT: [f32; 3] = [0.12; 3];

/// What stands still, as classes after the units': a class and a model for
/// each kind of the map's props, then for each of its decor; then, by name,
/// those for what is left of a prop of each of those kinds
/// (`models/props/wrecks/<kind>`, and `<kind>_broken` for a large rock's first
/// end), where the content has them, and for each
/// wreck of a unit (`models/wrecks/<name>`, which `Wreck::model` names); last
/// those of shots in flight (`models/shots/<name>`, which `effects.json`'s
/// `shots` name), which the module moves.
fn add_still(
    s: &sim::SimOptions,
    classes: &mut Vec<UnitClass>,
    models: &mut Vec<Option<Arc<ae_model::Model>>>,
) -> Result<Vec<Still>> {
    use ae_map::props::{DECOR_JSON, PROPS_JSON, Props};
    let vfs = &s.mounts;
    let extent = (s.map_cells).map(|n| n as f32 * ae_nav::service::NavConfig::default().cell_size);
    let mut still = Vec::new();
    let mut add = |file: String, as_: Still| -> Result<()> {
        let mut model = ae_model::Model::from_bytes(&vfs.read(&file)?).with_context(|| file.clone())?;
        // A wreck's textures are those of the model it was.
        (model.fetch_textures(|f| vfs.read(f))).with_context(|| file.clone())?;
        // A shot is drawn in its model's own metres, not fitted to a body.
        if as_.group == SHOT {
            model.footprint = Some(1.0);
        }
        models.resize(classes.len(), None);
        classes.push(UnitClass {
            color: BURNT,
            gamut: ae_render::colorspace::Gamut::Bt709,
            floats: false,
        });
        models.push(Some(Arc::new(model)));
        still.push(as_);
        Ok(())
    };
    let mut wrecks = Vec::new();
    for (list, folder) in [(PROPS_JSON, "models/props"), (DECOR_JSON, "client/decor")] {
        let Some(props) = Props::load(vfs, list, extent)? else {
            continue;
        };
        let file = |kind: &String| format!("{folder}/{kind}.aemodel");
        // A test guest on the game's map has none of the game's models.
        if !props.kinds.iter().any(|k| vfs.exists(&file(k))) {
            eprintln!("the map's {list} is not drawn: the content has no models for it");
            break;
        }
        for (kind, rows) in props.kinds.iter().zip(props.counts()) {
            add(file(kind), rows.into())?;
            for left in [kind.clone(), format!("{kind}_broken")] {
                let wreck = format!("models/props/wrecks/{left}.aemodel");
                if list == PROPS_JSON && vfs.exists(&wreck) {
                    let name = ae_abi::name_id(&left);
                    wrecks.push((wreck, Still { rows, name, group: "" }));
                }
            }
        }
    }
    for file in vfs.list("models/wrecks", "aemodel")? {
        let name = file.trim_start_matches("models/wrecks/").trim_end_matches(".aemodel");
        let name = ae_abi::name_id(name);
        anyhow::ensure!(
            wrecks.iter().all(|w| w.1.name != name),
            "{file}: a prop's wreck has its name"
        );
        let rows = WRECK_ROWS;
        wrecks.push((file, Still { rows, name, group: "" }));
    }
    for file in vfs.list("models/shots", "aemodel")? {
        let name = file.trim_start_matches("models/shots/").trim_end_matches(".aemodel");
        let name = ae_abi::name_id(name);
        let rows = SHOT_ROWS;
        wrecks.push((
            file,
            Still {
                rows,
                name,
                group: SHOT,
            },
        ));
    }
    for (file, as_) in wrecks {
        add(file, as_)?;
    }
    Ok(still)
}

/// The render source of the nav terrain's ground (bed under water), with
/// world heights in metres, and its water surface.
fn nav_source(terrain: &Terrain) -> TerrainSource {
    let water = (terrain.water_level() != NO_WATER).then_some(terrain.water_level() as f32 * 0.1);
    let ground = Arc::new(ground::VersionGround(Arc::clone(&terrain.ground)));
    TerrainSource::cells(ground, terrain.geom.cell_size, None, water)
}

/// The map's terrain for render, and the nav terrain it shows: the sim's
/// start terrain too ([`sim::SimOptions::terrain`]).
fn terrain_source(o: &Options) -> Result<(TerrainSource, Arc<Terrain>)> {
    let (terrain, _) = o.loaded_map.as_ref().context("no map")?;
    let mut source = nav_source(terrain);
    source.info.sun_angle = o.sun_angle.to_radians();
    let info = &source.info;
    eprintln!(
        "terrain {}x{} cells, heights {:.0}..{:.0} m{}",
        info.cells.0,
        info.cells.1,
        info.height_offset,
        info.height_offset + info.height_scale,
        info.water_level
            .map(|w| format!(", water at {w:.0} m"))
            .unwrap_or_default(),
    );
    Ok((source, Arc::clone(terrain)))
}

/// The tileset the map names or `--tileset` does, from the content's
/// `tilesets/`.
fn tileset(o: &Options) -> Result<Option<Arc<Tileset>>> {
    let Some(name) = &o.tileset else { return Ok(None) };
    let started = Instant::now();
    let root = format!("tilesets/{name}");
    let vfs = content_files(o)?
        .filter(|vfs| vfs.exists(&format!("{root}/{}", tileset::FILE)))
        .with_context(|| format!("no tileset {name:?}: the content has no {root}/{}", tileset::FILE))?;
    let t =
        tileset::load_with(&|file| vfs.read(&format!("{root}/{file}"))).with_context(|| format!("tileset {name}"))?;
    let (t, missing) = t.for_map(&o.materials);
    if !missing.is_empty() {
        anyhow::ensure!(
            !o.tileset_of_map,
            "the map's tileset {} has no material {missing:?}",
            t.name
        );
        eprintln!(
            "tileset {}: no material {missing:?} of the map's, drawn as its first",
            t.name
        );
    }
    eprintln!(
        "tileset {}: {} layers of {}², {:.1} MB with mips, ready in {:.2} s",
        t.name,
        t.layers.len(),
        t.size,
        t.bytes() as f64 / (1 << 20) as f64,
        started.elapsed().as_secs_f32()
    );
    Ok(Some(Arc::new(t)))
}

/// Most scorch marks at once.
const DECALS: u32 = 1024;

/// A game's scars in its content (Skirmish's are Recoil's).
const SCARS: &str = "decals/scars";

/// The generated atlas at 512² with the scars in `vfs`'s directory `dir`
/// (empty: its root; not the directories under it) added, and the
/// scars' layers, blended as Recoil blends explosion scars (modulate).
/// Pair each colour map with its `_mat.tga` surface, or a legacy
/// `_normal.tga` with detected green handedness.
fn recoil_scars(
    vfs: &ae_vfs::Vfs,
    dir: &str,
) -> Result<(ae_render::decals::DecalAtlas, Vec<(u32, ae_render::decals::Blend)>)> {
    use ae_render::decals::{Blend, default_atlas, normal_green_up, read_tga};
    let at = |name: &str| {
        if dir.is_empty() {
            name.to_string()
        } else {
            format!("{dir}/{name}")
        }
    };
    let read = |name: &str| -> Result<ae_render::decals::Image> {
        read_tga(&vfs.read(&at(name))?).map_err(|e| anyhow::anyhow!("{}: {e}", at(name)))
    };
    let mut names: Vec<String> = vfs
        .list(dir, "tga")?
        .iter()
        .filter_map(|p| p.strip_prefix(&at("")))
        .filter(|n| !n.contains('/') && !n.ends_with("_mat.tga") && !n.ends_with("_normal.tga"))
        .map(str::to_string)
        .collect();
    names.sort();
    if names.is_empty() {
        bail!("no scar colour maps (*.tga with a matching *_mat.tga or *_normal.tga)");
    }
    let mut atlas = default_atlas(512);
    let mut scars = Vec::new();
    for name in &names {
        let stem = name.strip_suffix(".tga").unwrap_or(name);
        let colour = read(name)?;
        let material_name = format!("{stem}_mat.tga");
        let layer = if vfs.exists(&at(&material_name)) {
            atlas.add_material_layer(&colour, &read(&material_name)?)
        } else {
            let normal = read(&format!("{stem}_normal.tga"))?;
            atlas.add_layer(&colour, Some((&normal, normal_green_up(&colour, &normal))))
        }
        .map_err(anyhow::Error::msg)?;
        scars.push((layer, Blend::Modulate));
    }
    Ok((atlas, scars))
}

/// The map's water look as the renderer takes it: `ae_render` does not depend
/// on `ae_map`, so the client converts field by field. No look (a generated
/// map, or an archive from before M16) is [`WaterParams::default`].
fn water_params(look: Option<ae_map::WaterLook>) -> ae_render::water::WaterParams {
    let Some(look) = look else {
        return ae_render::water::WaterParams::default();
    };
    ae_render::water::WaterParams {
        absorption: look.absorption,
        shallow: look.shallow,
        deep: look.deep,
        wind: look.wind,
        wind_speed: look.wind_speed,
        swell_amplitude: look.swell_amplitude,
        swell_length: look.swell_length,
        foam: look.foam,
        caustics: look.caustics,
        sub_tint: look.sub_tint,
        sub_keep: look.sub_keep,
        sub_tint_max: look.sub_tint_max,
        outline: look.outline,
    }
}

/// The game's client module (its HUD and scene): `--client-module` (an in-repo `client/NAME`,
/// or a `.wasm` file), else the game package's (its manifest's
/// `client_module`), else the checkout's `client/<game>` as it was last built.
/// With the name a watcher finds its file by (`None`: the package's bytes).
fn client_module(o: &Options) -> Result<(Option<String>, Vec<u8>)> {
    if let Some(name) = &o.client_module {
        return Ok((Some(name.clone()), ae_render::module::built(name)?));
    }
    if let Some(bytes) = &o.package_client {
        return Ok((None, bytes.as_ref().clone()));
    }
    let wasm = ae_render::module::built(&o.game).with_context(|| {
        format!(
            "the game's client module (client/{}; --client-module names another)",
            o.game
        )
    })?;
    Ok((Some(o.game.clone()), wasm))
}

/// The menu module a game package declares.
fn package_menu(game: &ae_vfs::Package) -> Result<Option<menu::From>> {
    let Some(entry) = &game.manifest.menu_module else {
        return Ok(None);
    };
    let mut vfs = ae_vfs::Vfs::new();
    vfs.mount_packages(std::slice::from_ref(game));
    Ok(Some(menu::From::Bytes(Arc::new(vfs.read(entry)?.into()))))
}

/// `game`'s menu: `--menu-module`'s, else its package's, else, for a game that
/// is no package, the checkout's `client/<game>_menu`.
fn menu_from(o: &Options, game: &str, package: Option<menu::From>, is_package: bool) -> Option<menu::From> {
    if let Some(name) = &o.menu_module {
        return Some(menu::From::Built(name.clone()));
    }
    let own = format!("{game}_menu");
    let source = !is_package && ae_render::module::module_dir(&own).join("Cargo.toml").is_file();
    package.or_else(|| source.then_some(menu::From::Built(own)))
}

/// The game among the packages given, if one is.
fn game_package(o: &Options) -> Result<Option<ae_vfs::Package>> {
    if o.packages.is_empty() {
        return Ok(None);
    }
    let packages = ae_vfs::resolve_specs(&o.package_dirs, &ae_sim::build::engine_packages(), &o.packages)?;
    Ok(packages.into_iter().rev().find(|p| p.manifest.kind == "game"))
}

/// The game's name, nothing loaded.
fn game_name(o: &Options) -> Result<String> {
    Ok(game_package(o)?.map_or_else(|| o.game.clone(), |game| game.manifest.name))
}

/// The game's documents, its menu and its name, for the start menu: found
/// without loading the game's content or its map.
fn start_menu_of(o: &Options) -> Result<(hud::Source, menu::From, String, menu::ClientModule)> {
    let mut game = game_package(o)?;
    let packed = game.is_some();
    if let (None, Some(content)) = (&game, &o.content)
        && std::path::Path::new(content).join(ae_vfs::MANIFEST).is_file()
    {
        game = Some(ae_vfs::Package::open(content)?).filter(|g| g.manifest.kind == "game" && g.manifest.name == o.game);
    }
    let name = game.as_ref().map_or(&o.game, |g| &g.manifest.name);
    let package = game.as_ref().map(package_menu).transpose()?.flatten();
    let ui = (game.as_ref().and_then(hud::Source::from_game))
        .or_else(|| hud::Source::from_source_game(name).filter(|_| !packed));
    let menu = ui.zip(menu_from(o, name, package, packed));
    let mut of = Options {
        game: name.clone(),
        client_module: o.client_module.clone(),
        ..Options::default()
    };
    if let Some((game, entry)) = game
        .as_ref()
        .and_then(|g| Some((g, g.manifest.client_module.as_ref()?)))
    {
        let mut vfs = ae_vfs::Vfs::new();
        vfs.mount_packages(std::slice::from_ref(game));
        of.package_client = Some(Arc::new(vfs.read(entry)?.into()));
    }
    if let Some((_, from)) = &menu {
        modules::check(&of, Some(from), !packed && o.units > 0)?;
    }
    let module: menu::ClientModule = Box::new(move || Ok(client_module(&of)?.1));
    menu.map(|(ui, from)| (ui, from, name.clone(), module))
        .with_context(|| {
            format!("--menu: the game {name} has no menu (client/{name}_menu, or its package's `menu_module`)")
        })
}

/// What the window's title calls the client module.
fn module_label(o: &Options) -> String {
    match (&o.client_module, &o.package_client) {
        (Some(name), _) => name.clone(),
        (None, Some(_)) => format!("{} (package)", o.game),
        (None, None) => o.game.clone(),
    }
}

/// Resize, minimize, restore on a fixed schedule (seconds after start).
fn exercise(window: &mut SdlWindow, started: Instant, step: &mut usize) {
    const STEPS: [f32; 6] = [0.8, 1.6, 2.4, 3.0, 3.6, 4.2];
    let at = STEPS[*step % STEPS.len()];
    let cycle = (*step / STEPS.len()) as f32 * 4.8;
    if started.elapsed().as_secs_f32() < cycle + at {
        return;
    }
    match *step % STEPS.len() {
        0 => window.set_size(800, 600),
        1 => window.set_size(1600, 900),
        2 => window.minimize(),
        3 => window.restore(),
        4 => window.set_size(640, 360),
        _ => window.set_size(1280, 720),
    }
    *step += 1;
}

/// How close to the window's edge the cursor pans the camera, pixels.
const EDGE_PAN: f32 = 3.0;

/// `held` with the pan of a cursor at the window's edge (`cursor` as the
/// window's fractions, `None` off the window; `(w, h)` the drawable size)
/// added: the camera moves toward the edge it is on.
fn edge_pan(mut held: HeldKeys, cursor: Option<(f32, f32)>, (w, h): (u32, u32)) -> HeldKeys {
    let Some((x, y)) = cursor else {
        return held;
    };
    let (mx, my) = (EDGE_PAN / w.max(1) as f32, EDGE_PAN / h.max(1) as f32);
    held.left |= x <= mx;
    held.right |= x >= 1.0 - mx;
    held.forward |= y <= my;
    held.back |= y >= 1.0 - my;
    held
}

/// Camera and switches from this frame's input.
/// The camera and the view's toggles from the world's share of a frame's
/// input (`held`: the movement keys held, none while typing; `(pw, ph)`:
/// the drawable size).
#[allow(clippy::too_many_arguments)]
fn steer(
    held: HeldKeys,
    (pw, ph): (u32, u32),
    events: &ae_render::window::WindowEvents,
    view: &mut TerrainView,
    source: &TerrainSource,
    dt: f32,
    sim_speed: &sim::SimSpeed,
    water_volume: bool,
    zoom: &mut Zoom,
) {
    view.underwater_camera = water_volume && source.info.water_level.is_some();
    let was = (view.camera.pitch, view.camera.distance);
    let camera = &mut view.camera;
    let speed = camera.distance * if held.fast { 2.5 } else { 0.9 } * dt;
    let (forward, right) = camera.ground_axes();
    let mut pan = Vec2::ZERO;
    pan += forward * (held.forward as i32 - held.back as i32) as f32;
    pan += right * (held.right as i32 - held.left as i32) as f32;
    let (w, h) = source.info.extent();
    let turn = (held.orbit_right as i32 - held.orbit_left as i32) as f32 * 1.5;
    let from = camera.target;
    camera.target = (from + pan * speed).clamp(Vec2::ZERO, Vec2::new(w, h));
    // Where the held keys take the camera, a second (nowhere at the edge).
    let heading = ((camera.target - from) / dt.max(1e-6), turn);
    camera.yaw += turn * dt - events.drag.0 * 0.005;
    let min_pitch = if water_volume && source.info.water_level.is_some() {
        -1.5
    } else {
        0.08
    };
    camera.pitch =
        (camera.pitch + (held.tilt_up as i32 - held.tilt_down as i32) as f32 * 1.0 * dt + events.drag.1 * 0.004)
            .clamp(min_pitch, 1.5);
    // Page Up/Down move the orbit point off the ground (into the air, or up
    // through the water from the seabed); Home follows the ground again.
    let climb_rate = (camera.distance * 0.25).clamp(4.0, 200.0) * if held.fast { 2.5 } else { 1.0 };
    let climb = (held.raise as i32 - held.lower as i32) as f32 * climb_rate * dt;
    let ground = source.height_at(camera.target);
    view.camera_focus = if held.ground {
        None
    } else {
        orbit_height(view.camera_focus, ground, climb)
    };
    let submerged = water_volume
        && source
            .info
            .water_level
            .is_some_and(|level| view.camera_focus.unwrap_or(ground) < level);
    let min = zoom.closest.unwrap_or_else(|| min_zoom(submerged));
    camera.distance = zoom.step(camera.distance, events.wheel, dt, (min, w.max(h) * 2.0));
    // Closer than the closest: looking down, the wheel goes on by lowering
    // a raised orbit point to the ground. Looking up it would only move
    // away from what the camera shows.
    if view.camera_focus.is_none() || camera.pitch <= 0.0 {
        zoom.stop_sinking();
    }
    let sink = zoom.sink(dt);
    view.camera_focus = sunk(view.camera_focus, ground, min, sink);
    view.pivot = Some(zoom.pivot.step(view.camera_focus, ground, dt));
    view.rise = zoom.rise.step(view, source, was, dt);
    view.rise = zoom.climb.step(view, source, heading, dt);
    if events.pressed & (keys::PLUS | keys::MINUS) != 0 {
        if events.pressed & keys::PLUS != 0 {
            sim_speed.faster();
        }
        if events.pressed & keys::MINUS != 0 {
            sim_speed.slower();
        }
        let whose = if sim_speed.is_fixed() {
            ": the relay sets it"
        } else {
            ""
        };
        println!("sim speed {}{whose}", sim_speed.label());
    }
    if events.pressed & keys::LBRACKET != 0 {
        view.tau = (view.tau / 1.5).max(0.25);
        println!("terrain error target {:.2} px", view.tau);
    }
    if events.pressed & keys::RBRACKET != 0 {
        view.tau = (view.tau * 1.5).min(64.0);
        println!("terrain error target {:.2} px", view.tau);
    }
    if events.pressed & keys::T != 0 {
        view.wireframe = if view.wireframe == Wireframe::Off {
            Wireframe::Triangles
        } else {
            Wireframe::Off
        };
    }
    if events.pressed & keys::L != 0 {
        view.lod_colors = !view.lod_colors;
    }
    if events.pressed & keys::G != 0 {
        view.fog = !view.fog;
    }
    if events.pressed & keys::F6 != 0 {
        view.decal_relief.mode = view.decal_relief.mode.next();
        println!("decal relief {:?}", view.decal_relief.mode);
    }
    if events.pressed & keys::F7 != 0 {
        view.decal_debug = view.decal_debug.next();
        println!("decal debug {:?}", view.decal_debug);
    }
    if events.pressed & keys::F9 != 0 {
        view.decal_relief.overlap_mode = match view.decal_relief.overlap_mode {
            DecalParallaxOverlapMode::NormalMappingFallback => DecalParallaxOverlapMode::DominantDecal,
            DecalParallaxOverlapMode::DominantDecal => DecalParallaxOverlapMode::IndependentExperimental,
            DecalParallaxOverlapMode::IndependentExperimental => DecalParallaxOverlapMode::NormalMappingFallback,
        };
        println!("RCSM overlap {:?}", view.decal_relief.overlap_mode);
    }
    if events.pressed & keys::C != 0 {
        view.frozen = match view.frozen {
            Some(_) => None,
            None => Some(view.lod_view(source, pw.max(1), ph.max(1))),
        };
    }
    if events.pressed & keys::N != 0 {
        view.module_flags ^= 1;
    }
    if events.pressed & keys::M != 0 {
        view.tileset = !view.tileset;
    }
    if events.pressed & keys::B != 0 {
        view.weights = !view.weights;
    }
    if events.pressed & keys::O != 0 {
        view.water = !view.water;
    }
    if events.pressed & keys::H != 0 {
        view.shadows = !view.shadows;
    }
    if events.pressed & keys::Z != 0 {
        view.bloom = !view.bloom;
        println!("bloom {}", if view.bloom { "on" } else { "off" });
    }
    if events.pressed & keys::P != 0 {
        let c = &view.camera;
        // The distance and the orbit point the wheel's glide ends at: the
        // line places the camera where it settles.
        let focus = sunk(view.camera_focus, ground, min, zoom.over);
        let focus = focus.map_or_else(String::new, |y| format!(",{y:.2}"));
        println!(
            "--camera {:.0},{:.0},{:.0},{:.3},{:.3}{focus}  (error target {:.2} px)",
            c.target.x,
            c.target.y,
            zoom.settled(c.distance),
            c.yaw,
            c.pitch,
            view.tau
        );
    }
}

/// The render scale and sharpening `--render-scale` and `--sharpen` ask
/// for, checked (`None`: native, unsharpened).
fn scaling(o: &Options) -> Result<Option<ae_render::scaling::Scaling>> {
    let s = ae_render::scaling::Scaling::new(o.render_scale, o.sharpen).context("--render-scale / --sharpen")?;
    Ok(s.active().then_some(s))
}

/// The wheel's zoom. Each notch scales the distance the wheel aims at by
/// 0.88, and the camera's distance glides there: its logarithm closes on
/// the aim's exponentially, by a factor e every [`Zoom::EASE`] seconds of
/// frame time, so the glide is the same at any frame rate and notches turned
/// during a glide add up. A notch (0.18 of an octave) at once would be more
/// than the finest shadow cascades' fade (a tenth of an octave,
/// `client/skirmish/src/shadows.rs`), so every shadow's texel size could
/// switch in one frame. A distance set by anything else (`--camera`, the
/// test rigs) is taken as it is: the aim snaps to it. Notches in past the
/// closest distance lower a raised orbit point instead ([`Zoom::sink`],
/// [`sunk`]), with the same glide.
#[derive(Clone, Copy, Debug, Default)]
pub struct Zoom {
    /// The distance the wheel aims at.
    aim: f32,
    /// The distance this zoom last gave the camera (`None` before the first
    /// frame).
    set: Option<f32>,
    /// The notches turned in past the closest distance and not yet glided,
    /// as the logarithm of their factor.
    over: f32,
    /// The closest it goes, in place of [`min_zoom`].
    closest: Option<f32>,
    rise: Rise,
    pivot: Pivot,
    climb: Climb,
}

/// A critically damped spring: a value that follows a goal without a jump in
/// it or in its speed.
#[derive(Clone, Copy, Debug, Default)]
struct Spring {
    at: f32,
    /// Per second.
    speed: f32,
}

impl Spring {
    /// The value `dt` seconds on towards `goal`: nine tenths of a step in
    /// 3.9 / `rate` seconds. The exact solution, the same at any frame rate.
    fn step(&mut self, goal: f32, rate: f32, dt: f32) -> f32 {
        let (off, decay) = (self.at - goal, (-rate * dt).exp());
        let pull = self.speed + rate * off;
        self.at = goal + (off + pull * dt) * decay;
        self.speed = (self.speed - rate * pull * dt) * decay;
        if (self.at - goal).abs() < 1e-3 && self.speed.abs() < 1e-2 {
            (self.at, self.speed) = (goal, 0.0);
        }
        self.at
    }
}

/// The height the camera looks at as it follows the ground
/// ([`TerrainView::pivot`]): a spring to the ground under the target, so a
/// pan over a cliff does not throw the camera up or down by the cliff's
/// height in a few frames. At rest it is on the ground.
#[derive(Clone, Copy, Debug, Default)]
struct Pivot(Option<Spring>);

impl Pivot {
    /// The spring's rate, 1/s: there in 0.8 s.
    const RATE: f32 = 5.0;

    /// The height `dt` seconds on, over `ground`; a fixed `focus` is taken as
    /// it is, and left from where it was.
    fn step(&mut self, focus: Option<f32>, ground: f32, dt: f32) -> f32 {
        let start = Spring {
            at: focus.unwrap_or(ground),
            speed: 0.0,
        };
        let spring = self.0.get_or_insert(start);
        match focus {
            Some(_) => *spring = start,
            None => _ = spring.step(ground, Self::RATE, dt),
        }
        spring.at
    }
}

/// The eye's climb, metres, for the ground a held pan or orbit is taking it
/// to: it starts [`Climb::AHEAD`] seconds before the eye is there, where the
/// ground under the eye alone lifts it in the frame it meets a cliff.
#[derive(Clone, Copy, Debug, Default)]
struct Climb(Spring);

impl Climb {
    /// How far ahead it looks, seconds; the climb is whole for the first
    /// [`Self::WHOLE`] and fades in over the rest.
    const AHEAD: f32 = 1.0;
    const WHOLE: f32 = 0.5;
    /// The spring's rate, 1/s.
    const RATE: f32 = 8.0;

    /// The rise ([`TerrainView::rise`]) of `view` with the climb in it, for a
    /// target moving `pan` metres and a yaw turning `turn` radians a second.
    fn step(&mut self, view: &TerrainView, source: &TerrainSource, (pan, turn): (Vec2, f32), dt: f32) -> f32 {
        let camera = view.resolved_camera(source);
        let across = camera.pitch.cos() * camera.distance;
        // The eye over the orbit point, without the ground under it.
        let up = (camera.pitch + view.rise).tan() * across;
        let mut goal = 0.0f32;
        let speed = pan.length() + turn.abs() * across;
        if speed > 0.0 {
            // A cell apart.
            let steps = (speed * Self::AHEAD / source.info.cell_size).ceil().clamp(1.0, 1024.0);
            for i in 0..=steps as u32 {
                let t = i as f32 / steps * Self::AHEAD;
                let (sin, cos) = (camera.yaw + turn * t).sin_cos();
                let at = camera.target + pan * t + Vec2::new(sin, cos) * across;
                let needed = source.height_at(at) + Camera::CLEARANCE - camera.ground - up;
                let fade = ((Self::AHEAD - t) / (Self::AHEAD - Self::WHOLE)).min(1.0);
                goal = goal.max(needed * fade);
            }
        }
        let climb = self.0.step(goal, Self::RATE, dt);
        if climb > 0.0 {
            (up + climb).atan2(across) - camera.pitch
        } else {
            view.rise
        }
    }
}

/// The camera's rise over its pitch for the hills around it
/// ([`TerrainView::rise`]). A zoom or a tilt takes
/// [`TerrainView::rise_ahead`] as it is, which changes gently with both.
/// What a pan or an orbit changes in it (a hill comes onto the ray at once)
/// glides in, closing by a factor e every [`Rise::EASE`] seconds.
#[derive(Clone, Copy, Debug, Default)]
struct Rise {
    /// The last frame's rise, before the glide (`None` before the first).
    last: Option<f32>,
    /// What is left to glide.
    left: f32,
}

impl Rise {
    const EASE: f32 = 0.25;

    /// The rise for `view`, `dt` seconds on; `was`: its pitch and distance
    /// in the last frame.
    fn step(&mut self, view: &TerrainView, source: &TerrainSource, was: (f32, f32), dt: f32) -> f32 {
        let now = view.rise_ahead(source);
        let mut moved = *view;
        (moved.camera.pitch, moved.camera.distance) = was;
        let moved = moved.rise_ahead(source);
        self.left = (self.left + self.last.unwrap_or(moved) - moved) * (-dt / Self::EASE).exp();
        self.last = Some(now);
        (now + self.left).max(0.0)
    }
}

impl Zoom {
    /// The glide's time constant, seconds.
    const EASE: f32 = 0.1;
    /// One wheel notch's factor on the distance.
    const NOTCH: f32 = 0.88;

    /// The camera's distance `dt` seconds on from `distance`, with `wheel`
    /// notches turned since (positive in), kept in `[min, max]`.
    fn step(&mut self, distance: f32, wheel: f32, dt: f32, (min, max): (f32, f32)) -> f32 {
        let mut distance = distance;
        if self.set != Some(distance) {
            distance = distance.clamp(min, max);
            self.aim = distance;
            self.over = 0.0;
        }
        let aim = self.aim * Self::NOTCH.powf(wheel);
        if wheel > 0.0 && aim < min {
            self.over += (min / aim).ln();
        } else if wheel < 0.0 {
            self.over = 0.0;
        }
        self.aim = aim.clamp(min, max);
        let left = (distance / self.aim).ln() * (-dt / Self::EASE).exp();
        // Within a hundredth of a percent: there.
        let next = if left.abs() < 1e-4 {
            self.aim
        } else {
            self.aim * left.exp()
        };
        self.set = Some(next);
        next
    }

    /// From `distance`, glide to `aim` (the next [`Self::step`]s).
    fn glide(&mut self, distance: f32, aim: f32) {
        (self.set, self.aim, self.over) = (Some(distance), aim, 0.0);
    }

    /// The part of the notches past the closest distance that glides in this
    /// frame, for [`sunk`].
    fn sink(&mut self, dt: f32) -> f32 {
        let left = self.over * (-dt / Self::EASE).exp();
        let left = if left < 1e-4 { 0.0 } else { left };
        std::mem::replace(&mut self.over, left) - left
    }

    /// Drop the notches past the closest distance: there is nothing to lower.
    fn stop_sinking(&mut self) {
        self.over = 0.0;
    }

    /// Where the camera at `distance` settles: the wheel's aim while it
    /// glides there, else `distance`.
    fn settled(&self, distance: f32) -> f32 {
        if self.set == Some(distance) { self.aim } else { distance }
    }
}

/// The closest the wheel brings the camera to its orbit point. Under water
/// (with the volume drawn) it goes on down to the seabed, where the eye's
/// clearance over the ground stops it; elsewhere the RTS limit holds.
fn min_zoom(submerged: bool) -> f32 {
    if submerged { 5.0 } else { 20.0 }
}

/// The orbit point's fixed height after climbing `climb` metres: `None`
/// follows the ground at `ground`; a fixed height never sinks below it.
fn orbit_height(focus: Option<f32>, ground: f32, climb: f32) -> Option<f32> {
    match focus {
        None if climb == 0.0 => None,
        focus => Some((focus.unwrap_or(ground) + climb).max(ground)),
    }
}

/// The orbit point's fixed height after the wheel zoomed in by `sink` (the
/// logarithm of the factor) past the closest distance `min`. The height over
/// the ground plus `min` shrinks by the factor, as the distance does in a
/// zoom, so the point reaches the ground after finitely many notches, and
/// then follows it (`None`).
fn sunk(focus: Option<f32>, ground: f32, min: f32, sink: f32) -> Option<f32> {
    if sink <= 0.0 {
        return focus;
    }
    let height = (focus? - ground + min) * (-sink).exp() - min;
    (height > 0.0).then_some(ground + height)
}

/// Apply `--camera`.
fn place_camera(view: &mut TerrainView, camera: Option<[f32; 5]>, focus: Option<f32>) {
    if let Some([x, z, distance, yaw, pitch]) = camera {
        view.camera.target = Vec2::new(x, z);
        view.camera.distance = distance;
        view.camera.yaw = yaw;
        view.camera.pitch = pitch;
        view.camera_focus = focus;
    }
}

/// The scene module's engine side for `o` (`readback`: a capture, whose
/// clocks step by frames): the view as the native app sets it up, the
/// ground, the shadows, the water, the particles, the decals' atlas and the
/// client's render options. The units and the fog of war are added by the
/// caller (a capture ticks the sim itself; the window runs its thread).
fn scene_inputs(source: Arc<TerrainSource>, o: &Options, readback: bool) -> Result<ae_render::scene::game::GameInputs> {
    use ae_render::scene::game::GameInputs;
    use ae_render::scene::ground::Ground;
    // The view: the defaults (every switch on), the weights' debug view,
    // the decals' relief and debug view (keys switch them later), the
    // camera.
    let mut view = TerrainView::new(&source);
    view.weights = o.weights;
    view.decal_relief = o.decal_relief;
    view.decal_debug = o.decal_debug;
    place_camera(&mut view, o.camera, o.camera_focus);
    let view = Arc::new(Mutex::new(view));
    let ground = Ground::new(source.clone(), tileset(o)?, o.shadows).with_tint(o.tint.clone());
    let mut inputs = GameInputs::new(ground, view, readback).with_working_space(o.working_space);
    if o.shadows {
        inputs = inputs.with_shadows();
    }
    if o.water {
        inputs = inputs.with_water(o.water_quality.tiers());
        // A map without its own look gets the prototype's sea: the
        // defaults are the M7 frame's (grey, milky water whose 48 m swell
        // the full tier's three trains cross into a lattice), and only the
        // refraction and full tiers read the look.
        inputs.water_params = Some(water_params(Some(
            o.water_look.unwrap_or_else(ae_map::WaterLook::prototype),
        )));
        inputs.reflection_scale = o.reflection_scale;
    }
    if o.particles {
        inputs = inputs.with_particles();
    }
    // The decals' atlas: Recoil's scars as master loaded them (or the
    // generated scorch mark); the module places the scars itself.
    if o.decals {
        let found = match o.scars.as_deref() {
            Some("generated") => None,
            Some(dir) => Some(
                ae_vfs::Vfs::new()
                    .mount_dir(dir)
                    .and_then(|vfs| recoil_scars(vfs, ""))
                    .with_context(|| format!("--scars {dir}")),
            ),
            // A game without scars of its own gets the generated mark.
            None => content_files(o)?
                .filter(|vfs| vfs.list(SCARS, "tga").is_ok_and(|l| !l.is_empty()))
                .map(|vfs| recoil_scars(&vfs, SCARS)),
        };
        let (atlas, scars) = match found {
            Some(Ok((atlas, scars))) => (Some(Arc::new(atlas)), scars),
            Some(Err(e)) => {
                eprintln!("scars: {e:#}; using the generated scorch mark");
                (None, Vec::new())
            }
            None => (None, Vec::new()),
        };
        inputs = inputs.with_decals(ae_render::scene::decals::Decals::new(atlas, scars, DECALS));
    }
    inputs.options = o.tone.settings();
    inputs.options += &format!("audio.listener={}\n", o.listener);
    if o.audio_debug {
        inputs.options += "audio.debug=1\n";
    }
    if let Some(dir) = &o.music {
        inputs.options += &format!("audio.music={dir}\n");
    }
    inputs.options += &format!("msaa={}\n", o.msaa.unwrap_or(MSAA));
    inputs.options += &format!("clouds.cover={}\n", o.clouds);
    inputs.options += &o.shadow_lod;
    // The module's own bursts and test lights (the engine gathers none).
    let blend = o.particle_blend;
    inputs.options += &format!(
        "particles.blend={blend}\nparticles.full={}\nparticles.checkerboard={}\nparticles.explode={}\nlights.scatter={}\nunits.lod_pixels={}\nunits.lod_budget={}\n",
        u8::from(o.particles_full),
        u8::from(o.particle_checkerboard),
        o.explode,
        o.lights,
        o.unit_lod_pixels,
        o.unit_lod_budget
    );
    inputs.options += &format!("bolts.show={}\n", o.bolts_show);
    let r = o.decal_relief;
    inputs.options += &format!(
        "decals.relief={}\ndecals.strength={}\ndecals.overlap={}\ndecals.steps={}\ndecals.refine={}\n\
         decals.min_pixels={}\ndecals.full_pixels={}\ndecals.min_dot={}\ndecals.adaptive={}\ndecals.debug={}\n",
        r.mode as u32,
        r.strength,
        r.overlap_mode as u32,
        r.max_cone_steps,
        r.max_refine_steps,
        r.min_parallax_pixels,
        r.full_parallax_pixels,
        r.min_view_normal_dot,
        u8::from(r.adaptive_quality),
        o.decal_debug as u32
    );
    inputs.options += &o.set;
    Ok(inputs)
}

/// A capture through the scene module: the ground, the units after
/// `--ticks` of the sim, the HUD, then the frame read back.
fn capture(source: Arc<TerrainSource>, nav: Arc<Terrain>, o: &Options, path: &str) -> Result<ExitCode> {
    use ae_render::device::GpuDevice;
    use ae_render::executor::ExecutorConfig;
    use ae_render::scene::{NoAssets, Output, OutputSpec, SceneApp, Tail};
    use ae_render::thread::{Headless, RenderApp, TargetInfo};
    let instance = Arc::new(GpuInstance::new(&[], None)?);
    let gpu = Arc::new(GpuDevice::new(instance.clone(), None)?);
    let mut inputs = scene_inputs(source.clone(), o, true)?;
    // The sim's units: ticked, its terrain edits (craters) applied as the
    // render thread applies them; streamed once the module has its render
    // world.
    // The HUD's view, which the capture's client step reads.
    let ui_view: Arc<Mutex<Option<sim::UiView>>> = Arc::default();
    let mut sim_note = String::new();
    let mut live = None;
    let channels = ae_store::channel::Channels::new();
    if let Some(mut s) = sim_options(o)? {
        s.channels = channels.clone();
        s.terrain = Some(nav.clone());
        let started = Instant::now();
        let ground = Arc::new(GroundOut::default());
        let link = s.render_link()?;
        let mut sim = sim::Sim::new(&s, Some(ground.clone()))?;
        if let Some(vision) = observer_vision(&s) {
            sim = sim.with_vision(vision.clone());
            inputs = inputs.with_vision(vision);
        }
        let built = started.elapsed();
        for _ in 0..o.ticks {
            sim.tick()?;
        }
        let ticked = started.elapsed() - built;
        // The ground version the ticks left, shown at once (the camera
        // reads it too), its edits as the render thread applies them.
        if let Some((version, rects)) = ground.take() {
            let mut shown = ground::Shown::new(source.clone(), Arc::clone(&nav.ground));
            if let Some((u, tiles)) = shown.show(version, &rects) {
                eprintln!(
                    "terrain version {}: {tiles} changed tiles, {} bytes to upload",
                    u.version,
                    u.bytes()
                );
                inputs.ground.edits.lock().unwrap().pending.push(u);
            }
        }
        *ui_view.lock().unwrap() = sim.ui_view();
        sim_note = format!(
            "; sim: tick {}, world {:.2} s, {:.2} ms/tick",
            o.ticks,
            built.as_secs_f32(),
            ticked.as_secs_f64() * 1e3 / o.ticks.max(1) as f64,
        );
        inputs = inputs.with_units(units_setup(&s, link.clone(), o.unit_min_pixels)?);
        live = Some((sim, link));
    } else if let Some(stage) = &o.stage {
        inputs = stage.set(inputs, &source, o)?;
    }
    let spec = OutputSpec {
        encoding: ae_render::encode::OutputEncoding::Sdr,
        levels: ae_render::encode::DisplayLevels::FLAT,
        working: o.working_space,
        gamut: ae_render::colorspace::Gamut::Bt709,
    };
    let (_, module) = client_module(o)?;
    settings::check_set(&module, &o.set)?;
    let view = inputs.view.clone();
    let mut app = SceneApp::new(
        module,
        Tail::new(Output::Readback, spec).with_scaling(scaling(o)?),
        Box::new(inputs),
        Box::new(NoAssets),
    )
    .with_content(content_reader(o)?, channels);
    let extent = ash::vk::Extent2D {
        width: o.capture_size.0,
        height: o.capture_size.1,
    };
    if let Some(source) = o.game_ui.clone() {
        let view = ui_view.clone();
        app = app.with_client(Box::new(move || {
            Ok(Box::new(play::Capture::new(&source, view)?) as Box<dyn ae_render::scene::ClientStep>)
        }));
    }
    let target = TargetInfo {
        extent,
        format: ash::vk::Format::R8G8B8A8_SRGB,
        color_space: ash::vk::ColorSpaceKHR::SRGB_NONLINEAR,
    };
    let config = ExecutorConfig {
        frames_in_flight: o.frames_in_flight,
        profile: true,
        record_threads: o.record_threads,
        ..ExecutorConfig::default()
    };
    // The module is loaded with its render world: the tick streamed into
    // it. `--capture-seconds`: the sim runs on, a stream every tick and two
    // frames per tick, the clocks pinned to the ticks.
    let mut headless = Headless::new(&gpu, &mut app, target, config)?;
    // `--gpu-profile`: per pass and per draw, as F8 in the window; the
    // table prints after the capture.
    let mut profile = o.gpu_profile.then(ae_render::profile::ProfileWindow::default);
    if profile.is_some() {
        headless.set_profile(ae_render::profile::ProfileLevel::Draws)?;
    }
    // Optional per-frame pass timings for offscreen comparisons
    // (`AE_GPU_FRAMES=<csv>` with `--gpu-profile`), written after capture.
    let csv = std::env::var_os("AE_GPU_FRAMES").filter(|_| o.gpu_profile);
    let mut rows = Vec::new();
    let mut collect = |headless: &mut Headless<_>| {
        if let Some(window) = profile.as_mut() {
            for frame in headless.take_gpu_detail() {
                if csv.is_some() {
                    rows.push(frame.passes.clone());
                }
                window.push(Instant::now(), frame);
            }
        }
    };
    if let Some((sim, link)) = live.as_mut() {
        let t = Instant::now();
        sim.stream(link, Duration::ZERO)?;
        sim_note += &format!(
            ", {} rows streamed in {:.3} ms",
            sim.streamed.rows,
            t.elapsed().as_secs_f64() * 1e3
        );
    }
    let executor = match o.capture_seconds {
        Some(seconds) => {
            const TICK: f32 = 1.0 / 30.0;
            view.lock().unwrap().time = Some(0.0);
            let (near, yaw) = {
                let camera = view.lock().unwrap().camera;
                (camera.distance, camera.yaw)
            };
            if let Some((_, dir, _)) = &o.capture_zoom {
                std::fs::create_dir_all(dir)?;
            }
            headless.frames(&mut app, o.capture_frames as usize)?;
            collect(&mut headless);
            for tick in 0..(seconds / TICK).round() as u32 {
                if let Some((sim, link)) = live.as_mut() {
                    sim.tick()?;
                    sim.stream(link, Duration::from_secs_f32(TICK))?;
                    *ui_view.lock().unwrap() = sim.ui_view();
                }
                for half in 0..2 {
                    let time = (tick as f32 + half as f32 * 0.5) * TICK;
                    view.lock().unwrap().time = Some(time);
                    // How far into the tick the units and shots are drawn.
                    if let Some((_, link)) = &live {
                        link.write(|w| w.hold_age(Some(Duration::from_secs_f32(half as f32 * 0.5 * TICK))));
                    }
                    if let Some((far, _, turn)) = &o.capture_zoom {
                        // Even in doublings, slowing at the ends.
                        let out = 0.5 - 0.5 * (std::f32::consts::TAU * time / seconds).cos();
                        let camera = &mut view.lock().unwrap().camera;
                        camera.distance = near * (far / near).powf(out);
                        camera.yaw = yaw + turn * time / seconds;
                    }
                    headless.frames(&mut app, 1)?;
                    collect(&mut headless);
                    if let Some((_, dir, _)) = &o.capture_zoom {
                        headless.wait()?;
                        let name = format!("{dir}/{:04}.ppm", tick * 2 + half);
                        write_ppm(&name, &app.readback().context("no readback")?, extent)?;
                    }
                }
            }
            headless.finish()?
        }
        None => {
            // Repeatable camera movement after warm-up. The simulation
            // stays frozen, like a normal single-image capture.
            let motion = std::env::var("AE_CAPTURE_MOTION").unwrap_or_default();
            let initial = view.lock().unwrap().camera;
            for frame in 0..o.capture_frames {
                if frame >= 160 && !motion.is_empty() {
                    let step = (frame - 159) as f32;
                    let mut v = view.lock().unwrap();
                    match motion.as_str() {
                        "pan" | "fast" => {
                            let speed = if motion == "pan" { 0.9 } else { 2.5 };
                            v.camera.target.x = initial.target.x + initial.distance * speed * step / 60.;
                        }
                        "zoom" => v.camera.distance = initial.distance * (1. + 2. * (1. - step / 40.).abs()) / 3.,
                        "still" => {}
                        _ => anyhow::bail!("AE_CAPTURE_MOTION expects still, pan, fast or zoom"),
                    }
                }
                if o.stage.is_some() {
                    *ui_view.lock().unwrap() = Some(effects::beat(frame as u64));
                }
                headless.frames(&mut app, 1)?;
                collect(&mut headless);
            }
            headless.finish()?
        }
    };
    if let Some(path) = csv {
        use std::io::Write;
        let mut out = std::io::BufWriter::new(std::fs::File::create(path)?);
        write!(out, "frame")?;
        for name in &executor.pass_names {
            write!(out, ",\"{}\"", name.replace('"', "\"\""))?;
        }
        writeln!(out)?;
        for (i, row) in rows.iter().enumerate() {
            write!(out, "{}", i + 1)?;
            for ms in row {
                write!(out, ",{ms}")?;
            }
            writeln!(out)?;
        }
        out.flush()?;
    }
    if let Some(summary) = profile.and_then(|w| w.summary(&executor.pass_names)) {
        let summary = ae_render::profile::ProfileSummary {
            queries: executor.profile_queries,
            unmeasured: executor.profile_unmeasured,
            ..summary
        };
        let units = (o.units > 0).then(|| format!("--units {}", o.units));
        print!(
            "{}",
            summary.table(&profile_header(
                &summary,
                [extent.width, extent.height],
                "SDR readback",
                "offscreen",
                units
            ))
        );
    }
    drop(live);
    let pixels = app.readback().context("no readback")?;
    write_ppm(path, &pixels, extent)?;
    RenderApp::destroy(&mut app, &gpu);
    drop(app);
    drop(gpu);
    let (errors, warnings) = (instance.counters.errors(), instance.counters.warnings());
    let times: Vec<String> = executor
        .pass_names
        .iter()
        .zip(&executor.pass_gpu_ms)
        .map(|(n, ms)| format!("{n} {ms:.3}"))
        .collect();
    eprintln!(
        "wrote {path} through the scene module; GPU ms per pass: {}{sim_note}; validation: {errors} errors, {warnings} warnings",
        times.join(", ")
    );
    Ok(if errors + warnings > 0 {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    })
}

fn write_ppm(path: &str, pixels: &[u8], extent: ash::vk::Extent2D) -> Result<()> {
    let mut ppm = format!("P6\n{} {}\n255\n", extent.width, extent.height).into_bytes();
    ppm.extend(pixels.chunks(4).flat_map(|p| [p[0], p[1], p[2]]));
    std::fs::write(path, ppm).with_context(|| format!("writing {path}"))
}

/// The lines over the GPU profile's table: what was drawn and how, and
/// what to read the times with.
fn profile_header(
    summary: &ae_render::profile::ProfileSummary,
    extent: [u32; 2],
    output: &str,
    present_mode: &str,
    units: Option<String>,
) -> Vec<String> {
    let mut header = vec![format!(
        "GPU profile: {}x{}, {output}, {present_mode}, {}; {} frames over {:.1} s (median and max); {} queries a frame{}",
        extent[0],
        extent[1],
        units.unwrap_or_else(|| "no sim".into()),
        summary.frames,
        summary.seconds,
        summary.queries,
        if summary.unmeasured > 0 {
            format!(
                ", {} draws unmeasured in the last frame (the pools grow)",
                summary.unmeasured
            )
        } else {
            String::new()
        }
    )];
    if present_mode.starts_with("FIFO") {
        header.push(
            "v-sync is on: FIFO lowers the GPU's clocks and inflates the pass times (Ctrl+V turns it off)".into(),
        );
    }
    header.push(
        "timestamps around every draw may make each finish before the next starts: times may run higher than the bench's pass/*"
            .into(),
    );
    header.push("ns/inv: GPU time per invocation of the busiest stage (= ms per million)".into());
    header
}

/// One run without a start menu: a match (another when the game's menu asks
/// for one), a capture or a benchmark. `settings` are what `o` was made from
/// (`None`: they are not the game's to change).
fn run(mut o: Options, settings: Option<Settings>) -> Result<ExitCode> {
    let workarounds = ae_render::driver_shenanigans::take_choices(&mut o.set)?;
    // Safety: this is the only thread yet, and there is no Vulkan instance.
    unsafe { ae_render::driver_shenanigans::apply(&workarounds) };
    ae_threads::configure(o.workers);
    if o.probe_display {
        // A window is needed for a surface, and on Wayland the compositor
        // describes it only once it is mapped; nothing is rendered.
        let mut window = SdlWindow::new("AssembleEngine display probe", 320, 200)?;
        ae_render::display::probe(&mut window)?;
        return Ok(ExitCode::SUCCESS);
    }
    if let Some(b) = &o.bench {
        return bench::run(&bench::BenchOptions {
            record_threads: o.record_threads,
            particles_full: o.particles_full,
            msaa: o.msaa.unwrap_or(1),
            particle_checkerboard: o.particle_checkerboard,
            particle_blend: o.particle_blend,
            unit_lod_pixels: o.unit_lod_pixels,
            unit_lod_budget: o.unit_lod_budget,
            unit_min_pixels: o.unit_min_pixels,
            decal_relief: o.decal_relief,
            camera: o.camera,
            shadows: o.shadows,
            shadow_lod: o.shadow_lod.clone(),
            set: o.set.clone(),
            bolts_show: o.bolts_show,
            client_module: o.client_module.clone(),
            content: o.content.clone(),
            param2: o.param2,
            ..b.clone()
        });
    }
    modules::check(&o, o.menu_from.as_ref(), o.units > 0 && o.loaded_map.is_some())?;
    ae_render::device::keep_pipelines_on_disk();
    ae_render::module::keep_compiled_on_disk();
    if o.capture.is_none() {
        ae_render::startup::begin();
    }
    let ground = load_ground(&o)?;
    if let Some(path) = &o.capture {
        return capture(ground.0, ground.1, &o, path);
    }
    let mut screen = Screen::open(&o, settings)?;
    let mut end = play_match(&mut screen, o, ground, &mut None)?;
    while end == End::Start {
        end = begin(&mut screen, &mut None)?;
    }
    Ok(screen.finish())
}

/// The map's ground, for the scene and for the sim.
fn load_ground(o: &Options) -> Result<(Arc<TerrainSource>, Arc<Terrain>)> {
    let (source, nav) = ae_render::startup::phase("terrain", || terrain_source(o))?;
    Ok((Arc::new(source), nav))
}

/// A run that begins with the game's start menu (`--menu`): matches follow
/// from it and end in it.
fn run_from_menu(settings: Settings) -> Result<ExitCode> {
    let mut given = settings.given()?;
    let workarounds = ae_render::driver_shenanigans::take_choices(&mut given.o.set)?;
    // Safety: this is the only thread yet, and there is no Vulkan instance.
    unsafe { ae_render::driver_shenanigans::apply(&workarounds) };
    ae_render::startup::begin();
    // (A game with no menu says so before a window opens.)
    drop(start_menu_of(&given.o)?);
    ae_render::device::keep_pipelines_on_disk();
    ae_render::module::keep_compiled_on_disk();
    let mut screen = Screen::open(&given.o, Some(settings))?;
    screen.has_start = true;
    let mut start: Option<StartScreen> = None;
    let mut failed = None;
    let mut end = End::Leave;
    loop {
        end = match end {
            End::Quit => {
                if let Some(start) = start.take() {
                    screen.stop(start.thread)?;
                }
                return Ok(screen.finish());
            }
            End::Leave => start_menu(&mut screen, &mut start, failed.take())?,
            End::Start => begin(&mut screen, &mut start).unwrap_or_else(|error| {
                eprintln!("the match could not go on: {error:#}");
                failed = Some(format!("{error:#}"));
                End::Leave
            }),
        };
    }
}

impl Screen {
    /// The match saved in `save` is the next one, or why it cannot be.
    fn load(&mut self, save: &std::path::Path) -> Result<(), play::Refusal> {
        let settings = self.settings.as_ref().context("there are no settings here");
        match settings.and_then(|s| saves::open(s, save)) {
            Ok(next) => {
                self.next = Some(next);
                Ok(())
            }
            Err(error) => {
                eprintln!("{} is not loaded: {error:#}", save.display());
                Err((ae_ui_sdk::Action::LoadMatch, format!("{error:#}")))
            }
        }
    }
}

/// How the start menu or a match ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum End {
    /// The client closes.
    Quit,
    /// The player left the match: the start menu, if there is one.
    Leave,
    /// Another match.
    Start,
}

/// What outlives a match: the window, its Vulkan instance and device, and the
/// picture's output as the keys and the settings have it.
struct Screen {
    /// The run's one Vulkan instance and device: dropped before the window.
    vulkan: Arc<WindowGpu>,
    window: SdlWindow,
    settings: Option<Settings>,
    /// The client began with the start menu.
    has_start: bool,
    /// The next match's options, loaded before the last one ended.
    next: Option<Options>,
    /// When the first frame's thread started, for `--seconds`.
    clock: Option<Instant>,
    seconds: Option<f32>,
    hdr: HdrControl,
    /// The HDR mode asked for last, which Ctrl+U turns on.
    hdr_mode: HdrRequest,
    hdr_settings: Arc<Mutex<HdrSettings>>,
    /// SDL's HDR properties arrive with the compositor's surface description
    /// after the event: read them until the SDR white level is there.
    hdr_settle: Option<Instant>,
    /// The desktop's scale, as the UI last heard it.
    desktop: f32,
    /// The drawable's size and how much the desktop enlarges it, as logged
    /// last.
    enlarged: ((u32, u32), f32),
    /// [`SdlWindow::native_scale`], as the settings last heard it.
    native_scale: Option<f32>,
    vsync: bool,
    fullscreen: bool,
    /// `AE_INPUT`'s presses still to come.
    script: Vec<(f32, [ae_render::window::Input; 2])>,
}

/// `AE_INPUT`: presses for a run nobody sits at (a Wayland session has no
/// synthetic keyboard), such as `3:0.5,0.42;8:escape`: seconds after the first
/// frame's thread started, and Escape, F11 or a left click at that point of
/// the window (fractions of it).
fn scripted_input(script: &str) -> Result<Vec<(f32, [ae_render::window::Input; 2])>> {
    use ae_render::window::{Click, Input, ui_keys};
    let mut presses = Vec::new();
    for press in script.split(';').filter(|p| !p.is_empty()) {
        let what = || format!("AE_INPUT: {press:?} is not SECONDS:escape, SECONDS:f11 or SECONDS:X,Y");
        let (at, input) = press.split_once(':').with_context(what)?;
        let key = match input {
            "escape" => Some(ui_keys::ESCAPE),
            "f11" => Some(ui_keys::F11),
            _ => None,
        };
        let inputs = if let Some(key) = key {
            [true, false].map(|down| Input::Key {
                key,
                toggle: 0,
                down,
                repeat: false,
                mods: 0,
            })
        } else {
            let (x, y) = input.split_once(',').with_context(what)?;
            let (x, y) = (x.parse().with_context(what)?, y.parse().with_context(what)?);
            [true, false].map(|down| Input::Button {
                button: Click::LEFT,
                down,
                x,
                y,
                mods: 0,
            })
        };
        presses.push((at.parse().with_context(what)?, inputs));
    }
    Ok(presses)
}

impl Screen {
    fn open(o: &Options, settings: Option<Settings>) -> Result<Self> {
        let since = Instant::now();
        let (width, height) = o.stage.as_ref().map_or((1280, 720), |_| effects::WINDOW);
        let mut window = SdlWindow::new("AssembleEngine", width, height)?;
        window.set_native_resolution(o.native_resolution);
        if o.maximized {
            window.maximize();
        }
        // (After it: the window it goes back to is the maximized one.)
        if o.fullscreen {
            window.set_fullscreen(true);
        }
        ae_render::startup::log("window", since);
        let vulkan = ae_render::startup::phase("Vulkan instance", || {
            let instance = GpuInstance::new(&window.instance_extensions()?, None)?;
            anyhow::Ok(Arc::new(WindowGpu::new(instance)))
        })?;
        // SDL owns the window's HDR state and delivers it once the window is
        // mapped; read it before the swapchain is created (M13 stage 5).
        let state = ae_render::startup::phase("window's HDR state", || {
            ae_render::display::settled_hdr_state(&mut window)
        });
        let (hdr, display_peak) = hdr_control(o.hdr, &state);
        println!(
            "[hdr] --hdr {} | SDL HDR {} | SDR white {:.1} nits | headroom {:.3}x | paper white {} | peak {}",
            settings::hdr_name(o.hdr),
            if state.enabled { "enabled" } else { "off" },
            state.paper_white_nits(),
            hdr.headroom,
            o.paper_white
                .map(|n| format!("{n:.1} nits (--paper-white)"))
                .unwrap_or_else(|| "the WSI's reference".into()),
            o.peak
                .map(|n| format!("{n:.1} nits (--peak)"))
                .unwrap_or_else(|| format!("paper white × headroom (the panel's {display_peak:.1} nits)")),
        );
        Ok(Self {
            vulkan,
            window,
            settings,
            has_start: false,
            next: None,
            clock: None,
            seconds: o.seconds,
            hdr,
            hdr_mode: o.hdr,
            hdr_settings: Arc::new(Mutex::new(HdrSettings {
                paper_white: o.paper_white,
                peak: o.peak,
                headroom: hdr.headroom,
                display_peak,
            })),
            hdr_settle: None,
            desktop: 1.0,
            enlarged: ((0, 0), 1.0),
            native_scale: None,
            vsync: o.present == PresentPolicy::Fifo,
            fullscreen: o.fullscreen,
            script: scripted_input(&std::env::var("AE_INPUT").unwrap_or_default())?,
        })
    }

    fn config(&self, o: &Options) -> GpuRenderConfig {
        GpuRenderConfig {
            frames_in_flight: o.frames_in_flight,
            early: o.early,
            present: present(self.vsync),
            max_fps: 0,
            profile: o.gpu_profile,
            verbose: false,
            record_threads: o.record_threads,
            hdr: self.hdr,
        }
    }

    /// The window as a new UI finds it: the system's pointer, no text field.
    /// Its first frame's thread starts `--seconds`.
    fn fresh(&mut self) {
        self.window.set_cursor(None);
        self.window.set_text_input(false);
        self.clock.get_or_insert_with(Instant::now);
    }

    fn time_is_up(&self) -> bool {
        (self.seconds.zip(self.clock)).is_some_and(|(s, since)| since.elapsed().as_secs_f32() >= s)
    }

    /// The window's events for the render thread and the HDR state; the
    /// input goes to the client step through `input`. Returns whether the
    /// window was closed.
    fn pump(&mut self, thread: &GpuRenderThread, input: &std::sync::mpsc::Sender<play::Input>) -> bool {
        let mut events = self.window.pump();
        let clock = self.clock.map_or(0.0, |since| since.elapsed().as_secs_f32());
        if let Some(due) = self.script.iter().position(|press| press.0 <= clock) {
            let (at, inputs) = self.script.remove(due);
            println!("AE_INPUT: the press of {at} s");
            events.inputs.extend(inputs);
        }
        if input::take_fullscreen(&mut events.inputs) {
            self.toggle_fullscreen();
        }
        // The window's own: resize, minimise, the HDR state.
        thread.handle_events(&events);
        let quit = events.quit;
        if events.hdr_changed || events.display_changed {
            // The compositor's HDR switch or a display change: re-read SDL
            // and recreate the swapchain for the new state.
            self.hdr_settle = Some(Instant::now());
        }
        // (Another scale: another display, or another setting of the desktop's.)
        if !events.inputs.is_empty() || self.window.desktop_scale() != self.desktop {
            self.tell(input, events);
        }
        self.settle_hdr(thread);
        self.log_enlarged();
        let scale = self.window.native_scale();
        if self.native_scale.replace(scale) != Some(scale)
            && let Some(settings) = &self.settings
        {
            let why = "The picture already has the display's full resolution";
            settings.idle("native-resolution", (scale == 1.0).then_some(why));
        }
        if let Some(settings) = &self.settings {
            settings.write(false);
        }
        quit
    }

    /// What becomes of the render thread's `output` on the screen, where that
    /// is not its own size.
    fn log_enlarged(&mut self) {
        let now = (self.window.pixel_size(), self.window.enlarged());
        if now == self.enlarged {
            return;
        }
        let ((width, height), by) = now;
        if by != 1.0 || self.enlarged.1 != 1.0 {
            let shown = |pixels: u32| (pixels as f32 * by).round();
            println!(
                "[window] the desktop shows {width}x{height} at {}x{} ({by:.2}x)",
                shown(width),
                shown(height)
            );
        }
        self.enlarged = now;
    }

    /// A batch of input for the client step. A new UI's first says how the
    /// desktop is scaled before anything is drawn.
    fn tell(&mut self, input: &std::sync::mpsc::Sender<play::Input>, events: ae_render::window::WindowEvents) {
        self.desktop = self.window.desktop_scale();
        let _ = input.send(play::Input {
            events,
            held: self.window.held(),
            cursor: self.window.cursor(),
            desktop: self.desktop,
        });
    }

    fn settle_hdr(&mut self, thread: &GpuRenderThread) {
        let Some(since) = self.hdr_settle else { return };
        let state = ae_render::display::hdr_state(&self.window);
        if state.sdr_white_level <= 0.0 && since.elapsed().as_millis() <= 800 {
            return;
        }
        let (hdr, display_peak) = hdr_control(self.hdr.request, &state);
        self.hdr = hdr;
        if let Ok(mut settings) = self.hdr_settings.lock() {
            settings.headroom = hdr.headroom;
            settings.display_peak = display_peak;
        }
        println!(
            "[hdr] window state changed: HDR {} | SDR white {:.1} nits | headroom {:.3}x | peak {:.1} nits | {}",
            if state.enabled { "enabled" } else { "off" },
            state.paper_white_nits(),
            hdr.headroom,
            display_peak,
            if hdr.capable { "capable" } else { "SDR only" }
        );
        thread.set_hdr(hdr);
        self.hdr_settle = None;
    }

    fn set_hdr(&mut self, thread: &GpuRenderThread, request: HdrRequest) {
        self.hdr.request = request;
        println!(
            "HDR {}",
            match request {
                HdrRequest::Off => "off (SDR)",
                on => settings::hdr_name(on),
            }
        );
        thread.set_hdr(self.hdr);
    }

    fn toggle_hdr(&mut self, thread: &GpuRenderThread) {
        let request = match self.hdr.request {
            HdrRequest::Off => self.hdr_mode.toggled_on(),
            _ => HdrRequest::Off,
        };
        self.set_hdr(thread, request);
        if let Some(settings) = &self.settings {
            settings.note("hdr", settings::hdr_name(request));
        }
    }

    /// F11 or Alt+Enter: the other of what the window is now, also when the
    /// desktop made it that.
    fn toggle_fullscreen(&mut self) {
        self.fullscreen = !self.window.fullscreen();
        self.window.set_fullscreen(self.fullscreen);
        if let Some(settings) = &self.settings {
            settings.note("fullscreen", if self.fullscreen { "true" } else { "false" });
        }
    }

    fn set_vsync(&mut self, thread: &GpuRenderThread, on: bool) {
        self.vsync = on;
        thread.set_present(present(on));
        println!("vsync {}", if on { "on" } else { "off" });
    }

    /// The settings that take effect at once, as they are now.
    fn apply(&mut self, thread: &GpuRenderThread) {
        let Some(Ok(given)) = self.settings.as_ref().map(Settings::given) else {
            return;
        };
        let o = &given.o;
        let vsync = o.present == PresentPolicy::Fifo;
        if vsync != self.vsync {
            self.set_vsync(thread, vsync);
        }
        if o.hdr != self.hdr.request {
            self.hdr_mode = o.hdr;
            self.set_hdr(thread, o.hdr);
        }
        if let Ok(mut settings) = self.hdr_settings.lock() {
            settings.paper_white = o.paper_white;
            settings.peak = o.peak;
        }
        self.window.set_native_resolution(o.native_resolution);
        if o.fullscreen != self.fullscreen {
            self.fullscreen = o.fullscreen;
            self.window.set_fullscreen(o.fullscreen);
        }
    }

    /// Do what a client step asked of the window; what is not the window's
    /// comes back.
    fn answer(&mut self, thread: &GpuRenderThread, request: play::Request) -> Option<play::Request> {
        match request {
            play::Request::ToggleHdr => self.toggle_hdr(thread),
            play::Request::ToggleVsync => {
                self.set_vsync(thread, !self.vsync);
                if let Some(settings) = &self.settings {
                    settings.note("vsync", if self.vsync { "true" } else { "false" });
                }
            }
            play::Request::Apply => self.apply(thread),
            play::Request::TextInput(on) => self.window.set_text_input(on),
            play::Request::Cursor(sheet) => self.window.set_cursor(sheet.as_ref()),
            other => return Some(other),
        }
        None
    }

    /// Stop a render thread: its counts, or the error that stopped it.
    fn stop(&self, mut thread: GpuRenderThread) -> Result<GpuRenderStats> {
        let stats = thread.stop();
        match &stats.error {
            Some(error) => bail!("render thread: {error}"),
            None => Ok(stats),
        }
    }

    /// The run's end, every render thread stopped: the device goes first,
    /// for what the validation layer says of it counts too.
    fn finish(self) -> ExitCode {
        self.vulkan.close();
        let counters = &self.vulkan.instance.counters;
        match counters.errors() + counters.warnings() > 0 {
            true => ExitCode::from(1),
            false => ExitCode::SUCCESS,
        }
    }
}

fn present(vsync: bool) -> PresentPolicy {
    match vsync {
        true => PresentPolicy::Fifo,
        false => PresentPolicy::Mailbox,
    }
}

/// What the swapchain is asked for on a display in `state`, and the
/// display's peak, nits.
fn hdr_control(request: HdrRequest, state: &ae_render::display::HdrState) -> (HdrControl, f32) {
    let capable = state.enabled && state.headroom > 1.0 && state.sdr_white_level > 0.0;
    let headroom = if capable { state.headroom } else { 1.0 };
    let peak = if capable { state.peak_nits() } else { 0.0 };
    let control = HdrControl {
        request,
        capable,
        headroom,
    };
    (control, peak)
}

/// The start menu on the screen. It stays there while a match loads.
struct StartScreen {
    thread: GpuRenderThread,
    input: std::sync::mpsc::Sender<play::Input>,
    requests: std::sync::mpsc::Receiver<play::Request>,
    failures: std::sync::mpsc::Sender<play::Refusal>,
}

impl StartScreen {
    fn open(screen: &mut Screen) -> Result<Self> {
        use ae_render::scene::{Output, SceneApp, Tail};
        let settings = screen.settings.clone().context("a start menu has settings")?;
        let o = settings.given()?.o;
        let menu = start_menu_of(&o)?;
        let (input, inputs) = std::sync::mpsc::channel();
        let (asked, requests) = std::sync::mpsc::channel();
        let (failures, failed) = std::sync::mpsc::channel();
        screen.tell(&input, Default::default());
        let app = SceneApp::ui_only(Tail::new(Output::Present, output_spec(&o)))
            .with_hdr(screen.hdr_settings.clone(), o.display_gamut)
            .with_client(Box::new(move || {
                let step = menu::StartMenu::new(inputs, asked, failed, menu, settings)?;
                Ok(Box::new(step) as Box<dyn ae_render::scene::ClientStep>)
            }));
        screen.fresh();
        screen.window.set_title("AssembleEngine");
        let config = GpuRenderConfig {
            // Nothing moves here that needs more.
            max_fps: 120,
            ..screen.config(&o)
        };
        Ok(Self {
            thread: GpuRenderThread::start(screen.vulkan.clone(), &screen.window, app, config)?,
            input,
            requests,
            failures,
        })
    }
}

/// The start menu until the player begins a match or quits. `failed`: why the
/// match before could not start.
fn start_menu(screen: &mut Screen, shown: &mut Option<StartScreen>, failed: Option<String>) -> Result<End> {
    if shown.is_none() {
        *shown = Some(StartScreen::open(screen)?);
    }
    let start = shown.as_ref().context("the start menu")?;
    if let Some(why) = failed {
        let _ = start.failures.send((ae_ui_sdk::Action::Start, why));
    }
    loop {
        let mut end = screen.pump(&start.thread, &start.input).then_some(End::Quit);
        for request in start.requests.try_iter() {
            match screen.answer(&start.thread, request) {
                Some(play::Request::Quit | play::Request::Leave) => end = Some(End::Quit),
                Some(play::Request::Start) => end = end.or(Some(End::Start)),
                Some(play::Request::Load(save)) => match screen.load(&save) {
                    Ok(()) => end = end.or(Some(End::Start)),
                    Err(refusal) => drop(start.failures.send(refusal)),
                },
                _ => {}
            }
        }
        if let Some(end) = end {
            return Ok(end);
        }
        if !start.thread.running() || screen.time_is_up() {
            return Ok(End::Quit);
        }
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// A match with the settings as they are now, the start menu in front of it
/// while it loads.
fn begin(screen: &mut Screen, start: &mut Option<StartScreen>) -> Result<End> {
    let settings = screen.settings.as_ref().context("a match needs its settings")?;
    let mut o = match screen.next.take() {
        Some(o) => o,
        None => ae_render::startup::phase("map and content", || settings.options())?,
    };
    // (The driver's were chosen when the client started.)
    ae_render::driver_shenanigans::take_choices(&mut o.set)?;
    ae_threads::configure(o.workers);
    let ground = load_ground(&o)?;
    play_match(screen, o, ground, start)
}

fn output_spec(o: &Options) -> ae_render::scene::OutputSpec {
    ae_render::scene::OutputSpec {
        encoding: ae_render::encode::OutputEncoding::Sdr,
        levels: ae_render::encode::DisplayLevels::FLAT,
        working: o.working_space,
        gamut: ae_render::colorspace::Gamut::Bt709,
    }
}

/// One match, from its modules to its last line. `before` is on the screen
/// until the match's own render thread takes it.
fn play_match(
    screen: &mut Screen,
    mut o: Options,
    (source, nav): (Arc<TerrainSource>, Arc<Terrain>),
    before: &mut Option<StartScreen>,
) -> Result<End> {
    let since = Instant::now();
    let content = content_reader(&o)?;
    // After the window (SDL's init on the main thread), dropped before it.
    let sound = if o.no_audio {
        None
    } else {
        let reader =
            (content.as_ref()).map_or_else(|| Arc::new(|_: &str| None) as ae_audio::Reader, |c| c.read.clone());
        match audio::Sound::open(reader, o.speakers, o.volumes) {
            Ok(s) => Some(s),
            Err(e) => {
                eprintln!("[audio] no sound: {e:#}");
                None
            }
        }
    };
    ae_render::startup::log("content and audio", since);
    if let Some(settings) = &screen.settings {
        settings.follow(sound.as_ref().map(|s| s.out.clone()));
    }
    let mut sim_thread = None;
    let mut ground_thread = None;
    let mut edits = None;
    let ui: sim::UiQueue = Arc::default();
    let sim_speed = match &o.online {
        Some(_) => sim::SimSpeed::fixed(),
        None => sim::SimSpeed::starting_at(o.sim_speed),
    };
    let mut profiling = o.gpu_profile;
    let loads = o.load.is_some();
    let mut jobs = None;
    let ui_view = o.game_ui.as_ref().map(|_| sim::UiViewFeed::default());
    // Input goes to the client step on the render thread; what it asks of
    // the window comes back.
    let (input_tx, input_rx) = std::sync::mpsc::channel::<play::Input>();
    screen.tell(&input_tx, Default::default());
    let (request_tx, requests) = std::sync::mpsc::channel::<play::Request>();
    let (failures, failed) = std::sync::mpsc::channel();
    // The scene through Skirmish's client module (`--client-module` names
    // another), its HUD, the sim's thread and the ground's.
    // `AE_CHANNEL_STATS=S`: the channels' turns every S seconds (each
    // window on its own); unset, they count nothing.
    let channel_window = std::env::var("AE_CHANNEL_STATS")
        .ok()
        .and_then(|s| s.parse::<f32>().ok())
        .filter(|s| *s > 0.0)
        .map(Duration::from_secs_f32);
    let channels = match channel_window {
        Some(_) => ae_store::channel::Channels::measured(),
        None => ae_store::channel::Channels::new(),
    };
    let (thread, module) = {
        use ae_render::scene::{NoAssets, Output, SceneApp, Tail};
        let (name, wasm) = client_module(&o)?;
        if let Some(settings) = &screen.settings {
            settings.declare(&wasm)?;
            // (The kept values of the game's own are among them only now.)
            o.set = settings.given()?.o.set;
            ae_render::driver_shenanigans::take_choices(&mut o.set)?;
        }
        settings::check_set(&wasm, &o.set)?;
        let mut inputs = ae_render::startup::phase("scene inputs", || scene_inputs(source.clone(), &o, false))?;
        if let Some(mut s) = sim_options(&o)? {
            // (The image goes when the sim has taken it.)
            o.load = None;
            s.channels = channels.clone();
            jobs = o.online.is_none().then(|| s.saves.clone());
            let link = ae_render::startup::phase("models read", || s.render_link())?;
            inputs = inputs.with_units(ae_render::startup::phase("units set up", || {
                units_setup(&s, link.clone(), o.unit_min_pixels)
            })?);
            let vision = observer_vision(&s);
            if let Some(v) = &vision {
                inputs = inputs.with_vision(v.clone());
            }
            s.terrain = Some(nav.clone());
            let ground = Arc::new(GroundOut::default());
            ground_thread = Some(ground::GroundThread::start(
                ground.clone(),
                source.clone(),
                Arc::clone(&nav.ground),
                inputs.ground.edits.clone(),
            ));
            edits = Some(inputs.ground.edits.clone());
            sim_thread = Some(sim::SimThread::start(
                true,
                s,
                link,
                ground,
                vision,
                ui.clone(),
                sim_speed.clone(),
                ui_view.clone(),
                o.online.clone(),
            ));
        } else if let Some(stage) = &o.stage {
            inputs = stage.set(inputs, &source, &o)?;
        }
        let terrain = inputs.view.clone();
        let mut app = SceneApp::new(
            wasm.clone(),
            Tail::new(Output::Present, output_spec(&o)).with_scaling(scaling(&o)?),
            Box::new(inputs),
            Box::new(NoAssets),
        )
        .with_hdr(screen.hdr_settings.clone(), o.display_gamut)
        .with_content(content.clone(), channels.clone())
        .with_audio(
            sound
                .as_ref()
                .map(|s| s.out.clone() as Arc<dyn ae_render::module::AudioOut>),
        )
        // (Not in the effect editor: it changes the rows the worker would
        // read.)
        .with_worker(o.stage.is_none());
        let world = play::World {
            terrain,
            source: source.clone(),
            ui: ui.clone(),
            sim_speed: sim_speed.clone(),
            view: ui_view.clone(),
            players: o.online.as_ref().map(|n| n.players.clone()),
            water_volume: o.water && o.water_quality.tiers().volume,
            observer: o.observer.is_some() && o.online.is_none(),
            exercise: o.exercise,
            closest: o.stage.as_ref().map(|_| effects::CLOSEST),
            saver: o.stage.as_ref().map(|_| effects::saver(&o)),
            settings: screen.settings.clone(),
            menu: o.menu_from.clone(),
            has_start: screen.has_start,
            game: o.game.clone(),
            made: o.world.clone(),
            jobs,
            failures: failed,
        };
        let hud = o.game_ui.clone().map(|source| (source, true));
        app = app.with_client(Box::new(move || {
            Ok(Box::new(play::Play::new(input_rx, request_tx, hud, world)?) as Box<dyn ae_render::scene::ClientStep>)
        }));
        // A module that is a file is swapped in again when the file changes
        // (`ae-tool build --watch`); a package's is not watched.
        let module = (
            name.map(|name| watch::ModuleWatch::start(name, wasm, app.reload.clone())),
            app.status.clone(),
        );
        ae_render::startup::log("render thread starts", Instant::now());
        // One swapchain to a window: the start menu's goes first.
        if let Some(start) = before.take() {
            ae_render::startup::phase("start menu stopped", || screen.stop(start.thread))?;
        }
        screen.fresh();
        let config = screen.config(&o);
        (
            GpuRenderThread::start(screen.vulkan.clone(), &screen.window, app, config)?,
            module,
        )
    };
    let started = Instant::now();
    let mut sample = (Instant::now(), 0u64);
    let mut step = 0;
    let mut module_errors = 0;
    let mut last_module_error: Option<String> = None;
    // A test hook for the runtime HDR toggle (the U key path), since a
    // Wayland session has no synthetic keyboard here: flip every N seconds.
    let hdr_toggle_seconds: Option<f32> = std::env::var("AE_HDR_TOGGLE_SECONDS").ok().and_then(|s| s.parse().ok());
    let mut next_hdr_toggle = 0.0f32;
    let mut channel_window_started = Instant::now();
    // `AE_AUDIO_STATS=S`: the mixer's frames every S seconds (each window
    // on its own).
    let audio_window = std::env::var("AE_AUDIO_STATS")
        .ok()
        .and_then(|s| s.parse::<f32>().ok())
        .filter(|s| *s > 0.0)
        .map(Duration::from_secs_f32);
    let mut audio_window_started = Instant::now();
    let mut audio_was = ae_audio::Stats::default();
    let end = loop {
        if let (Some(every), Some(sound)) = (audio_window, &sound)
            && audio_window_started.elapsed() >= every
        {
            let now = sound.out.stats();
            println!(
                "at {:.0} s: {}",
                started.elapsed().as_secs_f32(),
                audio::timing_line(&sound.out.timing(true), &now, &audio_was)
            );
            audio_was = now;
            audio_window_started = Instant::now();
        }
        if let Some(every) = channel_window
            && channel_window_started.elapsed() >= every
        {
            let sim = sim_thread.as_ref().map(|t| t.stats());
            if let Some(s) = sim.filter(|s| s.ready) {
                println!(
                    "at {:.0} s: sim tick {}, {:.2} ms/tick, capture + stream {:.3} ms/tick, {} late",
                    started.elapsed().as_secs_f32(),
                    s.tick,
                    s.tick_ms,
                    s.capture_ms,
                    s.late
                );
            }
            print_channel_stats(&channels, true);
            channel_window_started = Instant::now();
        }
        if let (Some(_), Some(view)) = (&o.stage, &ui_view) {
            let beat = (started.elapsed().as_secs_f32() * effects::BEATS) as u64;
            *view.lock().unwrap_or_else(|p| p.into_inner()) = Some(effects::beat(beat));
        }
        let mut end = screen.pump(&thread, &input_tx).then_some(End::Quit);
        for request in requests.try_iter() {
            match screen.answer(&thread, request) {
                Some(play::Request::Quit) => end = Some(End::Quit),
                Some(play::Request::Leave) => end = end.or(Some(End::Leave)),
                // Settings no match can begin with are refused while this one
                // still runs.
                Some(play::Request::Start) => match screen.settings.as_ref().map(Settings::options) {
                    Some(Ok(next)) => {
                        screen.next = Some(next);
                        end = end.or(Some(End::Start));
                    }
                    Some(Err(error)) => {
                        eprintln!("another match cannot begin: {error:#}");
                        let _ = failures.send((ae_ui_sdk::Action::Start, format!("{error:#}")));
                    }
                    None => {}
                },
                Some(play::Request::Load(save)) => match screen.load(&save) {
                    Ok(()) => end = end.or(Some(End::Start)),
                    Err(refusal) => drop(failures.send(refusal)),
                },
                Some(play::Request::ToggleProfile) => {
                    profiling = !profiling;
                    thread.set_profile(profiling);
                    println!(
                        "GPU profiling {}",
                        if profiling {
                            "on: the title shows the GPU total and the 3 costliest passes, Ctrl+P prints every pass and shader"
                        } else {
                            "off"
                        }
                    );
                }
                Some(play::Request::PrintProfile) if profiling => {
                    let render = thread.stats();
                    let units = sim_thread
                        .as_ref()
                        .map(|t| t.stats())
                        .filter(|s| s.ready)
                        .map(|s| format!("{} units", s.units));
                    match &render.profile {
                        Some(summary) => print!(
                            "{}",
                            summary.table(&profile_header(
                                summary,
                                render.extent,
                                &render.output,
                                &render.present_mode,
                                units
                            ))
                        ),
                        None => println!("GPU profile: no frame read back yet"),
                    }
                }
                _ => {}
            }
        }
        let hdr_toggle_due = hdr_toggle_seconds.is_some_and(|_| started.elapsed().as_secs_f32() >= next_hdr_toggle);
        if hdr_toggle_due {
            next_hdr_toggle += hdr_toggle_seconds.unwrap_or(1.0);
        }
        if hdr_toggle_due {
            screen.toggle_hdr(&thread);
        }
        if !thread.running() || screen.time_is_up() {
            end = Some(End::Quit);
        }
        // A save the sim could not take after all: its error ends the match
        // below.
        if loads
            && sim_thread
                .as_ref()
                .map(|t| t.stats())
                .is_some_and(|s| s.failed && !s.ready)
        {
            end = Some(End::Leave);
        }
        if let Some(end) = end {
            break end;
        }
        if o.exercise {
            exercise(&mut screen.window, started, &mut step);
        }
        // The sim ticks once the window shows its first frame.
        if let Some(sim) = &sim_thread
            && thread.presented_frames() > 0
        {
            if !sim.going() {
                ae_render::startup::log("the sim may tick", Instant::now());
            }
            sim.go();
        }
        let now = Instant::now();
        let elapsed = now.duration_since(sample.0).as_secs_f64();
        if elapsed >= 0.5 {
            let frames = thread.presented_frames();
            let render = thread.stats();
            let fps = frames.saturating_sub(sample.1) as f64 / elapsed;
            let sim = match &sim_thread {
                Some(t) => {
                    let s = t.stats();
                    if s.failed {
                        " | sim failed (see the terminal)".into()
                    } else if s.ready {
                        let view = match &s.online {
                            Some(state) => format!(", {state}"),
                            None => o.observer.map(|ally| format!(", observer {ally}")).unwrap_or_default(),
                        };
                        format!(
                            " | {} units, tick {}, {:.1} ms/tick, {:.1}x({}) speed{view}",
                            s.units,
                            s.tick,
                            s.tick_ms,
                            s.actual_speed,
                            sim_speed.label()
                        )
                    } else {
                        format!(" | {}", s.online.as_deref().unwrap_or("building the world"))
                    }
                }
                None => String::new(),
            };
            // The module's last error (it keeps its last good graph).
            let error = module.1.lock().unwrap_or_else(|p| p.into_inner()).clone();
            if let Some(e) = error.as_ref().filter(|e| last_module_error.as_ref() != Some(*e)) {
                eprintln!("client module: {e}");
                module_errors += 1;
            }
            last_module_error = error;
            let detail = format!("{sim} | [{}]", module_label(&o));
            let detail = detail + if sim_speed.paused() { " | paused" } else { "" };
            let detail = detail
                + if render.present_mode == "FIFO" {
                    " | vsync on"
                } else {
                    " | vsync off"
                };
            let detail = detail + &format!(" | {}", render.encoding);
            // F8: the GPU total and the three costliest passes, first.
            let gpu = match (&render.profile, render.profiling) {
                (Some(summary), true) => format!(" | {}", summary.title()),
                (None, true) => " | GPU profiling (no frame yet)".into(),
                _ => String::new(),
            };
            let name = o.stage.as_ref().map_or("AssembleEngine", |_| "AssembleEngine effects");
            screen.window.set_title(&format!("{name} | {fps:.0} fps{gpu}{detail}"));
            sample = (now, frames);
        }
        std::thread::sleep(Duration::from_millis(2));
    };
    ae_render::startup::log(&format!("the match ends: {end:?}"), Instant::now());
    let stopped = ae_render::startup::phase("end: render thread stopped", || screen.stop(thread));
    // No more batches: close the sound before the window.
    if let Some(settings) = &screen.settings {
        settings.follow(None);
    }
    ae_render::startup::phase("end: audio closed", || drop(sound));
    ae_render::startup::phase("end: ground thread stopped", || drop(ground_thread));
    if channel_window.is_some() {
        print_channel_stats(&channels, false);
    }
    if let Some(e) = &edits {
        let e = e.lock().unwrap_or_else(|p| p.into_inner());
        if e.applied > 0 {
            println!(
                "terrain edits: {} applied (version {}), last {} bytes staged in {:.2} ms",
                e.applied, e.version, e.last_bytes, e.last_ms
            );
        }
    }
    if let Some(e) = module.1.lock().unwrap_or_else(|p| p.into_inner()).as_ref() {
        eprintln!("client module, last error: {e}");
    }
    println!("client module: {module_errors} errors");
    if let Some(t) = sim_thread {
        let s = ae_render::startup::phase("end: sim stopped", || t.stop()).context("sim thread")?;
        if s.ready {
            println!(
                "sim: {} units, tick {}, last second: {:.2} ms/tick, capture + stream {:.3} ms/tick; {} ticks ran late",
                s.units, s.tick, s.tick_ms, s.capture_ms, s.late
            );
        }
    }
    let stats = stopped?;
    if o.record_threads > 1 {
        println!(
            "{} of {} frames recorded on {} threads",
            stats.executor.parallel_frames, stats.executor.frames, o.record_threads
        );
    }
    println!(
        "{} frames in {:.1} s on {} ({}), {} swapchain recreates, {} graph bakes, {} acquire timeouts, {}",
        stats.frames,
        started.elapsed().as_secs_f32(),
        stats.device,
        stats.present_mode,
        stats.swapchain_recreates,
        stats.executor.bakes,
        stats.acquire_timeouts,
        validation_text(stats.validation, stats.validation_errors, stats.validation_warnings)
    );
    Ok(end)
}

/// The game UI's camera for screen positions: the same projection
/// [`ground_at`] inverts.
fn hud_camera(view: &TerrainView, source: &Arc<TerrainSource>, (w, h): (u32, u32)) -> hud::Camera {
    let camera = view.resolved_camera(source);
    let eye = view.eye(source);
    let (ew, eh) = source.info.extent();
    let source = source.clone();
    hud::Camera {
        matrix: camera.proj(w as f32 / h.max(1) as f32) * camera.view(eye),
        ground: Arc::new(move |x, y| source.height_at(Vec2::new(x, y))),
        extent: Vec2::new(ew, eh),
    }
}

/// The terrain point under a click (`x`, `y` as fractions of the window):
/// the camera ray through it, marched over the heightmap, the crossing
/// bisected. `None` if the ray misses the map.
fn ground_at(view: &TerrainView, source: &TerrainSource, (w, h): (u32, u32), x: f32, y: f32) -> Option<Vec2> {
    let camera = view.resolved_camera(source);
    let eye = view.eye(source);
    let matrix = camera.proj(w as f32 / h.max(1) as f32) * camera.view(eye);
    let (ew, eh) = source.info.extent();
    march(matrix, x, y, Vec2::new(ew, eh), |p| source.height_at(p)).map(|hit| Vec2::new(hit.x, hit.z))
}

/// Where the ray of `matrix` (world to clip, reverse-Z) through `x`, `y`
/// (fractions of the drawable) first meets the ground `height` gives, on a
/// map `extent` wide: marched, the crossing bisected; world (x, height, y).
/// `None` if it misses the map.
fn march(matrix: glam::Mat4, x: f32, y: f32, extent: Vec2, height: impl Fn(Vec2) -> f32) -> Option<glam::Vec3> {
    let inverse = matrix.inverse();
    let at = |z: f32| {
        let p = inverse * glam::Vec4::new(x * 2.0 - 1.0, y * 2.0 - 1.0, z, 1.0);
        p.truncate() / p.w
    };
    // Reverse-Z: depth 1 is the near plane.
    let (near, mid) = (at(1.0), at(0.5));
    let dir = (mid - near).normalize();
    let above = |p: glam::Vec3| p.y > height(Vec2::new(p.x, p.z));
    let (mut t, mut prev) = (0.0f32, 0.0f32);
    while t < 4.0 * extent.x.max(extent.y) {
        let p = near + dir * t;
        if !above(p) {
            let (mut lo, mut hi) = (prev, t);
            for _ in 0..24 {
                let m = 0.5 * (lo + hi);
                if above(near + dir * m) { lo = m } else { hi = m }
            }
            let hit = near + dir * hi;
            let on = hit.x >= 0.0 && hit.z >= 0.0 && hit.x <= extent.x && hit.z <= extent.y;
            return on.then_some(glam::Vec3::new(hit.x, height(Vec2::new(hit.x, hit.z)), hit.z));
        }
        prev = t;
        t += (t * 0.01).max(2.0);
    }
    None
}

fn validation_text(on: bool, errors: u64, warnings: u64) -> String {
    if on {
        format!("validation: {errors} errors, {warnings} warnings")
    } else {
        "validation off (AE_VK_VALIDATION=1 turns it on)".into()
    }
}

// Tests that run a sim take turns, which bounds the memory they use at once.
#[cfg(test)]
static ONE_RUNTIME: Mutex<()> = Mutex::new(());

/// The client: its options from the command line, then its run.
pub fn client() -> ExitCode {
    let settings = Settings::new(std::env::args().skip(1));
    let ran = run_as_asked(settings.clone());
    settings.write(true);
    if ran.is_err() {
        settings.say_kept();
    }
    exit(ran)
}

fn run_as_asked(settings: Settings) -> Result<ExitCode> {
    settings.given().and_then(|given| {
        let tool = given.o.capture.is_some() || given.o.bench.is_some() || given.o.probe_display;
        if let Some(file) = kept::file(&given.o, tool)? {
            settings.keep_in(file);
        }
        if !given.o.menu {
            let Some(save) = &given.o.load_save else {
                return run(settings.options()?, Some(settings));
            };
            anyhow::ensure!(
                !tool,
                "--load goes with a window, not with a capture, a benchmark or a probe"
            );
            let save = saves::named(&given.o, save)?;
            return run(saves::open(&settings, &save)?, Some(settings));
        }
        anyhow::ensure!(
            !tool,
            "--menu goes with a window, not with a capture, a benchmark or a probe"
        );
        anyhow::ensure!(
            given.o.load_save.is_none(),
            "--menu begins with the menu, which loads saves itself; --load begins with the saved match"
        );
        run_from_menu(settings)
    })
}

/// A run's exit code; what stopped it goes to the terminal.
fn exit(ran: Result<ExitCode>) -> ExitCode {
    ran.unwrap_or_else(|error| {
        eprintln!("error: {error:#}");
        ExitCode::from(2)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ae_render::terrain::heightmap::generate;
    use ae_render::terrain::info::TerrainInfo;

    /// Corners average the ground (surface minus water depth) of the cells
    /// around them; heights are decimetres → metres; the water level too.
    #[test]
    fn nav_terrain_becomes_a_corner_heightmap() {
        let terrain = ae_nav::scenario::water_crossing_terrain(256);
        let (cx, cy) = (terrain.geom.cells_x as usize, terrain.geom.cells_y as usize);
        let source = nav_source(&terrain);
        let (scale, offset, water) = (
            source.info.height_scale,
            source.info.height_offset,
            source.info.water_level,
        );
        assert_eq!(source.corners_size(), (cx + 1, cy + 1));
        let samples = source.corner_samples();
        let ground = |x: usize, y: usize| {
            let (x, y) = (x as i32, y as i32);
            (terrain.surface(x, y) - terrain.depth(x, y)) as f32 * 0.1
        };
        let world = |x: usize, y: usize| samples[y * (cx + 1) + x] * scale + offset;
        for (x, y) in [(1, 1), (100, 57), (cx - 1, cy - 1)] {
            let want = (ground(x - 1, y - 1) + ground(x, y - 1) + ground(x - 1, y) + ground(x, y)) / 4.0;
            assert!((world(x, y) - want).abs() < 1e-3 * scale.max(1.0), "corner ({x}, {y})");
        }
        assert!(
            (world(0, 0) - ground(0, 0)).abs() < 1e-3 * scale.max(1.0),
            "a map corner has one cell"
        );
        assert_eq!(water, Some(terrain.water_level() as f32 * 0.1));
        assert!(
            (0..cy as i32).any(|y| (0..cx as i32).any(|x| terrain.depth(x, y) > 0)),
            "the map has water to subtract"
        );
    }

    /// M16.4: a map's water look converts field by field; the defaults on
    /// both sides agree, and the tiers that are not built are refused by
    /// name (M7 and off are accepted).
    #[test]
    fn water_settings_and_quality_reach_the_renderer() {
        assert_eq!(
            water_params(None),
            ae_render::water::WaterParams::default(),
            "no settings are the defaults"
        );
        assert_eq!(
            water_params(Some(ae_map::WaterLook::default())),
            ae_render::water::WaterParams::default(),
            "the map defaults are the render defaults"
        );
        let look = ae_map::WaterLook {
            absorption: [0.2, 0.06, 0.05],
            shallow: [100.0, 200.0, 300.0],
            deep: [1.0, 2.0, 3.0],
            wind: [0.6, 0.8],
            wind_speed: 7.5,
            swell_amplitude: 0.5,
            swell_length: 30.0,
            foam: 0.4,
            caustics: 0.2,
            sub_tint: 3.0,
            sub_keep: 0.5,
            sub_tint_max: 12.0,
            outline: true,
        };
        let p = water_params(Some(look));
        assert_eq!(p.absorption, look.absorption);
        assert_eq!(p.shallow, look.shallow);
        assert_eq!(p.deep, look.deep);
        assert_eq!(p.wind, look.wind);
        assert_eq!(p.wind_speed, look.wind_speed);
        assert_eq!(p.swell_amplitude, look.swell_amplitude);
        assert_eq!(p.swell_length, look.swell_length);
        assert_eq!(p.foam, look.foam);
        assert_eq!(p.caustics, look.caustics);
        assert_eq!(p.sub_tint, look.sub_tint);
        assert_eq!(p.sub_keep, look.sub_keep);
        assert_eq!(p.sub_tint_max, look.sub_tint_max);
        assert_eq!(p.outline, look.outline);
    }

    #[test]
    fn the_orbit_point_climbs_from_the_ground_and_never_sinks_below_it() {
        // Following the ground until a key moves it.
        assert_eq!(orbit_height(None, 30.0, 0.0), None);
        // Raised from the seabed, up through the water.
        assert_eq!(orbit_height(None, 30.0, 5.0), Some(35.0));
        assert_eq!(orbit_height(Some(35.0), 30.0, 20.0), Some(55.0));
        // Lowered, it stops on the ground; panning onto higher ground lifts it.
        assert_eq!(orbit_height(Some(35.0), 30.0, -10.0), Some(30.0));
        assert_eq!(orbit_height(Some(35.0), 48.0, 0.0), Some(48.0));
        // The wheel goes down to the seabed only under water.
        assert!(min_zoom(true) < min_zoom(false));
        assert_eq!(min_zoom(false), 20.0);
    }

    /// The wheel alone dives from an orbit point pinned in the air
    /// (`--camera ..,110`): past the closest distance it lowers the point,
    /// which then follows the ground.
    #[test]
    fn the_wheel_lowers_a_raised_orbit_point_into_the_water() {
        let source = nav_source(&ae_nav::scenario::coast_terrain(256));
        let level = source.info.water_level.expect("the coast has water");
        let speed = sim::SimSpeed::default();
        let (w, h) = source.info.extent();
        let start = |pitch: f32| {
            let mut view = TerrainView::new(&source);
            let at = [w * 0.7, h * 0.5, 20.0, 2.474, pitch];
            place_camera(&mut view, Some(at), Some(110.0));
            (view, Zoom::default())
        };
        // A frame of `1 / fps` seconds with `wheel` notches.
        let frame = |(view, zoom): &mut (TerrainView, Zoom), wheel: f32, fps: f32| {
            let events = ae_render::window::WindowEvents {
                wheel,
                ..Default::default()
            };
            let held = HeldKeys::default();
            steer(held, (1600, 900), &events, view, &source, 1.0 / fps, &speed, true, zoom);
        };
        let mut rig = start(1.249);
        frame(&mut rig, 0.0, 60.0);
        assert_eq!((rig.0.camera.distance, rig.0.camera_focus), (20.0, Some(110.0)));

        // A notch glides, and lands at the same height at any frame rate.
        let sunk_by = |fps: f32| {
            let mut rig = start(1.249);
            frame(&mut rig, 1.0, fps);
            let first = 110.0 - rig.0.camera_focus.unwrap();
            for _ in 0..fps as u32 {
                frame(&mut rig, 0.0, fps);
            }
            (first, 110.0 - rig.0.camera_focus.unwrap())
        };
        let ((first, slow), (_, fast)) = (sunk_by(60.0), sunk_by(240.0));
        assert!(first > 0.0 && first < slow * 0.25, "{first} m of {slow} m at once");
        assert!((slow - fast).abs() < 0.01, "{slow} m at 60 fps, {fast} m at 240");

        // A notch every tenth of a second, down into the water.
        let (mut notches, mut eye) = (0, rig.0.eye(&source).y);
        while rig.0.camera_focus.is_some() || rig.0.camera.distance > 5.0 {
            assert!(notches < 60, "the wheel is stuck at {eye} m");
            notches += 1;
            for i in 0..6 {
                frame(&mut rig, if i == 0 { 1.0 } else { 0.0 }, 60.0);
                let next = rig.0.eye(&source).y;
                assert!(next <= eye + 1e-3, "zooming in rose from {eye} m to {next} m");
                eye = next;
            }
        }
        println!("{notches} notches to {eye} m, water at {level} m");
        assert!(eye < level - 2.0, "{eye} m, water at {level} m");

        // Out: the distance alone, the point stays where it is.
        let mut rig = start(1.249);
        frame(&mut rig, -3.0, 60.0);
        assert!(rig.0.camera.distance > 20.0);
        assert_eq!(rig.0.camera_focus, Some(110.0));
        // Looking up, lowering the point would lead away from the view.
        let mut rig = start(-0.733);
        frame(&mut rig, 3.0, 60.0);
        assert_eq!(rig.0.camera_focus, Some(110.0));
    }

    /// The wheel does not swing the view over the generated map's hills
    /// (3 km high): the eye rises for a hill before it reaches it. Lifted by
    /// the ground under it alone, the view tilted by over 10 degrees in one
    /// frame. A pan and an orbit, which meet hills at once, are no worse for
    /// it.
    #[test]
    fn the_wheel_does_not_swing_the_view_over_hills() {
        let heightmap = generate(769, 769, 1);
        let info = TerrainInfo::new(&heightmap, 8.0, 3000.0, 0.0, None);
        let source = TerrainSource::corners(heightmap, info);
        let speed = sim::SimSpeed::default();
        let (w, h) = source.info.extent();
        // The worst tilt in a frame, degrees, over two seconds of `held`, or
        // of ten notches a second in and as many out again (`wheel`).
        let worst = |start: &TerrainView, held: HeldKeys, wheel: bool, ahead: bool| {
            let (mut view, mut zoom) = (*start, Zoom::default());
            let (mut worst, mut before) = (0.0f32, None);
            let frames = if wheel { 600 } else { 120 };
            for frame in 0..frames {
                let notch = if frame < frames / 2 { 1.0 } else { -1.0 };
                let events = ae_render::window::WindowEvents {
                    wheel: if wheel && frame % 6 == 0 { notch } else { 0.0 },
                    ..Default::default()
                };
                let (size, dt) = ((1600, 900), 1.0 / 60.0);
                steer(held, size, &events, &mut view, &source, dt, &speed, true, &mut zoom);
                if !ahead {
                    (view.rise, view.pivot) = (0.0, None);
                }
                let eye = view.eye(&source);
                let ground = source.height_at(Vec2::new(eye.x, eye.z));
                assert!(eye.y >= ground + 3.99, "{} m over the ground", eye.y - ground);
                let to = (eye - view.resolved_camera(&source).target3()).normalize();
                let tilt = to.y.asin().to_degrees();
                worst = worst.max((tilt - before.unwrap_or(tilt)).abs());
                before = Some(tilt);
            }
            worst
        };
        let pan = HeldKeys {
            forward: true,
            ..Default::default()
        };
        let orbit = HeldKeys {
            orbit_right: true,
            ..Default::default()
        };
        // (under, ahead) by the wheel, a pan and an orbit.
        let mut all = [(0.0f32, 0.0f32); 3];
        for pose in 0..3 * 3 * 4 * 2 {
            let mut view = TerrainView::new(&source);
            view.camera.target = Vec2::new(w * (pose % 3 + 1) as f32, h * (pose / 3 % 3 + 1) as f32) / 4.0;
            view.camera.yaw = (pose / 9 % 4) as f32 * 1.6;
            view.camera.pitch = [0.3, 0.75][pose / 36];
            let mut near = view;
            near.camera.distance = 600.0;
            let moves = [
                (view, HeldKeys::default(), true),
                (near, pan, false),
                (near, orbit, false),
            ];
            for (all, (view, held, wheel)) in all.iter_mut().zip(moves) {
                all.0 = all.0.max(worst(&view, held, wheel, false));
                all.1 = all.1.max(worst(&view, held, wheel, true));
            }
        }
        println!("worst degrees in a frame, (under, ahead), by the wheel, a pan, an orbit: {all:.2?}");
        let [(under, ahead), pan, orbit] = all;
        assert!(under > 10.0, "the hills do not lift the eye: {under}");
        // 20 degrees an octave (`Camera::RISE_PER_OCTAVE`), at 1.8 octaves a
        // second, is 0.6 a frame; a notch's glide starts at twice its mean.
        assert!(ahead < 1.2, "{ahead} degrees in a frame");
        assert!(pan.1 <= pan.0 && orbit.1 <= orbit.0, "pan {pan:?}, orbit {orbit:?}");
    }

    /// A pan over the generated map's plateaus (cliffs of 100 to 500 m)
    /// does not throw the camera: the orbit point glides to the ground's
    /// height, and the eye climbs before it meets a cliff. With both on the
    /// ground as it is, the eye jumped by over a fifth of its distance in
    /// one frame.
    #[test]
    fn a_pan_over_cliffs_does_not_throw_the_camera() {
        let heightmap = generate(769, 769, 1);
        let info = TerrainInfo::new(&heightmap, 8.0, 3000.0, 0.0, None);
        let source = TerrainSource::corners(heightmap, info);
        let speed = sim::SimSpeed::default();
        // The eye's largest rise or fall in a frame, as a share of the
        // distance, over 2.4 km across the middle of the map.
        let worst = |distance: f32, yaw: f32, held: HeldKeys, lane: f32, steady: bool| {
            let (mut view, mut zoom) = (TerrainView::new(&source), Zoom::default());
            (view.camera.distance, view.camera.yaw) = (distance, yaw);
            let (forward, right) = view.camera.ground_axes();
            let (go, side) = match (held.forward, held.back) {
                (true, _) => (forward, right),
                (_, true) => (-forward, right),
                _ => (right, forward),
            };
            view.camera.target = Vec2::splat(3072.0) - go * 1200.0 + side * lane;
            let (mut worst, mut before) = (0.0f32, None);
            for _ in 0..(2400.0 * 60.0 / (0.9 * distance)) as u32 {
                let (size, events, dt) = ((1600, 900), Default::default(), 1.0 / 60.0);
                steer(held, size, &events, &mut view, &source, dt, &speed, true, &mut zoom);
                if !steady {
                    (view.rise, view.pivot) = (0.0, None);
                }
                let y = view.eye(&source).y;
                worst = worst.max((y - before.unwrap_or(y)).abs() / distance);
                before = Some(y);
            }
            worst
        };
        let none = HeldKeys::default();
        let pans = [
            HeldKeys { forward: true, ..none },
            HeldKeys { back: true, ..none },
            HeldKeys { right: true, ..none },
        ];
        for distance in [600.0, 1200.0] {
            let (mut raw, mut steady) = (0.0f32, 0.0f32);
            for pose in 0..3 * 4 * 3 {
                let (held, yaw) = (pans[pose % 3], (pose / 3 % 4) as f32 * 0.785);
                let lane = (pose / 12) as f32 * 500.0 - 500.0;
                raw = raw.max(worst(distance, yaw, held, lane, false));
                steady = steady.max(worst(distance, yaw, held, lane, true));
            }
            println!("at {distance} m: {raw:.3} of the distance in a frame on the ground, {steady:.3} steady");
            assert!(raw > 0.2, "the cliffs do not throw the camera: {raw}");
            assert!(steady < 0.06, "{steady} of {distance} m in a frame");
        }
    }

    #[test]
    fn the_spring_is_the_same_at_any_frame_rate_and_settles() {
        let run = |fps: u32, seconds: f32| {
            let mut spring = Spring::default();
            (0..(seconds * fps as f32).round() as u32).for_each(|_| {
                spring.step(100.0, 5.0, 1.0 / fps as f32);
            });
            spring.at
        };
        for seconds in [0.1, 0.4, 0.8] {
            let (slow, fast) = (run(60, seconds), run(240, seconds));
            assert!(
                (slow - fast).abs() < 0.01,
                "{seconds} s: {slow} at 60 fps, {fast} at 240"
            );
        }
        assert!((run(60, 0.8) - 90.0).abs() < 2.0);
        assert_eq!(run(60, 5.0), 100.0);
    }

    #[test]
    fn the_wheel_glides_the_same_at_any_frame_rate() {
        const RANGE: (f32, f32) = (20.0, 10_000.0);
        // One notch in at the first frame, then `seconds` of frames at `fps`.
        let glide = |fps: u32, seconds: f32| {
            let (mut zoom, dt) = (Zoom::default(), 1.0 / fps as f32);
            let mut distance = zoom.step(1000.0, 0.0, dt, RANGE);
            for frame in 0..(seconds * fps as f32).round() as u32 {
                distance = zoom.step(distance, if frame == 0 { 1.0 } else { 0.0 }, dt, RANGE);
            }
            distance
        };
        // A notch does not land in one frame: 0.18 of an octave would switch
        // the finest shadow cascades at once.
        let first = glide(60, 1.0 / 60.0);
        assert!((first / 1000.0).log2().abs() < 0.04, "{first}");
        for seconds in [0.05, 0.1, 0.25] {
            let (slow, fast) = (glide(60, seconds), glide(240, seconds));
            let want = 880.0 * (1000.0f32 / 880.0).powf((-seconds / Zoom::EASE).exp());
            assert!(
                (slow / fast - 1.0).abs() < 1e-4,
                "{seconds} s: {slow} at 60 fps, {fast} at 240"
            );
            assert!((slow / want - 1.0).abs() < 1e-4, "{seconds} s: {slow}, want {want}");
        }
        // Settled within a second, at the aim.
        for fps in [60, 240] {
            assert!((glide(fps, 1.0) / 880.0 - 1.0).abs() < 1e-6, "{fps} fps");
        }
    }

    #[test]
    fn wheel_notches_add_up_and_other_distances_snap() {
        const RANGE: (f32, f32) = (20.0, 10_000.0);
        let mut zoom = Zoom::default();
        let mut distance = zoom.step(1000.0, 0.0, 0.0, RANGE);
        assert_eq!((distance, zoom.settled(distance)), (1000.0, 1000.0));
        // Three notches in three frames, then one out: two in all.
        for wheel in [1.0, 1.0, 1.0, -1.0] {
            distance = zoom.step(distance, wheel, 1.0 / 120.0, RANGE);
        }
        let aim = 1000.0 * 0.88f32 * 0.88;
        assert!(distance > aim * 1.01, "still gliding: {distance}");
        assert!((zoom.settled(distance) / aim - 1.0).abs() < 1e-5);
        for _ in 0..120 {
            distance = zoom.step(distance, 0.0, 1.0 / 120.0, RANGE);
        }
        assert!((distance / aim - 1.0).abs() < 1e-5, "{distance}");
        // The aim stays in range: a spin past the limit glides to it.
        for _ in 0..240 {
            distance = zoom.step(distance, 10.0, 1.0 / 120.0, RANGE);
        }
        assert_eq!(distance, 20.0);
        // A distance set by something else (`--camera`) is taken at once,
        // and the wheel goes on from it.
        distance = zoom.step(400.0, 0.0, 1.0 / 120.0, RANGE);
        assert_eq!((distance, zoom.settled(distance)), (400.0, 400.0));
        distance = zoom.step(distance, -1.0, 1.0 / 120.0, RANGE);
        assert!((zoom.settled(distance) / (400.0 / 0.88) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn water_quality_selects_the_expected_tiers() {
        assert_eq!(Options::default().water_quality, WaterQuality::Full);
        for (quality, reflect, refract) in [
            (WaterQuality::Off, false, false),
            (WaterQuality::M7, false, false),
            (WaterQuality::Reflect, true, false),
            (WaterQuality::Refract, false, true),
            (WaterQuality::Full, true, true),
        ] {
            assert_eq!(
                quality.tiers(),
                ae_render::scene::game::WaterTiers {
                    reflect,
                    refract,
                    waves: quality == WaterQuality::Full,
                    volume: quality == WaterQuality::Full,
                }
            );
        }
    }

    /// A side of the skirmish game begins with an aircraft for twelve units,
    /// unless `--air` says how many.
    #[test]
    fn a_side_begins_with_aircraft_for_its_units() -> Result<()> {
        assert_eq!(aircraft_for(11), [0; 3]);
        assert_eq!(aircraft_for(12), [1, 0, 1]);
        assert_eq!(aircraft_for(60), [3, 2, 2]);
        assert_eq!(aircraft_for(10_000), [50, 50, 6]);
        let air = |args: &str| -> Result<[u64; 3]> {
            let o = parse(args.split_whitespace().map(String::from))?;
            Ok([16, 32, 48].map(|from| o.param2 >> from & 0xFFFF))
        };
        assert_eq!(air("--units 60")?, [3, 2, 2]);
        assert_eq!(air("--battle --units 60")?, [3, 2, 2]);
        assert_eq!(air("--units 60 --air 0")?, [0; 3]);
        assert_eq!(air("--units 60 --air 5,6,7")?, [5, 6, 7]);
        assert_eq!(air("--units 60 --bench live-mech")?, [0; 3]);
        assert!(air("--air 1,2,3,4").is_err() && air("--air x").is_err());
        Ok(())
    }

    /// `--battle3` is `--battle` on the Straits, in any order with the options
    /// that change it.
    #[test]
    fn the_third_battle_is_the_straits() -> Result<()> {
        let of = |args: &str| parse(args.split_whitespace().map(String::from));
        let o = of("--battle3")?;
        assert_eq!((o.map.as_deref(), o.units), (Some(STRAITS), Options::default().units));
        assert_eq!((&o.starts[..], o.camera), (&STRAITS_BASES[..], Some(STRAITS_CAMERA)));
        assert_eq!((o.observer, o.own_bot), (None, true));
        assert_eq!(o.param, Some((o.units as u64) << 40));
        for args in ["--battle3 --units 50 --observer 1", "--observer 1 --units 50 --battle3"] {
            let o = of(args)?;
            assert_eq!((o.units, o.param, o.observer), (50, Some(50 << 40), Some(1)));
        }
        for args in ["--battle3 --battle2", "--battle3 --map skirmish-mesas"] {
            assert!(of(args).is_err(), "{args}");
        }
        Ok(())
    }

    /// Start points given to the sim (`--battle2`'s) replace the map's
    /// own: the skirmish game's bases are those points, allyteam 0's first.
    #[test]
    fn given_start_points_are_the_bases() {
        let _one = ONE_RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
        let starts = vec![[520.0, 1480.0], [1530.0, 610.0]];
        let o = sim::SimOptions {
            map: Map::LandCrossing,
            map_cells: [256; 2],
            units: 8,
            workers: 1,
            quake: 0,
            teams: 2,
            observer: None,
            own_bot: true,
            game: "skirmish".into(),
            mounts: skirmish_mounts(),
            param: Some(8 << 40),
            param2: 0,
            wasm: None,
            loaded_map: None,
            terrain: None,
            starts: starts.clone(),
            models: Vec::new(),
            own_models: None,
            channels: Default::default(),
            load: None,
            saves: Default::default(),
        };
        modules::build_skirmish();
        let mut s = sim::Sim::new(&o, None).expect("the sim");
        s.tick().expect("a tick");
        let bases = s.bases().expect("the match's bases");
        assert_eq!(bases.map(|(x, y)| [x, y]).to_vec(), starts);
        assert_eq!(
            (s.units_of(0).len(), s.units_of(1).len()),
            (9, 9),
            "a factory and 8 units a side"
        );
    }

    /// A map that depends on one of the engine's own packages has its files
    /// under the map's, with no `--packages` that names it.
    #[test]
    fn a_map_brings_what_it_depends_on() {
        let dir = std::env::temp_dir().join(format!("ae-map-depends-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mesas = ae_sim::build::repo_root().join("games/skirmish/maps/mesas");
        for file in ["map.json", "height.png", "types.png"] {
            std::fs::copy(mesas.join(file), dir.join(file)).unwrap();
        }
        let manifest = r#"{"name":"wooded","version":"1","kind":"map","depends":["ae-standard@1"]}"#;
        std::fs::write(dir.join(ae_vfs::MANIFEST), manifest).unwrap();
        let mut o = Options {
            map: Some(dir.to_string_lossy().into()),
            ..Options::default()
        };
        let added = load_own_map(&mut o, true).unwrap();
        let names: Vec<&str> = added.iter().map(|p| &p.name[..]).collect();
        assert_eq!(names, ["ae-standard", "wooded"]);
        assert!(o.mounts.exists("models/props/standard_fir_tree_a.aemodel") && o.loaded_map.is_some());
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// A match (both bots) from the bases of `AE_CENSUS_START` (`battle`,
    /// `battle2`, or the map's own, the default) at `AE_CENSUS_UNITS` a side (default
    /// 10,000) for `AE_CENSUS_TICKS` ticks (default 6,000) at
    /// `AE_CENSUS_WORKERS` (default 4): every 1,500 ticks, each allyteam's
    /// nav agents by mode (idle, waiting, moving, arrived, blocked,
    /// unreachable) and how many of them moved less than a metre since the
    /// last sample. Prints only; units stranded on a mesa show here as
    /// unreachable.
    #[test]
    #[ignore = "a full-scale match: 10,000 a side, minutes in release"]
    fn match_census() {
        use std::collections::BTreeMap;
        let _one = ONE_RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
        let env = |k: &str, d: u64| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let ticks = env("AE_CENSUS_TICKS", 6000);
        let mut o = Options {
            units: env("AE_CENSUS_UNITS", 10_000) as u32,
            workers: env("AE_CENSUS_WORKERS", 4) as usize,
            ..Options::default()
        };
        skirmish_defaults(&mut o, false, false).unwrap();
        load_own_map(&mut o, false).unwrap();
        o.observer = None;
        o.param = Some((o.units as u64).min(0xFFFF) << 40);
        o.starts = match std::env::var("AE_CENSUS_START").as_deref() {
            Ok("battle") => BATTLE_BASES.to_vec(),
            Ok("battle2") => BRIDGE_BASES.to_vec(),
            _ => Vec::new(),
        };
        o.own_bot = true;
        modules::build_skirmish();
        let mut s = sim::Sim::new(&sim_options(&o).unwrap().unwrap(), None).expect("the sim");
        let mut last: BTreeMap<u64, (f32, f32)> = BTreeMap::new();
        for n in 1..=ticks {
            s.tick().unwrap();
            if !n.is_multiple_of(1500) {
                continue;
            }
            let units = s.census();
            for ally in 0..2 {
                let (mut modes, mut still) = ([0u32; 6], 0u32);
                for u in units.iter().filter(|u| u.ally == ally) {
                    modes[(u.mode as usize).min(5)] += 1;
                    still += last
                        .get(&u.entity)
                        .is_some_and(|&(x, y)| (u.x - x).hypot(u.y - y) < 1.0) as u32;
                }
                println!(
                    "tick {n} ally {ally}: idle/waiting/moving/arrived/blocked/unreachable {modes:?}, \
                     moved under 1 m since the last sample {still}"
                );
            }
            last = units.iter().map(|u| (u.entity, (u.x, u.y))).collect();
        }
    }

    /// An order moves only the observer's own units in the current view,
    /// and one picked before an observer change moves none.
    #[test]
    fn an_order_keeps_own_units_and_its_observer_epoch() {
        let _one = ONE_RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
        let o = sim::SimOptions {
            map: Map::LandCrossing,
            map_cells: [256; 2],
            units: 8,
            workers: 1,
            quake: 0,
            teams: 2,
            observer: Some(0),
            own_bot: false,
            game: "skirmish".into(),
            mounts: skirmish_mounts(),
            param: None,
            param2: 0,
            wasm: None,
            loaded_map: None,
            terrain: None,
            starts: Vec::new(),
            models: Vec::new(),
            own_models: None,
            channels: Default::default(),
            load: None,
            saves: Default::default(),
        };
        modules::build_skirmish();
        let mut s = sim::Sim::new(&o, None).expect("the sim");
        s.tick().expect("a tick");
        let view = s.ui_view().expect("an observer view");
        let (own, other) = (s.units_of(0), s.units_of(1));
        assert!(own.len() >= 2 && !other.is_empty(), "own {own:?}, other {other:?}");
        let ids = [own[0], own[1], 999_999, other[0]];
        assert_eq!(
            s.own(&ids).unwrap(),
            [own[0], own[1]],
            "a foreign or unknown id is dropped"
        );
        s.switch_observer(1).expect("observer 1");
        assert!(
            s.own(&own).unwrap().is_empty(),
            "the old observer's units are not the new one's"
        );
        assert_eq!(
            s.ui_view().unwrap().epoch,
            view.epoch + 1,
            "an order from the old observer is dropped"
        );
    }

    /// A spectator has a UI view too, with each new tick: the HUD sends the
    /// module `View` from it (the match clock moved only with the pointer
    /// when a spectator had none).
    #[test]
    fn a_spectator_has_a_ui_view_of_each_tick() {
        let _one = ONE_RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
        let o = sim::SimOptions {
            map: Map::LandCrossing,
            map_cells: [256; 2],
            units: 2,
            workers: 1,
            quake: 0,
            teams: 2,
            observer: None,
            own_bot: false,
            game: "skirmish".into(),
            mounts: skirmish_mounts(),
            param: None,
            param2: 0,
            wasm: None,
            loaded_map: None,
            terrain: None,
            starts: Vec::new(),
            models: Vec::new(),
            own_models: None,
            channels: Default::default(),
            load: None,
            saves: Default::default(),
        };
        modules::build_skirmish();
        let mut s = sim::Sim::new(&o, None).expect("the sim");
        s.tick().expect("a tick");
        let first = s.ui_view().expect("a spectator's view");
        assert_eq!(first.ally, sim::SPECTATOR);
        s.tick().expect("a tick");
        assert_eq!(s.ui_view().expect("a spectator's view").tick, first.tick + 1);
    }

    /// The game UI's screen positions agree with the click path: a ground
    /// point projected through [`hud_camera`] and turned back by
    /// [`ground_at`] lands where it started.
    #[test]
    fn the_hud_camera_projects_what_a_click_picks() {
        let terrain = ae_nav::scenario::coast_terrain(256);
        let cell = terrain.geom.cell_size;
        let source = Arc::new(nav_source(&terrain));
        let mut view = TerrainView::new(&source);
        let (w, h) = source.info.extent();
        view.camera.target = Vec2::new(w * 0.5, h * 0.5);
        view.camera.yaw = 0.7;
        view.camera.pitch = 0.6;
        view.camera.distance = w * 0.4;
        let extent = (1600, 900);
        let camera = hud_camera(&view, &source, extent);
        let mut checked = 0;
        for (dx, dy) in [(0.0, 0.0), (-0.08, 0.05), (0.1, -0.06), (0.04, 0.09)] {
            let point = Vec2::new(w * (0.5 + dx), h * (0.5 + dy));
            let clip = camera.matrix * glam::Vec4::new(point.x, (camera.ground)(point.x, point.y), point.y, 1.0);
            assert!(clip.w > 0.0, "{point} is in front of the camera");
            let [x, y] = [clip.x / clip.w * 0.5 + 0.5, clip.y / clip.w * 0.5 + 0.5];
            if !(0.0..=1.0).contains(&x) || !(0.0..=1.0).contains(&y) {
                continue;
            }
            let back = ground_at(&view, &source, extent, x, y).expect("the ray hits the map");
            assert!(back.distance(point) < cell, "{point} came back as {back}");
            checked += 1;
        }
        assert!(checked >= 3, "only {checked} points were on screen");
    }

    /// The observer's vision hand-off (M16.1): a real sim publishes its
    /// observer's line of sight and explored cells into the feed the
    /// renderer reads, and the scene given that feed shades by vision (the
    /// water pixels are pinned by `ae_render`'s observer baseline).
    #[test]
    fn the_observer_vision_hand_off_publishes_frames() {
        use ae_sdk::vision::{IN_LOS, PREV_LOS};
        let _one = ONE_RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
        let o = sim::SimOptions {
            map: Map::LandCrossing,
            map_cells: [256; 2],
            units: 8,
            workers: 1,
            quake: 0,
            teams: 2,
            observer: Some(0),
            own_bot: false,
            game: "skirmish".into(),
            mounts: skirmish_mounts(),
            param: None,
            param2: 0,
            wasm: None,
            loaded_map: None,
            terrain: None,
            starts: Vec::new(),
            models: Vec::new(),
            own_models: None,
            channels: Default::default(),
            load: None,
            saves: Default::default(),
        };
        let vision = observer_vision(&o).expect("an observer has a vision feed");
        let mut o = o;
        let link = o.render_link().expect("the render link");
        let world = Arc::new(
            ae_store::render::RenderWorld::new(
                Box::new(Arc::new(ae_store::pages::PagePool::reserved(64 << 20))),
                link.components(),
            )
            .expect("a render world"),
        );
        link.attach(world.writer().expect("its writer"));
        modules::build_skirmish();
        let mut s = sim::Sim::new(&o, None).expect("the sim").with_vision(vision.clone());
        s.tick().expect("a tick");
        s.stream(&link, Duration::from_secs_f32(1.0 / 30.0)).expect("a stream");
        let frame = vision.latest().expect("the sim published a vision frame");
        assert_eq!(
            frame.los,
            s.plane(0, IN_LOS),
            "the frame is the observer's line of sight"
        );
        assert_eq!(frame.explored.len(), o.vision_grid().words());
        assert!(frame.los.iter().any(|&w| w != 0), "the observer sees some cells");

        // What a side has explored is the sim's: it grew while nobody
        // watched, and is there after a switch away and back.
        s.switch_observer(1).expect("the other side");
        for _ in 0..60 {
            s.tick().expect("a tick");
        }
        s.switch_observer(0).expect("the first side");
        s.stream(&link, Duration::from_secs_f32(1.0 / 30.0)).expect("a stream");
        let later = vision.latest().expect("a vision frame");
        assert_eq!(later.explored, s.plane(0, PREV_LOS));
        assert!(
            frame.explored.iter().zip(&later.explored).all(|(a, b)| a & !b == 0),
            "nothing is forgotten"
        );

        // The renderer's half: the same feed turns vision shading on.
        let terrain = ae_nav::scenario::coast_terrain(256);
        let source = Arc::new(nav_source(&terrain));
        let view = Arc::new(Mutex::new(TerrainView::new(&source)));
        let ground = ae_render::scene::ground::Ground::new(source, None, false);
        let inputs = ae_render::scene::game::GameInputs::new(ground, view.clone(), true).with_vision(vision);
        use ae_render::scene::EngineSide as _;
        assert!(
            inputs.settings().contains("vision="),
            "the module is told of the feed the sim publishes"
        );
        assert!(view.lock().unwrap().vision, "the view shades by it (on by default)");
    }
}
