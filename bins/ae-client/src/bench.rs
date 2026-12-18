//! `ae-client --bench <scene>|all|list`: GPU and render-CPU times of fixed
//! scenes, offscreen at 1280x720, as `ae_bench` reports (one suite per
//! scene, `gpu-<scene>`, or `gpu-<scene>-hdr10`/`-scrgb` for an HDR run)
//! for `ae-tool bench-diff`.
//!
//! Each scene is a map, a look (tileset), units at a fixed sim tick and a
//! fixed camera or camera path. After `--warmup` frames (the subdivision
//! settles; default 60) and at least a second (GPU clocks) it renders `--frames` frames (default 300) with
//! per-pass GPU timestamps and reports:
//! * time `pass/<name>`: median GPU time per frame, from after the pass's
//!   barriers to its end (since 2026-12-06: before, it began ahead of
//!   them and took in their transitions and the wait for the previous
//!   pass's tail; `bench/results/baseline/` predates the change);
//!   `gpu_total`: the sum of the passes' medians (the per-frame sums'
//!   spread), both without the readback copy only offscreen rendering has;
//! * time `p10/<name>`: the pass's 10th-percentile frame. On a desktop that
//!   draws while the bench runs, another program's work lands inside a
//!   long pass in most frames and the median takes it in (3840x2160,
//!   2026-12-18: the terrain pass's median was 1.8 to 3.6 ms over its
//!   10th percentile of 2.5 to 6.7 ms in 106 of 120 runs, and within
//!   0.2 ms in the rest); the frames it missed are the pass's own time;
//! * time `cpu_frame`: the render thread's CPU time per frame (declare,
//!   prepare, record, submit; the wait for a free frame slot excluded), and
//!   `cpu_record`, the executor's recording and barrier part of it (both
//!   with a 50% `bench-diff` tolerance: they are noisy);
//! * counters `leaves` and `drawn`: CBT leaves and leaves drawn, summed
//!   over the measured frames (deterministic: more is a regression);
//! * info `units_visible` (in the last frame; with models also
//!   `units_cascade0..2`, the model units in each shadow cascade),
//!   `lights` (the clustered lights in view, in the last frame with any),
//!   `frames`, `width`, `height`: the workload; a change means times are
//!   not comparable. Water scenes also report `water_triangles` (the
//!   surface's drawn triangles in the last frame), `water_tier` (0 off,
//!   1 m7, 2 reflect, 3 refract, 4 full) and `reflection_scale` (2 is half
//!   resolution, 1 full).
//!   On a device with `pipelineStatisticsQuery`, each pass that draws
//!   reports its last frame's `stats/<pass>/vertices`, `vertex_invocations`,
//!   `primitives`, `clipped_primitives` (passed by clipping) and
//!   `fragment_invocations`.
//!
//! `--bench-water-quality off|m7|reflect|refract|full` overrides a scene's
//! water tier (the coast scenes default to `full`) and `--bench-reflection
//! half|full` selects the reflection targets' divisor, for the M16.21 tier
//! and reflection comparisons. The client's `--camera X,Z,DIST,YAW,PITCH`
//! replaces a scene's camera, and `--no-shadows` turns the shadows off.
//! `--msaa N` selects the scene sample count. Multisampled records
//! append `-msaaN` to distinguish them from the default single sample.
//! `--set KEY=VALUE` and `--bolts-show N` reach the module as in the window
//! (a record's name does not say so: give each its `--label`), and
//! `--client-module FILE.wasm --content DIR` measures another build of it.
//!
//! `--bench-shadow-pages` is a diagnostic, not a measurement: with the
//! shadows' stats on (`shadows.stats`) it copies their counts to the host
//! after every measured frame and prints, per scene and shadow level, the
//! pages backed and those the sun mask's lookups read
//! (`shadow_pages.rs`). It saves no record: its times are not comparable.
//!
//! `--bench-output sdr|hdr10|scrgb` renders the readback in that encoding
//! (M13: the HDR graph adds `post.encode` and a 10-bit or 16F target); the
//! levels are fixed at the client's 203/361 signal nits, so runs are
//! reproducible whatever the display. `--bench-size WxH` sets the extent
//! (default 1280x720). A non-SDR run's records are named
//! `gpu-<scene>-hdr10` or `gpu-<scene>-scrgb`, so `bench-diff` never pairs
//! them with SDR's. The readback copy's passes (`copy`, `host read`) are
//! reported as `pass/copy` and `pass/host read` with a 50% tolerance: their
//! time follows the host bus, and they are still left out of `gpu_total`,
//! so the total stays comparable with earlier records.
//!
//! Units come from the skirmish game (`games/skirmish` and its content) run
//! headless to tick 300 (once per map, shared by its scenes), as
//! `--capture` does: the scene's units a side, seen by allyteam 0,
//! so only allyteam 1 has a bot (its foxes set off toward allyteam 0's
//! base at once) and allyteam 0's foxes still stand in their disc around
//! its base, under the army camera. A scene with
//! explosions emits that many every frame (warm-up included, so the
//! particle pool is in its steady state when measuring) at seeded places
//! around the camera target; time advances 1/60 s a frame.
//!
//! `battle-mech` is `ae-client --battle` instead: both bots, every unit in
//! its own look (no observer), the skirmish's mechs, the sim still at tick
//! 300, from `--battle`'s camera; `battle2-mech` the same as
//! `ae-client --battle2` (the bases across the river's causeway).
//!
//! The units are the engine's placeholder model but in the `-fox` scenes and `battle-mech`, which draw the content's
//! Fox (`content/models/fox.aemodel`) for every unit look, under each
//! look's model name (the game's units wear mechs), animated by the sim
//! (the clips the scripts and `face` play, their aim turns): the module uploads
//! what changed of the units' layers and custom bones from the render
//! world each new tick (inside `cpu_frame`), and the `units pose` pass
//! poses the rows a view draws (docs/animation.md). They also report
//! `model_setup`, the CPU (and upload) time of building the renderer's
//! model set (`ModelSet::new`: geometry, textures, cull spheres), median
//! of 5. `live-fox` keeps the sim ticking (every second frame, in
//! the `--warmup` frames and the measured ones), each tick streamed into
//! the module's render world on the bench's thread. Info `units`: the rows
//! streamed.

use super::models::{self, ClassModel};
use super::shadow_pages::{self, Probed};
use super::{MapKind, Options, sim_options, terrain_source, units_setup};
use ae_bench::Report;
use ae_bench::diff::Thresholds;
use ae_bench::measure::{Sample, summarise};
use ae_nav::terrain::Terrain;
use ae_render::device::{GpuDevice, GpuInstance};
use ae_render::encode::{DisplayLevels, OutputEncoding};
use ae_render::executor::ExecutorConfig;
use ae_render::scene::{NoAssets, Output, OutputSpec, SceneApp, Tail};
use ae_render::terrain::view::TerrainSource;
use ae_render::thread::{Headless, RenderApp, TargetInfo};
use anyhow::{Context, Result, bail};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

#[derive(Clone)]
pub struct BenchOptions {
    pub target: String,
    pub frames: usize,
    pub warmup: usize,
    pub label: Option<String>,
    pub out: PathBuf,
    pub save: bool,
    /// `--record-threads`.
    pub record_threads: usize,
    /// `--particles-full` (the default), `--particles-half`.
    pub particles_full: bool,
    /// Scene sample count from --msaa.
    pub msaa: u32,
    /// `--no-particle-checkerboard` clears it.
    pub particle_checkerboard: bool,
    /// `--particle-blend`.
    pub particle_blend: &'static str,
    /// `--unit-lod-pixels` (0: every unit model at its full level).
    pub unit_lod_pixels: f32,
    /// `--unit-lod-budget` (0: no triangle budget).
    pub unit_lod_budget: f32,
    /// `--unit-min-pixels`.
    pub unit_min_pixels: f32,
    pub decal_relief: ae_render::decals::DecalReliefSettings,
    pub scar_count: Option<u32>,
    pub scar_spread: Option<f32>,
    /// `--bench-output`: what the readback target encodes (M13).
    pub output: OutputEncoding,
    /// `--bench-size`: the offscreen extent.
    pub size: (u32, u32),
    /// `--bench-water-quality`: the water tier, overriding the scene's own
    /// (the coast scenes default to `full`).
    pub water_quality: Option<super::WaterQuality>,
    /// `--bench-reflection`: the reflection targets' divisor (2 is the
    /// half-resolution default, 1 full).
    pub reflection_scale: u32,
    /// `--camera`: overrides the scene's camera (a fixed path stays fixed,
    /// an orbit turns around it).
    pub camera: Option<[f32; 5]>,
    /// `--no-shadows` clears it.
    pub shadows: bool,
    /// `--bench-shadow-pages`: print the backed and read shadow pages
    /// instead of saving a record.
    pub shadow_pages: bool,
    /// The shadows' level settings (`--shadow-blend`), as the window takes
    /// them.
    pub shadow_lod: String,
    /// `--set`: the module's settings, over the scene's own.
    pub set: String,
    /// `--bolts-show`.
    pub bolts_show: u32,
    /// `--client-module` and `--content`, to measure an older module with
    /// its own content.
    pub client_module: Option<String>,
    pub content: Option<String>,
}

impl Default for BenchOptions {
    fn default() -> Self {
        Self {
            target: String::new(),
            frames: 300,
            warmup: 60,
            label: None,
            out: PathBuf::from("bench/results"),
            save: true,
            record_threads: 1,
            particles_full: true,
            msaa: 1,
            particle_checkerboard: true,
            particle_blend: "packets",
            unit_lod_pixels: 2.0,
            unit_lod_budget: 0.0,
            unit_min_pixels: super::UNIT_MIN_PIXELS,
            decal_relief: Default::default(),
            scar_count: None,
            scar_spread: None,
            output: OutputEncoding::Sdr,
            size: (1280, 720),
            water_quality: None,
            reflection_scale: 2,
            camera: None,
            shadows: true,
            shadow_pages: false,
            shadow_lod: String::new(),
            set: String::new(),
            bolts_show: 0,
            client_module: None,
            content: None,
        }
    }
}

/// The display levels every `--bench-output` run uses (M13 stage 5's
/// reference: 203 nit paper white, 1.778 headroom). Fixed so the numbers do
/// not move with the display the bench runs on.
const BENCH_LEVELS: DisplayLevels = DisplayLevels {
    paper_white: 203.0,
    peak: 361.0,
};

/// Set in the child processes [`run_isolated`] starts.
const CHILD_ENV: &str = "AE_BENCH_SCENE_PROCESS";

/// Several scenes run one process each, with this process's arguments and
/// `--bench <scene>`. In one process the scenes after the heavy ones (the
/// fox and model scenes) measured up to 3x slow in some runs and not in
/// others (`lights-200` 0.75-2.3 ms, its terrain 0.30-0.62 ms), at full
/// clocks and with VRAM to spare; the same scene in a fresh process right
/// after the heavy ones measures 0.76 ms. Two whole runs of one binary
/// flagged 11-13 metrics against each other in one process, 1 as one
/// process per scene. The cause inside the process is not known yet.
fn run_isolated(scenes: &[&Scene]) -> Result<ExitCode> {
    let exe = std::env::current_exe().context("the client's own path")?;
    let args: Vec<String> = std::env::args().skip(1).collect();
    let at = args
        .iter()
        .position(|a| a == "--bench")
        .context("--bench in the arguments")?
        + 1;
    let mut failed = Vec::new();
    for scene in scenes {
        let mut child_args = args.clone();
        child_args[at] = scene.name.to_string();
        let status = std::process::Command::new(&exe)
            .args(&child_args)
            .env(CHILD_ENV, "1")
            .status()
            .with_context(|| format!("run scene {}", scene.name))?;
        if !status.success() {
            failed.push(scene.name);
        }
    }
    println!(
        "{} scenes, one process each; {}",
        scenes.len(),
        if failed.is_empty() {
            "all succeeded".to_string()
        } else {
            format!("failed: {}", failed.join(", "))
        }
    );
    Ok(if failed.is_empty() {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    })
}

/// How the camera moves while measuring.
#[derive(Clone, Copy)]
enum Path {
    Fixed,
    /// One full turn of yaw over the measured frames, around the target.
    Orbit,
}

struct Scene {
    name: &'static str,
    about: &'static str,
    map: MapKind,
    map_cells: i32,
    units: u32,
    tileset: Option<&'static str>,
    camera: [f32; 5],
    path: Path,
    /// Explosions emitted per frame (0: no particle renderer).
    explosions: u32,
    /// The side of the square around the target they scatter over (metres).
    spread: f32,
    /// Every unit the Fox, playing a clip.
    fox: bool,
    /// The sim keeps ticking: a fresh tick every [`LIVE_FRAMES`] frames,
    /// posed and uploaded as when playing.
    live: bool,
    /// Fixed point lights scattered around the target (the clusters'
    /// measure).
    lights: u32,
    /// The Fox models carry a point light each: the pass appends one light
    /// per unit (the models' lights' measure).
    model_lights: bool,
}

/// Frames a tick in the `live` scenes (a 30 Hz sim at 60 frames a second).
const LIVE_FRAMES: usize = 2;

/// The game parameter of `live-fox`: 10,000 foxes a side with the bases on a
/// 2,400 m square, so the two discs start 35 m apart and by tick 300 fight
/// along their edges around (1200, 1200): every tick foxes aim, fire,
/// flinch and fall.
const BATTLE_PARAM: u64 = 2400 << 24 | 10_000 << 40;

/// The passes the offscreen graph adds to copy the image to the host
/// (`TerrainOutput::Readback`): left out of `gpu_total`, since their time
/// follows the host bus (±25% between runs), but reported on their own with
/// that tolerance (the copy is the target's bandwidth measured, M13 stage
/// 7).
const READBACK_PASSES: [&str; 2] = ["copy", "host read"];

/// `bench-diff` tolerance of the readback passes.
const READBACK_TOLERANCE: f64 = 0.5;

/// `bench-diff` tolerance of the CPU times: tens of microseconds, whose
/// medians vary by up to 30% between runs on a desktop (thread migration,
/// clocks), occasionally 60%. They catch large regressions only.
const CPU_TOLERANCE: f64 = 0.5;

/// Absolute GPU time change a pass may show without being a regression
/// (two ticks of a 1 µs timer); only widens the tolerance of short passes.
const SMALL_PASS_NS: f64 = 2_048.0;

/// Minimum warm-up per scene, after the `--warmup` frames.
const WARMUP_SECONDS: f32 = 1.0;

/// Allyteam 0's base on the 2560-cell maps (15% in), the centre of its
/// disc of 10,000 foxes (about 680 m in radius).
const BASE: f32 = 3072.0;
const ARMY: [f32; 5] = [BASE, BASE, 1700.0, 0.4, 0.85];
const CLOSE: [f32; 5] = [BASE, BASE, 500.0, 0.4, 0.6];

const COAST: Scene = Scene {
    name: "water-overview",
    about: "coast and river mouth from the overview camera (1,000 foxes a side at the coast's start points, out of view)",
    map: MapKind::Coast,
    map_cells: 768,
    units: 1_000,
    tileset: Some("temperate"),
    camera: [2910.0, 3520.0, 2200.0, 0.20, 0.85],
    path: Path::Fixed,
    explosions: 0,
    spread: 250.0,
    fox: false,
    live: false,
    lights: 0,
    model_lights: false,
};

const SCAR_CLOSE: Scene = Scene {
    name: "scar-close",
    about: "a fixed scar on dry terrain at close zoom, no particles",
    map: MapKind::Land,
    map_cells: 256,
    units: 0,
    tileset: None,
    camera: [1024.0, 1024.0, 16.0, 0.4, 0.85],
    path: Path::Fixed,
    explosions: 0,
    spread: 120.0,
    fox: false,
    live: false,
    lights: 0,
    model_lights: false,
};

const SCENES: [Scene; 28] = [
    SCAR_CLOSE,
    Scene {
        name: "scar-orbit",
        about: "a fixed scar on dry terrain during a full camera orbit",
        path: Path::Orbit,
        ..SCAR_CLOSE
    },
    Scene {
        name: "scar-far",
        about: "dry terrain from strategic zoom for sparse or dense fixed scars",
        camera: [1024.0, 1024.0, 600.0, 0.4, 0.85],
        ..SCAR_CLOSE
    },
    Scene {
        name: "overview",
        about: "water crossing map, the middle from 3 km (10k units, none under the camera at tick 300), temperate",
        map: MapKind::Water,
        map_cells: 2560,
        units: 10_000,
        tileset: Some("temperate"),
        camera: [10240.0, 10240.0, 3000.0, 0.0, 0.9],
        path: Path::Fixed,
        explosions: 0,
        spread: 600.0,
        fox: false,
        live: false,
        lights: 0,
        model_lights: false,
    },
    Scene {
        name: "army",
        about: "water crossing map, allyteam 0's disc of 10,000 units from above (20k in the match), temperate",
        map: MapKind::Water,
        map_cells: 2560,
        units: 10_000,
        tileset: Some("temperate"),
        camera: ARMY,
        path: Path::Fixed,
        explosions: 0,
        spread: 600.0,
        fox: false,
        live: false,
        lights: 0,
        model_lights: false,
    },
    Scene {
        name: "orbit",
        about: "water crossing map, one orbit around the river at a low angle (10k units in the match), temperate",
        map: MapKind::Water,
        map_cells: 2560,
        units: 10_000,
        tileset: Some("temperate"),
        camera: [10320.0, 13200.0, 1500.0, 0.0, 0.45],
        path: Path::Orbit,
        explosions: 0,
        spread: 600.0,
        fox: false,
        live: false,
        lights: 0,
        model_lights: false,
    },
    Scene {
        name: "close",
        about: "water crossing map, close-up of the ground at allyteam 0's base, no units, temperate",
        map: MapKind::Water,
        map_cells: 2560,
        units: 0,
        tileset: Some("temperate"),
        camera: CLOSE,
        path: Path::Fixed,
        explosions: 0,
        spread: 600.0,
        fox: false,
        live: false,
        lights: 0,
        model_lights: false,
    },
    Scene {
        name: "palette",
        about: "as close, with the per-material palette instead of a tileset",
        map: MapKind::Water,
        map_cells: 2560,
        units: 0,
        tileset: None,
        camera: CLOSE,
        path: Path::Fixed,
        explosions: 0,
        spread: 600.0,
        fox: false,
        live: false,
        lights: 0,
        model_lights: false,
    },
    Scene {
        name: "battle",
        about: "as army, closer, with 2 explosions a frame among the units (about 40k live particles; each leaves a scorch mark, so about 700 decals by the end)",
        map: MapKind::Water,
        map_cells: 2560,
        units: 10_000,
        tileset: Some("temperate"),
        camera: [BASE, BASE, 900.0, 0.4, 0.7],
        path: Path::Fixed,
        explosions: 2,
        spread: 600.0,
        fox: false,
        live: false,
        lights: 0,
        model_lights: false,
    },
    Scene {
        name: "scorched",
        about: "as battle without units, close (120 m), its 2 explosions a frame over 100 m: overlapping scorch marks fill most of the view (the decals' measure)",
        map: MapKind::Water,
        map_cells: 2560,
        units: 0,
        tileset: Some("temperate"),
        camera: [BASE, BASE, 120.0, 0.4, 0.7],
        path: Path::Fixed,
        explosions: 2,
        spread: 100.0,
        fox: false,
        live: false,
        lights: 0,
        model_lights: false,
    },
    Scene {
        name: "army-fox",
        about: "as army, the 10,000 Foxes (1,728 vertices, 24 joints) animated by the sim",
        map: MapKind::Water,
        map_cells: 2560,
        units: 10_000,
        tileset: Some("temperate"),
        camera: ARMY,
        path: Path::Fixed,
        explosions: 0,
        spread: 600.0,
        fox: true,
        live: false,
        lights: 0,
        model_lights: false,
    },
    Scene {
        name: "army-model-lights",
        about: "as army-fox, each Fox carrying a point light: the pass appends one light per unit in view",
        map: MapKind::Water,
        map_cells: 2560,
        units: 10_000,
        tileset: Some("temperate"),
        camera: ARMY,
        path: Path::Fixed,
        explosions: 0,
        spread: 600.0,
        fox: true,
        live: false,
        lights: 0,
        model_lights: true,
    },
    Scene {
        name: "live-fox",
        about: "the battle: 10,000 foxes a side, the bases closer, the two discs meeting; the sim running, a tick every second frame, its animation records packed and uploaded",
        map: MapKind::Water,
        map_cells: 2560,
        units: 10_000,
        tileset: Some("temperate"),
        camera: [1200.0, 1200.0, 1800.0, 0.4, 0.85],
        path: Path::Fixed,
        explosions: 0,
        spread: 600.0,
        fox: true,
        live: true,
        lights: 0,
        model_lights: false,
    },
    Scene {
        name: "battle-mech",
        about: "as ae-client --battle: 10,000 mechs a side (the skirmish models) at tick 300 on a 3,600 m square, every unit in its own look, the sim still; from --battle's camera",
        map: MapKind::Water,
        map_cells: 2560,
        units: 10_000,
        tileset: Some("temperate"),
        camera: super::BATTLE_CAMERA,
        path: Path::Fixed,
        explosions: 0,
        spread: 600.0,
        fox: false,
        live: false,
        lights: 0,
        model_lights: false,
    },
    Scene {
        name: "battle2-mech",
        about: "as ae-client --battle2: 10,000 mechs a side at tick 300, the bases either side of the causeway over the water map's river, every unit in its own look, the sim still; from --battle2's camera",
        map: MapKind::Water,
        map_cells: 2560,
        units: 10_000,
        tileset: Some("temperate"),
        camera: super::BRIDGE_CAMERA,
        path: Path::Fixed,
        explosions: 0,
        spread: 600.0,
        fox: false,
        live: false,
        lights: 0,
        model_lights: false,
    },
    Scene {
        name: "near-fox",
        about: "as army-fox, closer (fewer units, larger on screen)",
        map: MapKind::Water,
        map_cells: 2560,
        units: 10_000,
        tileset: Some("temperate"),
        camera: [BASE, BASE, 600.0, 0.4, 0.7],
        path: Path::Fixed,
        explosions: 0,
        spread: 600.0,
        fox: true,
        live: false,
        lights: 0,
        model_lights: false,
    },
    Scene {
        name: "lights-200",
        about: "as battle without explosions, 200 fixed point lights over 800 m around the target (ranges 15-45 m)",
        map: MapKind::Water,
        map_cells: 2560,
        units: 10_000,
        tileset: Some("temperate"),
        camera: [BASE, BASE, 900.0, 0.4, 0.7],
        path: Path::Fixed,
        explosions: 0,
        spread: 600.0,
        fox: false,
        live: false,
        lights: 200,
        model_lights: false,
    },
    Scene {
        name: "lights-1000",
        about: "as lights-200 with 1000 lights",
        map: MapKind::Water,
        map_cells: 2560,
        units: 10_000,
        tileset: Some("temperate"),
        camera: [BASE, BASE, 900.0, 0.4, 0.7],
        path: Path::Fixed,
        explosions: 0,
        spread: 600.0,
        fox: false,
        live: false,
        lights: 1000,
        model_lights: false,
    },
    Scene {
        name: "lights-4000",
        about: "as lights-200 with 4000 lights",
        map: MapKind::Water,
        map_cells: 2560,
        units: 10_000,
        tileset: Some("temperate"),
        camera: [BASE, BASE, 900.0, 0.4, 0.7],
        path: Path::Fixed,
        explosions: 0,
        spread: 600.0,
        fox: false,
        live: false,
        lights: 4000,
        model_lights: false,
    },
    Scene {
        name: "lights-low",
        about: "1000 lights as lights-1000, the camera low (600 m, pitch 0.3: the view reaches far into the distance)",
        map: MapKind::Water,
        map_cells: 2560,
        units: 10_000,
        tileset: Some("temperate"),
        camera: [BASE, BASE, 600.0, 0.4, 0.3],
        path: Path::Fixed,
        explosions: 0,
        spread: 600.0,
        fox: false,
        live: false,
        lights: 1000,
        model_lights: false,
    },
    Scene {
        name: "cliffs",
        about: "generated 1024 map, steep cliffs at a low angle, temperate",
        map: MapKind::Generated,
        map_cells: 1024,
        units: 0,
        tileset: Some("temperate"),
        camera: [4100.0, 4100.0, 900.0, 0.6, 0.45],
        path: Path::Fixed,
        explosions: 0,
        spread: 600.0,
        fox: false,
        live: false,
        lights: 0,
        model_lights: false,
    },
    Scene {
        name: "scan-close",
        about: "as close, with the scanned tileset (mars)",
        map: MapKind::Water,
        map_cells: 2560,
        units: 0,
        tileset: Some("mars"),
        camera: CLOSE,
        path: Path::Fixed,
        explosions: 0,
        spread: 600.0,
        fox: false,
        live: false,
        lights: 0,
        model_lights: false,
    },
    Scene {
        name: "scan-cliffs",
        about: "as cliffs, with the scanned tileset (mars)",
        map: MapKind::Generated,
        map_cells: 1024,
        units: 0,
        tileset: Some("mars"),
        camera: [4100.0, 4100.0, 900.0, 0.6, 0.45],
        path: Path::Fixed,
        explosions: 0,
        spread: 600.0,
        fox: false,
        live: false,
        lights: 0,
        model_lights: false,
    },
    COAST,
    Scene {
        name: "water-close",
        about: "coast shelf and shallows from a low camera",
        camera: [2580.0, 3650.0, 230.0, 0.10, 0.26],
        ..COAST
    },
    Scene {
        name: "water-under",
        about: "below the coast surface",
        camera: [4816.0, 2800.0, 22.0, 0.10, -1.00],
        ..COAST
    },
    Scene {
        name: LASERS,
        about: "the beams' test range (`--set beams.show=N`, 100 without it), particles and decals on, no units in view",
        map: MapKind::Water,
        map_cells: 2560,
        units: 4,
        tileset: Some("temperate"),
        camera: [1780.0, 1775.0, 130.0, 0.6, 0.7],
        path: Path::Fixed,
        explosions: 0,
        spread: 600.0,
        fox: false,
        live: false,
        lights: 0,
        model_lights: false,
    },
    Scene {
        name: LIVE_MECH,
        about: "as ae-client --battle with 1,000 mechs a side where they fight: the sim running, a tick every second frame, particles and decals on",
        map: MapKind::Water,
        map_cells: 2560,
        units: 1_000,
        tileset: Some("temperate"),
        camera: [1800.0, 1800.0, 500.0, 0.6, 0.8],
        path: Path::Fixed,
        explosions: 0,
        spread: 600.0,
        fox: false,
        live: true,
        lights: 0,
        model_lights: false,
    },
];

/// The scenes of weapon fire: particles and decals are drawn without any
/// explosion of the bench's own.
const LASERS: &str = "lasers";
const LIVE_MECH: &str = "live-mech";
/// The tick `live-mech` starts at: the two sides are in range.
const LIVE_MECH_TICK: u64 = 2600;

fn options_for(scene: &Scene, b: &BenchOptions, fox: Option<Vec<ClassModel>>) -> Result<Options> {
    let mut o = Options {
        units: scene.units,
        client_module: b.client_module.clone(),
        content: b.content.clone(),
        bolts_show: b.bolts_show,
        ..Default::default()
    };
    // The module takes a key's first line: the scene's own come last.
    o.set += &b.set;
    if scene.name == LASERS {
        o.set += "beams.show=100\n";
    }
    if scene.name == "battle-mech" || scene.name == LIVE_MECH {
        // As `ae-client --battle`: both bots, every unit in its own look.
        super::skirmish_defaults(&mut o, true, false)?;
        o.observer = None;
        o.own_bot = true;
        o.param = Some(super::BATTLE_SIDE << 24 | (o.units as u64) << 40);
    } else if scene.name == "battle2-mech" {
        // As `ae-client --battle2`: the bases from the start points.
        super::skirmish_defaults(&mut o, true, false)?;
        o.observer = None;
        o.own_bot = true;
        o.param = Some((o.units as u64) << 40);
        o.starts = super::BRIDGE_BASES.to_vec();
    } else if o.units > 0 {
        // Seen by allyteam 0: only allyteam 1 has a bot.
        super::skirmish_defaults(&mut o, false, true)?;
        o.observer = Some(0);
        if let Some(models) = fox.filter(|_| scene.fox) {
            o.models = models;
        }
        if scene.name == "live-fox" {
            o.param = Some(BATTLE_PARAM);
        }
    }
    o.particles_full = b.particles_full;
    o.msaa = b.msaa;
    o.particle_checkerboard = b.particle_checkerboard;
    o.particle_blend = b.particle_blend;
    o.unit_lod_pixels = b.unit_lod_pixels;
    o.unit_lod_budget = b.unit_lod_budget;
    o.unit_min_pixels = b.unit_min_pixels;
    o.decal_relief = b.decal_relief;
    if scene.name.starts_with("scar-") || b.scar_count.is_some() {
        o.particles = false;
    }
    o.map = scene.map;
    o.water_quality = b.water_quality.unwrap_or(if matches!(scene.map, MapKind::Coast) {
        super::WaterQuality::Full
    } else {
        super::WaterQuality::M7
    });
    o.reflection_scale = b.reflection_scale;
    o.map_cells = scene.map_cells;
    o.tileset = scene.tileset.map(str::to_string);
    o.camera = Some(b.camera.unwrap_or(scene.camera));
    o.shadows = b.shadows;
    o.shadow_lod = b.shadow_lod.clone();
    if scene.name == "water-under" {
        // The eye is about 3 m below the 42 m surface, facing up into it.
        o.camera_focus = Some(57.5);
    }
    o.quake = 0;
    o.ticks = if scene.name == LIVE_MECH {
        LIVE_MECH_TICK as _
    } else {
        300
    };
    Ok(o)
}

/// The terrain of a map and its nav terrain, built once per map.
type Sources = BTreeMap<(u8, i32), (Arc<TerrainSource>, Option<Arc<Terrain>>)>;

/// A scene's sim at its tick, built once per map and unit set.
type Sims = BTreeMap<(u8, i32, u32, bool), super::sim::Sim>;

/// Map sources and sims, built once per map.
#[derive(Default)]
struct Cache {
    sources: Sources,
    sims: Sims,
    /// The content's fox for the skirmish looks, and the same with a light.
    fox: Option<Vec<ClassModel>>,
    fox_light: Option<Vec<ClassModel>>,
}

impl Cache {
    fn source(&mut self, o: &Options) -> Result<Arc<TerrainSource>> {
        let key = (o.map as u8, o.map_cells);
        if let std::collections::btree_map::Entry::Vacant(e) = self.sources.entry(key) {
            let (source, nav) = terrain_source(o)?;
            e.insert((Arc::new(source), nav));
        }
        Ok(self.sources[&key].0.clone())
    }

    /// The sim at tick `o.ticks` (it only streams from here, which
    /// changes nothing of it).
    fn sim(&mut self, o: &Options) -> Result<Option<&mut super::sim::Sim>> {
        let Some(s) = sim_options(o) else { return Ok(None) };
        let key = (o.map as u8, o.map_cells, o.units, !o.models.is_empty());
        if let std::collections::btree_map::Entry::Vacant(e) = self.sims.entry(key) {
            let started = Instant::now();
            let mut sim = super::sim::Sim::new(&s, None)?;
            for _ in 0..o.ticks {
                sim.tick()?;
            }
            eprintln!("sim: tick {} in {:.1} s", o.ticks, started.elapsed().as_secs_f32());
            e.insert(sim);
        }
        Ok(self.sims.get_mut(&key))
    }
}

fn select_scenes(target: &str) -> Result<Vec<&'static Scene>> {
    if target == "all" {
        return Ok(SCENES.iter().collect());
    }
    target
        .split(',')
        .map(|name| {
            SCENES
                .iter()
                .find(|s| s.name == name)
                .with_context(|| format!("unknown scene `{name}` (try --bench list)"))
        })
        .collect()
}

pub fn run(b: &BenchOptions) -> Result<ExitCode> {
    if b.target == "list" {
        for s in &SCENES {
            println!("{:<10} {}", s.name, s.about);
        }
        return Ok(ExitCode::SUCCESS);
    }
    let scenes = select_scenes(&b.target)?;
    anyhow::ensure!(b.frames >= 10, "--frames must be at least 10");
    if scenes.len() > 1 && std::env::var_os(CHILD_ENV).is_none() {
        return run_isolated(&scenes);
    }

    let instance = Arc::new(GpuInstance::new(&[], None)?);
    let gpu = Arc::new(GpuDevice::new(instance.clone(), None)?);
    if gpu.timestamp_period <= 0.0 {
        bail!("{} has no graphics timestamps", gpu.device_name);
    }
    eprintln!("device {}", gpu.device_name);
    let mut cache = Cache::default();
    let mut reports = Vec::new();
    for scene in scenes {
        let report = measure(&gpu, &mut cache, scene, b)?;
        report.print();
        if b.save && !b.shadow_pages {
            let label = b.label.as_deref().unwrap_or(&report.commit);
            println!("saved {}", report.save(&b.out, label)?.display());
        }
        reports.push(report);
    }
    drop(gpu);
    let (errors, warnings) = (instance.counters.errors(), instance.counters.warnings());
    println!(
        "{} scenes; {}",
        reports.len(),
        super::validation_text(instance.validation, errors, warnings)
    );
    Ok(if errors + warnings > 0 {
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    })
}

fn ns(sample_ms: &mut [f64]) -> Sample {
    for v in sample_ms.iter_mut() {
        *v *= 1e6;
    }
    summarise(sample_ms)
}

fn measure(gpu: &Arc<GpuDevice>, cache: &mut Cache, scene: &Scene, b: &BenchOptions) -> Result<Report> {
    if scene.fox && cache.fox.is_none() {
        let content = [std::path::PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../games/skirmish/content"
        ))];
        cache.fox = Some(super::fox_looks(&content)?);
    }
    if scene.model_lights && cache.fox_light.is_none() {
        // One lit model, shared by the looks.
        let looks = cache.fox.clone().unwrap_or_default();
        let lit = models::with_light(looks.first().context("no content fox")?.clone())?.model;
        cache.fox_light = Some(
            looks
                .into_iter()
                .map(|m| ClassModel {
                    model: lit.clone(),
                    ..m
                })
                .collect(),
        );
    }
    let fox = if scene.model_lights {
        cache.fox_light.clone()
    } else {
        cache.fox.clone()
    };
    let mut o = options_for(scene, b, fox)?;
    let source = cache.source(&o)?;
    // The explosions are the module's (`particles.*` settings): the scene's
    // per frame, seeded as this bench's were, or the scars once. Particles
    // and decals are drawn only with them, as before.
    let scar_count = b.scar_count.unwrap_or(u32::from(scene.name.starts_with("scar-")));
    let fire = scene.name == LASERS || scene.name == LIVE_MECH;
    let effects = scene.explosions > 0 || scar_count > 0 || fire;
    o.particles &= effects;
    o.decals &= effects;
    o.explode = scar_count;
    o.lights = scene.lights;
    let mut inputs = super::scene_inputs(source.clone(), &o, true)?;
    let per_frame = if scar_count == 0 { scene.explosions } else { 0 };
    let scar_spread = b
        .scar_spread
        .unwrap_or(if scar_count == 1 { 0.0 } else { scene.spread });
    inputs.options += &format!(
        "particles.per_frame={per_frame}\nparticles.per_frame_spread={}\nparticles.spread={scar_spread}\n",
        scene.spread
    );
    // The units: the render world the sim streams into once the module
    // has it (a live scene's sim ticks on).
    let mut link = None;
    let mut live = None;
    let channels = ae_store::channel::Channels::new();
    if let Some(mut s) = sim_options(&o) {
        s.channels = channels.clone();
        let l = s.render_link()?;
        inputs = inputs.with_units(units_setup(&s, l.clone(), o.unit_min_pixels)?);
        if scene.live {
            let mut sim = super::sim::Sim::new(&s, None)?;
            for _ in 0..o.ticks {
                sim.tick()?;
            }
            live = Some(sim);
        }
        link = Some(l);
    }
    let view = inputs.view.clone();
    let spec = OutputSpec {
        encoding: b.output,
        levels: BENCH_LEVELS,
        working: o.working_space,
        gamut: b.output.default_gamut(),
    };
    if b.shadow_pages {
        inputs.options += "shadows.stats=1\n";
    }
    let (_, module) = crate::client_module(&o)?;
    let mut app = Probed::new(
        SceneApp::new(
            module,
            Tail::new(Output::Readback, spec),
            Box::new(inputs),
            Box::new(NoAssets),
        )
        .with_content(crate::content_reader(&o)?, channels),
        b.shadow_pages,
    );
    let extent = ash::vk::Extent2D {
        width: b.size.0,
        height: b.size.1,
    };
    let target = TargetInfo {
        extent,
        format: ash::vk::Format::R8G8B8A8_SRGB,
        color_space: ash::vk::ColorSpaceKHR::SRGB_NONLINEAR,
    };
    let config = ExecutorConfig {
        frames_in_flight: 2,
        profile: true,
        record_threads: b.record_threads,
        ..ExecutorConfig::default()
    };
    let mut headless = Headless::new(gpu, &mut app, target, config)?;
    let mut units = 0;
    if let Some(link) = &link {
        let sim = match live.as_mut() {
            Some(sim) => Some(sim),
            None => cache.sim(&o)?,
        };
        if let Some(sim) = sim {
            sim.stream(link, std::time::Duration::ZERO)?;
            units = sim.streamed.rows;
        }
    }
    let mut tick_live = |frame: usize| -> Result<()> {
        let (Some(sim), Some(link)) = (live.as_mut().filter(|_| frame.is_multiple_of(LIVE_FRAMES)), &link) else {
            return Ok(());
        };
        sim.tick()?;
        sim.stream(link, std::time::Duration::ZERO)
    };
    let yaw0 = scene.camera[3];
    let set_frame = |i: usize, total: usize| {
        if let Path::Orbit = scene.path {
            view.lock().unwrap().camera.yaw = yaw0 + std::f32::consts::TAU * i as f32 / total as f32;
        }
    };
    set_frame(0, b.frames);
    let warm = Instant::now();
    while warm.elapsed().as_secs_f32() < WARMUP_SECONDS {
        headless.frames(&mut app, 1)?;
    }
    for warm_frame in 0..b.warmup {
        tick_live(warm_frame)?;
        headless.frames(&mut app, 1)?;
    }
    headless.take_gpu_frames();
    let (mut cpu_frame, mut cpu_record) = (Vec::with_capacity(b.frames), Vec::with_capacity(b.frames));
    let mut gpu_frames = Vec::with_capacity(b.frames);
    let mut pages = Vec::new();
    for i in 0..b.frames {
        set_frame(i, b.frames);
        tick_live(i)?;
        let started = Instant::now();
        headless.frames(&mut app, 1)?;
        let elapsed = started.elapsed().as_secs_f64() * 1e3;
        let e = headless.stats();
        cpu_frame.push((elapsed - e.wait_ms as f64).max(0.0));
        cpu_record.push(e.record_ms as f64);
        gpu_frames.extend(headless.take_gpu_frames());
        if b.shadow_pages {
            headless.wait()?;
            pages.extend(app.frame());
        }
    }
    headless.wait()?;
    if b.shadow_pages {
        shadow_pages::print(scene.name, &pages);
    }
    let names = headless.stats().pass_names;
    let statistics = headless.pass_statistics();
    gpu_frames.retain(|f| f.len() == names.len());
    anyhow::ensure!(
        gpu_frames.len() >= b.frames / 2,
        "only {} of {} frames have GPU timestamps",
        gpu_frames.len(),
        b.frames
    );
    drop(headless);
    RenderApp::destroy(&mut app, gpu);

    // An HDR run is its own record (`gpu-<scene>-hdr10`, `-scrgb`): HDR10
    // has SDR's 4 B/px, so the workload info alone would not keep
    // `bench-diff` from comparing it with an SDR record.
    let suffix = match b.output {
        OutputEncoding::Sdr => "",
        OutputEncoding::Hdr10Pq => "-hdr10",
        OutputEncoding::ScRgb => "-scrgb",
    };
    let samples = if b.msaa > 1 {
        format!("-msaa{}", b.msaa)
    } else {
        String::new()
    };
    let mut report = Report::new(&format!("gpu-{}{suffix}{samples}", scene.name));
    if let Some(s) = sim_options(&o).filter(|_| scene.fox) {
        report.time_with_tolerance("model_setup", model_setup(gpu, &s)?, CPU_TOLERANCE);
    }
    if units > 0 {
        report.info("units", units as u64, "");
    }
    // The last frame's pipeline statistics of each pass that draws (info:
    // the workload the times come from).
    for (name, s) in names.iter().zip(&statistics) {
        if s.vertex_invocations == 0 {
            continue;
        }
        for (counter, value) in [
            ("vertices", s.vertices),
            ("vertex_invocations", s.vertex_invocations),
            ("primitives", s.primitives),
            ("clipped_primitives", s.clipping_primitives),
            ("fragment_invocations", s.fragment_invocations),
        ] {
            report.info(&format!("stats/{name}/{counter}"), value, "");
        }
    }
    let counted: Vec<bool> = names.iter().map(|n| !READBACK_PASSES.contains(&n.as_str())).collect();
    // Each pass's median and its 10th-percentile frame (`ns` sorts).
    let passes: Vec<(&String, Sample, f64)> = names
        .iter()
        .enumerate()
        .filter(|(p, _)| counted[*p])
        .map(|(p, name)| {
            let mut times: Vec<f64> = gpu_frames.iter().map(|f| f[p] as f64).collect();
            let sample = ns(&mut times);
            (name, sample, times[((times.len() - 1) as f64 * 0.1).round() as usize])
        })
        .collect();
    // `gpu_total` is the sum of the passes' medians. The median of each
    // frame's sum moved 10-13% between runs while every pass agreed within
    // 2%: single passes spike in some frames (`terrain lod` ±79%), so the
    // sum's median falls between modes. The per-frame sums still give the
    // spread.
    let mut total: Vec<f64> = gpu_frames
        .iter()
        .map(|f| {
            f.iter()
                .zip(&counted)
                .filter(|(_, c)| **c)
                .map(|(&ms, _)| ms as f64)
                .sum()
        })
        .collect();
    let per_frame = ns(&mut total);
    let summed = Sample {
        median_ns: passes.iter().map(|(_, s, _)| s.median_ns).sum(),
        min_ns: passes.iter().map(|(_, s, _)| s.min_ns).sum(),
        ..per_frame
    };
    report.time("gpu_total", summed);
    for (name, sample, low) in passes {
        for (metric, sample) in [
            ("pass", sample),
            (
                "p10",
                Sample {
                    median_ns: low,
                    spread: 0.0,
                    ..sample
                },
            ),
        ] {
            // GPU timers tick in about a microsecond: allow a couple of ticks.
            let tolerance = SMALL_PASS_NS / sample.median_ns.max(1.0);
            if tolerance > Thresholds::default().time {
                report.time_with_tolerance(&format!("{metric}/{name}"), sample, tolerance);
            } else {
                report.time(&format!("{metric}/{name}"), sample);
            }
        }
    }
    // The readback copy, on its own: outside `gpu_total` (host bus), but
    // measured for the target's bandwidth (M13 stage 7).
    for (p, name) in names.iter().enumerate().filter(|(p, _)| !counted[*p]) {
        let mut times: Vec<f64> = gpu_frames.iter().map(|f| f[p] as f64).collect();
        report.time_with_tolerance(&format!("pass/{name}"), ns(&mut times), READBACK_TOLERANCE);
    }
    report.info("bytes_per_pixel", b.output.bytes_per_pixel(), "B/px");
    report.time_with_tolerance("cpu_frame", ns(&mut cpu_frame), CPU_TOLERANCE);
    report.time_with_tolerance("cpu_record", ns(&mut cpu_record), CPU_TOLERANCE);
    // The counts master read back (terrain leaves, units visible and per
    // cascade, water triangles, lights listed, animation uploads) are on
    // the missing-data list (`docs/GAME_RENDERING.md`).
    report.info(
        "water_tier",
        match o.water_quality {
            super::WaterQuality::Off => 0,
            super::WaterQuality::M7 => 1,
            super::WaterQuality::Reflect => 2,
            super::WaterQuality::Refract => 3,
            super::WaterQuality::Full => 4,
        },
        "off=0 m7=1 reflect=2 refract=3 full=4",
    );
    report.info("reflection_scale", o.reflection_scale as u64, "divisor");
    report.info("frames", b.frames as u64, "");
    report.info("width", extent.width as u64, "px");
    report.info("height", extent.height as u64, "px");
    Ok(report)
}

/// `ModelSet::new` for the scene's classes and units, 5 times.
fn model_setup(gpu: &Arc<GpuDevice>, s: &super::sim::SimOptions) -> Result<Sample> {
    let classes = s.classes().len();
    let per_class = models::per_class(&s.models, classes, s.observer.map(|_| classes - 2));
    // The textures register in a registry of their own, made outside the
    // timing (its queued writes are never flushed: nothing draws).
    let mut bindless = ae_render::bindless::Bindless::new(gpu, 1)?;
    let mut times = Vec::new();
    for _ in 0..5 {
        let started = Instant::now();
        let mut set = ae_render::models::ModelSet::new(
            gpu,
            &mut bindless,
            &per_class,
            s.unit_capacity(),
            ae_render::units::MAX_CLASSES,
        )?;
        times.push(started.elapsed().as_secs_f64() * 1e3);
        set.destroy(gpu);
    }
    bindless.destroy(gpu);
    Ok(ns(&mut times))
}

#[cfg(test)]
mod water_scenes {
    use super::*;
    use crate::place_camera;
    use ae_render::terrain::view::TerrainView;

    #[test]
    fn declares_three_distinct_coast_camera_fixtures() {
        let scenes = select_scenes("water-overview,water-close,water-under").unwrap();
        let options = BenchOptions::default();
        let cameras = scenes
            .iter()
            .map(|scene| {
                let o = options_for(scene, &options, None).unwrap();
                assert!(matches!(o.map, MapKind::Coast));
                assert_eq!(o.water_quality, crate::WaterQuality::Full);
                assert!(o.units > 0);
                assert_eq!(o.camera_focus.is_some(), scene.name == "water-under");
                if scene.name == "water-under" {
                    let (source, _) = crate::terrain_source(&o).unwrap();
                    let source = Arc::new(source);
                    let mut view = TerrainView::new(&source);
                    place_camera(&mut view, o.camera, o.camera_focus);
                    let camera = view.resolved_camera(&source);
                    let eye = camera.eye(|xz| source.height_at(xz));
                    let depth = source.info.water_level.unwrap() - eye.y;
                    assert!((depth - 3.0).abs() < 0.2, "underwater camera depth: {depth}");
                }
                o.camera.unwrap()
            })
            .collect::<Vec<_>>();
        assert!(cameras.windows(2).all(|pair| pair[0][2] > pair[1][2]));
        assert!(cameras[2][4] < 0.0);
        assert!(
            select_scenes("all")
                .unwrap()
                .iter()
                .any(|scene| scene.name == "water-under")
        );
    }
}
