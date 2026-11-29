//! `ae-client --bench <scene>|all|list`: GPU and render-CPU times of fixed
//! scenes, offscreen at 1280x720, as `ae_bench` reports (one suite per
//! scene, `gpu-<scene>`, or `gpu-<scene>-hdr10`/`-scrgb` for an HDR run)
//! for `ae-tool bench-diff`.
//!
//! Each scene is a map, a look (tileset), units at a fixed sim tick and a
//! fixed camera or camera path. After `--warmup` frames (the subdivision
//! settles; default 60) and at least a second (GPU clocks) it renders `--frames` frames (default 300) with
//! per-pass GPU timestamps and reports:
//! * time `pass/<name>`: median GPU time per frame; `gpu_total`: the sum of
//!   the passes' medians (the per-frame sums' spread), both without
//!   the readback copy only offscreen rendering has;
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
//!
//! `--bench-water-quality off|m7|reflect|refract|full` overrides a scene's
//! water tier (the coast scenes default to `full`) and `--bench-reflection
//! half|full` selects the reflection targets' divisor, for the M16.21 tier
//! and reflection comparisons.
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
//! `--capture` does: half of the scene's units a side, seen by allyteam 0,
//! so only allyteam 1 has a bot (its foxes set off toward allyteam 0's
//! base at once) and allyteam 0's foxes still stand in their disc around
//! its base, under the army camera. A scene with
//! explosions emits that many every frame (warm-up included, so the
//! particle pool is in its steady state when measuring) at seeded places
//! around the camera target; time advances 1/60 s a frame.
//!
//! The units are darts but in the `-fox` scenes, which draw the content's
//! Fox (`content/models/fox.aemodel`), animated by the sim (the clips the
//! foxes' scripts and `face` play, their aim turns): the client packs
//! every unit's channels into animation records and the `units pose` pass
//! evaluates their clips and builds every palette each frame. They also
//! report `model_setup`, the CPU (and upload) time of building the
//! renderer's model set (`ModelSet::new`: geometry, textures, clip tables,
//! cull spheres), median of 5, and `cpu_anim_pack`, the client's time to
//! read the channels and pack every unit for a stream (median over the
//! last 10 ticks), with info `anim_cells` (the animation table, 16-byte
//! cells) and `anim_writes` (cells written a tick). `live-fox` keeps the
//! sim ticking (every second frame, in the `--warmup` frames and the
//! measured ones) and reports `cpu_anim_pack` and `anim_writes` over the
//! measured ticks (with two parts of the pack: `cpu_anim_pack_read`,
//! reading the `Anim` column into records, and `cpu_anim_pack_poser`, the
//! poser's comparing and copying; the rest is the stream's rows), `cpu_anim_publish` (the feed taking a tick's writes, on
//! the sim thread), `cpu_anim_upload` (the render thread taking and
//! staging them) and `anim_cells_uploaded`.

use super::models::{self, ClassModel};
use super::{MapKind, Options, effects, place_camera, sim_options, terrain_source, tileset, units_setup, with_look};
use ae_bench::Report;
use ae_bench::diff::Thresholds;
use ae_bench::measure::{Sample, summarise};
use ae_nav::terrain::Terrain;
use ae_render::device::{GpuDevice, GpuInstance};
use ae_render::encode::{DisplayLevels, OutputEncoding};
use ae_render::executor::ExecutorConfig;
use ae_render::terrain::app::{TerrainApp, TerrainOutput, TerrainSource};
use ae_render::thread::{Headless, RenderApp, TargetInfo};
use ae_render::units::{AnimWrites, InstanceStream, UnitFeed};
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
    /// `--particles-full`.
    pub particles_full: bool,
    /// `--particle-blend`.
    pub particle_blend: ae_render::particles::ParticleBlend,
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
            particles_full: false,
            particle_blend: ae_render::particles::ParticleBlend::Sorted,
            decal_relief: Default::default(),
            scar_count: None,
            scar_spread: None,
            output: OutputEncoding::Sdr,
            size: (1280, 720),
            water_quality: None,
            reflection_scale: 2,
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

/// The game parameter of `live-fox`: 5,000 foxes a side with the bases on a
/// 1,600 m square, so by tick 300 allyteam 1's charge has met allyteam 0's
/// disc around (900, 900): every tick foxes aim, fire, flinch and fall.
const BATTLE_PARAM: u64 = 1600 << 24 | 5000 << 40;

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
/// disc of 5,000 foxes (about 480 m in radius).
const BASE: f32 = 3072.0;
const ARMY: [f32; 5] = [BASE, BASE, 1400.0, 0.4, 0.85];
const CLOSE: [f32; 5] = [BASE, BASE, 500.0, 0.4, 0.6];

const COAST: Scene = Scene {
    name: "water-overview",
    about: "coast and river mouth from the overview camera (500 foxes a side at the coast's start points, out of view)",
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

const SCENES: [Scene; 22] = [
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
        about: "water crossing map, allyteam 0's disc of 5,000 units from above (10k in the match), temperate",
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
        about: "as army, the 5,000 Foxes (1,728 vertices, 24 joints) animated by the sim",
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
        about: "the battle: 5,000 foxes a side, the bases closer, allyteam 1's charge meeting allyteam 0's disc (about 8.7k in view, 1.2k enemies in sight); the sim running, a tick every second frame, its animation records packed and uploaded",
        map: MapKind::Water,
        map_cells: 2560,
        units: 10_000,
        tileset: Some("temperate"),
        camera: [900.0, 900.0, 1400.0, 0.4, 0.85],
        path: Path::Fixed,
        explosions: 0,
        spread: 600.0,
        fox: true,
        live: true,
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
];

fn options_for(scene: &Scene, b: &BenchOptions, fox: Option<Vec<ClassModel>>) -> Result<Options> {
    let mut o = Options {
        units: scene.units,
        ..Default::default()
    };
    if o.units > 0 {
        // Seen by allyteam 0: only allyteam 1 has a bot.
        super::skirmish_defaults(&mut o, false)?;
        o.observer = Some(0);
        if let Some(models) = fox.filter(|_| scene.fox) {
            o.models = models;
        }
        if scene.name == "live-fox" {
            o.param = Some(BATTLE_PARAM);
        }
    }
    o.particles_full = b.particles_full;
    o.particle_blend = b.particle_blend;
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
    o.camera = Some(scene.camera);
    if scene.name == "water-under" {
        // The eye is about 3 m below the 42 m surface, facing up into it.
        o.camera_focus = Some(57.5);
    }
    o.quake = 0;
    o.ticks = 300;
    Ok(o)
}

/// The terrain of a map and its nav terrain, built once per map.
type Sources = BTreeMap<(u8, i32), (Arc<TerrainSource>, Option<Arc<Terrain>>)>;

/// A scene's unit stream and its poser, built once per map and unit set.
type Streams = BTreeMap<(u8, i32, u32, bool), (Arc<InstanceStream>, Option<Posing>)>;

/// Map sources and unit streams, built once per map.
#[derive(Default)]
struct Cache {
    sources: Sources,
    streams: Streams,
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

    /// The units at tick `o.ticks`, and with models how posing them went
    /// (the last 10 ticks are streamed, so records span real motion); the
    /// stream carries the whole animation table.
    fn stream(&mut self, o: &Options) -> Result<Option<(Arc<InstanceStream>, Option<Posing>)>> {
        let Some(s) = sim_options(o) else { return Ok(None) };
        let key = (o.map as u8, o.map_cells, o.units, !o.models.is_empty());
        if let Some(stream) = self.streams.get(&key) {
            return Ok(Some(stream.clone()));
        }
        let started = Instant::now();
        let mut sim = super::sim::Sim::new(&s, None)?;
        let posed = !o.models.is_empty();
        let (mut pose_ms, mut writes, mut table) = (Vec::new(), Vec::new(), Vec::new());
        let mut stream = None;
        for t in 0..o.ticks {
            sim.tick()?;
            if (posed && t + 10 >= o.ticks) || t + 1 == o.ticks {
                let mut s = sim.stream(0.0)?;
                s.anim.apply(&mut table);
                pose_ms.push(sim.pose_ms());
                writes.push(s.anim.len() as f64);
                // Their memory for the next stream, as publishing does.
                sim.recycle(std::mem::take(&mut s.anim));
                stream = Some(s);
            }
        }
        let mut stream = stream.context("no ticks")?;
        let posing = posed.then(|| Posing {
            pack: ns(&mut pose_ms[1..].to_vec()),
            writes: median(&mut writes[1..].to_vec()),
            cells: table.len() as u64,
        });
        stream.anim = AnimWrites::whole(&table);
        eprintln!(
            "sim: {} units at tick {} in {:.1} s{}",
            stream.len(),
            stream.tick,
            started.elapsed().as_secs_f32(),
            if posed {
                format!(
                    ", {} animation cells, {} written in the last tick, packed in {:.2} ms",
                    table.len(),
                    writes.last().copied().unwrap_or(0.0),
                    sim.pose_ms()
                )
            } else {
                String::new()
            }
        );
        let stream = Arc::new(stream);
        self.streams.insert(key, (stream.clone(), posing));
        Ok(Some((stream, posing)))
    }
}

/// How packing went: the client's time per stream (reading the channels,
/// packing them, finding the cells that changed), cells written per tick
/// (medians; the first stream, which writes every cell, left out), and
/// cells in the table.
#[derive(Clone, Copy)]
struct Posing {
    pack: Sample,
    writes: u64,
    cells: u64,
}

fn median(v: &mut [f64]) -> u64 {
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).map_or(0, |&m| m as u64)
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
        if b.save {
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
        cache.fox = Some(models::from_content(&content, "fox", &super::FOX_LOOKS)?);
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
    let o = options_for(scene, b, fox)?;
    let source = cache.source(&o)?;
    let mut app = with_look(
        TerrainApp::new(source.clone(), TerrainOutput::Readback),
        tileset(&o)?,
        &o,
    )
    .with_display(b.output, BENCH_LEVELS);
    let mut posing = None;
    // The live scenes' sim and feed: every stream is published (each
    // writes only the cells that changed).
    let mut live = None;
    match sim_options(&o) {
        Some(s) if scene.live => {
            let mut sim = super::sim::Sim::new(&s, None)?;
            let feed = Arc::new(UnitFeed::default());
            for t in 0..o.ticks {
                sim.tick()?;
                if t + 10 >= o.ticks {
                    let stream = sim.stream(0.0)?;
                    sim.recycle(feed.publish_reusing(stream));
                }
            }
            app = app.with_units(units_setup(&s, feed.clone())?);
            live = Some((sim, feed));
        }
        Some(s) => {
            if let Some((stream, pose)) = cache.stream(&o)? {
                posing = pose;
                let feed = Arc::new(UnitFeed::default());
                feed.publish(stream);
                app = app.with_units(units_setup(&s, feed)?);
            }
        }
        None => {}
    }
    // Live: a tick every `LIVE_FRAMES` frames, its packing time and
    // table writes.
    let (mut live_pose, mut live_writes, mut live_publish) = (Vec::new(), Vec::new(), Vec::new());
    let (mut live_read, mut live_poser) = (Vec::new(), Vec::new());
    let mut tick_live = |frame: usize, measured: bool| -> Result<()> {
        let Some((sim, feed)) = live.as_mut().filter(|_| frame.is_multiple_of(LIVE_FRAMES)) else {
            return Ok(());
        };
        sim.tick()?;
        if feed.wants_whole() {
            sim.write_whole_anim();
        }
        let stream = sim.stream(0.0)?;
        let writes = stream.anim.len();
        let started = Instant::now();
        let spare = feed.publish_reusing(stream);
        if measured {
            live_publish.push(started.elapsed().as_secs_f64() * 1e3);
            live_pose.push(sim.pose_ms());
            let (read, poser) = sim.pose_parts_ms();
            live_read.push(read);
            live_poser.push(poser);
            live_writes.push(writes as f64);
        }
        sim.recycle(spare);
        Ok(())
    };
    // Explosions (particles and scorch marks) only in scenes that set them off.
    let scar_count = b.scar_count.unwrap_or(u32::from(scene.name.starts_with("scar-")));
    let feed = if scene.explosions > 0 || scar_count > 0 {
        let (with, feed) = effects(app, &source, &o);
        app = with;
        feed
    } else {
        None
    };
    place_camera(&app, o.camera, o.camera_focus);
    if scene.lights > 0 {
        let target = app.view().lock().unwrap().camera.target;
        let source = app.source().clone();
        app = app.with_lights(ae_render::lights::scatter(scene.lights, target, 400.0, 4.0, 7, &|p| {
            source.height_at(p)
        }));
    }
    let extent = ash::vk::Extent2D {
        width: b.size.0,
        height: b.size.1,
    };
    app.create_offscreen(gpu, extent)?;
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
    let view = app.view();
    let stats = app.stats();
    let yaw0 = scene.camera[3];
    let set_frame = |i: usize, total: usize| {
        if let Path::Orbit = scene.path {
            view.lock().unwrap().camera.yaw = yaw0 + std::f32::consts::TAU * i as f32 / total as f32;
        }
    };
    // This frame's explosions, scattered over `spread` around the target.
    let mut emitted = 0u32;
    let mut emit = |count, spread| {
        let Some(feed) = &feed else { return };
        for _ in 0..count {
            let h = emitted
                .wrapping_mul(0x9e37_79b9)
                .wrapping_add(0x7f4a_7c15)
                .wrapping_mul(0x85eb_ca6b);
            let (dx, dz) = (
                ((h & 0xffff) as f32 / 65535.0 - 0.5) * spread,
                ((h >> 16) as f32 / 65535.0 - 0.5) * spread,
            );
            let scale = 0.8 + (h % 7) as f32 * 0.2;
            feed.explode(scene.camera[0] + dx, scene.camera[1] + dz, scale, h);
            emitted += 1;
        }
    };

    set_frame(0, b.frames);
    // Time for the GPU's clocks to rise (the first scene otherwise measures
    // 15-25% slow): frames with no explosions and no ticks, so how many
    // there are cannot change what is measured.
    let warm = Instant::now();
    while warm.elapsed().as_secs_f32() < WARMUP_SECONDS {
        headless.frames(&mut app, 1)?;
    }
    // Then exactly `--warmup` frames for the subdivision to settle, with
    // the explosions and ticks: the scene's state when measuring starts is
    // the same whatever the frame rate (a time-based count here moved
    // `battle`'s lights and its total between runs).
    if scar_count != 0 {
        let spread = b
            .scar_spread
            .unwrap_or(if scar_count == 1 { 0.0 } else { scene.spread });
        emit(scar_count, spread);
    }
    let per_frame = if scar_count == 0 { scene.explosions } else { 0 };
    for warm_frame in 0..b.warmup {
        emit(per_frame, scene.spread);
        tick_live(warm_frame, false)?;
        headless.frames(&mut app, 1)?;
    }
    headless.take_gpu_frames();
    let (mut cpu_frame, mut cpu_record) = (Vec::with_capacity(b.frames), Vec::with_capacity(b.frames));
    let (mut leaves, mut drawn) = (0u64, 0u64);
    let mut gpu_frames = Vec::with_capacity(b.frames);
    let (mut upload_ms, mut uploaded) = (Vec::new(), Vec::new());
    for i in 0..b.frames {
        set_frame(i, b.frames);
        emit(per_frame, scene.spread);
        tick_live(i, true)?;
        let started = Instant::now();
        headless.frames(&mut app, 1)?;
        let (cells, ms) = app.last_anim_upload();
        if cells > 0 && scene.live {
            upload_ms.push(ms);
            uploaded.push(cells as f64);
        }
        let elapsed = started.elapsed().as_secs_f64() * 1e3;
        let e = headless.stats();
        cpu_frame.push((elapsed - e.wait_ms as f64).max(0.0));
        cpu_record.push(e.record_ms as f64);
        let s = *stats.lock().unwrap();
        leaves += s.leaves as u64;
        drawn += s.drawn as u64;
        gpu_frames.extend(headless.take_gpu_frames());
    }
    headless.wait()?;
    // The GPU cull's count of the last frame: read once everything has
    // finished, since during the run it can come from an earlier frame.
    let visible = app.last_unit_counts().map_or(0, |(_, v)| v as u64);
    // The water surface's leaf count of the last recorded frame, from the
    // mesh pass's own copy of the indirect arguments.
    let water_triangles = app.last_water_triangles().map_or(0, u64::from);
    // Model units drawn into each shadow cascade (summed over classes).
    let cascades = app
        .last_unit_cascade_counts()
        .iter()
        .fold([0u64; 3], |acc, c| std::array::from_fn(|k| acc[k] + c[k] as u64));
    let names = headless.stats().pass_names;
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
    let mut report = Report::new(&format!("gpu-{}{suffix}", scene.name));
    if let Some(s) = sim_options(&o).filter(|_| scene.fox) {
        report.time_with_tolerance("model_setup", model_setup(gpu, &s)?, CPU_TOLERANCE);
    }
    if let Some(p) = posing {
        report.time_with_tolerance("cpu_anim_pack", p.pack, CPU_TOLERANCE);
        report.info("anim_cells", p.cells, "");
        report.info("anim_writes", p.writes, "");
    }
    if scene.live {
        anyhow::ensure!(!live_pose.is_empty(), "no live ticks measured");
        report.time_with_tolerance("cpu_anim_pack", ns(&mut live_pose), CPU_TOLERANCE);
        report.time_with_tolerance("cpu_anim_pack_read", ns(&mut live_read), CPU_TOLERANCE);
        report.time_with_tolerance("cpu_anim_pack_poser", ns(&mut live_poser), CPU_TOLERANCE);
        report.time_with_tolerance("cpu_anim_publish", ns(&mut live_publish), CPU_TOLERANCE);
        // Frames that uploaded cells (none while no channel changed).
        if !upload_ms.is_empty() {
            report.time_with_tolerance("cpu_anim_upload", ns(&mut upload_ms), CPU_TOLERANCE);
        }
        report.info("anim_writes", median(&mut live_writes), "");
        report.info("anim_uploads", upload_ms.len() as u64, "");
        report.info(
            "anim_cells_uploaded",
            if uploaded.is_empty() { 0 } else { median(&mut uploaded) },
            "",
        );
    }
    let counted: Vec<bool> = names.iter().map(|n| !READBACK_PASSES.contains(&n.as_str())).collect();
    let passes: Vec<(&String, Sample)> = names
        .iter()
        .enumerate()
        .filter(|(p, _)| counted[*p])
        .map(|(p, name)| {
            let mut times: Vec<f64> = gpu_frames.iter().map(|f| f[p] as f64).collect();
            (name, ns(&mut times))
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
        median_ns: passes.iter().map(|(_, s)| s.median_ns).sum(),
        min_ns: passes.iter().map(|(_, s)| s.min_ns).sum(),
        ..per_frame
    };
    report.time("gpu_total", summed);
    for (name, sample) in passes {
        // GPU timers tick in about a microsecond: allow a couple of ticks.
        let tolerance = SMALL_PASS_NS / sample.median_ns.max(1.0);
        if tolerance > Thresholds::default().time {
            report.time_with_tolerance(&format!("pass/{name}"), sample, tolerance);
        } else {
            report.time(&format!("pass/{name}"), sample);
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
    report.counter("leaves", leaves, "");
    report.counter("drawn", drawn, "");
    report.info("water_triangles", water_triangles, "triangles/frame");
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
    report.info("units_visible", visible, "");
    // The clustered lights listed (in view) in the last frame with any.
    report.info("lights", app.light_stats().lock().unwrap().lights as u64, "");
    if scene.fox {
        for (k, n) in cascades.iter().enumerate() {
            report.info(&format!("units_cascade{k}"), *n, "");
        }
    }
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
            &[],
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
                    let app = TerrainApp::new(source.clone(), TerrainOutput::Readback);
                    place_camera(&app, o.camera, o.camera_focus);
                    let camera = app.view().lock().unwrap().resolved_camera(&source);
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
