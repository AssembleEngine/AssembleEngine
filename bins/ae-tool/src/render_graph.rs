//! `ae-tool render-graph`: a render module's baked frame graph as `.dot`,
//! with no GPU and no window. The module declares for the client's default
//! scene on a generated crossing map (the temperate tileset, unit shadows,
//! particles, the generated scorch mark), the engine's tail is appended and
//! the graph is baked as the client bakes it (`AE_RENDER_TRACE=1` writes the
//! same plan with GPU times).

use ae_render::encode::{DisplayLevels, OutputEncoding};
use ae_render::module::{DeclareTarget, build};
use ae_render::scene::EngineSide as _;
use ae_render::scene::Output;
use ae_render::scene::decals::Decals;
use ae_render::scene::describe::{Describe, dot};
use ae_render::scene::game::{GameInputs, WaterTiers};
use ae_render::scene::ground::Ground;
use ae_render::terrain::heightmap::{Heightmap, build_pyramid};
use ae_render::terrain::info::TerrainInfo;
use ae_render::terrain::view::{TerrainSource, TerrainView};
use ae_render::units::{RenderLink, UnitClass, UnitsSetup};
use anyhow::{Context, Result, bail};
use ash::vk;
use std::sync::{Arc, Mutex};

pub const USAGE: &str = "ae-tool render-graph [MODULE] [--map land|water] [--map-cells N] [--units N] \
[--water-quality off|m7|reflect|refract|full] [--no-shadows] [--no-particles] [--no-decals] [--readback] \
[--hdr hdr10|scrgb] [--size WxH] [--set KEY=VALUE]... [--out FILE.dot]";

/// The client's decal capacity.
const DECALS: u32 = 4096;

pub fn render_graph(args: &[String]) -> Result<()> {
    let mut module = "skirmish".to_string();
    let (mut map, mut cells, mut units) = ("land".to_string(), 256, 4096u32);
    let mut water = "full".to_string();
    let (mut shadows, mut particles, mut decals, mut readback) = (true, true, true, false);
    let mut encoding = OutputEncoding::Sdr;
    let (mut width, mut height) = (1280u32, 720u32);
    let mut sets = Vec::new();
    let mut out = None;
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        let mut value = || it.next().with_context(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--map" => map = value()?.clone(),
            "--map-cells" => cells = value()?.parse().context("--map-cells")?,
            "--units" => units = value()?.parse().context("--units")?,
            "--water-quality" => water = value()?.clone(),
            "--no-shadows" => shadows = false,
            "--no-particles" => particles = false,
            "--no-decals" => decals = false,
            "--readback" => readback = true,
            "--hdr" => {
                encoding = match value()?.as_str() {
                    "hdr10" => OutputEncoding::Hdr10Pq,
                    "scrgb" => OutputEncoding::ScRgb,
                    other => bail!("--hdr {other}: expected hdr10 or scrgb"),
                }
            }
            "--size" => {
                let v = value()?;
                let (w, h) = v.split_once('x').context("--size WxH")?;
                (width, height) = (w.parse().context("--size width")?, h.parse().context("--size height")?);
            }
            "--set" => sets.push(value()?.clone()),
            "--out" => out = Some(value()?.clone()),
            flag if flag.starts_with("--") => bail!("unknown option {flag}\n{USAGE}"),
            name => module = name.to_string(),
        }
    }
    let terrain = match map.as_str() {
        "land" => ae_nav::scenario::land_crossing_terrain(cells),
        "water" => ae_nav::scenario::water_crossing_terrain(cells),
        other => bail!("--map {other}: expected land or water"),
    };
    let tiers = match water.as_str() {
        "off" => None,
        "m7" => Some(WaterTiers::default()),
        "reflect" => Some(WaterTiers {
            reflect: true,
            ..Default::default()
        }),
        "refract" => Some(WaterTiers {
            refract: true,
            ..Default::default()
        }),
        "full" => Some(WaterTiers {
            reflect: true,
            refract: true,
            waves: true,
            volume: true,
        }),
        other => bail!("--water-quality {other}: expected off, m7, reflect, refract or full"),
    };
    let wasm = build(&module).with_context(|| format!("render module {module}"))?;

    // The client's terrain source (`terrain_source`, relief 1).
    let size = (terrain.geom.cells_x as usize, terrain.geom.cells_y as usize);
    let (heightmap, scale, offset) = Heightmap::from_cells(
        size,
        |x, y| terrain.ground_height(x as i32, y as i32) as f32 * 0.1,
        None,
    );
    let level = (terrain.water_level() != ae_nav::terrain::NO_WATER).then_some(terrain.water_level() as f32 * 0.1);
    let pyramid = build_pyramid(&heightmap, scale, offset);
    let info = TerrainInfo::new(&heightmap, &pyramid, terrain.geom.cell_size, scale, offset, level);
    let source = Arc::new(TerrainSource {
        heightmap,
        pyramid,
        info,
        materials: Some(terrain.materials()),
    });
    let view = Arc::new(Mutex::new(TerrainView::new(&source)));
    let tileset = Arc::new(ae_render::terrain::tileset::temperate(32));
    let ground = Ground::new(source, Some(tileset), shadows);
    let mut inputs = GameInputs::new(ground, view, readback);
    if shadows {
        inputs = inputs.with_shadows();
    }
    if particles {
        inputs = inputs.with_particles();
    }
    if decals {
        inputs = inputs.with_decals(Decals::new(None, Vec::new(), DECALS));
    }
    if units > 0 {
        inputs = inputs.with_units(UnitsSetup {
            world: Arc::new(RenderLink::new(Vec::new())),
            looks: 0,
            posed: Vec::new(),
            capacity: units,
            tick_hz: 30,
            classes: vec![
                UnitClass {
                    color: [0.8, 0.8, 0.8],
                    gamut: ae_render::colorspace::Gamut::Bt709,
                    floats: false,
                };
                2
            ],
            min_pixels: 1.0,
            models: Vec::new(),
        });
    }
    if let (Some(tiers), Some(_)) = (tiers, level) {
        inputs = inputs.with_water(tiers);
    }
    for line in &sets {
        inputs.options.push_str(line);
        inputs.options.push('\n');
    }
    let output = if readback { Output::Readback } else { Output::Present };
    let target = DeclareTarget {
        width,
        height,
        color_format: vk::Format::B8G8R8A8_SRGB,
        // A device that pins 32-lane subgroups (the packets).
        flags: inputs.flags() | ae_render_abi::module::DECLARE_SUBGROUP_32,
        encoding,
        levels: DisplayLevels {
            paper_white: 203.0,
            peak: 361.0,
        },
        working: Default::default(),
        gamut: encoding.default_gamut(),
    };
    let settings = inputs.settings();
    let text = dot(&Describe {
        wasm: &wasm,
        target,
        settings: &settings,
        output,
        ui: !readback,
        frames: 2,
    })?;
    match out {
        Some(path) => {
            std::fs::write(&path, &text).with_context(|| format!("write {path}"))?;
            let passes = text
                .lines()
                .filter(|l| {
                    l.strip_prefix("  p")
                        .and_then(|r| r.split_once(' '))
                        .is_some_and(|(n, rest)| n.bytes().all(|b| b.is_ascii_digit()) && rest.starts_with("[label="))
                })
                .count();
            eprintln!("wrote {path}: {passes} passes");
        }
        None => print!("{text}"),
    }
    Ok(())
}
