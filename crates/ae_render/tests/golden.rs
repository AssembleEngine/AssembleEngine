//! Golden frame graph `.dot` output: the baked plans of Skirmish's render
//! module (`client/skirmish`) with the engine's tail, as the client declares
//! them (land with units, shadows, particles and decals, presenting and
//! reading back; HDR10 and scRGB; each water tier on the water map) are
//! compared with the files in `tests/golden/`. A change to the bake (order,
//! edges, aliasing) or to the module's graph shows up as a diff in review.
//!
//! No GPU needed ([`ae_render::scene::describe`]). After an intended change,
//! regenerate with `AE_UPDATE_GOLDEN=1 cargo test -p ae_render --test golden`.

use ae_render::encode::{DisplayLevels, OutputEncoding};
use ae_render::module::{DeclareTarget, build};
use ae_render::scene::EngineSide;
use ae_render::scene::describe::{Describe, dot};
use ae_render::scene::game::{GameInputs, WaterTiers};
use ae_render::scene::ground::Ground;
use ae_render::scene::{Output, decals::Decals};
use ae_render::terrain::heightmap::Heightmap;
use ae_render::terrain::info::TerrainInfo;
use ae_render::terrain::view::{TerrainSource, TerrainView};
use ae_render::units::{RenderLink, UnitClass, UnitsSetup};
use ash::vk;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

#[path = "support/tilesets.rs"]
mod tilesets;

const EXTENT: vk::Extent2D = vk::Extent2D {
    width: 1280,
    height: 720,
};

/// The levels the client sends (M13 stage 5): 203 nit paper white, 361 nit
/// peak.
const LEVELS: DisplayLevels = DisplayLevels {
    paper_white: 203.0,
    peak: 361.0,
};

/// The client's decal capacity.
const DECALS: u32 = 4096;

fn module() -> &'static [u8] {
    static WASM: OnceLock<Vec<u8>> = OnceLock::new();
    WASM.get_or_init(|| build("skirmish").unwrap_or_else(|e| panic!("build client/skirmish: {e:#}")))
}

/// A 256² map: rolling land, or the same sunk under a 17 m sea.
fn source(wet: bool) -> Arc<TerrainSource> {
    let (heightmap, scale, offset) = Heightmap::from_cells(
        (256, 256),
        |x, z| {
            let h = 40.0 + 20.0 * ((x as f32 * 0.05).sin() + (z as f32 * 0.04).cos());
            if wet { h - 35.0 } else { h }
        },
        None,
    );
    let info = TerrainInfo::new(&heightmap, 4.0, scale, offset, wet.then_some(17.0));
    Arc::new(TerrainSource::corners(heightmap, info))
}

/// One golden case: the map, the scene's parts and the output.
#[derive(Clone, Copy)]
struct Case {
    wet: bool,
    /// `None`: the water is not drawn.
    water: Option<WaterTiers>,
    units: bool,
    output: Output,
    encoding: OutputEncoding,
    /// The depth prepass's samples a pixel (`msaa`).
    msaa: u32,
    /// The device lets fragment shaders write storage buffers.
    stores: bool,
    /// Lines the module does not know ahead of the settings.
    unknown: usize,
}

impl Case {
    fn land(output: Output, encoding: OutputEncoding) -> Self {
        Self {
            wet: false,
            water: None,
            units: true,
            output,
            encoding,
            msaa: 1,
            stores: false,
            unknown: 0,
        }
    }

    fn water(water: Option<WaterTiers>) -> Self {
        Self {
            wet: true,
            water,
            units: true,
            output: Output::Present,
            encoding: OutputEncoding::Sdr,
            msaa: 1,
            stores: false,
            unknown: 0,
        }
    }

    /// The scene's settings and flags as the client's `scene_inputs` makes
    /// them (the mars tileset, shadows, particles, the generated
    /// scorch mark).
    fn dot(self) -> String {
        let source = source(self.wet);
        let view = Arc::new(Mutex::new(TerrainView::new(&source)));
        let tileset = Arc::new(tilesets::mars());
        let ground = Ground::new(source, Some(tileset), true);
        let mut inputs = GameInputs::new(ground, view, self.output == Output::Readback)
            .with_shadows()
            .with_particles()
            .with_decals(Decals::new(None, Vec::new(), DECALS));
        if self.units {
            inputs = inputs.with_units(UnitsSetup {
                still: Vec::new(),
                world: Arc::new(RenderLink::new(Vec::new())),
                looks: 0,
                posed: Vec::new(),
                capacity: 4096,
                tick_hz: 30,
                classes: vec![
                    UnitClass {
                        color: [0.2, 0.4, 0.9],
                        gamut: ae_render::colorspace::Gamut::Bt709,
                        floats: false,
                    };
                    2
                ],
                min_pixels: 1.0,
                models: Vec::new(),
            });
        }
        if let Some(tiers) = self.water {
            inputs = inputs.with_water(tiers);
        }
        let target = DeclareTarget {
            width: EXTENT.width,
            height: EXTENT.height,
            color_format: vk::Format::B8G8R8A8_SRGB,
            // A device that pins 32-lane subgroups (the packets).
            flags: inputs.flags()
                | ae_render_abi::module::DECLARE_SUBGROUP_32
                | if self.stores {
                    ae_render_abi::module::DECLARE_FRAGMENT_STORES
                } else {
                    0
                },
            encoding: self.encoding,
            levels: LEVELS,
            working: Default::default(),
            gamut: self.encoding.default_gamut(),
        };
        if self.msaa > 1 {
            inputs.options += &format!("msaa={}\n", self.msaa);
        }
        let settings = "unknown=1\n".repeat(self.unknown) + &inputs.settings();
        dot(&Describe {
            wasm: module(),
            target,
            settings: &settings,
            output: self.output,
            ui: self.output == Output::Present,
            frames: 2,
        })
        .unwrap_or_else(|e| panic!("describe: {e:#}"))
    }
}

/// Compare with (or, with `AE_UPDATE_GOLDEN=1`, write) `tests/golden/<name>.dot`.
fn check(name: &str, dot: &str) -> Option<String> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden")
        .join(format!("{name}.dot"));
    if std::env::var("AE_UPDATE_GOLDEN").is_ok_and(|v| v == "1") {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, dot).unwrap();
        return None;
    }
    match std::fs::read_to_string(&path) {
        Ok(want) if want == dot => None,
        Ok(want) => {
            let first = want
                .lines()
                .zip(dot.lines())
                .position(|(a, b)| a != b)
                .unwrap_or(want.lines().count().min(dot.lines().count()));
            Some(format!(
                "{name}: differs from {} at line {}:\n  golden: {}\n  now:    {}",
                path.display(),
                first + 1,
                want.lines().nth(first).unwrap_or("<end>"),
                dot.lines().nth(first).unwrap_or("<end>")
            ))
        }
        Err(_) => Some(format!("{name}: {} is missing", path.display())),
    }
}

#[test]
fn baked_plans_match_the_golden_dot_files() {
    let tiers = |reflect, refract, waves, volume| {
        Some(WaterTiers {
            reflect,
            refract,
            waves,
            volume,
        })
    };
    let cases = [
        ("skirmish_present", Case::land(Output::Present, OutputEncoding::Sdr)),
        ("skirmish_readback", Case::land(Output::Readback, OutputEncoding::Sdr)),
        (
            "skirmish_effects_capture_present",
            Case {
                stores: true,
                ..Case::land(Output::Present, OutputEncoding::Sdr)
            },
        ),
        (
            "skirmish_hdr10_present",
            Case::land(Output::Present, OutputEncoding::Hdr10Pq),
        ),
        (
            "skirmish_scrgb_present",
            Case::land(Output::Present, OutputEncoding::ScRgb),
        ),
        (
            "skirmish_no_units_present",
            Case {
                units: false,
                ..Case::land(Output::Present, OutputEncoding::Sdr)
            },
        ),
        ("skirmish_water_dry_present", Case::water(None)),
        (
            "skirmish_water_m7_present",
            Case::water(tiers(false, false, false, false)),
        ),
        (
            "skirmish_water_reflect_present",
            Case::water(tiers(true, false, false, false)),
        ),
        (
            "skirmish_water_refract_present",
            Case::water(tiers(false, true, false, false)),
        ),
        (
            "skirmish_water_refract_reflect_present",
            Case::water(tiers(true, true, false, false)),
        ),
        (
            "skirmish_water_waves_present",
            Case::water(tiers(true, true, true, false)),
        ),
        (
            "skirmish_water_full_volume_present",
            Case::water(tiers(true, true, true, true)),
        ),
        (
            "skirmish_water_full_volume_msaa4_present",
            Case {
                msaa: 4,
                ..Case::water(tiers(true, true, true, true))
            },
        ),
    ];
    let failures: Vec<String> = cases
        .into_iter()
        .filter_map(|(name, case)| check(name, &case.dot()))
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The module takes settings of any length: a game with many models has more
/// than any size picked ahead (Skirmish's two sides, each in its own and in
/// the enemy's look, passed 8 KB).
#[test]
fn long_settings_reach_the_module() {
    let case = Case {
        msaa: 4,
        ..Case::land(Output::Present, OutputEncoding::Sdr)
    };
    let short = case.dot();
    assert_ne!(short, Case { msaa: 1, ..case }.dot(), "the last setting is read");
    assert_eq!(
        short,
        Case {
            unknown: 20_000,
            ..case
        }
        .dot()
    );
}

/// Each water tier adds to the one before it: the passes of a lower tier
/// stay in the higher one's plan.
#[test]
fn water_tiers_grow_the_plan() {
    let passes = |water| {
        Case::water(water)
            .dot()
            .lines()
            .filter(|l| l.contains("label=") && !l.contains("->"))
            .count()
    };
    let tiers = [
        None,
        Some(WaterTiers::default()),
        Some(WaterTiers {
            reflect: true,
            ..Default::default()
        }),
        Some(WaterTiers {
            reflect: true,
            refract: true,
            ..Default::default()
        }),
        Some(WaterTiers {
            reflect: true,
            refract: true,
            waves: true,
            volume: false,
        }),
        Some(WaterTiers {
            reflect: true,
            refract: true,
            waves: true,
            volume: true,
        }),
    ];
    let counts: Vec<usize> = tiers.into_iter().map(passes).collect();
    assert!(counts.windows(2).all(|w| w[0] < w[1]), "{counts:?}");
}
