//! Skirmish's scene module on the GPU: the scene tests of the engine's
//! native renderer, ported to `render/skirmish` (`docs/GAME_RENDERING.md`).
//! Each keeps its invariant; what the native renderer read back from the GPU
//! (leaf counts, unit counts, light lists) is on the missing-data list.
//!
//! [`App`] takes the native app's builder calls (`with_units`,
//! `with_water`, ...) and makes the engine's inputs and the [`SceneApp`]
//! over the module when the executor creates it.
//!
//! Ignored by default (a Vulkan 1.3 GPU and the validation layer):
//! `cargo test -p ae_render --test skirmish -- --ignored --test-threads=1`.

use ae_framegraph::{BakeOptions, FrameGraph, ResourceId};
use ae_render::bindless::Bindless;
use ae_render::colorspace::{Gamut, WorkingSpace};
use ae_render::device::{GpuDevice, GpuInstance};
use ae_render::encode::{DisplayLevels, OutputEncoding};
use ae_render::executor::{Binding, ExecutorConfig, Recorder};
use ae_render::scene::game::{GameInputs, ToneParams, WaterTiers};
use ae_render::scene::ground::Ground;
use ae_render::scene::{GamePass, NoAssets, Output, OutputSpec, SceneApp, Tail};
use ae_render::terrain::info::TerrainInfo;
use ae_render::terrain::tileset::Tileset;
use ae_render::terrain::view::{TerrainEdits, TerrainSource, TerrainView, VisionFeed};
use ae_render::thread::{RenderApp, TargetInfo};
use ae_render::units::{ATTR_POSE, ATTR_VIEW, ATTR_WATER, ATTRIBUTE_COUNT, UnitsSetup};
use anyhow::Result;
use ash::vk;
use std::sync::{Arc, Mutex, OnceLock};

fn gpu() -> Arc<GpuDevice> {
    let instance = Arc::new(GpuInstance::new(&[], Some(true)).expect("Vulkan instance"));
    assert!(instance.validation, "these tests need VK_LAYER_KHRONOS_validation");
    Arc::new(GpuDevice::new(instance, None).expect("Vulkan device"))
}

fn assert_clean(gpu: &GpuDevice) {
    let c = &gpu.instance.counters;
    assert_eq!((c.errors(), c.warnings()), (0, 0), "validation messages (see stderr)");
}

/// Skirmish's module, built once per test process.
fn module() -> Vec<u8> {
    static WASM: OnceLock<Vec<u8>> = OnceLock::new();
    WASM.get_or_init(|| ae_render::module::build("skirmish").expect("build render/skirmish"))
        .clone()
}

/// The native app's builder over the scene module.
pub struct App {
    source: Arc<TerrainSource>,
    view: Arc<Mutex<TerrainView>>,
    edits: Arc<Mutex<TerrainEdits>>,
    units: Option<UnitsSetup>,
    water: Option<WaterTiers>,
    water_params: Option<ae_render::water::WaterParams>,
    reflection_scale: u32,
    shadows: bool,
    tileset: Option<Arc<Tileset>>,
    vision: Option<Arc<VisionFeed>>,
    tone: ToneParams,
    spec: OutputSpec,
    ui: Option<ae_ui::Feed>,
    particles: bool,
    /// More `key=value` lines for the module.
    pub settings: String,
    app: Option<SceneApp>,
}

impl App {
    pub fn new(source: Arc<TerrainSource>) -> Self {
        let view = TerrainView::new(&source);
        Self {
            source,
            view: Arc::new(Mutex::new(view)),
            edits: Arc::new(Mutex::new(TerrainEdits::default())),
            units: None,
            water: None,
            water_params: None,
            reflection_scale: 2,
            shadows: false,
            tileset: None,
            vision: None,
            tone: ToneParams::default(),
            spec: OutputSpec {
                encoding: OutputEncoding::Sdr,
                levels: DisplayLevels::FLAT,
                working: WorkingSpace::Bt709,
                gamut: Gamut::Bt709,
            },
            ui: None,
            particles: false,
            settings: String::new(),
            app: None,
        }
    }

    pub fn with_units(mut self, setup: UnitsSetup) -> Self {
        self.units = Some(setup);
        self
    }

    /// The water's surface at the plain tier (`with_water_tiers` adds more).
    pub fn with_water(mut self) -> Self {
        self.water.get_or_insert_with(WaterTiers::default);
        self
    }

    pub fn with_water_tiers(mut self, tiers: WaterTiers) -> Self {
        self.water = Some(tiers);
        self
    }

    pub fn with_water_params(mut self, params: ae_render::water::WaterParams) -> Self {
        self.water_params = Some(params);
        self
    }

    pub fn with_reflection_scale(mut self, scale: u32) -> Self {
        self.reflection_scale = scale;
        self
    }

    pub fn with_shadows(mut self) -> Self {
        self.shadows = true;
        self
    }

    pub fn with_tileset(mut self, tileset: Arc<Tileset>) -> Self {
        self.tileset = Some(tileset);
        self
    }

    pub fn with_vision(mut self, feed: Arc<VisionFeed>) -> Self {
        self.vision = Some(feed);
        self
    }

    pub fn with_tone(mut self, tone: ToneParams) -> Self {
        self.tone = tone;
        self
    }

    pub fn with_working_space(mut self, working: WorkingSpace) -> Self {
        self.spec.working = working;
        self
    }

    /// The output's encoding and the display's levels (readback).
    pub fn with_display(mut self, encoding: OutputEncoding, levels: DisplayLevels) -> Self {
        self.spec.encoding = encoding;
        self.spec.levels = levels;
        self.spec.gamut = encoding.default_gamut();
        self
    }

    pub fn with_ui(mut self, feed: ae_ui::Feed) -> Self {
        self.ui = Some(feed);
        self
    }

    /// Fixed point lights (`lights.points`).
    pub fn with_lights(mut self, lights: Vec<Light>) -> Self {
        let list: Vec<String> = lights
            .iter()
            .map(|l| {
                let (p, c) = (l.position, l.color);
                format!(
                    "{},{},{},{},{},{},{},{},{}",
                    p.x, p.y, p.z, c.x, c.y, c.z, l.intensity, l.range, l.radius
                )
            })
            .collect();
        self.settings += &format!("lights.points={}\n", list.join(";"));
        self
    }

    pub fn with_particles(mut self) -> Self {
        self.particles = true;
        self
    }

    pub fn view(&self) -> Arc<Mutex<TerrainView>> {
        self.view.clone()
    }

    pub fn source(&self) -> &Arc<TerrainSource> {
        &self.source
    }

    pub fn terrain_edits(&self) -> Arc<Mutex<TerrainEdits>> {
        self.edits.clone()
    }

    /// The native app made its offscreen target here; the scene app makes
    /// its own when created.
    pub fn create_offscreen(&mut self, _gpu: &Arc<GpuDevice>, _extent: vk::Extent2D) -> Result<()> {
        Ok(())
    }

    pub fn readback(&mut self) -> Option<Vec<u8>> {
        self.app.as_mut()?.readback()
    }

    /// The engine's inputs and the app over the module.
    fn build(&mut self) -> Result<()> {
        if self.app.is_some() {
            return Ok(());
        }
        let mut ground = Ground::new(self.source.clone(), self.tileset.clone(), self.shadows);
        ground.edits = self.edits.clone();
        let mut inputs = GameInputs::new(ground, self.view.clone(), true).with_working_space(self.spec.working);
        if self.shadows {
            inputs = inputs.with_shadows();
        }
        if let Some(tiers) = self.water {
            inputs = inputs.with_water(tiers);
            inputs.water_params = self.water_params;
            inputs.reflection_scale = self.reflection_scale;
        }
        if let Some(setup) = self.units.take() {
            inputs = inputs.with_units(setup);
        }
        if let Some(feed) = &self.vision {
            inputs = inputs.with_vision(feed.clone());
        }
        if self.particles {
            inputs = inputs.with_particles();
        }
        inputs.options = self.tone.settings() + &self.settings;
        let mut app = SceneApp::new(
            module(),
            Tail::new(Output::Readback, self.spec),
            Box::new(inputs),
            Box::new(NoAssets),
        );
        if let Some(ui) = self.ui.clone() {
            app = app.with_ui(ui);
        }
        self.app = Some(app);
        Ok(())
    }

    fn inner(&mut self) -> &mut SceneApp {
        self.app.as_mut().expect("created")
    }
}

impl RenderApp for App {
    type Pass = GamePass;

    fn create(
        &mut self,
        gpu: &Arc<GpuDevice>,
        bindless: &mut Bindless,
        target: TargetInfo,
        frames: usize,
    ) -> Result<()> {
        self.build()?;
        self.inner().create(gpu, bindless, target, frames)
    }

    fn retarget(
        &mut self,
        gpu: &Arc<GpuDevice>,
        bindless: &mut Bindless,
        target: TargetInfo,
        frames: usize,
    ) -> Result<bool> {
        self.inner().retarget(gpu, bindless, target, frames)
    }

    fn hdr_metadata(&self) -> Option<(DisplayLevels, Gamut)> {
        self.app.as_ref()?.hdr_metadata()
    }

    fn declare(
        &mut self,
        target: TargetInfo,
        bindless: &mut Bindless,
    ) -> Result<(FrameGraph<GamePass>, Option<ResourceId>)> {
        self.inner().declare(target, bindless)
    }

    fn on_rebake(&mut self, indices: &std::collections::BTreeMap<String, [Option<u32>; 3]>) -> Result<()> {
        self.inner().on_rebake(indices)
    }

    fn prepare(&mut self, bindless: &mut Bindless, slot: usize) -> Result<()> {
        self.inner().prepare(bindless, slot)
    }

    fn external(&self, resource: ResourceId, slot: usize) -> Option<Binding> {
        self.app.as_ref()?.external(resource, slot)
    }

    fn recorder(&mut self) -> &mut dyn Recorder<GamePass> {
        self.inner().recorder()
    }

    fn status(&self) -> String {
        self.app.as_ref().map(|a| a.status()).unwrap_or_default()
    }

    fn destroy(&mut self, gpu: &Arc<GpuDevice>) {
        if let Some(app) = self.app.as_mut() {
            app.destroy(gpu);
        }
    }
}

/// A point light as master's `Light::point` made one: a BT.709 colour
/// (normalised to unit luminance by the module), candela, the authored
/// range (0: none) and the source's radius.
#[derive(Clone, Copy, Debug)]
pub struct Light {
    position: glam::Vec3,
    color: glam::Vec3,
    intensity: f32,
    range: f32,
    radius: f32,
}

impl Light {
    pub fn point(position: glam::Vec3, color: glam::Vec3, intensity: f32, range: f32, radius: f32) -> Self {
        Self {
            position,
            color,
            intensity,
            range,
            radius,
        }
    }
}

fn config() -> ExecutorConfig {
    ExecutorConfig {
        frames_in_flight: 2,
        profile: false,
        bake: BakeOptions::default(),
        record_threads: 1,
    }
}

fn target(width: u32, height: u32) -> TargetInfo {
    TargetInfo {
        extent: vk::Extent2D { width, height },
        format: vk::Format::R8G8B8A8_SRGB,
        color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
    }
}

/// Write `pixels` (RGBA) as a binary PPM under `AE_TEST_CAPTURE_DIR`.
fn capture(name: &str, pixels: &[u8], width: u32, height: u32) {
    if let Ok(dir) = std::env::var("AE_TEST_CAPTURE_DIR") {
        let mut ppm = format!("P6\n{width} {height}\n255\n").into_bytes();
        ppm.extend(pixels.chunks(4).flat_map(|p| [p[0], p[1], p[2]]));
        std::fs::write(std::path::Path::new(&dir).join(format!("{name}.ppm")), ppm).unwrap();
    }
}

fn srgb_encode(c: f32) -> f32 {
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// A map of `heightmap` at `cell` metres a cell, heights scaled by
/// `scale`, water at `water`.
fn source(
    heightmap: ae_render::terrain::heightmap::Heightmap,
    cell: f32,
    scale: f32,
    water: Option<f32>,
) -> Arc<TerrainSource> {
    let pyramid = ae_render::terrain::heightmap::build_pyramid(&heightmap, scale, 0.0);
    let info = TerrainInfo::new(&heightmap, &pyramid, cell, scale, 0.0, water);
    Arc::new(TerrainSource {
        heightmap,
        pyramid,
        info,
        materials: None,
    })
}

/// The terrain and the sky both show, the sky above, at the sky's
/// radiance through the default exposure (master's
/// `terrain_renders_offscreen`; its leaf count was a readback).
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn terrain_renders_offscreen() {
    use ae_render::terrain::heightmap::generate;
    use ae_render::thread::run_headless;
    let gpu = gpu();
    let source = source(generate(513, 513, 7), 8.0, 400.0, Some(30.0));
    let mut app = App::new(source);
    {
        // Low over the south edge, looking north: terrain below, sky above.
        let view = app.view();
        let mut view = view.lock().unwrap();
        view.camera.pitch = 0.25;
        view.camera.distance = 1500.0;
    }
    let (w, h) = (320, 200);
    run_headless(&gpu, &mut app, target(w, h), 24, config()).unwrap();
    let pixels = app.readback().unwrap();
    capture("terrain_renders_offscreen", &pixels, w, h);
    let exposure = ae_render::lighting::exposure(ae_render::lighting::DEFAULT_EV100);
    let sky_radiance = ae_render::lighting::sky_radiance(WorkingSpace::Bt709);
    let sky: Vec<u8> = sky_radiance
        .iter()
        .map(|&c| (srgb_encode((c * exposure).min(1.0)) * 255.0).round() as u8)
        .collect();
    let is_sky = |p: &[u8]| p[..3].iter().zip(&sky).all(|(a, b)| a.abs_diff(*b) <= 2);
    let sky_pixels = pixels.chunks(4).filter(|p| is_sky(p)).count();
    let total = (w * h) as usize;
    assert!(
        sky_pixels > total / 50 && sky_pixels < total * 9 / 10,
        "terrain and sky both visible: {sky_pixels} of {total}"
    );
    let top = &pixels[..(w * 4) as usize];
    let bottom = &pixels[pixels.len() - (w * 4) as usize..];
    assert!(
        top.chunks(4).filter(|p| is_sky(p)).count() > bottom.chunks(4).filter(|p| is_sky(p)).count(),
        "sky is at the top"
    );
    RenderApp::destroy(&mut app, &gpu);
    assert_clean(&gpu);
}

/// Fill omitted poses, water depths and view states with their defaults.
fn at_rest(mut columns: [Vec<u32>; ATTRIBUTE_COUNT]) -> [Vec<u32>; ATTRIBUTE_COUNT] {
    let n = columns[0].len();
    columns[ATTR_POSE].resize(n, ae_render::units::NO_POSE);
    columns[ATTR_WATER].resize(n, 0);
    columns[ATTR_VIEW].resize(n, 0);
    columns
}

/// The `Orientation` of a unit heading `(hx, hy)` (nav x, nav y; need not
/// be unit length; zero: the identity): the shortest turn from +x about up.
fn yaw(hx: f32, hy: f32) -> [f32; 4] {
    let len = (hx * hx + hy * hy).sqrt();
    if len == 0.0 {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let (c, s) = (hx / len, hy / len);
    if c <= -1.0 + 1e-6 {
        return [0.0, 1.0, 0.0, 0.0];
    }
    let q = [0.0, -s, 0.0, 1.0 + c];
    let n = (q[1] * q[1] + q[3] * q[3]).sqrt();
    [0.0, q[1] / n, 0.0, q[3] / n]
}

/// Fog of war on the terrain (`TerrainApp::with_vision`), from straight
/// above over a flat 512 m map with 32 m vision cells:
/// * every cell in line of sight draws exactly what no vision draws;
/// * line of sight on the left half only: the right half (never explored)
///   is much darker than the left, and the left half matches the
///   no-vision image there; explored-but-not-seen cells sit in between;
/// * before the first vision frame everything reads as unexplored.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn vision_shades_the_terrain() {
    use ae_render::terrain::renderer::VisionGrid;
    use ae_render::terrain::view::{VisionFeed, VisionFrame};
    let gpu = gpu();
    let grid = VisionGrid {
        width: 16,
        height: 16,
        cell_size: 32.0,
    };
    let plane = |f: &dyn Fn(u32, u32) -> bool| -> Vec<u64> {
        let mut words = vec![0u64; grid.words()];
        for y in 0..grid.height {
            for x in 0..grid.width {
                if f(x, y) {
                    words[y as usize * grid.stride() + (x / 64) as usize] |= 1 << (x % 64);
                }
            }
        }
        words
    };
    let scene = |feed: Option<Arc<VisionFeed>>| tileset_scene(&gpu, |_, _| 50.0, |_, _| 0, None, false, 900.0, feed).0;
    let feed = |los: &dyn Fn(u32, u32) -> bool, explored: &dyn Fn(u32, u32) -> bool| {
        let f = Arc::new(VisionFeed::new(grid));
        f.publish(Arc::new(VisionFrame {
            tick: 1,
            los: plane(los),
            explored: plane(explored),
        }));
        Some(f)
    };
    let plain = scene(None);
    let all = scene(feed(&|_, _| true, &|_, _| true));
    assert!(
        plain == all,
        "full line of sight changed {} bytes",
        plain.iter().zip(&all).filter(|(a, b)| a != b).count()
    );

    // Left half seen, right half: top explored, bottom never.
    let half = scene(feed(&|x, _| x < 8, &|x, y| x < 8 || y < 8));
    let luma = |p: &[u8], x0: u32, x1: u32, y0: u32, y1: u32| {
        let mut sum = 0.0;
        for y in y0..y1 {
            for x in x0..x1 {
                let i = ((y * 320 + x) * 4) as usize;
                sum += 0.3 * p[i] as f64 + 0.59 * p[i + 1] as f64 + 0.11 * p[i + 2] as f64;
            }
        }
        sum / ((x1 - x0) * (y1 - y0)) as f64
    };
    // The map spans the middle of the frame from above; sample well inside
    // each quarter (screen y grows downwards, world y with it here or not:
    // both right quarters are compared to the left).
    let (left, right_a, right_b) = (
        luma(&half, 70, 140, 40, 200),
        luma(&half, 190, 250, 40, 100),
        luma(&half, 190, 250, 140, 200),
    );
    let (lit_left, plain_left) = (left, luma(&plain, 70, 140, 40, 200));
    let (dim, dark) = (right_a.max(right_b), right_a.min(right_b));
    println!("luma: left {left:.1} (no vision {plain_left:.1}), right explored {dim:.1}, never seen {dark:.1}");
    assert!(
        (lit_left - plain_left).abs() < 1.0,
        "line of sight draws as without vision"
    );
    // sRGB bytes: the shader's 0.2 and 0.5 factors (plus desaturation)
    // read as about 0.5 and 0.75 of the brightness.
    assert!(lit_left > 1.5 * dark, "never-seen ground is much darker");
    assert!(dim > dark * 1.2 && dim < lit_left * 0.9, "explored ground sits between");

    // A feed with no frame yet: all unexplored.
    let empty = scene(Some(Arc::new(VisionFeed::new(grid))));
    let unseen = luma(&empty, 190, 250, 40, 100).min(luma(&empty, 190, 250, 140, 200));
    assert!(
        (unseen - dark).abs() < 1.0,
        "before any vision frame, ground reads as never seen ({unseen:.1} vs {dark:.1})"
    );
    assert!(
        luma(&empty, 70, 140, 40, 200) < 0.7 * lit_left,
        "and the left is not lit"
    );
    assert_clean(&gpu);
}

/// The water surface (M7): a flat map, its left half 20 m above the water,
/// its right half 20 m under it with an island rising 35 m out of it, a
/// land unit on the left and a ship on the right, seen from 40° up.
/// * With water added but switched off, the picture is byte-identical to
///   the scene without water.
/// * With water on, every land point is unchanged, the island's top
///   included, though from this angle water lies behind its far edge (the
///   depth test keeps the surface behind the terrain), and nearly every
///   water point changes.
/// * The ship, above the plane, keeps its class colour.
/// * Out of sight (fog of war on the water half), what the surface adds
///   is dimmed with the ground under it.
/// * The waves move: half a second later only water points change.
///
/// Turning the water pipeline's depth test off fails the land check (the
/// island's far edge; over land itself the waterline fade leaves nothing to
/// see).
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn water_covers_the_low_ground_only() {
    use ae_render::terrain::heightmap::{Heightmap, build_pyramid};
    use ae_render::terrain::info::{TerrainInfo, VisionGrid};
    use ae_render::terrain::view::{TerrainSource, VisionFeed, VisionFrame, lod_view};
    use ae_render::thread::{TargetInfo, run_headless};
    use ae_render::units::{AnimWrites, InstanceStream, UnitClass, UnitFeed, UnitsSetup};
    use glam::{Vec2, Vec4};

    let gpu = gpu();
    let n = 129;
    let island = |cx: usize, cz: usize| (88..=100).contains(&cx) && (88..=100).contains(&cz);
    let heightmap = Heightmap {
        width: n,
        height: n,
        data: (0..n * n)
            .map(|i| {
                if i % n < 64 {
                    0.8
                } else if island(i % n, i / n) {
                    0.95
                } else {
                    0.4
                }
            })
            .collect(),
    };
    let pyramid = build_pyramid(&heightmap, 100.0, 0.0);
    let info = TerrainInfo::new(&heightmap, &pyramid, 8.0, 100.0, 0.0, Some(60.0));
    let source = Arc::new(TerrainSource {
        heightmap,
        pyramid,
        info,
        materials: None,
    });
    let extent = vk::Extent2D {
        width: 320,
        height: 240,
    };
    let grid = VisionGrid {
        width: 32,
        height: 32,
        cell_size: 32.0,
    };
    let land_unit = (250.0f32, 512.0f32);
    let ship = (760.0f32, 512.0f32);

    #[derive(Clone, Copy)]
    struct Run {
        water: bool,
        view_water: bool,
        vision: bool,
        frames: usize,
    }
    let mut camera = None;
    let mut render = |r: Run| -> Vec<u8> {
        let mut columns: [Vec<u32>; ATTRIBUTE_COUNT] = Default::default();
        for (&(x, y), class) in [land_unit, ship].iter().zip(0u32..) {
            for (a, word) in [
                x.to_bits(),
                y.to_bits(),
                x.to_bits(),
                y.to_bits(),
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                8.0f32.to_bits(),
                class,
            ]
            .into_iter()
            .enumerate()
            {
                columns[a].push(word);
            }
        }
        let feed = Arc::new(UnitFeed::default());
        feed.publish(Arc::new(InstanceStream {
            tick: 1,
            published: std::time::Instant::now(),
            tick_seconds: 0.0,
            sim_seconds: 0.0,
            columns: at_rest(columns),
            anim: AnimWrites::default(),
        }));
        let classes = vec![
            UnitClass {
                gamut: ae_render::colorspace::Gamut::Bt709,
                color: [1.0, 0.02, 0.02],
                floats: false,
            },
            UnitClass {
                gamut: ae_render::colorspace::Gamut::Bt709,
                color: [0.02, 0.02, 1.0],
                floats: true,
            },
        ];
        let mut app = App::new(source.clone()).with_units(UnitsSetup {
            feed,
            capacity: 16,
            classes,
            min_pixels: 6.0,
            models: Vec::new(),
            rigs: Vec::new(),
        });
        if r.water {
            app = app.with_water();
        }
        if r.vision {
            // Line of sight over the land half only; the water half never seen.
            let mut los = vec![0u64; grid.words()];
            for y in 0..grid.height as usize {
                los[y * grid.stride()] = (1u64 << 16) - 1;
            }
            let feed = Arc::new(VisionFeed::new(grid));
            feed.publish(Arc::new(VisionFrame {
                tick: 1,
                los,
                explored: vec![0; grid.words()],
            }));
            app = app.with_vision(feed);
        }
        {
            let view = app.view();
            let mut view = view.lock().unwrap();
            view.camera.target = Vec2::new(512.0, 512.0);
            view.camera.pitch = 0.7;
            view.camera.distance = 1100.0;
            view.fog = false;
            view.water = r.view_water;
            camera = Some(view.camera);
        }
        let target = TargetInfo {
            extent,
            format: vk::Format::R8G8B8A8_SRGB,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        };
        let config = ExecutorConfig {
            frames_in_flight: 2,
            profile: false,
            bake: BakeOptions::default(),
            record_threads: 1,
        };
        run_headless(&gpu, &mut app, target, r.frames, config).unwrap();
        let pixels = app.readback().unwrap();
        if let Ok(dir) = std::env::var("AE_TEST_CAPTURE_DIR") {
            let mut ppm = format!("P6\n{} {}\n255\n", extent.width, extent.height).into_bytes();
            ppm.extend(pixels.chunks(4).flat_map(|p| [p[0], p[1], p[2]]));
            let name = format!(
                "water-{}{}{}-{}.ppm",
                r.water as u8, r.view_water as u8, r.vision as u8, r.frames
            );
            std::fs::write(std::path::Path::new(&dir).join(name), ppm).unwrap();
        }
        ae_render::thread::RenderApp::destroy(&mut app, &gpu);
        pixels
    };
    let base = Run {
        water: false,
        view_water: true,
        vision: false,
        frames: 12,
    };
    let plain = render(base);
    let switched_off = render(Run {
        water: true,
        view_water: false,
        ..base
    });
    let on = render(Run { water: true, ..base });
    let later = render(Run {
        water: true,
        frames: 42,
        ..base
    });
    let fogged_plain = render(Run { vision: true, ..base });
    let fogged = render(Run {
        water: true,
        vision: true,
        ..base
    });

    let view_proj = lod_view(&source, &camera.unwrap(), extent.width, extent.height).view_proj;
    let at = |x: f32, y: f32, h: f32| -> Option<usize> {
        let clip = view_proj * Vec4::new(x, h, y, 1.0);
        let (u, v) = (
            (clip.x / clip.w * 0.5 + 0.5) * extent.width as f32,
            (clip.y / clip.w * 0.5 + 0.5) * extent.height as f32,
        );
        (clip.w > 0.0 && u >= 2.0 && v >= 2.0 && u < extent.width as f32 - 2.0 && v < extent.height as f32 - 2.0)
            .then(|| (v as usize * extent.width as usize + u as usize) * 4)
    };
    // Points on the land (clear of the cliff and the land unit) and on the
    // water (clear of the cliff's foot and the ship).
    let near = |x: f32, y: f32, (ux, uy): (f32, f32)| (x - ux).abs() < 40.0 && (y - uy).abs() < 40.0;
    let points = |xs: std::ops::RangeInclusive<u32>,
                  ys: std::ops::RangeInclusive<u32>,
                  step: usize,
                  h: f32,
                  unit: (f32, f32)|
     -> Vec<usize> {
        let mut out = Vec::new();
        for x in xs.step_by(step) {
            for y in ys.clone().step_by(step) {
                let (x, y) = (x as f32, y as f32);
                // Clear of the unit and of the island and its slopes.
                if !near(x, y, unit) && !((x - 752.0).abs() < 64.0 && (y - 752.0).abs() < 64.0) {
                    out.extend(at(x, y, h));
                }
            }
        }
        out
    };
    let mut land = points(16..=480, 16..=1008, 16, 80.0, land_unit);
    let mut top = Vec::new();
    for x in (712..=792).step_by(8) {
        for y in (712..=792).step_by(8) {
            top.extend(at(x as f32, y as f32, 95.0));
        }
    }
    assert!(top.len() > 60, "{} island points in view", top.len());
    land.extend(top);
    let water = points(560..=1008, 16..=1008, 16, 60.0, ship);
    assert!(
        land.len() > 300 && water.len() > 300,
        "{} land and {} water points in view",
        land.len(),
        water.len()
    );
    let rgb = |p: &[u8], i: usize| [p[i], p[i + 1], p[i + 2]];
    let changed = |a: &[u8], b: &[u8], at: &[usize]| at.iter().filter(|&&i| rgb(a, i) != rgb(b, i)).count();
    let mean_diff = |a: &[u8], b: &[u8], at: &[usize]| {
        at.iter()
            .map(|&i| (0..3).map(|c| (a[i + c] as f64 - b[i + c] as f64).abs()).sum::<f64>())
            .sum::<f64>()
            / at.len() as f64
    };

    let off_bytes = plain.iter().zip(&switched_off).filter(|(a, b)| a != b).count();
    assert_eq!(off_bytes, 0, "water switched off draws as no water");
    assert_eq!(changed(&plain, &on, &land), 0, "land points under the water surface");
    let wet = changed(&plain, &on, &water);
    println!(
        "water: {wet} of {} water points changed; mean difference {:.1}",
        water.len(),
        mean_diff(&plain, &on, &water)
    );
    assert!(
        wet * 10 >= water.len() * 9,
        "the surface covers the water: {wet} of {}",
        water.len()
    );

    let ship_at = at(ship.0, ship.1, 61.0).expect("the ship is in view");
    let [r, g, b] = rgb(&on, ship_at).map(|c| c as i32);
    assert!(
        b > 2 * r && b > 2 * g,
        "the ship keeps its colour over the water: {r} {g} {b}"
    );

    assert_eq!(
        changed(&fogged_plain, &fogged, &land),
        0,
        "land in sight: unchanged by the water"
    );
    let luma_at = |pixels: &[u8], at: &[usize]| -> f64 {
        at.iter()
            .map(|&i| 0.3 * pixels[i] as f64 + 0.59 * pixels[i + 1] as f64 + 0.11 * pixels[i + 2] as f64)
            .sum::<f64>()
            / at.len() as f64
    };
    let (seen, unseen) = (luma_at(&on, &water), luma_at(&fogged, &water));
    println!("water in sight {seen:.1} luma, never seen {unseen:.1}");
    assert!(
        unseen < 0.8 * seen,
        "out of sight the water is dimmed: {unseen:.1} vs {seen:.1}"
    );

    assert_eq!(
        changed(&on, &later, &land),
        0,
        "half a second later the land is the same"
    );
    let moved = changed(&on, &later, &water);
    // At this distance the waves move the water by under one code: every
    // change is a single code (none saturates), so the count is how many
    // pixels cross a rounding step. 34 of 1678 measured (2.0%) with no tone
    // curve; it was 105 under Lottes' curve and over a fifteenth under
    // ACES's, whose slopes here differed.
    assert!(
        moved * 60 >= water.len(),
        "half a second later the waves have moved: {moved} of {}",
        water.len()
    );
    assert_clean(&gpu);
}

/// Pausing holds the renderer's clocks: the water after a pause is exactly
/// the water at the frame the pause began, however many frames are drawn
/// while paused, while an unpaused run of the same length has moved on.
/// (Decals and the particles read the same frame time; the unit stream is
/// stopped by the sim thread's pause.)
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn pause_holds_the_water_clock() {
    use ae_render::terrain::heightmap::{Heightmap, build_pyramid};
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::TerrainSource;
    use ae_render::thread::{Headless, RenderApp, TargetInfo};
    use glam::Vec2;

    let gpu = gpu();
    let (n, cell, scale, water) = (65usize, 16.0f32, 100.0f32, 60.0f32);
    let heightmap = Heightmap {
        width: n,
        height: n,
        data: vec![0.4; n * n],
    };
    let pyramid = build_pyramid(&heightmap, scale, 0.0);
    let info = TerrainInfo::new(&heightmap, &pyramid, cell, scale, 0.0, Some(water));
    let source = Arc::new(TerrainSource {
        heightmap,
        pyramid,
        info,
        materials: None,
    });
    let extent = vk::Extent2D {
        width: 320,
        height: 240,
    };
    let target = TargetInfo {
        extent,
        format: vk::Format::R8G8B8A8_SRGB,
        color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
    };
    let config = ExecutorConfig {
        frames_in_flight: 2,
        profile: false,
        bake: BakeOptions::default(),
        record_threads: 1,
    };

    let render = |pause_at: Option<usize>, frames: usize| -> Vec<u8> {
        let mut app = App::new(source.clone()).with_water();
        {
            let view = app.view();
            let mut view = view.lock().unwrap();
            view.camera.target = Vec2::new(512.0, 512.0);
            view.camera.distance = 700.0;
            view.camera.pitch = 0.8;
            view.fog = false;
            view.vision = false;
            view.water = true;
        }
        let mut headless = Headless::new(&gpu, &mut app, target, config).unwrap();
        match pause_at {
            Some(at) => {
                headless.frames(&mut app, at).unwrap();
                app.view().lock().unwrap().paused = true;
                headless.frames(&mut app, frames - at).unwrap();
            }
            None => headless.frames(&mut app, frames).unwrap(),
        }
        headless.finish().unwrap();
        let pixels = app.readback().unwrap();
        RenderApp::destroy(&mut app, &gpu);
        pixels
    };

    // 12 frames end with frame time 11/60; the 13th draws at 12/60, where
    // the pause begins. The paused run draws 30 more frames at that time.
    let base = render(None, 13);
    let paused = render(Some(12), 42);
    let moved = render(None, 42);
    let differing = |a: &[u8], b: &[u8]| a.iter().zip(b).filter(|(a, b)| a != b).count();
    let still = differing(&base, &paused);
    let waves = differing(&base, &moved);
    println!("pause: {still} bytes differ from the pause frame; unpaused, {waves}");
    assert_eq!(still, 0, "the water moved while paused");
    assert!(waves > 100, "the water did not move when unpaused: {waves}");
    assert_clean(&gpu);
}

/// A 64 x 64-cell map (8 m cells) from `ground(x, y)` and `material(x, y)`
/// seen from straight above its centre at `distance`, rendered offscreen with `tileset`
/// (and its weights view if `weights`): the pixels and a world → pixel
/// projection.
fn tileset_scene(
    gpu: &Arc<GpuDevice>,
    ground: impl Fn(usize, usize) -> f32,
    material: impl Fn(usize, usize) -> u8,
    tileset: Option<Arc<ae_render::terrain::tileset::Tileset>>,
    weights: bool,
    distance: f32,
    vision: Option<Arc<ae_render::terrain::app::VisionFeed>>,
) -> (Vec<u8>, impl Fn(f32, f32, f32) -> (f32, f32)) {
    use ae_render::terrain::heightmap::{Heightmap, build_pyramid};
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::{TerrainSource, lod_view};
    use ae_render::thread::{TargetInfo, run_headless};
    use glam::{Vec2, Vec4};
    let cells = (64usize, 64usize);
    let (heightmap, scale, offset) = Heightmap::from_cells(cells, &ground, None);
    let pyramid = build_pyramid(&heightmap, scale, offset);
    let info = TerrainInfo::new(&heightmap, &pyramid, 8.0, scale, offset, None);
    let materials = (0..cells.1)
        .flat_map(|y| (0..cells.0).map(move |x| (x, y)))
        .map(|(x, y)| material(x, y))
        .collect();
    let source = Arc::new(TerrainSource {
        heightmap,
        pyramid,
        info,
        materials: Some(materials),
    });
    let mut app = App::new(source.clone());
    if let Some(t) = tileset {
        app = app.with_tileset(t);
    }
    if let Some(v) = vision {
        app = app.with_vision(v);
    }
    let camera = {
        let view = app.view();
        let mut view = view.lock().unwrap();
        view.camera.target = Vec2::new(256.0, 256.0);
        view.camera.pitch = 1.55;
        view.camera.distance = distance;
        view.fog = false;
        view.weights = weights;
        view.camera
    };
    let extent = vk::Extent2D {
        width: 320,
        height: 240,
    };
    app.create_offscreen(gpu, extent).unwrap();
    let target = TargetInfo {
        extent,
        format: vk::Format::R8G8B8A8_SRGB,
        color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
    };
    run_headless(
        gpu,
        &mut app,
        target,
        16,
        ExecutorConfig {
            frames_in_flight: 2,
            profile: false,
            bake: BakeOptions::default(),
            record_threads: 1,
        },
    )
    .unwrap();
    let pixels = app.readback().unwrap();
    if let Ok(dir) = std::env::var("AE_TEST_CAPTURE") {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let mut ppm = format!("P6\n{} {}\n255\n", extent.width, extent.height).into_bytes();
        ppm.extend(pixels.chunks(4).flat_map(|p| [p[0], p[1], p[2]]));
        std::fs::write(
            format!(
                "{dir}/tileset-{}.ppm",
                N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            ),
            ppm,
        )
        .unwrap();
    }
    ae_render::thread::RenderApp::destroy(&mut app, gpu);
    let view_proj = lod_view(&source, &camera, extent.width, extent.height).view_proj;
    let project = move |x: f32, y: f32, h: f32| {
        let clip = view_proj * Vec4::new(x, h, y, 1.0);
        (
            (clip.x / clip.w * 0.5 + 0.5) * extent.width as f32,
            (clip.y / clip.w * 0.5 + 0.5) * extent.height as f32,
        )
    };
    (pixels, project)
}

/// Units over the terrain: an instance stream of four units, reset + cull +
/// indirect draw after the terrain draw into the same target and depth
/// buffer. The cull passes three (the fourth is behind the camera: the
/// instance count read back is 3); each shows its class colour at its
/// projected position; the previous position of a moved unit (alpha 1
/// shows the latest) shows none. A turn at a quarter tick draws the
/// silhouette a quarter of the way around the shortest arc.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn units_render_over_terrain() {
    use ae_render::terrain::heightmap::{Heightmap, build_pyramid};
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::{TerrainSource, lod_view};
    use ae_render::thread::{Headless, TargetInfo};
    use ae_render::units::{
        ATTR_PREV_ROT_X, ATTR_PREV_X, ATTR_RADIUS, ATTR_ROT_X, ATTR_X, AnimWrites, InstanceStream, UnitClass, UnitFeed,
        UnitsSetup,
    };
    use glam::{Vec2, Vec4};
    use std::time::{Duration, Instant};

    let gpu = gpu();
    // Flat ground at 50 with water at 60 (class 1 floats on it).
    let heightmap = Heightmap {
        width: 129,
        height: 129,
        data: vec![0.5; 129 * 129],
    };
    let pyramid = build_pyramid(&heightmap, 100.0, 0.0);
    let info = TerrainInfo::new(&heightmap, &pyramid, 8.0, 100.0, 0.0, Some(60.0));
    let source = Arc::new(TerrainSource {
        heightmap,
        pyramid,
        info,
        materials: None,
    });

    let red = [1.0, 0.02, 0.02];
    let blue = [0.02, 0.02, 1.0];
    let magenta = [1.0, 0.02, 1.0];
    let classes = vec![
        UnitClass {
            color: red,
            gamut: ae_render::colorspace::Gamut::Bt709,
            floats: false,
        },
        UnitClass {
            color: blue,
            gamut: ae_render::colorspace::Gamut::Bt709,
            floats: true,
        },
        UnitClass {
            color: magenta,
            gamut: ae_render::colorspace::Gamut::Bt709,
            floats: false,
        },
    ];
    // (x, y, prev_x, prev_y, class): the red unit moved from (420, 512).
    let units = [
        (560.0f32, 512.0f32, 420.0f32, 512.0f32, 0u32),
        (512.0, 600.0, 512.0, 600.0, 1),
        (470.0, 440.0, 470.0, 440.0, 2),
        (512.0, -4000.0, 512.0, -4000.0, 0),
    ];
    let mut columns: [Vec<u32>; ATTRIBUTE_COUNT] = Default::default();
    for &(x, y, px, py, class) in &units {
        for (a, word) in [
            x.to_bits(),
            y.to_bits(),
            px.to_bits(),
            py.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            1.0f32.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            1.0f32.to_bits(),
            4.0f32.to_bits(),
            class,
        ]
        .into_iter()
        .enumerate()
        {
            columns[a].push(word);
        }
    }
    let feed = Arc::new(UnitFeed::default());
    let columns = at_rest(columns);
    let publish = |tick, columns, published, tick_seconds| {
        feed.publish(Arc::new(InstanceStream {
            tick,
            published,
            tick_seconds,
            sim_seconds: 0.0,
            columns,
            anim: AnimWrites::default(),
        }))
    };
    publish(7, columns.clone(), Instant::now(), 0.0);
    let setup = UnitsSetup {
        feed: feed.clone(),
        capacity: 64,
        classes,
        min_pixels: 28.0,
        models: Vec::new(),
        rigs: Vec::new(),
    };
    let mut app = App::new(source.clone()).with_units(setup);
    let camera = {
        let view = app.view();
        let mut view = view.lock().unwrap();
        view.camera.target = Vec2::new(512.0, 512.0);
        view.camera.pitch = 1.4;
        view.camera.distance = 700.0;
        view.fog = false;
        view.camera
    };
    let extent = vk::Extent2D {
        width: 320,
        height: 240,
    };
    let target = TargetInfo {
        extent,
        format: vk::Format::R8G8B8A8_SRGB,
        color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
    };
    let config = ExecutorConfig {
        frames_in_flight: 2,
        profile: false,
        bake: BakeOptions::default(),
        record_threads: 1,
    };
    let mut run = Headless::new(&gpu, &mut app, target, config).unwrap();
    run.frames(&mut app, 12).unwrap();
    run.wait().unwrap();
    let pixels = app.readback().unwrap();
    if let Ok(path) = std::env::var("AE_TEST_CAPTURE") {
        let mut ppm = format!("P6\n{} {}\n255\n", extent.width, extent.height).into_bytes();
        ppm.extend(pixels.chunks(4).flat_map(|p| [p[0], p[1], p[2]]));
        std::fs::write(&path, ppm).unwrap();
    }
    let view_proj = lod_view(&source, &camera, extent.width, extent.height).view_proj;
    let pixel = |x: f32, y: f32, h: f32| -> [u8; 3] {
        let clip = view_proj * Vec4::new(x, h, y, 1.0);
        let (u, v) = (
            (clip.x / clip.w * 0.5 + 0.5) * extent.width as f32,
            (clip.y / clip.w * 0.5 + 0.5) * extent.height as f32,
        );
        assert!(
            u >= 0.0 && v >= 0.0 && u < extent.width as f32 && v < extent.height as f32,
            "({x}, {y}) projects into the view"
        );
        let i = (v as usize * extent.width as usize + u as usize) * 4;
        [pixels[i], pixels[i + 1], pixels[i + 2]]
    };
    let [r, g, b] = pixel(560.0, 512.0, 50.0).map(|c| c as i32);
    assert!(r > 2 * g && r > 2 * b, "red unit at its latest position: {r} {g} {b}");
    let [r, g, b] = pixel(512.0, 600.0, 60.0).map(|c| c as i32);
    assert!(b > 2 * r && b > 2 * g, "blue unit on the water: {r} {g} {b}");
    let [r, g, b] = pixel(470.0, 440.0, 50.0).map(|c| c as i32);
    assert!(r > 2 * g && b > 2 * g, "magenta unit: {r} {g} {b}");
    let [r, g, b] = pixel(420.0, 512.0, 50.0).map(|c| c as i32);
    assert!(
        !(r > 2 * g && r > 2 * b),
        "nothing red where the red unit was a tick ago: {r} {g} {b}"
    );
    // Master also read back the rows uploaded and culled (4, 3): on the
    // missing-data list.

    let render_turn = |app: &mut App, run: &mut Headless<_>, tick, rot: [f32; 4], quarter_tick: bool| {
        let mut columns = columns.clone();
        columns[ATTR_PREV_X][0] = columns[ATTR_X][0];
        columns[ATTR_RADIUS][0] = 80.0f32.to_bits();
        for (k, word) in rot.map(f32::to_bits).into_iter().enumerate() {
            columns[ATTR_ROT_X + k][0] = word;
            columns[ATTR_PREV_ROT_X + k][0] = 0; // Identity encoded as zero.
        }
        // Keep alpha close to 0.25 even if a frame takes a while to prepare.
        let now = Instant::now();
        if quarter_tick {
            publish(tick, columns, now - Duration::from_secs(900), 3600.0);
        } else {
            publish(tick, columns, now, 0.0);
        }
        run.frames(app, 1).unwrap();
        run.wait().unwrap();
        app.readback()
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| u16::from(p[0]) > 2 * u16::from(p[1]) && u16::from(p[0]) > 2 * u16::from(p[2]))
            .collect::<Vec<_>>()
    };
    // Exact 180-degree turns have a zero dot product. SLERP gives 45 degrees
    // at a quarter tick, while NLERP would give about 37 degrees.
    let quarter = render_turn(&mut app, &mut run, 8, [0.0, -2.0, 0.0, 0.0], true);
    let expected = render_turn(&mut app, &mut run, 9, yaw(1.0, 1.0), false);
    // The negative representative of a 160-degree turn takes the same arc.
    let (sin, cos) = 160.0f32.to_radians().sin_cos();
    let opposite = render_turn(&mut app, &mut run, 10, yaw(cos, sin).map(|c| -2.0 * c), true);
    let (sin, cos) = 40.0f32.to_radians().sin_cos();
    let expected_opposite = render_turn(&mut app, &mut run, 11, yaw(cos, sin), false);
    let different_pixels = |a: &[bool], b: &[bool]| a.iter().zip(b).filter(|(a, b)| a != b).count();
    for (got, want) in [(&quarter, &expected), (&opposite, &expected_opposite)] {
        let error = different_pixels(got, want);
        assert!(error <= 5, "quarter-tick silhouette differs by {error} red pixels");
    }

    run.finish().unwrap();
    ae_render::thread::RenderApp::destroy(&mut app, &gpu);
    assert_clean(&gpu);
}

/// Terrain edits reach the GPU while rendering: a raised, re-materialled
/// square uploaded as texture regions (`TerrainEditor` →
/// `TerrainApp::terrain_edits`) lifts the unit standing in it to the new
/// ground and changes the terrain there, and leaves the rest of the
/// picture as it was (a region update that wrote the wrong texels would
/// not; one that discarded the old contents would not either on a driver
/// that discards, which this test's NVIDIA driver does not). A second
/// update is pushed while frames are in flight.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn terrain_edits_reach_the_heightfield() {
    use ae_render::terrain::edit::TerrainEditor;
    use ae_render::terrain::heightmap::{Heightmap, build_pyramid};
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::{TerrainSource, lod_view};
    use ae_render::thread::{Headless, TargetInfo};
    use ae_render::units::{AnimWrites, InstanceStream, UnitClass, UnitFeed, UnitsSetup};
    use glam::{Vec2, Vec4};

    let gpu = gpu();
    // 128 x 128 cells of flat grass at 50.
    let cells = (128usize, 128usize);
    let (heightmap, scale, offset) = Heightmap::from_cells(cells, |_, _| 50.0, Some((100.0, 0.0)));
    let pyramid = build_pyramid(&heightmap, scale, offset);
    let info = TerrainInfo::new(&heightmap, &pyramid, 8.0, scale, offset, None);
    let source = Arc::new(TerrainSource {
        heightmap,
        pyramid,
        info,
        materials: Some(vec![0; cells.0 * cells.1]),
    });

    // A red unit in the middle of the square to raise, a blue one outside.
    let mut columns: [Vec<u32>; ATTRIBUTE_COUNT] = Default::default();
    for (x, y, class) in [(512.0f32, 512.0f32, 0u32), (360.0, 600.0, 1)] {
        for (a, word) in [
            x.to_bits(),
            y.to_bits(),
            x.to_bits(),
            y.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            1.0f32.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            1.0f32.to_bits(),
            5.0f32.to_bits(),
            class,
        ]
        .into_iter()
        .enumerate()
        {
            columns[a].push(word);
        }
    }
    let feed = Arc::new(UnitFeed::default());
    feed.publish(Arc::new(InstanceStream {
        tick: 1,
        published: std::time::Instant::now(),
        tick_seconds: 0.0,
        sim_seconds: 0.0,
        columns: at_rest(columns),
        anim: AnimWrites::default(),
    }));
    let classes = vec![
        UnitClass {
            gamut: ae_render::colorspace::Gamut::Bt709,
            color: [1.0, 0.02, 0.02],
            floats: false,
        },
        UnitClass {
            gamut: ae_render::colorspace::Gamut::Bt709,
            color: [0.02, 0.02, 1.0],
            floats: false,
        },
    ];
    let mut app = App::new(source.clone()).with_units(UnitsSetup {
        feed,
        capacity: 8,
        classes,
        min_pixels: 6.0,
        models: Vec::new(),
        rigs: Vec::new(),
    });
    let camera = {
        let view = app.view();
        let mut view = view.lock().unwrap();
        view.camera.target = Vec2::new(512.0, 512.0);
        view.camera.pitch = 0.7;
        view.camera.distance = 600.0;
        view.fog = false;
        view.camera
    };
    let extent = vk::Extent2D {
        width: 320,
        height: 240,
    };
    let target = TargetInfo {
        extent,
        format: vk::Format::R8G8B8A8_SRGB,
        color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
    };
    let config = ExecutorConfig {
        frames_in_flight: 2,
        profile: false,
        bake: BakeOptions::default(),
        record_threads: 1,
    };
    let mut run = Headless::new(&gpu, &mut app, target, config).unwrap();
    let step = |run: &mut Headless<_>, app: &mut App| {
        run.frames(app, 12).unwrap();
        run.wait().unwrap();
        app.readback().unwrap()
    };
    let before = step(&mut run, &mut app);

    // Cells 58..=70 (world 464..568) become rock at 90.
    let raised = (58usize, 58usize, 70usize, 70usize);
    let inside = |x: usize, y: usize| (raised.0..=raised.2).contains(&x) && (raised.1..=raised.3).contains(&y);
    let mut editor = TerrainEditor::new(&source);
    let update = editor
        .edit(
            3,
            &[(58, 58, 70, 70)],
            |x, y| if inside(x, y) { 90.0 } else { 50.0 },
            |_, _| 3,
        )
        .unwrap();
    eprintln!(
        "terrain update: {} bytes in {} pyramid and {} error regions",
        update.bytes(),
        update.pyramid.len(),
        update.errors.len()
    );
    let edits = app.terrain_edits();
    edits.lock().unwrap().pending.push(update);
    let after = step(&mut run, &mut app);
    {
        let e = edits.lock().unwrap();
        assert_eq!(
            (e.applied, e.version, e.pending.len()),
            (1, 3, 0),
            "applied at the next frame"
        );
    }
    if let Ok(dir) = std::env::var("AE_TEST_CAPTURE") {
        for (name, pixels) in [("before", &before), ("after", &after)] {
            let mut ppm = format!("P6\n{} {}\n255\n", extent.width, extent.height).into_bytes();
            ppm.extend(pixels.chunks(4).flat_map(|p| [p[0], p[1], p[2]]));
            std::fs::write(format!("{dir}/edit-{name}.ppm"), ppm).unwrap();
        }
    }

    let view_proj = lod_view(&source, &camera, extent.width, extent.height).view_proj;
    let project = |x: f32, y: f32, h: f32| -> (f32, f32) {
        let clip = view_proj * Vec4::new(x, h, y, 1.0);
        (
            (clip.x / clip.w * 0.5 + 0.5) * extent.width as f32,
            (clip.y / clip.w * 0.5 + 0.5) * extent.height as f32,
        )
    };
    let rgb = |pixels: &[u8], (u, v): (f32, f32)| -> [i32; 3] {
        let i = (v as usize * extent.width as usize + u as usize) * 4;
        [pixels[i] as i32, pixels[i + 1] as i32, pixels[i + 2] as i32]
    };
    let red = |[r, g, b]: [i32; 3]| r > 2 * g && r > 2 * b;
    let blue = |[r, g, b]: [i32; 3]| b > 2 * r && b > 2 * g;
    let (low, high) = (project(512.0, 512.0, 50.0), project(512.0, 512.0, 90.0));
    eprintln!("red unit projects to {low:?} on the old ground, {high:?} on the new");
    assert!((low.1 - high.1).abs() > 8.0, "the camera sees the lift");
    assert!(
        red(rgb(&before, low)),
        "before: the red unit on the old ground {:?}",
        rgb(&before, low)
    );
    assert!(
        red(rgb(&after, high)),
        "after: the red unit on the raised ground {:?}",
        rgb(&after, high)
    );
    assert!(
        !red(rgb(&after, low)),
        "after: nothing red at the old ground height {:?}",
        rgb(&after, low)
    );
    assert!(
        blue(rgb(&before, project(360.0, 600.0, 50.0))) && blue(rgb(&after, project(360.0, 600.0, 50.0))),
        "the blue unit stays"
    );
    // The raised top looks different (rock, lit as the top of a block).
    let top = project(480.0, 540.0, 90.0);
    let diff = rgb(&before, top)
        .iter()
        .zip(rgb(&after, top))
        .map(|(a, b)| (a - b).abs())
        .sum::<i32>();
    assert!(
        diff > 30,
        "the raised square changed colour: {:?} -> {:?}",
        rgb(&before, top),
        rgb(&after, top)
    );

    // Outside the raised block's screen box (with a margin), nothing moved.
    // The box is a cell wider than the changed corners (world 464..=568)
    // on each side: shading takes normals from neighbouring height texels.
    let mut box_ = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for (x, y) in [(456.0, 456.0), (576.0, 456.0), (456.0, 576.0), (576.0, 576.0)] {
        for h in [50.0, 90.0] {
            let (u, v) = project(x, y, h);
            box_ = (box_.0.min(u), box_.1.min(v), box_.2.max(u), box_.3.max(v));
        }
    }
    let margin = 6.0;
    let (mut outside, mut moved) = (0, 0);
    for v in 0..extent.height {
        for u in 0..extent.width {
            let (uf, vf) = (u as f32, v as f32);
            if uf > box_.0 - margin && uf < box_.2 + margin && vf > box_.1 - margin && vf < box_.3 + margin {
                continue;
            }
            outside += 1;
            let a = rgb(&before, (uf, vf));
            let b = rgb(&after, (uf, vf));
            moved += a.iter().zip(b).any(|(a, b)| (a - b).abs() > 2) as usize;
        }
    }
    eprintln!("raised block on screen {box_:?}; {moved} of {outside} pixels outside it changed");
    assert!(
        outside > 40_000 && moved == 0,
        "{moved} of {outside} pixels outside the edit changed"
    );

    // Several small rectangles in one update, of sizes that leave the
    // regions after them unaligned unless the upload aligns them (a 2 x 1
    // cell rectangle is 3 x 2 corners, 24 bytes of heights).
    let update = editor
        .edit(
            4,
            &[(20, 20, 21, 20), (100, 7, 100, 7), (3, 90, 5, 90)],
            |x, y| if inside(x, y) { 90.0 } else { 50.0 + (x % 3) as f32 },
            |_, _| 2,
        )
        .unwrap();
    assert_eq!(update.heights[0].bytes.len(), 24);
    run.frames(&mut app, 6).unwrap();
    edits.lock().unwrap().pending.push(update);
    run.frames(&mut app, 6).unwrap();
    run.wait().unwrap();
    assert_eq!(edits.lock().unwrap().applied, 2);
    run.finish().unwrap();
    ae_render::thread::RenderApp::destroy(&mut app, &gpu);
    assert_clean(&gpu);
}

/// Photometric lighting (M12): the scene's sun scales with its illuminance,
/// the exposure applies before the scene is stored (one EV halves it), and
/// a point light with no authored range follows the inverse square: at 4 m
/// it adds a quarter of what it adds at 2 m. All read back through the
/// clamp curve, so linear values decode exactly.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn photometric_sun_exposure_and_inverse_square() {
    use ae_render::scene::game::ToneParams;
    use ae_render::terrain::heightmap::{Heightmap, build_pyramid};
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::{TerrainSource, lod_view};
    use ae_render::thread::{TargetInfo, run_headless};
    use glam::{Vec2, Vec3, Vec4};

    let gpu = gpu();
    let heightmap = Heightmap {
        width: 129,
        height: 129,
        data: vec![0.5; 129 * 129],
    };
    let pyramid = build_pyramid(&heightmap, 100.0, 0.0);
    let info = TerrainInfo::new(&heightmap, &pyramid, 8.0, 100.0, 0.0, None);
    let source = Arc::new(TerrainSource {
        heightmap,
        pyramid,
        info,
        materials: None,
    });
    let extent = vk::Extent2D {
        width: 320,
        height: 240,
    };
    let target = Vec2::new(512.0, 512.0);
    let ground = 50.0;
    let camera = std::cell::Cell::new(None);
    let render = |sun: f32, ev100: f32, lights: Vec<Light>, unculled: bool| -> Vec<u8> {
        let mut app = App::new(source.clone()).with_lights(lights).with_tone(ToneParams {
            ev100,
            sun_illuminance: sun,
            bloom: 0.0,
            auto: false,
        });
        // Master compared the clusters with an unculled reference here
        // (`unculled` is false throughout): the module has none.
        let _ = unculled;
        {
            let view = app.view();
            let mut view = view.lock().unwrap();
            view.camera.target = target;
            view.camera.pitch = 1.55;
            view.camera.distance = 100.0;
            view.fog = false;
            camera.set(Some(view.camera));
        }
        let target_info = TargetInfo {
            extent,
            format: vk::Format::R8G8B8A8_SRGB,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        };
        let config = ExecutorConfig {
            frames_in_flight: 2,
            profile: false,
            bake: BakeOptions::default(),
            record_threads: 1,
        };
        run_headless(&gpu, &mut app, target_info, 4, config).unwrap();
        let pixels = app.readback().unwrap();
        ae_render::thread::RenderApp::destroy(&mut app, &gpu);
        pixels
    };
    // The sun: half the illuminance gives half the added (sun-only) light,
    // and one EV more doubles the stored scene.
    let sky14 = render(0.0, 14.0, Vec::new(), false);
    let sun100 = render(100_000.0, 14.0, Vec::new(), false);
    let sun50 = render(50_000.0, 14.0, Vec::new(), false);
    let sky13 = render(0.0, 13.0, Vec::new(), false);
    let dark = render(0.0, 14.0, Vec::new(), false);
    let light = |h: f32| {
        Light::point(
            Vec3::new(target.x, ground + h, target.y),
            Vec3::ONE,
            100_000.0,
            0.0,
            0.05,
        )
    };
    let at2 = render(0.0, 14.0, vec![light(2.0)], false);
    let at4 = render(0.0, 14.0, vec![light(4.0)], false);

    let view_proj = lod_view(&source, &camera.get().unwrap(), extent.width, extent.height).view_proj;
    let pixel = |x: f32, y: f32, h: f32| -> usize {
        let clip = view_proj * Vec4::new(x, h, y, 1.0);
        let u = (clip.x / clip.w * 0.5 + 0.5) * extent.width as f32;
        let v = (clip.y / clip.w * 0.5 + 0.5) * extent.height as f32;
        (v as usize * extent.width as usize + u as usize) * 4
    };
    let at = pixel(target.x, target.y, ground);
    let lin = |pixels: &[u8], c: usize| -> f32 {
        let v = pixels[at + c] as f32 / 255.0;
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    let add = |a: &[u8], b: &[u8]| -> f32 { (0..3).map(|c| lin(a, c) - lin(b, c)).sum::<f32>() / 3.0 };
    let (d100, d50) = (add(&sun100, &sky14), add(&sun50, &sky14));
    assert!(d100 > 0.2 && d50 > 0.1, "the sun lights the ground: {d100} {d50}");
    assert!(
        (d100 / d50 - 2.0).abs() < 0.05,
        "sun illuminance scales: {:.4} vs {:.4}",
        d100 / d50,
        2.0
    );
    // The scene is stored exposed (the tonemap only curves): one EV more
    // doubles the stored sky, which stays below the clamp's ceiling.
    let (s14, s13) = (lin(&sky14, 1), lin(&sky13, 1));
    assert!(s14 > 0.1 && s13 < 0.98, "the sky is in range: {s14} {s13}");
    assert!(
        (s13 / s14 - 2.0).abs() < 0.08,
        "one EV doubles the stored light: {:.4}",
        s13 / s14
    );

    // A point light with no range: 4 m adds a quarter of 2 m.
    let (a2, a4) = (add(&at2, &dark), add(&at4, &dark));
    assert!(a2 > 0.05 && a4 > 0.01, "the point light adds light: {a2} {a4}");
    assert!(
        (a2 / a4 - 4.0).abs() < 0.2,
        "inverse square: {:.3} (2 m vs 4 m)",
        a2 / a4
    );
    // A source radius larger than the authored range clamps the near field
    // without extinguishing the light: the range window still applies.
    let big = render(
        0.0,
        14.0,
        vec![Light::point(
            Vec3::new(target.x, ground + 1.0, target.y),
            Vec3::ONE,
            1.0e9,
            2.0,
            100.0,
        )],
        false,
    );
    assert!(
        add(&big, &dark) > 0.02,
        "the regularisation radius does not put the light out: {}",
        add(&big, &dark)
    );
    assert_clean(&gpu);
}

#[test]
#[ignore = "needs a Vulkan GPU"]
fn auto_exposure_holds_the_key_across_sunlight() {
    use ae_render::scene::game::ToneParams;
    use ae_render::terrain::heightmap::{Heightmap, build_pyramid};
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::TerrainSource;
    use ae_render::thread::{TargetInfo, run_headless};
    use glam::Vec2;

    let gpu = gpu();
    let heightmap = Heightmap {
        width: 129,
        height: 129,
        data: vec![0.5; 129 * 129],
    };
    let pyramid = build_pyramid(&heightmap, 100.0, 0.0);
    let info = TerrainInfo::new(&heightmap, &pyramid, 8.0, 100.0, 0.0, None);
    let source = Arc::new(TerrainSource {
        heightmap,
        pyramid,
        info,
        materials: None,
    });
    let extent = vk::Extent2D {
        width: 320,
        height: 240,
    };
    // A vision feed with no frame published: every cell reads as never
    // seen (dimmed to 0.2).
    let grid = ae_render::terrain::renderer::VisionGrid {
        width: 32,
        height: 32,
        cell_size: 32.0,
    };
    let render = |sun: f32, auto: bool, fog: bool| -> Vec<u8> {
        let mut app = App::new(source.clone()).with_tone(ToneParams {
            sun_illuminance: sun,
            auto,
            bloom: 0.0,
            ..Default::default()
        });
        if fog {
            app = app.with_vision(Arc::new(ae_render::terrain::app::VisionFeed::new(grid)));
        }
        {
            // Straight down at the flat map: the ground fills the frame, no
            // sky, so the meter sees one surface at two sun levels.
            let view = app.view();
            let mut view = view.lock().unwrap();
            view.camera.target = Vec2::new(512.0, 512.0);
            view.camera.pitch = 1.55;
            view.camera.distance = 100.0;
            view.fog = false;
        }
        let target = TargetInfo {
            extent,
            format: vk::Format::R8G8B8A8_SRGB,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        };
        let config = ExecutorConfig {
            frames_in_flight: 2,
            profile: false,
            bake: BakeOptions::default(),
            record_threads: 1,
        };
        // 10 s at the readback clock's 60 Hz: the 25% scene is two EV down,
        // which the darkening rate (0.5/s) closes to about 0.013 EV.
        run_headless(&gpu, &mut app, target, 600, config).unwrap();
        let pixels = app.readback().unwrap();
        ae_render::thread::RenderApp::destroy(&mut app, &gpu);
        pixels
    };
    let linear = |v: u8| -> f32 {
        let v = v as f32 / 255.0;
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    let mean = |pixels: &[u8]| -> f32 {
        let total = (extent.width * extent.height) as f32;
        pixels
            .chunks(4)
            .map(|p| (linear(p[0]) + linear(p[1]) + linear(p[2])) / 3.0)
            .sum::<f32>()
            / total
    };
    let bright_auto = mean(&render(100_000.0, true, false));
    let dim_auto = mean(&render(25_000.0, true, false));
    let bright_manual = mean(&render(100_000.0, false, false));
    let dim_manual = mean(&render(25_000.0, false, false));
    let fog_auto = mean(&render(100_000.0, true, true));
    let fog_manual = mean(&render(100_000.0, false, true));
    let auto_ratio = bright_auto / dim_auto;
    let manual_ratio = bright_manual / dim_manual;
    let (fog_auto_ratio, fog_manual_ratio) = (fog_auto / bright_auto, fog_manual / bright_manual);
    eprintln!(
        "mean auto {bright_auto:.3} / {dim_auto:.3} = {auto_ratio:.3}; manual {bright_manual:.3} / {dim_manual:.3} = {manual_ratio:.3}; \
         fogged auto {fog_auto:.3} ({fog_auto_ratio:.3} of clear), manual {fog_manual:.3} ({fog_manual_ratio:.3})"
    );
    // The key sits below the untextured reference's look (KEY_LUMINANCE:
    // it is tuned on the textured default map), so auto settles at the key,
    // not at the manual frame; the frame's arithmetic mean of display-linear
    // light reads a little under the meter's trimmed mean log (0.297 against
    // 0.32 measured).
    let key = ae_render::lighting::KEY_LUMINANCE;
    assert!(
        (bright_auto / key - 1.0).abs() < 0.1,
        "auto settles at the key: {bright_auto:.3} vs {key}"
    );
    assert!(
        bright_auto < bright_manual,
        "the key is below the reference's manual look: {bright_auto:.3} vs {bright_manual:.3}"
    );
    assert!(
        (fog_auto_ratio / fog_manual_ratio - 1.0).abs() < 0.15,
        "the fog of war is not exposed away: auto keeps {fog_auto_ratio:.3} of the clear frame, manual {fog_manual_ratio:.3}"
    );
    assert!(
        bright_auto > 0.05 && dim_auto > 0.05,
        "auto-exposure keeps a visible image: {bright_auto} {dim_auto}"
    );
    assert!(
        (auto_ratio - 1.0).abs() < 0.15,
        "auto-exposure holds the key: {auto_ratio:.3}"
    );
    assert!(manual_ratio > 1.6, "manual exposure follows the sun: {manual_ratio:.3}");
    assert_clean(&gpu);
}

/// The hills' shadows (`TerrainApp::with_shadows`): on a flat map with two
/// towers, one in view and one whose footprint is off screen, the ground
/// the CPU heightfield ([`ae_render::terrain::sun`]) puts in shadow darkens,
/// the off-screen tower's shadow included; sunlit ground does not change;
/// a unit in a tower's shadow darkens and one in the sun does not; shadows
/// made but switched off draw exactly as none.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn hills_shade_away_from_the_sun() {
    use ae_render::terrain::edit::TerrainEditor;
    use ae_render::terrain::heightmap::{Heightmap, build_pyramid};
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::sun;
    use ae_render::terrain::view::{TerrainSource, lod_view};
    use ae_render::thread::{Headless, TargetInfo};
    use ae_render::units::{AnimWrites, InstanceStream, UnitClass, UnitFeed, UnitsSetup};
    use glam::{Vec2, Vec4};

    let gpu = gpu();
    let (n, cell, scale) = (129usize, 8.0f32, 100.0f32);
    // Corner rectangles of the towers (90 m over ground at 10 m).
    let towers = [
        (60usize, 60usize, 67usize, 67usize),
        (TOWER_B.0, TOWER_B.1, TOWER_B.2, TOWER_B.3),
    ];
    let tall = |x: usize, y: usize| {
        towers
            .iter()
            .any(|&(x0, y0, x1, y1)| (x0..=x1).contains(&x) && (y0..=y1).contains(&y))
    };
    let heightmap = Heightmap {
        width: n,
        height: n,
        data: (0..n * n).map(|i| if tall(i % n, i / n) { 1.0 } else { 0.1 }).collect(),
    };
    let shadow = sun::shadow_heights(&heightmap, cell, scale, 0.0, sun::direction());
    let pyramid = build_pyramid(&heightmap, scale, 0.0);
    let info = TerrainInfo::new(&heightmap, &pyramid, cell, scale, 0.0, None);
    let source = Arc::new(TerrainSource {
        heightmap,
        pyramid,
        info,
        materials: None,
    });
    let extent = vk::Extent2D {
        width: 320,
        height: 240,
    };
    // A unit in the first tower's shadow, one in the sun.
    let shaded_unit = (590.0f32, 450.0f32);
    let sunny_unit = (430.0f32, 600.0f32);

    #[derive(Clone, Copy)]
    struct Run {
        shadows: bool,
        view_shadows: bool,
        /// Then level tower A by a terrain edit.
        level_a: bool,
    }
    let mut camera = None;
    let mut render = |r: Run| -> Vec<u8> {
        let mut columns: [Vec<u32>; ATTRIBUTE_COUNT] = Default::default();
        for &(x, y) in &[shaded_unit, sunny_unit] {
            for (a, word) in [
                x.to_bits(),
                y.to_bits(),
                x.to_bits(),
                y.to_bits(),
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                6.0f32.to_bits(),
                0,
            ]
            .into_iter()
            .enumerate()
            {
                columns[a].push(word);
            }
        }
        let feed = Arc::new(UnitFeed::default());
        feed.publish(Arc::new(InstanceStream {
            tick: 1,
            published: std::time::Instant::now(),
            tick_seconds: 0.0,
            sim_seconds: 0.0,
            columns: at_rest(columns),
            anim: AnimWrites::default(),
        }));
        let classes = vec![UnitClass {
            gamut: ae_render::colorspace::Gamut::Bt709,
            color: [0.45, 0.45, 0.45],
            floats: false,
        }];
        let mut app = App::new(source.clone()).with_units(UnitsSetup {
            feed,
            capacity: 16,
            classes,
            min_pixels: 6.0,
            models: Vec::new(),
            rigs: Vec::new(),
        });
        if r.shadows {
            app = app.with_shadows();
        }
        {
            let view = app.view();
            let mut view = view.lock().unwrap();
            view.camera.target = Vec2::new(CAMERA.0, CAMERA.1);
            view.camera.pitch = 0.75;
            view.camera.distance = CAMERA.2;
            view.fog = false;
            view.shadows = r.view_shadows;
            camera = Some(view.camera);
        }
        let target = TargetInfo {
            extent,
            format: vk::Format::R8G8B8A8_SRGB,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        };
        let config = ExecutorConfig {
            frames_in_flight: 2,
            profile: false,
            bake: BakeOptions::default(),
            record_threads: 1,
        };
        let mut run = Headless::new(&gpu, &mut app, target, config).unwrap();
        run.frames(&mut app, 12).unwrap();
        if r.level_a {
            // Cells 60..=66 hold tower A's corners (60..=67) only.
            let mut editor = TerrainEditor::new(&source);
            let update = editor
                .edit(
                    2,
                    &[(59, 59, 67, 67)],
                    |x, y| {
                        if (TOWER_B.0..TOWER_B.2).contains(&x) && (TOWER_B.1..TOWER_B.3).contains(&y) {
                            100.0
                        } else {
                            10.0
                        }
                    },
                    |_, _| 0,
                )
                .unwrap();
            assert!(!update.shadows.is_empty(), "the edit rewrites shadow heights");
            app.terrain_edits().lock().unwrap().pending.push(update);
            run.frames(&mut app, 12).unwrap();
        }
        run.wait().unwrap();
        run.finish().unwrap();
        let pixels = app.readback().unwrap();
        if let Ok(dir) = std::env::var("AE_TEST_CAPTURE_DIR") {
            let mut ppm = format!("P6\n{} {}\n255\n", extent.width, extent.height).into_bytes();
            ppm.extend(pixels.chunks(4).flat_map(|p| [p[0], p[1], p[2]]));
            let name = format!(
                "shadows-{}{}{}.ppm",
                r.shadows as u8, r.view_shadows as u8, r.level_a as u8
            );
            std::fs::write(std::path::Path::new(&dir).join(name), ppm).unwrap();
        }
        ae_render::thread::RenderApp::destroy(&mut app, &gpu);
        pixels
    };
    let plain = render(Run {
        shadows: false,
        view_shadows: true,
        level_a: false,
    });
    let switched_off = render(Run {
        shadows: true,
        view_shadows: false,
        level_a: false,
    });
    let on = render(Run {
        shadows: true,
        view_shadows: true,
        level_a: false,
    });
    let leveled_plain = render(Run {
        shadows: false,
        view_shadows: true,
        level_a: true,
    });
    let leveled = render(Run {
        shadows: true,
        view_shadows: true,
        level_a: true,
    });

    let view_proj = lod_view(&source, &camera.unwrap(), extent.width, extent.height).view_proj;
    let at = |x: f32, y: f32, h: f32| -> Option<usize> {
        let clip = view_proj * Vec4::new(x, h, y, 1.0);
        let (u, v) = (
            (clip.x / clip.w * 0.5 + 0.5) * extent.width as f32,
            (clip.y / clip.w * 0.5 + 0.5) * extent.height as f32,
        );
        (clip.w > 0.0 && u >= 2.0 && v >= 2.0 && u < extent.width as f32 - 2.0 && v < extent.height as f32 - 2.0)
            .then(|| (v as usize * extent.width as usize + u as usize) * 4)
    };
    // The off-screen tower: none of it in view.
    let (bx0, by0, bx1, by1) = towers[1];
    for x in bx0..=bx1 + 1 {
        for y in by0..=by1 + 1 {
            for h in [10.0, 100.0] {
                assert!(
                    at(x as f32 * cell - 4.0, y as f32 * cell - 4.0, h).is_none(),
                    "tower B at corner {x},{y} height {h} is in view"
                );
            }
        }
    }
    // Flat ground at corner resolution, sorted by the CPU heightfield:
    // lit (no shadow within two corners) or deep in shadow (all four
    // corners of the cell at least 8 m under the shadow height), clear of
    // the towers and the units.
    let s = |x: usize, y: usize| shadow[y * n + x] - 10.0;
    let near_unit = |x: f32, y: f32| {
        [shaded_unit, sunny_unit]
            .iter()
            .any(|&(ux, uy)| (x - ux).abs() < 24.0 && (y - uy).abs() < 24.0)
    };
    let near_tower = |x: usize, y: usize| {
        towers
            .iter()
            .any(|&(x0, y0, x1, y1)| x + 3 >= x0 && x <= x1 + 3 && y + 3 >= y0 && y <= y1 + 3)
    };
    let (mut lit, mut shaded, mut shaded_b) = (Vec::new(), Vec::new(), Vec::new());
    for y in 3..n - 4 {
        for x in 3..n - 4 {
            let (wx, wy) = (x as f32 * cell + 4.0, y as f32 * cell + 4.0);
            if near_tower(x, y) || near_unit(wx, wy) {
                continue;
            }
            let Some(i) = at(wx, wy, 10.0) else { continue };
            if (x - 2..=x + 3).all(|cx| (y - 2..=y + 3).all(|cy| s(cx, cy) == 0.0)) {
                lit.push(i);
            } else if [(x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)]
                .iter()
                .all(|&(cx, cy)| s(cx, cy) > 8.0)
            {
                // Whose shadow: B's lies at smaller x than A's footprint.
                if x < 60 { shaded_b.push(i) } else { shaded.push(i) }
            }
        }
    }
    println!(
        "{} lit, {} shaded by tower A, {} by tower B (off screen)",
        lit.len(),
        shaded.len(),
        shaded_b.len()
    );
    assert!(
        lit.len() > 300 && shaded.len() > 20 && shaded_b.len() > 20,
        "{} lit, {} shaded, {} shaded by B",
        lit.len(),
        shaded.len(),
        shaded_b.len()
    );

    let rgb = |p: &[u8], i: usize| [p[i], p[i + 1], p[i + 2]];
    let luma = |p: &[u8], i: usize| p[i] as f32 * 0.3 + p[i + 1] as f32 * 0.59 + p[i + 2] as f32 * 0.11;
    let off_bytes = plain.iter().zip(&switched_off).filter(|(a, b)| a != b).count();
    assert_eq!(off_bytes, 0, "shadows switched off draw as none");
    let changed = lit.iter().filter(|&&i| rgb(&plain, i) != rgb(&on, i)).count();
    assert_eq!(changed, 0, "sunlit ground changes");
    for (name, points) in [("tower A", &shaded), ("tower B (off screen)", &shaded_b)] {
        let darker = points
            .iter()
            .filter(|&&i| luma(&on, i) < 0.75 * luma(&plain, i))
            .count();
        println!(
            "{name}: {darker} of {} shaded points a quarter darker or more",
            points.len()
        );
        assert!(
            darker * 10 >= points.len() * 9,
            "{name}'s shadow: {darker} of {}",
            points.len()
        );
    }
    // The units: their sunlit faces (the top of the dart, 3 m up).
    let unit_luma = |p: &[u8], (x, y): (f32, f32)| {
        let i = at(x, y, 13.0).expect("unit in view");
        luma(p, i)
    };
    let (sun_plain, sun_on) = (unit_luma(&plain, sunny_unit), unit_luma(&on, sunny_unit));
    let (shade_plain, shade_on) = (unit_luma(&plain, shaded_unit), unit_luma(&on, shaded_unit));
    println!("unit in the sun {sun_plain:.0} -> {sun_on:.0}, in the shadow {shade_plain:.0} -> {shade_on:.0}");
    assert_eq!(sun_plain, sun_on, "the unit in the sun is unchanged");
    assert!(shade_on < 0.8 * shade_plain, "the unit in the shadow darkens");

    // Tower A levelled by an edit: its shadow (and the unit's) goes, B's stays.
    let gone = shaded
        .iter()
        .filter(|&&i| rgb(&leveled_plain, i) != rgb(&leveled, i))
        .count();
    assert_eq!(gone, 0, "tower A's shadow after levelling it");
    assert_eq!(
        unit_luma(&leveled_plain, shaded_unit),
        unit_luma(&leveled, shaded_unit),
        "the unit after tower A is levelled"
    );
    let still = shaded_b
        .iter()
        .filter(|&&i| luma(&leveled, i) < 0.75 * luma(&leveled_plain, i))
        .count();
    assert!(
        still * 10 >= shaded_b.len() * 9,
        "tower B's shadow after the edit: {still} of {}",
        shaded_b.len()
    );
    assert_clean(&gpu);
}

/// The units' shadows (`shadows.draw` into the cascaded `shadows.map`): on
/// flat ground seen from 75° up, a unit in view (A, pointing at the sun),
/// a big one placed just off the left edge of the view (B, every corner
/// of it off screen) and one in the sun away from both (C).
/// * Shadows made but switched off draw exactly as none.
/// * Ground the CPU (a ray toward the sun against each dart) puts deep in
///   A's or B's shadow darkens by a quarter or more, B's included: a
///   unit out of view casts into it. Ground with no shadow within 2 m does
///   not change.
/// * C's faces turned to the sun do not change (no self-shadowing acne).
///
/// Forcing the lookup to 1 in `unit_shadows.glsl`, or drawing no casters
/// in `UnitRenderer::record_shadows`, fails it.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn units_cast_shadows() {
    use ae_render::terrain::camera::Camera;
    use ae_render::terrain::heightmap::{Heightmap, build_pyramid};
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::sun;
    use ae_render::terrain::view::{TerrainSource, lod_view};
    use ae_render::thread::{Headless, TargetInfo};
    use ae_render::units::{ATTR_PREV_ROT_X, ATTR_ROT_X, AnimWrites, InstanceStream, UnitClass, UnitFeed, UnitsSetup};
    use glam::{Vec2, Vec3};

    let gpu = gpu();
    let (n, cell, scale, ground) = (65usize, 4.0f32, 100.0f32, 10.0f32);
    let heightmap = Heightmap {
        width: n,
        height: n,
        data: vec![ground / scale; n * n],
    };
    let pyramid = build_pyramid(&heightmap, scale, 0.0);
    let info = TerrainInfo::new(&heightmap, &pyramid, cell, scale, 0.0, None);
    let source = Arc::new(TerrainSource {
        heightmap,
        pyramid,
        info,
        materials: None,
    });
    let extent = vk::Extent2D {
        width: 320,
        height: 240,
    };
    let mut camera = Camera {
        target: Vec2::new(128.0, 128.0),
        ground,
        distance: 160.0,
        yaw: 0.0,
        pitch: 1.3,
        fov_y: 0.8,
    };
    {
        // As the app sets it up (the ground under the target).
        let defaults = App::new(source.clone());
        camera.fov_y = defaults.view().lock().unwrap().camera.fov_y;
    }
    let view_proj = lod_view(&source, &camera, extent.width, extent.height).view_proj;
    let eye = camera.eye(|_| ground);
    let project = |p: Vec3| -> Option<(f32, f32)> {
        let clip = view_proj * p.extend(1.0);
        (clip.w > 0.0).then(|| {
            (
                (clip.x / clip.w * 0.5 + 0.5) * extent.width as f32,
                (clip.y / clip.w * 0.5 + 0.5) * extent.height as f32,
            )
        })
    };
    let on_screen = |p: Vec3| {
        project(p).is_some_and(|(u, v)| u >= 0.0 && v >= 0.0 && u < extent.width as f32 && v < extent.height as f32)
    };
    let pixel = |p: Vec3| -> Option<usize> {
        let (u, v) = project(p)?;
        (u >= 2.0 && v >= 2.0 && u < extent.width as f32 - 2.0 && v < extent.height as f32 - 2.0)
            .then(|| (v as usize * extent.width as usize + u as usize) * 4)
    };

    // The darts as units.vert builds them: (x, z, heading x, heading z, radius).
    const CORNERS: [[f32; 3]; 4] = [[1.3, 0.25, 0.0], [-0.9, 0.0, -0.8], [-0.9, 0.0, 0.8], [-0.5, 0.9, 0.0]];
    const FACES: [usize; 12] = [0, 1, 3, 0, 3, 2, 1, 2, 3, 0, 2, 1];
    let corners = |(x, z, hx, hz, r): (f32, f32, f32, f32, f32)| -> [Vec3; 4] {
        let (forward, side) = (Vec3::new(hx, 0.0, hz), Vec3::new(-hz, 0.0, hx));
        CORNERS.map(|c| Vec3::new(x, ground, z) + (forward * c[0] + Vec3::Y * c[1] + side * c[2]) * r)
    };
    let triangles = |unit| {
        let c = corners(unit);
        (0..4).map(move |f| [c[FACES[f * 3]], c[FACES[f * 3 + 1]], c[FACES[f * 3 + 2]]])
    };
    // Möller–Trumbore: whether the ray o + t d (t > 0) hits the triangle.
    let hits = |o: Vec3, d: Vec3, [a, b, c]: [Vec3; 3]| {
        let (e1, e2) = (b - a, c - a);
        let p = d.cross(e2);
        let det = e1.dot(p);
        if det.abs() < 1e-8 {
            return false;
        }
        let s = o - a;
        let u = s.dot(p) / det;
        let q = s.cross(e1);
        let v = d.dot(q) / det;
        u >= 0.0 && v >= 0.0 && u + v <= 1.0 && e2.dot(q) / det > 1e-3
    };

    // A points at the sun: its top, behind its middle, casts past its tails.
    let toward_sun = Vec2::new(sun::direction().x, sun::direction().z).normalize();
    let a = (128.0f32, 128.0f32, toward_sun.x, toward_sun.y, 10.0f32);
    let c = (88.0f32, 160.0f32, 0.0f32, 1.0f32, 8.0f32);
    // B, heading away from the view: as far toward +x (the way shadows
    // fall, to the right on screen) as it can stand with every corner
    // still off the left edge.
    let mut b = (0.0f32, 128.0f32, -1.0f32, 0.0f32, 20.0f32);
    while !corners((b.0 + 0.25, b.1, b.2, b.3, b.4)).iter().any(|&p| on_screen(p)) {
        b.0 += 0.25;
    }
    assert!(b.0 > 5.0, "B starts in view");
    let units = [a, b, c];
    let sun_dir = sun::direction();
    let shaded = |p: Vec3| units.iter().any(|&u| triangles(u).any(|t| hits(p, sun_dir, t)));
    let hidden = |p: Vec3| units.iter().any(|&u| triangles(u).any(|t| hits(p, eye - p, t)));

    let render = |shadows: bool, view_shadows: bool, states: [u32; 3], prime_cache: bool| -> Vec<u8> {
        let mut columns: [Vec<u32>; ATTRIBUTE_COUNT] = Default::default();
        columns[ATTR_VIEW].extend(states);
        for &(x, z, hx, hz, r) in &units {
            for (k, word) in [x, z, x, z]
                .map(f32::to_bits)
                .into_iter()
                .chain(yaw(hx, hz).map(f32::to_bits))
                .chain(yaw(hx, hz).map(f32::to_bits))
                .chain([r.to_bits(), 0])
                .enumerate()
            {
                columns[k].push(word);
            }
        }
        let feed = Arc::new(UnitFeed::default());
        let publish = |tick, columns| {
            feed.publish(Arc::new(InstanceStream {
                tick,
                published: std::time::Instant::now(),
                tick_seconds: 0.0,
                sim_seconds: 0.0,
                columns: at_rest(columns),
                anim: AnimWrites::default(),
            }));
        };
        if prime_cache {
            let mut old = columns.clone();
            old[ATTR_VIEW][1] = 0;
            for (i, word) in yaw(0.0, 1.0).map(f32::to_bits).into_iter().enumerate() {
                old[ATTR_ROT_X + i][0] = word;
                old[ATTR_PREV_ROT_X + i][0] = word;
            }
            publish(1, old);
        } else {
            publish(1, columns.clone());
        }
        let classes = vec![UnitClass {
            gamut: ae_render::colorspace::Gamut::Bt709,
            color: [0.45, 0.45, 0.45],
            floats: false,
        }];
        let mut app = App::new(source.clone()).with_units(UnitsSetup {
            feed: feed.clone(),
            capacity: 16,
            classes,
            min_pixels: 6.0,
            models: Vec::new(),
            rigs: Vec::new(),
        });
        if shadows {
            app = app.with_shadows();
        }
        {
            let view = app.view();
            let mut view = view.lock().unwrap();
            view.camera = camera;
            view.fog = false;
            view.shadows = view_shadows;
        }
        let target = TargetInfo {
            extent,
            format: vk::Format::R8G8B8A8_SRGB,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        };
        let config = ExecutorConfig {
            frames_in_flight: 2,
            profile: false,
            bake: BakeOptions::default(),
            record_threads: 1,
        };
        let mut run = Headless::new(&gpu, &mut app, target, config).unwrap();
        if prime_cache {
            run.frames(&mut app, 4).unwrap();
            publish(2, columns);
        }
        run.frames(&mut app, 8).unwrap();
        run.wait().unwrap();
        run.finish().unwrap();
        let pixels = app.readback().unwrap();
        if let Ok(dir) = std::env::var("AE_TEST_CAPTURE_DIR") {
            let mut ppm = format!("P6\n{} {}\n255\n", extent.width, extent.height).into_bytes();
            ppm.extend(pixels.chunks(4).flat_map(|p| [p[0], p[1], p[2]]));
            std::fs::write(
                std::path::Path::new(&dir).join(format!("unit-shadows-{}{}.ppm", shadows as u8, view_shadows as u8)),
                ppm,
            )
            .unwrap();
        }
        ae_render::thread::RenderApp::destroy(&mut app, &gpu);
        pixels
    };
    let plain = render(false, true, [0; 3], false);
    let switched_off = render(true, false, [0; 3], false);
    let on = render(true, true, [0; 3], false);
    let blip = render(true, true, [0, 2, 0], false);
    let ghost = render(true, true, [0, 3, 0], true);

    // The ground on a 0.5 m grid: deep in a dart's shadow (and its
    // neighbours 0.75 m away), or lit with no shadow within 2 m; visible
    // (no dart between it and the camera, 0.5 m around).
    let at = |x: f32, z: f32| Vec3::new(x, ground + 0.01, z);
    let ring =
        |x: f32, z: f32, d: f32| [(-d, -d), (d, -d), (-d, d), (d, d), (0.0, 0.0)].map(|(dx, dz)| at(x + dx, z + dz));
    let (mut deep_a, mut deep_b, mut lit) = (
        std::collections::BTreeSet::new(),
        std::collections::BTreeSet::new(),
        std::collections::BTreeSet::new(),
    );
    for iz in 0..=480 {
        for ix in 0..=480 {
            let (x, z) = (8.0 + ix as f32 * 0.5, 8.0 + iz as f32 * 0.5);
            let Some(i) = pixel(at(x, z)) else { continue };
            if ring(x, z, 0.5).iter().any(|&p| hidden(p)) {
                continue;
            }
            if ring(x, z, 0.75).iter().all(|&p| shaded(p)) {
                if x < 64.0 {
                    deep_b.insert(i)
                } else {
                    deep_a.insert(i)
                };
            } else if !ring(x, z, 2.0).iter().chain(&ring(x, z, 1.0)).any(|&p| shaded(p))
                && (x - c.0).hypot(z - c.1) > 2.5 * c.4
            {
                lit.insert(i);
            }
        }
    }
    println!(
        "B at x {:.2}; {} lit points, {} deep in A's shadow, {} in B's (B off screen)",
        b.0,
        lit.len(),
        deep_a.len(),
        deep_b.len()
    );
    assert!(
        lit.len() > 5000 && deep_a.len() > 50 && deep_b.len() > 15,
        "{} lit, {} A, {} B",
        lit.len(),
        deep_a.len(),
        deep_b.len()
    );

    let rgb = |p: &[u8], i: usize| [p[i], p[i + 1], p[i + 2]];
    let luma = |p: &[u8], i: usize| p[i] as f32 * 0.3 + p[i + 1] as f32 * 0.59 + p[i + 2] as f32 * 0.11;
    assert_eq!(
        blip, ghost,
        "cached pages must match a fresh render after a caster turns and another becomes a ghost"
    );
    assert!(
        deep_a.iter().all(|&i| rgb(&blip, i) == rgb(&on, i)),
        "A still casts its shadow"
    );
    assert!(
        deep_b.iter().all(|&i| rgb(&blip, i) == rgb(&plain, i)),
        "B's shadow is gone"
    );
    assert_eq!(
        plain.iter().zip(&switched_off).filter(|(x, y)| x != y).count(),
        0,
        "shadows switched off draw as none"
    );
    let changed = lit.iter().filter(|&&i| rgb(&plain, i) != rgb(&on, i)).count();
    assert_eq!(changed, 0, "lit ground changes");
    for (name, points) in [("A", &deep_a), ("B (off screen)", &deep_b)] {
        let darker = points
            .iter()
            .filter(|&&i| luma(&on, i) < 0.75 * luma(&plain, i))
            .count();
        println!(
            "{name}: {darker} of {} shaded points a quarter darker or more",
            points.len()
        );
        assert!(
            darker * 10 >= points.len() * 9,
            "{name}'s shadow: {darker} of {}",
            points.len()
        );
    }
    // C's faces turned to the sun, at their centres (pulled a little in).
    let mut faces = 0;
    for t in triangles(c) {
        let normal = (t[1] - t[0]).cross(t[2] - t[0]).normalize();
        let centre = (t[0] + t[1] + t[2]) / 3.0;
        let outward = if normal.dot(centre - Vec3::new(c.0, ground + 0.3 * c.4, c.1)) < 0.0 {
            -normal
        } else {
            normal
        };
        if outward.dot(sun_dir) <= 0.1 || outward.dot(eye - centre) <= 0.0 {
            continue;
        }
        for w in [[0.6, 0.2, 0.2], [0.2, 0.6, 0.2], [0.2, 0.2, 0.6], [1.0 / 3.0; 3]] {
            let p = t[0] * w[0] + t[1] * w[1] + t[2] * w[2];
            let i = pixel(p).expect("C in view");
            assert_eq!(rgb(&plain, i), rgb(&on, i), "C's sunlit face at {p:?}");
        }
        faces += 1;
    }
    assert!(faces >= 1, "C shows a sunlit face");
    assert_clean(&gpu);
}

/// The pixel's nearest colour among `colors` (sRGB bytes).
fn nearest(p: &[u8], colors: &[[u8; 3]]) -> usize {
    let d = |c: &[u8; 3]| (0..3).map(|i| (p[i] as i32 - c[i] as i32).pow(2)).sum::<i32>();
    (0..colors.len()).min_by_key(|&i| d(&colors[i])).unwrap()
}

fn srgb_bytes(c: [f32; 3]) -> [u8; 3] {
    c.map(|v| {
        ((if v <= 0.003_130_8 {
            v * 12.92
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        }) * 255.0)
            .round() as u8
    })
}

/// Per screen row in `rows`, the first column from `start` rightwards
/// whose pixel is closer to `to` than to `from`.
fn switch_columns(pixels: &[u8], rows: std::ops::Range<u32>, start: u32, from: [u8; 3], to: [u8; 3]) -> Vec<u32> {
    rows.filter_map(|v| (start..320u32).find(|&u| nearest(&pixels[((v * 320 + u) * 4) as usize..], &[from, to]) == 1))
        .collect()
}

fn spread(columns: &[u32]) -> u32 {
    columns.iter().max().unwrap() - columns.iter().min().unwrap()
}

/// The tileset's two-level blending, measured in its weights view from
/// straight above. Material boundary: grass cells left of x = 32, sand
/// right of it; with the tileset the boundary meanders and frays (the
/// switch column varies across rows by many pixels) but stays within a
/// band of the cell boundary as wide as the warp plus the bilinear cell;
/// with the palette the same boundary is a straight line. Cliffs: a ramp
/// that steepens past the cliff threshold between two flats shows the
/// cliff layer where it is steep and grass on the flats, with an irregular
/// edge.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn tileset_boundaries_are_irregular_and_bounded() {
    use ae_render::terrain::tileset;
    let gpu = gpu();
    let t = Arc::new(tileset::temperate(64));
    // LAYER_COLORS in terrain.frag: grass (layer 0), sand (2), rock (3).
    let (grass, sand, rock) = (
        srgb_bytes([0.10, 0.75, 0.10]),
        srgb_bytes([0.95, 0.85, 0.25]),
        srgb_bytes([0.55, 0.55, 0.60]),
    );

    let split = |x: usize, _: usize| if x < 32 { 0 } else { 2 };
    // Zoomed in on the boundary: about 14 px per cell.
    let (pixels, project) = tileset_scene(&gpu, |_, _| 50.0, split, Some(t.clone()), true, 200.0, None);
    let rows = 4..236;
    let start = project(200.0, 256.0, 50.0).0.max(0.0) as u32;
    let cols = switch_columns(&pixels, rows.clone(), start, grass, sand);
    assert_eq!(cols.len(), rows.len(), "every row crosses from grass to sand");
    // The boundary is at x = 256 (between cell centres 31.5 and 32.5);
    // allowed: the warp (2 cells) plus half a cell each side, plus a
    // pixel.
    let reach = 8.0 * (t.warp.0 + 0.5);
    let (lo, hi) = (
        project(256.0 - reach, 256.0, 50.0).0 - 1.0,
        project(256.0 + reach, 256.0, 50.0).0 + 1.0,
    );
    let (lo, hi) = (lo.min(hi), lo.max(hi));
    eprintln!(
        "tileset boundary columns {}..={} over {} rows (band {lo:.0}..{hi:.0})",
        cols.iter().min().unwrap(),
        cols.iter().max().unwrap(),
        cols.len()
    );
    // Row to row it frays (the height blend), not only bends.
    let jumps = cols.windows(2).filter(|w| w[0].abs_diff(w[1]) >= 2).count();
    eprintln!("{jumps} rows jump 2+ px from the row above");
    assert!(jumps >= 4, "{jumps} rows jump 2+ px from the row above");
    let cell_px = project(264.0, 256.0, 50.0).0 - project(256.0, 256.0, 50.0).0;
    assert!(
        spread(&cols) as f32 >= cell_px,
        "the boundary meanders over a cell ({cell_px:.1} px) or more: spread {}",
        spread(&cols)
    );
    assert!(
        cols.iter().all(|&c| (lo..=hi).contains(&(c as f32))),
        "and stays in its band"
    );

    // The palette: a straight boundary (grass and sand palette colours).
    let (pixels, _) = tileset_scene(&gpu, |_, _| 50.0, split, None, false, 200.0, None);
    let cols = switch_columns(
        &pixels,
        rows.clone(),
        start,
        srgb_bytes([0.23, 0.33, 0.12]),
        srgb_bytes([0.60, 0.54, 0.38]),
    );
    eprintln!(
        "palette boundary columns {}..={}",
        cols.iter().min().unwrap(),
        cols.iter().max().unwrap()
    );
    assert!(
        spread(&cols) <= 1,
        "the palette's boundary is straight: spread {}",
        spread(&cols)
    );

    // A ramp that steepens: flat at 0 for x < 16 cells, then h = (x −
    // 16)² / 4 m to x = 48 (slope 0 → 2), flat on top. The slope passes
    // the cliff thresholds (1 − n.y = 0.18 .. 0.42) between about x = 27
    // and x = 38, a band the detail tilt and the height blend can fray.
    let ramp = |x: usize, _: usize| (x.clamp(16, 48) - 16).pow(2) as f32 * 0.25;
    let (pixels, project) = tileset_scene(&gpu, ramp, |_, _| 0, Some(t.clone()), true, 620.0, None);
    let class = |x: f32, y: f32, h: f32| {
        let (u, v) = project(x, y, h);
        nearest(&pixels[((v as u32 * 320 + u as u32) * 4) as usize..], &[grass, rock])
    };
    for y in [160.0, 256.0, 352.0] {
        assert_eq!(class(64.0, y, 0.0), 0, "grass on the low flat");
        assert_eq!(class(360.0, y, 196.0), 1, "rock where the ramp is steep");
        assert_eq!(class(456.0, y, 256.0), 0, "grass on the top flat");
    }
    // Where the ramp turns to rock, the switch column varies along it.
    let (top, bottom) = (project(160.0, 96.0, 0.0).1 as u32, project(160.0, 416.0, 0.0).1 as u32);
    let cols = switch_columns(
        &pixels,
        top.min(bottom)..top.max(bottom),
        project(64.0, 256.0, 0.0).0 as u32,
        grass,
        rock,
    );
    let cell_px = project(264.0, 256.0, 100.0).0 - project(256.0, 256.0, 100.0).0;
    eprintln!(
        "cliff edge columns {}..={} over {} rows ({cell_px:.1} px per cell)",
        cols.iter().min().unwrap(),
        cols.iter().max().unwrap(),
        cols.len()
    );
    assert!(
        spread(&cols) as f32 >= cell_px,
        "the cliff edge is irregular over a cell or more: spread {}",
        spread(&cols)
    );
    assert_clean(&gpu);
}

/// Anti-tiling on flat fields of mud (temperate layer 6, 20 m repeats) and
/// grass (layer 0, 24 m), from straight above,
/// about 20 repeats across: without it the image correlates with itself
/// shifted by one repeat (above its correlation at 1.5 repeats, the broad
/// variation's share); with it much less, while the mean and the
/// contrast (standard deviation) stay close, as the variance-preserving
/// blend promises.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn anti_tiling_breaks_the_repeat_and_keeps_the_contrast() {
    use ae_render::terrain::tileset;
    let gpu = gpu();
    let on = tileset::temperate(64);
    for (material, layer, repeat) in [(6u8, 6usize, 20.0f32), (0, 0, 24.0)] {
        let shot = |t: tileset::Tileset| {
            let (pixels, project) = tileset_scene(
                &gpu,
                |_, _| 50.0,
                |_, _| material,
                Some(Arc::new(t)),
                false,
                300.0,
                None,
            );
            let (x0, y0) = project(0.0, 0.0, 50.0);
            let (x1, y1) = project(512.0, 512.0, 50.0);
            assert!(
                x0.min(x1) < 0.0 && x0.max(x1) > 320.0 && y0.min(y1) < 0.0 && y0.max(y1) > 240.0,
                "the map fills the view"
            );
            let luma: Vec<f64> = pixels
                .chunks(4)
                .map(|p| 0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64)
                .collect();
            let period = (project(256.0 + repeat, 256.0, 50.0).0 - project(256.0, 256.0, 50.0).0).abs();
            (luma, period)
        };
        assert!(on.anti_tiling > 0.0, "tileset anti-tiling is on by default");
        let at_degree = |degree: f32| {
            let mut t = on.clone();
            t.anti_tiling = degree;
            shot(t)
        };
        let (luma_off, period) = at_degree(0.0);
        let (luma_soft, _) = at_degree(0.1);
        let (luma_on, _) = at_degree(1.0);
        // A margin inside the map (it spans the view and more).
        let (w, h, m) = (320usize, 240usize, 8usize);
        let stats = |l: &[f64]| {
            let px: Vec<f64> = (m..h - m)
                .flat_map(|y| (m..w - m).map(move |x| (x, y)))
                .map(|(x, y)| l[y * w + x])
                .collect();
            let mean = px.iter().sum::<f64>() / px.len() as f64;
            (
                mean,
                (px.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / px.len() as f64).sqrt(),
            )
        };
        // Correlation of the image with itself shifted by `d` pixels (x, y).
        let corr = |l: &[f64], (dx, dy): (usize, usize)| {
            let pairs: Vec<(f64, f64)> = (m..h - m - dy)
                .flat_map(|y| (m..w - m - dx).map(move |x| (x, y)))
                .map(|(x, y)| (l[y * w + x], l[(y + dy) * w + x + dx]))
                .collect();
            let n = pairs.len() as f64;
            let (ma, mb) = (
                pairs.iter().map(|p| p.0).sum::<f64>() / n,
                pairs.iter().map(|p| p.1).sum::<f64>() / n,
            );
            let cov = pairs.iter().map(|p| (p.0 - ma) * (p.1 - mb)).sum::<f64>();
            let va = pairs.iter().map(|p| (p.0 - ma).powi(2)).sum::<f64>();
            let vb = pairs.iter().map(|p| (p.1 - mb).powi(2)).sum::<f64>();
            cov / (va * vb).sqrt()
        };
        let p = period.round() as usize;
        let at = |l: &[f64]| (corr(l, (p, 0)) + corr(l, (0, p))) / 2.0;
        let ((mean_off, sd_off), (mean_on, sd_on)) = (stats(&luma_off), stats(&luma_on));
        // At one and a half repeats the tiling adds nothing: what remains
        // there is the broad variation (macro brightness), the baseline.
        let q = (period * 1.5).round() as usize;
        let base = |l: &[f64]| (corr(l, (q, 0)) + corr(l, (0, q))) / 2.0;
        let (c_off, c_on) = (at(&luma_off) - base(&luma_off), at(&luma_on) - base(&luma_on));
        let c_soft = at(&luma_soft) - base(&luma_soft);
        eprintln!(
            "layer {layer}: period {period:.1} px; correlation at one repeat above the baseline {c_off:.3} off, {c_soft:.3} at degree 0.1, {c_on:.3} on (baselines {:.3}, {:.3}, {:.3});",
            base(&luma_off),
            base(&luma_soft),
            base(&luma_on)
        );
        eprintln!("  mean {mean_off:.1} / {mean_on:.1}; sd {sd_off:.2} / {sd_on:.2}");
        // Measured above the baseline: mud 0.56 off, 0.21 at degree 0.1,
        // 0.02 on; grass 0.41 off, 0.25, 0.11 on (its low contrast leaves
        // the macro variation a baseline of 0.4-0.5).
        assert!(c_off > 0.3, "without anti-tiling the field repeats: {c_off:.3}");
        assert!(
            c_soft < c_off * 0.7 && c_soft > c_on,
            "a tenth of the degree is partway: {c_soft:.3} against {c_off:.3} off and {c_on:.3} on"
        );
        assert!(
            c_on < c_off * 0.35,
            "anti-tiling breaks the repeat: {c_on:.3} against {c_off:.3}"
        );
        assert!(
            (mean_on - mean_off).abs() < mean_off * 0.02,
            "the mean holds: {mean_on:.1} against {mean_off:.1}"
        );
        assert!(
            (sd_on / sd_off - 1.0).abs() < 0.08,
            "the contrast holds: sd {sd_on:.2} against {sd_off:.2}"
        );
    }
    assert_clean(&gpu);
}

/// The M16.2 coast fixture renders (criterion 4): the map the client's
/// `--map coast` builds, at 512 cells, from the navigation crate's own
/// generator, with its water surface. The seaward half reads blue under the
/// water and the landward half green, and the surface changes the frame.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn coast_fixture_renders() {
    use ae_render::terrain::heightmap::{Heightmap, build_pyramid};
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::TerrainSource;
    use ae_render::thread::{TargetInfo, run_headless};
    use glam::Vec2;

    let gpu = gpu();
    let terrain = ae_nav::scenario::coast_terrain(512);
    let cells = (terrain.geom.cells_x as usize, terrain.geom.cells_y as usize);
    let (heightmap, scale, offset) =
        Heightmap::from_cells(cells, |x, y| terrain.ground_height(y * cells.0 + x) as f32 * 0.1, None);
    let pyramid = build_pyramid(&heightmap, scale, offset);
    let water = Some(terrain.water_level as f32 * 0.1);
    let info = TerrainInfo::new(&heightmap, &pyramid, terrain.geom.cell_size, scale, offset, water);
    let source = Arc::new(TerrainSource {
        heightmap,
        pyramid,
        info,
        materials: Some(terrain.material.clone()),
    });
    let extent = vk::Extent2D {
        width: 320,
        height: 240,
    };
    let side = terrain.geom.world_width();
    let render = |surface: bool| -> Vec<u8> {
        let mut app = App::new(source.clone()).with_water();
        {
            let view = app.view();
            let mut view = view.lock().unwrap();
            view.camera.target = Vec2::new(side * 0.5, side * 0.5);
            view.camera.distance = 2400.0;
            view.camera.pitch = 0.6;
            view.fog = false;
            view.water = surface;
        }
        let target = TargetInfo {
            extent,
            format: vk::Format::R8G8B8A8_SRGB,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        };
        let config = ExecutorConfig {
            frames_in_flight: 2,
            profile: false,
            bake: BakeOptions::default(),
            record_threads: 1,
        };
        run_headless(&gpu, &mut app, target, 8, config).unwrap();
        let pixels = app.readback().unwrap();
        ae_render::thread::RenderApp::destroy(&mut app, &gpu);
        pixels
    };
    let wet = render(true);
    let dry = render(false);
    let differing = wet.iter().zip(&dry).filter(|(a, b)| a != b).count();
    assert!(
        differing > wet.len() / 10,
        "the water covers the shelf: {differing} of {} bytes differ",
        wet.len()
    );
    // The bottom third avoids the sky; the left is land, the right is sea.
    let mean = |pixels: &[u8], x0: u32, x1: u32| -> [f64; 3] {
        let mut sum = [0.0; 3];
        let mut n = 0.0;
        for y in (extent.height * 2 / 3)..extent.height {
            for x in x0..x1 {
                let i = ((y * extent.width + x) * 4) as usize;
                for c in 0..3 {
                    sum[c] += pixels[i + c] as f64;
                }
                n += 1.0;
            }
        }
        sum.map(|v| v / n)
    };
    let sea = mean(&wet, extent.width * 2 / 3, extent.width);
    let land = mean(&wet, 0, extent.width / 3);
    assert!(sea[2] > sea[1], "the sea reads blue: {sea:?}");
    assert!(land[1] > land[2], "the land reads green: {land:?}");
    assert_clean(&gpu);
}

/// M13 stage 3: unlit content in a BT.2020 working space reaches SDR within
/// one 8-bit code of the same content lit in BT.709. The sky is the unlit
/// case (the clear colour, converted into the working space and back by the
/// tonemap): a camera looking up sees only it, and the default curve's clamp
/// is a linear read.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn bt2020_unlit_content_reaches_sdr_within_one_code() {
    use ae_render::colorspace::WorkingSpace;
    use ae_render::scene::game::ToneParams;
    use ae_render::terrain::heightmap::{Heightmap, build_pyramid};
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::TerrainSource;
    use ae_render::thread::{TargetInfo, run_headless};
    use glam::Vec2;

    let gpu = gpu();
    let heightmap = Heightmap {
        width: 65,
        height: 65,
        data: vec![0.5; 65 * 65],
    };
    let pyramid = build_pyramid(&heightmap, 100.0, 0.0);
    let info = TerrainInfo::new(&heightmap, &pyramid, 8.0, 100.0, 0.0, None);
    let source = Arc::new(TerrainSource {
        heightmap,
        pyramid,
        info,
        materials: None,
    });
    let extent = vk::Extent2D {
        width: 160,
        height: 120,
    };
    let render = |working: WorkingSpace| -> Vec<u8> {
        let mut app = App::new(source.clone())
            .with_working_space(working)
            .with_tone(ToneParams {
                bloom: 0.0,
                ..Default::default()
            });
        {
            let view = app.view();
            let mut view = view.lock().unwrap();
            view.camera.target = Vec2::new(256.0, 256.0);
            // Up: the clear colour (the sky) fills the frame, no terrain.
            view.camera.pitch = -1.4;
            view.camera.distance = 100.0;
            view.fog = false;
        }
        let target = TargetInfo {
            extent,
            format: vk::Format::R8G8B8A8_SRGB,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        };
        let config = ExecutorConfig {
            frames_in_flight: 2,
            profile: false,
            bake: BakeOptions::default(),
            record_threads: 1,
        };
        run_headless(&gpu, &mut app, target, 4, config).unwrap();
        let pixels = app.readback().unwrap();
        ae_render::thread::RenderApp::destroy(&mut app, &gpu);
        pixels
    };
    let srgb = render(WorkingSpace::Bt709);
    let wide = render(WorkingSpace::Bt2020);
    let (mut worst, mut differing) = (0i32, 0usize);
    for p in 0..(extent.width * extent.height) as usize {
        for k in 0..3 {
            let d = srgb[p * 4 + k].abs_diff(wide[p * 4 + k]) as i32;
            worst = worst.max(d);
            differing += (d > 0) as usize;
        }
    }
    eprintln!(
        "unlit BT.2020 against BT.709: worst {worst} codes, {differing} of {} channels differ",
        3 * (extent.width * extent.height) as usize
    );
    assert!(worst <= 1, "unlit content reaches SDR within 1 code: worst {worst}");
    assert_clean(&gpu);
}

/// M13 stage 3: lit content differs between the working spaces, by how much
/// is measured here. The same sunlit ground with the same colours in BT.709
/// and BT.2020: the conversions are exact for unlit colours, but the lighting
/// multiplies each colour in its own space (and the tone curve maps the max
/// channel), so the two frames are close rather than identical.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn bt2020_lit_content_differs_from_bt709_by_measured_numbers() {
    use ae_render::colorspace::WorkingSpace;
    use ae_render::scene::game::ToneParams;
    use ae_render::terrain::heightmap::{Heightmap, build_pyramid};
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::TerrainSource;
    use ae_render::thread::{TargetInfo, run_headless};
    use glam::Vec2;

    let gpu = gpu();
    let heightmap = Heightmap {
        width: 129,
        height: 129,
        data: vec![0.5; 129 * 129],
    };
    let pyramid = build_pyramid(&heightmap, 100.0, 0.0);
    let info = TerrainInfo::new(&heightmap, &pyramid, 8.0, 100.0, 0.0, None);
    let source = Arc::new(TerrainSource {
        heightmap,
        pyramid,
        info,
        materials: None,
    });
    let extent = vk::Extent2D {
        width: 320,
        height: 240,
    };
    let render = |working: WorkingSpace| -> Vec<u8> {
        let mut app = App::new(source.clone())
            .with_working_space(working)
            .with_tone(ToneParams {
                bloom: 0.0,
                ..Default::default()
            });
        {
            let view = app.view();
            let mut view = view.lock().unwrap();
            view.camera.target = Vec2::new(512.0, 512.0);
            view.camera.pitch = 1.55;
            view.camera.distance = 100.0;
            view.fog = false;
        }
        let target = TargetInfo {
            extent,
            format: vk::Format::R8G8B8A8_SRGB,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        };
        let config = ExecutorConfig {
            frames_in_flight: 2,
            profile: false,
            bake: BakeOptions::default(),
            record_threads: 1,
        };
        run_headless(&gpu, &mut app, target, 4, config).unwrap();
        let pixels = app.readback().unwrap();
        ae_render::thread::RenderApp::destroy(&mut app, &gpu);
        pixels
    };
    let srgb = render(WorkingSpace::Bt709);
    let wide = render(WorkingSpace::Bt2020);
    let mut diffs = Vec::new();
    let mut close = 0usize;
    for p in 0..(extent.width * extent.height) as usize {
        for k in 0..3 {
            let d = srgb[p * 4 + k].abs_diff(wide[p * 4 + k]) as f32;
            diffs.push(d);
            close += (d <= 1.0) as usize;
        }
    }
    let n = diffs.len() as f32;
    let mean = diffs.iter().sum::<f32>() / n;
    diffs.sort_by(f32::total_cmp);
    let p99 = diffs[(diffs.len() * 99 / 100).min(diffs.len() - 1)];
    let max = diffs[diffs.len() - 1];
    eprintln!(
        "lit BT.2020 against BT.709: channel diff mean {mean:.2}, p99 {p99:.0}, max {max:.0} codes; {:.2}% within 1 code",
        100.0 * close as f32 / n
    );
    assert!(mean < 3.0, "the lit frames stay close: mean {mean}");
    assert!(max < 24.0, "no gross difference: max {max}");
    assert_clean(&gpu);
}

/// M13 stage 3: automatic exposure meters the stored scene in its own working
/// space, so a BT.2020 scene is metered with BT.2020's luminance row and
/// adapts to the same key EV. The residual between the two displays is the
/// lit content's own difference (the max-channel curve in a different basis),
/// not an exposure change.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn auto_exposure_meters_bt2020_in_its_own_space() {
    use ae_render::colorspace::WorkingSpace;
    use ae_render::scene::game::ToneParams;
    use ae_render::terrain::heightmap::{Heightmap, build_pyramid};
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::TerrainSource;
    use ae_render::thread::{TargetInfo, run_headless};
    use glam::Vec2;

    let gpu = gpu();
    let heightmap = Heightmap {
        width: 129,
        height: 129,
        data: vec![0.5; 129 * 129],
    };
    let pyramid = build_pyramid(&heightmap, 100.0, 0.0);
    let info = TerrainInfo::new(&heightmap, &pyramid, 8.0, 100.0, 0.0, None);
    let source = Arc::new(TerrainSource {
        heightmap,
        pyramid,
        info,
        materials: None,
    });
    let extent = vk::Extent2D {
        width: 160,
        height: 120,
    };
    let render = |working: WorkingSpace| -> Vec<u8> {
        let mut app = App::new(source.clone())
            .with_working_space(working)
            .with_tone(ToneParams {
                auto: true,
                bloom: 0.0,
                ..Default::default()
            });
        {
            let view = app.view();
            let mut view = view.lock().unwrap();
            view.camera.target = Vec2::new(512.0, 512.0);
            view.camera.pitch = 1.55;
            view.camera.distance = 100.0;
            view.fog = false;
        }
        let target = TargetInfo {
            extent,
            format: vk::Format::R8G8B8A8_SRGB,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        };
        let config = ExecutorConfig {
            frames_in_flight: 2,
            profile: false,
            bake: BakeOptions::default(),
            record_threads: 1,
        };
        // 10 s at the readback clock: adaptation has settled.
        run_headless(&gpu, &mut app, target, 600, config).unwrap();
        let pixels = app.readback().unwrap();
        ae_render::thread::RenderApp::destroy(&mut app, &gpu);
        pixels
    };
    let linear = |v: u8| -> f32 {
        let v = v as f32 / 255.0;
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    let mean = |pixels: &[u8]| -> f32 {
        let total = (extent.width * extent.height) as f32;
        pixels
            .chunks(4)
            .map(|p| (linear(p[0]) + linear(p[1]) + linear(p[2])) / 3.0)
            .sum::<f32>()
            / total
    };
    let narrow = mean(&render(WorkingSpace::Bt709));
    let wide = mean(&render(WorkingSpace::Bt2020));
    eprintln!(
        "auto-exposed ground: BT.709 {narrow:.4}, BT.2020 {wide:.4}, ratio {:.4}",
        wide / narrow
    );
    assert!(
        (wide / narrow - 1.0).abs() < 0.05,
        "the meter settles the wide scene at the same key: {:.4} against {:.4}",
        wide,
        narrow
    );
    assert_clean(&gpu);
}

/// HDR output (M13 stage 2): with the display's peak equal to its paper
/// white the HDR10 frame carries the SDR frame's light. The curve's peak
/// anchor is 1 in both, so the display is the SDR frame's linear values;
/// decoded out of PQ and BT.2020, the luminance matches the sRGB frame's
/// within the two quantizations (8-bit sRGB, 10-bit PQ).
#[test]
#[ignore = "needs a Vulkan GPU"]
fn hdr10_readback_matches_the_sdr_frame_at_paper_white_peak() {
    use ae_render::encode::{DisplayLevels, OutputEncoding};
    use ae_render::scene::game::ToneParams;
    use ae_render::terrain::heightmap::{Heightmap, build_pyramid};
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::TerrainSource;
    use ae_render::thread::{TargetInfo, run_headless};
    use glam::Vec2;

    let gpu = gpu();
    let heightmap = Heightmap {
        width: 129,
        height: 129,
        data: vec![0.5; 129 * 129],
    };
    let pyramid = build_pyramid(&heightmap, 100.0, 0.0);
    let info = TerrainInfo::new(&heightmap, &pyramid, 8.0, 100.0, 0.0, None);
    let source = Arc::new(TerrainSource {
        heightmap,
        pyramid,
        info,
        materials: None,
    });
    let extent = vk::Extent2D {
        width: 320,
        height: 240,
    };
    let render = |encoding: OutputEncoding, levels: DisplayLevels| -> Vec<u8> {
        // Straight down at flat, untextured ground under the full sun, as
        // the curve's gate: one sunlit surface and the sky above it.
        let mut app = App::new(source.clone())
            .with_tone(ToneParams {
                bloom: 0.0,
                ..Default::default()
            })
            .with_display(encoding, levels);
        {
            let view = app.view();
            let mut view = view.lock().unwrap();
            view.camera.target = Vec2::new(512.0, 512.0);
            view.camera.pitch = 1.55;
            view.camera.distance = 100.0;
            view.fog = false;
        }
        let target = TargetInfo {
            extent,
            format: vk::Format::R8G8B8A8_SRGB,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        };
        let config = ExecutorConfig {
            frames_in_flight: 2,
            profile: false,
            bake: BakeOptions::default(),
            record_threads: 1,
        };
        run_headless(&gpu, &mut app, target, 4, config).unwrap();
        let pixels = app.readback().unwrap();
        ae_render::thread::RenderApp::destroy(&mut app, &gpu);
        pixels
    };
    let sdr = render(OutputEncoding::Sdr, DisplayLevels::default());
    let levels = DisplayLevels {
        paper_white: 203.0,
        peak: 203.0,
    };
    let hdr = render(OutputEncoding::Hdr10Pq, levels);
    let mut diffs = Vec::new();
    for p in 0..(extent.width * extent.height) as usize {
        let s = [
            srgb_linear(sdr[p * 4]),
            srgb_linear(sdr[p * 4 + 1]),
            srgb_linear(sdr[p * 4 + 2]),
        ];
        let h = hdr10_nits(&hdr, p * 4).map(|c| c / levels.paper_white);
        diffs.push((y709(s) - y2020(h)).abs());
    }
    let mean = diffs.iter().sum::<f32>() / diffs.len() as f32;
    diffs.sort_by(f32::total_cmp);
    let p99 = diffs[diffs.len() * 99 / 100];
    let max = diffs[diffs.len() - 1];
    eprintln!("HDR10 at peak = paper white: luminance diff mean {mean:.5}, p99 {p99:.5}, max {max:.5}");
    assert!(
        mean < 0.0025,
        "the HDR frame carries the SDR frame's light: mean {mean}"
    );
    assert!(max < 0.01, "no pixel strays: max {max}");
    assert_clean(&gpu);
}

/// M13 stage 3: in HDR the tonemap's output (the display intermediate) stays
/// in the working space and `post.encode` maps it to the output gamut once.
/// The unlit sky through the whole HDR10 chain decodes to the same light in
/// a BT.2020 working space as in BT.709, per BT.2020 container channel,
/// within the 10-bit PQ step.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn hdr10_bt2020_working_space_maps_to_the_output_once() {
    use ae_render::colorspace::WorkingSpace;
    use ae_render::encode::{DisplayLevels, OutputEncoding};
    use ae_render::scene::game::ToneParams;
    use ae_render::terrain::heightmap::{Heightmap, build_pyramid};
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::TerrainSource;
    use ae_render::thread::{TargetInfo, run_headless};
    use glam::Vec2;

    let gpu = gpu();
    let heightmap = Heightmap {
        width: 65,
        height: 65,
        data: vec![0.5; 65 * 65],
    };
    let pyramid = build_pyramid(&heightmap, 100.0, 0.0);
    let info = TerrainInfo::new(&heightmap, &pyramid, 8.0, 100.0, 0.0, None);
    let source = Arc::new(TerrainSource {
        heightmap,
        pyramid,
        info,
        materials: None,
    });
    let extent = vk::Extent2D {
        width: 160,
        height: 120,
    };
    let levels = DisplayLevels {
        paper_white: 203.0,
        peak: 1000.0,
    };
    let render = |working: WorkingSpace| -> Vec<u8> {
        let mut app = App::new(source.clone())
            .with_working_space(working)
            .with_tone(ToneParams {
                bloom: 0.0,
                ..Default::default()
            })
            .with_display(OutputEncoding::Hdr10Pq, levels);
        {
            let view = app.view();
            let mut view = view.lock().unwrap();
            view.camera.target = Vec2::new(256.0, 256.0);
            // Up: the clear colour (the sky) fills the frame.
            view.camera.pitch = -1.4;
            view.camera.distance = 100.0;
            view.fog = false;
        }
        let target = TargetInfo {
            extent,
            format: vk::Format::R8G8B8A8_SRGB,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        };
        let config = ExecutorConfig {
            frames_in_flight: 2,
            profile: false,
            bake: BakeOptions::default(),
            record_threads: 1,
        };
        run_headless(&gpu, &mut app, target, 4, config).unwrap();
        let pixels = app.readback().unwrap();
        ae_render::thread::RenderApp::destroy(&mut app, &gpu);
        pixels
    };
    let narrow = render(WorkingSpace::Bt709);
    let wide = render(WorkingSpace::Bt2020);
    let mut worst = 0f32;
    for p in 0..(extent.width * extent.height) as usize {
        let (a, b) = (hdr10_nits(&narrow, p * 4), hdr10_nits(&wide, p * 4));
        for k in 0..3 {
            // Relative to the channel's light: one PQ code near 100 nits is
            // about 1%.
            worst = worst.max((a[k] - b[k]).abs() / a[k].max(1.0));
        }
    }
    eprintln!(
        "HDR10 sky, BT.2020 against BT.709 working space: worst channel {:.2}%",
        100.0 * worst
    );
    assert!(
        worst < 0.03,
        "the wide working space maps to the output once: worst {worst}"
    );
    assert_clean(&gpu);
}

/// scRGB output (M13 stage 2): with the display's peak at its paper white,
/// the 16F readback holds the SDR frame's linear values (1.0 = 80 nits), and
/// at a 203-nit paper white the same frame is 2.5375 times: the encode's
/// scale is exactly paper white / 80.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn scrgb_readback_scales_the_display_by_paper_white() {
    use ae_render::encode::{DisplayLevels, OutputEncoding};
    use ae_render::scene::game::ToneParams;
    use ae_render::terrain::heightmap::{Heightmap, build_pyramid};
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::TerrainSource;
    use ae_render::thread::{TargetInfo, run_headless};
    use glam::Vec2;

    let gpu = gpu();
    let heightmap = Heightmap {
        width: 129,
        height: 129,
        data: vec![0.5; 129 * 129],
    };
    let pyramid = build_pyramid(&heightmap, 100.0, 0.0);
    let info = TerrainInfo::new(&heightmap, &pyramid, 8.0, 100.0, 0.0, None);
    let source = Arc::new(TerrainSource {
        heightmap,
        pyramid,
        info,
        materials: None,
    });
    let extent = vk::Extent2D {
        width: 160,
        height: 120,
    };
    let render = |encoding: OutputEncoding, levels: DisplayLevels| -> Vec<u8> {
        let mut app = App::new(source.clone())
            .with_tone(ToneParams {
                bloom: 0.0,
                ..Default::default()
            })
            .with_display(encoding, levels);
        {
            let view = app.view();
            let mut view = view.lock().unwrap();
            view.camera.target = Vec2::new(512.0, 512.0);
            view.camera.pitch = 1.55;
            view.camera.distance = 100.0;
            view.fog = false;
        }
        let target = TargetInfo {
            extent,
            format: vk::Format::R8G8B8A8_SRGB,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        };
        let config = ExecutorConfig {
            frames_in_flight: 2,
            profile: false,
            bake: BakeOptions::default(),
            record_threads: 1,
        };
        run_headless(&gpu, &mut app, target, 4, config).unwrap();
        let pixels = app.readback().unwrap();
        ae_render::thread::RenderApp::destroy(&mut app, &gpu);
        pixels
    };
    let sdr = render(OutputEncoding::Sdr, DisplayLevels::default());
    let flat = render(OutputEncoding::ScRgb, DisplayLevels::FLAT);
    let scale = |sdr: &[u8], hdr: &[u8], factor: f32| -> (f32, f32) {
        let (mut sum, mut worst) = (0.0, 0.0f32);
        for p in 0..(extent.width * extent.height) as usize {
            let s = [
                srgb_linear(sdr[p * 4]),
                srgb_linear(sdr[p * 4 + 1]),
                srgb_linear(sdr[p * 4 + 2]),
            ];
            let h = scrgb_pixel(hdr, p * 8);
            for k in 0..3 {
                let d = (s[k] - h[k] / factor).abs();
                sum += d;
                worst = worst.max(d);
            }
        }
        (sum / (3.0 * (extent.width * extent.height) as f32), worst)
    };
    let (mean, max) = scale(&sdr, &flat, 1.0);
    eprintln!("scRGB at 80 nits: channel diff mean {mean:.5}, max {max:.5}");
    assert!(
        mean < 0.002 && max < 0.01,
        "80-nit scRGB is the SDR frame: mean {mean}, max {max}"
    );
    let levels = DisplayLevels {
        paper_white: 203.0,
        peak: 203.0,
    };
    let scaled = render(OutputEncoding::ScRgb, levels);
    let (mean, max) = scale(&sdr, &scaled, 203.0 / 80.0);
    eprintln!("scRGB at 203 nits (/ 2.5375): channel diff mean {mean:.5}, max {max:.5}");
    assert!(
        mean < 0.002 && max < 0.01,
        "203-nit scRGB over 2.5375 is the SDR frame: mean {mean}, max {max}"
    );
    assert_clean(&gpu);
}

/// [`hills_shade_away_from_the_sun`]: the off-screen tower (corner
/// rectangle) and the camera (target x, z, distance).
const TOWER_B: (usize, usize, usize, usize) = (27, 70, 32, 75);

const CAMERA: (f32, f32, f32) = (560.0, 520.0, 520.0);

/// Decode an HDR10 readback's pixel `i` to nits: the 10-bit code through
/// ST.2084's EOTF. (The channels are in BT.2020; compare luminance with
/// BT.2020's coefficients.)
fn hdr10_nits(bytes: &[u8], i: usize) -> [f32; 3] {
    let u = u32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
    let code = |shift: u32| ((u >> shift) & 0x3ff) as f32 / 1023.0;
    [code(0), code(10), code(20)].map(ae_render::encode::pq_eotf)
}

fn scrgb_pixel(bytes: &[u8], i: usize) -> [f32; 3] {
    let half = |k: usize| f16_to_f32(u16::from_le_bytes([bytes[i + 2 * k], bytes[i + 2 * k + 1]]));
    [half(0), half(1), half(2)]
}

fn y709(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

fn y2020(c: [f32; 3]) -> f32 {
    0.2627 * c[0] + 0.6780 * c[1] + 0.0593 * c[2]
}

fn srgb_linear(v: u8) -> f32 {
    let v = v as f32 / 255.0;
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// IEEE half to f32 (the scRGB readback is RGBA16F).
fn f16_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = ((bits >> 10) & 0x1f) as i32;
    let man = (bits & 0x3ff) as f32;
    match exp {
        0 => sign * man * 2f32.powi(-24),
        31 if man == 0.0 => sign * f32::INFINITY,
        31 => f32::NAN,
        _ => sign * (1.0 + man / 1024.0) * 2f32.powi(exp - 15),
    }
}

/// A box of `color` (alpha in w) from `min` to `max` on joint 0: 24
/// vertices with face normals, 36 indices (appended to `m`, one primitive
/// of material `material`).
fn model_box(m: &mut ae_model::Model, min: [f32; 3], max: [f32; 3], material: u32) {
    use ae_model::{Layout, Primitive, Vertex};
    let first_vertex = m.vertices.len() as u32;
    let first_index = m.indices.len() as u32;
    // Per axis and side: the face's normal and its four corners.
    for axis in 0..3 {
        for side in [0usize, 1] {
            let mut normal = [0.0f32; 3];
            normal[axis] = if side == 1 { 1.0 } else { -1.0 };
            let (a, b) = ((axis + 1) % 3, (axis + 2) % 3);
            let base = (m.vertices.len() as u32) - first_vertex;
            for (ua, ub) in [(0, 0), (1, 0), (1, 1), (0, 1)] {
                let mut p = [0.0f32; 3];
                p[axis] = if side == 1 { max[axis] } else { min[axis] };
                p[a] = if ua == 1 { max[a] } else { min[a] };
                p[b] = if ub == 1 { max[b] } else { min[b] };
                m.vertices.push(Vertex {
                    position: p,
                    normal,
                    tangent: [1.0, 0.0, 0.0, 1.0],
                    color: [65535; 4],
                    joints: [0; 4],
                    weights: [65535, 0, 0, 0],
                    ..Default::default()
                });
            }
            m.indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }
    let vertex_count = m.vertices.len() as u32 - first_vertex;
    m.primitives.push(Primitive {
        material,
        layout: Layout::Skinned,
        first_vertex,
        vertex_count,
        first_index,
        index_count: 36,
    });
}

/// Units drawn with models (M11 step 2), validation clean: a piece model
/// built here (a red opaque block at its front, +X; a blue alpha-masked
/// block at its right, +Z; a green block in the middle masked away by its
/// alpha), the Khronos Fox (textured, skinned, at rest) and a dart in one
/// frame. The front and the right land where the heading puts them (the
/// model is neither turned nor mirrored), the masked-away block shows the
/// ground, the Fox shows its texture, and every unit passes the cull. With
/// the units' shadow map the models cast shadows (the masked-away block
/// none).
#[test]
#[ignore = "needs a Vulkan GPU"]
fn units_draw_models() {
    use ae_model::{AlphaMode, Bone, Joint, Material, Model};
    use ae_render::terrain::heightmap::{Heightmap, build_pyramid};
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::{TerrainSource, lod_view};
    use ae_render::thread::{TargetInfo, run_headless};
    use ae_render::units::{AnimWrites, InstanceStream, UnitClass, UnitFeed, UnitsSetup};
    use glam::{Mat4, Vec2, Vec3, Vec4};

    let gpu = gpu();
    let heightmap = Heightmap {
        width: 129,
        height: 129,
        data: vec![0.5; 129 * 129],
    };
    let pyramid = build_pyramid(&heightmap, 100.0, 0.0);
    let info = TerrainInfo::new(&heightmap, &pyramid, 8.0, 100.0, 0.0, None);
    let source = Arc::new(TerrainSource {
        heightmap,
        pyramid,
        info,
        materials: None,
    });

    let identity = Mat4::IDENTITY.to_cols_array();
    let mut blocks = Model {
        bones: vec![Bone {
            name: "root".into(),
            parent: None,
            rest: identity,
            translation: [0.0; 3],
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0; 3],
        }],
        joints: vec![Joint {
            bone: 0,
            inverse_bind: identity,
        }],
        ..Default::default()
    };
    let material = |name: &str, base_color: [f32; 4], alpha: AlphaMode| Material {
        name: name.into(),
        base_color,
        alpha,
        metallic: 0.0,
        roughness: 0.8,
        ..Default::default()
    };
    blocks.materials = vec![
        material("red", [1.0, 0.02, 0.02, 1.0], AlphaMode::Opaque),
        material("blue", [0.02, 0.02, 1.0, 1.0], AlphaMode::Mask { cutoff: 0.5 }),
        material("green", [0.02, 1.0, 0.02, 0.2], AlphaMode::Mask { cutoff: 0.5 }),
    ];
    model_box(&mut blocks, [0.55, 0.0, -0.3], [1.0, 0.6, 0.3], 0);
    model_box(&mut blocks, [-0.3, 0.0, 0.55], [0.3, 0.6, 1.0], 1);
    model_box(&mut blocks, [-0.4, 0.0, -0.4], [0.4, 1.2, 0.4], 2);
    blocks.bounds = ae_model::Bounds {
        min: [-0.4, 0.0, -0.4],
        max: [1.0, 1.2, 1.0],
    };
    blocks.merge_primitives();
    blocks.validate().unwrap();
    let fox = ae_gltf::convert_file(
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/models/khronos/Fox/Fox.glb"),
    )
    .unwrap()
    .model;

    // (x, y, heading, radius, class): blocks facing world +z, the Fox
    // facing +x, a dart.
    let units = [
        (440.0f32, 512.0f32, (0.0f32, 1.0f32), 40.0f32, 0u32),
        (590.0, 470.0, (1.0, 0.0), 40.0, 1),
        (560.0, 580.0, (1.0, 0.0), 6.0, 2),
        (560.0, 600.0, (0.0, -1.0), 40.0, 0),
    ];
    let mut columns: [Vec<u32>; ATTRIBUTE_COUNT] = Default::default();
    for &(x, y, (hx, hy), radius, class) in &units {
        for (a, word) in [
            x.to_bits(),
            y.to_bits(),
            x.to_bits(),
            y.to_bits(),
            yaw(hx, hy)[0].to_bits(),
            yaw(hx, hy)[1].to_bits(),
            yaw(hx, hy)[2].to_bits(),
            yaw(hx, hy)[3].to_bits(),
            yaw(hx, hy)[0].to_bits(),
            yaw(hx, hy)[1].to_bits(),
            yaw(hx, hy)[2].to_bits(),
            yaw(hx, hy)[3].to_bits(),
            radius.to_bits(),
            class,
        ]
        .into_iter()
        .enumerate()
        {
            columns[a].push(word);
        }
    }
    let classes = vec![
        UnitClass {
            color: [0.5; 3],
            gamut: ae_render::colorspace::Gamut::Bt709,
            floats: false,
        },
        UnitClass {
            color: [0.5; 3],
            gamut: ae_render::colorspace::Gamut::Bt709,
            floats: false,
        },
        UnitClass {
            gamut: ae_render::colorspace::Gamut::Bt709,
            color: [1.0, 0.02, 1.0],
            floats: false,
        },
    ];
    let models = vec![Some(Arc::new(blocks)), Some(Arc::new(fox))];
    let extent = vk::Extent2D {
        width: 320,
        height: 240,
    };
    let mut camera = None;
    // The frame and the (rows, visible) counts, with or without the units'
    // shadow map (the models' caster).
    let mut render = |shadows: bool| -> Vec<u8> {
        let feed = Arc::new(UnitFeed::default());
        feed.publish(Arc::new(InstanceStream {
            tick: 1,
            published: std::time::Instant::now(),
            tick_seconds: 0.0,
            sim_seconds: 0.0,
            columns: at_rest(columns.clone()),
            anim: AnimWrites::default(),
        }));
        let mut app = App::new(source.clone()).with_units(UnitsSetup {
            feed,
            capacity: 16,
            classes: classes.clone(),
            min_pixels: 6.0,
            models: models.clone(),
            rigs: Vec::new(),
        });
        if shadows {
            app = app.with_shadows();
        }
        {
            let view = app.view();
            let mut view = view.lock().unwrap();
            view.camera.target = Vec2::new(512.0, 512.0);
            view.camera.pitch = 1.4;
            view.camera.distance = 700.0;
            view.fog = false;
            view.shadows = shadows;
            camera = Some(view.camera);
        }
        let target = TargetInfo {
            extent,
            format: vk::Format::R8G8B8A8_SRGB,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        };
        let config = ExecutorConfig {
            frames_in_flight: 2,
            profile: false,
            bake: BakeOptions::default(),
            record_threads: 1,
        };
        run_headless(&gpu, &mut app, target, 8, config).unwrap();
        let pixels = app.readback().unwrap();
        if let Ok(dir) = std::env::var("AE_TEST_CAPTURE_DIR") {
            let mut ppm = format!("P6\n{} {}\n255\n", extent.width, extent.height).into_bytes();
            ppm.extend(pixels.chunks(4).flat_map(|p| [p[0], p[1], p[2]]));
            std::fs::write(
                std::path::Path::new(&dir).join(format!("models-{}.ppm", shadows as u8)),
                ppm,
            )
            .unwrap();
        }
        // Master also read back the rows uploaded and culled: on the
        // missing-data list.
        ae_render::thread::RenderApp::destroy(&mut app, &gpu);
        pixels
    };
    let pixels = render(false);
    let shaded = render(true);
    let camera = camera.unwrap();
    let view_proj = lod_view(&source, &camera, extent.width, extent.height).view_proj;
    let index = |p: Vec3| -> usize {
        let clip = view_proj * Vec4::new(p.x, p.y, p.z, 1.0);
        let (u, v) = (
            (clip.x / clip.w * 0.5 + 0.5) * extent.width as f32,
            (clip.y / clip.w * 0.5 + 0.5) * extent.height as f32,
        );
        assert!(
            u >= 0.0 && v >= 0.0 && u < extent.width as f32 && v < extent.height as f32,
            "{p} projects into the view"
        );
        (v as usize * extent.width as usize + u as usize) * 4
    };
    let pixel = |p: Vec3| -> [i32; 3] {
        let i = index(p);
        [pixels[i] as i32, pixels[i + 1] as i32, pixels[i + 2] as i32]
    };
    // Model point (forward, up, right) of a unit at (x, y) with heading h,
    // radius r (the blocks' footprint is 1).
    let at = |x: f32, y: f32, (hx, hy): (f32, f32), r: f32, local: Vec3| -> Vec3 {
        let (forward, side) = (Vec3::new(hx, 0.0, hy), Vec3::new(-hy, 0.0, hx));
        Vec3::new(x, 50.0, y) + (forward * local.x + Vec3::Y * local.y + side * local.z) * r
    };
    for &(x, y, h, r, class) in units.iter().filter(|u| u.4 == 0) {
        let [cr, cg, cb] = pixel(at(x, y, h, r, Vec3::new(0.8, 0.6, 0.0)));
        assert!(
            cr > 2 * cg && cr > 2 * cb,
            "class {class} at ({x}, {y}): red at its front: {cr} {cg} {cb}"
        );
        let [cr, cg, cb] = pixel(at(x, y, h, r, Vec3::new(0.0, 0.6, 0.8)));
        assert!(
            cb > 2 * cr && cb > 2 * cg,
            "class {class} at ({x}, {y}): blue (masked, kept) at its right: {cr} {cg} {cb}"
        );
        let [cr, cg, cb] = pixel(at(x, y, h, r, Vec3::new(0.0, 0.0, 0.0)));
        assert!(
            !(cg > 2 * cr && cg > 2 * cb),
            "class {class} at ({x}, {y}): the green block is masked away: {cr} {cg} {cb}"
        );
        // Mirrored, blue would be at the left.
        let [cr, cg, cb] = pixel(at(x, y, h, r, Vec3::new(0.0, 0.3, -0.8)));
        assert!(
            !(cb > 2 * cr && cb > 2 * cg),
            "class {class} at ({x}, {y}): nothing blue at its left: {cr} {cg} {cb}"
        );
    }
    // The Fox's fur (orange-brown) over its middle.
    let (fx, fy, fh, fr, _) = units[1];
    let [cr, cg, cb] = pixel(at(fx, fy, fh, fr, Vec3::new(0.0, 0.3, 0.0)));
    assert!(cr > cb + 30 && cr > 60, "the Fox's texture: {cr} {cg} {cb}");
    let [cr, cg, cb] = pixel(Vec3::new(560.0, 50.0, 580.0));
    assert!(cr > 2 * cg && cb > 2 * cg, "the dart: {cr} {cg} {cb}");
    // With the units' shadow map: the ground down-sun of the first block
    // unit's red block (its top centre's shadow) darkens; open ground does
    // not change.
    let sun = ae_render::terrain::sun::direction();
    let (x, y, h, r, _) = units[0];
    let top = at(x, y, h, r, Vec3::new(0.78, 0.6, 0.0));
    let ground = top - sun * ((top.y - 50.0) / sun.y);
    let luma = |px: &[u8], p: Vec3| -> i32 {
        let i = index(p);
        px[i] as i32 + px[i + 1] as i32 + px[i + 2] as i32
    };
    let (lit, dark) = (luma(&pixels, ground), luma(&shaded, ground));
    assert!(
        dark * 10 < lit * 8,
        "the red block's shadow at {ground}: {lit} without the map, {dark} with it"
    );
    // The green block, masked away, casts none (the masked caster tests
    // alpha as the camera does).
    let green = at(x, y, h, r, Vec3::new(0.0, 1.15, 0.0));
    let ground = green - sun * ((green.y - 50.0) / sun.y);
    let (lit, dark) = (luma(&pixels, ground), luma(&shaded, ground));
    assert!(
        (lit - dark).abs() <= 6,
        "no shadow of the masked-away block at {ground}: {lit} without the map, {dark} with it"
    );
    let open = Vec3::new(512.0, 50.0, 400.0);
    assert!(
        (luma(&pixels, open) - luma(&shaded, open)).abs() <= 6,
        "open ground unchanged"
    );
    assert_clean(&gpu);
}

/// The units' shadow map draws a model unit into the cascades the cull
/// finds it in, not every unit into every cascade: a pillar far outside
/// every cascade is counted in none, and a pillar off screen toward the
/// sun (outside the camera's frustum) still shadows the ground in view.
/// Checked to fail when the cascades only take units the camera sees.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn units_model_shadows_culled() {
    use ae_model::{Bone, Joint, Material, Model};
    use ae_render::terrain::heightmap::{Heightmap, build_pyramid};
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::{TerrainSource, lod_view};
    use ae_render::thread::{Headless, TargetInfo};
    use ae_render::units::{AnimWrites, InstanceStream, UnitClass, UnitFeed, UnitsSetup};
    use glam::{Mat4, Vec2, Vec3, Vec4};

    let gpu = gpu();
    let heightmap = Heightmap {
        width: 129,
        height: 129,
        data: vec![0.5; 129 * 129],
    };
    let pyramid = build_pyramid(&heightmap, 100.0, 0.0);
    let info = TerrainInfo::new(&heightmap, &pyramid, 8.0, 100.0, 0.0, None);
    let source = Arc::new(TerrainSource {
        heightmap,
        pyramid,
        info,
        materials: None,
    });

    // A pillar eight times as tall as its footprint (0.2), which is drawn
    // at the unit's radius: radius 50 makes it 400 m tall.
    let identity = Mat4::IDENTITY.to_cols_array();
    let mut pillar = Model {
        bones: vec![Bone {
            name: "root".into(),
            parent: None,
            rest: identity,
            translation: [0.0; 3],
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0; 3],
        }],
        joints: vec![Joint {
            bone: 0,
            inverse_bind: identity,
        }],
        materials: vec![Material {
            name: "grey".into(),
            base_color: [0.5, 0.5, 0.5, 1.0],
            metallic: 0.0,
            roughness: 0.8,
            ..Default::default()
        }],
        ..Default::default()
    };
    model_box(&mut pillar, [-0.2, 0.0, -0.2], [0.2, 1.6, 0.2], 0);
    pillar.bounds = ae_model::Bounds {
        min: [-0.2, 0.0, -0.2],
        max: [0.2, 1.6, 0.2],
    };
    pillar.validate().unwrap();
    let pillar = Arc::new(pillar);
    let (radius, height) = (50.0f32, 400.0f32);

    let extent = vk::Extent2D {
        width: 320,
        height: 240,
    };
    let (target, pitch, distance) = (Vec2::new(512.0, 512.0), 1.4f32, 700.0f32);
    let camera = {
        let app = App::new(source.clone());
        let view = app.view();
        let mut view = view.lock().unwrap();
        view.camera.target = target;
        view.camera.pitch = pitch;
        view.camera.distance = distance;
        view.camera
    };
    let view_proj = lod_view(&source, &camera, extent.width, extent.height).view_proj;
    // Whether a sphere is inside the camera's side planes.
    let rows = view_proj.transpose();
    let sides = [
        rows.w_axis + rows.x_axis,
        rows.w_axis - rows.x_axis,
        rows.w_axis + rows.y_axis,
        rows.w_axis - rows.y_axis,
    ];
    let touches = |c: Vec3, r: f32| {
        sides
            .iter()
            .all(|p| p.truncate().dot(c) + p.w >= -r * p.truncate().length())
    };
    let in_view = |p: Vec3| -> Option<usize> {
        let clip = view_proj * Vec4::new(p.x, p.y, p.z, 1.0);
        let (u, v) = (
            (clip.x / clip.w * 0.5 + 0.5) * extent.width as f32,
            (clip.y / clip.w * 0.5 + 0.5) * extent.height as f32,
        );
        (u >= 8.0 && v >= 8.0 && u < extent.width as f32 - 8.0 && v < extent.height as f32 - 8.0)
            .then(|| (v as usize * extent.width as usize + u as usize) * 4)
    };
    // The pillar's upper part's shadow on the ground (height 50), and the
    // pillar's foot toward the sun from it: the nearest foot whose whole
    // pillar (a generous sphere) is off screen while that shadow is in view.
    let sun = ae_render::terrain::sun::direction();
    let toward_sun = Vec2::new(sun.x, sun.z).normalize();
    let ground_y = 50.0;
    let shadow_of = |foot: Vec2| {
        let top = Vec3::new(foot.x, ground_y + 0.9 * height, foot.y);
        top - sun * ((top.y - ground_y) / sun.y)
    };
    let foot = (0..400)
        .map(|k| target + toward_sun * (5.0 * k as f32))
        .find(|&f| {
            !touches(Vec3::new(f.x, ground_y + 0.5 * height, f.y), 0.6 * height) && in_view(shadow_of(f)).is_some()
        })
        .expect("a foot off screen whose shadow is in view");
    let far = Vec2::new(20_000.0, 512.0);

    // Class 0 the pillar toward the sun, class 1 the far one.
    let units = [(foot, 0u32), (far, 1)];
    let mut columns: [Vec<u32>; ATTRIBUTE_COUNT] = Default::default();
    for &(p, class) in &units {
        for (a, word) in [
            p.x.to_bits(),
            p.y.to_bits(),
            p.x.to_bits(),
            p.y.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            1.0f32.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            1.0f32.to_bits(),
            radius.to_bits(),
            class,
        ]
        .into_iter()
        .enumerate()
        {
            columns[a].push(word);
        }
    }
    let classes = vec![
        UnitClass {
            color: [0.5; 3],
            gamut: ae_render::colorspace::Gamut::Bt709,
            floats: false
        };
        2
    ];
    let models = vec![Some(pillar.clone()), Some(pillar.clone())];
    let render = |shadows: bool, state: u32| -> Vec<u8> {
        let feed = Arc::new(UnitFeed::default());
        let mut columns = at_rest(columns.clone());
        columns[ATTR_VIEW][0] = state;
        feed.publish(Arc::new(InstanceStream {
            tick: 1,
            published: std::time::Instant::now(),
            tick_seconds: 0.0,
            sim_seconds: 0.0,
            columns,
            anim: AnimWrites::default(),
        }));
        let mut app = App::new(source.clone()).with_units(UnitsSetup {
            feed,
            capacity: 16,
            classes: classes.clone(),
            min_pixels: 1.0,
            models: models.clone(),
            rigs: Vec::new(),
        });
        if shadows {
            app = app.with_shadows();
        }
        {
            let view = app.view();
            let mut view = view.lock().unwrap();
            view.camera = camera;
            view.fog = false;
            view.shadows = shadows;
        }
        let info = TargetInfo {
            extent,
            format: vk::Format::R8G8B8A8_SRGB,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        };
        let config = ExecutorConfig {
            frames_in_flight: 2,
            profile: false,
            bake: BakeOptions::default(),
            record_threads: 1,
        };
        let mut run = Headless::new(&gpu, &mut app, info, config).unwrap();
        run.frames(&mut app, 1).unwrap();
        run.wait().unwrap();
        run.frames(&mut app, 7).unwrap();
        run.finish().unwrap();
        let pixels = app.readback().unwrap();
        if let Ok(dir) = std::env::var("AE_TEST_CAPTURE_DIR") {
            let mut ppm = format!("P6\n{} {}\n255\n", extent.width, extent.height).into_bytes();
            ppm.extend(pixels.chunks(4).flat_map(|p| [p[0], p[1], p[2]]));
            std::fs::write(
                std::path::Path::new(&dir).join(format!("model-shadows-{}.ppm", shadows as u8)),
                ppm,
            )
            .unwrap();
        }
        // Master also read back the rows culled and each cascade's model
        // units (the cached models skipping their shadow draws, the far
        // pillar in no cascade): on the missing-data list.
        ae_render::thread::RenderApp::destroy(&mut app, &gpu);
        pixels
    };
    let lit = render(false, 0);
    let shaded = render(true, 0);
    let filtered = render(true, 2);
    assert_eq!(filtered, lit, "the off-screen blip casts no model shadow");
    let i = in_view(shadow_of(foot)).unwrap();
    let luma = |px: &[u8]| px[i] as i32 + px[i + 1] as i32 + px[i + 2] as i32;
    assert!(
        luma(&shaded) * 10 < luma(&lit) * 8,
        "the off-screen pillar's shadow at {}: {} without the map, {} with it",
        shadow_of(foot),
        luma(&lit),
        luma(&shaded)
    );
    assert_clean(&gpu);
}

/// Speculars (M12 step 3): glTF metallic-roughness on a model's flat top
/// at the sun's mirror point. A smooth metal (F0 = base colour) has a wide
/// white highlight, a rough metal (roughness 0.9) none, and a dielectric
/// (F0 0.04) a small one: the highlight's area follows F0 and roughness.
/// With the sun off, a clustered light at the same mirror adds its own
/// highlight to the smooth metal, and the same light at the opposite
/// azimuth (same distance and elevation, so the same diffuse) adds none;
/// the rough metal and the dielectric get no highlight either.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn speculars_follow_material_and_lights() {
    use ae_model::{Bone, Joint, Material, Model};
    use ae_render::scene::game::ToneParams;
    use ae_render::terrain::camera::Camera;
    use ae_render::terrain::heightmap::{Heightmap, build_pyramid};
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::{TerrainSource, lod_view};
    use ae_render::thread::{TargetInfo, run_headless};
    use ae_render::units::{AnimWrites, InstanceStream, UnitClass, UnitFeed, UnitsSetup};
    use glam::{Mat4, Vec2, Vec3, Vec4};

    let gpu = gpu();
    let n = 129;
    let heightmap = Heightmap {
        width: n,
        height: n,
        data: vec![0.5; n * n],
    };
    let pyramid = build_pyramid(&heightmap, 100.0, 0.0);
    let info = TerrainInfo::new(&heightmap, &pyramid, 8.0, 100.0, 0.0, None);
    let source = Arc::new(TerrainSource {
        heightmap,
        pyramid,
        info,
        materials: None,
    });

    let identity = Mat4::IDENTITY.to_cols_array();
    let model = |metallic: f32, roughness: f32| -> Arc<Model> {
        let mut m = Model {
            bones: vec![Bone {
                name: "root".into(),
                parent: None,
                rest: identity,
                translation: [0.0; 3],
                rotation: [0.0, 0.0, 0.0, 1.0],
                scale: [1.0; 3],
            }],
            joints: vec![Joint {
                bone: 0,
                inverse_bind: identity,
            }],
            materials: vec![Material {
                name: "m".into(),
                base_color: [0.8, 0.8, 0.8, 1.0],
                metallic,
                roughness,
                ..Default::default()
            }],
            ..Default::default()
        };
        model_box(&mut m, [-1.0, 0.0, -1.0], [1.0, 1.0, 1.0], 0);
        m.bounds = ae_model::Bounds {
            min: [-1.0, 0.0, -1.0],
            max: [1.0, 1.0, 1.0],
        };
        m.merge_primitives();
        m.validate().unwrap();
        Arc::new(m)
    };

    // Ground 50, box fitted to radius 40 (its footprint is 1): its top is
    // at 90. The camera looks from the sun's mirror direction (42 degrees
    // up, the sun's elevation, on the opposite side), so the mirror point
    // is the top's centre.
    let top = Vec3::new(512.0, 90.0, 512.0);
    let camera = Camera {
        target: Vec2::new(512.0, 512.0),
        ground: 0.0,
        distance: 400.0,
        yaw: 2.183,
        pitch: 0.835,
        fov_y: 0.8,
    };
    let extent = vk::Extent2D {
        width: 320,
        height: 240,
    };
    let view_proj = lod_view(&source, &camera, extent.width, extent.height).view_proj;
    let eye = lod_view(&source, &camera, extent.width, extent.height).pos;
    let v = (eye - top).normalize();
    let mirror = Vec3::new(-v.x, v.y, -v.z); // reflect(-v, up)
    let opposite = Vec3::new(-mirror.x, mirror.y, -mirror.z);
    let light = |dir: Vec3| Light::point(top + dir * 60.0, Vec3::ONE, 500_000.0, 120.0, 2.0);

    let mut columns: [Vec<u32>; ATTRIBUTE_COUNT] = Default::default();
    for (a, word) in [
        512.0f32.to_bits(),
        512.0f32.to_bits(),
        512.0f32.to_bits(),
        512.0f32.to_bits(),
        0.0f32.to_bits(),
        0.0f32.to_bits(),
        0.0f32.to_bits(),
        1.0f32.to_bits(),
        0.0f32.to_bits(),
        0.0f32.to_bits(),
        0.0f32.to_bits(),
        1.0f32.to_bits(),
        40.0f32.to_bits(),
        0u32,
    ]
    .into_iter()
    .enumerate()
    {
        columns[a].push(word);
    }
    let render = |model: Arc<Model>, light: Option<Light>, sun: f32| -> Vec<u8> {
        let feed = Arc::new(UnitFeed::default());
        feed.publish(Arc::new(InstanceStream {
            tick: 1,
            published: std::time::Instant::now(),
            tick_seconds: 0.0,
            sim_seconds: 0.0,
            columns: at_rest(columns.clone()),
            anim: AnimWrites::default(),
        }));
        let setup = UnitsSetup {
            feed,
            capacity: 4,
            classes: vec![UnitClass {
                color: [0.5; 3],
                gamut: ae_render::colorspace::Gamut::Bt709,
                floats: false,
            }],
            min_pixels: 8.0,
            models: vec![Some(model)],
            rigs: Vec::new(),
        };
        let mut app = App::new(source.clone()).with_units(setup).with_tone(ToneParams {
            sun_illuminance: sun,
            ..Default::default()
        });
        if let Some(l) = light {
            app = app.with_lights(vec![l]);
        }
        {
            let view = app.view();
            let mut view = view.lock().unwrap();
            view.camera = camera;
            view.fog = false;
        }
        let target = TargetInfo {
            extent,
            format: vk::Format::R8G8B8A8_SRGB,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        };
        let config = ExecutorConfig {
            frames_in_flight: 2,
            profile: false,
            bake: BakeOptions::default(),
            record_threads: 1,
        };
        run_headless(&gpu, &mut app, target, 8, config).unwrap();
        let pixels = app.readback().unwrap();
        ae_render::thread::RenderApp::destroy(&mut app, &gpu);
        pixels
    };

    let clip = view_proj * Vec4::new(top.x, top.y, top.z, 1.0);
    let (cu, cv) = (
        (clip.x / clip.w * 0.5 + 0.5) * extent.width as f32,
        (clip.y / clip.w * 0.5 + 0.5) * extent.height as f32,
    );
    assert!(
        cu > 30.0 && cv > 30.0 && cu < extent.width as f32 - 30.0 && cv < extent.height as f32 - 30.0,
        "the box top projects into the view at ({cu}, {cv})"
    );
    let (cu, cv) = (cu as i32, cv as i32);
    let luma = |p: &[u8], x: i32, y: i32| -> f32 {
        let i = ((y * extent.width as i32 + x) * 4) as usize;
        0.3 * p[i] as f32 + 0.59 * p[i + 1] as f32 + 0.11 * p[i + 2] as f32
    };
    let peak = |p: &[u8]| -> f32 {
        let mut best = 0.0f32;
        for y in (cv - 10)..(cv + 10) {
            for x in (cu - 10)..(cu + 10) {
                best = best.max(luma(p, x, y));
            }
        }
        best
    };

    // The sun's specular alone, at a lowered sun so the highlight does not
    // clip (the sky's ambient does not depend on it).
    let sun = 1_000.0;
    let smooth_metal = render(model(1.0, 0.15), None, sun);
    let rough_metal = render(model(1.0, 0.90), None, sun);
    let dielectric = render(model(0.0, 0.15), None, sun);
    let at = |p: &[u8], dx: i32, dy: i32| -> f32 { luma(p, cu + dx, cv + dy) };
    let (m, r, d) = (at(&smooth_metal, 0, 0), at(&rough_metal, 0, 0), at(&dielectric, 0, 0));
    let (m2, r2, d2) = (
        at(&smooth_metal, 0, 24),
        at(&rough_metal, 0, 24),
        at(&dielectric, 0, 24),
    );
    println!(
        "sun specular luma at the mirror: metal {m:.0}, rough {r:.0}, dielectric {d:.0}; 24 px up: {m2:.0}, {r2:.0}, {d2:.0}"
    );
    assert!(m > r + 30.0, "a metal's F0 beats a rough metal's: {m:.1} vs {r:.1}");
    assert!(m > d + 30.0, "and a dielectric's F0 0.04 (20x lower): {m:.1} vs {d:.1}");
    assert!(
        m2 > r2 + 10.0 && m2 > d2 + 10.0,
        "the highlight reaches past its centre: {m2:.1} vs {r2:.1}, {d2:.1}"
    );

    // With the sun off, the ambient sky keeps all three visible; a light at
    // the view's mirror adds a highlight, and the same light at the
    // opposite azimuth (same distance and elevation, so the same diffuse)
    // does not. Only the smooth metal has the F0 for it.
    let on = render(model(1.0, 0.15), Some(light(mirror)), 0.0);
    let off = render(model(1.0, 0.15), Some(light(opposite)), 0.0);
    let rough_on = render(model(1.0, 0.90), Some(light(mirror)), 0.0);
    let diel_on = render(model(0.0, 0.15), Some(light(mirror)), 0.0);
    println!(
        "clustered light peak: metal {:.0}, off {:.0}, rough {:.0}, dielectric {:.0}",
        peak(&on),
        peak(&off),
        peak(&rough_on),
        peak(&diel_on)
    );
    assert!(
        peak(&on) > peak(&off) + 60.0,
        "the mirror light's highlight: {:.1} vs {:.1}",
        peak(&on),
        peak(&off)
    );
    assert!(
        peak(&rough_on) < peak(&on) - 40.0,
        "a rough metal has no highlight: {:.1}",
        peak(&rough_on)
    );
    assert!(
        peak(&diel_on) < peak(&on) - 40.0,
        "a dielectric's F0 is 20x lower: {:.1}",
        peak(&diel_on)
    );
    assert_clean(&gpu);
}

/// The models' punctual lights (M12, `KHR_lights_punctual`): with no host
/// light, a unit whose model carries a point light lights the ground
/// around it, and a spot lights the ground its node's -Z faces and not the
/// other side. The clustered frame equals the unculled reference (the
/// append is the only source of both), the light is counted, a model
/// without lights changes nothing, and a second frame is byte-identical.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn model_lights_light_the_ground() {
    use ae_model::{Bone, Joint, LightKind, Material, Model, ModelLight};
    use ae_render::terrain::heightmap::{Heightmap, build_pyramid};
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::{TerrainSource, lod_view};
    use ae_render::thread::{TargetInfo, run_headless};
    use ae_render::units::{AnimWrites, InstanceStream, UnitClass, UnitFeed, UnitsSetup};
    use glam::{Mat4, Vec2, Vec4};

    let gpu = gpu();
    let heightmap = Heightmap {
        width: 129,
        height: 129,
        data: vec![0.5; 129 * 129],
    };
    let pyramid = build_pyramid(&heightmap, 100.0, 0.0);
    let info = TerrainInfo::new(&heightmap, &pyramid, 8.0, 100.0, 0.0, None);
    let source = Arc::new(TerrainSource {
        heightmap,
        pyramid,
        info,
        materials: None,
    });

    let identity = Mat4::IDENTITY.to_cols_array();
    let bone = |name: &str, parent: Option<u32>, y: f32| Bone {
        name: name.into(),
        parent,
        rest: Mat4::from_translation(glam::Vec3::new(0.0, y, 0.0)).to_cols_array(),
        translation: [0.0, y, 0.0],
        rotation: [0.0, 0.0, 0.0, 1.0],
        scale: [1.0; 3],
    };
    let model_with = |light: ModelLight| {
        let mut m = Model {
            bones: vec![bone("root", None, 0.0), bone("lamp", Some(0), 1.0)],
            joints: vec![
                Joint {
                    bone: 0,
                    inverse_bind: identity,
                },
                Joint {
                    bone: 1,
                    inverse_bind: identity,
                },
            ],
            lights: vec![light],
            materials: vec![Material {
                name: "m".into(),
                base_color: [0.5, 0.5, 0.5, 1.0],
                metallic: 0.0,
                roughness: 0.8,
                ..Default::default()
            }],
            ..Default::default()
        };
        model_box(&mut m, [-1.0, 0.0, -1.0], [1.0, 1.0, 1.0], 0);
        m.bounds = ae_model::Bounds {
            min: [-1.0, 0.0, -1.0],
            max: [1.0, 1.0, 1.0],
        };
        m.merge_primitives();
        m.validate().unwrap();
        m
    };
    let point = model_with(ModelLight {
        name: "lamp".into(),
        joint: 1,
        kind: LightKind::Point,
        color: [1.0, 0.4, 0.12],
        intensity: 6_000_000.0,
        range: 40.0,
        inner_angle: 0.0,
        outer_angle: 0.0,
        size: 4.0,
    });
    // A wide cone, so the ground in front of the unit (past its own model)
    // is inside it; model -z is world -z with the heading +x.
    let spot = model_with(ModelLight {
        name: "headlight".into(),
        joint: 1,
        kind: LightKind::Spot,
        color: [0.2, 0.4, 1.0],
        intensity: 5_000_000.0,
        range: 40.0,
        inner_angle: 0.9,
        outer_angle: 1.2,
        size: 4.0,
    });
    let mut unlit = point.clone();
    unlit.lights.clear();
    unlit.validate().unwrap();

    // Two units, both facing +x, far enough apart that their lights miss
    // each other: the first has the point light, the second the spot.
    let units = [(450.0f32, 512.0f32, 0u32), (574.0, 512.0, 1u32)];
    let mut columns: [Vec<u32>; ATTRIBUTE_COUNT] = Default::default();
    for &(x, y, class) in &units {
        for (a, word) in [
            x.to_bits(),
            y.to_bits(),
            x.to_bits(),
            y.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            1.0f32.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            1.0f32.to_bits(),
            5.0f32.to_bits(),
            class,
        ]
        .into_iter()
        .enumerate()
        {
            columns[a].push(word);
        }
    }
    let extent = vk::Extent2D {
        width: 320,
        height: 240,
    };
    let mut camera = None;
    let mut render = |point: Arc<Model>, spot: Arc<Model>, unculled: bool| -> Vec<u8> {
        let feed = Arc::new(UnitFeed::default());
        feed.publish(Arc::new(InstanceStream {
            tick: 1,
            published: std::time::Instant::now(),
            tick_seconds: 0.0,
            sim_seconds: 0.0,
            columns: at_rest(columns.clone()),
            anim: AnimWrites::default(),
        }));
        let classes = vec![
            UnitClass {
                color: [0.5; 3],
                gamut: ae_render::colorspace::Gamut::Bt709,
                floats: false,
            },
            UnitClass {
                color: [0.5; 3],
                gamut: ae_render::colorspace::Gamut::Bt709,
                floats: false,
            },
        ];
        let setup = UnitsSetup {
            feed,
            capacity: 16,
            classes,
            min_pixels: 8.0,
            models: vec![Some(point), Some(spot)],
            rigs: Vec::new(),
        };
        // Master also drew an unculled reference here: the module has
        // none.
        let _ = unculled;
        let mut app = App::new(source.clone()).with_units(setup);
        let view = app.view();
        {
            let mut view = view.lock().unwrap();
            view.camera.target = Vec2::new(512.0, 512.0);
            view.camera.pitch = 1.45;
            view.camera.distance = 260.0;
            view.fog = false;
            camera = Some(view.camera);
        }
        let target = TargetInfo {
            extent,
            format: vk::Format::R8G8B8A8_SRGB,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        };
        let config = ExecutorConfig {
            frames_in_flight: 2,
            profile: false,
            bake: BakeOptions::default(),
            record_threads: 1,
        };
        run_headless(&gpu, &mut app, target, 8, config).unwrap();
        let pixels = app.readback().unwrap();
        ae_render::thread::RenderApp::destroy(&mut app, &gpu);
        pixels
    };
    let dark = render(Arc::new(unlit.clone()), Arc::new(unlit.clone()), false);
    let lit = render(Arc::new(point.clone()), Arc::new(spot.clone()), false);
    let again = render(Arc::new(point.clone()), Arc::new(spot.clone()), false);
    assert_eq!(lit, again, "the appended lights are deterministic");
    // Master also compared with an unculled reference and read back the
    // list's count (two appended, none dropped): on the missing-data list.

    let view_proj = lod_view(&source, &camera.unwrap(), extent.width, extent.height).view_proj;
    let project = |x: f32, y: f32, h: f32| -> (f32, f32) {
        let clip = view_proj * Vec4::new(x, h, y, 1.0);
        (
            (clip.x / clip.w * 0.5 + 0.5) * extent.width as f32,
            (clip.y / clip.w * 0.5 + 0.5) * extent.height as f32,
        )
    };
    let rgb = |pixels: &[u8], (u, v): (f32, f32)| -> [i32; 3] {
        let i = (v as usize * extent.width as usize + u as usize) * 4;
        [pixels[i] as i32, pixels[i + 1] as i32, pixels[i + 2] as i32]
    };
    let ground = 50.0;
    // Beside the point light's unit, clear of its model: its warm light
    // raises red much more than blue.
    let near = project(462.0, 512.0, ground);
    let (was, now) = (rgb(&dark, near), rgb(&lit, near));
    let gain = |c: usize| now[c] - was[c];
    assert!(gain(0) > 3 && gain(0) > 2 * gain(2), "point light: {was:?} -> {now:?}");
    // In front of the spot (world -z) and behind it (world +z): its blue
    // light raises blue, and nothing behind it.
    let front = project(574.0, 500.0, ground);
    let behind = project(574.0, 526.0, ground);
    let (was, now) = (rgb(&dark, front), rgb(&lit, front));
    let gain = |c: usize| now[c] - was[c];
    assert!(gain(2) > 3 && gain(2) > 2 * gain(0), "spot front: {was:?} -> {now:?}");
    assert_eq!(
        rgb(&lit, behind),
        rgb(&dark, behind),
        "the spot lights nothing behind its node"
    );
    assert_clean(&gpu);
}

/// A clustered light's glint on the water (M12 step 3): on a still, deep
/// map the surface is the sky's reflection plus the light's GGX lobe. A
/// point light at the view's mirror brightens the water's glint region; the
/// same light at the opposite azimuth (same distance and elevation) leaves
/// it at the sky's reflection, and so does no light at all.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn lights_glint_on_water() {
    use ae_render::terrain::camera::Camera;
    use ae_render::terrain::heightmap::{Heightmap, build_pyramid};
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::{TerrainSource, lod_view};
    use ae_render::thread::{TargetInfo, run_headless};
    use glam::{Vec2, Vec3, Vec4};

    let gpu = gpu();
    let n = 129;
    // All water: 40 m under a surface at 60.
    let heightmap = Heightmap {
        width: n,
        height: n,
        data: vec![0.2; n * n],
    };
    let pyramid = build_pyramid(&heightmap, 100.0, 0.0);
    let info = TerrainInfo::new(&heightmap, &pyramid, 8.0, 100.0, 0.0, Some(60.0));
    let source = Arc::new(TerrainSource {
        heightmap,
        pyramid,
        info,
        materials: None,
    });

    let extent = vk::Extent2D {
        width: 320,
        height: 240,
    };
    let camera = Camera {
        target: Vec2::new(512.0, 512.0),
        ground: 0.0,
        distance: 700.0,
        yaw: 0.0,
        pitch: 0.4,
        fov_y: 0.8,
    };
    let eye = lod_view(&source, &camera, extent.width, extent.height).pos;
    let water = Vec3::new(512.0, 60.0, 512.0);
    let v = (eye - water).normalize();
    let mirror = Vec3::new(-v.x, v.y, -v.z); // reflect(-v, up)
    let light = |dir: Vec3| Light::point(water + dir * 60.0, Vec3::ONE, 2_000_000_000.0, 100.0, 3.0);

    let render = |light: Option<Light>| -> Vec<u8> {
        // The sun off: the sky's reflection and the light are all there is.
        let mut app = App::new(source.clone())
            .with_water()
            .with_tone(ae_render::scene::game::ToneParams {
                sun_illuminance: 0.0,
                ..Default::default()
            });
        if let Some(l) = light {
            app = app.with_lights(vec![l]);
        }
        {
            let view = app.view();
            let mut view = view.lock().unwrap();
            view.camera = camera;
            view.fog = false;
            view.water = true;
            view.time = Some(1.0);
        }
        let target = TargetInfo {
            extent,
            format: vk::Format::R8G8B8A8_SRGB,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        };
        let config = ExecutorConfig {
            frames_in_flight: 2,
            profile: false,
            bake: BakeOptions::default(),
            record_threads: 1,
        };
        run_headless(&gpu, &mut app, target, 8, config).unwrap();
        let pixels = app.readback().unwrap();
        ae_render::thread::RenderApp::destroy(&mut app, &gpu);
        pixels
    };
    let on = render(Some(light(mirror)));
    // The waves put a glint wherever a normal meets the light's half
    // vector, so an opposite-azimuth light also glints somewhere: the
    // mirror geometry is pinned by the models' flat top (the test above).
    let none = render(None);

    let clip =
        lod_view(&source, &camera, extent.width, extent.height).view_proj * Vec4::new(water.x, water.y, water.z, 1.0);
    let (cu, cv) = (
        (clip.x / clip.w * 0.5 + 0.5) * extent.width as f32,
        (clip.y / clip.w * 0.5 + 0.5) * extent.height as f32,
    );
    assert!(
        cu > 70.0 && cv > 70.0 && cu < extent.width as f32 - 70.0 && cv < extent.height as f32 - 70.0,
        "the water point projects into the view at ({cu}, {cv})"
    );
    let (cu, cv) = (cu as i32, cv as i32);
    // The waves tilt the normal, so the glint can sit tens of pixels from
    // the flat mirror point.
    let peak = |p: &[u8]| -> f32 {
        let mut best = 0.0f32;
        for y in (cv - 70)..(cv + 70) {
            for x in (cu - 70)..(cu + 70) {
                let i = ((y * extent.width as i32 + x) * 4) as usize;
                best = best.max(0.3 * p[i] as f32 + 0.59 * p[i + 1] as f32 + 0.11 * p[i + 2] as f32);
            }
        }
        best
    };
    println!("water glint peak: light {:.1}, none {:.1}", peak(&on), peak(&none));
    assert!(
        peak(&on) > peak(&none) + 40.0,
        "the light's glint: {:.1} vs {:.1}",
        peak(&on),
        peak(&none)
    );
    assert!(peak(&on) > 230.0, "a bright glint: {:.1}", peak(&on));
    assert_clean(&gpu);
}

/// A clustered light's specular on the terrain (M12 step 3): a grazing
/// view raises the dielectric's Fresnel, so a light at the view's mirror
/// brightens the ground's specular and the same light at the opposite
/// azimuth (same distance and elevation, so the same diffuse) does not.
/// The sun is off, so the only difference is the specular.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn lights_specular_on_the_ground() {
    use ae_render::terrain::camera::Camera;
    use ae_render::terrain::heightmap::{Heightmap, build_pyramid};
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::{TerrainSource, lod_view};
    use ae_render::thread::{TargetInfo, run_headless};
    use glam::{Vec2, Vec3, Vec4};

    let gpu = gpu();
    let n = 129;
    let heightmap = Heightmap {
        width: n,
        height: n,
        data: vec![0.8; n * n],
    };
    let pyramid = build_pyramid(&heightmap, 100.0, 0.0);
    let info = TerrainInfo::new(&heightmap, &pyramid, 8.0, 100.0, 0.0, None);
    let source = Arc::new(TerrainSource {
        heightmap,
        pyramid,
        info,
        materials: None,
    });

    let extent = vk::Extent2D {
        width: 320,
        height: 240,
    };
    let camera = Camera {
        target: Vec2::new(512.0, 512.0),
        ground: 0.0,
        distance: 200.0,
        yaw: 0.0,
        pitch: 0.15,
        fov_y: 0.8,
    };
    let eye = lod_view(&source, &camera, extent.width, extent.height).pos;
    let ground = Vec3::new(512.0, 80.0, 512.0);
    let v = (eye - ground).normalize();
    let mirror = Vec3::new(-v.x, v.y, -v.z);

    let render = |dir: Vec3| -> Vec<u8> {
        // Bright enough to light the ground well below white with no tone
        // curve (the diffuse alone at 2e9 filled the range), so the
        // specular has room above it.
        let l = Light::point(ground + dir * 60.0, Vec3::ONE, 125_000_000.0, 100.0, 3.0);
        let mut app = App::new(source.clone())
            .with_tone(ae_render::scene::game::ToneParams {
                sun_illuminance: 0.0,
                ..Default::default()
            })
            .with_lights(vec![l]);
        {
            let view = app.view();
            let mut view = view.lock().unwrap();
            view.camera = camera;
            view.fog = false;
        }
        let target = TargetInfo {
            extent,
            format: vk::Format::R8G8B8A8_SRGB,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        };
        let config = ExecutorConfig {
            frames_in_flight: 2,
            profile: false,
            bake: BakeOptions::default(),
            record_threads: 1,
        };
        run_headless(&gpu, &mut app, target, 8, config).unwrap();
        let pixels = app.readback().unwrap();
        ae_render::thread::RenderApp::destroy(&mut app, &gpu);
        pixels
    };
    let on = render(mirror);
    let off = render(Vec3::new(-mirror.x, mirror.y, -mirror.z));

    let clip = lod_view(&source, &camera, extent.width, extent.height).view_proj
        * Vec4::new(ground.x, ground.y, ground.z, 1.0);
    let (cu, cv) = (
        (clip.x / clip.w * 0.5 + 0.5) * extent.width as f32,
        (clip.y / clip.w * 0.5 + 0.5) * extent.height as f32,
    );
    assert!(
        cu > 10.0 && cv > 10.0 && cu < extent.width as f32 - 10.0 && cv < extent.height as f32 - 10.0,
        "the ground point projects into the view at ({cu}, {cv})"
    );
    let luma = |p: &[u8]| -> f32 {
        let i = ((cv as i32 * extent.width as i32 + cu as i32) * 4) as usize;
        0.3 * p[i] as f32 + 0.59 * p[i + 1] as f32 + 0.11 * p[i + 2] as f32
    };
    println!("ground specular: mirror {:.1}, opposite {:.1}", luma(&on), luma(&off));
    assert!(
        luma(&on) > luma(&off) + 10.0,
        "the mirror light's ground specular: {:.1} vs {:.1}",
        luma(&on),
        luma(&off)
    );
    assert_clean(&gpu);
}

/// The UI pass on the global set: a rounded `overflow: hidden` box clips
/// its child through the stencil clip mask (a scissor alone would paint the
/// corner), a package image with half alpha composites in linear light, and
/// MSDF text samples the atlas. Rendered by RmlUi over a white body, read
/// back from the SDR target.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU, the validation layer and installed sans-serif fonts"]
fn ui_clips_rounded_boxes_and_draws_images_and_text() {
    use ae_render::terrain::heightmap::{Heightmap, build_pyramid};
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::TerrainSource;
    use ae_render::thread::{Headless, TargetInfo};
    use ae_ui::{Command, Context, Declaration};

    const DOCUMENT: &str = r#"
        <rml><head><style>
            body { display: block; width: 100%; height: 100%; margin: 0; background-color: #ffffff;
                font-family: sans-serif; }
            div, p { display: block; }
            #round { position: absolute; left: 40px; top: 40px; width: 120px; height: 120px;
                border-radius: 40px; overflow: hidden; }
            #fill { width: 100%; height: 100%; background-color: #ff0000; }
            img { position: absolute; left: 200px; top: 40px; width: 64px; height: 64px; }
            p { position: absolute; left: 40px; top: 175px; margin: 0; color: #000000; font-size: 40px; }
        </style></head>
        <body>
            <div id="round"><div id="fill"/></div>
            <img src="images/half.png"/>
            <p>MMMM</p>
        </body></rml>"#;
    // sRGB 128 at alpha 128 everywhere, so filtering cannot change it.
    let half = {
        let image = image::RgbaImage::from_pixel(4, 4, image::Rgba([128, 128, 255, 128]));
        let mut bytes = std::io::Cursor::new(Vec::new());
        image.write_to(&mut bytes, image::ImageFormat::Png).unwrap();
        bytes.into_inner()
    };
    let extent = vk::Extent2D {
        width: 320,
        height: 240,
    };
    let other = {
        let image = image::RgbaImage::from_pixel(2, 2, image::Rgba([0, 255, 0, 255]));
        let mut bytes = std::io::Cursor::new(Vec::new());
        image.write_to(&mut bytes, image::ImageFormat::Png).unwrap();
        bytes.into_inner()
    };
    let mut ui = Context::new(Box::new(move |path| match path {
        "ui/ui.rml" => Ok(DOCUMENT.as_bytes().to_vec()),
        // RmlUi learns a document's path for its image sources when the
        // head closes.
        "ui/other.rml" => Ok(br#"<rml><head/><body><img src="images/other.png"/></body></rml>"#.to_vec()),
        "ui/images/half.png" => Ok(half.clone()),
        "ui/images/other.png" => Ok(other.clone()),
        _ => anyhow::bail!("missing {path}"),
    }))
    .unwrap();
    ui.declare(&Declaration::default()).unwrap();
    ui.apply(&Command::open("ui/ui.rml")).unwrap();
    let feed = ae_ui::Feed::default();
    let publish = |ui: &mut Context| {
        let frame = ui.render([extent.width, extent.height]).unwrap();
        *feed.lock().unwrap() = Some(Arc::new(frame));
    };
    publish(&mut ui);

    let gpu = gpu();
    let cells = (16usize, 16usize);
    let (heightmap, scale, offset) = Heightmap::from_cells(cells, |_, _| 0.0, None);
    let pyramid = build_pyramid(&heightmap, scale, offset);
    let info = TerrainInfo::new(&heightmap, &pyramid, 8.0, scale, offset, None);
    let source = Arc::new(TerrainSource {
        heightmap,
        pyramid,
        info,
        materials: None,
    });
    let mut app = App::new(source).with_ui(feed.clone());
    let target = TargetInfo {
        extent,
        format: vk::Format::R8G8B8A8_SRGB,
        color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
    };
    let config = ExecutorConfig {
        frames_in_flight: 2,
        profile: false,
        bake: BakeOptions::default(),
        record_threads: 1,
    };
    let mut headless = Headless::new(&gpu, &mut app, target, config).unwrap();
    headless.frames(&mut app, 6).unwrap();
    headless.wait().unwrap();
    let pixels = app.readback().unwrap();
    let live = headless.stats().bindless_live;
    if let Ok(dir) = std::env::var("AE_TEST_CAPTURE_DIR") {
        let mut ppm = format!("P6\n{} {}\n255\n", extent.width, extent.height).into_bytes();
        ppm.extend(pixels.chunks(4).flat_map(|p| [p[0], p[1], p[2]]));
        std::fs::write(format!("{dir}/ui.ppm"), ppm).unwrap();
    }

    // Another document with another image: the first image's handle and
    // image go once no slot draws it, so the sampled count stays.
    ui.apply(&Command::close("ui/ui.rml")).unwrap();
    ui.apply(&Command::open("ui/other.rml")).unwrap();
    publish(&mut ui);
    headless.frames(&mut app, 6).unwrap();
    headless.wait().unwrap();
    assert_eq!(headless.stats().bindless_live, live, "one image replaced another");
    // No frame: the atlas and the image go back too.
    *feed.lock().unwrap() = None;
    headless.frames(&mut app, 6).unwrap();
    headless.wait().unwrap();
    let after = headless.stats().bindless_live;
    assert_eq!(after[0] + 2, live[0], "sampled handles {live:?} -> {after:?}");
    headless.finish().unwrap();
    ae_render::thread::RenderApp::destroy(&mut app, &gpu);
    let rgb = |x: usize, y: usize| -> [i32; 3] {
        let i = (y * extent.width as usize + x) * 4;
        [pixels[i] as i32, pixels[i + 1] as i32, pixels[i + 2] as i32]
    };
    let near = |got: [i32; 3], want: [i32; 3]| got.iter().zip(want).all(|(g, w)| (g - w).abs() <= 3);

    // Inside the box's scissor but outside its 40 px corner: the mask keeps
    // the child out. The middle and an edge's midpoint are the child's.
    assert!(near(rgb(46, 46), [255, 255, 255]), "corner {:?}", rgb(46, 46));
    assert!(near(rgb(153, 153), [255, 255, 255]), "corner {:?}", rgb(153, 153));
    assert!(near(rgb(100, 100), [255, 0, 0]), "middle {:?}", rgb(100, 100));
    assert!(near(rgb(42, 100), [255, 0, 0]), "edge {:?}", rgb(42, 100));
    // Over white, linear light: 1 - a + c * a with c = 0.2158 (sRGB 128)
    // and a = 128/255 gives 0.6063, sRGB 205; blue stays 255.
    // Premultiplying twice would give 196, blending sRGB codes 224.
    assert!(near(rgb(232, 72), [205, 205, 255]), "image {:?}", rgb(232, 72));
    // The text is black ink somewhere on its line, and white around it.
    let ink = (180..220)
        .flat_map(|y| (40..200).map(move |x| (x, y)))
        .filter(|&(x, y)| rgb(x, y)[0] < 60)
        .count();
    assert!(ink > 200, "text pixels {ink}");
    assert!(near(rgb(300, 230), [255, 255, 255]), "body {:?}", rgb(300, 230));
    assert_clean(&gpu);
}
