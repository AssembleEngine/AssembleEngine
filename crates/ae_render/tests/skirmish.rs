//! Skirmish's scene module on the GPU: the scene tests of the engine's
//! native renderer, ported to `client/skirmish` (`docs/GAME_RENDERING_NOTES.md`).
//! Each keeps its invariant; what the native renderer read back from the GPU
//! (leaf counts, unit counts, light lists) is on the missing-data list.
//!
//! [`App`] takes the native app's builder calls (`with_units`,
//! `with_water`, ...) and makes the engine's inputs and the [`SceneApp`]
//! over the module when the executor creates it.
//!
//! Ignored by default (a Vulkan 1.3 GPU and the validation layer):
//! `cargo test -p ae_render --test skirmish -- --ignored --test-threads=1`.

use ae_framegraph::{BakeOptions, BufferDesc, FrameGraph, ImageDesc, ResourceClass, ResourceId};
use ae_render::bindless::Bindless;
use ae_render::colorspace::{Gamut, WorkingSpace};
use ae_render::device::{GpuDevice, GpuInstance};
use ae_render::encode::{DisplayLevels, OutputEncoding};
use ae_render::executor::{Binding, Executor, ExecutorConfig, Recorder};
use ae_render::memory::{OwnedBuffer, OwnedImage};
use ae_render::scene::game::{GameInputs, ToneParams, WaterTiers};
use ae_render::scene::ground::Ground;
use ae_render::scene::{GamePass, NoAssets, Output, OutputSpec, SceneApp, Tail};
use ae_render::terrain::cells::{CellArray, CellGround};
use ae_render::terrain::info::TerrainInfo;
use ae_render::terrain::tileset::Tileset;
use ae_render::terrain::view::{TerrainEdits, TerrainSource, TerrainView, VisionFeed};
use ae_render::thread::{RenderApp, TargetInfo};
use ae_render::units::{ATTR_POSE, ATTR_VIEW, ATTR_WATER, ATTRIBUTE_COUNT, UnitsSetup};
use anyhow::Result;
use ash::vk;
use gpu_allocator::MemoryLocation;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// The engine's colour spaces, as the module's sources included below
/// name them (`crate::colorspace`).
mod colorspace {
    pub use ae_render::colorspace::*;
}
/// The module's effect catalogue (`client/skirmish/src/effects.rs`, the
/// one copy), for the tests that start from it.
#[path = "../../../client/skirmish/src/effects.rs"]
#[allow(dead_code)]
mod effects;
use effects::{Catalogue, EffectDef};

/// The places of the kinds of the tests' explosion ([`default_effects`]).
mod effect {
    pub const FLASH: u32 = 0;
    pub const FIRE: u32 = 1;
    pub const SPARKS: u32 = 2;
    pub const SMOKE: u32 = 3;
}

/// The tests' frame graph and its readback copy (`tests/support/demo.rs`).
#[allow(dead_code)]
#[path = "support/demo.rs"]
mod demo;
#[path = "support/drivers.rs"]
mod drivers;
/// Skirmish's photometry (the module's own `lighting.rs`).
#[allow(dead_code)]
#[path = "../../../client/skirmish/src/lighting.rs"]
mod lighting;
/// The CPU reference of the LOD's error pyramid the module builds on the
/// GPU (`tests/support/pyramid.rs`).
#[path = "support/pyramid.rs"]
mod pyramid_reference;
#[path = "support/tilesets.rs"]
mod tilesets;

/// The kinds of the game's explosion, by [`effect`]'s places: the layers of its
/// pieces (`content/data/effects.json`).
fn default_effects() -> Vec<EffectDef> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../games/skirmish/content/data/effects.json");
    let c = Catalogue::parse(&std::fs::read(path).unwrap()).unwrap();
    let blast = |piece: &str| {
        let e = c.effect(&format!("piece:{piece}")).unwrap();
        c.effects[e as usize].layers.iter().filter_map(|l| match l.kind {
            effects::LayerKind::Particles(k) => Some(c.kinds[k as usize]),
            _ => None,
        })
    };
    let all: Vec<_> = blast("blast").chain(blast("blast_smoke")).collect();
    let glows = [effect::FLASH, effect::FIRE, effect::SPARKS, effect::SMOKE].map(|k| all[k as usize].emissive);
    assert_eq!((all.len(), glows), (4, [true, true, true, false]));
    all
}

/// `count` particles of `effect` at `pos` (the module's `Burst`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Burst {
    pub pos: [f32; 3],
    pub ground: bool,
    pub effect: u32,
    pub count: u32,
    pub scale: f32,
    pub seed: u32,
}

/// An explosion: a flash, fire, sparks and smoke (the module's).
fn explosion(pos: [f32; 3], ground: bool, scale: f32, seed: u32) -> [Burst; 4] {
    let n = |base: f32| (base * scale.clamp(0.5, 4.0)).round() as u32;
    let burst = |effect, count, seed| Burst {
        pos,
        ground,
        effect,
        count,
        scale,
        seed,
    };
    [
        burst(effect::FLASH, 2, seed),
        burst(effect::FIRE, n(24.0), seed ^ 0x9e37_79b9),
        burst(effect::SPARKS, n(40.0), seed ^ 0x7f4a_7c15),
        burst(effect::SMOKE, n(20.0), seed ^ 0x2545_f491),
    ]
}

/// The module's particle blends (`particles.blend`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParticleBlend {
    Sorted,
    Packets,
}

impl ParticleBlend {
    fn name(self) -> &'static str {
        match self {
            Self::Sorted => "sorted",
            Self::Packets => "packets",
        }
    }
}

/// One decal to place (master's `Decal`; the module's `decals.place`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Decal {
    pub pos: [f32; 2],
    pub half: [f32; 2],
    pub angle: f32,
    pub layer: u32,
    pub opacity: f32,
    pub fade_in: f32,
    pub life: f32,
    pub fade_out: f32,
    pub glow: f32,
    pub glow_life: f32,
    pub blend: ae_render::decals::Blend,
    pub relief: Relief,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Relief {
    Proportional(f32),
    World(f32),
}

/// Default full height range as a fraction of the decal's width; the
/// scars' (the module's).
const DEFAULT_HEIGHT_RATIO: f32 = 24.0 / 512.0;
/// The relief's extra height for RCSM displacement and normal strength
/// (the module's `RCSM_HEIGHT_SCALE`).
const RCSM_HEIGHT_SCALE: f32 = 2.5;
const SCAR_HEIGHT_RATIO: f32 = 4.0 * DEFAULT_HEIGHT_RATIO;

impl Decal {
    /// A decal that stays, at full opacity at once.
    pub fn permanent(pos: [f32; 2], half: [f32; 2], angle: f32, layer: u32) -> Self {
        Self {
            pos,
            half,
            angle,
            layer,
            opacity: 1.0,
            fade_in: 0.0,
            life: 0.0,
            fade_out: 0.0,
            glow: 0.0,
            glow_life: 0.0,
            blend: ae_render::decals::Blend::Replace,
            relief: Relief::Proportional(DEFAULT_HEIGHT_RATIO),
        }
    }

    fn words(&self) -> String {
        let (kind, value) = match self.relief {
            Relief::Proportional(v) => (0.0, v),
            Relief::World(v) => (1.0, v),
        };
        let blend = if self.blend == ae_render::decals::Blend::Modulate {
            1.0
        } else {
            0.0
        };
        [
            self.pos[0],
            self.pos[1],
            self.half[0],
            self.half[1],
            self.angle,
            self.layer as f32,
            self.opacity,
            self.fade_in,
            self.life,
            self.fade_out,
            self.glow,
            self.glow_life,
            blend,
            kind,
            value,
        ]
        .map(|v| v.to_string())
        .join(",")
    }
}

/// Where a test queues its decals (master's `DecalFeed`).
#[derive(Default)]
pub struct DecalFeed(Mutex<Vec<Decal>>);

impl DecalFeed {
    pub fn place(&self, decal: Decal) {
        self.0.lock().unwrap().push(decal);
    }
    pub fn place_all(&self, decals: &[Decal]) {
        self.0.lock().unwrap().extend_from_slice(decals);
    }
}

/// Master's `DecalsSetup`: the queued decals, the capacity, the atlas
/// (`None`: the generated one), the debug view and the relief.
pub struct DecalsSetup {
    pub feed: Arc<DecalFeed>,
    pub capacity: u32,
    pub atlas: Option<Arc<ae_render::decals::DecalAtlas>>,
    pub debug: ae_render::decals::DecalDebug,
    pub relief: ae_render::decals::DecalReliefSettings,
}

impl DecalsSetup {
    pub fn new(feed: Arc<DecalFeed>, capacity: u32) -> Self {
        Self {
            feed,
            capacity,
            atlas: None,
            debug: Default::default(),
            relief: Default::default(),
        }
    }
}

fn gpu() -> Arc<GpuDevice> {
    drivers::keep_loaded();
    let instance = Arc::new(GpuInstance::new(&[], Some(true)).expect("Vulkan instance"));
    assert!(instance.validation, "these tests need VK_LAYER_KHRONOS_validation");
    Arc::new(GpuDevice::new(instance, None).expect("Vulkan device"))
}

fn assert_clean(gpu: &GpuDevice) {
    let c = &gpu.instance.counters;
    assert_eq!((c.errors(), c.warnings()), (0, 0), "validation messages (see stderr)");
}

/// Skirmish's module, built once per test process.
/// The game's content files, as the client reads them (its effects).
fn content() -> ae_store::channel::Content {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../games/skirmish/content");
    let mut vfs = ae_vfs::Vfs::new();
    vfs.mount(dir).unwrap();
    let files = vfs.clone();
    ae_store::channel::Content {
        read: Arc::new(move |path| vfs.read(path).ok()),
        list: Arc::new(move |dir| files.under(dir).unwrap_or_default()),
    }
}

fn module() -> Vec<u8> {
    static WASM: OnceLock<Vec<u8>> = OnceLock::new();
    WASM.get_or_init(|| ae_render::module::build("skirmish").expect("build client/skirmish"))
        .clone()
}

/// The native app's builder over the scene module.
pub struct App {
    source: Arc<TerrainSource>,
    view: Arc<Mutex<TerrainView>>,
    edits: Arc<Mutex<TerrainEdits>>,
    units: Option<UnitsSetup>,
    /// The water is drawn (`with_water`), with these tiers.
    water: bool,
    tiers: WaterTiers,
    water_params: Option<ae_render::water::WaterParams>,
    reflection_scale: u32,
    shadows: bool,
    tileset: Option<Arc<Tileset>>,
    /// The map's own colours.
    tint: Option<Arc<ae_model::ktx::Image>>,
    vision: Option<Arc<VisionFeed>>,
    tone: ToneParams,
    spec: OutputSpec,
    scaling: Option<ae_render::scaling::Scaling>,
    ui: Option<UiFrames>,
    /// A client step of the test's own (`with_step`).
    step: Option<ae_render::scene::MakeClientStep>,
    particles: bool,
    decals: Option<DecalsSetup>,
    /// More `key=value` lines for the module.
    pub settings: String,
    probes: Vec<Probe>,
    /// The module's sound (`with_audio`).
    audio: Option<Arc<dyn ae_render::module::AudioOut>>,
    /// The module's work on a tick runs on a thread of its own.
    pub worker: bool,
    /// The map's `props.json`, beside the game's content.
    props: Option<String>,
    decor: Option<String>,
    app: Option<SceneApp>,
}

/// UI frames a test publishes for the tail (each taken once).
type UiFrames = Arc<std::sync::Mutex<Option<Arc<ae_ui::Frame>>>>;

/// A client step that hands the tail the frame the test published last.
struct Publish(UiFrames);

impl ae_render::scene::ClientStep for Publish {
    fn step(&mut self, _: &mut ae_render::scene::ModuleUi<'_>, _: [u32; 2]) -> Option<Arc<ae_ui::Frame>> {
        self.0.lock().unwrap().take()
    }
}

/// A copy of one of the module's images (mip 0, layer 0) or buffers after
/// the frame, as master's tests read a target before the surface sampled
/// it.
struct Probe {
    name: String,
    gpu: Option<Arc<GpuDevice>>,
    buffer: Option<OwnedBuffer>,
    id: Option<ResourceId>,
}

impl App {
    pub fn new(source: Arc<TerrainSource>) -> Self {
        let view = TerrainView::new(&source);
        Self {
            source,
            view: Arc::new(Mutex::new(view)),
            edits: Arc::new(Mutex::new(TerrainEdits::default())),
            units: None,
            water: false,
            tiers: WaterTiers::default(),
            water_params: None,
            reflection_scale: 2,
            shadows: false,
            tileset: None,
            tint: None,
            vision: None,
            tone: ToneParams::default(),
            spec: OutputSpec {
                encoding: OutputEncoding::Sdr,
                levels: DisplayLevels::FLAT,
                working: WorkingSpace::Bt709,
                gamut: Gamut::Bt709,
            },
            scaling: None,
            ui: None,
            step: None,
            particles: false,
            decals: None,
            settings: String::new(),
            probes: Vec::new(),
            audio: None,
            worker: false,
            props: None,
            decor: None,
            app: None,
        }
    }

    /// The map has these props.
    pub fn with_props(mut self, file: String) -> Self {
        self.props = Some(file);
        self
    }

    /// The map has this decor.
    pub fn with_decor(mut self, file: String) -> Self {
        self.decor = Some(file);
        self
    }

    /// The module plays through `audio`.
    pub fn with_audio(mut self, audio: Arc<dyn ae_render::module::AudioOut>) -> Self {
        self.audio = Some(audio);
        self
    }

    pub fn with_units(mut self, setup: UnitsSetup) -> Self {
        self.units = Some(setup);
        self
    }

    /// The water's surface (at the tiers `with_water_tiers` asks for).
    pub fn with_water(mut self) -> Self {
        self.water = true;
        self
    }

    pub fn with_water_tiers(mut self, tiers: WaterTiers) -> Self {
        self.tiers = tiers;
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
    /// Render at the render scale's internal size; the tail scales and
    /// sharpens.
    pub fn with_scaling(mut self, scaling: ae_render::scaling::Scaling) -> Self {
        self.scaling = Some(scaling);
        self
    }

    pub fn with_display(mut self, encoding: OutputEncoding, levels: DisplayLevels) -> Self {
        self.spec.encoding = encoding;
        self.spec.levels = levels;
        self.spec.gamut = encoding.default_gamut();
        self
    }

    /// Run `make`'s client step each frame (it reaches the module's UI
    /// half).
    pub fn with_step(mut self, make: ae_render::scene::MakeClientStep) -> Self {
        self.step = Some(make);
        self
    }

    /// Composite the UI frames the test publishes.
    pub fn with_ui(mut self, frames: UiFrames) -> Self {
        self.ui = Some(frames);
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

    /// Particles from `bursts` (set off on the first frame) with the
    /// catalogue `effects`, at full resolution when `downscale` is 1, by
    /// `blend` (the module's `particles.*` settings; 1024 of them).
    pub fn with_particle_setup(
        mut self,
        bursts: &[Burst],
        effects: &[EffectDef],
        downscale: u32,
        blend: ParticleBlend,
    ) -> Self {
        use ae_render::colorspace::Gamut;
        let bursts: Vec<String> = bursts
            .iter()
            .map(|b| {
                format!(
                    "{},{},{},{},{},{},{},{}",
                    b.pos[0],
                    b.pos[1],
                    b.pos[2],
                    u8::from(b.ground),
                    b.effect,
                    b.count,
                    b.scale,
                    b.seed
                )
            })
            .collect();
        let effects: Vec<String> = effects
            .iter()
            .map(|e| {
                let gamut = match e.gamut {
                    Gamut::Bt709 => 0,
                    Gamut::P3 => 1,
                    Gamut::Bt2020 => 2,
                };
                let mut v: Vec<f32> = vec![gamut as f32];
                v.extend(e.color_start);
                v.extend(e.color_end);
                v.extend(e.size);
                v.extend(e.life);
                v.extend(e.speed);
                v.extend([e.up, e.spread, e.gravity, e.drag, f32::from(u8::from(e.emissive))]);
                v.extend(e.emission);
                v.extend([e.cover, e.fade_in]);
                if let Some(l) = e.light {
                    v.extend(l.color);
                    v.extend([l.intensity, l.range, l.size, l.height, l.life, l.flicker]);
                } else if e.flames_thrown {
                    v.extend([e.flames, e.flame_size, e.flame_fine]);
                }
                v.iter().map(f32::to_string).collect::<Vec<_>>().join(",")
            })
            .collect();
        self.particles = true;
        self.settings += &format!(
            "particles.capacity=1024\nparticles.full={}\nparticles.blend={}\nparticles.bursts={}\nparticles.effects={}\n",
            u8::from(downscale == 1),
            blend.name(),
            bursts.join(";"),
            effects.join(";")
        );
        self
    }

    /// Decals: the setup's atlas and its queued decals (placed on the
    /// first frame), its debug view and relief in the view.
    pub fn with_decals(mut self, setup: DecalsSetup) -> Self {
        {
            let mut view = self.view.lock().unwrap();
            view.decal_relief = setup.relief;
            view.decal_debug = setup.debug;
        }
        self.decals = Some(setup);
        self
    }

    pub fn with_particles(mut self) -> Self {
        self.particles = true;
        self
    }

    /// The water tiers asked for.
    /// Copy the module's image or buffer `name` to the host after each
    /// frame ([`Self::probed`]).
    pub fn with_probe(mut self, name: &str) -> Self {
        self.probes.push(Probe {
            name: name.into(),
            gpu: None,
            buffer: None,
            id: None,
        });
        self
    }

    /// The first probe's image texels, tightly packed.
    pub fn probed(&mut self) -> Option<Vec<u8>> {
        self.probed_at(0)
    }

    /// The `at`th probe's image texels, tightly packed.
    pub fn probed_at(&mut self, at: usize) -> Option<Vec<u8>> {
        self.probes.get_mut(at)?.buffer.as_mut()?.mapped().map(|d| d.to_vec())
    }

    /// The probe of `name`: its texels or the buffer's bytes.
    pub fn probed_named(&mut self, name: &str) -> Option<Vec<u8>> {
        let p = self.probes.iter_mut().find(|p| p.name == name)?;
        p.buffer.as_mut()?.mapped().map(|d| d.to_vec())
    }

    pub fn water_tiers(&self) -> WaterTiers {
        self.tiers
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
        let mut ground =
            Ground::new(self.source.clone(), self.tileset.clone(), self.shadows).with_tint(self.tint.clone());
        ground.edits = self.edits.clone();
        let mut inputs = GameInputs::new(ground, self.view.clone(), true).with_working_space(self.spec.working);
        if self.shadows {
            inputs = inputs.with_shadows();
        }
        if self.water {
            inputs = inputs.with_water(self.tiers);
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
        if let Some(setup) = self.decals.take() {
            let placed: Vec<String> = setup.feed.0.lock().unwrap().iter().map(Decal::words).collect();
            let r = setup.relief;
            inputs.options += &format!(
                "decals.place={}\ndecals.strength={}\ndecals.steps={}\ndecals.refine={}\n\
                 decals.min_pixels={}\ndecals.full_pixels={}\ndecals.min_dot={}\ndecals.adaptive={}\n",
                placed.join(";"),
                r.strength,
                r.max_cone_steps,
                r.max_refine_steps,
                r.min_parallax_pixels,
                r.full_parallax_pixels,
                r.min_view_normal_dot,
                u8::from(r.adaptive_quality)
            );
            inputs = inputs.with_decals(ae_render::scene::decals::Decals::new(
                setup.atlas,
                Vec::new(),
                setup.capacity,
            ));
        }
        let (game, props, decor) = (content(), self.props.clone(), self.decor.clone());
        let list = game.list.clone();
        let read = Arc::new(move |path: &str| match path {
            "props.json" => props.clone().map(Into::into),
            "decor.json" => decor.clone().map(Into::into),
            _ => (game.read)(path),
        });
        let files = ae_store::channel::Content { read, list };
        let mut app = SceneApp::new(
            module(),
            Tail::new(Output::Readback, self.spec).with_scaling(self.scaling),
            Box::new(inputs),
            Box::new(NoAssets),
        )
        .with_content(Some(files), Default::default())
        .with_audio(self.audio.clone())
        .with_worker(self.worker);
        if let Some(frames) = self.ui.clone() {
            app = app.with_client(Box::new(move || {
                Ok(Box::new(Publish(frames)) as Box<dyn ae_render::scene::ClientStep>)
            }));
        }
        if let Some(make) = self.step.take() {
            app = app.with_client(make);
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
        for p in &mut self.probes {
            p.gpu = Some(gpu.clone());
        }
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
        let (mut graph, backbuffer) = self.inner().declare(target, bindless)?;
        for probe in &mut self.probes {
            use ae_framegraph::{PassKind, ResourceDesc, Role};
            use ae_render::scene::tail::TailPass;
            let resource = graph
                .resources
                .iter()
                .position(|r| r.name == probe.name)
                .map(|i| ResourceId(i as u32))
                .ok_or_else(|| anyhow::anyhow!("no image or buffer {}", probe.name))?;
            let size = match &mut graph.resources[resource.index()].desc {
                ResourceDesc::Image(desc) => {
                    desc.usage |= vk::ImageUsageFlags::TRANSFER_SRC;
                    let texel = match desc.format {
                        vk::Format::R16_SFLOAT => 2,
                        vk::Format::R16G16B16A16_SFLOAT => 8,
                        vk::Format::R32G32B32A32_SFLOAT => 16,
                        vk::Format::R16G16_SFLOAT => 4,
                        vk::Format::R32G32_UINT | vk::Format::R32G32_SFLOAT => 8,
                        f => {
                            assert!(
                                matches!(
                                    f,
                                    vk::Format::R8G8B8A8_UNORM
                                        | vk::Format::R8G8B8A8_SRGB
                                        | vk::Format::B10G11R11_UFLOAT_PACK32
                                        | vk::Format::R32_SFLOAT
                                ),
                                "probe format {f:?}"
                            );
                            4
                        }
                    };
                    // Every mip, one after another.
                    (0..desc.mip_levels)
                        .map(|m| u64::from((desc.width >> m).max(1)) * u64::from((desc.height >> m).max(1)))
                        .sum::<u64>()
                        * texel
                }
                ResourceDesc::Buffer(desc) => {
                    desc.usage |= vk::BufferUsageFlags::TRANSFER_SRC;
                    desc.size
                }
            };
            let is_image = matches!(graph.resources[resource.index()].desc, ResourceDesc::Image(_));
            let gpu = probe.gpu.clone().expect("created");
            if probe.buffer.as_ref().is_none_or(|b| b.size != size) {
                if let Some(mut b) = probe.buffer.take() {
                    gpu.wait_idle();
                    b.destroy(&gpu);
                }
                let desc = BufferDesc {
                    size,
                    usage: vk::BufferUsageFlags::TRANSFER_DST,
                };
                probe.buffer = Some(OwnedBuffer::new(&gpu, desc, MemoryLocation::GpuToCpu, "probe")?);
            }
            let buffer = graph.buffer(
                format!("probe {}", probe.name),
                BufferDesc {
                    size,
                    usage: vk::BufferUsageFlags::TRANSFER_DST,
                },
                ResourceClass::External,
            );
            let copy = match is_image {
                true => TailPass::Readback {
                    image: resource,
                    buffer,
                },
                false => TailPass::CopyBuffer {
                    src: resource,
                    dst: buffer,
                },
            };
            graph
                .pass(
                    format!("probe copy {}", probe.name),
                    PassKind::Transfer,
                    GamePass::Tail(copy),
                )
                .access(resource, Role::TransferSrc)
                .discard(buffer, Role::TransferDst);
            graph
                .pass(
                    format!("probe read {}", probe.name),
                    PassKind::Transfer,
                    GamePass::Tail(TailPass::HostRead),
                )
                .access(buffer, Role::HostRead)
                .root();
            probe.id = Some(buffer);
        }
        Ok((graph, backbuffer))
    }

    fn on_rebake(&mut self, indices: &std::collections::BTreeMap<String, [Option<u32>; 3]>) -> Result<()> {
        self.inner().on_rebake(indices)
    }

    fn prepare_early(&mut self, early: ae_render::thread::Early) -> Result<()> {
        self.inner().prepare_early(early)
    }

    fn prepare(&mut self, bindless: &mut Bindless, slot: usize) -> Result<()> {
        self.inner().prepare(bindless, slot)
    }

    fn external(&self, resource: ResourceId, slot: usize) -> Option<Binding> {
        if let Some(p) = self.probes.iter().find(|p| p.id == Some(resource)) {
            let b = p.buffer.as_ref()?;
            return Some(Binding::Buffer(ae_render::executor::BufferBinding {
                buffer: b.buffer,
                offset: 0,
                size: b.size,
                identity: 0x5052_4f42,
                storage: None,
            }));
        }
        self.app.as_ref()?.external(resource, slot)
    }

    fn recorder(&mut self) -> &mut dyn Recorder<GamePass> {
        self.inner().recorder()
    }

    fn frames_stopped(&mut self) {
        if let Some(app) = self.app.as_mut() {
            app.frames_stopped();
        }
    }

    fn status(&self) -> String {
        self.app.as_ref().map(|a| a.status()).unwrap_or_default()
    }

    fn destroy(&mut self, gpu: &Arc<GpuDevice>) {
        if let Some(app) = self.app.as_mut() {
            app.destroy(gpu);
        }
        for p in &mut self.probes {
            if let Some(mut b) = p.buffer.take() {
                b.destroy(gpu);
            }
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

/// A nav terrain's cells as the client hands them to the renderer: the
/// ground (the bed under water) in metres and the materials.
fn nav_cells(terrain: &ae_nav::terrain::Terrain) -> Arc<dyn CellGround> {
    let cells = (terrain.geom.cells_x as usize, terrain.geom.cells_y as usize);
    Arc::new(CellArray::of_corners(
        cells,
        |x, y| terrain.ground.corner(x as i32, y as i32),
        |x, y| terrain.material(x as i32, y as i32),
    ))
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
    let info = TerrainInfo::new(&heightmap, cell, scale, 0.0, water);
    Arc::new(TerrainSource::corners(heightmap, info))
}

/// The sky meets the fog at the horizon and deepens to blue above it.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn terrain_renders_offscreen() {
    use ae_render::terrain::heightmap::generate;
    use ae_render::thread::run_headless;
    let gpu = gpu();
    let source = source(generate(513, 513, 7), 8.0, 400.0, Some(30.0));
    let mut app = App::new(source);
    // Compare the ungraded sky directly with its radiance.
    app.settings += "tone.grade=0\n";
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
    RenderApp::destroy(&mut app, &gpu);
    capture("terrain_renders_offscreen", &pixels, w, h);
    let exposure = lighting::exposure(lighting::DEFAULT_EV100);
    let sky_radiance = lighting::sky_radiance(WorkingSpace::Bt709, lighting::SKY_ILLUMINANCE);
    let sky: Vec<u8> = sky_radiance
        .iter()
        .map(|&c| (srgb_encode((c * exposure).min(1.0)) * 255.0).round() as u8)
        .collect();
    let is_horizon = |p: &[u8]| p[..3].iter().zip(&sky).all(|(a, b)| a.abs_diff(*b) <= 2);
    let horizon = pixels.chunks(4).filter(|p| is_horizon(p)).count();
    let total = (w * h) as usize;
    assert!(
        horizon > total / 50 && horizon < total / 3,
        "visible horizon at sky radiance: {horizon} of {total}"
    );
    let top = &pixels[..(w * 4) as usize];
    let bottom = &pixels[pixels.len() - (w * 4) as usize..];
    let blue = |p: &&[u8]| p[0] < sky[0].saturating_sub(8) && p[2].saturating_sub(p[1]) > sky[2].saturating_sub(sky[1]);
    assert!(top.chunks(4).filter(blue).count() > w as usize * 3 / 4);
    assert!(bottom.chunks(4).filter(blue).count() < w as usize / 4);
    assert_clean(&gpu);
}

/// Looking straight at the shadow-casting sun puts its disc in the
/// middle of the sky. With the direct light off only skylight remains.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn sky_disc_tracks_the_direct_light() {
    use ae_render::terrain::heightmap::generate;
    use ae_render::thread::run_headless;
    let gpu = gpu();
    let map = source(generate(65, 65, 7), 8.0, 20.0, None);
    let render = |lux| {
        let mut app = App::new(map.clone()).with_tone(ToneParams {
            sun_illuminance: lux,
            bloom: 0.0,
            ..Default::default()
        });
        {
            let view = app.view();
            let mut view = view.lock().unwrap();
            let sun = ae_render::terrain::sun::direction();
            view.camera.yaw = (-sun.x).atan2(-sun.z);
            view.camera.pitch = -sun.y.asin();
            view.camera.distance = 100.0;
            view.camera_focus = Some(160.0);
        }
        run_headless(&gpu, &mut app, target(256, 192), 4, config()).unwrap();
        let pixels = app.readback().unwrap();
        RenderApp::destroy(&mut app, &gpu);
        pixels
    };
    let lit = render(100_000.0);
    let unlit = render(0.0);
    let red = |frame: &[u8], x: usize| frame[(96 * 256 + x) * 4];
    assert!(red(&lit, 128) > 245 && red(&lit, 128) > red(&lit, 64).saturating_add(40));
    assert!(red(&unlit, 128) < 180);
    assert_clean(&gpu);
}

/// The clouds (`clouds.cover`): from above, flat ground is darker in some
/// places and as bright as without clouds in others, and a look at the sun
/// from the darkest and the brightest of them finds its disc hidden and
/// shown. Where the sky's clouds are is where their shadows come from.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn clouds_shade_the_ground_they_hide_the_sun_from() {
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::thread::run_headless;
    use glam::Vec2;
    let gpu = gpu();
    let n = 513;
    let flat = Heightmap {
        width: n,
        height: n,
        data: vec![0.5; n * n],
    };
    let map = source(flat, 8.0, 20.0, None);
    let ground = 10.0;
    let centre = Vec2::splat(4.0 * (n - 1) as f32);
    let (w, h) = (256u32, 256u32);
    // The wind is still, so every run sees the same sky.
    let render = |clouds: &str, target2: Vec2, distance: f32, yaw: f32, pitch: f32, focus: f32| {
        let mut app = App::new(map.clone()).with_tone(ToneParams {
            bloom: 0.0,
            ..Default::default()
        });
        app.settings += clouds;
        {
            let view = app.view();
            let mut view = view.lock().unwrap();
            view.fog = false;
            view.camera.target = target2;
            view.camera.distance = distance;
            view.camera.yaw = yaw;
            view.camera.pitch = pitch;
            view.camera_focus = Some(focus);
        }
        run_headless(&gpu, &mut app, target(w, h), 8, config()).unwrap();
        let fov = app.view().lock().unwrap().camera.fov_y;
        let pixels = app.readback().unwrap();
        RenderApp::destroy(&mut app, &gpu);
        (pixels, fov)
    };
    let on = "clouds.cover=0.55\nclouds.shadow=1\nclouds.wind=0\n";
    let red = |p: &[u8], x: u32, y: u32| f32::from(p[((y * w + x) * 4) as usize]);
    // Straight down (as near as the camera's up allows).
    let down = std::f32::consts::FRAC_PI_2 - 1e-4;
    let distance = 3000.0;
    let (clear, fov) = render("", centre, distance, 0.0, down, ground);
    let (shaded, _) = render(on, centre, distance, 0.0, down, ground);
    let mut spots: Vec<(f32, u32, u32)> = (16..240)
        .step_by(4)
        .flat_map(|y| (16..240).step_by(4).map(move |x| (x, y)))
        .map(|(x, y)| (red(&shaded, x, y) / red(&clear, x, y).max(1.0), x, y))
        .collect();
    spots.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (dark, bright) = (spots[0], spots[spots.len() - 1]);
    assert!(
        dark.0 < 0.7 && bright.0 > 0.97,
        "darkest {dark:?}, brightest {bright:?}"
    );
    let sun = ae_render::terrain::sun::direction();
    let disc = |(_, x, y): (f32, u32, u32)| {
        let metres = 2.0 * distance * (fov * 0.5).tan() / h as f32;
        let spot = centre + (Vec2::new(x as f32, y as f32) + 0.5 - 128.0) * metres;
        // The eye above the ground on the spot's line to the sun.
        let focus = ground + 60.0;
        let at = spot + Vec2::new(sun.x, sun.z) / sun.y * (focus - ground);
        let (sky, _) = render(on, at, 40.0, (-sun.x).atan2(-sun.z), -sun.y.asin(), focus);
        red(&sky, w / 2, h / 2)
    };
    let (hidden, shown) = (disc(dark), disc(bright));
    assert!(
        hidden < 240.0 && shown > 250.0,
        "the disc: {hidden} from the shade, {shown} from the light"
    );
    assert_clean(&gpu);
}

/// The tail's render scale and sharpening (`ae-client --render-scale`,
/// `--sharpen`): the module renders the sloped terrain and the sky at half
/// or twice the output's size per axis, the tail upscales (NIS) or averages
/// down, and sharpens (CAS) when asked. The frame read back at the output's
/// size stays close to the native one in SDR, scRGB and HDR10, and in HDR
/// the display's values above paper white pass unclamped.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn the_tail_scales_and_sharpens_the_display_in_sdr_and_hdr() {
    use ae_render::scaling::Scaling;
    use ae_render::terrain::heightmap::generate;
    use ae_render::thread::run_headless;
    let gpu = gpu();
    let source = source(generate(513, 513, 7), 8.0, 400.0, Some(30.0));
    let (w, h) = (320, 200);
    let hdr = DisplayLevels {
        paper_white: 203.0,
        peak: 361.0,
    };
    let render = |encoding: OutputEncoding, levels: DisplayLevels, scaling: Option<Scaling>| -> Vec<f32> {
        let mut app = App::new(source.clone()).with_display(encoding, levels);
        if let Some(s) = scaling {
            app = app.with_scaling(s);
        }
        {
            let view = app.view();
            let mut view = view.lock().unwrap();
            view.camera.pitch = 0.25;
            view.camera.distance = 1500.0;
        }
        run_headless(&gpu, &mut app, target(w, h), 24, config()).unwrap();
        let pixels = app.readback().unwrap();
        RenderApp::destroy(&mut app, &gpu);
        let n = (w * h) as usize;
        assert_eq!(pixels.len() as u64, n as u64 * encoding.bytes_per_pixel());
        // Each pixel's luminance in paper-white units (BT.709 for SDR and
        // scRGB, BT.2020 for HDR10's container).
        (0..n)
            .map(|p| match encoding {
                OutputEncoding::Sdr => y709([0, 1, 2].map(|k| srgb_linear(pixels[p * 4 + k]))),
                OutputEncoding::ScRgb => y709(scrgb_pixel(&pixels, p * 8)) * 80.0 / levels.paper_white,
                OutputEncoding::Hdr10Pq => {
                    let c = hdr10_nits(&pixels, p * 4);
                    (0.2627 * c[0] + 0.6780 * c[1] + 0.0593 * c[2]) / levels.paper_white
                }
            })
            .collect()
    };
    let modes = [
        ("upscale 0.5", Scaling::new(0.5, None).unwrap()),
        ("upscale 0.5 + sharpen 0.5", Scaling::new(0.5, Some(0.5)).unwrap()),
        ("supersample 2", Scaling::new(2.0, None).unwrap()),
        ("sharpen 0.5", Scaling::new(1.0, Some(0.5)).unwrap()),
        ("supersample 1.5 + sharpen 0.5", Scaling::new(1.5, Some(0.5)).unwrap()),
    ];
    for (encoding, levels) in [
        (OutputEncoding::Sdr, DisplayLevels::FLAT),
        (OutputEncoding::ScRgb, hdr),
        (OutputEncoding::Hdr10Pq, hdr),
    ] {
        let native = render(encoding, levels, None);
        let n = native.len() as f32;
        let mean = |v: &[f32]| v.iter().sum::<f32>() / n;
        let mn = mean(&native);
        for (name, scaling) in modes {
            let scaled = render(encoding, levels, Some(scaling));
            assert!(
                scaled.iter().all(|y| y.is_finite()),
                "{encoding:?} {name}: a non-finite pixel"
            );
            let diff = native.iter().zip(&scaled).map(|(a, b)| (a - b).abs()).sum::<f32>() / n;
            let ms = mean(&scaled);
            let max = scaled.iter().copied().fold(0.0, f32::max);
            eprintln!(
                "{} {name}: mean luminance native {mn:.4}, scaled {ms:.4}; mean |diff| {diff:.4}; max {max:.3}",
                encoding.label()
            );
            assert!(diff > 0.0, "{encoding:?} {name}: the pass changed nothing");
            assert!(
                (mn - ms).abs() < 0.01 * mn.max(1e-3) + 0.002,
                "{encoding:?} {name}: the mean moved ({mn} vs {ms})"
            );
            assert!(
                diff < 0.05 * mn.max(1e-3),
                "{encoding:?} {name}: mean |diff| {diff} against mean {mn}"
            );
            if encoding.uses_display() {
                assert!(
                    max <= levels.headroom() * 1.01,
                    "{encoding:?} {name}: max {max} over the peak"
                );
                // Rendered at another size a small highlight peaks lower
                // (and NVScaler and the downscale stay within their source
                // texels); at the output's size the sharpen keeps the sky's
                // highlights above paper white.
                if !scaling.downscales() && !scaling.upscales() {
                    assert!(max > 1.0, "{encoding:?} {name}: nothing above paper white (max {max})");
                }
            }
        }
    }
    assert_clean(&gpu);
}

/// A hot reload (`SceneApp::reload`, the client's module watcher) swaps
/// in a new instance of the module: the frames after it are the frames
/// before it, not a blank scene.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn a_module_reload_draws_the_same_scene() {
    use ae_render::terrain::heightmap::generate;
    use ae_render::thread::Headless;
    let gpu = gpu();
    let source = source(generate(257, 257, 3), 8.0, 200.0, None);
    let (w, h) = (320, 200);
    let mut app = App::new(source);
    {
        let view = app.view();
        let mut view = view.lock().unwrap();
        view.camera.target = glam::Vec2::new(1024.0, 1024.0);
        view.camera.pitch = 0.6;
        view.camera.distance = 900.0;
        // The same time on both sides of the reload.
        view.time = Some(1.0);
    }
    let mut run = Headless::new(&gpu, &mut app, target(w, h), config()).unwrap();
    run.frames(&mut app, 8).unwrap();
    run.wait().unwrap();
    let before = app.readback().unwrap();
    *app.inner().reload.lock().unwrap() = Some(module());
    run.frames(&mut app, 8).unwrap();
    run.wait().unwrap();
    let after = app.readback().unwrap();
    capture("module_reload_before", &before, w, h);
    capture("module_reload_after", &after, w, h);
    let status = RenderApp::status(&app);
    assert!(status.is_empty(), "the reload was rejected: {status}");
    let differ = before.chunks(4).zip(after.chunks(4)).filter(|(a, b)| a != b).count();
    let black = after.chunks(4).filter(|p| p[..3] == [0, 0, 0]).count();
    eprintln!("reload: {differ} pixels differ, {black} black of {}", before.len() / 4);
    drop(run);
    RenderApp::destroy(&mut app, &gpu);
    assert_eq!(differ, 0, "the frame after the reload differs ({black} black pixels)");
    assert_clean(&gpu);
}

/// The terrain's wireframe (debug) draws over the ground: the depth
/// prepass draws its lines into the visibility buffer (`prepass_wire.frag`)
/// and the terrain's compute shading gives those pixels the line's colour.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn terrain_wireframe_draws_over_the_shading() {
    use ae_render::terrain::heightmap::generate;
    use ae_render::terrain::info::Wireframe;
    use ae_render::thread::Headless;
    let gpu = gpu();
    let source = source(generate(257, 257, 3), 8.0, 200.0, None);
    let (w, h) = (320, 200);
    let render = |wireframe: Wireframe| -> Vec<u8> {
        let mut app = App::new(source.clone());
        {
            let view = app.view();
            let mut view = view.lock().unwrap();
            view.camera.target = glam::Vec2::new(1024.0, 1024.0);
            view.camera.pitch = 0.6;
            view.camera.distance = 900.0;
            view.wireframe = wireframe;
        }
        let mut run = Headless::new(&gpu, &mut app, target(w, h), config()).unwrap();
        run.frames(&mut app, 8).unwrap();
        run.wait().unwrap();
        let pixels = app.readback().unwrap();
        RenderApp::destroy(&mut app, &gpu);
        pixels
    };
    let off = render(Wireframe::Off);
    let on = render(Wireframe::Triangles);
    capture("terrain_wireframe_off", &off, w, h);
    capture("terrain_wireframe_on", &on, w, h);
    let differ = on.chunks(4).zip(off.chunks(4)).filter(|(a, b)| a != b).count();
    let pixels = off.len() / 4;
    eprintln!("wireframe: {differ} of {pixels} pixels differ");
    // The lines cover a part of the ground, not all of it, and not none.
    assert!(
        differ * 20 > pixels && differ * 10 < pixels * 9,
        "the wireframe changes {differ} of {pixels} pixels"
    );
    assert_clean(&gpu);
}

/// The terrain culls the faces turned away from the eye: over hills seen
/// from low down, where rays leave the ground through far slopes before
/// they meet it again, and from afar, where the leaves span several LOD
/// depths (each bisection reverses the LEB's winding, which
/// `terrain.vert` undoes), the image is the one both sides draw
/// (`terrain.cull=0`) and the depth prepass rasterises fewer fragments. The
/// cameras are inside the map: from outside it, a hill the map's edge
/// cuts shows the ground behind it through the cut, not its inside faces.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn terrain_culls_its_hidden_side() {
    use ae_render::terrain::heightmap::generate;
    use ae_render::thread::Headless;
    let gpu = gpu();
    let source = source(generate(513, 513, 7), 8.0, 400.0, None);
    let (w, h) = (320, 200);
    let render = |cull: bool,
                  at: glam::Vec2,
                  yaw: f32,
                  pitch: f32,
                  distance: f32|
     -> (Vec<u8>, ae_render::executor::PassStatistics) {
        let mut app = App::new(source.clone());
        app.settings = format!("terrain.cull={}\n", u8::from(cull));
        {
            let view = app.view();
            let mut view = view.lock().unwrap();
            view.camera.target = at;
            view.camera.yaw = yaw;
            view.camera.pitch = pitch;
            view.camera.distance = distance;
        }
        let config = ExecutorConfig {
            profile: true,
            ..config()
        };
        let mut run = Headless::new(&gpu, &mut app, target(w, h), config).unwrap();
        run.frames(&mut app, 24).unwrap();
        run.wait().unwrap();
        let names = run.stats().pass_names;
        let statistics = run.pass_statistics();
        assert!(!statistics.is_empty(), "the device has pipelineStatisticsQuery");
        // The ground is rasterised by the depth prepass (the shading after
        // it runs only where the ground shows).
        let prepass = names
            .iter()
            .position(|n| n == "depth prepass")
            .expect("the depth prepass");
        let pixels = app.readback().unwrap();
        RenderApp::destroy(&mut app, &gpu);
        (pixels, statistics[prepass])
    };
    // Low over the hills (rays cross ridges and come down behind them)
    // and over the whole map from inside it, its LOD from the deepest
    // leaves at the camera to shallow ones at the rim.
    let views = [
        ("hills west", glam::Vec2::new(600.0, 2052.0), 1.57, 0.12, 500.0),
        ("hills south-west", glam::Vec2::new(800.0, 800.0), 0.8, 0.1, 400.0),
        ("the map", glam::Vec2::new(2052.0, 2052.0), 0.0, 0.5, 1800.0),
    ];
    for (view, at, yaw, pitch, distance) in views {
        let (both, both_stats) = render(false, at, yaw, pitch, distance);
        let (culled, culled_stats) = render(true, at, yaw, pitch, distance);
        let name = view.replace(' ', "_");
        capture(&format!("terrain_culls_{name}_both"), &both, w, h);
        capture(&format!("terrain_culls_{name}_culled"), &culled, w, h);
        let differ = both.chunks(4).zip(culled.chunks(4)).filter(|(a, b)| a != b).count();
        let worst = both.iter().zip(&culled).map(|(a, b)| a.abs_diff(*b)).max().unwrap_or(0);
        let (f0, f1) = (both_stats.fragment_invocations, culled_stats.fragment_invocations);
        eprintln!("{view}: fragments {f0} both sides, {f1} culled; {differ} pixels differ, by {worst} at most");
        assert!(f1 < f0, "{view}: culling shades fewer fragments ({f1} against {f0})");
        assert!(
            worst <= 1,
            "{view}: the culled image is the both-sides one ({differ} pixels, by {worst})"
        );
    }
    assert_clean(&gpu);
}

/// The terrain's checkerboard (`terrain.rate`, the module's
/// `visibility.rs`): the shading runs on about half the terrain pixels, the
/// fill rebuilds the rest close to full rate, and with a threshold near 0
/// the re-shade shades nearly every rebuilt pixel as full rate does.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn terrain_checkerboard_shades_half_and_rebuilds_the_rest() {
    use ae_render::terrain::heightmap::generate;
    use ae_render::thread::Headless;
    let gpu = gpu();
    let source = source(generate(513, 513, 7), 8.0, 400.0, None);
    // An odd size: the last column's and row's quads are partly off it.
    let (w, h) = (321, 201);
    let render = |settings: &str| -> (Vec<u8>, u64, bool) {
        let mut app = App::new(source.clone());
        app.settings = format!("tone.grade=0\n{settings}");
        {
            let view = app.view();
            let mut view = view.lock().unwrap();
            view.camera.target = glam::Vec2::new(600.0, 2052.0);
            view.camera.yaw = 1.57;
            view.camera.pitch = 0.5;
            // Close: at this size farther away the leaves get so small
            // that with MSAA most pixels hold more than one (an edge,
            // never dropped).
            view.camera.distance = 80.0;
        }
        let config = ExecutorConfig {
            profile: true,
            ..config()
        };
        let mut run = Headless::new(&gpu, &mut app, target(w, h), config).unwrap();
        run.frames(&mut app, 24).unwrap();
        run.wait().unwrap();
        let names = run.stats().pass_names;
        let statistics = run.pass_statistics();
        assert!(!statistics.is_empty(), "the device has pipelineStatisticsQuery");
        let terrain = names
            .iter()
            .position(|n| n == "terrain")
            .expect("the terrain's shading");
        let fill = names.iter().any(|n| n == "terrain rate fill");
        let pixels = app.readback().unwrap();
        RenderApp::destroy(&mut app, &gpu);
        (pixels, statistics[terrain].compute_invocations, fill)
    };
    let compare = |a: &[u8], b: &[u8]| {
        let d: Vec<u8> = a
            .chunks(4)
            .zip(b.chunks(4))
            .map(|(p, q)| (0..3).map(|c| p[c].abs_diff(q[c])).max().unwrap())
            .collect();
        let over = |t: u8| d.iter().filter(|&&x| x > t).count();
        (
            over(1),
            over(8),
            d.iter().map(|&x| u64::from(x)).sum::<u64>() as f64 / d.len() as f64,
        )
    };
    let total = (w * h) as usize;
    for msaa in [1, 4] {
        let (full, full_shaded, full_fill) = render(&format!("msaa={msaa}\nterrain.rate=0\n"));
        let (half, half_shaded, half_fill) = render(&format!("msaa={msaa}\n"));
        let (exact, _, _) = render(&format!("msaa={msaa}\nterrain.rate.contrast=0.000001\n"));
        capture(&format!("terrain_checkerboard_{msaa}_full"), &full, w, h);
        capture(&format!("terrain_checkerboard_{msaa}_half"), &half, w, h);
        capture(&format!("terrain_checkerboard_{msaa}_exact"), &exact, w, h);
        let (h1, h8, mean) = compare(&full, &half);
        let (e1, e8, _) = compare(&full, &exact);
        eprintln!(
            "msaa {msaa}: shaded {half_shaded} of {full_shaded}; rebuilt: {h1} pixels off by more than 1, \
             {h8} by more than 8, mean {mean:.3}; re-shaded: {e1} by more than 1, {e8} by more than 8 of {total}"
        );
        assert!(
            !full_fill && half_fill,
            "msaa {msaa}: the fill runs with the checkerboard only"
        );
        // Half of the single-surface quads' pixels; MSAA's edges (pixels
        // with more than one leaf) are all shaded, many at this size.
        assert!(
            (half_shaded as f64) < 0.7 * full_shaded as f64,
            "msaa {msaa}: the checkerboard skips a good part ({half_shaded} of {full_shaded} shaded)"
        );
        assert!(h1 > 0, "msaa {msaa}: the rebuilt pixels are estimates");
        assert!(
            h8 < total / 50 && mean < 1.0,
            "msaa {msaa}: the rebuild stays close to full rate ({h8} pixels off by more than 8, mean {mean})"
        );
        assert!(
            e8 < total / 1000,
            "msaa {msaa}: re-shaded pixels are full rate's ({e8} off by more than 8)"
        );
    }
    assert_clean(&gpu);
}

/// The render world's components the module reads, as Skirmish's sim
/// declares them (`Position`, `Orientation` and their previous ticks'.
/// `Body`, `Team`, `Look`, `Ghost`, `Dive`).
fn unit_components() -> Vec<ae_store::render::RenderComponent> {
    let c = |name: &str, size: u32| ae_store::render::RenderComponent {
        name: name.into(),
        id: ae_abi::name_id(name),
        size,
        align: 4,
    };
    vec![
        c("Position", 8),
        c("Position.prev", 8),
        c("Orientation", 16),
        c("Orientation.prev", 16),
        c("Body", 12),
        c("Team", 4),
        c("Look", 4),
        c("Ghost", 4),
        c("Dive", 8),
    ]
}

/// A test's instance rows (the module's attribute columns, view states
/// included) as the rows of a render world for observer 0, which the
/// module turns back into the same instance rows: row `r` is entity
/// `r + 1`; its view state and class (`looks` own looks: a seen row or a
/// ghost is drawn with look `class - looks`) give its team, `Look` and
/// `Ghost`; `water` is its `Dive.depth`. A blip has none of its values but
/// its position and team: the module draws it in the blip class
/// (`2 * looks`) at the blip radius, whatever the test's row says. Panics
/// on a row the module cannot draw from R (a pose).
fn write_units(
    w: &mut ae_store::render::Writer,
    stamp: ae_store::render::Stamp,
    columns: &[Vec<u32>; ATTRIBUTE_COUNT],
    looks: u32,
) {
    use ae_render::units::{ATTR_CLASS, ATTR_PREV_ROT_X, ATTR_RADIUS, ATTR_ROT_X, NO_POSE};
    use ae_store::ComponentId;
    let columns = at_rest(columns.clone());
    let id = |name: &str| ComponentId(ae_abi::name_id(name));
    let f32s = |words: &[u32]| -> Vec<u8> { words.iter().flat_map(|w| w.to_le_bytes()).collect() };
    let mut frame = w.begin();
    // Row `r` of every column (the attributes are columns, not rows).
    #[allow(clippy::needless_range_loop)]
    for r in 0..columns[0].len() {
        let word = |a: usize| columns[a][r];
        let (view, class) = (word(ATTR_VIEW), word(ATTR_CLASS));
        assert_eq!(word(ATTR_POSE), NO_POSE, "row {r}: the tests pose no unit");
        let pos = f32s(&[word(0), word(1)]);
        let prev = f32s(&[word(2), word(3)]);
        let rot = f32s(&(0..4).map(|k| word(ATTR_ROT_X + k)).collect::<Vec<_>>());
        let prev_rot = f32s(&(0..4).map(|k| word(ATTR_PREV_ROT_X + k)).collect::<Vec<_>>());
        let body = f32s(&[0, 0, word(ATTR_RADIUS)]);
        let team = (if view == 0 { 0u32 } else { 1 }).to_le_bytes();
        let look = match view {
            0 => Some(class),
            1 | 3 => Some(
                class
                    .checked_sub(looks)
                    .unwrap_or_else(|| panic!("row {r}: a seen class ({class}) comes after the {looks} own looks")),
            ),
            _ => None,
        }
        .map(u32::to_le_bytes);
        let dive = f32s(&[word(ATTR_WATER), 0]);
        let mut values: Vec<(ComponentId, &[u8])> = vec![
            (id("Position"), &pos),
            (id("Position.prev"), &prev),
            (id("Team"), &team),
        ];
        if let Some(look) = &look {
            values.extend([
                (id("Look"), &look[..]),
                (id("Body"), &body[..]),
                (id("Orientation"), &rot[..]),
                (id("Orientation.prev"), &prev_rot[..]),
            ]);
        }
        if view == 3 {
            values.push((id("Ghost"), &[0; 4]));
        }
        if word(ATTR_WATER) != 0 {
            values.push((id("Dive"), &dive));
        }
        frame.push(r as u64 + 1, &values).expect("a test row");
    }
    frame.publish_stamp(stamp);
}

/// A render world link whose every world gets `columns` (tick `tick`, no
/// interpolation), [`write_units`].
fn unit_world(tick: u64, columns: [Vec<u32>; ATTRIBUTE_COUNT], looks: u32) -> Arc<ae_render::units::RenderLink> {
    Arc::new(
        ae_render::units::RenderLink::new(unit_components()).with_frame(move |w| {
            let stamp = ae_store::render::Stamp {
                tick,
                published: Instant::now(),
                period: Duration::ZERO,
                observer: 0,
            };
            write_units(w, stamp, &columns, looks);
        }),
    )
}

/// Publish `columns` into the module's world now (a test that changes its
/// units between frames), published at `published` over `period`.
fn publish_units(
    link: &ae_render::units::RenderLink,
    tick: u64,
    columns: &[Vec<u32>; ATTRIBUTE_COUNT],
    looks: u32,
    published: Instant,
    period: Duration,
) {
    let stamp = ae_store::render::Stamp {
        tick,
        published,
        period,
        observer: 0,
    };
    link.write(|w| write_units(w, stamp, columns, looks))
        .expect("the module's render world");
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
    use ae_render::terrain::info::VisionGrid;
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
            radar: vec![0; grid.words()],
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
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::terrain::info::{TerrainInfo, VisionGrid};
    use ae_render::terrain::view::{TerrainSource, VisionFeed, VisionFrame, lod_view};
    use ae_render::thread::{TargetInfo, run_headless};
    use ae_render::units::{UnitClass, UnitsSetup};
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
    let info = TerrainInfo::new(&heightmap, 8.0, 100.0, 0.0, Some(60.0));
    let source = Arc::new(TerrainSource::corners(heightmap, info));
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
        let feed = unit_world(1, at_rest(columns), 0);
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
            still: Vec::new(),
            world: feed,
            looks: 0,
            posed: Vec::new(),
            capacity: 16,
            tick_hz: 30,
            classes,
            min_pixels: 6.0,
            models: Vec::new(),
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
                radar: vec![0; grid.words()],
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

    // Within one code: the ground's shader with the water is another build of
    // it, and its rounding may differ.
    let worst = land
        .iter()
        .flat_map(|&i| (i..i + 3).map(|c| fogged_plain[c].abs_diff(fogged[c])))
        .max();
    assert!(
        worst <= Some(1),
        "land in sight: unchanged by the water, worst {worst:?}"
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
    use ae_render::terrain::heightmap::Heightmap;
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
    let info = TerrainInfo::new(&heightmap, cell, scale, 0.0, Some(water));
    let source = Arc::new(TerrainSource::corners(heightmap, info));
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

/// What the module's sound sink was sent: each batch, the paths asked for
/// (every one ready, 0.5 s long) and each `end_all`'s fade.
#[derive(Default)]
struct SoundLog {
    paths: Vec<String>,
    playlists: Vec<ae_render_abi::module::audio::Playlist>,
    batches: Vec<Vec<ae_render_abi::module::audio::Command>>,
    end_all: Vec<f32>,
}

struct RecordedSound(Arc<Mutex<SoundLog>>);

impl ae_render::module::AudioOut for RecordedSound {
    fn instance(&self) -> Box<dyn ae_render::module::AudioSink> {
        Box::new(RecordedSink(self.0.clone()))
    }
}

struct RecordedSink(Arc<Mutex<SoundLog>>);

impl ae_render::module::AudioSink for RecordedSink {
    fn sound(&self, path: &str) -> u32 {
        let mut log = self.0.lock().unwrap();
        log.paths.push(path.into());
        log.paths.len() as u32 - 1
    }
    fn ready(&self, _: u32) -> u32 {
        1
    }
    fn length(&self, _: u32) -> f32 {
        0.5
    }
    fn playlist(&self, list: &ae_render_abi::module::audio::Playlist) -> u32 {
        let mut log = self.0.lock().unwrap();
        log.playlists.push(list.clone());
        log.playlists.len() as u32 - 1
    }
    fn submit(&mut self, batch: &[ae_render_abi::module::audio::Command]) {
        self.0.lock().unwrap().batches.push(batch.to_vec());
    }
    fn ended(&mut self, _: &mut Vec<u32>) {}
    fn end_all(&mut self, fade: f32) {
        self.0.lock().unwrap().end_all.push(fade);
    }
}

/// The scene's frames reach the module's sound (`sound::frame` in WASM):
/// each frame sends its listener, between the camera's eye and its focus,
/// and the pause pauses the `WORLD` bus and resumes it, once each way. The
/// harness feeds no `fx` records and no moving rows, so no world sound
/// starts here (the host tests in `client/skirmish/src/sound_tests.rs`
/// cover the records' culling and the movement hum's rules;
/// `moving_rows_hum_through_the_scene` its wiring).
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn scene_frames_send_the_listener_and_the_pause_to_the_sound() {
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::thread::Headless;
    use ae_render_abi::module::audio::{BUS_WORLD, Command};

    let gpu = gpu();
    let n = 65usize;
    let heightmap = Heightmap {
        width: n,
        height: n,
        data: vec![0.4; n * n],
    };
    let info = TerrainInfo::new(&heightmap, 16.0, 100.0, 0.0, None);
    let source = Arc::new(TerrainSource::corners(heightmap, info));
    let log = Arc::new(Mutex::new(SoundLog::default()));
    let mut app = App::new(source).with_audio(Arc::new(RecordedSound(log.clone())));
    let mut headless = Headless::new(&gpu, &mut app, target(160, 120), config()).unwrap();
    headless.frames(&mut app, 4).unwrap();
    app.view().lock().unwrap().paused = true;
    headless.frames(&mut app, 3).unwrap();
    app.view().lock().unwrap().paused = false;
    headless.frames(&mut app, 3).unwrap();
    headless.finish().unwrap();
    RenderApp::destroy(&mut app, &gpu);

    let log = log.lock().unwrap();
    let commands: Vec<Command> = log.batches.iter().flatten().copied().collect();
    let listeners: Vec<_> = commands
        .iter()
        .filter_map(|c| match c {
            Command::Listener(l) => Some(*l),
            _ => None,
        })
        .collect();
    println!(
        "sound: {} batches, {} listeners, {} paths asked",
        log.batches.len(),
        listeners.len(),
        log.paths.len()
    );
    assert_eq!(listeners.len(), 10, "one listener a frame");
    for l in &listeners {
        assert!(l.pos.iter().chain(&l.forward).all(|v| v.is_finite()), "{l:?}");
        assert!(l.forward.iter().any(|&v| v != 0.0), "it faces the focus: {l:?}");
    }
    let buses: Vec<(u32, u32)> = commands
        .iter()
        .filter_map(|c| match c {
            Command::Bus(b) => Some((b.bus, b.paused)),
            _ => None,
        })
        .collect();
    assert_eq!(buses, [(BUS_WORLD, 1), (BUS_WORLD, 0)], "paused, then resumed");
    assert!(
        !commands
            .iter()
            .any(|c| matches!(c, Command::Play(p) if p.bus == BUS_WORLD)),
        "no records or movers, no world sounds"
    );
    assert_clean(&gpu);
}

/// The music's wiring in the scene: with no fighting and no match ended it
/// asks once for the calm pool of the set it is told to play (`audio.music`),
/// though the scene is declared again (a resize) and the pause comes and
/// goes. The moods' rules are the host tests'
/// (`client/skirmish/src/music_tests.rs`).
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn the_scene_plays_the_calm_music_of_its_set() {
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::thread::Headless;
    use ae_render_abi::module::audio::Command;

    let gpu = gpu();
    let n = 65usize;
    let heightmap = Heightmap {
        width: n,
        height: n,
        data: vec![0.4; n * n],
    };
    let info = TerrainInfo::new(&heightmap, 16.0, 100.0, 0.0, None);
    let source = Arc::new(TerrainSource::corners(heightmap, info));
    let log = Arc::new(Mutex::new(SoundLog::default()));
    let mut app = App::new(source).with_audio(Arc::new(RecordedSound(log.clone())));
    app.settings = "audio.music=metal/alexander_nakarada\n".into();
    let mut headless = Headless::new(&gpu, &mut app, target(160, 120), config()).unwrap();
    headless.frames(&mut app, 3).unwrap();
    app.view().lock().unwrap().paused = true;
    headless.frames(&mut app, 3).unwrap();
    app.view().lock().unwrap().paused = false;
    headless.frames(&mut app, 3).unwrap();
    headless.finish().unwrap();
    RenderApp::destroy(&mut app, &gpu);

    let log = log.lock().unwrap();
    let calm = (content().list)("audio/music/metal/alexander_nakarada/calm");
    assert!(calm.len() > 1, "{calm:?}");
    let asked: Vec<Vec<&str>> = (log.playlists.iter())
        .map(|l| l.tracks.iter().map(|t| t.path.as_str()).collect())
        .collect();
    assert_eq!(asked, [calm]);
    let music: Vec<u32> = (log.batches.iter().flatten())
        .filter_map(|c| match c {
            Command::Music(m) => Some(m.playlist),
            _ => None,
        })
        .collect();
    assert_eq!(music, [0], "sent once");
    assert_clean(&gpu);
}

/// The movement hum's wiring in the scene (`client/skirmish/src/lib.rs`):
/// a new tick of the feed whose rows move starts a looping `WORLD` voice
/// for a unit near the listener, only for the rows the feed takes (its
/// capacity is 1 here: the second moving row is not drawn and does not
/// hum). When the frames stop (`RenderApp::frames_stopped`, the window
/// minimized) the module's voices fade out over `IDLE_FADE`.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn moving_rows_hum_through_the_scene() {
    use ae_render::module::IDLE_FADE;
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::thread::Headless;
    use ae_render::units::UnitClass;
    use ae_render_abi::module::audio::{BUS_WORLD, Command, LOOP};
    use glam::Vec2;

    let gpu = gpu();
    let n = 65usize;
    let heightmap = Heightmap {
        width: n,
        height: n,
        data: vec![0.4; n * n],
    };
    let info = TerrainInfo::new(&heightmap, 16.0, 100.0, 0.0, None);
    let source = Arc::new(TerrainSource::corners(heightmap, info));
    // (x, y, prev_x, prev_y): two own units moving 4 m a tick, at the
    // camera's focus.
    let units = [(512.0f32, 512.0f32, 508.0f32, 512.0f32), (520.0, 512.0, 516.0, 512.0)];
    let mut columns: [Vec<u32>; ATTRIBUTE_COUNT] = Default::default();
    for &(x, y, px, py) in &units {
        let words = [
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
            0,
        ];
        for (a, word) in words.into_iter().enumerate() {
            columns[a].push(word);
        }
    }
    let setup = UnitsSetup {
        still: Vec::new(),
        world: unit_world(7, columns, 0),
        looks: 0,
        posed: Vec::new(),
        capacity: 1,
        tick_hz: 30,
        classes: vec![UnitClass {
            color: [1.0, 0.02, 0.02],
            gamut: Gamut::Bt709,
            floats: false,
        }],
        min_pixels: 28.0,
        models: Vec::new(),
    };
    let log = Arc::new(Mutex::new(SoundLog::default()));
    let mut app = App::new(source)
        .with_units(setup)
        .with_audio(Arc::new(RecordedSound(log.clone())));
    {
        let view = app.view();
        let mut view = view.lock().unwrap();
        view.camera.target = Vec2::new(512.0, 512.0);
        view.camera.pitch = 1.0;
        view.camera.distance = 60.0;
    }
    let mut headless = Headless::new(&gpu, &mut app, target(160, 120), config()).unwrap();
    headless.frames(&mut app, 4).unwrap();
    headless.wait().unwrap();
    RenderApp::frames_stopped(&mut app);
    headless.finish().unwrap();
    RenderApp::destroy(&mut app, &gpu);

    let log = log.lock().unwrap();
    let hums: Vec<_> = log
        .batches
        .iter()
        .flatten()
        .filter_map(|c| match c {
            Command::Play(p) if p.bus == BUS_WORLD && p.flags & LOOP != 0 => Some(*p),
            _ => None,
        })
        .collect();
    println!("hums: {hums:?}");
    assert_eq!(hums.len(), 1, "one hum: the row past the capacity is not drawn");
    assert!(
        (hums[0].pos[0] - 512.0).abs() < 1.0 && (hums[0].pos[2] - 512.0).abs() < 1.0,
        "the first row's: {:?}",
        hums[0].pos
    );
    assert_eq!(log.end_all, [IDLE_FADE], "the stopped frames end the sounds");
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
    vision: Option<Arc<ae_render::terrain::view::VisionFeed>>,
) -> (Vec<u8>, impl Fn(f32, f32, f32) -> (f32, f32)) {
    tileset_scene_with(gpu, ground, material, tileset, None, weights, distance, vision, "")
}

/// [`tileset_scene`] under the module's `settings`, with the map's own colours.
#[allow(clippy::too_many_arguments)]
fn tileset_scene_with(
    gpu: &Arc<GpuDevice>,
    ground: impl Fn(usize, usize) -> f32,
    material: impl Fn(usize, usize) -> u8,
    tileset: Option<Arc<ae_render::terrain::tileset::Tileset>>,
    tint: Option<Arc<ae_model::ktx::Image>>,
    weights: bool,
    distance: f32,
    vision: Option<Arc<ae_render::terrain::view::VisionFeed>>,
    settings: &'static str,
) -> (Vec<u8>, impl Fn(f32, f32, f32) -> (f32, f32)) {
    use ae_render::terrain::view::{TerrainSource, lod_view};
    use ae_render::thread::{TargetInfo, run_headless};
    use glam::{Vec2, Vec4};
    let cells = (64usize, 64usize);
    let cells = Arc::new(CellArray::new(cells, &ground, material));
    let source = Arc::new(TerrainSource::cells(cells, 8.0, None, None));
    let mut app = App::new(source.clone());
    if let Some(t) = tileset {
        app = app.with_tileset(t);
    }
    app.tint = tint;
    if let Some(v) = vision {
        app = app.with_vision(v);
        // The bit planes as they are: what the callers' brightness is of.
        app.settings += "fog.look=today\n";
    }
    app.settings += settings;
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
/// The HUD's selection reaches the scene inside the one client module: a
/// click the module's UI half takes picks a unit, and its scene half draws
/// that unit lightened halfway to white (the placeholder, after its class
/// colour, and a block model), the others as without a selection.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn the_module_draws_the_units_its_hud_selected() {
    use ae_model::{AlphaMode, Bone, Joint, Material, Model};
    use ae_render::scene::{ClientStep, ModuleUi};
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::{TerrainSource, lod_view};
    use ae_render::thread::{Headless, TargetInfo};
    use ae_render::units::{UnitClass, UnitsSetup};
    use ae_ui::module::Projector;
    use ae_ui::{Event, MouseButton};
    use glam::{Mat4, Vec2, Vec4};

    /// The three own units (entities 1, 2 and 3 in the render world) and
    /// where the UI is told they stand: the first at pixel (50, 50).
    const UNITS: [(f32, f32); 3] = [(560.0, 512.0), (470.0, 440.0), (512.0, 600.0)];
    fn projector() -> Projector {
        Arc::new(|x: f32, y: f32| {
            let i = UNITS.iter().position(|&(ux, uy)| ux == x && uy == y)?;
            Some([[50.0, 50.0], [200.0, 50.0], [200.0, 200.0]][i])
        })
    }

    /// With `click`, clicks on the first unit on its first step; then
    /// leaves the projector for the scene.
    struct Click {
        click: bool,
        done: bool,
    }
    impl ClientStep for Click {
        fn step(&mut self, module: &mut ModuleUi<'_>, _: [u32; 2]) -> Option<Arc<ae_ui::Frame>> {
            if self.click && !std::mem::replace(&mut self.done, true) {
                let button = |down, click| Event::Button {
                    button: MouseButton::Left,
                    down,
                    x: 52.0,
                    y: 49.0,
                    mods: 0,
                    click,
                };
                let commands = module
                    .update(
                        Some(projector()),
                        &[Event::Started, button(true, false), button(false, true)],
                    )
                    .expect("the UI half");
                assert!(
                    commands.contains(&ae_ui::Command::select([1])),
                    "the module picked the first unit: {commands:?}"
                );
            }
            module.set_projector(Some(projector()));
            None
        }
    }

    let gpu = gpu();
    let heightmap = Heightmap {
        width: 129,
        height: 129,
        data: vec![0.5; 129 * 129],
    };
    let info = TerrainInfo::new(&heightmap, 8.0, 100.0, 0.0, None);
    let source = Arc::new(TerrainSource::corners(heightmap, info));
    let red = UnitClass {
        color: [1.0, 0.02, 0.02],
        gamut: ae_render::colorspace::Gamut::Bt709,
        floats: false,
    };
    // A red block: the model of every unit when `models`.
    let identity = Mat4::IDENTITY.to_cols_array();
    let mut block = Model {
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
    block.materials = vec![Material {
        name: "red".into(),
        base_color: [1.0, 0.02, 0.02, 1.0],
        alpha: AlphaMode::Opaque,
        metallic: 0.0,
        roughness: 0.8,
        ..Default::default()
    }];
    model_box(&mut block, [-0.5, 0.0, -0.5], [0.5, 0.6, 0.5], 0);
    block.bounds = ae_model::Bounds {
        min: [-0.5, 0.0, -0.5],
        max: [0.5, 0.6, 0.5],
    };
    block.merge_primitives();
    block.validate().unwrap();
    let block = Arc::new(block);

    let units = UNITS;
    let mut columns: [Vec<u32>; ATTRIBUTE_COUNT] = Default::default();
    for &(x, y) in &units {
        let words = [x, y, x, y, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 20.0].map(f32::to_bits);
        for (a, word) in words.into_iter().chain([0]).enumerate() {
            columns[a].push(word);
        }
    }
    let extent = vk::Extent2D {
        width: 320,
        height: 240,
    };
    let mut camera = None;
    // Each unit's pixel, block models or the placeholder, with the first selected or not.
    let mut render = |models: bool, click: bool| -> Vec<[i32; 3]> {
        let feed = unit_world(7, at_rest(columns.clone()), 0);
        let setup = UnitsSetup {
            still: Vec::new(),
            world: feed,
            looks: 0,
            posed: Vec::new(),
            capacity: 64,
            tick_hz: 30,
            classes: vec![red],
            min_pixels: 28.0,
            models: if models { vec![Some(block.clone())] } else { Vec::new() },
        };
        let mut app = App::new(source.clone()).with_units(setup).with_step(Box::new(move || {
            Ok(Box::new(Click { click, done: false }) as Box<dyn ClientStep>)
        }));
        {
            let view = app.view();
            let mut view = view.lock().unwrap();
            view.camera.target = Vec2::new(512.0, 512.0);
            view.camera.pitch = 1.4;
            view.camera.distance = 700.0;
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
        let mut run = Headless::new(&gpu, &mut app, target, config).unwrap();
        run.frames(&mut app, 8).unwrap();
        run.wait().unwrap();
        let pixels = app.readback().unwrap();
        run.finish().unwrap();
        ae_render::thread::RenderApp::destroy(&mut app, &gpu);
        if let Ok(dir) = std::env::var("AE_TEST_CAPTURE_DIR") {
            let mut ppm = format!("P6\n{} {}\n255\n", extent.width, extent.height).into_bytes();
            ppm.extend(pixels.chunks(4).flat_map(|p| [p[0], p[1], p[2]]));
            let name = format!("selected-{}{}.ppm", models as u8, click as u8);
            std::fs::write(std::path::Path::new(&dir).join(name), ppm).unwrap();
        }
        let view_proj = lod_view(&source, camera.as_ref().unwrap(), extent.width, extent.height).view_proj;
        units
            .iter()
            .map(|&(x, y)| {
                let clip = view_proj * Vec4::new(x, 52.0, y, 1.0);
                let (u, v) = (
                    (clip.x / clip.w * 0.5 + 0.5) * extent.width as f32,
                    (clip.y / clip.w * 0.5 + 0.5) * extent.height as f32,
                );
                let i = (v as usize * extent.width as usize + u as usize) * 4;
                [pixels[i], pixels[i + 1], pixels[i + 2]].map(i32::from)
            })
            .collect()
    };
    for models in [false, true] {
        let (plain, selected) = (render(models, false), render(models, true));
        let what = if models { "model" } else { "placeholder" };
        let [r, g, b] = plain[0];
        assert!(r > 2 * g && r > 2 * b, "an unselected {what} is red: {r} {g} {b}");
        let [r, g, b] = selected[0];
        assert!(
            r > 100 && g > plain[0][1] + 40 && b > plain[0][2] + 40,
            "the selected {what} is lighter: {:?} -> {:?}",
            plain[0],
            selected[0]
        );
        assert_eq!(selected[1..], plain[1..], "the other {what}s are drawn as before");
    }
    assert_clean(&gpu);
}

/// A setting the player changes in a match (`Event::Configured`) draws what a
/// scene declared with it does, and that is another picture. The tick stands
/// still, as it does behind the menu of a paused match.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn a_setting_changed_in_a_match_draws_as_one_it_began_with() {
    use ae_render::decals::{DecalAtlas, LayerMaterial, colour_texel, surface_texel};
    use ae_render::scene::{ClientStep, ModuleUi};
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::terrain::info::VisionGrid;
    use ae_render::terrain::view::{VisionFeed, VisionFrame};
    use ae_render::units::{UnitClass, UnitsSetup};
    use ae_ui::Event;
    use glam::Vec2;

    /// Gives the settings on its fourth step.
    struct Chosen {
        steps: u32,
        events: Vec<Event>,
    }
    impl ClientStep for Chosen {
        fn step(&mut self, module: &mut ModuleUi<'_>, _: [u32; 2]) -> Option<Arc<ae_ui::Frame>> {
            self.steps += 1;
            if self.steps == 4 {
                module.update(None, &self.events).expect("the UI half");
            }
            None
        }
    }

    let gpu = gpu();
    // A shore: the west is under the water.
    let n = 129;
    let heights = Heightmap {
        width: n,
        height: n,
        data: (0..n * n).map(|i| 0.2 + 0.6 * (i % n) as f32 / n as f32).collect(),
    };
    let map = source(heights, 8.0, 100.0, Some(45.0));
    let grid = VisionGrid {
        width: 32,
        height: 32,
        cell_size: 32.0,
    };
    let half = |from: u32| {
        let mut words = vec![0u64; grid.words()];
        for y in 0..grid.height {
            words[y as usize * grid.stride()] = u64::from(u32::MAX << from);
        }
        words
    };
    let red = UnitClass {
        color: [1.0, 0.02, 0.02],
        gamut: Gamut::Bt709,
        floats: false,
    };
    // Scouts, three of them close enough to share an icon.
    let places = [
        (700.0, 512.0),
        (712.0, 520.0),
        (690.0, 530.0),
        (860.0, 400.0),
        (620.0, 650.0),
    ];
    let mut columns: [Vec<u32>; ATTRIBUTE_COUNT] = Default::default();
    for (x, y) in places {
        let words = [x, y, x, y, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 8.0].map(f32::to_bits);
        for (a, word) in words.into_iter().chain([1]).enumerate() {
            columns[a].push(word);
        }
    }
    // A plate of smooth metal, which reflects the sky.
    let (size, texels) = (16, 256);
    let atlas = Arc::new(DecalAtlas {
        size,
        colour: vec![vec![colour_texel([0.8, 0.8, 0.8, 1.0]); texels]],
        surface: vec![vec![surface_texel([0.0, 0.0, 1.0], 0.15, 0.0); texels]],
        height_layers: Vec::new(),
        materials: vec![LayerMaterial { metallic: 1.0 }],
    });
    let render = |far: bool, auto: bool, declared: &str, chosen: &[(&str, &str)]| -> Vec<u8> {
        let vision = Arc::new(VisionFeed::new(grid));
        vision.publish(Arc::new(VisionFrame {
            tick: 1,
            los: half(14),
            explored: half(8),
            radar: vec![0; grid.words()],
        }));
        let setup = UnitsSetup {
            still: Vec::new(),
            world: unit_world(7, at_rest(columns.clone()), 2),
            looks: 2,
            posed: Vec::new(),
            capacity: 64,
            tick_hz: 30,
            classes: vec![red; 4],
            min_pixels: 0.0,
            models: Vec::new(),
        };
        let mut events = vec![Event::Started];
        events.extend(chosen.iter().map(|&(setting, value)| Event::Configured {
            setting: setting.into(),
            value: value.into(),
        }));
        let plate = Arc::new(DecalFeed::default());
        plate.place_all(&[Decal::permanent([640.0, 480.0], [60.0, 60.0], 0.0, 0)]);
        let mut app = App::new(map.clone())
            .with_decals(DecalsSetup {
                atlas: Some(atlas.clone()),
                ..DecalsSetup::new(plate, 8)
            })
            .with_units(setup)
            .with_water()
            .with_vision(vision)
            .with_tone(ToneParams {
                auto,
                ..Default::default()
            })
            .with_step(Box::new(move || {
                Ok(Box::new(Chosen { steps: 0, events }) as Box<dyn ClientStep>)
            }));
        // (The first line of a key counts.)
        app.settings += declared;
        app.settings += "clouds.cover=0.6\nclouds.wind=0\n";
        {
            let view = app.view();
            let mut view = view.lock().unwrap();
            view.fog = false;
            view.camera.target = Vec2::new(640.0, 512.0);
            (view.camera.pitch, view.camera.distance) = if far { (1.1, 2600.0) } else { (0.35, 420.0) };
        }
        // The icons' groups, the fog's edge and the exposure settle.
        let frames = if auto { 240 } else { 60 };
        ae_render::thread::run_headless(&gpu, &mut app, target(320, 240), frames, config()).unwrap();
        let pixels = app.readback().unwrap();
        RenderApp::destroy(&mut app, &gpu);
        pixels
    };
    let apart = |a: &[u8], b: &[u8]| {
        let sum: u64 = a.iter().zip(b).map(|(a, b)| u64::from(a.abs_diff(*b))).sum();
        sum as f64 / a.len() as f64
    };
    // Far off or near, with automatic exposure or not, what it begins with, and
    // what is chosen.
    type Case<'a> = (bool, bool, &'a str, &'a [(&'a str, &'a str)]);
    let cases: [Case; 14] = [
        (true, false, "", &[("edges", "0")]),
        (false, false, "", &[("fog.look", "b")]),
        (false, false, "fog.look=today\n", &[("fog.look", "d")]),
        (false, false, "", &[("tone.grade", "0")]),
        (false, true, "", &[("tone.compensation", "1.5")]),
        (false, false, "sky.reflection=0\n", &[("sky.reflection", "1")]),
        // A clear sky is baked once.
        (
            false,
            false,
            "clouds.cover=0\nsky.reflection=0\n",
            &[("sky.reflection", "1")],
        ),
        (false, false, "", &[("clouds.shadow", "1")]),
        (false, false, "", &[("clouds.height", "3000")]),
        (true, false, "icons.size=32\n", &[("icons", "0")]),
        (true, false, "icons=0\nicons.size=32\n", &[("icons", "1")]),
        (true, false, "icons.size=32\n", &[("icons.size", "40")]),
        (true, false, "icons.size=32\n", &[("icons.group", "0")]),
        (
            true,
            false,
            "icons.size=32\n",
            &[("icons.fade_end", "0.05"), ("icons.fade_start", "0.05")],
        ),
    ];
    let mut wrong = Vec::new();
    let mut begun = std::collections::BTreeMap::new();
    for (far, auto, began, chosen) in cases {
        let declared: String = chosen.iter().map(|(k, v)| format!("{k}={v}\n")).collect();
        let want = render(far, auto, &(declared + began), &[]);
        let before = (begun.entry((far, auto, began))).or_insert_with(|| render(far, auto, began, &[]));
        let got = render(far, auto, began, chosen);
        let (off, change) = (apart(&got, &want), apart(before, &want));
        println!("{chosen:?}: {off:.4} from one declared so, which is {change:.4} from before");
        if off > 0.05 * change || change < 0.005 {
            wrong.push((chosen, off, change));
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
    assert_clean(&gpu);
}

/// The module's order input reaches its scene: with a unit selected, a
/// right-drag across the ground draws the line being drawn (a move's green)
/// over the scene, and nothing is drawn there without the drag.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn the_module_draws_the_line_its_hud_draws() {
    use ae_render::scene::{ClientStep, ModuleUi};
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::{TerrainSource, lod_view};
    use ae_render::thread::{Headless, TargetInfo};
    use ae_render::units::{UnitClass, UnitsSetup};
    use ae_ui::module::{Grounder, Projector};
    use ae_ui::{Event, MouseButton};
    use glam::{Vec2, Vec4};

    /// The own unit (entity 1) the UI sees at pixel (50, 50).
    const UNIT: (f32, f32) = (560.0, 512.0);
    /// The line's ends on the ground, and the pixels the UI is told they
    /// are under.
    const FROM: [f32; 2] = [440.0, 560.0];
    const TO: [f32; 2] = [600.0, 560.0];
    fn projector() -> Projector {
        Arc::new(|x: f32, y: f32| ((x, y) == UNIT).then_some([50.0, 50.0]))
    }
    fn grounder() -> Grounder {
        // Pixel x 100..260 along the line, at its height.
        Arc::new(|x: f32, _| {
            let t = ((x - 100.0) / 160.0).clamp(0.0, 1.0);
            Some([FROM[0] + (TO[0] - FROM[0]) * t, 50.0, FROM[1] + (TO[1] - FROM[1]) * t])
        })
    }

    /// Selects the unit, then (with `drag`) presses the right button at
    /// pixel (100, 120) and moves to (260, 120) without letting go.
    struct Drag {
        drag: bool,
        done: bool,
    }
    impl ClientStep for Drag {
        fn step(&mut self, module: &mut ModuleUi<'_>, _: [u32; 2]) -> Option<Arc<ae_ui::Frame>> {
            module.set_projector(Some(projector()));
            module.set_grounder(Some(grounder()));
            if !std::mem::replace(&mut self.done, true) {
                let button = |button, down, x, click| Event::Button {
                    button,
                    down,
                    x,
                    y: if button == MouseButton::Left { 50.0 } else { 120.0 },
                    mods: 0,
                    click,
                };
                let mut events = vec![
                    Event::Started,
                    button(MouseButton::Left, true, 50.0, false),
                    button(MouseButton::Left, false, 50.0, true),
                ];
                if self.drag {
                    events.push(button(MouseButton::Right, true, 100.0, false));
                    events.extend((1..=16).map(|k| Event::Pointer {
                        x: 100.0 + 10.0 * k as f32,
                        y: 120.0,
                        over_ui: false,
                        mods: 0,
                    }));
                }
                let commands = module.update(Some(projector()), &events).expect("the UI half");
                assert!(
                    commands.contains(&ae_ui::Command::select([1])),
                    "the module picked the unit: {commands:?}"
                );
            }
            None
        }
    }

    let gpu = gpu();
    let heightmap = Heightmap {
        width: 129,
        height: 129,
        data: vec![0.5; 129 * 129],
    };
    let info = TerrainInfo::new(&heightmap, 8.0, 100.0, 0.0, None);
    let source = Arc::new(TerrainSource::corners(heightmap, info));
    let red = UnitClass {
        color: [1.0, 0.02, 0.02],
        gamut: ae_render::colorspace::Gamut::Bt709,
        floats: false,
    };
    let mut columns: [Vec<u32>; ATTRIBUTE_COUNT] = Default::default();
    let (x, y) = UNIT;
    let words = [x, y, x, y, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 20.0].map(f32::to_bits);
    for (a, word) in words.into_iter().chain([0]).enumerate() {
        columns[a].push(word);
    }
    let extent = vk::Extent2D {
        width: 320,
        height: 240,
    };
    let mut camera = None;
    // The pixel at the middle of the line, with the drag or without.
    let mut render = |drag: bool| -> [i32; 3] {
        let setup = UnitsSetup {
            still: Vec::new(),
            world: unit_world(7, at_rest(columns.clone()), 0),
            looks: 0,
            posed: Vec::new(),
            capacity: 64,
            tick_hz: 30,
            classes: vec![red],
            min_pixels: 28.0,
            models: Vec::new(),
        };
        let mut app = App::new(source.clone()).with_units(setup).with_step(Box::new(move || {
            Ok(Box::new(Drag { drag, done: false }) as Box<dyn ClientStep>)
        }));
        {
            let view = app.view();
            let mut view = view.lock().unwrap();
            view.camera.target = Vec2::new(512.0, 512.0);
            view.camera.pitch = 1.4;
            view.camera.distance = 700.0;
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
        let mut run = Headless::new(&gpu, &mut app, target, config).unwrap();
        run.frames(&mut app, 8).unwrap();
        run.wait().unwrap();
        let pixels = app.readback().unwrap();
        run.finish().unwrap();
        ae_render::thread::RenderApp::destroy(&mut app, &gpu);
        if let Ok(dir) = std::env::var("AE_TEST_CAPTURE_DIR") {
            let mut ppm = format!("P6\n{} {}\n255\n", extent.width, extent.height).into_bytes();
            ppm.extend(pixels.chunks(4).flat_map(|p| [p[0], p[1], p[2]]));
            let name = format!("orders-drawn-{}.ppm", drag as u8);
            std::fs::write(std::path::Path::new(&dir).join(name), ppm).unwrap();
        }
        let view_proj = lod_view(&source, camera.as_ref().unwrap(), extent.width, extent.height).view_proj;
        let mid = [(FROM[0] + TO[0]) / 2.0, (FROM[1] + TO[1]) / 2.0];
        let clip = view_proj * Vec4::new(mid[0], 51.0, mid[1], 1.0);
        let (u, v) = (
            (clip.x / clip.w * 0.5 + 0.5) * extent.width as f32,
            (clip.y / clip.w * 0.5 + 0.5) * extent.height as f32,
        );
        let i = (v as usize * extent.width as usize + u as usize) * 4;
        [pixels[i], pixels[i + 1], pixels[i + 2]].map(i32::from)
    };
    let (plain, drawn) = (render(false), render(true));
    let [r, g, b] = drawn;
    assert!(
        g > r + 40 && g > b + 40 && g > plain[1] + 40,
        "the line is a move's green over the ground: {plain:?} -> {drawn:?}"
    );
    assert_clean(&gpu);
}

#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn units_render_over_terrain() {
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::{TerrainSource, lod_view};
    use ae_render::thread::{Headless, TargetInfo};
    use ae_render::units::{ATTR_PREV_ROT_X, ATTR_PREV_X, ATTR_RADIUS, ATTR_ROT_X, ATTR_X, UnitClass, UnitsSetup};
    use glam::{Vec2, Vec4};
    use std::time::{Duration, Instant};

    let gpu = gpu();
    // Flat ground at 50 with water at 60 (class 1 floats on it).
    let heightmap = Heightmap {
        width: 129,
        height: 129,
        data: vec![0.5; 129 * 129],
    };
    let info = TerrainInfo::new(&heightmap, 8.0, 100.0, 0.0, Some(60.0));
    let source = Arc::new(TerrainSource::corners(heightmap, info));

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
    let columns = at_rest(columns);
    let feed = unit_world(7, columns.clone(), 0);
    let publish = |tick, columns: [Vec<u32>; ATTRIBUTE_COUNT], published, tick_seconds: f32| {
        publish_units(
            &feed,
            tick,
            &columns,
            0,
            published,
            Duration::from_secs_f32(tick_seconds),
        )
    };
    let setup = UnitsSetup {
        still: Vec::new(),
        world: feed.clone(),
        looks: 0,
        posed: Vec::new(),
        capacity: 64,
        tick_hz: 30,
        classes,
        min_pixels: 28.0,
        models: Vec::new(),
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
    // The module writes the rows only after they change, once into each
    // `Upload` copy: the next frame (the other copy) draws the same.
    run.frames(&mut app, 1).unwrap();
    run.wait().unwrap();
    assert!(
        app.readback().unwrap() == pixels,
        "the next frame, from the other upload copy, draws the same"
    );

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

/// The beams that are on are drawn from the render world's `BeamLine` rows:
/// bright along their line, between the last tick's ends and this one's, and
/// nowhere else; not through the ground.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn beams_glow_along_their_lines() {
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::{TerrainSource, lod_view};
    use ae_render::thread::Headless;
    use ae_render::units::{UnitClass, UnitsSetup};
    use ae_store::ComponentId;
    use glam::{Vec2, Vec4};

    let gpu = gpu();
    // Flat ground at 50.
    let heightmap = Heightmap {
        width: 129,
        height: 129,
        data: vec![0.5; 129 * 129],
    };
    let info = TerrainInfo::new(&heightmap, 8.0, 100.0, 0.0, None);
    let source = Arc::new(TerrainSource::corners(heightmap, info));
    let mut components = unit_components();
    for name in ["BeamLine", "BeamLine.prev"] {
        components.push(ae_store::render::RenderComponent {
            name: name.into(),
            id: ae_abi::name_id(name),
            size: 24,
            align: 4,
        });
    }
    // Two beams along x, a tick ago and now: one 5 m over the ground that
    // moved from z 440 to 480, one 5 m under it at z 560.
    let line = |y: f32, z: f32| -> Vec<u8> {
        [430.0, y, z, 590.0, y, z]
            .iter()
            .flat_map(|v: &f32| v.to_le_bytes())
            .collect()
    };
    let beams = [
        (line(55.0, 440.0), line(55.0, 480.0)),
        (line(45.0, 560.0), line(45.0, 560.0)),
    ];
    let render = |beams: Vec<(Vec<u8>, Vec<u8>)>, smoke: Option<(f32, bool, bool)>| -> (Vec<u8>, glam::Mat4) {
        let link = ae_render::units::RenderLink::new(components.clone()).with_frame(move |w| {
            let mut frame = w.begin();
            for (k, (prev, now)) in beams.iter().enumerate() {
                let id = |name: &str| ComponentId(ae_abi::name_id(name));
                frame
                    .push(
                        k as u64 + 1,
                        &[(id("BeamLine"), &now[..]), (id("BeamLine.prev"), &prev[..])],
                    )
                    .expect("a beam's row");
            }
            // Half way through its tick for as long as the test runs.
            frame.publish_stamp(ae_store::render::Stamp {
                tick: 7,
                published: Instant::now() - Duration::from_secs(1800),
                period: Duration::from_secs(3600),
                observer: 0,
            });
        });
        let mut app = App::new(source.clone()).with_units(UnitsSetup {
            still: Vec::new(),
            world: Arc::new(link),
            looks: 0,
            posed: Vec::new(),
            capacity: 64,
            tick_hz: 30,
            classes: vec![UnitClass {
                color: [1.0; 3],
                gamut: ae_render::colorspace::Gamut::Bt709,
                floats: false,
            }],
            min_pixels: 28.0,
            models: Vec::new(),
        });
        let camera = {
            let view = app.view();
            let mut view = view.lock().unwrap();
            view.camera.target = Vec2::new(512.0, 512.0);
            view.camera.pitch = 1.4;
            view.camera.distance = 300.0;
            view.fog = false;
            view.camera
        };
        if let Some((offset, checker, quad)) = smoke {
            let at = glam::Vec3::new(512.0, 90.0, 460.0);
            let toward_eye = (camera.eye(|_| 50.0) - at).normalize();
            let burst = Burst {
                pos: (at + offset * toward_eye).to_array(),
                ground: false,
                effect: 0,
                count: 32,
                scale: 1.0,
                seed: 17,
            };
            let black = EffectDef {
                gamut: ae_render::colorspace::Gamut::Bt709,
                color_start: [0.0, 0.0, 0.0, 1.0],
                color_end: [0.0, 0.0, 0.0, 1.0],
                size: [12.0; 2],
                life: [100.0; 2],
                speed: [0.0; 2],
                up: 0.0,
                spread: 0.0,
                gravity: 0.0,
                drag: 0.0,
                emissive: false,
                emission: [0.0; 2],
                cover: 0.0,
                fade_in: 0.0,
                shape: Default::default(),
                picture: 0,
                versions: 1,
                facing: effects::Facing::Any,
                spin: [0.0; 2],
                size_vary: None,
                bright_vary: None,
                heat: 0.0,
                wear: 0.0,
                relief: 0.0,
                flames: 0.0,
                flame_size: 0.4,
                flame_rise: 0.0,
                flame_fine: 0.0,
                flames_stay: false,
                flames_thrown: false,
                curves: Default::default(),
                light: None,
            };
            app.settings += &format!(
                "particles.checkerboard={}\nparticles.quad={}\n",
                u8::from(checker),
                u8::from(quad)
            );
            app = app.with_particle_setup(&[burst], &[black], 1, ParticleBlend::Packets);
        }
        let mut run = Headless::new(&gpu, &mut app, target(640, 480), config()).unwrap();
        run.frames(&mut app, 12).unwrap();
        run.wait().unwrap();
        let pixels = app.readback().unwrap();
        run.finish().unwrap();
        ae_render::thread::RenderApp::destroy(&mut app, &gpu);
        (pixels, lod_view(&source, &camera, 640, 480).view_proj)
    };
    let (dark, _) = render(Vec::new(), None);
    let (lit, view_proj) = render(beams.to_vec(), None);
    capture("beams", &lit, 640, 480);
    // How much brighter the brightest of the pixels about a place got.
    let gain = |x: f32, y: f32, z: f32| -> i32 {
        let clip = view_proj * Vec4::new(x, y, z, 1.0);
        let (u, v) = (
            ((clip.x / clip.w * 0.5 + 0.5) * 640.0) as usize,
            ((clip.y / clip.w * 0.5 + 0.5) * 480.0) as usize,
        );
        assert!(
            (1..639).contains(&u) && (1..479).contains(&v),
            "({x}, {z}) is in the view"
        );
        let sum = |p: &[u8], i: usize| p[4 * i..4 * i + 3].iter().map(|&c| c as i32).sum::<i32>();
        (v - 1..=v + 1)
            .flat_map(|v| (u - 1..=u + 1).map(move |u| v * 640 + u))
            .map(|i| sum(&lit, i) - sum(&dark, i))
            .max()
            .unwrap()
    };
    // Half way between the ticks, from end to end.
    for x in [440.0, 512.0, 580.0] {
        let g = gain(x, 55.0, 460.0);
        assert!(g > 100, "bright at x {x}: {g}");
    }
    for (what, x, z) in [
        ("past its end", 620.0, 460.0),
        ("where it was", 512.0, 436.0),
        ("where it goes", 512.0, 484.0),
    ] {
        let g = gain(x, 55.0, z);
        assert!(g < 40, "{what}: {g}");
    }
    let g = gain(512.0, 45.0, 560.0);
    assert!(g < 150, "through the ground: {g}");
    // Keep the same projected overlap and swap only the depth order.
    if gpu.fragment_stores && gpu.compute_subgroups_32 {
        let clip = view_proj * Vec4::new(512.0, 90.0, 460.0, 1.0);
        let x = ((clip.x / clip.w * 0.5 + 0.5) * 640.0) as usize;
        let y = ((clip.y / clip.w * 0.5 + 0.5) * 480.0) as usize;
        let peak = |offset, checker, quad| {
            let beam = line(90.0, 460.0);
            let (image, _) = render(vec![(beam.clone(), beam)], Some((offset, checker, quad)));
            capture(&format!("beam-smoke-{offset}-{checker}-{quad}"), &image, 640, 480);
            (y - 2..=y + 2)
                .flat_map(|row| (x - 2..=x + 2).map(move |col| 4 * (row * 640 + col)))
                .map(|i| image[i..i + 3].iter().map(|&v| i32::from(v)).sum::<i32>())
                .max()
                .unwrap()
        };
        for (checker, quad) in [(true, false), (false, false), (true, true)] {
            let behind = peak(-20.0, checker, quad);
            let front = peak(20.0, checker, quad);
            assert!(
                behind > front + 150,
                "checker {checker}, quad {quad}, smoke behind {behind}, in front {front}"
            );
        }
    }
    assert_clean(&gpu);
}

/// A bolt of plasma (`bolts.show`: one that hangs at the focus) is white hot
/// in its middle and red about it, over a bright ground too.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn a_bolt_of_plasma_is_white_in_red() {
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::TerrainSource;
    use ae_render::thread::Headless;
    use ae_render::units::{UnitClass, UnitsSetup};
    use glam::Vec2;

    let gpu = gpu();
    let heightmap = Heightmap {
        width: 129,
        height: 129,
        data: vec![0.5; 129 * 129],
    };
    let info = TerrainInfo::new(&heightmap, 8.0, 100.0, 0.0, None);
    let source = Arc::new(TerrainSource::corners(heightmap, info));
    let render = |settings: &str, packets: bool| -> Vec<u8> {
        let mut app = App::new(source.clone()).with_units(UnitsSetup {
            still: Vec::new(),
            world: Arc::new(ae_render::units::RenderLink::new(unit_components())),
            looks: 0,
            posed: Vec::new(),
            capacity: 64,
            tick_hz: 30,
            classes: vec![UnitClass {
                color: [1.0; 3],
                gamut: ae_render::colorspace::Gamut::Bt709,
                floats: false,
            }],
            min_pixels: 28.0,
            models: Vec::new(),
        });
        if packets {
            // No live puffs. Captured fragments alone must drive the resolve.
            app = app.with_particles();
        }
        app.settings += settings;
        {
            let view = app.view();
            let mut view = view.lock().unwrap();
            view.camera.target = Vec2::new(512.0, 512.0);
            view.camera.pitch = 1.2;
            view.camera.distance = 30.0;
            view.fog = false;
        }
        let mut run = Headless::new(&gpu, &mut app, target(640, 480), config()).unwrap();
        run.frames(&mut app, 12).unwrap();
        run.wait().unwrap();
        let pixels = app.readback().unwrap();
        run.finish().unwrap();
        ae_render::thread::RenderApp::destroy(&mut app, &gpu);
        pixels
    };
    // How many pixels are white hot, and how many are red.
    let count = |p: &[u8]| {
        let of = |is: fn(&[u8]) -> bool| p.as_chunks::<4>().0.iter().filter(|c| is(*c)).count();
        (
            of(|c| c[0] > 245 && c[1] > 235 && c[2] > 200),
            of(|c| c[0] > 200 && c[1] < 120 && c[2] < 90),
        )
    };
    let bare = render("", false);
    let plasma = render("bolts.show=1\n", false);
    capture("bolt_plasma", &plasma, 640, 480);
    assert_eq!(count(&bare), (0, 0));
    let (white, red) = count(&plasma);
    assert!(white > 100 && red > 2 * white, "{white} white, {red} red");
    let packets = render("bolts.show=1\n", true);
    capture("bolt_packets", &packets, 640, 480);
    let (white, red) = count(&packets);
    assert!(white > 100 && red > 2 * white, "packets {white} white, {red} red");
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
    terrain_edits(ae_render::thread::Early::Never);
}

/// The same with every frame's slot-free work before its slot's wait, as a
/// window's frames have it (`--prepare-early`): the client's step, the
/// frame's data (the edits taken) and the module's frame first, then the
/// slot's writes (the edits staged, the uploads). The pictures pass the
/// same checks.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn terrain_edits_reach_the_heightfield_prepared_early() {
    terrain_edits(ae_render::thread::Early::Always);
}

fn terrain_edits(early: ae_render::thread::Early) {
    use ae_render::terrain::edit::TerrainEditor;
    use ae_render::terrain::view::{TerrainSource, lod_view};
    use ae_render::thread::{Headless, TargetInfo};
    use ae_render::units::{UnitClass, UnitsSetup};
    use glam::{Vec2, Vec4};

    let gpu = gpu();
    // 128 x 128 cells of flat grass at 50.
    let cells = (128usize, 128usize);
    let flat = CellArray::new(cells, |_, _| 50.0, |_, _| 0);
    let source = Arc::new(TerrainSource::cells(Arc::new(flat), 8.0, Some((100.0, 0.0)), None));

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
    let feed = unit_world(1, at_rest(columns), 0);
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
        still: Vec::new(),
        world: feed,
        looks: 0,
        posed: Vec::new(),
        capacity: 8,
        tick_hz: 30,
        classes,
        min_pixels: 6.0,
        models: Vec::new(),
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
    run.early = early;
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
    let raised_ground = CellArray::new(
        cells,
        |x, y| if inside(x, y) { 90.0 } else { 50.0 },
        |x, y| if inside(x, y) { 3 } else { 0 },
    );
    let update = editor.edit(3, &[(58, 58, 70, 70)], &raised_ground).unwrap();
    eprintln!("terrain update: {} bytes", update.bytes());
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
    let striped = CellArray::new(
        cells,
        |x, y| if inside(x, y) { 90.0 } else { 50.0 + (x % 3) as f32 },
        |_, _| 2,
    );
    let update = editor
        .edit(4, &[(20, 20, 21, 20), (100, 7, 100, 7), (3, 90, 5, 90)], &striped)
        .unwrap();
    assert_eq!(update.heights[0].bytes.len(), 24);
    run.frames(&mut app, 6).unwrap();
    edits.lock().unwrap().pending.push(update);
    run.frames(&mut app, 6).unwrap();
    run.wait().unwrap();
    assert_eq!(edits.lock().unwrap().applied, 2);

    // Two ticks edit the same corners before the next frame. A later
    // copy must win when reusing a slot from a previous upload.
    let middle = CellArray::new(cells, |x, y| if inside(x, y) { 70.0 } else { 50.0 }, |_, _| 1);
    let flat = CellArray::new(cells, |_, _| 50.0, |_, _| 0);
    let first = editor.edit(5, &[(58, 58, 70, 70)], &middle).unwrap();
    let last = editor.edit(6, &[(58, 58, 70, 70)], &flat).unwrap();
    edits.lock().unwrap().pending.extend([first, last]);
    let lowered = step(&mut run, &mut app);
    assert!(red(rgb(&lowered, low)), "the red unit returned to the original height");
    assert_eq!(edits.lock().unwrap().version, 6);
    // The frames went the way asked.
    let prepared = app.inner().early_frames;
    assert_eq!(
        prepared > 0,
        early != ae_render::thread::Early::Never,
        "{prepared} frames prepared early"
    );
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
    use ae_render::terrain::heightmap::Heightmap;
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
    let info = TerrainInfo::new(&heightmap, 8.0, 100.0, 0.0, None);
    let source = Arc::new(TerrainSource::corners(heightmap, info));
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
            // Keep the two sky samples inside the calibrated linear range.
            sky_illuminance: 20_000.0,
            bloom: 0.0,
            auto: false,
        });
        // Every pixel shaded: the checks read single pixels' light, which
        // the terrain's checkerboard would estimate from their neighbours.
        app.settings += "terrain.rate=0\n";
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
    use ae_render::terrain::heightmap::Heightmap;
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
    let info = TerrainInfo::new(&heightmap, 8.0, 100.0, 0.0, None);
    let source = Arc::new(TerrainSource::corners(heightmap, info));
    let extent = vk::Extent2D {
        width: 320,
        height: 240,
    };
    // A vision feed with no frame published: every cell reads as never
    // seen (dimmed to 0.2).
    let grid = ae_render::terrain::info::VisionGrid {
        width: 32,
        height: 32,
        cell_size: 32.0,
    };
    let render = |sun: f32, auto: bool, fog: bool, settings: &str| -> Vec<u8> {
        let mut app = App::new(source.clone()).with_tone(ToneParams {
            sun_illuminance: sun,
            auto,
            bloom: 0.0,
            ..Default::default()
        });
        app.settings += settings;
        if fog {
            app = app.with_vision(Arc::new(ae_render::terrain::view::VisionFeed::new(grid)));
            // Dimmed ground only: the cloud looks are metered as brighter
            // than they are, so a view full of cloud is exposed up.
            app.settings += "fog.look=today\n";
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
            .map(|p| 0.2126 * linear(p[0]) + 0.7152 * linear(p[1]) + 0.0722 * linear(p[2]))
            .sum::<f32>()
            / total
    };
    let compensated = mean(&render(100_000.0, true, false, "tone.compensation=0.5\n"));
    let manual = mean(&render(100_000.0, false, false, "tone.compensation=0.5\n"));
    let render = |sun, auto, fog| render(sun, auto, fog, "");
    let bright_auto = mean(&render(100_000.0, true, false));
    let dim_auto = mean(&render(25_000.0, true, false));
    let bright_manual = mean(&render(100_000.0, false, false));
    let dim_manual = mean(&render(25_000.0, false, false));
    let fog_auto = mean(&render(100_000.0, true, true));
    let fog_manual = mean(&render(100_000.0, false, true));
    assert!(
        (compensated / bright_auto - 2.0_f32.sqrt()).abs() < 0.04,
        "half a stop of compensation"
    );
    assert_eq!(manual, bright_manual, "manual EV ignores automatic compensation");
    let auto_ratio = bright_auto / dim_auto;
    let manual_ratio = bright_manual / dim_manual;
    let (fog_auto_ratio, fog_manual_ratio) = (fog_auto / bright_auto, fog_manual / bright_manual);
    eprintln!(
        "mean auto {bright_auto:.3} / {dim_auto:.3} = {auto_ratio:.3}; manual {bright_manual:.3} / {dim_manual:.3} = {manual_ratio:.3}; \
         fogged auto {fog_auto:.3} ({fog_auto_ratio:.3} of clear), manual {fog_manual:.3} ({fog_manual_ratio:.3})"
    );
    // Use the meter's BT.709 luminance weights. Averaging the three
    // channels equally would also measure the tint of the light.
    let key = lighting::KEY_LUMINANCE;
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

/// The pyramid and errors the module read back from a probe: the pyramid's
/// mips (level 2 up), the errors' (level 1 up), as world heights.
type GpuPyramid = (Vec<Vec<[f32; 4]>>, Vec<Vec<[f32; 2]>>);

fn gpu_pyramid(app: &mut App, root: usize) -> GpuPyramid {
    let floats = |bytes: Vec<u8>| -> Vec<f32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect()
    };
    let top = root.trailing_zeros();
    let mut pyramid = floats(app.probed_named("ground pyramid").expect("the pyramid"));
    let mut errors = floats(app.probed_named("ground errors").expect("the errors"));
    let levels = (2..=top)
        .map(|l| {
            let n = root >> l;
            let rest = pyramid.split_off(n * n * 4);
            let mip = std::mem::replace(&mut pyramid, rest);
            mip.as_chunks::<4>().0.to_vec()
        })
        .collect();
    let errs = (1..=top)
        .map(|l| {
            let n = root >> l;
            let rest = errors.split_off(n * n * 2);
            let mip = std::mem::replace(&mut errors, rest);
            mip.as_chunks::<2>().0.to_vec()
        })
        .collect();
    assert!(
        pyramid.is_empty() && errors.is_empty(),
        "the probes hold the mips exactly"
    );
    (levels, errs)
}

/// The largest difference between the GPU's pyramid and the CPU
/// reference's, over every texel of every mip (min, max, E_l, max E_{l-2};
/// E_l, max E_0), and how many values differ in any bit.
fn pyramid_difference(gpu: &GpuPyramid, cpu: &pyramid_reference::Pyramid) -> (f32, usize) {
    assert_eq!(gpu.0.len(), cpu.levels.len());
    assert_eq!(gpu.1.len(), cpu.errors.len());
    let pairs = gpu
        .0
        .iter()
        .zip(&cpu.levels)
        .flat_map(|(g, c)| {
            assert_eq!(g.len(), c.len());
            g.iter()
                .zip(c)
                .flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (*x, *y)))
        })
        .chain(gpu.1.iter().zip(&cpu.errors).flat_map(|(g, c)| {
            assert_eq!(g.len(), c.len());
            g.iter()
                .zip(c)
                .flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (*x, *y)))
        }));
    pairs.fold((0.0f32, 0), |(worst, differ), (a, b)| {
        (
            worst.max((a - b).abs()),
            differ + usize::from(a.to_bits() != b.to_bits()),
        )
    })
}

/// The ground is drawn where the sim has it (`ae_ground::sample`): bilinear
/// over each cell. On cells whose corners are far from one plane, as where a
/// cliff turns, two triangles a cell stand metres off it, and shots the ground
/// lets by went through what was drawn; near the camera the mesh divides such
/// cells until it is on the ground to within a pixel or so. Validation stays
/// clean.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn the_ground_is_drawn_where_the_sim_has_it() {
    use ae_render::terrain::cells::corner_world;
    use ae_render::thread::Headless;
    const CELL: f32 = 8.0;
    let gpu = gpu();
    let cells = (64usize, 64usize);
    // A plateau's edge, in steps along the diagonal.
    let ground = CellArray::new(cells, |x, y| if x + y > 64 { 45.0 } else { 5.0 }, |_, _| 0);
    let source = Arc::new(TerrainSource::cells(Arc::new(ground), CELL, None, None));
    let (scale, offset) = (source.info.height_scale, source.info.height_offset);
    let ground = CellArray::new(cells, |x, y| if x + y > 64 { 45.0 } else { 5.0 }, |_, _| 0);
    let height = |p: glam::Vec2| {
        let c = p.floor().min(glam::Vec2::splat(63.0));
        let (f, x, y) = (p - c, c.x as usize, c.y as usize);
        let at = |dx, dy| corner_world(&ground, scale, offset, x + dx, y + dy);
        let row = |dy| at(0, dy) + (at(1, dy) - at(0, dy)) * f.x;
        row(0) + (row(1) - row(0)) * f.y
    };
    let mut app = App::new(source.clone())
        .with_probe("terrain.leaves")
        .with_probe("terrain.indirect");
    let middle = glam::Vec2::splat(32.5 * CELL);
    {
        let view = app.view();
        let mut view = view.lock().unwrap();
        view.camera.target = middle;
        view.camera.yaw = 0.8;
        view.camera.pitch = 0.5;
        view.camera.distance = 80.0;
    }
    let mut run = Headless::new(&gpu, &mut app, target(640, 400), config()).unwrap();
    run.frames(&mut app, 40).unwrap();
    run.wait().unwrap();
    let words = |bytes: Vec<u8>| -> Vec<i32> {
        let (words, _) = bytes.as_chunks::<4>();
        words.iter().map(|&b| i32::from_le_bytes(b)).collect()
    };
    // `terrain_common.glsl`: the draw's instances, and a leaf's corners on the
    // LEB's lattice.
    let drawn = words(app.probed_named("terrain.indirect").expect("the draw"))[4] as usize;
    let leaves = words(app.probed_named("terrain.leaves").expect("the leaves"));
    let to_cells = source.info.root_cells as f32 / (1 << 20) as f32;
    let (mut worst, mut near) = (0.0f32, 0);
    for leaf in leaves.as_chunks::<8>().0.iter().take(drawn) {
        let corner = |k: usize| glam::Vec2::new(leaf[2 * k] as f32, leaf[2 * k + 1] as f32) * to_cells;
        let v = [corner(0), corner(1), corner(2)];
        if v.iter().all(|v| (*v * CELL).distance(middle) > 40.0) {
            continue;
        }
        near += 1;
        // Its triangles' longest sides, a quarter of its own each: the
        // farthest of a triangle from a bilinear patch is at their middles.
        for k in 0..4 {
            let at = |q: usize| v[0].lerp(v[2], q as f32 / 4.0);
            let (a, b) = (at(k), at(k + 1));
            worst = worst.max((0.5 * (height(a) + height(b)) - height(0.5 * (a + b))).abs());
        }
    }
    run.finish().unwrap();
    RenderApp::destroy(&mut app, &gpu);
    eprintln!("{near} leaves near the camera of {drawn}: at most {worst} m off the ground");
    assert!(near > 0 && worst < 0.3, "the drawn ground is {worst} m off the sim's");
    assert_clean(&gpu);
}

/// The LOD's error pyramid and errors are built on the GPU by the module
/// (`ground pyramid`): on a map that is neither square nor a power of two
/// (so blocks past its last row and column read the edge's copies), with
/// steps, spikes and slopes, they equal the CPU reference
/// ([`pyramid_reference::build_pyramid`]) within 1e-4 of the map's height
/// span, fresh and after terrain edits (several rectangles, one at the
/// map's corner, one that lowers the highest cell). The edited pyramid has
/// the bits of one the GPU builds whole from the edited heights; and an app
/// made over a source already showing the edited ground (the engine's
/// inputs made again from the shown heights, the module's images fresh)
/// builds that pyramid too. Validation stays clean.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn ground_pyramid_is_built_on_the_gpu() {
    use ae_render::terrain::cells::corner_world;
    use ae_render::terrain::edit::TerrainEditor;
    use ae_render::thread::{Headless, TargetInfo};
    use pyramid_reference::build_pyramid;

    let gpu = gpu();
    let cells = (150usize, 90usize);
    let base = |x: usize, y: usize| -> f32 {
        let step = if (x / 17 + y / 11).is_multiple_of(3) { 25.0 } else { 0.0 };
        let spike = if (x * 7 + y * 13).is_multiple_of(97) { 40.0 } else { 0.0 };
        20.0 + x as f32 * 0.3 - y as f32 * 0.2 + step + spike + ((x * 31 + y * 17) % 7) as f32 * 0.5
    };
    let start = CellArray::new(cells, base, |_, _| 0);
    let top = (0..cells.1)
        .flat_map(|y| (0..cells.0).map(move |x| (x, y)))
        .max_by(|a, b| base(a.0, a.1).total_cmp(&base(b.0, b.1)))
        .unwrap();
    // Rectangles of cells and their new height.
    let bumps = [
        ((10usize, 10usize, 14usize, 12usize), 90.0f32),
        ((0, 0, 2, 2), -20.0),
        ((145, 86, 149, 89), 3.0),
        ((60, 30, 70, 37), 140.0),
        ((top.0, top.1, top.0, top.1), 0.0),
    ];
    let edited = CellArray::new(
        cells,
        |x, y| {
            bumps
                .iter()
                .rev()
                .find(|((x0, y0, x1, y1), _)| (*x0..=*x1).contains(&x) && (*y0..=*y1).contains(&y))
                .map_or(base(x, y), |b| b.1)
        },
        |_, _| 0,
    );
    let source = Arc::new(TerrainSource::cells(Arc::new(start), 8.0, None, None));
    let (scale, offset) = (source.info.height_scale, source.info.height_offset);
    let root = source.info.root_cells as usize;
    assert_eq!(root, 256);
    let reference = |ground: &CellArray| build_pyramid(cells, |x, y| corner_world(ground, scale, offset, x, y));
    let tolerance = 1e-4 * scale;
    let target = TargetInfo {
        extent: vk::Extent2D {
            width: 160,
            height: 120,
        },
        format: vk::Format::R8G8B8A8_SRGB,
        color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
    };
    let config = ExecutorConfig {
        frames_in_flight: 2,
        profile: false,
        bake: BakeOptions::default(),
        record_threads: 1,
    };
    let probed = |source: &Arc<TerrainSource>| {
        App::new(source.clone())
            .with_probe("ground pyramid")
            .with_probe("ground errors")
    };

    // Fresh, then edited.
    let mut app = probed(&source);
    let mut run = Headless::new(&gpu, &mut app, target, config).unwrap();
    run.frames(&mut app, 3).unwrap();
    run.wait().unwrap();
    let fresh = gpu_pyramid(&mut app, root);
    let cpu = reference(&CellArray::new(cells, base, |_, _| 0));
    let (worst, differ) = pyramid_difference(&fresh, &cpu);
    eprintln!("fresh: the GPU's pyramid differs from the CPU's by at most {worst} m ({differ} values)");
    assert!(worst <= tolerance, "fresh: {worst} m off the reference");
    let mut editor = TerrainEditor::new(&source);
    let rects: Vec<_> = bumps
        .iter()
        .map(|&((x0, y0, x1, y1), _)| (x0 as i32, y0 as i32, x1 as i32, y1 as i32))
        .collect();
    let update = editor.edit(1, &rects, &edited).unwrap();
    let edited = Arc::new(edited);
    source.show(edited.clone());
    app.terrain_edits().lock().unwrap().pending.push(update);
    run.frames(&mut app, 3).unwrap();
    run.wait().unwrap();
    let after = gpu_pyramid(&mut app, root);
    let cpu = reference(&edited);
    let (worst, differ) = pyramid_difference(&after, &cpu);
    eprintln!("edited: the GPU's pyramid differs from the CPU's by at most {worst} m ({differ} values)");
    assert!(worst <= tolerance, "edited: {worst} m off the reference");
    assert_ne!(after, fresh, "the edit changed the pyramid");
    assert_eq!(
        after.0.last().unwrap()[0][..2],
        cpu.world_range(),
        "the top block: the map's range"
    );
    run.finish().unwrap();
    RenderApp::destroy(&mut app, &gpu);

    type Bits<const N: usize> = Vec<Vec<[u32; N]>>;
    let bits = |p: &GpuPyramid| -> (Bits<4>, Bits<2>) {
        (
            p.0.iter()
                .map(|m| m.iter().map(|t| t.map(f32::to_bits)).collect())
                .collect(),
            p.1.iter()
                .map(|m| m.iter().map(|t| t.map(f32::to_bits)).collect())
                .collect(),
        )
    };
    // Built whole from the edited cells (the start's scale and offset), and
    // over the source that shows them.
    let rebuilt_source = Arc::new(TerrainSource::cells(edited.clone(), 8.0, Some((scale, offset)), None));
    for (name, source) in [
        ("built from the edited cells", &rebuilt_source),
        ("made again over the shown ground", &source),
    ] {
        let mut app = probed(source);
        let mut run = Headless::new(&gpu, &mut app, target, config).unwrap();
        run.frames(&mut app, 3).unwrap();
        run.wait().unwrap();
        let whole = gpu_pyramid(&mut app, root);
        assert!(bits(&whole) == bits(&after), "{name}: the edited pyramid's bits");
        run.finish().unwrap();
        RenderApp::destroy(&mut app, &gpu);
    }
    assert_clean(&gpu);
}

/// The hills' shadows (the module's `hill shadows` bake): on a flat map
/// with two towers, one in view and one whose footprint is off screen, the
/// ground a ray toward the sun's disc puts in a tower's umbra darkens, the
/// off-screen tower's included; ground that sees part of the disc lands
/// between the umbra and the sun; sunlit ground does not change;
/// a unit in a tower's shadow darkens and one in the sun does not; shadows
/// made but switched off draw exactly as none.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn hills_shade_away_from_the_sun() {
    use ae_render::terrain::edit::TerrainEditor;
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::sun;
    use ae_render::terrain::view::{TerrainSource, lod_view};
    use ae_render::thread::{Headless, TargetInfo};
    use ae_render::units::{UnitClass, UnitsSetup};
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
    let info = TerrainInfo::new(&heightmap, cell, scale, 0.0, None);
    assert!(info.sun_angle > 0.0, "the default sun is a disc");
    // Resolve a penumbra across several samples at the fixture resolution.
    let info = TerrainInfo {
        sun_angle: 10.0_f32.to_radians(),
        ..info
    };
    let source = Arc::new(TerrainSource::corners(heightmap, info));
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
        let feed = unit_world(1, at_rest(columns), 0);
        let classes = vec![UnitClass {
            gamut: ae_render::colorspace::Gamut::Bt709,
            color: [0.45, 0.45, 0.45],
            floats: false,
        }];
        let mut app = App::new(source.clone()).with_units(UnitsSetup {
            still: Vec::new(),
            world: feed,
            looks: 0,
            posed: Vec::new(),
            capacity: 16,
            tick_hz: 30,
            classes,
            min_pixels: 6.0,
            models: Vec::new(),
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
            let levelled = CellArray::new(
                (n - 1, n - 1),
                |x, y| {
                    if (TOWER_B.0..TOWER_B.2).contains(&x) && (TOWER_B.1..TOWER_B.3).contains(&y) {
                        100.0
                    } else {
                        10.0
                    }
                },
                |_, _| 0,
            );
            let update = editor.edit(2, &[(59, 59, 67, 67)], &levelled).unwrap();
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

    let view = lod_view(&source, &camera.unwrap(), extent.width, extent.height);
    let (view_proj, eye) = (view.view_proj, view.pos);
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
    // Flat ground at corner resolution, sorted by rays toward the sun's
    // disc against the towers (90 m over the ground): lit (the disc's lower
    // edge passes over both, no shade within two corners), deep in the
    // umbra (all four corners of the cell), or in a penumbra (part of the
    // disc hidden at all four), clear of the towers and the units. The bake
    // reads the heights bilinearly, so a tower's sides slope over a cell:
    // lit tests the towers grown by a cell, deep the plateau a cell in.
    let s = sun::direction();
    let flat = s.x.hypot(s.z);
    let d = Vec2::new(s.x / flat, s.z / flat);
    let e = s.y.atan2(flat);
    let half = 0.5 * info.sun_angle;
    let (lower, upper) = ((e - half).tan(), (e + half).tan());
    // Where the ray from corner `p` toward the sun is inside box `b`
    // (corners), in cells along it.
    let inside = |p: Vec2, (x0, y0, x1, y1): (f32, f32, f32, f32)| -> Option<(f32, f32)> {
        let (mut t0, mut t1) = (0.0f32, f32::MAX);
        for (o, dir, lo, hi) in [(p.x, d.x, x0, x1), (p.y, d.y, y0, y1)] {
            let (a, b) = ((lo - o) / dir, (hi - o) / dir);
            t0 = t0.max(a.min(b));
            t1 = t1.min(a.max(b));
        }
        (t0 <= t1).then_some((t0, t1))
    };
    let rise = 90.0 / cell; // the towers over the ground, in cells
    let boxes = |grow: f32| {
        towers.map(|(x0, y0, x1, y1)| (x0 as f32 - grow, y0 as f32 - grow, x1 as f32 + grow, y1 as f32 + grow))
    };
    let (grown, plateaus) = (boxes(1.0), boxes(0.0));
    // The disc's lower edge clears tower `k` from corner `p`.
    let clears = |p: Vec2, k: usize| inside(p, grown[k]).is_none_or(|(t, _)| rise <= t * lower);
    let corner = |x: usize, y: usize| Vec2::new(x as f32, y as f32);
    let clear = |x: usize, y: usize| (0..2).all(|k| clears(corner(x, y), k));
    // The disc's upper edge is under tower `k`'s plateau, a cell past
    // where the ray enters it, by more than the fade (6.4 m) and 2 m.
    let deep = |x: usize, y: usize| {
        (0..2).any(|k| {
            inside(corner(x, y), plateaus[k])
                .is_some_and(|(t0, t1)| t1 - t0 >= 1.5 && (rise - (t0 + 1.0) * upper) * cell >= 8.4)
        })
    };
    // Part of the disc hidden by one tower (a quarter to three quarters of
    // it, from the steepest rise to its plateau), the other clear.
    let part = |x: usize, y: usize| {
        (0..2).any(|k| {
            clears(corner(x, y), 1 - k)
                && inside(corner(x, y), plateaus[k]).is_some_and(|(t0, _)| {
                    let hidden = (rise / t0 - lower) / (upper - lower);
                    (0.25..0.75).contains(&hidden)
                })
        })
    };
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
    // Tower A (the one in view) hides the ground point from the camera: its
    // pixel shows the tower's side, which takes less of the ground's light
    // once that ground is shaded.
    let hidden = |x: f32, y: f32| {
        let (from, (x0, y0, x1, y1)) = (glam::Vec3::new(x, 10.0, y), grown[0]);
        let to_eye = eye - from;
        let (mut t0, mut t1) = (0.0f32, 1.0f32);
        for (o, dir, lo, hi) in [(from.x, to_eye.x, x0, x1), (from.z, to_eye.z, y0, y1)] {
            let (a, b) = ((lo * cell - o) / dir, (hi * cell - o) / dir);
            t0 = t0.max(a.min(b));
            t1 = t1.min(a.max(b));
        }
        t0 <= t1 && from.y + t0 * to_eye.y <= 100.0
    };
    let (mut lit, mut shaded, mut shaded_b, mut penumbra) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for y in 3..n - 4 {
        for x in 3..n - 4 {
            let (wx, wy) = (x as f32 * cell + 4.0, y as f32 * cell + 4.0);
            if near_tower(x, y) || near_unit(wx, wy) || hidden(wx, wy) {
                continue;
            }
            let Some(i) = at(wx, wy, 10.0) else { continue };
            let corners = [(x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)];
            if (x - 2..=x + 3).all(|cx| (y - 2..=y + 3).all(|cy| clear(cx, cy))) {
                lit.push(i);
            } else if corners.iter().all(|&(cx, cy)| deep(cx, cy)) {
                // Whose shadow: B's lies at smaller x than A's footprint.
                if x < 60 { shaded_b.push(i) } else { shaded.push(i) }
            } else if corners.iter().all(|&(cx, cy)| part(cx, cy)) {
                penumbra.push(i);
            }
        }
    }
    println!(
        "{} lit, {} shaded by tower A, {} by tower B (off screen), {} in a penumbra",
        lit.len(),
        shaded.len(),
        shaded_b.len(),
        penumbra.len()
    );
    // The sun's disc (10 degrees here) shortens the umbrae; the
    // penumbrae lie at the shadows' ends (measured: 9 and 9 deep points,
    // 10 in a penumbra).
    assert!(
        lit.len() > 300 && shaded.len() >= 6 && shaded_b.len() >= 6 && penumbra.len() >= 6,
        "{} lit, {} shaded, {} shaded by B, {} in a penumbra",
        lit.len(),
        shaded.len(),
        shaded_b.len(),
        penumbra.len()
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
    // The penumbrae: darker than the sun, lighter than the umbrae.
    let ratio = |i: usize| luma(&on, i) / luma(&plain, i);
    let mut deep: Vec<f32> = shaded.iter().map(|&i| ratio(i)).collect();
    deep.sort_by(f32::total_cmp);
    let deep = deep[deep.len() / 2];
    let between = penumbra
        .iter()
        .filter(|&&i| (deep + 0.02..0.99).contains(&ratio(i)))
        .count();
    println!(
        "penumbra: {between} of {} between the umbrae (median {deep:.2} of the sun) and the sun",
        penumbra.len()
    );
    assert!(
        between * 10 >= penumbra.len() * 9,
        "the penumbrae: {between} of {}",
        penumbra.len()
    );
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

/// The hills' shadows after terrain edits (`hills.rs` bakes the corners an
/// edit's shadow can reach, and the whole map when the highest point
/// moves): a tower off screen raised over the highest point, a new one at
/// the map's edge, the first lowered under it again, the second taken away
/// and the first raised a little (under the highest point, its longer
/// shadow in view) draw the same frame, byte for byte, as the final map
/// loaded fresh. Only the towers' shadows reach the view.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn hill_shadow_edits_match_a_fresh_bake() {
    use ae_render::terrain::edit::TerrainEditor;
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::TerrainSource;
    use ae_render::thread::{Headless, TargetInfo};
    use glam::Vec2;

    let gpu = gpu();
    let (cells, cell, scale) = (128usize, 8.0f32, 100.0f32);
    type Rect = (usize, usize, usize, usize);
    let tower_a: Rect = (60, 60, 66, 66);
    let tower_b: Rect = (TOWER_B.0, TOWER_B.1, TOWER_B.2 - 1, TOWER_B.3 - 1);
    // On the map's edge toward the sun (-x, +y): its shadow falls inward.
    let tower_c: Rect = (0, 118, 5, 127);
    let ground = |towers: &[(Rect, f32)]| {
        let towers = towers.to_vec();
        move |x: usize, y: usize| {
            towers
                .iter()
                .find(|&&((x0, y0, x1, y1), _)| (x0..=x1).contains(&x) && (y0..=y1).contains(&y))
                .map_or(10.0, |&(_, h)| h)
        }
    };
    let source = |towers: &[(Rect, f32)]| {
        let (heightmap, _, _) = Heightmap::from_cells((cells, cells), ground(towers), Some((scale, 0.0)));
        let info = TerrainInfo::new(&heightmap, cell, scale, 0.0, None);
        Arc::new(TerrainSource::corners(heightmap, info))
    };
    let start = vec![(tower_a, 100.0), (tower_b, 100.0)];
    // Each edit: the towers after it and the cells it changed.
    let edits: Vec<(Vec<(Rect, f32)>, Rect)> = vec![
        (vec![(tower_a, 100.0), (tower_b, 150.0)], tower_b),
        (vec![(tower_a, 100.0), (tower_b, 150.0), (tower_c, 80.0)], tower_c),
        (vec![(tower_a, 100.0), (tower_b, 60.0), (tower_c, 80.0)], tower_b),
        (vec![(tower_a, 100.0), (tower_b, 60.0)], tower_c),
        // Under the highest point: only the corners its shadow reaches.
        (vec![(tower_a, 100.0), (tower_b, 90.0)], tower_b),
    ];
    let extent = vk::Extent2D {
        width: 320,
        height: 240,
    };
    let render = |source: Arc<TerrainSource>, edits: &[(Vec<(Rect, f32)>, Rect)]| -> Vec<u8> {
        let mut app = App::new(source.clone()).with_shadows();
        {
            let view = app.view();
            let mut view = view.lock().unwrap();
            view.camera.target = Vec2::new(CAMERA.0, CAMERA.1);
            view.camera.pitch = 0.75;
            view.camera.distance = CAMERA.2;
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
        let mut run = Headless::new(&gpu, &mut app, target, config).unwrap();
        run.frames(&mut app, 12).unwrap();
        let mut editor = TerrainEditor::new(&source);
        for (version, (towers, (x0, y0, x1, y1))) in edits.iter().enumerate() {
            let after = CellArray::new((cells, cells), ground(towers), |_, _| 0);
            let update = editor
                .edit(
                    version as u32 + 1,
                    &[(*x0 as i32, *y0 as i32, *x1 as i32, *y1 as i32)],
                    &after,
                )
                .unwrap();
            app.terrain_edits().lock().unwrap().pending.push(update);
            run.frames(&mut app, 4).unwrap();
        }
        run.frames(&mut app, 12).unwrap();
        run.wait().unwrap();
        run.finish().unwrap();
        let pixels = app.readback().unwrap();
        ae_render::thread::RenderApp::destroy(&mut app, &gpu);
        pixels
    };
    let before = render(source(&start), &[]);
    let edited = render(source(&start), &edits);
    let fresh = render(source(&edits.last().unwrap().0), &[]);
    let moved = before.iter().zip(&fresh).filter(|(a, b)| a != b).count();
    let differ = edited.iter().zip(&fresh).filter(|(a, b)| a != b).count();
    println!("{moved} bytes differ from the map before the edits, {differ} from the fresh bake");
    assert!(moved > 100, "the edits change the shadows in view: {moved} bytes");
    assert_eq!(differ, 0, "the edited map against the fresh one");
    assert_clean(&gpu);
}

/// The ground's slopes after terrain edits (`slopes.rs` bakes the edited
/// corners and one more around them; the terrain's shading takes its
/// normal from them): towers in view raised, added next to each other,
/// lowered and taken away draw the same frame, byte for byte, as the final
/// map loaded fresh. Leaving the border corner out of the bake fails it.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn ground_slope_edits_match_a_fresh_bake() {
    use ae_render::terrain::edit::TerrainEditor;
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::TerrainSource;
    use ae_render::thread::{Headless, TargetInfo};
    use glam::Vec2;

    let gpu = gpu();
    let (cells, cell, scale) = (128usize, 8.0f32, 100.0f32);
    type Rect = (usize, usize, usize, usize);
    let a: Rect = (60, 60, 63, 63);
    // Touching a's corners: their shared corners take both edits.
    let b: Rect = (64, 60, 66, 62);
    let c: Rect = (58, 66, 61, 69);
    let ground = |towers: &[(Rect, f32)]| {
        let towers = towers.to_vec();
        move |x: usize, y: usize| {
            towers
                .iter()
                .find(|&&((x0, y0, x1, y1), _)| (x0..=x1).contains(&x) && (y0..=y1).contains(&y))
                .map_or(10.0, |&(_, h)| h)
        }
    };
    let source = |towers: &[(Rect, f32)]| {
        let (heightmap, _, _) = Heightmap::from_cells((cells, cells), ground(towers), Some((scale, 0.0)));
        let info = TerrainInfo::new(&heightmap, cell, scale, 0.0, None);
        Arc::new(TerrainSource::corners(heightmap, info))
    };
    let start = vec![(a, 30.0)];
    // Each edit: the towers after it and the cells it changed.
    let edits: Vec<(Vec<(Rect, f32)>, Rect)> = vec![
        (vec![(a, 60.0)], a),
        (vec![(a, 60.0), (b, 40.0)], b),
        (vec![(a, 60.0), (b, 40.0), (c, 25.0)], c),
        (vec![(a, 20.0), (b, 40.0), (c, 25.0)], a),
        (vec![(a, 20.0), (c, 25.0)], b),
    ];
    let extent = vk::Extent2D {
        width: 320,
        height: 240,
    };
    let render = |source: Arc<TerrainSource>, edits: &[(Vec<(Rect, f32)>, Rect)]| -> Vec<u8> {
        let mut app = App::new(source.clone());
        {
            let view = app.view();
            let mut view = view.lock().unwrap();
            // On ground no edit touches: the camera's height is the
            // loaded map's under its target.
            view.camera.target = Vec2::new(62.0 * cell, 76.0 * cell);
            view.camera.pitch = 0.9;
            view.camera.distance = 220.0;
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
        let mut run = Headless::new(&gpu, &mut app, target, config).unwrap();
        run.frames(&mut app, 12).unwrap();
        let mut editor = TerrainEditor::new(&source);
        for (version, (towers, (x0, y0, x1, y1))) in edits.iter().enumerate() {
            let after = CellArray::new((cells, cells), ground(towers), |_, _| 0);
            let update = editor
                .edit(
                    version as u32 + 1,
                    &[(*x0 as i32, *y0 as i32, *x1 as i32, *y1 as i32)],
                    &after,
                )
                .unwrap();
            app.terrain_edits().lock().unwrap().pending.push(update);
            run.frames(&mut app, 4).unwrap();
        }
        run.frames(&mut app, 12).unwrap();
        run.wait().unwrap();
        run.finish().unwrap();
        let pixels = app.readback().unwrap();
        ae_render::thread::RenderApp::destroy(&mut app, &gpu);
        pixels
    };
    let before = render(source(&start), &[]);
    let edited = render(source(&start), &edits);
    let fresh = render(source(&edits.last().unwrap().0), &[]);
    let moved = before.iter().zip(&fresh).filter(|(a, b)| a != b).count();
    let differ = edited.iter().zip(&fresh).filter(|(a, b)| a != b).count();
    println!("{moved} bytes differ from the map before the edits, {differ} from the fresh bake");
    assert!(moved > 100, "the edits change the ground in view: {moved} bytes");
    assert_eq!(differ, 0, "the edited map against the fresh one");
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
/// * The sun is a disc (the default): more of A's shadow edge lies between
///   shade and sun than under a point sun.
///
/// Forcing the lookup to 1 in `unit_shadows.glsl`, or drawing no casters
/// in `UnitRenderer::record_shadows`, fails it.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn units_cast_shadows() {
    use ae_render::terrain::camera::Camera;
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::sun;
    use ae_render::terrain::view::{TerrainSource, lod_view};
    use ae_render::thread::{Headless, TargetInfo};
    use ae_render::units::{ATTR_PREV_ROT_X, ATTR_ROT_X, UnitClass, UnitsSetup};
    use glam::{Vec2, Vec3};

    let gpu = gpu();
    let (n, cell, scale, ground) = (65usize, 4.0f32, 100.0f32, 10.0f32);
    let heightmap = Heightmap {
        width: n,
        height: n,
        data: vec![ground / scale; n * n],
    };
    let info = TerrainInfo::new(&heightmap, cell, scale, 0.0, None);
    assert!(info.sun_angle > 0.0, "the default sun is a disc");
    // Resolve a penumbra across several samples at the fixture resolution.
    let info = TerrainInfo {
        sun_angle: 10.0_f32.to_radians(),
        ..info
    };
    // The same map under a point sun: hard shadows, for the penumbrae.
    let hard = Arc::new(TerrainSource::corners(
        heightmap.clone(),
        TerrainInfo { sun_angle: 0.0, ..info },
    ));
    let source = Arc::new(TerrainSource::corners(heightmap, info));
    let extent = vk::Extent2D {
        width: 1280,
        height: 960,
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

    // The darts as the placeholder model draws them
    // (assets/models/placeholder/dart.glb): (x, z, heading x, heading z,
    // radius).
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

    let render = |source: &Arc<TerrainSource>,
                  shadows: bool,
                  view_shadows: bool,
                  states: [u32; 3],
                  prime_cache: bool|
     -> Vec<u8> {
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
        let first = if prime_cache {
            let mut old = columns.clone();
            old[ATTR_VIEW][1] = 0;
            for (i, word) in yaw(0.0, 1.0).map(f32::to_bits).into_iter().enumerate() {
                old[ATTR_ROT_X + i][0] = word;
                old[ATTR_PREV_ROT_X + i][0] = word;
            }
            old
        } else {
            columns.clone()
        };
        let feed = unit_world(1, first, 0);
        let publish = |tick, columns: [Vec<u32>; ATTRIBUTE_COUNT]| {
            publish_units(&feed, tick, &columns, 0, Instant::now(), Duration::ZERO)
        };
        let classes = vec![UnitClass {
            gamut: ae_render::colorspace::Gamut::Bt709,
            color: [0.45, 0.45, 0.45],
            floats: false,
        }];
        let mut app = App::new(source.clone()).with_units(UnitsSetup {
            still: Vec::new(),
            world: feed.clone(),
            looks: 0,
            posed: Vec::new(),
            capacity: 16,
            tick_hz: 30,
            classes,
            min_pixels: 6.0,
            models: Vec::new(),
        });
        // The receivers pick their shadow level by their pixel: at 1280x960
        // a pixel at the focus spans 0.14 m and reads level 0 (at 320x240,
        // level 2, whose filter reaches past the 2 m the lit points keep
        // from a shadow).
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
    let plain = render(&source, false, true, [0; 3], false);
    let switched_off = render(&source, true, false, [0; 3], false);
    let on = render(&source, true, true, [0; 3], false);
    let on_hard = render(&hard, true, true, [0; 3], false);
    let blip = render(&source, true, true, [0, 2, 0], false);
    let ghost = render(&source, true, true, [0, 3, 0], true);

    // The ground on a 0.5 m grid: deep in a dart's shadow (and its
    // neighbours 0.75 m away), or lit with no shadow within 2 m; visible
    // (no dart between it and the camera, 0.5 m around).
    let at = |x: f32, z: f32| Vec3::new(x, ground + 0.01, z);
    let ring =
        |x: f32, z: f32, d: f32| [(-d, -d), (d, -d), (-d, d), (d, d), (0.0, 0.0)].map(|(dx, dz)| at(x + dx, z + dz));
    let (mut deep_a, mut deep_b, mut lit, mut edge) = (
        std::collections::BTreeSet::new(),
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
            } else if x >= 64.0 {
                // Near A's shadow's edge: its penumbra.
                edge.insert(i);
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
    // A's shadow edge: more of it between shade and sun than under a point
    // sun, whose edge is a texel of bilinear blend. A is low (its shadow's
    // far edge about 1.5 m from it): a 10 degree disc widens the edge by
    // some 13 cm. Measured: 114 points against 61 with the per-pixel soft
    // lookup; 92 with the sun mask's blur, 89 once the blur leaves out the
    // ground a unit hides (sun_mask_blur.comp).
    let between = |p: &[u8]| {
        edge.iter()
            .filter(|&&i| (0.35 * luma(&plain, i)..0.95 * luma(&plain, i)).contains(&luma(p, i)))
            .count()
    };
    let (soft, hard) = (between(&on), between(&on_hard));
    println!(
        "A's shadow edge: {soft} of {} points between shade and sun, {hard} under a point sun",
        edge.len()
    );
    assert!(
        3 * soft >= 4 * hard && soft >= hard + 20,
        "the penumbra: {soft} against {hard}"
    );
    assert_clean(&gpu);
}

/// The soft shadows' tap noise holds as the finest cascade's origin snaps
/// by a page. The cascades centre on the camera's target, snapped to whole
/// pages; the camera steps 2 mm along the light's x axis, once across the
/// finest cascade's snap and once beside it (the noise floor of the step
/// itself: pixels whose ground point crosses a noise cell). The penumbrae
/// (two tall darts, so the filter is several texels wide) change no more
/// across the snap than beside it.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn soft_shadow_noise_holds_as_the_cascades_snap() {
    use ae_render::terrain::camera::Camera;
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::sun;
    use ae_render::thread::{Headless, TargetInfo};
    use ae_render::units::{UnitClass, UnitsSetup};
    use glam::{Vec2, Vec3};

    let gpu = gpu();
    let (n, cell, scale, ground) = (65usize, 4.0f32, 100.0f32, 10.0f32);
    let heightmap = Heightmap {
        width: n,
        height: n,
        data: vec![ground / scale; n * n],
    };
    let info = TerrainInfo::new(&heightmap, cell, scale, 0.0, None);
    assert!(info.sun_angle > 0.0, "the default sun is a disc");
    let source = Arc::new(TerrainSource::corners(heightmap, info));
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
    camera.fov_y = App::new(source.clone()).view().lock().unwrap().camera.fov_y;

    // The finest cascade's page, as `client/skirmish/src/shadows.rs`'s
    // `cascades` sizes it: the outer cascade's radius is the power of two
    // above 1.05 times the focus distance's coverage, the finest an
    // eighth of it, 2,048 texels across in pages of 64.
    let tan = (camera.fov_y * 0.5).tan();
    let diagonal = (tan * extent.width as f32 / extent.height as f32).hypot(tan);
    let size_log = (camera.distance * 1.8f32.hypot(2.8 * diagonal) * 1.05).log2();
    assert!(size_log.ceil() - size_log > 0.15, "the finest cascade at full weight");
    let page = size_log.ceil().exp2() / 128.0;
    // The light's axes (`light_basis`): x is level, so a step of the target
    // along it moves the cascades' focus along x alone.
    let sun_dir = sun::direction();
    let right = Vec3::Y.cross(sun_dir).normalize();
    let up = sun_dir.cross(right);
    let along = Vec2::new(right.x, right.z);
    let focus = |target: Vec2| Vec3::new(target.x, ground, target.y);
    let x0 = focus(camera.target).dot(right);
    // Where the finest origin's x rounds to the next page.
    let first = (x0 / page).round();
    let snap = (first + 0.5) * page;
    let step = 0.002f32;
    let at = |dx: f32| camera.target + along * (snap - x0 + dx);
    let y = focus(at(0.0)).dot(up) / page;
    assert!(
        (y - y.floor() - 0.5).abs() > 0.01,
        "the focus's y stays clear of its own snap"
    );
    let (before, beside, after) = (at(-0.5 * step), at(-1.5 * step), at(0.5 * step));
    for (name, target, pages) in [("before", before, 0.0), ("beside", beside, 0.0), ("after", after, 1.0)] {
        let x = focus(target).dot(right) / page;
        assert_eq!(x.round() - first, pages, "{name}: the finest origin's page");
    }

    // Two tall darts by the target: their shadows' far ends are wide
    // penumbrae (the filter is cut to 8 texels).
    let units = [
        (camera.target.x - 14.0, camera.target.y + 6.0, 0.0f32, 1.0f32, 16.0f32),
        (camera.target.x + 10.0, camera.target.y - 12.0, 1.0, 0.0, 12.0),
    ];
    let render = |target: Vec2, shadows: bool| -> Vec<u8> {
        let mut columns: [Vec<u32>; ATTRIBUTE_COUNT] = Default::default();
        columns[ATTR_VIEW].extend([0; 2]);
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
        let classes = vec![UnitClass {
            gamut: ae_render::colorspace::Gamut::Bt709,
            color: [0.45, 0.45, 0.45],
            floats: false,
        }];
        let mut app = App::new(source.clone()).with_units(UnitsSetup {
            still: Vec::new(),
            world: unit_world(1, columns, 0),
            looks: 0,
            posed: Vec::new(),
            capacity: 16,
            tick_hz: 30,
            classes,
            min_pixels: 6.0,
            models: Vec::new(),
        });
        if shadows {
            app = app.with_shadows();
        }
        {
            let view = app.view();
            let mut view = view.lock().unwrap();
            view.camera = Camera { target, ..camera };
            view.fog = false;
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
        let mut run = Headless::new(&gpu, &mut app, target_info, config).unwrap();
        run.frames(&mut app, 8).unwrap();
        run.wait().unwrap();
        run.finish().unwrap();
        let pixels = app.readback().unwrap();
        if let Ok(dir) = std::env::var("AE_TEST_CAPTURE_DIR") {
            let mut ppm = format!("P6\n{} {}\n255\n", extent.width, extent.height).into_bytes();
            ppm.extend(pixels.chunks(4).flat_map(|p| [p[0], p[1], p[2]]));
            let dx = (focus(target).dot(right) - snap) * 1000.0;
            let name = format!("noise-snap-{dx:+.0}mm-{}.ppm", shadows as u8);
            std::fs::write(std::path::Path::new(&dir).join(name), ppm).unwrap();
        }
        ae_render::thread::RenderApp::destroy(&mut app, &gpu);
        pixels
    };
    let plain = render(before, false);
    let (shot_before, shot_beside, shot_after) = (render(before, true), render(beside, true), render(after, true));

    // The penumbra: pixels between shade and sun.
    let luma = |p: &[u8], i: usize| p[i] as f32 * 0.3 + p[i + 1] as f32 * 0.59 + p[i + 2] as f32 * 0.11;
    let penumbra: Vec<usize> = (0..plain.len() / 4)
        .map(|k| k * 4)
        .filter(|&i| (0.35 * luma(&plain, i)..0.95 * luma(&plain, i)).contains(&luma(&shot_before, i)))
        .collect();
    let changed = |other: &[u8]| {
        penumbra
            .iter()
            .filter(|&&i| (0..3).any(|c| shot_before[i + c].abs_diff(other[i + c]) > 2))
            .count()
    };
    let (across, floor) = (changed(&shot_after), changed(&shot_beside));
    println!(
        "page {page} m; of {} penumbra pixels, {across} change across the finest cascade's snap, {floor} beside it",
        penumbra.len()
    );
    assert!(penumbra.len() > 300, "{} penumbra pixels", penumbra.len());
    assert!(
        across <= 2 * floor + penumbra.len() / 100,
        "the noise re-rolls at the snap: {across} of {} penumbra pixels change across it, {floor} beside it",
        penumbra.len()
    );
    assert_clean(&gpu);
}

/// The shadows' levels follow the receiver (`client/skirmish/src/shadows.rs`'s
/// `ShadowLod`, `shadow_pages.glsl`'s `shadowLodAt` and `shadowPick`): each
/// receiver blends the two levels around its pixel's footprint. A flat
/// 1,024 m map seen low across, darts on a 20 m grid, a tall one near the
/// camera against the distant ground (the silhouette: its fine pages
/// beside the ground's coarse ones). Each frame reads the sun mask (the lit
/// fraction), its levels' shares (`sun mask.levels`, with `shadows.stats`)
/// and the shadows' stats (`shadow_cache.glsl`'s: fallbacks, misses,
/// pages).
///  (a) the camera zooms toward the target at a fixed field of view,
///      across two octaves of the cascades;
///  (b) the field of view widens with the camera still;
///  (c) the target pans along the light's x across pages, the sun a disc
///      (the soft filter).
/// Checked: no lookup falls back or misses; the levels the GPU picks match
/// the formula (`expected_lod`) wherever the picked level covers, their
/// shares summing to 1; against the legacy selector's numbers (the finest
/// level that covers, measured before it was removed): at blend 0.5 a
/// twentieth or less of its jumps in the picked texel (over a quarter
/// octave a step), and at 0.5 and the default 0.125 no more steps of the
/// lit fraction over 0.25 and no larger worst step; the silhouette reads
/// fine levels, the ground behind it coarse ones. Printed: the pages
/// requested and the steps (docs/PLAN.md § Shadow levels follow the
/// receiver has them).
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn shadow_levels_follow_the_receiver() {
    use ae_render::terrain::camera::Camera;
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::terrain::sun;
    use ae_render::terrain::view::lod_view;
    use ae_render::thread::{Headless, TargetInfo};
    use ae_render::units::{UnitClass, UnitsSetup};
    use glam::{Mat4, Vec2, Vec3};

    let gpu = gpu();
    let (n, cell, scale, ground) = (257usize, 4.0f32, 100.0f32, 10.0f32);
    let heightmap = Heightmap {
        width: n,
        height: n,
        data: vec![ground / scale; n * n],
    };
    let info = TerrainInfo::new(&heightmap, cell, scale, 0.0, None);
    assert!(info.sun_angle > 0.0, "the default sun is a disc");
    let source = Arc::new(TerrainSource::corners(heightmap, info));
    let extent = vk::Extent2D {
        width: 640,
        height: 480,
    };
    let (w, h) = (extent.width as usize, extent.height as usize);
    let base = Camera {
        target: Vec2::new(512.0, 512.0),
        ground,
        distance: 160.0,
        yaw: 0.0,
        pitch: 0.55,
        fov_y: 0.8,
    };
    let toward_camera = |camera: &Camera| {
        let eye = camera.eye(|_| ground);
        (Vec2::new(eye.x, eye.z) - camera.target).normalize()
    };

    // Darts on a 20 m grid around the target, headings turning; the
    // silhouette (tall, near the camera) and a dart sunward of it casting
    // on it.
    let sun_dir = sun::direction();
    let toward_sun = Vec2::new(sun_dir.x, sun_dir.z).normalize();
    let mut units = Vec::new();
    for iz in -9..=9 {
        for ix in -9..=9 {
            let a = (ix * 7 + iz * 3) as f32 * 0.7;
            units.push((
                512.0 + ix as f32 * 20.0,
                512.0 + iz as f32 * 20.0,
                a.cos(),
                a.sin(),
                4.0f32,
            ));
        }
    }
    let near = base.target + toward_camera(&base) * 60.0;
    units.retain(|u| Vec2::new(u.0, u.1).distance(near) > 25.0);
    units.push((near.x, near.y, toward_sun.x, toward_sun.y, 12.0));
    let shade = near + toward_sun * 9.0;
    units.push((shade.x, shade.y, 1.0, 0.0, 6.0));
    let silhouette = units.len() - 2;

    let mut columns: [Vec<u32>; ATTRIBUTE_COUNT] = Default::default();
    columns[ATTR_VIEW].extend(vec![0; units.len()]);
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

    // The finest level's texel and the octave's weights, as
    // `shadows.rs`'s `cascades` sets them for a camera.
    let cascades = |camera: &Camera| -> (f32, f32, f32) {
        let tan = (camera.fov_y * 0.5).tan();
        let diagonal = (tan * w as f32 / h as f32).hypot(tan);
        let size_log = (camera.distance * 1.8f32.hypot(2.8 * diagonal) * 1.05).log2();
        let octave = size_log.ceil();
        let finest = 2.0 * (octave.exp2() / 8.0) / 2048.0;
        let coarsest = (2.0 * (size_log - (octave - 1.0))).clamp(0.0, 1.0);
        (finest, (octave - size_log).clamp(0.0, 1.0), coarsest)
    };
    // A camera's view-projection, as the renderer builds it.
    let view_proj = |camera: &Camera| lod_view(&source, camera, extent.width, extent.height).view_proj;
    // `shadowLodAt` for a ground point, at a blend (the floor: `shadows.rs`'s
    // `ShadowLod::floor`, the level whose coarse share is the fade's).
    let expected_lod = |camera: &Camera, vp: &Mat4, p: Vec3, band: f32| -> f32 {
        let (finest, fw, cw) = cascades(camera);
        let z = (*vp * p.extend(1.0)).w;
        let pixel = 2.0 * (camera.fov_y * 0.5).tan() / h as f32 * z;
        let slack = 2.0e-3;
        let floor = match fw < 1.0 {
            true => 0.5 - 0.5 * band + slack + (1.0 - fw) * (band - slack),
            false => 0.0,
        };
        (pixel / finest).log2().clamp(floor, 2.0 + cw)
    };

    // Ground points on a 1 m grid 200 m around the target (past the finest
    // level's reach, 64 m at 160 m), shadows included, not under a dart (a
    // pixel where a dart hides the ground is left out by its normal,
    // `Shot::ground`).
    let points: Vec<Vec3> = (0..=400)
        .flat_map(|iz| (0..=400).map(move |ix| Vec3::new(312.0 + ix as f32, ground, 312.0 + iz as f32)))
        .filter(|p| {
            units
                .iter()
                .all(|u| Vec2::new(u.0, u.1).distance(Vec2::new(p.x, p.z)) > 1.5 * u.4)
        })
        .collect();
    let pixel = |vp: &Mat4, p: Vec3| -> Option<usize> {
        let clip = *vp * p.extend(1.0);
        if clip.w <= 0.0 {
            return None;
        }
        let (u, v) = (
            (clip.x / clip.w * 0.5 + 0.5) * w as f32,
            (clip.y / clip.w * 0.5 + 0.5) * h as f32,
        );
        (u >= 4.0 && v >= 4.0 && u < w as f32 - 4.0 && v < h as f32 - 4.0).then(|| v as usize * w + u as usize)
    };

    struct Shot {
        lit: Vec<f32>,
        weights: Vec<[f32; 4]>,
        /// The pixel's receiver faces up (the ground: `sun_mask.glsl`'s
        /// folded normal at the octahedron's centre).
        ground: Vec<bool>,
        /// The history's stats and pages' counts (`SHADOW_STATS_WORD` on;
        /// 29: the pages derived at level 1).
        stats: [u32; 32],
    }
    // A selector's frames: one app, the camera of each step in turn.
    let run = |settings: &str, cameras: &[Camera]| -> Vec<Shot> {
        let classes = vec![UnitClass {
            gamut: ae_render::colorspace::Gamut::Bt709,
            color: [0.45, 0.45, 0.45],
            floats: false,
        }];
        let mut app = App::new(source.clone())
            .with_units(UnitsSetup {
                still: Vec::new(),
                world: unit_world(1, columns.clone(), 0),
                looks: 0,
                posed: Vec::new(),
                capacity: 512,
                tick_hz: 30,
                classes,
                min_pixels: 0.0,
                models: Vec::new(),
            })
            .with_shadows()
            .with_probe("sun mask")
            .with_probe("sun mask.levels")
            .with_probe("shadows.history");
        app.settings = format!("shadows.stats=1\n{settings}");
        {
            let view = app.view();
            let mut view = view.lock().unwrap();
            view.camera = cameras[0];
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
        let mut run = Headless::new(&gpu, &mut app, target, config).unwrap();
        let mut shots = Vec::new();
        for (i, camera) in cameras.iter().enumerate() {
            app.view().lock().unwrap().camera = *camera;
            run.frames(&mut app, if i == 0 { 6 } else { 3 }).unwrap();
            run.wait().unwrap();
            let mask = app.probed_named("sun mask").unwrap();
            let tint = app.probed_named("sun mask.levels").unwrap();
            let history = app.probed_named("shadows.history").unwrap();
            let word = |b: &[u8], i: usize| u32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap());
            let half = |i: usize| f16_to_f32(u16::from_le_bytes([tint[i * 2], tint[i * 2 + 1]]));
            shots.push(Shot {
                lit: (0..w * h).map(|k| f32::from_bits(word(&mask, k * 2))).collect(),
                weights: (0..w * h)
                    .map(|k| [half(k * 4), half(k * 4 + 1), half(k * 4 + 2), half(k * 4 + 3)])
                    .collect(),
                ground: (0..w * h)
                    .map(|k| {
                        let folded = word(&mask, k * 2 + 1) >> 16;
                        let (x, y) = (folded & 0xff, (folded >> 8) & 0xff);
                        x.abs_diff(128) <= 2 && y.abs_diff(128) <= 2
                    })
                    .collect(),
                stats: core::array::from_fn(|k| word(&history, 36 + k)),
            });
            if let (Ok(dir), true) = (std::env::var("AE_TEST_CAPTURE_DIR"), i == 0) {
                let pixels = app.readback().unwrap();
                let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
                ppm.extend(pixels.chunks(4).flat_map(|p| [p[0], p[1], p[2]]));
                let name = format!("shadow-lod-{}.ppm", settings.replace(['\n', '=', '.'], "_"));
                std::fs::write(std::path::Path::new(&dir).join(name), ppm).unwrap();
            }
        }
        run.finish().unwrap();
        ae_render::thread::RenderApp::destroy(&mut app, &gpu);
        shots
    };

    let level = |weights: [f32; 4]| weights[1] + 2.0 * weights[2] + 3.0 * weights[3];
    // The LOD view's white: no level (past the coarsest's reach).
    let none = |weights: [f32; 4]| weights == [1.0; 4];
    // Within `frac` of the coarsest level's reach around the focus (its
    // light space's square holds the world's square of half its side over
    // the square root of 2). Past 70%, the coarsest level fades to lit
    // (`sampleShadowLevel`) over a band that moves with the zoom and
    // doubles with the cascades, in either selector.
    let inside = |camera: &Camera, p: Vec3, frac: f32| {
        let focus = Vec3::new(camera.target.x, ground, camera.target.y);
        (p - focus).abs().max_element() < frac * cascades(camera).0 * 8192.0 / 2.0f32.sqrt()
    };
    // The picked texel at a pixel, as log2 of metres: the finest level's
    // doubled by the picked level.
    let picked = |camera: &Camera, shot: &Shot, i: usize| cascades(camera).0.log2() + level(shot.weights[i]);

    // A sweep at blend `band`: every lookup answered, the GPU's levels the
    // formula's, the shares summing to 1. Prints the pages. Returns the
    // point steps (within 70% of the coarsest level's reach, on the ground
    // both frames) whose picked texel moved over a quarter octave, those
    // whose lit fraction moved over 0.25, and its worst step.
    let check = |name: &str, cameras: &[Camera], band: f32| -> (usize, usize, f32) {
        let shots = [run(&format!("shadows.blend={band}\n"), cameras)];
        let vps: Vec<Mat4> = cameras.iter().map(view_proj).collect();
        let mut moves = [(0usize, 0usize, 0.0f32); 1];
        for ((mode, shots), moves) in ["receiver"].iter().zip(&shots).zip(&mut moves) {
            let fallbacks: u32 = shots.iter().map(|s| s.stats[0]).sum();
            let misses: u32 = shots.iter().map(|s| s.stats[1]).sum();
            let views: Vec<u32> = shots.iter().map(|s| s.stats[2]).collect();
            let requested: Vec<u32> = shots.iter().map(|s| s.stats[3]).collect();
            let unbacked: u32 = shots.iter().map(|s| s.stats[5]).sum();
            let mean = |v: &[u32]| v.iter().sum::<u32>() as f32 / v.len() as f32;
            let (mut jumps, mut flips, mut moved, mut pairs) = (0usize, 0usize, 0usize, 0usize);
            let mut lit_steps = Vec::new();
            let mut worst_level = 0.0f32;
            for k in 1..shots.len() {
                for &p in &points {
                    let (Some(a), Some(b)) = (pixel(&vps[k - 1], p), pixel(&vps[k], p)) else {
                        continue;
                    };
                    if !(shots[k - 1].ground[a] && shots[k].ground[b])
                        || none(shots[k - 1].weights[a])
                        || none(shots[k].weights[b])
                        || !(inside(&cameras[k - 1], p, 0.7) && inside(&cameras[k], p, 0.7))
                    {
                        continue;
                    }
                    pairs += 1;
                    let step = (picked(&cameras[k], &shots[k], b) - picked(&cameras[k - 1], &shots[k - 1], a)).abs();
                    worst_level = worst_level.max(step);
                    jumps += usize::from(step > 0.25);
                    let d = (shots[k].lit[b] - shots[k - 1].lit[a]).abs();
                    flips += usize::from(d > 0.25);
                    moved += usize::from(d > 0.05);
                    lit_steps.push(d);
                }
            }
            lit_steps.sort_by(f32::total_cmp);
            let worst_lit = lit_steps.last().copied().unwrap_or(0.0);
            println!(
                "{name}, {mode}: pages with view requests {:.0} (from {} to {}), requested {:.0} (from {} to {}); \
                 {fallbacks} fallbacks, {misses} misses, {unbacked} unbacked; of {pairs} point steps, \
                 {jumps} move the picked texel over a quarter octave (worst {worst_level:.2}), {flips} the lit \
                 fraction over 0.25, {moved} over 0.05 (worst {worst_lit:.3})",
                mean(&views),
                views.iter().min().unwrap(),
                views.iter().max().unwrap(),
                mean(&requested),
                requested.iter().min().unwrap(),
                requested.iter().max().unwrap(),
            );
            assert_eq!(
                (fallbacks, misses, unbacked),
                (0, 0, 0),
                "{name}, {mode}: every lookup answered"
            );
            *moves = (jumps, flips, worst_lit);
        }
        // The receiver's levels: the formula's where the picked levels
        // cover (the points within 70% of the reach of the finest level
        // the formula picks).
        let shots = &shots[0];
        let (mut checked, mut worst, mut sums, mut worst_sum) = (0usize, 0.0f32, 0usize, 0.0f32);
        for ((camera, vp), shot) in cameras.iter().zip(&vps).zip(shots) {
            let (finest, _, _) = cascades(camera);
            let focus = Vec3::new(camera.target.x, ground, camera.target.y);
            for &p in &points {
                let Some(i) = pixel(vp, p) else { continue };
                if !shot.ground[i] {
                    continue;
                }
                // Each level's share (none past the coarsest's reach).
                if none(shot.weights[i]) {
                    continue;
                }
                sums += 1;
                worst_sum = worst_sum.max((shot.weights[i].iter().sum::<f32>() - 1.0).abs());
                let want = expected_lod(camera, vp, p, band);
                let reach = finest * 1024.0 * want.floor().exp2();
                // The blend's band (`shadowBlendShare`): the coarse share
                // rising over its middle of the step.
                let slack = 2.0e-3;
                let blended =
                    want.floor() + ((want.fract() - (0.5 - 0.5 * band) - slack) / (band - slack)).clamp(0.0, 1.0);
                if (p - focus).abs().max_element() > 0.7 * reach / 2.0f32.sqrt() {
                    continue;
                }
                checked += 1;
                worst = worst.max((level(shot.weights[i]) - blended).abs());
            }
        }
        println!(
            "{name}: the picked level against the formula at {checked} points: worst {worst:.4}; the shares' sum off \
             1 by {worst_sum:.4} at worst ({sums} points)"
        );
        assert!(checked > 1000, "{name}: {checked} points checked");
        // The band's slope (1 / band) scales the LOD's roundoff.
        assert!(
            worst < 0.02 / band,
            "{name}: the GPU's level is {worst} off the formula"
        );
        assert!(
            worst_sum < 0.01,
            "{name}: the levels' shares sum to 1 off by {worst_sum}"
        );
        moves[0]
    };
    // Against the legacy selector (the finest level that covers), measured
    // on this scene before it was removed (2026-12-11; 640x480): per sweep
    // its jumps of the picked texel over a quarter octave, its lit steps
    // over 0.25 and its worst lit step. At blend 0.5 the receiver makes a
    // twentieth of its jumps or fewer; at 0.5 and at the default 0.125 no
    // more lit steps and no larger worst step. The default blend switches
    // levels over an eighth of each step, so its picked texel jumps more
    // (75,757 in the zoom), but its lit fraction steps less (12 over 0.25,
    // worst 0.60). Measured then at 0.5: 663 jumps, 18 lit steps (zoom);
    // 250, 15 (field of view); 0, 59 (pan). The lit fraction also steps
    // where the level holds (a far pixel's ground point crossing an edge as
    // the view moves, the sun mask's screen-space blur).
    let no_worse =
        |name: &str, (jumps, flips, worst): (usize, usize, f32), legacy: (usize, usize, f32), blend: bool| {
            if blend {
                assert!(
                    jumps * 20 <= legacy.0,
                    "{name}: the picked texel jumps at {jumps} point steps, {} with the legacy selector",
                    legacy.0
                );
            }
            assert!(
                flips <= legacy.1 && worst <= legacy.2,
                "{name}: {flips} lit steps over 0.25 (worst {worst}), {} (worst {}) with the legacy selector",
                legacy.1,
                legacy.2
            );
        };

    // (a) Zooming in at a fixed field of view, 220 m to 85 m in 4% steps:
    // the cascades double at 183 m and 91 m.
    let zoom: Vec<Camera> = (0..24)
        .map(|k| Camera {
            distance: 220.0 * 0.96f32.powi(k),
            ..base
        })
        .collect();
    let legacy = (40_040, 48, 0.981);
    no_worse("zoom", check("zoom", &zoom, 0.5), legacy, true);
    no_worse(
        "zoom, blend 0.125",
        check("zoom, blend 0.125", &zoom, 0.125),
        legacy,
        false,
    );
    // (b) Widening the field of view with the camera still: 0.6 to 1.0 rad.
    let fov: Vec<Camera> = (0..21)
        .map(|k| Camera {
            fov_y: 0.6 + 0.02 * k as f32,
            ..base
        })
        .collect();
    let legacy = (65_104, 26, 0.996);
    no_worse("fov", check("fov", &fov, 0.5), legacy, true);
    no_worse(
        "fov, blend 0.125",
        check("fov, blend 0.125", &fov, 0.125),
        legacy,
        false,
    );
    // (c) Panning along the light's x by 0.5 m, 30 m in all: 4 pages of
    // the finest level.
    let right = Vec3::Y.cross(sun_dir).normalize();
    let along = Vec2::new(right.x, right.z).normalize();
    let pan: Vec<Camera> = (0..60)
        .map(|k| Camera {
            target: base.target + along * (0.5 * k as f32),
            ..base
        })
        .collect();
    let legacy = (8_890, 141, 1.0);
    no_worse("pan", check("pan", &pan, 0.5), legacy, true);
    no_worse(
        "pan, blend 0.125",
        check("pan, blend 0.125", &pan, 0.125),
        legacy,
        false,
    );
    // The silhouette: its pixels read fine levels, the ground behind it
    // coarse ones, every lookup answered.
    let cameras = [base];
    let base_vp = view_proj(&base);
    let [shot] = &run("", &cameras)[..] else { unreachable!() };
    let (x, z, _, _, r) = units[silhouette];
    let (mut on, mut levels) = (0usize, 0.0f32);
    for dy in 0..20 {
        for dx in -6..=6 {
            let p = Vec3::new(x + dx as f32 * r / 8.0, ground + dy as f32 * r / 24.0, z);
            let Some(i) = pixel(&base_vp, p) else { continue };
            if shot.weights[i] == [0.0; 4] || shot.ground[i] {
                continue;
            }
            on += 1;
            levels += level(shot.weights[i]);
        }
    }
    let behind = points
        .iter()
        .filter_map(|&p| pixel(&base_vp, p).map(|i| (p, i)))
        .filter(|&(p, i)| shot.ground[i] && expected_lod(&base, &base_vp, p, 0.125) >= 2.5)
        .map(|(_, i)| level(shot.weights[i]))
        .fold(0.0f32, f32::max);
    println!(
        "the silhouette: {on} pixels, mean level {:.2}; the far ground's coarsest level {behind:.2}; stats {:?}",
        levels / on.max(1) as f32,
        shot.stats,
    );
    assert!(on > 30, "{on} silhouette pixels");
    assert!(levels / (on as f32) < 2.0, "the silhouette reads fine levels");
    assert!(behind > 2.5, "the far ground reads coarse levels");
    assert_eq!(shot.stats[..2], [0, 0], "the silhouette's lookups answered");

    // Level 1's pages over level 0's backed ones are derived from them
    // (`shadow_derive.comp`; the history's word 65) in the zoom.
    let derived: u32 = run("", &zoom).iter().map(|s| s.stats[29]).sum();
    println!("the zoom: {derived} level-1 pages derived");
    assert!(derived > 0, "level-1 pages derived");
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
/// straight above. Material boundary: sand cells left of x = 32, stony
/// ground right of it; with the tileset the boundary meanders and frays (the
/// switch column varies across rows by many pixels) but stays within a
/// band of the cell boundary as wide as the warp plus the bilinear cell;
/// with the palette the same boundary is a straight line. Cliffs: a ramp
/// that steepens past the cliff threshold between two flats shows the
/// cliff layer where it is steep and sand on the flats, with an irregular
/// edge.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn tileset_boundaries_are_irregular_and_bounded() {
    let gpu = gpu();
    let t = Arc::new(tilesets::mars());
    // LAYER_COLORS in terrain.frag: sand (layer 0), stones (4), rock (2).
    let (sand, stones, rock) = (
        srgb_bytes([0.10, 0.75, 0.10]),
        srgb_bytes([0.15, 0.35, 0.95]),
        srgb_bytes([0.95, 0.85, 0.25]),
    );
    assert_eq!([0, 2].map(|m| t.materials[m].ground), [0, 4], "sand and stony ground");

    let split = |x: usize, _: usize| if x < 32 { 0 } else { 2 };
    // Zoomed in on the boundary: about 14 px per cell.
    let (pixels, project) = tileset_scene(&gpu, |_, _| 50.0, split, Some(t.clone()), true, 200.0, None);
    let rows = 4..236;
    let start = project(200.0, 256.0, 50.0).0.max(0.0) as u32;
    let cols = switch_columns(&pixels, rows.clone(), start, sand, stones);
    assert_eq!(cols.len(), rows.len(), "every row crosses from sand to stones");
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
        nearest(&pixels[((v as u32 * 320 + u as u32) * 4) as usize..], &[sand, rock])
    };
    for y in [160.0, 256.0, 352.0] {
        assert_eq!(class(64.0, y, 0.0), 0, "sand on the low flat");
        assert_eq!(class(360.0, y, 196.0), 1, "rock where the ramp is steep");
        assert_eq!(class(456.0, y, 256.0), 0, "sand on the top flat");
    }
    // Where the ramp turns to rock, the switch column varies along it.
    let (top, bottom) = (project(160.0, 96.0, 0.0).1 as u32, project(160.0, 416.0, 0.0).1 as u32);
    let cols = switch_columns(
        &pixels,
        top.min(bottom)..top.max(bottom),
        project(64.0, 256.0, 0.0).0 as u32,
        sand,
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

/// A map shows the materials it names and nothing else: the author's
/// guarantee (`docs/tilesets.md`). On a low flat, a medium slope, a cliff and
/// a high flat, each material of the game's `mars` (the committed files)
/// shows its ground layer, and its cliff layer on the cliff, wherever the
/// land would suit another. Then the colours: a set of one plain layer that
/// declares no effect is one colour on every flat, beside the cliff too, and
/// each effect shows only once it is declared.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn a_map_shows_the_materials_it_names_and_nothing_else() {
    use ae_render::terrain::tileset;
    let gpu = gpu();
    let t = Arc::new(tilesets::mars());
    assert!(t.baked.is_some());
    // By cells: flat to 24, 0.45 m a metre to 34, 2 m a metre to 38, flat.
    let height = |x: usize, _: usize| {
        let x = x as f32;
        (x.clamp(24.0, 34.0) - 24.0) * 3.6 + (x.clamp(34.0, 38.0) - 34.0) * 16.0
    };
    // LAYER_COLORS in terrain.frag, in the set's order of layers.
    let colours = [
        [0.10, 0.75, 0.10],
        [0.05, 0.35, 0.10],
        [0.95, 0.85, 0.25],
        [0.55, 0.55, 0.60],
        [0.15, 0.35, 0.95],
        [0.90, 0.45, 0.10],
        [0.45, 0.25, 0.10],
        [0.95, 0.10, 0.85],
        [0.10, 0.85, 0.80],
        [0.95, 0.95, 0.95],
    ]
    .map(srgb_bytes);
    assert_eq!(t.layers.len(), colours.len());
    // The pixels over the middle rows of `cells` (columns).
    let over = |project: &dyn Fn(f32, f32, f32) -> (f32, f32), cells: std::ops::Range<usize>| -> Vec<usize> {
        let at = |x: usize, y: usize| {
            let (u, v) = project(x as f32 * 2.0, y as f32 * 2.0, height(x / 4, 0));
            (v as u32 * 320 + u as u32) as usize * 4
        };
        (cells.start * 4..cells.end * 4)
            .flat_map(|x| (12 * 4..52 * 4).map(move |y| (x, y)))
            .map(|(x, y)| at(x, y))
            .collect()
    };
    for (id, m) in t.materials.iter().enumerate() {
        let (pixels, project) = tileset_scene(&gpu, height, |_, _| id as u8, Some(t.clone()), true, 640.0, None);
        for (place, cells, layer, least) in [
            ("low flat", 4..16, m.ground, 0.99),
            ("slope", 27..32, m.ground, 0.95),
            ("cliff", 35..37, m.cliff, 0.95),
            ("high flat", 44..60, m.ground, 0.99),
        ] {
            let at = over(&project, cells);
            let own = at
                .iter()
                .filter(|&&i| nearest(&pixels[i..], &colours) == layer as usize)
                .count();
            let share = own as f32 / at.len() as f32;
            assert!(share >= least, "{} on the {place}: {share:.3} is its own layer", m.name);
        }
    }

    // One grey layer without relief, and nothing declared over it.
    let plain = tilesets::plain();
    // The widest difference of a channel over both flats, as near the slope
    // and the cliff's rim as their smoothed normals allow (two, three cells).
    let spread = |t: &tileset::Tileset| {
        let (pixels, project) = tileset_scene(&gpu, height, |_, _| 0, Some(Arc::new(t.clone())), false, 640.0, None);
        let mut at = over(&project, 4..22);
        at.extend(over(&project, 41..60));
        (0..3)
            .map(|c| {
                let values = at.iter().map(|&i| pixels[i + c]);
                values.clone().max().unwrap() - values.min().unwrap()
            })
            .max()
            .unwrap()
    };
    let bare = spread(&plain);
    let [mut tinted, mut varied] = [plain.clone(), plain.clone()];
    (tinted.relief_tint, varied.macro_variation.0) = (1.0, 0.2);
    let [tinted, varied] = [tinted, varied].map(|t| spread(&t));
    eprintln!("spread on the flats: bare {bare}, relief tint {tinted}, varied {varied}");
    assert!(bare <= 3, "nothing declared, nothing drawn: {bare}");
    assert!(varied > bare + 8 && tinted > bare + 8);
    assert_clean(&gpu);
}

/// Anti-tiling on flat fields of two of `mars`'s layers, the rippled sand
/// (directional: its versions are shifted) and the road's pebbles (rotated
/// too), from straight above.
/// Without anti-tiling the image correlates with itself
/// shifted by one repeat (above its correlation at 1.5 repeats, the broad
/// variation's share); with it much less, while the mean and the
/// contrast (standard deviation) stay close, as the variance-preserving
/// blend promises.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn anti_tiling_breaks_the_repeat_and_keeps_the_contrast() {
    use ae_render::terrain::tileset;
    let gpu = gpu();
    let on = tilesets::mars();
    for name in ["rippled sand", "road"] {
        let material = on.materials.iter().position(|m| m.name == name).unwrap();
        let layer = on.materials[material].ground as usize;
        let repeat = on.layers[layer].settings.tile_size;
        let shot = |t: tileset::Tileset| {
            let (pixels, project) = tileset_scene(
                &gpu,
                |_, _| 50.0,
                |_, _| material as u8,
                Some(Arc::new(t)),
                false,
                240.0,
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
            "{name}: period {period:.1} px; correlation at one repeat above the baseline {c_off:.3} off, {c_soft:.3} at degree 0.1, {c_on:.3} on (baselines {:.3}, {:.3}, {:.3});",
            base(&luma_off),
            base(&luma_soft),
            base(&luma_on)
        );
        eprintln!("  mean {mean_off:.1} / {mean_on:.1}; sd {sd_off:.2} / {sd_on:.2}");
        assert!(c_off > 0.3, "without anti-tiling the field repeats: {c_off:.3}");
        assert!(
            c_soft < c_off * 0.7 && c_soft > c_on,
            "a tenth of the degree is partway: {c_soft:.3} against {c_off:.3} off and {c_on:.3} on"
        );
        assert!(
            c_on < c_off * 0.4,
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

/// A layer with a `height` shades itself: ridges of a known height, straight
/// along z, darken the ground on the side away from the sun, as far as its
/// slope says, and nothing else, whatever the decals' relief mode. A layer at
/// height 0 and `terrain.relief=0` draw the same bytes.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn a_layers_height_shades_it_from_the_sun() {
    let gpu = gpu();
    const HEIGHT: f32 = 6.0;
    let ridges = |height: f32| {
        let mut t = tilesets::plain();
        let size = t.size as usize;
        t.layers[0].settings.height = height;
        // The first half of each repeat stands, the second lies `height` lower.
        for (i, texel) in t.layers[0].albedo.chunks_mut(4).enumerate() {
            texel[3] = if i % size < size / 2 { 255 } else { 0 };
        }
        t.validate().unwrap();
        t
    };
    let repeat = ridges(HEIGHT).layers[0].settings.tile_size;
    let shot = |height: f32, settings: &'static str| {
        tileset_scene_with(
            &gpu,
            |_, _| 50.0,
            |_, _| 0,
            Some(Arc::new(ridges(height))),
            None,
            false,
            90.0,
            None,
            settings,
        )
    };
    let (on, project) = shot(HEIGHT, "");
    let (off, _) = shot(HEIGHT, "terrain.relief=0\n");
    let (flat, _) = shot(0.0, "");
    let (rcsm, _) = shot(HEIGHT, "decals.relief=2\n");
    capture("layer-shadows", &on, 320, 240);
    assert!(off == flat, "a layer at height 0 has no shadow");
    assert!(on == rcsm, "the decals' relief mode changes nothing");
    // The world x at each column of the picture (yaw 0, from above).
    let (x0, x1) = (project(240.0, 256.0, 50.0).0, project(272.0, 256.0, 50.0).0);
    let world = |x: usize| 240.0 + (x as f32 + 0.5 - x0) / (x1 - x0) * 32.0;
    // `sun_direction` of the module: from -x, so a ridge's shadow lies on +x.
    let reach = HEIGHT * 0.5 / 0.55;
    let texel = repeat / 16.0;
    let (mut dark, mut lit) = ([0u32; 2], [0u32; 2]);
    for (i, (a, b)) in off.chunks(4).zip(on.chunks(4)).enumerate() {
        assert!(b[1] <= a[1] + 1, "a shadow only darkens: {a:?} -> {b:?}");
        let past = world(i % 320).rem_euclid(repeat) - repeat / 2.0;
        let shaded = u32::from(a[1] > b[1] + 20);
        if past > texel && past < reach - texel {
            dark[0] += shaded;
            dark[1] += 1;
        } else if past < -texel || past > reach + texel {
            lit[0] += shaded;
            lit[1] += 1;
        }
    }
    println!("shaded: {dark:?} of the ridges' shadow, {lit:?} of the rest");
    assert!(dark[0] as f32 > 0.9 * dark[1] as f32, "the ridges' shadow: {dark:?}");
    assert!((lit[0] as f32) < 0.01 * lit[1] as f32, "the rest stays lit: {lit:?}");
    assert_clean(&gpu);
}

/// A map's own colours (`Ground::with_tint`) are what its ground shows: a layer
/// gives its texels' differences from its mean and not its colour, and a cliff
/// shows the colours' broad tone.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn a_maps_own_colours_show_through_its_layers() {
    let gpu = gpu();
    const SIDE: usize = 128;
    let tint = |colour: &dyn Fn(usize) -> [u8; 3]| {
        let mut row: Vec<[u8; 3]> = (0..SIDE).map(colour).collect();
        let mut image: Option<ae_model::ktx::Image> = None;
        loop {
            let n = row.len();
            let rgba: Vec<u8> = (0..n * n)
                .flat_map(|i| [row[i % n][0], row[i % n][1], row[i % n][2], 255])
                .collect();
            let level = ae_gltf::textures::bc7(&rgba, n as u32, n as u32, true, false).unwrap();
            match &mut image {
                None => image = Some(level),
                Some(i) => i.levels.extend(level.levels),
            }
            if n == 1 {
                break;
            }
            row = (0..n / 2)
                .map(|i| std::array::from_fn(|c| row[2 * i][c].midpoint(row[2 * i + 1][c])))
                .collect();
        }
        let bytes = ae_model::ktx::write(&image.unwrap(), false).unwrap();
        Some(Arc::new(ae_render::scene::ground::load_tint(&bytes).unwrap()))
    };
    let layer = |grey: u8| {
        let mut t = tilesets::plain();
        t.layers[0].albedo.chunks_mut(4).for_each(|p| p[..3].fill(grey));
        Some(Arc::new(t))
    };
    let shot = |set, tint, steep: f32| {
        let ground = move |_: usize, y: usize| 50.0 + y as f32 * steep;
        tileset_scene_with(&gpu, ground, |_, _| 0, set, tint, false, 500.0, None, "").0
    };
    let near = |a: &[u8], b: &[u8], by: u8| a.iter().zip(b).all(|(a, b)| a.abs_diff(*b) <= by);

    // Of the layer's own colour everywhere, it changes nothing.
    let plain = shot(layer(120), None, 0.0);
    let same = shot(layer(120), tint(&|_| [120; 3]), 0.0);
    assert!(near(&plain, &same, 2), "the layer's own colour as the map's");

    // And so in BC1: 15 of 31 and 30 of 63 steps.
    let of = |format, block: &[u8]| {
        let levels = (0..8).map(|l| block.repeat((SIDE >> l).div_ceil(4).pow(2))).collect();
        let (width, height) = (SIDE as u32, SIDE as u32);
        Some(Arc::new(ae_model::ktx::Image {
            format,
            width,
            height,
            levels,
        }))
    };
    let grey = (15u16 << 11 | 30 << 5 | 15).to_le_bytes();
    let bc1 = of(
        ae_model::ktx::Format::BC1_SRGB,
        &[grey[0], grey[1], grey[0], grey[1], 0, 0, 0, 0],
    );
    assert!(
        near(
            &shot(layer(120), bc1, 0.0),
            &shot(layer(120), tint(&|_| [123, 121, 123]), 0.0),
            2
        ),
        "BC1"
    );

    // Red in the west and blue in the east, whatever the layer's grey.
    let halves = |x: usize| if x < SIDE / 2 { [150, 60, 60] } else { [60, 60, 150] };
    let (dark, light) = (
        shot(layer(70), tint(&halves), 0.0),
        shot(layer(180), tint(&halves), 0.0),
    );
    capture("map-colours", &dark, 320, 240);
    assert!(near(&dark, &light, 2), "a layer's own colour does not show");
    let at = |p: &[u8], x: usize| -> [i32; 3] {
        let i = (120 * 320 + x) * 4;
        [p[i], p[i + 1], p[i + 2]].map(i32::from)
    };
    let (west, east) = (at(&dark, 100), at(&dark, 220));
    println!("west {west:?}, east {east:?}");
    assert!(west[0] > west[2] + 40, "red in the west: {west:?}");
    assert!(east[2] > east[0] + 40, "blue in the east: {east:?}");

    // Of a layer's own hues (red and green halves, as bright as that grey) none shows.
    let hues = {
        let mut t = tilesets::plain();
        for (i, p) in t.layers[0].albedo.chunks_mut(4).enumerate() {
            p[..3].copy_from_slice(if i % 16 < 8 { &[200, 60, 60] } else { &[60, 125, 60] });
        }
        Some(Arc::new(t))
    };
    let (hues, grey) = (
        shot(hues, tint(&|_| [120; 3]), 0.0),
        shot(layer(111), tint(&|_| [120; 3]), 0.0),
    );
    assert!(near(&hues, &grey, 3), "a layer's own hues show");

    // Stripes two texels wide show on flat ground and not on a cliff.
    let stripes = |x: usize| if (x / 2).is_multiple_of(2) { [160; 3] } else { [60; 3] };
    let spread = |steep: f32| {
        let p = shot(layer(120), tint(&stripes), steep);
        let row: Vec<i32> = (130..190).map(|x| at(&p, x)[1]).collect();
        row.iter().max().unwrap() - row.iter().min().unwrap()
    };
    let (flat, cliff) = (spread(0.0), spread(16.0));
    println!("stripes: {flat} on flat ground, {cliff} on a cliff");
    assert!(flat > 40 && cliff < 12, "{flat} on flat ground, {cliff} on a cliff");
    assert_clean(&gpu);
}

/// The surface may tint or distort the shore, but it must not replace
/// sand on the left and rock on the right with an unrelated texture.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn submerged_materials_survive_zoom_and_surface_toggle() {
    use ae_render::thread::Headless;
    let gpu = gpu();
    let cells = CellArray::new((256, 256), |_, _| -1.5, |x, _| if x < 128 { 0 } else { 3 });
    let map = TerrainSource::cells(Arc::new(cells), 8.0, None, Some(0.0));
    let mut app = App::new(Arc::new(map))
        .with_tileset(Arc::new(tilesets::mars()))
        .with_water()
        .with_water_tiers(WaterTiers {
            refract: true,
            waves: true,
            ..Default::default()
        });
    let view = app.view();
    {
        let mut v = view.lock().unwrap();
        v.camera.target = glam::Vec2::splat(1024.0);
        v.camera.pitch = 1.55;
        v.time = Some(0.0);
        v.fog = false;
    }
    let mut headless = Headless::new(&gpu, &mut app, target(256, 192), config()).unwrap();
    let mut samples = Vec::new();
    for distance in [120, 240, 480, 960] {
        view.lock().unwrap().camera.distance = distance as f32;
        for water in [false, true] {
            view.lock().unwrap().water = water;
            headless.frames(&mut app, 6).unwrap();
            headless.wait().unwrap();
            let pixels = app.readback().unwrap();
            capture(&format!("shelf-{distance}-{water}"), &pixels, 256, 192);
            // Sample two strips well away from the warped boundary.
            let red = |x: usize| {
                let sum: u32 = (48..144)
                    .map(|y| {
                        let start = (y * 256 + x) * 4;
                        pixels[start..start + 32 * 4]
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|p| u32::from(p[0]))
                            .sum::<u32>()
                    })
                    .sum();
                sum / (96 * 32)
            };
            samples.push((distance, water, red(24), red(200)));
        }
    }
    RenderApp::destroy(&mut app, &gpu);
    drop(headless);
    assert_clean(&gpu);
    for (distance, water, sand, rock) in samples {
        assert!(
            sand > rock + 10,
            "at {distance} m with surface {water}: sand {sand}, rock {rock}"
        );
    }
}

/// An even shelf viewed from above. At about five metres per pixel the
/// weed beds should read as a subtle tint, without a second population
/// of dark pixels or bright bands of repeated breaking waves.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn distant_shelf_filters_weeds_and_breakers() {
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::thread::run_headless;

    let gpu = gpu();
    let (heights, scale, offset) = Heightmap::from_cells((256, 256), |_, _| -0.75, None);
    let info = TerrainInfo::new(&heights, 8.0, scale, offset, Some(0.0));
    let mut app = App::new(Arc::new(TerrainSource::corners(heights, info)))
        .with_water()
        .with_water_tiers(WaterTiers {
            waves: true,
            refract: true,
            ..Default::default()
        });
    {
        let view = app.view();
        let mut v = view.lock().unwrap();
        v.camera.target = glam::Vec2::splat(1024.0);
        v.camera.distance = 1200.0;
        v.camera.pitch = 1.55;
        v.camera.fov_y = 0.8;
        v.time = Some(0.0);
        v.fog = false;
    }
    run_headless(&gpu, &mut app, target(192, 192), 12, config()).unwrap();
    let pixels = app.readback().unwrap();
    RenderApp::destroy(&mut app, &gpu);
    assert_clean(&gpu);
    capture("distant_shelf", &pixels, 192, 192);
    let mut red: Vec<_> = pixels.as_chunks::<4>().0.iter().map(|p| p[0]).collect();
    red.sort_unstable();
    let low = red[red.len() / 20];
    let high = red[red.len() * 19 / 20];
    assert!(
        low > 50 && high < 245 && high - low < 22,
        "shelf red codes {low}..{high}"
    );
}

/// The M16.2 coast fixture renders (criterion 4): the map
/// `ae-tool map-export coast` writes, at 512 cells, from the navigation
/// crate's own generator, with its water surface. The seaward half reads blue under the
/// water and the landward half green, and the surface changes the frame.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn coast_fixture_renders() {
    use ae_render::terrain::view::TerrainSource;
    use ae_render::thread::{TargetInfo, run_headless};
    use glam::Vec2;

    let gpu = gpu();
    let terrain = ae_nav::scenario::coast_terrain(512);
    let water = Some(terrain.water_level() as f32 * 0.1);
    let source = Arc::new(TerrainSource::cells(
        nav_cells(&terrain),
        terrain.geom.cell_size,
        None,
        water,
    ));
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
/// case (the sky, converted into the working space and back by the
/// tonemap): a camera looking up sees only it, and the default curve's clamp
/// is a linear read.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn bt2020_unlit_content_reaches_sdr_within_one_code() {
    use ae_render::colorspace::WorkingSpace;
    use ae_render::scene::game::ToneParams;
    use ae_render::terrain::heightmap::Heightmap;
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
    let info = TerrainInfo::new(&heightmap, 8.0, 100.0, 0.0, None);
    let source = Arc::new(TerrainSource::corners(heightmap, info));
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
            // Up: the sky fills the frame, no terrain.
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
    use ae_render::terrain::heightmap::Heightmap;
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
    let info = TerrainInfo::new(&heightmap, 8.0, 100.0, 0.0, None);
    let source = Arc::new(TerrainSource::corners(heightmap, info));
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
    use ae_render::terrain::heightmap::Heightmap;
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
    let info = TerrainInfo::new(&heightmap, 8.0, 100.0, 0.0, None);
    let source = Arc::new(TerrainSource::corners(heightmap, info));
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
    use ae_render::terrain::heightmap::Heightmap;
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
    let info = TerrainInfo::new(&heightmap, 8.0, 100.0, 0.0, None);
    let source = Arc::new(TerrainSource::corners(heightmap, info));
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
    use ae_render::terrain::heightmap::Heightmap;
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
    let info = TerrainInfo::new(&heightmap, 8.0, 100.0, 0.0, None);
    let source = Arc::new(TerrainSource::corners(heightmap, info));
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
            // Up: the sky fills the frame.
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
    use ae_render::terrain::heightmap::Heightmap;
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
    let info = TerrainInfo::new(&heightmap, 8.0, 100.0, 0.0, None);
    let source = Arc::new(TerrainSource::corners(heightmap, info));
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
/// alpha), the Khronos Fox (textured, skinned, at rest) and a class
/// without a model (the engine's placeholder, in its class colour) in one
/// frame. The front and the right land where the heading puts them (the
/// model is neither turned nor mirrored), the masked-away block shows the
/// ground, the Fox shows its texture, and every unit passes the cull. With
/// the units' shadow map the models cast shadows (the masked-away block
/// none).
#[test]
#[ignore = "needs a Vulkan GPU"]
fn units_draw_models() {
    use ae_model::{AlphaMode, Bone, Joint, Material, Model};
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::{TerrainSource, lod_view};
    use ae_render::thread::{TargetInfo, run_headless};
    use ae_render::units::{UnitClass, UnitsSetup};
    use glam::{Mat4, Vec2, Vec3, Vec4};

    let gpu = gpu();
    let heightmap = Heightmap {
        width: 129,
        height: 129,
        data: vec![0.5; 129 * 129],
    };
    let info = TerrainInfo::new(&heightmap, 8.0, 100.0, 0.0, None);
    let source = Arc::new(TerrainSource::corners(heightmap, info));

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
    // The red and blue blocks' vertices vary in colour alpha and uv1, so
    // their colour and uv1 streams are not left out (ae_model::gpu) and the
    // shaders decode them: an opaque block ignores alpha, and 0.9 stays
    // over the blue block's cutoff (its camera and shadow alpha tests).
    for (i, v) in blocks.vertices[..48].iter_mut().enumerate() {
        v.color[3] = if i % 2 == 0 { 65535 } else { 59000 };
        v.uv1 = [i as f32 * 0.25, 1.0];
    }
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
    // The depth prepass's visibility buffer, probed in the run without
    // shadows (`visibility.glsl`).
    let mut visibility = Vec::new();
    // The frame and the (rows, visible) counts, with or without the units'
    // shadow map (the models' caster).
    let mut render = |shadows: bool, draws: bool| -> Vec<u8> {
        let feed = unit_world(1, at_rest(columns.clone()), 0);
        let mut app = App::new(source.clone()).with_units(UnitsSetup {
            still: Vec::new(),
            world: feed,
            looks: 0,
            posed: Vec::new(),
            capacity: 16,
            tick_hz: 30,
            classes: classes.clone(),
            min_pixels: 6.0,
            models: models.clone(),
        });
        app.settings = format!("prepass.draws={}\n", u8::from(draws));
        if shadows {
            app = app.with_shadows();
        }
        if draws {
            app = app.with_probe("visibility");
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
        if draws {
            visibility = app.probed().expect("the visibility buffer");
        }
        if let Ok(dir) = std::env::var("AE_TEST_CAPTURE_DIR") {
            let mut ppm = format!("P6\n{} {}\n255\n", extent.width, extent.height).into_bytes();
            ppm.extend(pixels.chunks(4).flat_map(|p| [p[0], p[1], p[2]]));
            std::fs::write(
                std::path::Path::new(&dir).join(format!("models-{}-{}.ppm", shadows as u8, u8::from(draws))),
                ppm,
            )
            .unwrap();
        }
        // Master also read back the rows uploaded and culled: on the
        // missing-data list.
        ae_render::thread::RenderApp::destroy(&mut app, &gpu);
        pixels
    };
    let pixels = render(false, true);
    let shaded = render(true, true);
    // The shading reads what the prepass wrote: with the prepass's draws
    // left out its depth and visibility stay cleared, every pixel is the
    // sky's, and the ground and the units (the whole view) are not drawn.
    let skipped = render(false, false);
    let differ = skipped.chunks(4).zip(pixels.chunks(4)).filter(|(a, b)| a != b).count();
    assert!(
        differ * 10 > pixels.len() / 4 * 9,
        "without the prepass's draws only {differ} of {} pixels change",
        pixels.len() / 4
    );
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
    assert!(
        cr > 2 * cg && cb > 2 * cg,
        "the placeholder in its class colour: {cr} {cg} {cb}"
    );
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
    // The visibility buffer names each pixel's surface (`visibility.glsl`):
    // its kind (x's top bit; all ones the sky), its object (x's low 20
    // bits), its triangle (y's top 21) and its normal (10 + 10 bits folded
    // onto the octahedron).
    let surface = |p: Vec3| -> (u32, u32, u32, Vec3) {
        let i = index(p) / 4 * 8;
        let word = |at: usize| u32::from_le_bytes(visibility[at..at + 4].try_into().unwrap());
        let (x, y) = (word(i), word(i + 4));
        let kind = if x == u32::MAX { 0 } else { (x >> 31) + 1 };
        let o = Vec2::new(((x >> 20) & 1023) as f32, ((y >> 1) & 1023) as f32) / 1023.0 * 2.0 - 1.0;
        let mut n = Vec3::new(o.x, 1.0 - o.x.abs() - o.y.abs(), o.y);
        if n.y < 0.0 {
            let (nx, nz) = (n.x, n.z);
            n.x = (1.0 - nz.abs()) * nx.signum();
            n.z = (1.0 - nx.abs()) * nz.signum();
        }
        (kind, x & ((1 << 20) - 1), y >> 11, n.normalize())
    };
    let (terrain, model) = (1, 2);
    let (kind, leaf, _, normal) = surface(open);
    assert_eq!(kind, terrain, "open ground is the terrain's");
    assert!(normal.y > 0.5, "the ground's normal points up: {normal} (leaf {leaf})");
    for (row, &(x, y, h, r, _)) in units.iter().enumerate().filter(|u| u.1.4 == 0) {
        let row = row as u32;
        let front = surface(at(x, y, h, r, Vec3::new(0.8, 0.6, 0.0)));
        let right = surface(at(x, y, h, r, Vec3::new(0.0, 0.6, 0.8)));
        assert_eq!((front.0, front.1), (model, row), "row {row}'s red block");
        assert_eq!(
            (right.0, right.1),
            (model, row),
            "row {row}'s blue block (masked, kept)"
        );
        // Their materials are two primitives: two triangles, each with its
        // own slot and so its own draw record. The points are on the
        // blocks' tops: their normals point up (the opaque prepass's and
        // the masked one's).
        assert!(
            front.2 != right.2,
            "the two blocks' triangles differ: {front:?} {right:?}"
        );
        for (name, s) in [("red", front), ("blue", right)] {
            assert!(s.3.y > 0.999, "row {row}'s {name} block's top: normal {}", s.3);
        }
        let centre = surface(at(x, y, h, r, Vec3::ZERO));
        assert_eq!(centre.0, terrain, "row {row}'s green block is masked away: {centre:?}");
    }
    let fox = surface(at(fx, fy, fh, fr, Vec3::new(0.0, 0.3, 0.0)));
    assert_eq!((fox.0, fox.1), (model, 1), "the Fox: {fox:?}");
    // The class without a model: the engine's placeholder.
    let (kind, row, triangle, _) = surface(Vec3::new(560.0, 50.0, 580.0));
    assert_eq!((kind, row), (model, 2), "the placeholder (triangle {triangle})");
    let sky = visibility.chunks(8).filter(|t| t.iter().all(|&b| b == 0xff)).count();
    assert_eq!(sky, 0, "the view is all ground and units");
    assert_clean(&gpu);
}

/// The units' pose on the GPU (the module's `units_pose.comp`) against
/// its CPU reference (`client/skirmish/src/pose.rs`, included) on the
/// buffers the frame read: 200 Foxes walking, every other one blending Run
/// in on layer 1, each with its head turned by a custom bone (anchors and
/// fades spread, so some are faded in, some half way and mid-turn). Every
/// joint of each one's palette range matches; again with 80 more bones
/// chained under the head (more bones than a workgroup's lanes, 80 more
/// depths) and with 400 (more than shared memory holds). The pose queue (`units.posing`, filled by the culls a subgroup
/// at a time) holds each row once, and its groups are one a row: 200 rows
/// cross subgroups and mark words.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn units_pose_matches_the_cpu_reference() {
    #[path = "../../../client/skirmish/src/pose.rs"]
    #[allow(dead_code)]
    mod pose;
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::TerrainSource;
    use ae_render::thread::{TargetInfo, run_headless};
    use ae_render::units::{ATTR_POSE, NO_POSE, POSE_ALWAYS, UnitClass, UnitsSetup};
    use ae_sdk::anim::{BoneAnim, BoneId, Layer, Layers, Segment, model_id, segment_kind};
    use ae_store::ComponentId;
    use glam::Vec2;

    fn bytes<T: Copy>(v: &T) -> Vec<u8> {
        unsafe { std::slice::from_raw_parts((v as *const T).cast::<u8>(), size_of::<T>()) }.to_vec()
    }
    fn words(b: &[u8]) -> Vec<u32> {
        b.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect()
    }

    let gpu = gpu();
    let heightmap = Heightmap {
        width: 129,
        height: 129,
        data: vec![0.5; 129 * 129],
    };
    let info = TerrainInfo::new(&heightmap, 8.0, 100.0, 0.0, None);
    let source = Arc::new(TerrainSource::corners(heightmap, info));
    let fox = Arc::new(
        ae_gltf::convert_file(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/models/khronos/Fox/Fox.glb"),
        )
        .unwrap()
        .model,
    );
    // The Fox, and the Fox with a chain of bones under its head, each with
    // a joint: 80 (104 bones, in shared memory: a lane takes two, the
    // depths run past 80 below the custom head) and 400 (424 bones, too
    // many for shared memory: the palette's scratch).
    let chained = |links: u32| {
        let mut m = (*fox).clone();
        let head = m.bone("b_Head_05").unwrap() as u32;
        let step = glam::Mat4::from_translation(glam::Vec3::new(0.0, 0.05, 0.02));
        for i in 0..links {
            let parent = if i == 0 { head } else { m.bones.len() as u32 - 1 };
            m.bones.push(ae_model::Bone {
                name: format!("chain_{i}"),
                parent: Some(parent),
                rest: step.to_cols_array(),
                translation: [0.0, 0.05, 0.02],
                rotation: [0.0, 0.0, 0.0, 1.0],
                scale: [1.0; 3],
            });
            m.joints.push(ae_model::Joint {
                bone: m.bones.len() as u32 - 1,
                inverse_bind: glam::Mat4::IDENTITY.to_cols_array(),
            });
        }
        m.validate().unwrap();
        Arc::new(m)
    };
    for fox in [fox.clone(), chained(80), chained(400)] {
        let id = model_id("fox");
        let head = fox.bone("b_Head_05").unwrap();
        let clip = |name: &str| fox.clip(name).unwrap() as u16 + 1;
        let tick = 100u64;
        let mut walking = Layers::new(id);
        walking.layer[0] = Layer {
            anchor: 40,
            clip: clip("Walk"),
            speed: 1.0,
            w_to: 1.0,
            ..Layer::default()
        };
        let mut blending = walking;
        blending.layer[1] = Layer {
            anchor: 90,
            w_anchor: 95,
            clip: clip("Run"),
            speed: 1.0,
            w_to: 1.0,
            w_seconds: 0.5,
            ..Layer::default()
        };
        let turn = |anchor: u64, fade_anchor: u64| BoneAnim {
            rotation: Segment {
                anchor,
                start: fox.bones[head].rotation,
                dir: [0.0, 1.0, 0.0],
                length: 1.2,
                top: 2.0,
                accel: 4.0,
                decel: 4.0,
                kind: segment_kind::TURN,
                ..Segment::default()
            },
            fade_anchor,
            w_to: 1.0,
            fade: 0.5,
            ..BoneAnim::default()
        };
        let units: Vec<_> = (0..200u64)
            .map(|k| {
                let (x, y) = (400.0 + (k % 20) as f32 * 12.0, 470.0 + (k / 20) as f32 * 10.0);
                let layers = if k % 2 == 0 { walking } else { blending };
                (x, y, layers, turn(60 + k % 37, 50 + k % 45))
            })
            .collect();
        let bone_id = |unit: u64| unit + 10_000;
        let c = |name: &str, size: usize, align: u32| ae_store::render::RenderComponent {
            name: name.into(),
            id: ae_abi::name_id(name),
            size: size as u32,
            align,
        };
        let mut components = unit_components();
        components.extend([
            c("Layers", size_of::<Layers>(), 8),
            c("BoneId", size_of::<BoneId>(), 4),
            c("BoneAnim", size_of::<BoneAnim>(), 8),
        ]);
        let cid = |name: &str| ComponentId(ae_abi::name_id(name));
        let pushed = units.clone();
        let world = ae_render::units::RenderLink::new(components)
            .with_models([(id, fox.clone())].into_iter().collect())
            .with_frame(move |w| {
                let mut frame = w.begin();
                let mut links = Vec::new();
                for (k, (x, y, layers, anim)) in pushed.iter().enumerate() {
                    let f = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
                    let (pos, rot) = (f(&[*x, *y]), f(&yaw(1.0, 0.0)));
                    let (body, layers) = (f(&[0.0, 0.0, 40.0]), bytes(layers));
                    let (team, look) = (0u32.to_le_bytes(), 0u32.to_le_bytes());
                    let unit = k as u64 + 1;
                    frame
                        .push(
                            unit,
                            &[
                                (cid("Position"), &pos[..]),
                                (cid("Position.prev"), &pos[..]),
                                (cid("Team"), &team[..]),
                                (cid("Look"), &look[..]),
                                (cid("Body"), &body[..]),
                                (cid("Orientation"), &rot[..]),
                                (cid("Orientation.prev"), &rot[..]),
                                (cid("Layers"), &layers[..]),
                            ],
                        )
                        .unwrap();
                    let bone = bytes(&BoneId {
                        bone: head as u16,
                        reserved: 0,
                    });
                    let anim = bytes(anim);
                    frame
                        .push(
                            bone_id(unit),
                            &[(cid("BoneId"), &bone[..]), (cid("BoneAnim"), &anim[..])],
                        )
                        .unwrap();
                    links.push((bone_id(unit), unit));
                }
                frame.link(&links);
                frame.publish_stamp(ae_store::render::Stamp {
                    tick,
                    published: Instant::now(),
                    period: Duration::ZERO,
                    observer: 0,
                });
            });
        let capacity = 256u32;
        let mut app = App::new(source.clone())
            .with_units(UnitsSetup {
                still: Vec::new(),
                world: Arc::new(world),
                looks: 0,
                posed: vec![Some(id)],
                capacity,
                tick_hz: 30,
                classes: vec![UnitClass {
                    color: [0.5; 3],
                    gamut: ae_render::colorspace::Gamut::Bt709,
                    floats: false,
                }],
                min_pixels: 6.0,
                models: vec![Some(fox.clone())],
            })
            .with_probe("units.palette")
            .with_probe("units.anim")
            .with_probe("units.clips")
            .with_probe("units.rows")
            .with_probe("units.instances")
            .with_probe("units.posing");
        {
            let view = app.view();
            let mut view = view.lock().unwrap();
            view.camera.target = Vec2::new(512.0, 512.0);
            view.camera.pitch = 1.4;
            view.camera.distance = 700.0;
            view.fog = false;
        }
        let target = TargetInfo {
            extent: vk::Extent2D {
                width: 320,
                height: 240,
            },
            format: vk::Format::R8G8B8A8_SRGB,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        };
        run_headless(&gpu, &mut app, target, 4, config()).unwrap();
        let palette: Vec<f32> = words(&app.probed_named("units.palette").unwrap())
            .into_iter()
            .map(f32::from_bits)
            .collect();
        let cells: Vec<[u32; 4]> = words(&app.probed_named("units.anim").unwrap())
            .as_chunks::<4>()
            .0
            .to_vec();
        let clips = words(&app.probed_named("units.clips").unwrap());
        let rows = words(&app.probed_named("units.rows").unwrap());
        let instances = words(&app.probed_named("units.instances").unwrap());
        let posing = words(&app.probed_named("units.posing").unwrap());
        ae_render::thread::RenderApp::destroy(&mut app, &gpu);
        let (groups, count) = (posing[0], posing[3]);
        let marks = capacity.div_ceil(32) as usize;
        let mut queued: Vec<u32> = posing[4 + marks..4 + marks + count as usize].to_vec();
        queued.sort_unstable();
        assert_eq!(
            queued,
            (0..units.len() as u32).collect::<Vec<_>>(),
            "every Fox (all in view) queued once"
        );
        assert_eq!(groups, count, "the pose's groups for {count} rows (a workgroup a row)");
        for row in 0..units.len() {
            assert_ne!(posing[4 + row / 32] & 1 << (row % 32), 0, "row {row}'s mark bit");
        }
        let mut anim = Vec::new();
        let [first_bone, bones, first_joint, _] = ae_render::models::animation(&fox, &mut anim);
        let model = pose::ModelPose {
            first_bone,
            bones,
            first_joint,
            joints: fox.joints.len() as u32,
        };
        let frame = pose::Frame {
            now: tick as u32 - 1,
            frac: 1.0,
            frame_seconds: 1.0 / 30.0,
            pool: capacity * pose::slot_cells(bones) as u32,
        };
        let mut heads = Vec::new();
        for row in 0..units.len() {
            let p = instances[ATTR_POSE * capacity as usize + row];
            assert_ne!(p, NO_POSE, "row {row} is posed");
            let (globals, want) = pose::reference(&clips, &anim, &cells, model, clips[0], p & !POSE_ALWAYS, &frame);
            let at = rows[row] as usize;
            let mut worst = 0.0f32;
            for (j, want) in want.iter().enumerate() {
                let got = &palette[12 * (at + j)..12 * (at + j + 1)];
                for (g, w) in got.iter().zip(want) {
                    worst = worst.max((g - w).abs() / (1.0 + w.abs()));
                }
            }
            assert!(
                worst < 1e-3,
                "row {row}: the GPU's palette is the reference's ({worst:e})"
            );
            heads.push(globals[head]);
        }
        // Rows 0 and 44 both walk; 44's turn is 6 ticks into its fade (0.4).
        assert!(
            heads[0].iter().zip(&heads[44]).any(|(a, b)| (a - b).abs() > 1e-2),
            "the heads differ (faded in and part way)"
        );
        assert_clean(&gpu);
    }
}

/// The module's work on a tick done by the worker, on a thread and an
/// instance of its own, draws what the module does by itself: Foxes that
/// come, go, move and change their clips and heads' turns over some ticks
/// have the same rows, animation table and picture either way.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU and the validation layer"]
fn the_worker_draws_what_the_module_does_alone() {
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::units::UnitClass;
    use ae_sdk::anim::{BoneAnim, BoneId, Layer, Layers, Segment, model_id, segment_kind};
    use ae_store::ComponentId;
    use glam::Vec2;

    fn bytes<T: Copy>(v: &T) -> Vec<u8> {
        unsafe { std::slice::from_raw_parts((v as *const T).cast::<u8>(), size_of::<T>()) }.to_vec()
    }
    let gpu = gpu();
    let fox = Arc::new(
        ae_gltf::convert_file(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/models/khronos/Fox/Fox.glb"),
        )
        .unwrap()
        .model,
    );
    let id = model_id("fox");
    let head = fox.bone("b_Head_05").unwrap();
    let clips = ["Walk", "Run"].map(|name| fox.clip(name).unwrap() as u16 + 1);
    let cid = |name: &str| ComponentId(ae_abi::name_id(name));
    let write = |w: &mut ae_store::render::Writer, tick: u64| {
        let mut frame = w.begin();
        let mut links = Vec::new();
        for k in (0..60u64).filter(|k| !(k + tick / 3).is_multiple_of(4)) {
            let f = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
            let at = |t: u64| {
                f(&[
                    430.0 + (k % 10) as f32 * 16.0 + t as f32,
                    470.0 + (k / 10) as f32 * 16.0,
                ])
            };
            let mut layers = Layers::new(id);
            layers.layer[0] = Layer {
                anchor: (tick / 4) * 4,
                clip: clips[((k + tick / 4) % 2) as usize],
                speed: 1.0,
                w_to: 1.0,
                ..Layer::default()
            };
            let (pos, prev, rot) = (at(tick), at(tick - 1), f(&yaw(1.0, 0.0)));
            let (body, layers) = (f(&[0.0, 0.0, 40.0]), bytes(&layers));
            let (team, look) = (0u32.to_le_bytes(), 0u32.to_le_bytes());
            let unit = k + 1;
            let values = [
                (cid("Position"), &pos[..]),
                (cid("Position.prev"), &prev[..]),
                (cid("Team"), &team[..]),
                (cid("Look"), &look[..]),
                (cid("Body"), &body[..]),
                (cid("Orientation"), &rot[..]),
                (cid("Orientation.prev"), &rot[..]),
                (cid("Layers"), &layers[..]),
            ];
            frame.push(unit, &values).unwrap();
            if (k + tick / 2).is_multiple_of(3) {
                let bone = bytes(&BoneId {
                    bone: head as u16,
                    reserved: 0,
                });
                let anim = bytes(&BoneAnim {
                    rotation: Segment {
                        anchor: tick / 2,
                        start: fox.bones[head].rotation,
                        dir: [0.0, 1.0, 0.0],
                        length: 1.2,
                        top: 2.0,
                        accel: 4.0,
                        decel: 4.0,
                        kind: segment_kind::TURN,
                        ..Segment::default()
                    },
                    w_to: 1.0,
                    ..BoneAnim::default()
                });
                let values = [(cid("BoneId"), &bone[..]), (cid("BoneAnim"), &anim[..])];
                frame.push(10_000 + unit, &values).unwrap();
                links.push((10_000 + unit, unit));
            }
        }
        frame.link(&links);
        frame.publish_stamp(ae_store::render::Stamp {
            tick,
            published: Instant::now(),
            period: Duration::ZERO,
            observer: 0,
        });
    };
    let probes = ["units.anim", "units.instances", "units.rows", "units.palette"];
    let run = |worker: bool| -> Vec<Vec<u8>> {
        let heightmap = Heightmap {
            width: 129,
            height: 129,
            data: vec![0.5; 129 * 129],
        };
        let info = TerrainInfo::new(&heightmap, 8.0, 100.0, 0.0, None);
        let c = |name: &str, size: usize, align: u32| ae_store::render::RenderComponent {
            name: name.into(),
            id: ae_abi::name_id(name),
            size: size as u32,
            align,
        };
        let mut components = unit_components();
        components.extend([
            c("Layers", size_of::<Layers>(), 8),
            c("BoneId", size_of::<BoneId>(), 4),
            c("BoneAnim", size_of::<BoneAnim>(), 8),
        ]);
        let link = Arc::new(
            ae_render::units::RenderLink::new(components).with_models([(id, fox.clone())].into_iter().collect()),
        );
        let mut app = App::new(Arc::new(TerrainSource::corners(heightmap, info))).with_units(UnitsSetup {
            still: Vec::new(),
            world: link.clone(),
            looks: 0,
            posed: vec![Some(id)],
            capacity: 64,
            tick_hz: 30,
            classes: vec![UnitClass {
                color: [0.5; 3],
                gamut: Gamut::Bt709,
                floats: false,
            }],
            min_pixels: 6.0,
            models: vec![Some(fox.clone())],
        });
        app.worker = worker;
        for probe in probes {
            app = app.with_probe(probe);
        }
        {
            let view = app.view();
            let mut view = view.lock().unwrap();
            view.camera.target = Vec2::new(512.0, 512.0);
            view.camera.pitch = 1.2;
            view.camera.distance = 260.0;
        }
        let mut headless = ae_render::thread::Headless::new(&gpu, &mut app, target(320, 240), config()).unwrap();
        for tick in 1..=24 {
            link.write(|w| write(w, tick)).expect("the module's render world");
            let waited = Instant::now();
            while !app.inner().tick_pending() {
                assert!(waited.elapsed() < Duration::from_secs(10), "tick {tick} never came");
                std::thread::yield_now();
            }
            headless.frames(&mut app, 1 + tick as usize % 2).unwrap();
        }
        headless.wait().unwrap();
        // (The first makes the pose table: it is the render thread's.)
        let made = app.inner().ticks_made();
        assert_eq!(made, if worker { [23, 1] } else { [0, 24] }, "worker {worker}");
        let mut out = vec![app.readback().unwrap()];
        out.extend(probes.map(|p| app.probed_named(p).unwrap()));
        headless.finish().unwrap();
        RenderApp::destroy(&mut app, &gpu);
        out
    };
    let (alone, worked) = (run(false), run(true));
    capture("worker_off", &alone[0], 320, 240);
    capture("worker_on", &worked[0], 320, 240);
    let greys = alone[0]
        .as_chunks::<4>()
        .0
        .iter()
        .collect::<std::collections::BTreeSet<_>>();
    assert!(greys.len() > 50, "Foxes are drawn");
    for (k, name) in ["the picture"].into_iter().chain(probes).enumerate() {
        let (a, b) = (&alone[k], &worked[k]);
        let other = a.iter().zip(b).filter(|(x, y)| x != y).count();
        assert!(
            a.len() == b.len() && other == 0,
            "{name}: {other} of {} bytes differ",
            a.len()
        );
        assert!(a.iter().any(|&x| x != 0), "{name} holds something");
    }
    assert_clean(&gpu);
}

/// A prop of the map's `props.json` is drawn, and casts its shadow, as a unit
/// of its model would that stands at its place: two darts as units, then the
/// same two as props of a scene with no unit in it.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn props_are_drawn_as_units_that_stand_still() {
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::thread::{Headless, TargetInfo};
    use ae_render::units::{UnitClass, UnitsSetup};
    use glam::Vec2;

    let gpu = gpu();
    let heightmap = Heightmap {
        width: 129,
        height: 129,
        data: vec![0.5; 129 * 129],
    };
    let source = source(heightmap, 8.0, 100.0, None);
    let extent = vk::Extent2D {
        width: 320,
        height: 240,
    };
    // x, z, the turn in degrees, the radius.
    let darts = [(500.0f32, 505.0f32, 30.0f32, 14.0f32), (530.0, 520.0, 200.0, 9.0)];
    let render = |name: &str, units: &[(f32, f32, f32, f32)], props: &[(f32, f32, f32, f32)]| -> Vec<u8> {
        let mut columns: [Vec<u32>; ATTRIBUTE_COUNT] = Default::default();
        for &(x, z, turn, r) in units {
            let (sin, cos) = turn.to_radians().sin_cos();
            // A unit's heading runs from x to z, a turn the other way.
            let words = [x, z, x, z]
                .into_iter()
                .chain(yaw(cos, -sin))
                .chain(yaw(cos, -sin))
                .chain([r, 0.0]);
            for (k, v) in words.enumerate() {
                columns[k].push(v.to_bits());
            }
            columns[ATTR_VIEW].push(0);
        }
        let class = UnitClass {
            gamut: ae_render::colorspace::Gamut::Bt709,
            color: [0.45, 0.45, 0.45],
            floats: false,
        };
        let file = serde_json::json!({
            "version": 1,
            "kinds": ["dart"],
            "props": props.iter().map(|&(x, z, turn, r)| (0, x, z, turn, r, 0.0, 0.0)).collect::<Vec<_>>(),
        })
        .to_string();
        let mut app = App::new(source.clone())
            .with_units(UnitsSetup {
                still: if props.is_empty() {
                    Vec::new()
                } else {
                    vec![(props.len() as u32).into()]
                },
                world: unit_world(1, columns, 0),
                looks: 0,
                posed: Vec::new(),
                capacity: 16,
                tick_hz: 30,
                classes: vec![class; 1 + usize::from(!props.is_empty())],
                min_pixels: 0.0,
                models: Vec::new(),
            })
            .with_shadows()
            .with_props(file);
        {
            let view = app.view();
            let mut view = view.lock().unwrap();
            view.camera.target = Vec2::new(512.0, 512.0);
            view.camera.distance = 130.0;
            view.camera.pitch = 0.9;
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
        let mut run = Headless::new(&gpu, &mut app, target, config).unwrap();
        run.frames(&mut app, 8).unwrap();
        run.wait().unwrap();
        run.finish().unwrap();
        let pixels = app.readback().unwrap();
        capture(name, &pixels, extent.width, extent.height);
        ae_render::thread::RenderApp::destroy(&mut app, &gpu);
        pixels
    };
    let units = render("props-as-units", &darts, &[]);
    let props = render("props", &[], &darts);
    let bare = render("props-none", &[], &[]);
    let differing = |a: &[u8], b: &[u8]| {
        a.chunks(4)
            .zip(b.chunks(4))
            .filter(|(p, q)| (0..3).any(|c| p[c].abs_diff(q[c]) > 3))
            .count()
    };
    let (shown, off) = (differing(&units, &bare), differing(&units, &props));
    println!("{shown} pixels show the darts and their shadows; {off} differ as props");
    assert!(shown > 2000, "the darts show: {shown} pixels");
    assert!(off * 200 < shown, "{off} of {shown} pixels differ as props");
    assert_clean(&gpu);
}

/// A shot whose gun's effect names a model (`effects.json`'s `shots`; here the
/// ones that `shots.show` hangs up) is drawn as a unit of that model would be
/// whose nose is there and that points the way it flies: three, each its own way.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn shots_are_drawn_as_their_models_in_the_air() {
    use ae_render::thread::{TargetInfo, run_headless};
    use ae_render::units::{Still, UnitClass, UnitsSetup};
    use glam::{Quat, Vec3};

    let gpu = gpu();
    const GROUND: f32 = 50.0;
    // The rocket's of the content: its length, nose to tail.
    const LENGTH: f32 = 2.65;
    // Longer than wide and with a top, so that no turn looks like another;
    // moved by `by`, in its own frame.
    let model = |by: Vec3| {
        let mut m = (*red_box_model()).clone();
        (m.vertices, m.indices, m.primitives) = Default::default();
        let (min, max) = (Vec3::new(-LENGTH, -0.3, -0.25) + by, Vec3::new(0.0, 0.6, 0.25) + by);
        model_box(&mut m, min.to_array(), max.to_array(), 0);
        m.bounds = ae_model::Bounds {
            min: min.to_array(),
            max: max.to_array(),
        };
        m.footprint = Some(1.0);
        m.validate().unwrap();
        Arc::new(m)
    };
    // As `shells::hang` places them about the focus.
    let shots: Vec<(Vec3, Vec3)> = (0..3)
        .map(|k| {
            let (turn, climb) = (0.9 * k as f32, 0.5 * (1.7 * k as f32).sin());
            let way = Vec3::new(turn.cos() * climb.cos(), climb.sin(), turn.sin() * climb.cos());
            let place = Vec3::new((k as f32 - 1.0) * 1.3 * LENGTH, 4.0, 0.0);
            let nose = Vec3::new(512.0, GROUND, 512.0) + place + way * 0.5 * LENGTH;
            (nose, way)
        })
        .collect();
    let extent = vk::Extent2D {
        width: 480,
        height: 320,
    };
    let render = |name: &str, as_units: bool, show: bool| -> Vec<u8> {
        let mut columns: [Vec<u32>; ATTRIBUTE_COUNT] = Default::default();
        let mut models = vec![None];
        for (k, &(nose, way)) in shots.iter().enumerate().filter(|_| as_units) {
            // Its front up by the climb, then round: never rolled.
            let level = Vec3::new(way.x, 0.0, way.z).normalize();
            let rot = Quat::from_rotation_arc(level, way) * Quat::from_rotation_y((-level.z).atan2(level.x));
            let q = rot.to_array();
            let words = [nose.x, nose.z, nose.x, nose.z]
                .into_iter()
                .chain(q)
                .chain(q)
                .chain([1.0]);
            for (c, v) in words.enumerate() {
                columns[c].push(v.to_bits());
            }
            columns[13].push(k as u32 + 1);
            columns[ATTR_VIEW].push(0);
            // A unit stands on the ground: its model is what is up there.
            models.push(Some(model(rot.inverse() * (Vec3::Y * (nose.y - GROUND)))));
        }
        let looks = models.len();
        models.push(Some(model(Vec3::ZERO)));
        let class = UnitClass {
            gamut: ae_render::colorspace::Gamut::Bt709,
            color: [0.45, 0.45, 0.45],
            floats: false,
        };
        let heightmap = ae_render::terrain::heightmap::Heightmap {
            width: 129,
            height: 129,
            data: vec![0.5; 129 * 129],
        };
        let mut app = App::new(source(heightmap, 8.0, 100.0, None)).with_units(UnitsSetup {
            world: unit_world(1, columns, looks as u32),
            looks: looks as u32,
            posed: Vec::new(),
            capacity: 16,
            tick_hz: 30,
            classes: vec![class; models.len()],
            still: vec![Still {
                rows: 4,
                name: ae_abi::name_id("rocket"),
                group: "shot",
            }],
            min_pixels: 0.0,
            models,
        });
        if show {
            app.settings += "shots.show=3\n";
        }
        {
            let view = app.view();
            let mut view = view.lock().unwrap();
            view.camera.target = glam::Vec2::new(512.0, 512.0);
            view.camera.distance = 16.0;
            view.camera.pitch = 0.6;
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
        capture(name, &pixels, extent.width, extent.height);
        ae_render::thread::RenderApp::destroy(&mut app, &gpu);
        pixels
    };
    let bare = render("shots-none", false, false);
    let shown = render("shots", false, true);
    let units = render("shots-as-units", true, false);
    let (seen, off) = (pixels_differing(&units, &bare, 3), pixels_differing(&units, &shown, 3));
    // Covered in one and not in the other.
    let covers = |of: &[u8]| -> Vec<bool> {
        let pixels = of.chunks(4).zip(bare.chunks(4));
        pixels.map(|(p, q)| (0..3).any(|c| p[c].abs_diff(q[c]) > 3)).collect()
    };
    let outline = (covers(&units).iter().zip(covers(&shown)))
        .filter(|(a, b)| **a != *b)
        .count();
    println!("{seen} pixels show the shots; {outline} are off their outline, {off} of another colour than the units'");
    assert!(seen > 2000, "the shots show: {seen} pixels");
    assert!(
        outline * 200 < seen,
        "{outline} of {seen} pixels are off the units' outline"
    );
    // (Some along the edges: the units' vertices are 4 m up, as halves.)
    assert!(off * 40 < seen, "{off} of {seen} pixels differ from the units'");
    assert_clean(&gpu);
}

/// One frame of what stands still on level ground: `props` and `decor` (x, z,
/// turn in degrees, radius) of `model`, the camera 130 m from (512, 512).
fn still_frame(
    gpu: &Arc<GpuDevice>,
    name: &str,
    props: &[(f32, f32, f32, f32)],
    decor: &[(f32, f32, f32, f32)],
    model: Arc<ae_model::Model>,
    settings: &str,
) -> Vec<u8> {
    still_frame_from(gpu, name, props, decor, model, settings, 130.0, (320, 240), false)
}

/// [`still_frame`] from `distance` metres, `width` x `height` pixels, with or
/// without the units' shadows.
#[allow(clippy::too_many_arguments)]
fn still_frame_from(
    gpu: &Arc<GpuDevice>,
    name: &str,
    props: &[(f32, f32, f32, f32)],
    decor: &[(f32, f32, f32, f32)],
    model: Arc<ae_model::Model>,
    settings: &str,
    distance: f32,
    (width, height): (u32, u32),
    shadows: bool,
) -> Vec<u8> {
    use ae_render::thread::{TargetInfo, run_headless};
    use ae_render::units::{UnitClass, UnitsSetup};

    let heightmap = ae_render::terrain::heightmap::Heightmap {
        width: 129,
        height: 129,
        data: vec![0.5; 129 * 129],
    };
    let file = |things: &[(f32, f32, f32, f32)]| {
        let rows: Vec<_> = things
            .iter()
            .map(|&(x, z, turn, r)| (0, x, z, turn, r, 0.0, 0.0))
            .collect();
        serde_json::json!({"version": 1, "kinds": ["thing"], "props": rows}).to_string()
    };
    let class = UnitClass {
        gamut: ae_render::colorspace::Gamut::Bt709,
        color: [0.45, 0.45, 0.45],
        floats: false,
    };
    let mut app = App::new(source(heightmap, 8.0, 100.0, None))
        .with_units(UnitsSetup {
            world: unit_world(1, Default::default(), 0),
            looks: 0,
            posed: Vec::new(),
            capacity: 16,
            tick_hz: 30,
            classes: vec![class; 3],
            still: vec![(props.len() as u32).into(), (decor.len() as u32).into()],
            min_pixels: 0.0,
            models: vec![None, Some(model.clone()), Some(model)],
        })
        .with_props(file(props))
        .with_decor(file(decor));
    if shadows {
        app = app.with_shadows();
    }
    app.settings += settings;
    {
        let view = app.view();
        let mut view = view.lock().unwrap();
        view.camera.target = glam::Vec2::new(512.0, 512.0);
        view.camera.distance = distance;
        view.camera.pitch = 0.9;
        view.fog = false;
    }
    let extent = vk::Extent2D { width, height };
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
    run_headless(gpu, &mut app, target, 8, config).unwrap();
    let pixels = app.readback().unwrap();
    capture(name, &pixels, extent.width, extent.height);
    ae_render::thread::RenderApp::destroy(&mut app, gpu);
    pixels
}

/// Pixels whose red, green or blue differ by more than `by`.
fn pixels_differing(a: &[u8], b: &[u8], by: u8) -> usize {
    a.chunks(4)
        .zip(b.chunks(4))
        .filter(|(p, q)| (0..3).any(|c| p[c].abs_diff(q[c]) > by))
        .count()
}

/// A scan's normal map holds normals of the model's space
/// (`Material::object_normals`): they turn with the prop, and the vertices'
/// own do not show. A plate whose map says its normal leans is lit as a plate
/// whose vertices say so.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn a_scans_normals_turn_with_its_prop() {
    use ae_model::ktx;

    let gpu = gpu();
    // Whole steps of the map's 8 bits from the middle: 127.5 is 0.
    let texel = [210u8, 225, 110, 255];
    let leaning = glam::Vec3::from([0, 1, 2].map(|k| texel[k] as f32 / 127.5 - 1.0)).normalize();
    let plate = |normal: glam::Vec3, map: bool| {
        let mut m = (*red_box_model()).clone();
        for v in &mut m.vertices {
            v.normal = normal.to_array();
            v.tangent = [1.0, 0.0, 0.0, 1.0];
        }
        m.materials[0].base_color = [0.5, 0.5, 0.5, 1.0];
        if map {
            let image = ktx::Image {
                format: ktx::Format::RGBA8_UNORM,
                width: 4,
                height: 4,
                levels: vec![texel.repeat(16)],
            };
            m.textures = vec![ktx::write(&image, false).unwrap()];
            m.texture_names = vec!["normals".into()];
            m.materials[0].object_normals = true;
            m.materials[0].normal_texture = Some(ae_model::TextureRef {
                texture: 0,
                uv: 0,
                sampler: Default::default(),
                transform: None,
            });
        }
        m.validate().unwrap();
        Arc::new(m)
    };
    // Turned so that they lean toward the eye.
    let frame = |name: &str, turn: f32, m| still_frame(&gpu, name, &[(505.0, 508.0, turn, 22.0)], &[], m, "");
    let vertices = frame("scan-vertices", 310.0, plate(leaning, false));
    let map = frame("scan-map", 310.0, plate(glam::Vec3::Y, true));
    let upright = frame("scan-upright", 310.0, plate(glam::Vec3::Y, false));
    let (off, plain) = (
        pixels_differing(&map, &vertices, 4),
        pixels_differing(&upright, &vertices, 4),
    );
    println!("{off} pixels differ from the leaning plate, {plain} the upright one's");
    assert!(plain > 1500, "the normal shows: {plain}");
    assert!(off * 50 < plain, "{off} pixels of {plain}");
    assert_clean(&gpu);
}

/// The map's decor is drawn as its props are, unless `decor=0`. What is too
/// small to see is left out, shadow and all, and a field of it thins out
/// before that: at one size some is gone and some is not.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn decor_is_drawn_while_it_can_be_seen() {
    let gpu = gpu();
    let big = [(505.0, 508.0, 30.0, 12.0)];
    // About 2 pixels a metre from here.
    let field = |radius: f32| -> Vec<_> {
        let at = |i: i32| 480.0 + 3.0 * i as f32;
        (0..400).map(|i| (at(i % 20), at(i / 20), 0.0, radius)).collect()
    };
    let frame =
        |name: &str, props: &[_], decor: &[_], set: &str| still_frame(&gpu, name, props, decor, red_box_model(), set);
    let nothing = frame("decor-none", &[], &big, "decor=0\n");
    let prop = frame("decor-as-prop", &big, &[], "");
    let decor = frame("decor", &[], &big, "");
    assert_eq!(pixels_differing(&nothing, &frame("decor-empty", &[], &[], ""), 0), 0);
    assert_eq!(pixels_differing(&prop, &decor, 0), 0);
    assert!(pixels_differing(&nothing, &decor, 8) > 500);
    assert_eq!(
        pixels_differing(&nothing, &frame("decor-small", &[], &field(0.18), ""), 0),
        0
    );
    let some = pixels_differing(&nothing, &frame("decor-thin", &[], &field(0.5), ""), 4);
    let all = pixels_differing(&nothing, &frame("props-thin", &field(0.5), &[], ""), 4);
    println!("{some} pixels of the {all} that props cover");
    assert!(some > 10 && some * 10 < all * 7, "{some} of {all}");
    assert_clean(&gpu);
}

/// A thin caster shades as much of the ground from every distance: slats
/// about a shadow texel wide, over the zoom where the cascades' texels
/// double. Before it the receivers fade onto a level derived from the one
/// below (`shadow_derive.comp`), after it the same texels are drawn. Checked
/// to fail (the shadow grows by two fifths over less than a metre of zoom,
/// then falls back) when a derived texel takes the nearest to the sun of its
/// four.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn a_thin_casters_shadow_keeps_its_weight_over_the_zoom() {
    let gpu = gpu();
    let mut slats = (*red_box_model()).clone();
    slats.vertices.clear();
    slats.indices.clear();
    slats.primitives.clear();
    for k in 0..9 {
        let z = -0.8 + 0.2 * k as f32;
        model_box(&mut slats, [-0.6, 0.2, z], [0.6, 0.21, z + 0.012], 0);
    }
    slats.bounds = ae_model::Bounds {
        min: [-0.6, 0.0, -0.8],
        max: [0.6, 0.21, 0.812],
    };
    slats.merge_primitives();
    slats.validate().unwrap();
    let slats = Arc::new(slats);
    let size = (1280u32, 960u32);
    // Square metres of full shadow, about: of the ground's pixels (the slats
    // are red), how much darker than the ground.
    let shade = |distance: f32| {
        let name = format!("slats-{distance}");
        let props = [(512.0, 512.0, 27.0, 14.0)];
        let frame = still_frame_from(&gpu, &name, &props, &[], slats.clone(), "", distance, size, true);
        let ground = frame[4 * (40 * size.0 as usize + 640) + 1] as f32;
        let dark: f32 = frame
            .chunks(4)
            .filter(|p| (p[0] as u32) < 2 * p[1] as u32)
            .map(|p| 1.0 - p[1] as f32 / ground)
            .filter(|&d| d > 0.1)
            .sum();
        let pixel = 2.0 * 0.4f32.tan() / size.1 as f32 * distance;
        dark * pixel * pixel
    };
    // The cascades double at 91 m; a derived page is read for a metre or so
    // of zoom before it.
    let shades: Vec<f32> = (0..12).map(|k| shade(86.0 + 0.4 * k as f32)).collect();
    println!("{shades:.1?}");
    assert!(shades[0] > 5.0, "the slats cast a shadow: {shades:?}");
    for w in shades.windows(2) {
        assert!((w[1] / w[0] - 1.0).abs() < 0.1, "{} to {}: {shades:?}", w[0], w[1]);
    }
    assert_clean(&gpu);
}

/// A leaf (`Material::transmission`) is lit by the plant's normal from both
/// sides, where another two-sided surface turns its normal round: a card
/// seen from behind, its normal up, is as bright as one seen from the front.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn a_leafs_normal_holds_from_both_sides() {
    let gpu = gpu();
    let card = |behind: bool, transmission: f32| {
        let mut m = (*red_box_model()).clone();
        // One level square, a footprint up.
        m.vertices.truncate(4);
        for (v, (x, z)) in m
            .vertices
            .iter_mut()
            .zip([(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)])
        {
            v.position = [x, 0.5, z];
            v.normal = [0.0, 1.0, 0.0];
        }
        m.indices = if behind {
            vec![0, 1, 2, 0, 2, 3]
        } else {
            vec![0, 2, 1, 0, 3, 2]
        };
        let p = &mut m.primitives[0];
        (p.vertex_count, p.index_count) = (4, 6);
        m.primitives.truncate(1);
        m.materials[0].double_sided = true;
        m.materials[0].transmission = transmission;
        m.bounds = ae_model::Bounds {
            min: [-1.0, 0.0, -1.0],
            max: [1.0, 0.5, 1.0],
        };
        m.validate().unwrap();
        Arc::new(m)
    };
    let light = |name: &str, m| {
        let frame = still_frame(&gpu, name, &[(505.0, 508.0, 0.0, 12.0)], &[], m, "");
        let at = 4 * (120 * 320 + 152);
        frame[at..at + 3].iter().map(|&c| c as u32).sum::<u32>()
    };
    let (front, behind) = (
        light("leaf-front", card(false, 0.5)),
        light("leaf-behind", card(true, 0.5)),
    );
    let (lit, turned) = (
        light("card-front", card(false, 0.0)),
        light("card-behind", card(true, 0.0)),
    );
    println!("a leaf: {front} and {behind}; a card: {lit} and {turned}");
    assert!(front.abs_diff(behind) <= 3, "{front} {behind}");
    assert!(turned * 10 < lit * 8, "{turned} of {lit}");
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
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::{TerrainSource, lod_view};
    use ae_render::thread::{Headless, TargetInfo};
    use ae_render::units::{UnitClass, UnitsSetup};
    use glam::{Mat4, Vec2, Vec3, Vec4};

    let gpu = gpu();
    let heightmap = Heightmap {
        width: 129,
        height: 129,
        data: vec![0.5; 129 * 129],
    };
    let info = TerrainInfo::new(&heightmap, 8.0, 100.0, 0.0, None);
    let source = Arc::new(TerrainSource::corners(heightmap, info));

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
        let mut columns = at_rest(columns.clone());
        columns[ATTR_VIEW][0] = state;
        let feed = unit_world(1, columns, 0);
        let mut app = App::new(source.clone()).with_units(UnitsSetup {
            still: Vec::new(),
            world: feed,
            looks: 0,
            posed: Vec::new(),
            capacity: 16,
            tick_hz: 30,
            classes: classes.clone(),
            min_pixels: 1.0,
            models: models.clone(),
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

/// Levels of detail: the camera's cull gives each model unit a level, the
/// coarsest whose error (the converted Fox's, `ae_gltf::lod`) covers at most
/// `units.lod_pixels` on the screen, seen or not; the camera's commands of
/// each level count its units at that level. A big Fox at the camera's
/// target draws at a finer level than a small one beside it, and a big one
/// off screen at its own distance's level, not the coarsest (its shadow
/// shows). A triangle budget (`units.lod_budget`) makes no Fox finer, and
/// one of almost no triangles takes every Fox to the coarsest level. With
/// `units.lod_pixels=0` every unit draws at the full level. Read back: each row's level after the
/// placement records (the last `capacity` words of `units.visible`) and
/// the indirect commands' instance counts.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn units_pick_levels_by_screen_error() {
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::{TerrainSource, lod_view};
    use ae_render::thread::{TargetInfo, run_headless};
    use ae_render::units::{UnitClass, UnitsSetup};
    use glam::{Vec2, Vec3};

    fn words(b: &[u8]) -> Vec<u32> {
        b.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect()
    }

    let gpu = gpu();
    let heightmap = Heightmap {
        width: 129,
        height: 129,
        data: vec![0.5; 129 * 129],
    };
    let info = TerrainInfo::new(&heightmap, 8.0, 100.0, 0.0, None);
    let source = Arc::new(TerrainSource::corners(heightmap, info));
    let fox = Arc::new(
        ae_gltf::convert_file(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/models/khronos/Fox/Fox.glb"),
        )
        .unwrap()
        .model,
    );
    let levels = fox.levels();
    assert!(levels >= 3, "the Fox has levels to pick from: {levels}");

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
    // A big Fox's whole sphere (a generous one) off screen, the nearest
    // such along +x.
    let big = 150.0f32;
    let off = (1..400)
        .map(|k| target + Vec2::new(10.0 * k as f32, 0.0))
        .find(|f| !touches(Vec3::new(f.x, 50.0 + big, f.y), 2.0 * big))
        .expect("a spot off screen");
    // Rows: a big Fox at the target, a small one beside it, the big one
    // off screen.
    let units = [(target, big), (target + Vec2::new(40.0, 40.0), 4.0), (off, big)];
    let mut columns: [Vec<u32>; ATTRIBUTE_COUNT] = Default::default();
    for &(p, radius) in &units {
        let words = [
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
            0,
        ];
        for (a, word) in words.into_iter().enumerate() {
            columns[a].push(word);
        }
    }
    let capacity = 16usize;
    // Each row's level and each level's camera count.
    let render = |settings: &str| -> (Vec<u32>, Vec<u32>) {
        let mut app = App::new(source.clone())
            .with_units(UnitsSetup {
                still: Vec::new(),
                world: unit_world(1, at_rest(columns.clone()), 0),
                looks: 0,
                posed: Vec::new(),
                capacity: capacity as u32,
                tick_hz: 30,
                classes: vec![UnitClass {
                    color: [0.5; 3],
                    gamut: ae_render::colorspace::Gamut::Bt709,
                    floats: false,
                }],
                min_pixels: 1.0,
                models: vec![Some(fox.clone())],
            })
            .with_probe("units.visible")
            .with_probe("units.indirect");
        app.settings = settings.into();
        {
            let view = app.view();
            let mut view = view.lock().unwrap();
            view.camera = camera;
            view.fog = false;
        }
        let info = TargetInfo {
            extent,
            format: vk::Format::R8G8B8A8_SRGB,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        };
        run_headless(&gpu, &mut app, info, 4, config()).unwrap();
        let visible = words(&app.probed_named("units.visible").unwrap());
        let indirect = words(&app.probed_named("units.indirect").unwrap());
        ae_render::thread::RenderApp::destroy(&mut app, &gpu);
        // The levels follow the placement records, the list's last words.
        let row_levels = visible[visible.len() - capacity..][..units.len()].to_vec();
        // One primitive: the camera's command k is level k; its instance
        // count is its second word.
        let counts = (0..levels).map(|k| indirect[5 * k + 1]).collect();
        (row_levels, counts)
    };

    let (picked, counts) = render("");
    let coarsest = levels as u32 - 1;
    assert!(
        picked[0] < picked[1],
        "the big Fox finer than the small one: {picked:?}"
    );
    assert!(
        picked[2] < coarsest,
        "the unseen Fox at its distance's level, not the coarsest: {picked:?}"
    );
    let mut want = vec![0u32; levels];
    for &level in &picked[..2] {
        want[level as usize] += 1;
    }
    assert_eq!(
        counts, want,
        "the camera's commands count the seen rows at their levels ({picked:?})"
    );

    let (budget, _) = render("units.lod_budget=1\n");
    assert!(
        budget.iter().zip(&picked).all(|(b, p)| b >= p),
        "a budget makes no Fox finer: {budget:?} against {picked:?}"
    );
    let (starved, _) = render("units.lod_budget=0.0001\n");
    assert_eq!(
        starved, [coarsest; 3],
        "a budget of almost no triangles takes every Fox to the coarsest level"
    );

    let (full, counts) = render("units.lod_pixels=0\n");
    assert_eq!(full, [0, 0, 0], "units.lod_pixels=0: the full level everywhere");
    let mut want = vec![0u32; levels];
    want[0] = 2;
    assert_eq!(counts, want);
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
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::{TerrainSource, lod_view};
    use ae_render::thread::{TargetInfo, run_headless};
    use ae_render::units::{UnitClass, UnitsSetup};
    use glam::{Mat4, Vec2, Vec3, Vec4};

    let gpu = gpu();
    let n = 129;
    let heightmap = Heightmap {
        width: n,
        height: n,
        data: vec![0.5; n * n],
    };
    let info = TerrainInfo::new(&heightmap, 8.0, 100.0, 0.0, None);
    let source = Arc::new(TerrainSource::corners(heightmap, info));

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
        let feed = unit_world(1, at_rest(columns.clone()), 0);
        let setup = UnitsSetup {
            still: Vec::new(),
            world: feed,
            looks: 0,
            posed: Vec::new(),
            capacity: 4,
            tick_hz: 30,
            classes: vec![UnitClass {
                color: [0.5; 3],
                gamut: ae_render::colorspace::Gamut::Bt709,
                floats: false,
            }],
            min_pixels: 8.0,
            models: vec![Some(model)],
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
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::{TerrainSource, lod_view};
    use ae_render::thread::{TargetInfo, run_headless};
    use ae_render::units::{UnitClass, UnitsSetup};
    use glam::{Mat4, Vec2, Vec4};

    let gpu = gpu();
    let heightmap = Heightmap {
        width: 129,
        height: 129,
        data: vec![0.5; 129 * 129],
    };
    let info = TerrainInfo::new(&heightmap, 8.0, 100.0, 0.0, None);
    let source = Arc::new(TerrainSource::corners(heightmap, info));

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
        let feed = unit_world(1, at_rest(columns.clone()), 0);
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
            still: Vec::new(),
            world: feed,
            looks: 0,
            posed: Vec::new(),
            capacity: 16,
            tick_hz: 30,
            classes,
            min_pixels: 8.0,
            models: vec![Some(point), Some(spot)],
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
    use ae_render::terrain::heightmap::Heightmap;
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
    let info = TerrainInfo::new(&heightmap, 8.0, 100.0, 0.0, Some(60.0));
    let source = Arc::new(TerrainSource::corners(heightmap, info));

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

/// The water's lights walked once a quad (`water.lights.quad`): each of its
/// four pixels takes a quarter of the list and all get the sum. Seven lights,
/// so the quarters are uneven, over still, deep water, the sun off, at an odd
/// size, so quads hang over the picture's edges: no light is lost or counted
/// twice, or the picture's brightness would change; only glints move, within
/// their quad. A device without quad operations in fragments draws every
/// pixel's own walk, whatever is asked.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn a_quads_pixels_share_the_waters_lights() {
    use ae_render::terrain::camera::Camera;
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::TerrainSource;
    use ae_render::thread::{TargetInfo, run_headless};
    use glam::{Vec2, Vec3};

    let gpu = gpu();
    let n = 129;
    let heightmap = Heightmap {
        width: n,
        height: n,
        data: vec![0.2; n * n],
    };
    let info = TerrainInfo::new(&heightmap, 8.0, 100.0, 0.0, Some(60.0));
    let source = Arc::new(TerrainSource::corners(heightmap, info));
    let extent = vk::Extent2D {
        width: 321,
        height: 241,
    };
    let lights: Vec<Light> = (0..7)
        .map(|k| {
            let a = k as f32 / 7.0 * std::f32::consts::TAU;
            let at = Vec3::new(512.0 + 25.0 * a.cos(), 72.0, 512.0 + 25.0 * a.sin());
            Light::point(at, Vec3::ONE, 60_000_000.0, 60.0, 1.0)
        })
        .collect();
    let render = |lights: &[Light], settings: &str| -> Vec<u8> {
        let mut app = App::new(source.clone())
            .with_water()
            .with_tone(ae_render::scene::game::ToneParams {
                sun_illuminance: 0.0,
                ..Default::default()
            })
            .with_lights(lights.to_vec());
        app.settings += settings;
        {
            let view = app.view();
            let mut view = view.lock().unwrap();
            view.camera = Camera {
                target: Vec2::new(512.0, 512.0),
                ground: 0.0,
                distance: 120.0,
                yaw: 0.0,
                pitch: 0.6,
                fov_y: 0.8,
            };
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
    let mean = |p: &[u8]| {
        p.chunks(4)
            .map(|c| c[..3].iter().map(|&v| f64::from(v)).sum::<f64>())
            .sum::<f64>()
            / (p.len() / 4 * 3) as f64
    };
    let dark = render(&[], "");
    let own = render(&lights, "water.lights.quad=0\n");
    let shared = render(&lights, "");
    capture("water-lights-own", &own, extent.width, extent.height);
    capture("water-lights-shared", &shared, extent.width, extent.height);
    let differing = own.iter().zip(&shared).filter(|(a, b)| a != b).count();
    println!(
        "mean level: no lights {:.2}, own walk {:.2}, shared {:.2}; bytes differing {differing}",
        mean(&dark),
        mean(&own),
        mean(&shared)
    );
    let lit = mean(&own) - mean(&dark);
    assert!(lit > 3.0, "the lights show on the water: {lit:.2}");
    if gpu.fragment_quads {
        assert!(differing > 0, "the walks are two shaders");
        // One light of the seven is a seventh of it.
        assert!(
            (mean(&shared) - mean(&own)).abs() < 0.03 * lit,
            "a light is lost or counted twice: {:.2} vs {:.2}",
            mean(&shared),
            mean(&own)
        );
    } else {
        assert_eq!(differing, 0, "without quad operations the setting changes nothing");
    }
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
    use ae_render::terrain::heightmap::Heightmap;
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
    let info = TerrainInfo::new(&heightmap, 8.0, 100.0, 0.0, None);
    let source = Arc::new(TerrainSource::corners(heightmap, info));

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

/// The lights' slices fitted to the lights in view (`lights.fit`). Twelve
/// strong lights and twenty weak ones, a tenth as bright each, ring one
/// point of the ground, the sun off. The fit leaves the picture as it is:
/// thinner slices only shorten the lists.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn lights_slices_fit_to_the_lights_in_view() {
    use ae_render::terrain::camera::Camera;
    use ae_render::terrain::heightmap::Heightmap;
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
    let info = TerrainInfo::new(&heightmap, 8.0, 100.0, 0.0, None);
    let source = Arc::new(TerrainSource::corners(heightmap, info));
    let extent = vk::Extent2D {
        width: 320,
        height: 240,
    };
    let camera = Camera {
        target: Vec2::new(512.0, 512.0),
        ground: 0.0,
        distance: 200.0,
        yaw: 0.0,
        pitch: 0.6,
        fov_y: 0.8,
    };
    let ground = Vec3::new(512.0, 80.0, 512.0);
    let ring = |count: usize, turn: f32, intensity: f32| -> Vec<Light> {
        (0..count)
            .map(|k| {
                let a = turn + k as f32 / count as f32 * std::f32::consts::TAU;
                let at = ground + Vec3::new(10.0 * a.cos(), 6.0, 10.0 * a.sin());
                // The range ends the weak lights before the cull's
                // cutoff does (at 32 m, where one gives under one code
                // of the picture), so no list ends a light where it
                // still shows. With a range of 60 m the fit moves 1,053
                // of the picture's bytes by one level.
                Light::point(at, Vec3::ONE, intensity, 30.0, 1.0)
            })
            .collect()
    };
    let all: Vec<Light> = ring(12, 0.0, 400_000.0)
        .into_iter()
        .chain(ring(20, 0.1, 40_000.0))
        .collect();

    let render = |lights: &[Light], settings: &str| -> Vec<u8> {
        let mut app = App::new(source.clone())
            .with_tone(ae_render::scene::game::ToneParams {
                sun_illuminance: 0.0,
                ..Default::default()
            })
            .with_lights(lights.to_vec());
        app.settings += settings;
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
    let reference = render(&all, "lights.fit=0\n");
    let fitted = render(&all, "");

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
    let differing = |a: &[u8], b: &[u8]| a.iter().zip(b).filter(|(x, y)| x != y).count();
    println!(
        "ring centre: unfitted {:.1}, fitted {:.1}; bytes differing: {}",
        luma(&reference),
        luma(&fitted),
        differing(&reference, &fitted)
    );
    assert!(
        luma(&reference) > 60.0 && luma(&reference) < 250.0,
        "the ring lights the ground below white"
    );
    assert_eq!(differing(&reference, &fitted), 0, "the fit leaves the picture as it is");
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
    use ae_render::terrain::heightmap::Heightmap;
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
    let feed = UiFrames::default();
    let publish = |ui: &mut Context| {
        let frame = ui.render([extent.width, extent.height]).unwrap();
        *feed.lock().unwrap() = Some(Arc::new(frame));
    };
    publish(&mut ui);

    let gpu = gpu();
    let cells = (16usize, 16usize);
    let (heightmap, scale, offset) = Heightmap::from_cells(cells, |_, _| 0.0, None);
    let info = TerrainInfo::new(&heightmap, 8.0, scale, offset, None);
    let source = Arc::new(TerrainSource::corners(heightmap, info));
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
    // An empty frame (no document open): the atlas and the image go back
    // too.
    ui.apply(&Command::close("ui/other.rml")).unwrap();
    publish(&mut ui);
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

/// The scene with `particles` (bursts, catalogue, downscale, blend) after 8
/// frames, no bloom (master's `render_particles`).
fn render_particles(
    gpu: &Arc<GpuDevice>,
    source: &Arc<TerrainSource>,
    camera: ae_render::terrain::camera::Camera,
    extent: vk::Extent2D,
    particles: Option<(&[Burst], Vec<EffectDef>, u32, ParticleBlend)>,
) -> Vec<u8> {
    render_particles_lit(
        gpu,
        source,
        camera,
        extent,
        particles,
        &[],
        ToneParams {
            bloom: 0.0,
            ..Default::default()
        },
    )
}

/// [`render_particles`] with fixed lights and a tone.
fn render_particles_lit(
    gpu: &Arc<GpuDevice>,
    source: &Arc<TerrainSource>,
    camera: ae_render::terrain::camera::Camera,
    extent: vk::Extent2D,
    particles: Option<(&[Burst], Vec<EffectDef>, u32, ParticleBlend)>,
    lights: &[Light],
    tone: ToneParams,
) -> Vec<u8> {
    render_particles_frames(gpu, source, camera, extent, particles, lights, tone, 8)
}

/// [`render_particles_lit`] after `frames` frames (the readback clock is
/// frame / 60 s, so the bursts are `(frames - 1) / 60` s old).
#[allow(clippy::too_many_arguments)]
fn render_particles_frames(
    gpu: &Arc<GpuDevice>,
    source: &Arc<TerrainSource>,
    camera: ae_render::terrain::camera::Camera,
    extent: vk::Extent2D,
    particles: Option<(&[Burst], Vec<EffectDef>, u32, ParticleBlend)>,
    lights: &[Light],
    tone: ToneParams,
    frames: usize,
) -> Vec<u8> {
    use ae_render::thread::Headless;
    let mut app = App::new(source.clone()).with_lights(lights.to_vec()).with_tone(tone);
    if let Some((bursts, effects, downscale, blend)) = particles {
        app = app.with_particle_setup(bursts, &effects, downscale, blend);
    }
    {
        let view = app.view();
        let mut view = view.lock().unwrap();
        view.camera = camera;
        view.fog = false;
    }
    let mut run = Headless::new(gpu, &mut app, target(extent.width, extent.height), config()).unwrap();
    run.frames(&mut app, frames).unwrap();
    run.wait().unwrap();
    run.finish().unwrap();
    let pixels = app.readback().unwrap();
    RenderApp::destroy(&mut app, gpu);
    pixels
}

/// Particles that hold still: one colour and size over a long life.
fn still_effect(color: [f32; 4], size: f32, emissive: bool) -> EffectDef {
    EffectDef {
        gamut: ae_render::colorspace::Gamut::Bt709,
        color_start: color,
        color_end: color,
        size: [size, size],
        life: [100.0, 100.0],
        speed: [0.0, 0.0],
        up: 0.0,
        spread: 0.0,
        gravity: 0.0,
        drag: 0.0,
        emissive,
        // The old additive value (exposed at EV14) as cd/m²: 1 / 5.086e-5.
        emission: if emissive { [19_660.8; 2] } else { [0.0; 2] },
        cover: 0.0,
        fade_in: 0.0,
        shape: Default::default(),
        picture: 0,
        versions: 1,
        facing: effects::Facing::Any,
        spin: [0.0; 2],
        size_vary: None,
        bright_vary: None,
        heat: 0.0,
        wear: 0.0,
        relief: 0.0,
        flames: 0.0,
        flame_size: 0.4,
        flame_rise: 0.0,
        flame_fine: 0.0,
        flames_stay: false,
        flames_thrown: false,
        curves: Default::default(),
        light: None,
    }
}

/// Particles (`particles.sim` + `particles.draw`) on flat ground, with
/// static test effects (no motion, long lives):
/// * A blue puff in front of a red one on the same line of sight shows
///   blue, and the frame is byte-identical whichever was emitted first
///   (the sort key carries depth, then slot); swapped in depth, red shows.
/// * A puff under the ground draws nothing (the shader's own depth test).
/// * A puff cut by the ground fades into it: along a screen column through
///   it, no step between neighbouring pixels exceeds a quarter of its
///   strongest contribution (no hard line).
/// * Particles that have died, and a pool never emitted into, draw exactly
///   as no particle renderer at all.
/// * An explosion of the default effects changes the frame, and renders
///   byte-identically twice (clustered depths: the slot in the key orders
///   what the depth does not, whatever order the simulation appended in).
///
/// All of the above at full and at half resolution. Then a depth edge: a
/// puff behind a plateau's rim leaves the plateau untouched at full
/// resolution, and at half resolution the composite does not bleed it onto
/// the plateau (a plain bilinear upsample changes 55 of its pixels), nor
/// lose more than half of it anywhere above the rim (a gross halo).
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn particles_sort_blend_and_soften() {
    use ae_render::terrain::camera::Camera;
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::{TerrainSource, lod_view};
    use glam::{Vec2, Vec3};

    let gpu = gpu();
    let (n, cell, scale, ground) = (65usize, 4.0f32, 100.0f32, 10.0f32);
    let heightmap = Heightmap {
        width: n,
        height: n,
        data: vec![ground / scale; n * n],
    };
    let info = TerrainInfo::new(&heightmap, cell, scale, 0.0, None);
    let source = Arc::new(TerrainSource::corners(heightmap, info));
    let extent = vk::Extent2D {
        width: 320,
        height: 240,
    };
    let mut camera = App::new(source.clone()).view().lock().unwrap().camera;
    camera = Camera {
        target: Vec2::new(128.0, 128.0),
        ground,
        distance: 160.0,
        yaw: 0.0,
        pitch: 0.6,
        ..camera
    };
    let view_proj = lod_view(&source, &camera, extent.width, extent.height).view_proj;
    let eye = camera.eye(|_| ground);
    let pixel = |p: Vec3| -> (u32, u32) {
        let clip = view_proj * p.extend(1.0);
        (
            ((clip.x / clip.w * 0.5 + 0.5) * extent.width as f32) as u32,
            ((clip.y / clip.w * 0.5 + 0.5) * extent.height as f32) as u32,
        )
    };
    let index = |(x, y): (u32, u32)| (y * extent.width + x) as usize * 4;

    let still = |color: [f32; 4], size: f32, emissive: bool, life: f32| EffectDef {
        gamut: ae_render::colorspace::Gamut::Bt709,
        color_start: color,
        color_end: color,
        size: [size, size],
        life: [life, life],
        speed: [0.0, 0.0],
        up: 0.0,
        spread: 0.0,
        gravity: 0.0,
        drag: 0.0,
        emissive,
        // The old additive value (exposed at EV14) as cd/m²: 1 / 5.086e-5.
        emission: if emissive { [19_660.8; 2] } else { [0.0; 2] },
        cover: 0.0,
        fade_in: 0.0,
        shape: Default::default(),
        picture: 0,
        versions: 1,
        facing: effects::Facing::Any,
        spin: [0.0; 2],
        size_vary: None,
        bright_vary: None,
        heat: 0.0,
        wear: 0.0,
        relief: 0.0,
        flames: 0.0,
        flame_size: 0.4,
        flame_rise: 0.0,
        flame_fine: 0.0,
        flames_stay: false,
        flames_thrown: false,
        curves: Default::default(),
        light: None,
    };
    // 0 red, 1 blue, 2 a big grey puff, 3 red that dies at once.
    let effects = vec![
        still([0.9, 0.05, 0.05, 1.0], 12.0, false, 100.0),
        still([0.05, 0.05, 0.9, 1.0], 12.0, false, 100.0),
        still([0.6, 0.6, 0.6, 0.9], 40.0, false, 100.0),
        still([0.9, 0.05, 0.05, 1.0], 12.0, false, 0.02),
    ];
    let one = |pos: Vec3, effect: u32| Burst {
        pos: pos.to_array(),
        ground: false,
        effect,
        count: 1,
        scale: 1.0,
        seed: effect,
    };

    let render_on = |source: &Arc<TerrainSource>, bursts: Option<(&[Burst], Vec<EffectDef>, u32)>| -> Vec<u8> {
        render_particles(
            &gpu,
            source,
            camera,
            extent,
            bursts.map(|(b, e, downscale)| (b, e, downscale, ParticleBlend::Sorted)),
        )
    };
    let render = |bursts: Option<(&[Burst], Vec<EffectDef>, u32)>| render_on(&source, bursts);
    let luma = |p: &[u8], i: usize| p[i] as f32 * 0.3 + p[i + 1] as f32 * 0.59 + p[i + 2] as f32 * 0.11;
    let none = render(None);

    for downscale in [1, 2] {
        println!("downscale {downscale}:");
        let empty = render(Some((&[], effects.clone(), downscale)));
        assert_eq!(
            none.iter().zip(&empty).filter(|(a, b)| a != b).count(),
            0,
            "an empty pool draws nothing"
        );

        // Two puffs 30 m apart on one line of sight, 30 m above the ground.
        let centre = Vec3::new(128.0, 40.0, 128.0);
        let dir = (centre - eye).normalize();
        let (near, far) = (centre - dir * 30.0, centre + dir * 30.0);
        let at = index(pixel(centre));
        let blue_front_a = render(Some((&[one(far, 0), one(near, 1)], effects.clone(), downscale)));
        let blue_front_b = render(Some((&[one(near, 1), one(far, 0)], effects.clone(), downscale)));
        let red_front = render(Some((&[one(near, 0), one(far, 1)], effects.clone(), downscale)));
        let differing = blue_front_a.iter().zip(&blue_front_b).filter(|(a, b)| a != b).count();
        assert_eq!(differing, 0, "the emission order changes {differing} bytes");
        let (b, r) = (&blue_front_a[at..at + 3], &red_front[at..at + 3]);
        println!(
            "  blue in front: {b:?}, red in front: {r:?}, ground: {:?}",
            &none[at..at + 3]
        );
        // Under ACES the half-resolution composite's bilinear mixes some
        // ground into the pixel; the puff still dominates.
        assert!(b[2] as f32 > 1.5 * b[0] as f32, "blue in front shows blue: {b:?}");
        assert!(r[0] as f32 > 1.5 * r[2] as f32, "red in front shows red: {r:?}");

        // Under the ground: nothing; dead: nothing.
        let buried = render(Some((
            &[one(Vec3::new(128.0, ground - 20.0, 128.0), 0)],
            effects.clone(),
            downscale,
        )));
        assert_eq!(
            none.iter().zip(&buried).filter(|(a, b)| a != b).count(),
            0,
            "a buried puff draws"
        );
        let dead = render(Some((&[one(centre, 3)], effects.clone(), downscale)));
        assert_eq!(
            none.iter().zip(&dead).filter(|(a, b)| a != b).count(),
            0,
            "a dead puff draws"
        );

        // A big puff half in the ground: its contribution along the screen
        // column through it changes smoothly.
        let low = Vec3::new(128.0, ground, 128.0);
        let soft = render(Some((&[one(low, 2)], effects.clone(), downscale)));
        let (cx, cy) = pixel(low);
        let column: Vec<f32> = (cy.saturating_sub(60)..(cy + 60).min(extent.height))
            .map(|y| (luma(&soft, index((cx, y))) - luma(&none, index((cx, y)))).abs())
            .collect();
        let strongest = column.iter().cloned().fold(0.0, f32::max);
        let step = column.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0, f32::max);
        println!("  ground-cut puff: strongest {strongest:.1}, largest step {step:.1}");
        assert!(strongest > 25.0, "the puff shows: {strongest}");
        assert!(step < 0.25 * strongest, "a hard edge: step {step} of {strongest}");

        // The default effects.
        let boom = render(Some((
            &explosion([128.0, 2.0, 128.0], true, 1.0, 7),
            default_effects(),
            downscale,
        )));
        let changed = none.iter().zip(&boom).filter(|(a, b)| a != b).count();
        println!("  explosion: {changed} bytes changed");
        assert!(changed > 1000, "an explosion shows: {changed} bytes");
        // About 90 particles at clustered depths, appended by the simulation
        // in whatever order its invocations run: the same frame every time.
        let again = render(Some((
            &explosion([128.0, 2.0, 128.0], true, 1.0, 7),
            default_effects(),
            downscale,
        )));
        let differing = boom.iter().zip(&again).filter(|(a, b)| a != b).count();
        assert_eq!(differing, 0, "the same explosion twice differs in {differing} bytes");
    }

    // A depth edge: a plateau 30 m above the ground on the camera's side,
    // its rim 10 m before the target, and a puff on the line of sight
    // through the rim, 40 m beyond it (its sphere's front is behind every
    // plateau pixel). At full resolution the plateau is untouched; at half
    // resolution, the depth-aware composite must not bleed the smoke onto
    // the plateau either, and must still show it over the ground behind.
    let toward_eye = (Vec2::new(eye.x, eye.z) - camera.target).normalize();
    let plateau = ground + 30.0;
    let mut data = vec![ground / scale; n * n];
    for (i, h) in data.iter_mut().enumerate() {
        let p = Vec2::new((i % n) as f32 * cell, (i / n) as f32 * cell);
        if (p - camera.target).dot(toward_eye) > 10.0 {
            *h = plateau / scale;
        }
    }
    let heightmap = Heightmap {
        width: n,
        height: n,
        data,
    };
    let info = TerrainInfo::new(&heightmap, cell, scale, 0.0, None);
    let cliff = Arc::new(TerrainSource::corners(heightmap, info));
    let rim = (camera.target + toward_eye * 10.0).extend(plateau);
    let rim = Vec3::new(rim.x, plateau, rim.y);
    let behind = rim + (rim - eye).normalize() * 40.0;
    let bare = render_on(&cliff, None);
    let full = render_on(&cliff, Some((&[one(behind, 2)], effects.clone(), 1)));
    let half = render_on(&cliff, Some((&[one(behind, 2)], effects.clone(), 2)));
    let (mut shown, mut bled, mut worst, mut halo, mut lost) = (0, 0, 0.0f32, 0, 0.0f32);
    for i in (0..bare.len()).step_by(4) {
        let (f, h) = (
            (luma(&full, i) - luma(&bare, i)).abs(),
            (luma(&half, i) - luma(&bare, i)).abs(),
        );
        if f > 20.0 {
            shown += 1;
            // Smoke over the ground right above the rim, lost at half
            // resolution (a halo around the plateau).
            if h < 0.5 * f {
                halo += 1;
            }
            lost += (f - h).max(0.0);
        }
        // Untouched at full resolution: the plateau (and what the puff misses).
        if f == 0.0 && h > 4.0 {
            bled += 1;
            worst = worst.max(h);
        }
    }
    println!(
        "depth edge: {shown} pixels show the puff at full resolution; at half, {bled} untouched pixels changed (worst {worst:.1}), {halo} lost more than half of it, lost {:.0} luma in all",
        lost
    );
    assert!(shown > 200, "the puff shows above the rim: {shown}");
    assert!(
        bled <= 4,
        "smoke bleeds onto the plateau at half resolution: {bled} pixels (worst {worst:.1})"
    );
    assert!(
        halo <= 4,
        "smoke leaves a halo above the rim at half resolution: {halo} pixels"
    );
    assert_clean(&gpu);
}

/// The tile-binned packets (mode 8 of `~/particles`) draw the same puffs as
/// the sorted draw at both resolutions, keep the centre sort's order, and
/// carry the per-particle glow through their own composite:
/// * a blue puff in front of a red one shows blue at full and at half
///   resolution;
/// * a puff under the ground and a dead one draw nothing (byte-identical to
///   no particle renderer);
/// * an explosion changes the frame;
/// * a fire in front of smoke still blooms at both resolutions.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn particles_packets_both_resolutions() {
    use ae_render::scene::game::{BLOOM_STRENGTH, ToneParams};
    use ae_render::terrain::camera::Camera;
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::{TerrainSource, lod_view};
    use glam::{Vec2, Vec3, Vec4};

    let gpu = gpu();
    let (n, cell, scale, ground) = (65usize, 4.0f32, 100.0f32, 10.0f32);
    let heightmap = Heightmap {
        width: n,
        height: n,
        data: vec![ground / scale; n * n],
    };
    let info = TerrainInfo::new(&heightmap, cell, scale, 0.0, None);
    let source = Arc::new(TerrainSource::corners(heightmap, info));
    let extent = vk::Extent2D {
        width: 320,
        height: 240,
    };
    let mut camera = App::new(source.clone()).view().lock().unwrap().camera;
    camera = Camera {
        target: Vec2::new(128.0, 128.0),
        ground,
        distance: 160.0,
        yaw: 0.0,
        pitch: 0.6,
        ..camera
    };
    let view_proj = lod_view(&source, &camera, extent.width, extent.height).view_proj;
    let eye = camera.eye(|_| ground);
    let index = |p: Vec3| {
        let clip = view_proj * p.extend(1.0);
        (((clip.y / clip.w * 0.5 + 0.5) * extent.height as f32) as usize * extent.width as usize
            + ((clip.x / clip.w * 0.5 + 0.5) * extent.width as f32) as usize)
            * 4
    };
    let still = |color: [f32; 4], size: f32, emissive: bool| -> EffectDef {
        EffectDef {
            gamut: ae_render::colorspace::Gamut::Bt709,
            color_start: color,
            color_end: color,
            size: [size, size],
            life: [100.0, 100.0],
            speed: [0.0, 0.0],
            up: 0.0,
            spread: 0.0,
            gravity: 0.0,
            drag: 0.0,
            emissive,
            emission: if emissive { [40_000.0; 2] } else { [0.0; 2] },
            cover: 0.0,
            fade_in: 0.0,
            shape: Default::default(),
            picture: 0,
            versions: 1,
            facing: effects::Facing::Any,
            spin: [0.0; 2],
            size_vary: None,
            bright_vary: None,
            heat: 0.0,
            wear: 0.0,
            relief: 0.0,
            flames: 0.0,
            flame_size: 0.4,
            flame_rise: 0.0,
            flame_fine: 0.0,
            flames_stay: false,
            flames_thrown: false,
            curves: Default::default(),
            light: None,
        }
    };
    let effects = vec![
        still([0.9, 0.05, 0.05, 1.0], 12.0, false),
        still([0.05, 0.05, 0.9, 1.0], 12.0, false),
    ];
    let one = |pos: Vec3, effect: u32| Burst {
        pos: pos.to_array(),
        ground: false,
        effect,
        count: 1,
        scale: 1.0,
        seed: effect,
    };
    let centre = Vec3::new(128.0, 40.0, 128.0);
    let dir = (centre - eye).normalize();
    let (near, far) = (centre - dir * 30.0, centre + dir * 30.0);
    let none = render_particles(&gpu, &source, camera, extent, None);
    let luma = |p: &[u8], i: usize| p[i] as f32 * 0.3 + p[i + 1] as f32 * 0.59 + p[i + 2] as f32 * 0.11;

    for downscale in [1, 2] {
        let render = |blend, bursts: &[Burst]| {
            render_particles(
                &gpu,
                &source,
                camera,
                extent,
                Some((bursts, effects.clone(), downscale, blend)),
            )
        };
        let packets = render(ParticleBlend::Packets, &[one(far, 0), one(near, 1)]);
        let sorted = render(ParticleBlend::Sorted, &[one(far, 0), one(near, 1)]);
        let at = index(centre);
        let (p, s) = (&packets[at..at + 3], &sorted[at..at + 3]);
        println!("downscale {downscale}: packets {p:?}, sorted {s:?}");
        if let Ok(dir) = std::env::var("AE_TEST_CAPTURE_DIR") {
            let mut ppm = format!("P6\n{} {}\n255\n", extent.width, extent.height).into_bytes();
            ppm.extend(packets.chunks(4).flat_map(|p| [p[0], p[1], p[2]]));
            std::fs::write(
                std::path::Path::new(&dir).join(format!("particles-packets-{downscale}.ppm")),
                ppm,
            )
            .unwrap();
            let mut ppm = format!("P6\n{} {}\n255\n", extent.width, extent.height).into_bytes();
            ppm.extend(sorted.chunks(4).flat_map(|p| [p[0], p[1], p[2]]));
            std::fs::write(
                std::path::Path::new(&dir).join(format!("particles-sorted-{downscale}.ppm")),
                ppm,
            )
            .unwrap();
        }
        assert!(
            p[2] as f32 > 1.5 * p[0] as f32,
            "packets show blue in front at {downscale}: {p:?}"
        );
        assert!(
            s[2] as f32 > 1.5 * s[0] as f32,
            "sorted show blue in front at {downscale}: {s:?}"
        );

        let buried = render(
            ParticleBlend::Packets,
            &[one(Vec3::new(128.0, ground - 20.0, 128.0), 0)],
        );
        assert_eq!(
            none.iter().zip(&buried).filter(|(a, b)| a != b).count(),
            0,
            "a buried puff draws with the packets at {downscale}"
        );
        let boom = render(ParticleBlend::Packets, &explosion([128.0, 2.0, 128.0], true, 1.0, 7));
        let changed = none.iter().zip(&boom).filter(|(a, b)| a != b).count();
        assert!(
            changed > 500,
            "an explosion shows with the packets at {downscale}: {changed} bytes"
        );
    }

    // The fire in front of the smoke, as the half-resolution glow test.
    let fire_effect = still([1.0, 0.6, 0.2, 1.0], 6.0, true);
    let smoke_effect = still([0.09, 0.085, 0.08, 0.8], 16.0, false);
    let glow_effects = vec![fire_effect, smoke_effect];
    let fire = Vec3::new(128.0, ground + 3.0, 128.0);
    let back = (fire - eye).normalize();
    let smoke = Vec3::new(fire.x + back.x * 3.0, ground + 3.0, fire.z + back.z * 3.0);
    let bursts = [
        Burst {
            pos: fire.to_array(),
            ground: true,
            effect: 0,
            count: 1,
            scale: 1.0,
            seed: 1,
        },
        Burst {
            pos: smoke.to_array(),
            ground: true,
            effect: 1,
            count: 1,
            scale: 1.0,
            seed: 2,
        },
    ];
    let clip = view_proj * Vec4::new(fire.x, fire.y, fire.z, 1.0);
    let (cu, cv) = (
        ((clip.x / clip.w * 0.5 + 0.5) * extent.width as f32) as i32,
        ((clip.y / clip.w * 0.5 + 0.5) * extent.height as f32) as i32,
    );
    let ring = |on: &[u8], off: &[u8]| -> f32 {
        let luma_at = |p: &[u8], x: i32, y: i32| {
            let i = ((y * extent.width as i32 + x) * 4) as usize;
            luma(p, i)
        };
        let mut spread = 0.0f32;
        for y in (cv - 30)..=(cv + 30) {
            for x in (cu - 30)..=(cu + 30) {
                let d = ((x - cu).pow(2) + (y - cv).pow(2)) as f32;
                if ((10.0 * 10.0)..=(30.0 * 30.0)).contains(&d) {
                    spread = spread.max(luma_at(on, x, y) - luma_at(off, x, y));
                }
            }
        }
        spread
    };
    for downscale in [1, 2] {
        let render = |bloom: f32| {
            render_particles_lit(
                &gpu,
                &source,
                camera,
                extent,
                Some((&bursts, glow_effects.clone(), downscale, ParticleBlend::Packets)),
                &[],
                ToneParams {
                    bloom,
                    ..Default::default()
                },
            )
        };
        let (off, on) = (render(0.0), render(BLOOM_STRENGTH));
        let glow = ring(&on, &off);
        println!("packets downscale {downscale}: fire glow spread {glow:.1} luma");
        assert!(
            glow > 2.0,
            "the packets' fire glow is missing at {downscale}: {glow:.1}"
        );
    }
    assert_clean(&gpu);
}

/// Water a burst threw (`flames_thrown`): both renderers draw the same threads
/// (the packets carry them packed), which are not the plain puffs, and another
/// burst has others.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn thrown_water_is_the_same_in_both_renderers() {
    use ae_render::scene::game::ToneParams;
    use ae_render::terrain::camera::Camera;
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::TerrainSource;
    use glam::Vec2;

    let gpu = gpu();
    let (n, cell, scale, ground) = (65usize, 4.0f32, 100.0f32, 10.0f32);
    let heightmap = Heightmap {
        width: n,
        height: n,
        data: vec![ground / scale; n * n],
    };
    let info = TerrainInfo::new(&heightmap, cell, scale, 0.0, None);
    let source = Arc::new(TerrainSource::corners(heightmap, info));
    let extent = vk::Extent2D {
        width: 480,
        height: 360,
    };
    let mut camera = App::new(source.clone()).view().lock().unwrap().camera;
    camera = Camera {
        target: Vec2::new(128.0, 128.0),
        ground,
        distance: 30.0,
        yaw: 0.0,
        pitch: 0.6,
        ..camera
    };
    let water = |flames: f32| EffectDef {
        life: [5.0, 5.0],
        speed: [6.0, 40.0],
        up: 0.6,
        gravity: 9.0,
        drag: 0.4,
        flames,
        flame_size: 0.0625,
        flame_fine: 1.0,
        flames_thrown: true,
        ..still_effect([0.5, 0.5, 0.5, 0.8], 10.0, false)
    };
    let render = |flames: f32, seed: u32, blend| {
        let burst = Burst {
            pos: [128.0, ground + 1.0, 128.0],
            ground: false,
            effect: 0,
            count: 60,
            scale: 1.0,
            seed,
        };
        let drawn = (&[burst][..], vec![water(flames)], 1, blend);
        render_particles_frames(
            &gpu,
            &source,
            camera,
            extent,
            Some(drawn),
            &[],
            ToneParams::default(),
            30,
        )
    };
    let apart = |a: &[u8], b: &[u8]| {
        let off: Vec<u32> = a.iter().zip(b).map(|(a, b)| a.abs_diff(*b) as u32).collect();
        (
            off.iter().sum::<u32>() as f32 / off.len() as f32,
            off.iter().filter(|d| **d > 24).count(),
        )
    };
    let packets = render(0.8, 7, ParticleBlend::Packets);
    let sorted = render(0.8, 7, ParticleBlend::Sorted);
    let (same, plain, other) = (
        apart(&packets, &sorted),
        apart(&packets, &render(0.0, 7, ParticleBlend::Packets)),
        apart(&packets, &render(0.8, 8, ParticleBlend::Packets)),
    );
    println!("thrown water: renderers {same:?}, plain puffs {plain:?}, another burst {other:?}");
    assert!(plain.0 > 0.5 && other.0 > 0.5, "{plain:?} {other:?}");
    assert!(
        same.0 < 0.1 * plain.0 && same.1 < plain.1 / 20,
        "{same:?} against {plain:?}"
    );
    assert_clean(&gpu);
}

/// The packets' checkerboard at full resolution (`particles.checkerboard`,
/// on by default) against every pixel shaded:
/// * an explosion: the rebuilt pixels stay close to the traced ones (the
///   neighbours that differ sharply have the pixel between them traced);
/// * a spark about 1.5 pixels across, centred on a shaded pixel and on a
///   skipped one (whose shaded neighbours it does not reach: a small puff
///   forces the trace), draws as with every pixel shaded.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn particles_packets_checkerboard() {
    check_particle_reconstruction(false);
}

#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn particles_packets_quad() {
    check_particle_reconstruction(true);
}

fn check_particle_reconstruction(quad: bool) {
    use ae_render::terrain::camera::Camera;
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::{TerrainSource, lod_view};
    use ae_render::thread::Headless;
    use glam::{Vec2, Vec3, Vec4};

    let gpu = gpu();
    let (n, cell, scale, ground) = (65usize, 4.0f32, 100.0f32, 10.0f32);
    let heightmap = Heightmap {
        width: n,
        height: n,
        data: vec![ground / scale; n * n],
    };
    let info = TerrainInfo::new(&heightmap, cell, scale, 0.0, None);
    let source = Arc::new(TerrainSource::corners(heightmap, info));
    let extent = vk::Extent2D {
        width: if quad { 321 } else { 320 },
        height: if quad { 243 } else { 240 },
    };
    let mut camera = App::new(source.clone()).view().lock().unwrap().camera;
    camera = Camera {
        target: Vec2::new(128.0, 128.0),
        ground,
        distance: 160.0,
        yaw: 0.0,
        pitch: 0.6,
        ..camera
    };
    let view_proj = lod_view(&source, &camera, extent.width, extent.height).view_proj;
    let eye = camera.eye(|_| ground);
    let render = |bursts: &[Burst], effects: &[EffectDef], checkerboard: bool| -> Vec<u8> {
        let mut app = App::new(source.clone()).with_tone(ae_render::scene::game::ToneParams {
            bloom: 0.0,
            ..Default::default()
        });
        app.settings += &format!("particles.quad={}\n", u8::from(quad));
        app.settings += &format!("particles.checkerboard={}\n", u8::from(checkerboard));
        app = app.with_particle_setup(bursts, effects, 1, ParticleBlend::Packets);
        {
            let view = app.view();
            let mut view = view.lock().unwrap();
            view.camera = camera;
            view.fog = false;
        }
        let mut run = Headless::new(&gpu, &mut app, target(extent.width, extent.height), config()).unwrap();
        run.frames(&mut app, 8).unwrap();
        run.wait().unwrap();
        run.finish().unwrap();
        let pixels = app.readback().unwrap();
        RenderApp::destroy(&mut app, &gpu);
        pixels
    };
    let save = |name: &str, pixels: &[u8]| {
        let name = if quad {
            name.replace("checker", "quad")
        } else {
            name.to_string()
        };
        if let Ok(dir) = std::env::var("AE_TEST_CAPTURE_DIR") {
            let mut ppm = format!("P6\n{} {}\n255\n", extent.width, extent.height).into_bytes();
            ppm.extend(pixels.chunks(4).flat_map(|p| [p[0], p[1], p[2]]));
            std::fs::write(std::path::Path::new(&dir).join(name), ppm).unwrap();
        }
    };

    // An explosion: the catalogue's effects.
    let boom = explosion([128.0, 2.0, 128.0], true, 1.0, 7);
    let effects = default_effects();
    let checker = render(&boom, &effects, true);
    let exact = render(&boom, &effects, false);
    save("particles-checker-boom.ppm", &checker);
    save("particles-checker-boom-exact.ppm", &exact);
    let diffs: Vec<u8> = checker.iter().zip(&exact).map(|(a, b)| a.abs_diff(*b)).collect();
    let mean = diffs.iter().map(|&d| d as f64).sum::<f64>() / diffs.len() as f64;
    let max = diffs.iter().copied().max().unwrap_or(0);
    let over = diffs.chunks(4).filter(|p| p[..3].iter().any(|&d| d > 16)).count();
    println!("explosion, checkerboard against every pixel: mean {mean:.3} max {max}, {over} pixels over 16");
    assert!(
        mean < 0.5,
        "the checkerboard strays from the traced explosion: mean {mean:.3}"
    );
    if quad {
        // A tile's last column and row have no sample past them in the tile:
        // they must be as good as the rest, or smoke shows a 16-pixel grid.
        let off = diffs
            .chunks(4)
            .enumerate()
            .filter(|(i, p)| {
                let (x, y) = (*i as u32 % extent.width, *i as u32 / extent.width);
                (x % 16 == 15 || y % 16 == 15) && p[..3].iter().any(|&d| d > 3)
            })
            .count();
        println!("explosion, the tiles' last columns and rows: {off} pixels over 3");
        assert!(off <= 5, "the explosion's tiles show at their borders: {off} pixels");
    }

    // A spark about 1.5 pixels across, centred on a pixel's centre.
    let centre = Vec3::new(128.0, 40.0, 128.0);
    let clip = view_proj * centre.extend(1.0);
    let at_pixel = |x: u32, y: u32| -> Vec3 {
        let ndc = Vec2::new(
            (x as f32 + 0.5) / extent.width as f32 * 2.0 - 1.0,
            (y as f32 + 0.5) / extent.height as f32 * 2.0 - 1.0,
        );
        let p = view_proj.inverse() * Vec4::new(ndc.x * clip.w, ndc.y * clip.w, clip.z, clip.w);
        p.truncate() / p.w
    };
    let right = (centre - eye).cross(Vec3::Y).normalize();
    let screen = |p: Vec3| {
        let c = view_proj * p.extend(1.0);
        Vec2::new(c.x / c.w * extent.width as f32, c.y / c.w * extent.height as f32) * 0.5
    };
    let per_metre = (screen(centre + right) - screen(centre)).length();
    let spark = EffectDef {
        gamut: ae_render::colorspace::Gamut::Bt709,
        color_start: [1.0, 0.7, 0.3, 1.0],
        color_end: [1.0, 0.7, 0.3, 1.0],
        size: [1.5 / per_metre; 2],
        life: [100.0, 100.0],
        speed: [0.0, 0.0],
        up: 0.0,
        spread: 0.0,
        gravity: 0.0,
        drag: 0.0,
        emissive: true,
        emission: [40_000.0; 2],
        cover: 0.0,
        fade_in: 0.0,
        shape: Default::default(),
        picture: 0,
        versions: 1,
        facing: effects::Facing::Any,
        spin: [0.0; 2],
        size_vary: None,
        bright_vary: None,
        heat: 0.0,
        wear: 0.0,
        relief: 0.0,
        flames: 0.0,
        flame_size: 0.4,
        flame_rise: 0.0,
        flame_fine: 0.0,
        flames_stay: false,
        flames_thrown: false,
        curves: Default::default(),
        light: None,
    };
    let none = render(&[], &[spark], true);
    // Shaded where x + y is even (tiles start at multiples of 16).
    for (x, y, what) in [(160u32, 120u32, "shaded"), (161, 120, "skipped")] {
        let burst = Burst {
            pos: at_pixel(x, y).to_array(),
            ground: false,
            effect: 0,
            count: 1,
            scale: 1.0,
            seed: 1,
        };
        let checker = render(&[burst], &[spark], true);
        let exact = render(&[burst], &[spark], false);
        let i = ((y * extent.width + x) * 4) as usize;
        let lit = (0..3).map(|c| exact[i + c] as i32 - none[i + c] as i32).max().unwrap();
        let mut worst = 0u8;
        for wy in y - 3..=y + 3 {
            for wx in x - 3..=x + 3 {
                let j = ((wy * extent.width + wx) * 4) as usize;
                for c in 0..3 {
                    worst = worst.max(checker[j + c].abs_diff(exact[j + c]));
                }
            }
        }
        println!("spark on a {what} pixel: lit by {lit}, checkerboard against every pixel: max {worst} around it");
        assert!(lit > 20, "the spark on the {what} pixel does not show: {lit}");
        assert!(
            worst <= 2,
            "the spark on the {what} pixel differs with the checkerboard: {worst}"
        );
    }

    // More ranks in a bin than one streamed chunk (2,048): 2,100 all but
    // clear puffs in front of a blue one, which comes last in the stream.
    let still = |color: [f32; 4]| EffectDef {
        color_start: color,
        color_end: color,
        size: [12.0, 12.0],
        emissive: false,
        emission: [0.0; 2],
        ..spark
    };
    let layers = [still([0.0, 0.0, 0.0, 1e-5]), still([0.05, 0.05, 0.9, 1.0])];
    let dir = (centre - eye).normalize();
    let deep = [
        Burst {
            pos: (centre - dir * 20.0).to_array(),
            ground: false,
            effect: 0,
            count: 2100,
            scale: 1.0,
            seed: 3,
        },
        Burst {
            pos: centre.to_array(),
            ground: false,
            effect: 1,
            count: 1,
            scale: 1.0,
            seed: 4,
        },
    ];
    let i = {
        let c = view_proj * centre.extend(1.0);
        let (x, y) = (
            ((c.x / c.w * 0.5 + 0.5) * extent.width as f32) as u32,
            ((c.y / c.w * 0.5 + 0.5) * extent.height as f32) as u32,
        );
        ((y * extent.width + x) * 4) as usize
    };
    let mut frames = Vec::new();
    for checkerboard in [false, true] {
        let mut app = App::new(source.clone()).with_tone(ae_render::scene::game::ToneParams {
            bloom: 0.0,
            ..Default::default()
        });
        app.settings += &format!("particles.quad={}\n", u8::from(quad));
        app.settings += &format!(
            "particles.capacity=4096\nparticles.checkerboard={}\n",
            u8::from(checkerboard)
        );
        app = app.with_particle_setup(&deep, &layers, 1, ParticleBlend::Packets);
        {
            let view = app.view();
            let mut view = view.lock().unwrap();
            view.camera = camera;
            view.fog = false;
        }
        let mut run = Headless::new(&gpu, &mut app, target(extent.width, extent.height), config()).unwrap();
        run.frames(&mut app, 8).unwrap();
        run.wait().unwrap();
        run.finish().unwrap();
        let pixels = app.readback().unwrap();
        RenderApp::destroy(&mut app, &gpu);
        let p = &pixels[i..i + 3];
        println!("2,101 ranks in a bin, checkerboard {checkerboard}: {p:?} at the blue puff");
        assert!(
            p[2] as f32 > 1.5 * p[0] as f32,
            "the blue puff past the first chunk is missing (checkerboard {checkerboard}): {p:?}"
        );
        frames.push(pixels);
    }
    // Its edges are traced (they differ sharply): the repair walk streams
    // past the first chunk too.
    let diffs: Vec<u8> = frames[0].iter().zip(&frames[1]).map(|(a, b)| a.abs_diff(*b)).collect();
    let mean = diffs.iter().map(|&d| d as f64).sum::<f64>() / diffs.len() as f64;
    let max = diffs.iter().copied().max().unwrap_or(0);
    println!("2,101 ranks in a bin, checkerboard against every pixel: mean {mean:.3} max {max}");
    assert!(
        mean < 0.5 && max < 40,
        "the checkerboard strays past the first chunk: mean {mean:.3} max {max}"
    );
    assert_clean(&gpu);
}

/// A medium's light from the clustered lights arrives as illuminance: at
/// the same distance, four times the intensity adds four times the light,
/// well past the old 10-bit ceiling (1022) that saturated every light over
/// about 1 000 lx.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn particles_light_by_illuminance() {
    use Light;
    use ae_render::scene::game::ToneParams;
    use ae_render::terrain::camera::Camera;
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::{TerrainSource, lod_view};
    use glam::{Vec2, Vec3};

    let gpu = gpu();
    let (n, cell, scale, ground) = (65usize, 4.0f32, 100.0f32, 10.0f32);
    let heightmap = Heightmap {
        width: n,
        height: n,
        data: vec![ground / scale; n * n],
    };
    let info = TerrainInfo::new(&heightmap, cell, scale, 0.0, None);
    let source = Arc::new(TerrainSource::corners(heightmap, info));
    let extent = vk::Extent2D {
        width: 320,
        height: 240,
    };
    let mut camera = App::new(source.clone()).view().lock().unwrap().camera;
    camera = Camera {
        target: Vec2::new(128.0, 128.0),
        ground,
        distance: 160.0,
        yaw: 0.0,
        pitch: 0.6,
        ..camera
    };
    let view_proj = lod_view(&source, &camera, extent.width, extent.height).view_proj;
    let puff = Vec3::new(128.0, 40.0, 128.0);
    let clip = view_proj * puff.extend(1.0);
    let at = (
        ((clip.x / clip.w * 0.5 + 0.5) * extent.width as f32) as u32,
        ((clip.y / clip.w * 0.5 + 0.5) * extent.height as f32) as u32,
    );
    let index = (at.1 * extent.width + at.0) as usize * 4;

    // Opaque smoke, so the pixel is the puff's radiance alone; the sun is
    // off and Clamp decodes the stored values linearly.
    let effect = still_effect([0.2, 0.2, 0.2, 1.0], 12.0, false);
    let burst = Burst {
        pos: puff.to_array(),
        ground: false,
        effect: 0,
        count: 1,
        scale: 1.0,
        seed: 7,
    };
    let tone = ToneParams {
        ev100: 14.0,
        sun_illuminance: 0.0,
        bloom: 0.0,
        auto: false,
        ..Default::default()
    };
    // 10 m from the puff: 10 000 lx at 1e6 cd, 40 000 lx at 4e6 cd.
    let light = |intensity: f32| Light::point(Vec3::new(128.0, 40.0, 138.0), Vec3::ONE, intensity, 0.0, 0.05);
    let render = |lights: &[Light]| {
        render_particles_lit(
            &gpu,
            &source,
            camera,
            extent,
            Some((&[burst], vec![effect], 1, ParticleBlend::Sorted)),
            lights,
            tone,
        )
    };
    let dark = render(&[]);
    let dim = render(&[light(1.0e6)]);
    let bright = render(&[light(4.0e6)]);
    let decode = |p: &[u8], c: usize| {
        let v = p[index + c] as f32 / 255.0;
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    let add = |p: &[u8]| (0..3).map(|c| decode(p, c) - decode(&dark, c)).sum::<f32>() / 3.0;
    let (dim, bright) = (add(&dim), add(&bright));
    println!(
        "clustered light on a puff: {dim:.4}, 4x: {bright:.4} (ratio {:.2})",
        bright / dim
    );
    assert!(dim > 0.02, "the light lights the puff: {dim}");
    assert!(
        (bright / dim - 4.0).abs() < 0.2,
        "the puff sees illuminance, not a clipped coefficient: {bright:.4} / {dim:.4}"
    );
    assert_clean(&gpu);
}

/// The half-resolution sorted particles keep their glow per particle: a
/// fire in front of smoke still blooms (the smoke behind it must not mask
/// it). The composite adds a separate half-resolution glow target instead
/// of classifying the accumulated colour by its alpha, which lost the
/// fire's emission wherever smoke shared the half texel.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn half_resolution_fire_in_front_of_smoke_blooms() {
    use ae_render::scene::game::{BLOOM_STRENGTH, ToneParams};
    use ae_render::terrain::camera::Camera;
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::{TerrainSource, lod_view};
    use glam::{Vec2, Vec3, Vec4};

    let gpu = gpu();
    let (n, scale, ground) = (65usize, 100.0f32, 10.0f32);
    let heightmap = Heightmap {
        width: n,
        height: n,
        data: vec![ground / scale; n * n],
    };
    let info = TerrainInfo::new(&heightmap, 4.0, scale, 0.0, None);
    let source = Arc::new(TerrainSource::corners(heightmap, info));
    let extent = vk::Extent2D {
        width: 320,
        height: 240,
    };
    let camera = Camera {
        target: Vec2::new(128.0, 128.0),
        ground,
        distance: 120.0,
        yaw: 0.0,
        pitch: 0.7,
        fov_y: 0.8,
    };

    // The fire in front of the smoke, and the smoke in front of it (the
    // offset along the view ray flips the sort order). Both hold still:
    // this is about the sorted glow, not the simulation.
    let eye = lod_view(&source, &camera, extent.width, extent.height).pos;
    let fire = Vec3::new(128.0, ground + 3.0, 128.0);
    let back = (fire - eye).normalize();
    let mut fire_effect = still_effect([1.0, 0.6, 0.2, 1.0], 6.0, true);
    fire_effect.emission = [40_000.0; 2];
    let smoke_effect = still_effect([0.09, 0.085, 0.08, 0.8], 16.0, false);
    let effects = vec![fire_effect, smoke_effect];
    let bursts = |toward_eye: f32| -> [Burst; 2] {
        let smoke = Vec3::new(
            fire.x + back.x * 3.0 * toward_eye,
            ground + 3.0,
            fire.z + back.z * 3.0 * toward_eye,
        );
        [
            Burst {
                pos: fire.to_array(),
                ground: true,
                effect: 0,
                count: 1,
                scale: 1.0,
                seed: 1,
            },
            Burst {
                pos: smoke.to_array(),
                ground: true,
                effect: 1,
                count: 1,
                scale: 1.0,
                seed: 2,
            },
        ]
    };
    let behind = bursts(1.0);
    let front = bursts(-1.0);

    let render = |bursts: &[Burst], bloom: f32, downscale: u32| -> Vec<u8> {
        render_particles_lit(
            &gpu,
            &source,
            camera,
            extent,
            Some((bursts, effects.clone(), downscale, ParticleBlend::Sorted)),
            &[],
            ToneParams {
                bloom,
                ..Default::default()
            },
        )
    };
    let ring = |on: &[u8], off: &[u8]| -> f32 {
        let clip =
            lod_view(&source, &camera, extent.width, extent.height).view_proj * Vec4::new(fire.x, fire.y, fire.z, 1.0);
        let (cu, cv) = (
            (clip.x / clip.w * 0.5 + 0.5) * extent.width as f32,
            (clip.y / clip.w * 0.5 + 0.5) * extent.height as f32,
        );
        let (cu, cv) = (cu as i32, cv as i32);
        let luma = |p: &[u8], x: i32, y: i32| -> f32 {
            let i = ((y * extent.width as i32 + x) * 4) as usize;
            0.3 * p[i] as f32 + 0.59 * p[i + 1] as f32 + 0.11 * p[i + 2] as f32
        };
        let mut spread = 0.0f32;
        for y in (cv - 30)..=(cv + 30) {
            for x in (cu - 30)..=(cu + 30) {
                let d = ((x - cu).pow(2) + (y - cv).pow(2)) as f32;
                if ((10.0 * 10.0)..=(30.0 * 30.0)).contains(&d) {
                    spread = spread.max(luma(on, x, y) - luma(off, x, y));
                }
            }
        }
        spread
    };
    let half_off = render(&behind, 0.0, 2);
    let half_on = render(&behind, BLOOM_STRENGTH, 2);
    let full_off = render(&behind, 0.0, 1);
    let full_on = render(&behind, BLOOM_STRENGTH, 1);
    let front_off = render(&front, 0.0, 2);
    let front_on = render(&front, BLOOM_STRENGTH, 2);
    let half = ring(&half_on, &half_off);
    let full = ring(&full_on, &full_off);
    let occluded = ring(&front_on, &front_off);
    println!(
        "particle glow: half-resolution spread {half:.1} luma; full-resolution {full:.1}; smoke in front {occluded:.1}"
    );
    assert!(
        half > 2.0,
        "the fire's glow is lost behind the smoke at half resolution: {half:.1}"
    );
    assert!(full > 2.0, "the full-resolution fire's glow is missing: {full:.1}");
    assert!(
        occluded > 0.5,
        "smoke in front removed all of the fire's glow: {occluded:.1}"
    );
    assert!(
        occluded < half * 0.9,
        "smoke in front did not take its share: {occluded:.1} of {half:.1}"
    );
    assert_clean(&gpu);
}

/// The explosion's fire covers the ground: with its light off (emission 0,
/// so only what it covers shows), the ground behind the fireball's core is
/// mostly hidden while it burns. Purely additive fire hid nothing, so
/// wherever SDR did not clip (an HDR display's headroom, or a fading fire)
/// the ground and its scorch mark showed through it.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn explosion_fire_covers_the_ground() {
    use ae_render::scene::game::ToneParams;
    use ae_render::terrain::camera::Camera;
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::{TerrainSource, lod_view};
    use glam::{Vec2, Vec3, Vec4};

    let gpu = gpu();
    let (n, scale, ground) = (65usize, 100.0f32, 10.0f32);
    let heightmap = Heightmap {
        width: n,
        height: n,
        data: vec![ground / scale; n * n],
    };
    let info = TerrainInfo::new(&heightmap, 4.0, scale, 0.0, None);
    let source = Arc::new(TerrainSource::corners(heightmap, info));
    let extent = vk::Extent2D {
        width: 320,
        height: 240,
    };
    let camera = Camera {
        target: Vec2::new(128.0, 128.0),
        ground,
        distance: 80.0,
        yaw: 0.0,
        pitch: 0.9,
        fov_y: 0.8,
    };
    let at = Vec3::new(128.0, 1.0, 128.0);
    // Flash and fire only (the smoke covers by its own opacity), giving no
    // light and lighting nothing: what is left of the ground is what they
    // let through.
    let mut effects = default_effects();
    for e in [effect::FLASH, effect::FIRE] {
        effects[e as usize].emission = [0.0; 2];
        effects[e as usize].light = None;
    }
    let bursts = [effect::FLASH, effect::FIRE].map(|effect| Burst {
        pos: at.to_array(),
        ground: true,
        effect,
        count: if effect == effect::FLASH { 2 } else { 24 },
        scale: 1.0,
        seed: 7,
    });
    let tone = ToneParams {
        bloom: 0.0,
        ..Default::default()
    };
    let clip =
        lod_view(&source, &camera, extent.width, extent.height).view_proj * Vec4::new(at.x, ground + 2.0, at.z, 1.0);
    let (cu, cv) = (
        ((clip.x / clip.w * 0.5 + 0.5) * extent.width as f32) as i32,
        ((clip.y / clip.w * 0.5 + 0.5) * extent.height as f32) as i32,
    );
    let linear = |c: u8| -> f32 {
        let c = c as f32 / 255.0;
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    let luma = |p: &[u8], x: i32, y: i32| -> f32 {
        let i = ((y * extent.width as i32 + x) * 4) as usize;
        0.2126 * linear(p[i]) + 0.7152 * linear(p[i + 1]) + 0.0722 * linear(p[i + 2])
    };
    // The ground's share left within `r` pixels of the burst's centre.
    let through = |on: &[u8], off: &[u8], r: i32| -> f32 {
        let (mut sum, mut count) = (0.0f32, 0usize);
        for y in (cv - r)..=(cv + r) {
            for x in (cu - r)..=(cu + r) {
                if (x - cu).pow(2) + (y - cv).pow(2) <= r * r {
                    sum += luma(on, x, y) / luma(off, x, y).max(1e-4);
                    count += 1;
                }
            }
        }
        sum / count as f32
    };
    // At 0.6 s the fire has risen off the ground and faded (its opacity
    // falls to 0 over its life): the scorch mark's fade-in takes over.
    for (frames, most) in [(7usize, 0.1f32), (19, 0.2), (37, 0.9)] {
        let bare = render_particles_frames(&gpu, &source, camera, extent, None, &[], tone, frames);
        let shot = render_particles_frames(
            &gpu,
            &source,
            camera,
            extent,
            Some((&bursts, effects.clone(), 2, ParticleBlend::Sorted)),
            &[],
            tone,
            frames,
        );
        let (core, wide) = (through(&shot, &bare, 6), through(&shot, &bare, 20));
        let age = (frames - 1) as f32 / 60.0;
        println!("fire cover at {age:.2} s: ground through the core {core:.3}, within 20 px {wide:.3}");
        assert!(
            core <= most,
            "the fire lets {core:.3} of the ground through its core at {age:.2} s"
        );
    }
    assert_clean(&gpu);
}

/// The particles' coloured shadows (`shadows.particles` into
/// `shadows.color`), on flat ground with one unit (the units' map, and so
/// the colour target, exist only with units), still test effects:
/// * Orange smoke 25 m up tints the ground in its shadow: green and blue
///   drop well below red there (the sky light, not tinted, stays).
/// * The ground away from the shadow and from the puff on screen is
///   byte-identical to no particles.
/// * A puff buried just under the unit and the ground, all of them nearer
///   the sun than it although within its disc as the sun sees it, leaves
///   the frame byte-identical to no particles (the depth in alpha).
/// * The same puff off screen still tints its shadow in view (the casters
///   are every live particle, not the camera's list).
/// * The same puff emissive (fire, sparks) casts nothing.
/// * Shadows switched off with smoke draw as no shadows at all.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn particles_cast_coloured_shadows() {
    use ae_render::terrain::camera::Camera;
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::sun;
    use ae_render::terrain::view::{TerrainSource, lod_view};
    use ae_render::thread::{Headless, TargetInfo};
    use ae_render::units::{UnitClass, UnitsSetup};
    use glam::{Vec2, Vec3};

    let gpu = gpu();
    let (n, cell, scale, ground) = (65usize, 4.0f32, 100.0f32, 10.0f32);
    let heightmap = Heightmap {
        width: n,
        height: n,
        data: vec![ground / scale; n * n],
    };
    let info = TerrainInfo::new(&heightmap, cell, scale, 0.0, None);
    let source = Arc::new(TerrainSource::corners(heightmap, info));
    let extent = vk::Extent2D {
        width: 320,
        height: 240,
    };
    let mut camera = App::new(source.clone()).view().lock().unwrap().camera;
    camera = Camera {
        target: Vec2::new(128.0, 128.0),
        ground,
        distance: 160.0,
        yaw: 0.0,
        pitch: 1.3,
        ..camera
    };
    let view_proj = lod_view(&source, &camera, extent.width, extent.height).view_proj;
    let eye = camera.eye(|_| ground);
    let pixel = |p: Vec3| -> Option<usize> {
        let clip = view_proj * p.extend(1.0);
        let (u, v) = (
            (clip.x / clip.w * 0.5 + 0.5) * extent.width as f32,
            (clip.y / clip.w * 0.5 + 0.5) * extent.height as f32,
        );
        (clip.w > 0.0 && u >= 2.0 && v >= 2.0 && u < extent.width as f32 - 2.0 && v < extent.height as f32 - 2.0)
            .then(|| (v as usize * extent.width as usize + u as usize) * 4)
    };
    let sun_dir = sun::direction();
    // Distance from sphere centre `c` to the ray from `o` along `d`
    // (infinite when the centre is behind it).
    let ray_gap = |o: Vec3, d: Vec3, c: Vec3| {
        let d = d.normalize();
        let t = (c - o).dot(d);
        if t <= 0.0 {
            f32::INFINITY
        } else {
            (c - o - d * t).length()
        }
    };

    // The unit at the target; the smoke's shadow centred 30 m from it.
    let unit = (128.0f32, 128.0f32, 1.0f32, 0.0f32, 6.0f32);
    let radius = 10.0f32;
    let shadow_at = Vec3::new(150.0, ground, 150.0);
    let smoke_at = shadow_at + sun_dir * (25.0 / sun_dir.y);
    // Buried under the unit: its sunward surface 0.5 m under the ground.
    let buried_at = Vec3::new(unit.0, ground - radius - 0.5, unit.1);
    let effects = vec![
        still_effect([1.0, 0.45, 0.1, 0.9], 2.0 * radius, false),
        still_effect([1.0, 0.45, 0.1, 0.9], 2.0 * radius, true),
    ];
    let one = |pos: Vec3, effect: u32| Burst {
        pos: pos.to_array(),
        ground: false,
        effect,
        count: 1,
        scale: 1.0,
        seed: 3,
    };

    let render = |bursts: Option<&[Burst]>, shadows: bool, view_shadows: bool, name: &str| -> Vec<u8> {
        let mut columns: [Vec<u32>; ATTRIBUTE_COUNT] = Default::default();
        let (x, z, hx, hz, r) = unit;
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
        let feed = unit_world(1, at_rest(columns), 0);
        let classes = vec![UnitClass {
            gamut: ae_render::colorspace::Gamut::Bt709,
            color: [0.45, 0.45, 0.45],
            floats: false,
        }];
        let mut app = App::new(source.clone())
            .with_units(UnitsSetup {
                still: Vec::new(),
                world: feed,
                looks: 0,
                posed: Vec::new(),
                capacity: 16,
                tick_hz: 30,
                classes,
                min_pixels: 6.0,
                models: Vec::new(),
            })
            .with_tone(ae_render::scene::game::ToneParams {
                bloom: 0.0,
                ..Default::default()
            });
        if shadows {
            app = app.with_shadows();
        }
        if let Some(bursts) = bursts {
            app = app.with_particle_setup(bursts, &effects, 2, ParticleBlend::Sorted);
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
        run.frames(&mut app, 8).unwrap();
        run.wait().unwrap();
        run.finish().unwrap();
        let pixels = app.readback().unwrap();
        if let Ok(dir) = std::env::var("AE_TEST_CAPTURE_DIR") {
            let mut ppm = format!("P6\n{} {}\n255\n", extent.width, extent.height).into_bytes();
            ppm.extend(pixels.chunks(4).flat_map(|p| [p[0], p[1], p[2]]));
            std::fs::write(
                std::path::Path::new(&dir).join(format!("particle-shadows-{name}.ppm")),
                ppm,
            )
            .unwrap();
        }
        ae_render::thread::RenderApp::destroy(&mut app, &gpu);
        pixels
    };
    let plain = render(None, true, true, "plain");
    let smoke = render(Some(&[one(smoke_at, 0)]), true, true, "smoke");
    let sparks = render(Some(&[one(smoke_at, 1)]), true, true, "emissive");
    let buried = render(Some(&[one(buried_at, 0)]), true, true, "buried");
    // Off screen, its shadow on screen: the first place up-sun of the
    // target where no point within 1.6 radii of its centre is in view
    // (clear of the simulation's frustum test, which keeps a sphere
    // touching the view).
    let up_sun = Vec3::new(sun_dir.x, 0.0, sun_dir.z).normalize();
    let sphere: Vec<Vec3> = (0..27)
        .filter(|&k| k != 13)
        .map(|k| {
            Vec3::new((k % 3) as f32 - 1.0, (k / 3 % 3) as f32 - 1.0, (k / 9) as f32 - 1.0).normalize() * 1.6 * radius
        })
        .collect();
    let unseen_at = (0..400)
        .map(|t| Vec3::new(camera.target.x, ground, camera.target.y) + up_sun * t as f32 + sun_dir * (25.0 / sun_dir.y))
        .find(|&c| sphere.iter().all(|&d| pixel(c + d).is_none()))
        .expect("an off-screen place");
    let unseen = render(Some(&[one(unseen_at, 0)]), true, true, "unseen");
    let off = render(Some(&[one(smoke_at, 0)]), true, false, "off");
    let never = render(Some(&[one(smoke_at, 0)]), false, true, "never");

    // The ground on a 0.5 m grid, away from the unit and from the puff as
    // the camera sees it: deep in the smoke's shadow (the sun ray through
    // its inner 40 %), or clear of it (outside 1.6 radii).
    let (mut deep, mut clear, mut under, mut deep_unseen) = (Vec::new(), Vec::new(), 0, Vec::new());
    let light = |p: Vec3| p - sun_dir * p.dot(sun_dir);
    for iz in 0..=400 {
        for ix in 0..=400 {
            let p = Vec3::new(28.0 + ix as f32 * 0.5, ground + 0.01, 28.0 + iz as f32 * 0.5);
            let Some(i) = pixel(p) else { continue };
            if (Vec2::new(p.x, p.z) - Vec2::new(unit.0, unit.1)).length() < 2.0 * unit.4 {
                continue;
            }
            if ray_gap(p, sun_dir, unseen_at) < 0.4 * radius {
                deep_unseen.push(i);
            }
            // Within the buried puff's disc as the sun sees it.
            if (light(p) - light(buried_at)).length() < 0.9 * radius {
                under += 1;
            }
            if ray_gap(eye, p - eye, smoke_at) < 1.6 * radius {
                continue;
            }
            let gap = ray_gap(p, sun_dir, smoke_at);
            if gap < 0.4 * radius {
                deep.push(i);
            } else if gap > 1.6 * radius {
                clear.push(i);
            }
        }
    }
    println!(
        "{} ground points deep in the smoke's shadow, {} clear of it, {under} within the buried puff's disc, {} deep in the off-screen smoke's shadow",
        deep.len(),
        clear.len(),
        deep_unseen.len()
    );
    assert!(
        deep.len() > 200 && clear.len() > 20000 && under > 300 && deep_unseen.len() > 100,
        "{} deep, {} clear, {under} under, {} unseen",
        deep.len(),
        clear.len(),
        deep_unseen.len()
    );

    let ratio = |on: &[u8], i: usize, c: usize| on[i + c] as f32 / plain[i + c].max(1) as f32;
    // Orange smoke: red passes, blue least (green between); in sRGB bytes,
    // with the sky's light untinted.
    let tinted = deep
        .iter()
        .filter(|&&i| {
            ratio(&smoke, i, 2) < 0.9 * ratio(&smoke, i, 0)
                && ratio(&smoke, i, 2) < ratio(&smoke, i, 1)
                && ratio(&smoke, i, 1) < ratio(&smoke, i, 0)
        })
        .count();
    let mean = |c: usize| deep.iter().map(|&i| ratio(&smoke, i, c)).sum::<f32>() / deep.len() as f32;
    println!(
        "smoke's shadow: mean ratio to no particles r {:.2} g {:.2} b {:.2}; {tinted} of {} tinted",
        mean(0),
        mean(1),
        mean(2),
        deep.len()
    );
    assert!(
        tinted * 10 >= deep.len() * 9,
        "the smoke's shadow is not tinted: {tinted} of {}",
        deep.len()
    );
    assert!(
        mean(0) > 0.95 && mean(2) < 0.85,
        "the smoke lets red through and stops blue: r {:.2} b {:.2}",
        mean(0),
        mean(2)
    );
    let bluer = deep_unseen
        .iter()
        .filter(|&&i| ratio(&unseen, i, 2) < 0.9 * ratio(&unseen, i, 0))
        .count();
    println!("off-screen smoke: {bluer} of {} tinted", deep_unseen.len());
    assert!(
        bluer * 10 >= deep_unseen.len() * 9,
        "smoke off screen does not shade the view: {bluer} of {}",
        deep_unseen.len()
    );
    let changed =
        |frame: &[u8], points: &[usize]| points.iter().filter(|&&i| frame[i..i + 3] != plain[i..i + 3]).count();
    assert_eq!(
        changed(&smoke, &clear),
        0,
        "the ground clear of the smoke's shadow changes"
    );
    assert_eq!(
        changed(&sparks, &deep) + changed(&sparks, &clear),
        0,
        "an emissive puff casts a shadow"
    );
    let differing = |a: &[u8], b: &[u8]| a.iter().zip(b).filter(|(x, y)| x != y).count();
    assert_eq!(
        differing(&plain, &buried),
        0,
        "a puff under the ground tints what is above it"
    );
    assert_eq!(differing(&off, &never), 0, "shadows switched off draw as no shadows");
    assert_clean(&gpu);
}

/// The particles' coloured shadows at the colour map's resolution
/// (`shadows.color`, 384 texels a cascade): flat ground under black puffs
/// 10 m up, seen from 160 m through a narrow lens (0.125 rad), so a colour
/// texel of the finest cascade (0.33 m) spans about 8 pixels. The puffs are
/// placed in light space against that texel grid (`shadows.rs`'s
/// `cascades`: its edges at multiples of 1/3 m along the sun's basis).
/// * A puff of 1.5 texels' radius at a texel's corner: its shadow's edge is
///   a ramp, not a step on the texel grid. Between neighbouring pixels the
///   darkening changes by under 0.3 of its deepest (0.18 measured: 0.02 of
///   0.11, the sun's share of this ground's light). With alpha, the
///   casters' depth, filtered bilinearly (blended with the empty texels
///   around, it cut the shadow at the covered texels' centres) the whole
///   0.11 was one step.
/// * A puff of 0.4 texel's radius at six phases across a texel (a corner,
///   a centre and four between): each darkens the ground under it, a faint
///   smudge (a conserving splat: its optical depth over a tent a texel
///   wide each way), and the summed darkening varies by under 1.5 times
///   between them (1.25 measured). Drawn at its size, none left a shadow.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn particle_shadows_ramp_across_texels_and_keep_small_puffs() {
    use ae_render::terrain::camera::Camera;
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::terrain::sun;
    use ae_render::terrain::view::lod_view;
    use ae_render::thread::Headless;
    use ae_render::units::{UnitClass, UnitsSetup};
    use glam::{Vec2, Vec3};

    let gpu = gpu();
    let (n, cell, scale, ground) = (65usize, 4.0f32, 100.0f32, 10.0f32);
    let heightmap = Heightmap {
        width: n,
        height: n,
        data: vec![ground / scale; n * n],
    };
    let info = TerrainInfo::new(&heightmap, cell, scale, 0.0, None);
    let source = Arc::new(TerrainSource::corners(heightmap, info));
    let extent = vk::Extent2D {
        width: 640,
        height: 480,
    };
    let camera = Camera {
        target: Vec2::new(128.0, 128.0),
        ground,
        distance: 160.0,
        yaw: 0.0,
        pitch: 1.3,
        fov_y: 0.125,
    };
    let view_proj = lod_view(&source, &camera, extent.width, extent.height).view_proj;
    let eye = camera.eye(|_| ground);
    let pixel = |p: Vec3| -> Option<usize> {
        let clip = view_proj * p.extend(1.0);
        let (u, v) = (
            (clip.x / clip.w * 0.5 + 0.5) * extent.width as f32,
            (clip.y / clip.w * 0.5 + 0.5) * extent.height as f32,
        );
        (clip.w > 0.0 && u >= 1.0 && v >= 1.0 && u < extent.width as f32 - 1.0 && v < extent.height as f32 - 1.0)
            .then(|| (v as usize * extent.width as usize + u as usize) * 4)
    };
    // The light's basis (`shadows.rs` `light_basis`) and the finest
    // cascade's colour texel: radius 64 m (the view's outer cascade is
    // 512 m) over 384 texels.
    let sun_dir = sun::direction();
    let right = Vec3::Y.cross(sun_dir).normalize();
    let up = sun_dir.cross(right);
    let texel = 2.0 * 64.0 / 384.0;
    // A puff `height` above the ground at light-space (x, y) in texels.
    let puff_at = |x: f32, y: f32, height: f32| {
        let flat = right * (x * texel) + up * (y * texel);
        flat + sun_dir * ((ground + height - flat.y) / sun_dir.y)
    };
    // The ground at the same light-space point: the shadow's centre.
    let shadow_of = |x: f32, y: f32| puff_at(x, y, 0.0);
    let light = |p: Vec3| Vec2::new(p.dot(right), p.dot(up)) / texel;
    let centre = light(Vec3::new(camera.target.x, ground, camera.target.y)).round();
    // The big puff left of the view's centre, the small ones in a row
    // right of it, 7 texels apart plus a sixth of a texel each.
    let big = (centre.x - 14.0, centre.y);
    let small: Vec<(f32, f32)> = (0..6)
        .map(|k| {
            let phase = k as f32 / 6.0;
            (centre.x + 2.0 + 7.0 * k as f32 + phase, centre.y + 4.0 + phase)
        })
        .collect();
    let (big_radius, small_radius) = (1.5 * texel, 0.4 * texel);
    let effects = vec![
        still_effect([0.0, 0.0, 0.0, 1.0], 2.0 * big_radius, false),
        still_effect([0.0, 0.0, 0.0, 1.0], 2.0 * small_radius, false),
    ];
    let one = |pos: Vec3, effect: u32| Burst {
        pos: pos.to_array(),
        ground: false,
        effect,
        count: 1,
        scale: 1.0,
        seed: 3,
    };
    let puffs: Vec<(Vec3, f32)> = std::iter::once((puff_at(big.0, big.1, 10.0), big_radius))
        .chain(small.iter().map(|&(x, y)| (puff_at(x, y, 10.0), small_radius)))
        .collect();
    let bursts: Vec<Burst> = puffs
        .iter()
        .enumerate()
        .map(|(k, &(p, _))| one(p, (k > 0) as u32))
        .collect();

    let render = |bursts: Option<&[Burst]>, name: &str| -> Vec<u8> {
        // One unit, out of view (the colour map exists only with units).
        let mut columns: [Vec<u32>; ATTRIBUTE_COUNT] = Default::default();
        let (x, z, hx, hz, r) = (30.0f32, 30.0f32, 1.0f32, 0.0f32, 2.0f32);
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
        let mut app = App::new(source.clone())
            .with_units(UnitsSetup {
                still: Vec::new(),
                world: unit_world(1, at_rest(columns), 0),
                looks: 0,
                posed: Vec::new(),
                capacity: 16,
                tick_hz: 30,
                classes: vec![UnitClass {
                    gamut: ae_render::colorspace::Gamut::Bt709,
                    color: [0.45, 0.45, 0.45],
                    floats: false,
                }],
                min_pixels: 6.0,
                models: Vec::new(),
            })
            .with_tone(ToneParams {
                bloom: 0.0,
                ..Default::default()
            })
            .with_shadows();
        if let Some(bursts) = bursts {
            app = app.with_particle_setup(bursts, &effects, 2, ParticleBlend::Sorted);
        }
        {
            let view = app.view();
            let mut view = view.lock().unwrap();
            view.camera = camera;
            view.fog = false;
        }
        let mut run = Headless::new(&gpu, &mut app, target(extent.width, extent.height), config()).unwrap();
        run.frames(&mut app, 8).unwrap();
        run.wait().unwrap();
        run.finish().unwrap();
        let pixels = app.readback().unwrap();
        capture(
            &format!("particle-shadow-texels-{name}"),
            &pixels,
            extent.width,
            extent.height,
        );
        RenderApp::destroy(&mut app, &gpu);
        pixels
    };
    let plain = render(None, "plain");
    let smoke = render(Some(&bursts), "smoke");

    // Distance from sphere centre `c` to the ray from `o` along `d`.
    let ray_gap = |o: Vec3, d: Vec3, c: Vec3| {
        let d = d.normalize();
        let t = (c - o).dot(d);
        if t <= 0.0 {
            f32::INFINITY
        } else {
            (c - o - d * t).length()
        }
    };
    // The ground's darkening by the smoke (blue, sRGB bytes), on a 0.025 m
    // grid within `reach` texels (in light space) of `at`, away from the
    // puffs as the camera sees them: by pixel.
    let darkening = |at: (f32, f32), reach: f32| -> BTreeMap<usize, f32> {
        let mut out = BTreeMap::new();
        let middle = shadow_of(at.0, at.1);
        let steps = (reach * texel / 0.025).ceil() as i32 * 2;
        for iz in -steps..=steps {
            for ix in -steps..=steps {
                let p = Vec3::new(middle.x + ix as f32 * 0.025, ground, middle.z + iz as f32 * 0.025);
                let l = light(p);
                if (l.x - at.0).abs() > reach || (l.y - at.1).abs() > reach {
                    continue;
                }
                if puffs.iter().any(|&(c, r)| ray_gap(eye, p - eye, c) < r + 0.5) {
                    continue;
                }
                if let Some(i) = pixel(p) {
                    out.insert(i, 1.0 - smoke[i + 2] as f32 / plain[i + 2].max(1) as f32);
                }
            }
        }
        out
    };

    // 1. The big puff's shadow: its deepest, and the largest change
    //    between pixels side by side or one above the other.
    let width = extent.width as usize * 4;
    let shade = darkening(big, 5.0);
    let deepest = shade.values().cloned().fold(0.0f32, f32::max);
    let jump = shade
        .iter()
        .flat_map(|(&i, &d)| {
            [i + 4, i + width]
                .into_iter()
                .filter_map(|j| shade.get(&j))
                .map(move |&e| (d - e).abs())
                .collect::<Vec<_>>()
        })
        .fold(0.0f32, f32::max);
    println!(
        "big puff: {} pixels, deepest darkening {deepest:.2}, largest step between neighbours {jump:.2}",
        shade.len()
    );
    assert!(
        shade.len() > 2000,
        "the big puff's shadow in view: {} pixels",
        shade.len()
    );
    assert!(deepest > 0.06, "the big puff darkens the ground: {deepest:.2}");
    assert!(
        jump < 0.3 * deepest,
        "the big puff's shadow steps: {jump:.2} between neighbouring pixels of {deepest:.2}"
    );

    // 2. The small puffs: each darkens the ground under it.
    let sums: Vec<f32> = small
        .iter()
        .map(|&at| {
            let shade = darkening(at, 2.0);
            assert!(
                shade.len() > 500,
                "a small puff's shadow in view: {} pixels",
                shade.len()
            );
            shade.values().filter(|&&d| d > 0.0).sum::<f32>()
        })
        .collect();
    println!("small puffs: summed darkening by phase {sums:.1?}");
    let (low, high) = (
        sums.iter().cloned().fold(f32::INFINITY, f32::min),
        sums.iter().cloned().fold(0.0f32, f32::max),
    );
    assert!(low > 1.0, "a small puff leaves no shadow: {sums:.1?}");
    assert!(
        high < 1.5 * low,
        "the small puffs' shadows vary with their phase: {sums:.1?}"
    );
    assert_clean(&gpu);
}

/// HDR output (M13 stage 2): an emitter decodes above paper white, and
/// nothing decodes above the display's peak. A 203-nit paper white and a
/// 441-nit peak (the reference display's): the explosion's flash is several
/// scene units, which the curve places above 1.0 (paper white) and below
/// peak / paper white.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn hdr_emitters_reach_above_paper_white_and_stop_at_peak() {
    use ae_render::encode::{DisplayLevels, OutputEncoding};
    use ae_render::scene::game::ToneParams;
    use ae_render::terrain::camera::Camera;
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::TerrainSource;
    use ae_render::thread::{Headless, TargetInfo};
    use glam::Vec2;

    let gpu = gpu();
    let n = 65;
    let heightmap = Heightmap {
        width: n,
        height: n,
        data: vec![0.1; n * n],
    };
    let info = TerrainInfo::new(&heightmap, 4.0, 100.0, 0.0, None);
    let source = Arc::new(TerrainSource::corners(heightmap, info));
    let extent = vk::Extent2D {
        width: 320,
        height: 240,
    };
    let levels = DisplayLevels {
        paper_white: 203.0,
        peak: 441.0,
    };
    let mut app = App::new(source.clone())
        .with_display(OutputEncoding::Hdr10Pq, levels)
        .with_particle_setup(
            &explosion([128.0, 2.0, 128.0], true, 3.0, 7),
            &default_effects(),
            1,
            ParticleBlend::Sorted,
        )
        .with_tone(ToneParams {
            bloom: 0.0,
            ..Default::default()
        });
    {
        let view = app.view();
        let mut view = view.lock().unwrap();
        view.camera = Camera {
            target: Vec2::new(128.0, 128.0),
            ground: 0.0,
            distance: 40.0,
            yaw: 0.0,
            pitch: 0.5,
            fov_y: 0.8,
        };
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
    let mut run = Headless::new(&gpu, &mut app, target, config).unwrap();
    // The flash lives about 0.2 s: watch the first ten frames. The brightest
    // pixel is its core; across every frame, no channel is above the peak.
    let mut best = (0.0f32, 0u32, 0u32);
    let mut worst_channel = 0.0f32;
    let mut band = false;
    for _ in 0..10 {
        run.frames(&mut app, 1).unwrap();
        run.wait().unwrap();
        let pixels = app.readback().unwrap();
        for p in 0..(extent.width * extent.height) as usize {
            let nits = hdr10_nits(&pixels, p * 4);
            worst_channel = worst_channel.max(nits[0].max(nits[1]).max(nits[2]));
            let y = y2020(nits);
            band |= y > levels.paper_white && y < levels.peak;
            if y > best.0 {
                best = (y, p as u32 % extent.width, p as u32 / extent.width);
            }
        }
    }
    run.finish().unwrap();
    ae_render::thread::RenderApp::destroy(&mut app, &gpu);
    let (y, x, py) = best;
    eprintln!(
        "explosion: brightest pixel ({x}, {py}) decodes to {y:.1} nits; worst channel {worst_channel:.1}; a gradient band above paper white: {} (paper white {:.0}, peak {:.0})",
        band, levels.paper_white, levels.peak
    );
    assert!(y > levels.paper_white, "the emitter is above paper white: {y}");
    assert!(
        band,
        "some pixel is between paper white and the peak (a gradient, not only a clamp)"
    );
    assert!(
        worst_channel <= levels.peak * 1.01,
        "nothing is above the peak: {worst_channel}"
    );
    assert_clean(&gpu);
}

/// M13 stage 4: a colour authored in P3 and uploaded into the default
/// BT.709 working space keeps its wide gamut through `post.encode`. The
/// fire's death tint (the module's effect catalogue, tagged `p3`) has a negative
/// blue channel in BT.709; the display intermediate keeps the colour in the
/// working space, and only `post.encode` maps it to P3, where it decodes
/// back as the authored colour instead of being clipped to BT.709.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn p3_authored_effect_survives_post_encode() {
    use ae_render::colorspace::{self, Gamut, WorkingSpace};
    use ae_render::encode::{DisplayLevels, OutputEncoding};

    let gpu = gpu();
    let extent = vk::Extent2D { width: 4, height: 4 };
    let levels = DisplayLevels {
        paper_white: 203.0,
        peak: 1000.0,
    };
    let fire = default_effects()[effect::FIRE as usize];
    let authored = [fire.color_end[0], fire.color_end[1], fire.color_end[2]];
    // The upload (ParticleRenderer::new): from the effect's gamut into the
    // working space.
    let display = colorspace::convert(Gamut::P3, Gamut::Bt709, authored);
    assert!(display[2] < -0.01, "the display value is outside BT.709: {display:?}");
    let frames = encode_values(
        &gpu,
        OutputEncoding::Hdr10Pq,
        extent,
        levels,
        WorkingSpace::Bt709,
        Gamut::P3,
        &[[display[0], display[1], display[2], 1.0]],
    );
    let nits = hdr10_nits(&frames[0], 0);
    let p3 = colorspace::convert(Gamut::Bt2020, Gamut::P3, nits.map(|n| n / levels.paper_white));
    let back = colorspace::convert(Gamut::P3, Gamut::Bt709, p3);
    eprintln!(
        "P3 fire end: authored {authored:.4?} -> display (709) {display:.4?} -> decoded P3 {p3:.4?} (709 {back:.4?})"
    );
    // The decoded P3 colour is the authored one within the 10-bit PQ's
    // quantization, and it is still outside BT.709.
    for k in 0..3 {
        assert!(
            (p3[k] - authored[k]).abs() < 0.02,
            "P3 channel {k}: {} vs {}",
            p3[k],
            authored[k]
        );
    }
    assert!(back.iter().any(|v| *v < -0.01), "still outside BT.709: {back:?}");
    assert_clean(&gpu);
}

/// Run `post.encode` over a constant display image and return the target's
/// bytes for each value: a hand-built graph (no scene), so the values the
/// shader encodes are exact.
fn encode_values(
    gpu: &Arc<GpuDevice>,
    encoding: ae_render::encode::OutputEncoding,
    extent: vk::Extent2D,
    levels: ae_render::encode::DisplayLevels,
    working: ae_render::colorspace::WorkingSpace,
    gamut: ae_render::colorspace::Gamut,
    values: &[[f32; 4]],
) -> Vec<Vec<u8>> {
    use ae_framegraph::{FrameGraph, LoadOp, PassKind, ResourceId, Role, ShaderStage};
    use ae_render::encode::{DISPLAY_FORMAT, Encode};
    use ae_render::executor::{Binding, BufferBinding, ImageBinding, PassContext, Recorder};

    struct Paint {
        display: ResourceId,
        target: ResourceId,
        buffer: ResourceId,
        encode: Encode,
        sampler: u32,
        encoding: ae_render::encode::OutputEncoding,
        levels: ae_render::encode::DisplayLevels,
        working: ae_render::colorspace::WorkingSpace,
        gamut: ae_render::colorspace::Gamut,
        value: [f32; 4],
    }
    impl Recorder<u8> for Paint {
        fn clear_color(&self, _pass: &u8, resource: ResourceId) -> [f32; 4] {
            if resource == self.display { self.value } else { [0.0; 4] }
        }
        fn record(&mut self, pass: &u8, ctx: &PassContext<'_>) -> anyhow::Result<()> {
            match *pass {
                // The fill pass draws nothing: the clear is the display's
                // value.
                1 => {
                    self.encode
                        .write(ctx.slot, self.encoding, self.levels, self.working, self.gamut);
                    self.encode.record(ctx, ctx.image(self.display)?, self.sampler)?;
                }
                3 => demo::record_readback(ctx, ctx.image(self.target)?, ctx.buffer(self.buffer)?),
                _ => {}
            }
            Ok(())
        }
    }

    let format = encoding.readback_format();
    let size = extent.width as u64 * extent.height as u64 * encoding.bytes_per_pixel();
    let display_desc = ImageDesc::color_2d(
        DISPLAY_FORMAT,
        extent.width,
        extent.height,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
    );
    let target_desc = ImageDesc::color_2d(
        format,
        extent.width,
        extent.height,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
    );
    let buffer_desc = BufferDesc {
        size,
        usage: vk::BufferUsageFlags::TRANSFER_DST,
    };
    let mut graph = FrameGraph::<u8>::new();
    let display = graph.image("display", display_desc, ResourceClass::External);
    let target = graph.image("target", target_desc, ResourceClass::External);
    let buffer = graph.buffer("readback", buffer_desc, ResourceClass::External);
    graph
        .pass("fill", PassKind::Graphics, 0)
        .color(display, LoadOp::Clear)
        .id();
    graph
        .pass("encode", PassKind::Graphics, 1)
        .sampled(display, ShaderStage::Fragment)
        .color(target, LoadOp::DontCare)
        .id();
    graph
        .pass("copy", PassKind::Transfer, 2)
        .access(target, Role::TransferSrc)
        .access(buffer, Role::TransferDst)
        .id();
    graph
        .pass("host read", PassKind::Transfer, 3)
        .access(buffer, Role::HostRead)
        .root()
        .id();

    let mut image = OwnedImage::new(gpu, display_desc, "display").unwrap();
    let mut out = OwnedImage::new(gpu, target_desc, "target").unwrap();
    let mut readback = OwnedBuffer::new(gpu, buffer_desc, MemoryLocation::GpuToCpu, "readback").unwrap();
    let mut executor = Executor::new(gpu.clone(), ExecutorConfig::default()).unwrap();
    let display_handle = executor
        .bindless_mut()
        .sampled_2d(image.view, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .unwrap();
    let bindings = [
        Binding::Image(ImageBinding {
            initial: vk::ImageLayout::UNDEFINED,
            image: image.image,
            view: image.view,
            format: display_desc.format,
            extent,
            range: image.range(),
            identity: (0xBEEF << 40) | 1,
            sampled: Some(display_handle.0.index),
            storage: None,
        }),
        Binding::Image(ImageBinding {
            initial: vk::ImageLayout::UNDEFINED,
            image: out.image,
            view: out.view,
            format: target_desc.format,
            extent,
            range: out.range(),
            identity: (0xBEEF << 40) | 2,
            sampled: None,
            storage: None,
        }),
        Binding::Buffer(BufferBinding {
            buffer: readback.buffer,
            offset: 0,
            size,
            identity: (0xBEEF << 40) | 3,
            storage: None,
        }),
    ];
    let sampler_info = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::NEAREST)
        .min_filter(vk::Filter::NEAREST);
    let sampler_index = executor.bindless_mut().sampler(&sampler_info).unwrap().index;
    let encode = Encode::new(gpu, executor.bindless_mut(), encoding, format, 2).unwrap();
    let mut paint = Paint {
        display,
        target,
        buffer,
        encode,
        sampler: sampler_index,
        encoding,
        levels,
        working,
        gamut,
        value: [0.0; 4],
    };
    executor.set_graph(graph).unwrap();
    let mut frames = Vec::new();
    for value in values {
        paint.value = *value;
        let token = executor.begin_frame().unwrap();
        executor
            .execute(
                token,
                &mut paint,
                &|resource| bindings.get(resource.index()).copied(),
                &[],
                &[],
            )
            .unwrap();
        executor.wait(token).unwrap();
        frames.push(readback.mapped().unwrap().to_vec());
    }
    paint.encode.destroy(gpu);
    image.destroy(gpu);
    out.destroy(gpu);
    readback.destroy(gpu);
    frames
}

/// Decals on a step heightmap (2 m cells, steps along x): a plateau 30 m
/// high ending in a 20 m cliff facing +x down to ground at 10 m, and a 6 m
/// step up to 36 m at its far side. A test atlas of eight stripes across
/// the decal's x. Decals of half-size 12 m: E on the cliff's top edge
/// (convex), F at its foot (concave), L on the low step's top edge (all
/// three centred on corner samples), G 4.5 m back from the top edge; in a
/// frame of its own, R like G but turned by 0.6 rad.
/// * Along each decal's x, unfolded over the edge (s: the length along the
///   ground from the centre), the stripes match the atlas at that s on both
///   faces of both corners: both are painted, the face continues the flat
///   ground's stripes in phase and unstretched (projections around the
///   centre put G's face out of phase; unfolding per axis bends R's).
/// * Ground past every decal's unfolded square is byte-identical to no
///   decals.
/// * A unit standing in F's footprint is not painted.
/// * Decals made but none placed draw exactly as no decals.
/// * L's ground at the foot of the 6 m step, past the unfolded footprint,
///   is not painted (the first version's three projections printed it
///   again there).
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn decals_wrap_over_cliffs() {
    use ae_render::decals::{DecalAtlas, colour_texel};
    use ae_render::terrain::camera::Camera;
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::{TerrainSource, lod_view};
    use ae_render::thread::{Headless, TargetInfo};
    use ae_render::units::{UnitClass, UnitsSetup};
    use glam::{Vec2, Vec3};

    let gpu = gpu();
    let (n, cell, scale) = (65usize, 2.0f32, 100.0f32);
    let column = |x: usize| {
        if x <= 12 {
            36.0
        } else if x <= 32 {
            30.0
        } else {
            10.0
        }
    };
    let heightmap = Heightmap {
        width: n,
        height: n,
        data: (0..n * n).map(|i| column(i % n) / scale).collect(),
    };
    // The surface at world x (linear across a step's cell).
    let height = |x: f32| {
        let c = (x / cell).clamp(0.0, (n - 1) as f32);
        let (i, f) = (c.floor() as usize, c.fract());
        column(i) + (column((i + 1).min(n - 1)) - column(i)) * f
    };
    let info = TerrainInfo::new(&heightmap, cell, scale, 0.0, None);
    let source = Arc::new(TerrainSource::corners(heightmap, info));
    let extent = vk::Extent2D {
        width: 480,
        height: 360,
    };
    let mut camera = App::new(source.clone()).view().lock().unwrap().camera;
    camera = Camera {
        target: Vec2::new(56.0, 64.0),
        ground: 30.0,
        distance: 95.0,
        yaw: std::f32::consts::FRAC_PI_2,
        pitch: 0.42,
        ..camera
    };
    let view_proj = lod_view(&source, &camera, extent.width, extent.height).view_proj;
    let pixel = |p: Vec3| -> Option<usize> {
        let clip = view_proj * p.extend(1.0);
        let (u, v) = (
            (clip.x / clip.w * 0.5 + 0.5) * extent.width as f32,
            (clip.y / clip.w * 0.5 + 0.5) * extent.height as f32,
        );
        (clip.w > 0.0 && u >= 2.0 && v >= 2.0 && u < extent.width as f32 - 2.0 && v < extent.height as f32 - 2.0)
            .then(|| (v as usize * extent.width as usize + u as usize) * 4)
    };

    // Eight stripes across the atlas's x, black and white, opaque.
    const STRIPES: f32 = 8.0;
    let size = 64u32;
    let stripes = (0..size * size)
        .map(|i| {
            colour_texel(if ((i % size) as f32 / size as f32 * STRIPES) as u32 % 2 == 1 {
                [0.9, 0.9, 0.9, 1.0]
            } else {
                [0.02, 0.02, 0.02, 1.0]
            })
        })
        .collect();
    let atlas = Arc::new(DecalAtlas {
        size,
        colour: vec![stripes],
        surface: Vec::new(),
        height_layers: Vec::new(),
        materials: Vec::new(),
    });
    let half = 12.0f32;
    let decal = |x: f32, z: f32| Decal::permanent([x, z], [half, half], 0.0, 0);
    // Centres on corner samples: E (32, 16), F (33, 48), L (12, 32); G
    // 4.5 m back from the cliff's top edge (a stripe and a half: projections
    // around the centre would put the face's stripes in opposite phase).
    let centres = [(64.0f32, 32.0f32), (66.0, 96.0), (24.0, 64.0), (59.5, 66.0)];
    let centre_y = [30.0f32, 10.0, 36.0, 30.0];
    let unit = (74.0f32, 104.0f32);
    const ROTATION: f32 = 0.6;
    let rotated = (59.5f32, 32.0f32);

    #[derive(Clone, Copy, PartialEq)]
    enum Decals {
        None,
        Empty,
        On,
        /// Placed at the first frame (time 0) to live 0.05 s: gone by the
        /// last (7 / 60 s).
        Expired,
        /// Halfway through a 1 s fade-out at the last frame.
        Fading,
        /// Only R: turned by 0.6 rad, 4.5 m back from the cliff's top edge.
        Rotated,
    }
    let render = |decals: Decals| -> Vec<u8> {
        let mut columns: [Vec<u32>; ATTRIBUTE_COUNT] = Default::default();
        for (k, word) in [unit.0, unit.1, unit.0, unit.1]
            .map(f32::to_bits)
            .into_iter()
            .chain([0.0, 0.0, 0.0, 1.0].map(f32::to_bits))
            .chain([0.0, 0.0, 0.0, 1.0].map(f32::to_bits))
            .chain([4.0f32.to_bits(), 0])
            .enumerate()
        {
            columns[k].push(word);
        }
        let feed = unit_world(1, at_rest(columns), 0);
        let classes = vec![UnitClass {
            gamut: ae_render::colorspace::Gamut::Bt709,
            color: [0.45, 0.45, 0.45],
            floats: false,
        }];
        let mut app = App::new(source.clone()).with_units(UnitsSetup {
            still: Vec::new(),
            world: feed,
            looks: 0,
            posed: Vec::new(),
            capacity: 16,
            tick_hz: 30,
            classes,
            min_pixels: 6.0,
            models: Vec::new(),
        });
        if decals != Decals::None {
            let feed = Arc::new(DecalFeed::default());
            let life = match decals {
                Decals::Expired => Some((0.05, 0.0)),
                Decals::Fading => Some((7.0 / 60.0 + 0.5, 1.0)),
                _ => None,
            };
            if decals == Decals::Rotated {
                feed.place_all(&[Decal::permanent([rotated.0, rotated.1], [half, half], ROTATION, 0)]);
            } else if decals != Decals::Empty {
                feed.place_all(&centres.map(|(x, z)| match life {
                    Some((life, fade_out)) => Decal {
                        life,
                        fade_out,
                        ..decal(x, z)
                    },
                    None => decal(x, z),
                }));
            }
            app = app.with_decals(DecalsSetup {
                atlas: Some(atlas.clone()),
                ..DecalsSetup::new(feed, 64)
            });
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
        let mut run = Headless::new(&gpu, &mut app, target, config).unwrap();
        run.frames(&mut app, 8).unwrap();
        run.wait().unwrap();
        run.finish().unwrap();
        let pixels = app.readback().unwrap();
        if let Ok(dir) = std::env::var("AE_TEST_CAPTURE_DIR") {
            let mut ppm = format!("P6\n{} {}\n255\n", extent.width, extent.height).into_bytes();
            ppm.extend(pixels.chunks(4).flat_map(|p| [p[0], p[1], p[2]]));
            std::fs::write(
                std::path::Path::new(&dir).join(format!("decals-{}.ppm", decals as u8)),
                ppm,
            )
            .unwrap();
        }
        ae_render::thread::RenderApp::destroy(&mut app, &gpu);
        pixels
    };
    let none = render(Decals::None);
    let empty = render(Decals::Empty);
    let on = render(Decals::On);
    let expired = render(Decals::Expired);
    let fading = render(Decals::Fading);
    let turned = render(Decals::Rotated);
    let rgb = |p: &[u8], i: usize| [p[i], p[i + 1], p[i + 2]];
    let luma = |p: &[u8], i: usize| p[i] as f32 * 0.3 + p[i + 1] as f32 * 0.59 + p[i + 2] as f32 * 0.11;
    assert_eq!(
        none.iter().zip(&empty).filter(|(a, b)| a != b).count(),
        0,
        "decals made but none placed draw as none"
    );
    assert_eq!(
        none.iter().zip(&expired).filter(|(a, b)| a != b).count(),
        0,
        "decals past their life draw as none"
    );

    // A point's distance from decal k's centre, as the shader fades it:
    // the square in unfolded metres (the length along the ground from the
    // centre line along x; the ground varies only along x), 1 at the edge.
    let extent3 = |p: Vec3, k: usize| {
        let (cx, cz) = centres[k];
        let steps = ((p.x - cx).abs() / 0.01).ceil().max(1.0) as usize;
        let dx = (p.x - cx) / steps as f32;
        let arc: f32 = (0..steps)
            .map(|i| dx.hypot(height(cx + dx * (i + 1) as f32) - height(cx + dx * i as f32)))
            .sum();
        arc.max((p.z - cz).abs()) / half
    };
    // The old extent (square in plan, rounded in the vertical), which let L
    // print again at the foot of its step.
    let rounded = |p: Vec3, k: usize| {
        let (cx, cz) = centres[k];
        let d = p - Vec3::new(cx, centre_y[k], cz);
        (d.x.abs().max(d.z.abs())).hypot(d.y) / half
    };
    // The stripe the atlas has at unfolded coordinate s (1 light).
    let expected = |s: f32| ((s / half * 0.5 + 0.5) * STRIPES).floor() as i32 % 2 == 1;
    let near_boundary = |s: f32| {
        let k = (s / half * 0.5 + 0.5) * STRIPES;
        (k - k.round()).abs() * 2.0 * half / STRIPES < 0.5
    };
    // Segments: name, points (world, s). Rows at three z across each decal.
    type Segment = (&'static str, Vec<(Vec3, f32)>);
    let mut segments: Vec<Segment> = Vec::new();
    for ((cx, cz), top) in [(centres[0], true), (centres[1], false)] {
        let (mut flat, mut face) = (Vec::new(), Vec::new());
        for dz in [-6.0f32, -2.0, 1.0] {
            let z = cz + dz;
            for k in 0..=100 {
                let t = k as f32 / 100.0;
                if top {
                    // The plateau before the edge (its last cell's normal
                    // already leans), then down the face 0.5..11 m.
                    let x = cx - half + t * (half - 2.5);
                    flat.push((Vec3::new(x, 30.0, z), x - cx));
                    let drop = 0.5 + t * 10.5;
                    face.push((Vec3::new(64.0 + 2.0 * drop / 20.0, 30.0 - drop, z), drop));
                } else {
                    let x = cx + 2.5 + t * (half - 2.5);
                    flat.push((Vec3::new(x, 10.0, z), x - cx));
                    let rise = 0.5 + t * 10.5;
                    face.push((Vec3::new(66.0 - 2.0 * rise / 20.0, 10.0 + rise, z), -rise));
                }
            }
        }
        segments.push((if top { "E top" } else { "F ground" }, flat));
        segments.push((if top { "E face" } else { "F face" }, face));
    }
    // G: the plateau up to the edge 4.5 m out, then 0.5..7 m down the
    // face, continuing from 4.5 m.
    let (mut flat, mut face) = (Vec::new(), Vec::new());
    let (gx, gz) = centres[3];
    for dz in [-6.0f32, -2.0, 1.0] {
        for k in 0..=100 {
            let t = k as f32 / 100.0;
            let x = gx - half + t * (half + 4.5 - 2.5);
            flat.push((Vec3::new(x, 30.0, gz + dz), x - gx));
            let drop = 0.5 + t * 6.5;
            let fx = 64.0 + 2.0 * drop / 20.0;
            face.push((Vec3::new(fx, 30.0 - drop, gz + dz), 4.5 + (fx - 64.0).hypot(drop)));
        }
    }
    segments.push(("G top", flat));
    segments.push(("G face", face));
    for (name, points) in &segments {
        let samples: Vec<(f32, bool)> = points
            .iter()
            .filter(|(p, s)| {
                !near_boundary(*s)
                    && (p.x - unit.0).hypot(p.z - unit.1) > 6.0
                    && (0..centres.len()).any(|k| extent3(*p, k) < 0.85)
            })
            .filter_map(|&(p, s)| pixel(p).map(|i| (luma(&on, i), expected(s))))
            .collect();
        let (lo, hi) = samples
            .iter()
            .fold((f32::MAX, f32::MIN), |(lo, hi), &(l, _)| (lo.min(l), hi.max(l)));
        let mid = (lo + hi) * 0.5;
        let matching = samples.iter().filter(|&&(l, e)| (l > mid) == e).count();
        // Both stripes show, far apart.
        let lights = samples.iter().filter(|&&(_, e)| e).count();
        println!(
            "{name}: {matching} of {} samples match the unfolded stripes (luma {lo:.0}..{hi:.0}, {lights} light)",
            samples.len()
        );
        assert!(
            samples.len() > 120 && lights > 30 && lights < samples.len() - 30,
            "{name}: {} samples, {lights} light",
            samples.len()
        );
        assert!(hi > 2.0 * lo.max(1.0), "{name}: no stripes (luma {lo:.0}..{hi:.0})");
        assert!(
            matching * 100 >= samples.len() * 95,
            "{name}: {matching} of {} match",
            samples.len()
        );
    }

    // R, turned across the cliff: the ground unfolded in world (x by its
    // length along the ground from R's centre, the cliff running along z),
    // then turned into R's frame; the stripes run across its u.
    {
        let (sn, cs) = ROTATION.sin_cos();
        let (rx, rz) = rotated;
        let arc = |x: f32| {
            let steps = ((x - rx).abs() / 0.01).ceil().max(1.0) as usize;
            let dx = (x - rx) / steps as f32;
            (0..steps)
                .map(|i| dx.hypot(height(rx + dx * (i + 1) as f32) - height(rx + dx * i as f32)))
                .sum::<f32>()
                .copysign(x - rx)
        };
        for (name, on_face) in [("R top", false), ("R face", true)] {
            let mut samples = Vec::new();
            for k in 0..=40 {
                for j in 0..=40 {
                    let dz = -half + j as f32 * half / 20.0;
                    let p = if on_face {
                        let drop = 0.5 + k as f32 * 9.0 / 40.0;
                        Vec3::new(64.0 + 2.0 * drop / 20.0, 30.0 - drop, rz + dz)
                    } else {
                        Vec3::new(rx - half + k as f32 * (half + 4.5 - 2.5) / 40.0, 30.0, rz + dz)
                    };
                    let w = arc(p.x);
                    let (u, v) = (cs * w + sn * dz, -sn * w + cs * dz);
                    if u.abs().max(v.abs()) > 0.85 * half || near_boundary(u) {
                        continue;
                    }
                    if let Some(i) = pixel(p) {
                        samples.push((luma(&turned, i), expected(u)));
                    }
                }
            }
            let (lo, hi) = samples
                .iter()
                .fold((f32::MAX, f32::MIN), |(lo, hi), &(l, _)| (lo.min(l), hi.max(l)));
            let mid = (lo + hi) * 0.5;
            let matching = samples.iter().filter(|&&(l, e)| (l > mid) == e).count();
            let lights = samples.iter().filter(|&&(_, e)| e).count();
            println!(
                "{name}: {matching} of {} samples match the unfolded stripes (luma {lo:.0}..{hi:.0}, {lights} light)",
                samples.len()
            );
            assert!(
                samples.len() > 120 && lights > 30 && lights < samples.len() - 30,
                "{name}: {} samples, {lights} light",
                samples.len()
            );
            assert!(
                matching * 100 >= samples.len() * 95,
                "{name}: {matching} of {} match",
                samples.len()
            );
        }
    }

    // Halfway through the fade-out: every painted sample of the segments
    // between none and full (the median at a quarter to three quarters of
    // the way, in sRGB bytes).
    let mut between: Vec<f32> = segments
        .iter()
        .flat_map(|(_, points)| points.iter())
        .filter_map(|&(p, _)| pixel(p))
        .filter(|&i| (luma(&on, i) - luma(&none, i)).abs() > 20.0)
        .map(|i| (luma(&fading, i) - luma(&none, i)) / (luma(&on, i) - luma(&none, i)))
        .collect();
    between.sort_by(f32::total_cmp);
    let median = between[between.len() / 2];
    println!(
        "fading: {} samples, {:.2}..{:.2} of the way, median {median:.2}",
        between.len(),
        between[0],
        between[between.len() - 1]
    );
    assert!(
        between.len() > 300 && (0.25..0.75).contains(&median),
        "{} samples, median {median}",
        between.len()
    );
    let inside = between.iter().filter(|&&f| f > 0.05 && f < 0.95).count();
    assert!(
        inside * 10 >= between.len() * 9,
        "{inside} of {} samples between none and full",
        between.len()
    );

    // The ground on a 0.5 m grid: outside every decal's 3D extent (with a
    // margin of a few pixels) it is unchanged.
    let near_unit = |p: Vec3| (p.x - unit.0).hypot(p.z - unit.1) < 6.0;
    let (mut outside, mut changed, mut copy, mut copy_changed) = (0, 0, 0, 0);
    for iz in 0..256 {
        for ix in 0..256 {
            let (x, z) = (ix as f32 * 0.5, iz as f32 * 0.5);
            let p = Vec3::new(x, height(x), z);
            if near_unit(p) {
                continue;
            }
            let Some(i) = pixel(p) else { continue };
            let r = (0..centres.len()).map(|k| extent3(p, k)).fold(f32::MAX, f32::min);
            if r > 1.06 {
                outside += 1;
                // More than one code: a decal's light, not float noise from
                // the decal path landing on a rounding step (one point, one
                // channel, 102 -> 101, measured with no tone curve).
                changed += (0..3).any(|c| none[i + c].abs_diff(on[i + c]) > 1) as usize;
            }
            // L's copy: the foot of the 6 m step (x past 28, its leaning
            // cell), within its 3D extent, past its unfolded footprint
            // (6 m down the face, then along the ground).
            let lz = centres[2].1;
            if x > 28.0
                && p.y == 30.0
                && rounded(p, 2) < 0.94
                && (x - 26.0) + 6.0 > half + 0.5
                && (z - lz).abs() < half - 1.0
            {
                copy += 1;
                copy_changed += (rgb(&none, i) != rgb(&on, i)) as usize;
            }
        }
    }
    println!(
        "{changed} of {outside} points outside the decals changed; L's copy past its unfolded footprint: {copy_changed} of {copy} points"
    );
    assert!(outside > 30_000, "{outside} points outside");
    assert_eq!(changed, 0, "ground outside the decals changes by more than a code");
    assert!(copy > 50, "{copy} points past L's unfolded footprint");
    assert_eq!(copy_changed, 0, "L prints again at the foot of its step");

    // The unit in F's footprint: its top unchanged, the ground beside it
    // painted.
    let top = pixel(Vec3::new(unit.0, 10.0 + 3.0, unit.1)).expect("unit in view");
    assert_eq!(rgb(&none, top), rgb(&on, top), "the unit is painted");
    let beside: Vec<usize> = (0..40)
        .filter_map(|k| pixel(Vec3::new(unit.0 - 6.0 + k as f32 * 0.1, 10.0, unit.1 - 6.0)))
        .collect();
    assert!(
        beside.iter().any(|&i| rgb(&none, i) != rgb(&on, i)),
        "the ground by the unit is not painted"
    );
    assert_clean(&gpu);
}

/// A decal over two folds that cross: flat ground that rises past x = 64 and,
/// by another slope, past z = 64, so four planar facets meet in a corner.
/// The decal's centre is on the flat one. Where each pixel lands in the decal
/// (the UV view) and the decal's normals (the normal view) are those of the
/// facets turned about their folds into the flat one's plane, in the order
/// the line from the centre crosses them: the far facet is right only if the
/// decal's frame is carried over both folds.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn decals_turn_over_folds_that_cross() {
    use ae_render::decals::{DecalAtlas, DecalDebug, DecalReliefMode, DecalReliefSettings, Image};
    use ae_render::terrain::camera::Camera;
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::{TerrainSource, lod_view};
    use ae_render::thread::{TargetInfo, run_headless};
    use glam::{Quat, Vec2, Vec3};

    const CORNER: f32 = 64.0;
    const SLOPE: Vec2 = Vec2::new(0.9, 0.7);
    const HALF: f32 = 16.0;
    const ANGLE: f32 = 0.6;
    let centre = Vec2::new(CORNER - 2.3, CORNER - 2.1);
    let rise = |x: f32, z: f32| SLOPE.x * (x - CORNER).max(0.0) + SLOPE.y * (z - CORNER).max(0.0);

    let gpu = gpu();
    let (n, cell, scale) = (65usize, 2.0f32, 250.0f32);
    let heightmap = Heightmap {
        width: n,
        height: n,
        data: (0..n * n)
            .map(|i| rise((i % n) as f32 * cell, (i / n) as f32 * cell) / scale)
            .collect(),
    };
    let info = TerrainInfo::new(&heightmap, cell, scale, 0.0, None);
    let source = Arc::new(TerrainSource::corners(heightmap, info));
    // Opaque, its height rising along the decal's x.
    let mut atlas = DecalAtlas {
        size: 16,
        colour: vec![],
        surface: vec![],
        height_layers: vec![],
        materials: vec![],
    };
    let image = |texels| Image {
        width: 16,
        height: 16,
        texels,
    };
    let ramp = (0..256).map(|i| [64 + 8 * (i % 16) as u8, 77, 153, 255]).collect();
    atlas
        .add_material_layer(&image(vec![[128, 128, 128, 255]; 256]), &image(ramp))
        .unwrap();
    let atlas = Arc::new(atlas);
    let extent = vk::Extent2D {
        width: 640,
        height: 480,
    };
    let camera = Camera {
        target: Vec2::splat(CORNER),
        ground: 0.0,
        distance: 55.0,
        yaw: 0.4,
        pitch: 1.5,
        fov_y: 1.0,
    };
    let view_proj = lod_view(&source, &camera, extent.width, extent.height).view_proj;
    let render = |relief, mode, debug| {
        let feed = Arc::new(DecalFeed::default());
        feed.place_all(&[Decal {
            relief: Relief::World(relief),
            ..Decal::permanent(centre.to_array(), [HALF, HALF], ANGLE, 0)
        }]);
        let mut app = App::new(source.clone()).with_decals(DecalsSetup {
            atlas: Some(atlas.clone()),
            debug,
            relief: DecalReliefSettings {
                mode,
                ..Default::default()
            },
            ..DecalsSetup::new(feed, 8)
        });
        app.view().lock().unwrap().camera = camera;
        let target = TargetInfo {
            extent,
            format: vk::Format::R8G8B8A8_SRGB,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        };
        run_headless(&gpu, &mut app, target, 4, ExecutorConfig::default()).unwrap();
        let pixels = app.readback().unwrap();
        ae_render::thread::RenderApp::destroy(&mut app, &gpu);
        pixels
    };
    let at = |pixels: &[u8], p: Vec3| {
        let clip = view_proj * p.extend(1.0);
        let u = ((clip.x / clip.w * 0.5 + 0.5) * extent.width as f32) as usize;
        let v = ((clip.y / clip.w * 0.5 + 0.5) * extent.height as f32) as usize;
        let px = (v * extent.width as usize + u) * 4;
        Vec3::from_array(std::array::from_fn(|k| {
            let s = f32::from(pixels[px + k]) / 255.0;
            if s <= 0.04045 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            }
        }))
    };
    let uvs = render(0.0, DecalReliefMode::RobustConeStepMapping, DecalDebug::DisplacedUv);
    // A slope of 0.4 along the decal's x: 8 of 255 a texel of 2 m.
    let normals = render(25.5, DecalReliefMode::NormalMapping, DecalDebug::Normal);

    let (sin, cos) = ANGLE.sin_cos();
    let axis = Vec3::new(cos, 0.0, sin);
    let corner = Vec3::new(CORNER, 0.0, CORNER);
    let to_corner = Vec2::splat(CORNER) - centre;
    let normal = |x: bool, z: bool| Vec3::new(-SLOPE.x * f32::from(x), 1.0, -SLOPE.y * f32::from(z)).normalize();
    // The facets: flat, up x, up z, and the far one past x's fold first and
    // past z's. Points checked, the worst UV error (metres) and normal error.
    let names = ["flat", "up x", "up z", "far, over x first", "far, over z first"];
    let mut found = [(0usize, 0.0f32, 0usize, 0.0f32); 5];
    for i in 0..=160 {
        for j in 0..=160 {
            let p = centre + Vec2::new(i as f32 - 80.0, j as f32 - 80.0) * 0.25;
            let (x, z) = (p.x > CORNER, p.y > CORNER);
            let side = to_corner.perp_dot(p - centre);
            let facet = match (x, z) {
                (false, false) => 0,
                (true, false) => 1,
                (false, true) => 2,
                (true, true) if side < 0.0 => 3,
                (true, true) => 4,
            };
            // The line behind the corner, where the image tears.
            if facet > 2 && side.abs() < 0.5 * to_corner.length() {
                continue;
            }
            // Both folds pass the corner, so about it the facets' turns are
            // all there is.
            let here = normal(x, z);
            let turn = match facet {
                3 => {
                    Quat::from_rotation_arc(normal(true, false), Vec3::Y)
                        * Quat::from_rotation_arc(here, normal(true, false))
                }
                4 => {
                    Quat::from_rotation_arc(normal(false, true), Vec3::Y)
                        * Quat::from_rotation_arc(here, normal(false, true))
                }
                _ => Quat::from_rotation_arc(here, Vec3::Y),
            };
            let world = Vec3::new(p.x, rise(p.x, p.y), p.y);
            let flat = corner + turn * (world - corner) - Vec3::new(centre.x, 0.0, centre.y);
            assert!(flat.y.abs() < 1e-3, "the facets unfold into the flat one's plane");
            let q = Vec2::new(flat.dot(axis), flat.dot(Vec3::new(-sin, 0.0, cos))) / HALF;
            if q.abs().max_element() > 0.8 || p.distance(centre) > HALF * 1.4 {
                continue;
            }
            let f = &mut found[facet];
            let uv = at(&uvs, world);
            f.0 += 1;
            f.1 = f.1.max((uv.truncate() * 2.0 - 1.0 - q).length() * HALF);
            // The ground's own normal leans within a cell of a fold.
            if (p.x - CORNER).abs().min((p.y - CORNER).abs()) > cell + 0.1 {
                let want = turn.inverse() * (Vec3::Y - 0.4 * axis).normalize();
                f.2 += 1;
                f.3 = f.3.max((at(&normals, world) * 2.0 - 1.0).distance(want));
            }
        }
    }
    for (name, (points, uv, leaning, normal)) in names.iter().zip(found) {
        println!("{name}: {points} points, {uv:.3} m off at worst; {leaning} normals, {normal:.3} off at worst");
    }
    for (name, (points, uv, leaning, normal)) in names.iter().zip(found) {
        assert!(
            points > 200 && leaning > 50,
            "{name}: {points} points, {leaning} normals"
        );
        assert!(uv < 0.35, "{name}: the decal is {uv} m off");
        assert!(normal < 0.03, "{name}: the decal's normal is {normal} off");
    }
    assert_clean(&gpu);
}

/// Decal shading (Recoil's scars) on a plateau 30 m high over ground at
/// 10 m (2 m cells): its west cliff faces -x, toward the sun
/// (-0.5, 0.55, 0.35), its east edge drops into the hill's shadow.
/// * Relit by its normal map: a decal whose normals all lean toward its +x
///   (u), centred on the west cliff's top edge, against the same decal with
///   flat normals. At angle 0 the plateau leans away from the sun (darker)
///   and the face, unfolded downward, leans up toward it (brighter);
///   turned by pi both reverse. A sign error in the tangent frame on
///   either fails one of the four. A decal leaning toward +v turned by
///   pi / 2 lights as the one leaning +x turned by pi (the green channel's
///   sign).
/// * Modulate: a mid-grey (sRGB 0.5) decal leaves the ground as it is; a
///   quarter grey (sRGB 0.25) halves it (in sRGB bytes), Recoil's
///   `2 * decal * ground`.
/// * Glow: a glowing decal in the hill's shadow brightens its centre and
///   reddens it, also while the decal fades in; once its glow life is
///   over the frame equals the same decal without glow.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn decals_relit_modulated_and_glowing() {
    use ae_render::decals::{Blend, DecalAtlas, colour_texel, surface_texel};
    use ae_render::terrain::camera::Camera;
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::{TerrainSource, lod_view};
    use ae_render::thread::{Headless, TargetInfo};
    use glam::{Vec2, Vec3};

    let gpu = gpu();
    let (n, scale) = (65usize, 100.0f32);
    let column = |x: usize| if (21..=40).contains(&x) { 30.0 } else { 10.0 };
    let heightmap = Heightmap {
        width: n,
        height: n,
        data: (0..n * n).map(|i| column(i % n) / scale).collect(),
    };
    let info = TerrainInfo::new(&heightmap, 2.0, scale, 0.0, None);
    let source = Arc::new(TerrainSource::corners(heightmap, info));
    let extent = vk::Extent2D {
        width: 480,
        height: 360,
    };
    let base = App::new(source.clone()).view().lock().unwrap().camera;
    // From the west for the cliff, from the east for the shadowed ground.
    let west = Camera {
        target: Vec2::new(44.0, 64.0),
        ground: 25.0,
        distance: 70.0,
        yaw: -std::f32::consts::FRAC_PI_2,
        pitch: 0.42,
        ..base
    };
    let east = Camera {
        target: Vec2::new(88.0, 64.0),
        ground: 10.0,
        distance: 60.0,
        yaw: std::f32::consts::FRAC_PI_2,
        pitch: 0.7,
        ..base
    };
    let pixel = |camera: &Camera, p: Vec3| -> Option<usize> {
        let view_proj = lod_view(&source, camera, extent.width, extent.height).view_proj;
        let clip = view_proj * p.extend(1.0);
        let (u, v) = (
            (clip.x / clip.w * 0.5 + 0.5) * extent.width as f32,
            (clip.y / clip.w * 0.5 + 0.5) * extent.height as f32,
        );
        (clip.w > 0.0 && u >= 2.0 && v >= 2.0 && u < extent.width as f32 - 2.0 && v < extent.height as f32 - 2.0)
            .then(|| (v as usize * extent.width as usize + u as usize) * 4)
    };

    // Layers: 0 grey leaning toward +u; 1 grey, flat, glow mask 0.6 (Recoil's
    // scars peak at 0.67 and 0.95); 2 sRGB
    // 0.5; 3 sRGB 0.25 (both flat); 4 grey leaning toward +v.
    let size = 32u32;
    let texels = (size * size) as usize;
    let linear = |s: f32| ((s + 0.055) / 1.055).powf(2.4);
    let grey = |c: f32| vec![colour_texel([c, c, c, 1.0]); texels];
    let lean = 0.5f32.atan();
    let colour = vec![grey(0.3), grey(0.3), grey(linear(0.5)), grey(linear(0.25)), grey(0.3)];
    let surface = |n: [f32; 3], glow: f32| vec![surface_texel(n, 1.0, glow); texels];
    let flat = surface([0.0, 0.0, 1.0], 0.0);
    let surface = vec![
        surface([lean.sin(), 0.0, lean.cos()], 0.0),
        surface([0.0, 0.0, 1.0], 0.6),
        flat.clone(),
        flat,
        surface([0.0, lean.sin(), lean.cos()], 0.0),
    ];
    let atlas = Arc::new(DecalAtlas {
        size,
        colour,
        surface,
        height_layers: Vec::new(),
        materials: Vec::new(),
    });
    let half = 12.0f32;
    let edge = (42.0f32, 64.0f32);
    let at_edge = |layer: u32, angle: f32| Decal::permanent([edge.0, edge.1], [half, half], angle, layer);
    let glow_at = (88.0f32, 64.0f32);
    let glowing = |glow: f32, glow_life: f32| Decal {
        glow,
        glow_life,
        ..Decal::permanent([glow_at.0, glow_at.1], [6.0, 6.0], 0.0, 1)
    };

    let render = |decals: &[Decal], camera: Camera| -> Vec<u8> {
        let mut app = App::new(source.clone()).with_shadows();
        let feed = Arc::new(DecalFeed::default());
        feed.place_all(decals);
        app = app.with_decals(DecalsSetup {
            atlas: Some(atlas.clone()),
            ..DecalsSetup::new(feed, 16)
        });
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
        let mut run = Headless::new(&gpu, &mut app, target, config).unwrap();
        run.frames(&mut app, 8).unwrap();
        run.wait().unwrap();
        run.finish().unwrap();
        let pixels = app.readback().unwrap();
        if let Ok(dir) = std::env::var("AE_TEST_CAPTURE_DIR") {
            let mut ppm = format!("P6\n{} {}\n255\n", extent.width, extent.height).into_bytes();
            ppm.extend(pixels.chunks(4).flat_map(|p| [p[0], p[1], p[2]]));
            let name = decals.first().map_or("none".to_string(), |d| {
                format!("{}-{}-{:.1}-{}", d.layer, d.angle, d.glow, d.glow_life)
            });
            std::fs::write(
                std::path::Path::new(&dir).join(format!("decal-shading-{name}.ppm")),
                ppm,
            )
            .unwrap();
        }
        ae_render::thread::RenderApp::destroy(&mut app, &gpu);
        pixels
    };
    let luma = |p: &[u8], i: usize| p[i] as f32 * 0.3 + p[i + 1] as f32 * 0.59 + p[i + 2] as f32 * 0.11;
    let median = |mut v: Vec<f32>| {
        v.sort_by(f32::total_cmp);
        v[v.len() / 2]
    };

    // The plateau 2.5..9 m in from the edge, and the face 1..10 m down.
    let (mut top, mut face) = (Vec::new(), Vec::new());
    for dz in [-6.0f32, -2.0, 3.0] {
        for k in 0..=40 {
            let t = k as f32 / 40.0;
            top.push(Vec3::new(edge.0 + 2.5 + t * 6.5, 30.0, edge.1 + dz));
            let drop = 1.0 + t * 9.0;
            face.push(Vec3::new(40.0 + 2.0 * (1.0 - drop / 20.0), 30.0 - drop, edge.1 + dz));
        }
    }
    let lumas = |frame: &[u8], points: &[Vec3]| -> Vec<f32> {
        points
            .iter()
            .filter_map(|&p| pixel(&west, p))
            .map(|i| luma(frame, i))
            .collect()
    };
    let flat = render(&[at_edge(1, 0.0)], west);
    let lean0 = render(&[at_edge(0, 0.0)], west);
    let lean_pi = render(&[at_edge(0, std::f32::consts::PI)], west);
    // Leaning toward +v, turned by pi / 2: its +v is the world's -x, as
    // the decal leaning +x turned by pi (the green channel's sign).
    let lean_v = render(&[at_edge(4, std::f32::consts::FRAC_PI_2)], west);
    let none = render(&[], west);
    for (name, points, sign) in [("plateau", &top, -1.0f32), ("face", &face, 1.0)] {
        let (f, a, b, v) = (
            median(lumas(&flat, points)),
            median(lumas(&lean0, points)),
            median(lumas(&lean_pi, points)),
            median(lumas(&lean_v, points)),
        );
        println!(
            "relit {name}: flat {f:.0}, leaning +x {a:.0}, turned by pi {b:.0}, leaning +v turned by pi/2 {v:.0} ({} samples)",
            lumas(&flat, points).len()
        );
        assert!(lumas(&flat, points).len() > 80, "{name} out of view");
        assert!(
            sign * (a - f) > 8.0 && sign * (f - b) > 8.0,
            "{name}: flat {f}, angle 0 {a}, angle pi {b}"
        );
        assert!(
            (v - b).abs() < 6.0,
            "{name}: leaning +v at pi / 2 {v}, leaning +x at pi {b}"
        );
    }

    // Modulate on the plateau and the face.
    let points: Vec<Vec3> = top.iter().chain(&face).copied().collect();
    let modulated = |layer| {
        render(
            &[Decal {
                blend: Blend::Modulate,
                ..at_edge(layer, 0.0)
            }],
            west,
        )
    };
    let (mid, quarter) = (modulated(2), modulated(3));
    let ground = lumas(&none, &points);
    let mid_ratio = median(lumas(&mid, &points).iter().zip(&ground).map(|(m, g)| m / g).collect());
    let quarter_ratio = median(
        lumas(&quarter, &points)
            .iter()
            .zip(&ground)
            .map(|(m, g)| m / g)
            .collect(),
    );
    println!("modulate: sRGB 0.5 leaves {mid_ratio:.3} of the ground, 0.25 leaves {quarter_ratio:.3}");
    assert!(
        (mid_ratio - 1.0).abs() < 0.04,
        "mid grey changes the ground: {mid_ratio}"
    );
    // The specular's ambient floor does not scale with the albedo (M12
    // step 3): the quarter grey ground lands higher than the diffuse-only
    // 0.51 the first version pinned.
    assert!((0.42..0.68).contains(&quarter_ratio), "quarter grey: {quarter_ratio}");

    // Glow in the hill's shadow.
    let dark = render(&[glowing(0.0, 0.0)], east);
    let lit = render(&[glowing(1.0, 100.0)], east);
    let ended = render(&[glowing(1.0, 0.05)], east);
    // Fading in over 0.4 s (as the client's scars), read at 0.12 s: the
    // glow is not dimmed by it.
    let fading_in = render(
        &[Decal {
            fade_in: 0.4,
            ..glowing(1.0, 100.0)
        }],
        east,
    );
    let centre = pixel(&east, Vec3::new(glow_at.0, 10.0, glow_at.1)).expect("glow in view");
    let sunny = pixel(&east, Vec3::new(112.0, 10.0, glow_at.1)).expect("sunlit ground in view");
    let (d, l) = (luma(&dark, centre), luma(&lit, centre));
    println!(
        "glow: centre {d:.0} without, {l:.0} with (rgb {:?}); sunlit ground {:.0}",
        &lit[centre..centre + 3],
        luma(&dark, sunny)
    );
    assert!(luma(&dark, sunny) > d + 20.0, "the glowing decal is not in shadow");
    // 25 codes, from 60: Lottes' curve compresses the glow's added light
    // (the test measured 60+ codes under Narkowicz's ACES fit at 0.596
    // ground; now 95 -> 129, a doubling in linear terms).
    assert!(
        l > d + 25.0 && lit[centre] > lit[centre + 2] + 30,
        "no glow: {d} -> {l}, {:?}",
        &lit[centre..centre + 3]
    );
    // Away from the centre the glow is held back.
    let rim = pixel(&east, Vec3::new(glow_at.0 + 5.0, 10.0, glow_at.1)).unwrap();
    assert!(
        luma(&lit, rim) - luma(&dark, rim) < (l - d) * 0.25,
        "glow not held to the centre"
    );
    assert_eq!(
        dark.iter().zip(&ended).filter(|(a, b)| a != b).count(),
        0,
        "a glow past its life still shows"
    );
    let f = luma(&fading_in, centre);
    println!("glow while fading in: centre {f:.0}");
    assert!(f > l - 12.0, "the fade-in dims the glow: {f} against {l}");
    assert_clean(&gpu);
}

/// A decal paints its layer's material, not just its colour (M12): a
/// clustered light at the view's mirror lights a smooth (roughness 0.15)
/// decal much more than a rough (0.95) one with the same albedo, and a
/// metallic decal's F0 (its colour) beats the dielectric's 0.04 at the
/// same roughness. The roughness is the product of a per-layer factor and
/// a per-texel texture (0.5 x 0.3, 1.0 x 0.95, 0.15 x 1.0), so the surface
/// channel and the factors are both exercised. Without the material
/// reaching the BRDF, the frames would be identical (the albedo and the
/// normals are).
#[test]
#[ignore = "needs a Vulkan GPU"]
fn decals_carry_their_roughness_and_metallic() {
    use Light;
    use ae_render::decals::{DecalAtlas, LayerMaterial, colour_texel, surface_texel};
    use ae_render::terrain::camera::Camera;
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::{TerrainSource, lod_view};
    use ae_render::thread::{TargetInfo, run_headless};
    use glam::{Vec2, Vec3, Vec4};

    let gpu = gpu();
    let n = 129;
    let heightmap = Heightmap {
        width: n,
        height: n,
        data: vec![0.5; n * n],
    };
    let info = TerrainInfo::new(&heightmap, 8.0, 100.0, 0.0, None);
    let source = Arc::new(TerrainSource::corners(heightmap, info));

    // Smooth and rough dielectrics, then matching metals authored through
    // the legacy factor and through the material texture.
    let size = 16u32;
    let texels = (size * size) as usize;
    let grey = |c: f32| vec![colour_texel([c, c, c, 1.0]); texels];
    let rough = |r: f32| vec![surface_texel([0.0, 0.0, 1.0], r, 0.0); texels];
    let atlas = Arc::new(DecalAtlas {
        size,
        colour: vec![grey(0.5), grey(0.5), grey(0.5), grey(0.5), grey(0.0), grey(0.0)],
        surface: vec![
            rough(0.15),
            rough(0.95),
            rough(0.15),
            vec![[128, 255, 38, 0]; texels],
            rough(0.15),
            rough(0.95),
        ],
        height_layers: vec![3],
        materials: vec![
            LayerMaterial { metallic: 0.0 },
            LayerMaterial { metallic: 0.0 },
            LayerMaterial { metallic: 1.0 },
            LayerMaterial::default(),
            LayerMaterial::default(),
            LayerMaterial::default(),
        ],
    });

    let extent = vk::Extent2D {
        width: 320,
        height: 240,
    };
    let camera = Camera {
        target: Vec2::new(512.0, 512.0),
        ground: 50.0,
        distance: 150.0,
        yaw: 0.0,
        pitch: 0.6,
        fov_y: 0.8,
    };
    let ground = Vec3::new(512.0, 50.0, 512.0);
    let eye = lod_view(&source, &camera, extent.width, extent.height).pos;
    let v = (eye - ground).normalize();
    let mirror = Vec3::new(-v.x, v.y, -v.z);
    let light = Light::point(ground + mirror * 60.0, Vec3::ONE, 1_500_000.0, 100.0, 3.0);

    let render = |layer: u32, camera: Camera, sky_only: bool| -> Vec<u8> {
        let feed = Arc::new(DecalFeed::default());
        feed.place_all(&[Decal::permanent([512.0, 512.0], [12.0, 12.0], 0.0, layer)]);
        // Turn off the sun to isolate the point light and sky.
        let mut app = App::new(source.clone())
            .with_decals(DecalsSetup {
                atlas: Some(atlas.clone()),
                ..DecalsSetup::new(feed, 8)
            })
            .with_tone(ae_render::scene::game::ToneParams {
                sun_illuminance: 0.0,
                ..Default::default()
            });
        if !sky_only {
            app = app.with_lights(vec![light]);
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
    let smooth = render(0, camera, false);
    let rough = render(1, camera, false);
    let metal = render(2, camera, false);
    assert!(
        metal == render(3, camera, false),
        "texture metalness should match the legacy metallic factor"
    );

    let clip = lod_view(&source, &camera, extent.width, extent.height).view_proj
        * Vec4::new(ground.x, ground.y, ground.z, 1.0);
    let (cu, cv) = (
        (clip.x / clip.w * 0.5 + 0.5) * extent.width as f32,
        (clip.y / clip.w * 0.5 + 0.5) * extent.height as f32,
    );
    assert!(
        cu > 10.0 && cv > 10.0 && cu < extent.width as f32 - 10.0 && cv < extent.height as f32 - 10.0,
        "the decal projects into the view at ({cu}, {cv})"
    );
    let (cu, cv) = (cu as i32, cv as i32);
    let peak = |p: &[u8]| -> f32 {
        let mut best = 0.0f32;
        for y in (cv - 4)..(cv + 4) {
            for x in (cu - 4)..(cu + 4) {
                let i = ((y * extent.width as i32 + x) * 4) as usize;
                best = best.max(0.3 * p[i] as f32 + 0.59 * p[i + 1] as f32 + 0.11 * p[i + 2] as f32);
            }
        }
        best
    };
    println!(
        "decal material peak: smooth dielectric {:.1}, rough dielectric {:.1}, smooth metal {:.1}",
        peak(&smooth),
        peak(&rough),
        peak(&metal)
    );
    assert!(
        peak(&smooth) > peak(&rough) + 20.0,
        "a rough decal keeps the ground glossy: {:.1} vs {:.1}",
        peak(&smooth),
        peak(&rough)
    );
    assert!(
        peak(&metal) > peak(&smooth) + 10.0,
        "the metallic decal's F0 does not reach the BRDF: {:.1} vs {:.1}",
        peak(&metal),
        peak(&smooth)
    );
    // Black dielectrics remove the diffuse term. Without the point light
    // the centre of the decal isolates sky specular at a grazing view.
    let grazing = Camera { pitch: 0.12, ..camera };
    let sample = ((extent.height / 2 * extent.width + extent.width / 2) * 4) as usize;
    let smooth_sky = render(4, grazing, true)[sample];
    let rough_sky = render(5, grazing, true)[sample];
    assert!(
        rough_sky > 0 && rough_sky + 24 < smooth_sky,
        "sky reflection: rough {rough_sky}, smooth {smooth_sky}"
    );
    println!("grazing sky reflection: smooth {smooth_sky}, rough {rough_sky}");
    assert_clean(&gpu);
}

/// The bloom (M12 step 4): a glowing decal's light spreads to the ground
/// around it when the bloom is on, while sunlit ground far from any light
/// source does not change (the glow holds only light sources, not lit
/// surfaces). The bloom is compared on and off with the same scene, and
/// the view's off switch (the `Z` hotkey) draws exactly the tone-mapped
/// zero. What glows of a thin line does not hang on where it falls among the
/// pixels.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn bloom_spreads_a_glow_but_not_lit_ground() {
    use ae_render::decals::{DecalAtlas, colour_texel, surface_texel};
    use ae_render::scene::game::ToneParams;
    use ae_render::terrain::camera::Camera;
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::{TerrainSource, lod_view};
    use ae_render::thread::{TargetInfo, run_headless};
    use glam::{Vec2, Vec4};

    let gpu = gpu();
    let n = 65;
    let heightmap = Heightmap {
        width: n,
        height: n,
        data: vec![0.1; n * n],
    };
    let info = TerrainInfo::new(&heightmap, 4.0, 100.0, 0.0, None);
    let source = Arc::new(TerrainSource::corners(heightmap, info));
    let extent = vk::Extent2D {
        width: 320,
        height: 240,
    };
    let camera = Camera {
        target: Vec2::new(128.0, 128.0),
        ground: 10.0,
        distance: 120.0,
        yaw: 0.0,
        pitch: 0.7,
        fov_y: 0.8,
    };

    // One grey layer whose normal's alpha is a full glow mask.
    let size = 16u32;
    let texels = (size * size) as usize;
    let atlas = Arc::new(DecalAtlas {
        size,
        colour: vec![vec![colour_texel([0.3, 0.3, 0.3, 1.0]); texels]],
        surface: vec![vec![surface_texel([0.0, 0.0, 1.0], 1.0, 0.9); texels]],
        height_layers: Vec::new(),
        materials: Vec::new(),
    });
    let decal = Decal {
        glow: 1.0,
        glow_life: 100.0,
        ..Decal::permanent([128.0, 128.0], [4.0, 4.0], 0.0, 0)
    };

    let shows = |decal: Decal, camera: Camera, bloom: f32, view_bloom: bool| -> Vec<u8> {
        let feed = Arc::new(DecalFeed::default());
        feed.place_all(&[decal]);
        let mut app = App::new(source.clone())
            .with_decals(DecalsSetup {
                atlas: Some(atlas.clone()),
                ..DecalsSetup::new(feed, 4)
            })
            .with_tone(ToneParams {
                bloom,
                ..Default::default()
            });
        {
            let view = app.view();
            let mut view = view.lock().unwrap();
            view.camera = camera;
            view.fog = false;
            view.bloom = view_bloom;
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
    let render = |bloom: f32, view_bloom: bool| shows(decal, camera, bloom, view_bloom);
    let off = render(0.0, true);
    let on = render(ae_render::scene::game::BLOOM_STRENGTH, true);
    let hotkey_off = render(ae_render::scene::game::BLOOM_STRENGTH, false);
    assert_eq!(hotkey_off, off, "the view's bloom switch does not match strength 0");

    let clip = lod_view(&source, &camera, extent.width, extent.height).view_proj * Vec4::new(128.0, 10.0, 128.0, 1.0);
    let (cu, cv) = (
        (clip.x / clip.w * 0.5 + 0.5) * extent.width as f32,
        (clip.y / clip.w * 0.5 + 0.5) * extent.height as f32,
    );
    let (cu, cv) = (cu as i32, cv as i32);
    let luma = |p: &[u8], x: i32, y: i32| -> f32 {
        let i = ((y * extent.width as i32 + x) * 4) as usize;
        0.3 * p[i] as f32 + 0.59 * p[i + 1] as f32 + 0.11 * p[i + 2] as f32
    };
    let mut spread = 0.0f32;
    for y in (cv - 28)..=(cv + 28) {
        for x in (cu - 28)..=(cu + 28) {
            let d = ((x - cu).pow(2) + (y - cv).pow(2)) as f32;
            if ((12.0 * 12.0)..=(28.0 * 28.0)).contains(&d) {
                spread = spread.max(luma(&on, x, y) - luma(&off, x, y));
            }
        }
    }
    let far = luma(&on, cu + 80, cv) - luma(&off, cu + 80, cv);
    println!("bloom: ring spread {spread:.1} luma; sunlit ground 80 px away changes {far:.1}");
    assert!(spread > 3.0, "the glow does not bloom: {spread:.1}");
    assert!(far.abs() < 1.01, "lit ground blooms: {far:.1}");

    // A light glows as much wherever on the bloom's grid of 4x4 pixels it falls: a
    // thin line that lies level, and a spot. They move by whole pixels, down and
    // across at once, so that they cover as many at each.
    let across = 2.0 * camera.distance * (0.5 * camera.fov_y).tan() / extent.height as f32;
    let down = across / camera.pitch.sin();
    for size in [[14.0, 1.6], [1.6, 1.6], [3.0, 3.0]] {
        let light = Decal {
            glow: 1.0,
            glow_life: 100.0,
            ..Decal::permanent([128.0, 128.0], size, 0.0, 0)
        };
        let glows: Vec<f32> = (0..4)
            .map(|k| {
                let target = Vec2::new(128.0 + across * k as f32, 128.0 + down * k as f32);
                let camera = Camera { target, ..camera };
                let [on, off] =
                    [ae_render::scene::game::BLOOM_STRENGTH, 0.0].map(|bloom| shows(light, camera, bloom, true));
                on.iter().zip(&off).map(|(a, b)| *a as f32 - *b as f32).sum()
            })
            .collect();
        let (least, most) = glows
            .iter()
            .fold((f32::MAX, 0.0f32), |(a, b), g| (a.min(*g), b.max(*g)));
        println!("the glow of a light of {size:?} m by where it falls: {glows:.0?}");
        assert!(least > 0.93 * most, "it blinks as it moves: {glows:.0?}");
    }
    assert_clean(&gpu);
}

/// Automatic exposure (M12): the metered, eased EV (a GPU histogram, a
/// 1x1 exposure image, no readback) holds the display's mean near the key
/// across a fourfold sun change, while the same change at a manual EV
/// brightens the capture. At the reference sun auto matches the manual
/// reference EV (the key is calibrated there). A frame that is all fog of
/// war meters as if it were in sight, so the fog darkens the auto capture
/// as much as the manual one instead of being exposed away. Starts at the
/// reference EV and eases exponentially (1.5/s toward a brighter scene,
/// 0.5/s toward a darker one), so the darker scene needs the longer run.
/// Automatic exposure meters what the player sees and where they look: a
/// fireball-sized cluster of glowing scars darkens the plain ground around it a little more
/// with the bloom on (the glow the bloom shows is metered) than with it off, and
/// more when it sits at the centre of the frame than at its edge (centre-
/// weighted metering).
#[test]
#[ignore = "needs a Vulkan GPU"]
fn auto_exposure_meters_the_glow_and_the_centre() {
    use ae_render::decals::{DecalAtlas, colour_texel, surface_texel};
    use ae_render::scene::game::ToneParams;
    use ae_render::terrain::camera::Camera;
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::{TerrainSource, lod_view};
    use ae_render::thread::{TargetInfo, run_headless};
    use glam::{Vec2, Vec4};

    let gpu = gpu();
    let n = 65;
    let heightmap = Heightmap {
        width: n,
        height: n,
        data: vec![0.1; n * n],
    };
    let info = TerrainInfo::new(&heightmap, 4.0, 100.0, 0.0, None);
    let source = Arc::new(TerrainSource::corners(heightmap, info));
    let extent = vk::Extent2D {
        width: 320,
        height: 240,
    };
    // Straight down, so the frame is ground only.
    let camera = Camera {
        target: Vec2::new(128.0, 128.0),
        ground: 10.0,
        distance: 160.0,
        yaw: 0.0,
        pitch: 1.55,
        fov_y: 0.8,
    };
    let size = 16u32;
    let texels = (size * size) as usize;
    let atlas = Arc::new(DecalAtlas {
        size,
        colour: vec![vec![colour_texel([0.3, 0.3, 0.3, 1.0]); texels]],
        surface: vec![vec![surface_texel([0.0, 0.0, 1.0], 1.0, 0.9); texels]],
        height_layers: Vec::new(),
        materials: Vec::new(),
    });
    let screen = |x: f32, z: f32| {
        let clip = lod_view(&source, &camera, extent.width, extent.height).view_proj * Vec4::new(x, 10.0, z, 1.0);
        (
            (clip.x / clip.w * 0.5 + 0.5) * extent.width as f32,
            (clip.y / clip.w * 0.5 + 0.5) * extent.height as f32,
        )
    };
    let render = |at: [f32; 2], bloom: f32| -> Vec<u8> {
        let feed = Arc::new(DecalFeed::default());
        // A 5x5 cluster of glowing scars, 12 m apart: a fireball-sized
        // patch of light (one scar glows only at its core).
        let scars: Vec<Decal> = (0..25)
            .map(|k| {
                let (i, j) = ((k % 5) as f32 - 2.0, (k / 5) as f32 - 2.0);
                Decal {
                    glow: 1.0,
                    glow_life: 1000.0,
                    ..Decal::permanent([at[0] + 12.0 * i, at[1] + 12.0 * j], [8.0, 8.0], 0.0, 0)
                }
            })
            .collect();
        feed.place_all(&scars);
        let mut app = App::new(source.clone())
            .with_decals(DecalsSetup {
                atlas: Some(atlas.clone()),
                ..DecalsSetup::new(feed, 32)
            })
            .with_tone(ToneParams {
                bloom,
                auto: true,
                ..Default::default()
            });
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
        // 10 s: the exposure settles.
        run_headless(&gpu, &mut app, target, 600, config).unwrap();
        let pixels = app.readback().unwrap();
        ae_render::thread::RenderApp::destroy(&mut app, &gpu);
        pixels
    };
    // The centre and a spot near the frame's left or right edge.
    let (centre, edge) = ([128.0, 128.0], [128.0 + 70.0, 128.0]);
    let (eu, _) = screen(edge[0], edge[1]);
    // Plain ground on the far side from the edge spot, clear of both
    // scars' glow and bloom.
    let (x0, x1) = if eu > extent.width as f32 / 2.0 {
        (8, 40)
    } else {
        (extent.width as usize - 40, extent.width as usize - 8)
    };
    let ground = |p: &[u8]| -> f32 {
        let mut sum = 0.0;
        let mut count = 0.0;
        for y in 8..extent.height as usize - 8 {
            for x in x0..x1 {
                let i = (y * extent.width as usize + x) * 4;
                sum += 0.3 * p[i] as f32 + 0.59 * p[i + 1] as f32 + 0.11 * p[i + 2] as f32;
                count += 1.0;
            }
        }
        sum / count
    };
    let strength = ae_render::scene::game::BLOOM_STRENGTH;
    let shot = render(centre, strength);
    if let Ok(dir) = std::env::var("AE_TEST_CAPTURE_DIR") {
        let mut ppm = format!("P6 {} {} 255\n", extent.width, extent.height).into_bytes();
        ppm.extend(shot.chunks(4).flat_map(|p| [p[0], p[1], p[2]]));
        std::fs::write(format!("{dir}/auto-exposure-scar.ppm"), ppm).unwrap();
    }
    let centre_bloom = ground(&shot);
    let centre_plain = ground(&render(centre, 0.0));
    let edge_plain = ground(&render(edge, 0.0));
    eprintln!(
        "edge scar at x {eu:.0}; ground luma: centre scar with bloom {centre_bloom:.1}, without {centre_plain:.1}; edge scar without bloom {edge_plain:.1}"
    );
    // The glow joins at the bloom's strength on top of the same light
    // in the scene, so it moves the exposure a little; readback is
    // deterministic, so a small margin is a real difference.
    assert!(
        centre_bloom < centre_plain - 0.15,
        "the bloom's glow is metered: {centre_bloom:.1} vs {centre_plain:.1}"
    );
    assert!(
        centre_plain < edge_plain - 1.0,
        "the centre weighs more: {centre_plain:.1} vs {edge_plain:.1}"
    );
    assert_clean(&gpu);
}

/// The bundled scars' normal maps relight the ground. One real scar
/// (Skirmish's `decals/scars/scar1`, loaded as the client loads it: `read_tga`,
/// `add_material_layer`, Recoil's modulate blend) on flat ground
/// in the sun, against the same atlas with that layer's height made constant
/// (roughness and glow kept), close up and at a gameplay distance. Inside
/// the scar's footprint the two frames must differ: a normal map lost on
/// the way (channels, mips, the tangent frame) leaves them equal.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn scar_height_relief_relights_the_ground() {
    use ae_render::decals::{Blend, DecalDebug, default_atlas, read_tga};
    use ae_render::terrain::camera::Camera;
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::view::{TerrainSource, lod_view};
    use ae_render::thread::{TargetInfo, run_headless};
    use glam::{Vec2, Vec3, Vec4};

    let gpu = gpu();
    let n = 129;
    let heightmap = Heightmap {
        width: n,
        height: n,
        data: vec![0.5; n * n],
    };
    let info = TerrainInfo::new(&heightmap, 8.0, 100.0, 0.0, None);
    let source = Arc::new(TerrainSource::corners(heightmap, info));

    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../games/skirmish/content/decals/scars");
    let read = |name: &str| read_tga(&std::fs::read(dir.join(name)).unwrap()).unwrap();
    let (colour, material) = (read("scar1.tga"), read("scar1_mat.tga"));
    let mut atlas = default_atlas(512);
    let layer = atlas.add_material_layer(&colour, &material).unwrap();
    let mut flat = atlas.clone();
    for t in &mut flat.surface[layer as usize] {
        t[0] = 128;
    }
    let (atlas, flat) = (Arc::new(atlas), Arc::new(flat));

    let extent = vk::Extent2D {
        width: 640,
        height: 480,
    };
    let centre = [512.0f32, 512.0];
    let render = |atlas: &Arc<ae_render::decals::DecalAtlas>, camera: Camera, decal: bool, debug| -> Vec<u8> {
        let feed = Arc::new(DecalFeed::default());
        if decal {
            feed.place_all(&[Decal {
                blend: Blend::Modulate,
                relief: Relief::Proportional(SCAR_HEIGHT_RATIO),
                ..Decal::permanent(centre, [16.0, 16.0], 0.6, layer)
            }]);
        }
        let mut app = App::new(source.clone()).with_decals(DecalsSetup {
            atlas: Some(atlas.clone()),
            debug,
            ..DecalsSetup::new(feed, 8)
        });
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
    let luma = |p: &[u8], i: usize| p[i] as f32 * 0.3 + p[i + 1] as f32 * 0.59 + p[i + 2] as f32 * 0.11;
    // The normals' relight is measured in 8-bit luma: the tone curve's
    // compressed midtones shrink it (3.0 was under ACES at 0.596 ground,
    // 2.93 now), so "close" asks for 2.5.
    for (name, distance, min_mean) in [("close", 50.0f32, 2.5f32), ("gameplay", 250.0, 1.0)] {
        let camera = Camera {
            target: Vec2::from(centre),
            ground: 50.0,
            distance,
            yaw: 0.4,
            pitch: 0.9,
            fov_y: 0.8,
        };
        let none = render(&atlas, camera, false, DecalDebug::Off);
        let mapped = render(&atlas, camera, true, DecalDebug::Off);
        let flattened = render(&flat, camera, true, DecalDebug::Off);
        if let Ok(dir) = std::env::var("AE_TEST_CAPTURE_DIR") {
            for (tag, pixels) in [("mapped", &mapped), ("flat", &flattened)] {
                let mut ppm = format!("P6\n{} {}\n255\n", extent.width, extent.height).into_bytes();
                ppm.extend(pixels.chunks(4).flat_map(|p| [p[0], p[1], p[2]]));
                std::fs::write(
                    std::path::Path::new(&dir).join(format!("scar-relief-{name}-{tag}.ppm")),
                    ppm,
                )
                .unwrap();
            }
        }
        // The footprint: where the scar (either version) changed the ground.
        let footprint: Vec<usize> = (0..none.len() / 4)
            .map(|i| i * 4)
            .filter(|&i| {
                (luma(&none, i) - luma(&mapped, i)).abs() > 1.0 || (luma(&none, i) - luma(&flattened, i)).abs() > 1.0
            })
            .collect();
        let deltas: Vec<f32> = footprint
            .iter()
            .map(|&i| (luma(&mapped, i) - luma(&flattened, i)).abs())
            .collect();
        let mean = deltas.iter().sum::<f32>() / deltas.len().max(1) as f32;
        let over2 = deltas.iter().filter(|&&d| d > 2.0).count() as f32 / deltas.len().max(1) as f32;
        let scar = footprint.iter().map(|&i| luma(&flattened, i)).sum::<f32>() / footprint.len().max(1) as f32;
        println!(
            "scar relief {name}: footprint {} px, mean |dluma| {mean:.2}, {:.0} % over 2, scar luma {scar:.0}",
            footprint.len(),
            over2 * 100.0
        );
        assert!(footprint.len() > 200, "{name}: scar out of view");
        assert!(
            mean > min_mean,
            "{name}: the normal map barely changes the frame (mean |dluma| {mean})"
        );
    }
    // Compare matched world positions on the real, asymmetric heightmap.
    // Read back the normal to isolate the decal basis from view-dependent lighting.
    let camera = Camera {
        target: Vec2::from(centre),
        ground: 50.0,
        distance: 25.0,
        yaw: 0.4,
        pitch: 0.9,
        fov_y: 0.8,
    };
    let normals = |camera| {
        let pixels = render(&atlas, camera, true, DecalDebug::Normal);
        let vp = lod_view(&source, &camera, extent.width, extent.height).view_proj;
        (0..81).map(move |i| {
            let x = centre[0] + (i % 9) as f32 - 4.0;
            let z = centre[1] + (i / 9) as f32 - 4.0;
            let clip = vp * Vec4::new(x, 50.0, z, 1.0);
            let u = (clip.x / clip.w * 0.5 + 0.5) * extent.width as f32 - 0.5;
            let v = (clip.y / clip.w * 0.5 + 0.5) * extent.height as f32 - 0.5;
            let (x, y) = (u.floor() as usize, v.floor() as usize);
            let at = |x, y| {
                let px = (y * extent.width as usize + x) * 4;
                Vec3::from_array(std::array::from_fn(|k| {
                    let s = f32::from(pixels[px + k]) / 255.0;
                    let linear = if s <= 0.04045 {
                        s / 12.92
                    } else {
                        ((s + 0.055) / 1.055).powf(2.4)
                    };
                    linear * 2.0 - 1.0
                }))
            };
            let row = |y| at(x, y).lerp(at(x + 1, y), u.fract());
            row(y).lerp(row(y + 1), v.fract()).normalize()
        })
    };
    let original: Vec<_> = normals(camera).collect();
    let opposite = Camera {
        yaw: camera.yaw + std::f32::consts::PI,
        ..camera
    };
    let mean_difference = original
        .iter()
        .zip(normals(opposite))
        .map(|(a, b)| a.angle_between(b))
        .sum::<f32>()
        / original.len() as f32;
    println!(
        "opposite views: mean normal angle {:.2} degrees",
        mean_difference.to_degrees()
    );
    // The projected pixels can land on different parts of a texel.
    assert!(mean_difference.to_degrees() < 6.0);

    // A real crater in the terrain mesh receives a decal while the same
    // renderer and instance switch from normal mapping to cone tracing.
    use ae_render::decals::DecalReliefMode;
    use ae_render::thread::Headless;
    let side = 65;
    let crater = Heightmap {
        width: side,
        height: side,
        data: (0..side * side)
            .map(|i| {
                let x = ((i % side) as f32 - 32.0) * 2.0;
                let z = ((i / side) as f32 - 32.0) * 2.0;
                let radius = x.hypot(z);
                0.5 - 0.075 * (-(radius / 7.0).powi(2)).exp() + 0.015 * (-((radius - 10.0) / 2.0).powi(2)).exp()
            })
            .collect(),
    };
    let info = TerrainInfo::new(&crater, 2.0, 100.0, 0.0, None);
    let source = Arc::new(TerrainSource::corners(crater, info));
    let feed = Arc::new(DecalFeed::default());
    feed.place(Decal::permanent([64.0, 64.0], [10.0, 8.0], 0.6, layer));
    let mut app = App::new(source).with_decals(DecalsSetup {
        atlas: Some(atlas),
        debug: DecalDebug::DisplacedUv,
        ..DecalsSetup::new(feed, 8)
    });
    let view = app.view();
    view.lock().unwrap().camera = Camera {
        target: Vec2::splat(64.0),
        ..camera
    };
    let target = TargetInfo {
        extent,
        format: vk::Format::R8G8B8A8_SRGB,
        color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
    };
    let mut headless = Headless::new(&gpu, &mut app, target, ExecutorConfig::default()).unwrap();
    let capture = |headless: &mut Headless<_>, app: &mut App| {
        headless.frames(app, 5).unwrap();
        headless.wait().unwrap();
        app.readback().unwrap()
    };
    let centre_hits = |pixels: &[u8]| {
        let centre = (extent.width * (extent.height / 2) + extent.width / 2) as usize;
        pixels.as_chunks::<4>().0[centre - 12..=centre + 12]
            .iter()
            .filter(|px| px[2] >= 245)
            .count()
    };
    assert_eq!(centre_hits(&capture(&mut headless, &mut app)), 0);
    {
        let mut view = view.lock().unwrap();
        view.camera.yaw += std::f32::consts::PI;
        view.decal_relief.mode = DecalReliefMode::RobustConeStepMapping;
        view.decal_relief.adaptive_quality = false;
    }
    assert!(centre_hits(&capture(&mut headless, &mut app)) > 15);
    drop(headless);
    ae_render::thread::RenderApp::destroy(&mut app, &gpu);
    assert_clean(&gpu);
}

#[test]
#[ignore = "needs a Vulkan GPU"]
fn decal_normals_follow_the_footprint_and_compose() {
    use ae_render::decals::{DecalAtlas, DecalDebug, DecalReliefMode, DecalReliefSettings, Image};
    use ae_render::terrain::camera::Camera;
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::terrain::info::TerrainInfo;
    use ae_render::terrain::tileset::Tileset;
    use ae_render::terrain::view::{TerrainSource, lod_view};
    use ae_render::thread::{TargetInfo, run_headless};
    use glam::{Vec2, Vec3, Vec4};

    let gpu = gpu();
    let heightmap = Heightmap {
        width: 65,
        height: 65,
        data: vec![0.5; 65 * 65],
    };
    let info = TerrainInfo::new(&heightmap, 4.0, 100.0, 0.0, None);
    let source = Arc::new(TerrainSource::corners(heightmap, info));
    let mut atlas = DecalAtlas {
        size: 16,
        colour: vec![],
        surface: vec![],
        height_layers: vec![],
        materials: vec![],
    };
    for (alpha, axis) in [(255, 0), (255, 1), (0, 0), (255, 2)] {
        let colour = Image {
            width: 16,
            height: 16,
            texels: vec![[128, 128, 128, alpha]; 256],
        };
        let material = Image {
            width: 16,
            height: 16,
            texels: (0..256)
                .map(|i| {
                    let step = [i % 16, i / 16, 0][axis];
                    [64 + 8 * step as u8, 77, 153, 255]
                })
                .collect(),
        };
        atlas.add_material_layer(&colour, &material).unwrap();
    }
    let atlas = Arc::new(atlas);
    let extent = vk::Extent2D {
        width: 384,
        height: 288,
    };
    let camera = Camera {
        target: Vec2::splat(128.0),
        ground: 50.0,
        distance: 128.0,
        yaw: 0.4,
        pitch: 1.5,
        fov_y: 1.0,
    };
    let pos = [
        [100.0, 114.0],
        [128.0, 114.0],
        [156.0, 114.0],
        [100.0, 140.0],
        [128.0, 140.0],
        [156.0, 140.0],
        [86.0, 128.0],
        [170.0, 128.0],
    ];
    let decal = |i, layer, angle| Decal {
        relief: Relief::World(12.75),
        ..Decal::permanent(pos[i], [8.0, 4.0], angle, layer)
    };
    let decals = [
        decal(0, 0, 0.0),
        decal(1, 1, 0.0),
        decal(2, 0, std::f32::consts::FRAC_PI_2),
        decal(3, 0, 0.0),
        decal(3, 1, 0.0),
        decal(4, 1, 0.0),
        decal(4, 0, 0.0),
        decal(5, 2, 0.0),
        Decal {
            relief: Relief::World(0.0),
            ..decal(6, 0, 0.0)
        },
        decal(7, 3, 0.0),
    ];
    let render_decals = |decals: &[Decal], camera: Camera, tileset: Option<Arc<Tileset>>, relief, debug| {
        let feed = Arc::new(DecalFeed::default());
        feed.place_all(decals);
        let mut app = App::new(source.clone()).with_decals(DecalsSetup {
            atlas: Some(atlas.clone()),
            debug,
            relief,
            ..DecalsSetup::new(feed, 16)
        });
        if let Some(tileset) = tileset {
            app = app.with_tileset(tileset);
        }
        app.view().lock().unwrap().camera = camera;
        let target = TargetInfo {
            extent,
            format: vk::Format::R8G8B8A8_SRGB,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        };
        run_headless(&gpu, &mut app, target, 4, ExecutorConfig::default()).unwrap();
        let pixels = app.readback().unwrap();
        ae_render::thread::RenderApp::destroy(&mut app, &gpu);
        let view_proj = lod_view(&source, &camera, extent.width, extent.height).view_proj;
        pos.map(|[x, z]| {
            let clip = view_proj * Vec4::new(x, 50.0, z, 1.0);
            let u = ((clip.x / clip.w * 0.5 + 0.5) * extent.width as f32) as usize;
            let v = ((clip.y / clip.w * 0.5 + 0.5) * extent.height as f32) as usize;
            let px = (v * extent.width as usize + u) * 4;
            Vec3::from_array(std::array::from_fn(|k| {
                let s = f32::from(pixels[px + k]) / 255.0;
                let linear = if s <= 0.04045 {
                    s / 12.92
                } else {
                    ((s + 0.055) / 1.055).powf(2.4)
                };
                linear * 2.0 - 1.0
            }))
        })
    };
    let render = |camera, tileset, relief, debug| render_decals(&decals, camera, tileset, relief, debug);
    let u = Vec3::new(-0.4, 1.0, 0.0);
    let v = Vec3::new(0.0, 1.0, -0.8);
    let rotated_u = Vec3::new(0.0, 1.0, -0.4);
    let opposite = Camera {
        yaw: camera.yaw + std::f32::consts::PI,
        ..camera
    };
    let oblique = Camera {
        yaw: camera.yaw + std::f32::consts::FRAC_PI_2,
        pitch: 0.65,
        ..camera
    };
    let farther = Camera {
        distance: 220.0,
        yaw: 1.6,
        ..camera
    };
    let normal = DecalReliefSettings::default();
    assert_eq!(normal.mode, DecalReliefMode::NormalMapping);
    let want = [u, v, rotated_u, v, u, Vec3::Y, Vec3::Y, Vec3::Y];
    for camera in [camera, opposite, oblique, farther] {
        for (i, (got, expected)) in render(camera, None, normal, DecalDebug::Normal)
            .into_iter()
            .zip(want)
            .enumerate()
        {
            assert!(
                got.distance(expected.normalize()) < 0.018,
                "normal at yaw {}, pitch {}, case {i}: {got} vs {expected}",
                camera.yaw,
                camera.pitch
            );
        }
    }
    let disabled = DecalReliefSettings {
        mode: DecalReliefMode::Disabled,
        ..normal
    };
    for actual in render(camera, None, disabled, DecalDebug::Normal) {
        assert!(actual.distance(Vec3::Y) < 0.018, "disabled normal {actual}");
    }
    let cone = DecalReliefSettings {
        mode: DecalReliefMode::RobustConeStepMapping,
        adaptive_quality: false,
        ..normal
    };
    let markers = render(camera, None, cone, DecalDebug::OverlapFallback);
    assert!(
        markers[3].y > 0.9 && markers[4].y > 0.9,
        "overlapped instances fall back"
    );
    assert!(markers[0].y < -0.9, "the isolated decal can trace");
    let cone_normals = render(camera, None, cone, DecalDebug::Normal);
    let scaled = |n: Vec3| Vec3::new(n.x * RCSM_HEIGHT_SCALE, n.y, n.z * RCSM_HEIGHT_SCALE).normalize();
    assert!(
        cone_normals[3].distance(scaled(v)) < 0.018,
        "RCSM overlap, V ramp newest: {}",
        cone_normals[3]
    );
    assert!(
        cone_normals[4].distance(scaled(u)) < 0.018,
        "RCSM overlap, U ramp newest: {}",
        cone_normals[4]
    );
    // A terrain detail tilted along Z remains under a full-coverage U ramp.
    let mut tileset = tilesets::plain();
    for layer in &mut tileset.layers {
        for normal in layer.normal.as_chunks_mut::<2>().0 {
            *normal = [128, 179];
        }
    }
    let tileset = Some(Arc::new(tileset));
    let normals = render(camera, tileset.clone(), normal, DecalDebug::Normal);
    let terrain = normals[7].normalize();
    assert!(
        terrain.z > 0.25,
        "the tileset's detail normal should tilt along Z: {terrain}"
    );
    // The ground under the ramp, measured in its own place through the flat
    // decal.
    let under = render_decals(&[decal(0, 3, 0.0)], camera, tileset, normal, DecalDebug::Normal)[0].normalize();
    let expected = glam::Quat::from_rotation_arc(Vec3::Y, under) * u.normalize();
    assert!(normals[0].distance(expected) < 0.02, "{} vs {expected}", normals[0]);
    assert_clean(&gpu);
}

#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn water_volume_shows_snells_window_and_crosses_the_near_plane_smoothly() {
    use ae_render::scene::game::WaterTiers;

    use ae_render::thread::{Headless, RenderApp, TargetInfo};
    use glam::Vec2;

    let gpu = gpu();
    let source = volume_test_source();
    let extent = vk::Extent2D {
        width: 161,
        height: 161,
    };
    let target = TargetInfo {
        extent,
        format: vk::Format::R8G8B8A8_SRGB,
        color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
    };
    let config = ExecutorConfig {
        profile: false,
        record_threads: 2,
        ..Default::default()
    };
    let full = WaterTiers {
        reflect: true,
        refract: true,
        waves: true,
        volume: true,
    };
    let init = |tiers| {
        let mut app = App::new(source.clone()).with_water().with_water_tiers(tiers);
        let view = app.view();
        {
            let mut v = view.lock().unwrap();
            v.time = Some(0.0);
            v.fog = false;
            v.camera.target = Vec2::splat(256.0);
            v.camera.yaw = 0.0;
            v.camera.distance = 28.0;
        }
        let headless = Headless::new(&gpu, &mut app, target, config).unwrap();
        (app, headless)
    };
    let (mut app, mut headless) = init(full);
    let (mut surface_only, mut reference) = init(WaterTiers { volume: false, ..full });
    let place = |app: &App, eye_height, pitch, fov_y| {
        let view = app.view();
        let mut view = view.lock().unwrap();
        view.camera.pitch = pitch;
        view.camera.fov_y = fov_y;
        view.camera_focus = Some(eye_height - view.camera.offset_dir().y * view.camera.distance);
    };

    place(&app, 4.0, 0.6, 0.8);
    place(&surface_only, 4.0, 0.6, 0.8);
    headless.frames(&mut app, 8).unwrap();
    reference.frames(&mut surface_only, 8).unwrap();
    headless.wait().unwrap();
    reference.wait().unwrap();
    assert!(
        app.readback() == surface_only.readback(),
        "above-water output must be byte-identical"
    );

    place(&app, -3.0, -1.5, 2.16);
    place(&surface_only, -3.0, -1.5, 2.16);
    headless.frames(&mut app, 6).unwrap();
    reference.frames(&mut surface_only, 6).unwrap();
    headless.wait().unwrap();
    reference.wait().unwrap();
    let below = app.readback().unwrap();
    let sky = surface_only.readback().unwrap();
    let pixel = |x, y| ((y * extent.width + x) * 4) as usize;
    let center = pixel(extent.width / 2, extent.height / 2);
    // The dome varies by direction. Compare against the unoccluded sky
    // along each ray so a leak anywhere in the frame fails the test.
    let rays = sky.as_chunks::<4>().0;
    assert!(rays.iter().filter(|p| p[2] > p[1] && p[1] > p[0]).count() > rays.len() / 2);
    assert!(
        below
            .as_chunks::<4>()
            .0
            .iter()
            .zip(rays)
            .all(|(p, sky)| p[..3] != sky[..3]),
        "no clear sky below the water"
    );
    let center_color = &below[center..center + 3];
    let outside = &below[0..3];
    assert!(
        center_color[1] >= outside[1] + 20,
        "Snell's window {center_color:?}, internal reflection {outside:?}"
    );
    assert!(
        outside[2] > outside[0],
        "water in-scatter outside the window {outside:?}"
    );

    let mut previous: Option<Vec<u8>> = None;
    // Per step: the channels that changed by more than 48/255, and where.
    let mut max_step = (0, 0, 0, 0);
    for step in 0..=16 {
        place(&app, 2.0 - step as f32 * 0.25, -0.37, 0.8);
        headless.frames(&mut app, 2).unwrap();
        headless.wait().unwrap();
        let frame = app.readback().unwrap();
        if let Some(previous) = previous {
            let jumps: Vec<usize> = frame
                .iter()
                .zip(previous)
                .enumerate()
                .filter(|(_, (a, b))| a.abs_diff(*b) > 48)
                .map(|(i, _)| i / 4 / extent.width as usize)
                .collect();
            if jumps.len() > max_step.0 {
                let rows = (jumps.iter().min().copied(), jumps.iter().max().copied());
                max_step = (jumps.len(), step, rows.0.unwrap_or(0), rows.1.unwrap_or(0));
            }
        }
        previous = Some(frame);
    }
    RenderApp::destroy(&mut app, &gpu);
    RenderApp::destroy(&mut surface_only, &gpu);
    drop((headless, reference));
    assert_clean(&gpu);
    // A 25 cm step moves the waterline's band across the near plane (the
    // full tier's swell and static octaves make the surface at the eye
    // wavy, so the band is a few rows deep), but never pops the frame: at
    // most 2% of the channels change by more than 48/255.
    let budget = (extent.width * extent.height * 4) as usize / 50;
    assert!(
        max_step.0 <= budget,
        "largest 25 cm step changed {} channels by more than 48 (step, rows): {max_step:?}",
        max_step.0
    );
}

/// From outside the map the water's side hides the bare bed: every pixel of
/// a sandy bed under the surface's edge shows the water's colour, in the
/// tiers with and without waves, and the same camera over a dry map shows
/// the bed there.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn water_wall_closes_the_maps_edge() {
    use ae_render::terrain::camera::Camera;
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::thread::Headless;
    let gpu = gpu();
    let (w, h) = (320, 240);
    // The dry map has no water level: its terrain would tint the bed itself.
    let map = |level: Option<f32>| {
        let (heightmap, scale, offset) = Heightmap::from_cells((64, 64), |_, _| -20.0, None);
        let info = TerrainInfo::new(&heightmap, 8.0, scale, offset, level);
        Arc::new(TerrainSource::corners(heightmap, info))
    };
    let (dry_map, wet_map) = (map(None), map(Some(0.0)));
    // Looking at the middle of the side at z = `edge`.
    let render = |name: &str, tiers: Option<WaterTiers>, yaw: f32, edge: f32| {
        let mut app = match tiers {
            Some(tiers) => App::new(wet_map.clone()).with_water().with_water_tiers(tiers),
            None => App::new(dry_map.clone()),
        };
        let camera = {
            let view = app.view();
            let mut v = view.lock().unwrap();
            v.time = Some(0.0);
            v.fog = false;
            v.camera.target = glam::Vec2::new(256.0, edge);
            v.camera.yaw = yaw;
            v.camera.pitch = 0.6;
            v.camera.distance = 150.0;
            v.camera_focus = Some(0.0);
            v.camera.ground = 0.0;
            v.camera
        };
        let mut run = Headless::new(&gpu, &mut app, target(w, h), config()).unwrap();
        run.frames(&mut app, 8).unwrap();
        run.wait().unwrap();
        let pixels = app.readback().unwrap();
        RenderApp::destroy(&mut app, &gpu);
        capture(&format!("water_wall_{name}"), &pixels, w, h);
        (pixels, camera)
    };
    // The pixel a world point lands on.
    let pixel = |pixels: &[u8], camera: &Camera, at: glam::Vec3| -> [i32; 3] {
        let eye = camera.target3() + camera.offset_dir() * camera.distance;
        let clip = camera.proj(w as f32 / h as f32) * camera.view(eye) * at.extend(1.0);
        let x = ((clip.x / clip.w * 0.5 + 0.5) * w as f32) as usize;
        let y = ((clip.y / clip.w * 0.5 + 0.5) * h as f32) as usize;
        let i = (y * w as usize + x) * 4;
        [0, 1, 2].map(|c| i32::from(pixels[i + c]))
    };
    let refract = WaterTiers {
        refract: true,
        ..Default::default()
    };
    let full = WaterTiers {
        reflect: true,
        refract: true,
        waves: true,
        volume: true,
    };
    // Two opposite sides, each with the eye outside the map.
    for (side, yaw, edge) in [("south", 0.0, 512.0), ("north", std::f32::consts::PI, 0.0)] {
        let (dry, camera) = render(&format!("{side}_dry"), None, yaw, edge);
        for (tier, tiers) in [("refract", refract), ("full", full)] {
            let (wet, _) = render(&format!("{side}_{tier}"), Some(tiers), yaw, edge);
            for x in [200.0, 256.0, 312.0] {
                for y in [-3.0, -8.0, -13.0, -18.0] {
                    let at = glam::Vec3::new(x, y, edge);
                    let (bed, water) = (pixel(&dry, &camera, at), pixel(&wet, &camera, at));
                    // The water absorbs red first.
                    assert!(
                        water[0] + 25 < bed[0] && water[0] < water[2],
                        "{side} {tier} {at}: {water:?} over the bed's {bed:?}"
                    );
                }
            }
        }
    }
    assert_clean(&gpu);
}

/// The water's side leaves no bare bed along its edges: from outside the
/// map, close to the waves and steeply down as well as low, no pixel of the
/// frame shows the bed's sand or grass (well less blue than green or red),
/// with and without MSAA, whose resolved edge pixels hold bare bed averaged
/// with the sky.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn water_wall_is_watertight() {
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::thread::Headless;
    let gpu = gpu();
    let (w, h) = (640, 400);
    let (heightmap, scale, offset) = Heightmap::from_cells((64, 64), |_, _| -20.0, None);
    let info = TerrainInfo::new(&heightmap, 8.0, scale, offset, Some(0.0));
    let source = Arc::new(TerrainSource::corners(heightmap, info));
    for msaa in [1, 4] {
        for (distance, yaw, pitch) in [
            (60.0, 0.2, 1.0),
            (90.0, 0.2, 0.75),
            (90.0, -0.4, 0.5),
            (300.0, 0.3, 0.6),
            // A pixel is more metres than the waves' bound, and the east
            // side is less than a pixel wide.
            (2500.0, 0.3, 1.2),
        ] {
            let mut app = App::new(source.clone()).with_water().with_water_tiers(WaterTiers {
                reflect: true,
                refract: true,
                waves: true,
                volume: true,
            });
            // The bare-bed colour classifier includes partial sky coverage.
            // Keep its reference sky and bypass the colour grade.
            app.tone.sky_illuminance = 20_000.0;
            app.settings = format!("msaa={msaa}\ntone.grade=0\n");
            {
                let view = app.view();
                let mut v = view.lock().unwrap();
                v.time = Some(3.0);
                v.fog = false;
                v.camera.target = glam::Vec2::new(256.0, 512.0);
                v.camera.yaw = yaw;
                v.camera.pitch = pitch;
                v.camera.distance = distance;
                v.camera_focus = Some(0.0);
            }
            let mut run = Headless::new(&gpu, &mut app, target(w, h), config()).unwrap();
            run.frames(&mut app, 24).unwrap();
            run.wait().unwrap();
            let pixels = app.readback().unwrap();
            RenderApp::destroy(&mut app, &gpu);
            capture(&format!("water_tight_{msaa}_{distance}_{pitch}"), &pixels, w, h);
            let bare = pixels
                .chunks(4)
                .filter(|p| i32::from(p[0].max(p[1])) > i32::from(p[2]) + 20)
                .count();
            // Where a side is less than a pixel wide, the MSAA resolve leaves
            // a few pixels of bed and sky whose centres are off the map:
            // neither the side nor the surface is drawn there.
            let resolved = if msaa > 1 && distance > 2000.0 { 8 } else { 0 };
            assert!(
                bare <= resolved,
                "msaa {msaa}, {distance} m, pitch {pitch}: {bare} pixels of bare bed"
            );
        }
    }
    assert_clean(&gpu);
}

/// The water volume's pass shades nothing while the near plane is above
/// the highest the waves reach (the post chain reads the scene, and the
/// frame is the one without the volume tier), and every pixel below.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn water_volume_skips_its_pass_above_the_water() {
    use ae_render::thread::Headless;
    let gpu = gpu();
    let source = volume_test_source();
    let (w, h) = (161, 161);
    let full = WaterTiers {
        reflect: true,
        refract: true,
        waves: true,
        volume: true,
    };
    // The eye's height above the water, the pitch: the frame and the
    // volume pass's fragment invocations (none when it is skipped).
    let render = |tiers: WaterTiers, eye_height: f32, pitch: f32| -> (Vec<u8>, Option<u64>) {
        let mut app = App::new(source.clone()).with_water().with_water_tiers(tiers);
        {
            let view = app.view();
            let mut v = view.lock().unwrap();
            v.time = Some(0.0);
            v.fog = false;
            v.camera.target = glam::Vec2::splat(256.0);
            v.camera.yaw = 0.0;
            v.camera.distance = 28.0;
            v.camera.pitch = pitch;
            v.camera_focus = Some(eye_height - v.camera.offset_dir().y * v.camera.distance);
        }
        let config = ExecutorConfig {
            profile: true,
            ..config()
        };
        let mut run = Headless::new(&gpu, &mut app, target(w, h), config).unwrap();
        run.frames(&mut app, 8).unwrap();
        run.wait().unwrap();
        let names = run.stats().pass_names;
        let statistics = run.pass_statistics();
        assert!(!statistics.is_empty(), "the device has pipelineStatisticsQuery");
        let volume = names
            .iter()
            .position(|n| n == "water volume")
            .map(|p| statistics[p].fragment_invocations);
        let pixels = app.readback().unwrap();
        RenderApp::destroy(&mut app, &gpu);
        (pixels, volume)
    };
    // 10 m up: above the waves' bound (4 m) and the margin.
    let (above, fragments) = render(full, 10.0, 0.6);
    let (reference, none) = render(WaterTiers { volume: false, ..full }, 10.0, 0.6);
    assert_eq!(none, None, "no volume pass without the tier");
    assert_eq!(fragments, Some(0), "the volume pass is skipped above the water");
    assert!(
        above == reference,
        "above the water the frame is the one without the volume"
    );
    let (_, fragments) = render(full, -3.0, -0.3);
    assert_eq!(
        fragments,
        Some(u64::from(w * h)),
        "under the water the volume shades every pixel"
    );
    assert_clean(&gpu);
}

#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn water_quality_draws_and_resizes_with_the_surface_enabled_and_disabled() {
    use ae_framegraph::ResourceId;
    use ae_render::scene::game::WaterTiers;

    use ae_render::thread::{RenderApp, TargetInfo};

    let gpu = gpu();
    let source = volume_test_source();
    let mut off = [Vec::new(), Vec::new()];
    for (water, tiers) in [
        (false, WaterTiers::default()),
        (true, WaterTiers::default()),
        (
            true,
            WaterTiers {
                reflect: true,
                ..Default::default()
            },
        ),
        (
            true,
            WaterTiers {
                refract: true,
                ..Default::default()
            },
        ),
        (
            true,
            WaterTiers {
                reflect: true,
                refract: true,
                waves: true,
                volume: false,
            },
        ),
        (
            true,
            WaterTiers {
                reflect: true,
                refract: true,
                waves: true,
                volume: true,
            },
        ),
    ] {
        let mut app = App::new(source.clone()).with_water_tiers(tiers);
        if water {
            app = app.with_water();
        }
        let view = app.view();
        view.lock().unwrap().time = Some(0.0);
        let mut executor = Executor::new(
            gpu.clone(),
            ExecutorConfig {
                profile: false,
                record_threads: 2,
                ..Default::default()
            },
        )
        .unwrap();
        for (index, (width, height)) in [(96, 72), (117, 81)].into_iter().enumerate() {
            let target = TargetInfo {
                extent: vk::Extent2D { width, height },
                format: vk::Format::R8G8B8A8_SRGB,
                color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
            };
            if index == 0 {
                app.create(&gpu, executor.bindless_mut(), target, 2).unwrap();
            } else {
                assert!(app.retarget(&gpu, executor.bindless_mut(), target, 2).unwrap());
                executor.forget_external_states();
            }
            app.create_offscreen(&gpu, target.extent).unwrap();
            let (graph, _) = app.declare(target, executor.bindless_mut()).unwrap();
            assert_eq!(app.water_tiers(), tiers);
            executor.set_graph(graph).unwrap();
            // The scene app learns its graph's indices after a bake (the
            // render thread and `Headless` pass them on).
            app.on_rebake(&executor.graph_indices()).unwrap();
            let mut render = |enabled| {
                view.lock().unwrap().water = enabled;
                for _ in 0..6 {
                    let token = executor.begin_frame().unwrap();
                    app.prepare(executor.bindless_mut(), token.slot).unwrap();
                    let bindings = (0..executor.graph().resources.len() as u32)
                        .map(|id| app.external(ResourceId(id), token.slot))
                        .collect::<Vec<_>>();
                    executor
                        .execute(token, app.recorder(), &|id| bindings[id.index()], &[], &[])
                        .unwrap();
                    executor.wait(token).unwrap();
                }
                app.readback().unwrap()
            };
            let enabled = render(water);
            assert_eq!(enabled.len(), (width * height * 4) as usize);
            if water {
                let disabled = render(false);
                assert!(
                    disabled == off[index],
                    "{tiers:?} after water switch at {width}×{height}"
                );
                assert!(enabled != disabled, "{tiers:?} draws the surface at {width}×{height}");
            } else {
                off[index] = enabled;
            }
        }
        RenderApp::destroy(&mut app, &gpu);
    }
    assert_clean(&gpu);
}

fn volume_test_source() -> Arc<TerrainSource> {
    use TerrainSource;
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::terrain::info::TerrainInfo;

    let (heightmap, scale, offset) = Heightmap::from_cells((64, 64), |_, _| -24.0, None);
    let info = TerrainInfo::new(&heightmap, 8.0, scale, offset, Some(0.0));
    Arc::new(TerrainSource::corners(heightmap, info))
}

struct RefractionProbe {
    color: Vec<u8>,
    surface: Vec<u8>,
}

struct WaterDart {
    depth: f32,
    radius: f32,
    /// The row's `ATTR_VIEW` (`RowState`: 0 own, 2 blip, 3 ghost).
    view: u32,
    /// Drawn as a red box model, not a dart.
    model: bool,
}

/// A red box, one unit radius wide, with one bone.
fn red_box_model() -> Arc<ae_model::Model> {
    let identity = glam::Mat4::IDENTITY.to_cols_array();
    let mut model = ae_model::Model {
        bones: vec![ae_model::Bone {
            name: "root".into(),
            parent: None,
            rest: identity,
            translation: [0.0; 3],
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0; 3],
        }],
        joints: vec![ae_model::Joint {
            bone: 0,
            inverse_bind: identity,
        }],
        materials: vec![ae_model::Material {
            name: "red".into(),
            base_color: [1.0, 0.005, 0.004, 1.0],
            metallic: 0.0,
            roughness: 0.8,
            ..Default::default()
        }],
        ..Default::default()
    };
    model_box(&mut model, [-0.5, 0.0, -0.5], [0.5, 0.6, 0.5], 0);
    model.bounds = ae_model::Bounds {
        min: [-0.5, 0.0, -0.5],
        max: [0.5, 0.6, 0.5],
    };
    model.validate().unwrap();
    Arc::new(model)
}

fn refraction_probe(
    gpu: &Arc<GpuDevice>,
    depth: f32,
    water: ae_render::water::WaterParams,
    dart: Option<WaterDart>,
    shadows: bool,
) -> RefractionProbe {
    refraction_probe_from(gpu, depth, water, dart, shadows, (glam::Vec2::splat(64.0), 0.0, 0.8))
}

/// The same, the camera at `view`: its target, yaw and pitch.
fn refraction_probe_from(
    gpu: &Arc<GpuDevice>,
    depth: f32,
    water: ae_render::water::WaterParams,
    dart: Option<WaterDart>,
    shadows: bool,
    (target_at, yaw, pitch): (glam::Vec2, f32, f32),
) -> RefractionProbe {
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::units::UnitClass;

    let (heightmap, scale, offset) = Heightmap::from_cells((32, 32), |_, _| -depth, None);
    let info = TerrainInfo::new(&heightmap, 4.0, scale, offset, Some(0.0));
    let source = Arc::new(TerrainSource::corners(heightmap, info));
    let mut app = App::new(source)
        .with_water()
        .with_water_tiers(WaterTiers {
            refract: true,
            ..Default::default()
        })
        .with_water_params(water)
        .with_probe("water.refraction");
    if let Some(dart) = dart {
        let xy = 64.0f32.to_bits();
        let columns = [
            xy,
            xy,
            xy,
            xy,
            0,
            0,
            0,
            1.0f32.to_bits(),
            0,
            0,
            0,
            1.0f32.to_bits(),
            dart.radius.to_bits(),
            0,
            ae_render::units::NO_POSE,
            dart.depth.to_bits(),
            dart.view,
        ]
        .map(|word| vec![word]);
        let feed = unit_world(1, columns, 0);
        app = app.with_units(UnitsSetup {
            still: Vec::new(),
            world: feed,
            looks: 0,
            posed: Vec::new(),
            capacity: 4,
            tick_hz: 30,
            classes: vec![UnitClass {
                color: [1.0, 0.005, 0.004],
                gamut: ae_render::colorspace::Gamut::Bt709,
                floats: true,
            }],
            min_pixels: 0.0,
            models: if dart.model {
                vec![Some(red_box_model())]
            } else {
                Vec::new()
            },
        });
    }
    if shadows {
        app = app.with_shadows();
    }
    {
        let view = app.view();
        let mut view = view.lock().unwrap();
        view.camera.target = target_at;
        view.camera.distance = 62.0;
        view.camera.pitch = pitch;
        view.camera.yaw = yaw;
        view.time = Some(0.0);
        view.fog = false;
    }
    let target = target(192, 144);
    let mut executor = Executor::new(gpu.clone(), config()).unwrap();
    app.create(gpu, executor.bindless_mut(), target, 2).unwrap();
    let (graph, _) = app.declare(target, executor.bindless_mut()).unwrap();
    executor.set_graph(graph).unwrap();
    app.on_rebake(&executor.graph_indices()).unwrap();
    for _ in 0..4 {
        let token = executor.begin_frame().unwrap();
        app.prepare(executor.bindless_mut(), token.slot).unwrap();
        let externals = (0..executor.graph().resources.len() as u32)
            .map(|index| app.external(ResourceId(index), token.slot))
            .collect::<Vec<_>>();
        executor
            .execute(token, app.recorder(), &|id| externals[id.index()], &[], &[])
            .unwrap();
        executor.wait(token).unwrap();
    }
    let color = app.probed().unwrap();
    let surface = app.readback().unwrap();
    drop(executor);
    RenderApp::destroy(&mut app, gpu);
    RefractionProbe { color, surface }
}

#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn refractive_water_reconstructs_seabed_depth_and_matches_absorption() {
    use ae_render::water::WaterParams;
    let gpu = gpu();
    let absorption = [0.035_f32, 0.075, 0.16];
    let plain = WaterParams {
        absorption: [0.0; 3],
        caustics: 0.0,
        ..Default::default()
    };
    let tint = WaterParams { absorption, ..plain };
    let exposure = ae_render::scene::game::ToneParams::default().exposure();
    for depth in [1.0_f32, 4.0, 16.0] {
        let scene = refraction_probe(&gpu, depth, plain, None, false);
        let refracted = refraction_probe(&gpu, depth, tint, None, false);
        let deep_mix = 1.0 - (-depth * absorption.iter().sum::<f32>() * 0.1).exp();
        let mut count = 0;
        for (base, actual) in scene
            .color
            .as_chunks::<8>()
            .0
            .iter()
            .zip(refracted.color.as_chunks::<8>().0)
        {
            if base[6..8] != [0, 0x3c] {
                continue;
            }
            assert_eq!(actual[6..8], [0, 0x3c]);
            let base = scrgb_pixel(base, 0);
            let actual = scrgb_pixel(actual, 0);
            for i in 0..3 {
                let t = (-depth * tint.absorption[i]).exp();
                let scatter = tint.shallow[i] + deep_mix * (tint.deep[i] - tint.shallow[i]);
                let want = base[i] * t + (1.0 - t) * scatter * exposure;
                // Half-float readback and the reverse-Z world reconstruction.
                assert!(
                    (actual[i] - want).abs() <= want * 0.004 + 0.001,
                    "{depth} m channel {i}: {} vs {want}",
                    actual[i]
                );
            }
            count += 1;
        }
        assert!(count > 8000, "only {count} seabed samples");
        assert_ne!(
            scene.surface, refracted.surface,
            "the surface must consume the underwater result"
        );
    }
    assert_eq!(gpu.instance.counters.errors(), 0);
    assert_eq!(gpu.instance.counters.warnings(), 0);
}

#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn refractive_water_masks_above_water_hulls_and_shadows_caustics() {
    use ae_render::water::WaterParams;
    let gpu = gpu();
    let plain = WaterParams {
        caustics: 0.0,
        ..Default::default()
    };
    // A coarse web (a 33 m tile): the underwater pass fades out threads
    // finer than a few pixels, and the probe looks from RTS height.
    let web = WaterParams {
        caustics: 0.03,
        ..plain
    };
    let hull = || {
        Some(WaterDart {
            depth: 0.0,
            radius: 8.0,
            view: 0,
            model: false,
        })
    };
    let open = refraction_probe(&gpu, 4.0, plain, hull(), false);
    let open_caustics = refraction_probe(&gpu, 4.0, web, hull(), false);
    let shadow = refraction_probe(&gpu, 4.0, plain, hull(), true);
    let shadow_caustics = refraction_probe(&gpu, 4.0, web, hull(), true);
    let absent = refraction_probe(&gpu, 4.0, web, None, true);
    let mut masked = 0;
    let mut brightened = 0;
    let mut suppressed = 0;
    for i in (0..open.color.len()).step_by(8) {
        if open.color[i + 6..i + 8] == [0, 0] && absent.color[i + 6..i + 8] == [0, 0x3c] {
            assert_eq!(
                open_caustics.color[i..i + 8],
                [0; 8],
                "above-water geometry enters the copy"
            );
            masked += 1;
        }
        let y = |data: &RefractionProbe| y709(scrgb_pixel(&data.color, i));
        let lit_caustics = y(&open_caustics) - y(&open);
        if lit_caustics > 0.008 {
            brightened += 1;
            if y(&shadow) > 0.0
                && y(&shadow) < y(&open) * 0.9
                && (y(&shadow_caustics) - y(&shadow)).abs() < lit_caustics * 0.2
            {
                suppressed += 1;
            }
        }
    }
    assert!(
        masked > 30 && brightened > 100 && suppressed > 5,
        "masked {masked}, lit {brightened}, suppressed {suppressed}"
    );
    assert_eq!(gpu.instance.counters.errors(), 0);
    assert_eq!(gpu.instance.counters.warnings(), 0);
}

/// The surface takes the units' shadow from the sun mask, which has the
/// bed's: at the pixel of the bed down the sun's ray, not at its own. A box
/// afloat on 6 m of water (12 m wide, 7.2 m tall), seen from where the sun
/// mirrors in the water about it: its shadow puts out the glints on the
/// 8 m of water to its lee. The bed's own shadow shows 13 m nearer the
/// camera (the view is as steep as the sun) and dims the bed under the
/// glints there, which stay.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn a_hulls_shadow_puts_out_the_glints_beside_it_on_deep_water() {
    use ae_render::water::WaterParams;
    let gpu = gpu();
    let plain = WaterParams {
        caustics: 0.0,
        ..Default::default()
    };
    let hull = || {
        Some(WaterDart {
            depth: 0.0,
            radius: 6.0,
            view: 0,
            model: true,
        })
    };
    // The sun's direction (the module's `frame::sun_direction`) and the
    // view that mirrors it: as steep, from the other side.
    let sun = glam::Vec3::new(-0.5, 0.55, 0.35).normalize();
    let lee = -glam::Vec2::new(sun.x, sun.z).normalize();
    let pitch = sun.y.asin();
    let yaw = lee.x.atan2(lee.y);
    let depth = 6.0f32;
    // The picture's centre: the surface 14 m to the lee of the box's
    // centre, which leaves the bed under the box's shadow in the picture.
    // The camera aims at the bed, `depth` lower along its ray.
    let centre = glam::Vec2::splat(64.0) + lee * 14.0;
    let view = (centre - lee * (depth / pitch.tan()), yaw, pitch);
    let lit = refraction_probe_from(&gpu, depth, plain, hull(), false, view);
    let shaded = refraction_probe_from(&gpu, depth, plain, hull(), true, view);
    capture("hull_glints_lit", &lit.surface, 192, 144);
    capture("hull_glints_shaded", &shaded.surface, 192, 144);
    let level = |picture: &[u8], i: usize| picture[i..i + 3].iter().map(|&c| u32::from(c)).sum::<u32>();
    // A glint: nearly white (the box's lit red is 400 at most). One put out
    // lost 200 or more of its 640: the bed's shadow under a glint takes 80
    // to 120.
    let (mut glints, mut out, mut lowest) = (0, 0, 0);
    for i in (0..lit.surface.len()).step_by(4) {
        let (before, after) = (level(&lit.surface, i), level(&shaded.surface, i));
        if before >= 640 {
            glints += 1;
            if after + 200 <= before {
                out += 1;
                lowest = lowest.max(i / 4 / 192);
            }
        }
    }
    // Measured: 50 of 695, in rows 59 to 72, under the box; the bed's
    // shadow reaches down to row 103. (Read at the surface's own pixel, the
    // mask puts out the glints over the bed's shadow instead.)
    assert!(
        glints > 300 && out > 25 && lowest < 80,
        "{out} of {glints} glints put out, down to row {lowest}"
    );
    assert_eq!(gpu.instance.counters.errors(), 0);
    assert_eq!(gpu.instance.counters.warnings(), 0);
}

/// The surface takes no shadow of what is under it, though the bed does, from
/// whose shadow it has its own. A box on the bed under 8 m of water (6 m wide,
/// 3.6 m tall), seen from where the sun mirrors in the surface that the sun's
/// rays to the box go through, its shadow on the bed in the picture too: it
/// puts out no glint.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn what_is_under_water_does_not_shade_the_surface() {
    use ae_render::water::WaterParams;
    let gpu = gpu();
    let plain = WaterParams {
        caustics: 0.0,
        ..Default::default()
    };
    // As in `a_hulls_shadow_puts_out_the_glints_beside_it_on_deep_water`.
    let sun = glam::Vec3::new(-0.5, 0.55, 0.35).normalize();
    let lee = -glam::Vec2::new(sun.x, sun.z).normalize();
    let pitch = sun.y.asin();
    let depth = 8.0f32;
    let centre = glam::Vec2::splat(64.0) - lee * 2.0;
    let view = (centre - lee * (depth / pitch.tan()), lee.x.atan2(lee.y), pitch);
    let sunk = |shadows| {
        let dart = WaterDart {
            depth,
            radius: 3.0,
            view: 0,
            model: true,
        };
        refraction_probe_from(&gpu, depth, plain, Some(dart), shadows, view)
    };
    let (lit, shaded) = (sunk(false), sunk(true));
    capture("sunk_glints_lit", &lit.surface, 192, 144);
    capture("sunk_glints_shaded", &shaded.surface, 192, 144);
    let level = |picture: &[u8], i: usize| picture[i..i + 3].iter().map(|&c| u32::from(c)).sum::<u32>();
    let (mut glints, mut out) = (0, 0);
    for i in (0..lit.surface.len()).step_by(4) {
        let (before, after) = (level(&lit.surface, i), level(&shaded.surface, i));
        if before >= 640 {
            glints += 1;
            out += u32::from(after + 200 <= before);
        }
    }
    eprintln!("{out} of {glints} glints put out");
    assert!(glints > 300 && out == 0, "{out} of {glints} glints put out");
    assert_eq!(gpu.instance.counters.errors(), 0);
    assert_eq!(gpu.instance.counters.warnings(), 0);
}

/// Two of one red box on the bed, under 10 m of water: a unit that walks
/// there (no `Dive`, its `Ground` the bed) and a prop, as a wreck is. The
/// water leaves the unit `sub_keep` of its paint, and the prop what it leaves
/// the bed. Seen from above, and by an eye under the water 24 m from both.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn the_water_is_clearer_over_a_unit_than_over_a_prop() {
    for below in [false, true] {
        a_unit_and_a_prop_under_water(below);
    }
}

fn a_unit_and_a_prop_under_water(below: bool) {
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::thread::run_headless;
    use ae_render::units::{RenderLink, UnitClass};
    use ae_render::water::WaterParams;
    use ae_store::ComponentId;

    let gpu = gpu();
    let depth = 10.0f32;
    let (heightmap, scale, offset) = Heightmap::from_cells((32, 32), |_, _| -depth, None);
    let info = TerrainInfo::new(&heightmap, 4.0, scale, offset, Some(0.0));
    let words = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|w| w.to_le_bytes()).collect() };
    let mut components = unit_components();
    components.push(ae_store::render::RenderComponent {
        name: "Ground".into(),
        id: ae_abi::name_id("Ground"),
        size: 12,
        align: 4,
    });
    let world = Arc::new(RenderLink::new(components).with_frame(move |w| {
        let id = |name: &str| ComponentId(ae_abi::name_id(name));
        let (at, turn) = (words(&[56.0, 64.0]), words(&[0.0, 0.0, 0.0, 1.0]));
        let (body, ground) = (words(&[0.0, 0.0, 4.0]), words(&[-depth, 0.0, 0.0]));
        let mut frame = w.begin();
        let values: [(ComponentId, &[u8]); 8] = [
            (id("Position"), &at),
            (id("Position.prev"), &at),
            (id("Team"), &[0; 4]),
            (id("Look"), &[0; 4]),
            (id("Body"), &body),
            (id("Orientation"), &turn),
            (id("Orientation.prev"), &turn),
            (id("Ground"), &ground),
        ];
        frame.push(1, &values).expect("the unit");
        frame.publish_stamp(ae_store::render::Stamp {
            tick: 1,
            published: Instant::now(),
            period: Duration::ZERO,
            observer: 0,
        });
    }));
    let class = UnitClass {
        color: [1.0, 0.005, 0.004],
        gamut: ae_render::colorspace::Gamut::Bt709,
        floats: false,
    };
    let model = Some(red_box_model());
    let prop = serde_json::json!({
        "version": 1, "kinds": ["thing"], "props": [[0, 72.0, 64.0, 0.0, 4.0, 0.0, 0.0]]
    });
    let mut app = App::new(Arc::new(TerrainSource::corners(heightmap, info)))
        .with_water()
        .with_water_tiers(WaterTiers {
            refract: true,
            volume: below,
            ..Default::default()
        })
        // Black water, for what is left of the paint to show alone.
        .with_water_params(WaterParams {
            absorption: [0.15; 3],
            shallow: [0.0; 3],
            deep: [0.0; 3],
            sub_keep: 0.6,
            caustics: 0.0,
            ..Default::default()
        })
        .with_probe("water.refraction")
        .with_units(UnitsSetup {
            still: vec![1.into(), 0.into()],
            world,
            looks: 1,
            posed: Vec::new(),
            capacity: 4,
            tick_hz: 30,
            classes: vec![class; 5],
            min_pixels: 0.0,
            // Own, seen, the blip, then what stands still.
            models: vec![model.clone(), None, None, model.clone(), model],
        })
        .with_props(prop.to_string());
    {
        let view = app.view();
        let mut view = view.lock().unwrap();
        view.camera.target = glam::Vec2::splat(64.0);
        (view.camera.distance, view.camera.pitch) = if below { (24.0, 0.1) } else { (50.0, 1.5) };
        view.camera_focus = below.then_some(1.5 - depth);
        view.time = Some(0.0);
        view.fog = false;
    }
    run_headless(&gpu, &mut app, target(192, 144), 6, config()).unwrap();
    let copy = app.probed().unwrap();
    let image = app.readback().unwrap();
    let name = if below {
        "unit_and_prop_from_under_water"
    } else {
        "unit_and_prop_under_water"
    };
    capture(name, &image, 192, 144);
    RenderApp::destroy(&mut app, &gpu);
    if below {
        // The unit is on the left, the prop on the right.
        let mut red = [0u8; 2];
        for (i, p) in image.as_chunks::<4>().0.iter().enumerate() {
            let side = &mut red[usize::from(i % 192 >= 96)];
            *side = (*side).max(p[0]);
        }
        eprintln!(
            "from under the water: the unit {}, the prop {} (red of 255)",
            red[0], red[1]
        );
        assert!(red[0] > 60 && red[0] > 2 * red[1], "{red:?}");
        assert_clean(&gpu);
        return;
    }
    // The red pixels, by the copy's alpha: 2 over a unit, 1 over the rest.
    let (mut unit, mut thing) = ((0u32, 0.0f32), (0u32, 0.0f32));
    for i in (0..copy.len()).step_by(8) {
        let c = scrgb_pixel(&copy, i);
        if c[0] > 4.0 * c[1] && c[0] > 0.01 {
            let of = match copy[i + 6..i + 8] {
                [0, 0x40] => &mut unit,
                [0, 0x3c] => &mut thing,
                _ => continue,
            };
            *of = (of.0 + 1, of.1.max(c[0]));
        }
    }
    println!("the unit {unit:?}, the prop {thing:?} (pixels, the brightest's red)");
    assert!(unit.0 > 100 && thing.0 > 100, "both show: {unit:?}, {thing:?}");
    // The tops are 4.8 m up: 5.2 m of water leaves the prop exp(-0.78).
    let (ratio, want) = (unit.1 / thing.1, 0.6 / (-0.15 * 5.2f32).exp());
    assert!(
        (ratio - want).abs() < 0.05 * want,
        "{ratio} times as bright, not {want}"
    );
    assert_clean(&gpu);
}

#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn refraction_frames_draw_ghosts_and_radar_dots_over_the_water_only() {
    use ae_render::water::WaterParams;
    let gpu = gpu();
    let plain = WaterParams {
        caustics: 0.0,
        ..Default::default()
    };
    let hull = |view, model| {
        Some(WaterDart {
            depth: 0.0,
            radius: 8.0,
            view,
            model,
        })
    };
    let absent = refraction_probe(&gpu, 4.0, plain, None, false);
    let red = |p: &RefractionProbe| {
        p.surface
            .chunks(4)
            .filter(|c| c[0] > 60 && u32::from(c[0]) > 3 * u32::from(c[1]))
            .count()
    };
    assert_eq!(red(&absent), 0);
    // The SUB cull puts an Own row in the scene's list and a ghost in the
    // water overlay's (the darts' and the models' commands): each draws
    // once, on the surface, and the count report has it either way. A blip
    // has no model: the dots' pass draws it, the same for every class.
    for (view, model, what) in [
        (0, false, "own dart"),
        (3, false, "ghost dart"),
        (0, true, "own model"),
        (3, true, "ghost model"),
    ] {
        let probe = refraction_probe(&gpu, 4.0, plain, hull(view, model), false);
        assert!(red(&probe) > 50, "{what}: {} red pixels", red(&probe));
        if view != 0 {
            assert!(probe.color == absent.color, "{what} enters the refraction copy");
        }
    }
    let dots = [false, true].map(|model| refraction_probe(&gpu, 4.0, plain, hull(2, model), false));
    for dot in &dots {
        let pairs = dot.surface.chunks(4).zip(absent.surface.chunks(4));
        let changed = pairs.filter(|(a, b)| a != b).count();
        assert!((4..200).contains(&changed), "a dot on the surface: {changed} pixels");
        assert!(dot.color == absent.color, "a dot enters the refraction copy");
    }
    assert!(dots[0].surface == dots[1].surface, "a dot tells its class");
    assert_eq!(gpu.instance.counters.errors(), 0);
    assert_eq!(gpu.instance.counters.warnings(), 0);
}

#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn submerged_dart_keeps_paint_and_gets_only_the_requested_outline() {
    use ae_render::water::WaterParams;
    let gpu = gpu();
    let no_tint = WaterParams {
        caustics: 0.0,
        absorption: [0.0; 3],
        ..Default::default()
    };
    let tint = WaterParams {
        absorption: [0.1, 0.2, 0.5],
        shallow: [0.0; 3],
        deep: [0.0; 3],
        sub_keep: 0.6,
        sub_tint: 4.0,
        sub_tint_max: 3.0,
        ..no_tint
    };
    let sub = || {
        Some(WaterDart {
            depth: 4.0,
            radius: 2.6,
            view: 0,
            model: false,
        })
    };
    let base = refraction_probe(&gpu, 10.0, no_tint, sub(), false);
    let painted = refraction_probe(&gpu, 10.0, tint, sub(), false);
    let outlined_tint = WaterParams {
        outline: true,
        ..no_tint
    };
    let outlined = refraction_probe(&gpu, 10.0, outlined_tint, sub(), false);
    let mut sub_pixels = 0;
    let mut edge_pixels = 0;
    for i in (0..base.color.len()).step_by(8) {
        let b = scrgb_pixel(&base.color, i);
        let p = scrgb_pixel(&painted.color, i);
        if b[0] > 4.0 * b[1] && b[0] > 0.08 {
            sub_pixels += 1;
            for j in 0..3 {
                let want = b[j] * (-tint.absorption[j] * 3.0).exp().max(0.6);
                assert!(
                    (p[j] - want).abs() < 0.002 + want * 0.004,
                    "channel {j}: {} vs {want}",
                    p[j]
                );
            }
        }
        if outlined.color[i..i + 8] != base.color[i..i + 8] {
            edge_pixels += 1;
        }
    }
    assert!(
        sub_pixels > 12 && edge_pixels > 3 && edge_pixels < sub_pixels,
        "{sub_pixels} hull pixels, {edge_pixels} edge pixels"
    );
    assert_eq!(gpu.instance.counters.errors(), 0);
    assert_eq!(gpu.instance.counters.warnings(), 0);
}

/// The coast's reflection target before the surface samples it, and that the
/// surface's copy of it (level 0 of the mirror's levels) is the same. Draws a
/// tower, and three darts that can be hidden independently by view state
/// or the water plane.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn coast_planar_reflection_is_clipped_and_observer_safe() {
    use ae_model::{Bone, Bounds, Joint, Material, Model};
    use ae_render::terrain::view::lod_view;
    use ae_render::units::{UnitClass, UnitsSetup};
    use glam::{Mat4, Vec2, Vec3};

    let gpu = gpu();
    let terrain = ae_nav::scenario::coast_terrain(512);
    let level = terrain.water_level() as f32 * 0.1;
    let source = Arc::new(TerrainSource::cells(
        nav_cells(&terrain),
        terrain.geom.cell_size,
        None,
        Some(level),
    ));
    let identity = Mat4::IDENTITY.to_cols_array();
    let mut tower = Model {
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
            base_color: [1.0, 0.001, 0.001, 1.0],
            ..Default::default()
        }],
        bounds: Bounds {
            min: [-0.35, 0.0, -0.35],
            max: [0.35, 1.6, 0.35],
        },
        ..Default::default()
    };
    model_box(&mut tower, [-0.35, 0.0, -0.35], [0.35, 1.6, 0.35], 0);
    tower.validate().unwrap();
    let feed = Arc::new(ae_render::units::RenderLink::new(unit_components()));
    let mut app = App::new(source.clone())
        .with_probe("water.reflection.mips")
        .with_water()
        .with_water_tiers(WaterTiers {
            reflect: true,
            ..Default::default()
        })
        .with_units(UnitsSetup {
            still: Vec::new(),
            world: feed.clone(),
            looks: 0,
            posed: Vec::new(),
            capacity: 16,
            tick_hz: 30,
            classes: vec![
                UnitClass {
                    color: [1.0, 0.001, 0.001],
                    gamut: ae_render::colorspace::Gamut::Bt709,
                    floats: true,
                };
                2
            ],
            min_pixels: 1.0,
            models: vec![Some(Arc::new(tower)), None],
        });
    let extent = vk::Extent2D {
        width: 321,
        height: 241,
    };
    let (rw, rh) = (extent.width.div_ceil(2), extent.height.div_ceil(2));
    let view = app.view();
    let (center, camera) = {
        let mut view = view.lock().unwrap();
        view.camera.target = Vec2::new(4096.0 * 0.56, 4096.0 * 0.5);
        view.camera.yaw = 0.0;
        view.camera.pitch = 0.52;
        view.camera.distance = 530.0;
        view.fog = false;
        view.time = Some(0.0);
        (view.camera.target, view.camera)
    };
    let offsets = [-136.0, -49.0, 42.0, 135.0];
    let radius = 23.0f32;
    let publish = |tick, filtered| {
        let mut columns: [Vec<u32>; ATTRIBUTE_COUNT] = Default::default();
        for (i, dx) in offsets.into_iter().enumerate() {
            let x = center.x + dx;
            let z = center.y;
            let words: [u32; ATTRIBUTE_COUNT] = [
                x.to_bits(),
                z.to_bits(),
                x.to_bits(),
                z.to_bits(),
                0,
                0,
                0,
                1.0f32.to_bits(),
                0,
                0,
                0,
                1.0f32.to_bits(),
                radius.to_bits(),
                u32::from(i != 0),
                ae_render::units::NO_POSE,
                if filtered && i == 3 { 55.0f32.to_bits() } else { 0 },
                if filtered { [0, 2, 3, 1][i] } else { 0 },
            ];
            for (column, word) in columns.iter_mut().zip(words) {
                column.push(word);
            }
        }
        publish_units(&feed, tick, &columns, 0, Instant::now(), Duration::ZERO);
    };

    app.create_offscreen(&gpu, extent).unwrap();
    let target = TargetInfo {
        extent,
        format: vk::Format::R8G8B8A8_SRGB,
        color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
    };
    let mut executor = Executor::new(gpu.clone(), config()).unwrap();
    app.create(&gpu, executor.bindless_mut(), target, 2).unwrap();
    let (graph, _) = app.declare(target, executor.bindless_mut()).unwrap();
    assert!(app.water_tiers().reflect);
    executor.set_graph(graph).unwrap();
    app.on_rebake(&executor.graph_indices()).unwrap();
    let (all, filtered, off) = {
        let mut render = || {
            let mut last = None;
            for _ in 0..6 {
                let token = executor.begin_frame().unwrap();
                app.prepare(executor.bindless_mut(), token.slot).unwrap();
                let externals = (0..executor.graph().resources.len() as u32)
                    .map(|index| app.external(ResourceId(index), token.slot))
                    .collect::<Vec<_>>();
                executor
                    .execute(token, app.recorder(), &|id| externals[id.index()], &[], &[])
                    .unwrap();
                last = Some(token);
            }
            executor.wait(last.unwrap()).unwrap();
            // What the surface samples: the first level, without the blurred ones.
            let mut mirror = app.probed().unwrap();
            mirror.truncate((rw * rh * 8) as usize);
            (mirror, app.readback().unwrap())
        };
        publish(1, false);
        render();
        view.lock().unwrap().frozen = Some(lod_view(&source, &camera, extent.width, extent.height));
        let (all, surface_all) = render();
        publish(2, true);
        let (filtered, surface_filtered) = render();
        assert_ne!(surface_all, surface_filtered, "water samples the reflected geometry");
        // (The units of the first tick again, which the mirror would show.)
        publish(3, false);
        view.lock().unwrap().water = false;
        let (off, _) = render();
        (all, filtered, off)
    };
    assert!(off == filtered, "the water toggle skips the mirror draws");

    let project = lod_view(&source, &camera, extent.width, extent.height).view_proj;
    let red_pixels = |image: &[u8], x: f32, height: f32| {
        let p = project * Vec3::new(x, level - height, center.y).extend(1.0);
        let cx = ((p.x / p.w * 0.5 + 0.5) * rw as f32) as i32;
        let cy = ((p.y / p.w * 0.5 + 0.5) * rh as f32) as i32;
        assert!((7..rw as i32 - 7).contains(&cx) && (7..rh as i32 - 7).contains(&cy));
        (cy - 7..=cy + 7)
            .flat_map(|y| (cx - 7..=cx + 7).map(move |x| (y * rw as i32 + x) as usize * 8))
            .filter(|&i| {
                let [r, g, b] = scrgb_pixel(image, i);
                r > 0.004 && r > 3.0 * g.max(b)
            })
            .count()
    };
    for (i, dx) in offsets.into_iter().enumerate() {
        let height = if i == 0 { radius * 0.8 } else { radius * 0.3 };
        let (unfiltered, visible) = (
            red_pixels(&all, center.x + dx, height),
            red_pixels(&filtered, center.x + dx, height),
        );
        assert!(
            unfiltered >= 2,
            "row {i} appears at its mirrored position ({unfiltered} red pixels)"
        );
        if i == 0 {
            assert_eq!(visible, unfiltered, "Own tower stays in the mirror");
        } else {
            assert_eq!(visible, 0, "blip, ghost and submerged row are absent ({i})");
        }
    }
    assert!(
        filtered.as_chunks::<8>().0.contains(&[0; 8]),
        "sky keeps the clear value"
    );
    gpu.wait_idle();
    drop(executor);
    RenderApp::destroy(&mut app, &gpu);
    assert_clean(&gpu);
}

/// The GPU-free description (`ae_render::scene::describe`: the golden
/// test, `ae-tool render-graph`) bakes the same plan as the scene app on a
/// device: the same passes in the same order, for the full water tier with
/// units, shadows and particles (reading back, as the harness does).
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn described_plan_matches_the_declared_one() {
    use ae_framegraph::bake;
    use ae_render::scene::describe::{Describe, graph};
    use ae_render::units::UnitClass;

    let gpu = gpu();
    {
        let mut app = App::new(volume_test_source())
            .with_water()
            .with_water_tiers(WaterTiers {
                reflect: true,
                refract: true,
                waves: true,
                volume: true,
            })
            .with_shadows()
            .with_particles()
            .with_units(UnitsSetup {
                still: Vec::new(),
                world: Arc::new(ae_render::units::RenderLink::new(unit_components())),
                looks: 0,
                posed: Vec::new(),
                capacity: 64,
                tick_hz: 30,
                classes: vec![UnitClass {
                    color: [0.2, 0.4, 0.9],
                    gamut: Gamut::Bt709,
                    floats: true,
                }],
                min_pixels: 1.0,
                models: Vec::new(),
            });
        let target = target(160, 90);
        let mut executor = Executor::<GamePass>::new(gpu.clone(), config()).unwrap();
        app.create(&gpu, executor.bindless_mut(), target, 2).unwrap();
        let (declared, _) = app.declare(target, executor.bindless_mut()).unwrap();
        let names = |g: &FrameGraph<GamePass>| -> Vec<String> {
            let baked = bake(g, BakeOptions::default()).unwrap();
            baked
                .passes
                .iter()
                .map(|p| g.passes[p.pass.index()].name.clone())
                .collect()
        };
        let scene = app.inner();
        let settings = scene.settings();
        let declare_target = scene.declare_target(target.extent, target.format);
        let described = graph(&Describe {
            wasm: &module(),
            target: declare_target,
            settings: &settings,
            output: Output::Readback,
            ui: false,
            frames: 2,
        })
        .unwrap();
        assert_eq!(names(&declared), names(&described));
        drop(executor);
        RenderApp::destroy(&mut app, &gpu);
    }
    assert_clean(&gpu);
}

/// A rebuild of the whole renderer gives its global-set handles back
/// (M15): three full rebuilds and three full retargets of the scene app (the
/// module's state, its pipelines and samplers, the engine's inputs and the
/// tail) do not grow the registry's live counts, and still draw the same
/// frame. A rebuild starts the exposure over but carries the zoomed-out
/// icons' groups (`Icons::carry`), so the frames compared are each 4 frames
/// after a rebuild, with the icons faded in. Then the uniform array is
/// filled to the device's capacity.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn rebuilding_the_renderer_does_not_leak_handles() {
    let gpu = gpu();
    rebuild_cycle(&gpu);
    assert_clean(&gpu);
}

fn rebuild_cycle(gpu: &Arc<GpuDevice>) {
    use ae_render::thread::{Headless, RenderApp, TargetInfo};

    let label = "skirmish";
    // A HUD frame (a magenta box at the top left), published once: the
    // tail keeps it over every rebuild and retarget.
    let hud = UiFrames::default();
    {
        use ae_ui::{Command, Context, Declaration};
        const BOX: &str = r#"<rml><head><style>
            body { display: block; width: 100%; height: 100%; margin: 0; }
            div { display: block; position: absolute; left: 0; top: 0; width: 24px; height: 24px;
                background-color: #ff00ff; }
        </style></head><body><div/></body></rml>"#;
        let mut ui = Context::new(Box::new(|path| match path {
            "ui/box.rml" => Ok(BOX.as_bytes().to_vec()),
            _ => anyhow::bail!("missing {path}"),
        }))
        .unwrap();
        ui.declare(&Declaration::default()).unwrap();
        ui.apply(&Command::open("ui/box.rml")).unwrap();
        let frame = ui.render([SCENE_EXTENT.width, SCENE_EXTENT.height]).unwrap();
        *hud.lock().unwrap() = Some(Arc::new(frame));
    }
    let mut app = scene_app(gpu).with_ui(hud);
    let target = TargetInfo {
        extent: SCENE_EXTENT,
        format: vk::Format::R8G8B8A8_SRGB,
        color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
    };
    let config = ExecutorConfig {
        frames_in_flight: 2,
        profile: false,
        bake: BakeOptions::default(),
        record_threads: 1,
    };
    let mut headless = Headless::new(gpu, &mut app, target, config).unwrap();
    // A running scene first: the baseline counts the graph's own handles.
    // The icons' groups fade in over 0.3 s (18 frames at a readback's
    // 1/60 s) and a rebuild keeps them, while the exposure starts over: the
    // first frame is one after a rebuild too, the icons in full.
    headless.frames(&mut app, 30).unwrap();
    headless.wait().unwrap();
    RenderApp::create(&mut app, gpu, headless.bindless_mut(), target, 2).unwrap();
    headless.forget_external_states();
    headless.frames(&mut app, 4).unwrap();
    headless.wait().unwrap();
    let baseline = headless.stats().bindless_live;
    let first = app.readback().unwrap();
    let corner = &first[(8 * SCENE_EXTENT.width as usize + 8) * 4..][..3];
    assert_eq!(corner, [255, 0, 255], "{label}: the HUD's box is drawn");
    for (step, full_retarget) in (0..6).map(|step| (step, step >= 3)) {
        headless.wait().unwrap();
        if full_retarget {
            // Retarget's full path (an offscreen app always takes it)
            // re-creates everything.
            assert!(RenderApp::retarget(&mut app, gpu, headless.bindless_mut(), target, 2).unwrap());
            app.create_offscreen(gpu, SCENE_EXTENT).unwrap();
        } else {
            // A rebuild of the whole renderer over the running one: the
            // engine's inputs, the tail and the module's GPU objects are
            // made again.
            RenderApp::create(&mut app, gpu, headless.bindless_mut(), target, 2).unwrap();
        }
        // Every module's images are new objects under reused identities.
        headless.forget_external_states();
        headless.frames(&mut app, 4).unwrap();
        headless.wait().unwrap();
        let live = headless.stats().bindless_live;
        assert_eq!(
            live, baseline,
            "{label}: step {step} leaked handles: {live:?}, baseline {baseline:?}"
        );
        assert!(
            app.readback().unwrap() == first,
            "{label}: step {step} draws a different frame"
        );
    }
    fill_the_uniform_array(gpu, &mut headless, &mut app, target, baseline);
    headless.wait().unwrap();
    RenderApp::destroy(&mut app, gpu);
}

/// The uniform array (binding 4) is sized from the device, at least
/// `UNIFORM_BUFFER_MIN` and at most `UNIFORM_BUFFER_MAX`: every entry the
/// device gives can be written and used under a running scene, the next one
/// is refused with the class named, and giving them back restores the
/// counts and the frame.
fn fill_the_uniform_array(
    gpu: &Arc<GpuDevice>,
    headless: &mut ae_render::thread::Headless<GamePass>,
    app: &mut App,
    target: ae_render::thread::TargetInfo,
    baseline: [u32; ae_render::bindless::CLASS_COUNT],
) {
    use ae_render::bindless::{UNIFORM_BUFFER_MAX, UNIFORM_BUFFER_MIN, uniform_buffer_capacity};

    let properties = unsafe { gpu.instance.instance.get_physical_device_properties(gpu.physical) };
    let capacity = headless.bindless_mut().uniform_buffer_capacity();
    assert_eq!(capacity, uniform_buffer_capacity(&properties.limits));
    assert!(
        (UNIFORM_BUFFER_MIN..=UNIFORM_BUFFER_MAX).contains(&capacity),
        "{capacity}"
    );
    let first = app.readback().unwrap();
    let mut block =
        ae_render::upload::buffer(gpu, &[0u8; 256], vk::BufferUsageFlags::UNIFORM_BUFFER, "uniform fill").unwrap();
    let free = capacity - baseline[4];
    let ((), group) = headless
        .bindless_mut()
        .group(|bindless| {
            for _ in 0..free {
                bindless.whole_uniform_buffer(&block)?;
            }
            Ok(())
        })
        .unwrap();
    let err = headless
        .bindless_mut()
        .whole_uniform_buffer(&block)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("uniform buffer") && err.contains(&format!("capacity {capacity}")),
        "{err}"
    );
    // A frame with every entry written, the highest index included.
    headless.frames(app, 2).unwrap();
    headless.wait().unwrap();
    assert_eq!(headless.stats().bindless_live[4], capacity);
    headless.bindless_mut().retire_group(group);
    // Retired indices come back once every frame slot has dropped them.
    headless.frames(app, 2).unwrap();
    headless.wait().unwrap();
    // The frame adapts over frames (exposure), so compare after a rebuild,
    // as the rebuild steps do.
    ae_render::thread::RenderApp::create(app, gpu, headless.bindless_mut(), target, 2).unwrap();
    headless.forget_external_states();
    headless.frames(app, 4).unwrap();
    headless.wait().unwrap();
    assert_eq!(headless.stats().bindless_live, baseline);
    assert!(app.readback().unwrap() == first, "the frame after the fill");
    block.destroy(gpu);
}

/// A generated map with water and 400 darts of three classes, read back at
/// [`SCENE_EXTENT`].
fn scene_app(gpu: &Arc<GpuDevice>) -> App {
    use ae_render::terrain::heightmap::generate;
    use ae_render::units::UnitClass;

    let heightmap = generate(257, 257, 3);
    let info = TerrainInfo::new(&heightmap, 8.0, 300.0, 0.0, Some(40.0));
    let source = Arc::new(TerrainSource::corners(heightmap, info));
    let mut columns: [Vec<u32>; ATTRIBUTE_COUNT] = Default::default();
    for i in 0..400u32 {
        let (x, y) = (300.0 + (i % 20) as f32 * 70.0, 300.0 + (i / 20) as f32 * 70.0);
        for (a, word) in [
            x.to_bits(),
            y.to_bits(),
            x.to_bits(),
            y.to_bits(),
            0.0f32.to_bits(),
            (-0.5f32 / (1.25f32).sqrt()).to_bits(),
            0.0f32.to_bits(),
            (1.0f32 / (1.25f32).sqrt()).to_bits(),
            0.0f32.to_bits(),
            (-0.5f32 / (1.25f32).sqrt()).to_bits(),
            0.0f32.to_bits(),
            (1.0f32 / (1.25f32).sqrt()).to_bits(),
            6.0f32.to_bits(),
            i % 3,
        ]
        .into_iter()
        .enumerate()
        {
            columns[a].push(word);
        }
    }
    let feed = unit_world(1, at_rest(columns), 0);
    let classes = vec![
        UnitClass {
            gamut: ae_render::colorspace::Gamut::Bt709,
            color: [1.0, 0.8, 0.1],
            floats: false,
        },
        UnitClass {
            gamut: ae_render::colorspace::Gamut::Bt709,
            color: [0.9, 0.9, 0.95],
            floats: true,
        },
        UnitClass {
            gamut: ae_render::colorspace::Gamut::Bt709,
            color: [0.8, 0.1, 0.1],
            floats: false,
        },
    ];
    let mut app = App::new(source).with_units(UnitsSetup {
        still: Vec::new(),
        world: feed,
        looks: 0,
        posed: Vec::new(),
        capacity: 512,
        tick_hz: 30,
        classes,
        min_pixels: 5.0,
        models: Vec::new(),
    });
    {
        let view = app.view();
        let mut view = view.lock().unwrap();
        view.camera.pitch = 0.6;
        view.camera.distance = 1600.0;
    }
    app.create_offscreen(gpu, SCENE_EXTENT).unwrap();
    app
}

const SCENE_EXTENT: vk::Extent2D = vk::Extent2D {
    width: 320,
    height: 200,
};

/// The mirror cull (`units_mirror_cull.glsl`, with its water tiles,
/// `units_mirror_water.comp`) keeps every unit whose reflection the water
/// shows and drops the units the mirrored ground hides. An 8 km map, sea
/// along its west edge and land 30 m high elsewhere; a row of units
/// standing in the sea, a row on the shore 20 m above the water and a block
/// of 400 about 3.5 km inland, from 3 km over the shore and from 20 km: the
/// frame is identical with the tiles, with each unit's box tested alone
/// (`units.mirror_tiles=0`) and with no cull (`units.mirror_cull=0`, the
/// reference); the units in the sea stay, the tiles never keep more units
/// than the box alone, nor the box more than no cull, and the cull drops
/// the inland block (behind its own ground from either distance). With
/// `icons=0`: the icons would replace every unit at these distances.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn mirror_tiles_keep_the_reflections_the_water_shows() {
    use ae_render::terrain::heightmap::Heightmap;
    use ae_render::thread::{TargetInfo, run_headless};
    use ae_render::units::{UnitClass, UnitsSetup};
    use glam::Vec2;

    fn words(b: &[u8]) -> Vec<u32> {
        b.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect()
    }

    let gpu = gpu();
    let (corners, cell) = (1025usize, 8.0f32);
    let sea = 64usize;
    let data = (0..corners * corners)
        .map(|i| if i % corners < sea { 0.0 } else { 0.3 })
        .collect();
    let heightmap = Heightmap {
        width: corners,
        height: corners,
        data,
    };
    let level = 10.0;
    let info = TerrainInfo::new(&heightmap, cell, 100.0, 0.0, Some(level));
    let source = Arc::new(TerrainSource::corners(heightmap, info));
    let side = (corners - 1) as f32 * cell;
    let mut columns: [Vec<u32>; ATTRIBUTE_COUNT] = Default::default();
    let wet = (0..10).map(|k| Vec2::new(sea as f32 * cell - 60.0, side * 0.5 - 150.0 + 30.0 * k as f32));
    let shore = (0..20).map(|k| Vec2::new(sea as f32 * cell + 40.0, side * 0.5 - 300.0 + 30.0 * k as f32));
    let inland = (0..400).map(|k| {
        Vec2::new(
            3700.0 + 30.0 * (k % 20) as f32,
            side * 0.5 - 300.0 + 30.0 * (k / 20) as f32,
        )
    });
    let spots: Vec<Vec2> = wet.chain(shore).chain(inland).collect();
    let (wet, shore, placed) = (10u32, 20u32, spots.len());
    for p in &spots {
        let (x, z) = (p.x, p.y);
        let words = [
            x.to_bits(),
            z.to_bits(),
            x.to_bits(),
            z.to_bits(),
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
        ];
        for (a, word) in words.into_iter().enumerate() {
            columns[a].push(word);
        }
    }
    let capacity = placed.next_power_of_two();
    let extent = vk::Extent2D {
        width: 320,
        height: 240,
    };
    // The frame (the water shows the reflection where the water is) and the
    // units' mirror instance count. Not the reflection target whole: the
    // cull promises only the reflections some water pixel samples
    // (units_mirror_cull.glsl), and a dropped inland unit's image there lies
    // over land.
    let render = |settings: &str, target: Vec2, distance: f32| -> (Vec<u8>, u32) {
        let mut app = App::new(source.clone())
            .with_water()
            .with_water_tiers(WaterTiers {
                reflect: true,
                ..Default::default()
            })
            .with_units(UnitsSetup {
                still: Vec::new(),
                world: unit_world(1, at_rest(columns.clone()), 0),
                looks: 0,
                posed: Vec::new(),
                capacity: capacity as u32,
                tick_hz: 30,
                classes: vec![UnitClass {
                    color: [0.9, 0.1, 0.1],
                    gamut: ae_render::colorspace::Gamut::Bt709,
                    floats: false,
                }],
                min_pixels: 1.0,
                models: vec![None],
            })
            .with_probe("units.indirect_reflect");
        // No zoomed-out icons: from 3 km a unit here is under their size,
        // and a unit past it draws neither its model nor its reflection.
        app.settings = format!("icons=0\n{settings}");
        {
            let view = app.view();
            let mut view = view.lock().unwrap();
            view.camera.target = target;
            view.camera.yaw = 0.45;
            view.camera.pitch = 0.9;
            view.camera.distance = distance;
            view.fog = false;
            view.time = Some(0.0);
        }
        let info = TargetInfo {
            extent,
            format: vk::Format::R8G8B8A8_SRGB,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        };
        run_headless(&gpu, &mut app, info, 4, config()).unwrap();
        let frame = app.readback().unwrap();
        // Every unit is the placeholder (one level, one primitive: two
        // commands, culled and two-sided, each counting the unit). The
        // buffer holds the camera's commands, each cascade's and the
        // overlay's: 5 copies of 5 words.
        let indirect = words(&app.probed_named("units.indirect_reflect").unwrap());
        let commands = indirect.len() / 25;
        let mirrored = (0..commands).map(|k| indirect[5 * k + 1]).sum::<u32>() / 2;
        ae_render::thread::RenderApp::destroy(&mut app, &gpu);
        (frame, mirrored)
    };
    let near = Vec2::new(sea as f32 * cell + 300.0, side * 0.5);
    let far = Vec2::new(2400.0, side * 0.5);
    for (target, distance) in [(near, 3000.0), (far, 20000.0)] {
        let (tiled, kept) = render("", target, distance);
        let (whole, kept_whole) = render("units.mirror_tiles=0\n", target, distance);
        let (reference, kept_all) = render("units.mirror_cull=0\n", target, distance);
        eprintln!(
            "{distance} m, {placed} units: the tiles keep {kept}, the box alone {kept_whole}, no cull {kept_all}"
        );
        assert!(kept >= wet, "the units in the sea stay ({kept}, {distance} m)");
        assert!(kept <= kept_whole, "{kept} against {kept_whole} ({distance} m)");
        assert!(kept_whole <= kept_all, "{kept_whole} against {kept_all} ({distance} m)");
        assert!(
            kept <= wet + shore,
            "the inland block is dropped ({kept}, {distance} m)"
        );
        if distance > 10000.0 {
            // The inland block is in the mirror's view from afar only.
            assert!(
                kept_all > wet + shore,
                "with no cull the inland block is drawn ({kept_all})"
            );
        }
        assert!(
            tiled == reference && whole == reference,
            "the frame (the reflection the water samples) is unchanged ({distance} m)"
        );
    }
    assert_eq!(gpu.instance.counters.errors(), 0);
    assert_eq!(gpu.instance.counters.warnings(), 0);
}

#[test]
#[ignore = "needs a Vulkan GPU"]
fn shore_field_tracks_waterline_crossings() {
    use ae_render::terrain::edit::TerrainEditor;
    use ae_render::thread::Headless;

    let gpu = gpu();
    let ground = |height| {
        Arc::new(CellArray::new(
            (64, 64),
            |x, y| {
                if x < 8 {
                    20.0
                } else if (31..=35).contains(&x) && (26..=31).contains(&y) {
                    height
                } else {
                    -10.0
                }
            },
            |_, _| 0,
        ))
    };
    let source = Arc::new(TerrainSource::cells(ground(-10.0), 8.0, None, Some(0.0)));
    let scene = || {
        App::new(source.clone())
            .with_water()
            .with_water_tiers(WaterTiers {
                waves: true,
                ..Default::default()
            })
            .with_probe("water.shore")
    };
    let mut app = scene();
    let mut run = Headless::new(&gpu, &mut app, target(160, 120), config()).unwrap();
    let mut editor = TerrainEditor::new(&source);
    let mut fields = Vec::new();
    for (version, height) in [-10.0, -4.0, 15.0].into_iter().enumerate() {
        if version > 0 {
            let cells = ground(height);
            let edit = editor.edit(version as u32, &[(31, 26, 35, 31)], &*cells).unwrap();
            source.show(cells);
            app.terrain_edits().lock().unwrap().pending.push(edit);
        }
        run.frames(&mut app, 3).unwrap();
        run.wait().unwrap();
        fields.push(app.probed_named("water.shore").unwrap());
    }
    run.finish().unwrap();
    RenderApp::destroy(&mut app, &gpu);
    assert!(fields[0] == fields[1]);
    assert!(fields[1] != fields[2]);

    let mut app = scene();
    let mut run = Headless::new(&gpu, &mut app, target(160, 120), config()).unwrap();
    run.frames(&mut app, 3).unwrap();
    run.wait().unwrap();
    assert!(fields[2] == app.probed_named("water.shore").unwrap());
    run.finish().unwrap();
    RenderApp::destroy(&mut app, &gpu);
    assert_clean(&gpu);
}
