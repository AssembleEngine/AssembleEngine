//! [`SceneApp`]: a [`RenderApp`] that runs a game's scene module, its
//! engine inputs and the engine's tail.

use super::{AssetLoader, EngineInputs, GamePass, ModuleScene, Output, Tail};
use crate::bindless::Bindless;
use crate::device::GpuDevice;
use crate::executor::{Binding, PassContext, Recorder};
use crate::module::DeclareTarget;
use crate::thread::{Early, RenderApp, TargetInfo};
use ae_framegraph::{FrameGraph, ResourceId};
use ae_render_abi::module::FrameData;
use anyhow::{Context as _, Result};
use ash::vk;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

/// The engine's side of a scene: its inputs, what it tells the module to
/// declare for, and each frame's data.
pub trait EngineSide: EngineInputs + Send {
    /// Record updates to external inputs before any pass reads them.
    fn record_uploads(&self, _gpu: &GpuDevice, _cmd: vk::CommandBuffer, _slot: usize) {}

    /// Create the inputs' GPU objects (device idle).
    fn create(&mut self, _gpu: &Arc<GpuDevice>, _bindless: &mut Bindless, _frames: usize) -> Result<()> {
        Ok(())
    }

    /// `DECLARE_*` flags.
    fn flags(&self) -> u32 {
        0
    }

    /// The client's render settings (`key=value` lines).
    fn settings(&self) -> String {
        String::new()
    }

    /// Bumped whenever the flags or settings change: the module redeclares.
    fn revision(&self) -> u64 {
        0
    }

    /// The render world the module reads (with units): each module load
    /// attaches a new one.
    fn render_link(&self) -> Option<Arc<crate::units::RenderLink>> {
        None
    }

    /// Refresh a slot's inputs and return the frame's data (the size is
    /// filled in by the app).
    fn prepare(
        &mut self,
        gpu: &Arc<GpuDevice>,
        bindless: &mut Bindless,
        slot: usize,
        extent: vk::Extent2D,
    ) -> Result<FrameData>;

    /// Whether `prepare` comes in two halves: [`Self::frame_data`], which
    /// needs no slot, and [`Self::write_slot`]. The app then may make the
    /// frame's data before the slot is free (`RenderApp::prepare_early`).
    fn splits(&self) -> bool {
        false
    }

    /// The frame's data and nothing of a slot's (with [`Self::splits`]).
    fn frame_data(&mut self, _extent: vk::Extent2D) -> Result<FrameData> {
        anyhow::bail!("these inputs make a frame's data with its slot")
    }

    /// Refresh a slot's inputs for the frame [`Self::frame_data`] was last
    /// called for (with [`Self::splits`]).
    fn write_slot(&mut self, _gpu: &Arc<GpuDevice>, _bindless: &mut Bindless, _slot: usize) -> Result<()> {
        Ok(())
    }

    /// Give the inputs' global-set handles back while the registry lives on
    /// (a full retarget), before [`Self::destroy`].
    fn retire(&mut self, _bindless: &mut Bindless) {}

    /// Release the inputs' GPU objects (device idle; the registry's handles
    /// die with it).
    fn destroy(&mut self, _gpu: &GpuDevice) {}
}

/// The game's client side, run on the render thread at the top of every
/// frame, before the engine inputs refresh and the module's `frame`:
/// input, the module's UI half and RmlUi. It is made on the render thread
/// ([`MakeClientStep`]), since RmlUi's context stays on the thread that
/// made it.
pub trait ClientStep {
    /// One step at the drawable `extent`. `module` reaches the client
    /// module's UI half. Returns a new UI frame for the tail to composite
    /// (`None`: keep the last).
    fn step(&mut self, module: &mut ModuleUi<'_>, extent: [u32; 2]) -> Option<Arc<ae_ui::Frame>>;

    /// Whether the scene stands still, asked after each step: from the next
    /// frame its last picture is shown again under the UI, and neither the
    /// scene module nor the engine's inputs run, until this is `None` again.
    /// Another number draws the scene once more and keeps that.
    fn still(&self) -> Option<u64> {
        None
    }
}

/// Makes the [`ClientStep`] on the render thread, once.
pub type MakeClientStep = Box<dyn FnOnce() -> Result<Box<dyn ClientStep>> + Send>;

/// A value bound to the thread that made it: the app is `Send` (it moves
/// to the render thread before its step is made), the step is not. Used
/// or dropped on another thread, it panics or leaks rather than touch
/// thread-bound state (RmlUi's).
struct ThreadBound<T> {
    thread: std::thread::ThreadId,
    value: std::mem::ManuallyDrop<T>,
}

// SAFETY: the value is reached only on the thread that made it (`get`
// checks), and dropped there or leaked.
unsafe impl<T> Send for ThreadBound<T> {}

impl<T> ThreadBound<T> {
    fn new(value: T) -> Self {
        Self {
            thread: std::thread::current().id(),
            value: std::mem::ManuallyDrop::new(value),
        }
    }

    fn get(&mut self) -> &mut T {
        assert_eq!(
            std::thread::current().id(),
            self.thread,
            "the client step is used off the thread that made it"
        );
        &mut self.value
    }
}

impl<T> Drop for ThreadBound<T> {
    fn drop(&mut self) {
        if std::thread::current().id() == self.thread {
            // SAFETY: dropped once, on its own thread.
            unsafe { std::mem::ManuallyDrop::drop(&mut self.value) };
        }
    }
}

/// The client module's UI half, as a [`ClientStep`] sees it.
pub struct ModuleUi<'a> {
    wasm: Option<&'a mut crate::module::SceneWasm>,
    generation: u64,
}

impl<'a> ModuleUi<'a> {
    /// Over `wasm` (`None`: no module loaded), whose load is `generation`.
    pub fn new(wasm: Option<&'a mut crate::module::SceneWasm>, generation: u64) -> Self {
        Self { wasm, generation }
    }

    /// Changes whenever another module instance is loaded: its UI starts
    /// again from its declaration.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// The UI's declaration (`None`: no module, or one with no UI).
    pub fn init(&mut self) -> Result<Option<ae_ui::Declaration>> {
        match self.wasm.as_mut() {
            Some(w) => w.ui_init(),
            None => Ok(None),
        }
    }

    pub fn update(
        &mut self,
        projector: Option<ae_ui::module::Projector>,
        events: &[ae_ui::Event],
    ) -> Result<Vec<ae_ui::Command>> {
        match self.wasm.as_mut() {
            Some(w) => w.ui_update(projector, events),
            None => Ok(Vec::new()),
        }
    }

    /// The projector the module's `project` answers with between updates.
    pub fn set_projector(&mut self, projector: Option<ae_ui::module::Projector>) {
        if let Some(w) = self.wasm.as_mut() {
            w.set_projector(projector);
        }
    }

    /// The camera the module's `camera` answers with between updates.
    pub fn set_camera(&mut self, camera: Option<ae_ui::module::ViewCamera>) {
        if let Some(w) = self.wasm.as_mut() {
            w.set_camera(camera);
        }
    }

    /// The grounder the module's `ground` answers with between updates.
    pub fn set_grounder(&mut self, grounder: Option<ae_ui::module::Grounder>) {
        if let Some(w) = self.wasm.as_mut() {
            w.set_grounder(grounder);
        }
    }

    /// The command records the module sent since the last call, in order
    /// (stream, bytes), for the sim.
    pub fn take_sent(&mut self) -> Vec<(u64, Vec<u8>)> {
        self.wasm.as_mut().map_or_else(Vec::new, |w| w.take_sent())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Key {
    extent: vk::Extent2D,
    format: vk::Format,
    revision: u64,
    generation: u64,
    /// The display levels' bits (a new headroom or override redeclares).
    levels: [u32; 2],
    shown: Shown,
}

/// What a frame shows under the UI.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shown {
    /// The scene.
    Scene,
    /// The scene, and a copy of it is kept ([`Tail::keep`]).
    Kept,
    /// The kept picture, or with no scene module nothing ([`Tail::still`]).
    Still,
}

pub struct SceneApp {
    engine: wasmtime::Engine,
    /// The scene module (`None`: an app of a UI alone).
    wasm: Option<Vec<u8>>,
    scene: Option<ModuleScene>,
    pub tail: Tail,
    pub inputs: Box<dyn EngineSide>,
    pub assets: Box<dyn AssetLoader + Send>,
    /// The client step, before and after it is made on the render thread.
    make_step: Option<MakeClientStep>,
    step: Option<ThreadBound<Box<dyn ClientStep>>>,
    gpu: Option<Arc<GpuDevice>>,
    cached: Option<(Key, FrameGraph<GamePass>, Option<ResourceId>)>,
    extent: vk::Extent2D,
    generation: u64,
    /// A new module's bytes, taken at the next declare.
    pub reload: Arc<Mutex<Option<Vec<u8>>>>,
    /// The last error the module caused (it keeps its last good graph).
    pub status: Arc<Mutex<Option<String>>>,
    frames: u64,
    /// What the client step last said ([`ClientStep::still`]).
    still: Option<u64>,
    /// The kept picture's number and what it was declared for, once its frame
    /// is on its way.
    picture: Option<(u64, Key)>,
    /// `prepare_early` made this frame's data and ran the module's frame:
    /// `prepare` has the slot's part left.
    early: bool,
    /// The frames `prepare_early` has prepared.
    pub early_frames: u64,
    /// The window's HDR settings and the `--display-gamut` override: a
    /// presenting app's output follows the swapchain's colour space.
    hdr: Option<Arc<Mutex<crate::encode::HdrSettings>>>,
    display_gamut: Option<crate::colorspace::Gamut>,
    /// What every module load gets: the content's files (`ae_content`)
    /// and the sim's channels (`ae_channel`).
    content: Option<ae_store::channel::Content>,
    channels: ae_store::channel::Channels,
    /// The sound output: each module load gets its own sink from it
    /// (`None`: no sound).
    audio: Option<Arc<dyn crate::module::AudioOut>>,
    /// See [`Self::with_worker`].
    worker: bool,
}

impl SceneApp {
    pub fn new(wasm: Vec<u8>, tail: Tail, inputs: Box<dyn EngineSide>, assets: Box<dyn AssetLoader + Send>) -> Self {
        Self::with_scene(Some(wasm), tail, inputs, assets)
    }

    /// No scene: the client step's UI over black (a start menu).
    pub fn ui_only(tail: Tail) -> Self {
        Self::with_scene(None, tail, Box::new(super::NoInputs), Box::new(super::NoAssets))
    }

    fn with_scene(
        wasm: Option<Vec<u8>>,
        tail: Tail,
        inputs: Box<dyn EngineSide>,
        assets: Box<dyn AssetLoader + Send>,
    ) -> Self {
        Self {
            engine: crate::module::engine(),
            wasm,
            scene: None,
            tail,
            inputs,
            assets,
            make_step: None,
            step: None,
            gpu: None,
            cached: None,
            extent: vk::Extent2D::default(),
            generation: 0,
            reload: Arc::new(Mutex::new(None)),
            status: Arc::new(Mutex::new(None)),
            frames: 0,
            still: None,
            picture: None,
            early: false,
            early_frames: 0,
            hdr: None,
            display_gamut: None,
            content: None,
            channels: Default::default(),
            audio: None,
            worker: false,
        }
    }

    /// The content files and the sim's channels each module load gets. The
    /// module's assets come from the same files.
    pub fn with_content(
        mut self,
        content: Option<ae_store::channel::Content>,
        channels: ae_store::channel::Channels,
    ) -> Self {
        if let Some(content) = &content {
            self.assets = Box::new(super::ContentAssets::new(content.clone()));
        }
        self.content = content;
        self.channels = channels;
        self
    }

    /// The sound each module load plays through: a reload's new instance
    /// gets its own sink, and the old one's voices fade out when it is
    /// destroyed.
    pub fn with_audio(mut self, audio: Option<Arc<dyn crate::module::AudioOut>>) -> Self {
        self.audio = audio;
        self
    }

    /// Whether each module load's work on a tick, if it has any apart
    /// ([`crate::module::EXPORT_AHEAD`]), runs on a thread of its own before
    /// the frame that takes the tick. Off unless said: a frame then draws the
    /// newest tick published, at once.
    pub fn with_worker(mut self, on: bool) -> Self {
        self.worker = on;
        self
    }

    /// Whether a tick the module has not drawn is ready for its next frame.
    pub fn tick_pending(&self) -> bool {
        self.scene.as_ref().is_some_and(|s| s.wasm_ref().world_pending())
    }

    /// The ticks the module took: the worker's work, its own.
    pub fn ticks_made(&self) -> [u64; 2] {
        self.scene.as_ref().map_or([0; 2], |s| s.wasm_ref().ticks_made())
    }

    fn load_scene(&self, bytes: &[u8]) -> Result<ModuleScene> {
        let mut scene = ModuleScene::load(&self.engine, bytes)?;
        scene.wasm().set_content(self.content.clone());
        scene.wasm().set_audio(self.audio.as_ref().map(|a| a.instance()));
        scene.wasm().set_channels(self.channels.clone());
        if let Some(link) = self.inputs.render_link() {
            scene.attach_render_world(&link)?;
            if self.worker {
                scene.wasm().start_worker()?;
            }
        }
        Ok(scene)
    }

    /// Present with the window's HDR settings (the levels follow them) and
    /// an output gamut override (`None`: the encoding's default).
    pub fn with_hdr(
        mut self,
        settings: Arc<Mutex<crate::encode::HdrSettings>>,
        display_gamut: Option<crate::colorspace::Gamut>,
    ) -> Self {
        self.hdr = Some(settings);
        self.display_gamut = display_gamut;
        self
    }

    /// A presenting app's levels from the window's HDR settings.
    fn follow_hdr(&mut self) {
        if let Some(h) = &self.hdr
            && self.tail.spec.encoding.uses_display()
        {
            self.tail.spec.levels = h
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .levels(self.tail.spec.encoding);
        }
    }

    /// Run the game's client step each frame and composite its UI before
    /// present or readback.
    pub fn with_client(mut self, make: MakeClientStep) -> Self {
        self.make_step = Some(make);
        self
    }

    fn has_ui(&self) -> bool {
        self.make_step.is_some() || self.step.is_some()
    }

    /// The frame's data with the app's part: the camera and the LOD's pixel
    /// scale follow the output, the module's own sizes the internal size
    /// it declared for.
    fn sized(&mut self, mut data: FrameData) -> FrameData {
        let internal = self.tail.internal_extent(self.extent);
        data.width = internal.width;
        data.height = internal.height;
        data.frame = self.frames;
        self.frames += 1;
        data
    }

    /// Run the client step (made here on its first run) and hand its UI
    /// frame to the tail.
    fn run_step(&mut self) -> Result<()> {
        if let Some(make) = self.make_step.take() {
            let step = crate::startup::phase("client step made", make).context("the client step")?;
            self.step = Some(ThreadBound::new(step));
        }
        let Some(step) = self.step.as_mut().map(ThreadBound::get) else {
            return Ok(());
        };
        let wasm = self.scene.as_mut().map(|s| s.wasm());
        let mut module = ModuleUi::new(wasm, self.generation);
        let frame = step.step(&mut module, [self.extent.width, self.extent.height]);
        self.tail.set_ui_frame(frame);
        self.still = step.still();
        Ok(())
    }

    /// What the frame declared last shows under the UI.
    fn shown(&self) -> Shown {
        self.cached.as_ref().map_or(Shown::Scene, |(key, ..)| key.shown)
    }

    /// The last frame read back (offscreen).
    pub fn readback(&mut self) -> Option<Vec<u8>> {
        self.tail.readback()
    }

    /// The settings the module declares with (the engine side's).
    pub fn settings(&self) -> String {
        self.inputs.settings()
    }

    /// The target the module declares for at `extent` in `format`.
    pub fn declare_target(&self, extent: vk::Extent2D, format: vk::Format) -> DeclareTarget {
        let s = self.tail.spec;
        let mut flags = self.inputs.flags();
        if self.tail.output == Output::Readback {
            flags |= ae_render_abi::module::DECLARE_READBACK;
        }
        if self.gpu.as_ref().is_some_and(|g| g.compute_subgroups_32) {
            flags |= ae_render_abi::module::DECLARE_SUBGROUP_32;
        }
        if self.gpu.as_ref().is_some_and(|g| g.fragment_stores) {
            flags |= ae_render_abi::module::DECLARE_FRAGMENT_STORES;
        }
        if self.gpu.as_ref().is_some_and(|g| g.fragment_quads) {
            flags |= ae_render_abi::module::DECLARE_FRAGMENT_QUADS;
        }
        if self.gpu.as_ref().is_some_and(|g| g.samples_8) {
            flags |= ae_render_abi::module::DECLARE_SAMPLES_8;
        }
        let large = |g: &GpuDevice| u64::from(g.storage_buffer_range) >= ae_render_abi::module::LARGE_BUFFER;
        if self.gpu.as_ref().is_some_and(|g| large(g)) {
            flags |= ae_render_abi::module::DECLARE_LARGE_BUFFERS;
        }
        DeclareTarget {
            width: extent.width,
            height: extent.height,
            color_format: format,
            flags,
            encoding: s.encoding,
            levels: s.levels,
            working: s.working,
            gamut: s.gamut,
        }
    }
}

impl RenderApp for SceneApp {
    type Pass = GamePass;

    fn create(
        &mut self,
        gpu: &Arc<GpuDevice>,
        bindless: &mut Bindless,
        target: TargetInfo,
        frames_in_flight: usize,
    ) -> Result<()> {
        // Over a running app (a rebuild): the module's GPU objects are made
        // again with the rest, so none keeps a layout the executor forgets.
        if self.gpu.is_some()
            && let Some(scene) = self.scene.as_mut()
        {
            unsafe { gpu.device.device_wait_idle() }?;
            scene.destroy(gpu, bindless);
        }
        self.gpu = Some(gpu.clone());
        // Presenting, the output follows the swapchain's colour space:
        // HDR10, scRGB or SDR (master's `TerrainApp` did the same).
        if self.tail.output == Output::Present {
            let encoding = target.target().encoding();
            self.tail.spec.encoding = encoding;
            self.tail.spec.gamut = self.display_gamut.unwrap_or_else(|| encoding.default_gamut());
            if !encoding.uses_display() {
                self.tail.spec.levels = crate::encode::DisplayLevels::FLAT;
            }
            self.follow_hdr();
        }
        let format = match self.tail.output {
            Output::Present => target.format,
            Output::Readback => self.tail.spec.encoding.readback_format(),
        };
        crate::startup::phase("tail created", || {
            self.tail.create(gpu, bindless, format, frames_in_flight, self.has_ui())
        })?;
        if self.tail.output == Output::Readback {
            self.tail.create_offscreen(gpu, target.extent)?;
        }
        crate::startup::phase("scene inputs created", || {
            self.inputs.create(gpu, bindless, frames_in_flight)
        })?;
        self.picture = None;
        if let Some(wasm) = &self.wasm
            && self.scene.is_none()
        {
            let scene =
                crate::startup::phase("client module loaded", || self.load_scene(wasm)).context("the scene module")?;
            self.scene = Some(scene);
        }
        self.cached = None;
        Ok(())
    }

    fn declare(
        &mut self,
        target: TargetInfo,
        bindless: &mut Bindless,
    ) -> Result<(FrameGraph<GamePass>, Option<ResourceId>)> {
        let gpu = self.gpu.clone().context("declare before create")?;
        // A new match loads the module again as it is, unless a newer one
        // is there.
        let restart = self.inputs.render_link().is_some_and(|link| link.take_restart());
        let newer = self.reload.lock().unwrap().take();
        if let Some(bytes) = newer.or_else(|| self.wasm.clone().filter(|_| restart)) {
            unsafe { gpu.device.device_wait_idle() }?;
            let loaded = self.load_scene(&bytes);
            match loaded {
                Ok(mut scene) => {
                    if let Some(mut old) = self.scene.take() {
                        // The executor gives the graph's indices only when
                        // it rebakes, which the same graph does not: the
                        // new instance takes the old one's (a rebake for a
                        // changed graph replaces them).
                        scene.set_graph_indices(old.take_graph_indices());
                        old.destroy(&gpu, bindless);
                    }
                    self.scene = Some(scene);
                    self.wasm = Some(bytes);
                    self.generation += 1;
                }
                Err(e) => *self.status.lock().unwrap() = Some(format!("{e:#}")),
            }
        }
        if self.tail.output == Output::Readback && self.tail.offscreen_extent() != Some(target.extent) {
            unsafe { gpu.device.device_wait_idle() }?;
            self.tail.create_offscreen(&gpu, target.extent)?;
        }
        self.follow_hdr();
        let l = self.tail.spec.levels;
        let mut key = Key {
            extent: target.extent,
            format: target.format,
            revision: self.inputs.revision(),
            generation: self.generation,
            levels: [l.paper_white.to_bits(), l.peak.to_bits()],
            shown: Shown::Scene,
        };
        // Standing still, the scene is drawn once more, and kept, for another
        // picture, size or module, and when its settings changed.
        key.shown = match self.still {
            _ if self.wasm.is_none() => Shown::Still,
            None => Shown::Scene,
            Some(n) if self.picture == Some((n, key)) && self.tail.has_kept(target.extent) => Shown::Still,
            Some(_) => Shown::Kept,
        };
        if let Some((k, graph, backbuffer)) = &self.cached
            && *k == key
        {
            return Ok((graph.clone(), *backbuffer));
        }
        if key.shown == Shown::Still {
            if self.shown() != Shown::Still {
                self.frames_stopped();
            }
            let (graph, backbuffer) = self.tail.still(target.extent, GamePass::Tail)?;
            self.extent = target.extent;
            self.cached = Some((key, graph.clone(), backbuffer));
            return Ok((graph, backbuffer));
        }
        if key.shown == Shown::Kept {
            unsafe { gpu.device.device_wait_idle() }?;
            self.tail.keep(&gpu, target.extent)?;
        }
        let declare_target = self.declare_target(target.extent, target.format);
        let settings = self.inputs.settings();
        let scene = self.scene.as_mut().context("no scene module")?;
        let result = scene.declare(
            &gpu,
            bindless,
            &declare_target,
            &settings,
            self.inputs.as_ref(),
            self.assets.as_mut(),
            &mut self.tail,
        );
        match result {
            Ok((graph, backbuffer)) => {
                self.extent = target.extent;
                self.cached = Some((key, graph.clone(), backbuffer));
                // The scene moves again (only now: a scene that does not
                // declare leaves the still graph, which shows the picture).
                if key.shown == Shown::Scene && self.picture.take().is_some() {
                    unsafe { gpu.device.device_wait_idle() }?;
                    self.tail.drop_kept(&gpu);
                }
                Ok((graph, backbuffer))
            }
            // The scene keeps its last good graph, as after a trap.
            Err(e) if self.cached.is_some() => {
                *self.status.lock().unwrap() = Some(format!("{e:#}"));
                let (_, graph, backbuffer) = self.cached.as_ref().unwrap();
                Ok((graph.clone(), *backbuffer))
            }
            Err(e) => Err(e),
        }
    }

    /// The swapchain's format or colour space changed (HDR on or off): only
    /// the tail depends on it. The module redeclares for the new format;
    /// its state, the engine's inputs and their handles stay.
    fn retarget(
        &mut self,
        gpu: &Arc<GpuDevice>,
        bindless: &mut Bindless,
        target: TargetInfo,
        frames_in_flight: usize,
    ) -> Result<bool> {
        if self.tail.output != Output::Present || self.scene.is_none() {
            // The registry lives on: give the module's and the tail's
            // handles back before their objects go.
            unsafe { gpu.device.device_wait_idle() }?;
            if let Some(scene) = self.scene.as_mut() {
                scene.destroy(gpu, bindless);
            }
            self.inputs.retire(bindless);
            self.tail.retire(bindless);
            self.destroy(gpu);
            self.create(gpu, bindless, target, frames_in_flight)?;
            return Ok(true);
        }
        self.tail.retire(bindless);
        self.tail.destroy(gpu);
        let encoding = target.target().encoding();
        self.tail.spec.encoding = encoding;
        self.tail.spec.gamut = self.display_gamut.unwrap_or_else(|| encoding.default_gamut());
        if !encoding.uses_display() {
            self.tail.spec.levels = crate::encode::DisplayLevels::FLAT;
        }
        self.follow_hdr();
        self.tail
            .create(gpu, bindless, target.format, frames_in_flight, self.has_ui())?;
        self.cached = None;
        // Presenting, the tail binds no externals: every layout stays.
        Ok(false)
    }

    fn hdr_metadata(&self) -> Option<(crate::encode::DisplayLevels, crate::colorspace::Gamut)> {
        let s = self.tail.spec;
        s.encoding.uses_display().then_some((s.levels, s.gamut))
    }

    fn internal_extent(&self, output: vk::Extent2D) -> vk::Extent2D {
        self.tail.internal_extent(output)
    }

    fn on_rebake(&mut self, indices: &BTreeMap<String, [Option<u32>; 3]>) -> Result<()> {
        // (A still graph's are not the module's: its next graph brings its
        // own.)
        if self.shown() != Shown::Still
            && let Some(scene) = self.scene.as_mut()
        {
            scene.set_graph_indices(indices.clone());
        }
        Ok(())
    }

    fn prepare_early(&mut self, early: Early) -> Result<()> {
        let wanted = match early {
            Early::Never => false,
            Early::NewTick => self.tick_pending(),
            Early::Always => true,
        };
        if self.early || !wanted || self.shown() == Shown::Still || !self.inputs.splits() || self.scene.is_none() {
            return Ok(());
        }
        // As `prepare` begins, less what a slot takes.
        self.run_step()?;
        let data = self.inputs.frame_data(self.extent)?;
        let data = self.sized(data);
        let scene = self.scene.as_mut().context("no scene module")?;
        scene.compute(data, self.inputs.as_ref())?;
        self.early = true;
        self.early_frames += 1;
        Ok(())
    }

    fn prepare(&mut self, bindless: &mut Bindless, slot: usize) -> Result<()> {
        let gpu = self.gpu.clone().context("prepare before create")?;
        match self.cached.as_ref().map(|(key, ..)| *key) {
            Some(Key {
                shown: Shown::Still, ..
            }) => {
                self.run_step()?;
                return self.tail.prepare(bindless, slot, self.extent);
            }
            // The frame prepared here is drawn: its picture is there for the
            // next.
            Some(key @ Key { shown: Shown::Kept, .. }) => {
                let key = Key {
                    shown: Shown::Scene,
                    ..key
                };
                self.picture = self.still.map(|n| (n, key));
            }
            _ => {}
        }
        if std::mem::take(&mut self.early) {
            // `prepare_early` ran the step and the module's frame: the
            // slot's part is left.
            self.inputs.write_slot(&gpu, bindless, slot)?;
            let scene = self.scene.as_mut().context("no scene module")?;
            scene.commit(&gpu, slot)?;
            self.tail.prepare(bindless, slot, self.extent)?;
            return Ok(());
        }
        // The client's input and UI first: the camera and the UI's state
        // are this frame's for the scene.
        self.run_step()?;
        // The engine side owns the clocks (time, dt): a readback steps them
        // by frames, a window by the wall clock.
        let data = self.inputs.prepare(&gpu, bindless, slot, self.extent)?;
        let data = self.sized(data);
        let scene = self.scene.as_mut().context("no scene module")?;
        scene.prepare(&gpu, slot, data, self.inputs.as_ref())?;
        self.tail.prepare(bindless, slot, self.extent)?;
        Ok(())
    }

    fn external(&self, resource: ResourceId, slot: usize) -> Option<Binding> {
        self.tail.external(resource).or_else(|| match self.shown() {
            Shown::Still => None,
            _ => self.scene.as_ref()?.external(resource, slot, self.inputs.as_ref()),
        })
    }

    fn recorder(&mut self) -> &mut dyn Recorder<GamePass> {
        self
    }

    /// The module's sounds fade out: with no frames nothing moves or ends
    /// them. Its next frame hears that they ended, and starts what it
    /// still wants (a hum after its retry wait).
    fn frames_stopped(&mut self) {
        if let Some(scene) = self.scene.as_mut() {
            scene.wasm().end_sounds();
        }
    }

    fn status(&self) -> String {
        self.status.lock().unwrap().clone().unwrap_or_default()
    }

    fn destroy(&mut self, gpu: &Arc<GpuDevice>) {
        // The registry is gone with the executor by now; the handles die
        // with it. Destroy the GPU objects only.
        if self.worker {
            let [ahead, own] = self.ticks_made();
            println!("ticks drawn: {ahead} made by the worker, {own} by the render thread");
        }
        if let Some(scene) = self.scene.as_mut() {
            scene.destroy_gpu(gpu);
        }
        self.assets.destroy(gpu);
        self.inputs.destroy(gpu);
        self.tail.destroy(gpu);
        self.cached = None;
    }
}

impl Recorder<GamePass> for SceneApp {
    fn record_uploads(&self, gpu: &GpuDevice, cmd: vk::CommandBuffer, slot: usize) {
        if self.shown() != Shown::Still {
            self.inputs.record_uploads(gpu, cmd, slot);
        }
    }

    fn skip(&self, pass: &GamePass) -> bool {
        match (pass, &self.scene) {
            (GamePass::Module(p), Some(s)) => s.skip(*p),
            _ => false,
        }
    }

    fn clear_color(&self, pass: &GamePass, resource: ResourceId) -> [f32; 4] {
        match (pass, &self.scene) {
            (GamePass::Module(p), Some(s)) => s.clear_value(*p, resource).unwrap_or([0.0; 4]),
            _ => [0.0, 0.0, 0.0, 1.0],
        }
    }

    fn clear_depth(&self, pass: &GamePass, resource: ResourceId) -> (f32, u32) {
        match (pass, &self.scene) {
            // Reverse-Z: the far plane is 0.
            (GamePass::Module(p), Some(s)) => s.clear_value(*p, resource).map_or((0.0, 0), |v| (v[0], v[1] as u32)),
            _ => (0.0, 0),
        }
    }

    fn record(&mut self, pass: &GamePass, ctx: &PassContext<'_>) -> Result<()> {
        match pass {
            GamePass::Module(p) => self.scene.as_ref().context("no scene module")?.record(*p, ctx),
            GamePass::Tail(t) => self.tail.record(*t, ctx),
        }
    }
}
