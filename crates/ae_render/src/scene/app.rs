//! [`SceneApp`]: a [`RenderApp`] that runs a game's scene module, its
//! engine inputs and the engine's tail.

use super::{AssetLoader, EngineInputs, GamePass, ModuleScene, Output, Tail, TailPass};
use crate::bindless::Bindless;
use crate::device::GpuDevice;
use crate::executor::{Binding, PassContext, Recorder};
use crate::module::DeclareTarget;
use crate::thread::{RenderApp, TargetInfo};
use ae_framegraph::{FrameGraph, ResourceId};
use ae_render_abi::module::FrameData;
use anyhow::{Context as _, Result};
use ash::vk;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// The engine's side of a scene: its inputs, what it tells the module to
/// declare for, and each frame's data.
pub trait EngineSide: EngineInputs + Send {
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

    /// Refresh a slot's inputs and return the frame's data (the size is
    /// filled in by the app).
    fn prepare(&mut self, gpu: &Arc<GpuDevice>, bindless: &mut Bindless, slot: usize) -> Result<FrameData>;

    /// Release the inputs' GPU objects (device idle; the registry's handles
    /// die with it).
    fn destroy(&mut self, _gpu: &GpuDevice) {}
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Key {
    extent: vk::Extent2D,
    format: vk::Format,
    revision: u64,
    generation: u64,
}

pub struct SceneApp {
    engine: wasmtime::Engine,
    wasm: Vec<u8>,
    scene: Option<ModuleScene>,
    pub tail: Tail,
    pub inputs: Box<dyn EngineSide>,
    pub assets: Box<dyn AssetLoader + Send>,
    ui: Option<ae_ui::Feed>,
    gpu: Option<Arc<GpuDevice>>,
    cached: Option<(Key, FrameGraph<GamePass>, Option<ResourceId>)>,
    extent: vk::Extent2D,
    generation: u64,
    /// A new module's bytes, taken at the next declare.
    pub reload: Arc<Mutex<Option<Vec<u8>>>>,
    /// The last error the module caused (it keeps its last good graph).
    pub status: Arc<Mutex<Option<String>>>,
    started: Instant,
    last: Option<Instant>,
    frames: u64,
}

impl SceneApp {
    pub fn new(wasm: Vec<u8>, tail: Tail, inputs: Box<dyn EngineSide>, assets: Box<dyn AssetLoader + Send>) -> Self {
        Self {
            engine: crate::module::engine(),
            wasm,
            scene: None,
            tail,
            inputs,
            assets,
            ui: None,
            gpu: None,
            cached: None,
            extent: vk::Extent2D::default(),
            generation: 0,
            reload: Arc::new(Mutex::new(None)),
            status: Arc::new(Mutex::new(None)),
            started: Instant::now(),
            last: None,
            frames: 0,
        }
    }

    /// Composite the latest RmlUi snapshot before present or readback.
    pub fn with_ui(mut self, feed: ae_ui::Feed) -> Self {
        self.ui = Some(feed);
        self
    }

    /// The last frame read back (offscreen).
    pub fn readback(&mut self) -> Option<Vec<u8>> {
        self.tail.readback()
    }

    fn target(&self, extent: vk::Extent2D, format: vk::Format) -> DeclareTarget {
        let s = self.tail.spec;
        let mut flags = self.inputs.flags();
        if self.tail.output == Output::Readback {
            flags |= ae_render_abi::module::DECLARE_READBACK;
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
        self.gpu = Some(gpu.clone());
        let format = match self.tail.output {
            Output::Present => target.format,
            Output::Readback => self.tail.spec.encoding.readback_format(),
        };
        self.tail
            .create(gpu, bindless, format, frames_in_flight, self.ui.clone())?;
        if self.tail.output == Output::Readback {
            self.tail.create_offscreen(gpu, target.extent)?;
        }
        self.inputs.create(gpu, bindless, frames_in_flight)?;
        if self.scene.is_none() {
            self.scene = Some(ModuleScene::load(&self.engine, &self.wasm).context("the scene module")?);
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
        if let Some(bytes) = self.reload.lock().unwrap().take() {
            unsafe { gpu.device.device_wait_idle() }?;
            match ModuleScene::load(&self.engine, &bytes) {
                Ok(scene) => {
                    if let Some(mut old) = self.scene.replace(scene) {
                        old.destroy(&gpu, bindless);
                    }
                    self.wasm = bytes;
                    self.generation += 1;
                }
                Err(e) => *self.status.lock().unwrap() = Some(format!("{e:#}")),
            }
        }
        if self.tail.output == Output::Readback && self.tail.offscreen_extent() != Some(target.extent) {
            unsafe { gpu.device.device_wait_idle() }?;
            self.tail.create_offscreen(&gpu, target.extent)?;
        }
        let key = Key {
            extent: target.extent,
            format: target.format,
            revision: self.inputs.revision(),
            generation: self.generation,
        };
        if let Some((k, graph, backbuffer)) = &self.cached
            && *k == key
        {
            return Ok((graph.clone(), *backbuffer));
        }
        let declare_target = self.target(target.extent, target.format);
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

    fn on_rebake(&mut self, indices: &BTreeMap<String, [Option<u32>; 3]>) -> Result<()> {
        if let Some(scene) = self.scene.as_mut() {
            scene.set_graph_indices(indices.clone());
        }
        Ok(())
    }

    fn prepare(&mut self, bindless: &mut Bindless, slot: usize) -> Result<()> {
        let gpu = self.gpu.clone().context("prepare before create")?;
        let now = Instant::now();
        let mut data = self.inputs.prepare(&gpu, bindless, slot)?;
        data.width = self.extent.width;
        data.height = self.extent.height;
        data.frame = self.frames;
        if data.time == 0.0 {
            data.time = now.duration_since(self.started).as_secs_f32();
        }
        if data.dt == 0.0 {
            data.dt = self.last.map_or(0.0, |l| now.duration_since(l).as_secs_f32());
        }
        self.last = Some(now);
        self.frames += 1;
        let scene = self.scene.as_mut().context("no scene module")?;
        scene.prepare(&gpu, slot, data, self.inputs.as_ref())?;
        self.tail.prepare(bindless, slot, self.extent)?;
        Ok(())
    }

    fn external(&self, resource: ResourceId, slot: usize) -> Option<Binding> {
        self.tail
            .external(resource)
            .or_else(|| self.scene.as_ref()?.external(resource, slot, self.inputs.as_ref()))
    }

    fn recorder(&mut self) -> &mut dyn Recorder<GamePass> {
        self
    }

    fn status(&self) -> String {
        self.status.lock().unwrap().clone().unwrap_or_default()
    }

    fn destroy(&mut self, gpu: &Arc<GpuDevice>) {
        // The registry is gone with the executor by now; the handles die
        // with it. Destroy the GPU objects only.
        if let Some(scene) = self.scene.as_mut() {
            scene.destroy_gpu(gpu);
        }
        self.inputs.destroy(gpu);
        self.tail.destroy(gpu);
        self.cached = None;
    }
}

impl Recorder<GamePass> for SceneApp {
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

impl SceneApp {
    /// The tail's pass kinds, for tools.
    pub fn is_tail(pass: &GamePass) -> Option<TailPass> {
        match pass {
            GamePass::Tail(t) => Some(*t),
            GamePass::Module(_) => None,
        }
    }
}
