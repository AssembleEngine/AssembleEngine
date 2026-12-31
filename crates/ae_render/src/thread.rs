//! The GPU render thread (§3.6, §4.1): the only owner of the device,
//! swapchain, frame graph executor and queue while it runs. The main thread
//! keeps SDL (the window and the event pump), holds the instance, creates the
//! surface, and forwards resize/minimize/close as messages; it never touches
//! the swapchain. A window's render threads follow one another (the start
//! menu's, each match's) and hand the device on through [`WindowGpu`].
//!
//! A `RenderApp` supplies what to draw: per frame it declares the graph
//! (unchanged declarations do not rebake), fills its per-slot data after the
//! slot's fence was waited, binds its external resources and records its
//! passes. The thread never waits on a simulation or presentation lock.

use crate::device::{GpuDevice, GpuInstance};
use crate::executor::{Binding, Executor, ExecutorConfig, ExecutorStats, ImageBinding, Recorder};
use crate::profile::{ProfileLevel, ProfileSummary, ProfileWindow};
use crate::swapchain::{Acquired, HdrRequest, PresentPolicy, Swapchain, SwapchainOptions, TargetFormat, color_range};
use crate::window::{SdlWindow, SurfaceSource, WindowEvents};
use ae_framegraph::{FrameGraph, ResourceId};
use anyhow::{Context as _, Result};
use ash::vk;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// The render target of the current topology: its size, the backbuffer's
/// format and the colour space it stores (the pair drives the encoding and
/// the graph redeclare; M13 stage 5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetInfo {
    pub extent: vk::Extent2D,
    pub format: vk::Format,
    pub color_space: vk::ColorSpaceKHR,
}

impl TargetInfo {
    /// The pair a swapchain target stores.
    pub fn target(self) -> TargetFormat {
        TargetFormat {
            format: self.format,
            color_space: self.color_space,
        }
    }
}

pub trait RenderApp: Send + 'static {
    type Pass: Send + Sync + 'static;

    /// (Re)create format-dependent GPU objects (pipelines). Called once and
    /// whenever the swapchain's (format, colour space) pair changes. The
    /// registry is the executor's global set; register sampled images and
    /// samplers here (the device is idle and no frame has begun).
    fn create(
        &mut self,
        gpu: &Arc<GpuDevice>,
        bindless: &mut crate::bindless::Bindless,
        target: TargetInfo,
        frames_in_flight: usize,
    ) -> Result<()>;

    /// The swapchain's (format, colour space) pair changed after the first
    /// `create` (device idle). Returns whether objects the app binds as
    /// externals were replaced: the executor then forgets their layouts.
    /// The default destroys and creates everything; an app that keeps its
    /// format-independent objects (state that builds up over frames)
    /// rebuilds only the rest and returns `false`.
    fn retarget(
        &mut self,
        gpu: &Arc<GpuDevice>,
        bindless: &mut crate::bindless::Bindless,
        target: TargetInfo,
        frames_in_flight: usize,
    ) -> Result<bool> {
        self.destroy(gpu);
        self.create(gpu, bindless, target, frames_in_flight)?;
        Ok(true)
    }

    /// The HDR metadata the swapchain should carry after a recreate (the
    /// levels and the output gamut); `None` for an SDR output.
    fn hdr_metadata(&self) -> Option<(crate::encode::DisplayLevels, crate::colorspace::Gamut)> {
        None
    }

    /// The size the app renders at for an output of `output`, before it
    /// scales the picture to the output's.
    fn internal_extent(&self, output: vk::Extent2D) -> vk::Extent2D {
        output
    }

    /// Declarations for this frame plus the backbuffer resource (`None`
    /// for offscreen-only graphs). Equal declarations keep the baked plan.
    /// The registry is here because a declaration may build a program's
    /// global-set handles (M15 F).
    fn declare(
        &mut self,
        target: TargetInfo,
        bindless: &mut crate::bindless::Bindless,
    ) -> Result<(FrameGraph<Self::Pass>, Option<ResourceId>)>;

    /// The plan was rebaked (physical resources replaced; device idle).
    /// `indices` are the graph's own resources' bindless indices by name
    /// (`[sampled, storage image, storage buffer]`).
    fn on_rebake(&mut self, _indices: &std::collections::BTreeMap<String, [Option<u32>; 3]>) -> Result<()> {
        Ok(())
    }

    /// The previous frame's executor statistics (CPU phases), before
    /// `prepare`. Used for budget rules.
    fn frame_stats(&mut self, _stats: &ExecutorStats) {}

    /// The frame's work that needs no slot, before the wait for one
    /// ([`GpuRenderConfig::early`]; a window's frames only, its image
    /// already acquired, so `prepare` follows). An app that does some
    /// leaves `prepare` the rest. Called again while the frame waits: the
    /// work is done once a frame.
    fn prepare_early(&mut self, _early: Early) -> Result<()> {
        Ok(())
    }

    /// Fill per-slot data (staging, instance data). `slot`'s previous
    /// submission has completed and its global set is idle: handles
    /// registered here, and slotted updates for `slot`, are flushed at the
    /// top of `Executor::execute`, before anything records, so they are
    /// usable in this frame.
    fn prepare(&mut self, bindless: &mut crate::bindless::Bindless, slot: usize) -> Result<()>;

    /// Bind an app-owned external resource for `slot`.
    fn external(&self, resource: ResourceId, slot: usize) -> Option<Binding>;

    fn recorder(&mut self) -> &mut dyn Recorder<Self::Pass>;

    /// The frames stop (the window minimized or of no size, or the
    /// swapchain cannot be made) until further notice: called once as they
    /// stop. A module's sounds would play on unmoved: the scene fades them
    /// out.
    fn frames_stopped(&mut self) {}

    /// One status line for the `[render]` report.
    fn status(&self) -> String {
        String::new()
    }

    /// Release GPU objects (device still alive, idle).
    fn destroy(&mut self, gpu: &Arc<GpuDevice>);
}

/// The window's HDR state as the main thread sees it (SDL owns it).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HdrControl {
    pub request: HdrRequest,
    /// SDL reports the window's display HDR-capable.
    pub capable: bool,
    /// SDL's headroom above SDR white, for the app's level defaults.
    pub headroom: f32,
}

impl Default for HdrControl {
    fn default() -> Self {
        Self {
            request: HdrRequest::Off,
            capable: false,
            headroom: 1.0,
        }
    }
}

/// Which frames do their slot-free work ([`RenderApp::prepare_early`])
/// before the wait for a frame slot. The wait is for the GPU to finish the
/// frame `frames_in_flight` before; work done first overlaps it, so the GPU
/// is given the next frame sooner, and the frame shows a state older by
/// what is left of the wait after the work.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Early {
    /// None: the wait, then all of `prepare`.
    Never,
    /// Those that find a new sim tick (the app's word for it), before the
    /// wait or during it: their work is long, so little of the wait is
    /// left after it.
    #[default]
    NewTick,
    Always,
}

impl Early {
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "never" => Self::Never,
            "tick" => Self::NewTick,
            "always" => Self::Always,
            _ => return None,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct GpuRenderConfig {
    pub frames_in_flight: usize,
    pub early: Early,
    pub present: PresentPolicy,
    /// Cap on frames per second (0 = present-paced only).
    pub max_fps: u32,
    /// Start with GPU profiling on ([`ProfileLevel::Draws`]);
    /// [`GpuRenderThread::set_profile`] turns it on and off.
    pub profile: bool,
    pub verbose: bool,
    /// `ExecutorConfig::record_threads`.
    pub record_threads: usize,
    /// The swapchain's encoding request and the window's HDR state.
    pub hdr: HdrControl,
}

#[derive(Clone, Debug, Default)]
pub struct GpuRenderStats {
    pub frames: u64,
    pub skipped_minimized: u64,
    pub swapchain_recreates: u64,
    /// Frames skipped because no swapchain image arrived in time.
    pub acquire_timeouts: u64,
    pub executor: ExecutorStats,
    pub app_status: String,
    pub device: String,
    pub present_mode: String,
    /// The output the swapchain carries: the encoding, and in HDR the
    /// levels the frame is encoded at (signal nits), e.g.
    /// `HDR10 (PQ), white 203, peak 361 nits`.
    pub output: String,
    /// The output's encoding alone: `SDR`, `HDR10 (PQ)` or `scRGB`.
    pub encoding: &'static str,
    /// The validation layer is on (the counts below mean nothing otherwise).
    pub validation: bool,
    pub validation_errors: u64,
    pub validation_warnings: u64,
    pub error: Option<String>,
    pub acquire_ms: f32,
    pub present_ms: f32,
    /// The swapchain's extent.
    pub extent: [u32; 2],
    /// GPU profiling is on.
    pub profiling: bool,
    /// While profiling: the last 2 s of frames ([`ProfileWindow`]), as of
    /// the last report; `None` until a profiled frame was read back.
    pub profile: Option<ProfileSummary>,
}

#[derive(Default)]
struct Control {
    presented: AtomicU64,
    stop: AtomicBool,
    resize: Mutex<Option<(u32, u32)>>,
    /// A new present policy (vsync on/off) to apply.
    present: Mutex<Option<PresentPolicy>>,
    minimized: AtomicBool,
    /// A new HDR state (toggle, SDL event, display change).
    hdr: Mutex<Option<HdrControl>>,
    /// GPU profiling wanted (per pass and per draw).
    profile: AtomicBool,
    /// The render thread leaked its GPU objects after a hang; the surface
    /// must not be destroyed under the leaked swapchain.
    leaked: AtomicBool,
}

/// A window's Vulkan: the instance, and the one device that the window's
/// render threads use in turn.
///
/// The device is kept because destroying one can be very slow: with NVIDIA
/// 620.85.02 (Wayland and X11), `vkDestroyDevice` of the second device that
/// presented to a fullscreen window spun for 12 to 16 s, and leaving, loading
/// and quitting a match each waited for it. The first device's took under
/// 0.3 s.
///
/// A render thread takes the device out and puts it back only when it ended
/// well. After an error, a lost device, a hang or a panic the next thread
/// makes a new one (a second device, so that slow end can come back then).
pub struct WindowGpu {
    pub instance: Arc<GpuInstance>,
    device: Mutex<Option<Arc<GpuDevice>>>,
}

impl WindowGpu {
    pub fn new(instance: GpuInstance) -> Self {
        Self {
            instance: Arc::new(instance),
            device: Mutex::new(None),
        }
    }

    fn kept(&self) -> std::sync::MutexGuard<'_, Option<Arc<GpuDevice>>> {
        self.device.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// The kept device if it presents to `surface`, else a new one.
    fn take(&self, surface: Option<vk::SurfaceKHR>) -> Result<Arc<GpuDevice>> {
        let kept = self.kept().take();
        match kept.filter(|gpu| surface.is_none_or(|surface| gpu.presents_to(surface))) {
            Some(gpu) => Ok(gpu),
            None => Ok(Arc::new(GpuDevice::new(self.instance.clone(), surface)?)),
        }
    }

    /// Keep `gpu`, whose objects are all destroyed, for the next render
    /// thread. A lost device is not kept.
    fn put_back(&self, gpu: Arc<GpuDevice>) {
        if !gpu.is_idle() {
            return;
        }
        // Memory left behind would add up from match to match.
        let (count, bytes) = gpu.allocated();
        if count > 0 {
            eprintln!(
                "[render] {count} GPU allocations ({:.1} MB) outlived their render thread",
                bytes as f64 / 1e6
            );
        }
        *self.kept() = Some(gpu);
    }

    /// Destroy the kept device. The validation layer reports what was not
    /// destroyed before it, so read the instance's counters after this.
    pub fn close(&self) {
        if let Some(gpu) = self.kept().take() {
            crate::startup::phase("end: Vulkan device gone", || drop(gpu));
        }
    }
}

pub struct GpuRenderThread {
    control: Arc<Control>,
    stats: Arc<Mutex<GpuRenderStats>>,
    join: Option<std::thread::JoinHandle<()>>,
    gpu: Arc<WindowGpu>,
    surface: vk::SurfaceKHR,
}

impl GpuRenderThread {
    /// Create the surface here (main thread), then start the render thread
    /// with `app`. `gpu` is the window's, its instance made with the window's
    /// [`SurfaceSource::instance_extensions`]; the window's last render
    /// thread has stopped.
    pub fn start<A: RenderApp>(
        gpu: Arc<WindowGpu>,
        window: &SdlWindow,
        app: A,
        config: GpuRenderConfig,
    ) -> Result<Self> {
        let surface = window.create_surface(&gpu.instance.entry, &gpu.instance.instance)?;
        let control = Arc::new(Control::default());
        control.profile.store(config.profile, Ordering::Release);
        let stats = Arc::new(Mutex::new(GpuRenderStats::default()));
        let size = window.pixel_size();
        let thread_gpu = gpu.clone();
        let thread_control = control.clone();
        let thread_stats = stats.clone();
        let join = std::thread::Builder::new()
            .name("gpu-render".into())
            .spawn(move || {
                ae_threads::place(ae_threads::Role::Render);
                let result = render_main(&thread_gpu, surface, size, app, config, &thread_control, &thread_stats);
                if let Err(err) = result {
                    eprintln!("[render] GPU render thread failed: {err:#}");
                    if let Ok(mut stats) = thread_stats.lock() {
                        stats.error = Some(format!("{err:#}"));
                    }
                }
            })
            .context("spawning the render thread")?;
        Ok(Self {
            control,
            stats,
            join: Some(join),
            gpu,
            surface,
        })
    }

    /// Forward window events (main thread).
    pub fn handle_events(&self, events: &WindowEvents) {
        if let Some(size) = events.resized
            && let Ok(mut pending) = self.control.resize.lock()
        {
            *pending = Some(size);
        }
        if events.restored {
            self.control.minimized.store(false, Ordering::Release);
        } else if events.minimized {
            self.control.minimized.store(true, Ordering::Release);
        }
    }

    /// Ask the render thread to recreate the swapchain for a new HDR state
    /// (a toggle key, `SDL_EVENT_WINDOW_HDR_STATE_CHANGED`, or a display
    /// change).
    pub fn set_hdr(&self, hdr: HdrControl) {
        if let Ok(mut pending) = self.control.hdr.lock() {
            *pending = Some(hdr);
        }
    }

    /// Ask the render thread for a present policy; the swapchain is
    /// recreated at the next frame. `Fifo` is vsync, `Mailbox` is uncapped.
    pub fn set_present(&self, policy: PresentPolicy) {
        if let Ok(mut pending) = self.control.present.lock() {
            *pending = Some(policy);
        }
    }

    /// Turn GPU profiling on (per pass and per draw,
    /// [`ProfileLevel::Draws`]) or off (no query pools, no queries) from the
    /// next frame. Either way the window of frames starts over.
    pub fn set_profile(&self, on: bool) {
        self.control.profile.store(on, Ordering::Release);
    }

    pub fn running(&self) -> bool {
        self.join.as_ref().is_some_and(|join| !join.is_finished())
    }

    /// Live presentation count for sampling over a caller's own interval.
    /// The full stats snapshot is only published every quarter second.
    pub fn presented_frames(&self) -> u64 {
        self.control.presented.load(Ordering::Relaxed)
    }

    pub fn stats(&self) -> GpuRenderStats {
        let mut stats = self.stats.lock().map(|stats| stats.clone()).unwrap_or_default();
        let instance = &self.gpu.instance;
        stats.validation = instance.validation;
        stats.validation_errors = instance.counters.errors();
        stats.validation_warnings = instance.counters.warnings();
        stats
    }

    /// Stop and join the render thread, then destroy the surface. Idempotent.
    pub fn stop(&mut self) -> GpuRenderStats {
        self.control.stop.store(true, Ordering::Release);
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
        if self.surface != vk::SurfaceKHR::null() && !self.control.leaked.load(Ordering::Acquire) {
            self.gpu.instance.destroy_surface(self.surface);
            self.surface = vk::SurfaceKHR::null();
        }
        self.stats()
    }
}

impl Drop for GpuRenderThread {
    fn drop(&mut self) {
        self.stop();
    }
}

fn render_main<A: RenderApp>(
    window_gpu: &WindowGpu,
    surface: vk::SurfaceKHR,
    initial_size: (u32, u32),
    mut app: A,
    config: GpuRenderConfig,
    control: &Control,
    shared: &Mutex<GpuRenderStats>,
) -> Result<()> {
    let since = Instant::now();
    let gpu = window_gpu.take(Some(surface))?;
    crate::startup::log("Vulkan device", since);
    let since = Instant::now();
    let mut hdr = config.hdr;
    let mut swapchain = Swapchain::new(
        &gpu,
        surface,
        initial_size,
        SwapchainOptions {
            present: config.present,
            hdr: hdr.request,
            frames_in_flight: config.frames_in_flight,
            early: config.early != Early::Never,
        },
    )?;
    crate::startup::log("swapchain", since);
    let mut executor: Executor<A::Pass> = Executor::new(
        gpu.clone(),
        ExecutorConfig {
            frames_in_flight: config.frames_in_flight,
            profile: false,
            record_threads: config.record_threads,
            ..ExecutorConfig::default()
        },
    )?;
    // The image-available semaphores of frames with early work: one more
    // than the frames in flight, taken in turn, so one comes round again
    // only after the frame that waited on it has completed (the frame
    // before the taker waited for that one's fence).
    let mut acquired = Vec::new();
    if config.early != Early::Never {
        for _ in 0..=config.frames_in_flight {
            acquired.push(unsafe { gpu.device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }?);
        }
    }
    let mut profiling = false;
    let mut window = ProfileWindow::default();
    let mut target = TargetInfo {
        extent: swapchain.extent,
        format: swapchain.format.format,
        color_space: swapchain.format.color_space,
    };
    crate::startup::phase("app created", || {
        app.create(&gpu, executor.bindless_mut(), target, config.frames_in_flight)
    })?;
    if let Some((levels, gamut)) = app.hdr_metadata() {
        swapchain.set_hdr_metadata(&gpu, levels, gamut)?;
    }
    let mut stats = GpuRenderStats {
        device: gpu.device_name.clone(),
        present_mode: format!("{:?}", swapchain.present_mode),
        output: output_label(target, app.hdr_metadata()),
        encoding: target.target().encoding().label(),
        extent: [swapchain.extent.width, swapchain.extent.height],
        ..GpuRenderStats::default()
    };
    if config.verbose {
        println!(
            "[render] GPU: {} | swapchain {} {}x{} {:?} | {} frames in flight | validation {} | checkpoints {}",
            gpu.device_name,
            swapchain.target().describe(),
            swapchain.extent.width,
            swapchain.extent.height,
            swapchain.present_mode,
            config.frames_in_flight,
            gpu.instance.validation,
            gpu.checkpoints.is_some(),
        );
    }
    let mut dirty = false;
    let mut metadata_pending = false;
    let mut size = initial_size;
    let min_frame = (config.max_fps > 0).then(|| Duration::from_secs_f64(1.0 / config.max_fps as f64));
    let mut last_frame = Instant::now();
    // The frames stopped (`RenderApp::frames_stopped` called) and have not
    // started again.
    let mut stopped = false;
    let mut last_report = Instant::now();
    // The output and internal sizes logged last.
    let mut logged = None;
    let trace = std::env::var("AE_RENDER_TRACE").is_ok_and(|raw| raw.trim() == "1");
    let result = (|| -> Result<()> {
        while !control.stop.load(Ordering::Acquire) {
            if let Some(new_size) = control.resize.lock().ok().and_then(|mut pending| pending.take()) {
                size = new_size;
                dirty = true;
            }
            if let Some(policy) = control.present.lock().ok().and_then(|mut pending| pending.take())
                && swapchain.policy() != policy
            {
                swapchain.set_policy(policy);
                dirty = true;
            }
            if let Some(next) = control.hdr.lock().ok().and_then(|mut pending| pending.take()) {
                // An HDR state change always recreates (the compositor's
                // description changed, even if SDL's numbers look the same).
                println!(
                    "[render] HDR state: --hdr {} | SDL HDR {} | headroom {:.3}x",
                    next.request.label(),
                    if next.capable { "capable" } else { "off" },
                    next.headroom
                );
                hdr = next;
                dirty = true;
            }
            if control.minimized.load(Ordering::Acquire) || size.0 == 0 || size.1 == 0 {
                stats.skipped_minimized += 1;
                if !stopped {
                    stopped = true;
                    app.frames_stopped();
                }
                std::thread::sleep(Duration::from_millis(16));
                continue;
            }
            if dirty || !swapchain.ready() {
                swapchain.set_options(SwapchainOptions {
                    present: swapchain.policy(),
                    hdr: hdr.request,
                    frames_in_flight: config.frames_in_flight,
                    early: config.early != Early::Never,
                });
                if !swapchain.recreate(&gpu, size)? {
                    if !stopped {
                        stopped = true;
                        app.frames_stopped();
                    }
                    std::thread::sleep(Duration::from_millis(16));
                    continue;
                }
                stats.swapchain_recreates += 1;
                stats.present_mode = format!("{:?}", swapchain.present_mode);
                stats.extent = [swapchain.extent.width, swapchain.extent.height];
                dirty = false;
                let next = TargetInfo {
                    extent: swapchain.extent,
                    format: swapchain.format.format,
                    color_space: swapchain.format.color_space,
                };
                let pair_changed = next.target() != target.target();
                target = next;
                if pair_changed {
                    // The pair (format, colour space) drives the encoding and
                    // the graph: rebuild the app's target-dependent objects.
                    // A resize only moves the extent (the graph redeclares).
                    // When the app replaced what it binds (the recreate
                    // waited for the device), no external image keeps the
                    // old one's layout under its reused identity.
                    if app.retarget(&gpu, executor.bindless_mut(), target, config.frames_in_flight)? {
                        executor.forget_external_states();
                    }
                }
                metadata_pending = true;
            }
            if let Some(min_frame) = min_frame {
                let elapsed = last_frame.elapsed();
                if elapsed < min_frame {
                    std::thread::sleep(min_frame - elapsed);
                }
            }
            last_frame = Instant::now();
            stopped = false;
            let sizes = (target.extent, app.internal_extent(target.extent));
            if logged != Some(sizes) {
                logged = Some(sizes);
                println!("[render] {}", sizes_line(sizes.0, sizes.1));
            }

            let wanted = control.profile.load(Ordering::Acquire);
            if wanted != profiling {
                executor.set_profile(if wanted { ProfileLevel::Draws } else { ProfileLevel::Off })?;
                profiling = wanted;
                stats.profiling = wanted;
                stats.profile = None;
                window.reset();
            }
            // The first frame's steps are startup phases.
            let first = stats.frames == 0 && crate::startup::on();
            let mark = |what: &str, since: Instant| {
                if first {
                    crate::startup::log(what, since);
                }
            };
            let since = Instant::now();
            let made = crate::startup::pipelines();
            let (graph, backbuffer) = app.declare(target, executor.bindless_mut())?;
            if first {
                let now = crate::startup::pipelines();
                let what = format!(
                    "first frame: declare ({} pipelines in {:.0} ms)",
                    now.0 - made.0,
                    now.1 - made.1
                );
                crate::startup::log(&what, since);
            }
            let since = Instant::now();
            if executor.set_graph(graph)? {
                window.reset();
                app.on_rebake(&executor.graph_indices())?;
                if trace {
                    dump_plan(&executor, &[], true);
                }
            }
            mark("first frame: graph baked", since);
            // With early work the image comes first: once the app has run
            // its frame the frame is drawn, as nothing after can give it up.
            // The slot's semaphore may still be waited on then, so these
            // frames take theirs from a ring (`acquired`).
            let early = config.early != Early::Never;
            let token = if early { None } else { Some(executor.begin_frame()?) };
            let available = match token {
                Some(token) => executor.image_available(token),
                None => acquired[stats.frames as usize % acquired.len()],
            };
            let acquire_started = Instant::now();
            let (image, suboptimal) = match swapchain.acquire(available)? {
                Acquired::Image { index, suboptimal } => (index, suboptimal),
                Acquired::OutOfDate => {
                    dirty = true;
                    continue;
                }
                Acquired::TimedOut => {
                    stats.acquire_timeouts += 1;
                    if token.is_none() {
                        // No image while frames are in flight: the slot's
                        // wait is where a hung GPU is found.
                        executor.begin_frame()?;
                    }
                    continue;
                }
            };
            stats.acquire_ms = acquire_started.elapsed().as_secs_f32() * 1000.0;
            dirty |= suboptimal;
            let token = match token {
                Some(token) => token,
                None => {
                    app.prepare_early(config.early)?;
                    // A tick that comes during the wait starts its work
                    // then, not after it. Bounded: a hung GPU is
                    // `begin_frame`'s to report.
                    let waiting = Instant::now();
                    while config.early == Early::NewTick
                        && waiting.elapsed() < EARLY_WAIT
                        && !executor.slot_free(EARLY_STEP)?
                    {
                        app.prepare_early(config.early)?;
                    }
                    executor.begin_frame()?
                }
            };
            app.frame_stats(&stats.executor);
            let since = Instant::now();
            app.prepare(executor.bindless_mut(), token.slot)?;
            mark("first frame: prepare", since);
            if metadata_pending {
                if let Some((levels, gamut)) = app.hdr_metadata() {
                    swapchain.set_hdr_metadata(&gpu, levels, gamut)?;
                }
                stats.output = output_label(target, app.hdr_metadata());
                stats.encoding = target.target().encoding().label();
                metadata_pending = false;
            }
            let resources = executor.graph().resources.len();
            let back = Binding::Image(ImageBinding {
                initial: vk::ImageLayout::UNDEFINED,
                image: swapchain.images[image as usize],
                view: swapchain.views[image as usize],
                format: target.format,
                extent: swapchain.extent,
                range: color_range(),
                identity: (swapchain.generation << 32) | image as u64,
                sampled: None,
                storage: None,
            });
            let externals: Vec<Option<Binding>> = (0..resources as u32)
                .map(|index| {
                    let resource = ResourceId(index);
                    if Some(resource) == backbuffer {
                        Some(back)
                    } else {
                        app.external(resource, token.slot)
                    }
                })
                .collect();
            let since = Instant::now();
            executor.execute(
                token,
                app.recorder(),
                &|resource| externals.get(resource.index()).copied().flatten(),
                &[(available, vk::PipelineStageFlags2::ALL_COMMANDS)],
                &[swapchain.render_finished[image as usize]],
            )?;
            mark("first frame: execute", since);
            let present_started = Instant::now();
            if !swapchain.present(gpu.queue, image)? {
                dirty = true;
            }
            mark("first frame: present", present_started);
            stats.present_ms = present_started.elapsed().as_secs_f32() * 1000.0;
            if stats.frames == 0 {
                crate::device::evict_pipeline_files();
            }
            stats.frames += 1;
            control.presented.store(stats.frames, Ordering::Relaxed);
            if profiling {
                let now = Instant::now();
                for frame in executor.take_gpu_detail() {
                    window.push(now, frame);
                }
            }
            stats.executor = executor.stats();
            if last_report.elapsed() >= Duration::from_millis(250) {
                if profiling {
                    stats.profile = window.summary(&stats.executor.pass_names).map(|mut summary| {
                        summary.queries = stats.executor.profile_queries;
                        summary.unmeasured = stats.executor.profile_unmeasured;
                        summary
                    });
                }
                stats.app_status = app.status();
                stats.validation_errors = gpu.instance.counters.errors();
                stats.validation_warnings = gpu.instance.counters.warnings();
                if let Ok(mut shared) = shared.lock() {
                    *shared = stats.clone();
                }
                last_report = Instant::now();
            }
        }
        Ok(())
    })();
    // A device loss names the passes in flight (checkpoints), while the
    // device and the executor's bake are still here.
    if let Err(err) = &result
        && crate::device::is_device_lost(err)
        && let Some(report) = executor.checkpoint_report()
    {
        eprintln!("[render] device lost; checkpoints: {report}");
    }
    let since = Instant::now();
    gpu.wait_idle();
    crate::startup::log("end: GPU idle", since);
    stats.executor = executor.stats();
    if trace {
        dump_plan(&executor, &stats.executor.pass_gpu_ms, false);
    }
    stats.app_status = app.status();
    if let Ok(mut shared) = shared.lock() {
        let error = shared.error.take();
        *shared = stats;
        shared.error = error;
    }
    if gpu.is_hung() {
        // The GPU may still be using these objects and no wait is bounded:
        // leak them (and the surface, see `stop`) so the thread can exit.
        control.leaked.store(true, Ordering::Release);
        std::mem::forget(executor);
        std::mem::forget(app);
        std::mem::forget(swapchain);
        std::mem::forget(gpu);
        return result;
    }
    let since = Instant::now();
    drop(executor);
    crate::startup::log("end: executor gone", since);
    crate::startup::phase("end: scene's GPU objects gone", || app.destroy(&gpu));
    let since = Instant::now();
    for semaphore in acquired {
        unsafe { gpu.device.destroy_semaphore(semaphore, None) };
    }
    swapchain.destroy(&gpu);
    crate::startup::log("end: swapchain gone", since);
    crate::startup::phase("end: app gone", || drop(app));
    match &result {
        Ok(()) => window_gpu.put_back(gpu),
        Err(_) => crate::startup::phase("end: Vulkan device gone", || drop(gpu)),
    }
    result
}

/// The output's size and the size the scene renders at, for the log.
fn sizes_line(output: vk::Extent2D, internal: vk::Extent2D) -> String {
    let scale = if internal == output {
        "native".to_owned()
    } else {
        let scale = f64::from(internal.width) / f64::from(output.width.max(1));
        let how = if scale < 1.0 { "upscaled" } else { "downscaled" };
        format!("{scale:.2}x, {how}")
    };
    format!(
        "output {}x{}, internal {}x{} ({scale})",
        output.width, output.height, internal.width, internal.height
    )
}

/// [`GpuRenderStats::output`] for `target` and the app's HDR metadata.
fn output_label(
    target: TargetInfo,
    metadata: Option<(crate::encode::DisplayLevels, crate::colorspace::Gamut)>,
) -> String {
    let encoding = target.target().encoding().label();
    match metadata {
        Some((levels, _)) => format!(
            "{encoding}, white {:.0}, peak {:.0} nits",
            levels.paper_white, levels.peak
        ),
        None => encoding.into(),
    }
}

/// Drives an app offscreen in steps, keeping one executor (so rebakes
/// across steps are counted and only happen when the topology changes).
pub struct Headless<P> {
    gpu: Arc<GpuDevice>,
    executor: Executor<P>,
    target: TargetInfo,
    last: Option<crate::executor::FrameToken>,
    /// Which frames run [`RenderApp::prepare_early`] before their slot's
    /// wait, as a window's do (never, unless a test says).
    pub early: Early,
}

impl<P: Sync> Headless<P> {
    /// Create the executor and the app's GPU objects.
    pub fn new<A: RenderApp<Pass = P>>(
        gpu: &Arc<GpuDevice>,
        app: &mut A,
        target: TargetInfo,
        config: ExecutorConfig,
    ) -> Result<Self> {
        let mut executor = Executor::new(gpu.clone(), config)?;
        app.create(gpu, executor.bindless_mut(), target, config.frames_in_flight)?;
        Ok(Self {
            gpu: gpu.clone(),
            executor,
            target,
            last: None,
            early: Early::Never,
        })
    }

    /// The next frames are of another size, as a window's after a resize.
    pub fn resize(&mut self, extent: vk::Extent2D) {
        self.target.extent = extent;
    }

    /// Render `frames` frames.
    pub fn frames<A: RenderApp<Pass = P>>(&mut self, app: &mut A, frames: usize) -> Result<()> {
        for _ in 0..frames {
            let (graph, backbuffer) = app.declare(self.target, self.executor.bindless_mut())?;
            anyhow::ensure!(backbuffer.is_none(), "headless graphs have no backbuffer");
            if self.executor.set_graph(graph)? {
                app.on_rebake(&self.executor.graph_indices())?;
            }
            if self.early != Early::Never {
                app.prepare_early(self.early)?;
            }
            let token = self.executor.begin_frame()?;
            app.frame_stats(&self.executor.stats());
            app.prepare(self.executor.bindless_mut(), token.slot)?;
            let externals: Vec<Option<Binding>> = (0..self.executor.graph().resources.len() as u32)
                .map(|index| app.external(ResourceId(index), token.slot))
                .collect();
            self.executor.execute(
                token,
                app.recorder(),
                &|resource| externals.get(resource.index()).copied().flatten(),
                &[],
                &[],
            )?;
            self.last = Some(token);
        }
        Ok(())
    }

    /// Wait until everything submitted has finished (readbacks are then
    /// valid).
    pub fn wait(&mut self) -> Result<()> {
        if let Some(token) = self.last.take() {
            self.executor.wait(token)?;
        }
        self.gpu.wait_idle();
        Ok(())
    }

    pub fn stats(&self) -> ExecutorStats {
        self.executor.stats()
    }

    /// The global descriptor set's registry, for an app rebuild between
    /// frames ([`RenderApp::retarget`]).
    pub fn bindless_mut(&mut self) -> &mut crate::bindless::Bindless {
        self.executor.bindless_mut()
    }

    /// The app replaced the objects it binds as externals: forget their
    /// last layouts, as the render thread does after a `retarget` that
    /// returned `true`.
    pub fn forget_external_states(&mut self) {
        self.executor.forget_external_states();
    }

    /// See [`Executor::take_gpu_frames`].
    pub fn take_gpu_frames(&mut self) -> Vec<Vec<f32>> {
        self.executor.take_gpu_frames()
    }

    /// See [`Executor::take_gpu_detail`].
    pub fn take_gpu_detail(&mut self) -> Vec<crate::profile::GpuFrame> {
        self.executor.take_gpu_detail()
    }

    /// See [`Executor::set_profile`].
    pub fn set_profile(&mut self, level: ProfileLevel) -> Result<()> {
        self.executor.set_profile(level)
    }

    /// See [`Executor::pass_statistics`].
    pub fn pass_statistics(&self) -> Vec<crate::executor::PassStatistics> {
        self.executor.pass_statistics().to_vec()
    }

    /// Wait, then drop the executor; its statistics.
    pub fn finish(mut self) -> Result<ExecutorStats> {
        self.wait()?;
        Ok(self.executor.stats())
    }
}

/// Render `frames` frames offscreen (see [`Headless`]) and wait for them.
pub fn run_headless<A: RenderApp>(
    gpu: &Arc<GpuDevice>,
    app: &mut A,
    target: TargetInfo,
    frames: usize,
    config: ExecutorConfig,
) -> Result<ExecutorStats> {
    let mut headless = Headless::new(gpu, app, target, config)?;
    headless.frames(app, frames)?;
    headless.finish()
}

/// With [`Early::NewTick`] the wait for a slot looks for a new tick this
/// often, for at most this long.
const EARLY_STEP: Duration = Duration::from_micros(250);
const EARLY_WAIT: Duration = Duration::from_secs(1);

/// AE_RENDER_TRACE=1: print the baked plan and write `frame_graph.dot`
/// (with average GPU pass times once they exist).
fn dump_plan<R>(executor: &Executor<R>, times_ms: &[f32], print: bool) {
    let Some(baked) = executor.baked() else { return };
    let graph = executor.graph();
    let dot = ae_framegraph::dot::to_dot_with_times(graph, baked, times_ms);
    if let Err(err) = std::fs::write("frame_graph.dot", dot) {
        eprintln!("[render] writing frame_graph.dot: {err}");
    }
    if !print {
        return;
    }
    println!(
        "[render] baked plan {:#018x}: {} passes, {} physical resources (~{} KiB/slot), {} alias handoffs",
        baked.signature,
        baked.passes.len(),
        baked.physical.len(),
        baked.estimated_bytes() / 1024,
        baked.handoffs.len()
    );
    for (index, pass) in baked.passes.iter().enumerate() {
        let accesses: Vec<String> = pass
            .accesses
            .iter()
            .map(|access| {
                format!(
                    "{}:{:?}{}",
                    graph.resource_name(access.resource),
                    access.role,
                    if access.discard { " (discard)" } else { "" }
                )
            })
            .collect();
        println!(
            "[render]   {index}: {} [{:?}] {}",
            graph.pass_name(pass.pass),
            pass.kind,
            accesses.join(", ")
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_log_names_the_output_and_internal_sizes() {
        let size = |width, height| vk::Extent2D { width, height };
        let line = |internal| sizes_line(size(3072, 1208), internal);
        assert_eq!(line(size(3072, 1208)), "output 3072x1208, internal 3072x1208 (native)");
        assert_eq!(
            line(size(2058, 809)),
            "output 3072x1208, internal 2058x809 (0.67x, upscaled)"
        );
        assert_eq!(
            line(size(6144, 2416)),
            "output 3072x1208, internal 6144x2416 (2.00x, downscaled)"
        );
    }

    /// The names are the command line's, and the frames that take a tick
    /// are the default.
    #[test]
    fn the_early_frames_have_the_command_line_s_names() {
        assert_eq!(
            ["never", "tick", "always", "soon"].map(Early::parse),
            [Some(Early::Never), Some(Early::NewTick), Some(Early::Always), None]
        );
        assert_eq!(Early::default(), Early::NewTick);
    }

    /// Render threads that follow one another get one device, until one of
    /// them does not put it back or it hung.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn gpu_a_windows_render_threads_share_one_device() {
        let window = WindowGpu::new(GpuInstance::new(&[], Some(true)).unwrap());
        assert!(window.instance.validation);
        let first = window.take(None).unwrap();
        let made = Arc::downgrade(&first);
        window.put_back(first);
        let again = window.take(None).unwrap();
        assert!(std::ptr::eq(made.as_ptr(), &*again), "the kept device is used again");

        // One that ended badly drops it.
        drop(again);
        assert!(made.upgrade().is_none());
        let second = window.take(None).unwrap();
        let made = Arc::downgrade(&second);
        second.mark_hung();
        window.put_back(second);
        assert!(made.upgrade().is_none(), "a hung device is not kept");

        let third = window.take(None).unwrap();
        let made = Arc::downgrade(&third);
        window.put_back(third);
        window.close();
        assert!(made.upgrade().is_none());
        let counters = &window.instance.counters;
        assert_eq!((counters.errors(), counters.warnings()), (0, 0));
    }
}
