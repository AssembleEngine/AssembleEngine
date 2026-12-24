//! Frame-graph executor (§3.5): realizes the baked plan (one physical set per
//! frame slot), records every frame into one primary command buffer on the
//! single graphics queue (or one per pass, recorded on several threads, see
//! [`Executor::execute`]), and derives barriers from the access state machine
//! in `frame_graph::barriers`. The executor owns the baked plan and all
//! execution state; declarations hold none.
//!
//! Frame protocol (render thread):
//! `begin_frame` (waits the slot's fence) → caller acquires a swapchain
//! image with `image_available(slot)` → `execute` (records, submits with the
//! caller's waits/signals, fences the slot) → caller presents.

use crate::bindless::{Bindless, BufferHandle, ImageHandle, SampledKind, StorageImageHandle};
use crate::device::GpuDevice;
use crate::memory::{OwnedBuffer, OwnedImage};
use crate::profile::{GpuFrame, ProfileLevel, ShaderSample};
use ae_framegraph::barriers::{AccessState, BarrierDesc, StateKey, StateStore, pass_barriers};
use ae_framegraph::{
    BakeOptions, BakedGraph, FrameGraph, LoadOp, PassId, PassKind, ResourceDesc, ResourceId, Role, ShaderStage, bake,
};
use anyhow::{Context as _, Result, anyhow, bail};
use ash::vk;
use gpu_allocator::MemoryLocation;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub use crate::profile::PassStatistics;

#[derive(Clone, Copy, Debug)]
pub struct ImageBinding {
    /// The layout the image already holds at its first graph use (a
    /// host-uploaded image is `SHADER_READ_ONLY_OPTIMAL`): the executor's
    /// access state starts there, so the first read keeps the contents
    /// instead of discarding them from `UNDEFINED`. `UNDEFINED` for an
    /// image a pass writes first.
    pub initial: vk::ImageLayout,
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub format: vk::Format,
    pub extent: vk::Extent2D,
    pub range: vk::ImageSubresourceRange,
    /// Unique per bound object; keys the access state of external images
    /// (e.g. one state per swapchain image).
    pub identity: u64,
    /// The global sampled-image index, when the resource has one.
    pub sampled: Option<u32>,
    /// The global storage-image index, when the resource has one.
    pub storage: Option<u32>,
}

#[derive(Clone, Copy, Debug)]
pub struct BufferBinding {
    pub buffer: vk::Buffer,
    pub offset: u64,
    pub size: u64,
    pub identity: u64,
    /// The global storage-buffer index, when the resource has one.
    pub storage: Option<u32>,
}

#[derive(Clone, Copy, Debug)]
pub enum Binding {
    Image(ImageBinding),
    Buffer(BufferBinding),
}

impl Binding {
    fn identity(&self) -> u64 {
        match self {
            Binding::Image(image) => image.identity,
            Binding::Buffer(buffer) => buffer.identity,
        }
    }
}

/// The graph handles a resource keeps across bakes, keyed by name.
#[derive(Clone, Copy, Debug, Default)]
struct GraphHandles {
    sampled: Option<ImageHandle>,
    storage: Option<StorageImageHandle>,
    buffer: Option<BufferHandle>,
}

/// What a pass may see while recording: its command buffer, its render
/// area and the resources bound this frame. No renderer, no world.
pub struct PassContext<'a> {
    pub device: &'a ash::Device,
    pub cmd: vk::CommandBuffer,
    pub slot: usize,
    pub pass: PassId,
    /// Graphics passes: the attachment extent.
    pub render_area: vk::Rect2D,
    /// The global bindless set for this frame slot.
    pub global_set: vk::DescriptorSet,
    bindings: &'a [Option<Binding>],
    /// The pass's place in baked order.
    index: u32,
    /// [`ProfileLevel::Draws`]: the frame's per-draw queries.
    draws: Option<&'a DrawQueries>,
}

impl PassContext<'_> {
    /// Record one draw or dispatch: `record` records it. At
    /// [`ProfileLevel::Draws`] timestamps and a pipeline-statistics query go
    /// around it, booked to `label` (the pipeline's name) in this pass;
    /// otherwise this is `record()` alone. Wrap only the draw or dispatch
    /// (a statistics query may not span a barrier or a transfer's rules).
    pub fn span<T>(&self, label: &str, record: impl FnOnce() -> T) -> T {
        let Some(draws) = self.draws else {
            return record();
        };
        let index = draws.next.fetch_add(1, Ordering::Relaxed);
        if index >= draws.capacity {
            // The pool grows for the next frames (`begin_frame`).
            return record();
        }
        let device = self.device;
        unsafe {
            device.cmd_write_timestamp2(
                self.cmd,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                draws.timestamps,
                2 * index,
            );
            if draws.statistics != vk::QueryPool::null() {
                device.cmd_begin_query(self.cmd, draws.statistics, index, vk::QueryControlFlags::empty());
            }
        }
        let result = record();
        unsafe {
            if draws.statistics != vk::QueryPool::null() {
                device.cmd_end_query(self.cmd, draws.statistics, index);
            }
            device.cmd_write_timestamp2(
                self.cmd,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                draws.timestamps,
                2 * index + 1,
            );
        }
        draws.spans.lock().unwrap_or_else(|p| p.into_inner()).push(Span {
            index,
            pass: self.index,
            label: label.into(),
        });
        result
    }

    pub fn image(&self, resource: ResourceId) -> Result<ImageBinding> {
        match self.bindings.get(resource.index()).copied().flatten() {
            Some(Binding::Image(image)) => Ok(image),
            _ => Err(anyhow!("resource #{} is not a bound image", resource.0)),
        }
    }

    pub fn buffer(&self, resource: ResourceId) -> Result<BufferBinding> {
        match self.bindings.get(resource.index()).copied().flatten() {
            Some(Binding::Buffer(buffer)) => Ok(buffer),
            _ => Err(anyhow!("resource #{} is not a bound buffer", resource.0)),
        }
    }
}

/// Records pass payloads `R`. Implemented by each renderer (demo, view
/// renderer); the executor only drives barriers and rendering scopes.
pub trait Recorder<R> {
    /// Record updates to external inputs before any pass reads them.
    fn record_uploads(&self, _gpu: &GpuDevice, _cmd: vk::CommandBuffer, _slot: usize) {}

    /// Skip a conditional pass this frame.
    fn skip(&self, _pass: &R) -> bool {
        false
    }

    fn clear_color(&self, _pass: &R, _resource: ResourceId) -> [f32; 4] {
        [0.0, 0.0, 0.0, 1.0]
    }

    /// Depth and stencil a clearing depth attachment starts from (default
    /// 1.0, the far plane of a conventional depth range; reversed-Z
    /// recorders return 0.0).
    fn clear_depth(&self, _pass: &R, _resource: ResourceId) -> (f32, u32) {
        (1.0, 0)
    }

    fn record(&mut self, pass: &R, ctx: &PassContext<'_>) -> Result<()>;

    /// A view of this recorder that records from several threads at once,
    /// for one frame. Recorders that have one let the executor record passes
    /// in parallel (`ExecutorConfig::record_threads`); the view must record
    /// exactly what [`Recorder::record`] would.
    fn shared(&self) -> Option<Box<dyn SharedRecorder<R> + '_>> {
        None
    }
}

/// Thread-safe recording of pass payloads (see [`Recorder::shared`]).
pub trait SharedRecorder<R>: Sync {
    fn record(&self, pass: &R, ctx: &PassContext<'_>) -> Result<()>;
}

#[derive(Clone, Copy, Debug)]
pub struct ExecutorConfig {
    /// Frames in flight: data, not a constant baked into allocation sizes.
    pub frames_in_flight: usize,
    /// GPU timestamps per pass from the start ([`ProfileLevel::Passes`]);
    /// [`Executor::set_profile`] changes the level later.
    pub profile: bool,
    pub bake: BakeOptions,
    /// Threads that record passes (one command buffer per pass) when the
    /// recorder supports it; 1 records every pass on the calling thread.
    pub record_threads: usize,
}

impl Default for ExecutorConfig {
    fn default() -> Self {
        Self {
            frames_in_flight: 2,
            profile: false,
            bake: BakeOptions::default(),
            record_threads: 1,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct ExecutorStats {
    pub bakes: u64,
    pub frames: u64,
    pub barriers: u64,
    pub skipped_passes: u64,
    /// Frames whose passes were recorded on the recording threads.
    pub parallel_frames: u64,
    pub physical_resources: usize,
    pub estimated_bytes: u64,
    /// CPU phases of the last frame.
    pub wait_ms: f32,
    pub record_ms: f32,
    pub submit_ms: f32,
    /// Queries the last profiled frame wrote (timestamps and statistics,
    /// per pass and per draw).
    pub profile_queries: u32,
    /// [`ProfileLevel::Draws`]: spans of the last frame the draw pools had
    /// no room for (the pools grow for the next frames).
    pub profile_unmeasured: u32,
    /// Average GPU time per baked pass (profiling only), baked order.
    pub pass_gpu_ms: Vec<f32>,
    /// Names of the baked passes, baked order (as `pass_gpu_ms`).
    pub pass_names: Vec<String>,
    /// Descriptor writes the bindless registry has applied.
    pub bindless_writes: u64,
    /// Live bindless entries, binding order (sampled images, samplers,
    /// storage images, storage buffers, uniform buffers).
    pub bindless_live: [u32; 5],
}

struct Physical {
    image: Option<OwnedImage>,
    buffer: Option<OwnedBuffer>,
}

struct Slot {
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    image_available: vk::Semaphore,
    physical: Vec<Physical>,
    /// Access states of this slot's physical resources.
    states: BTreeMap<StateKey, AccessState>,
    queries: vk::QueryPool,
    query_capacity: u32,
    /// Timestamps written by the last submit of this slot.
    pending_queries: u32,
    /// With `pipelineStatisticsQuery` at [`ProfileLevel::Passes`]: a
    /// pipeline statistics query per baked pass ([`PassStatistics`]), as
    /// large as `queries`' half.
    statistics: vk::QueryPool,
    /// [`ProfileLevel::Draws`]: two timestamps per span, and with
    /// `pipelineStatisticsQuery` a statistics query per span; room for
    /// `draw_capacity` spans.
    draw_timestamps: vk::QueryPool,
    draw_statistics: vk::QueryPool,
    draw_capacity: u32,
    /// The spans the last submit of this slot measured, by query index.
    draw_spans: Vec<Span>,
    /// Spans the last submit asked for (more than `draw_capacity`: the
    /// pools grow once the slot is idle).
    draw_needed: u32,
    /// With recording threads: a pool and a primary command buffer per
    /// baked pass (a pool is used by one thread at a time).
    pass_cmds: Vec<(vk::CommandPool, vk::CommandBuffer)>,
}

/// A slot whose fence has been waited; valid until `execute`.
#[derive(Clone, Copy, Debug)]
pub struct FrameToken {
    pub slot: usize,
}

struct Store<'a> {
    slot: &'a mut BTreeMap<StateKey, AccessState>,
    external: &'a mut BTreeMap<u64, AccessState>,
    bindings: &'a [Option<Binding>],
}

impl StateStore for Store<'_> {
    fn state(&mut self, key: StateKey) -> &mut AccessState {
        match key {
            StateKey::Physical(_) => self.slot.entry(key).or_default(),
            StateKey::External(resource) => {
                let binding = self.bindings.get(resource.index()).copied().flatten();
                let identity = binding.map(|b| b.identity()).unwrap_or(u64::MAX);
                // An image the host already filled starts in its layout
                // (e.g. the uploaded caustic web), not UNDEFINED.
                let initial = match binding {
                    Some(Binding::Image(image)) => image.initial,
                    _ => vk::ImageLayout::UNDEFINED,
                };
                self.external
                    .entry(identity)
                    .or_insert_with(|| AccessState::initialized(initial))
            }
        }
    }
}

pub struct Executor<R> {
    gpu: Arc<GpuDevice>,
    config: ExecutorConfig,
    profile: ProfileLevel,
    graph: FrameGraph<R>,
    baked: Option<BakedGraph>,
    slots: Vec<Slot>,
    bindless: Bindless,
    graph_handles: BTreeMap<String, GraphHandles>,
    /// A hash of the reachable resource names of the baked graph, and each
    /// resource's handles by id. The names are not in the topology
    /// signature; the hash catches a rename without building a name map
    /// every frame, and the vector replaces the per-frame name lookup in
    /// [`Self::execute`] (M15 leftovers).
    graph_name_hash: u64,
    graph_handles_by_id: Vec<GraphHandles>,
    external_states: BTreeMap<u64, AccessState>,
    frame: u64,
    /// The time [`Self::slot_free`] waited for the next frame's slot.
    waited_ms: f32,
    stats: ExecutorStats,
    gpu_accum: Vec<(f64, u64)>,
    /// Profiled frames, oldest first; capped at [`MAX_GPU_FRAMES`] and
    /// drained by [`Executor::take_gpu_frames`] or
    /// [`Executor::take_gpu_detail`].
    gpu_frames: Vec<GpuFrame>,
    /// The last profiled frame's counts per pass (baked order), with
    /// `pipelineStatisticsQuery`.
    pass_statistics: Vec<PassStatistics>,
    /// The recording threads (`record_threads > 1`).
    pool: Option<rayon::ThreadPool>,
}

/// Frames of per-pass GPU times kept until taken (older ones are dropped).
pub const MAX_GPU_FRAMES: usize = 16_384;

impl<R> Executor<R> {
    pub fn new(gpu: Arc<GpuDevice>, config: ExecutorConfig) -> Result<Self> {
        if config.frames_in_flight == 0 {
            bail!("frames_in_flight must be positive");
        }
        let device = &gpu.device;
        let mut slots = Vec::with_capacity(config.frames_in_flight);
        for index in 0..config.frames_in_flight {
            let pool_info = vk::CommandPoolCreateInfo::default()
                .queue_family_index(gpu.queue_family)
                .flags(vk::CommandPoolCreateFlags::TRANSIENT);
            let pool = unsafe { device.create_command_pool(&pool_info, None) }?;
            let alloc = vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            let cmd = unsafe { device.allocate_command_buffers(&alloc) }?[0];
            let fence = unsafe {
                device.create_fence(
                    &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
                    None,
                )
            }?;
            let image_available = unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }?;
            gpu.set_name(cmd, &format!("frame slot {index}"));
            slots.push(Slot {
                pool,
                cmd,
                fence,
                image_available,
                physical: Vec::new(),
                states: BTreeMap::new(),
                queries: vk::QueryPool::null(),
                query_capacity: 0,
                pending_queries: 0,
                statistics: vk::QueryPool::null(),
                draw_timestamps: vk::QueryPool::null(),
                draw_statistics: vk::QueryPool::null(),
                draw_capacity: 0,
                draw_spans: Vec::new(),
                draw_needed: 0,
                pass_cmds: Vec::new(),
            });
        }
        let bindless = Bindless::new(&gpu, config.frames_in_flight)?;
        Ok(Self {
            gpu,
            config,
            profile: if config.profile {
                ProfileLevel::Passes
            } else {
                ProfileLevel::Off
            },
            graph: FrameGraph::new(),
            baked: None,
            slots,
            bindless,
            graph_handles: BTreeMap::new(),
            graph_name_hash: 0,
            graph_handles_by_id: Vec::new(),
            external_states: BTreeMap::new(),
            frame: 0,
            waited_ms: 0.0,
            stats: ExecutorStats::default(),
            gpu_accum: Vec::new(),
            gpu_frames: Vec::new(),
            pass_statistics: Vec::new(),
            pool: match config.record_threads {
                0 | 1 => None,
                n => Some(
                    rayon::ThreadPoolBuilder::new()
                        .num_threads(n)
                        .thread_name(|i| format!("ae-record-{i}"))
                        .start_handler(|_| ae_threads::place(ae_threads::Role::Render))
                        .build()?,
                ),
            },
        })
    }

    pub fn frames_in_flight(&self) -> usize {
        self.config.frames_in_flight
    }

    pub fn graph(&self) -> &FrameGraph<R> {
        &self.graph
    }

    pub fn baked(&self) -> Option<&BakedGraph> {
        self.baked.as_ref()
    }

    pub fn stats(&self) -> ExecutorStats {
        let mut stats = self.stats.clone();
        stats.pass_gpu_ms = self
            .gpu_accum
            .iter()
            .map(|(sum, count)| if *count > 0 { (*sum / *count as f64) as f32 } else { 0.0 })
            .collect();
        stats.pass_names = self
            .baked
            .iter()
            .flat_map(|b| b.order())
            .map(|p| self.graph.passes[p.0 as usize].name.clone())
            .collect();
        stats.bindless_live = self.bindless.live();
        stats
    }

    /// After a device loss: the passes the queue's checkpoints name, one
    /// entry per watched stage. A pass's checkpoint is set at its start, so
    /// top of pipe names the last pass that started; bottom of pipe names
    /// the first pass whose predecessors all finished. The passes from the
    /// second to the first were in flight. `None` without checkpoints.
    /// Names come from the current bake.
    pub fn checkpoint_report(&self) -> Option<String> {
        let data = self.gpu.checkpoint_data();
        if data.is_empty() {
            return None;
        }
        let names: Vec<&str> = self
            .baked
            .iter()
            .flat_map(|b| b.order())
            .map(|p| self.graph.passes[p.0 as usize].name.as_str())
            .collect();
        let entries: Vec<String> = data
            .iter()
            .map(|&(stage, marker)| match checkpoint_pass(marker) {
                (_, None) => format!("{stage:?}: no checkpoint"),
                (frame, Some(i)) => format!(
                    "{stage:?}: frame {frame}, pass {i} {:?}",
                    names.get(i).copied().unwrap_or("?")
                ),
            })
            .collect();
        Some(format!(
            "{} (last frame recorded: {})",
            entries.join("; "),
            self.frame.wrapping_sub(1)
        ))
    }

    /// The global descriptor set's registry.
    pub fn bindless(&self) -> &Bindless {
        &self.bindless
    }

    pub fn bindless_mut(&mut self) -> &mut Bindless {
        &mut self.bindless
    }

    /// Install the declarations for the next frames. Rebakes and
    /// re-realizes only when the topology signature changed; otherwise only
    /// the per-frame payloads are replaced. Returns whether it rebaked.
    /// Forget every external resource's access state (its last layout and
    /// accesses). Call it when the app has replaced the objects it binds
    /// (a rebuild after the device went idle): a new image under a reused
    /// identity starts undefined, instead of inheriting the old image's
    /// layout.
    pub fn forget_external_states(&mut self) {
        self.external_states.clear();
    }

    /// What the executor measures now.
    pub fn profile(&self) -> ProfileLevel {
        self.profile
    }

    /// Measure at `level` from the next frame. A change waits for the
    /// device, drops every query pool and the frames read so far, and
    /// creates the pools `level` needs: [`ProfileLevel::Off`] keeps none and
    /// records no query.
    pub fn set_profile(&mut self, level: ProfileLevel) -> Result<()> {
        if level == self.profile {
            return Ok(());
        }
        self.gpu.wait_idle();
        let passes = self.baked.as_ref().map_or(0, |b| b.passes.len());
        self.profile = level;
        for slot in &mut self.slots {
            destroy_queries(&self.gpu.device, slot);
            if passes > 0 {
                create_pass_queries(&self.gpu, slot, passes, level)?;
            }
        }
        self.gpu_accum = vec![(0.0, 0); passes];
        self.gpu_frames.clear();
        self.pass_statistics.clear();
        self.stats.profile_queries = 0;
        self.stats.profile_unmeasured = 0;
        Ok(())
    }

    pub fn set_graph(&mut self, graph: FrameGraph<R>) -> Result<bool> {
        let signature = graph.signature();
        if let Some(baked) = self.baked.clone()
            && baked.signature == signature
        {
            // Names are not part of the signature, so a renamed resource
            // still needs its handles re-keyed even though nothing rebaked.
            // The cached hash makes the common case (every frame, the same
            // names) one comparison; the re-key writes descriptors directly
            // and needs an idle device.
            if name_hash(&graph, &baked) != self.graph_name_hash {
                self.gpu.wait_idle();
                self.sync_graph_handles(&graph, &baked)?;
            }
            self.graph = graph;
            return Ok(false);
        }
        let baked = bake(&graph, self.config.bake).map_err(|err| anyhow!("frame graph bake: {err}"))?;
        // Topology changes are rare (resize, output toggled): wait for the
        // GPU and rebuild the physical resources from scratch.
        self.gpu.wait_idle();
        self.release_physical();
        for (slot_index, slot) in self.slots.iter_mut().enumerate() {
            for (index, physical) in baked.physical.iter().enumerate() {
                let names: Vec<&str> = physical.members.iter().map(|m| graph.resource_name(*m)).collect();
                let name = format!("{} [slot {slot_index}]", names.join("+"));
                let entry = match physical.desc {
                    ResourceDesc::Image(desc) => Physical {
                        image: Some(OwnedImage::new(&self.gpu, desc, &name)?),
                        buffer: None,
                    },
                    ResourceDesc::Buffer(desc) => Physical {
                        image: None,
                        buffer: Some(OwnedBuffer::new(&self.gpu, desc, MemoryLocation::GpuOnly, &name)?),
                    },
                };
                let _ = index;
                slot.physical.push(entry);
            }
            slot.states.clear();
            create_pass_queries(&self.gpu, slot, baked.passes.len(), self.profile)?;
            slot.pending_queries = 0;
            slot.draw_spans.clear();
            if self.pool.is_some() {
                destroy_pass_cmds(&self.gpu.device, &mut slot.pass_cmds);
                for index in 0..baked.passes.len() {
                    let pool = unsafe {
                        self.gpu.device.create_command_pool(
                            &vk::CommandPoolCreateInfo::default()
                                .queue_family_index(self.gpu.queue_family)
                                .flags(vk::CommandPoolCreateFlags::TRANSIENT),
                            None,
                        )
                    }?;
                    let alloc = vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1);
                    let cmd = unsafe { self.gpu.device.allocate_command_buffers(&alloc) }?[0];
                    self.gpu.set_name(cmd, &format!("frame slot {slot_index} pass {index}"));
                    slot.pass_cmds.push((pool, cmd));
                }
            }
        }
        self.sync_graph_handles(&graph, &baked)?;
        self.stats.bakes += 1;
        self.stats.physical_resources = baked.physical.len();
        self.stats.estimated_bytes = baked.estimated_bytes();
        self.gpu_accum = vec![(0.0, 0); baked.passes.len()];
        self.gpu_frames.clear();
        self.pass_statistics.clear();
        self.baked = Some(baked);
        self.graph = graph;
        Ok(true)
    }

    /// Keep each graph resource's name and handles across bakes. The GPU is
    /// idle here, so the new physical views can be written into every slot
    /// directly.
    fn sync_graph_handles(&mut self, graph: &FrameGraph<R>, baked: &BakedGraph) -> Result<()> {
        let mut old = std::mem::take(&mut self.graph_handles);
        let mut new = BTreeMap::new();
        let mut seen = BTreeSet::new();
        for (index, resource) in baked.resources.iter().enumerate() {
            if !resource.reachable {
                continue;
            }
            let Some(physical) = resource.physical else {
                continue;
            };
            let id = ResourceId(index as u32);
            let name = graph.resource_name(id).to_string();
            if !seen.insert(name.clone()) {
                continue;
            }
            let mut handles = old.remove(&name).unwrap_or_default();
            match baked.physical[physical as usize].desc {
                ResourceDesc::Image(image) => {
                    if image.usage.contains(vk::ImageUsageFlags::SAMPLED) {
                        let views: Vec<vk::ImageView> = self
                            .slots
                            .iter()
                            .map(|slot| {
                                slot.physical[physical as usize]
                                    .image
                                    .as_ref()
                                    .expect("a physical image")
                                    .view
                            })
                            .collect();
                        let layout = sampled_layout(baked, id);
                        let kind = if image.layers > 1 {
                            SampledKind::Image2DArray
                        } else {
                            SampledKind::Image2D
                        };
                        // A view type that changed (layers) needs an entry
                        // of the new kind: retire the old one.
                        if let Some(handle) = handles.sampled
                            && !self.bindless.is_kind(handle, kind)
                        {
                            self.bindless.retire_sampled(handle);
                            handles.sampled = None;
                        }
                        match handles.sampled {
                            Some(handle) => {
                                self.bindless
                                    .update_graph_sampled(&self.gpu.device, handle, &views, layout);
                            }
                            None => {
                                handles.sampled = Some(self.bindless.register_graph_sampled(
                                    &self.gpu.device,
                                    kind,
                                    &views,
                                    layout,
                                )?);
                            }
                        }
                    } else if let Some(handle) = handles.sampled.take() {
                        self.bindless.retire_sampled(handle);
                    }
                    if image.usage.contains(vk::ImageUsageFlags::STORAGE) {
                        let views: Vec<vk::ImageView> = self
                            .slots
                            .iter()
                            .map(|slot| {
                                slot.physical[physical as usize]
                                    .image
                                    .as_ref()
                                    .expect("a physical image")
                                    .view
                            })
                            .collect();
                        match handles.storage {
                            Some(handle) => {
                                self.bindless.update_graph_storage_image(
                                    &self.gpu.device,
                                    handle,
                                    &views,
                                    vk::ImageLayout::GENERAL,
                                );
                            }
                            None => {
                                handles.storage = Some(self.bindless.register_graph_storage_image(
                                    &self.gpu.device,
                                    &views,
                                    vk::ImageLayout::GENERAL,
                                )?);
                            }
                        }
                    } else if let Some(handle) = handles.storage.take() {
                        self.bindless.retire_storage_image(handle);
                    }
                }
                ResourceDesc::Buffer(buffer) => {
                    if buffer.usage.contains(vk::BufferUsageFlags::STORAGE_BUFFER) {
                        let buffers: Vec<(vk::Buffer, u64, u64)> = self
                            .slots
                            .iter()
                            .map(|slot| {
                                let buffer = slot.physical[physical as usize]
                                    .buffer
                                    .as_ref()
                                    .expect("a physical buffer");
                                (buffer.buffer, 0, buffer.size)
                            })
                            .collect();
                        match handles.buffer {
                            Some(handle) => {
                                self.bindless.update_graph_buffer(&self.gpu.device, handle, &buffers);
                            }
                            None => {
                                handles.buffer = Some(self.bindless.register_graph_buffer(&self.gpu.device, &buffers)?);
                            }
                        }
                    } else if let Some(handle) = handles.buffer.take() {
                        self.bindless.retire_buffer(handle);
                    }
                }
            }
            new.insert(name, handles);
        }
        for (_, handles) in old {
            if let Some(handle) = handles.sampled {
                self.bindless.retire_sampled(handle);
            }
            if let Some(handle) = handles.storage {
                self.bindless.retire_storage_image(handle);
            }
            if let Some(handle) = handles.buffer {
                self.bindless.retire_buffer(handle);
            }
        }
        let mut by_id = vec![GraphHandles::default(); graph.resources.len()];
        for (index, resource) in baked.resources.iter().enumerate() {
            if !resource.reachable || resource.physical.is_none() {
                continue;
            }
            let name = graph.resource_name(ResourceId(index as u32));
            by_id[index] = new.get(name).copied().unwrap_or_default();
        }
        self.graph_handles_by_id = by_id;
        self.graph_name_hash = name_hash(graph, baked);
        self.graph_handles = new;
        Ok(())
    }

    /// A graph resource's bindless indices by name, for tests and tools:
    /// `[sampled, storage image, storage buffer]`.
    pub fn graph_index(&self, name: &str) -> Option<[Option<u32>; 3]> {
        self.graph_handles.get(name).map(|handles| {
            [
                handles.sampled.map(|handle| handle.index),
                handles.storage.map(|handle| handle.index),
                handles.buffer.map(|handle| handle.index),
            ]
        })
    }

    /// Every graph resource's bindless indices, by name.
    pub fn graph_indices(&self) -> BTreeMap<String, [Option<u32>; 3]> {
        self.graph_handles
            .iter()
            .map(|(name, h)| {
                (
                    name.clone(),
                    [
                        h.sampled.map(|h| h.index),
                        h.storage.map(|h| h.index),
                        h.buffer.map(|h| h.index),
                    ],
                )
            })
            .collect()
    }

    fn release_physical(&mut self) {
        for slot in &mut self.slots {
            for mut physical in slot.physical.drain(..) {
                if let Some(image) = physical.image.as_mut() {
                    image.destroy(&self.gpu);
                }
                if let Some(buffer) = physical.buffer.as_mut() {
                    buffer.destroy(&self.gpu);
                }
            }
        }
    }

    /// Whether the next frame's slot is free (its previous submission has
    /// completed), after waiting at most `timeout` for it: a caller with
    /// something to do meanwhile waits in steps, then calls
    /// [`Self::begin_frame`], whose wait time includes these.
    pub fn slot_free(&mut self, timeout: std::time::Duration) -> Result<bool> {
        let slot_index = (self.frame % self.config.frames_in_flight as u64) as usize;
        let started = Instant::now();
        let fence = [self.slots[slot_index].fence];
        let free = match unsafe { self.gpu.device.wait_for_fences(&fence, true, timeout.as_nanos() as u64) } {
            Ok(()) => true,
            Err(vk::Result::TIMEOUT) => false,
            Err(err) => return Err(crate::device::fatal(err)).context("waiting for a frame fence"),
        };
        self.waited_ms += started.elapsed().as_secs_f32() * 1000.0;
        Ok(free)
    }

    /// Wait for the next slot's previous submission (bounded by frames in
    /// flight) and collect its timestamps.
    pub fn begin_frame(&mut self) -> Result<FrameToken> {
        let slot_index = (self.frame % self.config.frames_in_flight as u64) as usize;
        let started = Instant::now();
        let slot = &mut self.slots[slot_index];
        wait_fence(&self.gpu, slot.fence).context("waiting for a frame fence")?;
        self.stats.wait_ms = std::mem::take(&mut self.waited_ms) + started.elapsed().as_secs_f32() * 1000.0;
        // The slot's fence has signalled, so its set is idle: applying the
        // queued writes here needs no update-after-bind feature.
        self.stats.bindless_writes += self.bindless.begin_frame(&self.gpu.device, slot_index);
        if slot.pending_queries > 0 {
            let frame = read_queries(&self.gpu, slot, &mut self.gpu_accum);
            if let Some(frame) = frame {
                let per_span = if slot.draw_statistics != vk::QueryPool::null() {
                    3
                } else {
                    2
                };
                let pass_statistics = if slot.statistics != vk::QueryPool::null() {
                    slot.pending_queries / 2
                } else {
                    0
                };
                self.stats.profile_queries =
                    slot.pending_queries + pass_statistics + per_span * slot.draw_spans.len() as u32;
                self.stats.profile_unmeasured = slot.draw_needed.saturating_sub(slot.draw_capacity);
                if !frame.statistics.is_empty() {
                    self.pass_statistics = frame.statistics.clone();
                }
                if self.gpu_frames.len() >= MAX_GPU_FRAMES {
                    self.gpu_frames.remove(0);
                }
                self.gpu_frames.push(frame);
            }
            slot.pending_queries = 0;
        }
        slot.draw_spans.clear();
        if self.profile == ProfileLevel::Draws && slot.draw_needed > slot.draw_capacity {
            // The slot is idle (its fence was waited): grow its draw pools.
            create_draw_queries(&self.gpu, slot, slot.draw_needed.next_power_of_two())?;
        }
        Ok(FrameToken { slot: slot_index })
    }

    /// The per-pass GPU times (ms, baked order as `stats().pass_names`) of
    /// the frames whose timestamps were collected since the last call (or
    /// the last rebake), oldest first. Empty unless profiling.
    pub fn take_gpu_frames(&mut self) -> Vec<Vec<f32>> {
        self.take_gpu_detail().into_iter().map(|f| f.passes).collect()
    }

    /// [`Self::take_gpu_frames`] with each frame's counters per pass and,
    /// at [`ProfileLevel::Draws`], its shaders per pass.
    pub fn take_gpu_detail(&mut self) -> Vec<GpuFrame> {
        std::mem::take(&mut self.gpu_frames)
    }

    /// The last profiled frame's pipeline statistics per pass (baked order,
    /// as `stats().pass_names`). Empty unless profiling on a device with
    /// `pipelineStatisticsQuery`.
    pub fn pass_statistics(&self) -> &[PassStatistics] {
        &self.pass_statistics
    }

    pub fn image_available(&self, token: FrameToken) -> vk::Semaphore {
        self.slots[token.slot].image_available
    }

    /// The slot's fence (signalled when its last submission completes).
    pub fn fence(&self, token: FrameToken) -> vk::Fence {
        self.slots[token.slot].fence
    }

    /// Wait for the given slot's submission to complete (headless readback).
    pub fn wait(&self, token: FrameToken) -> Result<()> {
        wait_fence(&self.gpu, self.slots[token.slot].fence)
    }

    /// Record and submit the baked plan. `externals` binds every reachable
    /// external/backbuffer resource for this frame.
    ///
    /// Barriers, skips and attachments are worked out serially in baked
    /// order first. With `record_threads > 1`, a recorder that offers
    /// [`Recorder::shared`] and at least two passes to record, each pass is
    /// then recorded into its own primary command buffer on the recording
    /// pool's threads; otherwise all passes go into one buffer on this
    /// thread. Either way one submit runs them in baked order, with the same
    /// commands per pass.
    pub fn execute(
        &mut self,
        token: FrameToken,
        recorder: &mut dyn Recorder<R>,
        externals: &dyn Fn(ResourceId) -> Option<Binding>,
        waits: &[(vk::Semaphore, vk::PipelineStageFlags2)],
        signals: &[vk::Semaphore],
    ) -> Result<()>
    where
        R: Sync,
    {
        let record_started = Instant::now();
        let gpu = self.gpu.clone();
        let device = &gpu.device;
        // Writes queued after begin_frame (prepare's registrations and
        // slotted updates) land before anything binds the slot's set.
        self.stats.bindless_writes += self.bindless.flush_open_slot(device, token.slot);
        let baked = self.baked.as_ref().ok_or_else(|| anyhow!("execute before set_graph"))?;
        let graph = &self.graph;
        let slot = &mut self.slots[token.slot];

        // Bind every reachable resource for this frame.
        let mut bindings: Vec<Option<Binding>> = vec![None; graph.resources.len()];
        for (index, resource) in baked.resources.iter().enumerate() {
            if !resource.reachable {
                continue;
            }
            bindings[index] = match resource.physical {
                Some(physical) => {
                    let entry = &slot.physical[physical as usize];
                    let identity = (u64::from(token.slot as u32) << 32) | physical as u64;
                    let handles = self.graph_handles_by_id.get(index).copied().unwrap_or_default();
                    if let Some(image) = &entry.image {
                        Some(Binding::Image(ImageBinding {
                            initial: vk::ImageLayout::UNDEFINED,
                            image: image.image,
                            view: image.view,
                            format: image.desc.format,
                            extent: image.desc.extent(),
                            range: image.range(),
                            identity,
                            sampled: handles.sampled.map(|handle| handle.index),
                            storage: handles.storage.map(|handle| handle.index),
                        }))
                    } else {
                        entry.buffer.as_ref().map(|buffer| {
                            Binding::Buffer(BufferBinding {
                                buffer: buffer.buffer,
                                offset: 0,
                                size: buffer.size,
                                identity,
                                storage: handles.buffer.map(|handle| handle.index),
                            })
                        })
                    }
                }
                None => Some(externals(ResourceId(index as u32)).ok_or_else(|| {
                    anyhow!(
                        "external resource {:?} is not bound",
                        graph.resource_name(ResourceId(index as u32))
                    )
                })?),
            };
        }

        // Serial: what each pass records around its payload.
        let mut store = Store {
            slot: &mut slot.states,
            external: &mut self.external_states,
            bindings: &bindings,
        };
        let mut barrier_count = 0u64;
        let mut plans = Vec::with_capacity(baked.passes.len());
        for (index, baked_pass) in baked.passes.iter().enumerate() {
            let pass = &graph.passes[baked_pass.pass.index()];
            let skipped = baked_pass.conditional && recorder.skip(&pass.record);
            if skipped {
                self.stats.skipped_passes += 1;
                plans.push(PassPlan {
                    index,
                    pass: baked_pass.pass,
                    skipped,
                    payload: false,
                    barriers: Vec::new(),
                    rendering: None,
                });
                continue;
            }
            let barriers = pass_barriers(baked, index, &mut store);
            barrier_count += barriers.len() as u64;
            let rendering = match baked_pass.kind {
                PassKind::Graphics => {
                    let mut rendering = Rendering {
                        colors: Vec::new(),
                        depth: None,
                        stencil: false,
                        area: vk::Extent2D::default(),
                    };
                    for access in &baked_pass.accesses {
                        let Some(load) = access.role.load_op() else { continue };
                        let Some(Binding::Image(image)) = bindings[access.resource.index()] else {
                            bail!("attachment of {:?} is not an image", pass.name);
                        };
                        rendering.area = image.extent;
                        // A load from never-written contents (first use of a
                        // persistent or external image) is a clear instead,
                        // so the first frame is deterministic.
                        let first_use = barriers.iter().any(|barrier| {
                            barrier.resource == access.resource && barrier.old_layout == vk::ImageLayout::UNDEFINED
                        });
                        let load = if load == LoadOp::Load && first_use {
                            LoadOp::Clear
                        } else {
                            load
                        };
                        let store = access.store.unwrap_or(vk::AttachmentStoreOp::STORE);
                        if access.role.is_depth() {
                            let (depth, stencil) = recorder.clear_depth(&pass.record, access.resource);
                            rendering.stencil = image.range.aspect_mask.contains(vk::ImageAspectFlags::STENCIL);
                            rendering.depth = Some(Attachment {
                                view: image.view,
                                layout: access.usage.layout,
                                load: load.vk(),
                                store,
                                clear: vk::ClearValue {
                                    depth_stencil: vk::ClearDepthStencilValue { depth, stencil },
                                },
                            });
                            continue;
                        }
                        let clear = recorder.clear_color(&pass.record, access.resource);
                        rendering.colors.push(Attachment {
                            view: image.view,
                            layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                            load: load.vk(),
                            store,
                            clear: vk::ClearValue {
                                color: vk::ClearColorValue { float32: clear },
                            },
                        });
                    }
                    if rendering.area.width == 0 {
                        // Attachmentless raster passes take their render area
                        // from the fragment storage image they write to, or
                        // else from the first image they sample in the
                        // fragment stage (a pass that writes storage buffers).
                        let image_of = |want: fn(Role) -> bool| {
                            baked_pass.accesses.iter().find_map(|access| {
                                if !want(access.role) {
                                    return None;
                                }
                                match bindings[access.resource.index()] {
                                    Some(Binding::Image(image)) => Some(image.extent),
                                    _ => None,
                                }
                            })
                        };
                        rendering.area = image_of(|role| {
                            matches!(
                                role,
                                Role::StorageImageWrite(ShaderStage::Fragment | ShaderStage::Graphics)
                                    | Role::StorageImageReadWrite(ShaderStage::Fragment | ShaderStage::Graphics)
                            )
                        })
                        .or_else(|| {
                            image_of(|role| {
                                matches!(role, Role::Sampled(ShaderStage::Fragment | ShaderStage::Graphics))
                            })
                        })
                        .context("an attachmentless raster pass writes no fragment storage image and samples none")?;
                    }
                    Some(rendering)
                }
                PassKind::Compute | PassKind::Transfer | PassKind::Present => None,
            };
            let payload = baked_pass.kind != PassKind::Present;
            plans.push(PassPlan {
                index,
                pass: baked_pass.pass,
                skipped,
                payload,
                barriers,
                rendering,
            });
        }

        let timestamps = slot.query_capacity >= 2 * baked.passes.len() as u32 && slot.queries != vk::QueryPool::null();
        let frame = FrameRecording {
            gpu: &gpu,
            slot: token.slot,
            frame: self.frame,
            global_set: self.bindless.set(token.slot),
            bindings: &bindings,
            queries: if timestamps {
                slot.queries
            } else {
                vk::QueryPool::null()
            },
            statistics: if timestamps {
                slot.statistics
            } else {
                vk::QueryPool::null()
            },
            draws: (timestamps && slot.draw_timestamps != vk::QueryPool::null()).then(|| DrawQueries {
                timestamps: slot.draw_timestamps,
                statistics: slot.draw_statistics,
                capacity: slot.draw_capacity,
                next: AtomicU32::new(0),
                spans: Mutex::new(Vec::new()),
            }),
        };
        let recorded = plans.iter().filter(|p| !p.skipped).count();
        let mut cmds = Vec::with_capacity(plans.len() + 1);
        let parallel = match (&self.pool, recorded >= 2 && slot.pass_cmds.len() == plans.len()) {
            (Some(pool), true) => recorder.shared().map(|shared| {
                let results: Vec<Result<()>> = pool.install(|| {
                    use rayon::prelude::*;
                    plans
                        .par_iter()
                        .zip(&slot.pass_cmds)
                        .map(|(plan, &(pass_pool, cmd))| {
                            let pass = &graph.passes[plan.pass.index()];
                            unsafe {
                                device.reset_command_pool(pass_pool, vk::CommandPoolResetFlags::empty())?;
                                device.begin_command_buffer(
                                    cmd,
                                    &vk::CommandBufferBeginInfo::default()
                                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                                )?;
                            }
                            let result = frame
                                .record_pass(cmd, plan, &pass.name, &pass.record, &mut |r, ctx| shared.record(r, ctx));
                            unsafe { device.end_command_buffer(cmd) }?;
                            result
                        })
                        .collect()
                });
                results
            }),
            _ => None,
        };
        let head = slot.cmd;
        unsafe {
            device.reset_command_pool(slot.pool, vk::CommandPoolResetFlags::empty())?;
            device.begin_command_buffer(
                head,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            if timestamps {
                device.cmd_reset_query_pool(head, slot.queries, 0, 2 * baked.passes.len() as u32);
                if slot.statistics != vk::QueryPool::null() {
                    device.cmd_reset_query_pool(head, slot.statistics, 0, baked.passes.len() as u32);
                }
                if let Some(draws) = &frame.draws {
                    device.cmd_reset_query_pool(head, draws.timestamps, 0, 2 * draws.capacity);
                    if draws.statistics != vk::QueryPool::null() {
                        device.cmd_reset_query_pool(head, draws.statistics, 0, draws.capacity);
                    }
                }
            }
        }
        recorder.record_uploads(&gpu, head, token.slot);
        cmds.push(head);
        match parallel {
            Some(results) => {
                unsafe { device.end_command_buffer(head) }?;
                // The earliest failing pass's error.
                results.into_iter().collect::<Result<Vec<()>>>()?;
                cmds.extend(slot.pass_cmds.iter().map(|&(_, cmd)| cmd));
                self.stats.parallel_frames += 1;
            }
            None => {
                for plan in &plans {
                    let pass = &graph.passes[plan.pass.index()];
                    frame.record_pass(head, plan, &pass.name, &pass.record, &mut |r, ctx| {
                        recorder.record(r, ctx)
                    })?;
                }
                unsafe { device.end_command_buffer(head) }?;
            }
        }
        self.stats.record_ms = record_started.elapsed().as_secs_f32() * 1000.0;

        let submit_started = Instant::now();
        let wait_infos: Vec<_> = waits
            .iter()
            .map(|(semaphore, stages)| {
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(*semaphore)
                    .stage_mask(*stages)
            })
            .collect();
        let signal_infos: Vec<_> = signals
            .iter()
            .map(|semaphore| {
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(*semaphore)
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            })
            .collect();
        let cmd_infos: Vec<_> = cmds
            .iter()
            .map(|&cmd| vk::CommandBufferSubmitInfo::default().command_buffer(cmd))
            .collect();
        let submit = vk::SubmitInfo2::default()
            .wait_semaphore_infos(&wait_infos)
            .command_buffer_infos(&cmd_infos)
            .signal_semaphore_infos(&signal_infos);
        unsafe {
            device.reset_fences(&[slot.fence])?;
            device
                .queue_submit2(gpu.queue, &[submit], slot.fence)
                .map_err(crate::device::fatal)
                .context("vkQueueSubmit2")?;
        }
        slot.pending_queries = if timestamps { 2 * baked.passes.len() as u32 } else { 0 };
        if let Some(draws) = frame.draws {
            slot.draw_needed = draws.next.into_inner();
            let mut spans = draws.spans.into_inner().unwrap_or_else(|p| p.into_inner());
            spans.sort_by_key(|s| s.index);
            slot.draw_spans = spans;
        }
        self.stats.submit_ms = submit_started.elapsed().as_secs_f32() * 1000.0;
        self.stats.barriers += barrier_count;
        self.stats.frames += 1;
        self.frame += 1;
        Ok(())
    }
}

/// One attachment of a graphics pass, as worked out before recording.
#[derive(Clone, Copy)]
struct Attachment {
    view: vk::ImageView,
    layout: vk::ImageLayout,
    load: vk::AttachmentLoadOp,
    store: vk::AttachmentStoreOp,
    clear: vk::ClearValue,
}

impl Attachment {
    fn info(&self) -> vk::RenderingAttachmentInfo<'static> {
        vk::RenderingAttachmentInfo::default()
            .image_view(self.view)
            .image_layout(self.layout)
            .load_op(self.load)
            .store_op(self.store)
            .clear_value(self.clear)
    }
}

struct Rendering {
    colors: Vec<Attachment>,
    depth: Option<Attachment>,
    /// The depth attachment has a stencil aspect (bound as both).
    stencil: bool,
    area: vk::Extent2D,
}

/// Everything recorded around one pass's payload, decided serially.
struct PassPlan {
    /// Baked order (timestamp pair index).
    index: usize,
    pass: PassId,
    skipped: bool,
    /// Calls the recorder (all but present passes).
    payload: bool,
    barriers: Vec<BarrierDesc>,
    /// Graphics passes: the dynamic rendering scope.
    rendering: Option<Rendering>,
}

/// [`ProfileLevel::Draws`]: one frame's per-draw queries, shared by the
/// recording threads.
struct DrawQueries {
    timestamps: vk::QueryPool,
    /// Null without `pipelineStatisticsQuery`.
    statistics: vk::QueryPool,
    capacity: u32,
    /// The next span's query index (past `capacity`: the spans the pool had
    /// no room for).
    next: AtomicU32,
    spans: Mutex<Vec<Span>>,
}

/// One measured draw or dispatch.
#[derive(Clone, Debug)]
struct Span {
    /// Its query: timestamps `2 * index` and `2 * index + 1`, statistics
    /// `index`.
    index: u32,
    /// Its pass, baked order.
    pass: u32,
    label: Arc<str>,
}

/// The statistics a pipeline-statistics query collects, in the order
/// Vulkan writes them (bit order; [`PassStatistics::from_counts`]).
const STATISTICS_FLAGS: vk::QueryPipelineStatisticFlags = vk::QueryPipelineStatisticFlags::from_raw(
    vk::QueryPipelineStatisticFlags::INPUT_ASSEMBLY_VERTICES.as_raw()
        | vk::QueryPipelineStatisticFlags::INPUT_ASSEMBLY_PRIMITIVES.as_raw()
        | vk::QueryPipelineStatisticFlags::VERTEX_SHADER_INVOCATIONS.as_raw()
        | vk::QueryPipelineStatisticFlags::CLIPPING_INVOCATIONS.as_raw()
        | vk::QueryPipelineStatisticFlags::CLIPPING_PRIMITIVES.as_raw()
        | vk::QueryPipelineStatisticFlags::FRAGMENT_SHADER_INVOCATIONS.as_raw()
        | vk::QueryPipelineStatisticFlags::COMPUTE_SHADER_INVOCATIONS.as_raw(),
);

/// What every pass of one frame records with; shared by the recording
/// threads.
struct FrameRecording<'a> {
    gpu: &'a GpuDevice,
    slot: usize,
    /// The executor's frame number (the checkpoints' markers).
    frame: u64,
    global_set: vk::DescriptorSet,
    bindings: &'a [Option<Binding>],
    /// Null without timestamps.
    queries: vk::QueryPool,
    /// A pipeline statistics query per pass; null without timestamps, the
    /// feature, or at [`ProfileLevel::Draws`].
    statistics: vk::QueryPool,
    /// [`ProfileLevel::Draws`].
    draws: Option<DrawQueries>,
}

impl FrameRecording<'_> {
    /// Timestamps, label, barriers, rendering scope and the payload of one
    /// pass, into `cmd`.
    fn record_pass<R>(
        &self,
        cmd: vk::CommandBuffer,
        plan: &PassPlan,
        name: &str,
        payload: &R,
        record: &mut dyn FnMut(&R, &PassContext<'_>) -> Result<()>,
    ) -> Result<()> {
        let device = &self.gpu.device;
        let timestamp = |at: u32| {
            if self.queries != vk::QueryPool::null() {
                unsafe { device.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, self.queries, at) };
            }
        };
        if !plan.skipped {
            self.gpu.begin_label(cmd, name);
            self.gpu.checkpoint(cmd, checkpoint_marker(self.frame, plan.index));
            emit_barriers(device, cmd, &plan.barriers, self.bindings)?;
        }
        // The pass's time starts after its barriers: their transitions and
        // the wait for the previous pass's tail are not booked to it.
        timestamp(2 * plan.index as u32);
        // Every pass begins and ends its query, a skipped one too, so the
        // pool's results are all available.
        if self.statistics != vk::QueryPool::null() {
            unsafe { device.cmd_begin_query(cmd, self.statistics, plan.index as u32, vk::QueryControlFlags::empty()) };
        }
        if !plan.skipped {
            let mut ctx = PassContext {
                device,
                cmd,
                slot: self.slot,
                pass: plan.pass,
                render_area: vk::Rect2D::default(),
                global_set: self.global_set,
                bindings: self.bindings,
                index: plan.index as u32,
                draws: self.draws.as_ref(),
            };
            match &plan.rendering {
                Some(r) => {
                    let render_area = vk::Rect2D {
                        offset: vk::Offset2D::default(),
                        extent: r.area,
                    };
                    let colors: Vec<_> = r.colors.iter().map(Attachment::info).collect();
                    let depth = r.depth.as_ref().map(Attachment::info);
                    let mut info = vk::RenderingInfo::default()
                        .render_area(render_area)
                        .layer_count(1)
                        .color_attachments(&colors);
                    if let Some(depth) = depth.as_ref() {
                        info = info.depth_attachment(depth);
                        if r.stencil {
                            info = info.stencil_attachment(depth);
                        }
                    }
                    unsafe {
                        device.cmd_begin_rendering(cmd, &info);
                        let viewport = vk::Viewport {
                            x: 0.0,
                            y: 0.0,
                            width: r.area.width as f32,
                            height: r.area.height as f32,
                            min_depth: 0.0,
                            max_depth: 1.0,
                        };
                        device.cmd_set_viewport(cmd, 0, &[viewport]);
                        device.cmd_set_scissor(cmd, 0, &[render_area]);
                    }
                    ctx.render_area = render_area;
                    let result = record(payload, &ctx);
                    unsafe { device.cmd_end_rendering(cmd) };
                    result.with_context(|| format!("recording {name:?}"))?;
                }
                None if plan.payload => record(payload, &ctx).with_context(|| format!("recording {name:?}"))?,
                None => {}
            }
            self.gpu.end_label(cmd);
        }
        if self.statistics != vk::QueryPool::null() {
            unsafe { device.cmd_end_query(cmd, self.statistics, plan.index as u32) };
        }
        timestamp(2 * plan.index as u32 + 1);
        Ok(())
    }
}

/// The layout the graph's sampled access transitions an image to (the
/// layout a descriptor must name). Only `Sampled` reads through a
/// descriptor; `DepthRead` is an attachment and its layout
/// (`DEPTH_STENCIL_READ_ONLY_OPTIMAL`) would be wrong for a depth image
/// that is also sampled.
fn sampled_layout(baked: &BakedGraph, id: ResourceId) -> vk::ImageLayout {
    for pass in &baked.passes {
        for access in &pass.accesses {
            if access.resource == id && matches!(access.role, Role::Sampled(_)) {
                return access.usage.layout;
            }
        }
    }
    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
}

fn emit_barriers(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    barriers: &[BarrierDesc],
    bindings: &[Option<Binding>],
) -> Result<()> {
    if barriers.is_empty() {
        return Ok(());
    }
    let mut images = Vec::new();
    let mut buffers = Vec::new();
    for barrier in barriers {
        match bindings[barrier.resource.index()] {
            Some(Binding::Image(image)) => images.push(
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(barrier.src_stages)
                    .src_access_mask(barrier.src_access)
                    .dst_stage_mask(barrier.dst_stages)
                    .dst_access_mask(barrier.dst_access)
                    .old_layout(barrier.old_layout)
                    .new_layout(barrier.new_layout)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(image.image)
                    .subresource_range(image.range),
            ),
            Some(Binding::Buffer(buffer)) => buffers.push(
                vk::BufferMemoryBarrier2::default()
                    .src_stage_mask(barrier.src_stages)
                    .src_access_mask(barrier.src_access)
                    .dst_stage_mask(barrier.dst_stages)
                    .dst_access_mask(barrier.dst_access)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(buffer.buffer)
                    .offset(buffer.offset)
                    .size(buffer.size),
            ),
            None => bail!("barrier on unbound resource #{}", barrier.resource.0),
        }
    }
    let dependency = vk::DependencyInfo::default()
        .image_memory_barriers(&images)
        .buffer_memory_barriers(&buffers);
    unsafe { device.cmd_pipeline_barrier2(cmd, &dependency) };
    Ok(())
}

impl<R> Drop for Executor<R> {
    fn drop(&mut self) {
        self.gpu.wait_idle();
        self.release_physical();
        self.bindless.destroy(&self.gpu);
        let device = &self.gpu.device;
        for mut slot in self.slots.drain(..) {
            destroy_pass_cmds(device, &mut slot.pass_cmds);
            unsafe {
                device.destroy_command_pool(slot.pool, None);
                device.destroy_fence(slot.fence, None);
                device.destroy_semaphore(slot.image_available, None);
            }
            destroy_queries(device, &mut slot);
        }
    }
}

/// FNV-1a over the reachable resources' ids and names in declaration order.
/// The topology signature excludes names; `set_graph` compares this so a
/// rename re-keys the handles without building a name set every frame.
fn name_hash<R>(graph: &FrameGraph<R>, baked: &BakedGraph) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for (index, resource) in baked.resources.iter().enumerate() {
        if !resource.reachable || resource.physical.is_none() {
            continue;
        }
        hash ^= index as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        let name = graph.resource_name(ResourceId(index as u32)).as_bytes();
        hash ^= name.len() as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        for &byte in name {
            hash ^= byte as u64;
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

/// Spans a slot's draw pools first have room for; they grow to the next
/// power of two above what a frame asked for.
const INITIAL_DRAW_SPANS: u32 = 256;

/// Destroy and create `pool` as `count` queries of `kind`.
fn replace_pool(gpu: &GpuDevice, pool: &mut vk::QueryPool, kind: vk::QueryType, count: u32) -> Result<()> {
    if *pool != vk::QueryPool::null() {
        unsafe { gpu.device.destroy_query_pool(*pool, None) };
        *pool = vk::QueryPool::null();
    }
    let mut info = vk::QueryPoolCreateInfo::default().query_type(kind).query_count(count);
    if kind == vk::QueryType::PIPELINE_STATISTICS {
        info = info.pipeline_statistics(STATISTICS_FLAGS);
    }
    *pool = unsafe { gpu.device.create_query_pool(&info, None) }?;
    Ok(())
}

/// The pools `level` needs for `passes` passes in `slot` (idle): pass
/// timestamps, and either a statistics query per pass (`Passes`) or the
/// draw pools (`Draws`).
fn create_pass_queries(gpu: &GpuDevice, slot: &mut Slot, passes: usize, level: ProfileLevel) -> Result<()> {
    if level == ProfileLevel::Off || gpu.timestamp_period <= 0.0 {
        return Ok(());
    }
    let needed = 2 * passes as u32;
    let device = &gpu.device;
    if slot.query_capacity < needed {
        replace_pool(gpu, &mut slot.queries, vk::QueryType::TIMESTAMP, needed)?;
        slot.query_capacity = needed;
        if slot.statistics != vk::QueryPool::null() {
            unsafe { device.destroy_query_pool(slot.statistics, None) };
            slot.statistics = vk::QueryPool::null();
        }
    }
    let pass_statistics = level == ProfileLevel::Passes && gpu.pipeline_statistics;
    if pass_statistics && slot.statistics == vk::QueryPool::null() {
        replace_pool(
            gpu,
            &mut slot.statistics,
            vk::QueryType::PIPELINE_STATISTICS,
            slot.query_capacity / 2,
        )?;
    } else if !pass_statistics && slot.statistics != vk::QueryPool::null() {
        unsafe { device.destroy_query_pool(slot.statistics, None) };
        slot.statistics = vk::QueryPool::null();
    }
    if level == ProfileLevel::Draws && slot.draw_timestamps == vk::QueryPool::null() {
        create_draw_queries(gpu, slot, INITIAL_DRAW_SPANS)?;
    }
    Ok(())
}

/// `slot`'s (idle) draw pools, with room for `capacity` spans.
fn create_draw_queries(gpu: &GpuDevice, slot: &mut Slot, capacity: u32) -> Result<()> {
    replace_pool(gpu, &mut slot.draw_timestamps, vk::QueryType::TIMESTAMP, 2 * capacity)?;
    if gpu.pipeline_statistics {
        replace_pool(
            gpu,
            &mut slot.draw_statistics,
            vk::QueryType::PIPELINE_STATISTICS,
            capacity,
        )?;
    }
    slot.draw_capacity = capacity;
    slot.draw_needed = 0;
    Ok(())
}

/// Every query pool of `slot` (idle), and what its last submit wrote.
fn destroy_queries(device: &ash::Device, slot: &mut Slot) {
    for pool in [
        &mut slot.queries,
        &mut slot.statistics,
        &mut slot.draw_timestamps,
        &mut slot.draw_statistics,
    ] {
        if *pool != vk::QueryPool::null() {
            unsafe { device.destroy_query_pool(*pool, None) };
            *pool = vk::QueryPool::null();
        }
    }
    slot.query_capacity = 0;
    slot.pending_queries = 0;
    slot.draw_capacity = 0;
    slot.draw_needed = 0;
    slot.draw_spans.clear();
}

/// The queries `slot`'s last submit wrote (its fence has signalled), as a
/// frame; each pass's time is also added to `accum`. `None` if the pass
/// timestamps could not be read.
fn read_queries(gpu: &GpuDevice, slot: &Slot, accum: &mut [(f64, u64)]) -> Option<GpuFrame> {
    let device = &gpu.device;
    let period = gpu.timestamp_period as f64;
    let ms = |pair: &[u64; 2]| pair[1].saturating_sub(pair[0]) as f64 * period / 1.0e6;
    let mut data = vec![0u64; slot.pending_queries as usize];
    unsafe { device.get_query_pool_results(slot.queries, 0, &mut data, vk::QueryResultFlags::TYPE_64) }.ok()?;
    let mut frame = GpuFrame::default();
    for (pass, pair) in data.as_chunks::<2>().0.iter().enumerate() {
        let t = ms(pair);
        frame.passes.push(t as f32);
        if let Some(accum) = accum.get_mut(pass) {
            accum.0 += t;
            accum.1 += 1;
        }
    }
    let passes = frame.passes.len();
    if slot.statistics != vk::QueryPool::null() {
        // One element per query: its counters.
        let mut counts = vec![[0u64; PassStatistics::COUNTERS]; passes];
        let read =
            unsafe { device.get_query_pool_results(slot.statistics, 0, &mut counts, vk::QueryResultFlags::TYPE_64) };
        if read.is_ok() {
            frame.statistics = counts.into_iter().map(PassStatistics::from_counts).collect();
        }
    }
    // Spans hold the query indices 0..len, every one written.
    let spans = slot.draw_spans.len();
    if spans > 0 {
        let mut stamps = vec![0u64; 2 * spans];
        let read = unsafe {
            device.get_query_pool_results(slot.draw_timestamps, 0, &mut stamps, vk::QueryResultFlags::TYPE_64)
        };
        if read.is_err() {
            return Some(frame);
        }
        let mut counts = vec![[0u64; PassStatistics::COUNTERS]; spans];
        let counted = slot.draw_statistics != vk::QueryPool::null()
            && unsafe {
                device.get_query_pool_results(slot.draw_statistics, 0, &mut counts, vk::QueryResultFlags::TYPE_64)
            }
            .is_ok();
        let mut shaders: BTreeMap<(u32, Arc<str>), ShaderSample> = BTreeMap::new();
        for (span, pair) in slot.draw_spans.iter().zip(stamps.as_chunks::<2>().0) {
            let sample = shaders
                .entry((span.pass, span.label.clone()))
                .or_insert_with(|| ShaderSample {
                    pass: span.pass,
                    label: span.label.clone(),
                    draws: 0,
                    ms: 0.0,
                    statistics: PassStatistics::default(),
                });
            sample.draws += 1;
            sample.ms += ms(pair) as f32;
            if counted {
                sample.statistics += PassStatistics::from_counts(counts[span.index as usize]);
            }
        }
        frame.shaders = shaders.into_values().collect();
        if counted {
            // Two statistics queries cannot be active at once: at `Draws` a
            // pass's counters are its spans' sum.
            frame.statistics = vec![PassStatistics::default(); passes];
            for s in &frame.shaders {
                if let Some(total) = frame.statistics.get_mut(s.pass as usize) {
                    *total += s.statistics;
                }
            }
        }
    }
    Some(frame)
}

fn destroy_pass_cmds(device: &ash::Device, cmds: &mut Vec<(vk::CommandPool, vk::CommandBuffer)>) {
    for (pool, _) in cmds.drain(..) {
        unsafe { device.destroy_command_pool(pool, None) };
    }
}

/// A pass's checkpoint marker: the frame above the low 16 bits, the pass's
/// place in baked order plus one below (a marker is never zero).
fn checkpoint_marker(frame: u64, pass: usize) -> usize {
    ((frame as usize) << 16) | ((pass + 1) & 0xffff)
}

/// The frame and the pass (baked order) of a marker.
fn checkpoint_pass(marker: usize) -> (u64, Option<usize>) {
    ((marker >> 16) as u64, (marker & 0xffff).checked_sub(1))
}

/// How long a frame fence may take before the GPU is considered hung.
const FENCE_TIMEOUT_NS: u64 = 5_000_000_000;

/// Wait for a frame fence, bounded: a hung GPU becomes an error (the render
/// thread exits) instead of an unbounded wait that would also block `stop`.
fn wait_fence(gpu: &GpuDevice, fence: vk::Fence) -> Result<()> {
    match unsafe { gpu.device.wait_for_fences(&[fence], true, FENCE_TIMEOUT_NS) } {
        Ok(()) => Ok(()),
        Err(vk::Result::TIMEOUT) => {
            gpu.mark_hung();
            bail!("the GPU did not finish a frame within 5 s (hang)")
        }
        Err(err) => Err(crate::device::fatal(err)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_markers_round_trip() {
        for (frame, pass) in [(0u64, 0usize), (1, 41), (123_456, 300), (1 << 40, 65_534)] {
            let marker = checkpoint_marker(frame, pass);
            assert_ne!(marker, 0);
            assert_eq!(checkpoint_pass(marker), (frame, Some(pass)));
        }
        assert_eq!(checkpoint_pass(0), (0, None));
    }

    #[test]
    fn device_loss_is_found_through_fatal_and_question_mark() {
        let fatal = crate::device::fatal(vk::Result::ERROR_DEVICE_LOST).context("waiting for a frame fence");
        assert!(crate::device::is_device_lost(&fatal));
        assert!(format!("{fatal:#}").contains("Vulkan device lost"));
        let raw = (|| -> Result<()> { Err(vk::Result::ERROR_DEVICE_LOST)? })().context("vkResetFences");
        assert!(crate::device::is_device_lost(&raw.unwrap_err()));
        let other = crate::device::fatal(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
        assert!(!crate::device::is_device_lost(&other));
    }
}
