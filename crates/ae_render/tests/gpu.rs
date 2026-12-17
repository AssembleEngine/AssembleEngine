//! Headless GPU tests (ignored by default: they need a Vulkan
//! 1.3 device). Run with
//! `cargo test -p ae_render --test gpu -- --ignored --test-threads=1`.
//! Every test runs with validation (including synchronization validation)
//! and fails on any validation error or warning.

use ae_framegraph::{BakeOptions, BufferDesc, FrameGraph, ImageDesc, PassKind, ResourceClass, ShaderStage};

#[allow(dead_code)]
#[path = "support/demo.rs"]
mod demo;
#[path = "support/drivers.rs"]
mod drivers;

use demo::{DemoOutput, DemoRenderer, build_demo_graph};

use ae_render::device::{GpuDevice, GpuInstance};

use ae_render::executor::{Binding, BufferBinding, Executor, ExecutorConfig, ImageBinding};

use ae_render::memory::{OwnedBuffer, OwnedImage};

use ash::vk;

use gpu_allocator::MemoryLocation;

use std::sync::Arc;

fn gpu() -> Arc<GpuDevice> {
    drivers::keep_loaded();
    let instance = Arc::new(GpuInstance::new(&[], Some(true)).expect("Vulkan instance"));
    assert!(instance.validation, "these tests need VK_LAYER_KHRONOS_validation");
    Arc::new(GpuDevice::new(instance, None).expect("Vulkan device"))
}

/// A graph with one sampled image, for the bindless rebake test.
fn one_sampled_graph(extent: u32) -> FrameGraph<()> {
    let mut graph = FrameGraph::<()>::new();
    let tex = graph.image(
        "tex",
        ImageDesc::color_2d(vk::Format::R8G8B8A8_UNORM, extent, extent, vk::ImageUsageFlags::SAMPLED),
        ResourceClass::Persistent,
    );
    graph
        .pass("sample", PassKind::Compute, ())
        .sampled(tex, ShaderStage::Compute)
        .root();
    graph
}

#[test]
#[ignore]
fn graph_handles_survive_resize_and_rebake() {
    let gpu = gpu();
    let mut executor = Executor::<()>::new(gpu.clone(), ExecutorConfig::default()).unwrap();
    executor.set_graph(one_sampled_graph(4)).unwrap();
    assert_eq!(executor.graph_index("tex"), Some([Some(3), None, None]));
    // Same topology: no rebake, same index.
    assert!(!executor.set_graph(one_sampled_graph(4)).unwrap());
    assert_eq!(executor.graph_index("tex"), Some([Some(3), None, None]));
    // A resize rebakes and recreates the physical image; the name keeps
    // its index.
    assert!(executor.set_graph(one_sampled_graph(8)).unwrap());
    assert_eq!(executor.graph_index("tex"), Some([Some(3), None, None]));
    // A second resource takes the next index in declaration order.
    let mut graph = one_sampled_graph(8);
    let other = graph.image(
        "other",
        ImageDesc::color_2d(vk::Format::R8G8B8A8_UNORM, 8, 8, vk::ImageUsageFlags::SAMPLED),
        ResourceClass::Persistent,
    );
    graph
        .pass("sample2", PassKind::Compute, ())
        .sampled(other, ShaderStage::Compute)
        .root();
    assert!(executor.set_graph(graph.clone()).unwrap());
    assert_eq!(executor.graph_index("tex"), Some([Some(3), None, None]));
    assert_eq!(executor.graph_index("other"), Some([Some(4), None, None]));
    // A rename with the same topology re-keys the handles without a rebake
    // (names are not in the signature; the cached name hash catches it).
    let mut renamed = graph;
    renamed.resources[0].name = "renamed".into();
    assert!(!executor.set_graph(renamed).unwrap());
    assert!(executor.graph_index("renamed").is_some());
    assert_eq!(executor.graph_index("tex"), None);
    assert_eq!(executor.graph_index("other"), Some([Some(4), None, None]));
    assert_clean(&gpu);
}

fn assert_clean(gpu: &GpuDevice) {
    let counters = &gpu.instance.counters;
    assert_eq!(
        (counters.errors(), counters.warnings()),
        (0, 0),
        "validation errors/warnings (see stderr)"
    );
}

/// Destroy the test's device, which must be the last handle to it, and
/// return the validation (errors, warnings) with the teardown's included:
/// objects still alive then are reported only there, after [`assert_clean`]
/// can look.
fn counts_after_teardown(gpu: Arc<GpuDevice>) -> (u64, u64) {
    let instance = gpu.instance.clone();
    assert_eq!(Arc::strong_count(&gpu), 1, "something still holds the device");
    drop(gpu);
    (instance.counters.errors(), instance.counters.warnings())
}

fn fnv(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in bytes {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    hash
}

/// Render the demo graph offscreen for `frames` frames and return the
/// readback bytes of the last one.
fn run_demo(
    gpu: &Arc<GpuDevice>,
    extent: vk::Extent2D,
    bake: BakeOptions,
    frames: usize,
    profile: bool,
    text: bool,
) -> (Vec<u8>, usize) {
    run_demo_with(gpu, extent, bake, frames, profile, text, &mut |_, _| {})
}

/// [`run_demo`] with `before(frame, executor)` called before each frame's
/// `begin_frame` (the graph is baked by then).
fn run_demo_with(
    gpu: &Arc<GpuDevice>,
    extent: vk::Extent2D,
    bake: BakeOptions,
    frames: usize,
    profile: bool,
    text: bool,
    before: &mut dyn FnMut(usize, &mut Executor<demo::DemoPass>),
) -> (Vec<u8>, usize) {
    let config = ExecutorConfig {
        frames_in_flight: 2,
        profile,
        bake,
        record_threads: 1,
    };
    let mut executor = Executor::new(gpu.clone(), config).unwrap();
    let (graph, resources) = build_demo_graph(extent, DemoOutput::Readback);
    let target_desc = match graph.resources[resources.target.index()].desc {
        ae_framegraph::ResourceDesc::Image(desc) => desc,
        _ => unreachable!(),
    };
    let readback_id = resources.readback.unwrap();
    let size = extent.width as u64 * extent.height as u64 * 4;
    let mut target = OwnedImage::new(gpu, target_desc, "demo target").unwrap();
    let mut readback = OwnedBuffer::new(
        gpu,
        BufferDesc {
            size,
            usage: vk::BufferUsageFlags::TRANSFER_DST,
        },
        MemoryLocation::GpuToCpu,
        "demo readback",
    )
    .unwrap();
    assert!(executor.set_graph(graph).unwrap());
    let physical = executor.baked().unwrap().physical.len();
    let renderer = DemoRenderer::new(gpu.clone(), executor.bindless_mut(), target_desc.format).unwrap();
    let mut renderer = if text { renderer.with_text().unwrap() } else { renderer };
    let target_binding = Binding::Image(ImageBinding {
        initial: vk::ImageLayout::UNDEFINED,
        image: target.image,
        view: target.view,
        format: target_desc.format,
        extent,
        range: target.range(),
        identity: 1 << 48,
        sampled: None,
        storage: None,
    });
    let readback_binding = Binding::Buffer(BufferBinding {
        buffer: readback.buffer,
        offset: 0,
        size,
        identity: (1 << 48) + 1,
        storage: None,
    });
    let mut params = OwnedBuffer::new(
        gpu,
        BufferDesc {
            size: demo::PARAMS_BYTES,
            usage: vk::BufferUsageFlags::TRANSFER_SRC,
        },
        MemoryLocation::CpuToGpu,
        "demo params",
    )
    .unwrap();
    params.mapped().unwrap()[..16].copy_from_slice(&demo::params_bytes([1.0, 0.8, 0.5, 1.0]));
    let params_binding = Binding::Buffer(BufferBinding {
        buffer: params.buffer,
        offset: 0,
        size: 16,
        identity: (1 << 48) + 2,
        storage: None,
    });
    let params_id = resources.params_staging;
    let target_id = resources.target;
    let mut last = None;
    for frame in 0..frames {
        before(frame, &mut executor);
        let token = executor.begin_frame().unwrap();
        executor
            .execute(
                token,
                &mut renderer,
                &|resource| {
                    if resource == target_id {
                        Some(target_binding)
                    } else if resource == readback_id {
                        Some(readback_binding)
                    } else if resource == params_id {
                        Some(params_binding)
                    } else {
                        None
                    }
                },
                &[],
                &[],
            )
            .unwrap();
        last = Some(token);
    }
    executor.wait(last.unwrap()).unwrap();
    let bytes = readback.mapped().expect("host-visible readback").to_vec();
    let stats = executor.stats();
    assert_eq!(stats.bakes, 1);
    assert_eq!(stats.frames, frames as u64);
    if profile {
        assert_eq!(stats.pass_gpu_ms.len(), 9, "one timing per baked pass");
        assert!(
            stats.pass_gpu_ms.iter().any(|ms| *ms > 0.0),
            "timestamps were read back"
        );
    }
    drop(renderer);
    drop(executor);
    target.destroy(gpu);
    readback.destroy(gpu);
    params.destroy(gpu);
    let _ = ResourceClass::External;
    let _ = ImageDesc::extent;
    (bytes, physical)
}

#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn demo_graph_renders_validation_clean_and_aliasing_is_invisible() {
    let gpu = gpu();
    let extent = vk::Extent2D {
        width: 256,
        height: 128,
    };
    let (aliased, aliased_physical) = run_demo(&gpu, extent, BakeOptions { aliasing: true }, 5, true, false);
    let (plain, plain_physical) = run_demo(&gpu, extent, BakeOptions { aliasing: false }, 5, true, false);
    // R5: profiling changes no rendering behaviour.
    let (unprofiled, _) = run_demo(&gpu, extent, BakeOptions { aliasing: true }, 5, false, false);
    assert_eq!(fnv(&unprofiled), fnv(&aliased), "profiling must not change the image");
    assert!(
        aliased_physical < plain_physical,
        "{aliased_physical} vs {plain_physical}"
    );
    assert_eq!(fnv(&aliased), fnv(&plain), "aliasing must not change the image");
    // The image is not blank: the left (blurred) and right (inverted, tinted)
    // halves differ, and the triangle shows up against the background.
    let pixel = |x: u32, y: u32| {
        let at = ((y * extent.width + x) * 4) as usize;
        [aliased[at], aliased[at + 1], aliased[at + 2]]
    };
    assert_ne!(pixel(64, 80), pixel(192, 80));
    assert_ne!(pixel(64, 80), pixel(4, 4));
    assert_clean(&gpu);
}

/// F8's path: profiling switched between frames of a baked graph, off →
/// per draw → per pass → off, validation clean (a per-draw statistics query
/// inside a pass's would not be), with the same image as never profiling.
/// Off reads nothing back; per draw names each span's shader and sums its
/// counters into its pass; per pass has no shaders.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn profile_levels_switch_between_frames_validation_clean() {
    use ae_render::profile::{GpuFrame, ProfileLevel};
    let gpu = gpu();
    let extent = vk::Extent2D {
        width: 256,
        height: 128,
    };
    let bake = BakeOptions { aliasing: true };
    let (plain, _) = run_demo(&gpu, extent, bake, 16, false, false);
    let mut read: Vec<(ProfileLevel, Vec<GpuFrame>)> = Vec::new();
    let (switched, _) = run_demo_with(&gpu, extent, bake, 16, false, false, &mut |frame, executor| {
        let level = [
            ProfileLevel::Off,
            ProfileLevel::Draws,
            ProfileLevel::Passes,
            ProfileLevel::Off,
        ][frame / 4];
        if level != executor.profile() {
            // What was read at the old level; a switch drops the rest.
            read.push((executor.profile(), executor.take_gpu_detail()));
            executor.set_profile(level).unwrap();
            assert_eq!(executor.profile(), level);
        }
        if frame == 15 {
            read.push((level, executor.take_gpu_detail()));
        }
    });
    assert_eq!(fnv(&switched), fnv(&plain), "profiling must not change the image");
    let levels: Vec<ProfileLevel> = read.iter().map(|(l, _)| *l).collect();
    assert_eq!(
        levels,
        [
            ProfileLevel::Off,
            ProfileLevel::Draws,
            ProfileLevel::Passes,
            ProfileLevel::Off
        ]
    );
    assert!(read[0].1.is_empty() && read[3].1.is_empty(), "off reads nothing back");
    let draws = &read[1].1;
    assert!(!draws.is_empty(), "per-draw frames were read back");
    for frame in draws {
        assert_eq!(frame.passes.len(), 9, "one time per baked pass");
        let mut labels: Vec<&str> = frame.shaders.iter().map(|s| &*s.label).collect();
        labels.sort_unstable();
        labels.dedup();
        assert_eq!(labels, ["composite", "filter", "triangle"], "{:?}", frame.shaders);
        assert!(frame.shaders.iter().all(|s| s.draws == 1), "{:?}", frame.shaders);
        if gpu.pipeline_statistics {
            let triangle = frame.shaders.iter().find(|s| &*s.label == "triangle").unwrap();
            assert!(triangle.statistics.vertex_invocations >= 3, "{triangle:?}");
            assert!(triangle.statistics.fragment_invocations > 0, "{triangle:?}");
            let filter = frame.shaders.iter().find(|s| &*s.label == "filter").unwrap();
            assert!(filter.statistics.compute_invocations > 0, "{filter:?}");
            // A pass's counters are its spans' sum.
            let pass = triangle.pass as usize;
            assert_eq!(frame.statistics[pass], triangle.statistics);
        }
    }
    let passes = &read[2].1;
    assert!(!passes.is_empty(), "per-pass frames were read back");
    for frame in passes {
        assert_eq!(frame.passes.len(), 9);
        assert!(frame.shaders.is_empty(), "per pass measures no draws");
        assert_eq!(frame.statistics.len(), if gpu.pipeline_statistics { 9 } else { 0 });
    }
    assert_clean(&gpu);
}

#[test]
#[ignore = "needs a Vulkan 1.3 GPU and installed sans-serif fonts"]
fn parley_text_renders_in_screen_and_world_space() {
    let gpu = gpu();
    let extent = vk::Extent2D {
        width: 512,
        height: 256,
    };
    let (plain, _) = run_demo(&gpu, extent, BakeOptions::default(), 2, false, false);
    let (text, _) = run_demo(&gpu, extent, BakeOptions::default(), 2, false, true);
    let row_bytes = extent.width as usize * 4;
    for (top, bottom) in [(20, 100), (135, 210)] {
        let range = top * row_bytes..bottom * row_bytes;
        let changed = plain[range.clone()]
            .as_chunks::<4>()
            .0
            .iter()
            .zip(text[range].as_chunks::<4>().0)
            .filter(|(before, after)| before[..3] != after[..3])
            .count();
        assert!(
            changed > 100,
            "only {changed} changed pixels between rows {top} and {bottom}"
        );
    }
    assert_clean(&gpu);
}

/// The messenger really counts: an invalid create-info (size 0) is caught.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn validation_counters_catch_errors() {
    let gpu = gpu();
    let info = vk::BufferCreateInfo::default()
        .size(0)
        .usage(vk::BufferUsageFlags::TRANSFER_DST);
    eprintln!("(an intentional validation error follows)");
    if let Ok(buffer) = unsafe { gpu.device.create_buffer(&info, None) } {
        unsafe { gpu.device.destroy_buffer(buffer, None) };
    }
    assert!(gpu.instance.counters.errors() > 0, "validation layer did not report");
}

/// Synchronization validation is on: two unsynchronized writes to one buffer
/// in a command buffer are a reported hazard. (Proves the clean runs above
/// mean something.)
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn sync_validation_catches_hazards() {
    let gpu = gpu();
    let device = &gpu.device;
    let mut buffer = OwnedBuffer::new(
        &gpu,
        BufferDesc {
            size: 256,
            usage: vk::BufferUsageFlags::TRANSFER_DST,
        },
        MemoryLocation::GpuOnly,
        "hazard",
    )
    .unwrap();
    unsafe {
        let pool = device
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(gpu.queue_family),
                None,
            )
            .unwrap();
        let cmd = device
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(1),
            )
            .unwrap()[0];
        device
            .begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
            .unwrap();
        device.cmd_fill_buffer(cmd, buffer.buffer, 0, 256, 1);
        device.cmd_fill_buffer(cmd, buffer.buffer, 0, 256, 2);
        device.end_command_buffer(cmd).unwrap();
        let cmds = [cmd];
        let submit = vk::SubmitInfo::default().command_buffers(&cmds);
        eprintln!("(an intentional hazard follows)");
        device.queue_submit(gpu.queue, &[submit], vk::Fence::null()).unwrap();
        device.queue_wait_idle(gpu.queue).unwrap();
        device.destroy_command_pool(pool, None);
    }
    buffer.destroy(&gpu);
    assert!(
        gpu.instance.counters.errors() + gpu.instance.counters.warnings() > 0,
        "synchronization validation did not report the WAW hazard"
    );
}

/// First use of an image with `ColorAttachment(Load)` (layout `UNDEFINED`,
/// nothing to load) clears it, so the first frame is deterministic; later
/// frames really load (the contents survive).
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn first_use_load_becomes_a_clear() {
    use ae_framegraph::{FrameGraph, LoadOp, PassKind, ResourceId, Role};
    use ae_render::executor::{PassContext, Recorder};

    const CLEAR: [f32; 4] = [0.25, 0.5, 0.75, 1.0];
    struct Paint {
        canvas: ResourceId,
        readback: ResourceId,
    }
    impl Recorder<u8> for Paint {
        fn clear_color(&self, _pass: &u8, _resource: ResourceId) -> [f32; 4] {
            CLEAR
        }
        fn record(&mut self, pass: &u8, ctx: &PassContext<'_>) -> anyhow::Result<()> {
            if *pass == 1 {
                demo::record_readback(ctx, ctx.image(self.canvas)?, ctx.buffer(self.readback)?);
            }
            Ok(())
        }
    }

    let gpu = gpu();
    let extent = vk::Extent2D { width: 8, height: 8 };
    let desc = ImageDesc::color_2d(
        vk::Format::R8G8B8A8_UNORM,
        extent.width,
        extent.height,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
    );
    let size = 8 * 8 * 4;
    let buffer_desc = BufferDesc {
        size,
        usage: vk::BufferUsageFlags::TRANSFER_DST,
    };
    let mut graph = FrameGraph::<u8>::new();
    let canvas = graph.image("canvas", desc, ResourceClass::External);
    let readback = graph.buffer("readback", buffer_desc, ResourceClass::External);
    // The paint pass draws nothing: whatever the attachment holds afterwards
    // comes from its load op.
    graph
        .pass("paint", PassKind::Graphics, 0)
        .color(canvas, LoadOp::Load)
        .id();
    graph
        .pass("copy", PassKind::Transfer, 1)
        .access(canvas, Role::TransferSrc)
        .access(readback, Role::TransferDst)
        .id();
    graph
        .pass("host read", PassKind::Transfer, 2)
        .access(readback, Role::HostRead)
        .root()
        .id();

    let mut image = OwnedImage::new(&gpu, desc, "canvas").unwrap();
    let mut buffer = OwnedBuffer::new(&gpu, buffer_desc, MemoryLocation::GpuToCpu, "readback").unwrap();
    let bindings = [
        Binding::Image(ImageBinding {
            initial: vk::ImageLayout::UNDEFINED,
            image: image.image,
            view: image.view,
            format: desc.format,
            extent,
            range: image.range(),
            identity: 1 << 48,
            sampled: None,
            storage: None,
        }),
        Binding::Buffer(BufferBinding {
            buffer: buffer.buffer,
            offset: 0,
            size,
            identity: (1 << 48) + 1,
            storage: None,
        }),
    ];
    let mut executor = Executor::new(gpu.clone(), ExecutorConfig::default()).unwrap();
    executor.set_graph(graph).unwrap();
    let mut recorder = Paint { canvas, readback };
    let expected: Vec<u8> = CLEAR.iter().map(|c| (c * 255.0).round() as u8).collect();
    for frame in 0..3 {
        let token = executor.begin_frame().unwrap();
        executor
            .execute(
                token,
                &mut recorder,
                &|resource| bindings.get(resource.index()).copied(),
                &[],
                &[],
            )
            .unwrap();
        executor.wait(token).unwrap();
        let bytes = buffer.mapped().unwrap();
        for (index, pixel) in bytes.chunks(4).enumerate() {
            let close = pixel.iter().zip(&expected).all(|(a, b)| a.abs_diff(*b) <= 1);
            assert!(close, "frame {frame}, pixel {index}: {pixel:?} vs {expected:?}");
        }
    }
    drop(executor);
    image.destroy(&gpu);
    buffer.destroy(&gpu);
    assert_clean(&gpu);
}

/// Depth and multiple render targets through the graph. Three passes share
/// one transient depth buffer: `near` clears it and draws red on the left
/// half at depth 0.3 into two colour targets; `far` loads both targets and
/// the depth, draws green everywhere at 0.6 (hidden on the left) and a blue
/// square at 0.1; `decal` tests against the depth read-only and paints white
/// at 0.45 over the bottom half (only where the far green is). Target 1 gets
/// half of each colour from the two MRT passes and nothing from `decal`.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn depth_and_multiple_targets() {
    depth_and_multiple_targets_with(vk::Format::D32_SFLOAT, 1);
    depth_and_multiple_targets_with(vk::Format::D32_SFLOAT, 3);
}

/// The same with a combined depth-stencil format (stencil attachment bound,
/// barriers over both aspects).
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn depth_stencil_and_multiple_targets() {
    depth_and_multiple_targets_with(vk::Format::D32_SFLOAT_S8_UINT, 1);
    depth_and_multiple_targets_with(vk::Format::D32_SFLOAT_S8_UINT, 3);
}

/// With `record_threads > 1` the passes are recorded in parallel (one
/// command buffer each): the same pixels.
fn depth_and_multiple_targets_with(depth_format: vk::Format, record_threads: usize) {
    use ae_framegraph::{FrameGraph, LoadOp, PassKind, ResourceId, Role};
    use ae_render::executor::{PassContext, Recorder, SharedRecorder};
    use ae_render::pipeline::{self, Blend, DepthState, GraphicsDesc};

    const FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;
    const SIZE: u32 = 32;
    #[derive(Clone, Copy)]
    #[repr(C)]
    struct Rect {
        rect: [f32; 4],
        color: [f32; 4],
        depth: [f32; 4],
    }
    let rect = |rect: [f32; 4], color: [f32; 3], depth: f32| Rect {
        rect,
        color: [color[0], color[1], color[2], 1.0],
        depth: [depth, 0.0, 0.0, 0.0],
    };
    let red = rect([-1.0, -1.0, 0.0, 1.0], [1.0, 0.0, 0.0], 0.3);
    let green = rect([-1.0, -1.0, 1.0, 1.0], [0.0, 1.0, 0.0], 0.6);
    let blue = rect([-0.75, -0.75, -0.25, -0.25], [0.0, 0.0, 1.0], 0.1);
    let white = rect([-1.0, 0.0, 1.0, 1.0], [1.0, 1.0, 1.0], 0.45);

    struct Draw {
        mrt: vk::Pipeline,
        decal: vk::Pipeline,
        layout: vk::PipelineLayout,
        targets: [ResourceId; 2],
        readback: ResourceId,
        rects: [Vec<Rect>; 3],
    }
    impl Recorder<u8> for Draw {
        fn record(&mut self, pass: &u8, ctx: &PassContext<'_>) -> anyhow::Result<()> {
            SharedRecorder::record(self, pass, ctx)
        }

        fn shared(&self) -> Option<Box<dyn SharedRecorder<u8> + '_>> {
            Some(Box::new(self))
        }
    }
    impl SharedRecorder<u8> for &Draw {
        fn record(&self, pass: &u8, ctx: &PassContext<'_>) -> anyhow::Result<()> {
            SharedRecorder::record(*self, pass, ctx)
        }
    }
    impl SharedRecorder<u8> for Draw {
        fn record(&self, pass: &u8, ctx: &PassContext<'_>) -> anyhow::Result<()> {
            let d = ctx.device;
            match *pass {
                0..=2 => unsafe {
                    let (pipeline, label) = if *pass == 2 {
                        (self.decal, "decal")
                    } else {
                        (self.mrt, "mrt")
                    };
                    d.cmd_bind_pipeline(ctx.cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
                    for r in &self.rects[*pass as usize] {
                        d.cmd_push_constants(
                            ctx.cmd,
                            self.layout,
                            vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                            0,
                            pipeline::push_bytes(r),
                        );
                        ctx.span(label, || d.cmd_draw(ctx.cmd, 6, 1, 0, 0));
                    }
                },
                3 => {
                    let buffer = ctx.buffer(self.readback)?;
                    for (index, target) in self.targets.iter().enumerate() {
                        let image = ctx.image(*target)?;
                        let region = vk::BufferImageCopy::default()
                            .buffer_offset((index as u32 * SIZE * SIZE * 4) as u64)
                            .image_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .image_extent(vk::Extent3D {
                                width: SIZE,
                                height: SIZE,
                                depth: 1,
                            });
                        unsafe {
                            d.cmd_copy_image_to_buffer(
                                ctx.cmd,
                                image.image,
                                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                                buffer.buffer,
                                &[region],
                            )
                        };
                    }
                }
                _ => {}
            }
            Ok(())
        }
    }

    let gpu = gpu();
    let extent = vk::Extent2D {
        width: SIZE,
        height: SIZE,
    };
    let color = ImageDesc::color_2d(
        FORMAT,
        SIZE,
        SIZE,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
    );
    let bytes = (SIZE * SIZE * 4) as u64;
    let buffer_desc = BufferDesc {
        size: 2 * bytes,
        usage: vk::BufferUsageFlags::TRANSFER_DST,
    };
    let mut graph = FrameGraph::<u8>::new();
    let t0 = graph.image("target 0", color, ResourceClass::External);
    let t1 = graph.image("target 1", color, ResourceClass::External);
    let readback = graph.buffer("readback", buffer_desc, ResourceClass::External);
    let depth = graph.image(
        "depth",
        ImageDesc::depth_2d(depth_format, SIZE, SIZE, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT),
        ResourceClass::Persistent,
    );
    graph
        .pass("near", PassKind::Graphics, 0)
        .color(t0, LoadOp::Clear)
        .color(t1, LoadOp::Clear)
        .depth(depth, LoadOp::Clear)
        .id();
    graph
        .pass("far", PassKind::Graphics, 1)
        .color(t0, LoadOp::Load)
        .color(t1, LoadOp::Load)
        .depth(depth, LoadOp::Load)
        .id();
    graph
        .pass("decal", PassKind::Graphics, 2)
        .color(t0, LoadOp::Load)
        .depth_read(depth)
        .id();
    graph
        .pass("copy", PassKind::Transfer, 3)
        .access(t0, Role::TransferSrc)
        .access(t1, Role::TransferSrc)
        .discard(readback, Role::TransferDst)
        .id();
    graph
        .pass("host read", PassKind::Transfer, 4)
        .access(readback, Role::HostRead)
        .root()
        .id();

    let device = &gpu.device;
    let stages = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
    let layout = pipeline::pipeline_layout(device, &[], std::mem::size_of::<Rect>() as u32, stages).unwrap();
    let vertex = include_bytes!(concat!(env!("OUT_DIR"), "/test_rect.vert.spv"));
    let make = |fragment: &[u8], formats: &[vk::Format], write| {
        let depth = Some(DepthState {
            format: depth_format,
            write,
            compare: vk::CompareOp::LESS,
        });
        let desc = GraphicsDesc {
            vertex,
            fragment,
            layout,
            color_formats: formats,
            depth,
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            blend: Blend::Off,
            glow_blend: Blend::Off,
        };
        pipeline::graphics_pipeline(&gpu, &desc).unwrap()
    };
    let mrt = make(
        include_bytes!(concat!(env!("OUT_DIR"), "/test_mrt.frag.spv")),
        &[FORMAT, FORMAT],
        true,
    );
    let decal = make(
        include_bytes!(concat!(env!("OUT_DIR"), "/test_flat.frag.spv")),
        &[FORMAT],
        false,
    );

    let mut images = [
        OwnedImage::new(&gpu, color, "target 0").unwrap(),
        OwnedImage::new(&gpu, color, "target 1").unwrap(),
    ];
    let mut buffer = OwnedBuffer::new(&gpu, buffer_desc, MemoryLocation::GpuToCpu, "readback").unwrap();
    let image_binding = |image: &OwnedImage, identity| {
        Binding::Image(ImageBinding {
            initial: vk::ImageLayout::UNDEFINED,
            image: image.image,
            view: image.view,
            format: FORMAT,
            extent,
            range: image.range(),
            identity,
            sampled: None,
            storage: None,
        })
    };
    let bindings = [
        image_binding(&images[0], 1 << 48),
        image_binding(&images[1], (1 << 48) + 1),
        Binding::Buffer(BufferBinding {
            buffer: buffer.buffer,
            offset: 0,
            size: 2 * bytes,
            identity: (1 << 48) + 2,
            storage: None,
        }),
    ];
    let mut executor = Executor::new(
        gpu.clone(),
        ExecutorConfig {
            record_threads,
            ..ExecutorConfig::default()
        },
    )
    .unwrap();
    executor.set_graph(graph).unwrap();
    // On the threads, also per draw: the spans take their queries from one
    // counter across the passes' threads.
    if record_threads > 1 {
        executor.set_profile(ae_render::profile::ProfileLevel::Draws).unwrap();
    }
    let mut recorder = Draw {
        mrt,
        decal,
        layout,
        targets: [t0, t1],
        readback,
        rects: [vec![red], vec![green, blue], vec![white]],
    };
    for frame in 0..3 {
        let token = executor.begin_frame().unwrap();
        executor
            .execute(
                token,
                &mut recorder,
                &|resource| bindings.get(resource.index()).copied(),
                &[],
                &[],
            )
            .unwrap();
        executor.wait(token).unwrap();
        let data = buffer.mapped().unwrap();
        let pixel = |target: u32, x: u32, y: u32| {
            let at = (target as u64 * bytes) as usize + ((y * SIZE + x) * 4) as usize;
            [data[at], data[at + 1], data[at + 2]]
        };
        // Clip y = -1 is the top row. Blue square: x, y in [4, 12).
        let (top, bottom, left, right) = (6, 24, 6, 24);
        assert_eq!(pixel(0, left, top), [0, 0, 255], "frame {frame}: blue in front of red");
        assert_eq!(pixel(0, 2, top), [255, 0, 0], "frame {frame}: red hides far green");
        assert_eq!(
            pixel(0, right, top),
            [0, 255, 0],
            "frame {frame}: green where nothing is nearer"
        );
        assert_eq!(
            pixel(0, right, bottom),
            [255, 255, 255],
            "frame {frame}: decal over green"
        );
        assert_eq!(pixel(0, left, bottom), [255, 0, 0], "frame {frame}: decal behind red");
        // Half intensity: 127 or 128 depending on the device's rounding.
        let half = |p: [u8; 3], want: [u8; 3]| p.iter().zip(want).all(|(a, b)| a.abs_diff(b) <= 1);
        assert!(
            half(pixel(1, left, top), [0, 0, 128]),
            "frame {frame}: second target {:?}",
            pixel(1, left, top)
        );
        assert!(
            half(pixel(1, 2, bottom), [128, 0, 0]),
            "frame {frame}: second target, no decal {:?}",
            pixel(1, 2, bottom)
        );
        assert!(
            half(pixel(1, right, bottom), [0, 128, 0]),
            "frame {frame}: second target, no decal {:?}",
            pixel(1, right, bottom)
        );
    }
    assert_eq!(
        executor.stats().parallel_frames,
        if record_threads > 1 { 3 } else { 0 },
        "recorded on the threads"
    );
    let detail = executor.take_gpu_detail();
    if record_threads > 1 {
        assert!(!detail.is_empty(), "per-draw frames were read back");
        for frame in &detail {
            let shaders: Vec<(u32, &str, u32)> = frame.shaders.iter().map(|s| (s.pass, &*s.label, s.draws)).collect();
            assert_eq!(shaders, [(0, "mrt", 1), (1, "mrt", 2), (2, "decal", 1)]);
        }
    } else {
        assert!(detail.is_empty(), "profiling is off");
    }
    drop(executor);
    unsafe {
        device.destroy_pipeline(mrt, None);
        device.destroy_pipeline(decal, None);
        device.destroy_pipeline_layout(layout, None);
    }
    for image in &mut images {
        image.destroy(&gpu);
    }
    buffer.destroy(&gpu);
    assert_clean(&gpu);
}

/// The GPU mip generator (`upload::image_mipped`, `shaders/mipgen.comp`):
/// every level a 2x2 box of the one above, down to 1x1, every layer.
/// * Coverage (the decal atlas): a transparent texel leaves no colour.
/// * sRGB is averaged in linear light (black and white make sRGB 188).
/// * Normal: x, y in rg with z rebuilt, summed and renormalised (not the
///   plain average of x), b and a averaged; also as RG8 (the tileset).
/// * R8 averages (the particle puff, the anti-tiling noise).
#[test]
#[ignore = "needs a Vulkan GPU"]
fn mips_are_made_on_the_gpu() {
    use ae_render::upload::{MipFilter, image_mipped, read_image};
    let gpu = gpu();
    let array = vk::ImageViewType::TYPE_2D_ARRAY;
    let make = |format, size: u32, layers: &[&[u8]], filter, texel: u64| {
        let mut image = image_mipped(&gpu, format, size, size, layers, filter, array, "mip test").unwrap();
        let levels = read_image(&gpu, &image, texel).unwrap();
        image.destroy(&gpu);
        levels
    };

    // Two layers, 2x2: opaque red with one transparent blue texel; white
    // and black, opaque.
    let red: Vec<u8> = [[255, 0, 0, 255], [255, 0, 0, 255], [255, 0, 0, 255], [0, 0, 255, 0]].concat();
    let grey: Vec<u8> = [
        [255, 255, 255, 255],
        [0, 0, 0, 255],
        [255, 255, 255, 255],
        [0, 0, 0, 255],
    ]
    .concat();
    let levels = make(vk::Format::R8G8B8A8_SRGB, 2, &[&red, &grey], MipFilter::Coverage, 4);
    assert_eq!(levels.len(), 2);
    assert_eq!(&levels[0][..16], &red[..], "mip 0 is the upload");
    println!("coverage: {:?}", levels[1]);
    assert_eq!(
        &levels[1][..4],
        &[255, 0, 0, 191],
        "the transparent blue leaves no colour"
    );
    let g = levels[1][4];
    assert!(
        (187..=189).contains(&g) && levels[1][7] == 255,
        "black and white average in linear light: {:?}",
        &levels[1][4..]
    );

    // Normals: two texels leaning +x (x 0.8, z 0.6), two flat; roughness
    // 0.2 / 0.6, glow 0 / 1.
    let lean = [230u8, 128, 51, 0];
    let flat = [128u8, 128, 153, 255];
    let surface: Vec<u8> = [lean, flat, lean, flat].concat();
    let levels = make(vk::Format::R8G8B8A8_UNORM, 2, &[&surface], MipFilter::Normal, 4);
    let x = |c: u8| c as f32 / 255.0 * 2.0 - 1.0;
    let (lx, ly) = (x(230), x(128));
    let lz = (1.0 - lx * lx - ly * ly).sqrt();
    let (fx, fy) = (x(128), x(128));
    let fz = (1.0 - fx * fx - fy * fy).sqrt();
    let n = [lx + fx, ly + fy, lz + fz];
    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    let want = ((n[0] / len * 0.5 + 0.5) * 255.0).round() as i32;
    let got = levels[1][0] as i32;
    println!("normal: {:?}, want x {want}", levels[1]);
    assert!((got - want).abs() <= 1, "renormalised x: {got}, want {want}");
    assert!((got - 179).abs() > 3, "not the plain average of x");
    assert!(
        (levels[1][2] as i32 - 102).abs() <= 1 && (levels[1][3] as i32 - 128).abs() <= 1,
        "roughness and glow averaged: {:?}",
        levels[1]
    );
    let rg: Vec<u8> = surface.chunks(4).flat_map(|t| [t[0], t[1]]).collect();
    let levels = make(vk::Format::R8G8_UNORM, 2, &[&rg], MipFilter::Normal, 2);
    assert!((levels[1][0] as i32 - want).abs() <= 1, "RG8 normals: {:?}", levels[1]);

    // The signed decal texture averages full vectors as well, preserving
    // the sign and adding no [0,1] encoding bias.
    let lean = [-26214i16, 0].map(i16::to_le_bytes).concat();
    let flat = [0u8; 4];
    let rgba = [lean.as_slice(), &flat, lean.as_slice(), &flat].concat();
    let levels = make(vk::Format::R16G16_SNORM, 2, &[&rgba], MipFilter::NormalSigned, 4);
    let got = f32::from(i16::from_le_bytes([levels[1][0], levels[1][1]])) / 32767.0;
    assert!((got + 0.4 / 0.4_f32.hypot(0.8)).abs() < 1e-4, "signed normal X: {got}");

    // R8, 4x4 down to one texel: the mean.
    let r8: Vec<u8> = (0..16u8).map(|i| i * 16).collect();
    let levels = make(vk::Format::R8_UNORM, 4, &[&r8], MipFilter::Average, 1);
    assert_eq!(levels.len(), 3);
    assert_eq!(levels[1].len(), 4);
    assert!((levels[2][0] as i32 - 120).abs() <= 1, "R8 mean: {:?}", levels);
    assert_clean(&gpu);
}

/// Decode an HDR10 readback's pixel `i` to nits: the 10-bit code through
/// ST.2084's EOTF. (The channels are in BT.2020; compare luminance with
/// BT.2020's coefficients.)
fn hdr10_nits(bytes: &[u8], i: usize) -> [f32; 3] {
    let u = u32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
    let code = |shift: u32| ((u >> shift) & 0x3ff) as f32 / 1023.0;
    [code(0), code(10), code(20)].map(ae_render::encode::pq_eotf)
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

fn scrgb_pixel(bytes: &[u8], i: usize) -> [f32; 3] {
    let half = |k: usize| f16_to_f32(u16::from_le_bytes([bytes[i + 2 * k], bytes[i + 2 * k + 1]]));
    [half(0), half(1), half(2)]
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

/// The SDR encode's noise hides the 8-bit steps and nothing more: over a
/// block of pixels the mean code is the value's own, between two codes too,
/// no pixel is further off than the two codes around it, and black and white
/// stay exact at every pixel. The tolerance
/// is the hardware's: an sRGB attachment may round 0.1 of a code off, and
/// an RTX 3060 Ti does at some values.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn post_encode_dithers_sdr_around_the_value() {
    use ae_render::colorspace::{Gamut, WorkingSpace};
    use ae_render::encode::{DisplayLevels, OutputEncoding};
    let gpu = gpu();
    let codes: Vec<f32> = (0..=255)
        .step_by(15)
        .flat_map(|c| [c as f32, c as f32 + 0.25, c as f32 + 0.5])
        .collect();
    let values: Vec<[f32; 4]> = codes
        .iter()
        .map(|c| {
            let s = c.min(255.0) / 255.0;
            let v = if s <= 0.04045 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            };
            [v, v, v, 1.0]
        })
        .collect();
    let extent = vk::Extent2D { width: 64, height: 64 };
    let frames = encode_values(
        &gpu,
        OutputEncoding::Sdr,
        extent,
        DisplayLevels::FLAT,
        WorkingSpace::Bt709,
        Gamut::Bt709,
        &values,
    );
    for (code, bytes) in codes.iter().zip(&frames) {
        let code = code.min(255.0);
        for channel in 0..3 {
            let got: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|p| p[channel] as f32).collect();
            let mean = got.iter().sum::<f32>() / got.len() as f32;
            assert!(got.iter().all(|g| (g - code).abs() < 1.1), "code {code}");
            let exact = code == 0.0 || code == 255.0;
            assert!(
                !exact || got.iter().all(|g| *g == code),
                "code {code} channel {channel} is not exact"
            );
            // Within a code of the ends the noise is fading out.
            let fades = !(1.0..=254.0).contains(&code);
            assert!(
                fades || (mean - code).abs() < 0.2,
                "code {code} channel {channel}: mean {mean}"
            );
        }
    }
    assert_clean(&gpu);
}

/// `post.encode` writes ST.2084 (M13 stage 2): display values at 100, 203 and
/// 1000 nits with a 203-nit paper white and a 1000-nit peak encode to the
/// standard's 10-bit codes (within 1 LSB), and a value above the peak stops
/// at the peak's code.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn post_encode_writes_st_2084_codes() {
    use ae_render::encode::{DisplayLevels, OutputEncoding, pq_code};

    let gpu = gpu();
    let extent = vk::Extent2D { width: 4, height: 4 };
    let levels = DisplayLevels {
        paper_white: 203.0,
        peak: 1000.0,
    };
    // Display-linear values: 100, 203 and 1000 nits over the paper white,
    // then one past the peak (8.0 = 1624 nits).
    let values: [[f32; 4]; 4] = [
        [100.0 / 203.0, 100.0 / 203.0, 100.0 / 203.0, 1.0],
        [1.0; 4],
        [1000.0 / 203.0; 4],
        [8.0; 4],
    ];
    let nits = [100.0f32, 203.0, 1000.0, 1000.0];
    let frames = encode_values(
        &gpu,
        OutputEncoding::Hdr10Pq,
        extent,
        levels,
        ae_render::colorspace::WorkingSpace::Bt709,
        OutputEncoding::Hdr10Pq.default_gamut(),
        &values,
    );
    for (frame, want) in frames.iter().zip(nits) {
        let code = pq_code(want);
        let mut worst = 0i32;
        for p in 0..(extent.width * extent.height) as usize {
            let u = u32::from_le_bytes([frame[p * 4], frame[p * 4 + 1], frame[p * 4 + 2], frame[p * 4 + 3]]);
            for shift in [0u32, 10, 20] {
                worst = worst.max((((u >> shift) & 0x3ff) as i32 - code as i32).abs());
            }
        }
        eprintln!("{want:.0} nits: code {code}, worst channel off by {worst} LSB");
        assert!(worst <= 1, "{want} nits is {} LSB from ST.2084's code {code}", worst);
    }
    assert_clean(&gpu);
}

/// `post.encode` in scRGB (M13 stage 2): the display's light times paper
/// white / 80, in RGBA16F: at an 80-nit paper white the values are the
/// display's own, at 203 nits they are 2.5375 times, and a negative display
/// value (out of gamut, which the gamut map may produce) stays negative.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn post_encode_writes_scrgb_relative_to_80_nits() {
    use ae_render::encode::{DisplayLevels, OutputEncoding};

    let gpu = gpu();
    let extent = vk::Extent2D { width: 4, height: 4 };
    let value: [f32; 4] = [0.4, 0.2, -0.1, 1.0];
    let frames = encode_values(
        &gpu,
        OutputEncoding::ScRgb,
        extent,
        DisplayLevels {
            paper_white: 203.0,
            peak: 1000.0,
        },
        ae_render::colorspace::WorkingSpace::Bt709,
        OutputEncoding::ScRgb.default_gamut(),
        &[value],
    );
    let p = scrgb_pixel(&frames[0], 0);
    let scale = 203.0 / 80.0;
    eprintln!("scRGB: {p:?} for display {value:?}, scale {scale}");
    for k in 0..3 {
        assert!(
            (p[k] - value[k] * scale).abs() < 1e-3,
            "channel {k}: {} vs {}",
            p[k],
            value[k] * scale
        );
    }
    // Paper white at 80 nits: no scale.
    let frames = encode_values(
        &gpu,
        OutputEncoding::ScRgb,
        extent,
        DisplayLevels::FLAT,
        ae_render::colorspace::WorkingSpace::Bt709,
        OutputEncoding::ScRgb.default_gamut(),
        &[value],
    );
    let p = scrgb_pixel(&frames[0], 0);
    for k in 0..3 {
        assert!((p[k] - value[k]).abs() < 1e-3, "channel {k}: {} vs {}", p[k], value[k]);
    }
    assert_clean(&gpu);
}

/// M13 stage 3: `post.encode` maps the working space's wide colour into the
/// output gamut by compression toward the achromatic axis. A BT.2020
/// working space with P3 output: a P3 patch decodes inside P3 and outside
/// BT.709, a BT.2020 patch outside P3 comes back inside with its luminance
/// and hue kept, and an in-gamut patch is untouched.
#[test]
#[ignore = "needs a Vulkan GPU"]
fn post_encode_compresses_wide_content_into_the_output_gamut() {
    use ae_render::colorspace::{self, Gamut, WorkingSpace};
    use ae_render::encode::{DisplayLevels, OutputEncoding};

    let gpu = gpu();
    let extent = vk::Extent2D { width: 4, height: 4 };
    let levels = DisplayLevels {
        paper_white: 203.0,
        peak: 1000.0,
    };
    // Display values are in the working space (BT.2020): P3 green expressed
    // there, a P3-inside patch (70% P3 white + 30% P3 green), and BT.2020
    // green, which is outside P3.
    let p3_green = [0.0, 1.0, 0.0];
    let p3_in = [0.3, 0.5, 0.2];
    let values = [
        colorspace::convert(Gamut::P3, Gamut::Bt2020, p3_green),
        colorspace::convert(Gamut::P3, Gamut::Bt2020, p3_in),
        [0.0, 1.0, 0.0],
    ];
    let frames = encode_values(
        &gpu,
        OutputEncoding::Hdr10Pq,
        extent,
        levels,
        WorkingSpace::Bt2020,
        Gamut::P3,
        &values.map(|v| [v[0], v[1], v[2], 1.0]),
    );
    // Decode PQ to paper-white units (the BT.2020 container), then to P3 and
    // BT.709 challenge values.
    let decode = |frame: &[u8]| -> [f32; 3] {
        let nits = hdr10_nits(frame, 0);
        colorspace::convert(Gamut::Bt2020, Gamut::P3, nits.map(|n| n / levels.paper_white))
    };
    let decoded: Vec<[f32; 3]> = frames.iter().map(|f| decode(f)).collect();
    let to709 = |c: [f32; 3]| colorspace::convert(Gamut::P3, Gamut::Bt709, c);
    eprintln!(
        "P3 green: {:.4?} -> P3 {:.4?}, 709 {:.4?}",
        values[0],
        decoded[0],
        to709(decoded[0])
    );
    eprintln!("P3 patch: {:.4?} -> P3 {:.4?}", values[1], decoded[1]);
    eprintln!(
        "BT.2020 green: {:.4?} -> P3 {:.4?}, 709 {:.4?}",
        values[2],
        decoded[2],
        to709(decoded[2])
    );
    // A P3 patch decodes inside P3 (all channels non-negative) and outside
    // BT.709 (a negative channel there).
    assert!(
        decoded[0].iter().all(|v| *v >= -1e-3),
        "P3 green inside P3: {:?}",
        decoded[0]
    );
    assert!(
        to709(decoded[0]).iter().any(|v| *v < -0.01),
        "P3 green outside BT.709: {:?}",
        to709(decoded[0])
    );
    // In gamut: untouched, within the 10-bit quantization (about 1.5% here).
    for k in 0..3 {
        assert!(
            (decoded[0][k] - p3_green[k]).abs() < 0.02,
            "P3 green unchanged: {:?}",
            decoded[0]
        );
        assert!(
            (decoded[1][k] - p3_in[k]).abs() < 0.02,
            "P3 patch unchanged: {:?}",
            decoded[1]
        );
    }
    // BT.2020 green: compressed into P3 (no negative channel), still outside
    // BT.709, with its luminance and hue kept.
    let wide = colorspace::convert(Gamut::Bt2020, Gamut::P3, values[2]);
    let want = colorspace::compress(Gamut::P3, wide);
    assert!(
        decoded[2].iter().all(|v| *v >= -1e-3),
        "BT.2020 green compresses into P3: {:?}",
        decoded[2]
    );
    assert!(
        to709(decoded[2]).iter().any(|v| *v < -0.01),
        "still outside BT.709: {:?}",
        to709(decoded[2])
    );
    let y = |c: [f32; 3]| Gamut::P3.luminance(c);
    assert!(
        (y(decoded[2]) - y(want)).abs() < 0.01,
        "luminance kept: {} vs {}",
        y(decoded[2]),
        y(want)
    );
    for k in 0..3 {
        assert!(
            (decoded[2][k] - want[k]).abs() < 0.02,
            "channel {k}: {:?} vs {want:?}",
            decoded[2]
        );
    }
    assert_clean(&gpu);
}

/// A shader with a per-pass binding (here beside the global set's arrays)
/// fails when its program is built, and the error names the binding and the
/// contract version that dropped it.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn a_per_pass_program_fails_at_load() {
    use ae_render::fullscreen::FullscreenProgram;

    let gpu = gpu();
    let mut executor = Executor::<()>::new(gpu.clone(), ExecutorConfig::default()).unwrap();
    let error = match FullscreenProgram::new(
        &gpu,
        executor.bindless_mut(),
        "mixed",
        ae_render::spirv!("test_mixed.frag"),
        16,
        1,
        &[vk::Format::R8G8B8A8_UNORM],
        2,
    ) {
        Ok(_) => panic!("a per-pass program built"),
        Err(error) => format!("{error:#}"),
    };
    assert!(
        error.contains("per-pass") && error.contains("version 4") && error.contains("binding"),
        "{error}"
    );
    assert_clean(&gpu);
}

/// One fullscreen pass over 64 sampled images (M15 F): the bindless form's
/// handle table has no per-image binding, so the count is not limited to the
/// old layout's.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn a_program_samples_64_images() {
    use ae_framegraph::{LoadOp, ResourceId, Role};
    use ae_render::executor::{PassContext, Recorder};
    use ae_render::fullscreen::{FullscreenProgram, Sampler};

    struct Sample {
        images: Vec<ResourceId>,
        target: ResourceId,
        buffer: ResourceId,
        program: FullscreenProgram,
        sampler: Sampler,
        uniforms: [u8; 32],
    }
    impl Recorder<u32> for Sample {
        fn record(&mut self, pass: &u32, ctx: &PassContext<'_>) -> anyhow::Result<()> {
            match *pass {
                1 => {
                    let images = self
                        .images
                        .iter()
                        .map(|&r| ctx.image(r))
                        .collect::<anyhow::Result<Vec<_>>>()?;
                    self.program.write_uniforms(ctx.slot, &self.uniforms);
                    self.program.record(ctx, &images, self.sampler)?;
                }
                2 => demo::record_readback(ctx, ctx.image(self.target)?, ctx.buffer(self.buffer)?),
                _ => {}
            }
            Ok(())
        }
    }

    let gpu = gpu();
    let extent = vk::Extent2D { width: 4, height: 4 };
    let format = vk::Format::R8G8B8A8_UNORM;
    let source_desc = ImageDesc::color_2d(format, extent.width, extent.height, vk::ImageUsageFlags::SAMPLED);
    let target_desc = ImageDesc::color_2d(
        format,
        extent.width,
        extent.height,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
    );
    let buffer_desc = BufferDesc {
        size: extent.width as u64 * extent.height as u64 * 4,
        usage: vk::BufferUsageFlags::TRANSFER_DST,
    };
    const COUNT: usize = 64;
    let mut graph = FrameGraph::<u32>::new();
    let images: Vec<ResourceId> = (0..COUNT)
        .map(|i| graph.image(format!("src{i}"), source_desc, ResourceClass::External))
        .collect();
    let target = graph.image("target", target_desc, ResourceClass::External);
    let buffer = graph.buffer("readback", buffer_desc, ResourceClass::External);
    let mut pass = graph.pass("sample", PassKind::Graphics, 1);
    for &image in &images {
        pass = pass.sampled(image, ShaderStage::Fragment);
    }
    pass.color(target, LoadOp::DontCare).id();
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

    // Every source is the same mid grey, so whichever slots the shader
    // reads, the result is the same.
    let grey = [128u8, 128, 128, 255];
    let sources: Vec<OwnedImage> = (0..COUNT)
        .map(|i| ae_render::upload::image(&gpu, format, 1, 1, &[&grey], &format!("source {i}")).unwrap())
        .collect();
    let out = OwnedImage::new(&gpu, target_desc, "target").unwrap();
    let mut readback = OwnedBuffer::new(&gpu, buffer_desc, MemoryLocation::GpuToCpu, "readback").unwrap();

    let mut executor = Executor::new(gpu.clone(), ExecutorConfig::default()).unwrap();
    let handles: Vec<_> = sources
        .iter()
        .map(|image| {
            executor
                .bindless_mut()
                .sampled_2d(image.view, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .unwrap()
        })
        .collect();
    let mut bindings: Vec<Option<Binding>> = sources
        .iter()
        .zip(&handles)
        .enumerate()
        .map(|(i, (image, handle))| {
            Some(Binding::Image(ImageBinding {
                initial: vk::ImageLayout::UNDEFINED,
                image: image.image,
                view: image.view,
                format,
                extent: vk::Extent2D { width: 1, height: 1 },
                range: image.range(),
                identity: (0x64 << 40) | i as u64,
                sampled: Some(handle.0.index),
                storage: None,
            }))
        })
        .collect();
    bindings.push(Some(Binding::Image(ImageBinding {
        initial: vk::ImageLayout::UNDEFINED,
        image: out.image,
        view: out.view,
        format,
        extent,
        range: out.range(),
        identity: (0x64 << 40) | 100,
        sampled: None,
        storage: None,
    })));
    bindings.push(Some(Binding::Buffer(BufferBinding {
        buffer: readback.buffer,
        offset: 0,
        size: buffer_desc.size,
        identity: (0x64 << 40) | 101,
        storage: None,
    })));

    let sampler_info = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::NEAREST)
        .min_filter(vk::Filter::NEAREST);
    let sampler_handle = executor.bindless_mut().sampler(&sampler_info).unwrap();
    let sampler = Sampler {
        index: sampler_handle.index,
    };
    let program = FullscreenProgram::new(
        &gpu,
        executor.bindless_mut(),
        "64 images",
        ae_render::spirv!("test_program.frag"),
        32,
        COUNT,
        &[format],
        2,
    )
    .unwrap();
    // tint 0.5 (grey 0.502 becomes 0.753), no offset.
    let uniforms: Vec<u8> = [0.5f32, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut sample = Sample {
        images,
        target,
        buffer,
        program,
        sampler,
        uniforms: uniforms.try_into().unwrap(),
    };
    executor.set_graph(graph).unwrap();
    let token = executor.begin_frame().unwrap();
    executor
        .execute(
            token,
            &mut sample,
            &|resource| bindings.get(resource.index()).copied().flatten(),
            &[],
            &[],
        )
        .unwrap();
    executor.wait(token).unwrap();
    let pixels = readback.mapped().unwrap().to_vec();
    // 128/255 * 0.5 + 128/255 = 0.753, within one UNORM step.
    let want = 128.0 / 255.0 * 1.5;
    let got = pixels[0] as f32 / 255.0;
    assert!((got - want).abs() < 0.01, "pixel {got} vs {want}");
    assert_clean(&gpu);
    drop(executor);
    sample.program.destroy(&gpu);
    for mut image in sources.into_iter().chain([out]) {
        image.destroy(&gpu);
    }
    readback.destroy(&gpu);
    assert_eq!(
        counts_after_teardown(gpu),
        (0, 0),
        "validation errors/warnings (see stderr)"
    );
}

/// A retired handle draws the fallback (the index names the white texel
/// after every slot has flushed) and the registry logs once (M15 F).
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn a_retired_handle_draws_the_fallback_and_logs_once() {
    use ae_framegraph::{LoadOp, ResourceId, Role};
    use ae_render::executor::{PassContext, Recorder};
    use ae_render::fullscreen::{FullscreenProgram, Sampler};

    struct Sample {
        source: ResourceId,
        target: ResourceId,
        buffer: ResourceId,
        program: FullscreenProgram,
        sampler: Sampler,
        stale: u32,
        uniforms: [u8; 32],
    }
    impl Recorder<u32> for Sample {
        fn record(&mut self, pass: &u32, ctx: &PassContext<'_>) -> anyhow::Result<()> {
            match *pass {
                1 => {
                    // The push names the retired index: the set's descriptor
                    // there is the fallback by the time this records.
                    let mut image = ctx.image(self.source)?;
                    image.sampled = Some(self.stale);
                    self.program.write_uniforms(ctx.slot, &self.uniforms);
                    self.program.record(ctx, &[image, image], self.sampler)?;
                }
                2 => demo::record_readback(ctx, ctx.image(self.target)?, ctx.buffer(self.buffer)?),
                _ => {}
            }
            Ok(())
        }
    }

    let gpu = gpu();
    let extent = vk::Extent2D { width: 4, height: 4 };
    let format = vk::Format::R8G8B8A8_UNORM;
    let source_desc = ImageDesc::color_2d(format, extent.width, extent.height, vk::ImageUsageFlags::SAMPLED);
    let target_desc = ImageDesc::color_2d(
        format,
        extent.width,
        extent.height,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
    );
    let buffer_desc = BufferDesc {
        size: extent.width as u64 * extent.height as u64 * 4,
        usage: vk::BufferUsageFlags::TRANSFER_DST,
    };
    let mut graph = FrameGraph::<u32>::new();
    let source = graph.image("source", source_desc, ResourceClass::External);
    let target = graph.image("target", target_desc, ResourceClass::External);
    let buffer = graph.buffer("readback", buffer_desc, ResourceClass::External);
    graph
        .pass("sample", PassKind::Graphics, 1)
        .sampled(source, ShaderStage::Fragment)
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

    let red = [255u8, 0, 0, 255];
    let image = ae_render::upload::image(&gpu, format, 1, 1, &[&red], "red").unwrap();
    let out = OwnedImage::new(&gpu, target_desc, "target").unwrap();
    let mut readback = OwnedBuffer::new(&gpu, buffer_desc, MemoryLocation::GpuToCpu, "readback").unwrap();

    let mut executor = Executor::new(gpu.clone(), ExecutorConfig::default()).unwrap();
    let handle = executor
        .bindless_mut()
        .sampled_2d(image.view, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .unwrap();
    let sampler_info = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::NEAREST)
        .min_filter(vk::Filter::NEAREST);
    let sampler_handle = executor.bindless_mut().sampler(&sampler_info).unwrap();
    let sampler = Sampler {
        index: sampler_handle.index,
    };
    let program = FullscreenProgram::new(
        &gpu,
        executor.bindless_mut(),
        "fallback",
        ae_render::spirv!("test_program.frag"),
        32,
        // The shader samples two images; both are the same index.
        2,
        &[format],
        2,
    )
    .unwrap();
    // tint 0 and no offset: the result is the sampled texel alone.
    let uniforms: Vec<u8> = [0.0f32; 8].iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut sample = Sample {
        source,
        target,
        buffer,
        program,
        sampler,
        stale: handle.0.index,
        uniforms: uniforms.try_into().unwrap(),
    };
    // Retired before anything records: every slot's descriptor for the
    // index becomes the white fallback at its next frame.
    executor.bindless_mut().retire_sampled(handle.0);
    let bindings = [
        Some(Binding::Image(ImageBinding {
            initial: vk::ImageLayout::UNDEFINED,
            image: image.image,
            view: image.view,
            format,
            extent: vk::Extent2D { width: 1, height: 1 },
            range: image.range(),
            identity: (0xF00 << 40) | 1,
            sampled: Some(handle.0.index),
            storage: None,
        })),
        Some(Binding::Image(ImageBinding {
            initial: vk::ImageLayout::UNDEFINED,
            image: out.image,
            view: out.view,
            format,
            extent,
            range: out.range(),
            identity: (0xF00 << 40) | 2,
            sampled: None,
            storage: None,
        })),
        Some(Binding::Buffer(BufferBinding {
            buffer: readback.buffer,
            offset: 0,
            size: buffer_desc.size,
            identity: (0xF00 << 40) | 3,
            storage: None,
        })),
    ];
    executor.set_graph(graph).unwrap();
    // Both slots flush the fallback, so the red texel can go.
    for _ in 0..2 {
        let token = executor.begin_frame().unwrap();
        executor
            .execute(
                token,
                &mut sample,
                &|resource| bindings.get(resource.index()).copied().flatten(),
                &[],
                &[],
            )
            .unwrap();
        executor.wait(token).unwrap();
    }
    let pixels = readback.mapped().unwrap().to_vec();
    assert_eq!(
        &pixels[..4],
        &[255, 255, 255, 255],
        "the white fallback, not the red image"
    );
    // The stale handle resolves to the fallback and is reported once.
    let bindless = executor.bindless_mut();
    assert_eq!(bindless.index_2d(ae_render::bindless::Sampled2D(handle.0)), 0);
    assert_eq!(bindless.index_2d(ae_render::bindless::Sampled2D(handle.0)), 0);
    assert_eq!(bindless.stale_warnings(), 1, "a stale handle logs once");
    assert_clean(&gpu);
    drop(executor);
    sample.program.destroy(&gpu);
    for mut image in [image, out] {
        image.destroy(&gpu);
    }
    readback.destroy(&gpu);
    assert_eq!(
        counts_after_teardown(gpu),
        (0, 0),
        "validation errors/warnings (see stderr)"
    );
}

/// A sampler retired and asked for again while its object is alive is
/// revived under its index and samples with its own settings, not the
/// fallback's (M15): once when no frame applied its first write, and once
/// when both slots had applied the fallback through `flush_open_slot`. The
/// source is red|blue; at the second pixel NEAREST gives pure red, the
/// fallback's LINEAR a quarter of blue.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn a_revived_sampler_keeps_its_settings() {
    use ae_framegraph::{LoadOp, ResourceId, Role};
    use ae_render::executor::{PassContext, Recorder};
    use ae_render::fullscreen::{FullscreenProgram, Sampler};

    struct Sample {
        source: ResourceId,
        target: ResourceId,
        buffer: ResourceId,
        program: FullscreenProgram,
        sampler: Sampler,
        uniforms: [u8; 32],
    }
    impl Recorder<u32> for Sample {
        fn record(&mut self, pass: &u32, ctx: &PassContext<'_>) -> anyhow::Result<()> {
            match *pass {
                1 => {
                    let image = ctx.image(self.source)?;
                    self.program.write_uniforms(ctx.slot, &self.uniforms);
                    self.program.record(ctx, &[image, image], self.sampler)?;
                }
                2 => demo::record_readback(ctx, ctx.image(self.target)?, ctx.buffer(self.buffer)?),
                _ => {}
            }
            Ok(())
        }
    }

    let gpu = gpu();
    let extent = vk::Extent2D { width: 4, height: 1 };
    let format = vk::Format::R8G8B8A8_UNORM;
    let source_desc = ImageDesc::color_2d(format, 2, 1, vk::ImageUsageFlags::SAMPLED);
    let target_desc = ImageDesc::color_2d(
        format,
        extent.width,
        extent.height,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
    );
    let buffer_desc = BufferDesc {
        size: extent.width as u64 * extent.height as u64 * 4,
        usage: vk::BufferUsageFlags::TRANSFER_DST,
    };
    let mut graph = FrameGraph::<u32>::new();
    let source = graph.image("source", source_desc, ResourceClass::External);
    let target = graph.image("target", target_desc, ResourceClass::External);
    let buffer = graph.buffer("readback", buffer_desc, ResourceClass::External);
    graph
        .pass("sample", PassKind::Graphics, 1)
        .sampled(source, ShaderStage::Fragment)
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

    let texels = [255u8, 0, 0, 255, 0, 0, 255, 255];
    let image = ae_render::upload::image(&gpu, format, 2, 1, &[&texels], "red|blue").unwrap();
    let out = OwnedImage::new(&gpu, target_desc, "target").unwrap();
    let mut readback = OwnedBuffer::new(&gpu, buffer_desc, MemoryLocation::GpuToCpu, "readback").unwrap();

    let mut executor = Executor::new(gpu.clone(), ExecutorConfig::default()).unwrap();
    let handle = executor
        .bindless_mut()
        .sampled_2d(image.view, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .unwrap();
    let nearest = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::NEAREST)
        .min_filter(vk::Filter::NEAREST)
        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
    // Retired before any frame applied its write, then asked for again.
    let first = executor.bindless_mut().sampler(&nearest).unwrap();
    executor.bindless_mut().retire_sampler(first);
    let revived = executor.bindless_mut().sampler(&nearest).unwrap();
    assert_eq!(revived.index, first.index, "the retiring index is revived");
    let program = FullscreenProgram::new(
        &gpu,
        executor.bindless_mut(),
        "revive",
        ae_render::spirv!("test_program.frag"),
        32,
        2,
        &[format],
        2,
    )
    .unwrap();
    // tint 0 and no offset: the result is the sampled texel alone.
    let uniforms: Vec<u8> = [0.0f32; 8].iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut sample = Sample {
        source,
        target,
        buffer,
        program,
        sampler: Sampler { index: revived.index },
        uniforms: uniforms.try_into().unwrap(),
    };
    let bindings = [
        Some(Binding::Image(ImageBinding {
            initial: vk::ImageLayout::UNDEFINED,
            image: image.image,
            view: image.view,
            format,
            extent: vk::Extent2D { width: 2, height: 1 },
            range: image.range(),
            identity: (0xF01 << 40) | 1,
            sampled: Some(handle.0.index),
            storage: None,
        })),
        Some(Binding::Image(ImageBinding {
            initial: vk::ImageLayout::UNDEFINED,
            image: out.image,
            view: out.view,
            format,
            extent,
            range: out.range(),
            identity: (0xF01 << 40) | 2,
            sampled: None,
            storage: None,
        })),
        Some(Binding::Buffer(BufferBinding {
            buffer: readback.buffer,
            offset: 0,
            size: buffer_desc.size,
            identity: (0xF01 << 40) | 3,
            storage: None,
        })),
    ];
    executor.set_graph(graph).unwrap();
    let mut frames = |executor: &mut Executor<u32>, sample: &mut Sample| {
        // One frame per slot, so both slots' sets are checked.
        for _ in 0..2 {
            let token = executor.begin_frame().unwrap();
            executor
                .execute(
                    token,
                    sample,
                    &|resource| bindings.get(resource.index()).copied().flatten(),
                    &[],
                    &[],
                )
                .unwrap();
            executor.wait(token).unwrap();
            let pixels = readback.mapped().unwrap().to_vec();
            assert_eq!(&pixels[4..8], &[255, 0, 0, 255], "NEAREST, not the fallback's LINEAR");
        }
    };
    frames(&mut executor, &mut sample);
    // Retired again, and both slots apply the fallback before it is asked
    // for again (flush_open_slot does not mark the retirement).
    executor.bindless_mut().retire_sampler(revived);
    for slot in 0..2 {
        executor.bindless_mut().flush_open_slot(&gpu.device, slot);
    }
    let again = executor.bindless_mut().sampler(&nearest).unwrap();
    assert_eq!(again.index, revived.index, "the retiring index is revived again");
    frames(&mut executor, &mut sample);
    assert_clean(&gpu);
    drop(executor);
    sample.program.destroy(&gpu);
    for mut image in [image, out] {
        image.destroy(&gpu);
    }
    readback.destroy(&gpu);
    assert_eq!(
        counts_after_teardown(gpu),
        (0, 0),
        "validation errors/warnings (see stderr)"
    );
}

/// GPU-assisted validation (`AE_VK_GPU_AV=1`): a program that samples a
/// descriptor the set never bound is reported, and the frames before it are
/// clean. Skipped when the layer has no GPU-AV.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU and a validation layer with GPU-AV"]
fn gpu_assisted_validation_reports_an_unbound_handle() {
    use ae_framegraph::{LoadOp, ResourceId, Role};
    use ae_render::executor::{PassContext, Recorder};
    use ae_render::fullscreen::{FullscreenProgram, Sampler};

    struct Sample {
        source: ResourceId,
        target: ResourceId,
        buffer: ResourceId,
        program: FullscreenProgram,
        sampler: Sampler,
        index: u32,
    }
    impl Recorder<u32> for Sample {
        fn record(&mut self, pass: &u32, ctx: &PassContext<'_>) -> anyhow::Result<()> {
            match *pass {
                1 => {
                    let mut image = ctx.image(self.source)?;
                    image.sampled = Some(self.index);
                    self.program.record(ctx, &[image], self.sampler)?;
                }
                2 => demo::record_readback(ctx, ctx.image(self.target)?, ctx.buffer(self.buffer)?),
                _ => {}
            }
            Ok(())
        }
    }

    // The layer reads this when the instance is made; the test owns the
    // process's device for its length (the GPU tests run one thread).
    // Safety: this test owns the process's environment for its length (the
    // GPU tests run one thread at a time); the previous values come back
    // before it returns.
    let previous = (
        std::env::var("AE_VK_GPU_AV").ok(),
        std::env::var("AE_VK_SYNC_VALIDATION").ok(),
    );
    let restore = |previous: &(Option<String>, Option<String>)| unsafe {
        match &previous.0 {
            Some(v) => std::env::set_var("AE_VK_GPU_AV", v),
            None => std::env::remove_var("AE_VK_GPU_AV"),
        }
        match &previous.1 {
            Some(v) => std::env::set_var("AE_VK_SYNC_VALIDATION", v),
            None => std::env::remove_var("AE_VK_SYNC_VALIDATION"),
        }
    };
    unsafe {
        std::env::set_var("AE_VK_GPU_AV", "1");
        std::env::set_var("AE_VK_SYNC_VALIDATION", "0");
    }
    let instance = Arc::new(GpuInstance::new(&[], Some(true)).expect("Vulkan instance"));
    if !instance.gpu_assisted {
        eprintln!("GPU-assisted validation is not available; skipping");
        restore(&previous);
        return;
    }
    let gpu = Arc::new(GpuDevice::new(instance, None).expect("Vulkan device"));

    let extent = vk::Extent2D { width: 4, height: 4 };
    let format = vk::Format::R8G8B8A8_UNORM;
    let source_desc = ImageDesc::color_2d(format, extent.width, extent.height, vk::ImageUsageFlags::SAMPLED);
    let target_desc = ImageDesc::color_2d(
        format,
        extent.width,
        extent.height,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
    );
    let buffer_desc = BufferDesc {
        size: extent.width as u64 * extent.height as u64 * 4,
        usage: vk::BufferUsageFlags::TRANSFER_DST,
    };
    let mut graph = FrameGraph::<u32>::new();
    let source = graph.image("source", source_desc, ResourceClass::External);
    let target = graph.image("target", target_desc, ResourceClass::External);
    let buffer = graph.buffer("readback", buffer_desc, ResourceClass::External);
    graph
        .pass("sample", PassKind::Graphics, 1)
        .sampled(source, ShaderStage::Fragment)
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

    let white = [255u8; 4];
    let image = ae_render::upload::image(&gpu, format, 1, 1, &[&white], "source").unwrap();
    let out = OwnedImage::new(&gpu, target_desc, "target").unwrap();
    let mut readback = OwnedBuffer::new(&gpu, buffer_desc, MemoryLocation::GpuToCpu, "readback").unwrap();

    let mut executor = Executor::new(gpu.clone(), ExecutorConfig::default()).unwrap();
    let handle = executor
        .bindless_mut()
        .sampled_2d(image.view, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .unwrap();
    let sampler_info = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::NEAREST)
        .min_filter(vk::Filter::NEAREST);
    let sampler_handle = executor.bindless_mut().sampler(&sampler_info).unwrap();
    let sampler = Sampler {
        index: sampler_handle.index,
    };
    let program = FullscreenProgram::new(
        &gpu,
        executor.bindless_mut(),
        "out of bounds",
        ae_render::spirv!("test_oob.frag"),
        0,
        1,
        &[format],
        2,
    )
    .unwrap();
    let bindings = [
        Some(Binding::Image(ImageBinding {
            initial: vk::ImageLayout::UNDEFINED,
            image: image.image,
            view: image.view,
            format,
            extent: vk::Extent2D { width: 1, height: 1 },
            range: image.range(),
            identity: (0x0B0 << 40) | 1,
            sampled: Some(handle.0.index),
            storage: None,
        })),
        Some(Binding::Image(ImageBinding {
            initial: vk::ImageLayout::UNDEFINED,
            image: out.image,
            view: out.view,
            format,
            extent,
            range: out.range(),
            identity: (0x0B0 << 40) | 2,
            sampled: None,
            storage: None,
        })),
        Some(Binding::Buffer(BufferBinding {
            buffer: readback.buffer,
            offset: 0,
            size: buffer_desc.size,
            identity: (0x0B0 << 40) | 3,
            storage: None,
        })),
    ];
    let mut sample = Sample {
        source,
        target,
        buffer,
        program,
        sampler,
        index: handle.0.index,
    };
    executor.set_graph(graph).unwrap();
    // A bound index first: the layer reports nothing.
    for _ in 0..2 {
        let token = executor.begin_frame().unwrap();
        executor
            .execute(
                token,
                &mut sample,
                &|resource| bindings.get(resource.index()).copied().flatten(),
                &[],
                &[],
            )
            .unwrap();
        executor.wait(token).unwrap();
    }
    assert_eq!(gpu.instance.counters.errors(), 0, "a bound handle is clean");
    // Now an index nothing wrote: GPU-AV reports the read.
    sample.index = 63;
    let token = executor.begin_frame().unwrap();
    executor
        .execute(
            token,
            &mut sample,
            &|resource| bindings.get(resource.index()).copied().flatten(),
            &[],
            &[],
        )
        .unwrap();
    executor.wait(token).unwrap();
    let errors = gpu.instance.counters.errors();
    assert!(errors > 0, "GPU-assisted validation reported nothing");
    restore(&previous);
    let reported = (errors, gpu.instance.counters.warnings());
    drop(executor);
    sample.program.destroy(&gpu);
    for mut image in [image, out] {
        image.destroy(&gpu);
    }
    readback.destroy(&gpu);
    assert_eq!(
        counts_after_teardown(gpu),
        reported,
        "the teardown reports nothing more"
    );
}

/// Many graphics passes with many draws each, recorded on one thread and
/// on four (one command buffer per pass): the same image, every frame on
/// the threads, and the recording time of each (printed; not asserted,
/// since it depends on the machine). Later passes overwrite earlier ones,
/// so a wrong submission order changes pixels.
#[test]
#[ignore = "needs a Vulkan 1.3 GPU"]
fn parallel_recording_matches_serial() {
    use ae_framegraph::{FrameGraph, LoadOp, PassKind, ResourceId, Role};
    use ae_render::executor::{PassContext, Recorder, SharedRecorder};
    use ae_render::pipeline::{self, Blend, GraphicsDesc};

    const FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;
    const SIZE: u32 = 64;
    const PASSES: u16 = 24;
    const DRAWS: usize = 3000;
    const FRAMES: usize = 6;
    #[derive(Clone, Copy)]
    #[repr(C)]
    struct Rect {
        rect: [f32; 4],
        color: [f32; 4],
        depth: [f32; 4],
    }
    struct Stress {
        pipeline: vk::Pipeline,
        layout: vk::PipelineLayout,
        rects: Vec<Vec<Rect>>,
        target: ResourceId,
        readback: ResourceId,
    }
    impl Recorder<u16> for Stress {
        fn record(&mut self, pass: &u16, ctx: &PassContext<'_>) -> anyhow::Result<()> {
            SharedRecorder::record(self, pass, ctx)
        }

        fn shared(&self) -> Option<Box<dyn SharedRecorder<u16> + '_>> {
            Some(Box::new(self))
        }
    }
    impl SharedRecorder<u16> for &Stress {
        fn record(&self, pass: &u16, ctx: &PassContext<'_>) -> anyhow::Result<()> {
            SharedRecorder::record(*self, pass, ctx)
        }
    }
    impl SharedRecorder<u16> for Stress {
        fn record(&self, pass: &u16, ctx: &PassContext<'_>) -> anyhow::Result<()> {
            let d = ctx.device;
            if let Some(rects) = self.rects.get(*pass as usize) {
                unsafe {
                    d.cmd_bind_pipeline(ctx.cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
                    for r in rects {
                        d.cmd_push_constants(
                            ctx.cmd,
                            self.layout,
                            vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                            0,
                            pipeline::push_bytes(r),
                        );
                        d.cmd_draw(ctx.cmd, 6, 1, 0, 0);
                    }
                }
            } else if *pass == PASSES {
                let (image, buffer) = (ctx.image(self.target)?, ctx.buffer(self.readback)?);
                let region = vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_extent(vk::Extent3D {
                        width: SIZE,
                        height: SIZE,
                        depth: 1,
                    });
                unsafe {
                    d.cmd_copy_image_to_buffer(
                        ctx.cmd,
                        image.image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        buffer.buffer,
                        &[region],
                    )
                };
            }
            Ok(())
        }
    }

    // Deterministic rects: small squares, later passes on top.
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 24) as f32
    };
    let rects: Vec<Vec<Rect>> = (0..PASSES)
        .map(|_| {
            (0..DRAWS)
                .map(|_| {
                    let (x, y, w) = (next() * 2.0 - 1.0, next() * 2.0 - 1.0, 0.02 + next() * 0.2);
                    Rect {
                        rect: [x, y, x + w, y + w],
                        color: [next(), next(), next(), 1.0],
                        depth: [0.5, 0.0, 0.0, 0.0],
                    }
                })
                .collect()
        })
        .collect();

    // Pixels of the last frame and the median recording time.
    let run = |gpu: &Arc<GpuDevice>, threads: usize| -> (Vec<u8>, f32) {
        let device = &gpu.device;
        let stages = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
        let layout = pipeline::pipeline_layout(device, &[], std::mem::size_of::<Rect>() as u32, stages).unwrap();
        let desc = GraphicsDesc {
            vertex: include_bytes!(concat!(env!("OUT_DIR"), "/test_rect.vert.spv")),
            fragment: include_bytes!(concat!(env!("OUT_DIR"), "/test_flat.frag.spv")),
            layout,
            color_formats: &[FORMAT],
            depth: None,
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            blend: Blend::Off,
            glow_blend: Blend::Off,
        };
        let pipe = pipeline::graphics_pipeline(gpu, &desc).unwrap();
        let color = ImageDesc::color_2d(
            FORMAT,
            SIZE,
            SIZE,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        );
        let bytes = (SIZE * SIZE * 4) as u64;
        let buffer_desc = BufferDesc {
            size: bytes,
            usage: vk::BufferUsageFlags::TRANSFER_DST,
        };
        let mut image = OwnedImage::new(gpu, color, "stress target").unwrap();
        let mut buffer = OwnedBuffer::new(gpu, buffer_desc, MemoryLocation::GpuToCpu, "stress readback").unwrap();
        let extent = vk::Extent2D {
            width: SIZE,
            height: SIZE,
        };
        let bindings = [
            Binding::Image(ImageBinding {
                initial: vk::ImageLayout::UNDEFINED,
                image: image.image,
                view: image.view,
                format: FORMAT,
                extent,
                range: image.range(),
                identity: 1 << 48,
                sampled: None,
                storage: None,
            }),
            Binding::Buffer(BufferBinding {
                buffer: buffer.buffer,
                offset: 0,
                size: bytes,
                identity: (1 << 48) + 1,
                storage: None,
            }),
        ];
        let mut graph = FrameGraph::<u16>::new();
        let target = graph.image("target", color, ResourceClass::External);
        let readback = graph.buffer("readback", buffer_desc, ResourceClass::External);
        for p in 0..PASSES {
            graph
                .pass(format!("draw {p}"), PassKind::Graphics, p)
                .color(target, if p == 0 { LoadOp::Clear } else { LoadOp::Load })
                .id();
        }
        graph
            .pass("copy", PassKind::Transfer, PASSES)
            .access(target, Role::TransferSrc)
            .discard(readback, Role::TransferDst)
            .id();
        graph
            .pass("host read", PassKind::Transfer, PASSES + 1)
            .access(readback, Role::HostRead)
            .root()
            .id();
        let mut executor = Executor::new(
            gpu.clone(),
            ExecutorConfig {
                record_threads: threads,
                ..ExecutorConfig::default()
            },
        )
        .unwrap();
        executor.set_graph(graph).unwrap();
        let mut recorder = Stress {
            pipeline: pipe,
            layout,
            rects: rects.clone(),
            target,
            readback,
        };
        let mut record_ms = Vec::new();
        for _ in 0..FRAMES {
            let token = executor.begin_frame().unwrap();
            executor
                .execute(
                    token,
                    &mut recorder,
                    &|resource| bindings.get(resource.index()).copied(),
                    &[],
                    &[],
                )
                .unwrap();
            executor.wait(token).unwrap();
            record_ms.push(executor.stats().record_ms);
        }
        let pixels = buffer.mapped().unwrap().to_vec();
        assert_eq!(
            executor.stats().parallel_frames,
            if threads > 1 { FRAMES as u64 } else { 0 },
            "{threads} threads"
        );
        drop(executor);
        unsafe {
            device.destroy_pipeline(pipe, None);
            device.destroy_pipeline_layout(layout, None);
        }
        image.destroy(gpu);
        buffer.destroy(gpu);
        record_ms.sort_by(f32::total_cmp);
        (pixels, record_ms[FRAMES / 2])
    };

    // Correctness under validation (with synchronization validation).
    let gpu = gpu();
    let (serial, _) = run(&gpu, 1);
    let (parallel, _) = run(&gpu, 4);
    let distinct = serial.chunks(4).collect::<std::collections::BTreeSet<_>>().len();
    assert!(distinct > 50, "the passes drew something ({distinct} colours)");
    assert!(
        serial == parallel,
        "parallel recording changed {} bytes",
        serial.iter().zip(&parallel).filter(|(a, b)| a != b).count()
    );
    assert_clean(&gpu);
    drop(gpu);

    // Recording time without the validation layer (it dominates otherwise).
    let instance = Arc::new(GpuInstance::new(&[], Some(false)).expect("Vulkan instance"));
    let plain = Arc::new(GpuDevice::new(instance, None).expect("Vulkan device"));
    for threads in [1, 2, 4, 8] {
        let (pixels, ms) = run(&plain, threads);
        assert!(pixels == serial, "{threads} threads without validation: other pixels");
        println!(
            "{threads} recording thread(s): {PASSES} passes x {DRAWS} draws recorded in {ms:.2} ms (median of {FRAMES} frames, no validation)"
        );
    }
}
