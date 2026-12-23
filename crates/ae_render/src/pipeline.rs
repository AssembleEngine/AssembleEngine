//! Pipeline helpers for the host passes: SPIR-V modules (compiled from
//! `shaders/` by `build.rs`), dynamic-rendering graphics pipelines without
//! vertex input (any number of colour attachments, optional depth), and compute pipelines.

use crate::device::GpuDevice;
use anyhow::{Context as _, Result};
use ash::vk;

/// SPIR-V compiled at build time (`OUT_DIR/<file>.spv`).
#[macro_export]
macro_rules! spirv {
    ($file:literal) => {
        include_bytes!(concat!(env!("OUT_DIR"), "/", $file, ".spv"))
    };
}
pub(crate) use spirv;

pub fn shader_module(device: &ash::Device, bytes: &[u8]) -> Result<vk::ShaderModule> {
    let code = ash::util::read_spv(&mut std::io::Cursor::new(bytes)).context("reading SPIR-V")?;
    let info = vk::ShaderModuleCreateInfo::default().code(&code);
    Ok(unsafe { device.create_shader_module(&info, None) }?)
}

/// Depth test and write of a pipeline that renders with a depth attachment.
#[derive(Clone, Copy, Debug)]
pub struct DepthState {
    pub format: vk::Format,
    /// Write depth (`false` for a pass using the attachment read-only).
    pub write: bool,
    pub compare: vk::CompareOp,
}

pub struct GraphicsDesc<'a> {
    pub vertex: &'a [u8],
    pub fragment: &'a [u8],
    pub layout: vk::PipelineLayout,
    /// One format per colour attachment, in the pass's declaration order.
    pub color_formats: &'a [vk::Format],
    pub depth: Option<DepthState>,
    pub topology: vk::PrimitiveTopology,
    /// Blending on the first colour attachment.
    pub blend: Blend,
    /// Blending on the second colour attachment, the glow (ignored with
    /// one attachment). Water replaces it (its glints are its own), units
    /// and the terrain overwrite it, particles leave the light behind them
    /// through by their coverage.
    pub glow_blend: Blend,
}

/// How a pipeline's output blends with the attachment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Blend {
    /// Overwrite.
    Off,
    /// `src × a + dst × (1 − a)`.
    Straight,
    /// `src + dst × (1 − a)`: the shader multiplies by alpha itself, so it
    /// can also add light (`a` 0 with a colour adds it), which straight
    /// alpha cannot do in a UNORM target (sources clamp to 1).
    Premultiplied,
    /// Premultiplied over RGB with an unchanged attachment alpha.
    PremultipliedRgb,
    /// `src + dst` (colour and alpha): sums in any order.
    Additive,
    /// Colour `src + dst`, alpha `max(src, dst)`: both in any order.
    AdditiveMaxAlpha,
    /// `max(src, dst)` (colour and alpha).
    Max,
}

pub fn graphics_pipeline(gpu: &GpuDevice, desc: &GraphicsDesc<'_>) -> Result<vk::Pipeline> {
    graphics_pipeline_with_front_face(gpu, desc, false)
}

pub(crate) fn graphics_pipeline_with_front_face(
    gpu: &GpuDevice,
    desc: &GraphicsDesc<'_>,
    dynamic_front_face: bool,
) -> Result<vk::Pipeline> {
    build_graphics(gpu, desc, dynamic_front_face, None)
}

/// A UI pipeline over a stencil attachment (the clip mask): no depth test,
/// the stencil test, its ops and reference set per draw (core dynamic state
/// in Vulkan 1.3). `color` false writes only the mask. `desc.depth` is
/// ignored.
pub(crate) fn ui_pipeline(
    gpu: &GpuDevice,
    desc: &GraphicsDesc<'_>,
    stencil_format: vk::Format,
    color: bool,
) -> Result<vk::Pipeline> {
    build_graphics(gpu, desc, false, Some((stencil_format, color)))
}

fn build_graphics(
    gpu: &GpuDevice,
    desc: &GraphicsDesc<'_>,
    dynamic_front_face: bool,
    stencil: Option<(vk::Format, bool)>,
) -> Result<vk::Pipeline> {
    let device = &gpu.device;
    let vertex = shader_module(device, desc.vertex)?;
    let fragment = shader_module(device, desc.fragment)?;
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vertex)
            .name(c"main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(fragment)
            .name(c"main"),
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
    let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(desc.topology);
    let viewport = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let raster = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    let multisample =
        vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let state = |blend: Blend| {
        vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(blend != Blend::Off)
            .src_color_blend_factor(
                if matches!(
                    blend,
                    Blend::Premultiplied | Blend::PremultipliedRgb | Blend::Additive | Blend::AdditiveMaxAlpha
                ) {
                    vk::BlendFactor::ONE
                } else {
                    vk::BlendFactor::SRC_ALPHA
                },
            )
            .dst_color_blend_factor(if matches!(blend, Blend::Additive | Blend::AdditiveMaxAlpha) {
                vk::BlendFactor::ONE
            } else {
                vk::BlendFactor::ONE_MINUS_SRC_ALPHA
            })
            .color_blend_op(if blend == Blend::Max {
                vk::BlendOp::MAX
            } else {
                vk::BlendOp::ADD
            })
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(if matches!(blend, Blend::Additive | Blend::AdditiveMaxAlpha) {
                vk::BlendFactor::ONE
            } else {
                vk::BlendFactor::ONE_MINUS_SRC_ALPHA
            })
            .alpha_blend_op(if matches!(blend, Blend::AdditiveMaxAlpha | Blend::Max) {
                vk::BlendOp::MAX
            } else {
                vk::BlendOp::ADD
            })
            .color_write_mask(if stencil.is_some_and(|(_, color)| !color) {
                vk::ColorComponentFlags::empty()
            } else if blend == Blend::PremultipliedRgb {
                vk::ColorComponentFlags::R | vk::ColorComponentFlags::G | vk::ColorComponentFlags::B
            } else {
                vk::ColorComponentFlags::RGBA
            })
    };
    let glow_slot = desc.color_formats.get(1) == Some(&vk::Format::from_raw(ae_render_abi::module::GLOW_FORMAT as i32));
    let attachment: Vec<_> = desc
        .color_formats
        .iter()
        .enumerate()
        .map(|(i, _)| {
            state(if i == 1 && glow_slot {
                desc.glow_blend
            } else {
                desc.blend
            })
        })
        .collect();
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&attachment);
    let dynamic_states = [
        vk::DynamicState::VIEWPORT,
        vk::DynamicState::SCISSOR,
        vk::DynamicState::FRONT_FACE,
    ];
    let stencil_states = [
        vk::DynamicState::VIEWPORT,
        vk::DynamicState::SCISSOR,
        vk::DynamicState::STENCIL_TEST_ENABLE,
        vk::DynamicState::STENCIL_OP,
        vk::DynamicState::STENCIL_REFERENCE,
    ];
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(if stencil.is_some() {
        &stencil_states
    } else {
        &dynamic_states[..2 + usize::from(dynamic_front_face)]
    });
    let mut rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(desc.color_formats);
    let depth_stencil = match (stencil, desc.depth) {
        (Some((format, _)), _) => {
            rendering = rendering.stencil_attachment_format(format);
            // The executor binds a depth-stencil image as both attachments.
            if format != vk::Format::S8_UINT {
                rendering = rendering.depth_attachment_format(format);
            }
            let face = vk::StencilOpState::default()
                .compare_mask(0xff)
                .write_mask(0xff)
                .compare_op(vk::CompareOp::ALWAYS);
            vk::PipelineDepthStencilStateCreateInfo::default()
                .stencil_test_enable(true)
                .front(face)
                .back(face)
        }
        (None, Some(depth)) => {
            rendering = rendering.depth_attachment_format(depth.format);
            if ae_framegraph::has_stencil(depth.format) {
                rendering = rendering.stencil_attachment_format(depth.format);
            }
            vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(true)
                .depth_write_enable(depth.write)
                .depth_compare_op(depth.compare)
        }
        (None, None) => vk::PipelineDepthStencilStateCreateInfo::default(),
    };
    let info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&assembly)
        .viewport_state(&viewport)
        .rasterization_state(&raster)
        .multisample_state(&multisample)
        .depth_stencil_state(&depth_stencil)
        .color_blend_state(&blend)
        .dynamic_state(&dynamic)
        .layout(desc.layout)
        .push_next(&mut rendering);
    let since = std::time::Instant::now();
    let key = crate::device::pipeline_key(&[desc.vertex, desc.fragment]);
    let result = gpu.with_pipeline_cache(key, |cache| unsafe {
        device.create_graphics_pipelines(cache, &[info], None)
    });
    crate::startup::pipeline(since);
    unsafe {
        device.destroy_shader_module(vertex, None);
        device.destroy_shader_module(fragment, None);
    }
    let pipelines = result.map_err(|(_, err)| err).context("vkCreateGraphicsPipelines")?;
    Ok(pipelines[0])
}

pub fn compute_pipeline(gpu: &GpuDevice, code: &[u8], layout: vk::PipelineLayout) -> Result<vk::Pipeline> {
    let device = &gpu.device;
    let module = shader_module(device, code)?;
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main");
    let info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
    let since = std::time::Instant::now();
    let key = crate::device::pipeline_key(&[code]);
    let result = gpu.with_pipeline_cache(key, |cache| unsafe {
        device.create_compute_pipelines(cache, &[info], None)
    });
    crate::startup::pipeline(since);
    unsafe { device.destroy_shader_module(module, None) };
    let pipelines = result.map_err(|(_, err)| err).context("vkCreateComputePipelines")?;
    Ok(pipelines[0])
}

/// A compute pipeline whose subgroups are pinned to 32 lanes, all of them
/// active (`REQUIRE_FULL_SUBGROUPS`): for shaders written against a 32-bit
/// ballot. Needs [`crate::device::GpuDevice::compute_subgroups_32`] and a
/// workgroup X size that is a multiple of 32.
pub fn compute_pipeline_subgroup32(gpu: &GpuDevice, code: &[u8], layout: vk::PipelineLayout) -> Result<vk::Pipeline> {
    let device = &gpu.device;
    let module = shader_module(device, code)?;
    let mut size = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(32);
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main")
        .flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS)
        .push_next(&mut size);
    let info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
    let since = std::time::Instant::now();
    let key = crate::device::pipeline_key(&[code, b"subgroup32"]);
    let result = gpu.with_pipeline_cache(key, |cache| unsafe {
        device.create_compute_pipelines(cache, &[info], None)
    });
    crate::startup::pipeline(since);
    unsafe { device.destroy_shader_module(module, None) };
    let pipelines = result.map_err(|(_, err)| err).context("vkCreateComputePipelines")?;
    Ok(pipelines[0])
}

pub fn pipeline_layout(
    device: &ash::Device,
    sets: &[vk::DescriptorSetLayout],
    push_bytes: u32,
    push_stages: vk::ShaderStageFlags,
) -> Result<vk::PipelineLayout> {
    let ranges = [vk::PushConstantRange::default()
        .stage_flags(push_stages)
        .offset(0)
        .size(push_bytes)];
    let mut info = vk::PipelineLayoutCreateInfo::default().set_layouts(sets);
    if push_bytes > 0 {
        info = info.push_constant_ranges(&ranges);
    }
    Ok(unsafe { device.create_pipeline_layout(&info, None) }?)
}

/// A descriptor set layout of `bindings` (type, stages), binding numbers in
/// order.
pub fn set_layout(
    device: &ash::Device,
    bindings: &[(vk::DescriptorType, vk::ShaderStageFlags)],
) -> Result<vk::DescriptorSetLayout> {
    let bindings: Vec<_> = bindings
        .iter()
        .enumerate()
        .map(|(index, (kind, stages))| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(index as u32)
                .descriptor_type(*kind)
                .descriptor_count(1)
                .stage_flags(*stages)
        })
        .collect();
    let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
    Ok(unsafe { device.create_descriptor_set_layout(&info, None) }?)
}

pub fn push_bytes<T: Copy>(value: &T) -> &[u8] {
    // Safety: `T: Copy` plain-old-data push-constant blocks.
    unsafe { std::slice::from_raw_parts((value as *const T).cast::<u8>(), std::mem::size_of::<T>()) }
}

pub fn slice_bytes<T: Copy>(values: &[T]) -> &[u8] {
    // Safety: plain-old-data (integers and floats) only.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values)) }
}
