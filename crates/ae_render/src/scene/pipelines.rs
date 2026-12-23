//! A scene module's pipelines, built from its module table
//! ([`ae_render_abi::table`]). Every pipeline uses the global set's layout
//! and the 128-byte push block; its shaders are reflected first, and one that
//! declares any other set or binding, or a larger push block, is refused by
//! name.

use crate::device::GpuDevice;
use crate::pipeline::{compute_pipeline, compute_pipeline_subgroup32, shader_module};
use ae_render_abi::table::{self as t, Blend, Pipeline};
use anyhow::{Context as _, Result, bail, ensure};
use ash::vk;

/// A built pipeline and what the replay checks a pass against.
pub struct Built {
    pub name: String,
    pub pipeline: vk::Pipeline,
    pub point: vk::PipelineBindPoint,
    /// Graphics: the colour attachments' formats, in order, and the depth's.
    pub colors: Vec<vk::Format>,
    pub depth: Option<vk::Format>,
    pub dynamic_front_face: bool,
    /// Graphics: how many vertex buffer bindings it reads.
    pub vertex_bindings: u32,
}

/// Check a shader's interface: every descriptor it declares is in the
/// global set (set 0, bindings 0..=4). The push block's size is the layout's
/// 128 bytes; the validation layer reports a shader that reads past it.
fn check_interface(name: &str, stage: &str, spirv: &[u8]) -> Result<()> {
    use rspirv::dr::Operand;
    use rspirv::spirv::{Decoration, Op};
    ensure!(
        spirv.len().is_multiple_of(4) && !spirv.is_empty(),
        "pipeline {name}: the {stage} shader is not SPIR-V ({} bytes)",
        spirv.len()
    );
    let module = rspirv::dr::load_bytes(spirv)
        .map_err(|e| anyhow::anyhow!("pipeline {name}: the {stage} shader is not SPIR-V: {e}"))?;
    let mut sets = std::collections::BTreeMap::<u32, (Option<u32>, Option<u32>)>::new();
    for inst in &module.annotations {
        if inst.class.opcode != Op::Decorate {
            continue;
        }
        let (Some(Operand::IdRef(target)), Some(Operand::Decoration(d))) =
            (inst.operands.first(), inst.operands.get(1))
        else {
            continue;
        };
        let value = match inst.operands.get(2) {
            Some(Operand::LiteralBit32(v)) => *v,
            _ => continue,
        };
        let entry = sets.entry(*target).or_default();
        match d {
            Decoration::DescriptorSet => entry.0 = Some(value),
            Decoration::Binding => entry.1 = Some(value),
            _ => {}
        }
    }
    for (set, binding) in sets.values() {
        let (set, binding) = (set.unwrap_or(0), binding.unwrap_or(0));
        ensure!(
            set == 0 && binding <= 4,
            "pipeline {name}: the {stage} shader declares set {set} binding {binding}; \
             a scene module's shaders use only the global set (bindless.glsl)"
        );
    }
    Ok(())
}

fn blend_state(blend: Blend, mask: u32) -> vk::PipelineColorBlendAttachmentState {
    let premultiplied = matches!(
        blend,
        Blend::Premultiplied | Blend::PremultipliedRgb | Blend::Additive | Blend::AdditiveMaxAlpha
    );
    let additive = matches!(blend, Blend::Additive | Blend::AdditiveMaxAlpha);
    let mask = if blend == Blend::PremultipliedRgb {
        mask & 0x7
    } else {
        mask
    };
    vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(blend != Blend::Off)
        .src_color_blend_factor(if premultiplied {
            vk::BlendFactor::ONE
        } else {
            vk::BlendFactor::SRC_ALPHA
        })
        .dst_color_blend_factor(if additive {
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
        .dst_alpha_blend_factor(if additive {
            vk::BlendFactor::ONE
        } else {
            vk::BlendFactor::ONE_MINUS_SRC_ALPHA
        })
        .alpha_blend_op(if matches!(blend, Blend::AdditiveMaxAlpha | Blend::Max) {
            vk::BlendOp::MAX
        } else {
            vk::BlendOp::ADD
        })
        .color_write_mask(vk::ColorComponentFlags::from_raw(mask))
}

pub fn build(gpu: &GpuDevice, layout: vk::PipelineLayout, p: &Pipeline<'_>) -> Result<Built> {
    let device = &gpu.device;
    match p {
        Pipeline::Compute {
            name,
            code,
            flags,
            spec,
        } => {
            check_interface(name, "compute", code)?;
            let pipeline = compute(gpu, layout, name, code, *flags, spec)?;
            Ok(Built {
                name: name.to_string(),
                pipeline,
                point: vk::PipelineBindPoint::COMPUTE,
                colors: Vec::new(),
                depth: None,
                dynamic_front_face: false,
                vertex_bindings: 0,
            })
        }
        Pipeline::Graphics {
            name,
            vertex,
            fragment,
            topology,
            polygon,
            cull,
            depth,
            colors,
            flags,
            extra,
        } => {
            check_interface(name, "vertex", vertex)?;
            if !fragment.is_empty() {
                check_interface(name, "fragment", fragment)?;
            }
            let vs = shader_module(device, vertex)?;
            let fs = if fragment.is_empty() {
                None
            } else {
                match shader_module(device, fragment) {
                    Ok(fs) => Some(fs),
                    Err(e) => {
                        unsafe { device.destroy_shader_module(vs, None) };
                        return Err(e);
                    }
                }
            };
            let (entries, data) = spec_map(&extra.spec);
            let spec = vk::SpecializationInfo::default().map_entries(&entries).data(&data);
            let mut stages = vec![
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::VERTEX)
                    .module(vs)
                    .name(c"main")
                    .specialization_info(&spec),
            ];
            if let Some(fs) = fs {
                stages.push(
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::FRAGMENT)
                        .module(fs)
                        .name(c"main")
                        .specialization_info(&spec),
                );
            }
            let bindings: Vec<_> = extra
                .vertex_bindings
                .iter()
                .enumerate()
                .map(|(i, b)| vk::VertexInputBindingDescription {
                    binding: i as u32,
                    stride: b.stride,
                    input_rate: if b.per_instance {
                        vk::VertexInputRate::INSTANCE
                    } else {
                        vk::VertexInputRate::VERTEX
                    },
                })
                .collect();
            let attributes: Vec<_> = extra
                .vertex_attributes
                .iter()
                .map(|a| vk::VertexInputAttributeDescription {
                    location: a.location,
                    binding: a.binding,
                    format: vk::Format::from_raw(a.format as i32),
                    offset: a.offset,
                })
                .collect();
            let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
                .vertex_binding_descriptions(&bindings)
                .vertex_attribute_descriptions(&attributes);
            let bias = extra.depth_bias != [0.0, 0.0];
            let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::from_raw(*topology as i32));
            let viewport = vk::PipelineViewportStateCreateInfo::default()
                .viewport_count(1)
                .scissor_count(1);
            let raster = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::from_raw(*polygon as i32))
                .cull_mode(vk::CullModeFlags::from_raw(*cull))
                .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
                .depth_clamp_enable(flags & t::PIPELINE_DEPTH_CLAMP != 0)
                .depth_bias_enable(bias)
                .depth_bias_constant_factor(extra.depth_bias[0])
                .depth_bias_slope_factor(extra.depth_bias[1])
                .line_width(1.0);
            let multisample = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::from_raw(extra.samples.max(1)));
            let attachments: Vec<_> = colors.iter().map(|c| blend_state(c.blend, c.write_mask)).collect();
            let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&attachments);
            let dynamic_front_face = flags & t::PIPELINE_DYNAMIC_FRONT_FACE != 0;
            let dynamic_states = [
                vk::DynamicState::VIEWPORT,
                vk::DynamicState::SCISSOR,
                vk::DynamicState::FRONT_FACE,
            ];
            let dynamic = vk::PipelineDynamicStateCreateInfo::default()
                .dynamic_states(&dynamic_states[..2 + usize::from(dynamic_front_face)]);
            let color_formats: Vec<vk::Format> = colors.iter().map(|c| vk::Format::from_raw(c.format as i32)).collect();
            let mut rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&color_formats);
            let depth_format = depth.map(|d| vk::Format::from_raw(d.format as i32));
            let depth_stencil = match depth {
                Some(d) => {
                    let format = vk::Format::from_raw(d.format as i32);
                    rendering = rendering.depth_attachment_format(format);
                    if ae_framegraph::has_stencil(format) {
                        rendering = rendering.stencil_attachment_format(format);
                    }
                    vk::PipelineDepthStencilStateCreateInfo::default()
                        .depth_test_enable(d.test)
                        .depth_write_enable(d.write)
                        .depth_compare_op(vk::CompareOp::from_raw(d.compare as i32))
                }
                None => vk::PipelineDepthStencilStateCreateInfo::default(),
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
                .layout(layout)
                .push_next(&mut rendering);
            let since = std::time::Instant::now();
            let key = crate::device::pipeline_key(&[vertex, fragment, &data]);
            let result = gpu.with_pipeline_cache(key, |cache| unsafe {
                device.create_graphics_pipelines(cache, &[info], None)
            });
            crate::startup::pipeline(since);
            unsafe {
                device.destroy_shader_module(vs, None);
                if let Some(fs) = fs {
                    device.destroy_shader_module(fs, None);
                }
            }
            let pipeline = match result {
                Ok(p) => p[0],
                Err((_, e)) => bail!("pipeline {name}: vkCreateGraphicsPipelines: {e}"),
            };
            Ok(Built {
                name: name.to_string(),
                pipeline,
                point: vk::PipelineBindPoint::GRAPHICS,
                colors: color_formats,
                depth: depth_format,
                dynamic_front_face,
                vertex_bindings: extra.vertex_bindings.len() as u32,
            })
        }
    }
}

fn spec_map(spec: &[u32]) -> (Vec<vk::SpecializationMapEntry>, Vec<u8>) {
    let entries = (0..spec.len() as u32)
        .map(|i| vk::SpecializationMapEntry {
            constant_id: i,
            offset: 4 * i,
            size: 4,
        })
        .collect();
    (entries, spec.iter().flat_map(|w| w.to_ne_bytes()).collect())
}

fn compute(
    gpu: &GpuDevice,
    layout: vk::PipelineLayout,
    name: &str,
    code: &[u8],
    flags: u32,
    spec: &[u32],
) -> Result<vk::Pipeline> {
    let device = &gpu.device;
    let subgroup32 = flags & t::PIPELINE_SUBGROUP_32 != 0;
    if spec.is_empty() {
        return if subgroup32 {
            ensure!(
                gpu.compute_subgroups_32,
                "pipeline {name} needs 32-lane subgroups, which this device cannot pin"
            );
            compute_pipeline_subgroup32(gpu, code, layout)
        } else {
            compute_pipeline(gpu, code, layout)
        }
        .with_context(|| format!("pipeline {name}"));
    }
    ensure!(
        !subgroup32,
        "pipeline {name}: 32-lane subgroups with constants are not supported"
    );
    let module = shader_module(device, code)?;
    let (entries, data) = spec_map(spec);
    let info = vk::SpecializationInfo::default().map_entries(&entries).data(&data);
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main")
        .specialization_info(&info);
    let create = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
    let since = std::time::Instant::now();
    let key = crate::device::pipeline_key(&[code, &data]);
    let result = gpu.with_pipeline_cache(key, |cache| unsafe {
        device.create_compute_pipelines(cache, &[create], None)
    });
    crate::startup::pipeline(since);
    unsafe { device.destroy_shader_module(module, None) };
    match result {
        Ok(p) => Ok(p[0]),
        Err((_, e)) => bail!("pipeline {name}: vkCreateComputePipelines: {e}"),
    }
}

/// A sampler's create info from its table record; its anisotropy is
/// clamped to the device's (`max_anisotropy`; `None`: not supported, off).
pub fn sampler_info(s: &t::Sampler, max_anisotropy: Option<f32>) -> vk::SamplerCreateInfo<'static> {
    let mut info = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::from_raw(s.mag as i32))
        .min_filter(vk::Filter::from_raw(s.min as i32))
        .mipmap_mode(vk::SamplerMipmapMode::from_raw(s.mipmap as i32))
        .address_mode_u(vk::SamplerAddressMode::from_raw(s.address[0] as i32))
        .address_mode_v(vk::SamplerAddressMode::from_raw(s.address[1] as i32))
        .address_mode_w(vk::SamplerAddressMode::from_raw(s.address[2] as i32))
        .min_lod(s.min_lod)
        .max_lod(s.max_lod)
        .border_color(vk::BorderColor::from_raw(s.border as i32));
    if let Some(op) = s.compare {
        info = info.compare_enable(true).compare_op(vk::CompareOp::from_raw(op as i32));
    }
    if let Some(max) = max_anisotropy.filter(|_| s.anisotropy > 1.0) {
        info = info.anisotropy_enable(true).max_anisotropy(s.anisotropy.min(max));
    }
    info
}
