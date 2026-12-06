//! Composite an RmlUi snapshot into a linear color attachment.
//!
//! Everything is on the global set: each slot's vertices are one slotted
//! storage buffer, and the MSDF atlas and every image the documents use are
//! sampled handles. Clip masks (rounded or transformed overflow) are a
//! stencil counter in the pass's own transient attachment, `ui.mask`.

use crate::bindless::{self, Bindless, BufferHandle, Sampled2D, SamplerHandle};
use crate::colorspace::{self, Gamut};
use crate::device::GpuDevice;
use crate::executor::PassContext;
use crate::memory::{OwnedBuffer, OwnedImage};
use crate::pipeline::{self, Blend, GraphicsDesc, spirv};
use crate::upload;
use ae_framegraph::BufferDesc;
use ae_ui::{Clip, Fill, Frame, Image, MaskOp, Op};
use anyhow::{Context as _, Result, ensure};
use ash::vk;
use glam::Mat3;
use gpu_allocator::MemoryLocation;
use std::collections::HashMap;
use std::sync::Arc;

/// The clip mask's name in a graph.
pub const MASK_NAME: &str = "ui.mask";

/// `ui_common.glsl`'s `UI_FILL_*`.
const FILL_COLOR: u32 = 0;
const FILL_TEXT: u32 = 1;
const FILL_IMAGE: u32 = 2;

/// `ui_common.glsl`'s push block.
#[repr(C)]
#[derive(Clone, Copy)]
struct UiPush {
    scale: [f32; 2],
    mesh: u32,
    fill: u32,
    image: u32,
    sampler: u32,
    pad: [u32; 2],
    /// Columns, each padded to a vec4.
    to_target: [[f32; 4]; 3],
}

const _: () = assert!(size_of::<UiPush>() == 80);

/// A depth-stencil format the device can attach: Vulkan requires one of
/// the two packed ones (AMD has no D24S8), D16S8 is a last resort.
pub fn mask_format(gpu: &GpuDevice) -> Result<vk::Format> {
    [
        vk::Format::D24_UNORM_S8_UINT,
        vk::Format::D32_SFLOAT_S8_UINT,
        vk::Format::D16_UNORM_S8_UINT,
    ]
    .into_iter()
    .find(|&format| {
        gpu.optimal_format_features(format)
            .contains(vk::FormatFeatureFlags2::DEPTH_STENCIL_ATTACHMENT)
    })
    .context("no depth-stencil format for the UI clip mask")
}

pub(crate) struct UiRenderer {
    gpu: Arc<GpuDevice>,
    gamut: Mat3,
    buffer_limit: u64,
    frames: usize,
    slots: Vec<Slot>,
    /// Uploaded atlases and images by their source's address. The source
    /// `Arc` inside keeps the address from being reused while present.
    textures: HashMap<usize, Arc<Texture>>,
    /// Images whose handles are retired, with the prepares left until
    /// every slot has waited for the frames that could still name them.
    graveyard: Vec<(OwnedImage, usize)>,
    mesh: Option<BufferHandle>,
    mesh_index: u32,
    sampler: Option<SamplerHandle>,
    sampler_index: u32,
    layout: vk::PipelineLayout,
    paint: vk::Pipeline,
    mask: vk::Pipeline,
}

struct Texture {
    /// Keeps the key's address taken while the entry exists.
    _source: Arc<Image>,
    /// Taken when the texture is retired or dropped.
    image: Option<OwnedImage>,
    handle: Sampled2D,
    index: u32,
}

#[derive(Default)]
struct Slot {
    vertices: Option<OwnedBuffer>,
    frame: Option<Arc<Frame>>,
    /// The frame's atlas, then its images, in `Frame::images` order.
    textures: Vec<Arc<Texture>>,
}

impl UiRenderer {
    pub(crate) fn new(
        gpu: &Arc<GpuDevice>,
        bindless: &mut Bindless,
        format: vk::Format,
        gamut: Gamut,
        frames: usize,
    ) -> Result<Self> {
        let properties = unsafe { gpu.instance.instance.get_physical_device_properties(gpu.physical) };
        let mask_format = mask_format(gpu)?;
        let layout = bindless.pipeline_layout();
        let desc = GraphicsDesc {
            vertex: spirv!("ui.vert"),
            fragment: spirv!("ui.frag"),
            layout,
            color_formats: &[format],
            depth: None,
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            blend: Blend::Premultiplied,
            glow_blend: Blend::Off,
        };
        let paint = pipeline::ui_pipeline(&gpu.device, &desc, mask_format, true)?;
        let mask = pipeline::ui_pipeline(&gpu.device, &desc, mask_format, false).inspect_err(|_| unsafe {
            gpu.device.destroy_pipeline(paint, None);
        })?;
        let mut ui = Self {
            gpu: gpu.clone(),
            gamut: Mat3::from_cols_array_2d(&colorspace::matrix(Gamut::Bt709, gamut)).transpose(),
            buffer_limit: u64::from(properties.limits.max_storage_buffer_range),
            frames,
            slots: (0..frames).map(|_| Slot::default()).collect(),
            textures: HashMap::new(),
            graveyard: Vec::new(),
            mesh: None,
            mesh_index: 0,
            sampler: None,
            sampler_index: 0,
            layout,
            paint,
            mask,
        };
        let mesh = bindless.slotted_buffer()?;
        ui.mesh = Some(mesh);
        ui.mesh_index = bindless.index_buffer(mesh);
        let sampler = bindless.sampler(
            &vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::LINEAR)
                .min_filter(vk::Filter::LINEAR)
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE),
        )?;
        ui.sampler = Some(sampler);
        ui.sampler_index = bindless.index_sampler(sampler);
        Ok(ui)
    }

    /// Give every global-set handle back; the device objects go on drop.
    /// Idempotent.
    pub(crate) fn retire(&mut self, bindless: &mut Bindless) {
        if let Some(mesh) = self.mesh.take() {
            bindless.retire_buffer(mesh);
        }
        if let Some(sampler) = self.sampler.take() {
            bindless.retire_sampler(sampler);
        }
        for texture in self.textures.values() {
            bindless.retire_sampled(texture.handle.0);
        }
    }

    /// Upload `frame` (the latest the client step made) for `slot`.
    pub(crate) fn prepare(
        &mut self,
        bindless: &mut Bindless,
        slot: usize,
        extent: vk::Extent2D,
        frame: Option<Arc<Frame>>,
    ) -> Result<()> {
        // This prepare's slot has waited its fence: one more slot is past
        // any frame recorded before a retire.
        let gpu = self.gpu.clone();
        self.graveyard.retain_mut(|(image, left)| {
            *left = left.saturating_sub(1);
            if *left == 0 {
                image.destroy(&gpu);
            }
            *left > 0
        });
        let Some(frame) = frame.filter(|f| f.extent == [extent.width, extent.height] && !f.vertices.is_empty()) else {
            let slot = &mut self.slots[slot];
            slot.frame = None;
            slot.textures.clear();
            self.evict(bindless);
            return Ok(());
        };
        if self.slots[slot]
            .frame
            .as_ref()
            .is_some_and(|old| Arc::ptr_eq(old, &frame))
        {
            return Ok(());
        }
        let mut textures = Vec::with_capacity(1 + frame.images.len());
        for image in std::iter::once(&frame.atlas).chain(&frame.images) {
            textures.push(self.texture(bindless, image)?);
        }
        let bytes = pipeline::slice_bytes(&frame.vertices);
        let needed = bytes.len() as u64;
        let limit = self.buffer_limit;
        ensure!(needed <= limit, "UI mesh exceeds Vulkan storage buffer range");
        let state = &mut self.slots[slot];
        if state.vertices.as_ref().is_none_or(|buffer| buffer.size < needed) {
            let buffer = OwnedBuffer::new(
                &self.gpu,
                BufferDesc {
                    size: needed.next_power_of_two().min(limit),
                    usage: vk::BufferUsageFlags::STORAGE_BUFFER,
                },
                MemoryLocation::CpuToGpu,
                "UI vertices",
            )?;
            // The slot is idle and its descriptor is rewritten before it
            // records again.
            if let Some(mesh) = self.mesh {
                bindless.update_slotted_buffer(mesh, slot, buffer.buffer, 0, buffer.size);
            }
            if let Some(mut old) = state.vertices.replace(buffer) {
                old.destroy(&self.gpu);
            }
        }
        let vertices = state.vertices.as_ref().unwrap();
        ensure!(vertices.write_mapped(0, bytes), "write UI vertices");
        state.frame = Some(frame);
        state.textures = textures;
        self.evict(bindless);
        Ok(())
    }

    /// The uploaded texture for `image`, uploading it the first time.
    fn texture(&mut self, bindless: &mut Bindless, image: &Arc<Image>) -> Result<Arc<Texture>> {
        let key = Arc::as_ptr(image) as usize;
        if let Some(texture) = self.textures.get(&key) {
            return Ok(texture.clone());
        }
        let [width, height] = image.size;
        let format = if image.srgb {
            vk::Format::R8G8B8A8_SRGB
        } else {
            vk::Format::R8G8B8A8_UNORM
        };
        let mut uploaded = upload::image(&self.gpu, format, width, height, &[&image.rgba], "UI image")?;
        let handle = match bindless.sampled_2d(uploaded.view, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL) {
            Ok(handle) => handle,
            Err(error) => {
                uploaded.destroy(&self.gpu);
                return Err(error);
            }
        };
        let texture = Arc::new(Texture {
            _source: image.clone(),
            image: Some(uploaded),
            index: bindless.index_2d(handle),
            handle,
        });
        self.textures.insert(key, texture.clone());
        Ok(texture)
    }

    /// Retire the textures no slot uses any more.
    fn evict(&mut self, bindless: &mut Bindless) {
        let frames = self.frames;
        let graveyard = &mut self.graveyard;
        self.textures.retain(|_, texture| {
            if Arc::strong_count(texture) > 1 {
                return true;
            }
            bindless.retire_sampled(texture.handle.0);
            if let Some(image) = Arc::get_mut(texture).and_then(|texture| texture.image.take()) {
                graveyard.push((image, frames));
            }
            false
        });
    }

    pub(crate) fn record(&self, ctx: &PassContext<'_>) {
        let slot = &self.slots[ctx.slot];
        let Some(frame) = &slot.frame else { return };
        let [width, height] = frame.extent;
        let [r, g, b] = self.gamut.to_cols_array_2d();
        let mut push = UiPush {
            scale: [2.0 / width as f32, 2.0 / height as f32],
            mesh: self.mesh_index,
            fill: FILL_COLOR,
            image: 0,
            sampler: self.sampler_index,
            pad: [0; 2],
            to_target: [
                [r[0], r[1], r[2], 0.0],
                [g[0], g[1], g[2], 0.0],
                [b[0], b[1], b[2], 0.0],
            ],
        };
        let point = vk::PipelineBindPoint::GRAPHICS;
        let faces = vk::StencilFaceFlags::FRONT_AND_BACK;
        let device = ctx.device;
        let cmd = ctx.cmd;
        unsafe {
            device.cmd_bind_descriptor_sets(cmd, point, self.layout, 0, &[ctx.global_set], &[]);
            device.cmd_set_stencil_test_enable(cmd, false);
            device.cmd_set_stencil_reference(cmd, faces, 0);
            device.cmd_set_stencil_op(
                cmd,
                faces,
                vk::StencilOp::KEEP,
                vk::StencilOp::KEEP,
                vk::StencilOp::KEEP,
                vk::CompareOp::ALWAYS,
            );
            let mut bound = None;
            for draw in &frame.draws {
                let Some(scissor) = scissor(draw.clip, ctx.render_area) else {
                    continue;
                };
                let pipeline = match draw.op {
                    Op::Paint { .. } => self.paint,
                    Op::Mask(_) => self.mask,
                };
                if bound != Some(pipeline) {
                    device.cmd_bind_pipeline(cmd, point, pipeline);
                    bound = Some(pipeline);
                }
                match draw.op {
                    Op::Paint { fill, mask } => {
                        (push.fill, push.image) = match fill {
                            Fill::Color => (FILL_COLOR, 0),
                            Fill::Text => (FILL_TEXT, slot.textures[0].index),
                            Fill::Image(i) => match slot.textures.get(1 + i as usize) {
                                Some(texture) => (FILL_IMAGE, texture.index),
                                None => continue,
                            },
                        };
                        device.cmd_set_stencil_test_enable(cmd, mask > 0);
                        if mask > 0 {
                            device.cmd_set_stencil_op(
                                cmd,
                                faces,
                                vk::StencilOp::KEEP,
                                vk::StencilOp::KEEP,
                                vk::StencilOp::KEEP,
                                vk::CompareOp::EQUAL,
                            );
                            device.cmd_set_stencil_reference(cmd, faces, u32::from(mask));
                        }
                    }
                    Op::Mask(op) => {
                        // Set and SetInverse start the counter over, across
                        // the whole target, as RmlUi's backends do.
                        let start = match op {
                            MaskOp::Set => Some(0),
                            MaskOp::SetInverse => Some(1),
                            MaskOp::Intersect => None,
                        };
                        if let Some(value) = start {
                            device.cmd_clear_attachments(
                                cmd,
                                &[vk::ClearAttachment {
                                    aspect_mask: vk::ImageAspectFlags::STENCIL,
                                    color_attachment: 0,
                                    clear_value: vk::ClearValue {
                                        depth_stencil: vk::ClearDepthStencilValue {
                                            depth: 0.0,
                                            stencil: value,
                                        },
                                    },
                                }],
                                &[vk::ClearRect {
                                    rect: ctx.render_area,
                                    base_array_layer: 0,
                                    layer_count: 1,
                                }],
                            );
                        }
                        let pass = match op {
                            MaskOp::Set => vk::StencilOp::REPLACE,
                            MaskOp::SetInverse => vk::StencilOp::ZERO,
                            MaskOp::Intersect => vk::StencilOp::INCREMENT_AND_CLAMP,
                        };
                        device.cmd_set_stencil_test_enable(cmd, true);
                        device.cmd_set_stencil_op(
                            cmd,
                            faces,
                            vk::StencilOp::KEEP,
                            pass,
                            vk::StencilOp::KEEP,
                            vk::CompareOp::ALWAYS,
                        );
                        device.cmd_set_stencil_reference(cmd, faces, 1);
                        push.fill = FILL_COLOR;
                    }
                }
                device.cmd_push_constants(cmd, self.layout, bindless::PUSH_STAGES, 0, pipeline::push_bytes(&push));
                device.cmd_set_scissor(cmd, 0, &[scissor]);
                let label = match draw.op {
                    Op::Paint { .. } => "rmlui paint",
                    Op::Mask(_) => "rmlui mask",
                };
                ctx.span(label, || {
                    device.cmd_draw(cmd, draw.vertices.end - draw.vertices.start, 1, draw.vertices.start, 0)
                });
            }
        }
    }
}

fn scissor(clip: Option<Clip>, area: vk::Rect2D) -> Option<vk::Rect2D> {
    let Some(clip) = clip else { return Some(area) };
    let left = clip.min[0].max(area.offset.x);
    let top = clip.min[1].max(area.offset.y);
    let right = clip.max[0].min(area.offset.x + area.extent.width as i32);
    let bottom = clip.max[1].min(area.offset.y + area.extent.height as i32);
    (left < right && top < bottom).then(|| vk::Rect2D {
        offset: vk::Offset2D { x: left, y: top },
        extent: vk::Extent2D {
            width: (right - left) as u32,
            height: (bottom - top) as u32,
        },
    })
}

impl Drop for UiRenderer {
    fn drop(&mut self) {
        self.gpu.wait_idle();
        let device = &self.gpu.device;
        unsafe {
            device.destroy_pipeline(self.paint, None);
            device.destroy_pipeline(self.mask, None);
        }
        for slot in &mut self.slots {
            slot.frame = None;
            slot.textures.clear();
            if let Some(mut vertices) = slot.vertices.take() {
                vertices.destroy(&self.gpu);
            }
        }
        for (_, texture) in self.textures.drain() {
            if let Some(mut image) = Arc::into_inner(texture).and_then(|texture| texture.image) {
                image.destroy(&self.gpu);
            }
        }
        for (mut image, _) in self.graveyard.drain(..) {
            image.destroy(&self.gpu);
        }
    }
}
