//! Composite an RmlUi snapshot into a linear color attachment.

use crate::colorspace::{self, Gamut};
use crate::device::GpuDevice;
use crate::executor::PassContext;
use crate::memory::{OwnedBuffer, OwnedImage};
use crate::pipeline::{self, Blend, GraphicsDesc, spirv};
use crate::upload;
use ae_framegraph::BufferDesc;
use ae_ui::{AtlasImage, Clip, Feed, Frame};
use anyhow::{Result, ensure};
use ash::vk;
use glam::Mat3;
use gpu_allocator::MemoryLocation;
use std::sync::Arc;

pub(crate) struct UiRenderer {
    gpu: Arc<GpuDevice>,
    feed: Feed,
    gamut: Mat3,
    buffer_limit: u64,
    slots: Vec<Slot>,
    atlas: Option<Arc<GpuAtlas>>,
    sampler: vk::Sampler,
    pool: vk::DescriptorPool,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

struct GpuAtlas {
    source: Arc<AtlasImage>,
    image: OwnedImage,
    gpu: Arc<GpuDevice>,
}

impl Drop for GpuAtlas {
    fn drop(&mut self) {
        self.image.destroy(&self.gpu);
    }
}

struct Slot {
    set: vk::DescriptorSet,
    vertices: Option<OwnedBuffer>,
    frame: Option<Arc<Frame>>,
    // Old textures stay alive until each slot that used them is idle.
    atlas: Option<Arc<GpuAtlas>>,
}

impl UiRenderer {
    pub(crate) fn new(
        gpu: &Arc<GpuDevice>,
        feed: Feed,
        format: vk::Format,
        gamut: Gamut,
        slots: usize,
    ) -> Result<Self> {
        let properties = unsafe { gpu.instance.instance.get_physical_device_properties(gpu.physical) };
        let mut ui = Self {
            gpu: gpu.clone(),
            feed,
            gamut: Mat3::from_cols_array_2d(&colorspace::matrix(Gamut::Bt709, gamut)).transpose(),
            buffer_limit: u64::from(properties.limits.max_storage_buffer_range),
            slots: Vec::new(),
            atlas: None,
            sampler: vk::Sampler::null(),
            pool: vk::DescriptorPool::null(),
            set_layout: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
        };
        ui.create(format, slots)?;
        Ok(ui)
    }

    fn create(&mut self, format: vk::Format, slots: usize) -> Result<()> {
        let device = &self.gpu.device;
        let vertex = vk::ShaderStageFlags::VERTEX;
        let buffer = vk::DescriptorType::STORAGE_BUFFER;
        let image = vk::DescriptorType::COMBINED_IMAGE_SAMPLER;
        self.set_layout = pipeline::set_layout(device, &[(buffer, vertex), (image, vk::ShaderStageFlags::FRAGMENT)])?;
        self.layout = pipeline::pipeline_layout(device, &[self.set_layout], 64, vertex)?;
        self.pipeline = pipeline::graphics_pipeline(
            device,
            &GraphicsDesc {
                vertex: spirv!("ui.vert"),
                fragment: spirv!("ui.frag"),
                layout: self.layout,
                color_formats: &[format],
                depth: None,
                topology: vk::PrimitiveTopology::TRIANGLE_LIST,
                blend: Blend::Premultiplied,
                glow_blend: Blend::Off,
            },
        )?;
        let pool_sizes = [buffer, image].map(|ty| vk::DescriptorPoolSize {
            ty,
            descriptor_count: slots as u32,
        });
        unsafe {
            self.sampler = device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )?;
            self.pool = device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(slots as u32)
                    .pool_sizes(&pool_sizes),
                None,
            )?;
            let sets = device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.pool)
                    .set_layouts(&vec![self.set_layout; slots]),
            )?;
            self.slots = sets
                .into_iter()
                .map(|set| Slot {
                    set,
                    vertices: None,
                    frame: None,
                    atlas: None,
                })
                .collect();
        }
        Ok(())
    }

    pub(crate) fn prepare(&mut self, slot: usize, extent: vk::Extent2D) -> Result<()> {
        let frame = self.feed.lock().unwrap_or_else(|p| p.into_inner()).clone();
        let slot = &mut self.slots[slot];
        let Some(frame) = frame.filter(|f| f.extent == [extent.width, extent.height] && !f.vertices.is_empty()) else {
            slot.frame = None;
            return Ok(());
        };
        if slot.frame.as_ref().is_some_and(|old| Arc::ptr_eq(old, &frame)) {
            return Ok(());
        }
        if self
            .atlas
            .as_ref()
            .is_none_or(|atlas| !Arc::ptr_eq(&atlas.source, &frame.atlas))
        {
            let [width, height] = frame.atlas.size;
            let image = upload::image(
                &self.gpu,
                vk::Format::R8G8B8A8_UNORM,
                width,
                height,
                &[&frame.atlas.rgba],
                "UI MSDF atlas",
            )?;
            self.atlas = Some(Arc::new(GpuAtlas {
                source: frame.atlas.clone(),
                image,
                gpu: self.gpu.clone(),
            }));
        }
        let atlas = self.atlas.as_ref().unwrap();
        let bytes = pipeline::slice_bytes(&frame.vertices);
        let needed = bytes.len() as u64;
        let limit = self.buffer_limit;
        ensure!(needed <= limit, "UI mesh exceeds Vulkan storage buffer range");
        if slot.vertices.as_ref().is_none_or(|buffer| buffer.size < needed) {
            let buffer = OwnedBuffer::new(
                &self.gpu,
                BufferDesc {
                    size: needed.next_power_of_two().min(limit),
                    usage: vk::BufferUsageFlags::STORAGE_BUFFER,
                },
                MemoryLocation::CpuToGpu,
                "UI vertices",
            )?;
            if let Some(mut old) = slot.vertices.replace(buffer) {
                old.destroy(&self.gpu);
            }
        }
        let vertices = slot.vertices.as_ref().unwrap();
        ensure!(vertices.write_mapped(0, bytes), "write UI vertices");
        let buffers = [vk::DescriptorBufferInfo::default()
            .buffer(vertices.buffer)
            .range(vertices.size)];
        let images = [vk::DescriptorImageInfo::default()
            .sampler(self.sampler)
            .image_view(atlas.image.view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        unsafe {
            self.gpu.device.update_descriptor_sets(
                &[
                    vk::WriteDescriptorSet::default()
                        .dst_set(slot.set)
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&buffers),
                    vk::WriteDescriptorSet::default()
                        .dst_set(slot.set)
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&images),
                ],
                &[],
            );
        }
        slot.frame = Some(frame);
        slot.atlas = Some(atlas.clone());
        Ok(())
    }

    pub(crate) fn record(&self, ctx: &PassContext<'_>) {
        let slot = &self.slots[ctx.slot];
        let Some(frame) = &slot.frame else { return };
        let [width, height] = frame.extent;
        let [r, g, b] = self.gamut.to_cols_array_2d();
        let constants = [
            [2.0 / width as f32, 2.0 / height as f32, 0.0, 0.0],
            [r[0], r[1], r[2], 0.0],
            [g[0], g[1], g[2], 0.0],
            [b[0], b[1], b[2], 0.0],
        ];
        let point = vk::PipelineBindPoint::GRAPHICS;
        unsafe {
            ctx.device.cmd_bind_pipeline(ctx.cmd, point, self.pipeline);
            ctx.device
                .cmd_bind_descriptor_sets(ctx.cmd, point, self.layout, 0, &[slot.set], &[]);
            ctx.device.cmd_push_constants(
                ctx.cmd,
                self.layout,
                vk::ShaderStageFlags::VERTEX,
                0,
                pipeline::push_bytes(&constants),
            );
            for draw in &frame.draws {
                if let Some(scissor) = scissor(draw.clip, ctx.render_area) {
                    ctx.device.cmd_set_scissor(ctx.cmd, 0, &[scissor]);
                    ctx.device.cmd_draw(
                        ctx.cmd,
                        draw.vertices.end - draw.vertices.start,
                        1,
                        draw.vertices.start,
                        0,
                    );
                }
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
            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_sampler(self.sampler, None);
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
        }
        for slot in &mut self.slots {
            if let Some(mut vertices) = slot.vertices.take() {
                vertices.destroy(&self.gpu);
            }
        }
    }
}
