//! The engine's tail of a scene graph: what follows the game's `display`.
//!
//! * With a render scale or sharpening ([`Scaling`]) the game renders at the
//!   internal size, and `upscale` (NIS) or `downscale` (supersampling), then
//!   `sharpen` (CAS), write the display at the output's size first
//!   ([`crate::scaling`]); everything below runs on that one.
//! * HDR: the UI composites onto the display (in paper-white units), then
//!   `encode` maps the display to the output's encoding (PQ or scRGB).
//! * SDR: `encode` maps the display to BT.709 into the sRGB target (the
//!   attachment's format encodes), then the UI composites onto the target.
//!
//! Then `present` (a window) or `copy` and `host read` (offscreen: the
//! target is copied to a host-visible buffer, [`Tail::readback`]).

use crate::bindless::{Bindless, SamplerHandle};
use crate::colorspace::{Gamut, WorkingSpace};
use crate::device::GpuDevice;
use crate::encode::{DisplayLevels, Encode, OutputEncoding};
use crate::executor::{Binding, BufferBinding, ImageBinding, PassContext};
use crate::memory::{OwnedBuffer, OwnedImage};
use crate::scaling::{Scaler, Scaling};
use crate::ui::UiRenderer;
use ae_framegraph::{
    BufferDesc, FrameGraph, ImageDesc, LoadOp, PassKind, ResourceClass, ResourceDesc, ResourceId, Role, ShaderStage,
};
use anyhow::{Context as _, Result};
use ash::vk;
use gpu_allocator::MemoryLocation;
use std::sync::Arc;

/// The tail's passes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TailPass {
    /// The display at the internal size to the display at the output's
    /// (`upscale` or `downscale`).
    Scale {
        input: ResourceId,
        output: ResourceId,
    },
    /// The display at the output's size, sharpened.
    Sharpen {
        input: ResourceId,
        output: ResourceId,
    },
    Ui,
    Encode {
        display: ResourceId,
    },
    /// A copy of an image into a buffer, its mips one after another
    /// (the frame's target; a test's probe of one of the module's).
    Readback {
        image: ResourceId,
        buffer: ResourceId,
    },
    /// A copy of a buffer (a test's probe of one of the module's).
    CopyBuffer {
        src: ResourceId,
        dst: ResourceId,
    },
    HostRead,
    Present,
    /// A whole image copied to another of its size (the display to the kept
    /// one, and back).
    CopyImage {
        src: ResourceId,
        dst: ResourceId,
    },
    /// The display with no scene, black.
    Blank,
}

/// The kept display's name in a graph.
const KEPT_NAME: &str = "display.kept";

/// A picture of the scene's display, before any UI, that outlives the frame
/// it was drawn in ([`Tail::keep`]).
struct Kept {
    image: OwnedImage,
    extent: vk::Extent2D,
    /// Its own among the external images', never used again: the executor
    /// keeps an image's layout by it.
    identity: u64,
    /// Its resource in the graph declared last.
    id: Option<ResourceId>,
}

/// Where the frame goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Output {
    Present,
    Readback,
}

struct Offscreen {
    image: OwnedImage,
    buffer: OwnedBuffer,
    extent: vk::Extent2D,
}

/// The output's spec: how the display's light is encoded.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OutputSpec {
    pub encoding: OutputEncoding,
    pub levels: DisplayLevels,
    pub working: WorkingSpace,
    /// The gamut HDR maps the display to (SDR is BT.709).
    pub gamut: Gamut,
}

pub struct Tail {
    pub output: Output,
    pub spec: OutputSpec,
    format: vk::Format,
    /// The UI's stencil mask format, when there is a UI.
    mask: Option<vk::Format>,
    encode: Option<Encode>,
    /// The render scale and sharpening (`None`: native, unsharpened).
    scaling: Option<Scaling>,
    scaler: Option<Scaler>,
    ui: Option<UiRenderer>,
    /// The latest UI frame the client step made: kept until replaced,
    /// over any re-create of the passes.
    ui_frame: Option<Arc<ae_ui::Frame>>,
    sampler: Option<SamplerHandle>,
    offscreen: Option<Offscreen>,
    image_id: Option<ResourceId>,
    buffer_id: Option<ResourceId>,
    kept: Option<Kept>,
    keeps: u64,
    /// The next graph appended to copies its display to `kept`.
    keeping: bool,
}

/// Identities of the tail's external bindings (the executor keys their
/// access states by them).
const ID_TARGET: u64 = (0xAE7 << 40) | 10;
const ID_READBACK: u64 = (0xAE7 << 40) | 11;
const ID_KEPT: u64 = 0xAE8 << 40;

impl Tail {
    pub fn new(output: Output, spec: OutputSpec) -> Self {
        Self {
            output,
            spec,
            format: vk::Format::UNDEFINED,
            mask: None,
            encode: None,
            scaling: None,
            scaler: None,
            ui: None,
            ui_frame: None,
            sampler: None,
            offscreen: None,
            image_id: None,
            buffer_id: None,
            kept: None,
            keeps: 0,
            keeping: false,
        }
    }

    /// Render the scene at the internal size `scaling` gives, scale it to
    /// the output's and sharpen it as it says (`None`, or settings that do
    /// nothing: native).
    pub fn with_scaling(mut self, scaling: Option<Scaling>) -> Self {
        self.scaling = scaling.filter(Scaling::active);
        self
    }

    /// The render scale and sharpening, if any.
    pub fn scaling(&self) -> Option<Scaling> {
        self.scaling
    }

    /// The size the scene module renders at for an output of `output`.
    pub fn internal_extent(&self, output: vk::Extent2D) -> vk::Extent2D {
        self.scaling.map_or(output, |s| s.internal(output))
    }

    /// A tail to describe a graph with, no GPU objects: presenting or
    /// reading back in `format`, with the UI's passes when `ui`.
    pub fn described(output: Output, spec: OutputSpec, format: vk::Format, ui: bool) -> Self {
        let mut tail = Self::new(output, spec);
        tail.format = format;
        tail.mask = ui.then_some(vk::Format::D24_UNORM_S8_UINT);
        tail
    }

    /// (Re)create the passes' GPU objects for a target format.
    pub fn create(
        &mut self,
        gpu: &Arc<GpuDevice>,
        bindless: &mut Bindless,
        format: vk::Format,
        frames: usize,
        ui: bool,
    ) -> Result<()> {
        self.retire(bindless);
        self.destroy(gpu);
        self.format = format;
        self.encode = Some(Encode::new(gpu, bindless, self.spec.encoding, format, frames).context("encode")?);
        self.scaler = self
            .scaling
            .map(|s| Scaler::new(gpu, bindless, frames, s))
            .transpose()
            .context("render scale and sharpening")?;
        let ui_gamut = if self.spec.encoding.uses_display() {
            self.spec.working.gamut()
        } else {
            Gamut::Bt709
        };
        let ui_format = if self.spec.encoding.uses_display() {
            crate::encode::DISPLAY_FORMAT
        } else {
            format
        };
        self.ui = ui
            .then(|| UiRenderer::new(gpu, bindless, ui_format, ui_gamut, frames))
            .transpose()
            .context("UI compositor")?;
        self.mask = match self.ui {
            Some(_) => Some(crate::ui::mask_format(gpu)?),
            None => None,
        };
        self.sampler = Some(
            bindless.sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::NEAREST)
                    .min_filter(vk::Filter::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
            )?,
        );
        Ok(())
    }

    /// The offscreen target and its readback buffer, for [`Output::Readback`].
    pub fn create_offscreen(&mut self, gpu: &GpuDevice, extent: vk::Extent2D) -> Result<()> {
        if let Some(mut o) = self.offscreen.take() {
            o.image.destroy(gpu);
            o.buffer.destroy(gpu);
        }
        let desc = ImageDesc::color_2d(
            self.spec.encoding.readback_format(),
            extent.width,
            extent.height,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        );
        let image = OwnedImage::new(gpu, desc, "scene offscreen")?;
        let size = extent.width as u64 * extent.height as u64 * self.spec.encoding.bytes_per_pixel();
        let buffer = OwnedBuffer::new(
            gpu,
            BufferDesc {
                size,
                usage: vk::BufferUsageFlags::TRANSFER_DST,
            },
            MemoryLocation::GpuToCpu,
            "scene readback",
        )?;
        self.offscreen = Some(Offscreen { image, buffer, extent });
        Ok(())
    }

    /// Have the next graph appended to ([`Self::append`]) copy its display,
    /// for an output of `extent`, to an image that stays, for
    /// [`Self::still`]. The device is idle.
    pub fn keep(&mut self, gpu: &GpuDevice, extent: vk::Extent2D) -> Result<()> {
        let extent = self.internal_extent(extent);
        if self.kept.as_ref().is_none_or(|k| k.extent != extent) {
            self.drop_kept(gpu);
            let image = OwnedImage::new(gpu, kept_desc(extent), KEPT_NAME)?;
            self.keeps += 1;
            self.kept = Some(Kept {
                image,
                extent,
                identity: ID_KEPT | self.keeps,
                id: None,
            });
        }
        self.keeping = true;
        Ok(())
    }

    /// Let the kept picture go. The device is idle.
    pub fn drop_kept(&mut self, gpu: &GpuDevice) {
        if let Some(mut kept) = self.kept.take() {
            kept.image.destroy(gpu);
        }
        self.keeping = false;
    }

    /// Whether [`Self::keep`]'s image is there for an output of `extent`.
    pub fn has_kept(&self, extent: vk::Extent2D) -> bool {
        self.kept
            .as_ref()
            .is_some_and(|k| k.extent == self.internal_extent(extent))
    }

    /// A graph with no scene: the kept picture, if there is one, or black,
    /// then the tail as after any scene.
    pub fn still<R>(
        &mut self,
        extent: vk::Extent2D,
        wrap: impl Fn(TailPass) -> R,
    ) -> Result<(FrameGraph<R>, Option<ResourceId>)> {
        let mut graph = FrameGraph::new();
        let internal = self.internal_extent(extent);
        let mut usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::COLOR_ATTACHMENT;
        let kept = self.has_kept(extent);
        if kept {
            usage |= vk::ImageUsageFlags::TRANSFER_DST;
        }
        let desc = ImageDesc::color_2d(crate::encode::DISPLAY_FORMAT, internal.width, internal.height, usage);
        let display = graph.image(crate::encode::DISPLAY_NAME, desc, ResourceClass::Transient);
        let mut kept_id = None;
        if kept {
            // A copy: an HDR output draws its UI on the display.
            let src = graph.image(KEPT_NAME, kept_desc(internal), ResourceClass::External);
            kept_id = Some(src);
            graph
                .pass(
                    "still",
                    PassKind::Transfer,
                    wrap(TailPass::CopyImage { src, dst: display }),
                )
                .access(src, Role::TransferSrc)
                .discard(display, Role::TransferDst);
        } else {
            graph
                .pass("blank", PassKind::Graphics, wrap(TailPass::Blank))
                .color(display, LoadOp::Clear);
        }
        self.keeping = false;
        let backbuffer = self.append(&mut graph, display, extent, wrap)?;
        if let Some(k) = self.kept.as_mut() {
            k.id = kept_id;
        }
        Ok((graph, backbuffer))
    }

    /// Append the tail to a graph that writes `display` (at
    /// [`Self::internal_extent`] of `extent`); returns the backbuffer
    /// resource when presenting.
    pub fn append<R>(
        &mut self,
        graph: &mut FrameGraph<R>,
        display: ResourceId,
        extent: vk::Extent2D,
        wrap: impl Fn(TailPass) -> R,
    ) -> Result<Option<ResourceId>> {
        let keeping = std::mem::take(&mut self.keeping);
        if let Some(kept) = self.kept.as_mut() {
            kept.id = None;
        }
        if keeping && let Some(kept) = self.kept.as_mut() {
            if let ResourceDesc::Image(image) = &mut graph.resources[display.index()].desc {
                image.usage |= vk::ImageUsageFlags::TRANSFER_SRC;
            }
            let dst = graph.image(KEPT_NAME, kept_desc(kept.extent), ResourceClass::External);
            kept.id = Some(dst);
            graph
                .pass(
                    "keep",
                    PassKind::Transfer,
                    wrap(TailPass::CopyImage { src: display, dst }),
                )
                .access(display, Role::TransferSrc)
                .discard(dst, Role::TransferDst)
                .root();
        }
        // The display at the output's size, written whole by a compute pass
        // and then drawn on (the HDR UI) and sampled (the encode).
        let output_display = |graph: &mut FrameGraph<R>, name: &str| {
            graph.image(
                name,
                ImageDesc::color_2d(
                    crate::encode::DISPLAY_FORMAT,
                    extent.width,
                    extent.height,
                    vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::COLOR_ATTACHMENT,
                ),
                ResourceClass::Transient,
            )
        };
        let mut display = display;
        if self.internal_extent(extent) != extent {
            let output = output_display(graph, crate::scaling::SCALED_NAME);
            let name = if self.scaling.is_some_and(|s| s.upscales()) {
                "upscale"
            } else {
                "downscale"
            };
            graph
                .pass(
                    name,
                    PassKind::Compute,
                    wrap(TailPass::Scale { input: display, output }),
                )
                .sampled(display, ShaderStage::Compute)
                .discard(output, Role::StorageImageWrite(ShaderStage::Compute));
            display = output;
        }
        if self.scaling.is_some_and(|s| s.sharpens()) {
            let output = output_display(graph, crate::scaling::SHARPENED_NAME);
            graph
                .pass(
                    "sharpen",
                    PassKind::Compute,
                    wrap(TailPass::Sharpen { input: display, output }),
                )
                .sampled(display, ShaderStage::Compute)
                .discard(output, Role::StorageImageWrite(ShaderStage::Compute));
            display = output;
        }
        let target = match self.output {
            Output::Present => graph.image(
                "backbuffer",
                ImageDesc::color_2d(
                    self.format,
                    extent.width,
                    extent.height,
                    vk::ImageUsageFlags::COLOR_ATTACHMENT,
                ),
                ResourceClass::Backbuffer,
            ),
            Output::Readback => graph.image(
                "readback.target",
                ImageDesc::color_2d(
                    self.spec.encoding.readback_format(),
                    extent.width,
                    extent.height,
                    vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
                ),
                ResourceClass::External,
            ),
        };
        let hdr = self.spec.encoding.uses_display();
        let mask = self.mask.map(|format| {
            graph.image(
                crate::ui::MASK_NAME,
                ImageDesc::depth_2d(
                    format,
                    extent.width,
                    extent.height,
                    vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
                ),
                ResourceClass::Transient,
            )
        });
        let ui = |graph: &mut FrameGraph<R>, on: ResourceId| {
            if let Some(mask) = mask {
                graph
                    .pass("ui", PassKind::Graphics, wrap(TailPass::Ui))
                    .color(on, LoadOp::Load)
                    .depth(mask, LoadOp::Clear);
            }
        };
        if hdr {
            ui(graph, display);
        }
        graph
            .pass("encode", PassKind::Graphics, wrap(TailPass::Encode { display }))
            .sampled(display, ShaderStage::Fragment)
            .color(target, LoadOp::DontCare);
        if !hdr {
            ui(graph, target);
        }
        self.image_id = None;
        self.buffer_id = None;
        match self.output {
            Output::Present => {
                graph
                    .pass("present", PassKind::Present, wrap(TailPass::Present))
                    .present(target)
                    .root();
                Ok(Some(target))
            }
            Output::Readback => {
                let size = extent.width as u64 * extent.height as u64 * self.spec.encoding.bytes_per_pixel();
                let buffer = graph.buffer(
                    "readback.buffer",
                    BufferDesc {
                        size,
                        usage: vk::BufferUsageFlags::TRANSFER_DST,
                    },
                    ResourceClass::External,
                );
                graph
                    .pass(
                        "copy",
                        PassKind::Transfer,
                        wrap(TailPass::Readback { image: target, buffer }),
                    )
                    .access(target, Role::TransferSrc)
                    .discard(buffer, Role::TransferDst);
                graph
                    .pass("host read", PassKind::Transfer, wrap(TailPass::HostRead))
                    .access(buffer, Role::HostRead)
                    .root();
                self.image_id = Some(target);
                self.buffer_id = Some(buffer);
                Ok(None)
            }
        }
    }

    /// The tail's external bindings (the kept display, the offscreen target
    /// and buffer).
    pub fn external(&self, resource: ResourceId) -> Option<Binding> {
        if let Some(k) = self.kept.as_ref().filter(|k| k.id == Some(resource)) {
            return Some(Binding::Image(ImageBinding {
                initial: vk::ImageLayout::UNDEFINED,
                image: k.image.image,
                view: k.image.view,
                format: crate::encode::DISPLAY_FORMAT,
                extent: k.extent,
                range: k.image.range(),
                identity: k.identity,
                sampled: None,
                storage: None,
            }));
        }
        let o = self.offscreen.as_ref()?;
        if Some(resource) == self.image_id {
            return Some(Binding::Image(ImageBinding {
                initial: vk::ImageLayout::UNDEFINED,
                image: o.image.image,
                view: o.image.view,
                format: self.spec.encoding.readback_format(),
                extent: o.extent,
                range: o.image.range(),
                identity: ID_TARGET,
                sampled: None,
                storage: None,
            }));
        }
        if Some(resource) == self.buffer_id {
            return Some(Binding::Buffer(BufferBinding {
                buffer: o.buffer.buffer,
                offset: 0,
                size: o.buffer.size,
                identity: ID_READBACK,
                storage: None,
            }));
        }
        None
    }

    /// Per frame slot: the encode's block and the UI's draw lists.
    pub fn prepare(&mut self, bindless: &mut Bindless, slot: usize, extent: vk::Extent2D) -> Result<()> {
        let s = self.spec;
        let internal = self.internal_extent(extent);
        if let Some(scaler) = self.scaler.as_mut() {
            let luma_row = s.working.gamut().luminance_row();
            scaler.write(slot, internal, extent, s.encoding, s.levels, luma_row);
        }
        if let Some(encode) = self.encode.as_mut() {
            let gamut = if s.encoding.uses_display() {
                s.gamut
            } else {
                Gamut::Bt709
            };
            encode.write(slot, s.encoding, s.levels, s.working, gamut);
        }
        if let Some(ui) = self.ui.as_mut() {
            ui.prepare(bindless, slot, extent, self.ui_frame.clone())?;
        }
        Ok(())
    }

    pub fn record(&self, pass: TailPass, ctx: &PassContext<'_>) -> Result<()> {
        match pass {
            TailPass::Scale { input, output } => {
                self.scaler.as_ref().context("scaling not created")?.record_scale(
                    ctx,
                    ctx.image(input)?,
                    ctx.image(output)?,
                )?;
            }
            TailPass::Sharpen { input, output } => {
                self.scaler.as_ref().context("scaling not created")?.record_sharpen(
                    ctx,
                    ctx.image(input)?,
                    ctx.image(output)?,
                )?;
            }
            TailPass::Ui => {
                if let Some(ui) = &self.ui {
                    ui.record(ctx);
                }
            }
            TailPass::Encode { display } => {
                let sampler = self.sampler.map_or(0, |h| h.index);
                self.encode
                    .as_ref()
                    .context("encode not created")?
                    .record(ctx, ctx.image(display)?, sampler)?;
            }
            TailPass::Readback { image, buffer } => {
                let (image, buffer) = (ctx.image(image)?, ctx.buffer(buffer)?);
                // Every mip, one after another, tightly packed (a test's
                // probe of a mipped image; the frame's target has one).
                let extent = |m: u32| ((image.extent.width >> m).max(1), (image.extent.height >> m).max(1));
                let levels = image.range.level_count;
                let texels: u64 = (0..levels).map(extent).map(|(w, h)| u64::from(w * h)).sum();
                let texel = buffer.size / texels.max(1);
                let mut offset = buffer.offset;
                let regions: Vec<vk::BufferImageCopy> = (0..levels)
                    .map(|m| {
                        let (width, height) = extent(m);
                        let region = vk::BufferImageCopy::default()
                            .buffer_offset(offset)
                            .image_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: image.range.base_mip_level + m,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .image_extent(vk::Extent3D {
                                width,
                                height,
                                depth: 1,
                            });
                        offset += u64::from(width * height) * texel;
                        region
                    })
                    .collect();
                unsafe {
                    ctx.device.cmd_copy_image_to_buffer(
                        ctx.cmd,
                        image.image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        buffer.buffer,
                        &regions,
                    )
                };
            }
            TailPass::CopyBuffer { src, dst } => {
                let (src, dst) = (ctx.buffer(src)?, ctx.buffer(dst)?);
                let region = vk::BufferCopy::default()
                    .src_offset(src.offset)
                    .dst_offset(dst.offset)
                    .size(src.size.min(dst.size));
                unsafe { ctx.device.cmd_copy_buffer(ctx.cmd, src.buffer, dst.buffer, &[region]) };
            }
            TailPass::CopyImage { src, dst } => {
                let (src, dst) = (ctx.image(src)?, ctx.image(dst)?);
                let layers = vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                };
                let region = vk::ImageCopy::default()
                    .src_subresource(layers)
                    .dst_subresource(layers)
                    .extent(vk::Extent3D {
                        width: src.extent.width.min(dst.extent.width),
                        height: src.extent.height.min(dst.extent.height),
                        depth: 1,
                    });
                unsafe {
                    ctx.device.cmd_copy_image(
                        ctx.cmd,
                        src.image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        dst.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[region],
                    )
                };
            }
            // Its pass's clear is all of it.
            TailPass::Blank => {}
            TailPass::HostRead | TailPass::Present => {}
        }
        Ok(())
    }

    /// The last frame read back (offscreen), tightly packed.
    pub fn readback(&mut self) -> Option<Vec<u8>> {
        let bpp = self.spec.encoding.bytes_per_pixel();
        let o = self.offscreen.as_mut()?;
        let bytes = (o.extent.width as u64 * o.extent.height as u64 * bpp) as usize;
        o.buffer.mapped().map(|data| data[..bytes].to_vec())
    }

    pub fn offscreen_extent(&self) -> Option<vk::Extent2D> {
        self.offscreen.as_ref().map(|o| o.extent)
    }

    /// The UI frame to composite from the next prepare on (`None`: keep the
    /// last one).
    pub fn set_ui_frame(&mut self, frame: Option<Arc<ae_ui::Frame>>) {
        if let Some(frame) = frame {
            self.ui_frame = Some(frame);
        }
    }

    pub fn retire(&mut self, bindless: &mut Bindless) {
        if let Some(e) = self.encode.as_mut() {
            e.retire(bindless);
        }
        if let Some(scaler) = self.scaler.as_mut() {
            scaler.retire(bindless);
        }
        if let Some(ui) = self.ui.as_mut() {
            ui.retire(bindless);
        }
        if let Some(s) = self.sampler.take() {
            bindless.retire_sampler(s);
        }
    }

    pub fn destroy(&mut self, gpu: &GpuDevice) {
        if let Some(mut e) = self.encode.take() {
            e.destroy(gpu);
        }
        if let Some(mut scaler) = self.scaler.take() {
            scaler.destroy(gpu);
        }
        self.ui = None;
        self.mask = None;
        self.drop_kept(gpu);
        if let Some(mut o) = self.offscreen.take() {
            o.image.destroy(gpu);
            o.buffer.destroy(gpu);
        }
    }

    /// The tail's names: a scene graph may not declare them.
    pub fn reserved(name: &str) -> bool {
        matches!(name, "backbuffer" | "readback.target" | "readback.buffer")
            || name == KEPT_NAME
            || name == crate::ui::MASK_NAME
            || name == crate::scaling::SCALED_NAME
            || name == crate::scaling::SHARPENED_NAME
    }
}

fn kept_desc(extent: vk::Extent2D) -> ImageDesc {
    ImageDesc::color_2d(
        crate::encode::DISPLAY_FORMAT,
        extent.width,
        extent.height,
        // (Sampled by nothing: an image with a view needs such a usage.)
        vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
    )
}

/// The display a scene graph ends with, checked: an RGBA16F image of the
/// target's size (the internal size, with a render scale) with sampled
/// usage, written by a pass.
pub fn check_display<R>(graph: &FrameGraph<R>, extent: vk::Extent2D) -> Result<ResourceId> {
    let id = graph
        .resources
        .iter()
        .position(|r| r.name == crate::encode::DISPLAY_NAME)
        .map(|i| ResourceId(i as u32))
        .context("the scene graph declares no `display` image (the engine's tail reads it)")?;
    let ResourceDesc::Image(image) = graph.resources[id.index()].desc else {
        anyhow::bail!("`display` is a buffer");
    };
    anyhow::ensure!(
        image.format == crate::encode::DISPLAY_FORMAT
            && image.width == extent.width
            && image.height == extent.height
            && image.usage.contains(vk::ImageUsageFlags::SAMPLED),
        "`display` is {:?} {}x{} ({:?}); the tail reads RGBA16F of the target's size {}x{}, sampled",
        image.format,
        image.width,
        image.height,
        image.usage,
        extent.width,
        extent.height
    );
    anyhow::ensure!(
        graph
            .passes
            .iter()
            .any(|p| p.intents.iter().any(|i| i.resource == id && i.role.load_op().is_some())),
        "no pass writes `display`"
    );
    Ok(id)
}
