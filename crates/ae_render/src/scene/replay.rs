//! The replay of a scene module's commands ([`ae_render_abi::commands`]):
//! each pass's commands are checked against what the pass declared, then
//! recorded. A command that names a resource the pass did not declare
//! with a fitting role, or a range outside its buffer, or a pipeline of the
//! wrong kind or attachments, stops the frame with an error that names the
//! pass and the command. Nothing is recorded past it. Each draw and
//! dispatch is a span of its pipeline's name ([`PassContext::span`]: per-draw
//! profiling).

use super::pipelines::Built;
use crate::executor::PassContext;
use ae_framegraph::{PassKind, ResourceId, Role};
use ae_render_abi::commands::{Command, Commands, PUSH_BYTES, WHOLE_SIZE};
use anyhow::{Context as _, Result, bail, ensure};
use ash::vk;

/// What a pass declared, as the replay checks it.
#[derive(Clone, Debug, Default)]
pub struct PassInfo {
    pub name: String,
    pub kind: Option<PassKind>,
    /// Every access, `(resource, role)`.
    pub roles: Vec<(u32, Role)>,
    pub colors: Vec<vk::Format>,
    pub depth: Option<vk::Format>,
}

impl PassInfo {
    fn has(&self, resource: u32, pred: impl Fn(Role) -> bool) -> bool {
        self.roles.iter().any(|&(r, role)| r == resource && pred(role))
    }

    fn role(&self, resource: u32) -> Option<Role> {
        self.roles.iter().find(|&&(r, _)| r == resource).map(|&(_, role)| role)
    }
}

// Inside a compute or transfer pass, a buffer declared for storage may also
// be a copy's or fill's operand or an indirect dispatch's arguments: the
// pass's own steps (master's LOD copies its bits and dispatches from what it
// wrote). The graph's barriers cover the declared role; the module orders
// its steps with its own `Barrier` commands.
fn storage_write(role: Role) -> bool {
    matches!(role, Role::StorageBufferWrite(_) | Role::StorageBufferReadWrite(_))
}

fn storage_any(role: Role) -> bool {
    matches!(
        role,
        Role::StorageBufferRead(_) | Role::StorageBufferWrite(_) | Role::StorageBufferReadWrite(_)
    )
}

/// The device limits a command is checked against.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub workgroups: [u32; 3],
    /// Indirect draws with a count above 1.
    pub multi_draw: bool,
    pub max_draw_indirect_count: u32,
}

impl Limits {
    pub fn of(gpu: &crate::device::GpuDevice) -> Self {
        let p = unsafe { gpu.instance.instance.get_physical_device_properties(gpu.physical) };
        let f = unsafe { gpu.instance.instance.get_physical_device_features(gpu.physical) };
        Self {
            workgroups: p.limits.max_compute_work_group_count,
            multi_draw: f.multi_draw_indirect == vk::TRUE,
            max_draw_indirect_count: p.limits.max_draw_indirect_count,
        }
    }
}

const DRAW_BYTES: u64 = 16;
const DRAW_INDEXED_BYTES: u64 = 20;
const DISPATCH_BYTES: u64 = 12;

fn in_range(offset: u64, len: u64, size: u64) -> bool {
    offset.checked_add(len).is_some_and(|end| end <= size)
}

/// Record one pass's commands (the words after its `Pass` header, up to the
/// next one).
pub fn record(
    ctx: &PassContext<'_>,
    layout: vk::PipelineLayout,
    info: &PassInfo,
    pipelines: &[Built],
    limits: &Limits,
    words: &[u32],
) -> Result<()> {
    let device = ctx.device;
    let cmd = ctx.cmd;
    let kind = info.kind.context("pass kind")?;
    let graphics = kind == PassKind::Graphics;
    let mut bound: Option<&Built> = None;
    let mut set_bound = [false; 2];
    // The bound index buffer: its binding's size past the offset, and the
    // index size.
    let mut index: Option<(u64, u64)> = None;
    let buffer = |r: u32, what: &str| {
        ctx.buffer(ResourceId(r))
            .with_context(|| format!("{what}: resource #{r} is not a buffer of this frame"))
    };
    for (n, c) in Commands::new(words).enumerate() {
        let c = c.map_err(anyhow::Error::msg)?;
        let fail = |why: String| anyhow::anyhow!("pass {:?}, command {n} ({c:?}): {why}", info.name);
        let need_graphics = || -> Result<()> {
            if graphics {
                Ok(())
            } else {
                Err(fail("only a graphics pass draws".into()))
            }
        };
        let need_outside = || -> Result<()> {
            if graphics {
                Err(fail(
                    "a graphics pass records only draws (transfers and barriers go in a compute or transfer pass)"
                        .into(),
                ))
            } else {
                Ok(())
            }
        };
        match c {
            Command::Pass(_) => return Err(fail("a pass inside a pass".into())),
            Command::Pipeline(p) => {
                let built = pipelines
                    .get(p as usize)
                    .ok_or_else(|| fail(format!("no pipeline {p}")))?;
                match (kind, built.point) {
                    (PassKind::Graphics, vk::PipelineBindPoint::GRAPHICS) => {
                        if built.colors != info.colors || built.depth != info.depth {
                            return Err(fail(format!(
                                "pipeline {} renders to colours {:?} and depth {:?}; the pass has {:?} and {:?}",
                                built.name, built.colors, built.depth, info.colors, info.depth
                            )));
                        }
                    }
                    (PassKind::Compute, vk::PipelineBindPoint::COMPUTE) => {}
                    _ => return Err(fail(format!("pipeline {} does not run in a {kind:?} pass", built.name))),
                }
                let slot = usize::from(built.point == vk::PipelineBindPoint::COMPUTE);
                unsafe {
                    device.cmd_bind_pipeline(cmd, built.point, built.pipeline);
                    if !set_bound[slot] {
                        device.cmd_bind_descriptor_sets(cmd, built.point, layout, 0, &[ctx.global_set], &[]);
                        set_bound[slot] = true;
                    }
                    if built.dynamic_front_face {
                        device.cmd_set_front_face(cmd, vk::FrontFace::COUNTER_CLOCKWISE);
                    }
                }
                bound = Some(built);
            }
            Command::Push { offset, words } => {
                let len = 4 * words.len() as u32;
                if !offset.is_multiple_of(4) || offset.checked_add(len).is_none_or(|end| end > PUSH_BYTES) || len == 0 {
                    return Err(fail(format!(
                        "{len} push bytes at {offset} (the block is {PUSH_BYTES})"
                    )));
                }
                let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                unsafe { device.cmd_push_constants(cmd, layout, crate::bindless::PUSH_STAGES, offset, &bytes) };
            }
            Command::Viewport {
                x,
                y,
                width,
                height,
                min_depth,
                max_depth,
            } => {
                need_graphics()?;
                if !(0.0..=1.0).contains(&min_depth) || !(0.0..=1.0).contains(&max_depth) || width <= 0.0 {
                    return Err(fail("viewport out of range".into()));
                }
                unsafe {
                    device.cmd_set_viewport(
                        cmd,
                        0,
                        &[vk::Viewport {
                            x,
                            y,
                            width,
                            height,
                            min_depth,
                            max_depth,
                        }],
                    )
                };
            }
            Command::Scissor { x, y, width, height } => {
                need_graphics()?;
                if x < 0 || y < 0 {
                    return Err(fail("a scissor starts inside the target".into()));
                }
                unsafe {
                    device.cmd_set_scissor(
                        cmd,
                        0,
                        &[vk::Rect2D {
                            offset: vk::Offset2D { x, y },
                            extent: vk::Extent2D { width, height },
                        }],
                    )
                };
            }
            Command::IndexBuffer {
                buffer: r,
                offset,
                wide,
            } => {
                need_graphics()?;
                if !info.has(r, |role| role == Role::IndexBuffer) {
                    return Err(fail(format!("resource #{r} is not this pass's index buffer")));
                }
                let b = buffer(r, "index buffer")?;
                let size = if wide { 4 } else { 2 };
                if offset >= b.size || !offset.is_multiple_of(size) {
                    return Err(fail(format!("offset {offset} in a buffer of {}", b.size)));
                }
                unsafe {
                    device.cmd_bind_index_buffer(
                        cmd,
                        b.buffer,
                        b.offset + offset,
                        if wide {
                            vk::IndexType::UINT32
                        } else {
                            vk::IndexType::UINT16
                        },
                    )
                };
                index = Some((b.size - offset, size));
            }
            Command::Draw {
                vertices,
                instances,
                first_vertex,
                first_instance,
            } => {
                need_graphics()?;
                let built = bound
                    .context("draw before a pipeline")
                    .map_err(|e| fail(e.to_string()))?;
                ctx.span(&built.name, || unsafe {
                    device.cmd_draw(cmd, vertices, instances, first_vertex, first_instance)
                });
            }
            Command::DrawIndexed {
                indices,
                instances,
                first_index,
                vertex_offset,
                first_instance,
            } => {
                need_graphics()?;
                let built = bound
                    .context("draw before a pipeline")
                    .map_err(|e| fail(e.to_string()))?;
                let (left, size) = index.ok_or_else(|| fail("an indexed draw without an index buffer".into()))?;
                if (first_index as u64 + indices as u64) * size > left {
                    return Err(fail(format!("indices {first_index}+{indices} past the index buffer")));
                }
                ctx.span(&built.name, || unsafe {
                    device.cmd_draw_indexed(cmd, indices, instances, first_index, vertex_offset, first_instance)
                });
            }
            Command::DrawIndirect {
                buffer: r,
                offset,
                count,
                stride,
            }
            | Command::DrawIndexedIndirect {
                buffer: r,
                offset,
                count,
                stride,
            } => {
                need_graphics()?;
                let built = bound
                    .context("draw before a pipeline")
                    .map_err(|e| fail(e.to_string()))?;
                let indexed = matches!(c, Command::DrawIndexedIndirect { .. });
                let bytes = if indexed { DRAW_INDEXED_BYTES } else { DRAW_BYTES };
                if !info.has(r, |role| role == Role::IndirectBuffer) {
                    return Err(fail(format!("resource #{r} is not this pass's indirect buffer")));
                }
                if indexed && index.is_none() {
                    return Err(fail("an indexed draw without an index buffer".into()));
                }
                let b = buffer(r, "indirect buffer")?;
                if count == 0 {
                    continue;
                }
                if count > 1 && (!limits.multi_draw || count > limits.max_draw_indirect_count) {
                    return Err(fail(format!("{count} draws in one indirect command")));
                }
                if count > 1 && ((stride as u64) < bytes || !stride.is_multiple_of(4)) {
                    return Err(fail(format!("stride {stride}")));
                }
                let span = (count as u64 - 1) * stride as u64 + bytes;
                if !offset.is_multiple_of(4) || !in_range(offset, span, b.size) {
                    return Err(fail(format!("{span} bytes at {offset} in a buffer of {}", b.size)));
                }
                ctx.span(&built.name, || unsafe {
                    if indexed {
                        device.cmd_draw_indexed_indirect(cmd, b.buffer, b.offset + offset, count, stride)
                    } else {
                        device.cmd_draw_indirect(cmd, b.buffer, b.offset + offset, count, stride)
                    }
                });
            }
            Command::Dispatch(g) => {
                let Some(built) = bound.filter(|b| b.point == vk::PipelineBindPoint::COMPUTE) else {
                    return Err(fail("a dispatch without a compute pipeline".into()));
                };
                if (0..3).any(|i| g[i] > limits.workgroups[i]) {
                    return Err(fail(format!("{g:?} workgroups (at most {:?})", limits.workgroups)));
                }
                ctx.span(&built.name, || unsafe { device.cmd_dispatch(cmd, g[0], g[1], g[2]) });
            }
            Command::DispatchIndirect { buffer: r, offset } => {
                let Some(built) = bound.filter(|b| b.point == vk::PipelineBindPoint::COMPUTE) else {
                    return Err(fail("a dispatch without a compute pipeline".into()));
                };
                if !info.has(r, |role| role == Role::IndirectBuffer || storage_any(role)) {
                    return Err(fail(format!("resource #{r} is not this pass's indirect buffer")));
                }
                let b = buffer(r, "indirect buffer")?;
                if !offset.is_multiple_of(4) || !in_range(offset, DISPATCH_BYTES, b.size) {
                    return Err(fail(format!("12 bytes at {offset} in a buffer of {}", b.size)));
                }
                ctx.span(&built.name, || unsafe {
                    device.cmd_dispatch_indirect(cmd, b.buffer, b.offset + offset)
                });
            }
            Command::FillBuffer {
                buffer: r,
                offset,
                size,
                value,
            } => {
                need_outside()?;
                if !info.has(r, |role| role == Role::TransferDst || storage_write(role)) {
                    return Err(fail(format!("resource #{r} is not this pass's transfer destination")));
                }
                let b = buffer(r, "fill")?;
                let size = if size == WHOLE_SIZE {
                    b.size.saturating_sub(offset) & !3
                } else {
                    size
                };
                if !offset.is_multiple_of(4) || !size.is_multiple_of(4) || size == 0 || !in_range(offset, size, b.size)
                {
                    return Err(fail(format!("{size} bytes at {offset} in a buffer of {}", b.size)));
                }
                unsafe { device.cmd_fill_buffer(cmd, b.buffer, b.offset + offset, size, value) };
            }
            Command::CopyBuffer {
                src,
                src_offset,
                dst,
                dst_offset,
                size,
            } => {
                need_outside()?;
                if !info.has(src, |role| role == Role::TransferSrc || storage_any(role))
                    || !info.has(dst, |role| role == Role::TransferDst || storage_write(role))
                {
                    return Err(fail(
                        "the source is not TransferSrc or the destination not TransferDst".into(),
                    ));
                }
                let (s, d) = (buffer(src, "copy source")?, buffer(dst, "copy destination")?);
                let size = if size == WHOLE_SIZE {
                    (s.size.saturating_sub(src_offset)).min(d.size.saturating_sub(dst_offset))
                } else {
                    size
                };
                if size == 0 || !in_range(src_offset, size, s.size) || !in_range(dst_offset, size, d.size) {
                    return Err(fail(format!("{size} bytes from {src_offset} to {dst_offset}")));
                }
                if s.buffer == d.buffer
                    && s.offset + src_offset < d.offset + dst_offset + size
                    && d.offset + dst_offset < s.offset + src_offset + size
                {
                    return Err(fail("the copy's ranges overlap".into()));
                }
                let region = vk::BufferCopy {
                    src_offset: s.offset + src_offset,
                    dst_offset: d.offset + dst_offset,
                    size,
                };
                unsafe { device.cmd_copy_buffer(cmd, s.buffer, d.buffer, &[region]) };
            }
            Command::Barrier(b) => {
                need_outside()?;
                let barrier = vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::from_raw(b.src_stages))
                    .src_access_mask(vk::AccessFlags2::from_raw(b.src_access))
                    .dst_stage_mask(vk::PipelineStageFlags2::from_raw(b.dst_stages))
                    .dst_access_mask(vk::AccessFlags2::from_raw(b.dst_access));
                unsafe {
                    device.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&barrier)),
                    )
                };
            }
            Command::ClearImage { image, value } => {
                need_outside()?;
                let image_layout = match info.role(image) {
                    Some(Role::TransferDst) => vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    Some(Role::StorageImageWrite(_) | Role::StorageImageReadWrite(_)) => vk::ImageLayout::GENERAL,
                    _ => {
                        return Err(fail(format!(
                            "resource #{image} is not this pass's transfer destination"
                        )));
                    }
                };
                let i = ctx.image(ResourceId(image)).map_err(|e| fail(e.to_string()))?;
                if i.range.aspect_mask != vk::ImageAspectFlags::COLOR {
                    return Err(fail("only a colour image clears".into()));
                }
                unsafe {
                    device.cmd_clear_color_image(
                        cmd,
                        i.image,
                        image_layout,
                        &vk::ClearColorValue { float32: value },
                        &[i.range],
                    )
                };
            }
            Command::VertexBuffer {
                binding,
                buffer: r,
                offset,
            } => {
                need_graphics()?;
                if !info.has(r, |role| role == Role::VertexBuffer) {
                    return Err(fail(format!("resource #{r} is not this pass's vertex buffer")));
                }
                if bound.is_none_or(|b| binding >= b.vertex_bindings) {
                    return Err(fail(format!("binding {binding} is not one the bound pipeline reads")));
                }
                let b = buffer(r, "vertex buffer")?;
                if offset >= b.size {
                    return Err(fail(format!("offset {offset} in a buffer of {}", b.size)));
                }
                unsafe { device.cmd_bind_vertex_buffers(cmd, binding, &[b.buffer], &[b.offset + offset]) };
            }
            Command::FrontFace { clockwise } => {
                need_graphics()?;
                if !bound.is_some_and(|b| b.dynamic_front_face) {
                    return Err(fail("the bound pipeline has no dynamic front face".into()));
                }
                unsafe {
                    device.cmd_set_front_face(
                        cmd,
                        if clockwise {
                            vk::FrontFace::CLOCKWISE
                        } else {
                            vk::FrontFace::COUNTER_CLOCKWISE
                        },
                    )
                };
            }
        }
    }
    Ok(())
}

/// Split a frame's command stream into each pass's words: `None` for a pass
/// the stream does not open. Passes open in increasing order, each once.
pub fn split(words: &[u32], passes: usize) -> Result<Vec<Option<std::ops::Range<usize>>>> {
    let mut out = vec![None; passes];
    let mut at = 0usize;
    let mut open: Option<(usize, usize)> = None;
    let mut last: Option<u32> = None;
    while at < words.len() {
        let header = words[at];
        let (op, n) = (header & 0xffff, (header >> 16) as usize);
        ensure!(
            at + 1 + n <= words.len(),
            "the command at word {at} runs past the stream"
        );
        if op == ae_render_abi::commands::OP_PASS {
            ensure!(n == 1, "a pass header has {n} words");
            let pass = words[at + 1];
            ensure!(
                (pass as usize) < passes,
                "commands for pass {pass}; the graph has {passes}"
            );
            if let Some(prev) = last {
                ensure!(pass > prev, "pass {pass} opens after pass {prev}");
            }
            if let Some((p, start)) = open.take() {
                out[p] = Some(start..at);
            }
            open = Some((pass as usize, at + 2));
            last = Some(pass);
        } else if open.is_none() {
            bail!("a command before any pass");
        }
        at += 1 + n;
    }
    if let Some((p, start)) = open {
        out[p] = Some(start..words.len());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ae_render_abi::commands::CommandWriter;

    #[test]
    fn a_frame_splits_into_its_passes() {
        let mut w = CommandWriter::new();
        w.push(Command::Pass(0));
        w.push(Command::Dispatch([1, 1, 1]));
        w.push(Command::Pass(2));
        w.push(Command::Pipeline(0));
        w.push(Command::Draw {
            vertices: 3,
            instances: 1,
            first_vertex: 0,
            first_instance: 0,
        });
        let ranges = split(&w.words, 3).unwrap();
        assert_eq!(ranges[0], Some(2..6));
        assert_eq!(ranges[1], None);
        assert_eq!(ranges[2], Some(8..w.words.len()));
        // Out of order, repeated, unknown or headless streams are refused.
        let mut bad = CommandWriter::new();
        bad.push(Command::Pass(1));
        bad.push(Command::Pass(0));
        assert!(split(&bad.words, 2).unwrap_err().to_string().contains("opens after"));
        assert!(split(&w.words, 2).unwrap_err().to_string().contains("the graph has 2"));
        let mut headless = CommandWriter::new();
        headless.push(Command::Dispatch([1, 1, 1]));
        assert!(split(&headless.words, 1).is_err());
    }
}
