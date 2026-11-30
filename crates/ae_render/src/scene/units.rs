//! The units as engine inputs: the instance stream (the sim's columns, one
//! copy per frame in flight), the CPU side of posing (each row's palette
//! range and the pose jobs, the animation table's writes, the model
//! lights' offsets) and the loaded models' buffers. Everything drawn from
//! them is the module's.
//!
//! | Input | Buffer |
//! |---|---|
//! | `engine.units.instances` | per slot: `ATTRIBUTE_COUNT` columns of `capacity` words |
//! | `engine.units.rows` | per slot: each row's palette offset, the pose jobs' rows, their scratch |
//! | `engine.units.anim.cells`, `engine.units.anim.at` | per slot: the frame's table writes |
//! | `engine.units.light_offsets` | per slot: each row's first model light |
//! | `engine.models.vertices`, `engine.models.indices` | the models' geometry (storage; index) |
//! | `engine.models.materials`, `.classes`, `.draws`, `.commands`, `.anim`, `.class_lights`, `.lights` | the model set's tables |
//! | `engine.models.template` | the indirect buffer's first contents (transfer source) |
//! | `engine.models.rest` | the rest palettes (transfer source) |
//!
//! [`Units::settings`] tells the module the shapes; [`Units::prepare`]
//! fills the slot's buffers and returns the frame's counts.

use super::inputs::InputSet;
use crate::bindless::Bindless;
use crate::colorspace::WorkingSpace;
use crate::device::GpuDevice;
use crate::memory::OwnedBuffer;
use crate::models::{self, ModelSet};
use crate::pipeline;
use crate::units::{
    ATTR_CLASS, ATTR_POSE, ATTR_VIEW, ATTRIBUTE_COUNT, Cell, InstanceStream, MAX_CLASSES, NO_POSE, POSE_CELLS,
    UnitsSetup, VIEW_SEEN, pose_cell,
};
use ae_framegraph::BufferDesc;
use anyhow::{Context as _, Result};
use ash::vk;
use gpu_allocator::MemoryLocation;
use std::fmt::Write as _;
use std::sync::Arc;
use std::time::Instant;

/// What one frame's units are.
#[derive(Clone, Copy, Debug, Default)]
pub struct UnitCounts {
    pub rows: u32,
    pub tick: u64,
    pub alpha: f32,
    /// The sim time drawn (s).
    pub sim_time: f32,
    pub jobs: u32,
    pub writes: u32,
    pub lights: u32,
}

struct Slot {
    instances: OwnedBuffer,
    rows: Option<OwnedBuffer>,
    cells: Option<OwnedBuffer>,
    at: Option<OwnedBuffer>,
    light_offsets: Option<OwnedBuffer>,
    uploaded: Option<(u64, u32, bool)>,
    jobs: u32,
    writes: u32,
    lights: u32,
}

pub struct Units {
    pub setup: UnitsSetup,
    set: Option<ModelSet>,
    slots: Vec<Slot>,
    template: Option<OwnedBuffer>,
    rest: Option<OwnedBuffer>,
    classes: [[f32; 4]; MAX_CLASSES],
    seen: u64,
    table_cells: usize,
}

fn host(gpu: &GpuDevice, size: u64, name: &str) -> Result<OwnedBuffer> {
    OwnedBuffer::new(
        gpu,
        BufferDesc {
            size: size.max(16),
            usage: vk::BufferUsageFlags::STORAGE_BUFFER,
        },
        MemoryLocation::CpuToGpu,
        name,
    )
}

impl Units {
    pub fn new(setup: UnitsSetup) -> Self {
        Self {
            setup,
            set: None,
            slots: Vec::new(),
            template: None,
            rest: None,
            classes: [[0.8, 0.8, 0.8, 0.0]; MAX_CLASSES],
            seen: 0,
            table_cells: 0,
        }
    }

    /// Make the buffers and register them (device idle).
    pub fn create(
        &mut self,
        gpu: &Arc<GpuDevice>,
        bindless: &mut Bindless,
        set: &mut InputSet,
        frames: usize,
        working: WorkingSpace,
    ) -> Result<()> {
        self.destroy(gpu);
        let capacity = self.setup.capacity;
        anyhow::ensure!(capacity > 0, "unit capacity 0");
        let model_set = if self.setup.models.iter().any(Option::is_some) {
            Some(
                ModelSet::new(
                    gpu,
                    bindless,
                    &self.setup.models,
                    &self.setup.rigs,
                    capacity,
                    MAX_CLASSES,
                )
                .context("unit models")?,
            )
        } else {
            None
        };
        let mut classes = [[0.8, 0.8, 0.8, 0.0]; MAX_CLASSES];
        for (slot, class) in classes.iter_mut().zip(&self.setup.classes) {
            let c = working.from_gamut(class.gamut, class.color);
            *slot = [c[0], c[1], c[2], class.floats as u32 as f32];
        }
        if let Some(s) = &model_set {
            for c in &s.classes {
                classes[c.class as usize][3] += 2.0;
            }
        }
        self.classes = classes;
        self.table_cells = capacity as usize * POSE_CELLS;
        let cell_bytes = size_of::<Cell>() as u64;
        for _ in 0..frames {
            let models = model_set.is_some();
            self.slots.push(Slot {
                instances: host(gpu, capacity as u64 * ATTRIBUTE_COUNT as u64 * 4, "unit instances")?,
                rows: models
                    .then(|| host(gpu, 3 * capacity as u64 * 4, "unit model rows"))
                    .transpose()?,
                cells: models
                    .then(|| host(gpu, self.table_cells as u64 * cell_bytes, "unit animation writes"))
                    .transpose()?,
                at: models
                    .then(|| host(gpu, self.table_cells as u64 * 4, "unit animation write places"))
                    .transpose()?,
                light_offsets: models
                    .then(|| host(gpu, capacity as u64 * 4, "unit light offsets"))
                    .transpose()?,
                uploaded: None,
                jobs: 0,
                writes: 0,
                lights: 0,
            });
        }
        let storage = vk::BufferUsageFlags::STORAGE_BUFFER;
        let slotted = |slots: &[Slot], f: fn(&Slot) -> Option<&OwnedBuffer>| -> Vec<(vk::Buffer, u64)> {
            slots.iter().filter_map(f).map(|b| (b.buffer, b.size)).collect()
        };
        let instances = slotted(&self.slots, |s| Some(&s.instances));
        set.buffer(bindless, "engine.units.instances", &instances, storage)?;
        if let Some(s) = &model_set {
            for (name, f) in [
                (
                    "engine.units.rows",
                    (|s: &Slot| s.rows.as_ref()) as fn(&Slot) -> Option<&OwnedBuffer>,
                ),
                ("engine.units.anim.cells", |s: &Slot| s.cells.as_ref()),
                ("engine.units.anim.at", |s: &Slot| s.at.as_ref()),
                ("engine.units.light_offsets", |s: &Slot| s.light_offsets.as_ref()),
            ] {
                set.buffer(bindless, name, &slotted(&self.slots, f), storage)?;
            }
            let g = &s.geometry;
            set.buffer_range(
                bindless,
                "engine.models.vertices",
                g.buffer,
                0,
                s.index_offset.max(4),
                storage,
            )?;
            set.buffer_range(
                bindless,
                "engine.models.indices",
                g.buffer,
                s.index_offset,
                (g.size - s.index_offset).max(4),
                vk::BufferUsageFlags::INDEX_BUFFER,
            )?;
            for (name, b) in [
                ("engine.models.materials", &s.materials),
                ("engine.models.classes", &s.class_table),
                ("engine.models.draws", &s.draw_table),
                ("engine.models.commands", &s.class_commands),
                ("engine.models.anim", &s.anim),
                ("engine.models.class_lights", &s.class_light_table),
                ("engine.models.lights", &s.model_light_table),
            ] {
                set.buffer(bindless, name, &[(b.buffer, b.size)], storage)?;
            }
            let transfer = vk::BufferUsageFlags::TRANSFER_SRC;
            let template = crate::upload::buffer(gpu, &s.template, transfer, "unit indirect template")?;
            set.buffer(
                bindless,
                "engine.models.template",
                &[(template.buffer, template.size)],
                transfer,
            )?;
            let rest = crate::upload::buffer_sized(
                gpu,
                s.rest_palettes().len().max(16) as u64,
                s.rest_palettes(),
                transfer,
                "unit rest palettes",
            )?;
            set.buffer(bindless, "engine.models.rest", &[(rest.buffer, rest.size)], transfer)?;
            self.template = Some(template);
            self.rest = Some(rest);
        }
        self.set = model_set;
        self.seen = 0;
        Ok(())
    }

    /// The shapes the module declares by.
    pub fn settings(&self) -> String {
        let mut s = String::new();
        let capacity = self.setup.capacity;
        let _ = writeln!(s, "units.capacity={capacity}");
        let _ = writeln!(s, "units.min_pixels={}", self.setup.min_pixels);
        for (i, c) in self.classes.iter().enumerate() {
            let _ = writeln!(s, "units.class.{i}={},{},{},{}", c[0], c[1], c[2], c[3]);
        }
        if let Some(m) = &self.set {
            let (_, _, entries) = m.palette_layout(capacity);
            let _ = writeln!(s, "models=1");
            let _ = writeln!(s, "models.commands={}", m.commands());
            let _ = writeln!(s, "models.opaque={}", m.opaque);
            let _ = writeln!(s, "models.lights={}", m.light_count);
            let _ = writeln!(s, "models.visible={}", m.visible_len(capacity));
            let _ = writeln!(s, "models.palette={}", entries * models::PALETTE_ENTRY_BYTES);
            let _ = writeln!(s, "models.rest={}", m.rest_palettes().len());
            let _ = writeln!(s, "models.template={}", m.template.len());
            let _ = writeln!(s, "models.cells={}", self.table_cells);
        }
        s
    }

    /// Fill slot `slot` from the feed: the stream's columns, the rows'
    /// palette ranges and pose jobs, the table writes, the light offsets.
    pub fn prepare(&mut self, slot: usize, now: Instant, refract: bool) -> UnitCounts {
        let capacity = self.setup.capacity as usize;
        let cap = self.table_cells;
        let feed = self.setup.feed.clone();
        let stream = match (&self.set, self.slots.get_mut(slot)) {
            (Some(_), Some(s)) => {
                let (mut n, mut cells, mut at) = (
                    0usize,
                    s.cells.as_mut().and_then(OwnedBuffer::mapped),
                    s.at.as_mut().and_then(OwnedBuffer::mapped),
                );
                let stream = feed.take(&mut self.seen, |i, cell| {
                    if let (true, Some(cells), Some(at)) = ((i as usize) < cap, cells.as_deref_mut(), at.as_deref_mut())
                    {
                        cells[n * size_of::<Cell>()..(n + 1) * size_of::<Cell>()]
                            .copy_from_slice(pipeline::slice_bytes(cell));
                        at[n * 4..n * 4 + 4].copy_from_slice(&i.to_ne_bytes());
                        n += 1;
                    }
                });
                s.writes = n as u32;
                stream
            }
            _ => feed.latest(),
        };
        let Some(s) = self.slots.get_mut(slot) else {
            return UnitCounts::default();
        };
        let Some(stream) = stream else {
            s.uploaded = None;
            return UnitCounts {
                writes: s.writes,
                ..UnitCounts::default()
            };
        };
        let rows = stream.len().min(capacity) as u32;
        // The model lights' offsets depend on `refract` (master keyed on it too).
        if s.uploaded != Some((stream.tick, rows, refract)) {
            if let Some(bytes) = s.instances.mapped() {
                for (a, column) in stream.columns.iter().enumerate() {
                    let words = &column[..rows as usize];
                    bytes[a * capacity * 4..a * capacity * 4 + words.len() * 4]
                        .copy_from_slice(pipeline::slice_bytes(words));
                }
            }
            if let Some(set) = &self.set {
                let (jobs, lights) = write_rows(set, s, &stream, rows as usize, capacity, cap, refract);
                s.jobs = jobs;
                s.lights = lights;
            }
            s.uploaded = Some((stream.tick, rows, refract));
        }
        let alpha = stream.alpha(now);
        UnitCounts {
            rows,
            tick: stream.tick,
            alpha,
            sim_time: stream.sim_time(alpha) as f32,
            jobs: s.jobs,
            writes: s.writes,
            lights: s.lights,
        }
    }

    pub fn latest(&self) -> Option<Arc<InstanceStream>> {
        self.setup.feed.latest()
    }

    pub fn destroy(&mut self, gpu: &GpuDevice) {
        for mut s in self.slots.drain(..) {
            s.instances.destroy(gpu);
            for b in [s.rows, s.cells, s.at, s.light_offsets].into_iter().flatten() {
                let mut b = b;
                b.destroy(gpu);
            }
        }
        for b in [self.template.take(), self.rest.take()].into_iter().flatten() {
            let mut b = b;
            b.destroy(gpu);
        }
        if let Some(mut set) = self.set.take() {
            set.destroy(gpu);
        }
    }
}

/// Each row's palette offset (its model's rest palette, or a range of its
/// own when it has records in the table: a pose job), the pose jobs, and
/// the model lights' offsets; returns the jobs and the lights.
fn write_rows(
    set: &ModelSet,
    s: &mut Slot,
    stream: &InstanceStream,
    rows: usize,
    capacity: usize,
    fit: usize,
    refract: bool,
) -> (u32, u32) {
    let class_of = |r: usize| (stream.columns[ATTR_CLASS][r] as usize).min(MAX_CLASSES - 1);
    let mut words = vec![0u32; 3 * capacity];
    let mut offsets = vec![0u32; capacity];
    let mut lights = 0u32;
    let (ranges, scratch, _) = set.palette_layout(capacity as u32);
    let (mut range, mut scratch, mut jobs) = (ranges as u32, scratch as u32, 0);
    for r in 0..rows {
        let n = set.class_lights[class_of(r)][1];
        if n > 0 && (!refract || stream.columns[ATTR_VIEW][r] <= VIEW_SEEN) {
            offsets[r] = lights;
            lights = lights.saturating_add(n);
        }
        let Some(mc) = set.class_model[class_of(r)] else {
            continue;
        };
        let mc = &set.classes[mc];
        let pose = stream.columns[ATTR_POSE][r];
        words[r] = match mc.bones > 0 && pose != NO_POSE && pose_cell(pose) as usize + POSE_CELLS <= fit {
            true => {
                words[capacity + jobs] = r as u32;
                words[2 * capacity + jobs] = scratch;
                jobs += 1;
                scratch += mc.bones;
                range += mc.joints;
                range - mc.joints
            }
            false => mc.palette_offset,
        };
    }
    if let Some(bytes) = s.rows.as_mut().and_then(OwnedBuffer::mapped) {
        bytes[..words.len() * 4].copy_from_slice(pipeline::slice_bytes(&words));
    }
    if let Some(bytes) = s.light_offsets.as_mut().and_then(OwnedBuffer::mapped) {
        bytes[..offsets.len() * 4].copy_from_slice(pipeline::slice_bytes(&offsets));
    }
    (jobs as u32, lights)
}
