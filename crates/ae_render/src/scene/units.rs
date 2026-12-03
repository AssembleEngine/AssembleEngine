//! The units as engine inputs: the loaded models' buffers and the shapes
//! the module sizes its own by. The units themselves reach the module as
//! the render world ([`crate::units::RenderLink`]), which it reads and
//! turns into its instance rows, poses and draws; everything drawn is the
//! module's.
//!
//! | Input | Buffer |
//! |---|---|
//! | `engine.models.vertices`, `engine.models.indices` | the models' geometry (storage; index) |
//! | `engine.models.materials`, `.classes`, `.draws`, `.commands`, `.anim`, `.class_lights`, `.lights` | the model set's tables |
//! | `engine.models.template` | the indirect buffer's first contents (transfer source) |
//! | `engine.models.rest` | the rest palettes (transfer source) |
//!
//! [`Units::settings`] tells the module the shapes and each class's model:
//! its rest palette, joints, bones and lights, and the model id it poses
//! by.

use super::inputs::InputSet;
use crate::bindless::Bindless;
use crate::colorspace::WorkingSpace;
use crate::device::GpuDevice;
use crate::memory::OwnedBuffer;
use crate::models::{self, ModelSet};
use crate::units::{MAX_CLASSES, POSE_CELLS, UnitsSetup};
use anyhow::{Context as _, Result};
use ash::vk;
use std::fmt::Write as _;
use std::sync::Arc;

pub struct Units {
    pub setup: UnitsSetup,
    set: Option<ModelSet>,
    template: Option<OwnedBuffer>,
    rest: Option<OwnedBuffer>,
    classes: [[f32; 4]; MAX_CLASSES],
    table_cells: usize,
}

impl Units {
    pub fn new(setup: UnitsSetup) -> Self {
        Self {
            setup,
            set: None,
            template: None,
            rest: None,
            classes: [[0.8, 0.8, 0.8, 0.0]; MAX_CLASSES],
            table_cells: 0,
        }
    }

    /// Make the buffers and register them (device idle).
    pub fn create(
        &mut self,
        gpu: &Arc<GpuDevice>,
        bindless: &mut Bindless,
        set: &mut InputSet,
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
        let storage = vk::BufferUsageFlags::STORAGE_BUFFER;
        if let Some(s) = &model_set {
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
            let (ranges, scratch, _) = m.palette_layout(capacity);
            let _ = writeln!(s, "models.ranges={ranges}");
            let _ = writeln!(s, "models.scratch={scratch}");
            for (class, lights) in m.class_lights.iter().enumerate().take(MAX_CLASSES) {
                let _ = writeln!(s, "models.class_lights.{class}={}", lights[1]);
            }
            for (class, model) in m.class_model.iter().enumerate().take(MAX_CLASSES) {
                if let Some(mc) = model.map(|i| &m.classes[i]) {
                    let posed = self.setup.posed.get(class).copied().flatten().unwrap_or(0);
                    let _ = writeln!(
                        s,
                        "models.class.{class}={},{},{},{posed}",
                        mc.palette_offset, mc.bones, mc.joints
                    );
                }
            }
        }
        let _ = writeln!(s, "units.looks={}", self.setup.looks);
        s
    }

    pub fn destroy(&mut self, gpu: &GpuDevice) {
        for b in [self.template.take(), self.rest.take()].into_iter().flatten() {
            let mut b = b;
            b.destroy(gpu);
        }
        if let Some(mut set) = self.set.take() {
            set.destroy(gpu);
        }
    }
}
