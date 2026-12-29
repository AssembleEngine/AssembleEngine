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
//! | `engine.models.triangles` | per triangle of the indices its slot in its class's commands (u16 pairs) |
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
use crate::units::{MAX_CLASSES, UnitsSetup};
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
}

impl Units {
    pub fn new(setup: UnitsSetup) -> Self {
        Self {
            setup,
            set: None,
            template: None,
            rest: None,
            classes: [[0.8, 0.8, 0.8, 0.0]; MAX_CLASSES],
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
        // Every class has a model: the placeholder where the setup gives
        // none.
        let classes_len = self.setup.classes.len().clamp(1, MAX_CLASSES);
        let models: Vec<_> = (0..classes_len)
            .map(|c| {
                Some(
                    self.setup
                        .models
                        .get(c)
                        .cloned()
                        .flatten()
                        .unwrap_or_else(models::placeholder),
                )
            })
            .collect();
        // A still class is never drawn for more rows than it has.
        let still = &self.setup.still;
        anyhow::ensure!(
            self.setup.classes.len() <= MAX_CLASSES && still.len() <= classes_len,
            "{} unit classes, {} of them still (at most {MAX_CLASSES})",
            self.setup.classes.len(),
            still.len()
        );
        let mut rows = vec![capacity; classes_len - still.len()];
        rows.extend(still.iter().map(|s| s.rows.max(1)));
        let model_set = Some(ModelSet::new(gpu, bindless, &models, &rows, MAX_CLASSES).context("unit models")?);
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
                // Also read as storage: the depth prepass's visibility
                // buffer pulls them (a triangle's index there names it).
                vk::BufferUsageFlags::INDEX_BUFFER | storage,
            )?;
            for (name, b) in [
                ("engine.models.materials", &s.materials),
                ("engine.models.triangles", &s.triangle_table),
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
        let _ = writeln!(s, "units.tick_hz={}", self.setup.tick_hz);
        // The classes there are, and the lights of those that have any: the
        // block has room for 8,124 bytes of settings, and the module takes
        // the rest as left out.
        for (i, c) in self.classes.iter().enumerate().take(self.setup.classes.len()) {
            let _ = writeln!(s, "units.class.{i}={},{},{},{}", c[0], c[1], c[2], c[3]);
        }
        if let Some(m) = &self.set {
            let (ranges, entries) = m.palette_layout(capacity);
            let _ = writeln!(s, "models=1");
            let _ = writeln!(s, "models.commands={}", m.commands());
            let _ = writeln!(s, "models.indices={}", (m.geometry.size - m.index_offset) / 4);
            let [g0, g1, g2, g3] = m.groups;
            let _ = writeln!(s, "models.groups={g0},{g1},{g2},{g3}");
            let _ = writeln!(s, "models.lights={}", m.light_count);
            let _ = writeln!(s, "models.visible={}", m.visible_len());
            let _ = writeln!(s, "models.palette={}", entries * models::PALETTE_ENTRY_BYTES);
            let _ = writeln!(s, "models.rest={}", m.rest_palettes().len());
            let _ = writeln!(s, "models.template={}", m.template.len());
            let _ = writeln!(s, "models.ranges={ranges}");
            for (class, lights) in m.class_lights.iter().enumerate().filter(|(_, l)| l[1] > 0) {
                let _ = writeln!(s, "models.class_lights.{class}={}", lights[1]);
            }
            for (class, model) in m.class_model.iter().enumerate().take(MAX_CLASSES) {
                // (What stands still has no palette of its own and no pose.)
                if class + self.setup.still.len() >= self.setup.classes.len() {
                    break;
                }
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
        let still = &self.setup.still;
        let _ = writeln!(s, "units.still.first={}", self.setup.classes.len() - still.len());
        let _ = writeln!(s, "units.still={}", still.len());
        // `class:rows:name:group` each.
        let named: Vec<String> = (still.iter().zip(self.setup.classes.len() - still.len()..))
            .filter(|(s, _)| s.name != 0)
            .map(|(s, class)| format!("{class}:{}:{:x}:{}", s.rows, s.name, s.group))
            .collect();
        if !named.is_empty() {
            let _ = writeln!(s, "units.still.named={}", named.join(","));
        }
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
