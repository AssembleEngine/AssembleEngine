//! The engine's side of a game's scene ([`GameInputs`]): the ground, the
//! camera and the client's view switches ([`TerrainView`]), and the
//! client's render options, as the module's engine inputs, settings and
//! frame data.

use super::EngineInputs;
use super::app::EngineSide;
use super::ground::Ground;
use super::inputs::InputSet;
use crate::bindless::Bindless;
use crate::device::GpuDevice;
use crate::executor::Binding;
use crate::terrain::app::TerrainView;
use crate::terrain::renderer::Wireframe;
use ae_framegraph::ResourceDesc;
use ae_render_abi::module::{self as m, FrameData, debug};
use anyhow::Result;
use ash::vk;
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub struct GameInputs {
    pub ground: Ground,
    pub view: Arc<Mutex<TerrainView>>,
    set: InputSet,
    /// The client's render options (`key=value` lines).
    pub options: String,
    /// `DECLARE_*` flags.
    pub flags: u32,
    /// Readback: time steps 1/60 s a frame (deterministic captures).
    pub readback: bool,
    started: Instant,
    last: Option<Instant>,
    frames: u64,
    ground_changed: bool,
}

impl GameInputs {
    pub fn new(ground: Ground, view: Arc<Mutex<TerrainView>>, readback: bool) -> Self {
        Self {
            ground,
            view,
            set: InputSet::new(),
            options: String::new(),
            flags: 0,
            readback,
            started: Instant::now(),
            last: None,
            frames: 0,
            ground_changed: false,
        }
    }
}

impl EngineInputs for GameInputs {
    fn desc(&self, name: &str) -> Option<ResourceDesc> {
        self.set.desc(name)
    }
    fn binding(&self, name: &str, slot: usize) -> Option<Binding> {
        self.set.binding(name, slot)
    }
    fn indices(&self, name: &str) -> [u32; 4] {
        self.set.indices(name)
    }
}

impl EngineSide for GameInputs {
    fn create(&mut self, gpu: &Arc<GpuDevice>, bindless: &mut Bindless, _frames: usize) -> Result<()> {
        self.set.clear();
        self.ground.create(gpu, bindless, &mut self.set)
    }

    fn flags(&self) -> u32 {
        self.flags
    }

    fn settings(&self) -> String {
        format!("{}{}", self.ground.settings(), self.options)
    }

    fn prepare(
        &mut self,
        gpu: &Arc<GpuDevice>,
        _bindless: &mut Bindless,
        _slot: usize,
        extent: vk::Extent2D,
    ) -> Result<FrameData> {
        self.ground_changed |= self.ground.apply_edits(gpu)?;
        let view = *self.view.lock().unwrap_or_else(|p| p.into_inner());
        let source = &self.ground.source;
        let time = view.time.unwrap_or_else(|| {
            if self.readback {
                self.frames as f32 / 60.0
            } else {
                self.started.elapsed().as_secs_f32()
            }
        });
        if !view.paused {
            self.frames += 1;
        }
        // Auto-exposure's step: real time in a window (it keeps adapting
        // while paused), capped so a stall cannot jump the exposure; a
        // readback steps a fixed 1/60 s (deterministic captures).
        let now = Instant::now();
        let dt = if self.readback {
            1.0 / 60.0
        } else {
            self.last.map_or(0.0, |l| now.duration_since(l).as_secs_f32().min(0.1))
        };
        self.last = Some(now);
        let aspect = extent.width as f32 / extent.height.max(1) as f32;
        let camera = view.resolved_camera(source);
        let eye = view.eye(source);
        let proj = camera.proj(aspect);
        let v = camera.view(eye);
        let view_proj = proj * v;
        let (lod_pos, lod_view_proj, lod_scale) = match view.frozen {
            Some(l) => (l.pos, l.view_proj, l.proj_scale),
            None => (eye, view_proj, camera.proj_scale(extent.height as f32)),
        };
        let mut flags = 0;
        for (on, bit) in [
            (view.wireframe == Wireframe::Triangles, debug::WIREFRAME),
            (view.lod_colors, debug::LOD_COLORS),
            (view.fog, debug::FOG),
            (view.tileset, debug::TILESET),
            (view.weights, debug::WEIGHTS),
            (view.vision, debug::VISION),
            (view.water, debug::WATER),
            (view.shadows, debug::SHADOWS),
            (view.paused, debug::PAUSED),
            (view.bloom, debug::BLOOM),
            (view.frozen.is_some(), debug::LOD_FROZEN),
            (view.underwater_camera, debug::UNDERWATER_CAMERA),
        ] {
            if on {
                flags |= bit;
            }
        }
        if std::mem::take(&mut self.ground_changed) {
            flags |= m::FRAME_GROUND_CHANGED;
        }
        let i = &source.info;
        let target = camera.target3();
        Ok(FrameData {
            flags,
            time,
            dt,
            ground_width: i.cells.0 + 1,
            ground_height: i.cells.1 + 1,
            ground_spacing: i.cell_size,
            ground_revision: self.ground.revision,
            view: v.to_cols_array(),
            proj: proj.to_cols_array(),
            view_proj: view_proj.to_cols_array(),
            inv_view_proj: view_proj.inverse().to_cols_array(),
            eye: [eye.x, eye.y, eye.z, camera.fov_y],
            focus: [target.x, target.y, target.z, camera.distance],
            clip: [camera.near(), 0.0, aspect, 0.0],
            lod_view_proj: lod_view_proj.to_cols_array(),
            lod_eye: [lod_pos.x, lod_pos.y, lod_pos.z, lod_scale],
            lod: [view.tau, time, 0.0, 0.0],
            ..FrameData::default()
        })
    }

    fn destroy(&mut self, gpu: &GpuDevice) {
        self.ground.destroy(gpu);
    }
}
