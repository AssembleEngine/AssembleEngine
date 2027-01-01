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
use crate::terrain::info::Wireframe;
use crate::terrain::view::TerrainView;
use ae_framegraph::ResourceDesc;
use ae_render_abi::module::{self as m, FrameData, debug};
use anyhow::Result;
use ash::vk;
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub struct GameInputs {
    pub ground: Ground,
    ground_uploads: Vec<crate::upload::ImageUpdates>,
    pub units: Option<super::units::Units>,
    /// The decals' atlas (with decals).
    pub decals: Option<super::decals::Decals>,
    /// The fog of war: the feed, each slot's planes (line of sight, then
    /// explored) and the tick each slot holds.
    vision: Option<Arc<crate::terrain::view::VisionFeed>>,
    vision_bufs: Vec<crate::memory::OwnedBuffer>,
    vision_written: Vec<Option<u64>>,
    /// The module draws refraction (the model lights then skip the rows
    /// unseen under water, as master's did).
    pub refract: bool,
    working: crate::colorspace::WorkingSpace,
    pub view: Arc<Mutex<TerrainView>>,
    set: InputSet,
    /// The client's render options (`key=value` lines).
    pub options: String,
    /// The inputs' global-set handles, retired together on a rebuild.
    group: Option<crate::bindless::GroupId>,
    /// The water's look (with water).
    pub water_params: Option<crate::water::WaterParams>,
    /// The reflection's divisor (2: half resolution).
    pub reflection_scale: u32,
    /// `DECLARE_*` flags.
    pub flags: u32,
    /// Readback: time steps 1/60 s a frame (deterministic captures).
    pub readback: bool,
    started: Instant,
    /// The pause: when it began, and how long the pauses so far lasted
    /// (the clocks skip them on resume, as master's did).
    paused_at: Option<Instant>,
    paused_for: std::time::Duration,
    last: Option<Instant>,
    frames: u64,
    ground_changed: bool,
}

impl GameInputs {
    pub fn new(ground: Ground, view: Arc<Mutex<TerrainView>>, readback: bool) -> Self {
        Self {
            ground,
            units: None,
            decals: None,
            vision: None,
            ground_uploads: Vec::new(),
            vision_bufs: Vec::new(),
            vision_written: Vec::new(),
            refract: false,
            working: crate::colorspace::WorkingSpace::Bt709,
            view,
            set: InputSet::new(),
            options: String::new(),
            group: None,
            water_params: None,
            reflection_scale: 2,
            flags: 0,
            readback,
            started: Instant::now(),
            paused_at: None,
            paused_for: std::time::Duration::ZERO,
            last: None,
            frames: 0,
            ground_changed: false,
        }
    }

    /// Units drawn from a feed (the instance stream and the models).
    pub fn with_units(mut self, setup: crate::units::UnitsSetup) -> Self {
        self.units = Some(super::units::Units::new(setup));
        self.flags |= m::DECLARE_UNITS;
        self
    }

    /// The scene draws water in these tiers (on a map with water).
    pub fn with_water(mut self, tiers: WaterTiers) -> Self {
        // The volume needs the refraction (master's `declare_flags`).
        self.flags |= m::DECLARE_WATER | tiers.declare_flags(true);
        self.refract = tiers.refract;
        self
    }

    /// The units cast shadows (with units).
    pub fn with_shadows(mut self) -> Self {
        self.flags |= m::DECLARE_SHADOWS;
        self
    }

    /// The module draws decals on the ground from this atlas (it places
    /// them itself: the engine gathers none).
    pub fn with_decals(mut self, decals: super::decals::Decals) -> Self {
        self.decals = Some(decals);
        self
    }

    /// The module draws particles (its own bursts: the engine gathers none).
    pub fn with_particles(mut self) -> Self {
        self.flags |= m::DECLARE_PARTICLES;
        self
    }

    /// The fog of war from an observer's vision feed (`engine.vision`).
    pub fn with_vision(mut self, feed: Arc<crate::terrain::view::VisionFeed>) -> Self {
        self.vision = Some(feed);
        self
    }

    /// The working space the units' class colours are converted into.
    pub fn with_working_space(mut self, working: crate::colorspace::WorkingSpace) -> Self {
        self.working = working;
        self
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
    fn record_uploads(&self, gpu: &GpuDevice, cmd: vk::CommandBuffer, slot: usize) {
        self.ground_uploads[slot].record(gpu, cmd);
    }

    fn render_link(&self) -> Option<Arc<crate::units::RenderLink>> {
        self.units.as_ref().map(|u| u.setup.world.clone())
    }

    /// The view's switches that are declare-time settings (the decals'
    /// relief and debug view): a change redeclares.
    fn revision(&self) -> u64 {
        let view = self.view.lock().unwrap_or_else(|p| p.into_inner());
        let r = view.decal_relief;
        r.mode as u64 | (r.overlap_mode as u64) << 8 | (view.decal_debug as u64) << 16
    }

    fn create(&mut self, gpu: &Arc<GpuDevice>, bindless: &mut Bindless, frames: usize) -> Result<()> {
        // A rebuild gives the last inputs' handles back first.
        if let Some(group) = self.group.take() {
            bindless.retire_group(group);
        }
        self.set.clear();
        for mut old in self.ground_uploads.drain(..) {
            old.destroy(gpu);
        }
        self.ground_uploads.resize_with(frames, Default::default);
        let ((), group) = bindless.group(|b| {
            self.ground.create(gpu, b, &mut self.set)?;
            if let Some(units) = self.units.as_mut() {
                units.create(gpu, b, &mut self.set, self.working)?;
            }
            if let Some(decals) = self.decals.as_mut() {
                decals.create(gpu, b, &mut self.set)?;
            }
            for mut old in self.vision_bufs.drain(..) {
                old.destroy(gpu);
            }
            self.vision_written.clear();
            if let Some(feed) = &self.vision {
                for _ in 0..frames {
                    self.vision_bufs.push(crate::memory::OwnedBuffer::new(
                        gpu,
                        ae_framegraph::BufferDesc {
                            size: 3 * feed.grid.words() as u64 * 8,
                            usage: vk::BufferUsageFlags::STORAGE_BUFFER,
                        },
                        gpu_allocator::MemoryLocation::CpuToGpu,
                        "vision planes",
                    )?);
                }
                self.vision_written = vec![None; frames];
                let bufs: Vec<_> = self.vision_bufs.iter().map(|v| (v.buffer, v.size)).collect();
                self.set
                    .buffer(b, "engine.vision", &bufs, vk::BufferUsageFlags::STORAGE_BUFFER)?;
            }
            Ok(())
        })?;
        self.group = Some(group);
        Ok(())
    }

    fn flags(&self) -> u32 {
        self.flags
    }

    fn settings(&self) -> String {
        let units = self
            .units
            .as_ref()
            .map(super::units::Units::settings)
            .unwrap_or_default();
        let vision = self.vision.as_ref().map_or(String::new(), |f| {
            let v = f.grid;
            format!("vision={},{},{},{}\n", v.width, v.height, v.cell_size, v.stride() * 2)
        });
        let water = self.water_params.map_or(String::new(), |p| {
            let v3 = |v: [f32; 3]| format!("{},{},{}", v[0], v[1], v[2]);
            format!(
                "water.absorption={}\nwater.shallow={}\nwater.deep={}\nwater.wind={},{}\nwater.wind_speed={}\n\
                 water.swell={},{}\nwater.foam={}\nwater.caustics={}\nwater.sub={},{},{}\nwater.outline={}\n\
                 water.reflection_scale={}\n",
                v3(p.absorption),
                v3(p.shallow),
                v3(p.deep),
                p.wind[0],
                p.wind[1],
                p.wind_speed,
                p.swell_amplitude,
                p.swell_length,
                p.foam,
                p.caustics,
                p.sub_tint,
                p.sub_keep,
                p.sub_tint_max,
                u8::from(p.outline),
                self.reflection_scale,
            )
        });
        let decals = self.decals.as_ref().map_or(String::new(), |d| {
            // The view's relief and debug view (keys switch them) come
            // before the client's options, so they win.
            let view = self.view.lock().unwrap_or_else(|p| p.into_inner());
            let r = view.decal_relief;
            format!(
                "{}decals.relief={}\ndecals.debug={}\ndecals.overlap={}\n",
                d.settings(),
                r.mode as u32,
                view.decal_debug as u32,
                r.overlap_mode as u32
            )
        });
        format!(
            "{}{units}{vision}{water}{decals}{}",
            self.ground.settings(),
            self.options
        )
    }

    fn prepare(
        &mut self,
        gpu: &Arc<GpuDevice>,
        bindless: &mut Bindless,
        slot: usize,
        extent: vk::Extent2D,
    ) -> Result<FrameData> {
        let data = self.frame_data(extent)?;
        self.write_slot(gpu, bindless, slot)?;
        Ok(data)
    }

    fn splits(&self) -> bool {
        true
    }

    fn write_slot(&mut self, gpu: &Arc<GpuDevice>, _bindless: &mut Bindless, slot: usize) -> Result<()> {
        // begin_frame waited for this slot's fence. Other slots may
        // still sample the ground, ordered by the upload barriers.
        self.ground.stage_taken(gpu, &mut self.ground_uploads[slot])?;
        if let Some(feed) = &self.vision
            && let Some(buffer) = self.vision_bufs.get_mut(slot)
        {
            let plane = feed.grid.words() * 8;
            match feed.latest() {
                Some(frame) if self.vision_written[slot] != Some(frame.tick) => {
                    if let Some(bytes) = buffer.mapped() {
                        bytes[..plane].copy_from_slice(crate::pipeline::slice_bytes(&frame.los));
                        bytes[plane..2 * plane].copy_from_slice(crate::pipeline::slice_bytes(&frame.explored));
                        bytes[2 * plane..3 * plane].copy_from_slice(crate::pipeline::slice_bytes(&frame.radar));
                    }
                    self.vision_written[slot] = Some(frame.tick);
                }
                Some(_) => {}
                None if self.vision_written[slot].is_none() => {
                    if let Some(bytes) = buffer.mapped() {
                        bytes[..3 * plane].fill(0);
                    }
                    self.vision_written[slot] = Some(u64::MAX);
                }
                None => {}
            }
        }
        Ok(())
    }

    fn frame_data(&mut self, extent: vk::Extent2D) -> Result<FrameData> {
        // Freeze the clocks at the frame the pause begins; afterwards the
        // wall clock skips the paused interval, so resuming neither jumps
        // nor replays it.
        let paused = {
            let view = self.view.lock().unwrap_or_else(|p| p.into_inner());
            view.paused
        };
        let wall_now = Instant::now();
        if paused {
            self.paused_at.get_or_insert(wall_now);
        } else if let Some(at) = self.paused_at.take() {
            self.paused_for += wall_now.saturating_duration_since(at);
        }
        let frame_now = self.paused_at.unwrap_or(wall_now);
        // What the pending ground edits change; `write_slot` stages them.
        self.ground_changed |= self.ground.take_edits();
        let view = {
            let mut shared = self.view.lock().unwrap_or_else(|p| p.into_inner());
            let view = *shared;
            shared.shells = [[0; 4]; 3];
            view
        };
        // The corners the edits changed since the last frame block, and the
        // map's height range (the module's bakes over the ground).
        let (ground_range, changed) = self.ground.frame_edits();
        let water_changed = self.ground.take_water_changed();
        let mut ground_edits = [[0; 4]; m::MAX_GROUND_EDITS];
        ground_edits[..changed.len()].copy_from_slice(&changed);
        let source = &self.ground.source;
        let time = view.time.unwrap_or_else(|| {
            if self.readback {
                self.frames as f32 / 60.0
            } else {
                frame_now
                    .saturating_duration_since(self.started + self.paused_for)
                    .as_secs_f32()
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
            if !water_changed {
                flags |= m::FRAME_WATER_MASK_UNCHANGED;
            }
        }
        // Effects follow the sim when a window shows live frames; a
        // readback keeps `time` (deterministic captures).
        if !self.readback && view.time.is_none() && self.units.is_some() {
            flags |= m::FRAME_SIM_CLOCK;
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
            shells: view.shells,
            ground_edits,
            ground_range,
            ground_edit_count: changed.len() as u32,
            ..FrameData::default()
        })
    }

    fn retire(&mut self, bindless: &mut Bindless) {
        if let Some(group) = self.group.take() {
            bindless.retire_group(group);
        }
    }

    fn destroy(&mut self, gpu: &GpuDevice) {
        // The registry's handles die with it: the group is stale.
        self.group = None;
        for mut uploads in self.ground_uploads.drain(..) {
            uploads.destroy(gpu);
        }
        self.ground.destroy(gpu);
        if let Some(units) = self.units.as_mut() {
            units.destroy(gpu);
        }
        if let Some(decals) = self.decals.as_mut() {
            decals.destroy(gpu);
        }
        for mut b in self.vision_bufs.drain(..) {
            b.destroy(gpu);
        }
    }
}

/// The optional water tiers. An installed graph's set describes which
/// passes own the water effects.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WaterTiers {
    pub reflect: bool,
    pub refract: bool,
    pub waves: bool,
    pub volume: bool,
}

impl WaterTiers {
    /// Encode a request for a graph declaration. Volume requires refraction.
    pub fn declare_flags(self, water: bool) -> u32 {
        if !water {
            return 0;
        }
        (u32::from(self.reflect) * m::DECLARE_WATER_REFLECT)
            | (u32::from(self.refract || self.volume) * m::DECLARE_WATER_REFRACT)
            | (u32::from(self.waves) * m::DECLARE_WATER_WAVES)
            | (u32::from(self.volume) * m::DECLARE_WATER_VOLUME)
    }
}

/// The camera exposure, the bloom's strength and the sun. The exposure is
/// applied by the scene passes before they store into the HDR buffer
/// ([`crate::lighting::exposure`]); with `auto` the display exposure is the
/// metered, eased EV from the exposure image and the tonemap scales the
/// stored scene by the difference.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ToneParams {
    pub ev100: f32,
    /// The sun's direct-normal illuminance (lux): a capture override for
    /// [`crate::lighting::SUN_ILLUMINANCE`].
    pub sun_illuminance: f32,
    /// The sky's illuminance on an upward-facing surface (lux): the
    /// ambient light, the clear colour, the fog and the water's
    /// reflection. Overrides [`crate::lighting::SKY_ILLUMINANCE`].
    pub sky_illuminance: f32,
    /// How much of the graph's bloom joins the scene ([`BLOOM_STRENGTH`]; 0 turns it
    /// off without changing the graph).
    pub bloom: f32,
    /// Automatic exposure (eye adaptation, [`crate::exposure`]): the scene
    /// is stored at `ev100` and the tonemap applies the metered, eased EV
    /// instead. Off: `ev100` is the exposure the scene is stored and shown
    /// at.
    pub auto: bool,
}

impl ToneParams {
    /// The frame's exposure factor.
    pub fn exposure(&self) -> f32 {
        crate::lighting::exposure(self.ev100)
    }
}

impl Default for ToneParams {
    fn default() -> Self {
        Self {
            ev100: crate::lighting::DEFAULT_EV100,
            sun_illuminance: crate::lighting::SUN_ILLUMINANCE,
            sky_illuminance: crate::lighting::SKY_ILLUMINANCE,
            bloom: BLOOM_STRENGTH,
            auto: false,
        }
    }
}

/// How much of the bloom's blurred light joins the scene. RA3's
/// `kBloomStrength` is 0.3, of the brightest texels; of their mean
/// (`bloom_downsample.frag`) 0.5 is about as much light.
pub const BLOOM_STRENGTH: f32 = 0.5;

impl ToneParams {
    /// The module's `tone.*` settings.
    pub fn settings(&self) -> String {
        format!(
            "tone.ev100={}\ntone.sun={}\ntone.sky={}\ntone.bloom={}\ntone.auto={}\n",
            self.ev100,
            self.sun_illuminance,
            self.sky_illuminance,
            self.bloom,
            u8::from(self.auto)
        )
    }
}
