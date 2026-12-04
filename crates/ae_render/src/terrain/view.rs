//! The map the main thread and the render thread share, the view the main
//! thread controls (camera and switches), the terrain's edits on their way
//! and the fog of war's feed.

use super::camera::Camera;
use super::heightmap::{Heightmap, Pyramid};
use super::info::{LodView, TerrainInfo, TerrainUpdate, VisionGrid, Wireframe};
use glam::{Vec2, Vec3};
use std::sync::{Arc, Mutex};

/// The map: heights, error pyramid and how they map to the world. Built
/// once on the CPU, shared by the main thread (camera ground height) and the
/// render thread (uploads).
pub struct TerrainSource {
    pub heightmap: Heightmap,
    pub pyramid: Pyramid,
    pub info: TerrainInfo,
    /// Material id per cell (see [`TerrainInfo::has_materials`]).
    pub materials: Option<Vec<u8>>,
}

impl TerrainSource {
    /// World height of the terrain under world point (x, z).
    pub fn height_at(&self, world: Vec2) -> f32 {
        self.heightmap.sample(world / self.info.cell_size) * self.info.height_scale + self.info.height_offset
    }

    /// A camera looking at the middle of the map from the south.
    pub fn overview_camera(&self) -> Camera {
        let (w, h) = self.info.extent();
        let target = Vec2::new(w * 0.5, h * 0.5);
        Camera {
            target,
            ground: self.height_at(target),
            distance: w.max(h) * 0.6,
            yaw: 0.0,
            pitch: 0.75,
            fov_y: 0.8,
        }
    }
}

/// Terrain edits handed to the render thread ([`TerrainApp::terrain_edits`]),
/// applied in order at the start of the next frame, and what has been
/// applied so far.
#[derive(Debug, Default)]
pub struct TerrainEdits {
    pub pending: Vec<TerrainUpdate>,
    /// Updates applied, and the terrain version of the last one.
    pub applied: u32,
    pub version: u32,
    /// Bytes uploaded by the last frame that applied any.
    pub last_bytes: usize,
    pub last_ms: f32,
}

/// What the main thread controls.
#[derive(Clone, Copy, Debug)]
pub struct TerrainView {
    pub camera: Camera,
    pub decal_relief: crate::decals::DecalReliefSettings,
    pub decal_debug: crate::decals::DecalDebug,
    /// Look at a fixed world height instead of the ground under the target.
    pub camera_focus: Option<f32>,
    /// The camera may dive (the client sets it when it draws the water
    /// volume): the eye then keeps out of the waves, see [`clear_of_waves`].
    pub underwater_camera: bool,
    pub tau: f32,
    pub wireframe: Wireframe,
    pub lod_colors: bool,
    pub fog: bool,
    /// Keep the subdivision of this view (fly around a frozen mesh).
    pub frozen: Option<LodView>,
    /// Passed to the render module every frame ([`FrameInput::flags`]).
    pub module_flags: u32,
    /// Shade with the tileset if the app has one ([`TerrainApp::with_tileset`]).
    pub tileset: bool,
    /// The tileset's blend-weight debug view.
    pub weights: bool,
    /// Shade by the vision feed, if the app has one ([`TerrainApp::with_vision`]).
    pub vision: bool,
    /// Draw the water surface, if the app has one ([`TerrainApp::with_water`]).
    pub water: bool,
    /// Animation time (waves, foam, caustics) in seconds; `None`: wall
    /// clock since the app was made when presenting, the frame index / 60
    /// when reading back (deterministic captures and tests).
    pub time: Option<f32>,
    /// Shade by the hills' shadows, if the app has them ([`TerrainApp::with_shadows`]).
    pub shadows: bool,
    /// Hold every animation clock: water, decals, particles and (with the
    /// sim thread stopped) unit animation. The app freezes the clocks at
    /// the frame the pause begins and skips the paused interval on resume.
    pub paused: bool,
    /// Add the bloom to the scene before the tone curve (the app's
    /// [`ToneParams::bloom`] when on; 0 when off).
    pub bloom: bool,
    /// Explosions the client set off for the next frame (the X key,
    /// `--exercise`; `FrameData::shells`): the frame takes them.
    pub shells: [[u32; 4]; 3],
}

impl TerrainView {
    /// The defaults: the overview camera, every switch on but the debug
    /// views.
    pub fn new(source: &TerrainSource) -> Self {
        Self {
            decal_relief: Default::default(),
            decal_debug: Default::default(),
            camera: source.overview_camera(),
            camera_focus: None,
            underwater_camera: false,
            tau: 2.0,
            wireframe: Wireframe::Off,
            lod_colors: false,
            fog: true,
            frozen: None,
            module_flags: 0,
            tileset: true,
            weights: false,
            vision: true,
            water: true,
            time: None,
            shadows: true,
            paused: false,
            bloom: true,
            shells: [[0; 4]; 3],
        }
    }

    /// Set off an explosion of `scale` at `(x, z)` in the next frame
    /// (`water`: over water), if fewer than three are waiting; whether it
    /// was queued.
    pub fn shell(&mut self, x: f32, z: f32, scale: f32, seed: u32, water: bool) -> bool {
        let Some(slot) = self.shells.iter_mut().find(|s| s[2] == 0) else {
            return false;
        };
        let water = if water { ae_render_abi::module::SHELL_WATER } else { 0 };
        *slot = [
            x.to_bits(),
            z.to_bits(),
            scale.max(f32::MIN_POSITIVE).to_bits(),
            seed & !ae_render_abi::module::SHELL_WATER | water,
        ];
        true
    }

    pub fn resolved_camera(&self, source: &TerrainSource) -> Camera {
        Camera {
            ground: self
                .camera_focus
                .unwrap_or_else(|| source.height_at(self.camera.target)),
            ..self.camera
        }
    }

    pub fn lod_view(&self, source: &TerrainSource, width: u32, height: u32) -> LodView {
        let camera = self.resolved_camera(source);
        lod_view_of(camera, self.eye_of(&camera, source), width, height)
    }

    /// Where the camera is, in world space.
    pub fn eye(&self, source: &TerrainSource) -> Vec3 {
        self.eye_of(&self.resolved_camera(source), source)
    }

    pub(crate) fn eye_of(&self, camera: &Camera, source: &TerrainSource) -> Vec3 {
        let mut eye = camera.eye(|p| source.height_at(p));
        if let Some(level) = source.info.water_level.filter(|_| self.underwater_camera) {
            let floor = source.height_at(Vec2::new(eye.x, eye.z)) + 4.0;
            eye.y = clear_of_waves(eye.y, level, floor);
        }
        eye
    }
}

/// How far the moving surface reaches from the water level: the displaced
/// patch is bounded to ±1.6 m, with a margin for the near plane's blend.
pub const WAVE_BAND: f32 = 2.0;

/// An eye height `y` kept out of the waves around `level`, so the swell does
/// not carry the camera in and out of the water: inside the band it moves to
/// the nearer edge, or above the water when the edge below is under `floor`.
pub fn clear_of_waves(y: f32, level: f32, floor: f32) -> f32 {
    if (y - level).abs() >= WAVE_BAND {
        y
    } else if y < level && level - WAVE_BAND >= floor {
        level - WAVE_BAND
    } else {
        level + WAVE_BAND
    }
}

/// One observer's vision for the terrain: line of sight now and cells ever
/// seen, one bit per cell of `grid` (rows of [`VisionGrid::stride`] words).
#[derive(Clone, Debug)]
pub struct VisionFrame {
    pub tick: u64,
    pub los: Vec<u64>,
    pub explored: Vec<u64>,
}

/// Where the sim side publishes vision frames (newest wins) for a grid
/// fixed when the app is made.
#[derive(Debug)]
pub struct VisionFeed {
    pub grid: VisionGrid,
    latest: Mutex<Option<Arc<VisionFrame>>>,
}

impl VisionFeed {
    pub fn new(grid: VisionGrid) -> Self {
        Self {
            grid,
            latest: Mutex::new(None),
        }
    }

    pub fn publish(&self, frame: Arc<VisionFrame>) {
        *self.latest.lock().unwrap_or_else(|p| p.into_inner()) = Some(frame);
    }

    pub fn latest(&self) -> Option<Arc<VisionFrame>> {
        self.latest.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }
}

/// The view a frozen LOD would keep (call on the main thread with the
/// target's size).
pub fn lod_view(source: &TerrainSource, camera: &Camera, width: u32, height: u32) -> LodView {
    let camera = Camera {
        ground: source.height_at(camera.target),
        ..*camera
    };
    lod_view_of(camera, camera.eye(|p| source.height_at(p)), width, height)
}

fn lod_view_of(camera: Camera, eye: Vec3, width: u32, height: u32) -> LodView {
    let view_proj = camera.proj(width as f32 / height.max(1) as f32) * camera.view(eye);
    LodView {
        pos: eye,
        view_proj,
        proj_scale: camera.proj_scale(height as f32),
    }
}
