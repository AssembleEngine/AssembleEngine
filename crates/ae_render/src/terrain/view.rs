//! The map the main thread and the render thread share, the view the main
//! thread controls (camera and switches), the terrain's edits on their way
//! and the fog of war's feed.

use super::camera::Camera;
use super::cells::{CellGround, GroundRange, corner_sample};
use super::heightmap::{Heightmap, bilinear};
use super::info::{LodView, TerrainInfo, TerrainUpdate, VisionGrid, Wireframe};
use glam::{Vec2, Vec3};
use std::sync::{Arc, Mutex};

/// Where a map's heights come from.
pub enum SourceGround {
    /// The map's cells: the textures read their corners on the fly, and
    /// the map has a material per cell. The slot holds the
    /// ground the renderer shows.
    Cells(Arc<Mutex<Arc<dyn CellGround>>>),
    /// A corner heightmap (normalised samples), with no cells and no
    /// materials (generated maps and tests).
    Corners(Heightmap),
}

/// The map: its ground and how it maps to the world. Shared by the main
/// thread (camera ground height) and the render thread (uploads).
pub struct TerrainSource {
    pub ground: SourceGround,
    pub info: TerrainInfo,
    /// The height range of the ground the source was made from, by tiles
    /// (the terrain editor carries it on).
    pub range: GroundRange,
}

impl TerrainSource {
    /// A map from a corner heightmap and its info.
    pub fn corners(heightmap: Heightmap, info: TerrainInfo) -> Self {
        let range = GroundRange::new(
            (heightmap.width, heightmap.height),
            heightmap.sampler(info.height_scale, info.height_offset),
        );
        Self {
            ground: SourceGround::Corners(heightmap),
            info,
            range,
        }
    }

    /// A map of `ground`'s cells, `cell_size` world units each, its
    /// corners normalised with `scale_offset` or with their own range when
    /// `None` ([`Heightmap::from_corners`]), and a water surface at `water`.
    /// The corner heightmap is made for the range, then dropped.
    pub fn cells(
        ground: Arc<dyn CellGround>,
        cell_size: f32,
        scale_offset: Option<(f32, f32)>,
        water: Option<f32>,
    ) -> Self {
        let (heightmap, scale, offset) =
            Heightmap::from_corners(ground.cells(), |x, y| ground.corner(x, y), scale_offset);
        let info = TerrainInfo::new(&heightmap, cell_size, scale, offset, water);
        let range = GroundRange::new((heightmap.width, heightmap.height), heightmap.sampler(scale, offset));
        Self {
            ground: SourceGround::Cells(Arc::new(Mutex::new(ground))),
            info,
            range,
        }
    }

    /// The ground shown, if the map has cells.
    pub fn cell_ground(&self) -> Option<Arc<dyn CellGround>> {
        match &self.ground {
            SourceGround::Cells(slot) => Some(slot.lock().unwrap_or_else(|p| p.into_inner()).clone()),
            SourceGround::Corners(_) => None,
        }
    }

    /// Show `ground` from now on: [`Self::height_at`] (the camera, the
    /// HUD's picks) reads it. The caller hands the renderer the texture
    /// regions that take the textures to it ([`TerrainEdits`]). A map of
    /// corners has no ground to replace: nothing changes.
    pub fn show(&self, ground: Arc<dyn CellGround>) {
        if let SourceGround::Cells(slot) = &self.ground {
            debug_assert_eq!(ground.cells(), {
                let (cx, cy) = self.info.cells;
                (cx as usize, cy as usize)
            });
            *slot.lock().unwrap_or_else(|p| p.into_inner()) = ground;
        }
    }

    /// The map has a material per cell (it has cells).
    pub fn has_materials(&self) -> bool {
        matches!(self.ground, SourceGround::Cells(_))
    }

    /// Corners across and down.
    pub fn corners_size(&self) -> (usize, usize) {
        let (cx, cy) = self.info.cells;
        (cx as usize + 1, cy as usize + 1)
    }

    /// The height texture's samples (normalised corners, row-major).
    pub fn corner_samples(&self) -> Vec<f32> {
        match &self.ground {
            SourceGround::Corners(hm) => hm.data.clone(),
            SourceGround::Cells(_) => {
                let ground = self.cell_ground().expect("cells");
                let (w, h) = self.corners_size();
                let (scale, offset) = (self.info.height_scale, self.info.height_offset);
                (0..h)
                    .flat_map(|y| (0..w).map(move |x| (x, y)))
                    .map(|(x, y)| corner_sample(&*ground, scale, offset, x, y))
                    .collect()
            }
        }
    }

    /// The lowest and highest world height of `samples`, the height
    /// texture's samples of the ground shown when they were made
    /// ([`Self::corner_samples`]): the range the textures made from them
    /// show, whatever ground the source was made from ([`Self::range`]).
    pub fn range_of_samples(&self, samples: &[f32]) -> [f32; 2] {
        let (w, h) = self.corners_size();
        assert_eq!(samples.len(), w * h, "one sample per corner");
        let (scale, offset) = (self.info.height_scale, self.info.height_offset);
        GroundRange::new((w, h), |x, y| samples[y * w + x] * scale + offset).range()
    }

    /// The material per cell (row-major), if the map has cells.
    pub fn materials(&self) -> Option<Vec<u8>> {
        let ground = self.cell_ground()?;
        let (cx, cy) = ground.cells();
        Some(
            (0..cy)
                .flat_map(|y| (0..cx).map(move |x| (x, y)))
                .map(|(x, y)| ground.material(x, y))
                .collect(),
        )
    }

    /// World height of the terrain under world point (x, z).
    pub fn height_at(&self, world: Vec2) -> f32 {
        let p = world / self.info.cell_size;
        let sample = match &self.ground {
            SourceGround::Corners(hm) => hm.sample(p),
            SourceGround::Cells(slot) => {
                let ground = slot.lock().unwrap_or_else(|p| p.into_inner()).clone();
                let (scale, offset) = (self.info.height_scale, self.info.height_offset);
                bilinear(
                    |x, y| corner_sample(&*ground, scale, offset, x.max(0) as usize, y.max(0) as usize),
                    p,
                )
            }
        };
        sample * self.info.height_scale + self.info.height_offset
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
    /// Bytes staged by the last frame that applied any.
    pub last_bytes: usize,
    /// CPU time to prepare these regions, excluding GPU execution.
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
    /// The height the camera looks at with no [`Self::camera_focus`], on its
    /// way to the ground under the target: the client glides it there as the
    /// camera pans over cliffs. `None`: the ground.
    pub pivot: Option<f32>,
    /// The camera may dive (the client sets it when it draws the water
    /// volume): the eye then keeps out of the waves, see [`clear_of_waves`].
    pub underwater_camera: bool,
    /// How far over its pitch the camera looks down, radians, to rise for a
    /// hill before it reaches it ([`Camera::rise_ahead`]): the client sets it
    /// as input moves the camera. At 0 only the ground under the eye lifts it.
    pub rise: f32,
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
            pivot: None,
            underwater_camera: false,
            rise: 0.0,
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
                .or(self.pivot)
                .unwrap_or_else(|| source.height_at(self.camera.target)),
            ..self.camera
        }
    }

    /// [`Camera::rise_ahead`] over the map for the camera as it is now.
    pub fn rise_ahead(&self, source: &TerrainSource) -> f32 {
        let top = source.info.height_offset + source.info.height_scale;
        self.resolved_camera(source).rise_ahead(top, |p| source.height_at(p))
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
        let mut eye = camera.eye_raised(self.rise, |p| source.height_at(p));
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

/// One observer's vision for the terrain: line of sight now, cells ever
/// seen and radar coverage now, one bit per cell of `grid` (rows of [`VisionGrid::stride`] words).
#[derive(Clone, Debug)]
pub struct VisionFrame {
    pub tick: u64,
    pub los: Vec<u64>,
    pub explored: Vec<u64>,
    /// Radar coverage now (with or without line of sight).
    pub radar: Vec<u64>,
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
