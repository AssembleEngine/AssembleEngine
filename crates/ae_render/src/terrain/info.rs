//! The map as the renderer sees it, the view's LOD, the vision grid's
//! layout and the terrain's edits as texels: the types the engine's inputs,
//! the client and the scene host share.

use super::heightmap::{Heightmap, Pyramid};
use crate::upload;
use glam::{Mat4, Vec3, Vec4};

/// The cell layout of the vision (fog of war) planes a renderer can show:
/// one bit per cell, rows of `stride` 64-bit words.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VisionGrid {
    pub width: u32,
    pub height: u32,
    pub cell_size: f32,
}

impl VisionGrid {
    /// 64-bit words per row.
    pub fn stride(&self) -> usize {
        (self.width as usize).div_ceil(64)
    }

    /// 64-bit words of one plane.
    pub fn words(&self) -> usize {
        self.stride() * self.height as usize
    }
}

/// What the LOD is computed for (kept apart from the render camera so it
/// can be frozen).
#[derive(Clone, Copy, Debug)]
pub struct LodView {
    pub pos: Vec3,
    pub view_proj: Mat4,
    /// Pixels per world unit at distance 1 along the view axis.
    pub proj_scale: f32,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Wireframe {
    Off,
    Triangles,
}

/// The map as the terrain shaders see it.
#[derive(Clone, Copy, Debug)]
pub struct TerrainInfo {
    pub cells: (u32, u32),
    pub root_cells: u32,
    pub cell_size: f32,
    /// World height = normalised sample × scale + offset.
    pub height_scale: f32,
    pub height_offset: f32,
    /// World height of the water surface, if the map has water.
    pub water_level: Option<f32>,
    /// A material id per cell (`cells.0 × cells.1`, row-major) colours the
    /// ground; without it the colour comes from height and slope.
    pub has_materials: bool,
}

impl TerrainInfo {
    pub fn new(
        heightmap: &Heightmap,
        pyramid: &Pyramid,
        cell_size: f32,
        height_scale: f32,
        height_offset: f32,
        water_level: Option<f32>,
    ) -> Self {
        let (cx, cy) = heightmap.cells();
        Self {
            cells: (cx as u32, cy as u32),
            root_cells: pyramid.root_cells as u32,
            cell_size,
            height_scale,
            height_offset,
            water_level,
            has_materials: false,
        }
    }

    pub fn extent(&self) -> (f32, f32) {
        (
            self.cells.0 as f32 * self.cell_size,
            self.cells.1 as f32 * self.cell_size,
        )
    }
}

/// Texels to rewrite after the terrain changed (see
/// [`super::edit::TerrainEditor`]): regions of the height texture, the
/// pyramid and error mips, and the material texture. Applied all at once,
/// so a frame never sees new heights with old pyramid bounds.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TerrainUpdate {
    /// Terrain version this brings the textures to (for reports).
    pub version: u32,
    pub heights: Vec<upload::Region>,
    pub pyramid: Vec<upload::Region>,
    pub errors: Vec<upload::Region>,
    pub materials: Vec<upload::Region>,
    /// Shadow heights ([`super::sun`]).
    pub shadows: Vec<upload::Region>,
}

impl TerrainUpdate {
    pub fn bytes(&self) -> usize {
        [
            &self.heights,
            &self.pyramid,
            &self.errors,
            &self.materials,
            &self.shadows,
        ]
        .iter()
        .flat_map(|r| r.iter())
        .map(|r| r.bytes.len())
        .sum()
    }
}

/// The six planes of `view_proj` (Vulkan clip space, reverse-Z with an
/// infinite far plane), normalised, inside where `dot(n, p) + d >= 0`.
pub fn frustum_planes(view_proj: Mat4) -> [[f32; 4]; 6] {
    let r = |i: usize| view_proj.row(i);
    let ps: [Vec4; 6] = [
        r(3) + r(0),
        r(3) - r(0),
        r(3) + r(1),
        r(3) - r(1),
        r(3) - r(2),
        Vec4::new(0.0, 0.0, 0.0, 1.0),
    ];
    ps.map(|p| (p / p.truncate().length().max(1e-20)).to_array())
}
