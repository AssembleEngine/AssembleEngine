//! The scene's frame block (`terrain_common.glsl`'s `FrameUBO`, master's
//! `terrain::renderer::FrameUbo`): the camera, the LOD's view, the map, the
//! sun, the switches, fog, water, vision, the units' shadow cascades, the
//! effects' time and the photometry. The terrain, the units, the water and
//! the decals read it. One `Upload` uniform buffer, written each frame.

use crate::settings::Config;
use ae_render_sdk::abi::module::{FrameData, debug};
use glam::{Mat4, Vec3, Vec4};

/// The most leaves one frame draws (`terrain_common.glsl`).
pub const MAX_DRAW_LEAVES: u32 = 1 << 21;

pub const FLAG_LOD_COLORS: u32 = 1;
pub const FLAG_WIRE_TRIS: u32 = 2;
pub const FLAG_MATERIALS: u32 = 8;
pub const FLAG_TILESET: u32 = 16;
pub const FLAG_WEIGHTS: u32 = 32;
pub const FLAG_VISION: u32 = 64;
pub const FLAG_WATER: u32 = 128;
pub const FLAG_SHADOWS: u32 = 256;
/// The map's edge look (`Config::edges`) in bits 9..11.
pub const EDGE_SHIFT: u32 = 9;

/// The units' shadow cascades as the shaders read them (`shadow.rs`).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CascadeUniforms {
    pub axes: [[f32; 4]; 3],
    pub origin: [[f32; 4]; crate::shadows::CASCADES],
    pub scale: [[f32; 4]; crate::shadows::CASCADES],
    /// The receivers' level of detail (`shadows::ShadowLod::uniform`,
    /// `shadow_pages.glsl`'s `shadowLodAt`).
    pub lod: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FrameUbo {
    pub view_proj: [f32; 16],
    pub cam_pos: [f32; 4],
    pub lod_cam_pos: [f32; 4],
    pub lod_frustum: [[f32; 4]; 6],
    pub draw_frustum: [[f32; 4]; 6],
    pub lod: [f32; 4],
    pub map: [f32; 4],
    pub height: [f32; 4],
    pub sun: [f32; 4],
    pub cfg: [u32; 4],
    pub fog: [f32; 4],
    pub water: [f32; 4],
    pub vision: [f32; 4],
    pub unit_shadow: CascadeUniforms,
    pub effects: [f32; 4],
    pub photometry: [f32; 4],
    pub decal_relief: [u32; 4],
    pub clouds: crate::clouds::CloudUniforms,
    pub sky: [u32; 4],
    /// `vision.rs`: `fogLook`, `fogPulse`.
    pub fog_look: [[f32; 4]; 2],
}

/// Direction to the sun (unit length), the engine's (`terrain/sun.rs`). The
/// hills' shadows march toward it and bake again when it moves
/// (`hills.rs`).
pub fn sun_direction() -> Vec3 {
    Vec3::new(-0.5, 0.55, 0.35).normalize()
}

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

pub fn mat(m: &[f32; 16]) -> Mat4 {
    Mat4::from_cols_array(m)
}

/// The frame's switches, as `FrameData::flags` carries them.
pub fn on(f: &FrameData, bit: u32) -> bool {
    f.flags & bit != 0
}

/// What else shapes the block this frame.
pub struct Extras {
    pub max_depth: u32,
    pub vision: Option<[f32; 4]>,
    pub water_drawn: bool,
    pub unit_shadow: CascadeUniforms,
    /// The decals' relief (master's defaults without decals).
    pub relief: crate::decals::ReliefSettings,
    pub clouds: crate::clouds::CloudUniforms,
    /// `sky_map.glsl`'s indices (`sky.rs`).
    pub sky: [u32; 4],
    /// The fog of war's look (`vision.rs`).
    pub fog_look: [[f32; 4]; 2],
}

pub fn build(c: &Config, f: &FrameData, x: &Extras) -> FrameUbo {
    let g = &c.ground;
    let view_proj = mat(&f.view_proj);
    let lod_view_proj = mat(&f.lod_view_proj);
    let mut flags = 0;
    if on(f, debug::LOD_COLORS) {
        flags |= FLAG_LOD_COLORS;
    }
    if on(f, debug::WIREFRAME) {
        flags |= FLAG_WIRE_TRIS;
    }
    if g.has_materials {
        flags |= FLAG_MATERIALS;
    }
    if g.tileset && on(f, debug::TILESET) {
        flags |= FLAG_TILESET;
        if on(f, debug::WEIGHTS) {
            flags |= FLAG_WEIGHTS;
        }
    }
    if x.vision.is_some() && on(f, debug::VISION) {
        flags |= FLAG_VISION;
    }
    if g.water_level.is_some() && x.water_drawn {
        flags |= FLAG_WATER;
    }
    if g.shadows && on(f, debug::SHADOWS) {
        flags |= FLAG_SHADOWS;
    }
    flags |= c.edges << EDGE_SHIFT;
    let sky = crate::lighting::sky_radiance(c.working, c.sky_lux);
    let fog = on(f, debug::FOG);
    FrameUbo {
        view_proj: f.view_proj,
        cam_pos: [f.eye[0], f.eye[1], f.eye[2], 1.0],
        lod_cam_pos: [f.lod_eye[0], f.lod_eye[1], f.lod_eye[2], 1.0],
        lod_frustum: frustum_planes(lod_view_proj),
        draw_frustum: frustum_planes(view_proj),
        lod: [f.lod[0], f.lod_eye[3], 4.0, 0.7],
        map: [g.cells.0 as f32, g.cells.1 as f32, g.root_cells as f32, g.cell_size],
        height: [
            g.height_scale,
            g.height_offset,
            1.0 / (g.cells.0 + 1) as f32,
            1.0 / (g.cells.1 + 1) as f32,
        ],
        sun: sun_direction().extend(0.0).to_array(),
        cfg: [
            x.max_depth,
            x.max_depth - 5,
            flags,
            MAX_DRAW_LEAVES.min(1 << x.max_depth),
        ],
        fog: [
            sky[0],
            sky[1],
            sky[2],
            if fog { crate::lighting::FOG_DENSITY } else { 0.0 },
        ],
        water: match g.water_level {
            Some(level) => [level, 1.0, 0.08, f.time],
            None => [0.0, 0.0, 0.0, f.time],
        },
        vision: x.vision.unwrap_or([0.0; 4]),
        unit_shadow: x.unit_shadow,
        effects: {
            let [strength, lo, hi] = x.relief.effects();
            [f.lod[1], strength, lo, hi]
        },
        photometry: c.photometry(),
        decal_relief: x.relief.words(),
        clouds: x.clouds,
        sky: x.sky,
        fog_look: x.fog_look,
    }
}
