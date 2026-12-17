//! The sun: one fixed direction for every pass, and a disc
//! [`TerrainInfo::sun_angle`](super::info::TerrainInfo) across.
//!
//! The scene module shades by it: the hills' shadows are its compute
//! bake over the ground's heights (`client/skirmish/src/hills.rs`), the
//! units' its shadow map. Its `sun_direction` must match [`direction`].

use glam::Vec3;

/// Direction to the sun (unit length).
pub fn direction() -> Vec3 {
    Vec3::new(-0.5, 0.55, 0.35).normalize()
}

/// The sun's angular diameter by default, in radians: 2 degrees,
/// keeping short contact shadows distinct at play distance (`ae-client --sun-angle`).
pub const ANGLE: f32 = 2.0 * core::f32::consts::PI / 180.0;

/// The largest angular diameter, in radians: the disc's lower edge keeps
/// at least a degree above the horizon.
pub const MAX_ANGLE: f32 = 30.0 * core::f32::consts::PI / 180.0;
