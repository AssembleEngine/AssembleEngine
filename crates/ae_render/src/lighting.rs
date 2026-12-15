//! The photometric defaults the client's tone options start from
//! ([`crate::scene::game::ToneParams`]): the sun's and the sky's
//! illuminances and the camera's exposure. The scene module lights the scene in these units
//! (`client/skirmish/src/lighting.rs`); one world unit is one metre.

/// Direct-normal solar illuminance (lux).
pub const SUN_ILLUMINANCE: f32 = 100_000.0;
/// Sky irradiance on an upward-facing surface (lux).
pub const SKY_ILLUMINANCE: f32 = 20_000.0;

/// The default camera exposure (EV100): calibrated so the sunlit terrain
/// keeps the brightness of the old `1.6` sun coefficient.
pub const DEFAULT_EV100: f32 = 14.0;

/// The exposure factor of an EV100 setting: `1 / (1.2 * 2^EV100)`.
pub fn exposure(ev100: f32) -> f32 {
    1.0 / (1.2 * 2f32.powf(ev100))
}
