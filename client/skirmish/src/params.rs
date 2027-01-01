//! The water's look (master's `water::WaterParams`), from the settings
//! (`water.*`), and the underwater block the refraction's passes read
//! after the mirror in the terrain's frame block (`water/underwater.rs`).

use crate::options;
use ae_render_sdk::scene::Env;
use core::sync::atomic::{AtomicI32, Ordering::Relaxed};
use glam::Mat4;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaterParams {
    pub absorption: [f32; 3],
    pub shallow: [f32; 3],
    pub deep: [f32; 3],
    pub wind: [f32; 2],
    pub wind_speed: f32,
    pub swell_amplitude: f32,
    pub swell_length: f32,
    pub foam: f32,
    pub caustics: f32,
    pub sub_tint: f32,
    pub sub_keep: f32,
    pub sub_tint_max: f32,
    /// How much of the surface's own sheen and glints lies over a unit under
    /// the water (`water.sub.surface`), 0 to 1.
    pub sub_surface: f32,
    pub outline: bool,
}

impl Default for WaterParams {
    fn default() -> Self {
        Self {
            absorption: [0.08; 3],
            shallow: [3146.0, 7471.0, 8258.0],
            deep: [786.0, 3146.0, 4719.0],
            wind: [0.55f32.cos(), 0.55f32.sin()],
            wind_speed: (9.81 * core::f32::consts::TAU / 48.0).sqrt(),
            swell_amplitude: 0.05 * 48.0 / core::f32::consts::TAU,
            swell_length: 48.0,
            foam: 0.9,
            caustics: 0.12,
            sub_tint: 1.0,
            sub_keep: 0.4,
            sub_tint_max: 24.0,
            sub_surface: 1.0,
            outline: false,
        }
    }
}

fn floats<const N: usize>(env: &Env, key: &str) -> Option<[f32; N]> {
    let v: Vec<f32> = env
        .setting(key)?
        .split(',')
        .filter_map(|x| x.trim().parse().ok())
        .collect();
    v.try_into().ok()
}

impl WaterParams {
    pub fn new(env: &Env) -> Self {
        let d = Self::default();
        let [swell_amplitude, swell_length] = floats(env, "water.swell").unwrap_or([d.swell_amplitude, d.swell_length]);
        let [sub_tint, sub_keep, sub_tint_max] =
            floats(env, "water.sub").unwrap_or([d.sub_tint, d.sub_keep, d.sub_tint_max]);
        Self {
            absorption: floats(env, "water.absorption").unwrap_or(d.absorption),
            shallow: floats(env, "water.shallow").unwrap_or(d.shallow),
            deep: floats(env, "water.deep").unwrap_or(d.deep),
            wind: floats(env, "water.wind").unwrap_or(d.wind),
            wind_speed: env.setting_or("water.wind_speed", d.wind_speed),
            swell_amplitude,
            swell_length,
            foam: env.setting_or("water.foam", d.foam),
            caustics: env.setting_or("water.caustics", d.caustics),
            sub_tint,
            // The player's, where they gave one, before the map's.
            sub_keep: match env.setting(options::WATER_UNITS.key) {
                Some(_) => env.get(&options::WATER_UNITS) as f32 / 100.0,
                None => sub_keep,
            },
            sub_tint_max,
            sub_surface: env.setting_or("water.sub.surface", d.sub_surface),
            outline: env.setting_or("water.outline", 0u8) != 0,
        }
    }
}

/// What the player chose in this match of `options::WATER_UNITS`, percent
/// (below 0: nothing).
static CHOSEN_KEEP: AtomicI32 = AtomicI32::new(-1);

/// The menu's word of the setting that takes effect at once.
pub fn hear(events: &[ae_ui_sdk::Event]) {
    for event in events {
        if let ae_ui_sdk::Event::Configured { setting, value } = event
            && setting == options::WATER_UNITS.key
            && let Ok(percent) = value.parse::<i32>()
        {
            CHOSEN_KEEP.store(percent.clamp(0, 100), Relaxed);
        }
    }
}

const METRES: usize = 128;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct UnderwaterFrame {
    inverse_view_proj: [f32; 16],
    shallow: [f32; 4],
    deep: [f32; 4],
    submerged: [f32; 4],
    transmission: [[f32; 4]; METRES + 1],
    shots: [u32; 4],
}

impl UnderwaterFrame {
    /// `shots`: the units' rows that are shots in flight, from and to.
    pub fn new(view_proj: Mat4, p: &WaterParams, shots: [u32; 2]) -> Self {
        let keep = match CHOSEN_KEEP.load(Relaxed) {
            percent @ 0.. => percent as f32 / 100.0,
            _ => p.sub_keep,
        };
        Self {
            inverse_view_proj: view_proj.inverse().to_cols_array(),
            shallow: [p.shallow[0], p.shallow[1], p.shallow[2], p.caustics],
            deep: [p.deep[0], p.deep[1], p.deep[2], p.sub_surface],
            submerged: [p.sub_tint, keep, p.sub_tint_max, f32::from(p.outline)],
            transmission: core::array::from_fn(|metres| {
                let depth = metres as f32;
                let [r, g, b] = p.absorption.map(|k| (-depth * k).exp());
                let mean = p.absorption.iter().sum::<f32>() / 3.0;
                [r, g, b, 1.0 - (-depth * mean * 0.3).exp()]
            }),
            shots: [shots[0], shots[1], 0, 0],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_chosen_strength_shows_at_once_and_goes_before_the_maps() {
        let keep = || UnderwaterFrame::new(Mat4::IDENTITY, &WaterParams::default(), [0; 2]).submerged[1];
        assert_eq!(keep(), 0.4, "the map's");
        let say = |setting: &str, value: &str| {
            let (setting, value) = (setting.to_string(), value.to_string());
            hear(&[ae_ui_sdk::Event::Configured { setting, value }]);
        };
        say("ui.scale", "1");
        assert_eq!(keep(), 0.4, "another setting");
        say("water.units", "25");
        assert_eq!(keep(), 0.25);
    }
}
