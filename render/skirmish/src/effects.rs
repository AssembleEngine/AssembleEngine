//! The particles' effect catalogue (the engine's former
//! `assets/effects.json`, version 1, now the module's own data): what each effect's particles look like and do, and the
//! light a burst of it gives. [`EFFECTS`] is indexed by the [`effect`] ids.
//! Colours are in their `gamut`; the frame converts them to the working
//! space.

use crate::colorspace::Gamut;

/// One effect (master's `EffectDef`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EffectDef {
    pub gamut: Gamut,
    pub color_start: [f32; 4],
    pub color_end: [f32; 4],
    pub size: [f32; 2],
    pub life: [f32; 2],
    pub speed: [f32; 2],
    pub up: f32,
    pub spread: f32,
    pub gravity: f32,
    pub drag: f32,
    pub emissive: bool,
    pub emission: [f32; 2],
    pub cover: f32,
    pub fade_in: f32,
    pub light: Option<EffectLight>,
}

/// The light a burst gives while it lasts (master's `EffectLight`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EffectLight {
    pub color: [f32; 3],
    pub intensity: f32,
    pub range: f32,
    pub size: f32,
    pub height: f32,
    pub life: f32,
    pub flicker: f32,
}

impl EffectDef {
    /// The six vec4s `particles_common.glsl` reads per effect.
    pub fn words(&self) -> [[f32; 4]; 6] {
        [
            self.color_start,
            self.color_end,
            [self.size[0], self.size[1], self.life[0], self.life[1].max(self.life[0])],
            [self.speed[0], self.speed[1], self.up, self.spread],
            [self.gravity, self.drag, self.emissive as u32 as f32, self.fade_in],
            [self.emission[0], self.emission[1], self.cover, 0.0],
        ]
    }

    pub fn max_life(&self) -> f32 {
        self.life[0].max(self.life[1])
    }
}

pub mod effect {
    pub const FLASH: u32 = 0;
    pub const FIRE: u32 = 1;
    pub const SPARKS: u32 = 2;
    pub const SMOKE: u32 = 3;
    pub const DUST: u32 = 4;
    pub const BUBBLE: u32 = 5;
    pub const SPLASH: u32 = 6;
    pub const BOW_SPRAY: u32 = 7;
    pub const WATER_COLUMN: u32 = 8;
}

pub const EFFECTS: [EffectDef; 9] = [
    // flash
    EffectDef {
        gamut: Gamut::Bt709,
        color_start: [1.352, 0.946, 0.496, 1.0],
        color_end: [1.881, 0.784, 0.235, 0.0],
        size: [14.0, 26.0],
        life: [0.12, 0.2],
        speed: [0.0, 1.0],
        up: 0.0,
        spread: 1.0,
        gravity: 0.0,
        drag: 0.0,
        emissive: true,
        emission: [87268.0, 12543.0],
        cover: 0.3,
        fade_in: 0.0,
        light: Some(EffectLight {
            color: [1.402, 0.935, 0.467],
            intensity: 32500000.0,
            range: 70.0,
            size: 16.0,
            height: 6.0,
            life: 0.3,
            flicker: 0.0,
        }),
    },
    // fire
    EffectDef {
        gamut: Gamut::P3,
        color_start: [2.125, 0.726, 0.145, 0.9],
        color_end: [3.784, 0.189, 0.032, 0.0],
        size: [5.0, 11.0],
        life: [0.35, 0.9],
        speed: [3.0, 14.0],
        up: 0.55,
        spread: 3.0,
        gravity: -9.0,
        drag: 2.0,
        emissive: true,
        emission: [20205.0, 3244.0],
        cover: 0.5,
        fade_in: 0.08,
        light: Some(EffectLight {
            color: [1.95, 0.72, 0.2],
            intensity: 3170000.0,
            range: 40.0,
            size: 10.0,
            height: 4.0,
            life: 1.2,
            flicker: 0.35,
        }),
    },
    // sparks
    EffectDef {
        gamut: Gamut::Bt709,
        color_start: [1.332, 0.959, 0.426, 1.0],
        color_end: [2.54, 0.635, 0.079, 0.0],
        size: [0.9, 0.5],
        life: [0.5, 1.3],
        speed: [25.0, 60.0],
        up: 0.35,
        spread: 0.5,
        gravity: 22.0,
        drag: 0.6,
        emissive: true,
        emission: [73800.0, 12386.0],
        cover: 0.0,
        fade_in: 0.0,
        light: None,
    },
    // smoke
    EffectDef {
        gamut: Gamut::Bt709,
        color_start: [0.09, 0.085, 0.08, 0.8],
        color_end: [0.36, 0.36, 0.36, 0.0],
        size: [7.0, 30.0],
        life: [2.5, 5.5],
        speed: [3.0, 10.0],
        up: 0.45,
        spread: 6.0,
        gravity: -2.5,
        drag: 0.7,
        emissive: false,
        emission: [0.0, 0.0],
        cover: 0.0,
        fade_in: 0.1,
        light: None,
    },
    // dust
    EffectDef {
        gamut: Gamut::Bt709,
        color_start: [0.42, 0.36, 0.27, 0.45],
        color_end: [0.55, 0.5, 0.42, 0.0],
        size: [4.0, 15.0],
        life: [1.2, 2.8],
        speed: [2.0, 7.0],
        up: 0.25,
        spread: 2.0,
        gravity: -0.4,
        drag: 1.2,
        emissive: false,
        emission: [0.0, 0.0],
        cover: 0.0,
        fade_in: 0.05,
        light: None,
    },
    // bubble
    EffectDef {
        gamut: Gamut::Bt709,
        color_start: [0.64, 0.84, 0.93, 0.55],
        color_end: [0.56, 0.72, 0.82, 0.0],
        size: [0.7, 1.4],
        life: [0.55, 1.35],
        speed: [0.2, 1.0],
        up: 0.66,
        spread: 0.7,
        gravity: -1.7,
        drag: 0.5,
        emissive: false,
        emission: [0.0, 0.0],
        cover: 0.0,
        fade_in: 0.04,
        light: None,
    },
    // splash
    EffectDef {
        gamut: Gamut::Bt709,
        color_start: [0.92, 0.96, 1.0, 0.62],
        color_end: [0.7, 0.83, 0.9, 0.0],
        size: [2.4, 4.1],
        life: [0.36, 0.9],
        speed: [3.0, 12.0],
        up: 0.83,
        spread: 1.2,
        gravity: 13.0,
        drag: 2.1,
        emissive: false,
        emission: [0.0, 0.0],
        cover: 0.0,
        fade_in: 0.04,
        light: None,
    },
    // bow_spray
    EffectDef {
        gamut: Gamut::Bt709,
        color_start: [0.92, 0.96, 1.0, 0.47],
        color_end: [0.65, 0.79, 0.88, 0.0],
        size: [0.9, 1.5],
        life: [0.25, 0.55],
        speed: [2.0, 6.0],
        up: 0.74,
        spread: 0.4,
        gravity: 11.0,
        drag: 2.8,
        emissive: false,
        emission: [0.0, 0.0],
        cover: 0.0,
        fade_in: 0.04,
        light: None,
    },
    // water_column
    EffectDef {
        gamut: Gamut::Bt709,
        color_start: [0.93, 0.97, 1.0, 0.7],
        color_end: [0.75, 0.86, 0.92, 0.0],
        size: [1.6, 4.5],
        life: [1.4, 3.4],
        speed: [4.0, 16.0],
        up: 0.97,
        spread: 0.5,
        gravity: 9.81,
        drag: 0.35,
        emissive: false,
        emission: [0.0, 0.0],
        cover: 0.0,
        fade_in: 0.03,
        light: None,
    },
];
