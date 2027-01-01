//! The clouds: one drifting layer, drawn in the sky (`clouds_sky.glsl`)
//! and taking some of the sun from the ground, the water, the units and the
//! smoke under it (`clouds.glsl`'s `cloudSunAt`, in each `sunAt`).
//!
//! `clouds bake` makes the noise both read, a small repeating texture,
//! once, and again when the module's state is fresh. The settings are
//! `clouds.cover` (the share of the sky covered; 0, the default, declares
//! nothing), `clouds.shadow` (the share of the sun a thick cloud takes),
//! `clouds.height` (metres from the map's highest possible ground to the
//! base) and `clouds.wind` (metres a second).

use crate::options;
use crate::settings::Config;
use crate::terrain::Samplers;
use ae_render_sdk::abi::commands::Barrier;
use ae_render_sdk::abi::module::{FRAME_STATE_FRESH, FrameData, debug};
use ae_render_sdk::scene::*;
use ae_render_sdk::{spirv, vk};

/// Texels a side, and the mips down to 8×8.
const SIDE: u32 = 512;
const MIPS: u32 = 7;
const GROUP: u32 = 8;
/// `clouds.glsl`'s `CLOUD_TILE`: metres the noise repeats over.
const TILE: f32 = 9000.0;
/// Where the wind blows to, on the map (unit length).
const WIND: [f32; 2] = [0.8, 0.6];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub cover: f32,
    pub shadow: f32,
    pub height: f32,
    pub wind: f32,
}

impl Settings {
    pub fn new(env: &Env) -> Self {
        Self {
            cover: env.setting_or("clouds.cover", 0.0f32).clamp(0.0, 1.0),
            shadow: env.get(&options::CLOUD_SHADOW),
            height: env.get(&options::CLOUD_HEIGHT),
            wind: env.get(&options::CLOUD_WIND),
        }
    }
}

/// The clouds as the frame blocks carry them (`clouds.glsl`); all zero
/// without clouds.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CloudUniforms {
    pub clouds: [f32; 4],
    pub map: [u32; 4],
}

/// The wind's offset after `time` seconds, in tiles, within one tile.
fn drift(wind: f32, time: f32, blown: f32) -> [f32; 2] {
    WIND.map(|d| (-d * (wind * time + blown) / TILE).rem_euclid(1.0))
}

/// The clouds' base over the map's highest possible ground.
fn base(c: &Config) -> f32 {
    c.ground.height_offset + c.ground.height_scale + c.clouds.height
}

pub struct Clouds {
    /// The noise (none without clouds).
    pub image: Option<ImageId>,
    pipeline: Option<PipelineId>,
    samplers: Samplers,
    settings: Settings,
    /// The base's world height.
    base: f32,
    /// Metres the wind has blown besides its speed's by now: what keeps the
    /// clouds in their place when it changes.
    blown: f32,
    /// The image holds the noise.
    pub baked: bool,
    bake: bool,
}

impl Clouds {
    /// The image and the `clouds bake` pass (before anything samples it);
    /// neither with a cover of 0.
    pub fn declare<M: 'static>(
        g: &mut Graph<M>,
        c: &Config,
        samplers: Samplers,
        get: fn(&mut M) -> &mut Clouds,
    ) -> Self {
        let on = c.clouds.cover > 0.0;
        let image = on.then(|| {
            g.image(
                "clouds",
                ImageSpec {
                    mip_levels: MIPS,
                    ..ImageSpec::color_2d(
                        vk::FORMAT_R8G8B8A8_UNORM,
                        SIDE,
                        SIDE,
                        vk::USAGE_STORAGE | vk::USAGE_SAMPLED,
                    )
                },
                Class::State,
            )
        });
        let pipeline = on.then(|| {
            g.pipeline(&Pipeline::Compute {
                name: "clouds bake",
                code: spirv!("clouds_bake.comp"),
                flags: 0,
                spec: Vec::new(),
            })
        });
        if let Some(image) = image {
            g.add_pass(
                Pass::compute("clouds bake")
                    .image_read_write(image, ShaderStage::Compute)
                    .executes(move |m: &mut M, r| get(m).record(r)),
            );
        }
        Self {
            image,
            pipeline,
            samplers,
            settings: c.clouds,
            base: base(c),
            blown: 0.0,
            baked: false,
            bake: false,
        }
    }

    /// The player chose other settings, `time` seconds into the match.
    pub fn configure(&mut self, c: &Config, time: f32) {
        self.blown += (self.settings.wind - c.clouds.wind) * time;
        (self.settings, self.base) = (c.clouds, base(c));
    }

    /// What outlives a redeclaration.
    pub fn carry(&mut self, old: &Self) {
        self.baked = old.baked && old.image.is_some();
        self.blown = old.blown;
    }

    /// Whether to bake this frame, and the frame blocks' clouds. Their
    /// shadows go with the sun's others (`debug::SHADOWS`).
    pub fn update(&mut self, f: &FrameData, ix: &Indices<'_>) -> CloudUniforms {
        let Some(image) = self.image else {
            return CloudUniforms::default();
        };
        self.bake = !self.baked || f.flags & FRAME_STATE_FRESH != 0;
        self.baked = true;
        let s = self.settings;
        let shadow = if f.flags & debug::SHADOWS != 0 { s.shadow } else { 0.0 };
        let [x, y] = drift(s.wind, f.time, self.blown);
        CloudUniforms {
            clouds: [s.cover, shadow, self.base, 0.0],
            map: [ix.sampled(image), self.samplers.index(ix, 2), x.to_bits(), y.to_bits()],
        }
    }

    fn record(&self, r: &mut Recorder<'_>) {
        let (Some(image), Some(pipeline), true) = (self.image, self.pipeline, self.bake) else {
            return;
        };
        r.bind(pipeline);
        let mut push = Push::default();
        for mip in 0..MIPS {
            let side = SIDE >> mip;
            if mip > 0 {
                r.barrier(Barrier::compute());
            }
            push.words = [
                (mip > 0) as u32,
                side,
                r.storage_image_mip(image, mip),
                r.storage_image_mip(image, mip.saturating_sub(1)),
            ];
            r.push(&push);
            r.dispatch(side.div_ceil(GROUP), side.div_ceil(GROUP), 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The offset stays within a tile however long the game runs, and the
    /// field moves with the wind: the texture's coordinates run against it.
    #[test]
    fn the_wind_wraps() {
        for time in [0.0, 1.0, 5_000.0, 400_000.0] {
            let d = drift(14.0, time, 0.0);
            assert!(d.iter().all(|v| (0.0..=1.0).contains(v)), "{time} s: {d:?}");
        }
        let [x, y] = drift(9.0, 10.0, 0.0);
        assert!((x - (1.0 - 72.0 / TILE)).abs() < 1e-5 && (y - (1.0 - 54.0 / TILE)).abs() < 1e-5);
        // Another wind from 10 s on starts where the last one left them.
        assert_eq!(drift(20.0, 10.0, (9.0 - 20.0) * 10.0), [x, y]);
    }
}
