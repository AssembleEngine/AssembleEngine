//! The sky as a light: `sky bake` draws the visible sky (the analytic
//! daylight and the clouds, `atmosphere.glsl`, `clouds_sky.glsl`) into a
//! small map that smooth surfaces reflect, blurs its mips for rougher ones,
//! and sums it into nine spherical harmonics, the sky's diffuse light.
//! `lights.glsl`'s `brdfSky` reads both (`sky_map.glsl`).
//!
//! | Resource | Format | Holds |
//! |---|---|---|
//! | `sky map` | RGBA16F, 128 a side, 6 mips | the hemisphere over the horizon, hemi-octahedral |
//! | `sky light` | 9 vec4 | the harmonics, convolved with the cosine |
//!
//! Without clouds the sky does not change: it is drawn once, and again
//! after every redeclare (its brightness and working space are settings). With clouds (they drift, and the map is
//! seen from under the camera) it is drawn whole every frame. With
//! `sky.reflection=0` nothing reflects the map: only its sharp mip is
//! drawn, for the diffuse light.

use crate::clouds::CloudUniforms;
use crate::frame::sun_direction;
use crate::settings::Config;
use crate::terrain::Samplers;
use ae_render_sdk::abi::commands::Barrier;
use ae_render_sdk::abi::module::{FRAME_STATE_FRESH, FrameData};
use ae_render_sdk::scene::*;
use ae_render_sdk::{spirv, vk};

/// `sky_map.glsl`'s `SKY_SIDE`, and the mips down to 4x4.
const SIDE: u32 = 128;
const MIPS: u32 = 6;
const GROUP: u32 = 8;
const LIGHT_BYTES: u64 = 9 * 16;
const MODE_DRAW: u32 = 0;
const MODE_SUM: u32 = 1;
const MODE_BLUR: u32 = 2;

/// `sky_bake.comp`'s frame block.
#[repr(C)]
#[derive(Clone, Copy)]
struct SkyFrame {
    sun: [f32; 4],
    horizon: [f32; 4],
    photometry: [f32; 4],
    clouds: CloudUniforms,
    eye: [f32; 4],
}

/// What a shading pass reads.
#[derive(Clone, Copy)]
pub struct SkyInputs {
    map: ImageId,
    light: BufferId,
}

impl SkyInputs {
    pub fn reads<M>(&self, pass: Pass<M>, stage: ShaderStage) -> Pass<M> {
        pass.sampled(self.map, stage).uniform(self.light, stage)
    }
}

pub struct Sky {
    pub inputs: SkyInputs,
    frame: BufferId,
    pipeline: PipelineId,
    samplers: Samplers,
    /// The map holds the sky.
    pub baked: bool,
    bake: bool,
    /// Surfaces reflect the map: its blurred mips are made.
    reflect: bool,
}

impl Sky {
    /// The map, the harmonics and the `sky bake` pass: after the clouds'
    /// noise (`clouds`), before anything is shaded.
    pub fn declare<M: 'static>(
        g: &mut Graph<M>,
        c: &Config,
        samplers: Samplers,
        clouds: Option<ImageId>,
        get: fn(&mut M) -> &mut Sky,
    ) -> Self {
        let map = g.image(
            "sky map",
            ImageSpec {
                mip_levels: MIPS,
                ..ImageSpec::color_2d(
                    vk::FORMAT_R16G16B16A16_SFLOAT,
                    SIDE,
                    SIDE,
                    vk::USAGE_STORAGE | vk::USAGE_SAMPLED,
                )
            },
            Class::State,
        );
        let light = g.buffer(
            "sky light",
            LIGHT_BYTES,
            vk::BUFFER_STORAGE | vk::BUFFER_UNIFORM,
            Class::State,
        );
        let frame = g.buffer(
            "sky.frame",
            size_of::<SkyFrame>() as u64,
            vk::BUFFER_UNIFORM,
            Class::Upload,
        );
        let pipeline = g.pipeline(&Pipeline::Compute {
            name: "sky bake",
            code: spirv!("sky_bake.comp"),
            flags: 0,
            spec: Vec::new(),
        });
        let cs = ShaderStage::Compute;
        let mut pass = Pass::compute("sky bake")
            .uniform(frame, cs)
            .image_read_write(map, cs)
            .read_write(light, cs);
        if let Some(clouds) = clouds {
            pass = pass.sampled(clouds, cs);
        }
        g.add_pass(pass.executes(move |m: &mut M, r| get(m).record(r)));
        Self {
            inputs: SkyInputs { map, light },
            frame,
            pipeline,
            samplers,
            baked: false,
            bake: false,
            reflect: c.sky_reflection,
        }
    }

    /// The player chose other settings.
    pub fn configure(&mut self, c: &Config) {
        // Without clouds the map is baked once, its mips only when reflected.
        self.baked &= self.reflect == c.sky_reflection;
        self.reflect = c.sky_reflection;
    }

    /// This frame's sky, and the frame blocks' `sky` (`sky_map.glsl`).
    pub fn update(
        &mut self,
        c: &Config,
        f: &FrameData,
        ix: &Indices<'_>,
        clouds: CloudUniforms,
        up: &mut Uploads,
    ) -> [u32; 4] {
        let cloudy = clouds.clouds[0] > 0.0;
        self.bake = cloudy || !self.baked || f.flags & FRAME_STATE_FRESH != 0;
        self.baked = true;
        if self.bake {
            let [r, g, b] = crate::lighting::sky_radiance(c.working, c.sky_lux);
            let frame = SkyFrame {
                sun: sun_direction().extend(0.0).to_array(),
                horizon: [r, g, b, 0.0],
                photometry: c.photometry(),
                clouds,
                eye: [f.eye[0], c.ground.height_offset, f.eye[2], 0.0],
            };
            up.write(self.frame, 0, crate::program::bytes_of(&frame));
        }
        [
            ix.sampled(self.inputs.map),
            self.samplers.index(ix, Samplers::SKY),
            ix.uniform(self.inputs.light),
            u32::from(self.reflect),
        ]
    }

    fn record(&self, r: &mut Recorder<'_>) {
        if !self.bake {
            return;
        }
        let map = self.inputs.map;
        let mut push = Push {
            words2: [r.storage_buffer(self.inputs.light), r.uniform(self.frame), 0, 0],
            ..Push::default()
        };
        r.bind(self.pipeline);
        push.words = [MODE_DRAW, SIDE, r.storage_image_mip(map, 0), 0];
        r.push(&push);
        r.dispatch(SIDE / GROUP, SIDE / GROUP, 1);
        r.barrier(Barrier::compute());
        push.words = [MODE_SUM, SIDE, 0, r.storage_image_mip(map, 0)];
        r.push(&push);
        r.dispatch(1, 1, 1);
        let mips = if self.reflect { MIPS } else { 1 };
        for mip in 1..mips {
            if mip > 1 {
                r.barrier(Barrier::compute());
            }
            let side = SIDE >> mip;
            push.words = [
                MODE_BLUR,
                side,
                r.storage_image_mip(map, mip),
                r.storage_image_mip(map, mip - 1),
            ];
            r.push(&push);
            r.dispatch(side.div_ceil(GROUP), side.div_ceil(GROUP), 1);
        }
    }
}
