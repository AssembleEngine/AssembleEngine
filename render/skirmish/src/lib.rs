//! Skirmish's scene renderer (render contract version 5): the whole scene,
//! declared as one frame graph that ends at `display`. The engine gives it
//! the ground, the units' instance stream, the camera and the content it
//! loads; everything drawn is declared and recorded here.
//!
//! One file per feature, each declaring its resources and passes over the
//! graph and recording them in its callbacks. The frame, in order: the
//! lights' clusters, the terrain's LOD, the terrain, then exposure, bloom
//! and the tonemap into the display.

#![allow(dead_code)] // the port is in progress: removed when every feature is wired

mod colorspace;
mod frame;
mod leb;
mod lighting;
mod lights;
mod post;
mod program;
mod reflect;
mod settings;
mod shadows;
mod terrain;
mod units;
mod water;

use ae_render_sdk::scene::*;
use ae_render_sdk::vk;
use settings::Config;
use terrain::{DEPTH_FORMAT, GLOW_FORMAT, SCENE_FORMAT};

struct Scene {
    config: Config,
    units: Option<units::Units>,
    shadows: Option<shadows::Shadows>,
    lights: lights::Lights,
    terrain: terrain::Terrain,
    water: Option<water::Water>,
    reflection: Option<reflect::Reflection>,
    post: post::Post,
}

impl SceneModule for Scene {
    fn declare(env: &Env, g: &mut Graph<Self>, _previous: Option<Self>) -> Option<Self> {
        let c = Config::new(env);
        let (w, h) = (env.width, env.height);
        let depth = g.image(
            "depth",
            ImageSpec::depth_2d(
                DEPTH_FORMAT,
                w,
                h,
                vk::USAGE_DEPTH_STENCIL_ATTACHMENT | vk::USAGE_SAMPLED,
            ),
            Class::Transient,
        );
        let color = vk::USAGE_COLOR_ATTACHMENT | vk::USAGE_SAMPLED;
        let scene = g.image(
            "scene",
            ImageSpec::color_2d(SCENE_FORMAT, w, h, color),
            Class::Transient,
        );
        let glow = g.image("glow", ImageSpec::color_2d(GLOW_FORMAT, w, h, color), Class::Transient);
        let display = g.image(DISPLAY_NAME, display_spec(w, h), Class::Transient);
        let ground = terrain::GroundInputs::declare(g);
        let maps = c.shadows.then(|| shadows::Maps::declare(g, c.particles));
        let received = terrain::Received::stand_ins(g, c.vision.is_some(), maps);
        let samplers = terrain::Samplers::declare(g);
        let lights = lights::Lights::declare(g, Vec::new());
        // The units' poses and cull, before anything draws them; the
        // lights' pass appends their model lights.
        let units = c.units.then(|| {
            units::Units::declare(
                g,
                env,
                ground,
                received,
                samplers,
                lights.buffers,
                c.water && c.tiers.reflect,
                |s: &mut Scene| s.units.as_mut().expect("units"),
            )
        });
        let mut pass = lights.pass();
        if let Some(u) = &units {
            pass = u.light_reads(pass);
        }
        g.add_pass(pass.executes(|s: &mut Scene, r| {
            let units = s.units.as_ref();
            s.lights.record(r, |r| units.is_some_and(|u| u.record_lights(r)));
        }));
        // The units' shadows, before anything samples the pool.
        let shadows = match (&units, maps) {
            (Some(u), Some(maps)) => Some(shadows::Shadows::declare(g, u, maps, |s: &mut Scene| {
                (s.shadows.as_mut().expect("shadows"), s.units.as_ref().expect("units"))
            })),
            _ => None,
        };
        // The sky behind the terrain: its radiance, stored exposed like the
        // scene.
        let sky = lighting::sky_radiance(c.working);
        let e = lighting::exposure(c.ev100);
        let clear = [sky[0] * e, sky[1] * e, sky[2] * e, 1.0];
        let terrain = terrain::Terrain::declare(
            g,
            &c,
            terrain::Targets { scene, glow, depth },
            ground,
            received,
            lights.buffers,
            samplers,
            clear,
            if c.water && c.tiers.reflect {
                size_of::<reflect::MirrorFrame>()
            } else {
                0
            },
            |s: &mut Scene| &mut s.terrain,
        );
        // The water's reflection: the terrain and the units mirrored in its
        // plane, before the water samples it.
        let reflection = (c.water && c.tiers.reflect).then(|| {
            reflect::Reflection::declare(
                g,
                w,
                h,
                c.reflection_scale,
                &terrain,
                c.shadows,
                received,
                lights.buffers,
                units.as_ref(),
                |s: &mut Scene| (s.reflection.as_ref().expect("reflection"), &s.terrain, s.units.as_ref()),
            )
        });
        if let Some(u) = &units {
            u.declare_draw(g, terrain::Targets { scene, glow, depth }, |s: &mut Scene| {
                s.units.as_mut().expect("units")
            });
        }
        let water = c.water.then(|| {
            water::Water::declare(
                g,
                &terrain,
                terrain::Targets { scene, glow, depth },
                received,
                lights.buffers,
                reflection.as_ref().map(|r| (r.color, r.surface)),
                |s: &mut Scene| (s.water.as_ref().expect("water"), &s.terrain),
            )
        });
        let post_inputs = post::Inputs {
            scene,
            depth,
            glow,
            vision: c.vision.map(|_| received.vision),
        };
        let post = post::Post::declare(g, &c, post_inputs, display, |s: &mut Scene| &mut s.post);
        Some(Scene {
            config: c,
            units,
            shadows,
            lights,
            terrain,
            water,
            reflection,
            post,
        })
    }

    fn update(&mut self, f: &FrameData, ix: &Indices<'_>, up: &mut Uploads) {
        let c = &self.config;
        let casting = self.shadows.is_some() && f.flags & ae_render_sdk::abi::module::debug::SHADOWS != 0;
        let unit_shadow = if casting {
            shadows::frame_cascades(f, false).uniforms()
        } else {
            frame::CascadeUniforms::default()
        };
        if let Some(s) = self.shadows.as_mut() {
            s.update(casting);
        }
        let ubo = frame::build(
            c,
            f,
            &frame::Extras {
                max_depth: self.terrain.max_depth,
                vision: c.vision,
                water_drawn: self.water.is_some() && f.flags & ae_render_sdk::abi::module::debug::WATER != 0,
                unit_shadow,
            },
        );
        if let Some(u) = self.units.as_mut() {
            u.update(c, f, ix, unit_shadow, up);
            (self.lights.unit_rows, self.lights.unit_lights) = u.light_rows();
        }
        self.lights.update(c, f, ix, up);
        let tail = match (&self.reflection, c.ground.water_level) {
            (Some(_), Some(level)) => program::bytes_of(&reflect::MirrorFrame::of(f, level)).to_vec(),
            _ => Vec::new(),
        };
        self.terrain.update(f, ix, &ubo, &tail, up);
        let vision = c
            .vision
            .filter(|_| f.flags & ae_render_sdk::abi::module::debug::VISION != 0);
        self.post.update(c, f, ix, vision, up);
    }
}

ae_render_sdk::scene_module!(Scene);
