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
mod settings;
mod terrain;

use ae_render_sdk::scene::*;
use ae_render_sdk::vk;
use settings::Config;
use terrain::{DEPTH_FORMAT, GLOW_FORMAT, SCENE_FORMAT};

struct Scene {
    config: Config,
    lights: lights::Lights,
    terrain: terrain::Terrain,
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
        let received = terrain::Received::stand_ins(g);
        let samplers = terrain::Samplers::declare(g);
        let lights = lights::Lights::declare(g, Vec::new(), |s: &mut Scene| &mut s.lights);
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
            |s: &mut Scene| &mut s.terrain,
        );
        let post = post::Post::declare(g, &c, post::Inputs { scene, depth, glow }, display, |s: &mut Scene| {
            &mut s.post
        });
        Some(Scene {
            config: c,
            lights,
            terrain,
            post,
        })
    }

    fn update(&mut self, f: &FrameData, ix: &Indices<'_>, up: &mut Uploads) {
        let c = &self.config;
        let ubo = frame::build(
            c,
            f,
            &frame::Extras {
                max_depth: self.terrain.max_depth,
                vision: None,
                water_drawn: false,
                unit_shadow: frame::CascadeUniforms::default(),
            },
        );
        self.lights.update(c, f, ix, up);
        self.terrain.update(f, ix, &ubo, up);
        self.post.update(c, f, ix, None, up);
    }
}

ae_render_sdk::scene_module!(Scene);
