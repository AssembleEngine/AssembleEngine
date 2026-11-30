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
mod params;
mod post;
mod program;
mod reflect;
mod settings;
mod shadows;
mod terrain;
mod units;
mod water;
mod waves;

use ae_render_abi_flags::*;
use ae_render_sdk::scene::*;
use ae_render_sdk::vk;
use settings::Config;
use terrain::{DEPTH_FORMAT, GLOW_FORMAT, SCENE_FORMAT, Targets};

mod ae_render_abi_flags {
    pub use ae_render_sdk::abi::module::debug;
}

struct Scene {
    config: Config,
    units: Option<units::Units>,
    shadows: Option<shadows::Shadows>,
    lights: lights::Lights,
    terrain: terrain::Terrain,
    waves: Option<waves::Waves>,
    water: Option<water::Water>,
    reflection: Option<reflect::Reflection>,
    post: post::Post,
}

/// The water and the terrain it draws over (its callbacks' view).
fn water_of(s: &mut Scene) -> (&water::Water, &terrain::Terrain) {
    (s.water.as_ref().expect("water"), &s.terrain)
}

fn units_of(s: &mut Scene) -> &mut units::Units {
    s.units.as_mut().expect("units")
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
        let targets = Targets { scene, glow, depth };
        let ground = terrain::GroundInputs::declare(g);
        let maps = c.shadows.then(|| shadows::Maps::declare(g, c.particles));
        let received = terrain::Received::stand_ins(g, c.vision.is_some(), maps);
        let samplers = terrain::Samplers::declare(g);
        let lights = lights::Lights::declare(g, Vec::new());
        let refract = c.water && (c.tiers.refract || c.tiers.volume);
        let reflect_tier = c.water && c.tiers.reflect;
        let refraction = refract.then(|| water::Refraction::declare(g, w, h));
        // The sky behind the terrain: its radiance, stored exposed like the
        // scene.
        let sky = lighting::sky_radiance(c.working);
        let e = lighting::exposure(c.ev100);
        let clear = [sky[0] * e, sky[1] * e, sky[2] * e, 1.0];
        // The terrain's LOD first; on a wet map its frame block carries the
        // mirror, then (with refraction) the underwater constants.
        let frame_tail = if c.water {
            size_of::<reflect::MirrorFrame>()
                + if refract {
                    size_of::<params::UnderwaterFrame>()
                } else {
                    0
                }
        } else {
            0
        };
        let terrain = terrain::Terrain::declare(
            g,
            &c,
            targets,
            ground,
            received,
            lights.buffers,
            samplers,
            clear,
            frame_tail,
            refraction.map(|r| r.seabed),
            |s: &mut Scene| &mut s.terrain,
        );
        // The waves, the mesh and the shore field.
        let waves = (c.water && c.tiers.waves).then(|| {
            waves::Waves::declare(g, &c, &terrain, ground, samplers, |s: &mut Scene| {
                (s.waves.as_ref().expect("waves"), &s.terrain)
            })
        });
        let wave_images = waves.as_ref().map(|w| w.images);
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
                reflect_tier,
                refract,
                wave_images.map(|w| w.waves),
                units_of,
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
        terrain.declare_draw(g, targets, lights.buffers, clear, |s: &mut Scene| &mut s.terrain);
        // The water's reflection: the terrain and the units mirrored in its
        // plane, before the water samples it.
        let reflection = reflect_tier.then(|| {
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
            u.declare_draw(g, targets, units_of);
        }
        if let Some(rf) = refraction {
            water::Water::declare_underwater(g, &terrain, targets, rf, received, clear, wave_images, water_of);
        }
        let mut water = c.water.then(|| {
            water::Water::declare(
                g,
                &terrain,
                targets,
                received,
                lights.buffers,
                reflection.as_ref().map(|r| r.color),
                refraction,
                c.tiers.volume,
                wave_images,
                water_of,
            )
        });
        if let (Some(u), true) = (&units, refract) {
            u.declare_overlay(g, targets, units_of);
        }
        let post_scene = match (water.as_mut(), c.tiers.volume) {
            (Some(wt), true) => wt.declare_volume(g, &terrain, w, h, water_of).unwrap_or(scene),
            _ => scene,
        };
        let post_inputs = post::Inputs {
            scene: post_scene,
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
            waves,
            water,
            reflection,
            post,
        })
    }

    fn update(&mut self, f: &FrameData, ix: &Indices<'_>, up: &mut Uploads) {
        let c = &self.config;
        let casting = self.shadows.is_some() && f.flags & debug::SHADOWS != 0;
        let unit_shadow = if casting {
            shadows::frame_cascades(f, false).uniforms()
        } else {
            frame::CascadeUniforms::default()
        };
        if let Some(s) = self.shadows.as_mut() {
            s.update(casting);
        }
        let water_drawn = self.water.is_some() && f.flags & debug::WATER != 0;
        let ubo = frame::build(
            c,
            f,
            &frame::Extras {
                max_depth: self.terrain.max_depth,
                vision: c.vision,
                water_drawn,
                unit_shadow,
            },
        );
        let mut tail = Vec::new();
        if let (true, Some(level)) = (c.water, c.ground.water_level) {
            tail.extend_from_slice(program::bytes_of(&reflect::MirrorFrame::of(f, level)));
            if c.tiers.refract || c.tiers.volume {
                let u = params::UnderwaterFrame::new(frame::mat(&f.view_proj), &c.water_params);
                tail.extend_from_slice(program::bytes_of(&u));
            }
        }
        self.terrain.update(f, ix, &ubo, &tail, up);
        // The waves' patch, which the hulls, the casters, the mirror and the
        // water read this frame.
        let ride = match self.waves.as_mut() {
            Some(wv) => {
                wv.update(c, f, ix, &self.terrain, up);
                Some((wv.patch, ix.sampled(wv.images.waves)))
            }
            None => None,
        };
        if let Some(u) = self.units.as_mut() {
            u.ride = ride;
            u.update(c, f, ix, unit_shadow, up);
            (self.lights.unit_rows, self.lights.unit_lights) = u.light_rows();
        }
        if let Some(wt) = self.water.as_mut() {
            wt.ride = ride;
            wt.surface_push = self
                .waves
                .as_ref()
                .map(|wv| wv.surface_push(self.terrain.push_block(), ix));
        }
        self.lights.update(c, f, ix, up);
        let vision = c.vision.filter(|_| f.flags & debug::VISION != 0);
        self.post.update(c, f, ix, vision, up);
    }
}

ae_render_sdk::scene_module!(Scene);
