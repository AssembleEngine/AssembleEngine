//! Skirmish's client module: its HUD (`ui.rs`, through `ae-ui-sdk`) and
//! its scene renderer (render contract version 5), one program whose
//! halves share their state. The scene is declared as one frame graph
//! that ends at `display`. The engine gives it
//! the ground, the units' instance stream, the camera and the content it
//! loads; everything drawn is declared and recorded here.
//!
//! One file per feature, each declaring its resources and passes over the
//! graph and recording them in its callbacks. The frame, in order: the
//! waves, the terrain's LOD, the units' poses, the lights' clusters, the
//! shadows, the terrain, the reflection, the units, the particles' sim,
//! the water's refraction and surface, the particles, the water's volume,
//! then exposure, bloom and the tonemap into the display.

#![allow(dead_code)] // the port is in progress: removed when every feature is wired

mod colorspace;
mod decals;
mod effects;
mod frame;
mod leb;
mod lighting;
mod lights;
mod params;
mod particles;
mod post;
mod program;
mod reflect;
mod settings;
mod shadows;
mod terrain;
mod ui;
mod units;
mod water;
mod waves;

use ae_render_abi_flags::*;
use ae_render_sdk::scene::*;
use ae_render_sdk::vk;
use settings::Config;
use terrain::{DEPTH_FORMAT, GLOW_FORMAT, SCENE_FORMAT, Targets};

/// The HUD's selection as one bit per instance row, for the stream of
/// `tick` (`None`: no view of that tick; none on the host).
fn selected_rows(tick: u64) -> Option<Vec<u32>> {
    #[cfg(target_arch = "wasm32")]
    return ui::selected_rows(tick);
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = tick;
        None
    }
}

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
    particles: Option<particles::Particles>,
    decals: Option<decals::Decals>,
    /// Explosions to set off on the first frame (`particles.explode=N`,
    /// over `particles.spread` metres), and every frame
    /// (`particles.per_frame=N` over `particles.per_frame_spread`; the
    /// GPU bench's), with the stream's count so far.
    explode: u32,
    spread: Option<f32>,
    per_frame: u32,
    per_frame_spread: f32,
    emitted: u32,
    post: post::Post,
}

/// The water and the terrain it draws over (its callbacks' view).
fn water_of(s: &mut Scene) -> (&water::Water, &terrain::Terrain) {
    (s.water.as_ref().expect("water"), &s.terrain)
}

fn units_of(s: &mut Scene) -> &mut units::Units {
    s.units.as_mut().expect("units")
}

fn particles_of(s: &mut Scene) -> &particles::Particles {
    s.particles.as_ref().expect("particles")
}

impl SceneModule for Scene {
    fn declare(env: &Env, g: &mut Graph<Self>, previous: Option<Self>) -> Option<Self> {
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
        let mut received = terrain::Received::stand_ins(g, c.vision.is_some(), maps);
        let decals = c.decals.then(|| decals::Decals::declare(g, env)).flatten();
        if let Some(d) = &decals {
            received = received.with_decals(g, d.list);
            g.add_pass(d.store_pass().executes(|s: &mut Scene, r| {
                if let Some(d) = &s.decals {
                    d.record_store(r);
                }
            }));
        }
        let samplers = terrain::Samplers::declare(g);
        let lights = lights::Lights::declare(g, env, ground.heights, samplers);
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
            ground,
            received,
            lights.buffers,
            samplers,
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
        g.add_pass(
            lights
                .store_pass()
                .executes(|s: &mut Scene, r| s.lights.record_store(r)),
        );
        g.add_pass(lights.list_pass().executes(|s: &mut Scene, r| s.lights.record_list(r)));
        let mut pass = lights.pass();
        if let Some(u) = &units {
            pass = u.light_reads(pass);
        }
        g.add_pass(pass.executes(|s: &mut Scene, r| {
            let units = s.units.as_ref();
            s.lights.record(r, |r| units.is_some_and(|u| u.record_lights(r)));
        }));
        let split = refract && wave_images.is_some();
        let particles = c
            .particles
            .then(|| particles::Particles::declare(g, &c, env, ground, samplers, lights.buffers, targets, split));
        // The units' shadows, before anything samples the pool.
        let shadows = match (&units, maps) {
            (Some(u), Some(maps)) => Some(shadows::Shadows::declare(g, u, maps, |s: &mut Scene| {
                (s.shadows.as_mut().expect("shadows"), s.units.as_ref().expect("units"))
            })),
            _ => None,
        };
        // The particles' coloured shadows, with the units'.
        if let (Some(p), Some(maps)) = (&particles, maps) {
            p.declare_shadows(g, maps.color, particles_of);
        }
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
        // With refraction the particles' sim runs before the view under the
        // water, which draws the split's particles below the surface.
        let split_waves = wave_images.map(|w| w.waves).filter(|_| split);
        if let (Some(p), Some(_)) = (&particles, refraction) {
            p.declare_sim(g, split_waves, particles_of);
        }
        if let Some(rf) = refraction {
            water::Water::declare_underwater(g, &terrain, targets, rf, received, clear, wave_images, water_of);
            if let (Some(p), Some(waves)) = (&particles, split_waves) {
                p.declare_underwater(g, rf.color, waves, particles_of);
            }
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
        // The particles over everything else, sampling the depth the scene
        // left.
        if let Some(p) = &particles {
            if refraction.is_none() {
                p.declare_sim(g, None, particles_of);
            }
            p.declare_draw(g, particles_of);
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
        let mut scene = Scene {
            config: c,
            units,
            shadows,
            lights,
            terrain,
            waves,
            water,
            reflection,
            particles,
            decals,
            explode: env.setting_or("particles.explode", 0),
            spread: env.setting("particles.spread").and_then(|v| v.parse().ok()),
            per_frame: env.setting_or("particles.per_frame", 0),
            per_frame_spread: env.setting_or("particles.per_frame_spread", 0.0),
            emitted: 0,
            post,
        };
        // A redeclare (a resize, a new display, new settings) keeps what
        // the CPU side holds; the GPU state is kept by the host.
        if let Some(old) = previous {
            scene.explode = old.explode;
            scene.emitted = old.emitted;
            scene.lights.carry(old.lights);
            if let (Some(new), Some(old)) = (scene.particles.as_mut(), old.particles) {
                new.carry(old);
            }
            if let (Some(new), Some(old)) = (scene.decals.as_mut(), old.decals) {
                new.carry(old);
            }
        }
        Some(scene)
    }

    fn update(&mut self, f: &FrameData, ix: &Indices<'_>, up: &mut Uploads) {
        // The settings' explosions, around the first frame's focus (master's
        // `--explode`): each a burst and, on land, a scar.
        let focus = glam::Vec2::new(f.focus[0], f.focus[2]);
        let n = std::mem::take(&mut self.explode);
        let mut sites = particles::explosion_sites(focus, n, 1, self.spread);
        for _ in 0..self.per_frame {
            sites.push(particles::stream_site(focus, self.emitted, self.per_frame_spread));
            self.emitted = self.emitted.wrapping_add(1);
        }
        for (pos, scale, seed) in sites {
            if let Some(p) = self.particles.as_mut() {
                p.emit(&particles::explosion([pos[0], 1.0, pos[1]], true, scale, seed));
            }
            if let Some(d) = self.decals.as_mut() {
                d.scar(pos, scale, seed);
            }
        }
        let c = &self.config;
        let casting = self.shadows.is_some() && f.flags & debug::SHADOWS != 0;
        // The cascades carry the particles' coloured shadows when those
        // are drawn.
        let tinted = self.particles.is_some();
        let unit_shadow = if casting {
            shadows::frame_cascades(f, tinted).uniforms()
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
                relief: c.relief,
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
        if let Some(d) = self.decals.as_mut() {
            d.update(c, f, up);
            self.terrain.decals_live = d.live;
        }
        self.lights.dynamic.clear();
        if let Some(p) = self.particles.as_mut() {
            p.ride = ride;
            p.water_drawn = water_drawn;
            let tint = (casting && tinted).then_some(unit_shadow);
            p.update(c, f, ix, tint, &mut self.lights.dynamic, up);
        }
        self.lights.update(c, f, ix, up);
        let vision = c.vision.filter(|_| f.flags & debug::VISION != 0);
        self.post.update(c, f, ix, vision, up);
    }
}

ae_render_sdk::scene_module!(Scene);
