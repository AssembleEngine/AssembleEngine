//! Skirmish's client module: its HUD (`ui.rs`, through `ae-ui-sdk`) and
//! its scene renderer (render contract version 12), one program whose
//! halves share their state. The scene is declared as one frame graph
//! that ends at `display`. The engine gives it
//! the ground, the units' instance stream, the camera and the content it
//! loads; everything drawn is declared and recorded here.
//!
//! One file per feature, each declaring its resources and passes over the
//! graph and recording them in its callbacks. The frame, in order: the
//! hills' shadows, the ground's slopes and the LOD's error pyramid (when the ground changed), the waves, the terrain's LOD, the units' poses, the lights' clusters, the
//! shadows, the depth prepass (the units' and the terrain's depth and
//! visibility buffer), the visibility buffer's pixels grouped by kind, the
//! terrain's shading (compute), the reflection, the units' shading
//! (compute), the particles' sim,
//! the water's refraction and surface, the particles, the water's volume,
//! then exposure, bloom and the tonemap into the display.

#![allow(dead_code)] // the port is in progress: removed when every feature is wired

mod ahead;
mod beams;
mod bursts;
mod clouds;
mod clusters;
mod colorspace;
mod command;
mod decals;
mod edit;
mod effects;
mod engines;
mod feed;
mod flares;
#[cfg(test)]
mod formation_tests;
mod frame;
mod fx;
mod hills;
mod icons;
mod knobs;
mod leb;
mod lighting;
mod lights;
mod music;
mod music_table;
mod options;
mod orders;
mod outcome;
mod params;
mod particles;
mod pick;
mod pose;
#[cfg(test)]
mod pose_tests;
mod post;
mod program;
mod props;
mod pyramid;
mod radar;
mod rays;
mod reflect;
mod scale;
mod seen;
mod settings;
mod shadows;
mod shells;
mod sky;
mod slopes;
mod sound;
mod sound_table;
mod stage;
mod stage_ui;
mod sun_mask;
mod terrain;
mod ui;
mod units;
mod visibility;
mod vision;
mod water;
mod wave_sources;
mod waves;

use ae_render_abi_flags::*;
use ae_render_sdk::scene::*;
use ae_render_sdk::vk;
use settings::Config;
use terrain::{DEPTH_FORMAT, GLOW_FORMAT, SCENE_FORMAT, Targets};

/// The sim's ticks a second (Skirmish's): the effects' clock.
pub const TICKS_PER_SECOND: f64 = 30.0;

/// One unit as the HUD reads it: the feed's rows of the last frame.
#[derive(Clone, Copy, Debug)]
pub struct ViewRow {
    pub entity: u64,
    pub shown: feed::Shown,
    pub pos: [f32; 2],
    /// Where its volume is (picking), when the observer sees all of it:
    /// its ground point (x, height, y), orientation and volume.
    pub placed: Option<pick::Placed>,
    /// Dying: no order is for it.
    pub dead: bool,
}

/// What the player sees, for the HUD: the frame's tick, its observer and
/// rows (`None` before the first frame).
#[derive(Clone, Debug, Default)]
pub struct View {
    pub tick: u64,
    pub observer: u32,
    pub rows: Vec<ViewRow>,
    /// How the match ended for the observer, and the tick it did.
    pub ended: Option<(outcome::Outcome, u64)>,
}

thread_local! {
    static VIEW: std::cell::RefCell<Option<std::rc::Rc<View>>> = const { std::cell::RefCell::new(None) };
    /// The scene's last frame took R's newest frame, so the view kept is of
    /// the frame R holds.
    static SCENE_READ: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// What the player sees (`None` before the first frame). The HUD's step
/// runs before the scene's frame, and the scene reads R for both: while
/// the scene draws, this is the view of its last frame, in every update of
/// a step. So the HUD meets a new tick one drawn frame after the scene,
/// and R is read once a tick. Where the scene's last frame read nothing
/// (no units to draw, the first frame), R's newest frame is taken and read
/// here.
pub fn view() -> Option<std::rc::Rc<View>> {
    if let Some(v) = scene_s(SCENE_READ.get(), VIEW.with_borrow(Clone::clone)) {
        return Some(v);
    }
    let frame = ae_render_sdk::world::acquire()?;
    if let Some(v) = VIEW.with_borrow(Clone::clone)
        && v.tick == frame.tick
        && v.observer == frame.observer
    {
        return Some(v);
    }
    Some(set_view(View::of(frame.tick, frame.observer, &feed::read().0)))
}

/// The view [`view`] answers with and no read of R: the one `kept`, when
/// the scene's last frame `read` R.
fn scene_s(read: bool, kept: Option<std::rc::Rc<View>>) -> Option<std::rc::Rc<View>> {
    kept.filter(|_| read)
}

impl View {
    /// The view of `rows` (the render world's frame at `tick`, for
    /// `observer`).
    fn of(tick: u64, observer: u32, rows: &[feed::Row<'_>]) -> Self {
        let rows = rows
            .iter()
            .map(|r| ViewRow {
                entity: r.entity,
                shown: feed::shown(observer, r),
                pos: r.pos,
                placed: match (r.ground, r.volume) {
                    (Some(y), Some(volume)) if volume.shape != ae_skirmish_components::VOLUME_FIT => {
                        Some(pick::Placed {
                            ground: glam::Vec3::new(r.pos[0], y, r.pos[1]),
                            rot: r.rot.map_or(glam::Quat::IDENTITY, |(q, _)| {
                                let q = glam::Quat::from_array(q);
                                if q.length_squared() > 1e-12 {
                                    q.normalize()
                                } else {
                                    glam::Quat::IDENTITY
                                }
                            }),
                            volume,
                        })
                    }
                    _ => None,
                },
                dead: r.dead,
            })
            .collect();
        Self {
            tick,
            observer,
            rows,
            ended: outcome::read().and_then(|m| outcome::outcome(&m, observer)),
        }
    }
}

/// Keep `view` for [`view`]: the scene sets it from the rows it read, and
/// the HUD's next step takes it and does not read R.
fn set_view(view: View) -> std::rc::Rc<View> {
    let view = std::rc::Rc::new(view);
    VIEW.with_borrow_mut(|v| *v = Some(view.clone()));
    view
}

/// The HUD's selection as one bit per row (`entities`, what the observer
/// sees of each): its own units it picked. None on the host.
fn selected_bits(entities: &[u64], shown: &[feed::Shown]) -> Vec<u32> {
    #[cfg(target_arch = "wasm32")]
    return ui::selected_bits(entities, shown);
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = (entities, shown);
        Vec::new()
    }
}

/// Whether the player picked any unit. Never on the host.
fn any_selected() -> bool {
    #[cfg(target_arch = "wasm32")]
    return ui::any_selected();
    #[cfg(not(target_arch = "wasm32"))]
    false
}

/// Whether the player picked `entity`. Never on the host.
fn is_selected(entity: u64) -> bool {
    #[cfg(target_arch = "wasm32")]
    return ui::is_selected(entity);
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = entity;
        false
    }
}

mod ae_render_abi_flags {
    pub use ae_render_sdk::abi::module::debug;
}

struct Scene {
    config: Config,
    /// What it was declared for.
    env: Env,
    units: Option<units::Units>,
    /// The props this player has seen gone, and whether the units' buffers
    /// lack them all (made anew).
    fallen: props::Fallen,
    fallen_whole: bool,
    /// The wrecks of units this player sees.
    wrecks: props::Wrecks,
    /// What the last tick drawn made of the render world's rows (with
    /// units).
    made: Option<ahead::Made>,
    shadows: Option<shadows::Shadows>,
    hills: hills::Hills,
    clouds: clouds::Clouds,
    sky: sky::Sky,
    slopes: slopes::Slopes,
    pyramid: pyramid::Pyramid,
    /// The fog of war's looks (with an observer).
    vision: Option<vision::Vision>,
    /// The units only radar shows.
    radar: Option<radar::RadarDots>,
    /// The zoomed-out icons (with units; none is drawn with `icons=0`).
    icons: Option<icons::Icons>,
    /// The orders drawn over the scene (with units).
    orders: Option<orders::Orders>,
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
    /// The effects started so far, and this frame's.
    fx: fx::Fx,
    /// The sim's measured speed, for the sounds' late starts.
    sim_rate: sound::SimRate,
    started: fx::Started,
    /// The shots in flight, and the particle kind they are drawn with.
    shells: shells::Shells,
    shell_kind: Option<shells::Trails>,
    engines: engines::Engines,
    /// The beams that are on (with units).
    beams: Option<beams::Beams>,
    /// Per class: whether it floats, and how long it is.
    hulls: Vec<units::Hull>,
    post: post::Post,
}

/// The water and the terrain it draws over (its callbacks' view).
fn water_of(s: &mut Scene) -> (&water::Water, &terrain::Terrain) {
    (s.water.as_ref().expect("water"), &s.terrain)
}

impl Scene {
    /// The player chose another value of a setting that takes effect at once
    /// (`options.rs`): read them all again. What is made as the scene is declared
    /// (its passes, pipelines and buffers) stays as it is. `time`: the scene's
    /// clock, `now`: the effects'.
    fn configure(&mut self, time: f32, now: f32) {
        self.config = Config::new(&self.env);
        let c = &self.config;
        self.clouds.configure(c, time);
        self.sky.configure(c);
        self.lights.configure(&self.env);
        if let Some(v) = self.vision.as_mut() {
            v.configure(c, now);
        }
        if let Some(u) = self.units.as_mut() {
            u.configure(&self.env);
        }
        if let Some(i) = self.icons.as_mut() {
            i.configure(icons::Settings::new(&self.env));
        }
    }
}

fn hills_of(s: &mut Scene) -> &mut hills::Hills {
    &mut s.hills
}

fn clouds_of(s: &mut Scene) -> &mut clouds::Clouds {
    &mut s.clouds
}

fn sky_of(s: &mut Scene) -> &mut sky::Sky {
    &mut s.sky
}

fn slopes_of(s: &mut Scene) -> &mut slopes::Slopes {
    &mut s.slopes
}

fn vision_of(s: &mut Scene) -> &mut vision::Vision {
    s.vision.as_mut().expect("vision")
}

fn pyramid_of(s: &mut Scene) -> &mut pyramid::Pyramid {
    &mut s.pyramid
}

fn units_of(s: &mut Scene) -> &mut units::Units {
    s.units.as_mut().expect("units")
}

fn shadows_of(s: &mut Scene) -> (&mut shadows::Shadows, &units::Units) {
    (s.shadows.as_mut().expect("shadows"), s.units.as_ref().expect("units"))
}

fn beams_of(s: &mut Scene) -> &beams::Beams {
    s.beams.as_ref().expect("beams")
}

fn particles_of(s: &mut Scene) -> &particles::Particles {
    s.particles.as_ref().expect("particles")
}

impl SceneModule for Scene {
    fn declare(env: &Env, g: &mut Graph<Self>, previous: Option<Self>) -> Option<Self> {
        let c = Config::new(env);
        crate::music::start(c.music.as_deref());
        scale::declared(env.get(&options::UI_SCALE));
        stage::start(env);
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
        // The terrain and the units are shaded in compute from the
        // visibility buffer (`visibility.rs`), into the scene and
        // glow.
        let shaded = color | vk::USAGE_STORAGE;
        let scene = g.image(
            "scene",
            ImageSpec::color_2d(SCENE_FORMAT, w, h, shaded),
            Class::Transient,
        );
        let glow = g.image("glow", ImageSpec::color_2d(GLOW_FORMAT, w, h, shaded), Class::Transient);
        let display = g.image(DISPLAY_NAME, display_spec(w, h), Class::Transient);
        // The depth prepass's visibility buffer (`visibility.glsl`).
        let visibility = g.image(
            "visibility",
            ImageSpec::color_2d(terrain::VISIBILITY_FORMAT, w, h, color | vk::USAGE_STORAGE),
            Class::Transient,
        );
        // MSAA: the depth prepass draws multisampled twins of the depth and
        // the buffer (`visibility.rs`).
        let ms = (c.msaa > 1)
            .then(|| visibility::Multisampled::declare(g, c.msaa, DEPTH_FORMAT, terrain::VISIBILITY_FORMAT, (w, h)));
        let targets = Targets {
            scene,
            glow,
            depth,
            visibility,
            prepass_depth: ms.map_or(depth, |m| m.depth),
            prepass_visibility: ms.map_or(visibility, |m| m.visibility),
        };
        let samplers = terrain::Samplers::declare(g);
        // The hills' shadows first: everything that shades samples them.
        let heights = g.engine_image("engine.ground.heights");
        let hills = hills::Hills::declare(g, &c, heights, samplers, hills_of);
        // The clouds' noise: they take the sun with the hills.
        let clouds = clouds::Clouds::declare(g, &c, samplers, clouds_of);
        // The sky that lights everything shaded, the clouds in it.
        let sky_light = sky::Sky::declare(g, &c, samplers, clouds.image, sky_of);
        // The ground's slopes too (its normal).
        let slopes = slopes::Slopes::declare(g, &c, heights, samplers, slopes_of);
        // And the LOD's error pyramid.
        let pyramid = pyramid::Pyramid::declare(g, &c, heights, samplers, pyramid_of);
        let maps = c.shadows.then(|| shadows::Maps::declare(g, c.particles));
        let mut received = terrain::Received::stand_ins(g, c.vision.is_some(), maps);
        let vision = c
            .vision
            .map(|grid| vision::Vision::declare(g, &c, grid, received.vision, vision_of));
        let ground = terrain::GroundInputs::declare(
            g,
            heights,
            hills.image,
            slopes.image,
            clouds.image,
            sky_light.inputs,
            &pyramid,
            vision.as_ref().map(|v| [v.field, v.bank]),
            c.ground.tint,
        );
        let decals = c.decals.then(|| decals::Decals::declare(g, env)).flatten();
        if let Some(d) = &decals {
            received = received.with_decals(g, d.list);
            g.add_pass(d.store_pass().executes(|s: &mut Scene, r| {
                if let Some(d) = &s.decals {
                    d.record_store(r);
                }
            }));
        }
        let lights = lights::Lights::declare(g, env, ground.heights, samplers);
        let refract = c.water && (c.tiers.refract || c.tiers.volume);
        let reflect_tier = c.water && c.tiers.reflect;
        let refraction = refract.then(|| water::Refraction::declare(g, w, h));
        // The horizon radiance for the clears, exposed like the
        // scene.
        let sky = lighting::sky_radiance(c.working, c.sky_lux);
        let e = lighting::exposure(c.ev100);
        let clear = [sky[0] * e, sky[1] * e, sky[2] * e, 1.0];
        // The terrain's LOD first; its frame block carries the mirror, then
        // the underwater constants: the shading reads the inverse
        // view-projection there (`terrain.frag`'s RESOLVE), on a dry map as
        // well.
        let frame_tail = size_of::<reflect::MirrorFrame>() + size_of::<params::UnderwaterFrame>();
        // The ground layers' own shadows; `terrain.relief=0` leaves them out.
        let relief = env.get(&options::GROUND_RELIEF);
        let mut terrain = terrain::Terrain::declare(
            g,
            &c,
            ground,
            received,
            lights.buffers,
            relief,
            samplers,
            frame_tail,
            refract,
            |s: &mut Scene| &mut s.terrain,
        );
        // The waves, the mesh and the shore field.
        let waves = (c.water && c.tiers.waves).then(|| {
            waves::Waves::declare(g, &c, &terrain, ground, samplers, |s: &mut Scene| {
                (s.waves.as_ref().expect("waves"), &s.terrain)
            })
        });
        let wave_images = waves.as_ref().map(|w| w.images);
        let hulls = units::hulls(env, &units::feed_shape(env).models);
        // Only floating hulls ride the waves: with none, the units, their
        // casters and their reflection get no riding pipelines (every vertex
        // of those would sample the ground and test the class for nothing).
        let hull_waves = wave_images.map(|w| w.waves).filter(|_| hulls.iter().any(|h| h.floats));
        // The units' cull (every view's, the shadows' after it), then the
        // pose of the rows they queued, before anything draws them; the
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
                hull_waves,
                targets.prepass_visibility,
                units_of,
            )
        });
        // The units' shadows' pages and cull, before the pose.
        let shadows = match (&units, maps) {
            (Some(u), Some(maps)) => Some(shadows::Shadows::declare(g, u, maps, shadows_of)),
            _ => None,
        };
        if let Some(u) = &units {
            u.declare_pose(g, units_of);
        }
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
        let noise = beams::Noise::declare(g);
        let mut particles = c.particles.then(|| {
            particles::Particles::declare(g, &c, env, ground, samplers, lights.buffers, targets, noise, split)
        });
        // The units' shadows, before anything samples the pool.
        if let (Some(s), Some(u)) = (&shadows, &units) {
            s.declare_casters(g, u, shadows_of);
        }
        // The particles' coloured shadows, with the units'.
        if let (Some(p), Some(maps)) = (&particles, maps) {
            p.declare_shadows(g, maps.color, particles_of);
        }
        // The depth prepass: every opaque surface's depth and visibility,
        // the units first (they hide the ground). The visibility buffer
        // clears to the sky's texel, all ones (the clear's bits reach the
        // uint target as they are).
        let sky = [f32::from_bits(u32::MAX); 4];
        let mut pass = Pass::raster("depth prepass").color_clear(targets.prepass_visibility, sky);
        pass = terrain.prepass_reads(pass.depth_clear(targets.prepass_depth, 0.0), units.is_none());
        if let Some(u) = &units {
            pass = u.prepass_reads(pass);
        }
        let draws = c.prepass_draws;
        g.add_pass(pass.executes(move |s: &mut Scene, r| {
            if !draws {
                return;
            }
            if let Some(u) = s.units.as_ref() {
                u.record_prepass(r);
            }
            s.terrain.record_prepass(r);
        }));
        if let Some(m) = ms {
            m.declare_copy(g, depth, visibility);
        }
        // The units' shadow at every opaque pixel, which the shading reads
        // (`sun_mask.rs`).
        let sun = shadows.as_ref().map(|_| {
            let history = shadows.as_ref().expect("shadows").history();
            sun_mask::SunMask::declare(
                g,
                &terrain,
                targets,
                received,
                history,
                c.shadow_lod.stats,
                (w, h),
                |s: &mut Scene| (&s.terrain, s.shadows.as_ref().expect("shadows")),
            )
        });
        // The visibility buffer's pixels grouped by kind; each kind's
        // shading is a compute dispatch over its run (`visibility.rs`).
        // The terrain's checkerboard (`terrain.rate`, 0 shades every pixel)
        // and its re-shade threshold.
        let checker = env
            .get(&options::GROUND_RATE)
            .then(|| env.get(&options::GROUND_CONTRAST));
        let shading =
            visibility::Shading::declare(g, targets.visibility, ms, targets.scene, targets.glow, (w, h), checker);
        terrain.reshade = shading.reshade_queue();
        terrain.declare_clouds(g, depth, (w, h), |s: &mut Scene| &mut s.terrain);
        terrain.declare_draw(g, targets, lights.buffers, shading, sun, |s: &mut Scene| &mut s.terrain);
        // The water's reflection: the terrain and the units mirrored in its
        // plane, before the water samples it.
        let reflection = reflect_tier.then(|| {
            let needed = env
                .has(ae_render_sdk::abi::module::DECLARE_FRAGMENT_STORES)
                .then(|| water::Water::declare_mirror_test(g, &terrain, targets.depth, wave_images, water_of));
            reflect::Reflection::declare(
                g,
                w,
                h,
                c.reflection_scale,
                reflect::samples(env),
                needed,
                &terrain,
                c.shadows,
                received,
                lights.buffers,
                units.as_ref(),
                |s: &mut Scene| (s.reflection.as_ref().expect("reflection"), &s.terrain, s.units.as_ref()),
            )
        });
        if let Some(u) = &units {
            u.declare_draw(g, shading, sun, terrain.fog_images(), units_of);
        }
        // The checkerboard's dropped pixels rebuilt, the rest re-shaded.
        shading.declare_fill(g, depth, visibility, (w, h));
        terrain.declare_reshade(g, targets, lights.buffers, shading, sun, |s: &mut Scene| &mut s.terrain);
        // MSAA: every kind shaded, the samples averaged in.
        shading.declare_resolve(g, (w, h));
        // With refraction the particles' sim runs before the view under the
        // water, which draws the split's particles below the surface.
        let split_waves = wave_images.map(|w| w.waves).filter(|_| split);
        if let (Some(p), Some(_)) = (&particles, refraction) {
            p.declare_sim(g, split_waves, particles_of);
        }
        if let Some(rf) = refraction {
            water::Water::declare_underwater(g, &terrain, targets, rf, received, sun, clear, wave_images, water_of);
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
                sun,
                lights.buffers,
                c.water_lights_quad,
                reflection.as_ref().map(|r| r.mirror),
                refraction,
                c.tiers.volume,
                wave_images,
                water_of,
            )
        });
        if let (Some(u), true) = (&units, refract) {
            u.declare_overlay(g, targets, units_of);
        }
        // Capture shaded fragments before the packet walk. Other blends
        // retain the direct overlay after the particles.
        let capture = if units.is_some()
            && env.has(ae_render_sdk::abi::module::DECLARE_FRAGMENT_STORES)
            && env.setting_or("particles.effect_oit", 1u8) != 0
        {
            use ae_render_sdk::abi::module::{DECLARE_LARGE_BUFFERS, LARGE_BUFFER};
            let most = if env.has(DECLARE_LARGE_BUFFERS) {
                LARGE_BUFFER
            } else {
                LARGE_BUFFER / 4
            };
            particles.as_mut().and_then(|p| p.capture_effects(g, most))
        } else {
            None
        };
        let exposure = post::exposure(g);
        let fires = beams::Fires::new(g);
        if let Some(u) = &units {
            u.declare_fires(g, fires, |s: &mut Scene| {
                let burning = s.beams.as_ref().map_or(0, |b| b.burning());
                (s.units.as_ref().expect("units"), burning)
            });
        }
        let draw_beams = |g: &mut Graph<Scene>| {
            beams::Beams::declare(g, targets, ground.slopes, exposure, capture, fires, noise, beams_of)
        };
        let mut beams = capture.map(|_| draw_beams(g));
        if let Some(p) = &particles {
            if refraction.is_none() {
                p.declare_sim(g, None, particles_of);
            }
            p.declare_draw(g, particles_of);
        }
        if units.is_some() && capture.is_none() {
            beams = Some(draw_beams(g));
        }
        // The radar contacts, over all of the scene.
        let radar = units.as_ref().map(|_| {
            radar::RadarDots::declare(
                g,
                targets,
                heights,
                vision.as_ref().map(|v| v.field),
                units::feed_shape(env).capacity,
                (w, h),
                |s: &mut Scene| s.radar.as_ref().expect("radar dots"),
            )
        });
        let volume = match (water.as_mut(), c.tiers.volume) {
            (Some(wt), true) => wt.declare_volume(g, &terrain, w, h, water_of),
            _ => None,
        };
        let post_inputs = post::Inputs {
            stats: (env.setting_or("lights.stats", 0u8) != 0).then_some(lights.buffers),
            scene,
            volume,
            depth,
            glow,
            vision: c.vision.map(|_| received.vision),
            fog: vision.as_ref().map(|v| v.field),
        };
        let post = post::Post::declare(g, &c, post_inputs, exposure, display, |s: &mut Scene| &mut s.post);
        // Over the tonemapped image: their colours are the display's.
        let icons = units.as_ref().map(|_| {
            icons::Icons::declare(
                g,
                icons::Settings::new(env),
                targets,
                heights,
                display,
                units::feed_shape(env).capacity,
                (w, h),
                |s: &mut Scene| s.icons.as_ref().expect("icons"),
            )
        });
        // The orders over the icons.
        let orders = units.as_ref().map(|_| {
            orders::Orders::declare(
                g,
                orders::Settings::new(env),
                heights,
                display,
                (w, h),
                |s: &mut Scene| s.orders.as_ref().expect("orders"),
            )
        });
        let made = units.as_ref().map(|_| {
            ahead::declare(units::feed_shape(env), c.ground.water_level);
            ahead::Made {
                feed: feed::Feed::new(units::feed_shape(env)),
                ..Default::default()
            }
        });
        rays::start(env, fx::catalogue());
        let mut scene = Scene {
            config: c,
            env: env.clone(),
            units,
            fallen: props::Fallen::default(),
            fallen_whole: true,
            wrecks: props::Wrecks::default(),
            made,
            shadows,
            hills,
            clouds,
            sky: sky_light,
            slopes,
            pyramid,
            vision,
            radar,
            icons,
            orders,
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
            fx: fx::Fx::default(),
            sim_rate: sound::SimRate::default(),
            shells: shells::Shells::default(),
            shell_kind: shells::Trails::load(fx::catalogue()),
            engines: engines::Engines::default(),
            started: fx::Started::default(),
            beams,
            hulls,
            post,
        };
        // A redeclare (a resize, a new display, new settings) keeps what
        // the CPU side holds; the GPU state is kept by the host.
        if let Some(old) = previous {
            if let (Some(new), Some(mut old)) = (scene.made.as_mut(), old.made) {
                // The table's slots stay; the shapes are the new ones.
                old.feed.shape = std::mem::take(&mut new.feed.shape);
                *new = old;
            }
            scene.hills.baked = old.hills.baked;
            scene.clouds.carry(&old.clouds);
            if let (Some(new), Some(old)) = (scene.vision.as_mut(), old.vision.as_ref()) {
                new.carry(old);
            }
            scene.slopes.baked = old.slopes.baked;
            scene.pyramid.baked = old.pyramid.baked;
            scene.explode = old.explode;
            scene.emitted = old.emitted;
            scene.fx = old.fx;
            scene.fallen = old.fallen;
            scene.shells = old.shells;
            if let (Some(new), Some(old)) = (scene.beams.as_mut(), old.beams) {
                new.rows = old.rows;
                new.rays = old.rays;
                new.flares = old.flares;
            }
            if let (Some(new), Some(old)) = (scene.waves.as_mut(), old.waves) {
                new.live = old.live;
            }
            scene.lights.carry(old.lights);
            if let (Some(new), Some(old)) = (scene.particles.as_mut(), old.particles) {
                new.carry(old);
            }
            if let (Some(new), Some(old)) = (scene.icons.as_mut(), old.icons) {
                new.carry(old);
            }
            if let (Some(new), Some(old)) = (scene.orders.as_mut(), old.orders) {
                new.carry(old);
            }
            if let (Some(new), Some(old)) = (scene.decals.as_mut(), old.decals) {
                new.carry(old);
            }
        }
        Some(scene)
    }

    fn update(&mut self, f: &FrameData, ix: &Indices<'_>, up: &mut Uploads) {
        // The units from the render world: a new frame (or a fresh table)
        // makes the rows again; this frame's tick, interpolation and, on a
        // live window, the effects' clock are the frame's.
        let mut frame_data = *f;
        let f = &mut frame_data;
        let water_level = self.config.ground.water_level;
        self.started.clear();
        // The frame the sim's effects are drawn at: its tick, alpha and
        // observer.
        let mut shown = None;
        // On a new tick of the feed, its moving rows (the movement hum).
        let mut movers = None;
        // A tick not drawn before.
        let mut ticked = false;
        // The props that are others from this frame on.
        let mut props = Vec::new();
        self.fallen_whole |= f.flags & FRAME_STATE_FRESH != 0;
        // Until this frame takes R's newest, the HUD reads R itself.
        SCENE_READ.set(false);
        if let (Some(made), Some(u)) = (self.made.as_mut(), self.units.as_ref()) {
            let fresh = f.flags & FRAME_STATE_FRESH != 0;
            let refract = u.refracts(&self.config, f);
            ahead::frame(refract, f.focus[1]);
            match ae_render_sdk::world::acquire() {
                Some(frame) => {
                    // R is this frame until the scene's next: the HUD's
                    // next step takes the view of it and reads nothing.
                    SCENE_READ.set(true);
                    let (tick, observer) = (frame.tick, frame.observer);
                    let moved = stage::moved();
                    let rebuilt = tick != made.feed.tick || observer != made.feed.observer || fresh || moved;
                    ticked = rebuilt;
                    if rebuilt {
                        let theirs = ahead::take(tick, observer, fresh, moved, made);
                        // The worker's next tick, while this one is drawn.
                        ae_render_sdk::world::go_on(theirs);
                        set_view(std::mem::take(&mut made.view));
                        movers = Some(std::mem::take(&mut made.movers));
                        let (whole, felled) = (std::mem::take(&mut self.fallen_whole), props::felled());
                        (self.fallen).update(&u.props, tick, observer, felled.into_iter(), whole, &mut props);
                        let sinking = props::sinking();
                        (self.wrecks).update(&u.props, tick, props::wrecks(), &sinking, whole, &mut props);
                        self.wrecks.under = props::wrecks_under(water_level);
                        self.shells.set(shells::read(), tick as u32);
                        if let Some(b) = self.beams.as_mut() {
                            b.rows = beams::read();
                        }
                        // The rows' water motion.
                        self.fx.motion(&made.feed, &self.hulls, water_level, &mut self.started);
                    } else {
                        made.feed.at.clear();
                        made.feed.cells.clear();
                    }
                    if refract != made.refract {
                        made.feed.rows(refract, water_level);
                        made.refract = refract;
                    }
                    let alpha = frame.alpha();
                    self.wrecks.fall(&u.props, alpha, &mut props);
                    f.units = made.feed.len() as u32;
                    f.tick = frame.tick as u32;
                    f.alpha = alpha;
                    if f.flags & FRAME_SIM_CLOCK != 0 && frame.tick > 0 {
                        f.lod[1] = ((frame.tick as f64 - 1.0 + alpha as f64) / TICKS_PER_SECOND) as f32;
                    }
                    shown = Some((frame.tick, alpha, frame.observer));
                }
                None => {
                    made.feed.at.clear();
                    made.feed.cells.clear();
                }
            }
        }
        // The effect editor has a clock of its own, and starts what plays.
        let turn = stage::frame(f.dt);
        if let Some(turn) = &turn {
            f.lod[1] = turn.now;
        }
        let f = &*f;
        // The effects' clock; the sim's effects the player sees, each once
        // (the `fx` channel).
        let now = f.lod[1];
        if ae_render_sdk::settings::changed() {
            self.configure(f.time, now);
        }
        let switched =
            shown.is_some_and(|(tick, alpha, observer)| self.fx.take(tick, alpha, observer, now, water_level));
        if switched && let Some(p) = self.particles.as_mut() {
            // A new observer: what it sees starts again, so what the last
            // one saw goes (else it draws twice).
            p.wipe();
        }
        if let Some(turn) = turn {
            self.stage(turn);
        }
        // The sounds: a switch stops the world's, the pause pauses them,
        // the listener sits between the camera's eye and its focus, and
        // the new records' effects play where they are (heights over the
        // ground taken at the focus), culled; on a new tick the moving
        // units near the listener hum.
        let wants = sound::wants(self.fx.heard.drain(..), water_level, f);
        let paused = f.flags & ae_render_sdk::abi::module::debug::PAUSED != 0;
        let speed = self.sim_rate.step(
            shown.map(|(tick, alpha, _)| (tick as f64 + alpha as f64) / TICKS_PER_SECOND),
            if paused { 0.0 } else { f.dt },
        );
        if self.config.audio_debug {
            sound::report(if paused { 0.0 } else { f.dt }, speed);
        }
        let beams: Vec<sound::Beam> = match &self.beams {
            Some(b) => b.rows.at(shown.map_or(1.0, |s| s.1)).collect(),
            None => Vec::new(),
        };
        sound::frame(&sound::Frame::of(
            f,
            speed,
            self.config.listener,
            switched,
            &wants,
            movers.as_deref(),
            &beams,
        ));
        // The music goes with the fighting and the match's end.
        crate::music::frame(
            if paused { 0.0 } else { f.dt },
            sound::weight(&wants),
            VIEW.with_borrow(|v| v.as_ref()?.ended.map(|(outcome, _)| outcome)),
            self.config.audio_debug,
        );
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
            self.fx.shell(pos[0], pos[1], scale, seed, false, now);
        }
        // The client's explosions (the X key, `--exercise`).
        self.fx.shells(&f.shells, now);
        let alpha = shown.map_or(1.0, |s| s.1);
        self.fx
            .advance(now, self.made.as_ref().map(|m| &m.feed), alpha, &mut self.started);
        // The class of a shot's model, where the content has it.
        let classes = (self.units.as_ref()).filter(|_| self.config.shots_models);
        let class = |model: u64| classes.and_then(|u| u.props.shot_models.get(&model).copied());
        let mut solid = Vec::new();
        if let Some((tick, ..)) = shown {
            let lines = &mut self.started.lines;
            let at = (tick, alpha);
            solid = (self.shells).models(fx::catalogue(), class, at, TICKS_PER_SECOND as f32, lines);
        }
        if let (Some(u), Some(made), true) = (&self.units, &self.made, shown.is_some()) {
            let (at, seen) = ((alpha, now), seen::Seen::new(f));
            let icons = u.icon_drop(&made.feed, f.height);
            let (on, lines) = (&self.started.engines, &mut self.started.lines);
            (self.engines).draw(fx::catalogue(), on, &made.feed, at, &seen, &icons, lines);
        }
        if self.config.shots_show > 0 {
            let focus = glam::Vec3::new(f.focus[0], f.focus[1], f.focus[2]);
            solid.extend(shells::hang(self.config.shots_show, fx::catalogue(), class, focus));
        }
        if let Some(u) = self.units.as_mut() {
            u.set_shots(solid, glam::Vec3::new(f.eye[0], f.eye[1], f.eye[2]));
        }
        if self.config.bolts_show > 0 {
            let focus = glam::Vec3::new(f.focus[0], f.focus[1], f.focus[2]);
            self.started.lines.extend(fx::hang(self.config.bolts_show, focus, now));
        }
        let started = &self.started;
        stage::made(started.bursts.iter().map(|b| b.count).sum());
        if let Some(b) = self.beams.as_mut() {
            let observer = shown.map_or(0, |s| s.2);
            let fresh = self.made.as_ref().map(|m| &m.feed).filter(|_| ticked);
            let at = (now, alpha, observer);
            b.flares
                .follow(|id| fx::contact_at(self.made.as_ref().map(|m| &m.feed), id, alpha));
            b.advance(&self.config, f, at, &started.burns, &started.shots, fresh);
        }
        let left = self.beams.as_ref().map(|b| &b.flares.left);
        stage::made(left.iter().flat_map(|l| &l.vapor).map(|b| b.count).sum());
        if let Some(p) = self.particles.as_mut() {
            p.emit(&started.bursts);
            if let Some(left) = left {
                p.emit(&left.vapor);
            }
            if let (Some((tick, alpha, observer)), Some(kind)) = (shown, self.shell_kind) {
                let shells = &mut self.shells;
                p.emit(&shells.streaks(fx::catalogue(), (tick, alpha), observer, kind, TICKS_PER_SECOND));
            }
        }
        if let Some(d) = self.decals.as_mut() {
            for &(pos, scale, seed) in &started.scars {
                d.scar(pos, scale, seed);
            }
            for &(pos, stain, seed) in &started.stains {
                d.stain(pos, stain, seed, now);
            }
            for m in left.iter().flat_map(|l| &l.marks) {
                d.burn(m, now);
            }
        }
        if let Some(wv) = self.waves.as_mut() {
            for &(at, radius, seed, age) in &started.blasts {
                wv.live.blast(at, radius, f.lod[1] - age, seed);
            }
        }
        self.hills.update(f, up);
        let clouds = self.clouds.update(f, ix);
        let sky = self.sky.update(&self.config, f, ix, clouds, up);
        self.slopes.update(f);
        self.pyramid.update(f);
        let c = &self.config;
        let casting = self.shadows.is_some() && f.flags & debug::SHADOWS != 0;
        // The cascades carry the particles' coloured shadows when those
        // are drawn.
        let tinted = self.particles.is_some();
        let unit_shadow = if casting {
            shadows::frame_cascades(f, tinted, c.sun_angle, &c.shadow_lod, c.height).uniforms()
        } else {
            frame::CascadeUniforms::default()
        };
        if let Some(s) = self.shadows.as_mut() {
            s.update(casting, unit_shadow.axes[2][3] > 0.0);
        }
        let water_drawn = self.water.is_some() && f.flags & debug::WATER != 0;
        let fog_look = match self.vision.as_mut() {
            Some(v) => {
                v.update(f, self.made.as_ref().map(|m| &m.feed), is_selected, ix);
                v.uniforms(f)
            }
            None => [[0.0; 4]; 2],
        };
        let ubo = frame::build(
            c,
            f,
            &frame::Extras {
                max_depth: self.terrain.max_depth,
                vision: c.vision,
                water_drawn,
                unit_shadow,
                relief: c.relief,
                clouds,
                sky,
                fog_look,
            },
        );
        let mut tail = Vec::new();
        let level = c.ground.water_level.filter(|_| c.water);
        // A dry map's mirror is never read: any plane will do.
        let mirror = reflect::MirrorFrame::of(f, level.unwrap_or(0.0));
        tail.extend_from_slice(program::bytes_of(&mirror));
        let shots = self.units.as_ref().map_or([0; 2], |u| u.shot_rows());
        let u = params::UnderwaterFrame::new(frame::mat(&f.view_proj), &c.water_params, shots);
        tail.extend_from_slice(program::bytes_of(&u));
        self.terrain.update(f, ix, &ubo, &tail, up);
        // The waves' patch, which the hulls, the casters, the mirror and the
        // water read this frame.
        let ride = match self.waves.as_mut() {
            Some(wv) => {
                wv.update(
                    c,
                    f,
                    ix,
                    &self.terrain,
                    self.made.as_ref().map(|m| &m.feed),
                    &self.hulls,
                    up,
                );
                Some((wv.patch, ix.sampled(wv.images.waves)))
            }
            None => None,
        };
        if let (Some(u), Some(feed)) = (self.units.as_mut(), self.made.as_ref().map(|m| &m.feed)) {
            u.ride = ride.filter(|_| u.waves.is_some());
            u.change_props(&props, f.upload_copies);
            u.wreck_breaks.clear();
            u.wreck_breaks.extend(self.wrecks.breaks());
            u.wrecks_under = self.wrecks.under;
            u.update(c, f, feed, ix, unit_shadow, clouds, sky, up);
            (self.lights.unit_rows, self.lights.unit_lights) = u.light_rows();
        }
        if let (Some(r), Some(feed)) = (self.radar.as_mut(), self.made.as_ref().map(|m| &m.feed)) {
            let field = self.vision.as_ref().is_some_and(vision::Vision::live);
            r.update(c, f, feed, field, ix, up);
        }
        if let (Some(i), Some(feed)) = (self.icons.as_mut(), self.made.as_ref().map(|m| &m.feed)) {
            i.update(c, f, feed, ticked, ix, up);
        }
        if let (Some(o), Some(feed)) = (self.orders.as_mut(), self.made.as_ref().map(|m| &m.feed)) {
            o.update(c, f, feed, ix, up);
        }
        if let Some(wt) = self.water.as_mut() {
            wt.ride = ride;
            wt.far = self.waves.as_ref().map_or(glam::Vec2::ZERO, |wv| wv.far.origin);
            wt.stirred = self.waves.as_ref().is_some_and(|wv| wv.live.stirred());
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
            p.update(c, f, ix, tint, clouds, &mut self.lights.dynamic, up);
        }
        if let Some(b) = self.beams.as_mut() {
            b.update(
                c,
                f,
                &self.started.lines,
                &self.started.fires,
                ix,
                &mut self.lights.dynamic,
                up,
            );
            if let Some(p) = self.particles.as_mut() {
                p.effects_drawn = b.capturing();
            }
        }
        self.lights.update(c, f, ix, up);
        let vision = c.vision.filter(|_| f.flags & debug::VISION != 0);
        let volume_drawn = match (self.water.as_mut(), c.ground.water_level) {
            (Some(wt), Some(level)) => {
                wt.volume_drawn = wt.volume_shows(water_drawn, level, frame::mat(&f.view_proj));
                wt.volume_drawn
            }
            _ => false,
        };
        self.post.update(c, f, ix, vision, volume_drawn, up);
    }
}

impl Scene {
    /// The effect editor's turn: what it plays from now on, what goes, what
    /// starts.
    fn stage(&mut self, turn: stage::Turn) {
        if let Some(cat) = turn.cat {
            fx::show(cat);
            self.shell_kind = shells::Trails::load(cat);
            if let Some(p) = self.particles.as_mut() {
                p.set_kinds(&cat.kinds, self.config.working);
            }
            self.fx.recast(cat);
        }
        if turn.over {
            self.fx.stop();
            if let Some(d) = self.decals.as_mut() {
                d.clear();
            }
        }
        if turn.wipe {
            if let Some(p) = self.particles.as_mut() {
                p.wipe();
            }
            if let Some(b) = self.beams.as_mut() {
                b.clear();
            }
        }
        if let Some(b) = self.beams.as_mut() {
            (b.staged, b.wet) = (turn.beams, turn.water);
        }
        for (effect, at, t0) in turn.starts {
            self.fx.start(effect, at, t0);
        }
    }
}

ae_render_sdk::scene_module!(Scene);
ae_render_sdk::scene_ahead!(ahead::work);

#[cfg(test)]
mod view_tests {
    use super::*;

    /// The HUD takes the kept view only where the scene's last frame read
    /// R: otherwise, and with no view yet, it reads R itself.
    #[test]
    fn the_hud_takes_the_view_of_the_scene_s_last_frame() {
        let kept = std::rc::Rc::new(View {
            tick: 7,
            ..View::default()
        });
        assert!(std::rc::Rc::ptr_eq(&scene_s(true, Some(kept.clone())).unwrap(), &kept));
        assert!(scene_s(false, Some(kept)).is_none());
        assert!(scene_s(true, None).is_none());
    }
}
