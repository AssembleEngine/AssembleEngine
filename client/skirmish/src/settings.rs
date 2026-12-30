//! What the module declares for: the target and display ([`Env`]), the
//! map's shape the engine sends (`ground.*`), and the client's render
//! options (`key=value` lines).

use crate::colorspace::WorkingSpace;
use ae_render_sdk::abi::module as m;
use ae_render_sdk::scene::Env;

/// The map's shape (`scene/ground.rs` on the engine side).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ground {
    pub cells: (u32, u32),
    pub root_cells: u32,
    pub cell_size: f32,
    pub height_scale: f32,
    pub height_offset: f32,
    pub water_level: Option<f32>,
    pub has_materials: bool,
    /// The hills' shadow heights exist.
    pub shadows: bool,
    pub tileset: bool,
}

impl Ground {
    pub fn extent(&self) -> (f32, f32) {
        (
            self.cells.0 as f32 * self.cell_size,
            self.cells.1 as f32 * self.cell_size,
        )
    }
}

/// The depth state of the scene's opaque draws that write depth: the
/// depth prepass's and the water overlay's (reverse Z, nearer is greater).
pub fn depth_target() -> ae_render_sdk::abi::table::DepthTarget {
    ae_render_sdk::abi::table::DepthTarget {
        format: crate::terrain::DEPTH_FORMAT,
        test: true,
        write: true,
        compare: ae_render_sdk::abi::table::vk::COMPARE_GREATER_OR_EQUAL,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub width: u32,
    pub height: u32,
    pub working: WorkingSpace,
    pub hdr: bool,
    pub ground: Ground,
    /// The main view's terrain culls the faces turned away from the eye
    /// (`terrain.cull`, default 1; 0 draws both sides, the reference the
    /// tests compare against).
    pub terrain_cull: bool,
    /// What lies past the map's edge (`edges`, default 3): 0 nothing,
    /// 1 mirror, 2 sea, 3 slab, 4 dark, 5 clouds (`shaders/map_edge.glsl`).
    pub edges: u32,
    /// The depth prepass records its draws (`prepass.draws`, default 1). 0
    /// keeps the pass and its clears but draws nothing: a test's proof
    /// that the shading reads what it wrote (every pixel is then the sky).
    pub prepass_draws: bool,
    pub units: bool,
    pub water: bool,
    pub shadows: bool,
    /// The sun's angular diameter in degrees (`sun.angle`, the engine's:
    /// the hills' penumbrae are computed with it); 0 is a point sun.
    pub sun_angle: f32,
    /// How the units' shadows pick their levels (`shadows.*`).
    pub shadow_lod: crate::shadows::ShadowLod,
    pub particles: bool,
    /// How many bolts hang about the focus (`bolts.show`).
    pub bolts_show: u32,
    /// How many of each shot that has a model hang about the focus
    /// (`shots.show`).
    pub shots_show: u32,
    /// The shots are drawn as their models (`shots.models`, default 1; 0: as
    /// where the content has none).
    pub shots_models: bool,
    /// And beams (`beams.show`).
    pub beams_show: u32,
    pub converge: bool,
    /// The decals are drawn (`decals=CAPACITY`, with the engine's atlas),
    /// and their relief (`decals.*`; master's defaults when unset).
    pub decals: bool,
    /// Where the sound's listener sits from the camera's eye (0) to its
    /// focus (1): `audio.listener`, 0.7 by default.
    pub listener: f32,
    /// `audio.debug`: a line of the sounds' culling every 2 s to the log.
    pub audio_debug: bool,
    /// The music's set at the start (`audio.music`: its directory in the
    /// content, as `metal/alexander_nakarada`, or `off`); the default of
    /// `audio/music.json` when unset. The HUD's Music dropdown changes it.
    pub music: Option<String>,
    pub relief: crate::decals::ReliefSettings,
    /// The tone: the scene's EV100, the sun's and the sky's lux, the
    /// bloom's strength, auto-exposure.
    pub ev100: f32,
    pub sun_lux: f32,
    pub sky_lux: f32,
    pub bloom: f32,
    /// Split tone strength (tone.grade). Zero bypasses it completely.
    pub grade: f32,
    pub auto_exposure: bool,
    /// Automatic exposure target after the player's compensation in stops.
    pub exposure_key: f32,
    /// The clouds (`clouds.*`; none by default).
    pub clouds: crate::clouds::Settings,
    /// Smooth surfaces reflect the sky and the ground (`sky.reflection`, 1
    /// by default); else every surface reflects their diffuse light.
    pub sky_reflection: bool,
    /// The fog of war's grid as the shaders read it (cells wide, high,
    /// cell size, u32 words per row): the engine gives `engine.vision`.
    pub vision: Option<[f32; 4]>,
    /// The fog of war's look at the start (`fog.look=today|a|b|c|d`).
    pub fog_look: crate::vision::Look,
    /// Radar's fill shows without a radar selected (`fog.fill=1`; captures).
    pub fog_fill: bool,
    /// How fast look D's clouds move and change (`fog.speed`; 1: the drift of C's).
    pub fog_speed: f32,
    pub tiers: crate::water::Tiers,
    /// The reflection's divisor (2: half resolution).
    pub reflection_scale: u32,
    /// The water surface's lights are walked once a quad, a quarter of the
    /// list by each of its pixels (`water.lights.quad`, on by default where
    /// the device can); 0: by every pixel, the shaders without quad operations.
    pub water_lights_quad: bool,
    pub water_params: crate::params::WaterParams,
    /// The depth prepass's samples a pixel (`msaa`, default 1: none): the
    /// terrain's and the units' edges are antialiased (`visibility.rs`).
    pub msaa: u32,
}

/// The depth prepass's samples a pixel (`msaa=N`: 1, 2, 4 or 8).
pub fn msaa(env: &Env) -> u32 {
    let n = env.setting_or("msaa", 1u32);
    assert!(matches!(n, 1 | 2 | 4 | 8), "msaa={n}: expected 1, 2, 4 or 8");
    n
}

fn pair<T: core::str::FromStr + Copy>(env: &Env, key: &str, default: (T, T)) -> (T, T) {
    env.setting(key)
        .and_then(|v| {
            let (a, b) = v.split_once(',')?;
            Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
        })
        .unwrap_or(default)
}

impl Config {
    pub fn new(env: &Env) -> Self {
        let (height_scale, height_offset) = pair(env, "ground.height", (1.0, 0.0));
        let ground = Ground {
            cells: pair(env, "ground.cells", (256, 256)),
            root_cells: env.setting_or("ground.root", 256),
            cell_size: env.setting_or("ground.cell", 1.0),
            height_scale,
            height_offset,
            water_level: env.setting("ground.water").and_then(|v| v.parse().ok()),
            has_materials: env.setting_or("ground.materials", 0u8) != 0,
            shadows: env.setting_or("ground.shadows", 0u8) != 0,
            tileset: env.setting_or("tileset", 0u8) != 0,
        };
        // The visibility buffer names a unit's row in 20 bits and a model's
        // triangle in 21 (`visibility.glsl`); the triangles' slots are u16
        // (`units_models.glsl`).
        let capacity = env.setting_or("units.capacity", 0u32);
        assert!(
            capacity <= 1 << 20,
            "{capacity} unit rows: the visibility buffer names 1048576"
        );
        let triangles = env.setting_or("models.indices", 0u64) / 3;
        assert!(
            triangles <= 1 << 21,
            "{triangles} model triangles: the visibility buffer names 2097152"
        );
        Self {
            width: env.width,
            height: env.height,
            working: match env.working_space {
                m::WorkingSpace::Bt2020 => WorkingSpace::Bt2020,
                m::WorkingSpace::Bt709 => WorkingSpace::Bt709,
            },
            hdr: env.encoding.uses_display(),
            ground,
            terrain_cull: env.setting_or("terrain.cull", 1u8) != 0,
            edges: {
                let e = env.setting_or("edges", 3u32);
                assert!(e <= 5, "edges={e}: 0 none, 1 mirror, 2 sea, 3 slab, 4 dark, 5 clouds");
                e
            },
            prepass_draws: env.setting_or("prepass.draws", 1u8) != 0,
            units: env.has(m::DECLARE_UNITS),
            water: env.has(m::DECLARE_WATER) && ground.water_level.is_some(),
            shadows: env.has(m::DECLARE_SHADOWS) && env.has(m::DECLARE_UNITS),
            sun_angle: env.setting_or("sun.angle", 0.0),
            shadow_lod: crate::shadows::ShadowLod::new(env),
            particles: env.has(m::DECLARE_PARTICLES),
            bolts_show: env.setting_or("bolts.show", 0),
            shots_show: env.setting_or("shots.show", 0),
            shots_models: env.setting_or("shots.models", 1u8) != 0,
            converge: env.setting_or("beams.converge", 0u8) != 0,
            beams_show: env.setting_or("beams.show", 0),
            decals: env.setting_or("decals", 0u32) > 0,
            listener: Some(env.setting_or("audio.listener", 0.7f32))
                .filter(|t| t.is_finite())
                .map_or(0.7, |t| t.clamp(0.0, 1.0)),
            audio_debug: env.setting_or("audio.debug", 0u32) > 0,
            music: env.setting("audio.music").map(|v| v.trim().to_owned()),
            relief: crate::decals::ReliefSettings::new(env),
            ev100: env.setting_or("tone.ev100", crate::lighting::DEFAULT_EV100),
            sun_lux: env.setting_or("tone.sun", crate::lighting::SUN_ILLUMINANCE),
            sky_lux: env.setting_or("tone.sky", crate::lighting::SKY_ILLUMINANCE),
            // Decal diagnostics encode positions and normals as raw colour.
            grade: if env.setting_or("decals.debug", 0u32) == 0 {
                env.setting_or("tone.grade", 1.0_f32).clamp(0.0, 1.0)
            } else {
                0.0
            },
            bloom: env.setting_or("tone.bloom", crate::post::BLOOM_STRENGTH),
            exposure_key: crate::lighting::KEY_LUMINANCE
                * env.setting_or("tone.compensation", 0.0_f32).clamp(-2.0, 2.0).exp2(),
            auto_exposure: env.setting_or("tone.auto", 0u8) != 0,
            clouds: crate::clouds::Settings::new(env),
            sky_reflection: env.setting_or("sky.reflection", 1u8) != 0,
            tiers: crate::water::Tiers {
                reflect: env.has(m::DECLARE_WATER_REFLECT),
                refract: env.has(m::DECLARE_WATER_REFRACT),
                waves: env.has(m::DECLARE_WATER_WAVES),
                volume: env.has(m::DECLARE_WATER_VOLUME),
            },
            reflection_scale: env.setting_or("water.reflection_scale", 2),
            water_lights_quad: env.has(m::DECLARE_FRAGMENT_QUADS) && env.setting_or("water.lights.quad", 1u8) != 0,
            water_params: crate::params::WaterParams::new(env),
            msaa: msaa(env),
            fog_look: env.setting("fog.look").map_or(Default::default(), |v| {
                crate::vision::Look::parse(v).unwrap_or_else(|| panic!("fog.look={v}: today, a, b, c or d"))
            }),
            fog_fill: env.setting_or("fog.fill", 0u8) != 0,
            fog_speed: env.setting_or("fog.speed", 5.0f32).clamp(0.0, 50.0),
            vision: env.setting("vision").and_then(|v| {
                let w: Vec<f32> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
                (w.len() == 4).then(|| [w[0], w[1], w[2], w[3]])
            }),
        }
    }

    /// `[exposure, 1 when the working space is wide, sun lux, sky lux]`:
    /// the frame block's photometry.
    pub fn photometry(&self) -> [f32; 4] {
        [
            crate::lighting::exposure(self.ev100),
            if self.working.is_wide() { 1.0 } else { 0.0 },
            self.sun_lux,
            self.sky_lux,
        ]
    }
}
