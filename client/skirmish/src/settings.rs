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

/// The main view's depth prepass (`prepass`: 0 off, 1 depth, 2 depth
/// and visibility, the default).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Prepass {
    /// The terrain's draw clears the depth and every opaque draw writes it.
    Off,
    /// The opaque surfaces' depth first; their shading then tests EQUAL and
    /// writes none.
    Depth,
    /// The same, and the prepass writes each pixel's surface into the
    /// `visibility` image (`visibility.glsl`).
    Visibility,
}

impl Prepass {
    pub fn on(self) -> bool {
        self != Prepass::Off
    }

    /// The prepass's depth state, and the shading's after it (EQUAL, no
    /// write), else the shading's own (GREATER_OR_EQUAL, written).
    pub fn depth(self, prepass: bool) -> ae_render_sdk::abi::table::DepthTarget {
        use ae_render_sdk::abi::table::vk as tvk;
        let shading_after = self.on() && !prepass;
        ae_render_sdk::abi::table::DepthTarget {
            format: crate::terrain::DEPTH_FORMAT,
            test: true,
            write: !shading_after,
            compare: if shading_after {
                tvk::COMPARE_EQUAL
            } else {
                tvk::COMPARE_GREATER_OR_EQUAL
            },
        }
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
    pub prepass: Prepass,
    /// The prepass records its draws (`prepass.draws`, default 1). 0 keeps
    /// the pass and its clears but draws nothing: a test's proof that the
    /// shading after it reads its depth (nothing passes EQUAL).
    pub prepass_draws: bool,
    pub units: bool,
    pub water: bool,
    pub shadows: bool,
    /// The sun's angular diameter in degrees (`sun.angle`, the engine's:
    /// the hills' penumbrae are computed with it); 0 is a point sun.
    pub sun_angle: f32,
    pub particles: bool,
    /// The decals are drawn (`decals=CAPACITY`, with the engine's atlas),
    /// and their relief (`decals.*`; master's defaults when unset).
    pub decals: bool,
    pub relief: crate::decals::ReliefSettings,
    /// The tone: the scene's EV100, the sun's lux, the bloom's strength,
    /// auto-exposure.
    pub ev100: f32,
    pub sun_lux: f32,
    pub bloom: f32,
    pub auto_exposure: bool,
    /// The fog of war's grid as the shaders read it (cells wide, high,
    /// cell size, u32 words per row): the engine gives `engine.vision`.
    pub vision: Option<[f32; 4]>,
    pub tiers: crate::water::Tiers,
    /// The reflection's divisor (2: half resolution).
    pub reflection_scale: u32,
    pub water_params: crate::params::WaterParams,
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
            prepass: match env.setting_or("prepass", 2u8) {
                0 => Prepass::Off,
                1 => Prepass::Depth,
                _ => {
                    // A model's draw record has 14 bits of the visibility
                    // buffer's y and its triangle 18 (`visibility.glsl`).
                    let commands = env.setting_or("models.commands", 0u32);
                    assert!(
                        commands <= 1 << 14,
                        "{commands} model commands: the visibility buffer names 16384"
                    );
                    let triangles = env.setting_or("models.indices", 0u64) / 3;
                    assert!(
                        triangles <= 1 << 18,
                        "{triangles} model triangles: the visibility buffer names 262144"
                    );
                    Prepass::Visibility
                }
            },
            prepass_draws: env.setting_or("prepass.draws", 1u8) != 0,
            units: env.has(m::DECLARE_UNITS),
            water: env.has(m::DECLARE_WATER) && ground.water_level.is_some(),
            shadows: env.has(m::DECLARE_SHADOWS) && env.has(m::DECLARE_UNITS),
            sun_angle: env.setting_or("sun.angle", 0.0),
            particles: env.has(m::DECLARE_PARTICLES),
            decals: env.setting_or("decals", 0u32) > 0,
            relief: crate::decals::ReliefSettings::new(env),
            ev100: env.setting_or("tone.ev100", crate::lighting::DEFAULT_EV100),
            sun_lux: env.setting_or("tone.sun", crate::lighting::SUN_ILLUMINANCE),
            bloom: env.setting_or("tone.bloom", crate::post::BLOOM_STRENGTH),
            auto_exposure: env.setting_or("tone.auto", 0u8) != 0,
            tiers: crate::water::Tiers {
                reflect: env.has(m::DECLARE_WATER_REFLECT),
                refract: env.has(m::DECLARE_WATER_REFRACT),
                waves: env.has(m::DECLARE_WATER_WAVES),
                volume: env.has(m::DECLARE_WATER_VOLUME),
            },
            reflection_scale: env.setting_or("water.reflection_scale", 2),
            water_params: crate::params::WaterParams::new(env),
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
            crate::lighting::SKY_ILLUMINANCE,
        ]
    }
}
