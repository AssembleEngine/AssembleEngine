//! The fog of war's looks, and the field they shade by.
//!
//! [`Look::Today`] is the shading straight from the engine's bit planes
//! (`terrain_shading.glsl`'s `visionAt`). The others read the **field**: an
//! RGBA16F image over the map with the signed distances (metres) to the edge
//! of sight, of explored ground and of radar, written each frame by `fog of
//! war` (`vision_field.comp`), two texels a vision cell: the bit planes,
//! blurred. It eases from frame to frame, so an edge that moves by whole
//! cells slides.
//!
//! [`Look::Clouds`] and [`Look::LivingClouds`] draw their bank from a repeating texture of billows, made
//! once (`fog bank bake`, the first frame that shows either).
//!
//! The look is the player's (`fog.look`).

use crate::feed::{Feed, SPECTATOR};
use crate::frame::sun_direction;
use crate::settings::Config;
use ae_render_sdk::abi::commands::Barrier;
use ae_render_sdk::abi::module::{FRAME_STATE_FRESH, FrameData, debug};
use ae_render_sdk::scene::*;
use ae_render_sdk::{spirv, vk};
use std::cell::Cell;

/// Texels a compute group's side.
const GROUP: u32 = 8;
/// Texels a vision cell's side.
const TEXELS_PER_CELL: u32 = 2;
const MAX_SIDE: u32 = 2048;
/// Seconds an edge takes to cover 63% of a jump: sight's and radar's, and
/// explored ground's.
const SIGHT_SECONDS: f32 = 0.14;
const SEEN_SECONDS: f32 = 0.5;
const FILL_SECONDS: f32 = 0.2;
/// The cloud bank's texture (`FOG_BANK_PERIOD` by `FOG_BANK_TEXELS`), and
/// its mips down to 8x8.
const BANK_SIDE: u32 = 1024;
const BANK_MIPS: u32 = 8;
/// Seconds the looks' clock runs before it starts again: a whole number of
/// the bank's repeats at each layer's drift, and of the radar's rings.
const CLOCK_WRAP: f32 = 16_000.0;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum Look {
    /// The bit planes, bilinear.
    Today = 0,
    /// A: a soft edge, plain dimming, radar ground a little lighter.
    Soft = 1,
    /// B: a crisp edge, striped where there is neither sight nor radar, and
    /// radar's outline.
    Tactical = 2,
    /// C: a bank of cloud over ground never seen.
    Clouds = 3,
    /// D: C, its billows slowly swelling and sinking.
    #[default]
    LivingClouds = 4,
}

impl Look {
    pub const ALL: [Self; 5] = [
        Self::Today,
        Self::Soft,
        Self::Tactical,
        Self::Clouds,
        Self::LivingClouds,
    ];

    pub fn key(self) -> &'static str {
        ["today", "a", "b", "c", "d"][self as usize]
    }

    pub fn parse(key: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|l| l.key() == key)
    }
}

thread_local! {
    static LOOK: Cell<Look> = const { Cell::new(Look::LivingClouds) };
}

/// The look in use (`fog.look`).
pub fn choice() -> Look {
    LOOK.get()
}

/// The radius the sim's grid gives a sensor of `radius` (whole cells from
/// the unit's cell), to the outer cells' far side.
pub fn drawn_radius(radius: f32, cell: f32) -> f32 {
    ((radius / cell).floor() + 0.5) * cell
}

/// A step's share of the way after `dt` seconds at `seconds` a 63%.
fn share(dt: f32, seconds: f32) -> f32 {
    1.0 - (-dt.max(0.0) / seconds).exp()
}

pub struct Vision {
    pub field: ImageId,
    /// The cloud bank's billows.
    pub bank: ImageId,
    bank_pipeline: PipelineId,
    /// The bank holds them; it is to make them this frame.
    baked: bool,
    bake: bool,
    planes: BufferId,
    pipeline: PipelineId,
    /// Cells wide, high, cell size, u32 words a row.
    grid: [f32; 4],
    size: (u32, u32),
    /// The field holds last frame's (else the next write starts over).
    live: bool,
    observer: u32,
    push: Option<Push>,
    /// `fog.fill`: radar's fill shows without a radar selected.
    always: bool,
    /// `fog.speed`: how much faster than C's [`Look::LivingClouds`] moves.
    speed: f32,
    /// Seconds their clock is ahead of the speed's: what keeps them as they
    /// are when it changes.
    ahead: f32,
    /// Radar's fill (0..1) and the radar it goes out from.
    fill: f32,
    pulse: [f32; 4],
}

impl Vision {
    pub fn declare<M: 'static>(
        g: &mut Graph<M>,
        c: &Config,
        grid: [f32; 4],
        planes: BufferId,
        get: fn(&mut M) -> &mut Vision,
    ) -> Self {
        LOOK.set(c.fog_look);
        let side = |cells: f32| (cells as u32 * TEXELS_PER_CELL).clamp(1, MAX_SIDE);
        // One texel size both ways.
        let size = (side(grid[0]), side(grid[1]));
        let field = g.image(
            "fog of war",
            ImageSpec::color_2d(
                vk::FORMAT_R16G16B16A16_SFLOAT,
                size.0,
                size.1,
                vk::USAGE_STORAGE | vk::USAGE_SAMPLED,
            ),
            Class::State,
        );
        let pipeline = g.pipeline(&Pipeline::Compute {
            name: "fog of war",
            code: spirv!("vision_field.comp"),
            flags: 0,
            spec: Vec::new(),
        });
        let bank = g.image(
            "fog bank",
            ImageSpec {
                mip_levels: BANK_MIPS,
                ..ImageSpec::color_2d(
                    vk::FORMAT_R8G8_UNORM,
                    BANK_SIDE,
                    BANK_SIDE,
                    vk::USAGE_STORAGE | vk::USAGE_SAMPLED,
                )
            },
            Class::State,
        );
        let bank_pipeline = g.pipeline(&Pipeline::Compute {
            name: "fog bank bake",
            code: spirv!("fog_bank_bake.comp"),
            flags: 0,
            spec: Vec::new(),
        });
        let cs = ShaderStage::Compute;
        g.add_pass(
            Pass::compute("fog bank bake")
                .image_read_write(bank, cs)
                .executes(move |m: &mut M, r| get(m).record_bank(r)),
        );
        g.add_pass(
            Pass::compute("fog of war")
                .image_read_write(field, cs)
                .read(planes, cs)
                .executes(move |m: &mut M, r| get(m).record(r)),
        );
        Self {
            field,
            bank,
            bank_pipeline,
            baked: false,
            bake: false,
            planes,
            pipeline,
            grid,
            size,
            live: false,
            observer: 0,
            push: None,
            always: c.fog_fill,
            speed: c.fog_speed,
            ahead: 0.0,
            fill: 0.0,
            pulse: [0.0; 4],
        }
    }

    /// The player chose other settings, at `now` of the effects' clock.
    pub fn configure(&mut self, c: &Config, now: f32) {
        LOOK.set(c.fog_look);
        self.ahead = (self.ahead + (self.speed - c.fog_speed) * now) % CLOCK_WRAP;
        (self.always, self.speed) = (c.fog_fill, c.fog_speed);
    }

    /// What outlives a redeclaration.
    pub fn carry(&mut self, old: &Self) {
        self.ahead = old.ahead;
    }

    /// The field is this frame's ([`Look::Today`] makes none).
    pub fn live(&self) -> bool {
        self.live
    }

    /// The frame block's `fogLook` and `fogPulse`.
    pub fn uniforms(&self, f: &FrameData) -> [[f32; 4]; 2] {
        // The effects' clock; the clouds' runs faster where they live.
        let clouds = if choice() == Look::LivingClouds {
            f.lod[1] * self.speed + self.ahead
        } else {
            f.lod[1]
        };
        [
            [
                choice() as u32 as f32,
                self.fill,
                f.lod[1] % CLOCK_WRAP,
                clouds.rem_euclid(CLOCK_WRAP),
            ],
            self.pulse,
        ]
    }

    /// This frame's field; `selected`: the units the player picked.
    pub fn update(&mut self, f: &FrameData, feed: Option<&Feed>, selected: impl Fn(u64) -> bool, ix: &Indices<'_>) {
        self.push = None;
        let look = choice();
        self.baked &= f.flags & FRAME_STATE_FRESH == 0;
        self.bake = !self.baked && matches!(look, Look::Clouds | Look::LivingClouds);
        self.baked |= self.bake;
        if look == Look::Today || f.flags & debug::VISION == 0 {
            self.live = false;
            self.fill = 0.0;
            return;
        }
        let cell = self.grid[2];
        let observer = feed.map_or(0, |f| f.observer);
        let sees_all = feed.is_some() && observer == SPECTATOR;
        let fresh = f.flags & FRAME_STATE_FRESH != 0 || !self.live || observer != self.observer;
        (self.live, self.observer) = (true, observer);

        let radar = feed
            .map_or(&[][..], |f| &f.radars)
            .iter()
            .find(|r| self.always || selected(r.entity));
        if let Some(r) = radar {
            self.pulse = [r.pos[0], r.pos[1], drawn_radius(r.radius, cell), 0.0];
        }
        let fill = if radar.is_some() { 1.0 } else { 0.0 };
        self.fill += (fill - self.fill) * share(f.dt, FILL_SECONDS);
        if self.fill < 0.004 {
            self.fill = 0.0;
        }

        let texel = cell / TEXELS_PER_CELL as f32;
        let flags = u32::from(fresh) | u32::from(sees_all) << 1;
        let mut push = Push {
            words: [ix.storage_image(self.field), ix.storage_buffer(self.planes), 0, 0],
            words2: [
                flags,
                share(f.dt, SIGHT_SECONDS).to_bits(),
                share(f.dt, SEEN_SECONDS).to_bits(),
                0,
            ],
            ..Push::default()
        };
        let [w, h, _, stride] = self.grid;
        for (at, word) in [w as u32, h as u32, stride as u32, cell.to_bits(), texel.to_bits()]
            .into_iter()
            .enumerate()
        {
            push.image(at, word);
        }
        self.push = Some(push);
    }

    fn record_bank(&self, r: &mut Recorder<'_>) {
        if !self.bake {
            return;
        }
        r.bind(self.bank_pipeline);
        let sun = sun_direction();
        let sun = [sun.x, sun.z].map(|v| v / sun.x.hypot(sun.z).max(1e-6));
        let mut push = Push {
            words2: [sun[0].to_bits(), sun[1].to_bits(), 0, 0],
            ..Push::default()
        };
        for mip in 0..BANK_MIPS {
            let side = BANK_SIDE >> mip;
            if mip > 0 {
                r.barrier(Barrier::compute());
            }
            push.words = [
                u32::from(mip > 0),
                side,
                r.storage_image_mip(self.bank, mip),
                r.storage_image_mip(self.bank, mip.saturating_sub(1)),
            ];
            r.push(&push);
            r.dispatch(side.div_ceil(GROUP), side.div_ceil(GROUP), 1);
        }
    }

    fn record(&self, r: &mut Recorder<'_>) {
        let Some(push) = &self.push else {
            return;
        };
        r.bind(self.pipeline);
        r.push(push);
        r.dispatch(self.size.0.div_ceil(GROUP), self.size.1.div_ceil(GROUP), 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The drawn radius is the sim's whole cells, to the last one's side.
    #[test]
    fn the_drawn_radius_is_the_grids() {
        assert_eq!(drawn_radius(400.0, 32.0), 400.0);
        assert_eq!(drawn_radius(350.0, 32.0), 336.0);
    }
}
