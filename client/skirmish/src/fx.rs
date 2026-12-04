//! The effects the module starts:
//!
//! * the sim's: the `EffectRow`s Skirmish's stream system (`view_fx` in
//!   `games/skirmish/src/view.rs`) puts in the render world, the effects
//!   of the last ticks whose point the player sees. R carries each for a
//!   few ticks, so a frame that missed streams still finds them; each is
//!   started once, by its tick ([`Fx::start`]). A name of the catalogue
//!   (`effects::EFFECTS`, by [`NAMES`]) is a burst of it; [`EXPLOSION`]
//!   is the composite ([`explode`]);
//! * the client's: the X key's and `--exercise`'s explosions
//!   (`FrameData::shells`, [`shell`]): a land explosion, or over water a
//!   water hit (a column, a splash and a blast in the waves);
//! * the water motion of the rows ([`Fx::motion`], master's): a floating
//!   hull's bow spray, a diving unit's bubbles.
//!
//! What a frame starts ([`Started`]) goes to the particles, the decals and
//! the waves.

use crate::effects::effect;
use crate::feed::{
    ATTR_CLASS, ATTR_PREV_X, ATTR_PREV_Y, ATTR_RADIUS, ATTR_VIEW, ATTR_WATER, ATTR_X, ATTR_Y, Feed, VIEW_SEEN,
};
use crate::particles::{Burst, explosion};
use ae_sdk::abi::name_id;
use ae_sdk::fx::{EffectRow, row};
use glam::Vec2;

/// The catalogue's effects by name (`effects::EFFECTS`' order).
pub const NAMES: [&str; 9] = [
    "flash",
    "fire",
    "sparks",
    "smoke",
    "dust",
    "bubble",
    "splash",
    "bow_spray",
    "water_column",
];
/// The explosion: a flash, fire, sparks and smoke, with a light; on land a
/// scorch mark, on the water a splash and a blast in the waves, under it
/// bubbles. The effect's `count` is unused.
pub const EXPLOSION: &str = "explosion";
/// A blast's crater radius and a scar's size, metres a unit of scale.
pub const BLAST_RADIUS: f32 = 3.5;
/// Ticks between water-motion bursts (master's 0.16 s).
pub const MOTION_TICKS: u64 = 5;

pub use ae_render_sdk::abi::module::SHELL_WATER;

/// What a frame starts.
#[derive(Debug, Default, PartialEq)]
pub struct Started {
    pub bursts: Vec<Burst>,
    /// Scorch marks: where (x, z), the explosion's scale, its seed.
    pub scars: Vec<([f32; 2], f32, u32)>,
    /// Blasts in the waves: where (x, z), the crater radius, the seed.
    pub blasts: Vec<([f32; 2], f32, u32)>,
}

impl Started {
    pub fn clear(&mut self) {
        self.bursts.clear();
        self.scars.clear();
        self.blasts.clear();
    }
}

/// The started ticks and the warnings given.
#[derive(Debug, Default)]
pub struct Fx {
    /// The observer and the newest tick whose effects were started.
    started: Option<(u32, u64)>,
    /// Effect names not in the catalogue, warned about once.
    warned: Vec<u64>,
    /// The tick of the last water motion.
    motion: Option<u64>,
}

impl Fx {
    /// Start the effects of `rows` (R's at `tick` for `observer`) newer
    /// than the last started. A new observer, or a tick before the last
    /// (a new match), starts what R holds. `water`: the map's water level.
    pub fn start(&mut self, tick: u64, observer: u32, rows: &[EffectRow], water: Option<f32>, out: &mut Started) {
        let after = match self.started {
            Some((o, t)) if o == observer && t <= tick => t,
            _ => 0,
        };
        for r in rows.iter().filter(|r| r.tick > after) {
            self.one(r, water, out);
        }
        self.started = Some((observer, tick.max(after)));
    }

    fn one(&mut self, r: &EffectRow, water: Option<f32>, out: &mut Started) {
        // Under the water: at the diver's depth below the surface.
        let submerged = r.depth > 0.0;
        let pos = match submerged {
            true => [r.pos[0], water.unwrap_or(0.0) - r.depth + r.pos[1], r.pos[2]],
            false => r.pos,
        };
        if r.effect == name_id(EXPLOSION) {
            explode(pos, submerged, r.flags & row::WATER != 0, r.scale, r.seed, out);
            return;
        }
        let Some(k) = NAMES.iter().position(|n| name_id(n) == r.effect) else {
            if !self.warned.contains(&r.effect) {
                self.warned.push(r.effect);
                eprintln!(
                    "effect {:#018x} is not one of {}, {EXPLOSION}: skipped",
                    r.effect,
                    NAMES.join(", ")
                );
            }
            return;
        };
        out.bursts.push(Burst {
            pos,
            ground: !submerged,
            effect: k as u32,
            count: r.count,
            scale: r.scale,
            seed: r.seed,
        });
    }

    /// Every [`MOTION_TICKS`] of `feed`'s ticks, the rows the observer
    /// owns or sees that moved: a floating hull (`floats`, by class)
    /// throws spray at its bow, a diving one (its `Dive` depth) bubbles
    /// behind it. Only on a map with water (`water`, its level).
    pub fn motion(&mut self, feed: &Feed, floats: &[bool], water: Option<f32>, out: &mut Started) {
        let Some(level) = water else { return };
        if feed.tick == 0
            || self
                .motion
                .is_some_and(|last| last <= feed.tick && feed.tick - last < MOTION_TICKS)
        {
            return;
        }
        self.motion = Some(feed.tick);
        const MIN_TRAVEL_SQ: f32 = 0.01;
        let c = &feed.columns;
        let f = |attr: usize, row: usize| f32::from_bits(c[attr][row]);
        for r in 0..feed.len() {
            if c[ATTR_VIEW][r] > VIEW_SEEN {
                continue;
            }
            let p = Vec2::new(f(ATTR_X, r), f(ATTR_Y, r));
            let travel = p - Vec2::new(f(ATTR_PREV_X, r), f(ATTR_PREV_Y, r));
            if travel.length_squared() <= MIN_TRAVEL_SQ {
                continue;
            }
            let depth = f(ATTR_WATER, r);
            let floats = floats.get(c[ATTR_CLASS][r] as usize).copied().unwrap_or(false);
            let radius = f(ATTR_RADIUS, r).clamp(1.0, 12.0);
            let bow = travel.normalize() * radius;
            let (at, y, kind, ground) = if depth > 0.0 {
                (p - bow * 0.75, level - depth, effect::BUBBLE, false)
            } else if floats {
                (p + bow * 0.7, 0.65, effect::BOW_SPRAY, true)
            } else {
                continue;
            };
            out.bursts.push(Burst {
                pos: [at.x, y, at.y],
                ground,
                effect: kind,
                count: 3,
                scale: (radius / 3.0).clamp(0.7, 1.8),
                seed: feed.tick as u32 ^ at.x.to_bits().rotate_left(13) ^ at.y.to_bits(),
            });
        }
    }
}

/// An explosion of size `scale` at `pos` (on the ground: `pos.y` above
/// it, or above the water's surface where that is higher; `submerged`:
/// world height): the fireball, and on land (`!water`) a scorch mark, on
/// the water a splash and a blast in the waves, under it bubbles.
pub fn explode(pos: [f32; 3], submerged: bool, water: bool, scale: f32, seed: u32, out: &mut Started) {
    out.bursts.extend(explosion(pos, !submerged, scale, seed));
    let n = (12.0 * scale.clamp(0.5, 4.0)) as u32;
    let splash = |effect, y, ground| Burst {
        pos: [pos[0], y, pos[2]],
        ground,
        effect,
        count: n,
        scale,
        seed: seed ^ 0x2dc8_ee67,
    };
    if submerged {
        out.bursts.push(splash(effect::BUBBLE, pos[1], false));
    } else if water {
        out.bursts.push(splash(effect::SPLASH, 0.7, true));
        out.blasts.push(([pos[0], pos[2]], BLAST_RADIUS * scale, seed));
    } else {
        out.scars.push(([pos[0], pos[2]], scale, seed));
    }
}

/// A shell landing at `at` (x, z) with `scale` and `seed`: a land
/// explosion, or over `water` (master's `hit_water`) no fireball and no
/// mark but a column of spray, a splash and a blast in the waves.
pub fn shell(at: [f32; 2], scale: f32, seed: u32, water: bool, out: &mut Started) {
    if !water {
        explode([at[0], 1.0, at[1]], false, false, scale, seed, out);
        return;
    }
    let n = |base: f32| (base * scale.clamp(0.5, 4.0)).round() as u32;
    out.bursts.push(Burst {
        pos: [at[0], 0.5, at[1]],
        ground: true,
        effect: effect::WATER_COLUMN,
        count: n(36.0),
        scale,
        seed,
    });
    out.bursts.push(Burst {
        pos: [at[0], 0.7, at[1]],
        ground: true,
        effect: effect::SPLASH,
        count: n(24.0),
        scale,
        seed: seed ^ 0x2dc8_ee67,
    });
    out.blasts.push((at, BLAST_RADIUS * scale, seed));
}

/// The frame's shells (`FrameData::shells`): x, z, scale as `f32` bits
/// (scale 0: none), then the seed, its top bit [`SHELL_WATER`].
pub fn shells(words: &[[u32; 4]], out: &mut Started) {
    for w in words {
        let scale = f32::from_bits(w[2]);
        if scale > 0.0 {
            let at = [f32::from_bits(w[0]), f32::from_bits(w[1])];
            shell(at, scale, w[3] & !SHELL_WATER, w[3] & SHELL_WATER != 0, out);
        }
    }
}

/// The effect rows of R as the last [`ae_render_sdk::world::acquire`]
/// left it (on the engine only).
pub fn read() -> Vec<EffectRow> {
    use ae_render_sdk::world::Query;
    use ae_sdk::Component;
    let mut rows = Vec::new();
    for chunk in Query::new(&[EffectRow::ID]).chunks() {
        // SAFETY: the column holds `EffectRow`s (the sim's layout).
        rows.extend_from_slice(unsafe { chunk.column::<EffectRow>(0) });
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::*;
    use ae_sdk::Entity;

    fn row(tick: u64, name: &str, flags: u32, depth: f32) -> EffectRow {
        EffectRow {
            entity: Entity(7),
            tick,
            effect: name_id(name),
            pos: [10.0, 2.0, 20.0],
            dir: [1.0, 0.0, 0.0],
            count: 5,
            scale: 1.0,
            seed: tick as u32,
            depth,
            flags,
            bone: 3,
        }
    }

    #[test]
    fn each_effect_starts_once_by_its_tick() {
        let mut fx = Fx::default();
        let mut out = Started::default();
        // R carries a few ticks: the first frame starts them all.
        fx.start(
            11,
            0,
            &[row(10, "flash", 0, 0.0), row(11, "fire", 0, 0.0)],
            None,
            &mut out,
        );
        assert_eq!(out.bursts.len(), 2);
        let b = out.bursts[1];
        assert_eq!(
            (b.effect, b.count, b.pos, b.ground, b.seed),
            (effect::FIRE, 5, [10.0, 2.0, 20.0], true, 11)
        );
        // The next frame's R repeats tick 11 and brings 12 and 13 (a frame
        // missed a stream): only those start.
        out.clear();
        let r = [
            row(11, "fire", 0, 0.0),
            row(12, "smoke", 0, 0.0),
            row(13, "sparks", 0, 0.0),
        ];
        fx.start(13, 0, &r, None, &mut out);
        let effects: Vec<u32> = out.bursts.iter().map(|b| b.effect).collect();
        assert_eq!(effects, [effect::SMOKE, effect::SPARKS]);
        // The same frame again starts nothing.
        out.clear();
        fx.start(13, 0, &r, None, &mut out);
        assert!(out.bursts.is_empty());
        // Another observer's R starts what it holds.
        fx.start(13, 1, &r, None, &mut out);
        assert_eq!(out.bursts.len(), 3);
        // An unknown name is skipped.
        out.clear();
        fx.start(14, 1, &[row(14, "confetti", 0, 0.0)], None, &mut out);
        assert_eq!(out, Started::default());
    }

    #[test]
    fn an_explosion_scars_the_land_and_blasts_the_water() {
        let mut fx = Fx::default();
        let mut out = Started::default();
        fx.start(1, 0, &[row(1, EXPLOSION, 0, 0.0)], Some(5.0), &mut out);
        let effects: Vec<u32> = out.bursts.iter().map(|b| b.effect).collect();
        assert_eq!(effects, [effect::FLASH, effect::FIRE, effect::SPARKS, effect::SMOKE]);
        assert_eq!(out.scars, [([10.0, 20.0], 1.0, 1)]);
        assert!(out.blasts.is_empty());
        // Over water: a splash and a blast, no mark.
        out.clear();
        fx.start(2, 0, &[row(2, EXPLOSION, row::WATER, 0.0)], Some(5.0), &mut out);
        assert_eq!(out.bursts.len(), 5);
        assert_eq!(out.bursts[4].effect, effect::SPLASH);
        assert!(out.scars.is_empty());
        assert_eq!(out.blasts, [([10.0, 20.0], BLAST_RADIUS, 2)]);
        // Under it: at the diver's depth, bubbles, neither.
        out.clear();
        fx.start(3, 0, &[row(3, EXPLOSION, row::WATER, 4.0)], Some(5.0), &mut out);
        assert!(out.bursts.iter().all(|b| !b.ground && b.pos[1] == 5.0 - 4.0 + 2.0));
        assert_eq!(out.bursts[4].effect, effect::BUBBLE);
        assert!(out.scars.is_empty() && out.blasts.is_empty());
    }

    #[test]
    fn a_shell_over_water_throws_a_column_and_no_fireball() {
        let mut out = Started::default();
        let words = [
            [1.0f32.to_bits(), 2.0f32.to_bits(), 1.0f32.to_bits(), 9 | SHELL_WATER],
            [3.0f32.to_bits(), 4.0f32.to_bits(), 2.0f32.to_bits(), 8],
            [0; 4],
        ];
        shells(&words, &mut out);
        assert_eq!(out.bursts[0].effect, effect::WATER_COLUMN);
        assert_eq!(out.bursts[1].effect, effect::SPLASH);
        assert_eq!(out.blasts, [([1.0, 2.0], BLAST_RADIUS, 9)]);
        assert_eq!(out.bursts.len(), 2 + 4, "the land shell's explosion");
        assert_eq!(out.scars, [([3.0, 4.0], 2.0, 8)]);
    }

    #[test]
    fn floating_hulls_spray_and_divers_bubble() {
        use crate::feed::{ATTRIBUTE_COUNT, Shown};
        let mut feed = Feed::default();
        feed.tick = 10;
        // Three moving rows (a hull of class 1, a diver, a walker) and a
        // still hull.
        let rows: [([f32; 2], [f32; 2], u32, f32); 4] = [
            ([10.0, 0.0], [9.0, 0.0], 1, 0.0),
            ([20.0, 0.0], [19.0, 0.0], 0, 3.0),
            ([30.0, 0.0], [29.0, 0.0], 0, 0.0),
            ([40.0, 0.0], [40.0, 0.0], 1, 0.0),
        ];
        for (k, (pos, prev, class, depth)) in rows.into_iter().enumerate() {
            let mut words = [0u32; ATTRIBUTE_COUNT];
            words[ATTR_X] = pos[0].to_bits();
            words[ATTR_Y] = pos[1].to_bits();
            words[ATTR_PREV_X] = prev[0].to_bits();
            words[ATTR_PREV_Y] = prev[1].to_bits();
            words[ATTR_RADIUS] = 4.0f32.to_bits();
            words[ATTR_CLASS] = class;
            words[ATTR_WATER] = depth.to_bits();
            for (c, w) in feed.columns.iter_mut().zip(words) {
                c.push(w);
            }
            feed.entities.push(k as u64 + 1);
            feed.shown.push(Shown::Own);
        }
        let mut fx = Fx::default();
        let mut out = Started::default();
        fx.motion(&feed, &[false, true], Some(0.0), &mut out);
        let kinds: Vec<(u32, bool)> = out.bursts.iter().map(|b| (b.effect, b.ground)).collect();
        assert_eq!(kinds, [(effect::BOW_SPRAY, true), (effect::BUBBLE, false)]);
        assert!(out.bursts[0].pos[0] > 10.0, "spray at the bow");
        assert!(
            out.bursts[1].pos[0] < 20.0 && out.bursts[1].pos[1] == -3.0,
            "bubbles behind, at depth"
        );
        // Not again until MOTION_TICKS later; never on a dry map.
        out.clear();
        feed.tick = 12;
        fx.motion(&feed, &[false, true], Some(0.0), &mut out);
        assert!(out.bursts.is_empty());
        feed.tick = 15;
        fx.motion(&feed, &[false, true], None, &mut out);
        assert!(out.bursts.is_empty());
        fx.motion(&feed, &[false, true], Some(0.0), &mut out);
        assert_eq!(out.bursts.len(), 2);
    }
}
