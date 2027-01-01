//! Which bursts are worth starting. In a large battle far more start than
//! the pool and a frame's spawns hold, and most of them are out of view or
//! smaller than a pixel. Those that are over before the camera could turn to
//! them are not started; when there are still too many, the largest on the
//! screen are.

use crate::effects::{EffectDef, Shape};
use crate::frame::{frustum_planes, mat};
use crate::lights::Light;
use crate::particles::Burst;
use crate::program::bytes_of;
use ae_render_sdk::abi::module::FrameData;
use glam::{Mat4, Vec3, Vec4};
use std::collections::BTreeMap;
use std::collections::btree_map::Entry;

/// What lasts longer than this (s) always starts: the camera may get there.
const SHORT: f32 = 0.6;
/// The least that shows (pixels across).
const LEAST: f32 = 1.5;
/// Of water that a burst throws, the puffs that are drawn where one is small on the
/// screen: the shader's FEWEST, FEW_AT and ALL_AT (`particles_puff.glsl`; pixels, of
/// the radius at its largest).
const FEWEST: f32 = 1.0 / 3.0;
const FEW_AT: [f32; 2] = [10.0, 40.0];
/// The same of its drops, of which there are at least so many (pixels across).
const FEW_DROPS_AT: [f32; 2] = [1.5, 6.0];
const MANY_DROPS: u32 = 16;
/// The most lights bursts have at once: a part of the store
/// ([`crate::lights::MAX_LIGHTS`]), which the units' lights come last in.
pub const MOST_LIGHTS: usize = 2048;

/// The view, as a burst is held against it.
pub struct Seen {
    planes: [Vec4; 6],
    /// A point's depth.
    depth: Vec4,
    /// Pixels a metre is across at a depth of 1 m.
    pixels: f32,
    /// The map's lowest and highest ground: where a burst on it is, only the
    /// GPU knows.
    ground: [f32; 2],
}

impl Seen {
    pub fn new(f: &FrameData) -> Self {
        Self::of(mat(&f.view_proj), f.lod_eye[3], f.ground_range)
    }

    pub fn of(view_proj: Mat4, pixels: f32, ground: [f32; 2]) -> Self {
        Self {
            planes: frustum_planes(view_proj).map(Vec4::from),
            depth: view_proj.row(3),
            pixels,
            ground,
        }
    }

    /// How many pixels across a thing of `size` m at `pos` is at most (`above`:
    /// `pos` is above the ground); `None`: nothing within `reach` m of it is in
    /// view.
    pub fn across(&self, pos: [f32; 3], above: bool, reach: f32, size: f32) -> Option<f32> {
        let [low, high] = if above { self.ground } else { [0.0; 2] };
        let ends = [low, high].map(|y| (Vec3::from(pos) + Vec3::Y * y).extend(1.0));
        let out = |p: &Vec4| ends.iter().all(|e| p.dot(*e) < -reach);
        if self.planes.iter().any(out) {
            return None;
        }
        let near = ends.map(|e| self.depth.dot(e)).into_iter().fold(f32::MAX, f32::min);
        Some(size * self.pixels / (near - reach).max(0.1))
    }

    /// How large `b` is on the screen; `None`: it need not start.
    fn worth(&self, b: &Burst, def: &EffectDef) -> Option<f32> {
        let life = def.max_life();
        // (Nor need a splash: the camera comes to the next.)
        if life > SHORT && !def.flames_thrown {
            return Some(f32::INFINITY);
        }
        let size = def.size[0].max(def.size[1]) * b.scale;
        let fast = def.speed[0].max(def.speed[1]) * b.scale.max(1.0) + Vec3::from(b.vel).length();
        let far = fast * life + 0.5 * def.gravity.abs() * life * life;
        let lit = def.light.map_or(0.0, |l| l.range * b.scale);
        let across = self.across(b.pos, b.ground, (size + far).max(lit), size.max(lit))?;
        (across >= LEAST).then_some(across)
    }

    /// The share of `b`'s particles that need to start: the rest would not be drawn
    /// (`standsFor`), or not be missed.
    pub fn share(&self, b: &Burst, def: &EffectDef) -> f32 {
        let size = def.size[0].max(def.size[1]) * b.scale;
        let across = || self.across(b.pos, b.ground, 0.0, size).unwrap_or(f32::INFINITY);
        let part = |[few, all]: [f32; 2], pixels: f32| {
            let t = ((pixels - few) / (all - few)).clamp(0.0, 1.0);
            FEWEST + (1.0 - FEWEST) * t * t * (3.0 - 2.0 * t)
        };
        if def.flames_thrown {
            // (Up to those that only begin to show.)
            (1.1 * part(FEW_AT, 0.5 * across())).min(1.0)
        } else if def.shape == Shape::Streak && b.count >= MANY_DROPS {
            part(FEW_DROPS_AT, across())
        } else {
            1.0
        }
    }

    /// The bursts of `waiting` that start in this frame, at most `most`. What
    /// lasts and has no place now goes on waiting; the rest goes.
    pub fn first(&self, waiting: &mut Vec<Burst>, effects: &[EffectDef], most: usize) -> Vec<Burst> {
        // (One of an unknown effect is dropped where it would spawn.)
        let worth = |b: &Burst| match effects.get(b.effect as usize) {
            Some(def) => self.worth(b, def),
            None => Some(0.0),
        };
        waiting.retain(|b| worth(b).is_some());
        if waiting.len() <= most {
            return std::mem::take(waiting);
        }
        waiting.sort_by_cached_key(|b| std::cmp::Reverse((worth(b).unwrap_or(0.0) * 16.0) as u64));
        let now = waiting.drain(..most).collect();
        waiting.retain(|b| worth(b) == Some(f32::INFINITY));
        now
    }

    /// The lights in `lights` from `from` on that are kept when there are more
    /// than `most` of them: those that reach farthest on the screen.
    pub fn lights(&self, lights: &mut Vec<Light>, from: usize, most: usize) {
        if lights.len() - from <= most {
            return;
        }
        lights[from..].sort_by_cached_key(|l| {
            let across = self.across(l.position, l.on_ground_flagged(), l.range, l.range);
            std::cmp::Reverse((across.unwrap_or(0.0) * 16.0) as u64)
        });
        lights.truncate(from + most);
    }
}

/// One light of those from `from` on that differ in intensity alone. (A fire's every
/// puff brings a light, all where the fire is; each costs what it lights as much as
/// one of all their intensity.)
pub fn add_up(lights: &mut Vec<Light>, from: usize) {
    let mut firsts = BTreeMap::<Vec<u8>, usize>::new();
    let mut kept = from;
    for i in from..lights.len() {
        let light = lights[i];
        let intensity = light.profile[3];
        let mut alike = light;
        alike.profile[3] = 0.0;
        match firsts.entry(bytes_of(&alike).to_vec()) {
            Entry::Occupied(first) => lights[*first.get()].profile[3] += intensity,
            Entry::Vacant(first) => {
                first.insert(kept);
                lights[kept] = light;
                kept += 1;
            }
        }
    }
    lights.truncate(kept);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::{Catalogue, EffectLight};

    /// From (0, 100, 0) along +x, 1,000 pixels a metre at 1 m.
    fn seen() -> Seen {
        let view = Mat4::look_to_rh(Vec3::Y * 100.0, Vec3::X, Vec3::Y);
        let proj = Mat4::perspective_infinite_reverse_rh(1.0, 1.0, 0.1);
        Seen::of(proj * view, 1000.0, [5.0, 90.0])
    }

    fn kinds() -> Vec<EffectDef> {
        let cat = Catalogue::parse(
            &std::fs::read(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../games/skirmish/content/data/effects.json"
            ))
            .unwrap(),
        )
        .unwrap();
        let of = |life: f32, light: Option<f32>| EffectDef {
            size: [1.0, 0.5],
            life: [life; 2],
            speed: [0.0; 2],
            gravity: 0.0,
            light: light.map(|range| EffectLight {
                color: [1.0; 3],
                intensity: 1.0,
                range,
                size: 1.0,
                height: 0.0,
                life,
                flicker: 0.0,
            }),
            ..cat.kinds[0]
        };
        vec![of(0.3, None), of(2.0, None), of(0.3, Some(30.0))]
    }

    fn at(pos: [f32; 3], effect: u32) -> Burst {
        Burst {
            pos,
            ground: false,
            ground_at: None,
            effect,
            count: 1,
            scale: 1.0,
            seed: 0,
            age: 0.0,
            toward: Default::default(),
            vel: [0.0; 3],
        }
    }

    #[test]
    fn what_no_one_sees_does_not_start_unless_it_lasts() {
        let (seen, kinds) = (seen(), kinds());
        let starts = |b: Burst| seen.first(&mut vec![b], &kinds, 9).len() == 1;
        assert!(starts(at([50.0, 100.0, 0.0], 0)));
        assert!(!starts(at([-50.0, 100.0, 0.0], 0)), "behind");
        assert!(starts(at([-50.0, 100.0, 0.0], 1)), "it lasts");
        assert!(!starts(at([900.0, 100.0, 0.0], 0)), "a pixel");
        assert!(starts(at([600.0, 100.0, 0.0], 0)));
        // Its light is seen before it is.
        assert!(starts(at([-20.0, 100.0, 0.0], 2)) && starts(at([900.0, 100.0, 0.0], 2)));
        // On the ground, which may be anywhere between its lowest and highest.
        let ground = |y: f32| Burst {
            ground: true,
            ..at([100.0, y, 0.0], 0)
        };
        assert!(starts(ground(1.0)));
        assert!(!starts(ground(200.0)), "over the view wherever the ground is");
    }

    #[test]
    fn a_splash_no_one_sees_does_not_start_and_a_far_one_starts_with_fewer() {
        let (seen, mut kinds) = (seen(), kinds());
        kinds[1].flames_thrown = true;
        kinds[2].shape = Shape::Streak;
        let burst = |x: f32, effect: u32| Burst {
            count: 60,
            ..at([x, 100.0, 0.0], effect)
        };
        assert!(seen.first(&mut vec![burst(-50.0, 1)], &kinds, 9).is_empty(), "behind");
        // 100 and 5 pixels of radius; the shader draws a third of the far one's.
        let share = |x: f32, effect: u32| seen.share(&burst(x, effect), &kinds[effect as usize]);
        assert_eq!(share(5.0, 1), 1.0);
        assert!((share(100.0, 1) - 1.1 / 3.0).abs() < 1e-3, "{}", share(100.0, 1));
        // Its drops, 10 pixels and 1 across; of a few none is missing.
        assert_eq!(share(100.0, 2), 1.0);
        assert!((share(900.0, 2) - 1.0 / 3.0).abs() < 1e-3);
        assert_eq!(seen.share(&at([900.0, 100.0, 0.0], 2), &kinds[2]), 1.0);
        // Nothing else has fewer.
        assert_eq!(share(900.0, 0), 1.0);
    }

    #[test]
    fn too_many_start_the_largest_first_and_none_is_late() {
        let (seen, kinds) = (seen(), kinds());
        let far = |k: u32| at([10.0 + k as f32, 100.0, 0.0], 0);
        let mut waiting: Vec<_> = (0..100).rev().map(far).collect();
        waiting.extend([at([0.0; 3], 1), at([1.0; 3], 1)]);
        let now = seen.first(&mut waiting, &kinds, 11);
        assert_eq!(now.iter().filter(|b| b.effect == 1).count(), 2);
        assert!(now.iter().all(|b| b.pos[0] < 19.0) && waiting.is_empty());
        // What lasts waits.
        let mut waiting = vec![at([0.0; 3], 1); 5];
        waiting.push(far(1));
        assert_eq!((seen.first(&mut waiting, &kinds, 3).len(), waiting.len()), (3, 2));
        // They fit: as they came.
        let mut waiting = vec![far(5), far(1), far(3)];
        let order: Vec<_> = seen.first(&mut waiting, &kinds, 3).iter().map(|b| b.pos[0]).collect();
        assert_eq!(order, [15.0, 11.0, 13.0]);
    }

    #[test]
    fn the_lights_that_reach_farthest_on_the_screen_are_kept() {
        let light = |x: f32| Light::point_raw(Vec3::new(x, 100.0, 0.0), [1.0; 3], 1.0, 10.0, 1.0);
        let mut lights = vec![light(-500.0), light(400.0), light(-300.0), light(50.0), light(200.0)];
        seen().lights(&mut lights, 1, 2);
        let at: Vec<_> = lights.iter().map(|l| l.position[0]).collect();
        assert_eq!(at, [-500.0, 50.0, 200.0]);
    }

    #[test]
    fn lights_at_one_place_are_one_of_all_their_intensity() {
        let light = |x: f32, intensity: f32| Light::point_raw(Vec3::new(x, 0.0, 0.0), [1.0; 3], intensity, 10.0, 1.0);
        let mut lights = vec![light(1.0, 1.0), light(1.0, 2.0), light(5.0, 4.0), light(1.0, 8.0)];
        lights.push(light(1.0, 16.0).on_ground(true));
        add_up(&mut lights, 1);
        let got: Vec<_> = lights.iter().map(|l| (l.position[0], l.profile[3])).collect();
        assert_eq!(got, [(1.0, 1.0), (1.0, 10.0), (5.0, 4.0), (1.0, 16.0)]);
    }
}
