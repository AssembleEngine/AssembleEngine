//! What burns behind an aircraft's engines: a plume of plasma at each nozzle of
//! a model that has an engine in the catalogue (its `engines`), drawn as the
//! bolts are (`bolts.frag`), its head in the nozzle and its tail behind.
//!
//! It is as long and as bright as the engine runs hard, which the sim does not
//! say: the feed finds it again from how the aircraft flew in the tick
//! (`Airframe::burn`). A plume follows it with a short delay, so it neither
//! flickers nor jumps with the pilot's every correction. One that is shot down has
//! no engine any more: it burns (`air_script.rs`), its nozzles are dark.

use crate::beams::{Ribbon, WIDTH};
use crate::effects::Catalogue;
use crate::feed::{ATTR_CLASS, ATTR_RADIUS, Feed};
use crate::fx;
use crate::seen::Seen;
use glam::Vec3;

/// Seconds a plume is behind its engine.
const FOLLOWS: f32 = 0.15;
/// A plume fades as its aircraft gets this small on the screen (pixels across), or
/// gives way to its icon, and is there whole at [`WHOLE`] times that.
const LEAST: f32 = 3.0;
const WHOLE: f32 = 1.6;

/// The engines that run, as the last frame drew them.
#[derive(Default)]
pub struct Engines {
    /// By entity: how hard each runs, of its most.
    burns: Vec<(u64, f32)>,
    /// The effects' clock then.
    drawn: f32,
}

impl Engines {
    /// The plumes of the aircraft in `feed` at `alpha` and the effects' clock
    /// `now`, into `out`. `icons`: the pixels across under which a unit of each
    /// class is only its icon.
    pub fn draw(
        &mut self,
        cat: &Catalogue,
        feed: &Feed,
        (alpha, now): (f32, f32),
        seen: &Seen,
        icons: &[f32],
        out: &mut Vec<Ribbon>,
    ) {
        let dt = (now - self.drawn).max(0.0);
        self.drawn = now;
        let follows = 1.0 - (-dt / FOLLOWS).exp();
        let was = std::mem::take(&mut self.burns);
        for flier in &feed.fliers {
            let Some(engine) = cat.engines.iter().find(|e| e.model == flier.model) else {
                continue;
            };
            let (row, id) = (flier.row as usize, feed.entities[flier.row as usize]);
            let burn = match was.binary_search_by_key(&id, |b| b.0) {
                Ok(k) => was[k].1 + (flier.burn - was[k].1) * follows,
                Err(_) => flier.burn,
            };
            // (The fliers ascend by entity, as the feed's rows do.)
            self.burns.push((id, burn));
            let Some((middle, rot)) = fx::flier_at(feed, id, alpha) else {
                continue;
            };
            let of = |attr: usize| feed.columns[attr][row];
            let radius = f32::from_bits(of(ATTR_RADIUS));
            let between = |[idle, most]: [f32; 2]| idle + (most - idle) * burn;
            let long = between(engine.length);
            let back = (engine.nozzles.iter()).map(|n| Vec3::from(n.at).length() + n.radius * long);
            let reach = radius * back.fold(1.0, f32::max);
            let Some(across) = seen.across(middle.into(), false, reach, 2.0 * radius) else {
                continue;
            };
            let least = icons.get(of(ATTR_CLASS) as usize).map_or(LEAST, |px| px.max(LEAST));
            let there = ((across / least - 1.0) / (WHOLE - 1.0)).clamp(0.0, 1.0);
            if there <= 0.0 {
                continue;
            }
            let nose = rot * Vec3::X;
            for (k, n) in engine.nozzles.iter().enumerate() {
                let to = middle + rot * (Vec3::from(n.at) * radius);
                let length = long * n.radius * radius;
                let from = to - nose * length;
                let seed = (id as u32 ^ (id >> 32) as u32 ^ (k as u32) << 24).wrapping_mul(0x9E37_79B9);
                let wide = n.radius * radius / WIDTH;
                let bright = between(engine.bright) * there;
                let ribbon = Ribbon::new(from.into(), to.into(), bright, wide, engine.color);
                out.push(ribbon.plasma(engine.plasma, seed, now, length, 0.0, length));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::feed::tests::aircraft;
    use ae_sdk::abi::name_id;
    use ae_skirmish_components::air::G;
    use ae_skirmish_components::{Airframe, Aloft, airframe};
    use glam::{Mat4, Quat};

    /// A camera `far` metres south of where the aircraft fly, looking north.
    fn seen(far: f32) -> Seen {
        let eye = Vec3::new(0.0, 70.0, far);
        let view = Mat4::look_to_rh(eye, Vec3::NEG_Z, Vec3::Y);
        let project = Mat4::perspective_infinite_reverse_rh(1.0, 1.0, 0.1);
        Seen::of(project * view, 500.0, [0.0; 2])
    }

    fn drawn(e: &mut Engines, feed: &Feed, now: f32, far: f32, icons: &[f32]) -> Vec<Ribbon> {
        let mut out = Vec::new();
        e.draw(crate::fx::tests::cat(), feed, (1.0, now), &seen(far), icons, &mut out);
        out
    }

    #[test]
    fn a_plume_leaves_each_nozzle_of_a_jet_and_turns_with_it() {
        let cat = crate::fx::tests::cat();
        let engine = cat.engines.iter().find(|e| e.model == name_id("jet")).unwrap();
        // Its nose along +z, rolled right wing down.
        let rot = Quat::from_rotation_y(-std::f32::consts::FRAC_PI_2) * Quat::from_rotation_x(1.0);
        let feed = aircraft("jet", Some(1.0), rot.to_array());
        let out = drawn(&mut Engines::default(), &feed, 1.0, 60.0, &[]);
        assert_eq!(out.len(), engine.nozzles.len());
        for (r, n) in out.iter().zip(&engine.nozzles) {
            let (from, to) = (Vec3::from_slice(&r.from), Vec3::from_slice(&r.to));
            let at = Vec3::new(0.0, 70.0, 0.0) + rot * (Vec3::from(n.at) * 5.0);
            assert!((to - at).length() < 1e-3, "{to} is not {at}");
            let back = (from - to) / (n.radius * 5.0 * engine.length[1]);
            assert!((back - Vec3::NEG_Z).length() < 1e-3, "{back}");
        }
    }

    #[test]
    fn a_plume_follows_its_engine() {
        let long = |r: &[Ribbon]| r[0].flight[1];
        let level = Quat::IDENTITY.to_array();
        let [idle, full] = [0.0, 1.0].map(|b| aircraft("gunship", Some(b), level));
        let mut e = Engines::default();
        let short = long(&drawn(&mut e, &idle, 1.0, 60.0, &[]));
        let first = long(&drawn(&mut e, &full, 1.05, 60.0, &[]));
        let last = long(&drawn(&mut e, &full, 3.0, 60.0, &[]));
        assert!(short < first && first < 0.7 * last, "{short} {first} {last}");
        // Another that stands still in time changes nothing.
        assert_eq!(long(&drawn(&mut e, &idle, 3.0, 60.0, &[])), last);
    }

    #[test]
    fn only_engines_that_run_and_show_have_plumes() {
        let level = Quat::IDENTITY.to_array();
        let count = |model: &str, burn, far, icons: &[f32]| {
            drawn(&mut Engines::default(), &aircraft(model, burn, level), 1.0, far, icons).len()
        };
        for beast in ["dragon", "drake", "imp", "drone"] {
            assert_eq!(count(beast, Some(1.0), 60.0, &[]), 0, "{beast}");
        }
        assert_eq!(count("jet", None, 60.0, &[]), 0, "it falls");
        assert!(count("jet", Some(1.0), 60.0, &[]) > 0);
        // 10 m across are 5 pixels at 1,000 m: its icon's turn, or not.
        assert_eq!(count("jet", Some(1.0), 1000.0, &[6.0; 4]), 0);
        assert!(count("jet", Some(1.0), 1000.0, &[]) > 0);
        assert_eq!(count("jet", Some(1.0), -60.0, &[]), 0, "behind the camera");
    }

    const H: f32 = 1.0 / 30.0;

    fn aloft(vel: Vec3, pull: f32) -> Aloft {
        Aloft {
            vel: vel.to_array(),
            height: 70.0,
            pull,
            ..Aloft::default()
        }
    }

    /// The jet of `units.json`.
    const JET: Airframe = Airframe {
        kind: airframe::JET,
        cruise: 85.0,
        top: 110.0,
        altitude: 70.0,
        thrust: 22.0,
        stall: 32.0,
        load: 9.0,
        roll: 4.6,
        climb: 0.0,
        cone_0: 35.0,
        cone_1: 6.0,
        cone_2: 180.0,
    };

    /// A step of the sim's flight (`air.rs`, `push`) with the engine at `burn`,
    /// and the burn found from it again.
    #[test]
    fn a_jet_s_burn_is_what_its_engine_gave() {
        for (dir, pull) in [(Vec3::X, 1.0), (Vec3::new(0.8, 0.6, 0.0), 1.0), (Vec3::Z, 7.0)] {
            for burn in [0.0, 0.4, 1.0] {
                let vel = dir * 85.0;
                let up = (Vec3::Y - dir * dir.y).normalize();
                let along = burn * JET.thrust - JET.drag(85.0, pull);
                let force = up * (pull * G) + dir * along - Vec3::Y * G;
                let (was, now) = (aloft(vel, 0.0), aloft(vel + force * H, pull));
                let found = JET.burn(&was, &now, dir.to_array(), H);
                assert!((found - burn).abs() < 0.01, "{dir} {pull} {burn}: {found}");
            }
        }
    }

    #[test]
    fn a_gunship_s_burn_is_what_drives_it_ahead() {
        let ship = Airframe {
            kind: airframe::GUNSHIP,
            thrust: 9.0,
            ..JET
        };
        let burn = |was: Vec3, now: Vec3| ship.burn(&aloft(was, 1.0), &aloft(now, 1.0), [0.9, -0.43, 0.0], H);
        assert_eq!(burn(Vec3::ZERO, Vec3::ZERO), 0.0, "it hovers");
        let cruise = burn(Vec3::X * 32.0, Vec3::X * 32.0);
        assert!((0.3..0.6).contains(&cruise), "{cruise}");
        assert!(burn(Vec3::X * 20.0, Vec3::X * (20.0 + 7.0 * H)) > 0.95);
        assert_eq!(burn(Vec3::X * -20.0, Vec3::X * -20.0), 0.0, "it backs off");
        // Made this tick: no jump from standing still.
        let new = ship.burn(&Aloft::default(), &aloft(Vec3::X * 32.0, 1.0), [1.0, 0.0, 0.0], H);
        assert!((new - cruise).abs() < 1e-4);
    }
}
