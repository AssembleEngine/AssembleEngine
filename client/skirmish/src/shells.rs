//! The shots in flight as the player sees them, by what their gun's effect
//! says of them (`flies`): a solid model (the catalogue's `shots`), with a
//! burning plume and a lingering trail where it has an exhaust; a bolt; or a
//! streak of particles where it says nothing.
//!
//! A model is a glTF made into `models/shots/<name>.aemodel`, a class of its own
//! that is drawn as the units and the props are (`props.rs`, `loadShot` in
//! `units_common.glsl`): [`Shells::models`] says where each is. Without it, a
//! shot is drawn as a rocket that a shader has (`rockets.vert`).
//!
//! The render world has a `ShotMotion` row (and its `.prev`) for every shot
//! the observer sees (the sim's `view_shots`). A frame draws the time
//! `tick - 1 + alpha`, `.prev` at 0 and the row at 1, as it draws units. The
//! streak's particles are born at fixed moments of that time
//! ([`PER_TICK`]), not once a frame, so it looks the same at any frame rate.

use crate::beams::Ribbon;
use crate::effects::{Catalogue, Exhaust, Flies, ShotModel};
use crate::particles::Burst;
use ae_sdk::Component;
use ae_sdk::shots::ShotMotion;
use ae_skirmish_components::ShotLook;
use glam::Vec3;

/// Particles a tick of flight: at 100 m/s one every 0.55 m, so they overlap
/// into a streak.
pub const PER_TICK: f64 = 6.0;
/// The most bursts a frame: past it the oldest moments go without, then the
/// last shells (the particles' queue takes 1,024 records a frame in all and
/// would fall behind).
pub const MOST: usize = 512;
/// The most ticks a frame looks back over (a stall is not made up for).
const BACK: f64 = 3.0;

#[derive(Clone, Copy)]
pub struct Trails {
    shell: u32,
}

impl Trails {
    pub fn load(cat: &Catalogue) -> Option<Self> {
        Some(Self {
            shell: cat.kind("shell")?,
        })
    }
}

/// A shot: its entity, where it was a tick ago and where it is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shell {
    pub entity: u64,
    pub prev: [f32; 3],
    pub pos: [f32; 3],
    pub looks: Looks,
    /// The tick it was first seen at.
    pub born: u32,
}

/// What a shot looks like. Previous and current velocity turn it, even on the
/// first tick.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Looks {
    Streak,
    /// That one of the catalogue's `shots`.
    Model(u32, [Vec3; 2]),
    /// The bolt of an effect of the catalogue.
    Bolt(u32, [Vec3; 2]),
}

/// Which way a shot flies at `a` between the two velocities.
fn way([prev, now]: [Vec3; 2], a: f32) -> Vec3 {
    (prev.lerp(now, a).try_normalize())
        .or_else(|| now.try_normalize())
        .unwrap_or(Vec3::Y)
}

impl Shell {
    fn id(&self) -> u32 {
        self.entity as u32 ^ (self.entity >> 32) as u32
    }

    fn tip(&self, a: f32) -> Vec3 {
        Vec3::from(self.prev).lerp(self.pos.into(), a)
    }

    /// The model it is, if it is one: which way it flies, and where its tail is.
    fn model<'a>(&self, cat: &'a Catalogue, a: f32) -> Option<(&'a ShotModel, Vec3, Vec3)> {
        let Looks::Model(of, vel) = self.looks else { return None };
        let (model, way) = (cat.shots.get(of as usize)?, way(vel, a));
        Some((model, way, self.tip(a) - way * model.length))
    }
}

/// A shot as `loadShot` (`units_common.glsl`) reads it: `model`, of class
/// `class`, with its nose at `tip`, flying `way`.
fn row(model: &ShotModel, class: u32, tip: Vec3, way: Vec3) -> [f32; 8] {
    let at = tip - way * model.nose;
    [at.x, at.y, at.z, model.scale, way.x, way.y, way.z, class as f32]
}

/// `n` of each shot that has a model, hanging in the air about `focus`, each its
/// own way (the `shots.show` setting).
pub fn hang(n: u32, cat: &Catalogue, class: impl Fn(u64) -> Option<u32>, focus: Vec3) -> Vec<[f32; 8]> {
    let shots: Vec<_> = (cat.shots.iter()).filter_map(|s| Some((s, class(s.model)?))).collect();
    let mut out = Vec::new();
    for (z, (model, class)) in shots.iter().enumerate() {
        for k in 0..n {
            let (turn, climb) = (0.9 * k as f32, 0.5 * (1.7 * k as f32).sin());
            let way = Vec3::new(turn.cos() * climb.cos(), climb.sin(), turn.sin() * climb.cos());
            let place = Vec3::new(k as f32 - 0.5 * (n - 1) as f32, 0.0, z as f32) * 1.3 * model.length;
            out.push(row(
                model,
                *class,
                focus + Vec3::Y * 4.0 + place + way * 0.5 * model.length,
                way,
            ));
        }
    }
    out
}

/// The shots of the last frame the sim streamed, and the time drawn to.
#[derive(Default)]
pub struct Shells {
    rows: Vec<Shell>,
    /// Ticks; `None`: nothing drawn yet for this observer.
    drawn: Option<(u32, f64)>,
}

/// The shots in the render world, ascending by entity.
pub fn read() -> Vec<Shell> {
    use ae_render_sdk::world::Query;
    let (motion, motion_prev) = crate::feed::ids::<ShotMotion>();
    let mut rows = Vec::new();
    let cat = crate::fx::catalogue();
    for chunk in Query::new(&[motion, motion_prev, ShotLook::ID]).chunks() {
        // SAFETY: the columns hold these components (the sim's layouts).
        let (now, prev) = unsafe { (chunk.column::<ShotMotion>(0), chunk.column::<ShotMotion>(1)) };
        // SAFETY: column 2 is ShotLook in the query above.
        let looks = unsafe { chunk.column::<ShotLook>(2) };
        for (k, &entity) in chunk.entities().iter().enumerate() {
            let (vel, launch) = ([prev[k].vel.into(), now[k].vel.into()], looks[k].launch);
            let flies = cat.effects.get(launch as usize).and_then(|e| e.flies);
            rows.push(Shell {
                entity,
                prev: prev[k].pos,
                pos: now[k].pos,
                looks: match flies {
                    Some(Flies::Model(of)) => Looks::Model(of, vel),
                    Some(Flies::Bolt(of)) => Looks::Bolt(of, vel),
                    None => Looks::Streak,
                },
                born: 0,
            });
        }
    }
    rows.sort_unstable_by_key(|r| r.entity);
    rows
}

impl Shells {
    /// The rows of a frame the sim streamed at `tick`.
    pub fn set(&mut self, mut rows: Vec<Shell>, tick: u32) {
        for r in &mut rows {
            let known = self.rows.binary_search_by_key(&r.entity, |s| s.entity);
            r.born = known.map_or(tick, |k| self.rows[k].born);
        }
        self.rows = rows;
    }

    /// The shots at `tick - 1 + alpha`: the rows of those that are models, of the
    /// classes `class` says (by the model's name), and into `out` the bolts, the
    /// light of the models' exhausts and the models it has no class for.
    pub fn models(
        &self,
        cat: &Catalogue,
        class: impl Fn(u64) -> Option<u32>,
        (tick, alpha): (u64, f32),
        ticks_per_second: f32,
        out: &mut Vec<Ribbon>,
    ) -> Vec<[f32; 8]> {
        let mut rows = Vec::new();
        for s in &self.rows {
            let tip = s.tip(alpha);
            match s.looks {
                Looks::Streak => {}
                Looks::Model(of, _) => {
                    let Some((model, way, tail)) = s.model(cat, alpha) else {
                        continue;
                    };
                    let color = model.exhaust.map_or([0.0; 3], |e| e.color);
                    let lit = Ribbon::new(tail.into(), tip.into(), 1.0, 1.0, color).rocket(of);
                    match class(model.model) {
                        Some(class) => {
                            rows.push(row(model, class, tip, way));
                            if model.exhaust.is_some() {
                                out.push(lit.unseen());
                            }
                        }
                        None => out.push(lit),
                    }
                }
                Looks::Bolt(of, vel) => {
                    let bolt = cat.effects.get(of as usize).and_then(|e| e.bolt_line());
                    let Some((line, length, plasma)) = bolt else { continue };
                    let age = ((tick as u32).saturating_sub(s.born) as f32 + alpha) / ticks_per_second;
                    // (No more of it than has left the gun.)
                    let flown = vel[1].length() * age;
                    let from = tip - way(vel, alpha) * length.min(flown).max(0.01);
                    let seed = s.id().wrapping_mul(0x9E37_79B9);
                    let ribbon = Ribbon::new(from.into(), tip.into(), 1.0, line.width, line.color);
                    out.push(ribbon.plasma(plasma, seed, age, length, 0.0, (flown - length).max(0.0)));
                }
            }
        }
        rows
    }

    /// The particles born since the last frame drawn, up to `tick - 1 +
    /// alpha` for `observer` (another one's start there), of kind `kind`.
    pub fn streaks(
        &mut self,
        cat: &Catalogue,
        (tick, alpha): (u64, f32),
        observer: u32,
        kind: Trails,
        ticks_per_second: f64,
    ) -> Vec<Burst> {
        let start = tick as f64 - 1.0;
        let now = start + alpha as f64;
        let from = match self.drawn {
            Some((o, t)) if o == observer && t <= now => t.max(now - BACK),
            _ => now,
        };
        self.drawn = Some((observer, now));
        let mut out = Vec::new();
        let (first, last) = ((from * PER_TICK).floor() as i64 + 1, (now * PER_TICK).floor() as i64);
        for k in (first..=last).rev() {
            let at = k as f64 / PER_TICK;
            // Before this step the shot came the same way, nearly.
            let a = (at - start) as f32;
            for s in &self.rows {
                if out.len() == MOST {
                    return out;
                }
                let id = s.id();
                let (pos, exhaust) = match (s.looks, s.model(cat, a)) {
                    (Looks::Streak, _) => (s.tip(a), None),
                    (_, Some((ShotModel { exhaust: Some(e), .. }, _, tail))) => (tail, Some(*e)),
                    _ => continue,
                };
                let b = Burst {
                    pos: pos.into(),
                    ground: false,
                    ground_at: None,
                    effect: exhaust.map_or(kind.shell, |e| e.flame),
                    count: 1,
                    scale: 1.0,
                    seed: (id ^ (k as u32).wrapping_mul(0x9E37_79B9)).wrapping_mul(0x85EB_CA6B),
                    age: ((now - at) / ticks_per_second) as f32,
                    toward: Default::default(),
                    vel: [0.0; 3],
                };
                out.push(b);
                // Smoke swells to fill the space between samples as the flame recedes.
                if let Some(Exhaust { smoke, .. }) = exhaust
                    && k % 2 == 0
                    && out.len() < MOST
                {
                    out.push(Burst {
                        effect: smoke,
                        seed: !b.seed,
                        ..b
                    });
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::beams::ROCKET;

    const TRAILS: Trails = Trails { shell: 9 };

    /// A catalogue of one shot, a model whose origin is 1 m behind its nose.
    fn missile(exhaust: Option<Exhaust>) -> Catalogue {
        Catalogue {
            shots: vec![ShotModel {
                name: "missile".into(),
                model: 77,
                scale: 2.0,
                nose: 1.0,
                length: 3.0,
                exhaust,
            }],
            ..Catalogue::default()
        }
    }

    const EXHAUST: Exhaust = Exhaust {
        flame: 10,
        smoke: 11,
        color: [1.0, 0.5, 0.25],
        light: crate::effects::ShotLight {
            intensity: 40_000.0,
            range: 8.0,
        },
    };

    /// A shell that has gone 3 m along x each tick: at `3 t` at time `t`.
    fn rows(tick: u64) -> Vec<Shell> {
        let x = |t: u64| [3.0 * t as f32, 10.0, 5.0];
        vec![Shell {
            entity: 7,
            prev: x(tick - 1),
            pos: x(tick),
            looks: Looks::Streak,
            born: 0,
        }]
    }

    /// Every burst of 20 ticks drawn at `fps`.
    fn all(fps: f64) -> Vec<(f32, f64)> {
        let (mut s, mut out) = (Shells::default(), Vec::new());
        let mut f = 1;
        loop {
            // The time drawn, from tick 10 on.
            let t = 10.0 + f as f64 * 30.0 / fps;
            if t >= 30.0 {
                return out;
            }
            let tick = t as u64 + 1;
            s.set(rows(tick), tick as u32);
            let none = Catalogue::default();
            for b in s.streaks(&none, (tick, (t - t.floor()) as f32), 0, TRAILS, 30.0) {
                assert!(!b.ground && b.count == 1 && b.effect == 9);
                out.push((b.pos[0], t - b.age as f64 * 30.0));
            }
            f += 1;
        }
    }

    #[test]
    fn a_streak_is_the_same_at_any_frame_rate() {
        for fps in [27.0, 60.0, 144.0, 240.0] {
            let got = all(fps);
            let mut x: Vec<f32> = got.iter().map(|b| b.0).collect();
            x.sort_by(f32::total_cmp);
            // Evenly in time, each where the shell was then.
            assert!(x.len() as f64 >= 17.5 * PER_TICK, "{fps}: {} particles", x.len());
            let step = 3.0 / PER_TICK as f32;
            assert!(x.windows(2).all(|w| (w[1] - w[0] - step).abs() < 1e-3), "{fps}: {x:?}");
            assert!(
                got.iter().all(|b| (b.0 as f64 - 3.0 * b.1).abs() < 1e-2),
                "{fps}: {got:?}"
            );
        }
    }

    /// Half a turn from +x to +z, `a` of the way: the model's row, its light and
    /// its exhaust.
    #[test]
    fn a_model_has_its_nose_at_the_shot_and_burns_at_its_tail() {
        let mut s = Shells::default();
        let mut shot = rows(12)[0];
        shot.looks = Looks::Model(0, [Vec3::X, Vec3::Z]);
        s.set(vec![shot], 12);
        let cat = missile(Some(EXHAUST));
        let way = (Vec3::X + Vec3::Z).normalize();
        let tip = Vec3::new(34.5, 10.0, 5.0);
        let mut lines = Vec::new();
        let rows = s.models(&cat, |m| (m == 77).then_some(40), (12, 0.5), 30.0, &mut lines);
        assert_eq!(rows.len(), 1);
        assert!(
            (Vec3::from_slice(&rows[0][..3]) - (tip - way)).length() < 1e-5,
            "{rows:?}"
        );
        assert!((Vec3::from_slice(&rows[0][4..7]) - way).length() < 1e-6);
        assert_eq!((rows[0][3], rows[0][7]), (2.0, 40.0));
        // Its light alone among the lines, from the tail to the nose.
        let light = lines[0];
        assert_eq!(
            (light.look[0], light.look[2], light.look[3], &light.glow[..3]),
            (1, ROCKET, 1, &EXHAUST.color[..])
        );
        let axis = Vec3::from_slice(&light.to) - Vec3::from_slice(&light.from);
        assert!((axis - way * 3.0).length() < 1e-5);
        s.streaks(&cat, (12, 0.0), 0, TRAILS, 30.0);
        let p = s.streaks(&cat, (12, 0.5), 0, TRAILS, 30.0);
        assert_eq!(p[0].pos, light.from[..3]);
        assert_eq!(p.iter().map(|b| b.effect).collect::<Vec<_>>(), [10, 10, 11, 10]);
        assert_eq!(p[1].pos, p[2].pos);
        // Of no class: the shader's own rocket, seen.
        lines.clear();
        assert!(s.models(&cat, |_| None, (12, 0.5), 30.0, &mut lines).is_empty());
        assert_eq!((lines.len(), lines[0].look[0], lines[0].look[2]), (1, 0, ROCKET));
    }

    /// A solid shell: no flame, no smoke, no light.
    #[test]
    fn a_model_with_no_exhaust_leaves_nothing_behind() {
        let mut s = Shells::default();
        let mut shot = rows(12)[0];
        shot.looks = Looks::Model(0, [Vec3::X; 2]);
        s.set(vec![shot], 12);
        let (cat, mut lines) = (missile(None), Vec::new());
        assert_eq!(s.models(&cat, |_| Some(40), (12, 0.5), 30.0, &mut lines).len(), 1);
        assert!(lines.is_empty());
        s.streaks(&cat, (12, 0.0), 0, TRAILS, 30.0);
        assert!(s.streaks(&cat, (12, 0.9), 0, TRAILS, 30.0).is_empty());
    }

    #[test]
    fn a_shell_flies_as_the_bolt_its_gun_names() {
        let cat = crate::fx::tests::cat();
        let gun = &cat.effects[cat.effect("muzzle_flash").unwrap() as usize];
        let Some(Flies::Bolt(torpedo)) = gun.flies else {
            panic!("the heavy's shot: {:?}", gun.flies)
        };
        assert_eq!(cat.effects[torpedo as usize].name, "torpedo");
        let (_, length, plasma) = cat.effects[torpedo as usize].bolt_line().unwrap();
        let mut s = Shells::default();
        let vel = [Vec3::X * 90.0; 2];
        let mut at = |tick: u64, alpha: f32| {
            let mut row = rows(tick)[0];
            row.looks = Looks::Bolt(torpedo, vel);
            s.set(vec![row], tick as u32);
            assert!(
                s.streaks(cat, (tick, alpha), 0, TRAILS, 30.0).is_empty(),
                "no particles"
            );
            let mut all = Vec::new();
            assert!(s.models(cat, |_| None, (tick, alpha), 30.0, &mut all).is_empty());
            all[0]
        };
        // Half a tick out of the gun 1.5 m of it are, later all.
        let (new, old) = (at(12, 0.5), at(20, 0.5));
        let long = |r: &Ribbon| r.to[0] - r.from[0];
        assert!((long(&new) - 1.5).abs() < 1e-3 && (long(&old) - length).abs() < 1e-3);
        assert_eq!((old.look[0], old.look[1]), (plasma as u32 + 1, new.look[1]));
        assert!(
            (old.flight[0] - 8.5 / 30.0).abs() < 1e-4,
            "its age goes on: {:?}",
            old.flight
        );
    }

    #[test]
    fn the_content_has_the_kind() {
        let file = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../games/skirmish/content/data/effects.json"
        );
        let c = Catalogue::parse(&std::fs::read(file).unwrap()).unwrap();
        let trails = Trails::load(&c).unwrap();
        // The rocket launcher's shot is a model, which the content has.
        let launch = &c.effects[c.effect("rocket_launch").unwrap() as usize];
        let Some(Flies::Model(of)) = launch.flies else {
            panic!("the rocket launcher's shot: {:?}", launch.flies)
        };
        let rocket = &c.shots[of as usize];
        assert!(rocket.exhaust.is_some() && rocket.model == ae_sdk::abi::name_id("rocket"));
        let model = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../games/skirmish/content/models/shots/rocket.aemodel"
        );
        assert!(std::path::Path::new(model).is_file());
        let kind = &c.kinds[trails.shell as usize];
        // Nothing of its own: where the shell was, and no light a burst.
        assert!(kind.speed == [0.0; 2] && kind.spread == 0.0 && kind.light.is_none());
    }

    #[test]
    fn stalls_switches_and_crowds_are_bounded() {
        let (mut s, none) = (Shells::default(), Catalogue::default());
        s.set(rows(11), 11);
        assert!(
            s.streaks(&none, (11, 0.0), 0, TRAILS, 30.0).is_empty(),
            "nothing before the first frame"
        );
        s.set(rows(111), 111);
        assert_eq!(
            s.streaks(&none, (111, 0.0), 0, TRAILS, 30.0).len(),
            (BACK * PER_TICK) as usize,
            "a stall is not made up for"
        );
        s.set(rows(112), 112);
        assert!(
            s.streaks(&none, (112, 0.5), 1, TRAILS, 30.0).is_empty(),
            "another observer starts here"
        );
        assert!(
            s.streaks(&none, (112, 0.5), 1, TRAILS, 30.0).is_empty(),
            "a frame drawn twice"
        );
        let one = rows(113)[0];
        s.set((0..800).map(|k| Shell { entity: k, ..one }).collect(), 112);
        assert_eq!(s.streaks(&none, (113, 0.5), 1, TRAILS, 30.0).len(), MOST);
    }
}
