//! The shots in flight as the player sees them: a solid model with a burning
//! plume and a lingering trail for rockets; for a shell the bolt that its gun's
//! effect names (`flies`), or a streak of particles where it names none.
//!
//! The render world has a `ShotMotion` row (and its `.prev`) for every shot
//! the observer sees (the sim's `view_shots`). A frame draws the time
//! `tick - 1 + alpha`, `.prev` at 0 and the row at 1, as it draws units. The
//! streak's particles are born at fixed moments of that time
//! ([`PER_TICK`]), not once a frame, so it looks the same at any frame rate.

use crate::beams::{ROCKET, Ribbon};
use crate::effects::Catalogue;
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
/// Distance from the streamed tip to the exhaust, metres.
const LENGTH: f32 = 2.65;

#[derive(Clone, Copy)]
pub struct Trails {
    shell: u32,
    exhaust: Option<(u32, u32)>,
}

impl Trails {
    pub fn load(cat: &Catalogue) -> Option<Self> {
        Some(Self {
            shell: cat.kind("shell")?,
            exhaust: cat.kind("rocket_flame").zip(cat.kind("rocket_smoke")),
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
    Rocket([Vec3; 2]),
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

    fn nozzle(&self, a: f32) -> Vec3 {
        match self.looks {
            Looks::Rocket(vel) => self.tip(a) - way(vel, a) * LENGTH,
            _ => self.tip(a),
        }
    }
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
    let rocket = cat.effect("rocket_launch");
    for chunk in Query::new(&[motion, motion_prev, ShotLook::ID]).chunks() {
        // SAFETY: the columns hold these components (the sim's layouts).
        let (now, prev) = unsafe { (chunk.column::<ShotMotion>(0), chunk.column::<ShotMotion>(1)) };
        // SAFETY: column 2 is ShotLook in the query above.
        let looks = unsafe { chunk.column::<ShotLook>(2) };
        for (k, &entity) in chunk.entities().iter().enumerate() {
            let (vel, launch) = ([prev[k].vel.into(), now[k].vel.into()], looks[k].launch);
            let bolt = cat.effects.get(launch as usize).and_then(|e| e.flies);
            rows.push(Shell {
                entity,
                prev: prev[k].pos,
                pos: now[k].pos,
                looks: match bolt {
                    _ if Some(launch) == rocket => Looks::Rocket(vel),
                    Some(of) => Looks::Bolt(of, vel),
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

    /// The rockets and the bolts at `tick - 1 + alpha`.
    pub fn models(&self, cat: &Catalogue, tick: u64, alpha: f32, ticks_per_second: f32, out: &mut Vec<Ribbon>) {
        for s in &self.rows {
            let tip = s.tip(alpha);
            match s.looks {
                Looks::Streak => {}
                Looks::Rocket(_) => {
                    let mut r = Ribbon::new(s.nozzle(alpha).into(), tip.into(), 1.0, 1.0, [1.0, 0.28, 0.035]);
                    r.look[2] = ROCKET;
                    out.push(r);
                }
                Looks::Bolt(of, vel) => {
                    let bolt = cat.effects.get(of as usize).and_then(|e| e.bolt_line());
                    let Some((line, length, plasma)) = bolt else { continue };
                    let age = ((tick as u32).saturating_sub(s.born) as f32 + alpha) / ticks_per_second;
                    // (No more of it than has left the gun.)
                    let flown = Vec3::from(vel[1]).length() * age;
                    let from = tip - way(vel, alpha) * length.min(flown).max(0.01);
                    let seed = s.id().wrapping_mul(0x9E37_79B9);
                    let ribbon = Ribbon::new(from.into(), tip.into(), 1.0, line.width, line.color);
                    out.push(ribbon.plasma(plasma, seed, age, length, 0.0, (flown - length).max(0.0)));
                }
            }
        }
    }

    /// The particles born since the last frame drawn, up to `tick - 1 +
    /// alpha` for `observer` (another one's start there), of kind `kind`.
    pub fn streaks(&mut self, tick: u64, alpha: f32, observer: u32, kind: Trails, ticks_per_second: f64) -> Vec<Burst> {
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
                let exhaust = match s.looks {
                    Looks::Bolt(..) => continue,
                    Looks::Rocket(_) => kind.exhaust,
                    Looks::Streak => None,
                };
                let b = Burst {
                    pos: s.nozzle(a).into(),
                    ground: false,
                    ground_at: None,
                    effect: exhaust.map_or(kind.shell, |(fire, _)| fire),
                    count: 1,
                    scale: 1.0,
                    seed: (id ^ (k as u32).wrapping_mul(0x9E37_79B9)).wrapping_mul(0x85EB_CA6B),
                    age: ((now - at) / ticks_per_second) as f32,
                    toward: Default::default(),
                };
                out.push(b);
                // Smoke swells to fill the space between samples as the flame recedes.
                if let Some((_, smoke)) = exhaust {
                    if k % 2 == 0 && out.len() < MOST {
                        out.push(Burst {
                            effect: smoke,
                            seed: !b.seed,
                            ..b
                        });
                    }
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TRAILS: Trails = Trails {
        shell: 9,
        exhaust: Some((10, 11)),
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
            for b in s.streaks(tick, (t - t.floor()) as f32, 0, TRAILS, 30.0) {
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

    #[test]
    fn exhaust_starts_at_the_interpolated_nozzle() {
        let mut s = Shells::default();
        let mut row = rows(12)[0];
        row.looks = Looks::Rocket([Vec3::X, Vec3::Z]);
        s.set(vec![row], 12);
        let mut models = Vec::new();
        s.models(&Catalogue::default(), 12, 0.5, 30.0, &mut models);
        let r = models[0];
        assert_eq!(r.look[2], ROCKET);
        let axis = Vec3::from_slice(&r.to) - Vec3::from_slice(&r.from);
        assert!((axis - (Vec3::X + Vec3::Z).normalize() * LENGTH).length() < 1e-5);
        s.streaks(12, 0.0, 0, TRAILS, 30.0);
        let p = s.streaks(12, 0.5, 0, TRAILS, 30.0);
        assert_eq!(p[0].pos, r.from[..3]);
        assert_eq!(p.iter().map(|b| b.effect).collect::<Vec<_>>(), [10, 10, 11, 10]);
        assert_eq!(p[1].pos, p[2].pos);
    }

    #[test]
    fn a_shell_flies_as_the_bolt_its_gun_names() {
        let cat = crate::fx::tests::cat();
        let gun = &cat.effects[cat.effect("muzzle_flash").unwrap() as usize];
        let torpedo = gun.flies.expect("the heavy's shot");
        assert_eq!(cat.effects[torpedo as usize].name, "torpedo");
        let (_, length, plasma) = cat.effects[torpedo as usize].bolt_line().unwrap();
        let mut s = Shells::default();
        let vel = [Vec3::X * 90.0; 2];
        let mut at = |tick: u64, alpha: f32| {
            let mut row = rows(tick)[0];
            row.looks = Looks::Bolt(torpedo, vel);
            s.set(vec![row], tick as u32);
            assert!(s.streaks(tick, alpha, 0, TRAILS, 30.0).is_empty(), "no particles");
            let mut all = Vec::new();
            s.models(cat, tick, alpha, 30.0, &mut all);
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
        assert!(trails.exhaust.is_some());
        let kind = &c.kinds[trails.shell as usize];
        // Nothing of its own: where the shell was, and no light a burst.
        assert!(kind.speed == [0.0; 2] && kind.spread == 0.0 && kind.light.is_none());
    }

    #[test]
    fn stalls_switches_and_crowds_are_bounded() {
        let mut s = Shells::default();
        s.set(rows(11), 11);
        assert!(
            s.streaks(11, 0.0, 0, TRAILS, 30.0).is_empty(),
            "nothing before the first frame"
        );
        s.set(rows(111), 111);
        assert_eq!(
            s.streaks(111, 0.0, 0, TRAILS, 30.0).len(),
            (BACK * PER_TICK) as usize,
            "a stall is not made up for"
        );
        s.set(rows(112), 112);
        assert!(
            s.streaks(112, 0.5, 1, TRAILS, 30.0).is_empty(),
            "another observer starts here"
        );
        assert!(s.streaks(112, 0.5, 1, TRAILS, 30.0).is_empty(), "a frame drawn twice");
        let one = rows(113)[0];
        s.set((0..800).map(|k| Shell { entity: k, ..one }).collect(), 112);
        assert_eq!(s.streaks(113, 0.5, 1, TRAILS, 30.0).len(), MOST);
    }
}
