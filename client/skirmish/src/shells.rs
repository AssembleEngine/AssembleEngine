//! The shots in flight as the player sees them: a short glowing streak
//! behind each, made of one-particle bursts along the way it went.
//!
//! The render world has a `ShotMotion` row (and its `.prev`) for every shot
//! the observer sees (the sim's `view_shots`). A frame draws the time
//! `tick - 1 + alpha`, `.prev` at 0 and the row at 1, as it draws units. The
//! streak's particles are born at fixed moments of that time
//! ([`PER_TICK`]), not once a frame, so it looks the same at any frame rate.

use crate::particles::Burst;
use ae_sdk::shots::ShotMotion;

/// Particles a tick of flight: at 100 m/s one every 0.55 m, so they overlap
/// into a streak.
pub const PER_TICK: f64 = 6.0;
/// The most bursts a frame: past it the oldest moments go without, then the
/// last shells (the particles' queue takes 1,024 records a frame in all and
/// would fall behind).
pub const MOST: usize = 512;
/// The most ticks a frame looks back over (a stall is not made up for).
const BACK: f64 = 3.0;
/// The particle kind in `effects.json`.
pub const KIND: &str = "shell";

/// A shot: its entity, where it was a tick ago and where it is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shell {
    pub entity: u64,
    pub prev: [f32; 3],
    pub pos: [f32; 3],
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
    for chunk in Query::new(&[motion, motion_prev]).chunks() {
        // SAFETY: the columns hold these components (the sim's layouts).
        let (now, prev) = unsafe { (chunk.column::<ShotMotion>(0), chunk.column::<ShotMotion>(1)) };
        for (k, &entity) in chunk.entities().iter().enumerate() {
            rows.push(Shell {
                entity,
                prev: prev[k].pos,
                pos: now[k].pos,
            });
        }
    }
    rows.sort_unstable_by_key(|r| r.entity);
    rows
}

impl Shells {
    /// The rows of a frame the sim streamed.
    pub fn set(&mut self, rows: Vec<Shell>) {
        self.rows = rows;
    }

    /// The particles born since the last frame drawn, up to `tick - 1 +
    /// alpha` for `observer` (another one's start there), of kind `kind`.
    pub fn streaks(&mut self, tick: u64, alpha: f32, observer: u32, kind: u32, ticks_per_second: f64) -> Vec<Burst> {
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
                let id = s.entity as u32 ^ (s.entity >> 32) as u32;
                out.push(Burst {
                    pos: [0, 1, 2].map(|c| s.prev[c] + (s.pos[c] - s.prev[c]) * a),
                    ground: false,
                    ground_at: None,
                    effect: kind,
                    count: 1,
                    scale: 1.0,
                    seed: (id ^ (k as u32).wrapping_mul(0x9E37_79B9)).wrapping_mul(0x85EB_CA6B),
                    age: ((now - at) / ticks_per_second) as f32,
                });
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A shell that has gone 3 m along x each tick: at `3 t` at time `t`.
    fn rows(tick: u64) -> Vec<Shell> {
        let x = |t: u64| [3.0 * t as f32, 10.0, 5.0];
        vec![Shell {
            entity: 7,
            prev: x(tick - 1),
            pos: x(tick),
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
            s.set(rows(tick));
            for b in s.streaks(tick, (t - t.floor()) as f32, 0, 9, 30.0) {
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
    fn the_content_has_the_kind() {
        let file = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../games/skirmish/content/data/effects.json"
        );
        let c = crate::effects::Catalogue::parse(&std::fs::read(file).unwrap()).unwrap();
        let kind = &c.kinds[c.kind(KIND).unwrap() as usize];
        // Nothing of its own: where the shell was, and no light a burst.
        assert!(kind.speed == [0.0; 2] && kind.spread == 0.0 && kind.light.is_none());
    }

    #[test]
    fn stalls_switches_and_crowds_are_bounded() {
        let mut s = Shells::default();
        s.set(rows(11));
        assert!(
            s.streaks(11, 0.0, 0, 9, 30.0).is_empty(),
            "nothing before the first frame"
        );
        s.set(rows(111));
        assert_eq!(
            s.streaks(111, 0.0, 0, 9, 30.0).len(),
            (BACK * PER_TICK) as usize,
            "a stall is not made up for"
        );
        s.set(rows(112));
        assert!(
            s.streaks(112, 0.5, 1, 9, 30.0).is_empty(),
            "another observer starts here"
        );
        assert!(s.streaks(112, 0.5, 1, 9, 30.0).is_empty(), "a frame drawn twice");
        let one = rows(113)[0];
        s.set((0..800).map(|k| Shell { entity: k, ..one }).collect());
        assert_eq!(s.streaks(113, 0.5, 1, 9, 30.0).len(), MOST);
    }
}
