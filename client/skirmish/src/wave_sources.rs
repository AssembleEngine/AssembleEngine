//! The waves' sources (master's `water/waves.rs`): wave particles from the
//! wakes of floating hulls and the blasts of explosions on the water,
//! in world metres and seconds of the water clock. [`Sources`] keeps the
//! live ones; the waves upload them every frame (`water emit`), and their
//! state is a closed form of the record and the time (`water_splat.glsl`).

use crate::feed::{
    ATTR_CLASS, ATTR_PREV_X, ATTR_PREV_Y, ATTR_RADIUS, ATTR_VIEW, ATTR_WATER, ATTR_X, ATTR_Y, Feed, VIEW_SEEN,
};
use glam::Vec2;
use std::collections::VecDeque;
use std::f32::consts::TAU;

/// The most live sources.
pub const MAX_SOURCES: usize = 65_536;
/// Words a source.
pub const SOURCE_WORDS: usize = 20;

/// The prototype's simulation texel (600 m over 2048 texels): its
/// amplitudes are tuned for it, and the patch matches it at its closest.
const PROTOTYPE_TEXEL: f32 = 600.0 / 2048.0;
/// Metres per raw unit (`water_blur.comp` HEIGHT_SCALE).
const HEIGHT_SCALE: f32 = 2.0;
/// The radius of the filter's bell in texels (`water_blur.comp` BELL).
const BELL_RADIUS: i32 = 10;
const G: f32 = 9.81;
/// Wake particles: amplitude per 0.05 s of emission, life; the churned
/// centre trail's life.
const WAKE_AMPLITUDE: f32 = 0.16;
const WAKE_INTERVAL: f32 = 0.05;
const WAKE_LIFE: f32 = 10.0;
/// The prototype's boats' speed (m/s), which its per-emission amplitude is
/// tuned for; a wake record's furthest spacing along the path (m) and the
/// most records per hull and tick.
const WAKE_REFERENCE_SPEED: f32 = 6.0;
const WAKE_SPACING: f32 = 1.0;
const WAKE_MAX_STEPS: f32 = 6.0;
const TRAIL_LIFE: f32 = 24.0;
/// How far behind the hull its wake reaches, in hull radii: the
/// prototype's boats (about 3 m, 6 m/s) keep their arms 10 s and their
/// trail 24 s, some 20 and 50 radii. A wake is a length on the water, not a
/// time: an RTS hull doing 100 m/s with the prototype's lives would leave a
/// lane kilometres long. The lives are these lengths over the speed, never
/// longer than the prototype's.
const ARM_RADII: f32 = 20.0;
const TRAIL_RADII: f32 = 50.0;
/// The trail's churn per record, below the prototype's 0.05: its records
/// overlap a dozen deep, and at 0.05 the sum stays saturated until the
/// trail's end, which then reads as a uniform band with a cut end. At this
/// value it saturates only behind the hull and thins along the trail.
const TRAIL_CHURN: f32 = 0.015;
/// A blast's ring waves and churned boil, at the default 5 m crater.
const BLAST_RING_LIFE: f32 = 30.0;
const BLAST_BOIL_LIFE: f32 = 30.0;
const BLAST_RADIUS_DEFAULT: f32 = 5.0;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WaveParticle {
    pub position: Vec2,
    pub velocity: Vec2,
    pub direction: Vec2,
    pub birth: f32,
    pub life: f32,
    pub amplitude: f32,
    pub radius: f32,
    pub churn: f32,
    pub foam: f32,
    pub grow: f32,
    pub arc: f32,
    /// The age at which its wave is down to half its height (s).
    pub half: f32,
    pub spread: f32,
    /// 0 a wave particle, 1 a blast's splash stamp.
    pub kind: f32,
    /// The splash's time scale T (s).
    pub scale: f32,
}

impl WaveParticle {
    fn wave(position: Vec2, velocity: Vec2, direction: Vec2, birth: f32, amplitude: f32, radius: f32) -> Self {
        Self {
            position,
            velocity,
            direction,
            birth,
            life: WAKE_LIFE,
            amplitude,
            radius,
            half: 2.8,
            spread: 1.0,
            ..Self::default()
        }
    }

    fn words(&self) -> [f32; SOURCE_WORDS] {
        [
            self.position.x,
            self.position.y,
            self.velocity.x,
            self.velocity.y,
            self.direction.x,
            self.direction.y,
            self.birth,
            self.life,
            self.amplitude,
            self.radius,
            self.churn,
            self.foam,
            self.grow,
            self.arc,
            self.half,
            self.spread,
            self.kind,
            self.scale,
            0.0,
            0.0,
        ]
    }
}

fn hash(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

fn hash01(i: u32, salt: u32) -> f32 {
    (hash(i.wrapping_mul(2_654_435_761) ^ salt.wrapping_mul(2_246_822_519).wrapping_add(1)) & 0xffff) as f32 / 65535.0
}

/// What the wave filter (`water_blur.comp`) leaves of the peak of a ridge with a
/// Gaussian section (standard deviation `sigma`, metres) at the prototype's
/// texel: its bell's mean over the section.
fn filter_gain(sigma: f32) -> f32 {
    let (mut kept, mut whole) = (0.0, 0.0);
    for k in 1 - BELL_RADIUS..BELL_RADIUS {
        let bell = (1.0 - (k as f32 / BELL_RADIUS as f32).powi(2)).powi(2);
        let across = k as f32 * PROTOTYPE_TEXEL / sigma;
        kept += bell * (-0.5 * across * across).exp();
        whole += bell;
    }
    kept / whole
}

/// A ship's wake records for the path it covered in one tick (the
/// prototype's `emitBoat`). The prototype drops its records every 0.05 s from
/// boats doing about 6 m/s, some 0.3 m apart; an RTS hull covers metres per
/// tick, so the records are laid along the path at most [`WAKE_SPACING`]
/// apart (closer than the blur's reach, so the trail stays continuous) with
/// the prototype's amplitude per metre of path. `from` and `to` are the
/// drawn hull's positions at the tick's start and end, `radius` its size;
/// the records are born over the tick, ending at `birth`.
pub fn wake(from: Vec2, to: Vec2, radius: f32, birth: f32, dt: f32, step: u32, out: &mut Vec<WaveParticle>) {
    let path = to - from;
    let length = path.length();
    if length < 0.05 * dt.max(1e-3) {
        return;
    }
    let fwd = path / length;
    let speed = length / dt.max(1e-3);
    let right = Vec2::new(fwd.y, -fwd.x);
    let steps = (length / WAKE_SPACING).ceil().clamp(1.0, WAKE_MAX_STEPS) as u32;
    let spacing = length / steps as f32;
    // Amplitude and churn per metre of path, as the prototype lays them.
    let per_metre = spacing / (WAKE_REFERENCE_SPEED * WAKE_INTERVAL);
    // The particle footprint is ~1 texel (sigma); the blur gives the wave
    // its shape.
    let footprint = 3.0 * PROTOTYPE_TEXEL;
    // The arms drift out at the Kelvin half-angle (tan 19.47 deg = 0.354).
    let side = 0.354 * speed;
    let arm_life = (ARM_RADII * radius / speed).min(WAKE_LIFE);
    let trail_life = (TRAIL_RADII * radius / speed).min(TRAIL_LIFE);
    for k in 0..steps {
        let along = (k + 1) as f32 / steps as f32;
        let at = from + path * along;
        let born = birth - dt * (1.0 - along);
        let sub = step.wrapping_mul(WAKE_MAX_STEPS as u32).wrapping_add(k);
        // Small emission-to-emission variation keeps the wake from
        // accumulating into a perfectly periodic pattern.
        let jitter = 0.9 + 0.2 * hash01(sub, 11);
        let stern = at - fwd * (0.88 * radius);
        let bow = at + fwd * (1.32 * radius);
        let amp = WAKE_AMPLITUDE * per_metre;
        let mut add = |p: Vec2, vel: Vec2, amplitude: f32, r: f32, churn: f32, life: f32| {
            out.push(WaveParticle {
                churn: churn * per_metre,
                life,
                ..WaveParticle::wave(p, vel, fwd, born, amplitude, r)
            });
        };
        // The stern pair; churn strongest on the centre line (the
        // propeller wash), weaker on the arms.
        add(
            stern + right * (0.22 * radius),
            right * side * jitter,
            amp,
            footprint * 1.5,
            0.012,
            arm_life,
        );
        add(
            stern - right * (0.22 * radius),
            -right * side * jitter,
            amp,
            footprint * 1.5,
            0.012,
            arm_life,
        );
        // The bow wave, pushed out faster than the stern pair.
        add(
            bow + right * (0.16 * radius),
            right * (side * 1.6 * jitter),
            amp * 0.7,
            footprint * 1.5,
            0.012,
            arm_life,
        );
        add(
            bow - right * (0.16 * radius),
            -right * (side * 1.6 * jitter),
            amp * 0.7,
            footprint * 1.5,
            0.012,
            arm_life,
        );
        // The propeller wash on the centre line, about as wide as the beam:
        // a turbulent trail, not a ribbon. Each record drifts a little to
        // one side, starts a different size, spreads at its own rate and
        // lives its own share of the trail, so the trail wanders, widens
        // behind the hull and frays out at its end.
        let drift = (hash01(sub, 23) * 2.0 - 1.0) * 0.18 * radius / trail_life.max(0.5);
        let size = 0.26 * radius * (0.7 + 0.6 * hash01(sub, 29));
        out.push(WaveParticle {
            churn: TRAIL_CHURN * per_metre,
            life: trail_life * (0.55 + 0.45 * hash01(sub, 31)),
            spread: 1.0 + 2.0 * hash01(sub, 37),
            ..WaveParticle::wave(stern, right * drift, fwd, born, amp * 0.1, size)
        });
    }
}

/// A detonation at `at` with crater radius `radius` (the prototype's
/// `emitBomb`, scaled by Froude: lengths as R, times and speeds as
/// sqrt(R / g)): the splash stamp (cavity, collapse, jet), three ring waves
/// (the rim, the collapse, the jet's fall) and the churned boil, whose
/// whitewater comes as the thrown water falls back. The spray in the air
/// is the client's particles.
pub fn blast(at: Vec2, radius: f32, birth: f32, seed: u32, out: &mut Vec<WaveParticle>) {
    let r = radius.clamp(0.15, 10.0);
    let t = (r / G).sqrt();
    let k = r / BLAST_RADIUS_DEFAULT;
    let phase = hash01(seed, 7) * TAU;
    // The crater is half as deep as it is wide; the stamp's half size is
    // twice its radius.
    out.push(WaveParticle {
        position: at,
        birth,
        life: 6.0 * t,
        amplitude: 0.5 * r / HEIGHT_SCALE,
        radius: 2.0 * r,
        half: 1.0,
        kind: 1.0,
        scale: t,
        ..WaveParticle::default()
    });
    struct Ring {
        count: u32,
        start: f32,
        r0: f32,
        b: f32,
        height: f32,
        foam: f32,
        churn: f32,
    }
    let rings = [
        Ring {
            count: 200,
            start: 0.4 * t,
            r0: 1.1 * r,
            b: 1.3 * r,
            height: 0.25 * r,
            foam: 0.5,
            churn: 0.3,
        },
        Ring {
            count: 140,
            start: 1.8 * t,
            r0: 0.8 * r,
            b: 0.8 * r,
            height: 0.15 * r,
            foam: 0.3,
            churn: 0.2,
        },
        Ring {
            count: 100,
            start: 4.6 * t,
            r0: 0.6 * r,
            b: 0.5 * r,
            height: 0.08 * r,
            foam: 0.0,
            churn: 0.1,
        },
    ];
    let around = |a: f32, m: f32| 0.5 + 0.3 * (3.0 * a + phase * m).sin() + 0.2 * (7.0 * a + phase * (m + 1.3)).sin();
    let ring_life = BLAST_RING_LIFE * k.sqrt().clamp(0.5, 1.3);
    let ring_count = if r < 1.0 { 0 } else { rings.len() };
    for (n, ring) in rings.iter().enumerate().take(ring_count) {
        let speed = (G * 2.8 * ring.b / TAU).sqrt();
        // The summed crest of N bumps on the circle, per unit particle
        // amplitude, through the filter across it (along the ring it is flat,
        // and the filter keeps a flat field).
        let overlap = ring.count as f32 * ring.b * 0.98 / (TAU * ring.r0);
        let amp = ring.height / HEIGHT_SCALE / filter_gain(0.395 * ring.b.max(4.0)) / overlap;
        let nf = n as f32;
        for i in 0..ring.count {
            let a = TAU * (i as f32 + 0.5) / ring.count as f32;
            let h = around(a, 1.0 + 1.1 * nf) - 0.5;
            let j = hash01(i, 3 + 4 * n as u32) - 0.5;
            let rr = ring.r0 * (1.0 + 0.035 * (a * (5.0 - nf) + phase * (2.0 - 0.3 * nf)).sin());
            let d = Vec2::new(a.cos(), a.sin());
            let tangent = Vec2::new(-d.y, d.x);
            let vel = d * speed * (1.0 + 0.1 * h + 0.08 * j) + tangent * speed * (0.14 + 0.12 * j);
            out.push(WaveParticle {
                position: at + d * rr,
                velocity: vel,
                direction: d,
                birth: birth + ring.start,
                life: ring_life - ring.start,
                amplitude: amp,
                radius: ring.b,
                churn: ring.churn / overlap,
                foam: ring.foam / overlap,
                grow: vel.length() / rr,
                arc: 1.4 * TAU / ring.count as f32,
                half: 10.4,
                spread: k.min(1.0),
                ..WaveParticle::default()
            });
        }
    }
    // The boil: no wave, only churn and whitewater, spreading and swirling
    // as one patch. It comes as the thrown water falls back, around the rim
    // from ~1 T, then inward.
    let count = if r < 1.0 { 12 } else { 96 };
    let v_scale = k.sqrt();
    for i in 0..count {
        let (h1, h2) = (hash01(i, 17), hash01(i, 29));
        let rr = 1.6 * r * h2.sqrt();
        let a = TAU * h1 + phase;
        let d = Vec2::new(a.cos(), a.sin());
        let vel = (d * (0.4 + 0.15 * rr / k) + Vec2::new(-d.y, d.x) * (0.3 + 0.6 * around(a, 3.3)) * (rr / (1.6 * r)))
            * v_scale;
        out.push(WaveParticle {
            position: at + d * rr,
            velocity: vel,
            direction: d,
            birth: birth + t * (1.0 + 2.0 * (1.0 - h2.sqrt())),
            life: BLAST_BOIL_LIFE * k.sqrt().clamp(0.2, 1.4),
            amplitude: 0.0,
            radius: ((0.8 + 0.4 * h1) * r).max(0.5),
            churn: 0.35 * 32.0 / count as f32,
            foam: 0.3 * 32.0 / count as f32,
            half: 2.8,
            spread: k.min(1.0),
            ..WaveParticle::default()
        });
    }
}

/// The live sources and what made them.
#[derive(Default)]
pub struct Sources {
    pub live: VecDeque<WaveParticle>,
    /// The feed's tick the last wakes were laid for, and its observer.
    last: Option<(u32, u64)>,
    scratch: Vec<WaveParticle>,
}

impl Sources {
    /// A blast of radius `radius` at `at` (an explosion on the water),
    /// born at water clock `time`.
    pub fn blast(&mut self, at: [f32; 2], radius: f32, time: f32, seed: u32) {
        self.scratch.clear();
        blast(Vec2::from_array(at), radius, time, seed, &mut self.scratch);
        self.live.extend(self.scratch.drain(..));
    }

    /// The wakes of the floating hulls in `feed` (`floats`: by class) the
    /// observer owns or sees, once a tick, near the wave patch (`reaches`),
    /// born at `time` over `dt` seconds of sim; then the dead and the
    /// oldest past [`MAX_SOURCES`] are dropped. A new observer clears the
    /// sources and lays no wake until its second tick.
    pub fn update(&mut self, feed: &Feed, floats: &[bool], reaches: impl Fn(Vec2) -> bool, time: f32, dt: f32) {
        if feed.tick != 0 && self.last.map(|l| l.1) != Some(feed.tick) {
            let first = self.last.is_none_or(|l| l.0 != feed.observer);
            if first {
                self.live.clear();
            }
            self.last = Some((feed.observer, feed.tick));
            let c = &feed.columns;
            let f = |attr: usize, row: usize| f32::from_bits(c[attr][row]);
            for row in 0..feed.len() {
                if first || c[ATTR_VIEW][row] > VIEW_SEEN || f(ATTR_WATER, row) > 0.0 {
                    continue;
                }
                if !floats.get(c[ATTR_CLASS][row] as usize).copied().unwrap_or(false) {
                    continue;
                }
                // The drawn hull is at the previous tick's position when
                // this stream arrives (the renderer interpolates towards
                // the new one), so the wake starts behind it.
                let now = Vec2::new(f(ATTR_X, row), f(ATTR_Y, row));
                let drawn = Vec2::new(f(ATTR_PREV_X, row), f(ATTR_PREV_Y, row));
                let radius = f(ATTR_RADIUS, row).clamp(1.0, 35.0);
                // Hulls just outside the patch emit too: the camera moves
                // the patch, and a wake that was never laid would show as a
                // gap in the trail when it comes into view.
                if !reaches(drawn) {
                    continue;
                }
                let step = (feed.tick as u32) ^ (row as u32).wrapping_mul(0x9e37_79b9);
                wake(drawn - (now - drawn), drawn, radius, time, dt, step, &mut self.scratch);
            }
            self.live.extend(self.scratch.drain(..));
        }
        self.live.retain(|p| time - p.birth < p.life);
        let overflow = self.live.len().saturating_sub(MAX_SOURCES);
        self.live.drain(..overflow);
    }

    /// The live sources' words, for the upload.
    pub fn words(&self, out: &mut Vec<f32>) {
        out.clear();
        out.reserve(self.live.len() * SOURCE_WORDS);
        for p in &self.live {
            out.extend_from_slice(&p.words());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_moving_hull_drops_kelvin_arms_and_a_trail() {
        let mut out = Vec::new();
        // 5 m/s for a tick: 1/6 m of path, one emission.
        wake(
            Vec2::ZERO,
            Vec2::new(5.0 / 30.0, 0.0),
            5.0,
            1.0,
            1.0 / 30.0,
            0,
            &mut out,
        );
        assert_eq!(out.len(), 5);
        // The arms drift out sideways at the Kelvin half-angle, the mound
        // stays and lives longest.
        let arms: Vec<_> = out.iter().filter(|p| p.velocity.y.abs() > 1.0).collect();
        assert_eq!(arms.len(), 4);
        for arm in &arms {
            assert!(arm.velocity.x.abs() < 1e-6, "arms drift across the course");
            assert!(arm.velocity.y.abs() >= 0.354 * 5.0 * 0.9 - 1e-4);
        }
        assert!(
            out.iter()
                .any(|p| p.velocity.y.abs() < 0.1 && p.life > 10.0 && p.life <= TRAIL_LIFE)
        );
        // A hull that does not move leaves nothing.
        let mut still = Vec::new();
        wake(Vec2::ZERO, Vec2::ZERO, 5.0, 1.0, 1.0 / 30.0, 0, &mut still);
        assert!(still.is_empty());
        // A fast hull lays its records along the path, closer than the
        // blur's reach, with the same amplitude per metre.
        let mut fast = Vec::new();
        wake(Vec2::ZERO, Vec2::new(3.0, 0.0), 5.0, 1.0, 1.0 / 30.0, 0, &mut fast);
        assert_eq!(fast.len(), 15);
        let per_metre = |v: &[WaveParticle], length: f32| v.iter().map(|p| p.amplitude).sum::<f32>() / length;
        assert!((per_metre(&fast, 3.0) - per_metre(&out, 5.0 / 30.0)).abs() < 1e-4);
    }

    #[test]
    fn a_fast_hulls_wake_is_a_length_not_a_time() {
        // A coast ship: radius 5 m at 100 m/s, one tick.
        let (radius, speed) = (5.0, 100.0);
        let mut out = Vec::new();
        wake(
            Vec2::ZERO,
            Vec2::new(speed / 30.0, 0.0),
            radius,
            1.0,
            1.0 / 30.0,
            7,
            &mut out,
        );
        let arm = ARM_RADII * radius / speed;
        let trail = TRAIL_RADII * radius / speed;
        assert!(
            out.iter().all(|p| p.life <= trail + 1e-4),
            "nothing outlives the trail's length"
        );
        let arms: Vec<_> = out.iter().filter(|p| p.velocity.y.abs() > 1.0).collect();
        assert!(!arms.is_empty() && arms.iter().all(|p| (p.life - arm).abs() < 1e-4));
        // The trail frays: its records' lives differ.
        let lives: Vec<f32> = out
            .iter()
            .filter(|p| p.velocity.y.abs() <= 1.0)
            .map(|p| p.life)
            .collect();
        assert!(lives.iter().any(|&l| (l - lives[0]).abs() > 0.05), "{lives:?}");
        // Steady state: a tick's records times their lives, 30 ticks a
        // second. A dozen such hulls stay far under the cap.
        let live: f32 = out.iter().map(|p| p.life).sum::<f32>() * 30.0;
        assert!(12.0 * live < MAX_SOURCES as f32 / 4.0, "{live} records per hull");
    }

    #[test]
    fn a_blast_sends_three_rings_a_boil_and_a_splash() {
        let mut out = Vec::new();
        blast(Vec2::new(10.0, 20.0), 5.0, 2.0, 1, &mut out);
        assert_eq!(out.len(), 1 + 200 + 140 + 100 + 96);
        assert_eq!(out.iter().filter(|p| p.kind == 1.0).count(), 1);
        // The rings start after the cavity opens and run outward.
        let rings: Vec<_> = out.iter().filter(|p| p.amplitude > 0.0 && p.kind == 0.0).collect();
        assert_eq!(rings.len(), 440);
        for p in &rings {
            assert!(p.birth > 2.0);
            assert!((p.position - Vec2::new(10.0, 20.0)).dot(p.velocity) > 0.0);
        }
        // A bullet makes no rings, only a fleck of boil and its splash.
        let mut bullet = Vec::new();
        blast(Vec2::ZERO, 0.3, 0.0, 1, &mut bullet);
        assert_eq!(bullet.len(), 1 + 12);
    }
}
