//! Where a voice is heard from: the listener's frame, the direction and
//! distance of a voice from it, the distance gain, air absorption as a
//! one-pole low-pass, and equal-power panning (docs/PLAN.md § Sound, The
//! mix and Coordinates).
//!
//! The listener's frame is `hrtf`'s: x right, y up, z back (front is −z).
//! A world direction `d` from the listener toward a voice goes to it as
//! `(d·right, d·up, −d·forward)`, `right = forward × up` (the camera's
//! `look_at_rh`).

use crate::RATE;

pub type V3 = [f32; 3];

pub fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale(a: V3, k: f32) -> V3 {
    [a[0] * k, a[1] * k, a[2] * k]
}

fn finite(a: V3) -> bool {
    a.iter().all(|c| c.is_finite())
}

/// A zero or non-finite direction is heard as straight ahead.
pub const AHEAD: V3 = [0.0, 0.0, -1.0];

/// The listener: a position and an orthonormal frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Head {
    pub pos: V3,
    pub right: V3,
    pub up: V3,
    pub forward: V3,
}

impl Default for Head {
    /// At the origin facing −z, up +y (until the module sends one).
    fn default() -> Self {
        Self {
            pos: [0.0; 3],
            right: [1.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            forward: [0.0, 0.0, -1.0],
        }
    }
}

impl Head {
    /// From the module's `Listener`: `forward` normalised, `right =
    /// forward × up`, `up` made square to both. `None` when a vector is
    /// not finite, `forward` is zero or `up` lies along it.
    pub fn new(pos: V3, forward: V3, up: V3) -> Option<Self> {
        if !(finite(pos) && finite(forward) && finite(up)) {
            return None;
        }
        let f = normalize(forward)?;
        let right = normalize(cross(f, up))?;
        let up = cross(right, f);
        Some(Self {
            pos,
            right,
            up,
            forward: f,
        })
    }

    /// The unit direction toward `pos` in the listener's frame (x right,
    /// y up, z back), and the distance. A point at the listener, or not
    /// finite, is heard straight ahead at distance 0.
    pub fn locate(&self, pos: V3) -> (V3, f32) {
        let d = sub(pos, self.pos);
        let len = dot(d, d).sqrt();
        if !(len.is_finite() && len > 1e-6) {
            return (AHEAD, 0.0);
        }
        let d = scale(d, 1.0 / len);
        let h = [dot(d, self.right), dot(d, self.up), -dot(d, self.forward)];
        (normalize(h).unwrap_or(AHEAD), len)
    }
}

pub fn normalize(a: V3) -> Option<V3> {
    let len = dot(a, a).sqrt();
    (len.is_finite() && len > 1e-12).then(|| scale(a, 1.0 / len))
}

/// How far a voice carries: whole within `near` metres, silent from `far`
/// on (`Play`'s).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Reach {
    pub near: f32,
    pub far: f32,
}

impl Reach {
    /// The distance gain at `d` metres
    /// ([`ae_render_abi::module::audio::distance_gain`]).
    pub fn gain(self, d: f32) -> f32 {
        ae_render_abi::module::audio::distance_gain(d, self.near, self.far)
    }
}

/// Where air's absorption reaches about 3 dB: (distance in metres, cutoff
/// in Hz), from ISO 9613-1 at 20 °C and 50 % relative humidity
/// (docs/hrtf-research.md § 3: 159, 105, 29.7, 9.9, 4.7 and 2.7 dB/km at
/// 10, 8, 4, 2, 1 and 0.5 kHz; that transcription is unverified).
const AIR: [(f32, f32); 6] = [
    (18.9, 10_000.0),
    (28.6, 8_000.0),
    (101.0, 4_000.0),
    (303.0, 2_000.0),
    (638.0, 1_000.0),
    (1111.0, 500.0),
];
/// The air is a tenth as thick as the table's: its absorption at `d`
/// metres is the table's at `AIR_SCALE · d`. Real air took most of a far
/// battle's highs (2 kHz at 300 m) and left it silent from an RTS camera;
/// Recoil's default (`snd_airAbsorption` 0.1 on OpenAL's) is as light.
pub const AIR_SCALE: f32 = 0.1;
/// No filter when the cutoff would be above this.
const OPEN: f32 = 20_000.0;
/// The cutoff never falls below this.
const FLOOR: f32 = 100.0;

/// The air's low-pass cutoff at distance `d` (Hz): log-log between the
/// [`AIR`] points at `AIR_SCALE · d`, the end segments extended; `None`
/// past [`OPEN`] (near sources are not filtered).
pub fn air_cutoff(d: f32) -> Option<f32> {
    if d.is_nan() || d <= 0.0 {
        return None;
    }
    let d = d * AIR_SCALE;
    let k = AIR.windows(2).position(|w| d < w[1].0).unwrap_or(AIR.len() - 2);
    let ((d0, f0), (d1, f1)) = (AIR[k], AIR[k + 1]);
    let t = (d / d0).ln() / (d1 / d0).ln();
    let fc = f0 * (f1 / f0).powf(t);
    (fc < OPEN).then_some(fc.max(FLOOR))
}

/// The one-pole low-pass's coefficient for distance `d`: `y += a·(x − y)`,
/// `a = 1 − exp(−2π·fc/fs)`; 1 passes everything.
pub fn air_coefficient(d: f32) -> f32 {
    match air_cutoff(d) {
        Some(fc) => 1.0 - (-std::f32::consts::TAU * fc / RATE as f32).exp(),
        None => 1.0,
    }
}

/// The one-pole coefficient of a `Play`'s own cutoff `fc` (Hz, such as a
/// sound muffled under water): 1 (none) for 0 or less, not finite, or at
/// [`OPEN`] and above; never below [`FLOOR`]. A voice is filtered by the
/// lower of this and the air's ([`air_coefficient`]).
pub fn cutoff_coefficient(fc: f32) -> f32 {
    if !(fc > 0.0 && fc < OPEN) {
        return 1.0;
    }
    1.0 - (-std::f32::consts::TAU * fc.max(FLOOR) / RATE as f32).exp()
}

/// Equal-power pan of a direction in the listener's frame: the left and
/// right gains, `cos(p·π/2)` and `sin(p·π/2)`, `p = (1 + x) / 2`.
pub fn pan(dir: V3) -> (f32, f32) {
    let p = ((1.0 + dir[0]) * 0.5).clamp(0.0, 1.0);
    let (s, c) = (p * std::f32::consts::FRAC_PI_2).sin_cos();
    (c, s)
}
