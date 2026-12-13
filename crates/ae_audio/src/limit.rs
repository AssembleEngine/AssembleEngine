//! The end of the mix: a look-ahead peak limiter, then a soft clip above
//! its ceiling for what is left (docs/PLAN.md § Sound, The mix, Buses and
//! the end).
//!
//! Each stereo sample's target gain is `ceiling / peak` (1 when the peak is
//! under the ceiling). The gain applied is the minimum of the targets over
//! the last [`AHEAD`] samples (a hold), released upward exponentially
//! ([`RELEASE`]), then averaged over [`AHEAD`] samples (a box filter: the
//! attack, a linear ramp down over the look-ahead), and it is applied to
//! the sample [`DELAY`] samples back. Every gain the average takes in was
//! held at or below that sample's own target, so the output's peak stays
//! at or under the ceiling (to rounding); the soft clip catches the
//! rounding and anything not finite is zeroed before it reaches the state.
//!
//! Below the ceiling the gain is exactly 1 and the soft clip is the
//! identity, so a quiet mix comes out bit-identical, [`DELAY`] samples
//! late (after a loud passage, once the release has come back to 1).
//!
//! Typical values after Giannoulis, Massberg and Reiss (JAES 60(6), 2012;
//! not fetched), not tuned by ear.

use crate::RATE;

/// The ceiling: −1 dBFS.
pub const CEILING: f32 = 0.891_250_9;
/// The look-ahead window in samples (2 ms at 48 kHz).
pub const AHEAD: usize = 96;
/// The output's delay in samples: the window less the sample itself.
pub const DELAY: usize = AHEAD - 1;
/// The release's time constant in seconds.
pub const RELEASE: f32 = 0.1;

pub(crate) struct Limiter {
    /// The last [`AHEAD`] stereo samples, a ring.
    delay: [[f32; 2]; AHEAD],
    /// The last [`AHEAD`] targets and released gains, rings.
    targets: [f32; AHEAD],
    released: [f32; AHEAD],
    at: usize,
    /// The released gain, and what it moves toward the held gain each
    /// sample.
    gain: f32,
    release: f32,
}

impl Limiter {
    pub fn new() -> Self {
        Self {
            delay: [[0.0; 2]; AHEAD],
            targets: [1.0; AHEAD],
            released: [1.0; AHEAD],
            at: 0,
            gain: 1.0,
            release: 1.0 - (-1.0 / (RELEASE * RATE as f32)).exp(),
        }
    }

    /// Limit the interleaved stereo `frame` in place (it comes out
    /// [`DELAY`] samples late).
    pub fn process(&mut self, frame: &mut [f32]) {
        for s in frame.as_chunks_mut::<2>().0 {
            let x = [finite(s[0]), finite(s[1])];
            let peak = x[0].abs().max(x[1].abs());
            let target = if peak > CEILING { CEILING / peak } else { 1.0 };
            self.delay[self.at] = x;
            self.targets[self.at] = target;
            let held = self.targets.iter().fold(1.0f32, |m, &t| m.min(t));
            self.gain = if held <= self.gain {
                held
            } else {
                // Once a step rounds to nothing (about 1.4e-4 under 1), the
                // held gain is taken, so the release reaches 1 exactly.
                let up = self.gain + (held - self.gain) * self.release;
                if up == self.gain { held } else { up }
            };
            self.released[self.at] = self.gain;
            let g = self.released.iter().sum::<f32>() / AHEAD as f32;
            self.at = (self.at + 1) % AHEAD;
            // The oldest sample in the ring: `DELAY` back. Its own target
            // bounds the mean already; the `min` keeps the sum's rounding
            // from lifting it.
            let out = self.delay[self.at];
            let g = g.min(self.targets[self.at]);
            s[0] = soft_clip(out[0] * g);
            s[1] = soft_clip(out[1] * g);
        }
    }

    /// Back to silence and unity gain (a frame panicked mid-way).
    pub fn reset(&mut self) {
        let release = self.release;
        *self = Self::new();
        self.release = release;
    }
}

fn finite(s: f32) -> f32 {
    if s.is_finite() { s } else { 0.0 }
}

/// The identity up to the ceiling; above it, a `tanh` knee that stays
/// under 1.
pub fn soft_clip(x: f32) -> f32 {
    let a = x.abs();
    if a <= CEILING {
        return x;
    }
    let room = 1.0 - CEILING;
    (CEILING + room * ((a - CEILING) / room).tanh()).copysign(x)
}
