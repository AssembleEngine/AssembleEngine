//! The end of the mix: a look-ahead peak limiter, then a soft clip above
//! its ceiling for what is left (docs/PLAN.md § Sound, The mix, Buses and
//! the end).
//!
//! The music and the effects (every other bus) each have a gain of their
//! own, so a battle never turns the music down: the effects are fitted into
//! the room the music leaves under the ceiling, and the music is only held
//! to [`MUSIC_CEILING`], so that there is always room.
//!
//! The user's volumes of the effects come after their limiting: the gain is
//! found from the effects at full volume (`full`) and applied to them as
//! turned down. Before it, half the volume of a battle that is over the
//! ceiling twice would be no quieter.
//!
//! Each stereo sample's target gain is `room / peak` (1 when the peak is
//! under the room). The gain applied is the minimum of the targets over
//! the last [`AHEAD`] samples (a hold), released upward exponentially
//! ([`RELEASE`]), then averaged over [`AHEAD`] samples (a box filter: the
//! attack, a linear ramp down over the look-ahead), and it is applied to
//! the sample [`DELAY`] samples back. Every gain the average takes in was
//! held at or below that sample's own target, so the output's peak stays
//! at or under the ceiling (to rounding); the soft clip catches the
//! rounding and anything not finite is zeroed before it reaches the state.
//!
//! While everything fits, both gains are exactly 1 and the soft clip is the
//! identity, so a quiet mix comes out bit-identical, [`DELAY`] samples
//! late (after a loud passage, once the release has come back to 1).
//!
//! Typical values after Giannoulis, Massberg and Reiss (JAES 60(6), 2012;
//! not fetched), not tuned by ear.

use crate::RATE;

/// The ceiling: −1 dBFS.
pub const CEILING: f32 = 0.891_250_9;
/// The music's own ceiling: −4 dBFS. What is left over it, at least 0.26, is
/// the effects'.
pub const MUSIC_CEILING: f32 = 0.630_957_4;
/// The look-ahead window in samples (2 ms at 48 kHz).
pub const AHEAD: usize = 96;
/// The output's delay in samples: the window less the sample itself.
pub const DELAY: usize = AHEAD - 1;
/// The release's time constant in seconds.
pub const RELEASE: f32 = 0.1;

/// A gain that keeps one part of the mix at or under its targets.
struct Gain {
    /// The last [`AHEAD`] targets and released gains, rings.
    targets: [f32; AHEAD],
    released: [f32; AHEAD],
    /// The released gain, and what it moves toward the held gain each
    /// sample.
    gain: f32,
    release: f32,
    /// Samples since a target or a gain was under 1: at [`AHEAD`] both
    /// rings are all 1, and stay so.
    rest: usize,
}

impl Gain {
    fn new() -> Self {
        Self {
            targets: [1.0; AHEAD],
            released: [1.0; AHEAD],
            gain: 1.0,
            release: 1.0 - (-1.0 / (RELEASE * RATE as f32)).exp(),
            rest: AHEAD,
        }
    }

    /// Takes the newest sample's target, at `at` in the rings; the gain of
    /// the oldest one.
    fn next(&mut self, at: usize, target: f32) -> f32 {
        if target >= 1.0 && self.gain >= 1.0 {
            if self.rest >= AHEAD {
                return 1.0;
            }
            self.rest += 1;
        } else {
            self.rest = 0;
        }
        self.targets[at] = target;
        let held = self.targets.iter().fold(1.0f32, |m, &t| m.min(t));
        self.gain = if held <= self.gain {
            held
        } else {
            // Once a step rounds to nothing (about 1.4e-4 under 1), the
            // held gain is taken, so the release reaches 1 exactly.
            let up = self.gain + (held - self.gain) * self.release;
            if up == self.gain { held } else { up }
        };
        self.released[at] = self.gain;
        let g = self.released.iter().sum::<f32>() / AHEAD as f32;
        // The oldest sample's own target bounds the mean already; the `min`
        // keeps the sum's rounding from lifting it.
        g.min(self.targets[(at + 1) % AHEAD])
    }
}

pub(crate) struct Limiter {
    /// The last [`AHEAD`] stereo samples of the effects and of the music,
    /// rings.
    effects: [[f32; 2]; AHEAD],
    music: [[f32; 2]; AHEAD],
    at: usize,
    effects_gain: Gain,
    music_gain: Gain,
}

impl Limiter {
    pub fn new() -> Self {
        Self {
            effects: [[0.0; 2]; AHEAD],
            music: [[0.0; 2]; AHEAD],
            at: 0,
            effects_gain: Gain::new(),
            music_gain: Gain::new(),
        }
    }

    /// The interleaved stereo effects in `frame`, at the user's volumes, and
    /// the `music`, limited and summed into `frame` (they come out [`DELAY`]
    /// samples late). `full` is what the effects reach at full volume, at
    /// least `frame`'s magnitudes: each sample's buses' magnitudes, summed.
    pub fn process(&mut self, frame: &mut [f32], full: &[f32], music: &[f32]) {
        let others = full.as_chunks::<2>().0.iter().zip(music.as_chunks::<2>().0);
        for (s, (full, m)) in frame.as_chunks_mut::<2>().0.iter_mut().zip(others) {
            let x = [finite(s[0]), finite(s[1])];
            let full = [finite(full[0]), finite(full[1])];
            let m = [finite(m[0]), finite(m[1])];
            let peak = m[0].abs().max(m[1].abs());
            let music_target = if peak > MUSIC_CEILING {
                MUSIC_CEILING / peak
            } else {
                1.0
            };
            let mut target = 1.0f32;
            for ((x, full), m) in x.into_iter().zip(full).zip(m) {
                // The music pushing the same way takes its part. Pushing the
                // other way it is not counted on: its gain may lower it.
                let taken = if x * m > 0.0 { m.abs().min(MUSIC_CEILING) } else { 0.0 };
                let room = CEILING - taken;
                if full > room {
                    target = target.min(room / full);
                }
            }
            self.effects[self.at] = x;
            self.music[self.at] = m;
            let g = self.effects_gain.next(self.at, target);
            let gm = self.music_gain.next(self.at, music_target);
            // The oldest sample in the rings: `DELAY` back.
            self.at = (self.at + 1) % AHEAD;
            let (x, m) = (self.effects[self.at], self.music[self.at]);
            s[0] = soft_clip(x[0] * g + m[0] * gm);
            s[1] = soft_clip(x[1] * g + m[1] * gm);
        }
    }

    /// Back to silence and unity gain (a frame panicked mid-way).
    pub fn reset(&mut self) {
        *self = Self::new();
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
