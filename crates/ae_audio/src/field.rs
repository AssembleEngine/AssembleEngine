//! The ambisonic field that carries the positioned voices past the nearest
//! (docs/PLAN.md § Sound, The mix): first order, ambiX channel order and
//! normalisation (ACN, SN3D: W, Y, Z, X; X front, Y left, Z up).
//!
//! Each voice is encoded from its direction in its listener's frame, so the
//! listener's turn is already in the encode: there is no separate rotation
//! (instances have a listener each, and a reload has two). The encode gains
//! ramp across the frame from last frame's direction and distance gain to
//! this frame's.
//!
//! The field is decoded to 8 virtual speakers at the cube's corners with
//! max-rE weights, `s_l = (1/8)·[W + 3·g1·(X·v_x + Y·v_y + Z·v_z)]`,
//! `g1 = 1/√3`; on headphones each speaker feed goes through `hrtf` at its
//! fixed direction with its own history, on speakers the field is decoded
//! to two virtual cardioids at ±90°, `L = (W + Y) / 2`, `R = (W − Y) / 2`.
//! [`HRTF_GAIN`] and [`PAN_GAIN`] match the field's level to a voice's
//! (`field_tests.rs`, the level match).

use crate::space::V3;
use crate::{BUSES, FRAME};

/// The virtual speakers.
pub const SPEAKERS: usize = 8;
/// W, Y, Z, X.
pub const CHANNELS: usize = 4;
/// Frames a bus's field is decoded after its last voice: this one and one
/// of silence, which plays out the speakers' convolution tails.
const LIVE: u8 = 2;
/// `3·g1` with max-rE's `g1 = 1/√3`.
const ORDER1: f32 = 1.732_050_8;
/// The binaural decode's gain: a voice through the field has the energy
/// it has through `hrtf`, on the mean over directions (measured, the level
/// match test).
pub const HRTF_GAIN: f32 = 1.479;
/// The stereo decode's gain: the cardioids' mean energy over the sphere is
/// 2/3 of the equal-power pan's, so `√1.5`.
pub const PAN_GAIN: f32 = 1.224_744_9;

/// A unit direction in `hrtf`'s frame (x right, y up, z back) as the
/// encode gains W, Y, Z, X.
pub fn encode(dir: V3) -> [f32; CHANNELS] {
    [1.0, -dir[0], dir[1], -dir[2]]
}

/// The speakers' directions in `hrtf`'s frame: the cube's corners.
pub fn speakers() -> [V3; SPEAKERS] {
    let c = 1.0 / 3.0f32.sqrt();
    std::array::from_fn(|l| {
        let s = |bit: usize| if l & (1 << bit) != 0 { c } else { -c };
        [s(0), s(1), s(2)]
    })
}

/// Speaker `v`'s weights on W, Y, Z, X.
pub fn weights(v: V3) -> [f32; CHANNELS] {
    let e = encode(v);
    let k = 1.0 / SPEAKERS as f32;
    [k, k * ORDER1 * e[1], k * ORDER1 * e[2], k * ORDER1 * e[3]]
}

/// The speaker feeds of one direction, for the pure decode tests: `dot`
/// of the weights and the encode.
pub fn feeds(dir: V3) -> [f32; SPEAKERS] {
    let e = encode(dir);
    speakers().map(|v| {
        let w = weights(v);
        w[0] * e[0] + w[1] * e[1] + w[2] * e[2] + w[3] * e[3]
    })
}

/// One field per bus: its channels for this frame, and how long it stays
/// live.
pub(crate) struct Field {
    /// Per bus, the channels W, Y, Z, X of [`FRAME`] samples each.
    channels: Vec<f32>,
    live: [u8; BUSES],
    /// The bus's last decode went through `hrtf` (the speakers' histories
    /// hold it); otherwise they are cleared before the next. Idle frames
    /// leave it set: the tail frame fed the histories 512 zeros, which is
    /// all they hold (257 taps).
    warm: [bool; BUSES],
}

impl Field {
    pub fn new() -> Self {
        Self {
            channels: vec![0.0; BUSES * CHANNELS * FRAME],
            live: [0; BUSES],
            warm: [false; BUSES],
        }
    }

    /// Add mono `source` on `bus`, its encode ramping across the frame from
    /// `from` (a direction and a gain) to `to`.
    pub fn add(&mut self, bus: usize, source: &[f32], from: (V3, f32), to: (V3, f32)) {
        if from.1 == 0.0 && to.1 == 0.0 {
            return;
        }
        self.live[bus] = LIVE;
        let a = encode(from.0).map(|e| e * from.1);
        let b = encode(to.0).map(|e| e * to.1);
        let step = 1.0 / (FRAME - 1) as f32;
        let ch = &mut self.channels[bus * CHANNELS * FRAME..(bus + 1) * CHANNELS * FRAME];
        let (w, rest) = ch.split_at_mut(FRAME);
        let (y, rest) = rest.split_at_mut(FRAME);
        let (z, x) = rest.split_at_mut(FRAME);
        for (i, &s) in source.iter().enumerate() {
            let t = i as f32 * step;
            w[i] += s * (a[0] + (b[0] - a[0]) * t);
            y[i] += s * (a[1] + (b[1] - a[1]) * t);
            z[i] += s * (a[2] + (b[2] - a[2]) * t);
            x[i] += s * (a[3] + (b[3] - a[3]) * t);
        }
    }

    /// Whether `bus` is decoded this frame (counts the frame).
    pub fn take(&mut self, bus: usize) -> bool {
        if self.live[bus] == 0 {
            return false;
        }
        self.live[bus] -= 1;
        true
    }

    /// Whether the speakers' histories of `bus` must be cleared before a
    /// binaural decode; marks the bus decoded that way (`binaural`) or not.
    pub fn warm(&mut self, bus: usize, binaural: bool) -> bool {
        std::mem::replace(&mut self.warm[bus], binaural)
    }

    /// Speaker `v`'s feed of `bus` into `out`.
    pub fn feed(&self, bus: usize, v: V3, out: &mut [f32]) {
        let k = weights(v);
        let ch = self.channel(bus);
        for (i, o) in out.iter_mut().enumerate() {
            *o = k[0] * ch[i] + k[1] * ch[FRAME + i] + k[2] * ch[2 * FRAME + i] + k[3] * ch[3 * FRAME + i];
        }
    }

    /// The stereo decode of `bus`, added into the interleaved `out`.
    pub fn stereo(&self, bus: usize, out: &mut [f32]) {
        let ch = self.channel(bus);
        let g = 0.5 * PAN_GAIN;
        for (i, o) in out.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let (w, y) = (ch[i], ch[FRAME + i]);
            o[0] += g * (w + y);
            o[1] += g * (w - y);
        }
    }

    /// Empty `bus`'s channels for the next frame.
    pub fn clear(&mut self, bus: usize) {
        self.channels[bus * CHANNELS * FRAME..(bus + 1) * CHANNELS * FRAME].fill(0.0);
    }

    fn channel(&self, bus: usize) -> &[f32] {
        &self.channels[bus * CHANNELS * FRAME..(bus + 1) * CHANNELS * FRAME]
    }
}
