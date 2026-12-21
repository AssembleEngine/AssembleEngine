//! The units' poses on the GPU (docs/animation.md §9, §12): the clip
//! table's and the animation table's layouts, the clip table's packer, and
//! a CPU reference of `shaders/units_pose.comp` over the same words.
//!
//! This file uses `std` only: the engine's GPU test includes it
//! (`crates/ae_render/tests/skirmish.rs`) to check the shader against the
//! reference on the buffers it probed. Its host tests are in
//! `pose_tests.rs`.
//!
//! **The clip table** (`u32` words, read as `vec4`s where aligned):
//! * words `0..MAX_CLASSES`: per unit class its model's block ([`NO_MODEL`]:
//!   none);
//! * per model, a block (from a multiple of 4): `bones, clips, 0, 0`; per
//!   bone its rest TRS as 3 `vec4`s (translation, 0; rotation xyzw; scale,
//!   0); each clip's duration (padded to 4 words); per (clip, bone) a
//!   directory entry `(first word, keys | presence << 24)` (keys 0: no
//!   track; padded to 4 words); then each track: its key times, padded to a
//!   multiple of [`KEY_WORDS`], its keys (`ae_model::Key`: position, time;
//!   rotation; scale, flags), and one zero key (a padding record, so tracks
//!   are not at power-of-two strides).
//!
//! **The animation table** (`uvec4` cells): per posed unit a slot of
//! [`slot_cells`] cells (its `pose` attribute is the slot's first cell):
//! per layer [`LAYER_CELLS`] cells ([`layer_cells`]), then the bone map,
//! a `u16` per bone ([`NO_RECORD`]: not custom), 8 to a cell. After the
//! slots (from `pool`), the custom records, [`RECORD_CELLS`] each: per
//! channel (rotation, translation, scale) its segment with its speed
//! profile solved on the CPU ([`Channel`]), then the fade.
//!
//! Frames are the low 32 bits of the sim's; a difference is taken wrapping
//! and signed, and a frame before an anchor is at its anchor (local time 0),
//! as in `ae_sdk::anim::motion::local_seconds`.

// `!(x > 0.0)` is meant: NaN counts as not positive, as in `ae_sdk`'s
// motion.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

pub const MAX_CLASSES: usize = 128;
/// A class without a model in the clip table.
pub const NO_MODEL: u32 = u32::MAX;
/// Words of a key.
pub const KEY_WORDS: usize = 12;
pub const LAYERS: usize = 4;
/// Cells of a layer: `(anchor, w_anchor, start_at, speed)`, `(w_from,
/// w_to, w_seconds, clip | mode << 16 | kind << 24)`.
pub const LAYER_CELLS: usize = 2;
/// A bone map entry of a bone that is not custom.
pub const NO_RECORD: u32 = 0xffff;
/// Cells of a custom record: 5 per channel, then the fade.
pub const RECORD_CELLS: usize = 16;
pub const CHANNEL_CELLS: usize = 5;
/// The bit of a channel's kind word set when the record is released.
pub const RELEASED: u32 = 1 << 8;
/// No parent (the engine's bone table).
pub const ROOT: u32 = u32::MAX;

/// `ae_render_abi::module::model`'s queries.
pub mod op {
    pub const INFO: u32 = 0;
    pub const CLIP: u32 = 1;
    pub const BONE: u32 = 3;
    pub const TRACK: u32 = 4;
}

/// `ae_sdk::anim`'s constants the GPU follows.
pub mod anim {
    pub const MODE_PING_PONG: u32 = 1;
    pub const MODE_ONCE: u32 = 2;
    pub const KIND_ADDITIVE: u32 = 1;
    pub const SEGMENT_NONE: u32 = 0;
    pub const SEGMENT_SPIN: u32 = 2;
    pub const PRESENCE_T: u32 = 1;
    pub const PRESENCE_R: u32 = 2;
    pub const PRESENCE_S: u32 = 4;
}

pub type Cell = [u32; 4];

/// Cells of a slot whose model has at most `max_bones` bones.
pub const fn slot_cells(max_bones: u32) -> usize {
    LAYERS * LAYER_CELLS + (max_bones as usize).div_ceil(8)
}

/// One layer's cells (`ae_sdk::anim::Layer`'s fields).
#[allow(clippy::too_many_arguments)]
pub fn layer_cells(
    anchor: u64,
    w_anchor: u64,
    start_at: f32,
    speed: f32,
    w: [f32; 3],
    clip: u16,
    mode: u8,
    kind: u8,
) -> [Cell; LAYER_CELLS] {
    [
        [anchor as u32, w_anchor as u32, start_at.to_bits(), speed.to_bits()],
        [
            w[0].to_bits(),
            w[1].to_bits(),
            w[2].to_bits(),
            clip as u32 | (mode as u32) << 16 | (kind as u32) << 24,
        ],
    ]
}

/// A custom channel as the GPU reads it: a segment (`ae_sdk::anim::Segment`)
/// with its speed profile solved (`motion::Plan`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Channel {
    pub anchor: u64,
    pub kind: u8,
    /// Frames from the anchor to the end frame (`u32::MAX`: a spin).
    pub end: u32,
    pub length: f32,
    pub start: [f32; 4],
    pub dir: [f32; 3],
    pub v0: f32,
    pub peak: f32,
    pub a1: f32,
    pub t1: f32,
    pub d1: f32,
    pub t2: f32,
    pub d2: f32,
    pub a3: f32,
    pub t3: f32,
}

impl Channel {
    pub fn cells(&self, released: bool) -> [Cell; CHANNEL_CELLS] {
        let b = f32::to_bits;
        let kind = self.kind as u32 | if released { RELEASED } else { 0 };
        // A spin's infinite length and cruise are not uploaded: its kind
        // says it has no end.
        let finite = |v: f32| if v.is_finite() { v } else { 0.0 };
        [
            [self.anchor as u32, kind, self.end, b(finite(self.length))],
            self.start.map(b),
            [b(self.dir[0]), b(self.dir[1]), b(self.dir[2]), b(self.v0)],
            [b(self.peak), b(self.a1), b(self.t1), b(self.d1)],
            [b(finite(self.t2)), b(finite(self.d2)), b(self.a3), b(self.t3)],
        ]
    }
}

/// A custom record's cells: its channels and its fade (`fade_anchor`,
/// `w_from`, `w_to`, `fade` seconds).
pub fn record_cells(channels: &[Channel; 3], released: bool, fade: (u64, f32, f32, f32)) -> [Cell; RECORD_CELLS] {
    let mut r = [[0; 4]; RECORD_CELLS];
    for (c, ch) in channels.iter().enumerate() {
        r[c * CHANNEL_CELLS..(c + 1) * CHANNEL_CELLS].copy_from_slice(&ch.cells(released));
    }
    r[3 * CHANNEL_CELLS] = [fade.0 as u32, fade.1.to_bits(), fade.2.to_bits(), fade.3.to_bits()];
    r
}

/// A model query: `(op, model, args, cap)` → the answer's words (`None`:
/// no such model).
pub type Query<'a> = dyn FnMut(u32, u64, &[u32], usize) -> Option<Vec<u32>> + 'a;

/// The clip table for the unit classes' models (`classes[c]`: the model id
/// class `c` is posed with, 0: none).
pub fn pack_clips(classes: &[u64], query: &mut Query<'_>) -> Vec<u32> {
    let mut t = vec![NO_MODEL; MAX_CLASSES];
    let mut packed: Vec<(u64, u32)> = Vec::new();
    for (c, &model) in classes.iter().enumerate().take(MAX_CLASSES) {
        if model == 0 {
            continue;
        }
        if let Some(&(_, base)) = packed.iter().find(|p| p.0 == model) {
            t[c] = base;
            continue;
        }
        let mark = t.len();
        match pack_model(&mut t, model, query) {
            Some(base) => {
                packed.push((model, base));
                t[c] = base;
            }
            None => t.truncate(mark),
        }
    }
    t
}

/// The duration of the first clip of class `class`'s model in table `t`
/// ([`pack_clips`]'s), if it has one.
pub fn first_clip_seconds(t: &[u32], class: u32) -> Option<f32> {
    let base = *t.get(class as usize).filter(|&&b| b != NO_MODEL)? as usize;
    let (bones, clips) = (*t.get(base)? as usize, *t.get(base + 1)?);
    (clips > 0).then_some(f32::from_bits(*t.get(base + 4 + 12 * bones)?))
}

fn pad4(t: &mut Vec<u32>) {
    t.resize(t.len().next_multiple_of(4), 0);
}

fn pack_model(t: &mut Vec<u32>, model: u64, query: &mut Query<'_>) -> Option<u32> {
    let info = query(op::INFO, model, &[], 9)?;
    let (bones, clips) = (*info.first()? as usize, *info.get(1)? as usize);
    pad4(t);
    let base = t.len() as u32;
    t.extend([bones as u32, clips as u32, 0, 0]);
    for b in 0..bones {
        let r = query(op::BONE, model, &[b as u32], 11)?;
        if r.len() < 11 {
            return None;
        }
        t.extend([r[1], r[2], r[3], 0, r[4], r[5], r[6], r[7], r[8], r[9], r[10], 0]);
    }
    for c in 0..clips {
        let r = query(op::CLIP, model, &[c as u32 + 1], 2)?;
        t.push(r.first().copied().unwrap_or(0));
    }
    pad4(t);
    let dir = t.len();
    t.resize(dir + 2 * clips * bones, 0);
    pad4(t);
    for c in 0..clips {
        for b in 0..bones {
            let args = [c as u32 + 1, b as u32];
            let head = query(op::TRACK, model, &args, 2)?;
            let (presence, keys) = (head.first().copied()?, head.get(1).copied()? as usize);
            if keys == 0 {
                continue;
            }
            let r = query(op::TRACK, model, &args, 2 + KEY_WORDS * keys)?;
            if r.len() < 2 + KEY_WORDS * keys {
                return None;
            }
            let at = t.len();
            let words = &r[2..2 + KEY_WORDS * keys];
            t.extend(words.as_chunks::<KEY_WORDS>().0.iter().map(|k| k[3]));
            t.resize(at + keys.next_multiple_of(KEY_WORDS), 0);
            t.extend_from_slice(words);
            t.extend([0; KEY_WORDS]);
            let e = dir + 2 * (c * bones + b);
            t[e] = at as u32;
            t[e + 1] = keys as u32 | presence << 24;
        }
    }
    Some(base)
}

// ---------------------------------------------------------------------
// The CPU reference of units_pose.comp. Affine transforms are 3x4, rows
// first (the palette's layout): `m[4 * r + c]`, translation in column 3.

pub type Rows = [f32; 12];
pub const IDENTITY: Rows = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Trs {
    pub t: [f32; 3],
    pub r: [f32; 4],
    pub s: [f32; 3],
}

/// What a frame's pose takes besides the unit (the frame block's).
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    /// The frame drawn from (the stream's tick - 1), its low 32 bits.
    pub now: u32,
    /// How far past it.
    pub frac: f32,
    pub frame_seconds: f32,
    /// The first cell of the custom records.
    pub pool: u32,
}

/// A unit's model as the engine's tables give it (`ModelClass.pose` and
/// `.cmd.w`).
#[derive(Clone, Copy, Debug)]
pub struct ModelPose {
    /// The first bone's and joint's `vec4` in the engine's table.
    pub first_bone: u32,
    pub bones: u32,
    pub first_joint: u32,
    pub joints: u32,
}

pub fn mul(a: &Rows, b: &Rows) -> Rows {
    let mut c = [0.0; 12];
    for i in 0..3 {
        for k in 0..4 {
            c[4 * i + k] = a[4 * i] * b[k] + a[4 * i + 1] * b[4 + k] + a[4 * i + 2] * b[8 + k];
        }
        c[4 * i + 3] += a[4 * i + 3];
    }
    c
}

pub fn trs_rows(p: &Trs) -> Rows {
    let [x, y, z, w] = p.r;
    let s = p.s;
    let (x2, y2, z2) = (x + x, y + y, z + z);
    let (xx, yy, zz) = (x * x2, y * y2, z * z2);
    let (xy, xz, yz) = (x * y2, x * z2, y * z2);
    let (wx, wy, wz) = (w * x2, w * y2, w * z2);
    [
        (1.0 - (yy + zz)) * s[0],
        (xy - wz) * s[1],
        (xz + wy) * s[2],
        p.t[0],
        (xy + wz) * s[0],
        (1.0 - (xx + zz)) * s[1],
        (yz - wx) * s[2],
        p.t[1],
        (xz - wy) * s[0],
        (yz + wx) * s[1],
        (1.0 - (xx + yy)) * s[2],
        p.t[2],
    ]
}

fn dot4(a: [f32; 4], b: [f32; 4]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

pub fn qnorm(q: [f32; 4]) -> [f32; 4] {
    let l = dot4(q, q).sqrt();
    if l > 0.0 {
        q.map(|v| v / l)
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

/// From `a` to `b` by `s`, the short way, normalised.
pub fn nlerp(a: [f32; 4], b: [f32; 4], s: f32) -> [f32; 4] {
    let b = if dot4(a, b) < 0.0 { b.map(|v| -v) } else { b };
    qnorm(std::array::from_fn(|k| a[k] + (b[k] - a[k]) * s))
}

/// Spherical, the short way.
pub fn slerp(a: [f32; 4], b: [f32; 4], s: f32) -> [f32; 4] {
    let mut d = dot4(a, b);
    let b = if d < 0.0 {
        d = -d;
        b.map(|v| -v)
    } else {
        b
    };
    if d > 0.9995 {
        return nlerp(a, b, s);
    }
    let th = d.min(1.0).acos();
    let (wa, wb) = (((1.0 - s) * th).sin() / th.sin(), (s * th).sin() / th.sin());
    qnorm(std::array::from_fn(|k| a[k] * wa + b[k] * wb))
}

pub fn qmul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}

fn qconj(q: [f32; 4]) -> [f32; 4] {
    [-q[0], -q[1], -q[2], q[3]]
}

fn mix3(a: [f32; 3], b: [f32; 3], s: f32) -> [f32; 3] {
    std::array::from_fn(|k| a[k] + (b[k] - a[k]) * s)
}

/// Seconds from `anchor` to `now + frac` (0 before the anchor).
pub fn local(now: u32, frac: f32, anchor: u32, fs: f32) -> f32 {
    let d = now.wrapping_sub(anchor) as i32;
    if d < 0 { 0.0 } else { d as f32 * fs + frac * fs }
}

/// A weight ramp (`motion::weight`).
pub fn weight(from: f32, to: f32, anchor: u32, seconds: f32, f: &Frame) -> f32 {
    if !(seconds > 0.0) {
        return to;
    }
    let t = local(f.now, f.frac, anchor, f.frame_seconds) / seconds;
    if t >= 1.0 { to } else { from + (to - from) * t }
}

/// `t` seconds into a clip `duration` long as `mode` plays it.
pub fn wrap_time(mode: u32, t: f32, duration: f32) -> f32 {
    if !(duration > 0.0) {
        return 0.0;
    }
    match mode {
        anim::MODE_ONCE => t.clamp(0.0, duration),
        anim::MODE_PING_PONG => {
            let p = 2.0 * duration;
            let u = t - p * (t / p).floor();
            if u > duration { p - u } else { u }
        }
        _ => t - duration * (t / duration).floor(),
    }
}

fn f(w: u32) -> f32 {
    f32::from_bits(w)
}

/// The key of a track (from `at`, `n` keys) at clip time `t`.
pub fn sample(clips: &[u32], at: usize, n: usize, t: f32) -> Trs {
    let keys = at + n.next_multiple_of(KEY_WORDS);
    let key = |i: usize| {
        let k = &clips[keys + KEY_WORDS * i..keys + KEY_WORDS * (i + 1)];
        Trs {
            t: [f(k[0]), f(k[1]), f(k[2])],
            r: [f(k[4]), f(k[5]), f(k[6]), f(k[7])],
            s: [f(k[8]), f(k[9]), f(k[10])],
        }
    };
    let time = |i: usize| f(clips[at + i]);
    if n == 1 || t <= time(0) {
        return key(0);
    }
    let (mut lo, mut hi) = (0usize, n - 1);
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if time(mid) <= t {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    if lo == n - 1 {
        return key(lo);
    }
    let span = time(lo + 1) - time(lo);
    let s = if span > 0.0 {
        ((t - time(lo)) / span).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let (a, b) = (key(lo), key(lo + 1));
    Trs {
        t: mix3(a.t, b.t, s),
        r: nlerp(a.r, b.r, s),
        s: mix3(a.s, b.s, s),
    }
}

/// A channel's distance along its path at `f` (`motion::Segment::distance`
/// over the solved plan).
pub fn distance(c: &[Cell], fr: &Frame) -> f32 {
    let (kind, end, length) = (c[0][1] & 0xff, c[0][2], f(c[0][3]));
    let [v0] = [f(c[2][3])];
    let [peak, a1, t1, d1] = c[3].map(f);
    let [t2, d2, a3, t3] = c[4].map(f);
    let d = fr.now.wrapping_sub(c[0][0]) as i32;
    let t = local(fr.now, fr.frac, c[0][0], fr.frame_seconds);
    if kind == anim::SEGMENT_SPIN {
        let s = if t < t1 {
            v0 * t + 0.5 * a1 * t * t
        } else {
            d1 + peak * (t - t1)
        };
        let tau = std::f32::consts::TAU;
        return s - tau * (s / tau).floor();
    }
    if d >= 0 && d as u32 >= end {
        return length;
    }
    if t < t1 {
        return v0 * t + 0.5 * a1 * t * t;
    }
    let u = t - t1;
    if u < t2 {
        return d1 + peak * u;
    }
    let w = u - t2;
    if w < t3 {
        return (d1 + d2 + peak * w - 0.5 * a3 * w * w).min(length);
    }
    length
}

/// A custom record's local transform at `fr` over the bone's rest.
pub fn custom_local(rec: &[Cell], rest: &Trs, fr: &Frame) -> Trs {
    let mut p = *rest;
    for c in 0..3 {
        let ch = &rec[c * CHANNEL_CELLS..(c + 1) * CHANNEL_CELLS];
        if ch[0][1] & 0xff == anim::SEGMENT_NONE {
            continue;
        }
        let s = distance(ch, fr);
        let start = ch[1].map(f);
        let dir = [f(ch[2][0]), f(ch[2][1]), f(ch[2][2])];
        match c {
            0 => {
                let (sn, cs) = ((s * 0.5).sin(), (s * 0.5).cos());
                p.r = qmul(start, [dir[0] * sn, dir[1] * sn, dir[2] * sn, cs]);
            }
            1 => p.t = std::array::from_fn(|k| start[k] + dir[k] * s),
            _ => p.s = std::array::from_fn(|k| start[k] + dir[k] * s),
        }
    }
    p
}

fn column(m: &Rows, c: usize) -> [f32; 3] {
    [m[c], m[4 + c], m[8 + c]]
}

fn len3(v: [f32; 3]) -> f32 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm3(v: [f32; 3]) -> [f32; 3] {
    let l = len3(v);
    if l > 0.0 { v.map(|x| x / l) } else { [0.0; 3] }
}

/// The rotation of a 3x3 (Gram–Schmidt on its columns) and its columns'
/// lengths (the third negative for a reflection).
pub fn rotation_and_lengths(m: &Rows) -> ([f32; 4], [f32; 3]) {
    let (c0, c1, c2) = (column(m, 0), column(m, 1), column(m, 2));
    let x = norm3(c0);
    let y = norm3(std::array::from_fn(|k| c1[k] - dot3(c1, x) * x[k]));
    let z = cross(x, y);
    let l2 = if dot3(z, c2) < 0.0 { -len3(c2) } else { len3(c2) };
    // The rotation's matrix has columns x, y, z.
    let (m00, m11, m22) = (x[0], y[1], z[2]);
    let tr = m00 + m11 + m22;
    let q = if tr > 0.0 {
        let s = (tr + 1.0).sqrt() * 2.0;
        [(y[2] - z[1]) / s, (z[0] - x[2]) / s, (x[1] - y[0]) / s, 0.25 * s]
    } else if m00 > m11 && m00 > m22 {
        let s = (1.0 + m00 - m11 - m22).sqrt() * 2.0;
        [0.25 * s, (y[0] + x[1]) / s, (z[0] + x[2]) / s, (y[2] - z[1]) / s]
    } else if m11 > m22 {
        let s = (1.0 + m11 - m00 - m22).sqrt() * 2.0;
        [(y[0] + x[1]) / s, 0.25 * s, (z[1] + y[2]) / s, (z[0] - x[2]) / s]
    } else {
        let s = (1.0 + m22 - m00 - m11).sqrt() * 2.0;
        [(z[0] + x[2]) / s, (z[1] + y[2]) / s, 0.25 * s, (x[1] - y[0]) / s]
    };
    (qnorm(q), [len3(c0), len3(c1), l2])
}

/// From `a` toward `b` by `w`: the 3x3s' rotations slerped, their columns'
/// lengths and the translations lerped (docs/animation.md §9.4).
pub fn blend(a: &Rows, b: &Rows, w: f32) -> Rows {
    let (qa, la) = rotation_and_lengths(a);
    let (qb, lb) = rotation_and_lengths(b);
    let q = slerp(qa, qb, w);
    let l = mix3(la, lb, w);
    // trs_rows scales the rotation's columns: the lengths are the scale.
    trs_rows(&Trs {
        t: mix3([a[3], a[7], a[11]], [b[3], b[7], b[11]], w),
        r: q,
        s: l,
    })
}

/// The pose of a unit: its bones' globals (model space) and its palette
/// (each joint's bone times its inverse bind), as units_pose.comp makes
/// them. `anim`: the engine's bone and joint table; `table`: the
/// animation table; `slot`: the unit's first cell; `base`: its model's
/// block in `clips`; `map_cells`: the bone map's cells.
#[allow(clippy::too_many_arguments)]
pub fn reference(
    clips: &[u32],
    anim: &[[f32; 4]],
    table: &[Cell],
    m: ModelPose,
    base: u32,
    slot: u32,
    fr: &Frame,
) -> (Vec<Rows>, Vec<Rows>) {
    let base = base as usize;
    let (bones, nclips) = (clips[base] as usize, clips[base + 1] as usize);
    let rest = |b: usize| {
        let r = &clips[base + 4 + 12 * b..base + 16 + 12 * b];
        Trs {
            t: [f(r[0]), f(r[1]), f(r[2])],
            r: [f(r[4]), f(r[5]), f(r[6]), f(r[7])],
            s: [f(r[8]), f(r[9]), f(r[10])],
        }
    };
    let durations = base + 4 + 12 * bones;
    let dir = durations + nclips.next_multiple_of(4);
    let bone_rows = |b: usize| -> Rows {
        let at = m.first_bone as usize + 4 * b;
        std::array::from_fn(|k| anim[at + k / 4][k % 4])
    };
    let parent = |b: usize| anim[m.first_bone as usize + 4 * b + 3][0].to_bits();
    let slot = slot as usize;
    let map_at = slot + LAYERS * LAYER_CELLS;
    let record = |b: usize| -> Option<&[Cell]> {
        let cell = table[map_at + b / 8];
        let e = (cell[(b % 8) / 2] >> (16 * (b % 2))) & 0xffff;
        if e == NO_RECORD {
            return None;
        }
        let at = fr.pool as usize + RECORD_CELLS * e as usize;
        Some(&table[at..at + RECORD_CELLS])
    };
    let released = |r: &[Cell]| r[0][1] & RELEASED != 0;
    // The layers that play: (clip, weight, clip time, kind).
    let mut layers = Vec::new();
    for l in 0..LAYERS {
        let (c0, c1) = (table[slot + LAYER_CELLS * l], table[slot + LAYER_CELLS * l + 1]);
        let clip = (c1[3] & 0xffff) as usize;
        if clip == 0 || clip > nclips {
            continue;
        }
        let w = weight(f(c1[0]), f(c1[1]), c0[1], f(c1[2]), fr).min(1.0);
        if !(w > 0.0) {
            continue;
        }
        let raw = f(c0[2]) + f(c0[3]) * local(fr.now, fr.frac, c0[0], fr.frame_seconds);
        let t = wrap_time((c1[3] >> 16) & 0xff, raw, f(clips[durations + clip - 1]));
        layers.push((clip - 1, w, t, c1[3] >> 24));
    }
    let mut g = vec![IDENTITY; m.bones as usize];
    for b in 0..(m.bones as usize).min(bones) {
        let mut p = rest(b);
        for &(clip, w, t, kind) in &layers {
            let e = dir + 2 * (clip * bones + b);
            let (at, n, presence) = (
                clips[e] as usize,
                (clips[e + 1] & 0xff_ffff) as usize,
                clips[e + 1] >> 24,
            );
            if n == 0 {
                continue;
            }
            let k = sample(clips, at, n, t);
            if kind == anim::KIND_ADDITIVE {
                let k0 = sample(clips, at, n, f32::NEG_INFINITY);
                if presence & anim::PRESENCE_T != 0 {
                    p.t = std::array::from_fn(|i| p.t[i] + (k.t[i] - k0.t[i]) * w);
                }
                if presence & anim::PRESENCE_R != 0 {
                    p.r = qnorm(qmul(p.r, nlerp([0.0, 0.0, 0.0, 1.0], qmul(qconj(k0.r), k.r), w)));
                }
                if presence & anim::PRESENCE_S != 0 {
                    p.s = std::array::from_fn(|i| {
                        let ratio = if k0.s[i] != 0.0 { k.s[i] / k0.s[i] } else { 1.0 };
                        p.s[i] * (1.0 + (ratio - 1.0) * w)
                    });
                }
            } else {
                if presence & anim::PRESENCE_T != 0 {
                    p.t = mix3(p.t, k.t, w);
                }
                if presence & anim::PRESENCE_R != 0 {
                    p.r = nlerp(p.r, k.r, w);
                }
                if presence & anim::PRESENCE_S != 0 {
                    p.s = mix3(p.s, k.s, w);
                }
            }
        }
        let up = parent(b);
        let gp = if up == ROOT { IDENTITY } else { g[up as usize] };
        let mut gb = mul(&gp, &trs_rows(&p));
        if let Some(rec) = record(b) {
            let own = custom_local(rec, &rest(b), fr);
            // The synced chain: the bone's custom local under its parents'
            // (custom when not released, else at rest).
            let mut s = trs_rows(&own);
            let mut a = up;
            while a != ROOT {
                let l = match record(a as usize).filter(|r| !released(r)) {
                    Some(r) => trs_rows(&custom_local(r, &rest(a as usize), fr)),
                    None => bone_rows(a as usize),
                };
                s = mul(&l, &s);
                a = parent(a as usize);
            }
            // The 3x3 of the synced chain, the translation under the drawn
            // parent.
            let t = own.t;
            for r in 0..3 {
                s[4 * r + 3] = gp[4 * r] * t[0] + gp[4 * r + 1] * t[1] + gp[4 * r + 2] * t[2] + gp[4 * r + 3];
            }
            let fade = rec[3 * CHANNEL_CELLS];
            let w = weight(f(fade[1]), f(fade[2]), fade[0], f(fade[3]), fr);
            gb = if w >= 1.0 {
                s
            } else if w > 0.0 {
                blend(&gb, &s, w)
            } else {
                gb
            };
        }
        g[b] = gb;
    }
    let palette = (0..m.joints as usize)
        .map(|j| {
            let at = m.first_joint as usize + 4 * j;
            let inv: Rows = std::array::from_fn(|k| anim[at + k / 4][k % 4]);
            let bone = anim[at + 3][0].to_bits() as usize;
            mul(&g[bone.min(g.len().saturating_sub(1))], &inv)
        })
        .collect();
    (g, palette)
}
