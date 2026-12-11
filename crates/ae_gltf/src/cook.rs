//! Clips cooked into tracks (docs/animation.md §3): per clip and animated
//! bone, one list of keys whose translation, rotation and scale share their
//! times, so a sampler finds the two keys around a time with one binary
//! search and blends them linearly.
//!
//! * The track's key times are the union of its channels' (times within
//!   [`MERGE_SECONDS`] of each other are one time). A channel without a key
//!   at a time is sampled there: lerp for translation and scale, slerp for
//!   the rotation, held before its first key and after its last.
//! * **Step** channels get a key [`STEP_EPSILON`] before each next key
//!   holding the value, so linear sampling reproduces the step.
//! * **CubicSpline** channels become linear: each segment is halved until
//!   the chord is within the [`Tolerances`] of the curve, or until halving
//!   would put keys closer than [`Tolerances::min_spacing`].
//! * Channels a clip does not animate hold the bone's rest value and have
//!   no presence bit. Nothing else is filtered: a track that holds the rest
//!   pose is kept (exporting clean clips is the author's job).
//! * Each rotation is normalised and put on the hemisphere of the key
//!   before, so a blend takes the short way.

use ae_model::{Key, presence};
use glam::{Quat, Vec3, Vec4};

/// Seconds before the next key at which a step channel's duplicate sits
/// (half the gap where the keys are closer than twice this).
pub const STEP_EPSILON: f32 = 1e-4;

/// Key times closer than this, seconds, are one time.
pub const MERGE_SECONDS: f32 = 1e-6;

/// How closely linear keys follow a cubic spline.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tolerances {
    /// The largest angle, degrees, between the chord's rotation and the
    /// curve's.
    pub rotation_degrees: f32,
    /// The largest error of a translation or scale component, as a fraction
    /// of that component's range over the channel (max - min of its keys)...
    pub linear_fraction: f32,
    /// ...but never below this, in model units.
    pub linear_floor: f32,
    /// Halving stops where it would put keys closer than this, seconds.
    pub min_spacing: f32,
}

impl Default for Tolerances {
    fn default() -> Self {
        Tolerances {
            rotation_degrees: 3.0,
            linear_fraction: 0.01,
            linear_floor: 1e-4,
            min_spacing: 1.0 / 60.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Path {
    Translation,
    Rotation,
    Scale,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Interpolation {
    Step,
    Linear,
    /// Three values per key: in-tangent, value, out-tangent.
    CubicSpline,
}

/// One glTF channel as the file has it. Values are `vec4`s (w unused for
/// translation and scale).
#[derive(Clone, Debug, PartialEq)]
pub struct Channel {
    pub path: Path,
    pub interpolation: Interpolation,
    pub times: Vec<f32>,
    pub values: Vec<Vec4>,
}

/// A linear channel: a value per time.
#[derive(Clone, Debug, PartialEq)]
struct Linear {
    times: Vec<f32>,
    values: Vec<Vec4>,
}

impl Linear {
    fn at(&self, t: f32, rotation: bool) -> Vec4 {
        let last = self.times.len() - 1;
        if t <= self.times[0] || last == 0 {
            return self.values[0];
        }
        if t >= self.times[last] {
            return self.values[last];
        }
        let k = self.times.partition_point(|&x| x <= t) - 1;
        let (t0, t1) = (self.times[k], self.times[k + 1]);
        let s = if t1 > t0 { (t - t0) / (t1 - t0) } else { 0.0 };
        blend(self.values[k], self.values[k + 1], s, rotation)
    }
}

fn blend(a: Vec4, b: Vec4, s: f32, rotation: bool) -> Vec4 {
    if rotation {
        let (qa, qb) = (Quat::from_vec4(a).normalize(), Quat::from_vec4(b).normalize());
        Vec4::from(qa.slerp(qb, s))
    } else {
        a.lerp(b, s)
    }
}

/// The angle between two rotations, radians.
fn angle(a: Vec4, b: Vec4) -> f32 {
    let d = a.normalize().dot(b.normalize()).abs().min(1.0);
    2.0 * libm::acosf(d)
}

/// `ch` as linear keys.
fn linearize(ch: &Channel, tol: &Tolerances) -> Linear {
    let rotation = ch.path == Path::Rotation;
    let norm = |v: Vec4| if rotation { v.normalize() } else { v };
    let n = ch.times.len();
    match ch.interpolation {
        Interpolation::Linear => Linear {
            times: ch.times.clone(),
            values: ch.values.iter().map(|&v| norm(v)).collect(),
        },
        Interpolation::Step => {
            let mut out = Linear {
                times: Vec::with_capacity(2 * n),
                values: Vec::with_capacity(2 * n),
            };
            for k in 0..n {
                let v = norm(ch.values[k]);
                out.times.push(ch.times[k]);
                out.values.push(v);
                if k + 1 < n {
                    let gap = ch.times[k + 1] - ch.times[k];
                    let eps = STEP_EPSILON.min(0.5 * gap);
                    let t = ch.times[k + 1] - eps;
                    if t > ch.times[k] {
                        out.times.push(t);
                        out.values.push(v);
                    }
                }
            }
            out
        }
        Interpolation::CubicSpline => {
            let value = |k: usize| ch.values[3 * k + 1];
            let (in_t, out_t) = (|k: usize| ch.values[3 * k], |k: usize| ch.values[3 * k + 2]);
            // Per component, the error allowed for translation and scale.
            let (mut lo, mut hi) = (Vec4::splat(f32::INFINITY), Vec4::splat(f32::NEG_INFINITY));
            for k in 0..n {
                lo = lo.min(value(k));
                hi = hi.max(value(k));
            }
            let allowed = ((hi - lo) * tol.linear_fraction).max(Vec4::splat(tol.linear_floor));
            let max_angle = tol.rotation_degrees.to_radians();
            let mut out = Linear {
                times: vec![ch.times[0]],
                values: vec![norm(value(0))],
            };
            for k in 0..n.saturating_sub(1) {
                let (t0, t1) = (ch.times[k], ch.times[k + 1]);
                let dt = t1 - t0;
                let curve = |t: f32| -> Vec4 {
                    let s = if dt > 0.0 { (t - t0) / dt } else { 0.0 };
                    let (s2, s3) = (s * s, s * s * s);
                    let v = value(k) * (2.0 * s3 - 3.0 * s2 + 1.0)
                        + out_t(k) * (dt * (s3 - 2.0 * s2 + s))
                        + value(k + 1) * (-2.0 * s3 + 3.0 * s2)
                        + in_t(k + 1) * (dt * (s3 - s2));
                    norm(v)
                };
                let close = |a: f32, b: f32| -> bool {
                    let (va, vb) = (curve(a), curve(b));
                    [0.25f32, 0.5, 0.75].iter().all(|&u| {
                        let (chord, real) = (blend(va, vb, u, rotation), curve(a + (b - a) * u));
                        if rotation {
                            angle(chord, real) <= max_angle
                        } else {
                            ((chord - real).abs() - allowed).max_element() <= 0.0
                        }
                    })
                };
                // Depth first, so the keys come out in time order.
                let mut stack = vec![(t0, t1)];
                while let Some((a, b)) = stack.pop() {
                    if b - a >= 2.0 * tol.min_spacing && !close(a, b) {
                        let m = 0.5 * (a + b);
                        stack.push((m, b));
                        stack.push((a, m));
                        continue;
                    }
                    out.times.push(b);
                    out.values.push(if b == t1 { norm(value(k + 1)) } else { curve(b) });
                }
            }
            out
        }
    }
}

/// One bone's track from its channels in a clip: its presence bits and
/// keys. `rest` is the bone's rest translation, rotation and scale.
/// `None` without channels.
pub fn track(rest: ([f32; 3], [f32; 4], [f32; 3]), channels: &[Channel], tol: &Tolerances) -> Option<(u8, Vec<Key>)> {
    let mut lin: [Option<Linear>; 3] = [None, None, None];
    for ch in channels {
        if ch.times.is_empty() {
            continue;
        }
        let i = ch.path as usize;
        lin[i] = Some(linearize(ch, tol));
    }
    let bits = [presence::T, presence::R, presence::S];
    let present: u8 = (0..3).filter(|&i| lin[i].is_some()).map(|i| bits[i]).sum();
    if present == 0 {
        return None;
    }
    let mut times: Vec<f32> = lin.iter().flatten().flat_map(|l| l.times.iter().copied()).collect();
    times.sort_by(f32::total_cmp);
    let mut merged: Vec<f32> = Vec::with_capacity(times.len());
    for t in times {
        if merged.last().is_none_or(|&m| t - m > MERGE_SECONDS) {
            merged.push(t);
        }
    }
    let rest_v = [
        Vec3::from(rest.0).extend(0.0),
        Vec4::from(rest.1).normalize(),
        Vec3::from(rest.2).extend(0.0),
    ];
    let value = |i: usize, t: f32| lin[i].as_ref().map_or(rest_v[i], |l| l.at(t, i == 1));
    let mut keys: Vec<Key> = Vec::with_capacity(merged.len());
    for t in merged {
        let mut r = value(1, t).normalize();
        if let Some(prev) = keys.last()
            && Vec4::from(prev.rotation).dot(r) < 0.0
        {
            r = -r;
        }
        keys.push(Key {
            position: value(0, t).truncate().to_array(),
            time: t,
            rotation: r.to_array(),
            scale: value(2, t).truncate().to_array(),
            flags: 0,
        });
    }
    Some((present, keys))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ch(path: Path, interpolation: Interpolation, times: &[f32], values: &[[f32; 4]]) -> Channel {
        Channel {
            path,
            interpolation,
            times: times.to_vec(),
            values: values.iter().map(|&v| Vec4::from(v)).collect(),
        }
    }

    const REST: ([f32; 3], [f32; 4], [f32; 3]) = ([1.0, 2.0, 3.0], [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0]);

    #[test]
    fn channels_share_the_union_of_their_times() {
        let t = ch(
            Path::Translation,
            Interpolation::Linear,
            &[0.0, 1.0],
            &[[0.0; 4], [2.0, 0.0, 0.0, 0.0]],
        );
        let q = Quat::from_rotation_y(1.0).to_array();
        let r = ch(
            Path::Rotation,
            Interpolation::Linear,
            &[0.5, 2.0],
            &[[0.0, 0.0, 0.0, 1.0], q],
        );
        let (bits, keys) = track(REST, &[t, r], &Tolerances::default()).unwrap();
        assert_eq!(bits, presence::T | presence::R);
        let times: Vec<f32> = keys.iter().map(|k| k.time).collect();
        assert_eq!(times, [0.0, 0.5, 1.0, 2.0]);
        // T at 0.5 is resampled (lerp), held after its last key.
        assert_eq!(keys[1].position, [1.0, 0.0, 0.0]);
        assert_eq!(keys[3].position, [2.0, 0.0, 0.0]);
        // R before its first key is held; at 1.0 it is a slerp a third in.
        assert_eq!(keys[0].rotation, [0.0, 0.0, 0.0, 1.0]);
        let want = Quat::IDENTITY.slerp(Quat::from_array(q), 1.0 / 3.0);
        assert!(Quat::from_array(keys[2].rotation).abs_diff_eq(want, 1e-6));
        // S is not animated: the rest value, no presence bit.
        assert!(keys.iter().all(|k| k.scale == [1.0; 3]));
    }

    #[test]
    fn steps_get_a_duplicate_before_the_next_key() {
        let s = ch(
            Path::Scale,
            Interpolation::Step,
            &[0.0, 1.0, 1.00005],
            &[[1.0, 1.0, 1.0, 0.0], [2.0, 2.0, 2.0, 0.0], [3.0, 3.0, 3.0, 0.0]],
        );
        let (bits, keys) = track(REST, &[s], &Tolerances::default()).unwrap();
        assert_eq!(bits, presence::S);
        let got: Vec<(f32, f32)> = keys.iter().map(|k| (k.time, k.scale[0])).collect();
        assert_eq!(
            got,
            [
                (0.0, 1.0),
                (1.0 - STEP_EPSILON, 1.0),
                (1.0, 2.0),
                (1.0 + 0.000025, 2.0),
                (1.00005, 3.0)
            ]
        );
        // Linear sampling reproduces the step, to within the epsilon.
        let l = Linear {
            times: keys.iter().map(|k| k.time).collect(),
            values: keys.iter().map(|k| Vec4::from((Vec3::from(k.scale), 0.0))).collect(),
        };
        assert_eq!(l.at(0.9, false).x, 1.0);
        assert_eq!(l.at(1.00001, false).x, 2.0);
    }

    /// A cubic channel's linear keys stay within the tolerances of the
    /// curve at every time, and no added key is closer than the spacing.
    #[test]
    fn cubic_splines_become_linear_within_the_tolerances() {
        let tol = Tolerances::default();
        // Translation: a fast S-curve in x, a slow drift in y.
        let t = ch(
            Path::Translation,
            Interpolation::CubicSpline,
            &[0.0, 1.0, 2.0],
            &[
                [0.0; 4],
                [0.0, 0.0, 0.0, 0.0],
                [8.0, 0.1, 0.0, 0.0],
                [-8.0, 0.1, 0.0, 0.0],
                [1.0, 0.1, 0.0, 0.0],
                [8.0, 0.1, 0.0, 0.0],
                [0.0; 4],
                [0.0, 0.2, 0.0, 0.0],
                [0.0; 4],
            ],
        );
        // Rotation: a quarter turn with tangents that overshoot.
        let q1 = Vec4::from(Quat::from_rotation_y(std::f32::consts::FRAC_PI_2));
        let r = ch(
            Path::Rotation,
            Interpolation::CubicSpline,
            &[0.0, 1.0],
            &[
                [0.0; 4],
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 3.0, 0.0, 0.0],
                [0.0, 3.0, 0.0, 0.0],
                q1.to_array(),
                [0.0; 4],
            ],
        );
        let (_, keys) = track(REST, &[t.clone(), r.clone()], &tol).unwrap();
        let lt = linearize(&t, &tol);
        let lr = linearize(&r, &tol);
        assert!(
            lt.times.len() > 3 && lr.times.len() > 2,
            "{} {}",
            lt.times.len(),
            lr.times.len()
        );
        for l in [&lt, &lr] {
            for w in l.times.windows(2) {
                assert!(
                    w[1] - w[0] >= tol.min_spacing * 0.999 || w[1] == 1.0 || w[1] == 2.0,
                    "{w:?}"
                );
            }
        }
        // The cubic curve, sampled densely, against the linear keys.
        let hermite = |c: &Channel, t: f32| -> Vec4 {
            let k = c.times.partition_point(|&x| x <= t).clamp(1, c.times.len() - 1) - 1;
            let (t0, t1) = (c.times[k], c.times[k + 1]);
            let dt = t1 - t0;
            let s = (t - t0) / dt;
            let (s2, s3) = (s * s, s * s * s);
            c.values[3 * k + 1] * (2.0 * s3 - 3.0 * s2 + 1.0)
                + c.values[3 * k + 2] * (dt * (s3 - 2.0 * s2 + s))
                + c.values[3 * k + 4] * (-2.0 * s3 + 3.0 * s2)
                + c.values[3 * k + 3] * (dt * (s3 - s2))
        };
        let mut worst = (0.0f32, 0.0f32);
        for i in 0..=2000 {
            let time = i as f32 / 1000.0;
            let p = hermite(&t, time);
            let got = lt.at(time, false);
            // Ranges of the keys: x 0..1 (keys 0, 1, 0), y 0..0.2.
            let ex = (got.x - p.x).abs();
            let ey = (got.y - p.y).abs();
            worst.0 = worst.0.max(ex / 0.01f32.max(1e-4));
            worst.1 = worst.1.max(ey / (0.2f32 * 0.01).max(1e-4));
            if time <= 1.0 {
                let q = hermite(&r, time).normalize();
                let a = angle(lr.at(time, true), q).to_degrees();
                assert!(a <= tol.rotation_degrees * 1.05, "rotation off by {a}° at {time}");
            }
        }
        // Halving checks three points per span, so between them the error
        // may pass the tolerance a little.
        assert!(
            worst.0 <= 1.5 && worst.1 <= 1.5,
            "translation error / tolerance {worst:?}"
        );
        assert!(keys.windows(2).all(|w| w[0].time < w[1].time));
    }

    #[test]
    fn rotations_stay_on_one_hemisphere() {
        let q = Quat::from_rotation_x(3.0);
        let r = ch(
            Path::Rotation,
            Interpolation::Linear,
            &[0.0, 1.0, 2.0],
            &[
                [0.0, 0.0, 0.0, 1.0],
                q.to_array(),
                (-Quat::from_rotation_x(3.1)).to_array(),
            ],
        );
        let (_, keys) = track(REST, &[r], &Tolerances::default()).unwrap();
        for w in keys.windows(2) {
            assert!(Vec4::from(w[0].rotation).dot(Vec4::from(w[1].rotation)) >= 0.0);
        }
    }

    #[test]
    fn no_channels_no_track() {
        assert_eq!(track(REST, &[], &Tolerances::default()), None);
    }

    /// The converter's float math gives the same bits on every platform
    /// (docs/PLAN.md § Floats across platforms): seeded random inputs through
    /// the cook's blends and angles and the glam ops posing uses
    /// (`ae_model::pose`, behind `clip_bounds`), with glam's scalar lanes and
    /// libm (`ae_gltf`'s glam features). Each group's results hash to a pinned
    /// digest; CI runs this on x86-64 and arm64.
    #[test]
    fn the_converters_math_is_the_same_on_every_platform() {
        use glam::Mat4;
        struct Rng(u64);
        impl Rng {
            // splitmix64
            fn next(&mut self) -> u64 {
                self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = self.0;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                z ^ (z >> 31)
            }
            /// In [-r, r].
            fn f(&mut self, r: f32) -> f32 {
                ((self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * r
            }
            fn v4(&mut self, r: f32) -> Vec4 {
                Vec4::new(self.f(r), self.f(r), self.f(r), self.f(r))
            }
            fn v3(&mut self, r: f32) -> Vec3 {
                Vec3::new(self.f(r), self.f(r), self.f(r))
            }
        }
        struct Hash(u64);
        impl Hash {
            fn floats(&mut self, fs: &[f32]) {
                for f in fs {
                    self.0 = (self.0 ^ f.to_bits() as u64).wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
        }
        const N: usize = 1 << 16;
        type Group = (&'static str, fn(&mut Rng, &mut Hash));
        let groups: [Group; 6] = [
            ("blend rotation (normalize, slerp)", |r, h| {
                let (a, b, s) = (r.v4(1.0), r.v4(1.0), r.f(0.5) + 0.5);
                h.floats(&blend(a, b, s, true).to_array());
            }),
            ("blend translation (lerp)", |r, h| {
                let (a, b, s) = (r.v4(100.0), r.v4(100.0), r.f(0.5) + 0.5);
                h.floats(&blend(a, b, s, false).to_array());
            }),
            ("angle (normalize, dot, acos)", |r, h| {
                h.floats(&[angle(r.v4(1.0), r.v4(1.0))]);
            }),
            ("pose local (from_scale_rotation_translation)", |r, h| {
                let q = Quat::from_vec4(r.v4(1.0)).normalize();
                let m = Mat4::from_scale_rotation_translation(r.v3(2.0), q, r.v3(50.0));
                h.floats(&m.to_cols_array());
            }),
            (
                "pose chain and skin (Mat4 mul, add, scale, transform_point3)",
                |r, h| {
                    let q = |r: &mut Rng| Quat::from_vec4(r.v4(1.0)).normalize();
                    let a = Mat4::from_scale_rotation_translation(r.v3(2.0), q(r), r.v3(50.0));
                    let b = Mat4::from_scale_rotation_translation(r.v3(2.0), q(r), r.v3(50.0));
                    let skin = a * b * r.f(1.0) + b * a * r.f(1.0);
                    h.floats(&skin.transform_point3(r.v3(10.0)).to_array());
                },
            ),
            ("key blend (Quat slerp, Vec3 lerp)", |r, h| {
                let (a, b) = (
                    Quat::from_vec4(r.v4(1.0)).normalize(),
                    Quat::from_vec4(r.v4(1.0)).normalize(),
                );
                let s = r.f(0.5) + 0.5;
                h.floats(&a.slerp(b, s).to_array());
                h.floats(&r.v3(100.0).lerp(r.v3(100.0), s).to_array());
            }),
        ];
        const PINNED: [u64; 6] = [
            0x8036d59ccc39c24d,
            0x9358fb109bdb0485,
            0x737cbe4be0824655,
            0x335b187358a5cc9d,
            0x241f8e1b1e4d31bd,
            0xad9578002b0f178f,
        ];
        let mut off = Vec::new();
        for (k, (name, group)) in groups.iter().enumerate() {
            let (mut r, mut h) = (Rng(0xc00c_0000 + k as u64), Hash(0xcbf2_9ce4_8422_2325));
            for _ in 0..N {
                group(&mut r, &mut h);
            }
            if h.0 != PINNED[k] {
                off.push(format!("{name}: {:#018x}", h.0));
            }
        }
        assert!(
            off.is_empty(),
            "{}-{}: off the pins: {off:#?}",
            std::env::consts::OS,
            std::env::consts::ARCH
        );
    }
}
