//! A primitive's vertices packed for the GPU (vertex pulling): one stream
//! per attribute, not interleaved, so a pass reads only the streams it
//! uses (the shadow casters: positions and the skin).
//!
//! The streams of one primitive (at one level of detail) follow each other
//! in a block of 4-byte words, `n` vertices each:
//!
//! | stream | words | per vertex |
//! |---|---|---|
//! | position | `2n` | x, y as f16 (word 0); z as f16 (word 1's low half; the high half 0) |
//! | frame | `n` | the normal, the tangent and the bitangent's sign in one word ([`encode_frame`]) |
//! | uv0, uv1 | `n` each | unorm16 x, y over the stream's [`UvRange`] |
//! | colour | `n` | linear RGBA8 (unorm) |
//! | joints | skinned `2n`; rigid `ceil(n / 2)` | skinned: four u16; rigid: one u16, two vertices a word |
//! | weights | skinned `n`; rigid none | four unorm8, summing to 255 |
//!
//! Each stream starts on 16 bytes ([`ALIGN_WORDS`]; padding before it),
//! and the block ends on 16 bytes, so blocks placed one after another keep
//! the alignment. A uv or colour stream whose vertices all hold one value
//! is left out
//! ([`NONE`]): the value is in [`Streams`] (`UvRange::min`,
//! [`Streams::color`]). The skirmish module's `units_models.glsl` decodes
//! them; [`Streams::vertex`] is the same decode on the CPU, for tests and
//! tools.
//!
//! Precision: positions keep 11 significant bits (relative to their
//! distance from the model's origin); the frame is zeux's `oct11x2+d9`
//! (<https://zeux.io/2026/04/30/quantizing-tangent-frames>, which measures
//! about 0.08° at worst for the normal with the rounding searched, 0.45°
//! for the tangent); uvs 1/65535 of their range, colours 1/255, weights
//! 1/255.

use anyhow::{Result, ensure};
use glam::{Vec2, Vec3};

use crate::{Layout, Model, Primitive, Vertex};

/// A stream left out.
pub const NONE: u32 = u32::MAX;

/// Every stream starts, and every block ends, on a multiple of this many
/// words (16 bytes): placed at such a word, a block's 8-byte streams
/// (positions, skinned joints) can be read a vertex a load.
pub const ALIGN_WORDS: usize = 4;

/// The frame word ([`encode_frame`]): the normal's two octahedral codes,
/// the tangent's diamond code, the bitangent's sign.
pub mod frame {
    /// Bits of each of the normal's octahedral codes (bits 0..10, 11..21).
    pub const NORMAL_BITS: u32 = 11;
    /// The code of octahedral coordinate 0: codes `0..=2 * NORMAL_ZERO`
    /// hold -1..=1 in even steps, so 0 and the folds are exact (2047 is
    /// not written).
    pub const NORMAL_ZERO: u32 = 1023;
    /// Bits of the tangent's diamond code (bits 22..30): its direction in
    /// the normal's basis, round the circle (the codes wrap).
    pub const TANGENT_BITS: u32 = 9;
    pub const TANGENT_SHIFT: u32 = 2 * NORMAL_BITS;
    /// The bitangent's sign is negative (the tangent's w, glTF's
    /// convention).
    pub const BITANGENT_NEGATIVE: u32 = 1 << 31;
}

/// How a uv stream maps unorm16 back to uvs: `min + q / 65535 * extent`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct UvRange {
    pub min: [f32; 2],
    pub extent: [f32; 2],
}

/// Where a block's streams start (words from the block's start; [`NONE`]:
/// left out) and the constants their decode takes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Streams {
    pub vertices: u32,
    pub position: u32,
    pub frame: u32,
    pub uv: [u32; 2],
    pub color: u32,
    pub joints: u32,
    /// [`NONE`] for a rigid primitive (one joint at weight 1).
    pub weights: u32,
    pub uv_range: [UvRange; 2],
    /// The colour of every vertex when the colour stream is left out (RGBA8,
    /// red in the low byte).
    pub color_const: u32,
}

/// One primitive's block: its words and where its streams are.
#[derive(Clone, Debug, PartialEq)]
pub struct Block {
    pub words: Vec<u32>,
    pub streams: Streams,
}

/// f32 to IEEE binary16, rounding to nearest even; `None` if `x` is not
/// finite or overflows f16 (above 65504 after rounding).
pub fn f16_bits(x: f32) -> Option<u16> {
    if !x.is_finite() {
        return None;
    }
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let man = b & 0x7f_ffff;
    let e = exp - 127 + 15;
    let h = if e >= 31 {
        return None;
    } else if e <= 0 {
        // Subnormal (or zero): the implicit bit joins the mantissa, shifted
        // right by 14 - e (to f16's 10 bits at exponent -14).
        if e < -10 {
            0
        } else {
            let m = man | 0x80_0000;
            let shift = (14 - e) as u32;
            let half = 1u32 << (shift - 1);
            let rest = m & ((1u32 << shift) - 1);
            let mut q = m >> shift;
            if rest > half || (rest == half && q & 1 == 1) {
                q += 1;
            }
            q as u16
        }
    } else {
        let rest = man & 0x1fff;
        let mut q = ((e as u32) << 10) | (man >> 13);
        if rest > 0x1000 || (rest == 0x1000 && q & 1 == 1) {
            // A carry out of the mantissa steps the exponent, as it should.
            q += 1;
        }
        if q >= 0x7c00 {
            return None;
        }
        q as u16
    };
    Some(sign | h)
}

/// IEEE binary16 to f32 (exact).
pub fn f16_value(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = ((h >> 10) & 0x1f) as i32;
    let man = (h & 0x3ff) as f32;
    sign * match exp {
        0 => man * (2.0f32).powi(-24),
        31 if man == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        e => (1.0 + man / 1024.0) * (2.0f32).powi(e - 15),
    }
}

/// A direction on the octahedral map (each coordinate in [-1, 1]); a zero
/// vector maps to +Z.
pub fn octahedral(d: [f32; 3]) -> [f32; 2] {
    let d = Vec3::from(d);
    let l1 = d.x.abs() + d.y.abs() + d.z.abs();
    if l1.is_nan() || l1 <= 0.0 {
        return [0.0, 0.0];
    }
    let p = d / l1;
    let sign = |v: f32| if v >= 0.0 { 1.0 } else { -1.0 };
    if p.z >= 0.0 {
        [p.x, p.y]
    } else {
        [(1.0 - p.y.abs()) * sign(p.x), (1.0 - p.x.abs()) * sign(p.y)]
    }
}

/// The unit direction an octahedral point maps back to.
pub fn octahedral_direction(e: [f32; 2]) -> [f32; 3] {
    let mut v = Vec3::new(e[0], e[1], 1.0 - e[0].abs() - e[1].abs());
    let t = (-v.z).max(0.0);
    v.x += if v.x >= 0.0 { -t } else { t };
    v.y += if v.y >= 0.0 { -t } else { t };
    v.normalize_or(Vec3::Z).into()
}

fn half2(a: f32, b: f32) -> Result<u32> {
    let (Some(x), Some(y)) = (f16_bits(a), f16_bits(b)) else {
        anyhow::bail!("{a} or {b} does not fit f16 (finite, at most 65504 in magnitude)");
    };
    Ok(x as u32 | (y as u32) << 16)
}

fn unhalf2(w: u32) -> [f32; 2] {
    [f16_value(w as u16), f16_value((w >> 16) as u16)]
}

/// An octahedral code's coordinate.
fn oct_value(q: u32) -> f32 {
    ((q as f32 - frame::NORMAL_ZERO as f32) * (1.0 / frame::NORMAL_ZERO as f32)).clamp(-1.0, 1.0)
}

/// Whether codes (qx, qy) lie on the octahedron's upper half (z >= 0), from
/// the integers: the basis's branch must not hang on a float that the GPU
/// may round otherwise (normals along x or y sit on the fold, z = 0).
fn oct_upper(qx: u32, qy: u32) -> bool {
    let z = frame::NORMAL_ZERO as i32;
    (qx as i32 - z).abs() + (qy as i32 - z).abs() <= z
}

/// An orthonormal basis of the plane normal to unit `n` (Duff et al.,
/// "Building an Orthonormal Basis, Revisited", JCGT 2017, listing 3), its
/// branch `upper` (n.z >= 0) given.
pub fn frame_basis(n: Vec3, upper: bool) -> (Vec3, Vec3) {
    let sign = if upper { 1.0 } else { -1.0 };
    let a = -1.0 / (sign + n.z);
    let b = n.x * n.y * a;
    (
        Vec3::new(1.0 + sign * n.x * n.x * a, sign * b, -sign * n.x),
        Vec3::new(b, sign + n.y * n.y * a, -n.y),
    )
}

/// A 2D direction as its place round the unit diamond, in [0, 1) (Ong,
/// "Tangent Spaces and Diamond Encoding", 2023): [0, 0.5) below the x axis,
/// [0.5, 1) above; 0 and 1 are both (-1, 0).
fn diamond(p: Vec2) -> f32 {
    let l1 = p.x.abs() + p.y.abs();
    if l1.is_nan() || l1 <= 0.0 {
        return 0.5;
    }
    let x = p.x / l1;
    if p.y >= 0.0 { 0.75 - 0.25 * x } else { 0.25 + 0.25 * x }
}

/// The unit 2D direction at place `d` round the diamond.
fn diamond_direction(d: f32) -> Vec2 {
    let p = if d >= 0.5 {
        let x = 3.0 - 4.0 * d;
        Vec2::new(x, 1.0 - x.abs())
    } else {
        let x = 4.0 * d - 1.0;
        Vec2::new(x, x.abs() - 1.0)
    };
    p.normalize()
}

const TANGENT_CODES: u32 = 1 << frame::TANGENT_BITS;

/// A frame word's normal, and the basis its tangent is coded in.
fn decode_normal(w: u32) -> (Vec3, Vec3, Vec3) {
    let mask = (1 << frame::NORMAL_BITS) - 1;
    let (qx, qy) = (w & mask, (w >> frame::NORMAL_BITS) & mask);
    let n = Vec3::from(octahedral_direction([oct_value(qx), oct_value(qy)]));
    let (b1, b2) = frame_basis(n, oct_upper(qx, qy));
    (n, b1, b2)
}

/// A frame word's tangent direction in the basis.
fn decode_tangent(code: u32, b1: Vec3, b2: Vec3) -> Vec3 {
    let p = diamond_direction(code as f32 * (1.0 / TANGENT_CODES as f32));
    p.x * b1 + p.y * b2
}

/// A vertex's frame in one word, zeux's `oct11x2+d9` plus the sign:
/// * bits 0..21: the normal on the octahedral map, 11 bits a coordinate
///   ([`frame::NORMAL_ZERO`]), each coordinate rounded down or up,
///   whichever of the four pairs strays least;
/// * bits 22..30: the tangent, made normal to the decoded normal, as its
///   place round the diamond in the decoded normal's basis
///   ([`frame_basis`]), rounded down or up, whichever strays less (a
///   tangent that vanishes takes the basis's first axis);
/// * bit 31: the bitangent's sign (`tangent[3] < 0`).
///
/// [`decode_frame`] and `units_models.glsl`'s `decodeFrame` read it.
pub fn encode_frame(normal: [f32; 3], tangent: [f32; 4]) -> u32 {
    let want = Vec3::from(normal).normalize_or(Vec3::Z);
    let e = octahedral(want.into());
    let zero = frame::NORMAL_ZERO as f32;
    let near = |v: f32| {
        let x = (v * zero + zero).clamp(0.0, 2.0 * zero);
        [x.floor() as u32, x.ceil() as u32]
    };
    let mut best = (f32::INFINITY, 0u32);
    for qx in near(e[0]) {
        for qy in near(e[1]) {
            let w = qx | qy << frame::NORMAL_BITS;
            let err = (decode_normal(w).0 - want).length_squared();
            if err < best.0 {
                best = (err, w);
            }
        }
    }
    let mut w = best.1;
    let (n, b1, b2) = decode_normal(w);
    let t = Vec3::new(tangent[0], tangent[1], tangent[2]);
    let t = (t - n * n.dot(t)).try_normalize().unwrap_or(b1);
    let d = diamond(Vec2::new(t.dot(b1), t.dot(b2))) * TANGENT_CODES as f32;
    let lo = (d.floor() as u32) % TANGENT_CODES;
    let hi = (lo + 1) % TANGENT_CODES;
    let code = [lo, hi]
        .into_iter()
        .min_by(|&a, &b| {
            let ea = (decode_tangent(a, b1, b2) - t).length_squared();
            let eb = (decode_tangent(b, b1, b2) - t).length_squared();
            ea.total_cmp(&eb)
        })
        .unwrap_or(lo);
    w |= code << frame::TANGENT_SHIFT;
    if tangent[3] < 0.0 {
        w |= frame::BITANGENT_NEGATIVE;
    }
    w
}

/// A frame word's unit normal and tangent (w: the bitangent's sign, ±1).
pub fn decode_frame(w: u32) -> ([f32; 3], [f32; 4]) {
    let (n, b1, b2) = decode_normal(w);
    let t = decode_tangent((w >> frame::TANGENT_SHIFT) & (TANGENT_CODES - 1), b1, b2);
    let sign = if w & frame::BITANGENT_NEGATIVE != 0 { -1.0 } else { 1.0 };
    (n.into(), [t.x, t.y, t.z, sign])
}

fn unorm16(v: f32) -> u32 {
    (v.clamp(0.0, 1.0) * 65535.0).round() as u32
}

/// u16 weights summing to 65535 as u8 summing to 255: each rounded down,
/// then the remainder handed to the largest fractions (ties to the
/// earlier).
pub fn weights_u8(w: [u16; 4]) -> [u8; 4] {
    let total: u32 = w.iter().map(|&x| x as u32).sum::<u32>().max(1);
    let scaled = w.map(|x| x as u64 * 255);
    let mut q = scaled.map(|s| (s / total as u64) as u8);
    let mut left = 255 - q.iter().map(|&x| x as u32).sum::<u32>();
    let mut order = [0usize, 1, 2, 3];
    order.sort_by_key(|&i| std::cmp::Reverse(scaled[i] % total as u64));
    for i in order {
        if left == 0 {
            break;
        }
        q[i] += 1;
        left -= 1;
    }
    q
}

/// RGBA unorm16 as RGBA8 (red in the low byte).
pub fn color8(c: [u16; 4]) -> u32 {
    let q = c.map(|x| ((x as u32 * 255 + 32767) / 65535) as u8);
    u32::from_le_bytes(q)
}

impl Model {
    /// Primitive `p`'s vertices packed for the GPU (see the module).
    pub fn gpu_block(&self, p: &Primitive) -> Result<Block> {
        let vs = &self.vertices[p.first_vertex as usize..(p.first_vertex + p.vertex_count) as usize];
        let n = vs.len() as u32;
        let mut words: Vec<u32> = Vec::new();
        // Each stream starts on 16 bytes (the shader reads the 8-byte ones
        // as uvec2), padding the one before it.
        let take = |w: &mut Vec<u32>| {
            w.resize(w.len().next_multiple_of(ALIGN_WORDS), 0);
            w.len() as u32
        };

        let position = take(&mut words);
        for v in vs {
            let [x, y, z] = v.position;
            words.push(half2(x, y)?);
            words.push(half2(z, 0.0)?);
        }
        let frame = take(&mut words);
        words.extend(vs.iter().map(|v| encode_frame(v.normal, v.tangent)));

        let mut uv = [NONE; 2];
        let mut uv_range = [UvRange::default(); 2];
        for set in 0..2 {
            let at = |v: &Vertex| Vec2::from(if set == 0 { v.uv0 } else { v.uv1 });
            if vs.is_empty() {
                continue;
            }
            let lo = vs.iter().map(at).fold(Vec2::INFINITY, Vec2::min);
            let hi = vs.iter().map(at).fold(Vec2::NEG_INFINITY, Vec2::max);
            ensure!(lo.is_finite() && hi.is_finite(), "uv{set} not finite");
            let extent = hi - lo;
            uv_range[set] = UvRange {
                min: lo.into(),
                extent: extent.into(),
            };
            if extent == Vec2::ZERO {
                continue;
            }
            uv[set] = take(&mut words);
            let inv = Vec2::new(
                if extent.x > 0.0 { 1.0 / extent.x } else { 0.0 },
                if extent.y > 0.0 { 1.0 / extent.y } else { 0.0 },
            );
            for v in vs {
                let q = (at(v) - lo) * inv;
                words.push(unorm16(q.x) | unorm16(q.y) << 16);
            }
        }

        let color_const = vs.first().map_or(u32::MAX, |v| color8(v.color));
        let color = if vs.iter().all(|v| color8(v.color) == color_const) {
            NONE
        } else {
            let at = take(&mut words);
            words.extend(vs.iter().map(|v| color8(v.color)));
            at
        };

        let joints = take(&mut words);
        let weights = match p.layout {
            Layout::Rigid => {
                for pair in vs.chunks(2) {
                    let hi = pair.get(1).map_or(0, |v| v.joints[0] as u32);
                    words.push(pair[0].joints[0] as u32 | hi << 16);
                }
                NONE
            }
            Layout::Skinned => {
                for v in vs {
                    words.push(v.joints[0] as u32 | (v.joints[1] as u32) << 16);
                    words.push(v.joints[2] as u32 | (v.joints[3] as u32) << 16);
                }
                let at = take(&mut words);
                words.extend(vs.iter().map(|v| u32::from_le_bytes(weights_u8(v.weights))));
                at
            }
        };
        take(&mut words);
        Ok(Block {
            words,
            streams: Streams {
                vertices: n,
                position,
                frame,
                uv,
                color,
                joints,
                weights,
                uv_range,
                color_const,
            },
        })
    }
}

impl Streams {
    /// Vertex `v` of a block, decoded as the shader decodes it: the
    /// attributes the GPU sees, in the CPU's [`Vertex`] (colour and
    /// weights back in unorm16, exact for unorm8 values).
    pub fn vertex(&self, words: &[u32], v: u32) -> Vertex {
        let v = v as usize;
        let at = |stream: u32, k: usize| words[stream as usize + k];
        let p0 = unhalf2(at(self.position, 2 * v));
        let p1 = at(self.position, 2 * v + 1);
        let (normal, tangent) = decode_frame(at(self.frame, v));
        let uv = [0, 1].map(|s| {
            let r = self.uv_range[s];
            if self.uv[s] == NONE {
                return r.min;
            }
            let w = at(self.uv[s], v);
            let q = [(w & 0xffff) as f32 / 65535.0, (w >> 16) as f32 / 65535.0];
            [r.min[0] + q[0] * r.extent[0], r.min[1] + q[1] * r.extent[1]]
        });
        let rgba = if self.color == NONE {
            self.color_const
        } else {
            at(self.color, v)
        };
        let color = rgba.to_le_bytes().map(|b| b as u16 * 257);
        let (joints, weights) = if self.weights == NONE {
            let w = at(self.joints, v / 2);
            ([(w >> (16 * (v % 2))) as u16, 0, 0, 0], [65535, 0, 0, 0])
        } else {
            let (a, b) = (at(self.joints, 2 * v), at(self.joints, 2 * v + 1));
            let w = at(self.weights, v).to_le_bytes();
            (
                [a as u16, (a >> 16) as u16, b as u16, (b >> 16) as u16],
                w.map(|x| x as u16 * 257),
            )
        };
        Vertex {
            position: [p0[0], p0[1], f16_value(p1 as u16)],
            normal,
            tangent,
            uv0: uv[0],
            uv1: uv[1],
            color,
            joints,
            weights,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_round_trips_every_finite_value_and_rounds_to_nearest_even() {
        for h in 0..=u16::MAX {
            if (h >> 10) & 0x1f == 31 {
                continue;
            }
            assert_eq!(f16_bits(f16_value(h)), Some(h), "{h:#06x}");
        }
        // Halfway between 1 and the next f16 (1 + 2^-10): to the even, 1.
        assert_eq!(f16_bits(1.0 + 2f32.powi(-11)), Some(0x3c00));
        // Halfway between 1 + 2^-10 and 1 + 2^-9: to the even, up.
        assert_eq!(f16_bits(1.0 + 3.0 * 2f32.powi(-11)), Some(0x3c02));
        assert_eq!(f16_bits(65504.0), Some(0x7bff));
        assert_eq!(f16_bits(65520.0), None, "rounds to infinity");
        assert_eq!(f16_bits(f32::NAN), None);
        // The smallest subnormal and half of it (to even: zero).
        assert_eq!(f16_bits(2f32.powi(-24)), Some(1));
        assert_eq!(f16_bits(2f32.powi(-25)), Some(0));
    }

    /// Unit vectors over the sphere: the poles and the octahedron's folds
    /// (z = 0, x = 0, y = 0) included.
    fn sphere(n: usize) -> impl Iterator<Item = Vec3> {
        (0..n).flat_map(move |i| {
            (0..2 * n).map(move |j| {
                let theta = std::f32::consts::PI * i as f32 / (n - 1) as f32;
                let phi = std::f32::consts::PI * j as f32 / n as f32;
                Vec3::new(theta.sin() * phi.cos(), theta.sin() * phi.sin(), theta.cos())
            })
        })
    }

    #[test]
    fn frames_round_trip_within_zeuxs_bounds() {
        let (mut normal, mut tangent) = (0.0f32, 0.0f32);
        for n in sphere(120) {
            // Tangents round the normal, from its basis's first axis.
            let (b1, b2) = frame_basis(n, n.z >= 0.0);
            for k in 0..24 {
                let a = std::f32::consts::TAU * k as f32 / 24.0;
                let t = a.cos() * b1 + a.sin() * b2;
                for sign in [1.0, -1.0] {
                    let (gn, gt) = decode_frame(encode_frame(n.into(), [t.x, t.y, t.z, sign]));
                    let (gn, t3) = (Vec3::from(gn), Vec3::new(gt[0], gt[1], gt[2]));
                    normal = normal.max(gn.angle_between(n).to_degrees());
                    tangent = tangent.max(t3.angle_between(t).to_degrees());
                    assert_eq!(gt[3], sign);
                    assert!((t3.length() - 1.0).abs() < 1e-5 && t3.dot(gn).abs() < 1e-5);
                }
            }
        }
        // zeux measured 0.0816° and 0.4485° at worst (random frames).
        assert!(normal < 0.1, "normal {normal}°");
        assert!(tangent < 0.5, "tangent {tangent}°");
        // Axis normals are exact, and the zero normal is up.
        for a in [Vec3::X, Vec3::NEG_X, Vec3::Y, Vec3::NEG_Y, Vec3::Z, Vec3::NEG_Z] {
            let (gn, _) = decode_frame(encode_frame(a.into(), [0.0, 0.0, 0.0, 1.0]));
            assert!(Vec3::from(gn).angle_between(a) < 1e-6, "{a}");
        }
        assert_eq!(decode_frame(encode_frame([0.0; 3], [0.0; 4])).0, [0.0, 0.0, 1.0]);
    }

    #[test]
    fn the_basis_branch_follows_the_codes() {
        // A normal on the fold (z = 0) decodes on the upper branch, whatever
        // the float rounding of its z.
        let z = frame::NORMAL_ZERO;
        for (qx, qy) in [
            (0, z),
            (2 * z, z),
            (z, 0),
            (z, 2 * z),
            (z / 2, z / 2),
            (z + z / 2, z / 2),
        ] {
            assert!(oct_upper(qx, qy), "{qx}, {qy}");
        }
        assert!(!oct_upper(0, 0));
    }

    #[test]
    fn weights_sum_to_255() {
        for w in [
            [65535, 0, 0, 0],
            [30000, 35535, 0, 0],
            [21845, 21845, 21845, 0],
            [16384, 16384, 16384, 16383],
            [100, 200, 65000, 235],
        ] {
            let q = weights_u8(w);
            assert_eq!(q.iter().map(|&x| x as u32).sum::<u32>(), 255, "{w:?}: {q:?}");
            for k in 0..4 {
                let err = (q[k] as f32 / 255.0 - w[k] as f32 / 65535.0).abs();
                assert!(err <= 1.0 / 255.0, "{w:?}: {q:?}");
            }
        }
    }

    #[test]
    fn a_block_decodes_to_its_vertices() {
        let vertex = |i: u32| {
            let f = i as f32;
            Vertex {
                position: [0.25 * f - 1.0, 1.5, -2.0 + 0.1 * f],
                normal: [0.0, 1.0, 0.0],
                tangent: [1.0, 0.0, 0.0, if i.is_multiple_of(2) { 1.0 } else { -1.0 }],
                uv0: [-3.0 + f, 0.5],
                uv1: [0.0, 0.0],
                color: [65535; 4],
                joints: [i as u16, 2, 0, 0],
                weights: [40000, 25535, 0, 0],
            }
        };
        let vertices: Vec<Vertex> = (0..5).map(vertex).collect();
        let m = Model {
            vertices: vertices.clone(),
            ..Default::default()
        };
        let p = Primitive {
            material: 0,
            layout: Layout::Skinned,
            first_vertex: 0,
            vertex_count: 5,
            first_index: 0,
            index_count: 0,
        };
        let b = m.gpu_block(&p).unwrap();
        let s = b.streams;
        assert_eq!((s.uv[1], s.color), (NONE, NONE), "constant streams are left out");
        assert_eq!(s.uv_range[0].extent, [4.0, 0.0]);
        // position 10, frame 5, uv0 5, joints 10, weights 5, each from a
        // multiple of 4 words.
        assert_eq!([s.position, s.frame, s.uv[0], s.joints, s.weights], [0, 12, 20, 28, 40]);
        assert_eq!(b.words.len(), 48);
        for (i, want) in vertices.iter().enumerate() {
            let got = s.vertex(&b.words, i as u32);
            for k in 0..3 {
                assert!((got.position[k] - want.position[k]).abs() <= 2f32.powi(-10), "{i}");
            }
            assert!((got.uv0[0] - want.uv0[0]).abs() <= 4.0 / 65535.0);
            assert_eq!(got.uv0[1], 0.5);
            assert_eq!(got.tangent[3], want.tangent[3]);
            assert_eq!(got.color, [65535; 4]);
            assert_eq!(got.joints, want.joints);
            assert_eq!(got.weights, [156 * 257, 99 * 257, 0, 0]);
        }
        let mut far = m.clone();
        far.vertices[0].position[0] = 70000.0;
        assert!(far.gpu_block(&p).is_err(), "a position f16 cannot hold");
    }
}
