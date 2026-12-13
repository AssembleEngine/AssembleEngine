//! A primitive's vertices packed for the GPU (vertex pulling): one stream
//! per attribute, not interleaved, so a pass reads only the streams it
//! uses (the shadow casters: positions and the skin).
//!
//! The streams of one primitive (at one level of detail) follow each other
//! in a block of 4-byte words, `n` vertices each:
//!
//! | stream | words | per vertex |
//! |---|---|---|
//! | position | `2n` | x, y as f16 (word 0); z as f16 (word 1's low half; bits 16..25 the tangent's second octahedral code) |
//! | frame | `n` | the normal's octahedral codes, the tangent's first one and the bitangent's sign ([`encode_frame`]) |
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
//! distance from the model's origin); the normal and the tangent each on
//! the octahedral map, 10 bits a coordinate with the rounding searched
//! (the tangent stored as given, not made normal to the normal: the shading
//! does that); uvs 1/65535 of their range, colours 1/255, weights 1/255.

use anyhow::{Result, ensure};
use glam::{Vec2, Vec3};

use crate::{Layout, Model, Primitive, Vertex};

/// A stream left out.
pub const NONE: u32 = u32::MAX;

/// Every stream starts, and every block ends, on a multiple of this many
/// words (16 bytes): placed at such a word, a block's 8-byte streams
/// (positions, skinned joints) can be read a vertex a load.
pub const ALIGN_WORDS: usize = 4;

/// The frame ([`encode_frame`]): the normal's and the tangent's octahedral
/// codes and the bitangent's sign, in the frame word and the high half of
/// the position stream's second word.
pub mod frame {
    /// Bits of each octahedral code.
    pub const OCT_BITS: u32 = 10;
    /// The code of octahedral coordinate 0: codes `0..=2 * OCT_ZERO` hold
    /// -1..=1 in even steps, so 0 and the folds are exact (1023 is not
    /// written).
    pub const OCT_ZERO: u32 = 511;
    pub const OCT_MASK: u32 = (1 << OCT_BITS) - 1;
    /// The frame word: the normal's codes in bits 0..9 and 10..19, the
    /// tangent's first code in bits 20..29 (bit 30 is 0).
    pub const NORMAL_Y_SHIFT: u32 = OCT_BITS;
    pub const TANGENT_X_SHIFT: u32 = 2 * OCT_BITS;
    /// The bitangent's sign is negative (the tangent's w, glTF's
    /// convention): the frame word's bit 31.
    pub const BITANGENT_NEGATIVE: u32 = 1 << 31;
    /// The tangent's second code: bits 16..25 of the position stream's
    /// second word, above z's f16 (bits 26..31 are 0).
    pub const TANGENT_Y_SHIFT: u32 = 16;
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
    ((q as f32 - frame::OCT_ZERO as f32) * (1.0 / frame::OCT_ZERO as f32)).clamp(-1.0, 1.0)
}

/// The unit direction octahedral codes (qx, qy) hold.
fn oct_direction(qx: u32, qy: u32) -> Vec3 {
    Vec3::from(octahedral_direction([oct_value(qx), oct_value(qy)]))
}

/// A direction's octahedral codes, each coordinate rounded down or up,
/// whichever of the four pairs strays least from it. A direction that
/// vanishes takes the codes of +z.
fn oct_codes(d: Vec3) -> (u32, u32) {
    let want = d.normalize_or(Vec3::Z);
    let e = octahedral(want.into());
    let zero = frame::OCT_ZERO as f32;
    let near = |v: f32| {
        let x = (v * zero + zero).clamp(0.0, 2.0 * zero);
        [x.floor() as u32, x.ceil() as u32]
    };
    let mut best = (f32::INFINITY, (frame::OCT_ZERO, frame::OCT_ZERO));
    for qx in near(e[0]) {
        for qy in near(e[1]) {
            let err = (oct_direction(qx, qy) - want).length_squared();
            if err < best.0 {
                best = (err, (qx, qy));
            }
        }
    }
    best.1
}

/// A vertex's frame: the normal and the tangent each on the octahedral map
/// (10 bits a coordinate, [`frame::OCT_ZERO`], the rounding searched), the
/// tangent as given (not made normal to the normal: the shading does that),
/// and the bitangent's sign (`tangent[3] < 0`). Returns the frame word and
/// the bits to or into the position stream's second word ([`frame`] has
/// the layout).
///
/// [`decode_frame`] and `units_models.glsl`'s `decodeFrame` read it.
pub fn encode_frame(normal: [f32; 3], tangent: [f32; 4]) -> (u32, u32) {
    let (nx, ny) = oct_codes(Vec3::from(normal));
    let (tx, ty) = oct_codes(Vec3::new(tangent[0], tangent[1], tangent[2]));
    let mut w = nx | ny << frame::NORMAL_Y_SHIFT | tx << frame::TANGENT_X_SHIFT;
    if tangent[3] < 0.0 {
        w |= frame::BITANGENT_NEGATIVE;
    }
    (w, ty << frame::TANGENT_Y_SHIFT)
}

/// A frame's unit normal and tangent (w: the bitangent's sign, ±1), from
/// its frame word and the position stream's second word.
pub fn decode_frame(w: u32, position1: u32) -> ([f32; 3], [f32; 4]) {
    let m = frame::OCT_MASK;
    let n = oct_direction(w & m, (w >> frame::NORMAL_Y_SHIFT) & m);
    let t = oct_direction(
        (w >> frame::TANGENT_X_SHIFT) & m,
        (position1 >> frame::TANGENT_Y_SHIFT) & m,
    );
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

        let frames: Vec<(u32, u32)> = vs.iter().map(|v| encode_frame(v.normal, v.tangent)).collect();
        let position = take(&mut words);
        for (v, f) in vs.iter().zip(&frames) {
            let [x, y, z] = v.position;
            words.push(half2(x, y)?);
            words.push(half2(z, 0.0)? | f.1);
        }
        let frame = take(&mut words);
        words.extend(frames.iter().map(|f| f.0));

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
        let (normal, tangent) = decode_frame(at(self.frame, v), p1);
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
    fn sphere(n: usize) -> impl Iterator<Item = Vec3> + Clone {
        (0..n).flat_map(move |i| {
            (0..2 * n).map(move |j| {
                let theta = std::f32::consts::PI * i as f32 / (n - 1) as f32;
                let phi = std::f32::consts::PI * j as f32 / n as f32;
                Vec3::new(theta.sin() * phi.cos(), theta.sin() * phi.sin(), theta.cos())
            })
        })
    }

    #[test]
    fn frames_round_trip_on_the_octahedral_map() {
        // The normal and the tangent are coded apart, so each takes every
        // direction once, paired with one far round the sphere.
        let (mut normal, mut tangent) = (0.0f32, 0.0f32);
        for (n, t) in sphere(120).zip(sphere(120).cycle().skip(7919)) {
            for sign in [1.0, -1.0] {
                let (w, p) = encode_frame(n.into(), [t.x, t.y, t.z, sign]);
                assert_eq!(w & (1 << 30), 0);
                assert_eq!(p & !(frame::OCT_MASK << frame::TANGENT_Y_SHIFT), 0);
                let (gn, gt) = decode_frame(w, p);
                let (gn, t3) = (Vec3::from(gn), Vec3::new(gt[0], gt[1], gt[2]));
                normal = normal.max(gn.angle_between(n).to_degrees());
                tangent = tangent.max(t3.angle_between(t).to_degrees());
                assert_eq!(gt[3], sign);
                assert!((t3.length() - 1.0).abs() < 1e-5 && (gn.length() - 1.0).abs() < 1e-5);
            }
        }
        // 10 bits a coordinate, the rounding searched: 0.153° and 0.141° at
        // worst on this grid, 0.159° on the game's models (2026-12-11).
        assert!(normal < 0.2 && tangent < 0.2, "normal {normal}°, tangent {tangent}°");
        // Axis directions are exact, and a vanishing one is up.
        for a in [Vec3::X, Vec3::NEG_X, Vec3::Y, Vec3::NEG_Y, Vec3::Z, Vec3::NEG_Z] {
            let (w, p) = encode_frame(a.into(), [a.x, a.y, a.z, 1.0]);
            let (gn, gt) = decode_frame(w, p);
            assert!(Vec3::from(gn).angle_between(a) < 1e-6, "{a}");
            assert!(Vec3::new(gt[0], gt[1], gt[2]).angle_between(a) < 1e-6, "{a}");
        }
        let (w, p) = encode_frame([0.0; 3], [0.0; 4]);
        let (gn, gt) = decode_frame(w, p);
        assert_eq!((gn, [gt[0], gt[1], gt[2]]), ([0.0, 0.0, 1.0], [0.0, 0.0, 1.0]));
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
