//! The model API's encoding (docs/animation.md §4): what a model's
//! queries answer, as little-endian 32-bit words, the same for sim guests
//! (`ae_abi::query::MODEL_*`, the engine's model service) and client
//! modules (the `ae_model` imports). Each input starts with the model's id
//! (a `u64`, two words), which the host resolves; the rest is per query:
//!
//! | Query | Input after the id | Output |
//! |---|---|---|
//! | [`Op::Info`] | — | bones, clips, footprint, min (3 f32), max (3 f32), then the box of the pose it stands in, min (3 f32), max (3 f32) (the first again when its rest pose is one) |
//! | [`Op::Clip`] | clip (from 1) | duration, tracks (nothing: no such clip) |
//! | [`Op::Chain`] | bone | count, then from the bone to the root: index, rest local as 12 f32 (3x4, rows first) |
//! | [`Op::Bone`] | bone | parent (`u32::MAX`: a root), translation (3), rotation (4), scale (3) |
//! | [`Op::Track`] | clip (from 1), bone | presence ([`crate::presence`]), key count, then the keys that fit ([`crate::Key`]: position, time, rotation, scale, flags; 12 words) |
//!
//! Names (clip and bone, by model) are published separately
//! ([`names`]).

use crate::{KEY_BYTES, Model};
use anyhow::{Context as _, Result};

/// A model query.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Info,
    Clip,
    Chain,
    Bone,
    Track,
}

/// A column-major 4x4 matrix's top three rows, rows first.
pub fn affine_rows(m: &[f32; 16]) -> [f32; 12] {
    std::array::from_fn(|k| {
        let (r, c) = (k / 4, k % 4);
        m[c * 4 + r]
    })
}

/// Input word `k` (the id is words 0 and 1).
fn word(input: &[u8], k: usize) -> Result<u32> {
    input
        .get(4 * k..4 * k + 4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .context("query input too short")
}

/// The model id an input starts with.
pub fn model_id(input: &[u8]) -> Result<u64> {
    input
        .get(..8)
        .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
        .context("query input too short")
}

/// Writes words into `out`, as many as fit, and counts what it wrote.
struct Out<'a> {
    out: &'a mut [u8],
    at: usize,
}

impl Out<'_> {
    fn u32(&mut self, v: u32) {
        if self.at + 4 <= self.out.len() {
            self.out[self.at..self.at + 4].copy_from_slice(&v.to_le_bytes());
            self.at += 4;
        }
    }

    fn f32s(&mut self, v: &[f32]) {
        for x in v {
            self.u32(x.to_bits());
        }
    }
}

/// Answer `op` about `m` (the model `input`'s id names) into `out`: the
/// bytes written (0: no such clip or bone; a short `out` takes what fits).
pub fn query(m: &Model, op: Op, input: &[u8], out: &mut [u8]) -> Result<usize> {
    let mut o = Out { out, at: 0 };
    match op {
        Op::Info => {
            o.u32(m.bones.len() as u32);
            o.u32(m.clips.len() as u32);
            o.f32s(&[m.footprint()]);
            o.f32s(&m.bounds.min);
            o.f32s(&m.bounds.max);
            let stance = m.stance.as_ref().unwrap_or(&m.bounds);
            o.f32s(&stance.min);
            o.f32s(&stance.max);
        }
        Op::Clip => {
            let Some(c) = (word(input, 2)? as usize).checked_sub(1).and_then(|c| m.clips.get(c)) else {
                return Ok(0);
            };
            o.f32s(&[c.duration]);
            o.u32(c.tracks.len() as u32);
        }
        Op::Chain => {
            let bone = word(input, 2)? as usize;
            if bone >= m.bones.len() {
                return Ok(0);
            }
            let mut chain = vec![bone];
            while let Some(p) = m.bones[*chain.last().unwrap()].parent {
                chain.push(p as usize);
            }
            o.u32(chain.len() as u32);
            for b in chain {
                o.u32(b as u32);
                o.f32s(&affine_rows(&m.bones[b].rest));
            }
        }
        Op::Bone => {
            let Some(b) = m.bones.get(word(input, 2)? as usize) else {
                return Ok(0);
            };
            o.u32(b.parent.unwrap_or(u32::MAX));
            o.f32s(&b.translation);
            o.f32s(&b.rotation);
            o.f32s(&b.scale);
        }
        Op::Track => {
            let (clip, bone) = (word(input, 2)? as usize, word(input, 3)?);
            let Some(t) = clip.checked_sub(1).and_then(|c| m.track(c, bone)) else {
                o.u32(0);
                o.u32(0);
                return Ok(o.at);
            };
            o.u32(t.presence as u32);
            o.u32(t.keys.len as u32);
            for k in m.track_keys(t) {
                if o.at + KEY_BYTES > o.out.len() {
                    break;
                }
                o.f32s(&k.position);
                o.f32s(&[k.time]);
                o.f32s(&k.rotation);
                o.f32s(&k.scale);
                o.u32(k.flags);
            }
        }
    }
    Ok(o.at)
}

/// What a name names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Name {
    /// A clip, numbered from 1.
    Clip,
    /// A bone, from 0.
    Bone,
}

/// `m`'s names: each clip's and bone's, with its number.
pub fn names(m: &Model) -> impl Iterator<Item = (Name, &str, u32)> {
    let clips = m
        .clips
        .iter()
        .enumerate()
        .map(|(k, c)| (Name::Clip, c.name.as_str(), k as u32 + 1));
    let bones = m
        .bones
        .iter()
        .enumerate()
        .map(|(k, b)| (Name::Bone, b.name.as_str(), k as u32));
    clips.chain(bones)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn affine_rows_are_the_top_three_rows() {
        let m = glam::Mat4::from_cols_array(&[1., 2., 3., 0., 4., 5., 6., 0., 7., 8., 9., 0., 10., 11., 12., 1.]);
        assert_eq!(
            affine_rows(&m.to_cols_array()),
            [1., 4., 7., 10., 2., 5., 8., 11., 3., 6., 9., 12.]
        );
    }
}
