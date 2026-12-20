//! Levels of detail the file brings itself ([`crate::Options::levels`]).
//!
//! A plant is leaves and twigs, hundreds of separate cards: simplifying its
//! mesh ([`crate::lod`]) can only drop some, and a crown thins out and
//! grows bald with the distance. Who made it knows better: fewer cards, each
//! larger, so that the crown covers what it did (`tools/props/plants.py`).
//! Such a file has a node `LOD0` (the full level), `LOD1`, … at the scene's
//! root, all in one place, each with a mesh of the same materials; the
//! nodes past the first name their error in metres in `extras`:
//! `{"error": 0.25}`.

use crate::scan::Pixels;
use ae_model::ktx::Image;
use ae_model::{Lod, LodPrimitive, Model};
use anyhow::{Context as _, Result, ensure};

/// `LOD3` → 3.
fn level_of(name: &str) -> Option<usize> {
    name.strip_prefix("LOD")?.parse().ok()
}

/// Turns `model`, every level's primitives side by side, into level 0 and
/// [`Model::lods`].
pub(crate) fn gather(model: &mut Model, doc: &gltf::Document) -> Result<()> {
    let errors = doc
        .nodes()
        .filter_map(|n| Some((level_of(n.name()?)?, n)))
        .map(|(level, n)| {
            let extras = n.extras().as_ref().map(|e| e.get());
            let error = extras
                .and_then(|e| serde_json::from_str::<serde_json::Value>(e).ok())
                .and_then(|e| e.get("error")?.as_f64());
            (level, error.map(|e| e as f32))
        })
        .collect::<std::collections::BTreeMap<_, _>>();
    ensure!(
        !errors.is_empty() && errors.keys().copied().eq(0..errors.len()),
        "its levels of detail are the nodes LOD0, LOD1, …; it has {:?}",
        errors.keys()
    );
    let level = |model: &Model, p: &ae_model::Primitive| -> Result<usize> {
        let joint = model.vertices[p.first_vertex as usize].joints[0];
        let bone = &model.bones[model.joints[joint as usize].bone as usize];
        level_of(&bone.name).with_context(|| format!("node {} is of no level", bone.name))
    };
    let levels = model
        .primitives
        .iter()
        .map(|p| level(model, p))
        .collect::<Result<Vec<_>>>()?;
    let place = |model: &Model, joint: u16| {
        let j = &model.joints[joint as usize];
        (model.bones[j.bone as usize].rest, model.bones[j.bone as usize].parent)
    };
    let (mut vertices, mut indices, mut joint) = (Vec::new(), Vec::new(), None);
    let (mut full, mut lods) = (Vec::new(), Vec::new());
    for (&l, &error) in &errors {
        // This level alone, a primitive a material.
        let mut own = model.clone();
        let mut of = levels.iter();
        own.primitives.retain(|_| of.next() == Some(&l));
        own.merge_primitives();
        ensure!(!own.primitives.is_empty(), "LOD{l} has no mesh");
        let mut ranges = Vec::new();
        let materials = if l == 0 { &own.primitives } else { &full };
        for material in materials.iter().map(|p| p.material) {
            let mut same = own.primitives.iter().filter(|p| p.material == material);
            let (Some(p), None, true) = (same.next(), same.next(), own.primitives.len() == materials.len()) else {
                anyhow::bail!("LOD{l} has not the materials of LOD0");
            };
            let base = vertices.len() as u32;
            for v in &own.vertices[p.first_vertex as usize..(p.first_vertex + p.vertex_count) as usize] {
                let first = *joint.get_or_insert(v.joints[0]);
                ensure!(
                    p.layout == ae_model::Layout::Rigid && place(model, first) == place(model, v.joints[0]),
                    "LOD{l} is not in LOD0's place, or skinned"
                );
                vertices.push(ae_model::Vertex { joints: [0; 4], ..*v });
            }
            ranges.push(LodPrimitive {
                first_vertex: base,
                vertex_count: p.vertex_count,
                first_index: indices.len() as u32,
                index_count: p.index_count,
            });
            indices.extend(&own.indices[p.first_index as usize..(p.first_index + p.index_count) as usize]);
        }
        if l == 0 {
            full = own.primitives.clone();
            for (p, r) in full.iter_mut().zip(&ranges) {
                (p.first_vertex, p.first_index) = (r.first_vertex, r.first_index);
            }
        } else {
            lods.push(Lod {
                error: error.with_context(|| format!("LOD{l} names no error"))?,
                primitives: ranges,
            });
        }
    }
    let joint = model.joints[joint.expect("a vertex") as usize].clone();
    (model.vertices, model.indices) = (vertices, indices);
    (model.primitives, model.lods) = (full, lods);
    // The full level's node is the only bone left.
    let bone = model.bones[joint.bone as usize].clone();
    ensure!(bone.parent == Some(0), "LOD0 is not at the scene's root");
    model.bones = vec![model.bones[0].clone(), bone];
    model.joints = vec![ae_model::Joint { bone: 1, ..joint }];
    Ok(())
}

/// A cut-out texture's BC7 mips. An average of a thin leaf's alpha falls
/// under the cutoff, and the plant with it, so every mip's alpha is scaled
/// until as much of it passes as of the first (Castaño 2010), as a sampler
/// sees it ([`passing`]). The colour is averaged by alpha: none of the
/// background's comes in.
pub(crate) fn masked_mips(p: &Pixels, cutoff: f32) -> Result<Image> {
    let mut image: Option<Image> = None;
    for mip in masked_levels(p, cutoff)? {
        let level = crate::textures::bc7(&mip.rgba, mip.width as u32, mip.height as u32, true, false)?;
        match &mut image {
            None => image = Some(level),
            Some(i) => i.levels.extend(level.levels),
        }
    }
    image.context("no texels")
}

/// How much of a texture passes the cutoff, sampled bilinearly at 4x4 points
/// a texel (it repeats). Counting the texels instead took a twig one texel
/// wide for as wide as a texel; between two texels it is under the cutoff,
/// and a bush lost a third of its twigs at its second mip.
fn passing(alpha: &[f32], width: usize, cutoff: f32) -> f32 {
    const POINTS: usize = 4;
    let height = alpha.len() / width;
    let mut count = 0usize;
    for y in 0..height {
        let (row, below) = (
            &alpha[y * width..][..width],
            &alpha[(y + 1) % height * width..][..width],
        );
        for x in 0..width {
            let right = (x + 1) % width;
            let (a, b, c, d) = (row[x], row[right], below[x], below[right]);
            if a.max(b).max(c).max(d) < cutoff {
                continue;
            }
            for k in 0..POINTS * POINTS {
                let at = |i: usize| (i as f32 + 0.5) / POINTS as f32;
                let (u, v) = (at(k % POINTS), at(k / POINTS));
                let (top, bottom) = (a + (b - a) * u, c + (d - c) * u);
                count += usize::from(top + (bottom - top) * v >= cutoff);
            }
        }
    }
    count as f32 / (alpha.len() * POINTS * POINTS) as f32
}

fn masked_levels(p: &Pixels, cutoff: f32) -> Result<Vec<Pixels>> {
    let linear = |c: u8| {
        let c = c as f32 / 255.0;
        if c <= 0.04045 {
            c / 12.92
        } else {
            libm::powf((c + 0.055) / 1.055, 2.4)
        }
    };
    let srgb = |c: f32| {
        let c = if c <= 0.0031308 {
            c * 12.92
        } else {
            1.055 * libm::powf(c, 1.0 / 2.4) - 0.055
        };
        (c * 255.0).round() as u8
    };
    let (mut w, mut h) = (p.width, p.height);
    ensure!(
        w.is_power_of_two() && h.is_power_of_two(),
        "a cut-out texture of {w}x{h}"
    );
    let mut texels: Vec<[f32; 4]> = p
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .map(|t| [linear(t[0]), linear(t[1]), linear(t[2]), t[3] as f32 / 255.0])
        .collect();
    let scaled = |texels: &[[f32; 4]], by: f32| -> Vec<f32> { texels.iter().map(|t| (t[3] * by).min(1.0)).collect() };
    let wanted = passing(&scaled(&texels, 1.0), w, cutoff);
    let mut out = vec![p.clone()];
    while w > 1 || h > 1 {
        let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
        let (sx, sy) = (w / nw, h / nh);
        texels = (0..nw * nh)
            .map(|i| {
                let (x, y) = (i % nw * sx, i / nw * sy);
                let under: Vec<[f32; 4]> = (0..sx * sy).map(|k| texels[(y + k / sx) * w + x + k % sx]).collect();
                let alpha: f32 = under.iter().map(|t| t[3]).sum();
                let colour = |c: usize| match alpha > 1e-4 {
                    true => under.iter().map(|t| t[c] * t[3]).sum::<f32>() / alpha,
                    false => under.iter().map(|t| t[c]).sum::<f32>() / under.len() as f32,
                };
                [colour(0), colour(1), colour(2), alpha / under.len() as f32]
            })
            .collect();
        (w, h) = (nw, nh);
        // The least scale that lets enough texels pass.
        let (mut low, mut high) = (0.0f32, 16.0f32);
        for _ in 0..24 {
            let mid = 0.5 * (low + high);
            if passing(&scaled(&texels, mid), w, cutoff) < wanted {
                low = mid;
            } else {
                high = mid;
            }
        }
        let rgba = texels.iter().flat_map(|t| {
            let alpha = ((t[3] * high).min(1.0) * 255.0).round() as u8;
            [srgb(t[0]), srgb(t[1]), srgb(t[2]), alpha]
        });
        out.push(Pixels {
            width: w,
            height: h,
            rgba: rgba.collect(),
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Thin blades here and there: plain mips would fade them out under
    /// the cutoff, and their green into the background's red.
    #[test]
    fn a_thin_leafs_mips_keep_its_cover_and_colour() {
        let (width, height) = (64, 64);
        let rgba = (0..width * height)
            .flat_map(|i| match i % 64 * 7 % 23 == 0 {
                true => [40, 160, 40, 255],
                false => [255, 0, 0, 0],
            })
            .collect();
        let levels = masked_levels(&Pixels { width, height, rgba }, 0.5).unwrap();
        assert_eq!(levels.len(), 7);
        let cover = |p: &Pixels| {
            let alpha: Vec<f32> = p.rgba.as_chunks::<4>().0.iter().map(|t| t[3] as f32 / 255.0).collect();
            passing(&alpha, p.width, 0.49)
        };
        let full = cover(&levels[0]);
        assert!(full < 0.1, "{full}");
        for l in &levels[1..] {
            assert!(cover(l) >= full, "{}: {} of {full}", l.width, cover(l));
            let seen = l.rgba.as_chunks::<4>().0.iter().filter(|t| t[3] > 127);
            assert!(seen.clone().count() > 0 && seen.clone().all(|t| t[1] > 150 && t[0] < 50));
        }
        // Wider leaves cover what they did, no more.
        let rgba = (0..width * height)
            .flat_map(|i| {
                let (x, y) = ((i % 64 % 17) as f32 - 8.0, (i / 64 % 13) as f32 - 6.0);
                [40, 160, 40, if x * x + 3.0 * y * y < 40.0 { 255 } else { 0 }]
            })
            .collect();
        let levels = masked_levels(&Pixels { width, height, rgba }, 0.5).unwrap();
        let full = cover(&levels[0]);
        for l in &levels[1..3] {
            assert!(
                (full..1.3 * full).contains(&cover(l)),
                "{}: {} of {full}",
                l.width,
                cover(l)
            );
        }
    }
}
