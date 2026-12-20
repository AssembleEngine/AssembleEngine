//! Parts: what the shares pick. The mesh is divided into parts
//! ([`crate::Split`]), and the recipe's shares of its surface choose which
//! parts are broken off and which are deformed.

use crate::mesh::{KEEP, Mesh};
use crate::recipe::{Recipe, Split};
use crate::rng::Rng;
use ae_model::Model;
use glam::Vec3;
use std::collections::HashMap;

#[derive(Clone, Debug, Default)]
pub struct Part {
    pub area: f32,
    /// Of its surface.
    pub centre: Vec3,
}

/// What became of a part.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fate {
    Kept,
    Deformed,
    Shredded,
}

/// Per joint, its limb (a bone): the highest bone above it whose subtree
/// carries at most `share` of the surface, or its own bone if that carries
/// more.
fn limbs(model: &Model, mesh: &Mesh, share: f32) -> Vec<u32> {
    let mut below = vec![0.0f32; model.bones.len()];
    for t in &mesh.tris {
        below[model.joints[t.joint as usize].bone as usize] += mesh.area(t);
    }
    // Parents come first: add each subtree to its parent's, last bone first.
    for b in (1..model.bones.len()).rev() {
        let parent = model.bones[b].parent.unwrap() as usize;
        below[parent] += below[b];
    }
    let most = share * below[0];
    model
        .joints
        .iter()
        .map(|j| {
            let mut limb = j.bone;
            while let Some(parent) = model.bones[limb as usize].parent {
                if below[parent as usize] > most {
                    break;
                }
                limb = parent;
            }
            limb
        })
        .collect()
}

/// Rounds of [`settle`].
const ROUNDS: usize = 4;

/// Evens out where one key's triangles meet another's across a skin: a
/// triangle takes the key two or three of its neighbours (across its edges)
/// share. A blended skin gives each triangle the joint that carries most of
/// it, which leaves stray triangles and a ragged line where two joints
/// carry about as much; a rigid piece's triangles all agree and stay.
fn settle(mesh: &Mesh, keys: &mut [(u32, u32)]) {
    let weld = |t: usize, k: usize| mesh.weld[mesh.tris[t].v[k % 3] as usize];
    let mut across: HashMap<(u32, u32), usize> = HashMap::new();
    for t in 0..mesh.tris.len() {
        for k in 0..3 {
            across.entry((weld(t, k), weld(t, k + 1))).or_insert(t);
        }
    }
    for _ in 0..ROUNDS {
        let before = keys.to_vec();
        for t in 0..mesh.tris.len() {
            let near: Vec<(u32, u32)> = (0..3)
                .filter_map(|k| across.get(&(weld(t, k + 1), weld(t, k))))
                .map(|&n| before[n])
                .collect();
            for &key in &near {
                if key != before[t] && near.iter().filter(|k| **k == key).count() >= 2 {
                    keys[t] = key;
                }
            }
        }
    }
}

/// Sets every triangle's part and returns the parts, numbered by first
/// appearance.
pub fn divide(mesh: &mut Mesh, model: &Model, recipe: &Recipe) -> Vec<Part> {
    let mut keys: Vec<(u32, u32)> = match recipe.split {
        Split::Shells => mesh.shells().into_iter().map(|s| (s, 0)).collect(),
        Split::Joints => mesh.tris.iter().map(|t| (t.joint as u32, t.cell & !KEEP)).collect(),
        Split::Limbs => {
            let limbs = limbs(model, mesh, recipe.limb);
            mesh.tris
                .iter()
                .map(|t| (limbs[t.joint as usize], t.cell & !KEEP))
                .collect()
        }
        Split::Cells => mesh.tris.iter().map(|t| (0, t.cell & !KEEP)).collect(),
    };
    if matches!(recipe.split, Split::Joints | Split::Limbs) {
        settle(mesh, &mut keys);
    }
    let mut ids: HashMap<(u32, u32), u32> = HashMap::new();
    let mut parts: Vec<Part> = Vec::new();
    for (i, key) in keys.into_iter().enumerate() {
        let next = ids.len() as u32;
        let part = *ids.entry(key).or_insert(next);
        if part == next {
            parts.push(Part::default());
        }
        let t = mesh.tris[i];
        let area = mesh.area(&t);
        let [a, b, c] = mesh.corners(&t);
        parts[part as usize].area += area;
        parts[part as usize].centre += (a + b + c) / 3.0 * area;
        mesh.tris[i].part = part;
    }
    for p in &mut parts {
        if p.area > 0.0 {
            p.centre /= p.area;
        }
    }
    parts
}

/// The parts of `order` not yet taken whose areas come nearest `budget`,
/// taken in order: a part is taken when that brings the sum nearer.
fn take(order: &[usize], parts: &[Part], budget: f32, fates: &mut [Fate], fate: Fate) -> f32 {
    let mut sum = 0.0f32;
    for &i in order {
        let with = sum + parts[i].area;
        if fates[i] == Fate::Kept && (with - budget).abs() < (sum - budget).abs() {
            fates[i] = fate;
            sum = with;
        }
    }
    sum
}

/// Each part's fate: `recipe.deform` of the surface deformed, and
/// `recipe.shred` of the rest broken off. The parts nearest the point of
/// impact go first, by `recipe.focus`; the broken ones before the
/// deformed ones (what took the blow flew off, what stood behind it bent).
pub fn fates(parts: &[Part], recipe: &Recipe, radius: f32, impact: Vec3) -> Vec<Fate> {
    let mut rng = Rng::new(recipe.seed, 3);
    let mut keyed: Vec<(f32, usize)> = parts
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let near = (p.centre - impact).length() / (2.0 * radius).max(1e-6);
            (near * recipe.focus + rng.unit() * (1.0 - recipe.focus), i)
        })
        .collect();
    keyed.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let order: Vec<usize> = keyed.into_iter().map(|k| k.1).collect();
    let total: f32 = parts.iter().map(|p| p.area).sum();
    let mut fates = vec![Fate::Kept; parts.len()];
    let deform = recipe.deform * total;
    // A root is out of the breaking's reach, not the deforming's.
    let root = (0..parts.len())
        .filter(|_| recipe.rooted)
        .min_by(|&a, &b| parts[a].centre.y.total_cmp(&parts[b].centre.y));
    if let Some(root) = root {
        fates[root] = Fate::Deformed;
    }
    take(
        &order,
        parts,
        recipe.shred * (total - deform),
        &mut fates,
        Fate::Shredded,
    );
    if let Some(root) = root {
        fates[root] = Fate::Kept;
    }
    take(&order, parts, deform, &mut fates, Fate::Deformed);
    fates
}
