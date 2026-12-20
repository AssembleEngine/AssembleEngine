//! Deformation: dents, crumpling, warping and sag.
//!
//! Every pass moves welds, by a function of where the weld was: the vertices
//! a seam or a hard edge split move together, so no crack opens. The
//! normals follow afterwards ([`Before::turn`]): each vertex's is turned as
//! its own triangles turned, which keeps a hard edge hard and a smooth
//! surface smooth.

use crate::mesh::{Mesh, unit_or};
use crate::parts::Fate;
use crate::recipe::Recipe;
use crate::rng::{Rng, noise3};
use glam::{Quat, Vec3};

/// The triangles' facings before a deformation.
pub struct Before(Vec<Vec3>);

impl Before {
    pub fn of(mesh: &Mesh) -> Before {
        Before(mesh.tris.iter().map(|t| mesh.facing(t)).collect())
    }

    /// Turns each vertex's normal and tangent by the turn of its triangles
    /// since, weighted by their areas.
    pub fn turn(&self, mesh: &mut Mesh) {
        let mut normals = vec![Vec3::ZERO; mesh.vertices.len()];
        let mut tangents = vec![Vec3::ZERO; mesh.vertices.len()];
        for (t, &before) in mesh.tris.iter().zip(&self.0) {
            let after = mesh.facing(t);
            let (b, a) = (before.normalize_or_zero(), after.normalize_or_zero());
            if b == Vec3::ZERO || a == Vec3::ZERO {
                continue;
            }
            let turn = Quat::from_rotation_arc(b, a);
            let weight = after.length();
            for &v in &t.v {
                let vertex = &mesh.vertices[v as usize];
                let tangent = Vec3::new(vertex.tangent[0], vertex.tangent[1], vertex.tangent[2]);
                normals[v as usize] += turn * Vec3::from(vertex.normal) * weight;
                tangents[v as usize] += turn * tangent * weight;
            }
        }
        for (i, v) in mesh.vertices.iter_mut().enumerate() {
            let tangent = Vec3::new(v.tangent[0], v.tangent[1], v.tangent[2]);
            let t = unit_or(tangents[i], tangent);
            v.normal = unit_or(normals[i], Vec3::from(v.normal)).to_array();
            v.tangent = [t.x, t.y, t.z, v.tangent[3]];
        }
    }
}

/// A dent: where, how wide.
#[derive(Clone, Copy, Debug)]
pub struct Dent {
    pub at: Vec3,
    pub radius: f32,
}

/// Dents and crumples the parts whose fate is [`Fate::Deformed`]. A weld
/// such a part shares with any other part stays where it is. `scale`: the
/// footprint. Returns the dents.
pub fn dent(mesh: &mut Mesh, fates: &[Fate], recipe: &Recipe, scale: f32) -> Vec<Dent> {
    let mut rng = Rng::new(recipe.seed, 4);
    let mut free = vec![true; mesh.welds as usize];
    // Triangles to hit, by area.
    let (mut targets, mut total) = (Vec::new(), 0.0f32);
    for t in &mesh.tris {
        if fates[t.part as usize] == Fate::Deformed {
            total += mesh.area(t);
            targets.push((total, *t));
        } else {
            for &v in &t.v {
                free[mesh.weld[v as usize] as usize] = false;
            }
        }
    }
    if targets.is_empty() || total <= 0.0 {
        return Vec::new();
    }
    let mut dents = Vec::new();
    let mut pushes = Vec::new();
    for _ in 0..recipe.dents {
        let pick = rng.unit() * total;
        let t = targets[targets.partition_point(|x| x.0 <= pick).min(targets.len() - 1)].1;
        let [a, b, c] = mesh.corners(&t);
        // Into the surface, a little downwards, a little anywhere.
        let inward = -unit_or(mesh.facing(&t), Vec3::Y);
        let push = unit_or(inward + Vec3::NEG_Y * 0.35 + rng.direction() * 0.25, inward);
        let depth = recipe.dent_depth * scale * rng.range(0.6, 1.0);
        let radius = recipe.dent_radius * scale * rng.range(0.7, 1.0);
        dents.push(Dent {
            at: (a + b + c) / 3.0,
            radius,
        });
        pushes.push(push * depth);
    }
    let mut at = mesh.weld_positions();
    let frequency = 5.0 / scale.max(1e-6);
    for (w, p) in at.iter_mut().enumerate() {
        if !free[w] {
            continue;
        }
        let from = *p;
        for (d, push) in dents.iter().zip(&pushes) {
            let t = (from - d.at).length() / d.radius.max(1e-6);
            if t < 1.0 {
                let fall = (1.0 - t * t) * (1.0 - t * t);
                *p += *push * fall;
            }
        }
        *p += noise3(recipe.seed ^ 0xC0DE, from * frequency) * recipe.crumple * scale;
    }
    mesh.set_weld_positions(&at);
    dents
}

/// Makes every part uneven: each weld moves by a noise of where it is, up
/// to `recipe.batter` footprints. `scale`: the footprint.
pub fn batter(mesh: &mut Mesh, recipe: &Recipe, scale: f32) {
    if recipe.batter <= 0.0 {
        return;
    }
    let frequency = 9.0 / scale.max(1e-6);
    let mut at = mesh.weld_positions();
    for p in &mut at {
        *p += noise3(recipe.seed ^ 0xBA77, *p * frequency) * recipe.batter * scale;
    }
    mesh.set_weld_positions(&at);
}

/// How much of the height, from the ground up, [`warp`] leaves in place.
const FOOT: f32 = 0.12;

/// Pulls the whole mesh out of true: its top moves by up to `recipe.warp` of
/// its height, what is lower by less, each place on the ground plan its own
/// way (so two posts lean apart). `lo`, `hi`: the mesh's box; `scale`: the
/// footprint.
pub fn warp(mesh: &mut Mesh, recipe: &Recipe, lo: Vec3, hi: Vec3, scale: f32) {
    let height = hi.y - lo.y;
    if recipe.warp <= 0.0 || height <= 0.0 {
        return;
    }
    let all = Rng::new(recipe.seed, 9).heading();
    let mut at = mesh.weld_positions();
    for p in &mut at {
        let up = (((p.y - lo.y) / height - FOOT) / (1.0 - FOOT)).clamp(0.0, 1.0);
        let place = Vec3::new(p.x, 0.25 * p.y, p.z) * (1.6 / scale.max(1e-6));
        let way = all * 0.5 + noise3(recipe.seed ^ 0x3A49, place) * Vec3::new(1.0, 0.3, 1.0);
        *p += way * (recipe.warp * height * up);
    }
    mesh.set_weld_positions(&at);
}

/// Presses the whole mesh towards the ground (y = 0) by `recipe.sag` of its
/// height, spreading it as it goes down.
pub fn sag(mesh: &mut Mesh, recipe: &Recipe, centre: Vec3) {
    if recipe.sag <= 0.0 {
        return;
    }
    let spread = 1.0 + 0.25 * recipe.sag;
    let mut at = mesh.weld_positions();
    for p in &mut at {
        *p = Vec3::new(
            centre.x + (p.x - centre.x) * spread,
            p.y * (1.0 - recipe.sag),
            centre.z + (p.z - centre.z) * spread,
        );
    }
    mesh.set_weld_positions(&at);
}
