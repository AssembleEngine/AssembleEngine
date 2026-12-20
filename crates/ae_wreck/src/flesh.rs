//! What a cut through a creature shows: a wound's face in rings of its own
//! colours (the lip, the pale layer under the skin, the meat, the dark
//! middle), with the bone in a limb's; a shot's crater; and either burnt
//! shut.

use crate::cut::{self, Closed, Seg};
use crate::mesh::{Mesh, Tri, unit_or};
use crate::recipe::Recipe;
use crate::rng::{Rng, noise};
use ae_model::Vertex;
use glam::Vec3;
use std::collections::HashMap;

/// Burnt black.
pub const CHAR: Vec3 = Vec3::new(0.02, 0.015, 0.012);

/// The colours of a creature's wounds (linear RGB).
#[derive(Clone, Copy, Debug)]
pub struct Flesh {
    /// From the edge to the middle: a torn or cut face's, and a crater's.
    wound: [Vec3; 5],
    crater: [Vec3; 5],
    bone: Vec3,
    marrow: Vec3,
    /// The largest loop (its radius) that shows a bone.
    bone_within: f32,
}

impl Flesh {
    /// `scale`: the footprint.
    pub fn new(recipe: &Recipe, scale: f32) -> Flesh {
        let flesh = Vec3::from(recipe.interior_colour.unwrap_or(recipe.blood_colour));
        // Cooked by a beam it is brown meat; by anything else, greyer.
        let cooked = if recipe.cauterised() {
            flesh.lerp(Vec3::new(0.26, 0.1, 0.06), 0.9)
        } else {
            flesh.lerp(Vec3::new(0.42, 0.25, 0.17), 0.85)
        };
        let s = recipe.sear;
        Flesh {
            wound: [
                (flesh * 0.45).lerp(CHAR, s),
                flesh.lerp(Vec3::new(0.85, 0.8, 0.7), 0.4).lerp(CHAR, s),
                (flesh * 0.75).lerp(cooked * 0.75, s),
                (flesh * 0.2).lerp(cooked, s),
                (flesh * 0.04).lerp(cooked * 0.9, s),
            ],
            crater: [
                (flesh * 0.35).lerp(CHAR * 2.0, s),
                (flesh * 0.9).lerp(Vec3::new(0.16, 0.045, 0.025), s),
                (flesh * 0.22).lerp(Vec3::new(0.07, 0.02, 0.014), s),
                (flesh * 0.03).lerp(CHAR, s),
                (flesh * 0.01).lerp(CHAR * 0.5, s),
            ],
            bone: Vec3::new(0.8, 0.76, 0.62).lerp(Vec3::new(0.5, 0.45, 0.38), s),
            marrow: (flesh * 0.5).lerp(Vec3::new(0.2, 0.12, 0.08), s),
            bone_within: 0.2 * scale,
        }
    }
}

const HEXAGON: [(f32, f32); 6] = [
    (1.0, 0.0),
    (0.5, 0.866),
    (-0.5, 0.866),
    (-1.0, 0.0),
    (-0.5, -0.866),
    (0.5, -0.866),
];

/// A vertex the wreck adds: at `p`, facing `n`, `u` along the surface, in a
/// colour of its own (linear RGB).
pub fn vertex(p: Vec3, n: Vec3, u: Vec3, colour: Vec3) -> Vertex {
    let c = colour.to_array().map(|x| (x.clamp(0.0, 1.0) * 65535.0).round() as u16);
    Vertex {
        position: p.to_array(),
        normal: n.to_array(),
        tangent: [u.x, u.y, u.z, 1.0],
        uv0: [0.0; 2],
        uv1: [0.0; 2],
        color: [c[0], c[1], c[2], 65535],
        joints: [0; 4],
        weights: [65535, 0, 0, 0],
    }
}

/// Fills the loops of `segs` with layered faces: `depth` loop radii deep (0:
/// flat), `torn` with an uneven edge and a lumpy face, or with `crater` as a
/// lumpy bowl. `marks` collects the loops' points.
#[allow(clippy::too_many_arguments)]
pub fn fill(
    mesh: &mut Mesh,
    segs: &[Seg],
    material: u32,
    depth: f32,
    torn: bool,
    seed: u64,
    marks: &mut Vec<Vec3>,
    style: &Flesh,
    crater: bool,
) -> Closed {
    let mut at = mesh.weld_positions();
    let segs = &cut::bridged(segs, &at)[..];
    let (rings, open) = cut::rings(segs);
    let mut closed = Closed {
        open,
        ..Closed::default()
    };
    let mut moves: HashMap<u32, Vec3> = HashMap::new();
    for chain in rings {
        let count = chain.len();
        if count < 3 {
            continue;
        }
        let welds: Vec<u32> = chain.iter().map(|&i| segs[i].from).collect();
        let mut rim: Vec<Vec3> = welds.iter().map(|&w| at[w as usize]).collect();
        let middle = rim.iter().fold(Vec3::ZERO, |s, p| s + *p) / count as f32;
        let newell = (0..count).fold(Vec3::ZERO, |n, i| {
            n + (rim[i] - middle).cross(rim[(i + 1) % count] - middle)
        });
        let n = newell.normalize_or_zero();
        if n == Vec3::ZERO {
            continue;
        }
        let radius = rim.iter().map(|p| (*p - middle).length()).sum::<f32>() / count as f32;
        let wobble = |k: u64, p: Vec3, per: f32| noise(seed ^ k, (p - middle) * (per / radius.max(1e-6)));
        if torn && !crater {
            for (i, &w) in welds.iter().enumerate() {
                let by = radius * 0.1 * wobble(1, rim[i], 2.5);
                rim[i] += n * by;
                at[w as usize] = rim[i];
                moves.insert(w, rim[i]);
            }
        }
        // The rings inside follow the edge smoothed and laid nearly flat:
        // the edge's zigzag would show as folds all the way to the middle.
        let mut even = rim.clone();
        for _ in 0..6 {
            let before = even.clone();
            for i in 0..count {
                even[i] = (before[(i + count - 1) % count] + before[i] * 2.0 + before[(i + 1) % count]) / 4.0;
            }
        }
        for p in &mut even {
            *p -= n * (0.8 * (*p - middle).dot(n));
        }
        let (fractions, depths, pit, colours) = if crater {
            ([1.0, 0.84, 0.62, 0.38], [0.0, 0.12, 0.7, 1.0], 1.0, style.crater)
        } else {
            ([1.0, 0.9, 0.74, 0.4], [0.0, 0.1, 0.5, 0.9], 1.1, style.wound)
        };
        let base = mesh.vertices.len() as u32;
        let u = unit_or(n.cross(if n.y.abs() < 0.9 { Vec3::Y } else { Vec3::X }), Vec3::X);
        for r in 0..4 {
            for i in 0..count {
                let p = if r == 0 {
                    rim[i]
                } else {
                    let q = middle.lerp(even[i], fractions[r]);
                    let lump = if crater {
                        radius * 0.12 * wobble(2, q, 2.2)
                    } else if torn {
                        radius * 0.1 * wobble(2, q, 3.0)
                    } else {
                        0.0
                    };
                    q - n * (radius * depth * depths[r] - lump)
                };
                let mut colour = colours[r];
                if crater {
                    // Meat is no even colour.
                    colour *= 1.0 + 0.6 * wobble(3, p, 3.5);
                }
                mesh.vertices.push(vertex(p, n, u, colour));
                let weld = if r == 0 { welds[i] } else { mesh.new_weld() };
                mesh.weld.push(weld);
            }
        }
        mesh.vertices
            .push(vertex(middle - n * (radius * depth * pit), n, u, colours[4]));
        let weld = mesh.new_weld();
        mesh.weld.push(weld);
        let like = segs[chain[0]].like;
        let count32 = count as u32;
        let first = mesh.tris.len();
        for i in 0..count32 {
            let j = (i + 1) % count32;
            for r in 0..3 {
                let (outer, inner) = (base + r * count32, base + (r + 1) * count32);
                for v in [[outer + i, outer + j, inner + j], [outer + i, inner + j, inner + i]] {
                    mesh.tris.push(Tri { v, material, ..like });
                }
            }
            let last = base + 3 * count32;
            mesh.tris.push(Tri {
                v: [last + i, last + j, base + 4 * count32],
                material,
                ..like
            });
        }
        let mut normals = vec![Vec3::ZERO; 4 * count + 1];
        for t in &mesh.tris[first..] {
            let [a, b, c] = t.v.map(|v| Vec3::from(mesh.vertices[v as usize].position));
            for &v in &t.v {
                normals[(v - base) as usize] += (b - a).cross(c - a);
            }
        }
        for (k, normal) in normals.iter().enumerate() {
            mesh.vertices[base as usize + k].normal = unit_or(*normal, n).to_array();
        }
        // A limb's wound shows the bone.
        if !crater && radius <= style.bone_within {
            let v = n.cross(u);
            let thick = 0.2 * radius;
            let top = middle + n * (radius * if torn { 0.25 } else { 0.015 });
            let foot = middle - n * (radius * (depth + 0.05));
            let base = mesh.vertices.len() as u32;
            let mut rng = Rng::new(seed ^ 0xB0E, welds[0] as u64);
            for (x, y) in HEXAGON {
                let out = u * x + v * y;
                let jag = if torn { radius * 0.12 * (rng.unit() - 0.5) } else { 0.0 };
                for p in [foot + out * thick, top + out * thick + n * jag] {
                    mesh.vertices.push(vertex(p, out, n, style.bone));
                    let weld = mesh.new_weld();
                    mesh.weld.push(weld);
                }
            }
            for k in 0..HEXAGON.len() {
                let p = Vec3::from(mesh.vertices[base as usize + 2 * k + 1].position);
                mesh.vertices.push(vertex(p, n, u, style.bone));
                let weld = mesh.new_weld();
                mesh.weld.push(weld);
            }
            mesh.vertices.push(vertex(top - n * (0.3 * thick), n, u, style.marrow));
            let weld = mesh.new_weld();
            mesh.weld.push(weld);
            for k in 0..6u32 {
                let j = (k + 1) % 6;
                let (a, b, c, d) = (base + 2 * k, base + 2 * j, base + 2 * j + 1, base + 2 * k + 1);
                for v in [[a, b, c], [a, c, d], [base + 12 + k, base + 12 + j, base + 18]] {
                    mesh.tris.push(Tri { v, material, ..like });
                }
            }
            // Its foot, under the wound's floor: closed, or it would be the
            // one opening in the body.
            for k in 1..5u32 {
                let v = [base, base + 2 * (k + 1), base + 2 * k];
                mesh.tris.push(Tri { v, material, ..like });
            }
        }
        marks.extend(&rim);
        closed.loops += 1;
    }
    for (v, w) in mesh.vertices.iter_mut().zip(&mesh.weld) {
        if let Some(p) = moves.get(w) {
            v.position = p.to_array();
        }
    }
    closed
}
