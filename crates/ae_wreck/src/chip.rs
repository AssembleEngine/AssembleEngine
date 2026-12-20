//! Chips: pieces gone from the edges and the corners of a solid thing, as
//! stone breaks.

use crate::cut::{self, Cap, Closed};
use crate::mesh::{Mesh, unit_or};
use crate::recipe::Recipe;
use crate::refine::{off_segment, refine};
use crate::rng::{Rng, noise};
use crate::shot::{OUTSIDE, open_near, ray};
use glam::Vec3;
use std::collections::HashMap;

/// How far two faces turn at an edge that chips: the dot of their normals.
const SHARP: f32 = 0.7;
/// How deep a chip's face is hollowed, in its radii.
const DEPTH: f32 = 0.12;

/// Where a chip may come off: a point of an outward edge, the way out of it
/// there, and a triangle on it.
struct Spot {
    at: Vec3,
    out: Vec3,
    tri: usize,
}

/// Picks a point on the outward edges by length, the ones that face `impact`
/// three times as often.
fn spot(mesh: &Mesh, impact: Vec3, rng: &mut Rng) -> Option<Spot> {
    let weld = |t: usize, k: usize| mesh.weld[mesh.tris[t].v[k % 3] as usize];
    let mut across: HashMap<(u32, u32), usize> = HashMap::new();
    for t in 0..mesh.tris.len() {
        for k in 0..3 {
            across.entry((weld(t, k), weld(t, k + 1))).or_insert(t);
        }
    }
    let (mut edges, mut total) = (Vec::new(), 0.0f32);
    for t in 0..mesh.tris.len() {
        for k in 0..3 {
            let (a, b) = (weld(t, k), weld(t, k + 1));
            let Some(&other) = across.get(&(b, a)).filter(|_| a < b) else {
                continue;
            };
            let n = unit_or(mesh.facing(&mesh.tris[t]), Vec3::ZERO);
            let m = unit_or(mesh.facing(&mesh.tris[other]), Vec3::ZERO);
            let corners = mesh.corners(&mesh.tris[t]);
            let (p, q) = (corners[k], corners[(k + 1) % 3]);
            let beyond = mesh.corners(&mesh.tris[other]);
            let inward = beyond.iter().all(|c| (*c - p).dot(n) <= 1e-4 * (q - p).length());
            if n.dot(m) > SHARP || n == Vec3::ZERO || m == Vec3::ZERO || !inward {
                continue;
            }
            let out = unit_or(n + m, n);
            let towards = out.dot(impact - (p + q) / 2.0) > 0.0;
            total += (q - p).length() * if towards { 3.0 } else { 1.0 };
            edges.push((total, t, p, q, out));
        }
    }
    let pick = rng.unit() * total;
    let along = rng.unit();
    let (_, tri, p, q, out) = *edges.get(edges.partition_point(|e| e.0 <= pick))?;
    Some(Spot {
        at: p.lerp(q, along),
        out,
        tri,
    })
}

/// Breaks `recipe.chips` chips off, each about `recipe.chip_radius`
/// footprints wide but no deeper than a third of the body there, and closes
/// what that opens with `cap`. Returns how many, and what was closed.
pub fn chips(
    mesh: &mut Mesh,
    recipe: &Recipe,
    impact: Vec3,
    scale: f32,
    cap: &Cap,
    marks: &mut Vec<Vec3>,
) -> (u32, Closed) {
    let mut rng = Rng::new(recipe.seed, 8);
    let (mut count, mut closed) = (0, Closed::default());
    for chip in 0..recipe.chips as u64 {
        let size = rng.range(0.5, 1.3);
        let Some(Spot { at, out, tri }) = spot(mesh, impact, &mut rng) else {
            break;
        };
        let thick = ray(mesh, at - out * (1e-3 * scale), -out, 1e-3 * scale).map_or(f32::INFINITY, |hit| hit.0);
        let radius = (recipe.chip_radius * scale * size).min(0.7 * thick);
        if radius < 0.01 * scale || open_near(mesh, at, 1.5 * radius) {
            continue;
        }
        // The shell the edge is on, and no other that passes through there.
        let shells = mesh.shells();
        let mut ours = vec![false; mesh.welds as usize];
        for (t, _) in mesh.tris.iter().zip(&shells).filter(|(_, s)| **s == shells[tri]) {
            for &v in &t.v {
                ours[mesh.weld[v as usize] as usize] = true;
            }
        }
        for _ in 0..8 {
            let n = refine(mesh, |a, b, pa, pb| {
                ours[a as usize]
                    && ours[b as usize]
                    && (pb - pa).length() > 0.75 * radius
                    && off_segment(at, pa, pb) < 1.3 * radius
            });
            ours.resize(mesh.welds as usize, true);
            if n == 0 {
                break;
            }
        }
        let only: Vec<bool> = mesh
            .tris
            .iter()
            .map(|t| ours[mesh.weld[t.v[0] as usize] as usize])
            .collect();
        // A wide ball from outside: it takes a shallow bite with a flat
        // floor, not a scoop.
        let seed = recipe.seed ^ (chip << 28);
        let (centre, reach) = (at + out * (0.8 * radius), 1.2 * radius);
        let value: Vec<f32> = mesh
            .weld_positions()
            .iter()
            .map(|p| (*p - centre).length() - reach * (1.0 + 0.22 * noise(seed, *p * (1.5 / radius))))
            .collect();
        let segs = cut::split(mesh, &value, Some(&only), OUTSIDE, marks);
        ours.resize(mesh.welds as usize, true);
        mesh.tris
            .retain(|t| t.cell & OUTSIDE != 0 || !ours[mesh.weld[t.v[0] as usize] as usize]);
        closed += cut::tear(mesh, &segs[1], cap.material, DEPTH, seed, &mut Vec::new());
        for t in &mut mesh.tris {
            t.cell &= !OUTSIDE;
        }
        count += 1;
    }
    (count, closed)
}
