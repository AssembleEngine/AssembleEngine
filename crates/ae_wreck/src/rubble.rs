//! Rubble: small debris on the ground about the breaks. It is made once the
//! pieces lie, and it is not simplified: a lump and a scrap of sheet have four
//! triangles each (a lump has no underside).

use crate::flesh::vertex;
use crate::mesh::{Mesh, Tri, unit_or};
use crate::recipe::{Interior, Recipe};
use crate::rng::Rng;
use glam::{Quat, Vec3};

/// A lump's radius in footprints, the smallest and the largest. Most are
/// small.
const SIZE: (f32, f32) = (0.014, 0.07);

/// The triangles of a lump, and of a scrap.
pub const TRIANGLES: usize = 4;

/// Strews `count` bits as piece `piece`. `at`: where the triangles'
/// middles lie now; a bit lands near one of the interior's (a broken face), or
/// of any when there is none, outwards from `middle`.
#[allow(clippy::too_many_arguments)]
pub fn strew(
    mesh: &mut Mesh,
    recipe: &Recipe,
    count: usize,
    at: &[Vec3],
    middle: Vec3,
    interior: u32,
    piece: u32,
    scale: f32,
) {
    let mut near: Vec<Vec3> = mesh
        .tris
        .iter()
        .zip(at)
        .filter(|(t, _)| t.material == interior)
        .map(|(_, p)| *p)
        .collect();
    if near.is_empty() {
        near = at.to_vec();
    }
    let sheet = recipe.interior == Interior::Metal;
    let mut r = Rng::new(recipe.seed, 10);
    for _ in 0..count {
        let from = near[r.below(near.len())];
        let small = r.unit();
        let size = scale * (SIZE.0 + (SIZE.1 - SIZE.0) * small * small);
        // Mostly outwards: under the wreck it would not be seen.
        let out = unit_or(Vec3::new(from.x - middle.x, 0.0, from.z - middle.z), Vec3::X);
        let way = unit_or(out + r.heading() * 0.9, out);
        let foot = Vec3::new(from.x, 0.0, from.z) + way * (scale * r.range(0.04, 0.3));
        let turn = Quat::from_rotation_y(r.range(0.0, std::f32::consts::TAU));
        let shade = r.range(0.35, 1.0);
        let face = |mesh: &mut Mesh, p: [Vec3; 3], shade: f32| {
            let n = unit_or((p[1] - p[0]).cross(p[2] - p[0]), Vec3::Y);
            let base = mesh.vertices.len() as u32;
            for q in p {
                mesh.vertices
                    .push(vertex(foot + q, n, n.any_orthonormal_vector(), Vec3::splat(shade)));
                let weld = mesh.new_weld();
                mesh.weld.push(weld);
            }
            mesh.tris.push(Tri {
                v: [base, base + 1, base + 2],
                material: interior,
                piece,
                ..Tri::default()
            });
        };
        if sheet {
            // A bent scrap: two flaps off a ridge (the material is two-sided).
            let size = 1.6 * size;
            let corner = |x: f32, y: f32, z: f32| turn * (Vec3::new(x, y, z) * size);
            let ridge = r.range(0.3, 0.9);
            let (a, b) = (corner(-1.0, ridge, 0.1), corner(r.range(0.6, 1.2), 0.6 * ridge, 0.0));
            let (c, d) = (corner(-0.7, 0.02, r.range(0.6, 1.1)), corner(0.9, 0.02, 0.7));
            let (e, f) = (
                corner(-0.8, 0.02, -0.7),
                corner(0.6, r.range(0.02, 0.5), -r.range(0.5, 1.0)),
            );
            for (k, p) in [[a, c, d], [a, d, b], [a, b, f], [a, f, e]].into_iter().enumerate() {
                face(mesh, p, shade * if k < 2 { 0.1 } else { 0.05 });
            }
        } else {
            let mut arm = |x: f32, y: f32, z: f32| {
                let long = r.range(0.65, 1.3);
                let p = turn * (Vec3::new(x, y, z) * (size * long) + r.direction() * (0.2 * size));
                // All but the top reach into the ground.
                if y > 0.0 {
                    p + Vec3::Y * (0.2 * size)
                } else {
                    p.with_y(-0.1 * size)
                }
            };
            let [px, nx] = [arm(1.0, 0.0, 0.0), arm(-1.0, 0.0, 0.0)];
            let py = arm(0.0, 0.8, 0.0);
            let [pz, nz] = [arm(0.0, 0.0, 1.0), arm(0.0, 0.0, -1.0)];
            for p in [[py, pz, px], [py, px, nz], [py, nz, nx], [py, nx, pz]] {
                face(mesh, p, shade);
            }
        }
    }
}
