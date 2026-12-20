//! Shots: holes punched into the side that took the blow.

use crate::cut::{self, Cap, Closed};
use crate::flesh::{self, Flesh};
use crate::mesh::{self, Mesh, unit_or};
use crate::recipe::Recipe;
use crate::refine::{off_segment, refine, smooth};
use crate::rng::{Rng, noise};
use glam::Vec3;
use std::collections::HashMap;

/// The outline of a shot's wound along the skin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Ragged: a few lobes and a finer unevenness.
    Crater,
    /// Burst: smaller, with tears running out from it.
    Burst,
}

/// How far a shot's wound reaches each way along the skin.
pub struct Outline {
    at: Vec3,
    out: Vec3,
    radius: f32,
    /// How many times less it reaches in and out of the skin.
    flat: f32,
    kind: Kind,
    seed: u64,
    /// The ways a burst tore the skin, and how far.
    tears: Vec<(Vec3, f32)>,
}

impl Outline {
    pub fn new(at: Vec3, out: Vec3, radius: f32, flat: f32, kind: Kind, seed: u64) -> Outline {
        let mut r = Rng::new(seed, 23);
        let tears = if kind == Kind::Burst { 4 } else { 0 };
        let tears = (0..tears)
            .map(|_| {
                let d = r.direction();
                (unit_or(d - out * d.dot(out), Vec3::ZERO), r.range(0.4, 0.7))
            })
            .collect();
        Outline {
            at,
            out,
            radius,
            flat,
            kind,
            seed,
            tears,
        }
    }

    /// How far outside the outline `p` is (below 0: inside), and how far
    /// from the middle in the outline's reach that way.
    pub fn measure(&self, p: Vec3) -> (f32, f32) {
        let q = p - self.at;
        let h = q.dot(self.out);
        let t = q - self.out * h;
        let d = (t + self.out * (h * self.flat)).length();
        let reach = self.reach(unit_or(t, Vec3::X));
        (d - reach, d / reach)
    }

    /// How far it reaches towards `way`, a direction along the skin.
    fn reach(&self, way: Vec3) -> f32 {
        let lobes = noise(self.seed, way * 1.4);
        let ragged = noise(self.seed ^ 5, way * 3.2);
        let share = match self.kind {
            Kind::Crater => 1.0 + 0.5 * lobes + 0.3 * ragged,
            Kind::Burst => {
                let tear = self
                    .tears
                    .iter()
                    .fold(0.0f32, |most, (to, far)| most.max(far * smooth(0.6, 1.0, way.dot(*to))));
                0.72 + 0.3 * lobes + 0.15 * ragged + tear
            }
        };
        self.radius * share.max(0.35)
    }
}

/// A cell bit used while a hole is punched: what lies outside it.
pub const OUTSIDE: u32 = 1 << 31;
/// How deep a hole's pit is, in its radii.
const HOLE_DEPTH: f32 = 1.3;

/// Where the ray from `from` along `along` first meets the mesh past
/// `least`: how far, and the triangle.
pub(crate) fn ray(mesh: &Mesh, from: Vec3, along: Vec3, least: f32) -> Option<(f32, usize)> {
    let mut nearest: Option<(f32, usize)> = None;
    for (i, t) in mesh.tris.iter().enumerate() {
        let [a, b, c] = mesh.corners(t);
        let (ab, ac) = (b - a, c - a);
        let p = along.cross(ac);
        let det = ab.dot(p);
        if det.abs() < 1e-12 {
            continue;
        }
        let s = from - a;
        let u = s.dot(p) / det;
        let q = s.cross(ab);
        let v = along.dot(q) / det;
        let far = ac.dot(q) / det;
        if u >= 0.0 && v >= 0.0 && u + v <= 1.0 && far > least && nearest.is_none_or(|n| far < n.0) {
            nearest = Some((far, i));
        }
    }
    nearest
}

/// Whether the surface has an open edge within `reach` of `at`: a hole
/// there would meet the model's own opening (an eye socket, a mouth) and
/// could not be closed (asked only where holes are closed).
pub(crate) fn open_near(mesh: &Mesh, at: Vec3, reach: f32) -> bool {
    let position = mesh.weld_positions();
    let mut edges: HashMap<(u32, u32), u32> = HashMap::new();
    for t in &mesh.tris {
        let w = t.v.map(|v| mesh.weld[v as usize]);
        for k in 0..3 {
            let (a, b) = (w[k], w[(k + 1) % 3]);
            *edges.entry((a.min(b), a.max(b))).or_default() += 1;
        }
    }
    edges.iter().any(|((a, b), n)| {
        let (a, b) = (position[*a as usize], position[*b as usize]);
        // The edge's point nearest to `at`.
        let along = b - a;
        let s = ((at - a).dot(along) / along.length_squared().max(f32::MIN_POSITIVE)).clamp(0.0, 1.0);
        *n == 1 && (a + along * s - at).length() <= reach
    })
}

/// Puts a vertex at `at` in triangle `tri`, which becomes three. Returns
/// them.
fn poke(mesh: &mut Mesh, tri: usize, at: Vec3) -> [usize; 3] {
    let t = mesh.tris[tri];
    let [a, b, c] = mesh.corners(&t);
    // How much of each corner the point is.
    let whole = (b - a).cross(c - a).length().max(f32::MIN_POSITIVE);
    let (wa, wb) = (
        (b - at).cross(c - at).length() / whole,
        (c - at).cross(a - at).length() / whole,
    );
    let wc = (1.0 - wa - wb).clamp(0.0, 1.0);
    let [va, vb, vc] = t.v.map(|v| mesh.vertices[v as usize]);
    let ab = mesh::between(&va, &vb, wb / (wa + wb).max(f32::MIN_POSITIVE), at);
    mesh.vertices.push(mesh::between(&ab, &vc, wc, at));
    let weld = mesh.new_weld();
    mesh.weld.push(weld);
    let n = mesh.vertices.len() as u32 - 1;
    mesh.tris[tri].v = [t.v[0], t.v[1], n];
    mesh.tris.push(mesh::Tri {
        v: [t.v[1], t.v[2], n],
        ..t
    });
    mesh.tris.push(mesh::Tri {
        v: [t.v[2], t.v[0], n],
        ..t
    });
    [tri, mesh.tris.len() - 2, mesh.tris.len() - 1]
}

/// Punches a round hole of `radius` about `at`, a point of triangle `tri`:
/// the surface inside the sphere is taken out, and with `cap` each loop that
/// leaves is closed by a pit in that material.
///
/// The triangle is first split about the point (and its thirds about their
/// middles), so a hole smaller than the mesh's triangles still has a rim of
/// six points and not none.
fn punch(
    mesh: &mut Mesh,
    tri: usize,
    at: Vec3,
    radius: f32,
    cap: Option<Cap>,
    seed: u64,
    marks: &mut Vec<Vec3>,
) -> Closed {
    for third in poke(mesh, tri, at) {
        let [a, b, c] = mesh.corners(&mesh.tris[third]);
        poke(mesh, third, (a + b + c) / 3.0);
    }
    let value: Vec<f32> = mesh
        .weld_positions()
        .iter()
        .map(|p| (*p - at).length() - radius)
        .collect();
    let segs = cut::split(mesh, &value, None, OUTSIDE, marks);
    mesh.tris.retain(|t| t.cell & OUTSIDE != 0);
    let closed = match cap {
        Some(cap) => cut::tear(mesh, &segs[1], cap.material, HOLE_DEPTH, seed, &mut Vec::new()),
        None => Closed::default(),
    };
    for t in &mut mesh.tris {
        t.cell &= !OUTSIDE;
    }
    closed
}

/// Shoots `recipe.holes` holes into the side that faces `impact`: each
/// where a shot from there meets a triangle picked by area, as wide as
/// `recipe.hole_radius` footprints but no wider than four tenths of the way
/// through the body there, so a shot holes a limb and does not sever it.
/// Six in ten go through and leave a wider hole on the far side. Returns
/// how many holes, and what was closed.
///
/// In flesh each is a crater ([`crater`]), up to three quarters as wide as the
/// body is thick, and a tenth wider on the far side.
pub fn holes(
    mesh: &mut Mesh,
    recipe: &Recipe,
    impact: Vec3,
    scale: f32,
    cap: Option<Cap>,
    marks: &mut Vec<Vec3>,
) -> (u32, Closed) {
    let mut rng = Rng::new(recipe.seed, 6);
    let (mut count, mut closed) = (0, Closed::default());
    for shot in 0..recipe.holes as u64 {
        let (mut targets, mut total) = (Vec::new(), 0.0f32);
        for (i, t) in mesh.tris.iter().enumerate() {
            let [a, b, c] = mesh.corners(t);
            let facing = mesh.facing(t);
            if facing.dot(impact - (a + b + c) / 3.0) > 0.0 {
                total += 0.5 * facing.length();
                targets.push((total, i));
            }
        }
        if targets.is_empty() || total <= 0.0 {
            break;
        }
        let pick = rng.unit() * total;
        let tri = targets[targets.partition_point(|x| x.0 <= pick).min(targets.len() - 1)].1;
        let [a, b, c] = mesh.corners(&mesh.tris[tri]);
        let (u, v) = (rng.unit(), rng.unit());
        let (u, v) = if u + v > 1.0 { (1.0 - u, 1.0 - v) } else { (u, v) };
        // Somewhere in the triangle, off its edges.
        let at = (a + (b - a) * u + (c - a) * v).lerp((a + b + c) / 3.0, 0.3);
        let along = unit_or(at - impact, -unit_or(mesh.facing(&mesh.tris[tri]), Vec3::Y));
        let (size, through) = (rng.range(0.7, 1.15), rng.unit() < 0.6);
        let far = ray(mesh, at, along, 1e-3 * scale).map(|hit| hit.0);
        if let Some(Cap {
            material,
            flesh: Some(flesh),
        }) = cap
        {
            let seed = recipe.seed ^ (shot << 24);
            let wide = recipe.hole_radius * scale * size;
            let mut one = |mesh: &mut Mesh, tri, at, far, wide, side| {
                if let Some(shut) = crater(mesh, tri, at, wide, far, scale, material, &flesh, seed ^ side, marks) {
                    closed += shut;
                    count += 1;
                }
            };
            one(mesh, tri, at, far, wide, 0);
            if let (Some(far), true) = (far, through) {
                let from = at + along * (0.5 * far);
                if let Some((rest, out)) = ray(mesh, from, along, 0.0) {
                    one(mesh, out, from + along * rest, Some(far), 1.1 * wide, 1);
                }
            }
            continue;
        }
        let radius = far
            .map_or(f32::INFINITY, |far| 0.4 * far)
            .min(recipe.hole_radius * scale * size);
        if radius < 0.01 * scale || cap.is_some() && open_near(mesh, at, 1.5 * radius) {
            continue;
        }
        let seed = recipe.seed ^ (shot << 24);
        closed += punch(mesh, tri, at, radius, cap, seed, marks);
        count += 1;
        // The way out, found again: the mesh has changed.
        if let (Some(far), true) = (far, through) {
            let from = at + along * (0.5 * far);
            if let Some((rest, out)) = ray(mesh, from, along, 0.0) {
                let (to, wider) = (from + along * rest, (1.5 * radius).min(0.45 * far));
                if cap.is_none() || !open_near(mesh, to, 1.5 * wider) {
                    closed += punch(mesh, out, to, wider, cap, seed ^ 1, marks);
                    count += 1;
                }
            }
        }
    }
    (count, closed)
}

/// Punches a crater into the skin at `at`, a point of triangle `tri`: wide,
/// uneven and shallow, with the skin about it swollen. `far`: how thick the
/// body is along the shot. `None`: there is no room for one.
#[allow(clippy::too_many_arguments)]
fn crater(
    mesh: &mut Mesh,
    tri: usize,
    at: Vec3,
    radius: f32,
    far: Option<f32>,
    scale: f32,
    material: u32,
    flesh: &Flesh,
    seed: u64,
    marks: &mut Vec<Vec3>,
) -> Option<Closed> {
    if mesh.tris[tri].material == material {
        return None;
    }
    let out = unit_or(mesh.facing(&mesh.tris[tri]), Vec3::Y);
    let through = ray(mesh, at, -out, 1e-3 * scale).map_or(f32::INFINITY, |hit| hit.0);
    let thick = far.unwrap_or(f32::INFINITY).min(through);
    let radius = radius.min(0.75 * thick);
    if radius < 0.02 * scale || open_near(mesh, at, 1.9 * radius) {
        return None;
    }
    let outline = Outline::new(at, out, radius, (radius / (0.4 * thick)).max(1.0), Kind::Crater, seed);
    for third in poke(mesh, tri, at) {
        let [a, b, c] = mesh.corners(&mesh.tris[third]);
        poke(mesh, third, (a + b + c) / 3.0);
    }
    for _ in 0..6 {
        let split =
            |_: u32, _: u32, a: Vec3, b: Vec3| (b - a).length() > 0.42 * radius && off_segment(at, a, b) < 1.9 * radius;
        if refine(mesh, split) == 0 {
            break;
        }
    }
    let value: Vec<f32> = mesh.weld_positions().iter().map(|p| outline.measure(*p).0).collect();
    let segs = cut::split(mesh, &value, None, OUTSIDE, marks);
    mesh.tris.retain(|t| t.cell & OUTSIDE != 0);
    let depth = 0.75 * (0.5 * thick / radius).min(1.0);
    let closed = flesh::fill(
        mesh,
        &segs[1],
        material,
        depth,
        true,
        seed,
        &mut Vec::new(),
        flesh,
        true,
    );
    for t in &mut mesh.tris {
        t.cell &= !OUTSIDE;
    }
    // The skin about it swells, unevenly.
    let mut skin = vec![false; mesh.welds as usize];
    for t in mesh.tris.iter().filter(|t| t.material != material) {
        for &v in &t.v {
            skin[mesh.weld[v as usize] as usize] = true;
        }
    }
    let mut position = mesh.weld_positions();
    for (p, _) in position.iter_mut().zip(&skin).filter(|(_, skin)| **skin) {
        let x = outline.measure(*p).1;
        if x < 1.8 && (*p - at).length() < 3.0 * radius {
            let q = *p - at;
            let way = unit_or(q - out * q.dot(out), Vec3::X);
            let uneven = 0.5 + 0.5 * noise(seed ^ 9, way * 2.1);
            *p += out * (0.22 * uneven * uneven * radius * (1.0 - smooth(0.95, 1.8, x)));
        }
    }
    mesh.set_weld_positions(&position);
    Some(closed)
}
