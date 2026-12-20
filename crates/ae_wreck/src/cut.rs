//! Cuts: through the mesh along a plane, a sphere or any surface given as a
//! number per weld ([`split`]), and the faces that close what a cut opens.
//!
//! A cut splits every triangle it crosses and gives each side its own
//! welds, so the two sides are two shells. Where the surface was closed the
//! cut leaves a loop of edges on each side; [`close`] fills each loop flat
//! with the interior material, [`tear`] with an uneven edge and a pitted
//! face. A surface that was open leaves a chain with two ends. One whose
//! ends are near each other for its length (a spike with no base) is closed
//! as a loop; the rest (a plate, a leaf) stay open: a torn plate has no
//! inside to show.

use crate::flesh::{self, Flesh};
use crate::mesh::{Mesh, Tri, between, unit_or};
use ae_model::Vertex;
use glam::{Vec2, Vec3};
use std::collections::HashMap;

/// An edge to close: the reverse of an edge a triangle like `like` lost its
/// neighbour across, between welds.
#[derive(Clone, Copy, Debug)]
pub struct Seg {
    pub from: u32,
    pub to: u32,
    pub like: Tri,
}

/// What a cut or a closing did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Closed {
    /// Loops filled.
    pub loops: u32,
    /// Chains with two ends, left open.
    pub open: u32,
}

impl std::ops::AddAssign for Closed {
    fn add_assign(&mut self, o: Closed) {
        self.loops += o.loops;
        self.open += o.open;
    }
}

/// Cuts the mesh where `value` (a number per weld) changes sign: every
/// triangle, or those `only` marks. A crossed edge is cut where the value,
/// taken as running straight along it, is zero. Each side gets its own
/// welds; triangles on the positive side get `bit` in their cell. Returns
/// the edges to close on the negative side and on the positive side;
/// `marks` collects the points of the cut.
///
/// A plane's distance gives a flat cut, a sphere's a round hole, and either
/// with noise added a ragged one.
pub fn split(mesh: &mut Mesh, value: &[f32], only: Option<&[bool]>, bit: u32, marks: &mut Vec<Vec3>) -> [Vec<Seg>; 2] {
    let at = mesh.weld_positions();
    let positive = |w: u32| value[w as usize] >= 0.0;
    // Per crossed edge (its welds, lower first): the point, how far along
    // from the lower weld, and its weld on the negative and positive sides.
    let mut points: HashMap<(u32, u32), (Vec3, f32, [u32; 2])> = HashMap::new();
    // Per crossed edge between two vertices: the vertex on each side. The
    // two triangles of a smooth edge share them, as they shared its ends:
    // a copy each would be a seam at every point of the cut, which no
    // simplifier could collapse along.
    let mut copies: HashMap<(u32, u32), [u32; 2]> = HashMap::new();
    let mut segs: [Vec<Seg>; 2] = [Vec::new(), Vec::new()];
    let old = std::mem::take(&mut mesh.tris);
    for (i, tri) in old.into_iter().enumerate() {
        if only.is_some_and(|only| !only[i]) {
            mesh.tris.push(tri);
            continue;
        }
        let w = tri.v.map(|v| mesh.weld[v as usize]);
        let s = w.map(positive);
        if s[0] == s[1] && s[1] == s[2] {
            mesh.tris.push(Tri {
                cell: tri.cell | if s[0] { bit } else { 0 },
                ..tri
            });
            continue;
        }
        // `a` is alone on its side; `b` and `c` follow it around.
        let k = (0..3)
            .find(|&k| s[k] != s[(k + 1) % 3] && s[k] != s[(k + 2) % 3])
            .unwrap();
        let (a, b, c) = (tri.v[k], tri.v[(k + 1) % 3], tri.v[(k + 2) % 3]);
        let lone = s[k] as usize;
        let mut cut = |mesh: &mut Mesh, a: u32, x: u32| -> [u32; 2] {
            let (wa, wx) = (mesh.weld[a as usize], mesh.weld[x as usize]);
            let (lo, hi) = (wa.min(wx), wa.max(wx));
            let (position, t, welds) = *points.entry((lo, hi)).or_insert_with(|| {
                let (d0, d1) = (value[lo as usize], value[hi as usize]);
                let t = (d0 / (d0 - d1)).clamp(0.0, 1.0);
                let p = at[lo as usize] + (at[hi as usize] - at[lo as usize]) * t;
                marks.push(p);
                (p, t, [mesh.new_weld(), mesh.new_weld()])
            });
            let s = if wa == lo { t } else { 1.0 - t };
            let sides = *copies.entry((a.min(x), a.max(x))).or_insert_with(|| {
                let vertex = between(&mesh.vertices[a as usize], &mesh.vertices[x as usize], s, position);
                welds.map(|weld| {
                    mesh.vertices.push(vertex);
                    mesh.weld.push(weld);
                    mesh.vertices.len() as u32 - 1
                })
            });
            // The copy on `a`'s side, then the one on `x`'s.
            [sides[lone], sides[1 - lone]]
        };
        let [pa, po] = cut(mesh, a, b);
        let [qa, qo] = cut(mesh, a, c);
        let cell = |side: usize| tri.cell | if side == 1 { bit } else { 0 };
        let near = Tri {
            v: [a, pa, qa],
            cell: cell(lone),
            ..tri
        };
        let far = Tri {
            v: [po, b, c],
            cell: cell(1 - lone),
            ..tri
        };
        mesh.tris.push(near);
        mesh.tris.push(far);
        mesh.tris.push(Tri { v: [po, c, qo], ..far });
        let weld = |mesh: &Mesh, v: u32| mesh.weld[v as usize];
        segs[lone].push(Seg {
            from: weld(mesh, qa),
            to: weld(mesh, pa),
            like: near,
        });
        segs[1 - lone].push(Seg {
            from: weld(mesh, po),
            to: weld(mesh, qo),
            like: far,
        });
    }
    segs
}

/// What closes a cut.
#[derive(Clone, Copy, Debug)]
pub struct Cap {
    pub material: u32,
    /// In a creature: the colours of its wounds, whose faces are then layered
    /// ([`flesh::fill`]).
    pub flesh: Option<Flesh>,
}

/// How a cut's two faces are made.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Face {
    /// Flat, as a blade leaves them.
    Flat,
    /// Torn: an uneven edge and a pitted face ([`tear`]), from this seed.
    Torn(u64),
}

/// How deep a torn face is pitted, in its loop's radii.
pub const TORN_DEPTH: f32 = 0.35;

/// The values of [`split`] for the plane `normal . x = offset`. `rough`: how
/// far a torn cut strays from the plane and over what length it wanders,
/// with its seed.
pub fn plane_values(mesh: &Mesh, normal: Vec3, offset: f32, rough: Option<(f32, f32, u64)>) -> Vec<f32> {
    mesh.weld_positions()
        .iter()
        .map(|p| {
            let stray = rough.map_or(0.0, |(far, over, seed)| {
                far * crate::rng::noise(seed, *p / over.max(f32::MIN_POSITIVE))
            });
            normal.dot(*p) - offset + stray
        })
        .collect()
}

/// Cuts the mesh along `value`'s zero ([`split`]) and, with `cap`, closes
/// both sides in that material.
pub fn slice(
    mesh: &mut Mesh,
    value: &[f32],
    only: Option<&[bool]>,
    bit: u32,
    cap: Option<Cap>,
    face: Face,
    marks: &mut Vec<Vec3>,
) -> Closed {
    let segs = split(mesh, value, only, bit, marks);
    let mut closed = Closed::default();
    if let Some(cap) = cap {
        for segs in &segs {
            closed += match (face, &cap.flesh) {
                (Face::Flat, _) => close(mesh, segs, &cap, &mut Vec::new()),
                (Face::Torn(seed), Some(of)) => {
                    let (depth, marks) = (TORN_DEPTH, &mut Vec::new());
                    flesh::fill(mesh, segs, cap.material, depth, true, seed, marks, of, false)
                }
                (Face::Torn(seed), None) => tear(mesh, segs, cap.material, TORN_DEPTH, seed, &mut Vec::new()),
            };
        }
    }
    closed
}

/// [`slice`] along the plane `normal . x = offset`, with flat faces.
pub fn plane(
    mesh: &mut Mesh,
    normal: Vec3,
    offset: f32,
    only: Option<&[bool]>,
    bit: u32,
    cap: Option<Cap>,
    marks: &mut Vec<Vec3>,
) -> Closed {
    let value = plane_values(mesh, normal, offset, None);
    slice(mesh, &value, only, bit, cap, Face::Flat, marks)
}

/// Fills the loops `segs` form with torn faces of `material`: the loop's
/// points are pushed in and out along the way it faces (an uneven edge),
/// and the face is a pit, `depth` loop radii deep, over a ring of points
/// half way in and one in the middle. `marks` collects the loops' points.
pub fn tear(mesh: &mut Mesh, segs: &[Seg], material: u32, depth: f32, seed: u64, marks: &mut Vec<Vec3>) -> Closed {
    let mut at = mesh.weld_positions();
    let segs = &bridged(segs, &at)[..];
    let (rings, open) = rings(segs);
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
        let rim: Vec<Vec3> = welds.iter().map(|&w| at[w as usize]).collect();
        let middle = rim.iter().fold(Vec3::ZERO, |s, p| s + *p) / count as f32;
        let newell = (0..count).fold(Vec3::ZERO, |n, i| {
            n + (rim[i] - middle).cross(rim[(i + 1) % count] - middle)
        });
        let n = newell.normalize_or_zero();
        if n == Vec3::ZERO {
            continue;
        }
        let radius = rim.iter().map(|p| (*p - middle).length()).sum::<f32>() / count as f32;
        // The edge: each point in or out along the facing.
        let chance = |w: u32, k: u64| crate::rng::Rng::new(seed ^ k, w as u64).unit();
        let rim: Vec<Vec3> = (0..count)
            .map(|i| rim[i] + n * (radius * 0.3 * (chance(welds[i], 0) - 0.5)))
            .collect();
        for (i, &w) in welds.iter().enumerate() {
            at[w as usize] = rim[i];
            moves.insert(w, rim[i]);
        }
        let inner: Vec<Vec3> = (0..count)
            .map(|i| rim[i].lerp(middle, 0.5) - n * (radius * depth * (0.45 + 0.55 * chance(welds[i], 1))))
            .collect();
        let pit = middle - n * (radius * depth * 1.15);
        // The vertices: the edge's, the ring's, the middle's.
        let base = mesh.vertices.len() as u32;
        let u = unit_or(n.cross(if n.y.abs() < 0.9 { Vec3::Y } else { Vec3::X }), Vec3::X);
        for (k, p) in rim.iter().chain(&inner).chain([&pit]).enumerate() {
            // Darker the deeper: little light gets into a wound.
            let light = if k < count {
                1.0
            } else if k < 2 * count {
                1.0 / (1.0 + 2.0 * depth)
            } else {
                1.0 / (1.0 + 4.0 * depth)
            };
            let shade = (light * 65535.0) as u16;
            mesh.vertices.push(Vertex {
                position: p.to_array(),
                normal: n.to_array(),
                tangent: [u.x, u.y, u.z, 1.0],
                uv0: [0.0; 2],
                uv1: [0.0; 2],
                color: [shade, shade, shade, 65535],
                joints: [0; 4],
                weights: [65535, 0, 0, 0],
            });
            let weld = if k < count { welds[k] } else { mesh.new_weld() };
            mesh.weld.push(weld);
        }
        let like = segs[chain[0]].like;
        let (edge, ring, centre) = (base, base + count as u32, base + 2 * count as u32);
        let first = mesh.tris.len();
        for i in 0..count as u32 {
            let j = (i + 1) % count as u32;
            for v in [
                [edge + i, edge + j, ring + j],
                [edge + i, ring + j, ring + i],
                [ring + i, ring + j, centre],
            ] {
                mesh.tris.push(Tri { v, material, ..like });
            }
        }
        // Their normals: the faces' around each.
        let mut normals = vec![Vec3::ZERO; 2 * count + 1];
        for t in &mesh.tris[first..] {
            let [a, b, c] = t.v.map(|v| Vec3::from(mesh.vertices[v as usize].position));
            for &v in &t.v {
                normals[(v - base) as usize] += (b - a).cross(c - a);
            }
        }
        for (k, normal) in normals.iter().enumerate() {
            mesh.vertices[base as usize + k].normal = unit_or(*normal, n).to_array();
        }
        marks.extend(&rim);
        closed.loops += 1;
    }
    // The edge's points moved: so do the surface's vertices there.
    for (v, w) in mesh.vertices.iter_mut().zip(&mesh.weld) {
        if let Some(p) = moves.get(w) {
            v.position = p.to_array();
        }
    }
    closed
}

/// The segments no segment leads to: the heads of chains with two ends.
fn heads(segs: &[Seg]) -> Vec<usize> {
    let mut arriving: HashMap<u32, i32> = HashMap::new();
    for s in segs {
        *arriving.entry(s.to).or_default() += 1;
        *arriving.entry(s.from).or_default() -= 1;
    }
    (0..segs.len()).filter(|&i| arriving[&segs[i].from] < 0).collect()
}

/// How much of a chain's length the gap between its ends may be for the
/// chain to be closed as a loop: a half sphere's cut is, a sheet's is not.
const BRIDGE: f32 = 0.7;

/// `segs` with a segment across each chain whose ends are near each other
/// for its length: the cut of a surface that was open nearby (a spike with
/// no base, a hand with no wrist) is then a loop to fill, and the piece does
/// not show its inside. The surface's own opening stays.
pub(crate) fn bridged(segs: &[Seg], at: &[Vec3]) -> Vec<Seg> {
    let mut out = segs.to_vec();
    for chain in walk(segs).1 {
        let length: f32 = chain
            .iter()
            .map(|&i| (at[segs[i].to as usize] - at[segs[i].from as usize]).length())
            .sum();
        let (from, to) = (segs[chain[chain.len() - 1]].to, segs[chain[0]].from);
        let gap = (at[to as usize] - at[from as usize]).length();
        if chain.len() >= 2 && from != to && gap <= BRIDGE * length {
            out.push(Seg {
                from,
                to,
                like: segs[chain[0]].like,
            });
        }
    }
    out
}

/// The loops `segs` form, each as indices into `segs` in order, and how
/// many chains with two ends are left over.
pub fn rings(segs: &[Seg]) -> (Vec<Vec<usize>>, u32) {
    let (rings, chains) = walk(segs);
    (rings, chains.len() as u32)
}

/// The loops `segs` form and the chains with two ends that are left, each
/// as indices into `segs` in order. Where two loops touch at a point (a
/// wound's edge that pinches) more than one segment leaves a weld: the walk
/// goes on from each segment, and coming back to a weld it has left before
/// closes a loop, which is taken off the walk. A chain is walked from its
/// head, so it comes out in one piece.
fn walk(segs: &[Seg]) -> (Vec<Vec<usize>>, Vec<Vec<usize>>) {
    let mut leaving: HashMap<u32, Vec<usize>> = HashMap::new();
    for (i, s) in segs.iter().enumerate() {
        leaving.entry(s.from).or_default().push(i);
    }
    let mut visited = vec![false; segs.len()];
    let (mut rings, mut chains) = (Vec::new(), Vec::new());
    for start in heads(segs).into_iter().chain(0..segs.len()) {
        if visited[start] {
            continue;
        }
        let mut walk: Vec<usize> = Vec::new();
        let mut left: HashMap<u32, usize> = HashMap::new();
        let mut next = Some(start);
        while let Some(i) = next {
            visited[i] = true;
            left.insert(segs[i].from, walk.len());
            walk.push(i);
            let to = segs[i].to;
            if let Some(&k) = left.get(&to) {
                let ring = walk.split_off(k);
                for &j in &ring {
                    left.remove(&segs[j].from);
                }
                rings.push(ring);
            }
            next = leaving
                .get(&to)
                .and_then(|out| out.iter().copied().find(|&j| !visited[j]));
        }
        if !walk.is_empty() {
            chains.push(walk);
        }
    }
    (rings, chains)
}

/// Fills the loops `segs` form with flat faces. `marks` collects the loops'
/// points.
pub fn close(mesh: &mut Mesh, segs: &[Seg], cap: &Cap, marks: &mut Vec<Vec3>) -> Closed {
    let material = cap.material;
    if let Some(of) = &cap.flesh {
        return flesh::fill(mesh, segs, material, 0.0, false, 0, marks, of, false);
    }
    let at = mesh.weld_positions();
    let segs = &bridged(segs, &at)[..];
    let (rings, open) = rings(segs);
    let mut closed = Closed {
        open,
        ..Closed::default()
    };
    for chain in rings {
        if chain.len() < 3 {
            continue;
        }
        let start = chain[0];
        let ring: Vec<Vec3> = chain.iter().map(|&i| at[segs[i].from as usize]).collect();
        // Newell's normal: the way the loop faces, as long as twice its area.
        let newell = (0..ring.len()).fold(Vec3::ZERO, |n, i| n + ring[i].cross(ring[(i + 1) % ring.len()]));
        let n = newell.normalize_or_zero();
        if n == Vec3::ZERO {
            continue;
        }
        let u = unit_or(n.cross(if n.y.abs() < 0.9 { Vec3::Y } else { Vec3::X }), Vec3::X);
        let v = n.cross(u);
        let flat: Vec<Vec2> = ring.iter().map(|p| Vec2::new(p.dot(u), p.dot(v))).collect();
        let base = mesh.vertices.len() as u32;
        for (k, &i) in chain.iter().enumerate() {
            mesh.vertices.push(Vertex {
                position: ring[k].to_array(),
                normal: n.to_array(),
                tangent: [u.x, u.y, u.z, 1.0],
                uv0: flat[k].to_array(),
                uv1: [0.0; 2],
                color: [65535; 4],
                joints: [0; 4],
                weights: [65535, 0, 0, 0],
            });
            mesh.weld.push(segs[i].from);
        }
        let like = segs[start].like;
        for t in ears(&flat) {
            mesh.tris.push(Tri {
                v: t.map(|k| base + k as u32),
                material,
                ..like
            });
        }
        marks.extend(&ring);
        closed.loops += 1;
    }
    closed
}

/// The polygon `p` (counter-clockwise, not crossing itself) as triangles of
/// the same winding, by clipping ears. A polygon that does cross itself
/// still comes out as `p.len() - 2` triangles.
///
/// A corner on a straight run of the outline (where a cut crossed the edge
/// between two triangles of one flat face) is never an ear's tip, and it
/// blocks an ear whose edge it lies on: the triangles meet it corner to
/// corner, as the surface's do on the other side of the outline.
pub fn ears(p: &[Vec2]) -> Vec<[usize; 3]> {
    let (lo, hi) = p.iter().fold((p[0], p[0]), |(lo, hi), q| (lo.min(*q), hi.max(*q)));
    // How far off a line still counts as on it.
    let slack = 1e-5 * (hi - lo).max_element();
    // How far `q` lies left of the line from `a` to `b`.
    let left_of = |a: Vec2, b: Vec2, q: Vec2| (b - a).perp_dot(q - a) / (b - a).length().max(f32::MIN_POSITIVE);
    let mut left: Vec<usize> = (0..p.len()).collect();
    let mut out = Vec::with_capacity(p.len().saturating_sub(2));
    while left.len() > 3 {
        let n = left.len();
        let corner = |i: usize| (p[left[(i + n - 1) % n]], p[left[i]], p[left[(i + 1) % n]]);
        let ear = (0..n).find(|&i| {
            let (a, b, c) = corner(i);
            if left_of(a, c, b) >= -slack {
                return false;
            }
            // No other corner in it or on its edges.
            !left.iter().any(|&k| {
                let q = p[k];
                q != a
                    && q != b
                    && q != c
                    && left_of(a, b, q) >= -slack
                    && left_of(b, c, q) >= -slack
                    && left_of(c, a, q) >= -slack
            })
        });
        // None: the polygon crosses itself or has no area left; take the
        // sharpest corner so the count still comes out.
        let i = ear.unwrap_or_else(|| {
            let turn = |i: usize| {
                let (a, b, c) = corner(i);
                (b - a).perp_dot(c - a)
            };
            (0..n).max_by(|&i, &j| turn(i).total_cmp(&turn(j))).unwrap()
        });
        out.push([left[(i + n - 1) % n], left[i], left[(i + 1) % n]]);
        left.remove(i);
    }
    if left.len() == 3 {
        out.push([left[0], left[1], left[2]]);
    }
    out
}
