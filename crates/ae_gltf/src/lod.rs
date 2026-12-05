//! Levels of detail ([`ae_model::Lod`]), generated with meshoptimizer after
//! the primitives are merged: each level simplifies every primitive's full
//! triangle list to a fraction of its triangles, then gives the result
//! vertices of its own ([`transfer`]).
//!
//! * Positions are taken at the rest pose (skinned by the rest palette), so
//!   the error is in model units as the renderer fits the model.
//! * The error is measured ([`deviation`]): the farthest a point of either
//!   surface (sampled on every triangle) lies from the other. meshopt's own
//!   estimate is not used: it is too small where thin parts collapse (the
//!   Fox's coarsest level: 3.70 against a measured 19.7, its legs and tail
//!   tip).
//! * `Permissive`: collapses may cross attribute seams. A flat-shaded mesh
//!   (such as the Khronos Fox: three vertices per triangle) has a seam at
//!   every edge and would not simplify otherwise.
//! * Each corner of a level keeps the position and skin of the vertex the
//!   simplifier kept, but takes its UVs, normal, tangent and colour from
//!   the full mesh at that point ([`transfer`]). The kept vertex's own
//!   attributes belonged to some other face: on the Fox's level 1, a tenth
//!   of the surface sampled the texture over 35 texels (of 1,024) from
//!   where the full mesh does, and the normals were off by over 25°; taken
//!   from the full mesh, 3 texels and 9°.
//! * `LockBorder`: a primitive's open edges stay, so primitives that meet
//!   do not crack apart.
//! * A level is kept only if it has at most [`KEEP`] of the triangles of
//!   the level before it; the error never shrinks from one level to the
//!   next (a later level reports at least the error before it).

use ae_model::{Lod, LodPrimitive, Model, Vertex};
use glam::{Mat3, Mat4, Vec2, Vec3, Vec4};
use meshopt::{SimplifyOptions, VertexDataAdapter};
use std::collections::HashMap;

/// Levels generated past the full one, each aiming at half the triangles
/// of the one before.
pub const LEVELS: usize = 3;
/// A level must have at most this fraction of the triangles of the level
/// before it, or it and the coarser ones are dropped.
const KEEP: f32 = 0.75;
/// Points sampled per triangle edge when measuring (a barycentric grid of
/// `(n + 1)(n + 2) / 2` points, the corners included).
const SAMPLES: usize = 6;

/// Fills `model.lods` (replacing any); deterministic.
pub fn generate(model: &mut Model) {
    model.lods.clear();
    let palette = ae_model::pose::rest_palette(model);
    // Per primitive: rest positions and the full triangle list.
    let sources: Vec<Source> = model
        .primitives
        .iter()
        .map(|p| {
            let vertices = &model.vertices[p.first_vertex as usize..(p.first_vertex + p.vertex_count) as usize];
            Source {
                vertices: vertices.to_vec(),
                positions: vertices.iter().map(|v| ae_model::pose::skin(v, &palette)).collect(),
                indices: model.indices[p.first_index as usize..(p.first_index + p.index_count) as usize].to_vec(),
            }
        })
        .collect();
    let triangles_of = |lists: &[&[u32]]| -> Vec<[Vec3; 3]> {
        sources
            .iter()
            .zip(lists)
            .flat_map(|(s, list)| list.chunks(3).map(|t| [0, 1, 2].map(|k| s.positions[t[k] as usize])))
            .collect()
    };
    let full_lists: Vec<&[u32]> = sources.iter().map(|s| s.indices.as_slice()).collect();
    let full = triangles_of(&full_lists);
    let surface = Surface::new(&palette, &sources, &full);
    let (mut previous, mut last_error) = (full.len(), 0.0f32);
    for level in 1..=LEVELS {
        let lists: Vec<Vec<u32>> = sources.iter().map(|s| simplify(s, level)).collect();
        let triangles: usize = lists.iter().map(|l| l.len() / 3).sum();
        if triangles == 0 || triangles as f32 > KEEP * previous as f32 {
            break;
        }
        let refs: Vec<&[u32]> = lists.iter().map(Vec::as_slice).collect();
        let error = last_error.max(deviation(&full, &triangles_of(&refs)));
        let mut primitives = Vec::new();
        for (source, list) in sources.iter().zip(&lists) {
            let (vertices, indices) = transfer(source, list, &surface, &palette);
            primitives.push(LodPrimitive {
                first_vertex: model.vertices.len() as u32,
                vertex_count: vertices.len() as u32,
                first_index: model.indices.len() as u32,
                index_count: indices.len() as u32,
            });
            model.vertices.extend(vertices);
            model.indices.extend(indices);
        }
        model.lods.push(Lod { error, primitives });
        (previous, last_error) = (triangles, error);
    }
}

/// A primitive at the rest pose.
struct Source {
    vertices: Vec<Vertex>,
    positions: Vec<Vec3>,
    indices: Vec<u32>,
}

/// Vertex `v`'s skinning matrix at the rest pose.
fn skin_matrix(v: &Vertex, palette: &[Mat4]) -> Mat4 {
    (0..4).fold(Mat4::ZERO, |m, k| {
        m + palette[v.joints[k] as usize] * (v.weights[k] as f32 / 65535.0)
    })
}

/// A vertex's attributes in model space at the rest pose, to interpolate
/// across a face.
#[derive(Clone, Copy)]
struct Attributes {
    normal: Vec3,
    tangent: Vec4,
    uv0: Vec2,
    uv1: Vec2,
    color: Vec4,
}

impl Attributes {
    fn of(v: &Vertex, palette: &[Mat4]) -> Self {
        let m = Mat3::from_mat4(skin_matrix(v, palette));
        let normal = m.inverse().transpose() * Vec3::from(v.normal);
        let t = Vec4::from(v.tangent);
        Self {
            normal: normal.normalize_or_zero(),
            tangent: (m * t.truncate()).normalize_or_zero().extend(t.w),
            uv0: Vec2::from(v.uv0),
            uv1: Vec2::from(v.uv1),
            color: Vec4::from(v.color.map(|c| c as f32)),
        }
    }

    /// The face's attributes at barycentric `b`; the tangent's sign from the
    /// nearest corner.
    fn blend(c: [&Attributes; 3], b: Vec3) -> Self {
        let at = |f: fn(&Attributes) -> Vec4| f(c[0]) * b.x + f(c[1]) * b.y + f(c[2]) * b.z;
        let near = if b.x >= b.y && b.x >= b.z {
            0
        } else if b.y >= b.z {
            1
        } else {
            2
        };
        Self {
            normal: at(|a| a.normal.extend(0.0)).truncate().normalize_or_zero(),
            tangent: at(|a| a.tangent.truncate().extend(0.0))
                .truncate()
                .normalize_or_zero()
                .extend(c[near].tangent.w),
            uv0: at(|a| a.uv0.extend(0.0).extend(0.0)).truncate().truncate(),
            uv1: at(|a| a.uv1.extend(0.0).extend(0.0)).truncate().truncate(),
            color: at(|a| a.color),
        }
    }
}

/// The full mesh at the rest pose: every primitive's triangles, their
/// faces' normals and their corners' attributes, bucketed for nearest
/// point queries.
struct Surface<'a> {
    grid: Grid<'a>,
    faces: Vec<Vec3>,
    corners: Vec<[Attributes; 3]>,
}

impl<'a> Surface<'a> {
    fn new(palette: &[Mat4], sources: &[Source], triangles: &'a [[Vec3; 3]]) -> Self {
        let corners = sources
            .iter()
            .flat_map(|s| {
                s.indices
                    .chunks(3)
                    .map(|t| [0, 1, 2].map(|k| Attributes::of(&s.vertices[t[k] as usize], palette)))
            })
            .collect();
        let faces = triangles
            .iter()
            .map(|[a, b, c]| (*b - *a).cross(*c - *a).normalize_or_zero())
            .collect();
        let (lo, hi) = bounds(triangles.iter().flatten());
        Self {
            grid: Grid::new(triangles, lo, hi),
            faces,
            corners,
        }
    }

    /// The attributes at the point of the full mesh nearest `p`, among the
    /// faces turned within 60° of `facing` (any face if none is).
    fn at(&self, p: Vec3, facing: Vec3) -> Attributes {
        let found = self
            .grid
            .nearest_where(p, |t| self.faces[t].dot(facing) >= 0.5)
            .or_else(|| self.grid.nearest_where(p, |_| true));
        let (t, b) = found.expect("a surface with triangles");
        let c = &self.corners[t];
        Attributes::blend([&c[0], &c[1], &c[2]], b)
    }
}

/// A level's triangles (`list`, over `source`'s vertices) with vertices of
/// their own: each corner the kept vertex's position and skin, with the
/// full mesh's attributes at that point (taken a little inside the
/// triangle, so a corner on a seam takes the side its triangle faces), in
/// the kept vertex's space. Equal vertices are merged, then the triangles
/// and vertices put in cache and fetch order.
fn transfer(source: &Source, list: &[u32], surface: &Surface<'_>, palette: &[Mat4]) -> (Vec<Vertex>, Vec<u32>) {
    let mut vertices: Vec<Vertex> = Vec::new();
    let mut indices = Vec::with_capacity(list.len());
    let mut seen: HashMap<[u32; 20], u32> = HashMap::new();
    for t in list.chunks(3) {
        let c = [0, 1, 2].map(|k| source.positions[t[k] as usize]);
        let facing = (c[1] - c[0]).cross(c[2] - c[0]).normalize_or_zero();
        let centre = (c[0] + c[1] + c[2]) / 3.0;
        for k in 0..3 {
            let kept = source.vertices[t[k] as usize];
            let a = surface.at(c[k].lerp(centre, 0.02), facing);
            let m = Mat3::from_mat4(skin_matrix(&kept, palette));
            let mut v = kept;
            if m.determinant().abs() > 1e-12 {
                // Model space back to the kept vertex's: normals by the
                // transpose (the inverse of the inverse transpose),
                // tangents by the inverse.
                v.normal = (m.transpose() * a.normal).normalize_or_zero().to_array();
                let t = (m.inverse() * a.tangent.truncate()).normalize_or_zero();
                v.tangent = t.extend(a.tangent.w).to_array();
            }
            v.uv0 = a.uv0.to_array();
            v.uv1 = a.uv1.to_array();
            v.color = a.color.to_array().map(|x| x.round().clamp(0.0, 65535.0) as u16);
            let key = words(&v);
            let index = *seen.entry(key).or_insert_with(|| {
                vertices.push(v);
                vertices.len() as u32 - 1
            });
            indices.push(index);
        }
    }
    meshopt::optimize_vertex_cache_in_place(&mut indices, vertices.len());
    let vertices = meshopt::optimize_vertex_fetch(&mut indices, &vertices);
    (vertices, indices)
}

/// A vertex's bytes as words (to merge equal vertices).
fn words(v: &Vertex) -> [u32; 20] {
    // SAFETY: Vertex is repr(C), 80 bytes, no padding, plain numbers
    // (ae_model::VERTEX_BYTES).
    unsafe { std::mem::transmute::<Vertex, [u32; 20]>(*v) }
}

/// The box around `points`.
fn bounds<'a>(points: impl Iterator<Item = &'a Vec3>) -> (Vec3, Vec3) {
    points.fold((Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)), |(lo, hi), p| {
        (lo.min(*p), hi.max(*p))
    })
}

/// The source's triangles simplified to about `2^-level` of them, in
/// vertex cache order.
fn simplify(source: &Source, level: usize) -> Vec<u32> {
    let (positions, indices) = (&source.positions, &source.indices);
    if indices.is_empty() {
        return Vec::new();
    }
    let bytes = meshopt::typed_to_bytes(positions);
    let adapter = VertexDataAdapter::new(bytes, 12, 0).expect("positions are 12-byte vertices");
    let target = ((indices.len() / 3) >> level) * 3;
    let options = SimplifyOptions::ErrorAbsolute | SimplifyOptions::Permissive | SimplifyOptions::LockBorder;
    let mut list = meshopt::simplify(indices, &adapter, target, f32::MAX, options, None);
    if !list.is_empty() {
        meshopt::optimize_vertex_cache_in_place(&mut list, positions.len());
    }
    list
}

/// The two-sided distance between surfaces `a` and `b`: the farthest a
/// point sampled on either lies from the other (a sampled Hausdorff
/// distance).
pub fn deviation(a: &[[Vec3; 3]], b: &[[Vec3; 3]]) -> f32 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let (lo, hi) = bounds(a.iter().chain(b).flatten());
    one_way(a, &Grid::new(b, lo, hi)).max(one_way(b, &Grid::new(a, lo, hi)))
}

/// The farthest a point sampled on `from` lies from `to`.
fn one_way(from: &[[Vec3; 3]], to: &Grid<'_>) -> f32 {
    let mut worst = 0.0f32;
    for [p, q, r] in from {
        for i in 0..=SAMPLES {
            for j in 0..=SAMPLES - i {
                let (u, v) = (i as f32 / SAMPLES as f32, j as f32 / SAMPLES as f32);
                worst = worst.max(to.nearest(*p + (*q - *p) * u + (*r - *p) * v));
            }
        }
    }
    worst
}

/// Triangles bucketed by a uniform grid over the bounds of both surfaces,
/// for nearest-distance queries.
struct Grid<'a> {
    triangles: &'a [[Vec3; 3]],
    lo: Vec3,
    cell: f32,
    dims: [usize; 3],
    cells: Vec<Vec<u32>>,
}

impl<'a> Grid<'a> {
    fn new(triangles: &'a [[Vec3; 3]], lo: Vec3, hi: Vec3) -> Self {
        let extent = (hi - lo).max(Vec3::splat(1e-6));
        // About one triangle per cell, at most 64 cells a side.
        let cell = (extent.x * extent.y * extent.z / triangles.len() as f32)
            .cbrt()
            .max(extent.max_element() / 64.0);
        let dims = [extent.x, extent.y, extent.z].map(|e| ((e / cell) as usize + 1).min(64));
        let mut cells = vec![Vec::new(); dims[0] * dims[1] * dims[2]];
        let at = |p: Vec3, dims: [usize; 3]| -> [usize; 3] {
            let c = (p - lo) / cell;
            [0, 1, 2].map(|k| (c[k].max(0.0) as usize).min(dims[k] - 1))
        };
        for (t, tri) in triangles.iter().enumerate() {
            let (tlo, thi) = (tri[0].min(tri[1]).min(tri[2]), tri[0].max(tri[1]).max(tri[2]));
            let (a, b) = (at(tlo, dims), at(thi, dims));
            for z in a[2]..=b[2] {
                for y in a[1]..=b[1] {
                    for x in a[0]..=b[0] {
                        cells[(z * dims[1] + y) * dims[0] + x].push(t as u32);
                    }
                }
            }
        }
        Self {
            triangles,
            lo,
            cell,
            dims,
            cells,
        }
    }

    /// The distance from `p` to the nearest triangle.
    fn nearest(&self, p: Vec3) -> f32 {
        self.nearest_where(p, |_| true).map_or(f32::MAX, |(t, b)| {
            let [x, y, z] = self.triangles[t];
            (p - (x * b.x + y * b.y + z * b.z)).length()
        })
    }

    /// The nearest triangle to `p` that `keep` keeps, and the barycentric
    /// of its point nearest `p`: rings of cells outward from `p`'s (clamped
    /// to the grid) until no farther ring can hold a nearer one.
    fn nearest_where(&self, p: Vec3, keep: impl Fn(usize) -> bool) -> Option<(usize, Vec3)> {
        let c = (p - self.lo) / self.cell;
        let home = [0, 1, 2].map(|k| (c[k].max(0.0) as usize).min(self.dims[k] - 1) as isize);
        // How far `p` lies outside the grid: rings must reach that much
        // further.
        let hi = self.lo + Vec3::new(self.dims[0] as f32, self.dims[1] as f32, self.dims[2] as f32) * self.cell;
        let outside = (self.lo - p).max(p - hi).max(Vec3::ZERO).length();
        let mut best: Option<(f32, usize, Vec3)> = None;
        let rings = self.dims.iter().max().copied().unwrap_or(1) as isize;
        for ring in 0..=rings {
            for z in home[2] - ring..=home[2] + ring {
                for y in home[1] - ring..=home[1] + ring {
                    for x in home[0] - ring..=home[0] + ring {
                        let d = (x - home[0]).abs().max((y - home[1]).abs()).max((z - home[2]).abs());
                        let inside = [x, y, z].iter().zip(self.dims).all(|(&v, n)| v >= 0 && v < n as isize);
                        if d != ring || !inside {
                            continue;
                        }
                        let cell = &self.cells[(z as usize * self.dims[1] + y as usize) * self.dims[0] + x as usize];
                        for &t in cell {
                            let t = t as usize;
                            if !keep(t) {
                                continue;
                            }
                            let [a, b, c] = self.triangles[t];
                            let (dist, bary) = point_triangle(p, a, b, c);
                            if best.is_none_or(|(d, ..)| dist < d) {
                                best = Some((dist, t, bary));
                            }
                        }
                    }
                }
            }
            // A cell `ring + 1` away is at least `ring` cells from `p`'s.
            if best.is_some_and(|(d, ..)| d <= ring as f32 * self.cell + outside) {
                break;
            }
        }
        best.map(|(_, t, b)| (t, b))
    }
}

/// The distance from `p` to triangle `abc` and the barycentric of the
/// triangle's point nearest it (Ericson, Real-Time Collision Detection
/// 5.1.5).
fn point_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (f32, Vec3) {
    let at = |v: f32, w: f32| {
        let q = a + (b - a) * v + (c - a) * w;
        ((p - q).length(), Vec3::new(1.0 - v - w, v, w))
    };
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return at(0.0, 0.0);
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return at(1.0, 0.0);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return at(d1 / (d1 - d3), 0.0);
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return at(0.0, 1.0);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return at(0.0, d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return at(1.0 - w, w);
    }
    let denom = 1.0 / (va + vb + vc);
    at(vb * denom, vc * denom)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ae_model::{Bone, Joint, Layout, Material, Primitive, Vertex};

    /// A flat-shaded `side` x `side` height field (three vertices per
    /// triangle, as the Fox is), rigid on the root.
    fn field(side: u32) -> Model {
        let height = |x: u32, z: u32| ((x * 7 + z * 13) % 5) as f32 * 0.05;
        let mut vertices = Vec::new();
        for z in 0..side {
            for x in 0..side {
                let c = [(x, z), (x, z + 1), (x + 1, z), (x + 1, z), (x, z + 1), (x + 1, z + 1)];
                for (cx, cz) in c {
                    vertices.push(Vertex {
                        position: [cx as f32, height(cx, cz), cz as f32],
                        normal: [0.0, 1.0, 0.0],
                        tangent: [1.0, 0.0, 0.0, 1.0],
                        color: [65535; 4],
                        weights: [65535, 0, 0, 0],
                        ..Vertex::default()
                    });
                }
            }
        }
        let n = vertices.len() as u32;
        Model {
            bones: vec![Bone {
                name: "root".into(),
                parent: None,
                rest: glam::Mat4::IDENTITY.to_cols_array(),
                translation: [0.0; 3],
                rotation: [0.0, 0.0, 0.0, 1.0],
                scale: [1.0; 3],
            }],
            joints: vec![Joint {
                bone: 0,
                inverse_bind: glam::Mat4::IDENTITY.to_cols_array(),
            }],
            primitives: vec![Primitive {
                material: 0,
                layout: Layout::Rigid,
                first_vertex: 0,
                vertex_count: n,
                first_index: 0,
                index_count: n,
            }],
            materials: vec![Material::default()],
            indices: (0..n).collect(),
            vertices,
            ..Model::default()
        }
    }

    #[test]
    fn levels_halve_the_triangles_and_their_error_grows() {
        let mut m = field(16);
        generate(&mut m);
        m.validate().unwrap();
        assert_eq!(m.levels(), 1 + LEVELS);
        let triangles: Vec<usize> = (0..m.levels()).map(|l| m.level_indices(l, 0).len() / 3).collect();
        assert_eq!(triangles[0], 512);
        for w in triangles.windows(2) {
            assert!(w[1] as f32 <= KEEP * w[0] as f32, "{triangles:?}");
        }
        assert!(m.lods.windows(2).all(|w| w[0].error <= w[1].error));
        // In model units: a level stays within an eighth of the field's
        // 16-unit side (its border is locked, so the coarsest level folds
        // the inside toward it).
        assert!(m.lods.iter().all(|l| l.error > 0.0 && l.error < 2.0), "{:?}", m.lods);
        // The same input, the same levels.
        let mut again = field(16);
        generate(&mut again);
        assert_eq!(again, m);
    }

    /// Two triangles over the square [0, side]² in the plane y = `y`.
    fn square(side: f32, y: f32) -> Vec<[Vec3; 3]> {
        let p = |x: f32, z: f32| Vec3::new(x * side, y, z * side);
        vec![
            [p(0.0, 0.0), p(0.0, 1.0), p(1.0, 0.0)],
            [p(1.0, 0.0), p(0.0, 1.0), p(1.0, 1.0)],
        ]
    }

    #[test]
    fn deviation_is_the_farthest_sampled_distance_either_way() {
        // Parallel squares: their gap.
        assert!((deviation(&square(1.0, 0.0), &square(1.0, 0.5)) - 0.5).abs() < 1e-5);
        // A square and its lower-left quarter: the far corner from the
        // quarter's (one way only), the same in both orders.
        let far = 0.5f32.hypot(0.5);
        assert!((deviation(&square(1.0, 0.0), &square(0.5, 0.0)) - far).abs() < 1e-5);
        assert!((deviation(&square(0.5, 0.0), &square(1.0, 0.0)) - far).abs() < 1e-5);
        assert!(deviation(&square(1.0, 0.0), &square(1.0, 0.0)) < 1e-6);
    }

    #[test]
    fn a_mesh_too_small_to_simplify_keeps_one_level() {
        let mut m = field(1);
        generate(&mut m);
        m.validate().unwrap();
        assert_eq!(m.levels(), 1);
    }
}
