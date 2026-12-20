//! The mesh the passes work on: the model's full level in one posed space,
//! its vertices welded by position.
//!
//! A weld is a point of the surface: the vertices a seam or a hard edge
//! split share one, and every pass that moves anything moves welds, so those
//! vertices stay together. A cut gives each side its own welds: that is what
//! separates two pieces.

use ae_model::{Model, Vertex};
use glam::{Mat3, Mat4, Vec3};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Tri {
    pub v: [u32; 3],
    pub material: u32,
    /// The joint that carried most of it.
    pub joint: u16,
    /// One bit per cut (at most 16): set on the plane's positive side. The
    /// highest bits are the passes' own.
    pub cell: u32,
    pub part: u32,
    /// The shell it belonged to before the cuts.
    pub shell: u32,
    /// 0: the body; from 1, the pieces broken off.
    pub piece: u32,
}

#[derive(Clone, Debug, Default)]
pub struct Mesh {
    /// In model space, in the pose; joints and weights are unused.
    pub vertices: Vec<Vertex>,
    /// Per vertex.
    pub weld: Vec<u32>,
    pub welds: u32,
    pub tris: Vec<Tri>,
}

/// A cell bit: a triangle the simplifier leaves alone (a cable).
pub const KEEP: u32 = 1 << 27;

/// `v` unit length, or `or` when it has none.
pub fn unit_or(v: Vec3, or: Vec3) -> Vec3 {
    let n = v.normalize_or_zero();
    if n == Vec3::ZERO { or } else { n }
}

impl Mesh {
    /// `model`'s full level under `palette` (a merged model:
    /// `Model::merge_primitives`, so it holds no other level).
    pub fn bake(model: &Model, palette: &[Mat4]) -> Mesh {
        let mut mesh = Mesh::default();
        let mut ids: HashMap<[u32; 3], u32> = HashMap::new();
        for prim in &model.primitives {
            let base = mesh.vertices.len() as u32;
            let (first, count) = (prim.first_vertex as usize, prim.vertex_count as usize);
            let mut dominant = Vec::with_capacity(count);
            for v in &model.vertices[first..first + count] {
                let m = (0..4).fold(Mat4::ZERO, |m, k| {
                    m + palette[v.joints[k] as usize] * (v.weights[k] as f32 / 65535.0)
                });
                let linear = Mat3::from_mat4(m);
                // + 0.0: -0 and 0 are one position.
                let position = m.transform_point3(Vec3::from(v.position)) + Vec3::ZERO;
                let normal = Vec3::from(v.normal);
                let cofactor = if linear.determinant().abs() > 1e-12 {
                    linear.inverse().transpose()
                } else {
                    linear
                };
                let tangent = Vec3::new(v.tangent[0], v.tangent[1], v.tangent[2]);
                let t = unit_or(linear * tangent, tangent);
                let strongest = (1..4).fold(0, |best, k| if v.weights[k] > v.weights[best] { k } else { best });
                dominant.push(v.joints[strongest]);
                let next = ids.len() as u32;
                let weld = *ids.entry(position.to_array().map(f32::to_bits)).or_insert(next);
                mesh.weld.push(weld);
                mesh.vertices.push(Vertex {
                    position: position.to_array(),
                    normal: unit_or(cofactor * normal, normal).to_array(),
                    tangent: [t.x, t.y, t.z, v.tangent[3]],
                    joints: [0; 4],
                    weights: [65535, 0, 0, 0],
                    ..*v
                });
            }
            let (first, count) = (prim.first_index as usize, prim.index_count as usize);
            for t in model.indices[first..first + count].as_chunks::<3>().0 {
                let j = [0, 1, 2].map(|k| dominant[t[k] as usize]);
                mesh.tris.push(Tri {
                    v: [0, 1, 2].map(|k| base + t[k]),
                    material: prim.material,
                    joint: if j[1] == j[2] { j[1] } else { j[0] },
                    ..Tri::default()
                });
            }
        }
        mesh.welds = ids.len() as u32;
        mesh
    }

    pub fn position(&self, vertex: u32) -> Vec3 {
        Vec3::from(self.vertices[vertex as usize].position)
    }

    /// Per weld, where it is.
    pub fn weld_positions(&self) -> Vec<Vec3> {
        let mut at = vec![Vec3::ZERO; self.welds as usize];
        for (v, &w) in self.vertices.iter().zip(&self.weld) {
            at[w as usize] = Vec3::from(v.position);
        }
        at
    }

    /// Puts every vertex where its weld is.
    pub fn set_weld_positions(&mut self, at: &[Vec3]) {
        for (v, &w) in self.vertices.iter_mut().zip(&self.weld) {
            v.position = at[w as usize].to_array();
        }
    }

    pub fn new_weld(&mut self) -> u32 {
        self.welds += 1;
        self.welds - 1
    }

    pub fn corners(&self, t: &Tri) -> [Vec3; 3] {
        t.v.map(|v| self.position(v))
    }

    /// The triangle's normal, as long as twice its area.
    pub fn facing(&self, t: &Tri) -> Vec3 {
        let [a, b, c] = self.corners(t);
        (b - a).cross(c - a)
    }

    pub fn area(&self, t: &Tri) -> f32 {
        0.5 * self.facing(t).length()
    }

    /// The triangles' area.
    pub fn surface(&self) -> f32 {
        self.tris.iter().map(|t| self.area(t)).sum()
    }

    /// Per triangle, the shell it belongs to: triangles joined through
    /// welds, numbered by first appearance.
    pub fn shells(&self) -> Vec<u32> {
        let mut parent: Vec<u32> = (0..self.welds).collect();
        fn root(parent: &mut [u32], mut i: u32) -> u32 {
            while parent[i as usize] != i {
                let up = parent[parent[i as usize] as usize];
                parent[i as usize] = up;
                i = up;
            }
            i
        }
        for t in &self.tris {
            let w = t.v.map(|v| self.weld[v as usize]);
            let a = root(&mut parent, w[0]);
            for other in [w[1], w[2]] {
                let b = root(&mut parent, other);
                parent[b as usize] = a;
            }
        }
        let mut ids: HashMap<u32, u32> = HashMap::new();
        self.tris
            .iter()
            .map(|t| {
                let r = root(&mut parent, self.weld[t.v[0] as usize]);
                let next = ids.len() as u32;
                *ids.entry(r).or_insert(next)
            })
            .collect()
    }
}

/// The vertex a share `s` of the way from `a` to `b`, at `position`.
pub fn between(a: &Vertex, b: &Vertex, s: f32, position: Vec3) -> Vertex {
    let mix = |x: f32, y: f32| x + (y - x) * s;
    let mix3 = |x: [f32; 3], y: [f32; 3]| Vec3::from(x).lerp(Vec3::from(y), s);
    let normal = unit_or(mix3(a.normal, b.normal), Vec3::from(a.normal));
    let ta = [a.tangent[0], a.tangent[1], a.tangent[2]];
    let tangent = unit_or(mix3(ta, [b.tangent[0], b.tangent[1], b.tangent[2]]), Vec3::from(ta));
    Vertex {
        position: position.to_array(),
        normal: normal.to_array(),
        tangent: [tangent.x, tangent.y, tangent.z, a.tangent[3]],
        uv0: [mix(a.uv0[0], b.uv0[0]), mix(a.uv0[1], b.uv0[1])],
        uv1: [mix(a.uv1[0], b.uv1[0]), mix(a.uv1[1], b.uv1[1])],
        color: [0, 1, 2, 3].map(|k| mix(a.color[k] as f32, b.color[k] as f32).round() as u16),
        joints: [0; 4],
        weights: [65535, 0, 0, 0],
    }
}
