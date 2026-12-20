//! The triangles the cuts and the stains cost, taken back: each piece
//! simplified towards its share of the recipe's budget (`meshopt`).
//!
//! - What cannot be collapsed sets a floor: the borders of the materials, the
//!   stains' hard edges, a box's corners.
//! - Leaves (alpha-masked materials) are kept as they are: a card's outline is
//!   in its texture.

use crate::mesh::{KEEP, Mesh, Tri};
use glam::Vec3;
use meshopt::{SimplifyOptions, SimplifyVertex, VertexDataAdapter};
use std::collections::{HashMap, HashSet};

/// What the simplifier must look after.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Care {
    /// A creature's painted skin: its colours count as much as its shape, and
    /// no seam is crossed. `wounds`: the material of the wounds' faces, whose
    /// colours count three times over (shots: they are small).
    Colours { wounds: Option<u32> },
    /// A textured machine or rock: a hard shading edge may be collapsed
    /// across, a border of the materials or of the texture's islands only
    /// along, and loose parts too small for the error go. `stains`: how much
    /// the vertex colours count, against 1 for a place.
    Texture { stains: f32 },
}

/// How many times as long as before the openings a piece had may come out: a
/// base with no underside keeps its outline, not its points.
const OPENED: f32 = 1.01;

/// The edges of `tris` with an odd number of triangles, by their ends'
/// positions: how many, and how long together. (One, at an opening. Three, where
/// a model's fold was: the simplifier may make one of it, and nothing opens.)
fn open_edges(mesh: &Mesh, tris: &[[u32; 3]]) -> (usize, f32) {
    let key = |v: u32| mesh.vertices[v as usize].position.map(f32::to_bits);
    let mut edges: HashMap<([u32; 3], [u32; 3]), u32> = HashMap::new();
    for t in tris {
        for k in 0..3 {
            let (a, b) = (key(t[k]), key(t[(k + 1) % 3]));
            if a != b {
                *edges.entry(if a < b { (a, b) } else { (b, a) }).or_default() += 1;
            }
        }
    }
    let length = |(a, b): &([u32; 3], [u32; 3])| {
        let at = |p: &[u32; 3]| Vec3::from(p.map(f32::from_bits));
        (at(b) - at(a)).length()
    };
    // In order, so the sum is the same every time.
    let mut open: Vec<_> = edges.iter().filter(|(_, n)| **n % 2 == 1).map(|(e, _)| *e).collect();
    open.sort_unstable();
    (open.len(), open.iter().map(length).sum())
}

/// `tris` by the shells they form (joined through their corners' positions),
/// in order of first appearance.
fn shells(mesh: &Mesh, tris: &[[u32; 3]]) -> Vec<Vec<[u32; 3]>> {
    let part = Mesh {
        tris: tris
            .iter()
            .map(|v| Tri {
                v: *v,
                ..Tri::default()
            })
            .collect(),
        weld: mesh.weld.clone(),
        welds: mesh.welds,
        ..Mesh::default()
    };
    let mut out: Vec<Vec<[u32; 3]>> = Vec::new();
    for (t, s) in tris.iter().zip(part.shells()) {
        if s as usize == out.len() {
            out.push(Vec::new());
        }
        out[s as usize].push(*t);
    }
    out
}

/// A mesh made ready for the simplifier.
struct Pass<'a> {
    mesh: &'a Mesh,
    positions: Vec<[f32; 3]>,
    attributes: Vec<f32>,
    weights: [f32; 8],
    lock: Vec<SimplifyVertex>,
    /// What a triangle is, by its first vertex.
    of: Vec<Option<Tri>>,
    options: SimplifyOptions,
}

impl<'a> Pass<'a> {
    fn new(mesh: &'a Mesh, care: Care) -> Pass<'a> {
        let positions: Vec<[f32; 3]> = mesh.vertices.iter().map(|v| v.position).collect();
        // The colour and the normal count; a wound's more than the skin's.
        let mut inside = vec![1.0f32; positions.len()];
        if let Care::Colours { wounds: Some(wounds) } = care {
            for t in mesh.tris.iter().filter(|t| t.material == wounds) {
                for &v in &t.v {
                    inside[v as usize] = 3.0;
                }
            }
        }
        let attributes: Vec<f32> = mesh
            .vertices
            .iter()
            .zip(&inside)
            .flat_map(|(v, by)| {
                let c = [0, 1, 2].map(|k| v.color[k] as f32 / 65535.0 * by);
                [
                    c[0],
                    c[1],
                    c[2],
                    v.normal[0],
                    v.normal[1],
                    v.normal[2],
                    v.uv0[0],
                    v.uv0[1],
                ]
            })
            .collect();
        let (weights, options) = match care {
            Care::Colours { .. } => (
                [1.0f32, 1.0, 1.0, 0.4, 0.4, 0.4, 1.0, 1.0],
                SimplifyOptions::ErrorAbsolute,
            ),
            Care::Texture { stains } => (
                [stains, stains, stains, 0.12, 0.12, 0.12, 0.6, 0.6],
                SimplifyOptions::ErrorAbsolute | SimplifyOptions::Prune | SimplifyOptions::Permissive,
            ),
        };
        let mut of: Vec<Option<Tri>> = vec![None; positions.len()];
        for t in &mesh.tris {
            for &v in &t.v {
                of[v as usize].get_or_insert(*t);
            }
        }
        // A hard shading edge may be collapsed across; a border of the
        // materials or of the texture's islands may not.
        let mut seen: HashMap<[u32; 3], ([u32; 2], u32)> = HashMap::new();
        let mut border: HashSet<[u32; 3]> = HashSet::new();
        let key = |v: usize| positions[v].map(f32::to_bits);
        for (i, v) in mesh.vertices.iter().enumerate() {
            let Some(t) = of[i] else { continue };
            let is = (v.uv0.map(f32::to_bits), t.material);
            if *seen.entry(key(i)).or_insert(is) != is {
                border.insert(key(i));
            }
        }
        let lock: Vec<SimplifyVertex> = (0..positions.len())
            .map(|i| {
                if border.contains(&key(i)) {
                    SimplifyVertex::Protect
                } else {
                    SimplifyVertex::None
                }
            })
            .collect();
        Pass {
            mesh,
            positions,
            attributes,
            weights,
            lock,
            of,
            options,
        }
    }

    /// `before` with about `share` triangles, no point moved further than
    /// `error`, or `None` if that spoils it.
    fn attempt(
        &self,
        before: &[[u32; 3]],
        share: usize,
        error: f32,
        options: SimplifyOptions,
    ) -> Option<Vec<[u32; 3]>> {
        if share >= before.len() || before.len() < 8 {
            return Some(before.to_vec());
        }
        let bytes = meshopt::typed_to_bytes(&self.positions);
        let adapter = VertexDataAdapter::new(bytes, 12, 0).expect("positions are 12-byte vertices");
        let indices: Vec<u32> = before.iter().flatten().copied().collect();
        let result = meshopt::simplify_with_attributes_and_locks(
            &indices,
            &adapter,
            &self.attributes,
            &self.weights,
            32,
            &self.lock,
            share * 3,
            error,
            options,
            None,
        );
        let after: Vec<[u32; 3]> = result.chunks(3).map(|t| [t[0], t[1], t[2]]).collect();
        let crossed = after.iter().any(|t| {
            let m = |v: u32| self.of[v as usize].map(|t| (t.material, t.piece));
            m(t[0]) != m(t[1]) || m(t[0]) != m(t[2])
        });
        let (was, is) = (open_edges(self.mesh, before), open_edges(self.mesh, &after));
        let opened = is.0 > was.0 && is.1 > OPENED * was.1;
        (!crossed && !opened && !after.is_empty()).then_some(after)
    }

    /// The mesh's triangles, each piece's (but those that `stay`) by
    /// `simplified`.
    fn pieces(
        &self,
        stays: impl Fn(&Tri) -> bool,
        mut simplified: impl FnMut(Vec<[u32; 3]>) -> Vec<[u32; 3]>,
    ) -> Vec<Tri> {
        let tris = &self.mesh.tris;
        let pieces = tris.iter().map(|t| t.piece).max().map_or(0, |p| p + 1);
        let mut out = Vec::with_capacity(tris.len());
        for piece in 0..pieces {
            out.extend(tris.iter().filter(|t| t.piece == piece && stays(t)));
            let before: Vec<[u32; 3]> = tris
                .iter()
                .filter(|t| t.piece == piece && !stays(t))
                .map(|t| t.v)
                .collect();
            if before.is_empty() {
                continue;
            }
            out.extend(simplified(before).iter().map(|v| Tri {
                v: *v,
                ..self.of[v[0] as usize].unwrap()
            }));
        }
        out
    }
}

/// Simplifies the mesh towards `target` triangles, each piece on its own and
/// by its share, no point moving further than `error`. A piece that would open
/// further, mix two materials in a triangle or be gone stays as it is.
/// Where a whole piece comes out spoilt, its shells are tried one by one.
/// `fixed`: the materials left alone.
pub fn simplify(mesh: &mut Mesh, target: usize, error: f32, care: Care, fixed: &[bool]) {
    let stays = |t: &Tri| t.cell & KEEP != 0 || fixed[t.material as usize];
    let total = mesh.tris.iter().filter(|t| !stays(t)).count();
    let target = target.saturating_sub(mesh.tris.len() - total);
    let pass = Pass::new(mesh, care);
    let share = |of: usize| (target as f64 * of as f64 / total as f64).round() as usize;
    let out = pass.pieces(stays, |before| {
        pass.attempt(&before, share(before.len()), error, pass.options)
            .unwrap_or_else(|| {
                // One spoilt shell is no reason to keep the others whole.
                let mut kept = Vec::new();
                for shell in shells(mesh, &before) {
                    let share = share(shell.len());
                    let whole = pass.options - SimplifyOptions::Permissive;
                    let after = pass
                        .attempt(&shell, share, error, pass.options)
                        .or_else(|| pass.attempt(&shell, share, error, whole))
                        .or_else(|| pass.attempt(&shell, 2 * share, error, whole));
                    kept.extend(after.unwrap_or(shell));
                }
                kept
            })
    });
    mesh.tris = out;
}

/// The mesh's triangles with every shell as simple as `error` allows: the triangles go
/// where the shape needs them, whichever piece that is.
fn coarsened(pass: &Pass, error: f32, fixed: &[bool]) -> Vec<Tri> {
    let stays = |t: &Tri| t.cell & KEEP != 0 || fixed[t.material as usize];
    pass.pieces(stays, |before| {
        let mut kept = Vec::new();
        for shell in shells(pass.mesh, &before) {
            let after = [
                SimplifyOptions::empty(),
                SimplifyOptions::Permissive,
                SimplifyOptions::Prune,
                SimplifyOptions::Permissive | SimplifyOptions::Prune,
            ]
            .into_iter()
            .find_map(|without| pass.attempt(&shell, 0, error, pass.options - without));
            kept.extend(after.unwrap_or(shell));
        }
        kept
    })
}

/// How many times the error is halved in on.
const STEPS: u32 = 12;

/// Simplifies the mesh until it has at most `most` triangles, with the
/// smallest error that does it, up to `error`. Returns that error.
pub fn fit(mesh: &mut Mesh, most: usize, error: f32, care: Care, fixed: &[bool]) -> f32 {
    if mesh.tris.len() <= most {
        return 0.0;
    }
    let pass = Pass::new(mesh, care);
    let (mut low, mut high) = (0.0, error);
    let mut best = coarsened(&pass, high, fixed);
    for _ in 0..STEPS {
        let middle = 0.5 * (low + high);
        let tris = coarsened(&pass, middle, fixed);
        if tris.len() <= most {
            (best, high) = (tris, middle);
        } else {
            low = middle;
        }
    }
    mesh.tris = best;
    high
}

/// Takes the smallest of the cables out until those left have at most `most`
/// triangles.
pub fn thin(mesh: &mut Mesh, most: usize) {
    let shells = mesh.shells();
    let count = shells.iter().max().map_or(0, |m| *m as usize + 1);
    let mut size = vec![(0.0f32, 0usize); count];
    for (t, &s) in mesh.tris.iter().zip(&shells).filter(|(t, _)| t.cell & KEEP != 0) {
        size[s as usize].0 += mesh.area(t);
        size[s as usize].1 += 1;
    }
    let mut order: Vec<usize> = (0..count).filter(|&s| size[s].1 > 0).collect();
    order.sort_by(|&a, &b| size[b].0.total_cmp(&size[a].0).then(a.cmp(&b)));
    let mut gone = vec![false; count];
    let mut left = 0;
    for s in order {
        left += size[s].1;
        gone[s] = left > most;
    }
    let mut shell = shells.iter();
    mesh.tris.retain(|_| !gone[*shell.next().unwrap() as usize]);
}
