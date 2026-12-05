//! Back faces: index lists for drawing with back faces culled.
//!
//! A glTF material that is `doubleSided` asks for both sides of every
//! triangle. Most of a model's triangles form closed surfaces, whose back
//! faces are hidden behind their front faces anyway; only the open ones (a
//! plate, a fin, a hole the simplifier opened) show a back. So a renderer
//! that culls back faces splits each primitive ([`Model::sided_indices`]):
//! the closed pieces, drawn culled, and, for a double-sided material, the
//! open pieces, drawn with culling off.
//!
//! A piece is a set of triangles joined by shared edges, the edges taken
//! between positions (seams split vertices, not the surface). It is closed
//! when every directed edge of its triangles is met by exactly one opposite
//! edge and by no repeat of itself: a closed surface, consistently wound.
//! Anything else (a border, a fold where three triangles share an edge, a
//! flipped triangle) makes the piece open. Triangles with two equal
//! positions are left out of the pieces and stay with the culled ones.

use crate::Model;
use std::collections::HashMap;

/// What [`Model::sided_indices`] found in one primitive at one level.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sides {
    /// The primitive's own triangles.
    pub triangles: u32,
    /// The pieces they form, and how many of them are open.
    pub pieces: u32,
    pub open_pieces: u32,
    /// The triangles of the open pieces: drawn two-sided when the material
    /// is double-sided, else culled as glTF asks.
    pub open_triangles: u32,
    /// Whether the open triangles are in the two-sided list.
    pub two_sided: bool,
}

fn find(parent: &mut [u32], mut i: u32) -> u32 {
    while parent[i as usize] != i {
        let up = parent[parent[i as usize] as usize];
        parent[i as usize] = up;
        i = up;
    }
    i
}

impl Model {
    /// Primitive `p`'s indices at level `level` (relative to that level's
    /// first vertex, as [`Model::level_indices`]), split for a renderer that
    /// culls back faces: `[culled, two-sided]`. With a double-sided
    /// material the open pieces' triangles go to the second list; the rest
    /// (all of them with a one-sided material) to the first, in order.
    pub fn sided_indices(&self, level: usize, p: usize) -> ([Vec<u32>; 2], Sides) {
        let prim = self.level_primitive(level, p);
        let list = self.level_indices(level, p);
        let double = self.materials[prim.material as usize].double_sided;
        let vertices = &self.vertices[prim.first_vertex as usize..(prim.first_vertex + prim.vertex_count) as usize];
        // Welded positions: seams split vertices, not the surface.
        let mut ids: HashMap<[u32; 3], u32> = HashMap::new();
        let welded: Vec<u32> = vertices
            .iter()
            .map(|v| {
                let key = v.position.map(|c| if c == 0.0 { 0 } else { c.to_bits() });
                let next = ids.len() as u32;
                *ids.entry(key).or_insert(next)
            })
            .collect();
        let triangles: Vec<[u32; 3]> = list
            .as_chunks::<3>()
            .0
            .iter()
            .map(|t| t.map(|i| welded[i as usize]))
            .collect();
        let proper = |t: &[u32; 3]| t[0] != t[1] && t[1] != t[2] && t[2] != t[0];
        let edges = |t: &[u32; 3]| [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])];
        let mut directed: HashMap<(u32, u32), u32> = HashMap::new();
        for t in triangles.iter().filter(|t| proper(t)) {
            for e in edges(t) {
                *directed.entry(e).or_insert(0) += 1;
            }
        }
        // Pieces: triangles joined through their undirected edges.
        let mut parent: Vec<u32> = (0..triangles.len() as u32).collect();
        let mut first_on: HashMap<(u32, u32), u32> = HashMap::new();
        for (i, t) in triangles.iter().enumerate().filter(|(_, t)| proper(t)) {
            for (a, b) in edges(t) {
                let key = (a.min(b), a.max(b));
                match first_on.get(&key) {
                    Some(&j) => {
                        let (ri, rj) = (find(&mut parent, i as u32), find(&mut parent, j));
                        parent[ri as usize] = rj;
                    }
                    None => {
                        first_on.insert(key, i as u32);
                    }
                }
            }
        }
        let mut open = vec![false; triangles.len()];
        for (i, t) in triangles.iter().enumerate().filter(|(_, t)| proper(t)) {
            let sealed = edges(t)
                .iter()
                .all(|&(a, b)| directed[&(a, b)] == 1 && directed.get(&(b, a)) == Some(&1));
            if !sealed {
                let root = find(&mut parent, i as u32);
                open[root as usize] = true;
            }
        }
        let mut sides = Sides {
            triangles: triangles.len() as u32,
            two_sided: double,
            ..Sides::default()
        };
        let mut out = [Vec::new(), Vec::new()];
        for (i, t) in triangles.iter().enumerate() {
            let mut side = 0;
            if proper(t) {
                let root = find(&mut parent, i as u32);
                if root == i as u32 {
                    sides.pieces += 1;
                    sides.open_pieces += u32::from(open[i]);
                }
                if open[root as usize] {
                    sides.open_triangles += 1;
                    side = usize::from(double);
                }
            }
            out[side].extend_from_slice(&list[3 * i..3 * i + 3]);
        }
        (out, sides)
    }
}
