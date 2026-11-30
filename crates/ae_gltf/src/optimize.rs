//! Geometry preparation with meshoptimizer, run on each primitive after
//! [`crate::mesh::build`]: indices are relative to the primitive's first
//! vertex.
//!
//! Today: vertex cache order (`meshopt_optimizeVertexCache`), then vertex
//! fetch order (`meshopt_optimizeVertexFetch`), which renumbers the vertices
//! in first-use order of the new index list and drops unreferenced ones.
//! Triangles keep their winding; only their order and the vertex order change.

use ae_model::Vertex;

/// Reorders `indices` for the post-transform vertex cache, then `vertices`
/// for fetch locality. Deterministic: the same input gives the same output.
pub fn primitive(vertices: &mut Vec<Vertex>, indices: &mut [u32]) {
    if indices.is_empty() {
        return;
    }
    meshopt::optimize_vertex_cache_in_place(indices, vertices.len());
    *vertices = meshopt::optimize_vertex_fetch(indices, vertices);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A `side` x `side` quad grid, its triangles in a scrambled order, plus
    /// one vertex no triangle uses.
    fn grid(side: u32) -> (Vec<Vertex>, Vec<u32>) {
        let row = side + 1;
        let mut vertices: Vec<Vertex> = (0..row * row)
            .map(|i| Vertex {
                position: [(i % row) as f32, 0.0, (i / row) as f32],
                ..Vertex::default()
            })
            .collect();
        vertices.push(Vertex {
            position: [-1.0, -1.0, -1.0],
            ..Vertex::default()
        });
        let mut tris = Vec::new();
        for y in 0..side {
            for x in 0..side {
                let a = y * row + x;
                tris.push([a, a + row, a + 1]);
                tris.push([a + 1, a + row, a + row + 1]);
            }
        }
        // A fixed permutation (multiplicative step coprime with the count).
        let n = tris.len();
        let step = (0..).map(|k| 7919 + k).find(|s| gcd(*s, n) == 1).unwrap();
        let indices = (0..n).flat_map(|i| tris[(i * step) % n]).collect();
        (vertices, indices)
    }

    fn gcd(a: usize, b: usize) -> usize {
        if b == 0 { a } else { gcd(b, a % b) }
    }

    /// Each triangle by its corners' positions, rotated so the smallest
    /// corner comes first (keeps the winding), sorted.
    fn triangles(vertices: &[Vertex], indices: &[u32]) -> Vec<[[u32; 3]; 3]> {
        let mut t: Vec<_> = indices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|tri| {
                let c = tri.map(|i| vertices[i as usize].position.map(f32::to_bits));
                let m = (0..3).min_by_key(|&k| c[k]).unwrap();
                [c[m], c[(m + 1) % 3], c[(m + 2) % 3]]
            })
            .collect();
        t.sort();
        t
    }

    fn acmr(vertices: &[Vertex], indices: &[u32]) -> f32 {
        meshopt::analyze_vertex_cache(indices, vertices.len(), 16, 0, 0).acmr
    }

    #[test]
    fn same_triangles_better_cache_vertices_in_first_use_order() {
        let (mut vertices, mut indices) = grid(32);
        let before = triangles(&vertices, &indices);
        let acmr_before = acmr(&vertices, &indices);
        let count_before = vertices.len();
        primitive(&mut vertices, &mut indices);

        assert_eq!(
            triangles(&vertices, &indices),
            before,
            "triangle set or winding changed"
        );
        assert_eq!(vertices.len(), count_before - 1, "the unused vertex is dropped");
        let mut next = 0;
        for &i in &indices {
            assert!(i <= next, "vertex {i} first used before {next}");
            if i == next {
                next += 1;
            }
        }
        assert_eq!(next as usize, vertices.len(), "every vertex is used");
        let acmr_after = acmr(&vertices, &indices);
        assert!(acmr_after < acmr_before, "ACMR {acmr_before} -> {acmr_after}");

        // Deterministic.
        let (mut v2, mut i2) = grid(32);
        primitive(&mut v2, &mut i2);
        assert_eq!((v2, i2), (vertices, indices));
    }
}
