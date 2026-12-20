//! What the passes that need a finer mesh share: splitting edges, and how far
//! a point is from others.

use crate::mesh::{KEEP, Mesh, Tri, between};
use glam::Vec3;
use std::collections::HashMap;

/// 0 up to `lo`, 1 from `hi` on, smooth between.
pub fn smooth(lo: f32, hi: f32, x: f32) -> f32 {
    let t = ((x - lo) / (hi - lo)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Splits in two every edge `split` asks for (by its ends), and the
/// triangles on it to match. A cable stays as it is: the simplifier would not
/// take its triangles back. Returns how many edges.
pub fn refine(mesh: &mut Mesh, split: impl Fn(u32, u32, Vec3, Vec3) -> bool) -> usize {
    let at = mesh.weld_positions();
    let mut mids: HashMap<(u32, u32), Option<u32>> = HashMap::new();
    let mut copies: HashMap<(u32, u32), u32> = HashMap::new();
    let mut count = 0;
    let old = std::mem::take(&mut mesh.tris);
    for tri in old {
        if tri.cell & KEEP != 0 {
            mesh.tris.push(tri);
            continue;
        }
        let w = tri.v.map(|v| mesh.weld[v as usize]);
        let mut m: [Option<u32>; 3] = [None; 3];
        for (k, mid) in m.iter_mut().enumerate() {
            let (a, b) = (k, (k + 1) % 3);
            let key = (w[a].min(w[b]), w[a].max(w[b]));
            let weld = *mids.entry(key).or_insert_with(|| {
                split(key.0, key.1, at[key.0 as usize], at[key.1 as usize]).then(|| {
                    count += 1;
                    mesh.new_weld()
                })
            });
            if let Some(weld) = weld {
                let (va, vb) = (tri.v[a].min(tri.v[b]), tri.v[a].max(tri.v[b]));
                *mid = Some(*copies.entry((va, vb)).or_insert_with(|| {
                    let p = (at[key.0 as usize] + at[key.1 as usize]) / 2.0;
                    let vertex = between(&mesh.vertices[va as usize], &mesh.vertices[vb as usize], 0.5, p);
                    mesh.vertices.push(vertex);
                    mesh.weld.push(weld);
                    mesh.vertices.len() as u32 - 1
                }));
            }
        }
        let mut push = |v: [u32; 3]| mesh.tris.push(Tri { v, ..tri });
        let [a, b, c] = tri.v;
        match m {
            [None, None, None] => push([a, b, c]),
            [Some(x), Some(y), Some(z)] => {
                push([a, x, z]);
                push([x, b, y]);
                push([z, y, c]);
                push([x, y, z]);
            }
            _ => {
                if let Some(k) = (0..3).find(|&k| m[k].is_some() && m[(k + 1) % 3].is_some()) {
                    let (a, b, c) = (tri.v[k], tri.v[(k + 1) % 3], tri.v[(k + 2) % 3]);
                    let (x, y) = (m[k].unwrap(), m[(k + 1) % 3].unwrap());
                    push([x, b, y]);
                    push([a, x, y]);
                    push([a, y, c]);
                } else {
                    let k = (0..3).find(|&k| m[k].is_some()).unwrap();
                    let (a, b, c) = (tri.v[k], tri.v[(k + 1) % 3], tri.v[(k + 2) % 3]);
                    let x = m[k].unwrap();
                    push([a, x, c]);
                    push([x, b, c]);
                }
            }
        }
    }
    count
}

/// How far `p` is from the segment `a` to `b`.
pub fn off_segment(p: Vec3, a: Vec3, b: Vec3) -> f32 {
    let along = b - a;
    let s = ((p - a).dot(along) / along.length_squared().max(f32::MIN_POSITIVE)).clamp(0.0, 1.0);
    (a + along * s - p).length()
}

/// How far a point is from the nearest of `points`, up to `reach`.
pub fn near(points: &[Vec3], reach: f32) -> impl Fn(Vec3) -> f32 {
    let cube = move |p: Vec3| {
        let k = (p / reach).floor();
        [k.x as i32, k.y as i32, k.z as i32]
    };
    let mut cubes: HashMap<[i32; 3], Vec<Vec3>> = HashMap::new();
    for c in points {
        cubes.entry(cube(*c)).or_default().push(*c);
    }
    move |p: Vec3| -> f32 {
        let [x, y, z] = cube(p);
        let mut least = reach * reach;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(points) = cubes.get(&[x + dx, y + dy, z + dz]) {
                        least = points.iter().fold(least, |d, c| d.min((p - *c).length_squared()));
                    }
                }
            }
        }
        least.sqrt()
    }
}
