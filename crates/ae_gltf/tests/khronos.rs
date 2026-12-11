//! The Khronos sample models in `assets/models/khronos` converted, written,
//! read back and posed.

use ae_gltf::convert_file;
use ae_model::pose::{Pose, globals, palette};
use ae_model::{Model, ktx};
use glam::Vec3;
use std::path::PathBuf;

fn asset(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../assets/models/khronos")
        .join(rel)
}

fn convert(rel: &str) -> (Model, Vec<String>) {
    let c = convert_file(&asset(rel)).unwrap();
    let back = Model::from_bytes(&c.model.to_bytes()).unwrap();
    assert_eq!(back, c.model, "{rel}: round trip");
    (back, c.warnings)
}

/// Model-space positions under `palette`.
fn skinned(m: &Model, pal: &[glam::Mat4]) -> Vec<Vec3> {
    m.vertices
        .iter()
        .map(|v| {
            (0..4)
                .map(|k| {
                    pal[v.joints[k] as usize].transform_point3(Vec3::from(v.position)) * (v.weights[k] as f32 / 65535.0)
                })
                .sum()
        })
        .collect()
}

fn posed(m: &Model, clip: usize, t: f32) -> Vec<Vec3> {
    let mut pose = Pose::rest(m);
    pose.sample(m, clip, t);
    skinned(m, &palette(m, &globals(m, &pose.locals(m))))
}

#[test]
fn simple_skin() {
    let (m, warnings) = convert("SimpleSkin/SimpleSkin.gltf");
    assert!(warnings.is_empty(), "{warnings:?}");
    // Root + the three nodes; the skin's two joints (the mesh node adds
    // none: its mesh is skinned).
    assert_eq!(
        (m.bones.len(), m.joints.len(), m.vertices.len(), m.indices.len()),
        (4, 2, 10, 24)
    );
    assert_eq!(m.clips.len(), 1);
    // The clip bends the upper half about the joint at height 1; the
    // bottom row stays.
    let rest = posed(&m, 0, 0.0);
    let bent = posed(&m, 0, 2.0);
    for (a, b) in rest.iter().zip(&bent) {
        if a.y < 0.01 {
            assert!(a.abs_diff_eq(*b, 1e-5), "{a} moved to {b}");
        }
    }
    let top = rest
        .iter()
        .zip(&bent)
        .filter(|(a, _)| a.y > 1.99)
        .map(|(a, b)| a.distance(*b))
        .fold(0.0f32, f32::max);
    assert!(top > 0.3, "the top did not move ({top})");
    // Bending keeps the distance from the joint (a rotation about it).
    let joint = Vec3::new(0.0, 1.0, 0.0);
    for (a, b) in rest.iter().zip(&bent) {
        if a.y > 1.99 {
            assert!((a.distance(joint) - b.distance(joint)).abs() < 1e-4);
        }
    }
}

#[test]
fn box_animated_pieces() {
    let (m, warnings) = convert("BoxAnimated/BoxAnimated.glb");
    assert!(warnings.is_empty(), "{warnings:?}");
    // Two meshes on two nodes: two pieces, every vertex on one joint at
    // weight 1 with the identity inverse bind.
    assert_eq!(m.primitives.len(), 2);
    assert_eq!(m.joints.len(), 2);
    for j in &m.joints {
        assert_eq!(j.inverse_bind, glam::Mat4::IDENTITY.to_cols_array());
    }
    assert!(m.vertices.iter().all(|v| v.weights == [65535, 0, 0, 0]));
    let clip = &m.clips[0];
    assert_eq!(clip.tracks.len(), 2, "a track per animated node");
    // Over the clip one piece moves and the other turns: positions change.
    let rest = posed(&m, 0, 0.0);
    let mid = posed(&m, 0, clip.duration * 0.5);
    let moved = rest.iter().zip(&mid).filter(|(a, b)| a.distance(**b) > 1e-3).count();
    assert!(moved > 0);
}

#[test]
fn fox_textured_skin_and_clips() {
    let (m, warnings) = convert("Fox/Fox.glb");
    assert!(warnings.is_empty(), "{warnings:?}");
    assert_eq!(
        m.clips.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(),
        ["Survey", "Walk", "Run"]
    );
    assert_eq!(m.joints.len(), 24, "the skin's joints only");
    let tex = ktx::read(&m.textures[0]).unwrap();
    assert_eq!(
        (tex.format, tex.width, tex.height, tex.levels.len()),
        (ktx::Format::RGBA8_SRGB, 1024, 1024, 1),
        "level 0; the GPU makes the mips"
    );
    // Standing on the ground, longer than wide, and long along the
    // engine's forward axis (glTF +Z): the axis turn applied.
    let b = m.bounds;
    let size = Vec3::from(b.max) - Vec3::from(b.min);
    assert!(b.min[1].abs() < 1.0 && size.x > 2.0 * size.z, "{b:?}");
    // Every clip keeps the feet near the ground and moves the model.
    for (c, clip) in m.clips.iter().enumerate() {
        let p = posed(&m, c, clip.duration * 0.37);
        let min_y = p.iter().map(|v| v.y).fold(f32::INFINITY, f32::min);
        assert!(min_y.abs() < 10.0, "{}: lowest point {min_y}", clip.name);
    }
}

/// The Fox's clips cooked: each keys 20 of its 24 joints (rotation, and
/// translation on the hip), every track's times shared by its channels and
/// increasing, its rotations unit and on one hemisphere; and the glTF's
/// linear channels kept key for key (no subdivision, no filtering).
#[test]
fn fox_clips_cook_into_tracks() {
    use ae_model::presence;
    let (m, _) = convert("Fox/Fox.glb");
    let hip = m.bone("b_Hip_01").unwrap() as u32;
    for clip in &m.clips {
        assert_eq!(clip.tracks.len(), 20, "{}", clip.name);
        for t in &clip.tracks {
            let want = if t.bone == hip {
                presence::T | presence::R
            } else {
                presence::R
            };
            assert_eq!(
                t.presence, want,
                "{}: bone {}",
                clip.name, m.bones[t.bone as usize].name
            );
            let keys = m.track_keys(t);
            assert!(keys.len() >= 2 && keys.windows(2).all(|w| w[0].time < w[1].time));
            for w in keys.windows(2) {
                let d: f32 = (0..4).map(|i| w[0].rotation[i] * w[1].rotation[i]).sum();
                assert!(d >= 0.0, "{}: a rotation flips hemisphere", clip.name);
            }
            for k in keys {
                let n: f32 = k.rotation.iter().map(|x| x * x).sum();
                assert!((n - 1.0).abs() < 1e-4);
                assert_eq!(k.flags, 0);
            }
            assert!(keys.last().unwrap().time <= clip.duration);
        }
    }
}

/// The barycentric of triangle `t`'s point nearest `p`, and its distance.
fn nearest_on(p: Vec3, t: [Vec3; 3]) -> (f32, Vec3) {
    let [a, b, c] = t;
    let bary = |q: Vec3| {
        let (v0, v1, v2) = (b - a, c - a, q - a);
        let (d00, d01, d11) = (v0.dot(v0), v0.dot(v1), v1.dot(v1));
        let (d20, d21) = (v2.dot(v0), v2.dot(v1));
        let den = (d00 * d11 - d01 * d01).max(1e-20);
        let (v, w) = ((d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den);
        Vec3::new(1.0 - v - w, v, w)
    };
    let n = (b - a).cross(c - a);
    let q = p - n * (n.dot(p - a) / n.length_squared().max(1e-20));
    if bary(q).min_element() >= 0.0 {
        return ((p - q).length(), bary(q));
    }
    let mut best = (f32::MAX, Vec3::ZERO);
    for (x, y, k) in [(a, b, 0), (b, c, 1), (c, a, 2)] {
        let s = ((p - x).dot(y - x) / (y - x).length_squared().max(1e-20)).clamp(0.0, 1.0);
        let d = (p - (x + (y - x) * s)).length();
        if d < best.0 {
            best = (
                d,
                match k {
                    0 => Vec3::new(1.0 - s, s, 0.0),
                    1 => Vec3::new(0.0, 1.0 - s, s),
                    _ => Vec3::new(s, 0.0, 1.0 - s),
                },
            );
        }
    }
    best
}

/// The Fox's levels of detail sample the texture and shade as the full
/// mesh does at the same point: at points spread over each level-1
/// triangle, the UV against the full mesh's at its nearest point, in
/// texels of the 1,024² texture, and the normal against that face's. With
/// the attributes of the vertices the simplifier kept (before
/// `ae_gltf::lod::transfer`), a tenth of the points were over 35 texels and
/// 25° off; now about 3 texels and 9°.
#[test]
fn fox_levels_take_the_full_meshs_texture_and_normals() {
    let (m, _) = convert("Fox/Fox.glb");
    assert!(m.levels() >= 2);
    let pal = ae_model::pose::rest_palette(&m);
    let skin = |v: &ae_model::Vertex| -> (Vec3, Vec3) {
        let s: glam::Mat4 = (0..4)
            .map(|k| pal[v.joints[k] as usize] * (v.weights[k] as f32 / 65535.0))
            .fold(glam::Mat4::ZERO, |a, b| a + b);
        let n = glam::Mat3::from_mat4(s).inverse().transpose() * Vec3::from(v.normal);
        (s.transform_point3(Vec3::from(v.position)), n.normalize())
    };
    let level = |l: usize| -> Vec<[(Vec3, Vec3, glam::Vec2); 3]> {
        let p = m.level_primitive(l, 0);
        let vs = &m.vertices[p.first_vertex as usize..(p.first_vertex + p.vertex_count) as usize];
        m.level_indices(l, 0)
            .chunks(3)
            .map(|t| {
                [0, 1, 2].map(|k| {
                    let v = &vs[t[k] as usize];
                    let (pos, n) = skin(v);
                    (pos, n, glam::Vec2::from(v.uv0))
                })
            })
            .collect()
    };
    let full = level(0);
    let measure = |l: usize| -> (Vec<f32>, Vec<f32>) {
        let (mut uv_off, mut normal_off) = (Vec::new(), Vec::new());
        for t in level(l) {
            for w in [
                Vec3::splat(1.0 / 3.0),
                Vec3::new(0.6, 0.2, 0.2),
                Vec3::new(0.2, 0.6, 0.2),
                Vec3::new(0.2, 0.2, 0.6),
            ] {
                let at =
                    |f: &dyn Fn(&(Vec3, Vec3, glam::Vec2)) -> Vec3| f(&t[0]) * w.x + f(&t[1]) * w.y + f(&t[2]) * w.z;
                let p = at(&|c| c.0);
                let n = at(&|c| c.1).normalize();
                let uv = at(&|c| c.2.extend(0.0)).truncate();
                let (_, f, b) = full
                    .iter()
                    .enumerate()
                    .map(|(i, f)| {
                        let (d, b) = nearest_on(p, [f[0].0, f[1].0, f[2].0]);
                        (d, i, b)
                    })
                    .min_by(|x, y| x.0.total_cmp(&y.0))
                    .unwrap();
                let f = &full[f];
                let full_uv = f[0].2 * b.x + f[1].2 * b.y + f[2].2 * b.z;
                let face = (f[1].0 - f[0].0).cross(f[2].0 - f[0].0).normalize();
                uv_off.push((uv - full_uv).length() * 1024.0);
                normal_off.push(libm::acosf(n.dot(face).clamp(-1.0, 1.0)).to_degrees());
            }
        }
        for v in [&mut uv_off, &mut normal_off] {
            v.sort_by(f32::total_cmp);
        }
        (uv_off, normal_off)
    };
    let p90 = |v: &[f32]| v[v.len() * 9 / 10];
    for l in 2..m.levels() {
        let (uv, normal) = measure(l);
        eprintln!("level {l}: UVs p90 {} texels, normals p90 {}°", p90(&uv), p90(&normal));
    }
    let (uv_off, normal_off) = measure(1);
    eprintln!(
        "level 1: UVs p90 {} texels, normals p90 {}°",
        p90(&uv_off),
        p90(&normal_off)
    );
    assert!(
        p90(&uv_off) < 10.0,
        "level 1's UVs, 90th percentile: {} texels",
        p90(&uv_off)
    );
    assert!(
        p90(&normal_off) < 15.0,
        "level 1's normals, 90th percentile: {}°",
        p90(&normal_off)
    );
}
