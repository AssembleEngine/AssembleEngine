//! The GPU packing (`ae_model::gpu`) on the game's models: how far each
//! attribute strays from the f32 vertices, at every level of detail.

use ae_model::pose::{Pose, globals, key_times, palette, skin};
use ae_model::{Model, ktx};
use glam::Vec3;
use std::path::Path;

struct Worst {
    /// Position error over the model's footprint radius.
    position: f32,
    /// ... and over its finest level of detail's error.
    position_lod: f32,
    normal_deg: f32,
    tangent_deg: f32,
    /// In texels of the largest texture.
    uv_texels: f32,
    color: f32,
    weight: f32,
    /// Position error over the footprint in the frames of every clip
    /// (the weights' rounding shows once the bones move apart).
    posed: f32,
}

/// Palettes of every clip at up to 8 of its key times.
fn clip_palettes(m: &Model) -> Vec<Vec<glam::Mat4>> {
    let mut out = Vec::new();
    for clip in 0..m.clips.len() {
        let times = key_times(m, clip);
        let step = times.len().div_ceil(8).max(1);
        for &t in times.iter().step_by(step) {
            let mut pose = Pose::rest(m);
            pose.sample(m, clip, t);
            out.push(palette(m, &globals(m, &pose.locals(m))));
        }
    }
    out
}

fn measure(m: &Model) -> Worst {
    let footprint = m.footprint();
    let texels = m
        .textures
        .iter()
        .map(|t| ktx::read(t).map_or(0, |i| i.width.max(i.height)))
        .max()
        .unwrap_or(1) as f32;
    let mut w = Worst {
        position: 0.0,
        position_lod: 0.0,
        normal_deg: 0.0,
        tangent_deg: 0.0,
        uv_texels: 0.0,
        color: 0.0,
        weight: 0.0,
        posed: 0.0,
    };
    let palettes = clip_palettes(m);
    let mut abs = 0.0f32;
    for level in 0..m.levels() {
        for p in 0..m.primitives.len() {
            let prim = m.level_primitive(level, p);
            let block = m.gpu_block(&prim).unwrap();
            for i in 0..prim.vertex_count {
                let want = &m.vertices[(prim.first_vertex + i) as usize];
                let got = block.streams.vertex(&block.words, i);
                abs = abs.max(Vec3::from(got.position).distance(Vec3::from(want.position)));
                for pal in &palettes {
                    w.posed = w.posed.max(skin(&got, pal).distance(skin(want, pal)) / footprint);
                }
                let angle = |a: [f32; 3], b: [f32; 3]| {
                    let (a, b) = (Vec3::from(a), Vec3::from(b));
                    if b.length() < 1e-6 {
                        0.0
                    } else {
                        a.angle_between(b).to_degrees()
                    }
                };
                w.normal_deg = w.normal_deg.max(angle(got.normal, want.normal));
                // The tangent as given: a model's tangents (averaged over
                // the triangles round a vertex) need not be normal to its
                // normals; the shading makes them so.
                let t = |v: [f32; 4]| [v[0], v[1], v[2]];
                w.tangent_deg = w.tangent_deg.max(angle(t(got.tangent), t(want.tangent)));
                assert_eq!(
                    got.tangent[3].signum(),
                    want.tangent[3].signum(),
                    "the bitangent's sign"
                );
                for (g, e) in [(got.uv0, want.uv0), (got.uv1, want.uv1)] {
                    for k in 0..2 {
                        w.uv_texels = w.uv_texels.max((g[k] - e[k]).abs() * texels);
                    }
                }
                for k in 0..4 {
                    w.color = w
                        .color
                        .max((got.color[k] as f32 - want.color[k] as f32).abs() / 65535.0);
                    if want.weights[k] != 0 || got.weights[k] != 0 {
                        assert_eq!(got.joints[k], want.joints[k], "a weighted joint");
                    }
                    w.weight = w
                        .weight
                        .max((got.weights[k] as f32 - want.weights[k] as f32).abs() / 65535.0);
                }
            }
        }
    }
    let reach = m
        .vertices
        .iter()
        .map(|v| Vec3::from(v.position).abs().max_element())
        .fold(0.0, f32::max);
    println!(
        "  reach {reach:.3}, footprint {footprint:.3}, level 1 error {:.4}, worst position error {abs:.2e} ({:.2e} of the reach)",
        m.lods.first().map_or(0.0, |l| l.error),
        abs / reach
    );
    w.position = abs / footprint;
    w.position_lod = m.lods.first().map_or(0.0, |l| abs / l.error);
    w
}

#[test]
fn the_games_models_pack_within_their_bounds() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../games/skirmish/content/models");
    let mut names: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "aemodel"))
        .collect();
    names.sort();
    assert!(names.len() >= 5);
    for path in names {
        let m = Model::from_bytes(&std::fs::read(&path).unwrap()).unwrap();
        let w = measure(&m);
        let name = path.file_stem().unwrap().to_string_lossy();
        println!(
            "{name}: position {:.2e} of the footprint ({:.2e} in the clips' frames) ({:.3} of level 1's error), normal {:.3}°, tangent {:.3}°, uv {:.3} texels, colour {:.4}, weight {:.4}",
            w.position, w.posed, w.position_lod, w.normal_deg, w.tangent_deg, w.uv_texels, w.color, w.weight
        );
        // f16 keeps 11 bits: half an ulp is 2^-12 to 2^-11 of a coordinate,
        // and a mech's mesh reaches about 2.5 times its footprint (the arms
        // of its T-pose): about 1e-3 of the footprint, 3 to 8% of level 1's
        // error (2026-12-05). The battleship's is 13%: its level 1 is nearer to
        // the full mesh than any other's, its packing as good as theirs (2027-01-01).
        assert!(w.position < 1.5e-3, "{name}");
        // In the clips' frames too (8-bit weights; 2026-12-05): the mechs up
        // to 1.17e-3; the Quaternius monsters 1.86e-3 to 3.62e-3 (at most
        // 1.2 cm as drawn).
        assert!(w.posed < 4e-3, "{name}");
        assert!(
            w.position_lod < 0.15,
            "{name}: the packing within 15% of level 1's error"
        );
        // The frame's normal and tangent on the octahedral map, 10 bits a
        // coordinate (gpu::encode_frame). Measured 2026-12-11: normals 0.140°
        // to 0.159°, tangents at most 0.130°.
        assert!(w.normal_deg < 0.2 && w.tangent_deg < 0.2, "{name}");
        assert!(w.uv_texels < 0.05, "{name}");
        assert!(
            w.color <= 0.5 / 255.0 + 1e-6 && w.weight <= 1.0 / 255.0 + 1e-6,
            "{name}"
        );
    }
}
