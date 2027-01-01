use super::*;
use ae_model::TextureRef;
use glam::Vec2;
use std::collections::{HashMap, HashSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

fn vertex(p: Vec3, n: Vec3, joint: u16) -> Vertex {
    Vertex {
        position: p.to_array(),
        normal: n.to_array(),
        tangent: [1.0, 0.0, 0.0, 1.0],
        color: [65535; 4],
        joints: [joint, 0, 0, 0],
        weights: [65535, 0, 0, 0],
        ..Vertex::default()
    }
}

/// A closed box, its six faces with their own vertices (24 over 8
/// positions).
fn add_box(vertices: &mut Vec<Vertex>, indices: &mut Vec<u32>, lo: Vec3, hi: Vec3) {
    for axis in 0..3 {
        for side in [0.0f32, 1.0] {
            let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
            let mut n = Vec3::ZERO;
            n[axis] = side * 2.0 - 1.0;
            let base = vertices.len() as u32;
            for (a, b) in [(0.0f32, 0.0f32), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
                let mut p = Vec3::ZERO;
                p[axis] = lo[axis] + (hi[axis] - lo[axis]) * side;
                p[u] = lo[u] + (hi[u] - lo[u]) * a;
                p[v] = lo[v] + (hi[v] - lo[v]) * b;
                vertices.push(vertex(p, n, 0));
            }
            // Counter-clockwise seen from outside.
            let quad = if side == 1.0 {
                [0, 1, 2, 0, 2, 3]
            } else {
                [0, 2, 1, 0, 3, 2]
            };
            indices.extend(quad.map(|i| base + i));
        }
    }
}

fn root() -> Bone {
    bone("root", None, &Placement::STAY)
}

fn finish(mut model: Model) -> Model {
    model.primitives = vec![Primitive {
        material: 0,
        layout: Layout::Skinned,
        first_vertex: 0,
        vertex_count: model.vertices.len() as u32,
        first_index: 0,
        index_count: model.indices.len() as u32,
    }];
    if model.materials.is_empty() {
        model.materials.push(Material {
            name: "hull".into(),
            ..Material::default()
        });
    }
    model.merge_primitives();
    model.bounds = rest_bounds(&model);
    model.validate().unwrap();
    model
}

/// `count` unit boxes in a row along +X, standing on the ground.
fn boxes(count: usize) -> Model {
    let mut model = Model {
        bones: vec![root()],
        joints: vec![Joint {
            bone: 0,
            inverse_bind: IDENTITY,
        }],
        ..Model::default()
    };
    for i in 0..count {
        let x = i as f32 * 1.5 - (count as f32 - 1.0) * 0.75;
        add_box(
            &mut model.vertices,
            &mut model.indices,
            Vec3::new(x - 0.5, 0.0, -0.5),
            Vec3::new(x + 0.5, 1.0, 0.5),
        );
    }
    finish(model)
}

/// A closed tube standing on the ground, two units tall, on two bones in
/// a chain: the lower half follows the first, the upper the second, the
/// ring between them both. `Death` folds the upper bone over.
fn arm() -> Model {
    const SIDES: u32 = 8;
    let mut model = Model {
        bones: vec![
            root(),
            bone("lower", Some(0), &Placement::STAY),
            bone(
                "upper",
                Some(1),
                &Placement {
                    rotation: Quat::IDENTITY,
                    translation: Vec3::Y,
                },
            ),
        ],
        joints: vec![
            Joint {
                bone: 1,
                inverse_bind: IDENTITY,
            },
            Joint {
                bone: 2,
                inverse_bind: Mat4::from_translation(-Vec3::Y).to_cols_array(),
            },
        ],
        ..Model::default()
    };
    let rings = [0.0f32, 0.5, 1.0, 1.5, 2.0];
    for (r, &y) in rings.iter().enumerate() {
        for s in 0..SIDES {
            let a = s as f32 / SIDES as f32 * std::f32::consts::TAU;
            let n = Vec3::new(libm::cosf(a), 0.0, libm::sinf(a));
            let mut v = vertex(n * 0.3 + Vec3::Y * y, n, 0);
            (v.joints, v.weights) = match r {
                0 | 1 => ([0, 0, 0, 0], [65535, 0, 0, 0]),
                2 => ([0, 1, 0, 0], [32768, 32767, 0, 0]),
                _ => ([1, 0, 0, 0], [65535, 0, 0, 0]),
            };
            model.vertices.push(v);
        }
    }
    for r in 0..rings.len() as u32 - 1 {
        for s in 0..SIDES {
            let (a, b) = (r * SIDES + s, r * SIDES + (s + 1) % SIDES);
            model.indices.extend([a, a + SIDES, b, b, a + SIDES, b + SIDES]);
        }
    }
    // The ends, as fans.
    for (ring, joint, up) in [(0u32, 0u16, false), (rings.len() as u32 - 1, 1, true)] {
        let centre = model.vertices.len() as u32;
        let y = rings[ring as usize];
        model
            .vertices
            .push(vertex(Vec3::Y * y, if up { Vec3::Y } else { Vec3::NEG_Y }, joint));
        for s in 0..SIDES {
            let (a, b) = (ring * SIDES + s, ring * SIDES + (s + 1) % SIDES);
            model.indices.extend(if up { [centre, b, a] } else { [centre, a, b] });
        }
    }
    let fold = Quat::from_rotation_z(-std::f32::consts::FRAC_PI_2);
    model.keys = vec![
        Key {
            position: [0.0, 1.0, 0.0],
            time: 0.0,
            rotation: Quat::IDENTITY.to_array(),
            scale: [1.0; 3],
            flags: 0,
        },
        Key {
            position: [0.0, 1.0, 0.0],
            time: 1.0,
            rotation: fold.to_array(),
            scale: [1.0; 3],
            flags: 0,
        },
    ];
    model.clips = vec![Clip {
        name: "Death".into(),
        duration: 1.0,
        tracks: vec![Track {
            bone: 2,
            presence: presence::R,
            keys: ae_model::Range { offset: 0, len: 2 },
        }],
    }];
    finish(model)
}

/// A trunk (a tall closed box) with cut-out leaves: two-sided quads, each
/// a shell of its own.
fn tree() -> Model {
    let mut model = Model {
        bones: vec![root()],
        joints: vec![Joint {
            bone: 0,
            inverse_bind: IDENTITY,
        }],
        materials: vec![
            Material {
                name: "bark".into(),
                ..Material::default()
            },
            Material {
                name: "leaves".into(),
                alpha: AlphaMode::Mask { cutoff: 0.5 },
                double_sided: true,
                ..Material::default()
            },
        ],
        ..Model::default()
    };
    add_box(
        &mut model.vertices,
        &mut model.indices,
        Vec3::new(-0.2, 0.0, -0.2),
        Vec3::new(0.2, 6.0, 0.2),
    );
    let trunk = (model.vertices.len() as u32, model.indices.len() as u32);
    for leaf in 0..20 {
        let y = 3.0 + leaf as f32 * 0.15;
        let x = if leaf % 2 == 0 { 0.2 } else { -1.2 };
        let base = model.vertices.len() as u32 - trunk.0;
        for (a, b) in [(0.0f32, 0.0f32), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
            model
                .vertices
                .push(vertex(Vec3::new(x + a, y + b * 0.5, 0.0), Vec3::Z, 0));
        }
        model.indices.extend([0, 1, 2, 0, 2, 3].map(|i| base + i));
    }
    model.primitives = vec![
        Primitive {
            material: 0,
            layout: Layout::Rigid,
            first_vertex: 0,
            vertex_count: trunk.0,
            first_index: 0,
            index_count: trunk.1,
        },
        Primitive {
            material: 1,
            layout: Layout::Rigid,
            first_vertex: trunk.0,
            vertex_count: model.vertices.len() as u32 - trunk.0,
            first_index: trunk.1,
            index_count: model.indices.len() as u32 - trunk.1,
        },
    ];
    model.bounds = rest_bounds(&model);
    model.validate().unwrap();
    model
}

/// The model's triangles at rest, across its primitives.
fn triangles(model: &Model) -> Vec<([Vec3; 3], u32)> {
    let palette = pose::rest_palette(model);
    let mut out = Vec::new();
    for p in &model.primitives {
        let vs = &model.vertices[p.first_vertex as usize..(p.first_vertex + p.vertex_count) as usize];
        for t in model.indices[p.first_index as usize..(p.first_index + p.index_count) as usize]
            .as_chunks::<3>()
            .0
        {
            out.push(([0, 1, 2].map(|k| pose::skin(&vs[t[k] as usize], &palette)), p.material));
        }
    }
    out
}

/// Directed edges, between positions, with no opposite edge: none for closed
/// surfaces, whatever their materials. Positions are snapped to a grid
/// finer than any feature (a piece's two copies of a point are moved by the
/// same matrix, but a face's are computed apart).
fn open(model: &Model) -> HashSet<([i64; 3], [i64; 3])> {
    let key = |p: Vec3| p.to_array().map(|x| (x * 4096.0).round() as i64);
    let mut edges: HashMap<([i64; 3], [i64; 3]), i32> = HashMap::new();
    for (t, _) in triangles(model) {
        for k in 0..3 {
            let (a, b) = (key(t[k]), key(t[(k + 1) % 3]));
            if a != b {
                *edges.entry((a, b)).or_default() += 1;
            }
        }
    }
    edges
        .iter()
        .filter(|((a, b), n)| edges.get(&(*b, *a)).copied().unwrap_or(0) != **n)
        .map(|(e, _)| *e)
        .collect()
}

fn open_edges(model: &Model) -> usize {
    open(model).len()
}

/// The open edges that are a gap: not three points on one line, which is a
/// triangle without an area, and [`emit`] leaves those out.
fn gaps(model: &Model) -> usize {
    let open = open(model);
    let at = |p: [i64; 3]| Vec3::from(p.map(|x| x as f32));
    let flat = |a, b, c| (at(b) - at(a)).cross(at(c) - at(a)).length() <= 2.0 * (at(b) - at(a)).length();
    open.iter()
        .filter(|(a, b)| {
            !open
                .iter()
                .any(|(from, c)| from == b && open.contains(&(*c, *a)) && flat(*a, *b, *c))
        })
        .count()
}

fn area(model: &Model, material: impl Fn(&Material) -> bool) -> f32 {
    triangles(model)
        .iter()
        .filter(|(_, m)| material(&model.materials[*m as usize]))
        .map(|(t, _)| 0.5 * (t[1] - t[0]).cross(t[2] - t[0]).length())
        .sum()
}

fn positions(model: &Model) -> HashSet<[u32; 3]> {
    let palette = pose::rest_palette(model);
    model
        .vertices
        .iter()
        .map(|v| pose::skin(v, &palette).to_array().map(f32::to_bits))
        .collect()
}

/// A recipe that changes nothing.
fn still() -> Recipe {
    Recipe {
        pose: String::new(),
        drop: false,
        lights_out: false,
        ..Recipe::default()
    }
}

#[test]
fn nothing_asked_nothing_done() {
    let source = arm();
    let (model, report) = wreck(&source, &still()).unwrap();
    assert_eq!(report.triangles.0, report.triangles.1);
    assert_eq!((report.deformed, report.pieces, report.posed.clone()), (0, 0, None));
    assert_eq!(model.footprint, Some(source.footprint()));
    assert!(model.clips.is_empty() && model.bones.len() == 1);
    for k in 0..3 {
        assert!((model.bounds.min[k] - source.bounds.min[k]).abs() < 1e-5);
        assert!((model.bounds.max[k] - source.bounds.max[k]).abs() < 1e-5);
    }
    assert_eq!(open_edges(&model), 0);
}

#[test]
fn the_death_pose_is_baked() {
    let source = arm();
    let recipe = Recipe {
        pose: "Death".into(),
        ..still()
    };
    let (model, report) = wreck(&source, &recipe).unwrap();
    assert_eq!(report.posed.as_deref(), Some("Death"));
    // The upper half lies over towards +X.
    assert!(model.bounds.max[0] > 0.9, "{:?}", model.bounds);
    assert!(model.bounds.max[1] < 1.5, "{:?}", model.bounds);
    assert_eq!(open_edges(&model), 0);
    // A clip the model does not have: the rest pose.
    let (rest, report) = wreck(
        &source,
        &Recipe {
            pose: "Dance".into(),
            ..still()
        },
    )
    .unwrap();
    assert_eq!(report.posed, None);
    assert!((rest.bounds.max[1] - 2.0).abs() < 1e-5);
}

#[test]
fn a_cut_closes_both_sides() {
    let source = boxes(1);
    let recipe = Recipe {
        fracture: 1,
        split: Split::Shells,
        shred: 1.0,
        scatter: 1.0,
        ..still()
    };
    let (model, report) = wreck(&source, &recipe).unwrap();
    assert_eq!(report.pieces, 2);
    assert_eq!(report.closed, Closed { loops: 2, open: 0 });
    assert_eq!(open_edges(&model), 0);
    // The hull's surface is all there; the cut's two faces are new.
    assert!((area(&model, |m| m.name == "hull") - 6.0).abs() < 1e-4);
    assert!(area(&model, |m| m.name == paint::INTERIOR) > 1.0);
    // Without the faces, the same cut leaves both sides open.
    let (open, report) = wreck(&source, &Recipe { cap: false, ..recipe }).unwrap();
    assert_eq!(report.closed, Closed::default());
    assert!(open_edges(&open) > 0);
    assert!(open.materials.iter().all(|m| m.name != paint::INTERIOR));
}

#[test]
fn a_cut_face_looks_outwards() {
    let (model, _) = wreck(
        &boxes(1),
        &Recipe {
            fracture: 2,
            split: Split::Shells,
            shred: 1.0,
            tumble: 0.0,
            scatter: 0.0,
            ..still()
        },
    )
    .unwrap();
    let interior = model.materials.iter().position(|m| m.name == paint::INTERIOR).unwrap();
    let p = &model.primitives[interior];
    let vs = &model.vertices[p.first_vertex as usize..(p.first_vertex + p.vertex_count) as usize];
    for t in model.indices[p.first_index as usize..(p.first_index + p.index_count) as usize]
        .as_chunks::<3>()
        .0
    {
        let [a, b, c] = [0, 1, 2].map(|k| &vs[t[k] as usize]);
        let facing =
            (Vec3::from(b.position) - Vec3::from(a.position)).cross(Vec3::from(c.position) - Vec3::from(a.position));
        assert!(facing.dot(Vec3::from(a.normal)) > 0.0);
    }
}

#[test]
fn deformation_opens_no_seam() {
    let source = boxes(1);
    let recipe = Recipe {
        deform: 1.0,
        dents: 5,
        crumple: 0.05,
        sag: 0.2,
        ..still()
    };
    let (model, report) = wreck(&source, &recipe).unwrap();
    assert_eq!(report.deformed, 1);
    // 24 vertices on 8 points, before and after, and the points moved.
    assert_eq!(positions(&source).len(), 8);
    assert_eq!(positions(&model).len(), 8);
    assert!(positions(&model).is_disjoint(&positions(&source)));
    assert_eq!(open_edges(&model), 0);
    for v in &model.vertices {
        assert!((Vec3::from(v.normal).length() - 1.0).abs() < 1e-4);
    }
}

#[test]
fn the_shares_are_of_the_surface() {
    let recipe = Recipe {
        split: Split::Shells,
        deform: 0.25,
        shred: 0.5,
        ..still()
    };
    let (_, report) = wreck(&boxes(40), &recipe).unwrap();
    assert_eq!(report.parts, 40);
    // A quarter deformed, half of the rest broken off.
    assert_eq!((report.deformed, report.pieces), (10, 15));
    assert!((report.deformed_share - 0.25).abs() < 1e-4);
    assert!((report.shredded_share - 0.375).abs() < 1e-4);
}

#[test]
fn a_severed_limb_is_closed_at_both_ends() {
    let recipe = Recipe {
        split: Split::Joints,
        shred: 0.5,
        ..still()
    };
    let (model, report) = wreck(&arm(), &recipe).unwrap();
    assert_eq!((report.parts, report.pieces), (2, 1));
    assert_eq!(report.closed.loops, 2);
    assert_eq!(open_edges(&model), 0);
    // The piece lies on the ground.
    assert!(model.bounds.min[1].abs() < 0.1, "{:?}", model.bounds);
}

#[test]
fn the_same_seed_gives_the_same_bytes() {
    let source = arm();
    for name in ["bloody_organic", "seared_organic", "robot_shred_to_pieces"] {
        let recipe = Recipe::workflow(name).unwrap();
        let a = wreck(&source, &recipe).unwrap().0.to_bytes();
        let b = wreck(&source, &recipe).unwrap().0.to_bytes();
        assert!(a == b, "{name}");
        let c = wreck(&source, &Recipe { seed: 2, ..recipe }).unwrap().0.to_bytes();
        assert!(a != c, "{name}");
    }
}

#[test]
fn pieces_keep_their_bones() {
    let recipe = Recipe {
        split: Split::Shells,
        shred: 0.5,
        ..still()
    };
    let source = boxes(8);
    let (flat, _) = wreck(&source, &recipe).unwrap();
    let boned = Recipe {
        bones: Bones::Pieces,
        break_seconds: 1.5,
        ..recipe.clone()
    };
    let (model, report) = wreck(&source, &boned).unwrap();
    // The root, the body, four pieces.
    assert_eq!((report.pieces, model.bones.len(), model.joints.len()), (4, 6, 6));
    let clip = &model.clips[model.clip("Break").unwrap()];
    assert_eq!((clip.tracks.len(), clip.duration), (5, 1.5));
    // At rest it is the same wreck.
    for k in 0..3 {
        assert!((model.bounds.min[k] - flat.bounds.min[k]).abs() < 1e-4);
        assert!((model.bounds.max[k] - flat.bounds.max[k]).abs() < 1e-4);
    }
    // And at the clip's start, the source.
    let mut pose = Pose::rest(&model);
    pose.sample(&model, 0, 0.0);
    let palette = pose::palette(&model, &pose::globals(&model, &pose.locals(&model)));
    let top = model
        .vertices
        .iter()
        .map(|v| pose::skin(v, &palette).y)
        .fold(0.0f32, f32::max);
    assert!((top - 1.0).abs() < 1e-4, "{top}");
    // Half way, a piece's middle is half way there (and up, on its arc):
    // it turns about itself, not about the model's origin.
    let middle = |time: f32, joint: u16| {
        let mut pose = Pose::rest(&model);
        pose.sample(&model, 0, time);
        let palette = pose::palette(&model, &pose::globals(&model, &pose.locals(&model)));
        let of: Vec<Vec3> = model
            .vertices
            .iter()
            .filter(|v| v.joints[0] == joint)
            .map(|v| pose::skin(v, &palette))
            .collect();
        of.iter().fold(Vec3::ZERO, |s, p| s + *p) / of.len() as f32
    };
    for joint in 2..6 {
        let (from, half, to) = (middle(0.0, joint), middle(0.75, joint), middle(1.5, joint));
        let straight = from.lerp(to, 0.5);
        assert!((half.x - straight.x).abs() < 0.05 && (half.z - straight.z).abs() < 0.05);
        assert!(half.y >= straight.y - 0.05, "{half} under {straight}");
    }
    // Centred, the clip moves with the rest: it starts as far off the source
    // and ends where the pieces rest.
    let mut centred = model.clone();
    let [x, z] = centre(&mut centred).unwrap();
    let off = Vec3::new(x, 0.0, z) * model.footprint();
    let skinned = |m: &Model, time: Option<f32>| -> Vec<Vec3> {
        let mut pose = Pose::rest(m);
        if let Some(t) = time {
            pose.sample(m, 0, t);
        }
        let palette = pose::palette(m, &pose::globals(m, &pose.locals(m)));
        m.vertices.iter().map(|v| pose::skin(v, &palette)).collect()
    };
    for (time, rest) in [(Some(0.0), None), (Some(1.5), None), (Some(1.5), Some(()))] {
        let was = skinned(&model, time);
        let now = skinned(&centred, if rest.is_some() { None } else { time });
        for (a, b) in was.iter().zip(&now) {
            assert!((*a - off - *b).length() < 1e-4, "{time:?}: {a} - {off} != {b}");
        }
    }
    // Past the cap, the smallest pieces ride the body's bone.
    let capped = Recipe { max_pieces: 1, ..boned };
    let (few, _) = wreck(&source, &capped).unwrap();
    assert_eq!(few.bones.len(), 3);
    for k in 0..3 {
        assert!((few.bounds.max[k] - flat.bounds.max[k]).abs() < 1e-4);
    }
}

#[test]
fn a_tree_falls_beside_its_stump() {
    let source = tree();
    let recipe = Recipe::workflow("tree_fell").unwrap();
    let (model, report) = wreck(&source, &recipe).unwrap();
    assert_eq!((report.parts, report.pieces), (2, 1));
    assert!(report.stripped > 0 && report.stripped < 20);
    // The trunk's cut is closed on the stump and on the top.
    assert_eq!(report.closed.loops, 2);
    // It lies: nothing stands much above the stump.
    assert!(model.bounds.max[1] < 2.0, "{:?}", model.bounds);
    // The stump is where it was.
    let palette = pose::rest_palette(&model);
    let corner = Vec3::new(-0.2, 0.0, -0.2);
    assert!(model.vertices.iter().any(|v| pose::skin(v, &palette) == corner));
}

#[test]
fn a_burnt_model_is_dark_and_unlit() {
    let mut source = tree();
    source.materials[0].emissive = [1.0, 0.5, 0.0];
    let (model, report) = wreck(&source, &Recipe::workflow("burnt").unwrap()).unwrap();
    assert!(report.stripped >= 10);
    assert!(model.materials.iter().all(|m| m.emissive == [0.0; 3]));
    assert!(model.vertices.iter().all(|v| v.color[0] < 50000));
    assert_eq!(model.materials[0].roughness, 1.0);
}

#[test]
fn unused_textures_are_dropped() {
    let mut source = boxes(1);
    source.textures = vec![vec![1], vec![2]];
    source.texture_names = vec!["glow".into(), "base".into()];
    let texture = |texture| {
        Some(TextureRef {
            texture,
            uv: 0,
            sampler: ae_model::Sampler::default(),
            transform: None,
        })
    };
    source.materials[0].emissive_texture = texture(0);
    source.materials[0].base_color_texture = texture(1);
    let (model, _) = wreck(&source, &Recipe::default()).unwrap();
    assert_eq!(model.texture_names, ["base"]);
    assert_eq!(model.materials[0].base_color_texture.unwrap().texture, 0);
}

#[test]
fn every_workflow_makes_a_model() {
    for (name, _) in WORKFLOWS {
        let recipe = Recipe::workflow(name).unwrap();
        for source in [boxes(6), arm(), tree()] {
            let (model, report) = wreck(&source, &recipe).unwrap();
            assert_eq!(model.footprint, Some(source.footprint()), "{name}");
            assert!(report.triangles.1 > 0, "{name}");
            assert!(model.clips.is_empty() && model.lights.is_empty(), "{name}");
        }
    }
    assert!(Recipe::workflow("vaporised").is_err());
}

#[test]
fn a_recipe_is_set_by_field() {
    let recipe = Recipe::workflow("robot_deformation").unwrap();
    let changed = recipe.set("shred", "0.4").unwrap().set("split", "shells").unwrap();
    assert_eq!((changed.shred, changed.split), (0.4, Split::Shells));
    assert_eq!(changed.deform, recipe.deform);
    assert!(recipe.set("shred", "1.4").is_err());
    assert!(recipe.set("melt", "1").is_err());
    let json = serde_json::json!({"interior_colour": [0.3, 0.1, 0.05], "pose": ""});
    assert_eq!(recipe.with(&json).unwrap().interior_colour, Some([0.3, 0.1, 0.05]));
}

#[test]
fn ears_cover_a_concave_polygon() {
    // An L: six corners, counter-clockwise.
    let l = [(0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (1.0, 1.0), (1.0, 2.0), (0.0, 2.0)].map(|(x, y)| Vec2::new(x, y));
    let triangles = cut::ears(&l);
    assert_eq!(triangles.len(), 4);
    let mut sum = 0.0;
    for t in triangles {
        let a = (l[t[1]] - l[t[0]]).perp_dot(l[t[2]] - l[t[0]]) / 2.0;
        assert!(a > 0.0);
        sum += a;
    }
    assert!((sum - 3.0f32).abs() < 1e-6);
}

/// A rock's scan is shaded by its vertices once its chunks have turned, and a
/// tree's leaves still let light through.
#[test]
fn props_wreck() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../games/skirmish/content/models/props");
    let wrecked = |name: &str, workflow: &str| {
        let source = Model::from_bytes(&std::fs::read(format!("{dir}/{name}.aemodel")).unwrap()).unwrap();
        let (model, _) = wreck(&source, &Recipe::workflow(workflow).unwrap()).unwrap();
        model.validate().unwrap();
        (source, model)
    };
    for name in ["boulder_a", "boulder_b", "boulder_c"] {
        let (source, model) = wrecked(name, "rock_shatter");
        assert!(source.materials[0].object_normals);
        assert!(
            model
                .materials
                .iter()
                .all(|m| !m.object_normals && m.normal_texture.is_none())
        );
        assert!(model.textures.len() < source.textures.len(), "{name}");
    }
    let leaves = |m: &Model| m.materials.iter().any(|m| m.transmission > 0.0);
    for name in ["tree_a", "tree_b"] {
        let (source, model) = wrecked(name, "tree_fell");
        assert!(leaves(&source) && leaves(&model), "{name}");
    }
}

/// The workflows for what the game's model `name` is made of.
fn workflows_of(name: &str) -> &'static [&'static str] {
    match name {
        "alien" | "demon" | "frog" | "orc" | "dragon" | "drake" | "imp" => {
            &["bloody_organic", "shot_organic", "seared_organic"]
        }
        "george" | "leela" | "mike" | "stan" | "jet" | "gunship" | "drone" => {
            &["robot_deformation", "robot_shred_to_pieces"]
        }
        "station" | "shipyard" | "wharf" => &["metal_building_damaged", "metal_building_destroyed"],
        "altar" => &["stone_building_damaged", "stone_building_destroyed"],
        // They sink, and leave no wreck.
        "battleship" | "crab" | "crawler" | "galleon" | "shark" | "submarine" => &[],
        _ => panic!("{name}: say here what it is made of"),
    }
}

/// The game's models through the workflows made for them, on every core: each
/// pair alone. ([`every_workflow_makes_a_model`] and [`props_wreck`] have the
/// others.)
#[test]
fn the_content_models_wreck() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../games/skirmish/content/models");
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "aemodel"))
        .collect();
    files.sort();
    assert!(!files.is_empty());
    let sources: Vec<_> = files
        .iter()
        .map(|file| (file, Model::from_bytes(&std::fs::read(file).unwrap()).unwrap()))
        .collect();
    let pairs: Vec<_> = sources
        .iter()
        .flat_map(|source| {
            let model = source.0.file_stem().unwrap().to_str().unwrap();
            workflows_of(model).iter().map(move |&name| (source, name))
        })
        .collect();
    let next = AtomicUsize::new(0);
    let mechs = Mutex::new((0, 0));
    let work = || {
        while let Some(&((file, source), name)) = pairs.get(next.fetch_add(1, Ordering::Relaxed)) {
            let (model, report) = wreck(source, &Recipe::workflow(name).unwrap())
                .unwrap_or_else(|e| panic!("{}: {name}: {e:#}", file.display()));
            assert_eq!(model.footprint, Some(source.footprint()));
            assert!(report.triangles.1 > 0);
            let (from, to) = report.triangles;
            match name {
                // A creature's wreck meets its budget. One that flies has few
                // triangles to begin with, and its cuts need more than that.
                "bloody_organic" | "shot_organic" | "seared_organic" => {
                    let flies = ["dragon", "drake", "imp"]
                        .iter()
                        .any(|n| file.ends_with(format!("{n}.aemodel")));
                    let most = if flies { (from * 3 / 4).max(9000) } else { from * 3 / 4 };
                    assert!(to <= most, "{}: {name}: {from} to {to}", file.display());
                }
                // A machine's hard edges may not: all together, they cost no
                // more than the living.
                "robot_deformation" | "robot_shred_to_pieces" => {
                    let mut mechs = mechs.lock().unwrap();
                    *mechs = (mechs.0 + from, mechs.1 + to);
                }
                _ => {}
            }
            // A shot is put only where its hole can be closed.
            if name == "shot_organic" {
                assert!(
                    report.holes > 0 && report.closed.open == 0,
                    "{}: {report:?}",
                    file.display()
                );
            }
            // The altar has no underside: a stone one that falls apart does.
            if name.starts_with("stone_building") {
                assert_eq!(report.closed.open, 0, "{}: {name}: {report:?}", file.display());
                assert!(report.chips > 0, "{}: {name}", file.display());
            }
            // A building's wreck keeps to its limit, all it is made of counted.
            if name.contains("_building_") {
                assert!(to <= from * 3 / 2, "{}: {name}: {from} to {to}", file.display());
            }
            // A wreck can be wrecked again.
            if name.ends_with("building_damaged") {
                let again = Recipe::workflow(&name.replace("damaged", "destroyed")).unwrap();
                let (_, twice) =
                    wreck(&model, &again).unwrap_or_else(|e| panic!("{}: {name}, again: {e:#}", file.display()));
                let (from, to) = twice.triangles;
                assert!(to <= from * 3 / 2, "{}: {name}, again: {from} to {to}", file.display());
            }
            assert!(
                model.bounds.min[1] > -0.5 * source.footprint(),
                "{}: {name}",
                file.display()
            );
        }
    };
    std::thread::scope(|s| {
        for _ in 0..std::thread::available_parallelism().map_or(1, |n| n.get()) {
            s.spawn(work);
        }
    });
    let mechs = mechs.into_inner().unwrap();
    assert!(mechs.1 < mechs.0, "{mechs:?}");
}

#[test]
fn cuts_stay_closed_on_flat_faces() {
    // A flat face is two triangles: a cut crosses their shared edge on the
    // straight line between the face's sides, and the cut's face must meet
    // that point corner to corner.
    let source = boxes(1);
    for seed in 1..40 {
        for fracture in 1..4 {
            let recipe = Recipe {
                seed,
                fracture,
                split: Split::Shells,
                shred: 1.0,
                ..still()
            };
            let (model, report) = wreck(&source, &recipe).unwrap();
            assert_eq!(open_edges(&model), 0, "seed {seed}, {fracture} cuts: {report:?}");
        }
    }
}

#[test]
fn loops_that_touch_are_each_closed() {
    // Two squares that share a corner (weld 0): a figure of eight, which is
    // two loops and not one open chain.
    let mut mesh = Mesh::default();
    let corners = [
        (0.0, 0.0),
        (1.0, 0.0),
        (1.0, 1.0),
        (0.0, 1.0),
        (-1.0, 0.0),
        (-1.0, -1.0),
        (0.0, -1.0),
    ];
    for (x, z) in corners {
        mesh.vertices.push(vertex(Vec3::new(x, 0.0, z), Vec3::Y, 0));
        mesh.weld.push(mesh.welds);
        mesh.welds += 1;
    }
    let seg = |from, to| cut::Seg {
        from,
        to,
        like: mesh::Tri::default(),
    };
    let segs = [
        seg(0, 1),
        seg(1, 2),
        seg(2, 3),
        seg(3, 0),
        seg(0, 4),
        seg(4, 5),
        seg(5, 6),
        seg(6, 0),
    ];
    let cap = cut::Cap {
        material: 7,
        flesh: None,
    };
    let closed = cut::close(&mut mesh, &segs, &cap, &mut Vec::new());
    assert_eq!(closed, Closed { loops: 2, open: 0 });
    assert_eq!(mesh.tris.len(), 4);
    // A straight chain through the loop's corner stays open, and the loop
    // is still closed.
    let mut straight = mesh.clone();
    straight.tris.clear();
    let open = [seg(5, 0), seg(0, 1), seg(1, 2), seg(2, 3), seg(3, 0), seg(0, 2)];
    let closed = cut::close(&mut straight, &open, &cap, &mut Vec::new());
    assert_eq!(closed, Closed { loops: 1, open: 1 });
    assert_eq!(straight.tris.len(), 2);
    // A chain that turns back towards its start (the cut of a surface open
    // nearby) is closed across the gap.
    let mut bent = mesh.clone();
    bent.tris.clear();
    let open = [seg(4, 0), seg(0, 1), seg(1, 2), seg(2, 3), seg(3, 0), seg(0, 5)];
    let closed = cut::close(&mut bent, &open, &cap, &mut Vec::new());
    assert_eq!(closed, Closed { loops: 2, open: 0 });
    assert_eq!(bent.tris.len(), 3);
}

/// How far the cut faces turn from one plane: the least |cosine| between
/// their triangles' facings and the first's. 1 for a flat cut.
fn flatness(model: &Model) -> f32 {
    let interior = model.materials.iter().position(|m| m.name == paint::INTERIOR).unwrap() as u32;
    let facings: Vec<Vec3> = triangles(model)
        .iter()
        .filter(|(_, m)| *m == interior)
        .map(|(t, _)| (t[1] - t[0]).cross(t[2] - t[0]))
        .filter(|n| n.length() > 1e-9)
        .map(|n| n.normalize())
        .collect();
    facings.iter().map(|n| n.dot(facings[0]).abs()).fold(1.0, f32::min)
}

#[test]
fn a_torn_cut_is_closed_and_not_flat() {
    let cut = Recipe {
        fracture: 1,
        split: Split::Shells,
        shred: 0.0,
        ..still()
    };
    let torn = Recipe {
        wound: Wound::Torn,
        ..cut.clone()
    };
    let source = boxes(1);
    let (flat, _) = wreck(&source, &cut).unwrap();
    let (model, report) = wreck(&source, &torn).unwrap();
    assert_eq!(report.closed, Closed { loops: 2, open: 0 });
    assert_eq!(open_edges(&model), 0);
    // The same cut, flat and torn.
    assert!(flatness(&flat) > 0.999, "{}", flatness(&flat));
    assert!(flatness(&model) < 0.9, "{}", flatness(&model));
    assert!(model.indices.len() > flat.indices.len());
}

#[test]
fn a_torn_limb_is_closed_at_both_ends() {
    let recipe = Recipe {
        split: Split::Joints,
        wound: Wound::Torn,
        shred: 0.5,
        ..still()
    };
    let (model, report) = wreck(&arm(), &recipe).unwrap();
    assert_eq!((report.parts, report.pieces), (2, 1));
    assert_eq!(report.closed, Closed { loops: 2, open: 0 });
    assert_eq!(open_edges(&model), 0);
}

#[test]
fn a_hole_is_a_pit_or_a_hole() {
    let recipe = Recipe {
        holes: 3,
        hole_radius: 0.15,
        ..still()
    };
    let source = boxes(1);
    let (model, report) = wreck(&source, &recipe).unwrap();
    assert!(report.holes >= 3, "{report:?}");
    assert_eq!(report.closed.open, 0);
    assert!(report.closed.loops >= report.holes);
    assert_eq!(open_edges(&model), 0);
    assert!(area(&model, |m| m.name == paint::INTERIOR) > 0.0);
    // Skin went: less of the hull is left.
    assert!(area(&model, |m| m.name == "hull") < 6.0 - 0.01);
    // Uncapped, each is a hole into the hull.
    let (open, report) = wreck(&source, &Recipe { cap: false, ..recipe }).unwrap();
    assert!(report.holes >= 3);
    assert_eq!(report.closed, Closed::default());
    assert!(open_edges(&open) > 0);
}

#[test]
fn a_slash_cuts_the_body_in_two() {
    let recipe = Recipe {
        slash: 1,
        split: Split::Shells,
        ..still()
    };
    let (model, report) = wreck(&boxes(1), &recipe).unwrap();
    assert_eq!(report.parts, 2);
    assert_eq!(report.closed, Closed { loops: 2, open: 0 });
    assert_eq!(open_edges(&model), 0);
}

#[test]
fn a_seared_cut_does_not_bleed() {
    let blue_blood = [0.0, 0.0, 1.0];
    let bleeding = Recipe {
        fracture: 1,
        split: Split::Shells,
        interior: Interior::Flesh,
        blood: 1.0,
        blood_colour: blue_blood,
        ..still()
    };
    let seared = Recipe {
        sear: 1.0,
        ..bleeding.clone()
    };
    let source = boxes(1);
    let of = |model: &Model, name: &str| {
        let p = &model.primitives[model.materials.iter().position(|m| m.name == name).unwrap()];
        model.vertices[p.first_vertex as usize..(p.first_vertex + p.vertex_count) as usize].to_vec()
    };
    let blue = |vs: &[Vertex]| {
        vs.iter()
            .filter(|v| v.color[2] as u32 > 2 * v.color[0] as u32 + 1000)
            .count()
    };
    let black = |vs: &[Vertex]| vs.iter().filter(|v| v.color.iter().take(3).all(|c| *c < 20000)).count();
    let (model, _) = wreck(&source, &bleeding).unwrap();
    // The hull has no texture, so its colour is in its vertices and blood of
    // any colour shows on it; a wound's layers are in its vertices too.
    assert!(blue(&of(&model, paint::INTERIOR)) > 0);
    let bled = of(&model, "hull");
    assert!(blue(&bled) > 0 && black(&bled) == 0);
    // Seared, the cut is burnt shut: black at its edge, and nothing bleeds.
    let (model, _) = wreck(&source, &seared).unwrap();
    assert_eq!(blue(&of(&model, paint::INTERIOR)), 0);
    let burnt = of(&model, "hull");
    assert!(black(&burnt) > 0);
    assert_eq!(blue(&burnt), 0);
}

#[test]
fn a_cut_edge_has_one_vertex_a_side() {
    // A box's faces are two triangles each: a cut across a face crosses
    // the edge they share, and both take the same new vertex on each side
    // (a copy each would be a seam the levels of detail could not collapse).
    let source = boxes(1);
    let mut mesh = Mesh::bake(&source, &pose::rest_palette(&source));
    let middle = (source.bounds.min[0] + source.bounds.max[0]) / 2.0;
    let value: Vec<f32> = mesh.weld_positions().iter().map(|p| p.x - middle - 0.13).collect();
    let before = mesh.vertices.len();
    cut::split(&mut mesh, &value, None, 1, &mut Vec::new());
    assert!(mesh.vertices.len() > before);
    let mut seen = HashSet::new();
    for (v, w) in mesh.vertices[before..].iter().zip(&mesh.weld[before..]) {
        let key = (
            *w,
            v.position.map(f32::to_bits),
            v.normal.map(f32::to_bits),
            v.uv0.map(f32::to_bits),
        );
        assert!(seen.insert(key), "two equal vertices at one point of the cut");
    }
    // Four side faces crossed, three edges each (two sides and the
    // diagonal), a vertex on each side of the cut.
    assert_eq!(mesh.vertices.len() - before, 4 * 3 * 2);
}

/// A creature's wound by each of the three ways, on a closed skin.
fn wounds() -> [Recipe; 3] {
    let body = Recipe {
        interior: Interior::Flesh,
        blood: 0.8,
        scorch: 0.5,
        crust: 0.5,
        wear: 1.0,
        ..still()
    };
    [
        Recipe {
            wound: Wound::Torn,
            split: Split::Joints,
            shred: 0.5,
            ..body.clone()
        },
        Recipe {
            wound: Wound::Torn,
            holes: 4,
            hole_radius: 0.2,
            sear: 0.3,
            ..body.clone()
        },
        Recipe {
            slash: 1,
            grazes: 3,
            sear: 1.0,
            split: Split::Cells,
            shred: 0.5,
            ..body
        },
    ]
}

#[test]
fn a_creature_s_wounds_are_watertight() {
    // Cut, layered, stained along hard edges, its relief raised: no edge is
    // open, and none once simplified.
    for recipe in wounds() {
        for seed in 1..6 {
            let recipe = Recipe { seed, ..recipe.clone() };
            let (full, report) = wreck(&arm(), &recipe).unwrap();
            assert_eq!(report.closed.open, 0);
            assert_eq!(open_edges(&full), 0, "{recipe:?}");
            let (few, less) = wreck(
                &arm(),
                &Recipe {
                    budget: 4.0,
                    ..recipe.clone()
                },
            )
            .unwrap();
            // (The last count leaves out triangles without an area.)
            assert!(less.unsimplified >= report.triangles.1);
            assert!(less.triangles.1 < less.unsimplified / 2, "{less:?}");
            assert_eq!(gaps(&few), 0, "{recipe:?}");
        }
    }
}

#[test]
fn a_crust_blackens_the_skin() {
    let light = |recipe: &Recipe| {
        let (model, _) = wreck(&arm(), recipe).unwrap();
        let sum: f32 = model.vertices.iter().map(|v| v.color[0] as f32 / 65535.0).sum();
        sum / model.vertices.len() as f32
    };
    let skin = |crust, scorch| Recipe {
        interior: Interior::Flesh,
        crust,
        scorch,
        ..still()
    };
    let (clean, burnt, black) = (light(&skin(0.0, 0.0)), light(&skin(0.0, 1.0)), light(&skin(1.0, 0.0)));
    assert!(
        clean > 0.99 && burnt < 0.7 * clean && black < 0.1,
        "{clean} {burnt} {black}"
    );
}

#[test]
fn a_torn_shell_has_two_sides_and_an_edge() {
    let recipe = Recipe {
        fracture: 1,
        split: Split::Cells,
        shred: 0.5,
        cap: false,
        rip: true,
        ..still()
    };
    let source = boxes(1);
    for seed in 1..8 {
        let recipe = Recipe { seed, ..recipe.clone() };
        let (model, report) = wreck(&source, &recipe).unwrap();
        assert_eq!(report.pieces, 1);
        // The sheet is closed by its inner side and its edge, and the inner
        // side is about as large as the outer.
        assert_eq!(open_edges(&model), 0, "seed {seed}");
        let (inner, outer) = (
            area(&model, |m| m.name == paint::INTERIOR),
            area(&model, |m| m.name == "hull"),
        );
        assert!(inner > 0.8 * outer && inner < 1.5 * outer, "{inner} {outer}");
        // Cables add to it, and the simplifier leaves them.
        let cabled = Recipe {
            cables: true,
            budget: 1.0,
            slack: 0.1,
            ..recipe
        };
        let (with, _) = wreck(&source, &cabled).unwrap();
        let (without, _) = wreck(
            &source,
            &Recipe {
                cables: false,
                ..cabled
            },
        )
        .unwrap();
        assert!(with.indices.len() >= without.indices.len());
    }
}

/// Six bars standing apart, each a closed box three times as long as wide.
fn bars() -> Model {
    let mut model = boxes(6);
    for v in &mut model.vertices {
        v.position[1] *= 3.0;
    }
    model.bounds = rest_bounds(&model);
    model
}

#[test]
fn a_part_is_mangled_each_way() {
    let source = bars();
    let recipe = |ways: Vec<Way>| Recipe {
        split: Split::Shells,
        cap: false,
        shred: 1.0,
        mangle: 1.0,
        ways,
        ..still()
    };
    let bare = |way| {
        let (model, report) = wreck(&source, &recipe(vec![way])).unwrap();
        assert!(report.triangles.1 > report.triangles.0, "{way:?}");
        // No seam opens, and a torn shell is a sheet closed about its edge.
        assert_eq!(open_edges(&model), 0, "{way:?}");
        area(&model, |m| m.name == paint::INTERIOR)
    };
    assert_eq!(bare(Way::Twist), 0.0);
    // A dent's floor and a ditch are bare metal where there was paint.
    assert!(bare(Way::Dent) > 0.05 && bare(Way::Ditch) > 0.05);
    // These show the sheet's inner side.
    for way in [Way::Sever, Way::Tear, Way::Bite] {
        assert!(bare(way) > 10.0, "{way:?}");
    }
    // What stayed on is not severed, and with no other way, nothing is done.
    let kept = Recipe {
        shred: 0.0,
        ..recipe(vec![Way::Sever])
    };
    let (_, report) = wreck(&source, &kept).unwrap();
    assert_eq!(report.triangles.0, report.triangles.1);
}

#[test]
fn the_ways_are_dealt_out_in_turn() {
    // Six parts, six ways: one each, whatever the seed.
    let source = bars();
    let mesh = Mesh::bake(&source, &pose::rest_palette(&source));
    for seed in 1..20 {
        let recipe = Recipe {
            seed,
            split: Split::Shells,
            mangle: 1.0,
            ..still()
        };
        let mut mesh = mesh.clone();
        let parts = parts::divide(&mut mesh, &source, &recipe);
        let areas: Vec<f32> = parts.iter().map(|p| p.area).collect();
        let mut dealt = mangle::deal(&mesh, &[Fate::Shredded; 6], &areas, &recipe);
        dealt.sort_by_key(|w| w.map(|w| Way::ALL.iter().position(|a| *a == w)));
        assert_eq!(dealt, Way::ALL.map(Some), "seed {seed}");
    }
}

#[test]
fn a_cable_is_not_refined() {
    let mut mesh = Mesh::bake(&boxes(2), &pose::rest_palette(&boxes(2)));
    for t in &mut mesh.tris[12..] {
        t.cell |= mesh::KEEP;
    }
    refine::refine(&mut mesh, |_, _, _, _| true);
    let kept = mesh.tris.iter().filter(|t| t.cell & mesh::KEEP != 0).count();
    assert_eq!((kept, mesh.tris.len()), (12, 12 * 4 + 12));
}

#[test]
fn leaves_are_not_simplified() {
    let leaves = |budget| {
        let recipe = Recipe {
            fracture: 3,
            budget,
            slack: 0.2,
            ..still()
        };
        let (model, report) = wreck(&tree(), &recipe).unwrap();
        let leaf = model.materials.iter().position(|m| m.name == "leaves").unwrap();
        (model.primitives[leaf].index_count, report.triangles.1)
    };
    let (all, full) = leaves(0.0);
    let (kept, few) = leaves(0.1);
    assert_eq!(all, kept);
    assert!(few < full);
}

#[test]
fn a_chipped_box_is_closed() {
    let source = boxes(1);
    for seed in 1..30 {
        let recipe = Recipe {
            seed,
            chips: 6,
            chip_radius: 0.2,
            ..still()
        };
        let (model, report) = wreck(&source, &recipe).unwrap();
        assert!(report.chips > 0, "seed {seed}");
        assert_eq!(open_edges(&model), 0, "seed {seed}: {report:?}");
        assert!(
            area(&model, |m| m.name == paint::INTERIOR) > 0.0,
            "seed {seed}: no face shows"
        );
    }
}

#[test]
fn a_warped_model_keeps_its_foot() {
    let source = boxes(1);
    let recipe = Recipe { warp: 0.3, ..still() };
    let (model, _) = wreck(&source, &recipe).unwrap();
    let low = source.bounds.min[1];
    let foot = |m: &Model| -> HashSet<[u32; 3]> {
        m.vertices
            .iter()
            .filter(|v| v.position[1] <= low + 1e-6)
            .map(|v| v.position.map(f32::to_bits))
            .collect()
    };
    assert_eq!(foot(&model), foot(&source));
    assert_ne!(positions(&model), positions(&source));
    assert_eq!(open_edges(&model), 0);
}

/// A post of three boxes, one on the other, and a fourth off to the side in
/// the air.
fn stack() -> Model {
    let mut model = Model {
        bones: vec![root()],
        joints: vec![Joint {
            bone: 0,
            inverse_bind: IDENTITY,
        }],
        ..Model::default()
    };
    for (lo, hi) in [
        ((-1.0, 0.0, -1.0), (1.0, 1.0, 1.0)),
        ((-0.5, 1.0, -0.5), (0.5, 2.0, 0.5)),
        ((-0.5, 2.0, -0.5), (0.5, 3.0, 0.5)),
        ((3.0, 4.0, -0.5), (4.0, 5.0, 0.5)),
    ] {
        add_box(&mut model.vertices, &mut model.indices, lo.into(), hi.into());
    }
    finish(model)
}

#[test]
fn what_nothing_holds_up_comes_down() {
    let source = stack();
    let top = |m: &Model, x: std::ops::Range<f32>| {
        m.vertices
            .iter()
            .filter(|v| x.contains(&v.position[0]))
            .fold(0.0f32, |y, v| y.max(v.position[1]))
    };
    let recipe = Recipe {
        fall: true,
        scatter: 0.0,
        ..still()
    };
    let (model, _) = wreck(&source, &recipe).unwrap();
    // The post stands; what hung in the air lies on the ground.
    assert!((top(&model, -1.5..1.5) - 3.0).abs() < 1e-4);
    assert!(top(&model, 2.0..5.0) < 2.0, "{}", top(&model, 2.0..5.0));
    // Left alone it hangs.
    let (model, _) = wreck(&source, &Recipe { fall: false, ..recipe }).unwrap();
    assert!(top(&model, 2.0..5.0) > 4.5);
}

#[test]
fn ash_lightens_and_rubble_lies_about() {
    let source = boxes(1);
    let recipe = Recipe {
        char: 0.7,
        rubble: 9,
        interior: Interior::Rock,
        ..still()
    };
    let (model, _) = wreck(&source, &recipe).unwrap();
    let count = |m: &Model| m.indices.len() / 3;
    assert_eq!(count(&model), count(&source) + 9 * rubble::TRIANGLES);
    let mut textured = source.clone();
    textured.materials[0].name = paint::CLASS_COLOUR.into();
    let light = |ash: f32| {
        let recipe = Recipe {
            char: 0.7,
            ash,
            grain: 0.1,
            ..still()
        };
        let (model, _) = wreck(&textured, &recipe).unwrap();
        let base = model.materials[0].base_color[0];
        let sum: f32 = model.vertices.iter().map(|v| v.color[0] as f32 / 65535.0 * base).sum();
        sum / model.vertices.len() as f32
    };
    assert!(light(1.0) > 1.1 * light(0.0), "{} {}", light(1.0), light(0.0));
}

/// A degree's recipe is the workflow's where it is one of them, lies between its
/// neighbours elsewhere, and destroys more the higher it is.
#[test]
fn degrees_run_from_whole_to_heaps() {
    for (subject, _) in SUBJECTS {
        let at = |d: f32| Recipe::degree(subject, d).unwrap();
        let whole = at(0.0);
        assert_eq!((whole.shred, whole.fracture, whole.deform), (0.0, 0, 0.0), "{subject}");
        let mut was = 0.0;
        for k in 0..=20 {
            let r = at(k as f32 / 20.0);
            assert!(r.shred >= was - 1e-6, "{subject} at {k}: {} after {was}", r.shred);
            was = r.shred;
        }
        assert!(was == 1.0, "{subject}");
    }
    let half = Recipe::degree("robot", 0.5).unwrap();
    assert_eq!(half, Recipe::workflow("robot_deformation").unwrap());
    let between = Recipe::degree("robot", 0.25).unwrap();
    assert!((between.shred - 0.5 * half.shred).abs() < 1e-6);
    assert!(Recipe::degree("robot", 1.1).is_err() && Recipe::degree("ship", 0.5).is_err());
}

/// A wreck is wrecked again: lower, in more pieces, within the living model's
/// limit, with no second coat of soot and no second inner side to its
/// sheets.
#[test]
fn a_wreck_is_wrecked_again() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../games/skirmish/content/models");
    for (name, subject) in [("station", "metal_building"), ("mike", "robot")] {
        let living = Model::from_bytes(&std::fs::read(format!("{dir}/{name}.aemodel")).unwrap()).unwrap();
        let triangles = (living.primitives.iter().map(|p| p.index_count).sum::<u32>()) / 3;
        let first = wreck(&living, &Recipe::degree(subject, 0.5).unwrap()).unwrap().0;
        let again = Recipe::degree(subject, 1.0).unwrap().again(triangles);
        let (second, report) = wreck(&first, &again).unwrap();
        second.validate().unwrap();
        assert!(report.pieces >= 2, "{name}: {} pieces", report.pieces);
        assert!(
            second.bounds.max[1] < 0.8 * first.bounds.max[1],
            "{name}: a heap is lower"
        );
        assert!(report.triangles.1 < triangles * 3 / 2, "{name}: {}", report.triangles.1);
        for (a, b) in first.materials.iter().zip(&second.materials) {
            assert_eq!(a.base_color, b.base_color, "{name}: charred twice");
        }
    }
}

/// A tree falls the way it is told to, and a wreck is centred on itself.
#[test]
fn a_tree_falls_where_it_is_told_and_a_wreck_is_centred() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../games/skirmish/content/models");
    let read = |name: &str| Model::from_bytes(&std::fs::read(format!("{dir}/{name}.aemodel")).unwrap()).unwrap();
    let tree = read("props/dead_tree_b");
    for (heading, axis, sign) in [(0.0, 0, 1.0), (90.0, 2, 1.0), (180.0, 0, -1.0)] {
        let recipe = Recipe {
            heading: Some(heading),
            ..Recipe::workflow("tree_fell").unwrap()
        };
        let mut model = wreck(&tree, &recipe).unwrap().0;
        let [x, z] = centre(&mut model).unwrap();
        let lies = [x, 0.0, z];
        assert!(
            lies[axis] * sign > 0.3 && lies[2 - axis].abs() < 0.3,
            "{heading}: {lies:?}"
        );
        let [x, z] = centre(&mut model).unwrap();
        assert!(x.abs() < 1e-3 && z.abs() < 1e-3, "centred: {x}, {z}");
    }
}
