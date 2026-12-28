use super::*;
use crate::pose::{Pose, animated_radius, globals, palette, rest_palette, sample_keys};

fn bone(name: &str, parent: Option<u32>, t: [f32; 3]) -> Bone {
    Bone {
        name: name.into(),
        parent,
        rest: trs(t, [0.0, 0.0, 0.0, 1.0], [1.0; 3]).to_cols_array(),
        translation: t,
        rotation: [0.0, 0.0, 0.0, 1.0],
        scale: [1.0; 3],
    }
}

/// A key at `time` moving to `position` (rotation and scale at rest).
fn key(position: [f32; 3], time: f32) -> Key {
    Key {
        position,
        time,
        rotation: [0.0, 0.0, 0.0, 1.0],
        scale: [1.0; 3],
        flags: 0,
    }
}

fn sample_model() -> Model {
    let tex = ktx::write(
        &ktx::Image {
            format: ktx::Format::RGBA8_SRGB,
            width: 2,
            height: 1,
            levels: vec![vec![255, 0, 0, 255, 0, 255, 0, 128], vec![128, 128, 0, 192]],
        },
        true,
    )
    .unwrap();
    let v = |x: f32, joint: u16| Vertex {
        position: [x, 0.0, 0.0],
        normal: [0.0, 1.0, 0.0],
        tangent: [1.0, 0.0, 0.0, 1.0],
        color: [65535; 4],
        joints: [joint, 0, 0, 0],
        weights: [65535, 0, 0, 0],
        ..Default::default()
    };
    Model {
        bones: vec![bone("root", None, [0.0; 3]), bone("arm", Some(0), [1.0, 0.0, 0.0])],
        joints: vec![
            Joint {
                bone: 0,
                inverse_bind: Mat4::IDENTITY.to_cols_array(),
            },
            Joint {
                bone: 1,
                inverse_bind: Mat4::from_translation(Vec3::new(-1.0, 0.0, 0.0)).to_cols_array(),
            },
        ],
        primitives: vec![Primitive {
            material: 0,
            layout: Layout::Rigid,
            first_vertex: 0,
            vertex_count: 3,
            first_index: 0,
            index_count: 3,
        }],
        materials: vec![Material {
            name: "m".into(),
            base_color_texture: Some(TextureRef {
                texture: 0,
                uv: 0,
                sampler: Sampler::default(),
                transform: Some(UvTransform {
                    offset: [0.5, 0.0],
                    rotation: 0.3,
                    scale: [2.0, 2.0],
                }),
            }),
            alpha: AlphaMode::Mask { cutoff: 0.5 },
            ..Default::default()
        }],
        // Level 1 draws the one triangle again (a level may share its
        // ranges).
        lods: vec![Lod {
            error: 0.25,
            primitives: vec![LodPrimitive {
                first_vertex: 0,
                vertex_count: 3,
                first_index: 0,
                index_count: 3,
            }],
        }],
        vertices: vec![v(0.0, 0), v(1.0, 1), v(2.0, 1)],
        indices: vec![0, 1, 2],
        lights: Vec::new(),
        texture_names: vec!["t".into()],
        textures: vec![tex],
        clips: vec![Clip {
            name: "swing".into(),
            duration: 2.0,
            tracks: vec![Track {
                bone: 1,
                presence: presence::T,
                keys: Range { offset: 0, len: 2 },
            }],
        }],
        keys: vec![key([1.0, 0.0, 0.0], 0.0), key([1.0, 4.0, 0.0], 2.0)],
        bounds: Bounds {
            min: [0.0; 3],
            max: [2.0, 0.0, 0.0],
        },
        stance: None,
        footprint: None,
    }
}

#[test]
fn round_trip() {
    let m = sample_model();
    m.validate().unwrap();
    let bytes = m.to_bytes();
    assert_eq!(&bytes[..8], b"AEMODEL\0");
    let back = Model::from_bytes(&bytes).unwrap();
    assert_eq!(back, m);
    // Every blob range 16-aligned.
    let header_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    assert_eq!(header_len % 16, 0);
}

/// A model leaves its textures to the one it shares them with, also through a
/// file, and gets them back; one that is nowhere is an error.
#[test]
fn borrowed_textures_are_fetched() {
    let whole = sample_model();
    let mut wreck = whole.clone();
    assert_eq!(wreck.borrow_textures(&whole, "models/a.aemodel"), 1);
    assert!(wreck.textures[0].is_empty());
    let mut read = Model::from_bytes(&wreck.to_bytes()).unwrap();
    // A wreck of the wreck: the texture stays where it is.
    assert_eq!(read.borrow_textures(&wreck, "models/b.aemodel"), 0);
    let mut asked = Vec::new();
    read.fetch_textures(|f| {
        asked.push(f.to_string());
        Ok(whole.to_bytes())
    })
    .unwrap();
    assert_eq!(
        (asked, &read.textures),
        (vec!["models/a.aemodel".to_string()], &whole.textures)
    );
    // From a file that does not have it either.
    assert!(wreck.fetch_textures(|_| Ok(wreck_bytes(&whole))).is_err());
}

/// Started at its second level, a model is what it was from there on.
#[test]
fn a_model_starts_at_a_coarser_level() {
    let whole = sample_model();
    let mut coarse = whole.clone();
    coarse.start_at(1);
    coarse.validate().unwrap();
    assert_eq!((coarse.levels(), coarse.vertices.len()), (whole.levels() - 1, 3));
    assert_eq!(coarse.level_indices(0, 0), whole.level_indices(1, 0));
}

fn wreck_bytes(m: &Model) -> Vec<u8> {
    let mut m = m.clone();
    m.borrow_textures(&m.clone(), "x");
    m.to_bytes()
}

#[test]
fn a_stance_sets_the_footprint_and_round_trips() {
    let mut m = sample_model();
    // At rest the box reaches 2 along x; standing, 0.5 along z.
    assert_eq!(m.footprint(), 2.0);
    let header = |b: &[u8]| String::from_utf8_lossy(&b[16..]).contains("stance");
    assert!(!header(&m.to_bytes()), "no stance, nothing written");
    m.stance = Some(Bounds {
        min: [-0.25, 0.0, -0.5],
        max: [0.25, 3.0, 0.5],
    });
    assert_eq!(m.footprint(), 0.5);
    let back = Model::from_bytes(&m.to_bytes()).unwrap();
    assert_eq!(back, m);
}

#[test]
fn a_given_footprint_overrides_the_boxes_and_round_trips() {
    let mut m = sample_model();
    let header = |b: &[u8]| String::from_utf8_lossy(&b[16..]).contains("footprint");
    assert!(!header(&m.to_bytes()), "no footprint given, nothing written");
    m.stance = Some(Bounds {
        min: [-0.25, 0.0, -0.5],
        max: [0.25, 3.0, 0.5],
    });
    m.footprint = Some(0.3);
    assert_eq!(m.footprint(), 0.3);
    let bytes = m.to_bytes();
    assert!(header(&bytes));
    assert_eq!(Model::from_bytes(&bytes).unwrap(), m);
}

#[test]
fn refuses_other_versions_and_bad_references() {
    let m = sample_model();
    let mut bytes = m.to_bytes();
    bytes[8] = 99;
    assert!(
        Model::from_bytes(&bytes)
            .unwrap_err()
            .to_string()
            .contains("version 99")
    );
    let mut bad = sample_model();
    bad.vertices[1].joints[0] = 7;
    assert!(bad.validate().is_err());
    let mut bad = sample_model();
    bad.bones[1].parent = Some(1);
    assert!(bad.validate().is_err());
    // Levels: one range per primitive, in bounds, triangles, errors that
    // do not shrink.
    let mut bad = sample_model();
    bad.lods[0].primitives.push(LodPrimitive::default());
    assert!(bad.validate().is_err());
    let mut bad = sample_model();
    bad.lods[0].primitives[0].index_count = 6;
    assert!(bad.validate().is_err());
    let mut bad = sample_model();
    bad.lods[0].primitives[0].index_count = 2;
    assert!(bad.validate().is_err());
    let mut bad = sample_model();
    bad.lods[0].primitives[0].vertex_count = 2;
    assert!(bad.validate().is_err());
    let mut bad = sample_model();
    bad.lods.push(Lod {
        error: 0.1,
        ..bad.lods[0].clone()
    });
    assert!(bad.validate().is_err());
}

#[test]
fn ktx_round_trip_and_the_reference_reader() {
    for format in [ktx::Format::RGBA8_UNORM, ktx::Format::RGBA8_SRGB, ktx::Format::BC7_SRGB] {
        for zstd in [false, true] {
            let (w, h) = (5u32, 3u32);
            let levels: Vec<Vec<u8>> = (0..3)
                .map(|l| {
                    (0..format.level_bytes((w >> l).max(1), (h >> l).max(1)).unwrap())
                        .map(|i| (i * 7 + l * 13) as u8)
                        .collect()
                })
                .collect();
            let image = ktx::Image {
                format,
                width: w,
                height: h,
                levels,
            };
            let bytes = ktx::write(&image, zstd).unwrap();
            let back = ktx::read(&bytes).unwrap();
            assert_eq!(back, image, "{format:?} zstd {zstd}");
            let r = ktx2::Reader::new(&bytes[..]).unwrap();
            let dfd = r.basic_dfd().expect("a basic DFD");
            assert_eq!(
                dfd.transfer_function == Some(ktx2::TransferFunction::SRGB),
                format.is_srgb()
            );
            assert_eq!(r.header().format.map(|f| f.value()), Some(format.0));
        }
    }
    // A level of the wrong size is refused.
    let bad = ktx::Image {
        format: ktx::Format::RGBA8_UNORM,
        width: 2,
        height: 2,
        levels: vec![vec![0; 15]],
    };
    assert!(ktx::write(&bad, false).is_err());
}

#[test]
fn pose_and_clip() {
    let m = sample_model();
    // Rest: every joint's palette matrix is the identity (bind = rest).
    for p in rest_palette(&m) {
        assert!(p.abs_diff_eq(Mat4::IDENTITY, 1e-6));
    }
    let mut pose = Pose::rest(&m);
    pose.sample(&m, 0, 1.0);
    // Half way from (1, 0, 0) to (1, 4, 0).
    assert!(pose.translation[1].abs_diff_eq(Vec3::new(1.0, 2.0, 0.0), 1e-6));
    let pal = palette(&m, &globals(&m, &pose.locals(&m)));
    assert!(
        pal[1]
            .transform_point3(Vec3::new(1.0, 0.0, 0.0))
            .abs_diff_eq(Vec3::new(1.0, 2.0, 0.0), 1e-6)
    );
    // Held outside the keys.
    pose.sample(&m, 0, 9.0);
    assert!(pose.translation[1].abs_diff_eq(Vec3::new(1.0, 4.0, 0.0), 1e-6));
}

#[test]
fn rotation_tracks_slerp_and_hold() {
    let mut m = sample_model();
    // A quarter turn about +Y over 1 s, the second key stored negated (the
    // same rotation, the cook's hemisphere fix undone): half way is an
    // eighth, the short way.
    let q = -Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
    let mut k1 = key([1.0, 0.0, 0.0], 1.0);
    k1.rotation = q.to_array();
    m.keys = vec![key([1.0, 0.0, 0.0], 0.0), k1];
    m.clips[0].duration = 1.0;
    m.clips[0].tracks[0].presence = presence::R;
    m.validate().unwrap();
    let mut pose = Pose::rest(&m);
    pose.sample(&m, 0, 0.5);
    assert!(
        pose.rotation[1].abs_diff_eq(Quat::from_rotation_y(std::f32::consts::FRAC_PI_4), 1e-5),
        "{}",
        pose.rotation[1]
    );
    // Only the present channel: the translation stays at rest.
    assert!(pose.translation[1].abs_diff_eq(Vec3::new(1.0, 0.0, 0.0), 1e-6));
    // Held at the ends.
    let before = sample_keys(&m.keys, -1.0);
    assert_eq!(before.rotation, [0.0, 0.0, 0.0, 1.0]);
    let after = sample_keys(&m.keys, 5.0);
    assert_eq!(after.rotation, q.to_array());
}

#[test]
fn animation_reach() {
    // The arm's tip (2, 0, 0) is carried up to (2, 4, 0) at the clip's end.
    let m = sample_model();
    let r = animated_radius(&m, Vec3::ZERO);
    assert!((r - 20f32.sqrt()).abs() < 0.01, "{r}");
    let mut still = sample_model();
    still.clips.clear();
    assert_eq!(animated_radius(&still, Vec3::ZERO), 0.0);
}

#[test]
fn gltf_axes() {
    // glTF's front (+Z) is the engine's forward (+X); glTF's +X (the
    // model's left) the engine's -Z (left, +Z being right).
    assert!((GLTF_TO_ENGINE * Vec3::Z).abs_diff_eq(Vec3::X, 1e-6));
    assert!((GLTF_TO_ENGINE * Vec3::X).abs_diff_eq(-Vec3::Z, 1e-6));
    assert!((GLTF_TO_ENGINE * Vec3::Y).abs_diff_eq(Vec3::Y, 1e-6));
}

/// Extents `footprint` would make a NaN of (an abort) are a load error.
#[test]
fn a_box_without_extents_is_refused() {
    let mut m = sample_model();
    (m.bounds.min[1], m.bounds.max[1]) = (f32::INFINITY, f32::INFINITY);
    assert!(m.validate().is_err());
}

#[test]
fn uv_transform_matrix() {
    // KHR_texture_transform's own example order: T * R * S.
    let t = UvTransform {
        offset: [0.5, 0.25],
        rotation: 0.4,
        scale: [2.0, 3.0],
    };
    let m = t.matrix();
    let uv = [0.3f32, 0.7];
    let got = [
        m[0][0] * uv[0] + m[1][0] * uv[1] + m[2][0],
        m[0][1] * uv[0] + m[1][1] * uv[1] + m[2][1],
    ];
    let (s, c) = 0.4f32.sin_cos();
    let (x, y) = (uv[0] * 2.0, uv[1] * 3.0);
    // The extension's rotation matrix: [c s; -s c].
    let want = [c * x + s * y + 0.5, -s * x + c * y + 0.25];
    assert!(
        (got[0] - want[0]).abs() < 1e-6 && (got[1] - want[1]).abs() < 1e-6,
        "{got:?} {want:?}"
    );
}

#[test]
fn merge_by_material_and_layout() {
    let mut m = sample_model();
    let mut skinned = m.vertices[0];
    skinned.joints = [0, 1, 0, 0];
    skinned.weights = [30000, 35535, 0, 0];
    let piece = |x: f32, joint: u16| Vertex {
        position: [x, 1.0, 0.0],
        joints: [joint, 0, 0, 0],
        weights: [65535, 0, 0, 0],
        ..m.vertices[0]
    };
    // Primitive 0 (rigid, joint 0..1), a second rigid piece on joint 1 with
    // the same material, and a skinned triangle with it too.
    m.vertices
        .extend([piece(0.0, 1), piece(1.0, 1), piece(2.0, 1), skinned, skinned, skinned]);
    m.indices.extend([2, 1, 0, 0, 1, 2]);
    m.primitives.push(Primitive {
        material: 0,
        layout: Layout::Skinned,
        first_vertex: 3,
        vertex_count: 3,
        first_index: 3,
        index_count: 3,
    });
    m.primitives.push(Primitive {
        material: 0,
        layout: Layout::Skinned,
        first_vertex: 6,
        vertex_count: 3,
        first_index: 6,
        index_count: 3,
    });
    // Level 1 covers the new primitives too; merging drops it.
    for first in [3, 6] {
        m.lods[0].primitives.push(LodPrimitive {
            first_vertex: first,
            vertex_count: 3,
            first_index: first,
            index_count: 3,
        });
    }
    m.validate().unwrap();
    let before: Vec<[f32; 3]> = m
        .primitives
        .iter()
        .flat_map(|p| {
            m.indices[p.first_index as usize..(p.first_index + p.index_count) as usize]
                .iter()
                .map(|&i| m.vertices[(p.first_vertex + i) as usize].position)
        })
        .collect();
    m.merge_primitives();
    m.validate().unwrap();
    assert!(m.lods.is_empty());
    assert_eq!(
        m.primitives
            .iter()
            .map(|p| (p.layout, p.vertex_count, p.index_count))
            .collect::<Vec<_>>(),
        [(Layout::Rigid, 6, 6), (Layout::Skinned, 3, 3)]
    );
    // The same triangles, in the same order.
    let after: Vec<[f32; 3]> = m
        .primitives
        .iter()
        .flat_map(|p| {
            m.indices[p.first_index as usize..(p.first_index + p.index_count) as usize]
                .iter()
                .map(|&i| m.vertices[(p.first_vertex + i) as usize].position)
        })
        .collect();
    assert_eq!(before, after);
    let rigid = m.gpu_block(&m.primitives[0]).unwrap();
    let st = rigid.streams;
    assert_eq!(st.weights, gpu::NONE, "a rigid primitive has no weights");
    assert_eq!(st.vertex(&rigid.words, 3).joints[0], 1, "the piece's joint");
    assert_eq!(
        st.vertex(&rigid.words, 4).position[0],
        1.0,
        "position x of the second piece's second vertex"
    );
    // Two rigid joints a word: 6 vertices, 3 words, the last stream (the
    // block padded to 16 bytes).
    assert_eq!(rigid.words.len() as u32, st.joints + 4);
    let skin = m.gpu_block(&m.primitives[1]).unwrap();
    let v = skin.streams.vertex(&skin.words, 0);
    assert_eq!(v.joints, [0, 1, 0, 0]);
    assert_eq!(
        v.weights,
        [117 * 257, 138 * 257, 0, 0],
        "30000 and 35535 of 65535 as 255ths"
    );
    // A rigid primitive with a blended vertex is refused.
    m.primitives[0].layout = Layout::Rigid;
    m.primitives[1].layout = Layout::Rigid;
    assert!(m.validate().is_err());
}

/// A primitive over `positions` (one vertex each, or split along a seam
/// when listed twice) and `indices`, in a material double-sided or not.
fn faces_model(positions: &[[f32; 3]], indices: &[u32], double_sided: bool) -> Model {
    let mut m = sample_model();
    m.vertices = positions
        .iter()
        .map(|&position| Vertex {
            position,
            ..m.vertices[0]
        })
        .collect();
    m.indices = indices.to_vec();
    m.primitives[0].vertex_count = positions.len() as u32;
    m.primitives[0].index_count = indices.len() as u32;
    m.lods.clear();
    m.materials[0].double_sided = double_sided;
    m
}

#[test]
fn back_faces_split_open_pieces_off() {
    let tet = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    // Outward-wound faces of the tetrahedron.
    let faces = [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3];
    let ([culled, two], sides) = faces_model(&tet, &faces, true).sided_indices(0, 0);
    assert_eq!((culled, two), (faces.to_vec(), vec![]), "a closed surface is culled");
    assert_eq!((sides.pieces, sides.open_pieces, sides.open_triangles), (1, 0, 0));

    // A seam (vertex 4 at vertex 0's position, -0.0 against 0.0) does not
    // open it.
    let mut seamed = tet.to_vec();
    seamed.push([-0.0, 0.0, 0.0]);
    let split = [0, 2, 1, 4, 1, 3, 0, 3, 2, 1, 2, 3];
    let ([culled, two], sides) = faces_model(&seamed, &split, true).sided_indices(0, 0);
    assert_eq!((culled.len(), two.len(), sides.open_pieces), (12, 0, 0));

    // A flipped face opens it: every triangle is two-sided.
    let flipped = [0, 1, 2, 0, 1, 3, 0, 3, 2, 1, 2, 3];
    let ([culled, two], sides) = faces_model(&tet, &flipped, true).sided_indices(0, 0);
    assert_eq!(
        (culled.len(), two, sides.open_pieces, sides.open_triangles),
        (0, flipped.to_vec(), 1, 4)
    );

    // The tetrahedron and a separate sheet of two triangles: the sheet
    // alone is two-sided.
    let mut both = tet.to_vec();
    both.extend([[5.0, 0.0, 0.0], [6.0, 0.0, 0.0], [5.0, 1.0, 0.0], [6.0, 1.0, 0.0]]);
    let mut indices = faces.to_vec();
    indices.extend([4, 5, 6, 5, 7, 6]);
    let ([culled, two], sides) = faces_model(&both, &indices, true).sided_indices(0, 0);
    assert_eq!((culled, two), (faces.to_vec(), vec![4, 5, 6, 5, 7, 6]));
    assert_eq!((sides.pieces, sides.open_pieces, sides.open_triangles), (2, 1, 2));
    assert!(sides.two_sided);

    // One-sided material: glTF culls its back faces, nothing is two-sided.
    let ([culled, two], sides) = faces_model(&both, &indices, false).sided_indices(0, 0);
    assert_eq!((culled, two), (indices.clone(), vec![]));
    assert_eq!((sides.open_triangles, sides.two_sided), (2, false));

    // A degenerate triangle neither opens a piece nor is two-sided.
    let mut degenerate = faces.to_vec();
    degenerate.extend([0, 0, 1]);
    let ([culled, two], sides) = faces_model(&tet, &degenerate, true).sided_indices(0, 0);
    assert_eq!((culled.len(), two.len(), sides.open_pieces), (15, 0, 0));
}
