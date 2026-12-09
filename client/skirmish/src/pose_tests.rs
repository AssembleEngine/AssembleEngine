//! The pose's CPU reference (`pose.rs`) against independent truth on the
//! Fox: the clip table holds the model's keys, a full-weight layer at a
//! key's time poses its bone at that key, a custom bone's 3x3 is the sim's
//! synced chain (`ae_sdk::anim` math over `BoneAnim::local`), a fade's ends
//! are the clips' pose and the custom one, and the channels' distances are
//! `Segment::distance`'s.

use crate::feed;
use crate::pose::{self, Cell, Frame, ModelPose, Rows};
use ae_model::Model;
use ae_sdk::anim::math::{self, Affine};
use ae_sdk::anim::{BoneAnim, Rest, Segment, segment_kind};

const FS: f32 = 1.0 / 30.0;

fn fox() -> Model {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../games/skirmish/content/models/fox.aemodel"
    );
    Model::from_bytes(&std::fs::read(path).expect("fox.aemodel")).expect("a model")
}

/// The clip table of one class posed with `m`, through the model API's
/// encoding (what the engine's `ae_model` imports answer).
fn clips(m: &Model) -> Vec<u32> {
    let mut query = |op: u32, _model: u64, args: &[u32], cap: usize| -> Option<Vec<u32>> {
        let op = match op {
            pose::op::INFO => ae_model::api::Op::Info,
            pose::op::CLIP => ae_model::api::Op::Clip,
            pose::op::BONE => ae_model::api::Op::Bone,
            _ => ae_model::api::Op::Track,
        };
        let input: Vec<u8> = [7u32, 0].iter().chain(args).flat_map(|w| w.to_le_bytes()).collect();
        let mut out = vec![0u8; 4 * cap];
        let n = ae_model::api::query(m, op, &input, &mut out).ok()?;
        Some(
            out[..n]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .collect(),
        )
    };
    pose::pack_clips(&[7], &mut query)
}

/// The engine's bone and joint table (`ae_render::models::animation`).
fn engine_table(m: &Model) -> (Vec<[f32; 4]>, ModelPose) {
    let mut t = Vec::new();
    let word = f32::from_bits;
    let mut depth: Vec<u32> = Vec::new();
    for b in &m.bones {
        let r = ae_model::api::affine_rows(&b.rest);
        let d = b.parent.map_or(0, |p| depth[p as usize] + 1);
        depth.push(d);
        t.extend([
            [r[0], r[1], r[2], r[3]],
            [r[4], r[5], r[6], r[7]],
            [r[8], r[9], r[10], r[11]],
            [word(b.parent.unwrap_or(u32::MAX)), word(d), 0.0, 0.0],
        ]);
    }
    let first_joint = t.len() as u32;
    for j in &m.joints {
        let r = ae_model::api::affine_rows(&j.inverse_bind);
        t.extend([
            [r[0], r[1], r[2], r[3]],
            [r[4], r[5], r[6], r[7]],
            [r[8], r[9], r[10], r[11]],
            [word(j.bone), 0.0, 0.0, 0.0],
        ]);
    }
    let pose = ModelPose {
        first_bone: 0,
        bones: m.bones.len() as u32,
        first_joint,
        joints: m.joints.len() as u32,
    };
    (t, pose)
}

/// A unit's slot (at cell 0) playing `clip` (from 1) at `start_at`, held,
/// weight 1; `custom`: bone `b` takes record 0. The pool follows the slot.
fn table(m: &Model, clip: u16, start_at: f32, custom: Option<(usize, &BoneAnim)>) -> (Vec<Cell>, u32) {
    let size = pose::slot_cells(m.bones.len() as u32);
    let mut t = vec![[0u32; 4]; size];
    t[..2].copy_from_slice(&pose::layer_cells(0, 0, start_at, 0.0, [1.0, 1.0, 0.0], clip, 0, 0));
    for cell in &mut t[pose::LAYERS * pose::LAYER_CELLS..] {
        *cell = [0xffff_ffff; 4];
    }
    if let Some((b, a)) = custom {
        let cell = &mut t[pose::LAYERS * pose::LAYER_CELLS + b / 8][(b % 8) / 2];
        *cell &= !(0xffff << (16 * (b % 2)));
        t.extend(feed::record_cells(a, FS));
    }
    (t, size as u32)
}

fn frame(now: u32, pool: u32) -> Frame {
    Frame {
        now,
        frac: 0.0,
        frame_seconds: FS,
        pool,
    }
}

fn rest_of(m: &Model, b: usize) -> Rest {
    let bone = &m.bones[b];
    Rest {
        parent: bone.parent.unwrap_or(u32::MAX),
        translation: bone.translation,
        rotation: bone.rotation,
        scale: bone.scale,
    }
}

fn near(a: &[f32], b: &[f32], tol: f32) -> bool {
    a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tol * (1.0 + y.abs()))
}

fn to_affine(r: &Rows) -> Affine {
    *r
}

#[test]
fn a_full_layer_at_the_clips_start_poses_its_first_keys() {
    let m = fox();
    let clips = clips(&m);
    let (anim, mp) = engine_table(&m);
    let walk = m.clip("Walk").expect("Walk");
    let (t, pool) = table(&m, walk as u16 + 1, 0.0, None);
    let (g, palette) = pose::reference(&clips, &anim, &t, mp, clips[0], 0, &frame(100, pool));
    assert_eq!(palette.len(), m.joints.len());
    // Each bone: its track's first key (the channels it has), else rest,
    // under its parent.
    let mut want: Vec<Affine> = Vec::new();
    for (b, bone) in m.bones.iter().enumerate() {
        let (mut tr, mut r, mut s) = (bone.translation, bone.rotation, bone.scale);
        if let Some(track) = m.track(walk, b as u32) {
            let k = m.track_keys(track)[0];
            let p = track.presence;
            if p & ae_model::presence::T != 0 {
                tr = k.position;
            }
            if p & ae_model::presence::R != 0 {
                r = k.rotation;
            }
            if p & ae_model::presence::S != 0 {
                s = k.scale;
            }
        }
        let local = math::trs(tr, r, s);
        let global = match bone.parent {
            Some(p) => math::mul(&want[p as usize], &local),
            None => local,
        };
        want.push(global);
    }
    for (b, (got, want)) in g.iter().zip(&want).enumerate() {
        assert!(near(got, want, 1e-4), "bone {b}: {got:?} vs {want:?}");
    }
}

#[test]
fn a_track_between_keys_lerps_them() {
    let m = fox();
    let clips = clips(&m);
    let base = clips[0] as usize;
    let walk = m.clip("Walk").unwrap();
    let bones = m.bones.len();
    let (b, track) = (0..bones)
        .find_map(|b| m.track(walk, b as u32).filter(|t| t.keys.len > 2).map(|t| (b, t)))
        .expect("a track with keys");
    let keys = m.track_keys(track);
    let nclips = m.clips.len();
    let dir = base + 4 + 12 * bones + nclips.next_multiple_of(4);
    let e = dir + 2 * (walk * bones + b);
    let (at, n) = (clips[e] as usize, (clips[e + 1] & 0xff_ffff) as usize);
    assert_eq!(n, keys.len());
    let t = 0.25 * keys[1].time + 0.75 * keys[2].time;
    let got = pose::sample(&clips, at, n, t);
    let s = 0.75;
    for k in 0..3 {
        let want = keys[1].position[k] + (keys[2].position[k] - keys[1].position[k]) * s;
        assert!((got.t[k] - want).abs() < 1e-4, "position {k}");
    }
    let want = pose::nlerp(keys[1].rotation, keys[2].rotation, s);
    assert!(near(&got.r, &want, 1e-5));
}

/// A turn of `bone` about +y by 1 rad from its rest, a fade `w_from` to
/// 1 over a second from frame `fade_anchor`.
fn turn(m: &Model, bone: usize, w_from: f32, fade_anchor: u64) -> BoneAnim {
    BoneAnim {
        rotation: Segment {
            anchor: 0,
            start: m.bones[bone].rotation,
            dir: [0.0, 1.0, 0.0],
            length: 1.0,
            top: 2.0,
            kind: segment_kind::TURN,
            ..Segment::default()
        },
        fade_anchor,
        w_from,
        w_to: 1.0,
        fade: 1.0,
        ..BoneAnim::default()
    }
}

#[test]
fn a_custom_bone_takes_the_synced_chain_and_fades_from_the_clips() {
    let m = fox();
    let clips = clips(&m);
    let (anim, mp) = engine_table(&m);
    let walk = m.clip("Walk").unwrap() as u16 + 1;
    let head = m.bone("b_Head_05").expect("the head");
    let now = 100u32;
    // The clips alone.
    let (t, pool) = table(&m, walk, 0.3, None);
    let (clip_g, _) = pose::reference(&clips, &anim, &t, mp, clips[0], 0, &frame(now, pool));
    // Faded in (a second ago): the synced chain's 3x3.
    let a = turn(&m, head, 0.0, (now - 30) as u64);
    let (t, pool) = table(&m, walk, 0.3, Some((head, &a)));
    let (g, _) = pose::reference(&clips, &anim, &t, mp, clips[0], 0, &frame(now, pool));
    let (tr, q, s) = a.local(&rest_of(&m, head), now as u64, false, FS);
    let mut synced = math::trs(tr, q, s);
    let mut p = m.bones[head].parent;
    while let Some(up) = p {
        let rest = ae_model::api::affine_rows(&m.bones[up as usize].rest);
        synced = math::mul(&rest, &synced);
        p = m.bones[up as usize].parent;
    }
    let got = to_affine(&g[head]);
    assert!(
        near(&math::mat3(&got), &math::mat3(&synced), 1e-4),
        "the head's 3x3 is the sim's: {got:?} vs {synced:?}"
    );
    let parent = m.bones[head].parent.unwrap() as usize;
    let want_t = math::point(&g[parent], tr);
    assert!(
        near(&[got[3], got[7], got[11]], &want_t, 1e-4),
        "its translation under its drawn parent"
    );
    // The other bones keep the clips' pose (the head's children follow it).
    assert!(near(&g[parent], &clip_g[parent], 1e-6));
    // Fading in from now: the clips' pose.
    let a = turn(&m, head, 0.0, now as u64);
    let (t, pool) = table(&m, walk, 0.3, Some((head, &a)));
    let (g0, _) = pose::reference(&clips, &anim, &t, mp, clips[0], 0, &frame(now, pool));
    assert!(near(&g0[head], &clip_g[head], 1e-6), "weight 0: the clips' pose");
    // Half way: between the two.
    let a = turn(&m, head, 0.0, (now - 15) as u64);
    let (t, pool) = table(&m, walk, 0.3, Some((head, &a)));
    let (gh, _) = pose::reference(&clips, &anim, &t, mp, clips[0], 0, &frame(now, pool));
    let angle = |a: &Rows, b: &Rows| {
        let (qa, _) = pose::rotation_and_lengths(a);
        let (qb, _) = pose::rotation_and_lengths(b);
        let d = qa.iter().zip(qb).map(|(x, y)| x * y).sum::<f32>().abs().min(1.0);
        2.0 * d.acos()
    };
    let (whole, half) = (angle(&clip_g[head], &got), angle(&clip_g[head], &gh[head]));
    assert!(
        (half - 0.5 * whole).abs() < 0.02 * whole.max(1e-3),
        "half the fade turns half way: {half} of {whole}"
    );
}

#[test]
fn channels_move_as_the_sim_sees_them() {
    let segments = [
        // A turn with both ramps.
        Segment {
            anchor: 10,
            start: [0.0, 0.0, 0.0, 1.0],
            dir: [0.0, 1.0, 0.0],
            length: 2.0,
            v0: 0.5,
            top: 3.0,
            accel: 2.0,
            decel: 4.0,
            kind: segment_kind::TURN,
            ..Segment::default()
        },
        // Instant ramps.
        Segment {
            anchor: 10,
            length: 1.0,
            top: 2.0,
            kind: segment_kind::MOVE,
            ..Segment::default()
        },
        // A spin.
        Segment {
            anchor: 10,
            length: f32::INFINITY,
            top: 5.0,
            accel: 1.5,
            kind: segment_kind::SPIN,
            ..Segment::default()
        },
    ];
    for s in &segments {
        let cells = feed::channel(s, FS).cells(false);
        for now in [5u32, 10, 11, 17, 25, 40, 70, 400] {
            for frac in [0.0, 0.5] {
                let got = pose::distance(
                    &cells,
                    &Frame {
                        now,
                        frac,
                        frame_seconds: FS,
                        pool: 0,
                    },
                );
                let want = s.distance(now as u64, frac, FS).0;
                assert!((got - want).abs() < 1e-4, "{s:?} at {now}+{frac}: {got} vs {want}");
            }
        }
    }
}
