//! Poses: the bones' local transforms, from the rest pose or a clip, to
//! model-space bone matrices and the skinning palette. A CPU reference for
//! tests and tools; the renderer poses on the GPU, and the sim never
//! samples clips (docs/animation.md).

use crate::{Key, Model, Vertex, presence};
use glam::{Mat4, Quat, Vec3};

/// Local transforms of every bone. A bone a clip touched is composed from
/// its TRS; any other keeps its rest matrix (which may not be a TRS).
#[derive(Clone, Debug, PartialEq)]
pub struct Pose {
    pub translation: Vec<Vec3>,
    pub rotation: Vec<Quat>,
    pub scale: Vec<Vec3>,
    pub animated: Vec<bool>,
}

impl Pose {
    pub fn rest(model: &Model) -> Pose {
        Pose {
            translation: model.bones.iter().map(|b| Vec3::from(b.translation)).collect(),
            rotation: model.bones.iter().map(|b| Quat::from_array(b.rotation)).collect(),
            scale: model.bones.iter().map(|b| Vec3::from(b.scale)).collect(),
            animated: vec![false; model.bones.len()],
        }
    }

    /// Clip `clip` at `time` seconds (held at its first and last keys
    /// outside them; the caller wraps for a loop) over this pose: each
    /// track's present channels.
    pub fn sample(&mut self, model: &Model, clip: usize, time: f32) {
        for t in &model.clips[clip].tracks {
            let k = sample_keys(model.track_keys(t), time);
            let b = t.bone as usize;
            if t.presence & presence::T != 0 {
                self.translation[b] = Vec3::from(k.position);
            }
            if t.presence & presence::R != 0 {
                self.rotation[b] = Quat::from_array(k.rotation);
            }
            if t.presence & presence::S != 0 {
                self.scale[b] = Vec3::from(k.scale);
            }
            self.animated[b] = true;
        }
    }

    /// Local matrices.
    pub fn locals(&self, model: &Model) -> Vec<Mat4> {
        (0..model.bones.len())
            .map(|b| {
                if self.animated[b] {
                    Mat4::from_scale_rotation_translation(self.scale[b], self.rotation[b], self.translation[b])
                } else {
                    Mat4::from_cols_array(&model.bones[b].rest)
                }
            })
            .collect()
    }
}

/// Model-space bone matrices from local ones (parents come first).
pub fn globals(model: &Model, locals: &[Mat4]) -> Vec<Mat4> {
    let mut g: Vec<Mat4> = Vec::with_capacity(locals.len());
    for (b, bone) in model.bones.iter().enumerate() {
        let m = match bone.parent {
            Some(p) => g[p as usize] * locals[b],
            None => locals[b],
        };
        g.push(m);
    }
    g
}

/// The skinning palette: per joint, its bone's matrix times its inverse
/// bind matrix.
pub fn palette(model: &Model, globals: &[Mat4]) -> Vec<Mat4> {
    model
        .joints
        .iter()
        .map(|j| globals[j.bone as usize] * Mat4::from_cols_array(&j.inverse_bind))
        .collect()
}

/// The rest pose's palette.
pub fn rest_palette(model: &Model) -> Vec<Mat4> {
    let pose = Pose::rest(model);
    palette(model, &globals(model, &pose.locals(model)))
}

/// A track's keys at `time` seconds: held before the first key and after
/// the last, else the two keys around it blended (lerp, and slerp for the
/// rotation). Its `time` is `time` clamped to the keys.
pub fn sample_keys(keys: &[Key], time: f32) -> Key {
    let last = keys.len() - 1;
    if time <= keys[0].time || last == 0 {
        return keys[0];
    }
    if time >= keys[last].time {
        return keys[last];
    }
    // keys[k].time <= time < keys[k + 1].time
    let k = keys.partition_point(|x| x.time <= time) - 1;
    let (a, b) = (keys[k], keys[k + 1]);
    let s = (time - a.time) / (b.time - a.time);
    let r = Quat::from_array(a.rotation)
        .normalize()
        .slerp(Quat::from_array(b.rotation).normalize(), s);
    Key {
        position: Vec3::from(a.position).lerp(Vec3::from(b.position), s).to_array(),
        time,
        rotation: r.to_array(),
        scale: Vec3::from(a.scale).lerp(Vec3::from(b.scale), s).to_array(),
        flags: 0,
    }
}

/// Every key time of `clip`, over all its tracks, ascending and distinct.
pub fn key_times(model: &Model, clip: usize) -> Vec<f32> {
    let mut times: Vec<f32> = model.clips[clip]
        .tracks
        .iter()
        .flat_map(|t| model.track_keys(t).iter().map(|k| k.time))
        .collect();
    times.sort_by(f32::total_cmp);
    times.dedup();
    times
}

/// Vertex `v`'s position skinned by `palette`.
pub fn skin(v: &Vertex, palette: &[Mat4]) -> Vec3 {
    let m = (0..4).fold(Mat4::ZERO, |m, k| {
        m + palette[v.joints[k] as usize] * (v.weights[k] as f32 / 65535.0)
    });
    m.transform_point3(Vec3::from(v.position))
}

/// The box of the vertices in clip `clip`'s first frame (over the rest
/// pose).
pub fn clip_bounds(model: &Model, clip: usize) -> crate::Bounds {
    let mut pose = Pose::rest(model);
    pose.sample(model, clip, f32::NEG_INFINITY);
    let palette = palette(model, &globals(model, &pose.locals(model)));
    let (mut min, mut max) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
    for v in &model.vertices {
        let p = skin(v, &palette);
        (min, max) = (min.min(p), max.max(p));
    }
    crate::Bounds {
        min: min.to_array(),
        max: max.to_array(),
    }
}

/// The largest distance from `centre` of a vertex at any key time of any
/// clip (0 without clips): how far animation reaches.
pub fn animated_radius(model: &Model, centre: Vec3) -> f32 {
    let mut radius = 0.0f32;
    for clip in 0..model.clips.len() {
        for time in key_times(model, clip) {
            let mut pose = Pose::rest(model);
            pose.sample(model, clip, time);
            let palette = palette(model, &globals(model, &pose.locals(model)));
            for v in &model.vertices {
                radius = radius.max((skin(v, &palette) - centre).length());
            }
        }
    }
    radius
}
