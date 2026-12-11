//! The game's animation systems' bodies: [`apply`] folds the tick's
//! [`AnimCmd`]s into units' [`Layers`] and their custom bones, and [`reap`]
//! despawns released bones whose fade has ended.

use super::math::{self, Quat, Vec3};
use super::motion::{frame_after, weight};
use super::*;
use crate::script::{Callins, callin};
use crate::{Run, Spawn, add, despawn};

/// Apply the tick's animation commands to the system's units, each unit's
/// in merge order (the later command wins). Run it as
///
/// ```ignore
/// #[system(write(Layers, Callins), get(BoneId, BoneAnim), reads_events(AnimCmd))]
/// fn anim(run: &Run) {
///     ae_sdk::anim::apply(run);
/// }
/// ```
///
/// after every system that emits them (a command emitted later is applied
/// the next tick, anchored at the frame it was issued). New custom bones
/// spawn as children of their unit; a command that replaces or cancels a
/// record a script waits for posts `callin::ANIM_FINISHED` to the unit.
pub fn apply(run: &Run) {
    let cmds = run.events::<AnimCmd>();
    if cmds.is_empty() || run.is_empty() {
        return;
    }
    let ids = run.entities();
    let layers = run.write::<Layers>();
    let posts = run.write::<Callins>();
    let mut rows: Vec<(u64, u32)> = ids.iter().enumerate().map(|(i, e)| (e.0, i as u32)).collect();
    rows.sort_unstable();
    let mut mine: Vec<(u32, u32)> = Vec::new();
    for (k, c) in cmds.iter().enumerate() {
        if let Ok(p) = rows.binary_search_by_key(&c.unit.0, |r| r.0) {
            mine.push((rows[p].1, k as u32));
        }
    }
    mine.sort_unstable();
    let fs = frame_seconds();
    // One unit's entries at a time: the buffer passes from unit to unit.
    let mut entries = Vec::new();
    for group in mine.chunk_by(|a, b| a.0 == b.0) {
        let row = group[0].0 as usize;
        entries.clear();
        let mut u = UnitState {
            unit: ids[row],
            model: layers[row].model,
            bones: None,
            entries,
            finished: false,
            fs,
        };
        for &(_, k) in group {
            u.command(&cmds[k as usize], &mut layers[row]);
        }
        u.flush();
        if u.finished {
            posts[row].post(callin::ANIM_FINISHED);
        }
        entries = u.entries;
    }
}

/// Despawn released bones whose fade-out has ended. Run it as
///
/// ```ignore
/// #[system(read(BoneAnim))]
/// fn bones(run: &Run) {
///     ae_sdk::anim::reap(run);
/// }
/// ```
pub fn reap(run: &Run) {
    let (anims, ids) = (run.read::<BoneAnim>(), run.entities());
    let (now, fs) = (run.tick(), frame_seconds());
    for i in run.rows() {
        let a = &anims[i];
        if a.is_released() && now >= frame_after(a.fade_anchor, a.fade, fs) {
            despawn(ids[i]);
        }
    }
}

/// A custom bone as the unit's commands leave it.
struct Entry {
    bone: u16,
    /// `None`: spawned at the flush.
    entity: Option<Entity>,
    anim: BoneAnim,
    rest: Rest,
    dirty: bool,
    despawn: bool,
}

struct UnitState {
    unit: Entity,
    model: u64,
    bones: Option<Rc<Bones>>,
    entries: Vec<Entry>,
    /// A waited record was replaced or cancelled.
    finished: bool,
    fs: f32,
}

/// The flags of a record replacing `old`: superseded if `old` was waited
/// for, or still unread superseded.
fn replace_flags(old: u8, finished: &mut bool) -> u8 {
    let mut f = old & wait_flags::SUPERSEDED;
    if old & wait_flags::WAIT != 0 {
        f |= wait_flags::SUPERSEDED;
        *finished = true;
    }
    f
}

impl UnitState {
    /// The entry of `bone` for a command at `frame`: in this tick's, else
    /// the unit's custom bones, else (with `create`) a new one. `None` for
    /// no such bone. A released bone whose fade has ended by `frame` counts
    /// as gone: [`reap`] may despawn it this tick (it sees the bones as
    /// this system does, whatever the order), so a command taking the bone
    /// again spawns a new one.
    fn entry(&mut self, bone: u16, create: bool, frame: u64) -> Option<usize> {
        if let Some(i) = self.entries.iter().position(|e| e.bone == bone) {
            return Some(i);
        }
        let fs = self.fs;
        let bones = self.bones.get_or_insert_with(|| Bones::of(self.unit));
        let found = bones
            .find(bone)
            .map(|i| (bones.entity[i], bones.anim[i]))
            .filter(|(_, a)| !(a.is_released() && frame >= frame_after(a.fade_anchor, a.fade, fs)));
        if found.is_none() && !create {
            return None;
        }
        let rest = rest(self.model, bone)?;
        let (entity, anim) = match found {
            Some((e, a)) => (Some(e), a),
            None => (None, BoneAnim::default()),
        };
        self.entries.push(Entry {
            bone,
            entity,
            anim,
            rest,
            dirty: false,
            despawn: false,
        });
        Some(self.entries.len() - 1)
    }

    /// The bone's weight brought to 1 for a command at `frame`: a new or
    /// released bone fades in over `fade` seconds from where it is.
    fn take(&mut self, i: usize, frame: u64, fade: f32) {
        let fs = self.fs;
        let e = &mut self.entries[i];
        let new = e.entity.is_none() && !e.dirty;
        if new || e.anim.is_released() || e.despawn {
            let a = &mut e.anim;
            let w = if new || e.despawn {
                0.0
            } else {
                weight(a.w_from, a.w_to, a.fade_anchor, a.fade, frame, 0.0, fs)
            };
            a.flags &= !bone_flags::RELEASED;
            a.w_from = w;
            a.w_to = 1.0;
            a.fade = fade;
            a.fade_anchor = frame;
            e.despawn = false;
        }
        e.dirty = true;
    }

    /// The rest global's 3x3 part of the bone (`parent`: of its parent).
    fn rest_mat3(&self, bone: u16, parent: bool) -> Mat3 {
        let chain = chain(self.model, bone);
        let n = chain.len();
        let mut g = math::IDENTITY;
        let first = if parent { 1 } else { 0 };
        for k in (first..n).rev() {
            g = math::mul(&g, &chain[k].1);
        }
        math::mat3(&g)
    }

    /// An axis in the bone's own frame.
    fn axis(&self, bone: u16, c: &AnimCmd) -> Vec3 {
        let v = [c.v[0], c.v[1], c.v[2]];
        if c.flags & cmd_flags::BONE_AXIS != 0 {
            return math::norm(v);
        }
        math::norm(math::mat3_apply(&math::mat3_inverse(&self.rest_mat3(bone, false)), v))
    }

    fn command(&mut self, c: &AnimCmd, layers: &mut Layers) {
        let fs = self.fs;
        match c.op {
            op::PLAY => {
                let l = c.slot as usize;
                if l >= LAYERS {
                    return;
                }
                let old = layers.layer[l];
                let speed = c.v[1];
                let start_at = if c.flags & cmd_flags::START_AT != 0 {
                    c.v[0]
                } else if speed < 0.0 {
                    clip_duration(self.model, c.bone)
                } else {
                    0.0
                };
                let (w_from, w_seconds) = if c.v[3] > 0.0 { (0.0, c.v[3]) } else { (c.v[2], 0.0) };
                layers.layer[l] = Layer {
                    anchor: c.frame,
                    w_anchor: c.frame,
                    start_at,
                    speed,
                    w_from,
                    w_to: c.v[2],
                    w_seconds,
                    clip: c.bone,
                    reserved: 0,
                    mode: ((c.flags >> cmd_flags::MODE_SHIFT) & 3) as u8,
                    kind: if c.flags & cmd_flags::ADDITIVE != 0 {
                        kind::ADDITIVE
                    } else {
                        kind::BLEND
                    },
                    flags: replace_flags(old.flags, &mut self.finished),
                    pad: [0; 5],
                };
            }
            op::LAYER => {
                let Some(layer) = layers.layer.get_mut(c.slot as usize) else {
                    return;
                };
                if layer.clip == 0 {
                    return;
                }
                if c.flags & cmd_flags::SET_SPEED != 0 {
                    let d = clip_duration(self.model, layer.clip);
                    let t = layer.raw_time(c.frame, 0.0, fs);
                    // Wrapped, so the start stays a small number.
                    let t = if layer.mode == mode::ONCE {
                        t.clamp(0.0, d)
                    } else if d > 0.0 {
                        let p = if layer.mode == mode::PING_PONG { 2.0 * d } else { d };
                        t - p * crate::math::floor(t / p)
                    } else {
                        0.0
                    };
                    layer.start_at = t;
                    layer.anchor = c.frame;
                    layer.speed = c.v[1];
                }
                if c.flags & cmd_flags::SET_WEIGHT != 0 {
                    layer.w_from = layer.weight_at(c.frame, 0.0, fs);
                    layer.w_to = c.v[2];
                    layer.w_seconds = c.v[3];
                    layer.w_anchor = c.frame;
                }
            }
            op::STOP => {
                let Some(layer) = layers.layer.get_mut(c.slot as usize) else {
                    return;
                };
                let flags = replace_flags(layer.flags, &mut self.finished);
                if c.v[0] > 0.0 && layer.clip != 0 {
                    layer.w_from = layer.weight_at(c.frame, 0.0, fs);
                    layer.w_to = 0.0;
                    layer.w_seconds = c.v[0];
                    layer.w_anchor = c.frame;
                    layer.flags = flags;
                } else {
                    *layer = Layer {
                        flags,
                        ..Layer::default()
                    };
                }
            }
            op::TURN | op::SPIN | op::STOP_SPIN | op::MOVE | op::SCALE => self.motion(c),
            op::RELEASE => {
                let Some(i) = self.entry(c.bone, false, c.frame) else {
                    return;
                };
                let e = &mut self.entries[i];
                for ch in [channel::ROTATION, channel::TRANSLATION, channel::SCALE] {
                    let s = e.anim.channel_mut(ch);
                    s.flags = replace_flags(s.flags, &mut self.finished);
                }
                e.dirty = true;
                if c.v[0] > 0.0 && !e.anim.is_released() {
                    let a = &mut e.anim;
                    a.w_from = weight(a.w_from, a.w_to, a.fade_anchor, a.fade, c.frame, 0.0, fs);
                    a.w_to = 0.0;
                    a.fade = c.v[0];
                    a.fade_anchor = c.frame;
                    a.flags |= bone_flags::RELEASED;
                } else if !e.anim.is_released() {
                    e.despawn = true;
                }
            }
            op::WAIT | op::CLEAR => {
                let set = if c.op == op::WAIT { wait_flags::WAIT } else { 0 };
                if c.slot == channel::LAYER {
                    if let Some(layer) = layers.layer.get_mut(c.bone as usize) {
                        layer.flags = set;
                    }
                    return;
                }
                let Some(i) = self.entry(c.bone, false, c.frame) else {
                    return;
                };
                let e = &mut self.entries[i];
                e.anim.channel_mut(c.slot).flags = set;
                e.dirty = true;
            }
            _ => {}
        }
    }

    fn motion(&mut self, c: &AnimCmd) {
        let fs = self.fs;
        if c.op == op::STOP_SPIN {
            let Some(i) = self.entry(c.bone, false, c.frame) else {
                return;
            };
            let e = &mut self.entries[i];
            let r = &mut e.anim.rotation;
            if r.kind != segment_kind::SPIN || e.anim.flags & bone_flags::RELEASED != 0 {
                return;
            }
            let (s, v) = r.distance(c.frame, 0.0, fs);
            let decel = c.v[0];
            *r = Segment {
                anchor: c.frame,
                start: r.rotation_at(s),
                dir: r.dir,
                length: if decel > 0.0 { v * v / (2.0 * decel) } else { 0.0 },
                v0: v,
                top: v,
                accel: 0.0,
                decel,
                kind: segment_kind::TURN,
                flags: r.flags & wait_flags::SUPERSEDED,
                reserved: [0; 6],
            };
            e.dirty = true;
            return;
        }
        let Some(i) = self.entry(c.bone, true, c.frame) else {
            return;
        };
        let axis = match c.op {
            op::TURN | op::SPIN => self.axis(c.bone, c),
            _ => [0.0; 3],
        };
        let parent_inv = match c.op {
            op::MOVE => math::mat3_inverse(&self.rest_mat3(c.bone, true)),
            _ => [0.0; 9],
        };
        self.take(i, c.frame, c.v[V_FADE]);
        let e = &mut self.entries[i];
        let rest = e.rest;
        let ch = match c.op {
            op::TURN | op::SPIN => channel::ROTATION,
            op::MOVE => channel::TRANSLATION,
            _ => channel::SCALE,
        };
        let old = *e.anim.channel(ch);
        let (now_s, now_v) = if old.is_active() {
            old.distance(c.frame, 0.0, fs)
        } else {
            (0.0, 0.0)
        };
        let carry = |dir: Vec3| {
            if old.is_active() && math::dot(old.dir, dir) > 0.999 {
                now_v
            } else {
                0.0
            }
        };
        let flags = replace_flags(old.flags, &mut self.finished);
        let (top, accel, decel) = (c.v[V_SPEED], c.v[V_ACCEL], c.v[V_DECEL]);
        let seg = match c.op {
            op::TURN | op::SPIN => {
                let q0: Quat = if old.is_active() {
                    old.rotation_at(now_s)
                } else {
                    rest.rotation
                };
                let (dir, length, kind, top) = if c.op == op::SPIN {
                    let rate = c.v[3];
                    let d = if rate < 0.0 { math::scale(axis, -1.0) } else { axis };
                    (d, f32::INFINITY, segment_kind::SPIN, rate.abs())
                } else if c.flags & cmd_flags::RELATIVE != 0 {
                    let a = c.v[3];
                    let d = if a < 0.0 { math::scale(axis, -1.0) } else { axis };
                    (d, a.abs(), segment_kind::TURN, top)
                } else {
                    let angle = c.v[3];
                    let rel = math::qmul(math::qconj(rest.rotation), q0);
                    let rv = [rel[0], rel[1], rel[2]];
                    if math::len(math::cross(rv, axis)) <= 1e-5 {
                        // About the same axis: the way the numbers say.
                        let from = math::wrap_pi(2.0 * crate::math::atan2(math::dot(rv, axis), rel[3]));
                        let mut delta = angle - from;
                        if c.flags & cmd_flags::SHORT != 0 {
                            delta = math::wrap_pi(delta);
                        }
                        let d = if delta < 0.0 { math::scale(axis, -1.0) } else { axis };
                        (d, delta.abs(), segment_kind::TURN, top)
                    } else {
                        let goal = math::qmul(rest.rotation, math::axis_angle(axis, angle));
                        let (d, theta) = math::to_axis_angle(math::qmul(math::qconj(q0), goal));
                        (d, theta, segment_kind::TURN, top)
                    }
                };
                Segment {
                    anchor: c.frame,
                    start: q0,
                    dir,
                    length,
                    v0: carry(dir),
                    top,
                    accel,
                    decel,
                    kind,
                    flags,
                    reserved: [0; 6],
                }
            }
            _ => {
                let (from, goal, kind) = if c.op == op::MOVE {
                    let o = math::mat3_apply(&parent_inv, [c.v[0], c.v[1], c.v[2]]);
                    let from = if old.is_active() {
                        old.vector_at(now_s)
                    } else {
                        rest.translation
                    };
                    (from, math::add(rest.translation, o), segment_kind::MOVE)
                } else {
                    let from = if old.is_active() {
                        old.vector_at(now_s)
                    } else {
                        rest.scale
                    };
                    let f = [c.v[0], c.v[1], c.v[2]];
                    (
                        from,
                        [rest.scale[0] * f[0], rest.scale[1] * f[1], rest.scale[2] * f[2]],
                        segment_kind::SCALE,
                    )
                };
                let d = math::sub(goal, from);
                let length = math::len(d);
                let dir = if length > 0.0 {
                    math::scale(d, 1.0 / length)
                } else {
                    [1.0, 0.0, 0.0]
                };
                Segment {
                    anchor: c.frame,
                    start: [from[0], from[1], from[2], 0.0],
                    dir,
                    length,
                    v0: carry(dir),
                    top,
                    accel,
                    decel,
                    kind,
                    flags,
                    reserved: [0; 6],
                }
            }
        };
        *e.anim.channel_mut(ch) = seg;
    }

    fn flush(&mut self) {
        for e in &self.entries {
            if !e.dirty {
                continue;
            }
            match (e.entity, e.despawn) {
                (Some(entity), true) => despawn(entity),
                (None, true) => {}
                (Some(entity), false) => add(entity, &e.anim),
                (None, false) => Spawn::new()
                    .with(&BoneId {
                        bone: e.bone,
                        reserved: 0,
                    })
                    .with(&e.anim)
                    .submit_child(self.unit),
            }
        }
    }
}
