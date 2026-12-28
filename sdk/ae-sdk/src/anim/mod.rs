//! Animation (feature `anim`; docs/animation.md): synced state and
//! commands. The sim never samples clips; it keeps what each unit plays and
//! what its scripts do to its bones, as closed forms of time, and the
//! client module poses the units on the GPU from the same records.
//!
//! * **Clip layers.** A unit's [`Layers`]: its model and [`LAYERS`] layers,
//!   applied in index order on the GPU, each a clip with an anchor frame, a
//!   start time, a speed (negative plays backwards), a [`mode`], a [`kind`]
//!   and a weight ramp. A blend layer touches only the bones its clip has
//!   tracks for, and only the channels each track has.
//! * **Custom bones.** One entity per bone a script drives, a child of its
//!   unit: [`BoneId`] and [`BoneAnim`] (a rotation, a translation and a
//!   scale [`Segment`], each a path and a trapezoid speed profile, and a
//!   fade weight over the clips). A custom bone knocks out the clip layers
//!   on that bone; its children keep their clips. A finished segment holds
//!   its goal until [`Animator::release`]; a despawned unit takes its bones
//!   with it.
//! * **Commands.** Every call ([`Animator`]: `play`, `turn`, `spin`, ...)
//!   emits an [`AnimCmd`] event; the game's apply system ([`apply`], after
//!   every system that animates) folds each unit's commands in merge order,
//!   so the later command wins. A command that replaces a record someone
//!   waits for raises `callin::ANIM_FINISHED` and marks the record
//!   superseded, and the waiter gets `false`.
//! * **Time.** Anchors are frames; everything else is f32 seconds from an
//!   anchor ([`motion::local_seconds`]), at the game's frame length
//!   ([`frame_seconds`]).
//!
//! The sim's view of the pose ([`synced`], `aim::bone_world`) composes each
//! bone's custom local, or its rest local, up the model's bone tree: a
//! clip-driven bone counts as at rest.
//!
//! Axes are given in the unit's frame ([`Axis::UP`], [`Axis::FORWARD`],
//! [`Axis::RIGHT`]) as the bone is at rest, or in the bone's own frame
//! ([`Axis::bone`]).
//!
//! Clips and bones are the model's, found by name with [`clip`] and
//! [`bone`] (the engine's model service publishes them; look them up once
//! and keep the numbers).

pub mod math;
pub mod motion;

#[cfg(feature = "script")]
mod apply;
#[cfg(feature = "script")]
pub use apply::{apply, reap};

#[cfg(feature = "script")]
use crate::script::off_arena;
/// No scripts, no poll arena: allocations are the heap's already.
#[cfg(not(feature = "script"))]
fn off_arena<R>(f: impl FnOnce() -> R) -> R {
    f()
}
use crate::{Component, Entity, abi};
use core::cell::{Cell, RefCell};
use math::{Affine, Mat3, Quat, Vec3};
use std::collections::BTreeMap;
use std::rc::Rc;

pub const LAYERS: usize = 4;

/// [`Layer::mode`].
pub mod mode {
    pub const LOOP: u8 = 0;
    pub const PING_PONG: u8 = 1;
    /// Once, then holding the last frame (the first, played backwards).
    pub const ONCE: u8 = 2;
}

/// [`Layer::kind`].
pub mod kind {
    /// Mixed over the layers below by the weight.
    pub const BLEND: u8 = 0;
    /// The clip's change from its first frame added to the layers below.
    pub const ADDITIVE: u8 = 1;
}

/// [`Layer::flags`] and [`Segment::flags`].
pub mod wait_flags {
    /// A script waits for the record.
    pub const WAIT: u8 = 1;
    /// A command replaced or cancelled the record while it was waited for.
    pub const SUPERSEDED: u8 = 2;
}

/// [`Segment::kind`].
pub mod segment_kind {
    /// The channel holds the bone's rest value.
    pub const NONE: u8 = 0;
    /// A rotation along an axis by a finite angle (a turn, a spin-down).
    pub const TURN: u8 = 1;
    /// A rotation without end.
    pub const SPIN: u8 = 2;
    /// A translation along a direction.
    pub const MOVE: u8 = 3;
    /// A scale along a direction in factor space.
    pub const SCALE: u8 = 4;
}

/// [`BoneAnim::flags`].
pub mod bone_flags {
    /// Given back to the clips: fading out, then despawned. The sim treats
    /// it as at rest from the release.
    pub const RELEASED: u32 = 1;
}

/// The channels of a [`BoneAnim`], for waits.
pub mod channel {
    pub const ROTATION: u8 = 0;
    pub const TRANSLATION: u8 = 1;
    pub const SCALE: u8 = 2;
    /// A clip layer (`AnimCmd::bone` the layer).
    pub const LAYER: u8 = 3;
}

/// One clip layer of a unit.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Layer {
    /// The frame the clip was at `start_at`.
    pub anchor: u64,
    /// The frame the weight ramp starts.
    pub w_anchor: u64,
    /// Clip seconds at the anchor.
    pub start_at: f32,
    /// Clip seconds a second; negative plays backwards, 0 holds.
    pub speed: f32,
    /// The weight goes from `w_from` to `w_to` over `w_seconds`.
    pub w_from: f32,
    pub w_to: f32,
    pub w_seconds: f32,
    /// The model's clip, from 1; 0: an empty layer.
    pub clip: u16,
    /// Reserved (a mask id, if masks come back).
    pub reserved: u16,
    /// [`mode`].
    pub mode: u8,
    /// [`kind`].
    pub kind: u8,
    /// [`wait_flags`].
    pub flags: u8,
    pub pad: [u8; 5],
}

const _: () = assert!(size_of::<Layer>() == 48);

/// A unit's clip layers and its model. Streamed with the unit; uploaded to
/// the GPU when it changes.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Component)]
#[component(view = "los")]
pub struct Layers {
    /// The model: [`model_id`] of its name (a def sets it by name).
    pub model: u64,
    #[field(bytes)]
    pub layer: [Layer; LAYERS],
}

impl Layers {
    /// Nothing playing on model `model` ([`model_id`]).
    pub const fn new(model: u64) -> Self {
        Self {
            model,
            layer: [Layer {
                anchor: 0,
                w_anchor: 0,
                start_at: 0.0,
                speed: 0.0,
                w_from: 0.0,
                w_to: 0.0,
                w_seconds: 0.0,
                clip: 0,
                reserved: 0,
                mode: 0,
                kind: 0,
                flags: 0,
                pad: [0; 5],
            }; LAYERS],
        }
    }

    /// The clip on `layer` (0: none, or stopped: fading to 0).
    pub fn playing(&self, layer: usize) -> u16 {
        let l = &self.layer[layer];
        if l.w_to > 0.0 { l.clip } else { 0 }
    }
}

/// A custom bone's index in its unit's model.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Component)]
#[component(view = "los")]
pub struct BoneId {
    pub bone: u16,
    pub reserved: u16,
}

/// One channel of a custom bone: a path from `start` and a speed profile
/// along it ([`motion::Profile`]), from frame `anchor`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Segment {
    pub anchor: u64,
    /// The rotation (xyzw) the path starts at, or the translation or scale
    /// (xyz).
    pub start: [f32; 4],
    /// A unit vector: the axis (a rotation by the distance along the path,
    /// after `start`) or the direction.
    pub dir: [f32; 3],
    /// Radians or model units; infinite for a spin.
    pub length: f32,
    pub v0: f32,
    pub top: f32,
    /// 0: instant.
    pub accel: f32,
    /// 0: instant.
    pub decel: f32,
    /// [`segment_kind`].
    pub kind: u8,
    /// [`wait_flags`].
    pub flags: u8,
    pub reserved: [u8; 6],
}

const _: () = assert!(size_of::<Segment>() == 64);

/// A custom bone's channels and its weight over the clips.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Component)]
#[component(view = "los")]
pub struct BoneAnim {
    #[field(bytes)]
    pub rotation: Segment,
    #[field(bytes)]
    pub translation: Segment,
    #[field(bytes)]
    pub scale: Segment,
    /// The frame the weight ramp starts.
    pub fade_anchor: u64,
    /// The weight goes from `w_from` to `w_to` over `fade` seconds
    /// (presentation only: the sim takes the bone as custom from its first
    /// command, and as at rest from its release).
    pub w_from: f32,
    pub w_to: f32,
    pub fade: f32,
    /// [`bone_flags`].
    pub flags: u32,
}

const _: () = assert!(size_of::<BoneAnim>() == 216);

impl BoneAnim {
    pub fn channel(&self, c: u8) -> &Segment {
        match c {
            channel::ROTATION => &self.rotation,
            channel::TRANSLATION => &self.translation,
            _ => &self.scale,
        }
    }

    pub fn channel_mut(&mut self, c: u8) -> &mut Segment {
        match c {
            channel::ROTATION => &mut self.rotation,
            channel::TRANSLATION => &mut self.translation,
            _ => &mut self.scale,
        }
    }

    pub fn is_released(&self) -> bool {
        self.flags & bone_flags::RELEASED != 0
    }

    /// The bone's local transform at frame `now` (`goal`: each finite
    /// segment at its end), over its rest translation, rotation and scale.
    pub fn local(&self, rest: &Rest, now: u64, goal: bool, frame_seconds: f32) -> (Vec3, Quat, Vec3) {
        let at = |s: &Segment| {
            if goal && !s.is_endless() {
                (s.length, 0.0)
            } else {
                s.distance(now, 0.0, frame_seconds)
            }
        };
        let r = match self.rotation.is_active() {
            true => self.rotation.rotation_at(at(&self.rotation).0),
            false => rest.rotation,
        };
        let t = match self.translation.is_active() {
            true => self.translation.vector_at(at(&self.translation).0),
            false => rest.translation,
        };
        let s = match self.scale.is_active() {
            true => self.scale.vector_at(at(&self.scale).0),
            false => rest.scale,
        };
        (t, r, s)
    }
}

/// The command ops of [`AnimCmd::op`].
pub mod op {
    pub const PLAY: u8 = 1;
    pub const LAYER: u8 = 2;
    pub const STOP: u8 = 3;
    pub const TURN: u8 = 4;
    pub const SPIN: u8 = 5;
    pub const STOP_SPIN: u8 = 6;
    pub const MOVE: u8 = 7;
    pub const SCALE: u8 = 8;
    pub const RELEASE: u8 = 9;
    /// A script waits for a record ([`super::channel`] in `slot`).
    pub const WAIT: u8 = 10;
    /// A waiter is done with a record: its wait and superseded bits clear.
    pub const CLEAR: u8 = 11;
}

/// [`AnimCmd::flags`].
pub mod cmd_flags {
    /// The axis is in the bone's own frame (else the unit's, at rest).
    pub const BONE_AXIS: u32 = 1;
    /// A turn by the angle from where the bone is.
    pub const RELATIVE: u32 = 2;
    /// A turn the short way.
    pub const SHORT: u32 = 4;
    /// `PLAY`: `start_at` is given (else the clip's start, or its end when
    /// played backwards).
    pub const START_AT: u32 = 8;
    /// `LAYER`: set the speed.
    pub const SET_SPEED: u32 = 16;
    /// `LAYER`: set the weight.
    pub const SET_WEIGHT: u32 = 32;
    /// `PLAY`: additive.
    pub const ADDITIVE: u32 = 64;
    /// `PLAY`: the mode is in bits 8..10.
    pub const MODE_SHIFT: u32 = 8;
}

/// An animation command: what an [`Animator`] call emits. The apply system
/// folds them per unit in merge order.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Component)]
#[component(event)]
pub struct AnimCmd {
    pub unit: Entity,
    /// The frame it was issued at: the anchor of what it starts.
    pub frame: u64,
    /// [`op`].
    pub op: u8,
    /// The layer, or the [`channel`] of a wait.
    pub slot: u8,
    /// The bone, or the clip of a `PLAY`.
    pub bone: u16,
    /// [`cmd_flags`].
    pub flags: u32,
    /// The op's numbers (see [`Animator`]).
    pub v: [f32; 8],
}

/// An axis for a turn or a spin: in the unit's frame (x forward, y up,
/// z right) as the bone is at rest, or in the bone's own.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Axis {
    pub v: [f32; 3],
    pub bone: bool,
}

impl Axis {
    /// Turning about it by a positive angle turns forward to the left.
    pub const UP: Axis = Axis::model([0.0, 1.0, 0.0]);
    /// Turning about it by a positive angle rolls up to the right.
    pub const FORWARD: Axis = Axis::model([1.0, 0.0, 0.0]);
    /// Turning about it by a positive angle tips forward up.
    pub const RIGHT: Axis = Axis::model([0.0, 0.0, 1.0]);

    /// In the unit's (the model's) frame, as the bone is at rest.
    pub const fn model(v: [f32; 3]) -> Axis {
        Axis { v, bone: false }
    }

    /// In the bone's own frame (as the model file has it).
    pub const fn bone(v: [f32; 3]) -> Axis {
        Axis { v, bone: true }
    }
}

/// Degrees in radians.
pub const fn deg(degrees: f32) -> f32 {
    degrees * (core::f32::consts::PI / 180.0)
}

/// Seconds a sim frame lasts, the game's choice (`ae_abi::sim::TICK_HZ`).
pub fn frame_seconds() -> f32 {
    1.0 / crate::tick_hz() as f32
}

/// Issues a unit's animation commands at a frame. From a system,
/// [`Animator::new`] with the unit and `run.tick()`; from a script,
/// `Unit::anim`. The system declares `emits(AnimCmd)`.
#[derive(Clone, Copy, Debug)]
pub struct Animator {
    pub unit: Entity,
    pub frame: u64,
}

/// A command being built: emitted when it drops (at the end of the
/// statement that made it, unless it is kept in a binding).
pub struct Cmd {
    cmd: AnimCmd,
}

impl Drop for Cmd {
    fn drop(&mut self) {
        crate::emit(&self.cmd);
    }
}

impl Animator {
    pub fn new(unit: Entity, frame: u64) -> Self {
        Self { unit, frame }
    }

    fn cmd(&self, op: u8, slot: u8, bone: u16, flags: u32, v: [f32; 8]) -> Cmd {
        Cmd {
            cmd: AnimCmd {
                unit: self.unit,
                frame: self.frame,
                op,
                slot,
                bone,
                flags,
                v,
            },
        }
    }

    /// Play `clip` on `layer` from its start, looping, at weight 1, as a
    /// blend; adjust with the [`Cmd`] (`once`, `speed`, `additive`, ...).
    pub fn play(&self, layer: usize, clip: u16) -> Cmd {
        self.cmd(op::PLAY, layer as u8, clip, 0, [0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    }

    /// Change `layer` in place (its clip keeps playing from where it is):
    /// `.speed(..)`, `.fade_to(..)`.
    pub fn layer(&self, layer: usize) -> Cmd {
        self.cmd(op::LAYER, layer as u8, 0, 0, [0.0; 8])
    }

    /// Fade `layer` out over `ms` and clear it (0: clear it now).
    pub fn stop(&self, layer: usize, ms: u32) {
        let _ = self.cmd(
            op::STOP,
            layer as u8,
            0,
            0,
            [ms as f32 / 1000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        );
    }

    /// Turn `bone` about `axis` to `angle` radians from its rest pose, at up
    /// to `speed` radians a second (0: snap). From where the bone is about
    /// the same axis, the way the numbers say (from -100° to 170° is 270°
    /// the long way); from a pose about another axis, the shortest way.
    pub fn turn(&self, bone: u16, axis: Axis, angle: f32, speed: f32) -> Cmd {
        let flags = if axis.bone { cmd_flags::BONE_AXIS } else { 0 };
        let [x, y, z] = axis.v;
        self.cmd(op::TURN, 0, bone, flags, [x, y, z, angle, speed, 0.0, 0.0, 0.0])
    }

    /// Snap `bone` to `angle` about `axis`.
    pub fn turn_now(&self, bone: u16, axis: Axis, angle: f32) -> Cmd {
        self.turn(bone, axis, angle, 0.0)
    }

    /// Turn `bone` by `angle` about `axis` from where it is.
    pub fn turn_by(&self, bone: u16, axis: Axis, angle: f32, speed: f32) -> Cmd {
        let mut c = self.turn(bone, axis, angle, speed);
        c.cmd.flags |= cmd_flags::RELATIVE;
        c
    }

    /// Turn `bone` the shortest way so that `pointing` (where it points at
    /// rest, usually [`Axis::FORWARD`]) points along `dir`, a direction as
    /// the bone sees it ([`dir_in`]). For one free joint (a head looking);
    /// a joint that turns about one axis takes [`aim_angle`].
    pub fn turn_toward(&self, bone: u16, pointing: Axis, dir: [f32; 3], speed: f32) -> Cmd {
        let (p, d) = (math::norm(pointing.v), math::norm(dir));
        let c = math::cross(p, d);
        let (s, cos) = (math::len(c), math::dot(p, d));
        let axis = if s > 1e-6 {
            math::scale(c, 1.0 / s)
        } else {
            // Along or against it: any axis across it.
            let o = if p[0].abs() < 0.9 {
                [1.0, 0.0, 0.0]
            } else {
                [0.0, 1.0, 0.0]
            };
            math::norm(math::cross(p, o))
        };
        let axis = Axis {
            v: axis,
            bone: pointing.bone,
        };
        self.turn(bone, axis, crate::math::atan2(s, cos), speed).short()
    }

    /// Spin `bone` about `axis` at `rate` radians a second (signed), for
    /// ever; reached at once unless [`Cmd::accel`].
    pub fn spin(&self, bone: u16, axis: Axis, rate: f32) -> Cmd {
        let flags = if axis.bone { cmd_flags::BONE_AXIS } else { 0 };
        let [x, y, z] = axis.v;
        self.cmd(op::SPIN, 0, bone, flags, [x, y, z, rate, 0.0, 0.0, 0.0, 0.0])
    }

    /// Slow `bone`'s spin to a stop at `decel` radians a second squared (0:
    /// at once); it then holds where it stopped. The spin-down can be
    /// waited for.
    pub fn stop_spin(&self, bone: u16, decel: f32) {
        let _ = self.cmd(op::STOP_SPIN, 0, bone, 0, [decel, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    }

    /// Move `bone` to `offset` from its rest position, in the unit's frame,
    /// at up to `speed` model units a second (0: snap).
    pub fn move_to(&self, bone: u16, offset: [f32; 3], speed: f32) -> Cmd {
        let [x, y, z] = offset;
        self.cmd(op::MOVE, 0, bone, 0, [x, y, z, 0.0, speed, 0.0, 0.0, 0.0])
    }

    /// Scale `bone` to `factor` times its rest scale (on its own axes), at
    /// up to `speed` a second (0: snap).
    pub fn scale_to(&self, bone: u16, factor: [f32; 3], speed: f32) -> Cmd {
        let [x, y, z] = factor;
        self.cmd(op::SCALE, 0, bone, 0, [x, y, z, 0.0, speed, 0.0, 0.0, 0.0])
    }

    /// Give `bone` back to the clips, fading the custom pose out over
    /// `ms` (0: at once).
    pub fn release(&self, bone: u16, ms: u32) {
        let _ = self.cmd(
            op::RELEASE,
            0,
            bone,
            0,
            [ms as f32 / 1000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        );
    }

    #[cfg(feature = "script")]
    pub(crate) fn wait(&self, c: u8, bone: u16) {
        let _ = self.cmd(op::WAIT, c, bone, 0, [0.0; 8]);
    }

    #[cfg(feature = "script")]
    pub(crate) fn clear(&self, c: u8, bone: u16) {
        let _ = self.cmd(op::CLEAR, c, bone, 0, [0.0; 8]);
    }
}

/// `v` slots of a motion command: speed, accel, decel, fade-in.
#[cfg(feature = "script")]
pub(crate) const V_SPEED: usize = 4;
pub(crate) const V_ACCEL: usize = 5;
pub(crate) const V_DECEL: usize = 6;
pub(crate) const V_FADE: usize = 7;

impl Cmd {
    fn is_layer(&self) -> bool {
        matches!(self.cmd.op, op::PLAY | op::LAYER)
    }

    /// Speed up at `accel` a second squared (0: at once).
    pub fn accel(mut self, accel: f32) -> Self {
        self.cmd.v[V_ACCEL] = accel;
        self
    }

    /// Slow down to stop at the goal at `decel` a second squared (0: stop
    /// dead).
    pub fn decel(mut self, decel: f32) -> Self {
        self.cmd.v[V_DECEL] = decel;
        self
    }

    /// The same both ways.
    pub fn ramp(self, accel: f32) -> Self {
        self.accel(accel).decel(accel)
    }

    /// A turn the short way from where the bone is, whatever the angle
    /// says (aiming: tracking a target round the back).
    pub fn short(mut self) -> Self {
        self.cmd.flags |= cmd_flags::SHORT;
        self
    }

    /// Fade the custom pose in over the clips over `ms` (presentation
    /// only; a bone already custom stays at its weight).
    pub fn fade_in(mut self, ms: u32) -> Self {
        assert!(!self.is_layer(), "fade_in is for custom bones; a layer takes blend_in");
        self.cmd.v[V_FADE] = ms as f32 / 1000.0;
        self
    }

    fn set_mode(mut self, m: u8) -> Self {
        assert!(self.cmd.op == op::PLAY, "the mode is set by play");
        self.cmd.flags = (self.cmd.flags & !(3 << cmd_flags::MODE_SHIFT)) | (m as u32) << cmd_flags::MODE_SHIFT;
        self
    }

    pub fn looping(self) -> Self {
        self.set_mode(mode::LOOP)
    }

    pub fn ping_pong(self) -> Self {
        self.set_mode(mode::PING_PONG)
    }

    /// Once, then holding the last frame; can be waited for.
    pub fn once(self) -> Self {
        self.set_mode(mode::ONCE)
    }

    /// Clip seconds a second (1: as authored; negative: backwards; 0:
    /// hold). On a playing layer, from where the clip is now.
    pub fn speed(mut self, speed: f32) -> Self {
        assert!(self.is_layer(), "speed is a layer's");
        self.cmd.v[1] = speed;
        self.cmd.flags |= cmd_flags::SET_SPEED;
        self
    }

    /// Added to the layers below (its change from the clip's first frame).
    pub fn additive(mut self) -> Self {
        assert!(self.cmd.op == op::PLAY, "additive is set by play");
        self.cmd.flags |= cmd_flags::ADDITIVE;
        self
    }

    /// The weight to hold (1 by default).
    pub fn weight(mut self, weight: f32) -> Self {
        assert!(self.is_layer(), "weight is a layer's");
        self.cmd.v[2] = weight;
        self.cmd.v[3] = 0.0;
        self.cmd.flags |= cmd_flags::SET_WEIGHT;
        self
    }

    /// From weight 0 to its weight over `ms`.
    pub fn blend_in(mut self, ms: u32) -> Self {
        assert!(self.cmd.op == op::PLAY, "blend_in is set by play");
        self.cmd.v[3] = ms as f32 / 1000.0;
        self
    }

    /// To weight `weight` over `ms` from where it is.
    pub fn fade_to(mut self, weight: f32, ms: u32) -> Self {
        assert!(self.is_layer(), "fade_to is a layer's");
        self.cmd.v[2] = weight;
        self.cmd.v[3] = ms as f32 / 1000.0;
        self.cmd.flags |= cmd_flags::SET_WEIGHT;
        self
    }

    /// Start `seconds` into the clip.
    pub fn at(mut self, seconds: f32) -> Self {
        assert!(self.cmd.op == op::PLAY, "at is set by play");
        self.cmd.v[0] = seconds;
        self.cmd.flags |= cmd_flags::START_AT;
        self
    }
}

/// The angle to turn a bone about `axis` (from its rest pose) so that
/// `pointing` (where it points at rest) comes closest to `dir`, a direction
/// as the bone sees it ([`dir_in`]): both across the axis, one `atan2`. A
/// turret about [`Axis::UP`], a barrel about [`Axis::RIGHT`], both
/// pointing [`Axis::FORWARD`]. 0 when `dir` is along the axis.
pub fn aim_angle(axis: Axis, pointing: Axis, dir: [f32; 3]) -> f32 {
    let a = math::norm(axis.v);
    let across = |v: [f32; 3]| math::sub(v, math::scale(a, math::dot(a, v)));
    let (p, d) = (across(pointing.v), across(dir));
    crate::math::atan2(math::dot(a, math::cross(p, d)), math::dot(p, d))
}

/// Direction `dir` as the bones that one carries see it, once that one has
/// turned by `angle` about `axis` (from its rest pose; `dir` as it sees it
/// itself, [`dir_in`]). A turn counts for [`dir_in`] only from the next frame
/// on: with this a turret and its barrel start in the same one.
pub fn after_turn(axis: Axis, angle: f32, dir: [f32; 3]) -> [f32; 3] {
    math::qrot(math::axis_angle(math::norm(axis.v), -angle), dir)
}

/// A model's id: [`abi::name_id`] of its name (`models/<name>.*` in the
/// content).
pub const fn model_id(name: &str) -> u64 {
    abi::name_id(name)
}

fn lookup(model: u64, prefix: &str, name: &str) -> Option<u32> {
    let v = unsafe { crate::host::ae_lookup(model, abi::name_id_from(abi::name_id(prefix), name)) };
    (v != abi::lookup::MISSING).then_some(v)
}

/// Clip `name` of model `model`, numbered from 1 as [`Layer::clip`].
pub fn clip(model: u64, name: &str) -> Option<u16> {
    lookup(model, abi::lookup::CLIP, name).map(|v| v as u16)
}

/// Bone `name` of model `model`.
pub fn bone(model: u64, name: &str) -> Option<u16> {
    lookup(model, abi::lookup::BONE, name).map(|v| v as u16)
}

fn query(op: &str, input: &[u32], out: &mut [u32]) -> usize {
    let n = unsafe {
        crate::host::ae_query(
            abi::name_id(op),
            input.as_ptr() as usize as u32,
            4 * input.len() as u32,
            out.as_mut_ptr() as usize as u32,
            4 * out.len() as u32,
        )
    };
    assert!(n != abi::query::MISSING, "the engine has no model service (`{op}`)");
    n as usize / 4
}

fn model_words(model: u64) -> [u32; 2] {
    [model as u32, (model >> 32) as u32]
}

/// A model's shape (the engine's model service).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModelInfo {
    pub bones: u32,
    pub clips: u32,
    /// How far its rest box reaches across the ground from its origin: a
    /// unit of radius `r` draws it scaled by `r / footprint`.
    pub footprint: f32,
    /// Its rest bounds.
    pub min: [f32; 3],
    pub max: [f32; 3],
    /// The bounds of the pose it stands in (its rest bounds when its rest
    /// pose is one; a T-pose's arms reach far past how it stands).
    pub stance_min: [f32; 3],
    pub stance_max: [f32; 3],
}

/// Model `model`'s shape, or `None` when the engine does not have it.
pub fn model_info(model: u64) -> Option<ModelInfo> {
    let mut out = [0u32; 15];
    let [lo, hi] = model_words(model);
    if query(abi::query::MODEL_INFO, &[lo, hi], &mut out) < 15 {
        return None;
    }
    let f = |k: usize| f32::from_bits(out[k]);
    Some(ModelInfo {
        bones: out[0],
        clips: out[1],
        footprint: f(2),
        min: [f(3), f(4), f(5)],
        max: [f(6), f(7), f(8)],
        stance_min: [f(9), f(10), f(11)],
        stance_max: [f(12), f(13), f(14)],
    })
}

/// Clip `clip`'s duration in seconds (0 for no such clip).
pub fn clip_duration(model: u64, clip: u16) -> f32 {
    let mut out = [0u32; 2];
    let [lo, hi] = model_words(model);
    match query(abi::query::MODEL_CLIP, &[lo, hi, clip as u32], &mut out) {
        2 => f32::from_bits(out[0]),
        _ => 0.0,
    }
}

/// A bone's rest local transform.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rest {
    /// `u32::MAX` for the root.
    pub parent: u32,
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}

/// Bone `bone`'s rest local transform, or `None` for no such bone.
pub fn rest(model: u64, bone: u16) -> Option<Rest> {
    if let Some(r) = caches().model.borrow().rests.get(&(model, bone)).copied() {
        return r;
    }
    let r = query_rest(model, bone);
    off_arena(|| caches().model.borrow_mut().rests.insert((model, bone), r));
    r
}

/// A model's data never changes while the sim runs, so each worker asks
/// the host for a bone's rest and chain once ([`rest`], [`rest_chain`]):
/// aiming asks for the same few bones many times a tick.
#[derive(Default)]
struct ModelCache {
    rests: BTreeMap<(u64, u16), Option<Rest>>,
    chains: BTreeMap<(u64, u16), Chain>,
}

/// A bone's chain to the root, each with its rest local ([`rest_chain`]).
pub(crate) type Chain = Rc<[(u16, Affine)]>;
/// A unit's bones as a call read them: the call, the unit, the bones. The
/// buffer is refilled in place for another unit once nothing else holds it.
type KeptBones = (u64, Entity, Rc<Bones>);

/// This worker's caches: [`ModelCache`] and the current call's [`Bones`].
#[derive(Default)]
struct Caches {
    model: RefCell<ModelCache>,
    /// Up to [`BONES_KEPT`] units' bones, and the slot to refill next.
    bones: RefCell<(Vec<KeptBones>, usize)>,
}

std::thread_local! {
    // A pointer, not the caches: a thread-local with a destructor registers
    // it through a pthread key, which never returns on
    // `wasm32-wasip1-threads`. Made once per instance, kept for its life.
    static CACHES: Cell<*const Caches> = const { Cell::new(core::ptr::null()) };
}

fn caches() -> &'static Caches {
    CACHES.with(|c| {
        if c.get().is_null() {
            c.set(off_arena(|| Box::leak(Box::new(Caches::default()))));
        }
        // SAFETY: leaked above, never freed; this instance's alone.
        unsafe { &*c.get() }
    })
}

fn query_rest(model: u64, bone: u16) -> Option<Rest> {
    let mut out = [0u32; 11];
    let [lo, hi] = model_words(model);
    if query(abi::query::MODEL_BONE, &[lo, hi, bone as u32], &mut out) < 11 {
        return None;
    }
    let f = |k: usize| f32::from_bits(out[k]);
    Some(Rest {
        parent: out[0],
        translation: [f(1), f(2), f(3)],
        rotation: [f(4), f(5), f(6), f(7)],
        scale: [f(8), f(9), f(10)],
    })
}

/// The longest bone chain [`rest_chain`] reads.
pub const MAX_CHAIN: usize = 32;

/// Bone `bone`'s chain from itself to the root, each with its rest local
/// as a 3x4 matrix, into `out`; the bones written (0 for no such bone).
pub fn rest_chain(model: u64, bone: u16, out: &mut [(u16, Affine); MAX_CHAIN]) -> usize {
    let chain = chain(model, bone);
    out[..chain.len()].copy_from_slice(&chain);
    chain.len()
}

/// [`rest_chain`], shared: this worker's copy of the model's answer.
pub(crate) fn chain(model: u64, bone: u16) -> Chain {
    if let Some(c) = caches().model.borrow().chains.get(&(model, bone)) {
        return c.clone();
    }
    let mut all = [(0u16, math::IDENTITY); MAX_CHAIN];
    let n = query_chain(model, bone, &mut all);
    off_arena(|| {
        let chain: Chain = all[..n].into();
        caches().model.borrow_mut().chains.insert((model, bone), chain.clone());
        chain
    })
}

fn query_chain(model: u64, bone: u16, out: &mut [(u16, Affine); MAX_CHAIN]) -> usize {
    let mut words = [0u32; 1 + 13 * MAX_CHAIN];
    let [lo, hi] = model_words(model);
    let n = query(abi::query::MODEL_CHAIN, &[lo, hi, bone as u32], &mut words);
    if n == 0 {
        return 0;
    }
    let count = (words[0] as usize).min(MAX_CHAIN).min((n - 1) / 13);
    for (k, slot) in out.iter_mut().enumerate().take(count) {
        let w = &words[1 + 13 * k..1 + 13 * (k + 1)];
        slot.0 = w[0] as u16;
        slot.1 = core::array::from_fn(|i| f32::from_bits(w[1 + i]));
    }
    count
}

/// The most custom bones a unit's lookups see.
pub const MAX_BONES: usize = 64;

/// A unit's custom bones (its children with a [`BoneId`] and a
/// [`BoneAnim`]), as the system's layer started: up to [`MAX_BONES`]. The
/// calling system declares `get(BoneId, BoneAnim)`.
pub struct Bones {
    pub len: usize,
    pub entity: [Entity; MAX_BONES],
    pub bone: [u16; MAX_BONES],
    pub anim: [BoneAnim; MAX_BONES],
}

/// How many units' [`Bones`] a worker keeps for its current call: a
/// unit's script and `acquire` (a shooter and its target) ask a few
/// units' at a time, each many times.
const BONES_KEPT: usize = 8;

impl Bones {
    /// `unit`'s custom bones. Read from the host once per system call: a
    /// call sees the layer's start throughout, so later asks in the same
    /// call give the same bones.
    pub fn of(unit: Entity) -> Rc<Bones> {
        let call = crate::call();
        // The current call's units' bones, newest last. Kept past a
        // script's poll, so off its arena.
        off_arena(|| Self::kept(unit, call))
    }

    fn kept(unit: Entity, call: u64) -> Rc<Bones> {
        let mut kept = caches().bones.borrow_mut();
        let (slots, next) = &mut *kept;
        if let Some((_, _, b)) = slots.iter().find(|(c, u, _)| *c == call && *u == unit) {
            return b.clone();
        }
        let k = if slots.len() < BONES_KEPT {
            slots.push((call, unit, Rc::new(Bones::empty())));
            slots.len() - 1
        } else {
            let k = *next;
            *next = (k + 1) % BONES_KEPT;
            k
        };
        let slot = &mut slots[k];
        (slot.0, slot.1) = (call, unit);
        match Rc::get_mut(&mut slot.2) {
            Some(b) => b.read(unit),
            None => {
                let mut b = Bones::empty();
                b.read(unit);
                slot.2 = Rc::new(b);
            }
        }
        slot.2.clone()
    }

    fn empty() -> Bones {
        Bones {
            len: 0,
            entity: [Entity(0); MAX_BONES],
            bone: [0; MAX_BONES],
            anim: [BoneAnim::default(); MAX_BONES],
        }
    }

    /// Refill with `unit`'s bones: the first `len` entries only.
    fn read(&mut self, unit: Entity) {
        let mut kids = [Entity(0); MAX_BONES];
        let n = crate::children(unit, &mut kids).min(MAX_BONES);
        let b = self;
        b.len = 0;
        for &kid in &kids[..n] {
            let (Some(id), Some(anim)) = (get::<BoneId>(kid), get::<BoneAnim>(kid)) else {
                continue;
            };
            b.entity[b.len] = kid;
            b.bone[b.len] = id.bone;
            b.anim[b.len] = anim;
            b.len += 1;
        }
    }

    /// The record of `bone`: its custom one, else a released one (fading,
    /// or not yet despawned; a bone taken again after its fade ended has
    /// both until [`reap`] runs).
    pub fn find(&self, bone: u16) -> Option<usize> {
        let mut released = None;
        for i in (0..self.len).filter(|&i| self.bone[i] == bone) {
            if !self.anim[i].is_released() {
                return Some(i);
            }
            released = released.or(Some(i));
        }
        released
    }

    /// `bone`'s record if it is custom (not released).
    pub fn custom(&self, bone: u16) -> Option<&BoneAnim> {
        self.find(bone).map(|i| &self.anim[i]).filter(|a| !a.is_released())
    }
}

fn get<T: Component>(entity: Entity) -> Option<T> {
    let mut out = core::mem::MaybeUninit::<T>::uninit();
    let n = unsafe {
        crate::host::ae_get(
            entity.0,
            T::ID,
            out.as_mut_ptr() as usize as u32,
            core::mem::size_of::<T>() as u32,
        )
    };
    (n != 0).then(|| unsafe { out.assume_init() })
}

/// `bone` of `unit` is custom: a script drives it and the clips do not.
/// The calling system declares `get(BoneId, BoneAnim)`.
pub fn is_custom(unit: Entity, bone: u16) -> bool {
    Bones::of(unit).custom(bone).is_some()
}

/// A bone's model-space transform as the sim sees it ([`synced`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Synced {
    /// The bone's global: custom and rest locals composed.
    pub global: Affine,
    /// Its parent's global (the identity for the root).
    pub parent: Affine,
    /// The same at rest.
    pub rest_global: Affine,
    pub rest_parent: Affine,
}

/// Bone `bone` of a unit on model `model` with custom bones `bones`, at
/// frame `now` (`goal`: each finite segment at its end): each bone up the
/// model's tree its custom local if it has one, else its rest local (a
/// clip-driven bone counts as at rest), composed as 3x4 matrices. `None`
/// for no such model or bone.
pub fn synced(model: u64, bones: &Bones, bone: u16, now: u64, goal: bool) -> Option<Synced> {
    let links = chain(model, bone);
    let n = links.len();
    if n == 0 {
        return None;
    }
    let fs = frame_seconds();
    let (mut g, mut r) = (math::IDENTITY, math::IDENTITY);
    let (mut gp, mut rp) = (g, r);
    for k in (0..n).rev() {
        let (b, rest_local) = links[k];
        let local = match bones.custom(b) {
            Some(a) => {
                let rest = rest(model, b)?;
                let (t, q, s) = a.local(&rest, now, goal, fs);
                math::trs(t, q, s)
            }
            None => rest_local,
        };
        (gp, rp) = (g, r);
        g = math::mul(&g, &local);
        r = math::mul(&r, &rest_local);
    }
    Some(Synced {
        global: g,
        parent: gp,
        rest_global: r,
        rest_parent: rp,
    })
}

/// Direction `dir` (in the unit's frame) as `bone` sees it, with its
/// parents where they are going (a turn given to a parent counts as done;
/// a clip-driven parent counts as at rest): in the unit's frame as the
/// bone's parents are at rest, which is what [`aim_angle`] and
/// [`Animator::turn_toward`] take. Give the parents' turns first: a
/// barrel's direction is then against the turned turret. The calling
/// system declares `get(BoneId, BoneAnim)`.
pub fn dir_in(unit: Entity, model: u64, bone: u16, now: u64, dir: [f32; 3]) -> [f32; 3] {
    let bones = Bones::of(unit);
    let Some(s) = synced(model, &bones, bone, now, true) else {
        return dir;
    };
    let undo: Mat3 = math::mat3_mul(&math::mat3(&s.rest_parent), &math::mat3_inverse(&math::mat3(&s.parent)));
    math::norm(math::mat3_apply(&undo, dir))
}

#[cfg(feature = "snapshot-test")]
#[doc(hidden)]
pub fn snapshot_test_cache() -> usize {
    caches() as *const Caches as usize
}
