//! Closed forms of time (docs/animation.md §5–§7): a custom channel's
//! segment (a path and a trapezoid speed profile), a clip layer's clip time
//! and a weight ramp. The sim evaluates them at whole frames, the GPU at the
//! frame's fractional time, from the same records: nothing is stepped per
//! tick.
//!
//! Local time is seconds from a record's anchor frame:
//! `local = f32(now − anchor) · frame_seconds + frac · frame_seconds`, the
//! subtraction exact in integers ([`local_seconds`]). A finished record is
//! exact: from its end frame ([`Segment::end_frame`]) it holds its goal.

// `!(x > 0.0)` is meant: NaN counts as not positive (a snap, no ramp).
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use super::math::{Quat, Vec3, add, axis_angle, qmul, scale};
use super::{Layer, Segment, mode, segment_kind};

/// Seconds from `anchor` to frame `now` (plus `frac` of a frame), at
/// `frame_seconds` a frame. Before the anchor: 0.
pub fn local_seconds(now: u64, frac: f32, anchor: u64, frame_seconds: f32) -> f32 {
    if now < anchor {
        return 0.0;
    }
    (now - anchor) as f32 * frame_seconds + frac * frame_seconds
}

/// The first frame at or after `anchor + seconds` (seconds ≥ 0; a little
/// slack so a time that is a whole number of frames is not pushed to the
/// next one by rounding).
pub fn frame_after(anchor: u64, seconds: f32, frame_seconds: f32) -> u64 {
    if !(seconds > 0.0) {
        return anchor;
    }
    if !seconds.is_finite() {
        return u64::MAX;
    }
    let frames = crate::math::ceil(seconds / frame_seconds - 1e-3);
    anchor + frames.max(0.0) as u64
}

/// A trapezoid speed profile along a path `length` long: from speed `v0`
/// up to `top` at `accel`, cruising, then down to rest at `decel`, to stop
/// exactly at `length`. An accel or decel of 0 is instant; a top of 0 (or
/// a length of 0) snaps to the end. An infinite length (a spin) ramps to
/// `top` and holds it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Profile {
    pub length: f32,
    pub v0: f32,
    pub top: f32,
    pub accel: f32,
    pub decel: f32,
}

/// A [`Profile`] solved: phase lengths and the peak speed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plan {
    pub v0: f32,
    /// The speed reached after the first phase.
    pub peak: f32,
    /// The first phase's acceleration (signed; 0 when instant).
    pub a1: f32,
    pub t1: f32,
    pub d1: f32,
    pub t2: f32,
    pub d2: f32,
    /// The last phase's deceleration (0 when instant).
    pub a3: f32,
    pub t3: f32,
    pub length: f32,
}

impl Profile {
    pub fn plan(&self) -> Plan {
        let l = self.length;
        let snap = Plan {
            v0: 0.0,
            peak: 0.0,
            a1: 0.0,
            t1: 0.0,
            d1: 0.0,
            t2: 0.0,
            d2: 0.0,
            a3: 0.0,
            t3: 0.0,
            length: l,
        };
        if !(self.top > 0.0) || !(l > 0.0) {
            return snap;
        }
        let top = self.top;
        let v0 = self.v0.clamp(0.0, top);
        let (a, d) = (self.accel, self.decel);
        let (fa, fd) = (a > 0.0, d > 0.0);
        if l.is_infinite() {
            let (t1, d1, a1) = if fa && v0 < top {
                ((top - v0) / a, (top * top - v0 * v0) / (2.0 * a), a)
            } else {
                (0.0, 0.0, 0.0)
            };
            return Plan {
                v0,
                peak: top,
                a1,
                t1,
                d1,
                t2: f32::INFINITY,
                d2: f32::INFINITY,
                a3: 0.0,
                t3: 0.0,
                length: l,
            };
        }
        // The peak: top if the ramps fit, else where they meet.
        let ramps = |vp: f32| {
            let up = if fa { (vp * vp - v0 * v0) / (2.0 * a) } else { 0.0 };
            let down = if fd { vp * vp / (2.0 * d) } else { 0.0 };
            up + down
        };
        let mut peak = top;
        if ramps(top) > l {
            peak = match (fa, fd) {
                (true, true) => crate::math::sqrt((2.0 * a * d * l + d * v0 * v0) / (a + d)),
                (false, true) => crate::math::sqrt(2.0 * d * l),
                (true, false) => crate::math::sqrt(v0 * v0 + 2.0 * a * l),
                (false, false) => top,
            }
            .min(top);
        }
        let mut decel = d;
        if peak < v0 {
            // Too close to stop from v0 at decel: stop exactly, harder.
            peak = v0;
            decel = v0 * v0 / (2.0 * l);
        }
        let (a1, t1, d1) = if fa && peak > v0 {
            (a, (peak - v0) / a, (peak * peak - v0 * v0) / (2.0 * a))
        } else {
            (0.0, 0.0, 0.0)
        };
        let (a3, t3, d3) = if decel > 0.0 {
            (decel, peak / decel, peak * peak / (2.0 * decel))
        } else {
            (0.0, 0.0, 0.0)
        };
        let d2 = (l - d1 - d3).max(0.0);
        Plan {
            v0,
            peak,
            a1,
            t1,
            d1,
            t2: d2 / peak,
            d2,
            a3,
            t3,
            length: l,
        }
    }
}

impl Plan {
    /// Seconds to the end (infinite for a spin).
    pub fn duration(&self) -> f32 {
        self.t1 + self.t2 + self.t3
    }

    /// Distance along the path and speed at `t` seconds.
    pub fn at(&self, t: f32) -> (f32, f32) {
        let t = t.max(0.0);
        if t < self.t1 {
            let v = self.v0 + self.a1 * t;
            return (self.v0 * t + 0.5 * self.a1 * t * t, v);
        }
        let u = t - self.t1;
        if u < self.t2 {
            return (self.d1 + self.peak * u, self.peak);
        }
        let w = u - self.t2;
        if w < self.t3 {
            let s = self.d1 + self.d2 + self.peak * w - 0.5 * self.a3 * w * w;
            return (s.min(self.length), self.peak - self.a3 * w);
        }
        (self.length, 0.0)
    }
}

impl Segment {
    pub fn profile(&self) -> Profile {
        Profile {
            length: self.length,
            v0: self.v0,
            top: self.top,
            accel: self.accel,
            decel: self.decel,
        }
    }

    pub fn is_active(&self) -> bool {
        self.kind != segment_kind::NONE
    }

    /// A spin that has no end.
    pub fn is_endless(&self) -> bool {
        self.kind != segment_kind::NONE && self.length.is_infinite()
    }

    /// The frame it holds its goal from (`u64::MAX` for a spin).
    pub fn end_frame(&self, frame_seconds: f32) -> u64 {
        frame_after(self.anchor, self.profile().plan().duration(), frame_seconds)
    }

    /// Distance along the path and speed at frame `now` + `frac`: exactly
    /// the goal from the end frame on. A spin's distance is taken modulo a
    /// full turn (the same rotation, a small number).
    pub fn distance(&self, now: u64, frac: f32, frame_seconds: f32) -> (f32, f32) {
        let plan = self.profile().plan();
        if !self.length.is_infinite() && now >= frame_after(self.anchor, plan.duration(), frame_seconds) {
            return (self.length, 0.0);
        }
        let (s, v) = plan.at(local_seconds(now, frac, self.anchor, frame_seconds));
        if self.length.is_infinite() {
            let tau = super::math::TAU;
            return (s - tau * crate::math::floor(s / tau), v);
        }
        (s, v)
    }

    /// The rotation at a distance along a rotation segment.
    pub fn rotation_at(&self, s: f32) -> Quat {
        qmul(self.start, axis_angle(self.dir, s))
    }

    /// The translation or scale at a distance along a linear segment.
    pub fn vector_at(&self, s: f32) -> Vec3 {
        add([self.start[0], self.start[1], self.start[2]], scale(self.dir, s))
    }

    /// The rotation at its end (its current one for a spin, at `now`).
    pub fn rotation_goal(&self, now: u64, frame_seconds: f32) -> Quat {
        let s = if self.length.is_infinite() {
            self.distance(now, 0.0, frame_seconds).0
        } else {
            self.length
        };
        self.rotation_at(s)
    }
}

/// A weight ramp `(from, to)` over `seconds` from frame `anchor`, at frame
/// `now` + `frac`.
pub fn weight(from: f32, to: f32, anchor: u64, seconds: f32, now: u64, frac: f32, frame_seconds: f32) -> f32 {
    if !(seconds > 0.0) {
        return to;
    }
    let t = local_seconds(now, frac, anchor, frame_seconds) / seconds;
    if t >= 1.0 { to } else { from + (to - from) * t }
}

impl Layer {
    /// The layer's weight at frame `now` + `frac`.
    pub fn weight_at(&self, now: u64, frac: f32, frame_seconds: f32) -> f32 {
        weight(
            self.w_from,
            self.w_to,
            self.w_anchor,
            self.w_seconds,
            now,
            frac,
            frame_seconds,
        )
    }

    /// Clip seconds played at frame `now` + `frac`, not yet wrapped: its
    /// start plus speed times local time.
    pub fn raw_time(&self, now: u64, frac: f32, frame_seconds: f32) -> f32 {
        self.start_at + self.speed * local_seconds(now, frac, self.anchor, frame_seconds)
    }

    /// The time in a clip `duration` long at frame `now` + `frac`, as its
    /// mode plays it (`0..=duration`).
    pub fn clip_time(&self, duration: f32, now: u64, frac: f32, frame_seconds: f32) -> f32 {
        wrap_time(self.mode, self.raw_time(now, frac, frame_seconds), duration)
    }

    /// The frame a `once` clip `duration` long reaches its end (its start
    /// for a reverse play); `u64::MAX` for a loop, a ping-pong or a stopped
    /// clip.
    pub fn end_frame(&self, duration: f32, frame_seconds: f32) -> u64 {
        if self.mode != mode::ONCE || self.speed == 0.0 || self.clip == 0 {
            return u64::MAX;
        }
        let left = if self.speed > 0.0 {
            duration - self.start_at
        } else {
            self.start_at
        };
        frame_after(self.anchor, left.max(0.0) / self.speed.abs(), frame_seconds)
    }
}

/// `t` seconds into a clip `duration` long as `mode` plays it.
pub fn wrap_time(mode_: u8, t: f32, duration: f32) -> f32 {
    if !(duration > 0.0) {
        return 0.0;
    }
    match mode_ {
        mode::ONCE => t.clamp(0.0, duration),
        mode::PING_PONG => {
            let p = 2.0 * duration;
            let u = t - p * crate::math::floor(t / p);
            if u > duration { p - u } else { u }
        }
        _ => t - duration * crate::math::floor(t / duration),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prof(length: f32, v0: f32, top: f32, accel: f32, decel: f32) -> Plan {
        Profile {
            length,
            v0,
            top,
            accel,
            decel,
        }
        .plan()
    }

    #[test]
    fn trapezoids_end_at_their_length_at_rest() {
        for p in [
            prof(10.0, 0.0, 2.0, 1.0, 1.0),
            prof(1.0, 0.0, 2.0, 1.0, 1.0),
            prof(1.0, 0.0, 2.0, 0.0, 0.0),
            prof(1.0, 0.0, 2.0, 4.0, 0.0),
            prof(1.0, 0.0, 2.0, 0.0, 4.0),
            prof(3.0, 1.5, 2.0, 1.0, 2.0),
            prof(0.1, 3.0, 4.0, 1.0, 1.0),
        ] {
            let end = p.duration();
            let (s, v) = p.at(end);
            assert!((s - p.length).abs() < 1e-4 && v == 0.0, "{p:?}: {s} {v}");
            // Monotonic, never past the length, speed within the peak.
            let mut last = 0.0;
            for i in 0..=100 {
                let (s, v) = p.at(end * i as f32 / 100.0);
                assert!(
                    s + 1e-5 >= last && s <= p.length + 1e-5 && v <= p.peak + 1e-5,
                    "{p:?} at {i}"
                );
                last = s;
            }
        }
        // Triangle: 1 m at accel = decel = 1 peaks at 1 m/s after 1 s.
        let p = prof(1.0, 0.0, 2.0, 1.0, 1.0);
        assert!((p.peak - 1.0).abs() < 1e-6 && (p.duration() - 2.0).abs() < 1e-6);
        // Instant ramps: length over top.
        assert!((prof(1.0, 0.0, 2.0, 0.0, 0.0).duration() - 0.5).abs() < 1e-6);
        // No speed: a snap.
        assert_eq!(prof(1.0, 0.0, 0.0, 1.0, 1.0).duration(), 0.0);
    }

    #[test]
    fn spins_ramp_and_hold() {
        let p = prof(f32::INFINITY, 0.0, 2.0, 1.0, 0.0);
        assert_eq!(p.duration(), f32::INFINITY);
        assert_eq!(p.at(1.0), (0.5, 1.0));
        assert_eq!(p.at(3.0), (2.0 + 2.0, 2.0));
    }

    #[test]
    fn end_frames_take_any_frame_length() {
        assert_eq!(frame_after(100, 1.0, 1.0 / 30.0), 130);
        assert_eq!(frame_after(100, 1.0, 1.0 / 10.0), 110);
        assert_eq!(frame_after(100, 1.01, 1.0 / 10.0), 111);
        assert_eq!(frame_after(5, 0.0, 1.0 / 30.0), 5);
        assert_eq!(frame_after(5, f32::INFINITY, 1.0 / 30.0), u64::MAX);
    }

    #[test]
    fn clip_times_follow_the_mode() {
        assert_eq!(wrap_time(mode::LOOP, 2.5, 1.0), 0.5);
        assert_eq!(wrap_time(mode::LOOP, -0.25, 1.0), 0.75);
        assert_eq!(wrap_time(mode::PING_PONG, 1.25, 1.0), 0.75);
        assert_eq!(wrap_time(mode::PING_PONG, 2.25, 1.0), 0.25);
        assert_eq!(wrap_time(mode::ONCE, 3.0, 1.0), 1.0);
        let layer = Layer {
            clip: 1,
            mode: mode::ONCE,
            anchor: 30,
            start_at: 0.5,
            speed: -0.5,
            ..Layer::default()
        };
        // From 0.5 s back to 0 at half speed: 1 s, 30 frames at 30 Hz.
        assert_eq!(layer.end_frame(2.0, 1.0 / 30.0), 60);
        assert_eq!(layer.clip_time(2.0, 45, 0.0, 1.0 / 30.0), 0.25);
    }
}
