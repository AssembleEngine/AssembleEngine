//! RTS-style orbit camera: pans over the map, zooms with the wheel.

use glam::{Mat4, Vec2, Vec3};

#[derive(Clone, Copy, Debug)]
pub struct Camera {
    /// Ground point looked at (world x, z).
    pub target: Vec2,
    pub ground: f32,
    pub distance: f32,
    pub yaw: f32,
    pub pitch: f32,
    pub fov_y: f32,
}

impl Camera {
    /// The eye's least height over the ground, metres.
    pub const CLEARANCE: f32 = 4.0;
    /// How fast [`Self::rise_ahead`] changes with the zoom, radians per
    /// octave.
    const RISE_PER_OCTAVE: f32 = 0.35;
    /// The steepest raised view, radians.
    const STEEPEST: f32 = 1.55;
    /// The closest distance [`Self::rise_ahead`] looks at, metres, and its
    /// steps per octave from there on.
    const AHEAD_FROM: f32 = 20.0;
    const AHEAD_STEPS: f32 = 128.0;

    pub fn target3(&self) -> Vec3 {
        Vec3::new(self.target.x, self.ground, self.target.y)
    }

    pub fn offset_dir(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        Vec3::new(cp * sy, sp, cp * cy)
    }

    pub fn eye(&self, terrain_height: impl Fn(Vec2) -> f32) -> Vec3 {
        self.eye_raised(0.0, terrain_height)
    }

    /// [`Self::eye`] raised by `rise` radians over the pitch, straight up
    /// ([`Self::rise_ahead`]).
    pub fn eye_raised(&self, rise: f32, terrain_height: impl Fn(Vec2) -> f32) -> Vec3 {
        let mut e = self.target3() + self.offset_dir() * self.distance;
        if rise > 0.0 {
            let up = (self.pitch + rise).min(Self::STEEPEST).tan() * self.pitch.cos() * self.distance;
            e.y = e.y.max(self.ground + up);
        }
        e.y = e.y.max(terrain_height(Vec2::new(e.x, e.z)) + Self::CLEARANCE);
        e
    }

    /// How far over its pitch the camera looks down (radians) so that a zoom
    /// rises for a hill before the eye reaches it: the most that any
    /// distance along the orbit's ray needs to clear the ground, less
    /// [`Self::RISE_PER_OCTAVE`] for each octave of zoom between there and
    /// here. A zoom then tilts the view by a bounded amount per notch, where
    /// [`Self::eye`] follows the hill's every slope. 0 with no hill near.
    /// `top`: no ground is higher (the search ends where the ray is above
    /// it).
    pub fn rise_ahead(&self, top: f32, terrain_height: impl Fn(Vec2) -> f32) -> f32 {
        let dir = self.offset_dir();
        let (flat, across) = (Vec2::new(dir.x, dir.z), self.pitch.cos());
        // Looking up, the ray runs into the ground farther out: a level ray
        // stands in, so only hills count.
        let pitch = self.pitch.max(0.0);
        let needed = |ground: f32, s: f32| (ground + Self::CLEARANCE - self.ground).atan2(across * s) - pitch;
        let mut rise = 0.0f32;
        // The distances are fixed (not relative to this one), so the rise is
        // continuous in the distance.
        for i in 0.. {
            let s = Self::AHEAD_FROM * (i as f32 / Self::AHEAD_STEPS).exp2();
            let octaves = (s / self.distance).log2();
            if needed(top, s) <= Self::RISE_PER_OCTAVE * octaves.max(0.0) {
                break;
            }
            let least = Self::RISE_PER_OCTAVE * octaves.abs();
            // Nothing needs more than straight down.
            if least < std::f32::consts::FRAC_PI_2 {
                rise = rise.max(needed(terrain_height(self.target + flat * s), s) - least);
            }
        }
        rise
    }

    /// Horizontal unit vectors (forward = screen up, right = screen right) as world (x, z).
    pub fn ground_axes(&self) -> (Vec2, Vec2) {
        let (s, c) = self.yaw.sin_cos();
        (Vec2::new(-s, -c), Vec2::new(c, -s))
    }

    pub fn view(&self, eye: Vec3) -> Mat4 {
        Mat4::look_at_rh(eye, self.target3(), Vec3::Y)
    }

    /// The near plane of [`Self::proj`].
    pub fn near(&self) -> f32 {
        (self.distance * 0.002).clamp(0.25, 20.0)
    }

    /// Reverse-Z infinite projection for Vulkan (y down in clip space).
    pub fn proj(&self, aspect: f32) -> Mat4 {
        let mut p = Mat4::perspective_infinite_reverse_rh(self.fov_y, aspect, self.near());
        p.y_axis.y = -p.y_axis.y;
        p
    }

    /// Pixels per world unit at unit distance.
    pub fn proj_scale(&self, viewport_height: f32) -> f32 {
        viewport_height / (2.0 * (self.fov_y * 0.5).tan())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sound's listener takes `right = forward × up` (`ae_audio`'s
    /// `space`, the `Listener` command): the view the frame hands the
    /// module (`FrameData.view`) agrees, its first row is that right, and a
    /// point to that side lands right of the screen's centre.
    #[test]
    fn the_views_right_is_forward_cross_up() {
        for (yaw, pitch) in [(0.0, 0.9), (1.3, 0.5), (-2.4, 1.2), (3.0, 0.2)] {
            let camera = Camera {
                target: Vec2::new(40.0, -25.0),
                ground: 3.0,
                distance: 120.0,
                yaw,
                pitch,
                fov_y: 0.8,
            };
            let eye = camera.eye(|_| 0.0);
            let view = camera.view(eye);
            let forward = (camera.target3() - eye).normalize();
            let right = forward.cross(Vec3::Y).normalize();
            let row = view.row(0).truncate();
            assert!((row - right).length() < 1e-5, "yaw {yaw}: {row} against {right}");
            let clip = camera.proj(1.5) * view * (camera.target3() + right * 10.0).extend(1.0);
            assert!(clip.x / clip.w > 0.1, "yaw {yaw}: {clip}");
        }
    }
}
