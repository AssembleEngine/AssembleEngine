//! Picking units on their volumes (the HUD's, `ui.rs`): a click's ray
//! through the frame's camera against each own unit's [`Volume`], placed
//! at its ground point and turned by its orientation (tilt and all), the
//! nearest hit winning; a drag box takes the units whose volume's centre
//! projects inside it. Plain math, so the module's host tests run it.

use ae_skirmish_components::{VOLUME_BOX, VOLUME_CYLINDER, VOLUME_ELLIPSOID, VOLUME_SPHERE, Volume};
use glam::{Mat4, Quat, Vec2, Vec3, Vec4};

/// A unit as picking sees it: its ground point (x, height, y), its
/// orientation and its volume.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placed {
    pub ground: Vec3,
    pub rot: Quat,
    pub volume: Volume,
}

impl Placed {
    /// Its volume's centre in the world.
    pub fn centre(&self) -> Vec3 {
        self.ground + self.rot * Vec3::from(self.volume.centre)
    }
}

/// The frame's camera: world to clip space and the drawable's size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub matrix: Mat4,
    pub size: Vec2,
}

/// A line through the camera: points `origin + t * dir`, `dir` pointing
/// away from the camera (clip w grows along it).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ray {
    pub origin: Vec3,
    pub dir: Vec3,
}

impl Camera {
    pub fn new(matrix: [f32; 16], size: [f32; 2]) -> Self {
        Self {
            matrix: Mat4::from_cols_array(&matrix),
            size: Vec2::from(size),
        }
    }

    /// Where world point `p` is on the screen (pixels) and its clip w;
    /// `None` behind the camera.
    pub fn project(&self, p: Vec3) -> Option<(Vec2, f32)> {
        let c = self.matrix * p.extend(1.0);
        (c.w > 0.0).then(|| ((Vec2::new(c.x, c.y) / c.w + 1.0) * 0.5 * self.size, c.w))
    }

    /// Clip w of world point `p` (its distance along the view).
    fn depth(&self, p: Vec3) -> f32 {
        self.matrix.row(3).dot(p.extend(1.0))
    }

    /// The line through pixel `at`: two points of it at clip depths 0.25
    /// and 0.75 (finite whichever way depth runs), turned to point away
    /// from the camera.
    pub fn ray(&self, at: Vec2) -> Option<Ray> {
        let ndc = at / self.size * 2.0 - 1.0;
        let inverse = self.matrix.inverse();
        let point = |z: f32| {
            let p = inverse * Vec4::new(ndc.x, ndc.y, z, 1.0);
            (p.w.abs() > 1e-12).then(|| p.truncate() / p.w)
        };
        let (a, b) = (point(0.25)?, point(0.75)?);
        let mut dir = (b - a).normalize_or_zero();
        if dir == Vec3::ZERO {
            return None;
        }
        if self.matrix.row(3).dot(dir.extend(0.0)) < 0.0 {
            dir = -dir;
        }
        Some(Ray { origin: a, dir })
    }

    /// The nearest of `units` the ray through pixel `at` hits in front of
    /// the camera: its index.
    pub fn pick(&self, at: Vec2, units: &[Placed]) -> Option<usize> {
        let ray = self.ray(at)?;
        units
            .iter()
            .enumerate()
            .filter_map(|(k, u)| {
                let (enter, exit) = hit(&ray, u)?;
                // The entry, or the exit when the camera is inside it.
                [enter, exit]
                    .into_iter()
                    .map(|t| self.depth(ray.origin + ray.dir * t))
                    .find(|&w| w > 0.0)
                    .map(|w| (k, w))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(k, _)| k)
    }
}

/// Where `ray` enters and leaves `u`'s volume (line parameters), if it
/// meets it.
pub fn hit(ray: &Ray, u: &Placed) -> Option<(f32, f32)> {
    let v = &u.volume;
    let back = u.rot.inverse();
    let o = back * (ray.origin - u.ground) - Vec3::from(v.centre);
    let d = back * ray.dir;
    let half = Vec3::from(v.half);
    match v.shape {
        VOLUME_SPHERE => ball(o, d, half.x),
        VOLUME_ELLIPSOID if half.min_element() > 0.0 => ball(o / half, d / half, 1.0),
        VOLUME_BOX => slabs(o, d, half, [true; 3]),
        VOLUME_CYLINDER => {
            let side = disc(Vec2::new(o.x, o.z), Vec2::new(d.x, d.z), half.x)?;
            let caps = slabs(o, d, Vec3::new(0.0, half.y, 0.0), [false, true, false])?;
            let (enter, exit) = (side.0.max(caps.0), side.1.min(caps.1));
            (enter <= exit).then_some((enter, exit))
        }
        _ => None,
    }
}

/// The line `o + t d` against the ball of radius `r` about the origin.
fn ball(o: Vec3, d: Vec3, r: f32) -> Option<(f32, f32)> {
    let (a, b, c) = (d.dot(d), o.dot(d), o.dot(o) - r * r);
    let disc = b * b - a * c;
    (a > 0.0 && disc >= 0.0).then(|| {
        let s = disc.sqrt();
        ((-b - s) / a, (-b + s) / a)
    })
}

/// The line `o + t d` (2-d) against the disc of radius `r`: the whole line
/// when it runs along the axis inside it.
fn disc(o: Vec2, d: Vec2, r: f32) -> Option<(f32, f32)> {
    let (a, b, c) = (d.dot(d), o.dot(d), o.dot(o) - r * r);
    if a < 1e-12 {
        return (c <= 0.0).then_some((f32::NEG_INFINITY, f32::INFINITY));
    }
    let disc = b * b - a * c;
    (disc >= 0.0).then(|| {
        let s = disc.sqrt();
        ((-b - s) / a, (-b + s) / a)
    })
}

/// The line `o + t d` against `|p[k]| <= half[k]` on the axes `on`.
fn slabs(o: Vec3, d: Vec3, half: Vec3, on: [bool; 3]) -> Option<(f32, f32)> {
    let (mut enter, mut exit) = (f32::NEG_INFINITY, f32::INFINITY);
    for k in (0..3).filter(|&k| on[k]) {
        if d[k].abs() < 1e-12 {
            if o[k].abs() > half[k] {
                return None;
            }
            continue;
        }
        let (a, b) = ((-half[k] - o[k]) / d[k], (half[k] - o[k]) / d[k]);
        enter = enter.max(a.min(b));
        exit = exit.min(a.max(b));
    }
    (enter <= exit).then_some((enter, exit))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A camera 100 m up and 100 m back (-z) looking at the origin,
    /// 800 × 600, standard depth.
    fn camera() -> Camera {
        let view = Mat4::look_at_rh(Vec3::new(0.0, 100.0, -100.0), Vec3::ZERO, Vec3::Y);
        let proj = Mat4::perspective_rh(1.0, 800.0 / 600.0, 0.5, 2000.0);
        Camera {
            matrix: proj * view,
            size: Vec2::new(800.0, 600.0),
        }
    }

    fn unit(at: Vec3, rot: Quat, shape: u32, centre: [f32; 3], half: [f32; 3]) -> Placed {
        Placed {
            ground: at,
            rot,
            volume: Volume { shape, centre, half },
        }
    }

    /// The client's camera (`ae_render::terrain::camera`): infinite
    /// reversed depth, y flipped for Vulkan.
    fn client_camera() -> Camera {
        let view = Mat4::look_at_rh(Vec3::new(0.0, 100.0, -100.0), Vec3::ZERO, Vec3::Y);
        let mut proj = Mat4::perspective_infinite_reverse_rh(1.0, 800.0 / 600.0, 0.5);
        proj.y_axis.y = -proj.y_axis.y;
        Camera {
            matrix: proj * view,
            size: Vec2::new(800.0, 600.0),
        }
    }

    /// The ray through a point's pixel passes through the point, and
    /// points away from the camera, with standard depth and with the
    /// client's.
    #[test]
    fn the_ray_through_a_pixel_meets_what_projects_there() {
        for c in [camera(), client_camera()] {
            for p in [Vec3::ZERO, Vec3::new(20.0, 3.0, 15.0), Vec3::new(-40.0, 10.0, 60.0)] {
                let (px, _) = c.project(p).unwrap();
                let ray = c.ray(px).unwrap();
                let t = (p - ray.origin).dot(ray.dir);
                assert!((ray.origin + ray.dir * t - p).length() < 1e-2, "{p}");
                assert!(c.depth(ray.origin + ray.dir) > c.depth(ray.origin));
            }
            let u = unit(
                Vec3::new(10.0, 5.0, 20.0),
                Quat::IDENTITY,
                VOLUME_BOX,
                [0.0, 1.0, 0.0],
                [3.0, 1.0, 1.0],
            );
            assert_eq!(c.pick(c.project(u.centre()).unwrap().0, &[u]), Some(0));
        }
    }

    /// Each shape is hit where it is and missed beside it; a box turned a
    /// quarter about up is hit along its length across, and a tilted
    /// cylinder by its lean.
    #[test]
    fn each_shape_is_hit_where_it_stands() {
        let c = camera();
        let at = Vec3::new(10.0, 5.0, 20.0);
        let shapes = [
            (VOLUME_SPHERE, [0.0, 2.0, 0.0], [2.0, 0.0, 0.0]),
            (VOLUME_BOX, [0.0, 1.0, 0.0], [3.0, 1.0, 1.0]),
            (VOLUME_CYLINDER, [0.0, 2.0, 0.0], [1.5, 2.0, 0.0]),
            (VOLUME_ELLIPSOID, [0.0, 1.0, 0.0], [3.0, 1.0, 1.0]),
        ];
        for (shape, centre, half) in shapes {
            let u = unit(at, Quat::IDENTITY, shape, centre, half);
            let (px, _) = c.project(u.centre()).unwrap();
            assert_eq!(c.pick(px, &[u]), Some(0), "shape {shape} at its centre");
            let (beside, _) = c.project(u.centre() + Vec3::new(8.0, 0.0, 0.0)).unwrap();
            assert_eq!(c.pick(beside, &[u]), None, "shape {shape} beside it");
        }
        // A 6 m box (along its forward) turned to point along +z: 2.5 m
        // along z is in it, 2.5 m along x is not.
        let turned = unit(
            at,
            Quat::from_rotation_y(-std::f32::consts::FRAC_PI_2),
            VOLUME_BOX,
            [0.0, 1.0, 0.0],
            [3.0, 1.0, 1.0],
        );
        let on = |d: Vec3| c.project(turned.ground + Vec3::Y + d).unwrap().0;
        assert_eq!(c.pick(on(Vec3::new(0.0, 0.0, 2.5)), &[turned]), Some(0));
        assert_eq!(c.pick(on(Vec3::new(2.5, 0.0, 0.0)), &[turned]), None);
        // A cylinder 8 m tall leaning 30 degrees toward +x: its top is
        // about 3.5 m over.
        let lean = unit(
            at,
            Quat::from_rotation_z(-std::f32::consts::FRAC_PI_6),
            VOLUME_CYLINDER,
            [0.0, 4.0, 0.0],
            [0.5, 4.0, 0.0],
        );
        let top = lean.ground + lean.rot * Vec3::new(0.0, 7.5, 0.0);
        assert!(top.x > at.x + 3.0);
        assert_eq!(c.pick(c.project(top).unwrap().0, &[lean]), Some(0));
        let upright_top = at + Vec3::new(0.0, 7.5, 0.0);
        assert_eq!(c.pick(c.project(upright_top).unwrap().0, &[lean]), None);
    }

    /// Of two volumes on one ray the nearer wins, whichever comes first.
    #[test]
    fn the_nearest_hit_wins() {
        let c = camera();
        let near = unit(
            Vec3::new(0.0, 0.0, -10.0),
            Quat::IDENTITY,
            VOLUME_SPHERE,
            [0.0; 3],
            [3.0, 0.0, 0.0],
        );
        let (px, _) = c.project(near.ground).unwrap();
        let ray = c.ray(px).unwrap();
        let far_at = ray.origin + ray.dir * ((near.ground - ray.origin).dot(ray.dir) + 30.0);
        let far = unit(far_at, Quat::IDENTITY, VOLUME_SPHERE, [0.0; 3], [3.0, 0.0, 0.0]);
        assert_eq!(c.pick(px, &[far, near]), Some(1));
        assert_eq!(c.pick(px, &[near, far]), Some(0));
    }
}
