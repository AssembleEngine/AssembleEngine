//! A picture of a model without a GPU: its full level at rest, drawn on the
//! CPU from one fixed side, to look at a wreck next to its source.
//!
//! It shows the shape and the stains, not the textures: each triangle is its
//! material's base colour times the vertex colour, lit from one side. Back
//! faces of a one-sided material are left out, as the renderer leaves them
//! out, so a hole shows as a hole. The ground (y = 0) is a chequered plane
//! that hides what lies under it.

use ae_model::{Bounds, Model, pose};
use glam::{Mat3, Vec3};

/// The camera: where it looks from, in degrees.
#[derive(Clone, Copy, Debug)]
pub struct View {
    /// About the vertical, from +X towards +Z.
    pub azimuth: f32,
    pub elevation: f32,
}

impl Default for View {
    fn default() -> Self {
        View {
            azimuth: 40.0,
            elevation: 28.0,
        }
    }
}

/// `model` as `width * height` RGB bytes (sRGB), fitted to `frame` (give
/// two models the same box to see them at one size).
pub fn render(model: &Model, frame: &Bounds, view: View, width: usize, height: usize) -> Vec<u8> {
    let (az, el) = (view.azimuth.to_radians(), view.elevation.to_radians());
    let back = Vec3::new(
        libm::cosf(el) * libm::cosf(az),
        libm::sinf(el),
        libm::cosf(el) * libm::sinf(az),
    );
    let forward = -back;
    let right = forward.cross(Vec3::Y).normalize();
    let up = right.cross(forward);
    let (lo, hi) = (Vec3::from(frame.min), Vec3::from(frame.max));
    let centre = (lo + hi) / 2.0;
    let radius = ((hi - lo).length() / 2.0).max(1e-6);
    let pixels = 0.5 * 0.95 * width.min(height) as f32 / radius;
    let light = Vec3::new(0.35, 0.85, 0.4).normalize();
    // A point's pixel and its depth along the view.
    let project = |p: Vec3| {
        let d = p - centre;
        Vec3::new(
            width as f32 / 2.0 + d.dot(right) * pixels,
            height as f32 / 2.0 - d.dot(up) * pixels,
            d.dot(forward),
        )
    };
    let mut depth = vec![f32::INFINITY; width * height];
    let mut image = vec![Vec3::ZERO; width * height];

    let palette = pose::rest_palette(model);
    for prim in &model.primitives {
        let material = &model.materials[prim.material as usize];
        let base = Vec3::new(material.base_color[0], material.base_color[1], material.base_color[2]);
        let vertices = &model.vertices[prim.first_vertex as usize..(prim.first_vertex + prim.vertex_count) as usize];
        let indices = &model.indices[prim.first_index as usize..(prim.first_index + prim.index_count) as usize];
        for t in indices.as_chunks::<3>().0 {
            let corner = [0, 1, 2].map(|k| {
                let v = &vertices[t[k] as usize];
                let turn = Mat3::from_mat4(palette[v.joints[0] as usize]);
                let colour = Vec3::new(v.color[0] as f32, v.color[1] as f32, v.color[2] as f32) / 65535.0;
                (
                    pose::skin(v, &palette),
                    (turn * Vec3::from(v.normal)).normalize_or_zero(),
                    colour,
                )
            });
            let world = corner.map(|c| c.0);
            let facing = (world[1] - world[0]).cross(world[2] - world[0]);
            let away = facing.dot(forward) > 0.0;
            if away && !material.double_sided {
                continue;
            }
            let s = world.map(project);
            let area = (s[1] - s[0]).truncate().perp_dot((s[2] - s[0]).truncate());
            if area == 0.0 {
                continue;
            }
            let x0 = s.iter().fold(f32::INFINITY, |m, p| m.min(p.x)).floor().max(0.0) as usize;
            let x1 = (s.iter().fold(0.0f32, |m, p| m.max(p.x)).ceil() as usize).min(width.saturating_sub(1));
            let y0 = s.iter().fold(f32::INFINITY, |m, p| m.min(p.y)).floor().max(0.0) as usize;
            let y1 = (s.iter().fold(0.0f32, |m, p| m.max(p.y)).ceil() as usize).min(height.saturating_sub(1));
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let p = glam::Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                    let edge = |a: Vec3, b: Vec3| (b.truncate() - a.truncate()).perp_dot(p - a.truncate()) / area;
                    let w = [edge(s[1], s[2]), edge(s[2], s[0]), edge(s[0], s[1])];
                    if w.iter().any(|x| *x < 0.0) {
                        continue;
                    }
                    let z = w[0] * s[0].z + w[1] * s[1].z + w[2] * s[2].z;
                    if z >= depth[y * width + x] {
                        continue;
                    }
                    let mut normal = (corner[0].1 * w[0] + corner[1].1 * w[1] + corner[2].1 * w[2]).normalize_or_zero();
                    if away {
                        normal = -normal;
                    }
                    let colour = corner[0].2 * w[0] + corner[1].2 * w[1] + corner[2].2 * w[2];
                    depth[y * width + x] = z;
                    image[y * width + x] = base * colour * (0.28 + 0.72 * normal.dot(light).max(0.0));
                }
            }
        }
    }

    // The ground: where the view's ray meets y = 0 nearer than the model.
    let tile = radius / 4.0;
    for y in 0..height {
        for x in 0..width {
            let on = centre
                + right * ((x as f32 + 0.5 - width as f32 / 2.0) / pixels)
                + up * ((height as f32 / 2.0 - y as f32 - 0.5) / pixels);
            let z = -on.y / forward.y;
            let pixel = &mut image[y * width + x];
            if forward.y < 0.0 && z < depth[y * width + x] {
                let at = on + forward * z;
                let odd = ((at.x / tile).floor() + (at.z / tile).floor()).rem_euclid(2.0) == 1.0;
                *pixel = Vec3::splat(if odd { 0.2 } else { 0.24 });
            } else if depth[y * width + x] == f32::INFINITY {
                *pixel = Vec3::splat(0.05);
            }
        }
    }
    image
        .iter()
        .flat_map(|c| {
            c.to_array()
                .map(|x| (libm::powf(x.clamp(0.0, 1.0), 1.0 / 2.2) * 255.0).round() as u8)
        })
        .collect()
}

/// Binary PPM (P6) of `rgb`.
pub fn ppm(rgb: &[u8], width: usize, height: usize) -> Vec<u8> {
    let mut out = format!("P6\n{width} {height}\n255\n").into_bytes();
    out.extend_from_slice(rgb);
    out
}
