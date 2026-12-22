//! Where the pieces come to lie: each piece, and what is left standing, as
//! one rigid body turned and set on the ground (y = 0).
//!
//! No physics: a piece tries a few attitudes and keeps the one that lies
//! lowest, lands some way out from where it was, and beds in a little.
//! Pieces may overlap (a pile).

use crate::recipe::Recipe;
use crate::rng::Rng;
use glam::{Quat, Vec3};

/// `x` goes to `rotation * x + translation`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placement {
    pub rotation: Quat,
    pub translation: Vec3,
}

impl Placement {
    pub const STAY: Placement = Placement {
        rotation: Quat::IDENTITY,
        translation: Vec3::ZERO,
    };

    pub fn apply(&self, p: Vec3) -> Vec3 {
        self.rotation * p + self.translation
    }

    pub fn matrix(&self) -> glam::Mat4 {
        glam::Mat4::from_rotation_translation(self.rotation, self.translation)
    }
}

const ATTITUDES: usize = 16;

/// The lowest and highest of `points` about `pivot` after `turn`.
fn span(points: &[Vec3], pivot: Vec3, turn: Quat) -> (f32, f32) {
    points.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), p| {
        let y = (turn * (*p - pivot)).y;
        (lo.min(y), hi.max(y))
    })
}

/// A piece broken off: `points` are its welds, `centre` its surface's,
/// `middle` the model's. `scale`: the footprint.
pub fn piece(points: &[Vec3], centre: Vec3, middle: Vec3, recipe: &Recipe, scale: f32, rng: &mut Rng) -> Placement {
    // A toppling piece turns about its base: the middle of its lowest
    // twentieth.
    let pivot = if recipe.topple {
        let (lo, hi) = span(points, Vec3::ZERO, Quat::IDENTITY);
        let (mut sum, mut n) = (Vec3::ZERO, 0.0f32);
        for p in points.iter().filter(|p| p.y <= lo + 0.05 * (hi - lo)) {
            sum += *p;
            n += 1.0;
        }
        if n > 0.0 { sum / n } else { centre }
    } else {
        centre
    };
    let mut best = (f32::INFINITY, Quat::IDENTITY);
    for _ in 0..ATTITUDES {
        let turn = if recipe.topple {
            let by = rng.heading();
            // Over the axis level with the way it falls and across it.
            let by = recipe.heading.map_or(by, |to| {
                let (sin, cos) = libm::sincosf(to.to_radians());
                Vec3::new(sin, 0.0, -cos)
            });
            Quat::from_axis_angle(by, rng.range(80.0f32, 100.0).to_radians())
        } else {
            Quat::IDENTITY.slerp(rng.rotation(), recipe.tumble)
        };
        // How high the piece's centre lies above its lowest point.
        let height = (turn * (centre - pivot)).y - span(points, pivot, turn).0;
        if height < best.0 {
            best = (height, turn);
        }
    }
    let turn = best.1;
    let (lo, hi) = span(points, pivot, turn);
    let out = Vec3::new(centre.x - middle.x, 0.0, centre.z - middle.z);
    let out = if out.length() > 1e-3 * scale {
        Quat::from_rotation_y(rng.range(-0.5, 0.5)) * out.normalize()
    } else {
        rng.heading()
    };
    let shift = out * (recipe.scatter * scale * rng.range(0.4, 1.0));
    // Its lowest point on the ground, bedded in.
    let down = -(pivot.y + lo) - recipe.sink * (hi - lo);
    Placement {
        rotation: turn,
        translation: pivot - turn * pivot + shift + Vec3::Y * down,
    }
}

/// What is left standing: leant over about the middle of its base, and
/// brought down to the ground if it hangs above it.
pub fn body(points: &[Vec3], recipe: &Recipe, rng: &mut Rng) -> Placement {
    if !recipe.drop || points.is_empty() {
        return Placement::STAY;
    }
    let (lo, _) = span(points, Vec3::ZERO, Quat::IDENTITY);
    let middle = points.iter().fold(Vec3::ZERO, |s, p| s + *p) / points.len() as f32;
    let pivot = Vec3::new(middle.x, lo, middle.z);
    let turn = Quat::from_axis_angle(rng.heading(), (recipe.lean * rng.range(0.6, 1.0)).to_radians());
    let (lo, _) = span(points, pivot, turn);
    Placement {
        rotation: turn,
        translation: pivot - turn * pivot - Vec3::Y * (pivot.y + lo),
    }
}
