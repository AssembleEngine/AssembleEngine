//! The tool's random numbers and noise: a seed gives the same wreck on every
//! machine. Each stage draws from its own stream ([`Rng::new`]), so a
//! recipe's knob of one stage does not reshuffle the others.

use glam::{Quat, Vec3};
use std::f32::consts::{PI, TAU};

/// SplitMix64.
pub struct Rng(u64);

fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

const STEP: u64 = 0x9E37_79B9_7F4A_7C15;

impl Rng {
    /// Stream `stream` of `seed`.
    pub fn new(seed: u64, stream: u64) -> Rng {
        Rng(mix(seed ^ mix(stream.wrapping_add(STEP))))
    }

    pub fn bits(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(STEP);
        mix(self.0)
    }

    /// In [0, 1).
    pub fn unit(&mut self) -> f32 {
        (self.bits() >> 40) as f32 / 16_777_216.0
    }

    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }

    /// In `0..n`.
    pub fn below(&mut self, n: usize) -> usize {
        (self.bits() % n as u64) as usize
    }

    /// A unit vector, uniform over the sphere.
    pub fn direction(&mut self) -> Vec3 {
        let y = self.range(-1.0, 1.0);
        let a = self.range(0.0, TAU);
        let r = (1.0 - y * y).max(0.0).sqrt();
        Vec3::new(r * libm::cosf(a), y, r * libm::sinf(a))
    }

    /// A unit vector in the ground plane.
    pub fn heading(&mut self) -> Vec3 {
        let a = self.range(0.0, TAU);
        Vec3::new(libm::cosf(a), 0.0, libm::sinf(a))
    }

    /// A rotation by up to half a turn about a uniform axis.
    pub fn rotation(&mut self) -> Quat {
        let axis = self.direction();
        Quat::from_axis_angle(axis, self.range(0.0, PI))
    }

    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            items.swap(i, self.below(i + 1));
        }
    }
}

fn lattice(seed: u64, x: i32, y: i32, z: i32) -> f32 {
    let h = mix(seed ^ mix((x as u32 as u64) | ((y as u32 as u64) << 32)) ^ mix((z as u32 as u64).wrapping_add(STEP)));
    (h >> 40) as f32 / 8_388_608.0 - 1.0
}

/// Value noise in [-1, 1]: a lattice of spacing 1, smoothly blended.
pub fn noise(seed: u64, p: Vec3) -> f32 {
    let f = p.floor();
    let (x, y, z) = (f.x as i32, f.y as i32, f.z as i32);
    let t = p - f;
    let t = t * t * (Vec3::splat(3.0) - 2.0 * t);
    let at = |dx: i32, dy: i32, dz: i32| lattice(seed, x.wrapping_add(dx), y.wrapping_add(dy), z.wrapping_add(dz));
    let lerp = |a: f32, b: f32, s: f32| a + (b - a) * s;
    let plane = |dz: i32| {
        lerp(
            lerp(at(0, 0, dz), at(1, 0, dz), t.x),
            lerp(at(0, 1, dz), at(1, 1, dz), t.x),
            t.y,
        )
    };
    lerp(plane(0), plane(1), t.z)
}

/// Three independent [`noise`]s.
pub fn noise3(seed: u64, p: Vec3) -> Vec3 {
    Vec3::new(
        noise(seed, p),
        noise(seed.wrapping_add(1), p),
        noise(seed.wrapping_add(2), p),
    )
}
