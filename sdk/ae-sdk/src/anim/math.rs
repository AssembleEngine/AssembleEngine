//! The animation's arithmetic: quaternions, vectors and 3x4 matrices as
//! plain arrays, in scalar f32 with `ae_math` for the float functions, so the
//! sim gets the same bits on every peer. The client module runs the same
//! code for its reference pose.
//!
//! A quaternion is `[x, y, z, w]`. A 3x4 matrix ([`Affine`]) is rows first:
//! `[r0c0, r0c1, r0c2, tx, r1c0, ..., r2c2, tz]`, acting on column vectors.

pub type Vec3 = [f32; 3];
pub type Quat = [f32; 4];
pub type Affine = [f32; 12];
/// A 3x3 matrix, rows first.
pub type Mat3 = [f32; 9];

pub const IDENTITY: Affine = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
pub const QUAT_IDENTITY: Quat = [0.0, 0.0, 0.0, 1.0];
pub const TAU: f32 = core::f32::consts::TAU;

pub fn dot(a: Vec3, b: Vec3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub fn len(v: Vec3) -> f32 {
    crate::math::sqrt(dot(v, v))
}

pub fn add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub fn scale(v: Vec3, k: f32) -> Vec3 {
    [v[0] * k, v[1] * k, v[2] * k]
}

/// `v` normalised; zero stays zero.
pub fn norm(v: Vec3) -> Vec3 {
    let n = len(v);
    if n > 0.0 { scale(v, 1.0 / n) } else { v }
}

pub fn qmul(a: Quat, b: Quat) -> Quat {
    let [ax, ay, az, aw] = a;
    let [bx, by, bz, bw] = b;
    [
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ]
}

pub fn qconj(q: Quat) -> Quat {
    [-q[0], -q[1], -q[2], q[3]]
}

pub fn qnorm(q: Quat) -> Quat {
    let n = crate::math::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if n > 0.0 {
        [q[0] / n, q[1] / n, q[2] / n, q[3] / n]
    } else {
        QUAT_IDENTITY
    }
}

/// `v` rotated by the unit quaternion `q`.
pub fn qrot(q: Quat, v: Vec3) -> Vec3 {
    let u = [q[0], q[1], q[2]];
    let t = scale(cross(u, v), 2.0);
    add(add(v, scale(t, q[3])), cross(u, t))
}

/// The rotation by `angle` radians about the unit vector `axis`.
pub fn axis_angle(axis: Vec3, angle: f32) -> Quat {
    let (s, c) = (crate::math::sin(angle * 0.5), crate::math::cos(angle * 0.5));
    [axis[0] * s, axis[1] * s, axis[2] * s, c]
}

/// `q` as an axis (unit) and an angle in `[0, π]`; the angle is 0 (and the
/// axis +x) for no rotation.
pub fn to_axis_angle(q: Quat) -> (Vec3, f32) {
    let q = if q[3] < 0.0 { [-q[0], -q[1], -q[2], -q[3]] } else { q };
    let v = [q[0], q[1], q[2]];
    let s = len(v);
    if s < 1e-7 {
        return ([1.0, 0.0, 0.0], 0.0);
    }
    (scale(v, 1.0 / s), 2.0 * crate::math::atan2(s, q[3]))
}

/// `angle` wrapped into `(-π, π]`.
pub fn wrap_pi(angle: f32) -> f32 {
    let pi = core::f32::consts::PI;
    let a = angle - TAU * crate::math::floor((angle + pi) / TAU);
    if a <= -pi { a + TAU } else { a }
}

/// The 3x3 rotation matrix of the unit quaternion `q`, rows first.
pub fn quat_mat3(q: Quat) -> Mat3 {
    let [x, y, z, w] = q;
    [
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y - z * w),
        2.0 * (x * z + y * w),
        2.0 * (x * y + z * w),
        1.0 - 2.0 * (x * x + z * z),
        2.0 * (y * z - x * w),
        2.0 * (x * z - y * w),
        2.0 * (y * z + x * w),
        1.0 - 2.0 * (x * x + y * y),
    ]
}

/// Translation, rotation and scale as one matrix: `T · R · S`.
pub fn trs(t: Vec3, r: Quat, s: Vec3) -> Affine {
    let m = quat_mat3(r);
    [
        m[0] * s[0],
        m[1] * s[1],
        m[2] * s[2],
        t[0],
        m[3] * s[0],
        m[4] * s[1],
        m[5] * s[2],
        t[1],
        m[6] * s[0],
        m[7] * s[1],
        m[8] * s[2],
        t[2],
    ]
}

/// `a · b`.
pub fn mul(a: &Affine, b: &Affine) -> Affine {
    let mut o = [0.0f32; 12];
    for r in 0..3 {
        for c in 0..4 {
            let mut v = a[4 * r] * b[c] + a[4 * r + 1] * b[4 + c] + a[4 * r + 2] * b[8 + c];
            if c == 3 {
                v += a[4 * r + 3];
            }
            o[4 * r + c] = v;
        }
    }
    o
}

/// The point `p` under `a`.
pub fn point(a: &Affine, p: Vec3) -> Vec3 {
    let l = linear(a, p);
    [l[0] + a[3], l[1] + a[7], l[2] + a[11]]
}

/// The direction `v` under `a`'s 3x3 part.
pub fn linear(a: &Affine, v: Vec3) -> Vec3 {
    [
        a[0] * v[0] + a[1] * v[1] + a[2] * v[2],
        a[4] * v[0] + a[5] * v[1] + a[6] * v[2],
        a[8] * v[0] + a[9] * v[1] + a[10] * v[2],
    ]
}

/// `a`'s 3x3 part.
pub fn mat3(a: &Affine) -> Mat3 {
    [a[0], a[1], a[2], a[4], a[5], a[6], a[8], a[9], a[10]]
}

pub fn mat3_mul(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut o = [0.0f32; 9];
    for r in 0..3 {
        for c in 0..3 {
            o[3 * r + c] = a[3 * r] * b[c] + a[3 * r + 1] * b[3 + c] + a[3 * r + 2] * b[6 + c];
        }
    }
    o
}

pub fn mat3_apply(m: &Mat3, v: Vec3) -> Vec3 {
    [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    ]
}

/// The inverse of `m` (the identity for a singular one).
pub fn mat3_inverse(m: &Mat3) -> Mat3 {
    let c = [
        m[4] * m[8] - m[5] * m[7],
        m[5] * m[6] - m[3] * m[8],
        m[3] * m[7] - m[4] * m[6],
    ];
    let det = m[0] * c[0] + m[1] * c[1] + m[2] * c[2];
    if det == 0.0 {
        return [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    }
    let k = 1.0 / det;
    [
        c[0] * k,
        (m[2] * m[7] - m[1] * m[8]) * k,
        (m[1] * m[5] - m[2] * m[4]) * k,
        c[1] * k,
        (m[0] * m[8] - m[2] * m[6]) * k,
        (m[2] * m[3] - m[0] * m[5]) * k,
        c[2] * k,
        (m[1] * m[6] - m[0] * m[7]) * k,
        (m[0] * m[4] - m[1] * m[3]) * k,
    ]
}

/// The rotation of a 3x3 matrix's Gram–Schmidt-orthonormalised columns, as
/// a quaternion.
pub fn mat3_rotation(m: &Mat3) -> Quat {
    let x = norm([m[0], m[3], m[6]]);
    let y0 = [m[1], m[4], m[7]];
    let y = norm(sub(y0, scale(x, dot(x, y0))));
    let z = cross(x, y);
    // Shepperd's method on the orthonormal basis (columns x, y, z).
    let (m00, m11, m22) = (x[0], y[1], z[2]);
    let tr = m00 + m11 + m22;
    let q = if tr > 0.0 {
        let s = crate::math::sqrt(tr + 1.0) * 2.0;
        [(y[2] - z[1]) / s, (z[0] - x[2]) / s, (x[1] - y[0]) / s, 0.25 * s]
    } else if m00 > m11 && m00 > m22 {
        let s = crate::math::sqrt(1.0 + m00 - m11 - m22) * 2.0;
        [0.25 * s, (y[0] + x[1]) / s, (z[0] + x[2]) / s, (y[2] - z[1]) / s]
    } else if m11 > m22 {
        let s = crate::math::sqrt(1.0 + m11 - m00 - m22) * 2.0;
        [(y[0] + x[1]) / s, 0.25 * s, (z[1] + y[2]) / s, (z[0] - x[2]) / s]
    } else {
        let s = crate::math::sqrt(1.0 + m22 - m00 - m11) * 2.0;
        [(z[0] + x[2]) / s, (z[1] + y[2]) / s, 0.25 * s, (x[1] - y[0]) / s]
    };
    qnorm(q)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: &[f32], b: &[f32], eps: f32) -> bool {
        a.iter().zip(b).all(|(x, y)| (x - y).abs() <= eps)
    }

    #[test]
    fn quaternions_rotate_and_compose() {
        let q = axis_angle([0.0, 1.0, 0.0], core::f32::consts::FRAC_PI_2);
        assert!(close(&qrot(q, [1.0, 0.0, 0.0]), &[0.0, 0.0, -1.0], 1e-6));
        let m = quat_mat3(q);
        assert!(close(&mat3_apply(&m, [1.0, 0.0, 0.0]), &[0.0, 0.0, -1.0], 1e-6));
        let r = qmul(q, q);
        assert!(close(&qrot(r, [1.0, 0.0, 0.0]), &[-1.0, 0.0, 0.0], 1e-6));
        let (a, angle) = to_axis_angle(r);
        assert!(close(&a, &[0.0, 1.0, 0.0], 1e-6) && (angle - core::f32::consts::PI).abs() < 1e-5);
        assert!(close(&mat3_rotation(&m), &q, 1e-6));
    }

    #[test]
    fn matrices_compose_and_invert() {
        let a = trs([1.0, 2.0, 3.0], axis_angle([0.0, 0.0, 1.0], 0.7), [2.0, 1.0, 0.5]);
        let b = trs([0.5, 0.0, -1.0], axis_angle([1.0, 0.0, 0.0], -0.3), [1.0, 3.0, 1.0]);
        let p = [0.3, -0.2, 1.1];
        assert!(close(&point(&mul(&a, &b), p), &point(&a, point(&b, p)), 1e-5));
        let i = mat3_mul(&mat3(&a), &mat3_inverse(&mat3(&a)));
        assert!(close(&i, &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], 1e-5));
        // Non-uniform scale: the rotation survives orthonormalisation.
        assert!(close(
            &mat3_rotation(&mat3(&a)),
            &axis_angle([0.0, 0.0, 1.0], 0.7),
            1e-5
        ));
    }

    #[test]
    fn angles_wrap_into_minus_pi_to_pi() {
        let pi = core::f32::consts::PI;
        assert!((wrap_pi(3.0 * pi / 2.0) + pi / 2.0).abs() < 1e-5);
        assert!((wrap_pi(-3.0 * pi / 2.0) - pi / 2.0).abs() < 1e-5);
        assert_eq!(wrap_pi(0.5), 0.5);
    }
}
