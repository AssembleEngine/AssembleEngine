// The clip table's tracks, sampled (units_pose.comp, units_wrecks_fit.comp):
// src/pose.rs packs the table (pose::pack_clips) and has the CPU reference.
// After units_common.glsl and units_models.glsl (`u`, clipWords, clipVecs).
#ifndef UNITS_CLIPS_GLSL
#define UNITS_CLIPS_GLSL

#define KEY_WORDS 12u

struct Trs {
    vec3 t;
    vec4 r;
    vec3 s;
};

const mat3x4 IDENTITY = mat3x4(vec4(1.0, 0.0, 0.0, 0.0), vec4(0.0, 1.0, 0.0, 0.0), vec4(0.0, 0.0, 1.0, 0.0));

// a * b, affine transforms as rows.
mat3x4 mul(mat3x4 a, mat3x4 b) {
    mat3x4 c;
    for (int i = 0; i < 3; i++) {
        c[i] = a[i].x * b[0] + a[i].y * b[1] + a[i].z * b[2] + vec4(0.0, 0.0, 0.0, a[i].w);
    }
    return c;
}

// Translation, rotation (unit quaternion xyzw), scale: T R S as rows.
mat3x4 trsRows(Trs p) {
    vec4 q = p.r;
    vec3 s = p.s;
    vec3 q2 = q.xyz + q.xyz;
    float xx = q.x * q2.x, yy = q.y * q2.y, zz = q.z * q2.z;
    float xy = q.x * q2.y, xz = q.x * q2.z, yz = q.y * q2.z;
    float wx = q.w * q2.x, wy = q.w * q2.y, wz = q.w * q2.z;
    return mat3x4(
        vec4((1.0 - (yy + zz)) * s.x, (xy - wz) * s.y, (xz + wy) * s.z, p.t.x),
        vec4((xy + wz) * s.x, (1.0 - (xx + zz)) * s.y, (yz - wx) * s.z, p.t.y),
        vec4((xz - wy) * s.x, (yz + wx) * s.y, (1.0 - (xx + yy)) * s.z, p.t.z));
}

vec4 qnorm(vec4 q) {
    float len = length(q);
    return len > 0.0 ? q / len : vec4(0.0, 0.0, 0.0, 1.0);
}

// From a to b by s, the short way, normalised.
vec4 nlerp(vec4 a, vec4 b, float s) {
    if (dot(a, b) < 0.0) {
        b = -b;
    }
    return qnorm(a + (b - a) * s);
}

vec4 slerpShort(vec4 a, vec4 b, float s) {
    float d = dot(a, b);
    if (d < 0.0) {
        d = -d;
        b = -b;
    }
    if (d > 0.9995) {
        return nlerp(a, b, s);
    }
    float th = acos(min(d, 1.0));
    return qnorm(a * (sin((1.0 - s) * th) / sin(th)) + b * (sin(s * th) / sin(th)));
}

vec4 qmul(vec4 a, vec4 b) {
    return vec4(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z);
}

vec4 qconj(vec4 q) { return vec4(-q.xyz, q.w); }

float bitsF(uint w) { return uintBitsToFloat(w); }

// Seconds from `anchor` to the drawn time (0 before the anchor).
float localSeconds(uint anchor) {
    int d = int(u.anim.x - anchor);
    float fs = uintBitsToFloat(u.pose.y);
    return d < 0 ? 0.0 : float(d) * fs + uintBitsToFloat(u.anim.y) * fs;
}

Trs keyAt(uint w) {
    vec4 a = clipVecs[w >> 2u], b = clipVecs[(w >> 2u) + 1u], c = clipVecs[(w >> 2u) + 2u];
    return Trs(a.xyz, b, c.xyz);
}

// The track from word `at` (`n` keys) at clip time t.
Trs sampleTrack(uint at, uint n, float t) {
    uint keys = at + ((n + KEY_WORDS - 1u) / KEY_WORDS) * KEY_WORDS;
    if (n == 1u || t <= bitsF(clipWords[at])) {
        return keyAt(keys);
    }
    uint lo = 0u, hi = n - 1u;
    while (lo < hi) {
        uint mid = (lo + hi + 1u) >> 1u;
        if (bitsF(clipWords[at + mid]) <= t) {
            lo = mid;
        } else {
            hi = mid - 1u;
        }
    }
    if (lo == n - 1u) {
        return keyAt(keys + KEY_WORDS * lo);
    }
    float t0 = bitsF(clipWords[at + lo]);
    float span = bitsF(clipWords[at + lo + 1u]) - t0;
    float s = span > 0.0 ? clamp((t - t0) / span, 0.0, 1.0) : 0.0;
    Trs a = keyAt(keys + KEY_WORDS * lo), b = keyAt(keys + KEY_WORDS * (lo + 1u));
    return Trs(mix(a.t, b.t, s), nlerp(a.r, b.r, s), mix(a.s, b.s, s));
}

Trs restTrs(uint base, uint b) {
    uint v = (base + 4u + 12u * b) >> 2u;
    return Trs(clipVecs[v].xyz, clipVecs[v + 1u], clipVecs[v + 2u].xyz);
}

#endif
