// Shared by the sun mask's passes (sun_mask.comp, sun_mask_blur.comp):
// the depth's world points through the terrain's frame block (its inverse
// view-projection: the includer defines RESOLVE) and the mask's texel.
#ifndef AE_SUN_MASK_GLSL
#define AE_SUN_MASK_GLSL

// The world point at pixel centre `frag` of a `size` target, depth `z`
// (terrain.frag's resolveWorld).
vec3 sunMaskWorld(vec2 frag, vec2 size, float z) {
    vec4 world = u.inverseViewProj * vec4(frag / size * 2.0 - 1.0, z, 1.0);
    return world.xyz / world.w;
}

// The depth (reverse Z) of world point p.
float sunMaskDepth(vec3 p) {
    vec4 c = u.viewProj * vec4(p, 1.0);
    return c.z / c.w;
}

// Where the ray through `frag` meets the plane through p with normal n
// (terrain.frag's resolveOnPlane; the same-depth point when the ray runs
// along it).
vec3 sunMaskOnPlane(vec2 frag, vec2 size, float z, vec3 p, vec3 n) {
    vec3 e = u.camPos.xyz;
    vec3 q = sunMaskWorld(frag, size, z);
    vec3 d = q - e;
    float dn = dot(d, n);
    if (abs(dn) < 1e-6 * length(d)) {
        return q;
    }
    return e + d * (dot(p - e, n) / dn);
}

// A unit normal folded onto the octahedron, and back.
vec2 sunMaskEncode(vec3 n) {
    n /= abs(n.x) + abs(n.y) + abs(n.z);
    vec2 o = n.xz;
    if (n.y < 0.0) {
        o = (1.0 - abs(o.yx)) * vec2(o.x >= 0.0 ? 1.0 : -1.0, o.y >= 0.0 ? 1.0 : -1.0);
    }
    return o;
}

vec3 sunMaskDecode(vec2 o) {
    vec3 n = vec3(o.x, 1.0 - abs(o.x) - abs(o.y), o.y);
    if (n.y < 0.0) {
        n.xz = (1.0 - abs(n.zx)) * vec2(n.x >= 0.0 ? 1.0 : -1.0, n.z >= 0.0 ? 1.0 : -1.0);
    }
    return normalize(n);
}

// The mask's texel (RG32UI, 8 bytes): x the lit fraction's bits (the
// shading reads it whole, so a point sun's lookup reaches it unchanged),
// y the penumbra's radius in metres as a half float (low 15 bits: it is
// not negative), in bit 15 whether the water's surface is not to take the
// pixel's shadow for its own (SUN_MASK_SPARES, water.frag), and the
// receiver's normal folded, 8 bits a coordinate (high 16).
//
// The surface is spared where all that shades the pixel is under water, as
// the pixel is, and where the pixel is not the bed's (a model's, or land over
// the water): it stands before the bed, and its shadow is its own.
const uint SUN_MASK_SPARES = 0x8000u;
uvec2 sunMaskPack(float lit, float radius, vec3 n) {
    uint folded = packUnorm4x8(vec4(sunMaskEncode(n) * 0.5 + 0.5, 0.0, 0.0));
    uint r = packHalf2x16(vec2(radius, 0.0)) & 0x7fffu;
    return uvec2(floatBitsToUint(lit), r | (folded << 16u));
}

float sunMaskLit(uvec2 m) {
    return uintBitsToFloat(m.x);
}

float sunMaskRadius(uvec2 m) {
    return unpackHalf2x16(m.y & 0x7fffu).x;
}

vec3 sunMaskNormal(uvec2 m) {
    return sunMaskDecode(unpackUnorm4x8(m.y >> 16u).xy * 2.0 - 1.0);
}
#endif
