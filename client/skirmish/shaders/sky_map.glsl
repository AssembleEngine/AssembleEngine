// The sky as a light (src/sky.rs, sky_bake.comp): its map, which smooth
// surfaces reflect, and its diffuse light as nine spherical harmonics. Both
// hold the sky alone, clouds in it. The sun's disc and its narrow halo are
// left out (the sun is a direct light), and so is the ground, which each
// surface adds as its own shade lets it (brdfSky).
//
// The frame blocks carry `sky`: x, y the map's and its sampler's global
// indices, z the harmonics' block's, w whether surfaces reflect the map
// (`sky.reflection`; 0 leaves its blurred mips unmade).
#ifndef SKY_MAP_GLSL
#define SKY_MAP_GLSL

#include "bindless.glsl"

// The map is the hemisphere over the horizon unfolded to a square
// (hemi-octahedral: overhead in the middle, the horizon along the edge).
// Mip 0 is sharp, and each mip after it blurred by one of its own texels:
// the spread of a GGX lobe of alpha SKY_MIP_ALPHA * 2^mip.
const float SKY_SIDE = 128.0;
const float SKY_LAST_MIP = 5.0;
const float SKY_MIP_ALPHA = 0.0174;

// Where the map holds direction `d` (below the horizon, its horizon).
vec2 skyUv(vec3 d) {
    float y = max(d.y, 0.0);
    vec2 p = d.xz / max(abs(d.x) + y + abs(d.z), 1e-6);
    return 0.5 + 0.5 * vec2(p.x + p.y, p.x - p.y);
}

// The direction at `uv`, not normalised: the solid angle of a texel goes
// with the inverse cube of its length.
vec3 skyRay(vec2 uv) {
    vec2 e = uv * 2.0 - 1.0;
    vec2 p = 0.5 * vec2(e.x + e.y, e.x - e.y);
    return vec3(p.x, 1.0 - abs(p.x) - abs(p.y), p.y);
}

// The sky a lobe of GGX's `alpha` about `d` sees (cd/m²).
vec3 skyReflected(uvec4 sky, vec3 d, float alpha) {
    float lod = clamp(log2(max(alpha, 1e-4) / SKY_MIP_ALPHA), 0.0, SKY_LAST_MIP);
    return textureLod(sampler2D(ae_images[sky.x], ae_samplers[sky.y]), skyUv(d), lod).rgb;
}

// The harmonics, their constants and the cosine's convolution in them.
layout(std140, set = AE_BINDLESS_SET, binding = AE_UNIFORM_BLOCKS) uniform SkyLight { vec4 sh[9]; } ae_SkyLight[];

// The sky's illuminance on a surface facing `n`, over pi (cd/m²).
vec3 skyDiffuse(uvec4 sky, vec3 n) {
#define SH(k) ae_SkyLight[sky.z].sh[k].rgb
    vec3 sum = SH(0) + SH(1) * n.y + SH(2) * n.z + SH(3) * n.x
             + SH(4) * (n.x * n.y) + SH(5) * (n.y * n.z) + SH(6) * (3.0 * n.z * n.z - 1.0)
             + SH(7) * (n.x * n.z) + SH(8) * (n.x * n.x - n.y * n.y);
#undef SH
    return max(sum, vec3(0.0));
}
#endif
