#version 460
#ifdef RESOLVE
#pragma shader_stage(compute)
#endif
// Per-pixel normals come straight from the heightmap, so lighting does not depend on the
// mesh resolution: coarse triangles in flat areas are indistinguishable from fine ones.
#define GRAPHICS
#include "terrain_common.glsl"
#include "photometry.glsl"
#ifdef RESOLVE
// The fog of war's bank of cloud is made before (fog_clouds.comp).
#define FOG_CLOUDS_READ
#endif
#include "terrain_shading.glsl"
#include "terrain_decals.glsl"
#include "lights.glsl"
#ifdef BARY
#extension GL_EXT_fragment_shader_barycentric : require
#endif

#ifdef RESOLVE
// The shading from the depth prepass's visibility buffer, in compute
// (`visibility_shade.glsl`: an invocation per pixel whose surface is a
// terrain leaf). Its world position comes from the prepass's depth, the
// leaf's depth from the buffer, and the gradients the draw took from dFdx
// from the neighbouring pixels' rays met with the ground's plane at the
// pixel. Push words2.x, words2.y: the depth's and the visibility buffer's
// image indices; words.x, words.y the pixel list and its spans, words2.z
// the scene's storage image, image 13 the glow's, image 12 the fog of war's
// clouds' sampled image.
#include "visibility.glsl"
#include "atmosphere.glsl"
#include "clouds.glsl"
#include "clouds_sky.glsl"
#define SHADE_PIXELS ae.words.x
#define SHADE_SPANS ae.words.y
#define SHADE_SCENE ae.words2.z
#define SHADE_GLOW AE_IMAGE(13)
// MSAA: words.z the other samples' results (visibility_shade.glsl).
#define SHADE_SAMPLES ae.words.z
#define SHADE_VISIBILITY ae.words2.y
#include "visibility_shade.glsl"
#ifdef MSAA
#define resolveVisAt(p) texelFetch(ae_ShadeImagesUintMs[ae.words2.y], p, shadeSample)
#define resolveDepthAt(p) texelFetch(ae_ShadeImagesMs[ae.words2.x], p, shadeSample)
#define resolveSize vec2(textureSize(ae_ShadeImagesMs[ae.words2.x]))
#else
#define resolveDepth sampler2D(ae_images[ae.words2.x], ae_samplers[AE_SAMPLER(0)])
#define resolveVisAt(p) texelFetch(usampler2D(ae_images_uint[ae.words2.y], ae_samplers[AE_SAMPLER(0)]), p, 0)
#define resolveDepthAt(p) texelFetch(resolveDepth, p, 0)
#define resolveSize vec2(textureSize(resolveDepth, 0))
#endif

// Sunlight reaching the shaded pixel past the units, `tint` past the
// particles: the sun mask's (sun_mask.comp, its blur), images 7 and 8 in
// place of the shadow map and the coloured shadows. p and n are the mask's
// to choose (unitShadowReceiver).
float unitSunAt(vec3 p, vec3 n, out vec3 tint) {
    tint = vec3(1.0);
    if (!UNIT_SHADOWS || u.unitShadowScale[0].w < 0.5) return 1.0;
    if (u.unitShadowAxes[0].w > 0.5) {
        tint = texelFetch(sampler2D(ae_images[AE_IMAGE(8)], ae_samplers[AE_SAMPLER(0)]), shadePixel, 0).rgb;
    }
    // The mask's lit fraction (sun_mask.glsl's texel, x).
    return uintBitsToFloat(texelFetch(usampler2D(ae_images_uint[AE_IMAGE(7)], ae_samplers[AE_SAMPLER(0)]),
                                      shadePixel, 0).x);
}
vec3 inWorld;
uint inDepth;
// gl_FragCoord with the surface's depth (the light clusters' slice):
// compute has none.
vec4 surfaceFragCoord;
vec4 outColor;
vec4 outGlow;
// The draw's main, called by the compute main at the end.
#define main resolveMain

vec4 fogCloudsRead() {
#define fogCloudsTex sampler2D(ae_images[AE_IMAGE(12)], ae_samplers[AE_SAMPLER(1)])
    vec4 over = textureLod(fogCloudsTex, shadeXY * 0.5 / vec2(textureSize(fogCloudsTex, 0)), 0.0);
    return vec4(over.rgb / u.photometry.x, over.a);
}

vec3 resolveWorld(vec2 frag, vec2 size, float z) {
    vec4 world = u.inverseViewProj * vec4(frag / size * 2.0 - 1.0, z, 1.0);
    return world.xyz / world.w;
}

// Where the ray through `frag` meets the plane through p with normal n
// (the same-depth point when the ray runs along it).
vec3 resolveOnPlane(vec2 frag, vec2 size, float z, vec3 p, vec3 n) {
    vec3 e = u.camPos.xyz; // the main view's (no MIRROR here)
    vec3 q = resolveWorld(frag, size, z);
    vec3 d = q - e;
    float dn = dot(d, n);
    if (abs(dn) < 1e-6 * length(d)) {
        return q;
    }
    return e + d * (dot(p - e, n) / dn);
}
#else
layout(location = 0) in vec3 inWorld;
layout(location = 1) flat in uint inDepth;
#define surfaceFragCoord gl_FragCoord
#endif
#ifdef MIRROR
#define TERRAIN_EYE u.mirrorCamera.xyz
#else
#define TERRAIN_EYE u.camPos.xyz
#endif
#ifndef RESOLVE
layout(location = 0) out vec4 outColor;
#ifndef MIRROR
layout(location = 1) out vec4 outGlow;
#endif
#endif

vec3 hue(float h) {
    return clamp(abs(fract(h + vec3(0.0, 2.0, 1.0) / 3.0) * 6.0 - 3.0) - 1.0, 0.0, 1.0);
}

// ---------------------------------------------------------------------------
// Material tilesets (src/terrain/tileset.rs, docs/tilesets.md)
// ---------------------------------------------------------------------------

// Sampler 6 is the tilesets' (4x anisotropic; `Samplers`, terrain.rs).
#define tileAlbedo AE_S2D_ARRAY(4, 6) // rgb albedo, a height
#define tileNormal AE_S2D_ARRAY(5, 6) // rg tangent-space normal
layout(std140, set = AE_BINDLESS_SET, binding = AE_UNIFORM_BLOCKS) uniform TilesetUBO {
    uvec4 materials[12]; // per material id of the map: x ground layer, y cliff layer
    vec4 layers[12];    // x repeats per world unit, y normal strength, z flags (bit 0
                        // triplanar, bit 1 directional), w the layer's share
                        // of the anti-tiling degree
    vec4 means[12];     // per layer: mean albedo (linear) and height
    vec4 roughness[12]; // per layer: x GGX roughness, y close-up detail, z strata,
                        // w the strata's bands a metre
    vec4 specular[12];   // per layer: x the speculars' strength, y the height's
                         // range in metres (0: it does not shade itself)
    vec4 params;        // x, y cliff slope start/end, z blend depth, w detail tilt
    vec4 warp;          // x boundary warp (cells), y 1 / its feature size (world units),
                        // z macro variation, w 1 / its feature size
    vec4 antiTiling;    // x anti-tiling degree (0..1), y relief tint
} ae_TilesetUBO[];
#define tiles ae_TilesetUBO[AE_BUF(6)]

// The map's own colours (`tint.ktx2` in its package), one texture over the whole
// map: a pixel's colour is the texture's, and a layer gives only how much brighter
// its texel is than its mean: its own hues would be wrong under another colour. Without one (the constant) the layers' colours show.
layout(constant_id = 5) const bool TINT = false;
#define groundTint sampler2D(ae_images[AE_BUF(17)], ae_samplers[AE_SAMPLER(6)])
// A cliff shows nothing of it finer than this, metres: a texture from above is
// drawn out down a face into streaks.
const float TINT_CLIFF_TEXEL = 16.0;

// The map's colour, as bright as the layer's texel is to its mean.
vec3 tinted(vec3 albedo, uint layer, vec3 tint) {
    const vec3 LUMA = vec3(0.2126, 0.7152, 0.0722);
    return min(tint * min(dot(albedo, LUMA) / max(dot(tiles.means[layer].rgb, LUMA), 1e-3), 4.0), vec3(1.0));
}

// What the ground shows is what its author declared: the map names a material
// per cell, the tileset each material's ground and cliff layer and, as numbers
// that default to 0, everything drawn over them. Nothing here may place a
// layer, or colour one, on its own account.

// One projected layer: albedo (a = height) and the world normal with the
// layer's detail applied.
struct Tap { vec4 albedo; vec3 normal; float variance; };

// One texel of a layer: albedo (a = height) and the tangent-space normal's
// x, y (-1..1, before the layer's strength).
struct Texel { vec4 albedo; vec2 normal; float variance; };

Texel texel(float l, vec2 uv, vec2 gx, vec2 gy) {
    // Both moments from the mips the pixel asks for: what they average
    // out of the normals comes back as roughness (the variance).
    vec3 m = textureGrad(tileNormal, vec3(uv, l), gx, gy).rgb;
    vec2 xy = m.xy * 2.0 - 1.0;
    return Texel(textureGrad(tileAlbedo, vec3(uv, l), gx, gy), xy, max(m.z - dot(xy, xy), 0.0));
}

// Per seed (anti-tiling): the rotation's cos and sin and the offset, a
// table rather than docs/antitiling.md's hash per pixel (the terrain pass
// is bound by its arithmetic): angles spaced by the golden ratio, offsets
// by the R2 sequence.
const vec4 ANTI_TILING_SEEDS[16] = vec4[](
    vec4(-0.362375, 0.932032, 0.254878, 0.069840),
    vec4(0.896783, -0.442471, 0.009755, 0.639681),
    vec4(-0.960145, -0.279504, 0.764633, 0.209521),
    vec4(0.519179, 0.854666, 0.519511, 0.779361),
    vec4(0.194492, -0.980904, 0.274388, 0.349201),
    vec4(-0.806004, 0.591911, 0.029266, 0.919042),
    vec4(0.994152, 0.107991, 0.784144, 0.488882),
    vec4(-0.660110, -0.751169, 0.539021, 0.058722),
    vec4(-0.020663, 0.999786, 0.293899, 0.628563),
    vec4(0.690583, -0.723254, 0.048777, 0.198403),
    vec4(-0.997765, 0.066823, 0.803654, 0.768243),
    vec4(0.780859, 0.624707, 0.558532, 0.338083),
    vec4(-0.153797, -0.988102, 0.313410, 0.907924),
    vec4(-0.554048, 0.832485, 0.068287, 0.477764),
    vec4(0.970873, -0.239594, 0.823165, 0.047604),
    vec4(-0.877735, -0.479146, 0.578043, 0.617445));

// The layer at `uv` (in repeats), anti-tiled by the tileset's degree,
// after Quilez's "texture repetition", technique 3: a smooth noise (one
// fetch, features of about 3 repeats, values spread evenly over 0..1)
// times the degree's number of versions is an index into versions of the
// texture, each offset (and rotated, unless the texture is directional) by
// a seed from the table. Each pixel shows the two versions its index lies
// between, mostly just one: they blend only in the middle of each step,
// where the transition is pushed by the versions' difference so it
// follows the texture's features. Blending flattens the contrast, so it is
// re-centred on the layer's mean and scaled by 1 / |weights|, which keeps
// the variance (the normals' mean is taken as flat: a tileable height
// field has no mean slope). The gradients rotate with the uv (the offset
// has none), so mips do not jump where the version changes; the normals
// rotate back into the uv's frame. The degree (0..1) scales both the
// number of versions and each version's transform, so it is a continuous
// control, not a switch.
#define antiTilingNoise AE_S2D(11, 6)

// The same noise as a broad field over the ground: `pixel` a pixel's size
// in its repeats. One mip for both axes; the features are wide and soft.
float fieldNoise(vec2 uv, float pixel) {
    return textureLod(antiTilingNoise, uv, log2(max(pixel * float(textureSize(antiTilingNoise, 0).x), 1.0))).r;
}

const float ANTI_TILING_NOISE_SCALE = 1.0 / 48.0; // 16 features per texture
const float ANTI_TILING_VERSIONS = 8.0;          // at degree 1
// The part of each index step where two versions blend (Quilez: 0.2..0.8;
// narrower, since the second version is most of the cost), and how far
// the versions' difference may push it.
const vec2 ANTI_TILING_BAND = vec2(0.4, 0.6);
const float ANTI_TILING_PUSH = 0.05;

Texel version(float l, uint seed, bool rotates, vec2 uv, vec2 gx, vec2 gy) {
    vec4 h = ANTI_TILING_SEEDS[seed & 15u];
    // The degree fades the transform in: at 0 a version is the plain uv, at
    // 1 the seed's full rotation and offset.
    float degree = tiles.antiTiling.x * tiles.layers[uint(l)].w;
    vec2 c = rotates ? normalize(mix(vec2(1.0, 0.0), h.xy, degree)) : vec2(1.0, 0.0);
    mat2 r = mat2(c.x, c.y, -c.y, c.x);
    Texel t = texel(l, r * uv + h.zw * degree, r * gx, r * gy);
    t.normal = t.normal * r; // transpose(r) * normal
    return t;
}

Texel layerTexel(uint layer, vec2 uv, vec2 gx, vec2 gy, bool antiTiled) {
    float l = float(layer);
    float amount = tiles.antiTiling.x * tiles.layers[layer].w * ANTI_TILING_VERSIONS;
    if (amount <= 0.0 || !antiTiled) {
        return texel(l, uv, gx, gy);
    }
    float s = ANTI_TILING_NOISE_SCALE;
    float index = textureGrad(antiTilingNoise, uv * s, gx * s, gy * s).r * amount;
    uint i = uint(index);
    float f = fract(index);
    bool rotates = (uint(tiles.layers[layer].z) & 2u) == 0u;
    // Near either end of a step only one version shows.
    if (f < ANTI_TILING_BAND.x - ANTI_TILING_PUSH) {
        return version(l, i, rotates, uv, gx, gy);
    }
    if (f > ANTI_TILING_BAND.y + ANTI_TILING_PUSH) {
        return version(l, i + 1u, rotates, uv, gx, gy);
    }
    Texel a = version(l, i, rotates, uv, gx, gy), b = version(l, i + 1u, rotates, uv, gx, gy);
    // The difference term is clamped to the push, so the blend is 0 and 1
    // where the early returns assume.
    vec3 d = a.albedo.rgb - b.albedo.rgb;
    float w = smoothstep(ANTI_TILING_BAND.x, ANTI_TILING_BAND.y, f - clamp(0.1 * (d.r + d.g + d.b), -ANTI_TILING_PUSH, ANTI_TILING_PUSH));
    vec2 wt = vec2(1.0 - w, w);
    vec4 mean = tiles.means[layer];
    float k = inversesqrt(dot(wt, wt));
    vec4 albedo = (a.albedo * wt.x + b.albedo * wt.y - mean) * k + mean;
    vec2 normal = (a.normal * wt.x + b.normal * wt.y) * k;
    return Texel(clamp(albedo, 0.0, 1.0), normal, dot(wt * wt, vec2(a.variance, b.variance)) * k * k);
}

// Sample `layer` projected along the axes weighted by `axes` (x, y, z
// projections; y is the planar one from above), with gradients from the
// world-position derivatives, so the result does not depend on control
// flow. Each projection flips its u by the side the surface faces and the
// tangent x with it, so the detail normal tilts the right way on faces
// pointing down either axis; the tangent normal is combined with the
// geometric one by a whiteout blend. `antiTiled` false samples the plain
// texture whatever the layer's degree.
Tap project(uint layer, vec3 P, vec3 dx, vec3 dy, vec3 n, vec3 axes, bool antiTiled) {
    float k = tiles.layers[layer].x;
    float strength = tiles.layers[layer].y;
    vec3 sg = vec3(n.x < 0.0 ? -1.0 : 1.0, n.y < 0.0 ? -1.0 : 1.0, n.z < 0.0 ? -1.0 : 1.0);
    vec4 a = vec4(0.0);
    vec3 w = vec3(0.0);
    float variance = 0.0;
    if (axes.x > 0.0) {
        vec2 uv = vec2(P.z * sg.x, P.y) * k;
        vec2 gx = vec2(dx.z * sg.x, dx.y) * k, gy = vec2(dy.z * sg.x, dy.y) * k;
        Texel x = layerTexel(layer, uv, gx, gy, antiTiled);
        vec2 t = x.normal * strength;
        float tz = sqrt(max(1.0 - dot(t, t), 0.0));
        t.x *= sg.x;
        vec3 tn = vec3(t + n.zy, tz * n.x);
        variance += axes.x * x.variance;
        a += axes.x * x.albedo;
        w += axes.x * tn.zyx;
    }
    if (axes.y > 0.0) {
        vec2 uv = vec2(P.x * sg.y, P.z) * k;
        vec2 gx = vec2(dx.x * sg.y, dx.z) * k, gy = vec2(dy.x * sg.y, dy.z) * k;
        Texel x = layerTexel(layer, uv, gx, gy, antiTiled);
        vec2 t = x.normal * strength;
        float tz = sqrt(max(1.0 - dot(t, t), 0.0));
        t.x *= sg.y;
        vec3 tn = vec3(t + n.xz, tz * n.y);
        variance += axes.y * x.variance;
        a += axes.y * x.albedo;
        w += axes.y * tn.xzy;
    }
    if (axes.z > 0.0) {
        vec2 uv = vec2(-P.x * sg.z, P.y) * k;
        vec2 gx = vec2(-dx.x * sg.z, dx.y) * k, gy = vec2(-dy.x * sg.z, dy.y) * k;
        Texel x = layerTexel(layer, uv, gx, gy, antiTiled);
        vec2 t = x.normal * strength;
        float tz = sqrt(max(1.0 - dot(t, t), 0.0));
        t.x *= -sg.z;
        vec3 tn = vec3(t + n.xy, tz * n.z);
        variance += axes.z * x.variance;
        a += axes.z * x.albedo;
        w += axes.z * tn.xyz;
    }
    return Tap(a, normalize(w), variance * strength * strength);
}

// Triplanar layers drop an axis below this share: it is the projection the
// surface lies nearly along, so the one the anisotropic
// filter spends the most probes on, for the least of the result (a
// fifth of the pass on cliffs at 3840x2160).
const float TRIPLANAR_FLOOR = 0.04;

vec3 triplanarAxes(vec3 n) {
    vec3 b = pow(abs(n), vec3(4.0));
    b /= max(b.x + b.y + b.z, 1e-6);
    b = max(b - TRIPLANAR_FLOOR, 0.0);
    return b / (b.x + b.y + b.z);
}

bool triplanar(uint layer) {
    return (uint(tiles.layers[layer].z) & 1u) != 0u;
}

// Ground: planar unless the layer is triplanar.
Tap groundTap(uint layer, vec3 P, vec3 dx, vec3 dy, vec3 n, bool antiTiled) {
    vec3 axes = triplanar(layer) ? triplanarAxes(n) : vec3(0.0, 1.0, 0.0);
    return project(layer, P, dx, dy, n, axes, antiTiled);
}

// Cliffs: duoplanar (the two horizontal axes) unless the layer is triplanar.
Tap cliffTap(uint layer, vec3 P, vec3 dx, vec3 dy, vec3 n, bool antiTiled) {
    vec3 axes;
    if (triplanar(layer)) {
        axes = triplanarAxes(n);
    } else {
        vec2 b = pow(abs(n.xz) + 1e-3, vec2(4.0));
        b /= b.x + b.y;
        axes = vec3(b.x, 0.0, b.y);
    }
    return project(layer, P, dx, dy, n, axes, antiTiled);
}

#include "terrain_relief.glsl"

// A layer's close-up detail (its `detail`, 0: none): its own texture at
// `DETAIL_REPEATS` times the repeats modulates the albedo about the
// layer's mean and adds its normal, fading out before a pixel stops
// resolving it. A layer tiled tens of metres wide for its shape at a
// distance is blurred at the play camera's closest without it. It is not
// anti-tiled: the layer under it is, and a second set of versions cost 0.8 ms
// of the pass at 3840x2160 for a pattern no different to the eye.
const float DETAIL_REPEATS = 6.0;

float detailShare(uint layer, float pixel) {
    return tiles.roughness[layer].y * (1.0 - smoothstep(0.1, 0.3, pixel * tiles.layers[layer].x * DETAIL_REPEATS));
}

Tap withDetail(Tap t, Tap d, uint layer, vec3 n, float share) {
    vec4 mean = tiles.means[layer];
    t.albedo.rgb *= mix(vec3(1.0), clamp(d.albedo.rgb / max(mean.rgb, vec3(1e-3)), 0.4, 1.8), share);
    t.albedo.a = clamp(t.albedo.a + 0.25 * share * (d.albedo.a - mean.a), 0.0, 1.0);
    t.normal = normalize(t.normal + share * (d.normal - n));
    t.variance += share * d.variance;
    return t;
}

const vec3 LAYER_COLORS[12] = vec3[](
    vec3(0.10, 0.75, 0.10), vec3(0.05, 0.35, 0.10), vec3(0.95, 0.85, 0.25), vec3(0.55, 0.55, 0.60),
    vec3(0.15, 0.35, 0.95), vec3(0.90, 0.45, 0.10), vec3(0.45, 0.25, 0.10), vec3(0.95, 0.10, 0.85),
    vec3(0.10, 0.85, 0.80), vec3(0.95, 0.95, 0.95), vec3(0.50, 0.10, 0.60), vec3(0.95, 0.15, 0.10));

// `top`: the layer that shows most, `topShare` its share (0..1), `topCliff`
// whether as the cliff's.
struct Surface { vec3 albedo; vec3 normal; vec3 weights; float roughness; float specular; uint top; float topShare; bool topCliff; };

// Two-level blending. Broad masks: the material cells around the pixel
// (bilinear between cell centres) and the cliff mask from the slope,
// itself tilted by the ground layers' detail normals. Then a height blend
// over those candidates: each one's weight plus its layer height, keeping
// only what lies within `blend depth` of the highest, so boundaries follow
// the textures' relief (pebbles poke through sand, rock shows through
// grass in its cracks) instead of a smooth line.
// The materials of the 2x2 cells that meet at `corner`.
uvec4 materialCells(vec2 corner) {
    return min(textureGather(materialTex, corner / u.map.xy, 0), uvec4(11u));
}

// The shares of the map's materials (at most 12): a column four of them.
#define ALL_SHARES mat3x4
void addShares(uvec4 m, vec2 x, vec2 y, inout ALL_SHARES all) {
    // A gather's order: (0, 1), (1, 1), (1, 0), (0, 0).
    vec4 share = x.xyyx * y.yyxx;
    for (int k = 0; k < 4; k++) {
        all[0] += share[k] * vec4(equal(uvec4(m[k]), uvec4(0u, 1u, 2u, 3u)));
        all[1] += share[k] * vec4(equal(uvec4(m[k]), uvec4(4u, 5u, 6u, 7u)));
        all[2] += share[k] * vec4(equal(uvec4(m[k]), uvec4(8u, 9u, 10u, 11u)));
    }
}

// The shares of the map's materials around `p` (cells, from a cell's
// centre): a cubic B-spline over the 4x4 cells. Blending the nearest four
// alone prints the cells' staircase on a boundary; this rounds it off.
// False, with the material in `only`, where the 16 cells share one.
bool materialShares(vec2 p, out ALL_SHARES all, out uint only) {
    vec2 c0 = floor(p);
    // Four gathers of 2x2 cells; the sampler clamps at the map's edge. Not
    // an array: shaderc 2023.8 gives a uvec4[4] here a uniform block's
    // stride, which validation rejects.
    uvec4 a = materialCells(c0), b = materialCells(c0 + vec2(2.0, 0.0)),
          c = materialCells(c0 + vec2(0.0, 2.0)), d = materialCells(c0 + 2.0);
    all = ALL_SHARES(0.0);
    only = a.x;
    if (a == uvec4(only) && b == uvec4(only) && c == uvec4(only) && d == uvec4(only)) {
        return false;
    }
    vec2 f = p - c0, h = 1.0 - f;
    vec2 w0 = h * h * h / 6.0, w1 = (4.0 - 6.0 * f * f + 3.0 * f * f * f) / 6.0,
         w2 = (4.0 - 6.0 * h * h + 3.0 * h * h * h) / 6.0, w3 = f * f * f / 6.0;
    vec2 x0 = vec2(w0.x, w1.x), x1 = vec2(w2.x, w3.x), y0 = vec2(w0.y, w1.y), y1 = vec2(w2.y, w3.y);
    addShares(a, x0, y0, all);
    addShares(b, x1, y0, all);
    addShares(c, x0, y1, all);
    addShares(d, x1, y1, all);
    return true;
}

float most(vec4 v) {
    return max(max(v.x, v.y), max(v.z, v.w));
}

float largest(ALL_SHARES all) {
    return max(max(most(all[0]), most(all[1])), most(all[2]));
}

uint firstOf(vec4 v, float x) {
    return v.x == x ? 0u : v.y == x ? 1u : v.z == x ? 2u : 3u;
}

// Take the largest share out of `all`: its material and its size. No index
// that varies into `all`: that puts it in memory instead of registers.
uint takeShare(inout ALL_SHARES all, out float share) {
    share = largest(all);
    uint m = most(all[0]) == share ? firstOf(all[0], share)
        : most(all[1]) == share ? 4u + firstOf(all[1], share)
                                : 8u + firstOf(all[2], share);
    all[0] *= vec4(notEqual(uvec4(m), uvec4(0u, 1u, 2u, 3u)));
    all[1] *= vec4(notEqual(uvec4(m), uvec4(4u, 5u, 6u, 7u)));
    all[2] *= vec4(notEqual(uvec4(m), uvec4(8u, 9u, 10u, 11u)));
    return m;
}

// `bed`: the ground's height at the pixel from the heightfield. P.y is the
// mesh's, metres off it in a distant view.
Surface tileset(vec2 cell, float bed, vec3 P, vec3 dx, vec3 dy, vec3 n) {
    uint mats[2] = uint[](0u, 0u);
    float wc[2] = float[](1.0, 0.0);
    // Meandering boundaries: displace the cell lookup by a smooth value
    // noise (features of `1 / warp.y` world units, two octaves), so
    // boundaries cut across cells instead of tracing their edges.
    vec2 q = P.xz * tiles.warp.y;
    float wx = valueNoise(q) * 0.65 + valueNoise(q * 2.03 + 17.1) * 0.35;
    float wy = valueNoise(q + vec2(41.7, 7.3)) * 0.65 + valueNoise(q * 2.03 + vec2(3.9, 29.4)) * 0.35;
    vec2 p = cell + (vec2(wx, wy) - 0.5) * 2.0 * tiles.warp.x - 0.5;
    if ((u.cfg.z & FLAG_MATERIALS) != 0u) {
        ALL_SHARES all;
        if (materialShares(p, all, mats[0])) {
            // The two largest shares, less the third's: where the second and
            // the third change places both are 0, so nothing jumps, and
            // between two materials they are the shares themselves.
            mats[0] = takeShare(all, wc[0]);
            mats[1] = takeShare(all, wc[1]);
            float third = largest(all);
            vec2 two = max(vec2(wc[0], wc[1]) - third, vec2(1e-6, 0.0));
            // To the power 1.5 the wide kernel's slope across a boundary is
            // one a cell, as between the nearest cells, so the blend below
            // is as narrow and frays as far.
            two *= sqrt(two);
            two /= two.x + two.y;
            // A faint second material fades out from 0.3 to 0.15, where its
            // sample (and its detail's) is skipped: it only showed its
            // tallest texels through the height blend.
            wc[1] = two.y * smoothstep(0.15, 0.3, two.y);
            wc[0] = 1.0 - wc[1];
        }
    }

    Tap taps[3];
    uint layer[3];
    float w[3];
    // Explicit gradients make branching safe: a material without a share, or
    // with the first one's layer, reuses its tap (inside a material it does),
    // and the cliff layer is sampled only where the cliff mask is not 0.
    // Indices stay constant (no runtime indexing into the tap array).
    layer[0] = tiles.materials[mats[0]].x;
    layer[1] = wc[1] > 0.0 ? tiles.materials[mats[1]].x : layer[0];
    taps[0] = groundTap(layer[0], P, dx, dy, n, true);
    taps[1] = layer[1] == layer[0] ? taps[0] : groundTap(layer[1], P, dx, dy, n, true);
    vec3 groundN = wc[0] * taps[0].normal + wc[1] * taps[1].normal;
    groundN = normalize(groundN);
    float slope = 1.0 - mix(n.y, groundN.y, tiles.params.w);
    float cliff = smoothstep(tiles.params.x, tiles.params.y, slope);
    // On near flat ground only a ripple's steep side tilts this far: it is no
    // cliff, and its shadow would show the rock's colour.
    if (RELIEF_ON) cliff *= smoothstep(0.35, 0.65, (1.0 - n.y) / tiles.params.x);
    layer[2] = tiles.materials[mats[0]].y;
    taps[2] = cliff > 0.0 ? cliffTap(layer[2], P, dx, dy, n, true) : Tap(vec4(0.0), n, 0.0);
    // Once several metres fit in a pixel, a height winner flickers
    // between cells. Integrate their coverage instead. The layers' own
    // detail has no fade of its own: it ends where its mips average it
    // out. The broad fields' footprint is limited by view distance too, so
    // a higher-resolution display does not bring back saturated local
    // stains in the strategic view.
    float pixel = max(length(dx), length(dy));
    float footprint = max(pixel, distance(P, TERRAIN_EYE) * 0.0014);
    w[0] = wc[0] * (1.0 - cliff);
    w[1] = wc[1] * (1.0 - cliff);
    w[2] = cliff;

    float near = detailShare(layer[0], pixel);
    if (w[0] > 0.0 && near > 0.0) {
        Tap d = groundTap(layer[0], P * DETAIL_REPEATS, dx * DETAIL_REPEATS, dy * DETAIL_REPEATS, n, false);
        taps[0] = withDetail(taps[0], d, layer[0], n, near);
    }
    if (layer[1] == layer[0]) {
        taps[1] = taps[0];
    } else {
        near = detailShare(layer[1], pixel);
        if (w[1] > 0.0 && near > 0.0) {
            Tap d = groundTap(layer[1], P * DETAIL_REPEATS, dx * DETAIL_REPEATS, dy * DETAIL_REPEATS, n, false);
            taps[1] = withDetail(taps[1], d, layer[1], n, near);
        }
    }
    near = detailShare(layer[2], pixel);
    if (cliff > 0.0 && near > 0.0) {
        Tap d = cliffTap(layer[2], P * DETAIL_REPEATS, dx * DETAIL_REPEATS, dy * DETAIL_REPEATS, n, false);
        taps[2] = withDetail(taps[2], d, layer[2], n, near);
    }
    float overview = smoothstep(0.9, 2.8, footprint);
    // Between blade scale and the overview, two broad fields of the macro
    // variation break up the last few visible repeats. They are fixed in
    // world space as the camera moves; the noise's mips average each out
    // once it is finer than a pixel.
    float middle = smoothstep(0.11, 0.55, footprint);
    float deposit = 0.5;
    if (middle > 0.0) {
        mat2 a = mat2(0.8, 0.6, -0.6, 0.8) / 840.0;
        mat2 b = mat2(0.6, -0.8, 0.8, 0.6) / 224.0;
        float broad = fieldNoise(a * P.xz, footprint / 840.0);
        float fine = fieldNoise(b * P.xz, footprint / 224.0);
        deposit = 0.63 * broad + 0.37 * fine;
    }
    // Submerged sand retains its mapped extent. As the water deepens
    // the fine ripple bands scatter into that layer's average colour.
    float submerged = u.water.y * smoothstep(0.0, 0.9, u.water.x - bed);
    float coverage = overview * (1.0 - smoothstep(0.0, 0.1, cliff));
    // The layers' relief frays the boundaries on land while a pixel still
    // resolves it. Under water, where the ripples themselves scatter away,
    // it would only comb the edges of the rock and weed beds.
    float filtered = 0.86 * submerged;
    float tall[3];
    float top = -1e9;
    for (int i = 0; i < 3; i++) {
        tall[i] = mix(taps[i].albedo.a, tiles.means[layer[i]].a, submerged);
        if (w[i] > 0.0) top = max(top, tall[i] + w[i]);
    }
    float floorH = top - tiles.params.z;
    vec3 groundTone = vec3(0.0), cliffTone = vec3(0.0);
    if (TINT) {
        // (The sampler repeats: half a texel from the map's edge, the other
        // side's does not come in.)
        vec2 size = vec2(textureSize(groundTint, 0));
        vec2 uv = clamp(cell / u.map.xy, 0.5 / size, 1.0 - 0.5 / size);
        vec2 each = 1.0 / (u.map.w * u.map.xy);
        groundTone = textureGrad(groundTint, uv, dx.xz * each, dy.xz * each).rgb;
        if (cliff > 0.0) {
            cliffTone = textureLod(groundTint, uv, log2(max(max(pixel, TINT_CLIFF_TEXEL) * each.x * size.x, 1.0))).rgb;
        }
    }
    Surface s = Surface(vec3(0.0), vec3(0.0), vec3(0.0), 0.0, 0.0, layer[0], 0.0, false);
    vec3 shares;
    float total = 0.0;
    float variance = 0.0;
    for (int i = 0; i < 3; i++) {
        float b = w[i] > 0.0 ? max(tall[i] + w[i] - floorH, 0.0) : 0.0;
        // Keep the height-defined rock edge across a sloping cliff.
        b = mix(b, w[i] * tiles.params.z, coverage);
        vec3 albedo = mix(taps[i].albedo.rgb, tiles.means[layer[i]].rgb, filtered);
        if (TINT) albedo = tinted(albedo, layer[i], i == 2 ? cliffTone : groundTone);
        s.albedo += b * albedo;
        variance += b * taps[i].variance;
        s.normal += b * taps[i].normal;
        s.weights += b * LAYER_COLORS[layer[i]];
        s.roughness += b * tiles.roughness[layer[i]].x;
        s.specular += b * tiles.specular[layer[i]].x;
        total += b;
        shares[i] = b;
    }
    // The first two are one where they are the same layer.
    if (layer[1] == layer[0]) shares.xy = vec2(shares.x + shares.y, 0.0);
    s.topShare = max(shares.x, max(shares.y, shares.z)) / total;
    s.topCliff = shares.z > max(shares.x, shares.y);
    s.top = s.topCliff ? layer[2] : shares.y > shares.x ? layer[1] : layer[0];
    // Anti-tiling: a broad brightness variation over every layer.
    vec2 m = P.xz * tiles.warp.w;
    float macroNoise = valueNoise(m) * 0.6 + valueNoise(m * 2.7 + 11.3) * 0.4;
    s.albedo /= total;
    // Broad changes of soil colour survive the zoom. Use rotated,
    // mip-filtered scales of the existing noise instead of amplifying
    // the cell-sized moisture spots across the whole map.
    if (overview > 0.0) {
        float scale = tiles.warp.w / 56.0;
        mat2 r = mat2(0.8, 0.6, -0.6, 0.8) * (scale * 2.3);
        float region = fieldNoise(P.xz * scale, footprint * scale);
        float local = fieldNoise(r * P.xz, footprint * scale * 2.3);
        float grain = fieldNoise(m * 0.25, footprint * tiles.warp.w * 0.25);
        macroNoise = mix(macroNoise, 0.42 * region + 0.22 * local + 0.14 * macroNoise + 0.22 * grain, overview);
    }
    macroNoise = mix(macroNoise, deposit, 0.48 * middle);
    macroNoise = mix(macroNoise, 0.5, 0.22 * submerged);
    s.albedo *= 1.0 + (macroNoise - 0.5) * 2.0 * tiles.warp.z;
    // The cliff layer's strata (its `strata`, 0: none): level bands of
    // lighter and darker rock, a thick and a thin set, tilted and bent a
    // little by a broad field so they do not read as contour lines. They
    // fade once a pixel spans a band.
    vec2 strata = tiles.roughness[layer[2]].zw;
    if (strata.x * cliff > 0.0) {
        float bend = fieldNoise(P.xz * tiles.warp.w * 0.5, footprint * tiles.warp.w * 0.5) - 0.5;
        float y = P.y * strata.y + 3.0 * bend;
        float band = 0.6 * valueNoise(vec2(y, 3.7)) + 0.4 * valueNoise(vec2(y * 3.3, 11.1));
        float keep = 1.0 - smoothstep(0.25, 1.0, pixel * strata.y * 3.3);
        s.albedo *= 1.0 + strata.x * cliff * keep * (smoothstep(0.32, 0.68, band) - 0.5) * 2.0;
    }
    // The set's relief tint (0: none): the heightfield's curvature over a
    // few cells and over a dozen. Ridges and rims lighter, hollows and the
    // feet of slopes darker: the shape of the land in the colour, which is
    // what is left of it from far above.
    if (tiles.antiTiling.y > 0.0) {
        vec2 curve;
        for (int i = 0; i < 2; i++) {
            vec2 ex = vec2(i == 0 ? 3.0 : 10.0, 0.0);
            curve[i] = groundSlopeAt(cell - ex).x - groundSlopeAt(cell + ex).x
                     + groundSlopeAt(cell - ex.yx).y - groundSlopeAt(cell + ex.yx).y;
        }
        s.albedo *= 1.0 + tiles.antiTiling.y * clamp(dot(curve, vec2(0.55, 0.45)) * 0.5, -0.45, 0.35);
    }
    s.weights /= total;
    s.roughness /= total;
    s.specular /= total;
    s.normal = normalize(s.normal / total);
    // Add unresolved slope variance per axis to GGX alpha squared.
    float alpha = s.roughness * s.roughness;
    s.roughness = sqrt(sqrt(min(1.0, alpha * alpha + 0.5 * variance / total)));
    return s;
}

#define EDGE_SHADE
#include "map_edge.glsl"

void main() {
    // No light of its own until a glowing decal says otherwise; every
    // return path below leaves the glow black.
#ifndef MIRROR
    outGlow = vec4(0.0);
#endif
#ifdef RESOLVE
    uvec2 vis = resolveVisAt(shadePixel).xy;
    vec2 size = resolveSize;
    if (vis.x == VIS_SKY) {
        // Infinite reverse Z: clip depth zero unprojects to a direction
        // (w = 0). Never divide it by w or decode the sentinel as a leaf.
        vec3 ray = normalize((u.inverseViewProj * vec4(shadeXY / size * 2.0 - 1.0, 0.0, 1.0)).xyz);
        vec3 edgeColor;
        if (edgeShade(u.camPos.xyz, ray, 1e30, edgeColor)) {
            outColor = vec4(min(edgeColor * u.photometry.x, vec3(65504.0)), 1.0);
#ifndef MIRROR
            outGlow = vec4(0.0);
#endif
            return;
        }
        vec3 sky = daylight(ray, u.sun.xyz, u.fog.rgb, u.photometry, true);
        // The sun's disc is a light source: the bloom takes it too. The
        // clouds hide both.
        bool wide = u.photometry.y > 0.5;
        float disc = solarDisc(max(1.0 - dot(ray, u.sun.xyz), 0.0)) * smoothstep(0.0, 0.18, ray.y);
        vec3 sunlight = aeUnitTint(AE_SUN_TINT, wide) * (u.photometry.z * disc);
        float sunThrough;
        vec4 cloud = cloudsAlong(u.clouds, u.cloudMap, u.camPos.xyz, ray, u.sun.xyz, u.fog.rgb, u.photometry,
                                 1.0 / max(u.lod.y, 1.0), sunThrough);
        sunlight *= sunThrough;
        sky = sky * cloud.a + cloud.rgb + sunlight;
        outColor = vec4(min(sky * u.photometry.x, vec3(65504.0)), 1.0);
#ifndef MIRROR
        outGlow = vec4(min(sunlight * u.photometry.x, vec3(65504.0)), 0.0);
#endif
        return;
    }
    float z = resolveDepthAt(shadePixel).r;
    inWorld = resolveWorld(shadeXY, size, z);
    surfaceFragCoord = vec4(shadeXY, z, 1.0);
    inDepth = depthOf(uint(leaves[visLeaf(vis)].b.z));
    if (edgeLook() != EDGE_LOOK_NONE) {
        // The shapes off the map stand before the map's far ground
        // (seen from outside, through the cut a hill makes at the edge).
        vec3 toSurface = inWorld - u.camPos.xyz;
        float surface = length(toSurface);
        vec3 edgeColor;
        if (edgeShade(u.camPos.xyz, toSurface / surface, surface - 0.5, edgeColor)) {
            outColor = vec4(min(edgeColor * u.photometry.x, vec3(65504.0)), 1.0);
#ifndef MIRROR
            outGlow = vec4(0.0);
#endif
            return;
        }
    }
    if (visWire(vis)) {
        // The wireframe's line (debug; the prepass drew it over the
        // surface, `prepass_wire.frag`): lighter on deeper (smaller) leaves
        // keeps dense areas readable. Over the sky the depth meets no
        // surface.
        float y = z > 0.0 ? inWorld.y : 0.0;
        outColor = vec4(vec3(0.02 + 0.004 * float(inDepth) + 0.00002 * y), 1.0);
        return;
    }
#endif
    float cs = u.map.w;
    vec2 cell = inWorld.xz / cs;
    vec3 n = groundNormalAt(cell);
    // The water's depth comes from the heightfield: the mesh coarsens with
    // distance, and its error would move the shallows' colours about.
    float bed = u.water.y > 0.5 ? sampleHeight(cell) : inWorld.y;
#ifdef RESOLVE
    vec3 dPdx = resolveOnPlane(shadeXY + vec2(1, 0), size, z, inWorld, n) - inWorld;
    vec3 dPdy = resolveOnPlane(shadeXY + vec2(0, 1), size, z, inWorld, n) - inWorld;
#else
    // In uniform control flow: the tileset samples with explicit gradients.
    vec3 dPdx = dFdx(inWorld), dPdy = dFdy(inWorld);
#endif
    vec3 heightNormal = n;

    // Specular roughness: the tileset's per-layer value when one is bound,
    // else a matte dielectric (ground, mud, grass) for the palette path.
    // The palette path is a dielectric; decals can make patches metallic.
    float roughness = 0.85;
    float metallic = 0.0;
    float specular = 1.0;
    uint top = 0u;
    float topShare = 0.0;
    bool topCliff = false;
    vec3 albedo;
    if ((u.cfg.z & FLAG_TILESET) != 0u) {
        Surface ts = tileset(cell, bed, inWorld, dPdx, dPdy, n);
        if ((u.cfg.z & FLAG_WEIGHTS) != 0u) {
            // Debug view: blend weights as flat layer colours, unlit.
            outColor = vec4(ts.weights, 1.0);
            return;
        }
        albedo = ts.albedo;
        n = ts.normal;
        roughness = ts.roughness;
        specular = ts.specular;
        top = ts.top;
        topShare = ts.topShare;
        topCliff = ts.topCliff;
    } else {
        // Without a tileset: the height palette, or the gameplay materials'
        // (the tileset replaces both, so they are not computed under it).
        float t = (inWorld.y - u.height.y) / max(u.height.x, 1e-3);
        float slope = 1.0 - n.y;

        vec3 grass = vec3(0.23, 0.33, 0.12);
        vec3 dry = vec3(0.42, 0.38, 0.22);
        vec3 rock = vec3(0.36, 0.33, 0.30);
        vec3 darkRock = vec3(0.22, 0.20, 0.19);
        vec3 snow = vec3(0.92, 0.94, 0.97);

        albedo = mix(grass, dry, smoothstep(0.08, 0.2, t));
        albedo = mix(albedo, mix(rock, darkRock, smoothstep(0.3, 0.8, t)), smoothstep(0.12, 0.3, slope));
        float snowLine = 0.55 + 0.1 * sin(inWorld.x * 0.0013) * cos(inWorld.z * 0.0011);
        albedo = mix(albedo, snow, smoothstep(snowLine, snowLine + 0.05, t) * (1.0 - smoothstep(0.35, 0.6, slope)));

        if ((u.cfg.z & FLAG_MATERIALS) != 0u) {
            // Per-cell gameplay materials (AssembleEngine addition), blended
            // bilinearly between cell centres; slopes still turn to rock.
            // Placeholder until material tilesets.
            const vec3 palette[8] = vec3[](
                vec3(0.23, 0.33, 0.12), // grass
                vec3(0.10, 0.20, 0.07), // forest
                vec3(0.60, 0.54, 0.38), // sand
                vec3(0.36, 0.33, 0.30), // rock
                vec3(0.32, 0.30, 0.22), // water (bed)
                vec3(0.45, 0.41, 0.35), // road
                vec3(0.30, 0.23, 0.15), // mud
                vec3(1.0, 0.0, 1.0));
            vec2 p = cell - 0.5;
            ivec2 c0 = ivec2(floor(p));
            vec2 f = p - vec2(c0);
            ivec2 hi = ivec2(u.map.xy) - 1;
            vec3 m00 = palette[min(texelFetch(materialTex, clamp(c0, ivec2(0), hi), 0).r, 7u)];
            vec3 m10 = palette[min(texelFetch(materialTex, clamp(c0 + ivec2(1, 0), ivec2(0), hi), 0).r, 7u)];
            vec3 m01 = palette[min(texelFetch(materialTex, clamp(c0 + ivec2(0, 1), ivec2(0), hi), 0).r, 7u)];
            vec3 m11 = palette[min(texelFetch(materialTex, clamp(c0 + ivec2(1, 1), ivec2(0), hi), 0).r, 7u)];
            albedo = mix(mix(m00, m10, f.x), mix(m01, m11, f.x), f.y);
            albedo = mix(albedo, rock, smoothstep(0.2, 0.45, slope));
        }
    }

    // One map material on both sides of the water toggle. Damp the
    // relief of submerged grains (especially the sand ripples) but keep
    // the same layer colours, height blend and decals. The water's own
    // colour goes on once, over the lit ground: in the refraction pass,
    // or below in the tiers without one.
    if (u.water.y > 0.5 && bed < u.water.x) {
        float wet = smoothstep(0.0, 0.65, u.water.x - bed);
        n = normalize(mix(n, heightNormal, 0.97 * wet));
        roughness = mix(roughness, 0.78, wet);
    }

    vec3 shadeN = n;
    vec3 glow = vec3(0.0);
    if (DECALS) {
        uint decalView = decalWords[1];
        vec3 decalDebug;
        Decals d = applyDecals(albedo, roughness, metallic, specular, n, inWorld, dPdx, dPdy,
                              heightNormal, TERRAIN_EYE, decalView, decalDebug);
        if (decalView != 0u) {
            outColor = vec4(aeToWorking(decalDebug, u.photometry.y > 0.5), 1.0);
            return;
        }
        albedo = d.albedo;
        roughness = d.roughness;
        metallic = d.metallic;
        specular = d.specular;
        shadeN = d.normal;
        glow = d.glow;
    }

    if ((u.cfg.z & FLAG_LOD_COLORS) != 0u) {
        albedo = mix(albedo, hue(float(inDepth) * 0.13), 0.65);
    }
    // Every colour above was authored in BT.709 (the tileset's sRGB albedo,
    // the palette, the decals): the lighting runs in the working space.
    bool wide = u.photometry.y > 0.5;
    albedo = aeToWorking(albedo, wide);
    glow = aeToWorking(glow, wide);

    vec3 L = normalize(u.sun.xyz);
    vec3 V = normalize(TERRAIN_EYE - inWorld);
    // On the ground, against the ground as the heights texture has it (the
    // mesh's LOD error would read as shadow on convex slopes).
    // Both shadows at the bilinear ground under the pixel (what the hills'
    // shadow heights and the units' feet are measured against), not the
    // LOD mesh's height. The darker one wins (they are the same sun).
    vec3 ground = vec3(inWorld.x, sampleHeight(inWorld.xz / u.map.w), inWorld.z);
    vec3 tint;
    // Bias from the heightfield surface, so texture normals cannot bend
    // or break the edges of a nearby unit's shadow.
    float units = unitSunAt(unitShadowReceiver(inWorld), heightNormal, tint);
    // Direct sun as illuminance (lux), before the receiver cosine. The
    // terrain is a rough dielectric (F0 0.04, the tileset's roughness);
    // a decal's material can raise the roughness or make the patch
    // metallic (F0 = its colour).
    vec3 sunlight = aeUnitTint(AE_SUN_TINT, wide) * u.photometry.z;
    float open = sunAt(ground.xz, ground.y);
    float lit = min(open, units);
    if (RELIEF_ON && lit > 0.0 && topShare > 0.5) {
        // The layer's own shadows, gone toward where another shows as much;
        // the water takes them as it does the normals.
        float share = smoothstep(0.5, 0.75, topShare);
        if (u.water.y > 0.5) share *= 1.0 - smoothstep(0.0, 0.65, u.water.x - bed);
        lit *= reliefSun(top, inWorld, dPdx, dPdy, heightNormal, L, layerAxes(top, heightNormal, topCliff), share);
    }
    vec3 sunE = sunlight * lit * tint;
    SurfaceBRDF s = SurfaceBRDF(albedo, mix(vec3(0.04), albedo, metallic), max(roughness, 0.04), metallic,
                                mix(specular, 1.0, metallic));
    vec3 color = brdfLight(s, shadeN, V, L, sunE);
    color += brdfSky(s, shadeN, V, L, sunE, sunlight * open, u.fog.rgb, u.photometry, u.sky);
    // The clustered lights (no shadows).
#ifndef MIRROR
    if (lightsOn()) {
        color += lightsSurface(lightClusterFrag(surfaceFragCoord), inWorld, shadeN, V, s);
    }
#endif

#ifndef WATER_REFRACT_OWNER
    // Ground under water (AssembleEngine addition): tint by the depth of the
    // water column. This is the part of RA3's underwater pass the water
    // surface (water.frag) builds on: the surface blends its reflection
    // over this.
    if (u.water.y > 0.5 && bed < u.water.x) {
        float depth = u.water.x - bed;
        if ((u.cfg.z & FLAG_WATER) != 0u) {
            // Caustics while the surface is drawn: the sunlight focused by
            // the waves, two drifting layers of ridged noise whose
            // product leaves bright threads, fading with depth.
            vec2 q = inWorld.xz * 0.12;
            float t = u.water.w;
            float r0 = 1.0 - abs(valueNoise(q + vec2(t * 0.11, t * 0.07)) * 2.0 - 1.0);
            float r1 = 1.0 - abs(valueNoise(q * 1.37 + vec2(-t * 0.09, t * 0.12) + 5.3) * 2.0 - 1.0);
            float caustic = pow(r0 * r1, 6.0) * exp(-depth * 0.18) * smoothstep(0.0, 0.5, depth);
            color += brdfDiffuse(s, shadeN, V) * sunE * max(dot(shadeN, L), 0.0) * caustic * 0.9;
        }
        // The water body's in-scattered radiance (cd/m²), deep and shallow.
        vec3 deep = aeToWorking(vec3(786.0, 3146.0, 4719.0), wide);
        vec3 shallow = aeToWorking(vec3(3146.0, 7471.0, 8258.0), wide);
        vec3 tint = mix(shallow, deep, 1.0 - exp(-depth * u.water.z * 0.3));
        // What the water absorbs, eased in from the waterline.
        color *= mix(vec3(1.0), aeToWorking(vec3(0.6, 0.8, 0.85), wide), smoothstep(0.0, 0.65, depth));
        color = mix(color, tint, 1.0 - exp(-depth * u.water.z));
        // Water puts a glow out within a metre.
        glow *= 1.0 - smoothstep(0.0, 1.0, depth);
    }

#endif

    // Emissive: after the light and the shadows. Explosions go off only in
    // sight (the client's rule); if the spot falls out of sight while it
    // glows, the fog of war dims the glow as it dims the scar under it.
    // A scar's glow, as luminance: the decal shader's black-body glow
    // (0..~1 at full heat) times its peak (cd/m²).
    vec3 emitted = glow * 19660.8;
    color += emitted;

    color *= edgeDim(inWorld.xz);
    float dist = distance(inWorld, TERRAIN_EYE);
    float fogged = fogAmount(dist);
    color = mix(color, u.fog.rgb, fogged);
    // After the distance fog: applyVision says why.
    if ((u.cfg.z & FLAG_VISION) != 0u) {
        color = applyVision(color, inWorld, 1.0);
        emitted = dimVision(emitted, inWorld.xz);
    }
    // The scene buffer holds exposed radiance (the tonemap only curves).
    color *= u.photometry.x;
    // The bloom's light sources: only the emission, after the same fog and
    // vision the scene sees (fog is not a light source).
#ifndef MIRROR
    outGlow = vec4(emitted * (1.0 - fogged) * u.photometry.x, 1.0);
#endif

#ifdef BARY
    // Wireframe overlay. Sub-mesh triangles are emitted as (v0, apex, v2), so the
    // hypotenuse is the edge where the apex weight is 0: hiding it shows LEB quads.
    if ((u.cfg.z & (FLAG_WIRE_TRIS | FLAG_WIRE_QUADS)) != 0u) {
        vec3 b = gl_BaryCoordEXT;
        vec3 edge = smoothstep(vec3(0.0), fwidth(b) * 1.2, b);
        float e = (u.cfg.z & FLAG_WIRE_QUADS) != 0u ? min(edge.x, edge.z) : min(min(edge.x, edge.y), edge.z);
        color = mix(vec3(0.02), color, 0.35 + 0.65 * e);
    }
#endif
    outColor = vec4(color, 1.0);
}

#ifdef RESOLVE
#undef main
// The pixels with a scar candidate (SCAR_STAGE): the queue variant's
// dispatch arguments (x, 1, 1), the count, then their pixel list entries.
// Its capacity follows the buffer's length (terrain.rs: one entry a pixel);
// past it a pixel keeps stage 1's colour, without its scars.
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) buffer ScarQueue { uint scarQueue[]; } ae_ScarQueue[];
#define scarQueue ae_ScarQueue[AE_BUF(16)].scarQueue
#define SCAR_QUEUE_CAPACITY (uint(scarQueue.length()) - 4u)
// The checkerboard's re-shade queue (visibility_terrain_fill.comp), laid
// out as the scar queue without a cap: words.w its index, 0 to shade the
// pixel list. With decals the queue runs on the scars' stage-2 pipeline.
#define SHADE_QUEUE ae.words.w
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer ShadeQueue { uint queued[]; } ae_ShadeQueue[];
#define shadeQueue ae_ShadeQueue[SHADE_QUEUE].queued
void main() {
    if (SHADE_QUEUE != 0u) {
        uint i = gl_GlobalInvocationID.x;
        if (i >= shadeQueue[3]) {
            return;
        }
        shadeAt(shadeQueue[4u + i]);
    } else if (SCAR_STAGE == 2u) {
        uint i = gl_GlobalInvocationID.x;
        if (i >= min(scarQueue[3], SCAR_QUEUE_CAPACITY)) {
            return;
        }
        shadeAt(scarQueue[4u + i]);
    } else if (!shadeBegin(VIS_KIND_TERRAIN)) {
        return;
    }
    resolveMain();
    shadeEnd(outColor, outGlow);
    if (SCAR_STAGE == 1u && scarQueued) {
        uint at = atomicAdd(scarQueue[3], 1u);
        if (at < SCAR_QUEUE_CAPACITY) {
            scarQueue[4u + at] = shadeEntry;
            if (at % gl_WorkGroupSize.x == 0u) {
                atomicAdd(scarQueue[0], 1u);
            }
        }
    }
}
#endif
