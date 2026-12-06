// A model's material (src/models.rs) lit like the darts (units.frag): sun
// past the hills, the units and the particles, sky, fog. glTF's
// metallic-roughness: base colour, metallic and roughness (factors and
// texture), normal map, occlusion and emissive.
#define MODELS
#include "photometry.glsl"
#include "units_common.glsl"
#include "units_models.glsl"
#define AE_LIGHT_BASE 4
#include "lights.glsl"

#ifdef RESOLVE
// A full-screen pass over the depth prepass's visibility buffer
// (visibility.glsl, image 13): the pixels whose surface is a model's
// triangle. Its three vertices are skinned and placed as the vertex shader
// does, and the pixel's barycentrics (visibility_resolve.glsl) interpolate
// them; the textures' gradients come from the barycentrics' (a quad here
// may straddle surfaces). The prepass tested the alpha mask.
#include "units_dart.glsl"
#include "visibility.glsl"
#include "visibility_resolve.glsl"
layout(location = 0) in vec2 inScreen;
#define resolveVisibility usampler2D(ae_images_uint[AE_IMAGE(13)], ae_samplers[AE_SAMPLER(1)])
vec3 inWorld;
vec3 inNormal;
vec4 inTangent;
vec4 inUv;
vec4 inColor;
uint inMaterial;
// The UV sets' change one pixel right and one down.
vec4 uvDx, uvDy;
vec4 surfaceFragCoord;
#ifdef SUB
float inSceneAlpha;
#endif
#else
layout(location = 0) in vec3 inWorld;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec4 inTangent;
layout(location = 3) in vec4 inUv;
layout(location = 4) in vec4 inColor;
layout(location = 5) flat in uint inMaterial;

#ifdef SUB
layout(location = 6) flat in float inSceneAlpha;
#endif
#define surfaceFragCoord gl_FragCoord
#endif
layout(location = 0) out vec4 outColor;
#ifndef MIRROR
layout(location = 1) out vec4 outGlow;
#endif

// Texture k of the material (0 base colour, 1 normal, 2 occlusion,
// 3 emissive) at its UV set, through its KHR_texture_transform.
vec4 sampleTex(Material m, uint k) {
    vec2 uv = m.uvSet[k] == 0u ? inUv.xy : inUv.zw;
    vec4 a = m.xform[2u * k];
    uv = mat2(a.xy, a.zw) * uv + m.xform[2u * k + 1u].xy;
#ifdef RESOLVE
    vec2 dx = mat2(a.xy, a.zw) * (m.uvSet[k] == 0u ? uvDx.xy : uvDx.zw);
    vec2 dy = mat2(a.xy, a.zw) * (m.uvSet[k] == 0u ? uvDy.xy : uvDy.zw);
    return textureGrad(
        sampler2D(ae_images[nonuniformEXT(m.tex[k])], ae_samplers[nonuniformEXT(m.texSampler[k])]), uv, dx, dy);
#else
    return texture(
        sampler2D(
            ae_images[nonuniformEXT(m.tex[k])],
            ae_samplers[nonuniformEXT(m.texSampler[k])]
        ),
        uv
    );
#endif
}

// The metallic-roughness texture (roughness in G, metallic in B), through
// its own UV set and transform.
vec4 sampleMetallicRoughness(Material m) {
    vec2 uv = m.uvSet2.x == 0u ? inUv.xy : inUv.zw;
    vec4 a = m.xform2[0u];
    uv = mat2(a.xy, a.zw) * uv + m.xform2[1u].xy;
#ifdef RESOLVE
    vec2 dx = mat2(a.xy, a.zw) * (m.uvSet2.x == 0u ? uvDx.xy : uvDx.zw);
    vec2 dy = mat2(a.xy, a.zw) * (m.uvSet2.x == 0u ? uvDy.xy : uvDy.zw);
    return textureGrad(
        sampler2D(ae_images[nonuniformEXT(m.tex2.x)], ae_samplers[nonuniformEXT(m.tex2Sampler.x)]), uv, dx, dy);
#else
    return texture(
        sampler2D(
            ae_images[nonuniformEXT(m.tex2.x)],
            ae_samplers[nonuniformEXT(m.tex2Sampler.x)]
        ),
        uv
    );
#endif
}

#ifdef RESOLVE
// The pixel's surface from the visibility buffer: false where it is not a
// model's.
bool resolveModel() {
    uvec2 vis = texelFetch(resolveVisibility, ivec2(gl_FragCoord.xy), 0).xy;
    if ((vis.x & VIS_KIND) != VIS_MODEL) {
        return false;
    }
    uint row = vis.x & ~VIS_KIND;
    uint record = vis.y >> VIS_RECORD_SHIFT;
    uint first = 3u * (vis.y & ((1u << VIS_RECORD_SHIFT) - 1u));
    DrawRecord d = draws[record];
    Unit unit = placedUnit(row);
    uint pose = poseOffset(row);
    float fit = modelClasses[d.cls].fit.x;
    Skinned s0 = skinVertex(d, modelIndices[first], pose);
    Skinned s1 = skinVertex(d, modelIndices[first + 1u], pose);
    Skinned s2 = skinVertex(d, modelIndices[first + 2u], pose);
    vec3 w0 = place(unit, s0.pos * fit), w1 = place(unit, s1.pos * fit), w2 = place(unit, s2.pos * fit);
    vec2 size = vec2(textureSize(resolveVisibility, 0));
    Barycentrics b = barycentrics(u.viewProj * vec4(w0, 1.0), u.viewProj * vec4(w1, 1.0), u.viewProj * vec4(w2, 1.0),
                                  pixelNdc(gl_FragCoord.xy, size), size);
    vec3 l = b.l;
    inWorld = l.x * w0 + l.y * w1 + l.z * w2;
    surfaceFragCoord = fragCoordAt(u.viewProj, inWorld);
    inNormal = orient(unit, l.x * s0.normal + l.y * s1.normal + l.z * s2.normal);
    inTangent = vec4(orient(unit, l.x * s0.tangent.xyz + l.y * s1.tangent.xyz + l.z * s2.tangent.xyz), s0.tangent.w);
    inUv = l.x * s0.uv + l.y * s1.uv + l.z * s2.uv;
    uvDx = b.ddx.x * s0.uv + b.ddx.y * s1.uv + b.ddx.z * s2.uv;
    uvDy = b.ddy.x * s0.uv + b.ddy.y * s1.uv + b.ddy.z * s2.uv;
    inColor = l.x * s0.color + l.y * s1.color + l.z * s2.color;
    inMaterial = d.material | (min(d.level, 7u) << 28u) | (selectedRow(row) ? 0x80000000u : 0u);
#ifdef SUB
    inSceneAlpha = attrf(ATTR_WATER, row) > 0.0 ? 0.5 : 1.0;
#endif
    return true;
}
#endif

void main() {
#ifdef RESOLVE
    if (!resolveModel()) {
        discard;
    }
#endif
    bool wide = u.photometry.y > 0.5;
    Material m = materials[inMaterial & 0x0fffffffu];
    vec4 base = m.baseColor * inColor;
    if (m.tex.x != 0u) {
        base *= sampleTex(m, 0u);
    }
    // A unit the HUD selected: its base colour halfway to white.
    base.rgb = mix(base.rgb, vec3(1.0), 0.5 * float(inMaterial >> 31));
    // Tinted by the level of detail (u.lod.y; the L key): green full,
    // then yellow, orange, red, magenta, blue, cyan, white (level 7).
    if (u.lod.y > 0.5) {
        const vec3 tints[8] = vec3[8](vec3(0.1, 0.9, 0.1), vec3(0.9, 0.9, 0.1), vec3(1.0, 0.5, 0.0), vec3(0.9, 0.1, 0.1),
                                      vec3(0.9, 0.1, 0.9), vec3(0.3, 0.2, 1.0), vec3(0.1, 0.8, 0.9), vec3(1.0, 1.0, 1.0));
        base.rgb = mix(base.rgb, tints[(inMaterial >> 28u) & 7u], 0.7);
    }
#ifdef MASKED
    if (base.a < m.emissive.w) {
        discard;
    }
#endif
    // glTF's base colour (sRGB) is BT.709: the lighting runs in the
    // working space.
    base.rgb = aeToWorking(base.rgb, wide);
    vec3 n = normalize(inNormal);
    vec3 t = inTangent.xyz;
    if (m.params.z > 0.5 && dot(n, UNIT_VIEW_POS - inWorld) < 0.0) {
        n = -n;
        t = -t;
    }
    vec3 surfaceNormal = n;
    if (m.tex.y != 0u && dot(t, t) > 1e-12) {
        t = normalize(t - n * dot(n, t));
        vec3 b = cross(n, t) * inTangent.w;
        vec3 tn = sampleTex(m, 1u).xyz * 2.0 - 1.0;
        tn.xy *= m.params.x;
        n = normalize(mat3(t, b, n) * tn);
    }
    float ao = m.tex.z != 0u ? mix(1.0, sampleTex(m, 2u).r, m.params.y) : 1.0;
    vec3 emissive = m.emissive.rgb;
    if (m.tex.w != 0u) {
        emissive *= sampleTex(m, 3u).rgb;
    }
    emissive = aeToWorking(emissive, wide);
    float metallic = clamp(m.pbr.x, 0.0, 1.0);
    float roughness = clamp(m.pbr.y, 0.0, 1.0);
    if (m.tex2.x != 0u) {
        vec4 mr = sampleMetallicRoughness(m);
        roughness *= mr.g;
        metallic *= mr.b;
    }
    roughness = max(roughness, 0.04);

    vec3 v = normalize(UNIT_VIEW_POS - inWorld);
    vec3 tint;
    float units = unitSunAt(inWorld, surfaceNormal, tint);
    // Illuminance (lux) before the cosine; the particles' tint colours the
    // sunlight they shade.
    vec3 sunE = aeUnitTint(AE_SUN_TINT, wide) * (u.photometry.z * min(sunAt(inWorld), units)) * tint;
    vec3 skyR = aeUnitTint(AE_SKY_TINT, wide) * (u.photometry.w / AE_PI);
    SurfaceBRDF s = SurfaceBRDF(base.rgb, mix(vec3(0.04), base.rgb, metallic), roughness, metallic);
    vec3 color = brdfLight(s, n, v, normalize(u.sun.xyz), sunE);
    color += brdfSky(s, n, v) * (skyR * ao);
    // glTF's emissive factor x strength is dimensionless; the engine reads
    // it as luminance in cd/m² at this scale (documented in lighting.md).
    vec3 emitted = emissive * 19660.8;
    color += emitted;
#ifndef MIRROR
    if (lightsOn()) {
        color += lightsSurface(lightClusterFrag(surfaceFragCoord), inWorld, n, v, s);
    }
#endif
    float dist = distance(inWorld, UNIT_VIEW_POS);
    float fog = 1.0 - exp(-pow(dist * u.fog.w, 1.5));
    outColor = vec4(mix(color, u.fog.rgb, fog) * u.photometry.x, 1.0);
#ifdef SUB
    outColor.a = inSceneAlpha;
#endif
    // The bloom's light sources: the material's emission, after the same
    // fog the scene sees (a fogged model's emission is not a light source).
#ifndef MIRROR
    outGlow = vec4(emitted * (1.0 - fog) * u.photometry.x, 1.0);
#endif
}
