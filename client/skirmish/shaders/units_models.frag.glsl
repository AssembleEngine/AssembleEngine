// A model's material (src/models.rs) and the units' lighting: sun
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
// The shading from the depth prepass's visibility buffer (visibility.glsl,
// image 13), in compute (visibility_shade.glsl: an invocation per pixel
// whose surface is a model's triangle). Its three vertices are skinned and placed as the vertex shader
// does, and the pixel's barycentrics (visibility_resolve.glsl) interpolate
// them; the textures' gradients come from the barycentrics'. The prepass
// tested the alpha mask.
#include "units_place.glsl"
#include "visibility.glsl"
#include "visibility_resolve.glsl"
#include "units_shade.glsl"
vec3 inWorld;
vec3 inNormal;
vec4 inTangent;
vec4 inUv;
vec4 inColor;
uint inMaterial;
uint inClass;
// A two-sided command's triangle seen from behind (resolveSetup).
bool inBackFace;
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
layout(location = 8) flat in uint inClass;
// Only the two-sided pipelines draw back faces. The reflection flips the
// front-face state with its winding (reflect.rs), so gl_FrontFacing names
// the true front there too.
#define inBackFace (!gl_FrontFacing)

#ifdef SUB
layout(location = 6) flat in float inSceneAlpha;
#endif
#define surfaceFragCoord gl_FragCoord
layout(location = 0) out vec4 outColor;
#ifndef MIRROR
layout(location = 1) out vec4 outGlow;
#endif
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
// The triangles of the workgroup's entries, each set up once (option B of
// docs/SKIN_PASS_DESIGN.md): the 64 entries of a workgroup are consecutive
// in the models' run (Morton order, so about an 8x8 tile of a block), and
// neighbouring pixels mostly share a triangle. Per distinct (row,
// triangle): its draw record, its three corners skinned and placed, their
// clip positions and attributes, in shared memory (struct of arrays, slot
// t); each entry then only takes its barycentrics and interpolates
// (resolveSurface): the per-pixel arithmetic of before, split.
const uint SHADE_GROUP = 64u;
shared vec4 tClip[3][SHADE_GROUP];
shared vec3 tWorld[3][SHADE_GROUP];
shared vec3 tNormal[3][SHADE_GROUP];  // model space, oriented per pixel as before
shared vec3 tTangent[3][SHADE_GROUP];
shared vec4 tUv[3][SHADE_GROUP];
shared vec4 tColor[3][SHADE_GROUP];
shared vec4 tRot[SHADE_GROUP];        // the unit's rotation (orient)
shared float tSign[SHADE_GROUP];      // the first corner's bitangent sign
shared uvec4 tWords[SHADE_GROUP];     // material word, class, back face, scene alpha (float bits)

// Set up triangle `triangle` of row `row` into slot t.
void resolveSetup(uint row, uint triangle, uint t) {
    uint first = 3u * triangle;
    Unit unit = placedUnit(row);
    // The draw record: the triangle's slot in its class's commands (the
    // same in every class drawn with its model), through the class's.
    uint slot = modelTriangleSlot(triangle);
    DrawRecord d = draws[classCommands[modelClasses[unit.cls].cmd.x + slot]];
    uint pose = poseOffset(row);
    float fit = modelClasses[d.cls].fit.x;
    Skinned s0 = skinVertex(d, modelIndices[first], pose);
    Skinned s1 = skinVertex(d, modelIndices[first + 1u], pose);
    Skinned s2 = skinVertex(d, modelIndices[first + 2u], pose);
    vec3 w0 = place(unit, s0.pos * fit), w1 = place(unit, s1.pos * fit), w2 = place(unit, s2.pos * fit);
    vec4 c0 = u.viewProj * vec4(w0, 1.0), c1 = u.viewProj * vec4(w1, 1.0), c2 = u.viewProj * vec4(w2, 1.0);
    tClip[0][t] = c0;
    tClip[1][t] = c1;
    tClip[2][t] = c2;
    tWorld[0][t] = w0;
    tWorld[1][t] = w1;
    tWorld[2][t] = w2;
    tNormal[0][t] = s0.normal;
    tNormal[1][t] = s1.normal;
    tNormal[2][t] = s2.normal;
    tTangent[0][t] = s0.tangent.xyz;
    tTangent[1][t] = s1.tangent.xyz;
    tTangent[2][t] = s2.tangent.xyz;
    tUv[0][t] = s0.uv;
    tUv[1][t] = s1.uv;
    tUv[2][t] = s2.uv;
    tColor[0][t] = s0.color;
    tColor[1][t] = s1.color;
    tColor[2][t] = s2.color;
    tRot[t] = unit.rot;
    tSign[t] = s0.tangent.w;
    // A back face, as the rasterizer's gl_FrontFacing tells it: the
    // screen's winding (counter-clockwise is front, the viewport keeps
    // NDC's y down), from the clip positions' determinant, whose sign is
    // the projected triangle's times w0 w1 w2 (right also with a corner
    // behind the camera). Only a two-sided command's (the slot's low bit:
    // a double-sided material's open pieces) are drawn.
    bool back = (slot & 1u) != 0u && determinant(mat3(c0.xyw, c1.xyw, c2.xyw)) > 0.0;
    float sceneAlpha = 1.0;
#ifdef SUB
    sceneAlpha = attrf(ATTR_WATER, row) > 0.0 ? 0.5 : 1.0;
#endif
    tWords[t] = uvec4(d.material | (min(d.level, 7u) << 28u) | (selectedRow(row) ? 0x80000000u : 0u), unit.cls,
                      back ? 1u : 0u, floatBitsToUint(sceneAlpha));
}

// The pixel's surface from slot t's triangle.
void resolveSurface(uint t) {
    vec4 c0 = tClip[0][t], c1 = tClip[1][t], c2 = tClip[2][t];
    vec2 size = resolveSize;
    Barycentrics b = barycentrics(c0, c1, c2, pixelNdc(shadeXY, size), size);
    uvec4 words = tWords[t];
    inBackFace = words.z != 0u;
    vec3 l = b.l;
    inWorld = l.x * tWorld[0][t] + l.y * tWorld[1][t] + l.z * tWorld[2][t];
    surfaceFragCoord = fragCoordAt(u.viewProj, inWorld, shadeXY);
    vec4 rot = tRot[t];
    inNormal = rotate(rot, l.x * tNormal[0][t] + l.y * tNormal[1][t] + l.z * tNormal[2][t]);
    inTangent = vec4(rotate(rot, l.x * tTangent[0][t] + l.y * tTangent[1][t] + l.z * tTangent[2][t]), tSign[t]);
    vec4 uv0 = tUv[0][t], uv1 = tUv[1][t], uv2 = tUv[2][t];
    inUv = l.x * uv0 + l.y * uv1 + l.z * uv2;
    uvDx = b.ddx.x * uv0 + b.ddx.y * uv1 + b.ddx.z * uv2;
    uvDy = b.ddy.x * uv0 + b.ddy.y * uv1 + b.ddy.z * uv2;
    inColor = l.x * tColor[0][t] + l.y * tColor[1][t] + l.z * tColor[2][t];
    inClass = words.y;
    inMaterial = words.x;
#ifdef SUB
    inSceneAlpha = uintBitsToFloat(words.w);
#endif
}
#endif

void main() {
    bool wide = u.photometry.y > 0.5;
    Material m = materials[inMaterial & 0x0fffffffu];
    vec4 base = m.baseColor * inColor;
    if (m.tex.x != 0u) {
        base *= sampleTex(m, 0u);
    }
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
    // A class-colour material (params.w; the placeholder's): the unit's
    // class colour (working space, as the frame block holds it).
    if (m.params.w > 0.5) {
        base.rgb *= u.classes[inClass].rgb;
    }
    // A unit the HUD selected: its base colour halfway to white.
    base.rgb = mix(base.rgb, vec3(1.0), 0.5 * float(inMaterial >> 31));
    vec3 n = normalize(inNormal);
    vec3 t = inTangent.xyz;
    // A back face (a two-sided command's): its normal reversed (glTF).
    if (inBackFace) {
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

#ifdef RESOLVE
#undef main
// Each entry's key (row, triangle; none past the run), the slot of a key's
// first entry (its leader), and the leaders in slot order.
shared uvec2 entryKey[SHADE_GROUP];
shared uint leaderSlot[SHADE_GROUP];
shared uint slotLeader[SHADE_GROUP];
shared uint slots;

void main() {
    uint li = gl_LocalInvocationIndex;
    bool inRun = shadeBegin(VIS_KIND_MODEL);
    uvec2 key = uvec2(0xffffffffu);
    if (inRun) {
        uvec2 vis = resolveVisAt(shadePixel).xy;
        key = uvec2(visObject(vis), visTriangle(vis));
    }
    entryKey[li] = key;
    if (li == 0u) {
        slots = 0u;
    }
    barrier();
    // The first entry with this key leads it and takes a slot.
    uint leader = li;
    if (inRun) {
        for (uint j = 0u; j < li; j++) {
            if (all(equal(entryKey[j], key))) {
                leader = j;
                break;
            }
        }
        if (leader == li) {
            uint t = atomicAdd(slots, 1u);
            leaderSlot[li] = t;
            slotLeader[t] = li;
        }
    }
    barrier();
    // One invocation per distinct triangle sets it up.
    if (li < slots) {
        uvec2 k = entryKey[slotLeader[li]];
        resolveSetup(k.x, k.y, li);
    }
    barrier();
    if (!inRun) {
        return;
    }
    resolveSurface(leaderSlot[leader]);
    resolveMain();
    shadeEnd(outColor, outGlow);
}
#endif
