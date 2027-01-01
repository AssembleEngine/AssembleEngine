#version 460
// The water surface (M7), after the look of Red Alert 3's ocean, cut down to
// what reads at RTS distances and drawn over the terrain instead of from
// copies of it:
//
// * The refraction is what the target already holds: the terrain under the
//   water is tinted by its depth and lit by caustics (terrain.frag), and
//   the surface blends over it, premultiplied: the sky it reflects plus
//   the sun's glints (added light). No planar reflection, no refraction
//   copy, no wave particles: the surface has no geometry of its own to
//   reflect at these distances, and units are a few pixels across.
// * The waves are analytic and shade only (the plane is not displaced):
//   eight trains of sines from 48 m to 0.7 m, each fading out as it nears
//   the pixel size, its slope then counted as roughness that widens the
//   sun's highlight, so the glitter neither aliases nor
//   vanishes with distance.
// * Shore foam, by the water's depth: crests running in to the waterline
//   and a foam line
//   along it, broken up by noise.
// * The waterline fades over the first half metre of depth, where the
//   terrain mesh and the plane meet.
#ifdef LIGHTS_QUAD
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_quad : require
#extension GL_EXT_shader_quad_control : require
#extension GL_EXT_maximal_reconvergence : require
#endif
#define GRAPHICS
#if defined(RICH) || defined(REFRACT)
#define UNDERWATER
#endif
#include "terrain_common.glsl"
#include "photometry.glsl"
#include "atmosphere.glsl"
#include "clouds.glsl"
#include "clouds_sky.glsl"
#include "terrain_shading.glsl"
#include "lights.glsl"
#include "map_edge.glsl"
#ifdef REFRACT
#include "water_refraction.glsl"
#endif
#ifdef REFLECT
#include "water_reflect.glsl"
#endif

#ifdef WATER_MESH
#define WAVE_SAMPLE 14
#include "water_patch.glsl"
#include "water_ocean.glsl"
#endif

#ifdef RICH
#include "water_volume.glsl"
#endif

// Sunlight reaching the surface at `P` (over `depth` metres of water) past
// the units, `tint` past the particles, from the sun mask (sun_mask.comp,
// its blur; images 10 and 11, which the surface has no other use for). The
// mask holds the shadow of what the depth prepass drew, and the surface is
// not in it: the sun's ray through `P` goes on to the bed, and what shades
// the surface shades the bed there, so the mask is read at that point's
// pixel (the reverse of the caustics' way up from the bed,
// water_underwater.frag). What is under water (a submarine, what walks the
// bed) shades the bed and not the surface, and where a unit stands in front
// of that point the mask has the unit's own shadow: the mask marks both
// (sun_mask.glsl's SUN_MASK_SPARES), and the surface is lit there. Where the
// point is off the screen the mask has nothing of it and the surface is lit,
// the shadow fading out over the screen's last MASK_EDGE pixels (deep water
// on the screen's side away from the sun: 1.1 m a metre of depth under the
// default sun).
const float MASK_EDGE = 16.0;
float unitSunMaskAt(vec3 P, float depth, out vec3 tint) {
    tint = vec3(1.0);
    if (!UNIT_SHADOWS || u.unitShadowScale[0].w < 0.5) return 1.0;
    vec2 size = vec2(textureSize(AE_US2D(10, 0), 0));
    vec3 L = normalize(u.sun.xyz);
    float down = max(L.y, 0.08);
    vec3 bed = P - L * (max(depth, 0.0) / down);
    // Once more with the ground's height there: the bed slopes.
    bed = P - L * (max(P.y - sampleHeight(bed.xz / u.map.w), 0.0) / down);
    vec4 clip = u.viewProj * vec4(bed, 1.0);
    if (clip.w <= 0.0) return 1.0;
    vec2 at = (clip.xy / clip.w * 0.5 + 0.5) * size;
    vec2 inside = min(at, size - at);
    float known = clamp(min(inside.x, inside.y) / MASK_EDGE, 0.0, 1.0);
    if (known <= 0.0) return 1.0;
    ivec2 pixel = min(ivec2(at), ivec2(size) - 1);
    if (u.unitShadowAxes[0].w > 0.5) {
        tint = mix(tint, texelFetch(AE_S2D(11, 0), pixel, 0).rgb, known);
    }
    // The mask's lit fraction (sun_mask.glsl's texel, x).
    uvec2 m = texelFetch(AE_US2D(10, 0), pixel, 0).xy;
    bool spared = (m.y & 0x8000u) != 0u;
    return spared ? 1.0 : mix(1.0, uintBitsToFloat(m.x), known);
}

#ifdef LIGHTS_QUAD
// The four pixels of a quad share the walk of their lights
// (`water.lights.quad`). All four run to the end, those outside the triangle
// too, and meet again after the walk, whose length is each one's own.
layout(full_quads) in;

vec3 quadSum(vec3 v) {
    v += subgroupQuadSwapHorizontal(v);
    return v + subgroupQuadSwapVertical(v);
}

// `lightsSpecularDiffuse` in quarters: each pixel of the quad takes every
// fourth light of one list (the first pixel's cluster's) at its own point and
// normal, and all four get the sum. No light is left out; a light's glint is
// the one of the pixel that took it, so the glints are 2x2 blocks. Every
// pixel of the quad has to get here, helpers included.
vec3 lightsSpecularDiffuseQuad(uint cluster, vec3 p, vec3 n, vec3 v, SurfaceBRDF s, bool diffuse, out vec3 lit) {
    bool unculled;
    uvec2 range = lightRange(subgroupQuadBroadcast(cluster, 0u), unculled);
    bool any = quadSum(vec3(diffuse ? 1.0 : 0.0)).x > 0.0;
    uvec2 at = uvec2(gl_FragCoord.xy) & 1u;
    vec3 sum = vec3(0.0);
    lit = vec3(0.0);
    for (uint k = at.x + 2u * at.y; k < range.y; k += 4u) {
        Light l = lights[unculled ? k : lightIndex[range.x + k]];
        vec3 L;
        vec3 E = lightIlluminance(l, p, L) * max(dot(n, L), 0.0);
        if (max(E.r, max(E.g, E.b)) <= 0.0) {
            continue;
        }
        sum += brdfSpecular(s, n, v, L) * E;
        if (any) {
            lit += E;
        }
    }
    sum = quadSum(sum);
    lit = quadSum(lit);
    return sum;
}
#endif

layout(location = 0) in vec3 inWorld;
layout(location = 0) out vec4 outColor;
layout(location = 1) out vec4 outGlow;

const int TRAINS = 8;
// Wavelength (m), direction (radians), steepness (amplitude × wavenumber:
// the slope each train adds).
const float LENGTH[TRAINS] = float[](48.0, 27.0, 15.0, 8.3, 4.6, 2.5, 1.4, 0.75);
const float ANGLE[TRAINS] = float[](0.55, 1.15, 0.2, 0.9, -0.1, 0.65, 1.4, 0.35);
const float STEEP[TRAINS] = float[](0.05, 0.06, 0.07, 0.08, 0.08, 0.07, 0.06, 0.05);

// The surface's speculars (sun and clustered lights) use the shared GGX
// BRDF at the water's F0 (0.06, raised from water's 0.02 so the ripples
// read from above). This gain keeps the highlight's brightness where the
// step's reference captures put it: 0.062 was tuned without the receiver
// cosine, and the reference sun (42 degrees up) has N.L = sin(42) = 0.669
// at the mirror, so applying the cosine needs 0.062 / 0.669. The gain is an
// art calibration; the lights use the same response, so a source's glint
// does not depend on whether it is the sun.
const float WATER_SPECULAR_GAIN = 0.0926;

// Slope (d height / dx, d height / dz) of the waves at p, with trains finer
// than about three pixels faded out (`pix`: world units per pixel); `lost`
// gets the squared slope of what was faded.
vec2 waveSlope(vec2 p, float t, float pix, out float lost) {
    vec2 slope = vec2(0.0);
    lost = 0.0;
    for (int i = 0; i < TRAINS; ++i) {
        float k = 6.2831853 / LENGTH[i];
        float omega = sqrt(9.81 * k); // deep water
        vec2 d = vec2(cos(ANGLE[i]), sin(ANGLE[i]));
        float resolved = 1.0 - smoothstep(0.15, 0.4, pix / LENGTH[i]);
        float s = STEEP[i] * cos(dot(d, p) * k - omega * t);
        slope += d * s * resolved;
        lost += STEEP[i] * STEEP[i] * (1.0 - resolved);
    }
    return slope;
}

// The most the clustered lights light the foam, in the full light of sun and sky.
const float FOAM_LIT = 0.75;

void main()
#ifdef LIGHTS_QUAD
    [[maximally_reconverges]]
#endif
{
#ifndef RICH
    // Uniform per draw: no surface seen from below.
    if (u.camPos.y < u.water.x) {
        discard;
    }
#endif
    bool wide = u.photometry.y > 0.5;
    vec3 P = inWorld;
#ifdef LIGHTS_QUAD
    bool hidden = false;
#endif
    if (edgeLook() != EDGE_LOOK_NONE) {
        // Hidden behind the shapes off the map.
        vec3 toP = P - u.camPos.xyz;
        float l = length(toP);
        float th;
        vec3 nn;
#ifdef LIGHTS_QUAD
        // A quad's pixels share their lights: one leaves at once only with
        // the other three, and at the end otherwise.
        hidden = edgeHit(u.camPos.xyz, toP / l, l - 0.5, th, nn) != EDGE_NONE;
        if (quadSum(vec3(hidden ? 0.0 : 1.0)).x == 0.0) discard;
#else
        if (edgeHit(u.camPos.xyz, toP / l, l - 0.5, th, nn) != EDGE_NONE) discard;
#endif
    }
    float t = u.water.w;
    vec3 toEye = u.camPos.xyz - P;
    float dist = length(toEye);
    vec3 E = toEye / dist;

    // The ground under the surface (bilinear corners, as the terrain mesh
    // converges to) and the water's depth there.
    float depth = u.water.x - sampleHeight(P.xz / u.map.w);
#ifdef WATER_MESH
    // The field at this pixel, not the triangle's interpolation of it: a
    // large triangle across the waterline would otherwise ride over sand
    // the waves leave dry.
    float waveWeight = waveDetail(dist / clamp(u.lod.y, 1.0, 800.0));
    depth += waterDisplacement(P.xz) * waveWeight;
#endif
#ifdef WATER_MESH
    // The prototype's soft waterline: the surface follows the ground
    // closely enough here that a few centimetres hide the seam.
    float waterline = smoothstep(0.0, 0.12, depth);
#else
    float waterline = smoothstep(0.0, 0.5, depth);
#endif

#ifdef WATER_MESH
    // The prototype's surface (ocean_waves.glsl, ocean.frag): the swell and
    // the patch's waves, wind ripples, the churned water's facets.
    Ocean ocean = oceanSurface(P, t, depth, waveWeight);
    vec3 N = ocean.N;
    float rough = ocean.rough;
#else
    float pix = max(length(dFdx(P.xz)), length(dFdy(P.xz)));
    float lost;
    vec2 slope = waveSlope(P.xz, t, pix, lost);
    // Calmer in the shallows (the waves feel the bottom).
    slope *= mix(0.35, 1.0, smoothstep(0.0, 4.0, depth));
    vec3 N = normalize(vec3(-slope.x, 1.0, -slope.y));
    float rough = clamp(sqrt(lost) * 4.0, 0.0, 1.0);
#endif
    // A narrow lobe on smooth water, wider where the unresolved waves make
    // the surface rough (the old Phong exponents 900..60 at the same lobe
    // widths).
    float roughness = mix(0.22, 0.43, rough);

    // Fresnel: Schlick with F0 0.06, raised from water's 0.02 so the
    // ripples still read from straight above (0 A.D. and RA3 floor theirs).
    float cosE = max(dot(E, N), 0.0);
    float f = clamp(1.0 - cosE, 0.0, 1.0);
    float f2 = f * f;
    float fresnel = 0.06 + 0.94 * (f2 * f2 * f);

    vec3 R = reflect(-E, N);
    vec3 L = normalize(u.sun.xyz);
    // Direct sun already contributes through GGX below.
    vec3 sky = daylight(R, L, u.fog.rgb, u.photometry, false);
    // The clouds in it, blurred: waves far smaller than a cloud tilt each
    // pixel its own way, and a sharp look-up would tear into streaks.
    vec3 calm = reflect(-E, normalize(mix(vec3(0.0, 1.0, 0.0), N, 0.2)));
    vec4 cloud = cloudsFlat(u.clouds, u.cloudMap, P, calm, u.fog.rgb, u.photometry, 3.5 + 1.5 * rough);
    vec3 reflection = sky * cloud.a + cloud.rgb;
#ifdef REFLECT
    // Points on the water plane project to the same UV in both views.
    vec4 clip = u.viewProj * vec4(P, 1.0);
    vec2 shift = 0.025 * N.xz;
#ifdef WATER_MESH
    // Churned water breaks the reflection into fragments.
    shift += ocean.ripples * 0.035 + ocean.churnN * 0.03;
#endif
    // Bounded: the units' mirror cull keeps only what this can reach.
    vec2 uv = clip.xy / clip.w * 0.5 + 0.5 + clamp(shift, -REFLECT_SHIFT, REFLECT_SHIFT);
    // Ripples finer than a pixel send neighbours to places far apart in the
    // mirror: each then shows what lies between, from the blurred levels
    // (mirror_mips.comp), and not a speck of its own.
    vec4 planar = texture(AE_S2D(12, 7), clamp(uv, vec2(0.0), vec2(1.0)));
    // The clear alpha is zero, so open sky keeps the analytic hemisphere.
    reflection = reflection * (1.0 - planar.a) + planar.rgb / max(u.photometry.x, 1e-6);
#endif
    // The glints: the sun's and the clustered lights', through the shared
    // GGX lobe (specular only: the water's diffuse is the foam).
    vec3 tint;
    float units = unitSunMaskAt(P, depth, tint);
    vec3 sunE = aeUnitTint(AE_SUN_TINT, wide) * u.photometry.z * min(sunAt(P.xz, P.y), units) * tint;
    SurfaceBRDF s = SurfaceBRDF(vec3(0.0), vec3(0.06), max(roughness, 0.04), 0.0, 1.0);
    // `brdfSpecular` is before the receiver cosine; the lights below apply
    // theirs in `lightsSpecularDiffuse`.
    vec3 spec = brdfSpecular(s, N, E, L) * (max(dot(N, L), 0.0) * sunE);
    // What they light the foam and the bubbles with, asked for where there are any.
    vec3 lit = vec3(0.0);
#ifdef WATER_MESH
    bool white = ocean.foam > 0.0 || ocean.cloud > 0.0;
#else
    const bool white = true;
#endif
    if (lightsOn()) {
#ifdef LIGHTS_QUAD
        spec += lightsSpecularDiffuseQuad(lightClusterFrag(gl_FragCoord), P, N, E, s, white, lit);
#else
        spec += lightsSpecularDiffuse(lightClusterFrag(gl_FragCoord), P, N, E, s, white, lit);
#endif
    }
    vec3 glint = spec * WATER_SPECULAR_GAIN;
#ifdef WATER_MESH
    glint *= 1.0 - 0.9 * ocean.dull;
#endif
#ifdef REFRACT
    // Over a unit under the water the surface's own light thins, for it to
    // be seen (the copy's alpha is 2 there, deepWater.w how much stays).
    vec2 pixel = gl_FragCoord.xy / vec2(textureSize(AE_S2D(13, 1), 0));
    vec4 center = texture(AE_S2D(13, 1), pixel);
    float stays = mix(1.0, u.deepWater.w, clamp(center.a - 1.0, 0.0, 1.0));
    glint *= stays;
#else
    const float stays = 1.0;
#endif
    // The bloom's light sources on the water: only the crisp glints (RA3's
    // `glint * (1 - soft)`). Unresolved waves widen the lobe into a sheen:
    // many glints averaged over a pixel are not points of light, and
    // blooming that sheen lit a whole sun path as one white blob from afar.
    // Foam, the waterline fade and the fog take the glints, as RA3 takes
    // them; the bloom shader clamps what is left.
    vec3 surfaceGlow = glint * (1.0 - rough);

#ifdef WATER_MESH
    // Keep the teal sheen and the refracted bed at overhead RTS angles.
    // At grazing angles the reflected sky (or a mirrored surface) replaces
    // transmission. Use the same weight for premultiplied RGB and alpha,
    // so the depth tint cannot shine through a near-perfect reflection.
    // The sheen grows with the angle, from a fifth overhead to twice the
    // sky's tint along the water.
    float sheenWeight = 0.2 + 0.9 * f * (1.0 + f);
    const vec3 ENV_COLOR = vec3(0.15, 0.24, 0.24);
    float skyLuminance = dot(sky, wide ? AE_LUMA_2020 : AE_LUMA_709);
    float shade = min(sunAt(P.xz, P.y), units);
    vec3 sheen = skyLuminance * aeToWorking(ENV_COLOR, wide) * (sheenWeight * shade * stays);
#ifdef REFLECT
    sheen += planar.rgb / max(u.photometry.x, 1e-6) * (0.3 * min(sheenWeight, 1.0));
#endif
    // As the camera crosses the waves, the volume takes over. Fade the
    // sky contribution before back-facing facets clamp cosE to zero.
    float alpha = f2 * f2 * f * smoothstep(0.0, 2.0, u.camPos.y - u.water.x);
    vec3 rgb = mix(sheen, reflection, alpha) + glint;
#else
    // Premultiplied: alpha is how much of what lies under the surface it
    // hides; the glints are added light.
    vec3 rgb = reflection * fresnel + glint;
    float alpha = fresnel;
#endif

#ifdef WATER_MESH
    // The shore's breakers, the simulated waves breaking in the shallows,
    // an impact's whitewater.
    float foam = ocean.foam;
#else
    // Shore foam: crests running in through the last metre and a half, and
    // a line along the waterline, laid on by a drifting noise.
    float run = fract(depth * 0.45 - t * 0.09 + valueNoise(P.xz * 0.02) * 0.6);
    float crest = smoothstep(0.82, 1.0, run) * (1.0 - smoothstep(0.4, 1.6, depth));
    float edge = 1.0 - smoothstep(0.05, 0.45, depth);
    float texture_ = valueNoise(P.xz * 0.45 + vec2(t * 0.05, -t * 0.03)) * 0.6 + valueNoise(P.xz * 1.1 + vec2(-t * 0.07, t * 0.04) + 7.1) * 0.4;
    float foam = clamp((crest * 0.8 + edge * 0.75) * smoothstep(0.3, 0.7, texture_ + 0.2 * edge), 0.0, 0.9);
#endif
    vec3 skyR = aeUnitTint(AE_SKY_TINT, wide) * (u.photometry.w / AE_PI);
    vec3 foamTint = aeToWorking(vec3(0.86, 0.90, 0.90), wide);
#ifdef WATER_MESH
    // Foam is a rough heap of bubbles: it follows the water's slope only
    // loosely (a blast cavity's steep sides would otherwise turn it dark).
    vec3 foamN = normalize(mix(N, vec3(0.0, 1.0, 0.0), 0.6));
    vec3 foamColor = foamTint * (sunE * max(dot(foamN, L), 0.0) * 0.65 / AE_PI + skyR * 0.7);
#else
    vec3 foamColor = foamTint * (sunE * max(L.y, 0.0) * 0.65 / AE_PI + skyR * 0.7);
#endif
    // The clustered lights on the foam (their glints on the water come
    // with the speculars).
    if (lightsOn()) {
        // (A blast's light is a metre over its own foam: many at once would burn the
        // foam out to a white plate, so it takes no more than FOAM_LIT days of them.)
        float most = FOAM_LIT * (u.photometry.z + u.photometry.w) + 1e-3;
        foamColor += foamTint * lit / (1.0 + max(lit.r, max(lit.g, lit.b)) / most) / AE_PI;
    }
#ifdef WATER_MESH
    // The bubbles under a blast's or a wake's foam: the water's own colour,
    // lighter, on the facets turned to the sun most.
    float facing = clamp(dot(N, L) * 0.5 + 0.5, 0.0, 1.0);
    float bubbly = 0.42 * ocean.cloud * (0.75 + 0.25 * facing);
#ifdef REFRACT
    vec3 shallow = u.shallowWater.rgb / max(max(u.shallowWater.r, u.shallowWater.g), max(u.shallowWater.b, 1e-3));
#else
    // (No map's colour in this tier: the default's, params.rs.)
    vec3 shallow = aeToWorking(vec3(0.38, 0.9, 1.0), wide);
#endif
    rgb = rgb * (1.0 - bubbly) + foamColor * shallow * (0.6 * bubbly);
    alpha = alpha * (1.0 - bubbly) + bubbly;
#endif
    rgb = rgb * (1.0 - foam) + foamColor * foam;
    alpha = alpha * (1.0 - foam) + foam;

    // The soft waterline: nothing where the ground reaches the surface.
    rgb *= waterline;
    alpha *= waterline;
    surfaceGlow *= (1.0 - foam) * waterline;

    // Distance fog over the surface's share (what lies under it is fogged
    // already): the blend then gives mix(surface over ground, fog, f).
    float fogged = fogAmount(dist);
    rgb = mix(rgb, u.fog.rgb * alpha, fogged);
    surfaceGlow *= 1.0 - fogged;
    // After the distance fog: applyVision says why.
    if ((u.cfg.z & FLAG_VISION) != 0u) {
        rgb = applyVision(rgb, P, alpha);
        surfaceGlow = dimVision(surfaceGlow, P.xz);
    }
#ifdef REFRACT
    // The copy carries a water mask. Require a completely wet filtering
    // footprint and reject colour jumps across foreground silhouettes.
    vec2 offset = refractionOffset(N.xz, depth);
    vec2 wetUv = clamp(pixel + offset, vec2(0.0), vec2(1.0));
    vec4 bent = texture(AE_S2D(13, 1), wetUv);
    float guard = refractionGuard(center, bent);
    if (center.a >= 0.999) {
        float transmission = (1.0 - alpha / max(waterline, 1e-6)) * waterline;
        rgb += mix(center.rgb, bent.rgb, guard) * transmission / max(u.photometry.x, 1e-6);
        alpha = waterline;
    }
#endif
    // Stored exposed, like the rest of the scene.
    outColor = vec4(rgb * edgeDim(P.xz) * u.photometry.x, alpha);
    // The water replaces the glow under it: its glints are its own light.
    outGlow = vec4(surfaceGlow * u.photometry.x, 1.0);
#ifdef RICH
    vec2 surfaceUv = gl_FragCoord.xy / vec2(textureSize(AE_S2D(13, 0), 0));
    vec3 nearPoint = waterWorldAt(surfaceUv, 1.0);
    float underside = waterEntry(nearPoint);
    // Water to air: rays more than 48.6 degrees from the normal
    // reflect into the water. Soften the critical angle over a pixel.
    float cosIn = clamp(dot(-E, N), 0.0, 1.0);
    float rim = max(2.0 * fwidth(cosIn), 0.10);
    if (underside > 0.0) {
        const float eta = 1.333;
        float cosCritical = sqrt(1.0 - 1.0 / (eta * eta));
        float cosOut = sqrt(max(1.0 - eta * eta * (1.0 - cosIn * cosIn), 0.0));
        float rs = (eta * cosIn - cosOut) / max(eta * cosIn + cosOut, 1e-6);
        float rp = (cosIn - eta * cosOut) / max(cosIn + eta * cosOut, 1e-6);
        float fresnel = 0.5 * (rs * rs + rp * rp);
        float window = smoothstep(cosCritical, cosCritical + rim, cosIn);
        vec2 offset = N.xz * 0.06 + (surfaceUv - 0.5) * 0.12;
        vec4 wet = texture(AE_S2D(13, 1), clamp(surfaceUv + offset, vec2(0.0), vec2(1.0)));
        // Beyond the window the surface mirrors the water below. Keep that
        // mirror lighter than a look down, so the surface still reads as up.
        vec3 reflected = volumeLight(mix(u.deepWater.rgb, u.shallowWater.rgb, 0.6), P.xz);
        reflected = mix(reflected, wet.rgb, smoothstep(0.95, 1.0, wet.a));
        vec3 transmitted = volumeLight(u.shallowWater.rgb * (1.25 + 0.9 * cosIn), P.xz);
        vec3 below = mix(reflected, transmitted, window * (1.0 - fresnel));
        outColor = mix(outColor, vec4(below * waterline, waterline), underside);
        outGlow.rgb *= 1.0 - underside;
    }
    // A surface cut by the near plane fades before the rasterizer clips it.
    float coverage = mix(1.0, smoothstep(0.0, 1.0, length(P - nearPoint)), underside);
    outColor *= coverage;
    outGlow.rgb *= coverage;
#endif
#ifdef REFRACT
    // The surface's own edge at the map's, smoothed over a pixel: the pass
    // has one sample a pixel. Over wet ground it fades into the refraction
    // image, which the water's side (water_wall.frag) goes on with, and not
    // into what is drawn there: that is bare bed where the side is less than
    // a pixel wide. Elsewhere the sky is behind it.
    vec2 inside = min(P.xz, u.map.xy * u.map.w - P.xz);
    vec2 across = vec2(length(vec2(dFdx(P.x), dFdy(P.x))), length(vec2(dFdx(P.z), dFdy(P.z))));
    vec2 rimCover = clamp(inside / max(across, vec2(1e-6)), vec2(0.0), vec2(1.0));
    float rimShare = min(rimCover.x, rimCover.y);
    outColor *= rimShare;
    outGlow.rgb *= rimShare;
    if (center.a >= 0.999) outColor += vec4(center.rgb, 1.0) * ((1.0 - rimShare) * waterline);
#endif
#ifdef LIGHTS_QUAD
    if (hidden) discard;
#endif
}
