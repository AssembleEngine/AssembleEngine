#version 460
#ifdef RESOLVE
#pragma shader_stage(compute)
#endif
// Flat-shaded unit faces, lit like the terrain (sun + sky), with its fog.
#include "units_common.glsl"
#include "photometry.glsl"
#define AE_LIGHT_BASE 4
#include "lights.glsl"

#ifdef RESOLVE
// The shading from the depth prepass's visibility buffer (visibility.glsl,
// image 13), in compute (visibility_shade.glsl: an invocation per pixel
// whose surface is a dart). The row and the face give the face's corners;
// the pixel's place on it comes from its barycentrics
// (visibility_resolve.glsl).
#include "units_dart.glsl"
#include "visibility.glsl"
#include "visibility_resolve.glsl"
#include "units_shade.glsl"
vec3 inNormal, inColor, inWorld;
vec4 surfaceFragCoord;
#ifdef SUB
float inSceneAlpha;
#endif
#else
layout(location = 0) flat in vec3 inNormal;
layout(location = 1) flat in vec3 inColor;
layout(location = 2) in vec3 inWorld;

#ifdef SUB
layout(location = 3) flat in float inSceneAlpha;
#endif
#define surfaceFragCoord gl_FragCoord
layout(location = 0) out vec4 outColor;
#ifndef MIRROR
layout(location = 1) out vec4 outGlow;
#endif
#endif

void main() {
#ifdef RESOLVE
    uvec2 vis = texelFetch(resolveVisibility, shadePixel, 0).xy;
    uint row = vis.x & ~VIS_KIND;
    Unit unit = placedUnit(row);
    vec3 a, b, c;
    inNormal = dartFace(unit, vis.y / 3u, a, b, c);
    inColor = dartColor(unit, row);
    vec2 size = vec2(textureSize(resolveVisibility, 0));
    Barycentrics bc = barycentrics(u.viewProj * vec4(a, 1.0), u.viewProj * vec4(b, 1.0), u.viewProj * vec4(c, 1.0),
                                   pixelNdc(shadeXY, size), size);
    inWorld = bc.l.x * a + bc.l.y * b + bc.l.z * c;
    surfaceFragCoord = fragCoordAt(u.viewProj, inWorld, shadeXY);
#ifdef SUB
    inSceneAlpha = attrf(ATTR_WATER, row) > 0.0 ? 0.5 : 1.0;
#endif
#endif
    vec3 n = normalize(inNormal);
    vec3 v = normalize(UNIT_VIEW_POS - inWorld);
    bool wide = u.photometry.y > 0.5;
    vec3 tint;
    float units = unitSunAt(inWorld, n, tint);
    // Illuminance (lux) before the receiver cosine; the particles' tint
    // multiplies the sunlight they colour.
    vec3 sunE = aeUnitTint(AE_SUN_TINT, wide) * (u.photometry.z * min(sunAt(inWorld), units)) * tint;
    vec3 skyR = aeUnitTint(AE_SKY_TINT, wide) * (u.photometry.w / AE_PI);
    // The darts are flat-shaded blocks: a rough dielectric with a slight
    // sheen, so they sit with the terrain rather than looking like metal.
    SurfaceBRDF s = SurfaceBRDF(inColor, vec3(0.04), 0.7, 0.0);
    vec3 color = brdfLight(s, n, v, normalize(u.sun.xyz), sunE);
    color += brdfSky(s, n, v) * skyR;
#ifndef MIRROR
    if (lightsOn()) {
        color += lightsSurface(lightClusterFrag(surfaceFragCoord), inWorld, n, v, s);
    }
#endif
    float dist = distance(inWorld, UNIT_VIEW_POS);
    float fog = 1.0 - exp(-pow(dist * u.fog.w, 1.5));
    // Fog is physical radiance; exposure applies after the mix.
    outColor = vec4(mix(color, u.fog.rgb, fog) * u.photometry.x, 1.0);
#ifdef SUB
    outColor.a = inSceneAlpha;
#endif
    // A dart is no light source.
#ifndef MIRROR
    outGlow = vec4(0.0);
#endif
}

#ifdef RESOLVE
#undef main
void main() {
    if (!shadeBegin(VIS_DART >> 30u)) {
        return;
    }
    resolveMain();
    shadeEnd(outColor, outGlow);
}
#endif
