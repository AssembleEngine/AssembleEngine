#version 460
// The water's side at the map's edge (water_wall.vert). The surface and the
// ground both end there, so a ray from outside the map can pass under the
// surface's edge and meet the bed, which nothing would tint: the refraction
// tiers leave the bed's tint to what draws over it. The wall shows what the
// surface shows there without its reflection: the refraction image, and the
// water's own colour where a ray meets no ground.
//
// Drawn before the surface and without depth, so the surface covers what
// reaches above its edge.
#define GRAPHICS
#define UNDERWATER
#include "terrain_common.glsl"
#include "photometry.glsl"
#include "terrain_shading.glsl"
#include "map_edge.glsl"
#ifdef WATER_MESH
#define WAVE_SAMPLE 14
#include "water_patch.glsl"
#endif
#include "water_volume.glsl"

// The bed's reflectance where none is drawn: between the sand and the
// darker beds.
const vec3 BED = vec3(0.15, 0.13, 0.09);

layout(location = 0) in vec3 inWorld;
layout(location = 1) flat in vec2 inOutward;
layout(location = 0) out vec4 outColor;
layout(location = 1) out vec4 outGlow;

// The share of a pixel inside an edge, `f` the signed distance to it in any
// unit (positive inside).
float edgeCoverage(float f) {
    return clamp(f / max(length(vec2(dFdx(f), dFdy(f))), 1e-6) + 0.5, 0.0, 1.0);
}

// The water over the bed as if it went on at this depth: the side's colour
// where no wet ground is behind it, so it meets the water beside it.
vec3 waterOverBed(vec2 xz, float depth, float dist) {
    float metres = clamp(depth, 0.0, 128.0);
    int lo = min(int(metres), 127);
    vec4 t = mix(u.waterTransmission[lo], u.waterTransmission[lo + 1], metres - float(lo));
    bool wide = u.photometry.y > 0.5;
    vec3 light = aeUnitTint(AE_SUN_TINT, wide) * (u.photometry.z * max(normalize(u.sun.xyz).y, 0.0))
               + aeUnitTint(AE_SKY_TINT, wide) * u.photometry.w;
    vec3 ground = aeToWorking(BED, wide) * light / AE_PI;
    vec3 color = ground * t.rgb
               + aeToWorking(mix(u.shallowWater.rgb, u.deepWater.rgb, t.a), wide) * (1.0 - t.rgb);
    color = mix(color, u.fog.rgb, fogAmount(dist));
    if ((u.cfg.z & FLAG_VISION) != 0u) color = dimVision(color, xz);
    return color * u.photometry.x;
}

void main() {
    vec3 P = inWorld;
    float surface = waterHeight(P.xz);
    float bed = sampleHeight(P.xz / u.map.w);
    float depth = surface - bed;
    // Metres up the wall a pixel.
    float pixel = max(length(vec2(dFdx(P.y), dFdy(P.y))), 1e-6);

    // The pass has one sample a pixel and comes after the MSAA resolve, so
    // the wall smooths its own edges. The bottom runs a little past the
    // bed's edge: it covers the ground mesh's own edge (off `bed` by up to
    // the LOD's error, `u.lod.x` pixels; its pixels hold bare bed averaged
    // with the sky) and fades out over the sky alone. Less where the water
    // is shallower than that, so the side still closes at the shore.
    float reach = clamp(u.lod.x, 1.0, 4.0) + 1.0;
    // No more pixels straight down than across the edge: a side seen almost
    // edge-on would hang below the map's corner.
    vec3 ray = P - u.camPos.xyz;
    float down = dot(ray, ray) / max(length(ray.xz) * u.lod.y, 1e-6);
    float below = min(reach * min(pixel, down), depth);
    float bottom = edgeCoverage(P.y - bed + below);
    // Into the water from outside the map, the wall runs past the surface's
    // edge, which draws over it. On the far side it ends a pixel short, or
    // it would line the surface's rim against the sky.
    bool enters = dot(P.xz - u.camPos.xz, inOutward) < 0.0;
    // The outside continues past the far sides.
    if (!enters && edgeHidesFarWall()) discard;
    if (edgeLook() != EDGE_LOOK_NONE) {
        // Hidden behind the shapes off the map.
        float l = length(ray);
        float th;
        vec3 nn;
        if (edgeHit(u.camPos.xyz, ray / l, l - 0.5, th, nn) != EDGE_NONE) discard;
    }
    float top = edgeCoverage(surface + (enters ? 2.0 : -1.0) * pixel - P.y);

    // No water over the ground here.
    if (depth <= 0.0) discard;

    ivec2 at = ivec2(gl_FragCoord.xy);
    vec4 wet = texelFetch(AE_S2D(13, 0), at, 0);
    float coverage;
    if (wet.a >= 0.999) {
        // Wet ground behind: never bare, however far the meshes are off the
        // heights. The surface is drawn over what reaches above its edge.
        coverage = 1.0;
    } else {
        coverage = bottom * top;
        if (coverage <= 0.0) discard;
    }
    if (P.y < bed + 1.5 * pixel) {
        // At the ground's edge the image is missing or mixed with the sky:
        // the wet ground just above instead (the camera does not roll, so
        // up the wall is up the screen).
        vec4 above = texelFetch(AE_S2D(13, 0), max(at - ivec2(0, int(reach) + 2), ivec2(0)), 0);
        if (above.a >= 0.999) wet = above;
    }
    vec3 color = wet.a >= 0.999 ? wet.rgb : waterOverBed(P.xz, depth, distance(P, u.camPos.xyz));
    outColor = vec4(color, 1.0) * coverage;
    outGlow = vec4(0.0, 0.0, 0.0, 1.0);
}
