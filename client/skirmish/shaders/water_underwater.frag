#version 460
#define GRAPHICS
#define UNDERWATER
#include "terrain_common.glsl"
#include "photometry.glsl"
#include "terrain_shading.glsl"
#include "visibility.glsl"

#ifdef WATER_MESH
#define WAVE_SAMPLE 15
#include "water_patch.glsl"
#endif

layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 outColor;

vec3 worldAt(ivec2 pixel, ivec2 size, float depth) {
    vec2 ndc = (vec2(pixel) + 0.5) / vec2(size) * 2.0 - 1.0;
    vec4 world = u.inverseViewProj * vec4(ndc, depth, 1.0);
    return world.xyz / world.w;
}

// Sunlight reaching the opaque pixel past the units, `tint` past the
// particles: the sun mask's (sun_mask.comp, its blur), images 7 and 8 in
// place of the shadow map and the coloured shadows, as the terrain's
// shading reads it (terrain.frag). The mask was looked up at this depth
// pixel's receiver, the ground the caustic lights.
float unitSunMaskAt(ivec2 pixel, out vec3 tint) {
    tint = vec3(1.0);
    if (!UNIT_SHADOWS || u.unitShadowScale[0].w < 0.5) return 1.0;
    if (u.unitShadowAxes[0].w > 0.5) {
        tint = texelFetch(sampler2D(ae_images[AE_IMAGE(8)], ae_samplers[AE_SAMPLER(0)]), pixel, 0).rgb;
    }
    return uintBitsToFloat(texelFetch(usampler2D(ae_images_uint[AE_IMAGE(7)], ae_samplers[AE_SAMPLER(0)]), pixel,
                                      0).x);
}

vec4 transmissionAt(float depth) {
    float metres = clamp(depth, 0.0, 128.0);
    int lo = min(int(metres), 127);
    return mix(u.waterTransmission[lo], u.waterTransmission[lo + 1], metres - float(lo));
}

void main() {
    ivec2 size = textureSize(AE_S2D(13, 0), 0);
    ivec2 pixel = min(ivec2(uv * vec2(size)), size - 1);
    float z = texelFetch(AE_S2D(13, 0), pixel, 0).r;
    // The reverse-Z clear value is the sky. A ray blocked on land
    // likewise contributes no samples to the refraction image.
    if (z <= 0.0) {
        outColor = vec4(0.0);
        return;
    }
    vec3 world = worldAt(pixel, size, z);
    // The ground's depth comes from the heightfield. Its mesh may be metres
    // off in a distant view, and the sea's colour would shift with the zoom.
    uvec2 vis = texelFetch(AE_US2D(9, 0), pixel, 0).xy;
    if (visKind(vis) == VIS_KIND_TERRAIN) world.y = sampleHeight(world.xz / u.map.w);
    float depth = u.water.x - world.y;
#ifdef WATER_MESH
    // The displacement stays within WAVE_BOUND (water_blur clamps the
    // patch): ground that high is dry whatever the waves, so its wave
    // sample is skipped.
    if (depth <= -WAVE_BOUND) {
        outColor = vec4(0.0);
        return;
    }
    float footprint = distance(world, u.camPos.xyz) / clamp(u.lod.y, 1.0, 800.0);
    depth += waterDisplacement(world.xz) * waveDetail(footprint);
#endif
    if (depth <= 0.0) {
        outColor = vec4(0.0);
        return;
    }

    vec4 scene = texelFetch(AE_S2D(12, 0), pixel, 0);
    bool sub = scene.a == 0.5;
    float path = sub ? min(depth * u.subWater.x, u.subWater.z) : depth;
    vec4 t = transmissionAt(path);
    vec3 keep = sub ? max(t.rgb, vec3(u.subWater.y)) : t.rgb;
    bool wide = u.photometry.y > 0.5;
    vec3 water = aeToWorking(mix(u.shallowWater.rgb, u.deepWater.rgb, t.a), wide);
    // The scene under the water is fogged already (terrain.frag, before its
    // vision); the light the water scatters toward the eye fogs the same
    // way, or from afar the sea would keep its colour through a haze that
    // greys the land.
    water = mix(water, u.fog.rgb, fogAmount(distance(world, u.camPos.xyz)));
    if ((u.cfg.z & FLAG_VISION) != 0u) {
        water = applyVision(water, world, 1.0);
    }
    vec3 color = scene.rgb * keep + water * (1.0 - keep) * u.photometry.x;

    if (u.shallowWater.w > 0.0) {
        // Project the pixel footprint onto the water. Ramp out over
        // several zoom stops so an entire shelf never switches at once.
        vec3 ray = world - u.camPos.xyz;
        float range = length(ray);
        float stretch = inversesqrt(max(abs(ray.y) / range, 0.08));
        float tilePixel = range * stretch * u.shallowWater.w / max(u.lod.y, 1.0);
        float resolved = 1.0 - smoothstep(0.0, 0.040, tilePixel);
        float settle = smoothstep(0.0, 0.5, depth);
        float absorb = exp(-depth * 0.18);
        // Where a factor is 0 the caustic adds nothing, so the web and the
        // shadow lookups (the hills' and the units') are skipped: zoomed out,
        // the web is finer than a pixel over the whole view.
        if (resolved != 0.0 && settle != 0.0 && absorb != 0.0) {
            vec3 shadowTint;
            float shadow = min(sunAt(world.xz, world.y), unitSunMaskAt(pixel, shadowTint));
            float time = u.water.w;
            vec2 surface = world.xz + depth * u.sun.xz / max(u.sun.y, 0.08);
            // Independent orientations and a long-wave bend keep the
            // repeating tile from lining up in rows. Sampler 2 wraps and
            // interpolates mips, including across the tile boundary.
            vec2 p = surface * u.shallowWater.w;
            vec2 bend = sin(mat2(1.17, -0.71, 0.83, 1.43) * p + time * vec2(0.24, -0.17));
            vec2 q = mat2(0.8, 0.6, -0.6, 0.8) * p + 0.16 * bend + time * vec2(0.031, -0.023);
            vec2 q2 = mat2(1.26, -0.54, 0.54, 1.26) * p - 0.21 * bend.yx + time * vec2(-0.019, 0.037);
            float lod = log2(max(tilePixel * float(textureSize(AE_S2D(14, 2), 0).x), 1e-4));
            float web = 0.5 * (textureLod(AE_S2D(14, 2), q, lod).r
                             + textureLod(AE_S2D(14, 2), q2, lod + 0.45).r);
            float caustic = web * settle * absorb * shadow * resolved;
            color += scene.rgb * shadowTint * caustic * 0.5;
        }
    }

    if (sub && u.subWater.w > 0.5) {
        float edge = 0.0;
        for (int axis = 0; axis < 2; ++axis) {
            ivec2 d = axis == 0 ? ivec2(1, 0) : ivec2(0, 1);
            for (int step = -1; step <= 1; step += 2) {
                ivec2 at = clamp(pixel + step * d, ivec2(0), size - 1);
                edge += float(texelFetch(AE_S2D(12, 0), at, 0).a != 0.5);
            }
        }
        color += water * u.photometry.x * smoothstep(0.0, 3.0, edge) * 0.45;
    }
    outColor = vec4(color, 1.0);
}
