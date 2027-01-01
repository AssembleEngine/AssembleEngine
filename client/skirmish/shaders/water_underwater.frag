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

#ifndef SILT_THICK
#define SILT_THICK 4.0
#endif
#ifndef FOCUS
#define FOCUS 1.5
#endif
#ifndef SILT_COLOR
#define SILT_COLOR vec3(0.36, 0.23, 0.12)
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

#ifdef WATER_MESH
// The silt that what walks the bed or goes off on it has stirred up
// (`water.churn`'s fourth channel): how much of the bed at `world` it hides.
// It is thick by the bed and clears a few metres up, and drifts apart in
// clumps that turn over as they settle.
// The waves' patch has it about the camera's target, and past that the far patch, of
// coarser texels (words z and w: its origin). `footprint`: metres a pixel.
const float SILT_TALL = 2.6;
float siltIn(uint image, vec2 at) {
    return textureLod(sampler2D(ae_images[image], ae_samplers[AE_SAMPLER(1)]), at, 0.0).a;
}
// A clump finer than a pixel is its mean.
float clump(vec2 p, float freq, float footprint) {
    float shows = 1.0 - smoothstep(0.35, 0.9, freq * footprint);
    return shows > 0.0 ? mix(0.5, valueNoise(p), shows) : 0.5;
}
float siltAt(vec3 world, float footprint) {
    vec2 far = (world.xz - uintBitsToFloat(ae.words.zw)) / FAR_SPAN;
    float nearly = patchWeight(patchUV(world.xz)), weight = max(nearly, patchWeight(far));
    if (weight <= 0.0) return 0.0;
    float t = u.water.w;
    vec2 p = world.xz;
    vec2 bend = vec2(valueNoise(p * 0.21 + vec2(0.0, 0.13 * t)), valueNoise(p * 0.21 + vec2(31.7, -0.11 * t))) - 0.5;
    float silt = 0.0;
    if (nearly > 0.0) silt += nearly * siltIn(ae.words.x, patchUV(p + 2.2 * bend));
    if (nearly < 1.0) silt += (1.0 - nearly) * siltIn(ae.words.y - 1u, far + 2.2 * bend / FAR_SPAN);
    if (silt <= 0.002) return 0.0;
    float clumps = 0.55 * clump(p * 0.42 + 1.7 * bend + 0.05 * t, 0.42, footprint)
        + 0.3 * clump(p * 1.1 - 2.3 * bend - 0.08 * t, 1.1, footprint) + 0.15 * clump(p * 2.7 + 3.0 * bend, 2.7, footprint);
    float up = max(world.y - sampleHeight(world.xz / u.map.w), 0.0);
    float thick = silt * mix(0.35, 1.75, clumps) * exp(-pow(up / SILT_TALL, 2.0));
    return (1.0 - exp(-SILT_THICK * thick)) * weight;
}
#endif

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
    // An eye under the water sees a unit through what is between them, and
    // not through the water over it (water_volume.frag).
    if (sub && u.camPos.y < u.water.x) path = 0.0;
    vec4 t = transmissionAt(path);
    // The light that reaches what drifts in the water (a torpedo) was dimmed on
    // its way down too, as its bubbles' is (particles_underwater.frag). The
    // bed's tint has that in it, and so has what lies on it. (t.a is of the
    // mean absorption: src/params.rs.)
    uint row = visObject(vis);
    if (visKind(vis) == VIS_KIND_MODEL && row >= u.shotRows.x && row < u.shotRows.y && u.camPos.y >= u.water.x) {
        t.rgb *= pow(1.0 - t.a, 1.0 / 0.3);
    }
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
    vec3 bed = scene.rgb;
    float clear = 1.0;
#ifdef WATER_MESH
    // Under the water's own colour: the silt is by the bed.
    float silt = ae.words.y != 0u ? siltAt(world, footprint) : 0.0;
    if (silt > 0.0) {
        // (The units' shadows lie on it as on the bed close under it.)
        vec3 tint;
        float mask = unitSunMaskAt(pixel, tint);
        vec3 light = AE_SUN_TINT * tint * (u.photometry.z * max(normalize(u.sun.xyz).y, 0.0) * min(sunAt(world.xz, u.water.x), mask)) / AE_PI
            + AE_SKY_TINT * (u.photometry.w / AE_PI);
        vec3 mud = aeToWorking(SILT_COLOR, wide) * light;
        // Of the bed's own colour, where it shows.
        if (visKind(vis) == VIS_KIND_TERRAIN) {
            vec3 lit = scene.rgb / max(u.photometry.x, 1e-6);
            float same = dot(mud, vec3(0.333)) / max(dot(lit, vec3(0.333)), 1e-6);
            mud = mix(mud, lit * same, 0.45);
        }
        mud = mix(mud, u.fog.rgb, fogAmount(distance(world, u.camPos.xyz)));
        if ((u.cfg.z & FLAG_VISION) != 0u) mud = applyVision(mud, world, 1.0);
        bed = mix(bed, mud * u.photometry.x, silt);
        clear = 1.0 - silt;
    }
#endif
    vec3 color = bed * keep + water * (1.0 - keep) * u.photometry.x;

#ifdef WATER_MESH
    // The waves' crests gather the sun's light on the bed and their troughs
    // spread it (what shows a wake or a ring from above, over clear shallows).
    float waveWeight = patchWeight(patchUV(world.xz)) * waveDetail(footprint);
    if (waveWeight > 0.0) {
        float across = 1.5 * patchSpan() / 1024.0;
        vec2 above = world.xz + depth * u.sun.xz / max(u.sun.y, 0.3);
        float bent = (waterWave(above + vec2(across, 0.0)).x - waterWave(above - vec2(across, 0.0)).x
            + waterWave(above + vec2(0.0, across)).y - waterWave(above - vec2(0.0, across)).y) / (2.0 * across);
        // (Light bends a quarter of the slope; past the focus it spreads.)
        float gather = clamp(-bent * 0.25 * min(depth, 6.0), -0.6, 1.2);
        color += bed * keep * gather * FOCUS * waveWeight * smoothstep(0.0, 0.4, depth);
    }
#endif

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
            float caustic = web * settle * absorb * shadow * resolved * clear;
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
    // (The surface thins over a unit: water.frag.)
    outColor = vec4(color, sub ? 2.0 : 1.0);
}
