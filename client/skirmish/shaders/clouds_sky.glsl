// The clouds as seen: marched for the sky's pixels (terrain.frag), and one
// flat lookup for the water's reflection of them (water.frag). After
// photometry.glsl and clouds.glsl.
#ifndef CLOUDS_SKY_GLSL
#define CLOUDS_SKY_GLSL

const float CLOUD_THICKNESS = 420.0;
// Extinction per metre in the thickest part.
const float CLOUD_EXTINCTION = 0.022;
// The billows outrun the clouds by this much, which turns them over (the
// product with the tiles' ratio is whole, so the wind's wrap is unseen).
const float CLOUD_DETAIL_DRIFT = 1.3;
// The layer is crossed in this many strides; where one meets a cloud the
// march goes back and takes it in short steps, each longer than the last:
// the surface is smooth, and the gaps and the depths cost little.
const float CLOUD_STRIDES = 26.0;
const float CLOUD_FIRST_STEP = 0.2;
const float CLOUD_STEP_GROWTH = 1.2;
const int CLOUD_MOST_STEPS = 64;
// The layer bends down to the horizon as if the world were this large in
// radius (m; an art size: the far clouds then end some 10 km off).
const float CLOUD_WORLD_RADIUS = 60000.0;

// Distance along a ray rising by `up` a metre to `rise` metres above it.
float cloudDistance(float up, float rise) {
    float b = CLOUD_WORLD_RADIUS * up, c = rise * (2.0 * CLOUD_WORLD_RADIUS + rise);
    return c / (b + sqrt(b * b + c));
}

// The share of the horizon's haze over a cloud `t` metres off, on a ray
// rising by `up` a metre: all of it at the horizon, where the layer ends.
float cloudHaze(float t, float up) {
    return 1.0 - exp(-pow(t / 8500.0, 1.6)) * smoothstep(0.0, 0.07, up);
}

// The clouds over the sky along `ray` from `eye`: premultiplied radiance
// (cd/m2) and the share of the sky behind that still shows; `sunThrough`,
// the share of the sun's disc (the haze over a far cloud is sky, but no
// disc shines through it). `pixel` is a
// pixel's angle, `dither` in 0..1 hides what shows of
// the steps.
vec4 cloudsAlong(vec4 clouds, uvec4 map, vec3 eye, vec3 ray, vec3 sun, vec3 horizon, vec4 photometry, float pixel,
                 float dither, out float sunThrough) {
    sunThrough = 1.0;
    float below = clouds.z - eye.y;
    if (clouds.x <= 0.0 || ray.y <= 0.0 || below <= 0.0) {
        return vec4(0.0, 0.0, 0.0, 1.0);
    }
    bool wide = photometry.y > 0.5;
    float near = cloudDistance(ray.y, below);
    float far = min(cloudDistance(ray.y, below + CLOUD_THICKNESS), near + 4.0 * CLOUD_THICKNESS);
    float span = (far - near) / CLOUD_STRIDES;
    // The base is seen at a slant: the footprint is the long side's half.
    float footprint = near * pixel / max(sqrt(ray.y), 0.1);
    float lod = max(log2(footprint * 512.0 / CLOUD_TILE), 0.0);
    float detailLod = max(log2(footprint * 512.0 / CLOUD_DETAIL_TILE), 0.0);

    // Light scattered toward the eye: nearly even, with a strong lobe
    // around the sun that rims the clouds in front of it.
    float mu = dot(ray, sun);
    float lobe = pow(1.0 / (1.0 + 14.0 * (1.0 - mu)), 1.5);
    vec3 direct = aeUnitTint(AE_SUN_TINT, wide) * (photometry.z / AE_PI);
    vec3 ambient = mix(horizon, vec3(dot(horizon, wide ? AE_LUMA_2020 : AE_LUMA_709)), 0.45);

    vec3 light = vec3(0.0);
    float through = 1.0;
    vec2 wind = uintBitsToFloat(map.zw);
    float t = near + dither * span;
    float stride = span;
    bool inside = false;
    for (int i = 0; i < CLOUD_MOST_STEPS && t < far && through > 0.03; ++i) {
        vec3 p = eye + ray * t;
        float h = (t - near) / (far - near);
        float shape = cloudShape(clouds, map, p.xz, lod);
        if (shape <= 0.0) {
            inside = false;
            stride = span;
            t += stride;
            continue;
        }
        // The billows: the flat noise seen along two slants, so that it
        // changes with the height too and the sides are not streaked.
        vec2 at = p.xz / CLOUD_DETAIL_TILE + wind * (CLOUD_DETAIL_DRIFT * CLOUD_TILE / CLOUD_DETAIL_TILE);
        float rise = h * CLOUD_THICKNESS / CLOUD_DETAIL_TILE;
        float billow = 0.5 * (textureLod(CLOUD_TEX(map), at + vec2(0.9, 0.5) * rise, detailLod).g
                              + textureLod(CLOUD_TEX(map), at * 2.0 + vec2(-1.3, 1.7) * rise, detailLod + 1.0).g);
        // Nearly flat below, domed above, its edges eaten by them.
        float body = shape - 0.95 * h * h - 0.35 * (1.0 - smoothstep(0.0, 0.08 + 0.22 * billow, h));
        float density = clamp((body - 0.8 * (1.0 - billow) * (1.0 - 0.55 * shape)) * 3.0, 0.0, 1.0);
        if (density <= 0.0) {
            // Near a cloud: no longer than half a stride.
            stride = min(stride * CLOUD_STEP_GROWTH, 0.5 * span);
            t += stride;
            continue;
        }
        if (!inside) {
            inside = true;
            t = max(t - stride * (1.0 - CLOUD_FIRST_STEP), near);
            stride = CLOUD_FIRST_STEP * span;
            continue;
        }
        // The cloud between here and the sun, from two looks at its shape.
        float up = h * CLOUD_THICKNESS;
        float depth = 0.0;
        for (int k = 0; k < 2; ++k) {
            float s = k == 0 ? 70.0 : 230.0;
            float g = (up + s * sun.y) / CLOUD_THICKNESS;
            float there = cloudShape(clouds, map, p.xz + sun.xz * s, lod + 0.5) - 0.95 * g * g;
            depth += clamp(there * 2.5, 0.0, 1.0) * (k == 0 ? 120.0 : 200.0);
        }
        depth *= CLOUD_EXTINCTION;
        // Light scattered many times goes deeper than the direct beam.
        float lit = 0.75 * exp(-depth) + 0.25 * exp(-0.22 * depth);
        float rim = 2.6 * lobe * exp(-0.6 * depth);
        // Thin cloud lets more of the sky's and the sun's light down
        // through it than a thick one: the undersides are modelled by it.
        float glow = mix(0.2, 0.05, smoothstep(0.1, 0.9, shape)) * (0.6 + 0.8 * billow);
        vec3 source = direct * (lit * (0.52 + rim) + glow) + ambient * mix(0.7, 1.05, h);
        float kept = exp(-CLOUD_EXTINCTION * density * stride);
        light += through * (1.0 - kept) * source;
        through *= kept;
        t += stride;
        stride = min(stride * CLOUD_STEP_GROWTH, span);
    }
    // What the march left unseen is opaque.
    through = max(through - 0.03, 0.0) / 0.97;
    float haze = cloudHaze(near, ray.y);
    // Coming up to the layer's height it gives way to the clear sky: the
    // map is never seen through it.
    float risen = smoothstep(0.0, 250.0, below);
    float shown = (1.0 - haze) * risen;
    sunThrough = mix(1.0, through, risen);
    return vec4(light * shown, mix(1.0, through, shown));
}

// The same clouds as one flat look-up, for a rippled reflection.
vec4 cloudsFlat(vec4 clouds, uvec4 map, vec3 from, vec3 ray, vec3 horizon, vec4 photometry, float lod) {
    if (clouds.x <= 0.0 || ray.y <= 0.0) {
        return vec4(0.0, 0.0, 0.0, 1.0);
    }
    float t = cloudDistance(ray.y, max(clouds.z - from.y, 1.0));
    float shape = cloudShape(clouds, map, from.xz + ray.xz * t, lod);
    float cover = 0.8 * smoothstep(0.0, 1.0, shape) * (1.0 - cloudHaze(t, ray.y));
    vec3 direct = aeUnitTint(AE_SUN_TINT, photometry.y > 0.5) * (photometry.z / AE_PI);
    return vec4((direct * mix(0.5, 0.22, shape) + horizon * 0.8) * cover, 1.0 - cover);
}
#endif
