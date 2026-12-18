// The sky as a function of direction: what the camera sees past the map,
// what the water mirrors, and what smooth surfaces reflect.
#ifndef ATMOSPHERE_GLSL
#define ATMOSPHERE_GLSL

#include "photometry.glsl"

// The sun's disc, as a share of its illuminance: far over white at any
// daylight exposure, and still displayable in half float when the camera
// is set for a dim scene.
float solarDisc(float separation) {
    return 40.0 * (1.0 - smoothstep(0.000025, 0.000055, separation));
}

// The eye's glare around a sun looked at: what makes a disc the display
// clips to white read as too bright to look at. Steep at first (the disc
// melts into it), with a faint skirt.
float solarGlare(float separation) {
    float angle = sqrt(2.0 * separation);
    return 0.9 * exp(-angle * 32.0) + 0.16 * exp(-angle * 7.0);
}

// Forward scattering around the sun, as a share of its illuminance: a wide
// haze, and a halo a few degrees across.
float solarHazeWide(float separation) {
    return 0.038 / (1.0 + 19.0 * separation);
}
float solarHalo(float separation) {
    return 0.28 / (1.0 + 1350.0 * separation);
}

// The clear sky without the sun's own light: the fog radiance at the
// horizon and below it, blue overhead.
vec3 skyDome(vec3 ray, vec3 sun, vec3 horizon, vec4 photometry) {
    float mu = dot(ray, sun);
    vec3 zenith = aeToWorking(vec3(0.14, 0.41, 0.97), photometry.y > 0.5) * (photometry.w / AE_PI);
    return mix(horizon, zenith * (0.85 + 0.3 * mu * mu), sqrt(clamp(ray.y, 0.0, 1.0)));
}

// Clear daylight, in the scene's working space and cd/m². Keep the
// horizon at the fog radiance, including below the finite map's edge.
// The disc is `solarDisc`'s: the sky's caller adds it, to the scene and to
// the bloom's light.
// The water uses the same dome without the disc (GGX handles direct sun).
vec3 daylight(vec3 ray, vec3 sun, vec3 horizon, vec4 photometry, bool disc) {
    bool wide = photometry.y > 0.5;
    float elevation = clamp(ray.y, 0.0, 1.0);
    float separation = max(1.0 - dot(ray, sun), 0.0);
    vec3 sky = skyDome(ray, sun, horizon, photometry);
    float haze = solarHazeWide(separation) + solarHalo(separation);
    vec3 light = aeUnitTint(AE_SUN_TINT, wide) * photometry.z;
    if (disc) {
        haze += solarGlare(separation);
    }
    return sky + light * (haze * smoothstep(0.0, 0.18, elevation));
}

// The ground around a surface (BT.709), which it reflects below the horizon
// and which lights it from below: one colour for every map, the palette's
// grass, forest, rock and mud averaged and a fifth darker for the shade of
// their own relief.
const vec3 AE_GROUND_ALBEDO = vec3(0.20, 0.22, 0.13);

// That ground's radiance (cd/m²) with sunlight `sunE` on it (lux, before
// the cosine). The horizon's radiance is the sky's illuminance over pi.
vec3 groundRadiance(vec3 sun, vec3 sunE, vec3 horizon, vec4 photometry) {
    return aeToWorking(AE_GROUND_ALBEDO, photometry.y > 0.5) * (sunE * (max(sun.y, 0.0) / AE_PI) + horizon);
}
#endif
