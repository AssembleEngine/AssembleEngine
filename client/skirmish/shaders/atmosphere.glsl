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

// Clear daylight, in the scene's working space and cd/m². Keep the
// horizon at the fog radiance, including below the finite map's edge.
// The disc is `solarDisc`'s: the sky's caller adds it, to the scene and to
// the bloom's light.
// The water uses the same dome without the disc (GGX handles direct sun).
vec3 daylight(vec3 ray, vec3 sun, vec3 horizon, vec4 photometry, bool disc) {
    bool wide = photometry.y > 0.5;
    float elevation = clamp(ray.y, 0.0, 1.0);
    float mu = dot(ray, sun);
    float separation = max(1.0 - mu, 0.0);
    vec3 zenith = aeToWorking(vec3(0.14, 0.41, 0.97), wide) * (photometry.w / AE_PI);
    vec3 sky = mix(horizon, zenith * (0.85 + 0.3 * mu * mu), sqrt(elevation));

    // Two widths of forward scattering.
    float haze = 0.038 / (1.0 + 19.0 * separation) + 0.28 / (1.0 + 1350.0 * separation);
    vec3 light = aeUnitTint(AE_SUN_TINT, wide) * photometry.z;
    if (disc) {
        haze += solarGlare(separation);
    }
    return sky + light * (haze * smoothstep(0.0, 0.18, elevation));
}
