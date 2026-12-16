// Clear daylight, in the scene's working space and cd/m². Keep the
// horizon at the fog radiance, including below the finite map's edge.
// The water uses the same dome without the disc (GGX handles direct sun).
vec3 daylight(vec3 ray, vec3 sun, vec3 horizon, vec4 photometry, bool disc) {
    bool wide = photometry.y > 0.5;
    float elevation = clamp(ray.y, 0.0, 1.0);
    float mu = dot(ray, sun);
    float separation = max(1.0 - mu, 0.0);
    vec3 zenith = aeToWorking(vec3(0.14, 0.41, 0.97), wide) * (photometry.w / AE_PI);
    vec3 sky = mix(horizon, zenith * (0.85 + 0.3 * mu * mu), sqrt(elevation));

    // Two widths of forward scattering. Keep the disc displayable in
    // half float even when the camera is set for a dim scene.
    float haze = 0.038 / (1.0 + 19.0 * separation) + 0.28 / (1.0 + 1350.0 * separation);
    float solar = disc ? 4.0 * (1.0 - smoothstep(0.000025, 0.000055, separation)) : 0.0;
    vec3 light = aeUnitTint(AE_SUN_TINT, wide) * photometry.z;
    return sky + light * ((haze + solar) * smoothstep(0.0, 0.18, elevation));
}
