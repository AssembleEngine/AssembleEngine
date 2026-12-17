// Horizon occlusion for the opaque visibility resolve. All samples use the
// receiver's MSAA index. No screen noise, frame seed or history to crawl.
// Interpolate obscurance, never depth: an edge must not invent a blocker.
float obstruction(ivec2 offset, vec3 ray, vec3 stepX, vec3 stepY, float z, vec3 normal) {
    ivec2 p = shadePixel + offset;
    if (any(lessThan(p, ivec2(0))) || any(greaterThanEqual(p, ivec2(resolveSize)))) return 0.0;
    float other = resolveDepthAt(p).r;
    if (other <= 0.0) return 0.0;
    // Infinite reverse Z: the ratio is neighbour distance / centre
    // distance along the view axis. Work relative to avoid cancellation.
    float ratio = z / other;
    vec3 d = ray * (ratio - 1.0) + ratio * (stepX * offset.x + stepY * offset.y);
    float d2 = dot(d, d);
    float elevation = dot(d, normal) * inversesqrt(max(d2, 1e-8));
    return max(elevation - 0.08, 0.0) * (1.0 - smoothstep(0.25, 6.25, d2));
}

float skyVisibility(vec3 ray, vec3 normal) {
    // The first two rows of the perspective matrix are scaled orthogonal
    // camera axes. Invert their scales at the centre's view depth.
    mat4 cameraRows = transpose(u.viewProj);
    float w = dot(cameraRows[3].xyz, ray);
    vec3 stepX = cameraRows[0].xyz * (2.0 * w / (resolveSize.x * dot(cameraRows[0].xyz, cameraRows[0].xyz)));
    vec3 stepY = cameraRows[1].xyz * (2.0 * w / (resolveSize.y * dot(cameraRows[1].xyz, cameraRows[1].xyz)));
    float radius = 2.5 / max(length(stepX), 1e-5);
    if (radius <= 1.0) return 1.0;
    float z = resolveDepthAt(shadePixel).r;
    const vec2 directions[] = vec2[](vec2(1,0), vec2(0.7071,0.7071), vec2(0,1), vec2(-0.7071,0.7071),
                                     vec2(-1,0), vec2(-0.7071,-0.7071), vec2(0,-1), vec2(0.7071,-0.7071));
    float sum = 0.0;
    for (int i = 0; i < 8; ++i) {
        float horizon = 0.0;
        for (int j = 0; j < 5; ++j) {
            float t = float(j) * 0.25;
            vec2 q = directions[i] * (1.0 + t * t * min(radius * 0.75, 48.0));
            ivec2 a = ivec2(floor(q));
            vec2 f = fract(q);
            float lo = mix(obstruction(a, ray, stepX, stepY, z, normal),
                           obstruction(a + ivec2(1,0), ray, stepX, stepY, z, normal), f.x);
            float hi = mix(obstruction(a + ivec2(0,1), ray, stepX, stepY, z, normal),
                           obstruction(a + ivec2(1,1), ray, stepX, stepY, z, normal), f.x);
            horizon = max(horizon, mix(lo, hi, f.y));
        }
        sum += horizon;
    }
    return 1.0 - smoothstep(1.0, 4.0, radius) * min(0.85, sum * (1.6 / 8.0));
}
