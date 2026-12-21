// The shape of something wet as it splashes: in the air (particles) and on the
// ground (decals).
// Smooth value noise over the plane, 0 to 1.
float wetHash(vec2 c) {
    uvec2 q = uvec2(ivec2(c)) * uvec2(1597334677u, 3812015801u);
    uint h = (q.x ^ q.y) * 1597334677u;
    return float((h ^ (h >> 16)) & 0xffffu) / 65535.0;
}

float wetNoise(vec2 p) {
    vec2 c = floor(p), f = p - c;
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(wetHash(c), wetHash(c + vec2(1.0, 0.0)), f.x),
               mix(wetHash(c + vec2(0.0, 1.0)), wetHash(c + vec2(1.0)), f.x), f.y);
}

// Something wet, thrown out from the middle of `q` (-1 to 1): how thick it is,
// over 0 where it is at all, the middle `fat`. A ragged heap, tongues out of it, and specks.
float wetSplash(vec2 q, float fat, float seed) {
    float r = length(q);
    vec2 way = q / max(r, 1e-3), at = vec2(seed * 71.0, seed * 37.0) + 300.0;
    float tongues = wetNoise(way * 1.9 + at) - 0.5;
    float lumps = wetNoise(q * 2.7 + at.yx) - 0.5;
    float specks = wetNoise(q * 9.0 + at) - 0.5;
    // Smooth within, and drops of it further out.
    float heap = fat - r + (0.3 + 0.6 * r) * tongues + 0.5 * lumps + 0.16 * specks;
    return max(heap, 0.9 * (specks - 0.18 - 0.22 * r) * smoothstep(0.1, 0.5, r));
}
