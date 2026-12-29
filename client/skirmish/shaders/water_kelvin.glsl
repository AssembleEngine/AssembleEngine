// The standing waves behind a unit under way (water_wake.frag).
#ifndef LENGTH
#define LENGTH 3.6
#endif
const float WAKE_RADII = 22.0;
const float CUSP = 0.35355339; // tan 19.47 degrees

// One set at slope `t` (the tangent of its waves' turn from across the way),
// `x` behind and `y` to the side (above 0): (height, d/dx, d/dy) for a unit
// height.
vec3 waves(float x, float y, float t, float k0, float r) {
    float root = sqrt(1.0 + t * t);
    float phase = k0 * (x - y * t) * root;
    float k = k0 * root * root;
    // A hull as wide as this makes none much shorter than itself, nor does the
    // patch hold those shorter than a few of its texels.
    float keep = exp(-pow(k * 0.13 * r, 2.0) - pow(k * patchTexel(), 2.0) * 1.2);
    return keep * vec3(cos(phase), -sin(phase) * k0 * root, sin(phase) * k0 * root * t);
}

// At `x` metres behind the bow and `y` to the side (above 0) of a unit of
// radius `r`: (height, d/dx, d/dy), for waves about 1 high by it. They end at
// `reach`.
vec3 kelvin(float x, float y, float r, float reach) {
    float k0 = TAU / (LENGTH * r);
    float from = max(x, 0.35 * r);
    float off = y / from;
    float apart = sqrt(max(1.0 - 8.0 * off * off, 0.0));
    // The two turns of the waves at this angle; one past the edge.
    float slant = max(4.0 * min(off, CUSP), 1e-3);
    float across = (1.0 - apart) / slant, aside = (1.0 + apart) / slant;
    float beyond = exp(-max(off - CUSP, 0.0) * from / (0.32 * r));
    // Higher where the two meet, lower as they spread.
    float meet = 1.0 / sqrt(max(apart, 0.42));
    float spread = sqrt(r / (r + 0.4 * x));
    float at = min(y, CUSP * from);
    vec3 w = waves(from, at, aside, k0, r) * 1.25 + waves(from, at, across, k0, r) * 0.5;
    return w * (beyond * meet * spread * (1.0 - smoothstep(0.35 * reach, reach, x)) * smoothstep(0.0, 0.8 * r, x));
}
