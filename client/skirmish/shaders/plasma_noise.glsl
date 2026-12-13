// The noise of the bolts' and the beams' plasma.
uint scramble(uint h) {
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    return h ^ (h >> 16);
}

float unit(uint h) {
    return float(h & 0xffffu) / 65535.0;
}

// Smooth value noise, its values in 0 to 1: two at once in space, one along a
// line.
vec2 noise3(vec3 p, uint seed) {
    vec3 cell = floor(p);
    vec3 f = p - cell;
    f = f * f * (3.0 - 2.0 * f);
    uvec3 c = uvec3(ivec3(cell));
    vec2 at[8];
    for (int k = 0; k < 8; ++k) {
        uvec3 o = c + uvec3(k & 1, (k >> 1) & 1, k >> 2);
        uint h = scramble(o.x * 0x9e3779b1u ^ o.y * 0x85ebca77u ^ o.z * 0xc2b2ae3du ^ seed);
        at[k] = vec2(h & 0xffffu, h >> 16) / 65535.0;
    }
    vec2 a = mix(mix(at[0], at[1], f.x), mix(at[2], at[3], f.x), f.y);
    vec2 b = mix(mix(at[4], at[5], f.x), mix(at[6], at[7], f.x), f.y);
    return mix(a, b, f.z);
}

float noise1(float p, uint seed) {
    float cell = floor(p);
    float f = p - cell;
    uint c = uint(int(cell));
    return mix(unit(scramble(c * 0x9e3779b1u ^ seed)), unit(scramble((c + 1u) * 0x9e3779b1u ^ seed)), f * f * (3.0 - 2.0 * f));
}
