// The noise of the bolts' and the beams' plasma, and of the particles' flames.
// (Its tile is where the beams' table has it, unless the includer says.)
#ifndef PLASMA_NOISE
#define PLASMA_NOISE AE_S2D_AT(AE_BUF(7), AE_BUF(8))
#endif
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
    // Each z step advances through a repeating tile. The four channels
    // give the two xy interpolants at z and at z+1 (beams.rs).
    vec2 shift = vec2(seed & 255u, (seed >> 8u) & 255u);
    vec2 uv = (cell.xy + shift + cell.z * vec2(37.0, 17.0) + f.xy + 0.5) / 256.0;
    vec4 v = textureLod(PLASMA_NOISE, uv, 0.0);
    return mix(v.rg, v.ba, f.z);
}

float noise1(float p, uint seed) {
    float cell = floor(p);
    float f = p - cell;
    uint c = uint(int(cell));
    return mix(unit(scramble(c * 0x9e3779b1u ^ seed)), unit(scramble((c + 1u) * 0x9e3779b1u ^ seed)), f * f * (3.0 - 2.0 * f));
}
