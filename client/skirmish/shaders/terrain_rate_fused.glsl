// Only the main resolve participates. Predict the three neighbouring
// lanes from the classifier's Morton order, assuming two entries per
// quad. Verify every coordinate: a mixed quad, list boundary or workgroup
// boundary can invalidate that assumption. Unclaimed pixels go through
// the regular fill, including any whose inputs might change in stage 2.
shared ivec2 ratePixel[64];
shared vec3 rateColor[64];

int spread4(int v) {
    v &= 15;
    v = (v | (v << 2)) & 51;
    return (v | (v << 1)) & 85;
}

float rateDifference(vec3 a, vec3 b) {
    vec3 d = abs(a - b) / max(max(a, b), vec3(1e-4));
    return max(max(d.x, d.y), d.z);
}

void fuseRate(bool listed) {
    int lane = int(gl_LocalInvocationIndex);
    bool eligible = listed && !scarQueued;
#ifdef MSAA
    if (listed && shadeSample != 0) eligible = false;
#endif
    int index = 0;
    if (eligible) {
        ivec2 q = shadePixel / 2;
        index = q.y * ((int(resolveSize.x) + 1) / 2) + q.x;
        // Other lanes set completion bits in this same word.
        eligible = (atomicOr(rateWords[index], 0u) & 1u) != 0u;
    }
    ratePixel[lane] = eligible ? shadePixel : ivec2(-2);
    // Match the rgba16f intermediate. A non-black glow needs the general fill.
    if (eligible && any(notEqual(outGlow.rgb, vec3(0.0)))) {
        ratePixel[lane] = ivec2(-2);
        eligible = false;
    }
    if (eligible) {
        rateColor[lane] = vec3(unpackHalf2x16(packHalf2x16(outColor.xy)),
                               unpackHalf2x16(packHalf2x16(outColor.zz)).x);
    }
    barrier();
    if (!eligible) return;

    // Each even checkerboard source owns the other pixel on its row.
    int dir = 1 - 2 * (shadePixel.x & 1);
    ivec2 q = shadePixel / 2;
    int across = lane + 2 * (spread4(q.x + dir) - spread4(q.x));
    int beside = lane + dir;
    int vertical = beside + 4 * (spread4(q.y - dir) - spread4(q.y));
    if (min(min(across, beside), vertical) < 0 || max(max(across, beside), vertical) >= 64) return;
    ivec2 p = shadePixel + ivec2(dir, 0);
    if (ratePixel[across] != p + ivec2(dir, 0) ||
        ratePixel[beside] != p + ivec2(0, dir) ||
        ratePixel[vertical] != p - ivec2(0, dir)) return;

    vec3 a = rateColor[lane], b = rateColor[across];
    vec3 c = rateColor[beside], d = rateColor[vertical];
    float dx = rateDifference(a, b), dy = rateDifference(c, d);
    float wx = 1.0 / (0.01 + dx), wy = 1.0 / (0.01 + dy);
    vec3 x = (a + b) * 0.5 * wx, y = (c + d) * 0.5 * wy;
    float contrast = max(max(dx, dy), rateDifference(x / wx, y / wy));
    float threshold = uintBitsToFloat(AE_BUF(19));
    if (threshold > 0.0 && contrast > threshold) return;
    imageStore(ae_ShadeScene[SHADE_SCENE], p, vec4((x + y) / (wx + wy), 1.0));
    imageStore(ae_ShadeGlow[SHADE_GLOW], p, vec4(0.0));
    atomicOr(rateWords[index], dir == 1 ? 2u : 4u);
}
