// Sparse per-pixel lists. Capture::new reserves up to two nodes per screen pixel
// globally. Only the header is cleared. Offsets are in uints, zero ends a list.
// A pixel's list has no limit of its own: which fragments a limit kept would
// depend on the order they arrive in, and differ from frame to frame.
#ifdef EFFECT_OIT
#ifdef EFFECT_CAPTURE
#define EFFECT_TABLE_SLOT 4
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) buffer EffectLists {
#else
#define EFFECT_TABLE_SLOT 17
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer EffectLists {
#endif
    uint words[];
} effectLists[];
#define fxWords effectLists[AE_BUF(EFFECT_TABLE_SLOT)].words

uint effectTile(uvec2 px, uvec2 size) {
    return 2u + (px.y / 16u) * ((size.x + 15u) / 16u) + px.x / 16u;
}

uint effectPixels(uvec2 size) {
    uvec2 tiles = (size + 15u) / 16u;
    return 2u + tiles.x * tiles.y;
}
uint effectHead(uvec2 px, uvec2 size) {
    return effectPixels(size) + px.y * size.x + px.x;
}

#ifdef EFFECT_CAPTURE
// The original scene attachments double as the overflow layer behind
// the sorted stream. Successful captures must not blend there as well.
void submitEffect(float z, vec4 color, vec3 glow) {
    if (gl_HelperInvocation || (color == vec4(0.0) && glow == vec3(0.0))) discard;
    uvec2 size = uvec2(textureSize(AE_PROGRAM_IMAGE(0), 0));
    uvec2 px = uvec2(gl_FragCoord.xy);
    uint head = effectHead(px, size);
#ifdef EFFECT_POOL_SHARE
    // Leave the rest of the pool to the other effects.
    if (atomicAdd(fxWords[0], 0u) >= uint(float(AE_BUF(5)) * EFFECT_POOL_SHARE)) {
        atomicAdd(fxWords[1], 1u);
        return;
    }
#endif
    uint slot = atomicAdd(fxWords[0], 1u);
    uint pixels = size.x * size.y;
    if (slot >= AE_BUF(5)) {
        atomicAdd(fxWords[1], 1u);
        return;
    }
    uint node = effectPixels(size) + pixels + 6u * slot;
    atomicOr(fxWords[effectTile(px, size)], 1u);
    fxWords[node] = atomicExchange(fxWords[head], node);
    fxWords[node + 1u] = floatBitsToUint(z);
    fxWords[node + 2u] = packHalf2x16(color.rg);
    fxWords[node + 3u] = packHalf2x16(color.ba);
    fxWords[node + 4u] = packHalf2x16(glow.rg);
    fxWords[node + 5u] = packHalf2x16(vec2(glow.b, 0.0));
    discard;
}
#endif
#endif
