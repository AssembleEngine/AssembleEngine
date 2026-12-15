// Sparse per-pixel lists. Capture::new reserves a pool of nodes for the whole
// screen. Only the header is cleared. A pixel's head is its list's first node,
// counted from one; zero ends a list. A pixel's list has no limit of its own:
// which fragments a limit kept would depend on the order they arrive in, and
// differ from frame to frame.
//
// The pool must not run out: what finds it full is blended behind the rest,
// in the blocks the GPU draws in. So the header has a cut
// (effects_budget.comp), which rises with what the last frame asked for: a
// fragment under it is blended behind all, one of twice as much is captured,
// and between them it is some of each, so that there is no edge.
//
// The header: nodes asked for, those refused, the cut, a flag a tile, a head a
// pixel. A node is four words: the next one and the alpha above it (8 bits), the view
// depth, the colour and the glow (shared exponents).
#if defined(EFFECT_OIT) || defined(SPLIT)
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

layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) buffer EffectRecords {
    uvec4 records[];
} effectRecords[];
#define fxRecord(i) effectRecords[AE_BUF(EFFECT_TABLE_SLOT)].records[(i) >> 2u]

uint effectTile(uvec2 px, uvec2 size) {
    return 3u + (px.y / 16u) * ((size.x + 15u) / 16u) + px.x / 16u;
}

uint effectPixels(uvec2 size) {
    uvec2 tiles = (size + 15u) / 16u;
    return 3u + tiles.x * tiles.y;
}
uint effectHead(uvec2 px, uvec2 size) {
    return effectPixels(size) + px.y * size.x + px.x;
}

// The first word of the node `k`.
uint effectNode(uint k, uvec2 size) {
    return ((effectPixels(size) + size.x * size.y + 3u) & ~3u) + 4u * (k - 1u);
}

// Nine bits a channel under one exponent of five, as E5B9G9R9.
uint packLight(vec3 c) {
    c = clamp(c, 0.0, 65408.0);
    float most = max(max(c.r, c.g), c.b);
    int e = max(-16, findMSB(uint(most * 65536.0)) - 16) + 16;
    float unit_ = exp2(float(e - 24));
    if (uint(most / unit_ + 0.5) == 512u) {
        ++e;
        unit_ *= 2.0;
    }
    uvec3 m = min(uvec3(c / unit_ + 0.5), uvec3(511u));
    return uint(e) << 27 | m.b << 18 | m.g << 9 | m.r;
}

vec3 unpackLight(uint v) {
    return vec3(v & 511u, (v >> 9) & 511u, (v >> 18) & 511u) * exp2(float(int(v >> 27) - 24));
}

#ifdef EFFECT_CAPTURE
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer EffectSmoke { uint words[]; } effectSmoke[];
// Whether a puff may be at this pixel (particles_bins.comp). Where none is,
// light that hides nothing needs no place in the list: it goes behind all.
bool smokeAt(uvec2 px, uvec2 size) {
    return effectSmoke[AE_BUF(9)].words[AE_BUF(10) + (px.y / 16u) * ((size.x + 15u) / 16u) + px.x / 16u] != 0u;
}

// The scene attachments are the layer behind the sorted stream: what is left
// in `color` and `glow` is blended there, and what is captured is not.
void submitEffect(float z, inout vec4 color, inout vec3 glow) {
    float seen = strength(color.rgb, glow, color.a);
    if (gl_HelperInvocation || seen <= FAINT) discard;
    float part = clamp(seen / max(uintBitsToFloat(fxWords[2]), 0.5 * FAINT) - 1.0, 0.0, 1.0);
    if (part <= 0.0) return;
    uvec2 size = uvec2(textureSize(AE_PROGRAM_IMAGE(0), 0));
    uvec2 px = uvec2(gl_FragCoord.xy);
    uint slot = atomicAdd(fxWords[0], 1u);
    if (slot >= AE_BUF(5)) {
        atomicAdd(fxWords[1], 1u);
        return;
    }
    uint node = effectNode(slot + 1u, size);
    atomicOr(fxWords[effectTile(px, size)], 1u);
    uint next = atomicExchange(fxWords[effectHead(px, size)], slot + 1u);
    uint alpha = uint(clamp(color.a * part, 0.0, 1.0) * 255.0 + 0.5);
    fxRecord(node) = uvec4(next | alpha << 24, floatBitsToUint(z), packLight(color.rgb * part), packLight(glow * part));
    if (part >= 1.0) discard;
    color *= 1.0 - part;
    glow *= 1.0 - part;
}
#else
// Colour and what it covers, and glow, of the node at `i`.
vec4 effectColor(uint i) {
    return vec4(unpackLight(fxWords[i + 2u]), float(fxWords[i] >> 24) / 255.0);
}
vec3 effectGlow(uint i) {
    return unpackLight(fxWords[i + 3u]);
}
// The node after the one at `i`, 0: none.
uint effectNext(uint i, uvec2 size) {
    uint k = fxWords[i] & 0xffffffu;
    return k != 0u ? effectNode(k, size) : 0u;
}
#endif
#endif
