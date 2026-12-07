// Shared by opaque shadow receivers: terrain, units and water. The water
// reflection's receivers (MIRROR) are lit: the page pass requests pages for
// the camera's view only (shadow_reset.comp).
#include "shadow_pages.glsl"

// Specialization constant 0 compiles the lookup out on shadowless terrain.
layout(constant_id = 0) const bool UNIT_SHADOWS = true;

#define vsmTexture(image, samplerIndex) usampler2D(ae_images_uint[nonuniformEXT(image)], ae_samplers[nonuniformEXT(samplerIndex)])

float shadowCompare(uint image, uint samplerIndex, uint entry, ivec2 texel, float depth) {
    if (entry == SHADOW_PAGE_EMPTY) return 1.0;
    uint stored = texelFetch(vsmTexture(image, samplerIndex), shadowPhysicalTexel(entry & SHADOW_SLOT_MASK, texel), 0).r;
    return float(depth >= uintBitsToFloat(stored));
}

// Resolve each tap independently when the bilinear footprint crosses a
// virtual page boundary. Physical neighbors can back unrelated pages.
float shadowPcf(uint image, uint samplerIndex, int level, vec2 uv, float depth) {
    vec2 texel = uv * float(SHADOW_LEVEL_SIZE) - 0.5;
    ivec2 a = ivec2(floor(texel));
    ivec2 b = a + 1;
    ivec2 pageA = a / SHADOW_PAGE_SIZE;
    ivec2 pageB = b / SHADOW_PAGE_SIZE;
    uint entry00 = texelFetch(vsmTexture(image, samplerIndex), shadowTableAddress(pageA, level), 0).r;
    uint entry10 = entry00;
    uint entry01 = entry00;
    uint entry11 = entry00;
    if (pageA.x != pageB.x) {
        entry10 = texelFetch(vsmTexture(image, samplerIndex), shadowTableAddress(ivec2(pageB.x, pageA.y), level), 0).r;
        entry11 = entry10;
    }
    if (pageA.y != pageB.y) {
        entry01 = texelFetch(vsmTexture(image, samplerIndex), shadowTableAddress(ivec2(pageA.x, pageB.y), level), 0).r;
        entry11 = pageA.x == pageB.x ? entry01 :
            texelFetch(vsmTexture(image, samplerIndex), shadowTableAddress(pageB, level), 0).r;
    }
    if (max(max(entry00, entry10), max(entry01, entry11)) == SHADOW_PAGE_UNBACKED) return -1.0;
    if ((entry00 | entry10 | entry01 | entry11) == SHADOW_PAGE_EMPTY) return 1.0;
    vec2 weight = fract(texel);
    float top = mix(shadowCompare(image, samplerIndex, entry00, a, depth),
                    shadowCompare(image, samplerIndex, entry10, ivec2(b.x, a.y), depth), weight.x);
    float bottom = mix(shadowCompare(image, samplerIndex, entry01, ivec2(a.x, b.y), depth),
                       shadowCompare(image, samplerIndex, entry11, b, depth), weight.x);
    return mix(top, bottom, weight.y);
}

uint shadowEntry(uint image, uint samplerIndex, ivec2 page, int level) {
    return texelFetch(vsmTexture(image, samplerIndex), shadowTableAddress(page, level), 0).r;
}

// The stored depths of texels a, a + (1, 0), a + (0, 1), a + 1 of a level,
// all four in the page of table entry `entry` (0 where no caster); false
// when the page has no backing. One gather.
bool shadowQuadIn(uint image, uint samplerIndex, uint entry, ivec2 a, out vec4 depths) {
    if (entry == SHADOW_PAGE_UNBACKED) return false;
    if (entry == SHADOW_PAGE_EMPTY) {
        depths = vec4(0.0);
        return true;
    }
    vec2 corner = vec2(shadowPhysicalTexel(entry & SHADOW_SLOT_MASK, a) + 1);
    // Gather order: (0, 1), (1, 1), (1, 0), (0, 0).
    uvec4 g = textureGather(vsmTexture(image, samplerIndex),
                            corner / vec2(SHADOW_MAP_WIDTH, SHADOW_MAP_HEIGHT), 0);
    depths = uintBitsToFloat(g.wzxy);
    return true;
}

// As shadowQuadIn, the page found: one gather inside a page, a lookup per
// texel across a page boundary.
bool shadowQuad(uint image, uint samplerIndex, int level, ivec2 a, out vec4 depths) {
    a = clamp(a, ivec2(0), ivec2(SHADOW_LEVEL_SIZE - 2));
    ivec2 page = a / SHADOW_PAGE_SIZE;
    if (all(equal(page, (a + 1) / SHADOW_PAGE_SIZE))) {
        return shadowQuadIn(image, samplerIndex, shadowEntry(image, samplerIndex, page, level), a, depths);
    }
    for (int i = 0; i < 4; ++i) {
        ivec2 texel = a + ivec2(i & 1, i >> 1);
        uint entry = shadowEntry(image, samplerIndex, texel / SHADOW_PAGE_SIZE, level);
        if (entry == SHADOW_PAGE_UNBACKED) return false;
        depths[i] = entry == SHADOW_PAGE_EMPTY ? 0.0 :
            uintBitsToFloat(texelFetch(vsmTexture(image, samplerIndex),
                                       shadowPhysicalTexel(entry & SHADOW_SLOT_MASK, texel), 0).r);
    }
    return true;
}

// A noise in [0, 1] of a cell's integer place (an integer hash).
float shadowHash(ivec2 q) {
    uint h = uint(q.x) * 1664525u + uint(q.y) * 1013904223u;
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    h ^= h >> 16;
    return float(h) * (1.0 / 4294967296.0);
}

// Point i of n on a Vogel disc of radius 1, turned by `turn` radians.
vec2 shadowVogel(int i, int n, float turn) {
    float r = sqrt((float(i) + 0.5) / float(n));
    float a = float(i) * 2.39996323 + turn;
    return r * vec2(cos(a), sin(a));
}

// Percentage-closer soft shadows on a level: lit fraction at `uv`, depth
// `depth` (the receiver's, biased), for a sun tan(half its angle) =
// `tanHalf` across; a level `texel` metres a texel and `perMetre` depth a
// metre, its origin `cells` quarter texels from the light space's (see
// unitShadowAt); `lean` the receiver's plane, metres of depth per metre
// across the light (each tap compares at the plane's depth under it, so a
// sloped receiver does not shade itself). Negative when the level cannot
// answer (a page without backing).
//  1. The tiles in reach (shadow_tiles.comp): no caster nearer the sun
//     than the receiver, lit; every texel nearer, umbra; else
//  2. the blockers' mean depth over a disc as wide as the nearest one's
//     penumbra (4 gathers up to 3 texels across, else 8), and
//  3. a filter as wide as their penumbra, cut to SHADOW_SOFT_RADIUS texels
//     (4 bilinear taps up to 2 texels, 8 up to 4, else 16).
// When the whole reach lies in one page, its table entry is read once.
// The taps' disc turns by a noise of the quarter texel's place in the
// world (the level's origin plus its place in the level), so the grain
// holds on the ground while the cascades' origins snap a page at a time as
// the camera moves; it changes only with the level's texel size (there is
// no temporal filter). Taken from the place in the level alone, every
// penumbra on a level re-rolled at each snap of its origin.
float shadowSoft(uint image, uint samplerIndex, int level, vec2 uv, float depth, float tanHalf, float texel,
                 float perMetre, ivec2 cells, vec2 lean) {
    float reach = shadowSoftReach(tanHalf, texel);
    if (reach < 1.0) return shadowPcf(image, samplerIndex, level, uv, depth);
    vec2 at = uv * float(SHADOW_LEVEL_SIZE) - 0.5;
    // The receiver's depth a texel over.
    vec2 plane = lean * (texel * perMetre);
    // Every texel a tap reads lies in [low, high].
    ivec2 low = ivec2(floor(at - reach));
    ivec2 high = ivec2(floor(at + reach)) + 1;
    bool onePage = all(greaterThanEqual(low, ivec2(0))) && all(lessThan(high, ivec2(SHADOW_LEVEL_SIZE)))
        && all(equal(low / SHADOW_PAGE_SIZE, high / SHADOW_PAGE_SIZE));
    uint pageEntry = onePage ? shadowEntry(image, samplerIndex, low / SHADOW_PAGE_SIZE, level) : 0u;

    // 1. The tiles.
    ivec2 first = clamp(low, ivec2(0), ivec2(SHADOW_LEVEL_SIZE - 1)) / SHADOW_TILE_SIZE;
    ivec2 last = clamp(high, ivec2(0), ivec2(SHADOW_LEVEL_SIZE - 1)) / SHADOW_TILE_SIZE;
    float nearest = 0.0;
    float farthest = 1.0;
    for (int y = first.y; y <= last.y; ++y) {
        for (int x = first.x; x <= last.x; ++x) {
            ivec2 tile = ivec2(x, y);
            uint entry = onePage ? pageEntry : shadowEntry(image, samplerIndex, tile / SHADOW_PAGE_TILES, level);
            if (entry == SHADOW_PAGE_UNBACKED) return -1.0;
            if (entry == SHADOW_PAGE_EMPTY) {
                farthest = 0.0;
                continue;
            }
            uint packed = texelFetch(vsmTexture(image, samplerIndex),
                                     shadowTileTexel((entry & SHADOW_SLOT_MASK) - 1u, tile % SHADOW_PAGE_TILES), 0).r;
            nearest = max(nearest, float(packed >> 16) / 65535.0);
            farthest = min(farthest, float(packed & 0xffffu) / 65535.0);
        }
    }
    if (nearest <= depth) return 1.0;
    if (farthest > depth + reach * length(plane)) return 0.0;

    // 2. The blockers: within the nearest caster's penumbra.
    float turn = 6.2831853 * shadowHash(ivec2(floor(at * 4.0)) + cells);
    float search = clamp((nearest - depth) / perMetre * tanHalf / texel, 1.0, reach);
    float sum = 0.0;
    float count = 0.0;
    int blockerTaps = search < 3.0 ? 4 : 8;
    for (int i = 0; i < blockerTaps; ++i) {
        vec2 o = shadowVogel(i, blockerTaps, turn) * search;
        vec4 d;
        ivec2 a = ivec2(floor(at + o));
        if (!(onePage ? shadowQuadIn(image, samplerIndex, pageEntry, a, d)
                      : shadowQuad(image, samplerIndex, level, a, d))) return -1.0;
        vec4 blocks = vec4(greaterThan(d, vec4(depth + dot(o, plane))));
        sum += dot(blocks, d);
        count += dot(blocks, vec4(1.0));
    }
    if (count == 0.0) return 1.0;
    float radius = min((sum / count - depth) / perMetre * tanHalf / texel, reach);
    if (radius <= 1.0) return shadowPcf(image, samplerIndex, level, uv, depth);

    // 3. The filter.
    float lit = 0.0;
    int taps = radius <= 2.0 ? 4 : radius <= 4.0 ? 8 : 16;
    for (int i = 0; i < taps; ++i) {
        vec2 o = shadowVogel(i, taps, turn) * radius;
        vec2 p = at + o;
        vec4 d;
        ivec2 a = ivec2(floor(p));
        if (!(onePage ? shadowQuadIn(image, samplerIndex, pageEntry, a, d)
                      : shadowQuad(image, samplerIndex, level, a, d))) return -1.0;
        vec4 l = vec4(greaterThanEqual(vec4(depth + dot(o, plane)), d));
        vec2 f = fract(p);
        lit += mix(mix(l.x, l.y, f.x), mix(l.z, l.w, f.x), f.y);
    }
    return lit / float(taps);
}
// The sun mask's lookup (sun_mask.comp; screen-space percentage-closer
// soft shadows after MohammadBagher, Kautz, Holzschuch and Soler, 2010):
// the hard lookup (shadowPcf) and the penumbra's radius on the receiver,
// metres, which the mask's blur filters it over (sun_mask_blur.comp). The
// tiles and the blocker search are shadowSoft's (1 and 2); the radius is 0
// where they settle the pixel (nothing nearer the sun in reach: lit; every
// texel nearer: umbra) and where the search finds no blocker. Negative
// when the level cannot answer.
float shadowPenumbra(uint image, uint samplerIndex, int level, vec2 uv, float depth, float tanHalf, float texel,
                     float perMetre, ivec2 cells, vec2 lean, out float radius) {
    radius = 0.0;
    float reach = shadowSoftReach(tanHalf, texel);
    if (reach < 1.0) return shadowPcf(image, samplerIndex, level, uv, depth);
    vec2 at = uv * float(SHADOW_LEVEL_SIZE) - 0.5;
    vec2 plane = lean * (texel * perMetre);
    ivec2 low = ivec2(floor(at - reach));
    ivec2 high = ivec2(floor(at + reach)) + 1;
    bool onePage = all(greaterThanEqual(low, ivec2(0))) && all(lessThan(high, ivec2(SHADOW_LEVEL_SIZE)))
        && all(equal(low / SHADOW_PAGE_SIZE, high / SHADOW_PAGE_SIZE));
    uint pageEntry = onePage ? shadowEntry(image, samplerIndex, low / SHADOW_PAGE_SIZE, level) : 0u;

    // 1. The tiles.
    ivec2 first = clamp(low, ivec2(0), ivec2(SHADOW_LEVEL_SIZE - 1)) / SHADOW_TILE_SIZE;
    ivec2 last = clamp(high, ivec2(0), ivec2(SHADOW_LEVEL_SIZE - 1)) / SHADOW_TILE_SIZE;
    float nearest = 0.0;
    float farthest = 1.0;
    for (int y = first.y; y <= last.y; ++y) {
        for (int x = first.x; x <= last.x; ++x) {
            ivec2 tile = ivec2(x, y);
            uint entry = onePage ? pageEntry : shadowEntry(image, samplerIndex, tile / SHADOW_PAGE_TILES, level);
            if (entry == SHADOW_PAGE_UNBACKED) return -1.0;
            if (entry == SHADOW_PAGE_EMPTY) {
                farthest = 0.0;
                continue;
            }
            uint packed = texelFetch(vsmTexture(image, samplerIndex),
                                     shadowTileTexel((entry & SHADOW_SLOT_MASK) - 1u, tile % SHADOW_PAGE_TILES), 0).r;
            nearest = max(nearest, float(packed >> 16) / 65535.0);
            farthest = min(farthest, float(packed & 0xffffu) / 65535.0);
        }
    }
    if (nearest <= depth) return 1.0;
    if (farthest > depth + reach * length(plane)) return 0.0;

    // 2. The blockers: within the nearest caster's penumbra.
    float turn = 6.2831853 * shadowHash(ivec2(floor(at * 4.0)) + cells);
    float search = clamp((nearest - depth) / perMetre * tanHalf / texel, 1.0, reach);
    float sum = 0.0;
    float count = 0.0;
    int blockerTaps = search < 3.0 ? 4 : 8;
    for (int i = 0; i < blockerTaps; ++i) {
        vec2 o = shadowVogel(i, blockerTaps, turn) * search;
        vec4 d;
        ivec2 a = ivec2(floor(at + o));
        if (!(onePage ? shadowQuadIn(image, samplerIndex, pageEntry, a, d)
                      : shadowQuad(image, samplerIndex, level, a, d))) return -1.0;
        vec4 blocks = vec4(greaterThan(d, vec4(depth + dot(o, plane))));
        sum += dot(blocks, d);
        count += dot(blocks, vec4(1.0));
    }
    float lit = shadowPcf(image, samplerIndex, level, uv, depth);
    if (count > 0.0 && lit >= 0.0) {
        radius = min((sum / count - depth) / perMetre * tanHalf, reach * texel);
    }
    return lit;
}
#undef vsmTexture

// The particles' coloured shadow on a level (`shadows.color`, written by
// particles_shadow.frag): what the receiver at `uv`, depth `z` (biased, as
// the depth lookup's), lets through; `texel` the depth map's texel in
// metres, `perMetre` depth a metre, `lean` the receiver's plane as in
// shadowSoft.
//  * rgb, the optical depth, is filtered bilinearly: the shadow's edge is
//    a ramp a colour texel wide.
//  * alpha, the casters' sunward surface (see SHADOW_COLOR_DEPTH_MID), is
//    gathered over the same four texels, each compared with the
//    receiver's plane carried to that texel's centre; the receiver is
//    tinted, over a 2 m ramp, when a caster lies above its plane at any of
//    them. Alpha filtered bilinearly (a covered texel's depth blended with
//    the empty texels' around it) cut the shadow at the covered texel's
//    centre, a hard block on the texel grid; compared at the receiver's
//    own depth, it left ground rising sunward from a low puff unshaded,
//    the plane being metres higher a colour texel away.
vec3 shadowTint(uint tintImage, uint tintSampler, int level, vec2 uv, float z, float perMetre, float texel,
                vec2 lean) {
#define tintTex AE_S2D_AT(tintImage, tintSampler)
    ivec2 size = textureSize(tintTex, 0);
    int side = size.y;
    vec2 at = clamp(uv * float(side) - 0.5, vec2(0.0), vec2(float(side - 1)));
    // The footprint, inside this level's tile of the atlas.
    ivec2 a = clamp(ivec2(floor(at)), ivec2(0), ivec2(side - 2));
    vec2 f = at - vec2(a);
    vec2 tile = vec2(float(level * side), 0.0);
    vec3 od = textureLod(tintTex, (tile + at + 0.5) / vec2(size), 0.0).rgb;
    // Gather order: (0, 1), (1, 1), (1, 0), (0, 0).
    vec4 tops = textureGather(tintTex, (tile + vec2(a + 1)) / vec2(size), 3);
    // The plane's rise a colour texel over (SHADOW_LEVEL_SIZE / side depth
    // texels).
    vec2 rise = lean * (texel * float(SHADOW_LEVEL_SIZE) / float(side) * perMetre);
    vec4 plane = z - SHADOW_COLOR_DEPTH_MID + (vec4(0.0, 1.0, 1.0, 0.0) - f.x) * rise.x
        + (vec4(1.0, 1.0, 0.0, 0.0) - f.y) * rise.y;
    vec4 over = tops - plane;
    float below = clamp(max(max(over.x, over.y), max(over.z, over.w)) / (2.0 * perMetre), 0.0, 1.0);
#undef tintTex
    return exp(-od * below);
}

// Return a negative value when the level cannot answer. When the page
// pool fills, the caller can continue to a coarser level.
// `penumbra`: the sun mask's lookup (shadowPenumbra, the radius in
// `radius`), else the receiver's own (shadowSoft; `radius` 0).
float sampleShadowLevel(uint shadowImage, uint shadowSampler, uint tintImage, uint tintSampler, bool colored,
                        int level, vec3 c, float depthScale, float tanHalf, float texel, ivec2 cells,
                        vec2 lean, bool penumbra, out vec3 tint, out float radius) {
    vec2 uv = c.xy * 0.5 + 0.5;
    tint = vec3(1.0);
    radius = 0.0;
    if (max(abs(c.x), abs(c.y)) > SHADOW_EDGE_END) return -1.0;

    float depth = clamp(c.z, 0.0, 1.0);
    float lit = penumbra
        ? shadowPenumbra(shadowImage, shadowSampler, level, uv, depth, tanHalf, texel, depthScale, cells, lean,
                         radius)
        : tanHalf > 0.0
        ? shadowSoft(shadowImage, shadowSampler, level, uv, depth, tanHalf, texel, depthScale, cells, lean)
        : shadowPcf(shadowImage, shadowSampler, level, uv, depth);
    if (lit < 0.0) return lit;
    if (colored) {
        tint = shadowTint(tintImage, tintSampler, level, uv, c.z, depthScale, texel, lean);
    }
    if (level == UNIT_CASCADES - 1) {
        float fade = smoothstep(0.75, 0.97, max(abs(c.x), abs(c.y)));
        lit = mix(lit, 1.0, fade);
        tint = mix(tint, vec3(1.0), fade);
    }
    return lit;
}

// Sunlight reaching world point p (normal n) past the units, `tint` past
// the particles. `penumbra`: the sun mask's lookup, the hard lit fraction
// and in `radius` the penumbra's radius in metres (sampleShadowLevel).
float unitShadowAt(uint shadowImage, uint shadowSampler, uint tintImage, uint tintSampler, vec4 axes[3], vec4 origin[UNIT_CASCADES], vec4 scale[UNIT_CASCADES], vec3 sun, vec3 p, vec3 n, bool penumbra, out vec3 tint, out float radius) {
    tint = vec3(1.0);
    radius = 0.0;
#ifdef MIRROR
    return 1.0;
#endif
    if (!UNIT_SHADOWS || scale[0].w < 0.5) return 1.0;

    vec3 push = 1.5 * n + sun;
    vec3 lp = vec3(dot(axes[0].xyz, p), dot(axes[1].xyz, p), dot(axes[2].xyz, p));
    // All clipmaps use the same unbiased depth interval.
    float lightDepth = (lp.z - origin[0].z) * scale[0].z;
    if (lightDepth < 0.0 || lightDepth > 1.0) return 1.0;
    vec3 ld = vec3(dot(axes[0].xyz, push), dot(axes[1].xyz, push), dot(axes[2].xyz, push));
    bool colored = axes[0].w > 0.5;
    // A sun disc (tan of half its angle; 0, a point) and the receiver's
    // plane in light space (depth per metre across), for the soft lookup.
    float tanHalf = axes[2].w;
    vec3 nl = vec3(dot(axes[0].xyz, n), dot(axes[1].xyz, n), dot(axes[2].xyz, n));
    vec2 lean = -nl.xy / max(nl.z, 0.25);
    float fineLit = 1.0;
    float fineRadius = 0.0;
    float coarseWeight = 0.0;
    for (int level = 0; level < UNIT_CASCADES; ++level) {
        // Apply the small bias after subtracting the origin, in local
        // light space. Adding it to a large world coordinate loses bits.
        vec3 c = ((lp - origin[level].xyz) + ld * origin[level].w) * scale[level].xyz;
        // The level's origin in quarter texels (the soft taps' noise
        // cells): shadows.rs snaps it to whole pages, a power of two of
        // metres, so the division is exact. Integers: down to texels of
        // 1/2,048 m (an orbit distance under a metre; the wheel stops at
        // 5 m, 1/256 m) the light space of a 40,960 m map spans under 2^29
        // quarter texels each way.
        float pageMetres = origin[level].w * float(SHADOW_PAGE_SIZE);
        ivec2 cells = ivec2(round(origin[level].xy / pageMetres)) * (SHADOW_PAGE_SIZE * 4);
        vec3 levelTint;
        float levelRadius;
        float lit = sampleShadowLevel(shadowImage, shadowSampler, tintImage, tintSampler, colored, level, c,
                                      scale[level].z, tanHalf, origin[level].w, cells, lean, penumbra, levelTint,
                                      levelRadius);
        if (lit < 0.0) continue;
        if (coarseWeight > 0.0) {
            tint = mix(tint, levelTint, coarseWeight);
            radius = mix(fineRadius, levelRadius, coarseWeight);
            return mix(fineLit, lit, coarseWeight);
        }
        tint = levelTint;
        fineLit = lit;
        fineRadius = levelRadius;
        radius = levelRadius;
        if (level == UNIT_CASCADES - 1) break;

        float edgeWeight = smoothstep(SHADOW_EDGE_START, SHADOW_EDGE_END, max(abs(c.x), abs(c.y)));
        coarseWeight = level == 0 ? max(edgeWeight, 1.0 - axes[1].w) : edgeWeight;
        if (coarseWeight == 0.0) break;
    }
    return fineLit;
}
