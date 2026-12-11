struct ShadowCaster {
    vec4 positionSize;
    vec4 rotation;
    vec4 bounds;
    uvec4 state; // class + 1 when eligible, whether it can change without moving, its level of detail
};

layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) buffer ShadowCache {
    uint valid;
    uint casterCount;
    uint previousRows;
    uint reuse;
    vec4 origin[UNIT_CASCADES];
    vec4 scale[UNIT_CASCADES];
    // shadow_pages.glsl's SHADOW_STATS_WORD (word 28): fallbacks, misses,
    // pages with view requests, pages requested; backed, unbacked, 0, 0.
    uvec4 stats[2];
    // shadow_pages.glsl's SHADOW_PAGES_WORD (word 36), per level in xyz:
    // backed pages, the dirty among them (shadow_allocate.comp); pages
    // the sun mask's lookups read, the dirty among them, and those under
    // a visible receiver's footprint at any level (sun_mask.comp, with
    // SHADOW_LOD_STATS; else 0). The w of the first two: the pages
    // derived at levels 1 and 2 (shadow_allocate.comp).
    uvec4 pages[5];
    // SHADOW_TOUCHED_WORD (word 56): the pages the sun mask read, a bit
    // each, a word a page-table row (shadowTableAddress's y less
    // SHADOW_LEVEL_SIZE, bit x); SHADOW_COVERED_WORD (word 152): the
    // pages under a receiver. Cleared each frame (shadow_reset.comp).
    uint touched[SHADOW_PAGE_ROWS];
    uint covered[SHADOW_PAGE_ROWS];
    // The derived pages to build this frame (shadow_allocate.comp), for
    // levels 1 and 2 (x | y << 16): shadow_derive.comp runs a group a
    // page (shadows.derived, the indirect dispatches).
    uint derivePages[2][SHADOW_LEVEL_PAGES * SHADOW_LEVEL_PAGES];
    ShadowCaster casters[];
} ae_shadow_caches[];
#define shadowCache ae_shadow_caches[ae.words.y]

// The page of level `level` - 1 under the first corner of a page of
// `level`: a page covers the 2x2 pages of the level below from twice its
// index plus this. The cascades snap each level's centre to whole pages
// of its own (shadows.rs's `cascades`), so the pages line up.
ivec2 shadowChildOffset(int level) {
    vec2 shift = (shadowCache.origin[level].xy - shadowCache.origin[level - 1].xy) * shadowCache.scale[level - 1].xy;
    return ivec2(round(shift * float(SHADOW_LEVEL_PAGES / 2))) - SHADOW_LEVEL_PAGES / 2;
}
