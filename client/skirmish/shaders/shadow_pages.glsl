#ifndef AE_SHADOW_PAGES_GLSL
#define AE_SHADOW_PAGES_GLSL

// Mirrors the shadow image spec in ae_render_abi::module.
#define UNIT_CASCADES 3
const int SHADOW_PAGE_SIZE = 64;
const int SHADOW_LEVEL_PAGES = 32;
const int SHADOW_LEVEL_SIZE = SHADOW_LEVEL_PAGES * SHADOW_PAGE_SIZE;
const float SHADOW_EDGE_START = 0.90;
const float SHADOW_EDGE_END = 1.0 - 5.0 / float(SHADOW_LEVEL_SIZE);
const float SHADOW_RECEIVER_PAD_TEXELS = 4.0;

// The particles' coloured shadows (`shadows.color`, particles_shadow.*):
// each cascade's tile is SHADOW_COLOR_SIZE texels across (shadows.rs's
// COLOR_HEIGHT). Alpha holds a depth toward the sun less
// SHADOW_COLOR_DEPTH_MID, the depth range's middle, next to the camera's
// focus (`shadows.rs` `cascades`): half floats step there by about 0.13 m,
// where the raw depth (about 0.48 at the focus) stepped by 2.1 m at a
// 683 m view, 4.1 m at 2000 m and 8.1 m at 4000 m, against the receivers'
// 2 m ramp. The pass clears alpha to -1, below every caster.
const int SHADOW_COLOR_SIZE = 384;
const float SHADOW_COLOR_DEPTH_MID = 0.5;

// Terrain shades opaque shadows at its heightfield within this distance
// of the rasterized surface. The page request pass uses the same bound.
float shadowTerrainHeightMargin(float outerTexel) {
    return max(1.0, 8.0 * outerTexel);
}
const uint SHADOW_POOL_COLUMNS = 64u;
const uint SHADOW_POOL_PAGES = SHADOW_POOL_COLUMNS * uint(SHADOW_LEVEL_PAGES);
const int SHADOW_PAGE_ROWS = UNIT_CASCADES * SHADOW_LEVEL_PAGES;
const int SHADOW_CLEAR_ROW = SHADOW_LEVEL_SIZE + SHADOW_PAGE_ROWS;

// Soft shadows (unit_shadows.glsl's shadowSoft): the summary of each
// physical page's 16x16-texel tiles (shadow_tiles.comp), the nearest
// caster to the sun and the farthest texel as 16-bit fractions of the
// depth range (high and low half), rounded outward; slot s keeps its 4x4
// tiles at column (s % 64) * 4, row SHADOW_TILE_ROW + (s / 64) * 4.
const int SHADOW_TILE_SIZE = 16;
const int SHADOW_PAGE_TILES = SHADOW_PAGE_SIZE / SHADOW_TILE_SIZE;
const int SHADOW_TILE_ROW = SHADOW_CLEAR_ROW + 1;
const int SHADOW_MAP_WIDTH = int(SHADOW_POOL_COLUMNS) * SHADOW_PAGE_SIZE;
const int SHADOW_MAP_HEIGHT = SHADOW_TILE_ROW + SHADOW_LEVEL_PAGES * SHADOW_PAGE_TILES;
// The widest blocker search and filter, texels of a level: wider
// penumbrae are cut to it.
const float SHADOW_SOFT_RADIUS = 8.0;
// How far toward the sun a caster can stand over its receiver, metres:
// the tallest unit's shadow (the search's reach).
const float SHADOW_SOFT_REACH = 40.0;

// The texels the soft search and filter reach around a receiver at a level
// of `texel` metres, for a sun `tanHalf` = tan(half its angle) across (0:
// a point sun, today's bilinear lookup).
float shadowSoftReach(float tanHalf, float texel) {
    return tanHalf > 0.0 ? min(SHADOW_SOFT_RADIUS, SHADOW_SOFT_REACH * tanHalf / texel) : 0.0;
}

ivec2 shadowTileTexel(uint slot, ivec2 tile) {
    return ivec2(int(slot % SHADOW_POOL_COLUMNS), int(slot / SHADOW_POOL_COLUMNS)) * SHADOW_PAGE_TILES + tile
        + ivec2(0, SHADOW_TILE_ROW);
}
const uint SHADOW_REQUEST_CASTER = 1u;
const uint SHADOW_REQUEST_DIRTY = 2u;
const uint SHADOW_REQUEST_VIEW = 4u;
const uint SHADOW_REQUEST_INNER = 8u;
const uint SHADOW_PAGE_DIRTY = 0x80000000u;
const uint SHADOW_SLOT_MASK = 0x7fffffffu;
const uint SHADOW_PAGE_EMPTY = 0u;
// A requested page with no backing. Receivers retry at a coarser level.
const uint SHADOW_PAGE_UNBACKED = 0xffffffffu;

ivec2 shadowTableAddress(ivec2 page, int level) {
    return ivec2(page.x, SHADOW_LEVEL_SIZE + (UNIT_CASCADES - 1 - level) * SHADOW_LEVEL_PAGES + page.y);
}

ivec2 shadowRequestAddress(ivec2 tableAddress) {
    return tableAddress + ivec2(SHADOW_LEVEL_PAGES, 0);
}

ivec2 shadowPhysicalPage(uint slot) {
    return ivec2(slot % SHADOW_POOL_COLUMNS, slot / SHADOW_POOL_COLUMNS) * SHADOW_PAGE_SIZE;
}

ivec2 shadowPhysicalTexel(uint entry, ivec2 texel) {
    return shadowPhysicalPage(entry - 1u) + (texel % SHADOW_PAGE_SIZE);
}

#endif
