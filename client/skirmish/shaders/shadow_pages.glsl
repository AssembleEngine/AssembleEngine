#ifndef AE_SHADOW_PAGES_GLSL
#define AE_SHADOW_PAGES_GLSL

// Mirrors the shadow image spec in ae_render_abi::module.
#define UNIT_CASCADES 4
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
// Up close, how far toward the sun a caster stands over its receiver at
// most as far as its penumbra goes, metres: one farther up, an aircraft,
// has the penumbra of one there. With its own, a jet 70 m up would have a
// smudge for a shadow.
const float SHADOW_SOFT_REACH = 14.0;
// From afar that penumbra is under a texel, and the shadow of an aircraft a
// few hard texels that jump from one place to the next as it flies: there
// the penumbra goes up to this many of the receiver's pixels (shadowSoftest),
// but no farther than SHADOW_FAR_TEXELS of the level's, and never past the
// caster's own (the search's reach: a caster SHADOW_FAR_REACH metres up).
const float SHADOW_SOFT_PIXELS = 2.5;
const float SHADOW_FAR_TEXELS = 3.0;
const float SHADOW_FAR_REACH = 110.0;

// The texels the soft search and filter reach at most around a receiver at
// a level of `texel` metres, for a sun `tanHalf` = tan(half its angle)
// across (0: a point sun, the bilinear lookup).
float shadowSoftReach(float tanHalf, float texel) {
    if (tanHalf <= 0.0) return 0.0;
    float metre = tanHalf / texel;
    return min(SHADOW_SOFT_RADIUS, max(SHADOW_SOFT_REACH * metre, min(SHADOW_FAR_TEXELS, SHADOW_FAR_REACH * metre)));
}

// The widest penumbra's radius on a receiver whose pixel spans `pixel`
// metres, metres.
float shadowSoftest(float tanHalf, float pixel) {
    return max(SHADOW_SOFT_REACH * tanHalf, SHADOW_SOFT_PIXELS * pixel);
}

// The receiver's level of detail, shared by the page requests
// (shadow_reset.comp) and the lookup (unit_shadows.glsl's unitShadowAt):
// CascadeUniforms::lod (shadows.rs). x: metres a screen pixel spans per
// metre of view depth (2 tan(fovY / 2) / the render height: perspective),
// or minus the metres a pixel spans at any depth (orthographic; not this
// renderer's camera); y: the cascades' coarsest weight (see shadowLodAt);
// z: 0; w: the mode, SHADOW_LOD_*, in its integer part and 1 - the
// blend's band in its fraction (shadowLodBand).
// The sun mask counts its fallbacks, misses (SHADOW_STATS_WORD) and pages
// read (SHADOW_PAGES_WORD), and writes each pixel's level shares
// (sun_mask.comp's debug build).
const uint SHADOW_LOD_STATS = 1u;

uint shadowLodMode(vec4 lod) {
    return uint(floor(lod.w));
}

// The part of a level's step over which the coarse level's share rises
// (shadowPick): 1 blends across the whole step, less only around its
// middle, one level alone on either side (one lookup, one level's pages).
float shadowLodBand(vec4 lod) {
    return 1.0 - fract(lod.w);
}

// The metres a pixel spans at positive linear view depth `z`.
float shadowPixel(vec4 lod, float z) {
    return lod.x >= 0.0 ? lod.x * max(z, 0.0) : -lod.x;
}

// The continuous level for a receiver at positive linear view depth `z`
// (the clip w of this renderer's projection): the level whose texel
// matches the receiver's pixel, levels doubling their texel from the
// finest's, `finestTexel` metres. When the focus distance crosses an
// octave every level's texel doubles (shadows.rs's `cascades`): the
// finest level fades out over the octave before (`finestWeight` 1 to 0;
// shadows.rs's ShadowLod::fade and floor) and the receivers
// reach into the new coarsest over the first half after (lod.y 0 to 1,
// linear: the texel at the ceiling moves at twice the zoom's rate). The
// clamps 1 - finestWeight and 1 + lod.y follow them, so the texel picked
// stays continuous across the jump at either end (shadows.rs's tests
// sweep it).
float shadowLodAt(vec4 lod, float z, float finestTexel, float finestWeight) {
    float level = log2(max(shadowPixel(lod, z) / finestTexel, 1.0e-8));
    return clamp(level, 1.0 - finestWeight, float(UNIT_CASCADES - 2) + lod.y);
}

// A level's coverage of a receiver's footprint, in the level's own light
// space: `extent` = max(|x|, |y|) of the receiver there ([-1, 1] spans
// the level), `reach` the filter's texels around it (shadowSoftReach; 0
// for the bilinear lookup). 1 inside, falling to 0 over SHADOW_EDGE_BAND
// before the footprint (the reach, a bilinear texel and roundoff) could
// leave the level. With no reach the end is SHADOW_EDGE_END.
const float SHADOW_EDGE_BAND = 0.1;

float shadowCoverEnd(float reach) {
    return 1.0 - 2.0 * (reach + 2.5) / float(SHADOW_LEVEL_SIZE);
}

float shadowCoverage(float extent, float reach) {
    float end = shadowCoverEnd(reach);
    return 1.0 - smoothstep(end - SHADOW_EDGE_BAND, end, extent);
}

// The levels a receiver reads and the coarse one's share: `lod` from
// shadowLodAt. The desired pair
// is floor(lod) and the next; a level that does not cover the footprint
// passes its share up, and near its edge the fine level's share fades to
// the coarse one while both still cover. Never the same level twice: with
// fine == coarse the weight is 0.
struct ShadowPick {
    int fine;
    int coarse;
    float weight;
};

// The requests' slack against the lookup's roundoff (shadow_reset.comp's
// receiverLevels): the coarse level's share starts twice it past the
// band's start, so a page requested only for receivers short of that is
// never needed.
const float SHADOW_LEVEL_SLACK = 1.0e-3;

// The coarse level's share at `frac` of a level's step: rising from 0 to
// 1 over `band` of the step around its middle, starting twice
// SHADOW_LEVEL_SLACK past the band's start (no page is requested for
// less; shadow_reset.comp's receiverLevels) and ending at its end (the
// whole step's band: continuous into the next step).
float shadowBlendShare(float frac, float band) {
    float slack = 2.0 * SHADOW_LEVEL_SLACK;
    return clamp((frac - (0.5 - 0.5 * band) - slack) / (band - slack), 0.0, 1.0);
}

// The level a receiver's footprint asks for (lod from shadowLodAt).
int shadowWantLevel(float lod) {
    return min(int(floor(lod)), UNIT_CASCADES - 1);
}

// `fine`: the first level from shadowWantLevel(lod) up that covers the
// footprint, `cover` its coverage (shadowCoverage).
ShadowPick shadowPick(float lod, float band, int fine, float cover) {
    int want = shadowWantLevel(lod);
    float weight = fine == want ? shadowBlendShare(lod - float(want), band) : 0.0;
    int coarse = min(fine + 1, UNIT_CASCADES - 1);
    if (coarse == fine) return ShadowPick(fine, fine, 0.0);
    return ShadowPick(fine, coarse, 1.0 - (1.0 - weight) * cover);
}

// What a lookup did (unitShadowAt's `status`; sun_mask.comp counts them).
const uint SHADOW_SAMPLE_FALLBACK = 1u; // a picked level could not answer; another did
const uint SHADOW_SAMPLE_MISS = 2u;     // no level could answer: lit
// The stats in the shadows' history (shadow_cache.glsl's `stats`), its
// word: fallbacks, misses (sun_mask.comp, with SHADOW_LOD_STATS; else 0); pages with view requests,
// pages requested (view and casters, after the pruning), backed, unbacked
// (shadow_allocate.comp). Cleared each frame (shadow_reset.comp).
const uint SHADOW_STATS_WORD = 36u;
// Per level (x to w: levels 0 to 3), six uvec4s from this word:
// backed pages, the dirty among them (shadow_allocate.comp); backed pages
// the sun mask's lookups read, the dirty among them, and backed pages
// under a visible receiver's footprint whatever level it picked
// (sun_mask.comp, with SHADOW_LOD_STATS: the diagnostic of how many
// backed pages no receiver reads, and why); the pages derived
// (SHADOW_PAGE_DERIVED; none at level 0). Then the read and the covered
// pages' bits (SHADOW_TOUCHED_WORD, SHADOW_COVERED_WORD).
const uint SHADOW_PAGES_WORD = 44u;
const uint SHADOW_TOUCHED_WORD = 68u;
const uint SHADOW_COVERED_WORD = SHADOW_TOUCHED_WORD + uint(SHADOW_PAGE_ROWS);

ivec2 shadowTileTexel(uint slot, ivec2 tile) {
    return ivec2(int(slot % SHADOW_POOL_COLUMNS), int(slot / SHADOW_POOL_COLUMNS)) * SHADOW_PAGE_TILES + tile
        + ivec2(0, SHADOW_TILE_ROW);
}
const uint SHADOW_REQUEST_CASTER = 1u;
const uint SHADOW_REQUEST_DIRTY = 2u;
const uint SHADOW_REQUEST_VIEW = 4u;
const uint SHADOW_REQUEST_INNER = 8u;
const uint SHADOW_PAGE_DIRTY = 0x80000000u;
// A page of level 1 or up built from the 2x2 pages of the level below
// (shadow_derive.comp) rather than drawn: those four are all backed or
// hold no casters (shadow_allocate.comp). The casters are not drawn
// into it (shadow_cull.comp, shadow_write.glsl).
const uint SHADOW_PAGE_DERIVED = 0x40000000u;
const uint SHADOW_SLOT_MASK = 0x3fffffffu;
const uint SHADOW_PAGE_EMPTY = 0u;
// A page with no backing: requested past the pool's end, or holding
// casters but not requested (out of view, or a level the receivers there
// do not pick). Receivers retry at a coarser level; never read as lit.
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
