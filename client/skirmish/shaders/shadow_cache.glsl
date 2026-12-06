// A dart's vertices (units_dart.glsl's FACES).
const uint SHADOW_DART_VERTICES = 12u;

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
    // The darts' draw into each cascade (shadows.rs, `record_casters`):
    // vertices, instances, first vertex, first instance. The instances are
    // the rows when the cascade has a backed dirty page (shadow_allocate),
    // else 0: the darts write only to those (shadow_write.glsl).
    uvec4 darts[UNIT_CASCADES];
    ShadowCaster casters[];
} ae_shadow_caches[];
#define shadowCache ae_shadow_caches[ae.words.y]
