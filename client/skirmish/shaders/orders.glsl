// The orders' blocks (src/orders.rs): the table's slots are 0 the ground's
// heights, 1 the items. The program's sampler is linear and clamped; push
// word 3 (`pad`) is where this draw's items start, and in its top 8 bits
// the pieces a segment is cut into (0: markers).
#define AE_DECLARE_PUSH 0
#include "bindless.glsl"
#include "program.glsl"

layout(std140, set = AE_BINDLESS_SET, binding = AE_UNIFORM_BLOCKS) uniform OrdersBlock {
    mat4 viewProj;
    vec4 screen;  // width, height (pixels), of a screen 1080 high, time (s)
    vec4 ground;  // height scale, offset; 1 / its corners
    vec4 map;     // cell size; the water's level
    vec4 look;    // x: 0 solid lines, 1 dashes flowing toward the point
} ae_uniforms[];
#define u AE_UNIFORMS

// Metres over the ground (or the water).
const float LIFT = 1.0;
