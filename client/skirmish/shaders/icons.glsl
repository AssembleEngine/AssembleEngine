// The zoomed-out icons' blocks (src/icons.rs): the table's slots are 0 the
// scene's depth, 1 the ground's heights, 2 the icons. The program's sampler
// is linear and clamped.
#define AE_DECLARE_PUSH 0
#include "bindless.glsl"
#include "program.glsl"

layout(std140, set = AE_BINDLESS_SET, binding = AE_UNIFORM_BLOCKS) uniform IconsBlock {
    mat4 viewProj;
    vec4 eye;     // xyz; w: the near plane (infinite reverse-Z: depth = near / z)
    vec4 screen;  // width, height (pixels), metres a pixel covers at a depth of 1 m, a light unit's icon (pixels)
    vec4 ground;  // height scale, offset; 1 / its corners
    vec4 map;     // cell size; the water's level
    vec4 look;    // x: flags; y, z: log2 of the fade's start and end (a unit's width, of its icon's)
    vec4 sides[6]; // each side's colour, of the display's white
} ae_uniforms[];
#define u AE_UNIFORMS
const uint NUMBERS = 1u;
const uint HARD = 2u;
const uint WHITE = 4u;
#define FLAG(bit) ((uint(u.look.x) & (bit)) != 0u)
