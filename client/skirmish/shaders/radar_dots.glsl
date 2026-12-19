// The radar dots' blocks (src/radar.rs): the table's slots are 0 the
// scene's depth, 1 the ground's heights, 2 the fog of war's field, 3 the
// dots. The program's sampler is linear and clamped.
#define AE_DECLARE_PUSH 0
#include "bindless.glsl"
#include "program.glsl"

layout(std140, set = AE_BINDLESS_SET, binding = AE_UNIFORM_BLOCKS) uniform RadarDots {
    mat4 viewProj;
    vec4 eye;     // xyz; w: the near plane (infinite reverse-Z: depth = near / z)
    vec4 screen;  // width, height (pixels), metres a pixel covers at a depth of 1 m, time (s)
    vec4 ground;  // height scale, offset; 1 / its corners
    vec4 map;     // cell size; the water's level; 1 / the fog's field's width, height (metres; 0: no field)
    vec4 color;   // a contact's, exposed
} ae_uniforms[];
#define u AE_UNIFORMS
