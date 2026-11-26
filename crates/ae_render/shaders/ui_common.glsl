// The UI pass's push block and mesh (`src/ui.rs`), on the global set.
#define AE_DECLARE_PUSH 0
#include "bindless.glsl"

struct UiVertex {
    vec4 position;
    vec2 uv;
    uint color;
    uint pad;
};

layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer UiMesh { UiVertex vertices[]; } ae_UiMesh[];

// What a draw samples (`ui.rs`'s `FILL_*`).
#define UI_FILL_COLOR 0u
#define UI_FILL_TEXT 1u
#define UI_FILL_IMAGE 2u

layout(push_constant) uniform UiPush {
    vec2 scale;     // 2 / extent
    uint mesh;      // the slot's vertex buffer (binding 3)
    uint fill;
    uint image;     // the atlas or the image (binding 0)
    uint sampling;  // the sampler (binding 1)
    uint pad0;
    uint pad1;
    mat3 to_target; // linear BT.709 to the target's gamut
} ui;
