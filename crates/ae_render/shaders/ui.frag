#version 460

#include "msdf.glsl"

layout(set = 0, binding = 1) uniform sampler2D atlas;
layout(location = 0) in vec2 uv;
layout(location = 1) in vec4 color;
layout(location = 2) flat in uint msdf;
layout(location = 0) out vec4 out_color;

void main() {
    float coverage = msdf != 0 ? msdf_coverage(atlas, uv) : 1.0;
    out_color = color * coverage;
}
