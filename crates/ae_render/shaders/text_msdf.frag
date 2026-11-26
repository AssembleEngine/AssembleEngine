#version 460

#include "msdf.glsl"

layout(set = 0, binding = 1) uniform sampler2D atlas;
layout(location = 0) in vec2 uv;
layout(location = 1) flat in vec4 color;
layout(location = 0) out vec4 out_color;

void main() {
    float alpha = color.a * msdf_coverage(atlas, uv);
    out_color = vec4(color.rgb * alpha, alpha);
}
