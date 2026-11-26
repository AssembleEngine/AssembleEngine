#version 460

#include "ui_common.glsl"

layout(location = 0) out vec2 uv;
layout(location = 1) out vec4 color;

void main() {
    UiVertex vertex = ae_UiMesh[ui.mesh].vertices[gl_VertexIndex];
    vec4 p = vertex.position;
    // UI has painter's ordering. Keep transforms' homogeneous W for
    // perspective-correct interpolation, with every draw at the same depth.
    gl_Position = vec4(p.xy * ui.scale - p.ww, 0.0, p.w);
    uv = vertex.uv;

    // Premultiplied sRGB to premultiplied linear BT.709; the fragment
    // stage multiplies by the texture and then changes gamut.
    vec4 rgba = unpackUnorm4x8(vertex.color);
    vec3 srgb = rgba.rgb / max(rgba.a, 1.0 / 255.0);
    vec3 linear_rgb = mix(pow((srgb + 0.055) / 1.055, vec3(2.4)), srgb / 12.92, lessThanEqual(srgb, vec3(0.04045)));
    color = vec4(linear_rgb * rgba.a, rgba.a);
}
