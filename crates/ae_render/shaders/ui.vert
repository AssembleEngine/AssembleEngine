#version 460

struct Vertex {
    vec4 position;
    vec2 uv;
    uint color;
    uint msdf;
};

layout(std430, set = 0, binding = 0) readonly buffer Mesh { Vertex vertices[]; };
layout(push_constant) uniform Output {
    vec2 scale;
    mat3 to_target;
} output_space;
layout(location = 0) out vec2 uv;
layout(location = 1) out vec4 color;
layout(location = 2) flat out uint msdf;

void main() {
    Vertex vertex = vertices[gl_VertexIndex];
    vec4 p = vertex.position;
    // UI has painter's ordering. Keep transforms' homogeneous W for
    // perspective-correct interpolation, with every draw at the same depth.
    gl_Position = vec4(p.xy * output_space.scale - p.ww, 0.0, p.w);
    uv = vertex.uv;
    msdf = vertex.msdf;

    vec4 rgba = unpackUnorm4x8(vertex.color);
    vec3 srgb = rgba.rgb / max(rgba.a, 1.0 / 255.0);
    vec3 linear_rgb = mix(pow((srgb + 0.055) / 1.055, vec3(2.4)), srgb / 12.92, lessThanEqual(srgb, vec3(0.04045)));
    color = vec4((output_space.to_target * linear_rgb) * rgba.a, rgba.a);
}
