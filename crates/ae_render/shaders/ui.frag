#version 460

#include "ui_common.glsl"
#include "msdf.glsl"

layout(location = 0) in vec2 uv;
layout(location = 1) in vec4 color;
layout(location = 0) out vec4 out_color;

void main() {
    vec4 c = color;
    if (ui.fill == UI_FILL_TEXT) {
        // UVs are atlas texels.
        vec2 size = vec2(textureSize(sampler2D(ae_images[ui.image], ae_samplers[ui.sampling]), 0));
        vec3 field = texture(sampler2D(ae_images[ui.image], ae_samplers[ui.sampling]), uv / size).rgb;
        c *= msdf_field_coverage(field, uv);
    } else if (ui.fill == UI_FILL_IMAGE) {
        // An sRGB image with straight alpha: decoded by the sampler, then
        // premultiplied in linear light.
        vec4 texel = texture(sampler2D(ae_images[ui.image], ae_samplers[ui.sampling]), uv);
        c *= vec4(texel.rgb * texel.a, texel.a);
    }
    out_color = vec4(ui.to_target * c.rgb, c.a);
}
