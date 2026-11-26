// Coverage from an MSDF texel `field` at atlas texel coordinates `uv`.
float msdf_field_coverage(vec3 field, vec2 uv) {
    float edge = max(min(field.r, field.g), min(max(field.r, field.g), field.b));
    // The range covers four atlas texels. Derivatives convert it to
    // screen pixels, including when the quad is projected in perspective.
    vec2 screen_scale = 1.0 / max(fwidth(uv), vec2(1e-8));
    float screen_range = max(2.0 * (screen_scale.x + screen_scale.y), 1.0);
    return clamp(screen_range * (edge - 0.5) + 0.5, 0.0, 1.0);
}

float msdf_coverage(sampler2D atlas, vec2 uv) {
    return msdf_field_coverage(texture(atlas, uv / vec2(textureSize(atlas, 0))).rgb, uv);
}
