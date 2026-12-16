// The clouds (src/clouds.rs): one layer of fair-weather cumulus, drifting
// with the wind, drawn in the sky and shading the sun on everything under
// it. The sky and the shadows read the same field, so a shadow lies where
// the sun's ray through its cloud meets the ground.
//
// The field is a baked, repeating texture (clouds_bake.comp). The frame
// blocks carry `clouds` (x: cover, 0 = none; y: how much of the sun a thick
// cloud takes; z: the base's world height) and `cloudMap` (x, y: the
// texture's and its sampler's global indices; z, w: the wind's offset in
// tiles, float bits). Nothing is sampled when the cover is 0: there is no
// texture then.
#ifndef CLOUDS_GLSL
#define CLOUDS_GLSL

// Metres the texture repeats over, as the clouds' shapes and as the
// smaller billows that fray them.
const float CLOUD_TILE = 9000.0;
const float CLOUD_DETAIL_TILE = 1300.0;

#define CLOUD_TEX(map) sampler2D(ae_images[(map).x], ae_samplers[(map).y])

// How thick the layer is over world point `xz` of its base: 0 in the gaps
// to 1 in a cloud's middle.
float cloudShape(vec4 clouds, uvec4 map, vec2 xz, float lod) {
    float n = textureLod(CLOUD_TEX(map), xz / CLOUD_TILE + uintBitsToFloat(map.zw), lod).r;
    return clamp((n - (1.0 - clouds.x)) * 3.2, 0.0, 1.0);
}

// Sunlight reaching world point `p` past the clouds. The coarse mip is the
// penumbra: the sun's disc (an art size) blurs a shadow cast from this high.
float cloudSunAt(vec4 clouds, uvec4 map, vec3 sun, vec3 p) {
    if (clouds.x * clouds.y <= 0.0) {
        return 1.0;
    }
    vec2 q = p.xz + sun.xz * (max(clouds.z - p.y, 0.0) / max(sun.y, 0.05));
    return 1.0 - clouds.y * smoothstep(0.0, 0.55, cloudShape(clouds, map, q, 2.0));
}
#endif
