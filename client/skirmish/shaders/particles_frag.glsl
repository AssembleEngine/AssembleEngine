// Shared by the particle fragment shaders (after particles_common.glsl).
// A soft puff. The particle is treated as a sphere: where its front
// surface would pass behind the scene it fades out (soft edges; this is
// also the depth test, the pass has no depth attachment).

// The scene depth at the target's resolution (infinite reverse-Z).
#define depthTex AE_S2D(0, 0)
// The shape (src/particles.rs puff_mips): a ball broken up by noise.
#define puffTex AE_S2D(1, 1)

layout(location = 0) in vec2 inCorner;
layout(location = 1) in vec4 inColor;   // premultiplied (alpha: what it covers)
layout(location = 2) in vec3 inDepth;   // centre's view depth, radius, its look (LOOK_*)
layout(location = 4) flat in uint inShade;
layout(location = 5) flat in uvec4 inFlames; // packFlames, packThrown
layout(location = 6) flat in vec3 inCentre;  // from the eye

// Whether its light is a bloom source (an emissive particle, whatever it
// covers).
bool emissive() {
    return lookGlows(inDepth.z);
}

// The particle's colour in this pixel, premultiplied, times `k` of `coverage`.
vec4 shaded(float k, vec2 shape) {
    if (inFlames.x != 0u) {
        return flamesIn(inColor, inCorner, inCentre, inDepth.y, inFlames, emissive()) * k;
    }
    if (inShade == 0u || shape.x <= 0.0) {
        return inColor * k;
    }
    uint picture = lookPicture(inDepth.z);
    float sunward = texture(picturesTex, pictureAt(inCorner + normalize(shadeSun(inShade) + 1e-6) * SHADE_REACH, picture)).r;
    return pictureShade(inColor, inCorner, shape, sunward, inShade) * (k / shape.x);
}

// How much of the particle covers this pixel (0: none), how much of it is there
// in its shape (and how hot that is), and its sphere's front view depth here.
float coverage(out float front, out vec2 shape) {
    shape = texture(puffTex, inCorner * 0.5 + 0.5).rr;
    uint picture = lookPicture(inDepth.z);
    if (picture != 0u) {
        shape = texture(picturesTex, pictureAt(inCorner, picture)).rg;
    } else if (inDepth.z < -0.5) {
        shape = vec2(wetShape(inCorner, inDepth.z));
    }
    if (inFlames.x != 0u) {
        // (All of it by `shaded`.)
        shape = vec2(1.0);
    }
    float r2 = dot(inCorner, inCorner);
    float m = max(1.0 - r2, 0.0);
    float d = texelFetch(depthTex, ivec2(gl_FragCoord.xy), 0).r;
    float scene = d > 0.0 ? u.camPos.w / d : 1e30;
    front = inDepth.x - sqrt(m) * inDepth.y;
    float soft = clamp((scene - front) / max(inDepth.y, 1e-3), 0.0, 1.0);
    return r2 < 1.0 ? shape.x * soft : 0.0;
}
