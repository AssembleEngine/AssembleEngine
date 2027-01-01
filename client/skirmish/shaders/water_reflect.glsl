#ifndef AE_WATER_REFLECT
#define AE_WATER_REFLECT

// The water reads the planar reflection at its own screen position moved by
// at most this much on each axis (UV units; `mirrored` clamps the waves'
// offset to it). The units' mirror cull widens each unit's mirrored
// screen box by the same amount, so the two must change together.
const float REFLECT_SHIFT = 0.08;

// How high over the water the look-up takes what it mirrors to stand, in
// metres: hulls, their decks and the yards' lamps are 2 to 20 m up. Only how
// far the waves move the image follows from it; calm water shows everything
// at its own place.
const float MIRROR_HEIGHT = 10.0;

// The mirror image (image 12) at the surface point P, `clip` its clip position
// and E the way to the eye. `tilt` is the slope of the waves the pixel
// resolves (minus their gradient): the reflected ray goes up to MIRROR_HEIGHT,
// and what it meets there is looked up at its own place in the mirror, so the
// waves move the image by as many metres near as far. `unseen` is the squared
// rms slope of the waves finer than the pixel: they send its rays every way
// at once, and the level read is as wide as what those meet.
vec4 mirrored(vec3 P, vec3 E, vec4 clip, vec2 tilt, float unseen) {
    vec3 R = reflect(-E, normalize(vec3(tilt.x, 1.0, tilt.y)));
    float way = MIRROR_HEIGHT / max(R.y, 0.2);
    vec3 Q = P + R * way;
    vec4 image = u.viewProj * vec4(Q.x, 2.0 * P.y - Q.y, Q.z, 1.0);
    vec2 here = clip.xy / clip.w * 0.5 + 0.5;
    vec2 uv = here + clamp(image.xy / image.w * 0.5 + 0.5 - here, -REFLECT_SHIFT, REFLECT_SHIFT);
    // Mirror texels a metre at P. A slope turns the ray by twice itself; half
    // of its square lies along either axis.
    vec3 across = vec3(u.viewProj[0].x, u.viewProj[1].x, u.viewProj[2].x);
    float texels = 0.5 * length(across) * float(textureSize(AE_S2D(12, 7), 0).x) / clip.w;
    float spread = 2.0 * way * sqrt(0.5 * unseen) * texels;
    // (A texel of a level, filtered, is about two standard deviations wide.)
    return textureLod(AE_S2D(12, 7), clamp(uv, vec2(0.0), vec2(1.0)), log2(max(2.0 * spread, 1.0)));
}

#endif
