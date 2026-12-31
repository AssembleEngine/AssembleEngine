#version 460
// A stretch of a unit's wake, between two places it passed
// (src/wave_sources.rs): a quad as wide at each end as the wake is by now. The
// next stretch starts where this one ends and as wide, so round a bend they
// meet. For the waves, or (words2.w) for the churned water and the silt.
#define VERTEX
#include "water_source.glsl"

struct Stretch {
    vec4 ends;      // from (x, z), to
    vec4 ways;      // which way the unit went at each
    vec4 timeSpeed; // when it was at each, how fast (m/s)
    vec4 waveSilt;  // how high its waves at each, how much silt
    vec4 more;      // its radius, a seed, the share of its life it gets, how far ahead its bow is
};
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer Stretches { Stretch entries[]; } stretches[];

layout(location = 0) out vec4 place;     // metres behind the bow, metres to the right, age (s), radius
layout(location = 1) out vec4 way;       // which way it went; the waves' height, the silt
layout(location = 2) flat out vec3 more; // the share of its life, the seed, how far ahead a hull's bow is (0: it walks)

// src/wave_sources.rs WAKE_RADII.
const float WAKE_RADII = 22.0;
const float SILT_LIFE = 11.0;

void main() {
    Stretch s = stretches[ae.words.y].entries[sourceSlot()];
    float now = waterClock(), r = s.more.x, share = s.more.z;
    int v = gl_VertexIndex;
    bool late = v == 1 || v == 2 || v == 4;
    float side = v == 2 || v == 4 || v == 5 ? 1.0 : -1.0;
    vec2 at = late ? s.ends.zw : s.ends.xy, heading = late ? s.ways.zw : s.ways.xy;
    float time = late ? s.timeSpeed.y : s.timeSpeed.x, speed = late ? s.timeSpeed.w : s.timeSpeed.z;
    vec2 does = late ? s.waveSilt.yw : s.waveSilt.xz;
    // The unit is still on its way to the far end.
    if (late && time > now) {
        float part = clamp((now - s.timeSpeed.x) / max(s.timeSpeed.y - s.timeSpeed.x, 1e-4), 0.0, 1.0);
        at = mix(s.ends.xy, s.ends.zw, part);
        time = now;
    }
    float age = now - time;
    float behind = speed * age, reach = WAKE_RADII * r * share;
    float youngest = s.timeSpeed.w * max(now - s.timeSpeed.y, 0.0);
    bool gone = s.timeSpeed.x > now;
    float wide;
    // One afloat stirs no silt.
    bool hull = max(s.waveSilt.z, s.waveSilt.w) <= 0.0;
    if (churnPass()) {
        gone = gone || (youngest > 0.4 * reach && now - s.timeSpeed.y > SILT_LIFE * share);
        wide = max(2.2 * siltWide(r, max(age, 0.0)), 1.4 * r + 0.42 * min(behind, 0.8 * reach));
        // A walker's body hides where its churn starts; a hull is too narrow for that.
        if (hull) at += heading * s.more.w;
    } else {
        gone = gone || youngest > reach || max(s.waveSilt.x, s.waveSilt.y) < 0.004;
        wide = 1.5 * r + 0.42 * min(behind, reach);
        // The waves start at its bow.
        at += heading * s.more.w;
    }
    vec2 right = vec2(-heading.y, heading.x);
    place = vec4(behind, side * wide, age, r);
    way = vec4(heading, does);
    more = vec3(share, s.more.y, hull ? s.more.w : 0.0);
    gl_Position = gone ? NOWHERE : onPatch(at + right * (side * wide));
}
