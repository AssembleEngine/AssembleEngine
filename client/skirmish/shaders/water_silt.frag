#version 460
// What a unit under way leaves in the water (water_wake.vert), as
// water_churn.frag's: r churn, g churn x age, b whitewater, a silt.
#include "water_source.glsl"
#include "water_kelvin.glsl"

layout(location = 0) in vec4 place;
layout(location = 1) in vec4 way;
layout(location = 2) flat in vec3 more;
layout(location = 0) out vec4 color;

#ifndef WAKE_FOAM
#define WAKE_FOAM 1.0
#endif
const float SILT_LIFE = 11.0;

// A hull's, `x` metres behind its bow: white along its sides from the bow on,
// out of nothing, and the churned lane from its stern, which is as far behind
// the middle as the bow is ahead.
vec4 hullWake(float x, float y, float r, float age, float wave, float bow, float reach) {
    float body = smoothstep(0.0, 0.8 * r, x), past = max(x - 0.8 * r, 0.0);
    float edge = (y - 0.18 * r * body - 0.34 * x) / (r * (0.08 + 0.18 * body) + 0.02 * past);
    float foam = wave * 0.9 * body * exp(-edge * edge) * exp(-past / (1.6 * r));
    float astern = x - 2.0 * bow, open = smoothstep(-0.4 * r, 0.6 * r, astern);
    astern = max(astern, 0.0);
    foam += wave * 0.5 * open * exp(-(y * y) / (0.2 * r * r)) * exp(-astern / (1.5 * r));
    float crest = kelvin(x, y, r, reach).x;
    foam = min(foam, 0.6);
    foam = max(foam, min(wave * WAKE_FOAM * smoothstep(0.3, 1.1, crest), 0.6) * exp(-past / (12.0 * r)));
    float lane = 0.4 * r + 0.05 * astern;
    float churn = 0.42 * wave * open * exp(-(y * y) / (lane * lane)) * exp(-astern / (9.0 * r));
    return vec4(churn, churn * age * astern / max(x, 1e-3), foam, 0.0);
}

void main() {
    float r = place.w, behind = place.x, y = abs(place.y), age = max(place.z, 0.0), share = more.x;
    float wave = clamp(way.z / (0.32 * r), 0.0, 1.3);
    if (more.z > 0.0) {
        color = hullWake(behind, y, r, age, wave, more.z, WAKE_RADII * r * share);
        return;
    }
    // The churned lane behind it.
    float lane = 0.55 * r + 0.05 * behind;
    float churn = 0.42 * wave * exp(-(y * y) / (lane * lane)) * exp(-behind / (9.0 * r)) * smoothstep(0.0, 0.05, age);
    // White at its sides and along the first of its bow waves.
    float edge = (y - 0.45 * r - 0.34 * behind) / (0.26 * r + 0.02 * behind);
    float foam = wave * 0.9 * exp(-edge * edge) * exp(-behind / (1.6 * r));
    foam += wave * 0.5 * exp(-(y * y) / (0.5 * r * r)) * exp(-behind / (1.5 * r));
    // Farther back only the crests along the edge break, each a short streak.
    float crest = kelvin(behind + 0.8 * r, y, r, WAKE_RADII * r * share).x;
    // (Never so thick that it closes: a sheet of it looks like dry ground.)
    foam = min(foam, 0.6);
    foam = max(foam, min(wave * WAKE_FOAM * smoothstep(0.3, 1.1, crest), 0.6) * exp(-behind / (12.0 * r)));
    // The silt it stirred: a cloud that spreads and settles.
    float wide = siltWide(r, age);
    float life = SILT_LIFE * share;
    float silt = way.w * exp(-(y * y) / (wide * wide)) * (0.9 * r / wide) * smoothstep(0.0, 0.7, age)
        * exp(-age / (0.5 * life)) * (1.0 - smoothstep(0.6 * life, life, age));
    color = vec4(churn, churn * age, foam, silt);
}
