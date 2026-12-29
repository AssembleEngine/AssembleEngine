#version 460
// The waves of a unit under way (Kelvin): behind it, inside 19.5 degrees
// either side, two sets of waves stand still as seen from it, one across its
// way and one that runs out to the sides; they meet, highest, along the edge.
// Their slope and height, exact, past the wave filter: g, b the slope, a the
// height.
//
// Their length goes with the square of the speed, and at an RTS unit's (15 m/s:
// 140 m) nothing of them would show but a narrow fan. So the length here is the
// unit's own size times LENGTH, as if it went slowly for its size.
#include "water_source.glsl"

layout(location = 0) in vec4 place;
layout(location = 1) in vec4 way;
layout(location = 2) flat in vec2 more;
layout(location = 0) out vec4 color;

#include "water_kelvin.glsl"

void main() {
    float r = place.w, reach = WAKE_RADII * r * more.x;
    if (place.x >= reach) discard;
    vec3 w = way.z * kelvin(place.x, abs(place.y), r, reach);
    vec2 ahead = normalize(way.xy), right = vec2(-ahead.y, ahead.x);
    vec2 slope = -ahead * w.y + right * (w.z * sign(place.y));
    color = vec4(0.0, slope, w.x);
}
