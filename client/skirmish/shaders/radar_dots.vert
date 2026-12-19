#version 460
// A dot for each unit only radar shows (src/radar.rs): a disc that faces
// the screen, its size in pixels within bounds at any zoom.
//
// The sim gives a contact's place only roughly, so here it is put where it
// can be: out of the ground in sight (there the unit itself would show)
// and within radar's coverage, both by the fog of war's field, whose edges
// are the ones drawn.
#include "radar_dots.glsl"

layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer Dots { vec4 dots[]; } ae_Dots[];
#define DOT ae_Dots[AE_BUF(3)].dots[gl_InstanceIndex]

layout(location = 0) out vec2 outAt;          // from its middle, of its radius
layout(location = 1) flat out vec3 outShown;  // its radius in pixels, how much it shows, its phase

const float METRES = 6.5;      // its radius, where that is within:
const float LEAST = 3.2;       // pixels, on a screen 900 high
const float MOST = 8.5;
const float EDGE = 12.0;       // metres kept from the edge of sight, beyond its own disc
const float REACH = 1.9;       // the quad, of its radius

vec3 fieldAt(vec2 p) {
    return textureLod(AE_PROGRAM_IMAGE(2), p * u.map.zw, 0.0).xyz;
}

// The way the field's distances grow fastest: of sight's (0), radar's (2).
vec2 inward(vec2 p, int of) {
    const float STEP = 16.0; // a texel
    vec2 g = vec2(fieldAt(p + vec2(STEP, 0.0))[of] - fieldAt(p - vec2(STEP, 0.0))[of],
                  fieldAt(p + vec2(0.0, STEP))[of] - fieldAt(p - vec2(0.0, STEP))[of]);
    float l = length(g);
    return l > 1e-3 ? g / l : vec2(0.0);
}

float heightAt(vec2 p) {
    float ground = textureLod(AE_PROGRAM_IMAGE(1), (p / u.map.x + 0.5) * u.ground.zw, 0.0).r * u.ground.x + u.ground.y;
    return max(ground, u.map.y);
}

void main() {
    vec4 contact = DOT;
    vec2 p = contact.xy;
    float scale = u.screen.y / 900.0;
    // Near enough for the size: it moves by metres below.
    float metres = u.screen.z * distance(u.eye.xyz, vec3(p.x, heightAt(p), p.y));
    float radius = clamp(METRES / metres, LEAST * scale, MOST * scale);
    float shown = 1.0;
    if (u.map.z > 0.0) {
        // Each its own way back, or those at an edge would stand in line.
        float clear = min(EDGE + radius * metres + 22.0 * contact.z, 52.0);
        float radar = fieldAt(p).z;
        if (radar < clear) {
            p += inward(p, 2) * (clear - radar);
        }
        // Sight's edge last (it may push a dot back over radar's); twice,
        // as it bends.
        for (int k = 0; k < 2; k++) {
            float sight = fieldAt(p).x;
            if (sight > -clear) {
                p -= inward(p, 0) * (sight + clear);
            }
        }
        // Where there is no way out (a hole in sight narrower than a dot).
        shown = 1.0 - smoothstep(-EDGE, -0.3 * EDGE, fieldAt(p).x);
    }
    vec3 world = vec3(p.x, heightAt(p) + 2.0, p.y);
    vec4 clip = u.viewProj * vec4(world, 1.0);
    vec2 corner = vec2(gl_VertexIndex & 1, gl_VertexIndex >> 1) * 2.0 - 1.0;
    outAt = corner * REACH;
    if (clip.w > 0.0) {
        // Behind a hill it stays, fainter: it is a reading, not a thing.
        vec2 at = clip.xy / clip.w * 0.5 + 0.5;
        if (all(greaterThan(at, vec2(0.0))) && all(lessThan(at, vec2(1.0)))) {
            float depth = texelFetch(AE_PROGRAM_IMAGE(0), ivec2(at * u.screen.xy), 0).r;
            float before = depth > 0.0 ? clip.w - u.eye.w / depth : 0.0;
            shown *= mix(1.0, 0.4, smoothstep(15.0, 45.0, before));
        }
    }
    clip.xy += corner * REACH * radius * 2.0 / u.screen.xy * clip.w;
    gl_Position = shown > 0.004 ? clip : vec4(0.0, 0.0, -1.0, 1.0);
    outShown = vec3(radius, shown, contact.z);
}
