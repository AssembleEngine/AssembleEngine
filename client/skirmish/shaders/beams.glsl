// The beams' blocks (src/beams.rs): the table's slots are 0 the scene's
// depth, 1 the frame block, 2 the beams, 3 the ground's slopes, 6 the last frame's
// exposure where effects are captured, 7 and 8 the noise tile and sampler.
#define AE_DECLARE_PUSH 0
#include "bindless.glsl"
#include "program.glsl"

// A bolt's plasma (src/effects.rs `Plasma`); radii are the bolt's.
struct Plasma {
    vec4 core;      // each layer's own colour, exposed; w: its falloff
    vec4 envelope;
    vec4 corona;
    vec4 threads;   // the filaments'; w: how many
    vec4 tinted;    // how much of the bolt's colour joins each of them
    vec4 hot;       // the envelope where it is hot; w: how much it covers
    vec4 shape[2];  // core tail, nose; envelope's; corona's; the wake's length (of the bolt's), brightness
    vec4 stir;      // waves a radius along, across; warp (radii); amount
    vec4 flow;      // metres a second; the head's gain, its length (of the bolt's); bloom
    vec4 wind;      // the filaments' radius, width; radians a radius, a second
    vec4 broken;    // x: how much of them breaks up at the tail; y, z: how bright the shock diamonds are, radii apart
};

// A beam's look (src/effects.rs `BeamLook`); radii are the beam's. A layer's
// falloff is the k of exp(-k r^2).
struct Look {
    vec4 core;     // exposed; w: its falloff
    vec4 cold;     // the sheath's colours by its density; w: its falloff
    vec4 mid;      // w: how much of the beam's own colour joins it
    vec4 hot;      // w: how much the sheath covers
    vec4 corona;   // w: its falloff
    vec4 halo;     // w: its falloff
    vec4 threads;  // the filaments'; w: how many
    vec4 stir;     // the noise's waves a radius along, across; its warp (radii); its amount
    vec4 flow;     // metres a second; the warp's waves; the core's stir; how torn the corona is
    vec4 waves;    // radians a metre; metres a second; how much they widen, brighten
    vec4 packets;  // spacing, length (metres); metres a second; how bright
    vec4 wind;     // the filaments' radius, width; radians a radius, a second
    vec4 torn;     // their breakup; how uneven the waves are; the bloom; the arcs' count
    vec4 arcs;     // nits of the filaments'; reach; seconds; the farthest layer's reach
    vec4 ends;     // how much brighter at the muzzle, where it burns; over how many metres
};

// Plasma at an end of a laser (src/effects.rs `Flare`); radii are its own.
struct Flare {
    vec4 core;    // exposed; w: its falloff
    vec4 cold;    // the plasma's colours by how dense it is; w: how much it covers
    vec4 mid;     // w: how much of the weapon's own colour joins it
    vec4 hot;     // w: the bloom
    vec4 ember;   // what burns of the target; w: how much of the plasma it is
    vec4 corona;  // w: its falloff
    vec4 stir;    // the noise's waves a radius; its amount; its warp; radii a second out
    vec4 reach;   // how far its tongues reach; how fast they change
    vec4 arcs;    // exposed; w: how many
    vec4 reach2;  // the arcs': how far out, seconds
};

// A kind of spark (src/effects.rs `Spark`).
struct Spark {
    vec4 hot;      // its colours as it cools, exposed; w: half its width, the least
    vec4 mid;      // w: the most
    vec4 cold;     // w: 1: it comes to rest on the ground
    vec4 motion;   // metres a second, the least and the most; seconds it lives
    vec4 physics;  // gravity; drag; seconds of its way that show; how ragged
    vec4 ways;     // how many go every way, near the normal, along the surface, as the shot bounces
};

layout(std140, set = AE_BINDLESS_SET, binding = AE_UNIFORM_BLOCKS) uniform BeamFrame {
    mat4 viewProj;
    vec4 camPos;  // xyz eye; w near plane (infinite reverse-Z: depth = near / z)
    vec4 pixel;   // x: metres a pixel covers at a depth of 1 m; y: the clock of the sprays; z: half a beam's width, metres;
                  // w: the EV100 the scene is stored at
    Plasma plasmas[8];
    Look looks[8];
    Flare flares[16];
    vec4 flareParts[2];  // what is on of one at the gun, at the target: core, plasma, corona, arcs
    Spark sparks[24];
    vec4 ground;         // the ground's cell, 1 / its corners
} ae_uniforms[];
#define u AE_UNIFORMS

float most3(vec3 c) {
    return max(c.r, max(c.g, c.b));
}

// Too faint to draw: at most 1/255 of the display's white in what it gives and
// 1/255 in what it hides. The tonemap scales the scene by the exposure, whose
// EV moves little from one frame to the next; where the last frame's is not to
// be had, it is taken to brighten as much as it can.
#ifdef EFFECT_OIT
layout(rgba32f, set = AE_BINDLESS_SET, binding = AE_STORAGE_IMAGES) uniform readonly image2D ae_exposures[];
#endif
const float FAINT = 1.0 / 255.0;
float strength(vec3 light, vec3 glow, float hidden) {
#ifdef EFFECT_OIT
    float ev = imageLoad(ae_exposures[AE_BUF(6)], ivec2(0)).x;
    float shown = ev > 0.0 && ev < 64.0 ? clamp(exp2(u.pixel.w - ev), 1.0 / 256.0, 256.0) : 1.0;
#else
    const float LEAST_EV = 10.0; // lighting.rs `MIN_EV100`
    float shown = max(exp2(u.pixel.w - LEAST_EV), 1.0);
#endif
    return max(most3(max(light, glow)) * shown, hidden);
}
bool faint(vec3 light, vec3 glow, float hidden) {
    return strength(light, glow, hidden) <= FAINT;
}

struct Beam {
    vec4 from;  // w: how bright, of 1
    vec4 to;    // w: how wide, of pixel.z
    vec4 glow;  // the glow round its middle, exposed; w: 0, or a bolt's: how much its glow covers
    vec4 flight;  // a plasma's: seconds flown, its length, metres of it past `to`, metres clear behind `from`
    uvec4 look;   // its plasma or its look, from 1; its seed; its kind
    vec4 side;    // a beam's: a direction across it that turns with it; w: how spread its sheath is
    vec4 life;    // a beam's: how much is on of its core, its sheath, its corona and its filaments
};
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer Beams { Beam beams[]; } ae_Beams[];
#define beams ae_Beams[AE_BUF(2)].beams

// A flare's kind, its look's w (src/effects.rs `met`); 0: at the gun.
const uint MET_GROUND = 1u;
const uint MET_UNIT = 2u;
// The box round one: how far either side of its axis, and along it.
const float FLARE_WIDE = 1.75;
vec2 flareFar(uint met, float stretch) {
    // A unit collision hull can stand proud of the visible armour.
    if (met == MET_UNIT) return vec2(-1.25, 1.5 * stretch);
    return met == 0u ? vec2(-0.8, 1.6 * stretch) : vec2(-0.3, 1.5 * stretch);
}

// The ground's normal (src/slopes.rs).
vec3 groundNormal(vec2 p) {
    vec2 slope = textureLod(AE_PROGRAM_IMAGE(3), (p / u.ground.x + 0.5) * u.ground.yz, 0.0).rg;
    return normalize(vec3(-slope.x, 1.0, -slope.y));
}
