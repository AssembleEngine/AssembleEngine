// Shared by the particle shaders (ae_render::particles).
//
// Sampled images are global (bindless.glsl, set 0). The handle table's
// slots follow the old bindings: 0..6 the pass's images, 7 the hills'
// shadows, 8 the heights, 9 the puff; samplers 0 nearest (depth and
// targets), 1 the puff's, 2 the terrain's linear.

#include "bindless.glsl"
// Buffers (table slots): 0 the frame block, 1 state, 2 keys, 3 indirect,
// 4 spawns, 5 keysTmp, 6 histograms, 7..9 unused, 10 and 11 the packets'
// masks and puffs, 12 and 13 their
// targets as storage images, 14..16 the lights.
#define AE_LIGHT_BASE 14

#define MAX_EFFECTS 32

layout(std140, set = AE_BINDLESS_SET, binding = AE_UNIFORM_BLOCKS) uniform Frame {
    mat4 viewProj;
    vec4 camPos;      // xyz eye; w near plane (infinite reverse-Z: depth = near / z)
    vec4 camRight;
    vec4 camUp;
    vec4 camForward;
    vec4 frustum[6];  // normalised planes, inside >= 0
    vec4 step;        // dt, time, 1/width, 1/height
    uvec4 pool;       // capacity, spawn records, spawn total, ring head
    uvec4 flags;      // x & 1: hills' shadows; y unused; z: list the shadow casters; w: full resolution
    vec4 map;         // cell size, 1/(corners x), 1/(corners y)
    vec4 height;      // scale, offset, water level, has water
    vec4 sun;         // xyz direction
    vec4 fog;         // rgb, density (0 = off)
    // The units' shadow cascades (src/shadow.rs CascadeUniforms), for the
    // particles' coloured shadows: the light's axes; per cascade centre
    // x, y, depth origin; per cascade 1/half-size x, y, 1/depth range.
    vec4 shadowAxes[3];
    vec4 shadowOrigin[3];
    vec4 shadowScale[3];
    vec4 shadowLod;
    // Per effect, six vec4s (EffectDef::words): colour at birth, colour at
    // death, (size birth, size death, life min, life max), (speed min,
    // speed max, up, spread), (gravity, drag, emissive, fade in), and
    // (emission birth, emission death) in cd/m² for emissive effects, what
    // they cover, its shape (0 puff, 1 streak, 2 splash).
    vec4 effects[MAX_EFFECTS * 6];
    vec4 photometry;  // x: exposure, y: unused, z: sun lux, w: sky lux
    vec4 clouds;         // the clouds (clouds.glsl): cover, shadow, the base's height
    uvec4 cloudMap;      // their noise's and sampler's indices, the wind's offset (float bits)
} ae_Frame[];
#define u ae_Frame[AE_BUF(0)]

// One particle: position and age; velocity and life (dead when age >=
// life); effect, seed, scale bits.
struct Particle {
    vec4 posAge;
    vec4 velLife;
    uvec4 info;
};

// How a particle is drawn: a soft puff, one that is a bloom source, a streak
// (how narrow it is, 0 to 1, taken off) or a splash (its seed, 0 to 15, twice
// and its age, 0 to 1, taken off).
const float LOOK_PUFF = 0.0, LOOK_EMISSIVE = 1.0, LOOK_STREAK = -2.0, LOOK_SPLASH = -4.0;
#include "wet.glsl"

// How much of a wet particle of `look` there is at `q` of its quad. A streak
// flies along x, its thick end first.
float wetShape(vec2 q, float look) {
    if (look > LOOK_SPLASH) {
        float along = 0.5 * q.x / 0.95 + 0.5;
        float wide = mix(0.34, 0.07, LOOK_STREAK - look) * 1.6 * sqrt(max(1.0 - along, 0.0)) * smoothstep(0.0, 0.8, along);
        return abs(q.x) < 0.95 ? 1.0 - smoothstep(0.6 * wide, wide + 0.02, abs(q.y)) : 0.0;
    }
    float of = LOOK_SPLASH - look, seed = floor(0.5 * of), age = of - 2.0 * seed;
    // It thins, and holes open in it.
    float thick = wetSplash(q * 1.05, 0.5, seed + 1.0) - 0.6 * age * age;
    // Seen through where it is thin.
    return smoothstep(0.0, 0.04, thick) * mix(0.55, 1.0, smoothstep(0.0, 0.3, thick)) * (1.0 - smoothstep(0.85, 1.0, length(q)));
}

// The compute shaders define PARTICLES_WRITE; the draw reads only.
#ifdef PARTICLES_WRITE
#define PARTICLES_ACCESS
#else
#define PARTICLES_ACCESS readonly
#endif
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) PARTICLES_ACCESS buffer State { Particle particles[]; } ae_State[];
#define particles ae_State[AE_BUF(1)].particles
// The visible particles' sort keys, then from u.pool.x the slots of the
// coloured shadows' casters (live, not emissive; unsorted).
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) PARTICLES_ACCESS buffer Keys { uint keys[]; } ae_Keys[];
#define keys ae_Keys[AE_BUF(2)].keys
// The draw's indirect arguments, then (32 bytes in) the coloured shadows'
// indirect arguments.
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) PARTICLES_ACCESS buffer Indirect {
    uint vertexCount; uint instanceCount; uint firstVertex; uint firstInstance;
    uint pad0; uint pad1; uint pad2; uint pad3;
    uint casterVertexCount; uint casterCount; uint casterFirstVertex; uint casterFirstInstance;
#ifdef WATER_SPLIT
    uint belowVertices; uint belowCount; uint belowFirstVertex; uint belowFirstInstance;
#endif
} ae_Indirect[];
#define cmd ae_Indirect[AE_BUF(3)]

struct Spawn {
    vec4 posScale;
    uvec4 info; // effect (bit 16: on the ground; bit 17: the ground taken at age.yz), count, first index in this frame's spawns, seed
    vec4 age;   // x: seconds old at spawn (an effect started late); yz: where its ground is taken (bit 17)
};
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer Spawns { Spawn spawns[]; } ae_Spawns[];
#define spawns ae_Spawns[AE_BUF(4)].spawns
#ifdef PARTICLES_WRITE
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) buffer KeysTmp { uint keysTmp[]; } ae_KeysTmp[];
#define keysTmp ae_KeysTmp[AE_BUF(5)].keysTmp
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) buffer Histograms { uint histograms[]; } ae_Histograms[];
#define histograms ae_Histograms[AE_BUF(6)].histograms
#endif

// A particle's light from the clustered lights (particles_sim.comp, in
// Particle.info.w): the illuminance times the frame exposure (the value the
// scene stores, so the 10-bit x / (1 + x) range covers the displayed one),
// per channel in 10 bits.
uint packParticleLight(vec3 c) {
    uvec3 q = uvec3(round(clamp(c / (1.0 + c), 0.0, 1.0) * 1023.0));
    return q.r | (q.g << 10) | (q.b << 20);
}

vec3 unpackParticleLight(uint w) {
    vec3 x = min(vec3(uvec3(w, w >> 10, w >> 20) & 1023u) / 1023.0, vec3(1022.0 / 1023.0));
    return x / (1.0 - x);
}

uint hash(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

float rand01(inout uint state) {
    state = hash(state + 0x9e3779b9u);
    return float(state >> 8) * (1.0 / 16777216.0);
}
