// Shared by the particle shaders (ae_render::particles).
//
// Sampled images are global (bindless.glsl, set 0). The handle table's
// slots follow the old bindings: 0..6 the pass's images, 7 the hills'
// shadows, 8 the heights, 9 the puff, 10 the pictures; samplers 0 nearest (depth and
// targets), 1 the puff's, 2 the terrain's linear.

#include "bindless.glsl"
// Buffers (table slots): 0 the frame block, 1 state, 2 keys, 3 indirect,
// 4 spawns, 5 keysTmp, 6 histograms, 7 the looks, 8 and 9 unused, 10 and 11 the packets'
// masks and puffs, 12 and 13 their
// targets as storage images, 14..16 the lights.
#define AE_LIGHT_BASE 14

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
    vec4 shadowOrigin[4];
    vec4 shadowScale[4];
    vec4 shadowLod;
    vec4 photometry;  // x: exposure, y: unused, z: sun lux, w: sky lux
    vec4 clouds;         // the clouds (clouds.glsl): cover, shadow, the base's height
    uvec4 cloudMap;      // their noise's and sampler's indices, the wind's offset (float bits)
    vec4 waterAbsorbs;   // rgb: a metre of water, as the bed's tint (src/params.rs)
    vec4 waterShallow;   // rgb: the water's own colour, cd/m2, shallow and deep
    vec4 waterDeep;
} ae_Frame[];
#define u ae_Frame[AE_BUF(0)]

// One particle: position and age; velocity and life (dead when age >=
// life); effect (and above it, in 8 bits each, its burst's seed and its turn to go
// where a burst is small on the screen, `standsFor`), seed, scale bits, light.
struct Particle {
    vec4 posAge;
    vec4 velLife;
    uvec4 info;
};

uint particleKind(Particle p) {
    return p.info.x & 0xffffu;
}

// How a particle is drawn: a soft puff, one that is a bloom source (either
// plus twice its picture, 0: the puff's own), a streak (how narrow it is, 0 to 1, taken off) or a splash (its seed, 0 to 15, twice
// and its age, 0 to 1, taken off).
const float LOOK_PUFF = 0.0, LOOK_EMISSIVE = 1.0, LOOK_STREAK = -2.0, LOOK_SPLASH = -4.0;
#include "wet.glsl"

// Of a look: whether it is a bloom source, and its picture, 0 for none.
bool lookGlows(float look) {
    return look > 0.5 && (uint(look + 0.5) & 1u) != 0u;
}

// A soft puff whose flames are its burst's ([`packThrown`]) has a little more look.
const float LOOK_THROWN = 0.25;
bool lookThrown(float look) {
    return look > 0.0 && fract(look) > 0.5 * LOOK_THROWN;
}

uint lookPicture(float look) {
    return look > 1.5 ? uint(look + 0.5) >> 1 : 0u;
}

// The pictures (the content's `particles`, PICTURE_SIDE square), a layer each.
#define picturesTex AE_S2D_ARRAY(10, 1)
// Their mips past the puff's (128 texels) of the same size on the screen.
const float PICTURE_LOD = 1.0;

// Where `q` of a particle's quad (up is +y) is in picture `picture`.
vec3 pictureAt(vec2 q, uint picture) {
    return vec3(q.x * 0.5 + 0.5, 0.5 - q.y * 0.5, float(picture - 1u));
}

// How a picture is shaded beyond its one colour, packed in a word (0: not):
// how much of its colour is by heat, how thin the picture is that has worn away
// by now, and the way to the sun in the picture, as long as its relief is strong.
uint packShade(float heat, float worn, vec2 sun) {
    if (heat <= 0.0 && worn <= 0.0 && dot(sun, sun) < 1e-6) {
        return 0u;
    }
    return (packUnorm4x8(vec4(heat, worn, 0.0, 0.0)) & 0xffffu) | (packSnorm4x8(vec4(0.0, 0.0, sun)) & 0xffff0000u);
}

vec2 shadeSun(uint shade) {
    return unpackSnorm4x8(shade).zw;
}

// How far toward the sun in the picture its thickness is compared.
const float SHADE_REACH = 0.16;

// The particle's colour (premultiplied) where its picture is `is` (how much is
// there, how hot that is: the same in a picture that does not tell them apart),
// and how much is there `sunward`, a little nearer the sun.
//
// By heat, what is hot is white and bright, what is thin is deep in colour
// and dark, and still hides what is behind it: soot. The hue is the colour's own,
// its channels to a power, so white is what any colour goes to.
vec4 pictureShade(vec4 color, vec2 q, vec2 is, float sunward, uint shade) {
    vec4 plain = color * is.x;
    if (shade == 0u) {
        return plain;
    }
    float v = is.x;
    vec2 of = unpackUnorm4x8(shade).xy;
    float worn = of.y;
    // Smoke breaks up where it is thin; fire thins out, with no edge to see.
    float edge = mix(0.12, 0.5, of.x);
    float least = mix(worn, worn * (1.0 + edge) - edge, of.x);
    float left = worn > 0.0 ? smoothstep(least, least + edge, v) : 1.0;
    plain *= left;
    vec2 sun = shadeSun(shade);
    float relief = length(sun);
    if (relief > 0.01) {
        float up = dot(q, sun) * 0.5 + (v - sunward) * 1.6 * relief;
        plain.rgb *= clamp(1.0 + up, 0.22, 1.9);
    }
    if (of.x > 0.0) {
        // (It cools as it wears, but less at its edge than it thins there: no dark rim.)
        float cold = 0.5 * worn;
        float hot = clamp((is.y - cold) / (1.0 - cold), 0.0, 1.0);
        float most = max(max(color.r, max(color.g, color.b)), 1e-6);
        vec3 hue = pow(max(color.rgb, 0.0) / most, vec3(mix(1.6, 0.6, hot * hot * hot)));
        vec4 fire = vec4(hue * most * (0.05 + 1.6 * hot * hot), color.a * smoothstep(0.02, 0.8, v)) * left;
        plain = mix(plain, fire, of.x);
    }
    return plain;
}

// The flames in a soft puff (0: none), packed in two words: how much of it is
// they, how many across its radius (or a metre, of those that stand in the air),
// how worn it is by now and how strong the finer ones are; how many they have
// risen by, its seed, and whether
// they stand in the air. (A puff of no picture has no other shading.)
const float MOST_RISEN = 64.0;
uint hash(uint x);
uvec2 packFlames(float much, float waves, float worn, float finer, float risen, uint seed, bool air) {
    uint a = max(uint(round(clamp(much, 0.0, 1.0) * 255.0)), 1u);
    uint b = uint(round(clamp(log2(waves) + 2.0, 0.0, 6.0) * (255.0 / 6.0)));
    uint c = uint(round(clamp(worn, 0.0, 1.0) * 1023.0)) | (uint(round(clamp(finer, 0.0, 1.0) * 63.0)) << 10);
    uint d = uint(round(clamp(risen / MOST_RISEN, 0.0, 1.0) * 65535.0));
    return uvec2(a | (b << 8) | (c << 16), d | ((seed & 0x7fffu) << 16) | (air ? 0x80000000u : 0u));
}

// Of a puff that is part of what one burst threw (`flames_thrown`), two words in
// place of packFlames's second, and one for its colour's: the way it was thrown
// (m/s, of a burst of size 1), how far what was thrown a metre a second faster is
// from it by now, the burst's seed, and how fast its fastest is.
//
// All that a burst throws at once is, `t` later, where it would be without weight,
// `reach` times its speed from where it was thrown, and lower by the same for all.
// So a pattern of the speeds is one pattern in space, whole across the puffs, that
// flies, spreads and falls as what was thrown does.
const float MOST_THROWN = 64.0;
uvec4 packThrown(uint first, vec3 thrown, float reach, uint seed, float fastest) {
    vec3 v = clamp(thrown / MOST_THROWN, -1.0, 1.0);
    return uvec4(first, packSnorm2x16(v.xy), packHalf2x16(vec2(reach, 0.0)) | (seed << 16), packSnorm2x16(vec2(v.z, fastest / MOST_THROWN)));
}

// Its colour in two words, and back: with the last two they fit in the packets' colour.
uvec2 packThrownColor(vec4 color) {
    // (What is brighter than a half can hold is white by far.)
    float most = max(color.r, max(color.g, color.b));
    color.rgb *= min(1.0, 60000.0 / max(most, 1e-6));
    return uvec2(packHalf2x16(color.rg), packHalf2x16(color.ba));
}

vec4 unpackThrownColor(uvec2 w) {
    return vec4(unpackHalf2x16(w.x), unpackHalf2x16(w.y));
}

// The pixels that a metre at `far` from the eye is high (whatever the camera's
// pitch: the second row's length is the projection's scale).
float pixelsPerMetre(float far) {
    return 0.5 * length(vec3(u.viewProj[0][1], u.viewProj[1][1], u.viewProj[2][1])) / (max(far, 1e-3) * u.step.w);
}

// How fast (m/s) what is in the middle of a burst is, where the threads do not
// yet part, and how many of them there are along one for each m/s.
const float THREAD_CORE = 2.0, THREAD_ALONG = 0.09;

#define PLASMA_NOISE AE_S2D(11, 3)
#include "plasma_noise.glsl"

// Water that a burst threw, in a soft puff ([`packThrown`]): threads that run out
// from where it was thrown, torn the more the older. Its light is of the whole
// burst's shape and its threads', so that no puff shows.
vec4 thrownIn(vec4 color, vec2 q, vec3 centre, float radius, uvec4 flames) {
    float much = float(flames.x & 0xffu) / 255.0;
    float waves = exp2(float((flames.x >> 8) & 0xffu) * (6.0 / 255.0) - 2.0);
    float worn = float((flames.x >> 16) & 0x3ffu) / 1023.0;
    float finer = float(flames.x >> 26) / 63.0;
    float reach = unpackHalf2x16(flames.z & 0xffffu).x;
    float flames_age = reach;
    uint seed = hash(flames.z >> 16);
    float m = 1.0 - min(dot(q, q), 1.0);
    vec3 off = u.camRight.xyz * q.x + u.camUp.xyz * q.y - u.camForward.xyz * (0.8 * sqrt(m));
    vec2 last = unpackSnorm2x16(flames.w) * MOST_THROWN;
    vec3 v = vec3(unpackSnorm2x16(flames.y) * MOST_THROWN, last.x) + off * radius / reach;
    // So many threads a radian, and they are long.
    float speed = length(v);
    float across = 1.8 * waves / (speed + THREAD_CORE) + THREAD_ALONG;
    vec3 p = v * across + 100.0;
    float large = pixelsPerMetre(length(centre)) * reach / across;
    vec2 a = noise3(p, seed ^ 0x1fu);
    p += 0.5 * vec3(a.y - 0.5, 0.0, 0.5 - a.y);
    vec2 b = noise3(p * 2.17 + 31.0, seed ^ 0x77u) - 0.5;
    float third = finer * smoothstep(1.2, 3.0, large / 4.7), fourth = finer * smoothstep(1.2, 3.0, large / 10.3);
    float fine = third > 0.0 ? third * (noise3(p * 4.7 + 57.0, seed ^ 0x2du).x - 0.5) : 0.0;
    fine += fourth > 0.0 ? 0.7 * fourth * (noise3(p * 10.3 + 83.0, seed ^ 0x3bu).x - 0.5) : 0.0;
    // The threads widen as they fly, and come apart into finer ones, then into spray.
    float apart = smoothstep(0.3, 1.1, flames_age);
    float fifth = apart * finer * smoothstep(1.2, 3.0, large / 22.0);
    fine += fifth > 0.0 ? 0.6 * fifth * (noise3(p * 22.0 + 131.0, seed ^ 0x91u).x - 0.5) : 0.0;
    float torn = clamp(0.5 + mix(0.75, 0.3, apart) * (a.x - 0.5) + mix(0.5, 0.3, apart) * b.x + mix(0.55, 1.5, apart) * fine, 0.0, 1.0);
    // It gets farther one way than another: fingers, no dome.
    float far = noise3(v * (0.3 * waves / (speed + THREAD_CORE)) + 11.0, seed ^ 0x55u).x;
    float past = max(speed / last.y - mix(0.25, 1.05, far), 0.0);
    float left = m - much * (1.25 * (1.0 - torn) - 0.28) - 1.1 * worn * (1.25 - torn) - 1.6 * past * (1.2 - torn);
    float there = smoothstep(0.0, mix(0.5, 1.1, apart), left);
    vec3 out_ = normalize(vec3(v.x, 0.35 * speed + 0.5, v.z));
    float lit = 0.8 + 0.5 * dot(out_, u.sun.xyz) + 2.6 * (torn - 0.5);
    return vec4(color.rgb * clamp(lit, 0.3, 1.8), color.a) * there;
}

// The puff's colour (premultiplied) at `q` of its disc (the camera's axes),
// `centre` (from the eye, the world's axes) and `radius` its own. What is seen is
// a ball's near side, in a pattern in space: turning the camera turns the ball.
vec4 flamesIn(vec4 color, vec2 q, vec3 centre, float radius, uvec4 flames, bool glows) {
    if (flames.z != 0u) {
        return thrownIn(color, q, centre, radius, flames);
    }
    float much = float(flames.x & 0xffu) / 255.0;
    float waves = exp2(float((flames.x >> 8) & 0xffu) * (6.0 / 255.0) - 2.0);
    float worn = float((flames.x >> 16) & 0x3ffu) / 1023.0;
    float finer = float(flames.x >> 26) / 63.0;
    float risen = float(flames.y & 0xffffu) * (MOST_RISEN / 65535.0);
    float r2 = min(dot(q, q), 1.0), m = 1.0 - r2;
    vec3 p = u.camRight.xyz * q.x + u.camUp.xyz * q.y - u.camForward.xyz * (0.8 * sqrt(m));
    uint seed = 0u;
    // The pixels one is large.
    float large = pixelsPerMetre(length(centre)) / waves;
    if ((flames.y & 0x80000000u) != 0u) {
        p = (u.camPos.xyz + centre + p * radius) * waves;
    } else {
        seed = hash((flames.y >> 16) & 0x7fffu);
        p = p * waves + 100.0;
        large *= radius;
    }
    // Drawn out along the way they rise.
    p.y = p.y * 0.62 - risen;
    vec2 bend = noise3(p * 0.55 + 7.0, seed ^ 0xa3u) * 2.0 - 1.0;
    p += vec3(bend.x, 0.4 * (bend.x - bend.y), bend.y) * 0.75;
    vec2 a = noise3(p, seed ^ 0x1fu);
    vec2 b = noise3(p * 2.17 + vec3(0.0, -0.8 * risen, 0.0) + 31.0, seed ^ 0x77u);
    // Two octaves finer, each where the pixels show it: strands that rise faster
    // than what they are in, and are bent by it.
    float third = finer * smoothstep(7.0, 16.0, large), fourth = finer * smoothstep(15.0, 34.0, large);
    if (third > 0.0) {
        vec3 r = vec3(p.x, 0.75 * p.y - 0.35 * risen, p.z) + 0.5 * vec3(b.x, 0.0, b.y);
        vec2 c = noise3(r * 4.7 + 57.0, seed ^ 0x2du) - 0.5;
        if (fourth > 0.0) {
            c += fourth * 0.75 * (noise3((r + 0.22 * vec3(c.x, 0.0, c.y)) * 10.3 + 83.0, seed ^ 0x3bu) - 0.5);
        }
        b += third * 1.5 * c;
    }
    float torn = 0.62 * a.x + 0.38 * b.x;
    // Thin sheets, where the noise crosses its middle.
    float sheet = 1.0 - min(abs(0.68 * a.y + 0.32 * b.y - 0.5) * 5.0, 1.0);
    // It is eaten from its edge, the more the older.
    float left = m - much * (1.25 * (1.0 - torn) - 0.28) - 1.1 * worn * (1.25 - torn);
    float there = smoothstep(0.0, mix(0.8, 0.42, much), left);
    if (!glows) {
        // Smoke: the ball's own side of the sun, and its billows'.
        vec3 out_ = u.camRight.xyz * q.x + u.camUp.xyz * q.y - u.camForward.xyz * sqrt(m);
        float lit = 1.0 + much * (0.55 * dot(out_, u.sun.xyz) + 2.0 * (torn - 0.5));
        return vec4(color.rgb * clamp(lit, 0.25, 1.9), color.a) * there;
    }
    float hot = clamp(0.95 * there * (0.42 + 0.75 * sheet) + 0.5 * (torn - 0.5), 0.0, 1.0);
    float most = max(max(color.r, max(color.g, color.b)), 1e-6);
    vec3 hue = pow(max(color.rgb, 0.0) / most, vec3(mix(1.5, 0.62, hot * hot)));
    vec4 fire = vec4(hue * most * (0.06 + 1.9 * hot * hot), color.a) * there;
    return mix(color * m * m, fire, min(4.0 * much, 1.0));
}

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
    uvec4 info; // effect (bit 16: on the ground; bit 17: the ground taken at age.yz; from bit 24: the share of them that start, 255 all), count, first index in this frame's spawns, seed
    vec4 age;   // x: seconds old at spawn (an effect started late); yz: where its ground is taken (bit 17); w: the cone's outer edge (a cosine)
    vec4 way;   // what they fly toward (unit); w: the cone's inner edge (a cosine; above 1: no cone, the look's `up` draws them there)
    vec4 vel;   // what they all have on top of their own velocity
};
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer Spawns { Spawn spawns[]; } ae_Spawns[];
#define spawns ae_Spawns[AE_BUF(4)].spawns
// What particles look like and do: per look (Particle.info.x), LOOK_VEC4S
// (EffectDef::words): colour at birth, colour at death, (size birth, size
// death, life min, life max), (speed min, speed max, up, spread), (gravity,
// drag, emissive, fade in), and (emission birth, emission death) in cd/m² for
// emissive ones, what they cover, their shape (0 puff, 1 streak, 2 splash);
// then two vec4s a curve (CURVE_*), (picture, turns least and most a second in
// radians, FACING_*), and what each particle's size and brightness are times:
// (size, and up to so much more, brightness, and up to so much more), and how its
// picture is shaded: (heat, wear, relief), shares ([`pictureShade`]), and how many
// versions of its picture there are, one after another (`lookVersion`), and the
// flames in it: (how much, how many across a radius or a metre, how many it rises
// by a second, how strong the finer ones are and 2 more if they stand in the air, 4
// if they are the burst's)
// ([`flamesIn`]).
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer Looks { vec4 looks[]; } ae_Looks[];
#define looks ae_Looks[AE_BUF(7)].looks
const uint LOOK_VEC4S = 18u;
const uint LOOK_TURN = 14u, LOOK_VARY = 15u, LOOK_SHADE = 16u, LOOK_FLAMES = 17u;
// How a particle's quad is turned: each its own way, upright, or along its way
// on the screen.
const float FACING_ANY = 0.0, FACING_UP = 1.0, FACING_WAY = 2.0;

// How a value gets from birth to death: 0 at birth's, 1 at death's. Up to 8
// points a curve, a word each (Curve::words): bit 29, the value in 13 bits, the
// time in 16. No points: straight.
const uint CURVE_COLOR = 6u, CURVE_OPACITY = 8u, CURVE_SIZE = 10u, CURVE_EMISSION = 12u;

vec2 curvePoint(uint w) {
    return vec2(float(w & 0xffffu) / 65535.0, float((w >> 16) & 0x1fffu) / 8191.0);
}

// How far along curve `curve` of the look at `e` is, `t` of the way through a life.
float curveAt(uint e, uint curve, float t) {
    uvec4 words = floatBitsToUint(looks[e + curve]);
    if (words.x == 0u) {
        return t;
    }
    vec2 last = curvePoint(words.x);
    if (t <= last.x) {
        return last.y;
    }
    for (uint i = 1u; i < 8u; ++i) {
        if (i == 4u) {
            words = floatBitsToUint(looks[e + curve + 1u]);
        }
        uint w = words[i & 3u];
        if (w == 0u) {
            break;
        }
        vec2 next = curvePoint(w);
        if (t < next.x) {
            return mix(last.y, next.y, (t - last.x) / (next.x - last.x));
        }
        last = next;
    }
    return last.y;
}

// Of the look at `e`, `t` of the way through a life: half its size (times the
// particle's scale), its colour and opacity, and its light (cd/m²).
float lookRadius(uint e, float t) {
    vec4 shape = looks[e + 2u];
    return 0.5 * mix(shape.x, shape.y, curveAt(e, CURVE_SIZE, t));
}

vec4 lookColor(uint e, float t) {
    float fadeIn = looks[e + 4u].w;
    vec4 born = looks[e], dying = looks[e + 1u];
    vec4 color = vec4(mix(born.rgb, dying.rgb, curveAt(e, CURVE_COLOR, t)), mix(born.a, dying.a, curveAt(e, CURVE_OPACITY, t)));
    color.a *= fadeIn > 0.0 ? clamp(t / fadeIn, 0.0, 1.0) : 1.0;
    return color;
}

float lookEmission(uint e, float t) {
    vec4 emission = looks[e + 5u];
    return mix(emission.x, emission.y, curveAt(e, CURVE_EMISSION, t));
}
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

// How the particle of seed `seed` is turned, `age` seconds old, unless along
// its way.
float lookAngle(uint e, uint seed, float age) {
    vec4 turn = looks[e + LOOK_TURN];
    float angle = turn.w == FACING_ANY ? float(seed & 0xffffu) * (6.2831853 / 65536.0) : 0.0;
    if (turn.y != 0.0 || turn.z != 0.0) {
        angle += mix(turn.y, turn.z, float(hash(seed) >> 16) / 65535.0) * age;
    }
    return angle;
}

// The picture of the particle of seed `seed` (0: none): of the versions there are,
// one is its own for life.
float lookVersion(uint e, uint seed) {
    float first = looks[e + LOOK_TURN].x;
    uint versions = uint(looks[e + LOOK_SHADE].w + 0.5);
    return versions > 1u ? first + float(hash(seed ^ 0x5bd1e995u) % versions) : first;
}

// How much larger or smaller than its fellows it is (not a wet one, whose size
// has the low bits of its seed), and the most that can be.
float lookVaries(uint e, uint seed) {
    vec4 vary = looks[e + LOOK_VARY];
    return vary.x + vary.y * float(seed >> 24) / 255.0;
}

float lookLargest(uint e) {
    vec4 vary = looks[e + LOOK_VARY];
    return max(1.0, vary.x + vary.y);
}
