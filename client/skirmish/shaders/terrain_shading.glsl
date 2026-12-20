// Shading helpers shared by the terrain and the water surface (both
// include terrain_common.glsl first): the hills' and the units' shadows, fog of war,
// distance fog, noise.

// The hills' shadow (src/terrain/sun.rs), per heightmap corner: the lit
// height (r: the whole sun's disc shows above it) and the umbra's (g: none
// below; equal with a point sun).
#define sunShadowTex AE_S2D(6, 1)

#include "unit_shadows.glsl"
#include "clouds.glsl"

// Sunlight reaching world point p (normal n) past the units; `tint` past
// the particles. Handles: the units' shadow map 7 with the comparison
// sampler 4, the particles' coloured shadows 8 with sampler 3 (each a
// 1x1 stand-in when off). The terrain's shading from the visibility buffer
// (RESOLVE) reads the sun mask instead (terrain.frag).
#ifndef RESOLVE
float unitSunAt(vec3 p, vec3 n, out vec3 tint) {
    float radius;
    uint status;
    vec3 weights;
    return unitShadowAt(AE_IMAGE(7), AE_SAMPLER(4), AE_IMAGE(8), AE_SAMPLER(3), u.unitShadowAxes, u.unitShadowOrigin, u.unitShadowScale,
                        u.unitShadowLod, normalize(u.sun.xyz), p, (u.viewProj * vec4(p, 1.0)).w, n, false, tint,
                        radius, status, weights);
}
#endif

// Where the units' shadow is looked up for the ground drawn at `world`:
// the bilinear ground under it (what the hills' shadow heights and the
// units' feet are measured against), not the LOD mesh's height, held
// within the margin the page requests allow; the terrain's shading and the
// sun mask (sun_mask.comp) alike.
vec3 unitShadowReceiver(vec3 world) {
    float ground = sampleHeight(world.xz / u.map.w);
    float margin = shadowTerrainHeightMargin(u.unitShadowOrigin[UNIT_CASCADES - 1].w);
    return vec3(world.x, clamp(ground, world.y - margin, world.y + margin), world.z);
}

// Sunlight reaching height `y` over world point `xz` past the hills and
// the clouds. Past the hills: 1 at
// the lit height and above, 0 a metre or so (a third of a cell on coarse
// maps) under the umbra's. With FLAG_SHADOWS off, 1.
float sunAt(vec2 xz, float y) {
    float clouds = cloudSunAt(u.clouds, u.cloudMap, u.sun.xyz, vec3(xz.x, y, xz.y));
    if ((u.cfg.z & FLAG_SHADOWS) == 0u) {
        return clouds;
    }
    vec2 s = textureLod(sunShadowTex, (xz / u.map.w + 0.5) * u.height.zw, 0.0).rg;
    return clouds * (1.0 - smoothstep(0.0, max(1.0, 0.8 * u.map.w) + (s.x - s.y), s.x - y));
}

// Vision (fog of war): two bit planes over the vision grid, line of sight
// then explored, rows of u.vision.w words.
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer VisionBuf { uint vision[]; } ae_VisionBuf[];
// Not `vision`: the frame block has a member of that name.
#define visionPlanes ae_VisionBuf[AE_BUF(7)].vision

// 1 in line of sight, 0.5 explored, 0.2 never seen; cells off the grid read
// as the nearest edge cell (the blend reaches half a cell past the map).
float visionCell(ivec2 c) {
    c = clamp(c, ivec2(0), ivec2(u.vision.xy) - 1);
    uint stride = uint(u.vision.w);
    uint i = uint(c.y) * stride + uint(c.x) / 32u;
    uint bit = 1u << (uint(c.x) % 32u);
    if ((visionPlanes[i] & bit) != 0u) {
        return 1.0;
    }
    return (visionPlanes[stride * uint(u.vision.y) + i] & bit) != 0u ? 0.5 : 0.2;
}

// Bilinear over the four nearest cells, so 32 m cells do not show as blocks.
float visionAt(vec2 world) {
    vec2 p = world / u.vision.z - 0.5;
    ivec2 c = ivec2(floor(p));
    vec2 f = fract(p);
    float a = mix(visionCell(c), visionCell(c + ivec2(1, 0)), f.x);
    float b = mix(visionCell(c + ivec2(0, 1)), visionCell(c + ivec2(1, 1)), f.x);
    return mix(a, b, f.y);
}

#include "fog_field.glsl"
// The main view's passes have a pipeline a look (fog_look.comp, fog_clouds.comp).
#ifndef FOG_LOOK
#define FOG_LOOK int(u.fogLook.x)
#endif
#define fogFieldTex sampler2D(ae_images[AE_BUF(14)], ae_samplers[AE_SAMPLER(1)])

vec3 fogFieldAt(vec2 world) {
    return textureLod(fogFieldTex, world / (u.vision.xy * u.vision.z), 0.0).xyz;
}

// Dimmed by the vision at `world`; out of sight also loses colour, so it
// reads as remembered, not dark. Exactly `color` in line of sight. Light
// only: no overlay (applyVision draws those).
vec3 dimVision(vec3 color, vec2 world) {
    const vec3 LUMA = vec3(0.3, 0.59, 0.11);
    if (FOG_LOOK == 0) {
        float v = visionAt(world);
        color *= v;
        return mix(vec3(dot(color, LUMA)), color, 0.4 + 0.6 * v);
    }
    FogOfWar f = fogOfWar(fogFieldAt(world), FOG_LOOK, 0.0);
    color *= fogDim(f, FOG_LOOK);
    float keep = FOG_LOOK == FOG_SOFT ? 0.45 : FOG_LOOK == FOG_TACTICAL ? 0.15 : 0.40;
    vec3 coolness = FOG_LOOK == FOG_SOFT ? vec3(1.0) : FOG_LOOK == FOG_TACTICAL ? vec3(0.82, 1.0, 1.17) : vec3(0.88, 1.0, 1.12);
    return mix(mix(vec3(dot(color, LUMA)), color, keep) * coolness, color, f.sight);
}

// Share of the fog colour at distance `dist`.
float fogAmount(float dist) {
    return 1.0 - exp(-pow(dist * u.fog.w, 1.5));
}

float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

// Smooth value noise in 0..1.
//
// The corners are built from integers: hash12 turns an ulp of its input
// into about 1e-4 of output per unit of magnitude, and with float corners
// the compiler may fold `(i + 1) * 0.1031` differently in the two cells
// that share a lattice line, so they disagreed on its corners and the
// noise stepped along it (a straight seam across the seabed's weed beds,
// where the lattice coordinates reach a thousand).
float valueNoise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    vec2 t = f * f * (3.0 - 2.0 * f);
    ivec2 k = ivec2(i);
    float a = hash12(vec2(k)), b = hash12(vec2(k + ivec2(1, 0))), c = hash12(vec2(k + ivec2(0, 1))),
          d = hash12(vec2(k + ivec2(1, 1)));
    return mix(mix(a, b, t.x), mix(c, d, t.x), t.y);
}

// Three independent ones, for little more than the price of one.
vec3 hash32(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yxz + 33.33);
    return fract((p3.xxy + p3.yzz) * p3.zyx);
}

vec3 valueNoise3(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    vec2 t = f * f * (3.0 - 2.0 * f);
    ivec2 k = ivec2(i);
    vec3 a = hash32(vec2(k)), b = hash32(vec2(k + ivec2(1, 0))), c = hash32(vec2(k + ivec2(0, 1))),
         d = hash32(vec2(k + ivec2(1, 1)));
    return mix(mix(a, b, t.x), mix(c, d, t.x), t.y);
}

#ifdef PHOTOMETRY_GLSL
// ---------------------------------------------------------------------------
// The fog of war's overlays (looks B to D; radar's fill in every look)
// ---------------------------------------------------------------------------

#define fogBankTex sampler2D(ae_images[AE_BUF(15)], ae_samplers[AE_SAMPLER(2)])

// The bank's billows at `q` (lattice cells) and mip `lod`: their height, and
// how much higher than a step toward the sun.
vec2 fogBankAt(vec2 q, float lod) {
    vec2 bank = textureLod(fogBankTex, q / float(FOG_BANK_PERIOD), lod).xy;
    return vec2(bank.x, (bank.y - 0.5) * FOG_BANK_LIT);
}

// The bank of cloud over ground never seen (premultiplied): two layers over
// the ground, each where the eye's ray crosses it, so they part as the
// camera moves. The field at the layer's own point lets its edge billow.
// It lies in the lows: high ground stands out of it, darkly. The billows are
// baked (fog_bank_bake.comp); `pixel`: metres a pixel covers.
vec4 fogClouds(vec3 world, vec3 toEye, FogOfWar f, float pixel, bool wide) {
    vec2 lean = toEye.xz / max(toEye.y, 0.35);
    vec3 sun = aeUnitTint(AE_SUN_TINT, wide) * (u.photometry.z * max(normalize(u.sun.xyz).y, 0.1) / AE_PI);
    vec3 sky = aeUnitTint(AE_SKY_TINT, wide) * (u.photometry.w / AE_PI);
    float high = clamp((world.y - u.height.y) / max(u.height.x, 1.0), 0.0, 1.0);
    vec4 over = vec4(0.0);
    for (int i = 0; i < 2; i++) {
        float height = i == 0 ? 20.0 : 75.0;
        vec2 p = world.xz + lean * height;
        float beyond = -fogFieldAt(p).y;
        // Explored ground, further in than the tears below reach (their
        // noise adds at most 65 m): no cloud.
        if (beyond < -61.0) {
            continue;
        }
        float across = i == 0 ? 300.0 : 520.0;
        float lod = log2(max(pixel * FOG_BANK_TEXELS / across, 1.0));
        // Lattice cells a second. vision.rs's CLOCK_WRAP is a whole number
        // of repeats of each (a multiple of 0.001).
        vec2 drift = i == 0 ? vec2(0.006, 0.003) : vec2(0.010, 0.002);
        vec2 q = p / across + float(i) * 31.7;
        float time = u.fogLook.w;
        vec2 bank;
        if (FOG_LOOK == FOG_LIVING) {
            // Two copies sliding through each other: where heads meet a
            // cloud swells, where they part it sinks. Their mean drifts as
            // the still bank; its spread is brought back to one copy's.
            vec2 apart = i == 0 ? vec2(0.004, -0.006) : vec2(-0.005, 0.007);
            bank = fogBankAt(q + time * (drift + apart), lod) + fogBankAt(q + time * (drift - apart) + vec2(5.3, 9.7), lod);
            bank = (bank - vec2(1.0, 0.0)) * 0.707 + vec2(0.5, 0.0);
            bank.x = clamp(bank.x, 0.0, 1.0);
        } else {
            bank = fogBankAt(q + time * drift, lod);
        }
        float n = bank.x;
        // Torn at its edge, whole further in.
        float outside = beyond - 22.0 + (n - 0.5) * 130.0 * (1.0 - 0.75 * smoothstep(36.0, FOG_REACH, beyond));
        float a = smoothstep(-18.0, 26.0, outside);
        a *= i == 0 ? mix(0.94, 0.62, smoothstep(0.25, 0.8, high)) : 0.85 * smoothstep(0.44, 0.64, n);
        float lit = clamp(0.45 + bank.y * 5.5, 0.04, 1.3);
        vec3 c = aeToWorking(i == 0 ? vec3(0.085, 0.097, 0.12) : vec3(0.21, 0.225, 0.25), wide)
               * (sun * lit + sky * (0.35 + 0.8 * n));
        over = vec4(c * a, a) + over * (1.0 - a);
    }
    // Radar sees through it: the bank thins to a haze there.
    return over * mix(1.0, 0.5, f.radar);
}

// Stripes one apart at `x`, `pixel` a pixel's share of one: they fade to
// their mean before they would alias.
float fogStripe(float x, float pixel) {
    float phase = abs(fract(x) * 2.0 - 1.0);
    float blur = max(2.0 * pixel, 0.06);
    return mix(1.0 - smoothstep(0.36 - blur, 0.36 + blur, phase), 0.36, smoothstep(0.5, 1.2, blur));
}

// Where the looks over the ground at `world` are drawn: on the water over it,
// seen from above.
vec3 visionPoint(vec3 world) {
    vec3 toEye = u.camPos.xyz - world;
    if (u.water.y > 0.5 && world.y < u.water.x && u.camPos.y > u.water.x) {
        world += toEye * ((u.water.x - world.y) / toEye.y);
    }
    return world;
}

// The fog of war at `world` (a visionPoint), the direction to the eye from
// there, and the metres a pixel covers on level ground: the mean of along
// and across the view.
FogOfWar fogOfWarSeen(vec3 world, out vec3 toEye, out float pixel) {
    toEye = u.camPos.xyz - world;
    float dist = length(toEye);
    toEye /= max(dist, 1e-3);
    pixel = dist / max(u.lod.y, 1.0) / sqrt(max(abs(toEye.y), 0.1));
    return fogOfWar(fogFieldAt(world.xz), FOG_LOOK, pixel);
}

#ifdef FOG_CLOUDS_READ
// The bank at this pixel from fog_clouds.comp's image (the includer's).
vec4 fogCloudsRead();
#endif

// `color` (premultiplied by `alpha`) at `world` with the fog of war's look:
// dimVision and the overlays. They lie on the water over what is under it.
// `color` has its distance fog already: that fog greys the world, not what
// the player is told of it, or zoomed out it would wash the looks away (and
// the exposure meter, which divides by fogDim, would not undo the dimming).
vec3 applyVision(vec3 color, vec3 world, float alpha) {
    if (FOG_LOOK == 0) {
        return dimVision(color, world.xz);
    }
    world = visionPoint(world);
    color = dimVision(color, world.xz);
    vec3 toEye;
    float pixel;
    FogOfWar f = fogOfWarSeen(world, toEye, pixel);
    bool wide = u.photometry.y > 0.5;
    // White paper in the sun, the overlays' unit.
    float white = u.photometry.z / AE_PI;
    vec3 green = aeToWorking(vec3(0.16, 1.0, 0.56), wide) * white;

    if (FOG_LOOK == FOG_TACTICAL) {
        // Neither seen nor on radar: stripes fixed to the ground. Closer by,
        // new ones grow between them, so they stay fine on the screen.
        float octave = clamp(log2(distance(u.camPos.xyz, world) / 2200.0), -3.0, 1.0);
        float along = dot(world.xz, vec2(0.809, 0.588)) / (46.0 * exp2(floor(octave)));
        float stripe = mix(fogStripe(along, pixel / (46.0 * exp2(floor(octave)))),
                           fogStripe(along * 0.5, pixel / (92.0 * exp2(floor(octave)))), fract(octave));
        color *= 1.0 - 0.42 * stripe * (1.0 - f.sight) * (1.0 - f.radar);
    }
    if (FOG_LOOK >= FOG_CLOUDS && f.sight < 1.0) {
#ifdef FOG_CLOUDS_READ
        vec4 over = fogCloudsRead() * (1.0 - f.sight);
#else
        vec4 over = fogClouds(world, toEye, f, pixel, wide) * (1.0 - f.sight);
#endif
        color = color * (1.0 - over.a) + over.rgb * alpha;
    }
    if (FOG_LOOK != FOG_SOFT) {
        // Radar's outline, and a glow inside it that dies away.
        bool tactical = FOG_LOOK == FOG_TACTICAL;
        float width = max(tactical ? 1.8 : 3.5, pixel * (tactical ? 1.1 : 1.8));
        // It ends short of the field's reach, where all that is further off
        // measures the same: from afar the line would cover the whole map.
        float solid = min(width * 0.5, 0.35 * FOG_REACH);
        float end = min(solid + max(pixel, 0.5) * (tactical ? 1.0 : 3.0), 0.9 * FOG_REACH);
        float line = 1.0 - smoothstep(solid, end, abs(f.radarD));
        float glow = step(0.0, f.radarD) * exp(-f.radarD / 18.0) * (1.0 - f.sight);
        float strength = tactical ? 0.30 * line + 0.035 * glow : 0.13 * line + 0.05 * glow;
        color += green * (strength * mix(1.0, 0.6, f.sight) * alpha);
    }
    if (u.fogLook.y > 0.0) {
        // A radar is selected: its coverage fills, with rings going out.
        float from = distance(world.xz, u.fogPulse.xy);
        float ring = pow(0.5 + 0.5 * cos((from / 220.0 - u.fogLook.z * 0.45) * 2.0 * AE_PI), 7.0);
        ring *= smoothstep(u.fogPulse.z, u.fogPulse.z * 0.7, from);
        color += green * (u.fogLook.y * f.radar * (0.022 + 0.05 * ring) * alpha);
    }
    return color;
}
#endif
