// The fog of war's looks, what the scene and the exposure meter share: the
// field (vision_field.comp) as shares, and how much light each look leaves.
// The overlays (hatching, radar's outline, the cloud bank) are the scene's
// (terrain_shading.glsl).
#ifndef FOG_FIELD_GLSL
#define FOG_FIELD_GLSL

// How far from an edge the field measures, metres (vision.rs's REACH).
#define FOG_REACH 64.0

// src/vision.rs's Look. 0 is the original shading by the bit planes.
#define FOG_SOFT 1
#define FOG_TACTICAL 2
#define FOG_CLOUDS 3
// FOG_CLOUDS with billows that change; every look from FOG_CLOUDS on has the bank.
#define FOG_LIVING 4

// The cloud bank's baked billows (fog_bank_bake.comp): lattice cells the
// texture repeats over, texels a cell (vision.rs's BANK_PERIOD and
// BANK_SIDE), and the range of the height differences in its green.
#define FOG_BANK_PERIOD 16
#define FOG_BANK_TEXELS 64.0
#define FOG_BANK_LIT 0.5

struct FogOfWar {
    float sight, seen, radar;    // shares, 0..1
    float sightD, seenD, radarD; // metres inside (negative: outside)
};

// The field's value `d` as shares. `pixel`: metres a pixel covers, the
// least an edge may take.
FogOfWar fogOfWar(vec3 d, int look, float pixel) {
    vec2 soft = look == FOG_SOFT ? vec2(36.0, 44.0) : look == FOG_TACTICAL ? vec2(4.0, 14.0) : vec2(12.0, 24.0);
    soft = max(soft, vec2(pixel));
    FogOfWar f;
    f.sightD = d.x;
    f.seenD = d.y;
    f.radarD = d.z;
    f.sight = smoothstep(-soft.x, soft.x, d.x);
    f.seen = smoothstep(-soft.y, soft.y, d.y);
    f.radar = smoothstep(-soft.x, soft.x, d.z);
    return f;
}

// The share of the light left.
float fogDim(FogOfWar f, int look) {
    float dim;
    if (look == FOG_SOFT) {
        dim = mix(mix(0.17, 0.27, f.radar), mix(0.40, 0.52, f.radar), f.seen);
    } else if (look == FOG_TACTICAL) {
        dim = mix(mix(0.20, 0.33, f.radar), mix(0.42, 0.60, f.radar), f.seen);
        // The edge of sight sits on a faint shadow.
        dim *= 1.0 - 0.25 * exp(min(f.sightD, 0.0) / 22.0);
    } else {
        dim = mix(0.26, mix(0.48, 0.62, f.radar), f.seen);
    }
    return mix(dim, 1.0, f.sight);
}

#endif
