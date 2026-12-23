// What lies past the map's edge (docs/map-edges.md): stand-ins to compare
// looks, not a finished design. The shapes off the map are analytic:
// the terrain's resolve tests each pixel's ray against them, up to the
// surface the visibility buffer holds (or without end over the sky), and
// the water's surface and wall drop their fragments behind them. Nothing
// writes depth, nothing off the map is shadowed or reflected, and the
// water stand-in is not the water pass's surface. The look is the frame's
// flags' bits 9..11 (`--set edges=N`, default 3):
//   0  none: nothing (the sky and its haze)
//   1  mirror: the map mirrored over each edge, fogged out
//   2  sea: endless water at the water level, the land's sides cut as cliffs
//   3  slab: a diorama, the land's sides cut down to a base under the map
//   4  dark: the last 300 m of the map dimmed, dark ground beyond
//   5  clouds: a deck of cloud under the map, the sides cut down into it
// Shading (edgeShade) needs the terrain's tileset: define EDGE_SHADE
// before including this file.
#ifndef MAP_EDGE_GLSL
#define MAP_EDGE_GLSL

#define EDGE_LOOK_NONE 0u
#define EDGE_LOOK_MIRROR 1u
#define EDGE_LOOK_SEA 2u
#define EDGE_LOOK_SLAB 3u
#define EDGE_LOOK_DARK 4u
#define EDGE_LOOK_CLOUDS 5u

uint edgeLook() { return (u.cfg.z >> 9u) & 7u; }

// What a ray meets off the map.
#define EDGE_NONE 0
#define EDGE_GROUND_HIT 1
#define EDGE_SIDE 2
#define EDGE_WATER 3
#define EDGE_DARK 4
#define EDGE_CLOUD 5

vec2 edgeExtent() { return u.map.xy * u.map.w; }

// Metres outside the map's rectangle (0 inside).
float edgeOutside(vec2 p) {
    vec2 E = edgeExtent();
    return length(max(max(-p, p - E), 0.0));
}

// Metres inside the map from its nearest edge.
float edgeInside(vec2 p) {
    vec2 E = edgeExtent();
    vec2 a = min(p, E - p);
    return min(a.x, a.y);
}

// The map folded back over its edges: a mirror on each side.
vec2 edgeFold(vec2 p) {
    vec2 E = edgeExtent();
    return E - abs(mod(p, 2.0 * E) - E);
}

// How far off the map the mirror reaches before the fog takes it.
float edgeReach() {
    vec2 E = edgeExtent();
    return 1.5 * max(E.x, E.y);
}

// The mirrored ground off the map.
float edgeGroundHeight(vec2 p) { return sampleHeight(edgeFold(p) / u.map.w); }

// The ray's span over the map's rectangle grown by `grow`, [tin, tout]
// (tin > tout: none).
vec2 edgeOverMap(vec3 eye, vec3 ray, float grow) {
    vec2 E = edgeExtent();
    vec2 r = vec2(abs(ray.x) < 1e-6 ? 1e-6 : ray.x, abs(ray.z) < 1e-6 ? 1e-6 : ray.z);
    vec2 a = (vec2(-grow) - eye.xz) / r;
    vec2 b = (E + grow - eye.xz) / r;
    vec2 lo = min(a, b), hi = max(a, b);
    return vec2(max(max(lo.x, lo.y), 0.0), min(hi.x, hi.y));
}

// The ray against the ground off the map, up to `reach` metres off it and
// `tMax` along the ray.
bool edgeMarch(vec3 eye, vec3 ray, float reach, float tMax, out float tHit) {
    tHit = -1.0;
    vec2 over = edgeOverMap(eye, ray, 0.0);
    vec2 box = edgeOverMap(eye, ray, reach);
    if (box.x > box.y) return false;
    float lo = u.height.y - 1.0;
    float hi = u.height.y + u.height.x + 1.0;
    // Metres a metre: the mirrored mesas' cliffs are steeper than 2, which
    // far off let the march step through them to the water behind.
    float slope = 4.0;
    float rate = max(-ray.y, 0.0) + slope * length(ray.xz);
    float end = min(box.y, tMax);
    float t = box.x, prev = box.x;
    for (int i = 0; i < 240; i++) {
        if (t >= over.x && t <= over.y) {
            t = over.y + 0.5; // over the map, which the ray did not meet
        }
        if (t > end) return false;
        vec3 p = eye + ray * t;
        if ((ray.y <= 0.0 && p.y < lo) || (ray.y >= 0.0 && p.y > hi)) return false;
        float gap = p.y - edgeGroundHeight(p.xz);
        if (gap < 0.0) {
            float a = prev, b = t;
            for (int k = 0; k < 7; k++) {
                float m = 0.5 * (a + b);
                vec3 q = eye + ray * m;
                if (q.y - edgeGroundHeight(q.xz) < 0.0) b = m; else a = m;
            }
            tHit = b;
            return b < tMax;
        }
        prev = t;
        t += max(gap / max(rate, 1e-3), 0.5 + t * 0.001);
    }
    return false;
}

// The nearest hit on the map's sides, upright from `base` up to the
// ground's edge, seen from outside the map.
float edgeSideHit(vec3 eye, vec3 ray, float base, out vec3 n) {
    vec2 E = edgeExtent();
    float best = -1.0;
    n = vec3(0.0, 1.0, 0.0);
    for (int axis = 0; axis < 2; axis++) {
        for (int s = 0; s < 2; s++) {
            float plane = s == 0 ? 0.0 : (axis == 0 ? E.x : E.y);
            float dir = s == 0 ? -1.0 : 1.0; // outward
            float e = axis == 0 ? eye.x : eye.z;
            float r = axis == 0 ? ray.x : ray.z;
            if ((e - plane) * dir <= 0.0 || r * dir >= 0.0) continue;
            float t = (plane - e) / r;
            vec3 q = eye + ray * t;
            float along = axis == 0 ? q.z : q.x;
            if (along < 0.0 || along > (axis == 0 ? E.y : E.x)) continue;
            vec2 at = axis == 0 ? vec2(plane, along) : vec2(along, plane);
            if (q.y > sampleHeight(at / u.map.w) || q.y < base) continue;
            if (best < 0.0 || t < best) {
                best = t;
                n = axis == 0 ? vec3(dir, 0.0, 0.0) : vec3(0.0, 0.0, dir);
            }
        }
    }
    return best;
}

float edgeDeckLevel() { return u.height.y - 40.0; }

// What the ray meets off the map before `tMax` (EDGE_NONE: nothing), how
// far along it, and for a side its outward normal.
int edgeHit(vec3 eye, vec3 ray, float tMax, out float tHit, out vec3 n) {
    tHit = -1.0;
    n = vec3(0.0, 1.0, 0.0);
    uint look = edgeLook();
    if (look == EDGE_LOOK_NONE) return EDGE_NONE;
    bool water = u.water.y > 0.5;
    int kind = EDGE_NONE;
    if (look == EDGE_LOOK_MIRROR) {
        float reach = edgeReach();
        float t;
        if (edgeMarch(eye, ray, reach, tMax, t)) {
            tHit = t;
            kind = EDGE_GROUND_HIT;
        }
        if (water && ray.y < 0.0) {
            float tw = (u.water.x - eye.y) / ray.y;
            vec3 pw = eye + ray * tw;
            float d = edgeOutside(pw.xz);
            if (tw > 0.0 && tw < tMax && d > 0.0 && d < reach && (tHit < 0.0 || tw < tHit)) {
                tHit = tw;
                // Ground above the water here: the march stepped through it
                // (a thin ridge far off). Shade the ground, not the water.
                kind = edgeGroundHeight(pw.xz) < u.water.x ? EDGE_WATER : EDGE_GROUND_HIT;
            }
        }
        return kind;
    }
    float level;
    int planeKind;
    if (look == EDGE_LOOK_SEA) {
        level = water ? u.water.x : u.height.y;
        planeKind = EDGE_WATER;
    } else if (look == EDGE_LOOK_SLAB) {
        level = u.height.y - 80.0;
        planeKind = EDGE_NONE;
    } else if (look == EDGE_LOOK_DARK) {
        level = u.height.y;
        planeKind = EDGE_DARK;
    } else {
        level = edgeDeckLevel();
        planeKind = EDGE_CLOUD;
    }
    float tf = edgeSideHit(eye, ray, level, n);
    if (tf > 0.0 && tf < tMax) {
        tHit = tf;
        kind = EDGE_SIDE;
    }
    if (planeKind != EDGE_NONE && ray.y < 0.0) {
        float tp = (level - eye.y) / ray.y;
        vec3 pp = eye + ray * tp;
        if (tp > 0.0 && tp < tMax && edgeOutside(pp.xz) > 0.0 && (tHit < 0.0 || tp < tHit)) {
            tHit = tp;
            kind = planeKind;
        }
    }
    return kind;
}

// The water's wall at the map's far sides is not drawn: the outside goes
// on past them (mirror, sea, clouds).
bool edgeHidesFarWall() {
    uint look = edgeLook();
    return look == EDGE_LOOK_MIRROR || look == EDGE_LOOK_SEA || look == EDGE_LOOK_CLOUDS;
}

// How much light the mirrored ground keeps (the boundary's cue).
float edgeOutsideDim(float d) { return mix(1.0, 0.6, smoothstep(0.0, 400.0, d)); }

// How much light the map keeps near its edge (dark; the terrain and the
// water's surface).
float edgeDim(vec2 p) {
    return edgeLook() == EDGE_LOOK_DARK ? mix(0.15, 1.0, smoothstep(0.0, 300.0, edgeInside(p))) : 1.0;
}

#ifdef EDGE_SHADE
// The map's own material at `q` (world xz), projected at `P`.
void edgeMaterial(vec2 q, vec3 P, vec3 n, float footprint, out vec3 albedo, out vec3 normal, out float rough,
                  out float spec) {
    if ((u.cfg.z & FLAG_TILESET) != 0u) {
        Surface ts = tileset(q / u.map.w, P.y, P, vec3(footprint, 0.0, 0.0), vec3(0.0, 0.0, footprint), n);
        albedo = ts.albedo;
        normal = ts.normal;
        rough = ts.roughness;
        spec = ts.specular;
    } else {
        albedo = vec3(0.36, 0.33, 0.30);
        normal = n;
        rough = 0.85;
        spec = 1.0;
    }
}

vec3 edgeSunlight() { return aeUnitTint(AE_SUN_TINT, u.photometry.y > 0.5) * u.photometry.z; }

// Sun and sky on a surface, no shadows.
vec3 edgeLit(vec3 albedo, vec3 n, vec3 V, float rough, float spec) {
    vec3 L = normalize(u.sun.xyz);
    vec3 sunlight = edgeSunlight();
    SurfaceBRDF s = SurfaceBRDF(albedo, vec3(0.04), max(rough, 0.04), 0.0, spec);
    return brdfLight(s, n, V, L, sunlight) + brdfSky(s, n, V, L, sunlight, sunlight, u.fog.rgb, u.photometry, u.sky);
}

// Open water: the deep water's in-scatter under the sky's Fresnel mirror,
// with a slow swell in the normal so the mirror is not glass.
vec3 edgeWater(vec3 P, vec3 ray) {
    bool wide = u.photometry.y > 0.5;
    vec3 deep = aeToWorking(vec3(786.0, 3146.0, 4719.0), wide);
    vec2 w = P.xz * 0.02 + vec2(u.water.w * 0.05, u.water.w * 0.03);
    vec3 n = normalize(vec3(valueNoise(w) - 0.5, 6.0, valueNoise(w.yx * 1.7 + 3.1) - 0.5));
    vec3 r = reflect(ray, n);
    r.y = abs(r.y);
    vec3 sky = daylight(r, u.sun.xyz, u.fog.rgb, u.photometry, false);
    float c = clamp(dot(-ray, n), 0.0, 1.0);
    float F = 0.02 + 0.98 * pow(1.0 - c, 5.0);
    return mix(deep, sky, F);
}

// A deck of cloud seen from above.
vec3 edgeDeck(vec3 P) {
    vec2 q = P.xz + vec2(u.water.w * 4.0, u.water.w * 1.5);
    float f = 0.5 * valueNoise(q / 420.0) + 0.3 * valueNoise(q / 140.0 + 7.0) + 0.2 * valueNoise(q / 45.0 + 13.0);
    vec3 E = edgeSunlight() * (max(normalize(u.sun.xyz).y, 0.0) / AE_PI) + u.fog.rgb;
    return E * 0.85 * (0.62 + 0.38 * f);
}

// What the ray meets off the map before `tMax`, as radiance (before the
// exposure), fogged.
bool edgeShade(vec3 eye, vec3 ray, float tMax, out vec3 color) {
    color = vec3(0.0);
    float tHit;
    vec3 n;
    int kind = edgeHit(eye, ray, tMax, tHit, n);
    if (kind == EDGE_NONE) return false;

    uint look = edgeLook();
    vec2 E = edgeExtent();
    vec3 P = eye + ray * tHit;
    vec3 V = -ray;
    float d = edgeOutside(P.xz);
    float footprint = tHit / max(u.lod.y, 1.0);
    vec3 albedo, normal;
    float rough, spec;
    if (kind == EDGE_GROUND_HIT) {
        // The normal from the ground's own heights; the materials of the
        // mirrored map.
        float e = max(footprint, 4.0);
        float hx = edgeGroundHeight(P.xz - vec2(e, 0.0)) - edgeGroundHeight(P.xz + vec2(e, 0.0));
        float hz = edgeGroundHeight(P.xz - vec2(0.0, e)) - edgeGroundHeight(P.xz + vec2(0.0, e));
        vec3 ng = normalize(vec3(hx, 2.0 * e, hz));
        edgeMaterial(edgeFold(P.xz), P, ng, footprint, albedo, normal, rough, spec);
        color = edgeLit(albedo, normal, V, rough, spec) * edgeOutsideDim(d);
    } else if (kind == EDGE_SIDE) {
        // The map's own rock at the edge, darker down the cut.
        vec2 q = clamp(P.xz, vec2(0.0), E);
        edgeMaterial(q, P, n, footprint, albedo, normal, rough, spec);
        float below = sampleHeight(q / u.map.w) - P.y;
        color = edgeLit(albedo, normal, V, rough, spec) * mix(1.0, 0.45, smoothstep(0.0, 120.0, below));
        if (look == EDGE_LOOK_DARK) {
            color *= 0.12;
        } else if (look == EDGE_LOOK_CLOUDS) {
            color = mix(color, edgeDeck(P), smoothstep(45.0, 0.0, P.y - edgeDeckLevel()));
        }
    } else if (kind == EDGE_WATER) {
        color = edgeWater(P, ray) * (look == EDGE_LOOK_MIRROR ? edgeOutsideDim(d) : 1.0);
    } else if (kind == EDGE_DARK) {
        color = groundRadiance(u.sun.xyz, edgeSunlight(), u.fog.rgb, u.photometry) * 0.06;
    } else {
        color = edgeDeck(P);
    }
    float fogged = fogAmount(tHit);
    if (look == EDGE_LOOK_MIRROR) {
        // Into the haze from 2.5 km off the map, farther as the camera pulls
        // back (so the zoomed-out view keeps a wide soft rim, not a ring).
        float fadeFrom = max(2500.0, 0.35 * length(eye - vec3(E * 0.5, 0.0).xzy));
        fogged = max(fogged, smoothstep(fadeFrom, min(2.0 * fadeFrom, edgeReach()), d));
    }
    color = mix(color, u.fog.rgb, fogged);
    return true;
}
#endif

#endif
