// Decals (src/decals.rs), applied to the terrain's albedo, normal and
// surface material (roughness, metallic) before lighting.
// Needs terrain_common.glsl (u, heightTex).
//
// The buffer, in 32-bit words: a header (bucket mask, debug view, cell size as float
// bits, decal capacity), the decals (17 words each: centre x, z, half-sizes
// x, z, cos, sin, layer, opacity, start time, 1 / fade-in, end time (0:
// none), 1 / fade-out (0: none), glow, height range, 1 / glow life (0: no glow),
// blend (0 replace, 1 modulate, 2 a laser's burn, 3 a stain: its layer is its
// colour, its glow its seed), conservative clearance), one word
// per bucket of the spatial hash of world cells (first index << 8 | count),
// the index arena. Every group of 32 indices is followed by 64 masks,
// one per square of an 8x8 grid, with bit i set if decal i may reach that subcell.
// Lists of at most 16 are stored without masks (decals.rs write_block).

// Specialization constant 1: false compiles the decals out (the terrain
// pipeline used while there are none).
layout(constant_id = 1) const bool DECALS = false;
layout(constant_id = 2) const uint DECAL_RELIEF_MODE = 1u;
// Specialization constant 3, the scars' stage in the compute shading
// (terrain.frag's RESOLVE): 0 shades them inline; 1 leaves them out and
// marks a pixel that meets one (scarQueued, at its first scar candidate);
// 2 shades the pixels stage 1 queued, scars and all. Out of stage 1 the
// scar path's registers no longer limit every terrain pixel.
layout(constant_id = 3) const uint SCAR_STAGE = 0u;
bool scarQueued = false;

layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer DecalBuf { uint decalWords[]; } ae_DecalBuf[];
#define decalWords ae_DecalBuf[AE_BUF(8)].decalWords
#define decalAtlas AE_S2D_ARRAY(9, 5)
#define decalSurface AE_S2D_ARRAY(10, 5)
#define decalNormals AE_S2D_ARRAY(14, 5)
#define decalCones AE_S2D_ARRAY(15, 1)
#include "decal_relief.glsl"
#include "wet.glsl"

const uint DECAL_WORDS = 17u;
const uint RELIEF_DISABLED = 0u;
const uint RELIEF_CONE = 2u;
const float DEFAULT_HEIGHT_RATIO = 24.0 / 512.0;
// Metallic factor, texture metalness weight, minimum and maximum height.
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer DecalMaterialBuf { vec4 decalMaterials[]; } ae_DecalMaterialBuf[];
#define decalMaterials ae_DecalMaterialBuf[AE_BUF(9)].decalMaterials

vec4 decalFloats(uint at) {
    return uintBitsToFloat(uvec4(decalWords[at], decalWords[at + 1u], decalWords[at + 2u], decalWords[at + 3u]));
}

vec2 cmul(vec2 a, vec2 b) {
    return vec2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// A slope's lean: tan of half its angle, uphill. Flattening the tangent
// plane by the smallest rotation to level adds `dh * lean` to a plan vector
// of rise dh; with the ground's normal n it is -n.xz / (1 + n.y).
vec2 lean(vec2 g) {
    return g / (1.0 + sqrt(1.0 + dot(g, g)));
}

// Parallel transport from a slope of lean k0 to one of lean k1, in the
// levelled planes' coordinates (world xz): carrying a frame by the smallest
// rotation between the two normals turns it, against levelling each normal
// on its own, by twice this complex number's angle (the product of the
// rotations up -> n0 -> n1 -> up, which is a turn about up). Not a unit
// number (its length is under 2); the real part is over 0, since |k| < 1.
vec2 turnBetween(vec2 k0, vec2 k1) {
    return vec2(1.0 + dot(k0, k1), k0.y * k1.x - k0.x * k1.y);
}

// The rotation (cos, sin) of a half-turn number from turnBetween.
vec2 fullTurn(vec2 h) {
    return cmul(h, h) / dot(h, h);
}

// The corners of heightmap cell `cell`, in cells' widths: w (0, 0),
// z (1, 0), x (0, 1), y (1, 1).
vec4 cellCorners(vec2 cell) {
    return textureGather(heightTex, (cell + 1.0) * u.height.zw, 0) * (u.height.x / u.map.w);
}

// The ground's slope at `f` (0 to 1) in a cell of corners `q`: the bilinear
// surface's exact gradient (no filter weights, so it does not ramp over part
// of a cell).
vec2 cellSlope(vec4 q, vec2 f) {
    return vec2(mix(q.z - q.w, q.y - q.x, f.y), mix(q.x - q.w, q.y - q.z, f.x));
}

// The offset d (plan, world xz) of a point from a decal's centre c, unfolded
// over the ground (metres). The plan line from c to the point is cut where
// it crosses the heightmap's grid lines, the only places the bilinear
// ground folds, and each piece is flattened, isometrically, as the tangent
// plane at its middle. The pieces' frame is carried along the line from
// slope to slope (parallel transport), from the centre's slope on, so the
// result is exact over planar facets folded at any angle to each other, and
// the plan offset on flat ground. `turn` is the frame's turn at the point
// (cos, sin).
//
// Each point walks its own line, so two that pass a sharp corner on either
// side can arrive with different turns: the image tears behind the corner.
vec2 unfold(vec2 c, vec2 d, out vec2 turn) {
    vec2 x0 = c / u.map.w, dx = d / u.map.w;
    vec2 cell = floor(x0), end = floor(x0 + dx);
    vec2 way = vec2(greaterThanEqual(dx, vec2(0.0))) * 2.0 - 1.0;
    vec2 inv = 1.0 / max(abs(dx), vec2(1e-9));
    // Where along the line (0 to 1) each axis next meets a grid line.
    vec2 next = abs(cell + max(way, 0.0) - x0) * inv;
    // The lines crossed. A decal's radius is at most 32 m, so 48 is enough
    // for cells of 1 m; under 64, h's square cannot overflow.
    int n = min(int(abs(end.x - cell.x) + abs(end.y - cell.y)), 48);
    vec4 q = cellCorners(cell);
    vec2 sum = vec2(0.0), h = vec2(1.0, 0.0), k = lean(cellSlope(q, x0 - cell));
    float t0 = 0.0;
    for (int i = 0;; i++) {
        float t1 = i == n ? 1.0 : clamp(min(next.x, next.y), t0, 1.0);
        vec2 g = cellSlope(q, x0 + dx * (0.5 * (t0 + t1)) - cell);
        vec2 km = lean(g), s = d * (t1 - t0);
        h = cmul(h, turnBetween(k, km));
        sum += cmul(fullTurn(h), s + dot(g, s) * km);
        k = km;
        if (i == n) break;
        t0 = t1;
        vec2 hop = next.x < next.y ? vec2(1.0, 0.0) : vec2(0.0, 1.0);
        cell += way * hop;
        next += inv * hop;
        q = cellCorners(cell);
    }
    turn = fullTurn(cmul(h, turnBetween(k, lean(cellSlope(q, x0 + dx - cell)))));
    return sum;
}

// The colour of a black body at `t` kelvin, its brightness rising as t^4 (1 at
// 2500 K), as gamma-space values. The colour is our own cubic in 1000 / t,
// fitted from 1000 to 4500 K (within 0.5% from 1500 K) to Planck's law seen by
// the CIE 1931 observer (the analytic fit of Wyman, Sloan and Shirley, JCGT
// 2013) in Rec. 709 at unit luminance (tools/shaders/black_body.py). Cooler
// bodies keep the colour of 1000 K.
vec3 blackBody(float t) {
    float m = 1000.0 / max(t, 1000.0);
    vec3 colour = vec3(0.505, 1.033, 2.135)
        + m * (vec3(2.979, 0.062, -9.387) + m * (vec3(3.04, -2.274, 13.575) + m * vec3(-2.245, 1.332, -6.583)));
    float b = t / 2500.0;
    return max(colour, 0.0) * (b * b * b * b);
}

// Gamma 2.2 to linear of Recoil's `2 * decal * ground` (Blend::Modulate),
// with the decal's colour sampled linear: 2^2.2.
const float MODULATE = 4.594794;

// What the decals leave: the albedo, the shading normal, the surface
// material (roughness, metallic) and the glow (linear, added after
// lighting).
struct Decals { vec3 albedo; vec3 normal; float roughness; float metallic; float specular; vec3 glow; };

// What a laser burnt (decals.rs `Decals::burn`), `heat` hot (0 to 1) at `p`
// metres from the middle of its mark, which is half.x by half.y: white-hot
// along the line it took, orange and red beside it and as it cools.
vec3 burnGlow(vec2 p, vec2 half_, float heat, float mask) {
    vec2 off = vec2(max(abs(p.x) - (half_.x - half_.y), 0.0), p.y) / half_.y;
    float h = heat * (0.75 + 0.5 * mask) * exp(-11.0 * dot(off, off));
    vec3 c = mix(vec3(0.35, 0.008, 0.0), vec3(1.0, 0.2, 0.015), smoothstep(0.08, 0.45, h));
    return mix(c, vec3(1.0, 0.72, 0.3), smoothstep(0.5, 0.95, h)) * (2.6 * h * h + 0.35 * h);
}

vec3 decalTangentNormal(vec2 xy) {
    return vec3(xy, sqrt(max(0.0, 1.0 - dot(xy, xy))));
}

vec3 reorientDecalNormal(vec3 base, vec3 detail) {
    vec3 t = base + vec3(0.0, 0.0, 1.0);
    vec3 reflected = detail * vec3(-1.0, -1.0, 1.0);
    return normalize(t * (dot(t, reflected) / max(t.z, 1e-4)) - reflected);
}

// World x and z in the tangent plane of the ground's normal hn: turned by the
// shortest rotation from up to hn.
void decalGround(vec3 hn, out vec3 groundX, out vec3 groundZ) {
    vec2 k = hn.xz / (1.0 + hn.y);
    float xz = -hn.x * k.y;
    groundX = vec3(1.0 - hn.x * k.x, -hn.x, xz);
    groundZ = vec3(xz, -hn.z, 1.0 - hn.z * k.y);
}

// World point p (xz) in the decal a, b (-1 to 1 over its half-sizes), and the
// decal's x axis in the tangent plane there (`local`, of groundX, groundZ).
vec2 decalPoint(vec4 a, vec4 b, vec2 p, out vec2 local) {
    vec2 turn;
    vec2 un = unfold(a.xy, p - a.xy, turn);
    local = cmul(vec2(turn.x, -turn.y), b.xy);
    return vec2(dot(un, b.xy), dot(un, vec2(-b.y, b.x))) / a.zw;
}

// Local differential of the unfolded projection. Exact for a plane;
// the local slope approximates the full unfolded ray on curved ground.
void decalUvAxes(vec4 a, vec2 b, vec3 groundX, vec3 groundZ, out vec3 gradU, out vec3 gradV) {
    gradU = (b.x * groundX + b.y * groundZ) * (0.5 / a.z);
    gradV = (-b.y * groundX + b.x * groundZ) * (0.5 / a.w);
}

vec2 decalUvStep(vec3 step, vec3 gradU, vec3 gradV) {
    return vec2(dot(step, gradU), dot(step, gradV));
}

// x is fade-in, y is fade-out. Glow keeps its existing fade-in exemption.
vec2 decalFades(vec4 f, float time) {
    return vec2(f.y > 0.0 ? clamp((time - f.x) * f.y, 0.0, 1.0) : 1.0,
                f.w > 0.0 ? clamp((f.z - time) * f.w, 0.0, 1.0) : 1.0);
}

struct DecalTrace {
    ReliefHit hit;
    float quality;
    float depth;
    bool overlap;
};

// Smooth minimum of 1 and the safe scale. The shoulder starts fading
// before the requested ray would hit the limit.
float reliefLimit(float safeScale) {
    float shoulder = max(0.25 - abs(1.0 - safeScale), 0.0);
    return max(0.0, min(1.0, safeScale) - shoulder * shoulder);
}

float reliefDomainScale(vec2 uv, vec2 topOffset, vec2 bottomOffset) {
    vec2 negative = max(-min(topOffset, bottomOffset), 0.0);
    vec2 positive = max(max(topOffset, bottomOffset), 0.0);
    vec2 down = mix(vec2(2.0), 0.98 * uv / max(negative, 1e-8), greaterThan(negative, vec2(0.0)));
    vec2 up = mix(vec2(2.0), 0.98 * (1.0 - uv) / max(positive, 1e-8), greaterThan(positive, vec2(0.0)));
    vec2 limit = min(down, up);
    return min(limit.x, limit.y);
}

DecalTrace traceDecal(vec3 uv, vec2 gx, vec2 gy, vec2 bounds, float range, float clearance,
                      bool safeOverlap, float noV, vec3 tangentPerHeight, vec3 gradU, vec3 gradV) {
    DecalTrace result = DecalTrace(ReliefHit(uv.xy, 0.0, false, 0u), 0.0, 0.0, false);
    if (safeOverlap && clearance <= 0.0 && range > 0.0) {
        result.overlap = true;
        return result;
    }
    if (range <= 0.0 || isinf(range) || isnan(range) || bounds.x >= bounds.y
        || noV <= uintBitsToFloat(u.decalRelief.y)) return result;
    vec2 signedBounds = bounds - NEUTRAL_HEIGHT;
    float heightMax = max(abs(signedBounds.x), abs(signedBounds.y)) * range;
    vec2 uvPerHeight = decalUvStep(tangentPerHeight, gradU, gradV);
    float minDot = uintBitsToFloat(u.decalRelief.y);
    float quality = smoothstep(minDot, min(1.0, minDot + 0.25), noV);
    if ((u.decalRelief.x & 4u) != 0u) {
        float area = abs(determinant(mat2(gx, gy)));
        if (area <= 1e-12) return result;
        float pixels = length(inverse(mat2(gx, gy)) * (uvPerHeight * heightMax));
        quality *= smoothstep(u.effects.z, u.effects.w, pixels);
    }
    vec2 topOffset = uvPerHeight * (signedBounds.y * range * quality);
    vec2 bottomOffset = uvPerHeight * (signedBounds.x * range * quality);
    // Shorten the physical ray before either end can leave the texture.
    // Keep its intersections on the original bilinear heightfield.
    float domainScale = reliefLimit(reliefDomainScale(uv.xy, topOffset, bottomOffset));
    // Each cone proposal reaches at least the next cell wall. Budget
    // both UV axes plus the start/end cells and repeat visits in audits.
    vec2 cells = abs(topOffset - bottomOffset) * vec2(textureSize(decalSurface, 0).xy);
    float cellBudget = max(0.0, min(float(u.decalRelief.z), float(min(4u * u.decalRelief.z, 256u)) / 3.0) - 3.0);
    float travelCells = (cells.x + cells.y) * domainScale;
    quality *= domainScale * reliefLimit(cellBudget / max(travelCells, 1e-8));
    if (safeOverlap) {
        float shift = length(tangentPerHeight.xz) * heightMax * quality;
        if (shift >= clearance) {
            result.overlap = true;
            return result;
        }
        quality *= 1.0 - smoothstep(clearance * 0.7, clearance, shift);
    }
    result.quality = quality;
    if (quality <= 0.0) return result;
    // Fade the uniform ray amplitude, then trace the original canonical
    // heightfield. No spatial mask is baked into the intersection.
    float rayRange = quality * range;
    vec2 start = uv.xy + uvPerHeight * (signedBounds.y * rayRange);
    vec2 travel = uvPerHeight * ((bounds.x - bounds.y) * rayRange);
    result.hit = reliefTrace(ReliefRay(start, travel, bounds, rayRange), int(uv.z), u.decalRelief.z, u.decalRelief.w);
    if (result.hit.valid) {
        result.depth = clamp((signedBounds.y - result.hit.heightWorld / rayRange) / (bounds.y - bounds.x), 0.0, 1.0);
    }
    return result;
}

// Something wet lies on the ground at `p`: it spreads as it lands, shines, and
// dries dark from its edge.
void stain(inout Decals o, vec4 a, vec4 b, vec4 f, float seed, vec2 p, float time) {
    vec2 local, fades = decalFades(f, time);
    vec2 q = decalPoint(a, b, p, local);
    float r = max(abs(q.x), abs(q.y));
    if (r >= 1.0) return;
    float grown = 1.0 - (1.0 - fades.x) * (1.0 - fades.x);
    float thick = wetSplash(q / mix(0.45, 1.0, grown), 0.58, seed * 40.0) - 0.4 * (1.0 - fades.y);
    float cover = smoothstep(-0.02, 0.10, thick) * (1.0 - smoothstep(0.85, 1.0, r)) * b.w;
    if (cover <= 0.0) return;
    float wet = clamp(1.0 - (time - f.x) / max(f.z - f.x, 1e-3) * 1.6, 0.0, 1.0) * smoothstep(0.02, 0.2, thick);
    uint c = uint(b.z);
    vec3 colour = vec3(float(c >> 16u), float((c >> 8u) & 255u), float(c & 255u)) / 255.0;
    colour *= colour;
    // Thin, the ground shows through it.
    vec3 soaked = o.albedo * mix(vec3(0.5), colour / max(max(colour.r, max(colour.g, colour.b)), 1e-3), 0.6) * 0.5;
    o.albedo = mix(o.albedo, mix(soaked, colour * mix(0.55, 1.0, wet), smoothstep(0.0, 0.25, thick)), cover * mix(0.75, 0.95, wet));
    o.roughness = mix(o.roughness, 0.22, cover * wet);
    o.metallic *= 1.0 - cover;
    o.specular = mix(o.specular, 1.0, cover * wet);
}

// The decals over world point P (derivatives dPdx, dPdy; heightmap normal
// hn), oldest first so newer ones cover older, on `albedo`, the shading
// normal `n` and the surface's roughness and metallic.
//
// Each decal is unfolded over the ground: u is the length along the ground
// from its centre line along its x axis, v along its z axis (`unfold`), so
// a decal across a cliff's edge or into its foot continues onto the face.
// Its extent is the square in unfolded metres, faded over its last 15 %.
//
// Decal normals are blended in the terrain tangent frame. Glow (Recoil's
// scars) is the glow mask lit as a black body, hotter with the
// decal's glow, which fades linearly over its glow life, flickers near
// full, and is held to the centre.
Decals applyDecals(vec3 albedo, float roughness, float metallic, float specular, vec3 n, vec3 P,
                   vec3 dPdx, vec3 dPdy, vec3 hn, vec3 eye, uint debug, out vec3 debugColour) {
    Decals o = Decals(albedo, n, roughness, metallic, specular, vec3(0.0));
    const uint mode = DECAL_RELIEF_MODE;
    debugColour = vec3(0.0);
    vec3 scarNormal = vec3(0.0, 0.0, 1.0);
    uint mask = decalWords[0];
    float cellSize = uintBitsToFloat(decalWords[2]);
    ivec2 c = ivec2(floor(P.xz / cellSize));
    uint bucketsAt = 4u + DECAL_WORDS * decalWords[3];
    uint indexAt = bucketsAt + mask + 1u;
    uint entry = decalWords[bucketsAt + ((uint(c.x) * 73856093u ^ uint(c.y) * 19349663u) & mask)];
    uint first = entry >> 8u, count = entry & 255u;
    uint list = indexAt + first * 3u;
    uvec2 sub = uvec2(ivec2(floor(P.xz * (8.0 / cellSize)))) & 7u;
    uint subcell = sub.x + 8u * sub.y;
    float time = u.effects.x;
    float layers = float(textureSize(decalAtlas, 0).z);
    vec3 groundX, groundZ;
    decalGround(hn, groundX, groundZ);
    uint policy = u.decalRelief.x & 3u;
    float noV = 0.0;
    vec3 tangentPerHeight = vec3(0.0);
    if (mode == RELIEF_CONE && count > 0u) {
        vec3 V = normalize(eye - P);
        noV = dot(hn, V);
        if (noV > 0.0) tangentPerHeight = V / noV - hn;
    }
    DecalTrace dominant = DecalTrace(ReliefHit(vec2(0.0), 0.0, false, 0u), 0.0, 0.0, false);
    if (mode == RELIEF_CONE && policy == 1u && noV > uintBitsToFloat(u.decalRelief.y)) {
        // Experimental: the newest visible source at the original UV
        // supplies one common world displacement for every decal here.
        uint candidates = 0u;
        for (uint groups = (count + 31u) / 32u; groups != 0u || candidates != 0u;) {
            if (candidates == 0u) {
                --groups;
                candidates = count <= 16u ? (1u << count) - 1u : decalWords[list + groups * 96u + 32u + subcell];
                if (candidates == 0u) continue;
            }
            uint bit = uint(findMSB(candidates));
            candidates ^= 1u << bit;
            uint at = 4u + DECAL_WORDS * decalWords[list + groups * 96u + bit];
            vec4 a = decalFloats(at), b = decalFloats(at + 4u);
            vec2 dxz = P.xz - a.xy;
            if (dot(dxz, dxz) >= dot(a.zw, a.zw) || b.z >= layers || b.w <= 0.0) continue;
            vec2 bounds = decalMaterials[uint(b.z)].zw;
            if (bounds.x >= bounds.y) continue;
            vec2 local;
            vec2 q = decalPoint(a, b, P.xz, local);
            if (max(abs(q.x), abs(q.y)) >= 1.0) continue;
            vec3 uv = vec3(q * 0.5 + 0.5, b.z);
            vec2 fades = decalFades(decalFloats(at + 8u), time);
            // Fix the winner in world space even as the texture footprint
            // and its filtered alpha change with the camera.
            if (textureLod(decalAtlas, uv, 0.0).a * b.w * fades.x * fades.y <= 0.0) continue;
            vec3 gu, gv;
            decalUvAxes(a, local, groundX, groundZ, gu, gv);
            vec2 gx = decalUvStep(dPdx, gu, gv), gy = decalUvStep(dPdy, gu, gv);
            float range = decalFloats(at + 12u).y * u.effects.y * fades.x * fades.y;
            dominant = traceDecal(uv, gx, gy, bounds, range, 0.0, false, noV, tangentPerHeight, gu, gv);
            break;
        }
    }
    // Scan the set bits oldest first. Keep the exact circle test below.
    uint candidates = 0u;
    for (uint base = 0u; base < count || candidates != 0u;) {
        if (candidates == 0u) {
            candidates = count <= 16u ? (1u << count) - 1u : decalWords[list + 32u + subcell];
            base += 32u;
            list += 96u;
            if (candidates == 0u) continue;
        }
        uint at = 4u + DECAL_WORDS * decalWords[list - 96u + findLSB(candidates)];
        candidates &= candidates - 1u;
        vec4 a = decalFloats(at);       // centre x, z, half x, half z
        vec4 b = decalFloats(at + 4u);  // cos, sin, layer, opacity
        // Decal frame, scaled to -1..1 over the half-sizes (x, z). Outside
        // its bounding circle in plan (another cell's decal in this bucket,
        // or past its edge) before anything else is read. Not its square:
        // on a slope across the decal's axes the unfold can turn a point
        // past the plan square's corner back inside. It seldom brings one
        // nearer the centre, only behind a sharp corner, where the circle
        // cuts what is left of the image.
        vec2 ax = b.xy, az = vec2(-b.y, b.x);
        vec2 inv = 1.0 / a.zw;
        vec2 dxz = P.xz - a.xy;
        if (dot(dxz, dxz) >= dot(a.zw, a.zw)) continue;
        if (decalFloats(at + 12u).w > 2.5) {
            stain(o, a, b, decalFloats(at + 8u), decalFloats(at + 12u).x, P.xz, time);
            continue;
        }
        if (b.z >= layers) continue;
        if (SCAR_STAGE == 1u) {
            scarQueued = true;
            break;
        }
        vec4 f = decalFloats(at + 8u);   // start, 1 / fade-in, end, 1 / fade-out
        vec4 mat = decalMaterials[uint(b.z)];
        vec4 g = decalFloats(at + 12u);  // glow, height range, 1 / glow life, blend
        vec2 local, unused;
        vec2 q = decalPoint(a, b, P.xz, local);
        // Square, in unfolded metres.
        float r = max(abs(q.x), abs(q.y));
        if (r >= 1.0) continue;
        vec3 gradU, gradV;
        decalUvAxes(a, local, groundX, groundZ, gradU, gradV);
        vec2 gx = decalUvStep(dPdx, gradU, gradV);
        vec2 gy = decalUvStep(dPdy, gradU, gradV);
        vec3 uv = vec3(q * 0.5 + 0.5, b.z);
        vec2 fades = decalFades(f, time);
        float heightRange = g.y * u.effects.y;
        if (isinf(heightRange) || isnan(heightRange)) heightRange = 0.0;
        if (mode == RELIEF_CONE) {
            DecalTrace trace = dominant;
            if (policy == 1u) {
                vec2 moved = uv.xy + decalUvStep(tangentPerHeight * trace.hit.heightWorld, gradU, gradV);
                if (trace.hit.valid) uv.xy += (moved - uv.xy) * reliefLimit(reliefDomainScale(uv.xy, moved - uv.xy, vec2(0.0)));
            } else {
                float clearance = uintBitsToFloat(decalWords[at + 16u]);
                trace = traceDecal(uv, gx, gy, mat.zw, heightRange * fades.x * fades.y,
                                   clearance, policy == 0u, noV, tangentPerHeight, gradU, gradV);
                if (trace.hit.valid) uv.xy = trace.hit.uv;
            }
            if (debug == 7u) debugColour = vec3(float(trace.hit.steps) / max(1.0, float(u.decalRelief.z)));
            if (debug == 8u) debugColour = vec3(trace.depth);
            if (debug == 9u) debugColour = vec3(uv.xy, trace.hit.valid ? 1.0 : 0.0);
            if (debug == 10u) debugColour = vec3(trace.quality > 0.0 && !trace.hit.valid ? 1.0 : 0.0, 0.0, 0.0);
            if (debug == 11u) debugColour = vec3(0.0, trace.overlap ? 1.0 : 0.0, 0.0);
            if (debug == 12u) debugColour = vec3(trace.quality, trace.hit.valid ? trace.quality : 0.0, 1.0 - trace.quality);
        }
        if (debug == 13u && mode == RELIEF_CONE) {
            // The frame the trace steps in against the projection it samples:
            // move a tenth of a cell in plan along the view's tangent offset,
            // re-run the unfold, and compare in unfolded metres (world xz).
            // Red: the error along the decal's radius, green: across it,
            // both relative to the measured step; blue: half the predicted
            // step's length over the measured one (0.5 when they agree).
            float plan = length(tangentPerHeight.xz);
            if (plan > 1e-4) {
                vec3 s = tangentPerHeight / plan;
                float eps = 0.1 * u.map.w;
                vec2 moved = P.xz + eps * s.xz;
                vec2 q1 = decalPoint(a, b, moved, unused);
                vec2 measured = (q1 - q) * a.zw / eps;
                vec2 predicted = decalUvStep(s, gradU, gradV) * 2.0 * a.zw;
                vec2 mw = measured.x * ax + measured.y * az;
                vec2 pw = predicted.x * ax + predicted.y * az;
                vec2 rw = q.x * a.z * ax + q.y * a.w * az;
                vec2 radial = dot(rw, rw) > 1e-8 ? normalize(rw) : normalize(mw);
                vec2 e = pw - mw;
                float ml = max(length(mw), 1e-6);
                debugColour = clamp(vec3(abs(dot(e, radial)) / ml,
                                         abs(dot(e, vec2(-radial.y, radial.x))) / ml,
                                         0.5 * length(pw) / ml), 0.0, 1.0);
            }
        }
        if (debug == 14u) {
            // Eight lines across each axis (red u, green v), about a pixel
            // wide, on the drawn mesh's heightmap cells (alternate ones dark).
            vec2 w = abs(fract(q * 4.0 + 0.5) - 0.5) / max(8.0 * (abs(gx) + abs(gy)), vec2(1e-6));
            ivec2 cc = ivec2(floor(P.xz / u.map.w));
            debugColour = vec3(1.0 - clamp(w, 0.0, 1.0), 1.0) * (0.03 + 0.97 * float((cc.x + cc.y) & 1));
            // A fold: the map's plan Jacobian (finite differences over a
            // twentieth of a cell) turns over. Solid red.
            float eps = 0.05 * u.map.w;
            vec2 px = P.xz + vec2(eps, 0.0), pz = P.xz + vec2(0.0, eps);
            vec2 jx = decalPoint(a, b, px, unused) - q;
            vec2 jz = decalPoint(a, b, pz, unused) - q;
            if (determinant(mat2(jx, jz)) <= 0.0) debugColour = vec3(1.0, 0.0, 0.0);
        }
        if (debug == 5u) debugColour = vec3(textureLod(decalCones, uv, 0.0).r);
        if (debug == 6u) {
            ivec2 dim = textureSize(decalCones, 0).xy;
            ivec2 cell = clamp(ivec2(floor(uv.xy * vec2(dim) - 0.5)), ivec2(0), dim - 1);
            vec2 cellBounds = texelFetch(decalCones, ivec3(cell, int(uv.z)), 0).ba;
            debugColour = vec3(cellBounds.y, cellBounds.x, cellBounds.x - cellBounds.y);
        }
        vec4 s = textureGrad(decalAtlas, uv, gx, gy);
        vec4 m = textureGrad(decalSurface, uv, gx, gy);
        // The fade-in leaves the glow alone (the explosion's flash covers
        // it; Recoil's scars fade in alpha only, over 6 frames).
        float shown = b.w * (1.0 - smoothstep(0.85, 1.0, r)) * fades.y;
        float opacity = shown * fades.x;
        float cover = s.a * opacity;
        vec3 colour = g.w > 0.5 && g.w < 1.5 ? o.albedo * MODULATE * s.rgb : s.rgb;
        o.albedo = mix(o.albedo, colour, cover);
        o.roughness = mix(o.roughness, m.b, cover);
        o.metallic = mix(o.metallic, mat.x + mat.y * m.g, cover);
        o.specular = mix(o.specular, 1.0, cover);
        if (cover > 0.0) {
            if (mode != RELIEF_DISABLED || debug == 4u) {
                vec3 tn = decalTangentNormal(textureGrad(decalNormals, uv, gx, gy).rg);
                if (debug == 4u) debugColour = 0.5 + 0.5 * tn;
                if (mode != RELIEF_DISABLED) {
                    vec2 xy = tn.xy * (0.5 * inv * heightRange / (max(tn.z, 1e-4) * DEFAULT_HEIGHT_RATIO));
                    vec3 detail = normalize(vec3(xy.x * local + xy.y * vec2(-local.y, local.x), 1.0));
                    scarNormal = mix(scarNormal, detail, cover);
                }
            }
            if (debug == 1u) debugColour = vec3(clamp(0.5 + m.r - 128.0 / 255.0, 0.0, 1.0));
            if (debug == 2u) debugColour = vec3(cover);
        }
        o.glow *= 1.0 - cover;
        // Recoil's decay: the glow less the time since placement over the
        // glow life (a weaker glow ends sooner).
        float heat = g.z > 0.0 ? g.x - (time - f.x) * g.z : 0.0;
        if (heat > 0.0 && g.w > 1.5) {
            // One line: where two marks overlap it is no hotter.
            o.glow = max(o.glow, burnGlow(q * a.zw, a.zw, heat, s.a) * (1.0 - smoothstep(0.85, 1.0, r)));
        } else if (heat > 0.0) {
            heat += smoothstep(0.75, 1.0, heat) * 0.2 * abs(sin(0.6 * time));
            // Held to the centre by the unfolded distance (round), over
            // Recoil's half-diagonal sqrt(hx^2 + hz^2 + height^2), the
            // height there the smaller half.
            heat *= pow(smoothstep(0.9, 0.1, length(q) * 0.57735), 7.0);
            vec3 e = blackBody(m.w * mix(1.0, 3700.0, heat)) * heat;
            o.glow += pow(min(e, vec3(16.0)), vec3(2.2)) * s.a * shown;
        }
    }
    if (mode != RELIEF_DISABLED && any(notEqual(scarNormal.xy, vec2(0.0)))) {
        vec3 base = vec3(dot(o.normal, groundX), dot(o.normal, groundZ), dot(o.normal, hn));
        vec3 detail = reorientDecalNormal(base, normalize(scarNormal));
        o.normal = normalize(detail.x * groundX + detail.y * groundZ + detail.z * hn);
    }
    if (debug == 3u) debugColour = 0.5 + 0.5 * o.normal;
    return o;
}
