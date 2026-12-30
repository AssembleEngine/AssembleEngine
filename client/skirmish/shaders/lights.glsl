// The clustered lights (src/lights.rs): the frame's light list and its
// per-cluster index lists, three buffers in the global set (bindless.glsl).
// A shader defines AE_LIGHT_BASE, where the three handles start in its
// pass's handle table (the frame block, the list, the clusters), before
// including this; the cull (lights_cluster.comp) defines LIGHTS_WRITE.
//
// The view is cut into LIGHT_TILES_X x LIGHT_TILES_Y screen tiles and
// LIGHT_SLICES slices of view depth, spaced exponentially over the depths
// where the lights in view begin and end (lightSlicing, lights_fit.comp;
// without the fit, over the map's: lf.slicing); a tile lists the lights whose bounding
// spheres reach its frustum (lights_tiles.comp), and a cluster those of
// its tile whose bounds reach its box (lights_cluster.comp), both in light
// order. Kinds:
// point, cone (between two cosines about its axis), beam (a capsule along
// a segment). A light gives illuminance in lux (src/lighting.rs): intensity
// (profile.w, candela) times the glTF quartic range window over the squared
// distance, the near field regularised by the source radius (profile.z).
// The receiver masks it by its cosine once and applies its BRDF: the
// Lambertian albedo/pi or the GGX specular (below).

#ifndef LIGHTS_GLSL
#define LIGHTS_GLSL

// AE_PI, and the sky and the ground that light surfaces and that they
// reflect.
#include "photometry.glsl"
#include "atmosphere.glsl"
#include "bindless.glsl"
#include "sky_map.glsl"

#define LIGHT_POINT 1u
#define LIGHT_CONE 2u
#define LIGHT_BEAM 4u
#define LIGHT_TILES_X 40u
#define LIGHT_TILES_Y 24u
#define LIGHT_TILES (LIGHT_TILES_X * LIGHT_TILES_Y)
#define LIGHT_SLICES 48u
#define LIGHT_CLUSTERS (LIGHT_TILES * LIGHT_SLICES)
// A tile's list (lights_tiles.comp) and the clusters' index list
// (lights.rs PER_TILE, INDEX_CAPACITY).
#define LIGHT_PER_TILE 1024u
// Most lights a frame lists (lights.rs MAX_LIGHTS).
#define LIGHT_MAX 8192u
#define LIGHT_INDEX_CAPACITY (LIGHT_CLUSTERS * 32u)

struct Light {
    vec3 position;
    float range;      // the authored cutoff (metres); 0: none
    vec3 color;       // linear tint, unit luminance
    uint kind;        // LIGHT_POINT, LIGHT_CONE, LIGHT_BEAM
    vec3 direction;   // a cone's axis, a beam's segment (unit)
    float halfLength; // a beam's half length
    vec4 profile;     // x, y: a cone's inner and outer cosines; x: a beam's, above 0: summed along its line, times x; z: source radius (m); w: intensity (cd)
};

layout(std140, set = AE_BINDLESS_SET, binding = AE_UNIFORM_BLOCKS) uniform LightFrame {
    mat4 viewProj;    // the cull's light bounds
    mat4 invViewProj; // the cull's tile corners
    vec4 camPos;      // xyz eye; w: the near plane (infinite reverse-Z: depth = near / z)
    vec4 camRight;
    vec4 camUp;
    vec4 camForward;
    uvec4 grid;       // tiles x, y, slices; w: 1 when the lights are on this frame, 2 on and unculled (every light at every pixel: the reference)
    vec4 slicing;     // x, y: the map's slicing (lightSlicing, which the frame uses, is it or the fit inside it): first slice's far depth, slices per log unit of depth; z, w: viewport size (px)
    uvec4 model;      // x: the host's lights (where the units' model lights append at); y: the units' rows; w: 1: the slices are fitted to the lights in view
    vec4 photometry;  // x: the cull cutoff (lux): bounds = sqrt(intensity / x); y: the nearest view depth of the level plane through the camera's focus (0: the view does not meet it), for the slices' fit
    vec4 planes[6];   // the view's planes (xyz . p + w >= 0 inside): the bounds drop a light outside one
} ae_LightFrame[];
#define lf ae_LightFrame[AE_BUF(AE_LIGHT_BASE)]

#ifdef LIGHTS_WRITE
#define LIGHTS_ACCESS
#else
#define LIGHTS_ACCESS readonly
#endif

// The host writes the count and the lights; the cull counts the indices it
// used and the clusters it cut short.
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) LIGHTS_ACCESS buffer LightList {
    uint lightCount;
    uint indexCount;
    uint overflow;
    uint peakCluster;
    Light lights[];
} ae_LightList[];
#define AE_LIGHT_LIST ae_LightList[AE_BUF(AE_LIGHT_BASE + 1)]
#define lightCount AE_LIGHT_LIST.lightCount
#define indexCount AE_LIGHT_LIST.indexCount
#define overflow AE_LIGHT_LIST.overflow
#define peakCluster AE_LIGHT_LIST.peakCluster
#define lights AE_LIGHT_LIST.lights

// The frame's slicing (lights_fit.comp: x the first slice's far depth, y
// the slices per log unit of depth; z, w unused); per cluster (offset,
// count) into lightIndex; per light its tiles and
// slices (lights_bounds.comp: x the tile rectangle, x0 y0 x1 y1 a byte
// each, inclusive; y the slices, first and last a byte each; 0: off
// screen); per screen tile the lights that reach it (the clusters'
// candidates).
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) LIGHTS_ACCESS buffer LightClusters {
    vec4 slicing;
    uvec2 clusterRange[LIGHT_CLUSTERS];
    uvec2 lightBounds[LIGHT_MAX];
    uint tileCount[LIGHT_TILES];
    uint tileLights[LIGHT_TILES * LIGHT_PER_TILE];
    uint lightIndex[];
} ae_LightClusters[];
#define AE_LIGHT_CLUSTERS ae_LightClusters[AE_BUF(AE_LIGHT_BASE + 2)]
#define lightSlicing AE_LIGHT_CLUSTERS.slicing
#define clusterRange AE_LIGHT_CLUSTERS.clusterRange
#define lightBounds AE_LIGHT_CLUSTERS.lightBounds
#define tileCount AE_LIGHT_CLUSTERS.tileCount
#define tileLights AE_LIGHT_CLUSTERS.tileLights
#define lightIndex AE_LIGHT_CLUSTERS.lightIndex

bool lightsOn() {
    return lf.grid.w != 0u;
}

// The slice of view depth z.
uint lightSlice(float z) {
    vec2 by = lightSlicing.xy;
    float s = z > by.x ? 1.0 + log(z / by.x) * by.y : 0.0;
    return min(uint(s), lf.grid.z - 1u);
}

// The tile of the pixel at `px` (in the viewport).
uvec2 lightTile(vec2 px) {
    return min(uvec2(max(px, vec2(0.0)) * vec2(lf.grid.xy) / lf.slicing.zw), lf.grid.xy - 1u);
}

// The cluster of the pixel at `px` (in the viewport) at view depth `z`.
uint lightCluster(vec2 px, float z) {
    uvec2 tile = lightTile(px);
    return (lightSlice(z) * lf.grid.y + tile.y) * lf.grid.x + tile.x;
}

// The cluster of a fragment (gl_FragCoord in a pass at the viewport's size).
uint lightClusterFrag(vec4 fragCoord) {
    return lightCluster(fragCoord.xy, lf.camPos.w / max(fragCoord.z, 1e-12));
}

// The cluster of world point p (any stage).
uint lightClusterAt(mat4 viewProj, vec3 p) {
    vec4 clip = viewProj * vec4(p, 1.0);
    vec2 ndc = clip.xy / max(clip.w, 1e-6);
    return lightCluster((ndc * 0.5 + 0.5) * lf.slicing.zw, clip.w);
}

// The radius at which a light is not worth drawing: its authored cutoff,
// or (without one) the distance its illuminance falls to the frame's cull
// cutoff. The bounds and the cluster cull use it; the shading window uses
// only the authored range.
float lightReach(Light l) {
    // Conservatively by the brightest channel: a saturated tint can exceed
    // the luminance intensity in one channel.
    float brightest = max(max(l.color.r, l.color.g), max(l.color.b, 0.0));
    float reach = l.profile.w > 0.0 ? sqrt(l.profile.w * brightest / max(lf.photometry.x, 1e-9)) : 0.0;
    return l.range > 0.0 ? min(l.range, reach) : reach;
}

// The directional illuminance (lux) of light l arriving at p, before the
// receiver cosine. `L` is the unit direction to the light (to the beam's
// nearest point). A range of 0 is no authored cutoff; the distance is
// regularised by the source radius, and a cone cuts between its cosines.
vec3 lightIlluminance(Light l, vec3 p, out vec3 L) {
    vec3 source = l.position;
    if (l.kind == LIGHT_BEAM) {
        // A capsule: past an end it falls off from there as a point does.
        float along = dot(p - l.position, l.direction);
        source += l.direction * clamp(along, -l.halfLength, l.halfLength);
    }
    vec3 toLight = source - p;
    float d2 = dot(toLight, toLight);
    if (d2 <= 0.0 || l.profile.w <= 0.0 || (l.range > 0.0 && d2 >= l.range * l.range)) {
        L = vec3(0.0, 1.0, 0.0);
        return vec3(0.0);
    }
    L = toLight * inversesqrt(d2);
    float window = 1.0;
    if (l.range > 0.0) {
        float q = d2 / (l.range * l.range);
        window = max(1.0 - q * q, 0.0);
    }
    float cone = 1.0;
    if (l.kind == LIGHT_CONE) {
        // glTF's two half-angles, clamped by the CPU: a squared cosine ramp
        // between the outer and inner cosines.
        float scale = 1.0 / max(l.profile.x - l.profile.y, 1e-5);
        float t = clamp(dot(l.direction, -L) * scale - l.profile.y * scale, 0.0, 1.0);
        cone = t * t;
    }
    float radius = l.profile.z;
    if (l.kind == LIGHT_BEAM && l.profile.x > 0.0) {
        // The inverse square summed along the line, at h from it, from a
        // behind p's foot on it to b ahead; seen from where its light comes
        // from in the mean.
        float foot = dot(p - l.position, l.direction);
        vec3 gap = l.position + l.direction * foot - p;
        float h = max(length(gap), radius);
        float a = l.halfLength + foot, b = l.halfLength - foot;
        float sum = (atan(b / h) + atan(a / h)) / h;
        float mean = 0.5 * log((h * h + b * b) / (h * h + a * a)) / max(sum, 1e-6);
        L = normalize(gap + l.direction * mean + vec3(0.0, 1e-5, 0.0));
        return l.color * (l.profile.w * window * max(sum, 0.0) * l.profile.x);
    }
    float denom = max(d2, radius * radius);
    return l.color * (l.profile.w * window * cone / denom);
}

// The lights to sum at a cluster: (first, count), and whether they are
// the whole list (the reference) rather than the cluster's indices.
uvec2 lightRange(uint cluster, out bool unculled) {
    unculled = lf.grid.w == 2u;
    return unculled ? uvec2(0u, lightCount) : clusterRange[cluster];
}

// ---------------------------------------------------------------------------
// Surfaces (M12 step 3): GGX/Smith/Schlick, the glTF metallic-roughness
// split. `albedo` is the linear base colour, `f0` the reflectance at normal
// incidence (0.04 for dielectrics, the base colour for metals), `metallic`
// 0..1, `specular` the strength of the specular, 1 for a solid surface
// (glTF's KHR_materials_specular: it scales the whole Fresnel term, and the
// diffuse light gets the rest). The BRDFs are per unit illuminance; `brdfLight` includes the
// receiver cosine, `brdfDiffuse` does not (the sky's irradiance carries
// it).
// ---------------------------------------------------------------------------

struct SurfaceBRDF {
    vec3 albedo;
    vec3 f0;
    float roughness;
    float metallic;
    float specular;
};

// Trowbridge-Reitz (GGX) normal distribution.
float brdfD(float NdotH, float a) {
    float a2 = a * a;
    float d = NdotH * NdotH * (a2 - 1.0) + 1.0;
    return a2 / (AE_PI * d * d);
}

// Smith's height-correlated visibility, G / (4 NdotV NdotL).
float brdfVisibility(float NdotV, float NdotL, float a) {
    float a2 = a * a;
    float gv = NdotL * sqrt(NdotV * NdotV * (1.0 - a2) + a2);
    float gl = NdotV * sqrt(NdotL * NdotL * (1.0 - a2) + a2);
    return 0.5 / max(gv + gl, 1e-7);
}

vec3 brdfFresnel(float c, vec3 f0) {
    // (1 - c)^5 by multiplication: `pow` per light is the expensive part.
    float f = clamp(1.0 - c, 0.0, 1.0);
    float f2 = f * f;
    return f0 + (vec3(1.0) - f0) * (f2 * f2 * f);
}

// D * G * F / (4 NdotV NdotL), per unit illuminance before the receiver
// cosine: a direct light of illuminance E along L adds this times
// `NdotL * E` (the caller applies the cosine once).
vec3 brdfSpecular(SurfaceBRDF s, vec3 N, vec3 V, vec3 L) {
    float NdotL = dot(N, L);
    if (NdotL <= 0.0) {
        return vec3(0.0);
    }
    vec3 H = V + L;
    float h2 = dot(H, H);
    if (h2 < 1e-10) {
        return vec3(0.0);
    }
    H *= inversesqrt(h2);
    float NdotV = max(dot(N, V), 1e-4);
    float NdotH = max(dot(N, H), 0.0);
    float a = max(s.roughness * s.roughness, 1e-4);
    return brdfD(NdotH, a) * brdfVisibility(NdotV, NdotL, a)
         * brdfFresnel(max(dot(V, H), 0.0), s.f0) * s.specular;
}

// The specular's directional albedo: the share of even light from all around
// that the GGX lobe reflects towards V. The analytic fit is based on Brian
// Karis, "Physically Based Shading on Mobile" (2014), after Dimitar Lazarov.
vec3 brdfSpecularAlbedo(SurfaceBRDF s, vec3 N, vec3 V) {
    float NdotV = clamp(dot(N, V), 0.0, 1.0);
    float roughness = clamp(s.roughness, 0.0, 1.0);
    vec4 fit = vec4(1.0, 0.0425, 1.04, -0.04)
             + roughness * vec4(-1.0, -0.0275, -0.572, 0.022);
    float fresnel = min(fit.x * fit.x, exp2(-9.28 * NdotV)) * fit.x + fit.y;
    vec2 ab = fit.zw + vec2(-1.04, 1.04) * fresnel;
    return clamp(s.f0 * ab.x + ab.y, 0.0, 1.0) * s.specular;
}

// The diffuse BRDF, per unit irradiance: albedo/pi times the energy the
// specular does not reflect and the metal part has none of (OpenPBR's
// albedo scaling). Not 1 - F(N.V), a mirror's share: rough ground at a
// grazing angle would lose most of its colour.
vec3 brdfDiffuse(SurfaceBRDF s, vec3 N, vec3 V) {
    return s.albedo * ((1.0 - s.metallic) * (vec3(1.0) - brdfSpecularAlbedo(s, N, V))) / AE_PI;
}

// Radiance (cd/m²) from a direct light of illuminance E (lux) along L.
vec3 brdfLight(SurfaceBRDF s, vec3 N, vec3 V, vec3 L, vec3 E) {
    float NdotL = dot(N, L);
    if (NdotL <= 0.0) {
        return vec3(0.0);
    }
    return (brdfDiffuse(s, N, V) + brdfSpecular(s, N, V, L)) * (NdotL * E);
}

// Up to the first roughness a surface reflects the sky's map and the
// horizon; from the second on its lobe is about as wide as the diffuse one,
// and it reflects the diffuse light (as every surface does with
// `sky.reflection` off).
const float SKY_MIRROR_FULL = 0.55;
const float SKY_MIRROR_NONE = 0.75;
// The share of the ground's light that lights a surface from below: units
// stand close to it and shade it, and their models have no occlusion.
const float AE_GROUND_BOUNCE = 0.4;

// The radiance (cd/m²) the surroundings add to a surface seen from V: the
// diffuse light of the sky and the ground, and what it reflects of them.
// L is the sun's direction; `sunE` its light on the surface (lux, before
// the cosine, with every shadow), `openE` the same without the units'
// shadows; `horizon` the fog's radiance; `sky` the sky's map and harmonics
// (sky_map.glsl). A reflection sees the ground in the surface's own shade:
// from above, a side turned from the sun mirrors the ground in its body's
// shadow. The diffuse light comes from too wide for that.
vec3 brdfSky(SurfaceBRDF s, vec3 N, vec3 V, vec3 L, vec3 sunE, vec3 openE, vec3 horizon, vec4 photometry, uvec4 sky) {
    float roughness = clamp(s.roughness, 0.0, 1.0);
    vec3 specular = brdfSpecularAlbedo(s, N, V);
    vec3 diffuse = s.albedo * (1.0 - s.metallic) * (1.0 - specular);
    // A ground of one radiance gives a surface facing N this share of it.
    vec3 bounce = groundRadiance(L, openE, horizon, photometry) * (AE_GROUND_BOUNCE * (0.5 - 0.5 * N.y));
    vec3 around = skyDiffuse(sky, N) + bounce;
    vec3 reflected = around;
    float mirror = sky.w != 0u ? 1.0 - smoothstep(SKY_MIRROR_FULL, SKY_MIRROR_NONE, roughness) : 0.0;
    if (mirror > 0.0) {
        // The lobe's mean shifts towards the normal as it broadens with
        // roughness.
        float alpha = roughness * roughness;
        vec3 lobe = normalize(mix(reflect(-V, N), N, alpha));
        // The sun's halo, too narrow for the map, widened by the lobe:
        // turning the half vector by an angle turns the reflection by twice
        // it, and 1 - cos(2 alpha) is about 2 alpha².
        float separation = max(1.0 - dot(lobe, L), 0.0) + 2.0 * alpha * alpha;
        vec3 above = skyReflected(sky, lobe, alpha)
                   + sunE * (solarHalo(separation) * smoothstep(0.0, 0.18, lobe.y));
        float blur = 0.02 + alpha;
        vec3 seen = mix(groundRadiance(L, sunE, horizon, photometry), above, smoothstep(-blur, blur, lobe.y));
        reflected = mix(around, seen, mirror);
    }
    return diffuse * around + specular * reflected;
}

// The radiance (cd/m²) the cluster's lights add to a surface at p seen
// from direction v (toward the eye): diffuse and specular in one walk of
// the list. `s.albedo` is the base colour; lights with no cosine to give
// contribute nothing.
vec3 lightsSurface(uint cluster, vec3 p, vec3 n, vec3 v, SurfaceBRDF s) {
    if (!lightsOn()) {
        return vec3(0.0);
    }
    bool unculled;
    uvec2 range = lightRange(cluster, unculled);
    vec3 diffuse = brdfDiffuse(s, n, v);
    vec3 sum = vec3(0.0);
    for (uint k = 0u; k < range.y; ++k) {
        Light l = lights[unculled ? k : lightIndex[range.x + k]];
        vec3 L;
        vec3 E = lightIlluminance(l, p, L);
        if (E == vec3(0.0)) continue;
        float NdotL = max(dot(n, L), 0.0);
        sum += (diffuse + brdfSpecular(s, n, v, L)) * (NdotL * E);
    }
    return sum;
}

// Only the specular the cluster's lights add (the water surface: its sky
// reflection is its ambient term), and in the same walk, where `diffuse`
// asks for it, their illuminance at p (lux) times the receiver cosine, which
// lights its foam (`lit`; 0 without).
vec3 lightsSpecularDiffuse(uint cluster, vec3 p, vec3 n, vec3 v, SurfaceBRDF s, bool diffuse, out vec3 lit) {
    lit = vec3(0.0);
    if (!lightsOn()) {
        return vec3(0.0);
    }
    bool unculled;
    uvec2 range = lightRange(cluster, unculled);
    vec3 sum = vec3(0.0);
    for (uint k = 0u; k < range.y; ++k) {
        Light l = lights[unculled ? k : lightIndex[range.x + k]];
        vec3 L;
        vec3 E = lightIlluminance(l, p, L) * max(dot(n, L), 0.0);
        if (max(E.r, max(E.g, E.b)) <= 0.0) {
            continue;
        }
        sum += brdfSpecular(s, n, v, L) * E;
        if (diffuse) {
            lit += E;
        }
    }
    return sum;
}

// The illuminance (lux) arriving at p from every direction (a medium:
// smoke, dust): no receiver cosine.
vec3 lightsAround(uint cluster, vec3 p) {
    if (!lightsOn()) {
        return vec3(0.0);
    }
    bool unculled;
    uvec2 range = lightRange(cluster, unculled);
    vec3 sum = vec3(0.0);
    for (uint k = 0u; k < range.y; ++k) {
        Light l = lights[unculled ? k : lightIndex[range.x + k]];
        vec3 L;
        sum += lightIlluminance(l, p, L);
    }
    return sum;
}

#endif
