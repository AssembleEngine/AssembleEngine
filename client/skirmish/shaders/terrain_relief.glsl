// The ground layers' own shadows, with the decals' RCSM (`terrain.relief=0`
// leaves them out): from the pixel a few steps toward the sun through the
// height the layer's texture carries (the albedo's alpha: the scan's
// displacement map), as many metres high as the tileset's `height` for the
// layer says (0: no shadow, and no march).
// It only takes sunlight away: the layers, the cliff mask and the decals stay
// where they are. `terrain.frag` includes it after the tilesets' taps.
//
// One layer a pixel, the one that shows most. Where two projections of a
// triplanar layer blend, or two versions of an anti-tiled one, the march goes
// through the blended height, as the pixel shows it.

layout(constant_id = 4) const bool RELIEF = false;
#ifdef MIRROR
#define RELIEF_ON false
#else
#define RELIEF_ON RELIEF
#endif

const float RELIEF_LEAST_STEPS = 5.0;
const float RELIEF_MOST_STEPS = 12.0;
const float RELIEF_BIAS = 0.012;

// The height where two samples of the layer blend: `w` the second's share,
// `k` the contrast kept about the mean.
struct ReliefField { float layer; float mean; float w; float k; };

vec2 reliefUv(vec3 v, vec3 sg, int axis) {
    return axis == 0 ? vec2(v.z * sg.x, v.y) : axis == 1 ? vec2(v.x * sg.y, v.z) : vec2(-v.x * sg.z, v.y);
}

float reliefAt(ReliefField f, vec4 uv, float lod) {
    float a = textureLod(tileAlbedo, vec3(uv.xy, f.layer), lod).a;
    if (f.w <= 0.0) return a;
    float b = textureLod(tileAlbedo, vec3(uv.zw, f.layer), lod).a;
    return clamp((mix(a, b, f.w) - f.mean) * f.k + f.mean, 0.0, 1.0);
}

mat2 reliefVersion(uint seed, bool rotates, float degree, out vec2 offset) {
    vec4 h = ANTI_TILING_SEEDS[seed & 15u];
    vec2 c = rotates ? normalize(mix(vec2(1.0, 0.0), h.xy, degree)) : vec2(1.0, 0.0);
    offset = h.zw * degree;
    return mat2(c.x, c.y, -c.y, c.x);
}

// The projections' weights, as `groundTap` and `cliffTap` have them.
vec3 layerAxes(uint layer, vec3 n, bool cliff) {
    if (triplanar(layer)) return triplanarAxes(n);
    if (!cliff) return vec3(0.0, 1.0, 0.0);
    vec2 b = pow(abs(n.xz) + 1e-3, vec2(4.0));
    b /= b.x + b.y;
    return vec3(b.x, 0.0, b.y);
}

// The sun's share that reaches the layer at `P`. `axes`: its projections'
// weights; `share`: how much of the shadow is wanted (less where another
// layer shows as well, none under water).
float reliefSun(uint layer, vec3 P, vec3 dx, vec3 dy, vec3 n, vec3 L, vec3 axes, float share) {
    float H = tiles.specular[layer].y;
    float noL = dot(n, L);
    share *= smoothstep(0.02, 0.12, noL);
    if (H <= 0.0 || share <= 0.0) return 1.0;
    // The sun ray's run over the ground, a metre of height; and the longest
    // shadow in pixels: nothing to see under one.
    vec3 T = L / noL - n;
    float pixel = max(length(dx), length(dy));
    float pixels = length(T) * H / pixel;
    share *= smoothstep(1.0, 3.0, pixels);
    if (share <= 0.0) return 1.0;

    vec3 sg = vec3(n.x < 0.0 ? -1.0 : 1.0, n.y < 0.0 ? -1.0 : 1.0, n.z < 0.0 ? -1.0 : 1.0);
    float k = tiles.layers[layer].x;
    int first = axes.x >= max(axes.y, axes.z) ? 0 : axes.y >= axes.z ? 1 : 2;
    ReliefField f = ReliefField(float(layer), tiles.means[layer].a, 0.0, 1.0);
    vec2 uv = reliefUv(P, sg, first) * k, run = reliefUv(T, sg, first) * k * H;
    vec4 at = uv.xyxy, sunward = run.xyxy;
    float degree = tiles.antiTiling.x * tiles.layers[layer].w;
    if (degree > 0.0) {
        // `layerTexel`'s versions at the pixel.
        bool rotates = (uint(tiles.layers[layer].z) & 2u) == 0u;
        float s = ANTI_TILING_NOISE_SCALE * k;
        float index = textureLod(antiTilingNoise, uv * ANTI_TILING_NOISE_SCALE,
                                 max(log2(pixel * s * float(textureSize(antiTilingNoise, 0).x)), 0.0)).r * degree * ANTI_TILING_VERSIONS;
        float w = smoothstep(ANTI_TILING_BAND.x, ANTI_TILING_BAND.y, fract(index));
        uint i = uint(index) + (w >= 1.0 ? 1u : 0u);
        vec2 offset;
        mat2 r = reliefVersion(i, rotates, degree, offset);
        at.xy = r * uv + offset;
        sunward.xy = r * run;
        if (w > 0.0 && w < 1.0) {
            r = reliefVersion(i + 1u, rotates, degree, offset);
            at.zw = r * uv + offset;
            sunward.zw = r * run;
            f.w = w;
            f.k = inversesqrt(w * w + (1.0 - w) * (1.0 - w));
        }
    } else {
        // The second projection; a third is a small part of the pixel.
        vec3 rest = axes;
        rest[first] = 0.0;
        int second = rest.x >= max(rest.y, rest.z) ? 0 : rest.y >= rest.z ? 1 : 2;
        f.w = rest[second] / (axes[first] + rest[second]);
        at.zw = reliefUv(P, sg, second) * k;
        sunward.zw = reliefUv(T, sg, second) * k * H;
    }

    float texels = float(textureSize(tileAlbedo, 0).x);
    float lod = max(log2(pixel * k * texels), 0.0);
    float h = reliefAt(f, at, lod);
    float rise = 1.0 - h;
    if (rise < 0.02) return 1.0;
    float steps = clamp(ceil(0.5 * pixels * rise), RELIEF_LEAST_STEPS, RELIEF_MOST_STEPS);
    float reach = length(run) * texels * rise;
    float dark = 0.0, before = 0.0;
    for (float i = 0.0; i < steps && dark < 1.0; i++) {
        // Closer together near the pixel, where most of what stands before
        // the sun is; each step reads the mip its length asks for.
        float part = (i + 0.7) / steps;
        part *= sqrt(part);
        float l = max(lod, log2(max((part - before) * reach, 1.0)) - 1.0);
        before = part;
        float up = rise * part;
        // The sun's disc and the texels' size soften the edge. What stands
        // over the ray by less than the 8-bit block-compressed heights are
        // off by is no shadow: slopes along the sun would be speckled.
        dark = max(dark, (reliefAt(f, at + sunward * up, l) - h - up - RELIEF_BIAS) / (0.03 + 0.08 * up));
    }
    return 1.0 - clamp(dark, 0.0, 1.0) * share;
}
