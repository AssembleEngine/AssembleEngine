#version 460
// Plasma at the end of a laser (src/effects.rs `Flare`): a hot spot with
// smaller ones that wander about it, tongues of torn plasma that gush out, and
// arcs. At a gun it is thrown forward; where a shot burns it comes off the
// surface, wide at its foot, and leans the way the shot bounces.
//
// Lengths are of its radius, x along its axis. The hot spots are Gaussians,
// which the eye's ray gathers in closed form; the plasma is marched front to
// back.
#include "beams.glsl"
#define EFFECT_CAPTURE
#include "effects_oit.glsl"
#include "plasma_noise.glsl"
#include "march.glsl"

layout(location = 0) in vec3 inPlace;
layout(location = 1) flat in vec4 inAt;
layout(location = 2) flat in vec4 inAxis;
layout(location = 3) flat in vec4 inSide;
layout(location = 4) flat in vec4 inShown;
layout(location = 5) flat in vec4 inTint;
layout(location = 6) flat in vec4 inLean;
layout(location = 7) flat in uvec3 inLook;
layout(location = 0) out vec4 outColor;
layout(location = 1) out vec4 outGlow;

float erf(float x) {
    float x2 = x * x;
    float r = 1.0 - exp(-x2 * (1.27324 + 0.147 * x2) / (1.0 + 0.147 * x2));
    return x < 0.0 ? -sqrt(r) : sqrt(r);
}

// What the ray o + t d gathers from t0 to t1 of exp(-k |p - c|^2): 1 through
// its middle.
float ball(vec3 o, vec3 d, vec3 c, float k, float t0, float t1) {
    vec3 e = o - c;
    float m = -dot(e, d);
    float s = sqrt(k);
    vec3 across = e + d * m;
    return exp(-k * dot(across, across)) * 0.5 * (erf(s * (t1 - m)) - erf(s * (t0 - m)));
}

// The plasma at `p`: how dense, how much of a ridge its noise is there, and
// how far out, of its edge.
vec3 plasma(Flare f, vec3 p, float t, uint seed, bool gun, vec2 lean, float stretch, float fine) {
    vec3 e;
    if (gun) {
        // Narrow in the gun, opening as it goes.
        e = vec3(p.x > 0.0 ? p.x / stretch : p.x * 2.2, p.yz / mix(0.5, 1.0, smoothstep(-0.2, 1.1, p.x)));
    } else {
        // Off the surface: a skirt on it and a plume above.
        float up = max(p.x, 0.0);
        e = vec3(p.x > 0.0 ? p.x / stretch : p.x * 1.55, (p.yz - lean * up) / mix(0.85, 0.65, smoothstep(0.0, 0.9, up)));
    }
    float r = length(e);
    if (r > 1.0 + 1.2 * f.reach.x) {
        return vec3(0.0, 0.0, 2.0);
    }
    // Use a volume for impacts. Pure angular noise stretches one sample
    // into a spoke all the way from the centre to the rim.
    vec3 way = gun ? e / max(r, 1e-3) : e * 1.4;
    // Tongues: its edge is far out one way and near another.
    float beat = t * f.reach.y;
    vec2 l = noise3(way * 2.1 + vec3(-0.6 * beat, 0.3 * beat, 0.4 * beat) + 20.0, seed ^ 0x41u);
    float tongue = 1.0 - abs(2.0 * l.y - 1.0);
    float edge = 0.62 + f.reach.x * (1.1 * (l.x - 0.5) + 0.9 * tongue * tongue * tongue);
    // Noise eats its edge more than its middle. Where the most of it (1)
    // leaves nothing, the rest of it is not worth taking.
    float out_ = r / max(edge, 0.15), eaten = 0.7 * f.stir.y;
    if (out_ - 0.5 * eaten >= 1.0) {
        return vec3(0.0, 0.0, out_);
    }
    vec3 q = p * f.stir.x - vec3(f.stir.w * f.stir.x * t, 0.0, 0.0);
    vec2 bend = noise3(q * 0.6 + 11.0, seed ^ 0xa3u) * 2.0 - 1.0;
    q += vec3(bend.x, bend.yx) * f.stir.z * f.stir.x;
    vec2 m = noise3(q, seed ^ 0x1fu);
    float n = m.x;
    float ridge = 1.0 - abs(2.0 * m.y - 1.0);
    if (out_ + eaten * (0.5 - mix(n, 0.62 * n + 0.38, fine)) >= 1.0) {
        return vec3(0.0, 0.0, out_);
    }
    if (fine > 0.0) {
        vec2 g = noise3(q * 2.3 + 5.0, seed ^ 0x77u);
        n = mix(n, 0.62 * n + 0.38 * g.x, fine);
        ridge = mix(ridge, 1.0 - abs(2.0 * mix(m.y, g.y, 0.45) - 1.0), fine);
    }
    float body = 1.0 - smoothstep(0.45, 1.0, out_ + eaten * (0.5 - n));
    if (!gun) {
        float chunks = smoothstep(0.26, 0.66, n + 0.18 * ridge);
        body *= mix(1.0, chunks, smoothstep(0.2, 0.8, out_));
    }
    float clump = max(1.0 + 2.6 * f.stir.y * (n - 0.5) * smoothstep(0.1, 0.6, out_), 0.0);
    return vec3(body * clump, ridge * ridge, out_);
}

void main() {
    Flare f = u.flares[inLook.x];
    bool gun = inLook.z == 0u;
    vec4 parts = u.flareParts[gun ? 0 : 1];
    uint seed = scramble(inLook.y);
    float radius = inAt.w, detail = inShown.x, bright = inShown.y, t = inShown.z;

    vec3 axis = inAxis.xyz, side = inSide.xyz, up = cross(side, axis);
    vec3 eye = (u.camPos.xyz - inAt.xyz) / radius;
    vec3 ray = inPlace - u.camPos.xyz;
    float far = length(ray);
    ray /= far;
    vec3 o = vec3(dot(eye, axis), dot(eye, side), dot(eye, up));
    vec3 d = vec3(dot(ray, axis), dot(ray, side), dot(ray, up));
    vec2 lean = vec2(dot(inLean.xyz, side), dot(inLean.xyz, up)) * 0.9;

    // Through its box, to the scene.
    vec2 ends = flareFar(inLook.z, inAxis.w);
    vec3 lo = vec3(ends.x, -FLARE_WIDE, -FLARE_WIDE), hi = vec3(ends.y, FLARE_WIDE, FLARE_WIDE);
    vec3 inv = 1.0 / mix(d, vec3(1e-6), lessThan(abs(d), vec3(1e-6)));
    vec3 a = (lo - o) * inv, b = (hi - o) * inv;
    vec3 near3 = min(a, b), far3 = max(a, b);
    float t0 = max(max(near3.x, max(near3.y, near3.z)), 0.0);
    float t1 = min(far3.x, min(far3.y, far3.z));
    float depth = texelFetch(AE_PROGRAM_IMAGE(0), ivec2(gl_FragCoord.xy), 0).r;
    float scene = depth > 0.0 ? (u.camPos.w / depth) * gl_FragCoord.w * far / radius : 1e9;
    t1 = min(t1, scene);
    if (t1 <= t0) {
        discard;
    }
    float mid = -dot(o, d);

    // The hot spots: the middle one drawn out along its axis, two that wander.
    float wide = (0.75 + 0.5 * noise1(t * 21.0, seed ^ 0x5u)) * mix(0.35, 1.0, inShown.w);
    // Its outline is uneven, and never the same for long.
    vec3 rim = o + d * mid;
    vec2 jag_ = noise3(normalize(rim + 1e-3) * 2.4 + vec3(0.0, t * 9.0, 3.0), seed ^ 0x61u);
    float coreK = f.core.w / (wide * wide) * (0.55 + 1.9 * jag_.x * jag_.x + 0.9 * jag_.y);
    // At the gun it is ahead of the muzzle, on a surface flat on it.
    vec3 squeeze = gun ? vec3(0.62, 1.0, 1.0) : vec3(0.85, 1.0, 1.0);
    vec3 so = o * squeeze, sd = d * squeeze;
    float stretch = length(sd);
    sd /= stretch;
    vec3 middle = (gun ? vec3(0.22, 0.0, 0.0) : vec3(0.06, 0.0, 0.0)) * squeeze;
    vec3 spots[2];
    for (int k = 0; k < 2; ++k) {
        uint own = seed ^ (uint(k) * 0x9e3779b9u + 0x71u);
        vec3 w = vec3(noise1(t * 13.0, own), noise1(t * 11.0, own ^ 0x3u), noise1(t * 12.0, own ^ 0x9u)) * 2.0 - 1.0;
        spots[k] = gun ? vec3(0.5 + 0.4 * w.x, 0.38 * w.yz) : vec3(0.12 + 0.1 * w.x, 0.34 * w.yz);
    }
    // Narrower than a pixel it is spread over one.
    float px = 1.0 / max(detail, 1e-3);
    float soft = coreK / (1.0 + 0.5 * coreK * px * px);
    float dim = pow(soft / coreK, 0.4);
    float core = (ball(so, sd, middle, soft, t0 * stretch, t1 * stretch)
          + 0.5 * ball(o, d, spots[0], 3.5 * soft, t0, t1)
          + 0.4 * ball(o, d, spots[1], 5.0 * soft, t0, t1)) * dim;

    // The plasma.
    float fine = smoothstep(10.0, 28.0, detail);
    float reach = gun ? inAxis.w : 1.0;
    float count = clamp(min(4.0 + 0.45 * detail, 0.9 + 0.97 * detail), 3.0, 24.0);
    float m0 = max(t0, mid - 1.7 - 0.6 * reach), m1 = min(t1, mid + 1.7 + 0.6 * reach);
    March march = marchOver(mid, m0, m1, count);
    vec3 light = vec3(0.0), bloom = vec3(0.0);
    float clear = 1.0;
    vec3 own_ = f.mid.rgb + inTint.rgb * f.mid.w;
    float on = inSide.w * parts.y;
    for (int i = march.first; i <= march.last && on > 0.0 && clear > 0.02; ++i) {
        float dt;
        vec3 p = o + d * marchAt(march, i, dt);
        if (dt <= 0.0) {
            continue;
        }
        vec3 s = plasma(f, p, t, seed, gun, lean, inAxis.w, fine);
        if (s.x <= 0.0) {
            continue;
        }
        float dense = s.x * on;
        // Hottest at its middle and on its ridges, its edge its darkest colour.
        float heat = dense * (0.35 + 1.3 * s.y) * (1.5 - smoothstep(0.1, 1.0, s.z)) * mix(0.45, 1.0, min(bright, 1.0));
        vec3 c = mix(f.cold.rgb, own_, smoothstep(0.08, 0.55, heat));
        c = mix(c, f.hot.rgb, smoothstep(0.85, 1.9, heat));
        // What burns of the target is farther out, in clumps.
        // (Its clumps are sharp: half of it and half blue would be pink.)
        float burnt = smoothstep(0.46, 0.54, f.ember.w * (0.35 + 0.75 * s.z) + 0.55 * (s.y - 0.4));
        c = mix(c, f.ember.rgb * (0.5 + 1.1 * s.y), f.ember.w > 0.0 ? burnt : 0.0);
        float hides = 1.0 - exp(-3.2 * f.cold.w * dense * dt);
        vec3 gives = c * (0.45 + 1.7 * s.y) * dense * dt * 2.1;
        light += clear * gives;
        bloom += clear * gives;
        clear *= 1.0 - hides;
    }

    // Where the opaque surface cuts through the flare, let the hot gas
    // cling to its relief. Use the actual depth hit in flare coordinates,
    // so the contact breaks up across armour edges and sloping terrain.
    if (!gun && scene <= min(far3.x, min(far3.y, far3.z)) && on > 0.0) {
        vec3 hit = o + d * scene;
        // Reach back along the incoming beam to the rendered armour.
        // Keep the footprint narrow across it, including at oblique angles.
        vec3 contactPos = hit;
        if (inLook.z == MET_UNIT) {
            contactPos.x *= 0.65;
        }
        float r = length(contactPos);
        if (r < 1.35) {
            float grain = noise3(hit * 4.0 + vec3(-2.0 * t, 0.0, 0.0), seed ^ 0x37u).x;
            float hot = 1.0 - smoothstep(0.1, 1.35, r + (0.5 - grain) * 0.65);
            vec3 contact = mix(own_, f.ember.rgb, f.ember.w * smoothstep(0.35, 0.8, grain));
            float weld = exp(-9.0 * r * r) * coreK / (coreK + 8.0);
            vec3 reflected = (contact * hot * (0.35 + grain) + f.hot.rgb * weld * 2.4)
                           * on * (0.35 + 0.65 * clear);
            light += reflected;
            bloom += reflected;
        }
    }

    // Round it, the air.
    vec3 at = o + d * clamp(mid, t0, t1);
    vec3 edge = 1.0 - smoothstep(vec3(0.6), vec3(1.0), abs((at - 0.5 * (lo + hi)) / (0.5 * (hi - lo))));
    float corona = ball(o, d, gun ? vec3(0.4, 0.0, 0.0) : vec3(0.2, 0.0, 0.0), f.corona.w, t0, t1)
                 * edge.x * edge.y * edge.z * inLean.w * parts.z;

    // Arcs: jagged loops that stand on the surface or about the gun, each in
    // its own plane for a moment.
    float arcs = 0.0;
    float seen = smoothstep(5.0, 14.0, detail) * parts.w * inSide.w;
    for (int k = 0; k < int(f.arcs.w) && seen > 0.0; ++k) {
        float beat = t / f.reach2.y + float(k) * 0.37;
        uint h = scramble(seed ^ uint(int(floor(beat))) * 0x85ebca77u ^ uint(k) * 0x51u);
        if ((h & 0x30000u) == 0u) {
            continue;
        }
        float turn = 6.2832 * unit(h >> 4);
        vec3 along = vec3(0.0, cos(turn), sin(turn));
        vec3 flat_ = vec3(0.0, -along.z, along.y);
        float facing = dot(d, flat_);
        if (abs(facing) < 0.12) {
            continue;
        }
        float from = -0.35 * f.reach2.x * unit(h >> 9);
        float span = f.reach2.x * (0.7 + 0.8 * unit(h >> 14));
        float s = -dot(o, flat_) / facing;
        vec3 p = o + d * s;
        float x = (dot(p, along) - from) / span;
        if (s < t0 || s > t1 || x <= 0.0 || x >= 1.0) {
            continue;
        }
        float jag = noise1(x * 8.0, h) - 0.5 + 0.5 * (noise1(x * 21.0, h ^ 0x7u) - 0.5);
        float high = f.reach2.x * (0.3 + 0.5 * unit(h >> 7)) * sin(3.14159 * x) + 0.22 * jag;
        float thick = sqrt(0.03 * 0.03 + 0.4 * px * px);
        float lean2 = 1.0 + 4.0 * abs(x - 0.5);
        float gap = (p.x - high) / lean2;
        float phase = fract(beat);
        arcs += exp(-gap * gap / (thick * thick)) * (0.03 / thick) * (1.0 - phase) * smoothstep(0.0, 0.1, phase);
    }

    core = min(core, 2.0) * inShown.w * parts.x;
    float power = bright * inTint.w;
    vec3 spot = f.core.rgb * core * (0.35 + 0.65 * min(bright, 1.5));
    vec3 all = spot * mix(0.45, 1.0, clear) * inTint.w + light * power + f.corona.rgb * corona * power
             + f.arcs.rgb * arcs * seen * inTint.w;
    float hidden = 1.0 - clear * (1.0 - 0.3 * min(corona, 1.0) * f.cold.w) * (1.0 - 0.8 * min(core, 1.0));
    // Cooling it clears, or it would end as dark smoke.
    outColor = vec4(all, hidden * inTint.w * mix(0.2, 1.0, smoothstep(0.15, 0.7, bright)));
    outGlow = vec4((bloom * power + own_ * core * inTint.w * 0.8 + f.corona.rgb * corona * power) * f.hot.w, 0.0);
#ifdef EFFECT_OIT
    // At its near side, not its middle: a beam ends in there, about as deep,
    // and which of them was before the other would change with the view.
    submitEffect(clamp(mid - 1.0, t0, t1) * radius / (far * gl_FragCoord.w), outColor, outGlow.rgb);
#endif
}
