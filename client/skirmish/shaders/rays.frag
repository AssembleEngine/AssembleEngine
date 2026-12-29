#version 460
// A beam (src/effects.rs `BeamLook`): a white-hot core, a sheath of plasma
// that streams to the target in swells and packets, filaments that wind about
// it, a torn corona and the air's faint glow.
//
// Distances across are in the beam's radii as drawn, along in metres from the
// muzzle: what repeats along it keeps its size whatever its length. A layer
// is a Gaussian about the line, so what the eye's ray gathers of it between
// the beam's ends and the scene has a closed form (`through`). The sheath's
// noise has none: it is taken along the ray, where the sheath and the corona
// are, at about 8 places; at 3 where the beam is small on the screen, and once,
// on the side that faces the eye, where it is smaller yet. One way fades into
// the next.
// What is finer than a pixel gives way to its mean.
// A place where all the noise could make of it is too faint to see is not
// drawn, and where that is so of the sheath and the corona alone the noise is
// not taken.
#include "beams.glsl"
#define EFFECT_CAPTURE
#include "effects_oit.glsl"
#include "plasma_noise.glsl"
#include "march.glsl"

layout(location = 0) in vec3 inPlace;
layout(location = 1) flat in vec4 inFrom;
layout(location = 2) flat in vec4 inDir;
layout(location = 3) flat in vec4 inSide;
layout(location = 4) flat in vec4 inShown;
layout(location = 5) flat in vec4 inTint;
layout(location = 6) flat in vec4 inLife;
layout(location = 7) flat in uvec2 inLook;
layout(location = 0) out vec4 outColor;
layout(location = 1) out vec4 outGlow;

const float PI = 3.14159265;

float erf(float x) {
    float x2 = x * x;
    float r = 1.0 - exp(-x2 * (1.27324 + 0.147 * x2) / (1.0 + 0.147 * x2));
    return x < 0.0 ? -sqrt(r) : sqrt(r);
}

// Where the ray is nearest the line, from where to where it counts, how far
// it passes, squared, and the sine of the angle between them.
float mid, t0, t1, r2, across;

// What the ray gathers of exp(-k r^2): 1 straight across through the middle.
float through(float k) {
    float s = sqrt(k) * across;
    return exp(-k * r2) / across * 0.5 * (erf(s * (t1 - mid)) - erf(s * (t0 - mid)));
}

// The swells at `x` metres, -1 to 1: three waves at their own speeds, pushed
// about by noise.
float swells(vec4 w, float uneven, float x, float t, uint seed) {
    float at = x - w.y * t;
    float push = uneven * 5.0 * (noise1(at * w.x * 0.21, seed ^ 0x2du) - 0.5);
    float s = 0.5 * sin(at * w.x + push + float(seed & 63u))
            + 0.3 * sin((x - 1.45 * w.y * t) * w.x * 1.73 - push)
            + 0.2 * sin((x - 0.7 * w.y * t) * w.x * 0.47 + 2.0);
    return s * (1.0 - 0.3 * uneven) + uneven * (noise1(at * w.x * 0.5 + 5.0, seed ^ 0x3bu) - 0.5);
}

// The packets at `x`, 0 to 1: one a cell that runs with them, each in its own
// place and of its own strength, sharp in front and long behind. `blur`
// metres a pixel covers along the beam.
float packetsAt(vec4 p, float x, float t, float blur, uint seed) {
    float at = (x - p.z * t) / p.x;
    float cell = floor(at);
    float sum = 0.0;
    for (int k = -1; k <= 1; ++k) {
        uint h = scramble(uint(int(cell) + k) * 0x9e3779b1u ^ seed ^ 0x6du);
        float d = (at - cell - float(k) - 0.2 - 0.6 * unit(h)) * p.x;
        float size = p.y * (0.6 + 0.8 * unit(h >> 8));
        float wide = (d > 0.0 ? 0.45 : 1.6) * size;
        float seen = sqrt(wide * wide + blur * blur);
        float strength = unit(h >> 16);
        sum += (0.25 + 0.75 * strength * strength) * exp(-d * d / (seen * seen)) * (size / (size + blur));
    }
    return min(sum, 1.5);
}

// The sheath's noise `x` metres along and `q` radii from the line: how dense,
// about 1, and how much of a ridge, 0 to 1. Long along the beam, displaced by
// itself and turning slowly about the line as it streams.
vec2 plasma(Look l, float x, vec2 q, float t, float own, float middle, float fine, uint seed) {
    if (middle <= 0.0) {
        return vec2(1.0, 0.3);
    }
    float turn = 0.22 * x / own * l.stir.x + 0.9 * t;
    float c = cos(turn), s = sin(turn);
    vec3 p = vec3((x - l.flow.x * t) / own * l.stir.x, mat2(c, s, -s, c) * q * l.stir.y);
    vec2 bend = noise3(p * l.flow.y + 11.0, seed ^ 0xa3u) * 2.0 - 1.0;
    p += vec3(0.6 * bend.x, bend.yx * l.stir.y) * l.stir.z;
    vec2 m = noise3(p, seed ^ 0x1fu);
    float n = m.x;
    float ridge = 1.0 - abs(2.0 * m.y - 1.0);
    if (fine > 0.0) {
        // A finer field, faster.
        vec2 f = noise3(vec3(p.x * 2.3 - 1.1 * t * l.flow.x / own * l.stir.x, p.yz * 2.1) + 5.0, seed ^ 0x77u);
        n = mix(n, 0.65 * n + 0.35 * f.x, fine);
        ridge = mix(ridge, 1.0 - abs(2.0 * mix(m.y, f.y, 0.45) - 1.0), fine);
    }
    float dense = max(1.0 + 3.2 * l.stir.w * (n - 0.5), 0.05);
    return mix(vec2(1.0, 0.3), vec2(dense * sqrt(dense), ridge * ridge * ridge), middle);
}

// A filament's place across the beam at `x` metres.
vec2 threadAt(Look l, uint own, int k, float x, float t, float radius, float spread, out vec2 turned) {
    float sense = (k & 1) == 0 ? 1.0 : -0.8;
    float run = (x - 0.7 * l.flow.x * t) / radius;
    float angle = x / radius * l.wind.z * sense + t * l.wind.w * (0.6 + 0.8 * unit(own)) * sense + 6.2832 * unit(own >> 16)
                + 5.0 * (noise1(run * 0.055, own) - 0.5) + 1.2 * (noise1(run * 0.19, own ^ 0x9u) - 0.5);
    float out_ = l.wind.x * spread * (0.45 + 2.0 * noise1(run * 0.126 + 3.0, own ^ 0x5u));
    turned = out_ * l.wind.z * vec2(-sin(angle), cos(angle));
    return out_ * vec2(cos(angle), sin(angle));
}

// How much of it there is at `x`: it forms, runs on and breaks.
float threadLit(Look l, uint own, float x, float t, float radius) {
    float run = (x - 0.9 * l.flow.x * t) / radius;
    float torn = 0.3 + 0.4 * l.torn.x;
    return smoothstep(torn - 0.12, torn + 0.25, noise1(run * 0.092 + 9.0, own ^ 0x33u));
}

// How much of the corona there is where the sheath's noise is `n`: shreds
// that the sheath lets go of.
float shreds(float n) {
    return 2.0 * smoothstep(0.25, 0.8, 0.5 * n);
}

void main() {
    Look l = u.looks[inLook.x];
    uint seed = scramble(inLook.y);
    float radius = inFrom.w, own = inSide.w, len = inDir.w;
    float detail = inShown.x, t = inShown.z, flash = inShown.w, spread = inTint.w;

    // The ray, along the beam (metres) and across it (radii); its parameter is
    // in radii too.
    vec3 dir = inDir.xyz, side = inSide.xyz, up = cross(side, dir);
    vec3 eye = (u.camPos.xyz - inFrom.xyz) / radius;
    vec3 ray = inPlace - u.camPos.xyz;
    float far = length(ray);
    ray /= far;
    float ox = dot(eye, dir), dx = dot(ray, dir);
    vec2 o = vec2(dot(eye, side), dot(eye, up));
    vec2 d = vec2(dot(ray, side), dot(ray, up));
    across = max(length(d), 1e-3);
    vec2 into = d / across, beside = vec2(-into.y, into.x);
    mid = -dot(o, into) / across;
    float off = dot(o, beside);
    r2 = off * off;
    float reach = l.arcs.w * max(spread, 1.0);
    if (r2 >= reach * reach) {
        discard;
    }
    t0 = 0.0;
    t1 = 1e9;
    if (abs(dx) > 1e-5) {
        vec2 ends = (vec2(0.0, len / radius) - ox) / dx;
        t0 = max(t0, min(ends.x, ends.y));
        t1 = min(t1, max(ends.x, ends.y));
    } else if (ox < 0.0 || ox * radius > len) {
        discard;
    }
    float depth = texelFetch(AE_PROGRAM_IMAGE(0), ivec2(gl_FragCoord.xy), 0).r;
    float scene = depth > 0.0 ? (u.camPos.w / depth) * gl_FragCoord.w * far / radius : 1e9;
    t1 = min(t1, scene);
    if (t1 <= t0) {
        discard;
    }

    // Simpler the smaller it is: there is nothing finer to see.
    float count = clamp(3.0 + 0.9 * (detail - 4.0), 3.0, 8.0);
    float flat_ = 1.0 - smoothstep(3.2, 5.0, detail);

    // From end on, a place inside it, not its very tip.
    float inside = min(0.5 * (t1 - t0), 1.5 * (1.0 / across - 1.0));
    float at = clamp(mid, t0 + inside, t1 - inside);
    float x = (ox + at * dx) * radius;  // metres, the place that stands for the ray
    vec2 q = o + d * at;
    float px = 1.0 / max(detail, 1e-3);
    float blur = px * radius / max(across, 0.1);
    float window = 1.0 - r2 / (reach * reach);
    window *= window;
    // End on it is seen through all its length: no more than so much of it.
    float most = 2.5;

    float swell = swells(l.waves, l.torn.y, x, t, seed);
    float packet = l.packets.w > 0.0 ? packetsAt(l.packets, x, t, blur, seed) : 0.0;
    // Keep travelling knots visible even when the filaments are subpixel.
    // Filter along the beam in metres so zooming out loses contrast smoothly.
    float run = (x - t * l.flow.x) / (6.0 * own);
    float knot = noise1(run, seed ^ 0xbdu);
    float pulse = (knot - 0.5) * l.torn.y * (1.0 - smoothstep(0.5, 3.0, blur / own));
    float muzzle = l.ends.x * exp(-x / l.ends.z);
    float burn = l.ends.y * exp(-(len - x) / l.ends.z);
    float lead = smoothstep(0.0, 0.8 * own, x);
    // Its ends are round.
    float cap = 1.0 - clamp(min(x + 0.3 * radius, len - x) / (0.7 * radius), 0.0, 1.0);
    cap = max(sqrt(1.0 - cap * cap), 0.05);

    // The sheath's width and how bright it is here.
    float wide = spread * max(1.0 + l.waves.z * swell + 0.22 * l.packets.w * packet + 0.35 * burn - 0.2 * muzzle, 0.3) * cap;
    float gain = max(1.0 + l.waves.w * swell, 0.2) + l.packets.w * packet + muzzle + burn + 1.2 * flash;
    wide *= max(0.45, 1.0 + pulse);
    gain *= max(0.25, 1.0 + 1.4 * pulse);
    float sheathK = l.cold.w / (wide * wide);
    float coreWide = (1.0 + l.flow.z * (0.5 * swell + 0.3 * packet) + 0.3 * flash) * mix(0.4, 1.0, inLife.x) * cap;
    float coreK = l.core.w / (coreWide * coreWide);
    float coronaWide = spread * (1.0 + 0.5 * l.waves.z * swell + 0.5 * burn) * cap;
    coronaWide *= max(0.5, 1.0 + pulse);
    float coronaK = l.corona.w / (coronaWide * coronaWide);
    // Narrower than a pixel from afar, the core is spread over one.
    float coreSoft = coreK / (1.0 + 0.5 * coreK * px * px);

    float fine = smoothstep(9.0, 24.0, detail), middle = smoothstep(1.8, 5.5, detail);
    uint threadCount = uint(l.threads.w);
    float seen = smoothstep(2.0, 5.0, detail) * smoothstep(0.1, 0.4, across) * inLife.w;

    // The layers without their noise (core, sheath, corona, halo): as if it
    // were a ribbon, and through it.
    vec4 ribbon = vec4(0.0), volume = vec4(0.0);
    if (flat_ > 0.0) {
        float clear = smoothstep(-0.5, 0.5, scene - mid) / max(across, 0.4);
        ribbon = clear * exp(-vec4(coreSoft * dot(q, q), vec3(sheathK, coronaK, l.halo.w) * r2));
    }
    if (flat_ < 1.0) {
        volume = vec4(through(coreSoft), through(sheathK), through(coronaK), through(l.halo.w));
    }
    // What each is times, but for the noise.
    vec3 own_ = l.mid.rgb + inTint.rgb * l.mid.w;
    float coreGain = pow(coreSoft / coreK, 0.32) * (1.0 + l.flow.z * (0.6 * swell + 0.5 * packet) + 0.6 * burn + 1.5 * flash) * inLife.x * lead;
    float sheathGain = gain * inLife.y * lead;
    float coronaGain = window * (1.0 + 0.5 * l.waves.w * swell + 0.5 * flash + burn) * inLife.z * lead;
    float haloGain = window * inLife.z * lead;
    float threadGain = window * seen * (0.75 + 0.5 * swell + 0.8 * packet * min(l.packets.w, 1.0)) * lead;
    float arcGain = seen * l.arcs.x;
    float hides = l.hot.w * mix(0.25, 1.0, inLife.x);

    // The most that can be here: `plasma` and `shreds` at their greatest, and
    // a filament and an arc as far out as they go.
    bool noisy;
    {
        vec4 layers = mix(volume, ribbon, flat_);
        float high = 1.0 + 1.6 * l.stir.w;
        float dense = min(layers.y * mix(1.0, high * sqrt(high), middle), most) * sheathGain;
        float torn = min(layers.z * (1.0 + l.flow.w), most) * coronaGain;
        vec3 plasmaLight = max(max(l.cold.rgb, own_), l.hot.rgb) * dense * 2.25 + l.corona.rgb * torn;
        float plasmaHides = hides * (1.7 * dense + 0.7 * torn);
        // How much of the light here is the sheath's: elsewhere the noise only
        // tears the corona a little, and few places with no finer field do.
        float ofSheath = most3(own_) * min(layers.y, most) * sheathGain;
        float ofRest = most3(l.corona.rgb) * min(layers.z, most) * coronaGain + most3(l.halo.rgb) * min(layers.w, most) * haloGain;
        float share = smoothstep(0.03, 0.25, ofSheath / max(ofSheath + ofRest, 1e-6));
        count = mix(1.0, count, share);
        fine *= share;
        noisy = !faint(plasmaLight * inShown.y, plasmaLight * (l.torn.z * inShown.y), plasmaHides * inShown.y);

        float coreMost = min(layers.x, 2.0 * most) * coreGain;
        float farThread = 2.45 * l.wind.x * spread, farArc = 0.5 * l.wind.x + 1.4 * l.arcs.y + 0.27;
        float lean = 1.0 + pow(farThread * l.wind.z * radius / own, 2.0);
        vec2 gap = max(abs(off) - vec2(farThread, farArc), 0.0);
        vec2 thick = vec2(7.84 * l.wind.y * l.wind.y, 0.0009) + 0.4 * px * px;
        float strands = dot(exp(-gap * gap / (thick * vec2(lean, 1.0))), vec2(l.threads.w * threadGain / across, l.torn.w * arcGain));
        vec3 all = l.core.rgb * coreMost + plasmaLight + l.halo.rgb * min(layers.w, most) * haloGain + l.threads.rgb * strands;
        vec3 blooms = (plasmaLight + own_ * (0.6 * coreMost + strands)) * l.torn.z;
        if (faint(all * inShown.y, blooms * inShown.y, plasmaHides * inShown.y)) {
            discard;
        }
    }

    float core = 0.0, sheath = 0.0, corona = 0.0, halo = 0.0, ridge = 0.0, threads = 0.0;
    vec2 n;
    if (!noisy) {
        vec4 layers = mix(volume, ribbon, flat_);
        core = layers.x;
        sheath = layers.y;
        corona = layers.z;
        halo = layers.w;
        ridge = 0.3;
    }
    if (noisy && flat_ > 0.0) {
        // Once, on the skin that faces the eye.
        core = ribbon.x;
        sheath = ribbon.y;
        corona = ribbon.z;
        halo = ribbon.w;
        float skin = 0.5 / sheathK;
        n = plasma(l, x, q - into * sqrt(skin) * exp(-0.5 * r2 / skin), t, own, middle, fine, seed);
        n.y /= max(n.x, 0.05);
        corona *= mix(1.0, shreds(n.x), l.flow.w);
        sheath *= n.x;
        ridge = n.y;
    }
    if (noisy && flat_ < 1.0) {
        vec4 skin = vec4(core, sheath, corona, halo);
        float skinRidge = ridge;
        sheath = volume.y;
        corona = volume.z;
        // The noise along the ray, through where the sheath is and what
        // of the corona is seen: the sheath's mean is weighed by how
        // dense that is there, the corona's by its own.
        float half_ = sqrt(max(3.2 / min(sheathK, 1.6 * coronaK) - r2, 0.04)) / across;
        float m0 = max(mid - half_, t0), m1 = min(mid + half_, t1);
        n = vec2(0.0);
        float torn = 0.0, sum = 1e-5, round_ = 1e-5;
        March march = marchOver(mid, m0, m1, count);
        for (int i = march.first; i <= march.last && max(sheath, corona) > 0.002; ++i) {
            float dt;
            float s = marchAt(march, i, dt);
            if (dt <= 0.0) {
                continue;
            }
            vec2 p = o + d * s;
            float p2 = dot(p, p);
            vec2 here = plasma(l, (ox + s * dx) * radius, p, t, own, middle, fine, seed);
            float dense = dt * exp(-sheathK * p2), thin = dt * exp(-coronaK * p2);
            n += dense * here;
            sum += dense;
            torn += thin * shreds(here.x);
            round_ += thin;
        }
        n = vec2(n.x / sum, n.y / max(n.x, 1e-4));
        corona *= mix(1.0, torn / round_, l.flow.w);
        sheath *= n.x;
        ridge = mix(n.y, skinRidge, flat_);
        vec4 layers = mix(vec4(volume.x, sheath, corona, volume.w), skin, flat_);
        core = layers.x;
        sheath = layers.y;
        corona = layers.z;
        halo = layers.w;
    }
    // The filaments: where the ray passes each nearest, in closed form.
    float mx = (ox + mid * dx) * radius;
    for (int k = 0; k < int(threadCount) && seen > 0.0; ++k) {
        uint id = scramble(seed + uint(k) * 0x9e3779b9u);
        vec2 place = vec2(0.0), turned;
        float fx = mx;
        for (int i = 0; i < 2; ++i) {
            place = threadAt(l, id, k, fx, t, own, spread, turned);
            fx = mx + clamp(dot(place, into) / across * dx, -3.0, 3.0) * radius;
        }
        float lean = dot(turned, beside) * across * radius / own;
        float gap = (dot(place, beside) - off) / sqrt(1.0 + lean * lean);
        // Short bright beads ride the filaments. Their width and
        // radiance vary together, and soften below a pixel.
        float bead = smoothstep(0.62, 0.94, noise1((fx - t * l.flow.x * 0.35) / (2.0 * own), id ^ 0x21u));
        float width = l.wind.y * (1.0 + 1.8 * bead);
        float thick = sqrt(width * width + 0.4 * px * px);
        float depthOf = mid + dot(place, into) / across;
        threads += exp(-gap * gap / (thick * thick)) * (width / thick) / across * threadLit(l, id, fx, t, own)
                 * step(0.0, fx) * step(fx, len) * smoothstep(-0.2, 0.2, scene - depthOf);
    }
    // Arcs: each lives a moment in its stretch of the beam, out from the
    // sheath and back, jagged.
    float arcs = 0.0;
    for (int k = 0; k < int(l.torn.w) && seen > 0.0; ++k) {
        float beat = t / l.arcs.z + float(k) * 0.37;
        float stretch = 9.0 * own;
        float cell = floor(x / stretch + float(k) * 0.5);
        uint h = scramble(uint(int(cell)) * 0x9e3779b1u ^ uint(int(floor(beat))) * 0x85ebca77u ^ seed ^ uint(k) * 0x51u);
        float s = (x / stretch + float(k) * 0.5 - cell - 0.1 - 0.3 * unit(h)) / (0.25 + 0.3 * unit(h >> 8));
        if (s <= 0.0 || s >= 1.0 || (h & 0x30000u) == 0u) {
            continue;
        }
        float jag = noise1(s * 9.0, h) - 0.5 + 0.5 * (noise1(s * 23.0, h ^ 0x7u) - 0.5);
        float out_ = 0.5 * l.wind.x + l.arcs.y * sin(PI * s) * (0.6 + 0.8 * unit(h >> 12)) + 0.35 * jag;
        float angle = 6.2832 * unit(h >> 4) + 1.5 * (s - 0.5) + 1.2 * jag;
        float gap = dot(out_ * vec2(cos(angle), sin(angle)), beside) - off;
        float thick = sqrt(0.03 * 0.03 + 0.4 * px * px);
        float phase = fract(beat);
        arcs += exp(-gap * gap / (thick * thick)) * (0.03 / thick) * smoothstep(0.0, 0.15, phase) * (1.0 - phase) * (1.0 - phase);
    }

    // Spread wider it is dimmer (not by all of it: it is what is seen from
    // afar), or a distant beam would be white.
    core = min(core, 2.0 * most) * coreGain;
    // How dense the sheath is: its colour goes by it, so it whitens nowhere.
    float dense = min(sheath, most) * sheathGain;
    float heat = dense * (0.45 + 1.6 * ridge);
    vec3 body = mix(l.cold.rgb, own_, smoothstep(0.05, 0.55, heat));
    body = mix(body, l.hot.rgb, smoothstep(0.75, 1.9, heat));
    body *= dense * (0.35 + 1.9 * ridge) / (1.0 + 0.25 * dense);
    corona = min(corona, most) * coronaGain;
    halo = min(halo, most) * haloGain;
    threads *= threadGain;
    arcs *= arcGain;

    vec3 light = l.core.rgb * core + body + l.corona.rgb * corona + l.halo.rgb * halo + l.threads.rgb * (threads + arcs);
    // The sheath hides what is behind it, whose light would wash its colour
    // out; the corona a little.
    // What is left of one that is off is a glow, and hides little.
    float hidden = 1.0 - exp(-hides * (1.7 * dense + 0.7 * corona));
    outColor = vec4(light, hidden) * inShown.y;
    // The plasma blooms, in its colour; the core hardly.
    outGlow = vec4((body + l.corona.rgb * corona + own_ * (0.6 * core + threads + arcs)) * (l.torn.z * inShown.y), 0.0);
#ifdef EFFECT_OIT
    submitEffect(clamp(mid, t0, t1) * radius / (far * gl_FragCoord.w), outColor, outGlow.rgb);
#endif
}
