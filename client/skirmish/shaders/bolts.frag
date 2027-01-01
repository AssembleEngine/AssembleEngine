#version 460
// A bolt of plasma (src/effects.rs `Plasma`): a white-hot core, an envelope
// that noise streams back through, filaments winding between the two, and a
// corona. Lengths are the bolt's radii, `x` along it from its tail.
//
// The core, the corona and the filaments are thin or smooth enough to be
// integrated along the eye's ray at once; the envelope is marched. What is
// finer than a pixel is spread over one, and noise that would be gives way
// to its mean, so a distant bolt is smooth and cheap.
#include "beams.glsl"
#define EFFECT_CAPTURE
#include "effects_oit.glsl"
#include "plasma_noise.glsl"
#include "march.glsl"

layout(location = 0) in vec3 inPlace;
layout(location = 1) flat in vec4 inTail;
layout(location = 2) flat in vec4 inDir;
layout(location = 3) flat in vec4 inShown;
layout(location = 4) flat in vec4 inTint;
layout(location = 5) flat in uvec2 inLook;
layout(location = 0) out vec4 outColor;
layout(location = 1) out vec4 outGlow;

const float REACH = 2.0;   // the corona's
const float THICK = 1.3;   // the envelope's: nothing of it is seen farther out
const float MOST_STEPS = 14.0;

// How wide a layer is, of its widest, `v` of the way from tail to nose:
// v^tail * sqrt(1 - v^nose), which is greatest where v^nose is 2 tail /
// (2 tail + nose).
float profile(float v, float tail, float nose) {
    v = clamp(v, 0.0, 1.0);
    float top = 2.0 * tail / (2.0 * tail + nose);
    float most = pow(top, tail / nose) * sqrt(1.0 - top);
    return pow(v, tail) * sqrt(max(1.0 - pow(v, nose), 0.0)) / most;
}

void main() {
    Plasma p = u.plasmas[inLook.x];
    uint seed = scramble(inLook.y);
    float radius = inTail.w;
    float len = inDir.w;
    float detail = inShown.z;  // pixels a radius
    float age = inTint.w;

    // The ray, along the bolt and across it.
    vec3 dir = inDir.xyz;
    vec3 side = normalize(cross(dir, abs(dir.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0)));
    vec3 up = cross(side, dir);
    vec3 eye = (u.camPos.xyz - inTail.xyz) / radius;
    vec3 ray = inPlace - u.camPos.xyz;
    float far = length(ray);
    ray /= far;
    float ox = dot(eye, dir), dx = dot(ray, dir);
    vec2 o = vec2(dot(eye, side), dot(eye, up));
    vec2 d = vec2(dot(ray, side), dot(ray, up));
    float across = max(length(d), 1e-3);  // the sine of the angle to it
    vec2 into = d / across;
    vec2 beside = vec2(-into.y, into.x);

    // Where it passes the line nearest, how far from it, and in how long it
    // is through the corona.
    float mid = -dot(o, into) / across;
    float off = dot(o, beside);
    float r2 = off * off;
    if (r2 >= REACH * REACH) {
        discard;
    }
    // What shows of the bolt: not what is still in the gun or is already in
    // its target, nor what the scene hides.
    float t0 = 0.0, t1 = 1e9;
    if (abs(dx) > 1e-5) {
        vec2 ends = (inShown.xy - ox) / dx;
        t0 = max(t0, min(ends.x, ends.y));
        t1 = min(t1, max(ends.x, ends.y));
    } else if (ox < inShown.x || ox > inShown.y) {
        discard;
    }
    float depth = texelFetch(AE_PROGRAM_IMAGE(0), ivec2(gl_FragCoord.xy), 0).r;
    // The view depth is the clip w.
    float scene = depth > 0.0 ? (u.camPos.w / depth) * gl_FragCoord.w * far / radius : 1e9;
    t1 = min(t1, scene);
    if (t1 <= t0) {
        discard;
    }

    // The place on the line that stands for the ray: from end on, the
    // nearest that shows.
    float t = clamp(mid, t0, t1);
    float x = ox + t * dx;
    vec2 at = o + d * t;
    float near2 = min(dot(at, at), REACH * REACH);
    float clear = smoothstep(-0.5, 0.5, scene - mid);
    if (p.broken.y > 0.0) {
        // Straight into a nozzle the ray ends at its back wall, before it is nearest
        // the line and past the plume's head: what it went through on the way
        // stands for it.
        float beyond = smoothstep(0.05, 0.35, across);
        x = min(x, len * mix(0.75, 1.0, beyond));
        clear = mix(1.0, clear, beyond);
    }
    float v = x / len;
    float back = len - x;                  // from its nose
    float stream = age * p.flow.x / radius;  // how far its plasma has run back
    float along = min(1.0 / across, 4.0);  // how much longer than across it looks through it
    float px = 1.0 / max(detail, 1e-3);
    float window = 1.0 - near2 / (REACH * REACH);
    window *= window;

    // Broad swells: its thickness and how hot it is.
    float swell = noise1((back - stream) * 0.092 + 31.0, seed) * 0.65
                + noise1((back - 1.3 * stream) * 0.23 + 7.0, seed ^ 0x51u) * 0.35;
    // Seen along its flight its lumps would crowd together into a flame's.
    float stir = p.stir.w * mix(0.3, 1.0, smoothstep(0.3, 0.95, across));
    float loose = 1.0 - clamp(v, 0.0, 1.0);  // less coherent to the tail
    float lead = (v - 1.0 + 0.6 * p.flow.z) / p.flow.z;
    float head = p.flow.y * exp(-lead * lead);
    float energy = smoothstep(0.0, 0.4, v) * (1.0 + head);

    // Bright knots race down the narrowing tail. Keep the nose continuous
    // and filter the breaks away when foreshortening crowds them together.
    float ripple = noise1((back - stream) * 0.42, seed ^ 0xd3u);
    float contrast = smoothstep(0.6, 2.4, detail * across) * (1.0 - smoothstep(0.52, 0.91, v));
    float knots = mix(1.0, 0.47 + 1.05 * smoothstep(0.33, 0.70, ripple), contrast);
    energy *= knots;

    vec3 tint = inTint.rgb;
    vec3 coreColor = p.core.rgb + tint * p.tinted.x;
    vec3 bodyColor = p.envelope.rgb + tint * p.tinted.y;
    vec3 coronaColor = p.corona.rgb + tint * p.tinted.z;
    vec3 threadColor = p.threads.rgb + tint * p.tinted.w;

    // The core: straight and steady. Narrower than a pixel from afar, it is
    // spread over one.
    float wide = max(profile(clamp(v, 0.02, 0.985), p.shape[0].x, p.shape[0].y), 0.05);
    float sharp = p.core.w / (wide * wide);
    float soft = sharp / (1.0 + 0.5 * sharp * px * px);
    float hot = sqrt(soft / sharp) * exp(-soft * near2) * along * clear;
    if (p.broken.y > 0.0) {
        // Shock diamonds: where the jet has narrowed again behind its nozzle, each
        // fainter than the one before. Too small to tell apart, they are their mean.
        float nth = back / p.broken.z;
        float ring = 0.5 + 0.5 * cos(6.2831853 * nth);
        ring = mix(0.3125, ring * ring * ring, smoothstep(3.0, 8.0, detail * p.broken.z * across));
        hot *= 1.0 + p.broken.y * ring * smoothstep(0.3, 0.8, nth) * exp(-0.35 * nth);
    }
    hot *= knots * smoothstep(0.05, 0.6, v) * (1.0 - smoothstep(0.94, 0.985, v)) * (0.8 + 0.4 * swell) * (1.0 + 0.5 * head);

    // The corona, and the wake it leaves.
    wide = max(profile(clamp(v, 0.0, 0.985), p.shape[1].x, p.shape[1].y), 0.1);
    float halo = exp(-p.corona.w * near2 / (wide * wide)) * window * min(along, 2.0) * clear
               * smoothstep(-0.05, 0.5, v) * (1.0 - smoothstep(0.92, 1.0, v)) * (0.75 + 0.5 * swell);
    float wake = 0.0;
    if (p.shape[1].z > 0.0 && v < 0.3) {
        // It ends in nothing, wherever it is cut short.
        wake = p.shape[1].w * exp(min(v, 0.0) / p.shape[1].z) * (1.0 - smoothstep(0.0, 0.3, v))
             * smoothstep(0.0, 1.0, (x - inShown.x) / max(0.7 * -inShown.x, 1.0)) * exp(-22.0 * near2) * clear
             * (0.4 + 0.6 * swell) * min(along, 2.0);
    }

    // The envelope, marched through.
    float fine = smoothstep(9.0, 24.0, detail);
    float middle = smoothstep(3.0, 10.0, detail);
    float body = 0.0, burn = 0.0;
    float span = sqrt(max(THICK * THICK - r2, 0.0)) / across;
    float m0 = max(mid - span, t0), m1 = min(mid + span, t1);
    if (abs(dx) > 1e-5) {
        // From its tail to its nose, all steps inside: one that fell past an
        // end would show as a ring there.
        vec2 ends = (vec2(0.0, len) - ox) / dx;
        m0 = max(m0, min(ends.x, ends.y));
        m1 = min(m1, max(ends.x, ends.y));
    }
    if (r2 < THICK * THICK && m1 > m0) {
        March march = marchOver(mid, m0, m1, min(5.0 + 0.35 * detail, MOST_STEPS));
        for (int k = march.first; k <= march.last; ++k) {
            float dt;
            float s = marchAt(march, k, dt);
            if (dt <= 0.0) {
                continue;
            }
            float sx = ox + s * dx;
            float sv = sx / len;
            if (sv <= 0.0 || sv >= 1.0) {
                continue;
            }
            vec2 q = o + d * s;
            float w = profile(sv, p.shape[0].z, p.shape[0].w);
            w *= 1.0 + stir * (0.25 + 0.5 * loose) * (swell - 0.5);
            float n = 0.5, ridge = 0.35;
            if (middle > 0.0) {
                // Long in the bolt's direction, and displaced by itself.
                vec3 c = vec3((len - sx - stream) * p.stir.x, q * p.stir.y);
                vec2 bend = noise3(c * 0.6 + 11.0, seed ^ 0xa3u) * 2.0 - 1.0;
                c += vec3(bend.x * 0.5, bend.yx * p.stir.y) * p.stir.z;
                vec2 m = noise3(c, seed ^ 0x1fu);
                n = mix(0.5, m.x, middle);
                float lines = 1.0 - abs(2.0 * m.y - 1.0);
                if (fine > 0.0) {
                    vec2 f = noise3(c * vec3(2.1, 2.3, 2.3) + 5.0, seed ^ 0x77u);
                    n = mix(n, 0.65 * n + 0.35 * f.x, fine);
                    lines = mix(lines, 1.0 - abs(2.0 * mix(m.y, f.y, 0.4) - 1.0), fine);
                }
                ridge = mix(0.35, lines * lines * lines, middle);
            }
            // Noise eats into it, the more the farther out and back.
            float q2 = dot(q, q) / max(w * w, 2e-3);
            float eaten = stir * (0.6 + 0.8 * loose);
            float dense = exp(-p.envelope.w * q2 * clamp(1.0 + eaten * 2.0 * (0.5 - n), 0.6, 2.5));
            float clump = max(1.0 + eaten * 3.4 * (n - 0.5), 0.0);
            dense *= clump * sqrt(clump);
            dense *= smoothstep(0.0, 0.25, sv) * (1.0 - smoothstep(0.75 * THICK, THICK, length(q)));
            body += dense * dt;
            // Hot only close to the core, so its edge stays its own colour.
            burn += dense * exp(-3.0 * q2) * (0.12 + 2.4 * ridge) * dt;
        }
        // Through the middle of a steady one, seen from its side: 1.
        float unitPath = sqrt(p.envelope.w / 3.14159265);
        body *= unitPath;
        burn *= unitPath * 1.4142;
        body = min(body, 3.0);
        burn = min(burn, 3.0);
    }

    // The filaments: curves that wind unevenly about the core, broken here
    // and there, more so to the tail.
    float threads = 0.0;
    float mid_x = ox + mid * dx;
    float seen = smoothstep(1.65, 5.0, detail) * smoothstep(0.15, 0.5, across);
    int count = int(p.threads.w);
    for (int k = 0; k < count && seen > 0.0; ++k) {
        uint own = scramble(seed + uint(k) * 0x9e3779b9u);
        float sense = (k & 1) == 0 ? 1.0 : -0.7;
        float spin = p.wind.w * (0.7 + 0.6 * unit(own)) * sense;
        vec2 place = vec2(0.0), turned = vec2(0.0);
        float fx = mid_x;
        // It is nearer or farther than the line, so at another part of it.
        for (int i = 0; i < 2; ++i) {
            float b = len - fx;
            float run = b - stream * (0.8 + 0.4 * unit(own >> 8));
            float angle = b * p.wind.z * sense + age * spin + 6.2832 * unit(own >> 16)
                        + 6.0 * (noise1(run * 0.105, own) - 0.5)
                        + 1.2 * (noise1(run * 0.33, own ^ 0x9u) - 0.5);
            float out_ = p.wind.x * (0.2 + 1.6 * noise1(run * 0.25 + 3.0, own ^ 0x5u))
                       * profile(clamp(fx / len, 0.0, 0.98), p.shape[0].z, p.shape[0].w);
            place = out_ * vec2(cos(angle), sin(angle));
            turned = out_ * p.wind.z * vec2(-sin(angle), cos(angle));
            fx = mid_x + clamp(dot(place, into) / across * dx, -2.0, 2.0);
        }
        float lean = dot(turned, beside) * across;
        float away = (dot(place, beside) - off) / sqrt(1.0 + lean * lean);
        float thick = sqrt(p.wind.y * p.wind.y + 0.4 * px * px);
        float fv = fx / len;
        float run = len - fx - stream * 1.1;
        float torn = mix(0.5, 0.5 + 0.4 * p.broken.x, 1.0 - clamp(fv, 0.0, 1.0));
        float lit = smoothstep(torn - 0.12, torn + 0.22, noise1(run * 0.23 + 9.0, own ^ 0x33u));
        // Behind the core it is seen through it.
        float front = 0.75 - 0.25 * clamp(dot(place, into) / max(p.wind.x, 1e-3), -1.0, 1.0);
        threads += exp(-away * away / (thick * thick)) * (p.wind.y / thick) * lit * front
                 * smoothstep(0.1, 0.5, fv) * (1.0 - smoothstep(0.93, 0.985, fv));
    }
    threads *= seen * clear;

    vec3 plasma = bodyColor * (body + wake) * mix(energy, 1.0, wake / max(body + wake, 1e-4)) + p.hot.rgb * burn * energy;
    // The core cools to its plasma's colour at the tail.
    vec3 light = mix(bodyColor + p.hot.rgb, coreColor, smoothstep(0.15, 0.7, v)) * hot + plasma + coronaColor * halo + threadColor * threads;
    // The envelope hides what is behind it, whose light would wash its
    // colour out; the corona a little.
    float hidden = 1.0 - exp(-p.hot.w * (1.5 * body * smoothstep(0.0, 0.3, v) + 0.6 * halo + wake));
    // As it fades it hides longer than it shines, or the ground's colour
    // would mix with its own.
    float shown = inShown.w;
    float over = hidden * shown * (2.0 - shown);
    // Laid over the scene twice, which its brightness is tuned for.
    outColor = vec4(light * shown * (2.0 - over), over * (2.0 - over));
    // It is the plasma that blooms, so the bloom has its colour.
    outGlow = vec4((bodyColor * (body * energy + hot + wake) + coronaColor * halo) * (2.0 * p.flow.w * inShown.w), 0.0);
#ifdef EFFECT_OIT
    submitEffect(clamp(mid, t0, t1) * radius / (far * gl_FragCoord.w), outColor, outGlow.rgb);
#endif
}
