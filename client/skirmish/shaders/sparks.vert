#version 460
// The sparks of a spray (src/flares.rs), a quad each: where one is follows
// from its age alone. One is drawn from where it was an exposure ago to where
// it is.
#include "beams.glsl"
#include "plasma_noise.glsl"

layout(location = 0) out vec2 outPlace;       // along it from its tail and across, half widths
layout(location = 1) flat out vec4 outShape;  // its length, half widths; how ragged; its seed; pixels a half width
layout(location = 2) flat out vec4 outTint;   // exposed; w: how much it shows

const vec2 CORNERS[6] = vec2[](vec2(0, -1), vec2(1, -1), vec2(1, 1), vec2(0, -1), vec2(1, 1), vec2(0, 1));
const float LEAST_PIXELS = 0.75;

uint state;

float next() {
    state = scramble(state + 0x9e3779b9u);
    return unit(state);
}

vec3 anyWay() {
    float z = next() * 2.0 - 1.0, a = 6.2831853 * next();
    return vec3(sqrt(1.0 - z * z) * vec2(cos(a), sin(a)), z).xzy;
}

// How far one that left with `v` has come in `t` (gravity, then drag).
vec3 gone(vec3 v, float g, float k, float t) {
    float slowed = (1.0 - exp(-k * t)) / k;
    return v * slowed - vec3(0.0, g, 0.0) * (t - slowed) / k;
}

void main() {
    Beam b = beams[gl_InstanceIndex + ae_program.pad];
    Spark s = u.sparks[b.look.x - 1u];
    uint n = uint(gl_VertexIndex) / 6u;
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    outPlace = vec2(0.0);
    outShape = vec4(0.0);
    outTint = vec4(0.0);
    // All of it is over: it waits for its place in the ring to come round.
    float since = u.pixel.y - b.flight.x;
    if (n >= uint(b.to.w) || since >= b.flight.y + s.motion.w) {
        return;
    }
    state = scramble(b.look.y ^ (n + 1u) * 0x632be5abu);
    float left = (float(n) + next()) / b.to.w;
    float age = since - b.flight.y * left;
    float life = mix(s.motion.z, s.motion.w, next());
    if (age <= 0.0 || age >= life) {
        return;
    }
    vec3 from = mix(b.life.xyz, b.from.xyz, left);
    vec3 N = b.look.w == MET_GROUND ? groundNormal(b.from.xz) : b.to.xyz;
    vec3 D = b.side.xyz;

    // Which way: off the surface every way, close to its normal, along it, or
    // the way the shot bounces, which more do the more it grazes.
    float square = clamp(dot(-D, N), 0.0, 1.0);
    vec4 ways = s.ways;
    if (b.look.w != 0u) {
        ways *= vec4(1.0, 0.4 + 0.8 * square, 1.3 - 0.6 * square, 0.2 + 1.8 * (1.0 - square));
    }
    float pick = next() * (ways.x + ways.y + ways.z + ways.w);
    vec3 any = anyWay();
    vec3 bounce = reflect(D, N);
    vec3 slide = bounce - N * dot(bounce, N);
    vec3 way;
    if (pick < ways.x) {
        way = any * sign(dot(any, N) + 1e-4) + 0.15 * N;
    } else if (pick < ways.x + ways.y) {
        way = N + 0.32 * any;
    } else if (pick < ways.x + ways.y + ways.z) {
        way = normalize(any - N * dot(any, N) + 1e-3) + N * (0.08 + 0.35 * next()) + 0.9 * slide;
    } else {
        way = (b.look.w == 0u ? N : bounce) + 0.28 * any + 0.1 * N;
    }
    float fast = next();
    vec3 v = normalize(way) * mix(s.motion.x, s.motion.y, fast * sqrt(fast)) + b.glow.xyz;

    float g = s.physics.x, k = s.physics.y;
    // Most are small.
    float big = next();
    big *= big;
    big *= big;
    float size = mix(s.hot.w, s.mid.w, big) * mix(0.75, 1.0, min(b.side.w, 1.5));
    float before = max(age - s.physics.z * (0.6 + 0.8 * next()), 0.0);
    vec3 head = gone(v, g, k, age), tail = gone(v, g, k, before);
    // It comes to rest where it gets back to the ground.
    if (s.cold.w > 0.5 && b.look.w == MET_GROUND && dot(head, N) < 0.0) {
        float lo = 0.0, hi = age;
        for (int i = 0; i < 8; ++i) {
            float half_ = 0.5 * (lo + hi);
            if (dot(gone(v, g, k, half_), N) > 0.0) {
                lo = half_;
            } else {
                hi = half_;
            }
        }
        head = gone(v, g, k, lo);
        tail = before < lo ? tail : head;
    }
    head += from + N * 0.5 * size;
    tail += from + N * 0.5 * size;

    vec3 look = u.camPos.xyz - head;
    float px = max(u.pixel.x * length(look), 1e-6);
    float wide = max(size, LEAST_PIXELS * px);
    vec3 line = head - tail;
    float len = length(line);
    look = normalize(look);
    vec3 along = line - look * dot(line, look);
    float seen = length(along);
    along = seen > 1e-4 ? along / seen : normalize(cross(look, abs(look.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0)));
    vec3 across = cross(along, look);
    vec2 c = CORNERS[gl_VertexIndex % 6];
    vec3 place = mix(tail - along * wide, head + along * wide, c.x) + across * (c.y * wide);
    gl_Position = u.viewProj * vec4(place, 1.0);
    outPlace = vec2(mix(-1.0, seen / wide + 1.0, c.x), c.y);
    outShape = vec4(seen / wide, s.physics.w, float(state & 1023u), wide / px);

    // It cools at its own pace.
    float old = age / life;
    float cool = clamp(old * (0.75 + 0.5 * next()), 0.0, 1.0);
    vec3 tint = cool < 0.45 ? mix(s.hot.rgb, s.mid.rgb, cool / 0.45) : mix(s.mid.rgb, s.cold.rgb, (cool - 0.45) / 0.55);
    // Thinner than a pixel it dims, but not out of sight.
    outTint = vec4(tint, max(size / wide, 0.3) * (1.0 - smoothstep(0.75, 1.0, old)));
}
