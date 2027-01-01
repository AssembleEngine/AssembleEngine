#version 460
// A group's icon (icons.vert): its role's shape in the side's colour, a
// dark rim, a white one about it along the part of its units that is
// selected, and the count.
#include "icons.glsl"

layout(location = 0) in vec2 inAt;
layout(location = 1) flat in vec4 inLook;
layout(location = 2) flat in uvec3 inKind;
layout(location = 0) out vec4 outColor;

float box(vec2 p, vec2 b) {
    vec2 d = abs(p) - b;
    return length(max(d, 0.0)) + min(max(d.x, d.y), 0.0);
}

float segment(vec2 p, vec2 a, vec2 b) {
    vec2 e = b - a;
    return length(p - a - e * clamp(dot(p - a, e) / dot(e, e), 0.0, 1.0));
}

// The distance to the shape's edge, of its half size (inside: below 0):
// true at the corners too, so the rims go round them.
float shape(uint role, vec2 p) {
    if (role == 0u) { // light: a disc
        return length(p) - 0.80;
    }
    if (role == 1u) { // gunner: a triangle, up
        const vec2 TOP = vec2(0.0, -0.95), FOOT = vec2(0.95, 0.72);
        vec2 q = vec2(abs(p.x), p.y);
        float edge = min(segment(q, TOP, FOOT), segment(q, FOOT, vec2(0.0, FOOT.y)));
        vec2 e = FOOT - TOP;
        bool inside = q.y < FOOT.y && (q.x - TOP.x) * e.y < (q.y - TOP.y) * e.x;
        return inside ? -edge : edge;
    }
    if (role == 2u) { // amphibious: a hull, flat above
        const vec2 MIDDLE = vec2(0.0, -0.45);
        const float DECK = -0.42;
        vec2 q = vec2(abs(p.x), p.y);
        vec2 corner = vec2(0.9995, DECK);
        if (q.y > DECK) {
            float arc = length(q - MIDDLE) - 1.0;
            return arc > 0.0 ? arc : max(arc, DECK - q.y);
        }
        return segment(q, vec2(0.0, DECK), corner);
    }
    if (role == 3u) { // heavy: a diamond
        return box(vec2(p.x + p.y, p.x - p.y) * 0.70711, vec2(0.70711));
    }
    if (role == 5u) { // a jet: a dart, its tail notched
        const vec2 NOSE = vec2(0.0, -1.0), WING = vec2(0.86, 0.80), NOTCH = vec2(0.0, 0.38);
        vec2 q = vec2(abs(p.x), p.y);
        float edge = min(segment(q, NOSE, WING), segment(q, WING, NOTCH));
        vec2 a = WING - NOSE, b = NOTCH - WING;
        bool inside = (q.x - NOSE.x) * a.y < (q.y - NOSE.y) * a.x && (q.x - WING.x) * b.y < (q.y - WING.y) * b.x;
        return inside ? -edge : edge;
    }
    if (role == 6u) { // a gunship: a cross of rotor blades about its body
        vec2 q = abs(vec2(p.x + p.y, p.x - p.y) * 0.70711);
        return min(min(box(q, vec2(1.0, 0.20)), box(q, vec2(0.20, 1.0))), length(p) - 0.52);
    }
    if (role == 7u) { // a scout: an eye, a ring about its pupil
        float r = length(p);
        return min(abs(r - 0.72) - 0.17, r - 0.26);
    }
    if (role == 8u) { // ship: a hull from above, its bow up
        vec2 q = vec2(abs(p.x), p.y);
        const vec2 BOW = vec2(0.0, -1.0), SIDE = vec2(0.52, -0.15), STERN = vec2(0.52, 0.92);
        float edge = min(min(segment(q, BOW, SIDE), segment(q, SIDE, STERN)), segment(q, STERN, vec2(0.0, STERN.y)));
        vec2 e = SIDE - BOW;
        bool inside = q.x < SIDE.x && q.y < STERN.y && (q.x - BOW.x) * e.y < (q.y - BOW.y) * e.x;
        return inside ? -edge : edge;
    }
    if (role == 9u) { // submarine: a long hull with its sail
        float hull = segment(p, vec2(-0.58, 0.22), vec2(0.58, 0.22)) - 0.42;
        return min(hull, box(p - vec2(0.08, -0.32), vec2(0.22, 0.30)));
    }
    // A building: a square with a notch in its roof.
    return max(box(p, vec2(0.80)), -box(p - vec2(0.0, -0.80), vec2(0.28, 0.34)));
}

// 3x5 glyphs: digits, 'k', '.'; the top row's left pixel the highest bit.
const uint GLYPHS[12] = uint[12](31599u, 11415u, 29671u, 29647u, 23497u, 31183u, 31215u, 29257u, 31727u, 31695u, 23469u, 2u);

float digits(vec2 p, uint word, float dot_) {
    int n = 0;
    while (n < 4 && ((word >> (8 * n)) & 0xffu) != 0xffu) ++n;
    vec2 cell = floor(p / dot_ + vec2(float(n) * 2.0 - 0.5, 0.0));
    if (cell.x < 0.0 || cell.y < 0.0 || cell.y > 4.0) return 0.0;
    int k = int(cell.x) / 4, x = int(cell.x) % 4;
    if (k >= n || x > 2) return 0.0;
    return float((GLYPHS[(word >> (8 * k)) & 0xffu] >> (14 - int(cell.y) * 3 - x)) & 1u);
}

void main() {
    float size = inLook.x;
    float d = shape(inKind.x, inAt / size) * size;
    float rimWidth = clamp(size * 0.18, 1.0, 2.5);
    float fill = clamp(0.5 - d - rimWidth * 0.5, 0.0, 1.0);
    float rim = clamp(0.5 - d + rimWidth * 0.5, 0.0, 1.0);
    vec3 side = u.sides[min(inKind.y, 5u)].rgb;
    float selected = inLook.z;
    vec3 color = FLAG(WHITE) ? mix(side, vec3(1.0), step(1e-3, selected)) : side;
    vec4 icon = vec4(color * fill, 1.0) * rim * vec4(1.0, 1.0, 1.0, mix(0.8, 1.0, fill));
    if (!FLAG(WHITE) && selected > 0.0) {
        // Clockwise from the top, the selected part of a turn.
        float turn = atan(inAt.x, -inAt.y) / 6.2831853;
        turn = turn < 0.0 ? turn + 1.0 : turn;
        float white = clamp(0.5 - d + rimWidth * 0.5 + 2.0, 0.0, 1.0) * (1.0 - rim) * step(turn, selected);
        icon += vec4(1.0) * white;
    }
    if (inKind.z != ~0u) {
        float dot_ = max(1.0, round(u.screen.y / 1080.0 * 1.4));
        vec2 p = inAt - vec2(0.0, size * 1.0 + rimWidth + 1.0);
        float ink = digits(p, inKind.z, dot_);
        float shade = 0.0;
        for (int k = 0; k < 9; ++k) shade = max(shade, digits(p + vec2(k % 3 - 1, k / 3 - 1), inKind.z, dot_));
        vec4 text = vec4(vec3(ink), max(ink, 0.85 * shade));
        icon = text + icon * (1.0 - text.a);
    }
    outColor = icon * inLook.y;
}
