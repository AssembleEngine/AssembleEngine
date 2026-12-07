// A unit's shape (units.vert and units_shadow.vert): a dart (tetrahedron)
// pointing along the unit's forward axis, 12 vertices from gl_VertexIndex.

// Local frame: x forward, y up, z to the side; in body radii.
const vec3 CORNERS[4] = vec3[](
    vec3(1.3, 0.25, 0.0),  // nose
    vec3(-0.9, 0.0, -0.8), // left tail
    vec3(-0.9, 0.0, 0.8),  // right tail
    vec3(-0.5, 0.9, 0.0)   // top
);
const uint FACES[12] = uint[](0u, 1u, 3u, 0u, 3u, 2u, 1u, 2u, 3u, 0u, 2u, 1u);

vec3 place(Unit unit, vec3 local) {
    return unit.pos + rotate(unit.rot, local) * unit.size;
}

// Face `face`'s corners (as the vertices give them) and its outward normal:
// the darts are flat-shaded (units.vert, and units.frag's RESOLVE).
vec3 dartFace(Unit unit, uint face, out vec3 a, out vec3 b, out vec3 c) {
    a = place(unit, CORNERS[FACES[face * 3u]]);
    b = place(unit, CORNERS[FACES[face * 3u + 1u]]);
    c = place(unit, CORNERS[FACES[face * 3u + 2u]]);
    vec3 n = normalize(cross(b - a, c - a));
    // Outward: away from the dart's centre.
    vec3 centre = place(unit, vec3(-0.25, 0.3, 0.0));
    return dot(n, (a + b + c) / 3.0 - centre) < 0.0 ? -n : n;
}

// The dart's colour: its class's, white while selected (the HUD's).
vec3 dartColor(Unit unit, uint row) {
#ifndef MIRROR
    if (selectedRow(row)) {
        return vec3(1.0);
    }
#endif
    return u.classes[unit.cls].rgb;
}
