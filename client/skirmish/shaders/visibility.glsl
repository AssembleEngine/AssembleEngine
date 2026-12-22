// The visibility buffer (`visibility`, R32G32_UINT): the opaque surface of
// each pixel of the main view, written by the depth prepass
// (`prepass_visibility.frag` for the opaque models, `prepass_terrain.frag`,
// `units_models_prepass.frag` for the alpha-masked models). 64 bits:
//   x: bit 31 the kind (0 terrain, 1 model), bit 30 spare (0), bits 20..29
//      the normal's first octahedral coordinate, bits 0..19 the object;
//   y: bits 11..31 the triangle, bits 1..10 the normal's second
//      octahedral coordinate, bit 0 the wireframe (terrain). (Not the
//      wireframe in bit 31: with its test there the terrain's shading ran
//      9 to 12% slower on NVIDIA.)
// The sky is all ones (the prepass's clear): a surface's x has bit 30
// clear, so no surface reads as the sky.
//   terrain: the object and the triangle hold the CBT leaf (its instance in
//            the terrain's draw, `terrain.leaves`): its low 20 bits, and
//            the rest above them (up to 2^21 leaves, frame.rs
//            MAX_DRAW_LEAVES). The normal is the ground's (`groundNormalAt`:
//            its slopes filtered, slopes.rs), as the terrain's shading takes
//            it.
//   model:   the object is the unit's row; the triangle is its first
//            index's place in `engine.models.indices` / 3 (the prepass
//            draws models non-indexed, PULL in units_models.vert, so the
//            provoking vertex names the triangle; no gl_PrimitiveID, which
//            needs the geometryShader feature). The triangle gives its slot
//            in its class's commands (`engine.models.triangles`), and the
//            slot the draw record (units_models.frag.glsl's resolveModel).
//            The normal is the skinned vertex normal, interpolated (no
//            normal map), reversed on a back face (a two-sided command's,
//            by its winding: glTF's rule, as the shading reverses it).
// The normal is a unit vector folded onto the octahedron, 10 bits a
// coordinate (about 0.2 degrees). The wireframe (debug) is drawn by the
// prepass over the surfaces as terrain with the wireframe bit
// (`prepass_wire.frag`): the terrain's shading gives those pixels the
// line's colour.
#ifndef AE_VISIBILITY_GLSL
#define AE_VISIBILITY_GLSL
const uint VIS_SKY = 0xffffffffu;
const uint VIS_MODEL = 1u << 31u;
const uint VIS_WIRE = 1u;
const uint VIS_OBJECT_BITS = 20u;
const uint VIS_NORMAL_SHIFT = 1u; // in y
const uint VIS_TRIANGLE_SHIFT = 11u;
const uint VIS_OBJECT_MASK = (1u << VIS_OBJECT_BITS) - 1u;
// The kinds the classify pass groups by (src/visibility.rs).
const uint VIS_KIND_SKY = 0u;
const uint VIS_KIND_TERRAIN = 1u;
const uint VIS_KIND_MODEL = 2u;

// A unit normal folded onto the octahedron, in [0, 1023] a coordinate.
uvec2 visFoldNormal(vec3 n) {
    n /= abs(n.x) + abs(n.y) + abs(n.z);
    vec2 o = n.xz;
    if (n.y < 0.0) {
        o = (1.0 - abs(o.yx)) * vec2(o.x >= 0.0 ? 1.0 : -1.0, o.y >= 0.0 ? 1.0 : -1.0);
    }
    return uvec2(round(clamp(o * 0.5 + 0.5, 0.0, 1.0) * 1023.0));
}

vec3 visUnfoldNormal(uvec2 f) {
    vec2 o = vec2(f) / 1023.0 * 2.0 - 1.0;
    vec3 n = vec3(o.x, 1.0 - abs(o.x) - abs(o.y), o.y);
    if (n.y < 0.0) {
        n.xz = (1.0 - abs(n.zx)) * vec2(n.x >= 0.0 ? 1.0 : -1.0, n.z >= 0.0 ? 1.0 : -1.0);
    }
    return normalize(n);
}

// A surface's texel. `n` need not be unit length; a zero one is stored as
// up.
uvec2 visPack(bool model, uint object, uint triangle, vec3 n) {
    uvec2 f = visFoldNormal(dot(n, n) > 1e-24 ? n : vec3(0.0, 1.0, 0.0));
    return uvec2((model ? VIS_MODEL : 0u) | (f.x << VIS_OBJECT_BITS) | (object & VIS_OBJECT_MASK),
                 (triangle << VIS_TRIANGLE_SHIFT) | (f.y << VIS_NORMAL_SHIFT));
}

// The terrain's texel for leaf `leaf`.
uvec2 visPackTerrain(uint leaf, vec3 n) {
    return visPack(false, leaf, leaf >> VIS_OBJECT_BITS, n);
}

uint visKind(uvec2 v) {
    return v.x == VIS_SKY ? VIS_KIND_SKY : (v.x >> 31u) + 1u;
}

uint visObject(uvec2 v) {
    return v.x & VIS_OBJECT_MASK;
}

uint visTriangle(uvec2 v) {
    return v.y >> VIS_TRIANGLE_SHIFT;
}

uint visLeaf(uvec2 v) {
    return visObject(v) | (visTriangle(v) << VIS_OBJECT_BITS);
}

bool visWire(uvec2 v) {
    return (v.y & VIS_WIRE) != 0u;
}

vec3 visNormal(uvec2 v) {
    return visUnfoldNormal(uvec2((v.x >> VIS_OBJECT_BITS) & 1023u, (v.y >> VIS_NORMAL_SHIFT) & 1023u));
}
#endif
