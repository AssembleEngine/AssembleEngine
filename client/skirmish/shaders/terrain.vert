#version 460
// One instance per visible CBT leaf; the vertex buffer is the shared 16-triangle LEB
// sub-mesh given as integer barycentric weights. All positions are computed on the
// integer lattice, so vertices shared by neighbouring leaves are bit-identical.
#define GRAPHICS
#include "terrain_common.glsl"

layout(location = 0) in ivec4 inWeights; // (w0, w1, w2, 0), sum = SUBMESH_DENOM

// PREPASS (the depth prepass's variant): only the position, the clip
// distances and the surface (visibility.glsl): the leaf, and where the
// ground's normal is looked up (prepass_terrain.frag).
#ifndef PREPASS
layout(location = 0) out vec3 outWorld;
layout(location = 1) flat out uint outDepth;
#else
layout(location = 0) out vec2 outXZ;
layout(location = 7) flat out uint outLeaf;
#endif

out gl_PerVertex {
    vec4 gl_Position;
#ifdef MIRROR
    float gl_ClipDistance[5];
#else
    float gl_ClipDistance[4];
#endif
};
// Every variant places a vertex bit for bit as the depth prepass's
// (PREPASS) does: what draws over its depth (the wireframe, the water
// overlay) meets it exactly.
invariant gl_Position;

void main() {
    Leaf leaf = leaves[gl_InstanceIndex];
    uint depth = depthOf(uint(leaf.b.z));
    ivec2 v0 = leaf.a.xy, v1 = leaf.a.zw, v2 = leaf.b.xy;
    // Each bisection reverses the winding (both children of (v0, v1, v2),
    // (v0, m, v1) and (v1, m, v2), turn the other way), so the leaves'
    // winding alternates with their depth. Swapping v0 and v2 at even
    // depths winds every leaf as the roots (depth 1) wind, which the main
    // view's pipelines rely on to cull the hidden side (`terrain.rs`). The
    // sub-mesh is symmetric under the swap, so the triangles and their
    // lattice points are the same, only their order flips.
    if ((depth & 1u) == 0u) {
        ivec2 t = v0;
        v0 = v2;
        v2 = t;
    }
    ivec2 p = (inWeights.x * v0 + inWeights.y * v1 + inWeights.z * v2) / SUBMESH_DENOM;

    vec2 cell = latticeToCell(p);
    float h = sampleHeight(cell);
    vec3 world = vec3(cell.x * u.map.w, h, cell.y * u.map.w);

#ifdef MIRROR
    gl_Position = u.mirrorProj * vec4(world, 1.0);
    gl_ClipDistance[4] = h - u.water.x;
#else
    gl_Position = u.viewProj * vec4(world, 1.0);
#endif
    // The LEB square is padded to a power of two: clip against the real map rectangle.
    gl_ClipDistance[0] = cell.x;
    gl_ClipDistance[1] = u.map.x - cell.x;
    gl_ClipDistance[2] = cell.y;
    gl_ClipDistance[3] = u.map.y - cell.y;
#ifndef PREPASS
    outWorld = world;
    outDepth = depth;
#else
    outXZ = world.xz;
    outLeaf = uint(gl_InstanceIndex);
#endif
}
