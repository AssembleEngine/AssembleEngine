// The models' buffers of a units renderer whose classes have models
// (src/models.rs), table slots 7..22 (units_common.glsl):
// shared by units_models_cull.comp, units_pose.comp (which defines POSE),
// units_models.vert/.frag and units_models_shadow.vert. Include after
// units_common.glsl.

// Vertex words of every model, packed per primitive in its layout
// (ae_model::Layout): position 0..2, normal 3..5, tangent 6..9 (w: the
// bitangent's sign), uv0 10..11, uv1 12..13, colour 14..15 (RGBA unorm16);
// rigid (17 words): joint 16; skinned (20): joints 16..17 (u16), weights
// 18..19 (unorm16). The indices follow (bound as the index buffer).
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer Geometry { uint vwords[]; } ae_Geometry[];
#define vwords ae_Geometry[AE_BUF(7)].vwords

struct Material {
    vec4 baseColor;
    vec4 emissive;  // rgb; w: alpha cutoff (negative: opaque)
    vec4 params;    // normal scale, occlusion strength, double-sided, unused
    vec4 pbr;       // x: metallic factor, y: roughness factor
    uvec4 tex;      // texture slots: base colour, normal, occlusion, emissive (0: none)
    uvec4 uvSet;
    uvec4 tex2;     // x: metallic-roughness (0: none)
    uvec4 uvSet2;   // x: its UV set
    vec4 xform[8];  // per texture: 2x2 matrix (columns), offset
    vec4 xform2[2]; // the metallic-roughness texture's
    uvec4 texSampler;  // global sampler for each of `tex`
    uvec4 tex2Sampler; // and for the metallic-roughness texture
};
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer Materials { Material materials[]; } ae_Materials[];
#define materials ae_Materials[AE_BUF(8)].materials
// Skinning matrices, 3x4: each column holds a row of the affine transform
// (p' = vec4(p, 1) * m). The models' rest palettes, then a range per posed
// unit (rows' palette offsets point into either), then the pose pass's
// scratch (the most bones per queued row).
#ifdef POSE
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) buffer Palette { mat3x4 palette[]; } ae_Palette[];
#define palette ae_Palette[AE_BUF(9)].palette
#else
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer Palette { mat3x4 palette[]; } ae_Palette[];
#define palette ae_Palette[AE_BUF(9)].palette
#endif

struct ModelClass {
    vec4 sphere; // bounding sphere (at rest, or over its clips), fitted units
    uvec4 cmd;   // first entry in classCommands, commands per level (0: a dart), rest palette offset, joints
    vec4 fit;    // x: 1 / footprint radius
    uvec4 pose;  // in anim[]: first bone, bones, first joint, 0
    uvec4 levels;  // x: levels of detail (1: the full one alone)
    vec4 lodError[2];      // levels 1..7: how far each strays from the full mesh at rest, fitted units
    uvec4 lodTriangles[2]; // levels 0..6: triangles (the budget's test)
};
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer Classes { ModelClass modelClasses[MAX_CLASSES]; } ae_Classes[];
#define modelClasses ae_Classes[AE_BUF(10)].modelClasses

// One per indirect command (found by gl_DrawID + ae.words.y).
struct DrawRecord {
    uint material;
    uint cls;
    uint visibleBase; // the class's region of the visible list (then one per cascade)
    uint vertexBase;  // first word of the primitive's vertices
    uint words;       // per vertex: 17 rigid, 20 skinned
    uint level;       // the level of detail it draws
    uint pad1;
    uint pad2;
};
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer Draws { DrawRecord draws[]; } ae_Draws[];
#define draws ae_Draws[AE_BUF(11)].draws
// Per class its commands' indices, level by level (cmd.y a level; the cull
// counts each of the level it picks).
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer ClassCommands { uint classCommands[]; } ae_ClassCommands[];
#define classCommands ae_ClassCommands[AE_BUF(12)].classCommands
// Per frame: each row's palette offset.
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer Rows { uint rows[]; } ae_Rows[];
#define rows ae_Rows[AE_BUF(13)].rows
#ifdef POSE
// The engine's bone and joint table (ae_render models.rs, animation()): per
// model its bones (rest rows 0..2, parent in 3.x) from ModelClass.pose.x,
// then its joints (inverse bind rows 0..2, bone in 3.x) from .pose.z.
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer Anim { vec4 anim[]; } ae_Anim[];
#define animTable ae_Anim[AE_BUF(14)].anim
// The animation table (src/pose.rs): per posed unit its slot (its layers,
// its bone map), then the custom records. units_anim_writes.comp writes
// it.
#ifdef ANIM_WRITES
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) writeonly buffer Cells { uvec4 cells[]; } ae_Cells[];
#define animCells ae_Cells[AE_BUF(15)].cells
#else
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer Cells { uvec4 cells[]; } ae_Cells[];
#define animCells ae_Cells[AE_BUF(15)].cells
#endif
// The frame's table writes (u.anim.z of them): cell i goes to table cell
// stagedAt[i].
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer Staged { uvec4 staged[]; } ae_Staged[];
#define staged ae_Staged[AE_BUF(16)].staged
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer StagedAt { uint stagedAt[]; } ae_StagedAt[];
#define stagedAt ae_StagedAt[AE_BUF(17)].stagedAt
// The clip table (src/pose.rs), as words and as vec4s.
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer ClipWords { uint clipWords[]; } ae_ClipWords[];
#define clipWords ae_ClipWords[AE_BUF(21)].clipWords
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer ClipVecs { vec4 clipVecs[]; } ae_ClipVecs[];
#define clipVecs ae_ClipVecs[AE_BUF(21)].clipVecs
#endif

#if defined(CULL) || defined(POSE)
// The rows to pose this frame (src/units.rs, `units.posing`): the indirect
// dispatch's groups (then 1, 1), the rows queued; then a bit per row
// (queued already), then the rows.
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) buffer Posing { uint groups; uint one; uint one2; uint count; uint words[]; } ae_Posing[];
#define posing ae_Posing[AE_BUF(22)]
uint poseMarkWords() { return (u.counts.y + 31u) >> 5u; }
#endif

#ifdef CULL
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_vote : require
// Whether this invocation's row is to be posed: set by the lists
// (queuePose, once per view that keeps the row), queued once by flushPose.
bool posePending = false;

// A view keeps a posed row: queue it for the pose (flushPose).
void queuePose(uint row) {
    if (attru(ATTR_POSE, row) != NO_POSE) {
        posePending = true;
    }
}

// Queue this invocation's row if a view kept it and no earlier pass queued
// it (its mark bit), with a few atomics per subgroup rather than three per
// row: one atomicOr per mark word the subgroup's rows fall in (adjacent
// rows: one word or two), one atomicAdd for the slots, and one for the
// dispatch's groups when the count crosses a multiple of 64. Every
// invocation of the dispatch calls it once, after its cull, in uniform
// control flow. If the implementation splits a branch's invocations, each
// part runs this on its own and stays correct, as each row has its own bit.
void flushPose(uint row) {
    bool fresh = false;
    bool left = posePending;
    while (subgroupAny(left)) {
        if (left) {
            uint word = subgroupBroadcastFirst(row >> 5u);
            if ((row >> 5u) == word) {
                uint bit = 1u << (row & 31u);
                uint bits = subgroupOr(bit);
                uint old = 0u;
                if (subgroupElect()) {
                    old = atomicOr(posing.words[word], bits);
                }
                fresh = (subgroupBroadcastFirst(old) & bit) == 0u;
                left = false;
            }
        }
    }
    uvec4 ballot = subgroupBallot(fresh);
    uint n = subgroupBallotBitCount(ballot);
    if (n == 0u) {
        return;
    }
    uint base = 0u;
    if (subgroupElect()) {
        base = atomicAdd(posing.count, n);
        // ceil(count / 64) groups in all: this subgroup's share.
        uint groups = (base + n + 63u) / 64u - (base + 63u) / 64u;
        if (groups != 0u) {
            atomicAdd(posing.groups, groups);
        }
    }
    base = subgroupBroadcastFirst(base);
    if (fresh) {
        posing.words[poseMarkWords() + base + subgroupBallotExclusiveBitCount(ballot)] = row;
    }
}
#endif

// `ae.words.x`: the shadow caster's cascade; `ae.words.y`: the
// multi-draw's first command.

uint poseOffset(uint row) { return rows[row]; }

struct Skinned {
    vec3 pos;
    vec3 normal;
    vec4 tangent;
    vec4 uv;    // uv0, uv1
    vec4 color;
};

float vword(uint b, uint k) { return uintBitsToFloat(vwords[b + k]); }

// Vertex v of draw d skinned by the palette from `paletteBase`, in model
// space.
Skinned skinVertex(DrawRecord d, uint v, uint paletteBase) {
    uint b = d.vertexBase + v * d.words;
    vec3 p = vec3(vword(b, 0u), vword(b, 1u), vword(b, 2u));
    vec3 n = vec3(vword(b, 3u), vword(b, 4u), vword(b, 5u));
    vec4 t = vec4(vword(b, 6u), vword(b, 7u), vword(b, 8u), vword(b, 9u));
    mat3x4 m;
    if (d.words == 17u) {
        m = palette[paletteBase + vwords[b + 16u]];
    } else {
        uint j01 = vwords[b + 16u];
        uint j23 = vwords[b + 17u];
        vec4 w = vec4(unpackUnorm2x16(vwords[b + 18u]), unpackUnorm2x16(vwords[b + 19u]));
        m = palette[paletteBase + (j01 & 0xffffu)] * w.x
          + palette[paletteBase + (j01 >> 16u)] * w.y
          + palette[paletteBase + (j23 & 0xffffu)] * w.z
          + palette[paletteBase + (j23 >> 16u)] * w.w;
    }
    Skinned s;
    s.pos = vec4(p, 1.0) * m;
    // The linear part (columns).
    mat3 a = transpose(mat3(m[0].xyz, m[1].xyz, m[2].xyz));
    // Normals by the cofactor matrix (the inverse transpose up to scale):
    // right under non-uniform scale.
    mat3 cof = mat3(cross(a[1], a[2]), cross(a[2], a[0]), cross(a[0], a[1]));
    s.normal = cof * n;
    s.tangent = vec4(a * t.xyz, t.w);
    s.uv = vec4(vword(b, 10u), vword(b, 11u), vword(b, 12u), vword(b, 13u));
    s.color = vec4(unpackUnorm2x16(vwords[b + 14u]), unpackUnorm2x16(vwords[b + 15u]));
    return s;
}

// A model-space direction in the unit's frame (place() without the move
// and the scale), the unit's full rotation (tilt included).
vec3 orient(Unit unit, vec3 d) {
    return rotate(unit.rot, d);
}
