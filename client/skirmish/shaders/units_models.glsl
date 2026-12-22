// The models' buffers of a units renderer whose classes have models
// (src/models.rs), table slots 7..22 (units_common.glsl):
// shared by units_models_cull.comp, units_pose.comp (which defines POSE),
// units_models.vert/.frag and units_models_shadow.vert. Include after
// units_common.glsl.

// Vertex words of every model: per primitive and level one stream per
// attribute (ae_model::gpu, which the DrawRecord points into), so a pass
// reads only what it uses: positions (x, y as f16; z as f16, the high half
// the tangent's second octahedral code), the frame (decodeFrame), uv0 and uv1 (unorm16 over the
// record's range), colours (RGBA8), joints (skinned four u16; rigid one
// u16, two vertices a word) and weights (four unorm8 summing to 255; none:
// rigid). Every stream starts on 16 bytes, so the 8-byte ones (positions,
// skinned joints) are read a vertex a load through the uvec2 view. The
// indices follow (bound as the index buffer).
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer Geometry { uint vwords[]; } ae_Geometry[];
#define vwords ae_Geometry[AE_BUF(7)].vwords
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer Geometry2 { uvec2 vwords2[]; } ae_Geometry2[];
#define vwords2 ae_Geometry2[AE_BUF(7)].vwords2
// The indices, read as storage by the visibility buffer's draws (PULL:
// non-indexed, a vertex per corner) and its resolve.
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer ModelIndices { uint modelIndices[]; } ae_ModelIndices[];
#define modelIndices ae_ModelIndices[AE_BUF(23)].modelIndices
// Per triangle of the indices its slot in its class's commands (the
// level, the primitive and the side: cmd.y a level), two u16 a word: the
// visibility buffer's triangle gives its draw record
// (units_models.frag.glsl's resolveModel).
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer ModelTriangles { uint modelTriangles[]; } ae_ModelTriangles[];
#define modelTriangles ae_ModelTriangles[AE_BUF(24)].modelTriangles

uint modelTriangleSlot(uint triangle) {
    return (modelTriangles[triangle >> 1u] >> (16u * (triangle & 1u))) & 0xffffu;
}

struct Material {
    vec4 baseColor;
    vec4 emissive;  // rgb; w: alpha cutoff (negative: opaque)
    vec4 params;    // normal scale, occlusion strength, double-sided, class colour (models.rs CLASS_COLOUR)
    vec4 pbr;       // x: metallic factor, y: roughness factor, z: the normal map is in the model's space (objectNormals), w: the sunlight let through (leaves)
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
// The material's normal map holds normals of the model's space at rest (a
// scan's, ae_gltf::scan): the shading is the texture's alone, whatever the
// level's vertices, whose normals serve the shadows' offset. The surface's
// tangent is then the unit's rotation, the same at every vertex.
bool objectNormals(uint material) { return materials[material].pbr.z > 0.5; }
// Skinning matrices, 3x4: each column holds a row of the affine transform
// (p' = vec4(p, 1) * m). The models' rest palettes, then a range per posed
// unit (rows' palette offsets point into either).
#ifdef POSE
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) buffer Palette { mat3x4 palette[]; } ae_Palette[];
#define palette ae_Palette[AE_BUF(9)].palette
#else
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer Palette { mat3x4 palette[]; } ae_Palette[];
#define palette ae_Palette[AE_BUF(9)].palette
#endif

struct ModelClass {
    vec4 sphere; // bounding sphere (at rest, or over its clips), fitted units
    uvec4 cmd;   // first entry in classCommands, commands per level (0: no model, not drawn), rest palette offset, joints
    vec4 fit;    // x: 1 / footprint radius
    uvec4 pose;  // in anim[]: first bone, bones, first joint, 0
    uvec4 levels;  // x: levels of detail (1: the full one alone); y: the entries of each of its regions of the visible list
    vec4 lodError[2];      // levels 1..7: how far each strays from the full mesh at rest, fitted units
    uvec4 lodTriangles[2]; // levels 0..6: triangles (the budget's test)
};
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer Classes { ModelClass modelClasses[MAX_CLASSES]; } ae_Classes[];
#define modelClasses ae_Classes[AE_BUF(10)].modelClasses

// One per indirect command (found by gl_DrawID + ae.words.y); all
// scalars, as ae_render's GpuDraw.
#define STREAM_NONE 0xffffffffu
struct DrawRecord {
    uint material;
    uint cls;
    uint visibleBase; // the class's region of the visible list (then one per cascade)
    uint level;       // the level of detail it draws
    // Where the primitive's streams start in vwords (STREAM_NONE: left out).
    uint position;
    uint frame;
    uint uv0;
    uint uv1;
    uint color;       // none: every vertex is colorConst
    uint joints;
    uint weights;     // none: rigid, one joint at weight 1
    uint colorConst;  // RGBA8
    // Per uv set: min (x, y), extent (x, y); a set left out is its min.
    float uv0MinX, uv0MinY, uv0ExtX, uv0ExtY;
    float uv1MinX, uv1MinY, uv1ExtX, uv1ExtY;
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
// model its bones (rest rows 0..2, parent in 3.x, depth in 3.y) from ModelClass.pose.x,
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
    if (!isStill(row) && attru(ATTR_POSE, row) != NO_POSE) {
        posePending = true;
    }
}

// Queue this invocation's row if a view kept it and no earlier pass queued
// it (its mark bit), with a few atomics per subgroup rather than three per
// row: one atomicOr per mark word the subgroup's rows fall in (adjacent
// rows: one word or two), one atomicAdd for the slots, and one for the
// dispatch's groups (a workgroup a row, at most u.pose.w: the pose strides
// over the rest) while they are under that. Every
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
        // min(count, u.pose.w) groups in all: this subgroup's share.
        uint groups = min(base + n, u.pose.w) - min(base, u.pose.w);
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

// A wreck of a unit whose pieces each have a joint (at least two): each
// piece lies on the ground under it, by its row's palette range
// (units_wrecks_fit.comp).
bool piecesFitted(uint row) {
    uint joints = modelClasses[rowClass(row)].cmd.w;
    return row - u.wrecks.x < u.wrecks.y && joints >= 2u && joints <= u.wrecks.w;
}
uint fittedRange(uint row) { return u.wrecks.z + (row - u.wrecks.x) * u.wrecks.w; }
// How far a fitted piece may be moved up or down, in body radii (the cull's
// and the shadows' spheres widen by it).
const float FIT_REACH = 0.35;
float fitMargin(uint row, Unit unit) {
    return piecesFitted(row) ? FIT_REACH * modelClasses[rowClass(row)].sphere.w * unit.size : 0.0;
}

// A prop stands at its model's rest pose; a wreck's fitted pieces as they
// lie.
uint poseOffset(uint row) {
    if (!isStill(row)) {
        return rows[row];
    }
    return piecesFitted(row) ? fittedRange(row) : modelClasses[rowClass(row)].cmd.z;
}

struct Skinned {
    vec3 pos;
    vec3 normal;
    vec4 tangent;
    vec4 uv;    // uv0, uv1
    vec4 color;
};

vec3 octahedralDirection(vec2 e) {
    vec3 v = vec3(e, 1.0 - abs(e.x) - abs(e.y));
    float t = max(-v.z, 0.0);
    v.xy += mix(vec2(t), vec2(-t), greaterThanEqual(v.xy, vec2(0.0)));
    return normalize(v);
}

// A vertex's frame (ae_model::gpu::encode_frame): the normal and the
// tangent each on the octahedral map, 10 bits a coordinate (code 511 the
// coordinate 0, 511 steps a unit). Frame word `w`: bits 0..9 and 10..19 the
// normal's codes, bits 20..29 the tangent's first one, bit 31 the
// bitangent's sign negative; position word `p1` (the stream's second
// word): bits 16..25 the tangent's second code. The tangent is as given,
// not made normal to the normal (the fragment shader does that).
void decodeFrame(uint w, uint p1, out vec3 n, out vec4 t) {
    ivec2 qn = ivec2(w & 0x3ffu, (w >> 10u) & 0x3ffu) - 511;
    ivec2 qt = ivec2((w >> 20u) & 0x3ffu, (p1 >> 16u) & 0x3ffu) - 511;
    n = octahedralDirection(clamp(vec2(qn) * (1.0 / 511.0), -1.0, 1.0));
    t = vec4(octahedralDirection(clamp(vec2(qt) * (1.0 / 511.0), -1.0, 1.0)),
             (w & 0x80000000u) != 0u ? -1.0 : 1.0);
}

// Vertex v's skinning matrix from the palette from `paletteBase`.
mat3x4 skinMatrix(DrawRecord d, uint v, uint paletteBase) {
    if (d.weights == STREAM_NONE) {
        uint j = vwords[d.joints + (v >> 1u)] >> ((v & 1u) * 16u);
        return palette[paletteBase + (j & 0xffffu)];
    }
    uvec2 j = vwords2[(d.joints >> 1u) + v];
    uint j01 = j.x;
    uint j23 = j.y;
    vec4 w = unpackUnorm4x8(vwords[d.weights + v]);
    return palette[paletteBase + (j01 & 0xffffu)] * w.x
         + palette[paletteBase + (j01 >> 16u)] * w.y
         + palette[paletteBase + (j23 & 0xffffu)] * w.z
         + palette[paletteBase + (j23 >> 16u)] * w.w;
}

// Vertex v's model-space position.
vec3 vertexPosition(DrawRecord d, uint v) {
    uvec2 w = vwords2[(d.position >> 1u) + v];
    return vec3(unpackHalf2x16(w.x), unpackHalf2x16(w.y).x);
}

// Vertex v's uv0 (xy) and uv1 (zw).
vec4 vertexUv(DrawRecord d, uint v) {
    vec2 uv0 = vec2(d.uv0MinX, d.uv0MinY);
    vec2 uv1 = vec2(d.uv1MinX, d.uv1MinY);
    if (d.uv0 != STREAM_NONE) {
        uv0 += unpackUnorm2x16(vwords[d.uv0 + v]) * vec2(d.uv0ExtX, d.uv0ExtY);
    }
    if (d.uv1 != STREAM_NONE) {
        uv1 += unpackUnorm2x16(vwords[d.uv1 + v]) * vec2(d.uv1ExtX, d.uv1ExtY);
    }
    return vec4(uv0, uv1);
}

// Vertex v's uv in set `set` (the masked shadow caster's one).
vec2 vertexUvSet(DrawRecord d, uint v, uint set) {
    uint at = set == 0u ? d.uv0 : d.uv1;
    vec4 r = set == 0u ? vec4(d.uv0MinX, d.uv0MinY, d.uv0ExtX, d.uv0ExtY) : vec4(d.uv1MinX, d.uv1MinY, d.uv1ExtX, d.uv1ExtY);
    return at == STREAM_NONE ? r.xy : r.xy + unpackUnorm2x16(vwords[at + v]) * r.zw;
}

vec4 vertexColor(DrawRecord d, uint v) {
    return unpackUnorm4x8(d.color == STREAM_NONE ? d.colorConst : vwords[d.color + v]);
}

// Vertex v of draw d's position alone, skinned by the palette from
// `paletteBase`, in model space: the shadow casters read only the
// position and skin streams.
vec3 skinPosition(DrawRecord d, uint v, uint paletteBase) {
    vec3 p = vertexPosition(d, v);
    return vec4(p, 1.0) * skinMatrix(d, v, paletteBase);
}

// Vertex v of draw d skinned by the palette from `paletteBase`, in model
// space.
Skinned skinVertex(DrawRecord d, uint v, uint paletteBase) {
    uvec2 pw = vwords2[(d.position >> 1u) + v];
    vec3 p = vec3(unpackHalf2x16(pw.x), unpackHalf2x16(pw.y).x);
    vec3 n;
    vec4 t;
    decodeFrame(vwords[d.frame + v], pw.y, n, t);
    mat3x4 m = skinMatrix(d, v, paletteBase);
    Skinned s;
    s.pos = vec4(p, 1.0) * m;
    // The linear part (columns).
    mat3 a = transpose(mat3(m[0].xyz, m[1].xyz, m[2].xyz));
    // Normals by the cofactor matrix (the inverse transpose up to scale):
    // right under non-uniform scale.
    mat3 cof = mat3(cross(a[1], a[2]), cross(a[2], a[0]), cross(a[0], a[1]));
    s.normal = cof * n;
    s.tangent = vec4(a * t.xyz, t.w);
    s.uv = vertexUv(d, v);
    s.color = vertexColor(d, v);
    return s;
}

// A model-space direction in the unit's frame (place() without the move
// and the scale), the unit's full rotation (tilt included).
vec3 orient(Unit unit, vec3 d) {
    return rotate(unit.rot, d);
}
