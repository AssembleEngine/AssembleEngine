// The visibility buffer (`visibility`, R32G32_UINT): the opaque surface of
// each pixel of the main view, written by the depth prepass
// (`prepass_visibility.frag`, `units_models_prepass.frag`).
// 0 is nothing (the sky). x holds the kind in its top two bits and the
// object below them; y is the offset into the draw's vertex array of the
// triangle's provoking (first) vertex, its gl_VertexIndex (a flat output):
//   terrain (1): x the CBT leaf (its instance in the terrain's draw,
//                `terrain.leaves`); y the vertex of the 16-triangle sub-mesh
//                (`leb::build_submesh`).
//   dart    (2): x the unit's row (the instance stream's); y the dart's
//                vertex (0..11; its face is y / 3, `units_dart.glsl`).
//   model   (3): x the unit's row; y the draw record (`draws[]`: the
//                primitive's streams, material, class and level) in bits
//                18..31 and the triangle in bits 0..17: its first index's
//                place in `engine.models.indices` / 3 (the prepass draws
//                models non-indexed, PULL in units_models.vert, so the
//                provoking vertex names the triangle; no gl_PrimitiveID,
//                which needs the geometryShader feature).
// The terrain's and the darts' y name the provoking vertex: the terrain's
// resolve needs only the leaf (its position comes from the depth), and a
// dart's face is y / 3. The wireframe (debug) is drawn by the prepass over
// the surfaces as terrain with y = VIS_WIRE (`prepass_wire.frag`): the
// terrain's shading gives those pixels the line's colour.
#ifndef AE_VISIBILITY_GLSL
#define AE_VISIBILITY_GLSL
const uint VIS_TERRAIN = 1u << 30u;
const uint VIS_DART = 2u << 30u;
const uint VIS_MODEL = 3u << 30u;
const uint VIS_RECORD_SHIFT = 18u;
const uint VIS_KIND = 3u << 30u;
const uint VIS_WIRE = 1u << 31u;
#endif
