// What stirs the water, as src/wave_sources.rs lays it: records in slots that
// wrap round. Each is a closed form of itself and the time.
// Push: words.x the first one's slot, y their buffer, z the water clock (float
// bits), w the slots they wrap round (0: they do not); words2.w 1 for the churn.
#include "bindless.glsl"
#include "water_patch.glsl"

// The patch's texels (waves.rs SIZE).
const float PATCH_TEXELS = 1024.0;
const float TAU = 6.2831853;

#ifdef VERTEX
uint sourceSlot() {
    uint at = ae.words.x + uint(gl_InstanceIndex);
    return ae.words.w > 0u ? at % ae.words.w : at;
}
#endif
float waterClock() { return uintBitsToFloat(ae.words.z); }
bool churnPass() { return ae.words2.w != 0u; }
float patchTexel() { return patchSpan() / PATCH_TEXELS; }
vec4 onPatch(vec2 world) { return vec4(patchUV(world) * 2.0 - 1.0, 0.0, 1.0); }
// How far a cloud of silt of a unit of radius `r` spreads to a side by `age`. (Thinner than
// a texel it would come and go as its unit walks.)
float siltWide(float r, float age) { return max(0.9 * r + 1.3 * sqrt(age), 1.2 * patchTexel()); }
const vec4 NOWHERE = vec4(2.0, 2.0, 2.0, 1.0);
