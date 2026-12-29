#version 460
// A bump of churned water, whitewater and silt that drifts and spreads, or a
// blast's splash stamp (src/wave_sources.rs): a quad into the camera patch,
// additively into `water.raw` or `water.churn`.
#define VERTEX
#include "water_source.glsl"

struct Point {
    vec4 posVel;             // position at birth (x, z), velocity (m/s)
    vec4 dirBirthLife;       // orientation (x, z), birth, life
    vec4 ampRadiusChurnFoam; // the splash's depth, radius (m), churn, whitewater
    vec4 halfSpread;         // z: seconds the churn lasts, w: how much it spreads
    vec4 kindScale;          // x: 1 a splash stamp; y: its time scale T (s); z: silt
};
layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer Points { Point entries[]; } points[];

layout(location = 0) out vec2 corner;
layout(location = 1) flat out vec4 state;
layout(location = 2) flat out vec2 stamp;

const vec2 CORNERS[6] = vec2[](vec2(-1, -1), vec2(1, -1), vec2(1, 1), vec2(-1, -1), vec2(1, 1), vec2(-1, 1));
const float CHURN_WIDTH = 1.6;  // metres added to a bump's radius
const float CHURN_SPREAD = 0.5; // metres of radius per second

void main() {
    Point p = points[ae.words.y].entries[sourceSlot()];
    vec2 c = CORNERS[gl_VertexIndex];
    float age = waterClock() - p.dirBirthLife.z, life = p.dirBirthLife.w;
    bool live = age >= 0.0 && age <= life;
    age = max(age, 0.0);
    float texel = patchTexel(), size;
    corner = c;
    if (p.kindScale.x > 0.5) {
        // The crater flip-book over 6 T, the crater filling half the stamp
        // (half size 2 R).
        float tau = age / max(p.kindScale.y, 1e-3);
        live = live && !churnPass() && tau <= 6.0;
        size = max(p.ampRadiusChurnFoam.y, 2.0 * texel);
        state = vec4(p.ampRadiusChurnFoam.x, 0.0, 0.0, age);
        stamp = vec2(1.0, tau);
    } else {
        live = live && churnPass();
        // Nothing it still carries pops out at the end of its life.
        float fade = 1.0 - smoothstep(0.6 * life, life, age);
        float calm = max(p.halfSpread.z, 0.1), spread = p.halfSpread.w;
        float r0 = max(p.ampRadiusChurnFoam.y, 1.5 * texel) + spread * CHURN_WIDTH;
        size = r0 + spread * CHURN_SPREAD * age;
        float thin = sqrt(r0 / size) * fade;
        float churn = p.ampRadiusChurnFoam.z * exp(-age / calm) * clamp(age / 0.1, 0.0, 1.0) * thin;
        float foam = p.ampRadiusChurnFoam.w * exp(-age / (0.55 * calm)) * clamp(age / 0.05, 0.0, 1.0) * thin;
        float silt = p.kindScale.z * smoothstep(0.0, 0.8, age) * exp(-age / 9.0) * thin;
        state = vec4(silt, churn, foam, age);
        stamp = vec2(0.0);
    }
    gl_Position = live ? onPatch(p.posVel.xy + p.posVel.zw * age + c * size) : NOWHERE;
}
