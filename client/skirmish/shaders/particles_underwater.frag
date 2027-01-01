#version 460
#include "particles_common.glsl"
#include "particles_frag.glsl"
#include "particles_water.glsl"
#include "photometry.glsl"

layout(location = 3) in vec3 inWorld;
layout(location = 0) out vec4 outColor;

void main() {
    float front;
    vec2 shape;
    float k = coverage(front, shape);
    float surface = waterSurfaceAt(inWorld.xz);
    float depth = surface - inWorld.y;
    if (k <= 0.0 || depth <= 0.0 || !particleOverWater(inWorld.xz, surface)) discard;
    // Submerged puffs roll off at the waterline instead of ending on an
    // edge. Use a wider transition for a larger one.
    k *= smoothstep(0.0, clamp(inDepth.y * 0.3, 0.1, 3.0), depth);
    vec4 c = shaded(k, shape);
    // The water tints it as it does everything in it, by its depth alone: it
    // dims the light on the way down and again on the way up, and its own
    // colour lies over it. (An eye under the water sees it through what is
    // between them, which water_volume.frag adds.)
    bool within = u.camPos.y < u.height.z;
    // (On the way down all colours alike: twice the water's hue on what is
    // white by itself would glow like neon.)
    float mean = dot(u.waterAbsorbs.rgb, vec3(1.0 / 3.0));
    vec3 passes = exp(-depth * (within ? u.waterAbsorbs.rgb : u.waterAbsorbs.rgb + mean));
    c.rgb *= passes;
    if (!within) {
        float deep = 1.0 - exp(-depth * 0.3 * mean);
        vec3 water = aeToWorking(mix(u.waterShallow.rgb, u.waterDeep.rgb, deep), u.photometry.y > 0.5);
        c.rgb += water * (1.0 - passes) * c.a;
    }
    // The refraction attachment stores exposed HDR at either particle resolution.
    c.rgb *= u.photometry.x;
    outColor = c;
}
