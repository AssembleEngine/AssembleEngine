#version 460
// The particles' coloured shadows (src/shadow.rs): every live particle
// that is not emissive (smoke, dust; not fire, sparks or flashes) as a
// quad facing the sun, into one cascade of `shadows.color`. The instances
// are the simulation's list of casters (the keys from u.pool.x), not the
// camera's sorted list: smoke off screen still shades the view.
//
// A puff narrower than a colour texel is splatted (a conserving splat): its
// optical depth times its area, spread over a tent one texel wide each way
// on the texel grid, which the receivers' bilinear filter turns back into
// the same tent. The tent's weights at the texels' centres sum to one at
// any position, so a puff leaves the same total darkening wherever it lies
// against the grid: zoomed out, where puffs fall between the centres,
// smoke leaves faint smudges rather than nothing (drawn at its size, a
// puff missed every centre or hit one). From half a texel's radius to a
// whole one the puff's own shape takes over. Its sunward surface keeps
// its true radius.
#define AE_PUSH_WORDS uint cascade; uint pushPad0; uint pushPad1; uint pushPad2; uint pushPad3; uint pushPad4; uint pushPad5; uint aeTable;
#define AE_TABLE ae.aeTable
#include "particles_common.glsl"
#include "shadow_pages.glsl"

// The optical depth of a puff of colour `color` (opacity in alpha),
// averaged over its disc: the puff texture's profile (particles.rs
// `puff_texels`: (1 - r²)² less 0.04, its noise averaging 1) at 8 rings of
// equal area.
vec3 meanDepth(vec4 color) {
    vec3 sum = vec3(0.0);
    for (int i = 0; i < 8; ++i) {
        float s = (float(i) + 0.5) / 8.0;
        float a = color.a * max((1.0 - s) * (1.0 - s) - 0.04, 0.0);
        sum -= log(1.0 - min(a, 0.999) * (1.0 - clamp(color.rgb, 0.0, 1.0)));
    }
    return sum / 8.0;
}

layout(location = 0) out vec2 outCorner; // in the puff's turned frame, in its radii
layout(location = 1) flat out vec4 outColor; // colour, opacity
layout(location = 2) flat out vec2 outDepth; // centre's depth toward the sun, radius in depth units
layout(location = 3) out vec2 outTent; // from the centre, in colour texels
layout(location = 5) flat out uint outPicture; // 0: the puff
layout(location = 4) flat out vec4 outSplat; // the tent's optical depth at its peak, the own shape's weight

// A triangle strip per instance: four vertices, not six.
const vec2 CORNERS[4] = vec2[](vec2(-1, -1), vec2(1, -1), vec2(-1, 1), vec2(1, 1));

void main() {
    Particle p = particles[keys[u.pool.x + gl_InstanceIndex]];
    uint e = particleKind(p) * LOOK_VEC4S;
    float t = clamp(p.posAge.w / max(p.velLife.w, 1e-6), 0.0, 1.0);
    float radius = lookRadius(e, t) * uintBitsToFloat(p.info.z);
    // (Wet ones cast as large as they come.)
    radius *= looks[e + 5u].w > 0.5 ? lookLargest(e) : lookVaries(e, p.info.y);
    vec4 color = lookColor(e, t);

    uint k = ae.cascade;
    // The colour texel in metres: the cascade's 2 / scale across.
    float texel = 2.0 / (float(SHADOW_COLOR_SIZE) * u.shadowScale[k].x);
    float drawn = max(radius, texel);
    float own = smoothstep(0.5, 1.0, radius / texel);
    vec3 tent = own < 1.0 ? meanDepth(color) * (3.14159265 * radius * radius / (texel * texel)) : vec3(0.0);
    outSplat = vec4(tent * (1.0 - own), own);

    // The quad lies along the texel grid; the puff turns by the same
    // angle as the camera's quads (one along its way there: as it comes).
    float angle = lookAngle(e, p.info.y, p.posAge.w);
    vec2 c = CORNERS[gl_VertexIndex];
    vec2 turned = vec2(c.x * cos(angle) + c.y * sin(angle), c.y * cos(angle) - c.x * sin(angle));
    vec3 l = vec3(dot(u.shadowAxes[0].xyz, p.posAge.xyz), dot(u.shadowAxes[1].xyz, p.posAge.xyz), dot(u.shadowAxes[2].xyz, p.posAge.xyz));
    vec3 clip = (l - u.shadowOrigin[k].xyz) * u.shadowScale[k].xyz;
    clip.xy += c * drawn * u.shadowScale[k].xy;
    // Depth clamped into the clip volume: a particle beyond the cascade's
    // reach toward the sun still shades what is in it.
    gl_Position = vec4(clip.xy, clamp(clip.z, 0.0, 1.0), 1.0);
    outCorner = turned * (drawn / max(radius, 1e-6));
    outTent = c * (drawn / texel);
    outColor = color;
    outPicture = uint(lookVersion(e, p.info.y) + 0.5);
    outDepth = vec2(clip.z, radius * u.shadowScale[k].z);
}
