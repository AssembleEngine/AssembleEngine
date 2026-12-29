#version 460
// A box about each fire where fires_place.comp put it, its far faces: the
// fragment shader looks through it along the eye's ray.
#include "beams.glsl"
#include "fires.glsl"

layout(std430, set = AE_BINDLESS_SET, binding = AE_BUFFERS) readonly buffer PlacedFires { PlacedFire fires[]; } ae_PlacedFires[];

// Lengths are half widths of its foot, but for the foot itself.
layout(location = 0) out vec3 outPlace;       // in the world
layout(location = 1) flat out vec4 outAt;     // its foot; w: half its width, metres
layout(location = 2) flat out vec4 outUp;     // the way it burns; w: how high
layout(location = 3) flat out vec4 outBend;   // how far off that its middle is; w: how much of it burns
layout(location = 4) flat out vec4 outShown;  // pixels a half width; seconds; how far the armour is burnt; how it glows
layout(location = 5) flat out uint outSeed;
layout(location = 6) flat out vec3 outOff;    // off the armour
layout(location = 7) flat out vec3 outAlong;  // across that
layout(location = 8) flat out vec3 outTint;   // a wound's flesh
layout(location = 9) flat out uint outLook;   // src/effects.rs `FireLook`

void main() {
    Beam b = beams[gl_InstanceIndex + ae_program.pad];
    PlacedFire p = ae_PlacedFires[AE_BUF(9)].fires[gl_InstanceIndex];
    float wide = b.to.x, tall = p.foot.w / wide, wound = b.to.z / wide;
    vec3 up = p.up.xyz, bend = p.bend.xyz / wide;
    // Across it, one of them the way it bends.
    vec3 side = length(bend) > 1e-3 ? normalize(bend)
                                    : normalize(cross(up, abs(up.x) < 0.9 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 0.0, 1.0)));
    side = normalize(side - up * dot(side, up));
    vec3 across = cross(side, up);
    float room = max(FIRE_WIDE, wound);
    int i = 1 << gl_VertexIndex;
    vec3 c = vec3((0x287a & i) != 0, (0x02af & i) != 0, (0x31e3 & i) != 0);
    // (Blood runs down from a wound.)
    float below = b.look.w == FIRE_FLESH ? FIRE_RUNS * wound : max(FIRE_BELOW, wound);
    float x = mix(-below, max(1.25 * tall, wound), c.x);
    float y = mix(-room, room + length(bend), c.y);
    float z = mix(-room, room, c.z);
    vec3 place = p.foot.xyz + (up * x + side * y + across * z) * wide;
    gl_Position = u.viewProj * vec4(place, 1.0);
    if (b.look.w == FIRE_FLAMES && p.up.w > 0.5) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    }
    outPlace = place;
    outAt = vec4(p.foot.xyz, wide);
    outUp = vec4(up, tall);
    outBend = vec4(bend, b.from.w);
    outShown = vec4(wide / max(u.pixel.x * distance(u.camPos.xyz, p.foot.xyz), 1e-6), b.flight.x, wound, b.flight.y);
    outSeed = b.look.y;
    outOff = p.out_.xyz;
    outAlong = p.along.xyz;
    outTint = b.life.rgb;
    outLook = b.look.w;
}
