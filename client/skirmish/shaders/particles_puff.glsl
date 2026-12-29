// A live particle as drawn: centre, radius, rotation, premultiplied
// colour and whether it is emissive. Colour, opacity and size follow the
// effect over the particle's life; media (smoke, dust) are lit by the sun
// (past the hills) and the sky and fogged, emissive particles (fire,
// sparks, flashes) add their colour, cover what is behind them by the
// effect's cover (alpha; 0: they only add light), and fade in fog. Shared by the draw's vertex shader and the packets'
// binning, so both see the same puff. After particles_common.glsl.
#include "photometry.glsl"
#include "clouds.glsl"

#define sunShadowTex AE_S2D(7, 2)

float sunAt(vec3 p) {
    float clouds = cloudSunAt(u.clouds, u.cloudMap, u.sun.xyz, p);
    if ((u.flags.x & 1u) == 0u) {
        return clouds;
    }
    vec2 s = textureLod(sunShadowTex, (p.xz / u.map.x + 0.5) * u.map.yz, 0.0).rg;
    return clouds * (1.0 - smoothstep(0.0, max(1.0, 0.8 * u.map.x) + (s.x - s.y), s.x - p.y));
}

// How old (s) a burst's threads are at its birth: it has a size then.
const float BURST_BORN = 0.06;

struct Puff {
    vec3 centre;
    float radius;
    // The quad's rotation (a random one per particle, so overlapping
    // puffs do not line up).
    float angle;
    vec4 color;
    // Its light is a bloom source (the glow targets), whatever its alpha.
    bool emissive;
    // LOOK_*.
    float look;
    // Of its picture (packShade).
    uint shade;
    // Of its flames (packFlames, packThrown): 0 without; with them there is no `shade`.
    uvec4 flames;
};

// Of a kind with flames, the puffs that are left where a puff is small on the screen
// (its radius at its largest, in pixels: FEW_AT and less, all from ALL_AT on).
const float FEWEST = 1.0 / 3.0;
const float FEW_AT = 10.0;
const float ALL_AT = 40.0;

// How many puffs the one whose turn to go is `turn` (0 to 1, the last first) stands for. Many make the flames' detail;
// where it is too small to see, a few do, each as dense as those it stands for. (They fade as
// the camera leaves.)
float standsFor(float turn, float pixels) {
    float part = mix(FEWEST, 1.0, smoothstep(FEW_AT, ALL_AT, pixels));
    return clamp((part * 1.1 - turn) / 0.1, 0.0, 1.0) / part;
}

Puff puffOf(uint slot) {
    Particle p = particles[slot];
    uint e = particleKind(p) * LOOK_VEC4S;
    float t = clamp(p.posAge.w / max(p.velLife.w, 1e-6), 0.0, 1.0);
    vec4 physics = looks[e + 4u];
    vec4 emission = looks[e + 5u];
    Puff f;
    f.centre = p.posAge.xyz;
    f.radius = lookRadius(e, t) * uintBitsToFloat(p.info.z);
    f.angle = lookAngle(e, p.info.y, p.posAge.w);
    vec4 color = lookColor(e, t);
    // Each particle a little brighter or darker than its neighbours.
    vec4 vary = looks[e + LOOK_VARY];
    color.rgb *= vary.z + vary.w * float((p.info.y >> 16) & 0xffu) / 255.0;
    float dist = distance(p.posAge.xyz, u.camPos.xyz);
    float fog = u.fog.w > 0.0 ? 1.0 - exp(-pow(dist * u.fog.w, 1.5)) : 0.0;
    float emis = lookEmission(e, t);
    f.emissive = physics.z > 0.5;
    f.look = f.emissive ? LOOK_EMISSIVE : LOOK_PUFF;
    f.shade = 0u;
    f.flames = uvec4(0u);
    if (emission.w > 0.5) {
        // Not two of a size.
        f.radius *= vary.x + vary.y * float(p.info.y & 0xffu) / 255.0;
        if (emission.w > 1.5) {
            f.look = LOOK_SPLASH - 2.0 * float((p.info.y >> 8) & 15u) - 0.98 * t;
        } else {
            // Along its way on the screen, the longer the faster.
            vec2 way = vec2(dot(p.velLife.xyz, u.camRight.xyz), dot(p.velLife.xyz, u.camUp.xyz));
            f.angle = atan(way.y, way.x + 1e-6);
            f.look = LOOK_STREAK - clamp(length(way) / 5.0, 0.0, 1.0);
        }
    } else {
        vec4 turn = looks[e + LOOK_TURN];
        f.radius *= lookVaries(e, p.info.y);
        f.look += 2.0 * lookVersion(e, p.info.y);
        if (turn.w == FACING_WAY) {
            f.angle = atan(dot(p.velLife.xyz, u.camUp.xyz), dot(p.velLife.xyz, u.camRight.xyz) + 1e-6);
        }
        vec4 flames = looks[e + LOOK_FLAMES];
        if (flames.x > 0.0) {
            // (Fewer pixels than show them: a soft puff.)
            bool thrown = flames.w > 3.5;
            bool air = !thrown && flames.w > 1.5;
            float waves = air ? flames.y : flames.y / max(f.radius, 1e-3);
            float much = flames.x * (thrown ? smoothstep(2.0, 6.0, f.radius * pixelsPerMetre(dist)) : smoothstep(1.5, 4.0, pixelsPerMetre(dist) / waves));
            if (much > 0.0) {
                f.angle = 0.0;
                f.flames.xy = packFlames(much, flames.y, looks[e + LOOK_SHADE].y * t, fract(0.5 * flames.w) * 2.0,
                                         flames.z * p.posAge.w, p.info.y >> 7, air);
                if (thrown) {
                    // The way it was thrown: the simulation's step in closed form, back.
                    float g = physics.x, k = max(physics.y, 1e-3), size = uintBitsToFloat(p.info.z);
                    vec3 down = vec3(0.0, g / k, 0.0);
                    vec3 v = (p.velLife.xyz + down) * exp(k * p.posAge.w) - down;
                    float reach = (1.0 - exp(-k * p.posAge.w)) / k + BURST_BORN;
                    f.flames = packThrown(f.flames.x, v / size, reach * size, (p.info.x >> 16) & 0xffu, looks[e + 3u].y);
                    f.look += LOOK_THROWN;
                }
            }
        }
        vec4 shade = looks[e + LOOK_SHADE];
        if (turn.x > 0.5 && shade.xyz != vec3(0.0)) {
            // (Of a small one on the screen the picture is one grey: as without.)
            float near = smoothstep(2.0, 6.0, 2.0 * f.radius * pixelsPerMetre(dist));
            vec2 sun = vec2(dot(u.sun.xyz, u.camRight.xyz), dot(u.sun.xyz, u.camUp.xyz)) * shade.z;
            float c = cos(f.angle), s = sin(f.angle);
            f.shade = packShade(shade.x * near, shade.y * t * near, vec2(dot(sun, vec2(c, s)), dot(sun, vec2(-s, c))) * near);
        }
    }
    if (f.emissive) {
        // Emissive: colour is the tint, emission its luminance (cd/m²);
        // it hides `cover` of its opacity's worth of what is behind it.
        // Both fade in fog (a far fire leaves the fogged ground, not a
        // dark blot).
        f.color = vec4(color.rgb * color.a * emis, color.a * emission.z) * (1.0 - fog);
    } else {
        // Media: albedo times the illuminance it scatters, as radiance; the
        // sun past the hills, half the sky (a volume has no normal), and the
        // clustered lights.
        bool wide = u.photometry.y > 0.5;
        vec3 sunE = aeUnitTint(AE_SUN_TINT, wide) * (u.photometry.z * sunAt(p.posAge.xyz));
        vec3 skyE = aeUnitTint(AE_SKY_TINT, wide) * (u.photometry.w * 0.5);
        vec3 light = (sunE + skyE) / AE_PI;
        if (p.info.w != 0u) {
            // Packed as illuminance times exposure: back to lux.
            vec3 near = unpackParticleLight(p.info.w) / max(u.photometry.x, 1e-9) / AE_PI;
            // What is wet and dark stays so by a blast: it is no volume that
            // takes light from all round.
            float most = max(near.r, max(near.g, near.b));
            light += emission.w > 0.5 ? near * min(1.0, 0.5 * max(light.r, light.g) / max(most, 1e-6)) : near;
        }
        vec3 lit = mix(color.rgb * light, u.fog.rgb, fog);
        f.color = vec4(lit * color.a, color.a);
    }
    if (looks[e + LOOK_FLAMES].x > 0.0) {
        // (Of a burst's own flames the turn is given: src/seen.rs does not start those
        // that are gone.)
        float turn = looks[e + LOOK_FLAMES].w > 3.5 ? float(p.info.x >> 24) / 255.0 : float(hash(p.info.y ^ 0x5bu) >> 8) / 16777216.0;
        float many = standsFor(turn, lookRadius(e, 1.0) * uintBitsToFloat(p.info.z) * pixelsPerMetre(dist));
        if (many != 1.0) {
            float hides = 1.0 - pow(1.0 - min(f.color.a, 0.995), many);
            f.color = vec4(f.color.rgb * (f.color.a > 1e-3 ? hides / f.color.a : many), hides);
        }
    }
    return f;
}
