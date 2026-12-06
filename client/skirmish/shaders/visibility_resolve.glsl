// Shading from the visibility buffer (visibility.glsl): a pixel's
// perspective-correct barycentrics in its triangle, and their screen
// derivatives, from the triangle's three clip positions (the full-screen
// passes have no interpolators, and their 2x2 quads straddle surfaces, so
// dFdx is no use). The method of The Forge's visibility buffer
// (Schied and Dachsbacher, "Deferred Attribute Interpolation for
// Memory-Efficient Deferred Shading", 2015).
#ifndef AE_VISIBILITY_RESOLVE_GLSL
#define AE_VISIBILITY_RESOLVE_GLSL

struct Barycentrics {
    vec3 l;   // the pixel's weights of the three vertices
    vec3 ddx; // their change one pixel right
    vec3 ddy; // and one pixel down
};

// `ndc`: the pixel's centre in normalized device coordinates; `size`: the
// target's size in pixels.
Barycentrics barycentrics(vec4 c0, vec4 c1, vec4 c2, vec2 ndc, vec2 size) {
    vec3 invW = 1.0 / vec3(c0.w, c1.w, c2.w);
    vec2 n0 = c0.xy * invW.x, n1 = c1.xy * invW.y, n2 = c2.xy * invW.z;
    float invDet = 1.0 / determinant(mat2(n2 - n1, n0 - n1));
    vec3 ddx = vec3(n1.y - n2.y, n2.y - n0.y, n0.y - n1.y) * invDet * invW;
    vec3 ddy = vec3(n2.x - n1.x, n0.x - n2.x, n1.x - n0.x) * invDet * invW;
    float ddxSum = ddx.x + ddx.y + ddx.z;
    float ddySum = ddy.x + ddy.y + ddy.z;
    vec2 d = ndc - n0;
    float interpInvW = invW.x + d.x * ddxSum + d.y * ddySum;
    float interpW = 1.0 / interpInvW;
    Barycentrics b;
    b.l = interpW * vec3(invW.x + d.x * ddx.x + d.y * ddy.x, d.x * ddx.y + d.y * ddy.y, d.x * ddx.z + d.y * ddy.z);
    // One pixel is 2 / size in NDC.
    vec2 step = 2.0 / size;
    ddx *= step.x;
    ddy *= step.y;
    ddxSum *= step.x;
    ddySum *= step.y;
    b.ddx = (b.l * interpInvW + ddx) / (interpInvW + ddxSum) - b.l;
    b.ddy = (b.l * interpInvW + ddy) / (interpInvW + ddySum) - b.l;
    return b;
}

// gl_FragCoord at world point p: the full-screen triangle's own depth is 0,
// and the light clusters' slice reads it.
vec4 fragCoordAt(mat4 viewProj, vec3 p) {
    vec4 clip = viewProj * vec4(p, 1.0);
    return vec4(gl_FragCoord.xy, clip.z / clip.w, 1.0);
}

// The pixel's centre in normalized device coordinates.
vec2 pixelNdc(vec2 fragCoord, vec2 size) {
    return fragCoord / size * 2.0 - 1.0;
}
#endif
