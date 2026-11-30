// The cross-platform probe, Slang version (`probe.comp` and `probe.wgsl` are
// the same test). One source for both targets: the set is a ParameterBlock
// of fixed-size arrays (Metal: one argument buffer; Vulkan: set 0, bindings
// 0-7), and `nonuniform` is a no-op on Metal, where slangc rejects
// NonUniformResourceIndex.

static const uint N = 1024;

struct Ubo { uint4 v; };

struct Bindless {
    Texture2D<float4> images[N];
    Texture2D<uint4> images_uint[N];
    SamplerState samplers[N];
    SamplerComparisonState shadow_samplers[N];
    Texture2D<float> depths[N];
    RWTexture2D<uint> storage[N];
    RWStructuredBuffer<uint> buffers[N];
    ConstantBuffer<Ubo> ubos[N];
};
[[vk::binding(0, 0)]] ParameterBlock<Bindless> set0;

struct Push { uint4 a; uint4 b; uint4 c; };
[[vk::push_constant]] ConstantBuffer<Push> pc;

[vk::constant_id(0)] const uint K = 1;

[ForceInline] uint nonuniform(uint i) {
    __target_switch {
    case metal: return i;
    default: return NonUniformResourceIndex(i);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint i : SV_GroupIndex) {
    uint k = i & 3u;
    uint o = i * 12u;
    RWStructuredBuffer<uint> out_buf = set0.buffers[pc.c.x];

    out_buf[o + 0] = uint(set0.images[nonuniform(pc.a.x + k)].Load(int3(0, 0, 0)).r);
    out_buf[o + 1] = set0.images_uint[nonuniform(pc.a.y + k)].Load(int3(0, 0, 0)).r;
    out_buf[o + 2] = uint(set0.images[nonuniform(pc.a.x + k)]
        .SampleLevel(set0.samplers[nonuniform(pc.a.z + (k & 1u))], float2(0.5, 0.5), 0).r);
    out_buf[o + 3] = uint(set0.depths[nonuniform(pc.b.x + k)]
        .SampleCmpLevelZero(set0.shadow_samplers[pc.a.w], float2(0.5, 0.5), 0.5));
    out_buf[o + 4] = set0.ubos[nonuniform(pc.b.w + k)].v.x;
    out_buf[o + 5] = set0.buffers[nonuniform(pc.b.z + k)][i];
    out_buf[o + 6] = WaveActiveSum(k);
    out_buf[o + 7] = WavePrefixSum(1u);
    out_buf[o + 8] = WaveActiveCountBits(k == 0u);
    out_buf[o + 9] = WaveActiveMin(i);
    out_buf[o + 10] = WaveGetLaneCount();
    out_buf[o + 11] = K * i;

    uint old;
    InterlockedAdd(set0.buffers[pc.c.y][0], 1u, old);
    InterlockedAdd(set0.storage[nonuniform(pc.b.y + k)][uint2(0, 0)], 1u, old);
}
