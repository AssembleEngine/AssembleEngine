// The cross-platform probe, WGSL version for naga (`probe.comp` and
// `probe.slang` are the same test). WGSL has no non-uniform marker (naga
// derives it) and no aliasing, so the buffers are atomic everywhere.
// `K` is an override: naga resolves it when it writes SPIR-V or MSL.
enable wgpu_binding_array;

override K: u32 = 1u;

struct Ubo { v: vec4<u32> }
struct Buf { data: array<atomic<u32>> }
struct Push { a: vec4<u32>, b: vec4<u32>, c: vec4<u32> }

@group(0) @binding(0) var images: binding_array<texture_2d<f32>>;
@group(0) @binding(1) var images_uint: binding_array<texture_2d<u32>>;
@group(0) @binding(2) var samplers: binding_array<sampler>;
@group(0) @binding(3) var shadow_samplers: binding_array<sampler_comparison>;
@group(0) @binding(4) var depths: binding_array<texture_depth_2d>;
@group(0) @binding(5) var storage_images: binding_array<texture_storage_2d<r32uint, atomic>>;
@group(0) @binding(6) var<storage, read_write> buffers: binding_array<Buf>;
@group(0) @binding(7) var<uniform> ubos: binding_array<Ubo>;

var<immediate> pc: Push;

@compute @workgroup_size(64)
fn main(
    @builtin(local_invocation_index) i: u32,
    @builtin(subgroup_size) subgroup_size: u32,
) {
    let k = i & 3u;
    let o = i * 12u;
    let out_buf = pc.c.x;

    atomicStore(&buffers[out_buf].data[o + 0u], u32(textureLoad(images[pc.a.x + k], vec2<i32>(0), 0).r));
    atomicStore(&buffers[out_buf].data[o + 1u], textureLoad(images_uint[pc.a.y + k], vec2<i32>(0), 0).r);
    atomicStore(&buffers[out_buf].data[o + 2u], u32(textureSampleLevel(
        images[pc.a.x + k], samplers[pc.a.z + (k & 1u)], vec2<f32>(0.5), 0.0).r));
    atomicStore(&buffers[out_buf].data[o + 3u], u32(textureSampleCompareLevel(
        depths[pc.b.x + k], shadow_samplers[pc.a.w], vec2<f32>(0.5), 0.5)));
    atomicStore(&buffers[out_buf].data[o + 4u], ubos[pc.b.w + k].v.x);
    atomicStore(&buffers[out_buf].data[o + 5u], atomicLoad(&buffers[pc.b.z + k].data[i]));
    atomicStore(&buffers[out_buf].data[o + 6u], subgroupAdd(k));
    atomicStore(&buffers[out_buf].data[o + 7u], subgroupExclusiveAdd(1u));
    let ballot = subgroupBallot(k == 0u);
    atomicStore(&buffers[out_buf].data[o + 8u],
        countOneBits(ballot.x) + countOneBits(ballot.y) + countOneBits(ballot.z) + countOneBits(ballot.w));
    atomicStore(&buffers[out_buf].data[o + 9u], subgroupMin(i));
    atomicStore(&buffers[out_buf].data[o + 10u], subgroup_size);
    atomicStore(&buffers[out_buf].data[o + 11u], K * i);

    atomicAdd(&buffers[pc.c.y].data[0], 1u);
    textureAtomicAdd(storage_images[pc.b.y + k], vec2<i32>(0), 1u);
}
