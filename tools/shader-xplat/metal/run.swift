// Runs the probe's MSL on Metal and checks every word it writes, as
// `../vulkan` does on Vulkan (see `../README.md`).
//
//   run info
//   run <style> <file.metal> <entry> [<style> <file.metal> <entry>]...
//
// Styles:
//   argbuf  one argument buffer at buffer(0) whose binding b starts at id
//           b * 1024 (SPIRV-Cross, Slang); push block at buffer(1);
//           K is function constant 0
//   naga    binding b is a buffer of resource IDs at buffer(b); push block
//           at buffer(8), buffer sizes at buffer(9); K is compiled in
//
// The source is compiled at runtime (MTLDevice.makeLibrary(source:)).
// Exit code: the number of failed runs.

import Foundation
import Metal

let N = 1024
let K: UInt32 = 3
let T = 5, U = 9, S = 3, C = 7, D = 11, I = 2, IN = 20, OUT = 30, COUNTER = 31, B = 40

guard let device = MTLCreateSystemDefaultDevice() else {
    print("no Metal device")
    exit(100)
}
print("device: \(device.name)")
print("argument buffers: tier \(device.argumentBuffersSupport == .tier2 ? 2 : 1)")
print("metal3: \(device.supportsFamily(.metal3)), apple7: \(device.supportsFamily(.apple7)), apple9: \(device.supportsFamily(.apple9))")
print("barycentrics: \(device.supportsShaderBarycentricCoordinates)")
print("argument buffer samplers: \(device.maxArgumentBufferSamplerCount)")

let args = Array(CommandLine.arguments.dropFirst())
if args.first == "info" { exit(0) }

let queue = device.makeCommandQueue()!

// `run diag`: sampling with a directly bound texture and sampler (no
// argument buffer), per format and filter, to tell the device's behaviour
// from the probe's.
if args.first == "diag" {
    let source = """
    #include <metal_stdlib>
    using namespace metal;
    kernel void diag(texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]],
                     device float* out [[buffer(0)]], uint i [[thread_index_in_threadgroup]]) {
        if (i == 0) {
            out[0] = t.sample(s, float2(0.5), level(0.0)).x;
            out[1] = t.read(uint2(0)).x;
            out[2] = t.sample(s, float2(0.5)).x;
        }
    }
    """
    let library = try! device.makeLibrary(source: source, options: nil)
    let pipeline = try! device.makeComputePipelineState(function: library.makeFunction(name: "diag")!)
    let formats: [(String, MTLPixelFormat, [UInt8])] = [
        ("rgba16Float", .rgba16Float, [Float16(10), 0, 0, 1].withUnsafeBytes { Array($0) }),
        ("rgba32Float", .rgba32Float, [Float(10), 0, 0, 1].withUnsafeBytes { Array($0) }),
        ("r32Float", .r32Float, [Float(10)].withUnsafeBytes { Array($0) }),
        ("rgba8Unorm", .rgba8Unorm, [255, 0, 0, 255]),
    ]
    for (name, format, texel) in formats {
        for (filterName, filter) in [("nearest", MTLSamplerMinMagFilter.nearest), ("linear", .linear)] {
            for storage in [MTLStorageMode.private, .shared] {
                let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: 2, height: 2, mipmapped: false)
                d.usage = .shaderRead
                d.storageMode = storage
                let t = device.makeTexture(descriptor: d)!
                let staging = device.makeBuffer(length: 256, options: .storageModeShared)!
                for p in 0..<4 {
                    texel.withUnsafeBytes { staging.contents().advanced(by: p * texel.count).copyMemory(from: $0.baseAddress!, byteCount: texel.count) }
                }
                let sd = MTLSamplerDescriptor()
                sd.minFilter = filter
                sd.magFilter = filter
                let s = device.makeSamplerState(descriptor: sd)!
                let out = device.makeBuffer(length: 16, options: .storageModeShared)!
                let cmd = queue.makeCommandBuffer()!
                let blit = cmd.makeBlitCommandEncoder()!
                blit.copy(from: staging, sourceOffset: 0, sourceBytesPerRow: 2 * texel.count,
                          sourceBytesPerImage: 4 * texel.count, sourceSize: MTLSize(width: 2, height: 2, depth: 1),
                          to: t, destinationSlice: 0, destinationLevel: 0, destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0))
                blit.endEncoding()
                let enc = cmd.makeComputeCommandEncoder()!
                enc.setComputePipelineState(pipeline)
                enc.setTexture(t, index: 0)
                enc.setSamplerState(s, index: 0)
                enc.setBuffer(out, offset: 0, index: 0)
                enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                enc.endEncoding()
                cmd.commit()
                cmd.waitUntilCompleted()
                let v = out.contents().bindMemory(to: Float.self, capacity: 4)
                print("diag \(name) \(filterName) \(storage == .private ? "private" : "shared"): sample(level 0) \(v[0]), read \(v[1]), sample \(v[2])\(cmd.error.map { " error \($0)" } ?? "")")
            }
        }
    }
    exit(0)
}

func shared(_ length: Int) -> MTLBuffer {
    let b = device.makeBuffer(length: max(length, 16), options: .storageModeShared)!
    memset(b.contents(), 0, b.length)
    return b
}

func texture(_ format: MTLPixelFormat, _ usage: MTLTextureUsage) -> MTLTexture {
    let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: 2, height: 2, mipmapped: false)
    d.usage = usage
    d.storageMode = .private
    return device.makeTexture(descriptor: d)!
}

func sampler(_ filter: MTLSamplerMinMagFilter, compare: Bool) -> MTLSamplerState {
    let d = MTLSamplerDescriptor()
    d.minFilter = filter
    d.magFilter = filter
    if compare { d.compareFunction = .lessEqual }
    d.supportArgumentBuffers = true
    return device.makeSamplerState(descriptor: d)!
}

struct Resources {
    let images: [MTLTexture]
    let imagesUint: [MTLTexture]
    let depths: [MTLTexture]
    let storage: [MTLTexture]
    let samplers: [MTLSamplerState]
    let shadow: MTLSamplerState
    let inputs: [MTLBuffer]
    let out: MTLBuffer
    let counter: MTLBuffer
    let ubos: [MTLBuffer]
}

func makeResources() -> Resources {
    let images = (0..<4).map { _ in texture(.rgba16Float, .shaderRead) }
    let imagesUint = (0..<4).map { _ in texture(.r32Uint, .shaderRead) }
    let depths = (0..<4).map { _ in texture(.depth32Float, .shaderRead) }
    let storage = (0..<4).map { _ in texture(.r32Uint, [.shaderRead, .shaderWrite, .shaderAtomic]) }
    let inputs: [MTLBuffer] = (0..<4).map { k in
        let b = shared(64 * 4)
        let p = b.contents().bindMemory(to: UInt32.self, capacity: 64)
        for i in 0..<64 { p[i] = UInt32(10000 * k + i) }
        return b
    }
    let ubos: [MTLBuffer] = (0..<4).map { k in
        let b = shared(16)
        b.contents().bindMemory(to: UInt32.self, capacity: 4)[0] = UInt32(1000 + k)
        return b
    }

    // Upload four 2x2 texels per texture through a blit.
    let staging = shared(4096)
    var offset = 0
    let cmd = queue.makeCommandBuffer()!
    let blit = cmd.makeBlitCommandEncoder()!
    func upload(_ t: MTLTexture, _ bytes: [UInt8], _ bpp: Int) {
        bytes.withUnsafeBytes { staging.contents().advanced(by: offset).copyMemory(from: $0.baseAddress!, byteCount: bytes.count) }
        blit.copy(from: staging, sourceOffset: offset, sourceBytesPerRow: 2 * bpp, sourceBytesPerImage: 4 * bpp,
                  sourceSize: MTLSize(width: 2, height: 2, depth: 1), to: t, destinationSlice: 0, destinationLevel: 0,
                  destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0))
        offset += (bytes.count + 255) / 256 * 256
    }
    func bytes<V>(_ values: [V]) -> [UInt8] {
        values.withUnsafeBytes { Array($0) }
    }
    for k in 0..<4 {
        let h = Float16(Float(10 * (k + 1)))
        upload(images[k], bytes(Array(repeating: [h, 0, 0, 1], count: 4).flatMap { $0 }), 8)
        upload(imagesUint[k], bytes(Array(repeating: UInt32(100 + k), count: 4)), 4)
        upload(depths[k], bytes(Array(repeating: Float(0.2) * Float(k + 1), count: 4)), 4)
        upload(storage[k], bytes(Array(repeating: UInt32(0), count: 4)), 4)
    }
    blit.endEncoding()
    cmd.commit()
    cmd.waitUntilCompleted()

    return Resources(
        images: images, imagesUint: imagesUint, depths: depths, storage: storage,
        samplers: [sampler(.nearest, compare: false), sampler(.linear, compare: false)],
        shadow: sampler(.nearest, compare: true),
        inputs: inputs, out: shared(64 * 12 * 4), counter: shared(4), ubos: ubos)
}

/// `run diag2`: the probe's own textures and samplers, bound directly: each
/// texel read, and a sample with each sampler.
func diag2() {
    let source = """
    #include <metal_stdlib>
    using namespace metal;
    kernel void diag2(texture2d<float> t [[texture(0)]], sampler s0 [[sampler(0)]], sampler s1 [[sampler(1)]],
                      device float* out [[buffer(0)]], uint i [[thread_index_in_threadgroup]]) {
        if (i == 0) {
            out[0] = t.read(uint2(0, 0)).x;
            out[1] = t.read(uint2(1, 0)).x;
            out[2] = t.read(uint2(0, 1)).x;
            out[3] = t.read(uint2(1, 1)).x;
            out[4] = t.sample(s0, float2(0.5), level(0.0)).x;
            out[5] = t.sample(s1, float2(0.5), level(0.0)).x;
        }
    }
    """
    let library = try! device.makeLibrary(source: source, options: nil)
    let pipeline = try! device.makeComputePipelineState(function: library.makeFunction(name: "diag2")!)
    let r = makeResources()
    for (k, t) in r.images.enumerated() {
        let out = shared(32)
        let cmd = queue.makeCommandBuffer()!
        let enc = cmd.makeComputeCommandEncoder()!
        enc.setComputePipelineState(pipeline)
        enc.setTexture(t, index: 0)
        enc.setSamplerState(r.samplers[0], index: 0)
        enc.setSamplerState(r.samplers[1], index: 1)
        enc.setBuffer(out, offset: 0, index: 0)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        let v = out.contents().bindMemory(to: Float.self, capacity: 6)
        print("diag2 images[\(k)]: texels \(v[0]) \(v[1]) \(v[2]) \(v[3]), nearest \(v[4]), linear \(v[5])")
    }
}

/// The push block: a = images, images_uint, samplers, shadow; b = depths,
/// storage, inputs, ubos; c = out, counter.
let push: [UInt32] = [T, U, S, C, D, I, IN, B, OUT, COUNTER, 0, 0].map { UInt32($0) }

func run(style: String, path: String, entry: String) throws -> (words: [UInt32], counter: UInt32, images: [UInt32]) {
    let source = try String(contentsOfFile: path, encoding: .utf8)
    let options = MTLCompileOptions()
    options.languageVersion = .version3_1
    let library = try device.makeLibrary(source: source, options: options)
    let constants = MTLFunctionConstantValues()
    var k = K
    if style == "argbuf" { constants.setConstantValue(&k, type: .uint, index: 0) }
    let function = try library.makeFunction(name: entry, constantValues: constants)
    let pipeline = try device.makeComputePipelineState(function: function)

    let r = makeResources()
    let cmd = queue.makeCommandBuffer()!
    let enc = cmd.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pipeline)
    var pushBytes = push

    switch style {
    case "argbuf":
        let a = function.makeArgumentEncoder(bufferIndex: 0)
        let buffer = shared(a.encodedLength)
        a.setArgumentBuffer(buffer, offset: 0)
        a.setTextures(r.images, range: (0 * N + T)..<(0 * N + T + 4))
        a.setTextures(r.imagesUint, range: (1 * N + U)..<(1 * N + U + 4))
        a.setSamplerStates(r.samplers, range: (2 * N + S)..<(2 * N + S + 2))
        a.setSamplerState(r.shadow, index: 3 * N + C)
        a.setTextures(r.depths, range: (4 * N + D)..<(4 * N + D + 4))
        a.setTextures(r.storage, range: (5 * N + I)..<(5 * N + I + 4))
        a.setBuffers(r.inputs, offsets: [0, 0, 0, 0], range: (6 * N + IN)..<(6 * N + IN + 4))
        a.setBuffer(r.out, offset: 0, index: 6 * N + OUT)
        a.setBuffer(r.counter, offset: 0, index: 6 * N + COUNTER)
        a.setBuffers(r.ubos, offsets: [0, 0, 0, 0], range: (7 * N + B)..<(7 * N + B + 4))
        enc.setBuffer(buffer, offset: 0, index: 0)
        enc.setBytes(&pushBytes, length: 48, index: 1)
    case "naga":
        // Each binding: N entries of 8 bytes (a resource ID or a GPU address).
        let tables = (0..<8).map { _ in shared(N * 8) }
        func put(_ b: Int, _ index: Int, _ value: UInt64) {
            tables[b].contents().bindMemory(to: UInt64.self, capacity: N)[index] = value
        }
        for k in 0..<4 {
            put(0, T + k, r.images[k].gpuResourceID._impl)
            put(1, U + k, r.imagesUint[k].gpuResourceID._impl)
            put(4, D + k, r.depths[k].gpuResourceID._impl)
            put(5, I + k, r.storage[k].gpuResourceID._impl)
            put(6, IN + k, r.inputs[k].gpuAddress)
            put(7, B + k, r.ubos[k].gpuAddress)
        }
        for s in 0..<2 { put(2, S + s, r.samplers[s].gpuResourceID._impl) }
        put(3, C, r.shadow.gpuResourceID._impl)
        put(6, OUT, r.out.gpuAddress)
        put(6, COUNTER, r.counter.gpuAddress)
        for (b, t) in tables.enumerated() { enc.setBuffer(t, offset: 0, index: b) }
        enc.setBytes(&pushBytes, length: 48, index: 8)
        var sizes = [UInt32](repeating: UInt32(64 * 12 * 4), count: 16)
        enc.setBytes(&sizes, length: 64, index: 9)
    default:
        throw NSError(domain: "run", code: 1, userInfo: [NSLocalizedDescriptionKey: "unknown style \(style)"])
    }

    // Everything reached through an argument buffer must be made resident.
    enc.useResources(r.images + r.imagesUint + r.depths, usage: .read)
    enc.useResources(r.storage, usage: [.read, .write])
    enc.useResources(r.inputs + r.ubos, usage: .read)
    enc.useResources([r.out, r.counter], usage: [.read, .write])
    enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                             threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
    enc.endEncoding()

    let readback = shared(64)
    let blit = cmd.makeBlitCommandEncoder()!
    for (k, t) in r.storage.enumerated() {
        blit.copy(from: t, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                  sourceSize: MTLSize(width: 1, height: 1, depth: 1), to: readback, destinationOffset: 16 * k,
                  destinationBytesPerRow: 4, destinationBytesPerImage: 4)
    }
    blit.endEncoding()
    cmd.commit()
    cmd.waitUntilCompleted()
    if let error = cmd.error { throw error }

    let words = Array(UnsafeBufferPointer(start: r.out.contents().bindMemory(to: UInt32.self, capacity: 768), count: 768))
    let counter = r.counter.contents().bindMemory(to: UInt32.self, capacity: 1)[0]
    let texels = readback.contents().bindMemory(to: UInt32.self, capacity: 16)
    return (words, counter, (0..<4).map { texels[4 * $0] })
}

/// The same checks as the Vulkan runner; returns the subgroup size.
func check(_ words: [UInt32], _ counter: UInt32, _ images: [UInt32]) -> (UInt32, String?) {
    let s = words[10]
    if s == 0 || 64 % s != 0 || s % 4 != 0 {
        return (s, "subgroup size \(s) is not a divisor of 64 and a multiple of 4")
    }
    var wrong: [String] = []
    for i in UInt32(0)..<64 {
        let k = i & 3
        let expected: [UInt32] = [
            10 * (k + 1), 100 + k, 10 * (k + 1), k >= 2 ? 1 : 0, 1000 + k, 10000 * k + i,
            s / 4 * 6, i % s, s / 4, i - i % s, s, K * i,
        ]
        for (w, e) in expected.enumerated() where words[Int(i) * 12 + w] != e {
            wrong.append("invocation \(i) word \(w): \(words[Int(i) * 12 + w]), expected \(e)")
        }
    }
    if counter != 64 { wrong.append("counter \(counter), expected 64") }
    for (k, v) in images.enumerated() where v != 16 { wrong.append("storage image \(k): \(v), expected 16") }
    if wrong.isEmpty { return (s, nil) }
    return (s, "\(wrong.count) wrong value(s): " + wrong.prefix(8).joined(separator: "; "))
}

if args.first == "diag2" {
    diag2()
    exit(0)
}

var failed: Int32 = 0
var rest = args[...]
while rest.count >= 3 {
    let (style, path, entry) = (rest[rest.startIndex], rest[rest.startIndex + 1], rest[rest.startIndex + 2])
    rest = rest.dropFirst(3)
    do {
        let (words, counter, images) = try run(style: style, path: path, entry: entry)
        let (s, problem) = check(words, counter, images)
        if let problem {
            failed += 1
            print("FAIL  \(path): \(problem)")
        } else {
            print("PASS  \(path) (subgroup size \(s))")
        }
    } catch {
        failed += 1
        print("FAIL  \(path): \(error)")
    }
}
exit(failed)
