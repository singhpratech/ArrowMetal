// What it costs to hand 1 GiB of a memory-mapped file to the Apple GPU, pass after pass, when
//   copy, new mapping   every pass maps the file and copies each chunk into a reused shared buffer
//   copy, kept mapping  the file is mapped once; every pass copies each chunk into a reused shared buffer
//   pread               every pass reads each chunk with pread(2) straight into a reused shared buffer
//   kept wrappers       the file is mapped once and each chunk wrapped once (bytesNoCopy); the wrappers
//                       are kept, and a later pass only runs the kernel
// The kernel XORs every 64-bit word of the chunk. A reader thread prepares chunks (a bounded queue of 3)
// for the copying variants.
//   swiftc -O ipc_pin_micro.swift -o ipc_pin_micro && ./ipc_pin_micro <file of at least chunks x MiB> [chunks=16] [chunk MiB=64]
import Foundation
import Metal

let path = CommandLine.arguments[1]
let chunks = CommandLine.arguments.count > 2 ? Int(CommandLine.arguments[2])! : 16
let chunkMiB = CommandLine.arguments.count > 3 ? Int(CommandLine.arguments[3])! : 64
let chunkBytes = chunkMiB << 20
let page = Int(getpagesize())
let dev = MTLCreateSystemDefaultDevice()!
let queue = dev.makeCommandQueue()!
let warmQueue = dev.makeCommandQueue()!
let src = """
#include <metal_stdlib>
using namespace metal;
kernel void xr(const device ulong* in [[buffer(0)]], device ulong* out [[buffer(1)]],
               constant uint& n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    ulong a = 0; uint base = gid * 1024;
    for (uint i = 0; i < 1024 && base + i < n; i++) a ^= in[base + i];
    out[gid] = a;
}
kernel void one(const device ulong* in [[buffer(0)]], device ulong* out [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
    out[0] = in[0];
}
"""
let lib = try! dev.makeLibrary(source: src, options: nil)
let pipe = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "xr")!)
let pipeOne = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "one")!)
let outBuf = dev.makeBuffer(length: 8 * (chunkBytes / 8 / 1024 + 1), options: .storageModeShared)!
let warmOut = dev.makeBuffer(length: 8, options: .storageModeShared)!

struct Item { let buf: MTLBuffer; let offset: Int; let n: UInt32 }

func gpu(_ it: Item) -> UInt64 {
    let cb = queue.makeCommandBuffer()!, enc = cb.makeComputeCommandEncoder()!
    var n = it.n
    enc.setComputePipelineState(pipe)
    enc.setBuffer(it.buf, offset: it.offset, index: 0)
    enc.setBuffer(outBuf, offset: 0, index: 1)
    enc.setBytes(&n, length: 4, index: 2)
    let threads = (Int(it.n) + 1023) / 1024
    enc.dispatchThreadgroups(MTLSize(width: (threads + 255) / 256, height: 1, depth: 1),
                             threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    let p = outBuf.contents().bindMemory(to: UInt64.self, capacity: chunkBytes / 8 / 1024 + 1)
    var x: UInt64 = 0
    for i in 0..<threads { x ^= p[i] }
    return x
}

func warm(_ b: MTLBuffer) {
    let cb = warmQueue.makeCommandBuffer()!, enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pipeOne)
    enc.setBuffer(b, offset: 0, index: 0); enc.setBuffer(warmOut, offset: 0, index: 1)
    enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
    enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
}

var pool: [MTLBuffer] = []
let poolLock = NSLock()
func pooled() -> MTLBuffer {
    poolLock.lock(); defer { poolLock.unlock() }
    return pool.popLast() ?? dev.makeBuffer(length: chunkBytes, options: .storageModeShared)!
}
func give(_ b: MTLBuffer) { poolLock.lock(); pool.append(b); poolLock.unlock() }


func sys() -> (Double, Int) {
    var r = rusage(); getrusage(RUSAGE_SELF, &r)
    return (Double(r.ru_stime.tv_sec) + Double(r.ru_stime.tv_usec) / 1e6, r.ru_minflt)
}
let total = chunks * chunkBytes
let n = UInt32(chunkBytes / 8) - 1

func threadedPass(_ prepare: @escaping (Int) -> Item, recycle: Bool) -> UInt64 {
    var x: UInt64 = 0
    let slots = DispatchSemaphore(value: 3), ready = DispatchSemaphore(value: 0)
    var q: [Item] = []; let ql = NSLock()
    let t = Thread { for k in 0..<chunks { slots.wait(); let it = prepare(k); ql.lock(); q.append(it); ql.unlock(); ready.signal() } }
    t.start()
    for _ in 0..<chunks {
        ready.wait(); ql.lock(); let it = q.removeFirst(); ql.unlock()
        x ^= gpu(it); if recycle { give(it.buf) }; slots.signal()
    }
    return x
}

func copyPass() -> UInt64 {
    let fd = open(path, O_RDONLY); let base = mmap(nil, total, PROT_READ, MAP_PRIVATE, fd, 0)!
    defer { munmap(base, total); close(fd) }
    return threadedPass({ k in let b = pooled(); memcpy(b.contents(), base.advanced(by: k * chunkBytes), chunkBytes); return Item(buf: b, offset: 0, n: n) }, recycle: true)
}
let sharedBase: UnsafeMutableRawPointer = { let fd = open(path, O_RDONLY); let b = mmap(nil, total, PROT_READ, MAP_PRIVATE, fd, 0)!; close(fd); return b }()
func copyKeptMappingPass() -> UInt64 {
    threadedPass({ k in let b = pooled(); memcpy(b.contents(), sharedBase.advanced(by: k * chunkBytes), chunkBytes); return Item(buf: b, offset: 0, n: n) }, recycle: true)
}
func preadPass() -> UInt64 {
    let fd = open(path, O_RDONLY); defer { close(fd) }
    return threadedPass({ k in
        let b = pooled(); var got = 0
        while got < chunkBytes { let r = pread(fd, b.contents().advanced(by: got), chunkBytes - got, off_t(k * chunkBytes + got)); precondition(r > 0); got += r }
        return Item(buf: b, offset: 0, n: n) }, recycle: true)
}
// kept: the mapping and the wrappers outlive the pass
var keptBase: UnsafeMutableRawPointer? = nil
var kept: [MTLBuffer] = []
func keptPass() -> UInt64 {
    if kept.isEmpty {
        let fd = open(path, O_RDONLY); keptBase = mmap(nil, total, PROT_READ, MAP_PRIVATE, fd, 0)!; close(fd)
        for k in 0..<chunks {
            kept.append(dev.makeBuffer(bytesNoCopy: keptBase!.advanced(by: k * chunkBytes), length: chunkBytes, options: .storageModeShared, deallocator: nil)!)
        }
    }
    var x: UInt64 = 0
    for b in kept { x ^= gpu(Item(buf: b, offset: 0, n: n)) }
    return x
}
func dropKept() { kept = []; if let b = keptBase { munmap(b, total) }; keptBase = nil }

func timed(_ f: () -> UInt64) -> (Double, Double, Int, UInt64) {
    let (s0, f0) = sys(); let t0 = DispatchTime.now().uptimeNanoseconds
    let x = f()
    let w = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9; let (s1, f1) = sys()
    return (w, s1 - s0, f1 - f0, x)
}
func line(_ name: String, _ r: [(Double, Double, Int, UInt64)]) {
    let w = r.map { $0.0 }.sorted(), s = r.map { $0.1 }.sorted(), f = r.map { $0.2 }.sorted()
    print(String(format: "  %-34@ wall median %.3f s (best %.3f)  system %.3f  faults %6d   all: %@", name as NSString, w[w.count / 2], w[0],
                 s[s.count / 2], f[f.count / 2], r.map { String(format: "%.3f", $0.0) }.joined(separator: " ") as NSString))
}
print("\(dev.name), page \(page) bytes, \(chunks) chunks of \(chunkMiB) MiB (\(chunks * chunkMiB) MiB of \(path.split(separator: "/").last!))")
for _ in 0..<2 { _ = copyPass(); _ = preadPass(); _ = copyKeptMappingPass() }          // warm the file cache, the pool and the kept mapping
var copyRuns: [(Double, Double, Int, UInt64)] = [], preadRuns = copyRuns, firstKept = copyRuns, laterKept = copyRuns, copyKeptRuns = copyRuns
for round in 0..<5 {
    // each round: a fresh mapping for `kept`, its first pass, then alternating later passes
    dropKept()
    firstKept.append(timed(keptPass))
    for i in 0..<4 {
        if (round + i) % 2 == 0 { copyRuns.append(timed(copyPass)); copyKeptRuns.append(timed(copyKeptMappingPass)); preadRuns.append(timed(preadPass)); laterKept.append(timed(keptPass)) }
        else { laterKept.append(timed(keptPass)); preadRuns.append(timed(preadPass)); copyKeptRuns.append(timed(copyKeptMappingPass)); copyRuns.append(timed(copyPass)) }
    }
}
let ref = copyRuns[0].3
print("  same checksum everywhere: \((copyRuns + copyKeptRuns + preadRuns + firstKept + laterKept).allSatisfy { $0.3 == ref } ? "yes" : "NO")")
line("copy, new mapping every pass", copyRuns)
line("copy, kept mapping", copyKeptRuns)
line("pread, every pass", preadRuns)
line("kept wrappers, first pass", firstKept)
line("kept wrappers, later passes", laterKept)
